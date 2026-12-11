from itertools import groupby
from pathlib import Path

from transformers import AutoConfig, AutoProcessor

from .basic_llm_processor import BasicLLMProcessor


class Gemma4Processor(BasicLLMProcessor):
    supports_audio = True

    def __init__(self, model_dir_path):
        self.config = AutoConfig.from_pretrained(model_dir_path)
        self.processor = AutoProcessor.from_pretrained(model_dir_path)
        self.tokenizer = self.processor.tokenizer

    def apply_chat_template(self, conversation, **kwargs):
        messages = []
        for message in conversation:
            content = message["content"]
            if isinstance(content, list):
                content = [
                    {"type": item["type"].removesuffix("_url")}
                    if item["type"] in ("image_url", "audio_url")
                    else item
                    for item in content
                ]
            messages.append({**message, "content": content})
        return self.processor.apply_chat_template(messages, **kwargs)

    def __call__(self, prompt, images=None, videos=None, audios=None, **kwargs):
        if videos:
            raise ValueError("Gemma 4 video input is unsupported")
        if not images and not audios:
            return super().__call__(prompt, **kwargs)
        if audios:
            # Decode local WAV inputs before HF feature extraction. TorchCodec on
            # the C550 image links FFmpeg 4, which misreads valid mono PCM files.
            import soundfile as sf
            import soxr

            decoded = []
            for source in audios:
                if (
                    isinstance(source, (str, Path))
                    and str(source).lower().endswith(".wav")
                    and Path(source).is_file()
                ):
                    waveform, rate = sf.read(source, dtype="float32", always_2d=True)
                    waveform = waveform.mean(axis=1)
                    target = self.processor.feature_extractor.sampling_rate
                    decoded.append(
                        soxr.resample(waveform, rate, target)
                        if rate != target
                        else waveform
                    )
                else:
                    decoded.append(source)
            audios = decoded
        return self.processor(
            text=prompt,
            images=images or None,
            audio=audios or None,
            add_special_tokens=False,
            **kwargs,
        )

    def get_mm_token_index_list(
        self, prompt_token_ids, image_ids=None, audio_ids=None, **kwargs
    ):
        kinds = {
            self.config.image_token_id: ("vision", list(image_ids or [])),
            self.config.audio_token_id: ("audio", list(audio_ids or [])),
        }
        spans = []
        start = 0
        for token, group in groupby(prompt_token_ids):
            end = start + sum(1 for _ in group)
            if token in kinds:
                modality, ids = kinds[token]
                if not ids:
                    raise ValueError(f"Missing {modality} input for placeholder")
                spans.append(
                    dict(
                        start_index=start,
                        end_index=end - 1,
                        identifier=ids.pop(0),
                        modality=modality,
                    )
                )
            start = end
        if any(ids for _, ids in kinds.values()):
            raise ValueError("Media inputs exceed the number of placeholder spans")
        return spans

    def build_model_inputs(self, scheduler_output, temperature, top_p, top_k, **kwargs):
        import torch

        from .. import _core as core
        from ..llm.static_scheduler import StaticSchedulerOutput

        inputs = super().build_model_inputs(scheduler_output, temperature, top_p, top_k)
        if not isinstance(scheduler_output, StaticSchedulerOutput):
            raise ValueError("Gemma 4 requires static attention")
        if not scheduler_output.is_prefill:
            return inputs
        request = scheduler_output.scheduled_requests[0]
        spans = request.mm_token_index_mappings
        if not spans:
            return inputs
        if self.config.text_config.use_bidirectional_attention == "vision":
            raise ValueError(
                "This configuration requires bidirectional vision attention"
            )
        device = kwargs["device"]
        if device.type != "metax":
            raise ValueError("Gemma 4 media encoders require a MetaX device")
        if scheduler_output.prefix_hit_len:
            raise ValueError("Cached prefill of Gemma 4 media is unsupported")
        ids = list(request.prompt_token_ids)
        for modality in ("vision", "audio"):
            matching = [span for span in spans if span["modality"] == modality]
            if not matching:
                continue
            if modality == "vision":
                batch = request.processed_inputs
                patches = batch["pixel_values"]
                positions = batch["image_position_ids"]
                grids = []
                ranges = []
                pool = self.config.vision_config.pooling_kernel_size
                for span, image, xy in zip(matching, patches, positions, strict=True):
                    if xy.device.type != "cpu" or image.device.type != "cpu":
                        raise ValueError(
                            "Expected Gemma4 image processor output on host"
                        )
                    valid = (xy >= 0).all(dim=1)
                    count = int(valid.sum())
                    if count == 0 or not valid[:count].all() or valid[count:].any():
                        raise ValueError("Invalid Gemma4 image padding")
                    xy = xy[:count]
                    width, height = (xy.max(dim=0).values + 1).tolist()
                    raster = torch.arange(count)
                    if (
                        width * height != count
                        or width % pool
                        or height % pool
                        or not torch.equal(xy[:, 0], raster % width)
                        or not torch.equal(xy[:, 1], raster // width)
                    ):
                        raise ValueError("Invalid Gemma4 patch order or pooling grid")
                    start, end = span["start_index"], span["end_index"] + 1
                    if end - start != count // (pool * pool):
                        raise ValueError("Gemma4 image soft token count mismatch")
                    grids.append(
                        core.from_torch(image[:count].reshape(height, width, -1))
                    )
                    ranges.extend([start, end])
                    ids[start:end] = [self.config.text_config.pad_token_id] * (
                        end - start
                    )
                inputs["pixel_values"] = grids
                inputs["visual_token_ranges"] = ranges
                continue
            if self.config.audio_config is None or not getattr(
                self.config, "has_audio", True
            ):
                raise ValueError("Gemma4 checkpoint has no audio encoder")
            audio = []
            batch = request.processed_inputs
            for span, mel, mask in zip(
                matching,
                batch["input_features"],
                batch["input_features_mask"],
                strict=True,
            ):
                if mel.device.type != "cpu" or mask.device.type != "cpu":
                    raise ValueError("Expected Gemma4 audio processor output on host")
                frames = int(mask.sum())
                if not frames or not mask[:frames].all() or mask[frames:].any():
                    raise ValueError("Invalid Gemma4 audio padding")
                start, end = span["start_index"], span["end_index"] + 1
                stride = getattr(self.config.audio_config, "subsampling_conv_stride", 2)
                if (frames + stride**2 - 1) // stride**2 != end - start:
                    raise ValueError("Gemma4 audio soft token count mismatch")
                audio.append((start, core.from_torch(mel[:frames])))
                ids[start:end] = [self.config.text_config.pad_token_id] * (end - start)
            inputs["audio_features"] = audio
        inputs["input_ids"] = core.from_list([ids], dtype=core.int64)
        return inputs
