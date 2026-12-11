from itertools import groupby

from transformers import AutoConfig, AutoProcessor

from .basic_llm_processor import BasicLLMProcessor


class Gemma4Processor(BasicLLMProcessor):
    supports_audio = True

    def __init__(self, model_dir_path):
        self.directory = model_dir_path
        self.config = AutoConfig.from_pretrained(model_dir_path)
        self.processor = AutoProcessor.from_pretrained(model_dir_path)
        self.tokenizer = self.processor.tokenizer
        self.encoders = {}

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
        from .. import _core as core
        from ..llm.static_scheduler import StaticSchedulerOutput
        from .gemma4_media import Gemma4MediaEncoder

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
        projected = {}
        for modality in ("vision", "audio"):
            matching = [span for span in spans if span["modality"] == modality]
            if not matching:
                continue
            encoder = self.encoders.get(modality)
            if encoder is None:
                encoder = Gemma4MediaEncoder(
                    self.directory, self.config, modality, f"cuda:{device.index}"
                )
                self.encoders[modality] = encoder
            features = encoder(request.processed_inputs, modality)
            sizes = [span["end_index"] + 1 - span["start_index"] for span in matching]
            for span, block in zip(matching, features.split(sizes, dim=0), strict=True):
                start = span["start_index"]
                ids[start : span["end_index"] + 1] = [
                    self.config.text_config.pad_token_id
                ] * block.shape[0]
                projected[start] = core.from_torch(block, device=device)
        inputs["input_ids"] = core.from_list([ids], dtype=core.int64)
        inputs["multimodal_embeddings"] = sorted(projected.items())
        return inputs
