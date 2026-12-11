"""Compare native C550 BF16 snapshots with HF eager activations on the same input."""

import argparse
import json
from pathlib import Path

import torch
from test_e2b_generation import cases
from transformers import AutoProcessor, Gemma4ForConditionalGeneration


@torch.inference_mode()
def compare(model_path, samples, media, case):
    processor = AutoProcessor.from_pretrained(model_path)
    model = Gemma4ForConditionalGeneration.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="eager",
    ).eval()
    content = list(cases(media, extended=case == 24))[case]
    messages = [{"role": "user", "content": content}]
    if case == 20:
        batch = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
    else:
        import soundfile as sf

        wave, rate = sf.read(content[0]["path"], dtype="float32")
        assert rate == processor.feature_extractor.sampling_rate
        prompt = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        batch = processor(
            text=prompt, audio=[wave], return_tensors="pt", add_special_tokens=False
        )
    batch = batch.to(model.device)
    observed = {}

    def compare_output(name, ref):
        native = torch.frombuffer(
            bytearray((samples / (name + ".bf16")).read_bytes()), dtype=torch.bfloat16
        )
        if native.numel() != ref.numel():
            raise ValueError(
                f"{name} shapes disagree: {native.numel()} values vs {ref.shape}"
            )
        actual = native.reshape(-1).to(model.device).float()
        expected = ref.reshape(-1).float()
        cosine = torch.nn.functional.cosine_similarity(actual, expected, dim=0)
        observed[name] = {
            "max_abs_diff": float((actual - expected).abs().max()),
            "cosine_similarity": float(cosine),
            "shape": list(ref.shape),
        }

    if case == 20:
        tower = model.model.vision_tower
        valid = (batch.image_position_ids >= 0).all(dim=-1)
        tower.patch_embedder.register_forward_hook(
            lambda m, a, r: compare_output("vision_patch", r[valid])
        )
        tower.encoder.layers[0].register_forward_hook(
            lambda m, a, r: compare_output("vision_block", r[valid])
        )
        tower.register_forward_hook(
            lambda m, a, r: compare_output("vision_encoder", r.last_hidden_state)
        )
        model.model.embed_vision.register_forward_hook(
            lambda m, a, r: compare_output("vision_projector", r)
        )
    else:
        tower = model.model.audio_tower
        stride = getattr(model.config.audio_config, "subsampling_conv_stride", 2)
        valid = batch.input_features_mask[:, :: stride**2].bool()
        tower.subsample_conv_projection.register_forward_hook(
            lambda m, a, r: compare_output("audio_subsample", r[0][valid])
        )
        tower.layers[0].register_forward_hook(
            lambda m, a, r: compare_output("audio_block", r[valid])
        )
        tower.register_forward_hook(
            lambda m, a, r: compare_output("audio_encoder", r.last_hidden_state[valid])
        )
        model.model.embed_audio.register_forward_hook(
            lambda m, a, r: compare_output("audio_projector", r[valid])
        )
    model.model.language_model.register_forward_pre_hook(
        lambda m, a, kw: compare_output("merged", kw["inputs_embeds"]), with_kwargs=True
    )
    model(**batch, use_cache=False, logits_to_keep=1)
    print(json.dumps(observed, indent=2))
    if len(observed) != 5 or not all(
        v["cosine_similarity"] > 0.99 for v in observed.values()
    ):
        raise AssertionError("Media parity failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--media", type=Path, required=True)
    parser.add_argument("--case", type=int, choices=[20, 22, 23, 24], default=20)
    args = parser.parse_args()
    compare(args.model, args.samples, args.media, args.case)
