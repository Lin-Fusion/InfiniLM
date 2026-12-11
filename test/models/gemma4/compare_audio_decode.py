"""Hold the HF decoder and shared token prefix fixed while swapping audio projections."""

import argparse
import json
import math
from pathlib import Path

import soundfile as sf
import torch
from test_e2b_generation import cases
from transformers import AutoProcessor, Gemma4ForConditionalGeneration


@torch.inference_mode()
def compare(args):
    reference = json.loads(args.reference.read_text())[24]
    tokens = reference["generated_ids"]
    content = list(cases(args.media, extended=True))[24]
    model = Gemma4ForConditionalGeneration.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="eager",
    ).eval()
    processor = AutoProcessor.from_pretrained(args.model)
    text = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
    )
    audio, rate = sf.read(content[0]["path"], dtype="float32")
    assert rate == processor.feature_extractor.sampling_rate
    batch = processor(
        text=text, audio=[audio], return_tensors="pt", add_special_tokens=False
    ).to(model.device)
    assert batch.input_ids[0].tolist() == reference["input_ids"]
    report = {}
    projection = torch.frombuffer(
        bytearray((args.samples / "audio_projector.bf16").read_bytes()),
        dtype=torch.bfloat16,
    ).to(model.device)

    def replace(_, inputs, output):
        return projection.view_as(output)

    for key in ("hf_projection", "native_projection"):
        hook = (
            model.model.embed_audio.register_forward_hook(replace)
            if key == "native_projection"
            else None
        )
        try:
            # Teacher-force the HF tokens after each measurement so both arms always see the same prefix.
            def select(_, ids, scores):
                k = ids.shape[1] - batch.input_ids.shape[1]
                if k + 1 == args.step:
                    top = scores[0].float().topk(5)
                    report[key] = {
                        "argmax": int(scores[0].argmax()),
                        "top5": list(zip(top.indices.tolist(), top.values.tolist())),
                    }
                scores.fill_(-float("inf"))
                scores[:, tokens[k]] = 0
                return scores

            class ForcePrefix:
                def __call__(self, input_ids, scores):
                    return select(self, input_ids, scores)

            model.generate(
                **batch,
                do_sample=False,
                max_new_tokens=args.step,
                logits_processor=[ForcePrefix()],
            )
        finally:
            if hook:
                hook.remove()
    rel = model.model.audio_tower.rel_pos_enc
    dummy = batch.input_features.to(model.dtype)
    hf_position = rel(dummy)
    h = rel.hidden_size
    freq = torch.exp(
        -torch.log(torch.tensor(10000.0, device=model.device))
        * torch.arange(h // 2, device=model.device)
        / (h // 2 - 1)
    )
    phases = (
        torch.arange(rel.context_size // 2, -1, -1, device=model.device)[:, None] * freq
    )
    native_formula = torch.cat([phases.sin(), phases.cos()], dim=-1).to(model.dtype)
    report["position"] = {
        "buffer_dtype": str(rel.inv_timescales.dtype),
        "output_dtype": str(hf_position.dtype),
        "max_abs_difference_from_fp32_formula": float(
            (hf_position - native_formula).abs().max()
        ),
    }
    # PyTorch constructs this non-persistent buffer under the model default dtype.
    steps = torch.arange(h // 2, device=model.device)
    log_step = math.log(10000.0) / (h // 2 - 1)
    for name, candidate in {
        "rounded_frequency": freq.bfloat16(),
        "rounded_exponent": (steps.float() * -log_step)
        .bfloat16()
        .float()
        .exp()
        .bfloat16(),
        "rounded_factor": (
            steps.bfloat16()
            * torch.tensor(-log_step, device=model.device, dtype=torch.bfloat16)
        ).exp(),
        "bf16_steps": (steps.bfloat16() * -log_step).exp(),
    }.items():
        report["position"][name] = float((rel.inv_timescales - candidate).abs().max())
    print(json.dumps(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for opt in ("samples", "media", "reference"):
        p.add_argument("--" + opt, type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--step", type=int, default=10)
    compare(p.parse_args())
