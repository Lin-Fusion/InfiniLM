"""Compare the InfiniLM chat entry point and Transformers on identical E2B inputs."""

import argparse
import json
import wave
from pathlib import Path

import numpy as np
from PIL import Image

PROMPTS = [
    "What is the capital of France?",
    "What color is snow?",
    "Compute 8 + 9.",
    "Complete: Monday, Tuesday,",
    "Give the chemical symbol for gold.",
    "Name one planet.",
    "Translate hello into French.",
    "What is the opposite of hot?",
    "Which is larger: 12 or 21?",
    "Finish this sentence: The sun rises in the",
    "Write a greeting.",
    "What is the plural of mouse?",
    "Name a prime number.",
    "What do bees make?",
    "What is 6 times 7?",
    "How many sides has a triangle?",
    "Complete: January, February,",
    "Which animal says meow?",
    "Translate cat into Spanish.",
    "What is water made of?",
]


def cases(directory, extended=False):
    for prompt in PROMPTS:
        yield [{"type": "text", "text": prompt}]
    for i, size in enumerate(((96, 64), (160, 128))):
        Image.new("RGB", size, ("red", "blue")[i]).save(directory / f"{i}.png")
    for count in (1, 2):
        yield [
            {"type": "image", "path": str(directory / f"{i}.png")} for i in range(count)
        ] + [{"type": "text", "text": "Name the colors."}]
    for length in (8000, 24000, 128000) if extended else (8000, 24000):
        path = directory / f"{length}.wav"
        with wave.open(str(path), "wb") as f:
            f.setparams((1, 2, 16000, 0, "NONE", ""))
            f.writeframes(
                (5000 * np.sin(2 * np.pi * 440 * np.arange(length) / 16000))
                .astype("<i2")
                .tobytes()
            )
        yield [
            {"type": "audio", "path": str(path)},
            {"type": "text", "text": "Describe the sound."},
        ]


def run(args):
    args.results.parent.mkdir(parents=True, exist_ok=True)
    media = args.results.parent / "gemma4-media"
    media.mkdir(exist_ok=True)
    expected = None if args.reference else json.loads(args.results.read_text())
    if args.reference:
        import torch
        from transformers import AutoProcessor, Gemma4ForConditionalGeneration

        processor = AutoProcessor.from_pretrained(args.model)
        model = Gemma4ForConditionalGeneration.from_pretrained(
            args.model,
            dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            attn_implementation="eager",
        ).eval()
    else:
        from unittest.mock import patch

        from infinilm.llm.llm import LLM
        from transformers import PreTrainedModel

        # Exercise the native request entry point with HF model allocation forbidden.
        guard = patch.object(
            PreTrainedModel,
            "__init__",
            side_effect=AssertionError("HF model initialized in native inference"),
        )
        guard.start()

        model = LLM(
            model_path=args.model,
            device="metax",
            cache_type="static",
            max_batch_size=1,
            max_cache_len=4096,
            temperature=0.0,
            top_k=1,
            max_tokens=args.max_new_tokens,
        )

    try:
        records = []
        failures = []
        for idx, content in enumerate(cases(media, args.extended)):
            if args.cases is not None and idx not in args.cases:
                continue
            if args.reference:
                messages = [{"role": "user", "content": content}]
                if content[0]["type"] == "audio":
                    import soundfile as sf

                    wave, rate = sf.read(content[0]["path"], dtype="float32")
                    assert rate == processor.feature_extractor.sampling_rate
                    prompt = processor.apply_chat_template(
                        messages, add_generation_prompt=True, tokenize=False
                    )
                    inputs = processor(
                        text=prompt,
                        audio=[wave],
                        return_tensors="pt",
                        add_special_tokens=False,
                    ).to(model.device)
                else:
                    inputs = processor.apply_chat_template(
                        messages,
                        add_generation_prompt=True,
                        tokenize=True,
                        return_dict=True,
                        return_tensors="pt",
                    ).to(model.device)
                ids = inputs.input_ids[0].tolist()
                with torch.inference_mode():
                    output = model.generate(
                        **inputs, do_sample=False, max_new_tokens=args.max_new_tokens
                    )
                generated = output[0, len(ids) :].tolist()
            else:
                items = [
                    item
                    if item["type"] == "text"
                    else {
                        "type": item["type"] + "_url",
                        item["type"] + "_url": {"url": item["path"]},
                    }
                    for item in content
                ]
                row = model.chat(messages=[[{"role": "user", "content": items}]])[0]
                ids = row.prompt_token_ids
                generated = row.outputs[0].token_ids
            record = {"input_ids": ids, "generated_ids": generated}
            records.append(record)
            print(idx, generated, flush=True)
            if not args.reference:
                if record != expected[idx]:
                    reference_ids = expected[idx]["generated_ids"]
                    prefix = next(
                        (
                            n
                            for n, (a, b) in enumerate(zip(generated, reference_ids))
                            if a != b
                        ),
                        min(len(generated), len(reference_ids)),
                    )
                    failures.append((idx, ids == expected[idx]["input_ids"], prefix))
        if args.actual:
            args.actual.write_text(json.dumps(records))
        if failures:
            raise AssertionError(
                f"(case, input_match, matching_generated_prefix): {failures}"
            )
        if args.reference:
            args.results.write_text(json.dumps(records))
    finally:
        if not args.reference:
            model.close()
            guard.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--reference", action="store_true")
    parser.add_argument(
        "--cases",
        nargs="+",
        type=int,
        help="Select existing case indices for native regression",
    )
    parser.add_argument(
        "--extended", action="store_true", help="Include the 8-second audio case"
    )
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument(
        "--actual", type=Path, help="Write the observed rows even on a token mismatch"
    )
    args = parser.parse_args()
    if args.reference and args.cases is not None:
        parser.error("Reference generation requires the full case list")
    run(args)
