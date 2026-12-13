"""Run a fixed Gemma 4 chat corpus in separate HF and native processes."""

import argparse
import json
from itertools import islice
from pathlib import Path

from test_e2b_generation import cases


def checkpoint_keys(root):
    from types import SimpleNamespace

    from infinilm.modeling_utils import _remap_gemma4
    from safetensors import safe_open

    config = json.loads((root / "config.json").read_text())
    index = root / "model.safetensors.index.json"
    weight_map = json.loads(index.read_text())["weight_map"] if index.exists() else None
    files = (
        set(weight_map.values()) if weight_map is not None else {"model.safetensors"}
    )
    keys = set()
    for name in files:
        with safe_open(root / name, framework="pt") as shard:
            if weight_map is not None:
                assert set(shard.keys()) == {
                    k for k, file in weight_map.items() if file == name
                }
            tensors = {
                key: SimpleNamespace(shape=shard.get_slice(key).get_shape())
                for key in shard.keys()
            }
        mapped = _remap_gemma4(tensors, config)
        assert keys.isdisjoint(mapped)
        keys.update(mapped)
    return keys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--tp", type=int, default=2)
    parser.add_argument(
        "--ep", action="store_true", help="Shard routed experts over the TP group"
    )
    parser.add_argument("--max-cache-len", type=int, default=4096)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--cases", type=int, nargs="+", default=list(range(22)))
    args = parser.parse_args()
    args.results.parent.mkdir(exist_ok=True, parents=True)
    media = args.results.parent / "images"
    media.mkdir(exist_ok=True)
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
        records = {}
    else:
        from infinilm.llm.llm import LLM

        records = json.loads(args.results.read_text())
        model = LLM(
            model_path=str(args.model),
            tensor_parallel_size=args.tp,
            moe_ep_backend="local_allreduce" if args.ep else "disabled",
            moe_ep_size=args.tp if args.ep else 1,
            device="metax",
            cache_type="static",
            max_batch_size=1,
            max_cache_len=args.max_cache_len,
            temperature=0.0,
            top_k=1,
            max_tokens=args.tokens,
        )
    failures = []
    try:
        if not args.reference:
            checkpoint = checkpoint_keys(args.model)
            native = set(model.engine.model_runner.model_engine.state_dict_keyname())
            print(
                "keys",
                len(native),
                "missing",
                sorted(native - checkpoint),
                "extra",
                sorted(checkpoint - native),
                flush=True,
            )
            assert native == checkpoint
        print("loaded", flush=True)
        for i, content in enumerate(islice(cases(media), 22)):
            if i not in args.cases:
                continue
            if args.reference:
                inputs = processor.apply_chat_template(
                    [{"role": "user", "content": content}],
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                ).to(model.device)
                prompt = inputs.input_ids[0].tolist()
                with torch.inference_mode():
                    output = model.generate(
                        **inputs, do_sample=False, max_new_tokens=args.tokens
                    )
                generated = output[0, len(prompt) :].tolist()
                records[str(i)] = [prompt, generated]
                args.results.write_text(json.dumps(records))
            else:
                items = [
                    {"type": "image_url", "image_url": {"url": item["path"]}}
                    if item["type"] == "image"
                    else item
                    for item in content
                ]
                row = model.chat(messages=[[{"role": "user", "content": items}]])[0]
                prompt, generated = row.prompt_token_ids, row.outputs[0].token_ids
                ref_prompt, ref = records[str(i)]
                if prompt != ref_prompt or generated != ref[: args.tokens]:
                    prefix = next(
                        (j for j, (a, b) in enumerate(zip(generated, ref)) if a != b),
                        min(len(ref), len(generated)),
                    )
                    failures.append((i, prompt == ref_prompt, prefix))
            print(i, generated, flush=True)
    finally:
        if not args.reference:
            model.close()
    if failures:
        raise AssertionError(f"(case, same prompt, matching prefix) {failures}")


if __name__ == "__main__":
    main()
