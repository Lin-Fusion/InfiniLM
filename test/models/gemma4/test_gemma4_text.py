#!/usr/bin/env python3
"""Milestone 1 verification suite for Gemma 4 text inference on MetaX."""

import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch
from infinilm import _core as infinicore
from infinilm.cache import StaticKVCacheConfig
from infinilm.distributed import DistConfig
from infinilm.infer_engine import GenerationConfig, InferEngine
from infinilm.modeling_utils import load_model_state_dict_by_file
from infinilm.processors import AutoInfinilmProcessor
from safetensors.torch import save_file

DEFAULT_MODEL_DIR = "/data/models/gemma-4-E2B-it"
DEFAULT_REF_JSON = "/data/gemma4_e2b_hf_ref.json"
DEFAULT_HF_REF_PYTHON = "/data/hf_ref_conda/bin/python"


def _encode_prompt_like_hf(processor, case: dict) -> list[int]:
    if case["mode"] == "chat":
        rendered = processor.apply_chat_template(
            case["messages"], tokenize=False, add_generation_prompt=True
        )
        return processor.tokenizer(rendered, add_special_tokens=False)["input_ids"]
    return processor.tokenizer(case["rendered_prompt"], add_special_tokens=True)[
        "input_ids"
    ]


def _tensor_to_numpy_f32(t) -> np.ndarray:
    cpu_t = t if t.device.type == "cpu" else t.to(infinicore.device("cpu"))
    if not cpu_t.is_contiguous():
        cpu_t = cpu_t.contiguous()
    if cpu_t.dtype == infinicore.bfloat16:
        import ctypes

        buf = torch.empty(tuple(cpu_t.shape), dtype=torch.bfloat16)
        if buf.numel():
            ctypes.memmove(buf.data_ptr(), cpu_t.data_ptr(), buf.numel() * 2)
        return buf.float().numpy()
    return cpu_t.to_numpy().astype(np.float32)


def _run_prefill_logits(
    engine: InferEngine, input_ids: list[int], device
) -> np.ndarray:
    seq_len = len(input_ids)
    input_ids_t = infinicore.from_list([input_ids], dtype=infinicore.int64)
    pos_ids_t = infinicore.from_list([list(range(seq_len))], dtype=infinicore.int64)
    past_t = infinicore.from_list([0], dtype=infinicore.int32)
    total_t = infinicore.from_list([seq_len], dtype=infinicore.int32)
    offsets_t = infinicore.from_list([0, seq_len], dtype=infinicore.int32)
    out = engine.forward_raw(
        input_ids_t,
        position_ids=pos_ids_t,
        past_kv_lengths=past_t,
        total_kv_lengths=total_t,
        input_offsets=offsets_t,
        sample_all_positions=True,
        temperature=0.0,
        top_k=1,
        top_p=1.0,
    )
    logits_np = _tensor_to_numpy_f32(out["logits"])
    return logits_np[0, -1, :]


def _generate_greedy(
    engine: InferEngine, input_ids: list[int], max_new_tokens: int
) -> list[int]:
    input_ids_t = infinicore.from_list([input_ids], dtype=infinicore.int64)
    output_ids = engine.generate(
        input_ids_t,
        GenerationConfig(
            max_new_tokens=max_new_tokens,
            eos_token_id=[],
            top_k=1,
            top_p=1.0,
            temperature=0.0,
            stop_on_eos=False,
        ),
        _measure_and_log_time=False,
    )
    return [int(tok.to_numpy()[0]) for tok in output_ids]


def verify_e2b(
    model_dir: str,
    ref_json: str,
    limit: int = 0,
    max_cache_len: int = 2048,
    device_name: str = "metax",
) -> None:
    with open(ref_json, "r", encoding="utf-8") as f:
        ref_data = json.load(f)
    cases = ref_data["cases"]
    if limit > 0:
        cases = cases[:limit]

    processor = AutoInfinilmProcessor.from_pretrained(model_dir)
    infini_dev = infinicore.device(device_name, 0)
    engine = InferEngine(
        model_dir,
        device=infini_dev,
        distributed_config=DistConfig(1),
        cache_config=StaticKVCacheConfig(max_batch_size=1, max_cache_len=max_cache_len),
        attention_backend="default",
    )
    load_model_state_dict_by_file(engine, model_dir, dtype=engine.dtype)

    eos_ids = set(engine.eos_token_id or [])
    exact_matches = 0
    for case in cases:
        idx = case["index"]
        local_ids = _encode_prompt_like_hf(processor, case)
        assert local_ids == case["input_ids"], (
            f"Case {idx} input_ids mismatch:\n  local={local_ids[:16]} (len={len(local_ids)})\n"
            f"  hf   ={case['input_ids'][:16]} (len={len(case['input_ids'])})"
        )

        # Reset KV cache cleanly before checking prefill logits + full generation.
        engine.reset_cache(
            StaticKVCacheConfig(max_batch_size=1, max_cache_len=max_cache_len)
        )
        last_logits = _run_prefill_logits(engine, local_ids, infini_dev)
        top5_idx = np.argsort(-last_logits)[:5].tolist()
        top5_val = [float(last_logits[i]) for i in top5_idx]
        hf_top5_idx = case["top5_token_ids"]
        hf_top5_val = case["top5_logits"]
        max_top5_diff = max(
            abs(float(last_logits[tid]) - float(val))
            for tid, val in zip(hf_top5_idx, hf_top5_val)
        )
        assert top5_idx[0] == hf_top5_idx[0], (
            f"Case {idx} top-1 token mismatch: local={top5_idx} ({top5_val}) "
            f"vs hf={hf_top5_idx} ({hf_top5_val})"
        )
        assert max_top5_diff <= 1.5, (
            f"Case {idx} top-5 logit drift too large: {max_top5_diff:.4f}"
        )

        engine.reset_cache(
            StaticKVCacheConfig(max_batch_size=1, max_cache_len=max_cache_len)
        )
        gen_len = len(case["generated_token_ids"])
        raw_gen = _generate_greedy(engine, local_ids, max_new_tokens=gen_len)
        local_gen = []
        for tid in raw_gen:
            local_gen.append(tid)
            if tid in eos_ids:
                break

        exact = local_gen == case["generated_token_ids"]
        if exact:
            exact_matches += 1
        else:
            raise AssertionError(
                f"Case {idx} (seq_len={len(local_ids)}) failed exact greedy match:\n"
                f"  local={local_gen}\n  hf   ={case['generated_token_ids']}"
            )
        prefix_len = next(
            (
                k
                for k, (a, b) in enumerate(zip(local_gen, case["generated_token_ids"]))
                if a != b
            ),
            min(len(local_gen), len(case["generated_token_ids"])),
        )
        status = "PASS" if exact else "NEAR-TIE"
        print(
            f"[E2B {status}] case={idx:02d} seq_len={len(local_ids)} gen_len={len(local_gen)} "
            f"prefix={prefix_len}/{gen_len} top1={top5_idx[0]} top5_max_diff={max_top5_diff:.4f}",
            flush=True,
        )

    min_exact = len(cases)
    assert exact_matches >= min_exact, (
        f"Too few exact E2B greedy matches: {exact_matches}/{len(cases)} (expected >= {min_exact})"
    )
    print(
        f"[E2B SUMMARY] {exact_matches}/{len(cases)} exact greedy matches, {len(cases)}/{len(cases)} top1 & input_ids exact."
    )

    del engine


def verify_zero_cpu_fallback(model_dir: str, device_name: str = "metax") -> None:
    env = os.environ.copy()
    env["INFINI_OPS_TRACE_CALLS"] = "1"
    with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
        config = json.load(f)
    text = config.get("text_config", config)
    shared = text.get("num_kv_shared_layers", 0)
    if shared:
        env["INFINI_OPS_TRACE_CALLS_DETAILED"] = "1"
    snippet = f"""
import torch
from infinilm import _core as infinicore
from infinilm.cache import StaticKVCacheConfig
from infinilm.distributed import DistConfig
from infinilm.infer_engine import GenerationConfig, InferEngine
from infinilm.modeling_utils import load_model_state_dict_by_file

dev = infinicore.device({device_name!r}, 0)
engine = InferEngine(
    {model_dir!r},
    device=dev,
    distributed_config=DistConfig(1),
    cache_config=StaticKVCacheConfig(max_batch_size=1, max_cache_len=256),
    attention_backend="default",
)
load_model_state_dict_by_file(engine, {model_dir!r}, dtype=engine.dtype)
print("TRACE_FORWARD_BEGIN", flush=True)
inp = infinicore.from_list([[2, 105, 2364, 107]], dtype=infinicore.int64)
engine.generate(
    inp,
    GenerationConfig(max_new_tokens=4, eos_token_id=[], top_k=1, top_p=1.0, temperature=0.0, stop_on_eos=False),
    _measure_and_log_time=False,
)
print("TRACE_FORWARD_END", flush=True)
"""
    proc = subprocess.run(
        [sys.executable, "-c", snippet],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=True,
    )
    output = proc.stdout
    begin = output.find("TRACE_FORWARD_BEGIN")
    end = output.find("TRACE_FORWARD_END")
    assert begin != -1 and end != -1 and end > begin, "Trace markers missing"
    forward_trace = output[begin:end]
    if shared:
        # Inspect prefill only. Decode also has one row but never narrows a
        # multi-token residual, so it cannot exercise this stride regression.
        width = text["hidden_size"]
        cropped = []
        marker = "[INFINI_OPS_TRACE_CALLS_DETAILED]"
        for line in forward_trace.splitlines():
            if marker not in line:
                continue
            event = json.loads(line.split(marker, 1)[1])
            if event["operator_name"] == "Argmax":
                break
            if event["operator_name"] == "RmsNorm":
                x = event["tensors"][0]
                if x["shape"] == [1, 1, width]:
                    cropped.append(x["strides"])
        assert len(cropped) >= shared, "missing shared-layer prefill queries"
        assert all(s == [width, width, 1] for s in cropped), cropped

    events = []
    cpu_events = []
    for line in forward_trace.splitlines():
        marker = "[INFINI_OPS_TRACE_CALLS]"
        pos = line.find(marker)
        if pos == -1:
            continue
        payload = json.loads(line[pos + len(marker) :].strip())
        events.append(payload)
        if str(payload.get("device_type", "")).lower() == "cpu":
            cpu_events.append(payload)

    assert len(events) > 0, "No [INFINI_OPS_TRACE_CALLS] events recorded during forward"
    assert not cpu_events, (
        f"Detected CPU fallback ops during Gemma 4 forward: {cpu_events}"
    )
    op_names = sorted({ev.get("operator_name", "?") for ev in events})
    print(f"[TRACE PASS] {len(events)} MetaX op calls, 0 CPU calls. Ops: {op_names}")


def verify_synthetic_31b(
    hf_ref_python: str = DEFAULT_HF_REF_PYTHON, device_name: str = "metax"
) -> None:
    if not os.path.exists(hf_ref_python):
        raise RuntimeError(f"HF reference python not found: {hf_ref_python}")

    with tempfile.TemporaryDirectory(prefix="gemma4_synth31b_") as tmpdir:
        torch.manual_seed(42)
        config = {
            "architectures": ["Gemma4ForConditionalGeneration"],
            "model_type": "gemma4",
            "tie_word_embeddings": True,
            "torch_dtype": "bfloat16",
            "text_config": {
                "model_type": "gemma4_text",
                "vocab_size": 128,
                "hidden_size": 256,
                "intermediate_size": 512,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "num_global_key_value_heads": 2,
                "head_dim": 256,
                "global_head_dim": 512,
                "sliding_window": 8,
                "num_kv_shared_layers": 0,
                "hidden_size_per_layer_input": 0,
                "attention_k_eq_v": True,
                "attention_bias": False,
                "use_double_wide_mlp": False,
                "rms_norm_eps": 1e-6,
                "max_position_embeddings": 128,
                "final_logit_softcapping": 30.0,
                "hidden_activation": "gelu_pytorch_tanh",
                "tie_word_embeddings": True,
                "layer_types": ["sliding_attention", "full_attention"],
                "rope_parameters": {
                    "sliding_attention": {
                        "rope_theta": 10000.0,
                        "rope_type": "default",
                    },
                    "full_attention": {
                        "rope_theta": 1000000.0,
                        "rope_type": "proportional",
                        "partial_rotary_factor": 0.25,
                    },
                },
            },
        }
        with open(os.path.join(tmpdir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)

        def rand_w(*shape):
            return (torch.randn(*shape, dtype=torch.float32) * 0.04).to(torch.bfloat16)

        def norm_w(dim):
            return (1.0 + 0.05 * torch.randn(dim, dtype=torch.float32)).to(
                torch.bfloat16
            )

        weights = {
            "model.language_model.embed_tokens.weight": rand_w(128, 256),
            "model.language_model.norm.weight": norm_w(256),
        }
        for i, lt in enumerate(config["text_config"]["layer_types"]):
            prefix = f"model.language_model.layers.{i}"
            hdim = 256 if lt == "sliding_attention" else 512
            weights[f"{prefix}.input_layernorm.weight"] = norm_w(256)
            weights[f"{prefix}.post_attention_layernorm.weight"] = norm_w(256)
            weights[f"{prefix}.pre_feedforward_layernorm.weight"] = norm_w(256)
            weights[f"{prefix}.post_feedforward_layernorm.weight"] = norm_w(256)
            weights[f"{prefix}.layer_scalar"] = torch.tensor(
                [0.85 + 0.1 * i], dtype=torch.bfloat16
            )
            weights[f"{prefix}.mlp.gate_proj.weight"] = rand_w(512, 256)
            weights[f"{prefix}.mlp.up_proj.weight"] = rand_w(512, 256)
            weights[f"{prefix}.mlp.down_proj.weight"] = rand_w(256, 512)
            weights[f"{prefix}.self_attn.q_proj.weight"] = rand_w(4 * hdim, 256)
            weights[f"{prefix}.self_attn.k_proj.weight"] = rand_w(2 * hdim, 256)
            if lt == "sliding_attention":
                weights[f"{prefix}.self_attn.v_proj.weight"] = rand_w(2 * hdim, 256)
            weights[f"{prefix}.self_attn.o_proj.weight"] = rand_w(256, 4 * hdim)
            weights[f"{prefix}.self_attn.q_norm.weight"] = norm_w(hdim)
            weights[f"{prefix}.self_attn.k_norm.weight"] = norm_w(hdim)

        save_file(weights, os.path.join(tmpdir, "model.safetensors"))

        prompt_ids = [2, 11, 27, 45, 63, 79, 92, 15, 38, 54, 71, 88]
        hf_script = f"""
import json, torch
from transformers import Gemma4ForConditionalGeneration, Gemma4Config
cfg = Gemma4Config.from_pretrained({tmpdir!r})
m = Gemma4ForConditionalGeneration.from_pretrained({tmpdir!r}, config=cfg, torch_dtype=torch.bfloat16, device_map='cpu')
m.eval()
inp = torch.tensor([{prompt_ids!r}], dtype=torch.long)
with torch.no_grad():
    logits = m(input_ids=inp, use_cache=False).logits[0, -1, :].float()
    top5 = torch.topk(logits, 5)
    gen = m.generate(input_ids=inp, do_sample=False, max_new_tokens=8, eos_token_id=None)
print(json.dumps({{
    'top5_ids': top5.indices.tolist(),
    'top5_vals': [float(v) for v in top5.values.tolist()],
    'gen_ids': gen[0, len({prompt_ids!r}):].tolist(),
}}))
"""
        hf_res = json.loads(
            subprocess.check_output([hf_ref_python, "-c", hf_script], text=True).strip()
        )

        infini_dev = infinicore.device(device_name, 0)
        engine = InferEngine(
            tmpdir,
            device=infini_dev,
            distributed_config=DistConfig(1),
            cache_config=StaticKVCacheConfig(max_batch_size=1, max_cache_len=64),
            attention_backend="default",
        )
        load_model_state_dict_by_file(engine, tmpdir, dtype=engine.dtype)

        last_logits = _run_prefill_logits(engine, prompt_ids, infini_dev)
        local_top5 = np.argsort(-last_logits)[:5].tolist()
        local_gen = _generate_greedy(engine, prompt_ids, max_new_tokens=8)
        del engine

        assert local_top5[0] == hf_res["top5_ids"][0], (
            f"Synthetic 31B top1 mismatch: local={local_top5} vs hf={hf_res['top5_ids']}"
        )
        assert local_gen == hf_res["gen_ids"], (
            f"Synthetic 31B greedy mismatch: local={local_gen} vs hf={hf_res['gen_ids']}"
        )
        print(
            f"[SYNTH-31B PASS] top5_local={local_top5} top5_hf={hf_res['top5_ids']} gen={local_gen}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Gemma 4 Milestone 1 verification")
    parser.add_argument(
        "--mode",
        choices=["all", "e2b", "trace", "synthetic-31b"],
        default="all",
    )
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--ref-json", default=DEFAULT_REF_JSON)
    parser.add_argument("--hf-ref-python", default=DEFAULT_HF_REF_PYTHON)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-cache-len", type=int, default=2048)
    parser.add_argument("--device", default="metax")
    args = parser.parse_args()

    if args.mode in ("all", "e2b"):
        verify_e2b(
            args.model_dir,
            args.ref_json,
            limit=args.limit,
            max_cache_len=args.max_cache_len,
            device_name=args.device,
        )
    if args.mode in ("all", "trace"):
        verify_zero_cpu_fallback(args.model_dir, device_name=args.device)
    if args.mode in ("all", "synthetic-31b"):
        verify_synthetic_31b(args.hf_ref_python, device_name=args.device)


if __name__ == "__main__":
    main()
