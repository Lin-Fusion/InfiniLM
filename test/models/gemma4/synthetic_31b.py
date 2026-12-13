"""Compare every decoder prefix against eager HF on a small 5:1 Gemma 4."""

import json
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file
from test_gemma4_text import (
    DistConfig,
    InferEngine,
    StaticKVCacheConfig,
    load_model_state_dict_by_file,
)
from test_gemma4_text import infinicore as core
from transformers import Gemma4Config, Gemma4ForConditionalGeneration


def make_model(**text_overrides):
    cfg = Gemma4Config(
        image_token_id=127,
        audio_config=None,
        text_config=dict(
            **text_overrides,
            vocab_size=128,
            hidden_size=256,
            intermediate_size=512,
            num_hidden_layers=6,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_global_key_value_heads=1,
            head_dim=64,
            global_head_dim=128,
            max_position_embeddings=128,
            sliding_window=5,
            hidden_size_per_layer_input=0,
            num_kv_shared_layers=0,
            attention_k_eq_v=True,
            use_bidirectional_attention="vision",
            layer_types=["sliding_attention"] * 5 + ["full_attention"],
            rope_parameters={
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                "full_attention": {
                    "rope_type": "proportional",
                    "rope_theta": 1000000.0,
                    "partial_rotary_factor": 0.25,
                },
            },
        ),
        vision_config=dict(
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=64,
            position_embedding_size=32,
            patch_size=4,
            pooling_kernel_size=2,
            standardize=True,
            use_clipped_linears=False,
        ),
    )
    cfg._attn_implementation = "eager"
    return Gemma4ForConditionalGeneration(cfg).bfloat16().eval()


def inputs(lengths, pixels):
    # HF pads both images to 16 patches. Native input carries only valid grids.
    count = len(lengths)
    ids = [2, 7]
    ranges = []
    for i, patches in enumerate(lengths):
        tokens = patches // 4
        ranges.extend([len(ids), len(ids) + tokens])
        ids.extend([127] * tokens + [10 + i])
    ids.extend([15, 18, 27])
    x = torch.tensor([ids])
    hf = {"input_ids": x}
    native = {}
    if count:
        xy = torch.tensor([[i % 4, i // 4] for i in range(16)])
        positions = xy.repeat(count, 1, 1)
        for i, length in enumerate(lengths):
            positions[i, length:] = -1
        hf.update(
            pixel_values=pixels[:count],
            image_position_ids=positions,
            mm_token_type_ids=(x == 127).long(),
        )
        native.update(
            pixel_values=[
                core.from_torch(pixels[i, :length].reshape(-1, 4, pixels.shape[-1]))
                for i, length in enumerate(lengths)
            ],
            image_position_ids=[
                core.from_torch(xy[:length].T.contiguous()) for length in lengths
            ],
            visual_token_ranges=ranges,
        )
    n = len(ids)
    native.update(
        input_ids=core.from_list(x.masked_fill(x == 127, 0).tolist(), dtype=core.int64),
        position_ids=core.from_list([list(range(n))], dtype=core.int64),
        past_kv_lengths=core.from_list([0], dtype=core.int32),
        total_kv_lengths=core.from_list([n], dtype=core.int32),
        input_offsets=core.from_list([0, n], dtype=core.int32),
        sample_all_positions=True,
        temperature=0.0,
        top_k=1,
        top_p=1.0,
    )
    return hf, native


def device_logits(tensor):
    # Borrow a Torch allocation so the comparison stays on the accelerator.
    assert tensor.device.type == "metax"
    out = torch.empty(
        tuple(tensor.shape),
        device="cuda:0",
        dtype=core.utils.to_torch_dtype(tensor.dtype),
    )
    view = core.lib._infinicore.from_blob(
        out.data_ptr(),
        list(out.shape),
        tensor.dtype._underlying,
        tensor.device._underlying,
        out,
    )
    view.copy_(tensor._underlying)
    torch.cuda.synchronize(out.device)
    return out.float()


@torch.inference_mode()
def main(**text_overrides):
    torch.manual_seed(42)
    model = make_model(**text_overrides)
    pixels = torch.rand(2, 16, 48)
    grids = [(), (16,), (16, 16)]
    samples = [inputs(lengths, pixels) for lengths in grids]
    # A rectangular second image exercises padding removal and pool offsets.
    ragged_hf, ragged_native = inputs((16, 8), pixels)
    weights = {k: v for k, v in model.state_dict().items() if k != "lm_head.weight"}
    # Match the real BF16 checkpoint loader. Module.bfloat16() alone also
    # rounds non-persistent RoPE frequencies that HF initializes in FP32.
    with tempfile.TemporaryDirectory() as path:
        model.save_pretrained(path)
        model = (
            Gemma4ForConditionalGeneration.from_pretrained(
                path, dtype=torch.bfloat16, attn_implementation="eager"
            )
            .eval()
            .to("cuda:0")
        )
    expected = []
    generated = []
    for hf, _ in samples:
        hf = {k: v.to("cuda:0") for k, v in hf.items()}
        out = model(**hf, use_cache=False, output_hidden_states=True)
        hidden = out.hidden_states
        logits = []
        for h in hidden[1:-1]:
            y = model.lm_head(model.model.language_model.norm(h))
            cap = model.config.text_config.final_logit_softcapping
            if cap:
                y = (y / cap).tanh() * cap
            logits.append(y.float())
        expected.append(logits + [out.logits.float()])
        tokens = model.generate(**hf, do_sample=False, max_new_tokens=8, use_cache=True)
        generated.append(tokens[0, hf["input_ids"].shape[1] :].tolist())
    ragged_ref = model(
        **{k: v.to("cuda:0") for k, v in ragged_hf.items()}, use_cache=False
    ).logits.float()
    config = model.config.to_dict()
    config["architectures"] = ["Gemma4ForConditionalGeneration"]
    config["dtype"] = "bfloat16"
    text = config["text_config"]
    overrides = text["per_layer_config"]
    for depth in range(1, text["num_hidden_layers"] + 1):
        with tempfile.TemporaryDirectory() as path:
            # Keep the serialized overrides for just the layers in this prefix.
            text["per_layer_config"] = {
                k: v for k, v in overrides.items() if int(k) < depth
            }
            text["num_hidden_layers"] = depth
            text["layer_types"] = model.config.text_config.layer_types[:depth]
            Path(path, "config.json").write_text(json.dumps(config))
            save_file(
                {
                    k: v
                    for k, v in weights.items()
                    if not k.startswith("model.language_model.layers.")
                    or int(k.split(".")[3]) < depth
                },
                str(Path(path, "model.safetensors")),
            )
            engine = InferEngine(
                path,
                device=core.device("metax", 0),
                distributed_config=DistConfig(1),
                cache_config=StaticKVCacheConfig(max_batch_size=1, max_cache_len=64),
                attention_backend="default",
            )
            load_model_state_dict_by_file(engine, path, dtype=engine.dtype)
            for count, (_, native) in enumerate(samples):
                actual = device_logits(engine.forward_raw(**native)["logits"])
                ref = expected[count][depth - 1]
                print(depth, count, (actual - ref).abs().max().item(), flush=True)
                torch.testing.assert_close(actual, ref, atol=0.15, rtol=0.05)
                if depth == 6:
                    tokens = [int(actual[0, -1].argmax())]
                    for step in range(len(generated[count]) - 1):
                        pos = actual.shape[1] + step
                        result = engine.forward_raw(
                            core.from_list([[tokens[-1]]], dtype=core.int64),
                            position_ids=core.from_list([[pos]], dtype=core.int64),
                            past_kv_lengths=core.from_list([pos], dtype=core.int32),
                            total_kv_lengths=core.from_list(
                                [pos + 1], dtype=core.int32
                            ),
                            input_offsets=core.from_list([0, 1], dtype=core.int32),
                            sample_all_positions=False,
                            temperature=0.0,
                            top_k=1,
                            top_p=1.0,
                        )
                        tokens.append(int(device_logits(result["logits"]).argmax()))
                    print("greedy", count, tokens, generated[count], flush=True)
                    assert tokens == generated[count]
                if len(grids[count]) == 2:
                    changed = pixels.clone()
                    changed[1] = 1 - changed[1]
                    other = device_logits(
                        engine.forward_raw(**inputs(grids[count], changed)[1])["logits"]
                    )
                    assert torch.equal(actual[:, :7], other[:, :7])
                    assert not torch.equal(actual[:, 7:], other[:, 7:])
                    if depth == 6:
                        ragged = device_logits(
                            engine.forward_raw(**ragged_native)["logits"]
                        )
                        torch.testing.assert_close(
                            ragged, ragged_ref, atol=0.15, rtol=0.05
                        )
                        assert torch.equal(actual[:, :7], ragged[:, :7])
            del engine


if __name__ == "__main__":
    main()
