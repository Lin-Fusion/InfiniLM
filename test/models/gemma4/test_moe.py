"""Check HF packed experts, shared FFN isolation and C550 text / image decode."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from infinilm.modeling_utils import _remap_gemma4


def test_packed_experts():
    cfg = dict(
        enable_moe_block=True,
        num_hidden_layers=2,
        hidden_size=32,
        num_experts=5,
        top_k_experts=2,
        moe_intermediate_size=17,
    )
    prefix = "model.language_model.layers.1."
    shared = prefix + "mlp.gate_proj.weight"
    key = prefix + "experts.gate_up_proj"
    weight = SimpleNamespace(shape=(5, 34, 32))
    shard = {key: weight, shared: object()}
    mapped = _remap_gemma4(shard, cfg)
    assert mapped == {
        prefix + "moe.experts.gate_up_proj": weight,
        shared: shard[shared],
    }
    for invalid in (
        {"enable_moe_block": False},
        {"enable_moe_block": "true"},
        {"enable_moe_block": None},
        {"top_k_experts": 0},
        {"top_k_experts": 6},
        {"num_experts": 6},
        {"moe_intermediate_size": 18},
        {"num_hidden_layers": 1},
    ):
        with pytest.raises(ValueError):
            _remap_gemma4(shard, {**cfg, **invalid})


@pytest.mark.skipif(
    not os.getenv("GEMMA4_MOE_MODEL"),
    reason="set GEMMA4_MOE_MODEL to the official model directory",
)
def test_checkpoint():
    from check_31b import checkpoint_keys

    root = Path(os.environ["GEMMA4_MOE_MODEL"])
    cfg = json.loads((root / "config.json").read_text())["text_config"]
    assert cfg["enable_moe_block"]
    assert (cfg["num_experts"], cfg["top_k_experts"]) == (128, 8)
    expected = set()
    for layer in range(cfg["num_hidden_layers"]):
        prefix = f"model.language_model.layers.{layer}."
        expected.update(
            prefix + name
            for name in (
                "moe.router.scale",
                "moe.router.proj.weight",
                "moe.router.per_expert_scale",
                "moe.experts.gate_up_proj",
                "moe.experts.down_proj",
                "moe.pre_feedforward_layernorm_2.weight",
                "moe.post_feedforward_layernorm_1.weight",
                "moe.post_feedforward_layernorm_2.weight",
                "mlp.gate_proj.weight",
                "mlp.up_proj.weight",
                "mlp.down_proj.weight",
            )
        )
    actual = checkpoint_keys(root)
    assert expected == {
        k
        for k in actual
        if k.startswith("model.language_model.layers.")
        and (".moe." in k or ".mlp." in k)
    }


@pytest.mark.skipif(
    os.getenv("GEMMA4_METAX") != "1", reason="requires C550 and native extension"
)
def test_moe_generation():
    from synthetic_31b import main as verify_model

    verify_model(
        enable_moe_block=True, num_experts=16, top_k_experts=3, moe_intermediate_size=96
    )


def test_packed_expert_identity():
    import torch

    config = dict(
        enable_moe_block=True,
        num_hidden_layers=2,
        hidden_size=4,
        num_experts=12,
        top_k_experts=2,
        moe_intermediate_size=3,
    )
    for layer in (1, 0):
        prefix = f"model.language_model.layers.{layer}."
        packed = torch.arange(12 * 6 * 4).view(12, 6, 4) + 1000 * layer
        mapped = _remap_gemma4(
            {prefix + "experts.gate_up_proj": packed}, config, defer_tie=True
        )
        value = mapped[prefix + "moe.experts.gate_up_proj"]
        assert value is packed
        for expert in (2, 10):
            assert value[expert, 0, 0] == 1000 * layer + expert * 24
            assert value[expert, 3, 0] == 1000 * layer + expert * 24 + 12


@pytest.mark.parametrize("shape", [(11, 6, 4), (12, 4, 6)])
def test_expert_shape_error(shape):
    config = dict(
        enable_moe_block=True,
        num_hidden_layers=2,
        hidden_size=4,
        num_experts=12,
        top_k_experts=2,
        moe_intermediate_size=3,
    )
    key = "model.language_model.layers.1.experts.gate_up_proj"
    with pytest.raises(ValueError) as exc:
        _remap_gemma4({key: SimpleNamespace(shape=shape)}, config)
    assert key in str(exc.value)
    assert "expected (12, 6, 4)" in str(exc.value)
    assert f"actual {shape}" in str(exc.value)


@pytest.mark.parametrize("index", ["01", "\u0661", "-1", "2", ""])
def test_expert_layer_index(index):
    config = dict(
        enable_moe_block=True,
        num_hidden_layers=2,
        hidden_size=4,
        num_experts=12,
        top_k_experts=2,
        moe_intermediate_size=3,
    )
    key = f"model.language_model.layers.{index}.router.per_expert_scale"
    with pytest.raises(ValueError, match="layer index"):
        _remap_gemma4({key: SimpleNamespace(shape=(12,))}, config)


@pytest.mark.skipif(
    os.getenv("GEMMA4_METAX") != "1", reason="requires C550 and native extension"
)
@pytest.mark.parametrize(
    "duplicate", [False, True], ids=["missing_scale", "duplicate_shard"]
)
def test_moe_streaming_errors(tmp_path, duplicate):
    from infinilm import _core as core
    from infinilm.cache import StaticKVCacheConfig
    from infinilm.distributed import DistConfig
    from infinilm.infer_engine import InferEngine
    from infinilm.modeling_utils import load_model_state_dict_by_file
    from safetensors.torch import save_file
    from synthetic_31b import make_model

    model = make_model(
        enable_moe_block=True, num_experts=4, top_k_experts=2, moe_intermediate_size=32
    )
    config = model.config.to_dict()
    config.update(architectures=["Gemma4ForConditionalGeneration"], dtype="bfloat16")
    (tmp_path / "config.json").write_text(json.dumps(config))
    weights = dict(model.state_dict())
    weights.pop("lm_head.weight", None)
    key = "model.language_model.layers.0.router.per_expert_scale"
    if not duplicate:
        del weights[key]
    save_file(weights, str(tmp_path / "a.safetensors"))
    index = dict.fromkeys(weights, "a.safetensors")
    if duplicate:
        save_file({key: weights[key]}, str(tmp_path / "b.safetensors"))
        index[key] = "b.safetensors"
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": index})
    )
    engine = InferEngine(
        str(tmp_path),
        device=core.device("metax", 0),
        distributed_config=DistConfig(1),
        cache_config=StaticKVCacheConfig(max_batch_size=1, max_cache_len=64),
        attention_backend="default",
    )
    with pytest.raises(RuntimeError) as exc:
        load_model_state_dict_by_file(engine, str(tmp_path), dtype=engine.dtype)
    assert ("Duplicate" if duplicate else "Missing") in str(exc.value)
    assert "layers.0.moe.router.per_expert_scale" in str(exc.value)


@pytest.mark.skipif(
    os.getenv("GEMMA4_METAX") != "1", reason="requires C550 and native extension"
)
def test_native_moe_layer(tmp_path):
    """Exercise the built layer, including non-finite placeholders on two logical partitions."""
    import subprocess
    import sysconfig

    import _infinilm

    root = Path(__file__).resolve().parents[3]
    prefix = Path(os.environ["INFINI_ROOT"])
    binary = tmp_path / "moe_device"
    subprocess.run(
        [
            os.getenv("CXX", "c++"),
            "-std=c++17",
            "-pthread",
            "-Icsrc",
            "-Ithird_party/json/include",
            "-Ithird_party/spdlog/include",
            f"-I{prefix}/include",
            f"-I{prefix}/include/infiniccl",
            str(Path(__file__).with_name("test_moe_device.cpp")),
            _infinilm.__file__,
            f"-L{root}/python/infinilm/_lib",
            "-linfinilm_runtime",
            f"-L{prefix}/lib",
            "-linfiniccl",
            "-linfinirt",
            "-linfiniops",
            f"-L{sysconfig.get_config_var('LIBDIR')}",
            f"-lpython{sysconfig.get_config_var('VERSION')}",
            "-o",
            str(binary),
        ],
        cwd=root,
        check=True,
    )
    subprocess.run([str(binary)], check=True, timeout=120)
