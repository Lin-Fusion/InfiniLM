from types import SimpleNamespace
from unittest.mock import patch

import pytest
from infinilm.modeling_utils import _remap_gemma4
from infinilm.processors import gemma4_processor as processor


@pytest.mark.parametrize(
    "config", [{}, {"audio_config": None}, {"audio_config": {}, "has_audio": False}]
)
def test_no_audio_rejected_before_extractor(config):
    with (
        patch.object(
            processor.AutoConfig,
            "from_pretrained",
            return_value=SimpleNamespace(**config),
        ),
        patch.object(
            processor.AutoProcessor,
            "from_pretrained",
            return_value=SimpleNamespace(tokenizer=None),
        ),
    ):
        model = processor.Gemma4Processor("unused")
    assert not model.supports_audio
    with pytest.raises(ValueError, match="no audio encoder"):
        model("prompt", audios=["unused.wav"])


@pytest.mark.parametrize("defer", [False, True])
def test_shared_filter_and_tied_head(defer):
    key = "model.language_model.layers.{}.self_attn.k_proj.weight"
    state = {key.format(0): 1, key.format(1): 2, "lm_head.weight": 3}
    cfg = {"num_hidden_layers": 2, "num_kv_shared_layers": 1}
    assert _remap_gemma4(state, {"text_config": cfg}, defer) == {key.format(0): 1}
    assert _remap_gemma4(state, {"tie_word_embeddings": False}, defer) == state
    for idx in ("-1", "bad", "2"):
        with pytest.raises(ValueError):
            _remap_gemma4({key.format(idx): 1}, cfg)


@pytest.mark.parametrize("shared", [-1, 2, 3, True, 0.5])
def test_invalid_shared_count(shared):
    with pytest.raises(ValueError):
        _remap_gemma4({}, {"num_hidden_layers": 2, "num_kv_shared_layers": shared})
