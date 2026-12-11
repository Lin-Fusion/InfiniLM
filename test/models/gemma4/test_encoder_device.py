"""Audit Torch tensor placement inside both Gemma 4 encoders on the C550."""

import argparse
from collections import Counter

import numpy as np
import torch
from infinilm.processors.gemma4_media import Gemma4MediaEncoder
from infinilm.processors.gemma4_processor import Gemma4Processor
from PIL import Image
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves


class EncoderDeviceAudit(TorchDispatchMode):
    def __init__(self, device):
        super().__init__()
        self.device = device
        self.operations = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        tensors = [
            t for t in tree_leaves((args, kwargs)) if isinstance(t, torch.Tensor)
        ]
        assert all(t.device == self.device for t in tensors), (
            func,
            [t.device for t in tensors],
        )
        result = func(*args, **kwargs)
        for t in tree_leaves(result):
            if isinstance(t, torch.Tensor):
                assert t.device == self.device, (func, t.device)
        self.operations[str(func)] += 1
        return result


def verify(directory):
    device = torch.device("cuda", 0)
    processor = Gemma4Processor(directory)
    for modality, content_type, kwargs in (
        ("vision", "image", dict(images=[Image.new("RGB", (96, 64))])),
        ("audio", "audio", dict(audios=[np.zeros(8000, dtype=np.float32)])),
    ):
        encoder = Gemma4MediaEncoder(directory, processor.config, modality, device)
        prompt = processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": content_type},
                        {"type": "text", "text": "Describe."},
                    ],
                }
            ],
            add_generation_prompt=True,
            tokenize=False,
        )
        batch = processor(prompt, return_tensors="pt", **kwargs).to(device)
        with EncoderDeviceAudit(device) as audit:
            result = encoder(batch, modality)
        assert result.shape[0] > 0 and result.device == device
        print(
            f"{modality} {result.shape} {result.device} {sum(audit.operations.values())} ATen calls"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    verify(parser.parse_args().model)
