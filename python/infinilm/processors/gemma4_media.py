"""Gemma 4 encoder outputs follow Transformers Gemma4Model.get_{image,audio}_features."""

from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoModel
from transformers.models.gemma4.modeling_gemma4 import Gemma4MultimodalEmbedder


class Gemma4MediaEncoder(torch.nn.Module):
    def __init__(self, directory, config, modality, device):
        super().__init__()
        tower_config = getattr(config, modality + "_config")
        if tower_config is None:
            raise ValueError(f"This checkpoint has no {modality} encoder")
        tower_config._attn_implementation = "eager"
        with torch.device(device):
            self.tower = AutoModel.from_config(tower_config)
            self.projection = Gemma4MultimodalEmbedder(tower_config, config.text_config)
        self.device = device
        self.dtype = config.text_config.dtype or torch.bfloat16
        self.to(dtype=self.dtype)
        # Only materialize tensors owned by this encoder. The language model
        # uses the native InfiniLM checkpoint loader.
        prefixes = {
            f"model.{modality}_tower.": "tower.",
            f"model.embed_{modality}.": "projection.",
        }
        state = {}
        for shard in sorted(Path(directory).glob("*.safetensors")):
            with safe_open(shard, framework="pt", device="cpu") as reader:
                for key in reader.keys():
                    for prefix, owner in prefixes.items():
                        if key.startswith(prefix):
                            dest = owner + key[len(prefix) :]
                            if dest in state:
                                raise ValueError(f"Duplicate encoder weight {key}")
                            state[dest] = reader.get_tensor(key)
        self.load_state_dict(state, strict=True)
        self.eval()

    @torch.inference_mode()
    def forward(self, batch, modality):
        if modality == "vision":
            encoded = self.tower(
                pixel_values=batch["pixel_values"].to(self.device, self.dtype),
                pixel_position_ids=batch["image_position_ids"].to(self.device),
                return_dict=True,
            )
            return self.projection(inputs_embeds=encoded.last_hidden_state)
        encoded = self.tower(
            batch["input_features"].to(self.device, self.dtype),
            batch["input_features_mask"].to(self.device),
            return_dict=True,
        )
        projected = self.projection(inputs_embeds=encoded.last_hidden_state)
        return projected[encoded.attention_mask]
