# Gemma 4 E2B on MetaX C550

The tested configuration uses BF16, a single C550, static attention, batch size one and greedy generation. The text engine reads the Gemma 4 text configuration from the checkpoint. E4B and 31B require independent correctness runs. The MoE decoder and the separate Unified architecture are outside this implementation.

## Computation and reference semantics

The reference is Transformers 5.24.1, in `src/transformers/models/gemma4/modeling_gemma4.py` and `processing_gemma4.py`.

| Component | Reference operation | Input and output contract | Implementation |
|---|---|---|---|
| Hybrid attention | Gemma4TextAttention | BF16 hidden states [B,S,H] and integer positions. Sliding layers attend to the preceding window including the current token. Global layers attend to all preceding tokens. | InfiniOps grouped Q/K/V, static per-layer KV storage. Shared layers read the preceding producer with the same attention type. |
| Rotary embedding | Gemma4TextRotaryEmbedding | Integer positions, BF16 queries and keys. Both halves use paired rotation. The unrotated part of a proportional head has zero frequency. | The MACA kernel builds a packed [positions,head_dim] cosine/sine table on the C550. InfiniOps applies RotaryEmbedding. |
| Per-layer embeddings | Gemma4TextModel.get_per_layer_inputs and project_per_layer_inputs | Token IDs [B,S] and projected hidden states produce BF16 [B,S,L,D]. Media positions use the pad token for the identity component. | A packed lookup has independent columns for each layer. Each decoder layer consumes its own slice. |
| Vision | Gemma4Model.get_image_features | Patch values and integer 2-D positions. Padding coordinates are −1. The tower and projector return BF16 [valid soft tokens,H]. | Native C++ projects the patch grid, adds learned axial positions, runs the encoder, pools features and projects each image. |
| Audio | Gemma4Model.get_audio_features | Features [B,T,F] and valid-frame mask [B,T]. The encoder output mask selects valid projected soft tokens. | The processor packs valid frames. Native C++ runs subsampling, local relative attention, Conformer blocks and both output projections. |
| Input merge | Gemma4Model.forward | Ordered soft-token spans in the prefill row and BF16 [span length,H] features. | The worker copies device features directly into their embedding slices before the PLE projection. It checks shape, dtype, device and bounds. |

The C++ loader maps language weights, resolves tied embeddings and skips redundant shared-KV projections. Native weight finalization includes each configured tower and projector. Diagnostics use host-side reads to compare final results. The model's device paths use the C550.

## Build and reproduce

Use the submodules pinned by InfiniLM. Build InfiniRT with `WITH_CPU=ON` for host input allocation and `WITH_METAX=ON` for the worker. Build InfiniCCL with `WITH_METAX=ON` and `WITH_MCCL=ON`. For InfiniOps, set `WITH_METAX=ON`, `INFINI_RT_ROOT` to the common prefix and `INFINI_OPS_OPS` to the absolute path of `test/models/gemma4/ops_metax_gemma4.json`. Use the same installed prefix as `INFINI_ROOT` when building InfiniLM.

Set `MACA_PATH` to the installed SDK and include its `include` and `tools/cu-bridge/include` directories in `CPATH`. The tested environment used MACA 3.10.2.6, vendor PyTorch 2.10.0, Transformers 5.24.1, soundfile and soxr. The reference test also uses accelerate. Build the Python extension following the repository README and select the C++ ABI used by the installed PyTorch.

From the source directory, set `MODEL` to the checkpoint directory and run:

```sh
python test/models/gemma4/test_e2b_generation.py --max-new-tokens 4 --model "$MODEL" --results /tmp/gemma4-reference.json --reference
INFINI_OPS_TRACE_CALLS=1 python test/models/gemma4/test_e2b_generation.py --max-new-tokens 4 --model "$MODEL" --results /tmp/gemma4-reference.json
python test/models/gemma4/test_encoder_device.py --model "$MODEL"
```

The generation test checks the input IDs and greedy output IDs for 20 text prompts, a single image, two images and two audio lengths. The native generation test also disallows HF model initialization. The separate encoder test audits the HF reference only. See [the operator and numerical report](gemma4-media-migration.md) for native parity probes.
