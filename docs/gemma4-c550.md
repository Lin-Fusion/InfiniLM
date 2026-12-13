# Gemma 4 on MetaX C550

The tested configuration uses BF16, a single C550, static attention, batch size one and greedy generation. The text engine reads the Gemma 4 text configuration from the checkpoint. The decoder selects dense or routed FFNs from text_config. Validate each checkpoint independently. Unified is a separate architecture.

## Computation and reference semantics

The reference is Transformers 5.24.1, in `src/transformers/models/gemma4/modeling_gemma4.py` and `processing_gemma4.py`.

| Component | Reference operation | Input and output contract | Implementation |
|---|---|---|---|
| Hybrid attention | Gemma4TextAttention | BF16 hidden states [B,S,H] and integer positions. Sliding layers attend to the preceding window including the current token. Global layers attend to all preceding tokens. | InfiniOps grouped Q/K/V, static per-layer KV storage. Shared layers read the preceding producer with the same attention type. |
| Rotary embedding | Gemma4TextRotaryEmbedding | Integer positions, BF16 queries and keys. Both halves use paired rotation. The unrotated part of a proportional head has zero frequency. | Device Fill, Mul, Pow, Sin, Cos and Cast build the packed [positions,head_dim] cosine/sine cache. Text attention gathers the cache by position and rounds each product to the model dtype before addition, as in Transformers apply_rotary_pos_emb. In gemma4_vision.cpp the model splits the head into two axes, calls rotate_text from gemma4_rope.cpp with x and y positions, then copies both rotated slices back into the head. |
| Per-layer embeddings | Gemma4TextModel.get_per_layer_inputs and project_per_layer_inputs | Token IDs [B,S] and projected hidden states produce BF16 [B,S,L,D]. Media positions use the pad token for the identity component. | A packed lookup has independent columns for each layer. Each decoder layer consumes its own slice. |
| Vision | Gemma4Model.get_image_features | Patch values and integer 2-D positions. Padding coordinates are −1. The tower and projector return BF16 [valid soft tokens,H]. | The encoder keeps a separate attention batch per image and masks padded keys. Pooling reads each valid raster and writes one packed sequence of valid features in image order. |
| Audio | Gemma4Model.get_audio_features | Features [B,T,F] and valid-frame mask [B,T]. The encoder output mask selects valid projected soft tokens. | The processor packs valid frames. Native C++ runs subsampling, local relative attention, Conformer blocks and both output projections. |
| Input merge | Gemma4Model.forward | Ordered soft-token spans in the prefill row and BF16 [span length,H] features. | The worker copies device features directly into their embedding slices before the PLE projection. It checks shape, dtype, device and bounds. |

In python/infinilm/modeling_utils.py, _remap_gemma4 removes redundant shared K/V weights and the tied output head. The C++ head uses the embedding directly. gemma4_for_conditional_generation.cpp allocates StaticKVCache tensors only for producer layers. Native weight finalization includes each configured tower and projector. Diagnostics use host-side reads to compare final results. The model's device paths use the C550.

## Routed feed-forward blocks

The reference is Transformers 5.24.1 in `src/transformers/models/gemma4/modeling_gemma4.py` for the decoder and router, and `src/transformers/integrations/moe.py` for batched expert accumulation. Let T be flattened token count, H the hidden size, E the routed expert count, K the selected count and I the expert intermediate width.

| Native path | Reference | Inputs | Outputs and contract |
|---|---|---|---|
| Gemma4MoE::forward | Gemma4TextRouter.forward | BF16 residual [T,H], scale [H], projection [E,H], expert scale [E] | Scale-free RMSNorm, feature scaling and H^(-1/2), BF16 projection, FP32 softmax. TopkSoftmax returns normalized FP32 [T,K] weights and int64 [T,K] IDs. Take applies expert scales after normalization. Equal scores use the provider tie order. |
| Gemma4MoE::experts | Gemma4TextExperts.forward and batched_mm_experts_forward | Separately normalized BF16 [T,H], selected IDs and weights, BF16 gate/up [E,2I,H] and down [E,H,I] | Embedding selects contiguous matrix tiles on device. Gemm, tanh GELU and Mul compute the gated FFN. FP32 weighting and Sum over K precede conversion to BF16 [T,H]. |
| Gemma4TextDecoderLayer::forward | Gemma4TextDecoderLayer.forward | Shared MLP output and routed residual input [B,S,H] | Separate post norms for shared and routed outputs, then addition, common post norm and residual. The shared MLP runs once outside routing. |
| _remap_gemma4_experts | Gemma4TextExperts and Gemma4TextRouter state dict | Layer-scoped packed weights, scales and branch norms | Prefix routed parameters and branch norms with `moe.`, preserve shared `mlp.` keys and packed layout. Require canonical ASCII decimal layer indices in range for expert remapping and shared K/V filtering. Shape errors include the key and both expected and actual dimensions. Reject expert weights in dense mode. Native finalization checks missing and unexpected keys. |

The native weight store keeps each rank's packed expert bank resident across prefill and decode. Each layer caches the device tile offsets and, for local-allreduce, the global-to-local expert index and ownership mask. The gather batch uses the packed weight element size and matrix dimensions to target a 256 MiB gate/up temporary, with a minimum of one token per batch. Routing uses the pre-MLP residual at every step. Tokens do not reuse an earlier routing decision. Attention uses the standard StaticKVCache.

The local-allreduce backend requires equal expert partitions on the TP group. Every rank computes global routing. Take maps each global ID to a local index and an integer ownership bit. Remote slots still execute a placeholder at local index zero. Before FP32 weighting, Mul selects row numbers (1 through the current route count for owned slots, 0 otherwise). Embedding gathers from the down projections prefixed by a Fill-created zero row. Remote NaN or infinite placeholder outputs cannot enter the weighted sum. The one-based row table is cached per layer up to the gather batch limit. EP=1 bypasses this selection. Reduce the routed FP32 sum before applying the routed post norm. Other EP backends and invalid placements fail at construction. Validate multi-rank execution separately.

Use the operator selection in `test/models/gemma4/ops_metax_gemma4.json`, including Take and TopkSoftmax. Run `GEMMA4_METAX=1 GEMMA4_MOE_MODEL="$MODEL" python -m pytest -q test/models/gemma4/test_moe.py` for packed checkpoint validation and a synthetic C550 comparison covering text, one image, two images, every decoder prefix and greedy decode. The same pytest entry compiles test_moe_device.cpp against the installed runtime and built extension. The fixture checks per-channel contributions, a gather batch boundary, FP32 and BF16 layers, and two logical expert placements with one-member collectives. It does not test transport between cards. Full checkpoint generation and throughput require separate runs with the original depth and weights.

For the full BF16 checkpoint, use the shared text and image regression driver in separate processes. Run the reference on a device with enough memory for all weights. The native single-device run uses `--tp 1`. To exercise expert parallelism on two devices, replace that option with `--tp 2 --ep`. Compare both runs against the same reference. This regression suite is independent of the official benchmark.

~~~bash
python test/models/gemma4/check_31b.py --model "$MODEL" --results "$RESULTS" --reference --tokens 128
python test/models/gemma4/check_31b.py --model "$MODEL" --results "$RESULTS" --tp 1 --tokens 128
~~~

## C550 provider interfaces

The reference methods in the table are from Transformers 5.24.1, `src/transformers/models/gemma4/modeling_gemma4.py`. Text inverse frequencies follow `src/transformers/modeling_rope_utils.py`. All tensor outputs use the input device.

The provider paths below are relative to `InfiniOps/src/native/cuda/`. Convolution and LayerNorm take the ordinary device configuration. For explicit precision requests, `gemma4_ops.hpp` checks `Op::CanMake` with the actual arguments. If unsupported, the model selects the device default. InfiniOps distinguishes non-default policies in its cache and rejects unsupported explicit requests.

| Provider and API | Upstream operation | Output shape and dtype | Semantics and rationale |
|---|---|---|---|
| metax/ops/rms_norm/kernel.h · RmsNorm(x,w,eps,out) | Gemma4RMSNorm.forward | x shape [...,D], BF16 | `RmsNormConfig::Reduction::StableFp32` (`reduction="stable_fp32"`) requires contiguous BF16 tensors and weight [D]. Round the FP32 mean square before adding epsilon, then apply the weight after normalization. The tree depends on D so a row has the same reduction order during prefill and decode. Scale-free calls supply ones. At the first shared KV layer, `gemma4_text.cpp` materializes the last prefill row as contiguous [1,1,H] before normalization. The narrowed view otherwise retains the original batch stride. |
| metax/ops/layer_norm/kernel.h · LayerNorm(x,w,bias,eps,out) | Gemma4AudioSubSampleConvProjectionLayer.forward | x shape [...,D], BF16 | MetaX uses Welford reduction for BF16. Merge partial groups by count, divide by D for population variance, apply weight [D] and optional bias [D]. Other dtypes use the common CUDA implementation. |
| metax/ops/softmax/kernel.h · Softmax(x,dim,dtype,out) | eager_attention_forward, Gemma4AudioAttention.forward | x shape, same BF16 or FP16 dtype for recomputation | `SoftmaxConfig::Precision::Fp32Recompute` (`precision="fp32_recompute"`) recomputes numerators in FP32 for one final rounding, including in-place. Masks are already part of the logits. The backend can use a wide reduction for contiguous last-axis BF16 rows spanning at least 512 threads × 4 elements. Text requests this policy. Audio and vision use default Softmax on FP32 scores. Vision casts the masked scores to FP32 and casts the probabilities to the value dtype before the context product, following Transformers modeling_gemma4.py eager_attention_forward. |
| metax/ops/convolution/kernel.h · Convolution(x,w,bias,stride,padding,dilation,transposed,output_padding,groups,out) | Gemma4AudioSubSampleConvProjectionLayer.forward | [N,Cout,Hout,Wout], BF16 | The MetaX provider uses mcDNN implicit precomputed GEMM for unambiguous packed channels-last BF16 2D convolution with no bias, one group and zero workspace. Other layouts and depthwise 1D use the strided device implementation. Descriptors are cached and the stream is bound on each call. |
| metax/ops/gemm/mcblas.h · Gemm(a,b,c,alpha,beta,trans_a,trans_b,y) or Gemm(a,b,y) | Gemma4VisionAttention and Gemma4AudioAttention.forward, torch.matmul | [...,M,N], input dtype | BF16 uses the device default. Audio attention requests `GemmConfig::Fp32Precision::FullFp32` for FP32 products, equivalent to PyTorch `allow_tf32=False` and cuBLAS `CUBLAS_COMPUTE_32F`. Vision pooling uses Sum. |
| ops/matmul/kernel.h · Matmul(input,other,out) | PyTorch `aten/src/ATen/native/LinearAlgebra.cpp`, matmul | broadcast batch + [M,N], input dtype | Remove promoted vector axes. Derive the RHS column from the output index and use the actual column stride. |
| gemma4_vision.cpp · Cast, Mul, Sum(x,dim,keepdim,dtype,out) | Transformers modeling_gemma4.py Gemma4VisionPooler._avg_pool_by_positions | [tokens,pool²,H] FP32 to [tokens,H] FP32, then cast to the model dtype | The processor validates raster order. Each patch belongs to one block. Scale by 1/pool² before summing axis 1 without padding. This avoids a dense patch-to-token matrix and changes the floating-point summation order. |
| metax/ops/cast/kernel.h · Cast(x,out) | Gemma4VisionPooler.forward, Tensor.to | x shape, destination FP32/FP16/BF16 | Preserve padding in strided rows and reject overlapping writes. |
| ops/mul/kernel.h · Mul(x,scale,out) | Gemma4TextModel.project_per_layer_inputs | [B,S,L,D], BF16 after Cast | Compute projection and merge scaling in FP32. Keep token embedding scaling in model dtype. |
| metax/ops/clamp/kernel.h · Clamp(x,min,max,out) | Gemma4ClippableLinear.forward | x shape and dtype, FP32/BF16 | Scalar or single-element bounds, lower then upper, preserve NaN. |
| metax/ops/pow/kernel.h · Pow(x,exponent,out) | Transformers src/transformers/modeling_rope_utils.py, default and proportional inverse frequencies | x shape, FP32 | Scalar or same-shape exponent. Compute powers before reciprocals, zero inactive frequencies. |
| metax/ops/{exp,sin,cos}/kernel.h · Exp/Sin/Cos(x,out) | Gemma4AudioRelPositionalEncoding.forward, Gemma4VisionRotaryEmbedding.forward | x shape and dtype, FP32/BF16 | Compute elementwise in FP32 before casting. The model assembles axial rotations. |
| metax/ops/softplus/kernel.h · Softplus(x,beta,threshold,out) | Gemma4AudioAttention.forward | [head_dim], BF16 for query scaling | Return x above the scaled threshold. Use beta 1 and threshold 20 before casting to FP32. |

## C550 regression and ablation procedure

Use identical BF16 checkpoints, device, prompts, static cache and greedy settings. Compare generated IDs through EOS with HF and with the previous build. Record the Eval Pack keyword score separately from HF agreement.

On C550, using default GEMM for FP32 audio attention reduced E2B audio matches from 4/5 to 3/5. The eight-second sample first differed at generated token 31. Restoring full precision recovered the original 58 E2B/E4B sequences, including their existing differences from HF. The upstream static attention backend also uses this public GEMM option.

Keep StableFp32 for BF16 RMSNorm. Selecting the same reduction from the default provider reduced 31B TP=2 text throughput from 20.97 to 19.91 tokens/s on an exclusive run (original baseline rerun 20.99). This isolates the change to the RMSNorm dispatch experiment. It does not establish a kernel timing difference. Using the previous generic default without the explicit request moved E4B image-003's first differing token from 8 to 1. Both variants were reverted.

Keep Fp32Recompute on text attention until the next flash_attn integration. With default BF16 Softmax, the 31B checkpoint still matched all 29 cases, but the synthetic two-image first token changed from 42 to 16. Both small models dropped from 4/5 to 3/5 exact audio matches. The production path does not allocate a full FP32 text score tensor.

With real E2B audio features, both convolution outputs matched MetaX PyTorch exactly. The first LayerNorm differed from PyTorch in 23 of 5,431,296 BF16 elements (maximum absolute error 0.03125) both before and after moving Welford to the provider. The second LayerNorm matched exactly.

Run `python test/models/gemma4/test_gemma4_text.py --mode trace --model-dir "$MODEL"` for each E2B and E4B checkpoint. Before the first Argmax, the shared layers must receive contiguous single-row hidden states. The trace also checks for CPU operators.

In InfiniOps, run `python -m pytest tests/build_config/test_compilers.py tests/test_generate_wrappers.py`. Set `INFINI_RT_ROOT` for the host policy check. The two device contracts additionally require `INFINI_OPS_INSTALL_PREFIX`, `MACA_PATH` and a MetaX device.

## Configuration contract test

The parser accepts sparse Transformers per_layer_config objects keyed by decimal layer index. Only head_dim and num_key_value_heads can be overridden. Missing values inherit the global settings. Shared layers must have the same head count and width as their producer. Rotary tables are shared by attention type and width. When KV heads are fewer than TP ranks, adjacent ranks share the same projection shard.

Run from the repository root with the installed SDK. This test reads the serialized Transformers config directly without constructing a model or loading weights.

~~~bash
g++ -std=c++17 -pthread -Icsrc -Ithird_party/json/include -Ithird_party/spdlog/include \
    -I"$INFINI_ROOT/include" -I"$INFINI_ROOT/include/infiniccl" \
    test/models/gemma4/test_config.cpp csrc/models/gemma4/gemma4_config.cpp -o /tmp/gemma4_config_test
python - <<'PY' | /tmp/gemma4_config_test
from transformers import Gemma4TextConfig
cfg = Gemma4TextConfig(
    num_hidden_layers=3, layer_types=["full_attention", "sliding_attention", "full_attention"],
    num_attention_heads=4, num_key_value_heads=2, num_global_key_value_heads=1,
    head_dim=64, global_head_dim=128, attention_k_eq_v=True, hidden_size_per_layer_input=0,
)
print(cfg.to_json_string(use_diff=False))
PY
~~~
