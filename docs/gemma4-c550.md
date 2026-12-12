# Gemma 4 E2B on MetaX C550

The tested configuration uses BF16, a single C550, static attention, batch size one and greedy generation. The text engine reads the Gemma 4 text configuration from the checkpoint. E4B and 31B require independent correctness runs. The MoE decoder and the separate Unified architecture are outside this implementation.

## Computation and reference semantics

The reference is Transformers 5.24.1, in `src/transformers/models/gemma4/modeling_gemma4.py` and `processing_gemma4.py`.

| Component | Reference operation | Input and output contract | Implementation |
|---|---|---|---|
| Hybrid attention | Gemma4TextAttention | BF16 hidden states [B,S,H] and integer positions. Sliding layers attend to the preceding window including the current token. Global layers attend to all preceding tokens. | InfiniOps grouped Q/K/V, static per-layer KV storage. Shared layers read the preceding producer with the same attention type. |
| Rotary embedding | Gemma4TextRotaryEmbedding | Integer positions, BF16 queries and keys. Both halves use paired rotation. The unrotated part of a proportional head has zero frequency. | Device Fill, Mul, Pow, Sin, Cos and Cast build the packed [positions,head_dim] cosine/sine cache. Text attention gathers the cache by position and rounds each product to the model dtype before addition, as in Transformers apply_rotary_pos_emb. Vision uses InfiniOps RotaryEmbedding. |
| Per-layer embeddings | Gemma4TextModel.get_per_layer_inputs and project_per_layer_inputs | Token IDs [B,S] and projected hidden states produce BF16 [B,S,L,D]. Media positions use the pad token for the identity component. | A packed lookup has independent columns for each layer. Each decoder layer consumes its own slice. |
| Vision | Gemma4Model.get_image_features | Patch values and integer 2-D positions. Padding coordinates are −1. The tower and projector return BF16 [valid soft tokens,H]. | Native C++ projects the patch grid, adds learned axial positions, runs the encoder, pools features and projects each image. |
| Audio | Gemma4Model.get_audio_features | Features [B,T,F] and valid-frame mask [B,T]. The encoder output mask selects valid projected soft tokens. | The processor packs valid frames. Native C++ runs subsampling, local relative attention, Conformer blocks and both output projections. |
| Input merge | Gemma4Model.forward | Ordered soft-token spans in the prefill row and BF16 [span length,H] features. | The worker copies device features directly into their embedding slices before the PLE projection. It checks shape, dtype, device and bounds. |

The C++ loader maps language weights, resolves tied embeddings and skips redundant shared-KV projections. Native weight finalization includes each configured tower and projector. Diagnostics use host-side reads to compare final results. The model's device paths use the C550.

## C550 provider interfaces

The reference methods in the table are from Transformers 5.24.1, `src/transformers/models/gemma4/modeling_gemma4.py`. Text inverse frequencies follow `src/transformers/modeling_rope_utils.py`. All tensor outputs use the input device.

|实现与参考|输入、输出及语义|
|---|---|
|RmsNorm(input, weight, eps, out)；Gemma4RMSNorm.forward|MetaX 的 BF16 输入与 BF16 权重按行以 FP32 累加平方和，均值和加 eps 分别舍入，先归一化再乘权重并转回 BF16。|
|Cast / Mul；Gemma4TextModel.project_per_layer_inputs|PLE 投影和合并后的标量缩放以 FP32 计算后转换回模型类型，词嵌入缩放保持模型类型。|
|Softmax(input, dim, dtype, out)；Gemma4 的 eager_attention_forward|MetaX 的 BF16、FP16 输入按 dim 在 FP32 中完成指数计算、求和和归一化，仅在最终写回时舍入。输出与输入同形状、同 dtype，支持原位调用。掩码在 Softmax 前应用。连续 BF16 张量按最后一维归一化时，行长为 1 至 512 且可按 16 行分成至多 65535 个完整线程块的输入，每行使用一个 64 线程波前归约，其余使用通用路径。|
|Matmul(input, other, out)；torch.matmul|右矩阵的列对应输出的最后一维，按右矩阵的实际列步长读取，支持批次广播、矩阵及向量输入。|
|Cast(input, out)；Gemma4VisionPooler.forward、Gemma4AudioAttention.forward 的 Tensor.to / float|同形状、同设备的连续张量或最多 16 维的行主序带间隔张量，支持 FP32、FP16、BF16 之间的转换，保留输出间隙。原地同视图为恒等操作。布局、类型或重叠存储不受支持时拒绝。|
|Clamp(input, min, max, out)；Gemma4ClippableLinear.forward 的 torch.clamp|连续 FP32 或 BF16，输出与输入同形状及 dtype。至少指定一个边界，可选标量或同设备同 dtype 的单元素张量。先下界后上界，保留 NaN；不支持广播向量边界。|
|相对位置 / 查询缩放；Gemma4AudioRelPositionalEncoding.forward、Gemma4AudioAttention.forward|在设备生成倒序相对位置的 sin/cos 表，输出 BF16 [context/2+1,H]。每头共用的学习参数 [head_dim] 在设备做 softplus，按 BF16 舍入后转为 FP32 参与查询缩放。|
|Exp(input, out)、Sin(input, out)、Cos(input, out) |同形状、同 dtype、同设备的连续 FP32 或 BF16 张量。按元素计算，FP32 求值后写入输出 dtype。参考 Transformers 的 Gemma4AudioRelPositionalEncoding.forward 和文本、视觉 rotary embedding。|
|Pow(input, exponent, out) |文本与视觉的逆频率保留 FP32 pow(theta, j / half_dim) 再取倒数的次序。C550 支持连续 FP32、同形设备张量或标量指数。对应 Transformers modeling_rope_utils.py 的默认与 proportional RoPE 逆频率公式。|
|Softplus(input, beta, threshold, out) |同上述布局和类型。对 beta × x 大于 threshold 的元素返回 x，其余为 log(1 + exp(beta × x)) / beta。Gemma4AudioAttention.forward 对 BF16 权重使用 beta=1、threshold=20，结果经 Cast 和广播 Mul 缩放查询。|
|投影与融合；Gemma4MultimodalEmbedder.forward、Gemma4Model.forward|无权 RMSNorm 使用全一设备向量，投影输出为 BF16 [tokens,text_hidden]。按起点排序后逐段写入文本 embedding；重叠、越界和维度不匹配会报错。|
