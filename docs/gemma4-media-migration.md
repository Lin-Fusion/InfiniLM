# Gemma 4 E2B 多模态迁移与算子复用方案

基线为 InfiniLM a09bd44、InfiniOps c81cd47 和服务器 Transformers 5.24.1。参考文件均位于 transformers/models/gemma4/modeling_gemma4.py。服务器权重目录为 /data/gemma4-c550/models/gemma-4-E2B-it。以下为静态核查及迁移设计，设备数值验收须单独记录。

## 数据流和权重归属

基线 Gemma4Processor 处理占位符，gemma4_media.py 通过 AutoModel 实例化两个 tower 和对应 projector，_remap_gemma4 在原生加载时过滤四个前缀。gemma4_text.cpp 在缩放文本 embedding 后、计算 PLE 前将投影向量写入连续区间。迁移时保留区间次序与 pad token 语义。处理器传原始 patch、梅尔谱和索引元信息。图像双向 attention 与文本侧 use_bidirectional_attention=vision 是两个独立配置点。

下表的 key 为原始 checkpoint 后缀，拟按同名绑定。C 表示 Gemma4ClippableLinear 的五项：linear.weight 为 [out,in]，input_min、input_max、output_min、output_max 为四个零维 BF16 tensor。实际 E2B 视觉权重中裁剪范围有限且随层变化。不可省去该计算。

|计算顺序与参考类|前缀及后缀|
|---|---|
|Gemma4VisionPatchEmbedder：每个有效 patch 做 2*(pixel-0.5)、无 bias 投影、加 X/Y 两次位置查表之和|model.vision_tower.patch_embedder.{input_proj.weight,position_embedding_table}，表为 [2,P,H]|
|Gemma4VisionEncoderLayer：input RMS → Q/K/V 投影，Q/K 加权 RMS，V 无权 RMS，Q/K 沿 X/Y 分半 RoPE，全图双向 QKᵀ（scale=1）、softmax、AV、输出投影、post RMS、残差|model.vision_tower.encoder.layers.i.{input_layernorm,post_attention_layernorm}.weight，self_attn.{q,k,v,o}_proj.C，self_attn.{q,k}_norm.weight|
|pre RMS、并行 gate/up、GELU(tanh) 与 up 相乘、down、post RMS、残差|同层 {pre_feedforward_layernorm,post_feedforward_layernorm}.weight，mlp.{gate,up,down}_proj.C|
|Gemma4VisionPooler：按二维整数坐标分组，FP32 权重 1/k² 累加，回工作 dtype，再以 FP32 乘 sqrt(H)，可选标准化。Gemma4MultimodalEmbedder：无权 RMS、线性投影、连续区间写入|若 standardize 则 vision_tower.{std_bias,std_scale}，本权重无这两项。model.embed_vision.embedding_projection.weight|
|Gemma4AudioSubSampleConvProjection：按有效帧 mask，连续两次二维卷积、沿通道 LayerNorm、ReLU，mask 同步下采样，按频率/通道次序展平并作线性投影|model.audio_tower.subsample_conv_projection.layer{0,1}.{conv,norm}.weight，input_proj_linear.weight|
|Gemma4AudioFeedForward：残差旁路，clip、pre RMS、扩维、SiLU、降维、clip、post RMS、残差系数|model.audio_tower.layers.i.feed_forward{1,2}.{pre_layer_norm,post_layer_norm}.weight，ffw_layer_{1,2}.C|
|Gemma4AudioAttention：pre RMS，Q/K/V，Q 每维 softplus 缩放，K 定标，分块内容分数加相对位置分数与 shift，logit tanh 截幅、局部/有效位 mask、FP32 softmax、AV、输出投影、post RMS 与残差|同层 norm_{pre,post}_attn.weight，self_attn.{q_proj,k_proj,v_proj,post}.C，self_attn.{per_dim_scale,relative_k_proj.weight}。相对正弦/余弦频率为派生值|
|Gemma4AudioLightConv1d：pre RMS、线性扩维与 GLU、左填零 depthwise conv、clip、conv RMS、SiLU、线性投影、残差，再运行 FF2 和 norm_out|同层 lconv1d.{pre_layer_norm,conv_norm,depthwise_conv1d}.weight，lconv1d.{linear_start,linear_end}.C，norm_out.weight|
|输出线性、无权 RMS、音频投影、取有效帧及区间写入|model.audio_tower.output_proj.{weight,bias}，model.embed_audio.embedding_projection.weight|

E2B 文件头逐前缀计数为视觉 658+1、音频 751+1。配置缺少相应模态时应跳过整个子树。各块尺寸、头数和层数由嵌套配置给定。

## MetaX 实现边界

源码路径基于 InfiniOps 的 src/native/cuda/{metax/ops,ops}/<op>/kernel.h，并结合 src/base/<op>.h。provider 注册与具体调用的形状匹配需要分别验证。

|操作|核查和迁移选择|
|---|---|
|gemm、embedding、add、mul、softmax、gelu、sigmoid、silu、relu|复用设备实现。线性按 HF 权重转置，GeGLU 用 gelu 的 tanh 近似及 mul。保留 softmax 的 FP32 计算边界。|
|rms_norm、layer_norm|rms_norm 要求末维长度一致的一维 weight，无权情形在设备 fill 全一。当前 Gemma4RMSNorm 直接乘 weight，无 1+weight。若其他 checkpoint 使用偏移语义，应在加载阶段显式处理。|
|convolution、causal_conv1d|通用卷积 dispatch 含 BF16，按每轴 stride/padding/dilation 和 groups 索引，覆盖 stride=2 的 2D 与 groups=C 的 1D。每轴 padding 对称。因果左填充用 fill 加窄视图 copy 后以 padding=0 卷积。专用 causal_conv1d 仅支持宽 4 的对应状态布局，不能直接用于 E2B 宽 5。|
|rotary_embedding|NeoX 布局用位置索引、packed cos/sin 表与旋转宽度。视觉沿 head 维分成两半、各按 X 或 Y 调用再合并。mrope 的 T/H/W 区段语义不直接等价。separate_table_rope 未见该版 MetaX 原生注册。|
|copy、cat、fill、take、sum|连续区间 scatter 与非对称 pad 可用窄视图 copy，分散索引不在该替换范围。take 为展平索引；sum 的 MetaX supports 限制为 1–4 维、单非负轴、不保维、同 dtype、连续输出。池化须保留 FP32 累加。|
|cast、clamp|公共 schema 已有；此版 MetaX 缺少对应原生注册，copy 只复制同类型。需实现/复用设备转换和精确裁剪。参考 Gemma4ClippableLinear.forward 的 torch.clamp(input,min,max)，包括设备端标量上下界。|
|tanh、pad、masked_scatter/index_put|未发现对应 MetaX 原生实现。连续区间写入和零填充可如上组合。音频 FP32 tanh 可优先验证 sigmoid 恒等式的精度，必要时补精确实现。|

验收先取有效 patch 比较 patch embedding、第一层、最后一层/池化、projector 与合并后的输入，再验 20 个文本及两个图像用例。通过后同样验证音频两种长度。最终在同一构建运行 24 条、逐算子设备追踪和 Qwen3-8B 冒烟。

## 设备接口和测试入口

InfiniOps 的两个扩展均实现已有 schema 的 C550 provider 0。模型在原生媒体算子调用处显式选择此 provider。两个新的 MACA 模型内部计算用于生成音频相对位置和查询缩放系数，视觉位置索引由同设备的小型内核生成。

|实现与参考|输入、输出及语义|
|---|---|
|Cast(input, out)；Gemma4VisionPooler.forward、Gemma4AudioAttention.forward 的 Tensor.to / float|同形状、同设备的连续张量，支持 FP32、FP16、BF16 之间的转换。原地同视图为恒等操作。布局、类型或重叠存储不受支持时拒绝。|
|Clamp(input, min, max, out)；Gemma4ClippableLinear.forward 的 torch.clamp|连续 FP32 或 BF16，输出与输入同形状及 dtype。至少指定一个边界，可选标量或同设备同 dtype 的单元素张量。先下界后上界，保留 NaN；不支持广播向量边界。|
|相对位置 / 查询缩放；Gemma4AudioRelPositionalEncoding.forward、Gemma4AudioAttention.forward|在设备生成倒序相对位置的 sin/cos 表，输出 BF16 [context/2+1,H]。每头共用的学习参数 [head_dim] 在设备做 softplus，按 BF16 舍入后转为 FP32 参与查询缩放。|
|投影与融合；Gemma4MultimodalEmbedder.forward、Gemma4Model.forward|无权 RMSNorm 使用全一设备向量，投影输出为 BF16 [tokens,text_hidden]。按起点排序后逐段写入文本 embedding；重叠、越界和维度不匹配会报错。|

部署目录为 `/data/gemma4-c550`。以下命令从服务器源码目录运行。诊断库只读取设备输出保存副本，常规推理不加载该库。

```sh
cd /data/gemma4-c550
source activate.sh
cd src
INFINI_OPS_TRACE_CALLS=1 python test/models/gemma4/test_e2b_generation.py --max-new-tokens 4 \
    --model "$MODEL" --results ../logs/reference.json >../logs/native-all24.log 2>&1
"$MACA_PATH/mxgpu_llvm/bin/mxcc" -x maca -std=c++17 -O2 -shared -fPIC \
    -I"$MACA_PATH/tools/cu-bridge/include" test/models/gemma4/media_probe.maca \
    -L"$MACA_PATH/lib" -lruntime_cu -lmcruntime -o ../build/parity/probe.so
for i in 20 22 23; do
    samples=$(mktemp -d ../logs/parity.XXXXXX)
    GEMMA4_PARITY_DIR="$samples" LD_PRELOAD="$PWD/../build/parity/probe.so" \
        python test/models/gemma4/test_e2b_generation.py --max-new-tokens 4 --model "$MODEL" \
        --results ../logs/reference.json --cases "$i"
    python test/models/gemma4/compare_media_stages.py --model "$MODEL" \
        --media ../logs/gemma4-media --samples "$samples" --case "$i"
done
```

## C550 回归实测

单卡 BF16，static cache，batch=1，每条最多生成 4 个 token。24/24 的输入 token 和全部输出 token 与 Transformers 5.24.1 相同。完整运行禁止初始化 HF PreTrainedModel，117,838 条 InfiniOps 调用全部记录为 metax。Qwen3-8B 使用独立 checkpoint 完成四个 token 的生成冒烟。原始逐例结果见 [JSON 验收记录](gemma4-e2b-c550-results.json)。

|样本|阶段|最大绝对误差|余弦相似度|
|---|---|---:|---:|
|image|vision_patch|0|1.00000000|
|image|vision_block|0.25|0.99999869|
|image|vision_encoder|640|0.99995810|
|image|vision_projector|0.171875|0.99988604|
|image|merged|0.171875|0.99989861|
|audio_8000_samples|audio_subsample|0.5|0.99999648|
|audio_8000_samples|audio_block|1|0.99999171|
|audio_8000_samples|audio_encoder|1.25|0.99978060|
|audio_8000_samples|audio_projector|0.4375|0.99982166|
|audio_8000_samples|merged|0.4375|0.99985337|
|audio_24000_samples|audio_subsample|0.5|0.99999642|
|audio_24000_samples|audio_block|2|0.99999070|
|audio_24000_samples|audio_encoder|8.71875|0.99754703|
|audio_24000_samples|audio_projector|4.8125|0.99705720|
|audio_24000_samples|merged|4.8125|0.99726903|

视觉 encoder 的误差在空间池化和 sqrt(H) 缩放之后测量。不同阶段张量的量级不同。长音频需要严格遵守 sliding_window_mask_function 的距离不等式。E4B 仍需用自己的权重验证，31B 的视觉双向文本 mask 仍需实现；当前工作覆盖 E2B 的上述用例。

MACA mcTracer 对单图和长音频记录 151,285 个事件，其中有 11,563 次 mcLaunchKernel。视觉 patch_coordinates、音频 relative_positions 与 query_scales 内核均出现在设备流上。8 次设备回读每次 8 字节，前序内核均为 Argmax 的 StoreIndex，对应两条用例各 4 个生成 token。服务器原始文件为 `/data/gemma4-c550/logs/maca-api.488hF9/media-26331.json`。一次开发构建在最后一个用例输出后进程退出异常；最终构建的全量运行正常退出，验收采用最终运行。

主仓库执行 `python scripts/format.py` 和 `python scripts/format.py --check`，InfiniOps 执行本库 clang-format 检查、C550 编译与独立设备单测（cast 往返、两种 clamp 重载、NaN、反序上下界、拒绝不支持的边界）。Qwen3-8B 输出 token 为 `[151667, 198, 32313, 11]`。

## 改动文件

主仓库（含 InfiniCore gitlink）：

- `docs/gemma4-e2b-c550-results.json`

- `csrc/engine/infer_engine.cpp`
- `csrc/engine/rank_worker.hpp`
- `csrc/models/gemma4/gemma4_attention.hpp`
- `csrc/models/gemma4/gemma4_audio.cpp`
- `csrc/models/gemma4/gemma4_audio.hpp`
- `csrc/models/gemma4/gemma4_audio.maca`
- `csrc/models/gemma4/gemma4_checkpoint.cpp`
- `csrc/models/gemma4/gemma4_config.cpp`
- `csrc/models/gemma4/gemma4_config.hpp`
- `csrc/models/gemma4/gemma4_for_conditional_generation.cpp`
- `csrc/models/gemma4/gemma4_for_conditional_generation.hpp`
- `csrc/models/gemma4/gemma4_media_ops.hpp`
- `csrc/models/gemma4/gemma4_media_probe.hpp`
- `csrc/models/gemma4/gemma4_rope.maca`
- `csrc/models/gemma4/gemma4_text.cpp`
- `csrc/models/gemma4/gemma4_vision.cpp`
- `csrc/models/gemma4/gemma4_vision.hpp`
- `csrc/models/infinilm_model.hpp`
- `csrc/pybind11/engine/engine.hpp`
- `docs/gemma4-c550.md`
- `docs/gemma4-media-migration.md`
- `python/infinilm/infer_engine.py`
- `python/infinilm/modeling_utils.py`
- `python/infinilm/processors/gemma4_processor.py`
- `test/models/gemma4/compare_media_stages.py`
- `python/infinilm/processors/gemma4_media.py` → `test/models/gemma4/hf_media_reference.py`
- `test/models/gemma4/media_probe.maca`
- `test/models/gemma4/ops_metax_gemma4.json`
- `test/models/gemma4/test_e2b_generation.py`
- `test/models/gemma4/test_encoder_device.py`
- `third_party/InfiniCore`

InfiniCore 提交 `199ca96` 更新 `submodules/InfiniOps`。InfiniOps 提交 `4d398c0` 的文件如下。

- `src/native/cuda/metax/ops/cast/kernel.cuh`
- `src/native/cuda/metax/ops/cast/kernel.h`
- `src/native/cuda/metax/ops/clamp/kernel.cuh`
- `src/native/cuda/metax/ops/clamp/kernel.h`
- `tests/build_config/metax_cast_clamp.cc`
