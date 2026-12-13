# Gemma 4 合并版 C550 测试报告

代码版本 `9e97c0f`，依赖和合入范围见[合并说明](gemma4-c550-merge.md)。

**结论**　Dense 回归通过。26B-A4B 在单卡和双卡专家并行下均完成加载和生成，Eval Pack 文本与 HF 各 20/20 一致。MoE 的长生成和图文存在分叉，尚未达到逐 token 全量对齐。

## 环境和判定

使用 2 张 64 GiB MetaX C550，BF16、batch 1、Static Cache 4096、贪心解码。CMake Release 构建 RT、CCL 和 Ops，Xmake Release 构建 InfiniLM，编译参数含 `-O3`。两个设备的独立探针均通过 256/256，双 rank InfiniCCL AllReduce 各通过 1024/1024，元素和为 3。E4B 与 26B-A4B 权重从 ModelScope 的 google 仓库下载并逐文件验证 SHA-256。

HF 参考为 Transformers 5.24.1 BF16 eager。E2B、E4B、31B 复用先前记录的参考 token，26B-A4B 本轮在 C550 重新生成。逐 token 判定先核对输入 ID，再比较截至首个 EOS 或生成上限的完整序列。关键词为官方 HTTP 脚本的独立评分。图文、音文接口列仅表示调用成功。

| 模型 | 模式 | Eval Pack 文本对 HF | HTTP 关键词 | HTTP 图文 | HTTP 音文 |
|---|---|---|---|---|---|
| E2B | TP=1 | 20/20 | 18/20 | 3/3 | 2/2 |
| E4B | TP=1 | 20/20 | 20/20 | 3/3 | 2/2 |
| 31B | TP=2 | 20/20 | 20/20 | 3/3 | 无音频 |
| 26B-A4B | TP=1、EP 关闭 | 20/20 | 未测 | 未测 | 无音频 |
| 26B-A4B | TP=2、EP=2 | 20/20 | 20/20 | 3/3 | 无音频 |

E2B 的 text-005 和 text-007 分别输出「1」和「四」，与 HF 一致，但关键词未命中。

## Dense 与公共模型

- E2B、E4B 各测试 20 条文本、4 条图文和 5 条音文，生成上限 128。合并前后在相同输入和相同音频预处理下，两组 JSONL 分别逐字节一致，共 58/58。严格对 HF 的成绩均为文本 20/20、图文 0/4、音文 4/5。这些多模态差异在合并前已存在。
- 31B TP=2 的 1188 个权重键无缺失或多余。独立集 20 条文本和 9 条视觉用例全部通过，生成 428/428 token 匹配 HF。覆盖双图替换、中英混排、自然图和图像占位区间核对。合成逐层、贪心与双图隔离通过。
- Qwen3-8B 使用真实权重，算术冒烟回答 4，进程退出码 0。该项只覆盖基础加载与推理。

## 26B-A4B 专项

配置含 128 个专家，每个 token 选 8 个，专家中间宽度 704。两种模式的 1013 个映射后权重键都与模型一致。双卡使用 `local_allreduce`，每个 rank 持有 64 个专家。两种模式各运行 52 条，全部输入 ID 与 HF 相同。独立集的 case-00 至 case-27 最多生成 64 个 token，case-28 自然图最多生成 96 个。另测 Eval Pack 20 条文本和 3 条图文，分别最多生成 256 和 64 个 token。

| 比较 | 独立文本 | 独立图文 | 独立集合计 | Eval Pack 文本 | Eval Pack 图文 | 全部 |
|---|---|---|---|---|---|---|
| 单卡与 HF | 15/20 | 7/9 | 22/29 | 20/20 | 0/3 | 42/52 |
| 双卡与 HF | 17/20 | 8/9 | 25/29 | 20/20 | 1/3 | 46/52 |
| 单卡与双卡 | 15/20 | 7/9 | 22/29 | 20/20 | 0/3 | 42/52 |

首次分叉的位置从 1 开始计数，横线表示整段一致。

| 输入 | 单卡对 HF | 双卡对 HF | 单卡对双卡 |
|---|---:|---:|---:|
| case-01 | 50 | 17 | 17 |
| case-06 | — | 45 | 45 |
| case-11 | 43 | — | 43 |
| case-13 | 41 | 41 | — |
| case-18 | 27 | — | 27 |
| case-19 | 59 | — | 59 |
| case-20 | 7 | — | 7 |
| case-28 | 24 | 24 | 31 |
| image-001 | 3 | — | 3 |
| image-002 | 56 | 60 | 56 |
| image-003 | 7 | 46 | 7 |

case-06 仅双卡分叉，适合检查同前缀的路由索引、权重和跨卡归约。case-13 在单卡和双卡输出相同，适合检查公共计算路径。现有数据不足以将分叉归因于舍入或某个算子。

## 设备证据与验证范围

| 路径 | rank 0 的 metax 调用 | rank 1 的 metax 调用 | CPU 算子 | 每卡加载后 / 峰值 MiB |
|---|---:|---:|---:|---|
| E2B | 4,945,755 | — | 0 | 未采样 |
| E4B | 6,268,793 | — | 0 | 未采样 |
| 31B | 1,364,311 | 1,363,833 | 0 | 36,087 / 38,949 |
| 26B-A4B 单卡 | 2,480,670 | — | 0 | 51,707 / 54,731 |
| 26B-A4B 双卡 | 2,845,080 | 2,844,179 | 0 | 28,609 / 31,685 |

计数来自 InfiniOps 调用日志。E2B 和 E4B 的文本采集保留 EOS 后的生成，评分截断到首个 EOS。显存由 mx-smi 采样，含设备常驻占用。单卡 MoE 用物理卡 1，表中按逻辑 rank 记录。双卡 MoE 合计执行 TopkSoftmax 54,060 次、Take 311,460 次。此次未重新采集 mcTracer、吞吐基准或独立进程 1+3，无法据算子统计断言零中间 D2H 或吞吐无回退。

C++ 配置测试通过。MoE 和 review 合约共 33 项通过，含真实权重检查、合成生成、设备层和非有限占位值隔离测试。系统 FFmpeg 缺少动态库和 MP3 编码器，验证目录补齐依赖并启用独立 FFmpeg 后，WAV、FLAC、OGG、MP3 四项复测全部通过。未修改生产解码逻辑。

## 复现与证据

原始日志保存在 C550 节点的 `/data/infini-verification-c2464de/followup/moe-630abae/`，未提交。运行下列命令前使用对应 Release 的 `INFINI_ROOT`、Python 路径与运行库路径，确保 FFmpeg 支持 MP3。标准测试入口见[算子与配置文档](gemma4-c550.md)。以下命令在该验证目录复现 MoE 扩展集，HF 和原生进程依次运行。

```bash
export Z=/data/infini-verification-c2464de/followup/moe-630abae
export W=/data/final/tp2/review-6dd2d40
export INFINI_ROOT="$Z/prefix"
export GEMMA4_MOE_MODEL=/data/models/gemma-4-26B-A4B-it
export GEMMA4_METAX=1
export PYTHONPATH="$Z/lm/python:$Z/lm/test/models/gemma4:$PYTHONPATH"
export LD_LIBRARY_PATH="$Z/lm/python/infinilm/_lib:$INFINI_ROOT/lib:$LD_LIBRARY_PATH"
export PATH="$Z/ffbin:$PATH"
cd "$Z/lm"
python -m pytest -p no:cacheprovider -q test/models/gemma4/test_{moe,review_contracts,audio_decode}.py
cd "$Z/compare"
python moe.py hf
python moe.py tp1
python moe.py tp2
cd "$Z"
python score.py
```

`release.log`、`comm.log` 和 `config-test.rc` 记录构建与门禁。`small/before`、`small/results` 保存 Dense 对照，`final` 保存 31B，`compare` 保存 MoE 三组 token 和设备日志，`http-*` 保存官方接口结果。`score.txt` 和 `stats.txt` 分别汇总分叉与算子计数。
