# Gemma 4 31B C550 换机复现

本目录配套 InfiniLM `dfb305a`。目标环境为 Linux x86_64、MACA 3.10.2.6、Python 3.12、MetaX PyTorch 2.10、Transformers 5.24.1。保留机器镜像自带的 MetaX PyTorch 和 torchvision。大文件、凭据、模型和构建产物不随代码发布。

## 1. 获取固定版本

在新机器使用有三个团队仓库读取权限的 GitHub 账号。先克隆主仓库，再在本地覆盖两个子模块地址。不要在第一步加 `--recursive`。

```bash
set -e
cd /data
git clone -b feat/31b-enablement https://github.com/Lin-Fusion/InfiniLM.git gemma4-c550
cd gemma4-c550
git config submodule.third_party/InfiniCore.url https://github.com/Lin-Fusion/InfiniCore.git
git submodule update --init third_party/InfiniCore third_party/json third_party/spdlog
core=third_party/InfiniCore
git -C "$core" config submodule.submodules/InfiniOps.url https://github.com/Lin-Fusion/InfiniOps.git
git -C "$core" submodule update --init submodules/InfiniRT submodules/InfiniCCL submodules/InfiniOps
git submodule status --recursive
```

核对 InfiniCore 为 `a5a0b81`、InfiniOps 为 `07807f6`。无需初始化 InfiniOps 的 CI 和其他硬件专用子模块。

## 2. 准备环境

原实例的模型目录为 `/data/models/gemma-4-31B-it`，可迁移数据盘或从 ModelScope 的 `google/gemma-4-31B-it` 下载完整模型。两片按文件名顺序的 SHA-256 如下。

```text
eeef8791537bc04f110967c513149e037d2a9ae97d49add7291ebfa62806bbfa
018912220f559f7025d60333e0996183cd538aa77ad6f4988a89ce47be681f10
```

在项目根目录执行。构建使用 CMake、Ninja 和 GCC，默认 SDK 前缀为 /data/sdk，构建目录为 /data/gemma4-work/build。请在新机器使用空的构建目录，避免复用旧机器的 CMake 缓存。

```bash
source scripts/gemma4-c550/env.sh
python -m pip install 'cmake<4' ninja pybind11 janus xxhash accelerate sentencepiece \
  'transformers==5.24.1' safetensors pillow numpy tqdm jinja2
bash scripts/gemma4-c550/build.sh --plan-only
bash scripts/gemma4-c550/build.sh
```

原实例的 xmake 2.8.7 不支持 python.module。此脚本复现正确性验收构建，常规编译单元使用 -O2，24 个需要额外算子声明的单元使用 -O0，不能作为标准 Release 性能结果。可用 JOBS 控制编译并发。

## 3. 验收与待办

先用两张卡各自的原生 MACA 探针验证显存分配、H2D、kernel、D2H，再做双 rank InfiniCCL AllReduce。旧节点 0 号卡曾无法创建 DMA 队列，mx-smi 显示 Available 仍可能失败。任一门禁失败即停止双卡复验。HF 参考进程应独占一张空闲卡。

```bash
source scripts/gemma4-c550/env.sh
model=/data/models/gemma-4-31B-it
out=/data/final/tp2
tests=test/models/gemma4
mkdir -p "$out"
python "$tests/synthetic_31b.py"
python "$tests/check_31b.py" --model "$model" --reference --results "$out/hf.json" --tokens 64
INFINI_OPS_TRACE_CALLS=1 python "$tests/check_31b.py" --model "$model" \
  --results "$out/hf.json" --tp 2 --max-cache-len 4096 --tokens 64 > "$out/calls.log" 2>&1
```

已验证的单卡配置为 TP=1、静态缓存 1024。最终单卡 1188 个 BF16 权重 key 全匹配，20 条文本、单图、双图共 288 个生成 token 与 HF 相同。812248 个 InfiniOps 调用均为 metax。文本和单图独立追踪各两次 8 字节 Argmax 索引回读。四次进程退出码全为零。E2B 对原基线 24/24，对 HF 23/24，用例 19 第 16 步 HF margin 为零。Qwen3-8B 冒烟通过。

早期双卡版本通过 22 条用例。最终视觉舍入修正后的 TP=2 全链路、中英混合专项、七阶段精度、分 rank 追踪和稳定性仍待复验。当前 audit_31b.py 只统计合并的算子日志及单卡 D2H，不能据此判定双卡逐 rank 合格。mcTracer 的 --odname 使用相对目录。
