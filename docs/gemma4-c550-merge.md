# Gemma 4 Dense 与 26B-A4B MoE 合并说明

集成分支为 `integration/gemma4-dense-moe`，代码合并提交为 `9e97c0f`。两个父提交都保留在历史中。原有分支未改写。验收数据和限制见[双卡测试报告](gemma4-c550-merge-tests.md)。

| 角色 | 版本 | 采用内容 |
|---|---|---|
| 第一父提交 | `cleanup/31b-config` 的 `a2d29f4` | 31B 视觉精度修复、混合注意力、音频卷积和 LayerNorm 的设备默认分派 |
| 第二父提交 | `team/feat/gemma4-26b-a4b-moe` 的 `630abae` | 路由、专家计算、局部专家归约、权重映射及测试 |
| 共同祖先 | `6dd2d40` | 用于核对两侧增量 |
| InfiniCore | `fcf3725` | 沿用第一父提交的依赖指针 |
| InfiniOps | `30779ec` | 保留 MetaX BF16 卷积与 LayerNorm 默认实现 |

## 合并决策

Git 自动合并了 `docs/gemma4-c550.md` 和 `test/models/gemma4/synthetic_31b.py`。第二父提交没有更改共同祖先的 InfiniCore 指针，因此保留第一父提交的新指针。相对第一父提交，代码合并涉及 16 个文件，增加 764 行、删除 21 行。没有新增子模块提交。

- `gemma4_config.*` 根据 `enable_moe_block`、`num_experts`、`top_k_experts` 和 `moe_intermediate_size` 解析并校验专家配置。Dense 配置继续使用原有共享 MLP。
- `gemma4_text.*` 仅在启用路由时构造专家模块。共享 MLP 和路由专家分别归一化后合并。模型层没有按权重规模选择代码。
- `gemma4_moe.*` 在设备上计算路由、选择分块权重并累加专家输出。多卡模式按专家均分，每个 rank 在归约前将非本地路由映射到零行，避免非有限占位值乘零产生 NaN。初始化时上传静态索引表。
- `python/infinilm/modeling_utils.py` 处理分层打包权重、路由缩放和归一化参数。检查专家数量、形状、层索引与重复键，保留共享 MLP 的键名。
- `test/models/gemma4/ops_metax_gemma4.json` 启用已有的 `Take` 和 `TopkSoftmax`。复用旧 SDK 前需确认它包含这两个设备实现，本次用合并后的清单重新构建。
- 保留 31B 视觉 FP32 Softmax、按有效网格池化、双图隔离测试。保留 `FullFp32`、`StableFp32`、`Fp32Recompute`，对应消融见[算子表](gemma4-c550.md)。

## 复核提交与依赖

在含上述提交的本地 InfiniLM 仓库执行。上游默认子模块 URL 可能尚未包含团队提交，可在本地子模块中从 Lin-Fusion 对应仓库的 `cleanup/31b-config` 获取缺失对象。

```bash
git switch integration/gemma4-dense-moe
git show -s --format='%h %p' 9e97c0f
git merge-base --is-ancestor a2d29f4 HEAD
git merge-base --is-ancestor 630abae HEAD
git ls-tree HEAD third_party/InfiniCore
git -C third_party/InfiniCore ls-tree HEAD submodules/InfiniOps
git diff --stat a2d29f4 9e97c0f
git diff --stat 630abae 9e97c0f
git diff --exit-code 3d46cab HEAD -- xmake.lua csrc/engine/rank_worker.cpp .gitmodules \
  python/infinilm/processors/__init__.py python/infinilm/llm/model_runner/model_runner.py
```

回到已验证的 Dense 版本时，可在干净工作区切换到 `cleanup/31b-config`，它与本次集成共用相同的两个子模块指针。重新构建原生扩展后再运行测试。
