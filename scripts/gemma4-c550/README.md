# Gemma 4 on MetaX C550

使用仓库根目录 README 的原生构建流程。初始化子模块后，先按 InfiniCore 文档将同一组子模块的 InfiniRT、InfiniOps、InfiniCCL 和 InfiniCore 安装到同一前缀。InfiniOps 需要启用 MetaX，算子清单见 test/models/gemma4/ops_metax_gemma4.json。保留与 MACA 匹配的 PyTorch 和 torchvision。

在 InfiniLM 根目录执行以下命令。设置 INFINI_ROOT 为实际安装前缀，ABI 必须与 InfiniCore 及 PyTorch 一致。xmake.lua 的 csrc 递归规则已包含 Gemma 4。

~~~bash
test -d "$INFINI_ROOT"
export INFINILM_CXX11_ABI="$(python -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')"
xmake f -y -m release --cxx11-abi="$INFINILM_CXX11_ABI" --capability-profile=release
python -m pip install -e . --no-build-isolation
~~~

## 31B 验证

设置 MODEL 为本地 31B 模型目录。参考和推理进程依次运行。双卡测试前确认两张卡和 InfiniCCL 通信正常。

~~~bash
model="$MODEL"
out=results/31b
tests=test/models/gemma4
mkdir -p "$out"
python "$tests/synthetic_31b.py"
python "$tests/check_31b.py" --model "$model" --reference --results "$out/hf.json" --tokens 64
INFINI_OPS_TRACE_CALLS=1 python "$tests/check_31b.py" --model "$model" \
  --results "$out/hf.json" --tp 2 --max-cache-len 4096 --tokens 64 > "$out/calls.log" 2>&1
~~~
