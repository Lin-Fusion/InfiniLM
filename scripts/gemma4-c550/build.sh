#!/usr/bin/env bash
# Reproduce the acceptance build on a fresh C550 server.
set -eo pipefail
cd "$(dirname "$0")/../.."
source scripts/gemma4-c550/env.sh
work=${BUILD_DIR:-/data/gemma4-work/build}
jobs=${JOBS:-12}
mkdir -p "$work/obj"
work=$(realpath "$work")
if [[ ${1:-} != --plan-only ]]; then
    for project in InfiniRT InfiniCCL InfiniOps; do
        (
            if [[ "$project" == InfiniOps ]]; then
                export CPATH="$MACA_PATH/tools/cu-bridge/include${CPATH:+:$CPATH}"
            fi
            cmake -S "third_party/InfiniCore/submodules/$project" -B "$work/b$project" -G Ninja \
                -DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON="$PWD/third_party/json" \
                -DCMAKE_INSTALL_PREFIX="$INFINI_ROOT" -DINFINI_RT_ROOT="$INFINI_ROOT" \
                -DWITH_METAX=ON -DWITH_MCCL=ON -DWITH_OMPI=OFF -DWITH_CPU=ON \
                -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$INFINI_ROOT"
            cmake --build "$work/b$project" -j "$jobs"
            cmake --install "$work/b$project"
        )
    done
fi
includes=$(python -m pybind11 --includes)
ops=third_party/InfiniCore/submodules/InfiniOps
{
    cat <<RULES
builddir = $work
rule cc
  command = g++ -std=c++17 -fPIC -O2 \$extra -fvisibility=default -DUSE_INFINIRT_GRAPH -I$MACA_PATH/include -Icsrc -Ithird_party/json/single_include -Ithird_party/spdlog/include -I$INFINI_ROOT/include -I$INFINI_ROOT/include/infiniccl $includes -MMD -MF \$out.d -c \$in -o \$out
  depfile = \$out.d
rule link
  command = g++ -shared \$in -L$INFINI_ROOT/lib -linfiniops -linfiniccl -linfinirt -o \$out
RULES
    objects=()
    while read -r src; do
        obj="$work/obj/${src//\//_}.o"
        objects+=("$obj")
        echo "build $obj: cc $src"
        # These units also reference operators absent from the installed MetaX headers.
        case "$src" in
            csrc/layers/linear/base_linear.cpp|\
            csrc/layers/linear/fused_linear.cpp|\
            csrc/layers/linear/linear.cpp|\
            csrc/layers/quantization/none_quantization.cpp|\
            csrc/models/deepseek_v2/deepseek_v2_moe.cpp|\
            csrc/models/ernie4_5_vl/ernie4_5_vision.cpp|\
            csrc/models/gemma4/gemma4_for_conditional_generation.cpp|\
            csrc/models/kimi_k25/kimi_k25_vision.cpp|\
            csrc/models/kimi_k3/kimi_k3_vision.cpp|\
            csrc/models/mamba/mamba_for_causal_lm.cpp|\
            csrc/models/minicpmv/resampler.cpp|\
            csrc/models/qwen3_5/qwen3_5_vision.cpp|\
            csrc/models/qwen3_moe/qwen3_moe_topk_router.cpp)
                echo "  extra = -O0 -I$ops/src -I$ops/generated/include" ;;
            csrc/layers/moe/router/topk_router.cpp)
                echo "  extra = -O0 -I$ops/src -I$ops/include -I$ops/generated/include -include base/topk_sigmoid.h -include base/moe_fused_gate.h" ;;
            csrc/layers/moe/runner/cuda_fused_moe_runner.cpp)
                echo "  extra = -O0 -I$ops/src -I$ops/include -I$ops/generated/include -include base/moe_align_block_size.h" ;;
            csrc/layers/quantization/compressed_tensors.cpp)
                echo "  extra = -O0 -I$ops/src -I$ops/include -I$ops/generated/include -include base/per_channel_quant_i8.h -include base/i8_gemm.h" ;;
            csrc/layers/quantization/w4_execution.cpp)
                echo "  extra = -O0 -I$ops/src -I$ops/include -I$ops/generated/include -include base/w4_marlin_gemm.h" ;;
            csrc/layers/quantization/w4_marlin_adapter.cpp)
                echo "  extra = -O0 -I$ops/src -I$ops/include -I$ops/generated/include -include base/w4_marlin_parameters.h -include base/w4_marlin_repack.h" ;;
            csrc/models/deepseek_v2/deepseek_v2_attention.cpp|\
            csrc/models/deepseek_v2/deepseek_v2_mla_attention.cpp|\
            csrc/models/kimi_k25/kimi_k25_attention.cpp|\
            csrc/models/videonsa/videonsa_attention.cpp|\
            csrc/models/videonsa/videonsa_for_conditional_generation.cpp|\
            csrc/models/videonsa/videonsa_vision.cpp)
                echo "  extra = -O0 -I$ops/src -I$ops/include -I$ops/generated/include -include base/pad.h" ;;
        esac
    done < <(git ls-files 'csrc/*.cc' 'csrc/*.cpp' | LC_ALL=C sort)
    echo "build python/_infinilm.so: link  ${objects[*]}"
} > "$work/lm.ninja"
if [[ ${1:-} == --plan-only ]]; then
    ninja -f "$work/lm.ninja" -n
    exit
fi
ninja -f "$work/lm.ninja" -j "$jobs"
python -c 'import infinilm'
