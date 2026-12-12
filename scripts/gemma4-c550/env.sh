# Source from Bash on the MACA 3.10.2 image.
export MACA_PATH=${MACA_PATH:-/opt/maca}
export MACA_CLANG_PATH="$MACA_PATH/mxgpu_llvm/bin"
export PATH="/opt/conda/bin:$MACA_CLANG_PATH:$MACA_PATH/bin:$PATH"
export INFINI_ROOT=${INFINI_ROOT:-/data/sdk}
export LD_LIBRARY_PATH="$INFINI_ROOT/lib:$MACA_PATH/lib:$MACA_PATH/ompi/lib:$MACA_PATH/ucx/lib:/opt/mxdriver/lib:${LD_LIBRARY_PATH:-}"
export LIBRARY_PATH="/opt/mxdriver/lib:${LIBRARY_PATH:-}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
if [[ -f "$MACA_PATH/mxgpu_llvm/lib/libomp.so" ]]; then
    export LD_PRELOAD="$MACA_PATH/mxgpu_llvm/lib/libomp.so${LD_PRELOAD:+:$LD_PRELOAD}"
fi
export PYTHONPATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/python${PYTHONPATH:+:$PYTHONPATH}"
