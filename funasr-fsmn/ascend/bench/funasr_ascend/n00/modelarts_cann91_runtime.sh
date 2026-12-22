# Source in the ModelArts experiment shell; use paths supplied by the preset.
FUNASR_ROOT="${FUNASR_ROOT:-$PWD}"
source "$FUNASR_ROOT/.venv/bin/activate"
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1
export LD_LIBRARY_PATH="/usr/local/Ascend/cann-9.1.0/opp/built-in/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$FUNASR_ROOT/bench/funasr_ascend/benchmarks${PYTHONPATH:+:$PYTHONPATH}"
