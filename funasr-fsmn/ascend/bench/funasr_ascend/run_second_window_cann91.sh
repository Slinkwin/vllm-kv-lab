#!/usr/bin/env bash
# Resume formal evaluation after a ModelArts Notebook restart. Run from project root.
set -eo pipefail
run_name=${1:?Provide a new result directory name}
source modelarts_cann91_runtime.sh
set -u
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONPATH="$PWD/overlays/cann91_fsmn:$PYTHONPATH"
export TRITON_CACHE_DIR="$PWD/.triton-cann91"
export FUNASR_FSMN_TILE_POLICY=fixed FUNASR_FSMN_BLOCK_T=64 FUNASR_FSMN_BLOCK_D=64
export FUNASR_FSMN_KERNEL=grid PYTHONUNBUFFERED=1
test ! -e "results/$run_name"
test ! -e "results/${run_name}_triton_trace"
python bench/funasr_ascend/benchmarks/offline_continuous_npu.py \
    --model models/native --manifest datasets/holdout_audio/holdout.json \
    --out "results/$run_name" --modes native,padded,triton \
    --encoder-first --encoder-profile-dir "results/${run_name}_triton_trace" \
    --encoder-profile-modes triton --continuous-modes auto --pairs 3 --require-npu
