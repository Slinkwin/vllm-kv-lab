#!/usr/bin/env bash
# A single exploratory HTTP closed-loop pair on the verified CANN 9.1 runtime.
set -eo pipefail
run_name=${1:?Provide a new result directory name}
source modelarts_cann91_runtime.sh
set -u
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ENABLE_V1_MULTIPROCESSING=1
export MODEL_DIR="$PWD/models/native" MANIFEST_DIR="$PWD/datasets/holdout_audio"
export OVERLAY_DIR="$PWD/overlays/cann91_fsmn"
export FUNASR_FSMN_TILE_POLICY=fixed FUNASR_FSMN_BLOCK_T=64 FUNASR_FSMN_BLOCK_D=64
export FUNASR_FSMN_KERNEL=grid FUNASR_SHARED_TRITON_CACHE_DIR="$PWD/.triton-cann91"
export SLO_MS=0 STARTUP_ATTEMPTS=360 PYTHONUNBUFFERED=1
export PORT=18153
test ! -e "results/$run_name"
for mode in native hybrid; do
    bash bench/funasr_ascend/benchmarks/run_http_npu.sh \
        "results/$run_name" eager16_pair1 "$mode" eager 16 1 \
        closed16:16:0:uniform:20261222
done
