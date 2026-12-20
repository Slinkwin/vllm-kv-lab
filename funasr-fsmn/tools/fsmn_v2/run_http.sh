#!/usr/bin/env bash
# run_http.sh output_root run_name native|triton eager|graph|hybrid max_seqs kv_gib phase...
# Phase format: name:concurrency:rate:arrival:seed. All runs get new output folders.
set -euo pipefail
output_root=$1
run_name=$2
mode=$3
engine=$4
seqs=$5
kv_gib=$6
shift 6
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
mkdir -p "$output_root"
run="$output_root/${run_name}_${mode}"
mkdir "$run"
run=$(realpath "$run")
python_bin=${PYTHON_BIN:-python}
vllm_bin=${VLLM_BIN:-vllm}
case "$mode" in
    native) overlay=packed_v2 ;;
    triton|bucket|padded) overlay=fsmn_v2 ;;
    *) echo "Unknown mode $mode"; exit 1 ;;
esac
overlay=${FUNASR_OVERLAY_OVERRIDE:-$overlay}
export PYTHONPATH="$root/overlays/$overlay:$root/deps/service"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0 FUNASR_FSMN_MODE="$mode" FUNASR_FSMN_TILE_POLICY=auto
cache="$root/cache/http-v2/$mode-$engine-$seqs-$kv_gib"
export VLLM_CACHE_ROOT="$cache/vllm" XDG_CACHE_HOME="$cache/xdg"
export TRITON_CACHE_DIR="$cache/triton" TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
unset VLLM_ENABLE_V1_MULTIPROCESSING || true
if [[ "${FUNASR_BATCH_DIAG:-0}" == 1 ]]; then
    export FUNASR_BATCH_LOG="$run/batches.csv"
fi

if ss -ltn | grep -q ':18153 '; then
    echo "Port 18153 is already occupied"; exit 1
fi
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv > "$run/gpu_before.csv"
if [[ $(wc -l < "$run/gpu_before.csv") -gt 1 ]]; then
    echo "GPU has an existing compute process"; exit 1
fi

startup_attempts=300
case "$engine" in
    eager) graph_args=(--enforce-eager) ;;
    graph) graph_args=(--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","compile_mm_encoder":false,"cudagraph_mm_encoder":false}') ;;
    hybrid) graph_args=(--compilation-config '{"mode":3,"cudagraph_mode":"FULL_AND_PIECEWISE","compile_mm_encoder":false,"cudagraph_mm_encoder":false}'); startup_attempts=600 ;;
    *) echo "Unknown engine $engine"; exit 1 ;;
esac
if [[ "${FUNASR_BATCH_DIAG:-0}" == 1 && "$engine" != eager ]]; then
    graph_args+=(--cudagraph-metrics --enable-logging-iteration-details)
fi
command=("$vllm_bin" serve "$root/models/native" --served-model-name funasr-nano
    --host 127.0.0.1 --port 18153 --dtype bfloat16 --tensor-parallel-size 1
    --max-model-len 4096 --max-num-seqs "$seqs" --max-num-batched-tokens 4096
    --gpu-memory-utilization 0.75 --kv-cache-memory-bytes "$((kv_gib * 1073741824))"
    --no-enable-prefix-caching --mm-processor-cache-gb 0
    --limit-mm-per-prompt '{"audio":1}' "${graph_args[@]}")
printf '%q ' "${command[@]}" > "$run/command.txt"
printf '\nPYTHONPATH=%s\nMODE=%s\n' "$PYTHONPATH" "$mode" >> "$run/command.txt"
sha256sum "$root/overlays/$overlay/vllm/model_executor/models/funasr.py" > "$run/source.sha256"
if [[ "$mode" != native ]]; then
    sha256sum "$root/overlays/$overlay/vllm/model_executor/models/funasr_fsmn.py" >> "$run/source.sha256"
fi
printf '%s\n' "$@" > "$run/phases.txt"
"${command[@]}" > "$run/server.log" 2>&1 &
server=$!
sampler=
cleanup() {
    if [[ -n "$sampler" ]]; then kill -TERM "$sampler" 2>/dev/null || true; wait "$sampler" 2>/dev/null || true; fi
    if kill -0 "$server" 2>/dev/null; then kill -TERM "$server" 2>/dev/null || true; fi
    wait "$server" 2>/dev/null || true
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv > "$run/gpu_after.csv" || true
}
trap cleanup EXIT
for _ in $(seq 1 "$startup_attempts"); do
    if curl -fsS http://127.0.0.1:18153/health >/dev/null 2>&1; then break; fi
    if ! kill -0 "$server" 2>/dev/null; then tail -60 "$run/server.log"; exit 1; fi
    sleep .5
done
curl -fsS http://127.0.0.1:18153/health >/dev/null
curl -fsS http://127.0.0.1:18153/v1/models > "$run/models.json"

client=("$python_bin" -B -u tools/fsmn_v2/http_eval.py)
echo "WARMUP $run_name $mode $engine seqs=$seqs KV=$kv_gib"
"${client[@]}" --manifest datasets/holdout_audio/pilot.json --out "$run/warmup.json" --concurrency "$seqs"
if [[ "$mode" == triton ]]; then
    grep -m1 'FunASR FSMN mode=triton' "$run/server.log"
    grep -m1 'FunASR FSMN executing Triton path' "$run/server.log"
fi
snapshot() {
    curl -fsS http://127.0.0.1:18153/metrics > "$run/after_$1.prom"
    if [[ -f "$run/batches.csv" ]]; then
        wc -l < "$run/batches.csv" > "$run/$1.batch_count"
        wc -l < "$run/server.log" > "$run/$1.log_count"
    fi
}
snapshot warmup
for phase in "$@"; do
    IFS=: read -r name concurrency rate arrival seed <<< "$phase"
    echo "PHASE $run_name $mode $name"
    if [[ "${FUNASR_BATCH_DIAG:-0}" == 1 ]]; then
        "$python_bin" -B tools/fsmn_v2/sample_metrics.py --out "$run/$name.gauges.csv" > "$run/$name.sampler.log" 2>&1 &
        sampler=$!
    fi
    "${client[@]}" --manifest datasets/holdout_audio/holdout.json --out "$run/$name.json" \
        --concurrency "$concurrency" --rate "$rate" --arrival "$arrival" \
        --seed "$seed" --slo-ms 1200
    if [[ -n "$sampler" ]]; then
        kill -TERM "$sampler" 2>/dev/null || true
        wait "$sampler" 2>/dev/null || true
        sampler=
    fi
    snapshot "$name"
done
