#!/usr/bin/env bash
# N06 昇腾版在线服务压测脚本：
#   bash bench/funasr_ascend/benchmarks/run_http_npu.sh \
#       <output_root> <run_name> <native|triton|bucket|padded|hybrid> <eager|graph> <max_seqs> <kv_gib> <phase...>
#
# Phase 格式：name:concurrency:rate:arrival:seed（例：closed16:16:0:uniform:20261221）
# 关键环境变量（按实际 ModelArts / NPU 路径覆盖）：
#   MODEL_DIR            模型目录（必填）
#   MANIFEST_DIR         含 pilot.json 与 holdout.json 的目录（必填）
#   OVERLAY_DIR          已验证的 Packed/FSMN 完整 overlay 根目录（必填）
#   PORT                 默认 18153
#   SLO_MS               默认 1200（正式 NPU SLO 按 A1 pilot 冻结后通过此变量覆盖）
#   GRAPH_COMP_CONFIG    engine=graph 时传给 --compilation-config 的 JSON（需按实测 vllm-ascend 版本核验）
#   FUNASR_FSMN_KERNEL   persistent（默认）| grid
#   FUNASR_FSMN_TILE_POLICY fixed（默认）| auto
set -euo pipefail

if [[ $# -lt 7 ]]; then
    echo "Usage: $0 output_root run_name mode engine seqs kv_gib phase..." >&2
    exit 1
fi

output_root=$1
run_name=$2
mode=$3
engine=$4
seqs=$5
kv_gib=$6
shift 6

: "${MODEL_DIR:?Please export MODEL_DIR=/path/to/Fun-ASR-Nano-2512-vllm}"
: "${MANIFEST_DIR:?Please export MANIFEST_DIR=/path/to/holdout_audio}"
: "${OVERLAY_DIR:?Please export OVERLAY_DIR=/path/to/fsmn_overlay}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PORT:-18153}"
SLO_MS="${SLO_MS:-1200}"
VLLM_BIN="${VLLM_BIN:-vllm}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
test -f "$OVERLAY_DIR/vllm/__init__.py"
test -f "$OVERLAY_DIR/vllm/model_executor/models/funasr.py"

mkdir -p "$output_root"
run="$output_root/${run_name}_${mode}"
mkdir "$run"
run="$(realpath "$run")"

export PYTHONPATH="${OVERLAY_DIR}${PYTHONPATH:+:$PYTHONPATH}"

export PYTHONDONTWRITEBYTECODE=1
export FUNASR_FSMN_MODE="$mode"
export FUNASR_FSMN_TILE_POLICY="${FUNASR_FSMN_TILE_POLICY:-fixed}"
export FUNASR_FSMN_KERNEL="${FUNASR_FSMN_KERNEL:-persistent}"

cache="${CACHE_ROOT:-$output_root/.cache}/$mode-$engine-$seqs-$kv_gib"
export VLLM_CACHE_ROOT="$cache/vllm"
export XDG_CACHE_HOME="$cache/xdg"
export TRITON_CACHE_DIR="${FUNASR_SHARED_TRITON_CACHE_DIR:-$cache/triton}"

if command -v ss >/dev/null 2>&1 && ss -ltn | grep -q ":${PORT} "; then
    echo "Port $PORT is already occupied" >&2
    exit 1
fi

if command -v npu-smi >/dev/null 2>&1; then
    npu-smi info > "$run/npu_before.txt"
    if grep -qE '\|[[:space:]]+[0-9]+[[:space:]]+\|.*python|vllm' "$run/npu_before.txt"; then
        echo "WARN: Detected existing python/vllm process in npu_before.txt; verify NPU is idle!" >&2
    fi
fi

startup_attempts="${STARTUP_ATTEMPTS:-360}"
case "$engine" in
    eager)
        graph_args=(--enforce-eager)
        ;;
    graph)
        if [[ -n "${GRAPH_COMP_CONFIG:-}" ]]; then
            graph_args=(--compilation-config "$GRAPH_COMP_CONFIG")
        else
            echo "Graph mode requires a verified GRAPH_COMP_CONFIG for this installed vLLM Ascend version." >&2
            exit 2
        fi
        startup_attempts="${STARTUP_ATTEMPTS:-600}"
        ;;
    *)
        echo "Unknown engine: $engine (expected eager or graph)" >&2
        exit 1
        ;;
esac

command=(
    "$VLLM_BIN" serve "$MODEL_DIR"
    --served-model-name funasr-nano
    --host 127.0.0.1 --port "$PORT"
    --dtype bfloat16 --tensor-parallel-size 1
    --max-model-len 4096 --max-num-seqs "$seqs"
    --max-num-batched-tokens 4096
    --gpu-memory-utilization 0.75
    --kv-cache-memory-bytes "$((kv_gib * 1073741824))"
    --no-enable-prefix-caching --mm-processor-cache-gb 0
    --limit-mm-per-prompt '{"audio":1}'
    "${graph_args[@]}"
)

printf '%q ' "${command[@]}" > "$run/command.txt"
printf '\nPYTHONPATH=%s\nMODE=%s\nKERNEL=%s\nASCEND_VISIBLE_DEVICES=%s\nASCEND_RT_VISIBLE_DEVICES=%s\n' \
    "${PYTHONPATH:-}" "$mode" "$FUNASR_FSMN_KERNEL" "${ASCEND_VISIBLE_DEVICES:-provider-managed}" "${ASCEND_RT_VISIBLE_DEVICES:-provider-managed}" >> "$run/command.txt"
printf '%s\n' "$@" > "$run/phases.txt"

if [[ -n "${OVERLAY_DIR:-}" && -f "$OVERLAY_DIR/vllm/model_executor/models/funasr.py" ]]; then
    sha256sum "$OVERLAY_DIR/vllm/model_executor/models/funasr.py" > "$run/source.sha256"
    if [[ -f "$OVERLAY_DIR/vllm/model_executor/models/funasr_fsmn_npu.py" ]]; then
        sha256sum "$OVERLAY_DIR/vllm/model_executor/models/funasr_fsmn_npu.py" >> "$run/source.sha256"
    fi
fi

"${command[@]}" > "$run/server.log" 2>&1 &
server=$!
sampler=

cleanup() {
    if [[ -n "$sampler" ]]; then
        kill -TERM "$sampler" 2>/dev/null || true
        wait "$sampler" 2>/dev/null || true
    fi
    if kill -0 "$server" 2>/dev/null; then
        kill -TERM "$server" 2>/dev/null || true
    fi
    wait "$server" 2>/dev/null || true
    if command -v npu-smi >/dev/null 2>&1; then
        npu-smi info > "$run/npu_after.txt" || true
    fi
}
trap cleanup EXIT

for _ in $(seq 1 "$startup_attempts"); do
    if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
        break
    fi
    if ! kill -0 "$server" 2>/dev/null; then
        tail -n 80 "$run/server.log" >&2
        exit 1
    fi
    sleep 0.5
done

curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null
curl -fsS "http://127.0.0.1:${PORT}/v1/models" > "$run/models.json"

client=("$PYTHON_BIN" -B -u "$SCRIPT_DIR/http_eval.py" --url "http://127.0.0.1:${PORT}")
echo "WARMUP $run_name $mode $engine seqs=$seqs KV=$kv_gib"
"${client[@]}" --manifest "$MANIFEST_DIR/pilot.json" --out "$run/warmup.json" --concurrency "$seqs"
grep -m1 "FunASR FSMN mode=$mode" "$run/server.log"

if [[ "$mode" == triton || "$mode" == hybrid ]]; then
    grep -m1 "FunASR FSMN mode=$mode" "$run/server.log"
    grep -m1 'FunASR FSMN executing Triton path' "$run/server.log"
elif [[ "$mode" == bucket || "$mode" == padded ]]; then
    grep -m1 "FunASR FSMN mode=$mode" "$run/server.log"
    grep -m1 'FunASR FSMN executing batched Conv1d path' "$run/server.log"
fi

snapshot() {
    curl -fsS "http://127.0.0.1:${PORT}/metrics" > "$run/after_$1.prom"
}
snapshot warmup

for phase in "$@"; do
    IFS=: read -r name concurrency rate arrival seed <<< "$phase"
    echo "PHASE $run_name $mode $name"
    if [[ "${FUNASR_GAUGE_SAMPLE:-0}" == 1 ]]; then
        "$PYTHON_BIN" -B "$SCRIPT_DIR/sample_metrics.py" \
            --url "http://127.0.0.1:${PORT}/metrics" \
            --out "$run/$name.gauges.csv" > "$run/$name.sampler.log" 2>&1 &
        sampler=$!
    fi
    "${client[@]}" \
        --manifest "$MANIFEST_DIR/holdout.json" \
        --out "$run/$name.json" \
        --concurrency "$concurrency" \
        --rate "$rate" \
        --arrival "$arrival" \
        --seed "$seed" \
        --slo-ms "$SLO_MS"
    if [[ -n "$sampler" ]]; then
        kill -TERM "$sampler" 2>/dev/null || true
        wait "$sampler" 2>/dev/null || true
        sampler=
    fi
    snapshot "$name"
done
if grep -q 'FunASR FSMN unsupported layer/layout' "$run/server.log"; then
    echo "Optimized path fell back; preserve logs for diagnosis before using throughput results." >&2
    exit 2
fi
