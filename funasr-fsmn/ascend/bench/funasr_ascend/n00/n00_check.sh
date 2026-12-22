#!/usr/bin/env bash
# N00 一键环境体检脚本：在 ModelArts 西南-贵阳一（1*ascend-snt9b1）或任意昇腾 910B Linux 环境下运行。
# 用法：
#   bash bench/funasr_ascend/n00/n00_check.sh [OUT_DIR] [MODEL_DIR]
set -euo pipefail

OUT_DIR="${1:-results/funasr_ascend/n00_$(date +%Y%m%d_%H%M%S)}"
MODEL_DIR="${2:-${MODEL_DIR:-}}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

mkdir -p "$(dirname "$OUT_DIR")"
mkdir "$OUT_DIR"
LOG="$OUT_DIR/n00_env.txt"

{
    echo "=== Timestamp ==="
    date -Is

    echo ""
    echo "=== Host & OS ==="
    uname -a
    cat /etc/os-release || true
    lscpu | head -n 25 || true
    free -h || true
    df -h . /tmp || true

    echo ""
    echo "=== NPU Hardware & Driver ==="
    if command -v npu-smi >/dev/null 2>&1; then
        npu-smi info || true
        echo "--- npu-smi board/memory detail ---"
        npu-smi info -t board -i 0 || true
    else
        echo "ERROR: npu-smi not found"
    fi

    echo ""
    echo "=== CANN & Ascend Env ==="
    env | grep -E '^(ASCEND_VISIBLE_DEVICES|ASCEND_RT_VISIBLE_DEVICES|ASCEND_HOME_PATH|ASCEND_TOOLKIT_HOME|ASCEND_OPP_PATH|LD_LIBRARY_PATH|PYTHONPATH)=' | sort || true
    for ver_file in \
        /usr/local/Ascend/ascend-toolkit/latest/version.cfg \
        /usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/ascend_toolkit_install.info \
        /usr/local/Ascend/ascend-toolkit/latest/x86_64-linux/ascend_toolkit_install.info \
        /usr/local/Ascend/driver/version.info \
        /usr/local/Ascend/firmware/version.info; do
        if [[ -f "$ver_file" ]]; then
            echo "--- $ver_file ---"
            cat "$ver_file"
        fi
    done

    echo ""
    echo "=== Python & Packages ==="
    which python3 || which python || true
    python3 -V || python -V || true
    python3 -m pip show vllm vllm-ascend torch torch-npu triton triton-ascend safetensors soundfile aiohttp 2>&1 || true

    echo ""
    echo "=== Profiler CLI ==="
    if command -v msprof >/dev/null 2>&1; then
        which msprof
        msprof --help | head -n 25 || true
    else
        echo "WARN: msprof not found in PATH"
    fi

    if [[ -n "$MODEL_DIR" && -d "$MODEL_DIR" ]]; then
        echo ""
        echo "=== Model Weight SHA256 Check ==="
        echo "MODEL_DIR=$MODEL_DIR"
        ls -lh "$MODEL_DIR"
        if [[ -f "$MODEL_DIR/model.safetensors" ]]; then
            sha256sum "$MODEL_DIR/model.safetensors"
        fi
        if [[ -f "$MODEL_DIR/config.json" ]]; then
            echo "--- config.json ---"
            cat "$MODEL_DIR/config.json"
        fi
    else
        echo ""
        echo "=== Model Weight Check Skipped (MODEL_DIR not provided or missing) ==="
    fi
} 2>&1 | tee "$LOG"

echo ""
echo "=== Running N00 Operator & Tooling Smoke Test ==="
options=()
if [[ "${N00_FAST:-0}" == 1 ]]; then
    options+=(--skip-triton --skip-profiler)
fi
python3 -B -u "$SCRIPT_DIR/n00_op_smoke.py" --out "$OUT_DIR/n00_smoke.json" --prof-dir "$OUT_DIR/prof_smoke" "${options[@]}"
echo "N00 check finished. Artifacts saved to: $OUT_DIR"
