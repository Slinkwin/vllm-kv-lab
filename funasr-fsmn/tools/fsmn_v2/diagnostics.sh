#!/usr/bin/env bash
# Create dedicated instrumented copies. These results are for attribution only.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
base=${1:-results/v2_20261220}
suffix=${2:-diag}
for overlay in packed_v2 fsmn_v2; do
    dst="overlays/${overlay}_${suffix}"
    mkdir "$dst"
    cp -a --reflink=auto "overlays/$overlay/vllm" "$dst/"
    python3 tools/fsmn/instrument_batches.py "overlays/$overlay/vllm/model_executor/models/funasr.py" \
        "$dst/vllm/model_executor/models/funasr.py"
done
read -r near over < <(python3 - "$base" <<'PY'
import sys,json
from pathlib import Path
d=json.loads((Path(sys.argv[1])/"f05_open/rate_freeze.json").read_text())
print(d["near_rate"],d["over_rate"])
PY
)
for setting in graph16kv1 graph64kv1 graph64kv4; do
    case "$setting" in
        graph16kv1) n=16; kv=1 ;;
        graph64kv1) n=64; kv=1 ;;
        graph64kv4) n=64; kv=4 ;;
    esac
    for mode in native triton; do
        if [[ "$mode" == native ]]; then overlay="packed_v2_${suffix}"; else overlay="fsmn_v2_${suffix}"; fi
        phases=(closed16:16:0:uniform:20261220 closed64:64:0:uniform:20261220)
        if [[ "$setting" == graph64kv4 ]]; then
            phases+=("poisson_near:128:$near:poisson:20261221" "poisson_over:128:$over:poisson:20261221")
        fi
        FUNASR_BATCH_DIAG=1 FUNASR_OVERLAY_OVERRIDE="$overlay" \
            bash tools/fsmn_v2/run_http.sh "$base/f05_diagnostics" "$setting" "$mode" graph "$n" "$kv" "${phases[@]}"
    done
done
python3 tools/fsmn_v2/summarize.py "$base/f05_diagnostics" --out "$base/f05_diagnostic_summary.json"
