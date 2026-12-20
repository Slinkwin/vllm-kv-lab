#!/usr/bin/env bash
# Targeted investigation of mixed prefill/decode steps with a separate LLM-only
# piecewise compilation configuration. Reuse the earlier frozen Poisson rate.
set -euo pipefail
first=${1:-1}
last=${2:-1}
base=${3:-results/v2_20261220}
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
over=$(python3 - "$base" <<'PY'
import json,sys
from pathlib import Path
print(json.loads((Path(sys.argv[1])/"f05_open/rate_freeze.json").read_text())["over_rate"])
PY
)
for pair in $(seq "$first" "$last"); do
    if (( pair % 2 )); then modes=(native triton); else modes=(triton native); fi
    seed=$((20261220+pair))
    for mode in "${modes[@]}"; do
        bash tools/fsmn_v2/run_http.sh "$base/f05_hybrid" "hybrid64kv4_pair${pair}" "$mode" hybrid 64 4 \
            closed16:16:0:uniform:20261220 closed64:64:0:uniform:20261220 \
            "poisson_previous_over:128:$over:poisson:$seed"
    done
done
python3 tools/fsmn_v2/summarize.py "$base/f05_hybrid" --out "$base/f05_hybrid_summary.json"
