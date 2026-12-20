#!/usr/bin/env bash
# Freeze rates from the A1 configuration matrix before any A2 high-load run.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
base=${1:-results/v2_20261220}
mkdir -p "$base/f05_open"
read -r near over < <(python3 - "$base" <<'PY'
import json
import sys
from pathlib import Path

base = Path(sys.argv[1])
summary = json.loads((base / "f05_config_summary.json").read_text())
chosen = summary["graph64kv4"]
capacity = max(chosen[name]["medians"]["native"]["req_s"] for name in ("closed16", "closed64"))
near, over = round(capacity * 0.9), round(capacity * 1.15)
freeze = {"config": "graph64kv4", "a1_closed_capacity_req_s": capacity,
          "near_rate": near, "over_rate": over, "near_factor": 0.9, "over_factor": 1.15,
          "seeds": [20261221, 20261222, 20261223], "slo_ms": 1200, "burst_size": 8}
with (base / "f05_open/rate_freeze.json").open("x") as file:
    json.dump(freeze, file, indent=2)
print(near, over)
PY
)
echo "OPEN RATE FREEZE near=$near over=$over"
for pair in 1 2 3; do
    if (( pair % 2 )); then modes=(native triton); else modes=(triton native); fi
    seed=$((20261220+pair))
    for mode in "${modes[@]}"; do
        bash tools/fsmn_v2/run_http.sh "$base/f05_open" "graph64kv4_pair${pair}" "$mode" graph 64 4 \
            "uniform_near:128:$near:uniform:$seed" "poisson_near:128:$near:poisson:$seed" \
            "poisson_over:128:$over:poisson:$seed" "burst_near:128:$near:burst:$seed"
    done
done
python3 tools/fsmn_v2/summarize.py "$base/f05_open" --out "$base/f05_open_summary.json"
