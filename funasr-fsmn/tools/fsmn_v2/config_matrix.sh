#!/usr/bin/env bash
set -euo pipefail
config=$1
first=${2:-1}
last=${3:-3}
output=${4:-results/v2_20261220/f05_configs}
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
case "$config" in
    eager16kv1) engine=eager; seqs=16; kv=1 ;;
    graph16kv1) engine=graph; seqs=16; kv=1 ;;
    graph64kv1) engine=graph; seqs=64; kv=1 ;;
    graph64kv4) engine=graph; seqs=64; kv=4 ;;
    *) echo "Unknown config $config"; exit 1 ;;
esac
for pair in $(seq "$first" "$last"); do
    if (( pair % 2 )); then modes=(native triton); else modes=(triton native); fi
    for mode in "${modes[@]}"; do
        bash tools/fsmn_v2/run_http.sh "$output" "${config}_pair${pair}" "$mode" "$engine" "$seqs" "$kv" \
            closed16:16:0:uniform:20261220 closed64:64:0:uniform:20261220
    done
done
