"""Diagnostic-only time series of vLLM scheduler and KV cache gauges."""
from __future__ import annotations

import argparse
import csv
import time
from urllib.request import urlopen

GAUGES = (
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:kv_cache_usage_perc",
    "vllm:num_preemptions_total",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:18153/metrics")
    parser.add_argument("--interval", type=float, default=0.25)
    args = parser.parse_args()
    with open(args.out, "x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["monotonic_s", *GAUGES])
        while True:
            try:
                with urlopen(args.url, timeout=1) as response:
                    values = {}
                    for line in response.read().decode().splitlines():
                        if line.startswith("vllm:"):
                            name, value = line.rsplit(maxsplit=1)
                            metric = name.split("{", 1)[0]
                            if metric in GAUGES:
                                values[metric] = float(value)
                    writer.writerow([time.monotonic(), *(values.get(k, "") for k in GAUGES)])
                    file.flush()
            except (OSError, ValueError) as exc:
                print("METRICS_SAMPLE_ERROR", repr(exc), flush=True)
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
