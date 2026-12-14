#!/usr/bin/env python3
"""E09 pilot diagnosis. Read local files only; Python standard library."""
import argparse
import json
import math
import re
from pathlib import Path

METRIC = re.compile(
    r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+(\S+)'
)
LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"\\])*)"')

def read_metrics(path):
    data = {}
    for line in path.read_text().splitlines():
        m = METRIC.match(line)
        if not m:
            continue
        name, label_text, value = m.groups()
        try:
            val = float(value)
        except ValueError:
            continue
        if math.isfinite(val):
            labels = tuple(sorted(LABEL.findall(label_text or "")))
            data[(name, labels)] = val
    return data

def total(data, name, **wanted):
    values = [
        val for (metric, labels), val in data.items()
        if metric == name and all(dict(labels).get(k) == v
                                  for k, v in wanted.items())
    ]
    return sum(values) if values else None

def delta(before, after, name, **wanted):
    # Compare individual labeled series; do not silently accept a reset.
    def select(data):
        return {labels: val for (metric, labels), val in data.items()
                if metric == name and all(dict(labels).get(k) == v
                                         for k, v in wanted.items())}
    a, b = select(before), select(after)
    if not a or not b or a.keys() != b.keys():
        return None
    diffs = [b[k] - a[k] for k in a]
    return None if any(x < -1e-9 for x in diffs) else round(sum(diffs), 9)

def hist(before, after, base):
    n = delta(before, after, base + "_count")
    s = delta(before, after, base + "_sum")
    return {"count": n, "mean_ms": round(s / n * 1000, 3)
            if n is not None and n > 0 and s is not None else None}

def trace_info(path):
    rows = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    if len(rows) < 2:
        raise ValueError(f"Trace must have at least two requests: {path}")
    triplets = [(float(r["timestamp"]), int(r["input_length"]),
                 int(r["output_length"])) for r in rows]
    if any(not math.isfinite(t) or i <= 0 or o <= 0 or i+o > 8192
           for t,i,o in triplets):
        raise ValueError(f"Invalid timestamp or lengths: {path}")
    ts = [x[0] for x in triplets]
    if ts != sorted(ts) or ts[-1] <= ts[0]:
        raise ValueError(f"Trace timestamps must be sorted with positive span: {path}")
    span = ts[-1] - ts[0]  # synthetic trace is in seconds; verify generator
    return triplets, {"requests": len(rows), "span_s_at_multiplier_1": span,
                      "nominal_rps": (len(rows)-1)/span,
                      "mean_input_tokens": sum(x[1] for x in triplets)/len(rows),
                      "mean_output_tokens": sum(x[2] for x in triplets)/len(rows),
                      "scale_for_1_rps": (len(rows)-1)/span,
                      "scale_for_2_rps": (len(rows)-1)/span/2}

def report(prefix):
    b = read_metrics(Path(str(prefix)+".before.txt"))
    a = read_metrics(Path(str(prefix)+".after.txt"))
    ps = [total(d, "process_start_time_seconds") for d in (b,a)]
    if None not in ps and ps[0] != ps[1]:
        raise ValueError(f"Process start time changed: {prefix}")
    out = {"run": str(prefix), "process_start_time": ps}
    for short, name, labels in [
        ("queries","prefix_cache_queries_total",{}),
        ("hits","prefix_cache_hits_total",{}),
        ("prompt","prompt_tokens_total",{}),
        ("local_compute","prompt_tokens_by_source_total",{"source":"local_compute"}),
        ("local_cache_hit","prompt_tokens_by_source_total",{"source":"local_cache_hit"}),
        ("preemptions","num_preemptions_total",{}),
        ("success","request_success_total",{}),
        ("output","generation_tokens_total",{}),
    ]:
        out[short] = delta(b,a,"vllm:"+name,**labels)
    q, h = out["queries"], out["hits"]
    out["hit_rate_pct"] = round(h/q*100,3) if q and h is not None else None
    for short, name in [
        ("queue","request_queue_time_seconds"),
        ("prefill","request_prefill_time_seconds"),
        ("decode","request_decode_time_seconds"),
        ("server_ttft","time_to_first_token_seconds"),
        ("server_e2e","e2e_request_latency_seconds"),
    ]:
        out[short] = hist(b,a,"vllm:"+name)
    out["prefill_kv_computed_tokens_sum"] = delta(
        b,a,"vllm:request_prefill_kv_computed_tokens_sum")
    out["prefill_kv_computed_tokens_count"] = delta(
        b,a,"vllm:request_prefill_kv_computed_tokens_count")
    for name in ("num_requests_running","num_requests_waiting","kv_cache_usage_perc"):
        out[name+"_before_after"] = [total(d,"vllm:"+name) for d in (b,a)]
    f = Path(str(prefix)+".json")
    if f.exists():
        result = json.loads(f.read_text())
        out["json_keys"] = sorted(result.keys()) if isinstance(result,dict) else None
        # Keep CLI-reported totals separate from server-counter deltas.
        if isinstance(result,dict):
            out["bench_summary"] = {
                k: result[k] for k in (
                    "completed","failed","duration","total_input","total_output",
                    "request_throughput","mean_ttft_ms","p95_ttft_ms",
                    "mean_tpot_ms","p95_tpot_ms","p95_itl_ms","p95_e2el_ms",
                    "max_concurrent_requests","request_goodput"
                ) if k in result
            }
    return out

def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", help="Result prefix without .json/.before.txt")
    args = p.parse_args()
    m, mi = trace_info(Path("traces/mixed.jsonl"))
    u, ui = trace_info(Path("traces/unique.jsonl"))
    print(json.dumps({"mixed":mi,"unique":ui,"timestamps_lengths_match":m==u},
                     ensure_ascii=False))
    if m != u:
        raise SystemExit("Trace pair has different arrival timestamps or lengths")
    for run in args.runs:
        print(json.dumps(report(Path(run)),ensure_ascii=False))
    print("null = absent, changed label set, or counter reset; not zero.")
    print("Snapshot deltas may include the CLI initial single-prompt test.")
    print("Before/after gauges do not measure peak in-flight KV usage.")

if __name__ == "__main__":
    main()
