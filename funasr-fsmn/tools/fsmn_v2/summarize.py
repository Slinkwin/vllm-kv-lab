"""Summarize any paired run directory without hard-coded diagnostic round names."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
import statistics


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def metrics(path):
    data = {}
    for line in path.read_text().splitlines():
        if line.startswith("vllm:"):
            key, value = line.rsplit(maxsplit=1)
            data[key.split("{", 1)[0]] = float(value)
    return data


def phase_metrics(before, after):
    a, b = metrics(before), metrics(after)
    values = {}
    for metric in ("request_queue_time_seconds", "request_prefill_time_seconds",
                   "request_decode_time_seconds", "e2e_request_latency_seconds"):
        key = "vllm:" + metric
        count = b[key + "_count"] - a[key + "_count"]
        values[metric + "_mean_ms"] = (b[key + "_sum"] - a[key + "_sum"]) * 1000 / count if count else None
    values["preemptions"] = b.get("vllm:num_preemptions_total", 0) - a.get("vllm:num_preemptions_total", 0)
    return values


def phase_summary(run, phase):
    summary = read(run / f"{phase}.json")["summary"]
    output = {"success": summary["success"], "rtfx": summary["rtfx"],
              "req_s": summary["requests_per_s"], "p95_ms": summary["arrival_to_finish_ms"]["p95"],
              "p99_ms": summary["arrival_to_finish_ms"]["p99"], "slo_goodput": summary["slo_audio_per_s"],
              "slo_requests": summary["slo_requests"], "wer": summary["wer"]["rate"],
              "cer": summary["cer"]["rate"]}
    phases = [line.split(":", 1)[0] for line in (run / "phases.txt").read_text().splitlines()]
    previous = (["warmup"] + phases)[phases.index(phase)]
    output.update(phase_metrics(run / f"after_{previous}.prom", run / f"after_{phase}.prom"))
    # Preserve physical newline counting even for progress bars using carriage returns.
    with (run / "server.log").open(encoding="utf-8", errors="replace", newline="") as file:
        log = file.read()
    kv = re.search(r"GPU KV cache size: ([\d,]+) tokens", log)
    output["kv_tokens"] = int(kv.group(1).replace(",", "")) if kv else None
    output["torchcodec_warnings"] = log.count("torchcodec unavailable")
    if (run / "batches.csv").exists():
        with (run / "batches.csv").open() as file:
            batches = [tuple(map(int, row)) for row in csv.reader(file)]
        begin = int((run / f"{previous}.batch_count").read_text())
        end = int((run / f"{phase}.batch_count").read_text())
        counts = Counter(row[0] for row in batches[begin:end])
        output["batch_histogram"] = dict(sorted(counts.items()))
        output["encoder_calls"] = sum(counts.values())
        output["encoder_audio_items"] = sum(k * v for k, v in counts.items())
        output["batch_mean"] = output["encoder_audio_items"] / output["encoder_calls"]
        output["fraction_batches_at_most_2"] = sum(v for k, v in counts.items() if k <= 2) / output["encoder_calls"]
        with (run / f"{phase}.gauges.csv").open() as file:
            gauges = list(csv.DictReader(file))
        output["gauges_max"] = {k: max(float(row[k]) for row in gauges if row[k])
                                for k in ("vllm:num_requests_running", "vllm:num_requests_waiting",
                                          "vllm:kv_cache_usage_perc", "vllm:num_preemptions_total")}
        if (run / f"{phase}.log_count").exists():
            start = int((run / f"{previous}.log_count").read_text())
            stop = int((run / f"{phase}.log_count").read_text())
            pattern = (r"Iteration\(\d+\): (\d+) context requests, (\d+) context tokens, "
                       r"(\d+) generation requests, (\d+) generation tokens, iteration elapsed time: ([\d.]+) ms")
            matches = [tuple(map(float, m.groups())) for line in log.split("\n")[start:stop]
                       if (m := re.search(pattern, line))]
            mixed = [r for r in matches if r[0] and r[2]]
            decode = [r for r in matches if not r[0] and r[2]]
            prefill = [r for r in matches if r[0] and not r[2]]
            output["iteration_details"] = {label: {"steps": len(rows),
                                                     "mean_generation_requests": statistics.mean(r[2] for r in rows) if rows else 0,
                                                     "mean_reported_elapsed_ms": statistics.mean(r[4] for r in rows) if rows else 0,
                                                     "generation_tokens": sum(r[3] for r in rows)}
                                           for label, rows in (("mixed", mixed), ("decode_only", decode), ("prefill_only", prefill))}
            # The periodic CUDAGraph runtime table covers logging intervals, not
            # necessarily exactly this phase. Keep it as run-wide observed evidence.
            graph_counts = Counter()
            pattern = r"\|\s*\d+\s*\|\s*\d+\s*\|\s*\d+\s*\|\s*(FULL|NONE|PIECEWISE)\s*\|\s*(\d+)\s*\|"
            for match in re.finditer(pattern, log):
                graph_counts[match.group(1)] += int(match.group(2))
            output["run_logged_graph_runtime_counts"] = dict(graph_counts)
    return output


def paired(root, run_filter=None):
    groups = {}
    for run in sorted(root.glob("*_native")):
        name = run.name.removesuffix("_native")
        if run_filter and not re.search(run_filter, name):
            continue
        triton = root / f"{name}_triton"
        if not triton.exists():
            continue
        prefix, _, pair = name.rpartition("_pair")
        if not pair.isdigit():
            prefix, pair = name, 1
        phases = [line.split(":", 1)[0] for line in (run / "phases.txt").read_text().splitlines()]
        for phase in phases:
            if not all((candidate / f"{phase}.json").exists() and
                       (candidate / f"after_{phase}.prom").exists() for candidate in (run, triton)):
                continue
            a = read(run / f"{phase}.json")
            b = read(triton / f"{phase}.json")
            assert [(x["id"], x["scheduled_s"]) for x in a["requests"]] == [(x["id"], x["scheduled_s"]) for x in b["requests"]]
            row = {"pair": int(pair), "native": phase_summary(run, phase),
                   "triton": phase_summary(triton, phase),
                   "same_text": sum(x["text"] == y["text"] for x, y in zip(a["requests"], b["requests"]))}
            groups.setdefault(prefix, {}).setdefault(phase, []).append(row)
    summary = {}
    for config, phases in groups.items():
        summary[config] = {}
        for phase, rows in phases.items():
            rows.sort(key=lambda r: r["pair"])
            medians = {mode: {k: statistics.median(r[mode][k] for r in rows)
                              for k in rows[0][mode] if isinstance(rows[0][mode][k], (int, float))}
                       for mode in ("native", "triton")}
            a, b = medians["native"], medians["triton"]
            changes = {k: (b[k] / a[k] - 1) * 100 for k in ("rtfx", "req_s", "p95_ms", "p99_ms", "slo_goodput") if a[k]}
            summary[config][phase] = {"pairs": rows, "medians": medians, "changes_percent": changes}
    return summary


def continuous(root):
    rows = read(root / "continuous.json")
    mode_results = {mode: [r for r in rows if r["mode"] == mode] for mode in ("native", "triton", "bucket", "padded")}
    offline = {mode: {"rtfx": statistics.median(r["rtfx"] for r in data),
                      "times": [r["seconds"] for r in data], "rtfx_pairs": [r["rtfx"] for r in data],
                      "match_first_native": [r["first_native_match"] for r in data]}
               for mode, data in mode_results.items()}
    fixed = read(root / "fixed.json")
    batches = read(root / "continuous_batches.json")
    encoder = read(root / "real_encoder.json")
    real = {}
    for size in (1, 2, 16):
        group = [r for r in encoder if r["batch"] == size]
        real[size] = {mode: {"median_ms": statistics.median(statistics.median(v["stream_ms"] for v in r["modes"][mode]) for r in group),
                             "max_temp_bytes": max(r["memory"][mode] for r in group),
                             "exact_batches": sum(r[mode + "_exact"] for r in group)} for mode in mode_results}
    return {"continuous": offline, "fixed": {mode: {k: row[k] for k in ("summary", "match", "rtfx", "seconds")} for mode, row in fixed.items()},
            "continuous_batch_histograms": {mode: dict(Counter(row["batch"] for row in batch)) for mode, batch in batches.items()},
            "real_encoder": real}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kind", choices=("paired", "continuous"), default="paired")
    parser.add_argument("--run-filter", help="Optional regex for a run name")
    args = parser.parse_args()
    result = continuous(args.root) if args.kind == "continuous" else paired(args.root, args.run_filter)
    args.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
