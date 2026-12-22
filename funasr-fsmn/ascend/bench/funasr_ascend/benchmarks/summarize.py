"""Summarize paired HTTP or continuous offline benchmark directories (Ascend/CUDA)."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
import statistics


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def metrics(path: Path) -> dict[str, float]:
    data: dict[str, float] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("vllm:"):
            key, value = line.rsplit(maxsplit=1)
            data[key.split("{", 1)[0]] = float(value)
    return data


def phase_metrics(before: Path, after: Path) -> dict[str, float | None]:
    a, b = metrics(before), metrics(after)
    values: dict[str, float | None] = {}
    for metric in (
        "request_queue_time_seconds",
        "request_prefill_time_seconds",
        "request_decode_time_seconds",
        "e2e_request_latency_seconds",
    ):
        key = "vllm:" + metric
        if key + "_count" in a and key + "_count" in b:
            count = b[key + "_count"] - a[key + "_count"]
            values[metric + "_mean_ms"] = (b[key + "_sum"] - a[key + "_sum"]) * 1000 / count if count else None
        else:
            values[metric + "_mean_ms"] = None
    values["preemptions"] = b.get("vllm:num_preemptions_total", 0.0) - a.get("vllm:num_preemptions_total", 0.0)
    return values


def phase_summary(run: Path, phase: str) -> dict:
    summary = read(run / f"{phase}.json")["summary"]
    output = {
        "success": summary["success"],
        "rtfx": summary["rtfx"],
        "req_s": summary["requests_per_s"],
        "p95_ms": summary["arrival_to_finish_ms"]["p95"],
        "p99_ms": summary["arrival_to_finish_ms"]["p99"],
        "slo_goodput": summary.get("slo_audio_per_s"),
        "slo_requests": summary.get("slo_requests"),
        "wer": summary["wer"]["rate"],
        "cer": summary["cer"]["rate"],
    }
    phases = [line.split(":", 1)[0] for line in (run / "phases.txt").read_text(encoding="utf-8").splitlines()]
    previous = (["warmup"] + phases)[phases.index(phase)]
    output.update(phase_metrics(run / f"after_{previous}.prom", run / f"after_{phase}.prom"))
    with (run / "server.log").open(encoding="utf-8", errors="replace", newline="") as file:
        log = file.read()
    kv = re.search(r"(?:GPU|NPU) KV cache size: ([\d,]+) tokens", log)
    output["kv_tokens"] = int(kv.group(1).replace(",", "")) if kv else None
    output["torchcodec_warnings"] = log.count("torchcodec unavailable")
    if (run / "batches.csv").exists():
        with (run / "batches.csv").open(encoding="utf-8") as file:
            batches = [tuple(map(int, row)) for row in csv.reader(file)]
        begin = int((run / f"{previous}.batch_count").read_text(encoding="utf-8"))
        end = int((run / f"{phase}.batch_count").read_text(encoding="utf-8"))
        counts = Counter(row[0] for row in batches[begin:end])
        output["batch_histogram"] = dict(sorted(counts.items()))
        output["encoder_calls"] = sum(counts.values())
        output["encoder_audio_items"] = sum(k * v for k, v in counts.items())
        output["batch_mean"] = (
            output["encoder_audio_items"] / output["encoder_calls"] if output["encoder_calls"] else 0.0
        )
        output["fraction_batches_at_most_2"] = (
            sum(v for k, v in counts.items() if k <= 2) / output["encoder_calls"]
            if output["encoder_calls"] else 0.0
        )
    return output


def paired(root: Path, run_filter: str | None = None, candidate_mode: str = "triton") -> dict:
    groups: dict = {}
    for run in sorted(root.glob("*_native")):
        name = run.name.removesuffix("_native")
        if run_filter and not re.search(run_filter, name):
            continue
        other = root / f"{name}_{candidate_mode}"
        if not other.exists():
            continue
        prefix, _, pair = name.rpartition("_pair")
        if not pair.isdigit():
            prefix, pair = name, "1"
        phases = [line.split(":", 1)[0] for line in (run / "phases.txt").read_text(encoding="utf-8").splitlines()]
        for phase in phases:
            if not all(
                (cand / f"{phase}.json").exists() and (cand / f"after_{phase}.prom").exists()
                for cand in (run, other)
            ):
                continue
            a = read(run / f"{phase}.json")
            b = read(other / f"{phase}.json")
            assert [(x["id"], x["scheduled_s"]) for x in a["requests"]] == [
                (x["id"], x["scheduled_s"]) for x in b["requests"]
            ], "Paired runs used mismatched arrival trajectories"
            for key in ("requests", "concurrency", "request_rate", "arrival_process", "arrival_seed", "slo_ms"):
                if a["summary"].get(key) != b["summary"].get(key):
                    raise ValueError(f"{name}/{phase}: mismatched {key}")
            if any(x["summary"]["success"] != x["summary"]["requests"] for x in (a, b)):
                raise ValueError(f"{name}/{phase}: incomplete requests")
            row = {
                "pair": int(pair),
                "native": phase_summary(run, phase),
                candidate_mode: phase_summary(other, phase),
                "same_text": sum(x["text"] == y["text"] for x, y in zip(a["requests"], b["requests"])),
            }
            ka, kb = row["native"]["kv_tokens"], row[candidate_mode]["kv_tokens"]
            if ka is None or kb is None or ka != kb:
                raise ValueError(f"{name}/{phase}: actual KV capacity not verified or differs ({ka}, {kb})")
            for candidate in (run, other):
                log = (candidate / "server.log").read_text(encoding="utf-8", errors="replace")
                if "FunASR FSMN unsupported layer/layout" in log:
                    raise ValueError(f"{candidate}: unexpected FSMN fallback")
            groups.setdefault(prefix, {}).setdefault(phase, []).append(row)

    summary: dict = {}
    for config, phases in groups.items():
        summary[config] = {}
        for phase, rows in phases.items():
            rows.sort(key=lambda r: r["pair"])
            medians = {
                mode: {
                    k: statistics.median(r[mode][k] for r in rows)
                    for k in rows[0][mode]
                    if isinstance(rows[0][mode][k], (int, float))
                }
                for mode in ("native", candidate_mode)
            }
            a, b = medians["native"], medians[candidate_mode]
            changes = {
                k: (b[k] / a[k] - 1.0) * 100.0
                for k in ("rtfx", "req_s", "p95_ms", "p99_ms", "slo_goodput")
                if a.get(k)
            }
            summary[config][phase] = {"pairs": rows, "medians": medians, "changes_percent": changes}
    return summary


def continuous(root: Path) -> dict:
    rows = read(root / "continuous.json")
    modes = list(dict.fromkeys(r["mode"] for r in rows))
    mode_results = {mode: [r for r in rows if r["mode"] == mode] for mode in modes}
    offline = {
        mode: {
            "rtfx": statistics.median(r["rtfx"] for r in data),
            "times": [r["seconds"] for r in data],
            "rtfx_pairs": [r["rtfx"] for r in data],
            "match_first_native": [r["first_native_match"] for r in data],
        }
        for mode, data in mode_results.items()
    }
    fixed = read(root / "fixed.json")
    out: dict = {
        "continuous": offline,
        "fixed": {
            mode: {k: row[k] for k in ("summary", "match", "rtfx", "seconds", "fsmn_exec_counts") if k in row}
            for mode, row in fixed.items()
        },
    }
    complete_pairs = []
    for pair in sorted({row["pair"] for row in rows}):
        members = {row["mode"]: row for row in rows if row["pair"] == pair}
        if set(members) == set(modes) and len(modes) > 1 and "native" in members:
            complete_pairs.append({
                "pair": pair,
                "rtfx": {mode: row["rtfx"] for mode, row in members.items()},
                "relative_rtfx_percent": {
                    mode: (row["rtfx"] / members["native"]["rtfx"] - 1) * 100
                    for mode, row in members.items() if mode != "native"
                },
            })
    out["complete_pairs"] = complete_pairs
    if (root / "real_encoder.json").exists():
        encoder = read(root / "real_encoder.json")
        real = {}
        for size in (1, 2, 16):
            group = [r for r in encoder if r["batch"] == size]
            if not group:
                continue
            real[size] = {
                mode: {
                    "median_ms": statistics.median(
                        statistics.median(v["stream_ms"] for v in r["modes"][mode]) for r in group
                    ),
                    "median_wall_ms": statistics.median(
                        statistics.median(v["wall_ms"] for v in r["modes"][mode]) for r in group
                    ),
                    "max_temp_bytes": max(r["memory"][mode] for r in group),
                    "exact_batches": sum(r.get(mode + "_exact", False) for r in group),
                    "batches": len(group),
                }
                for mode in group[0]["modes"]
                if mode in group[0]["modes"]
            }
        out["real_encoder"] = real
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kind", choices=("paired", "continuous"), default="paired")
    parser.add_argument("--candidate-mode", default="triton")
    parser.add_argument("--run-filter", help="Optional regex for a run name")
    args = parser.parse_args()
    result = (
        continuous(args.root)
        if args.kind == "continuous"
        else paired(args.root, args.run_filter, args.candidate_mode)
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
