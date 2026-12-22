"""Aggregate Ascend profiling CSVs per captured Encoder iteration."""
from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path
import statistics


def summarize(root: Path) -> dict:
    summaries = {}
    for path in sorted(root.rglob("kernel_details.csv")):
        key = str(path.parent.parent.relative_to(root))
        by_step = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0.0]))
        by_name = collections.defaultdict(lambda: [0, 0.0])
        with path.open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                step = row["Step Id"]
                duration = float(row["Duration(us)"])
                target = by_step[step][row["Type"]]
                target[0] += 1
                target[1] += duration
                target = by_name[row["Name"]]
                target[0] += 1
                target[1] += duration
        steps = sorted(by_step)
        types = sorted({name for data in by_step.values() for name in data})
        summary = {
            "source": str(path.relative_to(root)),
            "steps": steps,
            "tasks_per_step": {step: sum(x[0] for x in by_step[step].values()) for step in steps},
            "device_task_sum_ms_per_step": {
                step: sum(x[1] for x in by_step[step].values()) / 1000 for step in steps
            },
            "types": {
                name: {
                    "median_count": statistics.median(by_step[step].get(name, [0, 0])[0] for step in steps),
                    "median_device_ms": statistics.median(by_step[step].get(name, [0, 0])[1] for step in steps) / 1000,
                }
                for name in types
            },
            "top_names": [
                {"name": name, "total_count": data[0], "total_us": data[1]}
                for name, data in sorted(by_name.items(), key=lambda x: x[1][1], reverse=True)[:40]
            ],
        }
        step_file = path.with_name("step_trace_time.csv")
        if step_file.is_file():
            with step_file.open(encoding="utf-8-sig", newline="") as file:
                summary["profiler_step_trace_us"] = list(csv.DictReader(file))
        summaries[key] = summary
    if not summaries:
        raise ValueError(f"No kernel_details.csv in {root}")
    return summaries


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--root", type=Path, required=True)
    args.add_argument("--out", type=Path, required=True)
    opt = args.parse_args()
    result = summarize(opt.root)
    opt.out.parent.mkdir(parents=True, exist_ok=True)
    opt.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, row in result.items():
        print(name, row["tasks_per_step"], row["device_task_sum_ms_per_step"])
        for op, stat in sorted(row["types"].items(), key=lambda x: x[1]["median_device_ms"], reverse=True)[:12]:
            print("  ", op, stat)


if __name__ == "__main__":
    main()
