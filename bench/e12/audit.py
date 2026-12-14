"""Audit each measurement, then compare paired runs. Python 3.10+, no GPU."""
import argparse
import ast
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e09_analyze import report

ROOT = Path("results/e12")
PLAN = json.loads((HERE / "freeze.json").read_text())
ARMS = PLAN["order"][0]


def require(ok, why):
    if not ok:
        raise ValueError(why)


def p95(values):
    if not values:
        return None
    data = sorted(values)
    pos = .95 * (len(data) - 1)
    lo = int(pos)
    return data[lo] + (data[math.ceil(pos)] - data[lo]) * (pos - lo)


def arg(cmd, flag):
    return cmd[cmd.index(flag) + 1]


def passing(ttft, tpot):
    return ttft <= PLAN["ttft_s"] and (tpot is None or tpot <= PLAN["tpot_s"])


def inputs(folder, cfg):
    args, cli = cfg["args"], cfg["bench"]
    path = Path(arg(cli, "--dataset-path"))
    if not path.exists():
        path = folder.parent / "frozen" / path.name
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == cfg["trace_sha"], "changed trace")
    trace = [json.loads(x) for x in raw.splitlines()]
    n = args["n"]
    require(n == int(arg(cli, "--num-prompts")) and 0 < n <= len(trace), "bad size")
    if n < len(trace):
        require(trace[n]["timestamp"] > trace[n - 1]["timestamp"], "split burst")
    if args["case"] == "hold":
        for k in ("case", "n", "skip", "window"):
            require(args[k] == PLAN[k], f"plan drift: {k}")
        require(cfg["trace_sha"] == PLAN["sha256"], "wrong held-out trace")
        require(float(arg(cli, "--timed-trace-sec-multiplier")) == PLAN["scale"], "rate")
        for name, key in (("fit_scheduler.py", "scheduler_sha256"), ("run.py", "runner_sha256")):
            require(cfg["files"][name] == PLAN[key], "code drift: " + name)
    elif args["case"] == "e13":
        plan_file = HERE.parent / "e13" / "freeze.json"
        spec = json.loads(plan_file.read_bytes())
        require(cfg["files"]["freeze.json"] == hashlib.sha256(plan_file.read_bytes()).hexdigest(),
                "changed E13 plan")
        require(spec["sha256"] == cfg["trace_sha"] and spec["n"] == n, "wrong E13 input")
        require(spec["scale"] == float(arg(cli, "--timed-trace-sec-multiplier")), "E13 rate")
        require(spec["scheduler_sha256"] == cfg["files"]["early_decode.py"], "E13 code drift")
        require(args["window"] == spec["window"] and spec["tpot_s"] == PLAN["tpot_s"]
                and spec["ttft_s"] == PLAN["ttft_s"], "SLO or window mismatch")
        env = cfg["env"]
        require(env["PYTHONHASHSEED"] == "42" and env["VLLM_BATCH_INVARIANT"] == "0"
                and env["VLLM_USE_FLASHINFER_SAMPLER"] == "0", "E13 env")
        require(int(env["E13_STEPS"]) == (spec["steps"] if args["arm"] == "early" else 0)
                and int(env["E13_MS"]) == spec["ms"], "E13 guard drift")
    return trace[:n]


def engine(folder, cfg):
    log = (folder / "startup.log").read_text(encoding="utf-8")
    before = (folder / "data.before.txt").read_text(encoding="utf-8")
    for s in ("GPU KV cache size: 21,840 tokens", "Using FlashAttention version 2",
              "VLLM_USE_FLASHINFER_SAMPLER=0", "Using LBNHC", "Application startup complete"):
        require(s in log, "engine: " + s)
    for s in ('num_gpu_blocks="1365"', 'block_size="16"', 'enable_prefix_caching="True"'):
        require(s in before, "KV config: " + s)
    srv, cli, args = cfg["serve"], cfg["bench"], cfg["args"]
    for k, v in {"--max-num-batched-tokens": "4096", "--dtype": "bfloat16",
                 "--max-num-seqs": "16", "--kv-cache-memory-bytes": "3221225472",
                 "--tensor-parallel-size": "1", "--max-model-len": "8192",
                 "--scheduling-policy": "fcfs", "--block-size": "16",
                 "--served-model-name": "Qwen/Qwen3-8B",
                 "--cache-aware-admission-window": str(args["window"] if args["arm"] in ("cache", "early", "cadence") else 0)
                 }.items():
        require(arg(srv, k) == v, k)
    require("--enable-chunked-prefill" in srv and "--enable-prefix-caching" in srv, "APC")
    require(arg(cli, "--tokenizer") == srv[2] and arg(cli, "--model") == arg(srv, "--served-model-name"), "model")
    for k, v in {"--num-warmups": "0", "--ready-check-timeout-sec": "0",
                 "--seed": "42", "--temperature": "0", "--timed-trace-chunk-hash-size": "512"}.items():
        require(arg(cli, k) == v, k)
    require(all(k in cli for k in ("--ignore-eos", "--disable-shuffle", "--self-timed")), "load flags")
    if args["arm"] in ("native", "cache", "fit"):
        require("--max-num-scheduled-tokens" not in srv, "unexpected budget cap")
        require(("--scheduler-cls" in srv) == (args["arm"] == "fit"), "wrong scheduler")
    if args["case"] == "e13":
        require("--max-num-scheduled-tokens" not in srv, "unexpected budget cap")
        if args["arm"] == "cadence":
            require(arg(srv, "--prefill-schedule-interval") == "5"
                    and "applying prefill_schedule_interval=5" in log, "cadence disabled")
        else:
            require("--prefill-schedule-interval" not in srv, "unexpected cadence")
        if args["arm"] == "early":
            require(arg(srv, "--scheduler-cls") == "early_decode.EarlyDecodeScheduler"
                    and "E13 init steps=4 ms=100 budget=4096" in log, "E13 inactive")
            lines = re.findall(r"E13 idle step=(\d+) stats=(\{.*?\})", log)
            require(lines, "no E13 final report")
            stats = ast.literal_eval(lines[-1][1])
            require(stats.get("max_streak", 0) <= 4, "guard did not release")
            return dict(steps=int(lines[-1][0]), **stats)
        require("--scheduler-cls" not in srv, "unexpected scheduler")
    if args["arm"] != "fit":
        return {}
    require(f"E12 init window={args['window']} limit={args['skip']} shadow=False budget=4096" in log,
            "fit settings")
    lines = re.findall(r"E12 idle step=(\d+) stats=(\{.*?\})", log)
    require(lines, "missing idle counters")
    stats = ast.literal_eval(lines[-1][1])
    require(stats.get("max_passes", 0) <= args["skip"], "bypass limit violated")
    require(stats.get("opportunities", 0) == stats.get("admitted", 0) + stats.get("restored", 0),
            "unsettled candidate")
    return dict(steps=int(lines[-1][0]), **stats)


def analyze(tag, root=ROOT):
    folder = root / tag
    cfg = json.loads((folder / "config.json").read_bytes())
    require(cfg["args"]["tag"] == tag, "mislabeled directory")
    trace = inputs(folder, cfg)
    stats = engine(folder, cfg)
    m = report(folder / "data")
    j = json.loads((folder / "data.json").read_bytes())
    n = len(trace)
    require(m["process_start_time"][0] is not None and m["success"] == j["completed"] == n,
            "server/client count or process identity")
    require(j["failed"] == 0 and not any(j["errors"]), "failed responses")
    require(all(m[k]["count"] == n for k in ("queue", "server_ttft", "decode", "prefill")), "histograms")
    for key in ("num_requests_running_before_after", "num_requests_waiting_before_after"):
        require(m[key] == [0, 0], key)
    for k, field in (("input_lens", "input_length"), ("output_lens", "output_length")):
        require(j[k] == [r[field] for r in trace], "request mismatch " + k)
    require(m["prompt"] == j["total_input_tokens"] == sum(j["input_lens"]), "prompt counter")
    require(m["output"] == j["total_output_tokens"] == sum(j["output_lens"]), "output counter")
    require(m["preemptions"] is not None and m["hit_rate_pct"] is not None, "counter reset")
    scale = float(arg(cfg["bench"], "--timed-trace-sec-multiplier"))
    starts = j["start_times"]
    start = min(starts)
    per_request = []
    for i, (row, ts, t, lat, gaps) in enumerate(zip(trace, starts, j["ttfts"], j["latencies"],
                                                  j["itls"], strict=True)):
        length = row["output_length"]
        # The client records one gap per streamed choice, not necessarily per
        # generated token. Check the entire duration and expose any mismatch.
        require(0 < t <= lat and math.isclose(sum(gaps), lat - t, abs_tol=1e-6)
                and all(math.isfinite(x) and x >= 0 for x in gaps),
                f"invalid token timeline {i}")
        tp = (lat - t) / (length - 1) if length > 1 else None
        per_request.append(dict(i=i, timestamp=row["timestamp"], input=row["input_length"],
                                output=length, offset_s=ts - start, ttft_s=t, latency_s=lat,
                                tpot_ms=tp * 1000 if tp is not None else None,
                                passed=passing(t, tp), gap_count=len(gaps),
                                max_itl_ms=1000 * max(gaps, default=0)))
    duration = j["duration"]
    max_error = max(abs(r["offset_s"] - r["timestamp"] * scale) for r in per_request)
    require(max_error < 1 and duration > max(starts) - start, "unexpected arrival schedule")
    good = sum(r["passed"] for r in per_request)
    tpots = [r["tpot_ms"] for r in per_request if r["output"] > 1]
    short = [r["tpot_ms"] for r in per_request if 2 <= r["output"] <= 32]
    require(math.isclose(p95(j["ttfts"]) * 1000, j["p95_ttft_ms"], abs_tol=.01), "TTFT p95")
    require(math.isclose(p95(tpots), j["p95_tpot_ms"], abs_tol=.01), "TPOT p95")
    summary = dict(tag=tag, arm=cfg["args"]["arm"], n=n, good=good, goodput=good / duration,
                   duration_s=duration, span_s=max(starts) - start,
                   max_arrival_error_ms=max_error * 1000, success=m["success"],
                   queue_s=m["queue"]["mean_ms"] / 1000,
                   p95_ttft_s=p95(j["ttfts"]), max_ttft_s=max(j["ttfts"]),
                   p95_tpot_ms=p95(tpots), short_n=len(short), p95_tpot_short_ms=p95(short),
                   gap_count_mismatches=sum(r["gap_count"] != r["output"] - 1 for r in per_request),
                   stall_gt_300ms=sum(r["max_itl_ms"] > 300 for r in per_request),
                   preemptions=m["preemptions"], hit_pct=m["hit_rate_pct"],
                   compute=m["local_compute"], input=m["prompt"], output=m["output"],
                   process=m["process_start_time"][0], **stats)
    return summary, per_request


def series(prefix, root=ROOT, plan=PLAN):
    runs = []
    for i, arms in enumerate(plan["order"], 1):
        group = [analyze(f"{prefix}{i}_{arm}", root)[0] for arm in arms]
        require([r["arm"] for r in group] == arms, "arm mismatch")
        runs.extend(group)
    require(len({r["process"] for r in runs}) == len(runs), "reused server")
    require([r["process"] for r in runs] == sorted(r["process"] for r in runs), "run order")
    return runs


def compare(runs, arms=ARMS):
    by_arm = {a: [r for r in runs if r["arm"] == a] for a in arms}
    treatment = arms[-1]
    metrics = ["goodput", "good", "duration_s", "queue_s", "p95_ttft_s", "max_ttft_s",
               "p95_tpot_ms", "p95_tpot_short_ms", "stall_gt_300ms", "preemptions", "hit_pct", "compute"]
    paired = {}
    for m in metrics:
        med = {a: statistics.median(r[m] for r in by_arm[a]) for a in arms}
        paired[m] = {"medians": med}
        for a in arms[:-1]:
            diffs = [f[m] - b[m] for f, b in zip(by_arm[treatment], by_arm[a], strict=True)]
            paired[m][a] = dict(diffs=diffs, median_diff=statistics.median(diffs),
                                median_change_pct=(100 * (med[treatment] / med[a] - 1) if med[a] else None))
    return paired


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tags", nargs="*")
    p.add_argument("--e13", action="store_true")
    p.add_argument("--series", help="check all nine held-out runs with this prefix")
    p.add_argument("--save", type=Path, help="new output folder")
    args = p.parse_args()
    root = Path("results/e13") if args.e13 else ROOT
    plan = json.loads((HERE.parent / "e13" / "freeze.json").read_bytes()) if args.e13 else PLAN
    runs = series(args.series, root, plan) if args.series else []
    comparison = compare(runs, plan["order"][0]) if runs else None
    runs += [analyze(tag, root)[0] for tag in args.tags]
    if not runs:
        p.error("pass tags or --series")
    for r in runs:
        print(r["tag"], r["good"], f'goodput={r["goodput"]:.4f} queue={r["queue_s"]:.3f}s '
              f'P95 TTFT={r["p95_ttft_s"]:.3f}s TPOT={r["p95_tpot_ms"]:.2f}ms '
              f'preemptions={r["preemptions"]:.0f} admitted={r.get("admitted", 0)} held={r.get("held", 0)}')
    if comparison:
        print(json.dumps(comparison, indent=2))
    if args.save:
        args.save.mkdir(parents=True, exist_ok=False)
        with (args.save / "summary.csv").open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in runs for k in r)))
            writer.writeheader()
            writer.writerows(runs)
        (args.save / "paired.json").write_text(json.dumps(comparison, indent=2))
        with (args.save / "requests.json").open("x") as f:
            json.dump({r["tag"]: analyze(r["tag"], root)[1] for r in runs}, f, indent=2)


if __name__ == "__main__":
    main()
