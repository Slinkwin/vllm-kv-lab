"""Offline audit for the E14 frozen pair series. Does not require vLLM or CUDA."""
import argparse
import ast
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e09_analyze import report
from e12.audit import p95, arg, require

ROOT = Path("results/e14")
PLAN = json.loads((HERE / "freeze.json").read_bytes())
SLOW = json.loads((HERE / "slow_plan.json").read_bytes())
PLAN["slow"] = dict(PLAN["mixed"], scale=SLOW["scale"])


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def audit(tag):
    folder = ROOT / tag
    cfg = json.loads((folder / "config.json").read_bytes())
    args, cli, serve = cfg["args"], cfg["bench"], cfg["serve"]
    case, arm = args["case"], args["arm"]
    spec = PLAN[case]
    hot = arm == "hot"
    require(args["tag"] == tag and arm in ("lru", "hot"), "invalid tag")
    require(cfg["files"]["hot_cache.py"] == PLAN["scheduler_sha256"] == digest(HERE / "hot_cache.py")
            and cfg["files"]["freeze.json"] == digest(HERE / "freeze.json"), "strategy drift")
    require(cfg["files"]["series.py"] == digest(HERE / "series.py"), "runner drift")
    trace = Path(arg(cli, "--dataset-path"))
    if not trace.is_file():
        trace = ROOT / "input" / trace.name
    require(digest(trace) == spec["sha256"] == cfg["trace_sha"], "trace mismatch")
    n = spec["n"]
    rows = [json.loads(l) for l in trace.read_bytes().splitlines()][:n]
    for param, val in (("--seed", "42"), ("--num-warmups", "0"), ("--ready-check-timeout-sec", "0"),
                       ("--temperature", "0"), ("--num-prompts", str(n)),
                       ("--timed-trace-chunk-hash-size", str(spec["chunk"]))):
        require(arg(cli, param) == val, param)
    require(float(arg(cli, "--timed-trace-sec-multiplier")) == spec["scale"], "rate")
    require(all(k in cli for k in ("--disable-shuffle", "--self-timed", "--ignore-eos")), "load")
    for k, v in {"--max-model-len": "8192", "--max-num-batched-tokens": "4096",
                 "--max-num-seqs": "16", "--tensor-parallel-size": "1", "--block-size": "16",
                 "--cache-aware-admission-window": "0", "--dtype": "bfloat16",
                 "--kv-cache-memory-bytes": "3221225472", "--scheduling-policy": "fcfs"}.items():
        require(arg(serve, k) == v, k)
    require("--enable-prefix-caching" in serve and "--enable-chunked-prefill" in serve, "APC")
    require(serve[2] == arg(cli, "--tokenizer") and
            arg(cli, "--model") == arg(serve, "--served-model-name") == "Qwen/Qwen3-8B", "model")
    require(("--scheduler-cls" in serve) == hot, "wrong arm")
    require(not hot or arg(serve, "--scheduler-cls") == "hot_cache.HotCacheScheduler", "scheduler")
    for k, v in {"VLLM_BATCH_INVARIANT": "0", "PYTHONHASHSEED": "42",
                 "VLLM_USE_FLASHINFER_SAMPLER": "0", "E14_PROTECTED_PCT": str(PLAN["pct"] if hot else 0)}.items():
        require(cfg["env"][k] == v, k)
    log = (folder / "startup.log").read_text(encoding="utf-8")
    for marker in ("21,840 tokens", "Using FlashAttention version 2", "Using LBNHC",
                   "VLLM_USE_FLASHINFER_SAMPLER=0", "Application shutdown complete"):
        require(marker in log, marker)
    stats = {}
    if hot:
        require("E14 active_pct=50 free=1364 budget=4096" in log, "wrong capacity")
        idle = re.findall(r"E14 idle step=(\d+) total=(\d+) protected=(\d+) stats=({.*?})", log)
        require(idle, "missing final stats")
        step, total, protected, counters = idle[-1]
        stats = ast.literal_eval(counters)
        require(int(total) == 1364 and int(protected) <= stats.get("peak", 0) <= 682, "free queue")
        stats["end_protected"] = int(protected)
    j = json.loads((folder / "data.json").read_bytes())
    m = report(folder / "data")
    require(n == j["completed"] == m["success"] and j["failed"] == 0 and not any(j["errors"]),
            "response count")
    require(m["process_start_time"][0] and m["queue"]["count"] == m["server_ttft"]["count"] == n,
            "restarts/metrics")
    for key in ("num_requests_waiting_before_after", "num_requests_running_before_after"):
        require(m[key] == [0, 0], "drain")
    require(m["preemptions"] is not None and m["local_compute"] is not None and m["hits"] is not None,
            "counter reset")
    for key, col in (("input_lens", "input_length"), ("output_lens", "output_length")):
        require(j[key] == [r[col] for r in rows], key)
    require(sum(j["input_lens"]) == m["prompt"] and sum(j["output_lens"]) == m["output"], "tokens")
    if not m["preemptions"]:
        require(m["prompt"] == m["local_cache_hit"] + m["local_compute"], "APC accounting")
    reqs = []
    for i, (row, t, lat, ts, gaps) in enumerate(zip(rows, j["ttfts"], j["latencies"],
                                                    j["start_times"], j["itls"], strict=True)):
        tokens = row["output_length"]
        require(0 < t <= lat and abs(lat - t - sum(gaps)) < 1e-6, "client timeline")
        tp = (lat - t) / (tokens - 1) if tokens > 1 else None
        group = "agent" if case == "agent" else ("prime" if row["phase"] == "prime" else row["cohort"])
        reqs.append(dict(tag=tag, row=i + 1, group=group, input=row["input_length"], output=tokens,
                         ttft_ms=1000*t, tpot_ms=None if tp is None else 1000*tp,
                         passed=t <= PLAN["ttft_s"] and (tp is None or tp <= PLAN["tpot_s"]),
                         arrival_error_ms=1000*(ts-j["start_times"][0]-row["timestamp"]*spec["scale"]),
                         observed_gaps=len(gaps), stall=any(g > .3 for g in gaps)))
    error = max(abs(r["arrival_error_ms"]) for r in reqs)
    require(error < 1000, "timing drift")
    tp95 = p95([r["tpot_ms"] for r in reqs if r["tpot_ms"] is not None])
    require(abs(tp95 - j["p95_tpot_ms"]) < .01 and
            abs(p95(j["ttfts"])*1000 - j["p95_ttft_ms"]) < .01, "percentiles")
    good = sum(x["passed"] for x in reqs)
    summary = dict(tag=tag, case=case, arm=arm, n=n, process=m["process_start_time"][0],
                   input=m["prompt"], output=m["output"], hits=m["hits"], queries=m["queries"],
                   compute=m["local_compute"], hit_pct=m["hit_rate_pct"], preempt=m["preemptions"],
                   duration=j["duration"], good=good, goodput=good/j["duration"],
                   p95_ttft_ms=j["p95_ttft_ms"], p95_tpot_ms=tp95, queue_ms=m["queue"]["mean_ms"],
                   max_error_ms=error, stalls=sum(r["stall"] for r in reqs),
                   incomplete_gaps=sum(r["observed_gaps"]!=r["output"]-1 for r in reqs))
    if case in ("mixed", "slow"):
        for cohort, count in (("prime", 8), ("hot", 16), ("scan", 32)):
            group = [r["ttft_ms"] for r in reqs if r["group"] == cohort]
            require(len(group) == count, cohort)
            summary[cohort+"_ms"] = median(group)
            summary[cohort+"_p95_ms"] = p95(group)
    return summary | stats, reqs


def markdown(runs):
    yield "# E14 配对回放与指标核对"
    yield ""
    yield "原生 LRU 与热点保护组均开启 APC。每个标签链接到同一轮的启动日志。时延用毫秒，达标吞吐用请求/秒，命中与实际计算量以 token 计。"
    yield ""
    for case in ("mixed", "agent", "slow"):
        group = [r for r in runs if r["case"] == case]
        if not group:
            continue
        yield "## " + {"mixed":"扫描污染合成负载，名义 2 RPS", "agent":"Mooncake 未用窗口第 94–128 条",
                        "slow":"追加敏感性实验，名义 1 RPS，沿用合成负载"}[case]
        yield ""
        yield "| 轮次 | 热点 TTFT 中位 | 冷扫描 TTFT 中位 | 命中 | 命中率 % | 实算 | 全量 P95 TTFT | P95 TPOT | 达标数 | 达标吞吐 | 抢占 |"
        yield "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        for r in group:
            fields = [f"[{r['tag']}](../{r['tag']}/startup.log)"]
            fields += [f"{r[k]:.2f}" if k in r else "—" for k in ("hot_ms", "scan_ms")]
            fields += [str(int(r["hits"])), str(r["hit_pct"]), str(int(r["compute"])),
                       f"{r['p95_ttft_ms']:.2f}", f"{r['p95_tpot_ms']:.2f}", str(r["good"]),
                       f"{r['goodput']:.4f}", str(int(r["preempt"]))]
            yield "| " + " | ".join(fields) + " |"
        yield ""
        yield "每轮先算指标，再分别取三轮中位数。相对变化为保护组与原生组中位数之比减一。差值按同轮保护组减原生组。"
        yield ""
        yield "| 指标 | 原生 | 保护 | 相对变化 | 第 1 对差值 | 第 2 对差值 | 第 3 对差值 |"
        yield "|---|---:|---:|---:|---:|---:|---:|"
        for k in ("hot_ms", "hot_p95_ms", "scan_ms", "hits", "hit_pct", "compute", "p95_ttft_ms",
                  "p95_tpot_ms", "queue_ms", "goodput", "duration", "preempt", "stalls"):
            if k not in group[0]:
                continue
            a, b = [[r[k] for r in group if r["arm"] == arm] for arm in ("lru", "hot")]
            ma, mb = median(a), median(b)
            pct = f"{(mb / ma - 1) * 100:+.2f}%" if ma else "—"
            yield "| " + " | ".join([k, f"{ma:.4f}", f"{mb:.4f}", pct] +
                                   [f"{y-x:+.4f}" for x, y in zip(a,b,strict=True)]) + " |"
        yield ""
    yield "## 保护段计数"
    yield ""
    yield "每个服务只取最后一次 idle 的累计值。protected_hits 为触碰时从保护段取出的块次数，不等于新增的 token 命中数。"
    yield ""
    yield "| 轮次 | 峰值块 | 最终块 | 保护段触碰 | 容量降级 | 到期 | 借用 | 最大到达误差 ms |"
    yield "|---|---:|---:|---:|---:|---:|---:|---:|"
    for r in runs:
        if r["arm"] == "hot":
            yield "| " + " | ".join([r["tag"]] + [str(r.get(k, 0)) for k in
                ("peak", "end_protected", "protected_hits", "demoted", "expired", "spill")] +
                [f"{r['max_error_ms']:.2f}"]) + " |"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="*")
    ap.add_argument("--series")
    ap.add_argument("--slow", help="prefix of the additional lower-rate series")
    ap.add_argument("--save", type=Path)
    args = ap.parse_args()
    if args.series:
        args.tags = [f"{args.series}{i//4+1}_{case}_{arm}" for i, (case,arm) in enumerate(PLAN["order"])]
    order = list(PLAN["order"])
    if args.slow:
        require(args.series and SLOW["scale"] == 2 * PLAN["mixed"]["scale"], "require primary comparison")
        actual = json.loads((ROOT/(args.slow+"_plan.json")).read_bytes())
        require(actual == dict(SLOW, sha256=digest(HERE/"slow_plan.json"), source=digest(HERE/"slow.py")),
                "changed follow-up plan")
        args.tags += [f"{args.slow}{1+i//2}_slow_{arm}" for i,arm in enumerate(SLOW["order"])]
        order.extend([["slow",arm] for arm in SLOW["order"]])
    runs, reqs = [], []
    for tag in args.tags:
        r, items = audit(tag)
        runs.append(r)
        reqs.extend(items)
        print(tag, "hits", r["hits"], "compute",r["compute"], "hot_ms",r.get("hot_ms"), "scan_ms",
              r.get("scan_ms"), "goodput",round(r["goodput"],4), "preempt",r["preempt"])
    if args.series:
        require(len(runs)==len(order) and [r["process"] for r in runs]==sorted({r["process"] for r in runs}),
                "arm order")
        require([(r["case"],r["arm"]) for r in runs]==[tuple(a) for a in order], "wrong label")
    if args.save:
        require(bool(args.series), "save requires complete series")
        args.save.mkdir(exist_ok=False)
        for name, records in [("summary",runs),("requests",reqs)]:
            with (args.save / (name+".csv")).open("x", newline="", encoding="utf8") as f:
                w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in records for k in r)))
                w.writeheader()
                w.writerows(records)
        (args.save/"report.md").write_text("\n".join(markdown(runs))+"\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
