"""Recompute summaries from published numeric runs. No vLLM, network or GPU."""
import hashlib
import json
from pathlib import Path
from statistics import median
from prepare_traces import EXPECTED, encode, synthetic

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_bytes())


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def verify_inputs():
    a, b, c = [read("bench/" + name) for name in
               ("e12/freeze.json", "e14/freeze.json", "e14/slow_plan.json")]
    for name, expected in [
            ("e12/fit_scheduler.py", a["scheduler_sha256"]), ("e12/run.py", a["runner_sha256"]),
            ("e14/hot_cache.py", b["scheduler_sha256"]), ("e14/series.py", c["runner_sha256"]),
            ("e14/freeze.json", c["original_plan"])]:
        digest = hashlib.sha256((ROOT / "bench" / name).read_bytes()).hexdigest()
        require(digest == expected, "Source drift: " + name)
    for shared, name in [(True, "mixed.jsonl"), (False, "unique.jsonl")]:
        require(hashlib.sha256(encode(synthetic(shared))).hexdigest() == EXPECTED[name], name)
    require(a["sha256"] == b["source_sha256"] == EXPECTED["holdout_3000_3120s.jsonl"], "trace")
    require(c["scale"] == b["mixed"]["scale"] * 2, "load scale")


def verify_regressions():
    ev = {e["case"]: e for e in read("data/eviction.json")}
    removed = [ev[f"high_cold_{i:02d}"]["hot_removed_distinct"] for i in range(1, 7)]
    require(removed == [0, 0, 0, 0, 45, 83], "eviction event counts")
    require(ev["hot_after_low"]["prefix_hits"] == 2048 and
            ev["hot_after_high"]["prefix_hits"] == 0 and
            not any(e["preemptions"] for e in ev.values()), "eviction attribution")
    checks = read("data/regression.json")
    for key, n, count in [("e12", 4, 368), ("e14", 14, 224)]:
        c = checks[key]
        digests = c["case_file_sha256"]
        require((c["requests"], c["output_tokens"]) == (n, count)
                and len(digests) == 2 and digests[0] == digests[1], key + " consistency")
    configs = checks["allocator"]
    require(len(configs) == 12 and all(r["allowed"] + r["denied"] == 300 for r in configs),
            "allocator counts")
    print("Eviction, paired output digests and 3600 allocation checks verified.")


def report():
    runs = read("data/admission.json")
    require(len(runs) == len({r["run"] for r in runs}) == 9, "admission series")
    print("Admission: P95 TTFT (s), P95 ITL/TPOT (ms), total token/s, SLO req/s")
    for arm in ("native", "cache", "fit"):
        batch = [r for r in runs if r["arm"] == arm]
        require(len(batch) == 3 and all(r["n"] == 55 and r["input_tokens"] == 268076
                and r["output_tokens"] == 6104 for r in batch), arm)
        vals = [median(r[k] for r in batch) for k in ("p95_ttft_s", "p95_itl_ms", "p95_tpot_ms")]
        vals += [median((r["input_tokens"] + r["output_tokens"]) / r["duration_s"] for r in batch),
                 median(r["passed"] / r["duration_s"] for r in batch)]
        print(arm, *(f"{v:.4f}" for v in vals))
    runs = read("data/cache.json")
    require(len(runs) == len({r["run"] for r in runs}) == 18, "cache series")
    print("Cache: hot TTFT (ms), computed prompt tokens, spill count, SLO req/s")
    for case in ("slow", "mixed", "agent"):
        for arm in ("lru", "hot"):
            batch = [r for r in runs if (r["case"], r["arm"]) == (case, arm)]
            require(len(batch) == 3 and all(r["compute"] + r["hits"] == r["input_tokens"]
                    and r["n"] == (35 if case == "agent" else 56) for r in batch), case)
            hot = "-" if case == "agent" else round(median(r["hot_ttft_ms"] for r in batch), 3)
            spill = "-" if arm == "lru" else median(r["borrowed"] or 0 for r in batch)
            print(case, arm, hot, median(r["compute"] for r in batch), spill,
                  round(median(r["passed"] / r["duration_s"] for r in batch), 4))


if __name__ == "__main__":
    verify_inputs()
    verify_regressions()
    report()
