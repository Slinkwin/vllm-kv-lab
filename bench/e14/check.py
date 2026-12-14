"""Replay exact E07 inputs and verify completion IDs under batch invariance."""
import json
from pathlib import Path
import sys
import time
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scheduler_correctness_probe as probe
from prefix_eviction_probe import make_workload, validate_workload
from e09_analyze import read_metrics, delta


def main():
    url, out = sys.argv[1], Path(sys.argv[2])
    probe.URL = url + "/v1/completions"
    prompts = make_workload(42)
    validate_workload(prompts)
    (out / "inputs.json").write_text(json.dumps(prompts))
    before = read_metrics(out / "data.before.txt")
    cases, stats = {}, {}
    for key, tokens in prompts.items():
        result, _ = probe.complete(tokens, 16)
        cases[key] = result
        for _ in range(40):
            path = out / (key + ".prom")
            path.write_bytes(urlopen(url + "/metrics", timeout=5).read())
            after = read_metrics(path)
            if delta(before, after, "vllm:request_success_total") == 1:
                break
            time.sleep(.1)
        else:
            raise RuntimeError("attribution failed")
        hits, compute, pre = [delta(before, after, "vllm:" + name) for name in
                              ("prefix_cache_hits_total", "request_prefill_kv_computed_tokens_sum",
                               "num_preemptions_total")]
        if hits + compute != len(tokens) or pre:
            raise ValueError("bad prefill or preemption")
        stats[key] = [hits, compute]
        before = after
        print(key, hits, compute, flush=True)
    (out / "cases.json").write_text(json.dumps(cases, indent=2))
    (out / "counts.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
