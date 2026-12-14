"""Use two live decodes as KV holders. Only call the lab runner's private API."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import sys
from threading import Event
import time
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scheduler_correctness_probe as probe


def stream(prompt, length, ready):
    ids, reason, usage = [], None, None
    with urlopen(probe.completion_request(prompt, length, stream=True), timeout=120) as resp:
        for line in resp:
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                break
            obj = json.loads(raw)
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("choices"):
                choice = obj["choices"][0]
                ids.extend(choice.get("token_ids") or [])
                reason = choice.get("finish_reason") or reason
                if ids:
                    ready.set()
        else:
            raise ValueError("Missing DONE")
    return probe.check_result(prompt, length, ids, reason, usage)


def main():
    probe.URL = sys.argv[1] + "/v1/completions"
    out = Path(sys.argv[2])
    rng = random.Random(123)
    prompts = [[rng.randrange(1024, 8192) for _ in range(n)]
               for n in (7552, 7552, 7808, 1024)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        holders = []
        for i in (0, 1):
            ready = Event()
            holders.append(pool.submit(stream, prompts[i], 160, ready))
            if not ready.wait(45):
                raise RuntimeError("Did not observe holder's first token")
        head = pool.submit(probe.complete, prompts[2], 24)
        time.sleep(.2)
        if head.done() or any(h.done() for h in holders):
            raise RuntimeError("Overlap failed")
        tail = pool.submit(probe.complete, prompts[3], 24)
        results = {"holder0": holders[0].result(), "holder1": holders[1].result(),
                   "head": head.result()[0], "tail": tail.result()[0]}
    with (out / "cases.json").open("x") as f:
        json.dump(results, f, indent=2)
    print("4 cases, 368 tokens. Verify scheduler counters in startup.log.")


if __name__ == "__main__":
    main()
