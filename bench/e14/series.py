"""E14. Preserve E12/E13 ownership checks, record each isolated arm."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess as sp
import sys
import time

HERE = Path(__file__).resolve().parent
E12 = HERE.parent / "e12"
sys.path.insert(0, str(E12))
from run import BASE, MODEL, NAME, TRACE, fetch, gpu, stop

PLAN = json.loads((HERE / "freeze.json").read_bytes())
ROOT = Path("results/e14")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_trace(case):
    path = Path("traces/mixed.jsonl")
    if case == "agent":
        source = TRACE / "holdout_3000_3120s.jsonl"
        require(sha(source) == PLAN["source_sha256"], "source trace changed")
        rows = [json.loads(line) for line in source.read_bytes().splitlines()][93:128]
        start = rows[0]["timestamp"]
        path = ROOT / "agent.jsonl"
        if not path.exists():
            with path.open("x", encoding="utf8", newline="\n") as f:
                for row in rows:
                    row["timestamp"] -= start
                    print(json.dumps(row, separators=(",", ":")), file=f)
    require(sha(path) == PLAN[case]["sha256"], "input changed")
    return path


def require(value, msg):
    if not value:
        raise ValueError(msg)


def commands(out, arm, port, trace, spec):
    url = "http://127.0.0.1:" + port
    serve = ["vllm", "serve", MODEL, "--served-model-name", NAME, "--host", "127.0.0.1",
             "--port", port, "--dtype", "bfloat16", "--tensor-parallel-size", "1",
             "--max-model-len", "8192", "--max-num-batched-tokens", "4096",
             "--max-num-seqs", "16", "--enable-chunked-prefill", "--block-size", "16",
             "--kv-cache-memory-bytes", "3221225472", "--scheduling-policy", "fcfs",
             "--enable-prefix-caching", "--cache-aware-admission-window", "0",
             "--generation-config", "vllm"]
    if arm == "hot":
        serve += ["--scheduler-cls", "hot_cache.HotCacheScheduler"]
    if trace is None:
        return url, serve, [sys.executable, str(HERE / "check.py"), url, str(out)]
    return url, serve, [
        "vllm", "bench", "serve", "--backend", "openai", "--base-url", url,
        "--endpoint", "/v1/completions", "--model", NAME, "--tokenizer", MODEL,
        "--dataset-name", "timed_trace", "--dataset-path", str(trace), "--self-timed",
        "--timed-trace-chunk-hash-size", str(spec["chunk"]), "--timed-trace-sec-multiplier", str(spec["scale"]),
        "--num-prompts", str(spec["n"]), "--disable-shuffle", "--seed", "42",
        "--ready-check-timeout-sec", "0", "--num-warmups", "0", "--temperature", "0",
        "--ignore-eos", "--percentile-metrics", "ttft,tpot,itl,e2el",
        "--metric-percentiles", "50,95,99", "--save-result", "--save-detailed",
        "--result-dir", str(out), "--result-filename", "data.json"]


def measure(tag, arm, case):
    trace = None if case == "check" else load_trace(case)
    spec = PLAN.get(case, {})
    require(sha(HERE / "hot_cache.py") == PLAN["scheduler_sha256"], "scheduler changed")
    out = ROOT / tag
    out.mkdir()
    print("RUN", tag, arm, time.strftime("%FT%T"), flush=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
    url, serve, cli = commands(out, arm, port, trace, spec)
    env = dict(CUDA_VISIBLE_DEVICES="0", PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="42",
               VLLM_BATCH_INVARIANT=str(int(trace is None)), VLLM_USE_FLASHINFER_SAMPLER="0",
               E14_PROTECTED_PCT=str(PLAN["pct"] if arm == "hot" else 0))
    cfg = dict(args=dict(arm=arm, tag=tag, n=spec["n"] if trace else 14,
                         window=0, case=case),
               serve=serve, bench=cli, env=env, trace_sha=sha(trace) if trace else None,
               files={path.name: sha(path) for path in [HERE / "hot_cache.py",
                      HERE / "series.py", HERE / "freeze.json", E12 / "run.py", HERE / "check.py"]})
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    env = dict(os.environ, **env, PYTHONPATH=f"{HERE}:" + os.getenv("PYTHONPATH", ""))
    gpu(out)
    time.sleep(2)
    gpu(out)
    server = client = None
    with (out / "startup.log").open("x") as log, (out / "benchmark.log").open("x") as bl:
        try:
            server = sp.Popen(serve, env=env, stdout=log, stderr=sp.STDOUT, start_new_session=True)
            print("owned server", server.pid, "port", port, flush=True)
            for _ in range(100):
                time.sleep(2)
                require(server.poll() is None, "server stopped")
                gpu(out, server)
                text = (out / "startup.log").read_text()
                if "Application startup complete" not in text:
                    continue
                fetch(url + "/health")
                for s in ("21,840 tokens", "FlashAttention version 2", "VLLM_USE_FLASHINFER_SAMPLER=0"):
                    require(s in text, "backend changed: " + s)
                break
            else:
                raise TimeoutError("startup")
            (out / "data.before.txt").write_bytes(fetch(url + "/metrics"))
            client = sp.Popen(cli, env=env, stdout=bl, stderr=sp.STDOUT, start_new_session=True)
            deadline = time.monotonic() + 240
            while client.poll() is None:
                require(time.monotonic() < deadline and server.poll() is None, "engine or timeout")
                gpu(out, server)
                time.sleep(2)
            time.sleep(2)
            (out / "data.after.txt").write_bytes(fetch(url + "/metrics"))
            require(client.returncode == 0, "client failure")
        finally:
            try:
                stop(client)
            finally:
                stop(server)
    print("DONE", tag, time.strftime("%FT%T"), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prefix")
    parser.add_argument("--start", type=int, choices=range(1, 13), default=1)
    args = parser.parse_args()
    require(args.prefix.isidentifier(), "prefix")
    ROOT.mkdir(exist_ok=True)
    BASE.mkdir(exist_ok=True)
    with (BASE / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        def interrupt(*unused):
            raise InterruptedError()
        for sig in (signal.SIGHUP, signal.SIGTERM):
            signal.signal(sig, interrupt)
        ref = ROOT / (args.prefix + "_check_lru")
        alt = ROOT / (args.prefix + "_check_hot")
        if args.start == 1:
            measure(ref.name, "lru", "check")
            measure(alt.name, "hot", "check")
        for f in ("inputs.json", "cases.json"):
            require(sha(ref / f) == sha(alt / f), "mismatch " + f)
        for folder, expected in ((ref, 0), (alt, 2048)):
            counts = json.loads((folder / "counts.json").read_bytes())
            require(counts["hot_before_pressure"][0] == 2048
                    and counts["hot_after_low"][0] == 2048
                    and counts["hot_after_high"][0] == expected, "pressure mechanism")
        print("CHECK PASS", sha(ref / "cases.json"), flush=True)
        for j, (case, arm) in enumerate(PLAN["order"], 1):
            if j >= args.start:
                tag = f"{args.prefix}{1 + (j-1)//4}_{case}_{arm}"
                measure(tag, arm, case)
                result = json.loads((ROOT / tag / "data.json").read_bytes())
                require(result["completed"] == PLAN[case]["n"] and not result["failed"],
                        "benchmark failures")


if __name__ == "__main__":
    main()
