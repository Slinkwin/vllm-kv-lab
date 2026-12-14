"""Single-card lab runner. Run from project root in the existing Linux conda env."""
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
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
TRACE = Path("traces/mooncake_fast25_toolagent_f6efa278f337")
MODEL = str(Path("models/Qwen3-8B").resolve())
NAME = "Qwen/Qwen3-8B"
BASE = Path("results/e12")


def gpu(out, server=None):
    def query(arg):
        return sp.check_output(["nvidia-smi", "-i", "0", "--query-" + arg,
                                "--format=csv,noheader,nounits"], text=True, timeout=7).strip()
    stats = query("gpu=name,memory.free,utilization.gpu")
    pids = list(map(int, query("compute-apps=pid").splitlines()))
    with (out / "gpu.log").open("a") as f:
        print(time.strftime("%FT%T"), stats, pids, file=f)
    if server is None:
        name, free, util = stats.split(",")
        if pids or "RTX 4090" not in name or int(free) < 23000 or int(util) > 5:
            raise RuntimeError(f"GPU busy or unexpected: {stats} {pids}")
    else:
        for pid in pids:
            try:
                if os.getsid(pid) != server.pid:
                    raise RuntimeError("External compute detected. Relinquishing our server.")
            except ProcessLookupError:
                pass


def stop(child):
    if child and child.poll() is None:
        child.terminate()
        child.wait(timeout=60)


def fetch(url):
    with urlopen(url, timeout=5) as resp:
        return resp.read()


def run(args):
    if not args.tag.isidentifier() or not 0 <= args.skip <= 16:
        raise ValueError("Use a new identifier as tag and a skip bound of 0..16")
    out = BASE / args.tag
    out.mkdir(parents=True)
    print("RUN", out, time.strftime("%FT%T"), flush=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
    url = "http://127.0.0.1:" + port
    cls = {"d2": "kv_admission_diagnostics.KVAdmissionDiagnostics",
           "fit": "fit_scheduler.FitScheduler", "shadow": "fit_scheduler.FitScheduler"}
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=f"{HERE}:{Path('bench').resolve()}:" + os.getenv("PYTHONPATH", ""),
               VLLM_BATCH_INVARIANT=str(int(args.case == "check")),
               VLLM_USE_FLASHINFER_SAMPLER="0", AI_INFRA_DECODE_BUDGET_TOKENS="2048",
               E12_SKIP=str(args.skip), E12_SHADOW=str(int(args.arm == "shadow")),
               E12_WINDOW=str(args.window), PYTHONHASHSEED="42")
    serve = ["vllm", "serve", MODEL, "--served-model-name", NAME, "--host", "127.0.0.1",
             "--port", port, "--dtype", "bfloat16", "--tensor-parallel-size", "1",
             "--max-model-len", "8192", "--max-num-batched-tokens", "4096",
             "--max-num-seqs", "16", "--enable-chunked-prefill", "--block-size", "16",
             "--kv-cache-memory-bytes", "3221225472", "--scheduling-policy", "fcfs",
             "--enable-prefix-caching", "--cache-aware-admission-window",
             str(args.window if args.arm == "cache" else 0), "--generation-config", "vllm"]
    if args.arm in cls:
        serve += ["--scheduler-cls", cls[args.arm]]
    if args.arm == "static":
        serve += ["--max-num-scheduled-tokens", "2048"]
    if args.case == "check":
        bench = [sys.executable, str(HERE / "check.py"), url, str(out)]
        trace_sha = None
    else:
        cal = args.case == "cal"
        trace = TRACE / ("calibration_0000_0120s.jsonl" if cal else "holdout_3000_3120s.jsonl")
        trace_sha = hashlib.sha256(trace.read_bytes()).hexdigest()
        if trace_sha != ("0d31031d4bc745861d588eae22e09f83ccf837e407feb69bdc41135ef255a68d"
                        if cal else "ff0add0308835bdf963a50aeab8ac3ae0b075da232494c10031dbe992774fb5c"):
            raise RuntimeError("Trace changed")
        scale = args.scale or ("0.003991452991452991" if cal else str(682 / 113999))
        bench = ["vllm", "bench", "serve", "--backend", "openai", "--base-url", url,
                 "--endpoint", "/v1/completions", "--model", NAME, "--tokenizer", MODEL,
                 "--dataset-name", "timed_trace", "--dataset-path", str(trace), "--self-timed",
                 "--timed-trace-chunk-hash-size", "512", "--timed-trace-sec-multiplier", scale,
                 "--num-prompts", str(args.n), "--disable-shuffle", "--seed", "42",
                 "--ready-check-timeout-sec", "0", "--num-warmups", "0", "--temperature", "0",
                 "--ignore-eos", "--percentile-metrics", "ttft,tpot,itl,e2el",
                 "--metric-percentiles", "50,95,99", "--save-result", "--save-detailed",
                 "--result-dir", str(out), "--result-filename", "data.json"]
    with (out / "config.json").open("x") as f:
        json.dump(dict(args=vars(args), serve=serve, bench=bench, trace_sha=trace_sha,
                       files={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in HERE.glob("*.py")}), f, indent=2)
    gpu(out)
    time.sleep(2)
    gpu(out)
    server = client = None
    with (out / "startup.log").open("x") as log, (out / "benchmark.log").open("x") as bl:
        try:
            server = sp.Popen(serve, env=env, stdout=log, stderr=sp.STDOUT, start_new_session=True)
            print("owned server", server.pid, "port", port, flush=True)
            for _ in range(120):
                time.sleep(2)
                if server.poll() is not None:
                    raise RuntimeError("Server failed")
                gpu(out, server)
                try:
                    fetch(url + "/health")
                except OSError:
                    continue
                logtext = (out / "startup.log").read_text()
                if all(s in logtext for s in ("21,840 tokens", "FlashAttention version 2",
                                               "VLLM_USE_FLASHINFER_SAMPLER=0", "Application startup complete")):
                    break
            else:
                raise TimeoutError("Expected engine not ready")
            (out / "data.before.txt").write_bytes(fetch(url + "/metrics"))
            client = sp.Popen(bench, env=env, stdout=bl, stderr=sp.STDOUT, start_new_session=True)
            deadline = time.monotonic() + 180 + 3 * args.n
            while client.poll() is None:
                if time.monotonic() > deadline or server.poll() is not None:
                    raise RuntimeError("Timeout or engine stopped")
                gpu(out, server)
                time.sleep(2)
            time.sleep(2)
            (out / "data.after.txt").write_bytes(fetch(url + "/metrics"))
            if client.returncode:
                raise RuntimeError("Client failed")
        finally:
            try:
                stop(client)
            finally:
                stop(server)
    print("DONE", out, time.strftime("%FT%T"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("arm", choices=["d2", "native", "static", "cache", "shadow", "fit"])
    parser.add_argument("--case", choices=["cal", "hold", "check"], default="cal")
    parser.add_argument("--n", type=int, default=120)
    parser.add_argument("--window", type=int, default=8)
    parser.add_argument("--skip", type=int, default=2)
    parser.add_argument("--scale")
    BASE.mkdir(exist_ok=True)
    with (BASE / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        def interrupted(*_):
            raise InterruptedError()
        for sig in (signal.SIGHUP, signal.SIGTERM):
            signal.signal(sig, interrupted)
        run(parser.parse_args())

