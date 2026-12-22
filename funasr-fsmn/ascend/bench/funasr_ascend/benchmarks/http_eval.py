"""Reproducible local HTTP benchmark and corpus-level English WER/Chinese CER."""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import random
import re
import statistics
import time
import unicodedata



def units(text: str, language: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).lower()
    if language == "en":
        return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", text.replace("’", "'"))
    return [c for c in text if unicodedata.category(c)[0] in ("L", "N")]


def edit_distance(a: list[str], b: list[str]) -> int:
    row = list(range(len(b) + 1))
    for i, item in enumerate(a, 1):
        new = [i]
        for j, other in enumerate(b, 1):
            new.append(min(new[-1] + 1, row[j] + 1, row[j - 1] + (item != other)))
        row = new
    return row[-1]


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    index = int(position)
    return ordered[index] + (ordered[min(index + 1, len(ordered) - 1)] - ordered[index]) * (position - index)


def arrivals(count: int, rate: float, distribution: str, seed: int, burst_size: int) -> list[float]:
    if rate <= 0:
        return [0.0] * count
    if distribution == "uniform":
        return [index / rate for index in range(count)]
    if distribution == "burst":
        return [(index // burst_size) * burst_size / rate for index in range(count)]
    rng = random.Random(seed)
    offsets = [0.0]
    for _ in range(count - 1):
        offsets.append(offsets[-1] + rng.expovariate(rate))
    return offsets[:count]


async def run(args: argparse.Namespace, manifest: list[dict]) -> dict:
    import aiohttp
    # Read all inputs before the clock starts. HTTP transfer and server decoding remain timed.
    payloads = [(item, (args.manifest.parent / item["file"]).read_bytes()) for item in manifest]
    semaphore = asyncio.Semaphore(args.concurrency)
    connector = aiohttp.TCPConnector(limit=args.concurrency)
    timeout = aiohttp.ClientTimeout(total=180)
    schedule = arrivals(len(payloads), args.rate, args.arrival, args.seed, args.burst_size)
    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        origin = time.perf_counter() + 0.05

        async def request(index: int, item: dict, audio: bytes) -> dict:
            due = origin + schedule[index]
            await asyncio.sleep(max(0.0, due - time.perf_counter()))
            async with semaphore:
                form = aiohttp.FormData()
                form.add_field("model", args.model_name)
                form.add_field("language", item["language"])
                form.add_field("temperature", "0")
                form.add_field("response_format", "json")
                form.add_field("file", audio, filename=item["file"], content_type="audio/wav")
                started = time.perf_counter()
                status, transcript, error = 0, "", None
                try:
                    async with session.post(args.url + "/v1/audio/transcriptions", data=form) as resp:
                        status = resp.status
                        body = await resp.text()
                        if status == 200:
                            transcript = json.loads(body)["text"]
                        else:
                            error = body[:500]
                except Exception as exc:  # noqa: BLE001
                    error = repr(exc)
                finished = time.perf_counter()
                return {
                    **item,
                    "status": status,
                    "text": transcript,
                    "error": error,
                    "send_s": started - origin,
                    "finish_s": finished - origin,
                    "scheduled_s": schedule[index],
                    "latency_ms": (finished - started) * 1000.0,
                    "arrival_to_finish_ms": (finished - (due if args.rate > 0 else started)) * 1000.0,
                    "client_queue_ms": max(0.0, (started - due) * 1000.0) if args.rate > 0 else 0.0,
                }

        rows = await asyncio.gather(*(request(i, item, audio) for i, (item, audio) in enumerate(payloads)))
        elapsed = max(row["finish_s"] for row in rows)

    successful = [row for row in rows if row["status"] == 200 and row["error"] is None]
    summary = {
        "requests": len(rows),
        "success": len(successful),
        "elapsed_s": elapsed,
        "concurrency": args.concurrency,
        "request_rate": args.rate,
        "arrival_process": args.arrival if args.rate > 0 else "closed",
        "arrival_seed": args.seed,
        "burst_size": args.burst_size,
        "scheduled_span_s": schedule[-1] if schedule else 0.0,
        "audio_s": sum(row["duration"] for row in successful),
        "requests_per_s": len(successful) / elapsed if elapsed > 0 else 0.0,
        "rtfx": sum(row["duration"] for row in successful) / elapsed if elapsed > 0 else 0.0,
        "slo_ms": args.slo_ms,
    }
    for name in ("latency_ms", "arrival_to_finish_ms", "client_queue_ms"):
        values = [row[name] for row in successful]
        summary[name] = {
            "p50": statistics.median(values) if values else None,
            "p95": percentile(values, 0.95),
            "p99": percentile(values, 0.99),
        }
    for language in ("en", "zh"):
        errors, total = 0, 0
        for row in successful:
            if row["language"] == language:
                ref = units(row["reference"], language)
                hyp = units(row["text"], language)
                row["errors"] = edit_distance(ref, hyp)
                row["reference_units"] = len(ref)
                errors += row["errors"]
                total += len(ref)
        summary["wer" if language == "en" else "cer"] = {
            "errors": errors,
            "reference_units": total,
            "rate": errors / total if total else None,
        }
    if args.slo_ms > 0:
        good = [row for row in successful if row["arrival_to_finish_ms"] <= args.slo_ms]
        summary["slo_requests"] = len(good)
        summary["slo_audio_per_s"] = sum(row["duration"] for row in good) / elapsed if elapsed > 0 else 0.0
    return {"summary": summary, "requests": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:18153")
    parser.add_argument("--model-name", default="funasr-nano")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--rate", type=float, default=0.0)
    parser.add_argument("--arrival", choices=("uniform", "poisson", "burst"), default="uniform")
    parser.add_argument("--seed", type=int, default=20261221)
    parser.add_argument("--burst-size", type=int, default=8)
    parser.add_argument("--slo-ms", type=float, default=0.0)
    args = parser.parse_args()
    if args.concurrency <= 0 or args.rate < 0 or args.burst_size <= 0:
        parser.error("concurrency and burst size must be positive, rate nonnegative")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    result = asyncio.run(run(args, manifest))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False), flush=True)
    if result["summary"]["success"] != len(manifest):
        print("FIRST FAILURE", next(r for r in result["requests"] if r["error"] is not None), flush=True)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
