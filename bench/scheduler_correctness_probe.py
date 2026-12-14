"""Replay fixed token IDs against vLLM and compare greedy output token IDs."""

import argparse
import hashlib
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from urllib.request import Request, urlopen


URL = "http://127.0.0.1:8000/v1/completions"
MODEL = "Qwen/Qwen3-8B"


def completion_request(prompt, length, *, stream=False):
    data = {
        "model": MODEL,
        "prompt": prompt,
        "max_tokens": length,
        "temperature": 0,
        "seed": 42,
        "ignore_eos": True,
        "add_special_tokens": False,
        "return_token_ids": True,
        "stream": stream,
    }
    if stream:
        data["stream_options"] = {"include_usage": True}
    return Request(URL, json.dumps(data).encode(), {"Content-Type": "application/json"})


def check_result(prompt, length, token_ids, finish_reason, usage):
    if not isinstance(token_ids, list) or len(token_ids) != length:
        raise ValueError(f"Expected {length} generated token IDs, got {token_ids!r}")
    if finish_reason != "length" or usage is None:
        raise ValueError(f"Unexpected completion finish or usage: {finish_reason}, {usage}")
    if usage["prompt_tokens"] != len(prompt) or usage["completion_tokens"] != length:
        raise ValueError(f"Token counts disagree with the request: {usage}")
    return {
        "prompt_sha256": hashlib.sha256(json.dumps(prompt).encode()).hexdigest(),
        "prompt_tokens": len(prompt),
        "output_token_ids": token_ids,
    }


def complete(prompt, length):
    request = completion_request(prompt, length)
    started = perf_counter()
    with urlopen(request, timeout=180) as response:
        data = json.load(response)
    choice = data["choices"][0]
    echoed_prompt = choice.get("prompt_token_ids")
    if echoed_prompt is not None and echoed_prompt != prompt:
        raise ValueError("Server returned different prompt token IDs")
    result = check_result(
        prompt, length, choice.get("token_ids"), choice.get("finish_reason"), data.get("usage")
    )
    return result, started


def concurrent_cases(decode_prompt, prefill_prompt):
    decode_length = 96
    token_ids = []
    finish_reason = None
    usage = None
    prefill_future = None
    last_token_at = None
    done = False

    with ThreadPoolExecutor(max_workers=1) as executor:
        request = completion_request(decode_prompt, decode_length, stream=True)
        with urlopen(request, timeout=180) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    done = True
                    break
                event = json.loads(payload)
                if "error" in event:
                    raise RuntimeError(f"Streaming completion failed: {event['error']}")
                if event.get("usage") is not None:
                    usage = event["usage"]
                if not event.get("choices"):
                    continue
                choice = event["choices"][0]
                echoed_prompt = choice.get("prompt_token_ids")
                if echoed_prompt is not None and echoed_prompt != decode_prompt:
                    raise ValueError("Server returned different streaming prompt token IDs")
                delta = choice.get("token_ids") or []
                if delta:
                    token_ids.extend(delta)
                    last_token_at = perf_counter()
                    if prefill_future is None and len(token_ids) < decode_length:
                        # Send the long prompt while the first stream still has tokens to emit.
                        prefill_future = executor.submit(complete, prefill_prompt, 16)
                if choice.get("finish_reason") is not None:
                    finish_reason = choice["finish_reason"]

        if not done or prefill_future is None or last_token_at is None:
            raise RuntimeError("Did not observe a completed Decode with concurrent Prefill")
        prefill, prefill_started_at = prefill_future.result()

    if prefill_started_at >= last_token_at:
        raise RuntimeError("Long prompt was not sent before the Decode stream finished")
    decode = check_result(decode_prompt, decode_length, token_ids, finish_reason, usage)
    return decode, prefill


def compare_cases(reference, actual):
    if reference.keys() != actual.keys():
        raise ValueError("Correctness runs have different case names")
    mismatches = []
    for name, result in actual.items():
        old = reference[name]
        if result["prompt_sha256"] != old["prompt_sha256"]:
            raise ValueError(f"Different prompt in case {name}")
        previous_tokens = old["output_token_ids"]
        tokens = result["output_token_ids"]
        if previous_tokens != tokens:
            position = next(
                (i for i, (a, b) in enumerate(zip(previous_tokens, tokens)) if a != b),
                min(len(previous_tokens), len(tokens)),
            )
            print(f"DIFFERENT {name}: first divergent token index {position}")
            mismatches.append(name)
        else:
            print(f"MATCH {name}: {len(tokens)} output token IDs")
    if mismatches:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    reference = json.loads(args.reference.read_text()) if args.reference else None

    rng = random.Random(42)
    prompts = [[rng.randrange(1024, 8192) for _ in range(n)] for n in (80, 4096, 128, 4096)]
    short, _ = complete(prompts[0], 16)
    long, _ = complete(prompts[1], 16)
    decode, prefill = concurrent_cases(prompts[2], prompts[3])
    cases = {
        "serial_short": short,
        "serial_long": long,
        "concurrent_decode": decode,
        "concurrent_prefill": prefill,
    }
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(cases, f, indent=2)
        f.write("\n")
    print(f"Saved {len(cases)} cases with verified token counts and Decode/Prefill overlap")
    if reference is not None:
        compare_cases(reference, cases)


if __name__ == "__main__":
    main()
