"""Three paired continuous offline runs and fixed-batch semantic regression."""
import argparse
from functools import partial
import json
from pathlib import Path
import time

import soundfile as sf

from http_eval import edit_distance, units
from integration_eval import PROMPT, set_mode
from offline_perf import install_batch_hook, remove_batch_hook
from real_encoder import evaluate


MODES = ("native", "triton", "bucket", "padded")


def accuracy(items, outputs):
    rows = []
    for item, response in zip(items, outputs, strict=True):
        result = response.outputs[0]
        ref, hyp = units(item["reference"], item["language"]), units(result.text, item["language"])
        rows.append({"id": item["id"], "language": item["language"], "tokens": list(result.token_ids),
                     "text": result.text, "errors": edit_distance(ref, hyp), "reference_units": len(ref),
                     "finish_reason": result.finish_reason})
    metrics = {}
    for lang, name in (("en", "wer"), ("zh", "cer")):
        errors = sum(row["errors"] for row in rows if row["language"] == lang)
        count = sum(row["reference_units"] for row in rows if row["language"] == lang)
        metrics[name] = {"errors": errors, "reference_units": count, "rate": errors / count}
    return rows, metrics


def compare(rows, reference):
    return {"same_tokens": sum(x["tokens"] == y["tokens"] for x, y in zip(rows, reference, strict=True)),
            "same_text": sum(x["text"] == y["text"] for x, y in zip(rows, reference, strict=True))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, dtype="bfloat16", tensor_parallel_size=1,
              max_model_len=4096, max_num_seqs=16, max_num_batched_tokens=4096,
              gpu_memory_utilization=0.75, kv_cache_memory_bytes=1024**3,
              enforce_eager=True, enable_prefix_caching=False, mm_processor_cache_gb=0,
              limit_mm_per_prompt={"audio": 1}, trust_remote_code=False, seed=42)
    params = SamplingParams(temperature=0, max_tokens=256)
    items = json.loads(args.manifest.read_text(encoding="utf-8"))
    payloads = []
    for item in items:
        wave, rate = sf.read(args.manifest.parent / item["file"], dtype="float32")
        payloads.append({"prompt": PROMPT, "multi_modal_data": {"audio": (wave, rate)}})
    total_audio = sum(item["duration"] for item in items)
    fixed = {}
    for mode in MODES:
        llm.apply_model(partial(set_mode, mode=mode))
        llm.generate(payloads[:16], params, use_tqdm=False)
        start = time.perf_counter()
        outputs = []
        for offset in range(0, len(items), 16):
            outputs.extend(llm.generate(payloads[offset:offset + 16], params, use_tqdm=False))
        elapsed = time.perf_counter() - start
        rows, metrics = accuracy(items, outputs)
        fixed[mode] = {"requests": rows, "summary": metrics, "seconds": elapsed, "rtfx": total_audio / elapsed,
                       "match": compare(rows, fixed.get("native", {"requests": rows})["requests"])}
        print("FIXED", mode, elapsed, fixed[mode]["match"], metrics, flush=True)
        (args.out / "fixed.json").write_text(json.dumps(fixed, ensure_ascii=False, indent=2))
    assert fixed["triton"]["match"]["same_tokens"] == len(items)
    runs = []
    first_native = None
    # A1/A2 alternate order. A3/A4 also participate in every full continuous load.
    for i, order in enumerate((MODES, ("triton", "padded", "bucket", "native"),
                                ("bucket", "native", "triton", "padded")), 1):
        for mode in order:
            llm.apply_model(partial(set_mode, mode=mode))
            llm.generate(payloads[:16], params, use_tqdm=False)
            start = time.perf_counter()
            outputs = llm.generate(payloads, params, use_tqdm=False)
            elapsed = time.perf_counter() - start
            rows, metrics = accuracy(items, outputs)
            if first_native is None:
                first_native = rows
            row = {"pair": i, "mode": mode, "seconds": elapsed, "rtfx": total_audio / elapsed,
                   "requests": rows, "summary": metrics, "first_native_match": compare(rows, first_native),
                   "fixed_native_match": compare(rows, fixed["native"]["requests"])}
            runs.append(row)
            print("CONTINUOUS", i, mode, elapsed, row["rtfx"], row["first_native_match"], metrics, flush=True)
            (args.out / "continuous.json").write_text(json.dumps(runs, ensure_ascii=False, indent=2))

    # Separate diagnostic run with hooks, excluded from throughput numbers.
    batches = {}
    for mode in ("native", "triton"):
        llm.apply_model(partial(set_mode, mode=mode))
        llm.apply_model(install_batch_hook)
        llm.generate(payloads, params, use_tqdm=False)
        batches[mode] = llm.apply_model(remove_batch_hook)[0]
    (args.out / "continuous_batches.json").write_text(json.dumps(batches, indent=2))
    encoder = llm.apply_model(partial(evaluate, model_dir=args.model,
                                      manifest_path=str(args.manifest)))[0]
    (args.out / "real_encoder.json").write_text(json.dumps(encoder, indent=2))
    assert all(row["triton_exact"] for row in encoder)


if __name__ == "__main__":
    main()
