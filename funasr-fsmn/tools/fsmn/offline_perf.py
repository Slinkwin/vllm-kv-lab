"""Fixed-batch offline ASR workload on the real held-out corpus, three paired rounds."""
import argparse
from functools import partial
import json
from pathlib import Path
import statistics
import time

import soundfile as sf

from integration_eval import PROMPT, set_mode
from memory_probe import probe


def install_batch_hook(model):
    encoder = model.model.encoder.audio_encoder
    batches = []

    def capture(module, args):
        data, lengths = args[:2]
        batches.append({"batch": data.shape[0], "frames": sum(int(n) for n in lengths)})

    encoder.offline_batch_log = batches
    encoder.offline_batch_handle = encoder.register_forward_pre_hook(capture)
    return True


def remove_batch_hook(model):
    encoder = model.model.encoder.audio_encoder
    encoder.offline_batch_handle.remove()
    return encoder.offline_batch_log


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, dtype="bfloat16", tensor_parallel_size=1,
              max_model_len=4096, max_num_seqs=16, max_num_batched_tokens=4096,
              gpu_memory_utilization=0.75, kv_cache_memory_bytes=1024**3,
              enforce_eager=True, enable_prefix_caching=False,
              mm_processor_cache_gb=0, limit_mm_per_prompt={"audio": 1},
              trust_remote_code=False, seed=42)
    params = SamplingParams(temperature=0, max_tokens=256)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    payloads = []
    for item in manifest:
        wave, rate = sf.read(args.manifest.parent / item["file"], dtype="float32")
        payloads.append({"prompt": PROMPT, "multi_modal_data": {"audio": (wave, rate)}})
    audio_seconds = sum(item["duration"] for item in manifest)
    results = []
    baseline_tokens = None
    for i, order in enumerate((("native", "triton", "bucket"),
                               ("triton", "bucket", "native"),
                               ("bucket", "native", "triton")), 1):
        for mode in order:
            llm.apply_model(partial(set_mode, mode=mode))
            llm.apply_model(install_batch_hook)
            llm.generate(payloads[:16], params, use_tqdm=False)
            observed = llm.apply_model(remove_batch_hook)[0]
            batches = []
            tokens = []
            start = time.perf_counter()
            for offset in range(0, len(payloads), 16):
                tick = time.perf_counter()
                outputs = llm.generate(payloads[offset:offset + 16], params, use_tqdm=False)
                batches.append(time.perf_counter() - tick)
                tokens.extend(list(output.outputs[0].token_ids) for output in outputs)
            elapsed = time.perf_counter() - start
            if baseline_tokens is None:
                baseline_tokens = tokens
            row = {"pair": i, "mode": mode, "requests": len(tokens),
                   "observed_warmup_encoder_batches": observed, "seconds": elapsed,
                   "rtfx": audio_seconds / elapsed,
                   "same_tokens_as_first_native": sum(x == y for x, y in zip(baseline_tokens, tokens)),
                   "batch_seconds": batches, "median_batch_s": statistics.median(batches)}
            results.append(row)
            print("OFFLINE_PAIRED", row, flush=True)
            (args.out / "offline_paired.json").write_text(json.dumps(results, indent=2))
    memory = llm.apply_model(partial(probe, model_dir=args.model, audio_dir=args.audio))[0]
    (args.out / "memory.json").write_text(json.dumps(memory, indent=2))
    print("MEMORY", memory, flush=True)


if __name__ == "__main__":
    main()
