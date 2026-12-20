"""Time the actual Packed encoder on frozen real-audio batches."""
import argparse
from functools import partial
import json
from pathlib import Path
import time

import soundfile as sf
import torch

MODES = ("native", "triton", "bucket", "padded")


def evaluate(model, model_dir, manifest_path):
    from vllm.transformers_utils.processors.funasr import FunASRFeatureExtractor

    encoder = model.model.encoder.audio_encoder
    initial_mode = encoder.fsmn_mode
    parameter = next(encoder.parameters())
    processor = FunASRFeatureExtractor.from_pretrained(model_dir)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    features, lengths = [], []
    for item in manifest:
        wave, rate = sf.read(Path(manifest_path).parent / item["file"], dtype="float32")
        data = processor([wave], sampling_rate=rate, return_tensors="pt")
        features.append(data["input_features"])
        lengths.append(int(data["speech_lengths"].flatten()[0]))

    orders = tuple(MODES[i:] + MODES[:i] for i in range(len(MODES)))
    records = []
    with torch.inference_mode():
        try:
            for batch in (16, 2, 1):
                for offset in range(0, len(features), 16):
                    x = torch.cat(features[offset:offset + batch]).to(parameter)
                    sizes = lengths[offset:offset + batch]
                    row = {"batch": batch, "offset": offset, "lengths": sizes,
                           "modes": {mode: [] for mode in MODES}, "memory": {}}
                    reference = None
                    # Warm up each mode and compare without including equality checks in timing.
                    for mode in MODES:
                        encoder.fsmn_mode = mode
                        y = encoder(x, sizes)[0]
                        if reference is None:
                            reference = y.clone()
                        row[mode + "_exact"] = bool(torch.equal(y, reference))
                        del y
                    del reference
                    for order in orders:
                        for mode in order:
                            encoder.fsmn_mode = mode
                            torch.cuda.synchronize()
                            start = torch.cuda.Event(enable_timing=True)
                            end = torch.cuda.Event(enable_timing=True)
                            wall = time.perf_counter()
                            start.record()
                            y = encoder(x, sizes)[0]
                            end.record()
                            end.synchronize()
                            row["modes"][mode].append({
                                "stream_ms": start.elapsed_time(end),
                                "wall_ms": (time.perf_counter() - wall) * 1000,
                            })
                            del y
                    for mode in MODES:
                        encoder.fsmn_mode = mode
                        torch.cuda.synchronize()
                        before = torch.cuda.memory_allocated()
                        torch.cuda.reset_peak_memory_stats()
                        y = encoder(x, sizes)[0]
                        torch.cuda.synchronize()
                        row["memory"][mode] = torch.cuda.max_memory_allocated() - before
                        del y
                    records.append(row)
                    print("REAL_ENCODER", batch, offset, sum(sizes),
                          {mode: row[mode + "_exact"] for mode in MODES}, flush=True)
        finally:
            encoder.fsmn_mode = initial_mode
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    from vllm import LLM

    llm = LLM(model=args.model, dtype="bfloat16", tensor_parallel_size=1,
              max_model_len=4096, max_num_seqs=16, max_num_batched_tokens=4096,
              gpu_memory_utilization=0.75, kv_cache_memory_bytes=1024**3,
              enforce_eager=True, enable_prefix_caching=False,
              mm_processor_cache_gb=0, limit_mm_per_prompt={"audio": 1},
              trust_remote_code=False, seed=42)
    records = llm.apply_model(partial(evaluate, model_dir=args.model,
                                      manifest_path=args.manifest))[0]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(records, indent=2))
    assert all(row[mode + "_exact"] for row in records for mode in MODES)


if __name__ == "__main__":
    main()
