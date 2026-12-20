"""Measure actual-weight Encoder's peak PyTorch-allocated temporary memory."""
import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch


def probe(model, model_dir, audio_dir):
    from vllm.transformers_utils.processors.funasr import FunASRFeatureExtractor
    encoder = model.model.encoder.audio_encoder
    extractor = FunASRFeatureExtractor.from_pretrained(model_dir)
    device = next(encoder.parameters()).device
    dtype = next(encoder.parameters()).dtype
    feats, lengths = [], []
    for path in sorted(Path(audio_dir).glob("mix*.npy")):
        feature = extractor([np.load(path)], sampling_rate=16000, return_tensors="pt")
        feats.append(feature["input_features"])
        lengths.append(int(feature["speech_lengths"].flatten()[0]))
    data = torch.cat(feats).to(device, dtype=dtype)
    original_mode = encoder.fsmn_mode
    rows = []
    with torch.inference_mode():
        try:
            for batch in (1, 16):
                for mode in ("native", "triton", "bucket"):
                    encoder.fsmn_mode = mode
                    for _ in range(2):
                        encoder(data[:batch].clone(), lengths[:batch])
                    x = data[:batch].clone()
                    torch.cuda.synchronize()
                    before = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    result = encoder(x, lengths[:batch])
                    torch.cuda.synchronize()
                    peak = torch.cuda.max_memory_allocated()
                    rows.append({"batch": batch, "mode": mode,
                                 "before_bytes": before, "peak_bytes": peak,
                                 "peak_delta_bytes": peak - before})
                    del result, x
        finally:
            encoder.fsmn_mode = original_mode
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    from vllm import LLM
    llm = LLM(model=args.model, dtype="bfloat16", tensor_parallel_size=1,
              max_model_len=4096, max_num_seqs=16, max_num_batched_tokens=4096,
              gpu_memory_utilization=0.75, kv_cache_memory_bytes=1024**3,
              enforce_eager=True, enable_prefix_caching=False, mm_processor_cache_gb=0,
              limit_mm_per_prompt={"audio": 1}, trust_remote_code=False, seed=42)
    rows = llm.apply_model(partial(probe, model_dir=args.model, audio_dir=args.audio))[0]
    args.out.write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
