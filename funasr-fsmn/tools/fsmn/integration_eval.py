"""Compare the three implementations inside one real vLLM Packed model."""
import argparse
from functools import partial
import json
from pathlib import Path
import statistics
import time

import numpy as np
import torch


PROMPT = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
          "<|im_start|>user\n语音转写：<|AUDIO|><|im_end|>\n"
          "<|im_start|>assistant\n")
MODES = ("native", "triton", "bucket")


def set_mode(model, mode):
    encoder = model.model.encoder.audio_encoder
    previous = encoder.fsmn_mode
    encoder.fsmn_mode = mode
    return previous


def compare_encoder(model, model_dir, audio_dir, out_dir):
    from vllm.transformers_utils.processors.funasr import FunASRFeatureExtractor

    encoder = model.model.encoder.audio_encoder
    initial_mode = encoder.fsmn_mode
    dtype = next(encoder.parameters()).dtype
    device = next(encoder.parameters()).device
    processor = FunASRFeatureExtractor.from_pretrained(model_dir)
    features, lengths = [], []
    for path in sorted(Path(audio_dir).glob("mix*.npy")):
        data = processor([np.load(path)], sampling_rate=16000, return_tensors="pt")
        features.append(data["input_features"])
        lengths.append(int(data["speech_lengths"].flatten()[0]))
    features = torch.cat(features).to(device, dtype=dtype)
    report = {"initial_mode": initial_mode, "lengths": lengths, "batches": []}

    def timed(batch):
        x = features[:batch].clone()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        wall = time.perf_counter()
        start.record()
        output = encoder(x, lengths[:batch])[0]
        end.record()
        end.synchronize()
        return output, start.elapsed_time(end), (time.perf_counter() - wall) * 1000

    with torch.inference_mode():
        try:
            for batch in (1, 4, 8, 16):
                row = {"batch": batch, "modes": {mode: [] for mode in MODES}}
                reference = None
                for mode in MODES:
                    encoder.fsmn_mode = mode
                    for _ in range(3):
                        timed(batch)
                    y, _, _ = timed(batch)
                    if mode == "native":
                        reference = y.clone()
                        if batch == 16:
                            torch.save(reference.cpu(), Path(out_dir) / "native_integrated_encoder.pt")
                    diff = (y.float() - reference.float()).abs()
                    row[mode + "_diff"] = {"max_abs": diff.max().item(),
                                           "mean_abs": diff.mean().item(),
                                           "exact_fraction": (y == reference).float().mean().item()}
                for order in (MODES, ("triton", "bucket", "native"), ("bucket", "native", "triton")):
                    for mode in order:
                        encoder.fsmn_mode = mode
                        times = [timed(batch)[1:] for _ in range(5)]
                        row["modes"][mode].append({"stream_ms": [x[0] for x in times],
                                                   "wall_ms": [x[1] for x in times]})
                report["batches"].append(row)
                print("ENCODER", batch,
                      {mode: statistics.median(v for r in row["modes"][mode] for v in r["stream_ms"])
                       for mode in MODES}, {mode: row[mode + "_diff"] for mode in MODES}, flush=True)

            for mode in ("native", "triton"):
                encoder.fsmn_mode = mode
                x = features.clone()
                torch.cuda.synchronize()
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                       torch.profiler.ProfilerActivity.CUDA]) as prof:
                    with torch.profiler.record_function("ENCODER"):
                        encoder(x, lengths)
                    torch.cuda.synchronize()
                target = Path(out_dir) / f"{mode}_b16_trace.json"
                prof.export_chrome_trace(str(target))
                events = json.loads(target.read_text())["traceEvents"]
                kernels = [e for e in events if e.get("cat") == "kernel"]
                report[mode + "_kernel_trace"] = {
                    "all_gpu_kernels": len(kernels),
                    "triton_fsmn_kernels": sum("_varlen_fsmn_kernel" in e.get("name", "") for e in kernels),
                }
                print("TRACE", mode, report[mode + "_kernel_trace"], flush=True)
        finally:
            encoder.fsmn_mode = initial_mode
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    from vllm import LLM, SamplingParams
    from vllm.model_executor.models import funasr

    print("SOURCE", funasr.__file__, flush=True)
    llm = LLM(model=args.model, dtype="bfloat16", tensor_parallel_size=1,
              max_model_len=4096, max_num_seqs=16, max_num_batched_tokens=4096,
              gpu_memory_utilization=0.75, kv_cache_memory_bytes=1024**3,
              enforce_eager=True, enable_prefix_caching=False,
              mm_processor_cache_gb=0, limit_mm_per_prompt={"audio": 1},
              trust_remote_code=False, seed=42)
    report = llm.apply_model(partial(compare_encoder, model_dir=args.model,
                                     audio_dir=args.audio, out_dir=args.out))[0]
    (out / "encoder_report.json").write_text(json.dumps(report, indent=2))
    params = SamplingParams(temperature=0, max_tokens=128)
    paths = [Path(args.audio) / "zh.npy", Path(args.audio) / "en.npy",
             *sorted(Path(args.audio).glob("mix*.npy"))]
    rounds = []
    for mode in (*MODES, "native"):
        llm.apply_model(partial(set_mode, mode=mode))
        outputs = []
        for batch in (paths[:2], paths[2:]):
            inputs = [{"prompt": PROMPT, "multi_modal_data": {"audio": (np.load(p), 16000)}} for p in batch]
            begin = time.perf_counter()
            result = llm.generate(inputs, params, use_tqdm=False)
            outputs.extend({"name": p.name, "text": r.outputs[0].text,
                            "tokens": list(r.outputs[0].token_ids),
                            "finish": r.outputs[0].finish_reason} for p, r in zip(batch, result))
            print("OFFLINE_CHECK", mode, len(batch), time.perf_counter() - begin, flush=True)
        rounds.append({"mode": mode, "outputs": outputs})
        (out / "model_outputs.json").write_text(json.dumps(rounds, ensure_ascii=False, indent=2))
    for row in rounds[1:]:
        same = sum(a["tokens"] == b["tokens"] for a, b in zip(rounds[0]["outputs"], row["outputs"]))
        print("TOKEN_MATCH", row["mode"], same, len(paths), flush=True)


if __name__ == "__main__":
    main()
