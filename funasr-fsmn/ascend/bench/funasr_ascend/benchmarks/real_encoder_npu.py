"""Time and profile the real Packed FunASR Encoder on frozen audio batches (Ascend/CUDA)."""
from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path
import sys
import time

import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kernels"))

from device_utils import (  # noqa: E402
    make_event,
    make_profiler,
    max_memory_allocated,
    memory_allocated,
    reset_peak_memory_stats,
    synchronize,
)


def _tensor_diff(y: torch.Tensor, ref: torch.Tensor) -> dict[str, float | bool]:
    yf, rf = y.float(), ref.float()
    delta = (yf - rf).abs()
    cos = torch.nn.functional.cosine_similarity(yf.reshape(1, -1), rf.reshape(1, -1)).item()
    return {
        "exact": bool(torch.equal(y, ref)),
        "max_abs": float(delta.max().item()),
        "mean_abs": float(delta.mean().item()),
        "cosine_sim": float(cos),
    }


def collect_encoder_counts(encoder) -> dict:
    totals = {"triton": 0, "batched_conv": 0, "native": 0, "fallback": 0}
    for group_name in ("encoders0", "encoders", "tp_encoders"):
        for layer in getattr(encoder, group_name, ()):
            counts = getattr(getattr(layer, "self_attn", None), "fsmn_exec_counts", None)
            if counts:
                for key, value in counts.items():
                    totals[key] = totals.get(key, 0) + value
    return totals


def evaluate(
    model,
    model_dir: str,
    manifest_path: str,
    modes: tuple[str, ...],
    profile_dir: str | None = None,
    max_batches: int = 0,
    profile_modes: tuple[str, ...] | None = None,
    checkpoint_path: str | None = None,
):
    from vllm.transformers_utils.processors.funasr import FunASRFeatureExtractor

    encoder = model.model.encoder.audio_encoder
    has_fsmn_mode = hasattr(encoder, "fsmn_mode")
    if not has_fsmn_mode and modes != ("native",):
        raise RuntimeError("FSMN overlay not loaded; refusing to benchmark inactive modes")
    initial_mode = getattr(encoder, "fsmn_mode", "native")
    parameter = next(encoder.parameters())
    device = parameter.device

    processor = FunASRFeatureExtractor.from_pretrained(model_dir)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if max_batches > 0:
        manifest = manifest[: max_batches * 16]
    features, lengths = [], []
    for item in manifest:
        wave, rate = sf.read(Path(manifest_path).parent / item["file"], dtype="float32")
        data = processor([wave], sampling_rate=rate, return_tensors="pt")
        features.append(data["input_features"])
        lengths.append(int(data["speech_lengths"].flatten()[0]))

    active_modes = modes
    orders = tuple(active_modes[i:] + active_modes[:i] for i in range(len(active_modes)))
    records = []
    profiled_once = False

    with torch.inference_mode():
        try:
            for batch in (16, 2, 1):
                batch_idx = 0
                for offset in range(0, len(features), 16):
                    if max_batches > 0 and batch_idx >= max_batches:
                        break
                    batch_idx += 1
                    x = torch.cat(features[offset : offset + batch]).to(parameter)
                    sizes = lengths[offset : offset + batch]
                    row = {
                        "batch": batch,
                        "offset": offset,
                        "lengths": sizes,
                        "total_frames": sum(sizes),
                        "modes": {mode: [] for mode in active_modes},
                        "memory": {},
                        "diff_vs_native": {},
                        "fsmn_exec_counts": {},
                    }
                    reference = None
                    for mode in active_modes:
                        if has_fsmn_mode:
                            encoder.fsmn_mode = mode
                        before_counts = collect_encoder_counts(encoder)
                        y = encoder(x, sizes)[0]
                        synchronize(device)
                        after_counts = collect_encoder_counts(encoder)
                        delta_counts = {key: after_counts[key] - before_counts[key] for key in after_counts}
                        row["fsmn_exec_counts"][mode] = delta_counts
                        if mode != "native":
                            if mode == "hybrid":
                                expected = "native" if len(sizes) == 1 else "triton"
                            else:
                                expected = "triton" if mode == "triton" else "batched_conv"
                            if not delta_counts[expected] or delta_counts["fallback"]:
                                raise RuntimeError(f"Inactive Encoder path on batch {batch}/{offset}: {mode} {delta_counts}")
                        if reference is None:
                            reference = y.clone()
                        row["diff_vs_native"][mode] = _tensor_diff(y, reference)
                        row[mode + "_exact"] = row["diff_vs_native"][mode]["exact"]
                        del y
                    del reference

                    for order in orders:
                        for mode in order:
                            if has_fsmn_mode:
                                encoder.fsmn_mode = mode
                            synchronize(device)
                            start = make_event(device)
                            end = make_event(device)
                            wall = time.perf_counter()
                            if start is not None:
                                start.record()
                            y = encoder(x, sizes)[0]
                            if end is not None:
                                end.record()
                                end.synchronize()
                                stream_ms = float(start.elapsed_time(end))
                            else:
                                synchronize(device)
                                stream_ms = None
                            wall_ms = (time.perf_counter() - wall) * 1000.0
                            row["modes"][mode].append({
                                "stream_ms": stream_ms if stream_ms is not None else wall_ms,
                                "wall_ms": wall_ms,
                            })
                            del y

                    for mode in active_modes:
                        if has_fsmn_mode:
                            encoder.fsmn_mode = mode
                        synchronize(device)
                        before = memory_allocated(device)
                        reset_peak_memory_stats(device)
                        y = encoder(x, sizes)[0]
                        synchronize(device)
                        row["memory"][mode] = max_memory_allocated(device) - before
                        del y

                    # Optional N03 profiling on the first real B16 batch.
                    if profile_dir and not profiled_once and batch == 16:
                        profiled_once = True
                        for mode in (profile_modes if profile_modes is not None else active_modes):
                            if has_fsmn_mode:
                                encoder.fsmn_mode = mode
                            out_p = Path(profile_dir) / f"real_b16_{mode}"
                            try:
                                with make_profiler(device, out_p, wait=1, warmup=1, active=3) as prof:
                                    for _ in range(5):
                                        y = encoder(x, sizes)[0]
                                        synchronize(device)
                                        del y
                                        if prof is not None:
                                            prof.step()
                                print(f"PROFILED real B16 encoder ({mode}) -> {out_p}", flush=True)
                            except Exception as exc:
                                row.setdefault("profile_errors", {})[mode] = repr(exc)
                                print(f"PROFILE FAILED {mode}: {exc!r}", flush=True)

                    records.append(row)
                    if checkpoint_path:
                        checkpoint = Path(checkpoint_path)
                        pending = checkpoint.with_suffix(".tmp")
                        pending.write_text(json.dumps(records, indent=2), encoding="utf-8")
                        pending.replace(checkpoint)
                    print(
                        "REAL_ENCODER", batch, offset, sum(sizes),
                        {m: row["diff_vs_native"][m]["max_abs"] for m in active_modes},
                        flush=True,
                    )
        finally:
            if has_fsmn_mode:
                encoder.fsmn_mode = initial_mode
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Real audio Packed FunASR Encoder benchmark on Ascend/CUDA")
    parser.add_argument("--model", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--modes", default="native,bucket,padded", help="e.g. native,triton,bucket,padded")
    parser.add_argument("--profile-dir", default=None, help="Optional dir to save NPU profiler trace on first B16")
    parser.add_argument("--max-batches", type=int, default=0, help="Limit batches per size (0 = all)")
    parser.add_argument("--kv-gib", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--strict-exact", action="store_true", help="Assert bit-exact match across modes")
    args = parser.parse_args()

    modes = tuple(m.strip() for m in args.modes.split(",") if m.strip())
    if not modes or modes[0] != "native" or len(set(modes)) != len(modes):
        parser.error("--modes must start with native and contain unique modes")
    if args.out.exists():
        raise FileExistsError(args.out)
    from vllm import LLM

    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=args.max_model_len,
        max_num_seqs=16,
        max_num_batched_tokens=args.max_model_len,
        gpu_memory_utilization=0.75,
        kv_cache_memory_bytes=args.kv_gib * (1024**3),
        enforce_eager=True,
        enable_prefix_caching=False,
        mm_processor_cache_gb=0,
        limit_mm_per_prompt={"audio": 1},
        trust_remote_code=False,
        seed=42,
    )
    records = llm.apply_model(
        partial(
            evaluate,
            model_dir=args.model,
            manifest_path=args.manifest,
            modes=modes,
            profile_dir=args.profile_dir,
            max_batches=args.max_batches,
        )
    )[0]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(records, indent=2), encoding="utf-8")
    if args.strict_exact:
        assert all(row.get(mode + "_exact", False) for row in records for mode in modes)


if __name__ == "__main__":
    main()
