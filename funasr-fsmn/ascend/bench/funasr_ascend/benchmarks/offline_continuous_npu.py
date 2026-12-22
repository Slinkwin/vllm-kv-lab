"""Three paired continuous offline runs and fixed-batch semantic regression (Ascend/CUDA)."""
from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path
from statistics import median
import time

import soundfile as sf

from http_eval import edit_distance, units
from real_encoder_npu import collect_encoder_counts, evaluate as evaluate_encoder

# Matches FunASR-Nano native vLLM audio prompt convention.
PROMPT = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n语音转写：<|AUDIO|><|im_end|>\n<|im_start|>assistant\n"


def set_fsmn_mode(model, mode: str) -> dict:
    import inspect
    encoder = model.model.encoder.audio_encoder
    if hasattr(encoder, "fsmn_mode"):
        encoder.fsmn_mode = mode
    elif mode != "native":
        raise RuntimeError(f"FSMN overlay not loaded, cannot select {mode}")
    attn = encoder.encoders0[0].self_attn.attn
    return {"has_fsmn_mode": hasattr(encoder, "fsmn_mode"), "mode": getattr(encoder, "fsmn_mode", "native"),
            "device": str(next(encoder.parameters()).device), "source": inspect.getfile(type(encoder)),
            "attention_class": f"{type(attn).__module__}.{type(attn).__name__}",
            "attention_backend": str(getattr(attn, "attn_backend", None))}


def collect_fsmn_exec_counts(model) -> dict:
    encoder = model.model.encoder.audio_encoder
    return collect_encoder_counts(encoder)


def accuracy(items: list[dict], outputs: list) -> tuple[list[dict], dict]:
    rows = []
    for item, response in zip(items, outputs, strict=True):
        result = response.outputs[0]
        ref = units(item["reference"], item["language"])
        hyp = units(result.text, item["language"])
        rows.append({
            "id": item["id"],
            "language": item["language"],
            "tokens": list(result.token_ids),
            "text": result.text,
            "errors": edit_distance(ref, hyp),
            "reference_units": len(ref),
            "finish_reason": result.finish_reason,
        })
    metrics = {}
    for lang, name in (("en", "wer"), ("zh", "cer")):
        errors = sum(row["errors"] for row in rows if row["language"] == lang)
        count = sum(row["reference_units"] for row in rows if row["language"] == lang)
        metrics[name] = {"errors": errors, "reference_units": count, "rate": errors / count if count else None}
    return rows, metrics


def compare_outputs(rows: list[dict], reference: list[dict]) -> dict[str, int]:
    if [x["id"] for x in rows] != [x["id"] for x in reference]:
        raise ValueError("Output IDs differ from the reference order")
    return {
        "same_tokens": sum(x["tokens"] == y["tokens"] for x, y in zip(rows, reference, strict=True)),
        "same_text": sum(x["text"] == y["text"] for x, y in zip(rows, reference, strict=True)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ascend/CUDA FunASR offline fixed & continuous regression")
    parser.add_argument("--model", required=True)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--modes", default="native,bucket,padded", help="e.g. native,triton,bucket,padded")
    parser.add_argument("--continuous-modes", help="Subset of fixed modes starting with native; auto selects the fastest exact B16 Encoder mode")
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--kv-gib", type=int, default=1)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--skip-encoder", action="store_true")
    parser.add_argument("--only-fixed", action="store_true", help="Run fixed correctness only")
    parser.add_argument("--fixed-batch-size", type=int, default=16, help="Use 1 for padding-free A0 Golden")
    parser.add_argument("--encoder-max-batches", type=int, default=0)
    parser.add_argument("--encoder-first", action="store_true", help="Checkpoint real Encoder results before full-model regression")
    parser.add_argument("--encoder-profile-dir")
    parser.add_argument("--encoder-profile-modes", help="Comma-separated subset of modes to profile")
    parser.add_argument("--strict-token-match", action="store_true")
    parser.add_argument("--require-npu", action="store_true")
    args = parser.parse_args()

    modes = tuple(m.strip() for m in args.modes.split(",") if m.strip())
    if (not modes or modes[0] != "native" or len(set(modes)) != len(modes)
            or not set(modes) <= {"native", "triton", "bucket", "padded", "hybrid"}):
        parser.error("--modes must start with native and contain unique modes")
    if args.fixed_batch_size <= 0:
        parser.error("--fixed-batch-size must be positive")
    auto_select = args.continuous_modes == "auto"
    if auto_select and args.skip_encoder:
        parser.error("--continuous-modes auto requires real Encoder measurements")
    continuous_modes = tuple(args.continuous_modes.split(",")) if args.continuous_modes and not auto_select else modes
    if (not continuous_modes or continuous_modes[0] != "native" or
            len(set(continuous_modes)) != len(continuous_modes) or not set(continuous_modes) <= set(modes)):
        parser.error("--continuous-modes must start with native and be a unique subset of --modes")
    profile_modes = tuple(args.encoder_profile_modes.split(",")) if args.encoder_profile_modes else modes
    if not set(profile_modes) <= set(modes):
        parser.error("--encoder-profile-modes must be a subset of --modes")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "run_config.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, indent=2), encoding="utf-8")

    from vllm import LLM, SamplingParams

    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=4096,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=4096,
        gpu_memory_utilization=0.75,
        kv_cache_memory_bytes=args.kv_gib * (1024**3),
        enforce_eager=True,
        enable_prefix_caching=False,
        mm_processor_cache_gb=0,
        limit_mm_per_prompt={"audio": 1},
        trust_remote_code=False,
        seed=42,
    )
    params = SamplingParams(temperature=0, max_tokens=256)
    items = json.loads(args.manifest.read_text(encoding="utf-8"))
    payloads = []
    for item in items:
        wave, rate = sf.read(args.manifest.parent / item["file"], dtype="float32")
        payloads.append({"prompt": PROMPT, "multi_modal_data": {"audio": (wave, rate)}})
    total_audio = sum(item["duration"] for item in items)

    def measure_encoder():
        encoder_result = llm.apply_model(
            partial(
                evaluate_encoder,
                model_dir=args.model,
                manifest_path=str(args.manifest),
                modes=modes,
                max_batches=args.encoder_max_batches,
                profile_dir=args.encoder_profile_dir,
                profile_modes=profile_modes,
                checkpoint_path=str(args.out / "real_encoder.json"),
            )
        )[0]
        (args.out / "real_encoder.json").write_text(json.dumps(encoder_result, indent=2), encoding="utf-8")
        return encoder_result

    encoder = measure_encoder() if args.encoder_first and not args.skip_encoder else None

    fixed: dict = {}
    for mode in modes:
        runtime = llm.apply_model(partial(set_fsmn_mode, mode=mode))[0]
        if args.require_npu and not runtime["device"].startswith("npu"):
            raise RuntimeError(f"Encoder is not executing on the NPU: {runtime}")
        llm.generate(payloads[: min(args.fixed_batch_size, len(payloads))], params, use_tqdm=False)
        before_counts = llm.apply_model(collect_fsmn_exec_counts)[0]
        start = time.perf_counter()
        outputs = []
        for offset in range(0, len(items), args.fixed_batch_size):
            outputs.extend(llm.generate(payloads[offset : offset + args.fixed_batch_size], params, use_tqdm=False))
            if len(outputs) % (4 * args.fixed_batch_size) == 0:
                print("FIXED_PROGRESS", mode, len(outputs), len(items), flush=True)
        elapsed = time.perf_counter() - start
        after_counts = llm.apply_model(collect_fsmn_exec_counts)[0]
        delta_counts = {k: after_counts[k] - before_counts.get(k, 0) for k in after_counts}
        rows, metrics = accuracy(items, outputs)
        ref_rows = fixed.get("native", {"requests": rows})["requests"]
        fixed[mode] = {
            "requests": rows,
            "summary": metrics,
            "seconds": elapsed,
            "rtfx": total_audio / elapsed,
            "match": compare_outputs(rows, ref_rows),
            "fsmn_exec_counts": delta_counts,
            "runtime": runtime,
        }
        print("FIXED", mode, round(elapsed, 3), fixed[mode]["match"], delta_counts, metrics, flush=True)
        (args.out / "fixed.json").write_text(json.dumps(fixed, ensure_ascii=False, indent=2), encoding="utf-8")
        if mode == "triton" and (not delta_counts["triton"] or delta_counts["fallback"]):
            raise RuntimeError(f"Triton did not execute throughout the fixed run: {delta_counts}")
        if mode == "hybrid" and (not (delta_counts["triton"] + delta_counts["native"]) or delta_counts["fallback"]):
            raise RuntimeError(f"Hybrid did not execute throughout the fixed run: {delta_counts}")
        if mode in ("bucket", "padded") and (not delta_counts["batched_conv"] or delta_counts["fallback"]):
            raise RuntimeError(f"PyTorch optimized path did not execute throughout the fixed run: {delta_counts}")

    if args.strict_token_match and "triton" in fixed:
        assert fixed["triton"]["match"]["same_tokens"] == len(items)
    if args.only_fixed:
        return

    if not args.skip_encoder:
        if encoder is None:
            encoder = measure_encoder()
        if auto_select:
            b16 = [row for row in encoder if row["batch"] == 16]
            candidates = {
                mode: median(median(run["wall_ms"] for run in row["modes"][mode]) for row in b16)
                for mode in modes[1:]
                if fixed[mode]["match"]["same_tokens"] == len(items)
                and all(row["diff_vs_native"][mode]["exact"] for row in encoder)
            }
            if not candidates:
                raise RuntimeError("No candidate passed fixed-token and real Encoder exactness")
            winner = min(candidates, key=candidates.get)
            continuous_modes = ("native", winner)
            selection = {"criterion": "smallest median real B16 Encoder wall time among exact candidates",
                         "candidate_median_ms": candidates, "selected": winner}
            (args.out / "continuous_selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
            print("CONTINUOUS_SELECTION", selection, flush=True)

    runs = []
    first_native = None
    for pair_idx in range(1, args.pairs + 1):
        order = continuous_modes if pair_idx % 2 == 1 else tuple(reversed(continuous_modes))
        for mode in order:
            llm.apply_model(partial(set_fsmn_mode, mode=mode))
            llm.generate(payloads[: min(16, len(payloads))], params, use_tqdm=False)
            before_counts = llm.apply_model(collect_fsmn_exec_counts)[0]
            start = time.perf_counter()
            outputs = llm.generate(payloads, params, use_tqdm=False)
            elapsed = time.perf_counter() - start
            after_counts = llm.apply_model(collect_fsmn_exec_counts)[0]
            delta_counts = {k: after_counts[k] - before_counts.get(k, 0) for k in after_counts}
            rows, metrics = accuracy(items, outputs)
            if first_native is None and mode == "native":
                first_native = rows
            row = {
                "pair": pair_idx,
                "mode": mode,
                "seconds": elapsed,
                "rtfx": total_audio / elapsed,
                "requests": rows,
                "summary": metrics,
                "fsmn_exec_counts": delta_counts,
                "first_native_match": compare_outputs(rows, first_native) if first_native else None,
                "fixed_native_match": compare_outputs(rows, fixed["native"]["requests"]) if "native" in fixed else None,
            }
            runs.append(row)
            print("CONTINUOUS", pair_idx, mode, round(elapsed, 3), round(row["rtfx"], 2), metrics, flush=True)
            (args.out / "continuous.json").write_text(json.dumps(runs, ensure_ascii=False, indent=2), encoding="utf-8")
            if mode != "native":
                executed = (delta_counts["triton"] + delta_counts["native"] if mode == "hybrid" else
                            delta_counts["triton"] if mode == "triton" else delta_counts["batched_conv"])
                if not executed or delta_counts["fallback"]:
                    raise RuntimeError(f"{mode} path did not execute throughout the continuous run: {delta_counts}")
            if args.strict_token_match and mode == "triton":
                assert row["first_native_match"]["same_tokens"] == len(items)

if __name__ == "__main__":
    main()
