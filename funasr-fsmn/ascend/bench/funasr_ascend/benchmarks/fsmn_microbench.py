"""N03/N04 standalone FSMN correctness, isolation, microbench, and NPU profiler.

Works on Ascend NPU, CUDA GPU, or CPU:
- N03 (before Triton-Ascend): run with `--modes native,bucket,padded` to establish
  PyTorch baselines (A1/A3/A4) and capture a torch_npu.profiler trace.
- N04 (Triton-Ascend): run with `--modes native,bucket,padded,triton_persistent,triton_grid`
  and `--sweep` to calibrate UB-safe tile shapes on Ascend 910B.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Callable

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kernels"))

from device_utils import (  # noqa: E402
    device_info,
    disable_tf32_if_cuda,
    make_event,
    make_profiler,
    max_memory_allocated,
    memory_allocated,
    reset_peak_memory_stats,
    resolve_device,
    synchronize,
)
from funasr_fsmn_npu import (  # noqa: E402
    HAS_TRITON,
    bucket_fsmn,
    make_bucket_plan,
    make_tile_plan,
    native_fsmn,
    supported,
    triton_fsmn,
    validate_config,
)

SHAPES: dict[str, list[int]] = {
    "b1_short": [50],
    "b2_mixed": [50, 150],
    "b4_mixed": [32, 64, 128, 256],
    "b8_uneven": [11, 17, 131, 83, 209, 5, 28, 411],
    "b16_uniform": [64] * 16,
    "b16_mixed": [50, 52, 53, 55, 57, 58, 60, 62, 63, 65, 67, 68, 70, 72, 73, 483],
    "b16_realistic": [70, 63, 62, 180, 240, 81, 91, 99, 107, 121, 53, 192, 87, 208, 179, 383],
    "frames4096": [256] * 16,
    "frames8192": [512] * 16,
}

# UB-conservative Ascend 910B candidate tiles (192 KB UB per AIV).
NPU_SWEEP_TILES: list[tuple[int, int]] = [
    (8, 32), (8, 64), (16, 32), (16, 64), (16, 128), (32, 32), (32, 64), (64, 64),
]


def make_value(
    lengths: list[int],
    channels: int,
    dtype: torch.dtype,
    device: torch.device,
    stride_view: bool = True,
    scale: float = 1.0,
) -> torch.Tensor:
    rows = sum(lengths)
    if stride_view:
        qkv = torch.randn(rows, 3 * channels, device=device, dtype=dtype) * scale
        return qkv[:, 2 * channels :]
    return torch.randn(rows, channels, device=device, dtype=dtype) * scale


def load_weights(model_path: Path | None, device: torch.device) -> list[torch.Tensor]:
    if model_path is None:
        torch.manual_seed(1103)
        return [
            torch.randn(512, 1, 11, device=device, dtype=torch.bfloat16) * 0.1,
            torch.randn(512, 1, 11, device=device, dtype=torch.bfloat16) * 0.1,
        ]
    from safetensors import safe_open

    with safe_open(model_path, framework="pt", device="cpu") as f:
        keys = [k for k in f.keys() if "fsmn_block.weight" in k]
        assert keys, f"No fsmn_block.weight found in {model_path}"
        return [f.get_tensor(k).to(device) for k in (keys[0], keys[len(keys) // 2])]


def diff_stats(a: torch.Tensor, b: torch.Tensor) -> dict[str, float | bool]:
    if a.numel() == 0:
        return {"max_abs": 0.0, "mean_abs": 0.0, "rmse": 0.0, "exact_fraction": 1.0, "exact": True}
    delta = (a.float() - b.float()).abs()
    return {
        "max_abs": float(delta.max().item()),
        "mean_abs": float(delta.mean().item()),
        "rmse": float(delta.square().mean().sqrt().item()),
        "exact_fraction": float((a == b).sum().item() / a.numel()),
        "exact": bool(torch.equal(a, b)),
    }


def run_correctness(
    weights: list[torch.Tensor],
    device: torch.device,
    modes: list[str],
    block_t: int,
    block_d: int,
    quick: bool = False,
) -> list[dict]:
    cases = [
        ([], 512, 11, 5, True, 1.0),
        ([0, 0], 512, 11, 5, True, 1.0),
        ([1, 1], 512, 11, 5, True, 1.0),
        ([0, 1, 0, 2, 0], 512, 11, 5, True, 1.0),
        ([5, 10, 11, 12, 17], 512, 11, 5, False, 1.0),
        ([50, 150], 512, 11, 5, True, 1.0),
        ([100, 100], 512, 11, 5, True, 1.0),
        ([150, 50], 512, 11, 5, True, 1.0),
        ([79, 80, 81, 255, 256, 257], 512, 11, 5, True, 1.0),
        (SHAPES["b16_mixed"], 512, 11, 5, True, 1.0),
        ([1, 500, 1000], 512, 11, 7, True, 1.0),
        ([3, 7, 15, 33], 13, 5, 0, True, 1.0),
        ([12, 15, 17], 512, 11, 5, True, 8.0),
    ]

    dtypes = (torch.float32, torch.bfloat16) if device.type == "cpu" else (
        torch.float32, torch.float16, torch.bfloat16,
    )
    if quick:
        dtypes = (torch.bfloat16,)
        cases = [case for case in cases if case[1] == 512 and case[3] == 5]
    records: list[dict] = []
    for dtype in dtypes:
        rtol, atol_base = {
            torch.float32: (1e-4, 2e-5),
            torch.float16: (3e-3, 3e-3),
            torch.bfloat16: (1.5e-2, 1.5e-2),
        }[dtype]
        for lengths, channels, kernel, left, strided, scale in cases:
            val = make_value(lengths, channels, dtype, device, strided, scale)
            if channels == 512 and kernel == 11:
                w = weights[0].to(dtype)
            else:
                w = (torch.randn(channels, 1, kernel, device=device) * 0.1).to(dtype)
            ref = native_fsmn(val, w, lengths, left)
            atol = atol_base * scale
            row: dict = {
                "dtype": str(dtype),
                "lengths": lengths,
                "channels": channels,
                "kernel": kernel,
                "left": left,
                "stride": list(val.stride()),
            }
            for mode in modes:
                if mode == "native":
                    continue
                if mode == "bucket":
                    got = bucket_fsmn(val, w, left, make_bucket_plan(lengths, device, padded=False))
                elif mode == "padded":
                    got = bucket_fsmn(val, w, left, make_bucket_plan(lengths, device, padded=True))
                elif mode == "triton_persistent":
                    plan = make_tile_plan(lengths, device, block_t, block_d, kernel_variant="persistent")
                    got = triton_fsmn(val, w, left, plan)
                elif mode == "triton_grid":
                    plan = make_tile_plan(lengths, device, block_t, block_d, kernel_variant="grid")
                    got = triton_fsmn(val, w, left, plan)
                else:
                    raise ValueError(f"Unknown mode: {mode}")
                torch.testing.assert_close(got, ref, atol=atol, rtol=rtol)
                assert torch.isfinite(got).all().item()
                row[mode] = diff_stats(got, ref)
            records.append(row)

    # Mandatory boundary & sample isolation checks:
    # 1) Hand-calculated 2-sample isolation ([1, 1] with ones weights -> output = 2 * value)
    # 2) Neighbor perturbation on [50, 2, 483]
    # 3) Same total frames T=200, different split ([50, 150] vs [100, 100])
    for mode in modes:
        if mode == "native":
            continue

        def _exec(v_in: torch.Tensor, w_in: torch.Tensor, lens: list[int]) -> torch.Tensor:
            if mode == "bucket":
                return bucket_fsmn(v_in, w_in, 5, make_bucket_plan(lens, device, padded=False))
            if mode == "padded":
                return bucket_fsmn(v_in, w_in, 5, make_bucket_plan(lens, device, padded=True))
            variant = "persistent" if mode == "triton_persistent" else "grid"
            return triton_fsmn(v_in, w_in, 5, make_tile_plan(lens, device, block_t, block_d, kernel_variant=variant))

        channels = 512 if quick else 1
        v2 = torch.tensor([[1.0], [100.0]], device=device, dtype=torch.bfloat16).expand(2, channels).contiguous()
        w2 = torch.ones(channels, 1, 11, device=device, dtype=torch.bfloat16)
        assert torch.equal(_exec(v2, w2, [1, 1]), v2 * 2), f"{mode} failed hand-calc isolation"

        v_iso = make_value([50, 2, 483], 512, torch.bfloat16, device)
        w_iso = weights[1].bfloat16()
        mid_before = _exec(v_iso, w_iso, [50, 2, 483])[50:52].clone()
        v_iso[:50] += 20.0
        v_iso[52:] -= 20.0
        mid_after = _exec(v_iso, w_iso, [50, 2, 483])[50:52]
        assert torch.equal(mid_before, mid_after), f"{mode} leaked across sample boundary"

        v_same_t = make_value([200], 512, torch.bfloat16, device)
        out_50_150 = _exec(v_same_t, w_iso, [50, 150])
        out_100_100 = _exec(v_same_t, w_iso, [100, 100])
        ref_50_150 = native_fsmn(v_same_t, w_iso, [50, 150], 5)
        ref_100_100 = native_fsmn(v_same_t, w_iso, [100, 100], 5)
        torch.testing.assert_close(out_50_150, ref_50_150, atol=1.5e-2, rtol=1.5e-2)
        torch.testing.assert_close(out_100_100, ref_100_100, atol=1.5e-2, rtol=1.5e-2)
        assert not torch.equal(out_50_150[48:52], out_100_100[48:52]), (
            f"{mode} did not respect changed boundary between [50,150] and [100,100]"
        )

    # Geometry/layout/config validation assertions
    if device.type in ("npu", "cuda"):
        conv = torch.nn.Conv1d(4, 4, 3, groups=4, bias=False, device=device, dtype=torch.bfloat16)
        pad = torch.nn.ConstantPad1d((1, 1), 0)
        x_ok = torch.ones(3, 4, dtype=torch.bfloat16, device=device)
        assert supported(x_ok, conv, pad)
        assert not supported(x_ok, conv, torch.nn.ReflectionPad1d(1))
        assert not supported(x_ok, torch.nn.Identity(), pad)
        assert not supported(x_ok.cpu(), conv, pad)
    for bad in ((0, 64, "persistent"), (16, 63, "persistent"), (16, 64, "bad_variant")):
        try:
            validate_config(*bad)
        except ValueError:
            continue
        raise AssertionError(f"Accepted invalid config: {bad}")
    return records


def measure_fn(
    fn: Callable[[], torch.Tensor],
    device: torch.device,
    warmup: int = 10,
    iterations: int = 30,
    rounds: int = 5,
) -> dict[str, object]:
    for _ in range(warmup):
        fn()
    synchronize(device)

    wall_ms: list[float] = []
    event_ms: list[float] = []
    for _ in range(rounds):
        ev_start = make_event(device)
        ev_end = make_event(device)
        t0 = time.perf_counter()
        if ev_start is not None:
            ev_start.record()
        for _ in range(iterations):
            fn()
        if ev_end is not None:
            ev_end.record()
            ev_end.synchronize()
            event_ms.append(float(ev_start.elapsed_time(ev_end)) / iterations)
        else:
            synchronize(device)
        wall_ms.append((time.perf_counter() - t0) * 1000.0 / iterations)

    synchronize(device)
    before_mem = memory_allocated(device)
    reset_peak_memory_stats(device)
    _ = fn()
    synchronize(device)
    peak_delta = max_memory_allocated(device) - before_mem

    result: dict[str, object] = {
        "wall_ms": wall_ms,
        "wall_median_ms": statistics.median(wall_ms),
        "peak_temp_bytes": peak_delta,
    }
    if event_ms:
        result["event_ms"] = event_ms
        result["event_median_ms"] = statistics.median(event_ms)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Ascend/CUDA/CPU FSMN correctness and microbenchmark")
    parser.add_argument("--model", type=Path, default=None, help="Path to model.safetensors (optional)")
    parser.add_argument("--out", type=Path, required=True, help="Output directory (must not exist)")
    parser.add_argument("--device", default="auto", help="auto | npu:0 | cuda:0 | cpu")
    parser.add_argument(
        "--modes",
        default="native,bucket,padded",
        help="Comma-separated: native,bucket,padded,triton_persistent,triton_grid",
    )
    parser.add_argument("--block-t", type=int, default=16)
    parser.add_argument("--block-d", type=int, default=64)
    parser.add_argument("--sweep", action="store_true", help="Run UB-safe tile sweep for Triton modes")
    parser.add_argument("--profile-shape", default="", help="Optional shape name to profile (e.g. b16_mixed)")
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--shapes", default=",".join(SHAPES), help="Comma-separated shapes to benchmark")
    parser.add_argument("--quick", action="store_true", help="BF16 model geometry only; run full matrix before final claims")
    parser.add_argument("--correctness-only", action="store_true")
    args = parser.parse_args()

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    shape_names = args.shapes.split(",")
    if not shape_names or any(shape not in SHAPES for shape in shape_names):
        parser.error(f"--shapes must select from {', '.join(SHAPES)}")
    if not modes or modes[0] != "native" or len(set(modes)) != len(modes):
        parser.error("--modes must start with native and contain unique modes")
    if any(m.startswith("triton_") for m in modes) and not HAS_TRITON:
        raise RuntimeError("Triton modes requested, but triton / triton-ascend is not installed")

    device = resolve_device(args.device)
    disable_tf32_if_cuda(device)
    args.out.mkdir(parents=True, exist_ok=False)

    torch.manual_seed(1103)
    weights = load_weights(args.model, device)
    meta = {
        "device": device_info(device),
        "modes": modes,
        "block_t": args.block_t,
        "block_d": args.block_d,
        "model": str(args.model) if args.model else "synthetic",
        "quick": args.quick,
        "shapes": shape_names,
    }
    (args.out / "env.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("ENV", json.dumps(meta, ensure_ascii=False), flush=True)

    with torch.inference_mode():
        corr = run_correctness(weights, device, modes, args.block_t, args.block_d, quick=args.quick)
        (args.out / "correctness.json").write_text(json.dumps(corr, indent=2), encoding="utf-8")
        print(f"CORRECTNESS PASS: {len(corr)} matrix cases + boundary/isolation checks", flush=True)
        if args.correctness_only:
            return

        w_bf16 = weights[0].bfloat16()
        bench: dict[str, dict] = {}
        for shape_name in shape_names:
            lengths = SHAPES[shape_name]
            val = make_value(lengths, 512, torch.bfloat16, device)
            ref = native_fsmn(val, w_bf16, lengths, 5)
            row: dict[str, object] = {"lengths": lengths, "total_frames": sum(lengths), "modes": {}}

            for mode in modes:
                if mode == "native":
                    fn = lambda: native_fsmn(val, w_bf16, lengths, 5)
                elif mode == "bucket":
                    plan = make_bucket_plan(lengths, device, padded=False)
                    fn = lambda p=plan: bucket_fsmn(val, w_bf16, 5, p)
                elif mode == "padded":
                    plan = make_bucket_plan(lengths, device, padded=True)
                    fn = lambda p=plan: bucket_fsmn(val, w_bf16, 5, p)
                elif mode == "triton_persistent":
                    plan = make_tile_plan(lengths, device, args.block_t, args.block_d, kernel_variant="persistent")
                    fn = lambda p=plan: triton_fsmn(val, w_bf16, 5, p)
                elif mode == "triton_grid":
                    plan = make_tile_plan(lengths, device, args.block_t, args.block_d, kernel_variant="grid")
                    fn = lambda p=plan: triton_fsmn(val, w_bf16, 5, p)
                else:
                    raise ValueError(f"Unknown mode: {mode}")

                actual = fn()
                torch.testing.assert_close(actual, ref, atol=1.5e-2, rtol=1.5e-2)
                stats = measure_fn(fn, device, iterations=args.iterations)
                stats["diff_vs_native"] = diff_stats(actual, ref)
                row["modes"][mode] = stats

            if any(m.startswith("triton_") for m in modes):
                variant = "persistent" if "triton_persistent" in modes else "grid"
                row["tile_plan_ms"] = measure_fn(
                    lambda: make_tile_plan(lengths, device, args.block_t, args.block_d, kernel_variant=variant).records,
                    device, warmup=5, iterations=10, rounds=5,
                )

            if args.sweep and any(m.startswith("triton_") for m in modes):
                row["sweep_output_preallocated"] = True
                sweep_res: dict[str, object] = {}
                out_buf = torch.empty(val.shape, dtype=val.dtype, device=device)
                for variant in ("persistent", "grid"):
                    if f"triton_{variant}" not in modes:
                        continue
                    for bt, bd in NPU_SWEEP_TILES:
                        key = f"{variant}_{bt}x{bd}"
                        try:
                            plan = make_tile_plan(lengths, device, bt, bd, kernel_variant=variant)
                            actual = triton_fsmn(val, w_bf16, 5, plan, out=out_buf)
                            torch.testing.assert_close(actual, ref, atol=1.5e-2, rtol=1.5e-2)
                            sweep_res[key] = measure_fn(
                                lambda p=plan: triton_fsmn(val, w_bf16, 5, p, out=out_buf),
                                device, warmup=6, iterations=20, rounds=5,
                            )
                        except Exception as exc:  # noqa: BLE001
                            sweep_res[key] = {"error": repr(exc)}
                row["sweep"] = sweep_res

            bench[shape_name] = row
            summary_line = {
                m: round(row["modes"][m].get("event_median_ms", row["modes"][m]["wall_median_ms"]), 4)
                for m in modes
            }
            print(f"BENCH {shape_name} (T={sum(lengths)}): {summary_line} ms", flush=True)
            (args.out / "microbench.json").write_text(json.dumps(bench, indent=2), encoding="utf-8")

        if args.profile_shape:
            assert args.profile_shape in SHAPES, f"Unknown --profile-shape {args.profile_shape}"
            lengths = SHAPES[args.profile_shape]
            val = make_value(lengths, 512, torch.bfloat16, device)
            for mode in modes:
                prof_dir = args.out / f"profile_{args.profile_shape}_{mode}"
                if mode == "native":
                    fn = lambda: native_fsmn(val, w_bf16, lengths, 5)
                elif mode == "bucket":
                    plan = make_bucket_plan(lengths, device, padded=False)
                    fn = lambda p=plan: bucket_fsmn(val, w_bf16, 5, p)
                elif mode == "padded":
                    plan = make_bucket_plan(lengths, device, padded=True)
                    fn = lambda p=plan: bucket_fsmn(val, w_bf16, 5, p)
                else:
                    variant = "persistent" if mode == "triton_persistent" else "grid"
                    plan = make_tile_plan(lengths, device, args.block_t, args.block_d, kernel_variant=variant)
                    out_buf = torch.empty(val.shape, dtype=val.dtype, device=device)
                    fn = lambda p=plan, o=out_buf: triton_fsmn(val, w_bf16, 5, p, out=o)
                with make_profiler(device, prof_dir, wait=1, warmup=2, active=3) as prof:
                    for _ in range(6):
                        fn()
                        synchronize(device)
                        if prof is not None:
                            prof.step()
                print(f"PROFILED {args.profile_shape}/{mode} -> {prof_dir}", flush=True)


if __name__ == "__main__":
    main()
