"""Correctness tests and device/wall timings using actual FunASR weights."""
import argparse
import json
from pathlib import Path
import statistics
import time

from safetensors import safe_open
import torch
import torch.nn.functional as F

from varlen_fsmn import (bucket_fsmn, make_bucket_plan, make_tile_plan, supported,
                        triton_fsmn, validate_config)


def reference(value, weight, lengths, left):
    right = weight.shape[-1] - 1 - left
    result = torch.empty_like(value)
    offset = 0
    for length in lengths:
        if length:
            segment = value[offset:offset + length]
            padded = F.pad(segment.transpose(0, 1).unsqueeze(0), (left, right))
            convolution = F.conv1d(padded, weight, groups=value.shape[1])
            result[offset:offset + length] = convolution.transpose(1, 2)[0] + segment
        offset += length
    return result


def value_input(lengths, channels, dtype, stride_view=True, scale=1):
    rows = sum(lengths)
    if stride_view:
        data = torch.randn(rows, 3 * channels, device="cuda", dtype=dtype) * scale
        return data[:, 2 * channels:]
    return torch.randn(rows, channels, device="cuda", dtype=dtype) * scale


def diff(a, b):
    if a.numel() == 0:
        return {"max_abs": 0.0, "mean_abs": 0.0, "rmse": 0.0,
                "exact_fraction": 1.0, "exact": torch.equal(a, b)}
    delta = (a.float() - b.float()).abs()
    return {"max_abs": delta.max().item(), "mean_abs": delta.mean().item(),
            "rmse": delta.square().mean().sqrt().item(),
            "exact_fraction": (a == b).sum().item() / a.numel(),
            "exact": torch.equal(a, b)}


def correctness(weights, config):
    cases = [([], 512, 11, 5, True, 1), ([0, 0], 512, 11, 5, True, 1),
             ([1, 1], 512, 11, 5, True, 1), ([0, 1, 0, 2, 0], 512, 11, 5, True, 1),
             ([5, 10, 11, 12, 17], 512, 11, 5, False, 1),
             ([79, 80, 81, 255, 256, 257], 512, 11, 5, True, 1),
             ([50, 52, 53, 55, 57, 58, 60, 62, 63, 65, 67, 68, 70, 72, 73, 483],
              512, 11, 5, True, 1), ([1, 500, 1000], 512, 11, 7, True, 1),
             ([3, 7, 15, 33], 13, 5, 0, True, 1),
             ([12, 15, 17], 512, 11, 5, True, 8)]
    results = []
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        for lengths, channels, kernel, left, strided, scale in cases:
            value = value_input(lengths, channels, dtype, strided, scale)
            if channels == 512 and kernel == 11:
                weight = weights[0].to(dtype)
            else:
                weight = (torch.randn(channels, 1, kernel, device="cuda") * 0.1).to(dtype)
            native = reference(value, weight, lengths, left)
            plan = make_tile_plan(lengths, value.device, *config)
            got = triton_fsmn(value, weight, left, plan)
            bucket = bucket_fsmn(value, weight, left, make_bucket_plan(lengths, value.device))
            padded = bucket_fsmn(value, weight, left, make_bucket_plan(lengths, value.device, padded=True))
            rtol, atol = {torch.float32: (1e-4, 2e-5), torch.float16: (0.003, 0.003),
                          torch.bfloat16: (0.015, 0.015)}[dtype]
            atol *= scale
            torch.testing.assert_close(got, native, atol=atol, rtol=rtol)
            torch.testing.assert_close(bucket, native, atol=atol, rtol=rtol)
            torch.testing.assert_close(padded, native, atol=atol, rtol=rtol)
            assert torch.isfinite(got).all()
            results.append({"dtype": str(dtype), "lengths": lengths, "channels": channels,
                            "kernel": kernel, "left": left, "stride": list(value.stride()),
                            "triton": diff(got, native), "bucket": diff(bucket, native),
                            "padded": diff(padded, native)})

    # Hand-calculated isolation, followed by changing neighbouring frames only.
    value = torch.tensor([[1.0], [100.0]], device="cuda", dtype=torch.bfloat16)
    weight = torch.ones(1, 1, 11, device="cuda", dtype=torch.bfloat16)
    plan = make_tile_plan([1, 1], value.device, *config)
    assert torch.equal(triton_fsmn(value, weight, 5, plan), value * 2)
    lengths = [50, 2, 483]
    value = value_input(lengths, 512, torch.bfloat16)
    weight = weights[1].bfloat16()
    plan = make_tile_plan(lengths, value.device, *config)
    sample = triton_fsmn(value, weight, 5, plan)[50:52].clone()
    value[:50] += 20
    value[52:] -= 20
    assert torch.equal(sample, triton_fsmn(value, weight, 5, plan)[50:52])
    # Non-contiguous channels and weight taps, with runtime row-stride changes.
    for row_stride in (3, 5):
        x = torch.randn(55, 512 * row_stride, device="cuda", dtype=torch.bfloat16)[:, :1024:2]
        w = torch.empty(512, 1, 22, device="cuda", dtype=torch.bfloat16)[..., ::2]
        w.copy_(weights[0].bfloat16())
        plan = make_tile_plan([17, 38], x.device, *config)
        actual = triton_fsmn(x, w, 5, plan)
        expected = reference(x, w, [17, 38], 5)
        torch.testing.assert_close(actual, expected, atol=.015, rtol=.015)
        results.append({"dtype": str(x.dtype), "lengths": [17, 38], "channels": 512,
                        "kernel": 11, "left": 5, "stride": list(x.stride()),
                        "weight_stride": list(w.stride()), "triton": diff(actual, expected)})
    conv = torch.nn.Conv1d(4, 4, 3, groups=4, bias=False, device="cuda", dtype=torch.bfloat16)
    pad = torch.nn.ConstantPad1d((1, 1), 0)
    x = torch.ones(3, 4, dtype=torch.bfloat16, device="cuda")
    assert supported(x, conv, pad)
    assert not supported(x, conv, torch.nn.ReflectionPad1d(1))
    assert not supported(x, torch.nn.Identity(), pad)
    assert not supported(x[0, 0], conv, pad)
    assert not supported(x.cpu(), conv, pad)
    assert not supported(x, conv, torch.nn.ConstantPad1d(1, 1))
    for invalid in ((0, 64, 4), (32, 63, 4), (32, 64, 3), (-8, 64, 4)):
        try:
            validate_config(*invalid)
        except ValueError:
            continue
        raise AssertionError(f"Accepted invalid configuration {invalid}")
    return results


def measure(function, iterations=30, rounds=5):
    for _ in range(12):
        function()
    torch.cuda.synchronize()
    gpu, wall = [], []
    for _ in range(rounds):
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start = time.perf_counter()
        begin.record()
        for _ in range(iterations):
            function()
        end.record()
        end.synchronize()
        wall.append((time.perf_counter() - start) * 1000 / iterations)
        gpu.append(begin.elapsed_time(end) / iterations)
    return {"wall_ms": wall, "stream_ms": gpu, "wall_median_ms": statistics.median(wall),
            "stream_median_ms": statistics.median(gpu)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", nargs=3, type=int, default=(32, 64, 4))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(1103)
    torch.backends.cudnn.allow_tf32 = False
    with safe_open(args.model, framework="pt", device="cpu") as f:
        keys = [k for k in f.keys() if "fsmn_block.weight" in k]
        weights = [f.get_tensor(k).cuda() for k in (keys[0], keys[len(keys)//2])]
    with torch.inference_mode():
        tests = correctness(weights, tuple(args.config))
        (args.out / "correctness.json").write_text(json.dumps(tests, indent=2))
        print("CORRECTNESS", len(tests), "numeric cases plus isolation assertions", flush=True)


if __name__ == "__main__":
    main()
