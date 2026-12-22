"""N00 Ascend 910B smoke checks: device, BF16 Conv1d, FIA TND, Triton-Ascend, and profiler.

Run this within the first 10 minutes on any newly rented 910B instance before
committing to N01~N06. All checks are self-contained and report JSON results.
"""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
import traceback
from typing import Any, Callable

import torch
import torch.nn.functional as F


def _run_check(name: str, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    try:
        detail = fn()
        print(f"[PASS] {name}: {json.dumps(detail, ensure_ascii=False)}", flush=True)
        return {"status": "pass", "detail": detail}
    except Exception as exc:  # noqa: BLE001
        tb = traceback.format_exc(limit=8)
        print(f"[FAIL] {name}: {exc!r}", flush=True)
        return {"status": "fail", "error": repr(exc), "traceback": tb}


def check_npu_device() -> dict[str, Any]:
    import torch_npu  # noqa: F401

    assert torch.npu.is_available(), "torch.npu.is_available() is False"
    torch.npu.set_device(0)
    count = torch.npu.device_count()
    name = torch.npu.get_device_name(0)
    free_b, total_b = torch.npu.mem_get_info(0)
    return {
        "torch": torch.__version__,
        "torch_npu": getattr(torch_npu, "__version__", "unknown"),
        "arch": platform.machine(),
        "device_count": count,
        "device_name": name,
        "mem_free_gib": round(free_b / (1024**3), 2),
        "mem_total_gib": round(total_b / (1024**3), 2),
    }


def check_bf16_depthwise_conv1d() -> dict[str, Any]:
    """Verify BF16 depthwise Conv1d for contiguous and non-contiguous QKV value slices."""
    device = torch.device("npu:0")
    torch.manual_seed(1103)
    channels, kernel, left, right = 512, 11, 5, 5
    w_cpu = torch.randn(channels, 1, kernel, dtype=torch.bfloat16)
    w_npu = w_cpu.to(device)

    # 1) Contiguous batched input
    x_batched = torch.randn(16, channels, 128, device=device, dtype=torch.bfloat16)
    y_batched = F.conv1d(x_batched, w_npu, padding=left, groups=channels)
    torch.npu.synchronize()
    assert y_batched.shape == (16, channels, 128)
    assert y_batched.dtype == torch.bfloat16
    assert torch.isfinite(y_batched).all().item()

    # 2) Non-contiguous QKV value slice: shape [T, 512], stride (1536, 1)
    qkv_cpu = torch.randn(73, 3 * channels, dtype=torch.bfloat16)
    v_cpu = qkv_cpu[:, 2 * channels :]
    v_npu = qkv_cpu.to(device)[:, 2 * channels :]
    assert v_npu.stride() == (3 * channels, 1)

    y_cpu = F.conv1d(F.pad(v_cpu.float().transpose(0, 1).unsqueeze(0), (left, right)),
                     w_cpu.float(), groups=channels).transpose(1, 2)[0].to(torch.bfloat16) + v_cpu
    y_npu = F.conv1d(F.pad(v_npu.transpose(0, 1).unsqueeze(0), (left, right)),
                     w_npu, groups=channels).transpose(1, 2)[0] + v_npu
    torch.npu.synchronize()
    assert torch.isfinite(y_npu).all().item()

    delta = (y_npu.cpu().float() - y_cpu.float()).abs()
    import torch_npu
    get_format = getattr(torch_npu, "get_npu_format", None)
    if get_format is None:
        get_format = getattr(torch.ops.npu, "get_npu_format", None)
    formats = {}
    if get_format is not None:
        for name, tensor in (("value", v_npu), ("weight", w_npu), ("output", y_npu)):
            try:
                formats[name] = int(get_format(tensor))
            except (RuntimeError, TypeError, NotImplementedError) as exc:
                formats[name] = repr(exc)
    return {
        "batched_shape": list(y_batched.shape),
        "qkv_slice_stride": list(v_npu.stride()),
        "vs_cpu_fp32_max_abs": round(delta.max().item(), 6),
        "vs_cpu_fp32_mean_abs": round(delta.mean().item(), 6),
        "storage_formats": formats,
    }


def _check_fia_tnd_geometry(num_heads: int, head_dim: int) -> dict[str, Any]:
    """Verify torch_npu.npu_fused_infer_attention_score TND layout and sample isolation."""
    import torch_npu

    device = torch.device("npu:0")
    torch.manual_seed(42)
    # Two samples with lengths [50, 150] -> cumulative ends [50, 200]
    l0, l1 = 50, 150
    total_t = l0 + l1
    scale = head_dim ** -0.5

    q = torch.randn(total_t, num_heads, head_dim, device=device, dtype=torch.bfloat16)
    k = torch.randn(total_t, num_heads, head_dim, device=device, dtype=torch.bfloat16)
    v = torch.randn(total_t, num_heads, head_dim, device=device, dtype=torch.bfloat16)

    # Match AscendMMEncoderAttention._run_vit_fia at v0.34.0rc1.
    attempts = [("list_int", [l0, total_t])]
    working_mode = None
    out_a = None
    errors: dict[str, str] = {}
    for label, seq_arg in attempts:
        try:
            res = torch_npu.npu_fused_infer_attention_score(
                q, k, v,
                num_heads=num_heads,
                num_key_value_heads=num_heads,
                input_layout="TND",
                block_size=128,
                scale=scale,
                actual_seq_lengths=seq_arg,
                actual_seq_lengths_kv=seq_arg,
                sparse_mode=0,
                pre_tokens=2147483647,
                next_tokens=2147483647,
            )
            out_a = res[0] if isinstance(res, (tuple, list)) else res
            torch.npu.synchronize()
            working_mode = (label, seq_arg)
            break
        except Exception as exc:  # noqa: BLE001
            errors[label] = repr(exc)

    if working_mode is None or out_a is None:
        raise RuntimeError(f"FIA TND failed for all seq_len variants: {errors}")

    # Isolation test: perturb sample 1 massively and confirm sample 0 output is unchanged.
    k_mod, v_mod = k.clone(), v.clone()
    k_mod[l0:] += 25.0
    v_mod[l0:] -= 25.0
    res_b = torch_npu.npu_fused_infer_attention_score(
        q, k_mod, v_mod,
        num_heads=num_heads,
        num_key_value_heads=num_heads,
        input_layout="TND",
        block_size=128,
        scale=scale,
        actual_seq_lengths=working_mode[1],
        actual_seq_lengths_kv=working_mode[1],
        sparse_mode=0,
        pre_tokens=2147483647,
        next_tokens=2147483647,
    )
    out_b = res_b[0] if isinstance(res_b, (tuple, list)) else res_b
    torch.npu.synchronize()
    iso_max_diff = (out_a[:l0].float() - out_b[:l0].float()).abs().max().item()
    assert iso_max_diff == 0.0, f"Sample isolation violated in FIA TND: max_diff={iso_max_diff}"

    # Verify against eager PyTorch attention on sample 0.
    q0 = q[:l0].cpu().float().transpose(0, 1)  # [H, L0, D]
    k0 = k[:l0].cpu().float().transpose(0, 1)
    v0 = v[:l0].cpu().float().transpose(0, 1)
    ref0 = F.scaled_dot_product_attention(q0, k0, v0, scale=scale).transpose(0, 1)
    vs_ref = (out_a[:l0].cpu().float() - ref0).abs().max().item()
    torch.testing.assert_close(out_a[:l0].cpu().float(), ref0, atol=0.03, rtol=0.03)
    return {
        "working_seq_len_mode": working_mode[0],
        "out_shape": list(out_a.shape),
        "sample0_isolation_max_diff": iso_max_diff,
        "vs_sdpa_ref_max_abs": round(vs_ref, 6),
        "skipped_errors": errors,
    }


def check_fia_tnd_isolation() -> dict[str, Any]:
    # Pinned model SANM 512/4 and Adaptor 1024/8 both have head size 128.
    return {"sanm_4x128": _check_fia_tnd_geometry(4, 128),
            "adaptor_8x128": _check_fia_tnd_geometry(8, 128)}


def check_triton_ascend() -> dict[str, Any]:
    """Compile and execute a minimal Triton-Ascend vector kernel and query AIV cores."""
    import triton
    import triton.language as tl
    import triton.runtime.driver as driver

    props: dict[str, Any] = {}
    try:
        props = dict(driver.active.utils.get_device_properties(torch.npu.current_device()))
    except Exception as exc:  # noqa: BLE001
        props = {"error": repr(exc)}

    @triton.jit
    def _add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        y = tl.load(y_ptr + offs, mask=mask, other=0.0)
        tl.store(out_ptr + offs, x + y, mask=mask)

    device = torch.device("npu:0")
    n = 4096
    x = torch.randn(n, device=device, dtype=torch.bfloat16)
    y = torch.randn(n, device=device, dtype=torch.bfloat16)
    out = torch.empty_like(x)
    _add_kernel[(triton.cdiv(n, 256),)](x, y, out, n, BLOCK=256)
    torch.npu.synchronize()
    max_diff = (out.float() - (x + y).float()).abs().max().item()
    assert max_diff <= 1e-2, f"Unexpected Triton add diff: {max_diff}"
    return {
        "triton_version": getattr(triton, "__version__", "unknown"),
        "device_properties": props,
        "add_max_diff": max_diff,
    }


def check_npu_profiler(prof_dir: Path) -> dict[str, Any]:
    """Verify torch_npu.profiler Level1 capture works inside this container."""
    import torch_npu

    prof_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("npu:0")
    x = torch.randn(16, 512, 128, device=device, dtype=torch.bfloat16)
    w = torch.randn(512, 1, 11, device=device, dtype=torch.bfloat16)

    exp_cfg = torch_npu.profiler._ExperimentalConfig(
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        l2_cache=False,
        data_simplification=True,
    )
    with torch_npu.profiler.profile(
        activities=[
            torch_npu.profiler.ProfilerActivity.CPU,
            torch_npu.profiler.ProfilerActivity.NPU,
        ],
        schedule=torch_npu.profiler.schedule(wait=1, warmup=1, active=2, repeat=1),
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(prof_dir)),
        record_shapes=True,
        profile_memory=False,
        with_stack=False,
        experimental_config=exp_cfg,
    ) as prof:
        for _ in range(4):
            _ = F.conv1d(x, w, padding=5, groups=512)
            torch.npu.synchronize()
            prof.step()

    generated = sorted(str(p.relative_to(prof_dir)) for p in prof_dir.rglob("*") if p.is_file())
    if not generated:
        raise RuntimeError("Profiler did not produce files")
    return {
        "prof_dir": str(prof_dir),
        "file_count": len(generated),
        "sample_files": generated[:10],
    }


def check_vllm_ascend_imports() -> dict[str, Any]:
    """Inspect vLLM, vllm-ascend, FunASR model class, and Ascend MMEncoderAttention."""
    import inspect
    import vllm
    import vllm_ascend
    from vllm.model_executor.models import funasr as funasr_mod
    from vllm_ascend.ops import mm_encoder_attention as ascend_mm

    has_encoder_graph_proto = hasattr(funasr_mod, "SupportsEncoderCudaGraph")
    return {
        "vllm_version": getattr(vllm, "__version__", "unknown"),
        "vllm_ascend_version": getattr(vllm_ascend, "__version__", "unknown"),
        "funasr_file": inspect.getsourcefile(funasr_mod),
        "ascend_mm_attention_file": inspect.getsourcefile(ascend_mm),
        "funasr_has_encoder_graph_proto": has_encoder_graph_proto,
    }


def check_audio_deps() -> dict[str, Any]:
    import soundfile
    import safetensors
    import torchaudio
    from torchaudio.compliance import kaldi
    from vllm.transformers_utils.processors.funasr import FunASRFeatureExtractor

    samples = torch.zeros((1, 16000), dtype=torch.float32)
    features = kaldi.fbank(samples, num_mel_bins=80, sample_frequency=16000.0)
    assert features.ndim == 2 and features.shape[-1] == 80
    assert torch.isfinite(features).all().item()
    return {"soundfile": soundfile.__version__, "safetensors": safetensors.__version__,
            "torchaudio": torchaudio.__version__, "fbank_shape": list(features.shape),
            "processor": FunASRFeatureExtractor.__name__}


def main() -> None:
    parser = argparse.ArgumentParser(description="N00 Ascend 910B environment and operator smoke test")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prof-dir", type=Path, default=Path("results/funasr_ascend/n00_prof_smoke"))
    parser.add_argument("--skip-triton", action="store_true", help="Defer Triton JIT until after N03")
    parser.add_argument("--skip-profiler", action="store_true", help="Defer profiler until N03")
    args = parser.parse_args()

    results = {
        "npu_device": _run_check("npu_device", check_npu_device),
        "bf16_depthwise_conv1d": _run_check("bf16_depthwise_conv1d", check_bf16_depthwise_conv1d),
        "fia_tnd_isolation": _run_check("fia_tnd_isolation", check_fia_tnd_isolation),
        "vllm_ascend_imports": _run_check("vllm_ascend_imports", check_vllm_ascend_imports),
        "audio_dependencies": _run_check("audio_dependencies", check_audio_deps),
    }
    if not args.skip_triton:
        results["triton_ascend"] = _run_check("triton_ascend", check_triton_ascend)
    if not args.skip_profiler:
        results["npu_profiler"] = _run_check("npu_profiler", lambda: check_npu_profiler(args.prof_dir))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    passed = sum(1 for item in results.values() if item["status"] == "pass")
    print(f"\nSummary: {passed}/{len(results)} checks passed -> {args.out}", flush=True)
    # Core failures block even the native path. FIA is a separate Packed gate.
    if any(results[key]["status"] != "pass" for key in ("npu_device", "bf16_depthwise_conv1d", "vllm_ascend_imports", "audio_dependencies")):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
