"""Thin device abstraction for Ascend NPU, CUDA GPU, and CPU testing.

Keeps benchmark, correctness, and kernel integration code free of hard-coded
`.cuda()` / `torch.cuda.*` calls while preserving exact per-backend semantics.
"""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch

try:
    import torch_npu  # noqa: F401
    HAS_TORCH_NPU = True
except ImportError:
    HAS_TORCH_NPU = False


def resolve_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        dev = torch.device(requested)
        if dev.type == "npu":
            assert HAS_TORCH_NPU and torch.npu.is_available(), "NPU requested but torch_npu unavailable"
        elif dev.type == "cuda":
            assert torch.cuda.is_available(), "CUDA requested but torch.cuda unavailable"
        return dev
    if HAS_TORCH_NPU and hasattr(torch, "npu") and torch.npu.is_available():
        return torch.device("npu:0")
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def is_accelerator(tensor_or_device: torch.Tensor | torch.device) -> bool:
    dev = tensor_or_device.device if isinstance(tensor_or_device, torch.Tensor) else tensor_or_device
    return dev.type in ("npu", "cuda")


def synchronize(device: torch.device | str | None = None) -> None:
    dev_type = _device_type(device)
    if dev_type == "npu":
        torch.npu.synchronize()
    elif dev_type == "cuda":
        torch.cuda.synchronize()


def make_event(device: torch.device | str | None = None):
    dev_type = _device_type(device)
    if dev_type == "npu":
        return torch.npu.Event(enable_timing=True)
    if dev_type == "cuda":
        return torch.cuda.Event(enable_timing=True)
    return None


def memory_allocated(device: torch.device | str | None = None) -> int:
    dev_type = _device_type(device)
    if dev_type == "npu":
        return int(torch.npu.memory_allocated())
    if dev_type == "cuda":
        return int(torch.cuda.memory_allocated())
    return 0


def reset_peak_memory_stats(device: torch.device | str | None = None) -> None:
    dev_type = _device_type(device)
    if dev_type == "npu":
        torch.npu.reset_peak_memory_stats()
    elif dev_type == "cuda":
        torch.cuda.reset_peak_memory_stats()


def max_memory_allocated(device: torch.device | str | None = None) -> int:
    dev_type = _device_type(device)
    if dev_type == "npu":
        return int(torch.npu.max_memory_allocated())
    if dev_type == "cuda":
        return int(torch.cuda.max_memory_allocated())
    return 0


def disable_tf32_if_cuda(device: torch.device | str | None = None) -> None:
    if _device_type(device) == "cuda":
        torch.backends.cudnn.allow_tf32 = False


def get_npu_vectorcore_count(default: int = 40) -> int:
    """Query physical AIV (Vector Core) count via triton.runtime.driver."""
    try:
        import triton.runtime.driver as driver

        props = driver.active.utils.get_device_properties(torch.npu.current_device())
        count = int(props.get("num_vectorcore", 0))
        if count > 0:
            return count
    except Exception:  # noqa: BLE001
        pass
    return default


def device_info(device: torch.device) -> dict[str, Any]:
    info: dict[str, Any] = {"device": str(device), "type": device.type, "torch": torch.__version__}
    if device.type == "npu":
        import torch_npu

        free_b, total_b = torch.npu.mem_get_info(device.index or 0)
        info.update({
            "torch_npu": getattr(torch_npu, "__version__", "unknown"),
            "name": torch.npu.get_device_name(device.index or 0),
            "mem_free_gib": round(free_b / (1024**3), 2),
            "mem_total_gib": round(total_b / (1024**3), 2),
            "num_vectorcore": get_npu_vectorcore_count(),
        })
    elif device.type == "cuda":
        info["name"] = torch.cuda.get_device_name(device.index or 0)
    return info


def make_profiler(
    device: torch.device,
    out_dir: Path | None,
    *,
    wait: int = 1,
    warmup: int = 1,
    active: int = 3,
    level: str = "Level1",
    with_stack: bool = False,
):
    """Return a torch_npu.profiler / torch.profiler context manager or nullcontext."""
    if out_dir is None:
        return nullcontext()
    out_dir.mkdir(parents=True, exist_ok=True)
    if device.type == "npu":
        import torch_npu

        prof_level = getattr(torch_npu.profiler.ProfilerLevel, level)
        exp_cfg = torch_npu.profiler._ExperimentalConfig(
            profiler_level=prof_level,
            aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
            l2_cache=False,
            data_simplification=True,
        )
        return torch_npu.profiler.profile(
            activities=[
                torch_npu.profiler.ProfilerActivity.CPU,
                torch_npu.profiler.ProfilerActivity.NPU,
            ],
            schedule=torch_npu.profiler.schedule(wait=wait, warmup=warmup, active=active, repeat=1),
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(out_dir)),
            record_shapes=True,
            profile_memory=True,
            with_stack=with_stack,
            experimental_config=exp_cfg,
        )
    if device.type == "cuda":
        return torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            schedule=torch.profiler.schedule(wait=wait, warmup=warmup, active=active, repeat=1),
            on_trace_ready=torch.profiler.tensorboard_trace_handler(str(out_dir)),
            record_shapes=True,
            profile_memory=True,
            with_stack=with_stack,
        )
    return nullcontext()


def _device_type(device: torch.device | str | None) -> str:
    if device is None:
        if HAS_TORCH_NPU and hasattr(torch, "npu") and torch.npu.is_available():
            return "npu"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
    return torch.device(device).type
