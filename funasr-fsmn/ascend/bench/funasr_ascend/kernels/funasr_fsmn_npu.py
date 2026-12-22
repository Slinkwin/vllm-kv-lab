"""Ascend NPU packed SANM depthwise FSMN backend with A1/A3/A4 baselines and A2 draft.

Design notes for Ascend 910B (Atlas A2):
- Reuses the exact packed boundary semantics and Encoder-level TilePlan sharing
  validated in RTX 4090 V2, without touching the published CUDA version.
- Supports pure-PyTorch A1 (native), A3 (power-of-two bucket), and A4 (single
  padded batch Conv1d) out of the box on NPU/CUDA/CPU so N02~N03 never depend on
  Triton-Ascend.
- Provides two Triton-Ascend kernel drafts for N04:
  1) `persistent`: fixed grid = min(total_tiles, num_vectorcore), looping over
     tiles inside each AIV core to cut NPU core launch/scheduling overhead.
  2) `grid`: direct 2D grid (num_t_tiles, num_d_tiles) for ablation vs persistent.
- Uses conservative default tiles (BT=16, BD=64) to stay safely inside 910B's
  192 KB per-AIV Unified Buffer (UB), and avoids CUDA-only `num_warps` on NPU.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False


@dataclass
class TilePlan:
    records: torch.Tensor  # [num_tiles, 3] int32: (tile_first_frame, sample_start, sample_end)
    frames: int
    block_t: int
    block_d: int
    kernel_variant: str = "persistent"  # "persistent" | "grid"
    num_warps: int = 4  # Used only when running on CUDA; ignored on NPU.
    multibuffer: bool | None = None  # Optional Triton-Ascend compile hint.
    vectorcore_count: int | None = None


@dataclass
class Bucket:
    gather: torch.Tensor
    mask: torch.Tensor
    valid: torch.Tensor
    destination: torch.Tensor


@dataclass
class Singleton:
    start: int
    length: int


@dataclass
class BucketPlan:
    buckets: list[Bucket | Singleton]
    frames: int


def validate_config(block_t: int, block_d: int, kernel_variant: str = "persistent") -> None:
    for name, value in (("block_t", block_t), ("block_d", block_d)):
        if value <= 0 or (value & (value - 1)):
            raise ValueError(f"FSMN {name} must be a positive power of two, got {value}")
    if block_t * block_d > 4096:
        raise ValueError(f"FSMN tile {block_t}x{block_d} exceeds the initial search budget")
    if kernel_variant not in ("persistent", "grid"):
        raise ValueError(f"Unsupported FSMN kernel_variant: {kernel_variant}")


def query_vectorcore_count(device: torch.device, fallback: int = 40) -> int:
    if device.type != "npu" or not HAS_TRITON:
        return fallback
    try:
        import triton.runtime.driver as driver

        props = driver.active.utils.get_device_properties(torch.npu.current_device())
        count = int(props.get("num_vectorcore", 0))
        if count > 0:
            return count
    except Exception as exc:
        raise RuntimeError("Unable to query actual NPU vector core count") from exc
    raise RuntimeError("Triton driver returned no positive vector core count")


def make_tile_plan(
    lengths: Sequence[int],
    device: torch.device,
    block_t: int = 16,
    block_d: int = 64,
    kernel_variant: str = "persistent",
    num_warps: int = 4,
    multibuffer: bool | None = None,
) -> TilePlan:
    validate_config(block_t, block_d, kernel_variant)
    records: list[tuple[int, int, int]] = []
    start = 0
    for length in lengths:
        if length < 0:
            raise ValueError("FSMN lengths must be nonnegative")
        end = start + length
        records.extend((tile, start, end) for tile in range(start, end, block_t))
        start = end
    if start >= 2**31:
        raise ValueError("FSMN frame offsets exceed int32")
    data = torch.tensor(records, dtype=torch.int32, device=device).reshape(-1, 3)
    return TilePlan(
        records=data,
        frames=start,
        block_t=block_t,
        block_d=block_d,
        kernel_variant=kernel_variant,
        num_warps=num_warps,
        multibuffer=multibuffer,
        vectorcore_count=query_vectorcore_count(device) if kernel_variant == "persistent" else None,
    )


def adaptive_tile_plan(
    lengths: Sequence[int],
    device: torch.device,
    kernel_variant: str = "persistent",
    multibuffer: bool | None = None,
) -> TilePlan:
    """Initial UB-conservative NPU heuristic; recalibrate in N04 after real 910B sweep."""
    total_frames = sum(lengths)
    if device.type == "npu":
        # Start with UB-safe 16x64 / 32x64 on 910B (192 KB UB per AIV).
        block_t, block_d = (16, 64) if total_frames <= 512 else (32, 64)
        return make_tile_plan(
            lengths, device, block_t=block_t, block_d=block_d,
            kernel_variant=kernel_variant, multibuffer=multibuffer,
        )
    block_t, block_d, num_warps = (8, 32, 2) if total_frames <= 256 else (32, 64, 4)
    return make_tile_plan(
        lengths, device, block_t=block_t, block_d=block_d,
        kernel_variant="grid", num_warps=num_warps,
    )


def make_bucket_plan(
    lengths: Sequence[int],
    device: torch.device,
    padded: bool = False,
) -> BucketPlan:
    """Group segments into power-of-two buckets (A3) or one padded batch (A4)."""
    groups: dict[int, list[tuple[int, int]]] = {}
    start = 0
    maximum = max(lengths, default=0)
    for length in lengths:
        if length < 0:
            raise ValueError("FSMN lengths must be nonnegative")
        if length:
            extent = maximum if padded else 1 << (length - 1).bit_length()
            groups.setdefault(extent, []).append((start, length))
        start += length
    buckets: list[Bucket | Singleton] = []
    for extent, segments in groups.items():
        if len(segments) == 1:
            offset, length = segments[0]
            buckets.append(Singleton(offset, length))
            continue
        gather = np.zeros((len(segments), extent), dtype=np.int64)
        mask = np.zeros_like(gather, dtype=np.bool_)
        for row, (offset, length) in enumerate(segments):
            gather[row, :length] = np.arange(offset, offset + length)
            mask[row, :length] = True
        buckets.append(Bucket(
            torch.from_numpy(gather.ravel()).to(device),
            torch.from_numpy(mask).to(device),
            torch.from_numpy(np.flatnonzero(mask.ravel())).to(device),
            torch.from_numpy(gather[mask]).to(device),
        ))
    return BucketPlan(buckets=buckets, frames=start)


def native_fsmn(
    value: torch.Tensor,
    weight: torch.Tensor,
    lengths: Sequence[int],
    left: int,
) -> torch.Tensor:
    """A1 baseline: per-sample ConstantPad + Depthwise Conv1d + Residual."""
    right = weight.shape[-1] - 1 - left
    channels = value.shape[1]
    output = torch.empty_like(value)
    offset = 0
    for length in lengths:
        if length:
            segment = value[offset : offset + length]
            conv_in = F.pad(segment.transpose(0, 1).unsqueeze(0), (left, right))
            conv = F.conv1d(conv_in, weight, groups=channels)
            output[offset : offset + length] = conv.transpose(1, 2)[0] + segment
        offset += length
    return output


def bucket_fsmn(
    value: torch.Tensor,
    weight: torch.Tensor,
    left: int,
    plan: BucketPlan,
) -> torch.Tensor:
    """A3 (power-of-two bucket) or A4 (single padded batch) PyTorch baseline."""
    if value.shape[0] != plan.frames:
        raise ValueError("FSMN plan does not match packed frame count")
    channels = value.shape[-1]
    right = weight.shape[-1] - 1 - left
    output = torch.empty(value.shape, dtype=value.dtype, device=value.device)
    for bucket in plan.buckets:
        if isinstance(bucket, Singleton):
            segment = value[bucket.start : bucket.start + bucket.length]
            conv = F.conv1d(
                F.pad(segment.transpose(0, 1).unsqueeze(0), (left, right)),
                weight, groups=channels,
            )
            output[bucket.start : bucket.start + bucket.length] = conv.transpose(1, 2)[0] + segment
            continue
        padded = value.index_select(0, bucket.gather).view(*bucket.mask.shape, channels)
        padded = torch.where(bucket.mask.unsqueeze(-1), padded, 0)
        conv = F.conv1d(
            F.pad(padded.transpose(1, 2), (left, right)),
            weight, groups=channels,
        ).transpose(1, 2)
        valid = (conv + padded).reshape(-1, channels).index_select(0, bucket.valid)
        output.index_copy_(0, bucket.destination, valid)
    return output


if HAS_TRITON:
    @triton.jit
    def _varlen_fsmn_grid_kernel(
        v_ptr, w_ptr, records_ptr, out_ptr,
        vs0, vs1: tl.constexpr,
        ws0, ws2: tl.constexpr,
        STATIC_VS0: tl.constexpr, STATIC_WS0: tl.constexpr,
        REUSE_CENTER: tl.constexpr,
        ROUND_BEFORE_ADD: tl.constexpr,
        D: tl.constexpr, K: tl.constexpr, LEFT: tl.constexpr,
        BT: tl.constexpr, BD: tl.constexpr,
    ):
        if STATIC_VS0:
            vs0 = STATIC_VS0
        if STATIC_WS0:
            ws0 = STATIC_WS0
        tile = tl.program_id(0)
        c = tl.program_id(1) * BD + tl.arange(0, BD)
        c_mask = c < D

        first = tl.load(records_ptr + tile * 3)
        start = tl.load(records_ptr + tile * 3 + 1)
        end = tl.load(records_ptr + tile * 3 + 2)
        t = first + tl.arange(0, BT)
        out_valid = (t[:, None] < end) & c_mask[None, :]

        acc = tl.zeros((BT, BD), dtype=tl.float32)
        residual = tl.zeros((BT, BD), dtype=tl.float32)

        # Standard range(K) avoids excessive IR unrolling / UB pressure on Triton-Ascend.
        for k in range(K):
            source = t + k - LEFT
            if REUSE_CENTER and k == LEFT:
                valid = out_valid
            else:
                valid = out_valid & (source[:, None] >= start) & (source[:, None] < end)
            x = tl.load(
                v_ptr + source[:, None].to(tl.int64) * vs0 + c[None, :] * vs1,
                mask=valid, other=0.0,
            ).to(tl.float32)
            if REUSE_CENTER and k == LEFT:
                residual = x
            w = tl.load(w_ptr + c * ws0 + k * ws2, mask=c_mask, other=0.0).to(tl.float32)
            acc += x * w[None, :]

        if not REUSE_CENTER:
            residual = tl.load(
                v_ptr + t[:, None].to(tl.int64) * vs0 + c[None, :] * vs1,
                mask=out_valid, other=0.0,
            ).to(tl.float32)

        if ROUND_BEFORE_ADD:
            conv_term = acc.to(v_ptr.dtype.element_ty).to(tl.float32)
        else:
            conv_term = acc
        result = conv_term + residual
        tl.store(out_ptr + t[:, None].to(tl.int64) * D + c[None, :], result, mask=out_valid)

    @triton.jit
    def _varlen_fsmn_persistent_kernel(
        v_ptr, w_ptr, records_ptr, out_ptr,
        num_t_tiles, num_d_tiles,
        vs0, vs1: tl.constexpr,
        ws0, ws2: tl.constexpr,
        STATIC_VS0: tl.constexpr, STATIC_WS0: tl.constexpr,
        REUSE_CENTER: tl.constexpr,
        ROUND_BEFORE_ADD: tl.constexpr,
        D: tl.constexpr, K: tl.constexpr, LEFT: tl.constexpr,
        BT: tl.constexpr, BD: tl.constexpr,
    ):
        """AIV-persistent kernel: fixed grid <= num_vectorcore, strided tile loop."""
        if STATIC_VS0:
            vs0 = STATIC_VS0
        if STATIC_WS0:
            ws0 = STATIC_WS0
        pid = tl.program_id(0)
        num_cores = tl.num_programs(0)
        total_tasks = num_t_tiles * num_d_tiles

        for task_id in range(pid, total_tasks, num_cores):
            tile = task_id // num_d_tiles
            d_tile = task_id % num_d_tiles
            c = d_tile * BD + tl.arange(0, BD)
            c_mask = c < D

            first = tl.load(records_ptr + tile * 3)
            start = tl.load(records_ptr + tile * 3 + 1)
            end = tl.load(records_ptr + tile * 3 + 2)
            t = first + tl.arange(0, BT)
            out_valid = (t[:, None] < end) & c_mask[None, :]

            acc = tl.zeros((BT, BD), dtype=tl.float32)
            residual = tl.zeros((BT, BD), dtype=tl.float32)

            for k in range(K):
                source = t + k - LEFT
                if REUSE_CENTER and k == LEFT:
                    valid = out_valid
                else:
                    valid = out_valid & (source[:, None] >= start) & (source[:, None] < end)
                x = tl.load(
                    v_ptr + source[:, None].to(tl.int64) * vs0 + c[None, :] * vs1,
                    mask=valid, other=0.0,
                ).to(tl.float32)
                if REUSE_CENTER and k == LEFT:
                    residual = x
                w = tl.load(w_ptr + c * ws0 + k * ws2, mask=c_mask, other=0.0).to(tl.float32)
                acc += x * w[None, :]

            if not REUSE_CENTER:
                residual = tl.load(
                    v_ptr + t[:, None].to(tl.int64) * vs0 + c[None, :] * vs1,
                    mask=out_valid, other=0.0,
                ).to(tl.float32)

            if ROUND_BEFORE_ADD:
                conv_term = acc.to(v_ptr.dtype.element_ty).to(tl.float32)
            else:
                conv_term = acc
            result = conv_term + residual
            tl.store(out_ptr + t[:, None].to(tl.int64) * D + c[None, :], result, mask=out_valid)


def supported_geometry(conv: torch.nn.Module, padding: torch.nn.Module) -> bool:
    if not isinstance(conv, torch.nn.Conv1d) or not isinstance(padding, torch.nn.ConstantPad1d):
        return False
    return (
        conv.in_channels == conv.out_channels == conv.groups
        and conv.bias is None
        and conv.stride == (1,)
        and conv.dilation == (1,)
        and conv.padding == (0,)
        and padding.value == 0
        and len(padding.padding) == 2
        and min(padding.padding) >= 0
        and sum(padding.padding) == conv.kernel_size[0] - 1
    )


def supported_layout(value: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        value.ndim == 2
        and value.device.type in ("npu", "cuda")
        and value.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and weight.device == value.device
        and weight.dtype == value.dtype
        and weight.ndim == 3
        and weight.shape[:2] == (value.shape[1], 1)
    )


def npu_storage_format(tensor: torch.Tensor) -> int | None:
    if tensor.device.type != "npu":
        return None
    getter = getattr(torch_npu, "get_npu_format", None)
    if getter is None:
        getter = torch.ops.npu.get_npu_format
    return int(getter(tensor))


def ensure_nd(tensor: torch.Tensor) -> torch.Tensor:
    """Normalize private NPU tensor storage before raw-stride pointer indexing."""
    if tensor.device.type != "npu" or npu_storage_format(tensor) == 2:
        return tensor
    result = torch_npu.npu_format_cast(tensor.clone(), 2)
    if npu_storage_format(result) != 2 or result.data_ptr() == tensor.data_ptr():
        raise RuntimeError("NPU format conversion did not produce separate ND storage")
    return result


def independent_nd_weight(tensor: torch.Tensor) -> torch.Tensor:
    """Build a separate ND inference weight without changing Conv1d storage metadata."""
    if tensor.device.type != "npu" or npu_storage_format(tensor) == 2:
        return tensor
    # A host round trip is performed only once for an immutable model weight.
    # This avoids sharing the original Conv1d parameter's NPU storage descriptor.
    result = tensor.detach().cpu().contiguous().to(tensor.device)
    if npu_storage_format(result) != 2 or result.data_ptr() == tensor.data_ptr():
        raise RuntimeError("Independent NPU weight conversion did not produce separate ND storage")
    return result


def supported_triton_layout(value: torch.Tensor, weight: torch.Tensor) -> bool:
    """Raw strided pointer indexing is valid only for checked storage formats."""
    if not supported_layout(value, weight):
        return False
    if value.device.type == "npu":
        try:
            # ND=2. Reject blocked/private formats until a conversion is measured.
            return all(npu_storage_format(tensor) == 2 for tensor in (value, weight))
        except (AttributeError, RuntimeError, TypeError, NotImplementedError):
            return False
    return True


def supported(value: torch.Tensor, conv: torch.nn.Module, padding: torch.nn.Module) -> bool:
    return supported_geometry(conv, padding) and supported_layout(value, conv.weight)


def triton_fsmn(
    value: torch.Tensor,
    weight: torch.Tensor,
    left: int,
    plan: TilePlan,
    out: torch.Tensor | None = None,
    specialize: bool = True,
    # On Triton Ascend 3.2.2 + 910B4, the loop-carried center-tap residual
    # produced incorrect values. A separate residual load is bit-exact.
    reuse_center: bool = False,
    round_before_add: bool = True,
    vectorcore_override: int | None = None,
) -> torch.Tensor:
    if not HAS_TRITON:
        raise RuntimeError("Triton / triton-ascend is not installed in this environment")
    if value.shape[0] != plan.frames:
        raise ValueError("FSMN plan does not match packed frame count")
    if not supported_triton_layout(value, weight):
        raise ValueError("Unsupported raw pointer layout for Triton FSMN")
    result = torch.empty(value.shape, dtype=value.dtype, device=value.device) if out is None else out
    if not plan.frames:
        return result

    channels = value.shape[1]
    vs0, vs1 = value.stride()
    ws0, ws2 = weight.stride(0), weight.stride(2)
    static_vs0 = vs0 if specialize and vs1 == 1 and vs0 in (channels, 3 * channels) else 0
    static_ws0 = ws0 if specialize and ws2 == 1 and ws0 == weight.shape[-1] else 0

    launch_kwargs: dict[str, object] = {}
    if value.device.type == "cuda":
        launch_kwargs["num_warps"] = plan.num_warps
    elif value.device.type == "npu" and plan.multibuffer is not None:
        launch_kwargs["multibuffer"] = plan.multibuffer

    num_t_tiles = int(plan.records.shape[0])
    num_d_tiles = triton.cdiv(channels, plan.block_d)

    if plan.kernel_variant == "persistent":
        total_tasks = num_t_tiles * num_d_tiles
        max_cores = vectorcore_override or plan.vectorcore_count
        if max_cores is None or max_cores <= 0:
            raise ValueError("Persistent FSMN requires a positive vector core count")
        grid = (min(total_tasks, max_cores),)
        _varlen_fsmn_persistent_kernel[grid](
            value, weight, plan.records, result,
            num_t_tiles, num_d_tiles,
            vs0, vs1, ws0, ws2, static_vs0, static_ws0,
            reuse_center, round_before_add,
            channels, weight.shape[-1], left, plan.block_t, plan.block_d,
            **launch_kwargs,
        )
    else:
        grid = (num_t_tiles, num_d_tiles)
        _varlen_fsmn_grid_kernel[grid](
            value, weight, plan.records, result,
            vs0, vs1, ws0, ws2, static_vs0, static_ws0,
            reuse_center, round_before_add,
            channels, weight.shape[-1], left, plan.block_t, plan.block_d,
            **launch_kwargs,
        )
    return result
