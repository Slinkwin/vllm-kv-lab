"""Experimental packed SANM depthwise convolution, with native bucket control.

Metadata belongs to one encoder invocation and is shared by all SANM layers.
The Triton kernel preserves the original convolution-then-residual rounding.
"""
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@dataclass
class TilePlan:
    records: torch.Tensor  # [tile, (absolute first frame, sample start, sample end)]
    frames: int
    block_t: int
    block_d: int
    num_warps: int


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


def validate_config(block_t: int, block_d: int, num_warps: int) -> None:
    for name, value in (("block_t", block_t), ("block_d", block_d)):
        if value <= 0 or value & (value - 1):
            raise ValueError(f"FSMN {name} must be a positive power of two")
    if num_warps not in (1, 2, 4, 8, 16, 32):
        raise ValueError("FSMN num_warps must be a supported power of two")
    if block_t * block_d > 131072:
        raise ValueError("FSMN tile exceeds the supported element count")


def make_tile_plan(lengths: Sequence[int], device: torch.device, block_t=32,
                   block_d=64, num_warps=4) -> TilePlan:
    validate_config(block_t, block_d, num_warps)
    records = []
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
    return TilePlan(data, start, block_t, block_d, num_warps)


def adaptive_tile_plan(lengths: Sequence[int], device: torch.device) -> TilePlan:
    # Small batches need more independent blocks; longer inputs benefit from
    # larger time tiles. These two configurations were calibrated on RTX 4090.
    config = (8, 32, 2) if sum(lengths) <= 256 else (32, 64, 4)
    return make_tile_plan(lengths, device, *config)


def make_bucket_plan(lengths: Sequence[int], device: torch.device,
                     padded: bool = False) -> BucketPlan:
    """Use power-of-two buckets, or one batch at the exact maximum length."""
    groups = {}
    start = 0
    maximum = max(lengths, default=0)
    for length in lengths:
        if length < 0:
            raise ValueError("FSMN lengths must be nonnegative")
        if length:
            extent = maximum if padded else 1 << (length - 1).bit_length()
            groups.setdefault(extent, []).append((start, length))
        start += length
    buckets = []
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
    return BucketPlan(buckets, start)


@triton.jit(do_not_specialize=["vs0", "ws0"])
def _varlen_fsmn_kernel(v, weight, records, output,
                        vs0, vs1: tl.constexpr,
                        ws0, ws2: tl.constexpr,
                        STATIC_VS0: tl.constexpr, STATIC_WS0: tl.constexpr,
                        REUSE_CENTER: tl.constexpr,
                        D: tl.constexpr, K: tl.constexpr, LEFT: tl.constexpr,
                        BT: tl.constexpr, BD: tl.constexpr):
    if STATIC_VS0:
        vs0 = STATIC_VS0
    if STATIC_WS0:
        ws0 = STATIC_WS0
    tile = tl.program_id(0)
    c = tl.program_id(1) * BD + tl.arange(0, BD)
    first = tl.load(records + tile * 3)
    start = tl.load(records + tile * 3 + 1)
    end = tl.load(records + tile * 3 + 2)
    t = first + tl.arange(0, BT)
    out_valid = (t[:, None] < end) & (c[None, :] < D)
    acc = tl.zeros((BT, BD), dtype=tl.float32)
    residual = tl.zeros((BT, BD), dtype=tl.float32)
    for k in tl.static_range(K):
        source = t + k - LEFT
        if REUSE_CENTER and k == LEFT:
            valid = out_valid
        else:
            valid = out_valid & (source[:, None] >= start) & (source[:, None] < end)
        x = tl.load(v + source[:, None].to(tl.int64) * vs0 + c[None, :] * vs1,
                    mask=valid, other=0).to(tl.float32)
        if REUSE_CENTER and k == LEFT:
            residual = x
        w = tl.load(weight + c * ws0 + k * ws2, mask=c < D, other=0).to(tl.float32)
        acc += x * w[None, :]
    if not REUSE_CENTER:
        residual = tl.load(v + t[:, None].to(tl.int64) * vs0 + c[None, :] * vs1,
                           mask=out_valid, other=0).to(tl.float32)
    # Native cuDNN convolution writes to the activation dtype before torch.add.
    rounded_conv = acc.to(v.dtype.element_ty).to(tl.float32)
    result = rounded_conv + residual
    tl.store(output + t[:, None].to(tl.int64) * D + c[None, :], result, mask=out_valid)


def supported_geometry(conv: torch.nn.Module, padding: torch.nn.Module) -> bool:
    if not isinstance(conv, torch.nn.Conv1d) or not isinstance(padding, torch.nn.ConstantPad1d):
        return False
    return (
        conv.in_channels == conv.out_channels == conv.groups
        and conv.bias is None and conv.stride == (1,) and conv.dilation == (1,)
        and conv.padding == (0,) and padding.value == 0
        and len(padding.padding) == 2 and min(padding.padding) >= 0
        and sum(padding.padding) == conv.kernel_size[0] - 1
    )


def supported_layout(value: torch.Tensor, weight: torch.Tensor) -> bool:
    return (value.ndim == 2 and value.is_cuda and value.dtype in
            (torch.float32, torch.float16, torch.bfloat16)
            and weight.device == value.device and weight.dtype == value.dtype
            and weight.ndim == 3 and weight.shape[:2] == (value.shape[1], 1))


def supported(value: torch.Tensor, conv: torch.nn.Module,
              padding: torch.nn.Module) -> bool:
    return supported_geometry(conv, padding) and supported_layout(value, conv.weight)


def triton_fsmn(value: torch.Tensor, weight: torch.Tensor, left: int,
                plan: TilePlan, out: torch.Tensor | None = None,
                specialize: bool = True, reuse_center: bool = True) -> torch.Tensor:
    if value.shape[0] != plan.frames:
        raise ValueError("FSMN plan does not match packed frame count")
    result = torch.empty(value.shape, dtype=value.dtype, device=value.device) if out is None else out
    if not plan.frames:
        return result
    channels = value.shape[1]
    vs0, vs1 = value.stride()
    ws0, ws2 = weight.stride(0), weight.stride(2)
    # The regular contiguous and QKV layouts can use constant folding without
    # compiling a new variant for every possible external row stride.
    static_vs0 = vs0 if specialize and vs1 == 1 and vs0 in (channels, 3 * channels) else 0
    static_ws0 = ws0 if specialize and ws2 == 1 and ws0 == weight.shape[-1] else 0
    _varlen_fsmn_kernel[(plan.records.shape[0], triton.cdiv(channels, plan.block_d))](
        value, weight, plan.records, result,
        vs0, vs1, ws0, ws2, static_vs0, static_ws0, reuse_center,
        channels, weight.shape[-1], left, plan.block_t, plan.block_d,
        num_warps=plan.num_warps,
    )
    return result


def bucket_fsmn(value: torch.Tensor, weight: torch.Tensor, left: int,
                plan: BucketPlan) -> torch.Tensor:
    if value.shape[0] != plan.frames:
        raise ValueError("FSMN plan does not match packed frame count")
    channels = value.shape[-1]
    right = weight.shape[-1] - 1 - left
    output = torch.empty(value.shape, dtype=value.dtype, device=value.device)
    for bucket in plan.buckets:
        if isinstance(bucket, Singleton):
            segment = value[bucket.start:bucket.start + bucket.length]
            conv = F.conv1d(F.pad(segment.transpose(0, 1).unsqueeze(0), (left, right)),
                            weight, groups=channels)
            output[bucket.start:bucket.start + bucket.length] = conv.transpose(1, 2)[0] + segment
            continue
        padded = value.index_select(0, bucket.gather).view(*bucket.mask.shape, channels)
        padded = torch.where(bucket.mask.unsqueeze(-1), padded, 0)
        conv = F.conv1d(F.pad(padded.transpose(1, 2), (left, right)),
                       weight, groups=channels).transpose(1, 2)
        valid = (conv + padded).reshape(-1, channels).index_select(0, bucket.valid)
        output.index_copy_(0, bucket.destination, valid)
    return output
