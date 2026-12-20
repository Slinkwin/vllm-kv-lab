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
class BucketPlan:
    buckets: list[Bucket]
    frames: int


def make_tile_plan(lengths: Sequence[int], device: torch.device, block_t=32,
                   block_d=64, num_warps=4) -> TilePlan:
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


def make_bucket_plan(lengths: Sequence[int], device: torch.device) -> BucketPlan:
    """Group lengths into power-of-two buckets; metadata is shared by layers."""
    groups = {}
    start = 0
    for length in lengths:
        if length < 0:
            raise ValueError("FSMN lengths must be nonnegative")
        if length:
            extent = 1 << (length - 1).bit_length()
            groups.setdefault(extent, []).append((start, length))
        start += length
    buckets = []
    for extent, segments in groups.items():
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


@triton.jit
def _varlen_fsmn_kernel(v, weight, records, output,
                        vs0: tl.constexpr, vs1: tl.constexpr,
                        ws0: tl.constexpr, ws2: tl.constexpr,
                        D: tl.constexpr, K: tl.constexpr, LEFT: tl.constexpr,
                        BT: tl.constexpr, BD: tl.constexpr):
    tile = tl.program_id(0)
    c = tl.program_id(1) * BD + tl.arange(0, BD)
    first = tl.load(records + tile * 3)
    start = tl.load(records + tile * 3 + 1)
    end = tl.load(records + tile * 3 + 2)
    t = first + tl.arange(0, BT)
    out_valid = (t[:, None] < end) & (c[None, :] < D)
    acc = tl.zeros((BT, BD), dtype=tl.float32)
    for k in tl.static_range(K):
        source = t + k - LEFT
        valid = out_valid & (source[:, None] >= start) & (source[:, None] < end)
        x = tl.load(v + source[:, None].to(tl.int64) * vs0 + c[None, :] * vs1,
                    mask=valid, other=0).to(tl.float32)
        w = tl.load(weight + c * ws0 + k * ws2, mask=c < D, other=0).to(tl.float32)
        acc += x * w[None, :]
    residual = tl.load(v + t[:, None].to(tl.int64) * vs0 + c[None, :] * vs1,
                       mask=out_valid, other=0).to(tl.float32)
    # Native cuDNN convolution writes to the activation dtype before torch.add.
    rounded_conv = acc.to(v.dtype.element_ty).to(tl.float32)
    result = rounded_conv + residual
    tl.store(output + t[:, None].to(tl.int64) * D + c[None, :], result, mask=out_valid)


def supported(value: torch.Tensor, conv: torch.nn.Conv1d,
              padding: torch.nn.ConstantPad1d) -> bool:
    weight = conv.weight
    channels = value.shape[-1]
    return (
        value.ndim == 2 and value.is_cuda and value.dtype in
        (torch.float32, torch.float16, torch.bfloat16)
        and weight.device == value.device and weight.dtype == value.dtype
        and weight.shape[:2] == (channels, 1) and conv.groups == channels
        and conv.bias is None and conv.stride == (1,) and conv.dilation == (1,)
        and conv.padding == (0,) and padding.value == 0
        and len(padding.padding) == 2 and min(padding.padding) >= 0
        and sum(padding.padding) == weight.shape[-1] - 1
    )


def triton_fsmn(value: torch.Tensor, weight: torch.Tensor, left: int,
                plan: TilePlan) -> torch.Tensor:
    if value.shape[0] != plan.frames:
        raise ValueError("FSMN plan does not match packed frame count")
    result = torch.empty(value.shape, dtype=value.dtype, device=value.device)
    if not plan.frames:
        return result
    channels = value.shape[1]
    _varlen_fsmn_kernel[(plan.records.shape[0], triton.cdiv(channels, plan.block_d))](
        value, weight, plan.records, result,
        *value.stride(), weight.stride(0), weight.stride(2),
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
        padded = value.index_select(0, bucket.gather).view(*bucket.mask.shape, channels)
        padded = torch.where(bucket.mask.unsqueeze(-1), padded, 0)
        conv = F.conv1d(F.pad(padded.transpose(1, 2), (left, right)),
                       weight, groups=channels).transpose(1, 2)
        valid = (conv + padded).reshape(-1, channels).index_select(0, bucket.valid)
        output.index_copy_(0, bucket.destination, valid)
    return output
