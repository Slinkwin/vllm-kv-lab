"""Small semantic probes for the first NPU Triton mismatch."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import traceback

import torch
import torch_npu
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kernels"))
from funasr_fsmn_npu import make_tile_plan, native_fsmn, triton_fsmn


def stats(t):
    t = t.float()
    return {"min": float(t.min().item()), "max": float(t.max().item()),
            "mean": float(t.mean().item()), "sample": t[:2, :8].cpu().tolist()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    dev = torch.device("npu:0")
    torch.npu.set_device(0)
    torch.manual_seed(1103)
    lengths = [50, 150]
    plan = make_tile_plan(lengths, dev, 16, 64, kernel_variant="grid")
    with safe_open(a.model, framework="pt", device="cpu") as f:
        w = f.get_tensor(next(k for k in f.keys() if "fsmn_block.weight" in k)).to(dev, dtype=torch.bfloat16)
    qkv = torch.randn(200, 1536, device=dev, dtype=torch.bfloat16)
    value = qkv[:, 1024:]
    val_c = value.contiguous()
    val_const = torch.cat([torch.ones((200,512),device=dev,dtype=torch.bfloat16)*j for j in (1,2,3)], dim=1)[:,1024:]
    center = torch.zeros_like(w)
    center[:,:,5] = 1
    results = {}
    tests = [
        ("qkv_original", value, w, True, True),
        ("qkv_separate_residual", value, w, False, True),
        ("contiguous_original", val_c, w, True, True),
        ("contiguous_separate_residual", val_c, w, False, True),
        ("qkv_center", val_const, center, True, True),
        ("qkv_center_separate", val_const, center, False, True),
        ("contiguous_center", val_const.contiguous(), center, False, True),
    ]
    for name, v, weight, reuse, rounded in tests:
        try:
            ref = native_fsmn(v, weight, lengths, 5)
            got = triton_fsmn(v, weight, 5, plan, reuse_center=reuse, round_before_add=rounded)
            torch.npu.synchronize()
            results[name] = {
                "offset": int(v.storage_offset()), "stride": list(v.stride()), "got": stats(got), "ref": stats(ref),
                "max_abs": float((got.float()-ref.float()).abs().max().item()),
                "vs_conv_only": float((got.float()-(ref.float()-v.float())).abs().max().item()),
                "vs_residual_only": float((got.float()-v.float()).abs().max().item()),
            }
        except Exception as exc:
            results[name] = {"error": repr(exc), "traceback": traceback.format_exc()}
        a.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(name,json.dumps(results[name]),flush=True)


if __name__ == "__main__":
    main()
