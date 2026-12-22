"""Compile the actual BF16 FSMN NPU kernel once, with per-variant failure evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import traceback

import torch
import torch_npu
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kernels"))
from funasr_fsmn_npu import make_tile_plan, native_fsmn, triton_fsmn


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variants", default="grid,persistent")
    parser.add_argument("--bt", type=int, default=16)
    parser.add_argument("--bd", type=int, default=64)
    args = parser.parse_args()
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    torch.manual_seed(1103)
    lengths = [50, 150]
    with safe_open(args.model, framework="pt", device="cpu") as f:
        key = next(k for k in f.keys() if "fsmn_block.weight" in k)
        weight = f.get_tensor(key).to(device=device, dtype=torch.bfloat16)
    value = torch.randn(sum(lengths), 1536, device=device, dtype=torch.bfloat16)[:, 1024:]
    ref = native_fsmn(value, weight, lengths, 5)
    torch.npu.synchronize()
    output = {"lengths": lengths, "stride": list(value.stride()), "weight_key": key, "variants": {}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for variant in args.variants.split(","):
        try:
            plan = make_tile_plan(lengths, device, args.bt, args.bd, kernel_variant=variant)
            t = time.perf_counter()
            got = triton_fsmn(value, weight, 5, plan)
            torch.npu.synchronize()
            elapsed = time.perf_counter() - t
            delta = (got.float() - ref.float()).abs()
            torch.testing.assert_close(got, ref, atol=0.015, rtol=0.015)
            output["variants"][variant] = {
                "status": "pass", "first_seconds": elapsed, "exact": bool(torch.equal(got, ref)),
                "max_abs": float(delta.max().item()), "vectorcore_count": plan.vectorcore_count,
            }
        except Exception as exc:
            output["variants"][variant] = {
                "status": "fail", "error": repr(exc), "traceback": traceback.format_exc(),
            }
        args.out.write_text(json.dumps(output, indent=2), encoding="utf-8")
        print(variant, json.dumps(output["variants"][variant]), flush=True)
    if not any(x["status"] == "pass" for x in output["variants"].values()):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
