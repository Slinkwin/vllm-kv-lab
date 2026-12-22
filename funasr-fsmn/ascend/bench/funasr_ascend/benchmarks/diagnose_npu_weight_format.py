"""Check whether weight-format conversion preserves the native Conv1d parameter."""
import argparse
import json
from pathlib import Path
import sys
import torch
import torch_npu  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kernels"))
from funasr_fsmn_npu import ensure_nd, independent_nd_weight, npu_storage_format


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("cast", "independent"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(123)
    model = torch.nn.Conv1d(512, 512, 11, groups=512, bias=False).to(dtype=torch.bfloat16, device="npu:0")
    value = torch.randn((2, 512, 80), dtype=torch.bfloat16, device="npu:0")
    result = {"method": args.method, "weight_format_before": npu_storage_format(model.weight)}
    try:
        with torch.inference_mode():
            first = model(value)
            torch.npu.synchronize()
            result["weight_format_after_native"] = npu_storage_format(model.weight)
            convert = ensure_nd if args.method == "cast" else independent_nd_weight
            adapted = convert(model.weight)
            result["weight_format_after_conversion"] = npu_storage_format(model.weight)
            result["adapted_format"] = npu_storage_format(adapted)
            result["same_pointer"] = adapted.data_ptr() == model.weight.data_ptr()
            second = model(value)
            torch.npu.synchronize()
            result["native_exact_after_conversion"] = torch.equal(first, second)
    except Exception as exc:
        result["error"] = repr(exc)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
