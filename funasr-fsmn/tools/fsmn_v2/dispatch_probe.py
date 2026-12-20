"""Calibrate a bounded pair of tile configurations on short-to-large shapes."""
import argparse
import json
from pathlib import Path

from safetensors import safe_open
import torch

from device_bench import graph_us, key
from test_and_bench import value_input, reference
from varlen_fsmn import make_tile_plan, triton_fsmn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    with safe_open(args.model, framework="pt", device="cpu") as file:
        weight = file.get_tensor(next(k for k in file.keys() if "fsmn_block.weight" in k)).cuda().bfloat16()
    configs = ((8, 32, 2), (8, 64, 2), (32, 64, 4), (32, 128, 4), (64, 64, 4))
    shapes = ([50], [128], [256], [483], [120, 130], [100, 110, 120, 140],
              [64] * 16, [256] * 16, [512] * 16)
    rows = []
    torch.manual_seed(2026)
    with torch.inference_mode():
        for lengths in shapes:
            value = value_input(lengths, 512, torch.bfloat16)
            output = torch.empty(value.shape, device=value.device, dtype=value.dtype)
            expected = reference(value, weight, lengths, 5)
            times = {}
            for config in configs:
                plan = make_tile_plan(lengths, value.device, *config)
                result = triton_fsmn(value, weight, 5, plan, out=output)
                torch.testing.assert_close(result, expected, atol=.015, rtol=.015)
                times[key(config)] = graph_us(lambda: triton_fsmn(value, weight, 5, plan, out=output))
            rows.append({"lengths": lengths, "times": times})
            print(sum(lengths), lengths, {k: round(v["median_us"], 3) for k, v in times.items()}, flush=True)
    args.out.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
