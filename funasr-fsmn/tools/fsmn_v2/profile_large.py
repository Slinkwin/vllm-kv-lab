"""Isolated large-shape Triton launch for an optional Nsight Compute run."""
import argparse
from pathlib import Path

from safetensors import safe_open
import torch

from test_and_bench import value_input, reference
from varlen_fsmn import adaptive_tile_plan, triton_fsmn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path)
    args = parser.parse_args()
    with safe_open(args.model, framework="pt", device="cpu") as file:
        weight = file.get_tensor(next(k for k in file.keys() if "fsmn_block.weight" in k)).cuda().bfloat16()
    lengths = [512] * 16
    value = value_input(lengths, 512, torch.bfloat16)
    output = torch.empty(value.shape, device=value.device, dtype=value.dtype)
    plan = adaptive_tile_plan(lengths, value.device)
    with torch.inference_mode():
        expected = reference(value, weight, lengths, 5)
        triton_fsmn(value, weight, 5, plan, out=output)
        torch.cuda.synchronize()
        torch.testing.assert_close(output, expected, atol=.015, rtol=.015)


if __name__ == "__main__":
    main()
