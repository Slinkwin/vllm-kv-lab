"""Final adaptive policy validation, rotating working set and plan copy probe."""
import argparse
import json
from pathlib import Path

from safetensors import safe_open
import torch

from device_bench import graph_us, load_v1, v1_call
from test_and_bench import correctness, measure, reference, value_input
from varlen_fsmn import adaptive_tile_plan, make_tile_plan, triton_fsmn, TilePlan


def make_pinned_plan(lengths, device, config):
    # Experimental copy path using exactly the same flattened records as production.
    records = []
    start = 0
    for length in lengths:
        end = start + length
        records.extend((tile, start, end) for tile in range(start, end, config[0]))
        start = end
    host = torch.tensor(records, dtype=torch.int32, pin_memory=True).reshape(-1, 3)
    return TilePlan(host.to(device, non_blocking=True), start, *config)


def rotating(v1, frames, weight):
    lengths = [frames // 16] * 16
    values = [value_input(lengths, 512, torch.bfloat16) for _ in range(16)]
    outputs = [torch.empty((frames, 512), dtype=torch.bfloat16, device="cuda") for _ in range(16)]
    plan = adaptive_tile_plan(lengths, weight.device)
    old_plan = v1.make_tile_plan(lengths, weight.device, 32, 64, 4)
    results = {}
    for mode in ("v1", "v2", "dynamic", "reload"):
        index = 0

        def fn():
            nonlocal index
            x, y = values[index], outputs[index]
            index = (index + 1) % len(values)
            if mode == "v1":
                return v1_call(v1, x, weight, old_plan, y)
            return triton_fsmn(x, weight, 5, plan, out=y,
                               specialize=mode != "dynamic", reuse_center=mode != "reload")

        results[mode] = graph_us(fn, nodes=len(values))
    return {"frames": frames, "buffers": len(values),
            "valid_input_output_bytes": sum(x.numel() * x.element_size() + y.numel() * y.element_size()
                                            for x, y in zip(values, outputs)), "modes": results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--v1", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    v1 = load_v1(args.v1)
    torch.manual_seed(20261220)
    torch.backends.cudnn.allow_tf32 = False
    with safe_open(args.model, framework="pt", device="cpu") as file:
        keys = [k for k in file.keys() if "fsmn_block.weight" in k]
        weights = [file.get_tensor(k).cuda() for k in (keys[0], keys[len(keys) // 2])]
    weight = weights[0].bfloat16()
    with torch.inference_mode():
        tests = correctness(weights, (8, 32, 2))
        (args.out / "small_tile_correctness.json").write_text(json.dumps(tests, indent=2))
        cases = ([31], [91, 164], [133, 123], [133, 124], [301, 117],
                 [29, 65, 405, 11, 131, 87], [65, 71, 83, 94, 102, 112, 123, 241,
                  137, 141, 146, 151, 156, 161, 166, 281], [256]*16, [512]*16)
        rows = []
        for lengths in cases:
            x = value_input(lengths, 512, torch.bfloat16)
            out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
            plan = adaptive_tile_plan(lengths, x.device)
            config = (plan.block_t, plan.block_d, plan.num_warps)
            old_plan = v1.make_tile_plan(lengths, x.device, 32, 64, 4)
            y = reference(x, weight, lengths, 5)
            assert torch.equal(triton_fsmn(x, weight, 5, plan, out=out), y)
            row = {"lengths": lengths, "config": config,
                   "old_graph": graph_us(lambda: v1_call(v1, x, weight, old_plan, out)),
                   "adaptive_graph": graph_us(lambda: triton_fsmn(x, weight, 5, plan, out=out)),
                   "pageable_plan": measure(lambda: adaptive_tile_plan(lengths, x.device), iterations=10),
                   "pinned_plan": measure(lambda: make_pinned_plan(lengths, x.device, config), iterations=10)}
            rows.append(row)
            print("FINAL", sum(lengths), config, row["old_graph"]["median_us"], row["adaptive_graph"]["median_us"],
                  row["pageable_plan"]["wall_median_ms"]*1000, row["pinned_plan"]["wall_median_ms"]*1000, flush=True)
        (args.out / "adaptive.json").write_text(json.dumps(rows, indent=2))
        data = [rotating(v1, frames, weight) for frames in (4096, 8192)]
        (args.out / "rotating.json").write_text(json.dumps(data, indent=2))
        print("ROTATING", data, flush=True)


if __name__ == "__main__":
    main()
