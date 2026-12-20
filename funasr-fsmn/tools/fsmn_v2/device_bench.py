"""Separate GPU graph replay time from eager host/wrapper cost."""
import argparse
import importlib.util
import json
from pathlib import Path
import statistics
import sys

from safetensors import safe_open
import torch
import triton

from test_and_bench import correctness, diff, measure, reference, value_input
from varlen_fsmn import bucket_fsmn, make_bucket_plan, make_tile_plan, triton_fsmn


CONFIGS = [(8, 32, 2), (8, 64, 2), (16, 32, 2), (16, 64, 4), (16, 128, 4),
           (32, 64, 4), (32, 128, 4), (64, 64, 4), (64, 128, 4)]
CALIBRATION = {"b1_short": [50], "b16_mixed": [50, 52, 53, 55, 57, 58, 60, 62,
                63, 65, 67, 68, 70, 72, 73, 483], "b16_uniform": [64] * 16}
STRESS = {"frames4096": [256] * 16, "frames8192": [512] * 16,
          "holdout_uneven": [11, 17, 131, 83, 209, 5, 28, 411],
          "heldout_realistic": [70, 63, 62, 180, 240, 81, 91, 99, 107, 121, 53, 192, 87, 208, 179, 383]}


def load_v1(path):
    spec = importlib.util.spec_from_file_location("fsmn_v1", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def graph_us(fn, nodes=32, replays=8, rounds=5):
    # Pre-warm kernels before capture. Each graph contains many identical invocations
    # so one CPU replay submission represents many GPU calls.
    for _ in range(8):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(nodes):
            fn()
    graph.replay()
    torch.cuda.synchronize()
    samples = []
    for _ in range(rounds):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(replays):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / (nodes * replays))
    return {"samples_us": samples, "median_us": statistics.median(samples),
            "nodes": nodes, "replays": replays}


def v1_call(v1, value, weight, plan, output):
    channels = value.shape[1]
    v1._varlen_fsmn_kernel[(plan.records.shape[0], triton.cdiv(channels, plan.block_d))](
        value, weight, plan.records, output, *value.stride(), weight.stride(0), weight.stride(2),
        channels, weight.shape[-1], 5, plan.block_t, plan.block_d, num_warps=plan.num_warps)
    return output


def key(config):
    return "x".join(map(str, config))


def config_sweep(lengths, value, weight, oracle):
    output = torch.empty_like(value, memory_format=torch.contiguous_format)
    variants = {}
    for config in CONFIGS:
        plan = make_tile_plan(lengths, value.device, *config)
        actual = triton_fsmn(value, weight, 5, plan, out=output)
        torch.testing.assert_close(actual, oracle, atol=.015, rtol=.015)
        variants[key(config)] = graph_us(lambda: triton_fsmn(value, weight, 5, plan, out=output))
    return variants


def compare(v1, lengths, value, weight, oracle, config):
    plan = make_tile_plan(lengths, value.device, *config)
    previous_plan = v1.make_tile_plan(lengths, value.device, 32, 64, 4)
    old_bucket = v1.make_bucket_plan(lengths, value.device)
    bucket = make_bucket_plan(lengths, value.device)
    padded = make_bucket_plan(lengths, value.device, padded=True)
    output = torch.empty_like(value, memory_format=torch.contiguous_format)
    eager = {
        "native": lambda: reference(value, weight, lengths, 5),
        "v1_bucket": lambda: v1.bucket_fsmn(value, weight, 5, old_bucket),
        "bucket": lambda: bucket_fsmn(value, weight, 5, bucket),
        "padded": lambda: bucket_fsmn(value, weight, 5, padded),
        "triton_v1": lambda: v1.triton_fsmn(value, weight, 5, previous_plan),
        "triton_v2": lambda: triton_fsmn(value, weight, 5, plan),
    }
    device = dict(eager)
    device["triton_v1"] = lambda: v1_call(v1, value, weight, previous_plan, output)
    device["triton_v2"] = lambda: triton_fsmn(value, weight, 5, plan, out=output)
    rows = {}
    for name, fn in eager.items():
        actual = fn()
        torch.testing.assert_close(actual, oracle, atol=.015, rtol=.015)
        rows[name] = {"correctness": diff(actual, oracle),
                      "eager": measure(fn), "graph": graph_us(device[name])}
    rows["tile_plan"] = measure(lambda: make_tile_plan(lengths, value.device, *config), iterations=10)
    rows["ablation"] = {
        "static_reuse": graph_us(lambda: triton_fsmn(value, weight, 5, plan, out=output)),
        "static_reload": graph_us(lambda: triton_fsmn(value, weight, 5, plan, out=output,
                                                      reuse_center=False)),
        "dynamic_reuse": graph_us(lambda: triton_fsmn(value, weight, 5, plan, out=output,
                                                       specialize=False)),
    }
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--v1", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--config", nargs=3, type=int, help="Use a previously frozen selection")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    v1 = load_v1(args.v1)
    torch.manual_seed(1103)
    torch.backends.cudnn.allow_tf32 = False
    with safe_open(args.model, framework="pt", device="cpu") as file:
        keys = [k for k in file.keys() if "fsmn_block.weight" in k]
        weights = [file.get_tensor(k).cuda() for k in (keys[0], keys[len(keys) // 2])]
    with torch.inference_mode():
        tests = correctness(weights, (32, 64, 4))
        (args.out / "correctness.json").write_text(json.dumps(tests, indent=2))
        print("CORRECTNESS", len(tests), "plus boundary/fallback/config assertions", flush=True)
        weight = weights[0].bfloat16()
        data = {}
        for shape, lengths in CALIBRATION.items():
            value = value_input(lengths, 512, torch.bfloat16)
            oracle = reference(value, weight, lengths, 5)
            data[shape] = {"lengths": lengths, "sweep": config_sweep(lengths, value, weight, oracle)}
            print("SWEEP", shape, {k: v["median_us"] for k, v in data[shape]["sweep"].items()}, flush=True)
        # Normalize by the best device runtime per calibration shape. No held-out shape
        # enters the selection objective, and all three calibration shapes have equal weight.
        scores = {key(c): statistics.mean(
            row["sweep"][key(c)]["median_us"] / min(v["median_us"] for v in row["sweep"].values())
            for row in data.values()) for c in CONFIGS}
        chosen = tuple(args.config) if args.config else min(CONFIGS, key=lambda c: scores[key(c)])
        selection = {"config": chosen, "calibration_scores": scores,
                     "objective": "mean relative graph runtime on b1_short, b16_mixed, b16_uniform"}
        (args.out / "selection.json").write_text(json.dumps(selection, indent=2))
        print("SELECT", selection, flush=True)
        for name, lengths in {**CALIBRATION, **STRESS}.items():
            value = value_input(lengths, 512, torch.bfloat16)
            oracle = reference(value, weight, lengths, 5)
            row = data.setdefault(name, {"lengths": lengths})
            if name.startswith("frames"):
                row["sweep"] = config_sweep(lengths, value, weight, oracle)
            row["compare"] = compare(v1, lengths, value, weight, oracle, chosen)
            print("COMPARE", name, {k: (v["eager"]["wall_median_ms"] * 1000, v["graph"]["median_us"])
                                     for k, v in row["compare"].items() if k not in ("tile_plan", "ablation")}, flush=True)
            print("ABLATION", name, {k: v["median_us"] for k, v in row["compare"]["ablation"].items()}, flush=True)
            (args.out / "device_bench.json").write_text(json.dumps(data, indent=2))
        selected_tests = correctness(weights, chosen)
        (args.out / "selected_correctness.json").write_text(json.dumps(selected_tests, indent=2))


if __name__ == "__main__":
    main()
