"""Recompute the public numeric evidence with the Python standard library."""
import hashlib
import json
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / "data" / name).read_text(encoding="utf-8"))


def change(a, b):
    return (b / a - 1) * 100


def check_hashes():
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    for relative, expected in manifest.items():
        actual = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        assert actual == expected, f"Hash mismatch: {relative}"
    print(f"Verified {len(manifest)} public files by SHA256.")


def recompute_encoder():
    rows = read("real_encoder_trials.json")
    grouped = {}
    for size in (1, 2, 16):
        part = [r for r in rows if r["batch"] == size]
        assert len(part) == 22
        grouped[size] = {}
        for mode in ("native", "triton", "bucket", "padded"):
            assert all(r[mode + "_exact"] for r in part)
            grouped[size][mode] = statistics.median(
                statistics.median(v["stream_ms"] for v in row["modes"][mode]) for row in part)
    b16 = grouped[16]
    print(f"B16 encoder ms: A1={b16['native']:.3f} A2={b16['triton']:.3f} A3={b16['bucket']:.3f} A4={b16['padded']:.3f}")
    print(f"A1->A2 delay change={change(b16['native'], b16['triton']):.2f}% ; A4->A2={change(b16['padded'], b16['triton']):.2f}%")
    corrections = read("correctness.json")
    assert len(corrections) == 32 and all(r["triton"]["exact"] and r["triton"]["max_abs"] == 0 for r in corrections)
    trace = read("trace_counts.json")
    print(f"Kernel launches {trace['native']['gpu_kernel_count']} -> {trace['triton']['gpu_kernel_count']}; GPU kernel time {trace['native']['gpu_kernel_total_ms']:.3f} -> {trace['triton']['gpu_kernel_total_ms']:.3f} ms")


def recompute_continuous():
    data = read("continuous.json")
    for mode in ("native", "triton", "bucket", "padded"):
        assert data["fixed"][mode]["match"]["same_tokens"] == 352
        assert all(r["same_tokens"] == 352 for r in data["continuous"][mode]["match_first_native"])
    a, b = [statistics.median(data["continuous"][mode]["rtfx_pairs"]) for mode in ("native", "triton")]
    print(f"352 audio continuous RTFx: {a:.2f} -> {b:.2f} ({change(a, b):+.2f}%)")


def paired_phase(config, phase, data):
    rows = data[config][phase]["pairs"]
    assert len(rows) == 3
    assert all(row[mode]["success"] == 352 for row in rows for mode in ("native", "triton"))
    med = {mode: {key: statistics.median(row[mode][key] for row in rows)
                  for key in ("rtfx", "p95_ms", "slo_goodput")} for mode in ("native", "triton")}
    a, b = med["native"], med["triton"]
    print(f"{config}/{phase}: RTFx {a['rtfx']:.2f} -> {b['rtfx']:.2f} ({change(a['rtfx'], b['rtfx']):+.2f}%), "
          f"P95 {a['p95_ms']:.2f} -> {b['p95_ms']:.2f} ms ({change(a['p95_ms'], b['p95_ms']):+.2f}%), "
          f"SLO goodput {change(a['slo_goodput'], b['slo_goodput']):+.2f}%")
    return len(rows) * 2 * 352


def main():
    check_hashes()
    recompute_encoder()
    recompute_continuous()
    count = 0
    for filename in ("configs.json", "open.json", "hybrid.json"):
        data = read(filename)
        for config, phases in data.items():
            for phase in phases:
                count += paired_phase(config, phase, data)
    assert count == 31680
    print(f"Formal HTTP evidence: {count} successful requests; all 15 workload/config groups have three pairs.")


if __name__ == "__main__":
    main()
