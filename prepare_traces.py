"""Build the exact synthetic traces and optional Mooncake FAST'25 windows."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = "48a2db1a13d3bc05e6330140c64f604ba366df20d3c9e128b5c35a01c1fa5f71"
EXPECTED = {
    "mixed.jsonl": "c40eb46f5999032215ac138302c3f8a639262adfbd9ba1782ce1c4c5d11d01de",
    "unique.jsonl": "79f3bb306c4454c785521ffb8d0277156880606ecc2a3f63325bf6e9d3020557",
    "calibration_0000_0120s.jsonl": "0d31031d4bc745861d588eae22e09f83ccf837e407feb69bdc41135ef255a68d",
    "holdout_3000_3120s.jsonl": "ff0add0308835bdf963a50aeab8ac3ae0b075da232494c10031dbe992774fb5c",
}


def encode(rows):
    return "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows).encode()


def synthetic(shared):
    # Prefix IDs 1..512 are reserved for four families of 128 16-token blocks.
    cursor = 513
    for i, ts in enumerate(json.loads((ROOT / "data/arrivals.json").read_bytes())):
        prime = i < 8
        hot = prime or (i - 8) % 12 >= 8
        group = i % 4 if hot else None
        blocks = 136 if hot else 256
        prefix = list(range(1 + group * 128, 129 + group * 128)) if hot and shared else []
        end = cursor + blocks - len(prefix)
        yield dict(timestamp=ts, input_length=16 * blocks, output_length=32,
                   hash_ids=prefix + list(range(cursor, end)),
                   phase="prime" if prime else "measure",
                   cohort="hot" if hot else "scan", group=group)
        cursor = end


def window(rows, start_s):
    selected = [r for r in rows if start_s * 1000 <= r["timestamp"] < (start_s + 120) * 1000
                and min(r["input_length"], r["output_length"]) > 0
                and r["input_length"] + r["output_length"] <= 8192]
    origin = selected[0]["timestamp"]
    return [dict(r, timestamp=r["timestamp"] - origin) for r in selected]


def save(path, rows):
    raw = encode(rows)
    if hashlib.sha256(raw).hexdigest() != EXPECTED[path.name]:
        raise ValueError(f"unexpected trace hash for {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise FileExistsError(f"refusing to replace {path}")
    else:
        with path.open("xb") as f:
            f.write(raw)
    print("OK", path.name, len(raw.splitlines()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mooncake", type=Path, help="Original FAST'25 toolagent_trace.jsonl")
    parser.add_argument("--out", type=Path, default=ROOT / "traces")
    args = parser.parse_args()
    save(args.out / "mixed.jsonl", synthetic(True))
    save(args.out / "unique.jsonl", synthetic(False))
    if args.mooncake:
        raw = args.mooncake.read_bytes()
        if hashlib.sha256(raw).hexdigest() != SOURCE:
            raise ValueError("unexpected Mooncake revision or line endings")
        rows = [json.loads(line) for line in raw.splitlines()]
        dest = args.out / "mooncake_fast25_toolagent_f6efa278f337"
        save(dest / "calibration_0000_0120s.jsonl", window(rows, 0))
        save(dest / "holdout_3000_3120s.jsonl", window(rows, 3000))


if __name__ == "__main__":
    main()
