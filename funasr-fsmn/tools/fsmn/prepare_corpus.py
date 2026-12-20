"""Freeze a stratified public English/Mandarin held-out corpus for HTTP A/B."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import random

import pyarrow.parquet as pq
import soundfile as sf


def select(path, language, seed, count):
    table = pq.read_table(path, columns=["audio", "text", "id" if language == "en" else "name"])
    bins = [[] for _ in range(4)]
    for i, sample in enumerate(table.column("audio")):
        data = sample.as_py()["bytes"]
        info = sf.info(io.BytesIO(data))
        duration = info.duration
        if not (1 <= duration <= 29.9):
            continue
        index = 0 if duration < 4 else 1 if duration < 8 else 2 if duration < 15 else 3
        bins[index].append(i)
    rng = random.Random(seed)
    for bucket in bins:
        rng.shuffle(bucket)
    nonempty = [b for b in bins if b]
    per_bin = count // len(nonempty)
    chosen = []
    for bucket in nonempty:
        chosen.extend(bucket[:per_bin])
    leftover = [i for bucket in bins for i in bucket if i not in set(chosen)]
    rng.shuffle(leftover)
    chosen.extend(leftover[:count - len(chosen)])
    rng.shuffle(chosen)
    for i in chosen:
        row = table.slice(i, 1).to_pylist()[0]
        audio, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        assert rate == 16000 and audio.ndim == 1
        yield row, audio


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count-per-language", type=int, default=192)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    pilot, holdout = [], []
    for language, name, seed in (("en", "librispeech-test-clean.parquet", 1203),
                                 ("zh", "aishell-test-shard0.parquet", 1204)):
        for index, (row, audio) in enumerate(select(args.datasets / name, language, seed,
                                                    args.count_per_language)):
            path = args.out / f"{language}_{index:03d}.wav"
            sf.write(path, audio, 16000, subtype="PCM_16")
            entry = {"file": path.name, "id": row.get("id", row.get("name")), "language": language,
                     "reference": row["text"], "duration": len(audio) / 16000,
                     "sha256": sha256(path.read_bytes()).hexdigest()}
            (pilot if index < 16 else holdout).append(entry)
    rng = random.Random(29311)
    rng.shuffle(pilot)
    rng.shuffle(holdout)
    for name, entries in (("pilot", pilot), ("holdout", holdout)):
        (args.out / f"{name}.json").write_text(json.dumps(entries, ensure_ascii=False, indent=2))
        print(name, len(entries), sum(e["duration"] for e in entries), flush=True)


if __name__ == "__main__":
    main()
