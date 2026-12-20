"""Create reproducible 16-kHz pilot inputs from the model's public examples."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sources = {}
    for language in ("zh", "en"):
        source = args.model_dir / "example" / f"{language}.mp3"
        wave, rate = sf.read(source, dtype="float32")
        if wave.ndim > 1:
            wave = wave.mean(axis=1)
        from math import gcd

        divisor = gcd(rate, 16000)
        wave = resample_poly(wave, 16000 // divisor, rate // divisor).astype(np.float32)
        sources[language] = wave
        np.save(args.output / f"{language}.npy", wave)
        sf.write(args.output / f"{language}.wav", wave, 16000, subtype="PCM_16")

    lengths = [3, 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7,
               3.8, 3.9, 4, 4.1, 4.2, 4.3, 4.4, 29]
    manifest = []
    for index, seconds in enumerate(lengths):
        lang = "zh" if index % 2 == 0 else "en"
        source = sources[lang]
        count = int(seconds * 16000)
        audio = np.resize(source, count).astype(np.float32)
        path = args.output / f"mix{index:02d}.npy"
        np.save(path, audio)
        manifest.append({"name": path.name, "language": lang, "samples": count,
                         "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         "construction": "public speech repeated/truncated; synthetic timing only"})
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
