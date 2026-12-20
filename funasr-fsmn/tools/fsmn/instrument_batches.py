"""Create a diagnostic-only model copy recording each packed encoder batch size."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    source = args.source.read_text()
    if "import os\n" not in source:
        source = source.replace("import math\n", "import math\nimport os\n", 1)
    marker = "        hidden = xs_pad * (self.output_size() ** 0.5)\n"
    assert source.count(marker) == 1
    insertion = """        batch_log = os.getenv("FUNASR_BATCH_LOG")
        if batch_log:
            with open(batch_log, "a", encoding="utf-8") as log:
                log.write(f"{len(lengths)},{sum(lengths)},{max(lengths, default=0)}\\n")
"""
    args.destination.write_text(source.replace(marker, insertion + marker), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
