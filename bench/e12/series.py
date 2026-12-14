"""Run the preregistered series serially, using the same GPU checks per arm."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prefix", help="new tag prefix")
    parser.add_argument("--start", type=int, default=1, choices=range(1, 10))
    args = parser.parse_args()
    plan = json.loads((HERE / "freeze.json").read_text())
    if not args.prefix.isidentifier():
        raise ValueError("Use an identifier")
    for i, arms in enumerate(plan["order"], 1):
        for j, arm in enumerate(arms, 1):
            if (i - 1) * len(arms) + j < args.start:
                continue
            for source, key in [("fit_scheduler.py", "scheduler_sha256"), ("run.py", "runner_sha256")]:
                if sha256((HERE / source).read_bytes()).hexdigest() != plan[key]:
                    raise ValueError(f"Changed {source}")
            tag = f"{args.prefix}{i}_{arm}"
            subprocess.run([sys.executable, str(HERE / "run.py"), tag, arm,
                            "--case", plan["case"], "--n", str(plan["n"]),
                            "--window", str(plan["window"]), "--skip", str(plan["skip"]),
                            "--scale", str(plan["scale"])], check=True)


if __name__ == "__main__":
    main()
