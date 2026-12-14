"""Follow-up sensitivity test. Change only the original timestamp scale."""
import fcntl
import json
import signal
import sys
from pathlib import Path
from series import BASE, HERE, ROOT, PLAN, measure, sha, require


def main(prefix):
    require(prefix.isidentifier(), "use a fresh prefix")
    path = HERE / "slow_plan.json"
    follow = json.loads(path.read_bytes())
    require(sha(HERE / "freeze.json") == follow["original_plan"], "wrong primary study")
    require(sha(HERE / "series.py") == follow["runner_sha256"], "changed runner")
    require(PLAN["mixed"]["scale"] * 2 == follow["scale"], "not a 2:1 comparison")
    PLAN["slow"] = dict(PLAN["mixed"], scale=follow["scale"])
    with (BASE / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        def interrupt(*unused):
            raise InterruptedError()
        for sig in (signal.SIGHUP, signal.SIGTERM):
            signal.signal(sig, interrupt)
        with (ROOT / (prefix + "_plan.json")).open("x") as f:
            json.dump(dict(follow, sha256=sha(path), source=sha(Path(__file__))), f, indent=2)
        for i, arm in enumerate(follow["order"]):
            tag = f"{prefix}{1+i//2}_slow_{arm}"
            measure(tag, arm, "slow")
            data = json.loads((ROOT / tag / "data.json").read_bytes())
            require(data["completed"] == PLAN["slow"]["n"] and not data["failed"], "failures")


if __name__ == "__main__":
    main(sys.argv[1])
