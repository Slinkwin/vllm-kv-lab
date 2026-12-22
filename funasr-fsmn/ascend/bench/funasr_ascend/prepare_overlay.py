"""Generate a pinned Packed/FSMN overlay and optionally install a private package copy."""
from __future__ import annotations

import argparse
import difflib
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from patches.integrate_npu import GPU_V2_COMMUNITY_SHA, transform

ROOT = Path(__file__).resolve().parent
KNOWN_NATIVE_SHA = {
    "ee2fe552ad517575ced0eeeb717ca635bb619cdb2debe6d2159f9bb1f6f1bc75",  # upstream v0.34.0
    "8ea9c2e4c199f6994d75291ad29111b89b06aa33157c21432bd2db14e051ba62",  # previous GPU installation
}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packed-source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New provenance directory")
    parser.add_argument("--overlay", type=Path, help="New private package root; omit for CPU dry run")
    parser.add_argument("--expected-native-sha", help="Reviewed alternative installed source SHA256")
    parser.add_argument("--expected-packed-sha", default=GPU_V2_COMMUNITY_SHA,
                        help="Explicit hash for a reviewed version-specific Packed backport")
    args = parser.parse_args()
    source = args.packed_source.read_bytes()
    if digest(source) != args.expected_packed_sha.lower():
        raise ValueError("Packed source does not match the expected pinned source hash")
    old = source.decode("utf-8")
    new = transform(old)
    compile(new, "funasr.py", "exec")
    kernel = (ROOT / "kernels/funasr_fsmn_npu.py").read_bytes()
    compile(kernel, "funasr_fsmn_npu.py", "exec")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "packed_funasr.py").write_bytes(source)
    (args.out / "fsmn_npu_funasr.py").write_bytes(new.encode("utf-8"))
    (args.out / "funasr_fsmn_npu.py").write_bytes(kernel)
    diff = difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                fromfile="packed/funasr.py", tofile="npu/funasr.py")
    (args.out / "integration.diff").write_bytes("".join(diff).encode("utf-8"))
    meta = {"packed_commit": "86e33caa7ca8d1131eb31a30dc67bfbc95e134a1",
            "source_sha256": digest(source), "patched_sha256": digest(new.encode("utf-8")),
            "kernel_sha256": digest(kernel), "packed_is_original_upstream": digest(source) == GPU_V2_COMMUNITY_SHA}
    if args.overlay is not None:
        version = importlib.metadata.version("vllm")
        spec = importlib.util.find_spec("vllm")
        if spec is None or not spec.submodule_search_locations:
            raise RuntimeError("A compatible vLLM installation is required")
        installed = Path(next(iter(spec.submodule_search_locations))).resolve()
        original = installed / "model_executor/models/funasr.py"
        native = original.read_bytes()
        native_sha = digest(native)
        print(f"Installed vLLM={version}, source={original}, sha256={native_sha}", flush=True)
        allowed = KNOWN_NATIVE_SHA if args.expected_native_sha is None else {args.expected_native_sha.lower()}
        if native_sha not in allowed or (not version.startswith("0.34.0") and args.expected_native_sha is None):
            (args.out / "installed_native_funasr.py").write_bytes(native)
            raise ValueError("Installed source/version requires review before replacing it with the pinned Packed model")
        overlay = args.overlay.resolve()
        overlay.mkdir(parents=True, exist_ok=False)
        # A regular package requires its full __init__.py and package tree.
        # Copy in the paid instance only once; never modify the installed package.
        destination = overlay / "vllm"
        if sys.platform == "linux":
            subprocess.run(["cp", "-a", "--reflink=auto", str(installed), str(destination)], check=True)
        else:
            shutil.copytree(installed, destination)
        models = destination / "model_executor/models"
        if not models.resolve().is_relative_to(overlay):
            raise RuntimeError(f"Overlay model directory resolves outside the private package: {models}")
        model_file = models / "funasr.py"
        model_file.unlink()  # Do not follow a potentially preserved symlink.
        model_file.write_bytes(new.encode("utf-8"))
        kernel_file = models / "funasr_fsmn_npu.py"
        with kernel_file.open("xb") as f:
            f.write(kernel)
        if digest(original.read_bytes()) != native_sha:
            raise RuntimeError("Installed source changed unexpectedly")
        code = "import importlib.util, pathlib; s=importlib.util.find_spec('vllm'); print(pathlib.Path(s.origin).absolute())"
        env = os.environ.copy()
        env["PYTHONPATH"] = str(overlay)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        actual = subprocess.check_output([sys.executable, "-B", "-c", code], env=env, text=True).strip()
        if Path(actual) != destination / "__init__.py":
            raise RuntimeError(f"Overlay package did not take precedence: {actual}")
        meta.update({"installed_version": version, "installed_native_sha256": native_sha,
                     "installed_path": str(original), "overlay_package": actual})
    (args.out / "provenance.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
