"""Prepare the experimental overlays with identical audio warning handling."""
import argparse
from pathlib import Path
import shutil

from integrate import COMMUNITY_SHA, transform
import difflib
import hashlib


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--diff", required=True, type=Path)
    args = parser.parse_args()
    root = args.root
    old = (root / "src/packed_funasr.py").read_bytes()
    assert hashlib.sha256(old).hexdigest() == COMMUNITY_SHA
    old_text = old.decode("utf-8")
    new = transform(old_text)
    for name in ("packed_v2", "fsmn_v2"):
        overlay = root / "overlays" / name
        if overlay.exists():
            raise FileExistsError(overlay)
    for name in ("packed_v2", "fsmn_v2"):
        overlay = root / "overlays" / name
        # Copy the pinned baseline, never edit the old installation or v1 overlays.
        shutil.copytree(root / "overlays/packed/vllm", overlay / "vllm", symlinks=True)
        audio = overlay / "vllm/multimodal/media/audio.py"
        assert audio.resolve().is_relative_to(overlay.resolve())
        source = audio.read_text(encoding="utf-8")
        before = '''        logger.warning(
            "torchcodec unavailable (%r); falling back to soundfile/PyAV.", exc
        )'''
        after = '''        logger.warning_once(
            "torchcodec unavailable (%s); falling back to soundfile/PyAV.", repr(exc)
        )'''
        assert source.count(before) == 1
        audio.write_text(source.replace(before, after), encoding="utf-8")
        if name == "fsmn_v2":
            model = overlay / "vllm/model_executor/models"
            assert (model / "funasr.py").resolve().is_relative_to(overlay.resolve())
            (model / "funasr.py").write_text(new, encoding="utf-8")
            shutil.copyfile(Path(__file__).with_name("varlen_fsmn.py"), model / "funasr_fsmn.py")
    diff = difflib.unified_diff(old_text.splitlines(True), new.splitlines(True),
                                fromfile="community/funasr.py", tofile="fsmn_v2/funasr.py")
    args.diff.write_text("".join(diff), encoding="utf-8")


if __name__ == "__main__":
    main()
