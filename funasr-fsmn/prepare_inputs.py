"""Prepare pinned public model, evaluation datasets, and the community overlay."""
import argparse
import hashlib
import importlib.util
from pathlib import Path
import shutil
from urllib.request import Request, urlopen


COMMIT = "86e33caa7ca8d1131eb31a30dc67bfbc95e134a1"
SOURCE_SHA = "4c0ba677bdb3567c60e56d563109d7e63b0dfcc07eb0167024224f05195a3e11"
MODEL_ID = "FunAudioLLM/Fun-ASR-Nano-2512-vllm"
MODEL_REV = "a4362c943d48951f98ca2a62181cc028970270c5"
MODEL_SHA = "96dfbec48282dd24d3334369a01e9e909f321ee39a1b0003c528c5379f68c1a6"
DATASETS = (
    ("openslr/librispeech_asr", "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1",
     "all/test.clean/0000.parquet", "librispeech-test-clean.parquet",
     "7113aa4c3cf963fb54697145719a7725f984c8836d1c494a554cbb9f1a017df0"),
    ("TwinkStart/AISHELL-1", "2a509ef3a7a88d3234205eaeecba39fdd9d50518",
     "data/test-00000-of-00003.parquet", "aishell-test-shard0.parquet",
     "09f19facaad4f8847244eca7034beb5fab7dfa4aaae9c6021f9b14a276fa6f06"),
)


def verify(path, expected):
    with path.open("rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"{path}: expected {expected}, got {actual}")
    print(f"verified {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--local-only", action="store_true", help="Use already downloaded pinned input files")
    args = parser.parse_args()
    root = args.root.resolve()
    model = root / "models/native"
    source = root / "src/packed_funasr.py"
    datasets = root / "datasets"
    if not args.local_only:
        from huggingface_hub import hf_hub_download, snapshot_download

        if not (model / "model.safetensors").exists():
            snapshot_download(repo_id=MODEL_ID, revision=MODEL_REV, local_dir=model)
        source.parent.mkdir(parents=True, exist_ok=True)
        if not source.exists():
            url = f"https://raw.githubusercontent.com/vllm-project/vllm/{COMMIT}/vllm/model_executor/models/funasr.py"
            with urlopen(Request(url, headers={"User-Agent": "funasr-fsmn-lab"}), timeout=60) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != SOURCE_SHA:
                raise ValueError("Community model source hash mismatch")
            source.write_bytes(data)
        datasets.mkdir(parents=True, exist_ok=True)
        for repo, revision, filename, local_name, expected in DATASETS:
            target = datasets / local_name
            if not target.exists():
                downloaded = Path(hf_hub_download(repo, filename, repo_type="dataset", revision=revision))
                verify(downloaded, expected)
                shutil.copyfile(downloaded, target)

    verify(model / "model.safetensors", MODEL_SHA)
    verify(source, SOURCE_SHA)
    for _, _, _, name, expected in DATASETS:
        verify(datasets / name, expected)

    overlay = root / "overlays/packed/vllm"
    if overlay.exists():
        verify(overlay / "model_executor/models/funasr.py", SOURCE_SHA)
        return
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("Install vLLM 0.34.0 in the active environment first")
    installed = Path(next(iter(spec.submodule_search_locations)))
    shutil.copytree(installed, overlay, symlinks=False)
    shutil.copyfile(source, overlay / "model_executor/models/funasr.py")
    verify(overlay / "model_executor/models/funasr.py", SOURCE_SHA)


if __name__ == "__main__":
    main()
