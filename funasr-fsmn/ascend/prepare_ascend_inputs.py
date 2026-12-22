"""Prepare the exact CANN 9.1 dependency files or the shared public ASR inputs."""
import argparse
import json
from pathlib import Path
import shutil
import sys
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from prepare_inputs import COMMIT, DATASETS, MODEL_ID, MODEL_REV, MODEL_SHA, SOURCE_SHA, verify


def download(url, path, expected):
    if path.exists():
        verify(path, expected)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + '.part')
    with urlopen(Request(url, headers={'User-Agent': 'funasr-fsmn-ascend'}), timeout=120) as response:
        with pending.open('wb') as output:
            shutil.copyfileobj(response, output)
    verify(pending, expected)
    pending.replace(path)


def dependencies(root):
    entries = json.loads((ROOT / 'data/dependency_provenance.json').read_text(encoding='utf-8'))
    for entry in entries:
        name = entry['filename']
        if name.startswith('torch_npu-'):
            # The ModelArts image already has the matched torch_npu release.
            continue
        directory = 'bootstrap' if name.endswith('.tar.gz') else 'cann91_deps'
        download(entry['url'], root / directory / name, entry['sha256'])


def inputs(root, local_only):
    model = root / 'models/native'
    packed = root / 'src/packed_funasr.py'
    datasets = root / 'datasets'
    if not local_only:
        from huggingface_hub import hf_hub_download, snapshot_download

        if not (model / 'model.safetensors').exists():
            snapshot_download(repo_id=MODEL_ID, revision=MODEL_REV, local_dir=model)
        url = f'https://raw.githubusercontent.com/vllm-project/vllm/{COMMIT}/vllm/model_executor/models/funasr.py'
        download(url, packed, SOURCE_SHA)
        datasets.mkdir(parents=True, exist_ok=True)
        for repo, revision, filename, local_name, expected in DATASETS:
            target = datasets / local_name
            if not target.exists():
                cached = Path(hf_hub_download(repo, filename, repo_type='dataset', revision=revision))
                verify(cached, expected)
                shutil.copyfile(cached, target)

    verify(model / 'model.safetensors', MODEL_SHA)
    verify(packed, SOURCE_SHA)
    for _, _, _, name, expected in DATASETS:
        verify(datasets / name, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--dependencies-only', action='store_true')
    parser.add_argument('--local-only', action='store_true')
    args = parser.parse_args()
    if args.dependencies_only:
        if args.local_only:
            parser.error('--local-only is for shared input verification')
        dependencies(args.root.resolve())
    else:
        inputs(args.root.resolve(), args.local_only)


if __name__ == '__main__':
    main()
