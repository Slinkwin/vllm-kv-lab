#!/usr/bin/env bash
# Install the 0.27.1 CPU/empty-target vLLM core in an isolated venv.
# The original ModelArts Torch/TorchNPU remain in the system site-packages.
set -euo pipefail
ROOT="${1:-$PWD}"
cd "$ROOT"
mkdir -p logs bootstrap
PY="$ROOT/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
    python3 -m venv --system-site-packages "$ROOT/.venv"
fi
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_CACHE_DIR="$ROOT/bootstrap/pip-cache"
export VLLM_TARGET_DEVICE=empty
SOURCE="$ROOT/bootstrap/vllm-0.27.1.tar.gz"
if [[ ! -f "$SOURCE" ]]; then
    curl -fL --retry 2 --connect-timeout 10 \
      'https://files.pythonhosted.org/packages/97/fa/a3cb3a7baf9f1f1027580b0542e42f655b0f577b8a8d39878c1c0a73e6a9/vllm-0.27.1.tar.gz' \
      -o "$SOURCE.part" & fetch=$!
else
    fetch=""
fi
"$PY" -m pip install --prefer-binary 'setuptools>=77.0.3,<81.0.0' 'setuptools-scm>=8.0' 'setuptools-rust>=1.9.0' packaging wheel jinja2 ninja
if [[ -n "$fetch" ]]; then wait "$fetch"; mv "$SOURCE.part" "$SOURCE"; fi
echo "eec2d54d137ac1e59cb4c39226dfee1943eefc8f4788f5821d7300d6acbdb646  $SOURCE" | sha256sum -c -
tar -xOf "$SOURCE" vllm-0.27.1/requirements/common.txt > "$ROOT/bootstrap/vllm_common.txt"
cat > "$ROOT/bootstrap/constraints.txt" <<'EOF'
torch==2.10.0
torch-npu==2.10.0.post4
torchvision==0.25.0
torchaudio==2.10.0
transformers==5.14.1
triton-ascend==3.2.2
EOF
"$PY" -m pip install --no-build-isolation --no-deps "$SOURCE"
# Use release common requirements, and the matched Ascend version of transformers
# and audio library. In particular do not pull CUDA-target Torch dependencies.
"$PY" -m pip install --prefer-binary --only-binary=:all: \
  -c "$ROOT/bootstrap/constraints.txt" \
  -r "$ROOT/bootstrap/vllm_common.txt" torchaudio==2.10.0 \
  'transformers==5.14.1' pybind11 pandas scipy numba pandas-stubs quart
"$PY" -B -c 'import torch, torch_npu, torchaudio; print(torch.__version__, torch_npu.__version__, torchaudio.__version__)'
echo "Core and common dependency bootstrap complete."
