#!/usr/bin/env bash
set -euo pipefail
ROOT="${1:-$PWD}"
cd "$ROOT"
PY="$ROOT/.venv/bin/python"
DEP="$ROOT/cann91_deps"
TRITON="$DEP/triton_ascend-3.2.2-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl"
VARIANT="$DEP/vllm_ascend-0.27.1rc1-cp312-cp312-manylinux_2_34_aarch64-910b.whl"
WHEEL="$ROOT/bootstrap/vllm_ascend-0.27.1rc1-cp312-cp312-manylinux_2_34_aarch64.whl"
echo "259ef27091a11648b4813d5d590bb3118ba395418254b78a93f522bdf0468346  $TRITON" | sha256sum -c -
echo "46235c62cd1710652ef0233bc6ae2c24244b841899ec07bc2dfbec9fb12da7c4  $VARIANT" | sha256sum -c -
# Stock pip cannot parse WheelNext variant filenames. Explicitly select the
# verified 910b variant, checking internal ABI tags and the actual device.
"$PY" -B - "$VARIANT" "$WHEEL" <<'PY'
import sys, json, zipfile, shutil, platform
import torch, torch_npu
assert platform.machine() == "aarch64" and sys.version_info[:2] == (3,12)
assert "910B" in torch.npu.get_device_name(0), torch.npu.get_device_name(0)
assert torch_npu.__version__ == "2.10.0.post4"
with zipfile.ZipFile(sys.argv[1]) as z:
    data = json.loads(z.read(next(n for n in z.namelist() if n.endswith("/variant.json"))))
    assert data["variants"]["910b"]["ascend"]["npu_type"] == ["910b"]
    tag = z.read(next(n for n in z.namelist() if n.endswith("/WHEEL"))).decode()
    assert "cp312-cp312-manylinux_2_34_aarch64" in tag
shutil.copyfile(sys.argv[1], sys.argv[2])
print("Explicitly selected 910B wheel variant, content unchanged.")
PY
"$PY" -m pip install --no-index --no-deps "$TRITON" "$WHEEL"
"$PY" -B - <<'PY'
import torch,torch_npu,vllm,vllm_ascend,triton
print("runtime",torch.__version__,torch_npu.__version__,vllm.__version__,triton.__version__)
from vllm_ascend._build_info import __device_type__
print("ascend build device type:",__device_type__)
print("NPU",torch.npu.get_device_name(0))
PY
