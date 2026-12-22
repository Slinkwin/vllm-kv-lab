"""Prepare a vLLM 0.27.1 Packed model from the pinned 0.34 community encoder.

Preserve the older multimodal processor and LM head API. This is a static
backport candidate, requiring NPU validation before any performance claim.
"""
from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import json
from pathlib import Path

NATIVE_SHA = "0cc059845327614a82259c0fe7bd5a1f868565e7e011c113b24c18a47f79c5c7"
PACKED_SHA = "4c0ba677bdb3567c60e56d563109d7e63b0dfcc07eb0167024224f05195a3e11"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def checked(path: Path, expected: str) -> str:
    data = path.read_bytes()
    if sha(data) != expected:
        raise ValueError(f"Unexpected source hash: {path}")
    return data.decode("utf-8")


def method_lines(source: str, cls: str, method: str) -> tuple[int, int, str]:
    node = next(x for x in ast.parse(source).body if isinstance(x, ast.ClassDef) and x.name == cls)
    fn = next(x for x in node.body if isinstance(x, ast.FunctionDef) and x.name == method)
    lines = source.splitlines(keepends=True)
    return fn.lineno - 1, fn.end_lineno, "".join(lines[fn.lineno - 1 : fn.end_lineno])


def backport(native: str, packed: str) -> str:
    result = native.replace("import torch\n", "import numpy as np\nimport torch\n", 1)
    result = result.replace(
        "from vllm.utils.tensor_schema import TensorSchema, TensorShape\n",
        "from vllm.platforms import current_platform\n"
        "from vllm.utils.tensor_schema import TensorSchema, TensorShape\n"
        "from vllm.utils.torch_utils import async_tensor_h2d\n"
        "from vllm.v1.attention.backends.registry import AttentionBackendEnum\n",
        1,
    )
    # Shared model blocks and packed helpers, keeping the release-specific
    # processor, model registration, and decoder constructor from 0.27.1.
    start = result.index("def sequence_mask(")
    end = result.index("class FunASRAudioInputs(")
    work = packed[packed.index("def _pack_sequence(") : packed.index("class FunASRAudioInputs(")]
    # 0.27.1rc1 AscendMMEncoderAttention consumes CPU cu_seqlens. In this
    # release its plugin does not override the upstream metadata helpers, so
    # use the host endpoints directly instead of copying them back per layer.
    work = work.replace(
        "    cu_seqlens = MMEncoderAttention.maybe_recompute_cu_seqlens(\n",
        "    if device.type == \"npu\":\n"
        "        return torch.from_numpy(cu_seqlens_np.copy()), max_seqlen, None\n"
        "    cu_seqlens = MMEncoderAttention.maybe_recompute_cu_seqlens(\n",
        1,
    )
    result = result[:start] + work + result[end:]
    for cls, method in (
        ("FunASRModel", "get_encoder_outputs"),
        ("FunASRMultiModalProcessor", "_get_mm_fields_config"),
        ("FunASRForConditionalGeneration", "embed_input_ids"),
    ):
        lo, hi, _ = method_lines(result, cls, method)
        _, _, replacement = method_lines(packed, cls, method)
        lines = result.splitlines(keepends=True)
        result = "".join(lines[:lo]) + replacement + "".join(lines[hi:])
    for cls, method in (
        ("FunASRMultiModalProcessor", "_call_hf_processor"),
        ("FunASRForConditionalGeneration", "__init__"),
        ("FunASRForConditionalGeneration", "get_generation_prompt"),
    ):
        assert method_lines(result, cls, method)[2] == method_lines(native, cls, method)[2]
    compile(result, "funasr.py", "exec")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--packed", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    native, packed = checked(args.native, NATIVE_SHA), checked(args.packed, PACKED_SHA)
    result = backport(native, packed)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "packed_funasr_027.py").write_bytes(result.encode("utf-8"))
    diff = difflib.unified_diff(native.splitlines(True), result.splitlines(True),
                                fromfile="vllm-0.27.1/funasr.py", tofile="packed-cann91/funasr.py")
    (args.out / "backport.diff").write_bytes("".join(diff).encode("utf-8"))
    record = {"native_sha256": NATIVE_SHA, "upstream_packed_sha256": PACKED_SHA,
              "backported_packed_sha256": sha(result.encode("utf-8")),
              "base": "vLLM v0.27.1", "status": "static candidate; no NPU validation"}
    (args.out / "provenance.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
