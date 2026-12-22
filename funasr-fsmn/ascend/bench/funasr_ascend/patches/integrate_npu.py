"""Create a minimal, auditable NPU/CUDA-agnostic FSMN patch on a Packed funasr.py.

Compared to the RTX 4090 V2 integrate.py:
- Replaces hard-coded `packed.is_cuda` with `packed.device.type in ("npu", "cuda")`.
- Imports from `.funasr_fsmn_npu` (keeping CUDA published files untouched).
- Adds `FUNASR_FSMN_KERNEL=persistent|grid` and optional `FUNASR_FSMN_MULTIBUFFER`.
- Records exact input/output SHA256 and unified diff; supports `--allow-any-sha`
  when adapting a newer vLLM (e.g. v0.34.0) Packed funasr.py baseline.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
from pathlib import Path

GPU_V2_COMMUNITY_SHA = "4c0ba677bdb3567c60e56d563109d7e63b0dfcc07eb0167024224f05195a3e11"


def transform(source: str) -> str:
    def replace(old: str, new: str, count: int = 1) -> None:
        nonlocal source
        found = source.count(old)
        if found != count:
            raise ValueError(f"Unexpected source context ({found} vs {count}): {old[:80]!r}")
        source = source.replace(old, new)

    if "import os\n" not in source:
        replace("import math\n", "import math\nimport os\n")

    replace(
        "from .qwen3 import Qwen3Model\n",
        """from .qwen3 import Qwen3Model
from .funasr_fsmn_npu import (
    BucketPlan,
    TilePlan,
    adaptive_tile_plan,
    bucket_fsmn,
    ensure_nd as fsmn_ensure_nd,
    independent_nd_weight as fsmn_independent_nd_weight,
    make_bucket_plan,
    make_tile_plan,
    npu_storage_format as fsmn_npu_storage_format,
    supported_geometry as fsmn_supported_geometry,
    supported_layout as fsmn_supported_layout,
    supported_triton_layout as fsmn_supported_triton_layout,
    triton_fsmn,
    validate_config as fsmn_validate_config,
)
""",
    )

    replace(
        "        self.pad_fn = nn.ConstantPad1d((left_padding, right_padding), 0.0)\n",
        """        self.pad_fn = nn.ConstantPad1d((left_padding, right_padding), 0.0)
        self.fsmn_geometry = fsmn_supported_geometry(self.fsmn_block, self.pad_fn)
        self.fsmn_execution_logged = False
        self.fsmn_storage_logged = False
        self.fsmn_exec_counts = {"triton": 0, "batched_conv": 0, "native": 0, "fallback": 0}
        self.fsmn_nd_weight_cache = None
""",
    )

    replace(
        "        lengths: Sequence[int],\n    ) -> torch.Tensor:\n",
        "        lengths: Sequence[int],\n        fsmn_plan: TilePlan | BucketPlan | None = None,\n    ) -> torch.Tensor:\n",
        count=2,
    )
    replace(
        "            sequence_lengths,\n            lengths,\n        )\n",
        "            sequence_lengths,\n            lengths,\n            fsmn_plan,\n        )\n",
    )

    old_loop = """        fsmn = torch.empty_like(v)
        offset = 0
        for length in lengths:
            if length == 0:
                continue
            seg = v[offset : offset + length]
            conv_in = seg.transpose(0, 1).unsqueeze(0)
            fsmn[offset : offset + length] = (
                self.fsmn_block(self.pad_fn(conv_in)).transpose(1, 2)[0] + seg
            )
            offset += length
"""
    new_branch = """        triton_value = v
        weight = self.fsmn_block.weight
        if isinstance(fsmn_plan, TilePlan) and self.fsmn_geometry and fsmn_supported_layout(v, weight):
            try:
                if v.device.type == "npu":
                    value_format = fsmn_npu_storage_format(v)
                    weight_format = fsmn_npu_storage_format(weight)
                    triton_value = fsmn_ensure_nd(v)
                    if weight_format != 2:
                        # Model weights are immutable during inference. Invalidate the
                        # converted copy if the parameter, storage, or version changes.
                        version = None if torch.is_inference(weight) else weight._version
                        cache_key = (id(weight), weight.data_ptr(), version)
                        if self.fsmn_nd_weight_cache is None or self.fsmn_nd_weight_cache[0] != cache_key:
                            self.fsmn_nd_weight_cache = (cache_key, fsmn_independent_nd_weight(weight))
                        weight = self.fsmn_nd_weight_cache[1]
                    if not self.fsmn_storage_logged:
                        logger.info_once(
                            "FunASR FSMN Triton input storage value=%s weight=%s normalized=%s/%s",
                            value_format, weight_format, fsmn_npu_storage_format(triton_value),
                            fsmn_npu_storage_format(weight),
                        )
                        self.fsmn_storage_logged = True
            except (AttributeError, RuntimeError, TypeError, NotImplementedError) as exc:
                logger.warning_once("FunASR FSMN storage normalization failed: %r", exc)
        if (
            fsmn_plan is not None
            and self.fsmn_geometry
            and fsmn_supported_layout(v, self.fsmn_block.weight)
            and (
                not isinstance(fsmn_plan, TilePlan)
                or fsmn_supported_triton_layout(triton_value, weight)
            )
        ):
            left = self.pad_fn.padding[0]
            if isinstance(fsmn_plan, TilePlan):
                if not self.fsmn_execution_logged:
                    logger.info_once(
                        "FunASR FSMN executing Triton path device=%s variant=%s tile=%dx%d",
                        v.device.type, fsmn_plan.kernel_variant,
                        fsmn_plan.block_t, fsmn_plan.block_d,
                    )
                    self.fsmn_execution_logged = True
                self.fsmn_exec_counts["triton"] += 1
                fsmn = triton_fsmn(triton_value, weight, left, fsmn_plan)
            else:
                if not self.fsmn_execution_logged:
                    logger.info_once(
                        "FunASR FSMN executing batched Conv1d path device=%s",
                        v.device.type,
                    )
                    self.fsmn_execution_logged = True
                self.fsmn_exec_counts["batched_conv"] += 1
                fsmn = bucket_fsmn(v, weight, left, fsmn_plan)
        else:
            if fsmn_plan is not None:
                self.fsmn_exec_counts["fallback"] += 1
                logger.warning_once(
                    "FunASR FSMN unsupported layer/layout (geometry=%s device=%s dtype=%s), "
                    "falling back to native",
                    self.fsmn_geometry, v.device, v.dtype,
                )
            else:
                self.fsmn_exec_counts["native"] += 1
""" + "".join("    " + line for line in old_loop.splitlines(keepends=True))
    replace(old_loop, new_branch)

    replace(
        "        self._output_size = output_size\n        self.embed = SinusoidalPositionEncoder()\n",
        """        self._output_size = output_size
        self.embed = SinusoidalPositionEncoder()
        self.fsmn_mode = os.getenv("FUNASR_FSMN_MODE", "native")
        if self.fsmn_mode not in ("native", "triton", "bucket", "padded", "hybrid"):
            raise ValueError(f"Invalid FUNASR_FSMN_MODE: {self.fsmn_mode}")
        self.fsmn_block_t = int(os.getenv("FUNASR_FSMN_BLOCK_T", "16"))
        self.fsmn_block_d = int(os.getenv("FUNASR_FSMN_BLOCK_D", "64"))
        self.fsmn_kernel = os.getenv("FUNASR_FSMN_KERNEL", "persistent")
        self.fsmn_tile_policy = os.getenv("FUNASR_FSMN_TILE_POLICY", "fixed")
        if self.fsmn_tile_policy not in ("auto", "fixed"):
            raise ValueError(f"Invalid FUNASR_FSMN_TILE_POLICY: {self.fsmn_tile_policy}")
        mb_env = os.getenv("FUNASR_FSMN_MULTIBUFFER", "").strip().lower()
        self.fsmn_multibuffer = (
            True if mb_env in ("1", "true", "yes")
            else (False if mb_env in ("0", "false", "no") else None)
        )
        fsmn_validate_config(self.fsmn_block_t, self.fsmn_block_d, self.fsmn_kernel)
        logger.info(
            "FunASR FSMN mode=%s tile_policy=%s kernel=%s fixed_tile=%dx%d multibuffer=%s source=%s",
            self.fsmn_mode, self.fsmn_tile_policy, self.fsmn_kernel,
            self.fsmn_block_t, self.fsmn_block_d, self.fsmn_multibuffer, __file__,
        )
""",
    )

    replace(
        "            attn_backend, lengths, self.output_size(), packed.device\n        )\n\n        for encoder_layer in self.encoders0:\n",
        """            attn_backend, lengths, self.output_size(), packed.device
        )

        fsmn_plan = None
        if packed.device.type in ("npu", "cuda"):
            if self.fsmn_mode == "hybrid" and len(lengths) == 1:
                logger.info_once("FunASR FSMN hybrid selected native for singleton Encoder batch")
            if self.fsmn_mode == "triton" or (self.fsmn_mode == "hybrid" and len(lengths) > 1):
                if self.fsmn_tile_policy == "auto":
                    fsmn_plan = adaptive_tile_plan(
                        lengths, packed.device,
                        kernel_variant=self.fsmn_kernel,
                        multibuffer=self.fsmn_multibuffer,
                    )
                else:
                    fsmn_plan = make_tile_plan(
                        lengths, packed.device,
                        block_t=self.fsmn_block_t,
                        block_d=self.fsmn_block_d,
                        kernel_variant=self.fsmn_kernel,
                        multibuffer=self.fsmn_multibuffer,
                    )
            elif self.fsmn_mode in ("bucket", "padded"):
                fsmn_plan = make_bucket_plan(
                    lengths, packed.device,
                    padded=(self.fsmn_mode == "padded"),
                )

        for encoder_layer in self.encoders0:
""",
    )

    replace(
        "                packed, cu_seqlens, max_seqlen, sequence_lengths, lengths\n",
        "                packed, cu_seqlens, max_seqlen, sequence_lengths, lengths, fsmn_plan\n",
        count=3,
    )
    return source


def main() -> None:
    parser = argparse.ArgumentParser(description="Patch Packed funasr.py for Ascend NPU / CUDA FSMN")
    parser.add_argument("source", type=Path, help="Input packed funasr.py")
    parser.add_argument("destination", type=Path, help="Output patched funasr.py")
    parser.add_argument("--diff", type=Path, required=True, help="Path to write unified diff")
    parser.add_argument("--meta", type=Path, help="Optional JSON path for input/output SHA256 record")
    parser.add_argument("--expected-sha", default=GPU_V2_COMMUNITY_SHA)
    parser.add_argument(
        "--allow-any-sha",
        action="store_true",
        help="Allow patching a newer vLLM Packed funasr.py revision while recording its SHA256",
    )
    args = parser.parse_args()

    raw = args.source.read_bytes()
    in_sha = hashlib.sha256(raw).hexdigest()
    if not args.allow_any_sha and in_sha != args.expected_sha:
        raise ValueError(
            f"Source SHA256 mismatch: got {in_sha}, expected {args.expected_sha}. "
            "Pass --allow-any-sha if intentionally adapting a new vLLM Packed commit."
        )

    old_text = raw.decode("utf-8")
    new_text = transform(old_text)
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    args.destination.write_text(new_text, encoding="utf-8", newline="\n")
    out_sha = hashlib.sha256(args.destination.read_bytes()).hexdigest()

    diff = difflib.unified_diff(
        old_text.splitlines(True),
        new_text.splitlines(True),
        fromfile="packed/funasr.py",
        tofile="fsmn_npu/funasr.py",
    )
    args.diff.parent.mkdir(parents=True, exist_ok=True)
    args.diff.write_text("".join(diff), encoding="utf-8", newline="\n")

    record = {
        "source": str(args.source),
        "destination": str(args.destination),
        "input_sha256": in_sha,
        "output_sha256": out_sha,
        "matched_gpu_v2_sha": in_sha == GPU_V2_COMMUNITY_SHA,
    }
    if args.meta:
        args.meta.parent.mkdir(parents=True, exist_ok=True)
        args.meta.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
