"""Create a small, auditable patch on the pinned community model source."""
import argparse
import difflib
import hashlib
from pathlib import Path


COMMUNITY_SHA = "4c0ba677bdb3567c60e56d563109d7e63b0dfcc07eb0167024224f05195a3e11"


def transform(source):
    def replace(old, new, count=1):
        nonlocal source
        if source.count(old) != count:
            raise ValueError(f"Unexpected source context ({source.count(old)} vs {count}): {old[:80]}")
        source = source.replace(old, new)

    replace("import math\n", "import math\nimport os\n")
    replace("from .qwen3 import Qwen3Model\n", """from .qwen3 import Qwen3Model
from .funasr_fsmn import (
    BucketPlan,
    TilePlan,
    adaptive_tile_plan,
    bucket_fsmn,
    make_bucket_plan,
    make_tile_plan,
    supported_geometry as fsmn_supported_geometry,
    supported_layout as fsmn_supported_layout,
    triton_fsmn,
    validate_config as fsmn_validate_config,
)
""")
    replace("        self.pad_fn = nn.ConstantPad1d((left_padding, right_padding), 0.0)\n",
            """        self.pad_fn = nn.ConstantPad1d((left_padding, right_padding), 0.0)
        self.fsmn_geometry = fsmn_supported_geometry(self.fsmn_block, self.pad_fn)
        self.fsmn_execution_logged = False
""")
    # Both SANM forwards receive the same metadata for an encoder invocation.
    replace("        lengths: Sequence[int],\n    ) -> torch.Tensor:\n",
            "        lengths: Sequence[int],\n        fsmn_plan: TilePlan | BucketPlan | None = None,\n    ) -> torch.Tensor:\n", 2)
    replace("            sequence_lengths,\n            lengths,\n        )\n",
            "            sequence_lengths,\n            lengths,\n            fsmn_plan,\n        )\n")
    old = """        fsmn = torch.empty_like(v)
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
    new = """        if (fsmn_plan is not None and self.fsmn_geometry
                and fsmn_supported_layout(v, self.fsmn_block.weight)):
            weight = self.fsmn_block.weight
            left = self.pad_fn.padding[0]
            if isinstance(fsmn_plan, TilePlan):
                if not self.fsmn_execution_logged:
                    logger.info_once("FunASR FSMN executing Triton path")
                    self.fsmn_execution_logged = True
                fsmn = triton_fsmn(v, weight, left, fsmn_plan)
            else:
                if not self.fsmn_execution_logged:
                    logger.info_once("FunASR FSMN executing batched Conv1d path")
                    self.fsmn_execution_logged = True
                fsmn = bucket_fsmn(v, weight, left, fsmn_plan)
        else:
            if fsmn_plan is not None:
                logger.warning_once("FunASR FSMN unsupported layer, falling back to native")
""" + "".join("    " + line for line in old.splitlines(keepends=True))
    replace(old, new)
    replace("        self._output_size = output_size\n        self.embed = SinusoidalPositionEncoder()\n",
            """        self._output_size = output_size
        self.embed = SinusoidalPositionEncoder()
        self.fsmn_mode = os.getenv("FUNASR_FSMN_MODE", "native")
        if self.fsmn_mode not in ("native", "triton", "bucket", "padded"):
            raise ValueError(f"Invalid FUNASR_FSMN_MODE: {self.fsmn_mode}")
        self.fsmn_block_t = int(os.getenv("FUNASR_FSMN_BLOCK_T", "32"))
        self.fsmn_block_d = int(os.getenv("FUNASR_FSMN_BLOCK_D", "64"))
        self.fsmn_num_warps = int(os.getenv("FUNASR_FSMN_NUM_WARPS", "4"))
        self.fsmn_tile_policy = os.getenv("FUNASR_FSMN_TILE_POLICY", "auto")
        if self.fsmn_tile_policy not in ("auto", "fixed"):
            raise ValueError(f"Invalid FUNASR_FSMN_TILE_POLICY: {self.fsmn_tile_policy}")
        fsmn_validate_config(self.fsmn_block_t, self.fsmn_block_d, self.fsmn_num_warps)
        logger.info("FunASR FSMN mode=%s tile_policy=%s fixed_tile=%dx%d warps=%d source=%s",
                    self.fsmn_mode, self.fsmn_tile_policy, self.fsmn_block_t, self.fsmn_block_d,
                    self.fsmn_num_warps, __file__)
""")
    replace("            attn_backend, lengths, self.output_size(), packed.device\n        )\n\n        for encoder_layer in self.encoders0:\n",
            """            attn_backend, lengths, self.output_size(), packed.device
        )

        fsmn_plan = None
        if packed.is_cuda:
            if self.fsmn_mode == "triton":
                if self.fsmn_tile_policy == "auto":
                    fsmn_plan = adaptive_tile_plan(lengths, packed.device)
                else:
                    fsmn_plan = make_tile_plan(
                        lengths, packed.device, self.fsmn_block_t,
                        self.fsmn_block_d, self.fsmn_num_warps,
                    )
            elif self.fsmn_mode in ("bucket", "padded"):
                fsmn_plan = make_bucket_plan(lengths, packed.device,
                                             padded=self.fsmn_mode == "padded")

        for encoder_layer in self.encoders0:
""")
    replace("                packed, cu_seqlens, max_seqlen, sequence_lengths, lengths\n",
            "                packed, cu_seqlens, max_seqlen, sequence_lengths, lengths, fsmn_plan\n", 3)
    return source


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--diff", type=Path, required=True)
    args = parser.parse_args()
    raw = args.source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != COMMUNITY_SHA:
        raise ValueError("Source does not match the pinned community SHA256")
    old = raw.decode("utf-8")
    new = transform(old)
    args.destination.write_text(new, encoding="utf-8", newline="\n")
    diff = difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                fromfile="community/funasr.py", tofile="fsmn/funasr.py")
    args.diff.write_text("".join(diff), encoding="utf-8")


if __name__ == "__main__":
    main()
