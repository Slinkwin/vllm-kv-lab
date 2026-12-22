# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
import os
from collections.abc import Iterable, Mapping, Sequence
from typing import Annotated, cast

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import (
    BatchFeature,
    Qwen3Config,
)

from vllm.config import ModelConfig, SpeechToTextConfig, VllmConfig
from vllm.config.multimodal import BaseDummyOptions
from vllm.config.speech_to_text import SpeechToTextParams
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.inputs import MultiModalDataDict, PromptType
from vllm.logger import init_logger
from vllm.model_executor.layers.activation import _ACTIVATION_REGISTRY
from vllm.model_executor.layers.attention.mm_encoder_attention import (
    MMEncoderAttention,
)
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.whisper_utils import (
    ISO639_1_SUPPORTED_LANGS,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import (
    MultiModalFieldConfig,
    MultiModalKwargsItems,
)
from vllm.multimodal.parse import MultiModalDataItems, MultiModalDataParser
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    PromptReplacement,
    PromptUpdate,
)
from vllm.transformers_utils.processor import cached_processor_from_config
from vllm.transformers_utils.processors.funasr import FunASRFeatureExtractor
from vllm.platforms import current_platform
from vllm.utils.tensor_schema import TensorSchema, TensorShape
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from .interfaces import (
    MultiModalEmbeddings,
    SupportsMultiModal,
    SupportsTranscription,
    _require_is_multimodal,
)
from .qwen3 import Qwen3Model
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
from .utils import (
    AutoWeightsLoader,
    WeightsMapper,
    _merge_multimodal_embeddings,
    maybe_prefix,
)

logger = init_logger(__name__)


def _pack_sequence(x: torch.Tensor, lengths: Sequence[int]) -> torch.Tensor:
    """Gather each item's valid prefix into one [sum(lengths), ...] tensor."""
    if not lengths or sum(lengths) == 0:
        return x.new_empty((0, *x.shape[1:]))
    time_extent = x.size(1)
    flat = x.reshape(-1, *x.shape[2:])
    if all(length == time_extent for length in lengths):
        return flat
    keep = np.concatenate(
        [
            np.arange(i * time_extent, i * time_extent + length, dtype=np.int64)
            for i, length in enumerate(lengths)
            if length > 0
        ]
    )
    keep = async_tensor_h2d(keep, dtype=torch.long, device=x.device)
    return flat.index_select(0, keep)


def _packed_positions(lengths: Sequence[int], device: torch.device) -> torch.Tensor:
    positions = np.concatenate(
        [np.arange(1, length + 1, dtype=np.int64) for length in lengths if length > 0]
    )
    return async_tensor_h2d(positions, dtype=torch.long, device=device)


def _prepare_packed_attn_metadata(
    attn_backend: AttentionBackendEnum,
    lengths: Sequence[int],
    hidden_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    non_empty = [length for length in lengths if length > 0]
    cu_seqlens_np = np.zeros(len(non_empty) + 1, dtype=np.int32)
    np.cumsum(non_empty, out=cu_seqlens_np[1:])
    max_seqlen = torch.tensor(
        MMEncoderAttention.compute_max_seqlen(attn_backend, cu_seqlens_np),
        dtype=torch.int32,
        device="cpu",
    )
    if device.type == "npu":
        return torch.from_numpy(cu_seqlens_np.copy()), max_seqlen, None
    cu_seqlens = MMEncoderAttention.maybe_recompute_cu_seqlens(
        attn_backend,
        cu_seqlens_np,
        hidden_size,
        get_tensor_model_parallel_world_size(),
        device,
    )
    sequence_lengths = MMEncoderAttention.maybe_compute_seq_lens(
        attn_backend, cu_seqlens_np, device
    )
    if (
        sequence_lengths is None
        and attn_backend == AttentionBackendEnum.TRITON_ATTN
        and device.type == "cuda"
        and current_platform.is_cuda()
    ):
        sequence_lengths = cu_seqlens[1:] - cu_seqlens[:-1]
    return cu_seqlens, max_seqlen, sequence_lengths


class LayerNorm(torch.nn.LayerNorm):
    def __init__(self, nout, dim=-1):
        super().__init__(nout, eps=1e-12)
        self.dim = dim

    def forward(self, x: torch.Tensor):
        if self.dim == -1:
            return super().forward(x)
        return super().forward(x.transpose(self.dim, -1)).transpose(self.dim, -1)


class EncoderLayerSANM(nn.Module):
    def __init__(
        self,
        in_size: int,
        size: int,
        self_attn: nn.Module,
        feed_forward: nn.Module,
        normalize_before=True,
    ):
        super().__init__()
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.norm1 = LayerNorm(in_size)
        self.norm2 = LayerNorm(size)
        self.in_size = in_size
        self.size = size
        self.normalize_before = normalize_before

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: torch.Tensor,
        sequence_lengths: torch.Tensor | None,
        lengths: Sequence[int],
        fsmn_plan: TilePlan | BucketPlan | None = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.norm1(hidden_states)
        hidden_states = self.self_attn(
            hidden_states,
            cu_seqlens,
            max_seqlen,
            sequence_lengths,
            lengths,
            fsmn_plan,
        )
        if self.in_size == self.size:
            hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.norm2(hidden_states)
        return residual + self.feed_forward(hidden_states)


class MultiHeadedAttentionSANM(nn.Module):
    def __init__(
        self,
        n_head: int,
        in_feat: int,
        n_feat: int,
        kernel_size: int,
        sanm_shift: int = 0,
    ):
        super().__init__()
        assert n_feat % n_head == 0
        # We assume d_v always equals d_k
        self.d_k = n_feat // n_head
        self.h = n_head
        self.out_proj = ReplicatedLinear(
            input_size=n_feat,
            output_size=n_feat,
            bias=True,
        )
        self.linear_q_k_v = ReplicatedLinear(
            input_size=in_feat,
            output_size=n_feat * 3,
            bias=True,
        )
        self.attn = MMEncoderAttention(
            num_heads=n_head,
            head_size=self.d_k,
            scale=self.d_k**-0.5,
        )

        self.fsmn_block = nn.Conv1d(
            n_feat, n_feat, kernel_size, stride=1, padding=0, groups=n_feat, bias=False
        )
        # padding
        left_padding = (kernel_size - 1) // 2
        if sanm_shift > 0:
            left_padding = left_padding + sanm_shift
        right_padding = kernel_size - 1 - left_padding
        self.pad_fn = nn.ConstantPad1d((left_padding, right_padding), 0.0)
        self.fsmn_geometry = fsmn_supported_geometry(self.fsmn_block, self.pad_fn)
        self.fsmn_execution_logged = False
        self.fsmn_storage_logged = False
        self.fsmn_exec_counts = {"triton": 0, "batched_conv": 0, "native": 0, "fallback": 0}
        self.fsmn_nd_weight_cache = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: torch.Tensor,
        sequence_lengths: torch.Tensor | None,
        lengths: Sequence[int],
        fsmn_plan: TilePlan | BucketPlan | None = None,
    ) -> torch.Tensor:
        num_tokens = hidden_states.size(0)
        q_k_v, _ = self.linear_q_k_v(hidden_states)
        q, k, v = torch.split(q_k_v, int(self.h * self.d_k), dim=-1)

        triton_value = v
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
            fsmn = torch.empty_like(v)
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

        q_h = q.view(1, num_tokens, self.h, self.d_k)
        k_h = k.view(1, num_tokens, self.h, self.d_k)
        v_h = v.view(1, num_tokens, self.h, self.d_k)
        attn_out = self.attn(
            query=q_h,
            key=k_h,
            value=v_h,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            sequence_lengths=sequence_lengths,
        )
        attn_out = attn_out.reshape(1, num_tokens, -1)
        attn_out, _ = self.out_proj(attn_out)
        return attn_out[0] + fsmn


class SinusoidalPositionEncoder(torch.nn.Module):
    def __init__(self, d_model=80):
        super().__init__()

    def encode(
        self,
        positions: torch.Tensor,
        depth: int,
        dtype: torch.dtype = torch.float32,
    ):
        batch_size = positions.size(0)
        positions = positions.type(dtype)
        device = positions.device
        log_timescale_increment = torch.log(
            torch.tensor([10000], dtype=dtype, device=device)
        ) / (depth / 2 - 1)
        inv_timescales = torch.exp(
            torch.arange(depth / 2, device=device).type(dtype)
            * (-log_timescale_increment)
        )
        inv_timescales = torch.reshape(inv_timescales, [batch_size, -1])
        scaled_time = torch.reshape(positions, [1, -1, 1]) * torch.reshape(
            inv_timescales, [1, 1, -1]
        )
        encoding = torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=2)
        return encoding.type(dtype)

    def forward(
        self, hidden_states: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        depth = hidden_states.size(-1)
        encoding = self.encode(positions.unsqueeze(0), depth, hidden_states.dtype)
        return hidden_states + encoding[0]


class SenseVoiceEncoderSmall(nn.Module):
    def __init__(
        self,
        input_size: int,
        output_size: int = 256,
        attention_heads: int = 4,
        linear_units: int = 2048,
        num_blocks: int = 6,
        tp_blocks: int = 0,
        attention_dropout_rate: float = 0.0,
        normalize_before: bool = True,
        kernel_size: int = 11,
        sanm_shift: int = 0,
        **kwargs,
    ):
        super().__init__()
        self._output_size = output_size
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

        self.normalize_before = normalize_before

        positionwise_layer = PositionwiseFeedForward
        positionwise_layer_args = (
            output_size,
            linear_units,
        )

        encoder_selfattn_layer = MultiHeadedAttentionSANM
        encoder_selfattn_layer_args0 = (
            attention_heads,
            input_size,
            output_size,
            kernel_size,
            sanm_shift,
        )
        encoder_selfattn_layer_args = (
            attention_heads,
            output_size,
            output_size,
            kernel_size,
            sanm_shift,
        )

        self.encoders0 = nn.ModuleList(
            [
                EncoderLayerSANM(
                    input_size,
                    output_size,
                    encoder_selfattn_layer(*encoder_selfattn_layer_args0),
                    positionwise_layer(*positionwise_layer_args),
                )
                for i in range(1)
            ]
        )
        self.encoders = nn.ModuleList(
            [
                EncoderLayerSANM(
                    output_size,
                    output_size,
                    encoder_selfattn_layer(*encoder_selfattn_layer_args),
                    positionwise_layer(*positionwise_layer_args),
                )
                for i in range(num_blocks - 1)
            ]
        )

        self.tp_encoders = nn.ModuleList(
            [
                EncoderLayerSANM(
                    output_size,
                    output_size,
                    encoder_selfattn_layer(*encoder_selfattn_layer_args),
                    positionwise_layer(*positionwise_layer_args),
                )
                for i in range(tp_blocks)
            ]
        )

        self.after_norm = LayerNorm(output_size)

        self.tp_norm = LayerNorm(output_size)

    def output_size(self) -> int:
        return self._output_size

    def forward(
        self,
        xs_pad: torch.Tensor,
        input_lengths: Sequence[int] | torch.Tensor,
    ) -> tuple[torch.Tensor, list[int]]:
        lengths = (
            input_lengths.tolist()
            if isinstance(input_lengths, torch.Tensor)
            else [int(length) for length in input_lengths]
        )
        hidden = xs_pad * (self.output_size() ** 0.5)
        packed = _pack_sequence(hidden, lengths)
        if packed.size(0) == 0:
            return packed, lengths

        positions = _packed_positions(lengths, packed.device)
        packed = self.embed(packed, positions)

        attn_backend = self.encoders0[0].self_attn.attn.attn_backend
        cu_seqlens, max_seqlen, sequence_lengths = _prepare_packed_attn_metadata(
            attn_backend, lengths, self.output_size(), packed.device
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
            packed = encoder_layer(
                packed, cu_seqlens, max_seqlen, sequence_lengths, lengths, fsmn_plan
            )
        for encoder_layer in self.encoders:
            packed = encoder_layer(
                packed, cu_seqlens, max_seqlen, sequence_lengths, lengths, fsmn_plan
            )
        packed = self.after_norm(packed)
        for encoder_layer in self.tp_encoders:
            packed = encoder_layer(
                packed, cu_seqlens, max_seqlen, sequence_lengths, lengths, fsmn_plan
            )
        return self.tp_norm(packed), lengths


class PositionwiseFeedForward(nn.Module):
    def __init__(self, idim: int, hidden_units: int):
        super().__init__()
        self.w_1 = ColumnParallelLinear(
            input_size=idim,
            output_size=hidden_units,
            bias=True,
        )
        self.w_2 = RowParallelLinear(
            input_size=hidden_units,
            output_size=idim,
            bias=True,
        )
        self.activation = _ACTIVATION_REGISTRY["relu"]

    def forward(self, hidden_states: torch.Tensor):
        hidden_states, _ = self.w_1(hidden_states)
        hidden_states = self.activation(hidden_states)
        hidden_states, _ = self.w_2(hidden_states)
        return hidden_states


class EncoderLayer(nn.Module):
    def __init__(
        self,
        size: int,
        self_attn: nn.Module,
        feed_forward: nn.Module,
    ):
        super().__init__()
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.norm1 = LayerNorm(size)
        self.norm2 = LayerNorm(size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: torch.Tensor,
        sequence_lengths: torch.Tensor | None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.norm1(hidden_states)
        hidden_states = residual + self.self_attn(
            hidden_states, cu_seqlens, max_seqlen, sequence_lengths
        )
        residual = hidden_states
        hidden_states = self.norm2(hidden_states)
        return residual + self.feed_forward(hidden_states)


class FunASRAudioAttention(nn.Module):
    def __init__(
        self,
        num_heads: int,
        embed_dim: int,
        prefix: str = "",
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = self.embed_dim // self.num_heads
        tp_size = get_tensor_model_parallel_world_size()
        self.num_local_heads = self.num_heads // tp_size

        if (self.head_dim * self.num_heads) != self.embed_dim:
            raise ValueError(
                f"embed_dim must be divisible by num_heads (got `embed_dim`: "
                f"{self.embed_dim} and `num_heads`: {self.num_heads})."
            )

        self.scaling = self.head_dim**-0.5

        self.qkv = QKVParallelLinear(
            hidden_size=self.embed_dim,
            head_size=self.head_dim,
            total_num_heads=self.num_heads,
            total_num_kv_heads=self.num_heads,
            bias=True,
            prefix=f"{prefix}.qkv",
        )

        self.out_proj = RowParallelLinear(
            input_size=self.embed_dim,
            output_size=self.embed_dim,
            bias=True,
            prefix=f"{prefix}.out_proj",
        )

        self.attn = MMEncoderAttention(
            num_heads=self.num_local_heads,
            head_size=self.head_dim,
            scale=self.scaling,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: torch.Tensor,
        sequence_lengths: torch.Tensor | None,
    ) -> torch.Tensor:
        num_tokens = hidden_states.size(0)
        qkv, _ = self.qkv(hidden_states)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(1, num_tokens, -1, self.head_dim)
        k = k.view(1, num_tokens, -1, self.head_dim)
        v = v.view(1, num_tokens, -1, self.head_dim)
        attn_output = self.attn(
            query=q,
            key=k,
            value=v,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            sequence_lengths=sequence_lengths,
        )
        attn_output = attn_output.view(1, num_tokens, -1)
        output, _ = self.out_proj(attn_output)
        return output[0]


class Transformer(nn.Module):
    def __init__(
        self,
        downsample_rate=2,
        encoder_dim=1280,
        llm_dim=4096,
        ffn_dim: int = 2048,
        prefix: str = "",
        **kwargs,
    ):
        super().__init__()
        self.k = downsample_rate
        self.encoder_dim = encoder_dim
        self.llm_dim = llm_dim
        self.linear1 = ColumnParallelLinear(
            input_size=self.encoder_dim * self.k,
            output_size=ffn_dim,
            bias=True,
        )
        self.relu = nn.ReLU()
        self.linear2 = RowParallelLinear(
            input_size=ffn_dim,
            output_size=self.llm_dim,
            bias=True,
        )

        self.blocks = None
        if kwargs.get("n_layer", 2) > 0:
            self.blocks = nn.ModuleList(
                [
                    EncoderLayer(
                        llm_dim,
                        FunASRAudioAttention(
                            kwargs.get("attention_heads", 8),
                            llm_dim,
                            prefix=f"{prefix}.self_attn",
                        ),
                        PositionwiseFeedForward(
                            llm_dim,
                            llm_dim // 4,
                        ),
                    )
                    for _ in range(kwargs.get("n_layer", 2))
                ]
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_lengths: Sequence[int] | torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, ...], list[int]]:
        lengths = (
            input_lengths.tolist()
            if isinstance(input_lengths, torch.Tensor)
            else [int(length) for length in input_lengths]
        )
        k = self.k
        merged = []
        out_lengths = []
        offset = 0
        for length in lengths:
            seg = hidden_states[offset : offset + length]
            offset += length
            even = (length // k) * k
            if even == 0:
                out_lengths.append(0)
                continue
            merged.append(seg[:even].reshape(-1, seg.size(-1) * k))
            out_lengths.append(even // k)
        if not merged:
            return tuple(), out_lengths

        hidden_states = torch.cat(merged, dim=0)
        hidden_states, _ = self.linear1(hidden_states)
        hidden_states = self.relu(hidden_states)
        hidden_states, _ = self.linear2(hidden_states)

        if self.blocks is not None:
            attn_backend = self.blocks[0].self_attn.attn.attn_backend
            cu_seqlens, max_seqlen, sequence_lengths = _prepare_packed_attn_metadata(
                attn_backend,
                out_lengths,
                hidden_states.size(-1),
                hidden_states.device,
            )
            for block in self.blocks:
                hidden_states = block(
                    hidden_states, cu_seqlens, max_seqlen, sequence_lengths
                )

        outputs = []
        offset = 0
        for length in out_lengths:
            outputs.append(hidden_states[offset : offset + length])
            offset += length
        return tuple(outputs), out_lengths


class FunASRAudioInputs(TensorSchema):
    """
    Dimensions:
        - b: Batch size
        - nmb: Number of mel bins
        - t: Time frames (M)
    """

    input_features: Annotated[
        list[torch.Tensor] | None,
        TensorShape("b", "nmb", "t"),
    ]
    speech_lengths: Annotated[
        list[torch.Tensor] | None,
        TensorShape("b"),
    ]
    fake_token_lengths: Annotated[
        list[torch.Tensor] | None,
        TensorShape("b"),
    ]


class FunASREncoder(nn.Module):
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_stacked={
            ".self_attn.q_proj": (".self_attn.qkv", "q"),
            ".self_attn.k_proj": (".self_attn.qkv", "k"),
            ".self_attn.v_proj": (".self_attn.qkv", "v"),
        }
    )

    def __init__(
        self, *, vllm_config: VllmConfig, prefix: str = "", init_in_fp32: bool = False
    ):
        super().__init__()
        self.audio_encoder = SenseVoiceEncoderSmall(
            input_size=560, **vllm_config.model_config.hf_config.audio_encoder_conf
        )
        self.audio_adaptor = Transformer(
            downsample_rate=1,
            use_low_frame_rate=True,
            ffn_dim=2048,
            llm_dim=1024,
            encoder_dim=512,
            n_layer=2,
            freeze=True,
            prefix=maybe_prefix(prefix, "audio_encoder"),
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)


class FunASRModel(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.encoder = FunASREncoder(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "encoder")
        )
        self.decoder = Qwen3Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "decoder")
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        decoder_outputs = self.decoder(
            input_ids=input_ids,
            positions=positions,
            inputs_embeds=inputs_embeds,
        )
        return decoder_outputs

    def get_encoder_outputs(
        self,
        speech: torch.Tensor | list[torch.Tensor] | None,
        speech_lengths: torch.Tensor | list[torch.Tensor] | None,
    ) -> tuple[torch.Tensor, ...] | None:
        if speech is None:
            return None
        if isinstance(speech_lengths, torch.Tensor):
            lengths = speech_lengths.tolist()
        else:
            lengths = [int(length) for length in speech_lengths]

        packed, encoder_out_lens = self.encoder.audio_encoder(speech, lengths)
        outputs, _ = self.encoder.audio_adaptor(packed, encoder_out_lens)
        return outputs


class FunASRProcessingInfo(BaseProcessingInfo):
    def get_hf_config(self) -> Qwen3Config:
        return self.ctx.get_hf_config(Qwen3Config)

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"audio": 1}

    def get_feature_extractor(self, **kwargs: object) -> FunASRFeatureExtractor:
        hf_processor = self.get_hf_processor(**kwargs)
        feature_extractor = hf_processor.feature_extractor  # type: ignore
        assert isinstance(feature_extractor, FunASRFeatureExtractor)
        return feature_extractor

    def get_data_parser(self) -> MultiModalDataParser:
        feature_extractor = self.get_feature_extractor()
        return MultiModalDataParser(
            target_sr=feature_extractor.sampling_rate,
            target_channels=self.get_target_channels(),
        )

    def get_target_channels(self) -> int:
        return 1


class FunASRDummyInputsBuilder(BaseDummyInputsBuilder[FunASRProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        num_audios = mm_counts.get("audio", 0)

        return "<|AUDIO|>" * num_audios

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: Mapping[str, BaseDummyOptions],
    ) -> MultiModalDataDict:
        feature_extractor = self.info.get_feature_extractor()

        sampling_rate = feature_extractor.sampling_rate
        audio_len = feature_extractor.chunk_length * sampling_rate
        num_audios = mm_counts.get("audio", 0)

        audio_overrides = mm_options.get("audio")

        return {
            "audio": self._get_dummy_audios(
                length=audio_len,
                num_audios=num_audios,
                overrides=audio_overrides,
            ),
        }


class FunASRMultiModalProcessor(BaseMultiModalProcessor[FunASRProcessingInfo]):
    def _call_hf_processor(
        self,
        prompt: str,
        mm_data: Mapping[str, object],
        mm_kwargs: Mapping[str, object],
        tok_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        if mm_data:
            feature_extractor = self.info.get_feature_extractor(**mm_kwargs)
            mm_data = dict(audio=mm_data.pop("audios"))
            mm_kwargs = dict(
                **mm_kwargs,
                sampling_rate=feature_extractor.sampling_rate,
            )
        processed_outputs = super()._call_hf_processor(
            prompt=prompt,
            mm_data=mm_data,
            mm_kwargs=mm_kwargs,
            tok_kwargs=tok_kwargs,
        )
        if "labels" in processed_outputs:
            processed_outputs["input_ids"] = processed_outputs.pop("labels")
        return processed_outputs

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        return dict(
            input_features=MultiModalFieldConfig.batched("audio"),
            speech_lengths=MultiModalFieldConfig.batched("audio", keep_on_cpu=True),
            fake_token_lengths=MultiModalFieldConfig.batched("audio", keep_on_cpu=True),
        )

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        processor = self.info.get_hf_processor(**hf_processor_mm_kwargs)
        audio_token_id = processor.audio_token_id

        out_mm_data = out_mm_kwargs.get_data()

        fake_token_lengths = out_mm_data.get("fake_token_lengths")
        if fake_token_lengths is None:
            audio_output_lengths = []
        else:
            assert isinstance(fake_token_lengths, torch.Tensor)

            audio_output_lengths = fake_token_lengths.tolist()

        def get_replacement_qwen2_audio(item_idx: int):
            num_features = audio_output_lengths[item_idx]
            return [audio_token_id] * num_features

        return [
            PromptReplacement(
                modality="audio",
                target=[audio_token_id],
                replacement=get_replacement_qwen2_audio,
            )
        ]


@MULTIMODAL_REGISTRY.register_processor(
    FunASRMultiModalProcessor,
    info=FunASRProcessingInfo,
    dummy_inputs=FunASRDummyInputsBuilder,
)
class FunASRForConditionalGeneration(
    nn.Module, SupportsTranscription, SupportsMultiModal
):
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_substr={
            "linear_q.": "q_proj.",
            "linear_k.": "k_proj.",
            "linear_v.": "v_proj.",
            "linear_out.": "out_proj.",
            "audio_adaptor.": "model.encoder.audio_adaptor.",
            "audio_encoder.": "model.encoder.audio_encoder.",
            "llm.model.": "model.decoder.",
            "llm.lm_head": "lm_head",
        }
    )

    supports_transcription_only = True
    supports_segment_timestamp = True
    supported_languages = ISO639_1_SUPPORTED_LANGS

    @classmethod
    def validate_language(cls, language: str | None) -> str | None:
        if language is None:
            # TODO language should be optional and can be guessed.
            # For now we default to en. See
            # https://github.com/huggingface/transformers/blob/main/src/transformers/models/whisper/generation_whisper.py#L1520
            logger.warning(
                "Defaulting to language='en'. If you wish to transcribe "
                "audio in a different language, pass the `language` field "
                "in the TranscriptionRequest."
            )
            language = "en"
        return super().validate_language(language)

    @classmethod
    def get_generation_prompt(
        cls,
        stt_params: SpeechToTextParams,
    ) -> PromptType:
        audio = stt_params.audio
        stt_config = stt_params.stt_config
        language = stt_params.language
        hotwords = stt_params.hotwords

        if language is None:
            raise ValueError(
                "Language must be specified when creating the funasr prompt"
            )

        if hotwords is not None:
            funasr_prompt = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n请结合上下文信息，更加准确地完成语音转写任务。如果没有相关信息，我们会留空。\n\n\n**上下文信息：**\n\n\n热词列表：[{}]\n语音转写：<|AUDIO|><|im_end|>\n<|im_start|>assistant\n".format(  # noqa: E501
                hotwords
            )
        else:
            funasr_prompt = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n语音转写：<|AUDIO|><|im_end|>\n<|im_start|>assistant\n"  # noqa: E501

        prompt = {
            "prompt": funasr_prompt,
            "multi_modal_data": {
                "audio": (audio, stt_config.sample_rate),
            },
        }
        return cast(PromptType, prompt)

    @classmethod
    def get_speech_to_text_config(
        cls, model_config: ModelConfig, task_type: str
    ) -> SpeechToTextConfig:
        processor = cached_processor_from_config(model_config)

        return SpeechToTextConfig(
            max_audio_clip_s=processor.feature_extractor.chunk_length,
            sample_rate=processor.feature_extractor.sampling_rate,
        )

    @classmethod
    def get_num_audio_tokens(
        cls,
        audio_duration_s: float,
        stt_config: SpeechToTextConfig,
        model_config: ModelConfig,
    ) -> int | None:
        processor = cached_processor_from_config(model_config)
        hop_length = processor.feature_extractor.hop_length
        assert hop_length is not None
        return math.ceil(audio_duration_s * stt_config.sample_rate / hop_length)

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.dtype = vllm_config.model_config.dtype

        self.model = FunASRModel(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "model"),
        )
        logit_scale = getattr(config, "logit_scale", 1.0)

        if config.tie_word_embeddings:
            self.lm_head = self.model.decoder.embed_tokens
        else:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        self.logits_processor = LogitsProcessor(config.vocab_size, scale=logit_scale)

    def get_language_model(self) -> torch.nn.Module:
        # Required as part of SupportsMultiModal interface.
        return self.model.decoder

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        decoder_outputs = self.model(
            input_ids=input_ids,
            positions=positions,
            inputs_embeds=inputs_embeds,
        )
        return decoder_outputs

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        audio_input = self._parse_and_validate_audio_input(**kwargs)

        speech = audio_input["input_features"]
        speech_lengths = audio_input["speech_lengths"]
        enc_output = self.model.get_encoder_outputs(
            speech=speech, speech_lengths=speech_lengths
        )

        return enc_output

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs_embeds = self.model.decoder.embed_input_ids(input_ids)
        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return inputs_embeds

        return _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=_require_is_multimodal(is_multimodal),
        )

    def _parse_and_validate_audio_input(self, **kwargs: object) -> FunASRAudioInputs:
        input_features = kwargs.pop("input_features", None)
        speech_lengths = kwargs.pop("speech_lengths", None)
        fake_token_lengths = kwargs.pop("fake_token_lengths", None)

        return FunASRAudioInputs(
            input_features=input_features,
            speech_lengths=speech_lengths,
            fake_token_lengths=fake_token_lengths,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = self.logits_processor(self.lm_head, hidden_states)
        return logits

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(
            self,
        )

        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
