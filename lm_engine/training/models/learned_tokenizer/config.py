# **************************************************
# Learned Tokenizer Language Model Configuration
# **************************************************

from __future__ import annotations

import math
from typing import Any, Literal

from ...model_config import CommonConfig


class LearnedTokenizerConfig(CommonConfig):
    """Configuration for Learned-Tokenizer LMs (Compact-4k Conv/LocalAttn, Compact-4k Stride-2/4,
    and Pure UTF-8 Byte Hierarchical U-Net) on top of lm-engine's native Transformer backbone.

    All backbone settings (hidden_size, num_layers, sequence_mixer_blocks, mlp_blocks,
    normalization_function, position_embedding_type, rope_dim, tie_word_embeddings, etc.)
    are inherited directly from CommonConfig so FSDP-2, block gradient checkpointing,
    FlashAttention-2/3, and torch.compile work natively.
    """

    model_type: Literal["learned_tokenizer"] = "learned_tokenizer"
    d_local: int = 512
    strides: list[int] = [1]
    stage_kernels: list[int] | None = None
    block_type: Literal["conv", "attn", "hybrid"] = "conv"
    enc_pre_layers: int = 2
    stage_post_layers: int = 1
    dec_post_layers: int = 1
    res_kernel_size: int = 5
    local_n_heads: int = 8
    local_window_size: int = 16
    use_conv_stride: bool = True
    direct_input_concat: bool = True
    use_unet_skips: bool = True
    use_global_cross_attn: bool = False
    use_upsample_decoder: bool = True
    multi_depth_cross_attn: bool = False
    mtp_loss_weight: float = 0.0
    local_dropout: float = 0.0
    fsq_levels: list[int] | None = None
    fsq_alpha: float = 0.05
    fsq_contrastive_weight: float = 0.0
    fsq_contrastive_temp: float = 0.5
    fsq_contrastive_max_samples: int = 256
    stage_dims: list[int] | None = None

    def model_post_init(self, __context: Any) -> None:
        super().model_post_init(__context)

        self.d_local = int(self.d_local)
        self.strides = [int(s) for s in self.strides]
        assert len(self.strides) >= 1 and all(s >= 1 for s in self.strides), f"Invalid strides: {self.strides}"

        if self.stage_kernels is None:
            self.stage_kernels = [max(4, 2 * s) if s > 1 else 1 for s in self.strides]
        else:
            self.stage_kernels = [int(k) for k in self.stage_kernels]
        assert len(self.stage_kernels) == len(self.strides), "stage_kernels must match len(strides)"

        assert self.block_type in ("conv", "attn", "hybrid"), f"Invalid block_type: {self.block_type}"
        if self.fsq_levels is not None:
            self.fsq_levels = [int(v) for v in self.fsq_levels]
        if self.stage_dims is not None:
            self.stage_dims = [int(d) for d in self.stage_dims]

    @property
    def total_stride(self) -> int:
        return math.prod(self.strides)
