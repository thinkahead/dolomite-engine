# **************************************************
# Learned Tokenizer Base Model (FSDP-2 / Compile Native)
# **************************************************

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...constants import FSQ_CONTRASTIVE_LOSS, MTP_LOSS
from ...enums import Kernel
from ...generation_cache import GenerationCache
from ...kernels import is_kernel_allowed
from ...metrics import get_extra_metrics
from ...mixins import BaseModelMixin, PreTrainedModelMixin
from ...modeling_utils import (
    AttentionMaskInfo,
    BaseModelOutputWithPast,
    Dropout,
    ParameterizedEmbedding,
    ParameterizedLinear,
    PositionInfo,
    get_normalization_function,
    resolve_attention_and_position_info,
)
from ...modeling_utils.init_utils import _get_std_for_embedding
from ...parameter import mark_parameter_as_initialized
from .blocks import (
    CausalConvResBlock,
    CausalGlobalCrossAttentionBlock,
    CausalGlobalCrossAttentionStack,
    DownsampleStage,
    LocalCausalAttentionBlock,
    LocalRMSNorm,
    LocalResidualStack,
    UpsampleStage,
)
from .config import LearnedTokenizerConfig


class LearnedTokenizerPreTrainedModel(PreTrainedModelMixin):
    config_class = LearnedTokenizerConfig
    _no_split_modules = ["Block"]


class LearnedTokenizerModel(LearnedTokenizerPreTrainedModel, BaseModelMixin):
    """Unified Learned-Tokenizer Transformer Model using lm-engine's native Block backbone.

    Supports:
      1. Stride-1 Compact-4k Pure-Conv / Local-Attn (`strides=[1]`):
         wte(d_local) -> enc_pre -> to_backbone -> Block*L(hidden_size) -> from_backbone + skip -> dec_post -> ln_f
      2. Strided Compact-4k (`strides=[2]`, `[2, 2]`) & Pure UTF-8 Byte Hierarchical U-Net (`strides=[2, 2]`):
         wte(d_local) -> enc_pre -> DownsampleStage*K (+ direct raw-input concat highway)
         -> Block*L(hidden_size) at T//S
         -> prepend bos_latent -> UpsampleStage*K with right-shifted intermediate U-Net skips
         -> slice [:, 1:T+1] (exact 0..S-1 staleness matching HF next-token convention!)
         -> + intra-patch offset emb + gated fine skip enc_skips[0] -> dec_post -> ln_f

    Returns BaseModelOutputWithPast(last_hidden_state=(B, T, d_local)) aligned 1-to-1 with
    labels = tokens[:, 1:] so ModelWrapperForPretraining, FSDP-2, block gradient checkpointing,
    fused_linear_cross_entropy, and torch.compile work natively.
    """

    def _init_model(self, config: LearnedTokenizerConfig, **kwargs) -> None:
        assert not self.is_pipeline_parallel_enabled, "learned_tokenizer does not support pipeline parallelism"
        assert not self.sequence_parallel, "learned_tokenizer does not support sequence parallelism"

        self.embed_dim = config.hidden_size
        self.d_local = config.d_local
        self.max_position_embeddings = config.max_position_embeddings
        self.rope_dim = config.rope_dim
        self.m_emb = config.m_emb
        self.initializer_range = config.initializer_range
        self.total_stride = config.total_stride
        self.layer_start_id = 0
        self.layer_end_id = config.num_layers

        emb_std = _get_std_for_embedding(
            initializer_range=self.initializer_range,
            init_method=config.embedding_init_method,
            embed_dim=config.d_local,
        )
        self.wte = ParameterizedEmbedding(
            config.vocab_size,
            config.d_local,
            std=emb_std,
            use_padding_free_transformer=self.use_padding_free_transformer,
            sequence_parallel=self.sequence_parallel,
        )
        self.embedding_dropout = Dropout(
            config.embedding_dropout,
            use_padding_free_transformer=self.use_padding_free_transformer,
            sequence_parallel=self.sequence_parallel,
        )

        local_depth = max(1, config.enc_pre_layers + config.dec_post_layers)
        local_res_std = self.initializer_range / math.sqrt(2.0 * local_depth)
        max_fine_len = config.max_position_embeddings * self.total_stride

        self.enc_pre = LocalResidualStack(
            dim=config.d_local,
            n_layers=config.enc_pre_layers,
            block_type=config.block_type,
            kernel_size=config.res_kernel_size,
            n_heads=config.local_n_heads,
            window_size=config.local_window_size,
            dropout=config.local_dropout,
            max_seq_len=max_fine_len,
            std=self.initializer_range,
            res_std=local_res_std,
        )

        if self.total_stride == 1:
            self.to_backbone = ParameterizedLinear(
                config.d_local, config.hidden_size, bias=False, std=self.initializer_range
            )
            self.from_backbone = ParameterizedLinear(
                config.hidden_size, config.d_local, bias=False, std=self.initializer_range
            )
            self.down_stages = None
            self.up_stages = None
            self.direct_concat_proj = None
            self.direct_concat_norm = None
            self.bos_latent = None
            self.patch_pos_emb = None
            self.mid_skip_bos = None
            self.mid_skip_gates = None
            self.fuse_gate = None
            self.use_upsample_decoder = False
        else:
            n_stages = len(config.strides)
            if config.stage_dims is not None:
                assert len(config.stage_dims) == n_stages + 1, (
                    f"stage_dims ({config.stage_dims}) must have length len(strides)+1 ({n_stages + 1})"
                )
                assert config.stage_dims[0] == config.d_local, (
                    f"stage_dims[0] ({config.stage_dims[0]}) must equal d_local ({config.d_local})"
                )
                assert config.stage_dims[-1] == config.hidden_size, (
                    f"stage_dims[-1] ({config.stage_dims[-1]}) must equal hidden_size ({config.hidden_size})"
                )
                stage_dims = list(config.stage_dims)
            else:
                stage_dims = [config.d_local]
                for i in range(n_stages):
                    if i == n_stages - 1:
                        stage_dims.append(config.hidden_size)
                    else:
                        mid = ((int((config.d_local + config.hidden_size) / 2) + 63) // 64) * 64
                        stage_dims.append(mid)
            self.stage_dims = stage_dims

            cum_strides = [1]
            for s in config.strides[:-1]:
                cum_strides.append(cum_strides[-1] * s)
            self.cum_strides = cum_strides

            self.down_stages = nn.ModuleList()
            cur_len = max_fine_len
            for i, (s, k) in enumerate(zip(config.strides, config.stage_kernels)):
                cur_len = max(1, cur_len // s)
                self.down_stages.append(
                    DownsampleStage(
                        in_dim=stage_dims[i],
                        out_dim=stage_dims[i + 1],
                        stride=s,
                        kernel_size=k,
                        use_conv=config.use_conv_stride,
                        post_layers=config.stage_post_layers,
                        block_type=config.block_type,
                        res_kernel_size=config.res_kernel_size,
                        n_heads=config.local_n_heads,
                        window_size=config.local_window_size,
                        dropout=config.local_dropout,
                        max_seq_len=cur_len,
                        std=self.initializer_range,
                        res_std=local_res_std,
                        fsq_levels=config.fsq_levels,
                        fsq_alpha=config.fsq_alpha,
                        fsq_contrastive_weight=config.fsq_contrastive_weight,
                        fsq_contrastive_temp=config.fsq_contrastive_temp,
                        fsq_contrastive_max_samples=config.fsq_contrastive_max_samples,
                    )
                )

            if config.direct_input_concat:
                self.direct_concat_proj = ParameterizedLinear(
                    config.d_local * self.total_stride,
                    config.hidden_size,
                    bias=False,
                    std=self.initializer_range,
                )
                self.direct_concat_norm = LocalRMSNorm(config.hidden_size)
            else:
                self.direct_concat_proj = None
                self.direct_concat_norm = None

            self.bos_latent = nn.Parameter(torch.empty(1, 1, config.hidden_size))
            self.patch_pos_emb = nn.Parameter(torch.empty(1, self.total_stride, config.d_local))

            self.use_upsample_decoder = bool(config.use_upsample_decoder)
            assert self.use_upsample_decoder or config.use_global_cross_attn, (
                "use_upsample_decoder=False requires use_global_cross_attn=True when total_stride > 1"
            )
            if self.use_upsample_decoder:
                self.up_stages = nn.ModuleList()
                self.mid_skip_bos = nn.ParameterList()
                self.mid_skip_gates = nn.ModuleList()
                cur_len = max(1, max_fine_len // self.total_stride) + 1
                for i in reversed(range(n_stages)):
                    s = config.strides[i]
                    k = config.stage_kernels[i]
                    cur_len = cur_len * s
                    post_l = config.stage_post_layers if i > 0 else 0
                    self.up_stages.append(
                        UpsampleStage(
                            in_dim=stage_dims[i + 1],
                            out_dim=stage_dims[i],
                            stride=s,
                            kernel_size=k,
                            use_conv=config.use_conv_stride,
                            post_layers=post_l,
                            block_type=config.block_type,
                            res_kernel_size=config.res_kernel_size,
                            n_heads=config.local_n_heads,
                            window_size=config.local_window_size,
                            dropout=config.local_dropout,
                            max_seq_len=cur_len,
                            std=self.initializer_range,
                            res_std=local_res_std,
                        )
                    )
                    if i > 0 and config.use_unet_skips:
                        self.mid_skip_bos.append(nn.Parameter(torch.empty(1, 1, stage_dims[i])))
                        self.mid_skip_gates.append(
                            ParameterizedLinear(2 * stage_dims[i], stage_dims[i], bias=True, std=self.initializer_range)
                        )

                self.fuse_gate = ParameterizedLinear(
                    2 * config.d_local, config.d_local, bias=True, std=self.initializer_range
                )
            else:
                self.up_stages = None
                self.mid_skip_bos = None
                self.mid_skip_gates = None
                self.fuse_gate = None
            self.to_backbone = None
            self.from_backbone = None

        # Native lm-engine Transformer backbone blocks (ModuleDict matching BaseModelMixin)
        self.h = nn.ModuleDict(
            {
                str(i): self.layer_class(
                    config,
                    use_padding_free_transformer=self.use_padding_free_transformer,
                    sequence_parallel=self.sequence_parallel,
                    layer_idx=i,
                )
                for i in range(config.num_layers)
            }
        )
        self.ln_backbone = get_normalization_function(
            config.normalization_function,
            config.hidden_size,
            eps=config.layer_norm_epsilon,
            use_padding_free_transformer=self.use_padding_free_transformer,
            sequence_parallel=self.sequence_parallel,
        )

        if (
            config.use_global_cross_attn
            and config.multi_depth_cross_attn
            and self.total_stride > 1
            and config.dec_post_layers > 1
        ):
            n_dec = config.dec_post_layers
            n_bb = config.num_layers
            taps = [min(n_bb - 1, max(0, round((k + 1) * n_bb / n_dec) - 1)) for k in range(n_dec)]
            taps[-1] = n_bb - 1
            self.cross_attn_tap_indices: list[int] | None = taps
            self.tap_norms: nn.ModuleList | None = nn.ModuleList(
                [
                    get_normalization_function(
                        config.normalization_function,
                        config.hidden_size,
                        eps=config.layer_norm_epsilon,
                        use_padding_free_transformer=self.use_padding_free_transformer,
                        sequence_parallel=self.sequence_parallel,
                    )
                    for _ in range(n_dec - 1)
                ]
            )
            self.tap_bos: nn.ParameterList | None = nn.ParameterList(
                [nn.Parameter(torch.empty(1, 1, config.hidden_size)) for _ in range(n_dec - 1)]
            )
        else:
            self.cross_attn_tap_indices = None
            self.tap_norms = None
            self.tap_bos = None

        if config.mtp_loss_weight > 0.0 and self.total_stride > 1:
            self.mtp_proj: nn.Module | None = ParameterizedLinear(
                config.hidden_size, self.total_stride * config.d_local, bias=False, std=self.initializer_range
            )
            self.mtp_norm: nn.Module | None = get_normalization_function(
                config.normalization_function,
                config.d_local,
                eps=config.layer_norm_epsilon,
                use_padding_free_transformer=self.use_padding_free_transformer,
                sequence_parallel=self.sequence_parallel,
            )
        else:
            self.mtp_proj = None
            self.mtp_norm = None

        if config.use_global_cross_attn and self.total_stride > 1:
            self.dec_post: nn.Module = CausalGlobalCrossAttentionStack(
                d_local=config.d_local,
                d_global=config.hidden_size,
                n_layers=config.dec_post_layers,
                total_stride=self.total_stride,
                block_type=config.block_type,
                kernel_size=config.res_kernel_size,
                n_heads=config.local_n_heads,
                window_size=config.local_window_size,
                dropout=config.local_dropout,
                max_seq_len=max_fine_len,
                std=self.initializer_range,
                res_std=local_res_std,
            )
        else:
            self.dec_post = LocalResidualStack(
                dim=config.d_local,
                n_layers=config.dec_post_layers,
                block_type=config.block_type,
                kernel_size=config.res_kernel_size,
                n_heads=config.local_n_heads,
                window_size=config.local_window_size,
                dropout=config.local_dropout,
                max_seq_len=max_fine_len,
                std=self.initializer_range,
                res_std=local_res_std,
            )
        self.ln_f = get_normalization_function(
            config.normalization_function,
            config.d_local,
            eps=config.layer_norm_epsilon,
            use_padding_free_transformer=self.use_padding_free_transformer,
            sequence_parallel=self.sequence_parallel,
        )

        self.position_embedding_type = config.position_embedding_type
        self.use_rope = self.position_embedding_type == "rope"
        self.use_learned_absolute = self.position_embedding_type == "learned_absolute"
        self._setup_positional_encoding()

        self._init_learned_tokens()

    @torch.no_grad()
    def _init_learned_tokens(self) -> None:
        if self.bos_latent is not None:
            nn.init.normal_(self.bos_latent, mean=0.0, std=self.initializer_range)
            mark_parameter_as_initialized(self.bos_latent)
        if self.patch_pos_emb is not None:
            nn.init.normal_(self.patch_pos_emb, mean=0.0, std=self.initializer_range)
            mark_parameter_as_initialized(self.patch_pos_emb)
        if self.mid_skip_bos is not None:
            for p in self.mid_skip_bos:
                nn.init.normal_(p, mean=0.0, std=self.initializer_range)
                mark_parameter_as_initialized(p)
        if self.tap_bos is not None:
            for p in self.tap_bos:
                nn.init.normal_(p, mean=0.0, std=self.initializer_range)
                mark_parameter_as_initialized(p)

    def reset_parameters(self) -> None:
        """Called during efficient_initialization after to_empty(device)."""
        self._init_learned_tokens()

    def _embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        x_emb = self.wte(input_ids)
        x_emb = self.embedding_dropout(x_emb)
        if self.m_emb is not None:
            x_emb = x_emb * self.m_emb
        return x_emb

    @staticmethod
    def _stack_lookback(stack: nn.Module) -> int:
        lb = 0
        for blk in stack.blocks:
            target = blk.local_block if isinstance(blk, CausalGlobalCrossAttentionBlock) else blk
            if isinstance(target, CausalConvResBlock):
                lb += target.dwconv.left_pad
            elif isinstance(target, LocalCausalAttentionBlock):
                lb += target.window_size - 1
        return lb

    def _get_local_lookbacks(self) -> tuple[int, int]:
        S = self.total_stride
        enc_pre_lb = self._stack_lookback(self.enc_pre)
        dec_post_lb = self._stack_lookback(self.dec_post)
        if S == 1:
            return enc_pre_lb, dec_post_lb

        n_stages = len(self.down_stages)
        enc_fine_lb = enc_pre_lb
        for idx, stage in enumerate(self.down_stages):
            c_in = self.cum_strides[idx]
            c_out = c_in * stage.stride
            if stage.conv is not None:
                enc_fine_lb += stage.conv.left_pad * c_in
            enc_fine_lb += self._stack_lookback(stage.post) * c_out
        enc_lb_bb = math.ceil(enc_fine_lb / S) + 1

        dec_lb = dec_post_lb + S
        if self.up_stages is not None:
            for r in range(n_stages):
                up = self.up_stages[n_stages - 1 - r]
                dec_lb_pre = dec_lb + self._stack_lookback(up.post)
                deconv_lb = (
                    math.ceil((up.deconv.deconv.kernel_size[0] - 1) / up.stride) if up.deconv is not None else 0
                )
                dec_lb = math.ceil(dec_lb_pre / up.stride) + deconv_lb + 1
        else:
            dec_lb = math.ceil(dec_lb / S) + 1
        return enc_lb_bb, dec_lb

    def _encode_strided(
        self, x_in: torch.Tensor, pos_offset: int = 0, return_aux: bool = False
    ) -> tuple[torch.Tensor, list[torch.Tensor]] | tuple[torch.Tensor, list[torch.Tensor], torch.Tensor | None]:
        B, L, C = x_in.shape
        S = self.total_stride
        M = L // S
        h = self.enc_pre(x_in, pos_offset=pos_offset)
        skips = [h]
        n_stages = len(self.down_stages)
        aux_terms: list[torch.Tensor] = []
        for idx, stage in enumerate(self.down_stages):
            if return_aux:
                h, aux = stage(h, pos_offset=pos_offset // self.cum_strides[idx], return_aux=True)
                if aux is not None:
                    aux_terms.append(aux)
            else:
                h = stage(h, pos_offset=pos_offset // self.cum_strides[idx])
            if idx < n_stages - 1:
                skips.append(h)

        if self.direct_concat_proj is not None and self.direct_concat_norm is not None:
            raw_cat = x_in.reshape(B, M, S * C)
            h = h + self.direct_concat_norm(self.direct_concat_proj(raw_cat))
        if return_aux:
            fsq_aux = (sum(aux_terms) / len(aux_terms)) if aux_terms else None
            return h, skips, fsq_aux
        return h, skips

    def _run_backbone(
        self,
        z: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        cache_params: GenerationCache | None = None,
        return_taps: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        B, M, _ = z.shape
        device = z.device
        past_length = 0 if cache_params is None else cache_params.get_seq_length()
        key_length = past_length + M

        position_info = PositionInfo(
            position_ids=torch.arange(past_length, key_length, dtype=torch.long, device=device).unsqueeze(0)
        )
        if self.use_rope:
            position_info.rope_cos_sin = self._get_rope_cos_sin(key_length, position_info.position_ids)

        mask_in = attention_mask
        if (
            mask_in is None
            and past_length > 0
            and not (is_kernel_allowed(Kernel.flash_attention_2) or is_kernel_allowed(Kernel.flash_attention_3))
        ):
            mask_in = torch.ones((B, key_length), dtype=torch.bool, device=device)

        attention_mask_info = AttentionMaskInfo(attention_mask=mask_in)

        hidden_states = z
        if self.use_learned_absolute:
            hidden_states = hidden_states + self.wpe(position_info.position_ids)

        tapped: dict[int, torch.Tensor] = {}
        needed = set(self.cross_attn_tap_indices) if (return_taps and self.cross_attn_tap_indices is not None) else set()
        for li in range(self.config.num_layers):
            hidden_states = self.h[str(li)](
                hidden_states,
                cache_params=cache_params,
                attention_mask_info=attention_mask_info,
                position_info=position_info,
            )
            if li in needed:
                tapped[li] = hidden_states
        h_bb = self.ln_backbone(hidden_states)
        if not return_taps:
            return h_bb
        if self.cross_attn_tap_indices is not None and self.tap_norms is not None:
            n_dec = len(self.cross_attn_tap_indices)
            tap_outs = [
                h_bb if k == n_dec - 1 else self.tap_norms[k](tapped[li])
                for k, li in enumerate(self.cross_attn_tap_indices)
            ]
            return h_bb, tap_outs
        return h_bb, [h_bb]

    def _build_cross_attn_mems(self, h_bb: torch.Tensor, tap_outs: list[torch.Tensor]) -> torch.Tensor | list[torch.Tensor]:
        B = h_bb.size(0)
        if self.tap_bos is not None and self.cross_attn_tap_indices is not None:
            n_dec = len(self.cross_attn_tap_indices)
            mems: list[torch.Tensor] = []
            for k in range(n_dec):
                bos_k = self.bos_latent if k == n_dec - 1 else self.tap_bos[k]
                mems.append(torch.cat([bos_k.expand(B, 1, -1), tap_outs[k]], dim=1))
            return mems
        return torch.cat([self.bos_latent.expand(B, 1, -1), h_bb], dim=1)

    def _compute_mtp_loss(self, h_bb: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        B, T = input_ids.shape
        S = self.total_stride
        n_pred_chunks = (T // S) - 1
        if n_pred_chunks <= 0 or self.mtp_proj is None or self.mtp_norm is None:
            return h_bb.new_zeros(())
        mtp_h = self.mtp_proj(h_bb[:, :n_pred_chunks, :]).view(B, n_pred_chunks * S, self.config.d_local)
        mtp_h = self.mtp_norm(mtp_h)
        mtp_targets = input_ids[:, S : (n_pred_chunks + 1) * S]
        flat_h = mtp_h.reshape(-1, self.config.d_local)
        flat_t = mtp_targets.reshape(-1)
        n_tok = flat_t.numel()
        chunk_sz = 1024
        total_ce = flat_h.new_zeros((), dtype=torch.float32)
        w = self.wte.weight
        for start in range(0, n_tok, chunk_sz):
            end = min(start + chunk_sz, n_tok)
            logits_c = F.linear(flat_h[start:end], w)
            total_ce = total_ce + F.cross_entropy(logits_c.float(), flat_t[start:end], reduction="sum")
        return total_ce / float(n_tok)

    def _decode_strided_suffix(
        self,
        h_bb_buf: torch.Tensor,
        h_bb_buf_start: int,
        x_emb_buf: torch.Tensor,
        x_emb_buf_start: int,
        T: int,
        enc_lb_bb: int,
        dec_lb_bb: int,
        cross_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        cross_mem_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, _, C = x_emb_buf.shape
        S = self.total_stride
        n_stages = len(self.down_stages)
        pad_len = (S - (T % S)) % S
        L = T + pad_len
        M = L // S
        M_complete = T // S

        dec_start_bb = max(0, M - dec_lb_bb)
        enc_start_bb = max(0, dec_start_bb - enc_lb_bb) if dec_start_bb > 0 else 0
        enc_start_tok = enc_start_bb * S
        dec_start_tok = dec_start_bb * S

        x_win = x_emb_buf[:, enc_start_tok - x_emb_buf_start : T - x_emb_buf_start, :]
        if pad_len > 0:
            x_win = F.pad(x_win, (0, 0, 0, pad_len))

        M_dec = M - dec_start_bb
        L_dec = M_dec * S
        patch_pos = self.patch_pos_emb.repeat(1, M_dec + 1, 1)[:, 1 : L_dec + 1, :]
        fine_off = dec_start_tok - enc_start_tok

        if self.up_stages is None:
            h0_win = self.enc_pre(x_win, pos_offset=enc_start_tok)
            fine_src = (
                h0_win[:, fine_off : fine_off + L_dec, :]
                if self.config.use_unet_skips
                else x_win[:, fine_off : fine_off + L_dec, :]
            )
            fused = fine_src + patch_pos
        else:
            _, skips_enc = self._encode_strided(x_win, pos_offset=enc_start_tok)

            if dec_start_bb == 0:
                parts = [self.bos_latent.expand(B, 1, -1)]
                if M_complete > 0:
                    parts.append(h_bb_buf[:, 0 - h_bb_buf_start : M_complete - h_bb_buf_start, :])
                if pad_len > 0:
                    parts.append(torch.zeros(B, 1, self.embed_dim, device=x_emb_buf.device, dtype=x_emb_buf.dtype))
                dec_ctx = torch.cat(parts, dim=1)
            else:
                parts = [h_bb_buf[:, (dec_start_bb - 1) - h_bb_buf_start : M_complete - h_bb_buf_start, :]]
                if pad_len > 0:
                    parts.append(torch.zeros(B, 1, self.embed_dim, device=x_emb_buf.device, dtype=x_emb_buf.dtype))
                dec_ctx = torch.cat(parts, dim=1)

            mid_idx = 0
            cur_pos_off = dec_start_bb
            for k, stage in enumerate(self.up_stages):
                dec_ctx = stage(dec_ctx, pos_offset=cur_pos_off)
                cur_pos_off *= stage.stride
                res_idx = n_stages - 1 - k
                if res_idx > 0:
                    c_r = self.cum_strides[res_idx]
                    target_len = L_dec // c_r + 1
                    dec_ctx = dec_ctx[:, :target_len, :]
                    if self.config.use_unet_skips:
                        skip_enc = skips_enc[res_idx]
                        if dec_start_bb == 0:
                            bos_s = self.mid_skip_bos[mid_idx].expand(B, 1, -1)
                            skip_ext = torch.cat([bos_s, skip_enc], dim=1)
                        else:
                            enc_start_r = enc_start_tok // c_r
                            dec_start_r = dec_start_tok // c_r
                            off_r = (dec_start_r - 1) - enc_start_r
                            skip_ext = skip_enc[:, off_r : off_r + target_len, :]
                        gate = torch.sigmoid(self.mid_skip_gates[mid_idx](torch.cat([dec_ctx, skip_ext], dim=-1)))
                        dec_ctx = dec_ctx + gate * skip_ext
                        mid_idx += 1

            dec_ctx = dec_ctx[:, 1 : L_dec + 1, :]
            dec_ctx = dec_ctx + patch_pos

            fine_src = (
                skips_enc[0][:, fine_off : fine_off + L_dec, :]
                if self.config.use_unet_skips
                else x_win[:, fine_off : fine_off + L_dec, :]
            )
            gate = torch.sigmoid(self.fuse_gate(torch.cat([dec_ctx, fine_src], dim=-1)))
            fused = dec_ctx + gate * fine_src

        if isinstance(self.dec_post, CausalGlobalCrossAttentionStack):
            y = self.dec_post(fused, cached_kvs=cross_kvs, mem_mask=cross_mem_mask, pos_offset=dec_start_tok)
        else:
            y = self.dec_post(fused, pos_offset=dec_start_tok)
        last_idx = (T - 1) - dec_start_tok
        return self.ln_f(y[:, last_idx : last_idx + 1, :])

    def forward_from_embeddings(
        self,
        x_emb: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        return_aux: bool = False,
        return_h_bb: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Forward pass from raw token/byte embeddings (B, T, d_local) -> (B, T, d_local).

        Exposed separately so exact Jacobian causality tests can differentiate w.r.t. x_emb.
        """
        B, T, C = x_emb.shape
        S = self.total_stride

        if S == 1:
            h_local = self.enc_pre(x_emb)
            z = self.to_backbone(h_local)
            h_bb = self._run_backbone(z, attention_mask=attention_mask)
            y = self.dec_post(self.from_backbone(h_bb) + h_local)
            out = self.ln_f(y)
            if return_aux and return_h_bb:
                return out, None, h_bb
            if return_aux:
                return out, None
            if return_h_bb:
                return out, h_bb
            return out

        pad_len = (S - (T % S)) % S
        if pad_len > 0:
            x_in = F.pad(x_emb, (0, 0, 0, pad_len))
        else:
            x_in = x_emb
        L = T + pad_len
        M = L // S

        if return_aux:
            h, skips, fsq_aux = self._encode_strided(x_in, return_aux=True)
        else:
            h, skips = self._encode_strided(x_in)
            fsq_aux = None
        n_stages = len(self.down_stages)

        bb_mask = None
        if attention_mask is not None:
            am = F.pad(attention_mask, (0, pad_len), value=0) if pad_len > 0 else attention_mask
            bb_mask = am.view(B, M, S).amax(dim=-1)
        need_taps = self.cross_attn_tap_indices is not None
        if need_taps:
            h_bb, tap_outs = self._run_backbone(h, attention_mask=bb_mask, return_taps=True)
        else:
            h_bb = self._run_backbone(h, attention_mask=bb_mask)
            tap_outs = [h_bb]

        mem_global = self._build_cross_attn_mems(h_bb, tap_outs)
        patch_pos = self.patch_pos_emb.repeat(1, M + 1, 1)[:, 1 : L + 1, :]
        fine_src = skips[0] if self.config.use_unet_skips else x_in

        if self.up_stages is None:
            fused = fine_src + patch_pos
        else:
            dec_ctx = torch.cat([self.bos_latent.expand(B, 1, -1), h_bb], dim=1)
            mid_idx = 0
            for k, stage in enumerate(self.up_stages):
                dec_ctx = stage(dec_ctx)
                res_idx = n_stages - 1 - k
                if res_idx > 0:
                    target_len = L // self.cum_strides[res_idx] + 1
                    dec_ctx = dec_ctx[:, :target_len, :]
                    if self.config.use_unet_skips:
                        skip_enc = skips[res_idx]
                        bos_s = self.mid_skip_bos[mid_idx].expand(B, 1, -1)
                        skip_ext = torch.cat([bos_s, skip_enc], dim=1)
                        gate = torch.sigmoid(self.mid_skip_gates[mid_idx](torch.cat([dec_ctx, skip_ext], dim=-1)))
                        dec_ctx = dec_ctx + gate * skip_ext
                        mid_idx += 1

            dec_ctx = dec_ctx[:, 1 : L + 1, :]
            dec_ctx = dec_ctx + patch_pos
            gate = torch.sigmoid(self.fuse_gate(torch.cat([dec_ctx, fine_src], dim=-1)))
            fused = dec_ctx + gate * fine_src

        if isinstance(self.dec_post, CausalGlobalCrossAttentionStack):
            mem_mask = (
                torch.cat(
                    [torch.ones((B, 1), dtype=torch.bool, device=x_emb.device), bb_mask.to(torch.bool)], dim=1
                )
                if bb_mask is not None
                else None
            )
            y = self.dec_post(fused, mem=mem_global, mem_mask=mem_mask)
        else:
            y = self.dec_post(fused)
        if pad_len > 0:
            y = y[:, :T, :]
        out = self.ln_f(y)
        if return_aux and return_h_bb:
            return out, fsq_aux, h_bb
        if return_aux:
            return out, fsq_aux
        if return_h_bb:
            return out, h_bb
        return out

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        cache_params: GenerationCache | None = None,
        attention_mask_info: AttentionMaskInfo | None = None,
        position_info: PositionInfo | None = None,
    ) -> BaseModelOutputWithPast:
        assert not self.use_padding_free_transformer, (
            "use_padding_free_transformer=True is not supported for learned_tokenizer; set it to false."
        )
        assert input_ids is not None
        assert cache_params is None, (
            "Use LearnedTokenizerForCausalLM.generate() for KV-cached + bounded local lookback generation."
        )

        attention_mask_info, position_info = resolve_attention_and_position_info(attention_mask_info, position_info)
        attention_mask = attention_mask_info.attention_mask

        x_emb = self._embed_tokens(input_ids)
        need_fsq = self.training and self.config.fsq_contrastive_weight > 0.0
        need_mtp = self.training and (self.mtp_proj is not None) and (self.config.mtp_loss_weight > 0.0)
        fsq_con_loss = None
        mtp_loss = None
        if need_fsq and need_mtp:
            hidden_states, fsq_con_loss, h_bb = self.forward_from_embeddings(
                x_emb, attention_mask=attention_mask, return_aux=True, return_h_bb=True
            )
            mtp_loss = self._compute_mtp_loss(h_bb, input_ids)
        elif need_fsq:
            hidden_states, fsq_con_loss = self.forward_from_embeddings(
                x_emb, attention_mask=attention_mask, return_aux=True
            )
        elif need_mtp:
            hidden_states, h_bb = self.forward_from_embeddings(
                x_emb, attention_mask=attention_mask, return_h_bb=True
            )
            mtp_loss = self._compute_mtp_loss(h_bb, input_ids)
        else:
            hidden_states = self.forward_from_embeddings(x_emb, attention_mask=attention_mask)

        extra = get_extra_metrics()
        if fsq_con_loss is not None:
            extra[FSQ_CONTRASTIVE_LOSS] = (fsq_con_loss, 1.0)
        if mtp_loss is not None:
            extra[MTP_LOSS] = (mtp_loss, float(self.config.mtp_loss_weight))

        return BaseModelOutputWithPast(last_hidden_state=hidden_states, cache_params=None)
