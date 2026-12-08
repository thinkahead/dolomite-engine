# **************************************************
# Learned Tokenizer CausalLM Model
# **************************************************

from __future__ import annotations

import torch
import torch.nn.functional as F

from ...generation_cache import GenerationCache
from ...mixins import CausalLMModelMixin
from ...modeling_utils import AttentionMaskInfo, LMHead
from ...utils import disable_generation_cache, enable_generation_cache
from .base import LearnedTokenizerModel, LearnedTokenizerPreTrainedModel
from .blocks import CausalGlobalCrossAttentionStack
from .config import LearnedTokenizerConfig


def _sample_next_token(
    lm_logits: torch.Tensor,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
) -> torch.Tensor:
    if temperature == 0:
        return lm_logits.argmax(dim=-1, keepdim=True)
    lm_logits = lm_logits / temperature
    if top_k is not None and top_k < lm_logits.size(-1):
        thresh = lm_logits.topk(k=top_k)[0][:, -1:]
        lm_logits = lm_logits.masked_fill(lm_logits < thresh, -float("inf"))
    if top_p is not None:
        sorted_logits, sorted_idx = lm_logits.sort(descending=True)
        cum_probs = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        remove = cum_probs > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        mask = remove.scatter(1, sorted_idx, remove)
        lm_logits = lm_logits.masked_fill(mask, -float("inf"))
    probs = F.softmax(lm_logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


class LearnedTokenizerForCausalLM(LearnedTokenizerPreTrainedModel, CausalLMModelMixin):
    base_model_class = LearnedTokenizerModel

    def _init_model(self, config: LearnedTokenizerConfig, **kwargs) -> None:
        self.vocab_size = config.vocab_size
        self.transformer = self.base_model_class(config, **kwargs)

        if self.is_last_stage:
            if not self._tied_word_embeddings:
                self.lm_head = LMHead(
                    self.vocab_size,
                    config.d_local,
                    std=config.initializer_range,
                    use_padding_free_transformer=self.use_padding_free_transformer,
                    sequence_parallel=self.sequence_parallel,
                )

            self.m_width = config.m_width

    def _compute_lm_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        lm_logits = (
            LMHead.compute_with_weight(
                x=hidden_states,
                weight=self.transformer.wte.weight,
                use_padding_free_transformer=self.use_padding_free_transformer,
                sequence_parallel=self.sequence_parallel,
                tp_mesh=self.tp_mesh if self.is_tp_enabled else None,
            )
            if self._tied_word_embeddings
            else self.lm_head(hidden_states)
        )
        if self.m_width is not None:
            lm_logits = lm_logits * (1 / self.m_width)
        return lm_logits

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        max_new_tokens: int | None = None,
        max_length: int | None = None,
        temperature: float = 0.0,
        top_k: int | None = None,
        top_p: float | None = None,
        stopping_criteria=None,
        eos_token_id: int | list[int] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Exact KV-cached autoregressive generation (compatible with LLMAdapter_HF & lm-eval-harness).

        Uses `GenerationCache` for the Transformer backbone plus exact bounded local receptive-field
        suffix windows for `enc_pre` / `down_stages` / `up_stages` / `dec_post`.
        """
        pad_token_id = kwargs.pop("pad_token_id", self.pad_token_id)
        if eos_token_id is None:
            eos_token_id = self.eos_token_id
        if pad_token_id is None:
            pad_token_id = eos_token_id[0] if isinstance(eos_token_id, (list, tuple)) else eos_token_id
        if pad_token_id is None:
            pad_token_id = 0
        use_cache = kwargs.pop("use_cache", True)
        if use_cache is None:
            use_cache = True
        if "do_sample" in kwargs:
            if kwargs.pop("do_sample") and temperature == 0:
                temperature = 1.0
            else:
                temperature = 0.0

        if max_new_tokens is None:
            if max_length is not None:
                max_new_tokens = max(0, int(max_length) - input_ids.size(1))
            else:
                max_new_tokens = 20
        max_new_tokens = int(max_new_tokens)
        if max_new_tokens <= 0:
            return input_ids

        if eos_token_id is None:
            eos_ids: list[int] = []
        elif isinstance(eos_token_id, int):
            eos_ids = [eos_token_id]
        else:
            eos_ids = [int(x) for x in eos_token_id]

        generated = input_ids
        B, T0 = generated.shape
        finished = torch.zeros(B, dtype=torch.bool, device=generated.device)
        tr = self.transformer
        S = tr.total_stride
        max_ctx = self.config.max_position_embeddings * S

        if (not use_cache) or (T0 > max_ctx):
            with disable_generation_cache():
                for _ in range(max_new_tokens):
                    cur_in = generated[:, -max_ctx:] if generated.size(1) > max_ctx else generated
                    cur_am = (
                        attention_mask[:, -max_ctx:]
                        if (attention_mask is not None and attention_mask.size(1) > max_ctx)
                        else attention_mask
                    )
                    out = self(input_ids=cur_in, attention_mask_info=AttentionMaskInfo(attention_mask=cur_am))
                    next_token = _sample_next_token(out.logits[:, -1, :], temperature, top_k, top_p)
                    if eos_ids:
                        next_token = torch.where(
                            finished.unsqueeze(-1),
                            torch.full_like(next_token, int(pad_token_id)),
                            next_token,
                        )
                    generated = torch.cat([generated, next_token], dim=-1)
                    if attention_mask is not None:
                        attention_mask = torch.cat(
                            [attention_mask, (~finished).to(attention_mask.dtype).unsqueeze(-1)],
                            dim=-1,
                        )
                    if eos_ids:
                        hit_eos = torch.zeros(B, dtype=torch.bool, device=generated.device)
                        for eid in eos_ids:
                            hit_eos |= next_token.squeeze(-1) == eid
                        finished |= hit_eos
                        if finished.all():
                            break
                    if stopping_criteria is not None:
                        stop_res = stopping_criteria(generated, None)
                        if isinstance(stop_res, torch.Tensor):
                            if stop_res.all().item():
                                break
                        elif stop_res:
                            break
            return generated

        with enable_generation_cache():
            bb_cache = GenerationCache()
            enc_lb, dec_lb = tr._get_local_lookbacks()
            x_emb0 = tr._embed_tokens(generated)
            cache_active = True

            if S == 1:
                h_local0 = tr.enc_pre(x_emb0)
                z0 = tr.to_backbone(h_local0)
                h_bb0 = tr._run_backbone(z0, attention_mask=attention_mask, cache_params=bb_cache)
                dec_in0 = tr.from_backbone(h_bb0) + h_local0
                x_keep = enc_lb + 1 if enc_lb > 0 else 0
                d_keep = dec_lb + 1
                x_buf = x_emb0[:, -x_keep:, :] if x_keep > 0 else None
                dec_in_buf = dec_in0[:, -d_keep:, :]
                dec_off = max(0, T0 - dec_in_buf.size(1))
                y_last = tr.dec_post(dec_in_buf, pos_offset=dec_off)[:, -1:, :] if dec_lb > 0 else dec_in_buf[:, -1:, :]
                lm_logits = self._compute_lm_logits(tr.ln_f(y_last))[:, 0, :]
            else:
                enc_lb_bb, dec_lb_bb = enc_lb, dec_lb
                h_bb_keep = dec_lb_bb + 2
                x_keep_tok = (dec_lb_bb + enc_lb_bb + 2) * S
                M0 = T0 // S
                use_cross_kv = isinstance(tr.dec_post, CausalGlobalCrossAttentionStack)
                need_taps = use_cross_kv and (tr.cross_attn_tap_indices is not None)
                if M0 > 0:
                    z0, _ = tr._encode_strided(x_emb0[:, : M0 * S, :])
                    bb_am = (
                        attention_mask[:, : M0 * S].view(B, M0, S).amax(dim=-1)
                        if attention_mask is not None
                        else None
                    )
                    if need_taps:
                        h_bb0, tap_outs0 = tr._run_backbone(
                            z0, attention_mask=bb_am, cache_params=bb_cache, return_taps=True
                        )
                    else:
                        h_bb0 = tr._run_backbone(z0, attention_mask=bb_am, cache_params=bb_cache)
                        tap_outs0 = [h_bb0]
                    h_bb_buf_start = max(0, M0 - h_bb_keep)
                    h_bb_buf = h_bb0[:, h_bb_buf_start:, :]
                else:
                    bb_am = (
                        torch.empty((B, 0), dtype=attention_mask.dtype, device=generated.device)
                        if attention_mask is not None
                        else None
                    )
                    h_bb_buf_start = 0
                    h_bb_buf = torch.empty((B, 0, tr.embed_dim), dtype=x_emb0.dtype, device=x_emb0.device)
                    tap_outs0 = None

                if use_cross_kv:
                    if need_taps and tr.tap_bos is not None:
                        n_dec = len(tr.dec_post.blocks)
                        cross_kvs = []
                        for idx_c, blk in enumerate(tr.dec_post.blocks):
                            bos_c = tr.bos_latent if idx_c == n_dec - 1 else tr.tap_bos[idx_c]
                            mem_c = (
                                torch.cat([bos_c.expand(B, 1, -1), tap_outs0[idx_c]], dim=1)
                                if M0 > 0
                                else bos_c.expand(B, 1, -1)
                            )
                            cross_kvs.append(blk.project_kv(mem_c, k_start_slot=0))
                    else:
                        mem0 = (
                            torch.cat([tr.bos_latent.expand(B, 1, -1), h_bb0], dim=1)
                            if M0 > 0
                            else tr.bos_latent.expand(B, 1, -1)
                        )
                        cross_kvs = [blk.project_kv(mem0, k_start_slot=0) for blk in tr.dec_post.blocks]
                    cross_mem_mask = (
                        torch.cat(
                            [torch.ones((B, 1), dtype=torch.bool, device=generated.device), bb_am.to(torch.bool)],
                            dim=1,
                        )
                        if bb_am is not None
                        else None
                    )
                else:
                    cross_kvs = None
                    cross_mem_mask = None

                x_emb_buf_start = max(0, T0 - x_keep_tok)
                x_emb_buf = x_emb0[:, x_emb_buf_start:, :]
                h_last = tr._decode_strided_suffix(
                    h_bb_buf,
                    h_bb_buf_start,
                    x_emb_buf,
                    x_emb_buf_start,
                    T0,
                    enc_lb_bb,
                    dec_lb_bb,
                    cross_kvs=cross_kvs,
                    cross_mem_mask=cross_mem_mask,
                )
                lm_logits = self._compute_lm_logits(h_last)[:, 0, :]

            for step in range(max_new_tokens):
                next_token = _sample_next_token(lm_logits, temperature, top_k, top_p)
                if eos_ids:
                    next_token = torch.where(
                        finished.unsqueeze(-1),
                        torch.full_like(next_token, int(pad_token_id)),
                        next_token,
                    )
                generated = torch.cat([generated, next_token], dim=-1)
                if attention_mask is not None:
                    attention_mask = torch.cat(
                        [attention_mask, (~finished).to(attention_mask.dtype).unsqueeze(-1)],
                        dim=-1,
                    )

                if eos_ids:
                    hit_eos = torch.zeros(B, dtype=torch.bool, device=generated.device)
                    for eid in eos_ids:
                        hit_eos |= next_token.squeeze(-1) == eid
                    finished |= hit_eos
                    if finished.all():
                        break
                if stopping_criteria is not None:
                    stop_res = stopping_criteria(generated, None)
                    if isinstance(stop_res, torch.Tensor):
                        if stop_res.all().item():
                            break
                    elif stop_res:
                        break

                if step + 1 == max_new_tokens:
                    break

                T = generated.size(1)
                if cache_active and T > max_ctx:
                    cache_active = False

                if not cache_active:
                    with disable_generation_cache():
                        cur_in = generated[:, -max_ctx:]
                        cur_am = attention_mask[:, -max_ctx:] if attention_mask is not None else None
                        out = self(input_ids=cur_in, attention_mask_info=AttentionMaskInfo(attention_mask=cur_am))
                        lm_logits = out.logits[:, -1, :]
                    continue

                x_new = tr._embed_tokens(next_token)
                if S == 1:
                    if enc_lb > 0:
                        x_buf = torch.cat([x_buf, x_new], dim=1)[:, -x_keep:, :]
                        h_local_new = tr.enc_pre(x_buf, pos_offset=T - x_buf.size(1))[:, -1:, :]
                    else:
                        h_local_new = x_new
                    z_new = tr.to_backbone(h_local_new)
                    h_bb_new = tr._run_backbone(z_new, attention_mask=attention_mask, cache_params=bb_cache)
                    dec_in_new = tr.from_backbone(h_bb_new) + h_local_new
                    if dec_lb > 0:
                        dec_in_buf = torch.cat([dec_in_buf, dec_in_new], dim=1)[:, -d_keep:, :]
                        y_last = tr.dec_post(dec_in_buf, pos_offset=T - dec_in_buf.size(1))[:, -1:, :]
                    else:
                        y_last = dec_in_new
                    lm_logits = self._compute_lm_logits(tr.ln_f(y_last))[:, 0, :]
                else:
                    x_emb_buf = torch.cat([x_emb_buf, x_new], dim=1)
                    if x_emb_buf.size(1) > x_keep_tok:
                        drop = x_emb_buf.size(1) - x_keep_tok
                        x_emb_buf = x_emb_buf[:, drop:, :]
                        x_emb_buf_start += drop

                    if T % S == 0:
                        M_complete = T // S
                        enc_start_bb = max(0, (M_complete - 1) - enc_lb_bb)
                        enc_start_tok = enc_start_bb * S
                        x_chunk_win = x_emb_buf[:, enc_start_tok - x_emb_buf_start : T - x_emb_buf_start, :]
                        z_win, _ = tr._encode_strided(x_chunk_win, pos_offset=enc_start_tok)
                        z_new = z_win[:, -1:, :]
                        if bb_am is not None:
                            new_bb_am = attention_mask[:, T - S : T].amax(dim=-1, keepdim=True)
                            bb_am = torch.cat([bb_am, new_bb_am], dim=1)
                        if need_taps:
                            h_bb_new, tap_outs_new = tr._run_backbone(
                                z_new, attention_mask=bb_am, cache_params=bb_cache, return_taps=True
                            )
                        else:
                            h_bb_new = tr._run_backbone(z_new, attention_mask=bb_am, cache_params=bb_cache)
                            tap_outs_new = None
                        if use_cross_kv:
                            for idx_c, blk_c in enumerate(tr.dec_post.blocks):
                                mem_step = tap_outs_new[idx_c] if (need_taps and tap_outs_new is not None) else h_bb_new
                                kn, vn = blk_c.project_kv(mem_step, k_start_slot=M_complete)
                                cross_kvs[idx_c] = (
                                    torch.cat([cross_kvs[idx_c][0], kn], dim=2),
                                    torch.cat([cross_kvs[idx_c][1], vn], dim=2),
                                )
                            if cross_mem_mask is not None:
                                cross_mem_mask = torch.cat([cross_mem_mask, new_bb_am.to(torch.bool)], dim=1)
                        h_bb_buf = torch.cat([h_bb_buf, h_bb_new], dim=1)
                        if h_bb_buf.size(1) > h_bb_keep:
                            drop_bb = h_bb_buf.size(1) - h_bb_keep
                            h_bb_buf = h_bb_buf[:, drop_bb:, :]
                            h_bb_buf_start += drop_bb

                    h_last = tr._decode_strided_suffix(
                        h_bb_buf,
                        h_bb_buf_start,
                        x_emb_buf,
                        x_emb_buf_start,
                        T,
                        enc_lb_bb,
                        dec_lb_bb,
                        cross_kvs=cross_kvs,
                        cross_mem_mask=cross_mem_mask,
                    )
                    lm_logits = self._compute_lm_logits(h_last)[:, 0, :]

        return generated
