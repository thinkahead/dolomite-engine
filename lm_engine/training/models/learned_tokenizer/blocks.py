# **************************************************
# Strictly Causal Local Tokenizer / Detokenizer Blocks
# **************************************************

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...modeling_utils import ParameterizedEmbedding, ParameterizedLinear
from ...parameter import mark_parameter_as_initialized


class LocalRMSNorm(nn.Module):
    """FSDP-2 & torch.compile-friendly RMSNorm in fp32 variance."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(dim))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        nn.init.ones_(self.weight)
        mark_parameter_as_initialized(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_fp32 = x.float()
        inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * inv_rms).to(orig_dtype) * self.weight


class LocalRotaryEmbedding(nn.Module):
    """Lightweight RoPE cache for local block-causal attention."""

    def __init__(self, head_dim: int, max_seq_len: int = 8192, base: float = 10000.0) -> None:
        super().__init__()
        assert head_dim % 2 == 0
        self.head_dim = head_dim
        self.base = base
        self.max_seq_len = max_seq_len
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        device = self.cos_cached.device if hasattr(self, "cos_cached") else None
        self.register_buffer("cos_cached", torch.empty(0, device=device), persistent=False)
        self.register_buffer("sin_cached", torch.empty(0, device=device), persistent=False)
        mark_parameter_as_initialized(self.cos_cached)
        mark_parameter_as_initialized(self.sin_cached)

    def _build_cache(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> None:
        inv_freq = 1.0 / (
            self.base ** (torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32) / self.head_dim)
        )
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.cos_cached = emb.cos().to(dtype)
        self.sin_cached = emb.sin().to(dtype)
        mark_parameter_as_initialized(self.cos_cached)
        mark_parameter_as_initialized(self.sin_cached)

    def forward(
        self, seq_len: int, device: torch.device, dtype: torch.dtype, pos_offset: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        need_len = pos_offset + seq_len
        if (
            self.cos_cached.numel() == 0
            or self.cos_cached.shape[0] < need_len
            or self.cos_cached.device != device
            or self.cos_cached.dtype != dtype
        ):
            self._build_cache(max(need_len, self.max_seq_len), device, dtype)
        return self.cos_cached[pos_offset:need_len], self.sin_cached[pos_offset:need_len]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _apply_local_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, T, D)
    sin = sin.unsqueeze(0).unsqueeze(0)
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


class CausalConv1d(nn.Module):
    """Strictly causal 1D convolution with left-padding = (kernel_size - stride).

    For input length L divisible by stride s, output index m depends ONLY on
    input indices <= (m + 1) * s - 1 (for stride=1: <= m).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        groups: int = 1,
        bias: bool = True,
        std: float = 0.02,
    ) -> None:
        super().__init__()
        assert kernel_size >= stride, f"kernel_size ({kernel_size}) must be >= stride ({stride})"
        self.left_pad = kernel_size - stride
        self.stride = stride
        self.std = std
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            groups=groups,
            bias=bias,
        )
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        nn.init.normal_(self.conv.weight, mean=0.0, std=self.std)
        mark_parameter_as_initialized(self.conv.weight)
        if self.conv.bias is not None:
            self.conv.bias.zero_()
            mark_parameter_as_initialized(self.conv.bias)

    def forward(self, x_btc: torch.Tensor) -> torch.Tensor:
        x = x_btc.transpose(1, 2)  # (B, C, T)
        if self.left_pad > 0:
            x = F.pad(x, (self.left_pad, 0))
        y = self.conv(x)
        return y.transpose(1, 2)


class CausalConvTranspose1d(nn.Module):
    """Strictly causal transposed 1D convolution (trimming right kernel_size - stride).

    Output index p depends ONLY on input indices <= p // stride.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        bias: bool = True,
        std: float = 0.02,
    ) -> None:
        super().__init__()
        assert kernel_size >= stride
        self.trim_right = kernel_size - stride
        self.stride = stride
        self.std = std
        self.deconv = nn.ConvTranspose1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            bias=bias,
        )
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        nn.init.normal_(self.deconv.weight, mean=0.0, std=self.std)
        mark_parameter_as_initialized(self.deconv.weight)
        if self.deconv.bias is not None:
            self.deconv.bias.zero_()
            mark_parameter_as_initialized(self.deconv.bias)

    def forward(self, x_btc: torch.Tensor) -> torch.Tensor:
        x = x_btc.transpose(1, 2)  # (B, C, M)
        y = self.deconv(x)  # (B, C_out, (M-1)*s + k)
        if self.trim_right > 0:
            y = y[:, :, : -self.trim_right]
        return y.transpose(1, 2)  # (B, M*s, C_out)


class CausalConvResBlock(nn.Module):
    """Pre-norm depthwise causal Conv1D + SwiGLU pointwise residual block."""

    def __init__(
        self,
        dim: int,
        kernel_size: int = 5,
        expansion: float = 2.0,
        dropout: float = 0.0,
        std: float = 0.02,
        res_std: float = 0.02,
    ) -> None:
        super().__init__()
        hidden = max(64, ((int(dim * expansion) + 63) // 64) * 64)
        self.norm = LocalRMSNorm(dim)
        self.dwconv = CausalConv1d(dim, dim, kernel_size=kernel_size, stride=1, groups=dim, bias=True, std=std)
        self.pw1 = ParameterizedLinear(dim, hidden, bias=False, std=std)
        self.pw2 = ParameterizedLinear(dim, hidden, bias=False, std=std)
        self.pw3 = ParameterizedLinear(hidden, dim, bias=False, std=res_std)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dwconv(self.norm(x))
        h = F.silu(self.pw1(h)) * self.pw2(h)
        return x + self.drop(self.pw3(h))


class LocalCausalAttentionBlock(nn.Module):
    """O(T*W) Block-Local Causal Self-Attention with QK-RMSNorm, Local RoPE, and SwiGLU MLP."""

    def __init__(
        self,
        dim: int,
        n_heads: int = 8,
        window_size: int = 16,
        dropout: float = 0.0,
        max_seq_len: int = 8192,
        std: float = 0.02,
        res_std: float = 0.02,
    ) -> None:
        super().__init__()
        while n_heads > 1 and dim % n_heads != 0:
            n_heads -= 1
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.window_size = window_size

        self.norm1 = LocalRMSNorm(dim)
        self.qkv = ParameterizedLinear(dim, 3 * dim, bias=False, std=std)
        self.q_norm = LocalRMSNorm(self.head_dim)
        self.k_norm = LocalRMSNorm(self.head_dim)
        self.proj = ParameterizedLinear(dim, dim, bias=False, std=res_std)
        self.rope = LocalRotaryEmbedding(self.head_dim, max_seq_len=max_seq_len)

        mlp_hidden = max(64, ((int(dim * 8 / 3) + 63) // 64) * 64)
        self.norm2 = LocalRMSNorm(dim)
        self.w1 = ParameterizedLinear(dim, mlp_hidden, bias=False, std=std)
        self.w2 = ParameterizedLinear(dim, mlp_hidden, bias=False, std=std)
        self.w3 = ParameterizedLinear(mlp_hidden, dim, bias=False, std=res_std)
        self.drop = nn.Dropout(dropout)

        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        device = self.block_mask.device if hasattr(self, "block_mask") else None
        q_idx = torch.arange(self.window_size, device=device).unsqueeze(1) + self.window_size
        k_idx = torch.arange(2 * self.window_size, device=device).unsqueeze(0)
        block_mask = (k_idx <= q_idx) & (k_idx > q_idx - self.window_size)
        self.register_buffer("block_mask", block_mask, persistent=False)
        mark_parameter_as_initialized(self.block_mask)

    def _local_attn(self, x: torch.Tensor, pos_offset: int = 0) -> torch.Tensor:
        B, T, C = x.shape
        W = self.window_size
        H = self.n_heads
        D = self.head_dim

        qkv = self.qkv(x).view(B, T, 3, H, D)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        cos, sin = self.rope(T, device=x.device, dtype=q.dtype, pos_offset=pos_offset)
        q, k = _apply_local_rope(q, k, cos, sin)

        if T <= W:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            return self.proj(out.transpose(1, 2).contiguous().view(B, T, C))

        pad_len = (W - (T % W)) % W
        if pad_len > 0:
            q = F.pad(q, (0, 0, 0, pad_len))
            k = F.pad(k, (0, 0, 0, pad_len))
            v = F.pad(v, (0, 0, 0, pad_len))

        T_pad = T + pad_len
        n_blocks = T_pad // W

        qb = q.view(B, H, n_blocks, W, D)
        kb = k.view(B, H, n_blocks, W, D)
        vb = v.view(B, H, n_blocks, W, D)

        k_prev = torch.cat([torch.zeros_like(kb[:, :, :1]), kb[:, :, :-1]], dim=2)
        v_prev = torch.cat([torch.zeros_like(vb[:, :, :1]), vb[:, :, :-1]], dim=2)
        k_win = torch.cat([k_prev, kb], dim=3)
        v_win = torch.cat([v_prev, vb], dim=3)

        mask = self.block_mask.to(device=x.device).unsqueeze(0).expand(n_blocks, -1, -1).clone()
        mask[0, :, :W] = False
        mask = mask.unsqueeze(0).unsqueeze(0)

        out = F.scaled_dot_product_attention(
            qb.reshape(B * H * n_blocks, 1, W, D),
            k_win.reshape(B * H * n_blocks, 1, 2 * W, D),
            v_win.reshape(B * H * n_blocks, 1, 2 * W, D),
            attn_mask=mask.expand(B, H, -1, -1, -1).reshape(B * H * n_blocks, 1, W, 2 * W),
        )
        out = out.view(B, H, T_pad, D)
        if pad_len > 0:
            out = out[:, :, :T, :]
        return self.proj(out.transpose(1, 2).contiguous().view(B, T, C))

    def forward(self, x: torch.Tensor, pos_offset: int = 0) -> torch.Tensor:
        x = x + self.drop(self._local_attn(self.norm1(x), pos_offset=pos_offset))
        h = self.norm2(x)
        x = x + self.drop(self.w3(F.silu(self.w1(h)) * self.w2(h)))
        return x


class LocalResidualStack(nn.Module):
    """Stack of strictly causal local blocks: pure 'conv', pure 'attn', or 'hybrid' (alternating)."""

    def __init__(
        self,
        dim: int,
        n_layers: int,
        block_type: str = "conv",
        kernel_size: int = 5,
        n_heads: int = 8,
        window_size: int = 16,
        dropout: float = 0.0,
        max_seq_len: int = 8192,
        std: float = 0.02,
        res_std: float = 0.02,
    ) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        for idx in range(n_layers):
            use_attn = (block_type == "attn") or (block_type == "hybrid" and (idx % 2 == 1))
            if use_attn:
                blocks.append(
                    LocalCausalAttentionBlock(
                        dim=dim,
                        n_heads=n_heads,
                        window_size=window_size,
                        dropout=dropout,
                        max_seq_len=max_seq_len,
                        std=std,
                        res_std=res_std,
                    )
                )
            else:
                blocks.append(
                    CausalConvResBlock(
                        dim=dim,
                        kernel_size=kernel_size,
                        dropout=dropout,
                        std=std,
                        res_std=res_std,
                    )
                )
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x: torch.Tensor, pos_offset: int = 0) -> torch.Tensor:
        for blk in self.blocks:
            if isinstance(blk, LocalCausalAttentionBlock):
                x = blk(x, pos_offset=pos_offset)
            else:
                x = blk(x)
        return x


class LightFSQCodebook(nn.Module):
    """Per-level Finite Scalar Quantization codebook (strictly pointwise in time, zero future leakage)."""

    def __init__(
        self,
        dim: int,
        levels: list[int] | tuple[int, ...] = (8, 8, 8, 8, 4),
        continuous_alpha: float = 0.05,
        contrastive_weight: float = 0.0,
        contrastive_temp: float = 0.5,
        contrastive_max_samples: int = 256,
        std: float = 0.02,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.levels = tuple(int(v) for v in levels)
        self.d_q = len(self.levels)
        self.codebook_size = math.prod(self.levels)
        self.continuous_alpha = float(continuous_alpha)
        self.contrastive_weight = float(contrastive_weight)
        self.contrastive_temp = float(contrastive_temp)
        self.contrastive_max_samples = int(contrastive_max_samples)

        self.norm_in = LocalRMSNorm(dim)
        self.proj_down = ParameterizedLinear(dim, self.d_q, bias=True, std=std)
        self.proj_up = ParameterizedLinear(self.d_q, dim, bias=False, std=std)
        self.code_emb = ParameterizedEmbedding(self.codebook_size, dim, std=std)
        self.norm_out = LocalRMSNorm(dim)

        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        device = self.half_w.device if hasattr(self, "half_w") else None
        half_w = torch.tensor([(lv - 1) / 2.0 for lv in self.levels], dtype=torch.float32, device=device)
        offset = torch.tensor([0.5 if lv % 2 == 0 else 0.0 for lv in self.levels], dtype=torch.float32, device=device)
        radices: list[int] = []
        r = 1
        for lv in self.levels:
            radices.append(r)
            r *= lv
        self.register_buffer("half_w", half_w, persistent=False)
        self.register_buffer("offset", offset, persistent=False)
        self.register_buffer("radices", torch.tensor(radices, dtype=torch.long, device=device), persistent=False)
        mark_parameter_as_initialized(self.half_w)
        mark_parameter_as_initialized(self.offset)
        mark_parameter_as_initialized(self.radices)

    def _contrastive_uniformity_loss(self, x: torch.Tensor) -> torch.Tensor:
        z = x.float().reshape(-1, self.dim)
        N = z.size(0)
        if N <= 1:
            return z.new_zeros(())
        if N > self.contrastive_max_samples:
            idx = torch.randperm(N, device=z.device)[: self.contrastive_max_samples]
            z = z[idx]
            N = self.contrastive_max_samples
        v = F.normalize(z, dim=-1, eps=1e-6)
        sim = v @ v.T
        eye = torch.eye(N, dtype=torch.bool, device=z.device)
        logits = (2.0 * (sim - 1.0) / self.contrastive_temp).masked_fill(eye, -1e9)
        return torch.logsumexp(logits.reshape(-1), dim=0) - math.log(N * (N - 1))

    def forward(
        self, x: torch.Tensor, return_aux: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        u = self.proj_down(self.norm_in(x))
        hw = self.half_w.to(device=u.device, dtype=u.dtype)
        off = self.offset.to(device=u.device, dtype=u.dtype)
        bounded = torch.tanh(u) * hw
        quantized = torch.round(bounded + off) - off
        q_ste = bounded + (quantized - bounded).detach()

        with torch.no_grad():
            digits = torch.round(quantized + hw).to(torch.long)
            for j, lv in enumerate(self.levels):
                digits[..., j].clamp_(0, lv - 1)
            code_ids = (digits * self.radices.to(device=u.device)).sum(dim=-1)

        tok_emb = self.proj_up(q_ste / hw.clamp(min=1.0)) + self.code_emb(code_ids)
        if self.continuous_alpha > 0.0:
            tok_emb = tok_emb + self.continuous_alpha * x
        out = self.norm_out(tok_emb)
        if return_aux:
            aux = (
                self.contrastive_weight * self._contrastive_uniformity_loss(x)
                if (self.training and self.contrastive_weight > 0.0)
                else None
            )
            return out, aux
        return out


class DownsampleStage(nn.Module):
    """Strictly causal strided downsampling with order-preserving channel-concatenation skip."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        stride: int,
        kernel_size: int = 4,
        use_conv: bool = True,
        post_layers: int = 1,
        block_type: str = "conv",
        res_kernel_size: int = 5,
        n_heads: int = 8,
        window_size: int = 16,
        dropout: float = 0.0,
        max_seq_len: int = 8192,
        std: float = 0.02,
        res_std: float = 0.02,
        fsq_levels: list[int] | tuple[int, ...] | None = None,
        fsq_alpha: float = 0.05,
        fsq_contrastive_weight: float = 0.0,
        fsq_contrastive_temp: float = 0.5,
        fsq_contrastive_max_samples: int = 256,
    ) -> None:
        super().__init__()
        self.stride = stride
        self.norm = LocalRMSNorm(in_dim)
        self.conv = (
            CausalConv1d(in_dim, out_dim, kernel_size=kernel_size, stride=stride, bias=True, std=std)
            if use_conv
            else None
        )
        self.concat_proj = ParameterizedLinear(in_dim * stride, out_dim, bias=False, std=std)
        self.post = LocalResidualStack(
            dim=out_dim,
            n_layers=post_layers,
            block_type=block_type,
            kernel_size=res_kernel_size,
            n_heads=n_heads,
            window_size=window_size,
            dropout=dropout,
            max_seq_len=max_seq_len,
            std=std,
            res_std=res_std,
        )
        self.fsq = (
            LightFSQCodebook(
                out_dim,
                levels=fsq_levels,
                continuous_alpha=fsq_alpha,
                contrastive_weight=fsq_contrastive_weight,
                contrastive_temp=fsq_contrastive_temp,
                contrastive_max_samples=fsq_contrastive_max_samples,
                std=std,
            )
            if fsq_levels is not None
            else None
        )

    def forward(
        self, x: torch.Tensor, pos_offset: int = 0, return_aux: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        B, T, C = x.shape
        assert T % self.stride == 0, f"Length {T} must be divisible by stride {self.stride}"
        skip = self.concat_proj(x.reshape(B, T // self.stride, self.stride * C))
        h = self.conv(self.norm(x)) + skip if self.conv is not None else skip
        h = self.post(h, pos_offset=pos_offset // self.stride)
        aux = None
        if self.fsq is not None:
            if return_aux:
                h, aux = self.fsq(h, return_aux=True)
            else:
                h = self.fsq(h)
        if return_aux:
            return h, aux
        return h


class UpsampleStage(nn.Module):
    """Strictly causal strided upsampling (CausalConvTranspose1d + per-offset linear skip)."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        stride: int,
        kernel_size: int = 4,
        use_conv: bool = True,
        post_layers: int = 1,
        block_type: str = "conv",
        res_kernel_size: int = 5,
        n_heads: int = 8,
        window_size: int = 16,
        dropout: float = 0.0,
        max_seq_len: int = 8192,
        std: float = 0.02,
        res_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.stride = stride
        self.norm = LocalRMSNorm(in_dim)
        self.deconv = (
            CausalConvTranspose1d(in_dim, out_dim, kernel_size=kernel_size, stride=stride, bias=True, std=std)
            if use_conv
            else None
        )
        self.skip_proj = ParameterizedLinear(in_dim, out_dim * stride, bias=False, std=std)
        self.post = LocalResidualStack(
            dim=out_dim,
            n_layers=post_layers,
            block_type=block_type,
            kernel_size=res_kernel_size,
            n_heads=n_heads,
            window_size=window_size,
            dropout=dropout,
            max_seq_len=max_seq_len,
            std=std,
            res_std=res_std,
        )

    def forward(self, x: torch.Tensor, pos_offset: int = 0) -> torch.Tensor:
        B, M, _ = x.shape
        skip = self.skip_proj(x).view(B, M * self.stride, -1)
        h = self.deconv(self.norm(x)) + skip if self.deconv is not None else skip
        return self.post(h, pos_offset=pos_offset * self.stride)


class CausalGlobalCrossAttentionBlock(nn.Module):
    """Strictly causal fine-to-coarse decoder block at s=1 resolution."""

    def __init__(
        self,
        d_local: int,
        d_global: int,
        total_stride: int,
        local_block_type: str = "attn",
        kernel_size: int = 5,
        n_heads: int = 8,
        window_size: int = 64,
        dropout: float = 0.0,
        max_seq_len: int = 16384,
        std: float = 0.02,
        res_std: float = 0.02,
    ) -> None:
        super().__init__()
        while n_heads > 1 and d_local % n_heads != 0:
            n_heads -= 1
        self.d_local = d_local
        self.d_global = d_global
        self.total_stride = total_stride
        self.n_heads = n_heads
        self.head_dim = d_local // n_heads

        if local_block_type == "conv":
            self.local_block: nn.Module = CausalConvResBlock(
                dim=d_local, kernel_size=kernel_size, dropout=dropout, std=std, res_std=res_std
            )
        else:
            self.local_block = LocalCausalAttentionBlock(
                dim=d_local,
                n_heads=n_heads,
                window_size=window_size,
                dropout=dropout,
                max_seq_len=max_seq_len,
                std=std,
                res_std=res_std,
            )

        self.norm_q = LocalRMSNorm(d_local)
        self.norm_kv = LocalRMSNorm(d_global)
        self.q_proj = ParameterizedLinear(d_local, d_local, bias=False, std=std)
        self.k_proj = ParameterizedLinear(d_global, d_local, bias=False, std=std)
        self.v_proj = ParameterizedLinear(d_global, d_local, bias=False, std=std)
        self.q_norm = LocalRMSNorm(self.head_dim)
        self.k_norm = LocalRMSNorm(self.head_dim)
        self.o_proj = ParameterizedLinear(d_local, d_local, bias=False, std=res_std)
        self.rope = LocalRotaryEmbedding(self.head_dim, max_seq_len=max_seq_len + total_stride + 8)

        mlp_hidden = max(64, ((int(d_local * 8 / 3) + 63) // 64) * 64)
        self.norm_mlp = LocalRMSNorm(d_local)
        self.w1 = ParameterizedLinear(d_local, mlp_hidden, bias=False, std=std)
        self.w2 = ParameterizedLinear(d_local, mlp_hidden, bias=False, std=std)
        self.w3 = ParameterizedLinear(mlp_hidden, d_local, bias=False, std=res_std)
        self.drop = nn.Dropout(dropout)

    def project_kv(self, mem: torch.Tensor, k_start_slot: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        B, K, _ = mem.shape
        H, hd, S = self.n_heads, self.head_dim, self.total_stride
        m_norm = self.norm_kv(mem)
        k = self.k_norm(self.k_proj(m_norm).view(B, K, H, hd)).transpose(1, 2)
        v = self.v_proj(m_norm).view(B, K, H, hd).transpose(1, 2)
        k_pos = torch.arange(k_start_slot, k_start_slot + K, device=mem.device) * S
        max_pos = int((k_start_slot + K - 1) * S) + 1 if K > 0 else 1
        cos_all, sin_all = self.rope(max_pos, device=mem.device, dtype=k.dtype)
        cos_k = cos_all[k_pos].unsqueeze(0).unsqueeze(0)
        sin_k = sin_all[k_pos].unsqueeze(0).unsqueeze(0)
        k = (k * cos_k) + (_rotate_half(k) * sin_k)
        return k, v

    def _cross_attn(
        self,
        x: torch.Tensor,
        mem: torch.Tensor | None = None,
        cached_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        mem_mask: torch.Tensor | None = None,
        pos_offset: int = 0,
    ) -> torch.Tensor:
        B, L, D = x.shape
        H, hd, S = self.n_heads, self.head_dim, self.total_stride

        q = self.q_norm(self.q_proj(self.norm_q(x)).view(B, L, H, hd)).transpose(1, 2)
        cos_q, sin_q = self.rope(L, device=x.device, dtype=q.dtype, pos_offset=pos_offset + 1)
        q = (q * cos_q.unsqueeze(0).unsqueeze(0)) + (_rotate_half(q) * sin_q.unsqueeze(0).unsqueeze(0))

        if cached_kv is not None:
            k, v = cached_kv
            M_plus_1 = k.shape[2]
        else:
            assert mem is not None
            k, v = self.project_kv(mem, k_start_slot=0)
            M_plus_1 = k.shape[2]

        if pos_offset == 0 and L == (M_plus_1 - 1) * S:
            q_pad = F.pad(q, (0, 0, 1, S - 1))
            q_gqa = q_pad.view(B, H, M_plus_1, S, hd).transpose(2, 3).reshape(B, H * S, M_plus_1, hd)
            if mem_mask is None:
                out_gqa = F.scaled_dot_product_attention(q_gqa, k, v, is_causal=True, enable_gqa=True)
            else:
                tril = torch.ones((M_plus_1, M_plus_1), dtype=torch.bool, device=x.device).tril()
                mask = (tril.unsqueeze(0) & mem_mask.to(torch.bool).unsqueeze(1)).unsqueeze(1)
                out_gqa = F.scaled_dot_product_attention(q_gqa, k, v, attn_mask=mask, enable_gqa=True)
            out = out_gqa.view(B, H, S, M_plus_1, hd).transpose(2, 3).reshape(B, H, M_plus_1 * S, hd)
            out = out[:, :, 1 : L + 1, :]
        else:
            allowed_m = (torch.arange(pos_offset, pos_offset + L, device=x.device) + 1) // S
            m_idx = torch.arange(M_plus_1, device=x.device)
            mask = m_idx.unsqueeze(0) <= allowed_m.unsqueeze(1)
            if mem_mask is not None:
                mask = mask.unsqueeze(0) & mem_mask.to(torch.bool).unsqueeze(1)
                mask = mask.unsqueeze(1)
            else:
                mask = mask.unsqueeze(0).unsqueeze(0)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

        return self.o_proj(out.transpose(1, 2).contiguous().view(B, L, D))

    def forward(
        self,
        x: torch.Tensor,
        mem: torch.Tensor | None = None,
        cached_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        mem_mask: torch.Tensor | None = None,
        pos_offset: int = 0,
    ) -> torch.Tensor:
        if isinstance(self.local_block, LocalCausalAttentionBlock):
            x = self.local_block(x, pos_offset=pos_offset)
        else:
            x = self.local_block(x)
        x = x + self.drop(
            self._cross_attn(x, mem=mem, cached_kv=cached_kv, mem_mask=mem_mask, pos_offset=pos_offset)
        )
        h = self.norm_mlp(x)
        x = x + self.drop(self.w3(F.silu(self.w1(h)) * self.w2(h)))
        return x


class CausalGlobalCrossAttentionStack(nn.Module):
    """Stack of alternating Conv/LocalAttn + Global Cross-Attention decoder blocks at s=1."""

    def __init__(
        self,
        d_local: int,
        d_global: int,
        n_layers: int,
        total_stride: int,
        block_type: str = "hybrid",
        kernel_size: int = 5,
        n_heads: int = 8,
        window_size: int = 64,
        dropout: float = 0.0,
        max_seq_len: int = 16384,
        std: float = 0.02,
        res_std: float = 0.02,
    ) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        for idx in range(n_layers):
            use_attn = (block_type == "attn") or (block_type == "hybrid" and (idx % 2 == 1))
            blocks.append(
                CausalGlobalCrossAttentionBlock(
                    d_local=d_local,
                    d_global=d_global,
                    total_stride=total_stride,
                    local_block_type="attn" if use_attn else "conv",
                    kernel_size=kernel_size,
                    n_heads=n_heads,
                    window_size=window_size,
                    dropout=dropout,
                    max_seq_len=max_seq_len,
                    std=std,
                    res_std=res_std,
                )
            )
        self.blocks = nn.ModuleList(blocks)

    def forward(
        self,
        x: torch.Tensor,
        mem: torch.Tensor | list[torch.Tensor] | None = None,
        cached_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        mem_mask: torch.Tensor | None = None,
        pos_offset: int = 0,
    ) -> torch.Tensor:
        for i, blk in enumerate(self.blocks):
            ckv = cached_kvs[i] if cached_kvs is not None else None
            mem_i = mem[i] if isinstance(mem, list) else mem
            x = blk(x, mem=mem_i, cached_kv=ckv, mem_mask=mem_mask, pos_offset=pos_offset)
        return x
