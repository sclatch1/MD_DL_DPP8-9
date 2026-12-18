"""Transformer classifier for long sequences of molecular atom coordinates."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------
# Rotary embeddings
# ------------------------------------------------------------


class RotaryEmbedding(nn.Module):
    """Generate sinusoidal rotary embeddings for attention head positions."""

    def __init__(self, dim, base=10000):
        super().__init__()

        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2).float() / dim)
        )
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, seq_len, device):
        t = torch.arange(seq_len, device=device).float()
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos()[None, :, None, :], emb.sin()[None, :, None, :]


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary(x, cos, sin):
    return (x * cos) + (rotate_half(x) * sin)


# ------------------------------------------------------------
# RMSNorm (better than LayerNorm for transformers++)
# ------------------------------------------------------------


class RMSNorm(nn.Module):
    """Root-mean-square normalization used by transformer blocks."""

    def __init__(self, dim, eps=1e-8):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(norm + self.eps)
        return x * self.scale


# ------------------------------------------------------------
# SwiGLU FFN
# ------------------------------------------------------------


class SwiGLU(nn.Module):
    """Gated feed-forward projection using the SiLU activation."""

    def __init__(self, dim, hidden_mult=4):
        super().__init__()

        hidden = int(dim * hidden_mult)

        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(dim, hidden, bias=False)
        self.out = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.out(F.silu(self.w1(x)) * self.w2(x))


# ------------------------------------------------------------
# FAVOR / Linear Attention
#
# Complexity:
#   O(N d^2) instead of O(N^2)
#
# Uses positive kernel feature map:
#   phi(x) = elu(x) + 1
#
# Attention:
#   softmax(QK^T)V
# approximated as:
#   phi(Q)(phi(K)^T V)
# ------------------------------------------------------------


class LinearAttention(nn.Module):
    """Linear-complexity attention approximation for long sequences."""

    def __init__(self, dim, heads=4, head_dim=32):
        super().__init__()

        self.heads = heads
        self.head_dim = head_dim
        inner = heads * head_dim

        self.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.out = nn.Linear(inner, dim, bias=False)

        self.scale = head_dim ** -0.5

        self.rotary = RotaryEmbedding(head_dim)

    @staticmethod
    def phi(x):
        return F.elu(x) + 1.0

    def forward(self, x):
        """
        x: (B, N, D)
        """

        B, N, _ = x.shape

        qkv = self.to_qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(B, N, self.heads, self.head_dim)
        k = k.view(B, N, self.heads, self.head_dim)
        v = v.view(B, N, self.heads, self.head_dim)

        q = self.phi(q)
        k = self.phi(k)

        # ----------------------------------------------------
        # KV compression
        #
        # kv:
        #   (B, H, D, D)
        #
        # instead of materializing NxN attention
        # ----------------------------------------------------

        kv = torch.einsum(
            "bnhd,bnhe->bhde",
            k,
            v
        )

        # normalizer
        z = 1.0 / (
            torch.einsum(
                "bnhd,bhd->bnh",
                q,
                k.sum(dim=1)
            ) + 1e-6
        )

        out = torch.einsum(
            "bnhd,bhde,bnh->bnhe",
            q,
            kv,
            z
        )

        out = out.reshape(B, N, -1)

        return self.out(out)


class SPDAAttention(nn.Module):
    """Scaled dot-product multi-head attention using PyTorch SDPA kernels."""

    def __init__(
        self,
        dim,
        heads=4,
        head_dim=16,
        dropout=0.0,
    ):
        super().__init__()

        self.heads = heads
        self.head_dim = head_dim

        inner_dim = heads * head_dim

        self.to_qkv = nn.Linear(
            dim,
            inner_dim * 3,
            bias=False,
        )

        self.out_proj = nn.Linear(
            inner_dim,
            dim,
            bias=False,
        )

        self.dropout = dropout

    def forward(self, x):
        """
        x:
            [B, N, D]
        """

        B, N, _ = x.shape

        qkv = self.to_qkv(x)

        q, k, v = qkv.chunk(3, dim=-1)

        # ----------------------------------------------------
        # [B, N, H, D]
        # -> [B, H, N, D]
        # ----------------------------------------------------

        q = q.view(B, N, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(B, N, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(B, N, self.heads, self.head_dim).transpose(1, 2)

        # ----------------------------------------------------
        # SDPA
        # automatically uses:
        # - Flash Attention
        # - memory efficient kernels
        # when available
        # ----------------------------------------------------

        x = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )

        # ----------------------------------------------------
        # [B, H, N, D]
        # -> [B, N, H*D]
        # ----------------------------------------------------

        x = x.transpose(1, 2).contiguous()

        x = x.view(B, N, -1)

        return self.out_proj(x)

# ------------------------------------------------------------
# Transformer++ Block
#
# Improvements:
#   - PreNorm
#   - RMSNorm
#   - SwiGLU
#   - Rotary
#   - Residual scaling
#   - Linear attention
# ------------------------------------------------------------


class TransformerBlock(nn.Module):
    """Pre-normalized attention and SwiGLU residual block."""

    def __init__(
        self,
        dim,
        heads=4,
        head_dim=32,
        ff_mult=4,
    ):
        super().__init__()

        self.norm1 = RMSNorm(dim)
        self.attn = SPDAAttention(
            dim=dim,
            heads=heads,
            head_dim=head_dim,
            dropout=0.1,
        )

        self.norm2 = RMSNorm(dim)
        self.ff = SwiGLU(dim, hidden_mult=ff_mult)

        # residual scaling stabilizes deep training
        self.res_scale = 0.5

    def forward(self, x):
        x = x + self.res_scale * self.attn(self.norm1(x))
        x = x + self.res_scale * self.ff(self.norm2(x))
        return x



# ------------------------------------------------------------
# Final Model
#
# Small by default for long seqs (~25k)
# ------------------------------------------------------------


class LongSequenceAtomTransformer(nn.Module):
    """Classify normalized atom sequences with masked attention pooling.

    Inputs have shape ``[B, N, 3]`` and outputs have shape
    ``[B, num_classes]``. Zero coordinate rows are treated as padding and are
    excluded from the learned pooling weights.
    """
    def __init__(
        self,
        d_model=48,
        depth=3,
        heads=3,
        head_dim=16,
        ff_mult=4,
        num_classes=5,
        dropout=0.15,
    ):
        super().__init__()

        self.input_proj = nn.Sequential(
            nn.Linear(3, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        self.layers = nn.ModuleList([
            TransformerBlock(
                dim=d_model,
                heads=heads,
                head_dim=head_dim,
                ff_mult=ff_mult,
            )
            for _ in range(depth)
        ])

        self.norm = RMSNorm(d_model)

        self.pool = nn.Sequential(
            nn.Linear(d_model, 1)
        )

        # mean pooling head
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),   
            nn.Linear(d_model, num_classes),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        inputs:
            Tensor of shape [B, N, 3]
            where:
                B = batch size
                N = number of atoms
                3 = (x, y, z)

        returns:
            Tensor of shape [B, num_classes]
        """
        # Encode each XYZ triplet as one token and propagate context across the frame.
        x = self.input_proj(inputs)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)

        # Infer padding from zero coordinates before pooling the sequence.
        valid = (inputs.abs().sum(dim=-1) > 1e-8)

        # Mask padding before softmax so attention weights are distributed across valid atoms.
        attn = self.pool(x).squeeze(-1)
        attn = attn.masked_fill(~valid, -1e9)
        attn = F.softmax(attn, dim=1)
        attn = attn.unsqueeze(-1)

        # Combine the weighted tokens into one frame representation.
        x = (x * attn).sum(dim=1)
        return self.head(x)

