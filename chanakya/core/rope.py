"""
chanakya/core/rope.py
Rotary Position Embedding (RoPE)
Creator: A.S. Rajput (GyanAISystems) 🇮🇳
"""

import torch
import torch.nn as nn
import math


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Half rotation for RoPE."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat([-x2, x1], dim=-1)


class RoPE(nn.Module):
    """
    Rotary Position Embedding।
    Absolute position की जगह relative position सीखता है।
    Long context के लिए बहुत better।

    Args:
        dim (int): Head dimension
        base (int): RoPE base (default 10000)
        max_seq_len (int): Maximum sequence length
    """

    def __init__(
        self,
        dim: int,
        base: int = 10000,
        max_seq_len: int = 4096,
    ):
        super().__init__()
        self.dim         = dim
        self.base        = base
        self.max_seq_len = max_seq_len

        # Frequencies compute करो
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2).float() / dim)
        )
        t   = torch.arange(max_seq_len).float()
        emb = torch.cat([torch.outer(t, inv_freq)] * 2, dim=-1)

        self.register_buffer("cos_cached", emb.cos())
        self.register_buffer("sin_cached", emb.sin())

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        seq_len: int,
    ):
        """
        Args:
            q: Query tensor [B, heads, T, head_dim]
            k: Key tensor   [B, heads, T, head_dim]
            seq_len: Current sequence length
        Returns:
            Rotated q, k
        """
        cos = self.cos_cached[:seq_len].unsqueeze(0).unsqueeze(0)
        sin = self.sin_cached[:seq_len].unsqueeze(0).unsqueeze(0)

        q_rot = q * cos + rotate_half(q) * sin
        k_rot = k * cos + rotate_half(k) * sin

        return q_rot, k_rot


class YaRNRoPE(RoPE):
    """
    YaRN RoPE — Context length बढ़ाने के लिए।
    32K, 128K context के लिए।
    """

    def __init__(self, dim, base=10000, max_seq_len=4096,
                 scale=1.0, original_max_len=4096):
        # Scale करके base बदलो
        scaled_base = base * (
            scale * max_seq_len / original_max_len
            - (scale - 1)
        ) ** (dim / (dim - 2))
        super().__init__(dim, int(scaled_base), max_seq_len)
