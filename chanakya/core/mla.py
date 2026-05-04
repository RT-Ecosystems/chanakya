"""
chanakya/core/mla.py
Multi-head Latent Attention (MLA)
Creator: A.S. Rajput (GyanAISystems) 🇮🇳

DeepSeek-V2 ने यह introduce किया।
KV Cache को compress करता है → बहुत कम memory।

Normal MHA: KV Cache = 2 × layers × heads × head_dim
MLA:        KV Cache = layers × latent_dim (much smaller!)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple

from chanakya.core.rope import RoPE


class MLAttention(nn.Module):
    """
    Multi-head Latent Attention।

    Key Idea:
    - K और V को एक छोटे latent vector में compress करो
    - Inference में KV Cache ÷8 हो जाता है
    - Quality normal MHA जितनी ही रहती है

    Args:
        hidden_size (int): Model hidden dimension
        num_heads (int): Number of attention heads
        num_kv_heads (int): Number of KV heads (GQA)
        latent_dim (int): Compressed KV dimension
        rope_base (int): RoPE base frequency
        max_seq_len (int): Maximum sequence length
        dropout (float): Attention dropout

    Example:
        >>> attn = MLAttention(hidden_size=4096, num_heads=32,
        ...                    num_kv_heads=8, latent_dim=512)
        >>> out = attn(x)
    """

    def __init__(
        self,
        hidden_size:  int,
        num_heads:    int,
        num_kv_heads: int,
        latent_dim:   Optional[int] = None,
        rope_base:    int   = 10000,
        max_seq_len:  int   = 4096,
        dropout:      float = 0.0,
    ):
        super().__init__()

        self.hidden_size  = hidden_size
        self.num_heads    = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim     = hidden_size // num_heads
        self.latent_dim   = latent_dim or (hidden_size // 8)

        # Q projection (full size)
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        # KV को पहले latent space में compress करो
        self.kv_compress = nn.Linear(
            hidden_size,
            self.latent_dim,  # ← बहुत छोटा!
            bias=False
        )

        # Latent से K और V decompress करो
        self.k_decompress = nn.Linear(
            self.latent_dim,
            self.head_dim * num_kv_heads,
            bias=False
        )
        self.v_decompress = nn.Linear(
            self.latent_dim,
            self.head_dim * num_kv_heads,
            bias=False
        )

        # Output projection
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        # RoPE
        self.rope = RoPE(self.head_dim, rope_base, max_seq_len)

        self.dropout = nn.Dropout(dropout)
        self.scale   = math.sqrt(self.head_dim)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x:        [B, T, hidden_size]
            kv_cache: Previous latent cache [B, prev_T, latent_dim]
        Returns:
            output:   [B, T, hidden_size]
            new_cache:[B, T, latent_dim] for next step
        """
        B, T, _ = x.shape

        # Q — full precision
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim)
        q = q.transpose(1, 2)  # [B, heads, T, head_dim]

        # KV — compressed latent
        latent = self.kv_compress(x)  # [B, T, latent_dim] ← यही cache होगा

        # Cache concat करो (inference के लिए)
        if kv_cache is not None:
            latent_with_cache = torch.cat([kv_cache, latent], dim=1)
        else:
            latent_with_cache = latent

        full_T = latent_with_cache.shape[1]

        # Decompress K, V
        k = self.k_decompress(latent_with_cache)
        v = self.v_decompress(latent_with_cache)

        k = k.view(B, full_T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, full_T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # RoPE apply
        q, k = self.rope(q, k, seq_len=max(T, full_T))

        # GQA — K, V को repeat करो
        rep = self.num_heads // self.num_kv_heads
        k   = k.repeat_interleave(rep, dim=1)
        v   = v.repeat_interleave(rep, dim=1)

        # Attention
        attn_weights = (q @ k.transpose(-2, -1)) / self.scale

        # Causal mask
        if T > 1:
            mask = torch.triu(
                torch.full((T, full_T), float("-inf"), device=x.device),
                diagonal=full_T - T + 1
            )
            attn_weights = attn_weights + mask

        attn_weights = F.softmax(attn_weights, dim=-1).to(x.dtype)
        attn_weights = self.dropout(attn_weights)

        # Output
        out = (attn_weights @ v).transpose(1, 2).contiguous()
        out = out.view(B, T, self.hidden_size)
        out = self.o_proj(out)

        return out, latent  # latent = new KV cache
