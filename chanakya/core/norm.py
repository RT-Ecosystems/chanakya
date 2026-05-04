"""
chanakya/core/norm.py
RMSNorm — Root Mean Square Normalization
Creator: A.S. Rajput (GyanAISystems) 🇮🇳
"""

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """
    RMSNorm — LayerNorm से faster और simpler।
    LLaMA, DeepSeek सब इसी को use करते हैं।

    Args:
        dim (int): Hidden dimension size
        eps (float): Numerical stability epsilon
    """

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps   = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # RMS calculate करो
        rms = x.pow(2).mean(-1, keepdim=True)
        x_norm = x * torch.rsqrt(rms + self.eps)
        return self.weight * x_norm

    def extra_repr(self) -> str:
        return f"dim={self.weight.shape[0]}, eps={self.eps}"
