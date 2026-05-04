"""
chanakya/core/moe.py
Mixture of Experts (MoE)
Creator: A.S. Rajput (GyanAISystems) 🇮🇳

Normal FFN:  सभी parameters हर token पर active → बहुत RAM
MoE:         सिर्फ Top-K experts active → RAM ÷4, Quality बेहतर
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class MoEConfig:
    """MoE के लिए configuration।"""
    hidden_size:      int   = 4096
    ffn_size:         int   = 14336
    num_experts:      int   = 8       # कुल experts
    top_k:            int   = 2       # हर token पर active experts
    expert_dropout:   float = 0.0
    aux_loss_weight:  float = 0.01    # Load balancing loss weight


class Expert(nn.Module):
    """
    एक Expert = एक FFN।
    SiLU Gate + Up + Down projection।
    """

    def __init__(self, hidden_size: int, ffn_size: int,
                 dropout: float = 0.0):
        super().__init__()
        self.gate = nn.Linear(hidden_size, ffn_size, bias=False)
        self.up   = nn.Linear(hidden_size, ffn_size, bias=False)
        self.down = nn.Linear(ffn_size, hidden_size, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(self.drop(F.silu(self.gate(x)) * self.up(x)))


class Router(nn.Module):
    """
    Router — decide करता है कि कौन सा token किस expert के पास जाए।
    Top-K routing use करता है।
    """

    def __init__(self, hidden_size: int, num_experts: int, top_k: int):
        super().__init__()
        self.num_experts = num_experts
        self.top_k       = top_k
        self.gate        = nn.Linear(hidden_size, num_experts, bias=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            weights:     [B*T, top_k] — expert weights
            indices:     [B*T, top_k] — chosen expert indices
            router_logits: [B*T, num_experts] — for aux loss
        """
        router_logits = self.gate(x)              # [B*T, num_experts]
        weights       = F.softmax(router_logits, dim=-1)

        # Top-K experts चुनो
        top_weights, top_indices = torch.topk(weights, self.top_k, dim=-1)

        # Normalize weights
        top_weights = top_weights / top_weights.sum(dim=-1, keepdim=True)

        return top_weights, top_indices, router_logits


class MoELayer(nn.Module):
    """
    Mixture of Experts Layer।

    Normal FFN की जगह इसे use करो:
    - RAM ÷4 (सिर्फ 2/8 experts active)
    - Quality बेहतर (specialized experts)
    - Speed similar या faster

    Args:
        config (MoEConfig): MoE configuration

    Example:
        >>> config = MoEConfig(hidden_size=4096, num_experts=8, top_k=2)
        >>> moe = MoELayer(config)
        >>> out, aux_loss = moe(x)
    """

    def __init__(self, config: MoEConfig):
        super().__init__()
        self.config      = config
        self.num_experts = config.num_experts
        self.top_k       = config.top_k

        # Router
        self.router = Router(
            config.hidden_size,
            config.num_experts,
            config.top_k
        )

        # Experts
        self.experts = nn.ModuleList([
            Expert(config.hidden_size, config.ffn_size,
                   config.expert_dropout)
            for _ in range(config.num_experts)
        ])

        # Shared expert (optional — हमेशा active)
        self.shared_expert = Expert(
            config.hidden_size,
            config.ffn_size // 4,  # छोटा
        )

    def _aux_loss(self, router_logits: torch.Tensor,
                  top_indices: torch.Tensor) -> torch.Tensor:
        """
        Load Balancing Loss।
        सभी experts को equally use करने के लिए।
        """
        # Expert usage fraction
        expert_mask = F.one_hot(top_indices, self.num_experts).float()
        expert_usage = expert_mask.sum(0).sum(0) / expert_mask.shape[0]

        # Router probability
        router_prob = F.softmax(router_logits, dim=-1).mean(0)

        # Auxiliary loss
        aux_loss = self.num_experts * (expert_usage * router_prob).sum()
        return aux_loss * self.config.aux_loss_weight

    def forward(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input tensor [B, T, hidden_size]
        Returns:
            output:   [B, T, hidden_size]
            aux_loss: scalar (load balancing loss)
        """
        B, T, H = x.shape
        x_flat  = x.view(B * T, H)

        # Route tokens
        weights, indices, router_logits = self.router(x_flat)

        # Output tensor
        output = torch.zeros_like(x_flat)

        # हर expert के लिए अपने tokens process करो
        for expert_idx in range(self.num_experts):
            # यह expert किन tokens के लिए selected है?
            expert_mask = (indices == expert_idx).any(dim=-1)
            if not expert_mask.any():
                continue

            expert_input  = x_flat[expert_mask]
            expert_output = self.experts[expert_idx](expert_input)

            # Weighted sum
            expert_weights = weights[expert_mask]
            expert_weights = (indices[expert_mask] == expert_idx).float() \
                             * expert_weights
            expert_weights = expert_weights.sum(-1, keepdim=True)

            output[expert_mask] += expert_output * expert_weights

        # Shared expert always runs
        output += self.shared_expert(x_flat)

        # Aux loss calculate करो
        aux_loss = self._aux_loss(router_logits, indices)

        return output.view(B, T, H), aux_loss
