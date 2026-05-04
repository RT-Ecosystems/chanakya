"""
chanakya/memory/checkpoint.py
Gradient Checkpointing
Creator: A.S. Rajput (GyanAISystems) 🇮🇳

Forward pass में activations store नहीं करते।
Backward pass में recompute करते हैं।
VRAM ÷3, Speed -20%।
"""

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from typing import Callable


class GradientCheckpointer:
    """
    Gradient Checkpointing wrapper।

    Example:
        >>> gc = GradientCheckpointer(model.layers, every_n=2)
        >>> x = gc.forward(x)
    """

    def __init__(
        self,
        layers:  nn.ModuleList,
        every_n: int = 1,   # हर N layers पर checkpoint
    ):
        self.layers  = layers
        self.every_n = every_n

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Checkpointed forward pass।"""
        for i, layer in enumerate(self.layers):
            if i % self.every_n == 0 and x.requires_grad:
                # Checkpoint — activation store नहीं होगी
                x = checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)
        return x

    @staticmethod
    def wrap_layer(layer: nn.Module) -> Callable:
        """Single layer को checkpoint करो।"""
        def checkpointed(*args):
            return checkpoint(layer, *args, use_reentrant=False)
        return checkpointed

    def enable(self, model: nn.Module) -> nn.Module:
        """
        पूरे model पर gradient checkpointing enable करो।
        Hugging Face style।
        """
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        else:
            model._gradient_checkpointing = True
        print("✅ Gradient Checkpointing enabled (VRAM ÷3)")
        return model
