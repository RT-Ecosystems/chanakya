"""
chanakya/memory/offload.py
CPU Offloading — VRAM बचाने के लिए
Creator: A.S. Rajput (GyanAISystems) 🇮🇳

Idea:
- जो layer अभी use नहीं हो रही → CPU पर भेज दो
- जो layer use होने वाली है → GPU पर लाओ
- Result: VRAM ÷3, थोड़ी speed कम लेकिन बड़े models run होंगे
"""

import torch
import torch.nn as nn
from typing import List, Optional
import threading


class CPUOffloader:
    """
    Layer-wise CPU Offloading।

    जैसे ही एक layer का काम खत्म होता है,
    उसे CPU पर shift कर दो।
    अगली layer को GPU पर लाओ।

    Args:
        model_layers: List of nn.Module layers
        device: GPU device
        prefetch: अगली layer को पहले से GPU पर लाओ

    Example:
        >>> offloader = CPUOffloader(model.layers, device="cuda")
        >>> for i, layer in enumerate(model.layers):
        ...     with offloader.layer_context(i):
        ...         x = layer(x)
    """

    def __init__(
        self,
        model_layers: nn.ModuleList,
        device: str = "cuda",
        prefetch: bool = True,
    ):
        self.layers  = model_layers
        self.device  = torch.device(device)
        self.cpu     = torch.device("cpu")
        self.prefetch = prefetch

        # सभी layers CPU पर रखो शुरू में
        self._move_all_to_cpu()

        # Prefetch thread
        self._prefetch_thread: Optional[threading.Thread] = None

    def _move_all_to_cpu(self):
        """सभी layers CPU पर।"""
        for layer in self.layers:
            layer.to(self.cpu)

    def _load_layer(self, idx: int):
        """Layer को GPU पर लाओ।"""
        if 0 <= idx < len(self.layers):
            self.layers[idx].to(self.device)

    def _offload_layer(self, idx: int):
        """Layer को CPU पर भेजो।"""
        if 0 <= idx < len(self.layers):
            self.layers[idx].to(self.cpu)

    def _prefetch_next(self, idx: int):
        """Background में अगली layer load करो।"""
        if self.prefetch and idx + 1 < len(self.layers):
            self._prefetch_thread = threading.Thread(
                target=self._load_layer, args=(idx + 1,)
            )
            self._prefetch_thread.start()

    def layer_context(self, idx: int):
        """Context manager for a layer."""
        return _LayerContext(self, idx)

    def forward_with_offload(self, x: torch.Tensor) -> torch.Tensor:
        """
        पूरा forward pass offloading के साथ।

        Args:
            x: Input tensor (on GPU)
        Returns:
            Output tensor (on GPU)
        """
        for i in range(len(self.layers)):
            # Layer GPU पर लाओ
            self._load_layer(i)

            # Prefetch next
            self._prefetch_next(i)

            # Wait if prefetch thread running
            if self._prefetch_thread and i > 0:
                self._prefetch_thread.join()

            # Forward pass
            x = self.layers[i](x)

            # Previous layer CPU पर भेजो
            if i > 0:
                self._offload_layer(i - 1)

        # Last layer offload
        self._offload_layer(len(self.layers) - 1)

        return x

    @property
    def vram_saved_mb(self) -> float:
        """कितना VRAM बचा (approximate)।"""
        total_params = sum(
            p.numel() for layer in self.layers
            for p in layer.parameters()
        )
        # bf16 = 2 bytes/param
        total_mb = total_params * 2 / (1024 ** 2)
        # Average: only 1 layer on GPU at a time
        active_mb = total_mb / len(self.layers)
        return total_mb - active_mb


class _LayerContext:
    """Context manager for single layer offloading."""

    def __init__(self, offloader: CPUOffloader, idx: int):
        self.offloader = offloader
        self.idx       = idx

    def __enter__(self):
        self.offloader._load_layer(self.idx)
        self.offloader._prefetch_next(self.idx)
        return self

    def __exit__(self, *args):
        if self.offloader._prefetch_thread:
            self.offloader._prefetch_thread.join()
        if self.idx > 0:
            self.offloader._offload_layer(self.idx - 1)


class ActivationOffloader:
    """
    Activation Offloading।
    Forward pass में activations CPU पर store करो।
    Backward pass में वापस GPU पर लाओ।
    Gradient Checkpointing से ज़्यादा flexible।
    """

    def __init__(self):
        self.cpu_activations = {}

    def save(self, key: str, tensor: torch.Tensor):
        """Activation CPU पर save करो।"""
        self.cpu_activations[key] = tensor.detach().cpu()

    def load(self, key: str, device: torch.device) -> torch.Tensor:
        """Activation GPU पर load करो।"""
        return self.cpu_activations.pop(key).to(device)

    def clear(self):
        self.cpu_activations.clear()
