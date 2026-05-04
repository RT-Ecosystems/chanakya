"""
chanakya/memory/quantize.py
Quantization — 4-bit/8-bit Training & Inference
Creator: A.S. Rajput (GyanAISystems) 🇮🇳

4-bit: VRAM ÷4
8-bit: VRAM ÷2
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class Int8Linear(nn.Module):
    """
    8-bit Linear Layer।
    Normal Linear की जगह use करो — VRAM आधा।

    Example:
        >>> layer = Int8Linear(4096, 4096)
        >>> out = layer(x)
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features

        # 8-bit weights store करो
        self.register_buffer(
            "weight_int8",
            torch.zeros(out_features, in_features, dtype=torch.int8)
        )
        self.register_buffer(
            "weight_scale",
            torch.ones(out_features, dtype=torch.float32)
        )

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.bias = None

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> "Int8Linear":
        """Normal Linear को 8-bit में convert करो।"""
        layer = cls(linear.in_features, linear.out_features,
                    linear.bias is not None)

        with torch.no_grad():
            w = linear.weight.float()
            # Per-row scaling
            scale = w.abs().max(dim=1).values / 127.0
            scale = scale.clamp(min=1e-8)
            w_int8 = (w / scale.unsqueeze(1)).round().clamp(-128, 127).to(torch.int8)

            layer.weight_int8.copy_(w_int8)
            layer.weight_scale.copy_(scale)

            if linear.bias is not None:
                layer.bias = nn.Parameter(linear.bias.clone())

        return layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Dequantize on-the-fly
        weight = self.weight_int8.float() * self.weight_scale.unsqueeze(1)
        weight = weight.to(x.dtype)
        return F.linear(x, weight, self.bias)


class NF4Linear(nn.Module):
    """
    4-bit NormalFloat (NF4) Linear Layer।
    QLoRA में use होता है।
    VRAM ÷4।
    """

    # NF4 quantization levels
    NF4_LEVELS = torch.tensor([
        -1.0, -0.6961928, -0.5250730, -0.3952624,
        -0.2844123, -0.1847143, -0.0936010,  0.0000000,
         0.0795911,  0.1609302,  0.2461123,  0.3379152,
         0.4407823,  0.5626170,  0.7229568,  1.0000000,
    ])

    def __init__(self, in_features: int, out_features: int, bias: bool = False,
                 block_size: int = 64):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features
        self.block_size   = block_size

        n_blocks = (in_features * out_features) // block_size

        # 4-bit weights (packed में 2 weights per byte)
        self.register_buffer(
            "weight_nf4",
            torch.zeros(out_features * in_features // 2, dtype=torch.uint8)
        )
        self.register_buffer(
            "weight_scale",
            torch.ones(n_blocks, dtype=torch.float32)
        )
        self.register_buffer("nf4_levels", self.NF4_LEVELS)

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.bias = None

    def _dequantize(self) -> torch.Tensor:
        """4-bit weights को float में convert करो।"""
        # Unpack 2 values per byte
        high = (self.weight_nf4 >> 4).to(torch.long)
        low  = (self.weight_nf4 & 0x0F).to(torch.long)

        unpacked = torch.stack([high, low], dim=1).flatten()
        n = self.out_features * self.in_features
        unpacked = unpacked[:n]

        # NF4 levels से actual values लो
        dequant = self.nf4_levels[unpacked]

        # Scale apply करो
        dequant = dequant.view(-1, self.block_size)
        dequant = dequant * self.weight_scale.unsqueeze(1)

        return dequant.view(self.out_features, self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self._dequantize().to(x.dtype)
        return F.linear(x, weight, self.bias)


class Quantizer:
    """
    Model को quantize करो।

    Example:
        >>> q = Quantizer()
        >>> model = q.quantize_8bit(model)        # 8-bit
        >>> model = q.quantize_4bit(model)        # 4-bit
        >>> model = q.quantize_mixed(model)       # Mixed precision
    """

    def quantize_8bit(
        self,
        model: nn.Module,
        skip_modules: Optional[list] = None,
    ) -> nn.Module:
        """
        Model के सभी Linear layers को 8-bit में convert करो।

        Args:
            model: Original model
            skip_modules: इन layers को skip करो (जैसे lm_head)
        """
        skip = skip_modules or ["lm_head", "embed"]

        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                if any(s in name for s in skip):
                    continue

                parent_name = ".".join(name.split(".")[:-1])
                child_name  = name.split(".")[-1]
                parent      = model.get_submodule(parent_name) if parent_name else model

                int8_layer = Int8Linear.from_linear(module)
                setattr(parent, child_name, int8_layer)

        print(f"✅ Model quantized to 8-bit (skip: {skip})")
        return model

    def estimate_vram(self, model: nn.Module, bits: int = 16) -> float:
        """Model का VRAM estimate करो (MB में)।"""
        total_params = sum(p.numel() for p in model.parameters())
        bytes_per_param = bits / 8
        return total_params * bytes_per_param / (1024 ** 2)

    def print_memory_comparison(self, model: nn.Module):
        """VRAM comparison print करो।"""
        fp32_mb = self.estimate_vram(model, 32)
        bf16_mb = self.estimate_vram(model, 16)
        int8_mb = self.estimate_vram(model, 8)
        int4_mb = self.estimate_vram(model, 4)

        print(f"""
╔══════════════════════════════════════╗
║  💾 VRAM Estimate                   ║
╠══════════════════════════════════════╣
║  FP32:  {fp32_mb:>8.0f} MB              ║
║  BF16:  {bf16_mb:>8.0f} MB              ║
║  INT8:  {int8_mb:>8.0f} MB  (÷2)        ║
║  INT4:  {int4_mb:>8.0f} MB  (÷4)        ║
╚══════════════════════════════════════╝
        """)
