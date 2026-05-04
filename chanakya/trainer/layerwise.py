"""
chanakya/trainer/layerwise.py
Layer-wise Training
Creator: A.S. Rajput (GyanAISystems) 🇮🇳

Idea:
- पूरा model एक साथ train नहीं करते
- पहले layer 1 train करो → freeze
- फिर layer 2 → freeze
- ...
- सब freeze होने के बाद पूरा model fine-tune

Benefits:
- बड़े models stable train होते हैं
- Vanishing gradient नहीं होता
- हर layer properly सीखती है
"""

import torch
import torch.nn as nn
from typing import Optional, Callable
from tqdm import tqdm


class LayerwiseTrainer:
    """
    Layer-wise Progressive Training।

    Example:
        >>> lw = LayerwiseTrainer(
        ...     model=model,
        ...     optimizer_fn=lambda params: AdamW(params, lr=1e-4),
        ...     steps_per_layer=500,
        ... )
        >>> lw.train(dataloader, loss_fn)
    """

    def __init__(
        self,
        model:           nn.Module,
        optimizer_fn:    Callable,
        steps_per_layer: int   = 500,
        finetune_steps:  int   = 1000,
        warmup_ratio:    float = 0.1,
        device:          str   = "cuda",
    ):
        self.model           = model
        self.optimizer_fn    = optimizer_fn
        self.steps_per_layer = steps_per_layer
        self.finetune_steps  = finetune_steps
        self.warmup_ratio    = warmup_ratio
        self.device          = device

        # Model की layers लो
        self.layers = self._get_layers()
        print(f"✅ LayerwiseTrainer: {len(self.layers)} layers मिलीं")

    def _get_layers(self):
        """Model से layers extract करो।"""
        if hasattr(self.model, "layers"):
            return list(self.model.layers)
        elif hasattr(self.model, "transformer"):
            return list(self.model.transformer.layers)
        else:
            # सभी Block-type modules
            return [m for m in self.model.modules()
                    if "Block" in type(m).__name__]

    def _freeze_all(self):
        """सभी layers freeze करो।"""
        for param in self.model.parameters():
            param.requires_grad = False

    def _unfreeze_layer(self, layer_idx: int):
        """एक layer unfreeze करो।"""
        layer = self.layers[layer_idx]
        for param in layer.parameters():
            param.requires_grad = True

    def _unfreeze_all(self):
        """सभी layers unfreeze करो।"""
        for param in self.model.parameters():
            param.requires_grad = True

    def _unfreeze_head(self):
        """Embedding + LM head unfreeze करो।"""
        for name, param in self.model.named_parameters():
            if "embed" in name or "head" in name or "norm" in name:
                param.requires_grad = True

    def train_layer(
        self,
        layer_idx:  int,
        data_iter:  Callable,
        loss_fn:    Callable,
        total_steps: int,
    ):
        """एक layer train करो।"""
        # Freeze all, unfreeze this layer
        self._freeze_all()
        self._unfreeze_layer(layer_idx)
        self._unfreeze_head()

        # Trainable params
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = self.optimizer_fn(trainable)

        self.model.train()
        pbar = tqdm(range(total_steps),
                    desc=f"Layer {layer_idx+1}/{len(self.layers)}")

        losses = []
        for step in pbar:
            batch = next(data_iter)
            loss  = loss_fn(self.model, batch)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()

            losses.append(loss.item())
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = sum(losses) / len(losses)
        print(f"   Layer {layer_idx+1} done | Avg Loss: {avg_loss:.4f}")
        return avg_loss

    def train(
        self,
        data_iter: Callable,
        loss_fn:   Callable,
        skip_to:   Optional[int] = None,
    ):
        """
        पूरा layerwise training।

        Args:
            data_iter: बार-बार batch देने वाला iterator
            loss_fn: fn(model, batch) → loss
            skip_to: इस layer से शुरू करो (resume)
        """
        print(f"""
╔══════════════════════════════════════════╗
║  🏛️ Chanakya Layer-wise Training        ║
╠══════════════════════════════════════════╣
║  Layers:         {len(self.layers):<23} ║
║  Steps/Layer:    {self.steps_per_layer:<23} ║
║  Finetune Steps: {self.finetune_steps:<23} ║
║  Total Steps:    {len(self.layers)*self.steps_per_layer + self.finetune_steps:<23} ║
╚══════════════════════════════════════════╝
        """)

        start = skip_to or 0

        # Phase 1: Layer by layer
        print("📚 Phase 1: Layer-wise training शुरू...")
        for i in range(start, len(self.layers)):
            self.train_layer(i, data_iter, loss_fn, self.steps_per_layer)

        # Phase 2: Full fine-tune
        print("\n🔥 Phase 2: Full model fine-tuning...")
        self._unfreeze_all()

        trainable = list(self.model.parameters())
        optimizer = self.optimizer_fn(trainable)

        pbar = tqdm(range(self.finetune_steps), desc="Full Fine-tune")
        for step in pbar:
            batch = next(data_iter)
            loss  = loss_fn(self.model, batch)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()

            pbar.set_postfix(loss=f"{loss.item():.4f}")

        print("✅ Layer-wise training complete!")
        return self.model
