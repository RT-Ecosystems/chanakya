"""
chanakya/trainer/pretrain.py
Pre-Training with all Chanakya features
Creator: A.S. Rajput (GyanAISystems) 🇮🇳
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
import math, time, os
from typing import Optional, Callable
from tqdm import tqdm

from chanakya.core.hsat     import HSATSupervisor, HSATConfig
from chanakya.memory.offload import CPUOffloader
from chanakya.utils.monitor  import TrainingMonitor
from chanakya.utils.save     import ModelSaver


class PreTrainer:
    """
    Chanakya Pre-Trainer।
    सभी features एक साथ।

    Example:
        >>> trainer = PreTrainer(
        ...     model=model,
        ...     config=PreTrainConfig(
        ...         total_steps=5000,
        ...         use_hsat=True,
        ...         cpu_offload=False,
        ...     )
        ... )
        >>> trainer.train(data_iter, loss_fn)
    """

    def __init__(
        self,
        model,
        total_steps:   int   = 5000,
        warmup_steps:  int   = 500,
        lr_max:        float = 3e-4,
        lr_min:        float = 1e-5,
        grad_accum:    int   = 4,
        grad_clip:     float = 1.0,
        log_every:     int   = 10,
        save_every:    int   = 500,
        use_hsat:      bool  = True,
        cpu_offload:   bool  = False,
        device:        str   = "cuda",
        vocab_size:    int   = 32000,
        pad_id:        int   = 0,
        save_dir:      str   = "./chanakya_output",
        hf_repo:       Optional[str] = None,
        hf_token:      Optional[str] = None,
    ):
        self.model        = model
        self.total_steps  = total_steps
        self.warmup_steps = warmup_steps
        self.lr_max       = lr_max
        self.lr_min       = lr_min
        self.grad_accum   = grad_accum
        self.grad_clip    = grad_clip
        self.log_every    = log_every
        self.save_every   = save_every
        self.use_hsat     = use_hsat
        self.vocab_size   = vocab_size
        self.pad_id       = pad_id
        self.device       = torch.device(device)

        # HSAT setup
        self.hsat = None
        if use_hsat and hasattr(model, "layers"):
            hsat_cfg = HSATConfig(
                hidden_size=model.embed.embedding_dim
                    if hasattr(model, "embed") else 256,
                num_layers=len(model.layers),
            )
            self.hsat = HSATSupervisor(hsat_cfg).to(self.device)
            print("✅ HSAT Supervisor enabled")

        # CPU Offload
        self.offloader = None
        if cpu_offload and hasattr(model, "layers"):
            self.offloader = CPUOffloader(model.layers, device=device)
            print(f"✅ CPU Offloading enabled")

        # Monitor & Saver
        self.monitor = TrainingMonitor()
        self.saver   = ModelSaver(save_dir, hf_repo, hf_token)

        os.makedirs(save_dir, exist_ok=True)

    def get_lr(self, step: int) -> float:
        """Warmup + Cosine LR।"""
        if step < self.warmup_steps:
            return self.lr_max * (step + 1) / self.warmup_steps
        progress = (step - self.warmup_steps) / max(
            self.total_steps - self.warmup_steps, 1
        )
        return self.lr_min + (self.lr_max - self.lr_min) * 0.5 * (
            1 + math.cos(math.pi * progress)
        )

    def compute_loss(
        self,
        model,
        input_ids: torch.Tensor,
        labels:    torch.Tensor,
    ) -> torch.Tensor:
        """Cross-entropy loss।"""
        logits = model(input_ids)
        loss   = F.cross_entropy(
            logits.contiguous().view(-1, self.vocab_size),
            labels.contiguous().view(-1),
            ignore_index=self.pad_id,
        )
        return loss

    def train(
        self,
        data_iter:  Callable,
        start_step: int = 0,
    ):
        """
        Training loop।

        Args:
            data_iter: fn() → (input_ids, labels) tensors
            start_step: Resume से शुरू करो
        """
        # Optimizer
        params    = list(self.model.parameters())
        if self.hsat:
            params += list(self.hsat.parameters())

        optimizer = AdamW(params, lr=self.lr_max,
                          weight_decay=0.01, betas=(0.9, 0.95))

        self.model.train()
        start_time = time.time()

        print(f"""
╔══════════════════════════════════════════╗
║  🏛️ Chanakya Pre-Training               ║
╠══════════════════════════════════════════╣
║  Total Steps  : {self.total_steps:<24} ║
║  Warmup Steps : {self.warmup_steps:<24} ║
║  Grad Accum   : {self.grad_accum:<24} ║
║  LR Max       : {self.lr_max:<24} ║
║  HSAT         : {"✅" if self.hsat else "❌":<24} ║
║  CPU Offload  : {"✅" if self.offloader else "❌":<24} ║
╚══════════════════════════════════════════╝
        """)

        pbar = tqdm(range(start_step, self.total_steps), desc="🏛️ Chanakya")
        optimizer.zero_grad()
        best_loss = float("inf")

        for step in pbar:
            # LR update
            lr_now = self.get_lr(step)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            # Gradient accumulation
            micro_loss = 0.0
            for _ in range(self.grad_accum):
                input_ids, labels = data_iter()
                input_ids = input_ids.to(self.device)
                labels    = labels.to(self.device)

                loss = self.compute_loss(self.model, input_ids, labels)

                # HSAT aux loss
                if self.hsat:
                    loss = loss + self.hsat.get_aux_loss()

                (loss / self.grad_accum).backward()
                micro_loss += loss.item() / self.grad_accum

            if micro_loss < best_loss:
                best_loss = micro_loss

            nn.utils.clip_grad_norm_(params, self.grad_clip)
            optimizer.step()
            optimizer.zero_grad()

            # Log
            self.monitor.log(step, micro_loss, lr_now)
            if step % self.log_every == 0:
                elapsed = time.time() - start_time
                eta     = elapsed / max(step - start_step + 1, 1) * (
                    self.total_steps - step
                )
                smooth = self.monitor.smooth_loss()
                print(
                    f"\n📍 Step {step:>5}/{self.total_steps}"
                    f" | Loss: {micro_loss:.4f}"
                    f" | Smooth: {smooth:.4f}"
                    f" | Best: {best_loss:.4f}"
                    f" | LR: {lr_now:.2e}"
                    f" | ETA: {eta/60:.1f}m"
                )

            # Save
            if step % self.save_every == 0 and step > 0:
                self.saver.save_checkpoint(self.model, optimizer, step, best_loss)

            pbar.set_postfix(
                loss=f"{micro_loss:.4f}",
                best=f"{best_loss:.4f}",
                lr=f"{lr_now:.1e}",
            )

        # Final save
        self.saver.save_final(self.model)
        print(f"\n✅ Training complete! Best Loss: {best_loss:.4f}")
        return self.model
