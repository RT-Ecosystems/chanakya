"""
chanakya/trainer/sft.py
Supervised Fine-Tuning (SFT)
Creator: A.S. Rajput (GyanAISystems) 🇮🇳
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
import math, time, os, random
from typing import List, Tuple, Callable, Optional
from tqdm import tqdm

from chanakya.utils.monitor import TrainingMonitor
from chanakya.utils.save    import ModelSaver


class SFTTrainer:
    """
    Chanakya SFT Trainer।
    Response-only loss — instruction पर नहीं।

    Example:
        >>> pairs = [("भारत की राजधानी?", "नई दिल्ली।")]
        >>> trainer = SFTTrainer(model, tokenizer, pairs)
        >>> trainer.train()
    """

    def __init__(
        self,
        model,
        tokenizer,
        data_pairs:    List[Tuple[str, str]],
        total_steps:   int   = 3000,
        warmup_steps:  int   = 200,
        lr_max:        float = 3e-5,
        lr_min:        float = 1e-6,
        batch_size:    int   = 4,
        grad_accum:    int   = 4,
        seq_len:       int   = 512,
        log_every:     int   = 10,
        save_every:    int   = 500,
        vocab_size:    int   = 32000,
        pad_id:        int   = 0,
        device:        str   = "cuda",
        save_dir:      str   = "./chanakya_sft_output",
        hf_repo:       Optional[str] = None,
        hf_token:      Optional[str] = None,
    ):
        self.model        = model
        self.tokenizer    = tokenizer
        self.data_pairs   = data_pairs
        self.total_steps  = total_steps
        self.warmup_steps = warmup_steps
        self.lr_max       = lr_max
        self.lr_min       = lr_min
        self.batch_size   = batch_size
        self.grad_accum   = grad_accum
        self.seq_len      = seq_len
        self.log_every    = log_every
        self.save_every   = save_every
        self.vocab_size   = vocab_size
        self.pad_id       = pad_id
        self.device       = torch.device(device)

        self.monitor = TrainingMonitor()
        self.saver   = ModelSaver(save_dir, hf_repo, hf_token)
        os.makedirs(save_dir, exist_ok=True)

        print(f"✅ SFT Trainer ready | {len(data_pairs)} pairs")

    def format_conversation(self, instruction: str, response: str) -> str:
        return f"<|user|>{instruction}<|end|><|assistant|>{response}<|end|>"

    def encode_batch(self, pairs: List[Tuple[str, str]]):
        """
        Batch encode करो।
        ✅ Response-only loss।
        """
        ids_list    = []
        labels_list = []

        for instruction, response in pairs:
            full = self.format_conversation(instruction, response)
            enc  = self.tokenizer.encode(full)
            ids  = enc.ids[:self.seq_len]

            # Instruction length
            inst_text = f"<|user|>{instruction}<|end|><|assistant|>"
            inst_len  = min(len(self.tokenizer.encode(inst_text).ids), len(ids))

            # Labels: instruction = -100 (ignore), response = actual
            labels  = [-100] * inst_len + ids[inst_len:]
            pad_n   = self.seq_len - len(ids)
            ids     = ids    + [self.pad_id] * pad_n
            labels  = labels + [-100] * pad_n

            ids_list.append(ids[:self.seq_len])
            labels_list.append(labels[:self.seq_len])

        return (
            torch.tensor(ids_list,    dtype=torch.long),
            torch.tensor(labels_list, dtype=torch.long),
        )

    def get_lr(self, step: int) -> float:
        if step < self.warmup_steps:
            return self.lr_max * (step + 1) / self.warmup_steps
        progress = (step - self.warmup_steps) / max(
            self.total_steps - self.warmup_steps, 1
        )
        return self.lr_min + (self.lr_max - self.lr_min) * 0.5 * (
            1 + math.cos(math.pi * progress)
        )

    def train(self, start_step: int = 0):
        """SFT Training loop।"""
        optimizer = AdamW(
            self.model.parameters(),
            lr=self.lr_max,
            weight_decay=0.01,
            betas=(0.9, 0.95),
        )

        self.model.train()
        start_time = time.time()
        best_loss  = float("inf")

        print(f"""
╔══════════════════════════════════════════╗
║  🎓 Chanakya SFT Training               ║
╠══════════════════════════════════════════╣
║  Total Steps  : {self.total_steps:<24} ║
║  Data Pairs   : {len(self.data_pairs):<24} ║
║  Batch Size   : {self.batch_size}×{self.grad_accum} = {self.batch_size*self.grad_accum:<20} ║
║  LR Max       : {self.lr_max:<24} ║
║  Response-only loss ✅                  ║
╚══════════════════════════════════════════╝
        """)

        pbar = tqdm(range(start_step, self.total_steps), desc="🎓 SFT")
        optimizer.zero_grad()

        for step in pbar:
            lr_now = self.get_lr(step)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            micro_loss = 0.0
            for _ in range(self.grad_accum):
                batch_pairs = random.choices(self.data_pairs, k=self.batch_size)
                ids, labels = self.encode_batch(batch_pairs)
                ids         = ids.to(self.device)
                labels      = labels.to(self.device)

                input_ids     = ids[:, :-1]
                target_labels = labels[:, 1:]

                logits = self.model(input_ids)
                loss   = F.cross_entropy(
                    logits.contiguous().view(-1, self.vocab_size),
                    target_labels.contiguous().view(-1),
                    ignore_index=-100,
                ) / self.grad_accum

                loss.backward()
                micro_loss += loss.item()

            if micro_loss < best_loss:
                best_loss = micro_loss

            nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()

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
                    f" | ETA: {eta/60:.1f}m"
                )

            if step % self.save_every == 0 and step > 0:
                self.saver.save_checkpoint(self.model, optimizer, step, best_loss)

            pbar.set_postfix(
                loss=f"{micro_loss:.4f}",
                best=f"{best_loss:.4f}",
            )

        self.saver.save_final(self.model, prefix="sft_")
        print(f"\n✅ SFT complete! Best Loss: {best_loss:.4f}")
        return self.model
