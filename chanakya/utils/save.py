"""
chanakya/utils/save.py
Model Save & HuggingFace Upload
Creator: A.S. Rajput (GyanAISystems) 🇮🇳
"""

import torch
import torch.nn as nn
import os, json, shutil
from typing import Optional


class ModelSaver:
    """
    Model save और HF upload।
    """

    def __init__(
        self,
        save_dir:  str,
        hf_repo:   Optional[str] = None,
        hf_token:  Optional[str] = None,
    ):
        self.save_dir  = save_dir
        self.hf_repo   = hf_repo
        self.hf_token  = hf_token
        os.makedirs(save_dir, exist_ok=True)

    def save_checkpoint(
        self,
        model:     nn.Module,
        optimizer: torch.optim.Optimizer,
        step:      int,
        loss:      float,
    ):
        """Checkpoint save करो।"""
        ckpt = {
            "step":      step,
            "loss":      loss,
            "model":     {k: v.cpu() for k, v in model.state_dict().items()},
            "optimizer": optimizer.state_dict(),
        }
        path = os.path.join(self.save_dir, "checkpoint.pt")
        torch.save(ckpt, path)

        if self.hf_repo and self.hf_token:
            self._upload_file(path, "checkpoint.pt")

        print(f"   💾 Checkpoint saved (step={step}, loss={loss:.4f})")

    def load_checkpoint(
        self,
        model:     nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        device:    str = "cpu",
    ):
        """Checkpoint load करो।"""
        path = os.path.join(self.save_dir, "checkpoint.pt")

        # HF से try करो
        if not os.path.exists(path) and self.hf_repo:
            self._download_file("checkpoint.pt", path)

        if not os.path.exists(path):
            return 0, float("inf")

        ckpt = torch.load(path, map_location=device)
        model.load_state_dict(ckpt["model"])
        if optimizer and "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])

        print(f"✅ Checkpoint loaded (step={ckpt['step']}, loss={ckpt['loss']:.4f})")
        return ckpt["step"], ckpt["loss"]

    def save_final(
        self,
        model:   nn.Module,
        config:  Optional[dict] = None,
        prefix:  str = "",
    ):
        """Final model save।"""
        # Weights
        wt_path = os.path.join(self.save_dir, f"{prefix}model.pt")
        cpu_state = {k: v.cpu() for k, v in model.state_dict().items()}
        torch.save(cpu_state, wt_path)

        # Config
        if config:
            cfg_path = os.path.join(self.save_dir, "config.json")
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(config, f, indent=2, ensure_ascii=False)

        # HF Upload
        if self.hf_repo and self.hf_token:
            self._upload_folder()
            print(f"☁️ Uploaded to: {self.hf_repo}")

    def _upload_file(self, local_path: str, repo_path: str):
        try:
            from huggingface_hub import HfApi
            api = HfApi()
            api.upload_file(
                path_or_fileobj=local_path,
                path_in_repo=repo_path,
                repo_id=self.hf_repo,
                token=self.hf_token,
            )
        except Exception as e:
            print(f"⚠️ HF upload failed: {e}")

    def _upload_folder(self):
        try:
            from huggingface_hub import HfApi
            api = HfApi()
            api.upload_folder(
                folder_path=self.save_dir,
                repo_id=self.hf_repo,
                token=self.hf_token,
            )
        except Exception as e:
            print(f"⚠️ HF upload failed: {e}")

    def _download_file(self, repo_path: str, local_path: str):
        try:
            from huggingface_hub import hf_hub_download
            p = hf_hub_download(self.hf_repo, repo_path, token=self.hf_token)
            shutil.copy(p, local_path)
        except:
            pass
