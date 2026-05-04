"""
chanakya/utils/monitor.py
Training Monitor
Creator: A.S. Rajput (GyanAISystems) 🇮🇳
"""

import time
from typing import List, Dict
from collections import deque


class TrainingMonitor:
    """
    Training को track करो।
    Loss history, speed, ETA।
    """

    def __init__(self, window: int = 20):
        self.window     = window
        self.losses     = deque(maxlen=window)
        self.lrs        = []
        self.steps      = []
        self.start_time = time.time()

    def log(self, step: int, loss: float, lr: float):
        self.losses.append(loss)
        self.lrs.append(lr)
        self.steps.append(step)

    def smooth_loss(self) -> float:
        if not self.losses:
            return 0.0
        return sum(self.losses) / len(self.losses)

    def speed(self) -> float:
        """Steps per second।"""
        elapsed = time.time() - self.start_time
        return len(self.steps) / max(elapsed, 1)

    def eta(self, total_steps: int) -> float:
        """Estimated time remaining (seconds)।"""
        current = self.steps[-1] if self.steps else 0
        spd     = self.speed()
        remaining = total_steps - current
        return remaining / max(spd, 1e-6)

    def summary(self) -> Dict:
        return {
            "smooth_loss": self.smooth_loss(),
            "min_loss":    min(self.losses) if self.losses else 0,
            "steps_done":  len(self.steps),
            "elapsed_min": (time.time() - self.start_time) / 60,
        }
