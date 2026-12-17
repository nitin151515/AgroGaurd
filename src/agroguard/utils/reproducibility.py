"""Deterministic seeding and compute device selection."""

from __future__ import annotations

import os
import random
from typing import Optional

import numpy as np
import torch


def seed_everything(seed: int = 42, deterministic: bool = True) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch backends."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = not deterministic


def make_worker_init_fn(base_seed: int):
    """Create a deterministic DataLoader worker_init_fn."""

    def _init_fn(worker_id: int) -> None:
        worker_seed = (base_seed + worker_id) % (2**32)
        np.random.seed(worker_seed)
        random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    return _init_fn


def make_generator(seed: int) -> torch.Generator:
    """Create a seeded torch.Generator for reproducible DataLoader shuffling."""
    gen = torch.Generator()
    gen.manual_seed(seed)
    return gen


def resolve_device(preferred: Optional[str] = None) -> torch.device:
    """Resolve the best available compute device or validate a requested one."""
    if preferred and preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
