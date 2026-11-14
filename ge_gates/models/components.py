"""Shared adapters/heads and training defaults (from verified phase3b / phase4a sources)."""

from __future__ import annotations

import os
import random

import numpy as np
import torch
import torch.nn as nn

D_MODEL = 256

# Locked baseline training config (overridden per-unit via cfg_patch).
TRAIN_CFG: dict = {
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "batch_size": 256,
    "max_epochs": 200,
    "patience": 20,
    "dropout": 0.1,
    "gate_bias_init": -2.2,
}

# OutputGate gate-network constants (from scalar_gated_three_modality/config.json).
GATE_CONFIG = {
    "gate_hidden_dim": 256,
    "gate_final_weight_std": 0.001,
    "gate_final_bias": 0.0,
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def make_adapter(in_dim: int, d: int = D_MODEL, dropout: float = 0.1) -> nn.Sequential:
    """Verified phase3b adapter: Linear → LayerNorm → GELU → Dropout."""
    return nn.Sequential(nn.Linear(in_dim, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dropout))


def make_fusion_head(in_dim: int, dropout: float = 0.1, hidden: int = 256) -> nn.Sequential:
    """Verified phase3b fusion head: in→hidden→ReLU→Drop→128→ReLU→Drop→1."""
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, 128),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(128, 1),
    )


def mlp_head(in_dim: int, dropout: float) -> nn.Sequential:
    """Verified phase4a _mlp_head used by LatentGate-Scalar."""
    return nn.Sequential(
        nn.Linear(in_dim, 256),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(128, 1),
    )
