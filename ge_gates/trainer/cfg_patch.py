"""Temporarily patch TRAIN_CFG so LR / weight decay / dropout take effect."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from ge_gates.models import components
from ge_gates.models.components import TRAIN_CFG

BASELINE = {
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "dropout": 0.1,
    "batch_size": 256,
    "max_epochs": 200,
    "patience": 20,
    "gate_bias_init": -2.2,
}


@contextmanager
def patched_train_cfg(overrides: dict) -> Iterator[dict]:
    """Apply lr / weight_decay / dropout then restore the shared TRAIN_CFG dict."""
    targets = [TRAIN_CFG, components.TRAIN_CFG]
    # Deduplicate if same object
    uniq = []
    for cfg in targets:
        if cfg not in uniq:
            uniq.append(cfg)
    backups = [{k: cfg[k] for k in cfg} for cfg in uniq]
    applied = dict(BASELINE)
    applied.update({k: overrides[k] for k in ("lr", "weight_decay", "dropout") if k in overrides})
    for key in ("batch_size", "max_epochs", "patience", "gate_bias_init"):
        applied[key] = overrides.get(key, BASELINE[key])
    try:
        for cfg in uniq:
            for key in ("lr", "weight_decay", "dropout", "batch_size", "max_epochs", "patience", "gate_bias_init"):
                cfg[key] = applied[key]
        yield applied
    finally:
        for cfg, backup in zip(uniq, backups):
            cfg.clear()
            cfg.update(backup)


def inspect_dropout(model) -> list[float]:
    import torch.nn as nn

    return [float(m.p) for m in model.modules() if isinstance(m, nn.Dropout)]
