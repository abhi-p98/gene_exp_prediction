"""Temporarily patch TRAIN_CFG dicts so LR/WD/dropout take effect without editing locked sources.

Trainers read phase4a_paths.TRAIN_CFG (same object as phase4a_common.TRAIN_CFG).
Model constructors read shared.TRAIN_CFG (a dict *copy* used by OutputGate and LatentGate).
Both must be updated before make_model + train.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from hpo_paths import BASELINE


@contextmanager
def patched_train_cfg(overrides: dict) -> Iterator[dict]:
    """Apply lr / weight_decay / dropout (and optional fixed keys) then restore."""
    from fe.models import locked

    p4 = locked()["p4"]
    import sys
    from pathlib import Path

    three_scripts = Path(__file__).resolve().parents[3] / "experiments/scalar_gated_three_modality/scripts"
    if str(three_scripts) not in sys.path:
        sys.path.insert(0, str(three_scripts))
    import shared  # noqa: WPS433

    targets = [p4.TRAIN_CFG, shared.TRAIN_CFG]
    import phase4a_paths as p4p  # noqa: WPS433

    if p4p.TRAIN_CFG is not p4.TRAIN_CFG:
        targets.append(p4p.TRAIN_CFG)

    backups = [{k: cfg[k] for k in cfg} for cfg in targets]
    applied = dict(BASELINE)
    applied.update({k: overrides[k] for k in ("lr", "weight_decay", "dropout") if k in overrides})
    for key in ("batch_size", "max_epochs", "patience", "gate_bias_init"):
        applied[key] = overrides.get(key, BASELINE[key])

    try:
        for cfg in targets:
            for key in ("lr", "weight_decay", "dropout", "batch_size", "max_epochs", "patience", "gate_bias_init"):
                cfg[key] = applied[key]
        yield applied
    finally:
        for cfg, backup in zip(targets, backups):
            cfg.clear()
            cfg.update(backup)


def inspect_dropout(model) -> list[float]:
    """Collect Dropout.p values present in the constructed module tree."""
    import torch.nn as nn

    return [float(m.p) for m in model.modules() if isinstance(m, nn.Dropout)]
