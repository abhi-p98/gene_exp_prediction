"""Load per-architecture × experiment × fold tuned hyperparameters."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ge_gates.paths import CONFIGS
from ge_gates.trainer.cfg_patch import BASELINE

_CATALOG: dict[str, Any] | None = None


def catalog_path() -> Path:
    return CONFIGS / "hyperparameters" / "winners_27.json"


def load_catalog() -> dict[str, Any]:
    global _CATALOG
    if _CATALOG is None:
        _CATALOG = json.loads(catalog_path().read_text())
    return _CATALOG


def normalize_dropout(dropout: float) -> float:
    return float(round(round(float(dropout) / 0.05) * 0.05, 2))


def config_id(hp: dict) -> str:
    payload = {
        "lr": float(hp["lr"]),
        "weight_decay": float(hp["weight_decay"]),
        "dropout": normalize_dropout(hp["dropout"]),
        "batch_size": int(BASELINE["batch_size"]),
        "max_epochs": int(BASELINE["max_epochs"]),
        "patience": int(BASELINE["patience"]),
        "gate_bias_init": float(BASELINE["gate_bias_init"]),
        "optimizer": "AdamW",
        "scheduler": None,
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]
    return f"cfg_{digest}"


# Fallback when training a new panel that has no locked HPO winner yet.
DEFAULT_HP_SOURCE = ("E01_human_chrom", "all")


def winner_for(model: str, experiment: str, fold: str) -> dict[str, Any]:
    for row in load_catalog()["winners"]:
        if row["architecture"] == model and row["experiment"] == experiment and row["fold"] == fold:
            return row
    raise KeyError(f"no tuned hyperparameters for {model} {experiment}/{fold}")


def resolve_winner(
    model: str,
    experiment: str,
    fold: str,
    *,
    hp_from: str | None = None,
    lr: float | None = None,
    weight_decay: float | None = None,
    dropout: float | None = None,
) -> dict[str, Any]:
    """Resolve HPs for a train unit.

    Priority:
      1. Explicit --lr / --weight-decay / --dropout (all three required together)
      2. Exact catalog match for (model, experiment, fold)
      3. --hp-from experiment/fold catalog entry
      4. Catalog entry for DEFAULT_HP_SOURCE (E01_human_chrom/all) for this architecture
    """
    explicit = (lr is not None, weight_decay is not None, dropout is not None)
    if any(explicit) and not all(explicit):
        raise ValueError("pass all of --lr, --weight-decay, and --dropout together (or none)")
    if all(explicit):
        hp = {"lr": float(lr), "weight_decay": float(weight_decay), "dropout": normalize_dropout(float(dropout))}
        return {
            "architecture": model,
            "experiment": experiment,
            "fold": fold,
            "config_id": config_id(hp),
            "best_optuna_trial": -1,
            "learning_rate": hp["lr"],
            "weight_decay": hp["weight_decay"],
            "dropout": hp["dropout"],
            "hpo_validation_mse_mean": None,
            "hp_source": "cli_override",
        }

    try:
        row = dict(winner_for(model, experiment, fold))
        row["hp_source"] = f"catalog:{experiment}/{fold}"
        return row
    except KeyError:
        pass

    if hp_from:
        if "/" not in hp_from:
            raise ValueError("--hp-from must be experiment/fold (e.g. E01_human_chrom/all)")
        src_exp, src_fold = hp_from.split("/", 1)
        row = dict(winner_for(model, src_exp, src_fold))
        row["hp_source"] = f"hp_from:{src_exp}/{src_fold}"
        return row

    src_exp, src_fold = DEFAULT_HP_SOURCE
    row = dict(winner_for(model, src_exp, src_fold))
    row["hp_source"] = f"fallback:{src_exp}/{src_fold}"
    return row


def list_studies() -> list[dict[str, Any]]:
    return list(load_catalog()["winners"])
