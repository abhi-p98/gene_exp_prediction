"""Isolated paths for HPO-3 final held-out test evaluation.

Writes only under this extension. Never modifies hpo3_per_fold studies,
Optuna databases, or original_gates_v1 results.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FE = ROOT.parents[1]
REPO = FE.parent
OG = FE / "extensions" / "original_gates_v1"
HPO3 = FE / "extensions" / "hpo3_per_fold"

sys.dont_write_bytecode = True
# Insert lowest-priority first so ROOT ends up at sys.path[0] and wins name collisions
# (fold_cache, run_unit, …) over hpo3_per_fold.
for path in (str(FE), str(HPO3), str(OG), str(ROOT)):
    if path in sys.path:
        sys.path.remove(path)
    sys.path.insert(0, path)

MODELS = ("GES_SCALAR_C_E", "SG_HE_C", "SG_CE_H")
ARCH_NAME = {
    "GES_SCALAR_C_E": "LatentGate-Scalar (C ← E)",
    "SG_HE_C": "OutputGate (H+E ← C)",
    "SG_CE_H": "OutputGate (C+E ← H)",
}
ARCH_FROM_NAME = {v: k for k, v in ARCH_NAME.items()}

PHASE2_FOLDS = (
    ("E01_human_chrom", "all", "human"),
    ("E03_human_lobo", "holdout_GM12878", "human"),
    ("E03_human_lobo", "holdout_K562", "human"),
    ("E03_human_lobo", "holdout_IMR90", "human"),
    ("E04_mouse_chrom", "all", "mouse"),
    ("E06_mouse_xbio", "ES_E14_to_CH12LX", "mouse"),
    ("E06_mouse_xbio", "CH12LX_to_ES_E14", "mouse"),
    ("E07_cross_species", "human_to_mouse", "human"),
    ("E08_cross_species_reverse", "mouse_to_human", "mouse"),
)

# Locked final-evaluation seed list (global.yaml / original_gates_v1).
SEEDS = (
    42, 17, 23, 31, 47, 1726, 2883, 5406, 1972, 8658,
    4499, 3173, 5174, 5066, 4247, 8406, 824, 234, 6715, 5067,
)

HUMAN_FINAL = ("chr2", "chr9", "chr16", "chr17")
MOUSE_FINAL = ("chr2", "chr3", "chr16")

# Primary final-test headline scope (matches consolidate_final_test_results.py).
PRIMARY_SCOPE = {
    ("E01_human_chrom", "all"): "absolute/all",
    ("E03_human_lobo", "holdout_GM12878"): "absolute/heldout",
    ("E03_human_lobo", "holdout_K562"): "absolute/heldout",
    ("E03_human_lobo", "holdout_IMR90"): "absolute/heldout",
    ("E04_mouse_chrom", "all"): "absolute/all",
    ("E06_mouse_xbio", "ES_E14_to_CH12LX"): "absolute/heldout",
    ("E06_mouse_xbio", "CH12LX_to_ES_E14"): "absolute/heldout",
    ("E07_cross_species", "human_to_mouse"): "absolute/all",
    ("E08_cross_species_reverse", "mouse_to_human"): "absolute/all",
}

HELDOUT = {
    ("E03_human_lobo", "holdout_GM12878"): "GM12878",
    ("E03_human_lobo", "holdout_K562"): "K562",
    ("E03_human_lobo", "holdout_IMR90"): "IMR90",
    ("E06_mouse_xbio", "ES_E14_to_CH12LX"): "CH12LX",
    ("E06_mouse_xbio", "CH12LX_to_ES_E14"): "ES_E14",
}

SETTINGS = {
    ("E01_human_chrom", "all"): ("Human Seen", "All human source biosamples", "Human Seen"),
    ("E03_human_lobo", "holdout_GM12878"): ("Human LOBO", "GM12878 held out", "Human LOBO, GM12878 held out"),
    ("E03_human_lobo", "holdout_K562"): ("Human LOBO", "K562 held out", "Human LOBO, K562 held out"),
    ("E03_human_lobo", "holdout_IMR90"): ("Human LOBO", "IMR90 held out", "Human LOBO, IMR90 held out"),
    ("E04_mouse_chrom", "all"): ("Mouse Seen", "Both mouse source biosamples", "Mouse Seen"),
    ("E06_mouse_xbio", "ES_E14_to_CH12LX"): ("Mouse Cross-Biosample", "ES-E14 → CH12.LX", "Mouse Cross-Biosample, ES-E14 → CH12.LX"),
    ("E06_mouse_xbio", "CH12LX_to_ES_E14"): ("Mouse Cross-Biosample", "CH12.LX → ES-E14", "Mouse Cross-Biosample, CH12.LX → ES-E14"),
    ("E07_cross_species", "human_to_mouse"): ("Human → Mouse", "Mouse target validation", "Human → Mouse"),
    ("E08_cross_species_reverse", "mouse_to_human"): ("Mouse → Human", "Human target validation", "Mouse → Human"),
}

BASELINE = {
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "dropout": 0.1,
    "batch_size": 256,
    "max_epochs": 200,
    "patience": 20,
    "gate_bias_init": -2.2,
    "optimizer": "AdamW",
    "scheduler": None,
}

OUTPUTS = (
    "config.json",
    "model.pt",
    "scalers.npz",
    "history.json",
    "predictions.parquet",
    "metrics.json",
    "runtime.json",
)

N_STUDIES = len(MODELS) * len(PHASE2_FOLDS)
N_UNITS = N_STUDIES * len(SEEDS)


def results_root(*, smoke: bool = False) -> Path:
    return ROOT / ("smoke" if smoke else "results")


def unit_dir(model: str, experiment: str, fold: str, seed: int, config_id: str, *, smoke: bool = False) -> Path:
    return results_root(smoke=smoke) / model / experiment / fold / config_id / f"seed_{seed}"


def study_key(model: str, experiment: str, fold: str) -> str:
    return f"{model}__{experiment}__{fold}"


def all_study_specs() -> list[tuple[str, str, str, str]]:
    return [(model, exp, fold, source) for model in MODELS for exp, fold, source in PHASE2_FOLDS]


def dump_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n")
