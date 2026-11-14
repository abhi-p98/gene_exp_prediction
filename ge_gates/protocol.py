"""Locked evaluation protocol constants."""

from __future__ import annotations

MODELS = ("GES_SCALAR_C_E", "SG_HE_C", "SG_CE_H")
ARCH_NAME = {
    "GES_SCALAR_C_E": "LatentGate-Scalar (C ← E)",
    "SG_HE_C": "OutputGate (H+E ← C)",
    "SG_CE_H": "OutputGate (C+E ← H)",
}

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

SEEDS = (
    42, 17, 23, 31, 47, 1726, 2883, 5406, 1972, 8658,
    4499, 3173, 5174, 5066, 4247, 8406, 824, 234, 6715, 5067,
)

HUMAN_FINAL = ("chr2", "chr9", "chr16", "chr17")
MOUSE_FINAL = ("chr2", "chr3", "chr16")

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


def primary_scope_for(
    experiment: str,
    fold: str,
    *,
    exp: dict | None = None,
    fold_cfg: dict | None = None,
) -> str:
    """Primary metric path under metrics['splits']['final'] (kind/name).

    Locked protocol folds use PRIMARY_SCOPE. Custom panels may set
    ``primary_final_scope`` on the experiment YAML, else we infer
    absolute/heldout when the fold has held-out biosamples.
    """
    if (experiment, fold) in PRIMARY_SCOPE:
        return PRIMARY_SCOPE[(experiment, fold)]
    if exp and exp.get("primary_final_scope"):
        return str(exp["primary_final_scope"])
    if fold_cfg and fold_cfg.get("heldout_biosamples"):
        return "absolute/heldout"
    return "absolute/all"

OUTPUTS = (
    "config.json",
    "model.pt",
    "scalers.npz",
    "history.json",
    "predictions.parquet",
    "metrics.json",
    "runtime.json",
)
