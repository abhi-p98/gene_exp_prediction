"""Paths and constants for Phase 4A — lock MIX-conditioned ChromBERT core."""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PHASE2 = REPO / "experiments" / "chrombert_phase2"
PHASE3B = REPO / "experiments" / "chrombert_phase3b"
PHASE4A = REPO / "experiments" / "chrombert_phase4a"
P3B_SCRIPTS = PHASE3B / "scripts"
P3A_SCRIPTS = REPO / "experiments" / "chrombert_phase3a" / "scripts"

COHORT_DIR = PHASE2 / "cohort"
CACHE_CB = PHASE2 / "cache"
E3A_HUMAN = REPO / "experiments/mixhic_epigenomic_prediction/E3A_dataset/human"
CHROMBERT_META_TSV = REPO / "cache/chrombert/hg38_1kb/config/hg38_6k_meta.tsv"
CHROMBERT_META_JSON = REPO / "cache/chrombert/hg38_1kb/config/hg38_6k_meta.json"

MODELS = PHASE4A / "models"
ARTIFACTS = PHASE4A / "artifacts"
DIAG = PHASE4A / "diagnostics"
LOGS = PHASE4A / "logs"
REPORTS = PHASE4A / "reports"
REPO_REPORTS = REPO / "reports"

SEEDS = (42, 17, 23, 31, 47)
CELLS = ("GM12878", "K562", "IMR90")
D_MODEL = 256

TRAIN_CFG = {
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "batch_size": 256,
    "max_epochs": 200,
    "patience": 20,
    "dropout": 0.1,
    "gate_bias_init": -2.2,
}

# Primary architecture comparison uses mean±SD of per-seed metrics.
# Ensemble metrics are reported separately.
