"""Paths and constants for Phase-3B explicit gene-baseline + HiCF structural-state modeling."""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PHASE3B = REPO / "experiments" / "phase3b_baseline_state_fusion"
PHASE3A = REPO / "experiments" / "phase3a_biosample_specific_hicf_validation"
PHASE2A = REPO / "experiments" / "phase2a_cb_hicf_cross_attention"
PHASE2B = REPO / "experiments" / "phase2b_center_anchored_distal_fusion"
PHASE2 = REPO / "experiments" / "chrombert_phase2"
PHASE1 = REPO / "experiments" / "phase1_hicf_tss_row_audit"

COHORT_DIR = PHASE2 / "cohort"
CACHE_CB = PHASE2 / "cache"
PHASE1_REPS = PHASE1 / "cache" / "phase1_representations.npz"
P2A_SCALERS = PHASE2A / "cache" / "modality_scalers.npz"
P2A_PER_SEED = PHASE2A / "metrics" / "phase2a_per_seed.csv"
P3A_PERM = PHASE3A / "swaps" / "m1_permutation_predictions.npz"

SCRIPTS = PHASE3B / "scripts"
LOGS = PHASE3B / "logs"
MODELS = PHASE3B / "models"
CACHE = PHASE3B / "cache"
DIAG = PHASE3B / "diagnostics"
PREDS = PHASE3B / "predictions"
DECOMP = PHASE3B / "decomposition"
MODDIAG = PHASE3B / "modulation_diagnostics"
PERM = PHASE3B / "permutation"
SANITY = PHASE3B / "sanity_checks"
FIGURES = PHASE3B / "figures"
REPO_REPORTS = REPO / "reports"

CELLS = ("GM12878", "K562", "IMR90")
SEEDS = (42, 17, 23, 31, 47)
PERM_SEEDS = (101, 102, 103, 104, 105)
VAL_CHROM = "chr4"
TEST_CHROMS = frozenset({"chr5", "chr11", "chr14"})
CENTER_IDX = 7
D_MODEL = 256
GENES_PER_BATCH = 85  # 85 genes x 3 biosamples = 255 rows ~ batch_size 256
BOOTSTRAP_N = 1000
BOOTSTRAP_SEED = 2026

F0_EXPECTED = {"val_mse": 0.9512, "val_pearson": 0.8636, "tol_mse": 0.03, "tol_pearson": 0.01}

TRAIN_CFG = {
    "loss": "MSE",
    "optimizer": "AdamW",
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "batch_size": 256,
    "genes_per_batch": GENES_PER_BATCH,
    "max_epochs": 200,
    "patience": 20,
    "dropout": 0.1,
    "seeds": list(SEEDS),
    "d_model": D_MODEL,
    "checkpoint_criterion": "lowest_validation_mse (chr4)",
    "encoders_frozen": True,
    "scalers": "train-only StandardScaler (CB on train rows; HiCF on all 15 tokens of train rows, as Phase 2A/2B)",
}
