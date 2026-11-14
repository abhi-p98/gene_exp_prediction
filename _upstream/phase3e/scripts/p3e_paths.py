"""Paths and constants for Phase 3E (F1C_HES: ChromBERT baseline + centered HiCF/MIX E-S state branch).

Phase 3B (F1C) and Phase 4A (Gated_ES) code is imported read-only; no earlier artifact is written.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
EXP = REPO / "experiments"
PHASE3E = EXP / "phase3e_centered_dual_state"
PHASE3D = EXP / "phase3d_mix_es_residual_probe"
PHASE3C = EXP / "phase3c_f1c_protocol_lock"
PHASE3B = EXP / "phase3b_baseline_state_fusion"
PHASE3A = EXP / "phase3a_biosample_specific_hicf_validation"
PHASE4A = EXP / "chrombert_phase4a"
PHASE2 = EXP / "chrombert_phase2"
PHASE2A = EXP / "phase2a_cb_hicf_cross_attention"
PHASE1 = EXP / "phase1_hicf_tss_row_audit"
E3A_HUMAN = EXP / "mixhic_epigenomic_prediction" / "E3A_dataset" / "human"

# Phase 3B first so that its `paths` / `common` modules win the import cache.
for p in (PHASE4A / "scripts", PHASE3B / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

COHORT_FEATS = PHASE2 / "cohort" / "e3a_cb_common_features.npz"
COHORT_GENES = PHASE2 / "cohort" / "e3a_cb_common_genes.parquet"
CB_H5 = PHASE2 / "cache" / "chrombert_region_emb.hdf5"
PHASE1_REPS = PHASE1 / "cache" / "phase1_representations.npz"
SPLIT_PLAN = PHASE3C / "final_split_plan.json"

# reference predictions (read-only)
REF_M0 = PHASE3A / "predictions" / "phase3a_predictions.npz"          # M0_seed{s}  (ChromBERT-only, Phase 2A C0)
REF_M0_CKPT = PHASE2A / "models"                                     # C0_seed{s}.pt
REF_F1C = PHASE3D / "predictions" / "E0_F1C_predictions.npz"          # pred/mu/r_seed{s} (locked F1C, final rows NaN)
REF_E1 = PHASE3D / "predictions" / "E1_predictions.npz"               # pred/delta_seed{s}
REF_GATED = PHASE4A / "artifacts" / "predictions.npz"                 # Gated_ES_seed{s}
REF_GATED_CKPT = PHASE4A / "models"
REF_E1_PARAMS = PHASE3D / "parameter_counts.csv"

PREDS = PHASE3E / "predictions"
CKPT = PHASE3E / "checkpoints"
DIAG = PHASE3E / "diagnostics"
FIGURES = PHASE3E / "figures"
LOGS = PHASE3E / "logs"

CELLS = ("GM12878", "K562", "IMR90")
SEEDS = (42, 17, 23, 31, 47)
DERANGEMENTS = {"d1": 1, "d2": 2}  # donor for biosample k is biosample (k + shift) % 3 of the same gene
BOOTSTRAP_N = 1000
BOOTSTRAP_SEED = 2026
CENTER_IDX = 7

TRAIN_CHROMS = ("chr1", "chr3", "chr6", "chr7", "chr8", "chr10", "chr12", "chr13", "chr15",
                "chr18", "chr19", "chr20", "chr21", "chr22")
VAL_CHROM = "chr4"
DEV_CHROMS = ("chr5", "chr11", "chr14")
FINAL_CHROMS = ("chr2", "chr9", "chr16", "chr17")  # dropped at load time; never forwarded, scored or inspected

REF_EXPECTED = {  # locked-report values (validation chr4 / dev-test chr5,11,14 seed-mean MSE)
    "M0": {"val_mse": 1.1925, "source": "Phase 3A report (M0 = Phase 2A C0)"},
    "F1C": {"val_mse": 0.8944, "test_mse": 1.1370, "source": "Phase 3B/3C reports"},
    "Gated_ES": {"val_mse": 0.8476, "test_mse": 1.1174, "source": "ChromBERT Phase 4A report"},
    "E1": {"val_mse": 0.8723, "test_mse": 1.1240, "source": "Phase 3D report"},
}
REF_TOL = 5e-4
