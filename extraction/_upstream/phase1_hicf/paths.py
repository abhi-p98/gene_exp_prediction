"""Paths and constants for Phase-1 HiCF TSS-row audit (isolated outputs)."""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PHASE1 = REPO / "experiments" / "phase1_hicf_tss_row_audit"
PHASE2 = REPO / "experiments" / "chrombert_phase2"
PHASE3A = REPO / "experiments" / "chrombert_phase3a"

COHORT_DIR = PHASE2 / "cohort"
E4A_ROOT = REPO / "experiments" / "mixhic_epigenomic_prediction" / "E4A_hicfoundation_embeddings"
E4A_HUMAN = E4A_ROOT / "human"
E4A_PER_CELL = E4A_ROOT / "per_cell"
# Existing audited central_row aligned to E3A-CB-COMMON (READ ONLY — do not overwrite).
EXISTING_CENTRAL_ROW = PHASE3A / "cache" / "central_row_cohort.npz"

GTF = REPO / "datasets_source" / "reference" / "annotations" / "gencode.v50.annotation.gtf.gz"
HICF_CKPT = REPO / "foundation_tools" / "HiCFoundation" / "checkpoints" / "hicfoundation_pretrain.pth.tar"

SCRIPTS = PHASE1 / "scripts"
SLURM = PHASE1 / "slurm"
LOGS = PHASE1 / "logs"
DIAG = PHASE1 / "diagnostics"
CACHE = PHASE1 / "cache"
MODELS = PHASE1 / "models"
METRICS = PHASE1 / "metrics"
REPORTS = PHASE1 / "reports"
ARTIFACTS = PHASE1 / "artifacts"
REPO_REPORTS = REPO / "reports"

CELLS = ("GM12878", "K562", "IMR90")
SEEDS = (42, 17, 23, 31, 47)
VAL_CHROM = "chr4"
TEST_CHROMS = frozenset({"chr5", "chr11", "chr14"})

RESOLUTION_BP = 5000
WINDOW_BINS = 240
PATCH_SIZE = 16
GRID_TOKENS = WINDOW_BINS // PATCH_SIZE  # 15
CENTER_IDX = GRID_TOKENS // 2  # 7
EMBED_DIM = 1024

TRAIN_CFG = {
    "loss": "MSE",
    "optimizer": "AdamW",
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "batch_size": 256,
    "max_epochs": 200,
    "patience": 20,
    "dropout": 0.1,
    "seeds": list(SEEDS),
    # Match Phase-2 HiCF_patch_MLP protocol exactly (no LR grid in validated baseline).
    "lr_search": "none_match_phase2_fixed_1e-3",
}
