"""Paths for Phase-1 HiCF TSS-row packaging (config-driven)."""

from __future__ import annotations

from extraction.bootstrap import ensure_sys_path
from extraction.config import chrombert_paths, hic_paths, work_dir

ensure_sys_path()
_WD = work_dir()
_H = hic_paths()
_C = chrombert_paths()

REPO = _WD
PHASE1 = _WD / "hicfoundation" / "phase1_tss_row"
PHASE2 = _WD / "chrombert"

COHORT_DIR = _C["cohort_dir"]
E4A_ROOT = _WD / "hicfoundation" / "E4A"
E4A_HUMAN = E4A_ROOT / "human"
E4A_PER_CELL = E4A_ROOT / "per_cell"
EXISTING_CENTRAL_ROW = E4A_HUMAN / "central_row_cohort.npz"

GTF = _H.get("gtf")
HICF_CKPT = _H["checkpoint"]

SCRIPTS = PHASE1 / "scripts"
SLURM = PHASE1 / "slurm"
LOGS = PHASE1 / "logs"
DIAG = PHASE1 / "diagnostics"
CACHE = PHASE1 / "cache"
MODELS = PHASE1 / "models"
METRICS = PHASE1 / "metrics"
REPORTS = PHASE1 / "reports"
ARTIFACTS = PHASE1 / "artifacts"
REPO_REPORTS = _WD / "reports"

CELLS = ("GM12878", "K562", "IMR90")
SEEDS = (42, 17, 23, 31, 47)
VAL_CHROM = "chr4"
TEST_CHROMS = frozenset({"chr5", "chr11", "chr14"})

RESOLUTION_BP = 5000
WINDOW_BINS = 240
PATCH_SIZE = 16
GRID_TOKENS = WINDOW_BINS // PATCH_SIZE
CENTER_IDX = GRID_TOKENS // 2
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
    "lr_search": "none_match_phase2_fixed_1e-3",
}
