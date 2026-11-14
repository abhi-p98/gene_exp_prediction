"""Shared paths for ChromBERT extraction (config-driven)."""

from __future__ import annotations

from pathlib import Path

from extraction.bootstrap import ensure_sys_path
from extraction.config import chrombert_paths, work_dir

ensure_sys_path()
_P = chrombert_paths()
_WD = work_dir()

REPO = _WD  # writes stay under extraction work_dir
PHASE2 = _WD / "chrombert"

CHROMBERT_SRC = _P["src"]
CHROMBERT_DATA = _P["data_dir"]
CKPT = _P["checkpoint"]
HDF5 = _P["hdf5"]
MASK_TSV = _P["mask_tsv"]

COHORT_DIR = _P["cohort_dir"]
CACHE_DIR = _P["cache_dir"]
BASELINES_DIR = PHASE2 / "baselines"
CB_MODELS_DIR = PHASE2 / "chrombert_models"
DIAG = PHASE2 / "diagnostics"
ARTIFACTS = PHASE2 / "artifacts"
LOGS = PHASE2 / "logs"
REPORTS = PHASE2 / "reports"

# Optional mapping from prior ChromBERT phase-1 gene↔region join
MAPPING = _P["mapping"] or (ARTIFACTS / "e3a_gene_chrombert_mapping.parquet")

# E3A human dataset (MIX stage output) — used by build_e3a_cb_common
from extraction.config import mixhic_paths  # noqa: E402

_MIX = mixhic_paths()
E3A_HUMAN = Path(_MIX["e3a_out"]) / "human"
E4A_HUMAN = _WD / "hicfoundation" / "E4A" / "human"

SEEDS = (42, 17, 23, 31, 47)
VAL_CHROM = "chr4"
TEST_CHROMS = frozenset({"chr5", "chr11", "chr14"})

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
}
