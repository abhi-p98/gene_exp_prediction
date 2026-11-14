"""Shared paths and constants for ChromBERT Phase 2."""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PHASE1 = REPO / "experiments" / "chrombert_phase1"
PHASE2 = REPO / "experiments" / "chrombert_phase2"

MAPPING = PHASE1 / "artifacts" / "e3a_gene_chrombert_mapping.parquet"
E3A_HUMAN = REPO / "experiments/mixhic_epigenomic_prediction/E3A_dataset/human"
E4A_HUMAN = REPO / "experiments/mixhic_epigenomic_prediction/E4A_hicfoundation_embeddings/human"

CHROMBERT_DATA = REPO / "cache" / "chrombert" / "hg38_1kb"
CKPT = CHROMBERT_DATA / "checkpoint" / "hg38_6k_1kb_pretrain.ckpt"
HDF5 = CHROMBERT_DATA / "hg38_6k_1kb.hdf5"
MASK_TSV = CHROMBERT_DATA / "config" / "hg38_6k_mask_matrix.tsv"
CHROMBERT_SRC = REPO / "foundation_tools" / "ChromBERT"

COHORT_DIR = PHASE2 / "cohort"
CACHE_DIR = PHASE2 / "cache"
BASELINES_DIR = PHASE2 / "baselines"
CB_MODELS_DIR = PHASE2 / "chrombert_models"
DIAG = PHASE2 / "diagnostics"
ARTIFACTS = PHASE2 / "artifacts"
LOGS = PHASE2 / "logs"
REPORTS = PHASE2 / "reports"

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
