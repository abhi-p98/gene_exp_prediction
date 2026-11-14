"""Read-only reuse of the validated train14 infrastructure."""

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
PRIOR = REPO / "experiments/scalar_gated_three_modality"
sys.dont_write_bytecode = True
sys.path.insert(0, str(PRIOR / "scripts"))
from shared import TRAIN_CFG, f1c, locked, metrics, require, sources  # noqa: E402
from data import load_data  # noqa: E402
from reporting import records  # noqa: E402

SEEDS = (42, 17, 23, 31, 47)
DIMS = {"C": 768, "H": 1024, "E": 1024}
MODELS = {
    "GES_SCALAR_C_E": ("C", "E", True),
    "GES_SCALAR_C_H": ("C", "H", True),
    "GES_SCALAR_E_H": ("E", "H", True),
    "GES_SCALAR_H_E": ("H", "E", True),
    "CONCAT_C_E": ("C", "E", False),
    "CONCAT_C_H": ("C", "H", False),
    "CONCAT_H_E": ("H", "E", False),
}
MATCHED = {
    "GES_SCALAR_C_E": "CONCAT_C_E",
    "GES_SCALAR_C_H": "CONCAT_C_H",
    "GES_SCALAR_E_H": "CONCAT_H_E",
    "GES_SCALAR_H_E": "CONCAT_H_E",
}


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def input_hashes(data):
    import numpy as np
    return {key: hashlib.sha256(np.ascontiguousarray(data[key]).tobytes()).hexdigest()
            for key in ("C", "H", "E", "y")}


def provenance():
    paths = [sources.COHORT_FEATS, sources.COHORT_GENES, sources.CB_H5,
             sources.PHASE1_REPS, sources.E3A_HUMAN / "embeddings_primary.npz",
             sources.E3A_HUMAN / "metadata_primary.parquet", sources.SPLIT_PLAN,
             sources.CKPT / "scalers_train14.npz",
             sources.PREDS / "cohort_index_phase3e.npz",
             sources.PREDS / "Gated_ES_T14_predictions.npz"]
    # Hash historical code, configurations, checkpoints and reports, not volatile logs.
    for folder in (sources.PHASE4A / "scripts", sources.PHASE3E / "scripts",
                   sources.PHASE3B / "scripts", PRIOR):
        paths.extend(p for p in folder.rglob("*") if p.is_file()
                     and p.suffix in (".py", ".json", ".pt", ".npz", ".md")
                     and "__pycache__" not in p.parts)
    paths.extend(sources.CKPT / f"Gated_ES_T14_seed{seed}.pt" for seed in SEEDS)
    paths.extend([sources.PHASE3E / "diagnostics/all_per_seed_metrics_long.csv",
                  sources.PHASE3E / "diagnostics/train_per_seed.csv"])
    return {str(p.relative_to(REPO)): sha_file(p) for p in sorted(set(paths))}
