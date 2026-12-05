"""E-S pretrain protocol constants (chrom splits, shapes, path resolution).

Hi-C patches for multimodal pretrain are MIX-HIC-style (50, 50) at 5 kb —
not HiCFoundation 240-bin TSS-row embeddings.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from extraction.config import hic_paths, mixhic_paths, work_dir
from ge_gates.data.overlays import load_fold_feature_map

RESOLUTION_BP = 5000
WIDTH_BINS = 25  # → Hi-C matrix (50, 50); epi arm ±250 kb
MAP_SHAPE = (50, 50)
EPI_SHAPE = (5000, 2)
CHANNEL_ORDER = ("ATAC", "DNase")
MIN_HIC_NONZERO_FRAC = 0.05


def e0_cache_root() -> Path:
    return Path(mixhic_paths()["e0_cache"])


def sparse_hic_root() -> Path:
    """Optional KR CSR cache root (preferred when available)."""
    cfg = mixhic_paths()
    explicit = cfg.get("sparse_hic_root")
    if explicit:
        return Path(explicit)
    return work_dir() / "mixhic" / "sparse_hic"


def hic_file_map() -> dict[str, Path]:
    """Biosample → .hic path from paths.yaml (hicfoundation.hic_files)."""
    files = hic_paths().get("hic_files") or {}
    out: dict[str, Path] = {}
    for k, v in files.items():
        if v is None:
            continue
        p = Path(v) if not isinstance(v, Path) else v
        out[str(k)] = p
    return out


def cell_species_map() -> dict[str, str]:
    """Biosample → species from mixhic.tracks in paths.yaml."""
    tracks = mixhic_paths().get("tracks") or {}
    out: dict[str, str] = {}
    for cell, spec in tracks.items():
        if isinstance(spec, dict) and spec.get("species"):
            out[str(cell)] = str(spec["species"])
    # Fallbacks for the protocol panel if tracks omit species
    defaults = {
        "GM12878": "human",
        "K562": "human",
        "IMR90": "human",
        "ES_E14": "mouse",
        "CH12LX": "mouse",
    }
    for k, v in defaults.items():
        out.setdefault(k, v)
    return out


def chrom_splits() -> dict[str, dict[str, list[str]]]:
    fmap = load_fold_feature_map()
    return dict(fmap.get("splits") or {})


def chrom_split_label(species: str, chrom: str) -> str:
    splits = chrom_splits().get(species) or {}
    c = str(chrom)
    for role in ("train", "validation", "development", "final"):
        if c in set(splits.get(role) or []):
            if role == "validation":
                return "val"
            if role == "development":
                return "dev"
            return role
    return "other"


def shards_root() -> Path:
    return work_dir() / "mixhic" / "es_shards"


def es_checkpoint_root() -> Path:
    return Path(mixhic_paths()["es_checkpoints"])


def pretrain_config_table() -> dict[str, dict[str, Any]]:
    """Leakage-aware E-S pretrain recipes (same fold→encoder map as overlays)."""
    return {
        "human_all3_trainChrom": {
            "species": "human",
            "cells": ["GM12878", "K562", "IMR90"],
            "eligible_chrom_splits": ["train"],
            "val_chrom_splits": ["val"],
            "serves_folds": ["E01_human_chrom/all", "E07_cross_species/human_to_mouse"],
            "notes": "Pooled human; train chroms; chr4 multimodal val. Sole E07 encoder.",
        },
        "human_lobo_excl_GM12878": {
            "species": "human",
            "cells": ["K562", "IMR90"],
            "eligible_chrom_splits": ["train"],
            "val_chrom_splits": ["val"],
            "serves_folds": ["E03_human_lobo/holdout_GM12878"],
            "notes": "Strict LOBO: exclude held-out cell from E pretrain.",
        },
        "human_lobo_excl_K562": {
            "species": "human",
            "cells": ["GM12878", "IMR90"],
            "eligible_chrom_splits": ["train"],
            "val_chrom_splits": ["val"],
            "serves_folds": ["E03_human_lobo/holdout_K562"],
            "notes": "Strict LOBO.",
        },
        "human_lobo_excl_IMR90": {
            "species": "human",
            "cells": ["GM12878", "K562"],
            "eligible_chrom_splits": ["train"],
            "val_chrom_splits": ["val"],
            "serves_folds": ["E03_human_lobo/holdout_IMR90"],
            "notes": "Strict LOBO.",
        },
        "mouse_both_trainChrom": {
            "species": "mouse",
            "cells": ["ES_E14", "CH12LX"],
            "eligible_chrom_splits": ["train"],
            "val_chrom_splits": ["val"],
            "serves_folds": ["E04_mouse_chrom/all", "E08_cross_species_reverse/mouse_to_human"],
            "notes": "Pooled mouse; sole E08 encoder. Prefer KR CSR Hi-C patches.",
            "prefer_kr_csr": True,
        },
        "mouse_xbio_excl_CH12LX": {
            "species": "mouse",
            "cells": ["ES_E14"],
            "eligible_chrom_splits": ["train"],
            "val_chrom_splits": ["val"],
            "serves_folds": ["E06_mouse_xbio/ES_E14_to_CH12LX"],
            "notes": "Strict xbio. Prefer KR CSR.",
            "prefer_kr_csr": True,
        },
        "mouse_xbio_excl_ES_E14": {
            "species": "mouse",
            "cells": ["CH12LX"],
            "eligible_chrom_splits": ["train"],
            "val_chrom_splits": ["val"],
            "serves_folds": ["E06_mouse_xbio/CH12LX_to_ES_E14"],
            "notes": "Strict xbio. Prefer KR CSR.",
            "prefer_kr_csr": True,
        },
    }


def fold_encoder_map() -> dict[str, str]:
    out: dict[str, str] = {}
    for cid, cfg in pretrain_config_table().items():
        for fold_key in cfg["serves_folds"]:
            out[fold_key] = cid
    return out
