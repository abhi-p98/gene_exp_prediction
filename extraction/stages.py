"""Stage runners for the extraction pipeline."""

from __future__ import annotations

import importlib.util
import json
import runpy
import sys
from pathlib import Path
from typing import Any, Callable

from extraction import STAGES
from extraction.bootstrap import ensure_sys_path
from extraction.config import EXTRACTION_ROOT


def _run_script(path: Path, argv: list[str] | None = None) -> dict[str, Any]:
    """Execute a vendored script's main as a subprocess-like in-process run."""
    ensure_sys_path()
    # Ensure sibling imports (phase2_paths, paths, common) resolve.
    parent = str(path.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    old_argv = sys.argv
    try:
        sys.argv = [str(path)] + (argv or [])
        runpy.run_path(str(path), run_name="__main__")
    finally:
        sys.argv = old_argv
    return {"script": str(path), "status": "ok"}


def stage_labels(argv: list[str] | None = None) -> dict[str, Any]:
    """RNA → E1 targets."""
    return _run_script(EXTRACTION_ROOT / "mixhic" / "build_e1_targets.py", argv)


def stage_epigenome(argv: list[str] | None = None) -> dict[str, Any]:
    """ATAC/DNase bigWigs → MIX epi inputs (E0)."""
    return _run_script(EXTRACTION_ROOT / "mixhic" / "preprocessing" / "run_e0_build.py", argv)


def stage_es_pretrain(argv: list[str] | None = None) -> dict[str, Any]:
    """Fold-safe multimodal E-S pretrain → ``es_checkpoints/{encoder_id}/best.pt``.

    Trains from random init (official MIX-HIC NeurIPS weights are not used).
    Requires E0 cache + Hi-C paths in ``paths.yaml``.
    """
    a = argv if argv else ["--all"]
    return _run_script(EXTRACTION_ROOT / "mixhic" / "pretrain" / "train_all_encoders.py", a)


def stage_mixhic(argv: list[str] | None = None) -> dict[str, Any]:
    """Extract es_E overlays from trained E-S encoders (batch_first ESEncoder)."""
    a = argv if argv else ["--all-encoders", "--species", "both"]
    return _run_script(EXTRACTION_ROOT / "mixhic" / "extract_es_embeddings.py", a)


def stage_chrombert(argv: list[str] | None = None) -> dict[str, Any]:
    """ChromBERT cohort + base region embeddings (AccessAdapter is the ``access`` stage)."""
    a = _run_script(EXTRACTION_ROOT / "chrombert" / "build_e3a_cb_common.py", argv)
    b = _run_script(EXTRACTION_ROOT / "chrombert" / "extract_chrombert_caches.py", argv)
    return {"cohort": a, "base_embeddings": b}


def stage_access(argv: list[str] | None = None) -> dict[str, Any]:
    """Multi-scale BW features → fit AccessAdapters → encode access_C overlays.

    Requires an assembled feature_store (meta + base C) and ATAC/DNase tracks in paths.yaml.
    """
    out: dict[str, Any] = {}
    out["bw_features"] = _run_script(
        EXTRACTION_ROOT / "chrombert" / "extract_bw_features.py",
        argv if argv else ["--species", "both"],
    )
    out["fit_access"] = _run_script(
        EXTRACTION_ROOT / "chrombert" / "fit_access_models.py",
        ["--all-folds"] if not argv else argv,
    )
    out["encode_access_C"] = _run_script(
        EXTRACTION_ROOT / "chrombert" / "encode_access_C.py",
        ["--all-folds"] if not argv else argv,
    )
    return out


def stage_hicfoundation(argv: list[str] | None = None) -> dict[str, Any]:
    """Hi-C → HiCFoundation tokens + TSS-row package (H)."""
    a = _run_script(EXTRACTION_ROOT / "hicfoundation" / "run_e4a_hicfoundation_embeddings.py", argv)
    b = _run_script(
        EXTRACTION_ROOT / "hicfoundation" / "phase1_tss_row" / "extract_and_sanity.py", argv
    )
    return {"e4a": a, "tss_row": b}


def stage_mouse(argv: list[str] | None = None) -> dict[str, Any]:
    """Mouse ChromBERT/HiCF + cohort lock + orthologs."""
    steps = [
        EXTRACTION_ROOT / "mouse" / "download_chrombert_mm10.py",
        EXTRACTION_ROOT / "mouse" / "chrombert_mouse_extract.py",
        EXTRACTION_ROOT / "mouse" / "hicf_mouse.py",
        EXTRACTION_ROOT / "mouse" / "lock_mouse_cohort.py",
        EXTRACTION_ROOT / "mouse" / "build_orthologs.py",
    ]
    out = {}
    for path in steps:
        out[path.stem] = _run_script(path, argv)
    return out


def stage_assemble(argv: list[str] | None = None) -> dict[str, Any]:
    from extraction.assemble.run import run

    species = "both"
    force = False
    if argv:
        if "--species" in argv:
            species = argv[argv.index("--species") + 1]
        force = "--force" in argv
    return run(species=species, force=force)


RUNNERS: dict[str, Callable[[list[str] | None], dict[str, Any]]] = {
    "labels": stage_labels,
    "epigenome": stage_epigenome,
    "chrombert": stage_chrombert,
    "hicfoundation": stage_hicfoundation,
    "mouse": stage_mouse,
    "assemble": stage_assemble,
    "es_pretrain": stage_es_pretrain,
    "mixhic": stage_mixhic,
    "access": stage_access,
}


def run_stage(name: str, argv: list[str] | None = None) -> dict[str, Any]:
    if name not in RUNNERS:
        raise KeyError(f"unknown stage {name}; choose from {list(STAGES)}")
    return RUNNERS[name](argv)


def run_all(argv: list[str] | None = None) -> dict[str, Any]:
    results = {}
    for name in STAGES:
        results[name] = run_stage(name, argv)
    return results
