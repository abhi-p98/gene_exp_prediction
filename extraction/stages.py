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


def stage_mixhic(argv: list[str] | None = None) -> dict[str, Any]:
    """MIX-HIC embeddings (E2) + E3A aligned dataset."""
    a = _run_script(EXTRACTION_ROOT / "mixhic" / "extract_e2_embeddings.py", argv)
    b = _run_script(EXTRACTION_ROOT / "mixhic" / "build_e3a_dataset.py", argv)
    return {"e2": a, "e3a": b}


def stage_chrombert(argv: list[str] | None = None) -> dict[str, Any]:
    """ChromBERT cohort + region embeddings (C)."""
    a = _run_script(EXTRACTION_ROOT / "chrombert" / "build_e3a_cb_common.py", argv)
    b = _run_script(EXTRACTION_ROOT / "chrombert" / "extract_chrombert_caches.py", argv)
    return {"cohort": a, "embeddings": b}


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
    "mixhic": stage_mixhic,
    "chrombert": stage_chrombert,
    "hicfoundation": stage_hicfoundation,
    "mouse": stage_mouse,
    "assemble": stage_assemble,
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
