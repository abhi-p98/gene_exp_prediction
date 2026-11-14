"""Sys.path + REPO root helpers for vendored extraction scripts."""

from __future__ import annotations

import sys
from pathlib import Path

from ge_gates.paths import PROJECT_ROOT
from extraction.config import EXTRACTION_ROOT, foundation_tools_root, work_dir


def ensure_sys_path() -> None:
    """Make lib/ge_hic_pred and foundation tool packages importable."""
    lib = EXTRACTION_ROOT / "lib"
    for p in (str(PROJECT_ROOT), str(lib), str(EXTRACTION_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)
    # ChromBERT / MIX-HIC packages live under foundation_tools
    try:
        ft = foundation_tools_root()
        for sub in ("ChromBERT", "MIX-HIC/loop_detection", "HiCFoundation"):
            sp = ft / sub
            if sp.is_dir() and str(sp) not in sys.path:
                sys.path.insert(0, str(sp))
    except FileNotFoundError:
        pass


def repo_root() -> Path:
    """Compatibility root for scripts that historically used gene_exp as REPO.

    Extraction outputs are written under work_dir(); foundation tools are separate.
    Scripts patched to use extraction.config should prefer that. This returns
    work_dir so relative experiments/... writes stay inside the package workspace.
    """
    return work_dir()
