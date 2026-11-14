#!/usr/bin/env python3
"""Rebuild human/mouse feature-store arrays from configured raw sources."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--species", choices=["human", "mouse", "both"], default="both")
    p.add_argument("--force", action="store_true")
    p.add_argument("--paths", default=None)
    p.add_argument("--feature-store", default=None)
    args = p.parse_args()

    import os

    if args.paths:
        os.environ["GE_GATES_PATHS"] = args.paths
    if args.feature_store:
        os.environ["GE_GATES_FEATURE_STORE"] = args.feature_store

    from ge_gates.data.store import build_human, build_mouse
    from ge_gates.paths import get_paths

    get_paths(reload=True)
    out = {}
    if args.species in ("human", "both"):
        out["human"] = build_human(force=args.force)
    if args.species in ("mouse", "both"):
        out["mouse"] = build_mouse(force=args.force)
    print(json.dumps({k: {"n_rows": v.get("n_rows"), "arrays": list(v.get("arrays", {}))} for k, v in out.items()}, indent=2))


if __name__ == "__main__":
    main()
