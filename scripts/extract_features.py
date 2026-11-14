#!/usr/bin/env python3
"""Run feature-extraction stages: raw/foundation inputs → feature store."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    from extraction import STAGES

    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Stages: " + ", ".join(STAGES),
    )
    p.add_argument(
        "--stage",
        default="assemble",
        help="one of: all, " + ", ".join(STAGES) + " (default: assemble)",
    )
    p.add_argument("--paths", default=None, help="paths YAML (or GE_GATES_PATHS)")
    p.add_argument("--feature-store", default=None)
    p.add_argument("--list-stages", action="store_true")
    p.add_argument("stage_args", nargs=argparse.REMAINDER, help="extra args forwarded to stage scripts")
    args = p.parse_args()

    if args.paths:
        os.environ["GE_GATES_PATHS"] = args.paths
    if args.feature_store:
        os.environ["GE_GATES_FEATURE_STORE"] = args.feature_store

    if args.list_stages:
        print("\n".join(STAGES))
        return

    from ge_gates.paths import get_paths
    from extraction.stages import run_all, run_stage

    get_paths(reload=True)
    extra = list(args.stage_args)
    if extra and extra[0] == "--":
        extra = extra[1:]

    if args.stage == "all":
        result = run_all(extra)
    else:
        result = run_stage(args.stage, extra)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
