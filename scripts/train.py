#!/usr/bin/env python3
"""Train one (architecture, experiment, fold, seed) unit with locked hyperparameters."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, choices=["GES_SCALAR_C_E", "SG_HE_C", "SG_CE_H"])
    p.add_argument("--experiment", required=True)
    p.add_argument("--fold", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device", default=None, help="cuda|cpu (default: cuda if available)")
    p.add_argument("--force", action="store_true")
    p.add_argument("--allow-cpu", action="store_true", help="Do not require CUDA")
    p.add_argument("--paths", default=None, help="Override paths YAML (or set GE_GATES_PATHS)")
    p.add_argument("--feature-store", default=None, help="Override feature store root")
    p.add_argument("--output-dir", default=None, help="Override output directory")
    p.add_argument(
        "--hp-from",
        default=None,
        help="For new experiments: borrow locked HPs from experiment/fold "
        "(e.g. E01_human_chrom/all). Default fallback is E01_human_chrom/all.",
    )
    p.add_argument("--lr", type=float, default=None, help="Override learning rate (use with --weight-decay and --dropout)")
    p.add_argument("--weight-decay", type=float, default=None, help="Override weight decay")
    p.add_argument("--dropout", type=float, default=None, help="Override dropout")
    args = p.parse_args()

    import os

    if args.paths:
        os.environ["GE_GATES_PATHS"] = args.paths
    if args.feature_store:
        os.environ["GE_GATES_FEATURE_STORE"] = args.feature_store
    if args.output_dir:
        os.environ["GE_GATES_OUTPUT_DIR"] = args.output_dir

    from ge_gates.paths import get_paths
    from ge_gates.train_unit import run_unit

    get_paths(reload=True)
    result = run_unit(
        args.model,
        args.experiment,
        args.fold,
        args.seed,
        device=args.device,
        force=args.force,
        require_cuda=not args.allow_cpu and args.device != "cpu",
        hp_from=args.hp_from,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
