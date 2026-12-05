#!/usr/bin/env python3
"""Encode fold-scoped access_C overlays with frozen AccessAdapter checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from extraction.bootstrap import ensure_sys_path
from extraction.chrombert.access_pipeline import encode_access_C, write_access_C_overlay
from extraction.config import access_paths
from ge_gates.data.overlays import access_checkpoint_paths, load_fold_feature_map

ensure_sys_path()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--experiment", default=None)
    ap.add_argument("--fold", default=None)
    ap.add_argument("--all-folds", action="store_true")
    ap.add_argument("--device", default="")
    ap.add_argument("--batch-size", type=int, default=2048)
    args = ap.parse_args(argv)

    folds = load_fold_feature_map()["folds"]
    if args.all_folds:
        selected = folds
    else:
        if not args.experiment or not args.fold:
            raise SystemExit("Pass --all-folds or both --experiment and --fold")
        selected = [f for f in folds if f["experiment"] == args.experiment and f["fold"] == args.fold]
        if not selected:
            raise SystemExit(f"Unknown fold {args.experiment}/{args.fold}")

    bw_root = Path(access_paths()["bw_features"])
    out = {}
    for fspec in selected:
        exp, fold = fspec["experiment"], fspec["fold"]
        aid = fspec["access_model_id"]
        species = fspec["source_species"]
        bw_path = bw_root / f"{species}_bw_features.npz"
        C = encode_access_C(
            access_model_id=aid,
            species=species,
            bw_path=bw_path,
            batch_size=args.batch_size,
            device=args.device or None,
        )
        fit_meta_path = access_checkpoint_paths(aid)["dir"] / "fit_meta.json"
        n_blocked = 0
        if fit_meta_path.is_file():
            n_blocked = int(json.loads(fit_meta_path.read_text()).get("n_blocked_uids", 0))
        d = write_access_C_overlay(
            exp,
            fold,
            C=C,
            access_model_id=aid,
            species=species,
            n_blocked_uids=n_blocked,
        )
        out[f"{exp}/{fold}"] = {"dir": str(d), "shape": list(C.shape), "access_model_id": aid}
        print(json.dumps(out[f"{exp}/{fold}"], indent=2), flush=True)
    print(json.dumps({"status": "ok", "folds": out}, indent=2))


if __name__ == "__main__":
    main()
