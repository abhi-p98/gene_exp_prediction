#!/usr/bin/env python3
"""Fit fold-safe AccessAdapter models (one per fold in fold_feature_map)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from extraction.bootstrap import ensure_sys_path
from extraction.chrombert.access_pipeline import prepare_access_inputs, train_and_eval_access_adapter
from extraction.config import access_paths
from ge_gates.data.overlays import access_checkpoint_paths, load_fold_feature_map

ensure_sys_path()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--experiment", default=None)
    ap.add_argument("--fold", default=None)
    ap.add_argument("--all-folds", action="store_true")
    ap.add_argument("--device", default="")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional cap on optimizer steps per epoch (integration smoke; default: full epoch)",
    )
    args = ap.parse_args(argv)

    fmap = load_fold_feature_map()
    folds = fmap["folds"]
    if args.all_folds:
        selected = folds
    else:
        if not args.experiment or not args.fold:
            raise SystemExit("Pass --all-folds or both --experiment and --fold")
        selected = [f for f in folds if f["experiment"] == args.experiment and f["fold"] == args.fold]
        if not selected:
            raise SystemExit(f"Unknown fold {args.experiment}/{args.fold}")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    bw_root = Path(access_paths()["bw_features"])
    val_chroms_map = fmap["access_val_chroms"]
    summary = {}

    for fspec in selected:
        exp, fold = fspec["experiment"], fspec["fold"]
        aid = fspec["access_model_id"]
        species = fspec["source_species"]
        bw_path = bw_root / f"{species}_bw_features.npz"
        if not bw_path.is_file():
            raise FileNotFoundError(f"Missing BW features {bw_path}; run extract_bw_features first")

        print(f"=== Fitting AccessAdapter {aid} for {exp}/{fold} ({species}) ===", flush=True)
        prep = prepare_access_inputs(
            species=species,
            fit_biosamples=list(fspec["fit_biosamples"]),
            val_chroms=list(val_chroms_map[species]),
            bw_path=bw_path,
            ortholog_block_target=fspec.get("ortholog_block_target"),
        )
        out_dir = access_checkpoint_paths(aid)["dir"]
        res = train_and_eval_access_adapter(
            prep,
            out_dir=out_dir,
            epochs=args.epochs,
            geom_weight=0.25,
            seed=42,
            device=device,
            max_steps=args.max_steps,
        )
        # persist blocked count for encode manifests
        (out_dir / "fit_meta.json").write_text(
            json.dumps(
                {
                    "access_model_id": aid,
                    "experiment": exp,
                    "fold": fold,
                    "species": species,
                    "n_blocked_uids": prep["n_blocked_uids"],
                    "best_epoch": res["best_epoch"],
                    "best_val_score": res["best_val_score"],
                    "gate_tanh": res["gate_tanh"],
                },
                indent=2,
            )
            + "\n"
        )
        summary[f"{exp}/{fold}"] = {
            "access_model_id": aid,
            "ckpt": str(res["ckpt_path"]),
            "best_val_score": res["best_val_score"],
        }
        print(json.dumps(summary[f"{exp}/{fold}"], indent=2), flush=True)

    print(json.dumps({"status": "ok", "folds": summary}, indent=2))


if __name__ == "__main__":
    main()
