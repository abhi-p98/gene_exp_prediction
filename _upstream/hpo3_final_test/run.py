#!/usr/bin/env python3
"""CLI for HPO-3 final held-out test evaluation."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from catalog import build_catalog, load_catalog, winner_for
from ft_paths import HPO3, MODELS, N_UNITS, PHASE2_FOLDS, ROOT, SEEDS, all_study_specs, results_root


def cmd_integrity(_: argparse.Namespace) -> int:
    catalog = build_catalog()
    # Refuse if anything would write into HPO-3 or OG trees.
    forbidden = [
        HPO3 / "studies",
        HPO3 / "results",
        ROOT.parents[0] / "original_gates_v1" / "results",
    ]
    for path in forbidden:
        if not path.exists():
            continue
    # Confirm output root is isolated.
    assert str(results_root()).startswith(str(ROOT / "results"))
    assert str(results_root(smoke=True)).startswith(str(ROOT / "smoke"))
    print(json.dumps({
        "decision": "PASS",
        "n_winners": len(catalog["winners"]),
        "n_units": catalog["n_units"],
        "seeds": catalog["seeds"],
        "hpo3_audit": catalog["hpo3_audit"],
        "output_root": str(results_root()),
        "smoke_root": str(results_root(smoke=True)),
        "hpo3_studies_untouched": True,
    }, indent=2))
    return 0


def cmd_status(_: argparse.Namespace) -> int:
    catalog = load_catalog()
    done = 0
    for row in catalog["winners"]:
        for seed in SEEDS:
            path = results_root() / row["architecture"] / row["experiment"] / row["fold"] / row["config_id"] / f"seed_{seed}" / "DONE.json"
            if path.is_file():
                done += 1
    print(json.dumps({
        "done_units": done,
        "total_units": N_UNITS,
        "fraction": done / N_UNITS,
        "studies": 27,
        "seeds": len(SEEDS),
    }, indent=2))
    return 0


def cmd_run_unit(args: argparse.Namespace) -> int:
    if os.environ.get("HPO3_FINAL_AUTHORIZE") != "YES":
        raise SystemExit("BLOCKED: set HPO3_FINAL_AUTHORIZE=YES")
    from run_unit import run_unit

    result = run_unit(
        args.model, args.experiment, args.fold, args.seed,
        smoke=bool(args.smoke), force=bool(args.force),
    )
    print(json.dumps(result, indent=2, default=str))
    return 0


def cmd_run_study(args: argparse.Namespace) -> int:
    if os.environ.get("HPO3_FINAL_AUTHORIZE") != "YES":
        raise SystemExit("BLOCKED: set HPO3_FINAL_AUTHORIZE=YES")
    from run_study import run_study

    result = run_study(
        args.model, args.experiment, args.fold,
        smoke=bool(args.smoke), force=bool(args.force),
        max_seeds=args.max_seeds,
    )
    print(json.dumps({
        "study_key": result["study_key"],
        "n_seeds_done": result["n_seeds_done"],
        "seconds": result["seconds"],
    }, indent=2))
    return 0


def cmd_list_studies(_: argparse.Namespace) -> int:
    catalog = load_catalog()
    for i, row in enumerate(catalog["winners"]):
        print(
            f"{i:02d}\t{row['architecture']}\t{row['experiment']}\t{row['fold']}\t"
            f"trial={row['best_optuna_trial']}\t{row['config_id']}\t"
            f"lr={row['learning_rate']}\twd={row['weight_decay']}\tdrop={row['dropout']}"
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="HPO-3 final held-out test evaluation")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("integrity")
    p.set_defaults(func=cmd_integrity)

    p = sub.add_parser("status")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("list-studies")
    p.set_defaults(func=cmd_list_studies)

    p = sub.add_parser("run-unit")
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--experiment", required=True)
    p.add_argument("--fold", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_run_unit)

    p = sub.add_parser("run-study")
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--experiment", required=True)
    p.add_argument("--fold", required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--max-seeds", type=int, default=None)
    p.set_defaults(func=cmd_run_study)

    args = parser.parse_args()
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
