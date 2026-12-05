#!/usr/bin/env python3
"""End-to-end workflow: raw assays → features/overlays → optional gate training.

Does **not** require lab-released E-S or AccessAdapter checkpoints. Those are
trained from your data during ``es_pretrain`` and ``access`` stages.

Public foundation assets still required (ChromBERT, HiCFoundation, MIX-HIC package
code for the pretrain map branch). Official MIX-HIC NeurIPS weights are **not**
used for E-S (incompatible); E-S is trained from random init.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

GATE_MODELS = ("GES_SCALAR_C_E", "SG_HE_C", "SG_CE_H")


def _resolve_models(spec: str) -> list[str]:
    raw = (spec or "").strip()
    if not raw or raw.lower() == "all":
        return list(GATE_MODELS)
    models = [m.strip() for m in raw.split(",") if m.strip()]
    bad = [m for m in models if m not in GATE_MODELS]
    if bad:
        raise SystemExit(f"unknown --model {bad}; choose from {GATE_MODELS} or 'all'")
    return models


def main() -> None:
    from extraction import STAGES

    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Default stage order:\n  "
            + " → ".join(STAGES)
            + "\n\nExamples:\n"
            "  python scripts/run_pipeline.py --extract-only\n"
            "  python scripts/run_pipeline.py --train-gates --model all "
            "--experiment E01_human_chrom --fold all --seed 42\n"
            "  python scripts/run_pipeline.py --gates-only --train-gates --model GES_SCALAR_C_E "
            "--experiment E01_human_chrom --fold all --seed 42\n"
            "  python scripts/run_pipeline.py --es-pretrain-smoke   # wiring only\n"
        ),
    )
    p.add_argument("--paths", default=None, help="paths YAML (or GE_GATES_PATHS)")
    p.add_argument(
        "--extract-only",
        action="store_true",
        help="Run extraction stages only (no gate training)",
    )
    p.add_argument(
        "--gates-only",
        action="store_true",
        help="Skip extraction; train gates only (requires --train-gates)",
    )
    p.add_argument("--from-stage", default=None, help=f"Start at stage (one of {', '.join(STAGES)})")
    p.add_argument("--until-stage", default=None, help="Stop after stage (inclusive)")
    p.add_argument("--es-pretrain-smoke", action="store_true", help="Short E-S smoke instead of full pretrain")
    p.add_argument("--train-gates", action="store_true", help="After extraction (unless --gates-only), train gate unit(s)")
    p.add_argument(
        "--model",
        default="GES_SCALAR_C_E",
        help="Gate id, comma-separated list, or 'all' for all three architectures",
    )
    p.add_argument("--experiment", default="E01_human_chrom")
    p.add_argument("--fold", default="all")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="")
    p.add_argument("stage_args", nargs=argparse.REMAINDER, help="extra args after --")
    args = p.parse_args()

    if args.extract_only and args.train_gates:
        raise SystemExit("choose either --extract-only or --train-gates (not both)")
    if args.gates_only and not args.train_gates:
        raise SystemExit("--gates-only requires --train-gates")
    if args.gates_only and (args.from_stage or args.until_stage or args.es_pretrain_smoke):
        raise SystemExit("--gates-only cannot be combined with extraction stage flags")

    if args.paths:
        os.environ["GE_GATES_PATHS"] = args.paths

    from ge_gates.paths import get_paths
    from extraction.stages import run_stage

    get_paths(reload=True)
    extra = list(args.stage_args)
    if extra and extra[0] == "--":
        extra = extra[1:]

    results: dict = {}

    if not args.gates_only:
        stages = list(STAGES)
        if args.from_stage:
            if args.from_stage not in stages:
                raise SystemExit(f"--from-stage must be one of {stages}")
            stages = stages[stages.index(args.from_stage) :]
        if args.until_stage:
            if args.until_stage not in stages:
                raise SystemExit(f"--until-stage must be in remaining stages {stages}")
            stages = stages[: stages.index(args.until_stage) + 1]

        for name in stages:
            print(f"\n======== STAGE {name} ========", flush=True)
            stage_extra = list(extra)
            if name == "es_pretrain" and args.es_pretrain_smoke:
                stage_extra = ["--all", "--smoke"]
                if args.device:
                    stage_extra += ["--device", args.device]
                if "--allow-cpu" not in stage_extra:
                    stage_extra.append("--allow-cpu")
            elif name == "es_pretrain" and not stage_extra:
                stage_extra = ["--all"]
                if args.device:
                    stage_extra += ["--device", args.device]
            results[name] = run_stage(name, stage_extra if stage_extra else None)

    if args.train_gates:
        from ge_gates.train_unit import run_unit

        models = _resolve_models(args.model)
        for model_name in models:
            print(f"\n======== GATE TRAIN {model_name} ========", flush=True)
            gate = run_unit(
                model_name,
                args.experiment,
                args.fold,
                args.seed,
                device=args.device or None,
                require_cuda=not (args.device == "cpu"),
            )
            results[f"gate_train:{model_name}"] = gate

    out = {"stages": list(results.keys()), "ok": True}
    if args.train_gates:
        out["gate_models"] = _resolve_models(args.model)
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
