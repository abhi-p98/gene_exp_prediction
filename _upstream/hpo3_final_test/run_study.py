"""Run all 20 final-test seeds for one architecture × experiment × fold."""

from __future__ import annotations

import json
import os
import time

from catalog import winner_for
from fold_cache import cache_stats, get_fold_arrays
from ft_paths import MODELS, PHASE2_FOLDS, ROOT, SEEDS, dump_json, study_key, unit_dir
from run_unit import done_valid, run_unit


def run_study(model: str, experiment: str, fold: str, *, smoke: bool = False, force: bool = False, max_seeds: int | None = None) -> dict:
    if model not in MODELS:
        raise ValueError(model)
    if (experiment, fold) not in {(e, f) for e, f, _ in PHASE2_FOLDS}:
        raise ValueError(f"unsupported fold {experiment}/{fold}")
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("study runs require SLURM")

    winner = winner_for(model, experiment, fold)
    seeds = list(SEEDS[: max_seeds if max_seeds is not None else len(SEEDS)])
    key = study_key(model, experiment, fold)
    print(
        f"[hpo3_final] study={key} config={winner['config_id']} "
        f"trial={winner['best_optuna_trial']} seeds={len(seeds)} smoke={smoke}",
        flush=True,
    )
    t0 = time.time()
    print("[hpo3_final] fold_cache ENABLED — preloading final=True fold", flush=True)
    fd, arrays = get_fold_arrays(experiment, fold, final=True)
    print(f"[hpo3_final] fold_cache stats={cache_stats()}", flush=True)

    units = []
    for seed in seeds:
        result = run_unit(
            model, experiment, fold, seed,
            smoke=smoke, force=force, fd=fd, arrays=arrays,
        )
        units.append(result)
        print(
            f"[hpo3_final] seed={seed} status={result['status']} "
            f"val_mse={result.get('best_validation_mse')} "
            f"primary={result.get('primary_final_metrics')}",
            flush=True,
        )

    summary = {
        "study_key": key,
        "model": model,
        "experiment": experiment,
        "fold": fold,
        "config_id": winner["config_id"],
        "best_optuna_trial": winner["best_optuna_trial"],
        "hyperparameters": {
            "lr": winner["learning_rate"],
            "weight_decay": winner["weight_decay"],
            "dropout": winner["dropout"],
        },
        "n_seeds_requested": len(seeds),
        "n_seeds_done": sum(
            1 for seed in seeds
            if (unit_dir(model, experiment, fold, seed, winner["config_id"], smoke=smoke) / "DONE.json").is_file()
        ),
        "seconds": time.time() - t0,
        "fold_cache_stats": cache_stats(),
        "units": units,
        "smoke": bool(smoke),
    }
    out = ROOT / ("smoke" if smoke else "results") / model / experiment / fold / winner["config_id"] / "STUDY_SUMMARY.json"
    dump_json(out, summary)
    print(json.dumps({"study_key": key, "n_seeds_done": summary["n_seeds_done"], "seconds": summary["seconds"]}, indent=2), flush=True)
    return summary
