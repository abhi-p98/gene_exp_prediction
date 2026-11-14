"""Verify and lock the 27 HPO-3 winning configurations for final-test."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from ft_paths import (
    ARCH_NAME,
    HPO3,
    MODELS,
    PHASE2_FOLDS,
    PRIMARY_SCOPE,
    ROOT,
    SEEDS,
    all_study_specs,
    dump_json,
    study_key,
)

# Temporary imports from HPO-3; keep this extension first on sys.path afterward.
sys.path.insert(0, str(HPO3 / "reports"))
sys.path.insert(0, str(HPO3))
from build_hpo3_results import audit_and_collect  # noqa: E402
from train_unit import _config_id  # noqa: E402
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))


def _winner_rows() -> tuple[list[dict], dict]:
    trials, winners, audit = audit_and_collect()
    if audit["decision"] != "PASS":
        raise RuntimeError(f"HPO-3 audit failed: {audit}")
    if len(trials) != 2700 or len(winners) != 27:
        raise RuntimeError(f"unexpected HPO-3 counts trials={len(trials)} winners={len(winners)}")

    by_study: dict[tuple[str, str, str], list[dict]] = {}
    for trial in trials:
        by_study.setdefault((trial["architecture"], trial["experiment"], trial["fold"]), []).append(trial)

    rows = []
    for model, experiment, fold, source in all_study_specs():
        study = by_study[(model, experiment, fold)]
        if len(study) != 100:
            raise RuntimeError(f"{model} {experiment}/{fold} has {len(study)} trials")
        winner = next(
            w for w in winners
            if w["architecture"] == model and w["experiment"] == experiment and w["fold"] == fold
        )
        best = min(study, key=lambda r: (r["objective_mse_mean"], r["trial_number"]))
        if best["trial_number"] != winner["trial_number"]:
            raise RuntimeError(f"winner is not min-MSE for {model} {experiment}/{fold}")
        if set(winner["seed_mses"]) != {42, 17, 23, 31, 47} or len(winner["seed_mses"]) != 5:
            raise RuntimeError(f"HPO seed set mismatch for {model} {experiment}/{fold}")
        trial_path = HPO3 / "studies" / winner["study_key"] / f"trial_{winner['trial_number']:04d}.json"
        saved = json.loads(trial_path.read_text())["hyperparameters"]
        hp = {
            "lr": float(saved["lr"]),
            "weight_decay": float(saved["weight_decay"]),
            "dropout": float(saved["dropout"]),
        }
        if abs(hp["lr"] - float(winner["learning_rate"])) > 0:
            raise RuntimeError(f"LR mismatch {model} {experiment}/{fold}")
        if abs(hp["weight_decay"] - float(winner["weight_decay"])) > 0:
            raise RuntimeError(f"WD mismatch {model} {experiment}/{fold}")
        if abs(hp["dropout"] - float(winner["dropout"])) > 0:
            raise RuntimeError(f"dropout mismatch {model} {experiment}/{fold}")
        config_id = _config_id(hp)
        if winner.get("config_id") and winner["config_id"] != config_id:
            # Prefer the recomputed id from the exact saved floats; record both.
            pass
        rows.append({
            "architecture": model,
            "architecture_name": ARCH_NAME[model],
            "experiment": experiment,
            "fold": fold,
            "source_species_train": source,
            "study_key": study_key(model, experiment, fold),
            "best_optuna_trial": int(winner["trial_number"]),
            "config_id": config_id,
            "hpo_config_id": winner.get("config_id"),
            "learning_rate": hp["lr"],
            "weight_decay": hp["weight_decay"],
            "dropout": hp["dropout"],
            "hpo_validation_mse_mean": float(winner["objective_mse_mean"]),
            "hpo_validation_mse_sd": float(winner["objective_mse_sd"]),
            "primary_final_scope": PRIMARY_SCOPE[(experiment, fold)],
            "final_test_seeds": list(SEEDS),
            "n_final_seeds": len(SEEDS),
            "selection_rule": "lowest five-seed mean chr4 validation MSE among 100 Optuna trials",
        })
    if len(rows) != 27:
        raise RuntimeError(f"expected 27 catalog rows, got {len(rows)}")
    keys = {(r["architecture"], r["experiment"], r["fold"]) for r in rows}
    if len(keys) != 27:
        raise RuntimeError("duplicate architecture × experiment × fold in catalog")
    return rows, audit


def build_catalog() -> dict:
    rows, audit = _winner_rows()
    from fe.config import experiment_cfg

    protocols = {}
    for experiment, fold, _source in PHASE2_FOLDS:
        exp = experiment_cfg(experiment)
        fold_spec = next(f for f in exp["folds"] if f["id"] == fold)
        protocols[f"{experiment}/{fold}"] = {
            "species_train": exp["species_train"],
            "species_eval": exp["species_eval"],
            "train_biosamples": fold_spec["train_biosamples"],
            "eval_biosamples": fold_spec["eval_biosamples"],
            "heldout_biosamples": fold_spec.get("heldout_biosamples") or [],
            "validation_chromosomes": exp["splits"]["validation_chromosomes"],
            "development_chromosomes": exp["splits"]["eval"]["development"],
            "final_chromosomes": exp["splits"]["eval"]["final"],
            "primary_final_scope": PRIMARY_SCOPE[(experiment, fold)],
            "cross_species": bool(exp.get("cross_species")),
            "final_evaluation_authorized": bool(exp.get("final_evaluation_authorized")),
        }
        if protocols[f"{experiment}/{fold}"]["validation_chromosomes"] != ["chr4"]:
            raise RuntimeError(f"{experiment}/{fold} validation is not chr4-only")
        if not protocols[f"{experiment}/{fold}"]["final_evaluation_authorized"]:
            raise RuntimeError(f"{experiment}/{fold} does not authorize final evaluation")

    catalog = {
        "extension": "hpo3_final_test",
        "n_studies": 27,
        "n_seeds": len(SEEDS),
        "n_units": 27 * len(SEEDS),
        "seeds": list(SEEDS),
        "models": list(MODELS),
        "hpo3_audit": {
            "decision": audit["decision"],
            "n_trials": audit["n_trials"],
            "max_abs_recomputed_vs_optuna": audit["max_abs_recomputed_vs_optuna"],
            "max_abs_recomputed_vs_trial_json": audit["max_abs_recomputed_vs_trial_json"],
        },
        "integrity": {
            "hpo3_studies_read_only": True,
            "hpo3_results_read_only": True,
            "original_gates_results_untouched": True,
            "no_additional_hyperparameter_tuning": True,
            "checkpoint_selection": "source-training-panel chr4 validation MSE",
            "reported_metrics": "held-out final-test chromosomes after 20-seed retrain",
        },
        "protocols": protocols,
        "winners": rows,
    }
    out = ROOT / "catalog" / "WINNERS_27.json"
    dump_json(out, catalog)
    # Flat TSV for inspection.
    import csv
    tsv = ROOT / "catalog" / "WINNERS_27.tsv"
    fields = [
        "architecture", "architecture_name", "experiment", "fold", "best_optuna_trial",
        "config_id", "learning_rate", "weight_decay", "dropout",
        "hpo_validation_mse_mean", "primary_final_scope",
    ]
    with tsv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return catalog


def load_catalog() -> dict:
    path = ROOT / "catalog" / "WINNERS_27.json"
    if not path.is_file():
        return build_catalog()
    return json.loads(path.read_text())


def winner_for(model: str, experiment: str, fold: str) -> dict:
    catalog = load_catalog()
    for row in catalog["winners"]:
        if row["architecture"] == model and row["experiment"] == experiment and row["fold"] == fold:
            return row
    raise KeyError(f"no winner for {model} {experiment}/{fold}")


if __name__ == "__main__":
    catalog = build_catalog()
    print(json.dumps({
        "n_winners": len(catalog["winners"]),
        "n_units": catalog["n_units"],
        "audit": catalog["hpo3_audit"]["decision"],
        "path": str(ROOT / "catalog" / "WINNERS_27.json"),
    }, indent=2))
