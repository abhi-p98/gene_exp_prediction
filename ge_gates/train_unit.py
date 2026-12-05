"""Train one tuned gate and score held-out final-test chromosomes."""

from __future__ import annotations

import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ge_gates.data.config import Unit, dump_json, sha256_file
from ge_gates.data.folds import build_fold
from ge_gates.data.scaling import scaled_arrays
from ge_gates.eval.unit import build_predictions, unit_metrics
from ge_gates.hyperparams import config_id, resolve_winner
from ge_gates.models.registry import SPECS, make_model, predict
from ge_gates.paths import output_dir
from ge_gates.protocol import MODELS, OUTPUTS, primary_scope_for
from ge_gates.trainer.cfg_patch import BASELINE, inspect_dropout, patched_train_cfg
from ge_gates.trainer.train import train_with_history


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def unit_dir(model: str, experiment: str, fold: str, seed: int, cfg_id: str) -> Path:
    return output_dir() / "runs" / model / experiment / fold / cfg_id / f"seed_{seed}"


def _assert_test_membership(fd, experiment: str, fold: str) -> dict[str, Any]:
    final_rows = fd.eval_rows.get("final")
    _require(final_rows is not None and len(final_rows) > 0, f"missing final rows for {experiment}/{fold}")
    meta = fd.meta.iloc[final_rows]
    chroms = sorted(set(meta.chromosome.astype(str)))
    species = sorted(set(meta.species.astype(str)))
    expected = sorted(str(c) for c in fd.exp["splits"]["eval"]["final"])
    expected_va = sorted(str(c) for c in fd.exp["splits"]["validation_chromosomes"])
    _require(chroms == expected, f"final chromosomes {chroms} != experiment splits.eval.final {expected}")
    _require(species == [fd.exp["species_eval"]], f"final species {species} != {[fd.exp['species_eval']]}")
    va_chroms = sorted(set(fd.meta.iloc[fd.va].chromosome.astype(str)))
    _require(
        va_chroms == expected_va,
        f"validation chromosomes {va_chroms} != experiment splits.validation_chromosomes {expected_va}",
    )
    return {
        "final_chromosomes": chroms,
        "final_species": species,
        "n_final_rows": int(len(final_rows)),
        "n_final_genes": int(meta.gene_id.nunique()),
        "n_train_rows": int(len(fd.tr)),
        "n_validation_rows": int(len(fd.va)),
        "validation_chromosomes": va_chroms,
        "cross_species": bool(fd.cross_species),
        "species_train": fd.exp["species_train"],
        "species_eval": fd.exp["species_eval"],
    }


def _primary_block(metrics: dict, scope: str) -> dict[str, float]:
    final = metrics["splits"]["final"]
    kind, name = scope.split("/", 1)
    block = (final.get(kind) or {}).get(name)
    _require(isinstance(block, dict) and "mse" in block, f"missing primary scope {scope}")
    out = {k: float(v) for k, v in block.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    if "rmse" not in out and "mse" in out:
        out["rmse"] = float(math.sqrt(out["mse"]))
    return out


def run_unit(
    model: str,
    experiment: str,
    fold: str,
    seed: int,
    *,
    device: str | None = None,
    force: bool = False,
    require_cuda: bool = True,
    hp_from: str | None = None,
    lr: float | None = None,
    weight_decay: float | None = None,
    dropout: float | None = None,
) -> dict[str, Any]:
    if model not in MODELS:
        raise ValueError(f"unsupported model {model}; choose from {MODELS}")

    if device is None:
        if require_cuda:
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable (pass --device cpu to override)")
            device_t = torch.device("cuda")
        else:
            device_t = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device_t = torch.device(device)

    winner = resolve_winner(
        model,
        experiment,
        fold,
        hp_from=hp_from,
        lr=lr,
        weight_decay=weight_decay,
        dropout=dropout,
    )
    hp = {
        "lr": float(winner["learning_rate"]),
        "weight_decay": float(winner["weight_decay"]),
        "dropout": float(winner["dropout"]),
    }
    cfg_id = config_id(hp)
    _require(cfg_id == winner["config_id"], f"config_id drift: {cfg_id} vs {winner['config_id']}")

    task = {
        "model": model,
        "experiment": experiment,
        "fold": fold,
        "seed": int(seed),
        "mode": "final",
        "config_id": cfg_id,
        "best_optuna_trial": int(winner["best_optuna_trial"]),
        "learning_rate": hp["lr"],
        "weight_decay": hp["weight_decay"],
        "dropout": hp["dropout"],
        "hp_source": winner.get("hp_source"),
    }
    try:
        from ge_gates.data.overlays import fold_spec as _fold_spec

        _fs = _fold_spec(experiment, fold)
        task["access_model_id"] = _fs["access_model_id"]
        task["e_encoder_id"] = _fs["e_encoder_id"]
    except Exception:
        pass
    directory = unit_dir(model, experiment, fold, seed, cfg_id)
    directory.mkdir(parents=True, exist_ok=True)
    done = directory / "DONE.json"
    if done.exists() and not force:
        return {"status": "already_done", "task": task, "output_dir": str(directory)}

    previous = sorted(directory.glob("attempt_*"))
    attempt = directory / f"attempt_{len(previous) + 1:04d}"
    attempt.mkdir(exist_ok=False)
    dump_json(directory / "identity.json", task)

    t0 = time.time()
    fd = build_fold(experiment, fold, "final", unseal_final=True, need=("C", "H_center", "E"))
    arrays = scaled_arrays(fd)
    membership = _assert_test_membership(fd, experiment, fold)
    overlay_info = (fd.audit or {}).get("feature_overlays") or {}
    if not overlay_info:
        from ge_gates.data.overlays import has_fold_overlays

        if has_fold_overlays(experiment, fold):
            raise RuntimeError(
                f"Fold {experiment}/{fold} requires access_C / es_E overlays but none were applied"
            )

    fd.hide_eval_targets()
    with patched_train_cfg(hp) as applied:
        net = make_model(model, seed)
        dropouts = inspect_dropout(net)
        if abs(float(applied["dropout"])) > 1e-12 and not dropouts:
            raise RuntimeError("dropout requested but no Dropout modules found")
        if dropouts and max(abs(d - float(applied["dropout"])) for d in dropouts) > 1e-9:
            raise RuntimeError(
                f"Dropout patch ineffective: requested {applied['dropout']}, observed {dropouts}"
            )
        net, best_epoch, best_mse, epochs = train_with_history(
            net, arrays, model, fd, device_t, seed, applied
        )
    fd.reveal_eval_targets()

    fitted = {
        "model": net,
        "info": {
            "best_epoch": int(best_epoch),
            "best_validation_mse": float(best_mse),
            "trainer": "train_with_history",
            "trainable_params": int(SPECS[model][3]),
            "dropout_modules": dropouts,
            "epochs": epochs,
        },
        "predict": lambda rows, _net=net, _model=model, _arrays=arrays, _device=device_t: {
            "predicted_y": predict(_net, _model, _arrays, rows, _device)
        },
    }

    unit = Unit(experiment, fold, model, seed, "final")
    predictions = build_predictions(unit, fd, fitted, "original_gate")
    metrics = unit_metrics(unit, fd, predictions, fitted["info"])
    val_diff = float(metrics["sanity"]["validation_mse_abs_diff"])
    _require(val_diff <= 1e-6, f"validation MSE disagrees with checkpoint: {val_diff}")
    _require("final" in metrics["splits"], "metrics missing final split")
    scope = primary_scope_for(experiment, fold, exp=fd.exp, fold_cfg=fd.fold)
    primary = _primary_block(metrics, scope)

    dump_json(
        attempt / "config.json",
        {
            "task": task,
            "hyperparameters": {
                "lr": float(applied["lr"]),
                "weight_decay": float(applied["weight_decay"]),
                "dropout": float(applied["dropout"]),
                "batch_size": int(BASELINE["batch_size"]),
                "max_epochs": int(BASELINE["max_epochs"]),
                "patience": int(BASELINE["patience"]),
                "gate_bias_init": float(BASELINE["gate_bias_init"]),
                "optimizer": "AdamW",
                "scheduler": None,
            },
            "hpo_winner": {
                "best_optuna_trial": winner["best_optuna_trial"],
                "hpo_validation_mse_mean": winner["hpo_validation_mse_mean"],
                "config_id": cfg_id,
                "hp_source": winner.get("hp_source"),
            },
            "fold_audit": fd.audit,
            "membership": membership,
            "feature_overlays": overlay_info,
            "access_model_id": overlay_info.get("access_model_id"),
            "e_encoder_id": overlay_info.get("e_encoder_id"),
            "primary_final_scope": scope,
            "selection": "source-training-panel validation chromosomes MSE; improvement < best - 1e-12",
        },
    )
    torch.save(net.state_dict(), attempt / "model.pt")
    np.savez(
        attempt / "scalers.npz",
        **{f"{key}__{stat}": value for key, stats in fd.scaler_stats.items() for stat, value in stats.items()},
    )
    dump_json(attempt / "history.json", fitted["info"])
    predictions.drop(columns="row").to_parquet(attempt / "predictions.parquet", index=False)
    dump_json(attempt / "metrics.json", metrics)
    dump_json(
        attempt / "runtime.json",
        {
            "seconds": time.time() - t0,
            "device": str(device_t),
            "gpu": torch.cuda.get_device_name() if device_t.type == "cuda" else None,
            "torch": torch.__version__,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        },
    )
    dump_json(
        directory / "DONE.json",
        {
            "task": task,
            "attempt": attempt.name,
            "files": {name: sha256_file(attempt / name) for name in OUTPUTS},
            "primary_final_scope": scope,
            "primary_final_metrics": primary,
            "best_validation_mse": float(best_mse),
        },
    )
    return {
        "status": "trained",
        "task": task,
        "output_dir": str(directory),
        "attempt": attempt.name,
        "best_validation_mse": float(best_mse),
        "primary_final_metrics": primary,
    }
