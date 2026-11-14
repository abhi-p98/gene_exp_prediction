"""Train one (model, experiment, fold, seed, hyperparameters) unit on chr4 validation only.

Never scores development or final-test splits. Writes only under hpo3_per_fold/.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_squared_error
from torch.utils.data import DataLoader

from cfg_patch import inspect_dropout, patched_train_cfg
from hpo_paths import (
    ALL_EXPERIMENTS,
    BASELINE,
    MODELS,
    ROOT,
    og_baseline_history,
    og_baseline_metrics,
    og_baseline_predictions,
    results_dir,
)


def _normalize_dropout(dropout: float) -> float:
    """Snap to the shared 0.05 grid (avoids 0.30000000000000004 vs 0.30 id drift)."""
    return float(round(round(float(dropout) / 0.05) * 0.05, 2))


def _config_id(hp: dict) -> str:
    payload = {
        "lr": float(hp["lr"]),
        "weight_decay": float(hp["weight_decay"]),
        "dropout": _normalize_dropout(hp["dropout"]),
        "batch_size": int(BASELINE["batch_size"]),
        "max_epochs": int(BASELINE["max_epochs"]),
        "patience": int(BASELINE["patience"]),
        "gate_bias_init": float(BASELINE["gate_bias_init"]),
        "optimizer": "AdamW",
        "scheduler": None,
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:12]
    return f"cfg_{digest}"


def is_baseline(hp: dict) -> bool:
    return (
        abs(float(hp["lr"]) - BASELINE["lr"]) < 1e-15
        and abs(float(hp["weight_decay"]) - BASELINE["weight_decay"]) < 1e-15
        and abs(float(hp["dropout"]) - BASELINE["dropout"]) < 1e-15
    )


def enrich_regression_metrics(raw: dict[str, float]) -> dict[str, float]:
    """Add RMSE to fe.metrics.metr output (or equivalent dict with mse)."""
    out = {k: float(v) if k != "n" else int(v) for k, v in raw.items()}
    out["rmse"] = float(math.sqrt(float(out["mse"]))) if out.get("mse") is not None else float("nan")
    return out


def _metrics_from_arrays(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    from fe.metrics import metr

    return enrich_regression_metrics(metr(y, pred))


def _per_biosample_and_project_metrics(pred_df: pd.DataFrame, fold_spec: dict) -> dict[str, Any]:
    from fe.metrics import split_metrics

    eval_biosamples = list(fold_spec.get("validation_biosamples") or fold_spec["train_biosamples"])
    heldout = list(fold_spec.get("heldout_biosamples") or [])
    reference = list(fold_spec.get("reference_panel") or fold_spec["train_biosamples"])
    # Validation rows never contain held-out biosamples by protocol; still pass for schema.
    sm = split_metrics(pred_df, eval_biosamples, heldout, reference)
    absolute = {}
    for key, block in (sm.get("absolute") or {}).items():
        absolute[key] = enrich_regression_metrics(block)
    return {
        "absolute": absolute,
        "state": sm.get("state"),
        "pairwise": sm.get("pairwise"),
        "pairwise_heldout_vs_seen": sm.get("pairwise_heldout_vs_seen"),
        "heldout_vs_reference": sm.get("heldout_vs_reference"),
    }


def baseline_from_og(model: str, experiment: str, seed: int, *, fold: str) -> dict | None:
    path = og_baseline_history(model, experiment, seed, fold=fold)
    if not path.exists():
        return None
    hist = json.loads(path.read_text())
    return {
        "best_epoch": int(hist["best_epoch"]),
        "best_validation_mse": float(hist["best_validation_mse"]),
        "source": "original_gates_v1_reuse",
        "history_path": str(path),
        "fold": fold,
    }


def _load_og_validation_bundle(model: str, experiment: str, seed: int, fold: str) -> dict[str, Any]:
    """Reuse OG validation metrics (+ predictions if present) for baseline warm-start units."""
    mpath = og_baseline_metrics(model, experiment, seed, fold=fold)
    metrics_blob = json.loads(mpath.read_text())
    absolute = metrics_blob["splits"]["validation"]["absolute"]
    pooled = enrich_regression_metrics(absolute["all"])
    per_bio = {k: enrich_regression_metrics(v) for k, v in absolute.items() if k != "all"}
    project = {
        "state": metrics_blob["splits"]["validation"].get("state"),
        "pairwise": metrics_blob["splits"]["validation"].get("pairwise"),
        "pairwise_heldout_vs_seen": metrics_blob["splits"]["validation"].get("pairwise_heldout_vs_seen"),
        "heldout_vs_reference": metrics_blob["splits"]["validation"].get("heldout_vs_reference"),
    }
    pred_src = og_baseline_predictions(model, experiment, seed, fold=fold)
    return {
        "pooled": pooled,
        "per_biosample": per_bio,
        "project": project,
        "predictions_src": pred_src if pred_src.exists() else None,
        "metrics_src": mpath,
    }


class _TensorPairDS(torch.utils.data.Dataset):
    """Preconverted pair tensors; DataLoader shuffle indexes 0..n-1 like PairDS."""

    def __init__(self, C_t: torch.Tensor, M_t: torch.Tensor, y_t: torch.Tensor):
        self.C, self.M, self.y = C_t, M_t, y_t

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def __getitem__(self, i: int):
        return self.C[i], self.M[i], self.y[i]


class _TensorFlatDS(torch.utils.data.Dataset):
    def __init__(self, X_t: torch.Tensor, y_t: torch.Tensor):
        self.X, self.y = X_t, y_t

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def __getitem__(self, i: int):
        return self.X[i], self.y[i]


def _train_with_history(
    model,
    arrays,
    name,
    fd,
    device,
    seed,
    cfg,
    *,
    use_pretensor: bool = False,
    pretensor_gpu: bool = False,
):
    """Mirror phase4a train_flat/train_pair with epoch-level history recording."""
    from registry import SPECS
    from fe.models import locked

    p4 = locked()["p4"]
    p4.set_seed(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"])
    )
    g = torch.Generator()
    g.manual_seed(seed)
    # pin_memory only for host tensors; GPU-resident path disables it.
    pin = True

    if name.startswith("GES_"):
        _, target, source, _ = SPECS[name]
        C, M = arrays[target], arrays[source]
        if use_pretensor:
            tr = np.asarray(fd.tr, dtype=np.int64)
            C_t = torch.from_numpy(np.asarray(C[tr], dtype=np.float32))
            M_t = torch.from_numpy(np.asarray(M[tr], dtype=np.float32))
            y_t = torch.from_numpy(np.asarray(fd.y[tr], dtype=np.float32))
            if pretensor_gpu:
                C_t = C_t.to(device, non_blocking=True)
                M_t = M_t.to(device, non_blocking=True)
                y_t = y_t.to(device, non_blocking=True)
                pin = False
            loader = DataLoader(
                _TensorPairDS(C_t, M_t, y_t),
                batch_size=int(cfg["batch_size"]),
                shuffle=True,
                generator=g,
                pin_memory=pin,
            )
        else:
            loader = DataLoader(
                p4.PairDS(fd.tr, C, M, fd.y),
                batch_size=int(cfg["batch_size"]),
                shuffle=True,
                generator=g,
                pin_memory=True,
            )

        def step_batch(batch):
            cb, mix, yb = batch
            cb = cb.to(device, non_blocking=True)
            mix = mix.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            return torch.mean((model(cb, mix) - yb) ** 2)

        def val_mse():
            pred = p4.predict_pair(model, C[fd.va], M[fd.va], device)
            return float(mean_squared_error(fd.y[fd.va], pred))
    else:
        from registry import DIMS

        X = np.concatenate([arrays[k] for k in DIMS], axis=1)
        if use_pretensor:
            tr = np.asarray(fd.tr, dtype=np.int64)
            X_t = torch.from_numpy(np.asarray(X[tr], dtype=np.float32))
            y_t = torch.from_numpy(np.asarray(fd.y[tr], dtype=np.float32))
            if pretensor_gpu:
                X_t = X_t.to(device, non_blocking=True)
                y_t = y_t.to(device, non_blocking=True)
                pin = False
            loader = DataLoader(
                _TensorFlatDS(X_t, y_t),
                batch_size=int(cfg["batch_size"]),
                shuffle=True,
                generator=g,
                pin_memory=pin,
            )
        else:
            loader = DataLoader(
                p4.FlatDS(fd.tr, X, fd.y),
                batch_size=int(cfg["batch_size"]),
                shuffle=True,
                generator=g,
                pin_memory=True,
            )

        def step_batch(batch):
            xb, yb = batch
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            return torch.mean((model(xb) - yb) ** 2)

        def val_mse():
            pred = p4.predict_flat(model, X[fd.va], device)
            return float(mean_squared_error(fd.y[fd.va], pred))

    best_val, best_state, best_epoch = float("inf"), None, -1
    patience = int(cfg["patience"])
    history = []
    for epoch in range(1, int(cfg["max_epochs"]) + 1):
        model.train()
        losses = []
        for batch in loader:
            opt.zero_grad(set_to_none=True)
            loss = step_batch(batch)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        vmse = val_mse()
        improved = vmse < best_val - 1e-12
        if improved:
            best_val, best_epoch = vmse, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = int(cfg["patience"])
        else:
            patience -= 1
        history.append({
            "epoch": epoch,
            "train_mse": float(np.mean(losses)),
            "val_mse": vmse,
            "best_val_mse": best_val,
            "patience_left": patience,
            "improved": improved,
        })
        if patience <= 0:
            break
    model.load_state_dict(best_state)
    model.to(device)
    return model, best_epoch, best_val, history


def _score_validation(net, model_name, arrays, fd, device) -> tuple[np.ndarray, pd.DataFrame, dict]:
    from registry import predict

    pred = np.asarray(predict(net, model_name, arrays, fd.va, device), dtype=np.float64)
    y = np.asarray(fd.y[fd.va], dtype=np.float64)
    meta = fd.meta.iloc[fd.va].reset_index(drop=True)
    pred_df = pd.DataFrame({
        "gene_id": meta["gene_id"].astype(str).to_numpy(),
        "biosample": meta["biosample"].astype(str).to_numpy(),
        "chromosome": meta["chromosome"].astype(str).to_numpy(),
        "species": meta["species"].astype(str).to_numpy(),
        "observed_y": y,
        "predicted_y": pred,
        "split": "validation",
    })
    pooled = _metrics_from_arrays(y, pred)
    project = _per_biosample_and_project_metrics(pred_df, fd.fold)
    return pred, pred_df, {"pooled": pooled, "project": project}


def run_unit(
    model: str,
    experiment: str,
    seed: int,
    hp: dict,
    *,
    fold: str,
    device: str | None = None,
    allow_baseline_reuse: bool = True,
    force: bool = False,
    smoke: bool = False,
    fd=None,
    arrays: dict | None = None,
    results_root=None,
    use_pretensor: bool | None = None,
    pretensor_gpu: bool | None = None,
) -> dict[str, Any]:
    """Train/evaluate one unit.

    Optional ``fd`` / ``arrays`` reuse a preloaded fold (Phase A cache). When omitted,
    behavior matches the original per-call load_fold + scaled_arrays path.
    ``results_root`` isolates benchmark artifacts from production/smoke trees.
    """
    from fold_cache import pretensor_enabled, pretensor_gpu_enabled

    if model not in MODELS:
        raise ValueError(f"HPO scope is strictly {MODELS}; got {model}")
    if experiment not in ALL_EXPERIMENTS:
        raise ValueError(f"Unsupported experiment {experiment}; allowed {ALL_EXPERIMENTS}")
    if (fd is None) ^ (arrays is None):
        raise ValueError("fd and arrays must both be provided or both omitted")
    if use_pretensor is None:
        use_pretensor = pretensor_enabled()
    if pretensor_gpu is None:
        pretensor_gpu = bool(use_pretensor) and pretensor_gpu_enabled()
    if pretensor_gpu and not use_pretensor:
        raise ValueError("pretensor_gpu requires use_pretensor")

    config_id = _config_id(hp)
    out = results_dir(
        model, experiment, seed, config_id, fold=fold, smoke=smoke, results_root=results_root
    )
    out.mkdir(parents=True, exist_ok=True)
    done_path = out / "DONE.json"

    with (out / ".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if done_path.exists() and not force:
            return json.loads(done_path.read_text())

        if allow_baseline_reuse and is_baseline(hp):
            reused = baseline_from_og(model, experiment, seed, fold=fold)
            if reused is not None:
                bundle = _load_og_validation_bundle(model, experiment, seed, fold)
                pooled = bundle["pooled"]
                # Prefer history MSE as the selection number (bit-identical to locked OG).
                best_mse = float(reused["best_validation_mse"])
                pooled = dict(pooled)
                pooled["mse"] = best_mse
                pooled["rmse"] = float(math.sqrt(best_mse))

                pred_out = out / "validation_predictions.parquet"
                if bundle["predictions_src"] is not None:
                    # Copy only validation rows if split column exists.
                    src_df = pd.read_parquet(bundle["predictions_src"])
                    if "split" in src_df.columns:
                        src_df = src_df[src_df["split"].astype(str) == "validation"].copy()
                    src_df.to_parquet(pred_out, index=False)
                else:
                    pred_out = None

                payload = {
                    "status": "reused_baseline",
                    "model": model,
                    "experiment": experiment,
                    "fold": fold,
                    "seed": seed,
                    "config_id": config_id,
                    "hyperparameters": {
                        "lr": float(hp["lr"]),
                        "weight_decay": float(hp["weight_decay"]),
                        "dropout": float(hp["dropout"]),
                        **{k: BASELINE[k] for k in (
                            "batch_size", "max_epochs", "patience", "gate_bias_init",
                            "optimizer", "scheduler",
                        )},
                    },
                    "best_epoch": reused["best_epoch"],
                    "best_validation_mse": best_mse,
                    "metrics": {
                        "pooled": pooled,
                        "per_biosample": bundle["per_biosample"],
                        "project": bundle["project"],
                    },
                    "selection": "source-training-panel chr4 MSE; improvement < best - 1e-12",
                    "evaluated_splits": ["validation"],
                    "forbidden_splits": ["development", "final"],
                    "validation_chromosomes": ["chr4"],
                    "reuse": reused,
                    "predictions_path": str(pred_out) if pred_out is not None else None,
                    "output_dir": str(out),
                    "extension": "hpo3_per_fold",
                    "smoke": bool(smoke),
                    "code_version": {
                        "repo": str(ROOT.parents[2]),
                        "hpo3_per_fold": str(ROOT),
                    },
                }
                (out / "metrics.json").write_text(json.dumps({
                    "best_epoch": payload["best_epoch"],
                    "best_validation_mse": best_mse,
                    "pooled": pooled,
                    "per_biosample": bundle["per_biosample"],
                    "project": bundle["project"],
                    "selection": payload["selection"],
                    "validation_chromosomes": ["chr4"],
                    "metric_source": "reused_original_gates_v1",
                    "og_metrics_path": str(bundle["metrics_src"]),
                }, indent=2) + "\n")
                (out / "config.json").write_text(json.dumps(payload["hyperparameters"], indent=2) + "\n")
                (out / "history.json").write_text(json.dumps({
                    "note": "baseline reused from original_gates_v1; no retrain",
                    "source": reused["history_path"],
                    "best_epoch": payload["best_epoch"],
                    "best_validation_mse": best_mse,
                    "epochs": [],
                }, indent=2) + "\n")
                done_path.write_text(json.dumps(payload, indent=2) + "\n")
                return payload

        if not os.environ.get("SLURM_JOB_ID"):
            raise RuntimeError(
                "GPU HPO training requires a SLURM allocation "
                "(submit via sbatch; set HPO3_AUTHORIZE=YES for full search)."
            )
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required for HPO training units inside a SLURM GPU job")
        if device is None:
            device = "cuda"

        from registry import SPECS, make_model  # noqa: WPS433

        t0 = time.time()
        used_cache = fd is not None and arrays is not None
        if not used_cache:
            from framework import load_fold, scaled_arrays  # noqa: WPS433

            fd = load_fold(experiment, fold, final=False)
            fd.eval_rows.clear()
            fd.eval_grp.clear()
            arrays = scaled_arrays(fd)
        else:
            # Shared cache must never expose eval rows.
            fd.eval_rows.clear()
            fd.eval_grp.clear()

        with patched_train_cfg(hp) as applied:
            net = make_model(model, seed)
            dropouts = inspect_dropout(net)
            if abs(float(applied["dropout"])) > 1e-12 and not dropouts:
                raise RuntimeError(f"Dropout={applied['dropout']} requested but no Dropout modules found")
            if dropouts and max(abs(d - float(applied["dropout"])) for d in dropouts) > 1e-9:
                raise RuntimeError(
                    f"Dropout patch ineffective: requested {applied['dropout']}, observed {dropouts}"
                )
            net, best_epoch, best_mse, epochs = _train_with_history(
                net,
                arrays,
                model,
                fd,
                device,
                seed,
                applied,
                use_pretensor=bool(use_pretensor),
                pretensor_gpu=bool(pretensor_gpu),
            )
            _, pred_df, scored = _score_validation(net, model, arrays, fd, device)

        va_chroms = sorted(set(fd.meta.iloc[fd.va].chromosome.astype(str)))
        if va_chroms != ["chr4"]:
            raise RuntimeError(f"Validation leakage risk: expected ['chr4'], got {va_chroms}")
        # Source-species only on train/val.
        tr_species = sorted(set(fd.meta.iloc[fd.tr].species.astype(str)))
        va_species = sorted(set(fd.meta.iloc[fd.va].species.astype(str)))
        src_species = str(fd.exp["species_train"])
        if tr_species != [src_species] or va_species != [src_species]:
            raise RuntimeError(
                f"Species leakage risk: train={tr_species} val={va_species} expected [{src_species}]"
            )

        mse_from_pred = float(scored["pooled"]["mse"])
        if abs(mse_from_pred - float(best_mse)) > 1e-5:
            raise RuntimeError(
                f"MSE mismatch between checkpoint selection ({best_mse}) and metr ({mse_from_pred})"
            )

        ckpt = out / "model.pt"
        torch.save({"state_dict": net.state_dict(), "model": model, "seed": seed, "fold": fold}, ckpt)
        pred_path = out / "validation_predictions.parquet"
        pred_df.to_parquet(pred_path, index=False)

        runtime = {
            "seconds": time.time() - t0,
            "device": str(device),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "hostname": os.uname().nodename,
        }
        history = {
            "best_epoch": best_epoch,
            "best_validation_mse": best_mse,
            "trainer": (
                "phase4a_common.train_pair" if model.startswith("GES_") else "phase4a_common.train_flat"
            ),
            "trainable_params": int(SPECS[model][3]),
            "dropout_modules": dropouts,
            "epochs": epochs,
        }
        absolute = scored["project"]["absolute"]
        per_bio = {k: v for k, v in absolute.items() if k != "all"}
        payload = {
            "status": "trained",
            "model": model,
            "experiment": experiment,
            "fold": fold,
            "seed": seed,
            "config_id": config_id,
            "hyperparameters": {
                "lr": float(applied["lr"]),
                "weight_decay": float(applied["weight_decay"]),
                "dropout": float(applied["dropout"]),
                "batch_size": int(applied["batch_size"]),
                "max_epochs": int(applied["max_epochs"]),
                "patience": int(applied["patience"]),
                "gate_bias_init": float(applied["gate_bias_init"]),
                "optimizer": "AdamW",
                "scheduler": None,
            },
            "best_epoch": best_epoch,
            "best_validation_mse": float(best_mse),
            "metrics": {
                "pooled": scored["pooled"],
                "per_biosample": per_bio,
                "project": {
                    "state": scored["project"].get("state"),
                    "pairwise": scored["project"].get("pairwise"),
                    "pairwise_heldout_vs_seen": scored["project"].get("pairwise_heldout_vs_seen"),
                    "heldout_vs_reference": scored["project"].get("heldout_vs_reference"),
                },
            },
            "selection": "source-training-panel chr4 MSE; improvement < best - 1e-12",
            "validation_chromosomes": va_chroms,
            "train_species": tr_species,
            "validation_species": va_species,
            "evaluated_splits": ["validation"],
            "forbidden_splits": ["development", "final"],
            "n_train_rows": int(len(fd.tr)),
            "n_validation_rows": int(len(fd.va)),
            "checkpoint": str(ckpt),
            "predictions_path": str(pred_path),
            "runtime": runtime,
            "output_dir": str(out),
            "extension": "hpo3_per_fold",
            "smoke": bool(smoke),
            "fold_cache_used": bool(used_cache),
            "pretensor_used": bool(use_pretensor),
            "pretensor_gpu_used": bool(pretensor_gpu),
            "code_version": {
                "repo": str(ROOT.parents[2]),
                "hpo3_per_fold": str(ROOT),
            },
        }
        (out / "config.json").write_text(json.dumps(payload["hyperparameters"], indent=2) + "\n")
        (out / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        (out / "metrics.json").write_text(json.dumps({
            "best_epoch": best_epoch,
            "best_validation_mse": float(best_mse),
            "pooled": scored["pooled"],
            "per_biosample": per_bio,
            "project": payload["metrics"]["project"],
            "selection": payload["selection"],
            "validation_chromosomes": va_chroms,
            "metric_source": "trained_validation_inference",
            "fold_cache_used": bool(used_cache),
            "pretensor_used": bool(use_pretensor),
            "pretensor_gpu_used": bool(pretensor_gpu),
        }, indent=2) + "\n")
        runtime["fold_cache_used"] = bool(used_cache)
        runtime["pretensor_used"] = bool(use_pretensor)
        runtime["pretensor_gpu_used"] = bool(pretensor_gpu)
        (out / "runtime.json").write_text(json.dumps(runtime, indent=2) + "\n")
        done_path.write_text(json.dumps(payload, indent=2) + "\n")
        return payload
