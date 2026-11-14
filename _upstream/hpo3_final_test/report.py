#!/usr/bin/env python3
"""Consolidate completed 20-seed final-test units into tables and heatmaps.

Does not train. Requires all 540 units to be DONE unless --partial is set.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from catalog import load_catalog
from ft_paths import (
    ARCH_NAME,
    HELDOUT,
    MODELS,
    PHASE2_FOLDS,
    PRIMARY_SCOPE,
    ROOT,
    SEEDS,
    SETTINGS,
    results_root,
)

TABLES = ROOT / "reports" / "tables"
FIGURES = ROOT / "reports" / "figures"
METRIC_KEYS = ("mse", "rmse", "mae", "pearson", "spearman", "r2")


def _fmt(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return format(value, ".16g")
    return str(value)


def _write(stem: str, rows: list[dict]) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    header: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                header.append(key)
    for ext, delimiter in (("tsv", "\t"), ("csv", ",")):
        path = TABLES / f"{stem}.{ext}"
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=header, lineterminator="\n", delimiter=delimiter)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: _fmt(row.get(k)) for k in header})


def _mean_sd(values: list[float]) -> tuple[float, float]:
    return float(statistics.mean(values)), float(statistics.stdev(values)) if len(values) > 1 else 0.0


def _load_unit(row: dict, seed: int) -> dict:
    directory = results_root() / row["architecture"] / row["experiment"] / row["fold"] / row["config_id"] / f"seed_{seed}"
    done = json.loads((directory / "DONE.json").read_text())
    attempt = directory / done["attempt"]
    metrics = json.loads((attempt / "metrics.json").read_text())
    history = json.loads((attempt / "history.json").read_text())
    return {"done": done, "metrics": metrics, "history": history, "attempt": attempt}


def _primary(metrics: dict, experiment: str, fold: str) -> dict[str, float]:
    scope = PRIMARY_SCOPE[(experiment, fold)]
    kind, name = scope.split("/", 1)
    block = metrics["splits"]["final"][kind][name]
    out = {k: float(block[k]) for k in METRIC_KEYS if k in block}
    if "rmse" not in out:
        out["rmse"] = float(math.sqrt(out["mse"]))
    return out


def collect(partial: bool = False) -> list[dict]:
    catalog = load_catalog()
    rows = []
    for winner in catalog["winners"]:
        seed_metrics = {k: [] for k in METRIC_KEYS}
        seed_val = []
        chrom_rows = []
        bio_rows = []
        missing = []
        for seed in SEEDS:
            path = results_root() / winner["architecture"] / winner["experiment"] / winner["fold"] / winner["config_id"] / f"seed_{seed}" / "DONE.json"
            if not path.is_file():
                missing.append(seed)
                continue
            unit = _load_unit(winner, seed)
            primary = _primary(unit["metrics"], winner["experiment"], winner["fold"])
            for key in METRIC_KEYS:
                seed_metrics[key].append(primary[key])
            seed_val.append(float(unit["history"]["best_validation_mse"]))
            final = unit["metrics"]["splits"]["final"]
            for key, block in (final.get("absolute") or {}).items():
                if key in {"all", "seen"}:
                    continue
                bio_rows.append((key, {m: float(block[m]) for m in METRIC_KEYS if m in block}))
            for split_name, block in unit["metrics"]["splits"].items():
                if not split_name.startswith("final|"):
                    continue
                chrom = split_name.split("|", 1)[1]
                abs_all = (block.get("absolute") or {}).get("all") or {}
                chrom_rows.append((chrom, {m: float(abs_all[m]) for m in METRIC_KEYS if m in abs_all}))
        if missing and not partial:
            raise RuntimeError(f"{winner['architecture']} {winner['experiment']}/{winner['fold']} missing seeds {missing}")
        if len(seed_metrics["mse"]) == 0:
            continue
        experiment_name, fold_name, setting = SETTINGS[(winner["experiment"], winner["fold"])]
        row = {
            "Setting": setting,
            "Experiment": experiment_name,
            "Fold": fold_name,
            "Experiment ID": winner["experiment"],
            "Fold ID": winner["fold"],
            "Architecture": ARCH_NAME[winner["architecture"]],
            "Model ID": winner["architecture"],
            "Best Optuna Trial Number": winner["best_optuna_trial"],
            "Config ID": winner["config_id"],
            "Learning Rate": winner["learning_rate"],
            "Weight Decay": winner["weight_decay"],
            "Dropout": winner["dropout"],
            "N seeds": len(seed_metrics["mse"]),
            "Primary final scope": PRIMARY_SCOPE[(winner["experiment"], winner["fold"])],
            "HPO validation MSE mean (5 seeds)": winner["hpo_validation_mse_mean"],
            "Checkpoint validation MSE mean (20 seeds)": _mean_sd(seed_val)[0],
            "Checkpoint validation MSE SD (20 seeds)": _mean_sd(seed_val)[1],
            "Scope": "held-out final-test chromosomes",
        }
        for key in METRIC_KEYS:
            mean, sd = _mean_sd(seed_metrics[key])
            label = key.upper() if key in {"mse", "rmse", "mae", "r2"} else key.capitalize()
            row[f"Final {label} Mean"] = mean
            row[f"Final {label} SD"] = sd
        row["_seed_metrics"] = seed_metrics
        row["_chrom_rows"] = chrom_rows
        row["_bio_rows"] = bio_rows
        rows.append(row)
    return rows


def build_t1(rows: list[dict]) -> list[dict]:
    return [{k: v for k, v in row.items() if not k.startswith("_")} for row in rows]


def build_t2(rows: list[dict]) -> list[dict]:
    out = []
    for experiment, fold, _source in PHASE2_FOLDS:
        setting = SETTINGS[(experiment, fold)][2]
        block = [r for r in rows if r["Experiment ID"] == experiment and r["Fold ID"] == fold]
        if len(block) != 3:
            continue
        order = sorted(block, key=lambda r: r["Final MSE Mean"])
        best = order[0]["Final MSE Mean"]
        row = {
            "Setting": setting,
            "Experiment": SETTINGS[(experiment, fold)][0],
            "Fold": SETTINGS[(experiment, fold)][1],
            "Winning architecture": order[0]["Architecture"],
            "Best minus second-best final MSE": order[1]["Final MSE Mean"] - best,
            "Scope": "held-out final-test chromosomes",
        }
        for item in block:
            name = item["Architecture"]
            row[f"{name} Final MSE Mean"] = item["Final MSE Mean"]
            row[f"{name} Final MSE SD"] = item["Final MSE SD"]
            row[f"{name} Final Pearson Mean"] = item["Final Pearson Mean"]
            row[f"{name} Final Pearson SD"] = item["Final Pearson SD"]
            row[f"{name} Final Spearman Mean"] = item["Final Spearman Mean"]
            row[f"{name} Final Spearman SD"] = item["Final Spearman SD"]
            row[f"{name} MSE Rank"] = sorted(block, key=lambda r: r["Final MSE Mean"]).index(item) + 1
            row[f"{name} Pearson Rank"] = sorted(block, key=lambda r: -r["Final Pearson Mean"]).index(item) + 1
            row[f"{name} Spearman Rank"] = sorted(block, key=lambda r: -r["Final Spearman Mean"]).index(item) + 1
            row[f"{name} MSE above winner (%)"] = 100.0 * (item["Final MSE Mean"] - best) / best
        out.append(row)
    return out


def build_t3(rows: list[dict]) -> list[dict]:
    out = []
    experiments = []
    for experiment, fold, _ in PHASE2_FOLDS:
        name = SETTINGS[(experiment, fold)][0]
        if name not in experiments:
            experiments.append(name)
    for experiment_name in experiments:
        folds = [r for r in rows if r["Experiment"] == experiment_name]
        fold_ids = sorted({(r["Experiment ID"], r["Fold ID"]) for r in folds})
        for model in MODELS:
            name = ARCH_NAME[model]
            selected = [r for r in folds if r["Architecture"] == name]
            mses = [r["Final MSE Mean"] for r in selected]
            pearsons = [r["Final Pearson Mean"] for r in selected]
            spearmans = [r["Final Spearman Mean"] for r in selected]
            # ranks within each fold
            ranks = []
            for exp_id, fold_id in fold_ids:
                block = [r for r in folds if r["Experiment ID"] == exp_id and r["Fold ID"] == fold_id]
                item = next(r for r in block if r["Architecture"] == name)
                ranks.append(sorted(block, key=lambda r: r["Final MSE Mean"]).index(item) + 1)
            out.append({
                "Experiment": experiment_name,
                "Architecture": name,
                "Fold count": len(selected),
                "Mean within-fold MSE rank": float(statistics.mean(ranks)),
                "Fold wins (lowest MSE)": sum(r == 1 for r in ranks),
                "Descriptive mean of fold-level final MSE": float(statistics.mean(mses)),
                "Descriptive mean of fold-level final Pearson": float(statistics.mean(pearsons)),
                "Descriptive mean of fold-level final Spearman": float(statistics.mean(spearmans)),
                "Fold-average note": "Unweighted mean of fold-level 20-seed means. Not pooled predictions.",
                "Scope": "held-out final-test chromosomes",
            })
    return out


def build_t4(rows: list[dict]) -> list[dict]:
    out = []
    for model in MODELS:
        name = ARCH_NAME[model]
        selected = [r for r in rows if r["Architecture"] == name]
        ranks = []
        pearson_ranks = []
        spearman_ranks = []
        for experiment, fold, _ in PHASE2_FOLDS:
            block = [r for r in rows if r["Experiment ID"] == experiment and r["Fold ID"] == fold]
            item = next(r for r in block if r["Architecture"] == name)
            ranks.append(sorted(block, key=lambda r: r["Final MSE Mean"]).index(item) + 1)
            pearson_ranks.append(sorted(block, key=lambda r: -r["Final Pearson Mean"]).index(item) + 1)
            spearman_ranks.append(sorted(block, key=lambda r: -r["Final Spearman Mean"]).index(item) + 1)
        out.append({
            "Architecture": name,
            "MSE first-place finishes": sum(r == 1 for r in ranks),
            "MSE average rank": float(statistics.mean(ranks)),
            "MSE median rank": float(statistics.median(ranks)),
            "Pearson first-place finishes": sum(r == 1 for r in pearson_ranks),
            "Pearson average rank": float(statistics.mean(pearson_ranks)),
            "Spearman first-place finishes": sum(r == 1 for r in spearman_ranks),
            "Spearman average rank": float(statistics.mean(spearman_ranks)),
            "Scope": "held-out final-test chromosomes",
            "Note": "Ranks computed within each setting. Raw MSE is not averaged across human/mouse to choose a winner.",
        })
    return out


def build_t5(rows: list[dict]) -> list[dict]:
    out = []
    for row in rows:
        # aggregate chrom means across seeds already stored as many tuples; recompute mean per chrom
        by_chrom: dict[str, dict[str, list[float]]] = {}
        for chrom, metrics in row["_chrom_rows"]:
            slot = by_chrom.setdefault(chrom, {k: [] for k in METRIC_KEYS})
            for k, v in metrics.items():
                slot[k].append(v)
        for chrom, metrics in sorted(by_chrom.items()):
            item = {
                "Setting": row["Setting"],
                "Architecture": row["Architecture"],
                "Chromosome": chrom,
                "Kind": "chromosome",
                "N seed observations": len(metrics["mse"]),
            }
            for key in METRIC_KEYS:
                if metrics[key]:
                    mean, sd = _mean_sd(metrics[key])
                    label = key.upper() if key in {"mse", "rmse", "mae", "r2"} else key.capitalize()
                    item[f"{label} Mean"] = mean
                    item[f"{label} SD"] = sd
            out.append(item)
        by_bio: dict[str, dict[str, list[float]]] = {}
        for bio, metrics in row["_bio_rows"]:
            slot = by_bio.setdefault(bio, {k: [] for k in METRIC_KEYS})
            for k, v in metrics.items():
                slot[k].append(v)
        for bio, metrics in sorted(by_bio.items()):
            item = {
                "Setting": row["Setting"],
                "Architecture": row["Architecture"],
                "Biosample": bio,
                "Kind": "biosample",
                "N seed observations": len(metrics["mse"]),
                "Is held-out target": "yes" if HELDOUT.get((row["Experiment ID"], row["Fold ID"])) == bio else "no",
            }
            for key in METRIC_KEYS:
                if metrics[key]:
                    mean, sd = _mean_sd(metrics[key])
                    label = key.upper() if key in {"mse", "rmse", "mae", "r2"} else key.capitalize()
                    item[f"{label} Mean"] = mean
                    item[f"{label} SD"] = sd
            out.append(item)
    return out


def _rank_matrix(rows: list[dict], metric: str, higher_better: bool) -> np.ndarray:
    labels = [SETTINGS[(e, f)][2] for e, f, _ in PHASE2_FOLDS]
    key = f"Final {metric} Mean"
    ranks = np.zeros((len(labels), 3), dtype=float)
    for i, (experiment, fold, _) in enumerate(PHASE2_FOLDS):
        block = [r for r in rows if r["Experiment ID"] == experiment and r["Fold ID"] == fold]
        order = sorted(block, key=lambda r: (-r[key] if higher_better else r[key], r["Architecture"]))
        place = {item["Architecture"]: idx + 1 for idx, item in enumerate(order)}
        for j, model in enumerate(MODELS):
            ranks[i, j] = place[ARCH_NAME[model]]
    return ranks


def _save_rank_fig(ranks: np.ndarray, stem: str) -> None:
    labels = [SETTINGS[(e, f)][2] for e, f, _ in PHASE2_FOLDS]
    cmap = ListedColormap(["#0B6E4F", "#E7C36A", "#E7E2D6"])
    fig, ax = plt.subplots(figsize=(8.4, 6.2))
    ax.imshow(ranks, cmap=cmap, vmin=1, vmax=3, aspect="auto")
    ax.set_xticks(range(3))
    ax.set_xticklabels(["LatentGate-Scalar\n(C ← E)", "OutputGate\n(H+E ← C)", "OutputGate\n(C+E ← H)"])
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    for i in range(ranks.shape[0]):
        for j in range(ranks.shape[1]):
            rank = int(ranks[i, j])
            ax.text(j, i, str(rank), ha="center", va="center",
                    color="white" if rank == 1 else "#1A1A1A",
                    fontsize=12, fontweight="bold" if rank == 1 else "regular")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for ext, kwargs in (("png", {"dpi": 300}), ("pdf", {}), ("svg", {})):
        fig.savefig(FIGURES / f"{stem}.{ext}", bbox_inches="tight", **kwargs)
    plt.close(fig)


def write_report(t1, t2, t4) -> None:
    lines = [
        "# HPO-3 final held-out test results",
        "",
        "All headline numbers are **held-out final-test** performance after retraining each of the 27 HPO-3 winners with the project's 20 locked seeds. Checkpoints were selected by source chr4 validation MSE only. The five-seed HPO objective is not reported as final-test performance.",
        "",
        f"Completed units: {sum(r['N seeds'] for r in t1)} / 540.",
        "",
        "## Architecture rankings (final-test MSE)",
        "",
    ]
    for row in t4:
        lines.append(
            f"- {row['Architecture']}: {int(row['MSE first-place finishes'])}/9 first-place finishes; "
            f"average MSE rank {row['MSE average rank']:.2f}."
        )
    lines.extend(["", "## Files", "",
                  "- `tables/T1_final_test_results.*`",
                  "- `tables/T2_architecture_comparison.*`",
                  "- `tables/T3_experiment_level_summary.*`",
                  "- `tables/T4_architecture_rankings.*`",
                  "- `tables/T5_per_chromosome_biosample.*`",
                  "- `figures/figure1_mse_ranking`",
                  "- `figures/figure2_pearson_ranking`",
                  "- `figures/figure3_spearman_ranking`",
                  ""])
    (ROOT / "reports" / "HPO3_FINAL_TEST_REPORT.md").write_text("\n".join(lines))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    rows = collect(partial=args.partial)
    if not rows:
        raise SystemExit("no completed units")
    t1 = build_t1(rows)
    t2 = build_t2(rows)
    t3 = build_t3(rows)
    t4 = build_t4(rows)
    t5 = build_t5(rows)
    _write("T1_final_test_results", t1)
    _write("T2_architecture_comparison", t2)
    _write("T3_experiment_level_summary", t3)
    _write("T4_architecture_rankings", t4)
    _write("T5_per_chromosome_biosample", t5)
    if len(rows) == 27:
        _save_rank_fig(_rank_matrix(rows, "MSE", False), "figure1_mse_ranking")
        _save_rank_fig(_rank_matrix(rows, "Pearson", True), "figure2_pearson_ranking")
        _save_rank_fig(_rank_matrix(rows, "Spearman", True), "figure3_spearman_ranking")
        write_report(t1, t2, t4)
    print(json.dumps({"n_rows": len(t1), "partial": args.partial, "reports": str(ROOT / "reports")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
