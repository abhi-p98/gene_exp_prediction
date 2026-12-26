"""Paper-ready SHAP figure for the 3-cell v3 models (recreation of figures 11 and 12).

One figure of two rows. The top row attributes to the three model inputs, the bottom row to the four
data sources from which those inputs are computed. Each row is: share of total influence per
architecture, then one strip panel per architecture giving the signed SHAP value of every test
gene.

Colours. The manuscript reserves #0072B2 / #009E73 / #D55E00 for the three FuseXP variants, which
appear here as panels rather than colours, so the representations and data sources use a separate
palette. C and ChromBERT share one colour, H and Hi-C another, because they are the same thing seen
at two levels; M is grey because it decomposes into ATAC and DNase at level 2.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from common import RESULTS

FIG = RESULTS / "figures"
FIG.mkdir(parents=True, exist_ok=True)
INK, GRID = "#0b0b0b", "#d9d8d3"
# Times New Roman; Nimbus Roman is the metric-identical clone installed on this machine.
SERIF = ["Times New Roman", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"]
BASE = 12.0
plt.rcParams.update({"figure.dpi": 200, "savefig.dpi": 200, "figure.facecolor": "white",
    "font.family": "serif", "font.serif": SERIF, "mathtext.fontset": "stix",
    "font.size": BASE, "axes.labelsize": BASE, "axes.titlesize": BASE + 0.5,
    "xtick.labelsize": BASE - 0.5, "ytick.labelsize": BASE - 0.5, "legend.fontsize": BASE - 1,
    "axes.edgecolor": "#3d3c39", "axes.linewidth": 0.8, "axes.labelcolor": INK,
    "xtick.color": "#3d3c39", "ytick.color": "#3d3c39", "xtick.labelcolor": INK,
    "ytick.labelcolor": INK, "xtick.major.pad": 2.5, "ytick.major.pad": 2.5,
    "axes.labelpad": 3.0, "axes.titlepad": 4.0,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False})

ARCH = [("GES_SCALAR_C_E", r"$\mathrm{FuseXP}_{CM}$"),
        ("SG_CE_H",        r"$\mathrm{FuseXP}_{CM}^{H}$"),
        ("SG_HE_C",        r"$\mathrm{FuseXP}_{HM}^{C}$")]
LEVELS = {
    "inputs": ("L1", [("C", "C: accessibility-conditioned chromatin context", "#7570B3"),
                      ("H", "H: chromatin contacts", "#E7298A"),
                      ("M", "M: regional accessibility", "#4D4D4D")]),
    "sources": ("L2", [("ChromBERT", "ChromBERT (biosample-independent)", "#7570B3"),
                       ("Hi-C", "Hi-C", "#E7298A"),
                       ("ATAC", "ATAC-seq", "#A6761D"),
                       ("DNase", "DNase-seq", "#E6AB02")]),
}


ROWS = [("inputs", "Model inputs", "abcd"), ("sources", "Data sources", "efgh")]


def row(S: pd.DataFrame, kind: str, axes, letters: str, row_title: str, show_titles: bool) -> dict:
    lv, items = LEVELS[kind]
    keys = [k for k, _, _ in items]
    cols = {k: c for k, _, c in items}
    share = {}

    ax = axes[0]
    for y, (m, label) in enumerate(ARCH[::-1]):
        g = S[S.model == m]
        v = np.array([g[f"{lv}_{k}"].abs().mean() for k in keys])
        pct = 100 * v / v.sum()
        share[m] = dict(zip(keys, (float(p) for p in pct)))
        left = 0.0
        for k, p in zip(keys, pct):
            ax.barh(y, p, left=left, height=0.58, color=cols[k], lw=0)
            if p >= 4:
                ax.annotate(f"{p:.0f}%", (left + p / 2, y), ha="center", va="center",
                            fontsize=11.5 if p >= 10 else 9, fontweight="bold", color="white")
            left += p
    ax.set_yticks(range(len(ARCH)), [l for _, l in ARCH][::-1], fontsize=12)
    ax.set(xlim=(0, 100), ylim=(-0.66, len(ARCH) - 0.34),
           xlabel="Share of total influence (%)")
    ax.grid(axis="y", visible=False)
    ax.set_title(row_title, fontsize=13, pad=6, fontweight="bold", loc="left")
    ax.text(-0.27, 1.04, letters[0], transform=ax.transAxes, fontsize=15, fontweight="bold",
            va="top")

    lo = min(S[f"{lv}_{k}"].quantile(0.001) for k in keys)
    hi = max(S[f"{lv}_{k}"].quantile(0.999) for k in keys)
    pad = 0.06 * (hi - lo)
    rng = np.random.default_rng(0)
    for j, (m, label) in enumerate(ARCH):
        ax = axes[j + 1]
        g = S[S.model == m]
        for i, k in enumerate(keys):
            v = g[f"{lv}_{k}"].to_numpy()
            ax.scatter(np.full(len(v), i) + rng.normal(0, 0.1, len(v)), v,
                       s=1.6, color=cols[k], alpha=0.18, lw=0, rasterized=True)
            ax.plot([i - 0.33, i + 0.33], [np.abs(v).mean()] * 2, color=INK, lw=1.8,
                    solid_capstyle="butt", zorder=5)
        ax.axhline(0, color="#8a8984", lw=0.9)
        wide = len(keys) >= 4                       # four source names do not fit side by side
        ax.set_xticks(range(len(keys)), keys, fontsize=12 if not wide else 10.5,
                      rotation=22 if wide else 0, ha="right" if wide else "center",
                      rotation_mode="anchor" if wide else None)
        ax.set(xlim=(-0.6, len(keys) - 0.4), ylim=(lo - pad, hi + pad))
        if show_titles:
            ax.set_title(label, fontsize=12.5, pad=5)
        ax.grid(axis="x", visible=False)
        if j == 0:
            ax.set_ylabel("SHAP value (log$_2$ expression units)")
        else:
            ax.set_yticklabels([])
        ax.text(-0.10 if j else -0.24, 1.04, letters[j + 1], transform=ax.transAxes, fontsize=15,
                fontweight="bold", va="top")

    handles = [Patch(color=c, label=lab) for _, lab, c in items]
    handles.append(plt.Line2D([], [], color=INK, lw=1.8, label="Mean |SHAP|"))
    return share, handles


def figure(S: pd.DataFrame) -> dict:
    fig, axes = plt.subplots(2, 4, figsize=(13.4, 7.9),
                             gridspec_kw={"width_ratios": [1.5, 1, 1, 1],
                                          "hspace": 0.44, "wspace": 0.26})
    out, legends = {}, []
    for r, (kind, title, letters) in enumerate(ROWS):
        out[kind], h = row(S, kind, axes[r], letters, title, show_titles=(r == 0))
        legends.append(h)
    for r, h in enumerate(legends):                     # one legend under each row
        fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.505 if r == 0 else 0.026),
                   ncol=len(h), fontsize=11)
    fig.tight_layout(rect=(0, 0.092, 1, 1), h_pad=4.6)
    fig.savefig(FIG / "FuseXP_shap.png", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return out


def main() -> None:
    S = pd.read_csv(RESULTS / "shap_genes.tsv", sep="\t")
    out = {"n_test_genes": int(S[S.model == ARCH[0][0]].shape[0]),
           "biosamples": S[S.model == ARCH[0][0]].biosample.value_counts().to_dict()}
    out.update(figure(S))
    (RESULTS / "shap_figure_shares.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
