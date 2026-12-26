"""Individual pairs: where a method tracks the assay, and where it misses.

(a) the 5 largest measured drops on which the method agrees to within 2x
(b) the 5 largest measured drops overall
(c) a permutation test: is the panel-(a) count more than you get by assigning the same
    predictions to randomly chosen pairs?

Run with no argument for the three gate architectures, or `puget` for the released Puget-Enformer.
Naming and colours follow Naming_gene_exp.docx (style.py).
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np, pandas as pd

from style import ARCH, GRID, INK, MEASURED, PUGET, rc

HERE = Path(__file__).resolve().parent
plt.rcParams.update(rc(12.0))

PUGET_MODE = len(sys.argv) > 1 and sys.argv[1].lower() == "puget"
SERIES = [PUGET] if PUGET_MODE else ARCH                      # (stem, name, colour)
COLS = [f"eff_{k}" for k, _, _ in SERIES]
SPLIT_COL = "split_rel" if PUGET_MODE else "split"
INSIDE_AT = -25.0                    # label sits inside the bar only below this, else outside
SPLIT = {"train": "training", "final": "held out", "unseen_chrX": "held out (X)",
         "development": "tuning", "validation": "tuning", "test": "held out",
         "valid": "tuning"}
STEM = "gene_examples_puget" if PUGET_MODE else "gene_examples"
N = 5

x = pd.read_csv(HERE / "pairs_shared.tsv", sep="\t")
h = x[x.Regulated].copy()
h["split_use"] = h[SPLIT_COL]
h["lo"], h["hi"] = h[COLS].min(axis=1), h[COLS].max(axis=1)
h["mean_pred"] = h[COLS].mean(axis=1)
# a pair "agrees" when every series predicts a drop and their mean is within twofold of the measured one
agree = h[(h[COLS] < 0).all(axis=1) & (h.mean_pred / h.EffectSize).between(0.5, 2.0)]

# ---- (c) permutation null -------------------------------------------------------------------
# Keep the same multiset of predictions and reassign it to pairs at random. If the real count sits
# inside this null, the pairing of prediction to pair carries no information.
N_PERM = 10_000
_rng = np.random.default_rng(0)
_P, _E = h[COLS].to_numpy(), h.EffectSize.to_numpy()


def _n_agree(P):
    return int(((P < 0).all(axis=1) & (((P.mean(1) / _E) >= 0.5) & ((P.mean(1) / _E) <= 2.0))).sum())


n_real = _n_agree(_P)
null = np.array([_n_agree(_P[_rng.permutation(len(h))]) for _ in range(N_PERM)])
p_perm = max((null >= n_real).mean(), 1 / N_PERM)
print(f"panel (c): observed {n_real}, null {null.mean():.1f} +- {null.std():.1f}, P = {p_perm:.4f}")


def limits(d):
    lo = min((d.EffectSize * 100).min(), (d.lo * 100).min(), 0.0)
    hi = max((d.hi * 100).max(), 0.0)
    span = hi - lo
    return lo - 0.20 * span, hi + 0.13 * span


panels = [(d, limits(d)) for d in (agree.nsmallest(N, "EffectSize"), h.nsmallest(N, "EffectSize"))]
K = len(SERIES) + 1                                            # bars per gene, measured included
HT = 0.76 / K
OFF = [0.40 - HT * (j + 0.5) for j in range(K)]                # measured on top of each group

fig, axes = plt.subplots(1, 3, figsize=(14.6, 5.0 if PUGET_MODE else 5.6),
                         gridspec_kw={"width_ratios": [1.18, 1.18, 0.86], "wspace": 0.30})
for ax, (d, xlim), letter in zip(axes, panels, "ab"):
    d = d.iloc[::-1]
    pad = (xlim[1] - xlim[0]) * 0.014
    for i, (_, r) in enumerate(d.iterrows()):
        vals = [(r.EffectSize * 100, MEASURED, f"{r.EffectSize * 100:.0f}%")]
        vals += [(r[c] * 100, col, f"{r[c] * 100:+.1f}%") for c, (_, _, col) in zip(COLS, SERIES)]
        for off, (v, col, txt) in zip(OFF, vals):
            ax.barh(i + off, v, height=HT * 0.84, color=col, lw=0)
            inside = v < INSIDE_AT
            ax.annotate(txt, (v + pad if inside else v - pad if v < 0 else v + pad, i + off),
                        xytext=(0, -1.6), textcoords="offset points",
                        ha="left" if (inside or v >= 0) else "right", va="center",
                        fontsize=9.5, color="white" if inside else col)
    ax.axvline(0, color="#3d3c39", lw=0.9)
    ax.set_yticks(range(len(d)),
                  [f"{r.measuredGeneSymbol}\n{r.dist / 1000:.0f} kb · {SPLIT[r.split_use]}"
                   for _, r in d.iterrows()], fontsize=10.5)
    ax.set(xlim=xlim, ylim=(-0.6, len(d) - 0.4),
           xlabel="Change in expression after silencing (%)")
    ax.grid(axis="y", visible=False)
    ax.text(-0.22, 1.03, letter, transform=ax.transAxes, fontsize=15, fontweight="bold", va="top")

# ---- (c) draw the null ------------------------------------------------------------------------
c_ax = axes[2]
PCOL = SERIES[0][2] if PUGET_MODE else "#5b5a56"
edges = np.arange(null.min() - 0.5, null.max() + 1.5)
c_ax.hist(null, bins=edges, color="#cfcec9", lw=0)
c_ax.axvline(n_real, color=PCOL, lw=2.0)
ymax = c_ax.get_ylim()[1] * 1.26
c_ax.set_ylim(0, ymax)
c_ax.annotate(f"observed\n{n_real} pairs", (n_real, ymax * 0.99), color=PCOL, fontsize=10.5,
              fontweight="bold", ha="left" if n_real < np.median(null) else "right",
              va="top", xytext=(6 if n_real < np.median(null) else -6, 0),
              textcoords="offset points")
c_ax.annotate(f"$P$ = {p_perm:.2f}" if p_perm >= 0.01 else f"$P$ = {p_perm:.3f}",
              (0.04, 0.78), xycoords="axes fraction", fontsize=13, color=INK, fontweight="bold")
c_ax.annotate(f"predictions reassigned to\nrandom pairs, {N_PERM:,} draws\n"
              f"(null median {np.median(null):.0f})",
              (0.04, 0.62), xycoords="axes fraction", fontsize=9.5, color="#52514e", va="top")
c_ax.set(xlabel=f"Pairs agreeing within twofold (of {len(h)})", ylabel="Permutations")
c_ax.grid(axis="x", visible=False)
c_ax.text(-0.27, 1.03, "c", transform=c_ax.transAxes, fontsize=15, fontweight="bold", va="top")

handles = [Patch(color=MEASURED, label="Measured (CRISPRi)")]
handles += [Patch(color=c, label=n.replace("\n", " ")) for _, n, c in SERIES]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.048),
           ncol=len(handles), fontsize=11)
fig.tight_layout(rect=(0, 0.088, 1, 1), w_pad=0.8)
fig.savefig(HERE / "figures" / f"{STEM}.png", bbox_inches="tight", pad_inches=0.02)
plt.close(fig)

out = {"series": [n.replace("\n", " ") for _, n, _ in SERIES],
       "n_hits_within_2x": int(len(agree)), "n_hits": int(len(h)),
       "permutation": {"n_draws": N_PERM, "observed": n_real,
                       "null_mean": round(float(null.mean()), 1),
                       "null_sd": round(float(null.std()), 1),
                       "null_median": float(np.median(null)),
                       "null_p2.5": float(np.percentile(null, 2.5)),
                       "null_p97.5": float(np.percentile(null, 97.5)),
                       "p_value": round(float(p_perm), 4)}}
for key, (d, _) in zip(("a_agree", "b_largest_drop"), panels):
    out[key] = [dict({"gene": r.measuredGeneSymbol, "measured_pct": round(r.EffectSize * 100, 1)},
                     **{n.replace("\n", " "): round(r[f"eff_{k}"] * 100, 2) for k, n, _ in SERIES},
                     dist_kb=round(r.dist / 1000, 1), split=r.split_use)
                for _, r in d.iterrows()]
(HERE / f"{STEM}.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2)[:400])
