"""Figure: in-silico CRISPRi, our three 3-cell gate models vs the released Puget-Enformer.

(a) change in expression on the 306 measured hits, against the lab's own measurement;
    each model is compared with the measurement by a paired Wilcoxon signed-rank test
(b) direction of the predicted change, against 50%, by an exact binomial test

Both sides remove only the element's own signal and keep the Hi-C contact map
(Puget = `seq`; ours = ATAC/DNase zeroed, H untouched).
"""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy.stats import binomtest, wilcoxon

from style import ARCH, GRID, INK, MEASURED, MUTED, PUGET, rc

HERE = Path(__file__).resolve().parent
plt.rcParams.update(rc(12.0))

TOP, BOT = 35.0, -62.0                       # points beyond these sit at the limit; counted in the caption

x = pd.read_csv(HERE / "pairs_shared.tsv", sep="\t")
h = x[x.Regulated]

M = ([("Measured\n(CRISPRi)", "EffectSize", MEASURED)]
     + [(n, f"eff_{k}", c) for k, n, c in ARCH]
     + [(PUGET[1], f"eff_{PUGET[0]}", PUGET[2])])
MODELS = M[1:]


fig, (a, b) = plt.subplots(1, 2, figsize=(11.2, 4.7),
                           gridspec_kw={"width_ratios": [1.32, 1], "wspace": 0.355})

# (a) change in expression on the real hits ----------------------------------
rng = np.random.default_rng(0)
for i, (lab, col, c) in enumerate(M):
    v = (h[col] * 100).to_numpy()
    bp = a.boxplot(v, positions=[i], widths=0.5, showfliers=False, medianprops=dict(color=c, lw=2.2),
                   boxprops=dict(color=c, lw=1.0), whiskerprops=dict(color=c, lw=0.9),
                   capprops=dict(color=c, lw=0.9))
    a.scatter(np.full(len(v), i) + rng.normal(0, 0.075, len(v)), np.clip(v, BOT, TOP),
              s=5, color=c, alpha=0.3, lw=0)
    cap = max(cp.get_ydata()[0] for cp in bp["caps"])
    a.annotate(f"{np.median(v):.1f}%", (i, cap + 2.4), color=c, fontsize=11.5, ha="center",
               va="bottom", fontweight="bold")
a.axhline(0, color=MUTED, lw=0.9, ls="--")


def _sci(p):                                   # 2.2e-43 -> 2x10^-43, for a label
    if p == 0:
        return r"$P < 10^{-300}$"
    e = int(np.floor(np.log10(p)))
    m = round(p / 10 ** e)
    if m == 10:                                # 9.7e-6 rounds to 10e-6; renormalise to 1e-5
        m, e = 1, e + 1
    return rf"$P = {m}\times10^{{{e}}}$"


wil = {}                                       # each model vs the measurement, on the same pairs
for i, (lab, col, c) in enumerate(M):
    if col == "EffectSize":
        a.annotate("reference", (i, BOT - 2.2), ha="center", va="top", fontsize=9.5, color=MUTED)
        continue
    wil[lab] = float(wilcoxon(h[col], h.EffectSize).pvalue)
    a.annotate(_sci(wil[lab]), (i, BOT - 2.2), ha="center", va="top", fontsize=9.5, color=c)
a.set_xticks(range(len(M)), [m[0] for m in M], fontsize=11.5)
a.set(xlim=(-0.55, len(M) - 0.35), ylim=(BOT - 10, TOP + 5), ylabel="Change in expression (%)")
a.grid(axis="x", visible=False)
a.text(-0.125, 1.02, "a", transform=a.transAxes, fontsize=15, fontweight="bold", va="top")

# (b) which way does expression move, on the real hits ------------------------
UP = "#dcd8d1"
binom = {}
for y, (lab, col, c) in enumerate(M):
    yy = len(M) - 1 - y                                         # lab on top, Puget at the bottom
    k = int((h[col] < 0).sum())
    down = 100 * k / len(h)
    b.barh(yy, down, height=0.55, color=c, alpha=0.92, lw=0)
    b.barh(yy, 100 - down, left=down, height=0.55, color=UP, lw=0)
    b.annotate(f"{down:.0f}% down", (down / 2, yy), ha="center", va="center", fontsize=11.5,
               fontweight="bold", color="white")
    if down < 99:
        b.annotate(f"{100 - down:.0f}% up", (down + (100 - down) / 2, yy), ha="center", va="center",
                   fontsize=11.5, fontweight="bold", color="#52514e")
    if col == "EffectSize":
        continue
    bt = binomtest(k, len(h), 0.5)                               # two-sided, against 50%
    ci = bt.proportion_ci(0.95, method="exact")
    binom[lab] = {"k": k, "pct": round(down, 1), "ci95": [round(ci.low * 100, 1),
                  round(ci.high * 100, 1)], "p_two_sided": float(bt.pvalue)}
    b.errorbar(down, yy - 0.40, xerr=[[down - ci.low * 100], [ci.high * 100 - down]],
               fmt="none", ecolor=c, elinewidth=1.3, capsize=3.0, capthick=1.3)
    b.annotate(_sci(bt.pvalue), (ci.high * 100 + 1.5, yy - 0.40), ha="left", va="center",
               fontsize=10, color=c)
b.axvline(50, color=INK, lw=1.2, ls="--")
b.annotate("coin flip (50%)", (49, len(M) - 0.28), fontsize=10.5, color=INK, va="top", ha="right")
b.set_yticks(range(len(M)), [m[0].replace("\n", " ") for m in M][::-1], fontsize=11.5)
b.set(xlim=(0, 100), ylim=(-0.72, len(M) - 0.28), xlabel="Share of the 306 regulatory pairs (%)")
b.grid(axis="y", visible=False)
b.text(-0.26, 1.02, "b", transform=b.transAxes, fontsize=15, fontweight="bold", va="top")

n_off = int(sum(((h[c] * 100) > TOP).sum() for _, c, _ in MODELS))
n_bot = int(sum(((h[c] * 100) < BOT).sum() for _, c, _ in M))
print(f"off-scale: {n_off} model points above +{TOP:.0f}% of {len(h) * len(MODELS)}; "
      f"{n_bot} points below {BOT:.0f}% of {len(h) * len(M)} (mostly measured)")
fig.tight_layout(w_pad=0.6)
fig.savefig(HERE / "figures" / "expression_change.png", bbox_inches="tight", pad_inches=0.02)
plt.close(fig)

out = {"n_hits": int(len(h)), "n_pairs": int(len(x))}
lab_med = float(h.EffectSize.median() * 100)
for lab, col, _ in M:
    d = {"median_pct_on_hits": round(float(h[col].median() * 100), 2),
         "median_pct_on_nonhits": round(float(x[~x.Regulated][col].median() * 100), 2),
         "pct_of_hits_predicted_down": round(float((h[col] < 0).mean() * 100), 1)}
    if col != "EffectSize":
        d["fold_too_small"] = round(lab_med / float(h[col].median() * 100), 1)
        d["wilcoxon_vs_measured_p"] = wil[lab]
        d["direction_binomial_vs_50pct"] = binom[lab]
    out[lab.replace("\n", " ")] = d
(HERE / "expression_change.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
