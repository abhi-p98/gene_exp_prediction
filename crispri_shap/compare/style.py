"""Manuscript naming and colours.

Names follow the FuseXP notation used in the Methods section; colours follow Naming_gene_exp.docx.
  FuseXP_CM      latent fusion, M updates C            (code name GES_SCALAR_C_E)
  FuseXP_CM^H    output correction, H corrects C+M     (code name SG_CE_H)
  FuseXP_HM^C    output correction, C corrects H+M     (code name SG_HE_C)
"""
MEASURED = "#2b2a28"                       # the assay itself; no colour is assigned to it
ARCH = [                                   # (tsv column stem, manuscript name, colour)
    ("GES_SCALAR_C_E", r"$\mathrm{FuseXP}_{CM}$",     "#0072B2"),
    ("SG_CE_H",        r"$\mathrm{FuseXP}_{CM}^{H}$", "#009E73"),
    ("SG_HE_C",        r"$\mathrm{FuseXP}_{HM}^{C}$", "#D55E00"),
]
PUGET = ("rel_seq", "Puget", "#909090")


# --- shared look: Times New Roman (Nimbus Roman is the metric-identical clone installed here),
# --- larger type, tight panels. Scripts call rc() and pass it to plt.rcParams.update().
SERIF = ["Times New Roman", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"]
INK, MUTED, GRID = "#0b0b0b", "#8a8984", "#d9d8d3"


def rc(base: float = 12.0) -> dict:
    return {
        "figure.dpi": 200, "savefig.dpi": 200, "figure.facecolor": "white",
        "font.family": "serif", "font.serif": SERIF, "mathtext.fontset": "stix",
        "font.size": base, "axes.labelsize": base, "axes.titlesize": base + 0.5,
        "xtick.labelsize": base - 0.5, "ytick.labelsize": base - 0.5,
        "legend.fontsize": base - 0.5,
        "axes.edgecolor": "#3d3c39", "axes.linewidth": 0.8, "axes.labelcolor": INK,
        "xtick.color": "#3d3c39", "ytick.color": "#3d3c39",
        "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "xtick.major.pad": 2.5, "ytick.major.pad": 2.5,
        "axes.labelpad": 3.0, "axes.titlepad": 4.0,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False,
    }
