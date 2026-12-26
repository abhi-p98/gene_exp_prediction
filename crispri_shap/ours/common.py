"""Shared paths/constants for the 3-cell build on the AUTHOR'S TSS.

WHY THIS EXISTS
Putting our models at their best through the CRISPRi test needs two things at once: the author's
TSS manifest and all three biosamples. An earlier build had the three biosamples on a gene-level
TSS of 19,042 genes; another fixed the TSS but trained on K562 alone. This one has both.

THE GENE LIST COMES FROM THE K562 BUILD, UNCHANGED
We reuse <GE_WORK>/k562_v3/genes.parquet verbatim (19,913 genes) rather than rebuilding it.
All three RNA-seq tables are the same GENCODE annotation and cover 100% of that cohort, so nothing
is gained by re-deriving it, and keeping it identical means the K562 rows -- and therefore the
CRISPRi pair set -- line up with the v3 run gene for gene.

WHAT IS REUSED FROM THE K562 BUILD (not recomputed)
  C (base ChromBERT)  cell-independent by design, so the same array serves all three cells.
  K562 H              same Hi-C file, same loci.
  K562 epi windows    same bigWigs, same TSS.
Only GM12878 and IMR90 need new Hi-C tokens and epigenome windows.

Run every step with GE_GATES_PATHS=configs/paths.three_cell_v3.yaml, which keeps this build's
work dir and outputs separate from any earlier one.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]      # repo root
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _torch_six_shim() -> None:
    """timm 0.3.2 (pinned for HiCFoundation) imports a module newer PyTorch deleted."""
    import collections.abc
    import types

    if "torch._six" not in sys.modules:
        six = types.ModuleType("torch._six")
        six.container_abcs = collections.abc
        six.string_classes = (str, bytes)
        six.int_classes = int
        sys.modules["torch._six"] = six


_torch_six_shim()

# ------------------------------------------------------------------ external data
# Three inputs live outside the repo because they are large. Each has an environment
# override so nothing below has to be edited. See crispri_shap/README.md.
#   GE_WORK            where the feature store is built        (default <repo>/extraction_work)
#   GE_OUTPUTS         where results are written                (default <repo>/outputs)
#   GE_CHROMBERT_DATA  ChromBERT cache + the three .hic files   (default ~/chrombert)
#   GE_TRACKS          one directory of ATAC/DNase bigWigs      (default: the paths below)
#   GE_CRISPR_TSV      the EPCrisprBenchmark K562 table         (default crispri_shap/data/)
HOME_DATA = Path(os.environ.get("GE_CHROMBERT_DATA", Path.home() / "chrombert"))
CB_DATA = HOME_DATA / ".cache" / "chrombert" / "data"

# extraction_work holds hundreds of GB, so it normally lives outside the clone. GE_WORK moves it.
WORK_ROOT = Path(os.environ.get("GE_WORK", ROOT / "extraction_work"))

V3 = WORK_ROOT / "k562_v3"                         # the K562 build we inherit from
OLD3 = WORK_ROOT / "three_cell"                    # old-TSS 3-cell run: tracks only, never its features

WORK = WORK_ROOT / "three_cell_v3"
FEAT = WORK / "features"                           # per-cell subdirs
STORE = WORK / "feature_store"
GENES = V3 / "genes.parquet"                       # v3 cohort, reused as-is (see module docstring)
RESULTS = Path(os.environ.get("GE_OUTPUTS", ROOT / "outputs")) / "three_cell_v3"

CELLS = ["GM12878", "K562", "IMR90"]               # store row order; matches E01_human_chrom_rebuilt
CRISPR_CELL = "K562"                               # the only cell the CRISPRi benchmark covers

# One ATAC and one DNase bigWig per cell, named hg38_<CELL>_<assay>_RPGC.bigWig.
# GE_TRACKS puts all six in one directory; the defaults are where this build read them.
_TRACK_DIR = {
    "GM12878": OLD3 / "GM12878" / "tracks",
    "K562": Path("/home/greyson/gene_exp_prediction_0/extraction_work/k562/tracks"),
    "IMR90": OLD3 / "IMR90" / "tracks",
}
if os.environ.get("GE_TRACKS"):
    _TRACK_DIR = {c: Path(os.environ["GE_TRACKS"]) for c in _TRACK_DIR}
TRACKS = {c: (d / f"hg38_{c}_atac_RPGC.bigWig", d / f"hg38_{c}_dnase_RPGC.bigWig")
          for c, d in _TRACK_DIR.items()}
HIC = {c: HOME_DATA / f"hg38_{c.lower()}.hic" for c in CELLS}

# The CRISPRi benchmark is K562-only, so the silencing code (copied from k562_crispr_v3) reads these
# two scalars. They are the same bigWigs the v3 run used, so old-vs-new comparisons are not
# confounded by the bamCoverage reconstruction.
ATAC_BW, DNASE_BW = TRACKS[CRISPR_CELL]
RNA = {c: HOME_DATA / f"hg38_{c.lower()}.tsv" for c in CELLS}

CRISPR_TSV = Path(os.environ.get(
    "GE_CRISPR_TSV",
    ROOT / "crispri_shap" / "data" / "EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv"))
REGION_BED = CB_DATA / "config" / "hg38_6k_1kb_region.bed"

EXP, FOLD = "E01_human_chrom_rebuilt", "all"
ENCODER_ID = "human_all3_trainChrom"               # refit on v3 inputs, under three_cell_v3/es_checkpoints
ACCESS_ID = "access_human_all3"                    # refit on v3 inputs, under three_cell_v3/access_adapters
CHROMS = [f"chr{i}" for i in range(1, 23)] + ["chrX"]

# MIX-HIC epigenomic window (identical to extraction/mixhic/preprocessing/run_e0_build.py)
RES = 5000
WIDTH = 25
ARM_BP = 2 * WIDTH * RES          # 250 kb
N_BINS_ARM = ARM_BP // 100        # 2500 x 100 bp


def tss_window(tss: int) -> tuple[int, int, int]:
    b = int(tss) // RES
    return b, (b - WIDTH) * RES, (b + WIDTH) * RES


def feat_dir(cell: str) -> Path:
    d = FEAT / cell
    d.mkdir(parents=True, exist_ok=True)
    return d
