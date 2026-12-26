# CRISPRi and SHAP: FuseXP against Puget

Code to run the in-silico CRISPRi test, the SHAP attribution, and the figures that go with them.

Two models are put through the same test on K562. **FuseXP** is ours, trained on GM12878, K562
and IMR90. **Puget** (Noble-Lab) is used as released. Both are tested by silencing a candidate
regulatory element in the model's input and measuring how far the predicted expression moves.

## What it produces

| Output | Written by |
|---|---|
| `outputs/three_cell_v3/perturbation_pairs_seedmean.tsv` | `ours/u8_crispri.py` |
| `outputs/three_cell_v3/shap_*.json` | `ours/u13_shap.py` |
| `outputs/three_cell_v3/figures/FuseXP_shap.png` | `ours/u14_shap_figures.py` |
| `$PUGET_WORK/results/crispri_enformer.tsv` | `puget/v4_predict.py` |
| `compare/pairs_shared.tsv` | `compare/build_pairs.py` |
| `compare/figures/expression_change.png` | `compare/expression_change.py` |
| `compare/figures/gene_examples.png` | `compare/gene_examples.py` |

Each figure script also writes a `.json` beside itself holding the numbers that figure reports.
Those are generated output and are not committed.

## How the pieces fit together

```
ours/     feature store -> 3 FuseXP variants x 20 seeds -> CRISPRi + SHAP   ->  perturbation_pairs_seedmean.tsv
puget/    pairs -> frozen Enformer embeddings -> Hi-C windows -> predict    ->  crispri_enformer.tsv
                                                                                       |
compare/  build_pairs.py keeps the pairs BOTH sides scored ------------------->  pairs_shared.tsv
                                                                                       |
          expression_change.py, gene_examples.py -------------------------->  the figures
```

Our side and Puget's run independently and in either order. The join needs both.

## Running it

**1. Our side.** Builds the store, trains, then tests. Roughly 3 hours, most of it the E-S encoder.
Needs a GPU. Steps whose output already exists are skipped, so re-running is cheap.

```sh
export GE_WORK=/path/to/extraction_work        # hundreds of GB; keep it outside the clone
export GE_OUTPUTS=/path/to/outputs
bash crispri_shap/run_ours.sh
```

**2. Puget's side.** Needs the separate workspace described in `puget/README.md`.

```sh
export PUGET_WORK=/path/to/puget_validation
bash crispri_shap/puget/run_puget.sh
```

**3. Join and plot.**

```sh
python crispri_shap/compare/build_pairs.py
python crispri_shap/compare/expression_change.py
python crispri_shap/compare/gene_examples.py          # add `puget` for the Puget-only version
```

## Data you must supply

Five inputs are too large or not ours to redistribute. Each has an environment override, so no
file in this folder needs editing.

| Variable | What | Default |
|---|---|---|
| `GE_WORK` | where the feature store is built | `<repo>/extraction_work` |
| `GE_OUTPUTS` | where results are written | `<repo>/outputs` |
| `GE_CHROMBERT_DATA` | ChromBERT cache, the three `.hic` files, the three ENCODE TPM tables | `~/chrombert` |
| `GE_TRACKS` | one directory of six bigWigs, `hg38_<CELL>_{atac,dnase}_RPGC.bigWig` | the paths in `ours/common.py` |
| `GE_CRISPR_TSV` | the CRISPRi benchmark table | `crispri_shap/data/EPCrispr...tsv` |

**The benchmark table is not committed.** It is the Gschwind et al. EPCrispr combined training set
for K562 on GRCh38, about 4 MB. Download it from the ENCODE / Engreitz-lab release and put it at
`crispri_shap/data/EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv`.

**`configs/paths.three_cell_v3.yaml` holds absolute paths** to the Hi-C files, the bigWigs and the
TPM tables. The ENCODE accession for each is in a comment beside it. Edit those to match your
machine; everything else in that file is repo-relative.

## Layout

| Folder | What |
|---|---|
| `ours/` | our pipeline, store build through CRISPRi and SHAP |
| `puget/` | our scripts for the Puget side; the Puget clone itself is not vendored |
| `compare/` | the join and the two cross-method figures |
| `data/` | the author's TSS manifest; the benchmark table goes here too |

## Notes on the inputs and outputs

- **Do not substitute a different TSS list.** `data/human_genes_tss_hg38.csv` is the author's own
  manifest and the gene cohort is derived from it. The CRISPRi pair set depends on which TSS each
  gene gets, so changing it changes which pairs are scorable.
- **Puget's three silencing choices are one model**, not three. `build_pairs.py` uses `seq`, which
  blanks the element's DNA and leaves the contact map alone. That matches what our side does.
  `hic` and `both` also cut the element's contacts, which real CRISPRi does not do, so they are
  carried in the table for reference only.
- **Our split is by chromosome, Puget's is by gene**, so the `split` and `split_rel` columns in
  `pairs_shared.tsv` are not comparable. Each figure uses the one belonging to the method it shows.
