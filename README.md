# Gene Expression Gates

Minimal package for **gene expression prediction** with three finalized gating architectures:

| ID | Name |
|----|------|
| `GES_SCALAR_C_E` | LatentGate-Scalar (C ← E) |
| `SG_HE_C` | OutputGate (H+E ← C) |
| `SG_CE_H` | OutputGate (C+E ← H) |

Inputs are precomputed **C** (ChromBERT + AccessAdapter), **H** (HiCFoundation), and **E** (MIX-HIC E-S, `batch_first`) features. Training uses **per-architecture × experiment × fold** hyperparameters selected by HPO-3 (lowest five-seed mean chr4 validation MSE). Checkpoint selection is source-panel **chr4 validation MSE**; reported metrics use held-out final-test chromosomes.

Fold-scoped **access_C** and **es_E** overlays are required for the nine protocol folds (see `configs/feature_maps/fold_feature_map.yaml`).


## Setup

**New clone / own data (full pipeline):** see [`docs/HOW_TO_RUN.md`](docs/HOW_TO_RUN.md)  
and populate [`foundation_tools/`](foundation_tools/README.md) (public foundation code + weights).  
E-S and AccessAdapter checkpoints are **trained from your assays** (`es_pretrain` / `access`) — you do not need our lab releases.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-extraction.txt   # if running extraction

cp configs/paths.example.yaml configs/paths.yaml
# 1) put foundation code+weights under foundation_tools/
# 2) point paths.yaml at your .hic / bigWig / RNA tables
# 3) set feature_overlays + output dirs for es_checkpoints / access_adapters
python scripts/verify_setup.py --check-extraction
```

**ChromBERT** extract also needs **`flash-attn`** (not in the pip files above; match CUDA/torch).  
See [`docs/HOW_TO_RUN.md`](docs/HOW_TO_RUN.md) § Environments. No dependency on a sibling `gene_exp` checkout.

Or via environment variables:

```bash
export GE_GATES_FEATURE_STORE=/path/to/feature_store
export GE_GATES_OUTPUT_DIR=outputs
```

## Required data

Feature store layout (not included in git):

```text
feature_store/{human,mouse}/
  meta.parquet  C.npy  H_row.npy  H_center.npy  E.npy  manifest.json
```

`C.npy` in the store is **base ChromBERT**. Training substitutes fold-scoped overlays:

```text
feature_overlays/
  access_C/{experiment}__{fold}/C.npy
  es_E/{encoder_id}/{species}/E.npy
```

Cross-species orthologs ship under `data/orthologs/`. See `data/README.md`.

Optional rebuild from raw extracts:

```bash
python scripts/build_feature_store.py --species both
```

## Hyperparameters

27 locked configs (3 architectures × 9 folds):

```bash
python scripts/list_hyperparameters.py
```

Source of truth: `configs/hyperparameters/winners_27.json`.

## Verify (no training)

```bash
python scripts/verify_setup.py --device-smoke
python scripts/verify_setup.py --check-data --check-fold E01_human_chrom/all --device-smoke
```

## Training

Train one unit (architecture × experiment × fold × seed):

```bash
python scripts/train.py \
  --model GES_SCALAR_C_E \
  --experiment E01_human_chrom \
  --fold all \
  --seed 42 \
  --feature-store /path/to/feature_store \
  --output-dir outputs
```

CPU dry-run (not for production):

```bash
python scripts/train.py --model SG_HE_C --experiment E01_human_chrom --fold all --seed 42 --device cpu --allow-cpu
```

Outputs land under `outputs/runs/<model>/<experiment>/<fold>/<config_id>/seed_<seed>/`.

## Evaluation protocol

- Experiments: E01 (human seen), E03 (human LOBO), E04 (mouse seen), E06 (mouse cross-biosample), E07 (human→mouse), E08 (mouse→human)
- Validation: chr4 only (source panel)
- Final test: human chr2/9/16/17; mouse chr2/3/16
- Seeds: 20 locked seeds in `configs/global.yaml`


## Feature extraction (new datasets)

End-to-end from raw assays: [`docs/HOW_TO_RUN.md`](docs/HOW_TO_RUN.md).

```bash
pip install -r requirements-extraction.txt
# populate foundation_tools/ (code + weights); set assay paths in paths.yaml
python scripts/verify_setup.py --check-extraction
python scripts/run_pipeline.py --extract-only   # E-S + AccessAdapters + overlays
python scripts/run_pipeline.py --train-gates --model all \
  --experiment E01_human_chrom --fold all --seed 42
# or stage-by-stage:
python scripts/extract_features.py --list-stages
python scripts/extract_features.py --stage es_pretrain   # GPU, long
python scripts/extract_features.py --stage mixhic
python scripts/extract_features.py --stage access
```

Official MIX-HIC NeurIPS weights are **not** used for E-S (incompatible epi layout).

New cell-line panels: copy `configs/experiments/templates/custom_chrom.yaml`
into `configs/experiments/` and edit biosample names. Training falls back to
`E01_human_chrom/all` HPs unless you pass `--hp-from` or explicit `--lr` / etc.

Details: [`extraction/README.md`](extraction/README.md), [`foundation_tools/README.md`](foundation_tools/README.md).

## What was tested / what remains unverified

**Tested (lightweight):**
- Device/model smoke for all three architectures (`verify_setup.py --device-smoke`)
- Real-data **integration smoke** (tiny subset): preprocessing → ChromBERT → Hi-C/HiCF assets → E-S (≤2 steps) → E extract → AccessAdapter (≤2 steps) → C encode → all three gates (≤2 steps), with new checkpoints only — wiring, shapes, finiteness, chrom splits, fold overlays

**Not verified in this package release process:**
- Full ChromBERT / HiCFoundation / E-S pretraining campaigns
- Paper-quality metrics or match to prior lab campaign numbers
- Complete 9-fold × 20-seed experimental matrix

Integration smoke ≠ scientific reproduction. Full protocol: [`docs/HOW_TO_RUN.md`](docs/HOW_TO_RUN.md).

## Layout

```text
ge_gates/           # train/eval gates from feature store + overlays
extraction/         # raw/foundation → feature store (C/H/E) + overlays
foundation_tools/   # ChromBERT / HiCFoundation / MIX-HIC (populate locally)
configs/            # experiments, paths, hyperparameters, fold_feature_map
docs/               # HOW_TO_RUN.md for full pipeline with own data
scripts/            # CLI entry points (train, extract_features, …)
data/orthologs/     # cross-species table
_upstream/          # verbatim copies of verified gate sources
outputs/            # run artifacts (gitignored)
```

## License / provenance

Architecture and training code follows the locked originals under `_upstream/`. Datasets and checkpoints are external.
