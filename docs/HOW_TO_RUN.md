# Clone → run on your own data



## What this repo provides

1. **`extraction/`** — turn Hi-C / ATAC(+DNase) / RNA into a feature store (`C`, `H`, `E`, labels)
2. **`ge_gates/`** — train/eval the three finalized gates on that store

It does **not** ship foundation model code, weights, or your raw data.

## One-time setup

```bash
git clone <this-repo>
cd gene_expression_gates

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-extraction.txt

cp configs/paths.example.yaml configs/paths.yaml
```

### 1. Foundation code + weights

Populate `foundation_tools/` exactly as described in [`foundation_tools/README.md`](../foundation_tools/README.md).

You need **both** package code **and** checkpoint/genome files. Empty placeholder folders are not enough.

Minimum check (must pass before extraction):

```bash
python scripts/verify_setup.py --check-extraction
```

### 2. Point `paths.yaml` at *your* assays

Edit `configs/paths.yaml` (gitignored; keep local absolute paths out of commits if you prefer):

```yaml
feature_store: feature_store          # output of extraction
output_dir: outputs
extraction:
  foundation_tools: foundation_tools
  work_dir: extraction_work
  hicfoundation:
    hic_files:
      CELL_A: /path/to/CELL_A.hic
      CELL_B: /path/to/CELL_B.hic
  mixhic:
    tracks:
      CELL_A:
        species: human          # or mouse
        assembly: hg38          # or mm10
        atac: /path/to/CELL_A_atac.bigWig
        dnase: /path/to/CELL_A_dnase.bigWig
        genes: /path/to/genes_tss.csv
      CELL_B: { ... }
    tpm_tables:
      CELL_A: /path/to/CELL_A_tpm.tsv
      CELL_B: /path/to/CELL_B_tpm.tsv
```

Biosample keys must be consistent across Hi-C, tracks, TPM tables, and the experiment YAML.
Every gene used must have all listed biosamples (complete panel).

### 3. Experiment config for your panel

Shipped YAMLs under `configs/experiments/` use the original biosample names (`GM12878`, `K562`, …).

For new cell lines:

```bash
cp configs/experiments/templates/custom_chrom.yaml \
   configs/experiments/MY_PANEL_chrom.yaml
# edit id + biosample lists to match paths.yaml / feature_store
```

Chromosome splits may stay as in the template (same protocol as the paper) or be changed in the YAML; training asserts final/validation chromosomes against **your** experiment file.

## Run extraction

```bash
python scripts/extract_features.py --list-stages

python scripts/extract_features.py --stage labels
python scripts/extract_features.py --stage epigenome
python scripts/extract_features.py --stage mixhic
python scripts/extract_features.py --stage chrombert
python scripts/extract_features.py --stage hicfoundation
python scripts/extract_features.py --stage assemble -- --species human
```

Result: `feature_store/human/` (and/or `mouse/`) with `C.npy`, `H_*.npy`, `E.npy`, `meta.parquet`.

## Train a gate

```bash
python scripts/verify_setup.py --device-smoke --check-data
python scripts/train.py \
  --model GES_SCALAR_C_E \
  --experiment MY_PANEL_chrom \
  --fold all \
  --seed 42
```

### Hyperparameters on new data

`configs/hyperparameters/winners_27.json` locks HPs for the **original** 9 folds only.

For a new experiment id, training automatically reuses **`E01_human_chrom/all`** HPs for that architecture (recorded as `hp_source` in the run config). Alternatives:

```bash
# borrow a specific locked winner
python scripts/train.py ... --hp-from E01_human_chrom/all

# or set HPs explicitly
python scripts/train.py ... --lr 1e-3 --weight-decay 0.0 --dropout 0.5
```

Re-tuning on the new panel is not automated in this package.

## Two supported modes

| Mode | What they need | Entry |
|------|----------------|-------|
| **A. Have a feature store already** | only `feature_store/` | `scripts/train.py` |
| **B. Have raw assays** | foundation_tools + paths.yaml assays | `scripts/extract_features.py` then train |

## Common failures

- Weights present but **package code** missing under `ChromBERT/`, `HiCFoundation/`, or `MIX-HIC/loop_detection/`
- ChromBERT missing `hdf5` / `mask_tsv` (not only the `.ckpt`)
- Biosample names in `paths.yaml` don’t match experiment YAML / `meta.parquet`
- Incomplete gene×biosample panel (assemble/alignment audits will fail)
- `verify_setup.py --check-extraction` still FAIL → do not start extraction yet

## Envs

Extraction is heavy: use a CUDA PyTorch env. On our cluster, `ge-chrombert` (C/E) and `ge-hicfoundation` (H) are typical; a single env with all deps also works if you install `requirements-extraction.txt` extras (`hicstraw`, `pyBigWig`, etc.).
