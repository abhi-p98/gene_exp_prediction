# Clone → run on your own data

## What this repo provides

1. **`extraction/`** — turn Hi-C / ATAC(+DNase) / RNA into a feature store (`C`, `H`, `E`) plus fold-scoped **access_C** / **es_E** overlays  
2. **`ge_gates/`** — train/eval the three finalized gates on that store + overlays  

You supply **public foundation packages + weights** (ChromBERT, HiCFoundation, MIX-HIC **code**) and **your assays**.  


## One-time setup

```bash
git clone <this-repo>
cd gene_expression_gates

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-extraction.txt

cp configs/paths.example.yaml configs/paths.yaml
```

### Environments (important)

| Workload | Env needs |
|----------|-----------|
| Gate train / E-S pretrain / AccessAdapter / HiCFoundation | CUDA PyTorch + `requirements.txt` + `requirements-extraction.txt` (+ `hicstraw`) |
| **ChromBERT extract** (`--stage chrombert`, mouse ChromBERT) | **Same stack plus `flash-attn`** matching your CUDA/torch build |

`flash-attn` is **not** installed by `requirements-extraction.txt` (it must match torch/CUDA). Install it in a ChromBERT-capable env (or a dedicated conda env), then run ChromBERT stages there with the same `GE_GATES_PATHS` / `configs/paths.yaml`. Other stages can use an env without `flash-attn`.

```bash
# Example: check which env you are in
python scripts/verify_setup.py --check-extraction   # WARN if flash_attn missing
```

This package does **not** import or require a sibling `gene_exp` tree. Point `paths.yaml` at public foundation assets under `foundation_tools/` and at **your** assays. (`configs/paths.yaml` is gitignored; use `paths.example.yaml`.)

### 1. Foundation code + weights

Populate `foundation_tools/` as in [`foundation_tools/README.md`](../foundation_tools/README.md).

Also set in `paths.yaml`:

- `feature_store`, `feature_overlays`, `output_dir`
- `extraction.access_adapters` — **output** dir for AccessAdapter fits (created if missing)
- `extraction.mixhic.es_checkpoints` — **output** dir for E-S fits (created if missing)
- `extraction.mixhic.e0_cache` — E0 epi cache (or default under `extraction_work/`)
- Hi-C / ATAC / DNase / RNA paths under `hicfoundation.hic_files` and `mixhic.tracks` / `tpm_tables`

```bash
python scripts/verify_setup.py --check-extraction
```

### 2. Point `paths.yaml` at your assays

```yaml
feature_store: feature_store
feature_overlays: feature_overlays
output_dir: outputs
extraction:
  foundation_tools: foundation_tools
  work_dir: extraction_work
  access_adapters: extraction_work/access_adapters   # written by stage access
  hicfoundation:
    hic_files:
      CELL_A: /path/to/CELL_A.hic
      CELL_B: /path/to/CELL_B.hic
  mixhic:
    es_checkpoints: extraction_work/es_checkpoints   # written by stage es_pretrain
    e0_cache: extraction_work/mixhic/e0_cache
    tracks:
      CELL_A:
        species: human
        assembly: hg38
        atac: /path/to/CELL_A_atac.bigWig
        dnase: /path/to/CELL_A_dnase.bigWig
        genes: /path/to/genes_tss.csv
      CELL_B: { ... }
    tpm_tables:
      CELL_A: /path/to/CELL_A_tpm.tsv
      CELL_B: /path/to/CELL_B_tpm.tsv
```

Biosample keys must match across Hi-C, tracks, TPM, and experiment YAML.

### 3. Experiment config

Shipped YAMLs under `configs/experiments/` use the original panel (`GM12878`, `K562`, …).

For new cell lines:

```bash
cp configs/experiments/templates/custom_chrom.yaml \
   configs/experiments/MY_PANEL_chrom.yaml
# edit id + biosample lists
```

Protocol folds (E01–E08) assume the original 5-biosample panel and `configs/feature_maps/fold_feature_map.yaml`. For a custom panel, start with a single chrom experiment (template) and train AccessAdapter / E-S for that panel only.

## Recommended: full pipeline entry point

```bash
# All extraction stages in order (trains E-S + AccessAdapters from your data)
python scripts/run_pipeline.py --extract-only

# Extraction + train all three gated architectures for one fold/seed
python scripts/run_pipeline.py --train-gates --model all \
  --experiment E01_human_chrom --fold all --seed 42

# Gates only (store + overlays already built)
python scripts/run_pipeline.py --gates-only --train-gates --model all \
  --experiment E01_human_chrom --fold all --seed 42
```

`--model` accepts one id, a comma-separated list, or `all`  
(`GES_SCALAR_C_E`, `SG_HE_C`, `SG_CE_H`).

Stage order:

`labels → epigenome → chrombert → hicfoundation → mouse → assemble → es_pretrain → mixhic → access`

Checkpoints written by the pipeline: `es_checkpoints/*/best.pt` (`es_pretrain`),  
`access_adapters/*/access_adapter_best.pt` (`access`), gate units under `output_dir` (`--train-gates`).

### Stage-level commands (same as before)

```bash
python scripts/extract_features.py --list-stages
python scripts/extract_features.py --stage epigenome
python scripts/extract_features.py --stage es_pretrain          # trains 7 encoders (GPU, long)
python scripts/extract_features.py --stage mixhic               # write es_E overlays
python scripts/extract_features.py --stage access               # fit adapters + access_C
```

#only smoke test (not needed)

```bash
python scripts/extract_features.py --stage es_pretrain -- --all --smoke --allow-cpu
```

## Train a gate

```bash
python scripts/verify_setup.py --device-smoke --check-data
python scripts/train.py \
  --model GES_SCALAR_C_E \
  --experiment E01_human_chrom \
  --fold all \
  --seed 42
```

## Compute / data expectations

| Step | Needs | Notes |
|------|--------|------|
| ChromBERT / HiCF extract | GPU recommended | Public pretrained weights |
| `es_pretrain` | **GPU**, Hi-C + E0 | ~hours–days × 7 encoders; multimodal, epoch≥10 for best.pt |
| `access` | GPU/CPU | Fits 9 AccessAdapters on train chroms only |
| Gate train | GPU recommended | Uses locked HPs for protocol folds |

Optional KR CSR Hi-C caches (preferred for mouse paper match) go under `extraction.mixhic.sparse_hic_root`. Without them, hicstraw SCALE from your `.hic` files is used.

## Modes

| Mode | Need | Entry |
|------|------|-------|
| **A. Feature store + overlays ready** | store + overlays | `scripts/train.py` |
| **B. Raw assays** | foundation_tools + paths.yaml assays | `scripts/run_pipeline.py` |


