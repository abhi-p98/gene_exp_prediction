# Feature extraction

Builds the **feature store** consumed by `ge_gates/` training:

```text
labels / epigenome / mixhic / chrombert / hicfoundation [/ mouse] → assemble → feature_store/
```

Vendored scripts come from `gene_exp` (see `_upstream/PROVENANCE.md`). Paths are config-driven via `configs/paths.yaml`.

## Dependencies

Install train deps plus extraction extras:

```bash
pip install -r requirements.txt
pip install -r requirements-extraction.txt
```

You also need **foundation tool checkouts** (not shipped in git). See
[`foundation_tools/README.md`](../foundation_tools/README.md) and the full
clone guide [`docs/CLONE_AND_RUN.md`](../docs/CLONE_AND_RUN.md).

```text
foundation_tools/
  ChromBERT/                         # package code + data/hg38_1kb assets
  HiCFoundation/                     # package code + checkpoints/
  MIX-HIC/loop_detection/            # package code + checkpoints/pretrain/
```

Point `extraction.foundation_tools` at that directory. On this cluster you may
symlink or copy from `gene_exp/foundation_tools` if already populated.

## Configure

```bash
cp configs/paths.example.yaml configs/paths.yaml
# fill extraction.* : work_dir, foundation_tools, hic_files, tracks, tpm tables, …
```

## Run stages

```bash
# list stages
python scripts/extract_features.py --list-stages

# recommended order for a new human panel
python scripts/extract_features.py --stage labels
python scripts/extract_features.py --stage epigenome
python scripts/extract_features.py --stage mixhic
python scripts/extract_features.py --stage chrombert
python scripts/extract_features.py --stage hicfoundation
python scripts/extract_features.py --stage assemble -- --species human

# mouse extras (optional)
python scripts/extract_features.py --stage mouse
python scripts/extract_features.py --stage assemble -- --species both
```

If you **already have** intermediate NPZ/HDF5/parquet artifacts, you can skip branch stages and only run `assemble` after setting `feature_sources` (or relying on `extraction.work_dir` defaults).

## Outputs

| Stage | Typical outputs under `extraction.work_dir` |
|-------|-----------------------------------------------|
| labels | `mixhic/E1_targets/` |
| epigenome | `mixhic/e0_cache/` |
| mixhic | `mixhic/E2_embeddings/`, `mixhic/E3A_dataset/` |
| chrombert | `chrombert/cohort/`, `chrombert/cache/chrombert_region_emb.hdf5` |
| hicfoundation | `hicfoundation/E4A/`, `hicfoundation/phase1_tss_row/…/phase1_nxt.npz` |
| mouse | `mouse/…` |
| assemble | `feature_store/{human,mouse}/` (path from `feature_store:`) |

## Notes

- Stage scripts are the verified originals with path headers adapted for this package.
- Foundation model code (ChromBERT / HiCFoundation / MIX-HIC packages) remains external under `foundation_tools`.
- Do not edit `gene_exp`; this tree is self-contained aside from those foundation checkouts and your raw data.
