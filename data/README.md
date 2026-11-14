# Data layout

This repository does **not** ship feature arrays. Point `configs/paths.yaml` at an external feature store:

```text
feature_store/
  human/
    meta.parquet
    C.npy          # ChromBERT region embeddings [N, 768]
    H_row.npy      # HiCFoundation TSS-row tokens [N, 15, 1024]
    H_center.npy   # center token [N, 1024]
    E.npy          # MIX-HIC epigenomic embeddings [N, 1024]
    manifest.json
  mouse/
    (same files)
```

`orthologs/orthologs_human_mouse_one2one.tsv` is included for cross-species folds (E07/E08).

To rebuild the store from raw ChromBERT / HiCFoundation / MIX-HIC extracts, fill `feature_sources` in `paths.yaml` and run:

```bash
python scripts/build_feature_store.py --species both
```
