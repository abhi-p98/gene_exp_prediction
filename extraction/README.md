# Feature extraction

Builds the **feature store** and **overlays** consumed by `ge_gates/`:

```text
labels → epigenome → chrombert → hicfoundation → mouse → assemble
  → es_pretrain → mixhic → access
```

Prefer `python scripts/run_pipeline.py` (see `docs/HOW_TO_RUN.md`).

## Dependencies

```bash
pip install -r requirements.txt
pip install -r requirements-extraction.txt
```

ChromBERT stages additionally need **`flash-attn`** in that Python env (see `docs/HOW_TO_RUN.md`).  
Foundation checkouts: [`foundation_tools/README.md`](../foundation_tools/README.md).

```text
foundation_tools/
  ChromBERT/              # pretrained ChromBERT
  HiCFoundation/          # pretrained HiCFoundation
  MIX-HIC/loop_detection/ # package code for E-S pretrain map branch

Trained from your data (not lab releases):
  es_checkpoints/{encoder_id}/best.pt      # stage es_pretrain
  access_adapters/{id}/access_adapter_best.pt  # stage access
```

Official MIX-HIC NeurIPS weights are **not** loaded into E-S pretrain.

## Run

```bash
python scripts/extract_features.py --list-stages
python scripts/run_pipeline.py
# or:
python scripts/extract_features.py --stage es_pretrain   # GPU, long
python scripts/extract_features.py --stage mixhic
python scripts/extract_features.py --stage access
```

| Stage | Output |
|-------|--------|
| epigenome | E0 cache |
| assemble | `feature_store/{species}/` (base C, H, meta) |
| es_pretrain | `es_checkpoints/{encoder_id}/best.pt` |
| mixhic | `feature_overlays/es_E/...` |
| access | AccessAdapter ckpts + `feature_overlays/access_C/...` |

## Feature contracts

- **C (store):** base ChromBERT, 768-d  
- **C (overlay):** AccessAdapter, biosample-specific; E07/E08 source-anchor orthologs  
- **E (overlay):** E-S `batch_first`, 1024-d; 7 encoders → 9 folds  
- **H:** HiCFoundation TSS-row (unchanged)
