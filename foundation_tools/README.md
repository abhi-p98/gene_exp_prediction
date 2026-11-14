# Foundation tools (code + weights)

Someone who **clones this repo** must populate this directory before running extraction on their own data.

Weights and third-party packages are **not** in git. Empty folders are placeholders.

## Target layout

```text
foundation_tools/
  ChromBERT/                              # ChromBERT Python package (clone / install here)
    data/hg38_1kb/
      hg38_6k_1kb.hdf5
      checkpoint/hg38_6k_1kb_pretrain.ckpt
      config/hg38_6k_mask_matrix.tsv
  HiCFoundation/                          # HiCFoundation package code
    checkpoints/
      hicfoundation_pretrain.pth.tar
  MIX-HIC/
    loop_detection/                       # MIX-HIC loop_detection package code
      checkpoints/pretrain/
        pretrain_dim256.pt
```

`configs/paths.yaml` should keep:

```yaml
extraction:
  foundation_tools: foundation_tools
```

No other path changes are needed **if** filenames match above.

## What to download

| Component | What to place | Known source |
|-----------|---------------|--------------|
| **HiCFoundation weights** | `HiCFoundation/checkpoints/hicfoundation_pretrain.pth.tar` | https://huggingface.co/wang3702/hicfoundation_models/resolve/main/hicfoundation_pretrain.pth.tar |
| **HiCFoundation code** | rest of `HiCFoundation/` (package used by extraction) | official HiCFoundation repo / your lab mirror |
| **MIX-HIC weights** | `MIX-HIC/loop_detection/checkpoints/pretrain/pretrain_dim256.pt` | MIX-HIC release / lab mirror |
| **MIX-HIC code** | full `MIX-HIC/loop_detection/` tree | official MIX-HIC repo / lab mirror |
| **ChromBERT code** | installable `ChromBERT/` package | ChromBERT repo (TongjiZhanglab / lab mirror) |
| **ChromBERT genome + ckpt** | files under `ChromBERT/data/hg38_1kb/` | Hugging Face dataset `TongjiZhanglab/chrombert` (hg38 1kb assets) |

For **mouse**, also fetch mm10 ChromBERT assets (see `extraction/mouse/download_chrombert_mm10.py`).

## Check before extracting

```bash
python scripts/verify_setup.py --check-extraction
```

This must **PASS** package-code markers (not just empty dirs) and checkpoint/
genome files. A FAIL here means extraction will break for a fresh clone.

On a machine that already has a populated tree (e.g. lab `gene_exp/foundation_tools`),
you can copy or symlink into this directory instead of re-downloading.

## Overrides

If you store files elsewhere, set explicit paths in `configs/paths.yaml`:

```yaml
extraction:
  chrombert:
    src: /other/ChromBERT
    data_dir: /other/hg38_1kb
    checkpoint: /other/hg38_6k_1kb_pretrain.ckpt
    hdf5: /other/hg38_6k_1kb.hdf5
    mask_tsv: /other/hg38_6k_mask_matrix.tsv
  hicfoundation:
    checkpoint: /other/hicfoundation_pretrain.pth.tar
  mixhic:
    loop_detection: /other/MIX-HIC/loop_detection
    checkpoint: /other/pretrain_dim256.pt
```
