# The Puget side

Our scripts for running Puget through the same CRISPRi and SHAP tests. **The Puget repository
itself is not vendored here.** It is someone else's code with its own licence, and its data
release is several gigabytes.

## Building the workspace

Everything these scripts read and write sits under one directory, `$PUGET_WORK`
(default `~/puget_validation`):

```
$PUGET_WORK/
  Puget/      the clone, plus its own data/ unpacked from Puget_data.zip
  envs/       three conda envs built from the repo's own ymls:
                Puget (the model), enformer-pytorch, alphagenome-pytorch (the encoders)
  results/    jobs, embeddings, Hi-C windows, predictions
  logs/       one log per step
```

```sh
export PUGET_WORK=~/puget_validation
mkdir -p "$PUGET_WORK" && cd "$PUGET_WORK"
git clone https://github.com/Noble-Lab/Puget.git
git -C Puget checkout ebf1001          # the commit this comparison used
```

Then unpack `Puget_data.zip` into `Puget/data/` (check its md5) and build the three environments
from the ymls in the clone. **Nothing inside `Puget/` is modified** — the scripts here read it and
write only to `results/`.

## The steps

`run_puget.sh` chains all four. Each is resumable.

| Script | What it does |
|---|---|
| `v1_jobs.py` | Picks the element-gene pairs Puget can score: gene in Puget's gene table, element inside the 196,608 bp window, and Puget's gene start within 5 kb of the benchmark's. Writes one job per prediction. |
| `v2_embed.py` | Runs the frozen Enformer encoder. For a silenced element the bases become `N` (an all-zero one-hot) **before** the reverse-complement step, so minus-strand genes are handled correctly. |
| `v3_hic.sh` | Builds the observed/expected Hi-C windows from K562 `ENCFF621AIY`, using Puget's own converters. This is Puget's K562 Hi-C file, not the one our models read. |
| `v4_predict.py` | The normal run, the CRISPRi run, and exact Shapley values. |

## Choices worth knowing

**Enformer only.** Puget releases three DNA encoders. AlphaGenome and Borzoi are deliberately out
of this comparison. `v1_jobs.py` still writes an AlphaGenome job table because the two share a
gene manifest; nothing downstream uses it. Set `PUGET_MODELS="alphagenome enformer"` before
`v3_hic.sh` if you want both.

**The released checkpoint is used as published**, with no retraining. K562 is a held-out
biosample for Puget.

**Perturb-seq is not run.** It knocks out a transcription factor, and Puget has no
transcription-factor input to knock out — it reads DNA sequence and Hi-C only.

## Silencing

Nothing on disk is edited. For each pair the element's own bins are blanked in a copy of the
input, and the copy is re-embedded. The contact map is left alone, because dCas9-KRAB closes
chromatin rather than refolding the locus.
