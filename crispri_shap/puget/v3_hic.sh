#!/usr/bin/env bash
# Step v3: K562 O/E Hi-C windows for every gene window in the job lists, with Puget's own converters
# (hic2array_oe.py: SCALE-normalised O/E at 1 kb; extract_puget_oe_windows.py: TSS-centred windows rebinned to
# 1,024 bp, 512x512 for AlphaGenome and 192x192 for Enformer, minus-strand windows flipped).
set -euo pipefail
cd "${PUGET_WORK:-$HOME/puget_validation}"
PY=envs/Puget/bin/python
mkdir -p results/hic_oe_pkls results/bedpe
[ -s results/hic_oe_pkls/ENCFF621AIY.pkl ] || $PY Puget/data_preprocessing/hic2array_oe.py --input-hic Puget/data/hic/ENCFF621AIY.hic --output-pkl results/hic_oe_pkls/ENCFF621AIY.pkl
echo "K562 O/E conversion done"
for m in ${PUGET_MODELS:-enformer}; do
  # one bedpe row per unmasked gene window (Puget's bedpe layout), grouped by Puget's own split (the extractor needs all three)
  for sp in train valid test; do
    awk -F'\t' -v sp=$sp 'NR==1{for(i=1;i<=NF;i++)c[$i]=i; next} $c["kind"]=="base" && $c["split"]==sp{print $c["chrom"]"\t"$c["start"]"\t"$c["end"]"\t"$c["chrom"]"\t"$c["start"]"\t"$c["end"]"\t"$c["gene"]"\t0\t"$c["strand"]"\t"$c["strand"]}' results/jobs_$m.tsv > results/bedpe/genes_${m}_$sp.bedpe
  done
  W=$([ $m = alphagenome ] && echo 524288 || echo 196608)
  $PY Puget/data_preprocessing/extract_puget_oe_windows.py --hic-pkl-dir results/hic_oe_pkls --output-root results/hic_windows/$m --window-bp $W --bedpe train=results/bedpe/genes_${m}_train.bedpe --bedpe valid=results/bedpe/genes_${m}_valid.bedpe --bedpe test=results/bedpe/genes_${m}_test.bedpe
  echo "$m windows done"
done
echo HIC_DONE
