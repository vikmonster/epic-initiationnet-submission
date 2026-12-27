#!/bin/bash
# prep_species.sh ASM : epic/ layout + sparse pooled targets + uint8 genome (+ suspect file if curated)
set -eu; A=$1; W=~/EPIC/work; mkdir -p $W/epic/unpacked $W/epic/sparse $W/epic/prep $W/epic/runs; cd $W
PY=$([ -x ~/EPIC/env/bin/python ] && echo ~/EPIC/env/bin/python || echo ~/EPIC/venv/bin/python)
SRC=$(ls -d ~/EPIC/extracted/$A/$A ~/EPIC/data/$A/$A 2>/dev/null | head -1)
[ -e epic/code ] || ln -s ~/EPIC/solution_code/code epic/code
[ -e epic/unpacked/$A ] || ln -s $SRC epic/unpacked/$A
if [ ! -s epic/sparse/$A.cs_train.tsv.gz ]; then
  zcat epic/unpacked/$A/for_participants/csRNA-train.txt.gz | awk 'BEGIN{OFS="\t"} $1!="0"{print NR-1,$1}' | gzip -1 > epic/sparse/$A.cs_train.tsv.gz
fi
[ -s epic/prep/$A/seq.u8 ] || $PY epic/code/prep_genome.py $A
[ -f ~/EPIC/curation/$A.suspect_tidx.npy ] && cp ~/EPIC/curation/$A.suspect_tidx.npy epic/sparse/$A.suspect_tidx.npy
echo PREP_OK $A nz=$(zcat epic/sparse/$A.cs_train.tsv.gz | wc -l)
