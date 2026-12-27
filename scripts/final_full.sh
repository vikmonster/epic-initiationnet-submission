#!/bin/bash
# final_species.sh ASM TAG RUN1 RUN2 ... : build a submission file for one species from an ensemble of epic/runs/RUN*/ckpt.pt
#  FULL-DATA VARIANT: no held-out eval (the members saw every contig); alpha fixed (ALPHA_FIXED, default .7).
#  (original steps) 1) streaming ensemble eval (eval_stream, joint alpha rule) on held-out train contigs -> picks alpha (tune contigs) and reports held-out AUPRC/Spearman (appended to species_eval.jsonl as final_<TAG>)
#  2) predict the whole TEST template with every member (cached as .npy)  3) average log-rates, rank^-alpha, 5-decimal text (make_submission2)
#  4) official validate.   Output: ~/EPIC/work/epic/final/<ASM>_<TAG>.txt.gz  (+ summary.jsonl)
set -eu -o pipefail; A=$1; TAG=$2; shift 2; cd ~/EPIC/work
PY=$([ -x ~/EPIC/env/bin/python ] && echo ~/EPIC/env/bin/python || ([ -x ~/EPIC/venv/bin/python ] && echo ~/EPIC/venv/bin/python || echo python3)); S=~/EPIC/EPIC_scoring
mkdir -p epic/final/preds/$A; OUT=epic/final/${A}_$TAG.txt.gz
ALPHA=${ALPHA_FIXED:-0.7}   # full-data models: no held-out contigs to tune on, alpha fixed (cap .7)
echo "alpha=$ALPHA"; PREDS=""
for r in "$@"; do
  P=epic/final/preds/$A/$r.npy
  [ -f $P ] || $PY epic/code/predict.py --ckpt epic/runs/$r/ckpt.pt --asm $A --sub test --length ${PRED_LEN:-8192} --crop ${PRED_CROP:-512} --batch ${PRED_BATCH:-16} --out $P
  PREDS="$PREDS $P"
done
$PY epic/code/make_submission2.py --pred $PREDS --asm $A --alpha $ALPHA --out $OUT --metrics ~/EPIC/data/genome_metrics.json --summary epic/final/summary.jsonl ${MS_EXTRA:-}
LEN=$($PY -c "import json;print(json.load(open('$HOME/EPIC/data/genome_metrics.json'))['assemblies']['$A']['template']['test']['length'])")
echo "== official validate (expects ok):"; bash $S/validate $LEN $OUT
ls -la $OUT
