#!/bin/bash
# eval_stream_run.sh ASM NAME RUN1 [RUN2 ...] : streaming (constant-RAM) held-out evaluation of epic/runs/RUN*/ckpt.pt (single model or ensemble)
# works on CUDA hosts and the Mac (MPS) -> epic/runs/species_eval.jsonl. EVAL_RULE=keep|joint (default joint), EVAL_BATCH (default 8), EVAL_LEN (window, default 8192), EVAL_CROP (default 512)
set -eu; A=$1; NAME=$2; shift 2; cd ~/EPIC/work
PY=$([ -x ~/EPIC/env/bin/python ] && echo ~/EPIC/env/bin/python || ([ -x ~/EPIC/venv/bin/python ] && echo ~/EPIC/venv/bin/python || echo python3))
TUNE=$($PY -c "import json;print(' '.join(json.load(open('epic/runs/holdouts.json'))['$A']['tune']))")
REP=$($PY -c "import json;print(' '.join(json.load(open('epic/runs/holdouts.json'))['$A']['report']))")
CK=""; for r in "$@"; do CK="$CK epic/runs/$r/ckpt.pt"; done
PYTORCH_ENABLE_MPS_FALLBACK=1 $PY epic/code/eval_stream.py --ckpts $CK --asm $A --tune $TUNE --report $REP --name $NAME --out epic/runs/species_eval.jsonl --rule ${EVAL_RULE:-joint} --batch ${EVAL_BATCH:-8} --length ${EVAL_LEN:-8192} --crop ${EVAL_CROP:-512}
