#!/bin/bash
# train.sh ASM NAME STEPS SEED [train2.py args...] ; add the token --full to train on ALL contigs (no held-out). Runs on the rented box.
A=$1; N=$2; ST=$3; SD=$4; shift 4; cd /root/EPIC/work
ARGS=(); FULL=0; for x in "$@"; do [ "$x" = "--full" ] && FULL=1 || ARGS+=("$x"); done
if [ $FULL = 1 ]; then VAL=""; else VAL=$(python3 -c "import json;d=json.load(open('epic/runs/holdouts.json'))['$A'];print(' '.join(d['tune']+d['report']))"); fi
python3 epic/code/train2.py --asm $A ${VAL:+--val-contigs $VAL} --steps $ST --seed $SD --out epic/runs/$N --log-every 4000 --save-every 4000 "${ARGS[@]}"
