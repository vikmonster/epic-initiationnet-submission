#!/bin/bash
# Configure: export DATA_HOST=<ssh alias of the machine that holds the prepared data (epic/prep, epic/sparse)>; REPO_DIR=<path of this repo>
# xfer.sh ALIAS ASM : copy one assembly's prepared data from $DATA_HOST to the box (resumable per file); writes DATA_OK
H=$1; A=$2; E=/root/EPIC/work/epic
ssh $H "mkdir -p $E/prep/$A $E/sparse"
FILES=$(ssh $DATA_HOST "cd ~/EPIC/work/epic && ls prep/$A/* | grep -v gpos_train.npy; ls sparse/$A.* 2>/dev/null")
for f in $FILES; do
  SZ=$(ssh $DATA_HOST "stat -c%s ~/EPIC/work/epic/$f"); have=$(ssh $H "stat -c%s $E/$f 2>/dev/null || echo 0")
  [ "$have" = "$SZ" ] && continue
  for try in 1 2 3 4 5; do ssh $DATA_HOST "cat ~/EPIC/work/epic/$f" | ssh $H "cat > $E/$f.part && mv $E/$f.part $E/$f"; [ "$(ssh $H "stat -c%s $E/$f 2>/dev/null || echo 0")" = "$SZ" ] && break; done
done
ok=0; for try in 1 2 3 4 5 6; do
  ssh $H "gzip -t $E/sparse/$A.cs_train.tsv.gz && test -s $E/prep/$A/seq.u8 && test -s $E/prep/$A/wl_train.npz && touch $E/prep/$A/DATA_OK" && { ok=1; break; }; sleep 20; done
[ $ok = 1 ] && echo XFER_DONE $H $A || echo XFER_FAILED $H $A
