#!/bin/bash
# Configure: export DATA_HOST=<ssh alias of the machine that holds the prepared data (epic/prep, epic/sparse)>; REPO_DIR=<path of this repo>
# setup.sh ALIAS JOBS1 JOBS2|- ASM... : prepare a fresh box (deps, code, runner scripts, holdouts, jobs), start runners, then copy data
H=$1; J1=$2; J2=$3; shift 3; D=$(dirname $(readlink -f $0))
for i in $(seq 1 10); do ssh -o ConnectTimeout=30 $H 'echo up' >/dev/null 2>&1 && break; sleep 10; done
ssh $H 'pip install -q pandas scipy scikit-learn pyarrow >/dev/null 2>&1; mkdir -p /root/EPIC/work/epic/runs /root/EPIC/work/epic/sparse /root/EPIC/job'
tar c -C ${REPO_DIR:-.} code | ssh $H 'cd /root/EPIC/work/epic && tar x'
for f in runner.sh onstart.sh train.sh; do ssh $H "cat > /root/EPIC/job/$f" < $D/$f; done
ssh $H 'cp /root/EPIC/job/train.sh /root/EPIC/vast_train.sh; chmod +x /root/EPIC/job/*.sh /root/EPIC/vast_train.sh'
ssh $H "cat > /root/EPIC/vast_jobs.txt" < $J1; [ "$J2" != "-" ] && ssh $H "cat > /root/EPIC/vast_jobs2.txt" < $J2
ssh $DATA_HOST 'cat ~/EPIC/work/epic/runs/holdouts.json' | ssh $H 'cat > /root/EPIC/work/epic/runs/holdouts.json'
ssh $H 'bash /root/EPIC/job/onstart.sh'; echo SETUP_DONE $H
for A in "$@"; do $D/xfer.sh $H $A; done; echo ALL_DATA_DONE $H
