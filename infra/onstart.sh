#!/bin/bash
# idempotent: (re)start one runner per jobs file (vast_jobs.txt, vast_jobs2.txt) in tmux; called on every boot and once manually
command -v tmux >/dev/null || (apt-get update -qq && apt-get install -y -qq tmux) >/dev/null 2>&1
for i in "" 2; do
  F=/root/EPIC/vast_jobs$i.txt; [ -f $F ] || continue
  tmux has-session -t r$i 2>/dev/null || tmux new -d -s r$i "bash /root/EPIC/job/runner.sh $F"
done
