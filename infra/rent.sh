#!/bin/bash
# rent.sh : rent an on-demand box that (a) reaches 'running', (b) accepts ssh within 5 min, (c) uploads >= MINSP MB/s from here. Failing candidates are destroyed.
# env: TAG (label, default R9), MINSP (default 0.9). Result: /tmp/rent_ok_$TAG.txt = "ID IP PORT"
V=~/.venvs/vastai/bin/vastai; TAG=${TAG:-R9}
# value-ranked: highest deep-learning performance per dollar first, hard price cap (MAXDPH, default .20); torch 2.5/cu124 needs compute_cap<1200 (no Blackwell)
IDS=$($V search offers "gpu_ram>=11 cpu_ram>=24 disk_space>=60 reliability>0.98 num_gpus=1 inet_down>=300 rented=False compute_cap<1200 cpu_cores_effective>=10 total_flops>=20 dph_total<=${MAXDPH:-0.20}" --type ondemand -o 'dlperf_per_dphtotal-' --limit 14 --raw 2>/dev/null | python3 -c "
import sys,json
print(' '.join(str(o['id']) for o in json.load(sys.stdin)))")
echo "candidates: $IDS"
for O in $IDS; do
  OUT=$($V create instance $O --image pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime --disk 40 --ssh --direct --label epic-$TAG --onstart-cmd "bash /root/EPIC/job/onstart.sh" 2>&1 | tail -1)
  ID=$(echo "$OUT" | python3 -c "import sys,re; m=re.search(r\"'new_contract': (\d+)\", sys.stdin.read()); print(m.group(1) if m else '')")
  echo "offer $O -> contract $ID"
  [ -z "$ID" ] && continue
  INFO=""
  for i in $(seq 1 10); do
    INFO=$($V show instances --raw | python3 -c "
import sys,json
for x in json.load(sys.stdin):
    if x['id']==$ID and x['actual_status']=='running': print(x.get('public_ipaddr'), (x.get('ports') or {}).get('22/tcp',[{}])[0].get('HostPort'))")
    [ -n "$INFO" ] && break; sleep 10
  done
  if [ -n "$INFO" ]; then
    IP=${INFO% *}; PORT=${INFO#* }; UP=0
    for i in $(seq 1 20); do ssh -o ConnectTimeout=8 -o StrictHostKeyChecking=accept-new -o BatchMode=yes -p $PORT root@$IP 'echo ok' 2>/dev/null | grep -q ok && { UP=1; break; }; sleep 15; done
    if [ $UP = 1 ]; then
      T0=$(date +%s.%N); head -c 20000000 /dev/urandom | timeout 60 ssh -o ConnectTimeout=10 -p $PORT root@$IP 'cat > /tmp/speedtest.bin' 2>/dev/null; RC=$?; T1=$(date +%s.%N)
      SP=$(python3 -c "print(round(20/max($T1-$T0,0.01),2))")
      echo "contract $ID $IP:$PORT upload rc=$RC speed=${SP} MB/s"
      if [ $RC = 0 ] && python3 -c "import sys; sys.exit(0 if $SP>=${MINSP:-0.9} else 1)"; then echo "$ID $IP $PORT" > /tmp/rent_ok_$TAG.txt; echo "RENTED_OK $ID $IP $PORT speed=$SP"; exit 0; fi
    else echo "contract $ID: ssh never came up"; fi
  else echo "contract $ID: never reached running"; fi
  $V destroy instance $ID -y >/dev/null 2>&1
done
echo "RENT_FAILED"; exit 1
