#!/bin/bash
# attach.sh TAG ALIAS JOBS1 JOBS2 ASM... : point the ssh alias at the box rented by rent.sh (TAG), run setup.sh, start vast_watch (cap $6)
TAG=$1; AL=$2; J1=$3; J2=$4; shift 4; D=$(dirname $(readlink -f $0))
read ID IP PORT < /tmp/rent_ok_$TAG.txt
python3 - <<P
import re,os
p=os.path.expanduser('~/.ssh/config'); s=open(p).read()
s=re.sub(r"(Host $AL\n  HostName )\S+(\n  Port )\d+", r"\g<1>$IP\g<2>$PORT", s); open(p,'w').write(s)
P
setsid nohup bash $D/setup.sh $AL $J1 $J2 "$@" > /tmp/setup_$TAG.log 2>&1 < /dev/null &
setsid nohup ~/.venvs/vastai/bin/python $D/../vast_watch.py --id $ID --cap 6 --host $AL --destroy-dead > /tmp/watch_$TAG.log 2>&1 < /dev/null &
echo attached $TAG $ID $IP:$PORT as $AL
