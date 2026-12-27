#!/bin/bash
# runner.sh JOBSFILE : run the jobs (NAME|DONEFILE|ASMS|COMMAND, DONEFILE relative to /root/EPIC/work/epic) one after the other.
# Skips finished jobs, waits for each assembly's DATA_OK marker, logs START/END lines to /root/EPIC/vast_queue.log; prints 'queue empty' at the end.
J=$1; Q=/root/EPIC/vast_queue.log; E=/root/EPIC/work/epic
while IFS='|' read -r NAME DONE ASMS CMD; do
  [[ -z "$NAME" || "$NAME" == \#* ]] && continue
  [ -f $E/$DONE ] && continue
  for A in $ASMS; do until [ -f $E/prep/$A/DATA_OK ]; do sleep 20; done; done
  echo "$(date -u +%FT%TZ) START $NAME" >> $Q; bash -c "$CMD" < /dev/null >> /root/EPIC/job_$NAME.log 2>&1; RC=$?
  echo "$(date -u +%FT%TZ) END $NAME EXIT $RC" >> $Q
done < $J
echo "$(date -u +%FT%TZ) queue empty ($J)" >> $Q
