#!/usr/bin/env bash
# Live-wedge sampler: watches a PID, samples /proc + nvidia-smi every 10s.
# Usage: probe.sh PID OUTFILE DURATION_S
set -uo pipefail
PID=$1; OUT=$2; DUR=$3
echo "probe start pid=$PID $(date -Is)" > $OUT
END=$((SECONDS+DUR))
while [ $SECONDS -lt $END ] && kill -0 $PID 2>/dev/null; do
  echo "=== sample $(date -Is)" >> $OUT
  # process + thread CPU (top 3 by CPU)
  ps -o pid,nlwp,%cpu,rss,vsz,stat,time -p $PID >> $OUT 2>&1
  ps -L -o pid,tid,%cpu,stat,wchan:32 -p $PID --sort=-%cpu 2>/dev/null | head -5 >> $OUT
  HOT=$(ps -L -o tid,%cpu -p $PID --sort=-%cpu --no-headers 2>/dev/null | head -1 | awk "{print \$1}")
  if [ -n "${HOT:-}" ]; then
    echo "hot-tid=$HOT" >> $OUT
    cat /proc/$PID/task/$HOT/syscall >> $OUT 2>&1
    awk "{print \"stat: state=\"\$3\" minflt=\"\$10\" majflt=\"\$12\" utime=\"\$14\" stime=\"\$15}" /proc/$PID/task/$HOT/stat >> $OUT 2>&1
  fi
  awk "/^(VmRSS|VmHWM|Threads):/" /proc/$PID/status >> $OUT 2>&1
  awk "/^(majflt|minflt)/{next} /^(/ {next} {print}" /proc/$PID/stat 2>/dev/null | awk "{print \"proc-minflt=\"\$10\" proc-majflt=\"\$12}" >> $OUT
  nvidia-smi --query-gpu=utilization.gpu,utilization.memory,memory.used --format=csv,noheader >> $OUT 2>&1
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader >> $OUT 2>&1
  sleep 10
done
echo "probe end $(date -Is) alive=$(kill -0 $PID 2>/dev/null && echo yes || echo no)" >> $OUT
