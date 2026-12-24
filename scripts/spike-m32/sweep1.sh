#!/usr/bin/env bash
# Shape sweep legs 17/24/31 — sequential, probe-armed, no stacking.
set -uo pipefail
# wait for any live ep_gate to clear (ARM 0 watchdog)
while pgrep -x ep_gate > /dev/null; do sleep 15; done
for T in 17 24 31; do
  /tmp/opencode/spike/leg.sh $T 600 sweep-tok$T > /tmp/opencode/spike/sweep-tok$T.driver.out 2>&1 &
  LEGPID=$!
  # arm probe when the ep_gate process appears
  for i in $(seq 1 120); do
    P=$(pgrep -x ep_gate | head -1)
    if [ -n "$P" ]; then break; fi
    sleep 2
  done
  P=$(pgrep -x ep_gate | head -1)
  if [ -n "${P:-}" ]; then
    /tmp/opencode/spike/probe.sh $P /tmp/opencode/spike/sweep-tok$T.probe.log 1500 > /dev/null 2>&1 &
  fi
  wait $LEGPID
  echo "sweep leg tok=$T done $(date -Is)" >> /tmp/opencode/spike/sweep-progress.log
done
echo "SWEEP COMPLETE $(date -Is)" >> /tmp/opencode/spike/sweep-progress.log
