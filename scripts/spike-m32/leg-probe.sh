#!/usr/bin/env bash
# Instrumented-binary legs: LEG P (stream probe only) then LEG Q (+quiesce).
set -uo pipefail
W=$HOME/Code/github.com/smgglrs-ai/stall-spike-wt
BIN="$W/target/release/examples/ep_gate"
CLASS_ENV="TEMPURA_NO_Q4_RES=1 TEMPURA_NO_Q4_QSA_PREFILL=1 TEMPURA_NO_Q4_MOE_PF_FULL_PREFILL=1 TEMPURA_NO_Q4_MOE_GROUPED=1"
run_leg() {
  local TOK=$1 WD=$2 LABEL=$3; shift 3
  local LOG=/tmp/opencode/spike/$LABEL.log
  echo "LEG $LABEL tok=$TOK start $(date -Is) extra=$*" | tee $LOG
  timeout -k 30 $WD env $CLASS_ENV TEMPURA_Q4_GEMM_TRACE=1 TEMPURA_Q4_GEMM_STATS=1 "$@" \
    taskset -c 5-9,15-19 $BIN mono --gpu --model $HOME/models/qwen4/model.gguf \
    --tokens $TOK --decode 8 --bench 3 >> $LOG 2>&1
  local RC=$?
  echo "LEG $LABEL rc=$RC end $(date -Is)" | tee -a $LOG
  grep -E "EP-GATE MONO|EP-GATE VmHWM|EP-GATE BENCH" $LOG | tail -3 | tee -a $LOG
  echo "--- last 10 trace lines:" | tee -a $LOG
  grep -E "q4-gemm-trace|q4-stream-probe|q4-quiesce" $LOG | tail -10 | tee -a $LOG
}
while pgrep -x ep_gate > /dev/null || pgrep -f "cargo build" > /dev/null; do sleep 20; done
run_leg 32 900 p-tok32-probe TEMPURA_Q4_STREAM_PROBE=1
echo "LEG P done $(date -Is)" >> /tmp/opencode/spike/probe-legs-progress.log
run_leg 32 900 q-tok32-quiesce TEMPURA_Q4_STREAM_PROBE=1 TEMPURA_Q4_QUIESCE_FREE=1
echo "LEG Q done $(date -Is)" >> /tmp/opencode/spike/probe-legs-progress.log
echo "PROBE LEGS COMPLETE $(date -Is)" >> /tmp/opencode/spike/probe-legs-progress.log
