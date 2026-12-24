#!/usr/bin/env bash
# EPIC-P spike leg driver (#42 m>=32 stall). One mono leg, watchdog-bounded.
# Usage: leg.sh TOK WATCHDOG_S LABEL [EXTRA_ENV=VAL ...]
set -uo pipefail
TOK=$1; WD=$2; LABEL=$3; shift 3
W=$HOME/Code/github.com/smgglrs-ai/tempura-tp-gpu
BIN="$W/target/release/examples/ep_gate"
LOG=/tmp/opencode/spike/$LABEL.log
CLASS_ENV="TEMPURA_NO_Q4_RES=1 TEMPURA_NO_Q4_QSA_PREFILL=1 TEMPURA_NO_Q4_MOE_PF_FULL_PREFILL=1 TEMPURA_NO_Q4_MOE_GROUPED=1"
echo "LEG $LABEL tok=$TOK wd=$WD start $(date -Is) extra=$*" | tee $LOG
timeout -k 30 $WD env $CLASS_ENV TEMPURA_Q4_GEMM_TRACE=1 TEMPURA_Q4_GEMM_STATS=1 "$@" \
  taskset -c 5-9,15-19 $BIN mono --gpu --model $HOME/models/qwen4/model.gguf \
  --tokens $TOK --decode 8 --bench 3 >> $LOG 2>&1
RC=$?
echo "LEG $LABEL rc=$RC end $(date -Is)" | tee -a $LOG
grep -E "EP-GATE MONO|EP-GATE VmHWM" $LOG | tail -2 | tee -a $LOG
echo "--- last 8 trace lines:" | tee -a $LOG
grep -E "q4-gemm-trace" $LOG | tail -8 | tee -a $LOG
