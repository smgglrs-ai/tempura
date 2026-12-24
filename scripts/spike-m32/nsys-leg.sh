#!/usr/bin/env bash
# nsys-wrapped TOK=32 mono leg: the CUDA timeline names the stuck op.
set -uo pipefail
while pgrep -x ep_gate > /dev/null; do sleep 15; done
W=$HOME/Code/github.com/smgglrs-ai/tempura-tp-gpu
BIN="$W/target/release/examples/ep_gate"
LOG=/tmp/opencode/spike/nsys-tok32.log
CLASS_ENV="TEMPURA_NO_Q4_RES=1 TEMPURA_NO_Q4_QSA_PREFILL=1 TEMPURA_NO_Q4_MOE_PF_FULL_PREFILL=1 TEMPURA_NO_Q4_MOE_GROUPED=1"
echo "NSYS LEG start $(date -Is)" | tee $LOG
nsys profile -t cuda --sample=none --cpuctxsw=none -o /tmp/opencode/spike/nsys-tok32 \
  --force-overwrite=true \
  timeout -k 30 900 env $CLASS_ENV TEMPURA_Q4_GEMM_TRACE=1 TEMPURA_Q4_GEMM_STATS=1 \
  taskset -c 5-9,15-19 $BIN mono --gpu --model $HOME/models/qwen4/model.gguf \
  --tokens 32 --decode 8 --bench 3 >> $LOG 2>&1
RC=$?
echo "NSYS LEG rc=$RC end $(date -Is)" | tee -a $LOG
