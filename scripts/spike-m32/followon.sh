#!/usr/bin/env bash
# Follow-on legs: nocache (JIT arm) + nsys retry with periodic flush.
set -uo pipefail
W=$HOME/Code/github.com/smgglrs-ai/tempura-tp-gpu
BIN="$W/target/release/examples/ep_gate"
CLASS_ENV="TEMPURA_NO_Q4_RES=1 TEMPURA_NO_Q4_QSA_PREFILL=1 TEMPURA_NO_Q4_MOE_PF_FULL_PREFILL=1 TEMPURA_NO_Q4_MOE_GROUPED=1"
# wait for the probe legs to fully finish
while pgrep -x ep_gate > /dev/null || pgrep -f "leg-probe.sh" > /dev/null; do sleep 20; done

# LEG N: no cutile disk cache (JIT arm, record-only; standing binary)
LOG=/tmp/opencode/spike/n-tok32-nocache.log
echo "LEG n-tok32-nocache start $(date -Is)" | tee $LOG
timeout -k 30 900 env $CLASS_ENV TEMPURA_Q4_GEMM_TRACE=1 TEMPURA_Q4_GEMM_STATS=1 TEMPURA_NO_CUTILE_DISK_CACHE=1 \
  taskset -c 5-9,15-19 $BIN mono --gpu --model $HOME/models/qwen4/model.gguf \
  --tokens 32 --decode 8 --bench 3 >> $LOG 2>&1
echo "LEG n-tok32-nocache rc=$? end $(date -Is)" | tee -a $LOG
grep -E "EP-GATE MONO|JIT disk" $LOG | tail -3 | tee -a $LOG
echo "LEG N done $(date -Is)" >> /tmp/opencode/spike/followon-progress.log

# LEG R: nsys retry with 10s flush interval
LOG=/tmp/opencode/spike/r-tok32-nsys.log
echo "LEG r-tok32-nsys start $(date -Is)" | tee $LOG
nsys profile -t cuda --sample=none --cpuctxsw=none --cuda-flush-interval=10000 \
  -o /tmp/opencode/spike/r-tok32-nsys --force-overwrite=true \
  timeout -k 30 900 env $CLASS_ENV TEMPURA_Q4_GEMM_TRACE=1 \
  taskset -c 5-9,15-19 $BIN mono --gpu --model $HOME/models/qwen4/model.gguf \
  --tokens 32 --decode 8 --bench 3 >> $LOG 2>&1
echo "LEG r-tok32-nsys rc=$? end $(date -Is)" | tee -a $LOG
echo "FOLLOWON COMPLETE $(date -Is)" >> /tmp/opencode/spike/followon-progress.log
