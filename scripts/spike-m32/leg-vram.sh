#!/usr/bin/env bash
# LEG V: squeeze free_vram to the Dec-23 range (~15GB) and re-run TOK=32.
set -uo pipefail
W=$HOME/Code/github.com/smgglrs-ai/tempura-tp-gpu
BIN="$W/target/release/examples/ep_gate"
LOG=/tmp/opencode/spike/v-tok32-vram.log
CLASS_ENV="TEMPURA_NO_Q4_RES=1 TEMPURA_NO_Q4_QSA_PREFILL=1 TEMPURA_NO_Q4_MOE_PF_FULL_PREFILL=1 TEMPURA_NO_Q4_MOE_GROUPED=1"
while pgrep -x ep_gate > /dev/null; do sleep 15; done
/home/fdupont/vllm-venv/bin/python3 /tmp/opencode/spike/vram-holder.py 28 > /tmp/opencode/spike/vram-holder.log 2>&1 &
HOLDER=$!
echo "HOLDER pid=$HOLDER" | tee -a /tmp/opencode/spike/vram-holder.log
sleep 45
tail -1 /tmp/opencode/spike/vram-holder.log
echo "LEG v-tok32-vram start $(date -Is)" | tee $LOG
timeout -k 30 900 env $CLASS_ENV TEMPURA_Q4_GEMM_TRACE=1 \
  taskset -c 5-9,15-19 $BIN mono --gpu --model $HOME/models/qwen4/model.gguf \
  --tokens 32 --decode 8 --bench 3 >> $LOG 2>&1
RC=$?
echo "LEG v-tok32-vram rc=$RC end $(date -Is)" | tee -a $LOG
kill $HOLDER 2>/dev/null
echo "holder killed" | tee -a $LOG
grep -E "EP-GATE MONO|free_vram" $LOG | tail -3 | tee -a $LOG
