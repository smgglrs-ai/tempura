#!/bin/bash
# First-request JIT warm-up measurement (branch warmup).
# Usage: warmup-measure.sh <label> [ENV=VAL ...]
# Starts a FRESH server process on the qwen4 35B, measures startup->ready
# and TTFT of requests 1..3 (streaming chat, short prompt), with
# CUTILE_JIT_TIMING=1 always on for the compile inventory.
set -u
LABEL="$1"; shift
MODEL=${WARMUP_MODEL:-/data/qwen4/model.gguf}
PORT=${WARMUP_PORT:-8471}
BIN=~/Code/github.com/smgglrs-ai/tempura-warmup/target/release/tempura
SRVLOG=/tmp/warmup-$LABEL-server.log
OUT=/tmp/warmup-$LABEL.txt

pkill -f "tempura serve --model $MODEL --port $PORT" 2>/dev/null; sleep 2
rm -f ~/.cache/tempura/warmup-$PORT.ready
: > $OUT
T0=$(date +%s.%N)
env CUTILE_JIT_TIMING=1 "$@" "$BIN" serve --model "$MODEL" --port $PORT --device cuda > "$SRVLOG" 2>&1 &
SRV=$!
for i in $(seq 1 900); do
    curl -s "localhost:$PORT/ready" >/dev/null 2>&1 && break
    kill -0 $SRV 2>/dev/null || { echo "SERVER DIED" >> $OUT; break; }
    sleep 1
done
T1=$(date +%s.%N)
echo "startup_ready_s=$(echo "$T1 - $T0" | bc)" >> $OUT

BODY='{"model":"m","stream":true,"max_tokens":8,"messages":[{"role":"user","content":"The capital of France is"}]}'
python3 scripts/ttft_probe.py $PORT 3 ${WARMUP_PROMPT_TOKENS:-0} >> $OUT 2>&1
curl -s "localhost:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"model":"m","max_tokens":16,"messages":[{"role":"user","content":"The capital of France is"}]}' \
    | head -c 400 >> $OUT
echo "" >> $OUT
kill $SRV 2>/dev/null
cat $OUT
