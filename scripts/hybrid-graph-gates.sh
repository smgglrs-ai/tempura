#!/bin/bash
# hybrid-graph round gates: server smoke + eager-vs-graph decode tok/s on
# Bonsai 2 4B and 27B (the ppl/bit-identity gates ran as the clean A/B
# rounds, /tmp/hg-*-clean.log).  Run on fishtank, repo root, GPU idle.
set -uo pipefail
cd $HOME/Code/github.com/smgglrs-ai/tempura || exit 1

cargo build -p tempura-bench --release 2>&1 | tail -2
BENCH=./target/release/tempura-bench
SRV=./target/release/tempura

run_arm () {
  local MODEL=$1 TAG=$2 PORT=$3; shift 3
  env "$@" $SRV serve --model $MODEL --port $PORT --device cuda > /tmp/hg-server-$TAG.log 2>&1 &
  local PID=$!
  for i in $(seq 1 90); do
    curl -s http://127.0.0.1:$PORT/health > /dev/null 2>&1 && break
    sleep 2
  done
  echo "=== greedy smoke ($TAG) ==="
  curl -s http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d '{
    "model": "bonsai",
    "messages": [{"role": "user", "content": "Give me three tips for staying focused while studying, then summarize them in one sentence."}],
    "temperature": 0, "max_tokens": 160
  }' | python3 -c 'import json,sys; r=json.load(sys.stdin); print(r["choices"][0]["message"]["content"][:600]); print("usage:", r.get("usage"))'
  echo
  echo "=== tg bench ($TAG) ==="
  $BENCH --host http://127.0.0.1:$PORT --pp 32 --tg 256 --runs 3 --warmup 1 2>&1 | grep -E "tok/s" | tail -8
  kill $PID 2>/dev/null; wait $PID 2>/dev/null
  echo "=== server diagnostics ($TAG) ==="
  echo "captures: $(grep -c 'decode graph captured' /tmp/hg-server-$TAG.log)"
  echo "stale-recaptures: $(grep -c 'stale -- re-capturing' /tmp/hg-server-$TAG.log)"
  grep -E "DeltaNet layers on GPU|attention layers on GPU|hybrid_graph" /tmp/hg-server-$TAG.log | sort | uniq -c | head -8
  sleep 3
}

echo "########## 4B ##########"
run_arm /data/models/Ternary-Bonsai-2-4B-Q2_0.gguf 4b-graph 8201
run_arm /data/models/Ternary-Bonsai-2-4B-Q2_0.gguf 4b-eager 8202 TEMPURA_NO_HYBRID_GRAPH=1
echo "########## 27B ##########"
run_arm /data/models/Ternary-Bonsai-2-27B-Q2_0.gguf 27b-graph 8203
run_arm /data/models/Ternary-Bonsai-2-27B-Q2_0.gguf 27b-eager 8204 TEMPURA_NO_HYBRID_GRAPH=1
echo "GATES_DONE"
