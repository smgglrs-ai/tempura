#!/usr/bin/env bash
# TP round 26 measurement: TP=2 serving vs monolithic on the same model
# and host. Two layers:
#   1. tools/bench (the deterministic synthetic layer): pp512 + tg64
#      against /v1/chat/completions, serial.
#   2. A concurrency sweep (N parallel curl clients x tg32 greedy),
#      aggregate tok/s — the TP engine is single-session-per-step, so
#      concurrency QUEUES on rank 0; the mono server batches. The
#      honest v1 story this prints.
# Usage: scripts/tp-serve/measure.sh [model.gguf]
set -euo pipefail

NIXL_PREFIX="${NIXL_PREFIX:-$HOME/.local/nixl152-ucx123}"
export LD_LIBRARY_PATH="$NIXL_PREFIX/lib64:$HOME/.local/ucx123/lib"
export NIXL_PLUGIN_DIR="$NIXL_PREFIX/lib64/plugins"
cd "$(dirname "$0")/../.."

MODEL="${1:-$HOME/.cache/tempura/models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf}"
PROFILE="${PROFILE:-release}"
BIN="target/$PROFILE/tempura"
BENCH="target/$PROFILE/tempura-bench"
for b in "$BIN" "$BENCH"; do
    [ -x "$b" ] || { export LIBCLANG_PATH="${LIBCLANG_PATH:-/usr/lib64/llvm20/lib64}"; cargo build -p "$(basename "$b" | sed 's/tempura-bench/tempura-bench/;s/^tempura$/tempura/')" --features nixl $([ "$PROFILE" = release ] && echo --release) 2>/dev/null || cargo build -p tempura --features nixl $([ "$PROFILE" = release ] && echo --release); break; }
done
[ -x "$BENCH" ] || cargo build -p tempura-bench --release

MONO_PORT=9840
TP_PORT=9841
COORD=127.0.0.1:9848
CTRL=127.0.0.1:9849
PIDS=()
cleanup() { kill "${PIDS[@]:-}" 2>/dev/null || true; }
trap cleanup EXIT

echo "== box state (recorded with the numbers) =="
uptime
nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null || true

TEMPURA_CPU_KV_F32=1 "$BIN" serve --model "$MODEL" --port "$MONO_PORT" --max-seq-len 4096 \
    > /tmp/opencode/tp-measure-mono.log 2>&1 &
PIDS+=($!)
TEMPURA_CPU_KV_F32=1 "$BIN" serve --model "$MODEL" --port "$TP_PORT" --max-seq-len 4096 \
    --tp-world 2 --tp-rank 0 --tp-coord "$COORD" --tp-ctrl "$CTRL" \
    > /tmp/opencode/tp-measure-r0.log 2>&1 &
PIDS+=($!)
for _ in $(seq 1 60); do grep -q TP-COORD-LISTENING /tmp/opencode/tp-measure-r0.log && break; sleep 1; done
TEMPURA_CPU_KV_F32=1 "$BIN" serve --model "$MODEL" --port 9842 --max-seq-len 4096 \
    --tp-world 2 --tp-rank 1 --tp-coord "$COORD" --tp-ctrl "$CTRL" \
    > /tmp/opencode/tp-measure-r1.log 2>&1 &
PIDS+=($!)
for p in "$MONO_PORT" "$TP_PORT"; do
    for _ in $(seq 1 240); do curl -sf -m 2 "http://127.0.0.1:$p/health" >/dev/null 2>&1 && break; sleep 1; done
done
echo "servers up"

echo
echo "== layer 1: tools/bench (serial pp512/tg64, chat endpoint) =="
echo "--- mono:"
"$BENCH" --host "http://127.0.0.1:$MONO_PORT" --pp 512 --tg 64 --runs 3 --warmup 1 --format table 2>/dev/null | tail -8
echo "--- tp=2:"
"$BENCH" --host "http://127.0.0.1:$TP_PORT" --pp 512 --tg 64 --runs 3 --warmup 1 --format table 2>/dev/null | tail -8

echo
echo "== layer 2: concurrency sweep (N clients x tg32 greedy, aggregate tok/s) =="
sweep() {
    local port="$1" n="$2"
    local t0 t1 total=0 pids=() i ct
    t0=$(date +%s.%N)
    for i in $(seq 1 "$n"); do
        curl -s -m 600 "http://127.0.0.1:$port/v1/chat/completions" \
            -H 'Content-Type: application/json' \
            -d '{"model":"m","messages":[{"role":"user","content":"Describe the history of Paris in detail"}],"max_tokens":32,"temperature":0.0,"seed":7}' \
            -o /tmp/opencode/tp-sweep-$port-$i.json &
        pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p"; done
    t1=$(date +%s.%N)
    for i in $(seq 1 "$n"); do
        ct=$(python3 -c "import json;print(json.load(open('/tmp/opencode/tp-sweep-$port-$i.json'))['usage']['completion_tokens'])")
        total=$((total + ct))
    done
    python3 -c "print(f'{$total / ($t1 - $t0):.1f}')"
}
for n in 1 2 4; do
    m=$(sweep "$MONO_PORT" "$n")
    t=$(sweep "$TP_PORT" "$n")
    echo "concurrency=$n: mono ${m} tok/s | tp=2 ${t} tok/s"
done
echo "MEASURE DONE"
