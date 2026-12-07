#!/usr/bin/env bash
# p24 END-TO-END SERVING COST bench (round 12): monolithic `tempura
# serve` vs the PD coordinator (decode-role + prefill-role over
# NIXL/UCX), same model, same harness (tools/bench) for both shapes —
# TTFT (pp arm: max_tokens=1, wall = prefill[+transfer+hydrate]) and
# decode rate (tg arm: streaming, short prompt) at several prompt
# sizes. The interesting curve: at what prompt size does the KV
# transfer cost become significant vs the prefill compute it offloads?
#
# CAVEAT (measured, round 12): tools/bench's synthetic prompt
# under-tokenizes on SPM/BPE tokenizers (gemma-3: "pp2048" is ~630
# real tokens) — the A/B is valid (same prompt both arms) but the
# labels overstate the token count. For token-calibrated numbers use
# scripts/pd-bench-ttft.sh.
#
# Usage (GPU host or laptop, from repo root):
#   scripts/pd-bench-serving.sh
# Env: MODEL (default: first known small GGUF), PP (default 128,512,2048),
#   TG (default 128), RUNS (default 3), ports.
set -euo pipefail

NIXL_PREFIX="${NIXL_PREFIX:-$HOME/.local/nixl152-ucx123}"
UCX_LIB="${UCX_LIB:-$HOME/.local/ucx123/lib}"
export LD_LIBRARY_PATH="$NIXL_PREFIX/lib64:$UCX_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NIXL_PLUGIN_DIR="$NIXL_PREFIX/lib64/plugins"

cd "$(dirname "$0")/.."

MODEL="${MODEL:-}"
if [ -z "$MODEL" ]; then
    for cand in \
        "$HOME/.cache/tempura/models/gemma-3-1b-it-GGUF/gemma-3-1b-it-Q4_K_M.gguf" \
        "$HOME/.cache/tempura/models/qwen2.5-0.5b-instruct-q4_k_m.gguf"; do
        if [ -f "$cand" ]; then
            MODEL="$cand"
            break
        fi
    done
fi
if [ -z "$MODEL" ] || [ ! -f "$MODEL" ]; then
    echo "FAIL: no small GGUF model found; set MODEL=<path>"
    exit 1
fi
echo "model: $MODEL"

PP="${PP:-128,512,2048}"
TG="${TG:-128}"
RUNS="${RUNS:-3}"

DECODE_PORT=9820
PREFILL_PORT=9821
MONO_PORT=9822
SIDECAR=127.0.0.1:9766

cargo build --release -p tempura --features nixl
cargo build --release -p tempura-bench

BIN=target/release/tempura
BENCH=target/release/tempura-bench

OUT_DIR=$(mktemp -d /tmp/opencode/pd-bench-srv.XXXXXX)
trap 'kill $(jobs -p) 2>/dev/null || true; rm -rf "$OUT_DIR"' EXIT

wait_ready() {
    for _ in $(seq 1 240); do
        if curl -sf "http://127.0.0.1:$1/health" >/dev/null 2>&1; then
            return 0
        fi
        sleep 1
    done
    echo "FAIL: server on port $1 never became healthy"
    return 1
}

echo "== monolithic server (port $MONO_PORT) =="
"$BIN" serve --model "$MODEL" --port "$MONO_PORT" \
    > "$OUT_DIR/mono.log" 2>&1 &
wait_ready "$MONO_PORT"

echo "== decode-role (port $DECODE_PORT, sidecar $SIDECAR) + prefill-role (port $PREFILL_PORT) =="
"$BIN" serve --model "$MODEL" --port "$DECODE_PORT" \
    --pd-role decode --pd-peer 127.0.0.1:"$PREFILL_PORT" --pd-sidecar "$SIDECAR" \
    > "$OUT_DIR/decode.log" 2>&1 &
wait_ready "$DECODE_PORT"
"$BIN" serve --model "$MODEL" --port "$PREFILL_PORT" \
    --pd-role prefill --pd-peer "$SIDECAR" \
    > "$OUT_DIR/prefill.log" 2>&1 &
wait_ready "$PREFILL_PORT"

echo
echo "================ MONOLITHIC ================"
"$BENCH" --host "http://127.0.0.1:$MONO_PORT" --pp "$PP" --tg "$TG" \
    --runs "$RUNS" --warmup 1 2>&1 | tee "$OUT_DIR/mono-bench.txt"

echo
echo "================ PD (decode-role endpoint) ================"
"$BENCH" --host "http://127.0.0.1:$DECODE_PORT" --pp "$PP" --tg "$TG" \
    --runs "$RUNS" --warmup 1 2>&1 | tee "$OUT_DIR/pd-bench.txt"

echo
echo "== hydrator log tail (transfer sizes/timings if logged) =="
tail -20 "$OUT_DIR/decode.log" || true
