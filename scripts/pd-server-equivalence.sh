#!/usr/bin/env bash
# p24 SERVER coordinator equivalence gate (round 5b).
#
# Monolithic `tempura serve` vs decode-role server + prefill-role server
# (two processes, MdExchange::Tcp sidecar on loopback), same model +
# prompt. The client talks ONLY to the decode-role server; that server
# triggers the prefill worker over HTTP and hydrates the session KV over
# NIXL/UCX. PASS = identical completion text.
#
# Requires: a local NIXL+UCX install (no-root recipe in docs/status
# 2026-12-04) and a small GGUF model (MODEL=..., or one of the known
# cache locations below).
set -euo pipefail

NIXL_PREFIX="${NIXL_PREFIX:-$HOME/.local/nixl}"
UCX_LIB="${UCX_LIB:-$HOME/.local/ucx/lib}"
export LD_LIBRARY_PATH="$NIXL_PREFIX/lib64:$UCX_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NIXL_PLUGIN_DIR="$NIXL_PREFIX/lib64/plugins"

cd "$(dirname "$0")/.."

MODEL="${MODEL:-}"
if [ -z "$MODEL" ]; then
    for cand in \
        "$HOME/.cache/tempura/models/qwen2.5-0.5b-instruct-q4_k_m.gguf" \
        "$HOME/.cache/tempura/models/gemma-3-1b-it-GGUF/gemma-3-1b-it-Q4_K_M.gguf"; do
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

DECODE_PORT=9810
PREFILL_PORT=9811
MONO_PORT=9812
SIDECAR=127.0.0.1:9765
PROMPT="${PROMPT:-The capital of France is}"
MAX_TOKENS="${MAX_TOKENS:-16}"

BIN=target/debug/tempura
cargo build -p tempura --features nixl

OUT_DIR=$(mktemp -d /tmp/opencode/pd-srv.XXXXXX)
trap 'kill $(jobs -p) 2>/dev/null || true; rm -rf "$OUT_DIR"' EXIT

wait_ready() {
    for _ in $(seq 1 120); do
        if curl -sf "http://127.0.0.1:$1/health" >/dev/null 2>&1; then
            return 0
        fi
        sleep 1
    done
    echo "FAIL: server on port $1 never became healthy"
    return 1
}

completion() {
    curl -sf "http://127.0.0.1:$1/v1/completions" \
        -H 'Content-Type: application/json' \
        -d "{\"model\":\"pd\",\"prompt\":\"$PROMPT\",\"max_tokens\":$MAX_TOKENS,\"temperature\":0.0,\"seed\":42}"
}

echo "== monolithic reference =="
"$BIN" serve --model "$MODEL" --port "$MONO_PORT" \
    > "$OUT_DIR/mono.log" 2>&1 &
wait_ready "$MONO_PORT"
MONO=$(completion "$MONO_PORT")
echo "$MONO"

echo "== decode-role + prefill-role over NIXL/UCX =="
"$BIN" serve --model "$MODEL" --port "$DECODE_PORT" \
    --pd-role decode --pd-peer 127.0.0.1:"$PREFILL_PORT" --pd-sidecar "$SIDECAR" \
    > "$OUT_DIR/decode.log" 2>&1 &
wait_ready "$DECODE_PORT"
"$BIN" serve --model "$MODEL" --port "$PREFILL_PORT" \
    --pd-role prefill --pd-peer "$SIDECAR" \
    > "$OUT_DIR/prefill.log" 2>&1 &
wait_ready "$PREFILL_PORT"
PD=$(completion "$DECODE_PORT")
echo "$PD"

MONO_TEXT=$(echo "$MONO" | sed -n 's/.*"text":"\([^"]*\)".*/\1/p')
PD_TEXT=$(echo "$PD" | sed -n 's/.*"text":"\([^"]*\)".*/\1/p')

if [ -z "$MONO_TEXT" ] || [ -z "$PD_TEXT" ]; then
    echo "FAIL: could not extract completion text (monolithic: '$MONO_TEXT', pd: '$PD_TEXT')"
    exit 1
fi
if [ "$MONO_TEXT" != "$PD_TEXT" ]; then
    echo "FAIL: pd completion differs from monolithic"
    echo "  monolithic: $MONO_TEXT"
    echo "  pd:         $PD_TEXT"
    exit 1
fi
echo "PASS: server PD (decode-role endpoint, NIXL/UCX transfer) is text-identical to the monolithic server"
