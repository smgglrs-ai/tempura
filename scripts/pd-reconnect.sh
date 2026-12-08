#!/usr/bin/env bash
# p24 SENDER RECONNECT gate (round 16).
#
# Real prefill-server DEATH (kill -9) + restart against a decode-role
# server that NEVER restarts: the decode role's NIXL receiver must
# adopt the restarted prefill's fresh EPOCH GENERATION and keep
# hydrating — the round-13 behavior (permanent poison + "restart the
# prefill server") is gone.
#
# Parts:
#   1. baseline: PD completion text == monolithic (sanity, same as the
#      equivalence gate)
#   2. kill BETWEEN requests: kill -9 the prefill server while idle; a
#      request during the outage fails CLEANLY (connection refused on
#      the trigger); restart the prefill server; the next request must
#      succeed and be text-identical to mono (the lazy reconnect:
#      fresh NixlSender + fresh epoch generation)
#   3. kill MID-REQUEST: fire a longer-prompt request, kill -9 the
#      prefill server while it prefills/ships; that request fails
#      cleanly; restart; the recovery request must be text-identical
#   4. N concurrent requests after the second recovery
#
# Requires: a local NIXL+UCX install (no-root recipe in docs/status
# 2026-12-04) and a small GGUF model (MODEL=..., or one of the known
# cache locations below).
set -euo pipefail

NIXL_PREFIX="${NIXL_PREFIX:-$HOME/.local/nixl152-ucx123}"
UCX_LIB="${UCX_LIB:-$HOME/.local/ucx123/lib}"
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

DECODE_PORT=9815
PREFILL_PORT=9816
MONO_PORT=9817
SIDECAR=127.0.0.1:9767
PROMPT="${PROMPT:-The capital of France is}"
LONG_PROMPT="${LONG_PROMPT:-Write a short essay about the history of the city of Paris, covering its founding, the medieval period, the Renaissance, and the modern era, in at least three paragraphs of flowing prose.}"
MAX_TOKENS="${MAX_TOKENS:-16}"
CONCURRENCY="${CONCURRENCY:-3}"

BIN=target/debug/tempura
cargo build -p tempura --features nixl

OUT_DIR=$(mktemp -d /tmp/opencode/pd-rc.XXXXXX)
PREFILL_PID=0
cleanup() {
    if [ "$PREFILL_PID" != "0" ]; then
        kill -9 "$PREFILL_PID" 2>/dev/null || true
    fi
    # the long-lived servers (mono + decode), recorded PIDs only
    if [ -n "${MONO_PID:-}" ]; then kill "$MONO_PID" 2>/dev/null || true; fi
    if [ -n "${DECODE_PID:-}" ]; then kill "$DECODE_PID" 2>/dev/null || true; fi
    rm -rf "$OUT_DIR"
}
trap cleanup EXIT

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

# completion <port> <prompt> <outfile>: HTTP status on stdout, body in
# <outfile> (per-call files — safe under concurrency)
completion() {
    local port="$1" prompt="$2" out="$3"
    curl -s -o "$out" -w '%{http_code}' \
        "http://127.0.0.1:$port/v1/completions" \
        -H 'Content-Type: application/json' \
        -d "{\"model\":\"pd\",\"prompt\":\"$prompt\",\"max_tokens\":$MAX_TOKENS,\"temperature\":0.0,\"seed\":42}"
}

extract_text() {
    sed -n 's/.*"text":"\([^"]*\)".*/\1/p' "$1"
}

start_prefill() {
    "$BIN" serve --model "$MODEL" --port "$PREFILL_PORT" \
        --pd-role prefill --pd-peer "$SIDECAR" \
        > "$OUT_DIR/prefill.log" 2>&1 &
    PREFILL_PID=$!
    wait_ready "$PREFILL_PORT"
}

kill_prefill() {
    kill -9 "$PREFILL_PID"
    wait "$PREFILL_PID" 2>/dev/null || true
    PREFILL_PID=0
}

echo "== monolithic reference =="
"$BIN" serve --model "$MODEL" --port "$MONO_PORT" \
    > "$OUT_DIR/mono.log" 2>&1 &
MONO_PID=$!
wait_ready "$MONO_PORT"
completion "$MONO_PORT" "$PROMPT" "$OUT_DIR/mono.json" > /dev/null
MONO_TEXT=$(extract_text "$OUT_DIR/mono.json")
echo "$MONO_TEXT"
if [ -z "$MONO_TEXT" ]; then
    echo "FAIL: no monolithic text"
    exit 1
fi

echo "== decode-role + prefill-role over NIXL/UCX =="
"$BIN" serve --model "$MODEL" --port "$DECODE_PORT" \
    --pd-role decode --pd-peer 127.0.0.1:"$PREFILL_PORT" --pd-sidecar "$SIDECAR" \
    > "$OUT_DIR/decode.log" 2>&1 &
DECODE_PID=$!
wait_ready "$DECODE_PORT"
start_prefill

echo "== part 1: baseline PD completion =="
CODE=$(completion "$DECODE_PORT" "$PROMPT" "$OUT_DIR/pd.json")
PD_TEXT=$(extract_text "$OUT_DIR/pd.json")
if [ "$CODE" != "200" ] || [ "$PD_TEXT" != "$MONO_TEXT" ]; then
    echo "FAIL: baseline pd completion (HTTP $CODE) differs from monolithic"
    echo "  monolithic: $MONO_TEXT"
    echo "  pd:         $PD_TEXT"
    exit 1
fi
echo "PASS: baseline identical"

echo "== part 2: kill -9 the prefill server BETWEEN requests, restart, reconnect =="
kill_prefill
# a request during the outage must fail CLEANLY (the decode role's
# trigger cannot connect — a fast error, no hang, no panic)
OUTAGE_CODE=$(completion "$DECODE_PORT" "$PROMPT" "$OUT_DIR/outage.json")
if [ "$OUTAGE_CODE" = "200" ]; then
    echo "FAIL: request during the prefill outage unexpectedly succeeded"
    exit 1
fi
echo "outage request failed cleanly (HTTP $OUTAGE_CODE)"
start_prefill
CODE=$(completion "$DECODE_PORT" "$PROMPT" "$OUT_DIR/rc.json")
RC_TEXT=$(extract_text "$OUT_DIR/rc.json")
if [ "$CODE" != "200" ] || [ "$RC_TEXT" != "$MONO_TEXT" ]; then
    echo "FAIL: post-reconnect completion (HTTP $CODE) differs from monolithic"
    echo "  monolithic: $MONO_TEXT"
    echo "  pd:         $RC_TEXT"
    exit 1
fi
echo "PASS: reconnect between requests (fresh epoch generation adopted)"

echo "== part 3: kill -9 the prefill server MID-REQUEST, restart, reconnect =="
# fire a longer-prompt request in the background (its prefill forward
# takes a while at 1B-model scale), then kill the prefill server while
# it runs — the handoff dies mid-flight; the request must fail cleanly
completion "$DECODE_PORT" "$LONG_PROMPT" "$OUT_DIR/mid.json" > "$OUT_DIR/mid.code" &
MID_CLIENT=$!
sleep "${MID_KILL_DELAY:-2}"
kill_prefill
if wait "$MID_CLIENT"; then
    if grep -q '"text"' "$OUT_DIR/mid.json"; then
        echo "NOTE: the mid-request kill landed after the ship completed (prefill faster than the ${MID_KILL_DELAY:-2} s offset) — the clean-failure arm was not exercised this run"
    else
        echo "PASS: mid-request death failed the request cleanly (error body)"
    fi
else
    echo "PASS: mid-request death failed the request cleanly (nonzero client exit)"
fi
start_prefill
CODE=$(completion "$DECODE_PORT" "$PROMPT" "$OUT_DIR/rc2.json")
RC2_TEXT=$(extract_text "$OUT_DIR/rc2.json")
if [ "$CODE" != "200" ] || [ "$RC2_TEXT" != "$MONO_TEXT" ]; then
    echo "FAIL: post-mid-death reconnect completion (HTTP $CODE) differs from monolithic"
    echo "  monolithic: $MONO_TEXT"
    echo "  pd:         $RC2_TEXT"
    exit 1
fi
echo "PASS: reconnect after mid-request death"

echo "== part 4: $CONCURRENCY concurrent clients after recovery =="
PROMPTS=("The capital of Germany is" "The capital of Italy is" "The capital of Spain is" "The capital of Japan is")
for i in $(seq 0 $((CONCURRENCY - 1))); do
    P="${PROMPTS[$((i % ${#PROMPTS[@]}))]}"
    completion "$MONO_PORT" "$P" "$OUT_DIR/conc_mono_$i.json" > /dev/null
    MONO_I=$(extract_text "$OUT_DIR/conc_mono_$i.json")
    if [ -z "$MONO_I" ]; then
        echo "FAIL: no monolithic text for prompt $i"
        exit 1
    fi
done
CLIENT_PIDS=()
for i in $(seq 0 $((CONCURRENCY - 1))); do
    P="${PROMPTS[$((i % ${#PROMPTS[@]}))]}"
    completion "$DECODE_PORT" "$P" "$OUT_DIR/conc_pd_$i.json" > "$OUT_DIR/conc_pd_$i.code" &
    CLIENT_PIDS+=($!)
done
for pid in "${CLIENT_PIDS[@]}"; do
    wait "$pid" || true
done
for i in $(seq 0 $((CONCURRENCY - 1))); do
    CODE=$(cat "$OUT_DIR/conc_pd_$i.code")
    PD_I=$(extract_text "$OUT_DIR/conc_pd_$i.json")
    MONO_I=$(extract_text "$OUT_DIR/conc_mono_$i.json")
    if [ "$CODE" != "200" ] || [ -z "$PD_I" ]; then
        echo "FAIL: concurrent request $i after recovery failed (HTTP $CODE)"
        exit 1
    fi
    if [ "$PD_I" != "$MONO_I" ]; then
        echo "FAIL: concurrent request $i differs after recovery"
        echo "  monolithic: $MONO_I"
        echo "  pd:         $PD_I"
        exit 1
    fi
done
echo "PASS: $CONCURRENCY concurrent clients after recovery, all identical"

echo ""
echo "PASS: sender reconnect (round 16) — the decode role survived two prefill deaths"
