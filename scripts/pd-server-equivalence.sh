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

NIXL_PREFIX="${NIXL_PREFIX:-$HOME/.local/nixl152-ucx123}"
UCX_LIB="${UCX_LIB:-$HOME/.local/ucx123/lib}"
export LD_LIBRARY_PATH="$NIXL_PREFIX/lib64:$UCX_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NIXL_PLUGIN_DIR="$NIXL_PREFIX/lib64/plugins"

cd "$(dirname "$0")/.."

# round 13: PD_VRAM_ARENA=1 runs the decode role with --pd-vram-arena
# (the NIXL arrival arena in GPU memory; needs the nixl-vram feature and
# a UCX built WITH CUDA — see pd-server-equivalence-vram.sh which sets
# the -cuda prefixes and execs this script)
PD_FEATURES="nixl"
DECODE_EXTRA=()
if [ "${PD_VRAM_ARENA:-0}" = "1" ]; then
    PD_FEATURES="nixl-vram"
    DECODE_EXTRA+=(--pd-vram-arena)
fi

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

BIN="${BIN:-target/debug/tempura}"
cargo build -p tempura --features "$PD_FEATURES"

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
    "${DECODE_EXTRA[@]+"${DECODE_EXTRA[@]}"}" \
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

# ---- round 7: N CONCURRENT clients through the decode role -------------
# Each client gets its own prompt; every pd response must equal the
# monolithic server's response for the SAME prompt (per-request text
# identity under concurrent hydration handoffs).
CONCURRENCY="${CONCURRENCY:-3}"
if [ "$CONCURRENCY" -lt 1 ]; then
    CONCURRENCY=1
fi
echo "== $CONCURRENCY concurrent decode-role clients =="

PROMPTS=("The capital of France is" "The capital of Germany is" "The capital of Italy is" "The capital of Spain is" "The capital of Japan is" "The capital of England is" "The capital of Canada is" "The capital of Australia is")

completion_prompt() {
    local port="$1" prompt="$2"
    curl -sf "http://127.0.0.1:$port/v1/completions" \
        -H 'Content-Type: application/json' \
        -d "{\"model\":\"pd\",\"prompt\":\"$prompt\",\"max_tokens\":$MAX_TOKENS,\"temperature\":0.0,\"seed\":42}"
}

extract_text() {
    sed -n 's/.*"text":"\([^"]*\)".*/\1/p'
}

FAIL=0
for i in $(seq 0 $((CONCURRENCY - 1))); do
    P="${PROMPTS[$((i % ${#PROMPTS[@]}))]}"
    MONO_I=$(completion_prompt "$MONO_PORT" "$P" | extract_text)
    if [ -z "$MONO_I" ]; then
        echo "FAIL: no monolithic text for prompt $i ('$P')"
        exit 1
    fi
    echo "$MONO_I" > "$OUT_DIR/conc_mono_$i.txt"
done

PIDS=()
for i in $(seq 0 $((CONCURRENCY - 1))); do
    P="${PROMPTS[$((i % ${#PROMPTS[@]}))]}"
    completion_prompt "$DECODE_PORT" "$P" > "$OUT_DIR/conc_pd_$i.json" &
    PIDS+=($!)
done
for pid in "${PIDS[@]}"; do
    wait "$pid" || FAIL=1
done
if [ "$FAIL" -ne 0 ]; then
    echo "FAIL: a concurrent pd request errored"
    exit 1
fi

for i in $(seq 0 $((CONCURRENCY - 1))); do
    PD_I=$(extract_text < "$OUT_DIR/conc_pd_$i.json")
    MONO_I=$(cat "$OUT_DIR/conc_mono_$i.txt")
    if [ -z "$PD_I" ]; then
        echo "FAIL: no pd text for concurrent request $i"
        exit 1
    fi
    if [ "$PD_I" != "$MONO_I" ]; then
        echo "FAIL: concurrent pd request $i differs from monolithic"
        echo "  monolithic: $MONO_I"
        echo "  pd:         $PD_I"
        exit 1
    fi
done
echo "PASS: $CONCURRENCY concurrent decode-role clients are per-request text-identical to the monolithic server"

# ---- round 7: streaming SSE through the decode role --------------------
# stream:true on the pd path must emit the same text token-by-token
# (prefix-delta chunks) and terminate with a finish chunk + [DONE].
echo "== streaming (stream:true) through the decode role =="
SSE_BODY=$(curl -sfN "http://127.0.0.1:$DECODE_PORT/v1/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"pd\",\"prompt\":\"$PROMPT\",\"max_tokens\":$MAX_TOKENS,\"temperature\":0.0,\"seed\":42,\"stream\":true}")
if [ -z "$SSE_BODY" ]; then
    echo "FAIL: empty SSE response from the decode role"
    exit 1
fi
if ! echo "$SSE_BODY" | grep -q '^data: \[DONE\]'; then
    echo "FAIL: pd stream did not terminate with [DONE]"
    exit 1
fi
STREAM_TEXT=$(echo "$SSE_BODY" | grep '^data: ' | grep -v '\[DONE\]' \
    | grep -o '"text":"[^"]*"' | sed 's/"text":"//; s/"$//' | tr -d '\n')
if [ "$STREAM_TEXT" != "$MONO_TEXT" ]; then
    echo "FAIL: pd stream text differs from monolithic"
    echo "  monolithic: $MONO_TEXT"
    echo "  streamed:   $STREAM_TEXT"
    exit 1
fi
echo "PASS: pd streaming completion is text-identical to the monolithic server"

# ---- round 7: chat completions parity (non-streaming + streaming) ------
echo "== chat completions parity =="
CHAT_BODY='{"model":"pd","messages":[{"role":"user","content":"'"$PROMPT"'"}],"max_tokens":'"$MAX_TOKENS"',"temperature":0.0,"seed":42}'
MONO_CHAT=$(curl -sf "http://127.0.0.1:$MONO_PORT/v1/chat/completions" \
    -H 'Content-Type: application/json' -d "$CHAT_BODY")
PD_CHAT=$(curl -sf "http://127.0.0.1:$DECODE_PORT/v1/chat/completions" \
    -H 'Content-Type: application/json' -d "$CHAT_BODY")
MONO_CHAT_TEXT=$(echo "$MONO_CHAT" | sed -n 's/.*"content":"\([^"]*\)".*/\1/p')
PD_CHAT_TEXT=$(echo "$PD_CHAT" | sed -n 's/.*"content":"\([^"]*\)".*/\1/p')
if [ -z "$MONO_CHAT_TEXT" ] || [ -z "$PD_CHAT_TEXT" ]; then
    echo "FAIL: could not extract chat text (monolithic: '$MONO_CHAT_TEXT', pd: '$PD_CHAT_TEXT')"
    exit 1
fi
if [ "$MONO_CHAT_TEXT" != "$PD_CHAT_TEXT" ]; then
    echo "FAIL: pd chat differs from monolithic"
    echo "  monolithic: $MONO_CHAT_TEXT"
    echo "  pd:         $PD_CHAT_TEXT"
    exit 1
fi
echo "PASS: pd chat completion is text-identical to the monolithic server"

CHAT_STREAM_BODY='{"model":"pd","messages":[{"role":"user","content":"'"$PROMPT"'"}],"max_tokens":'"$MAX_TOKENS"',"temperature":0.0,"seed":42,"stream":true}'
PD_CHAT_SSE=$(curl -sfN "http://127.0.0.1:$DECODE_PORT/v1/chat/completions" \
    -H 'Content-Type: application/json' -d "$CHAT_STREAM_BODY")
if [ -z "$PD_CHAT_SSE" ] || ! echo "$PD_CHAT_SSE" | grep -q '^data: \[DONE\]'; then
    echo "FAIL: pd chat stream missing or did not terminate with [DONE]"
    exit 1
fi
PD_CHAT_STREAM_TEXT=$(echo "$PD_CHAT_SSE" | grep '^data: ' | grep -v '\[DONE\]' \
    | grep -o '"content":"[^"]*"' | sed 's/"content":"//; s/"$//' | tr -d '\n')
# round 16 gate fix: compare STREAM against STREAM. The old comparison
# (pd stream vs monolithic NON-stream) is a cross-shape comparison that
# diverges on the trailing newline before <end_of_turn> — the
# monolithic stream emits it too (both servers stream the raw token
# deltas; the non-stream path's full-decode + stop processing yields
# the trimmed text). Found as a pre-existing failure at the 1eaff53
# base while gating the reconnect round. This subsumes the trailing-
# whitespace normalization approach (0c5a4d4) from the pd-zerocopy
# stack: both sides stream, so the asymmetry never arises.
MONO_CHAT_SSE=$(curl -sfN "http://127.0.0.1:$MONO_PORT/v1/chat/completions" \
    -H 'Content-Type: application/json' -d "$CHAT_STREAM_BODY")
if [ -z "$MONO_CHAT_SSE" ] || ! echo "$MONO_CHAT_SSE" | grep -q '^data: \[DONE\]'; then
    echo "FAIL: monolithic chat stream missing or did not terminate with [DONE]"
    exit 1
fi
MONO_CHAT_STREAM_TEXT=$(echo "$MONO_CHAT_SSE" | grep '^data: ' | grep -v '\[DONE\]' \
    | grep -o '"content":"[^"]*"' | sed 's/"content":"//; s/"$//' | tr -d '\n')
if [ "$PD_CHAT_STREAM_TEXT" != "$MONO_CHAT_STREAM_TEXT" ]; then
    echo "FAIL: pd chat stream text differs from monolithic chat stream"
    echo "  monolithic: $MONO_CHAT_STREAM_TEXT"
    echo "  streamed:   $PD_CHAT_STREAM_TEXT"
    exit 1
fi
echo "PASS: pd streaming chat is text-identical to the monolithic server's streaming chat"
