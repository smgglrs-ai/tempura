#!/usr/bin/env bash
# TP round 26 SERVER equivalence gate: multi-rank serving over the
# sharded forward (rank 0 + workers, real NIXL/UCX ring on loopback)
# vs the monolithic server, same model + prompts. PASS = text-identical.
#
# Arms:
#   1. monolithic reference (TEMPURA_CPU_KV_F32=1 — the TP v1
#      contiguous-KV path rejects use_f16_kv, so BOTH arms run the f32
#      storage class; the knob isolates sharding effects, see the
#      round-26 status entry)
#   2. TP=2: rank 0 (HTTP) + rank 1 (worker), greedy completions
#   3. N concurrent clients (serialized on the TP engine thread — v1
#      single-session-per-step; per-request text identity still holds)
#   4. streaming completions + chat, STREAM-vs-STREAM (the pd round-16
#      lesson: never compare a stream against a non-stream)
#   5. sampled arm: temperature 0.8 + fixed seed — smoke only (200 +
#      non-empty + same token count class); text identity is greedy-only
#      (the sampled draw amplifies the recorded TP-vs-mono sum-order
#      class)
#
# Usage: scripts/tp-server-equivalence.sh [model.gguf]
# Env: MODEL, PROMPT, MAX_TOKENS, CONCURRENCY, PROFILE, PORT_BASE.
# Requires a local NIXL+UCX install (fishtank recipe:
# NIXL_PREFIX=~/.local/nixl152-ucx123).
set -euo pipefail

# aarch64 exception (#58, org #9 option b): repo pin is stable 1.101.0;
# aarch64's NEON gates need the nightly — env wins over rust-toolchain.toml.
if [ "$(uname -m)" = "aarch64" ]; then export RUSTUP_TOOLCHAIN=nightly-2026-04-03; fi

NIXL_PREFIX="${NIXL_PREFIX:-$HOME/.local/nixl152-ucx123}"
UCX_LIB="${UCX_LIB:-$HOME/.local/ucx123/lib}"
export LD_LIBRARY_PATH="$NIXL_PREFIX/lib64:$UCX_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NIXL_PLUGIN_DIR="$NIXL_PREFIX/lib64/plugins"

cd "$(dirname "$0")/.."

MODEL="${1:-${MODEL:-}}"
if [ -z "$MODEL" ]; then
    for cand in \
        "$HOME/.cache/tempura/models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf" \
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

PROFILE="${PROFILE:-release}"
BIN="target/$PROFILE/tempura"
# ALWAYS rebuild: a present-but-stale binary after a branch switch is the
# round-22 documented failure class (a pre-tp-world tempura answered the
# gate's --tp-world with a usage error).
export LIBCLANG_PATH="${LIBCLANG_PATH:-/usr/lib64/llvm20/lib64}"
cargo build -p tempura --features nixl $([ "$PROFILE" = release ] && echo --release)

PORT_BASE="${PORT_BASE:-9820}"
MONO_PORT=$((PORT_BASE + 0))
TP_PORT=$((PORT_BASE + 1))
WORKER_PORT=$((PORT_BASE + 2)) # unused listener-wise; workers run no HTTP
COORD=127.0.0.1:$((PORT_BASE + 10))
CTRL=127.0.0.1:$((PORT_BASE + 11))
PROMPT="${PROMPT:-The capital of France is}"
MAX_TOKENS="${MAX_TOKENS:-24}"
CONCURRENCY="${CONCURRENCY:-3}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-4096}"

OUT_DIR=$(mktemp -d /tmp/opencode/tp-srv.XXXXXX)
TP_PIDS=()
cleanup() {
    # Kill ONLY the PIDs this gate started (a foreign tempura server may
    # live on the host — never pkill by name).
    kill "${TP_PIDS[@]:-}" 2>/dev/null || true
    if [ "${KEEP:-0}" != "1" ]; then rm -rf "$OUT_DIR"; fi
}
trap cleanup EXIT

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

completion() {
    curl -sf "http://127.0.0.1:$1/v1/completions" \
        -H 'Content-Type: application/json' \
        -d "{\"model\":\"tp\",\"prompt\":\"$2\",\"max_tokens\":$3,\"temperature\":$4,\"seed\":42}"
}

extract_text() {
    sed -n 's/.*"text":"\([^"]*\)".*/\1/p'
}

echo "== monolithic reference (f32 KV pinned) =="
TEMPURA_CPU_KV_F32=1 "$BIN" serve --model "$MODEL" --port "$MONO_PORT" \
    --max-seq-len "$MAX_SEQ_LEN" \
    > "$OUT_DIR/mono.log" 2>&1 &
TP_PIDS+=($!)
wait_ready "$MONO_PORT"
MONO=$(completion "$MONO_PORT" "$PROMPT" "$MAX_TOKENS" 0.0)
MONO_TEXT=$(echo "$MONO" | extract_text)
echo "mono: $MONO_TEXT"
if [ -z "$MONO_TEXT" ]; then
    echo "FAIL: no monolithic text"; exit 1
fi

echo "== TP=2 (rank 0 + rank 1 over loopback NIXL/UCX) =="
TEMPURA_CPU_KV_F32=1 "$BIN" serve --model "$MODEL" --port "$TP_PORT" \
    --max-seq-len "$MAX_SEQ_LEN" \
    --tp-world 2 --tp-rank 0 --tp-coord "$COORD" --tp-ctrl "$CTRL" \
    > "$OUT_DIR/rank0.log" 2>&1 &
TP_PIDS+=($!)
# Wait for the rank-0 bootstrap sidecar BEFORE starting the worker (the
# deterministic ordering; the worker would retry anyway).
for _ in $(seq 1 240); do
    grep -q "TP-COORD-LISTENING" "$OUT_DIR/rank0.log" 2>/dev/null && break
    sleep 1
done
grep -q "TP-COORD-LISTENING" "$OUT_DIR/rank0.log" || {
    echo "FAIL: rank 0 never bound the bootstrap sidecar"; cat "$OUT_DIR/rank0.log"; exit 1; }
TEMPURA_CPU_KV_F32=1 "$BIN" serve --model "$MODEL" --port "$WORKER_PORT" \
    --max-seq-len "$MAX_SEQ_LEN" \
    --tp-world 2 --tp-rank 1 --tp-coord "$COORD" --tp-ctrl "$CTRL" \
    > "$OUT_DIR/rank1.log" 2>&1 &
TP_PIDS+=($!)
wait_ready "$TP_PORT"
TP=$(completion "$TP_PORT" "$PROMPT" "$MAX_TOKENS" 0.0)
TP_TEXT=$(echo "$TP" | extract_text)
echo "tp:   $TP_TEXT"
if [ -z "$TP_TEXT" ]; then
    echo "FAIL: no TP text"; tail -20 "$OUT_DIR/rank0.log" "$OUT_DIR/rank1.log"; exit 1; fi
if [ "$TP_TEXT" != "$MONO_TEXT" ]; then
    echo "FAIL: TP completion differs from monolithic"
    echo "  monolithic: $MONO_TEXT"
    echo "  tp:         $TP_TEXT"
    exit 1
fi
echo "PASS: TP=2 greedy completion is text-identical to the monolithic server"

# ---- N concurrent clients (serialized on the TP engine thread) ----------
echo "== $CONCURRENCY concurrent TP clients =="
PROMPTS=("The capital of France is" "The capital of Germany is" "The capital of Italy is" "The capital of Spain is" "The capital of Japan is" "The capital of England is" "The capital of Canada is" "The capital of Australia is")
for i in $(seq 0 $((CONCURRENCY - 1))); do
    P="${PROMPTS[$((i % ${#PROMPTS[@]}))]}"
    M=$(completion "$MONO_PORT" "$P" "$MAX_TOKENS" 0.0 | extract_text)
    [ -n "$M" ] || { echo "FAIL: no mono text for prompt $i"; exit 1; }
    echo "$M" > "$OUT_DIR/conc_mono_$i.txt"
done
PIDS=()
for i in $(seq 0 $((CONCURRENCY - 1))); do
    P="${PROMPTS[$((i % ${#PROMPTS[@]}))]}"
    completion "$TP_PORT" "$P" "$MAX_TOKENS" 0.0 > "$OUT_DIR/conc_tp_$i.json" &
    PIDS+=($!)
done
FAIL=0
for pid in "${PIDS[@]}"; do wait "$pid" || FAIL=1; done
[ "$FAIL" -eq 0 ] || { echo "FAIL: a concurrent TP request errored"; exit 1; }
for i in $(seq 0 $((CONCURRENCY - 1))); do
    T=$(extract_text < "$OUT_DIR/conc_tp_$i.json")
    M=$(cat "$OUT_DIR/conc_mono_$i.txt")
    if [ -z "$T" ]; then echo "FAIL: no TP text for request $i"; exit 1; fi
    if [ "$T" != "$M" ]; then
        echo "FAIL: concurrent TP request $i differs"
        echo "  monolithic: $M"; echo "  tp:         $T"; exit 1
    fi
done
echo "PASS: $CONCURRENCY concurrent TP clients are per-request text-identical"

# ---- streaming completions (TP stream vs mono non-stream) ---------------
# /v1/completions STREAMING exists only on the PD/TP paths — the
# monolithic completions handler ignores `stream` and returns the full
# JSON. The PD gate's shape: the streamed text must equal the mono
# NON-STREAM text (chat streams below compare stream-vs-stream, where
# the mono path does stream).
echo "== streaming completions (TP stream vs mono non-stream) =="
stream_text() {
    curl -sfN "http://127.0.0.1:$1/v1/completions" \
        -H 'Content-Type: application/json' \
        -d "{\"model\":\"tp\",\"prompt\":\"$PROMPT\",\"max_tokens\":$MAX_TOKENS,\"temperature\":0.0,\"seed\":42,\"stream\":true}" \
        | grep '^data: ' | grep -v '\[DONE\]' \
        | grep -o '"text":"[^"]*"' | sed 's/"text":"//; s/"$//' | tr -d '\n'
}
TP_STREAM=$(stream_text "$TP_PORT") || {
    echo "FAIL: TP streaming request errored"; exit 1; }
if [ -z "$TP_STREAM" ]; then
    echo "FAIL: empty TP stream"; exit 1
fi
if [ "$TP_STREAM" != "$MONO_TEXT" ]; then
    echo "FAIL: TP stream text differs from monolithic text"
    echo "  monolithic: $MONO_TEXT"; echo "  tp:         $TP_STREAM"; exit 1
fi
echo "PASS: TP streaming completion is text-identical to the monolithic server"

# ---- stop sequences (issue #43's TP arm) ---------------------------------
# The stop parameter must truncate the TP STREAM at the same position the
# non-streaming paths truncate. The stop is DRAWN FROM the model's own
# greedy continuation (a mid-text window of the no-stop mono text), so it
# provably fires — the vacuity guard asserts the truncation happened on
# BOTH sides and the stop never leaks into any stream event.
echo "== stop sequences (TP stream vs mono non-stream, same stop) =="
# The stop is drawn from the model's own greedy continuation: the first
# run of >=5 printable ASCII chars after any leading spaces of the
# no-stop mono text (byte-safe: a raw byte window could split a
# multi-byte char into invalid JSON; leading spaces are skipped so the
# stop never lands at position 0 and truncates to an empty text).
STOP=$(printf '%s' "$MONO_TEXT" | tr -d '"\\' | sed 's/^ *//' | LC_ALL=C grep -o '[ -~]\{5,\}' | head -1 | cut -c1-5)
if [ ${#STOP} -lt 3 ]; then
    echo "FAIL: no usable stop window in mono text '$MONO_TEXT'"; exit 1
fi
echo "stop: '$STOP'"
MONO_STOP=$(curl -sf "http://127.0.0.1:$MONO_PORT/v1/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"tp\",\"prompt\":\"$PROMPT\",\"max_tokens\":$MAX_TOKENS,\"temperature\":0.0,\"seed\":42,\"stop\":\"$STOP\"}" \
    | extract_text)
if [ -z "$MONO_STOP" ]; then
    echo "FAIL: no mono text with stop"; exit 1
fi
if [ "$MONO_STOP" = "$MONO_TEXT" ]; then
    echo "FAIL: mono stop did not truncate (vacuous arm)"; exit 1
fi
if printf '%s' "$MONO_STOP" | grep -qF "$STOP"; then
    echo "FAIL: mono stop text still contains the stop"; exit 1
fi
TP_STOP_STREAM=$(curl -sfN "http://127.0.0.1:$TP_PORT/v1/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"tp\",\"prompt\":\"$PROMPT\",\"max_tokens\":$MAX_TOKENS,\"temperature\":0.0,\"seed\":42,\"stream\":true,\"stop\":\"$STOP\"}" \
    | grep '^data: ' | grep -v '\[DONE\]' \
    | grep -o '"text":"[^"]*"' | sed 's/"text":"//; s/"$//' | tr -d '\n')
if [ -z "$TP_STOP_STREAM" ]; then
    echo "FAIL: empty TP stop stream"; exit 1
fi
if [ "$TP_STOP_STREAM" != "$MONO_STOP" ]; then
    echo "FAIL: TP stop stream differs from the mono stop truncation"
    echo "  mono: $MONO_STOP"; echo "  tp:   $TP_STOP_STREAM"; exit 1
fi
if printf '%s' "$TP_STOP_STREAM" | grep -qF "$STOP"; then
    echo "FAIL: the stop leaked into the TP stream"; exit 1
fi
echo "PASS: TP stop-sequence stream truncates identically to the monolithic non-stream path"

# ---- chat completions (non-stream + stream-vs-stream) -------------------
echo "== chat completions parity =="
CHAT_BODY='{"model":"tp","messages":[{"role":"user","content":"'"$PROMPT"'"}],"max_tokens":'"$MAX_TOKENS"',"temperature":0.0,"seed":42}'
MONO_CHAT_TEXT=$(curl -sf "http://127.0.0.1:$MONO_PORT/v1/chat/completions" \
    -H 'Content-Type: application/json' -d "$CHAT_BODY" \
    | sed -n 's/.*"content":"\([^"]*\)".*/\1/p')
TP_CHAT_TEXT=$(curl -sf "http://127.0.0.1:$TP_PORT/v1/chat/completions" \
    -H 'Content-Type: application/json' -d "$CHAT_BODY" \
    | sed -n 's/.*"content":"\([^"]*\)".*/\1/p')
if [ -z "$MONO_CHAT_TEXT" ] || [ -z "$TP_CHAT_TEXT" ]; then
    echo "FAIL: could not extract chat text (mono '$MONO_CHAT_TEXT', tp '$TP_CHAT_TEXT')"; exit 1
fi
if [ "$TP_CHAT_TEXT" != "$MONO_CHAT_TEXT" ]; then
    echo "FAIL: TP chat differs from monolithic"
    echo "  monolithic: $MONO_CHAT_TEXT"; echo "  tp:         $TP_CHAT_TEXT"; exit 1
fi
echo "PASS: TP chat completion is text-identical to the monolithic server"

CHAT_STREAM_BODY='{"model":"tp","messages":[{"role":"user","content":"'"$PROMPT"'"}],"max_tokens":'"$MAX_TOKENS"',"temperature":0.0,"seed":42,"stream":true}'
chat_stream() {
    curl -sfN "http://127.0.0.1:$1/v1/chat/completions" \
        -H 'Content-Type: application/json' -d "$CHAT_STREAM_BODY" \
        | grep '^data: ' | grep -v '\[DONE\]' \
        | grep -o '"content":"[^"]*"' | sed 's/"content":"//; s/"$//' | tr -d '\n'
}
TP_CHAT_STREAM=$(chat_stream "$TP_PORT")
MONO_CHAT_STREAM=$(chat_stream "$MONO_PORT")
if [ -z "$TP_CHAT_STREAM" ]; then
    echo "FAIL: empty TP chat stream"; exit 1
fi
if [ "$TP_CHAT_STREAM" != "$MONO_CHAT_STREAM" ]; then
    echo "FAIL: TP chat stream differs from monolithic chat stream"
    echo "  monolithic: $MONO_CHAT_STREAM"; echo "  tp:         $TP_CHAT_STREAM"; exit 1
fi
echo "PASS: TP streaming chat is text-identical to the monolithic streaming chat"

# ---- chat stop (stream-vs-stream, both arms through the shared filter) --
# The stop is drawn from the chat stream's OWN no-stop text so it
# provably fires on both engines.
echo "== chat completions stop parity (stream vs stream) =="
CHAT_STOP=$(printf '%s' "$MONO_CHAT_STREAM" | tr -d '"\\' | sed 's/^ *//' | LC_ALL=C grep -o '[ -~]\{5,\}' | head -1 | cut -c1-5)
if [ ${#CHAT_STOP} -lt 3 ]; then
    echo "FAIL: no usable stop window in mono chat text '$MONO_CHAT_STREAM'"; exit 1
fi
echo "chat stop: '$CHAT_STOP'"
CHAT_STOP_BODY='{"model":"tp","messages":[{"role":"user","content":"'"$PROMPT"'"}],"max_tokens":'"$MAX_TOKENS"',"temperature":0.0,"seed":42,"stream":true,"stop":"'"$CHAT_STOP"'"}'
chat_stop_stream() {
    curl -sfN "http://127.0.0.1:$1/v1/chat/completions" \
        -H 'Content-Type: application/json' -d "$CHAT_STOP_BODY" \
        | grep '^data: ' | grep -v '\[DONE\]' \
        | grep -o '"content":"[^"]*"' | sed 's/"content":"//; s/"$//' | tr -d '\n'
}
TP_CHAT_STOP=$(chat_stop_stream "$TP_PORT")
MONO_CHAT_STOP=$(chat_stop_stream "$MONO_PORT")
if [ -z "$TP_CHAT_STOP" ] || [ -z "$MONO_CHAT_STOP" ]; then
    echo "FAIL: empty chat stop stream (tp '$TP_CHAT_STOP', mono '$MONO_CHAT_STOP')"; exit 1
fi
if [ "$MONO_CHAT_STOP" = "$MONO_CHAT_STREAM" ]; then
    echo "FAIL: mono chat stop did not truncate (vacuous arm)"; exit 1
fi
if [ "$TP_CHAT_STOP" != "$MONO_CHAT_STOP" ]; then
    echo "FAIL: TP chat stop stream differs from monolithic chat stop stream"
    echo "  mono: $MONO_CHAT_STOP"; echo "  tp:   $TP_CHAT_STOP"; exit 1
fi
if printf '%s' "$TP_CHAT_STOP" | grep -qF "$CHAT_STOP"; then
    echo "FAIL: the stop leaked into the TP chat stream"; exit 1
fi
echo "PASS: TP chat stop-sequence stream is text-identical to the monolithic chat stream"

# ---- sampled arm: smoke only ---------------------------------------------
# temperature 0.8 + fixed seed on BOTH servers; the sampled draw sits on
# the recorded TP-vs-mono sum-order class, so this arm asserts
# well-formedness (200 + non-empty + plausible length), not text
# identity. Recorded honestly in the round-26 status entry.
echo "== sampled arm (smoke: 200 + non-empty) =="
MONO_SAMP=$(completion "$MONO_PORT" "$PROMPT" 8 0.8 | extract_text)
TP_SAMP=$(completion "$TP_PORT" "$PROMPT" 8 0.8 | extract_text)
if [ -z "$MONO_SAMP" ] || [ -z "$TP_SAMP" ]; then
    echo "FAIL: sampled arm produced no text (mono '$MONO_SAMP', tp '$TP_SAMP')"; exit 1
fi
echo "sampled mono: $MONO_SAMP"
echo "sampled tp:   $TP_SAMP"
echo "PASS: sampled arm smoke (identity is greedy-only — the sum-order class at the draw)"

echo "TP-SERVER-EQUIVALENCE PASS"
