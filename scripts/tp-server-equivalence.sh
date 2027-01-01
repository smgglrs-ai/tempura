#!/usr/bin/env bash
# TP round 26 SERVER equivalence gate — REDESIGNED #51 (the near-tie
# treatment, 2027-01-01). The standing RED's finding (1) — TP-vs-mono
# free-running greedy TEXT identity — was the WRONG bar for engines
# that differ in f32 association by design (round 23: the sharded
# forward is bit-exact vs its own order-faithful reference, NEVER vs
# the monolithic fold; one argmax flip at a near-tie free-runs into a
# different continuation — the "edge of chaos" ruling, 2026-10-29; org
# AGENTS practice 4: teacher-forced ppl + agreement metrics are the
# right bar). The org-law treatment applied to the server shape per
# the R8 disposition (issue #51):
#   - LIKE-FOR-LIKE text arms: every text-identity assertion compares
#     the TP server against ITSELF — solo-TP per-request reference vs
#     concurrent / streaming / stop / chat arms (the isolation
#     contract the arms document) — plus a determinism arm (same
#     prompt twice -> byte-identical; the near-tie class is
#     deterministic per tree, so TP-vs-TP identity is a real bar).
#   - THE CROSS-ENGINE CLAIM lives in a TEACHER-FORCED anchor
#     (tp_gate --tf): nll of a fixed token sequence + per-position
#     argmax agreement + the near-tie decomposition of every
#     divergence. TP-vs-mono free-running text divergences are
#     recorded INFORMATIONALLY (arm 10), never asserted.
# Finding (2) — the intermittent RING_AG_STALL — is fixed by the
# serving flush grace (server/src/tp.rs, TEMPURA_TP_FLUSH_GRACE_MS=0
# bisects to the round-26 single-pass behavior). This gate FAILS
# CLOSED on any stall: a stalled request hangs to the 300 s request
# timeout, then errors.
#
# Arms:
#   1. monolithic reference (TEMPURA_CPU_KV_F32=1 — the TP v1
#      contiguous-KV path rejects use_f16_kv, so BOTH engines run the
#      f32 storage class; the knob isolates sharding effects, round 26)
#   2. TP=2: rank 0 (HTTP) + rank 1 (worker), greedy completions per
#      prompt — the per-request solo reference
#   3. TP determinism: prompt 0 re-run -> byte-identical (the hard arm)
#   4. N concurrent clients (serialized on the TP engine thread — v1
#      single-session-per-step) -> per-request text == the solo
#      reference (like-for-like association)
#   5. streaming completions: TP stream vs TP non-stream
#   6. stop sequences: TP stop stream == the solo text's prefix at the
#      stop (drawn from the TP server's OWN text so it provably fires;
#      vacuity guards: truncation happened, stop never leaks)
#   7. chat non-stream vs chat stream-vs-stream (both TP)
#   8. chat stop (stream vs stream, both TP)
#   9. sampled arm: temperature 0.8 + fixed seed — smoke only (200 +
#      non-empty + same token count class); text identity is
#      greedy-only (the sampled draw amplifies the recorded sum-order
#      class)
#  10. INFORMATIONAL: TP-vs-mono greedy text divergences (the
#      near-tie class — the anchor holds the bar)
#  11. THE ANCHOR: tp_gate --tf teacher-forced mono vs TP=2 — nll band
#      + argmax agreement + near-tie decomposition; rank-vs-rank
#      bit-identity
#
# Usage: scripts/tp-server-equivalence.sh [model.gguf]
# Env: MODEL, PROMPT (overrides prompt 0), MAX_TOKENS, CONCURRENCY,
# PROFILE, PORT_BASE.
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
TF_PORT=$((PORT_BASE + 12))
MAX_TOKENS="${MAX_TOKENS:-24}"
CONCURRENCY="${CONCURRENCY:-3}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-4096}"

# The 8-prompt standing set (round 26): prompt 2 ("The capital of Italy
# is") is the recorded near-tie prompt (issue #51 finding 1) — the set
# EXERCISES the near-tie class instead of avoiding it; under the
# like-for-like bar its TP-vs-mono divergence is expected and recorded
# by arm 10.
PROMPTS=("The capital of France is" "The capital of Germany is" "The capital of Italy is" "The capital of Spain is" "The capital of Japan is" "The capital of England is" "The capital of Canada is" "The capital of Australia is")
if [ -n "${PROMPT:-}" ]; then PROMPTS[0]="$PROMPT"; fi
NPROMPTS=${#PROMPTS[@]}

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
for i in $(seq 0 $((NPROMPTS - 1))); do
    M=$(completion "$MONO_PORT" "${PROMPTS[$i]}" "$MAX_TOKENS" 0.0 | extract_text)
    [ -n "$M" ] || { echo "FAIL: no mono text for prompt $i"; exit 1; }
    echo "$M" > "$OUT_DIR/mono_$i.txt"
    echo "mono[$i]: $M"
done
MONO_TEXT=$(cat "$OUT_DIR/mono_0.txt")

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

# ---- arm 2: solo-TP greedy per prompt (the per-request reference) ------
for i in $(seq 0 $((NPROMPTS - 1))); do
    T=$(completion "$TP_PORT" "${PROMPTS[$i]}" "$MAX_TOKENS" 0.0 | extract_text)
    [ -n "$T" ] || { echo "FAIL: no TP text for prompt $i"; tail -20 "$OUT_DIR/rank0.log" "$OUT_DIR/rank1.log"; exit 1; }
    echo "$T" > "$OUT_DIR/tp_solo_$i.txt"
    echo "tp_solo[$i]: $T"
done
TP0=$(cat "$OUT_DIR/tp_solo_0.txt")
echo "PASS: TP=2 solo greedy completions on all $NPROMPTS prompts"

# ---- arm 3: TP determinism (same prompt twice, fresh session) ----------
T=$(completion "$TP_PORT" "${PROMPTS[0]}" "$MAX_TOKENS" 0.0 | extract_text)
[ -n "$T" ] || { echo "FAIL: no TP text on the determinism re-run"; exit 1; }
if [ "$T" != "$TP0" ]; then
    echo "FAIL: TP greedy is not deterministic across requests"
    echo "  first:  $TP0"; echo "  repeat: $T"; exit 1
fi
echo "PASS: TP greedy determinism (same prompt twice -> byte-identical)"

# ---- arm 4: N concurrent clients (serialized on the TP engine thread) --
echo "== $CONCURRENCY concurrent TP clients =="
PIDS=()
for i in $(seq 0 $((CONCURRENCY - 1))); do
    P="${PROMPTS[$((i % NPROMPTS))]}"
    completion "$TP_PORT" "$P" "$MAX_TOKENS" 0.0 > "$OUT_DIR/conc_tp_$i.json" &
    PIDS+=($!)
done
FAIL=0
for pid in "${PIDS[@]}"; do wait "$pid" || FAIL=1; done
[ "$FAIL" -eq 0 ] || { echo "FAIL: a concurrent TP request errored"; exit 1; }
for i in $(seq 0 $((CONCURRENCY - 1))); do
    T=$(extract_text < "$OUT_DIR/conc_tp_$i.json")
    M=$(cat "$OUT_DIR/tp_solo_$((i % NPROMPTS)).txt")
    if [ -z "$T" ]; then echo "FAIL: no TP text for request $i"; exit 1; fi
    if [ "$T" != "$M" ]; then
        echo "FAIL: concurrent TP request $i differs from the solo reference"
        echo "  solo:       $M"; echo "  concurrent: $T"; exit 1
    fi
done
echo "PASS: $CONCURRENCY concurrent TP clients are per-request text-identical to the solo reference"

# ---- arm 5: streaming completions (TP stream vs TP non-stream) ---------
# STREAM-vs-NON-STREAM on the SAME engine (like-for-like association);
# the pd round-16 lesson (never compare a stream against a different
# engine's stream shape) is preserved by keeping both sides TP.
stream_text() {
    curl -sfN "http://127.0.0.1:$1/v1/completions" \
        -H 'Content-Type: application/json' \
        -d "{\"model\":\"tp\",\"prompt\":\"$2\",\"max_tokens\":$MAX_TOKENS,\"temperature\":0.0,\"seed\":42,\"stream\":true}" \
        | grep '^data: ' | grep -v '\[DONE\]' \
        | grep -o '"text":"[^"]*"' | sed 's/"text":"//; s/"$//' | tr -d '\n'
}
TP_STREAM=$(stream_text "$TP_PORT" "${PROMPTS[0]}") || {
    echo "FAIL: TP streaming request errored"; exit 1; }
if [ -z "$TP_STREAM" ]; then
    echo "FAIL: empty TP stream"; exit 1
fi
if [ "$TP_STREAM" != "$TP0" ]; then
    echo "FAIL: TP stream text differs from the TP non-stream text"
    echo "  non-stream: $TP0"; echo "  stream:     $TP_STREAM"; exit 1
fi
echo "PASS: TP streaming completion is text-identical to the TP non-stream path"

# ---- arm 6: stop sequences (TP stop stream vs the solo text's prefix) --
# The stop is drawn from the model's own greedy continuation (the TP
# server's own text) so it provably fires; the truncation reference is
# the solo text's prefix at the stop's first occurrence (byte-safe: a
# raw byte window could split a multi-byte char into invalid JSON).
# POSITION-SAFE DRAW (#51): the window starts at char 13 — a window at
# the text's head can fire at position 0 (Qwen3's chat content opens
# with <think...), which truncates to an EMPTY stream and turns the
# arm vacuous; past the head the truncation is always non-empty.
draw_stop() {
    printf '%s' "$1" | cut -c13- | LC_ALL=C grep -o '[ -~]\{5,\}' | head -1 | cut -c1-5
}
expected_prefix() {
    python3 -c '
import sys
t, s = sys.argv[1], sys.argv[2]
i = t.find(s)
sys.stdout.write(t[:i] if i >= 0 else t)' "$1" "$2"
}
STOP=$(draw_stop "$TP0")
if [ ${#STOP} -lt 3 ]; then
    echo "FAIL: no usable stop window in TP text '$TP0'"; exit 1
fi
if ! printf '%s' "$TP0" | grep -qF "$STOP"; then
    echo "FAIL: the drawn stop '$STOP' does not occur in the TP text (vacuous arm)"; exit 1
fi
echo "stop: '$STOP'"
STOP_BODY=$(python3 -c '
import json, sys
print(json.dumps({"model": "tp", "prompt": sys.argv[1], "max_tokens": int(sys.argv[2]),
                  "temperature": 0.0, "seed": 42, "stream": True, "stop": sys.argv[3]}))' \
    "${PROMPTS[0]}" "$MAX_TOKENS" "$STOP")
TP_STOP_STREAM=$(curl -sfN "http://127.0.0.1:$TP_PORT/v1/completions" \
    -H 'Content-Type: application/json' -d "$STOP_BODY" \
    | grep '^data: ' | grep -v '\[DONE\]' \
    | grep -o '"text":"[^"]*"' | sed 's/"text":"//; s/"$//' | tr -d '\n' || true)
EXPECTED_STOP=$(expected_prefix "$TP0" "$STOP")
if [ -z "$EXPECTED_STOP" ]; then
    echo "FAIL: the stop occurs at position 0 (vacuous arm — the draw must move past the head)"; exit 1
fi
if [ "$EXPECTED_STOP" = "$TP0" ]; then
    echo "FAIL: the drawn stop did not occur in the TP text (vacuous arm)"; exit 1
fi
if [ "$TP_STOP_STREAM" != "$EXPECTED_STOP" ]; then
    echo "FAIL: TP stop stream differs from the solo text's stop truncation"
    echo "  expected: $EXPECTED_STOP"; echo "  tp:       $TP_STOP_STREAM"; exit 1
fi
if printf '%s' "$TP_STOP_STREAM" | grep -qF "$STOP"; then
    echo "FAIL: the stop leaked into the TP stream"; exit 1
fi
echo "PASS: TP stop-sequence stream truncates exactly at the solo text's stop occurrence"

# ---- arm 7: chat completions (non-stream vs stream, both TP) -----------
CHAT_BODY='{"model":"tp","messages":[{"role":"user","content":"'"${PROMPTS[0]}"'"}],"max_tokens":'"$MAX_TOKENS"',"temperature":0.0,"seed":42}'
TP_CHAT_TEXT=$(curl -sf "http://127.0.0.1:$TP_PORT/v1/chat/completions" \
    -H 'Content-Type: application/json' -d "$CHAT_BODY" \
    | sed -n 's/.*"content":"\([^"]*\)".*/\1/p')
if [ -z "$TP_CHAT_TEXT" ]; then
    echo "FAIL: could not extract TP chat text"; exit 1
fi
chat_stream() {
    curl -sfN "http://127.0.0.1:$1/v1/chat/completions" \
        -H 'Content-Type: application/json' -d "$CHAT_STREAM_BODY" \
        | grep '^data: ' | grep -v '\[DONE\]' \
        | grep -o '"content":"[^"]*"' | sed 's/"content":"//; s/"$//' | tr -d '\n' || true
}
# the stream body = the non-stream body + stream:true (built via python3
# so the prompt needs no JSON escaping)
CHAT_STREAM_BODY=$(python3 -c '
import json, sys
b = json.loads(sys.argv[1])
b["stream"] = True
print(json.dumps(b))' "$CHAT_BODY")
TP_CHAT_STREAM=$(chat_stream "$TP_PORT")
if [ -z "$TP_CHAT_STREAM" ]; then
    echo "FAIL: empty TP chat stream"; exit 1
fi
if [ "$TP_CHAT_STREAM" != "$TP_CHAT_TEXT" ]; then
    echo "FAIL: TP chat stream differs from TP chat non-stream"
    echo "  non-stream: $TP_CHAT_TEXT"; echo "  stream:     $TP_CHAT_STREAM"; exit 1
fi
echo "PASS: TP streaming chat is text-identical to the TP non-stream chat"

# ---- arm 8: chat stop (stream vs stream, both TP) ----------------------
# The stop is drawn from the chat stream's OWN no-stop text so it
# provably fires; the truncation reference is the same prefix rule.
CHAT_STOP=$(draw_stop "$TP_CHAT_STREAM")
if [ ${#CHAT_STOP} -lt 3 ]; then
    echo "FAIL: no usable stop window in TP chat text '$TP_CHAT_STREAM'"; exit 1
fi
if ! printf '%s' "$TP_CHAT_STREAM" | grep -qF "$CHAT_STOP"; then
    echo "FAIL: the drawn chat stop '$CHAT_STOP' does not occur in the chat text (vacuous arm)"; exit 1
fi
echo "chat stop: '$CHAT_STOP'"
CHAT_STOP_BODY=$(python3 -c '
import json, sys
b = json.loads(sys.argv[1])
b["stream"] = True
b["stop"] = sys.argv[2]
print(json.dumps(b))' "$CHAT_BODY" "$CHAT_STOP")
chat_stop_stream() {
    curl -sfN "http://127.0.0.1:$1/v1/chat/completions" \
        -H 'Content-Type: application/json' -d "$CHAT_STOP_BODY" \
        | grep '^data: ' | grep -v '\[DONE\]' \
        | grep -o '"content":"[^"]*"' | sed 's/"content":"//; s/"$//' | tr -d '\n' || true
}
TP_CHAT_STOP=$(chat_stop_stream "$TP_PORT")
EXPECTED_CHAT_STOP=$(expected_prefix "$TP_CHAT_STREAM" "$CHAT_STOP")
if [ -z "$EXPECTED_CHAT_STOP" ]; then
    echo "FAIL: the chat stop occurs at position 0 (vacuous arm — the draw must move past the head)"; exit 1
fi
if [ "$EXPECTED_CHAT_STOP" = "$TP_CHAT_STREAM" ]; then
    echo "FAIL: the drawn chat stop did not occur (vacuous arm)"; exit 1
fi
if [ "$TP_CHAT_STOP" != "$EXPECTED_CHAT_STOP" ]; then
    echo "FAIL: TP chat stop stream differs from the expected truncation"
    echo "  expected: $EXPECTED_CHAT_STOP"; echo "  tp:       $TP_CHAT_STOP"; exit 1
fi
if printf '%s' "$TP_CHAT_STOP" | grep -qF "$CHAT_STOP"; then
    echo "FAIL: the stop leaked into the TP chat stream"; exit 1
fi
echo "PASS: TP chat stop-sequence stream truncates exactly at the first occurrence"

# ---- arm 9: sampled arm (smoke only) ------------------------------------
# temperature 0.8 + fixed seed on BOTH servers; the sampled draw sits on
# the recorded TP-vs-mono sum-order class, so this arm asserts
# well-formedness (200 + non-empty + plausible length), not text
# identity. Recorded honestly in the round-26 status entry.
echo "== sampled arm (smoke: 200 + non-empty) =="
MONO_SAMP=$(completion "$MONO_PORT" "${PROMPTS[0]}" 8 0.8 | extract_text)
TP_SAMP=$(completion "$TP_PORT" "${PROMPTS[0]}" 8 0.8 | extract_text)
if [ -z "$MONO_SAMP" ] || [ -z "$TP_SAMP" ]; then
    echo "FAIL: sampled arm produced no text (mono '$MONO_SAMP', tp '$TP_SAMP')"; exit 1
fi
echo "sampled mono: $MONO_SAMP"
echo "sampled tp:   $TP_SAMP"
echo "PASS: sampled arm smoke (identity is greedy-only — the sum-order class at the draw)"

# ---- arm 10: TP-vs-mono free-running text (INFORMATIONAL) --------------
# The near-tie class (issue #51 finding 1): the two engines differ in
# f32 association BY DESIGN, so greedy text diverges exactly when a
# near-tie flips — deterministic per tree+prompt, expected, and NEVER
# asserted here. The teacher-forced anchor (arm 11) holds the
# cross-engine bar; this record documents the free-running face of the
# class for the issue trail.
echo "== TP-vs-mono greedy text (informational — the association near-tie class) =="
NEAR_TIE=0
for i in $(seq 0 $((NPROMPTS - 1))); do
    M=$(cat "$OUT_DIR/mono_$i.txt")
    T=$(cat "$OUT_DIR/tp_solo_$i.txt")
    if [ "$M" != "$T" ]; then
        NEAR_TIE=$((NEAR_TIE + 1))
        echo "  prompt $i DIVERGES (the near-tie free-run class):"
        echo "    mono: $M"
        echo "    tp:   $T"
    fi
done
echo "  $NEAR_TIE of $NPROMPTS prompts diverge (deterministic per tree; the anchor is the cross-engine bar)"

# ---- arm 11: THE TEACHER-FORCED ANCHOR (tp_gate mono vs TP=2) ----------
# The cross-engine claim under the org-law bar: teacher-forced nll of a
# fixed pseudo-token sequence + per-position argmax agreement + the
# near-tie decomposition of every divergence. The QUANTIZED arms match
# the serving path (mono = forward_quantized; TP = sharded quant).
echo "== teacher-forced anchor (tp_gate mono vs TP=2: nll band + agreement) =="
TFBIN="target/$PROFILE/examples/tp_gate"
cargo build -q -p tempura-engine --features nixl --example tp_gate $([ "$PROFILE" = release ] && echo --release)
TF_TOKENS="${TF_TOKENS:-128}"
TF_STEPS="${TF_STEPS:-160}"
"$TFBIN" mono --model "$MODEL" --tokens "$TF_TOKENS" --tf "$TF_STEPS" --quant --bench 0 --decode 0 \
    > "$OUT_DIR/tf_mono.log" 2>&1
grep -q "TP-GATE TF mono" "$OUT_DIR/tf_mono.log" || {
    echo "FAIL: the tp_gate mono --tf leg produced no anchor"; cat "$OUT_DIR/tf_mono.log"; exit 1; }
"$TFBIN" coord --world 2 --port "$TF_PORT" > "$OUT_DIR/tf_coord.log" 2>&1 &
TP_PIDS+=($!)
sleep 1
for r in 0 1; do
    "$TFBIN" rank --rank "$r" --world 2 --coord 127.0.0.1:$TF_PORT \
        --model "$MODEL" --tokens "$TF_TOKENS" --decode 0 --bench 0 --quant --tf "$TF_STEPS" \
        > "$OUT_DIR/tf_rank$r.log" 2>&1 &
    TP_PIDS+=($!)
done
DEADLINE=$((SECONDS + 600))
while (( SECONDS < DEADLINE )); do
    n_alive=0
    for p in "${TP_PIDS[@]: -2}"; do kill -0 "$p" 2>/dev/null && n_alive=$((n_alive + 1)); done
    (( n_alive == 0 )) && break
    sleep 2
done
if (( SECONDS >= DEADLINE )); then
    echo "FAIL: the tp_gate --tf ranks timed out"; tail -30 "$OUT_DIR"/tf_rank*.log; exit 1
fi
for r in 0 1; do
    grep -q "TP-GATE TF rank" "$OUT_DIR/tf_rank$r.log" || {
        echo "FAIL: the tp_gate rank $r --tf leg produced no anchor"; cat "$OUT_DIR/tf_rank$r.log"; exit 1; }
done
python3 scripts/tp-tf-compare.py "$OUT_DIR/tf_mono.log" "$OUT_DIR/tf_rank0.log" "$OUT_DIR/tf_rank1.log"

echo "TP-SERVER-EQUIVALENCE PASS"
