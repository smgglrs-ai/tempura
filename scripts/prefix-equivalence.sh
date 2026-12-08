#!/usr/bin/env bash
# THE serving prefix-cache equivalence gate (multi-turn KV reuse).
#
# The property: a multi-turn conversation whose earlier turns were
# served on a warm prefix cache produces EXACTLY the completion text of
# the same conversation served cold (full re-prefill).  Reuse must be
# bit-identical to recompute -- the cached KV snapshot is the device
# truth synced at prefill completion and reseeded through the same
# dtype-cast path the append uses.
#
#   arm WARM: one server (prefix cache ON by default).  Turn 1 of a
#             conversation is served, then turn 2 (the full history +
#             a new user message).  Turn 2's output is captured; the
#             server log must contain a "prefix cache hit" line for
#             turn 2 (otherwise the comparison is vacuous).
#   arm COLD: a fresh server with TEMPURA_NO_PREFIX_CACHE=1 serves ONLY
#             turn 2's full conversation.
#
# PASS = byte-identical turn-2 completions + the observed reuse.
#
# Usage: bash scripts/prefix-equivalence.sh           (run ON fishtank)
#        MODEL=... bash scripts/prefix-equivalence.sh
set -uo pipefail

cd "$(dirname "$0")/.."

MODEL="${MODEL:-$HOME/.cache/tempura/models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf}"
PORT="${PORT:-8217}"
MAX_TOKENS="${MAX_TOKENS:-48}"
RUN=$(mktemp -d /tmp/opencode/prefix-equiv.XXXXXX)
SRV_PID=""

log() { echo "[prefix-equiv] $*"; }

cleanup() {
    if [ -n "$SRV_PID" ] && kill -0 "$SRV_PID" 2>/dev/null; then
        kill "$SRV_PID" 2>/dev/null || true
        wait "$SRV_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT

kill_leftovers() {
    for p in $(pgrep -f "tempura serve" 2>/dev/null); do
        kill "$p" 2>/dev/null || true
    done
    sleep 2
    for p in $(pgrep -f "tempura serve" 2>/dev/null); do
        kill -9 "$p" 2>/dev/null || true
    done
}

wait_ready() {
    for _ in $(seq 1 240); do
        curl -sf "http://127.0.0.1:$PORT/ready" >/dev/null 2>&1 && return 0
        sleep 1
    done
    return 1
}

[ -f "$MODEL" ] || { log "ERROR: model not found: $MODEL"; exit 1; }

SYSTEM="You are a concise technical assistant. Answer precisely."
USER1="Explain what a KV cache is in transformer inference and why it makes decoding fast."
USER2="Now explain how prefix caching lets a multi-turn conversation avoid re-prefilling earlier turns, and state one correctness requirement it must satisfy."

# chat completions with an explicit message history; greedy.
run_chat() {
    local port="$1" messages="$2" out="$3"
    PORT_PY="$port" python3 - "$messages" "$out" <<'PYEOF'
import json, os, sys, urllib.request
messages, out = sys.argv[1], sys.argv[2]
req = urllib.request.Request(
    "http://127.0.0.1:%s/v1/chat/completions" % os.environ["PORT_PY"],
    data=json.dumps({
        "model": "t",
        "messages": json.loads(messages),
        "max_tokens": int(os.environ.get("MAXT", "48")),
        "temperature": 0.0,
        "stream": False,
    }).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=600) as r:
    body = json.load(r)
text = body["choices"][0]["message"]["content"]
open(out, "w").write(text)
print("wrote %d chars" % len(text))
PYEOF
}

export MAXT="$MAX_TOKENS"

start_server() {
    local tag="$1"; shift
    log "starting server $tag"
    TEMPURA_ENGINE_DEBUG_TICKS=1 \
        ./target/release/tempura serve \
        --model "$MODEL" --port "$PORT" --device cuda \
        --max-seq-len 8192 \
        --request-timeout-secs 600 \
        "$@" \
        > "$RUN/serve-$tag.log" 2>&1 &
    SRV_PID=$!
    if ! wait_ready; then
        log "ERROR: server $tag never became ready; log tail:"
        tail -50 "$RUN/serve-$tag.log"
        exit 1
    fi
    log "server $tag ready (pid $SRV_PID)"
}

stop_server() {
    kill "$SRV_PID" 2>/dev/null || true
    for _ in $(seq 1 30); do
        kill -0 "$SRV_PID" 2>/dev/null || break
        sleep 1
    done
    kill -9 "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
    SRV_PID=""
}

kill_leftovers
cargo build -p tempura --features cuda || { log "ERROR: build failed"; exit 1; }

TURN1="[{\"role\":\"system\",\"content\":\"$SYSTEM\"},{\"role\":\"user\",\"content\":\"$USER1\"}]"

# ---- arm WARM: turn 1, then turn 2 on one prefix-cached server -------
start_server warm
run_chat "$PORT" "$TURN1" "$RUN/turn1.txt"
# capture turn 1's assistant reply to build the turn-2 history exactly
# (env vars, NOT shell expansion inside the quoted heredoc)
TURN2=$(SYSTEM="$SYSTEM" USER1="$USER1" USER2="$USER2" python3 - "$RUN/turn1.txt" <<'PYEOF'
import json, os, sys
reply = open(sys.argv[1]).read()
msgs = [
    {"role": "system", "content": os.environ["SYSTEM"]},
    {"role": "user", "content": os.environ["USER1"]},
    {"role": "assistant", "content": reply},
    {"role": "user", "content": os.environ["USER2"]},
]
print(json.dumps(msgs))
PYEOF
)
run_chat "$PORT" "$TURN2" "$RUN/warm.txt"

if ! grep -q "prefix cache hit" "$RUN/serve-warm.log"; then
    log "ERROR: no 'prefix cache hit' in the warm server log -- the comparison would be vacuous"
    grep -E "prefix|engine" "$RUN/serve-warm.log" | tail -20 || true
    exit 1
fi
log "warm server reused: $(grep -c 'prefix cache hit' "$RUN/serve-warm.log") hit(s)"

# ---- repeated prompt: the match caps at prompt_len-1, leaving a
# 1-token final prefill chunk (the wrapper-mode m=1 landmine -- fixed
# by the rewind path).  Must complete and stay byte-identical. --------
run_chat "$PORT" "$TURN2" "$RUN/repeat.txt"
if cmp -s "$RUN/warm.txt" "$RUN/repeat.txt"; then
    log "repeat-prompt arm: identical (rewind path exercised)"
else
    log "FAIL: repeated identical prompt diverged"
    exit 1
fi

stop_server

# ---- arm COLD: turn 2 only, cache disabled ----------------------------
start_server cold
run_chat "$PORT" "$TURN2" "$RUN/cold.txt"
stop_server

if cmp -s "$RUN/warm.txt" "$RUN/cold.txt"; then
    log "PASS: warm-cache turn-2 completion is byte-identical to the cold full prefill"
    log "       ($(wc -c < "$RUN/warm.txt") bytes)"
    exit 0
else
    log "FAIL: outputs differ"
    diff "$RUN/warm.txt" "$RUN/cold.txt" | head -20 || true
    exit 1
fi
