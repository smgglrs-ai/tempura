#!/usr/bin/env bash
# p24 round 13: HYDRATION-TIMEOUT REGRESSION GATE.
#
# The UPDATE 12 hard limit: PD requests whose prefill exceeded the fixed
# 120 s HYDRATION_TIMEOUT FAILED where the monolithic server succeeds
# (~>=2000-token prompts on the measured host). Round 13 makes the budget
# DERIVED (120 s floor + 250 ms/token prefill allowance + the KV wire time
# at a conservative 8 MiB/s floor) with a --pd-hydration-timeout pin.
#
# This gate exercises all three paths:
#   (1) SUCCESS: a >=2100-real-token prompt (prefill well over 120 s on
#       the reference host) must COMPLETE on the PD path with the derived
#       timeout and match the monolithic server's completion text.
#   (2) FAIL FAST + LOUD: a pinned tiny timeout vs a prompt whose KV
#       transfer ALONE exceeds the budget must error IMMEDIATELY with the
#       clean message naming --pd-hydration-timeout (HTTP 503, no hang).
#   (3) WAITER TIMEOUT + LOUD: a pinned tiny timeout vs a prompt that
#       passes the fast check must time out at the waiter with the clean
#       message naming --pd-hydration-timeout (HTTP 504), not a raw
#       socket error.
#
# Usage: scripts/pd-timeout-regression.sh  (env: MODEL, TARGET_TOKENS,
#       TINY_TIMEOUT_SECS, ports)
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

TARGET_TOKENS="${TARGET_TOKENS:-2100}"
TINY_TIMEOUT_SECS="${TINY_TIMEOUT_SECS:-1}"
MONO_PORT=9841
DECODE_PORT=9842
PREFILL_PORT=9843
SIDECAR=127.0.0.1:9770
# the tiny-timeout trio gets its own sidecar + prefill so the part-1
# sender state cannot leak into the error-path parts
TINY_DECODE_PORT=9844
TINY_PREFILL_PORT=9845
TINY_SIDECAR=127.0.0.1:9771

cargo build --release -p tempura --features nixl
BIN=target/release/tempura
# part 1's prefills run minutes-long on purpose (that is the regression):
# the per-request HTTP timeout must not become a second, accidental gate
SERVER_TIMEOUT_ARGS=(--request-timeout-secs 3600)

OUT_DIR=$(mktemp -d /tmp/opencode/pd-timeout.XXXXXX)
PIDS=()
cleanup() {
    for pid in "${PIDS[@]:-}"; do
        kill "$pid" 2>/dev/null || true
    done
    rm -rf "$OUT_DIR"
}
trap cleanup EXIT

start_server() { # port, extra args..., logfile
    local port="$1"; shift
    local log="$1"; shift
    "$BIN" serve --model "$MODEL" --port "$port" "${SERVER_TIMEOUT_ARGS[@]}" "$@" \
        > "$OUT_DIR/$log" 2>&1 &
    PIDS+=($!)
    for _ in $(seq 1 240); do
        curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1 && return 0
        sleep 1
    done
    echo "FAIL: server on port $port never became healthy (see $OUT_DIR/$log)"
    exit 1
}

# ---- token calibration + prompts ----------------------------------------
# The word list packs at ~3.3 chars/token on gemma's SPM but ~4.7 on
# qwen's BPE — calibrate the ratio against the server's OWN /tokenize,
# then size each prompt (loop until the real count clears the target).
start_server "$MONO_PORT" mono.log

python3 - "$OUT_DIR" "$MONO_PORT" "$TARGET_TOKENS" <<'PY'
import json, sys, urllib.request
out, port = sys.argv[1], sys.argv[2]
words = ["hello","world","foo","bar","baz","qux","the","quick","brown","fox",
         "time","of","year","when","all","good","people","go","home","and",
         "rest","their","weary","heads","upon","soft","pillows","in","quiet","rooms"]

def make(chars):
    s = ""
    i = 0
    while len(s) < chars:
        s += words[i % len(words)] + " "
        i += 1
    return s

def ntok(text):
    req = urllib.request.Request(f'http://127.0.0.1:{port}/tokenize',
        data=json.dumps({'content': text}).encode(),
        headers={'Content-Type': 'application/json'})
    d = json.load(urllib.request.urlopen(req, timeout=120))
    return len(d.get('tokens') or d.get('token_ids'))

# calibrate chars/token on a sample
sample = make(20000)
ratio = len(sample) / ntok(sample)

def write_target(path, target):
    chars = int(target * ratio * 1.15)
    for _ in range(6):
        text = make(chars)
        n = ntok(text)
        if n >= target:
            open(path, "w").write(text)
            return n
        chars = int(chars * (target / n) * 1.15)
    raise SystemExit(f"could not reach {target} tokens for {path}")

n_long = write_target(f"{out}/long.txt", int(sys.argv[3]))
write_target(f"{out}/mid.txt", 800)    # KV transfer floor must exceed the tiny budget
write_target(f"{out}/small.txt", 128)  # passes the fast check; prefill outlasts it
print(f"calibrated {ratio:.2f} chars/token; long={n_long} tokens")
PY

count_tokens() { # file -> real token count via the mono server's /tokenize
    python3 - "$1" "$MONO_PORT" <<'PY'
import json, sys, urllib.request
content = open(sys.argv[1]).read()
req = urllib.request.Request(f'http://127.0.0.1:{sys.argv[2]}/tokenize',
    data=json.dumps({'content': content}).encode(),
    headers={'Content-Type': 'application/json'})
d = json.load(urllib.request.urlopen(req, timeout=120))
toks = d.get('tokens') or d.get('token_ids')
print(len(toks))
PY
}

post() { # port, prompt-file, max_tokens -> "http_code<TAB>body"
    local port="$1" file="$2" maxtok="$3"
    curl -s -o "$OUT_DIR/resp.json" -w '%{http_code}' \
        "http://127.0.0.1:$port/v1/completions" \
        -H 'Content-Type: application/json' \
        -d "{\"model\":\"pd\",\"prompt\":$(python3 -c "import json;print(json.dumps(open('$file').read()))"),\"max_tokens\":$maxtok,\"temperature\":0.0,\"seed\":42}"
    echo
    cat "$OUT_DIR/resp.json"
}

# ---- part 1: the >=2000-token prompt SUCCEEDS with the derived budget --
echo "== part 1: ${TARGET_TOKENS}-token prompt, derived hydration timeout =="
start_server "$DECODE_PORT" decode.log --pd-role decode \
    --pd-peer "127.0.0.1:$PREFILL_PORT" --pd-sidecar "$SIDECAR"
start_server "$PREFILL_PORT" prefill.log --pd-role prefill --pd-peer "$SIDECAR"

NTOK=$(count_tokens "$OUT_DIR/long.txt")
echo "long prompt: $NTOK real tokens"
if [ "$NTOK" -lt 2000 ]; then
    echo "FAIL: expected >=2000 real tokens (got $NTOK); raise TARGET_TOKENS"
    exit 1
fi

echo "  monolithic reference (prefill ${NTOK} tokens; this is the slow arm)..."
MONO=$(post "$MONO_PORT" "$OUT_DIR/long.txt" 8)
MONO_CODE=$(echo "$MONO" | head -1)
echo "  pd (derived budget: 120s floor + 250ms/token + wire)..."
PD=$(post "$DECODE_PORT" "$OUT_DIR/long.txt" 8)
PD_CODE=$(echo "$PD" | head -1)
echo "  http codes: mono=$MONO_CODE pd=$PD_CODE"

if [ "$MONO_CODE" != "200" ] || [ "$PD_CODE" != "200" ]; then
    echo "FAIL: expected both arms to succeed (mono=$MONO_CODE pd=$PD_CODE)"
    echo "  pd body: $(echo "$PD" | tail -1 | head -c 400)"
    exit 1
fi
MONO_TEXT=$(echo "$MONO" | tail -1 | sed -n 's/.*"text":"\([^"]*\)".*/\1/p')
PD_TEXT=$(echo "$PD" | tail -1 | sed -n 's/.*"text":"\([^"]*\)".*/\1/p')
if [ -z "$MONO_TEXT" ] || [ "$MONO_TEXT" != "$PD_TEXT" ]; then
    echo "FAIL: pd completion differs from monolithic"
    echo "  monolithic: $MONO_TEXT"
    echo "  pd:         $PD_TEXT"
    exit 1
fi
echo "PASS: ${NTOK}-token prompt completes on the PD path (derived timeout) and matches mono"
for pid in "${PIDS[@]}"; do kill "$pid" 2>/dev/null || true; done
PIDS=()

# ---- part 2: tiny pinned timeout, transfer floor exceeds it -> 503 fast -
# (fails BEFORE any trigger is sent — no prefill worker involved)
echo "== part 2: --pd-hydration-timeout $TINY_TIMEOUT_SECS + transfer floor > budget =="
start_server "$TINY_DECODE_PORT" tiny-decode.log --pd-role decode \
    --pd-peer "127.0.0.1:$TINY_PREFILL_PORT" --pd-sidecar "$TINY_SIDECAR" \
    --pd-hydration-timeout "$TINY_TIMEOUT_SECS"

T0=$SECONDS
FAST=$(post "$TINY_DECODE_PORT" "$OUT_DIR/mid.txt" 8)
FAST_CODE=$(echo "$FAST" | head -1)
FAST_BODY=$(echo "$FAST" | tail -1)
ELAPSED=$((SECONDS - T0))
echo "  http=$FAST_CODE elapsed=${ELAPSED}s"
echo "  body: ${FAST_BODY:0:300}"
if [ "$FAST_CODE" != "503" ]; then
    echo "FAIL: expected 503 fail-fast, got $FAST_CODE"
    exit 1
fi
if ! echo "$FAST_BODY" | grep -q -- '--pd-hydration-timeout'; then
    echo "FAIL: fail-fast error must name --pd-hydration-timeout"
    exit 1
fi
if ! echo "$FAST_BODY" | grep -q 'cannot cover the KV transfer'; then
    echo "FAIL: fail-fast error must explain the transfer-floor check"
    exit 1
fi
if [ "$ELAPSED" -ge 10 ]; then
    echo "FAIL: fail-fast took ${ELAPSED}s — it must be immediate, not a hang"
    exit 1
fi
echo "PASS: oversized-vs-budget request fails fast with the knob named (${ELAPSED}s)"

# ---- part 3: tiny pinned timeout, fast check passes, waiter times out --
# The prefill worker is a BLACKHOLE: it accepts the trigger and never
# answers, so the handoff provably cannot finish inside the budget while
# the fast check still passes (the small prompt's transfer floor is below
# it). The waiter must fire at the budget with the clean message naming
# the knob — deterministic on any host speed.
echo "== part 3: tiny timeout + blackhole prefill worker -> waiter timeout names the knob =="
# hand the port + sidecar over cleanly (the part-2 decode still holds them)
for pid in "${PIDS[@]}"; do kill "$pid" 2>/dev/null || true; done
PIDS=()
BLACKHOLE_PORT=9846
python3 - "$BLACKHOLE_PORT" <<'PY' &
import socket, sys, time
s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("127.0.0.1", int(sys.argv[1])))
s.listen(1)
c, _ = s.accept()
time.sleep(120)
PY
BLACKHOLE_PID=$!
PIDS+=("$BLACKHOLE_PID")
TINY_SIDECAR=127.0.0.1:9772
"$BIN" serve --model "$MODEL" --port "$TINY_DECODE_PORT" \
    --pd-role decode --pd-peer "127.0.0.1:$BLACKHOLE_PORT" --pd-sidecar "$TINY_SIDECAR" \
    --pd-hydration-timeout "$TINY_TIMEOUT_SECS" \
    > "$OUT_DIR/blackhole-decode.log" 2>&1 &
PIDS+=($!)
for _ in $(seq 1 240); do
    curl -sf "http://127.0.0.1:$TINY_DECODE_PORT/health" >/dev/null 2>&1 && break
    sleep 1
done

T0=$SECONDS
TO=$(post "$TINY_DECODE_PORT" "$OUT_DIR/small.txt" 8)
TO_CODE=$(echo "$TO" | head -1)
TO_BODY=$(echo "$TO" | tail -1)
ELAPSED=$((SECONDS - T0))
echo "  http=$TO_CODE elapsed=${ELAPSED}s"
echo "  body: ${TO_BODY:0:300}"
if [ "$TO_CODE" != "504" ]; then
    echo "FAIL: expected 504 gateway timeout, got $TO_CODE"
    exit 1
fi
if ! echo "$TO_BODY" | grep -q -- '--pd-hydration-timeout'; then
    echo "FAIL: timeout error must name --pd-hydration-timeout"
    exit 1
fi
if ! echo "$TO_BODY" | grep -q 'timed out'; then
    echo "FAIL: timeout error must say it timed out"
    exit 1
fi
# the waiter fires at the pinned budget — not at the trigger's
# budget+5s read timeout, not at the blackhole's 120s hold
if [ "$ELAPSED" -ge $((TINY_TIMEOUT_SECS + 30)) ]; then
    echo "FAIL: waiter timeout took ${ELAPSED}s — expected ~${TINY_TIMEOUT_SECS}s"
    exit 1
fi
echo "PASS: waiter timeout fires at the budget with the knob named (${ELAPSED}s)"
echo
echo "ALL TIMEOUT-REGRESSION PATHS PASS"
