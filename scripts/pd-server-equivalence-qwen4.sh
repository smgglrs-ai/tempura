#!/usr/bin/env bash
# ROUND 20 — qwen4 on the PD coordinator path, at the SERVER level:
# the same shape as pd-server-equivalence.sh but defaults aimed at the
# Qwen4-35B CPU gate (release binary, short generations, its own ports —
# run alongside nothing else that uses 9820-9822).
#
# Env:
#   MODEL       GGUF path (default /data/qwen4/model.gguf)
#   MAX_TOKENS  generation length (default 8 — the 35B CPU decode is
#               ~0.5 s/token; the gate compares TEXT, not speed)
set -euo pipefail

NIXL_PREFIX="${NIXL_PREFIX:-$HOME/.local/nixl152}"
UCX_LIB="${UCX_LIB:-$HOME/.local/ucx/lib}"
export LD_LIBRARY_PATH="$NIXL_PREFIX/lib64:$UCX_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NIXL_PLUGIN_DIR="$NIXL_PREFIX/lib64/plugins"

cd "$(dirname "$0")/.."

MODEL="${MODEL:-/data/qwen4/model.gguf}"
MAX_TOKENS="${MAX_TOKENS:-8}"
DECODE_PORT=9820
PREFILL_PORT=9821
MONO_PORT=9822
SIDECAR=127.0.0.1:9769
PROMPT="${PROMPT:-The capital of France is}"

if [ ! -f "$MODEL" ]; then
    echo "FAIL: model not found: $MODEL"
    exit 1
fi
MEM_FREE_MB=$(free -m | awk '/^Mem:/{print $7}')
if [ "${MEM_FREE_MB:-0}" -lt 68000 ]; then
    echo "FAIL: only ${MEM_FREE_MB} MiB free RAM — the 3-server 35B shape needs ~63 GB"
    exit 1
fi

cargo build --release -p tempura --features nixl
BIN=target/release/tempura

OUT_DIR=$(mktemp -d /tmp/opencode/pd-q4srv.XXXXXX)
trap 'kill $(jobs -p) 2>/dev/null || true; rm -rf "$OUT_DIR"' EXIT

wait_ready() {
    for _ in $(seq 1 600); do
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
        -H "Content-Type: application/json" \
        -d "{\"model\":\"pd\",\"prompt\":\"$2\",\"max_tokens\":$MAX_TOKENS,\"temperature\":0.0,\"seed\":42}"
}
extract_text() { python3 -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["text"], end="")'; }

echo "=== qwen4 PD server equivalence (35B CPU) ==="
"$BIN" serve --model "$MODEL" --port "$MONO_PORT" &
"$BIN" serve --model "$MODEL" --port "$DECODE_PORT" --pd-role decode --pd-peer 127.0.0.1:"$PREFILL_PORT" --pd-sidecar "$SIDECAR" &
"$BIN" serve --model "$MODEL" --port "$PREFILL_PORT" --pd-role prefill --pd-peer "$SIDECAR" &
wait_ready "$MONO_PORT"
wait_ready "$DECODE_PORT"
wait_ready "$PREFILL_PORT"

MONO=$(completion "$MONO_PORT" "$PROMPT" | tee "$OUT_DIR/mono.json" | extract_text)
PD=$(completion "$DECODE_PORT" "$PROMPT" | tee "$OUT_DIR/pd.json" | extract_text)
echo "mono: '$MONO'"
echo "pd:   '$PD'"
if [ "$MONO" != "$PD" ]; then
    echo "FAIL: PD text != mono text"
    exit 1
fi
echo "PASS: single-request text identical"

# 2 concurrent clients: each PD response must equal the mono response
# for the SAME prompt (per-prompt comparison — concurrency must not
# cross sessions).
declare -A MONO_MAP
for i in 1 2; do
    P="Prompt number $i: the largest planet in the solar system is"
    MONO_MAP[$i]=$(completion "$MONO_PORT" "$P" | extract_text)
done
# NOTE: wait on the CURL pids only — a bare `wait` would block on the
# backgrounded SERVERS forever.
declare -a CURL_PIDS
for i in 1 2; do
    P="Prompt number $i: the largest planet in the solar system is"
    completion "$DECODE_PORT" "$P" > "$OUT_DIR/conc_pd_$i.json" &
    CURL_PIDS+=($!)
done
for pid in "${CURL_PIDS[@]}"; do
    wait "$pid"
done
for i in 1 2; do
    T=$(extract_text < "$OUT_DIR/conc_pd_$i.json")
    if [ "$T" != "${MONO_MAP[$i]}" ]; then
        echo "FAIL: concurrent client $i text mismatch"
        echo "  mono: '${MONO_MAP[$i]}'"
        echo "  pd:   '$T'"
        exit 1
    fi
done
echo "PASS: 2 concurrent clients text-identical per prompt"
echo "=== verdict: PASS ==="
