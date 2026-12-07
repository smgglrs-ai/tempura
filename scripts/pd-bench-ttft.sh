#!/usr/bin/env bash
# p24 END-TO-END TTFT A/B with TOKEN-CALIBRATED prompts (round 12).
#
# tools/bench's synthetic prompt under-tokenizes on BPE/SPM tokenizers
# (gemma-3 SPM packs the word list at ~3.3 chars/token, so its "pp2048"
# is ~630 real tokens) — this harness calibrates prompt length against
# the server's OWN /tokenize so the x-axis is real prompt tokens, and
# measures three walls per size:
#   mono_ttft      monolithic /v1/completions, max_tokens=1
#   pd_ttft        decode-role /v1/completions, max_tokens=1 (full PD hop)
#   prefill_route  the prefill role's internal /tempura/v1/pd/prefill
#                 (forward + f32 staging + PagedKvCache stage + ship)
# pd_ttft - prefill_route = decode-side hydrate + first decode step;
# prefill_route - mono_ttft = ship-side staging + transfer.
#
# Also probes the HYDRATION_TIMEOUT failure point (requests whose
# prefill exceeds 120 s fail on the PD path where mono succeeds).
#
# Usage: scripts/pd-bench-ttft.sh   (env: MODEL, TOKENS="128,512,2048",
#      REPS, ports)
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

TOKENS="${TOKENS:-128,512,2048}"
REPS="${REPS:-3}"
MONO_PORT=9831
DECODE_PORT=9832
PREFILL_PORT=9833
SIDECAR=127.0.0.1:9768

cargo build --release -p tempura --features nixl
BIN=target/release/tempura

OUT_DIR=$(mktemp -d /tmp/opencode/pd-ttft.XXXXXX)
trap 'kill $(jobs -p) 2>/dev/null || true; rm -rf "$OUT_DIR"' EXIT

"$BIN" serve --model "$MODEL" --port "$MONO_PORT" \
    > "$OUT_DIR/mono.log" 2>&1 &
"$BIN" serve --model "$MODEL" --port "$DECODE_PORT" \
    --pd-role decode --pd-peer 127.0.0.1:"$PREFILL_PORT" --pd-sidecar "$SIDECAR" \
    > "$OUT_DIR/decode.log" 2>&1 &
"$BIN" serve --model "$MODEL" --port "$PREFILL_PORT" \
    --pd-role prefill --pd-peer "$SIDECAR" \
    > "$OUT_DIR/prefill.log" 2>&1 &
for p in "$MONO_PORT" "$DECODE_PORT" "$PREFILL_PORT"; do
    for _ in $(seq 1 240); do
        curl -sf "http://127.0.0.1:$p/health" >/dev/null 2>&1 && break
        sleep 1
    done
done

# KV bytes/token on the f32 wire: 2 * layers * kv_heads * head_dim * 4
KV_PER_TOKEN=$(curl -sf "http://127.0.0.1:$MONO_PORT/props" | python3 -c '
import json,sys
d = json.load(sys.stdin)
# props may not carry the kv geometry; fall back to a note
print(d.get("kv_bytes_per_token", "unknown"))' 2>/dev/null || echo unknown)
echo "kv bytes/token (f32 wire): see docs/status UPDATE 12 for the model's geometry"

python3 - "$OUT_DIR" <<'PY'
import sys
out = sys.argv[1]
words = ["hello","world","foo","bar","baz","qux","the","quick","brown","fox",
         "time","of","year","when","all","good","people","go","home","and",
         "rest","their","weary","heads","upon","soft","pillows","in","quiet","rooms"]
for n in (128, 512, 2048, 4096):
    chars = int(n * 3.3)   # SPM packs this word list ~3.3 chars/token
    s = ""
    i = 0
    while len(s) < chars:
        s += words[i % len(words)] + " "
        i += 1
    open(f"{out}/p{n}.txt", "w").write(s)
PY

for n in ${TOKENS//,/ }; do
    PROMPT=$(python3 -c "import json;print(json.dumps(open('$OUT_DIR/p$n.txt').read()))")
    python3 - "$OUT_DIR" "$n" <<'PY'
import json, sys, urllib.request
out, n = sys.argv[1], sys.argv[2]
req = urllib.request.Request('http://127.0.0.1:9831/tokenize',
    data=json.dumps({'content': open(f'{out}/p{n}.txt').read()}).encode(),
    headers={'Content-Type': 'application/json'})
d = json.load(urllib.request.urlopen(req))
toks = d.get('tokens') or d.get('token_ids')
open(f'{out}/t{n}.json', 'w').write(json.dumps(toks))
print(len(toks))
PY
    NTOK=$(python3 -c "import json;print(len(json.load(open('$OUT_DIR/t$n.json'))))")
    TOKJSON=$(cat "$OUT_DIR/t$n.json")
    echo "== target $n -> $NTOK real tokens =="

    # warmup both arms once (JIT-ish first-request paths, sender setup)
    curl -s -o /dev/null "http://127.0.0.1:$MONO_PORT/v1/completions" \
        -H 'Content-Type: application/json' \
        -d "{\"model\":\"pd\",\"prompt\":$PROMPT,\"max_tokens\":1,\"temperature\":0.0,\"seed\":42}"
    curl -s -o /dev/null "http://127.0.0.1:$DECODE_PORT/v1/completions" \
        -H 'Content-Type: application/json' \
        -d "{\"model\":\"pd\",\"prompt\":$PROMPT,\"max_tokens\":1,\"temperature\":0.0,\"seed\":42}"

    for rep in $(seq 1 "$REPS"); do
        M=$(curl -s -o /dev/null -w '%{time_total}' "http://127.0.0.1:$MONO_PORT/v1/completions" \
            -H 'Content-Type: application/json' \
            -d "{\"model\":\"pd\",\"prompt\":$PROMPT,\"max_tokens\":1,\"temperature\":0.0,\"seed\":42}")
        D=$(curl -s -o /dev/null -w '%{time_total}' "http://127.0.0.1:$DECODE_PORT/v1/completions" \
            -H 'Content-Type: application/json' \
            -d "{\"model\":\"pd\",\"prompt\":$PROMPT,\"max_tokens\":1,\"temperature\":0.0,\"seed\":42}")
        SID=$((rep * 100000 + n))
        P=$(curl -s -o /dev/null -w '%{time_total}' "http://127.0.0.1:$PREFILL_PORT/tempura/v1/pd/prefill" \
            -H 'Content-Type: application/json' \
            -d "{\"prompt_tokens\":$TOKJSON,\"seed\":42,\"session_id\":$SID}")
        echo "  rep$rep: mono_ttft=${M}s pd_ttft=${D}s prefill_route=${P}s"
    done
done
echo
echo "NOTE: since round 13 the hydration timeout is DERIVED per request (120s"
echo "floor + 250ms/token prefill allowance + KV wire time at 8 MiB/s), so the"
echo "old 120s hard limit is gone; --pd-hydration-timeout pins it. The timeout"
echo "paths are gated by scripts/pd-timeout-regression.sh."
