#!/usr/bin/env bash
# GuideLLM REAL-DATASET benchmark driver (2026-12-08, branch guidellm).
#
# The contract this script establishes (also recorded in AGENTS.md):
#   tools/bench        = the deterministic SYNTHETIC regression gate
#                        (fixed prompts, bit-comparable across commits)
#   scripts/guidellm-bench.sh = the REALISTIC-PROFILE layer: GuideLLM
#                        (vllm-project/guidellm) drives our OpenAI-compatible
#                        /v1/completions endpoint with real-dataset workloads
#                        (wikitext single-turn, ShareGPT multi-turn) at
#                        concurrency sweeps and reports TTFT/ITL/TPOT/
#                        throughput distributions per level.
#
# Usage (GPU host, from repo root):
#   scripts/guidellm-bench.sh <model.gguf> [dataset] [concurrency-set]
#     dataset          wikitext | sharegpt | both (default: both)
#     concurrency-set  comma list (default: 1,2,4,8)
#
# Env:
#   GUIDELLM_VENV     venv with guidellm installed (default
#                     /data/guidellm-datasets/venv)
#   DATA_ROOT         dataset root (default /data/guidellm-datasets/data)
#   SHAREGPT_SRC      sharegpt.json source (downloaded once if absent)
#   PORT              server port (default 9840)
#   MAX_SEQ_LEN       server ctx (default 8192)
#   MAX_REQUESTS      per-strategy request cap (default 200)
#   MAX_DURATION      per-strategy time cap seconds (default 600)
#   MODEL_TAG         dataset dir tag (default: basename of the gguf)
#   SKIP_PREP=1       reuse existing datasets under $DATA_ROOT/$MODEL_TAG
#   KEEP_SERVER=1     leave the server up after the run (debugging)
set -euo pipefail

cd "$(dirname "$0")/.."

MODEL="${1:?usage: guidellm-bench.sh <model.gguf> [dataset] [concurrency-set]}"
DATASET="${2:-both}"
CONCURRENCY="${3:-1,2,4,8}"

GUIDELLM_VENV="${GUIDELLM_VENV:-/data/guidellm-datasets/venv}"
DATA_ROOT="${DATA_ROOT:-/data/guidellm-datasets/data}"
PORT="${PORT:-9840}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-8192}"
MAX_REQUESTS="${MAX_REQUESTS:-200}"
MAX_DURATION="${MAX_DURATION:-600}"
MODEL_TAG="${MODEL_TAG:-$(basename "$MODEL" .gguf)}"
GUIDELLM="$GUIDELLM_VENV/bin/guidellm"

if [ ! -x "$GUIDELLM" ]; then
    echo "FAIL: guidellm not at $GUIDELLM (create it: uv venv $GUIDELLM_VENV && uv pip install --python $GUIDELLM_VENV guidellm)"
    exit 1
fi
if [ ! -f "$MODEL" ]; then
    echo "FAIL: model not found: $MODEL"
    exit 1
fi

# --- the standing single-instance rule: check VRAM + running servers ---
read -r VRAM_USED VRAM_TOTAL < <(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | head -1 | tr -d ',' | awk '{print $1, $2}')
if [ "$VRAM_USED" -gt 2000 ]; then
    echo "FAIL: GPU already in use (${VRAM_USED} MiB of ${VRAM_TOTAL} MiB) — the single-instance rule"
    exit 1
fi
if pgrep -af "tempura.*serve" | grep -v grep; then
    if [ "${ALLOW_CPU_SERVERS:-0}" != "1" ]; then
        echo "FAIL: a tempura server is already running (set ALLOW_CPU_SERVERS=1 if it is a CPU-mode server and the GPU is free)"
        exit 1
    fi
    echo "note: coexisting with a running (CPU-mode) tempura server -- ALLOW_CPU_SERVERS=1"
fi
echo "GPU free: ${VRAM_USED}/${VRAM_TOTAL} MiB"

OUT_DIR="$DATA_ROOT/$MODEL_TAG"
mkdir -p "$OUT_DIR/reports"
RUN_STAMP=$(date +%Y%m%d-%H%M%S)

BIN=target/release/tempura
copy_ptx() {
    # fresh worktrees need the oxide PTX in the kernels OUT_DIR (build.rs
    # only auto-copies them under the oxide-gemv feature; the gpu-remote
    # re-copy pattern) -- a missing PTX hard-fails include_bytes! at best
    # and silently falls back to the slow cuTile kernels at worst
    for d in target/release/build/tempura-kernels-*/out; do
        [ -d "$d" ] || continue
        cp tools/oxide-gemv/oxide_gemv.ptx "$d/oxide_q2_gemv.ptx" 2>/dev/null || true
        cp tools/oxide-gemv-q4k/oxide_gemv_q4k.ptx "$d/oxide_q4k_gemv.ptx" 2>/dev/null || true
        cp tools/oxide-gemv-q6k/oxide_gemv_q6k.ptx "$d/oxide_q6k_gemv.ptx" 2>/dev/null || true
        cp tools/oxide-argmax/oxide_argmax.ptx "$d/oxide_argmax.ptx" 2>/dev/null || true
        cp tools/oxide-decode-attn/oxide_decode_attn.ptx "$d/oxide_decode_attn.ptx" 2>/dev/null || true
    done
}
if [ ! -x "$BIN" ]; then
    echo "building server (cargo build --release -p tempura --features cutile)..."
    copy_ptx
    if ! cargo build --release -p tempura --features cutile; then
        echo "build failed on fresh PTX-less OUT_DIRs -- copying oxide PTX and rebuilding"
        copy_ptx
        cargo build --release -p tempura --features cutile
    fi
    copy_ptx
fi

echo "== starting server: $MODEL (port $PORT, ctx $MAX_SEQ_LEN)"
SERVER_LOG="$OUT_DIR/server-$RUN_STAMP.log"
"$BIN" serve --model "$MODEL" --port "$PORT" --device cuda \
    --max-seq-len "$MAX_SEQ_LEN" >"$SERVER_LOG" 2>&1 &
SERVER_PID=$!
cleanup() {
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT

for _ in $(seq 1 600); do
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then break; fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "FAIL: server died — log tail:"
        tail -30 "$SERVER_LOG"
        exit 1
    fi
    sleep 2
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "FAIL: server never became healthy"; exit 1; }
echo "server up (pid $SERVER_PID)"

# --- datasets (derived once per model tokenizer; sources hash-pinned) ---
if [ "${SKIP_PREP:-0}" != "1" ]; then
    if [ "$DATASET" = "wikitext" ] || [ "$DATASET" = "both" ]; then
        if [ ! -f "$OUT_DIR/wikitext-single.jsonl" ]; then
            "$GUIDELLM_VENV/bin/python" scripts/guidellm-prep-datasets.py \
                --server "http://127.0.0.1:$PORT" --out "$OUT_DIR" \
                --wikitext-rows 600
        fi
    fi
    if [ "$DATASET" = "sharegpt" ] || [ "$DATASET" = "both" ]; then
        if [ ! -f "$OUT_DIR/sharegpt-multi.jsonl" ]; then
            SHAREGPT_SRC="${SHAREGPT_SRC:-$DATA_ROOT/sharegpt.json}"
            if [ ! -f "$SHAREGPT_SRC" ]; then
                echo "== downloading ShareGPT (Vicuna unfiltered snapshot)"
                mkdir -p "$DATA_ROOT"
                curl -fL --retry 3 -o "$SHAREGPT_SRC" \
                    "https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json"
            fi
            "$GUIDELLM_VENV/bin/python" scripts/guidellm-prep-datasets.py \
                --server "http://127.0.0.1:$PORT" --out "$OUT_DIR" \
                --sharegpt-src "$SHAREGPT_SRC" --sharegpt-rows 400 \
                --sharegpt-budget "${SHAREGPT_BUDGET:-6000}"
        fi
    fi
fi

run_dataset() {
    local name="$1" file="$2"
    if [ ! -f "$file" ]; then
        echo "== dataset $name missing ($file), skipping"
        return
    fi
    local report="$OUT_DIR/reports/${name}-c${CONCURRENCY//,/-}-$RUN_STAMP.json"
    echo "== guidellm: $name, concurrency {$CONCURRENCY}, greedy, streaming"
    # request_format=/v1/chat/completions: the production serving path (SSE
    # streaming through the engine thread + batch scheduler; /v1/completions
    # is non-streaming and bypasses the scheduler); temperature 0 = greedy;
    # token counts come from the dataset columns plus server-reported usage
    "$GUIDELLM" run \
        --backend "kind=openai_http,target=http://127.0.0.1:$PORT,request_format=/v1/chat/completions,extras.body.temperature=0" \
        --data "kind=json_file,path=$file" \
        --profile "{\"kind\":\"concurrent\",\"streams\":[$CONCURRENCY]}" \
        --constraint "kind=max_requests,count=$MAX_REQUESTS" \
        --constraint "kind=max_duration,seconds=$MAX_DURATION" \
        --seed "kind=static,value=42" \
        --metrics "kind=generative,sample_size=100" \
        --output "kind=json,path=$report" \
        --output "kind=csv,path=$OUT_DIR/reports/${name}-summary.csv" \
        --disable-console-interactive 2>&1 | tail -40
    echo "   report: $report"
}

case "$DATASET" in
    wikitext) run_dataset wikitext "$OUT_DIR/wikitext-single.jsonl" ;;
    sharegpt) run_dataset sharegpt "$OUT_DIR/sharegpt-multi.jsonl" ;;
    both)
        run_dataset wikitext "$OUT_DIR/wikitext-single.jsonl"
        run_dataset sharegpt "$OUT_DIR/sharegpt-multi.jsonl"
        ;;
    *) echo "FAIL: unknown dataset '$DATASET' (wikitext|sharegpt|both)"; exit 1 ;;
esac

if [ "${KEEP_SERVER:-0}" != "1" ]; then
    echo "== stopping server"
    cleanup
    trap - EXIT
fi
echo "DONE. reports under $OUT_DIR/reports/"
