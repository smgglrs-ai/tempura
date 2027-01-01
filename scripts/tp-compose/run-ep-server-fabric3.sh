#!/usr/bin/env bash
# ROUND 30 PHASE 2 — THE COMPOSED SERVING GATE: Qwen4-35B-A3B served
# across the three GB10s with attention TP-windowed + experts EP over
# the SAME world-3 ranks (rank 0 HTTP on 9b99, workers on a772 + d33b)
# vs the monolithic server on 9b99 — TEXT-IDENTICAL on the five-arm
# standing discipline:
#   1. greedy completions identity
#   2. 3 concurrent greedy clients (per-request identity)
#   3. streaming completions (composed stream vs mono non-stream — the
#      PD-discipline shape)
#   4. chat non-stream identity
#   5. chat stream-vs-stream identity
#   (+ a sampled smoke arm — well-formedness only, the recorded class)
#
# The mono arm pins TEMPURA_CPU_KV_F32=1 (both sides' f32-KV storage
# class — the round-26 isolation discipline; the composed engine clears
# use_f16_kv itself).
#
# Runs ON 9b99. Env: W (worktree), MODEL (mono full model), MAX_TOKENS,
# CONCURRENCY, PORT_BASE, SKIP_BUILD=1, KEEP=1.
# STANDING BAN: no DeepSeek anywhere in this gate.
set -uo pipefail
# aarch64 exception (#58, org #9 option b): repo pin is stable 1.101.0;
# aarch64's NEON gates need the nightly — env wins over rust-toolchain.toml.
if [ "$(uname -m)" = "aarch64" ]; then export RUSTUP_TOOLCHAIN=nightly-2027-01-01; fi
# big.LITTLE (verified on all three GB10s): X925 perf = 5-9,15-19
# (3.9 GHz); A725 = 0-4,10-14 (2.808 GHz). Engine processes pinned;
# affinity is scheduling, not arithmetic.
PIN=${PIN:-taskset -c 5-9,15-19}
W=${W:-$HOME/Code/github.com/smgglrs-ai/tempura-tp-ep}
cd "$W"
# GB10 nixl/ucx layout (the r30-battery recipe): the tempura binary
# links the vendored nixl-sys dylibs (-lnixl, no rpath) — BOTH the
# remote builds and EVERY serve launch (local + worker) need the
# library paths, or rank0 boots and the workers die at exec
# (libnixl.so not found; run-1 finding).
NIXL_PREFIX="${NIXL_PREFIX:-$HOME/.local/nixl152}"
export NIXL_PREFIX
export LD_LIBRARY_PATH="$NIXL_PREFIX/lib64:$HOME/.local/ucx123/lib:$HOME/.local/ucx123ib/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NIXL_PLUGIN_DIR="${NIXL_PLUGIN_DIR:-$NIXL_PREFIX/lib64/plugins}"
# the same exports, quoted for the remote ssh lines below
RENV="export NIXL_PREFIX=$NIXL_PREFIX LD_LIBRARY_PATH=$NIXL_PREFIX/lib64:$HOME/.local/ucx123/lib:$HOME/.local/ucx123ib/lib NIXL_PLUGIN_DIR=$NIXL_PREFIX/lib64/plugins"
MODEL=${MODEL:-$HOME/models/qwen4/model.gguf}
R1=${R1:-gx10-a772.local}
R2=${R2:-gx10-d33b.local}
MY_IP=${MY_IP:-192.168.1.91}
PROFILE=${PROFILE:-release}
# precomputed — the inline $([ "$PROFILE" = release ]) form inside the
# ssh double-quoted string expands LOCALLY with mangled quotes, the
# test fails, and the remote builds silently drop --release (run-3
# finding: remote "Finished dev profile" no-ops, no release binary)
PROFILE_FLAG=""
[ "$PROFILE" = release ] && PROFILE_FLAG="--release"
BIN="target/$PROFILE/tempura"
PORT_BASE="${PORT_BASE:-9840}"
MONO_PORT=$((PORT_BASE + 0))
TP_PORT=$((PORT_BASE + 1))
COORD_PORT=$((PORT_BASE + 10))
CTRL_PORT=$((PORT_BASE + 11))
PROMPT="${PROMPT:-The capital of France is}"
MAX_TOKENS="${MAX_TOKENS:-24}"
CONCURRENCY="${CONCURRENCY:-3}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-2048}"
OUT_DIR=$(mktemp -d /tmp/opencode/ep-srv.XXXXXX)
export LIBCLANG_PATH="${LIBCLANG_PATH:-/usr/lib64/llvm22/lib64}"

FEAT="nixl,uverbs"
if [ -z "${SKIP_BUILD:-}" ]; then
    cargo build -p tempura --features "$FEAT" $PROFILE_FLAG
    for h in $R1 $R2; do
        # fail LOUDLY: a swallowed remote build failure left d33b with no
        # binary and the gate timing out at /health (run-1 finding)
        ssh $h "cd \"$W\" && export RUSTUP_TOOLCHAIN=nightly-2027-01-01 NIXL_PREFIX=$NIXL_PREFIX LD_LIBRARY_PATH=$NIXL_PREFIX/lib64:$HOME/.local/ucx123/lib:$HOME/.local/ucx123ib/lib && export LIBCLANG_PATH=$LIBCLANG_PATH && cargo build -p tempura --features $FEAT $PROFILE_FLAG" 2>&1 | tail -n 2 \
            || { echo "FAIL: remote build on $h"; exit 1; }
        ssh $h "[ -x \"$W/target/$PROFILE/tempura\" ]" || { echo "FAIL: no tempura binary on $h"; exit 1; }
    done
fi

PIDS=()
cleanup() {
    kill "${PIDS[@]:-}" 2>/dev/null || true
    ssh $R1 "pkill -f 'tp-rank 1.*ep-srv' 2>/dev/null; pkill -x tempura 2>/dev/null" || true
    ssh $R2 "pkill -x tempura" 2>/dev/null || true
    [ "${KEEP:-0}" = "1" ] || rm -rf "$OUT_DIR"
}
trap cleanup EXIT

wait_ready() {
    for _ in $(seq 1 600); do
        curl -sf "http://127.0.0.1:$1/health" >/dev/null 2>&1 && return 0
        sleep 1
    done
    echo "FAIL: server on port $1 never became healthy"; return 1
}
completion() {
    curl -sf "http://127.0.0.1:$1/v1/completions" \
        -H 'Content-Type: application/json' \
        -d "{\"model\":\"tp\",\"prompt\":\"$2\",\"max_tokens\":$3,\"temperature\":$4,\"seed\":42}"
}
extract_text() { sed -n 's/.*"text":"\([^"]*\)".*/\1/p'; }

echo "== monolithic reference on 9b99 (f32 KV pinned)"
TEMPURA_CPU_KV_F32=1 $PIN "$BIN" serve --model "$MODEL" --port "$MONO_PORT" \
    --max-seq-len "$MAX_SEQ_LEN" --device cpu > "$OUT_DIR/mono.log" 2>&1 &
PIDS+=($!)
wait_ready "$MONO_PORT" || { tail -n 5 "$OUT_DIR/mono.log"; exit 1; }
MONO=$(completion "$MONO_PORT" "$PROMPT" "$MAX_TOKENS" 0.0)
MONO_TEXT=$(echo "$MONO" | extract_text)
echo "mono: $MONO_TEXT"
[ -n "$MONO_TEXT" ] || { echo "FAIL: no monolithic text"; exit 1; }

echo "== composed rank 0 (HTTP) + workers on $R1/$R2"
TEMPURA_RING_SUCC_DEV=mlx5_0 TEMPURA_RING_PRED_DEV=mlx5_1 \
    $PIN "$BIN" serve --model "$HOME/models/qwen4/eptp/shard0.gguf" --port "$TP_PORT" \
    --max-seq-len "$MAX_SEQ_LEN" --device cpu \
    --tp-world 3 --tp-rank 0 --tp-coord "$MY_IP:$COORD_PORT" --tp-ctrl "$MY_IP:$CTRL_PORT" \
    > "$OUT_DIR/rank0.log" 2>&1 &
PIDS+=($!)
for _ in $(seq 1 240); do
    grep -q "TP-COORD-LISTENING" "$OUT_DIR/rank0.log" 2>/dev/null && break
    sleep 1
done
grep -q "TP-COORD-LISTENING" "$OUT_DIR/rank0.log" || {
    echo "FAIL: rank 0 never bound the bootstrap sidecar"; cat "$OUT_DIR/rank0.log"; exit 1; }
ssh $R1 "$RENV && cd \"$W\" && TEMPURA_RING_SUCC_DEV=mlx5_0 TEMPURA_RING_PRED_DEV=mlx5_1 $PIN \"$BIN\" serve --model $HOME/models/qwen4/eptp/shard1.gguf --max-seq-len $MAX_SEQ_LEN --device cpu --tp-world 3 --tp-rank 1 --tp-coord $MY_IP:$COORD_PORT --tp-ctrl $MY_IP:$CTRL_PORT" > "$OUT_DIR/rank1.log" 2>&1 &
PIDS+=($!)
ssh $R2 "$RENV && cd \"$W\" && TEMPURA_RING_SUCC_DEV=mlx5_0 TEMPURA_RING_PRED_DEV=mlx5_1 $PIN \"$BIN\" serve --model $HOME/models/qwen4/eptp/shard2.gguf --max-seq-len $MAX_SEQ_LEN --device cpu --tp-world 3 --tp-rank 2 --tp-coord $MY_IP:$COORD_PORT --tp-ctrl $MY_IP:$CTRL_PORT" > "$OUT_DIR/rank2.log" 2>&1 &
PIDS+=($!)
wait_ready "$TP_PORT" || { tail -n 20 "$OUT_DIR/rank0.log" "$OUT_DIR/rank1.log" "$OUT_DIR/rank2.log"; exit 1; }

EPC=$(completion "$TP_PORT" "$PROMPT" "$MAX_TOKENS" 0.0)
EP_TEXT=$(echo "$EPC" | extract_text)
echo "ep+tp: $EP_TEXT"
[ -n "$EP_TEXT" ] || { echo "FAIL: no composed text"; tail -n 20 "$OUT_DIR/rank0.log"; exit 1; }
if [ "$EP_TEXT" != "$MONO_TEXT" ]; then
    echo "FAIL: composed greedy completion differs from the monolithic server"
    echo "  mono:    $MONO_TEXT"; echo "  ep+tp:   $EP_TEXT"; exit 1
fi
echo "PASS: composed EP+TP=3 greedy completion is TEXT-IDENTICAL to the monolithic server"

echo "== $CONCURRENCY concurrent clients"
PROMPTS=("The capital of Germany is" "The capital of Italy is" "The capital of Spain is" "The capital of Japan is" "The capital of England is" "The capital of Canada is")
for i in $(seq 0 $((CONCURRENCY - 1))); do
    P="${PROMPTS[$((i % ${#PROMPTS[@]}))]}"
    M=$(completion "$MONO_PORT" "$P" "$MAX_TOKENS" 0.0 | extract_text)
    [ -n "$M" ] || { echo "FAIL: no mono text for prompt $i"; exit 1; }
    echo "$M" > "$OUT_DIR/conc_mono_$i.txt"
done
CPIDS=()
for i in $(seq 0 $((CONCURRENCY - 1))); do
    P="${PROMPTS[$((i % ${#PROMPTS[@]}))]}"
    completion "$TP_PORT" "$P" "$MAX_TOKENS" 0.0 > "$OUT_DIR/conc_ep_$i.json" &
    CPIDS+=($!)
done
FAIL=0
for pid in "${CPIDS[@]}"; do wait "$pid" || FAIL=1; done
[ "$FAIL" -eq 0 ] || { echo "FAIL: a concurrent composed request errored"; exit 1; }
for i in $(seq 0 $((CONCURRENCY - 1))); do
    T=$(extract_text < "$OUT_DIR/conc_ep_$i.json")
    M=$(cat "$OUT_DIR/conc_mono_$i.txt")
    if [ -z "$T" ]; then echo "FAIL: no composed text for request $i"; exit 1; fi
    if [ "$T" != "$M" ]; then
        echo "FAIL: concurrent composed request $i differs"; exit 1
    fi
done
echo "PASS: $CONCURRENCY concurrent composed clients are per-request text-identical"

echo "== streaming completions (composed stream vs mono non-stream)"
stream_text() {
    curl -sfN "http://127.0.0.1:$1/v1/completions" \
        -H 'Content-Type: application/json' \
        -d "{\"model\":\"tp\",\"prompt\":\"$PROMPT\",\"max_tokens\":$MAX_TOKENS,\"temperature\":0.0,\"seed\":42,\"stream\":true}" \
        | grep '^data: ' | grep -v '\[DONE\]' \
        | grep -o '"text":"[^"]*"' | sed 's/"text":"//; s/"$//' | tr -d '\n'
}
EP_STREAM=$(stream_text "$TP_PORT") || { echo "FAIL: composed streaming request errored"; exit 1; }
[ -n "$EP_STREAM" ] || { echo "FAIL: empty composed stream"; exit 1; }
[ "$EP_STREAM" = "$MONO_TEXT" ] || {
    echo "FAIL: composed stream differs from monolithic text"; exit 1; }
echo "PASS: composed streaming completion is text-identical"

echo "== chat parity (non-stream + stream-vs-stream)"
# qwen4 chats thinking-ON by default - at 24 tokens the whole reply
# lives in reasoning_content and plain "content" is EMPTY on BOTH
# sides (gate run-5 finding: equal but un-extractable). The five-arm
# contract needs non-empty content: disable thinking for the arm
# (the enable_thinking passthrough the qwen4 chat integration ships).
CHAT_BODY='{"model":"tp","messages":[{"role":"user","content":"'"$PROMPT"'"}],"max_tokens":'"$MAX_TOKENS"',"temperature":0.0,"seed":42,"enable_thinking":false}'
MONO_CHAT=$(curl -sf "http://127.0.0.1:$MONO_PORT/v1/chat/completions" -H 'Content-Type: application/json' -d "$CHAT_BODY" | sed -n 's/.*"content":"\([^"]*\)".*/\1/p')
EP_CHAT=$(curl -sf "http://127.0.0.1:$TP_PORT/v1/chat/completions" -H 'Content-Type: application/json' -d "$CHAT_BODY" | sed -n 's/.*"content":"\([^"]*\)".*/\1/p')
if [ -z "$MONO_CHAT" ] || [ -z "$EP_CHAT" ]; then
    echo "FAIL: chat text extraction failed (mono '$MONO_CHAT' / ep '$EP_CHAT')"; exit 1
fi
[ "$EP_CHAT" = "$MONO_CHAT" ] || {
    echo "FAIL: composed chat differs from monolithic"; echo "  mono: $MONO_CHAT"; echo "  ep:   $EP_CHAT"; exit 1; }
echo "PASS: composed chat completion is text-identical"

CHAT_STREAM_BODY='{"model":"tp","messages":[{"role":"user","content":"'"$PROMPT"'"}],"max_tokens":'"$MAX_TOKENS"',"temperature":0.0,"seed":42,"stream":true,"enable_thinking":false}'
chat_stream() {
    curl -sfN "http://127.0.0.1:$1/v1/chat/completions" \
        -H 'Content-Type: application/json' -d "$CHAT_STREAM_BODY" \
        | grep '^data: ' | grep -v '\[DONE\]' \
        | grep -o '"content":"[^"]*"' | sed 's/"content":"//; s/"$//' | tr -d '\n'
}
EP_CHAT_STREAM=$(chat_stream "$TP_PORT")
MONO_CHAT_STREAM=$(chat_stream "$MONO_PORT")
[ -n "$EP_CHAT_STREAM" ] || { echo "FAIL: empty composed chat stream"; exit 1; }
[ "$EP_CHAT_STREAM" = "$MONO_CHAT_STREAM" ] || {
    echo "FAIL: composed chat stream differs from monolithic chat stream"; exit 1; }
echo "PASS: composed streaming chat is text-identical to the monolithic streaming chat"

echo "== long-prompt arm (the m=256 prefill-chunk regression shape — the round-30-close pool-tag deadlock)"
# ~530 tokens: two full 256 prefill chunks — the shape that deadlocked the
# a2a report pools at the merged tip (rep busy pq 16, every rank in-post).
LONG_PROMPT=$(python3 -c 'print(("The history of artificial intelligence began in antiquity, with myths, stories and rumours of artificial beings endowed with intelligence or consciousness by master craftsmers. " * 14).strip())')
MONO_LONG=$(completion "$MONO_PORT" "$LONG_PROMPT" "$MAX_TOKENS" 0.0 | extract_text)
[ -n "$MONO_LONG" ] || { echo "FAIL: no mono long-prompt text"; exit 1; }
EP_LONG=$(completion "$TP_PORT" "$LONG_PROMPT" "$MAX_TOKENS" 0.0 | extract_text)
[ -n "$EP_LONG" ] || { echo "FAIL: no composed long-prompt text (the m=256 hang class)"; tail -n 10 "$OUT_DIR/rank0.log"; exit 1; }
[ "$EP_LONG" = "$MONO_LONG" ] || {
    echo "FAIL: composed long-prompt differs from monolithic"; exit 1; }
echo "PASS: long-prompt (~530 tokens, the full m=256 prefill chunk) is text-identical"

echo "== sampled smoke (well-formedness only — the recorded class)"
SAMP_EP=$(completion "$TP_PORT" "$PROMPT" 8 0.8 | extract_text)
SAMP_MONO=$(completion "$MONO_PORT" "$PROMPT" 8 0.8 | extract_text)
if [ -z "$SAMP_EP" ]; then echo "FAIL: empty sampled composed text"; exit 1; fi
echo "sampled mono: $SAMP_MONO"
echo "sampled ep:   $SAMP_EP"
echo "EP-SERVER-EQUIVALENCE PASS (composed EP+TP=3 across the fabric, five arms + smoke)"
