#!/usr/bin/env bash
# TP round 25 gates: family generalization + sharded lm_head/embedding
# over the real NIXL/UCX ring (x86 fishtank loopback; the GB10
# cross-node re-run is queued with the other GB10 items).
#
# Arms (each fail-closed; prints TP-GEN-<ARM> PASS only on success):
#   f32    <model.gguf>   the vocab-parallel f32 path — the fingerprint
#                         must ALSO equal the round-24 recorded value
#                         (vocab-parallel is logits-preserving)
#   quant  <model.gguf>   the QUANTIZED family (ggml-typed shards stay
#                         quantized per rank; mono = forward_quantized)
#   gemma  <model.gguf>   the gemma-3 f32 family (offset norms,
#                         embedding scale, SWA, MQA kv replication)
#
# Usage: scripts/tp-gen/run.sh <f32|quant|gemma> <model.gguf> [tokens]
# Env: PROFILE (default release), SEG/SLOTS/DECODE (ring shape).
set -euo pipefail

# aarch64 exception (#58, org #9 option b): repo pin is stable 1.101.0;
# aarch64's NEON gates need the nightly — env wins over rust-toolchain.toml.
if [ "$(uname -m)" = "aarch64" ]; then export RUSTUP_TOOLCHAIN=nightly-2026-04-03; fi

ARM=${1:?arm: f32|quant|gemma}
MODEL=${2:?model.gguf path}
TOKENS=${3:-128}
PROFILE=${PROFILE:-release}
SEG=${SEG:-65536}
SLOTS=${SLOTS:-16}
DECODE=${DECODE:-8}
PORT=${PORT:-7357}
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
WORK=/tmp/opencode/tp-gen
mkdir -p "$WORK"

export NIXL_PREFIX="${NIXL_PREFIX:-$HOME/.local/nixl152}"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-$NIXL_PREFIX/lib64:$HOME/.local/ucx123/lib}"
export NIXL_PLUGIN_DIR="${NIXL_PLUGIN_DIR:-$NIXL_PREFIX/lib64/plugins}"

BIN="$ROOT/target/$PROFILE/examples/tp_gate"
if [ ! -x "$BIN" ]; then
    export LIBCLANG_PATH="${LIBCLANG_PATH:-/usr/lib64/llvm22/lib64}"
    (cd "$ROOT" && cargo build -q -p tempura-engine --features nixl --example tp_gate $([ "$PROFILE" = release ] && echo --release))
fi

QUANT_FLAG=""
case "$ARM" in
    quant) QUANT_FLAG="--quant" ;;
    f32|gemma) ;;
    *) echo "unknown arm $ARM"; exit 1 ;;
esac

pids=()
cleanup() { for p in "${pids[@]:-}"; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT

echo "=== stage 1: order-faithful reference (in-process, world 2, arm=$ARM)"
"$BIN" ref --model "$MODEL" --world 2 --tokens "$TOKENS" $QUANT_FLAG --bench 0 | tee "$WORK/ref.log"
grep -q 'TP-GATE REF' "$WORK/ref.log"
REF_FP=$(grep 'TP-GATE REF' "$WORK/ref.log" | sed 's/.*fp=\([0-9a-f]*\).*/\1/')

echo "=== stage 2: mono (tolerance-class comparison + perf/memory baseline)"
"$BIN" mono --model "$MODEL" --tokens "$TOKENS" $QUANT_FLAG --decode "$DECODE" --bench 3 | tee "$WORK/mono.log"
grep -q 'TP-GATE MONO' "$WORK/mono.log"

echo "=== stage 3: TP=2 over the ring (two processes, loopback NIXL)"
rm -f "$WORK"/rank-*.log
"$BIN" coord --world 2 --port "$PORT" > "$WORK/coord.log" 2>&1 &
pids+=($!)
sleep 1
for rank in 0 1; do
    "$BIN" rank --rank "$rank" --world 2 --coord 127.0.0.1:$PORT \
        --model "$MODEL" --tokens "$TOKENS" --decode "$DECODE" --bench 3 $QUANT_FLAG \
        --seg-elems "$SEG" --slots "$SLOTS" > "$WORK/rank-$rank.log" 2>&1 &
    pids+=($!)
done
DEADLINE=$((SECONDS + 900))
while (( SECONDS < DEADLINE )); do
    n_alive=0
    for p in "${pids[@]:2}"; do kill -0 "$p" 2>/dev/null && n_alive=$((n_alive + 1)); done
    (( n_alive == 0 )) && break
    sleep 2
done
if (( SECONDS >= DEADLINE )); then
    echo "TP=2 ranks TIMED OUT — logs follow"; cat "$WORK"/rank-*.log; exit 1
fi
for rank in 0 1; do
    echo "--- rank $rank:"; cat "$WORK/rank-$rank.log"
    grep -q 'TP-GATE RANK' "$WORK/rank-$rank.log" || { echo "rank $rank FAILED (no RANK line)"; exit 1; }
    grep -q 'panicked\|RUST_BACKTRACE' "$WORK/rank-$rank.log" && { echo "rank $rank FAILED (panic in log)"; exit 1; } || true
    grep -q 'TP-GATE GREEDY ok=1' "$WORK/rank-$rank.log" || { echo "rank $rank FAILED (argmax collective gate)"; exit 1; }
done

R0_FP=$(grep 'TP-GATE RANK' "$WORK/rank-0.log" | sed 's/.*fp=\([0-9a-f]*\).*/\1/')
R1_FP=$(grep 'TP-GATE RANK' "$WORK/rank-1.log" | sed 's/.*fp=\([0-9a-f]*\).*/\1/')
R0_MEM=$(grep 'TP-GATE VmHWM rank0' "$WORK/rank-0.log" | sed 's/.*rank0 \([0-9]*\) KiB.*/\1/' || true)
MONO_MEM=$(grep 'TP-GATE VmHWM mono' "$WORK/mono.log" | sed 's/TP-GATE VmHWM mono[-a-z]* \([0-9]*\) KiB.*/\1/' || true)
R0_WBYTES=$(grep 'TP-GATE WEIGHTS rank0' "$WORK/rank-0.log" | sed 's/.*rank0 \([0-9]*\) bytes.*/\1/' || true)
MONO_WBYTES=$(grep 'TP-GATE WEIGHTS mono-typed' "$WORK/mono.log" | sed 's/.*mono-typed \([0-9]*\) bytes.*/\1/' || true)

echo "=== verdicts"
if [ "$R0_FP" != "$R1_FP" ]; then
    echo "FAIL: ranks disagree ($R0_FP vs $R1_FP)"; exit 1
fi
echo "rank agreement: PASS ($R0_FP)"
if [ "$R0_FP" == "$REF_FP" ]; then
    echo "TP=2 vs order-faithful reference: BIT-EXACT PASS ($R0_FP)"
else
    echo "FAIL: TP=2 ($R0_FP) != reference ($REF_FP)"; exit 1
fi
if [ -n "$R0_MEM" ] && [ -n "$MONO_MEM" ]; then
    echo "VmHWM split (loader/transport included): per-rank ${R0_MEM} KiB vs mono ${MONO_MEM} KiB ($(python3 -c "print(f'{$R0_MEM/$MONO_MEM:.2f}')")x)"
fi
if [ -n "$R0_WBYTES" ] && [ -n "$MONO_WBYTES" ]; then
    echo "WEIGHT-STORE split (the claim): per-rank ${R0_WBYTES} bytes vs mono typed ${MONO_WBYTES} bytes ($(python3 -c "print(f'{$R0_WBYTES/$MONO_WBYTES:.3f}')")x)"
fi

# The f32 vocab-parallel arm must preserve the round-24 fingerprint
# (lm_head/embedding sharding is a copy — logits bit-identical).
if [ "$ARM" == "f32" ] && [ -n "${EXPECT_FP:-}" ]; then
    if [ "$R0_FP" == "$EXPECT_FP" ]; then
        echo "vocab-parallel logits preservation: PASS (round-24 fingerprint $EXPECT_FP)"
    else
        echo "FAIL: f32 fingerprint changed vs round 24 ($R0_FP != $EXPECT_FP)"; exit 1
    fi
fi

echo "TP-GEN-$ARM PASS"
