#!/usr/bin/env bash
# TP round 23 gate + bench: llama-class sharded TP=2 forward over the real
# NIXL/UCX ring. Runs ON a GB10 (default: both ranks on this node —
# loopback UCX; cross-node is the perf follow-up, see the status entry).
#
# FAIL-CLOSED: prints TP-WIRE-PIPELINE PASS only on full success.
#
# Usage: scripts/tp-wire/run.sh <model.gguf> [tokens]
# Env: PROFILE (debug|release, default release — perf numbers in debug are
# not credible), SEG/SLOTS (ring shape), DECODE (decode steps to time).
set -euo pipefail

# aarch64 exception (#58, org #9 option b): repo pin is stable 1.101.0;
# aarch64's NEON gates need the nightly — env wins over rust-toolchain.toml.
if [ "$(uname -m)" = "aarch64" ]; then export RUSTUP_TOOLCHAIN=nightly-2027-01-01; fi

MODEL=${1:?model.gguf path}
TOKENS=${2:-128}
PROFILE=${PROFILE:-release}
SEG=${SEG:-65536}
SLOTS=${SLOTS:-16}
DECODE=${DECODE:-8}
PORT=${PORT:-7341}
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
WORK=/tmp/opencode/tp-wire
mkdir -p "$WORK"

export NIXL_PREFIX="${NIXL_PREFIX:-$HOME/.local/nixl152}"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-$NIXL_PREFIX/lib64:$HOME/.local/ucx123/lib}"
export NIXL_PLUGIN_DIR="${NIXL_PLUGIN_DIR:-$NIXL_PREFIX/lib64/plugins}"
# NEVER set UCX_TLS on GB10 (the nixl UCX plugin rejects it without
# cuda_copy when GPUs are visible).

BIN="$ROOT/target/$PROFILE/examples/tp_gate"
# ALWAYS rebuild (the stale-binary-after-reset failure class).
export LIBCLANG_PATH="${LIBCLANG_PATH:-/usr/lib64/llvm22/lib64}"
# BUILD_ENV: optional extra env to export into the build (e.g. CC=...);
# unbound-export was fatal under set -u since the always-rebuild commit.
if [ -n "${BUILD_ENV:-}" ]; then export $BUILD_ENV; fi
(cd "$ROOT" && cargo build -q -p tempura-engine --features nixl --example tp_gate $([ "$PROFILE" = release ] && echo --release))

pids=()
cleanup() { for p in "${pids[@]:-}"; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT

echo "=== stage 1: order-faithful reference (in-process, world 2)"
"$BIN" ref --model "$MODEL" --world 2 --tokens "$TOKENS" --bench 0 | tee "$WORK/ref.log"
grep -q 'TP-GATE REF' "$WORK/ref.log"
REF_FP=$(grep 'TP-GATE REF' "$WORK/ref.log" | sed 's/.*fp=\([0-9a-f]*\).*/\1/')

echo "=== stage 2: plain TP=1 (tolerance-class comparison + perf baseline)"
"$BIN" mono --model "$MODEL" --tokens "$TOKENS" | tee "$WORK/mono.log"
MONO_FP=$(grep 'TP-GATE MONO' "$WORK/mono.log" | sed 's/.*fp=\([0-9a-f]*\).*/\1/')
MONO_ARGMAX=$(grep 'TP-GATE MONO' "$WORK/mono.log" | sed 's/.*argmax=\([0-9]*\).*/\1/')

echo "=== stage 3: TP=2 over the ring (two processes, this node)"
rm -f "$WORK"/rank-*.log
"$BIN" coord --world 2 --port "$PORT" > "$WORK/coord.log" 2>&1 &
pids+=($!)
sleep 1
for rank in 0 1; do
    "$BIN" rank --rank "$rank" --world 2 --coord 127.0.0.1:$PORT \
        --model "$MODEL" --tokens "$TOKENS" --decode "$DECODE" --bench 3 \
        --seg-elems "$SEG" --slots "$SLOTS" > "$WORK/rank-$rank.log" 2>&1 &
    pids+=($!)
done
# Wait for BOTH ranks with a deadline; a rank that died at birth (or
# crashed mid-run — the decode leg) must FAIL, not hang and not pass.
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
done

R0_FP=$(grep 'TP-GATE RANK' "$WORK/rank-0.log" | sed 's/.*fp=\([0-9a-f]*\).*/\1/')
R1_FP=$(grep 'TP-GATE RANK' "$WORK/rank-1.log" | sed 's/.*fp=\([0-9a-f]*\).*/\1/')
R0_ARGMAX=$(grep 'TP-GATE RANK' "$WORK/rank-0.log" | sed 's/.*argmax=\([0-9]*\).*/\1/')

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
if [ "$R0_ARGMAX" == "$MONO_ARGMAX" ]; then
    echo "greedy token vs plain TP=1: MATCH (argmax $R0_ARGMAX; logits fingerprint differs by the recorded order class: tp=$R0_FP mono=$MONO_FP)"
else
    echo "NOTE: greedy token differs vs plain TP=1 (tp=$R0_ARGMAX mono=$MONO_ARGMAX) — tolerance-class divergence, record it"
fi

echo "TP-WIRE-PIPELINE PASS"
