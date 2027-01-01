#!/usr/bin/env bash
# TP round 27 gate + bench: llama-class sharded TP=3 forward across the
# THREE GB10s (one rank per node) over the verbs fabric. Runs ON 9b99;
# drives a772 + d33b over ssh. Ring order 9b99 -> a772 -> d33b -> 9b99:
# every rank's successor rides mlx5_0 and predecessor rides mlx5_1 (the
# PCI-symmetric triangle), so the per-rank agent pins are identical.
#
# FAIL-CLOSED: prints TP-WIRE3-PIPELINE PASS only on full success.
#
# Usage: scripts/tp-wire/run3.sh <model.gguf> [tokens]
# Env: PROFILE (default release), SEG/SLOTS (ring shape), DECODE (decode
# steps to time), A772/D33B (hostnames), COORD_IP (mgmt IP of this node).
#
# Prereq: the model file at the SAME path on ALL THREE nodes (each rank
# mmaps the full GGUF and slices its shard at load).
set -euo pipefail

# aarch64 exception (#58, org #9 option b): repo pin is stable 1.101.0;
# aarch64's NEON gates need the nightly — env wins over rust-toolchain.toml.
if [ "$(uname -m)" = "aarch64" ]; then export RUSTUP_TOOLCHAIN=nightly-2027-01-01; fi

MODEL=${1:?model.gguf path}
TOKENS=${TOKENS_OVERRIDE:-${2:-128}}
PROFILE=${PROFILE:-release}
SEG=${SEG:-65536}
SLOTS=${SLOTS:-16}
DECODE=${DECODE:-8}
PORT=${PORT:-7343}
A772=${A772:-gx10-a772.local}
D33B=${D33B:-gx10-d33b.local}
COORD_IP=${COORD_IP:-192.168.1.91}
SUCC_DEV=${SUCC_DEV:-mlx5_0}
PRED_DEV=${PRED_DEV:-mlx5_1}
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
WORK=/tmp/opencode/tp-wire3
mkdir -p "$WORK"

ENVV="NIXL_PREFIX=$HOME/.local/nixl152 LD_LIBRARY_PATH=$HOME/.local/ucx123ib/lib:$HOME/.local/nixl152/lib64 NIXL_PLUGIN_DIR=$HOME/.local/nixl152/lib64/plugins"
PINS="TEMPURA_RING_SUCC_DEV=$SUCC_DEV TEMPURA_RING_PRED_DEV=$PRED_DEV"
# BUILD_ENV rides BOTH the local build and the ssh-remote peer builds;
# RUSTUP_TOOLCHAIN=nightly-2027-01-01 is the aarch64 exception (#58) —
# the peers are GB10s; their rust-toolchain.toml pin is stable 1.101.0.
BUILD_ENV="$ENVV RUSTUP_TOOLCHAIN=nightly-2027-01-01 LIBCLANG_PATH=${LIBCLANG_PATH:-/usr/lib64/llvm22/lib64}"

BIN="$ROOT/target/$PROFILE/examples/tp_gate"
BUILD_FLAGS="-p tempura-engine --features nixl --example tp_gate"
[ "$PROFILE" = release ] && BUILD_FLAGS="$BUILD_FLAGS --release"
# ALWAYS rebuild all three (the stale-binary-after-reset failure class).
(cd "$ROOT" && export $BUILD_ENV && cargo build -q $BUILD_FLAGS)
ssh "$A772" "cd $ROOT && export $BUILD_ENV && cargo build -q $BUILD_FLAGS"
ssh "$D33B" "cd $ROOT && export $BUILD_ENV && cargo build -q $BUILD_FLAGS"

pids=()
cleanup() {
    for p in "${pids[@]:-}"; do kill "$p" 2>/dev/null || true; done
    ssh "$A772" "pkill -x tp_gate" 2>/dev/null || true
    ssh "$D33B" "pkill -x tp_gate" 2>/dev/null || true
}
trap cleanup EXIT

echo "=== stage 1: order-faithful reference (in-process, world 3, this node)"
(export $ENVV; "$BIN" ref --model "$MODEL" --quant --world 3 --tokens "$TOKENS" --bench 0) | tee "$WORK/ref.log"
grep -q 'TP-GATE REF' "$WORK/ref.log"
REF_FP=$(grep 'TP-GATE REF' "$WORK/ref.log" | sed 's/.*fp=\([0-9a-f]*\).*/\1/')

echo "=== stage 2: plain TP=1 (tolerance-class comparison + perf baseline)"
(export $ENVV; "$BIN" mono --model "$MODEL" --quant --world 1 --tokens "$TOKENS") | tee "$WORK/mono.log"
MONO_FP=$(grep 'TP-GATE MONO' "$WORK/mono.log" | sed 's/.*fp=\([0-9a-f]*\).*/\1/')
MONO_ARGMAX=$(grep 'TP-GATE MONO' "$WORK/mono.log" | sed 's/.*argmax=\([0-9]*\).*/\1/')

echo "=== stage 3: TP=3 over the ring (three processes, one per node)"
rm -f "$WORK"/rank-*.log
(export $ENVV; exec "$BIN" coord --world 3 --port "$PORT") > "$WORK/coord.log" 2>&1 &
pids+=($!)
sleep 1
run_rank() {
    local rank=$1 host=$2
    local common="--rank $rank --world 3 --coord $COORD_IP:$PORT --model $MODEL --quant --tokens $TOKENS --decode $DECODE --bench 3 --seg-elems $SEG --slots $SLOTS"
    if [ "$host" = local ]; then
        (export $ENVV $PINS; exec "$BIN" rank $common) > "$WORK/rank-$rank.log" 2>&1 &
    else
        ssh "$host" "cd $ROOT && export $ENVV $PINS && exec $ROOT/target/$PROFILE/examples/tp_gate rank $common" > "$WORK/rank-$rank.log" 2>&1 &
    fi
}
run_rank 0 local
run_rank 1 "$A772"
run_rank 2 "$D33B"
rpid0=$!; rpid1=$!; rpid2=$!
DEADLINE=$((SECONDS + ${ROUND_TIMEOUT:-1800}))
while (( SECONDS < DEADLINE )); do
    n_alive=0
    for p in $rpid0 $rpid1 $rpid2; do kill -0 "$p" 2>/dev/null && n_alive=$((n_alive + 1)); done
    (( n_alive == 0 )) && break
    sleep 5
done
if (( SECONDS >= DEADLINE )); then
    echo "TP=3 ranks TIMED OUT — logs follow"; cat "$WORK"/rank-*.log; exit 1
fi
for rank in 0 1 2; do
    echo "--- rank $rank:"; cat "$WORK/rank-$rank.log"
    grep -q 'TP-GATE RANK' "$WORK/rank-$rank.log" || { echo "rank $rank FAILED (no RANK line)"; exit 1; }
    grep -q 'panicked\|RUST_BACKTRACE' "$WORK/rank-$rank.log" && { echo "rank $rank FAILED (panic in log)"; exit 1; } || true
done

R0_FP=$(grep 'TP-GATE RANK' "$WORK/rank-0.log" | sed 's/.*fp=\([0-9a-f]*\).*/\1/')
R1_FP=$(grep 'TP-GATE RANK' "$WORK/rank-1.log" | sed 's/.*fp=\([0-9a-f]*\).*/\1/')
R2_FP=$(grep 'TP-GATE RANK' "$WORK/rank-2.log" | sed 's/.*fp=\([0-9a-f]*\).*/\1/')
R0_ARGMAX=$(grep 'TP-GATE RANK' "$WORK/rank-0.log" | sed 's/.*argmax=\([0-9]*\).*/\1/')

echo "=== verdicts"
if [ "$R0_FP" != "$R1_FP" ] || [ "$R0_FP" != "$R2_FP" ]; then
    echo "FAIL: ranks disagree ($R0_FP / $R1_FP / $R2_FP)"; exit 1
fi
echo "rank agreement: PASS ($R0_FP)"
if [ "$R0_FP" == "$REF_FP" ]; then
    echo "TP=3 vs order-faithful reference: BIT-EXACT PASS ($R0_FP)"
else
    echo "FAIL: TP=3 ($R0_FP) != reference ($REF_FP)"; exit 1
fi
if [ "$R0_ARGMAX" == "$MONO_ARGMAX" ]; then
    echo "greedy token vs plain TP=1: MATCH (argmax $R0_ARGMAX; logits fingerprint differs by the recorded order class: tp=$R0_FP mono=$MONO_FP)"
else
    echo "NOTE: greedy token differs vs plain TP=1 (tp=$R0_ARGMAX mono=$MONO_ARGMAX) — tolerance-class divergence, record it"
fi

echo "TP-WIRE3-PIPELINE PASS"
