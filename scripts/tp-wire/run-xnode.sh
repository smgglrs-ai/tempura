#!/usr/bin/env bash
# TP round 27: cross-node TP=2 engine gate over the VERBS fabric (the
# round-24 queued item (5b) — the engine-level cross-node run did not
# exist; every engine TP=2 gate to date was loopback). Runs ON 9b99,
# rank 1 on a772 over ssh. Ring order 9b99 -> a772 -> 9b99: rank 0 pins
# mlx5_0 (its a772-facing port), rank 1 pins mlx5_1 (its 9b99-facing
# port) — single agent each (succ == pred at world 2).
#
# FAIL-CLOSED: prints TP-WIRE-XNODE PASS only on full success.
#
# Usage: scripts/tp-wire/run-xnode.sh <model.gguf> [tokens]
# Env: PROFILE, SEG/SLOTS, DECODE, A772, QUANT (default 1 — pass QUANT=0
# for the f32-dequant class on small models).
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
PORT=${PORT:-7345}
A772=${A772:-gx10-a772.local}
COORD_IP=${COORD_IP:-192.168.1.91}
QUANT=${QUANT:-1}
[ "$QUANT" = 1 ] && QFLAG="--quant" || QFLAG=""
# PIN: optional prefix applied to EVERY stage (ref/mono/rank0/rank1) —
# e.g. PIN="taskset -c 5-9,15-19" for the GB10 X925 set (the 2026-12-11
# big.LITTLE rule: unpinned runs land half their threads on the 2.8-GHz
# A725s; the r23-baseline numbers were default-affinity, so compare
# same-class or pin both sides).
PIN=${PIN:-}
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
WORK=/tmp/opencode/tp-wire-x
mkdir -p "$WORK"

ENVV="NIXL_PREFIX=$HOME/.local/nixl152 LD_LIBRARY_PATH=$HOME/.local/ucx123ib/lib:$HOME/.local/nixl152/lib64 NIXL_PLUGIN_DIR=$HOME/.local/nixl152/lib64/plugins"
# BUILD_ENV rides BOTH the local build and the ssh-remote peer build;
# RUSTUP_TOOLCHAIN=nightly-2027-01-01 is the aarch64 exception (#58) —
# the peer is a GB10; its rust-toolchain.toml pin is stable 1.101.0.
BUILD_ENV="$ENVV RUSTUP_TOOLCHAIN=nightly-2027-01-01 LIBCLANG_PATH=${LIBCLANG_PATH:-/usr/lib64/llvm22/lib64}"

BIN="$ROOT/target/$PROFILE/examples/tp_gate"
BUILD_FLAGS="-p tempura-engine --features nixl --example tp_gate"
[ "$PROFILE" = release ] && BUILD_FLAGS="$BUILD_FLAGS --release"
(cd "$ROOT" && export $BUILD_ENV && cargo build -q $BUILD_FLAGS)
ssh "$A772" "cd $ROOT && export $BUILD_ENV && cargo build -q $BUILD_FLAGS"

pids=()
cleanup() {
    for p in "${pids[@]:-}"; do kill "$p" 2>/dev/null || true; done
    ssh "$A772" "pkill -x tp_gate" 2>/dev/null || true
}
trap cleanup EXIT

echo "=== stage 1: order-faithful reference (in-process, world 2, this node)"
(export $ENVV; $PIN "$BIN" ref --model "$MODEL" $QFLAG --world 2 --tokens "$TOKENS" --bench 0) | tee "$WORK/ref.log"
grep -q 'TP-GATE REF' "$WORK/ref.log"
REF_FP=$(grep 'TP-GATE REF' "$WORK/ref.log" | sed 's/.*fp=\([0-9a-f]*\).*/\1/')

echo "=== stage 2: plain TP=1 (tolerance-class comparison + perf baseline)"
(export $ENVV; $PIN "$BIN" mono --model "$MODEL" $QFLAG --world 1 --tokens "$TOKENS") | tee "$WORK/mono.log"
MONO_FP=$(grep 'TP-GATE MONO' "$WORK/mono.log" | sed 's/.*fp=\([0-9a-f]*\).*/\1/')
MONO_ARGMAX=$(grep 'TP-GATE MONO' "$WORK/mono.log" | sed 's/.*argmax=\([0-9]*\).*/\1/')

echo "=== stage 3: TP=2 over the verbs fabric (rank 0 here, rank 1 on $A772)"
rm -f "$WORK"/rank-*.log
(export $ENVV; exec "$BIN" coord --world 2 --port "$PORT") > "$WORK/coord.log" 2>&1 &
pids+=($!)
sleep 1
(export $ENVV TEMPURA_RING_SUCC_DEV=mlx5_0 TEMPURA_RING_PRED_DEV=mlx5_0; exec $PIN "$BIN" rank --rank 0 --world 2 --coord $COORD_IP:$PORT --model "$MODEL" $QFLAG --tokens "$TOKENS" --decode "$DECODE" --bench 3 --seg-elems "$SEG" --slots "$SLOTS") > "$WORK/rank-0.log" 2>&1 &
pids+=($!)
ssh "$A772" "cd $ROOT && export $ENVV TEMPURA_RING_SUCC_DEV=mlx5_1 TEMPURA_RING_PRED_DEV=mlx5_1 && exec $PIN $ROOT/target/$PROFILE/examples/tp_gate rank --rank 1 --world 2 --coord $COORD_IP:$PORT --model $MODEL $QFLAG --tokens $TOKENS --decode $DECODE --bench 3 --seg-elems $SEG --slots $SLOTS" > "$WORK/rank-1.log" 2>&1 &
pids+=($!)

DEADLINE=$((SECONDS + ${ROUND_TIMEOUT:-1800}))
while (( SECONDS < DEADLINE )); do
    n_alive=0
    for p in "${pids[@]:1}"; do kill -0 "$p" 2>/dev/null && n_alive=$((n_alive + 1)); done
    (( n_alive == 0 )) && break
    sleep 5
done
if (( SECONDS >= DEADLINE )); then
    echo "TP=2 ranks TIMED OUT — logs follow"; cat "$WORK"/rank-*.log; exit 1
fi
for rank in 0 1; do
    echo "--- rank $rank:"; cat "$WORK/rank-$rank.log"
    grep -q 'TP-GATE RANK' "$WORK/rank-$rank.log" || { echo "rank $rank FAILED"; exit 1; }
    grep -q 'panicked\|RUST_BACKTRACE' "$WORK/rank-$rank.log" && { echo "rank $rank FAILED (panic)"; exit 1; } || true
done

R0_FP=$(grep 'TP-GATE RANK' "$WORK/rank-0.log" | sed 's/.*fp=\([0-9a-f]*\).*/\1/')
R1_FP=$(grep 'TP-GATE RANK' "$WORK/rank-1.log" | sed 's/.*fp=\([0-9a-f]*\).*/\1/')
R0_ARGMAX=$(grep 'TP-GATE RANK' "$WORK/rank-0.log" | sed 's/.*argmax=\([0-9]*\).*/\1/')

echo "=== verdicts"
[ "$R0_FP" == "$R1_FP" ] || { echo "FAIL: ranks disagree ($R0_FP vs $R1_FP)"; exit 1; }
echo "rank agreement: PASS ($R0_FP)"
[ "$R0_FP" == "$REF_FP" ] && echo "TP=2 vs order-faithful reference: BIT-EXACT PASS ($R0_FP)" \
    || { echo "FAIL: TP=2 ($R0_FP) != reference ($REF_FP)"; exit 1; }
if [ "$R0_ARGMAX" == "$MONO_ARGMAX" ]; then
    echo "greedy token vs plain TP=1: MATCH (argmax $R0_ARGMAX; order class: tp=$R0_FP mono=$MONO_FP)"
else
    echo "NOTE: greedy token differs vs plain TP=1 (tp=$R0_ARGMAX mono=$MONO_ARGMAX) — tolerance class, record it"
fi
echo "TP-WIRE-XNODE PASS"
