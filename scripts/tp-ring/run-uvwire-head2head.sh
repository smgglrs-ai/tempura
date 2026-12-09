#!/usr/bin/env bash
# THE HEAD-TO-HEAD (the spike report's missing final row): ring collective
# GB/s at the standard TP shapes over EACH wire — NIXL/UCX vs uverbs — same
# hosts (9b99 <-> a772), same window (slots/BATCH caps), same shapes, run
# back-to-back so the box load is comparable. Prints the comparison table
# + the decode-shape latency rows (med_us IS the small-collective latency).
#
# Usage: scripts/tp-ring/run-uvwire-head2head.sh [shapes_kb...]
# Env: SHAPES_KB="1 4 16 64 256 1024 4096" default; NIXL env vars as in
# run-fabric.sh (the NIXL arm needs them); the uverbs arm needs NONE.
set -euo pipefail

PEER=${PEER:-gx10-a772.local}
MY_DEV=${MY_DEV:-mlx5_0}
PEER_DEV=${PEER_DEV:-mlx5_1}
MY_FAB_IP=${MY_FAB_IP:-10.12.0.0}
PROFILE=${PROFILE:-release}
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
WORK=/tmp/opencode/uvwire-h2h
mkdir -p "$WORK"

NIXL_ENV="NIXL_PREFIX=$HOME/.local/nixl152 LD_LIBRARY_PATH=$HOME/.local/ucx123ib/lib:$HOME/.local/nixl152/lib64 NIXL_PLUGIN_DIR=$HOME/.local/nixl152/lib64/plugins"
BUILD_ENV="$NIXL_ENV LIBCLANG_PATH=${LIBCLANG_PATH:-/usr/lib64/llvm22/lib64}"

echo "=== build BOTH wires on BOTH nodes"
export $BUILD_ENV
BUILD_FLAGS="-p tp-ring --features nixl,uverbs"
[ "$PROFILE" = release ] && BUILD_FLAGS="$BUILD_FLAGS --release"
cargo build -q $BUILD_FLAGS
ssh "$PEER" "cd $ROOT && export $BUILD_ENV && cargo build -q $BUILD_FLAGS"

BIN_N="$ROOT/target/$PROFILE/tp-ring"
BIN_U="$ROOT/target/$PROFILE/tp-uvring"

# bench_pair <wire:nixl|uverbs> <elems> — one rank pair, prints both ranks'
# RING_BENCH lines. The uverbs port differs from the nixl port so back-to-
# back runs never trip a stale coord.
bench_pair() {
    local wire=$1 elems=$2
    local bin port dev_export
    if [ "$wire" = nixl ]; then bin=$BIN_N; port=7395; dev_export="export $NIXL_ENV TEMPURA_RING_SUCC_DEV=$MY_DEV TEMPURA_RING_PRED_DEV=$MY_DEV;"
    else bin=$BIN_U; port=7396; dev_export="export TEMPURA_RING_SUCC_DEV=$MY_DEV TEMPURA_RING_PRED_DEV=$MY_DEV;"; fi
    rm -f "$WORK"/rank-*.log
    ( $dev_export exec "$bin" coord --world 2 --port "$port" ) > "$WORK/coord.log" 2>&1 &
    local cp=$!
    sleep 1
    ( $dev_export exec "$bin" rank bench --rank 0 --world 2 --coord "$MY_FAB_IP:$port" --elems "$elems" --seg-elems ${SEG:-4096} --slots ${SLOTS:-16} ) > "$WORK/rank-0.log" 2>&1 &
    local r0=$!
    ssh "$PEER" "cd $ROOT && $dev_export exec $ROOT/target/$PROFILE/$( [ "$wire" = nixl ] && echo tp-ring || echo tp-uvring ) rank bench --rank 1 --world 2 --coord $MY_FAB_IP:$port --elems $elems --seg-elems ${SEG:-4096} --slots ${SLOTS:-16}" > "$WORK/rank-1.log" 2>&1 &
    local r1=$!
    local deadline=$((SECONDS + ${ROUND_TIMEOUT:-300}))
    while (( SECONDS < deadline )); do
        local alive=0
        for p in "$r0" "$r1"; do kill -0 "$p" 2>/dev/null && alive=$((alive + 1)); done
        (( alive == 0 )) && break
        sleep 2
    done
    kill "$cp" 2>/dev/null || true
    if (( alive > 0 )); then
        echo "h2h: $wire elems=$elems TIMEOUT"; kill "$r0" "$r1" 2>/dev/null || true
        cat "$WORK"/rank-*.log
        return 1
    fi
    grep -h "RING_BENCH" "$WORK"/rank-*.log | sed "s/^/[$wire] /"
    grep -ql RING_BENCH "$WORK"/rank-0.log && grep -ql RING_BENCH "$WORK"/rank-1.log
}

SHAPES=${*:-${SHAPES_KB:-"1 4 16 64 256 1024 4096"}}
for kb in $SHAPES; do
    elems=$((kb * 1024 / 4))
    bench_pair nixl "$elems" || { echo "HEAD-TO-HEAD FAIL (nixl, ${kb} KiB)"; exit 1; }
    bench_pair uverbs "$elems" || { echo "HEAD-TO-HEAD FAIL (uverbs, ${kb} KiB)"; exit 1; }
done

echo "=== fabric/box state for the record:"
h2h_up() { ssh "$1" "uptime; free -g | head -2; ps aux --sort=-%pcpu | grep -v 'ps aux\\|grep' | head -3" 2>/dev/null; }
h2h_up gx10-9b99.local || true
h2h_up "$PEER" || true
echo "HEAD-TO-HEAD DONE — parse the RING_BENCH lines above for the table"
