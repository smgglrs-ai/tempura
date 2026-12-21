#!/usr/bin/env bash
# THE HEAD-TO-HEAD (the spike report's missing final row): ring collective
# GB/s at the standard TP shapes over EACH wire — NIXL/UCX vs uverbs — same
# hosts (9b99 <-> a772), same window (slots/seg caps), same shapes, run
# back-to-back so the box load is comparable. Prints the comparison lines
# (med_us IS the small-collective latency) + the box state for the record.
#
# Usage: scripts/tp-ring/run-uvwire-head2head.sh [shapes_kb...]
# Env: SHAPES_KB="1 4 16 64 256 1024 4096" default; the NIXL arm needs the
# standard GB10 NIXL env (baked in below); the uverbs arm needs NONE.
set -euo pipefail

PEER=${PEER:-gx10-a772.local}
MY_DEV=${MY_DEV:-mlx5_0}
PEER_DEV=${PEER_DEV:-mlx5_1}
MY_FAB_IP=${MY_FAB_IP:-10.12.0.0}
PROFILE=${PROFILE:-release}
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
WORK=/tmp/opencode/uvwire-h2h
mkdir -p "$WORK"

NIXL_PREFIX="$HOME/.local/nixl152"
NIXL_LD="LD_LIBRARY_PATH=$HOME/.local/ucx123ib/lib:$HOME/.local/nixl152/lib64"
NIXL_PLUGIN_DIR="$NIXL_PREFIX/lib64/plugins"

echo "=== build BOTH wires on BOTH nodes (separate feature sets — feature
unification would link libnixl into the tp-uvring binary, whose whole
point is being nixl-FREE at runtime)"
export NIXL_PREFIX="$NIXL_PREFIX" LD_LIBRARY_PATH="$HOME/.local/ucx123ib/lib:$HOME/.local/nixl152/lib64" NIXL_PLUGIN_DIR="$NIXL_PLUGIN_DIR"
export LIBCLANG_PATH="${LIBCLANG_PATH:-/usr/lib64/llvm22/lib64}"
REL=$([ "$PROFILE" = release ] && echo --release)
cargo build -q -p tp-ring --features nixl $REL
cargo build -q -p tp-ring --features uverbs $REL
ssh "$PEER" "cd $ROOT && export NIXL_PREFIX=$NIXL_PREFIX LD_LIBRARY_PATH=$HOME/.local/ucx123ib/lib:$HOME/.local/nixl152/lib64 NIXL_PLUGIN_DIR=$NIXL_PLUGIN_DIR LIBCLANG_PATH=$LIBCLANG_PATH && cargo build -q -p tp-ring --features nixl $REL && cargo build -q -p tp-ring --features uverbs $REL"

# env for the LOCAL ranks (functions — a packaged 'export ...;' string
# never gets its semicolon re-parsed after word splitting).
env_nixl() {
    export NIXL_PREFIX="$NIXL_PREFIX" NIXL_PLUGIN_DIR="$NIXL_PLUGIN_DIR"
    export LD_LIBRARY_PATH="$HOME/.local/ucx123ib/lib:$HOME/.local/nixl152/lib64"
    export TEMPURA_RING_SUCC_DEV="$MY_DEV" TEMPURA_RING_PRED_DEV="$MY_DEV"
}
env_uv() {
    export TEMPURA_RING_SUCC_DEV="$MY_DEV" TEMPURA_RING_PRED_DEV="$MY_DEV"
}

# bench_pair <wire:nixl|uverbs> <elems>
bench_pair() {
    local wire=$1 elems=$2 bin port remote_bin
    if [ "$wire" = nixl ]; then
        bin=$ROOT/target/$PROFILE/tp-ring; remote_bin=tp-ring; port=41795
    else
        bin=$ROOT/target/$PROFILE/tp-uvring; remote_bin=tp-uvring; port=41796
    fi
    local common="--elems $elems --seg-elems ${SEG:-4096} --slots ${SLOTS:-16}"
    rm -f "$WORK"/rank-*.log
    if [ "$wire" = nixl ]; then ( env_nixl; exec "$bin" coord --world 2 --port "$port" )
      else ( env_uv;    exec "$bin" coord --world 2 --port "$port" ); fi > "$WORK/coord.log" 2>&1 &
    local cp=$!
    sleep 1
    if [ "$wire" = nixl ]; then
        ( env_nixl; exec "$bin" rank bench --rank 0 --world 2 --coord "$MY_FAB_IP:$port" $common ) > "$WORK/rank-0.log" 2>&1 &
    else
        ( env_uv;    exec "$bin" rank bench --rank 0 --world 2 --coord "$MY_FAB_IP:$port" $common ) > "$WORK/rank-0.log" 2>&1 &
    fi
    local r0=$!
    if [ "$wire" = nixl ]; then
        ssh "$PEER" "cd $ROOT && export NIXL_PREFIX=$NIXL_PREFIX $NIXL_LD NIXL_PLUGIN_DIR=$NIXL_PLUGIN_DIR TEMPURA_RING_SUCC_DEV=$PEER_DEV TEMPURA_RING_PRED_DEV=$PEER_DEV && exec $ROOT/target/$PROFILE/$remote_bin rank bench --rank 1 --world 2 --coord $MY_FAB_IP:$port $common" > "$WORK/rank-1.log" 2>&1 &
    else
        ssh "$PEER" "cd $ROOT && export TEMPURA_RING_SUCC_DEV=$PEER_DEV TEMPURA_RING_PRED_DEV=$PEER_DEV && exec $ROOT/target/$PROFILE/$remote_bin rank bench --rank 1 --world 2 --coord $MY_FAB_IP:$port $common" > "$WORK/rank-1.log" 2>&1 &
    fi
    local r1=$!
    local deadline=$((SECONDS + ${ROUND_TIMEOUT:-300}))
    local alive=2
    while (( SECONDS < deadline && alive > 0 )); do
        alive=0
        for p in "$r0" "$r1"; do kill -0 "$p" 2>/dev/null && alive=$((alive + 1)); done
        sleep 2
    done
    kill "$cp" 2>/dev/null || true
    if (( alive > 0 )); then
        echo "h2h: $wire elems=$elems TIMEOUT — rank logs:"; kill "$r0" "$r1" 2>/dev/null || true
        cat "$WORK"/rank-*.log
        return 1
    fi
    grep -h "RING_BENCH" "$WORK"/rank-*.log | sed "s/^/[$wire] /"
    grep -q RING_BENCH "$WORK"/rank-0.log && grep -q RING_BENCH "$WORK"/rank-1.log
}

SHAPES=${*:-${SHAPES_KB:-"1 4 16 64 256 1024 4096"}}
for kb in $SHAPES; do
    elems=$((kb * 1024 / 4))
    bench_pair nixl "$elems" || { echo "HEAD-TO-HEAD FAIL (nixl, ${kb} KiB)"; exit 1; }
    bench_pair uverbs "$elems" || { echo "HEAD-TO-HEAD FAIL (uverbs, ${kb} KiB)"; exit 1; }
done

echo "=== fabric/box state for the record:"
h2h_state() { ssh "$1" "uptime; free -g | head -2; ps aux --sort=-%pcpu | grep -v 'ps aux\\|grep' | head -3" 2>/dev/null; }
h2h_state gx10-9b99.local || true
h2h_state "$PEER" || true
echo "HEAD-TO-HEAD DONE"
