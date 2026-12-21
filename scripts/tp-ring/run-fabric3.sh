#!/usr/bin/env bash
# tp-ring THREE-NODE fabric gate: N=3, one rank per GB10 (9b99/a772/d33b),
# over the verbs fabric with PER-RANK TWO-DEVICE PINNING — the real
# triangle topology (round 27). Runs ON 9b99; drives a772 + d33b over ssh.
#
# Usage: scripts/tp-ring/run-fabric3.sh <mode>
#   mode = gate  : N=3 bit-exact vs the order-faithful reference, 3x
#   mode = bench : N=3 perf sweep at TP message shapes
#
# Ring order (rank r's succ = (r+1)%3): 9b99 -> a772 -> d33b -> 9b99.
# DEVICE PINNING (round 27, per-peer agents in tp-ring/nixl.rs): every
# rank has TWO peers on DIFFERENT mlx5 devices; the triangle's symmetry
# (PCI-verified round 27: mlx5_0..3 = enp1s0f0np0, enp1s0f1np1,
# enP2p1s0f0np0, enP2p1s0f1np1 on ALL THREE nodes) makes the per-rank
# pin IDENTICAL for this ring order: successor rides mlx5_0, predecessor
# rides mlx5_1 on every node. TEMPURA_RING_SUCC_DEV / TEMPURA_RING_PRED_DEV
# give each rank's two agents one device each (UCX multi-device lists do
# NOT resolve per-ep on the p2p triangle — round 27 finding).
#
#   9b99:  mlx5_0 -> a772 (10.12.0.0/31), mlx5_1 -> d33b (10.13.0.0/31)
#   a772:  mlx5_0 -> d33b (10.23.0.0/31), mlx5_1 -> 9b99
#   d33b:  mlx5_0 -> 9b99 (10.13.0.1),    mlx5_1 -> a772 (10.23.0.1)
#
# The coord binds the MANAGEMENT LAN (d33b has no route to 9b99's
# 10.12.0.x fabric IP — the triangle is point-to-point /31s). The
# bootstrap is tiny metadata; the data plane rides UCX/verbs.
set -euo pipefail

MODE=${1:?mode: gate|bench}
A772=${A772:-gx10-a772.local}
D33B=${D33B:-gx10-d33b.local}
COORD_IP=${COORD_IP:-192.168.1.91}
PORT=${PORT:-7336}
PROFILE=${PROFILE:-release}
SUCC_DEV=${SUCC_DEV:-mlx5_0}
PRED_DEV=${PRED_DEV:-mlx5_1}
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
WORK=/tmp/opencode/tp-ring3
mkdir -p "$WORK"

ENVV="NIXL_PREFIX=$HOME/.local/nixl152 LD_LIBRARY_PATH=$HOME/.local/ucx123ib/lib:$HOME/.local/nixl152/lib64 NIXL_PLUGIN_DIR=$HOME/.local/nixl152/lib64/plugins"
BUILD_ENV="$ENVV LIBCLANG_PATH=${LIBCLANG_PATH:-/usr/lib64/llvm22/lib64}"

BUILD_FLAGS="-p tp-ring --features nixl"
[ "$PROFILE" = release ] && BUILD_FLAGS="$BUILD_FLAGS --release"
for host in localhost "$A772" "$D33B"; do
    if [ "$host" = localhost ]; then
        (cd "$ROOT" && export $BUILD_ENV && cargo build -q $BUILD_FLAGS)
    else
        ssh "$host" "cd $ROOT && export $BUILD_ENV && cargo build -q $BUILD_FLAGS"
    fi
done

BIN="$ROOT/target/$PROFILE/tp-ring"
pids=()
cleanup() {
    for p in "${pids[@]:-}"; do kill "$p" 2>/dev/null || true; done
    ssh "$A772" "pkill -x tp-ring" 2>/dev/null || true
    ssh "$D33B" "pkill -x tp-ring" 2>/dev/null || true
}
trap cleanup EXIT

wait_pids() {
    local timeout_s=$1; shift
    local -a rpids=("$@")
    local deadline=$((SECONDS + timeout_s))
    while (( SECONDS < deadline )); do
        local alive=0
        for p in "${rpids[@]}"; do
            kill -0 "$p" 2>/dev/null && alive=$((alive + 1))
        done
        (( alive == 0 )) && return 0
        sleep 2
    done
    echo "ROUND TIMEOUT after ${timeout_s}s — killing ranks + coord (rank logs follow)"
    for p in "${rpids[@]:-}"; do kill "$p" 2>/dev/null || true; done
    return 1
}

# one collective round at world 3 across the three nodes.
#   host spec: rank:node  where node = local | a772 | d33b
run_round() {
    local elems=$1; shift
    local mode=$1; shift
    local -a descs=("$@")
    rm -f "$WORK"/rank-*.log
    (export $ENVV; exec "$BIN" coord --world 3 --port "$PORT") > "$WORK/coord.log" 2>&1 &
    pids+=($!)
    sleep 1
    local -a rpids=()
    for d in "${descs[@]}"; do
        local rank=${d%%:*}; local node=${d##*:}
        local common="--rank $rank --world 3 --coord $COORD_IP:$PORT --elems $elems --seg-elems ${SEG:-4096} --slots ${SLOTS:-16}"
        case "$node" in
        local)
            (export $ENVV TEMPURA_RING_SUCC_DEV=$SUCC_DEV TEMPURA_RING_PRED_DEV=$PRED_DEV; exec "$BIN" rank "$mode" $common) > "$WORK/rank-$rank.log" 2>&1 &
            rpids+=($!);;
        a772)
            ssh "$A772" "cd $ROOT && export $ENVV TEMPURA_RING_SUCC_DEV=$SUCC_DEV TEMPURA_RING_PRED_DEV=$PRED_DEV && exec $ROOT/target/$PROFILE/tp-ring rank $mode $common" > "$WORK/rank-$rank.log" 2>&1 &
            rpids+=($!);;
        d33b)
            ssh "$D33B" "cd $ROOT && export $ENVV TEMPURA_RING_SUCC_DEV=$SUCC_DEV TEMPURA_RING_PRED_DEV=$PRED_DEV && exec $ROOT/target/$PROFILE/tp-ring rank $mode $common" > "$WORK/rank-$rank.log" 2>&1 &
            rpids+=($!);;
        esac
    done
    if ! wait_pids "${ROUND_TIMEOUT:-240}" "${rpids[@]}"; then
        for d in "${descs[@]}"; do
            local rank=${d%%:*}
            echo "--- rank $rank log:"; cat "$WORK/rank-$rank.log"
        done
        return 1
    fi
    local n_ok=0
    for d in "${descs[@]}"; do
        local rank=${d%%:*}
        if grep -q "RING_RANK_OK\|RING_BENCH" "$WORK/rank-$rank.log"; then
            n_ok=$((n_ok + 1))
        else
            echo "rank $rank did not succeed:"; cat "$WORK/rank-$rank.log"
        fi
    done
    [ "$n_ok" -eq 3 ]
}

case "$MODE" in
gate)
    for run in 1 2 3; do
        if run_round 65536 gate "0:local" "1:a772" "2:d33b"; then
            cat "$WORK"/rank-*.log
            echo "TP-RING-FABRIC3 gate run $run PASS (N=3, one rank per node, 256 KiB)"
        else
            echo "TP-RING-FABRIC3 gate run $run FAIL"; exit 1
        fi
    done
    ;;
bench)
    for kb in 1 4 16 64 256 1024 4096; do
        elems=$((kb * 1024 / 4))
        if run_round "$elems" bench "0:local" "1:a772" "2:d33b"; then
            cat "$WORK"/rank-*.log
        else
            echo "TP-RING-FABRIC3 bench FAIL at ${kb} KiB"; exit 1
        fi
    done
    echo "TP-RING-FABRIC3 bench sweep done"
    ;;
*)
    echo "unknown mode $MODE"; exit 1;;
esac
