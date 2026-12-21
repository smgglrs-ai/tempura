#!/usr/bin/env bash
# tp-ring fabric gate + bench: the REAL cross-node gates over the GB10
# point-to-point link (9b99 <-> a772). Runs ON 9b99; drives a772 over ssh.
#
# Usage: scripts/tp-ring/run-fabric.sh <mode>
#   mode = gate2 : N=2, rank0 on 9b99 + rank1 on a772, bit-exact, run 3x
#          gate3 : N=3, ranks 0+1 on 9b99, rank2 on a772 (topology generality
#                  without touching d33b)
#          bench : N=2 perf sweep at TP message shapes
#
# GB10 facts (rounds 21+24): fabric link 10.12.0.0/31 (9b99 enp1s0f0np0 =
# 10.12.0.0, a772 enp1s0f1np1 = 10.12.0.1); UCX_NET_DEVICES pinned to the
# fabric interface ONLY, UCX_TLS UNSET; NIXL 1.5.2 + the VERBS UCX 1.23
# build at ~/.local/ucx123ib (round 24: the round-21 ucx123 prefix is
# --without-verbs — every cross-node put rode emulated TCP at ~0.5-0.8
# GB/s; ucx123ib loads via LD_LIBRARY_PATH ordering, same 1.23.0 ABI).
# Pinning per the round-24 map (PCI-verified symmetric on all three
# nodes): mlx5_0 = enp1s0f0np0, mlx5_1 = enp1s0f1np1, mlx5_2 =
# enP2p1s0f0np0, mlx5_3 = enP2p1s0f1np1.
set -euo pipefail

MODE=${1:?mode: gate2|gate3|gate3x|bench}
PEER=${PEER:-gx10-a772.local}
MY_DEV=${MY_DEV:-mlx5_0}
PEER_DEV=${PEER_DEV:-mlx5_1}
MY_FAB_IP=${MY_FAB_IP:-10.12.0.0}
PORT=${PORT:-7334}
PROFILE=${PROFILE:-release}
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
WORK=/tmp/opencode/tp-ring
mkdir -p "$WORK"

ENVV="NIXL_PREFIX=$HOME/.local/nixl152 LD_LIBRARY_PATH=$HOME/.local/ucx123ib/lib:$HOME/.local/nixl152/lib64 NIXL_PLUGIN_DIR=$HOME/.local/nixl152/lib64/plugins"
BUILD_ENV="$ENVV LIBCLANG_PATH=${LIBCLANG_PATH:-/usr/lib64/llvm22/lib64}"

# Build on BOTH nodes (the aarch64 build is a tp-ring-only workspace member
# selection — origin/main's kernels crate does not build on aarch64 yet).
# ALWAYS rebuild: a present-but-stale binary after a git reset is exactly
# the failure mode that cost a debugging round. The profile flag is
# computed LOCALLY — the peer's env does not carry $PROFILE.
BUILD_FLAGS="-p tp-ring --features nixl"
[ "$PROFILE" = release ] && BUILD_FLAGS="$BUILD_FLAGS --release"
test -x "$ROOT/target/$PROFILE/tp-ring" || (cd "$ROOT" && export $BUILD_ENV && cargo build -q $BUILD_FLAGS)
ssh "$PEER" "cd $ROOT && export $BUILD_ENV && cargo build -q $BUILD_FLAGS"

BIN="$ROOT/target/$PROFILE/tp-ring"
pids=()
cleanup() { for p in "${pids[@]:-}"; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT

# Wait for background pids with a deadline; kills them (and the coord) and
# returns nonzero on timeout — a rank that died at birth must FAIL the
# round, not hang it.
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
    for p in "${pids[@]:-}"; do kill "$p" 2>/dev/null || true; done
    return 1
}

# one collective round: world N, rank descriptions "rank:where"
#   where = local | peer
run_round() {
    local world=$1; shift
    local elems=$1; shift
    local mode=$1; shift
    local -a descs=("$@")
    rm -f "$WORK"/rank-*.log
    (export $ENVV; exec "$BIN" coord --world "$world" --port "$PORT") > "$WORK/coord.log" 2>&1 &
    pids+=($!)
    sleep 1
    local -a rpids=()
    for d in "${descs[@]}"; do
        local rank=${d%%:*}; local where=${d##*:}
        local common="--rank $rank --world $world --coord $MY_FAB_IP:$PORT --elems $elems --seg-elems ${SEG:-4096} --slots ${SLOTS:-16}"
        if [ "$where" = local ]; then
            (export $ENVV TEMPURA_RING_SUCC_DEV=$MY_DEV TEMPURA_RING_PRED_DEV=$MY_DEV; exec "$BIN" rank "$mode" $common) > "$WORK/rank-$rank.log" 2>&1 &
            rpids+=($!)
        else
            ssh "$PEER" "cd $ROOT && export $ENVV TEMPURA_RING_SUCC_DEV=$PEER_DEV TEMPURA_RING_PRED_DEV=$PEER_DEV && exec $ROOT/target/$PROFILE/tp-ring rank $mode $common" > "$WORK/rank-$rank.log" 2>&1 &
            rpids+=($!)
        fi
    done
    # WAIT for the rank processes with a deadline (coord exits by itself
    # after the broadcast; the ranks carry the verdicts).
    if ! wait_pids "${ROUND_TIMEOUT:-180}" "${rpids[@]}"; then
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
    [ "$n_ok" -eq "$world" ]
}

case "$MODE" in
gate2)
    for run in 1 2 3; do
        if run_round 2 65536 gate "0:local" "1:peer"; then
            cat "$WORK"/rank-*.log
            echo "TP-RING-FABRIC gate2 run $run PASS (N=2 cross-node, 256 KiB)"
        else
            echo "TP-RING-FABRIC gate2 run $run FAIL"; exit 1
        fi
    done
    ;;
gate3)
    if run_round 3 65536 gate "0:local" "1:local" "2:peer"; then
        cat "$WORK"/rank-*.log
        echo "TP-RING-FABRIC gate3 PASS (N=3: two ranks on 9b99, one on a772)"
    else
        echo "TP-RING-FABRIC gate3 FAIL"; exit 1
    fi
    ;;
bench)
    # TP message shapes: bytes -> elems (f32)
    for kb in 1 4 16 64 256 1024 4096; do
        elems=$((kb * 1024 / 4))
        if run_round 2 "$elems" bench "0:local" "1:peer"; then
            cat "$WORK"/rank-*.log
        else
            echo "TP-RING-FABRIC bench FAIL at ${kb} KiB"; exit 1
        fi
    done
    echo "TP-RING-FABRIC bench sweep done"
    ;;
*)
    echo "unknown mode $MODE"; exit 1;;
esac
