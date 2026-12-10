#!/usr/bin/env bash
# UvWire FABRIC gate + bench over the GB10 p2p link (9b99 <-> a772).
# Runs ON 9b99; drives a772 over ssh. The uverbs twin of run-fabric.sh —
# NO NIXL env at all (the uverbs feature is zero-dep).
#
# Usage: scripts/tp-ring/run-uvwire-fabric.sh <mode>
#   mode = gate2 : N=2, rank0 on 9b99 + rank1 on a772, bit-exact, run 3x
#          gate3 : N=3, ranks 0+1 on 9b99, rank2 on a772
#          bench : N=2 perf sweep at the standard TP shapes (KiB coll.)
#
# Fabric map (round 24/27, PCI-verified): 9b99 mlx5_0 <-> a772 mlx5_1 over
# 10.12.0.0/31. Device pins via TEMPURA_RING_SUCC_DEV/PRED_DEV (the same
# knobs the NIXL wire reads — raw uverbs routes by dgid+sgid_index so the
# pin is exact, no UCX ep-resolution involved).
set -euo pipefail

MODE=${1:?mode: gate2|gate3|bench}
PEER=${PEER:-gx10-a772.local}
MY_DEV=${MY_DEV:-mlx5_0}
PEER_DEV=${PEER_DEV:-mlx5_1}
MY_FAB_IP=${MY_FAB_IP:-10.12.0.0}
PORT=${PORT:-41794}
PROFILE=${PROFILE:-release}
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
WORK=/tmp/opencode/uvwire-fabric
mkdir -p "$WORK"

# ALWAYS rebuild (the stale-binary-after-reset failure mode).
cargo build -q -p tp-ring --features uverbs $( [ "$PROFILE" = release ] && echo --release )
ssh "$PEER" "cd $ROOT && cargo build -q -p tp-ring --features uverbs $( [ "$PROFILE" = release ] && echo --release )"

BIN="$ROOT/target/$PROFILE/tp-uvring"
pids=()
cleanup() { for p in "${pids[@]:-}"; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT

wait_pids() {
    local timeout_s=$1; shift
    local -a rpids=("$@")
    local deadline=$((SECONDS + timeout_s))
    while (( SECONDS < deadline )); do
        local alive=0
        for p in "${rpids[@]}"; do kill -0 "$p" 2>/dev/null && alive=$((alive + 1)); done
        (( alive == 0 )) && return 0
        sleep 2
    done
    echo "ROUND TIMEOUT after ${timeout_s}s — killing (rank logs follow)"
    for p in "${rpids[@]:-}"; do kill "$p" 2>/dev/null || true; done
    for p in "${pids[@]:-}"; do kill "$p" 2>/dev/null || true; done
    return 1
}

run_round() {
    local world=$1; shift
    local elems=$1; shift
    local mode=$1; shift
    local -a descs=("$@")
    rm -f "$WORK"/rank-*.log
    "$BIN" coord --world "$world" --port "$PORT" > "$WORK/coord.log" 2>&1 &
    pids+=($!)
    sleep 1
    local -a rpids=()
    for d in "${descs[@]}"; do
        local rank=${d%%:*}; local where=${d##*:}
        local common="--rank $rank --world $world --coord $MY_FAB_IP:$PORT --elems $elems --seg-elems ${SEG:-4096} --slots ${SLOTS:-16}"
        if [ "$where" = local ]; then
            (export TEMPURA_RING_SUCC_DEV=$MY_DEV TEMPURA_RING_PRED_DEV=$MY_DEV; exec "$BIN" rank "$mode" $common) > "$WORK/rank-$rank.log" 2>&1 &
            rpids+=($!)
        else
            ssh "$PEER" "cd $ROOT && export TEMPURA_RING_SUCC_DEV=$PEER_DEV TEMPURA_RING_PRED_DEV=$PEER_DEV && exec $ROOT/target/$PROFILE/tp-uvring rank $mode $common" > "$WORK/rank-$rank.log" 2>&1 &
            rpids+=($!)
        fi
    done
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
    (( n_ok == world ))
}

case "$MODE" in
gate2)
    for run in 1 2 3; do
        if run_round 2 65536 gate "0:local" "1:peer"; then
            grep -h "RING_RANK_OK" "$WORK"/rank-*.log
            echo "UVWIRE-FABRIC gate2 run $run PASS (N=2 cross-node, 256 KiB, bit-exact)"
        else
            echo "UVWIRE-FABRIC gate2 run $run FAIL"; exit 1
        fi
    done
    ;;
gate3)
    if run_round 3 65536 gate "0:local" "1:local" "2:peer"; then
        grep -h "RING_RANK_OK" "$WORK"/rank-*.log
        echo "UVWIRE-FABRIC gate3 PASS (N=3: two ranks on 9b99, one on a772 — two-link QP topology)"
    else
        echo "UVWIRE-FABRIC gate3 FAIL"; exit 1
    fi
    ;;
bench)
    # The standard TP shapes (the head-to-head sweep); cross-node 4096 KiB
    # rides two 256 KiB-capped posts per run chunk by construction.
    for kb in 1 4 16 64 256 1024 4096; do
        elems=$((kb * 1024 / 4))
        if run_round 2 "$elems" bench "0:local" "1:peer"; then
            grep -h "RING_BENCH" "$WORK"/rank-*.log
        else
            echo "UVWIRE-FABRIC bench FAIL at ${kb} KiB"; exit 1
        fi
    done
    echo "UVWIRE-FABRIC bench sweep done"
    ;;
*)
    echo "unknown mode $MODE"; exit 1;;
esac
