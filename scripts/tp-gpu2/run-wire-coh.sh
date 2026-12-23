#!/usr/bin/env bash
# GPU PHASE ROUND 2 (round 33) — THE WIRE-LEVEL COHERENCE GATE: the
# round-32 COH-F/COH-R probes promoted to the REAL ring protocol, over
# composite wire buffers (TEMPURA_WIRE_COMPOSITE=1: reg_mr ->
# cuMemHostRegister(DEVICEMAP), one buffer for NIC + SMs + CPU).
#
# Legs per rank (tp-uv-coh, see crates/tp-ring/src/bin/tp_uv_coh.rs):
#   ALLOC  — the wire bind produces live dev ptrs on every I/O buffer
#   SM-CPU — the CPU reads back the SM-written collective input exactly
#   COH-R  — the NIC ships SM-written pages; the collective is BIT-EXACT
#            vs ring_reference
#   COH-F  — the SM checksums the peer-NIC-written bytes == CPU checksum
#   ZCP-A2A (round 34) — the SM writes an a2a frame's payload straight
#            into the wire's SEND slot (composite dev VA); the peer
#            parses those pages bit-exact (the zero-copy send path's
#            kernel-written coherence)
#
# Modes: LOOPBACK=1 (default) runs both ranks on 9b99 (one GPU, two
# processes); FABRIC=1 runs rank 1 on a772 over the 10.12.0.0/31 pair
# (9b99 mlx5_0 <-> a772 mlx5_1). X925-pinned CPU legs.
set -euo pipefail
PIN=${PIN:-taskset -c 5-9,15-19}
PORT=${PORT:-29539}
ELEMS=${ELEMS:-8192}
W=${W:-~/Code/github.com/smgglrs-ai/tempura-tp-gpu}
BIN="$W/target/release/tp-uv-coh"
R1=${R1:-gx10-a772.local}
MODE=${MODE:-loopback}
if [ -n "${FABRIC:-}" ]; then MODE=fabric; fi
WORK=$(mktemp -d /tmp/opencode/coh.XXXX)

check_gpu_free() {
    local host=$1
    local busy
    busy=$(ssh -o ConnectTimeout=8 "$host" "nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l" 2>/dev/null || echo "?")
    [ "$busy" = "0" ] || { echo "GPU on $host has $busy compute processes — standing one-instance rule"; exit 1; }
}

check_gpu_free gx10-9b99.local
[ "$MODE" = fabric ] && check_gpu_free "$R1"

echo "== build"
if [ -z "${SKIP_BUILD:-}" ]; then
    cd "$W" && cargo build -q --release -p tp-ring --features uverbs --bins
    [ "$MODE" = fabric ] && ssh "$R1" "cd \"$W\" && cargo build -q --release -p tp-ring --features uverbs --bins"
fi

echo "== coord"
"$BIN" coord --world 2 --port "$PORT" > "$WORK/coord.log" 2>&1 &
COORD_PID=$!
sleep 1
cleanup() { kill "$COORD_PID" 2>/dev/null || true; pkill -x tp-uv-coh 2>/dev/null || true; ssh "$R1" "pkill -x tp-uv-coh" 2>/dev/null || true; }
trap cleanup EXIT

run_rank() { # rank host dev coord log
    local r=$1 host=$2 dev=$3 coord=$4 log=$5
    if [ "$host" = localhost ]; then
        env TEMPURA_WIRE_COMPOSITE=1 TEMPURA_RING_SUCC_DEV=$dev TEMPURA_RING_PRED_DEV=$dev \
            $PIN "$BIN" gate --rank "$r" --world 2 --coord "$coord" --elems "$ELEMS" \
            > "$log" 2>&1 &
    else
        ssh "$host" "cd \"$W\" && export TEMPURA_WIRE_COMPOSITE=1 TEMPURA_RING_SUCC_DEV=$dev TEMPURA_RING_PRED_DEV=$dev && $PIN \"$BIN\" gate --rank $r --world 2 --coord $coord --elems $ELEMS" > "$log" 2>&1 &
    fi
}

if [ "$MODE" = loopback ]; then
    # both ranks on this node; the single link rides mlx5_0 (loopback
    # traffic stays on the host — the device only matters for the QP).
    run_rank 0 localhost mlx5_0 "127.0.0.1:$PORT" "$WORK/rank-0.log"
    run_rank 1 localhost mlx5_0 "127.0.0.1:$PORT" "$WORK/rank-1.log"
else
    # 9b99 mlx5_0 <-> a772 mlx5_1 (the 10.12.0.0/31 pair)
    run_rank 0 localhost mlx5_0 "192.168.1.91:$PORT" "$WORK/rank-0.log"
    run_rank 1 "$R1" mlx5_1 "192.168.1.91:$PORT" "$WORK/rank-1.log"
fi
pids=($!)
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done

echo "================ RESULTS ================="
for r in 0 1; do
    echo "--- rank $r ---"
    grep -E "COH_" "$WORK/rank-$r.log" || { echo "rank $r produced no COH lines:"; tail -5 "$WORK/rank-$r.log"; fail=1; }
done
ok=1
for r in 0 1; do
    grep -q "COH_RANK_OK" "$WORK/rank-$r.log" || { echo "RANK $r COH GATE FAILED"; ok=0; }
    grep -q "ZCP_A2A rank=$r PASS" "$WORK/rank-$r.log" || { echo "RANK $r ZCP-A2A LEG FAILED"; ok=0; }
done
[ "$fail" = 0 ] || { echo "a rank process FAILED"; ok=0; }
if [ "$ok" = 1 ]; then
    echo "UV-COH-$MODE PASS (composite wire buffers, SM<->NIC coherent through the real ring protocol)"
else
    echo "UV-COH-$MODE FAIL"; exit 1
fi
