#!/usr/bin/env bash
# UvWire gate, local class: N ranks on THIS ONE node over real uverbs
# QPs (no NIXL install needed — the uverbs feature is zero-dep). Covers:
#   (1) the pure unit gates + the IN-PROCESS N=2 wire pair (real QPs,
#       one process, loopback bootstrap)
#   (2) multi-process gate at N=2/3/4 (the same gates the NIXL wire passes)
# Usage: scripts/tp-ring/run-uvwire-local.sh [n]   (default sweeps 2 3 4)
# Env: TEMPURA_RING_SUCC_DEV (default mlx5_0 — loopback uses one device).
# FAIL-CLOSED. Grep UVWIRE-LOCAL PASS.
set -euo pipefail

N=${1:-0}
PROFILE=${PROFILE:-release}
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
WORK=/tmp/opencode/uvwire-local
PORT=${PORT:-41793}
mkdir -p "$WORK"

echo "=== build tp-ring --features uverbs (no NIXL prefix needed)"
cargo build -q -p tp-ring --features uverbs $( [ "$PROFILE" = release ] && echo --release )
BIN="$ROOT/target/$PROFILE/tp-uvring"

echo "=== unit + in-process N=2 wire gates (cargo test)"
cargo test -q -p tp-ring --features uverbs --lib
cargo test -q -p tp-ring --features uverbs --lib uvwire:: -- --ignored

run_round() {
    local world=$1
    rm -f "$WORK"/rank-*.log
    "$BIN" coord --world "$world" --port "$PORT" > "$WORK/coord.log" 2>&1 &
    local cp=$!
    sleep 1
    local -a rp=()
    for ((r = 0; r < world; r++)); do
        "$BIN" rank gate --rank "$r" --world "$world" --coord "127.0.0.1:$PORT" \
            --elems 65536 --seg-elems 4096 --slots 16 > "$WORK/rank-$r.log" 2>&1 &
        rp+=($!)
    done
    local deadline=$((SECONDS + ${ROUND_TIMEOUT:-180}))
    while (( SECONDS < deadline )); do
        local alive=0
        for p in "${rp[@]}"; do kill -0 "$p" 2>/dev/null && alive=$((alive + 1)); done
        (( alive == 0 )) && break
        sleep 2
    done
    kill "$cp" 2>/dev/null || true
    if (( alive > 0 )); then
        echo "UVWIRE-LOCAL n=$world TIMEOUT"; for ((r=0;r<world;r++)); do cat "$WORK/rank-$r.log"; done
        exit 1
    fi
    local ok=0
    for ((r = 0; r < world; r++)); do
        grep -q RING_RANK_OK "$WORK/rank-$r.log" && ok=$((ok + 1)) || { echo "rank $r FAILED:"; cat "$WORK/rank-$r.log"; }
    done
    if [ "$ok" -eq "$world" ]; then
        echo "UVWIRE-LOCAL gate n=$world PASS (256 KiB collective, bit-exact)"
    else
        echo "UVWIRE-LOCAL gate n=$world FAIL ($ok/$world)"; exit 1
    fi
}

if [ "$N" -gt 0 ]; then
    run_round "$N"
else
    for n in 2 3 4; do run_round "$n"; done
fi
echo "UVWIRE-LOCAL PASS"
