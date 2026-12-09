#!/usr/bin/env bash
# tp-ring local gate: N ranks on THIS ONE node (the loopback class).
# Verifies the distributed ring BIT-EXACT against the order-faithful
# reference for real multi-process NIXL/UCX transport.
#
# Usage: scripts/tp-ring/run-local.sh <n> [elems] [seg-elems] [slots]
# Env: NIXL_PREFIX / LD_LIBRARY_PATH / NIXL_PLUGIN_DIR / UCX_NET_DEVICES as
# needed for the host (GB10 defaults below; fishtank: NIXL_PREFIX=
# ~/.local/nixl152-ucx123, LD_LIBRARY_PATH=$NIXL_PREFIX/lib64:
# ~/.local/ucx123/lib). NEVER set UCX_TLS on GB10 (nixl UCX plugin rejects
# it without cuda_copy when GPUs are visible).
set -euo pipefail

N=${1:?n ranks}
ELEMS=${2:-4096}
SEG=${3:-4096}
SLOTS=${4:-16}
PORT=${PORT:-7333}
PROFILE=${PROFILE:-debug}
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
WORK=/tmp/opencode/tp-ring
mkdir -p "$WORK"

NIXL_PREFIX="${NIXL_PREFIX:-$HOME/.local/nixl152}"
export NIXL_PREFIX
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-$NIXL_PREFIX/lib64:$HOME/.local/ucx123/lib}"
export NIXL_PLUGIN_DIR="${NIXL_PLUGIN_DIR:-$NIXL_PREFIX/lib64/plugins}"

if [ ! -x "$ROOT/target/$PROFILE/tp-ring" ]; then
    export LIBCLANG_PATH="${LIBCLANG_PATH:-/usr/lib64/llvm22/lib64}"
    (cd "$ROOT" && cargo build -q -p tp-ring --features nixl)
fi
BIN="$ROOT/target/$PROFILE/tp-ring"

pids=()
cleanup() { for p in "${pids[@]:-}"; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT

# A previous run's rank logs in the shared WORK dir inflate the OK count
# (found 2026-12-09: a stale world-4 rank-2/3.log failed the n=2 gate).
# Must run BEFORE this run's launches: after them it would delete the
# current logs and fail every healthy gate 0/N (found at merge time —
# b343ac9 placed it below the wait loop).
rm -f "$WORK"/rank-*.log

"$BIN" coord --world "$N" --port "$PORT" > "$WORK/coord.log" 2>&1 &
pids+=($!)
sleep 1

for ((r = 0; r < N; r++)); do
    "$BIN" rank gate --rank "$r" --world "$N" --coord "127.0.0.1:$PORT" \
        --elems "$ELEMS" --seg-elems "$SEG" --slots "$SLOTS" \
        > "$WORK/rank-$r.log" 2>&1 &
    pids+=($!)
done

# Fail-closed wait: a rank that died at birth must FAIL the gate, not hang
# it (the coord would wait for its connection forever).
deadline=$((SECONDS + ${ROUND_TIMEOUT:-180}))
while (( SECONDS < deadline )); do
    alive=0
    for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && alive=$((alive + 1)); done
    (( alive == 0 )) && break
    sleep 2
done
if (( alive > 0 )); then
    echo "TP-RING-LOCAL TIMEOUT after $((SECONDS))s — rank logs follow"
    for ((r = 0; r < N; r++)); do echo "--- rank $r:"; cat "$WORK/rank-$r.log"; done
    exit 1
fi

fail=0
for ((r = 0; r < N; r++)); do
    if ! wait "${pids[$((r + 1))]}"; then
        echo "rank $r FAILED:"; cat "$WORK/rank-$r.log"; fail=1
    fi
done
[ "$fail" -eq 0 ] || exit 1

ok=$(grep -l RING_RANK_OK "$WORK"/rank-*.log | wc -l)
cat "$WORK"/rank-*.log
if [ "$ok" -eq "$N" ]; then
    echo "TP-RING-LOCAL PASS n=$N elems=$ELEMS seg=$SEG slots=$SLOTS"
else
    echo "TP-RING-LOCAL FAIL n=$N (only $ok/$N ranks OK)"
    exit 1
fi
