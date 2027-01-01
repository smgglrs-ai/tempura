#!/usr/bin/env bash
# The #51 stall hunt: N sequential tp-server-equivalence runs, counting
# RING_AG_STALL lines in the preserved rank logs (KEEP=1). Each run gets
# its own PORT_BASE (no port reuse) and a bounded wall (timeout 1200s —
# a stalled request hangs to the 300s request timeout, then the gate
# FAILS closed).
#
# Usage: scripts/tp-stall-hunt.sh <n_runs> [grace_ms]
#   grace_ms: TEMPURA_TP_FLUSH_GRACE_MS for the runs (default: the fix's
#   200; pass 0 for the round-26 A/B arm).
# Env: passes through HUNT_TAG for log naming.
set -uo pipefail   # no -e: a run's failure is a DATA POINT, not a hunt error

cd "$(dirname "$0")/.."
N=${1:?n_runs}
GRACE=${2:-200}
HUNT_TAG="${HUNT_TAG:-hunt}"
LOG=/tmp/opencode/tp51-${HUNT_TAG}.log

STALLED=0
FAILED=0
CLEAN=0
for i in $(seq 1 "$N"); do
    PORT=$((9900 + RANDOM % 30))
    RUN_LOG=/tmp/opencode/tp51-${HUNT_TAG}-run$i.log
    T0=$SECONDS
    KEEP=1 PORT_BASE=$PORT TEMPURA_TP_FLUSH_GRACE_MS=$GRACE \
        timeout --signal=TERM --kill-after=10 1200 \
        bash scripts/tp-server-equivalence.sh > "$RUN_LOG" 2>&1
    RC=$?
    DT=$((SECONDS - T0))
    # The newest preserved dir this run created (KEEP=1).
    DIR=$(ls -dt /tmp/opencode/tp-srv.* | head -1)
    STALLS=$(cat "$DIR"/rank*.log 2>/dev/null | grep -c "RING_.*STALL" || true)
    STALLS=${STALLS:-0}
    if [ "$RC" -eq 0 ]; then
        CLEAN=$((CLEAN + 1))
        VERDICT=CLEAN
    elif [ "$STALLS" -gt 0 ]; then
        STALLED=$((STALLED + 1))
        VERDICT=STALLED
    else
        FAILED=$((FAILED + 1))
        VERDICT=FAILED
    fi
    echo "run $i: $VERDICT rc=$RC stalls=$STALLS ${DT}s dir=$DIR" | tee -a "$LOG"
done
echo "== hunt summary ($N runs, grace=${GRACE}ms): clean=$CLEAN stalled=$STALLED failed-other=$FAILED" | tee -a "$LOG"
