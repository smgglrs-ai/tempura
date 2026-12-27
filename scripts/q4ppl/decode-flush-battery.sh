#!/usr/bin/env bash
# #49 decode-flush channel: N sequential engine cutile battery runs at one
# tree, default test parallelism (the 32-way contention repro class), with
# per-run logs + a fail-closed summary. The serial mode is the control
# baseline (--test-threads=1, recorded clean at every prior tree).
#
# Usage: decode-flush-battery.sh <tree-dir> <label> <runs> [parallel|serial]
# Logs land in /tmp/opencode/49-<label>/run-<i>.log + summary.txt.
#
# GUARDS (the san-tiny lessons): crate-root oxide PTX must be non-empty
# (the empty-embed trap is a different numerics class); the ambient env
# must carry NO TEMPURA_* var (bisects contaminate arms); the summary
# records git HEAD + nproc so a run is attributable.
set -uo pipefail

TREE=$1; LABEL=$2; RUNS=$3; MODE=${4:-parallel}
cd "$TREE" || { echo "FATAL: no tree $TREE"; exit 1; }

for f in tools/oxide-gemv/oxide_gemv.ptx tools/oxide-gemv-q4k/oxide_gemv_q4k.ptx \
         tools/oxide-gemv-q6k/oxide_gemv_q6k.ptx tools/oxide-decode-attn/oxide_decode_attn.ptx; do
    [ -s "$f" ] || { echo "FATAL: crate-root $f missing/empty (fresh-worktree PTX trap)"; exit 1; }
done
if env | grep -q '^TEMPURA_'; then
    echo "FATAL: TEMPURA_* set in env -- a bisected battery is not this battery:"; env | grep '^TEMPURA_'
    exit 1
fi

OUT=/tmp/opencode/49-$LABEL
mkdir -p "$OUT"
: > "$OUT/summary.txt"
echo "tree=$(git rev-parse --short HEAD) ($(git log -1 --format=%cI)) label=$LABEL mode=$MODE runs=$RUNS nproc=$(nproc) start=$(date --iso-8601=seconds)" >> "$OUT/summary.txt"

for i in $(seq 1 "$RUNS"); do
    log="$OUT/run-$i.log"
    if [ "$MODE" = serial ]; then
        cargo test -p tempura-engine --features cutile,oxide-gemv -- --test-threads=1 > "$log" 2>&1
    else
        cargo test -p tempura-engine --features cutile,oxide-gemv > "$log" 2>&1
    fi
    rc=$?
    # the FIRST test-result line is the lib battery; the last is the
    # doc-test stub (0 tests) -- grep tail -1 undercounts.
    res=$(grep -m1 '^test result:' "$log")
    fails=$(grep -E '^    \S+::\S+' "$log" | tr -d ' ' | paste -sd, -)
    # failure classes: NUMERIC (assert/max-diff divergences) vs 700
    # (sticky DriverError illegal-memory-access collateral, the Xid class)
    n700=$(grep -c 'DriverError(700' "$log" || true)
    nnum=$(grep -cE 'max diff|max \|diff\||left: .* right: |assertion' "$log" || true)
    echo "run$i exit=$rc | $res | failed=[$fails] | class700=$n700 classNumeric=$nnum | end=$(date +%T)" >> "$OUT/summary.txt"
    # divergence shapes: the panic sites + the left/right + max-diff lines
    grep -A4 "panicked at" "$log" | head -40 >> "$OUT/divergences-$i.txt" 2>/dev/null || true
done
echo "DONE $LABEL $(date --iso-8601=seconds)" >> "$OUT/summary.txt"
cat "$OUT/summary.txt"
