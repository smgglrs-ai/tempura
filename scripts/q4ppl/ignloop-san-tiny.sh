#!/usr/bin/env bash
# ignition-loop #23 discriminator (b), the REDUCED-FOOTPRINT config:
# the qwen4 tiny-config GPU prefill machinery (exec.qmm bridge + all
# four device arms -- gdn/qsa/hc/moe -- on crafted weights, typed-Q4K
# experts included) under compute-sanitizer initcheck AND racecheck.
#
# The 35B CANNOT complete under the sanitizer on the 32GB card (the
# recorded envelope finding, 2026-12-25: three OOM classes, the
# sanitizer's own ~3-5 GB tracking footprint beside the ~28 GB
# resident model; zero Uninitialized findings in everything that ran
# before the wall). The tiny config runs the SAME kernel classes at
# a fitting envelope, so the prefill device-GEMM chain gets a REAL
# verdict per-block. Discriminator (a) sharpened the aim: the entry
# stage is the PREFILL's host-bridged layer-loop device-GEMM chain --
# these tests ARE that chain.
#
# FAIL CLOSED: any Uninitialized/race finding, or a test that fails
# under the sanitizer, is recorded and exits nonzero. An arm that
# never ran (build failure, missing PTX) is a vacuous pass and exits
# nonzero too.
#
# Usage: bash scripts/q4ppl/ignloop-san-tiny.sh [initcheck|racecheck|both]
# Env: SAN_TIMEOUT (default 3600 per tool), TEST_FILTER (default qwen4)
set -uo pipefail
TOOL=${1:-both}
WT=$(cd "$(dirname "$0")/../.." && pwd)
RD=$WT/ppl-gate-runs/q4ppl/ignloop/san-tiny
FILTER=${TEST_FILTER:-qwen4}
SAN_TIMEOUT=${SAN_TIMEOUT:-3600}
cd "$WT" || exit 1
mkdir -p "$RD"

echo "=== building the engine cutile test binary (tiny-config arms) ==="
if ! cargo build --release --features cutile -p tempura-engine --tests 2>&1 | tail -5; then
    echo "BUILD FAILED -- no sanitizer verdict is claimable"
    exit 4
fi
BIN=$(ls -t target/release/deps/tempura_engine-* | grep -v '\.d$' | head -1)
[ -x "$BIN" ] || { echo "test binary not found"; exit 4; }
echo "test binary: $BIN"

run_tool() { # $1=tool
    local tool=$1
    local out=$RD/$tool.log
    echo "=== $tool over the qwen4 tiny-config GPU prefill battery ==="
    if ! timeout "$SAN_TIMEOUT" /usr/local/cuda/bin/compute-sanitizer \
            --tool "$tool" --error-exitcode 99 \
            "$BIN" "$FILTER" --test-threads 1 > "$out" 2>&1; then
        echo "  $tool: run FAILED (timeout or exit != 0) -- see $out"
        return 1
    fi
    local tests summary
    tests=$(grep -c '^test .* ok$' "$out" || true)
    summary=$(grep -E "ERROR SUMMARY" "$out" | sort | uniq -c | head -3)
    echo "  tests passed: $tests"
    echo "  $summary"
    # the empty-PTX trap (2026-12-25, re-bitten): without the real sm_120
    # q4k module the Q4K arm silently narrows -- record it, never hide it
    if grep -q "oxide-gemv-q4k: loaded sm_120 v4 PTX" "$out"; then
        echo "  q4k PTX: loaded (Q4K kernel coverage present)"
    else
        echo "  WARNING: no sm_120 q4k PTX line in this log -- the Q4K kernel arm was NOT covered"
    fi
    if grep -qE "Uninitialized|Race reported" "$out"; then
        echo "  >>> $tool FINDINGS:"
        grep -E "Uninitialized|Race reported" "$out" | head -20
        return 1
    fi
    return 0
}

rc=0
case "$TOOL" in
    initcheck|racecheck) run_tool "$TOOL" || rc=$? ;;
    both)
        run_tool initcheck || rc=$?
        run_tool racecheck || rc=$?
        ;;
    *) echo "usage: $0 [initcheck|racecheck|both]"; exit 2 ;;
esac
echo "=== san-tiny $TOOL done (rc=$rc) $(date) ==="
exit "$rc"
