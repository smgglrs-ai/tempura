#!/usr/bin/env bash
# ignition-loop #23 discriminator (b), the REDUCED-FOOTPRINT config:
# the qwen4 tiny-config GPU prefill machinery (exec.qmm bridge + all
# four device arms -- gdn/qsa/hc/moe -- on crafted weights, typed-Q4K
# experts included) under compute-sanitizer initcheck AND racecheck.
#
# Q4K-ARMED RE-RUN (2026-12-26): the engine test build now compiles
# the oxide PTX modules in (`--features cutile,oxide-gemv` -- the
# engine feature pulls tempura-kernels/oxide-gemv), closing the
# recorded coverage gap of the first san-tiny pass, whose clean
# verdict covered only the f32-armed kernels because the build ran
# `--features cutile` alone (issuecomment-8087681654). The PTX
# coverage is FAIL-CLOSED at both layers: the embedded out-dir PTX
# must be non-empty BEFORE the run (the empty-PTX fresh-worktree
# trap -- kernels/AGENTS.md: ensure_ptx_file's silent empty fallback
# disables ALL q4k GPU kernels, OxideQ4kGemv::try_load gates on the
# embed before the hand-written sm120 modules), and each tool's log
# must show the `oxide-gemv-q4k: loaded sm_120 v4 PTX` line AFTER
# (proof the module actually loaded and armed in that run). The run
# passes --nocapture because libtest DISCARDS the stdout/stderr of
# passing tests -- the load lines are eprintlns and the first Q4K-
# armed run finished 27/27 clean with the coverage line swallowed,
# failing its own gate (the diagnostic trail is preserved as
# *.run1-captured.log). Artifacts land in san-tiny-q4k/ -- the first
# pass's f32-armed partial logs stay in san-tiny/ as the record of
# that partial.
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
# FAIL CLOSED: any Uninitialized/race finding, a test that fails
# under the sanitizer, a missing q4k-coverage line, or a build
# failure is recorded and exits nonzero. An arm that never ran
# (build failure, missing PTX) is a vacuous pass and exits nonzero
# too.
#
# Usage: bash scripts/q4ppl/ignloop-san-tiny.sh [initcheck|racecheck|both]
# Env: SAN_TIMEOUT (default 3600 per tool), TEST_FILTER (default qwen4)
set -uo pipefail
TOOL=${1:-both}
WT=$(cd "$(dirname "$0")/../.." && pwd)
RD=$WT/ppl-gate-runs/q4ppl/ignloop/san-tiny-q4k
FILTER=${TEST_FILTER:-qwen4}
SAN_TIMEOUT=${SAN_TIMEOUT:-3600}
cd "$WT" || exit 1
mkdir -p "$RD"

echo "=== building the engine cutile+oxide-gemv test binary (Q4K-armed) ==="
if ! cargo build --release --features cutile,oxide-gemv -p tempura-engine --tests 2>&1 | tail -5; then
    echo "BUILD FAILED -- no sanitizer verdict is claimable"
    exit 4
fi
BIN=$(ls -t target/release/deps/tempura_engine-* | grep -v '\.d$' | head -1)
[ -x "$BIN" ] || { echo "test binary not found"; exit 4; }
echo "test binary: $BIN"

# pre-flight, FAIL CLOSED (the empty-PTX trap, 2026-12-25 re-bitten):
# without the real sm_120 gemv modules the Q4K arm silently narrows --
# ensure_ptx_file writes EMPTY out-dir PTXs on a host without the oxide
# binaries/crate-root PTXs, include_bytes! bakes the empties in at
# compile time, and every Q4K projection quietly falls back. Refusing
# here saves the sanitizer hour; the remediation is the kernels/AGENTS.md
# fix protocol (crate-root PTX copy + rm kernels fingerprints + rebuild).
PTX_BAD=0
for d in "$WT"/target/release/build/tempura-kernels-*/out; do
    [ -d "$d" ] || continue
    for p in oxide_q4k_gemv.ptx oxide_q6k_gemv.ptx oxide_q2_gemv.ptx; do
        if [ -e "$d/$p" ] && [ ! -s "$d/$p" ]; then
            echo "FATAL: $d/$p is EMPTY (the fresh-worktree PTX trap)"
            PTX_BAD=1
        fi
    done
done
if [ "$PTX_BAD" -ne 0 ]; then
    echo "build unusable: an embedded gemv PTX is empty -- the Q4K kernels are NOT in this binary"
    echo "fix: copy the real PTXs to the crate roots (tools/oxide-*/oxide_gemv*.ptx),"
    echo "     rm -rf target/release/build/tempura-kernels-* target/release/.fingerprint/tempura-kernels-*,"
    echo "     rebuild, re-run (kernels/AGENTS.md fix protocol)"
    exit 4
fi

run_tool() { # $1=tool
    local tool=$1
    local out=$RD/$tool.log
    echo "=== $tool over the qwen4 tiny-config GPU prefill battery ==="
    # --nocapture is LOAD-BEARING: libtest discards the stdout/stderr of
    # passing tests, and the module-load coverage lines are eprintlns --
    # the first Q4K-armed run was clean over the battery with the line
    # swallowed, invisible to the gate. Forcing capture off makes the
    # coverage evidence land in the sanitizer log where the gate reads it.
    if ! timeout "$SAN_TIMEOUT" /usr/local/cuda/bin/compute-sanitizer \
            --tool "$tool" --error-exitcode 99 \
            "$BIN" "$FILTER" --test-threads 1 --nocapture > "$out" 2>&1; then
        echo "  $tool: run FAILED (timeout or exit != 0) -- see $out"
        return 1
    fi
    local tests summary
    # the authoritative count is the harness "test result:" line -- with
    # --nocapture the engine's eprintlns interleave with the per-test
    # "ok" lines and a `^test .* ok$` count underreports (15 vs 27 in the
    # first --nocapture run)
    tests=$(grep "^test result:" "$out" | head -1)
    summary=$(grep -E "ERROR SUMMARY|RACECHECK SUMMARY" "$out" | sort | uniq -c | head -3)
    echo "  $tests"
    echo "  $summary"
    # FAIL-CLOSED coverage proof: the module must actually LOAD in this
    # run. The first san-tiny pass was clean but VACUOUS on this surface
    # (oxide-gemv off, the PTX modules absent from the binary) -- the
    # recorded gap this re-run exists to close. No line = no Q4K kernel
    # coverage = no verdict claimable.
    if grep -q "oxide-gemv-q4k: loaded sm_120 v4 PTX" "$out"; then
        echo "  q4k PTX: loaded (Q4K kernel coverage present)"
    else
        echo "  FAIL-CLOSED: no 'oxide-gemv-q4k: loaded sm_120 v4 PTX' line in $out"
        echo "  the Q4K kernel arm was NOT covered -- this run claims nothing"
        return 1
    fi
    if grep -q "oxide-gemv-q6k: loaded" "$out"; then
        echo "  q6k PTX: loaded"
    else
        echo "  (no q6k load line -- recorded, not gated: the battery arms q6k only if a test uploads a Q6K tensor)"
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
