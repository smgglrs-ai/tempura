#!/usr/bin/env bash
# Sanitizer gate: compute-sanitizer over the serving-path GEMV kernels.
#
# Runs memcheck on bench-probe-q4k-batch, bench-probe-q6k-batch and
# bench-decode-ops (the probes drive the sm120 kpar8 / kpar8_db / batch
# GEMV kernels in isolation on random native-GGUF blocks; bench-decode-ops
# covers the wider decode kernel set on real weights), plus racecheck and
# initcheck on the two probes. FAILS on any sanitizer error OR any
# application-level FAIL -- a kernel that passes its numerics probe while
# reading out of bounds is not green (the 2026-11-17 kpar8 dual_block
# OOB reads passed every output gate for weeks; benign OOB reads can fault
# at allocation boundaries -- the historical "error 700 at ~896 blocks"
# class -- or read retired memory under cuda-oxide's allocator).
#
# Usage: bash scripts/sanitizer-gate.sh   (on fishtank, repo root)
#   COMPUTE_SANITIZER=/path/to/compute-sanitizer  (default: first found in
#   PATH or /usr/local/cuda/bin)
set -uo pipefail

cd "$(dirname "$0")/.."

SAN="${COMPUTE_SANITIZER:-$(command -v compute-sanitizer || true)}"
if [ -z "$SAN" ] && [ -x /usr/local/cuda/bin/compute-sanitizer ]; then
    SAN=/usr/local/cuda/bin/compute-sanitizer
fi
if [ -z "$SAN" ]; then
    echo "[sanitizer-gate] compute-sanitizer not found" >&2
    exit 1
fi

RUN=$(mktemp -d /tmp/sanitizer-gate.XXXXXX)
trap 'rm -rf "$RUN"' EXIT

log() { echo "[sanitizer-gate] $*"; }

log "building bench binaries..."
cargo build --release -p tempura-bench-gpu \
    --bin bench-probe-q4k-batch --bin bench-probe-q6k-batch --bin bench-decode-ops \
    || { log "build failed"; exit 1; }

fail=0

# run TOOL BIN LOGNAME -- fails on app failure or any sanitizer error.
# memcheck/initcheck report "ERROR SUMMARY: N errors"; racecheck reports
# "RACECHECK SUMMARY: N hazards displayed".
run() {
    local tool="$1"
    local bin="$2"
    local name="$3"
    local log="$RUN/$name.log"
    log "$tool: $bin -> $log"
    "$SAN" --tool "$tool" --print-limit 100000 \
        "./target/release/$bin" > "$log" 2>&1
    local rc=$?
    if [ $rc -ne 0 ]; then
        echo "  FAIL: $bin exited $rc under $tool"
        fail=1
    fi
    local pattern summary
    if [ "$tool" = racecheck ]; then
        pattern="RACECHECK SUMMARY: 0 hazards"
    else
        pattern="ERROR SUMMARY: 0 errors"
    fi
    summary=$(grep -h "SUMMARY" "$log" | tail -1)
    if ! grep -q "$pattern" "$log"; then
        echo "  FAIL: $bin sanitizer errors under $tool ($summary)"
        fail=1
    else
        echo "  PASS ($summary)"
    fi
}

# memcheck: everything (OOB reads/writes).
run memcheck bench-probe-q4k-batch memcheck-q4k
run memcheck bench-probe-q6k-batch memcheck-q6k
run memcheck bench-decode-ops memcheck-decode-ops

# racecheck on the q6k probe. The bar.sync rewrite (2026-12-11, the ignition
# round) replaced the release/acquire cross-warp handoff in ALL four q6k
# kpar8-family entries with the q4k family's bar.sync rendezvous — the
# measured 1.43M racecheck hazards on kpar8_moe are GONE (0 "Race reported"
# lines in the full-battery racecheck log, /tmp/opencode/q6k-racecheck-merged
# run 2026-12-11) and the LAST handoff allowlist entry is RETIRED. Any race
# on the q6k side now FAILS the gate — zero documented exceptions.
run_racecheck_q6k() {
    local log="$RUN/racecheck-q6k.log"
    log "racecheck: bench-probe-q6k-batch -> $log"
    # TEMPURA_Q6K_PROBE_MAX_SPLIT_M=16: racecheck's per-access tracking
    # consumes most of the 32 GB card over the full q6k battery; without
    # the cap the lm_head m=128 mmq-split S=4 partials (263 MB) OOM and the
    # probe exits nonzero (2026-12-02). The split/J arms at m<=16 still gate
    # those kernels against the same CPU mirrors on every shape.
    TEMPURA_Q6K_PROBE_MAX_SPLIT_M=16 \
        TEMPURA_Q6K_PROBE_NO_PTX_ARMS=1 \
        "$SAN" --tool racecheck --print-limit 100000 \
        ./target/release/bench-probe-q6k-batch > "$log" 2>&1
    local rc=$?
    if [ $rc -ne 0 ]; then
        echo "  FAIL: bench-probe-q6k-batch exited $rc under racecheck"
        fail=1
    fi
    local other
    other=$(grep "Race reported between" "$log" || true)
    if [ -n "$other" ]; then
        echo "  FAIL: racecheck hazards (the handoff allowlist is RETIRED — any race fails):"
        echo "$other" | head -5
        fail=1
    else
        echo "  PASS (zero hazards)"
    fi
}

# racecheck + initcheck: the probes are cheap; skip via SAN_GATE_FAST=1.
if [ -z "${SAN_GATE_FAST:-}" ]; then
    for tool in racecheck initcheck; do
        run "$tool" bench-probe-q4k-batch "$tool-q4k"
        if [ "$tool" = racecheck ]; then
            # 2026-12-11 (branch ignition, merged): the handoff allowlist is
            # FULLY RETIRED. History: the kpar8_db/db cross-warp reduce used
            # a release/acquire counter handoff racecheck cannot model
            # (allowlisted 2026-11 with SASS audits); the db/db_batch
            # entries retired 2026-12-03 via the Lean-verified twins; and
            # the final entry (kpar8_moe+0x19a0) retired NOW -- the ignition
            # round replaced the release/acquire handoff in ALL four q6k
            # kpar8-family PTX entries with the q4k-bar.sync rendezvous
            # after the N=20-churn hunt implicated it as ignition culprit #1
            # (1.43M live hazard pairs; 0 hazards post-fix measured over the
            # full battery under racecheck). Any race in ANY kernel now
            # fails the gate -- zero documented exceptions.
            run_racecheck_q6k

        else
            run "$tool" bench-probe-q6k-batch "$tool-q6k"
        fi
    done
fi

if [ $fail -ne 0 ]; then
    echo "=== sanitizer-gate: FAIL (logs in $RUN) ==="
    exit 1
fi
echo "=== sanitizer-gate: PASS ==="
