#!/usr/bin/env bash
# EP round 29 — the DIFF-SCOPED kani set (the standing policy: the
# round-blocking harnesses are the ones covering the code the round
# MODIFIED; this round = the a2a plan math + the phase-overlap reorder
# buffer). One harness at a time, bounded windows, under the MEMORY CAP
# (ulimit -v form — the AGENTS-blessed fallback; the systemd-run wrapper
# drops the service environment (cargo PATH) on this host).
#
# Verified times at the branch tip (fishtank, load ~25): classify 0.06s,
# own_roundtrip 0.07s, block_partition 10.1s, frame_roundtrip 11.1s.
#
# kani_dispatch_targets_bounds_fixed is CI-SHARDED (documented wall: the
# fn's dynamic Vec building aborts CBMC paths at same_allocation, 7500+
# SliceContains unwind iterations even with ALL-CONCRETE inputs — the
# property stays exhaustively unit-gated).
set -uo pipefail
cd "$(dirname "$0")/../.."
fail=0
for h in kani_arrival_classify kani_own_roundtrip kani_frame_roundtrip_bounded kani_expert_block_partition; do
    kout=$(bash -c "ulimit -v 33400000; timeout 900 cargo kani --package tp-ring --lib -Z unstable-options --ignore-global-asm --harness alltoall::kani_proofs::$h" 2>&1)
    t=$(echo "$kout" | grep -oE "Verification Time: [0-9.]+s" | head -1)
    if echo "$kout" | grep -q "successfully verified harnesses, 0 failures"; then
        echo "OK: kani $h ($t)"
    else
        echo "KANI FAIL: $h"; echo "$kout" | tail -4; fail=1
    fi
done
if [ "$fail" = 0 ]; then echo "OK: kani diff-scoped set (4/4)"; else echo "KANI DIFF-SCOPED FAIL"; exit 1; fi
