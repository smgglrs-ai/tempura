#!/usr/bin/env bash
# EP round 29 — the DIFF-SCOPED kani set (the standing policy: the
# round-blocking harnesses are the ones covering the code the round
# MODIFIED; this round = the a2a plan math + the phase-overlap reorder
# buffer). One harness at a time, bounded windows, under the MEMORY CAP
# (ulimit -v form — the AGENTS-blessed fallback; the systemd-run wrapper
# drops the service environment (cargo PATH) on this host).
#
# Verified times at the branch tip (fishtank, load ~25): classify 0.06s,
# own_roundtrip 0.07s, block_partition 9.2s.
#
# CI-SHARDED (documented dynamic-Vec walls — CBMC path aborts at
# same_allocation + multi-thousand SliceContains/Range-fold unwinds even
# with ALL-CONCRETE inputs; the fns BUILD Vecs, which is the class):
#   kani_dispatch_targets_bounds_fixed   (dispatch_targets builds Vec<Vec<_>>)
#   kani_frame_roundtrip_bounded         (frame_parse pushes per-element Vecs)
# The frame harness DID deliver its real finding in-round (the zero-row
# row_elems CONTRACT — absent from an empty payload; now documented +
# asserted) before hitting the Vec machinery; both properties stay
# exhaustively unit-gated and the wire tests re-assemble real frames.
# CI-shard verdicts for both: pending in kani.yml's tp-ring shard.
set -uo pipefail
cd "$(dirname "$0")/../.."
fail=0
for h in kani_arrival_classify kani_own_roundtrip kani_expert_block_partition; do
    kout=$(bash -c "ulimit -v 33400000; timeout 900 cargo kani --package tp-ring --lib -Z unstable-options --ignore-global-asm --harness alltoall::kani_proofs::$h" 2>&1)
    t=$(echo "$kout" | grep -oE "Verification Time: [0-9.]+s" | head -1)
    if echo "$kout" | grep -q "successfully verified harnesses, 0 failures"; then
        echo "OK: kani $h ($t)"
    else
        echo "KANI FAIL: $h"; echo "$kout" | tail -4; fail=1
    fi
done
if [ "$fail" = 0 ]; then echo "OK: kani diff-scoped set (3/3 in-round; 2 CI-sharded walls documented)"; else echo "KANI DIFF-SCOPED FAIL"; exit 1; fi
