#!/usr/bin/env bash
# ROUND 30 Kani DIFF-SCOPED set (fishtank, x86 — the GB10s carry no kani
# install; memory-capped per the standing policy, ulimit -v form — the
# r29 lesson: systemd-run drops the service cargo PATH on this host).
# The round's modified property surface is the composed TP+EP validation
# math in engine/src/tp.rs:
#   composed_stamp_empty_window_legal (the EMPTY attention window —
#     KV < world; the GQA landing; window conservation)
#   composed_vocab_pad_split_conserves (V' = ceil(V/w)*w uniform split,
#     real-row conservation)
# The alltoall/ep collective code is UNTOUCHED this round (gathers ride
# the existing run_dispatch) — its sub-harnesses stay in the CI shard.
set -uo pipefail
cd "$(dirname "$0")/../.."
fail=0
for h in composed_stamp_empty_window_legal composed_vocab_pad_split_conserves; do
    kout=$(bash -c "ulimit -v 33400000; timeout 900 cargo kani --package tempura-engine -Z unstable-options --ignore-global-asm --harness tp::kani_proofs::$h" 2>&1)
    t=$(echo "$kout" | grep -oE "Verification Time: [0-9.]+s" | head -1)
    if echo "$kout" | grep -q "successfully verified harnesses, 0 failures"; then
        echo "OK: kani $h ($t)"
    else
        echo "KANI FAIL: $h"; echo "$kout" | tail -6; fail=1
    fi
done
if [ "$fail" = 0 ]; then echo "R30-KANI PASS (2/2 diff-scoped)"; else echo "R30-KANI FAIL"; exit 1; fi
