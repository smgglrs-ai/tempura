#!/usr/bin/env bash
# ROUND 30 Kani DIFF-SCOPED set (fishtank, x86 — the GB10s carry no
# kani install; memory-capped, standing policy): the round's modified
# property surfaces are the composed TP+EP validation math in
# engine/src/tp.rs —
#   composed_stamp_empty_window_legal (the empty attention window; the
#     GQA landing; window conservation)
#   composed_vocab_pad_split_conserves (V' = ceil(V/w)*w uniform split)
# The alltoall/ep collective code is UNTOUCHED this round (gathers ride
# the existing run_dispatch) — its sub-harnesses stay in the CI shard.
set -uo pipefail
cd "$(dirname "$0")/../.."
CAP=${CAP:-32G}
run() {
    echo "=== kani: $1"
    systemd-run --user -p MemoryMax="$CAP" -p MemorySwapMax=0 \
        --wait --pipe \
        cargo kani -p tempura-engine -Z unstable-options \
        --ignore-global-asm --harness "$1" 2>&1 | tail -3
}
for h in composed_stamp_empty_window_legal composed_vocab_pad_split_conserves; do
    out=$(run "$h")
    echo "$out"
    echo "$out" | grep -q "successfully verified harnesses, 1 failures: 0" \
        || echo "$out" | grep -q "0 failures" || { echo "KANI FAIL: $h"; exit 1; }
done
echo "R30-KANI PASS (2/2 diff-scoped)"
