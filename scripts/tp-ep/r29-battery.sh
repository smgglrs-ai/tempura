#!/usr/bin/env bash
# EP round 29 standing battery at the branch tip (fishtank, x86). The
# GB10-only run gates (TP-RING-LOCAL loopback n=2/3/4, the EP selftest
# fabric, the 35B EP=3 gate) run on 9b99 — scripts/tp-ep/.
#   1. cargo build --workspace (default features)
#   2. cargo test --workspace --exclude tempura-bench-gpu
#   3. tp-ring default + nixl + uverbs unit tests + combined build
#   4. engine nixl + server nixl test batteries
#   5. pd-quality BOTH anchors (gemma 14548.260667 bits 40cc6a215d8c1ec1,
#      qwen3 16-chunk nll 13156.103714 bits 40c9b20d467fc76c)
#   6. tp-server-equivalence (must not regress)
#   7. Kani DIFF-SCOPED — the round-modified code's harnesses only (the
#      a2a sub-harness set), tightened per-property forms
# STANDING POLICY: Kani is DIFF-SCOPED per round (granularity is a design
# obligation: sub-harnesses one property class each); unrelated harnesses
# live in the CI shard under the memory cap. FAIL-CLOSED on the above.
# Grep EP29-BATTERY PASS. NO DeepSeek anywhere (the round's ban).
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
LOG=/tmp/opencode/ep29-battery.log
exec > >(tee "$LOG") 2>&1

NIXL_PREFIX="${NIXL_PREFIX:-$HOME/.local/nixl152-ucx123}"
export NIXL_PREFIX
export LD_LIBRARY_PATH="$NIXL_PREFIX/lib64:$HOME/.local/ucx123/lib"
export NIXL_PLUGIN_DIR="${NIXL_PLUGIN_DIR:-$NIXL_PREFIX/lib64/plugins}"

fail=0
step() { echo "=== $1"; }
check() { if [ "$1" -ne 0 ]; then echo "BATTERY FAIL at $2"; fail=1; else echo "OK: $2"; fi; }

step "1: workspace build (default features)"
cargo build -q --workspace; check $? "workspace build"

step "2: workspace tests (excl bench-gpu)"
cargo test -q --workspace --exclude tempura-bench-gpu 2>&1 | tail -5; check ${PIPESTATUS[0]} "workspace tests"

step "3: tp-ring default + nixl + uverbs unit"
cargo test -q -p tp-ring; check $? "tp-ring default"
cargo test -q -p tp-ring --features nixl; check $? "tp-ring nixl"
cargo test -q -p tp-ring --features uverbs; check $? "tp-ring uverbs (unit; RDMA runs gated on GB10)"
cargo build -q -p tp-ring --features "nixl uverbs"; check $? "tp-ring combined-feature build"

step "4: engine nixl + server nixl"
cargo test -q -p tempura-engine --features nixl 2>&1 | tail -3; check ${PIPESTATUS[0]} "engine nixl"
cargo test -q -p tempura-server --features nixl 2>&1 | tail -3; check ${PIPESTATUS[0]} "server nixl"

step "5: pd-quality both anchors"
bash scripts/pd-quality.sh 2>&1 | tail -6
if grep -q "nll 14548.260667" "$LOG" && grep -q "bits 40cc6a215d8c1ec1" "$LOG"; then
    echo "OK: pd-quality gemma anchor BIT-EXACT"
else
    echo "BATTERY FAIL: pd-quality gemma anchor"; fail=1
fi
MODEL="$HOME/.cache/tempura/models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf" CHUNKS=16 \
    bash scripts/pd-quality.sh 2>&1 | tail -6
if grep -q "nll 13156.103714" "$LOG" && grep -q "bits 40c9b20d467fc76c" "$LOG"; then
    echo "OK: pd-quality qwen3 anchor BIT-EXACT"
else
    echo "BATTERY FAIL: pd-quality qwen3 anchor"; fail=1
fi

step "6: tp-server-equivalence (TP round 26's gate — the EP round must not regress it)"
bash scripts/tp-server-equivalence.sh 2>&1 | tail -6
check $? "tp-server-equivalence"

step "7: Kani — DIFF-SCOPED (the standing policy: this round's battery runs
the harnesses covering the code the round MODIFIED — the a2a plan math +
the phase-overlap reorder buffer, in their tightened sub-harness forms;
unrelated/unmapped harnesses live in the CI shard)."
kani_fail=0
for h in kani_arrival_classify kani_own_roundtrip kani_frame_roundtrip_bounded kani_expert_block_partition kani_dispatch_targets_bounds_fixed; do
    kout=$(systemd-run --user -p MemoryMax=32G -p MemorySwapMax=0 --wait \
        bash -c "cd '$PWD' && ulimit -v 33400000 && timeout 900 cargo kani --package tp-ring --lib -Z unstable-options --ignore-global-asm --harness alltoall::kani_proofs::$h" 2>&1)
    if echo "$kout" | grep -q "successfully verified 1 harness"; then
        echo "OK: kani $h"
    else
        echo "KANI FAIL: $h"; echo "$kout" | tail -4; kani_fail=1
    fi
done
if [ "$kani_fail" = 0 ]; then echo "OK: kani diff-scoped set (5/5)"; else echo "BATTERY FAIL: kani diff-scoped"; fail=1; fi
if [ "$fail" = 0 ]; then echo "EP29-BATTERY PASS"; else echo "EP29-BATTERY FAIL"; exit 1; fi
