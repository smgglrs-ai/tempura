#!/usr/bin/env bash
# EP round 29 standing battery at the branch tip (fishtank, x86) — the
# r28 battery minus the GB10-only run gates (those run on 9b99):
#   1. cargo build --workspace (default features)
#   2. cargo test --workspace --exclude tempura-bench-gpu
#   3. tp-ring default + nixl + uverbs unit tests + combined build
#   4. engine nixl + server nixl test batteries
#   5. pd-quality BOTH anchors (gemma 14548.260667 bits 40cc6a215d8c1ec1,
#      qwen3 16-chunk nll 13156.103714 bits 40c9b20d467fc76c)
# FAIL-CLOSED. Grep EP29-BATTERY PASS. NO DeepSeek anywhere (the round's
# standing ban).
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

step "6: Kani (the a2a plan-math harnesses, under the cap)"
# --lib: the tp-ring BINS require transport features the kani build does
# not enable; the harnesses live in the lib. Per-harness: one CBMC process
# at a time, bounded, output captured once.
kani_fail=0
for h in kani_expert_block_partition kani_own_roundtrip kani_frame_roundtrip_bounded kani_dispatch_targets_bounds_fixed; do
    kout=$(systemd-run --user -p MemoryMax=32G -p MemorySwapMax=0 --wait \
        bash -c "cd '$PWD' && ulimit -v 33400000 && timeout 3000 cargo kani --package tp-ring --lib -Z unstable-options --ignore-global-asm --harness alltoall::kani_proofs::$h" 2>&1)
    if echo "$kout" | grep -q "successfully verified 1 harness"; then
        echo "OK: kani $h"
    else
        echo "KANI FAIL: $h"; echo "$kout" | tail -5; kani_fail=1
    fi
done
if [ "$kani_fail" = 0 ]; then echo "OK: kani a2a harnesses (4/4)"; else echo "BATTERY FAIL: kani"; fail=1; fi

if [ "$fail" = 0 ]; then echo "EP29-BATTERY PASS"; else echo "EP29-BATTERY FAIL"; exit 1; fi
