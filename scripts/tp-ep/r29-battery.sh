#!/usr/bin/env bash
# EP round 29 standing battery at the branch tip (fishtank, x86). The
# GB10-only run gates (TP-RING-LOCAL loopback n=2/3/4, the EP selftest
# fabric, the 35B EP=3 gate) run on 9b99 — scripts/tp-ep/.
#   1. cargo build --workspace (default features)
#   2. cargo test --workspace --exclude tempura-bench-gpu
#   3. tp-ring dep edge (engine nixl+uverbs compile — the crate runs its own batteries in its own repo, org #7)
#   4. engine nixl + server nixl test batteries
#   5. pd-quality BOTH anchors (gemma 14536.398604 bits 40cc64330577bdf9,
#      qwen3 16-chunk nll 13160.893604 bits 40c9b47261a060f3)
#   6. tp-server-equivalence (must not regress)
#   7. Kani DIFF-SCOPED — the round-modified code's harnesses only (the
#      a2a sub-harness set), tightened per-property forms
# STANDING POLICY: Kani is DIFF-SCOPED per round (granularity is a design
# obligation: sub-harnesses one property class each); unrelated harnesses
# live in the CI shard under the memory cap. FAIL-CLOSED on the above.
# Grep EP29-BATTERY PASS. NO DeepSeek anywhere (the round's ban).
set -uo pipefail
# aarch64 exception (#58, org #9 option b): repo pin is stable 1.101.0;
# aarch64's NEON gates need the nightly — env wins over rust-toolchain.toml.
if [ "$(uname -m)" = "aarch64" ]; then export RUSTUP_TOOLCHAIN=nightly-2027-01-01; fi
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

step "3: tp-ring dep edge (org #7 flip: the crate's unit batteries run in the tp-ring repo; here the git dep's feature surface must compile through tempura's consumers)"
cargo check -q -p tempura-engine --features "nixl uverbs"; check $? "tp-ring dep edge (engine nixl+uverbs)"

step "4: engine nixl + server nixl"
cargo test -q -p tempura-engine --features nixl 2>&1 | tail -3; check ${PIPESTATUS[0]} "engine nixl"
cargo test -q -p tempura-server --features nixl 2>&1 | tail -3; check ${PIPESTATUS[0]} "server nixl"

step "5: pd-quality both anchors"
bash scripts/pd-quality.sh 2>&1 | tail -6
if grep -q "nll 14536.398604" "$LOG" && grep -q "bits 40cc64330577bdf9" "$LOG"; then
    echo "OK: pd-quality gemma anchor BIT-EXACT"
else
    echo "BATTERY FAIL: pd-quality gemma anchor"; fail=1
fi
MODEL="$HOME/.cache/tempura/models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf" CHUNKS=16 \
    bash scripts/pd-quality.sh 2>&1 | tail -6
if grep -q "nll 13160.893604" "$LOG" && grep -q "bits 40c9b47261a060f3" "$LOG"; then
    echo "OK: pd-quality qwen3 anchor BIT-EXACT"
else
    echo "BATTERY FAIL: pd-quality qwen3 anchor"; fail=1
fi

step "6: tp-server-equivalence (TP round 26's gate — the EP round must not regress it)"
bash scripts/tp-server-equivalence.sh 2>&1 | tail -6
check $? "tp-server-equivalence"

step "7: Kani — DIFF-SCOPED (scripts/tp-ep/r29-kani.sh: the harnesses
covering the code the round MODIFIED — the a2a plan math + the
phase-overlap reorder buffer; unrelated/unmapped harnesses in the CI
shard; walls documented there)"
bash scripts/tp-ep/r29-kani.sh 2>&1 | tail -6
check $? "kani diff-scoped set"
if [ "$fail" = 0 ]; then echo "EP29-BATTERY PASS"; else echo "EP29-BATTERY FAIL"; exit 1; fi

