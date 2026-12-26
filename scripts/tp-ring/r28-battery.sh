#!/usr/bin/env bash
# The standard-class battery at the branch tip (fishtank, x86) — the same
# battery the spike's close-out ran, plus the uverbs-feature build check:
#   1. cargo build --workspace (default features — uverbs must not regress)
#   2. cargo test --workspace --exclude tempura-bench-gpu
#   3. tp-ring dep edge (engine nixl+uverbs compile — org #7: the crate's
#      unit batteries + loopback gates run in the tp-ring repo)
#   4. (moved to the tp-ring repo — TP-RING-LOCAL N=2/3/4 is its
#      scripts/run-local.sh)
#   5. (moved with 4 — the uverbs build check is the tp-ring repo's CI arm)
#   6. engine nixl + server nixl test batteries
#   7. pd-quality BOTH anchors (gemma 14536.398604 bits 40cc64330577bdf9,
#      qwen3 13160.893604 bits 40c9b47261a060f3)
# FAIL-CLOSED. Grep UVWIRE-BATTERY PASS.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
LOG=/tmp/opencode/uvwire-battery.log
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

step "3: tp-ring dep edge (org #7 flip: the crate's unit batteries + the TP-RING-LOCAL loopback gates run in the tp-ring repo — cargo test there + scripts/run-local.sh; here the git dep's feature surface must compile through tempura's own consumers)"
cargo check -q -p tempura-engine --features "nixl uverbs"; check $? "tp-ring dep edge (engine nixl+uverbs)"

step "4: (moved to the tp-ring repo — TP-RING-LOCAL N=2/3/4 lives there as scripts/run-local.sh)"

step "6: engine nixl + server nixl batteries"
cargo test -q -p tempura-engine --features nixl 2>&1 | tail -3; check ${PIPESTATUS[0]} "engine nixl"
cargo test -q -p tempura-server --features nixl 2>&1 | tail -3; check ${PIPESTATUS[0]} "server nixl"

step "7: pd-quality both anchors"
bash scripts/pd-quality.sh 2>&1 | tail -8; check $? "pd-quality (gemma 14536.398604 bits 40cc64330577bdf9 / qwen3 13160.893604 bits 40c9b47261a060f3)"

if [ "$fail" -eq 0 ]; then
    echo "UVWIRE-BATTERY PASS"
else
    echo "UVWIRE-BATTERY FAIL"
    exit 1
fi
