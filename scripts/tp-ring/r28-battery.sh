#!/usr/bin/env bash
# The standard-class battery at the branch tip (fishtank, x86) — the same
# battery the spike's close-out ran, plus the uverbs-feature build check:
#   1. cargo build --workspace (default features — uverbs must not regress)
#   2. cargo test --workspace --exclude tempura-bench-gpu
#   3. tp-ring default (no features) + nixl + uverbs unit tests
#   4. TP-RING-LOCAL loopback N=2/3/4 (the NIXL wire gates)
#   5. tp-ring uverbs BUILD (x86 has no RDMA device: build + unit gates
#      only; the RUN gates live on the GB10s)
#   6. engine nixl + server nixl test batteries
#   7. pd-quality BOTH anchors (gemma 14548.260667 bits 40cc6a215d8c1ec1,
#      qwen3 13156.103714 bits 40c9b20d467fc76c)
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

step "3: tp-ring default + nixl + uverbs unit"
cargo test -q -p tp-ring; check $? "tp-ring default"
cargo test -q -p tp-ring --features nixl; check $? "tp-ring nixl"
cargo test -q -p tp-ring --features uverbs; check $? "tp-ring uverbs (unit; RDMA runs gated on GB10)"
cargo build -q -p tp-ring --features "nixl uverbs"; check $? "tp-ring combined-feature build"

step "4: TP-RING-LOCAL N=2/3/4 (loopback NIXL)"
for n in 2 3 4; do
    bash scripts/tp-ring/run-local.sh "$n" 2>&1 | tail -2; check $? "tp-ring local N=$n"
done

step "6: engine nixl + server nixl batteries"
cargo test -q -p tempura-engine --features nixl 2>&1 | tail -3; check ${PIPESTATUS[0]} "engine nixl"
cargo test -q -p tempura-server --features nixl 2>&1 | tail -3; check ${PIPESTATUS[0]} "server nixl"

step "7: pd-quality both anchors"
bash scripts/pd-quality.sh 2>&1 | tail -8; check $? "pd-quality (gemma 14548.260667 bits 40cc6a215d8c1ec1 / qwen3 13156.103714 bits 40c9b20d467fc76c)"

if [ "$fail" -eq 0 ]; then
    echo "UVWIRE-BATTERY PASS"
else
    echo "UVWIRE-BATTERY FAIL"
    exit 1
fi
