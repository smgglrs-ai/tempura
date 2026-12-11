#!/usr/bin/env bash
# ROUND 30 standing battery — ON THE GB10s (the platform directive,
# 2026-12-11: aarch64 IS the deployment arch; fishtank drops to the x86
# compile-check role only). This driver runs ON a GB10 (a772 preferred —
# the anchors live there; the composed-35B fabric gate needs the
# triangle and runs separately via run-fabric3.sh on 9b99).
#   1. cargo build --workspace (default features)
#   2. cargo test --workspace --excl bench-gpu
#   3. tp-ring default + nixl + uverbs unit batteries
#   4. engine nixl + server nixl test batteries
#   5. pd-quality BOTH anchors — the bits must equal the standing
#      x86-recorded values (gemma nll 14548.260667 bits 40cc6a215d8c1ec1;
#      qwen3 CHUNKS=16 nll 13156.103714 bits 40c9b20d467fc76c): CPU f32
#      math is deterministic cross-arch for these paths — a bit delta on
#      aarch64 is a REAL FINDING, not noise.
#   6. tp-server-equivalence (the composed round must not regress TP
#      serving)
#   7. Kani DIFF-SCOPED (the round's new validation sub-harnesses) —
#      runs on FISHTANK (kani is x86-installed there; the GB10s have no
#      kani): memory-capped, seconds per harness. NOT part of this
#      driver — scripts/tp-compose/r30-kani.sh, invoked from fishtank.
# Grep R30-BATTERY PASS.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
LOG=/tmp/opencode/r30-battery.log
mkdir -p /tmp/opencode
exec > >(tee "$LOG") 2>&1

# GB10 layout (round 27): NIXL 1.5.2 at ~/.local/nixl152, UCX 1.23 at
# ~/.local/ucx123, the verbs UCX at ~/.local/ucx123ib (nixl picks it up
# via LD_LIBRARY_PATH ordering). The ~/.local/nixl152-ucx123 form is the
# FISHTANK recipe path — wrong here.
NIXL_PREFIX="${NIXL_PREFIX:-$HOME/.local/nixl152}"
export NIXL_PREFIX
export LD_LIBRARY_PATH="$NIXL_PREFIX/lib64:$HOME/.local/ucx123/lib:$HOME/.local/ucx123ib/lib"
export NIXL_PLUGIN_DIR="${NIXL_PLUGIN_DIR:-$NIXL_PREFIX/lib64/plugins}"

# big.LITTLE (verified on all three GB10s): X925 perf = 5-9,15-19
# (3.9 GHz); A725 = 0-4,10-14 (2.808 GHz). The parallel workloads run
# pinned to the perf set.
PIN=${PIN:-taskset -c 5-9,15-19}
fail=0
step() { echo "=== $1"; }
check() { if [ "$1" -ne 0 ]; then echo "BATTERY FAIL at $2"; fail=1; else echo "OK: $2"; fi; }

step "1: workspace build (default features)"
cargo build -q --workspace; check $? "workspace build"

step "2: workspace tests (excl bench-gpu)"
$PIN cargo test -q --workspace --exclude tempura-bench-gpu 2>&1 | tail -5; check ${PIPESTATUS[0]} "workspace tests"

step "3: tp-ring default + nixl + uverbs unit"
$PIN cargo test -q -p tp-ring; check $? "tp-ring default"
$PIN cargo test -q -p tp-ring --features nixl; check $? "tp-ring nixl"
$PIN cargo test -q -p tp-ring --features uverbs; check $? "tp-ring uverbs"
$PIN cargo test -q -p tp-ring --features "nixl,uverbs"; check $? "tp-ring combined"

step "4: engine nixl + server nixl"
$PIN cargo test -q -p tempura-engine --features nixl; check $? "engine nixl"
$PIN cargo test -q -p tempura-server --features nixl; check $? "server nixl"

step "5a: pd-quality gemma anchor (CHUNKS=16)"
MODEL=$HOME/.cache/tempura/models/gemma-3-1b-it-GGUF/gemma-3-1b-it-Q4_K_M.gguf \
$PIN bash scripts/pd-quality.sh 2>&1 | tail -8
grep -q "nll 14548.260667" "$LOG" && grep -q "bits 40cc6a215d8c1ec1" "$LOG" \
    && echo "OK: gemma anchor BIT-EXACT" || { echo "ANCHOR MISMATCH (gemma — real finding, do not tolerate)"; fail=1; }

step "5b: pd-quality qwen3 anchor (CHUNKS=16)"
MODEL=$HOME/.cache/tempura/models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf \
    CHUNKS=16 bash scripts/pd-quality.sh 2>&1 | tail -8
grep -q "nll 13156.103714" "$LOG" && grep -q "bits 40c9b20d467fc76c" "$LOG" \
    && echo "OK: qwen3 anchor BIT-EXACT" || { echo "ANCHOR MISMATCH (qwen3 — real finding, do not tolerate)"; fail=1; }

step "6: tp-server-equivalence"
$PIN bash scripts/tp-server-equivalence.sh; check $? "tp-server-equivalence"

if [ "$fail" = 0 ]; then echo "R30-BATTERY PASS (GB10/aarch64)"; else echo "R30-BATTERY FAIL"; exit 1; fi
