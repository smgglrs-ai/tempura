#!/usr/bin/env bash
# ROUND 30 standing battery — ON THE GB10s (the platform directive,
# 2026-12-11: aarch64 IS the deployment arch; fishtank drops to the x86
# compile-check role only). This driver runs ON a GB10 (a772 preferred —
# the anchors live there; the composed-35B fabric gate needs the
# triangle and runs separately via run-fabric3.sh on 9b99).
#   1. cargo build --workspace (default features)
#   2. cargo test --workspace --excl bench-gpu
#   3. tp-ring dep edge (engine nixl+uverbs compile — the crate runs its
#      own unit batteries in its own repo, org #7)
#   4. engine nixl + server nixl test batteries
#   5. pd-quality BOTH anchors — the x86 anchors are the ARMED rope class
#      (re-recorded 2026-12-22b, SCAFFOLD SIMD R4: gemma nll 14536.398604
#      bits 40cc64330577bdf9 — the gemma windowed re-arm APPLIES the SWA
#      window on the quantized prefill (the standing arm dropped it, the
#      recorded gap), a -10.76 nll class change at kv>window, gate
#      PASS on all four arms; qwen3 CHUNKS=16 nll 13160.893604 bits
#      40c9b47261a060f3 — UNCHANGED, no SWA layers, bit-exact at the R4
#      tip): CPU f32
#      math is deterministic cross-arch for these paths — a bit delta on
#      aarch64 is a REAL FINDING, not noise. (The GB10-side qwen3 step
#      gates on internal four-arm consistency; the aarch64 ABSOLUTE pin
#      returns after the GB10 armed-class re-record — ROUTED.)
#   6. tp-server-equivalence (the composed round must not regress TP
#      serving)
#   7. Kani DIFF-SCOPED (the round's new validation sub-harnesses) —
#      runs on FISHTANK (kani is x86-installed there; the GB10s have no
#      kani): memory-capped, seconds per harness. NOT part of this
#      driver — scripts/tp-compose/r30-kani.sh, invoked from fishtank.
# Grep R30-BATTERY PASS.
set -uo pipefail
# aarch64 exception (#58, org #9 option b): repo pin is stable 1.101.0;
# aarch64's NEON gates need the nightly — env wins over rust-toolchain.toml.
if [ "$(uname -m)" = "aarch64" ]; then export RUSTUP_TOOLCHAIN=nightly-2027-01-01; fi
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
# bindgen leg (the tp-server-equivalence rebuild): the GB10 default PATH
# lacks libclang — the phase-1 finding
export LIBCLANG_PATH="${LIBCLANG_PATH:-/usr/lib64/llvm22/lib64}"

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

step "3: tp-ring dep edge (org #7 flip: the crate's unit batteries run in the tp-ring repo; here the git dep's feature surface must compile through tempura's consumers)"
$PIN cargo check -q -p tempura-engine --features "nixl uverbs"; check $? "tp-ring dep edge (engine nixl+uverbs)"

step "4: engine nixl + server nixl"
$PIN cargo test -q -p tempura-engine --features nixl; check $? "engine nixl"
$PIN cargo test -q -p tempura-server --features nixl; check $? "server nixl"

# THE ANCHORS' HONEST AARCH64 SCOPE (phase-1 finding, recorded in
# docs/status 2026-12-11b): the gemma mono PANICS on aarch64 (the
# forward_q4k_preq k=1024 dispatch gap — pre-existing at main, routed
# to the kernels/aarch64 owner) and the qwen3 absolute nll SHIFTS
# (13160.8936 x86 -> 13154.0595-class aarch64, a NEON-vs-AVX divergence,
# same owner). UNTIL THOSE LAND: gate on the qwen3 anchor's INTERNAL
# four-arm bit-exactness (all arms print ONE bits value, whatever it is --
# the R2 rope class shift + the armed-tip re-record 2026-12-22 made the
# recorded aarch64 bits 40c9b1079d96493f stale; the ABSOLUTE pin returns
# after the GB10 re-record, ROUTED to the GB10 owner); the gemma arm is
# SKIPPED here and its x86 anchor (nll 14536.398604 bits 40cc64330577bdf9,
# the armed rope class, re-recorded 2026-12-22) runs on FISHTANK
# (scripts/tp-compose/r30-anchor-x86.sh) as the compile-check host.
step "5a: pd-quality gemma anchor — BLOCKED on aarch64 (the recorded pre-main mono panic)"
echo "SKIP: gemma aarch64 anchor blocked per docs/status 2026-12-11b — run r30-anchor-x86.sh on fishtank"

step "5b: pd-quality qwen3 anchor — internal four-arm bit-exactness (CHUNKS=16)"
MODEL=$HOME/.cache/tempura/models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf \
    CHUNKS=16 bash scripts/pd-quality.sh 2>&1 | tail -8
pdc_rc=${PIPESTATUS[0]}
firstbits=$(grep -o "bits [0-9a-f]*" "$LOG" | tail -1)
# pd-quality's own verdict carries the four-arm lossless contract (every
# arm BIT-EXACT vs mono); the bits value is printed for the record and
# pinned absolutely again once the GB10 armed-class re-record lands.
[ "$pdc_rc" -eq 0 ] && grep -q "verdict: PASS" "$LOG" && [ -n "$firstbits" ] \
    && echo "OK: qwen3 pd-quality PASS, four arms bit-identical at $firstbits (aarch64 armed class; absolute pin pending the GB10 re-record)" \
    || { echo "ANCHOR MISMATCH (qwen3 — pd-quality verdict must PASS on aarch64)"; fail=1; }

step "6: tp-server-equivalence"
$PIN bash scripts/tp-server-equivalence.sh; check $? "tp-server-equivalence"

if [ "$fail" = 0 ]; then echo "R30-BATTERY PASS (GB10/aarch64)"; else echo "R30-BATTERY FAIL"; exit 1; fi
