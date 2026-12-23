#!/usr/bin/env bash
# ROUND 30 — the x86 ANCHOR COMPLEMENT (run on FISHTANK, the
# compile-check host per the 2026-12-11 platform directive). The GB10
# battery gates the qwen3 anchor on its INTERNAL four-arm bit-exactness
# at the aarch64-recorded bits 40c9b1079d96493f and skips gemma (the
# pre-main aarch64 mono panic — docs/status 2026-12-11b). This script
# holds the STANDING X86 ABSOLUTE anchors so the cross-arch divergence
# stays visible from both sides (gemma re-recorded 2026-12-22b, SCAFFOLD
# SIMD R4: the windowed re-arm applies the SWA window on the quantized
# prefill — the standing arm dropped it — a -10.76 nll class change):
#   qwen3-0.6B-Q8_0  nll 13160.893604  bits 40c9b47261a060f3
#   gemma-3-1b-it    nll 14536.398604  bits 40cc64330577bdf9
# Grep R30-ANCHOR-X86 PASS.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
LOG=/tmp/opencode/r30-anchor-x86.log
exec > >(tee "$LOG") 2>&1
fail=0

step() { echo "=== $1"; }

step "pd-quality gemma anchor (CHUNKS=16)"
MODEL=$HOME/.cache/tempura/models/gemma-3-1b-it-GGUF/gemma-3-1b-it-Q4_K_M.gguf \
bash scripts/pd-quality.sh 2>&1 | tail -8
grep -q "nll 14536.398604" "$LOG" && grep -q "bits 40cc64330577bdf9" "$LOG" \
    && echo "OK: gemma x86 anchor BIT-EXACT" \
    || { echo "ANCHOR MISMATCH (gemma x86)"; fail=1; }

step "pd-quality qwen3 anchor (CHUNKS=16)"
MODEL=$HOME/.cache/tempura/models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf \
    CHUNKS=16 bash scripts/pd-quality.sh 2>&1 | tail -8
grep -q "nll 13160.893604" "$LOG" && grep -q "bits 40c9b47261a060f3" "$LOG" \
    && echo "OK: qwen3 x86 anchor BIT-EXACT" \
    || { echo "ANCHOR MISMATCH (qwen3 x86)"; fail=1; }

if [ "$fail" = 0 ]; then echo "R30-ANCHOR-X86 PASS"; else echo "R30-ANCHOR-X86 FAIL"; exit 1; fi
