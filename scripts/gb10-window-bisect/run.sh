#!/bin/bash
# gb10-window-bisect: the box-vs-tree cell matrix for the GB10 m>16
# whole-window failure (issue #23 residual, bisected 2026-12-28).
#
# VERDICT (recorded on #23): TREE-class via the UNTRACKED oxide PTX embed --
# a stale pre-2026-11-28 oxide_gemv_q4k.ptx (32-lane quantize_q8_1, 4 Q8
# blocks/CTA, no quantize_q8_1_verified twin) shipped to gx10-d33b as the
# mma16 round's crate-root fallback for the empty-PTX fresh-worktree trap.
# quantize_q8_1_window's grid (blocks/16, the production 8-lane geometry)
# under-launches the stale kernel 4x -> 3/4 of the activation rows stay
# zero -> the whole-window m>16 arms (mma128/mma128w/mmq, the only arms
# quantizing through that site) mismatch on exactly 48/64 and 96/128 rows
# with IDENTICAL max-rel-err (shared input); every blocks/4-site arm
# (per-row kpar, kpar8 batch, mma16/streamk chunks) matches the stale
# geometry and passes; the m<=16 whole-window arms pass VACUOUSLY (the
# kpar8 arm pre-quantizes the same scratch region -- quantize_window_repro
# exposes this with a fresh scratch). BOX/JIT-cache EXCLUDED: the round-32
# binary (production embed) passes on the same node/driver/caches while
# the stale-embed binaries fail bit-identically with BOTH caches deleted.
#
# The recorded embed md5s:
#   09d5c3f5cf0f2539b37ac4d2204556ad  PRODUCTION (8-lane, round-32 GB10
#                                     native build, Dec 21) -- all arms PASS
#   f4ad2283a57eb948dc23e4240d7b5616  STALE (32-lane, the laptop's
#                                     tempura/tools/oxide-gemv-q4k copy,
#                                     Dec 2) -- the m>16 window failure
#   61215ec7697ff997253297efc7ac5a5d  fishtank tempura (Dec 5) -- production
#                                     class (fishtank ign7 gates green)
#
# Usage (a GB10 node, from the tempura worktree root):
#   PTX_STALE=<file> PTX_PROD=<file> bash scripts/gb10-window-bisect/run.sh
# Both args must be oxide_gemv_q4k.ptx files. Each cell rebuilds with the
# documented sticky-embed protocol (rm OUT_DIR ptx + kernels fingerprints),
# verifies the OUT_DIR embed md5, and runs the probe + the repro with the
# caches fresh AND warm. FAIL-CLOSED: any unexpected cell verdict exits 1.
set -o pipefail
# aarch64 exception (#58, org #9 option b): repo pin is stable 1.101.0;
# aarch64's NEON gates need the nightly — env wins over rust-toolchain.toml.
if [ "$(uname -m)" = "aarch64" ]; then export RUSTUP_TOOLCHAIN=nightly-2026-04-03; fi
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
LOG=${LOG:-/tmp/opencode/bisect}
mkdir -p "$LOG"
PIN="taskset -c 5-9,15-19"
fail=0

verify_embed () {  # $1=expected_md5 -- exactly one OUT_DIR embed, matching
    local md5=$1 found=0
    for d in target/release/build/tempura-kernels-*/out; do
        [ -f "$d/oxide_q4k_gemv.ptx" ] || continue
        found=$((found+1))
        local actual
        actual=$(md5sum "$d/oxide_q4k_gemv.ptx" | cut -d' ' -f1)
        if [ "$actual" != "$md5" ]; then
            echo "  EMBED MISMATCH: OUT_DIR has $actual, expected $md5 (the sticky-embed trap)"
            fail=1
        fi
    done
    if [ "$found" -ne 1 ]; then
        echo "  EMBED MISSING: $found OUT_DIR oxide_q4k_gemv.ptx files (expected exactly 1)"
        fail=1
    fi
}

run_cell () {  # $1=name $2=expected_md5 $3=expected_probe_rc $4=expected_mismatches
    local name=$1 md5=$2 want_rc=$3 want_mis=$4
    echo "=== CELL $name (embed $md5, expect probe rc=$want_rc, $want_mis MISMATCH) ==="
    verify_embed "$md5"
    [ "$fail" -eq 0 ] || return
    # fresh caches (both the cutile cubin cache and the driver's PTX-JIT
    # compute cache), then warm -- the cache-class discriminator.
    rm -rf ~/.cache/cutile/kernels ~/.nv/ComputeCache
    $PIN ./target/release/bench-probe-q4k-batch > "$LOG/$name-probe-fresh.log" 2>&1
    local fresh_rc=$?
    $PIN ./target/release/bench-probe-q4k-batch > "$LOG/$name-probe-warm.log" 2>&1
    local warm_rc=$?
    $PIN ./target/release/examples/quantize_window_repro > "$LOG/$name-repro.log" 2>&1
    local repro_rc=$?
    local nmis
    nmis=$(grep -c MISMATCH "$LOG/$name-probe-fresh.log")
    if cmp -s "$LOG/$name-probe-fresh.log" "$LOG/$name-probe-warm.log"; then
        echo "  probe: fresh rc=$fresh_rc ($nmis MISMATCH), warm rc=$warm_rc (warm==fresh bit-identical)"
    else
        echo "  probe: fresh rc=$fresh_rc ($nmis MISMATCH), warm rc=$warm_rc -- WARM DIFFERS FROM FRESH"
        fail=1
    fi
    echo "  repro rc=$repro_rc: $(tail -1 "$LOG/$name-repro.log")"
    if [ "$fresh_rc" != "$want_rc" ] || [ "$nmis" != "$want_mis" ] || [ "$warm_rc" != "$want_rc" ]; then
        echo "  UNEXPECTED VERDICT (wanted rc=$want_rc mismatches=$want_mis)"
        fail=1
    fi
    if [ "$repro_rc" != "$want_rc" ]; then
        echo "  UNEXPECTED REPRO VERDICT (wanted rc=$want_rc)"
        fail=1
    fi
}

build_embed () {  # $1=ptx_file $2=expected_md5
    local ptx=$1 md5=$2
    cp "$ptx" tools/oxide-gemv-q4k/oxide_gemv_q4k.ptx
    if [ "$(md5sum tools/oxide-gemv-q4k/oxide_gemv_q4k.ptx | cut -d' ' -f1)" != "$md5" ]; then
        echo "PTX file is not $md5"
        exit 1
    fi
    # The sticky-embed protocol (kernels/AGENTS.md, the fresh-worktree PTX
    # trap): the OUT_DIR copy + fingerprints MUST go before the rebuild or
    # include_bytes! keeps the old bytes.
    rm -f target/release/build/tempura-kernels-*/out/oxide_q4k_gemv.ptx
    rm -rf target/release/build/tempura-kernels-* target/release/.fingerprint/tempura-kernels-*
    $PIN cargo build -p tempura-bench-gpu --release \
        --bin bench-probe-q4k-batch --example quantize_window_repro || exit 1
}

STALE=${PTX_STALE:?set PTX_STALE to the stale f4ad2283 artifact}
PROD=${PTX_PROD:?set PTX_PROD to the production 09d5c3f5 artifact}

build_embed "$STALE" f4ad2283a57eb948dc23e4240d7b5616
run_cell stale-embed f4ad2283a57eb948dc23e4240d7b5616 1 82

build_embed "$PROD" 09d5c3f5cf0f2539b37ac4d2204556ad
run_cell prod-embed 09d5c3f5cf0f2539b37ac4d2204556ad 0 0

echo "=== cells done (fail=$fail) ==="
exit $fail
