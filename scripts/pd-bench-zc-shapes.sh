#!/usr/bin/env bash
# Round 18 — the ZC descriptor-shape sweep: measures whether a coalesced
# pool + fewer descriptors per page can beat the staging ship path.
#
# Four arms, interleaved in the same window (same round = same host
# contention state), two stacks, two page shapes:
#   staging  the round-14 production path (serialize into the persistent
#            registered accumulator + ONE desc per flush)
#   multi    TEMPURA_NIXL_ZC round-15 shape — 3 descs/page (staged head
#            + k + v), per-page registered
#   fused    the coalesced-pool best case — 2 descs/page (staged head +
#            ONE [k|v] payload) from a single contiguous registered
#            region. This is ALSO the stride-desc outcome: nixl 1.5.2
#            expands non-dense stride runs to one backend desc per
#            block (nixl_memory_section.cpp populate / nixl_agent.cpp
#            createXferReq getMetaDesc), so a stride desc over the same
#            layout posts the same put count.
#   single   the absolute transport ceiling — the whole pre-framed
#            stream as ONE desc (NOT a serving path: building the
#            stream costs the staging serialize; it bounds every
#            zero-copy layout).
#
# Stacks:
#   dram  ~/.local/nixl152-ucx123 (ucx 1.23) — the DRAM default (round 19)
#   sgl   ~/.local/nixl152-sgl (ucx-cuda 1.23) + NIXL_UCX_SGL_ENABLE=1
#
# Shapes: serving = 8-KiB pages (--page-floats 1024), big = 128-KiB
# pages (the default).
#
# Usage (repo root, host with the NIXL installs):
#   scripts/pd-bench-zc-shapes.sh [rounds]     (default 3)
# Env: SIZES, ITERS, OUT (log dir, default r18/zc-shapes)
set -euo pipefail

ROUNDS="${1:-3}"
SIZES="${SIZES:-1,8,32,128,512}"
ITERS="${ITERS:-6}"
OUT="${OUT:-r18/zc-shapes}"

cd "$(dirname "$0")/.."
BIN=target/release/examples/nixl_bench
mkdir -p "$OUT"

run_arm() { # stack shape arm round
    local stack=$1 shape=$2 arm=$3 round=$4
    local log="$OUT/$stack/$shape/$arm-r$round.log"
    mkdir -p "$(dirname "$log")"
    if [ "$stack" = sgl ]; then
        local prefix="$HOME/.local/nixl152-sgl" ucx="$HOME/.local/ucx-cuda/lib"
    else
        local prefix="$HOME/.local/nixl152-ucx123" ucx="$HOME/.local/ucx123/lib"
    fi
    local args=(local --sizes "$SIZES" --iters "$ITERS" --mode dram)
    case "$shape" in
        serving) args+=(--page-floats 1024) ;;
        big)     args+=(--page-floats 16384) ;;
    esac
    case "$arm" in
        staging) ;;
        *)       args+=(--zc-mode "$arm") ;;
    esac
    echo "== r$round $stack $shape $arm =="
    NIXL_PREFIX="$prefix" \
    LD_LIBRARY_PATH="$prefix/lib64:$ucx" \
    NIXL_PLUGIN_DIR="$prefix/lib64/plugins" \
    NIXL_UCX_SGL_ENABLE=$([ "$stack" = sgl ] && echo 1 || echo 0) \
        "$BIN" "${args[@]}" >"$log" 2>&1 || {
            echo "ARM FAILED — log tail:"; tail -5 "$log"; return 1;
        }
    grep -E "^  [0-9]+ MiB:" "$log" | sed "s/^/    /"
}

for round in $(seq 1 "$ROUNDS"); do
    for stack in dram sgl; do
        for shape in serving big; do
            for arm in staging multi fused single; do
                run_arm "$stack" "$shape" "$arm" "$round"
            done
        done
    done
done

echo
echo "=== per-arm best e2e GB/s by size (all rounds) ==="
for stack in dram sgl; do
    for shape in serving big; do
        echo "-- $stack $shape --"
        for arm in staging multi fused single; do
            printf '%-8s' "$arm"
            for size in $(echo "$SIZES" | tr ',' ' '); do
                best=$(grep -h "^  $size MiB:" "$OUT/$stack/$shape/$arm"-r*.log 2>/dev/null \
                    | sed -E 's/.*pipelined e2e ([0-9.]+) GB.*/\1/' | sort -g | tail -1)
                printf ' %6s' "${best:--}"
            done
            echo "  (MiB: $(echo "$SIZES" | tr ',' ' '))"
        done
    done
done
