#!/usr/bin/env bash
# Round 19: quiet-window ADJUDICATION of the stack-staging claim — is the
# ucx-1.23-linked stack's DEFAULT staging arm (no TEMPURA_NIXL_ZC) really
# ~2x the ucx-1.19 stack? Interleaved rounds, one window, so arm ratios
# are contention-fair. Also bisects the mechanism:
#   dram        nixl152            + ucx       (1.19)   — the round-18 default
#   dram-ucx123 nixl152            + ucx123    (1.23)   — UCX version under the
#                                                         same nixl build (ABI
#                                                         swap; sonames match)
#   dram-nixl123 nixl152-ucx123    + ucx123    (1.23)   — header-matched rebuild
#   sgl         nixl152-sgl        + ucx-cuda  (1.23)   — the round-18 SGL stack
#   sgl-egl     sgl + NIXL_UCX_SGL_ENABLE=1             — isolates the env
# (dram-ucx123/dram-nixl123 need the round-19 ~/.local/ucx123 +
# ~/.local/nixl152-ucx123 installs; see docs/status UPDATE 19.)
#
# Usage: scripts/pd-bench-stack-sweep.sh [arms...]   (default: all present)
# Env: SIZES (MiB), ITERS, ROUNDS.
set -euo pipefail
cd "$(dirname "$0")/.."

SIZES="${SIZES:-1,8,32,128,512}"
ITERS="${ITERS:-8}"
ROUNDS="${ROUNDS:-3}"
BIN=target/release/examples/nixl_bench

[ -x "$BIN" ] || cargo build --release -p tempura-engine --example nixl_bench --features nixl

have() { [ -d "$1" ]; }
ARMS="${*:-}"
[ -n "$ARMS" ] || {
    ARMS="dram"
    have "$HOME/.local/ucx123" && ARMS="$ARMS dram-ucx123"
    have "$HOME/.local/nixl152-ucx123" && ARMS="$ARMS dram-nixl123"
    have "$HOME/.local/nixl152-sgl" && ARMS="$ARMS sgl sgl-egl"
}

load_snap() {
    echo "# [$(date +%H:%M:%S)] $(uptime | sed 's/.*load average/load average/') | gpu: $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null || echo n/a) | free_g: $(free -g | awk '/Mem:/{print $7}')"
}

env_for() {
    case "$1" in
        dram)        printf '%s %s %s\n' "$HOME/.local/nixl152" "$HOME/.local/ucx/lib" "" ;;
        dram-ucx123) printf '%s %s %s\n' "$HOME/.local/nixl152" "$HOME/.local/ucx123/lib" "" ;;
        dram-nixl123)printf '%s %s %s\n' "$HOME/.local/nixl152-ucx123" "$HOME/.local/ucx123/lib" "" ;;
        sgl)         printf '%s %s %s\n' "$HOME/.local/nixl152-sgl" "$HOME/.local/ucx-cuda/lib" "" ;;
        sgl-egl)     printf '%s %s %s\n' "$HOME/.local/nixl152-sgl" "$HOME/.local/ucx-cuda/lib" "NIXL_UCX_SGL_ENABLE=1" ;;
        *) echo "unknown arm $1" >&2; exit 2 ;;
    esac
}

load_snap
for R in $(seq 1 "$ROUNDS"); do
    for ARM in $ARMS; do
        read -r NP UCX EXTRA <<< "$(env_for "$ARM")"
        # EXTRA is '' or VAR=VAL; expand deliberately:
        if [ -n "$EXTRA" ]; then
            export "$EXTRA"
        fi
        echo "===== ROUND $R ARM $ARM ====="
        load_snap
        # shellcheck disable=SC2086
        env NIXL_PREFIX="$NP" \
            LD_LIBRARY_PATH="$NP/lib64:$UCX${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
            NIXL_PLUGIN_DIR="$NP/lib64/plugins" \
            "$BIN" local --sizes "$SIZES" --iters "$ITERS" --mode dram
        if [ -n "$EXTRA" ]; then unset "${EXTRA%%=*}"; fi
    done
done
load_snap
