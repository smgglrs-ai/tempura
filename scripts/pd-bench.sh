#!/usr/bin/env bash
# p24 KV-transfer BANDWIDTH bench (round 12) — the honest performance
# story for the PD path. Measures steady-state GB/s + per-flush latency
# through the real NixlSender->NixlReceiver byte mover.
#
# Usage (run from repo root):
#   scripts/pd-bench.sh local            in-process DRAM sweep + loopback
#                                       + memcpy baselines (any host with
#                                       NIXL/UCX)
#   scripts/pd-bench.sh vram             the three VRAM shapes (GPU host,
#                                       -cuda prefixes, nixl-vram)
#   scripts/pd-bench.sh crosshost        laptop -> fishtank over the LAN
#                                       (DRAM, real network case)
#
# Env overrides: SIZES (MiB, comma list), ITERS, NIXL_PREFIX, UCX_LIB,
#   GPU_HOST (crosshost), RX_PORT (crosshost sidecar).
set -euo pipefail

NIXL_PREFIX="${NIXL_PREFIX:-$HOME/.local/nixl152-ucx123}"
UCX_LIB="${UCX_LIB:-$HOME/.local/ucx123/lib}"
export LD_LIBRARY_PATH="$NIXL_PREFIX/lib64:$UCX_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NIXL_PLUGIN_DIR="$NIXL_PREFIX/lib64/plugins"

cd "$(dirname "$0")/.."

SIZES="${SIZES:-1,8,32,128,512}"
ITERS="${ITERS:-8}"
WHAT="${1:-local}"

BIN=target/release/examples/nixl_bench

case "$WHAT" in
local)
    cargo build --release -p tempura-engine --example nixl_bench --features nixl
    "$BIN" local --sizes "$SIZES" --iters "$ITERS" --mode dram
    ;;
vram)
    # GPU host only: needs the CUDA-enabled NIXL/UCX install and the
    # nixl-vram feature (cuda-core). Defaults to the -cuda prefixes.
    NIXL_PREFIX="${NIXL_PREFIX_CUDA:-$HOME/.local/nixl152-sgl}"
    UCX_LIB="${UCX_LIB_CUDA:-$HOME/.local/ucx-cuda/lib}"
    export LD_LIBRARY_PATH="$NIXL_PREFIX/lib64:$UCX_LIB"
    export NIXL_PLUGIN_DIR="$NIXL_PREFIX/lib64/plugins"
    export PATH="/usr/local/cuda/bin:$PATH"
    cargo build --release -p tempura-engine --example nixl_bench --features nixl-vram
    "$BIN" local --sizes "$SIZES" --iters "$ITERS" --mode vram-stage
    "$BIN" local --sizes "$SIZES" --iters "$ITERS" --mode vram-arena
    "$BIN" local --sizes "$SIZES" --iters "$ITERS" --mode vram-vram
    ;;
crosshost)
    # The real network case: laptop (wifi) -> fishtank (wired). The
    # receiver runs on the GPU host under nohup; the laptop's tx does
    # the timing (its flush walls include the ack-word backpressure
    # round trip, so the reported e2e GB/s is the honest round-trip
    # rate, not a one-way line rate).
    GPU_HOST="${GPU_HOST:-fishtank.home.local}"
    RX_PORT="${RX_PORT:-9771}"
    RX_IF="${RX_IF:-enp11s0}"     # fishtank's wired LAN interface
    REMOTE_DIR="${REMOTE_DIR:-\$HOME/.cache/tempura/gpu-remote/netdisagg-perf}"

    echo "== building rx on $GPU_HOST and tx locally (laptop) =="
    ssh "$GPU_HOST" "cd $REMOTE_DIR && cargo build --release -p tempura-engine \
        --example nixl_bench --features nixl"
    cargo build --release -p tempura-engine --example nixl_bench --features nixl

    echo "== starting rx on $GPU_HOST =="
    ssh "$GPU_HOST" "cd $REMOTE_DIR && \
        bash -c 'export LD_LIBRARY_PATH=\"\$HOME/.local/nixl/lib64:\$HOME/.local/ucx/lib\"; \
                 export NIXL_PLUGIN_DIR=\"\$HOME/.local/nixl/lib64/plugins\"; \
                 export UCX_TLS=tcp,self,sm; export UCX_NET_DEVICES=$RX_IF; \
                 mkdir -p /tmp/opencode; \
                 nohup target/release/examples/nixl_bench rx 0.0.0.0:$RX_PORT \
                 --arena-mb 1200 > /tmp/opencode/pd-bench-rx.log 2>&1 &'"

    # both ends need the UCX transport pins (the round-2 lessons: UCX
    # binds its worker to loopback by default; pkill -f self-matches)
    export UCX_TLS=tcp,self,sm
    export UCX_NET_DEVICES="${UCX_NET_DEVICES:-wlp0s20f3}"

    sleep 3
    echo "== tx sweep laptop -> $GPU_HOST =="
    "$BIN" tx "$GPU_HOST:$RX_PORT" --sizes "$SIZES" --iters "$ITERS"

    echo "== rx summary from $GPU_HOST =="
    ssh "$GPU_HOST" "cat /tmp/opencode/pd-bench-rx.log"
    ;;
*)
    echo "usage: $0 local|vram|crosshost   (env: SIZES ITERS NIXL_PREFIX UCX_LIB GPU_HOST RX_PORT)"
    exit 2
    ;;
esac
