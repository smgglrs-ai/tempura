#!/usr/bin/env bash
# Round 10/11 gate: VRAM NIXL transfers (GPUDirect-class byte movement).
# - VRAM→DRAM (round 10): the sender stages each flush's framed stream in
#   a cuda-oxide device allocation (MemType::Vram); the NIXL Write moves
#   it device→host through UCX-CUDA into the UNCHANGED DRAM receiver
#   arena.
# - DRAM→VRAM (round 11): the receiver's arrival arena IS the device
#   allocation (announced MemType::Vram, ack word in a separate DRAM
#   registration); the DEFAULT DRAM sender Writes host→device and the
#   receiver parses after a D2H hop.
# - VRAM→VRAM: both sides in device memory (the same-host GPU-to-GPU
#   shape).
# Four back-to-back flushes each; every session must arrive byte-exact
# and in order.
#
# Requires: a CUDA GPU + NIXL rebuilt against a CUDA-enabled UCX (no-root
# recipe in docs/status UPDATE 10). Defaults point at the 1.5.2 CUDA stack
# (nixl152-sgl, built against ucx-cuda 1.23); the DRAM-path prefixes
# (round 19: ~/.local/nixl152-ucx123 + ~/.local/ucx123) are the defaults for every other
# pd-* gate.
set -euo pipefail
cd "$(dirname "$0")/.."

NIXL_PREFIX="${NIXL_PREFIX:-$HOME/.local/nixl152-sgl}"
UCX_LIB="${UCX_LIB:-$HOME/.local/ucx-cuda/lib}"
export LD_LIBRARY_PATH="$NIXL_PREFIX/lib64:$UCX_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NIXL_PLUGIN_DIR="$NIXL_PREFIX/lib64/plugins"
export TEMPURA_NIXL_TESTS=1

echo "== VRAM NIXL/UCX transfers: VRAM→DRAM, DRAM→VRAM, VRAM→VRAM (UCX: $UCX_LIB) =="
cargo test -p tempura-engine --features nixl-vram --lib -- --ignored --test-threads=1 vram
echo "PASS: all VRAM transfer directions arrived byte-exact and in order"
