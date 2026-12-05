#!/usr/bin/env bash
# Round 10 gate: VRAM→DRAM NIXL transfer (GPUDirect-class byte movement).
# The sender stages the framed session stream in a cuda-oxide device
# allocation (MemType::Vram); the NIXL Write moves it device→host through
# UCX-CUDA into the UNCHANGED DRAM receiver arena. Four back-to-back
# flushes must arrive byte-exact and in order.
#
# Requires: a CUDA GPU + NIXL rebuilt against a CUDA-enabled UCX (no-root
# recipe in docs/status UPDATE 10). Defaults point at the -cuda prefixes;
# the DRAM-path prefixes (~/.local/{nixl,ucx}) stay the defaults for every
# other pd-* gate.
set -euo pipefail
cd "$(dirname "$0")/.."

NIXL_PREFIX="${NIXL_PREFIX:-$HOME/.local/nixl-cuda}"
UCX_LIB="${UCX_LIB:-$HOME/.local/ucx-cuda/lib}"
export LD_LIBRARY_PATH="$NIXL_PREFIX/lib64:$UCX_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NIXL_PLUGIN_DIR="$NIXL_PREFIX/lib64/plugins"
export TEMPURA_NIXL_TESTS=1

echo "== VRAM-staged NIXL/UCX transfer (UCX: $UCX_LIB) =="
cargo test -p tempura-engine --features nixl-vram --lib -- --ignored --test-threads=1 nixl_vram_to_dram_roundtrip
echo "PASS: VRAM→DRAM flushes arrived byte-exact and in order"
