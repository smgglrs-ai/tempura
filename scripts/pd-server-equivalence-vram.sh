#!/usr/bin/env bash
# p24 round 13: the VRAM-ARENA variant of the pd-server equivalence gate.
#
# Runs scripts/pd-server-equivalence.sh with the decode role's NIXL
# arrival arena in GPU memory (--pd-vram-arena, feature nixl-vram):
# the prefill role's DRAM sender Writes host->device through UCX-CUDA
# and the receiver parses each notified slot after a D2H copy. Requires
# a CUDA device and the CUDA-enabled NIXL/UCX installs (fishtank:
# ~/.local/nixl152-sgl + ~/.local/ucx-cuda; the DRAM prefix
# ~/.local/nixl152-ucx123 is the default for every other gate).
set -euo pipefail
export NIXL_PREFIX="${NIXL_PREFIX:-$HOME/.local/nixl152-sgl}"
export UCX_LIB="${UCX_LIB:-$HOME/.local/ucx-cuda/lib}"
export PD_VRAM_ARENA=1
exec "$(dirname "$0")/pd-server-equivalence.sh" "$@"
