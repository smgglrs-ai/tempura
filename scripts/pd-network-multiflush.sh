#!/usr/bin/env bash
# p24 multi-flush correctness gate (round 6).
#
# Runs the real-NIXL/UCX multi-flush integration test: six distinct
# sessions flushed back-to-back through the double-buffered arena with
# seq/ack backpressure, while the receiver polls concurrently. Every
# session must arrive byte-exact and in flush order.
#
# Requires: a local NIXL+UCX install (no-root recipe in docs/status
# 2026-12-04). Point NIXL_PREFIX at it; UCX_LIB if nonstandard.
set -euo pipefail

NIXL_PREFIX="${NIXL_PREFIX:-$HOME/.local/nixl152-ucx123}"
UCX_LIB="${UCX_LIB:-$HOME/.local/ucx123/lib}"
export LD_LIBRARY_PATH="$NIXL_PREFIX/lib64:$UCX_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NIXL_PLUGIN_DIR="$NIXL_PREFIX/lib64/plugins"
export TEMPURA_NIXL_TESTS=1

cd "$(dirname "$0")/.."

cargo test -p tempura-engine --features nixl --lib nixl_multiflush -- --ignored --nocapture

echo "PASS: six back-to-back flushes over NIXL/UCX arrived byte-exact and in order"
