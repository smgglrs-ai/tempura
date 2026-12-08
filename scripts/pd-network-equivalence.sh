#!/usr/bin/env bash
# p24 network PD-disaggregation equivalence gate.
#
# Single-process reference vs prefill-process + decode-process with the KV
# session shipped over NIXL/UCX. Tokens must be identical in all three.
#
# Requires: a local NIXL+UCX install (no-root recipe in docs/status
# 2026-12-04). Point NIXL_PREFIX at it; UCX_PREFIX if nonstandard.
set -euo pipefail

NIXL_PREFIX="${NIXL_PREFIX:-$HOME/.local/nixl152-ucx123}"
UCX_LIB="${UCX_LIB:-$HOME/.local/ucx123/lib}"
export LD_LIBRARY_PATH="$NIXL_PREFIX/lib64:$UCX_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NIXL_PLUGIN_DIR="$NIXL_PREFIX/lib64/plugins"

cd "$(dirname "$0")/.."
MD_DIR=$(mktemp -d /tmp/opencode/pd-md.XXXXXX)
trap 'rm -rf "$MD_DIR"' EXIT

N_TOKENS=5
BIN=target/debug/examples/nixl_pd

cargo build -p tempura-engine --features nixl --example nixl_pd

echo "== single-process reference =="
LOCAL=$("$BIN" local "$MD_DIR" "$N_TOKENS")
echo "$LOCAL"

echo "== two-process over NIXL/UCX =="
"$BIN" decode "$MD_DIR" "$N_TOKENS" > "$MD_DIR/decode.out" &
DECODE_PID=$!
sleep 1
PREFILL=$("$BIN" prefill "$MD_DIR" "$N_TOKENS")
echo "$PREFILL"
wait "$DECODE_PID"
DECODE=$(cat "$MD_DIR/decode.out")
echo "$DECODE"

if [ "$(echo "$LOCAL" | grep TOKENS)" != "$(echo "$DECODE" | grep TOKENS)" ]; then
    echo "FAIL: two-process tokens differ from single-process reference"
    exit 1
fi
echo "PASS: two-process PD over NIXL is token-identical to single-process"
