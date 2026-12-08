#!/usr/bin/env bash
# The full GB10 gate pipeline for the tp-ring crate. Runs ON gx10-9b99
# (drives a772 over ssh). FAIL-CLOSED: any stage failure aborts and the
# final marker is only printed on full success — grep TP-RING-PIPELINE.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

echo "=== stage 0: build (tp-ring only — main's kernels crate does not build on aarch64 yet)"
export NIXL_PREFIX="$HOME/.local/nixl152"
export LIBCLANG_PATH="${LIBCLANG_PATH:-/usr/lib64/llvm22/lib64}"
cargo build -q -p tp-ring --features nixl $([ "$PROFILE" = release ] && echo --release)

echo "=== stage 1: local loopback gates (multi-process on this node)"
bash scripts/tp-ring/run-local.sh 2
bash scripts/tp-ring/run-local.sh 3
bash scripts/tp-ring/run-local.sh 4

echo "=== stage 2: fabric gates (cross-node)"
bash scripts/tp-ring/run-fabric.sh gate2
bash scripts/tp-ring/run-fabric.sh gate3

echo "=== stage 3: bench sweep (cross-node N=2, TP shapes)"
bash scripts/tp-ring/run-fabric.sh bench

echo "TP-RING-PIPELINE PASS"
