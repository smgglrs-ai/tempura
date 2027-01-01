#!/usr/bin/env bash
# tp-fabric-smoke: the round-21 GB10 two-node NIXL/UCX fabric gate.
#
# Standalone binding-level gate (does NOT need the tempura engine —
# that is blocked on the aarch64-port merge, see docs/status
# 2026-12-08c). Ships one 16 MiB patterned buffer from THIS node to a
# receiver on the peer GB10 over the point-to-point fabric link, with
# the transfer notification + byte-exact verification at the receiver.
#
# Usage (sender side, this script runs ON the sender node):
#   scripts/tp-fabric-smoke/run.sh <peer-host> <my-fabric-if> <peer-fabric-if>
# Example (9b99 -> a772 over the 10.12.0.0/31 link):
#   scripts/tp-fabric-smoke/run.sh gx10-a772.local enp1s0f0np0 enp1s0f1np1
#
# GB10 NOTES (learned the hard way, round 21):
# - Do NOT set UCX_TLS: nixl 1.5.2's UCX plugin rejects any explicit
#   UCX_TLS without cuda_copy when GPUs are present (GB10 always has
#   one visible) — "Invalid UCX_TLS=... does not enable CUDA memory
#   support". Pin UCX_NET_DEVICES only; UCX's default TLS selection
#   (tcp + cma/self) works.
# - The receiver's buffer address travels out-of-band (the engine's
#   Announcement pattern); this gate uses ssh + files.
# - The receiver must be built against the SAME nixl/ucx prefixes:
#   NIXL_PREFIX=~/.local/nixl152, LD_LIBRARY_PATH includes
#   ~/.local/nixl152/lib64:~/.local/ucx123/lib,
#   NIXL_PLUGIN_DIR=~/.local/nixl152/lib64/plugins.

set -euo pipefail

# aarch64 exception (#58, org #9 option b): repo pin is stable 1.101.0;
# aarch64's NEON gates need the nightly — env wins over rust-toolchain.toml.
if [ "$(uname -m)" = "aarch64" ]; then export RUSTUP_TOOLCHAIN=nightly-2027-01-01; fi

PEER=${1:?peer host}
MY_IF=${2:?my fabric interface}
PEER_IF=${3:?peer fabric interface}
SMOKE_DIR="$(cd "$(dirname "$0")" && pwd)"
WORK=/tmp/opencode/tp-fabric-smoke
mkdir -p "$WORK"
ENVV="NIXL_PREFIX=$HOME/.local/nixl152 LD_LIBRARY_PATH=$HOME/.local/nixl152/lib64:$HOME/.local/ucx123/lib NIXL_PLUGIN_DIR=$HOME/.local/nixl152/lib64/plugins"

BUILD_ENV="NIXL_PREFIX=$HOME/.local/nixl152 LD_LIBRARY_PATH=$HOME/.local/nixl152/lib64:$HOME/.local/ucx123/lib NIXL_PLUGIN_DIR=$HOME/.local/nixl152/lib64/plugins RUSTUP_TOOLCHAIN=nightly-2027-01-01 LIBCLANG_PATH=${LIBCLANG_PATH:-/usr/lib64/llvm22/lib64}"

ssh "$PEER" "test -x $SMOKE_DIR/target/debug/nixl-smoke" 2>/dev/null || \
    ssh "$PEER" "cd $SMOKE_DIR && export $BUILD_ENV && cargo build -q"

test -x "$SMOKE_DIR/target/debug/nixl-smoke" || {
    export $BUILD_ENV
    (cd "$SMOKE_DIR" && cargo build -q)
}

echo "== starting receiver on $PEER (pinned to $PEER_IF)"
ssh "$PEER" "mkdir -p $WORK && rm -f /tmp/opencode/recv-md.bin && cd $SMOKE_DIR && export $ENVV UCX_NET_DEVICES=$PEER_IF && (nohup ./target/debug/nixl-smoke recv > $WORK/recv-out.log 2> $WORK/recv-err.log < /dev/null &) && sleep 3 && grep RECV_ADDR $WORK/recv-err.log" | tee "$WORK/recv-addr.txt"
ADDR=$(awk '{print $2}' "$WORK/recv-addr.txt")

echo "== receiver md + addr $ADDR; shipping md back"
scp -q "$PEER:/tmp/opencode/recv-md.bin" "/tmp/opencode/recv-md.bin"

echo "== sending 16 MiB over $MY_IF"
(cd "$SMOKE_DIR" && export $ENVV UCX_NET_DEVICES=$MY_IF && ./target/debug/nixl-smoke send "/tmp/opencode/recv-md.bin" "$ADDR")

echo "== receiver verdict"
for i in $(seq 1 60); do
    VERDICT=$(ssh "$PEER" "cat $WORK/recv-out.log 2>/dev/null" || true)
    if echo "$VERDICT" | grep -q RECV_VERIFY_OK; then
        echo "$VERDICT"
        echo "TP-FABRIC-SMOKE PASS"
        exit 0
    fi
    sleep 1
done
echo "$VERDICT"
echo "TP-FABRIC-SMOKE FAIL"
exit 1
