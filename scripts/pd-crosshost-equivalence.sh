#!/usr/bin/env bash
# p24 CROSS-HOST network PD-disaggregation equivalence gate.
#
# Prefill on THIS host, decode on the remote GPU host (default
# fishtank.home.local), KV session shipped over NIXL/UCX across the LAN,
# metadata handoff over a tiny TCP sidecar (MdExchange::Tcp).
#
# UCX NOTES (measured, 2026-12-04):
# - UCX binds its worker to LOOPBACK by default on these hosts; the
#   sender's load_remote_md then hangs forever dialing 127.0.0.1 on the
#   remote. Fix: UCX_NET_DEVICES on BOTH ends (the LAN-facing netdev) +
#   UCX_TLS=tcp,self,sm.
# - The remote needs a NIXL+UCX install at ~/.local/nixl (recipe in
#   docs/status 2026-12-04); nvcc must be on PATH for the NIXL build only.
set -euo pipefail

REMOTE_HOST="${REMOTE_HOST:-fishtank.home.local}"
REMOTE_NETDEV="${REMOTE_NETDEV:-enp11s0}"
PORT="${PORT:-9753}"
N_TOKENS=5
REMOTE_WORKTREE="$HOME/.cache/tempura/gpu-remote/netdisagg-xhost"

cd "$(dirname "$0")/.."

NIXL_PREFIX="${NIXL_PREFIX:-$HOME/.local/nixl152-ucx123}"
UCX_LIB="${UCX_LIB:-$HOME/.local/ucx123/lib}"
export LD_LIBRARY_PATH="$NIXL_PREFIX/lib64:$UCX_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NIXL_PLUGIN_DIR="$NIXL_PREFIX/lib64/plugins"
export UCX_TLS="${UCX_TLS:-tcp,self,sm}"

REMOTE_IP=$(getent hosts "$REMOTE_HOST" | awk '{print $1; exit}')
LAN_IF=$(ip route get "$REMOTE_IP" | grep -o 'dev [^ ]*' | awk '{print $2}')
export UCX_NET_DEVICES="${UCX_NET_DEVICES:-$LAN_IF}"

echo "== building example locally (netdev $LAN_IF -> $REMOTE_IP) =="
cargo build -p tempura-engine --features nixl --example nixl_pd
BIN=target/debug/examples/nixl_pd

echo "== single-process reference (local) =="
LOCAL=$("$BIN" local /tmp/opencode/pd-xh "$N_TOKENS" 2>/dev/null)
echo "$LOCAL"

echo "== building + starting decode worker on $REMOTE_HOST =="
ssh "$REMOTE_HOST" bash -s <<REMOTE_SCRIPT
set -euo pipefail
cd ~/Code/github.com/smgglrs-ai/tempura
git fetch -q origin network-disagg
if [ ! -d $REMOTE_WORKTREE ]; then
    git worktree add -f $REMOTE_WORKTREE origin/network-disagg
else
    git -C $REMOTE_WORKTREE checkout -qf origin/network-disagg
fi
cd $REMOTE_WORKTREE
export PATH=/usr/local/cuda/bin:\$PATH
export NIXL_PREFIX=\$HOME/.local/nixl
cargo build -p tempura-engine --features nixl --example nixl_pd
export LD_LIBRARY_PATH=\$HOME/.local/nixl/lib64:\$HOME/.local/ucx/lib
export NIXL_PLUGIN_DIR=\$HOME/.local/nixl/lib64/plugins
export UCX_TLS=tcp,self,sm
export UCX_NET_DEVICES=$REMOTE_NETDEV
pkill -x nixl_pd 2>/dev/null || true
rm -f /tmp/opencode/pd-xh-decode.out
nohup ./target/debug/examples/nixl_pd decode /tmp/opencode/pd-xh $N_TOKENS 0.0.0.0:$PORT > /tmp/opencode/pd-xh-decode.out 2>&1 < /dev/null &
echo "remote decode started"
REMOTE_SCRIPT

echo "== running prefill locally, shipping KV to $REMOTE_HOST:$PORT =="
PREFILL=$("$BIN" prefill /tmp/opencode/pd-xh "$N_TOKENS" "$REMOTE_HOST:$PORT" 2>/dev/null)
echo "$PREFILL"

echo "== fetching decode output =="
for i in $(seq 1 60); do
    if ssh "$REMOTE_HOST" "grep -q TOKENS /tmp/opencode/pd-xh-decode.out" 2>/dev/null; then
        break
    fi
    sleep 2
done
DECODE=$(ssh "$REMOTE_HOST" "cat /tmp/opencode/pd-xh-decode.out" 2>/dev/null)
echo "$DECODE"

ssh "$REMOTE_HOST" "pkill -x nixl_pd 2>/dev/null || true"

if [ "$(echo "$LOCAL" | grep TOKENS)" != "$(echo "$DECODE" | grep TOKENS)" ]; then
    echo "FAIL: cross-host tokens differ from single-process reference"
    exit 1
fi
echo "PASS: cross-host PD over NIXL/UCX is token-identical to single-process"
