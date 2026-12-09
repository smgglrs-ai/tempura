#!/usr/bin/env bash
# Debug runner for TP round 26 (not a gate): rank0+rank1 pair on
# loopback, then an interactive prompt on fishtank.
set -euo pipefail
cd "$(dirname "$0")/../.."
export NIXL_PREFIX="${NIXL_PREFIX:-$HOME/.local/nixl152-ucx123}"
export LD_LIBRARY_PATH="$NIXL_PREFIX/lib64:$HOME/.local/ucx123/lib"
export NIXL_PLUGIN_DIR="$NIXL_PREFIX/lib64/plugins"
MODEL="${MODEL:-$HOME/.cache/tempura/models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf}"
LOGDIR=/tmp/opencode/tp-serve
mkdir -p "$LOGDIR"
# Kill ONLY this pair's recorded PIDs — never pkill by name (other
# tempura servers may live on this host; a foreign qwen4 server was
# running during the round).
if [ -f "$LOGDIR/r0.pid" ]; then kill "$(cat "$LOGDIR/r0.pid")" 2>/dev/null || true; fi
if [ -f "$LOGDIR/r1.pid" ]; then kill "$(cat "$LOGDIR/r1.pid")" 2>/dev/null || true; fi
sleep 1
nohup ./target/release/tempura serve --model "$MODEL" --port 8190 \
    --tp-world 2 --tp-rank 0 --tp-coord 127.0.0.1:29531 --tp-ctrl 127.0.0.1:29541 \
    > "$LOGDIR/r0.log" 2>&1 &
echo $! > "$LOGDIR/r0.pid"
for _ in $(seq 1 60); do grep -q TP-COORD-LISTENING "$LOGDIR/r0.log" && break; sleep 1; done
nohup ./target/release/tempura serve --model "$MODEL" --port 8191 \
    --tp-world 2 --tp-rank 1 --tp-coord 127.0.0.1:29531 --tp-ctrl 127.0.0.1:29541 \
    > "$LOGDIR/r1.log" 2>&1 &
echo $! > "$LOGDIR/r1.pid"
for _ in $(seq 1 120); do
    curl -sf -m 2 http://127.0.0.1:8190/health >/dev/null 2>&1 && break
    sleep 1
done
curl -sf -m 2 http://127.0.0.1:8190/health && echo " PAIR_READY"
