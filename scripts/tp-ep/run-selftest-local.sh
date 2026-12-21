#!/usr/bin/env bash
# EP selftest loopback N-rank runner (one GB10). Usage: bash run-selftest-local.sh [N] [ITERS] [PORT]
set -euo pipefail
N=${1:-3}
ITERS=${2:-600}
PORT=${3:-29611}
W=~/Code/github.com/smgglrs-ai/tempura-tp-ep
BIN="$W/target/release/examples/ep_gate"
WORK=/tmp/opencode/ep-selftest-local
rm -rf "$WORK"; mkdir -p "$WORK"
pids=()
"$BIN" coord --world "$N" --port "$PORT" > "$WORK/c.log" 2>&1 &
CP=$!
sleep 1
for r in $(seq 0 $((N-1))); do
    "$BIN" selftest --rank "$r" --world "$N" --coord 127.0.0.1:$PORT --tokens 1 --bench "$ITERS" > "$WORK/r$r.log" 2>&1 &
    pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
kill $CP 2>/dev/null || true
cat "$WORK"/r*.log
[ "$fail" = 0 ] && echo "EP-SELFTEST-LOCAL N=$N ITERS=$ITERS PASS" || { echo "EP-SELFTEST-LOCAL FAIL"; tail -8 "$WORK"/r*.log; exit 1; }
