#!/usr/bin/env bash
# EP round 29 — the SELFTEST fabric gate: the synthetic EP exchange over
# the REAL three-GB10 verbs fabric (dispatch + ordered combine vs the
# order-faithful reference, no model). Runs ON 9b99; drives a772 + d33b.
set -euo pipefail
PORT=${PORT:-29577}
M=${M:-1}
ITERS=${ITERS:-600}
R1=${R1:-gx10-a772.local}
R2=${R2:-gx10-d33b.local}
W=~/Code/github.com/smgglrs-ai/tempura-tp-ep
BIN="$W/target/release/examples/ep_gate"
WORK=$(mktemp -d /tmp/opencode/ep-st.XXXX)
ENVV="TEMPURA_RING_SUCC_DEV=mlx5_0 TEMPURA_RING_PRED_DEV=mlx5_1"
"$BIN" coord --world 3 --port "$PORT" > "$WORK/c.log" 2>&1 &
CP=$!
sleep 1
env $ENVV "$BIN" selftest --rank 0 --world 3 --coord 127.0.0.1:$PORT --tokens "$M" --bench "$ITERS" > "$WORK/r0.log" 2>&1 & P0=$!
ssh $R1 "cd $W && env $ENVV $BIN selftest --rank 1 --world 3 --coord 192.168.1.91:$PORT --tokens $M --bench $ITERS" > "$WORK/r1.log" 2>&1 & P1=$!
ssh $R2 "cd $W && env $ENVV $BIN selftest --rank 2 --world 3 --coord 192.168.1.91:$PORT --tokens $M --bench $ITERS" > "$WORK/r2.log" 2>&1 & P2=$!
fail=0
wait $P0 || fail=1; wait $P1 || fail=1; wait $P2 || fail=1
kill $CP 2>/dev/null || true
grep -h "EP-SELFTEST" "$WORK"/r*.log
[ "$fail" = 0 ] || { echo "EP-SELFTEST-FABRIC FAIL"; tail -6 "$WORK"/r*.log; exit 1; }
n=$(grep -l "EP-SELFTEST.*PASS" "$WORK"/r*.log | wc -l)
[ "$n" = 3 ] && echo "EP-SELFTEST-FABRIC3 PASS" || { echo "EP-SELFTEST-FABRIC3 FAIL ($n/3)"; exit 1; }
