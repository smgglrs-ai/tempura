#!/usr/bin/env bash
# EP round 29 — THE BIG ONE: EP=3 on Qwen4-35B-A3B (UD-Q4_K_M) across the
# three GB10s over the verbs fabric, BIT-EXACT vs the monolithic forward
# (which IS the order-faithful reference here: the combine order is
# mono's exact add sequence).
#
# Layout: rank 0 + coordinator + the mono arm on 9b99, rank 1 on a772,
# rank 2 on d33b. Weights: per-rank exported shards (the q4_shard_export
# product) — node r carries ONLY its shard (~the memory-split evidence);
# the mono arm loads the full split model (RAM-merged) on 9b99.
#
# Env:
#   TOK   prompt tokens        (default 16)
#   DEC   greedy decode steps  (default 8)
#   SEG   a2a seg bytes        (default 262144)
#   SLOTS a2a stage slots      (default 16)
#   SKIP_BUILD=1  reuse built binaries
#   SKIP_MONO=1   reuse a recorded mono fingerprint (set MONO_FP)
#
# Standing constraint (recorded in docs/status): NO DeepSeek anywhere in
# this round — this gate runs Qwen4-35B-A3B.
set -euo pipefail
N=${N:-3}
TOK=${TOK:-16}
DEC=${DEC:-8}
SEG=${SEG:-262144}
SLOTS=${SLOTS:-16}
R0=gx10-9b99.local
R1=gx10-a772.local
R2=gx10-d33b.local
W=~/Code/github.com/smgglrs-ai/tempura-tp-ep
BIN="$W/target/release/examples/ep_gate"
SHARDS="/data/qwen4/ep"
SPLIT="$SHARDS/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
PORT=${PORT:-29533}
WORK=$(mktemp -d /tmp/opencode/ep-fabric3.XXXX)

[ -f "$SPLIT" ] || { echo "missing $SPLIT on 9b99"; exit 1; }
for r in 0 1 2; do
    [ -f "$SHARDS/shard$r.gguf" ] || { echo "missing $SHARDS/shard$r.gguf on 9b99"; exit 1; }
done

echo "== build (9b99)"
if [ -z "${SKIP_BUILD:-}" ]; then
    ssh $R0 "cd $W && cargo build -q --release -p tempura-engine --features uverbs --example ep_gate" 2>&1 | grep -v "^warning" | tail -2 || true
fi
for h in $R1 $R2; do
    echo "== build ($h)"
    if [ -z "${SKIP_BUILD:-}" ]; then
        ssh $h "cd $W && cargo build -q --release -p tempura-engine --features uverbs --example ep_gate" 2>&1 | grep -v "^warning" | tail -2 || true
    fi
done
# ship the rank shards to their nodes (9b99 keeps shard0)
ssh $R1 "mkdir -p $SHARDS"
ssh $R2 "mkdir -p $SHARDS"
if ! ssh $R1 "[ -f $SHARDS/shard1.gguf ]" 2>/dev/null; then
    echo "== ship shard1 -> a772 (~13.6G)"
    ssh $R0 "rsync -q $SHARDS/shard1.gguf $R1:$SHARDS/shard1.gguf"
fi
if ! ssh $R2 "[ -f $SHARDS/shard2.gguf ]" 2>/dev/null; then
    echo "== ship shard2 -> d33b (~13.6G)"
    ssh $R0 "rsync -q $SHARDS/shard2.gguf $R2:$SHARDS/shard2.gguf"
fi

echo "== mono arm (9b99, the full split — the reference)"
MONO_OUT="$WORK/mono.log"
if [ -z "${MONO_FP:-}" ]; then
    ssh $R0 "cd $W && $BIN mono --model $SPLIT --tokens $TOK --decode $DEC" > "$MONO_OUT" 2>&1
    cat "$MONO_OUT" | grep -E "EP-GATE (MONO|VmHWM|DECODE-MONO)"
    MONO_FP=$(grep -oE "fp=[0-9a-f]+" "$MONO_OUT" | head -1 | cut -d= -f2)
    MONO_CHAIN=$(grep -oE "tok=[0-9]+" "$MONO_OUT" | tr '\n' ' ')
else
    MONO_FP="${MONO_FP:-}"; MONO_CHAIN=""
fi

echo "== EP=3 across the fabric (mono fp: $MONO_FP)"
ssh $R0 "cd $W && $BIN coord --world $N --port $PORT" > "$WORK/coord.log" 2>&1 &
COORD_PID=$!
sleep 1
ENVV="TEMPURA_RING_SUCC_DEV=mlx5_0 TEMPURA_RING_PRED_DEV=mlx5_1"
ssh $R0 "cd $W && export $ENVV && $BIN rank --rank 0 --world $N --coord 127.0.0.1:$PORT --model $SHARDS/shard0.gguf --tokens $TOK --decode $DEC --seg-bytes $SEG --slots $SLOTS" > "$WORK/rank-0.log" 2>&1 &
P0=$!
ssh $R1 "cd $W && export $ENVV && $BIN rank --rank 1 --world $N --coord $R0:$PORT --model $SHARDS/shard1.gguf --tokens $TOK --decode $DEC --seg-bytes $SEG --slots $SLOTS" > "$WORK/rank-1.log" 2>&1 &
P1=$!
ssh $R2 "cd $W && export $ENVV && $BIN rank --rank 2 --world $N --coord $R0:$PORT --model $SHARDS/shard2.gguf --tokens $TOK --decode $DEC --seg-bytes $SEG --slots $SLOTS" > "$WORK/rank-2.log" 2>&1 &
P2=$!
wait $P0 $P1 $P2 || true
kill "$COORD_PID" 2>/dev/null || true

echo "================ RESULTS ================="
cat "$WORK"/rank-*.log | grep -E "EP-GATE (RANK|WIRE|VmHWM|BENCH)"
echo "mono fp: $MONO_FP"
ok=1
for r in 0 1 2; do
    fp=$(grep -oE "fp=[0-9a-f]+" "$WORK/rank-$r.log" | head -1 | cut -d= -f2)
    echo "rank $r fp: $fp"
    [ "$fp" = "$MONO_FP" ] || { echo "RANK $r FINGERPRINT MISMATCH"; ok=0; }
done
# greedy parity: the decode chains must be identical across ranks and mono
chains() { grep -oE "tok=[0-9]+" "$1" | tr '\n' ' '; }
CH=$(chains "$WORK/rank-0.log")
echo "chain rank0: $CH"
for r in 1 2; do
    [ "$CH" = "$(chains "$WORK/rank-$r.log")" ] || { echo "RANK $r GREEDY CHAIN MISMATCH"; ok=0; }
done
if [ -n "$MONO_CHAIN" ] && [ "$MONO_CHAIN" != "$CH" ]; then
    echo "MONO-vs-EP GREEDY CHAIN MISMATCH"; ok=0
fi
[ "$ok" = 1 ] && echo "EP-FABRIC3 PASS (bit-exact vs mono, greedy parity)" || { echo "EP-FABRIC3 FAIL"; tail -5 "$WORK"/rank-*.log; exit 1; }
