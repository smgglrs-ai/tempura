#!/usr/bin/env bash
# R8 (#50 rung 4): the OFFICIAL-CLASS TP=3 gate across the triangle —
# the frozen demonstration. The official class carries NO standing
# anchor (no mono arm exists anywhere — the rung plan §2.2
# reinterpretation): the gates are (a) RANK-AGREEMENT bit-exact 3/3,
# (b) the ppl vs llama's MXFP4-GGUF number under the 1.10 arch band,
# (c) the mono-x86 SAME-QUANT anchor under the ±0.5% arch-class band
# when it lands (ANCHOR_NLL), and — criterion 5 — (d) RUNS=N repeated
# composed-GPU fabric3 runs with bit-identical checksums ACROSS runs +
# COMPOSITE_ENGAGED per rank.
#
# Env: CLASS (gpu) / RUNS (1) / CTX (512) / CHUNKS (4) / ANCHOR_NLL= /
#      LLAMA_PPL (2.0807) / ARCH_BAND (1.10) / SKIP_BUILD=1 / R1 / R2 /
#      PORT (29586) / WORK.
# The step budget (criterion 3) prints on every GPU run — the consult
# lines vs the freeze §4.5's 38-44 ms/step projections.
set -euo pipefail
PIN=${PIN:-taskset -c 5-9,15-19}
CLASS=${CLASS:-gpu}
RUNS=${RUNS:-1}
CTX=${CTX:-512}
CHUNKS=${CHUNKS:-4}
R1=${R1:-gx10-a772.local}
R2=${R2:-gx10-d33b.local}
COORD_IP=${COORD_IP:-192.168.1.91}
PORT=${PORT:-29586}
ANCHOR_NLL=${ANCHOR_NLL-}
LLAMA_PPL=${LLAMA_PPL:-2.0807}
ARCH_BAND=${ARCH_BAND:-1.10}
W0=${W0:-$HOME/Code/github.com/smgglrs-ai/tempura-nemo-tp3}
BIN="$W0/target/release/examples/nemo_gate"
# #50 A2 (the staging-copy round): the shards live on DISK (the /home
# class) — the relay target moved /dev/shm -> disk. The tmpfs hop was the
# OOM's real term (82 GB of never-evictable anon-LRU + the 72-GB staging
# anon = 152 GB on a 123-GB node); the page cache holds the source
# EVICTABLY and the kernel reclaims it under the staging populate's
# pressure (the A2b proof: 31 GB reclaimed). The tmpfs remount + the
# swappiness-pair emergency drop out of the bring-up; the shards survive
# reboots. The staging copy goes disk-bound (~54 s one-time per rank, the
# price of not OOMing).
SHARD0=${SHARD0:-$HOME/data-relayed/official3-r0.gguf}
SHARD1=${SHARD1:-$HOME/data-relayed/official3-r1.gguf}
SHARD2=${SHARD2:-$HOME/data-relayed/official3-r2.gguf}
CORPUS=$HOME/.cache/tempura/eval/wikitext-2-raw/wiki.test.raw
if [ -n "${WORK:-}" ]; then mkdir -p "$WORK"; else
    WORK=$(mktemp -d /tmp/opencode/nemo-tp3-official.XXXX); fi

FEATS=uverbs
GPU_ENV=""
# R8: the composite WIRE engagement is CLASS-INDEPENDENT — the bind
# registers the wire buffers DEVICEMAP + prints COMPOSITE_ENGAGED on
# both classes (criterion 5's witness at the wire level; the bridge
# line assertion below stays CLASS=gpu-only). The GPU-class arm at the
# official scale runs through the A2 DISK staging (the tmpfs hop
# eliminated — #50's staging-copy round; the R8-era 152-GB OOM is gone,
# the staging copy goes disk-bound ~54 s one-time per rank).
COMPOSITE_ENV="TEMPURA_WIRE_COMPOSITE=1"
if [ "$CLASS" = gpu ]; then
    FEATS=uverbs,cutile
    GPU_ENV="TEMPURA_NEMO_GPU=1"
fi

for f in "$SHARD0" "$CORPUS"; do [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
for pair in "$R1:$SHARD1" "$R2:$SHARD2"; do
    host=${pair%%:*}; shard=${pair##*:}
    ssh -o ConnectTimeout=8 "$host" "[ -f '$shard' ]" 2>/dev/null || { echo "missing $shard on $host"; exit 1; }
done

echo "== build ($FEATS on a772; ship)"
if [ -z "${SKIP_BUILD:-}" ]; then
    ssh "$R1" "cd '$W0' && taskset -c 0-4,10-14 cargo build -q --release -p tempura-engine --features $FEATS --example nemo_gate" \
        || { echo "BUILD FAILED on $R1"; exit 1; }
    mkdir -p "$(dirname "$BIN")"
    scp -q "$R1:$BIN" "$BIN" && chmod +x "$BIN"
    ssh "$R2" "mkdir -p '$(dirname '$BIN')'" && scp -q "$R1:$BIN" "$R2:$BIN" && ssh "$R2" "chmod +x '$BIN'"
fi

PPL_ENV="TEMPURA_PPL_CTX=$CTX TEMPURA_PPL_CHUNKS=$CHUNKS"
WIRE_ENV="TEMPURA_RING_SUCC_DEV=mlx5_0 TEMPURA_RING_PRED_DEV=mlx5_1"

declare -a RUN_BITS=()
ok=1
for run in $(seq 1 "$RUNS"); do
    echo "== composed $CLASS official TP=3 run $run/$RUNS (ctx $CTX x $CHUNKS)"
    "$BIN" x "$CORPUS" tp-coord --world 3 --port "$PORT" > "$WORK/coord-$run.log" 2>&1 &
    COORD_PID=$!
    cleanup() { kill "$COORD_PID" 2>/dev/null || true
        ssh "$R1" "pkill -x nemo_gate" 2>/dev/null || true
        ssh "$R2" "pkill -x nemo_gate" 2>/dev/null || true; }
    trap cleanup EXIT
    sleep 1
    env $PPL_ENV $GPU_ENV $COMPOSITE_ENV $WIRE_ENV $PIN "$BIN" "$SHARD0" "$CORPUS" tp \
        --rank 0 --world 3 --coord "127.0.0.1:$PORT" > "$WORK/rank-0-$run.log" 2>&1 &
    P0=$!
    ssh "$R1" "cd '$W0' && export $PPL_ENV $GPU_ENV $COMPOSITE_ENV $WIRE_ENV && $PIN '$BIN' '$SHARD1' '$CORPUS' tp --rank 1 --world 3 --coord '$COORD_IP:$PORT'" \
        > "$WORK/rank-1-$run.log" 2>&1 &
    P1=$!
    ssh "$R2" "cd '$W0' && export $PPL_ENV $GPU_ENV $COMPOSITE_ENV $WIRE_ENV && $PIN '$BIN' '$SHARD2' '$CORPUS' tp --rank 2 --world 3 --coord '$COORD_IP:$PORT'" \
        > "$WORK/rank-2-$run.log" 2>&1 &
    P2=$!
    fail=0
    wait "$P0" || fail=1
    wait "$P1" || fail=1
    wait "$P2" || fail=1
    [ "$fail" = 0 ] || { echo "run $run: a rank FAILED — $WORK"; exit 1; }
    if [ "$CLASS" = gpu ]; then
        for r in 0 1 2; do
            grep -q "NEMO-TP-GPU rank=$r bridge ready" "$WORK/rank-$r-$run.log" \
                || { echo "run $run rank $r: MISSING bridge line — VACUOUS ARM"; exit 1; }
            grep -q "COMPOSITE_ENGAGED rank=$r" "$WORK/rank-$r-$run.log" \
                || { echo "run $run rank $r: MISSING COMPOSITE_ENGAGED — VACUOUS WIRE"; exit 1; }
        done
    fi
    extract() { grep -oE "nll [0-9.]+ bits [0-9a-f]+" "$1" | head -1; }
    L0=$(extract "$WORK/rank-0-$run.log"); L1=$(extract "$WORK/rank-1-$run.log"); L2=$(extract "$WORK/rank-2-$run.log")
    N0=$(echo "$L0" | awk '{print $2}'); B0=$(echo "$L0" | awk '{print $4}')
    N1=$(echo "$L1" | awk '{print $2}'); B1=$(echo "$L1" | awk '{print $4}')
    N2=$(echo "$L2" | awk '{print $2}'); B2=$(echo "$L2" | awk '{print $4}')
    echo "run $run rank0: nll $N0 bits $B0"
    echo "run $run rank1: nll $N1 bits $B1"
    echo "run $run rank2: nll $N2 bits $B2"
    [ "$B0" = "$B1" ] && [ "$B1" = "$B2" ] || { echo "run $run: RANK MISMATCH"; ok=0; }
    RUN_BITS+=("$B0")
    PPL0=$(grep -oE "ppl [0-9.]+" "$WORK/rank-0-$run.log" | head -1 | awk '{print $2}')
    if [ -n "${ANCHOR_NLL:-}" ]; then
        within=$(awk -v n="$N0" -v a="$ANCHOR_NLL" 'BEGIN { d=(n-a)/a; print (d<=0.005 && d>=-0.005) ? 1 : 0 }')
        delta=$(awk -v n="$N0" -v a="$ANCHOR_NLL" 'BEGIN { printf "%+.4f%%", (n-a)/a*100 }')
        echo "run $run: mono-x86 same-quant anchor $ANCHOR_NLL — delta $delta (band ±0.500%)"
        [ "$within" = 1 ] || { echo "run $run: OUTSIDE the arch-class band"; ok=0; }
    fi
    if [ -n "${PPL0:-}" ]; then
        ratio=$(awk -v p="$PPL0" -v l="$LLAMA_PPL" 'BEGIN { printf "%.4f", p/l }')
        echo "run $run: ppl $PPL0 vs llama $LLAMA_PPL = ${ratio}x (arch band $ARCH_BAND)"
        inband=$(awk -v p="$PPL0" -v l="$LLAMA_PPL" -v b="$ARCH_BAND" 'BEGIN { print (p/l <= b && p/l >= 1/b) ? 1 : 0 }')
        [ "$inband" = 1 ] || { echo "run $run: OUTSIDE the 1.10 arch band vs llama"; ok=0; }
    fi
done
# criterion 5: the checksums bit-identical ACROSS runs
if [ "$RUNS" -gt 1 ]; then
    first="${RUN_BITS[0]}"
    for b in "${RUN_BITS[@]:1}"; do
        [ "$b" = "$first" ] || { echo "CROSS-RUN MISMATCH ($b != $first)"; ok=0; }
    done
    echo "cross-run: ${RUN_BITS[*]}"
fi
echo "================ STEP BUDGET (run 1, criterion 3 vs the 38-44 ms projections) ================="
for r in 0 1 2; do
    echo "--- rank $r consult lines ---"
    grep -hE "NEMO-(GDP|LM|MOEHOST|MQA|MQAATTN|MOEEXP|DENSE)" "$WORK/rank-$r-1.log" || true
    grep -h "NEMO-TP-WIRE" "$WORK/rank-$r-1.log" | tail -1 || true
done
[ "$ok" = 1 ] && echo "NEMO-TP3-OFFICIAL-$CLASS PASS" || { echo "NEMO-TP3-OFFICIAL-$CLASS FAIL"; exit 1; }
