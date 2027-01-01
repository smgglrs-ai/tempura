#!/usr/bin/env bash
# R8 (#50): the composed-TP NANO gate at TP=3 across the FULL TRIANGLE
# (9b99 + a772 + d33b) — the cheap three-way rehearsal before the Flash
# ever touches the third node. Proves the UNEVEN windows (GDP 13/13/14,
# experts 171/171/170, MQA 6/6/4, vocab V'=262146 -> 87382/87382/87380)
# + the d33b legs at both contexts, in BOTH classes:
#
#   CLASS=cpu  the R7c composed-CPU machinery (the wire gate, no GPU)
#   CLASS=gpu  the R7g composed-GPU machinery (TEMPURA_NEMO_GPU=1 +
#              TEMPURA_WIRE_COMPOSITE=1; the NEMO-TP-GPU bridge line +
#              COMPOSITE_ENGAGED asserted PER RANK, fail-closed — the
#              vacuous-arm class)
#
# The four standing anchors (the criterion-1 ladder, re-baselined at the
# mask round; R7c/R7g records issuecomment-8253893873 / 8259211063):
#   cpu  512x4:  nll 1688.415428  bits 409a61a966144dac
#   cpu  2560x1: nll 2245.192049  bits 40a18a62544055a1
#   gpu  512x4:  nll 1682.710222  bits 409a4ad744524bd2
#   gpu  2560x1: nll 2253.658471  bits 40a19b5123117ff5
# The composed TP=3 run must equal the anchor BIT-EXACTLY (both ranks
# bit-identical AND equal to mono's ladder — the gather pattern's
# association order is world-size-invariant by construction).
#
# Arms:
#   MONO=1  the mono oracle on 9b99 FIRST (the full NANO GGUF; CLASS=gpu
#           adds TEMPURA_NEMO_GPU=1) — the on-tree oracle re-verify;
#   (rank0 + rank1 + rank2 always) the composed TP=3 ppl over the
#           uverbs wire.
#
# Env: CLASS (gpu) / CTX (512) / CHUNKS (4) — the 2560 indexer arm is
#      CTX=2560 CHUNKS=1; ANCHOR_NLL/ANCHOR_BITS (defaults per CLASS/CTX);
#      SKIP_BUILD=1; STAGE=1 re-ships the shards (+ the mono GGUF when
#      MONO=1) from fishtank; MONO=1; R1/R2; PORT (29583); WORK.
# X925-pinned (big.LITTLE: affinity is scheduling, not arithmetic).
#
# THE RING at N=3 (the #53 pair map, all three legs measured): the ring
# order is rank -> rank+1 mod 3 (tp-ring alltoall.rs:883), i.e.
#   r0 (9b99)  --mlx5_0--> r1 (a772)   10.12.0.0/31
#   r1 (a772)  --mlx5_0--> r2 (d33b)   10.23.0.0/31
#   r2 (d33b)  --mlx5_0--> r0 (9b99)   10.13.0.0/31
# so EVERY node's succ faces its mlx5_0 and its pred its mlx5_1 — the
# uniform pin. (At N=2 the same env named the single wire port twice.)
# The active TEMPURA_*/NEMO_* env is echoed into every log (the
# class-pinning audit — a bisected arm must be VISIBLE). The step
# budget (criterion 3's early read): the NEMO-GDP/LM/MOEHOST/MQA/
# MQAATTN/MOEEXP/DENSE consult lines print for EVERY arm.
set -euo pipefail
PIN=${PIN:-taskset -c 5-9,15-19}
CLASS=${CLASS:-gpu}
CTX=${CTX:-512}
CHUNKS=${CHUNKS:-4}
R1=${R1:-gx10-a772.local}
R2=${R2:-gx10-d33b.local}
FISHTANK=${FISHTANK:-fishtank.home.local}
COORD_IP=${COORD_IP:-192.168.1.91}
PORT=${PORT:-29583}
W0=${W0:-$HOME/Code/github.com/smgglrs-ai/tempura-nemo-tp3}
BIN="$W0/target/release/examples/nemo_gate"
SHARD0=${SHARD0:-/dev/shm/nano3-r0.gguf}
SHARD1=${SHARD1:-/dev/shm/nano3-r1.gguf}
SHARD2=${SHARD2:-/dev/shm/nano3-r2.gguf}
MONO_GGUF=${MONO_GGUF:-/dev/shm/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf}
CORPUS=$HOME/.cache/tempura/eval/wikitext-2-raw/wiki.test.raw
if [ -n "${WORK:-}" ]; then
    mkdir -p "$WORK"
else
    WORK=$(mktemp -d /tmp/opencode/nemo-tp3-nano.XXXX)
fi

# The standing anchors (criterion 1's ladder) — defaults per class/ctx.
default_anchor() {
    if [ "$CLASS" = gpu ]; then
        if [ "$CTX" = 2560 ]; then echo "2253.658471 40a19b5123117ff5";
        else echo "1682.710222 409a4ad744524bd2"; fi
    else
        if [ "$CTX" = 2560 ]; then echo "2245.192049 40a18a62544055a1";
        else echo "1688.415428 409a61a966144dac"; fi
    fi
}
read -r DEF_NLL DEF_BITS <<< "$(default_anchor)"
ANCHOR_NLL=${ANCHOR_NLL-$DEF_NLL}
ANCHOR_BITS=${ANCHOR_BITS-$DEF_BITS}

FEATS=uverbs
GPU_ENV=""
COMPOSITE_ENV=""
BRIDGE_ASSERT=""
if [ "$CLASS" = gpu ]; then
    FEATS=uverbs,cutile
    GPU_ENV="TEMPURA_NEMO_GPU=1"
    COMPOSITE_ENV="TEMPURA_WIRE_COMPOSITE=1"
    BRIDGE_ASSERT=1
fi

for f in "$SHARD0" "$CORPUS"; do
    [ -f "$f" ] || { echo "missing $f on THIS host (9b99) — STAGE=1 re-ships"; exit 1; }
done
for pair in "$R1:$SHARD1" "$R2:$SHARD2"; do
    host=${pair%%:*}; shard=${pair##*:}
    ssh -o ConnectTimeout=8 "$host" "[ -f '$shard' ]" 2>/dev/null \
        || { echo "missing $shard on $host — STAGE=1 re-ships"; exit 1; }
done
if [ -n "${MONO:-}" ] && [ "$CLASS" = gpu ]; then
    [ -f "$MONO_GGUF" ] || { echo "MONO=1 but $MONO_GGUF missing — STAGE=1 re-ships"; exit 1; }
fi

if [ -n "${STAGE:-}" ]; then
    echo "== staging the TP=3 shards from fishtank (node-initiated pulls; /dev/shm = RAM)"
    ssh "$FISHTANK" 'mkdir -p /data/nemo-tp3'
    rsync -a --inplace "$FISHTANK:/data/nemo-tp3/nano3-r0.gguf" "$SHARD0" &
    P1=$!
    ssh "$R1" "rsync -a --inplace '$FISHTANK:/data/nemo-tp3/nano3-r1.gguf' '$SHARD1'" &
    P2=$!
    ssh "$R2" "rsync -a --inplace '$FISHTANK:/data/nemo-tp3/nano3-r2.gguf' '$SHARD2'" &
    P3=$!
    if [ -n "${MONO:-}" ]; then
        rsync -a --inplace "$FISHTANK:/data/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf" "$MONO_GGUF" &
        P4=$!
    fi
    wait $P1 $P2 $P3 ${P4:-}
    for pair in "local:$SHARD0" "$R1:$SHARD1" "$R2:$SHARD2"; do
        host=${pair%%:*}; shard=${pair##*:}
        want=$(ssh "$FISHTANK" "md5sum /data/nemo-tp3/$(basename $shard) | cut -d' ' -f1")
        if [ "$host" = local ]; then got=$(md5sum "$shard" | cut -d' ' -f1);
        else got=$(ssh "$host" "md5sum '$shard'" | cut -d' ' -f1); fi
        [ "$got" = "$want" ] || { echo "shard $shard md5 MISMATCH vs fishtank ($got != $want)"; exit 1; }
        echo "md5 OK: $shard"
    done
    if [ -n "${MONO:-}" ]; then
        md5sum "$MONO_GGUF" | grep -q ddfe8a6c8162862724c1fd32e3d79d6f \
            || { echo "mono GGUF md5 MISMATCH"; exit 1; }
    fi
fi
# The corpus must exist + md5-match on every node (r8-provision.sh owns
# the shipping; this gate refuses a wrong corpus fail-closed).
for host in "$R1" "$R2"; do
    ssh -o ConnectTimeout=8 "$host" "md5sum ~/.cache/tempura/eval/wikitext-2-raw/wiki.test.raw" 2>/dev/null \
        | grep -q 7c0137fc034ddbc56a296bce31b4f7fb \
        || { echo "corpus md5 MISMATCH on $host — run scripts/nemo-tp/r8-provision.sh"; exit 1; }
done

echo "== build ($FEATS on a772; ship to 9b99 + d33b)"
if [ -z "${SKIP_BUILD:-}" ]; then
    ssh "$R1" "cd '$W0' && taskset -c 0-4,10-14 cargo build -q --release -p tempura-engine --features $FEATS --example nemo_gate" \
        || { echo "BUILD FAILED on $R1"; exit 1; }
    mkdir -p "$(dirname "$BIN")"
    scp -q "$R1:$BIN" "$BIN" && chmod +x "$BIN"
    ssh "$R2" "mkdir -p '$(dirname '$BIN')'" && scp -q "$R1:$BIN" "$R2:$BIN" && ssh "$R2" "chmod +x '$BIN'"
fi

PPL_ENV="TEMPURA_PPL_CTX=$CTX TEMPURA_PPL_CHUNKS=$CHUNKS"
# THE UNIFORM RING PIN at N=3 (see header): every node's succ = mlx5_0,
# every node's pred = mlx5_1 (the #53 pair map).
WIRE_ENV="TEMPURA_RING_SUCC_DEV=mlx5_0 TEMPURA_RING_PRED_DEV=mlx5_1"

if [ -n "${MONO:-}" ]; then
    echo "== mono $CLASS oracle (9b99, X925-pinned, ${CTX}x${CHUNKS})"
    env $PPL_ENV $GPU_ENV $PIN "$BIN" "$MONO_GGUF" "$CORPUS" ppl \
        > "$WORK/mono.log" 2>&1 || { echo "MONO ARM FAILED"; tail -5 "$WORK/mono.log"; exit 1; }
    grep -E "NEMO-(PPL|CORPUS|GPU)" "$WORK/mono.log" || true
fi

echo "== composed $CLASS TP=3 across the triangle (ctx $CTX x $CHUNKS)"
"$BIN" x "$CORPUS" tp-coord --world 3 --port "$PORT" > "$WORK/coord.log" 2>&1 &
COORD_PID=$!
cleanup() {
    kill "$COORD_PID" 2>/dev/null || true
    ssh "$R1" "pkill -x nemo_gate" 2>/dev/null || true
    ssh "$R2" "pkill -x nemo_gate" 2>/dev/null || true
}
trap cleanup EXIT
sleep 1

env $PPL_ENV $GPU_ENV $COMPOSITE_ENV $WIRE_ENV $PIN "$BIN" "$SHARD0" "$CORPUS" tp \
    --rank 0 --world 3 --coord "127.0.0.1:$PORT" > "$WORK/rank-0.log" 2>&1 &
P0=$!
ssh "$R1" "cd '$W0' && export $PPL_ENV $GPU_ENV $COMPOSITE_ENV $WIRE_ENV && $PIN '$BIN' '$SHARD1' '$CORPUS' tp --rank 1 --world 3 --coord '$COORD_IP:$PORT'" \
    > "$WORK/rank-1.log" 2>&1 &
P1=$!
ssh "$R2" "cd '$W0' && export $PPL_ENV $GPU_ENV $COMPOSITE_ENV $WIRE_ENV && $PIN '$BIN' '$SHARD2' '$CORPUS' tp --rank 2 --world 3 --coord '$COORD_IP:$PORT'" \
    > "$WORK/rank-2.log" 2>&1 &
P2=$!
fail=0
wait "$P0" || fail=1
ssh "$R1" "true" 2>/dev/null || true
wait "$P1" || fail=1
ssh "$R2" "true" 2>/dev/null || true
wait "$P2" || fail=1

echo "================ RESULTS ================="
for r in 0 1 2; do
    echo "--- rank $r ---"
    grep -hE "NEMO-(TP-LOAD|TP-GPU|TP-WIRE|TP-INPROC|PPL|ENV)" "$WORK/rank-$r.log" || true
    grep -h "COMPOSITE_ENGAGED" "$WORK/rank-$r.log" || true
    tail -2 "$WORK/rank-$r.log" || true
done
[ "$fail" = 0 ] || { echo "a rank process FAILED — see $WORK"; exit 1; }

# FAIL-CLOSED: the bridge + composite lines MUST be present per rank
# (a silent CPU fall-back would produce the CPU arm's bits — the
# vacuous-PASS class the R7c find).
if [ -n "$BRIDGE_ASSERT" ]; then
    for r in 0 1 2; do
        grep -q "NEMO-TP-GPU rank=$r bridge ready" "$WORK/rank-$r.log" \
            || { echo "rank $r: MISSING NEMO-TP-GPU bridge line — VACUOUS ARM"; fail=1; }
        grep -q "COMPOSITE_ENGAGED rank=$r" "$WORK/rank-$r.log" \
            || { echo "rank $r: MISSING COMPOSITE_ENGAGED line — VACUOUS WIRE"; fail=1; }
    done
    [ "$fail" = 0 ] || { echo "a rank process FAILED — see $WORK"; exit 1; }
fi

extract() { grep -oE "nll [0-9.]+ bits [0-9a-f]+" "$1" | head -1; }
L0=$(extract "$WORK/rank-0.log")
L1=$(extract "$WORK/rank-1.log")
L2=$(extract "$WORK/rank-2.log")
N0=$(echo "$L0" | awk '{print $2}'); B0=$(echo "$L0" | awk '{print $4}')
N1=$(echo "$L1" | awk '{print $2}'); B1=$(echo "$L1" | awk '{print $4}')
N2=$(echo "$L2" | awk '{print $2}'); B2=$(echo "$L2" | awk '{print $4}')
echo "rank0: nll $N0 bits $B0"
echo "rank1: nll $N1 bits $B1"
echo "rank2: nll $N2 bits $B2"
ok=1
[ "$B0" = "$B1" ] && [ "$B1" = "$B2" ] || { echo "RANK MISMATCH across the triangle"; ok=0; }
[ "$B0" = "$ANCHOR_BITS" ] || { echo "BITS MISMATCH vs anchor $ANCHOR_BITS (nll $ANCHOR_NLL)"; ok=0; }
[ "$N0" = "$ANCHOR_NLL" ] || { echo "NLL MISMATCH vs anchor $ANCHOR_NLL"; ok=0; }
if [ -n "${MONO:-}" ]; then
    LM=$(extract "$WORK/mono.log")
    NM=$(echo "$LM" | awk '{print $2}')
    BM=$(echo "$LM" | awk '{print $4}')
    echo "mono:  nll $NM bits $BM"
    [ "$BM" = "$B0" ] || { echo "COMPOSED-vs-MONO MISMATCH"; ok=0; }
fi

echo "================ STEP BUDGET (the per-step decomposition) ================="
if [ -n "${MONO:-}" ]; then
    echo "--- mono (9b99) consult lines ---"
    grep -hE "NEMO-(GDP|LM|MOEHOST|MQA|MQAATTN|MOEEXP|DENSE)" "$WORK/mono.log" || true
fi
for r in 0 1 2; do
    echo "--- rank $r consult lines ---"
    grep -hE "NEMO-(GDP|LM|MOEHOST|MQA|MQAATTN|MOEEXP|DENSE)" "$WORK/rank-$r.log" || true
done

if [ "$ok" = 1 ]; then
    echo "NEMO-TP3-NANO-$CLASS PASS (ctx ${CTX}x${CHUNKS}: composed TP=3 == the $CLASS anchor BIT-EXACT, 3/3 ranks)"
else
    echo "NEMO-TP3-NANO-$CLASS FAIL"; exit 1
fi
