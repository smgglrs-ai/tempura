#!/usr/bin/env bash
# R7g (#50): the composed-GPU NANO gate at TP=2 over the 9b99+a772 pair —
# the GPU-composed arm, ppl BIT-EXACT vs the mono-GPU ORACLE
# (criterion 1's GPU class; the R7c close record's scoped remainder).
#
# Arms:
#   MONO=1  the mono-GPU oracle on 9b99 FIRST (the full NANO GGUF,
#           TEMPURA_NEMO_GPU=1 — the R7c-tree values are the anchors:
#           1682.710222 / 409a4ad744524bd2 @512x4;
#           2253.658471 / 40a19b5123117ff5 @2560x1);
#   (rank0 + rank1 always) the composed GPU TP=2 ppl over the uverbs
#           wire — TEMPURA_NEMO_GPU=1 + TEMPURA_WIRE_COMPOSITE=1, the
#           COMPOSITE_ENGAGED + NEMO-TP-GPU lines asserted per rank (a
#           missing bridge line = the vacuous-arm class = FAIL).
#
# Env: CTX (512) / CHUNKS (4) — the 2560 indexer arm is
#      CTX=2560 CHUNKS=1; ANCHOR_NLL + ANCHOR_BITS gate the verdict;
#      SKIP_BUILD=1; MONO=1; R1 (gx10-a772.local); PORT (29579);
#      STAGE=1 re-ships the shards + the mono GGUF from fishtank
#      (the R7c cleanup removed them; /dev/shm = tmpfs = RAM — the
#      sibling's shards MUST be drained first or the stage OOMs).
# X925-pinned (big.LITTLE: affinity is scheduling, not arithmetic).
# The active TEMPURA_*/NEMO_* env is echoed into every log (the
# class-pinning audit — a bisected arm must be VISIBLE). The step
# budget (criterion 3's early read): the NEMO-GDP/LM/MOEHOST/MQA/
# MQAATTN/MOEEXP/DENSE consult lines print for BOTH arms.
set -euo pipefail
# aarch64 exception (#58, org #9 option b): repo pin is stable 1.101.0;
# aarch64's NEON gates need the nightly — env wins over rust-toolchain.toml.
if [ "$(uname -m)" = "aarch64" ]; then export RUSTUP_TOOLCHAIN=nightly-2027-01-01; fi
PIN=${PIN:-taskset -c 5-9,15-19}
CTX=${CTX:-512}
CHUNKS=${CHUNKS:-4}
R1=${R1:-gx10-a772.local}
FISHTANK=${FISHTANK:-fishtank.home.local}
COORD_IP=${COORD_IP:-192.168.1.91}
PORT=${PORT:-29581}
W0=${W0:-$HOME/Code/github.com/smgglrs-ai/tempura-nemo-tpg}
BIN="$W0/target/release/examples/nemo_gate"
SHARD0=${SHARD0:-/dev/shm/nano-r0.gguf}
SHARD1=${SHARD1:-/dev/shm/nano-r1.gguf}
MONO_GGUF=${MONO_GGUF:-/dev/shm/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf}
CORPUS=$HOME/.cache/tempura/eval/wikitext-2-raw/wiki.test.raw
WORK=$(mktemp -d /tmp/opencode/nemo-tp2-gpu.XXXX)
GPU_ENV="TEMPURA_NEMO_GPU=1"
COMPOSITE_ENV="TEMPURA_WIRE_COMPOSITE=1"

for f in "$SHARD0" "$CORPUS"; do
    [ -f "$f" ] || { echo "missing $f on THIS host (9b99) — STAGE=1 re-ships"; exit 1; }
done
ssh -o ConnectTimeout=8 "$R1" "[ -f '$SHARD1' ]" 2>/dev/null \
    || { echo "missing $SHARD1 on $R1 — STAGE=1 re-ships"; exit 1; }
[ -f "$MONO_GGUF" ] || { [ -n "${MONO:-}" ] && { echo "MONO=1 but $MONO_GGUF missing — STAGE=1 re-ships"; exit 1; } || true; }

if [ -n "${STAGE:-}" ]; then
    echo "== staging the shards + the mono GGUF from fishtank (/dev/shm = RAM)"
    rsync -a --inplace "$FISHTANK:/data/nemo-tp2/nano-r0.gguf" "$SHARD0"
    # shard1 streams fishtank->9b99->a772 (no tmpfs/disk staging on 9b99:
    # /tmp is RAM-backed and /home is 99% full)
    ssh "$FISHTANK" 'cat /data/nemo-tp2/nano-r1.gguf' | ssh "$R1" "cat > '$SHARD1'"
    if [ -n "${MONO:-}" ]; then
        rsync -a --inplace "$FISHTANK:/data/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf" "$MONO_GGUF"
    fi
    md5sum "$MONO_GGUF" 2>/dev/null | grep -q ddfe8a6c8162862724c1fd32e3d79d6f \
        || { echo "mono GGUF md5 MISMATCH"; exit 1; }
    md5sum "$SHARD0" | grep -q "$(ssh "$FISHTANK" md5sum /data/nemo-tp2/nano-r0.gguf | cut -d" " -f1)" \
        || { echo "shard0 md5 MISMATCH"; exit 1; }
    ssh "$R1" "md5sum '$SHARD1'" | grep -q "$(ssh "$FISHTANK" md5sum /data/nemo-tp2/nano-r1.gguf | cut -d" " -f1)" \
        || { echo "shard1 md5 MISMATCH"; exit 1; }
fi

echo "== build (uverbs,cutile on both nodes)"
if [ -z "${SKIP_BUILD:-}" ]; then
    cd "$W0"
    cargo build -q --release -p tempura-engine --features uverbs,cutile --example nemo_gate \
        || cargo build --release -p tempura-engine --features uverbs,cutile --example nemo_gate 2>&1 | tail -5
    ssh "$R1" "cd '$W0' && RUSTUP_TOOLCHAIN=nightly-2027-01-01 cargo build -q --release -p tempura-engine --features uverbs,cutile --example nemo_gate" \
        || { echo "BUILD FAILED on $R1"; exit 1; }
fi

PPL_ENV="TEMPURA_PPL_CTX=$CTX TEMPURA_PPL_CHUNKS=$CHUNKS"
# THE DEVICE PINNING IS PER-NODE (the R7c find): the 9b99↔a772 pair
# rides 9b99's mlx5_0 ↔ a772's mlx5_1 (10.12.0.0/31). At N=2 every
# post rides the SUCC link, so each node's SUCC names ITS peer port.
WIRE_ENV_R0="TEMPURA_RING_SUCC_DEV=mlx5_0 TEMPURA_RING_PRED_DEV=mlx5_0"
WIRE_ENV_R1="TEMPURA_RING_SUCC_DEV=mlx5_1 TEMPURA_RING_PRED_DEV=mlx5_1"

if [ -n "${MONO:-}" ]; then
    echo "== mono-GPU oracle (9b99, X925-pinned, ${CTX}x${CHUNKS})"
    env $PPL_ENV $GPU_ENV $PIN "$BIN" "$MONO_GGUF" "$CORPUS" ppl \
        > "$WORK/mono.log" 2>&1 || { echo "MONO ARM FAILED"; tail -5 "$WORK/mono.log"; exit 1; }
    grep -E "NEMO-(PPL|CORPUS|GPU)" "$WORK/mono.log" || true
fi

echo "== composed GPU TP=2 across the fabric (ctx $CTX x $CHUNKS)"
"$BIN" x "$CORPUS" tp-coord --world 2 --port "$PORT" > "$WORK/coord.log" 2>&1 &
COORD_PID=$!
cleanup() { kill "$COORD_PID" 2>/dev/null || true; ssh "$R1" "pkill -x nemo_gate" 2>/dev/null || true; }
trap cleanup EXIT
sleep 1

env $PPL_ENV $GPU_ENV $COMPOSITE_ENV $WIRE_ENV_R0 $PIN "$BIN" "$SHARD0" "$CORPUS" tp \
    --rank 0 --world 2 --coord "127.0.0.1:$PORT" > "$WORK/rank-0.log" 2>&1 &
P0=$!
ssh "$R1" "cd '$W0' && export $PPL_ENV $GPU_ENV $COMPOSITE_ENV $WIRE_ENV_R1 && $PIN '$BIN' '$SHARD1' '$CORPUS' tp --rank 1 --world 2 --coord '$COORD_IP:$PORT'" \
    > "$WORK/rank-1.log" 2>&1 &
P1=$!
fail=0
wait "$P0" || fail=1
ssh "$R1" "true" 2>/dev/null || true
wait "$P1" || fail=1

echo "================ RESULTS ================="
for r in 0 1; do
    echo "--- rank $r ---"
    grep -hE "NEMO-(TP-LOAD|TP-GPU|TP-WIRE|PPL|ENV)" "$WORK/rank-$r.log" || true
    grep -h "COMPOSITE_ENGAGED" "$WORK/rank-$r.log" || true
    tail -2 "$WORK/rank-$r.log" || true
done
# FAIL-CLOSED: the bridge + composite lines MUST be present per rank
# (a silent CPU fall-back would produce the CPU arm's bits — the
# vacuous-PASS class the R7c find)
for r in 0 1; do
    grep -q "NEMO-TP-GPU rank=$r bridge ready" "$WORK/rank-$r.log" \
        || { echo "rank $r: MISSING NEMO-TP-GPU bridge line — VACUOUS ARM"; fail=1; }
    grep -q "COMPOSITE_ENGAGED rank=$r" "$WORK/rank-$r.log" \
        || { echo "rank $r: MISSING COMPOSITE_ENGAGED line — VACUOUS WIRE"; fail=1; }
done
[ "$fail" = 0 ] || { echo "a rank process FAILED — see $WORK"; exit 1; }

extract() { grep -oE "nll [0-9.]+ bits [0-9a-f]+" "$1" | head -1; }
L0=$(extract "$WORK/rank-0.log")
L1=$(extract "$WORK/rank-1.log")
N0=$(echo "$L0" | awk '{print $2}')
B0=$(echo "$L0" | awk '{print $4}')
N1=$(echo "$L1" | awk '{print $2}')
B1=$(echo "$L1" | awk '{print $4}')
echo "rank0: nll $N0 bits $B0"
echo "rank1: nll $N1 bits $B1"
ok=1
[ "$B0" = "$B1" ] || { echo "RANK0-vs-RANK1 MISMATCH"; ok=0; }
if [ -n "${ANCHOR_BITS:-}" ]; then
    [ "$B0" = "$ANCHOR_BITS" ] || { echo "BITS MISMATCH vs anchor $ANCHOR_BITS (nll $ANCHOR_NLL)"; ok=0; }
    [ "$N0" = "$ANCHOR_NLL" ] || { echo "NLL MISMATCH vs anchor $ANCHOR_NLL"; ok=0; }
fi
if [ -n "${MONO:-}" ]; then
    LM=$(extract "$WORK/mono.log")
    NM=$(echo "$LM" | awk '{print $2}')
    BM=$(echo "$LM" | awk '{print $4}')
    echo "mono:  nll $NM bits $BM"
    [ "$BM" = "$B0" ] || { echo "COMPOSED-vs-MONO MISMATCH"; ok=0; }
fi

echo "================ STEP BUDGET (the per-step decomposition) ================="
echo "--- mono (9b99) consult lines ---"
grep -hE "NEMO-(GDP|LM|MOEHOST|MQA|MQAATTN|MOEEXP|DENSE)" "$WORK/mono.log" || true
for r in 0 1; do
    echo "--- rank $r consult lines ---"
    grep -hE "NEMO-(GDP|LM|MOEHOST|MQA|MQAATTN|MOEEXP|DENSE)" "$WORK/rank-$r.log" || true
done

if [ "$ok" = 1 ]; then
    echo "NEMO-TP2-GPU PASS (ctx ${CTX}x${CHUNKS}: composed-GPU == mono-GPU BIT-EXACT)"
else
    echo "NEMO-TP2-GPU FAIL"; exit 1
fi
