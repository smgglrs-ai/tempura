#!/usr/bin/env bash
# R7c (#50): the composed-TP NANO gate at TP=2 over the 9b99+a772 pair —
# the CPU-composed arm, ppl BIT-EXACT vs the mono ladder (criterion 1:
# TP ppl == mono bit-exactly; the re-baselined ladder values are the
# oracle).
#
# Arms:
#   MONO=1  the mono CPU anchor on 9b99 FIRST (re-verified on this tree;
#           /dev/shm/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf)
#   (rank0 + rank1 always) the composed TP=2 ppl over the uverbs wire.
#
# Env: CTX (512) / CHUNKS (4) — the 2560 indexer arm is
#      CTX=2560 CHUNKS=1; ANCHOR_NLL + ANCHOR_BITS gate the verdict
#      (1688.415428 / 409a61a966144dac @512x4;
#       2245.192049 / 40a18a62544055a1 @2560x1);
#      SKIP_BUILD=1; MONO=1; R1 (gx10-a772.local); PORT (29577).
# X925-pinned (big.LITTLE: affinity is scheduling, not arithmetic).
# The active TEMPURA_*/NEMO_* env is echoed into every log (the
# class-pinning audit — a bisected arm must be VISIBLE).
set -euo pipefail
# aarch64 exception (#58, org #9 option b): repo pin is stable 1.101.0;
# aarch64's NEON gates need the nightly — env wins over rust-toolchain.toml.
if [ "$(uname -m)" = "aarch64" ]; then export RUSTUP_TOOLCHAIN=nightly-2027-01-01; fi
PIN=${PIN:-taskset -c 5-9,15-19}
CTX=${CTX:-512}
CHUNKS=${CHUNKS:-4}
R1=${R1:-gx10-a772.local}
COORD_IP=${COORD_IP:-192.168.1.91}
PORT=${PORT:-29577}
W0=${W0:-$HOME/Code/github.com/smgglrs-ai/tempura-nemo-tpc}
BIN="$W0/target/release/examples/nemo_gate"
SHARD0=${SHARD0:-/dev/shm/nano-r0.gguf}
SHARD1=${SHARD1:-/dev/shm/nano-r1.gguf}
MONO_GGUF=${MONO_GGUF:-/dev/shm/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf}
CORPUS=$HOME/.cache/tempura/eval/wikitext-2-raw/wiki.test.raw
WORK=$(mktemp -d /tmp/opencode/nemo-tp2.XXXX)

for f in "$SHARD0" "$CORPUS"; do
    [ -f "$f" ] || { echo "missing $f on THIS host (9b99)"; exit 1; }
done
ssh -o ConnectTimeout=8 "$R1" "[ -f '$SHARD1' ]" 2>/dev/null \
    || { echo "missing $SHARD1 on $R1"; exit 1; }
[ -f "$MONO_GGUF" ] || { [ -n "${MONO:-}" ] && { echo "MONO=1 but $MONO_GGUF missing"; exit 1; } || true; }

echo "== build (uverbs on both nodes)"
if [ -z "${SKIP_BUILD:-}" ]; then
    cd "$W0"
    cargo build -q --release -p tempura-engine --features uverbs --example nemo_gate \
        || cargo build --release -p tempura-engine --features uverbs --example nemo_gate 2>&1 | tail -5
    ssh "$R1" "cd '$W0' && RUSTUP_TOOLCHAIN=nightly-2027-01-01 cargo build -q --release -p tempura-engine --features uverbs --example nemo_gate" \
        || { echo "BUILD FAILED on $R1"; exit 1; }
fi

PPL_ENV="TEMPURA_PPL_CTX=$CTX TEMPURA_PPL_CHUNKS=$CHUNKS"
# THE DEVICE PINNING IS PER-NODE (the fabric map): the 9b99↔a772 pair
# rides 9b99's mlx5_0 ↔ a772's mlx5_1 (10.12.0.0/31). At N=2 every
# post rides the SUCC link (`fwd = single || dst == succ`), so each
# node's SUCC must name ITS peer-facing port.
WIRE_ENV_R0="TEMPURA_RING_SUCC_DEV=mlx5_0 TEMPURA_RING_PRED_DEV=mlx5_0"
WIRE_ENV_R1="TEMPURA_RING_SUCC_DEV=mlx5_1 TEMPURA_RING_PRED_DEV=mlx5_1"

mono_line() {
    if [ -n "${MONO:-}" ]; then
        echo "== mono anchor (9b99, X925-pinned, ${CTX}x${CHUNKS})"
        env $PPL_ENV $PIN "$BIN" "$MONO_GGUF" "$CORPUS" ppl \
            | tee "$WORK/mono.log" | grep -E "NEMO-(PPL|CORPUS)" || true
    fi
}

echo "== composed TP=2 across the fabric (ctx $CTX x $CHUNKS)"
"$BIN" x "$CORPUS" tp-coord --world 2 --port "$PORT" > "$WORK/coord.log" 2>&1 &
COORD_PID=$!
cleanup() { kill "$COORD_PID" 2>/dev/null || true; ssh "$R1" "pkill -x nemo_gate" 2>/dev/null || true; }
trap cleanup EXIT
sleep 1

env $PPL_ENV $WIRE_ENV_R0 $PIN "$BIN" "$SHARD0" "$CORPUS" tp \
    --rank 0 --world 2 --coord "127.0.0.1:$PORT" > "$WORK/rank-0.log" 2>&1 &
P0=$!
ssh "$R1" "cd '$W0' && export $PPL_ENV $WIRE_ENV_R1 && $PIN '$BIN' '$SHARD1' '$CORPUS' tp --rank 1 --world 2 --coord '$COORD_IP:$PORT'" \
    > "$WORK/rank-1.log" 2>&1 &
P1=$!
fail=0
wait "$P0" || fail=1
ssh "$R1" "true" 2>/dev/null || true
wait "$P1" || fail=1

mono_line

echo "================ RESULTS ================="
for r in 0 1; do
    echo "--- rank $r ---"
    grep -hE "NEMO-(TP-LOAD|TP-WIRE|TP-INPROC|PPL|ENV)" "$WORK/rank-$r.log" || true
    tail -2 "$WORK/rank-$r.log" || true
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
if [ "$ok" = 1 ]; then
    echo "NEMO-TP2-WIRE PASS (ctx ${CTX}x${CHUNKS}: composed == mono BIT-EXACT)"
else
    echo "NEMO-TP2-WIRE FAIL"; exit 1
fi
