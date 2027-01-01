#!/usr/bin/env bash
# R7d (#50): the composed-TP FLASH gate at TP=2 over the 9b99+a772 pair —
# the first real multi-node run of the 217-GiB class model, riding the
# R7c composed machinery unchanged at 2x widths (criterion 1's mono
# reinterpretation, rung plan §2.2: NO mono-GPU/CPU-GB10 Flash arm
# exists anywhere — the NANO carries the machinery's bit-exact bar; the
# Flash anchors EXTERNALLY + cross-arch).
#
# The verdicts:
#   (a) rank0 NEMO-PPL bits == rank1 bits (the wire + fold consistency
#       at the real model's widths) — BIT-EXACT, fail-closed;
#   (b) the nll vs the R7a x86 mono anchor (ANCHOR_NLL, tempura fishtank
#       mono ctx 512 x4) within BAND — the arch-class comparison (the
#       NANO's x86 arm ran +0.023% nll vs its aarch64 anchor; a
#       composition bug blows far outside this class);
#   (c) VmHWM per rank (the gate prints it) vs the ~123 GB host budget;
#   (d) the a2a posted bytes per rank (the NANO was 2.65 GB/run at
#       512x4; the Flash's MoE table at latent 1536 x top-10 x 1020
#       positions ~ 2x).
#
# The shards MUST be RAM-RESIDENT: /dev/shm remounted to 118G on BOTH
# nodes BEFORE the run (the bring-up record, R7d status entry). The
# relay + md5 verify is NOT done by this script — staged artifacts:
#   fishtank /data/nemo-tp2/flash-r{0,1}.gguf (111.73 GiB each;
#   md5 1437ed7bf8d5478d5b9e17746ab847c5 / f0e82b39a41da31be386d355735569fd)
#
# Env: CTX (512) / CHUNKS (4) — the ctx=2560 x1 indexer arm is
#      CTX=2560 CHUNKS=1 with ANCHOR_NLL= (no 2560 mono anchor exists;
#      rank-agreement + the wall only). ANCHOR_NLL (787.731760), BAND
#      (0.005), SKIP_BUILD=1; R1 (gx10-a772.local); PORT (29579).
# X925-pinned (big.LITTLE: affinity is scheduling, not arithmetic);
# the device pinning is per-node (the R7c find): the pair rides 9b99
# mlx5_0 <-> a772 mlx5_1, at N=2 every post rides SUCC.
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
PORT=${PORT:-29579}
ANCHOR_NLL=${ANCHOR_NLL-787.731760}
BAND=${BAND:-0.005}
W0=${W0:-$HOME/Code/github.com/smgglrs-ai/tempura-nemo-tpc}
BIN="$W0/target/release/examples/nemo_gate"
SHARD0=${SHARD0:-/dev/shm/flash-r0.gguf}
SHARD1=${SHARD1:-/dev/shm/flash-r1.gguf}
CORPUS=$HOME/.cache/tempura/eval/wikitext-2-raw/wiki.test.raw
# WORK can be pinned (resumable reruns + a predictable artifact path);
# default is a fresh mktemp dir (the nano script's pattern).
if [ -n "${WORK:-}" ]; then
    mkdir -p "$WORK"
else
    WORK=$(mktemp -d /tmp/opencode/nemo-tp2-flash.XXXX)
fi

for f in "$SHARD0" "$CORPUS"; do
    [ -f "$f" ] || { echo "missing $f on THIS host (9b99)"; exit 1; }
done
ssh -o ConnectTimeout=8 "$R1" "[ -f '$SHARD1' ]" 2>/dev/null \
    || { echo "missing $SHARD1 on $R1"; exit 1; }

echo "== build (uverbs on both nodes)"
if [ -z "${SKIP_BUILD:-}" ]; then
    cd "$W0"
    cargo build -q --release -p tempura-engine --features uverbs --example nemo_gate \
        || cargo build --release -p tempura-engine --features uverbs --example nemo_gate 2>&1 | tail -5
    ssh "$R1" "cd '$W0' && RUSTUP_TOOLCHAIN=nightly-2027-01-01 cargo build -q --release -p tempura-engine --features uverbs --example nemo_gate" \
        || { echo "BUILD FAILED on $R1"; exit 1; }
fi

PPL_ENV="TEMPURA_PPL_CTX=$CTX TEMPURA_PPL_CHUNKS=$CHUNKS"
# THE DEVICE PINNING IS PER-NODE (the fabric map): the 9b99<->a772 pair
# rides 9b99's mlx5_0 <-> a772's mlx5_1 (10.12.0.0/31). At N=2 every
# post rides the SUCC link (`fwd = single || dst == succ`), so each
# node's SUCC must name ITS peer-facing port.
WIRE_ENV_R0="TEMPURA_RING_SUCC_DEV=mlx5_0 TEMPURA_RING_PRED_DEV=mlx5_0"
WIRE_ENV_R1="TEMPURA_RING_SUCC_DEV=mlx5_1 TEMPURA_RING_PRED_DEV=mlx5_1"

echo "== composed FLASH TP=2 across the fabric (ctx $CTX x $CHUNKS)"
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
if [ -n "${ANCHOR_NLL:-}" ]; then
    # the arch-class band: the composed aarch64 nll vs the R7a x86 mono
    # anchor (the NANO precedent: x86 +0.023% vs aarch64; the composed
    # arm adds nothing but 2x widths — a composition bug blows far
    # outside BAND).
    within=$(awk -v n="$N0" -v a="$ANCHOR_NLL" -v b="$BAND" \
        'BEGIN { d = (n - a) / a; print (d <= b && d >= -b) ? 1 : 0 }')
    delta=$(awk -v n="$N0" -v a="$ANCHOR_NLL" 'BEGIN { printf "%+.4f%%", (n - a) / a * 100 }')
    echo "anchor: nll $ANCHOR_NLL (x86 mono) — delta $delta, band ±$(awk -v b="$BAND" 'BEGIN{printf "%.3f%%", b*100}')"
    [ "$within" = 1 ] || { echo "NLL OUTSIDE THE ARCH-CLASS BAND vs anchor $ANCHOR_NLL"; ok=0; }
fi
if [ "$ok" = 1 ]; then
    echo "NEMO-TP2-FLASH PASS (ctx ${CTX}x${CHUNKS}: ranks bit-identical$( [ -n "${ANCHOR_NLL:-}" ] && echo " + nll within the arch-class band" ))"
else
    echo "NEMO-TP2-FLASH FAIL"; exit 1
fi
