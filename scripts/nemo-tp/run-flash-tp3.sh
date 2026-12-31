#!/usr/bin/env bash
# R8 (#50): the composed-TP FLASH GGUF-class gate at TP=3 across the
# FULL TRIANGLE (9b99 + a772 + d33b) — the RAM-RESIDENT path per the
# R7d swap finding (72.4 GiB naive + the replication price ~ +6% =
# ~76.8 GiB/rank vs ~123 GB usable — the first Flash class that fits
# WITHOUT swap assistance), riding the TP=3-proven composed machinery.
# Criterion 1's mono reinterpretation stands (rung plan §2.2): NO
# mono-GPU/CPU-GB10 Flash arm exists — the NANO carried the machinery's
# bit-exact bar at TP=3 (run-nano-tp3.sh); the Flash anchors EXTERNALLY
# + cross-arch + cross-world:
#   (a) rank0/rank1/rank2 NEMO-PPL bits BIT-IDENTICAL (fail-closed);
#   (b) the nll vs the R7a x86 mono anchor (787.731760) within the
#       arch-class band (default ±0.5% — the R7d composed TP=2 measured
#       -0.40%; a composition bug blows far outside this class);
#   (c) VmHWM per rank vs the ~123-GB budget (the RAM-residency claim);
#   (d) the a2a posted bytes per rank (the R7d TP=2 was 5.93 GB/rank at
#       512x4 — the dense-table gather scales with world).
#
# The shards are STAGED RAM-RESIDENT: /dev/shm remounted (118G on
# 9b99+a772, 82G on d33b) + the swappiness sysctl pair applied (the
# R7d OOM find, org law) BEFORE the run. d33b streams fishtank->d33b
# DIRECTLY (never touching its 97%-full disk).
#
# Env: CTX (512) / CHUNKS (4) — the ctx=2560 x1 indexer arm is
#      CTX=2560 CHUNKS=1 with ANCHOR_NLL= (no 2560 Flash anchor exists;
#      rank-agreement + the wall only). ANCHOR_NLL (787.731760),
#      BAND (0.005), SKIP_BUILD=1, STAGE=1, R1/R2, PORT (29584), WORK.
# X925-pinned; the uniform ring pin at N=3 (succ mlx5_0 / pred mlx5_1
# on every node — the #53 pair map; see run-nano-tp3.sh's header).
# The active TEMPURA_*/NEMO_* env is echoed into every log.
set -euo pipefail
PIN=${PIN:-taskset -c 5-9,15-19}
CTX=${CTX:-512}
CHUNKS=${CHUNKS:-4}
R1=${R1:-gx10-a772.local}
R2=${R2:-gx10-d33b.local}
FISHTANK=${FISHTANK:-fishtank.home.local}
COORD_IP=${COORD_IP:-192.168.1.91}
PORT=${PORT:-29584}
ANCHOR_NLL=${ANCHOR_NLL-787.731760}
BAND=${BAND:-0.005}
W0=${W0:-$HOME/Code/github.com/smgglrs-ai/tempura-nemo-tp3}
BIN="$W0/target/release/examples/nemo_gate"
SHARD0=${SHARD0:-/dev/shm/flash3-r0.gguf}
SHARD1=${SHARD1:-/dev/shm/flash3-r1.gguf}
SHARD2=${SHARD2:-/dev/shm/flash3-r2.gguf}
CORPUS=$HOME/.cache/tempura/eval/wikitext-2-raw/wiki.test.raw
if [ -n "${WORK:-}" ]; then
    mkdir -p "$WORK"
else
    WORK=$(mktemp -d /tmp/opencode/nemo-tp3-flash.XXXX)
fi

for f in "$SHARD0" "$CORPUS"; do
    [ -f "$f" ] || { echo "missing $f on THIS host (9b99)"; exit 1; }
done
for pair in "$R1:$SHARD1" "$R2:$SHARD2"; do
    host=${pair%%:*}; shard=${pair##*:}
    ssh -o ConnectTimeout=8 "$host" "[ -f '$shard' ]" 2>/dev/null \
        || { echo "missing $shard on $host"; exit 1; }
done
# The corpus must exist + md5-match on every node (r8-provision.sh owns
# the shipping; this gate refuses a wrong corpus fail-closed).
for host in "$R1" "$R2"; do
    ssh -o ConnectTimeout=8 "$host" "md5sum ~/.cache/tempura/eval/wikitext-2-raw/wiki.test.raw" 2>/dev/null \
        | grep -q 7c0137fc034ddbc56a296bce31b4f7fb \
        || { echo "corpus md5 MISMATCH on $host — run scripts/nemo-tp/r8-provision.sh"; exit 1; }
done

if [ -n "${STAGE:-}" ]; then
    echo "== staging the Flash TP=3 shards from fishtank (node-initiated pulls; /dev/shm = RAM)"
    rsync -a --inplace "$FISHTANK:/data/nemo-tp3/flash3-r0.gguf" "$SHARD0" &
    P1=$!
    ssh "$R1" "rsync -a --inplace '$FISHTANK:/data/nemo-tp3/flash3-r1.gguf' '$SHARD1'" &
    P2=$!
    ssh "$R2" "rsync -a --inplace '$FISHTANK:/data/nemo-tp3/flash3-r2.gguf' '$SHARD2'" &
    P3=$!
    wait $P1 $P2 $P3
    for pair in "local:$SHARD0" "$R1:$SHARD1" "$R2:$SHARD2"; do
        host=${pair%%:*}; shard=${pair##*:}
        want=$(ssh "$FISHTANK" "md5sum /data/nemo-tp3/$(basename $shard) | cut -d' ' -f1")
        if [ "$host" = local ]; then got=$(md5sum "$shard" | cut -d' ' -f1);
        else got=$(ssh "$host" "md5sum '$shard'" | cut -d' ' -f1); fi
        [ "$got" = "$want" ] || { echo "shard $shard md5 MISMATCH vs fishtank ($got != $want)"; exit 1; }
        echo "md5 OK: $shard"
    done
fi

echo "== build (uverbs on a772; ship to 9b99 + d33b)"
if [ -z "${SKIP_BUILD:-}" ]; then
    ssh "$R1" "cd '$W0' && taskset -c 0-4,10-14 cargo build -q --release -p tempura-engine --features uverbs --example nemo_gate" \
        || { echo "BUILD FAILED on $R1"; exit 1; }
    scp -q "$R1:$BIN" "$BIN" && chmod +x "$BIN"
    ssh "$R2" "mkdir -p '$(dirname '$BIN')'" && scp -q "$R1:$BIN" "$R2:$BIN" && ssh "$R2" "chmod +x '$BIN'"
fi

PPL_ENV="TEMPURA_PPL_CTX=$CTX TEMPURA_PPL_CHUNKS=$CHUNKS"
WIRE_ENV="TEMPURA_RING_SUCC_DEV=mlx5_0 TEMPURA_RING_PRED_DEV=mlx5_1"

echo "== composed FLASH TP=3 across the triangle (ctx $CTX x $CHUNKS)"
"$BIN" x "$CORPUS" tp-coord --world 3 --port "$PORT" > "$WORK/coord.log" 2>&1 &
COORD_PID=$!
cleanup() {
    kill "$COORD_PID" 2>/dev/null || true
    ssh "$R1" "pkill -x nemo_gate" 2>/dev/null || true
    ssh "$R2" "pkill -x nemo_gate" 2>/dev/null || true
}
trap cleanup EXIT
sleep 1

env $PPL_ENV $WIRE_ENV $PIN "$BIN" "$SHARD0" "$CORPUS" tp \
    --rank 0 --world 3 --coord "127.0.0.1:$PORT" > "$WORK/rank-0.log" 2>&1 &
P0=$!
ssh "$R1" "cd '$W0' && export $PPL_ENV $WIRE_ENV && $PIN '$BIN' '$SHARD1' '$CORPUS' tp --rank 1 --world 3 --coord '$COORD_IP:$PORT'" \
    > "$WORK/rank-1.log" 2>&1 &
P1=$!
ssh "$R2" "cd '$W0' && export $PPL_ENV $WIRE_ENV && $PIN '$BIN' '$SHARD2' '$CORPUS' tp --rank 2 --world 3 --coord '$COORD_IP:$PORT'" \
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
    grep -hE "NEMO-(TP-LOAD|TP-WIRE|TP-INPROC|PPL|ENV)" "$WORK/rank-$r.log" || true
    tail -2 "$WORK/rank-$r.log" || true
done
[ "$fail" = 0 ] || { echo "a rank process FAILED — see $WORK"; exit 1; }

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
if [ -n "${ANCHOR_NLL:-}" ]; then
    # the arch-class band: the composed aarch64 nll vs the R7a x86 mono
    # anchor. ANCHOR_NLL= (set-but-empty) SKIPS the band check — the
    # 2560 arm has no anchor (rank-agreement + the wall only; the
    # d3de73cb lesson: bash :- defeats the explicitly-empty override).
    within=$(awk -v n="$N0" -v a="$ANCHOR_NLL" -v b="$BAND" \
        'BEGIN { d = (n - a) / a; print (d <= b && d >= -b) ? 1 : 0 }')
    delta=$(awk -v n="$N0" -v a="$ANCHOR_NLL" 'BEGIN { printf "%+.4f%%", (n - a) / a * 100 }')
    echo "anchor: nll $ANCHOR_NLL (x86 mono) — delta $delta, band ±$(awk -v b="$BAND" 'BEGIN{printf "%.3f%%", b*100}')"
    [ "$within" = 1 ] || { echo "NLL OUTSIDE THE ARCH-CLASS BAND vs anchor $ANCHOR_NLL"; ok=0; }
fi
if [ "$ok" = 1 ]; then
    echo "NEMO-TP3-FLASH PASS (ctx ${CTX}x${CHUNKS}: 3/3 ranks bit-identical$( [ -n "${ANCHOR_NLL:-}" ] && echo " + nll within the arch-class band" ))"
else
    echo "NEMO-TP3-FLASH FAIL"; exit 1
fi
