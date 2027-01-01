#!/usr/bin/env bash
# EP round 29 — THE BIG ONE: EP=3 on Qwen4-35B-A3B (UD-Q4_K_M) across the
# three GB10s over the verbs fabric, BIT-EXACT vs the monolithic forward
# (mono IS the order-faithful reference here: the ordered combine is
# mono's exact add sequence).
#
# Runs ON 9b99 (rank 0 + coordinator + the mono arm); rank 1 on a772,
# rank 2 on d33b over ssh. Weights: node r carries ONLY its exported
# expert shard (q4_shard_export) — the per-rank memory-split evidence;
# the mono arm on 9b99 loads the full split model (RAM-merged).
#
# Ring order rank r -> succ (r+1)%3: 9b99 -> a772 -> d33b -> 9b99.
# Device pins (round 27's symmetric map, uverbs routes by dgid+sgid):
#   TEMPURA_RING_SUCC_DEV=mlx5_0 on every rank, PRED mlx5_1.
# The coord binds the management LAN (the fabric is p2p /31s).
#
# Env:
#   TOK   prompt tokens (default 16)     DEC  greedy steps (default 8)
#   SEG   a2a seg bytes (262144)         SLOTS stage slots (16)
#   SKIP_BUILD=1 reuse binaries          MONO_FP=<hex> reuse a recorded
#                                        mono fingerprint
# STANDING BAN (round 29, in docs/status): no DeepSeek anywhere here.
set -euo pipefail
# aarch64 exception (#58, org #9 option b): repo pin is stable 1.101.0;
# aarch64's NEON gates need the nightly — env wins over rust-toolchain.toml.
if [ "$(uname -m)" = "aarch64" ]; then export RUSTUP_TOOLCHAIN=nightly-2027-01-01; fi
N=${N:-3}
TOK=${TOK:-16}
DEC=${DEC:-8}
SEG=${SEG:-262144}
SLOTS=${SLOTS:-16}
R1=${R1:-gx10-a772.local}
R2=${R2:-gx10-d33b.local}
COORD_IP=${COORD_IP:-192.168.1.91}
PORT=${PORT:-29533}
W=~/Code/github.com/smgglrs-ai/tempura-tp-ep
BIN="$W/target/release/examples/ep_gate"
M=~/models/qwen4
# MONO-side full model — the MERGED single file (mmap-typed path; proven
# bit-identical to the canonical split by q4_shard_export --compare).
SPLIT=${MODEL:-$M/model.gguf}
WORK=$(mktemp -d /tmp/opencode/ep-fabric3.XXXX)

[ -f "$M/ep/shard0.gguf" ] || { echo "missing shard0 on 9b99"; exit 1; }
[ -f "$SPLIT" ] || { echo "missing the full model on 9b99 ($SPLIT)"; exit 1; }
ssh $R1 "[ -f ~/models/qwen4/ep/shard1.gguf ]" 2>/dev/null || { echo "missing shard1 on $R1"; exit 1; }
ssh $R2 "[ -f ~/models/qwen4/ep/shard2.gguf ]" 2>/dev/null || { echo "missing shard2 on $R2"; exit 1; }

echo "== build"
if [ -z "${SKIP_BUILD:-}" ]; then
    cargo build -q --release -p tempura-engine --features uverbs --example ep_gate 2>/dev/null || cargo build --release -p tempura-engine --features uverbs --example ep_gate 2>&1 | tail -3
    ssh $R1 "cd $W && RUSTUP_TOOLCHAIN=nightly-2027-01-01 cargo build -q --release -p tempura-engine --features uverbs --example ep_gate" 2>&1 | grep -viE "warning|^$" | tail -2 || true
    ssh $R2 "cd $W && RUSTUP_TOOLCHAIN=nightly-2027-01-01 cargo build -q --release -p tempura-engine --features uverbs --example ep_gate" 2>&1 | grep -viE "warning|^$" | tail -2 || true
fi

echo "== mono arm (9b99, full split — the reference)"
if [ -z "${MONO_FP:-}" ]; then
    "$BIN" mono --model "$SPLIT" --tokens "$TOK" --decode "$DEC" > "$WORK/mono.log" 2>&1
    grep -E "EP-GATE (MONO|VmHWM|DECODE-MONO)" "$WORK/mono.log" || true
    MONO_FP=$(grep -oE "fp=[0-9a-f]+" "$WORK/mono.log" | head -1 | cut -d= -f2)
    MONO_CHAIN=$(grep -oE "tok=[0-9]+" "$WORK/mono.log" | tr '\n' ' ')
else
    MONO_FP="${MONO_FP}"; MONO_CHAIN=""
fi
echo "mono fp: $MONO_FP  chain: ${MONO_CHAIN:-<recorded>}"

echo "== EP=3 across the fabric"
"$BIN" coord --world "$N" --port "$PORT" > "$WORK/coord.log" 2>&1 &
COORD_PID=$!
sleep 1
pids=()
cleanup() {
    kill "$COORD_PID" 2>/dev/null || true
    ssh $R1 "pkill -x ep_gate" 2>/dev/null || true
    ssh $R2 "pkill -x ep_gate" 2>/dev/null || true
}
trap cleanup EXIT
run_rank() { # rank host coord model log
    local r=$1 host=$2 coord=$3 model=$4 log=$5
    local dbg=""
    if [ -n "${TEMPURA_A2A_DBG:-}" ]; then dbg=" TEMPURA_A2A_DBG=1"; fi
    if [ "$host" = localhost ]; then
        env TEMPURA_RING_SUCC_DEV=mlx5_0 TEMPURA_RING_PRED_DEV=mlx5_1 \
            $dbg "$BIN" rank --rank "$r" --world "$N" --coord "$coord" --model "$model" \
            --tokens "$TOK" --decode "$DEC" --seg-bytes "$SEG" --slots "$SLOTS" > "$log" 2>&1 &
        pids+=($!)
    else
        ssh "$host" "cd \"$W\" && export TEMPURA_RING_SUCC_DEV=mlx5_0 TEMPURA_RING_PRED_DEV=mlx5_1$dbg && \"$BIN\" rank --rank $r --world $N --coord $coord --model \"$model\" --tokens $TOK --decode $DEC --seg-bytes $SEG --slots $SLOTS" > "$log" 2>&1 &
        pids+=($!)
    fi
}
run_rank 0 localhost "127.0.0.1:$PORT" "$M/ep/shard0.gguf" "$WORK/rank-0.log"
run_rank 1 "$R1" "$COORD_IP:$PORT" "$M/ep/shard1.gguf" "$WORK/rank-1.log"
run_rank 2 "$R2" "$COORD_IP:$PORT" "$M/ep/shard2.gguf" "$WORK/rank-2.log"
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done

echo "================ RESULTS ================="
grep -hE "EP-GATE (RANK|WIRE|VmHWM|BENCH|model:)" "$WORK"/rank-*.log | sort || true
for r in 0 1 2; do
    echo "--- rank $r tail ---"; tail -4 "$WORK/rank-$r.log" || true
done
ok=1
for r in 0 1 2; do
    fp=$(grep -oE "fp=[0-9a-f]+" "$WORK/rank-$r.log" | head -1 | cut -d= -f2)
    echo "rank $r fp: $fp"
    [ "$fp" = "$MONO_FP" ] || { echo "RANK $r FINGERPRINT MISMATCH"; ok=0; }
done
chains() { grep -oE "tok=[0-9]+" "$1" | tr '\n' ' '; }
CH=$(chains "$WORK/rank-0.log")
echo "chain rank0: $CH"
for r in 1 2; do
    [ "$CH" = "$(chains "$WORK/rank-$r.log")" ] || { echo "RANK $r GREEDY CHAIN MISMATCH"; ok=0; }
done
if [ -n "${MONO_CHAIN:-}" ] && [ "$MONO_CHAIN" != "$CH" ]; then
    echo "MONO-vs-EP GREEDY CHAIN MISMATCH"; ok=0
fi
[ "$fail" = 0 ] || { echo "a rank process FAILED"; ok=0; }
if [ "$ok" = 1 ]; then
    echo "EP-FABRIC3 PASS (bit-exact vs mono, greedy parity)"
else
    echo "EP-FABRIC3 FAIL"; exit 1
fi
