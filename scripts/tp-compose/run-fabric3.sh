#!/usr/bin/env bash
# ROUND 30 — THE COMPOSED TP+EP FABRIC GATE: Qwen4-35B-A3B (UD-Q4_K_M)
# across the three GB10s with attention TP-windowed (q|gate/k/v channel
# windows, per-rank KV, the attn_out copy-gather),
# embedding/lm_head/PLE row-sharded, AND the experts EP-placed over the
# SAME world — BIT-EXACT vs the monolithic forward (mono is the
# reference: every sharded site is a column/row slice and every
# exchange is a copy).
#
# Runs ON 9b99 (rank 0 + coordinator + the mono arm); rank 1 on a772,
# rank 2 on d33b over ssh. Weights: node r carries ONLY its COMPOSED
# shard (q4_shard_export --tp) — the per-rank memory-split evidence.
#
# Device pins + ring order as round 29 (see ../tp-ep/run-fabric3.sh).
# Env: TOK (16) / DEC (8) / SEG (262144) / SLOTS (16) / SKIP_BUILD=1 /
#      MONO_FP=<hex> reuse a recorded mono fingerprint / TOK64=1 the
#      64-token arm.
# STANDING BAN: no DeepSeek anywhere in this gate.
set -euo pipefail
# aarch64 exception (#58, org #9 option b): repo pin is stable 1.101.0;
# aarch64's NEON gates need the nightly — env wins over rust-toolchain.toml.
if [ "$(uname -m)" = "aarch64" ]; then export RUSTUP_TOOLCHAIN=nightly-2026-04-03; fi
# big.LITTLE (verified on all three GB10s, 2026-12-11): X925 perf cores
# = CPUs 5-9,15-19 (3.9 GHz); A725 = 0-4,10-14 (2.808 GHz). The engine
# processes pin to the perf set (affinity changes scheduling, not
# arithmetic — fingerprints unchanged; the pinned-vs-unpinned floor-lift
# is in docs/status round 30).
PIN=${PIN:-taskset -c 5-9,15-19}
N=${N:-3}
TOK=${TOK:-16}
if [ -n "${TOK64:-}" ]; then TOK=64; fi
DEC=${DEC:-8}
SEG=${SEG:-262144}
SLOTS=${SLOTS:-16}
R1=${R1:-gx10-a772.local}
R2=${R2:-gx10-d33b.local}
COORD_IP=${COORD_IP:-192.168.1.91}
PORT=${PORT:-29537}
W=~/Code/github.com/smgglrs-ai/tempura-tp-ep
BIN="$W/target/release/examples/ep_gate"
M=~/models/qwen4
# MONO arm: the merged full file (mmap-typed; proven bit-identical to
# the canonical split by q4_shard_export --compare, round 29).
SPLIT=${MODEL:-$M/model.gguf}
WORK=$(mktemp -d /tmp/opencode/epc-fabric3.XXXX)

for r in 0 1 2; do
    [ -f "$M/eptp/shard$r.gguf" ] || { echo "missing composed shard$r on THIS host"; exit 1; }
done
ssh $R1 "[ -f ~/models/qwen4/eptp/shard1.gguf ]" 2>/dev/null || { echo "missing composed shard1 on $R1"; exit 1; }
ssh $R2 "[ -f ~/models/qwen4/eptp/shard2.gguf ]" 2>/dev/null || { echo "missing composed shard2 on $R2"; exit 1; }
[ -f "$SPLIT" ] || { echo "missing the full model on this host ($SPLIT)"; exit 1; }

echo "== build"
if [ -z "${SKIP_BUILD:-}" ]; then
    cargo build -q --release -p tempura-engine --features uverbs --example ep_gate 2>/dev/null \
        || cargo build --release -p tempura-engine --features uverbs --example ep_gate 2>&1 | tail -3
    ssh $R1 "cd \"$W\" && RUSTUP_TOOLCHAIN=nightly-2026-04-03 cargo build -q --release -p tempura-engine --features uverbs --example ep_gate" 2>&1 | grep -viE "warning|^$" | tail -2 || true
    ssh $R2 "cd \"$W\" && RUSTUP_TOOLCHAIN=nightly-2026-04-03 cargo build -q --release -p tempura-engine --features uverbs --example ep_gate" 2>&1 | grep -viE "warning|^$" | tail -2 || true
fi

echo "== mono arm (9b99, the reference)"
if [ -z "${MONO_FP:-}" ]; then
    $PIN "$BIN" mono --model "$SPLIT" --tokens "$TOK" --decode "$DEC" > "$WORK/mono.log" 2>&1
    grep -E "EP-GATE (MONO|VmHWM|DECODE-MONO)" "$WORK/mono.log" || true
    MONO_FP=$(grep -oE "fp=[0-9a-f]+" "$WORK/mono.log" | head -1 | cut -d= -f2)
    MONO_CHAIN=$(grep -oE "tok=[0-9]+" "$WORK/mono.log" | tr '\n' ' ')
else
    MONO_CHAIN=""
fi
echo "mono fp: $MONO_FP  chain: ${MONO_CHAIN:-<recorded>}"

echo "== composed EP+TP=$N across the fabric"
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
            $dbg $PIN "$BIN" rank --tp --rank "$r" --world "$N" --coord "$coord" --model "$model" \
            --tokens "$TOK" --decode "$DEC" --seg-bytes "$SEG" --slots "$SLOTS" > "$log" 2>&1 &
        pids+=($!)
    else
        ssh "$host" "cd \"$W\" && export TEMPURA_RING_SUCC_DEV=mlx5_0 TEMPURA_RING_PRED_DEV=mlx5_1$dbg && $PIN \"$BIN\" rank --tp --rank $r --world $N --coord $coord --model \"$model\" --tokens $TOK --decode $DEC --seg-bytes $SEG --slots $SLOTS" > "$log" 2>&1 &
        pids+=($!)
    fi
}
run_rank 0 localhost "127.0.0.1:$PORT" "$M/eptp/shard0.gguf" "$WORK/rank-0.log"
run_rank 1 "$R1" "$COORD_IP:$PORT" "$M/eptp/shard1.gguf" "$WORK/rank-1.log"
run_rank 2 "$R2" "$COORD_IP:$PORT" "$M/eptp/shard2.gguf" "$WORK/rank-2.log"
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done

echo "================ RESULTS ================="
grep -hE "EP-GATE (RANK|WIRE|VmHWM|BENCH|model:)|composed rank" "$WORK"/rank-*.log | sort || true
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
    echo "MONO-vs-COMPOSED GREEDY CHAIN MISMATCH"; ok=0
fi
[ "$fail" = 0 ] || { echo "a rank process FAILED"; ok=0; }
if [ "$ok" = 1 ]; then
    echo "EP+TP-FABRIC3 PASS (bit-exact vs mono, greedy parity)"
else
    echo "EP+TP-FABRIC3 FAIL"; exit 1
fi
