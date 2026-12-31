#!/usr/bin/env bash
# GPU PHASE ROUND 2 (round 33) — THE COMPOSED 35B ACROSS THREE GB10 GPUs:
# TP attention + EP experts, world 3, over the fabric, per-rank shards in
# DEVICE memory, every projection GEMM on the node's GPU, the collectives
# over COMPOSITE wire buffers (TEMPURA_WIRE_COMPOSITE=1).
#
# BIT-EXACT vs the SINGLE-GB10-GPU reference (mono-GPU is the reference,
# NOT mono-CPU — the SASS-numerics class stays inside the arm): both arms
# run the same GEMM classes via the class-pinning bisect envs (see
# forward_qwen4_ep_tp_on_gpu's doc): per-expert-bridge MoE, CPU QSA
# attention, no device-resident decode stack.
#
# Runs ON 9b99 (rank 0 + coordinator + the mono arm); rank 1 on a772,
# rank 2 on d33b over ssh. X925-pinned CPU legs. The one-instance GPU
# rule is checked on every node.
#
# Env: TOK (16) / TOK64=1 / DEC (8) / SEG (262144) / SLOTS (16) /
#      SKIP_BUILD=1 / MONO_FP=<hex> / BENCH=3 (per-arm prefill medians) /
#      NO_COMPOSITE=1 bisect the wire back to plain host buffers.
# STANDING BAN: no DeepSeek anywhere in this gate.
set -euo pipefail
# aarch64 exception (#58, org #9 option b): repo pin is stable 1.101.0;
# aarch64's NEON gates need the nightly — env wins over rust-toolchain.toml.
if [ "$(uname -m)" = "aarch64" ]; then export RUSTUP_TOOLCHAIN=nightly-2026-04-03; fi
PIN=${PIN:-taskset -c 5-9,15-19}
N=${N:-3}
TOK=${TOK:-16}
if [ -n "${TOK64:-}" ]; then TOK=64; fi
DEC=${DEC:-8}
SEG=${SEG:-262144}
SLOTS=${SLOTS:-16}
BENCH=${BENCH:-3}
R1=${R1:-gx10-a772.local}
R2=${R2:-gx10-d33b.local}
COORD_IP=${COORD_IP:-192.168.1.91}
PORT=${PORT:-29541}
# W overridable (round 34: the tp-m16 worktrees carry the F32 dequant
# cache; the default stays the round-33 tp-gpu worktree).
W=${W:-$HOME/Code/github.com/smgglrs-ai/tempura-tp-gpu}
BIN="$W/target/release/examples/ep_gate"
M=~/models/qwen4
SPLIT=${MODEL:-$M/model.gguf}
WORK=$(mktemp -d /tmp/opencode/gpu-fabric3.XXXX)

# The class-pinning bisect envs: BOTH arms share the per-expert-bridge
# MoE + CPU QSA attention + bridged m=1 decode (the mono reference must
# not diverge into the res-stack/grouped classes the composed arm cannot
# reach). See forward_qwen4_ep_tp_on_gpu's doc for the contract.
CLASS_ENV="TEMPURA_NO_Q4_RES=1 TEMPURA_NO_Q4_QSA_PREFILL=1 TEMPURA_NO_Q4_MOE_PF_FULL_PREFILL=1 TEMPURA_NO_Q4_MOE_GROUPED=1"
if [ -n "${NO_COMPOSITE:-}" ]; then
    WIRE_ENV=""
else
    WIRE_ENV="TEMPURA_WIRE_COMPOSITE=1"
fi
# ROUND 34: the zero-copy a2a send path is the DEFAULT; ZCPOFF=1 bisects
# to the copy arm (the A/B wall-time + copy-inventory measurement).
if [ -n "${ZCPOFF:-}" ]; then
    WIRE_ENV="$WIRE_ENV TEMPURA_NO_ZCP_A2A=1"
fi
# Panic backtraces passthrough (the shard-geometry hunt).
if [ -n "${RUST_BACKTRACE:-}" ]; then
    WIRE_ENV="$WIRE_ENV RUST_BACKTRACE=$RUST_BACKTRACE"
    CLASS_ENV="$CLASS_ENV RUST_BACKTRACE=$RUST_BACKTRACE"
fi

check_gpu_free() {
    local host=$1
    local busy
    if [ "$host" = localhost ]; then
        busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
    else
        busy=$(ssh -o ConnectTimeout=8 "$host" "nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l" 2>/dev/null || echo "?")
    fi
    [ "$busy" = "0" ] || { echo "GPU on $host has $busy compute processes — standing one-instance rule"; exit 1; }
}
check_gpu_free localhost
check_gpu_free "$R1"
check_gpu_free "$R2"

for r in 0 1 2; do
    [ -f "$M/eptp/shard$r.gguf" ] || { echo "missing composed shard$r on THIS host"; exit 1; }
done
ssh "$R1" "[ -f ~/models/qwen4/eptp/shard1.gguf ]" 2>/dev/null || { echo "missing composed shard1 on $R1"; exit 1; }
ssh "$R2" "[ -f ~/models/qwen4/eptp/shard2.gguf ]" 2>/dev/null || { echo "missing composed shard2 on $R2"; exit 1; }
[ -f "$SPLIT" ] || { echo "missing the full model on this host ($SPLIT)"; exit 1; }

echo "== build (uverbs,cutile on all three)"
if [ -z "${SKIP_BUILD:-}" ]; then
    cd "$W"
    cargo build -q --release -p tempura-engine --features uverbs,cutile --example ep_gate \
        || cargo build --release -p tempura-engine --features uverbs,cutile --example ep_gate 2>&1 | tail -5
    for h in "$R1" "$R2"; do
        ssh "$h" "cd \"$W\" && RUSTUP_TOOLCHAIN=nightly-2026-04-03 cargo build -q --release -p tempura-engine --features uverbs,cutile --example ep_gate" \
            || { echo "BUILD FAILED on $h"; exit 1; }
    done
fi

echo "== mono-GPU arm (9b99, the reference — the SASS class stays inside)"
# ENV AUDIT: both arms run under the SAME explicitly-constructed
# CLASS_ENV (the class-pinning bisects are the GATE'S DESIGN, not debug
# residue — see forward_qwen4_ep_tp_on_gpu's doc; a mono with the fast
# arms ON would be a DIFFERENT numerics class than the composed arm and
# the fingerprint comparison would be vacuous). The active TEMPURA_* env
# is echoed into every arm's log so contamination is auditable
# post-hoc (the 2026-12-22c TOK=64 incident: a wedged mono burned 5.5 h
# on the m>16 per-call host-dequant bridge fallback — the pins were
# deliberate, the m=64 bridge pathology was the wedge; TOK=64 is the
# recorded blocked leg).
echo "ENV: $(env | grep -E "^TEMPURA_" | sort | tr "\n" " ")" > "$WORK/env-mono.txt"
if [ -z "${MONO_FP:-}" ]; then
    env $CLASS_ENV $PIN "$BIN" mono --gpu --model "$SPLIT" --tokens "$TOK" --decode "$DEC" \
        --bench "$BENCH" > "$WORK/mono.log" 2>&1
    grep -E "EP-GATE (MONO|VmHWM|DECODE-MONO|BENCH)" "$WORK/mono.log" || true
    MONO_FP=$(grep -oE "fp=[0-9a-f]+" "$WORK/mono.log" | head -1 | cut -d= -f2)
    MONO_CHAIN=$(grep -oE "tok=[0-9]+" "$WORK/mono.log" | tr '\n' ' ')
else
    MONO_CHAIN=""
fi
echo "mono-GPU fp: $MONO_FP  chain: ${MONO_CHAIN:-<recorded>}"

echo "== composed GPU EP+TP=$N across the fabric"
echo "ENV: $(env | grep -E "^TEMPURA_" | sort | tr "\n" " ")" > "$WORK/env-ranks.txt"
"$BIN" coord --world "$N" --port "$PORT" > "$WORK/coord.log" 2>&1 &
COORD_PID=$!
sleep 1
pids=()
cleanup() {
    kill "$COORD_PID" 2>/dev/null || true
    ssh "$R1" "pkill -x ep_gate" 2>/dev/null || true
    ssh "$R2" "pkill -x ep_gate" 2>/dev/null || true
}
trap cleanup EXIT
run_rank() { # rank host coord model log
    local r=$1 host=$2 coord=$3 model=$4 log=$5
    if [ "$host" = localhost ]; then
        env $CLASS_ENV $WIRE_ENV TEMPURA_RING_SUCC_DEV=mlx5_0 TEMPURA_RING_PRED_DEV=mlx5_1 \
            $PIN "$BIN" rank --gpu --tp --rank "$r" --world "$N" --coord "$coord" --model "$model" \
            --tokens "$TOK" --decode "$DEC" --seg-bytes "$SEG" --slots "$SLOTS" --bench "$BENCH" \
            > "$log" 2>&1 &
        pids+=($!)
    else
        ssh "$host" "cd \"$W\" && export $CLASS_ENV $WIRE_ENV TEMPURA_RING_SUCC_DEV=mlx5_0 TEMPURA_RING_PRED_DEV=mlx5_1 && $PIN \"$BIN\" rank --gpu --tp --rank $r --world $N --coord $coord --model \"$model\" --tokens $TOK --decode $DEC --seg-bytes $SEG --slots $SLOTS --bench $BENCH" > "$log" 2>&1 &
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
# ROUND 34 — the send-path copy inventory per rank (zcp vs copy frames)
grep -hE "A2A_ZCP" "$WORK"/rank-*.log | sort || true
for r in 0 1 2; do
    echo "--- rank $r tail ---"; tail -4 "$WORK/rank-$r.log" || true
done
ok=1
for r in 0 1 2; do
    fp=$(grep -oE "fp=[0-9a-f]+" "$WORK/rank-$r.log" | head -1 | cut -d= -f2)
    echo "rank $r fp: $fp"
    [ "$fp" = "$MONO_FP" ] || { echo "RANK $r FINGERPRINT MISMATCH (mono $MONO_FP)"; ok=0; }
done
chains() { grep -oE "tok=[0-9]+" "$1" | tr '\n' ' '; }
CH=$(chains "$WORK/rank-0.log")
echo "chain rank0: $CH"
for r in 1 2; do
    [ "$CH" = "$(chains "$WORK/rank-$r.log")" ] || { echo "RANK $r GREEDY CHAIN MISMATCH"; ok=0; }
done
if [ -n "${MONO_CHAIN:-}" ] && [ "$MONO_CHAIN" != "$CH" ]; then
    echo "MONO-GPU-vs-COMPOSED GREEDY CHAIN MISMATCH"; ok=0
fi
[ "$fail" = 0 ] || { echo "a rank process FAILED"; ok=0; }
# ROUND 33 blocker fix — THE ENGAGEMENT ASSERTION: with the composite on,
# EVERY rank must show live composite dev ptrs in its log (the silent
# CPU-only degradation hole closed structurally).
if [ -z "${NO_COMPOSITE:-}" ]; then
    for r in 0 1 2; do
        if grep -q "COMPOSITE_ENGAGED rank=$r " "$WORK/rank-$r.log"; then
            grep "COMPOSITE_ENGAGED rank=$r " "$WORK/rank-$r.log" | head -1
        else
            echo "RANK $r COMPOSITE NOT ENGAGED (no COMPOSITE_ENGAGED line) — silent degradation is a gate failure"
            ok=0
        fi
    done
fi
if [ "$ok" = 1 ]; then
    echo "GPU-EP+TP-FABRIC3 PASS (bit-exact vs mono-GPU, greedy parity)"
else
    echo "GPU-EP+TP-FABRIC3 FAIL"; exit 1
fi
