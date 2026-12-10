#!/usr/bin/env bash
# ignition hunt phase 5: the pre-fix/post-fix A/B under identical churn.
# (1) preserve the PRE-FIX binary; run 2x 32-chunk pairs under churn on
#     it (the rate baseline on this harness);
# (2) rebuild with the bar.sync reduce fix;
# (3) bit-identity gate: a quiet 2-chunk fixed run must reproduce the
#     recorded clean ref logprobs EXACTLY (same math, barrier-only
#     change), and bench-probe-q6k-batch must hold its gates;
# (4) 6x 32-chunk pairs under churn on the FIXED binary -- ZERO
#     ignitions is the determinism gate (384 chunk-sessions sampled).
set -uo pipefail
WT=/home/fdupont/Code/github.com/smgglrs-ai/tempura-ignition
RD=$WT/ppl-gate-runs/q4ppl/hunt5
BIN=$WT/target/release/bench-perplexity
PRE_BIN=$WT/target/release/bench-perplexity.prefix
CHURN_BIN=$WT/target/release/examples/vram_churn
MODEL=/data/qwen4/model.gguf
CORPUS=$HOME/.cache/tempura/eval/wikitext-2-raw/wiki.test.raw
REFLP=$WT/ppl-gate-runs/q4ppl/hunt2/ref.lp.txt
STOP=/tmp/opencode/ignition-churn-stop
cd "$WT" || exit 1
mkdir -p "$RD"

start_churn() {
    rm -f "$STOP"
    CHURN_SECS=43200 CHURN_MAX_MB=2048 nice -n 19 "$CHURN_BIN" > "$RD/churn.log" 2>&1 &
    echo $! > "$RD/churn.pid"
    sleep 2
    pgrep -F "$RD/churn.pid" >/dev/null || { echo "FATAL: churn did not start"; exit 1; }
}
stop_churn() { touch "$STOP"; sleep 3; kill $(cat "$RD/churn.pid" 2>/dev/null) 2>/dev/null; rm -f "$STOP"; }

pair_run() { # $1=bin $2=tag  $3..=env
    local bin=$1 tag=$2; shift 2
    for s in a b; do
        env TEMPURA_PPL_CHUNKS=32 TEMPURA_NO_LLAMA=1 \
            TEMPURA_PPL_DUMP_LOGPROBS="$RD/$tag$s.lp.txt" \
            "$@" "$bin" "$MODEL" "$CORPUS" > "$RD/$tag$s.log" 2>&1
        grep -q "oxide-gemv-q4k: loaded sm_120 v4 PTX" "$RD/$tag$s.log" \
            || echo "  WARNING: $tag$s arm ran without the sm120 q4k module (INVALID)"
    done
    python3 - "$RD/$tag" <<'PYEOF'
import sys
def lp(p): return [float(x) for x in open(p).read().split()]
a=lp(sys.argv[1]+"a.lp.txt"); b=lp(sys.argv[1]+"b.lp.txt")
d=[(i,x,y) for i,(x,y) in enumerate(zip(a,b)) if x!=y]
ch=sorted({i//255+1 for i,_,_ in d})
print(f"{len(d)}|{','.join(map(str,ch))}|{(d[0][2]-d[0][1]):+.6f}|{d[0][0]%255 if d else 0}")
PYEOF
}

N_PAIRS=${N_PAIRS:-6}

echo "=== phase5: preserving pre-fix binary $(date) ==="
[ -f "$PRE_BIN" ] || cp "$BIN" "$PRE_BIN"
echo "prefix sha: $(sha256sum "$PRE_BIN" | cut -c1-16)  current: $(sha256sum "$BIN" | cut -c1-16)"

echo "=== phase5: pre-fix churn pairs (rate baseline) $(date) ==="
start_churn
for p in 1 2; do
    R=$(pair_run "$PRE_BIN" "pre$p")
    echo "PRE-FIX pair pre$p: n/chunks/dlp/pos = $R"
done
stop_churn

echo "=== phase5: rebuild with the fix $(date) ==="
rm -f target/release/build/tempura-kernels-*/out/oxide_*.ptx
cargo clean -p tempura-kernels 2>/dev/null
cargo build --manifest-path tools/bench-gpu/Cargo.toml --release \
    --bin bench-perplexity --bin bench-probe-q6k-batch || { echo "BUILD FAILED"; exit 1; }
echo "fixed sha: $(sha256sum "$BIN" | cut -c1-16)"

echo "=== phase5: bit-identity gate (quiet 2-chunk run vs recorded ref) $(date) ==="
env TEMPURA_PPL_CHUNKS=2 TEMPURA_PPL_OFFSET=17 TEMPURA_NO_LLAMA=1 \
    TEMPURA_PPL_DUMP_LOGPROBS="$RD/fixbit.lp.txt" \
    "$BIN" "$MODEL" "$CORPUS" > "$RD/fixbit.log" 2>&1
python3 - "$REFLP" "$RD/fixbit.lp.txt" <<'PYEOF'
import sys
def lp(p): return [float(x) for x in open(p).read().split()]
a=lp(sys.argv[1]); b=lp(sys.argv[2])
d=[(i,x,y) for i,(x,y) in enumerate(zip(a,b)) if x!=y]
print(f"BIT-IDENTITY vs pre-fix clean ref: diffs={len(d)}", "PASS" if not d else f"FAIL first={d[0]}")
PYEOF
target/release/bench-probe-q6k-batch > "$RD/probe-q6k.log" 2>&1
echo "probe-q6k-batch rc=$? (gate output tail):"; tail -5 "$RD/probe-q6k.log"

echo "=== phase5: post-fix churn pairs x$N_PAIRS (determinism gate) $(date) ==="
start_churn
ignited=0
for p in $(seq 1 "$N_PAIRS"); do
    R=$(pair_run "$BIN" "post$p")
    echo "POST-FIX pair post$p: n/chunks/dlp/pos = $R"
    [ "${R%%|*}" != "0" ] && { ignited=$((ignited+1)); echo "  IGNITED post$p"; }
done
stop_churn
echo "=== phase5 done: $ignited/$N_PAIRS post-fix pairs ignited $(date) ==="
