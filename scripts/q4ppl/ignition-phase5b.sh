#!/usr/bin/env bash
# ignition hunt phase 5b (lean): pre/post-fix A/B under dual churn
# (vram_churn allocator/page churn + a nice-19 bench-kernels loop as a
# co-resident SM-scheduling perturbation), at the 2-chunk pair shape,
# plus one 32-chunk post-fix pair for the noise-band check.
set -uo pipefail
WT=/home/fdupont/Code/github.com/smgglrs-ai/tempura-ignition
RD=$WT/ppl-gate-runs/q4ppl/hunt5
BIN=$WT/target/release/bench-perplexity
PRE_BIN=$WT/target/release/bench-perplexity.prefix
CHURN_BIN=$WT/target/release/examples/vram_churn
BK=$WT/target/release/bench-kernels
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
    nice -n 19 bash -c "while [ ! -f $STOP ]; do $BK >/dev/null 2>&1; sleep 2; done" \
        > "$RD/bk.log" 2>&1 &
    echo $! > "$RD/bk.pid"
    sleep 2
    pgrep -F "$RD/churn.pid" >/dev/null || { echo "FATAL: churn did not start"; exit 1; }
}
stop_churn() { touch "$STOP"; sleep 3; kill $(cat "$RD/churn.pid" 2>/dev/null) $(cat "$RD/bk.pid" 2>/dev/null) 2>/dev/null; rm -f "$STOP"; }

cmp_lp() { # $1 file_a  $2 file_b
    python3 - "$1" "$2" <<'PYEOF'
import sys
def lp(p): return [float(x) for x in open(p).read().split()]
a=lp(sys.argv[1]); b=lp(sys.argv[2])
d=[(i,x,y) for i,(x,y) in enumerate(zip(a,b)) if x!=y]
ch=sorted({i//255+1 for i,_,_ in d})
print(f"{len(d)}|{','.join(map(str,ch))}|{(d[0][2]-d[0][1]):+.6f}|{d[0][0]%255 if d else 0}")
PYEOF
}
one() { # $1=bin $2=tag $3=chunks...
    local bin=$1 tag=$2 chunks=$3; shift 3
    env TEMPURA_PPL_CHUNKS=$chunks TEMPURA_NO_LLAMA=1 \
        TEMPURA_PPL_DUMP_LOGPROBS="$RD/$tag.lp.txt" \
        "$@" "$bin" "$MODEL" "$CORPUS" > "$RD/$tag.log" 2>&1
}
pair() { # $1=bin $2=tag $3=chunks...
    local bin=$1 tag=$2 chunks=$3; shift 3
    for s in a b; do one "$bin" "$tag$s" "$chunks" "$@"; done
    cmp_lp "$RD/${tag}a.lp.txt" "$RD/${tag}b.lp.txt"
}

# 0. wait for any straggler eval to finish (one at a time on the GPU)
while pgrep -f "bench-perplexity" >/dev/null; do sleep 30; done

echo "=== 5b-1: pre-fix 32-chunk pair analysis $(date) ==="
if [ -f "$RD/pre1b.lp.txt" ]; then
    echo "pre1 (32-chunk, pre-fix, vram churn): $(cmp_lp "$RD/pre1a.lp.txt" "$RD/pre1b.lp.txt")"
    echo "pre1a nll-count: $(tail -2 "$RD/pre1a.log" | head -1)"
fi

echo "=== 5b-2: pre-fix 2-chunk pairs x4 under dual churn $(date) ==="
start_churn
for p in 1 2 3 4; do
    echo "pre-fix pair $p (2-chunk): $(pair "$PRE_BIN" "pre2c$p" 2)"
done
stop_churn

echo "=== 5b-3: rebuild with the fix $(date) ==="
rm -f target/release/build/tempura-kernels-*/out/oxide_*.ptx
cargo clean -p tempura-kernels 2>/dev/null
cargo build --manifest-path tools/bench-gpu/Cargo.toml --release \
    --bin bench-perplexity --bin bench-probe-q6k-batch || { echo "BUILD FAILED"; exit 1; }
echo "fixed sha: $(sha256sum "$BIN" | cut -c1-16)"

echo "=== 5b-4: bit-identity gate (quiet 2-chunk vs pre-fix clean ref) $(date) ==="
one "$BIN" fixbit 2
R=$(cmp_lp "$REFLP" "$RD/fixbit.lp.txt")
echo "BIT-IDENTITY vs pre-fix clean ref: $R  ($([ "${R%%|*}" = "0" ] && echo PASS || echo PAY-ATTENTION))"
target/release/bench-probe-q6k-batch > "$RD/probe-q6k.log" 2>&1
echo "probe-q6k-batch rc=$?"; tail -3 "$RD/probe-q6k.log"

echo "=== 5b-5: post-fix 2-chunk pairs x4 under dual churn $(date) ==="
start_churn
for p in 1 2 3 4; do
    echo "post-fix pair $p (2-chunk): $(pair "$BIN" "post2c$p" 2)"
done
echo "=== 5b-6: post-fix 32-chunk pair under dual churn (noise band) $(date) ==="
R=$(pair "$BIN" post32 32)
echo "post-fix 32-chunk pair: $R"
stop_churn
python3 - "$RD" <<'PYEOF'
import sys, os
rd=sys.argv[1]
tot={}
for name in ["pre1a","pre1b","post32a","post32b"]:
    p=f"{rd}/{name}.lp.txt"
    if os.path.exists(p):
        v=[float(x) for x in open(p).read().split()]
        tot[name]=(-sum(v), len(v))
for k,v in tot.items():
    print(f"{k}: nll={v[0]:.4f} positions={v[1]}")
if len(tot)>=2 and "pre1a" in tot:
    import itertools
    for a,b in itertools.combinations(tot,2):
        print(f"  |nll({a})-nll({b})| = {abs(tot[a][0]-tot[b][0]):.4f}")
PYEOF
echo "=== 5b done $(date) ==="
