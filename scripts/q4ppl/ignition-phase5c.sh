#!/usr/bin/env bash
# phase5c: the remaining phase5b steps after the manual PTX repopulation
# detour -- bit-identity vs the pre-fix clean reference, probe-q6k, the
# post-fix 2-chunk pairs under dual churn, and the post-fix 32-chunk
# noise-band pair.
set -uo pipefail
WT=/home/fdupont/Code/github.com/smgglrs-ai/tempura-ignition
RD=$WT/ppl-gate-runs/q4ppl/hunt5
BIN=$WT/target/release/bench-perplexity
CHURN_BIN=$WT/target/release/examples/vram_churn
BK=$WT/target/release/bench-kernels
MODEL=/data/qwen4/model.gguf
CORPUS=$HOME/.cache/tempura/eval/wikitext-2-raw/wiki.test.raw
REFLP=$WT/ppl-gate-runs/q4ppl/hunt2/ref.lp.txt
STOP=/tmp/opencode/ignition-churn-stop
cd "$WT" || exit 1

start_churn() {
    rm -f "$STOP"
    CHURN_SECS=43200 CHURN_MAX_MB=2048 nice -n 19 "$CHURN_BIN" > "$RD/churn.log" 2>&1 &
    echo $! > "$RD/churn.pid"
    nice -n 19 bash -c "while [ ! -f $STOP ]; do $BK >/dev/null 2>&1; sleep 2; done" \
        > "$RD/bk.log" 2>&1 &
    echo $! > "$RD/bk.pid"
    sleep 2
}
stop_churn() { touch "$STOP"; sleep 3; kill $(cat "$RD/churn.pid" 2>/dev/null) $(cat "$RD/bk.pid" 2>/dev/null) 2>/dev/null; rm -f "$STOP"; }
one() { # $1=tag $2=chunks
    env TEMPURA_PPL_CHUNKS=$2 TEMPURA_NO_LLAMA=1 \
        TEMPURA_PPL_DUMP_LOGPROBS="$RD/$1.lp.txt" \
        "$BIN" "$MODEL" "$CORPUS" > "$RD/$1.log" 2>&1
}
summary_lp() { # file_a file_b  ->  "ndiffs|chunks|nll_a|nll_b"
    python3 - "$1" "$2" <<'PYEOF'
import sys
def lp(p): return [float(x) for x in open(p).read().split()]
a=lp(sys.argv[1]); b=lp(sys.argv[2])
d=[(i,x,y) for i,(x,y) in enumerate(zip(a,b)) if x!=y]
ch=sorted({i//255+1 for i,_,_ in d})
sa=sum(a); sb=sum(b)
print(f"{'IGNITED' if (d and len(ch)==1) else ('DIFFUSE' if d else 'CLEAN')} n_diff={len(d)} chunks={ch} nll_pair_delta={abs(sa-sb):.4f}")
PYEOF
}

echo "=== 5c-1: bit-identity gate (quiet 2-chunk fixed run vs pre-fix clean ref) $(date) ==="
one fixbit 2
R=$(summary_lp "$REFLP" "$RD/fixbit.lp.txt")
echo "FIXED-vs-PREFIXREF: $R"
grep -m1 "oxide-gemv-q4k: loaded\|moe-route-ptx: loaded" "$RD/fixbit.log" || grep -m2 "loaded" "$RD/fixbit.log"

echo "=== 5c-2: probe-q6k-batch $(date) ==="
target/release/bench-probe-q6k-batch > "$RD/probe-q6k.log" 2>&1
echo "probe rc=$?"; grep -iE "PASS|FAIL|ok|err" "$RD/probe-q6k.log" | tail -5

echo "=== 5c-3: post-fix 2-chunk pairs x4 under dual churn $(date) ==="
start_churn
for p in 1 2 3 4; do
    one "post2c${p}a" 2; one "post2c${p}b" 2
    echo "post-fix pair $p (2-chunk): $(summary_lp "$RD/post2c${p}a.lp.txt" "$RD/post2c${p}b.lp.txt")"
done
echo "=== 5c-4: post-fix 32-chunk pair under dual churn (noise band) $(date) ==="
one post32a 32; one post32b 32
echo "post-fix 32-chunk pair: $(summary_lp "$RD/post32a.lp.txt" "$RD/post32b.lp.txt")"
echo "=== 5c-5: the noise-band verdict across every recorded 32-chunk nll $(date) ==="
python3 - "$RD" <<'PYEOF'
import sys, os
rd=sys.argv[1]
tot={}
for name in ["pre1a","pre1b","post32a","post32b"]:
    p=f"{rd}/{name}.lp.txt"
    if os.path.exists(p):
        v=[float(x) for x in open(p).read().split()]
        if len(v)==8160: tot[name]=-sum(v)
import itertools
for k,v in tot.items(): print(f"  {k}: nll={v:.4f}")
for a,b in itertools.combinations(tot,2):
    print(f"  |nll({a})-nll({b})| = {abs(tot[a]-tot[b]):.4f}")
PYEOF
stop_churn
echo "=== 5c done $(date) ==="
