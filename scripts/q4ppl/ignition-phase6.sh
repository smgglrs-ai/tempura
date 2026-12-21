#!/usr/bin/env bash
# phase6: STAGE LOCALIZATION with the working trigger. The post-fix
# ignition reproduced on the bar.sync-fixed binary (post2c3: session 1,
# same signature) -- the q6k handoff race was real HARDENING but not the
# whole story. Dual churn (~25%/pair trigger rate) x INSTRUMENTED pairs
# (eager: NO_Q4_GRAPH=1 + the TEMPURA_Q4_RES_CMP per-stage norm ladder);
# at the first igniting pair, diff the two ladders around the first
# diverging scored position to name the stage whose output norm first
# moved. Up to 8 pairs, stop at first ignition.
set -uo pipefail
WT=/home/fdupont/Code/github.com/smgglrs-ai/tempura-ignition
RD=$WT/ppl-gate-runs/q4ppl/hunt6
BIN=$WT/target/release/bench-perplexity
CHURN_BIN=$WT/target/release/examples/vram_churn
BK=$WT/target/release/bench-kernels
MODEL=/data/qwen4/model.gguf
CORPUS=$HOME/.cache/tempura/eval/wikitext-2-raw/wiki.test.raw
STOP=/tmp/opencode/ignition-churn-stop
N_PAIRS=${N_PAIRS:-8}
cd "$WT" || exit 1
mkdir -p "$RD"

start_churn() {
    rm -f "$STOP"
    CHURN_SECS=43200 CHURN_MAX_MB=1024 nice -n 19 "$CHURN_BIN" > "$RD/churn.log" 2>&1 &
    echo $! > "$RD/churn.pid"
    nice -n 19 bash -c "while [ ! -f $STOP ]; do $BK >/dev/null 2>&1; sleep 2; done" > "$RD/bk.log" 2>&1 &
    echo $! > "$RD/bk.pid"
    sleep 2
}
stop_churn() { touch "$STOP"; sleep 3; kill $(cat "$RD/churn.pid" 2>/dev/null) $(cat "$RD/bk.pid" 2>/dev/null) 2>/dev/null; rm -f "$STOP"; }

start_churn
for p in $(seq 1 "$N_PAIRS"); do
    for s in a b; do
        [ -s "$RD/h${p}${s}.lp.txt" ] && continue
        env TEMPURA_PPL_CHUNKS=2 TEMPURA_NO_LLAMA=1 \
            TEMPURA_NO_Q4_GRAPH=1 TEMPURA_Q4_RES_CMP=1 \
            TEMPURA_PPL_DUMP_LOGPROBS="$RD/h${p}${s}.lp.txt" \
            "$BIN" "$MODEL" "$CORPUS" > "$RD/h${p}${s}.log" 2>&1
        grep -q "oxide-gemv-q4k: loaded sm_120 v4 PTX" "$RD/h${p}${s}.log" \
            || echo "  WARNING: h${p}${s} INVALID (no sm120 q4k module)"
    done
    R=$(python3 - "$RD/h${p}a.lp.txt" "$RD/h${p}b.lp.txt" <<'PYEOF'
import sys
def lp(p): return [float(x) for x in open(p).read().split()]
a=lp(sys.argv[1]); b=lp(sys.argv[2])
d=[(i,x,y) for i,(x,y) in enumerate(zip(a,b)) if x!=y]
ch=sorted({i//255+1 for i,_,_ in d})
print(f"{len(d)}|{','.join(map(str,ch))}|{d[0][0]%255 if d else 0}|{d[0][2]-d[0][1] if d else 0:.6f}")
PYEOF
)
    IFS='|' read -r nd chl firstpos dlp <<< "$R"
    echo "inst pair $p: n=$nd chunks=$chl first-pos=$firstpos dlp=$dlp"
    if [ "$nd" != "0" ]; then
        echo "IGNITED instrumented pair $p -- stage-ladder localization:"
        python3 - "$RD" "$p" "$firstpos" <<'PYEOF'
import sys
rd, p, first_pos = sys.argv[1], sys.argv[2], int(sys.argv[3])
la = open(f"{rd}/h{p}a.log").read().splitlines()
lb = open(f"{rd}/h{p}b.log").read().splitlines()
# the ladder: per-token stage-norm lines; find the first line where a/b differ
n = min(len(la), len(lb))
first = None
for i in range(n):
    if la[i] != lb[i] and (("[res-cmp]" in la[i]) or ("[res-cmp]" in lb[i]) or "norm" in la[i].lower()):
        first = i
        break
if first is None:
    # fall back: first differing line of ANY kind after the eval start
    for i in range(n):
        if la[i] != lb[i]:
            first = i
            break
print(f"first differing log line index {first}")
if first is not None:
    for j in range(max(0, first - 4), min(n, first + 12)):
        print(f"  A {la[j][:160]}")
        print(f"  B {lb[j][:160]}")
PYEOF
        break
    fi
done
stop_churn
echo "=== phase6 done $(date) ==="
