#!/usr/bin/env bash
# ignition hunt phase 4 (overnight): the RATE + ARM-BISECT layer under
# deliberate co-resident churn. 32-chunk A/B pairs (64 chunk-sessions
# per pair): {all-on x2, no_qsa_pf, no_hc_pf, no_gdn_pf, no_moe_pf} --
# an arm whose removal silences the ignition is the racy arm. Churn =
# vram_churn (allocator/page recycling) + a bench-kernels loop (SM
# scheduling perturbation from co-resident kernels), both nice-19, both
# stop-file yielding.
set -uo pipefail
# SUPERSEDED (2026-12-10): the arm bisect is moot -- racecheck named the
# q6k lock-free reduce handoff and the fix landed; see ignition-phase5.sh
echo "phase4 superseded by the racecheck root cause; see phase5"
exit 0
RD=ppl-gate-runs/q4ppl/hunt4
BIN=target/release/bench-perplexity
CHURN_BIN=target/release/examples/vram_churn
BK=target/release/bench-kernels
MODEL=/data/qwen4/model.gguf
CORPUS=$HOME/.cache/tempura/eval/wikitext-2-raw/wiki.test.raw
STOP=/tmp/opencode/ignition-churn-stop
cd /home/fdupont/Code/github.com/smgglrs-ai/tempura-ignition || exit 1
mkdir -p "$RD"

start_churn() {
    rm -f "$STOP"
    CHURN_SECS=43200 CHURN_MAX_MB=2048 nice -n 19 "$CHURN_BIN" > "$RD/churn.log" 2>&1 &
    echo $! > "$RD/churn.pid"
    if [ -x "$BK" ]; then
        nice -n 19 bash -c "while [ ! -f $STOP ]; do $BK >/dev/null 2>&1; sleep 2; done" \
            > "$RD/bk.log" 2>&1 &
        echo $! > "$RD/bk.pid"
    fi
    sleep 2
    pgrep -F "$RD/churn.pid" >/dev/null || { echo "FATAL: churn did not start"; exit 1; }
}
stop_churn() {
    touch "$STOP"; sleep 3
    kill $(cat "$RD/churn.pid" 2>/dev/null) $(cat "$RD/bk.pid" 2>/dev/null) 2>/dev/null
    rm -f "$STOP"
}

one_pair() { # $1=name  $2..=env
    local name=$1; shift
    for s in a b; do
        env TEMPURA_PPL_CHUNKS=32 TEMPURA_NO_LLAMA=1 \
            TEMPURA_PPL_DUMP_LOGPROBS="$RD/$name$s.lp.txt" \
            "$@" "$BIN" "$MODEL" "$CORPUS" > "$RD/$name$s.log" 2>&1
        grep -q "oxide-gemv-q4k: loaded sm_120 v4 PTX" "$RD/$name$s.log" \
            || echo "  WARNING: $name$s ran without the sm120 q4k module (INVALID arm)"
    done
    R=$(python3 - "$RD/$name" <<'PYEOF'
import sys
def lp(p): return [float(x) for x in open(p).read().split()]
a=lp(sys.argv[1]+"a.lp.txt"); b=lp(sys.argv[1]+"b.lp.txt")
d=[(i,x,y) for i,(x,y) in enumerate(zip(a,b)) if x!=y]
ch=sorted({i//255+1 for i,_,_ in d})
print(f"{len(d)}|{','.join(map(str,ch))}|{(d[0][2]-d[0][1]):+.6f}|{d[0][0]%255 if d else 0}")
PYEOF
)
    echo "PAIR $name: n_diffs/ignited-chunks/first_dlp/first_pos = $R"
}

start_churn
for arm in all1 all2; do one_pair "$arm"; done
one_pair no_qsa TEMPURA_NO_Q4_QSA_PREFILL=1
one_pair no_hc TEMPURA_NO_Q4_HC_PREFILL=1
one_pair no_gdn TEMPURA_NO_Q4_GDN_PREFILL=1
one_pair no_moe TEMPURA_NO_Q4_MOE_PF_FULL=1
stop_churn
echo "=== phase4 done $(date) ==="
