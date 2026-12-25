#!/usr/bin/env bash
# ignition loop close-out (#23 follow-ups, overnight 2026-12-24/25):
# the two recorded next discriminators from the #23 close-out, run on
# the FIXED binary (main tip 7e21660+ = the ignition2 zero-take fix).
#
# Modes (resume-safe, following ignition2-hunt.sh's pattern):
#   arm1-default    dual-churn 2-chunk A/B pairs, default arm (the
#                   ignition-rate-on-fixed measurement; the recorded
#                   pre-fix rate on this config is 2/8 = 25%)
#   arm1-poison     dual-churn 2-chunk A/B pairs, TEMPURA_Q4_POISON=1
#                   both sides (the poison-pair arm)
#   arm2-cksum      quiet 2-chunk clean + qsa-poison runs with the
#                   per-replay checksum instruments on; writes the
#                   [q4-cksum] streams + the lp dumps for the differ
# Env: N_PAIRS (default 12 arm1-default / 6 arm1-poison), CHUNKS=2,
#      CHURN_MAX_MB=2048, POISON_ENV (arm1-poison override)
set -uo pipefail
MODE=${1:-help}
WT=$(cd "$(dirname "$0")/../.." && pwd)
RD=$WT/ppl-gate-runs/q4ppl/ignloop
BIN=$WT/target/release/bench-perplexity
CHURN_BIN=$WT/target/release/examples/vram_churn
BK=$WT/target/release/bench-kernels
MODEL=/data/qwen4/model.gguf
CORPUS=$HOME/.cache/tempura/eval/wikitext-2-raw/wiki.test.raw
STOP=/tmp/opencode/ignloop-churn-stop
cd "$WT" || exit 1
mkdir -p "$RD"

start_churn() {
    rm -f "$STOP"
    CHURN_SECS=43200 CHURN_MAX_MB=${CHURN_MAX_MB:-2048} nice -n 19 "$CHURN_BIN" > "$RD/churn.log" 2>&1 &
    echo $! > "$RD/churn.pid"
    # CHURN_BK=0: vram-allocator churn ONLY (no co-resident SM-contention
    # loop) -- splits the dual-churn trigger's two components
    if [ "${CHURN_BK:-1}" = "1" ]; then
        nice -n 19 bash -c "while [ ! -f $STOP ]; do $BK >/dev/null 2>&1; sleep 2; done" > "$RD/bk.log" 2>&1 &
        echo $! > "$RD/bk.pid"
    else
        rm -f "$RD/bk.pid"
    fi
    sleep 2
    pgrep -F "$RD/churn.pid" >/dev/null || { echo "FATAL: churn did not start"; cat "$RD/churn.log"; exit 1; }
}
stop_churn() {
    touch "$STOP"; sleep 3
    kill "$(cat "$RD/churn.pid" 2>/dev/null)" "$(cat "$RD/bk.pid" 2>/dev/null)" 2>/dev/null
    rm -f "$STOP"
}

one_run() { # $1=tag, $2..=extra env
    local tag=$1; shift
    env TEMPURA_PPL_CHUNKS=${CHUNKS:-2} TEMPURA_NO_LLAMA=1 \
        TEMPURA_PPL_DUMP_LOGPROBS="$RD/$tag.lp.txt" \
        "$@" nice -n 19 "$BIN" "$MODEL" "$CORPUS" > "$RD/$tag.log" 2>&1
    grep -q "oxide-gemv-q4k: loaded sm_120 v4 PTX" "$RD/$tag.log" \
        || echo "  WARNING: $tag INVALID (no sm120 q4k module)"
}

census() { # $1=tag
    local f=$RD/$1.log
    echo "    census[$1]: cap=$(grep -c 'decode graph captured' $f 2>/dev/null) retry=$(grep -c 'capture failed (attempt' $f 2>/dev/null) stale=$(grep -c 're-capturing' $f 2>/dev/null) off=$(grep -c 'graph disabled' $f 2>/dev/null) dl=$(grep -c 'DROP-LOSS' $f 2>/dev/null)"
}

diff_pair() { # $1=tagA $2=tagB -> "ndiffs chunks dlp firstpos"
    python3 - "$RD/$1.lp.txt" "$RD/$2.lp.txt" <<'PYEOF'
import sys
def lp(p): return [float(x) for x in open(p).read().split()]
a=lp(sys.argv[1]); b=lp(sys.argv[2])
d=[(i,x,y) for i,(x,y) in enumerate(zip(a,b)) if x!=y]
chunks=sorted({i//255+1 for i,_,_ in d})
if d:
    print(f"{len(d)} {','.join(map(str,chunks))} {d[0][2]-d[0][1]:+.6f} {d[0][0]%255}")
else:
    print("0 - 0.000000 0")
PYEOF
}

pairs_loop() { # $1=prefix, $2..=extra env for BOTH runs of each pair
    local pfx=$1; shift
    local ignited=0
    for p in $(seq 1 "$N_PAIRS"); do
        for s in a b; do
            [ -s "$RD/${pfx}${p}${s}.lp.txt" ] && continue
            one_run "${pfx}${p}${s}" "$@"
        done
        # guard: a failed run leaves no lp.txt -- record INVALID and
        # continue (never clobber "$@" with the diff output: the
        # ignition2-hunt.sh `set -- $R` pattern eats the env args and
        # broke pair 2+ of the default arm, 2026-12-25)
        if [ ! -s "$RD/${pfx}${p}a.lp.txt" ] || [ ! -s "$RD/${pfx}${p}b.lp.txt" ]; then
            echo "  pair $p: INVALID (missing lp dump -- see the run log)"
            continue
        fi
        local nd ch dlp firstpos
        read -r nd ch dlp firstpos <<< "$(diff_pair "${pfx}${p}a" "${pfx}${p}b")"
        echo "  pair $p: diffs=$nd chunks=$ch dlp=$dlp firstpos=$firstpos"
        census "${pfx}${p}a"; census "${pfx}${p}b"
        if [ "$nd" != "0" ] && [ ! -f "$RD/${pfx}-ignited-$p" ]; then
            ignited=$((ignited+1))
            touch "$RD/${pfx}-ignited-$p"
            echo "  >>> IGNITED pair $p"
        fi
    done
    echo "=== $pfx: $ignited/$N_PAIRS pairs ignited ==="
}

case "$MODE" in
arm1-default)
    N_PAIRS=${N_PAIRS:-12}
    start_churn
    pairs_loop fx
    stop_churn
    ;;
arm1-poison)
    N_PAIRS=${N_PAIRS:-6}
    start_churn
    pairs_loop pz ${POISON_ENV:-TEMPURA_Q4_POISON=1}
    stop_churn
    ;;
arm1-env) # generic env-carrying churn pairs: arm1-env <prefix> <VAR=V...>
    N_PAIRS=${N_PAIRS:-6}
    PFX=${2:?prefix}; shift 2
    start_churn
    pairs_loop "$PFX" "$@"
    stop_churn
    ;;
arm2-cksum)
    # quiet box, instruments on: clean vs qsa-only poison
    [ -s "$RD/ck-clean.lp.txt" ] || one_run ck-clean \
        TEMPURA_Q4_TAKE_LOG=1 TEMPURA_Q4_REPLAY_CKSUM=1
    [ -s "$RD/ck-qsa.lp.txt" ] || one_run ck-qsa \
        TEMPURA_Q4_TAKE_LOG=1 TEMPURA_Q4_REPLAY_CKSUM=1 \
        TEMPURA_Q4_POISON=1 TEMPURA_Q4_POISON_POOLS=qsa
    echo "=== end-to-end lp diff (instrumented poison-vs-clean) ==="
    diff_pair ck-clean ck-qsa
    echo "=== per-replay checksum first-divergence analysis ==="
    python3 scripts/q4ppl/ignloop-cksum-diff.py \
        "$RD/ck-clean.log" "$RD/ck-qsa.log"
    ;;
*)
    echo "usage: $0 arm1-default|arm1-poison|arm1-env|arm2-cksum -- env: N_PAIRS, CHUNKS=2, CHURN_MAX_MB=2048, CHURN_BK=1"
    ;;
esac
echo "=== $MODE done $(date) ==="
