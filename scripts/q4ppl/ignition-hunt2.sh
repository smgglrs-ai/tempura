#!/usr/bin/env bash
# ignition hunt -- deterministic-trigger layer:
# (1) churn-repro: chunk18 pairs under deliberate VRAM churn (the
#     vram_churn example dirtying recycled pages), N pairs, per-pair
#     step-0 first-diff report + ignition rate (pre-fix quantification).
# (2) poison-hunt: pool-poisoned runs (TEMPURA_Q4_POISON) vs a clean
#     reference -- any read-before-write of pooled/reused scratch reads
#     the poison pattern, so the diverging pool is NAMED by its byte.
# (3) pad-audit: q4_pad_operand tail dirtiness (the pad-collision
#     suspect).
# fishtank, tmux ignition*.
set -uo pipefail
MODE=${1:-help}
N_PAIRS=${N_PAIRS:-20}
RD=ppl-gate-runs/q4ppl/hunt2
BIN=target/release/bench-perplexity
MODEL=/data/qwen4/model.gguf
CORPUS=$HOME/.cache/tempura/eval/wikitext-2-raw/wiki.test.raw
CHURN_BIN=target/release/examples/vram_churn
STOP=/tmp/opencode/ignition-churn-stop
WT=/home/fdupont/Code/github.com/smgglrs-ai/tempura-ignition

start_churn() {
    rm -f "$STOP"
    CHURN_SECS=7200 CHURN_MAX_MB=${CHURN_MAX_MB:-2048} nice -n 19 "$CHURN_BIN" \
        > "$RD/churn.log" 2>&1 &
    echo $! > "$RD/churn.pid"
    sleep 2
    pgrep -F "$RD/churn.pid" >/dev/null || { echo "FATAL: churn did not start"; cat "$RD/churn.log"; exit 1; }
}
stop_churn() {
    touch "$STOP"
    sleep 2
    kill $(cat "$RD/churn.pid" 2>/dev/null) 2>/dev/null
    rm -f "$STOP"
}

one_run() { # $1=tag  $2..=env
    local tag=$1; shift
    env TEMPURA_PPL_CHUNKS=${CHUNKS:-2} ${PPL_OFFSET:+TEMPURA_PPL_OFFSET=$PPL_OFFSET} TEMPURA_NO_LLAMA=1 \
        TEMPURA_PPL_DUMP_LOGPROBS="$RD/$tag.lp.txt" \
        "$@" "$BIN" "$MODEL" "$CORPUS" > "$RD/$tag.log" 2>&1
}

diff_pair() { # py: file a, file b -> per-chunk-session ignition census
    python3 - "$1" "$2" "${CHUNKS:-2}" <<'PYEOF'
import sys
def lp(p):
    return [float(x) for x in open(p).read().split()]
a=lp(sys.argv[1]); b=lp(sys.argv[2])
d=[(i,x,y) for i,(x,y) in enumerate(zip(a,b)) if x!=y]
chunks=sorted({i//255+1 for i,_,_ in d})
if d:
    print(f"{len(d)} {','.join(map(str,chunks))} {d[0][2]-d[0][1]:+.6f} {d[0][0]%255}")
else:
    print("0 - 0.000000 0")
PYEOF
}

cd "$WT" || exit 1
mkdir -p "$RD"

case "$MODE" in
churn-repro)
    [ -x "$CHURN_BIN" ] || { echo "FATAL: build examples first"; exit 1; }
    echo "=== churn-repro: $N_PAIRS pairs under churn $(date) ==="
    start_churn
    ignited=0
    for p in $(seq 1 "$N_PAIRS"); do
        one_run "c${p}a"
        one_run "c${p}b"
        R=$(diff_pair "$RD/c${p}a.lp.txt" "$RD/c${p}b.lp.txt"); set -- $R
        echo "pair $p: diffs=$1 ignited-chunks=$2 first-in-chunk-pos=$4 dlp=$3"
        if [ "$1" != "0" ]; then
            ignited=$((ignited+1))
            echo "  IGNITED pair $p (chunks $2)"
            cp "$RD/c${p}a.log" "$RD/ignited-a.log"; cp "$RD/c${p}b.log" "$RD/ignited-b.log"
        fi
    done
    stop_churn
    echo "=== churn-repro done: $ignited/$N_PAIRS pairs ignited ==="
    ;;
clean-repro)
    echo "=== clean-repro: $N_PAIRS pairs, no churn $(date) ==="
    ignited=0
    for p in $(seq 1 "$N_PAIRS"); do
        one_run "k${p}a"; one_run "k${p}b"
        R=$(diff_pair "$RD/k${p}a.lp.txt" "$RD/k${p}b.lp.txt")
        echo "pair $p: ${R%% *} diffs"
        [ "${R%% *}" != "0" ] && ignited=$((ignited+1))
    done
    echo "=== clean-repro done: $ignited/$N_PAIRS pairs ignited ==="
    ;;
poison-hunt)
    echo "=== poison-hunt: clean ref + per-pool poisoned runs $(date) ==="
    [ -f "$RD/ref.lp.txt" ] || one_run ref
    echo "ref n positions: $(wc -w < "$RD/ref.lp.txt")"
    for pool in q4 gdn qsa mla; do
        one_run "p_$pool" TEMPURA_Q4_POISON=1 TEMPURA_Q4_POISON_POOLS="$pool"
        R=$(diff_pair "$RD/ref.lp.txt" "$RD/p_$pool.lp.txt")
        set -- $R
        echo "pool $pool: diffs=$1 first-chunks=$2 first-in-chunk-pos=$4 dlp=$3"
    done
    one_run p_fresh TEMPURA_Q4_POISON=1 TEMPURA_Q4_POISON_FRESH=1
    R=$(diff_pair "$RD/ref.lp.txt" "$RD/p_fresh.lp.txt"); set -- $R
    echo "all-pools+fresh: diffs=$1 first-chunks=$2 first-in-chunk-pos=$4 dlp=$3"
    echo "--- A/B within a poisoned pool (environmental-stale discriminator):"
    for pool in q4 gdn qsa mla; do
        one_run "pa_$pool" TEMPURA_Q4_POISON=1 TEMPURA_Q4_POISON_POOLS="$pool"
        R=$(diff_pair "$RD/p_$pool.lp.txt" "$RD/pa_$pool.lp.txt"); set -- $R
        echo "pool $pool A/B: diffs=$1 first-chunks=$2 first-in-chunk-pos=$4"
    done
    echo "=== poison-hunt done ==="
    ;;
pad-audit)
    echo "=== pad-audit: q4_pad_operand tail dirtiness $(date) ==="
    env TEMPURA_PPL_CHUNKS=2 TEMPURA_PPL_OFFSET=17 TEMPURA_NO_LLAMA=1 \
        TEMPURA_Q4_PAD_AUDIT=1 "$BIN" "$MODEL" "$CORPUS" > "$RD/pad-audit.log" 2>&1
    echo "dirty-tail reports: $(grep -c 'tail DIRTY' "$RD/pad-audit.log")"
    grep 'tail DIRTY' "$RD/pad-audit.log" | head -20
    ;;
*)
    echo "usage: $0 churn-repro|clean-repro|poison-hunt|pad-audit  (N_PAIRS=20)"
    ;;
esac
