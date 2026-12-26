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
#   arm1-env        generic env-carrying churn pairs (CHUNKS=32 via env
#                   = discriminator (c), the session-grain rate)
#   arm-kv          dual-churn 2-chunk A/B pairs with the prefill-exit
#                   KV checksum on both sides -- discriminator (a);
#                   ignloop-kv-diff.py reports each ignited pair's
#                   entry stage
#   arm-san         compute-sanitizer (SAN_TOOL) churn pairs --
#                   discriminator (b), the prefill/bridge path under
#                   churn at the landed lineage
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
    # arm-san: wrap the bench in compute-sanitizer (initcheck/racecheck
    # -- discriminator (b); SAN_TOOL names the tool). timeout guards the
    # 10-50x slowdown; the wrapper PID is recorded for group-kill cleanup.
    local wrap=()
    if [ -n "${SAN_TOOL:-}" ]; then
        wrap=(timeout "${SAN_TIMEOUT:-3600}" /usr/local/cuda/bin/compute-sanitizer
             --tool "$SAN_TOOL" --error-exitcode 99)
    fi
    # NOCPU=1 skips the bench's tempura-CPU arm (265s of host compute the
    # discriminators never read; a protocol DEVIATION vs the recorded
    # arms -- verify the ignition reproduces before trusting it)
    local nocpu=()
    if [ "${NOCPU:-0}" = "1" ]; then
        nocpu=(TEMPURA_PPL_NO_CPU=1)
    fi
    env TEMPURA_PPL_CHUNKS=${CHUNKS:-2} TEMPURA_NO_LLAMA=1 \
        TEMPURA_PPL_DUMP_LOGPROBS="$RD/$tag.lp.txt" \
        "${nocpu[@]}" "$@" nice -n 19 "${wrap[@]}" "$BIN" "$MODEL" "$CORPUS" > "$RD/$tag.log" 2>&1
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
arm-kv)
    # discriminator (a): prefill-exit KV-checksum A/B pairs under dual
    # churn -- TEMPURA_Q4_KV_CKSUM on BOTH sides (KV_ENV adds more, e.g.
    # the per-replay cksum instrument for the full chain). KV_PFX
    # overrides the run prefix (default kk) so a second arm run with a
    # new instrument build never collides with the resume-safe skip.
    N_PAIRS=${N_PAIRS:-12}
    KV_PFX=${KV_PFX:-kk}
    start_churn
    pairs_loop "$KV_PFX" ${KV_ENV:-TEMPURA_Q4_KV_CKSUM=1}
    stop_churn
    for p in $(seq 1 "$N_PAIRS"); do
        [ -s "$RD/${KV_PFX}${p}a.log" ] && [ -s "$RD/${KV_PFX}${p}b.log" ] || continue
        echo "=== pair $p kv-cksum first-divergence analysis ==="
        python3 scripts/q4ppl/ignloop-kv-diff.py \
            "$RD/${KV_PFX}${p}a.log" "$RD/${KV_PFX}${p}b.log" \
            "$RD/${KV_PFX}${p}a.lp.txt" "$RD/${KV_PFX}${p}b.lp.txt"
    done
    ;;
arm-mix)
    # ign5 (the intra-mixer grain): s32s-style A/B pairs under dual
    # churn with TEMPURA_Q4_MIX_CKSUM on BOTH sides (implies SUB+KV) --
    # the divergent chunks' FIRST divergent intra-mixer stage names the
    # GEMM. CHUNKS=32 NOCPU=1 are the recorded protocol; MIX_PFX keeps
    # the resume-safe skip clear of the s32s artifacts. FAIL-CLOSED on
    # missing instrument coverage: a log without the module-load line
    # claims nothing (the san-tiny --nocapture lesson).
    # ign6 (the one-env kernel A/B): MIX_ENV adds env carried by BOTH
    # sides of every pair (e.g. TEMPURA_Q6K_PREFILL_KERNEL=sm120 -- the
    # swap under test; an unset MIX_ENV is the recorded ign5 protocol
    # unchanged), and MIX_COV names a grep pattern that must ALSO be
    # present in every arm log (route coverage -- a silent fallback to
    # the mma128 route claims nothing).
    N_PAIRS=${N_PAIRS:-2}
    MIX_PFX=${MIX_PFX:-mx}
    start_churn
    pairs_loop "$MIX_PFX" TEMPURA_Q4_MIX_CKSUM=1 ${MIX_ENV:-}
    stop_churn
    for p in $(seq 1 "$N_PAIRS"); do
        for s in a b; do
            f=$RD/${MIX_PFX}${p}${s}.log
            [ -s "$f" ] || continue
            grep -q '\[mix-cksum\] q4_cksum_partial module loaded' "$f" \
                || echo "  !!! ${MIX_PFX}${p}${s}: INVALID (no mix-cksum module-load line -- no verdict)"
            grep -q 'slot overflow' "$f" \
                && echo "  !!! ${MIX_PFX}${p}${s}: INVALID (mix-cksum slot overflow -- truncated stream)"
            if [ -n "${MIX_COV:-}" ]; then
                grep -q "$MIX_COV" "$f" \
                    || echo "  !!! ${MIX_PFX}${p}${s}: INVALID (missing route-coverage pattern: $MIX_COV)"
            fi
        done
        [ -s "$RD/${MIX_PFX}${p}a.log" ] && [ -s "$RD/${MIX_PFX}${p}b.log" ] || continue
        echo "=== pair $p intra-mixer stage-ladder analysis ==="
        python3 scripts/q4ppl/ignloop-kv-diff.py \
            "$RD/${MIX_PFX}${p}a.log" "$RD/${MIX_PFX}${p}b.log" \
            "$RD/${MIX_PFX}${p}a.lp.txt" "$RD/${MIX_PFX}${p}b.lp.txt" | tail -20
        python3 scripts/q4ppl/ignloop-mix-bracket.py \
            "$RD/${MIX_PFX}${p}a.log" "$RD/${MIX_PFX}${p}b.log"
    done
    ;;
arm-san)
    # discriminator (b): compute-sanitizer initcheck/racecheck on the
    # prefill/bridge path under churn (SAN_TOOL, default initcheck;
    # N_PAIRS default 1; the lp A/B still records whether the run
    # ignited under sanitizer)
    SAN_TOOL=${SAN_TOOL:-initcheck}
    N_PAIRS=${N_PAIRS:-1}
    start_churn
    pairs_loop "san-$SAN_TOOL"
    stop_churn
    for p in $(seq 1 "$N_PAIRS"); do
        f=$RD/san-$SAN_TOOL${p}a.log
        [ -s "$f" ] || continue
        echo "=== pair $p $SAN_TOOL findings ==="
        echo "    ERROR SUMMARY: $(grep -c 'ERROR SUMMARY' $f) run(s) reporting"
        grep -E "Uninitialized|Race reported|ERROR SUMMARY" "$f" | sort | uniq -c | head -20
    done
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
    echo "usage: $0 arm1-default|arm1-poison|arm1-env|arm-kv|arm-mix|arm-san|arm2-cksum -- env: N_PAIRS, CHUNKS=2, CHURN_MAX_MB=2048, CHURN_BK=1, KV_ENV, MIX_PFX, MIX_ENV, MIX_COV, SAN_TOOL=initcheck|racecheck, SAN_TIMEOUT=3600"
    ;;
esac
echo "=== $MODE done $(date) ==="
