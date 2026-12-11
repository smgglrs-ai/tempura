#!/usr/bin/env bash
# ignition hunt phase 2: (1) compute-sanitizer initcheck over a 2-chunk
# run -- reads of never-written device memory are flagged DETERMINISTICALLY
# (the environmental ignition class: stale driver-recycled pages), no churn
# needed; (2) the missing mla + fresh poison arms (fresh = positive control
# for the instrument); each poison run also POISON_LOG-positive-controls
# that fills actually execute.
set -uo pipefail
RD=ppl-gate-runs/q4ppl/hunt2
BIN=target/release/bench-perplexity
MODEL=/data/qwen4/model.gguf
CORPUS=$HOME/.cache/tempura/eval/wikitext-2-raw/wiki.test.raw
cd /home/fdupont/Code/github.com/smgglrs-ai/tempura-ignition || exit 1

one_run() {
    local tag=$1; shift
    env TEMPURA_PPL_CHUNKS=${CHUNKS:-2} ${PPL_OFFSET:+TEMPURA_PPL_OFFSET=$PPL_OFFSET} TEMPURA_NO_LLAMA=1 \
        TEMPURA_PPL_DUMP_LOGPROBS="$RD/$tag.lp.txt" \
        "$@" "$BIN" "$MODEL" "$CORPUS" > "$RD/$tag.log" 2>&1
}

echo "=== phase2 initcheck $(date) ==="
command -v compute-sanitizer >/dev/null || export PATH=/usr/local/cuda-13.1/bin:$PATH
command -v compute-sanitizer >/dev/null || { echo "FATAL: no compute-sanitizer"; exit 1; }
env TEMPURA_PPL_CHUNKS=2 TEMPURA_PPL_OFFSET=17 TEMPURA_NO_LLAMA=1 \
OMP_NUM_THREADS=8 timeout 5400 compute-sanitizer --tool initcheck \
    --target-processes all \
    "$BIN" "$MODEL" "$CORPUS" \
    > "$RD/initcheck.log" 2>&1
echo "initcheck rc=$?"
echo "--- initcheck uninit-read summary:"
grep -c "Uninitialized" "$RD/initcheck.log" || true
grep -m 40 -B1 -A4 "Uninitialized" "$RD/initcheck.log" | head -120

echo "=== phase2 poison: mla + fresh (+LOG validation) $(date) ==="
one_run p_mla TEMPURA_Q4_POISON=1 TEMPURA_Q4_POISON_POOLS=mla TEMPURA_Q4_POISON_LOG=1
python3 - "$RD/ref.lp.txt" "$RD/p_mla.lp.txt" <<'PYEOF'
import sys
def lp(p): return [float(x) for x in open(p).read().split()]
a=lp(sys.argv[1]); b=lp(sys.argv[2])
d=[(i,x,y) for i,(x,y) in enumerate(zip(a,b)) if x!=y]
print(f"pool mla: diffs={len(d)} first-pos={d[0][0]%255 if d else '-'} dlp={d[0][2]-d[0][1] if d else 0:+.6f}")
PYEOF
echo "poison-fill events logged (instrument liveness): $(grep -c '\[poison\]' $RD/p_mla.log)"
grep -m5 '\[poison\]' "$RD/p_mla.log"

one_run p_fresh TEMPURA_Q4_POISON=1 TEMPURA_Q4_POISON_FRESH=1 TEMPURA_Q4_POISON_LOG=1
python3 - "$RD/ref.lp.txt" "$RD/p_fresh.lp.txt" <<'PYEOF'
import sys
def lp(p): return [float(x) for x in open(p).read().split()]
a=lp(sys.argv[1]); b=lp(sys.argv[2])
d=[(i,x,y) for i,(x,y) in enumerate(zip(a,b)) if x!=y]
print(f"fresh: diffs={len(d)} first-pos={d[0][0]%255 if d else '-'} dlp={d[0][2]-d[0][1] if d else 0:+.6f}")
PYEOF
echo "=== phase2 done $(date) ==="
