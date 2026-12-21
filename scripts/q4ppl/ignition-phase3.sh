#!/usr/bin/env bash
# ignition hunt phase 3: the RACE class. initcheck came back clean, so
# the environmental trigger is not a read of never-written device
# memory; the signature (zero solo-box, fires under co-resident GPU
# load, one token per event) fits an intra-kernel scheduling race in a
# hand-written PTX prefill kernel. racecheck (smem races) + synccheck
# (missing barriers) over the 2-chunk eval, eager decode (graphs off --
# sanitizer graph support).
set -uo pipefail
RD=ppl-gate-runs/q4ppl/hunt2
BIN=target/release/bench-perplexity
MODEL=/data/qwen4/model.gguf
CORPUS=$HOME/.cache/tempura/eval/wikitext-2-raw/wiki.test.raw
cd /home/fdupont/Code/github.com/smgglrs-ai/tempura-ignition || exit 1
command -v compute-sanitizer >/dev/null || export PATH=/usr/local/cuda-13.1/bin:$PATH

echo "=== phase3 synccheck $(date) ==="
env TEMPURA_PPL_CHUNKS=2 TEMPURA_PPL_OFFSET=17 TEMPURA_NO_LLAMA=1 \
    TEMPURA_NO_Q4_GRAPH=1 OMP_NUM_THREADS=8 \
    timeout 5400 compute-sanitizer --tool synccheck --target-processes all \
    "$BIN" "$MODEL" "$CORPUS" > "$RD/synccheck.log" 2>&1
echo "synccheck rc=$?  hazards: $(grep -ci 'hazard' "$RD/synccheck.log" || true)"
grep -m 30 -A6 -i "hazard" "$RD/synccheck.log" | head -100

echo "=== phase3 racecheck $(date) ==="
env TEMPURA_PPL_CHUNKS=2 TEMPURA_PPL_OFFSET=17 TEMPURA_NO_LLAMA=1 \
    TEMPURA_NO_Q4_GRAPH=1 OMP_NUM_THREADS=8 \
    timeout 10800 compute-sanitizer --tool racecheck --target-processes all \
    "$BIN" "$MODEL" "$CORPUS" > "$RD/racecheck.log" 2>&1
echo "racecheck rc=$?  hazards: $(grep -ci 'hazard' "$RD/racecheck.log" || true)"
grep -m 30 -A8 -i "hazard" "$RD/racecheck.log" | head -140
echo "=== phase3 done $(date) ==="
