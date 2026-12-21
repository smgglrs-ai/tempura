#!/usr/bin/env bash
# reduced repro: chunk 18 only (offset 17), N back-to-back pairs; per-pair
# first-diff at step 0 (prefill logits) = the ignition signature.
set -uo pipefail
cd ~/Code/github.com/smgglrs-ai/tempura-q4ppl
BIN=target/release/bench-perplexity
RD=ppl-gate-runs/q4ppl/c18; mkdir -p $RD
for p in 1 2 3 4 5 6; do
  for s in a b; do
    env TEMPURA_PPL_CHUNKS=2 TEMPURA_PPL_OFFSET=17 TEMPURA_PPL_NO_CPU=1 \
        TEMPURA_PPL_DUMP_LOGPROBS=$RD/p${p}${s}.txt \
        "$BIN" \
        /data/qwen4/model.gguf \
        ~/.cache/tempura/eval/wikitext-2-raw/wiki.test.raw > $RD/p${p}${s}.log 2>&1
  done
  python3 - "$RD" $p <<'PYEOF'
import sys
rd,p=sys.argv[1],sys.argv[2]
def lp(s):
    return [float(x) for x in open(f"{rd}/p{p}{s}.txt").read().split()]
a=lp("a"); b=lp("b")
d=[(i,x,y) for i,(x,y) in enumerate(zip(a,b)) if x!=y]
tag=f"pair {p}: diffs {len(d)}"
if d: tag+=f" first {d[0][0]} (in-chunk {d[0][0]%255}) dlp={d[0][2]-d[0][1]:+.5f}"
print(tag)
PYEOF
done
