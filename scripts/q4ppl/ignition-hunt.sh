#!/usr/bin/env bash
# instrumented ignition hunt: chunk-18 reduced pairs, eager (RES_CMP
# per-stage ladder) + full prefill logits dump; stops at first igniting
# pair (or N pairs).
set -uo pipefail
cd ~/Code/github.com/smgglrs-ai/tempura-q4ppl
BIN=target/release/bench-perplexity
RD=ppl-gate-runs/q4ppl/hunt; mkdir -p $RD
for p in 1 2 3 4 5 6 7 8; do
  for s in a b; do
    env TEMPURA_PPL_CHUNKS=2 TEMPURA_PPL_OFFSET=17 TEMPURA_PPL_NO_CPU=1 \
        TEMPURA_NO_LLAMA=1 TEMPURA_NO_Q4_GRAPH=1 TEMPURA_Q4_RES_CMP=1 \
        TEMPURA_PPL_DUMP_LOGPROBS=$RD/h${p}${s}.lp.txt \
        TEMPURA_PPL_DUMP_LOGITS=$RD/h${p}${s}.logits.bin \
        "$BIN" /data/qwen4/model.gguf \
        ~/.cache/tempura/eval/wikitext-2-raw/wiki.test.raw > $RD/h${p}${s}.log 2>&1
  done
  R=$(python3 - "$RD" $p <<'PYEOF'
import sys
rd,p=sys.argv[1],sys.argv[2]
def lp(s):
    return [float(x) for x in open(f"{rd}/h{p}{s}.lp.txt").read().split()]
a=lp("a"); b=lp("b")
d=[(i,x,y) for i,(x,y) in enumerate(zip(a,b)) if x!=y]
print(f"{len(d)} {d[0][0]%255 if d else -1} {d[0][2]-d[0][1] if d else 0:.6f}")
PYEOF
)
  echo "hunt pair $p: npos-diffs/side ${R%% *}"
  if [ "${R%% *}" != "0" ]; then echo "IGNITED pair $p: $R"; echo $p > $RD/ignited; break; fi
done
echo hunt-done
