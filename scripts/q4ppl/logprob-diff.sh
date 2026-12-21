#!/usr/bin/env bash
# per-scored-position logprob dumps x2 (legacy mode) for ignition localization
set -uo pipefail
cd ~/Code/github.com/smgglrs-ai/tempura-q4ppl
BIN=target/release/bench-perplexity
RD=ppl-gate-runs/q4ppl; mkdir -p $RD
for i in 1 2; do
  [ -f $RD/lp$i.txt ] && continue
  echo "=== lp run $i start $(date +%T) ==="
  env TEMPURA_PPL_CHUNKS=32 TEMPURA_PPL_NO_CPU=1 TEMPURA_NO_LLAMA=1 \
      TEMPURA_PPL_DUMP_LOGPROBS=$RD/lp$i.txt \
      "$BIN" /data/qwen4/model.gguf \
      ~/.cache/tempura/eval/wikitext-2-raw/wiki.test.raw > $RD/lp$i.log 2>&1
  echo "=== lp run $i exit=$? $(date +%T) ==="
done
python3 - "$RD" <<'PYEOF'
import sys
rd=sys.argv[1]
def lp(p):
    return [float(x) for x in open(p).read().split()]
a=lp(f"{rd}/lp1.txt"); b=lp(f"{rd}/lp2.txt")
n=min(len(a),len(b))
print(f"positions: {len(a)} / {len(b)}")
diffs=[]
for i in range(n):
    if a[i]!=b[i]:
        diffs.append((i,a[i],b[i]))
print(f"n-diff positions: {len(diffs)}, first diff at scored position {diffs[0][0] if diffs else None}")
for (i,x,y) in diffs[:30]:
    print(f"  pos {i} (chunk {i//255+1}, step {i%255:3d}): lp {x:.6f} vs {y:.6f}  d={y-x:+.6f}")
from collections import defaultdict
d=defaultdict(float); c=defaultdict(int)
for (i,x,y) in diffs:
    d[i//255]+= y-x; c[i//255]+=1
print("per-chunk delta/count:")
for k in sorted(d): print(f"  chunk {k+1}: {d[k]:+.4f} over {c[k]} positions")
PYEOF
