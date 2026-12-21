#!/usr/bin/env bash
# era A/B: does the qwen4oom-era tree (f4f2752) have run-to-run
# nondeterminism, or was determinism lost in the f4f2752..fcf3c76 window?
set -uo pipefail
W=$1; N=$2
cd ~/Code/github.com/smgglrs-ai/tempura-$W
echo "=== era $W start $(date) ==="
git log --oneline -1
[ -s tools/oxide-gemv-q4k/oxide_gemv_q4k.ptx ] || { echo "FATAL q4k ptx"; exit 1; }
rm -f target/release/build/tempura-kernels-*/out/oxide_*.ptx
rm -rf target/release/build/tempura-kernels-* target/release/.fingerprint/tempura-kernels-*
cargo build --manifest-path tools/bench-gpu/Cargo.toml --release --bin bench-perplexity || { echo BUILD FAILED; exit 1; }
[ -s target/release/build/tempura-kernels-*/out/oxide_q4k_gemv.ptx ] || { echo "FATAL embed"; exit 1; }
grep -q "oxide-gemv-q4k: loaded sm_120 v4" /dev/null
RD=ppl-gate-runs/q4ppl-era-$W; mkdir -p $RD
for i in 1 2 3; do
  [ -f $RD/run$i.json ] && continue
  env TEMPURA_PPL_CHUNKS=32 target/release/bench-perplexity --engine tempura --device cuda \
      --out $RD/run$i.json /data/qwen4/model.gguf \
      ~/.cache/tempura/eval/wikitext-2-raw/wiki.test.raw > $RD/run$i.log 2>&1
  rc=$?
  grep -q "oxide-gemv-q4k: loaded sm_120 v4 PTX" $RD/run$i.log || { echo "run$i INVALID (ptx)"; exit 1; }
  echo "era $W run$i exit=$rc nll=$(python3 -c "import json;print(json.load(open('$RD/run$i.json'))['nll'])")"
done
echo "=== era $W done $(date) ==="
