#!/usr/bin/env bash
# q4ppl drift ladder: per-arm bisect peel of the qwen4 GPU ppl path.
# GUARDS: the oxide q4k module must load in EVERY arm (the missing-PTX
# fallback is a different numerics class + 40x slow).
set -uo pipefail
cd ~/Code/github.com/smgglrs-ai/tempura-q4ppl
echo "=== q4ppl ladder start $(date) ==="
git log --oneline -1
for f in tools/oxide-gemv/oxide_gemv.ptx tools/oxide-gemv-q4k/oxide_gemv_q4k.ptx \
         tools/oxide-gemv-q6k/oxide_gemv_q6k.ptx tools/oxide-decode-attn/oxide_decode_attn.ptx; do
    [ -s "$f" ] || { echo "FATAL: crate-root $f missing"; exit 1; }
done
# include_bytes! embed changes do NOT trigger recompiles: force a fresh
# kernels build so build.rs re-copies the crate-root PTX into the out dir
# (the 11:38 out dir had an EMPTY oxide_q4k_gemv.ptx baked in and the
# runtime gate returns None before ever trying the sm120 hand-written set).
rm -f target/release/build/tempura-kernels-*/out/oxide_*.ptx
cargo clean -p tempura-kernels 2>/dev/null
cargo build --manifest-path tools/bench-gpu/Cargo.toml --release \
    --bin bench-perplexity --bin ppl-gate-join || { echo "BUILD FAILED"; exit 1; }
echo "--- embedded out-dir PTX sizes:"
ls -la target/release/build/tempura-kernels-*/out/oxide_*.ptx
for d in target/release/build/tempura-kernels-*/out; do
    [ -s "$d/oxide_q4k_gemv.ptx" ] || { echo "FATAL: embedded q4k PTX still empty"; exit 1; }
    cp tools/oxide-decode-attn/oxide_decode_attn.ptx "$d/oxide_decode_attn.ptx" 2>/dev/null || true
done
BIN=target/release/bench-perplexity
MODEL=/data/qwen4/model.gguf
CORPUS=$HOME/.cache/tempura/eval/wikitext-2-raw/wiki.test.raw
RD=ppl-gate-runs/q4ppl
mkdir -p "$RD"
run() {
    local name="$1"; shift
    if [ -f "$RD/$name.json" ]; then echo "=== ARM $name : record exists, skip ==="; return; fi
    echo "=== ARM $name start $(date +%T) env: $* ==="
    env TEMPURA_PPL_CHUNKS=32 "$@" "$BIN" --engine tempura --device cuda \
        --out "$RD/$name.json" "$MODEL" "$CORPUS" > "$RD/$name.log" 2>&1
    local rc=$?
    if grep -q "oxide-gemv-q4k: loaded sm_120 v4 PTX" "$RD/$name.log" \
       && grep -q "moe-route-ptx: loaded moe_route_sm120" "$RD/$name.log"; then :; else
      echo "=== ARM $name INVALID (oxide PTX did not load) ==="; return 1
    fi
    echo "=== ARM $name exit=$rc $(date +%T) upload: $(grep -o 'upload done.*' "$RD/$name.log") nll=$(python3 -c "import json;print(json.load(open('$RD/$name.json'))['nll'])" 2>/dev/null || echo '?')"
}
run base1
run base2
run no_graph      TEMPURA_NO_Q4_GRAPH=1
run no_res        TEMPURA_NO_Q4_RES=1
run no_sel_dev    TEMPURA_NO_Q4_SEL_DEV=1
run no_ple_gpu    TEMPURA_NO_Q4_PLE_GPU=1
run no_moe_route  TEMPURA_NO_Q4_MOE_ROUTE=1
run no_sited      TEMPURA_NO_SITED_GEMV=1
run no_gdn_pf     TEMPURA_NO_Q4_GDN_PREFILL=1
run no_qsa_pf     TEMPURA_NO_Q4_QSA_PREFILL=1
run no_hc_pf      TEMPURA_NO_Q4_HC_PREFILL=1
run no_moe_pf     TEMPURA_NO_Q4_MOE_PF_FULL=1
run no_all_pf     TEMPURA_NO_Q4_GDN_PREFILL=1 TEMPURA_NO_Q4_QSA_PREFILL=1 TEMPURA_NO_Q4_HC_PREFILL=1 TEMPURA_NO_Q4_MOE_PF_FULL=1
run no_moe_grouped TEMPURA_NO_Q4_MOE_GROUPED=1
run no_q4_gpu     TEMPURA_NO_Q4_GPU=1
if [ ! -f "$RD/tempura-cpu.json" ]; then
  echo "=== ARM tempura-cpu start $(date +%T) ==="
  env TEMPURA_PPL_CHUNKS=32 "$BIN" --engine tempura --device cpu \
      --out "$RD/tempura-cpu.json" "$MODEL" "$CORPUS" > "$RD/tempura-cpu.log" 2>&1
  echo "=== ARM tempura-cpu exit=$? ==="
fi
echo "=== q4ppl ladder done $(date) ==="
for j in "$RD"/*.json; do python3 -c "import json;r=json.load(open('$j'));print(f\"{r['nll']:.4f}  ppl {r['ppl']:.4f}  {' '.join(k+'='+v for k,v in r['bisect_env'].items())}  $(basename $j .json)\")"; done
