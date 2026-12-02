#!/bin/bash
# Build the tempura server binary with the cutile (GPU) feature on fishtank.
set -uo pipefail
cd $HOME/Code/github.com/smgglrs-ai/tempura || exit 1
cp_ptx () {
  for d in target/release/build/tempura-kernels-*/out; do
    [ -d "$d" ] || continue
    cp tools/oxide-gemv/oxide_gemv.ptx               "$d/oxide_q2_gemv.ptx"  2>/dev/null || true
    cp tools/oxide-gemv-q4k/oxide_gemv_q4k.ptx       "$d/oxide_q4k_gemv.ptx"  2>/dev/null || true
    cp tools/oxide-gemv-q6k/oxide_gemv_q6k.ptx       "$d/oxide_q6k_gemv.ptx"  2>/dev/null || true
    cp tools/oxide-decode-attn/oxide_decode_attn.ptx "$d/oxide_decode_attn.ptx" 2>/dev/null || true
  done
}
cp_ptx
cargo build -p tempura --features cutile --release 2>&1 | tail -3
echo BUILD1_RC=${PIPESTATUS[0]}
cp_ptx
cargo build -p tempura --features cutile --release 2>&1 | tail -3
echo BUILD2_RC=${PIPESTATUS[0]}
