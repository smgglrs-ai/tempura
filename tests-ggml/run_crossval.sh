#!/bin/bash
# Generate ggml test vectors and run Rust cross-validation tests.
set -euo pipefail
LLAMA_DIR=~/Code/github.com/ggml-org/llama.cpp
cd "$(dirname "$0")"

echo "=== Building C test vector generator ==="
# Link BOTH libs: the vec_dot symbols live in libggml-cpu since the
# ggml/ggml-cpu library split (quantize/dequant refs stay in ggml-base);
# linking only ggml-base silently resolves nothing and the dot vectors
# get written as the generator's initialized 0.0f (the 2026-12-24 find).
gcc -O2 -I$LLAMA_DIR/ggml/include -I$LLAMA_DIR/ggml/src \
    -o gen_test_vectors gen_test_vectors.c \
    -L$LLAMA_DIR/build/bin -lggml-cpu -lggml-base -lm

echo "=== Generating test vectors ==="
LD_LIBRARY_PATH=$LLAMA_DIR/build/bin ./gen_test_vectors

echo "=== Running Rust cross-validation ==="
cd ..
cargo test --package tempura-kernels -- ggml_crossval --nocapture
