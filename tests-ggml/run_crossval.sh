#!/bin/bash
# Generate ggml test vectors and run Rust cross-validation tests.
#
# The llama.cpp checkout is PINNED: the commit sha is recorded in
# tests-ggml/LLAMA_SHA and this script FAILS CLOSED on mismatch (a moved
# checkout changes the oracle silently — regenerate the vectors and update
# the sha TOGETHER, then commit both).
set -euo pipefail
LLAMA_DIR=${LLAMA_DIR:-~/Code/github.com/ggml-org/llama.cpp}
cd "$(dirname "$0")"

PINNED_SHA=$(cat LLAMA_SHA)
ACTUAL_SHA=$(git -C "$LLAMA_DIR" rev-parse HEAD)
if [ "$PINNED_SHA" != "$ACTUAL_SHA" ]; then
    echo "ERROR: llama.cpp checkout moved (LLAMA_SHA pins $PINNED_SHA, checkout is $ACTUAL_SHA)." >&2
    echo "       If the move is deliberate: regenerate vectors, verify 'git diff' on the .bin files," >&2
    echo "       update LLAMA_SHA, and commit both together." >&2
    exit 1
fi

# The laptop builds into build-laptop/, other hosts into build/.
if [ -d "$LLAMA_DIR/build-laptop/bin" ]; then
    LIBDIR="$LLAMA_DIR/build-laptop/bin"
else
    LIBDIR="$LLAMA_DIR/build/bin"
fi

echo "=== Building C test vector generator ==="
gcc -O2 -I$LLAMA_DIR/ggml/include -I$LLAMA_DIR/ggml/src -I$LLAMA_DIR/ggml/src/ggml-cpu \
    -o gen_test_vectors gen_test_vectors.c \
    -L$LIBDIR -lggml-base -lggml-cpu -lm

echo "=== Generating test vectors ==="
LD_LIBRARY_PATH=$LIBDIR ./gen_test_vectors

echo "=== Running Rust cross-validation ==="
cd ..
# STRICT=1 makes missing vectors FAIL instead of SKIP (the displacement
# admission mode — a vacuous pass must never gate a kernel swap).
TEMPURA_CROSSVAL_STRICT=${TEMPURA_CROSSVAL_STRICT:-0} \
    cargo test --package tempura-kernels -- ggml_crossval --nocapture
