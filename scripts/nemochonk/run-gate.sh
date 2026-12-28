#!/usr/bin/env bash
# tempura #50 rung 1 — the NemoChonk bit-exactness gate (llama.cpp oracle
# A/B, both CPU arms on ONE GB10 node, same GGUF).
#
# Usage: bash scripts/nemochonk/run-gate.sh <model.gguf> <corpus> [node]
#   node: ssh host running both engines (default: gx10-d33b.local)
#
# Arms:
#   1. ppl     — llama-perplexity -fa 0 vs nemo_gate ppl over the same
#                corpus, same chunks (llama.cpp-compatible methodology).
#                GATE: |ratio - 1| <= PPL_GATE (default 0.02 — the
#                same-node same-quant CPU-vs-CPU class; the standing
#                cross-engine gate is 1.10, this rung aims far tighter).
#   2. greedy  — llama-cli -fa 0 --temp 0 vs nemo_gate greedy; GATE:
#                token-chain (text) identity.
#   3. long    — the indexer arm: TEMPURA_PPL_CTX=2560 single-chunk ppl
#                (crosses the top-2048 threshold; exercises the sparse
#                path end to end) + the llama.cpp twin at -c 2560.
#
# The llama.cpp oracle: CPU-only (-ngl 0), -fa 0 (the non-flash
# soft_max_ext chain tempura's naive_attention_masked mirrors), default
# f16 KV — the exact configuration the reference forward implements.
set -euo pipefail

GGUF=${1:?model.gguf}
CORPUS=${2:?corpus}
NODE=${3:-gx10-d33b.local}
LLAMA_DIR="$HOME/Code/github.com/llama.cpp-nemochonk"
TEMPURA_DIR="$HOME/Code/github.com/smgglrs-ai/tempura-nemochonk"
CTX=${TEMPURA_PPL_CTX:-512}
CHUNKS=${TEMPURA_PPL_CHUNKS:-4}
LONG_CTX=${NEMO_LONG_CTX:-2560}
PPL_GATE=${PPL_GATE:-0.02}

echo "=== nemochonk rung-1 gate: $GGUF on $NODE (ctx $CTX x $CHUNKS chunks + long $LONG_CTX) ==="

run_remote() { ssh "$NODE" "cd /tmp/opencode && $1"; }

# ---- arm 1: ppl (512-token chunks) ------------------------------------
echo "--- llama.cpp ppl arm (oracle) ---"
run_remote "taskset -c 5-9,15-19 $LLAMA_DIR/build/bin/llama-perplexity \
    -m $GGUF -f $CORPUS -c $CTX --chunks $CHUNKS -fa 0 -ngl 0 \
    2>&1 | tee llama_ppl.log | tail -6"

echo "--- tempura ppl arm ---"
run_remote "cd $TEMPURA_DIR && TEMPURA_PPL_CTX=$CTX TEMPURA_PPL_CHUNKS=$CHUNKS \
    taskset -c 5-9,15-19 ./target/release/examples/nemo_gate \
    $GGUF $CORPUS ppl 2>&1 | tee /tmp/opencode/tempura_ppl.log | grep NEMO-PPL"

# ---- arm 2: greedy ------------------------------------------------------
echo "--- llama.cpp greedy arm ---"
run_remote "taskset -c 5-9,15-19 $LLAMA_DIR/build/bin/llama-cli \
    -m $GGUF -f /tmp/opencode/prompt.txt -n 64 --temp 0.0 -fa 0 -ngl 0 \
    --no-cnv --simple-io 2>/dev/null | tee llama_greedy.txt | tail -4"

echo "--- tempura greedy arm ---"
run_remote "cd $TEMPURA_DIR && NEMO_PROMPT_FILE=/tmp/opencode/prompt.txt \
    NEMO_GREEDY_STEPS=64 taskset -c 5-9,15-19 \
    ./target/release/examples/nemo_gate $GGUF '' greedy \
    2>&1 | tee /tmp/opencode/tempura_greedy.log | grep -E 'NEMO-(CHAIN|TEXT)'"

# ---- arm 3: the long-context indexer arm --------------------------------
echo "--- llama.cpp long-ctx arm (indexer engaged: $LONG_CTX > 2048) ---"
run_remote "taskset -c 5-9,15-19 $LLAMA_DIR/build/bin/llama-perplexity \
    -m $GGUF -f $CORPUS -c $LONG_CTX --chunks 1 -fa 0 -ngl 0 \
    2>&1 | tee llama_long.log | tail -4"

echo "--- tempura long-ctx arm ---"
run_remote "cd $TEMPURA_DIR && TEMPURA_PPL_CTX=$LONG_CTX TEMPURA_PPL_CHUNKS=1 \
    taskset -c 5-9,15-19 ./target/release/examples/nemo_gate \
    $GGUF $CORPUS ppl 2>&1 | tee /tmp/opencode/tempura_long.log | grep NEMO-PPL"

echo "=== gate comparison (manual join step below) ==="
echo "llama ppl:   $(grep -oE 'ppl [0-9.]+' /tmp/opencode/llama_ppl* 2>/dev/null | tail -1)"
echo "tempura ppl: $(grep -oE 'nll [0-9.]+' /tmp/opencode/tempura_ppl* 2>/dev/null | tail -1)"
