#!/usr/bin/env bash
# Round-27 fishtank x86 battery at the branch tip (mirrors the round-26
# list). Runs ON fishtank in the tempura clone on branch tp3.
# FAIL-CLOSED: prints R27-BATTERY PASS only on full success.
set -euo pipefail
cd ~/Code/github.com/smgglrs-ai/tempura
LOG=/tmp/opencode/r27-battery.log
echo "=== tip: $(git log --oneline -1)"

export NIXL_PREFIX=$HOME/.local/nixl152
export LD_LIBRARY_PATH=$HOME/.local/nixl152/lib64:$HOME/.local/ucx123/lib
export NIXL_PLUGIN_DIR=$HOME/.local/nixl152/lib64/plugins

echo "=== stage 1: workspace (excluding bench-gpu)"
cargo test --workspace --exclude tempura-bench-gpu 2>&1 | grep -E "^test result|error\[|FAILED" | tee -a $LOG

echo "=== stage 2: tp-ring unit + loopback NIXL (org #7 flip: the crate lives in its own repo — the unit + loopback stages run THERE: cargo test + scripts/run-local.sh; here we gate the DEP EDGE: the git dep's feature surface compiles through tempura's own consumers; set -e aborts the battery on failure)"
cargo check -q -p tempura-engine --features "nixl uverbs"
echo "tp-ring dep edge (engine nixl+uverbs): OK"

echo "=== stage 3: engine-nixl + server-nixl"
cargo test -p tempura-engine --features nixl 2>&1 | grep -E "^test result" | tee -a $LOG
cargo test -p tempura-engine --features nixl -- --ignored 2>&1 | grep -E "^test result" | tee -a $LOG
cargo test -p tempura-server --features nixl 2>&1 | grep -E "^test result" | tee -a $LOG

echo "=== stage 4: tp-server-equivalence (Qwen3-0.6B-Q8_0)"
bash scripts/tp-server-equivalence.sh 2>&1 | tail -5 | tee -a $LOG

echo "=== stage 5: pd-quality both anchors"
MODEL=~/.cache/tempura/models/gemma-3-1b-it-GGUF/gemma-3-1b-it-Q4_K_M.gguf bash scripts/pd-quality.sh 2>&1 | tail -3 | tee -a $LOG
MODEL=~/.cache/tempura/models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf bash scripts/pd-quality.sh 2>&1 | tail -3 | tee -a $LOG

echo "R27-BATTERY PASS"
