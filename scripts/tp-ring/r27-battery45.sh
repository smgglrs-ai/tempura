#!/usr/bin/env bash
# Round-27 fishtank battery, stages 4-5 only (the earlier run passed
# stages 1-3: workspace 1564/0, tp-ring unit+loopback, engine-nixl
# 353/0+7, server-nixl 95/0 — and died at stage 4 on the stale-binary
# trap, since fixed).
set -euo pipefail
cd ~/Code/github.com/smgglrs-ai/tempura
LOG=/tmp/opencode/r27-battery45.log
echo "=== tip: $(git log --oneline -1)"

echo "=== stage 4: tp-server-equivalence (Qwen3-0.6B-Q8_0)"
bash scripts/tp-server-equivalence.sh 2>&1 | tail -8 | tee -a $LOG

echo "=== stage 5: pd-quality both anchors"
MODEL=~/.cache/tempura/models/gemma-3-1b-it-GGUF/gemma-3-1b-it-Q4_K_M.gguf bash scripts/pd-quality.sh 2>&1 | tail -4 | tee -a $LOG
MODEL=~/.cache/tempura/models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf bash scripts/pd-quality.sh 2>&1 | tail -4 | tee -a $LOG

echo "R27-BATTERY-45 PASS"
