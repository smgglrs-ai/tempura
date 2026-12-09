#!/usr/bin/env bash
# Round-27 retry driver: wait for all three GB10s to be ssh-up (the fleet
# is in a rolling-reboot cycle), then run the TP=3 three-node engine gate;
# retry on failure. Prints TP3-GATE-RETRY PASS only on a full pass.
# Runs ON 9b99. Logs to /tmp/opencode/tp3-gate-retry.log.
set -uo pipefail
LOG=/tmp/opencode/tp3-gate-retry.log
# The TP=3 model must have head counts divisible by 3 (the Megatron
# constraint — Qwen3-32B's 64/8 heads cannot split by 3; SmolLM2-135M's
# 9/3 heads split exactly, see the round-27 status entry).
MODEL=${MODEL:-$HOME/.cache/tempura/models/SmolLM2-135M-Instruct-Q8_0.gguf}

up() { ssh -o ConnectTimeout=8 "$1" 'true' 2>/dev/null; }

for attempt in $(seq 1 12); do
    echo "=== attempt $attempt $(date) — waiting for the fleet"
    ok=1
    for h in gx10-9b99.local gx10-a772.local gx10-d33b.local; do
        if ! up "$h"; then ok=0; echo "  $h DOWN"; fi
    done
    if [ "$ok" = 1 ]; then
        # give a freshly-rebooted node a minute to settle (sshd up != services up)
        sleep 60
        for h in gx10-9b99.local gx10-a772.local gx10-d33b.local; do
            up "$h" || ok=0
        done
    fi
    if [ "$ok" = 1 ]; then
        echo "  fleet up — running the gate"
        if bash scripts/tp-wire/run3.sh "$MODEL" 128 >> "$LOG" 2>&1; then
            echo "TP3-GATE-RETRY PASS (attempt $attempt)"
            exit 0
        fi
        echo "  gate FAILED (attempt $attempt) — see $LOG"
    else
        sleep 120
    fi
done
echo "TP3-GATE-RETRY GAVE-UP"
exit 1
