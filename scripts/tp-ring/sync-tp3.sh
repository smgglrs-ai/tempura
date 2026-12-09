#!/usr/bin/env bash
# Round-27 node sync: push tp3, bundle, ship to all three GB10s, reset.
# Usage: bash scripts/tp-ring/sync-tp3.sh   (from the tp3 worktree, laptop)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
BR=${BR:-tp3}
git push -q origin "$BR"
B=/tmp/opencode/tp3-r27.bundle
git bundle create -q "$B" "origin/$BR"
HEAD=$(git bundle list-heads "$B" | head -1 | cut -d' ' -f1)
REF=$(git bundle list-heads "$B" | head -1 | cut -d' ' -f2)
for h in gx10-9b99.local gx10-a772.local gx10-d33b.local; do
    # The GB10s are in a rolling-reboot cycle (round 27 environment);
    # retry the ship+reset for up to 10 minutes per host.
    ok=0
    for try in $(seq 1 20); do
        if scp -q "$B" "$h:/tmp/opencode/" 2>/dev/null \
           && ssh -o ConnectTimeout=8 "$h" "cd ~/Code/github.com/smgglrs-ai/tempura-tp3 && git fetch -q $B \"+$REF:refs/remotes/sync/$BR\" && git checkout -q $BR 2>/dev/null; git reset -q --hard $HEAD && git log --oneline -1" 2>/dev/null; then
            ok=1; break
        fi
        sleep 30
    done
    [ "$ok" = 1 ] || { echo "SYNC FAILED for $h"; exit 1; }
done
