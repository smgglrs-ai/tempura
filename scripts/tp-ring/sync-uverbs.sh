#!/usr/bin/env bash
# tp-uverbs spike sync: bundle ship to the GB10s (no GitHub access there).
# Usage: bash scripts/tp-ring/sync-uverbs.sh [hosts...]   (from the worktree)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
BR=${BR:-tp-uverbs}
git push -q origin "$BR"
B=/tmp/opencode/tp-uverbs.bundle
git bundle create -q "$B" "origin/$BR"
HEAD=$(git bundle list-heads "$B" | head -1 | cut -d' ' -f1)
REF=$(git bundle list-heads "$B" | head -1 | cut -d' ' -f2)
HOSTS=${*:-"gx10-9b99.local gx10-a772.local"}
for h in $HOSTS; do
    ok=0
    for try in $(seq 1 20); do
        if scp -q "$B" "$h:/tmp/opencode/" 2>/dev/null \
           && ssh -o ConnectTimeout=8 "$h" "cd ~/Code/github.com/smgglrs-ai/tempura-tp-uverbs && git fetch -q $B \"+$REF:refs/remotes/sync/$BR\" && git checkout -q $BR 2>/dev/null; git reset -q --hard $HEAD && git log --oneline -1" 2>/dev/null; then
            ok=1; break
        fi
        sleep 30
    done
    [ "$ok" = 1 ] || { echo "SYNC FAILED for $h"; exit 1; }
done
