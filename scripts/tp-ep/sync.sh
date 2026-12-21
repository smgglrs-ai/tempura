#!/usr/bin/env bash
# EP round 29 — push tp-ep to all three GB10s (the bundle path).
# Usage: bash scripts/tp-ep/sync.sh   (from the tp-ep worktree, laptop)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
BR=${BR:-tp-ep}
git push -q origin "$BR"
B=/tmp/opencode/tp-ep-r29.bundle
mkdir -p /tmp/opencode
git bundle create -q "$B" "origin/$BR"
HEAD=$(git bundle list-heads "$B" | head -1 | cut -d' ' -f1)
REF=$(git bundle list-heads "$B" | head -1 | cut -d' ' -f2)
for h in gx10-9b99.local gx10-a772.local gx10-d33b.local; do
    ok=0
    for try in $(seq 1 10); do
        if scp -q "$B" "$h:/tmp/opencode/" 2>/dev/null \
           && ssh -o ConnectTimeout=8 "$h" "cd ~/Code/github.com/smgglrs-ai/tempura-tp-ep && git fetch -q $B \"+$REF:refs/remotes/sync/$BR\" && git checkout -q $BR 2>/dev/null; git reset -q --hard $HEAD && git log --oneline -1" 2>/dev/null; then
            ok=1; break
        fi
        sleep 15
    done
    [ "$ok" = 1 ] || { echo "SYNC FAILED for $h"; exit 1; }
done
echo "SYNC OK (all three GB10s at $HEAD)"
