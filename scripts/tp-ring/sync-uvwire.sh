#!/usr/bin/env bash
# tp-uverbs-wire sync: bundle ship to the GB10s (no GitHub access there).
# Fresh dir (~/Code/github.com/smgglrs-ai/tempura-tp-uvwire) — the spike's
# tempura-tp-uverbs checkout and the parallel branches are NEVER touched.
# Usage: bash scripts/tp-ring/sync-uvwire.sh [hosts...]   (from the worktree)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
BR=${BR:-tp-uverbs-wire}
git push -q origin "$BR"
B=/tmp/opencode/tp-uverbs-wire.bundle
git bundle create -q "$B" "origin/$BR"
HEAD=$(git bundle list-heads "$B" | head -1 | cut -d' ' -f1)
REF=$(git bundle list-heads "$B" | head -1 | cut -d' ' -f2)
HOSTS=${*:-"gx10-9b99.local gx10-a772.local"}
for h in $HOSTS; do
    ok=0
    for try in $(seq 1 20); do
        if scp -q "$B" "$h:/tmp/opencode/" 2>/dev/null \
           && ssh -o ConnectTimeout=8 "$h" "
                set -e
                DIR=~/Code/github.com/smgglrs-ai/tempura-tp-uvwire
                if [ ! -d \"\$DIR/.git\" ]; then
                    mkdir -p \"\$DIR\"
                    git -C \"\$DIR\" init -q
                    git -C \"\$DIR\" remote add sync /tmp/opencode/tp-uverbs-wire.bundle 2>/dev/null || true
                fi
                git -C \"\$DIR\" fetch -q /tmp/opencode/tp-uverbs-wire.bundle \"+$REF:refs/remotes/sync/$BR\"
                git -C \"\$DIR\" checkout -q -B $BR 2>/dev/null || git -C \"\$DIR\" checkout -q $BR
                git -C \"\$DIR\" reset -q --hard $HEAD
                git -C \"\$DIR\" log --oneline -1
              " 2>/dev/null; then
            ok=1; break
        fi
        sleep 30
    done
    [ "$ok" = 1 ] || { echo "SYNC FAILED for $h"; exit 1; }
done
echo "SYNC OK ($BR @ $HEAD -> $HOSTS)"
