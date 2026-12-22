#!/usr/bin/env bash
# Round-32 node sync: push tp-gpu, bundle, ship to the GB10s (primary: 9b99,
# a772; d33b opt-in via HOSTS). Usage: bash scripts/tp-gpu/sync.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
BR=${BR:-tp-gpu}
git push -q origin "$BR"
B=/tmp/opencode/tp-gpu-r32.bundle
mkdir -p /tmp/opencode
git bundle create -q "$B" "origin/$BR"
HEAD=$(git bundle list-heads "$B" | head -1 | cut -d' ' -f1)
REF=$(git bundle list-heads "$B" | head -1 | cut -d' ' -f2)
for h in ${HOSTS:-gx10-9b99.local gx10-a772.local}; do
    ok=0
    for try in $(seq 1 10); do
        if scp -q "$B" "$h:/tmp/opencode/" 2>/dev/null \
           && ssh -o ConnectTimeout=8 "$h" "mkdir -p ~/Code/github.com/smgglrs-ai/tempura-tp-gpu && cd ~/Code/github.com/smgglrs-ai/tempura-tp-gpu && { [ -d .git ] || git init -q; } && git fetch -q $B \"+$REF:refs/remotes/sync/$BR\" && git checkout -q $BR 2>/dev/null; git reset -q --hard $HEAD && git log --oneline -1" 2>/dev/null; then
            ok=1; break
        fi
        sleep 20
    done
    [ "$ok" = 1 ] || { echo "SYNC FAILED for $h"; exit 1; }
done
echo SYNC OK
