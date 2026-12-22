#!/usr/bin/env bash
# GPU PHASE ROUND 2 (round 33) — push tp-gpu2 to all three GB10s (the
# bundle path; the GB10s have no github ssh access).
# Usage: bash scripts/tp-gpu2/sync.sh   (from the tp-gpu2 worktree, laptop)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
BR=${BR:-tp-gpu2}
git push -q origin "$BR"
B=/tmp/opencode/tp-gpu2-r33.bundle
mkdir -p /tmp/opencode
git bundle create -q "$B" "origin/$BR"
HEAD=$(git bundle list-heads "$B" | head -1 | cut -d' ' -f1)
REF=$(git bundle list-heads "$B" | head -1 | cut -d' ' -f2)
for h in gx10-9b99.local gx10-a772.local gx10-d33b.local; do
    ok=0
    for try in $(seq 1 10); do
        if scp -q "$B" "$h:/tmp/opencode/" 2>/dev/null \
           && ssh -o ConnectTimeout=8 "$h" "
               set -e
               # ROUND 33: reuse round 32's tempura-tp-gpu checkout — its
               # UNTRACKED oxide PTX at the tools/ crate roots (the x86-built,
               # arch-neutral text) survive the branch reset; a fresh clone
               # would lose them and build.rs would fall to stubs.
               D=~/Code/github.com/smgglrs-ai/tempura-tp-gpu
               [ -d \$D ] || { echo 'missing \$D (round-32 checkout)'; exit 1; }
               cd \$D
               git fetch -q /tmp/opencode/tp-gpu2-r33.bundle \"+$REF:refs/remotes/sync/$BR\"
               git checkout -q -B $BR $HEAD
               git log --oneline -1
           " 2>/dev/null; then
            ok=1; break
        fi
        sleep 15
    done
    [ "$ok" = 1 ] || { echo "SYNC FAILED for $h"; exit 1; }
done
echo "SYNC OK (all three GB10s at $HEAD)"
