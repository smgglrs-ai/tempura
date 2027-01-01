#!/usr/bin/env bash
# R8 (#50): the TP=3 provisioning driver — runs on the LAPTOP, drives
# 9b99 + a772 + d33b. Brings the full triangle to the nemochonk-tp3 tip:
#   (1) the incremental git bundle laptop -> nodes (the GB10s have no
#       GitHub egress); d33b (no repo yet) clones node-to-node from
#       9b99 first;
#   (2) the worktree tempura-nemo-tp3 at the branch tip on every node;
#   (3) the q6k kpar PTX at the oxide-gemv-q6k crate root (the aarch64
#       mir-importer workaround; md5-gated b974a0171fa2e4903a02156b1c560b80);
#   (4) the eval corpus where missing (md5-gated);
#   (5) the release build (uverbs,cutile) on a772 — the efficiency
#       cores, keeping the X925 set free — and the binary shipped to
#       9b99 + d33b (md5-identical, the R7g protocol).
# Idempotent; refuses to touch a node with live nemo_gate/cargo.
set -euo pipefail
N0=gx10-9b99
N1=gx10-a772
N2=gx10-d33b
BRANCH=nemochonk-tp3
BASE=3db894c72   # the R7g code tip the nodes already carry
W0='$HOME/Code/github.com/smgglrs-ai/tempura-nemo-tp3'
BIN_REL=target/release/examples/nemo_gate
PTX_MD5=b974a0171fa2e4903a02156b1c560b80
PTX_REL=tools/oxide-gemv-q6k/oxide_gemv_q6k.ptx
CORPUS_MD5=7c0137fc034ddbc56a296bce31b4f7fb
CORPUS_REL=.cache/tempura/eval/wikitext-2-raw/wiki.test.raw
BUNDLE=/tmp/opencode/nemo-tp3.bundle

echo "== pre-flight: the triangle must be free"
for N in $N0 $N1 $N2; do
    live=$(ssh -o ConnectTimeout=8 $N 'ps aux | grep -E "nemo_gate|cargo|rustc" | grep -v grep | wc -l')
    [ "$live" = 0 ] || { echo "$N still has $live live processes — ABORT"; exit 1; }
done

cd "$(git rev-parse --show-toplevel)"
echo "== bundle $BRANCH (incremental from $BASE)"
git bundle create "$BUNDLE" "$BASE..$BRANCH"
BUNDLE_TIP=$(git rev-parse "$BRANCH")
echo "bundle tip: $BUNDLE_TIP ($(du -h "$BUNDLE" | cut -f1))"

# The nodes' main-checkout paths differ (9b99: tempura; a772: the
# tempura-tp-gpu checkout hosts the worktrees; d33b: cloned fresh
# node-to-node from 9b99).
repo_of() {
    case "$1" in
        gx10-9b99) echo ~/Code/github.com/smgglrs-ai/tempura ;;
        gx10-a772) echo ~/Code/github.com/smgglrs-ai/tempura-tp-gpu ;;
        *) echo ~/Code/github.com/smgglrs-ai/tempura ;;
    esac
}

for N in $N0 $N1; do
    echo "== $N: fetch bundle + refresh the worktree"
    scp -q "$BUNDLE" "$N:/tmp/opencode/nemo-tp3.bundle"
    REPO=$(repo_of $N)
    ssh $N "cd $REPO && \
        git fetch /tmp/opencode/nemo-tp3.bundle $BRANCH:refs/remotes/bundle/$BRANCH && \
        (git worktree list | grep -q tempura-nemo-tp3 || git worktree add -b $BRANCH ~/Code/github.com/smgglrs-ai/tempura-nemo-tp3 refs/remotes/bundle/$BRANCH) && \
        git -C ~/Code/github.com/smgglrs-ai/tempura-nemo-tp3 checkout --force -B $BRANCH refs/remotes/bundle/$BRANCH && \
        git -C ~/Code/github.com/smgglrs-ai/tempura-nemo-tp3 log --oneline -1"
done

echo "== $N2: clone node-to-node from 9b99 (no repo yet), then the bundle"
ssh $N2 "[ -d ~/Code/github.com/smgglrs-ai/tempura/.git ] || \
    git clone -q ${N0}.local:Code/github.com/smgglrs-ai/tempura ~/Code/github.com/smgglrs-ai/tempura"
scp -q "$BUNDLE" "$N2:/tmp/opencode/nemo-tp3.bundle"
ssh $N2 "cd ~/Code/github.com/smgglrs-ai/tempura && \
    git fetch /tmp/opencode/nemo-tp3.bundle $BRANCH:refs/remotes/bundle/$BRANCH && \
    (git worktree list | grep -q tempura-nemo-tp3 || git worktree add -b $BRANCH ~/Code/github.com/smgglrs-ai/tempura-nemo-tp3 refs/remotes/bundle/$BRANCH) && \
    git -C ~/Code/github.com/smgglrs-ai/tempura-nemo-tp3 checkout --force -B $BRANCH refs/remotes/bundle/$BRANCH && \
    git -C ~/Code/github.com/smgglrs-ai/tempura-nemo-tp3 log --oneline -1"

echo "== the PTX + the corpus on every node"
for N in $N0 $N1 $N2; do
    ssh $N "md5sum ~/Code/github.com/smgglrs-ai/tempura-nemo-tpg/$PTX_REL 2>/dev/null | grep -q $PTX_MD5" \
        && ssh $N "cp ~/Code/github.com/smgglrs-ai/tempura-nemo-tpg/$PTX_REL ~/Code/github.com/smgglrs-ai/tempura-nemo-tp3/$PTX_REL" \
        || { echo "$N: the tpg PTX is missing/mismatched — shipping from a772's tpg"; \
             ssh $N1 "cat ~/Code/github.com/smgglrs-ai/tempura-nemo-tpg/$PTX_REL" | ssh $N "cat > ~/Code/github.com/smgglrs-ai/tempura-nemo-tp3/$PTX_REL"; }
    ssh $N "md5sum ~/Code/github.com/smgglrs-ai/tempura-nemo-tp3/$PTX_REL | grep -q $PTX_MD5 || { echo '$N PTX md5 MISMATCH'; exit 1; }"
    ssh $N "[ -f ~/$CORPUS_REL ] && md5sum ~/$CORPUS_REL | grep -q $CORPUS_MD5" \
        || { echo "$N: shipping the corpus from fishtank"; \
             ssh $N "mkdir -p ~/.cache/tempura/eval/wikitext-2-raw && rsync -a --inplace fishtank.home.local:'~/$CORPUS_REL' ~/.cache/tempura/eval/wikitext-2-raw/wiki.test.raw && md5sum ~/$CORPUS_REL | grep -q $CORPUS_MD5"; }
    echo "$N provisioned."
done

echo "== build (uverbs,cutile) on $N1 — efficiency cores, X925 kept free"
ssh $N1 "cd $W0 && taskset -c 0-4,10-14 cargo build -q --release -p tempura-engine --features uverbs,cutile --example nemo_gate --example nemo_gpu_probe" \
    || { echo "BUILD FAILED on $N1"; exit 1; }
BIN_MD5=$(ssh $N1 "md5sum $W0/$BIN_REL | cut -d' ' -f1")
echo "a772 nemo_gate md5: $BIN_MD5"
for N in $N0 $N2; do
    ssh $N "mkdir -p $W0/target/release/examples"
    for EX in nemo_gate nemo_gpu_probe; do
        ssh $N1 "cat $W0/target/release/examples/$EX" | ssh $N "cat > $W0/target/release/examples/$EX && chmod +x $W0/target/release/examples/$EX"
        got=$(ssh $N "md5sum $W0/target/release/examples/$EX | cut -d' ' -f1")
        want=$(ssh $N1 "md5sum $W0/target/release/examples/$EX | cut -d' ' -f1")
        [ "$got" = "$want" ] || { echo "$N $EX md5 MISMATCH ($got != $want)"; exit 1; }
    done
    echo "$N binaries shipped + verified."
done
echo "== PROVISIONED: the triangle at $BUNDLE_TIP"
