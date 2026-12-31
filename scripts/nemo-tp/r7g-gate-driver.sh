#!/usr/bin/env bash
# R7g (#50): the composed-GPU gate DRIVER — runs on the laptop, drives
# 9b99 (+a772 over ssh), one command once the pair frees. Sequences:
# stage (pipelined) -> build on a772 -> ship the binary to 9b99 ->
# gate 512x4 (mono + composed) -> gate 2560x1 -> probes on both nodes.
# The R7d Flash CPU arm must be DONE (checked by the caller; this
# driver refuses if a nemo_gate process is live on either node).
set -euo pipefail
N0=gx10-9b99
N1=gx10-a772
FT=fishtank.home.local
W0='$HOME/Code/github.com/smgglrs-ai/tempura-nemo-tpg'
BIN_REL=target/release/examples/nemo_gate
CTX=${CTX:-512}
CHUNKS=${CHUNKS:-4}

echo "== pre-flight: the pair must be free"
for N in $N0 $N1; do
    live=$(ssh $N 'ps aux | grep -E "nemo_gate|cargo|rustc" | grep -v grep | wc -l')
    [ "$live" = 0 ] || { echo "$N still has $live live processes — ABORT"; exit 1; }
done

echo "== drain the R7d Flash staging (purpose served; re-shippable from fishtank)"
for N in $N0 $N1; do
    ssh $N 'rm -f /dev/shm/flash-r0.gguf /dev/shm/flash-r1.gguf; free -g | head -2'
done

echo "== stage (pipelined)"
ssh $N0 "rsync -a --inplace $FT:/data/nemo-tp2/nano-r0.gguf /dev/shm/nano-r0.gguf" &
P1=$!
ssh $N0 "ssh $FT 'cat /data/nemo-tp2/nano-r1.gguf' | ssh $N1 'cat > /dev/shm/nano-r1.gguf'" &
P2=$!
ssh $N0 "rsync -a --inplace $FT:/data/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf /dev/shm/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf" &
P3=$!
wait $P1 $P2 $P3
ssh $N0 'md5sum /dev/shm/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf | grep -q ddfe8a6c8162862724c1fd32e3d79d6f' \
    || { echo "mono GGUF md5 MISMATCH"; exit 1; }
echo "staged."

echo "== build on a772 (uverbs,cutile) — release"
# RUSTUP_TOOLCHAIN: the aarch64 exception (#58) — the GB10 worktrees'
# rust-toolchain.toml pins stable 1.101.0; the NEON gates need nightly.
ssh $N1 "cd $W0 && RUSTUP_TOOLCHAIN=nightly-2026-04-03 taskset -c 0-4,10-14 cargo build -q --release -p tempura-engine --features uverbs,cutile --example nemo_gate" \
    || { echo "BUILD FAILED on a772"; exit 1; }
echo "== ship the binary to 9b99"
ssh $N1 "cat $W0/$BIN_REL" | ssh $N0 "cat > $W0/$BIN_REL && chmod +x $W0/$BIN_REL"
ssh $N0 "ls -la $W0/$BIN_REL"

echo "== gate ctx=${CTX}x${CHUNKS} (mono-GPU oracle + composed GPU TP=2)"
ssh $N0 "cd $W0 && MONO=1 SKIP_BUILD=1 STAGE= CTX=$CTX CHUNKS=$CHUNKS bash scripts/nemo-tp/run-nano-tp2-gpu.sh" \
    || { echo "GATE 512 FAILED"; exit 1; }
