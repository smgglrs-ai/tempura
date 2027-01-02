#!/usr/bin/env bash
# #50 A2 (the staging-copy round): the shard relay — fishtank -> a GB10
# node's DISK (/home class, NEVER tmpfs — the never-evictable tmpfs hop
# was the OOM's real term; the whole point of the A2 redesign is the
# source riding the evictable disk page cache).
#
# Transport: NFS v4.2, the org#13 wire-staging law — EXPLICIT
# `-o vers=4.2` (488 MB/s measured, parity with the sshfs 503 fallback);
# vers=3/rpcbind against fishtank is FORBIDDEN while port 111 stays
# closed (the 6-minute mount wedge). The server-side export is
# provisioned for the relay and DRAINED after (org#13's discipline:
# empty /etc/exports, nfs-server stopped).
#
# Usage (from the laptop, the control plane):
#   relay-a2.sh <node> <src-abs-on-fishtank> <dst-abs-on-node>
#   relay-a2.sh gx10-d33b /data/nemo-tp3/official3-r0.gguf \
#     /home/fdupont/data-relayed/official3-r0.gguf
set -euo pipefail
NODE=${1:?usage: relay-a2.sh <node> <src-abs-on-fishtank> <dst-abs-on-node>}
SRC=${2:?missing source path}
DST=${3:?missing destination path}
SRC_DIR=$(dirname "$SRC")
SRC_NAME=$(basename "$SRC")
MNT=/mnt/fishtank-a2

echo "== fishtank: NFS v4.2 export provisioned (org#13 law: explicit vers=4.2)"
ssh fishtank "sudo systemctl start nfs-server; \
    grep -qF '$SRC_DIR' /etc/exports || echo '$SRC_DIR *(ro,insecure,async,no_subtree_check)' | sudo tee -a /etc/exports; \
    sudo exportfs -ra; sudo exportfs -v | grep -F '$SRC_DIR' || true"

echo "== $NODE: mount vers=4.2 + relay $SRC_NAME"
ssh "$NODE" "sudo mkdir -p '$MNT' && mkdir -p '$(dirname "$DST")' && \
    sudo mount -t nfs -o ro,vers=4.2,noatime fishtank.home.local:'$SRC_DIR' '$MNT' && \
    cp '$MNT/$SRC_NAME' '$DST.part' && mv '$DST.part' '$DST' && \
    sudo umount '$MNT'"

echo "== md5 both ends (the gate's provisioning witness)"
SRC_MD5=$(ssh fishtank "md5sum '$SRC'" | cut -d' ' -f1)
DST_MD5=$(ssh "$NODE" "md5sum '$DST'" | cut -d' ' -f1)
echo "  src=$SRC_MD5  dst=$DST_MD5"
[ "$SRC_MD5" = "$DST_MD5" ] || { echo "FAIL: MD5 MISMATCH"; exit 1; }

echo "== fishtank: export drained (org#13's close discipline)"
ssh fishtank "sudo sed -i '\#^$SRC_DIR #d' /etc/exports; sudo exportfs -ua; sudo systemctl stop nfs-server"

echo "== RELAY DONE: $NODE:$DST md5=$DST_MD5"
