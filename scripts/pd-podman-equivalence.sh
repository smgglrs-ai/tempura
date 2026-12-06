#!/usr/bin/env bash
# p24 PD-disaggregation gate in PODMAN CONTAINERS (run on the GPU host).
#
# Two containers on a dedicated podman bridge network (separate netns —
# UCX cannot shortcut through host shared memory, the TCP path is
# exercised for real), plus a third for the single-process reference.
# Tokens must be identical.
#
# Requirements on the host: podman, the example built in the worktree
# (cargo build -p tempura-engine --features nixl --example nixl_pd),
# NIXL+UCX at ~/.local/{nixl,ucx}, system abseil libs (staged into a
# bind mount — the minimal fedora base lacks them).
set -euo pipefail

NET=tempura-pd
IMG=registry.fedoraproject.org/fedora:45
PORT=9753
N_TOKENS=5
WT="$(cd "$(dirname "$0")/.." && pwd)"

ENVS=(-e LD_LIBRARY_PATH=/opt/nixl/lib64:/opt/ucx/lib:/opt/abseil
      -e NIXL_PLUGIN_DIR=/opt/nixl/lib64/plugins
      -e UCX_TLS=tcp,self,sm
      -e UCX_NET_DEVICES=eth0)
MOUNTS=(-v "$WT/target/debug/examples:/work:ro"
        -v "$HOME/.local/nixl:/opt/nixl:ro"
        -v "$HOME/.local/ucx:/opt/ucx:ro"
        --security-opt label=disable)

# stage the system abseil libs for the bind mount (minimal base lacks them)
ABSEIL_DIR=/tmp/opencode/pd-abseil
mkdir -p "$ABSEIL_DIR"
cp -a /usr/lib64/libabsl*.so* "$ABSEIL_DIR"/
MOUNTS+=(-v "$ABSEIL_DIR:/opt/abseil:ro")

cleanup() {
    podman rm -f pd-decode >/dev/null 2>&1 || true
    podman network rm $NET >/dev/null 2>&1 || true
}
trap cleanup EXIT

podman network create $NET >/dev/null 2>&1 || podman network create $NET >/dev/null

echo "== single-process reference (container) =="
LOCAL=$(podman run --rm "${ENVS[@]}" "${MOUNTS[@]}" $IMG /work/nixl_pd local /tmp/pd "$N_TOKENS" 2>/dev/null)
echo "$LOCAL"

echo "== decode + prefill containers on network $NET =="
podman run -d --name pd-decode --network $NET "${ENVS[@]}" "${MOUNTS[@]}" \
    $IMG /work/nixl_pd decode /tmp/pd "$N_TOKENS" 0.0.0.0:$PORT >/dev/null
sleep 5

PREFILL=$(podman run --rm --name pd-prefill --network $NET "${ENVS[@]}" "${MOUNTS[@]}" \
    $IMG /work/nixl_pd prefill /tmp/pd "$N_TOKENS" pd-decode:$PORT 2>/dev/null)
echo "$PREFILL"

sleep 3
DECODE=$(podman logs pd-decode 2>/dev/null | grep TOKENS)
echo "$DECODE"

if [ -z "$DECODE" ] || [ "$(echo "$LOCAL" | grep TOKENS)" != "$DECODE" ]; then
    echo "FAIL: containerized PD tokens differ from single-process reference"
    podman logs pd-decode 2>/dev/null | tail -5 || true
    exit 1
fi
echo "PASS: containerized PD over NIXL/UCX (separate netns) is token-identical to single-process"
