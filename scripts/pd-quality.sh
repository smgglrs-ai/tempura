#!/usr/bin/env bash
# p24 PD QUALITY gate (round 8): real-model teacher-forced perplexity
# where every chunk's KV session physically crosses the network transfer
# boundary between prefill and scoring (engine/examples/pd_eval.rs).
#
# Runs the monolithic eval::perplexity reference, then the PD arms:
#   loopback   — contiguous KV pages through the framed wire format +
#                PageAssembler (pages shipped REVERSED + one duplicate)
#   paged      — the production p24 protocol shape (PagedKvCache staging,
#                block-table absorption, materialize on the decode side)
#   nixl       — contiguous sessions over REAL NIXL/UCX (loopback
#                transport), multi-flush: one session per chunk
#   nixlpaged  — the coordinator's exact wire shape over real NIXL/UCX
#
# The transfer is lossless by design (f16->f32 up-convert on the wire,
# pinned bit-exact roundtrip), so the gate is EXACT NLL equality vs the
# monolithic path plus 0 NaN. Any delta is a bug, not a tolerance.
#
# Env:
#   MODEL          GGUF path (default: gemma-3-1b-it Q4_K_M from the cache)
#   CORPUS         corpus path (default: wikitext-2 wiki.test.raw from the
#                  eval cache; fetched from wikitext.smerity.com if absent)
#   CHUNKS         chunk count (default 16)
#   CTX            tokens per chunk (default 512)
#   ARMS           comma list (default: all four; nixl arms need the nixl
#                  feature, which this script builds)
set -euo pipefail

# aarch64 exception (#58, org #9 option b): repo pin is stable 1.101.0;
# aarch64's NEON gates need the nightly — env wins over rust-toolchain.toml.
if [ "$(uname -m)" = "aarch64" ]; then export RUSTUP_TOOLCHAIN=nightly-2027-01-01; fi

NIXL_PREFIX="${NIXL_PREFIX:-$HOME/.local/nixl152-ucx123}"
UCX_LIB="${UCX_LIB:-$HOME/.local/ucx123/lib}"
export LD_LIBRARY_PATH="$NIXL_PREFIX/lib64:$UCX_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NIXL_PLUGIN_DIR="$NIXL_PREFIX/lib64/plugins"

cd "$(dirname "$0")/.."

MODEL="${MODEL:-$HOME/.cache/tempura/models/gemma-3-1b-it-GGUF/gemma-3-1b-it-Q4_K_M.gguf}"
if [ ! -f "$MODEL" ]; then
    # laptop fallback
    MODEL="$HOME/.cache/tempura/models/qwen2.5-0.5b-instruct-q4_k_m.gguf"
fi
if [ ! -f "$MODEL" ]; then
    echo "FAIL: no model found; set MODEL=<path>"
    exit 1
fi

CORPUS="${CORPUS:-$HOME/.cache/tempura/eval/wikitext-2-raw/wikitext-2-raw/wiki.test.raw}"
if [ ! -f "$CORPUS" ]; then
    CORPUS="$HOME/.cache/tempura/eval/wikitext-2-raw/wiki.test.raw"
fi
if [ ! -f "$CORPUS" ]; then
    echo "corpus not found; fetching wikitext-2-raw-v1 into the eval cache..."
    mkdir -p "$HOME/.cache/tempura/eval/wikitext-2-raw"
    curl -sL -o "$HOME/.cache/tempura/eval/wikitext-2-raw/wikitext-2-raw-v1.zip" \
        https://wikitext.smerity.com/wikitext-2-raw-v1.zip
    unzip -o -q \
        "$HOME/.cache/tempura/eval/wikitext-2-raw/wikitext-2-raw-v1.zip" \
        -d "$HOME/.cache/tempura/eval/wikitext-2-raw"
fi

CHUNKS="${CHUNKS:-16}"
CTX="${CTX:-512}"
ARMS="${ARMS:-loopback,paged,nixl,nixlpaged}"

echo "=== pd-quality gate ==="
echo "  model:  $MODEL"
echo "  corpus: $CORPUS"
echo "  ctx: $CTX  chunks: $CHUNKS  arms: $ARMS"

# Memory rule: never run alongside another model-loaded instance.
MEM_FREE_MB=$(free -m | awk '/^Mem:/{print $7}')
if [ "${MEM_FREE_MB:-0}" -lt 4096 ]; then
    echo "FAIL: only ${MEM_FREE_MB} MiB free RAM — refusing to load a model"
    exit 1
fi

export TEMPURA_PPL_CTX="$CTX"
export TEMPURA_PPL_CHUNKS="$CHUNKS"
export TEMPURA_PD_NET="$ARMS"
export TEMPURA_PD_TOLERANCE=0

cargo build --release -p tempura-engine --features nixl --example pd_eval

exec target/release/examples/pd_eval "$MODEL" "$CORPUS"
