#!/usr/bin/env bash
# EP round 29 — export the three rank shards of Qwen4-35B-A3B (run ON the
# host holding the model; fishtank: /data/qwen4). The canonical input is
# the SPLIT UD form or the proven-identical merged model.gguf; the exported
# shards are loadable GGUFs (rank-local experts + replicated non-MoE).
# VERIFY=1 adds the loader-path bit-exact gate per shard. KEEP=1 skips
# existing shards.
set -euo pipefail
SRC=${SRC:-/data/qwen4/model.gguf}
OUT=${OUT:-/data/qwen4/ep}
BIN=${BIN:-./target/release/examples/q4_shard_export}
mkdir -p "$OUT"
for r in 0 1 2; do
    if [ -n "${KEEP:-}" ] && [ -f "$OUT/shard$r.gguf" ]; then
        echo "keep existing shard$r"; continue
    fi
    args=(--in "$SRC" --world 3 --rank "$r" --out "$OUT/shard$r.gguf")
    if [ -n "${VERIFY:-}" ]; then args+=(--verify); fi
    "$BIN" "${args[@]}" | tee "/tmp/ep-export-r$r.log"
done
echo EXPORT-ALL-DONE

# Provenance proof (run once, recorded in docs/status 2026-12-10f):
#   q4_shard_export --in model.gguf --compare <split-shard-1>  \
#     => MODELS-IDENTICAL 35173580288 B across 912 physical tensors
