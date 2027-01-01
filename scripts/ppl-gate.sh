#!/usr/bin/env bash
# ppl-gate.sh -- the perplexity GATE RUNNER (2026-12-07 benchsplit redesign).
#
# Arms = (engine) x (device): bench-perplexity --engine tempura|llama
# --device cpu|cuda runs ONLY its arm and writes a structured PplRecord.
# This script launches the arms (CPU arms and ONE GPU arm at a time run in
# parallel -- the serial waste was a motivation for the redesign), joins
# the records with ppl-gate-join and FAILS CLOSED: a missing member of any
# pairing = FAIL, records that disagree on git_sha / model hash / corpus /
# eval shape are refused (the 2026-12-01 GLU vacuous-PASS lesson).
#
# Usage (ON fishtank, from the repo root):
#   scripts/ppl-gate.sh <model.gguf> [corpus.raw]
#
# Env:
#   PPL_GATE_PAIRS   ';'-separated pairings
#                    'engine/device:engine/device:ratio'
#                    (default: tempura/cuda vs llama/cuda and tempura/cpu
#                     vs llama/cpu at 1.10, plus tempura/cuda vs tempura/cpu
#                     at 1.10)
#   PPL_GATE_SCHED   auto (default) | parallel | serial.  auto runs the
#                    arms in parallel UNLESS a tempura/cpu arm is in the
#                    set -- that arm saturates every core, and the 2026-12-07
#                    A/B on Llama-3.1-8B (32 chunks) measured parallel as a
#                    net LOSS (6796s vs 5501s: contention inflated the CPU
#                    arm 5243->6789s, more than the ~573s of overlap it
#                    hid).  GPU-only pairings still parallelize.
#   PPL_GATE_SERIAL=1  alias for PPL_GATE_SCHED=serial (A/B validation;
#                    numbers are identical -- the arms are deterministic)
#   PPL_GATE_BUILD_FEATURES  override the bench-gpu feature set (e.g.
#                    "npu-intel" on CPU-only NPU hosts -- the laptop:
#                    cargo would otherwise build cutile and fail without
#                    a CUDA toolkit)
#   TEMPURA_NPU_BLOB  the zeolite-compiled .blob for --device npu arms
#                    (#26; laptop-only, /dev/accel/accel0 required; see
#                    scripts/ppl-gate-npu.md for the cross-host run)
#   TEMPURA_PPL_CHUNKS / _CTX / _OFFSET   eval shape (passthrough; join key)
#   every other TEMPURA_* knob is recorded in the arm's bisect_env and a
#   PASS computed with any of them set is printed as BISECTED
#   LLAMA_PPL         llama-perplexity binary
set -uo pipefail
# aarch64 exception (#58, org #9 option b): repo pin is stable 1.101.0;
# aarch64's NEON gates need the nightly — env wins over rust-toolchain.toml.
if [ "$(uname -m)" = "aarch64" ]; then export RUSTUP_TOOLCHAIN=nightly-2027-01-01; fi
cd "$(dirname "$0")/.."

MODEL="${1:?usage: ppl-gate.sh <model.gguf> [corpus.raw] [usage: see header]}"
CORPUS="${2:-}"
PAIRS="${PPL_GATE_PAIRS:-tempura/cuda:llama/cuda:1.10;tempura/cpu:llama/cpu:1.10;tempura/cuda:tempura/cpu:1.10}"
SCHED="${PPL_GATE_SCHED:-auto}"
[ "${PPL_GATE_SERIAL:-0}" = "1" ] && SCHED="serial"

RUNDIR="ppl-gate-runs/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUNDIR"

log() { echo "[ppl-gate] $*"; }

# --- collect the arms the pairings need -----------------------------------
declare -A ARMS=()
IFS=';' read -ra PAIR_LIST <<< "$PAIRS"
for pair in "${PAIR_LIST[@]}"; do
    IFS=':' read -ra sides <<< "$pair"
    [ "${#sides[@]}" -eq 3 ] || { echo "bad pairing '$pair'"; exit 2; }
    for side in "${sides[0]}" "${sides[1]}"; do
        ARMS["$side"]=1
    done
done
NPU_IN_SET=0
for arm in "${!ARMS[@]}"; do
    case "$arm" in
        */npu) NPU_IN_SET=1 ;;
    esac
done

# --- npu preflight (fail closed BEFORE any arm runs) -------------------------
if [ "$NPU_IN_SET" = "1" ]; then
    if [ ! -e /dev/accel/accel0 ]; then
        echo "[ppl-gate] FAIL-CLOSED: the pairing set demands an npu arm but this host has no NPU"
        echo "    (/dev/accel/accel0 absent). Run the npu arm on the NPU host per"
        echo "    scripts/ppl-gate-npu.md, gather the records, and join with ppl-gate-join."
        exit 2
    fi
    if [ -z "${TEMPURA_NPU_BLOB:-}" ]; then
        echo "[ppl-gate] FAIL-CLOSED: npu arms need TEMPURA_NPU_BLOB=<zeolite-compiled .blob>"
        exit 2
    fi
    if [ ! -f "$TEMPURA_NPU_BLOB" ]; then
        echo "[ppl-gate] FAIL-CLOSED: TEMPURA_NPU_BLOB='$TEMPURA_NPU_BLOB' is not a file"
        exit 2
    fi
fi

# --- build ------------------------------------------------------------------
# Feature set: npu arms need npu-intel (on top of the default cutile set on
# GPU hosts); PPL_GATE_BUILD_FEATURES replaces the set outright for
# CPU-only NPU hosts (the laptop: --no-default-features --features npu-intel).
BUILD_ARGS=()
if [ -n "${PPL_GATE_BUILD_FEATURES:-}" ]; then
    BUILD_ARGS+=(--no-default-features --features "$PPL_GATE_BUILD_FEATURES")
elif [ "$NPU_IN_SET" = "1" ]; then
    BUILD_ARGS+=(--features npu-intel)
fi
if [ -n "${PPL_GATE_BUILD_FEATURES:-}" ]; then
    BUILD_ARGS+=(--no-default-features --features "$PPL_GATE_BUILD_FEATURES")
elif [ "$NPU_IN_SET" = "1" ]; then
    BUILD_ARGS+=(--features npu-intel)
fi
log "building bench-perplexity + ppl-gate-join (release)${BUILD_ARGS[*]+ (features: ${BUILD_ARGS[*]})}..."
cargo build --manifest-path tools/bench-gpu/Cargo.toml --release \
    --bin bench-perplexity --bin ppl-gate-join "${BUILD_ARGS[@]}" || exit 1
# WHY: a rebuild lands tempura-kernels in a new fingerprinted out dir; the
# oxide PTX must be copied there again or the loader silently falls back to
# cuTile and the benchmark numbers are wrong (same loop as gpu-remote.sh).
for d in target/release/build/tempura-kernels-*/out; do
    [ -d "$d" ] || continue
    cp tools/oxide-gemv/oxide_gemv.ptx               "$d/oxide_q2_gemv.ptx" 2>/dev/null || true
    cp tools/oxide-gemv-q4k/oxide_gemv_q4k.ptx       "$d/oxide_q4k_gemv.ptx" 2>/dev/null || true
    cp tools/oxide-gemv-q6k/oxide_gemv_q6k.ptx       "$d/oxide_q6k_gemv.ptx" 2>/dev/null || true
    cp tools/oxide-decode-attn/oxide_decode_attn.ptx "$d/oxide_decode_attn.ptx" 2>/dev/null || true
    cp tools/oxide-argmax/oxide_argmax.ptx           "$d/oxide_argmax.ptx" 2>/dev/null || true
done
BIN="target/release/bench-perplexity"
JOIN="target/release/ppl-gate-join"
# The vLLM oracle arm (#57): the external reference for W4A16 checkpoints.
VLLM_PY="${VLLM_PY:-/data/w4a16/venv/bin/python}"
VLLM_PPL="scripts/vllm-ppl.py"

run_arm() {
    local engine="$1" device="$2"
    local rec="$RUNDIR/${engine}-${device}.json"
    local logf="$RUNDIR/${engine}-${device}.log"
    if [ "$engine" = "vllm" ]; then
        # The oracle arm: a python mirror of the eval.rs semantics, run
        # under the vLLM venv. Same record schema / join key.
        if [ ! -x "$VLLM_PY" ]; then
            log "FAIL-CLOSED: vllm arm needs VLLM_PY (default $VLLM_PY) -- not found"
            return 2
        fi
        local gitsha
        gitsha="$(git rev-parse HEAD 2>/dev/null || echo unknown)"
        if [ -n "$CORPUS" ]; then
            "$VLLM_PY" "$VLLM_PPL" "$MODEL" "$CORPUS" \
                --out "$rec" --git-sha "$gitsha" >"$logf" 2>&1
        else
            "$VLLM_PY" "$VLLM_PPL" "$MODEL" \
                --out "$rec" --git-sha "$gitsha" >"$logf" 2>&1
        fi
        local rc=$?
        if [ $rc -ne 0 ]; then
            log "ARM FAILED: $engine/$device (exit $rc) -- tail of $logf:"
            tail -5 "$logf" | sed 's/^/    /'
        else
            log "arm done: $engine/$device"
        fi
        return $rc
    fi
    if [ -n "$CORPUS" ]; then
        "$BIN" --engine "$engine" --device "$device" --out "$rec" \
            "$MODEL" "$CORPUS" >"$logf" 2>&1
    else
        "$BIN" --engine "$engine" --device "$device" --out "$rec" \
            "$MODEL" >"$logf" 2>&1
    fi
    local rc=$?
    if [ $rc -ne 0 ]; then
        log "ARM FAILED: $engine/$device (exit $rc) -- tail of $logf:"
        tail -5 "$logf" | sed 's/^/    /'
    else
        log "arm done: $engine/$device"
    fi
    return $rc
}

START=$(date +%s)
declare -A PIDS=() FAILED=()
if [ "$SCHED" = "auto" ] && printf '%s\n' "${!ARMS[@]}" | grep -q "^tempura/cpu$"; then
    log "SCHED auto: tempura/cpu arm present (saturates all cores) -> SERIAL (set PPL_GATE_SCHED=parallel to override)"
    SCHED="serial"
fi
if [ "$SCHED" = "serial" ]; then
    log "SERIAL mode: arms run one at a time"
    for arm in "${!ARMS[@]}"; do
        IFS='/' read -r engine device <<< "$arm"
        run_arm "$engine" "$device" || FAILED["$arm"]=1
    done
else
    # CPU arms all in parallel + ONE GPU arm at a time (the GPU serializes
    # VRAM/context; the CPU arms fill the otherwise-idle host).  npu arms
    # run serially in the foreground too -- one NPU, and its LPDDR shares
    # the host (never contend with a saturating CPU arm).
    CPU_ARMS=() GPU_ARMS=() NPU_ARMS=()
    for arm in "${!ARMS[@]}"; do
        case "$arm" in
            */cpu) CPU_ARMS+=("$arm") ;;
            */cuda) GPU_ARMS+=("$arm") ;;
            */npu) NPU_ARMS+=("$arm") ;;
            *) echo "unsupported device in arm '$arm'"; exit 2 ;;
        esac
    done
    for arm in "${CPU_ARMS[@]}"; do
        IFS='/' read -r engine device <<< "$arm"
        log "launching (bg): $engine/$device"
        run_arm "$engine" "$device" & PIDS["$arm"]=$!
    done
    for arm in "${GPU_ARMS[@]}"; do
        IFS='/' read -r engine device <<< "$arm"
        log "running (fg, GPU-exclusive): $engine/$device"
        run_arm "$engine" "$device" || FAILED["$arm"]=1
    done
    for arm in "${NPU_ARMS[@]}"; do
        IFS='/' read -r engine device <<< "$arm"
        log "running (fg, NPU-exclusive): $engine/$device"
        run_arm "$engine" "$device" || FAILED["$arm"]=1
    done
    for arm in "${!PIDS[@]}"; do
        if ! wait "${PIDS[$arm]}"; then
            FAILED["$arm"]=1
        fi
    done
fi
ELAPSED=$(( $(date +%s) - START ))

# --- join (fail closed) ------------------------------------------------------
JOIN_ARGS=()
IFS=';' read -ra PAIR_LIST <<< "$PAIRS"
for pair in "${PAIR_LIST[@]}"; do
    JOIN_ARGS+=(--pair "$pair")
done
RECORDS=()
for arm in "${!ARMS[@]}"; do
    IFS='/' read -r engine device <<< "$arm"
    RECORDS+=("$RUNDIR/${engine}-${device}.json")
done

log "arms finished in ${ELAPSED}s; joining (${#RECORDS[@]} records)"
"$JOIN" "${JOIN_ARGS[@]}" "${RECORDS[@]}"
JOIN_RC=$?

# an arm that exited nonzero must fail the gate even if its record file
# happens to exist (stale from an earlier run)
if [ ${#FAILED[@]} -gt 0 ]; then
    log "FAILED ARMS: ${!FAILED[*]}"
    [ $JOIN_RC -ne 0 ] || log "join said PASS but arms failed -- overriding to FAIL"
    exit 1
fi
cp ppl-gate.json "$RUNDIR/ppl-gate.json" 2>/dev/null || true
log "records + verdict kept in $RUNDIR/"
exit $JOIN_RC
