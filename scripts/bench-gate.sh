#!/usr/bin/env bash
# bench-gate.sh -- the bench-real-model / bench-batch FINGERPRINT GATE RUNNER
# (2026-12-09 benchport round: the recorded benchsplit follow-up "port
# bench-real-model/bench-batch to the same arm-record shape").
#
# Runs bench-real-model + bench-batch on a model (each ALSO writing a
# structured BenchRecord via --out -- the text output the standing batteries
# grep is unchanged), then joins the records against recorded baselines with
# bench-gate-join.  FAIL CLOSED:
#   - fingerprints/argmax/NaN/det: EXACT-OR-FAIL (deterministic by design)
#   - tok/s: INFORMATIONAL -- outside BENCH_GATE_WARN_RATIO (default 1.40)
#     they WARN and the gate still passes (box load; fingerprints carry
#     correctness)
#   - a record with no baseline for its bench kind, a missing record file,
#     or a model-hash disagreement vs the baseline = FAIL, never a skip
#   - a baseline pinning no fingerprint is refused (the 2026-12-01 GLU
#     vacuous-PASS lesson)
#
# Usage (ON fishtank, from the repo root):
#   scripts/bench-gate.sh <model.gguf>
#
# Baselines: tools/bench-gpu/baselines/<model-stem>.real-model.json and
# <model-stem>.batch.json (BenchRecord JSONs whose fingerprint fields the
# gate pins -- everything absent is not pinned; at least one fingerprint
# must be pinned).  BENCH_GATE_SEED=1 copies this run's records into the
# baselines dir FIRST (they pin this run's fingerprints -- the join then
# trivially passes; use only to REGISTRY a newly validated baseline, and
# verify by eye that the fingerprints match the standing recorded values).
#
# Env:
#   BENCH_GATE_BASELINES     custom baseline dir (default tools/bench-gpu/baselines)
#   BENCH_GATE_WARN_RATIO    tok/s informational band (default 1.40)
#   BENCH_GATE_SKIP_BATCH=1  run only bench-real-model
#   BENCH_GATE_SKIP_RM=1     run only bench-batch
#   BENCH_GATE_SEED=1        seed baselines from this run's records (see above)
#   TEMPURA_BENCH_*          shape knobs, recorded in the record's shape
#                            fields and bisect_env; a bisected PASS is
#                            printed as such by the join
set -uo pipefail
cd "$(dirname "$0")/.."

MODEL="${1:?usage: bench-gate.sh <model.gguf>}"
BASELINES="${BENCH_GATE_BASELINES:-tools/bench-gpu/baselines}"
RATIO="${BENCH_GATE_WARN_RATIO:-1.40}"

STEM="$(basename "$MODEL" .gguf)"
RUNDIR="bench-gate-runs/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUNDIR" "$BASELINES"

log() { echo "[bench-gate] $*"; }

# --- build -------------------------------------------------------------------
log "building bench-real-model + bench-batch + bench-gate-join (release)..."
cargo build --manifest-path tools/bench-gpu/Cargo.toml --release \
    --bin bench-real-model --bin bench-batch --bin bench-gate-join || exit 1
# WHY: a rebuild lands tempura-kernels in a new fingerprinted out dir; the
# oxide PTX must be copied there again or the loader silently falls back to
# cuTile and the fingerprints/numbers are wrong (same loop as ppl-gate.sh).
for d in target/release/build/tempura-kernels-*/out; do
    [ -d "$d" ] || continue
    cp tools/oxide-gemv/oxide_gemv.ptx               "$d/oxide_q2_gemv.ptx" 2>/dev/null || true
    cp tools/oxide-gemv-q4k/oxide_gemv_q4k.ptx       "$d/oxide_q4k_gemv.ptx" 2>/dev/null || true
    cp tools/oxide-gemv-q6k/oxide_gemv_q6k.ptx       "$d/oxide_q6k_gemv.ptx" 2>/dev/null || true
    cp tools/oxide-decode-attn/oxide_decode_attn.ptx "$d/oxide_decode_attn.ptx" 2>/dev/null || true
    cp tools/oxide-argmax/oxide_argmax.ptx           "$d/oxide_argmax.ptx" 2>/dev/null || true
done

RM="target/release/bench-real-model"
BB="target/release/bench-batch"
JOIN="target/release/bench-gate-join"

RECORDS=()
FAILED=()

if [ "${BENCH_GATE_SKIP_RM:-0}" != "1" ]; then
    RM_REC="$RUNDIR/real-model.json"
    log "running bench-real-model (record -> $RM_REC)..."
    "$RM" "$MODEL" --out "$RM_REC" >"$RUNDIR/real-model.log" 2>&1
    if [ $? -ne 0 ] || [ ! -f "$RM_REC" ]; then
        log "bench-real-model FAILED (exit $?) -- tail of $RUNDIR/real-model.log:"
        tail -5 "$RUNDIR/real-model.log" | sed 's/^/    /'
        FAILED+=(real-model)
    else
        RECORDS+=("$RM_REC")
        log "bench-real-model done"
    fi
fi

if [ "${BENCH_GATE_SKIP_BATCH:-0}" != "1" ]; then
    BB_REC="$RUNDIR/batch.json"
    log "running bench-batch (record -> $BB_REC)..."
    "$BB" "$MODEL" --out "$BB_REC" >"$RUNDIR/batch.log" 2>&1
    if [ $? -ne 0 ] || [ ! -f "$BB_REC" ]; then
        log "bench-batch FAILED (exit $?) -- tail of $RUNDIR/batch.log:"
        tail -5 "$RUNDIR/batch.log" | sed 's/^/    /'
        FAILED+=(batch)
    else
        RECORDS+=("$BB_REC")
        log "bench-batch done"
    fi
fi

# --- baselines (fail closed when absent) --------------------------------------
BASELINE_ARGS=()
if [ "${BENCH_GATE_SEED:-0}" = "1" ]; then
    log "SEEDING baselines from this run's records (verify the fingerprints by eye!)"
    for rec in "${RECORDS[@]}"; do
        kind="$(basename "$rec" .json)"
        cp "$rec" "$BASELINES/$STEM.$kind.json"
        log "  seeded $BASELINES/$STEM.$kind.json"
    done
fi
for kind in real-model batch; do
    b="$BASELINES/$STEM.$kind.json"
    [ -f "$b" ] || { log "MISSING BASELINE (FAIL-CLOSED): $b"; FAILED+=("baseline:$kind"); }
    BASELINE_ARGS+=("--baseline" "$b")
done

if [ ${#RECORDS[@]} -eq 0 ]; then
    log "no records produced (FAIL-CLOSED)"
    exit 1
fi

log "joining ${#RECORDS[@]} record(s) against the baselines..."
"$JOIN" "${BASELINE_ARGS[@]}" --warn-ratio "$RATIO" "${RECORDS[@]}"
JOIN_RC=$?

# an arm that exited nonzero must fail the gate even if its record file
# happens to exist (stale from an earlier run)
if [ ${#FAILED[@]} -gt 0 ]; then
    log "FAILED ARMS/BASELINES: ${FAILED[*]}"
    [ $JOIN_RC -ne 0 ] || log "join said PASS but arms failed -- overriding to FAIL"
    exit 1
fi
cp bench-gate.json "$RUNDIR/bench-gate.json" 2>/dev/null || true
log "records + verdict kept in $RUNDIR/"
exit $JOIN_RC
