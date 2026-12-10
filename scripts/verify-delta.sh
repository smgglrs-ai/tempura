#!/bin/bash
# verify-delta: the scoped verification contract (2026-12-10, owner directive:
# "verify only what changed, not full CBMC all the time").
#
# ROUNDS PAY FOR WHAT THEY CHANGED; MERGES PAY FOR EVERYTHING ONCE.
#
# Usage:
#   scripts/verify-delta.sh HEAD~1        # derive the round's bill from a diff range
#   scripts/verify-delta.sh -n HARNESS    # one explicit harness
#
# What it does (and NEVER does):
#   1. Derives the bill from CHANGED SOURCE REGIONS via the coverage
#      manifest (scripts/kani_manifest.tsv, the 2026-12-10l harness-shard
#      contract): a changed source fn pulls every harness whose manifest
#      `covers` names it; a changed harness body pulls itself. Regions
#      without manifest rows fall back to the conservative pre-manifest
#      rule (all harnesses in the changed kani-bearing file).
#   2. REFUSES fail-closed when a CHANGED kani-bearing file holds any
#      harness without a manifest row (the manifest growth rule: rows are
#      born with the harness; retro-filled at first touch).
#   3. LINTS each harness body against the banked Kani hazard classes
#      (the wall-class taxonomy from docs/status 12-10* entries) — a lint
#      hit is a REFUSAL: fix the harness before paying any fishtank time.
#   4. Emits the ready-to-run batch recipe for the WARM fishtank worktree
#      with the VCC-COUNT PROBE FIRST (timeout 240: the count appears after
#      symex, long before the solve; kill wall-class shapes at minute 4, not
#      minute 40) and the real cap (ulimit -v 33400000 — systemd-run
#      MemoryMax silently no-ops on fishtank) for the survivors.
#   THIS SCRIPT NEVER RUNS CBMC/KANI LOCALLY. Ever. The laptop executes
#   grep and prints a command. The solver work happens on fishtank only.

set -euo pipefail
RANGE=""
EXPLICIT=""
while [ $# -gt 0 ]; do
  case "$1" in
    -n) EXPLICIT="$2"; shift 2 ;;
    *) RANGE="$1"; shift ;;
  esac
done

MANIFEST="$(cd "$(dirname "$0")" && pwd)/kani_manifest.tsv"
[ -f "$MANIFEST" ] && MANIFEST_ABS="$(readlink -f "$MANIFEST")" || MANIFEST_ABS="$MANIFEST"

HAZARD_PATTERNS=(
  "f16_to_f32.*kani::any|kani::any.*f16_to_f32"
  "for .* in 0\.\.256"
  "kani::any::<u16>"
)
HAZARD_MSG=(
  "symbolic f16 bits through the 65536-way LUT decode (the 12-10i class: fence the DECODED value, pin d concrete — it carries no index arithmetic)"
  "per-element assert loops over the full block (the f80fda4 class: sample ONE element per plane; the value identities live in Verus/proptest)"
  "raw u16 symbolic feeding a table select (structure the input as biased payload bytes)"
)

lint_harness() {
  local fn="$1" file="" body="" hit=0
  file=$(grep -rl "fn ${fn}\b" kernels/src engine/src 2>/dev/null | head -1)
  [ -z "$file" ] && { echo "  LINT: $fn — SOURCE NOT FOUND"; return 1; }
  body=$(awk "/fn ${fn}\(/,/^}/" "$file")
  for i in "${!HAZARD_PATTERNS[@]}"; do
    if echo "$body" | grep -qE "${HAZARD_PATTERNS[$i]}"; then
      echo "  LINT-REFUSED: $fn — ${HAZARD_MSG[$i]} ($file)"
      hit=1
    fi
  done
  [ "$hit" = "0" ] && echo "  lint ok: $fn"
  return $hit
}

# list the #[kani::proof] harness fn names in a file (attribute lines between
# the proof attr and the fn are skipped)
kani_harnesses_in() {
  awk '
    /kani::proof/ { pend=1; next }
    pend && /^ *#\[/ { next }
    pend && /fn [a-z0-9_]+\(/ {
      match($0, /fn [a-z0-9_]+/)
      print substr($0, RSTART+3, RLENGTH-3); pend=0; next
    }
    pend && !/fn / { pend=0 }
  ' "$1"
}

# -- the manifest ---------------------------------------------------------------

declare -A MROW       # harness -> its source file
declare -A COVERMAP   # covered fn -> space-separated harnesses
while IFS=$'\t' read -r h f c || [ -n "$h" ]; do
  case "$h" in ''|'#'*) continue ;; esac
  MROW[$h]="$f"
  IFS=',' read -ra toks <<< "$c"
  for t in "${toks[@]}"; do
    t="${t// /}"
    [ -z "$t" ] && continue
    COVERMAP[$t]="${COVERMAP[$t]:-} $h"
  done
done < "$MANIFEST_ABS"

declare -A BILL=()
BILL_REASONS=""

if [ -n "$EXPLICIT" ]; then
  BILL[$EXPLICIT]="explicit"
else
  [ -z "$RANGE" ] && { echo "usage: verify-delta.sh <diff-range> | -n <harness>"; exit 1; }

  # changed fns (definitions or call-site edits) + changed kani-bearing files
  CHANGED_FNS=$(git diff "$RANGE" -U0 -- 'kernels/src' 'engine/src' \
    | grep -E "^[+-]" | grep -vE "^[+-]{3}" \
    | grep -oE "fn [a-z0-9_]+" | sed 's/fn //' | sort -u || true)
  CHANGED_KANI_FILES=$(git diff "$RANGE" --name-only -- 'kernels/src' 'engine/src' \
    | while read -r fl; do
        [ -f "$fl" ] || continue
        grep -q "kani::proof" "$fl" && echo "$fl"
      done | sort -u || true)

  # (2) fail-closed completeness: every harness in a CHANGED kani file has a row
  MISSES=0
  for fl in $CHANGED_KANI_FILES; do
    while read -r h; do
      [ -n "$h" ] || continue
      if [ -z "${MROW[$h]:-}" ]; then
        echo "  MANIFEST-REFUSED: harness $h ($fl) has no kani_manifest.tsv row"
        MISSES=1
      fi
    done < <(kani_harnesses_in "$fl")
  done
  [ "$MISSES" = "1" ] && {
    echo "REFUSED — the harness-shard contract requires every CHANGED file's harnesses to carry manifest rows (born with the harness, retro-filled at first touch)."
    exit 1
  }

  # (1a) changed harness bodies pull themselves
  for f in $CHANGED_FNS; do
    if [ -n "${MROW[$f]:-}" ]; then
      BILL[$f]="own body changed"
    elif [ -n "${COVERMAP[$f]:-}" ]; then
      # (1b) a changed source fn pulls every harness whose manifest names it
      for h in ${COVERMAP[$f]}; do
        BILL[$h]="${BILL[$h]:-} (changed fn: $f)"
      done
    else
      # (3) fallback: a changed fn with no manifest coverage in a
      # kani-bearing file pulls that file's harnesses (conservative)
      for fl in $CHANGED_KANI_FILES; do
        if grep -qE "fn ${f}\b" "$fl" 2>/dev/null; then
          while read -r h; do
            [ -n "$h" ] && BILL[$h]="${BILL[$h]:-} (same-file fallback: $f in $fl)"
          done < <(kani_harnesses_in "$fl")
        fi
      done
    fi
  done
fi

[ ${#BILL[@]} -eq 0 ] && { echo "verify-delta: no manifest-covered or changed harnesses in scope — nothing to run."; exit 0; }

QUEUE=$(printf '%s\n' "${!BILL[@]}" | sort -u)
echo "=== verification bill: $(echo "$QUEUE" | grep -c .) harness(es) — derived via kani_manifest.tsv ==="
for h in $QUEUE; do
  echo "  $h  <-${BILL[$h]}"
done
REFUSED=0
for h in $QUEUE; do
  lint_harness "$h" || REFUSED=1
done
if [ "$REFUSED" = "1" ]; then
  echo "REFUSED by the hazard lint — fix the harness classes above before submitting."
  exit 1
fi

cat <<EOF

=== ready-to-run recipe (execute the PROBE pass first; survivors get the solve) ===
ssh -o ConnectTimeout=10 fishtank.home.local 'cd ~/Code/github.com/smgglrs-ai/kani-displace-w1 \
  && git fetch origin ggml-displace && git checkout origin/ggml-displace \
  && for h in $QUEUE; do
       echo "== \$h PROBE";
       bash -c "ulimit -v 33400000; timeout 240 cargo kani --package tempura-kernels \
         -Z unstable-options --ignore-global-asm --harness \$h" > /tmp/opencode/probe-\$h.log 2>&1 \\
         || true
       vccs=\$(grep -oE "[0-9]+ verification conditions" /tmp/opencode/probe-\$h.log | tail -1)
       echo "   \$h: \$vccs  (wall-class if > ~50000 or absent — CUT before solving)"
     done'

# For each probe survivor: the real solve (one at a time, re-check load between):
#   bash -c 'ulimit -v 33400000; timeout 2400 cargo kani --package tempura-kernels \
#     -Z unstable-options --ignore-global-asm --harness <name>'
#
# THE CONTRACT: rounds run exactly this queue. The FULL kani suite + the full ppl
# gate run ONCE at the merge boundary (CI runs the complete set there too).
# The heat classes this lint encodes are documented in docs/status 2026-12-10*.
EOF
