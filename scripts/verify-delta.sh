#!/bin/bash
# verify-delta: the scoped verification contract (2026-12-10, owner directive:
# "verify only what changed, not full CBMC all the time").
#
# ROUNDS PAY FOR WHAT THEY CHANGED; MERGES PAY FOR EVERYTHING ONCE.
#
# Usage:
#   scripts/verify-delta.sh HEAD~1        # derive the round's changed-harness set from a diff range
#   scripts/verify-delta.sh -n HARNESS    # one explicit harness
#
# What it does (and NEVER does):
#   1. Derives the set of new/changed #[cfg(kani)] harnesses from the diff.
#   2. LINTS each harness body against the banked Kani hazard classes
#      (the wall-class taxonomy from docs/status 12-10* entries) — a lint hit
#      is a REFUSAL: fix the harness before paying any fishtank time.
#   3. Emits the ready-to-run batch recipe for the WARM fishtank worktree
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

declare -a QUEUE=()
if [ -n "$EXPLICIT" ]; then
  QUEUE=("$EXPLICIT")
else
  [ -z "$RANGE" ] && { echo "usage: verify-delta.sh <diff-range> | -n <harness>"; exit 1; }
  # Harnesses = fns added/changed inside cfg(kani) regions in the range.
  while read -r fn; do
    [ -n "$fn" ] && QUEUE+=("$fn")
  done < <(git diff "$RANGE" -U10 -- 'kernels/src' 'engine/src' \
      | grep -E "^[+-]" | grep -vE "^[+-]{3}" \
      | grep -oE "fn [a-z0-9_]+" | sed 's/fn //' | sort -u \
      | while read -r f; do
          grep -rl "cfg(kani)" kernels/src engine/src 2>/dev/null | xargs grep -l "fn ${f}\b" 2>/dev/null | head -1
        done | xargs -r -I{} true 2>/dev/null; \
    git diff "$RANGE" --name-only | while read -r fl; do
      [ -f "$fl" ] || continue
      grep -q "cfg(kani)" "$fl" || continue
      git diff "$RANGE" -- "$fl" | grep -E "^\+" | grep -oE "fn [a-z0-9_]+" | sed 's/fn //'
    done | sort -u)
fi

[ ${#QUEUE[@]} -eq 0 ] && { echo "verify-delta: no changed kani harnesses in scope — nothing to run."; exit 0; }

echo "=== verification bill: ${#QUEUE[@]} harness(es) ==="
REFUSED=0
for h in "${QUEUE[@]}"; do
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
  && for h in ${QUEUE[*]}; do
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
