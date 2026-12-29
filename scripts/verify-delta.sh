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
  # server/src joined the search paths 2026-12-29: the batch.rs Kani trio
  # (issue #35's vacuity repair) lives there and any round pulling those
  # manifest rows tripped SOURCE NOT FOUND (the pre-existing miss).
  file=$(grep -rl "fn ${fn}\b" kernels/src engine/src server/src 2>/dev/null | head -1)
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
    # comment lines between the proof attr and the fn must not reset pend
    # (the q8_k_bsums_partition class: doc comments there made the lint
    # under-count the harnesses of that file -- a fail-closed hole, #37 wave 1)
    pend && /^[[:space:]]*\/\// { next }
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
  BILL[$EXPLICIT]="[explicit]"
else
  [ -z "$RANGE" ] && { echo "usage: verify-delta.sh <diff-range> | -n <harness>"; exit 1; }

  # -- changed source fns, by REGION: every fn owning a changed hunk line,
  # new side mapped against the worktree, deleted side against the old
  # blob (a body-only edit changes no `fn` signature line, so naive
  # name extraction misses it -- the hunk-line map is the contract).
  fn_starts_of() { # $1=file ("-" = stdin); prints "<lineno>\t<fn>"
    grep -nE "^[[:space:]]*(pub(\(crate\))? )?(unsafe )?fn [a-z0-9_]+(<.*>)?\(" "$1" 2>/dev/null \
      | sed -E 's/^([0-9]+):[[:space:]]*(pub(\(crate\))? )?(unsafe )?fn ([a-z0-9_]+).*/\1\t\5/' || true
  }
  owning_fns() { # stdin: changed line numbers, one per line; $1: fn map file
    awk -F'\t' -v map="$1" '
      NR==FNR { n++; starts[n]=$1; names[n]=$2; next }
      { l=$1+0; owner=""; lo=1; hi=n
        while (lo<=hi) { mid=int((lo+hi)/2); if (starts[mid]<=l) { owner=names[mid]; lo=mid+1 } else { hi=mid-1 } }
        if (owner!="") print owner }' "$1" -
  }
  # hunk_lines old|new  (stdin: `git diff -- <file>` for ONE file)
  # Prints changed-line NUMBERS (to be mapped to owning fns) plus "FILE"
  # markers for changed STRUCTURAL lines (mod/use/impl/struct/const/static/
  # macros) that belong to no single fn. Comment and attribute lines are
  # DROPPED: they cannot change what a harness verifies, and dropping them
  # is what keeps comment-only edits from pulling anything.
  hunk_lines() {
    awk -v side="$1" '
      function consider(ln, text,   body) {
        body = substr(text, 2)
        if (body ~ /^[[:space:]]*(\/\/|\/\*|\*(\/|[[:space:]]|$))/) return
        if (body ~ /^[[:space:]]*#\[/) return
        if (body ~ /^[[:space:]]*(pub )?(mod|use|impl|struct|enum|trait|type|union)[ (:<]/) { print "FILE"; return }
        if (body ~ /^[[:space:]]*(pub )?const[ (]/) { print "FILE"; return }
        if (body ~ /^[[:space:]]*(pub(\([^)]*\))? )?static[ (]/) { print "FILE"; return }
        if (body ~ /^[[:space:]]*[a-z_]+![:{ ]/) { print "FILE"; return }
        print ln
      }
      /^@@/ {
        so=$2; sn=$3; sub(/^[-+]/, "", so); sub(/^[-+]/, "", sn)
        split(so, ao, ","); split(sn, an, ",")
        lno=ao[1]+0; lnn=an[1]+0
        inhunk=1; next
      }
      inhunk && /^(---|\+\+\+)/ { inhunk=0; next }
      inhunk {
        c = substr($0, 1, 1)
        if (c == "\\") next
        if (c == " " || c == "") { lno++; lnn++; next }
        if (c == "+") { if (side=="new") consider(lnn, $0); lnn++; next }
        if (c == "-") { if (side=="old") consider(lno, $0); lno++; next }
      }
    ' 2>/dev/null
  }

  CHANGED_FNS=""
  FILE_FALLBACK=""
  while read -r fl; do
    [ -f "$fl" ] || continue
    diff_out=$(git diff "$RANGE" -- "$fl")
    [ -n "$diff_out" ] || continue
    cur_map=$(mktemp); old_map=$(mktemp)
    fn_starts_of "$fl" > "$cur_map"
    fn_starts_of - <<< "$(git show "$RANGE:$fl" 2>/dev/null)" > "$old_map"
    new_lines=$(hunk_lines new <<< "$diff_out" || true)
    old_lines=$(hunk_lines old <<< "$diff_out" || true)
    if grep -qx 'FILE' <<< "$new_lines" || grep -qx 'FILE' <<< "$old_lines"; then
      FILE_FALLBACK="$FILE_FALLBACK $fl"
    fi
    clean_new=$(grep -vx 'FILE' <<< "$new_lines" || true)
    clean_old=$(grep -vx 'FILE' <<< "$old_lines" || true)
    fns=$( { owning_fns "$cur_map" <<< "$clean_new"
             owning_fns "$old_map" <<< "$clean_old"; } | sort -u)
    for f in $fns; do CHANGED_FNS="$CHANGED_FNS $f"; done
    rm -f "$cur_map" "$old_map"
  done < <(git diff "$RANGE" --name-only -- 'kernels/src' 'engine/src' | sort -u)
  CHANGED_FNS=$(echo "$CHANGED_FNS" | tr ' ' '\n' | sort -u)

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

  # (1a)+(1b)+(3): changed harness bodies pull themselves; a changed source
  # fn pulls every manifest harness naming it; uncovered changed fns fall
  # back to the conservative same-file pull.
  for f in $CHANGED_FNS; do
    [ -n "$f" ] || continue
    if [ -n "${MROW[$f]:-}" ]; then
      BILL[$f]="${BILL[$f]:-} [own body changed]"
    elif [ -n "${COVERMAP[$f]:-}" ]; then
      for h in ${COVERMAP[$f]}; do
        BILL[$h]="${BILL[$h]:-} [changed fn: $f]"
      done
    else
      for fl in $CHANGED_KANI_FILES; do
        if grep -qE "fn ${f}\b" "$fl" 2>/dev/null; then
          while read -r h; do
            [ -n "$h" ] && BILL[$h]="${BILL[$h]:-} [same-file fallback: $f in $(basename "$fl")]"
          done < <(kani_harnesses_in "$fl")
        fi
      done
    fi
  done
  # (3b) file-level regions (mod/struct/const/macro edits) pull the whole
  # changed kani-bearing file's harnesses -- conservative by construction.
  for fl in $FILE_FALLBACK; do
    case " $CHANGED_KANI_FILES " in
      *" $fl "*) ;;
      *) continue ;;
    esac
    while read -r h; do
      [ -n "$h" ] && BILL[$h]="${BILL[$h]:-} [file-level region changed: $(basename "$fl")]"
    done < <(kani_harnesses_in "$fl")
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
       vccs=\$(grep -oE "Generated [0-9]+ VCC" /tmp/opencode/probe-\$h.log | tail -1)
       echo "   \$h: \$vccs  (wall-class if > ~50000 or absent — CUT before solving)"
     done'

# For each probe survivor: the real solve (one at a time, memory-gated only —
# the 2026-12-22 amendment: solver legs gate on MEMORY (>=40 GB free, one
# our-CBMC at a time), NO load bar; measurement legs record ambient instead
# of gating on it):
#   bash -c 'ulimit -v 33400000; timeout 2400 cargo kani --package tempura-kernels \
#     -Z unstable-options --ignore-global-asm --harness <name>'
#
# THE CONTRACT: rounds run exactly this queue. The FULL kani suite + the full ppl
# gate run ONCE at the merge boundary (CI runs the complete set there too).
# The heat classes this lint encodes are documented in docs/status 2026-12-10*.
EOF
