# Verification debt backlog

Tracked deferred proofs (policy 2026-12-23 — see AGENTS.md "Formal
Verification"). A debt entry is a first-class deliverable, never a silent
skip: dedicated batch proof rounds (Kani on fishtank, ALWAYS under the
memory cap + timeout) burn this file down.

## Entry format

- **WHAT** the uncovered property is
- **WHY** deferred (which tier the change landed at)
- **HOLDING GATE** — the cheapest check keeping it safe today
- **TRIGGER** — what upgrades it (touch by a Tier-0 structure, a batch
  proof round, a CI harness-count delta)
- **ADDED** — date + round/branch

## Open entries

- **WHAT** Kani bounded-safety harnesses for `PrefixBlockTable`
  (engine/src/prefix_cache.rs): the chain-hash walk, `admit_prefix`
  clone-simulation, `make_room` leaf-eviction arithmetic, and
  `store_span` slice bounds under symbolic sizes.
- **WHY deferred** the block-granular prefix table landed at Tier-0
  shape (budget invariant that outlives one call) but no Kani-bearing
  harness existed in the file to inherit, and the round's compute
  hosts (GB10 d33b) carry no Kani install; fishtank was held by the
  determinism track through the round (#25, branch prefix-block).
- **HOLDING GATE** the exhaustive unit battery: 31 tests in
  engine/src/prefix_cache.rs pinning roundtrip/partial-tail/reply-span
  recovery/shared-prefix-single-store/churn-skip/leaf-only-eviction-
  no-holes/exact-budget-accounting/admit-prefix-tight-budget/reassembly
  bits + `KvSnapshot::push_into/slice_bits` bounds; the GPU pin
  `test_prefix_snapshot_range_raw_bits` (all three pool dtypes,
  fail-closed ranges) + the warm-vs-cold equivalence gate on the 8B.
- **TRIGGER** a fishtank Kani slot (add harnesses + `scripts/
  kani_manifest.tsv` rows for prefix_cache.rs at first touch), or the
  next batch proof round.
- **ADDED** 2026-12-26, #25 prefix-block.

## Closed

(migrate entries here with the closing round/date)
