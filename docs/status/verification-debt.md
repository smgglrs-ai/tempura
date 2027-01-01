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

- **WHAT** the server batch.rs Kani trio (`admit_complete_slot_conservation_fixed_dims`,
  `preempt_conserves_requests_fixed_dims`, `swap_tier_accounting_fixed_dims`) —
  CI-SKIPped with recorded reasons in kani.yml's plan-server table (all three
  harnesses of the server suite; the empty-matrix shape is deliberate).
- **WHY deferred** the smallsort unwind-churn class: symex aborts paths on
  `same_allocation` inside `core::slice::sort` smallsort, reached through
  production `BatchScheduler::admit_new_requests`' `sort_by_key` over
  `InferenceRequest` (server/src/batch.rs:142). The harnesses are genuinely
  fixed-dims; the wall is in the production path they call.
- **HOLDING GATE** the TLA+ BatchScheduler conservation spec +
  NoDoubleSchedule + NoDoubleResident (tlc.yml, CI-gated) + the 13 `batch::`
  unit tests + `server/tests/moe_preempt_requeue.rs`.
- **TRIGGER** re-probed 2026-12-30 under Kani 0.69.0 (fishtank, 32G cap,
  the exact kani.yml flags): all three wall at the 300s cap mid-unwind with
  ZERO VCCs (iterations 1459/1467/1469), and a 3600s long-cap on the admit
  harness reached iteration 4349 (4372 same_allocation aborts) without
  reaching solve. The wall is Kani-version-bound (0.69's bundled
  beta-2026-12-22-class compiler; identical under rustc 1.99.1 and 1.101.0),
  NOT rustc-bound. Upgrades: a Kani release changing smallsort symex
  behavior, a cfg(kani) sort shim (the round-4/5 pattern), or a
  `#[kani::unwind]` cap over the smallsort.
- **ADDED** 2026-12-30, the org toolchain-alignment round (re-probe
  evidence: org #9 issuecomment-8216847973; prior measurement: verif-debt
  wave-3 fishtank arm 2026-12-25, tree 34694cbe, 240s cap / iteration 1092).

## Closed

(migrate entries here with the closing round/date)

## w4a16 AWQ roundtrip Kani shard (added 2027-01-01, #57 rung 1)

- WHAT: the `w4a16_awq_roundtrip_bounded` harness (a fully-symbolic packed
  word through `awq_dequant_f32`, asserting the exact per-slot roundtrip under
  the AWQ interleave; the shard that CAUGHT the group_size=-1 per-channel
  indexing bug, fixed + unit-pinned at 09614b0b).
- WHY deferred: VERIFIED locally twice under the org's 33 GB cap (~5-10 min),
  but the per-element `round_via_f16` conversion tree costs ~3 GB/slot and
  OOMs CI's smaller runners at every reduction tried (8-slot loop, symbolic
  slot index, 8 GB cap). CI is the merge boundary, so the shard moves here.
- HOLDING GATE: the LOCAL verification record (docs/status 2027-01-01d), the
  per-channel -1 unit pin, the layout pin, the bit-exact oracle fixture
  (114,688 elements vs vLLM 0.36's executing dequant), and the ppl gate
  (tempura/cpu == vllm at 1.0000).
- TRIGGER: a CI runner class with >= 32 GB for the Kani matrix, or a Kani/CBMC
  upgrade with a cheaper float-conversion encoding.

## w4a16 AWQ dequant Kani shard (added 2027-01-01, #57 rung 1)

- WHAT: a `w4a16_awq_dequant_bounded` harness for `awq_dequant_f32` (full
  index-safety + value-class bounds over symbolic packed words).
- WHY deferred: the per-element `round_via_f16` conversion's subnormal branch
  tree makes the CBMC formula OOM at every cap tried (33 GB and 56 GB, k=8/n=8
  two-group shape, even with only TWO symbolic words -- the 64 concrete
  elements' conversion trees alone exceed the cap). The gptq twin (same shape,
  plain f32 multiply, no conversion) verifies in ~20 s.
- HOLDING GATE: `w4a16_awq_roundtrip_bounded` (VERIFIED: full-symbolic packed
  word through dequant + the composition), the per-channel -1 unit pin, the
  layout pin, the bit-exact oracle fixture (114,688 elements vs vLLM 0.36's
  executing dequant), and the end-to-end ppl gate (tempura/cpu == vllm at
  1.0000).
- TRIGGER: a Kani/CBMC upgrade with a smaller float-conversion encoding, or a
  harness decomposition that stubs `f32_to_f16` (the value class then carried
  entirely by the unit + oracle gates).

- `marlin_scale_permute_bounded` / `marlin_zero_points_bounded` /
  `marlin_s0e5m3_bounded` (engine/src/marlin_staging.rs, #57 rung 2b):
  the three heavy staging harnesses. The multiset pair NEVER completed
  CBMC locally (2x 5400s timeouts at the 33 GB cap; the s0e5m3 twin
  VERIFIED locally in seconds but its f16-conversion tree OOMs CI's
  smaller runners -- the marlin_s0e5m3 CI casualty confirmed on PR
  #66, the awq-roundtrip class). Holding gates, all byte-exact: the
  golden fixture unit tests (vLLM's own staging outputs), the
  exhaustive index-map permutation unit test, the real-tensor probe
  arms (the census GPTQ q_proj incl. the split-half permutation; the
  parasail NVFP4 q_proj at max_abs 0.00028), and both ppl gates
  (15.5565 vs vLLM 15.5358; 7.2039 vs 7.1701). A future round can
  re-add slimmed harnesses; the shapes (64-element multiset proofs)
  need a smaller encoding.
