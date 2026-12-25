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

Populated by the #21 bulk audit (2026-12-24, branch debt-audit). Burned
down by the verif-debt round (2026-12-24/25, branch verif-debt, issues
#34-#38): classes B, C, D, E and A1/A3 are CLOSED (records below); the
remaining open entries are A2 (owned by the idiomatic-wave1 round) and
F1's standing-leg residue.

### A. Registry rows owed (issue #34)

- **A2 — Idiomatic displacement rows (2 impls, 0 rows).** WHAT:
  IdiomaticVecDotQ4kQ8k / IdiomaticVecDotQ6kQ8k (kernels/src/idiomatic/
  vec_dot.rs) — the module's own doc contract says "registry-gated in
  kernel-verify" and the rows are absent. HOLDING GATE: runtime
  bit-equality tests vs the ggml arm. TRIGGER: registry-repair round
  (first touch of idiomatic/). ADDED: 2026-12-24 (#21 audit). STILL
  OPEN — the verif-debt round did NOT touch kernels/src/idiomatic/
  production (collision guard: the owner's idiomatic-wave1 branch holds
  it). Note: that round ALSO owes the 3 kani_manifest rows for the
  file's harnesses if it rewrites them (the verif-debt round seeded
  rows for the CURRENT-tree harnesses @ 9ace18f3 — dedupe at merge).

### F. Dormant gates (tracked in issue #29's update; residue → issue #34)

- **F1 — kernel-verify gpu_tests standing leg.** WHAT: the cutile-gated
  cpu-vs-gpu dual-pipeline suite exists (3d30a47) and was RUN FOR THE
  FIRST TIME by the verif-debt wave-3 leg (2026-12-25, fishtank-gpu,
  nvcc 13.5.37: **88 passed / 0 failed**, 65-kernel registry — issue
  #34 comment issuecomment-8050933499): its greenness is now CLAIMED
  for tree 34694cbe. WHAT REMAINS: no STANDING leg (CI has no CUDA
  runner; no battery leg is wired) — the next drift is again unguarded
  until re-run. HOLDING GATE: the recorded green run + the plain
  (featureless) kernel-verify suite in CI. TRIGGER: a standing fishtank
  battery leg or a self-hosted CUDA CI runner. ADDED: 2026-12-24
  (#21 audit); updated 2026-12-25 (verif-debt wave 3).

## Closed

(condensed closing records — full history in git + the issue threads)

- **A1 — GPU rows (5 impls).** CLOSED 2026-12-25 (verif-debt, w2k3 @
  067678a): the 5 Cuda* rows wired cfg(cutile)-gated inside
  verified_equivalent_registry + the ROOT-CAUSE fix (kernel-verify's
  cutile feature never forwarded tempura-kernels/cuda — the rows were
  structurally uncompilable on ANY host, not merely missing). Wave-3
  cutile leg: green, 65 kernels registered, Verus lemma citations
  verified. F1's first-run residue tracked above.
- **A3 — CPU families with no impl.** CLOSED 2026-12-25 (verif-debt,
  w2k1 @ e7ea3f6/1f64dd6 + w2k2 @ 9882f8f): 27 rows + 16 dual-pipeline
  comparator arms across 15 families (tl2, mxfp4, turboquant, fused,
  allreduce, sampling, sampler_chain, matmul, mul_mat, repack_llama,
  repack_llama2, flash_attn_llama, vec_llama, quants_llama_neon +
  vec_dot_avx2's pre-existing-but-unrowed 10). Two honest refutations:
  sampler_advanced has NO in-tree reference pair (self-written-reference
  anti-pattern; llama.cpp crossval is the follow-up); CudaPolarQuant is
  todo!(). Pending arms recorded in-rows: neon bodies need aarch64
  (rides #7), avx512vnni GEMM + avx512 f32-dot need an avx512 host.
  TWO PRODUCTION BUGS found by the new gates, fixed in-round:
  repack_i2s_to_tl2 decoded k%128!=0 tails as zero weights +
  i2s_extract_trit OOB (e7ea3f6); flash_attn_llama's inverted rv2 ratio
  read V head 0 for every MHA head and past the V buffer on GQA
  (9882f8f).
- **B1 — server/batch.rs vacuous trio.** CLOSED 2026-12-25 (verif-debt,
  w2f @ 41a1838): tautologies replaced by 3 fixed-dims harnesses driving
  the REAL BatchScheduler (TLA+ property shapes). Wave-3 MEASURED wall:
  symex unwinds production admit_new_requests' sort_by_key smallsort
  past 1092 iterations @240s, no VCCs — recorded in kani.yml's plan-server
  SKIP table with levers named (#[kani::unwind] cap / cfg(kani) sort
  shim, the round-4/5 pattern). Holding: TLA+ spec + 13 batch:: unit
  tests + moe_preempt_requeue (E4).
- **B2 — restated index-math.** CLOSED 2026-12-25 (verif-debt, w2g @
  f6354aa + w2h @ ff6da48): all 6 harnesses re-pointed at extracted
  pure fns that production now calls (mla_absorbed_row_width,
  mla_causal_attend_len, mla_head_row_base, mla_kv_row_base,
  mla_rope_pair_addr, dequant_group_range, dequant_i4_byte_index,
  iq4xs_simd_src_offset, iq4xs_simd_store_offset). Wave-3: ALL 6 PASS
  (VCCs 24–37585; mla_rope a 2400s-solve survivor).
- **B3 — fixed-config unpack twins.** CLOSED 2026-12-25 (verif-debt,
  w2h @ ff6da48): 9 of 10 family members already carried
  forall-random-blocks twins (audit overcounted the gap); the lone gap
  (src1) filled with prop_src1_unpack_random_bytes (both production
  routes, pad contract, contig==indirection). The symbolic-d gap itself
  stays the documented deliberate soft-float discipline — now with a
  complete twin set as its holding gate.
- **B4 — Fp8SimMatMulQ phantom citation.** CLOSED 2026-12-25 (verif-debt,
  w1d @ b780a0c): the cited e4m3_roundtrip_bounds proptest LANDED
  (1024 cases, both e4m3 conventions Fp8SimMatMulQ uses). The property
  also exposed the paged-FP8 encoder's top-range collapse → issue #41
  (fix deliberately NOT folded into this round — needs its own
  numerics round + ppl gate).
- **B5 — tp-ring fixed-dims schedule.** CLOSED 2026-12-25 (verif-debt,
  w2i @ 6380d5f): widened to 5 fixed-dims instances + the cheap
  symbolic core chunk_range_partition_symbolic_elems (987 VCCs, PASS).
  Wave-3: the widened allgather harness MEASURED a wall (its checker's
  coverage loop, 3550 unwindings @240s) — SKIP-tabled with the
  restructure lever named; chunk_range_bounds solo-PASSED at 72 VCCs,
  DISCONFIRMING its recorded skip reason (un-SKIPped @ 02c91be6).
- **C1 — server harnesses never run in CI.** CLOSED 2026-12-25
  (verif-debt, w2f @ d2ccb63 + orchestrator fixes @ 0e5e2bb/02c91be6):
  plan-server (enumerate + singleton-shard, SKIP table seeded with the
  B1 walls) + kani-server matrix jobs wired; tempura-server filter
  encodes the dependency edge (server+engine+kernels+kernel-api). First
  execution = the verif-debt merge push to main (coverage claimed only
  after that run is observed green, per the fail-closed rule).
- **C2 — tp-ring harnesses never run in CI.** CLOSED 2026-12-25
  (verif-debt, w2i @ 89f0387 + orchestrator fixes @ 7dcca54/02c91be6):
  plan-tp-ring + kani-tp-ring wired with a MEASURED SKIP table; the
  run step carries --lib (required-features bins otherwise break
  featureless target selection — measured by the wave-3 arm). First
  execution = the merge push; same fail-closed claim rule.
- **D — kani_manifest.tsv rows owed.** CLOSED 2026-12-25 (verif-debt,
  w1a/w1b/w1c @ cbc472d/504af43/d1aecc2 + the repair children's
  born-with rows): 234 rows seeded (the issue's 233 + q8_k_bsums_partition,
  which the kani_harnesses_in comment-skip fix exposed as hidden —
  50c8b3f/b694542). Full-tree completeness: ZERO unmanifested harnesses
  across kernels/engine/server/crates (350 rows, duplicate check clean).
  The awk fix + the Kani-0.67 VCC-grep fix (02c91be6) keep the
  fail-closed machinery sound for future rounds.
- **E1 — sampler distributional semantics.** CLOSED 2026-12-25
  (verif-debt, w1d @ 837c539): analytic-f64 reference of the full chain
  (penalties→temperature→min_p→typical_p→top-k→softmax→top-p), exact-math
  elementwise for 8 margin-gated configs + 30k-draw empirical TV
  (full 0.0032 / fused 0.0053 vs the 0.02 bound), deterministic seeds.
  Recorded edge: CpuSampler::apply top_k==0 underflow (fused clamps,
  full path does not).
- **E2 — streaming boundaries.** CLOSED 2026-12-25 (verif-debt, w1e @
  b87bdfab): 4 E2E boundary tests (chunk reassembly, include_usage
  tail, stop-mid-chunk, thinking-mode holdback) + PrefixDeltaAssembler
  extracted from pd.rs. FOUND: streaming ignores req.stop entirely →
  issue #43.
- **E3 — long-context >4k.** CLOSED 2026-12-25 (verif-debt, w1l @
  c77e895): rope deep-position pins ({4095..65536} vs f64-exact math,
  band 6.6e-4) + forward past 4096 on both serving routes (f32 armed +
  prebuilt-table, the R2 crash route) with position/KV/finiteness/
  determinism/chunk-boundary-at-4096 assertions. PENDING ARM (standing
  gap, rides the R2 follow-up): the position==max_seq_len KV-append
  panic class needs server-side admission control (test stayed
  in-capacity rather than fudge a red shape).
- **E4 — MoE routing under preemption.** CLOSED 2026-12-25 (verif-debt,
  w1l @ c77e895): claim CONFIRMED, premise CORRECTED — there is no
  expert-cache state anywhere (routing recomputed per call); the real
  surface is the preemption contract vs the MoE forward. 3 tests incl.
  a real preemption-observing engine loop (4,4096,1 — the only shape
  where preemption can fire). RECORDED for scheduler owners: the CPU
  loop steps its own sessions map so preemption never actually
  interrupts a session; the readmit-after-complete zombie class needs
  reconciliation if preemption is ever wired for real.
- **E5 — tool-call fuzz.** CLOSED 2026-12-25 (verif-debt, w1e @
  bc78247): 6 proptests + 1 fixed test (robustness, rejection,
  auto-detect determinism, qwen4 parameter roundtrip).
- **E6 — tokenizer properties.** CLOSED 2026-12-25 (verif-debt, w1e @
  d64f2646): 8 proptests (round-trip, special-token boundaries, SPM
  partition, template determinism). FOUND: SPM round-trip breaks across
  special boundaries (prepend_dummy hardcoding) → issue #44.
- **E7 — e4m3/f16 KV property tests.** CLOSED 2026-12-25 (verif-debt,
  w1d @ 9a37bf4 + b780a0c): 4 KV proptests (f16 RNE class bounds,
  SIMD-vs-half bitwise agreement, e4m3 raw-bit + FTZ/saturation
  conventions) + the fp8_sim proptest. FOUND: paged-FP8 e4m3 top-range
  collapse (248 not 448, worst rel err 0.806) → issue #41.
