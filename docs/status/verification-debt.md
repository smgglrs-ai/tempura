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

Populated by the #21 bulk audit (2026-12-24, branch debt-audit). Every
pre-2026-12-23 recorded gap the audit could find on origin/main is below,
grouped by class; each entry cites its anchor (the AGENTS.md / status /
issue that recorded it, or "2026-12-23 audit" for the verification-density
audit the #21 round verified). Claims the audit re-derived from the tree
carry their evidence; claims inherited from the audit summary that were
NOT re-derivable are marked UNVERIFIED. Issue numbers track the class.

### A. Registry rows owed (issue #34)

The Tier-0 contract (AGENTS.md item 6: "a VerifiedEquivalent impl for any
new optimized kernel and a row in the verified_equivalent_registry test")
is unmet for the whole GPU surface and ~12 CPU kernel families. Verified
2026-12-24 by direct enumeration of `impl VerifiedEquivalent` vs the
registry test's rows (kernel-verify/src/lib.rs `verified_equivalent_registry`).

- **A1 — GPU rows (5 impls, 0 rows).** WHAT: CudaMatMulQ4K, CudaMatMul,
  CudaRMSNorm, CudaRoPE, CudaAttention carry VerifiedEquivalent impls
  (quantized.rs, matmul.rs, rmsnorm.rs, rope.rs, attention.rs) but zero
  registry rows; the registry test never compiles under `cutile`, so the
  checklist cannot catch a new GPU kernel without a row. WHY: the rows
  landed pre-tier-policy (2026-06-era) and the registry's one
  cutile-feature run never existed. HOLDING GATE: the cutile-gated
  `mod gpu_tests` dual-pipeline suite (kernel-verify/src/lib.rs, landed
  3d30a47) — itself dormant, see entry F1. TRIGGER: the registry-repair
  batch round. ADDED: 2026-12-24 (#21 audit; the density audit's finding,
  cross-ref issue #29 for the test-suite history).
- **A2 — Idiomatic displacement rows (2 impls, 0 rows).** WHAT:
  IdiomaticVecDotQ4kQ8k / IdiomaticVecDotQ6kQ8k (kernels/src/idiomatic/
  vec_dot.rs) — the module's own doc contract says "registry-gated in
  kernel-verify" and the rows are absent. HOLDING GATE: runtime
  bit-equality tests vs the ggml arm. TRIGGER: registry-repair round
  (first touch of idiomatic/). ADDED: 2026-12-24 (#21 audit).
- **A3 — CPU families with NO impl at all (0 mentions in file,
  verified).** WHAT: quants_llama_neon.rs (aarch64 NEON+dotprod
  q4_K/q6_K/q4_0/q8_0), tl2.rs (TL2 LUT-GEMM), mxfp4.rs, turboquant.rs,
  fused.rs, allreduce.rs (RingAllReduce), sampler_chain.rs +
  sampler_advanced.rs + sampling.rs, repack_llama.rs / repack_llama2.rs,
  flash_attn_llama.rs, ggml/mul_mat.rs, vec_llama.rs SIMD arms — every
  optimized-vs-reference pair in them is outside the registry contract
  entirely. WHY: pre-policy kernels landed as Tier-1/2 (reference-gated
  or bisect-gated) without the registry row the current policy demands.
  HOLDING GATE: per-family C-vector crossval (ggml translations), ppl /
  bit-exactness anchors, TEMPURA_NO_* bisects. TRIGGER: registry-repair
  round; the neon file also rides issue #7 (aarch64). ADDED: 2026-12-24
  (#21 audit; families named by the 2026-12-23 density audit, file-level
  absence verified on origin/main @ c76a7b8).

### B. Vacuity repairs (issue #35)

The 2026-12-23 density audit's tautology / fixed-config / restated-math
findings. Each item below was re-verified on origin/main @ c76a7b8 unless
marked otherwise; they PASS but prove nothing about production code.

- **B1 — server/batch.rs trio (VERIFIED).** WHAT:
  slot_accounting_no_double_alloc asserts `!slots[re_alloc]` immediately
  after assuming it; slot_indices_in_bounds asserts `idx < slots.len()`
  after assuming `idx < num_slots` over a locally-built `vec![false; n]`;
  swap_accounting_zero_footprint_and_no_victim models parallel arrays
  instead of the scheduler. None touch `BatchScheduler`. WHY: written
  pre-policy as Vec-safe CBMC shapes. HOLDING GATE: the TLA+
  BatchScheduler.tla conservation/liveness specs + engine batch tests.
  TRIGGER: rewrite against the real struct at the batch-scheduler
  registry round (also owed by C1 — they do not run in CI anyway).
  ADDED: 2026-12-24 (#21 audit; 2026-12-23 audit finding re-verified).
- **B2 — restated index-math harnesses (VERIFIED).** WHAT:
  engine/src/mla.rs (mla_attention_absorbed_index_in_bounds,
  mla_rope_apply_index_in_bounds, mla_causal_attend_bounds) and
  engine/src/weights.rs (dequant_i8_group_indices_in_bounds,
  dequant_i4_packed_index_in_bounds) re-derive the index arithmetic
  inline and assert its self-consistency — no production function is
  called, so a drift in weights.rs/mla.rs cannot fail them. Same class:
  unpack_iq4xs_simd_store_bounds (kernels/src/ggml/tiled/unpack.rs)
  asserts arithmetic it restates rather than the SIMD store bounds of
  the production arm. WHY: the CBMC wall classes (symbolic-length Vec
  iteration, adapter folds) pushed the authors into pure-arithmetic
  shapes. HOLDING GATE: bit-exact unit pins + the C-vector crossvals
  covering the production bodies. TRIGGER: re-point the harnesses at the
  production index fns at first touch (extract the index computation
  into a pure fn, prove THAT — the round-9 pattern). ADDED: 2026-12-24
  (#21 audit; the mla/weights/unpack instances re-verified on
  origin/main).
- **B3 — fixed-config unpack harnesses (VERIFIED; deliberate class).**
  WHAT: the tiled `*_unpack_no_panic` family (unpack.rs) pins d=0x3C00
  (f16 1.0) and fixed code/scale ranges instead of symbolic f16
  payloads. WHY: the recorded soft-float discipline (fixed finite
  d0/dmin0 to keep CBMC tractable — IQ-3b's own documentation). This is
  a documented constraint, not an accident; the debt is that the
  symbolic-d coverage has no substitute anywhere. HOLDING GATE: the
  forall-random-blocks proptest twins (random bytes per block, real
  production unpackers, property-pinned ranges). TRIGGER: a fishtank
  batch round attempting symbolic-d harnesses under the memory cap, or
  explicit acceptance of the discipline. ADDED: 2026-12-24 (#21 audit).
- **B4 — Fp8SimMatMulQ phantom proptest citation (VERIFIED).** WHAT:
  kernels/src/fp8_sim.rs `proof_name()` cites
  "proptest:e4m3_roundtrip_bounds" — no `proptest!` block exists in the
  file; the roundtrip tests are fixed-config `#[test]` fns. WHY: the
  2026-11-18 negative-result round wrote the citation ahead of the
  proptest that never landed. HOLDING GATE: the 6 fp8_sim unit tests +
  the MMLU agreement harness (tools/fp8-sim). TRIGGER: land the
  e4m3-roundtrip proptest (also fills E7's f16/e4m3 gap) or fix the
  citation string. ADDED: 2026-12-24 (#21 audit; 2026-12-23 audit
  finding re-verified on origin/main).
- **B5 — tp-ring fixed-dims schedule harness (VERIFIED).** WHAT:
  allgather_schedule_fixed_dims_partition
  (crates/tp-ring/src/schedule.rs) verifies ONE concrete instance
  (world=3, elems=12, seg=5). The removed send_schedule_in_bounds is
  honestly documented in-file (the 111 GB CBMC incident). HOLDING GATE:
  the exhaustive unit gates (partition/coverage/alignment, N=2..4) +
  the fabric bit-exact gates (TP-WIRE-PIPELINE). TRIGGER: batch round
  with more fixed-dims instances, or the schedule composition moving to
  a Verus proof (pure integer). ADDED: 2026-12-24 (#21 audit).

### C. Harnesses never run in CI (issue #36)

kani.yml (verified on origin/main) runs ONLY tempura-kernels and
tempura-engine. Two crates' Kani harnesses exist but no CI job ever
executes them:

- **C1 — server/src/batch.rs (3 harnesses).** WHAT: the B1 trio —
  even repaired, nothing would run them. HOLDING GATE: they at least
  compile under `--cfg kani` during fishtank Kani rounds; the TLA+
  spec covers the scheduler properties. TRIGGER: a plan-server job in
  kani.yml mirroring plan-engine (enumerate + shard), or fold the
  scheduler harnesses into engine's shard plan. ADDED: 2026-12-24
  (#21 audit; kani.yml verified on origin/main).
- **C2 — crates/tp-ring (8 harnesses).** WHAT: alltoall.rs (6) +
  schedule.rs (2) — the ring/TP correctness surface has zero CI
  verification. HOLDING GATE: scripts/tp-fabric-smoke/run.sh +
  tp-ring/run-gb10-pipeline.sh bit-exact gates (run per-round, not per-
  push). TRIGGER: a kani.yml job for tp-ring (cheap: fixed-dims
  harnesses) — claim it only when wired, per the org fail-closed rule.
  ADDED: 2026-12-24 (#21 audit; verified: zero tp-ring references in
  .github/workflows on origin/main).
- **C3 — kani.yml SKIP table (6 engine harnesses) — ALREADY TRACKED.**
  The assembler/SeqTracker harnesses excluded from CI shards carry
  recorded reasons + covers in the workflow file itself (docs/status
  UPDATE 4-6). No action; listed so the ledger is complete. ADDED:
  2026-12-24 (#21 audit enumeration).

### D. kani_manifest.tsv rows owed (issue #37)

The harness-shard contract (AGENTS.md Tier-0 item 1): "Harnesses
predating the contract are seeded row-by-row at first touch of its
file." The pre-contract backlog, enumerated 2026-12-24 on origin/main @
c76a7b8: **233 harnesses across 29 files have no manifest row** (the
manifest covers 18 files / 120 rows; 47 files carry #[kani::proof]):

51 quantized.rs; 33 ggml/dequantize.rs; 21 mxfp4.rs; 17 tl2.rs; 15
engine/net_transfer.rs; 11 gpu_block_layout.rs; 10 ggml/quantize.rs; 7
activations.rs; 5 each ggml/helpers.rs, fused.rs, decode_attn_splitk.rs,
engine/gpu_page_pool.rs; 4 each sampling.rs, sampler_chain.rs,
ggml/repack_llama2.rs, engine/tp.rs, engine/config.rs; 3 each
server/batch.rs, turboquant.rs, idiomatic/vec_dot.rs, deltanet.rs,
engine/mla.rs, engine/deltanet_host.rs; 2 each sampler_advanced.rs,
matmul.rs, engine/weights.rs, tp-ring/schedule.rs; 1 each layernorm.rs,
allreduce.rs.

WHAT: verify-delta.sh's fail-closed lint only fires for CHANGED files,
so untouched pre-contract harnesses silently lack coverage rows and a
round touching their regions falls to the conservative same-file pull.
WHY: the contract landed 2026-12-10l with first-touch seeding; most of
these files predate it. HOLDING GATE: the same-file fallback keeps
verify-delta conservative; CI runs the full kernels+engine suites on
every push regardless. TRIGGER: the batch round seeds rows file-by-file
(start with the 4 engine/config+tp rows — Tier-0 structures); the
contract's own rule already forces seeding at first touch. ADDED:
2026-12-24 (#21 audit; direct enumeration, exact counts above).

### E. Blind-spot tests (issue #38)

Classes with NO coverage anywhere (verified by grep on origin/main
2026-12-24 unless noted; inherited from the 2026-12-23 audit's
blind-spot list):

- **E1 — Sampler distributional semantics.** WHAT: the sampling chain
  (temperature/top-k/top-p/min-p/typical-p/penalties) has a
  softmax-sums-to-one proptest (sampling.rs) but no distributional gate
  — the TV-distance exact-math class used by the speculative-decode
  acceptance work exists nowhere for the chain itself. HOLDING GATE:
  token-agreement gates + the spec-decode TV harness covers its own
  slice. TRIGGER: batch round. ADDED: 2026-12-24 (#21 audit).
- **E2 — Streaming boundaries.** WHAT: server SSE streaming carries one
  test (content-type only, server/src/api.rs) — no boundary tests
  (chunk edges, include_usage tail, stop-sequence mid-chunk, the PD
  prefix-delta stream contract). The pd-server-equivalence gate is the
  only stream-correctness check and it is a script, not CI. HOLDING
  GATE: scripts/pd-server-equivalence.sh (manual). TRIGGER: batch
  round / any streaming refactor. ADDED: 2026-12-24 (#21 audit).
- **E3 — Long-context >4k.** WHAT: no test drives any forward path past
  ~4k positions with assertions (the max_seq_len boundary panic class
  the R2 round found at tg128 is exactly this gap's shape; the
  rope-cache class band grows with angle and is only pinned at the C
  vectors). HOLDING GATE: C-vector rope positions to 262144; the
  16-chunk ppl/anchor runs exercise ~8k contexts implicitly. TRIGGER:
  a long-context leg in the batch round (fishtank; bounded shape).
  ADDED: 2026-12-24 (#21 audit; the R2 max_seq_len finding recorded in
  docs/status 2026-12-21d).
- **E4 — MoE routing under preemption.** WHAT: the batch scheduler's
  preemption-requeue interacting with MoE routing (expert cache state
  across preemption) has no test. UNVERIFIED as a coverage claim (not
  re-derived); audit-reported. HOLDING GATE: TLA+ BatchScheduler
  starvation/conservation covers scheduling only. TRIGGER: batch round
  or any preemption/MoE refactor. ADDED: 2026-12-24 (#21 audit,
  UNVERIFIED).
- **E5 — Tool-call fuzz.** WHAT: the hermes/mistral/llama3 parsers +
  template auto-detect have no fuzz/property tests (0 proptests in
  engine/src/tool_call.rs). HOLDING GATE: golden template tests +
  server smokes. TRIGGER: batch round. ADDED: 2026-12-24 (#21 audit;
  0-proptest verified).
- **E6 — Tokenizer properties.** WHAT: engine/src/tokenizer.rs carries
  no property tests (0 proptests, verified) — round-trip, special-token
  boundaries, chat-template determinism rely on golden tests only.
  HOLDING GATE: the qwen4 chat-template byte-exact golden test + gguf
  extraction tests. TRIGGER: batch round. ADDED: 2026-12-24 (#21
  audit).
- **E7 — e4m3/f16 KV property tests.** WHAT: the KV-cache f16 storage
  round-trips and the e4m3 encoding carry no proptest coverage (0
  e4m3 proptests repo-wide, verified; the only f16 proptests are the
  ggml-dequant value ranges). The f16_storage_roundtrip pin (pd-paged
  round) is a fixed-shape unit test. HOLDING GATE: bit-exact paged vs
  contiguous pins + ppl gates on f16/e4m3 pools. TRIGGER: batch round
  (the e4m3 roundtrip proptest also resolves B4). ADDED: 2026-12-24
  (#21 audit; cross-verified against B4's phantom citation).

### F. Dormant gates (tracked in issue #29's update; residue → issue #34)

- **F1 — kernel-verify gpu_tests never run anywhere.** WHAT: the
  cutile-gated cpu-vs-gpu dual-pipeline suite (rmsnorm/rope/matmul/
  attention/q4k/q6k/i2s) exists on main (3d30a47 — issue #29's
  "never landed" premise is RESOLVED: an equivalent commit landed the
  same day; the tq2 arm was legitimately deleted with the TQ island in
  b406aab) but no CI workflow and no battery leg runs kernel-verify
  with --features cutile. An unrun harness is a vacuous pass (org
  practice 1). HOLDING GATE: none — this is the finding. TRIGGER: wire
  a fishtank battery leg (or CI cuda job) that runs
  `cargo test -p tempura-kernel-verify --features cutile`; until then
  the suite's greenness is unclaimed. ADDED: 2026-12-24 (#21 audit;
  3d30a47 ancestry + workflow grep verified on origin/main).

## Closed

(migrate entries here with the closing round/date)
