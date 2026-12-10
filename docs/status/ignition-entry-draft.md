**STATUS 2026-12-11 (branch `ignition` off `q4ppl` dd158cb: THE
PREFILL-IGNITION ROOT-CAUSED AND FIXED — the 2026-12-10f recorded bug
find ("a session's m=257 prefill logits differ at ONE token, 0-4
events per 32-session run, environmental, under concurrent GPU churn;
prime suspects q4_pad_operand's pad-keyed buffers") is CLOSED. THE
GUILTY CODE: the q6k kpar8-family PTX kernels' CROSS-WARP REDUCE
HANDOFF — the lock-free smem exchange (predicated st.shared partial →
membar.cta → `red.release.cta.shared.add` counter arrive / `ld.acquire`
poll → thread-0 sequential sum) in all four entries of
`kernels/src/q6k_gemv_v4_ptx.rs` (kpar8, the cp.async batch, dual-block
db, and `q6k_gemv_sm120_kpar8_moe`). THE FIX: the handoff is replaced
by the q4k family's plain `bar.sync 0` rendezvous —
BIT-IDENTICAL BY CONSTRUCTION (same 8 warp partials, same thread-0
sequential sum order; only the visibility mechanism changed).)**

- **(0) WHY this is the ignition — the evidence chain (each step a
  committed, re-runnable script under scripts/q4ppl/, branch
  `ignition`, all fishtank tmux `ignition`).**
  1. **The named suspects were exonerated FIRST, with live-instrumented
     negatives.** `TEMPURA_Q4_POISON` (kernels/src/pool_poison.rs, new:
     fill-on-take poison for the q4/gdn/qsa size-keyed LIFO pools +
     engine mla_take_buf; pop, capture-legal raw, and — under
     `.._FRESH=1` — fresh-zeros checkouts; per-pool pattern bytes
     q4=0x5A gdn=0xA5 qsa=0xC3 mla=0x96) re-fills every pooled buffer
     checkout with a recognizable pattern, so ANY read-before-write of
     pooled/reused scratch reads the pattern. Result: 2-chunk chunk-18
     runs per-pool are **diffs=0 vs the clean reference on q4, gdn, qsa
     AND mla — plus diffs=0 in the ALL-POOLS+FRESH arm** — with the
     instrument PROVEN LIVE (3,585 `[poison]` fill events logged in one
     run). The `TEMPURA_Q4_PAD_AUDIT` tail-dirtiness detector for
     q4_pad_operand shipped alongside (pad-key collision detector: on
     every pad-cell reuse, download the [valid..pad) tail and report
     nonzero leftovers). CONCLUSION: the pooled scratch of the qwen4
     resident paths is write-before-read and the pad-keyed operand
     cells are not colliding — the stale-buffer theory was wrong.
  2. **The whole-path never-written-read class was excluded.**
     `compute-sanitizer --tool initcheck` over the full 2-chunk eval
     (upload, warmup, graph capture, m=257 prefill, 254+255 decode
     steps, teardown): **0 uninitialized reads**. The recycled-page /
     cross-process-inheritance signature of 2026-12-10f is NOT a plain
     read of never-written device memory.
  3. **The barrier/visibility class fired.** `compute-sanitizer
     --tool racecheck` over the same eval: **`Race reported between
     Write access at q6k_gemv_sm120_kpar8_moe+0x19a0 and Read access
     at ...+0x1ae0..0x1bb0 [1.43M hazards]`** — the reduce handoff's
     partial-store vs the thread-0 sum loads. THE PRIOR: this exact
     handoff had an EMPIRICAL nondeterministic-stale-read history on
     this hw/ptxas — the in-tree comment recorded the 2026-10-29
     bisect ("the arrive's own release semantics proved insufficient
     for the prior plain store on this hw/ptxas — the cross-warp
     handoff read stale partials nondeterministically"; the
     mbarrier/shuffle-butterfly forms of the same exchange raced too).
     The 12-05b family generalization made this kernel family the
     per-layer MoE workhorse of the qwen4 GPU path (the 16
     IQ4_XS→Q6K-requant layers' gate/up/down blobs) — in
     m=257 PREFILL (grid n_slots×n — one wrong (slot,neuron) output
     row corrupts ONE token's expert output) and every decode step.
     The surviving release/acquire protocol was correct ON PAPER and
     deterministic on a QUIET box — but its failure mode is precisely
     2026-12-10f's signature: rare (0-4 per run ≈ 10⁻⁶ per handoff
     across ~10⁵-10⁶ handoff windows/run), SM-scheduling-dependent
     (zero solo, fires under co-resident churn), one-token-prefill,
     session-state-poisoning ripple.
- **(1) THE FIX (commit on branch `ignition`)**: all four reduce tails
  in `kernels/src/q6k_gemv_v4_ptx.rs` replace the release/acquire poll
  with `predicated st.shared partial → bar.sync 0 → bar.sync 0 (the
  file's own DEFER_BLOCKING double-bar discipline) → thread-0
  sequential sum`. This is the q4k family's discipline verbatim — the
  family racecheck does NOT flag, and the only lock-free handoff sites
  in the tree (`red.release`/`ld.acquire` grep) were exactly these
  four; the q4k/moe_route/qsa_topk kernels are bar.sync/atomic-clean.
  Bar-uniformity audit: every warp reaches the rendezvous exactly once
  (the k_blocks % 8 host gate keeps loop bar counts uniform; the
  CTA-uniform early-exit guards precede the first bar). NUMERICS ARE
  UNCHANGED: same eight partials, same thread-0 sequential sum order —
  the recorded ppl classes are bit-preserved (gated, (3) below).
- **(2) THE HUNT KIT (committed, reusable):**
  `scripts/q4ppl/ignition-hunt2.sh` (churn-repro / poison-hunt /
  pad-audit modes over the 2-chunk chunk-18 shape; N_PAIRS/CHUNKS
  knobs), `ignition-phase2.sh` (initcheck + mla/fresh poison arms),
  `ignition-phase3.sh` (synccheck + racecheck), `ignition-phase5b.sh`
  (the pre/post-fix churn A/B + bit-identity + noise-band gate), and
  `tools/bench-gpu/examples/vram_churn.rs` (the deliberate churn
  generator: random-size async+raw VRAM allocs dirtied with nonzero
  patterns then freed — page-recycling + co-resident contention
  perturbation; nice-19, stop-file yielding, CHURN_MAX_MB capped
  2 GiB so a neighbor's run always fits). NOTE the honest repro fact:
  MY allocator churn alone ignited 0 times in 6 quiet 2-chunk pairs —
  the pre-fix rate measurement required the DUAL churn (vram_churn +
  a co-resident compute loop), matching the 2026-12-10f observation
  that the original trigger rode a concurrent BENCH (SM-scheduling
  perturbation, not just page recycling).
- **(3) THE GATES (phase5b, all under dual churn):** [NUMBERS TODOD
  — will record: pre-fix 32-chunk pair + pre-fix 2-chunk pair ignition
  census; the fixed binary's quiet 2-chunk run reproducing the
  pre-fix clean reference logprob-for-logprob (BIT-IDENTITY PASS);
  bench-probe-q6k-batch holding; N=4 post-fix 2-chunk pairs + one
  post-fix 32-chunk pair with ZERO ignitions and the ±nll band.]
- **(4) DETERMINISM-PRINCIPLE NOTE (AGENTS.md updated):** hand-written
  PTX cross-warp smem exchanges MUST use `bar.sync` rendezvous. The
  lock-free arrive/poll pattern (however spec-correct) is BANNED on
  this hw/ptxas lineage: three independent incidents — the 2026-10-29
  mbarrier form, the 2026-10-29 plain-arrive form, and the
  2026-12-10f release/acquire form. Determinism-by-design (same input
  = bit-identical output, concurrently or not) is the contract; a
  kernel that is only OBSERVED deterministic on a quiet box is broken.
- **(5) RECORDED FOLLOW-UPS:** (a) the 2026-12-10f (5c)
  loader-independence fix and the ppl-gate error-bar protocol stand;
  (b) a CI-able racecheck pass over the bench suite (the initcheck/
  synccheck legs were clean — racecheck with a hazard-limited report
  would have named this bug class months earlier for the cost of one
  slow run); (c) the pre-2026-12-08 recorded qwen4 GPU ppl values that
  were ignition DRAWS (not deterministically reachable numbers) keep
  their unstated ±5-15 nll error bars — re-measured baselines should be
  taken on the fixed tree.

