**STATUS 2026-12-01e (hybrid-resident round COMPLETE, branch `hybrid-resident`
merged with main @ 5f7ff0d: the forward_hybrid residual stream is
DEVICE-RESIDENT, the qwen35 attention sublayers run on GPU, AND the
merged main brings the packed-Q2 hybrid routing to the new path — Bonsai
2 4B 32-chunk ppl **14.4461 = 1.00009x llama.cpp CUDA** (bit-identical
to the pre-merge f32-dequant path), the **27B flagship spot-check
10.2719 = 1.0001x** (16 chunks, 0 NaN, attention on GPU, ~20.6 GB),
clean 8-chunk process time 486.0 -> 341.5 s = **30% faster** than the
round's starting point, engine cutile 275/275, server smoke coherent):**

- (1) STAGE 1 — DEVICE-RESIDENT RESIDUAL: `forward_hybrid` restructured
  (the old body kept as `forward_hybrid_host_residual`, the
  TEMPURA_HOST_RESIDUAL=1 bisect). The embeddings upload ONCE per
  forward; every residual add (GDN sub, attention sub, FFN down_proj)
  runs on device via pad_rows_device(h->h_pad) + add_device_scratch on
  dedicated hybrid scratch maps. The FFN's per-layer down_proj D2H and
  the GDN round-trips are GONE; the remaining crossings were the 8
  host-bridged attention layers (D2H+H2D each) + one last-row download
  (`download_last_row_compact`, a single-row memcpy_dtoh).
- (2) STAGE 2 — QWEN35 ATTENTION ON GPU (`attn_sublayer_gpu`, the device
  twin of deltanet_host::attn_sublayer): input RMSNorm -> Q/K/V through
  the standard GEMM machinery (fused Q+sigmoid-gate width detected per
  layer — Bonsai's real q_proj is 2*q_dim — with the prism.hadamard fold
  hooks riding the gemm entry points) -> q bias FOLDED INTO THE SPLIT
  KERNEL (cutile_qgate_split takes the per-head bias tile;
  forward_quantized's exact semantics: first q_dim bias entries on the
  SPLIT q, no gate bias) -> per-head QK-norm (the g4_head_norm pattern)
  -> PARTIAL rope via cutile_rope_interleaved_partial (IMROPE: first 64
  of 256 head dims, split-half pairing (d, d+32), tail passthrough) ->
  GPU KV append on the wrapper-level CutileKvCache (RESET at
  position==0) -> paged flash attention (block GQA) -> sigmoid gate
  (cutile_sigmoid_mul) -> optional attn sub-norm -> o_proj.
  TEMPURA_NO_ATTN_GPU=1 bisects to the host bridge.
- (3) NEW KERNELS (probe-gated vs CPU references on random data):
  cutile_rope_interleaved_partial + forward_device_scratch_partial,
  cutile_qgate_split + qgate_split_device_scratch, cutile_sigmoid_mul +
  sigmoid_mul_device_scratch. Tiny-config test
  test_hybrid_attn_gpu_forward_matches_cpu (fused q, biases, qk-norm,
  partial rope, INTERLEAVED layer order, prefill + m=3 + m=1, also runs
  the bridge arm under TEMPURA_NO_ATTN_GPU) at ~1e-5.
- (4) THE BUGS THE LADDER CAUGHT (all real-model-only — the tiny configs
  have h == h_pad, which hid (b) and (c)): (a) the wrapper never
  ADVANCED the GPU KV counter after forward_hybrid (append writes but
  does not bump — the gdn round-3 bug class; every continuation
  attended to only its own tokens); (b) the wrapper-level GPU KV run
  was never RESET at position==0 (the eval's fresh-session-per-chunk
  flow leaked every previous chunk's tokens — 2-chunk GPU ppl 0.66x
  CPU, impossibly LOW — the giveaway); (c) the host-bridge arms
  DOUBLE-PADDED the sublayer output (to_device_flat_padded to
  [m, h_pad], then pad_rows_device re-read rows at h-stride from the
  h_pad-strided buffer — every row but the first garbage on Bonsai
  2560/4096; 8-chunk ppl 19.67 vs 17.55). Fix: bridge arms upload
  COMPACT, the residual add pads once.
- (5) THE MERGE (main @ 5f7ff0d: q2-gpu packed-Q2 hybrid routing + GLU
  epilogue + mla-fast/fast2). The branch predated q2-gpu — its hybrid
  path f32-dequanted GDN/FFN/lm_head (27B OOM'd at upload, 4B at
  27.7 GB). The merge composed with the device-residual + GPU-attn
  restructure, and the auto-merge's SEMANTIC breaks were caught by the
  ladder (each one real-model-only — the tiny configs couldn't see
  them):
  (i) THE STALE-PTX TRAP: main's checkout carried a Nov-28
      oxide_gemv.ptx (pre-retarget, gen-1 layout — stages QK=128
      elements/block while the host sizes smem for QK=64) — embedding it
      gave DriverError(700) illegal __shared__ writes in
      q2_0_gemv_decode, localized by compute-sanitizer. Fix: rebuild
      with cargo oxide (fresh PTX 14001 vs stale 9280 bytes) + the
      deterministic fill/rebuild/VERIFY-size loop (out-dir PTX swaps are
      INVISIBLE to cargo's fingerprinting — touch kernels/build.rs).
      NOTE: main's own checkout still has the stale PTX file — anyone
      building there must rebuild it (scripts/gpu-remote.sh oxide).
  (ii) FFN rank/slot: the Q2 rows kernel + f32/mxfp4 prefill paths
       return rank-2 where the branch's silu_mul/pad_rows consumers
       are rank-1 (the sigmoid_mul discipline, a1bb674) — the ffn
       closure now flattens and carries per-projection slots
       (SLOT_GATE/SLOT_UP).
  (iii) FFN m=1: the branch's m==1 arms called gemm_d2d (f32-only
       lookup) — for packed Q2 weights it silently returned ZEROS
       (caught by the silu launch-check shape panic; numerics would
       have been silent zeros). Both gate/up/down now route through
       gemm_any_d2d_slot (main's validated m=1 oxide GEMV).
  (iv) lm_head m=1: same class — forward_hybrid's gemm_d2d call zeroed
       the 27B's REAL Q2_0 output.weight (the 4B's is TIED -> f32, which
       is why only the 27B broke: ppl 1.0, logits [1]). The q2-gpu merge
       had fixed this in the host_residual twin only. Now
       gemm_any_d2d_slot; hd_prepare (the hadamard fold) rides its top.
  New divergence hunters (kept): TEMPURA_DEBUG_GGUF (mmap tensors with
  no registry accessor), TEMPURA_DEBUG_GEMV (f32-miss map listing +
  lm_head gemv geometry).
- (6) GATES (all on the final tree): engine cutile suite 275/275;
  kernels cutile suite unchanged (624, pre-merge); tiny-config hybrid
  attn test green; **Bonsai 2 4B 32-chunk ppl 14.4461 vs llama.cpp CUDA
  14.4448 = 1.00009x, 0 NaN** — BIT-IDENTICAL to the pre-merge
  f32-dequant path's 14.4461 (the packed-Q2 kernels are per-row exact);
  **Bonsai 2 27B 16-chunk 10.2719 vs llama CUDA 10.2709 = 1.0001x**,
  0 NaN, attention on GPU, ~20.6 GB VRAM (fits 32 GB); coherent greedy
  reasoning-trace generation through /v1/chat/completions.
- (7) TIMING (the honest table, 4B 8-chunk process wall, clean-card):
  old default (host residual, attn bridged, f32 weights) **486.0 s**;
  stage 1 alone (device residual, attn bridged) **489.1 s** (WASH — the
  8 attention crossings still dominated); stage 1+2 (attn GPU, f32
  weights) **460.8 s** (-5.2%); + the main merge (packed Q2
  GDN/FFN/lm_head) **341.5 s** (-29.7% vs the start). The 32-chunk
  process: 2104.2 s pre-merge -> 480.1 s post (but see (8)). The
  prior round's GPU-GDN-vs-host-bridge wash (477.6 vs 484.6) is
  superseded: the residual+attention+Q2 combination is where the win
  actually was.
- (8) TIMING CAVEAT + FOLLOW-UP: per-chunk cost FALLS as the run
  progresses (measured 42.7 -> 14.7 -> ~1.3 s/chunk across the
  1st/2nd/3rd eighth of one 32-chunk process) — cutile JIT
  specialization warm-up dominates short runs and warmup_gemms does
  NOT cover the hybrid path's shapes (Q2 rows-kernel strides, paged-FA
  tiles, GDN kernels). Recorded follow-ups: extend the warmup to the
  hybrid specializations; re-baseline the 4B/27B timing on an idle card
  (tonight's numbers were taken between three contending agents); the
  m>=2 ragged batch / CUDA-graph decode paths for Q2 hybrids remain
  v1-unsupported (guarded with asserts).


**STATUS 2026-12-01b (MLA GPU perf round, branch `mla-fast`: the three
recorded follow-ups LANDED quality-neutral — device Norm-mode rope,
single-upload MoE routing metadata, K-only latent pool — but the honest
verdict is they are ~4% end-to-end WASHES; nsys attribution shows the
eager path is bounded by the f32 paged FA at pool width 1024 (45% of GPU
time) and a 3.4M-launch/1.1M-sync host storm (~60% of wall).  Two
further levers were built, measured, and REVERTED as negative results —
the TC attention kernel at D=1024 and the exact-width (576) pool.  ppl
HELD at 7.2963 = the v1 recorded value on every arm; 0 NaN; the
tiny-config logits test held at 7.6e-6; engine cutile tests 274/274 on
fishtank at every commit.)**

- **(1) WHAT LANDED (all on `mla-fast`, merged with main @ cf822e0 —
  the GLU-mmq/TC-FA commits merged CLEAN, no conflicts):**
  - `cutile_rope_norm` (kernels/src/cutile_elementwise.rs) — the device
    Norm-mode rope: adjacent-pair rotation in NATIVE layout (no row
    permutation; the standard cutile rope kernels are split-half/NEOX),
    caller-supplied YaRN cos/sin tables.  Bit-exact vs `MlaRope::apply`
    (unit test: 5 positions x 3 heads, YaRN tables).  Removes the
    per-layer D2H/H2D host-rope round-trip.
    `TEMPURA_NO_MLA_DEV_ROPE=1` bisects.
  - Single-upload MoE routing metadata: `gather_rows_off` +
    `moe_accum_sel` — rows counting-sorted by expert + per-(token,slot)
    selection arrays uploaded as 5 small tensors per MoE layer,
    replacing the 3 x 64-expert x 26-layer per-expert H2D uploads.
    Same host routing math (softmax/sigmoid, bias, top-k, weights_norm).
    `TEMPURA_NO_MOE_SEL=1` bisects.  NOTE: `sel_row` must be
    expert-LOCAL (the gathered activation's row index); and cutile's
    JIT rejects compound assignments (`k += 1` -> `k = k + 1`).
  - K-only latent KV pool: `v_views_k` on CutileKvCache — `V := K` view
    (the attention reads V only through the latent prefix), the
    duplicate V append write skipped.  `TEMPURA_NO_KV_KVIEW=1` bisects.
- **(2) THE HONEST TIMING TABLE** (fishtank, DeepSeek-V2-Lite Q4_K_M,
  WikiText-2 8 chunks = 2040 tokens, TEMPURA_PPL_NO_CPU=1 — the CPU
  reference pass takes ~30 min and is skippable via
  `TEMPURA_PPL_CPU_REF=7.3119`; every arm ppl 7.2963, 0 NaN, PASS):

  | arm | time |
  |---|---|
  | ALL ON (branch default) | 170.5 s |
  | NO_KV_KVIEW | 173.0 s |
  | NO_MLA_DEV_ROPE | 171.3 s |
  | NO_MOE_SEL | 175.1 s |
  | ALL OFF (v1 state) | 176.9 s |

  Total ~3.6% — the three follow-ups were the RECORDED walls of the
  v1 round but are NOT the walls of the current tree.
- **(3) THE REAL WALLS (nsys, 2 chunks / 58.7 s wall / ~21 s GPU-busy):**
  `cutile_flash_attn_heads_paged` f32 = 45% of GPU time (13,770
  launches = 27 layers x 510 decode tokens, avg 709 us each — the
  zero-padded 1024-wide MQA row); `cutile_gemm_b_transposed` = 36%
  (234k tiny per-head absorb/v_b + expert GEMMs); 1.4M
  gather/scatter_off launches (the per-head moves); 3.36M total
  cuLaunchKernel + 1.15M cuStreamSynchronize (19.8 s API time) —
  ~60% of wall is host gaps between tiny launches.
- **(4) NEGATIVE RESULTS (built, measured, reverted — do not revisit
  without a new angle):**
  - TC attention (`cutile_flash_attn_heads_paged_tc`) routed onto MLA:
    ppl 7.2966 (f16-operand class, PASS) but SLOWER — 193.7 vs 168.7
    s/8ch at BR=64; the BR=16/32 sweep hung in pathological JIT at
    D=1024 (minutes per variant, killed).  The kernel was designed for
    D=128; the [BR,1024] acc/f16 tiles do not fit.  Reverted.
  - Exact-width pool (576 = 64x9, dropping the 44% zero padding):
    BLOCKED by cutile — `make_gather_scatter_view: tile dimensions
    must be positive powers of two`.  The pow2 constraint is in the
    RUNTIME, not an engine assumption.  Reverted.  The recorded lever
    is a TWO-SLICE FA split (D=512 + D=64 pow2 views over the same
    row, QK partials summed) — real kernel work, not attempted.
- **(5) OPEN WORK (updated, impact order):** the two-slice pow2 FA
  split (FA is 45% of GPU time); de-storming the per-head absorb/v_b
  chain (batched-GEMM-across-heads — the llama.cpp lever — would
  remove 2*n_heads GEMMs + 4*n_heads gather/scatters per layer);
  device-side MoE routing (the router-logits D2H sync per MoE layer
  remains — host reads top-k/counts, device builds token lists);
  f16/e4m3 MLA pools (the f16 pool twin exists for the standard path;
  MLA needs the latent-prefix V-view plumbing); the m=1 decode graph /
  oxide decode-attn / ragged batch latent variants (v1 gates stand).

---

**STATUS 2026-12-01 (Q4K GLU-fused mmq epilogue — the last mapped llama.cpp
prefill delta CLOSED, branch `glu-epilogue`: gate and up project the SAME
activation, so ONE mmq launch now computes BOTH matrices with the
activation side (Q8_1 quantize, a_qs/a_ds staging, B fragments, ds words)
staged ONCE, and silu(gate)*up is applied in the writeback epilogue — the
separate cutile silu_mul pass, its 3*m*n f32 HBM round-trip per layer, and
the second launch's activation staging all disappear.  Exact-mode prefill
7691 -> 8681-8728 tok/s pp128 (+13%, same-session baseline; the FA round's
8777 reading was measured in a faster host state — today's baseline
reproduces the FA-round FINGERPRINT 170463358745979 bit-exactly at 7691),
decode UNCHANGED at 194-195, probe-q4k-batch PASS (168 GLU arms), engine
cutile tests 272/272 on fishtank, det=OK at every measured (J,S) point.)**

- **(1) THE KERNEL** — `q4k_mmq_glu_batch_sm120_j64/_j128`
  (kernels/src/q4k_mmq_batch_sm120_ptx.rs) + the fused
  `q4k_mmq_glu_split_reduce`: double-accumulator aspect (every thread
  holds gate AND up accumulators — 2*J/2 f32; at J=64 that is the
  unfused-J=128 register budget).  Two weight regions in the cp.async
  staging buffer (gate + up w_qs/w_dm, 46080 B) + ONE shared activation
  set: at J=128 the buffer is 84992 B -> 1 CTA/SM (the unfused J=128
  runs 61952 B, also 1 CTA/SM — occupancy unchanged).  Per (g, jt) tile
  the B fragment and ds pair are loaded from smem ONCE and feed BOTH
  mmas.  k-split composes: splits>1 writes gate/up partials to separate
  buffers and the fused reduce applies the GLU after the fixed-order
  ascending-z combine.  A WARP-SPLIT J=128 aspect (warps 0-3 gate / 4-7
  up, register-budget-neutral) was designed and REJECTED BEFORE LANDING:
  each half would have to cover the CTA's FULL 128-neuron tile with half
  the warps -> 2 m16 neuron-tiles per warp -> the same 2x accumulator
  pressure the split was meant to avoid (probe-confirmed: every output
  mismatched — the halves pair gate[k] with up[k+64]).  The 2026-10-29
  MXFP4 epilogue-read-fusion negative does NOT apply here: that design
  read the partner matrix from HBM at scattered 32 B addresses; the GLU
  fusion needs NO partner read at all (both matrices accumulate in the
  same CTA).
- **(2) NUMERICS + THE SILU BIT-IDENTITY HUNT (honest negative)** — the
  gate/up accumulators keep the exact unfused mmq op sequence (probe:
  j64 and j128 produce IDENTICAL mismatch sets vs the unfused pair — the
  GEMM side is clean).  The epilogue silu replicates the cutile
  silu_mul op SEQUENCE (x/(1+exp(-x)) with mul/ex2.approx/add/div.rn),
  but BIT-IDENTITY WITH CUTILE IS STRUCTURALLY UNREACHABLE: the cutile
  silu lowering is SASS-ONLY (the tileiras backend emits cubin with no
  PTX stage — verified by disassembling the disk-cached
  cutile_silu_mul cubin, enabled in the probe via
  cutile::jit_cache::enable_default): its exp is a SPLIT-ARGUMENT ex2
  (FFMA.SAT + FFMA.RM magic-number integer extraction — RM is a
  rounding mode PTX cannot express for f32 fma — plus a 2-term log2e
  polynomial), and its division is MUFU.RCP + one Newton step.  The
  sweep (TEMPURA_GLU_SILU=rn|ftz|approx, kept for future attempts)
  confirms no PTX-expressible form matches.  The measured residual:
  <= 7e-10 abs / ~3.5e-6 rel on 1-6% of elements — the SAME
  ulp/contraction-noise class the unfused mmq itself carries vs its CPU
  mirror (documented, gated 1e-5).  GATE: probe arm 5d = 1e-5 band vs
  the on-device unfused sequence (mmq gate + mmq up + cutile silu) at
  j64/j128 x S 1/2/4 x every shape x m 1..128 (measured max 7e-10);
  layout bugs produce >= 1e-3 and still fail hard.  MMLU + ppl are the
  end-to-end arbiters (pending below).  TEMPURA_NO_GLU_MMQ=1 bisects to
  the unfused sequence (reproduces fingerprint 170463358745979 exactly).
- **(3) PERF (fishtank, Llama-3.1-8B Q4_K_M, exact pp128)** — the (J, S)
  sweep, all det=OK 0 NaN, baseline 7691: j64 S1 7523 / S2 8185 / S3
  8124; j128 S1 8219 / S2 7976 / **S3 8681-8728 (the default)** / S4
  8373 / S5 7994.  The fused grid is (n/128, ceil(m/128)) = 112 CTAs on
  170 SMs (66% fill); S=3 fills it (336 CTAs).  Engine default J=128
  S=3; TEMPURA_Q4K_MMQ_GLU_J / _SPLIT override.  Decode unchanged.
- **(4) GATES** — probe-q4k-batch PASS (all arms incl. the 168 GLU arms);
  `cargo test -p tempura-engine --features cutile` 272/272 on fishtank;
  local workspace (excl. bench-gpu) 975/0.  PENDING (GPU window
  contention with the GDN/Q2 agents): MMLU agreement, pooled ppl,
  sanitizer-gate memcheck over the new PTX — to be appended before
  merge.
- **(5) THE PENDING GATES CAUGHT A REAL BUG (2026-12-01b, fixed in
  a0a1436)** — MMLU initially ran at 8.2 s/question with GPU accuracy
  58.0% / agreement 91.2% (vs 62.8% / ~97% with TEMPURA_NO_GLU_MMQ=1
  at 25.7 s). ROOT CAUSE: the GLU output buffer in
  prefill_silu_scratch was GROW-ONLY (size() < m*n keeps an oversized
  buffer), but every downstream consumer of the silu output requires
  an EXACT-sized [m, inter] tensor — gemm_q6k_prefill_mma128 gates on
  a.size() == m*k (declined -> down_proj fell to the PER-CALL
  HOST-DEQUANT f32 GEMM: packed Q6K weight download + host dequant +
  f32 upload per layer, the 80x slowdown, nsys: cutile_gemm_b_transposed
  at grid (1..2,64) = the n=4096 down_proj), and the f32 fallback's
  pad_prefill_activation_for_f32_gemm derives its row stride from
  a.size()/m — the oversized buffer made it READ WRONG ROWS (the
  accuracy drop). pp128/ppl never exposed it: CONSTANT m keeps the
  buffer exact (the dead agent's sweep was m 1..128 at row=0 + pp128
  + ppl 256/512 — all constant-m within a question; MMLU's variable-m
  prompts (avg 103 tokens) make every smaller-m question after a
  larger one hit the stale-size buffer). The unfused path was immune
  because silu_mul_device_scratch REALLOCATES at exact n_pad on every
  size mismatch — the invariant the fused path replaced. FIX (a0a1436):
  exact m*n realloc (the silu_mul discipline) + the GLU split partials
  keyed at the FIXED 128-row chunk cap instead of 128.min(m) (the
  variable key allocated one ~34 MB partials pair per DISTINCT m —
  ~100 entries on MMLU). Post-fix gates, all on a0a1436:
  MMLU (250q, exact): GPU 62.4% / CPU 61.6% / agreement 96.8% PASS
  (gate 85%; the historical exact-mode class — the TC-attention round
  measured 97.6%, CPU itself carries a ~±0.8pt near-tie band), GPU
  phase 24.8 s (NO_GLU bisect: 62.8% / 25.7 s — the fusion is now
  FASTER than the unfused sequence end-to-end). Pooled ppl 8x512
  (multi-window leg): GPU 8.0161 / CPU 8.0345 / llama 8.0192 =
  0.9996x GPU/llama, 0.9977x GPU/CPU, 0 NaN steps PASS. Sanitizer
  gate (full clean re-run on the idle GPU): PASS — memcheck
  bench-probe-q4k-batch/q6k-batch/decode-ops 0 errors, racecheck q4k
  0 hazards (all 168 GLU arms), racecheck q6k only the documented
  kpar8_db handoff hazards, initcheck 0 errors. NOTE: the dead
  agent's earlier sanitizer run had bench-decode-ops FAIL (exit 101,
  1 memcheck error) — a clean re-run on the idle GPU plus an isolated
  re-run of that one tool both PASS with 0 errors: GPU-window
  contention with the concurrent GDN/Q2 agent runs, not a code defect.
  bench-real-model on a0a1436: pp128 9860 tok/s det=OK (new prefill
  fingerprint 170541132943326 — the GLU epilogue's ulp-class numerics;
  TEMPURA_NO_GLU_MMQ=1 reproduces the unfused 170463358745979),
  decode 216 tok/s unchanged. The 9860 absolute reading is the
  fast-host-state class (the FA round's 8777 was measured in the same
  state; the dead agent's 7691 -> 8681-8728 sweep was the slow state —
  the +13% same-session delta is the honest number). Engine cutile
  tests 272/272 post-fix, local workspace 975/0 post-fix. MERGED.
