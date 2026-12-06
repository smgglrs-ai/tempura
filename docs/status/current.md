**STATUS 2026-12-06 (branch `fp8-weights`: the FP8-WEIGHTS verdict round —
NEGATIVE RESULT, the standing fp8-sim rule applied to the
e4m3-weights/Q8-activations class BEFORE any kernel work: the class
FAILS the 95% MMLU agreement gate at 250q on ALL FOUR scale/activation
arms (94.4 / 93.6 / 93.6 / 93.2%), so NO e4m3-weight GEMM kernel class
is green-lit; the ppl leg PASSES (ratio 1.0010) — the MXFP4 pattern
again: log-prob averaging is robust, discrete choice flips are not. The
harness gained the weight-side arms + a ppl leg; default-off,
numerics-identical on the default path.):**

- (1) THE QUESTION (the 2026-12-04 backlog item, Qwen4-35B-A3B-FP8
  follow-on): does an FP8-WEIGHTS (e4m3) + Q8-activations class pass
  the quality gates? The 2026-11-18 negative was e4m3 ACTIVATIONS
  (90.8% agreement); its 48q weight-only attribution arm measured
  95.8% — borderline and too small to call. This round: the full
  battery (250q MMLU + 16-prompt logit band + 8-chunk ppl) on the
  standing vehicle (Llama-3.1-8B-Instruct Q4_K_M, fishtank).
- (2) FORMAT FACTS (recorded before simulating): GGUF F8_E4M3 (type
  43) is a scale-free 1-byte float type (blck_size 1 — llama.cpp
  treats it as a NON-quantized storage type, dequant-to-f16 at
  compute); scale granularity is producer-side metadata (HF FP8
  checkpoints ship `weight_scale_inv`, per-tensor or per-channel).
  Both sub-classes simulated: per-TENSOR (wscale, absmax -> 224) and
  per-CHANNEL (wrowscale, per output-neuron row).
- (3) THE METHOD: tools/fp8-sim's weight-side injection (round-trip
  the dequanted Q4K/Q6K weights through hardware-faithful e4m3 —
  subnormals preserved — cached at load, leaving activations at the
  existing class) + two new arms: `FP8_SIM_WROWSCALE` (per-channel
  weight scale) and `FP8_SIM_AQ8RT` (Q8_1 quant-dequant activation
  round-trip with the f32 GEMM — the asked "Q8-activations" pairing;
  note f32-acts is the UPPER BOUND for the weight side: Q8/f16 acts
  add strictly more error on top). Mode word widened u8 -> u16. New
  ppl leg: TEMPURA_FP8_SIM_PPL/_PPL_CHUNKS/_PPL_CTX (8 chunks x 512
  ctx, the standing pooled class).
- (4) THE NUMBERS (ref accuracy 61.6% EXACTLY the standing baseline,
  deterministic across all five runs; agreement gate 95%; band =
  max |delta| rel to peak |logit| over 16 prompts; ppl = 8-chunk
  WikiText-2):

  | arm | agreement | flips | band | ppl |
  |-----|-----------|-------|------|-----|
  | weight+wscale (per-tensor, f32 acts) | 94.4% | 14 | 0.053 | — |
  | weight+wrowscale (per-channel, f32 acts) | 93.6% | 16 | 0.078 | — |
  | weight+wscale+aq8rt (per-tensor + Q8 acts, THE ASKED CLASS) | 93.6% | 16 | 0.057 | 8.1048 -> 8.1127, ratio 1.0010, 0 NaN |
  | weight+wrowscale+aq8rt (per-channel + Q8 acts) | 93.2% | 17 | 0.066 | — |

  The 48q 95.8% was small-sample optimism; at 250q every arm sits
  BELOW the gate and the band (0.05-0.08) is ~halfway to the MXFP4
  failure band (0.10-0.13): e4m3's 3-mantissa-bit weight error is the
  whole story — the Q8_1 activation round-trip adds only ~2 flips on
  top (94.4 -> 93.6). Small surprise recorded: per-channel scales
  measured WEAKER than per-tensor (93.6 vs 94.4, band 0.078 vs 0.053)
  — counterintuitive (finer scales lift low-amax rows further out of
  the subnormals) but within the arm-to-arm noise of a 14-17-flip
  regime; both fail, not worth more compute. The ppl leg PASSING
  (1.0010) while MMLU fails is the MXFP4 split again — ppl CANNOT be
  the gate for weight-precision classes.
- (5) THE VERDICT + BOUNDARY (do-not-revisit without a new scheme):
  - The e4m3-WEIGHTS GEMM kernel class — re-encoding Q4K/Q6K weights
    to e4m3 for a unified fast kernel, ANY activation format — is
    DEAD as a quality-passing default: f32 acts are the best case and
    fail at 94.4%. Replacing Q4K (4-bit codes + per-32 scales + min
    terms) with e4m3 (3 mantissa bits, per-tensor/channel scale)
    flips ~6% of MMLU choices.
  - What the negative does NOT kill: loading NATIVE F8_E4M3 GGUF
    files (the Qwen4-35B-A3B-FP8 variant) the llama.cpp way — dequant
    e4m3 -> f16 at load (or in-kernel convert) + the standard
    f16/Q8 GEMM kernels. A native file's e4m3 band is the
    checkpoint's OWN quantization (from BF16, calibrated scales); our
    sim measures the DOUBLE-quant band (Q4K -> e4m3), strictly worse.
    The dequant route adds ZERO error beyond the file itself. The
    Qwen4 FP8 follow-on should therefore build the e4m3 row-dequant +
    per-tensor scale plumbing (the PLE gather path is already
    FP8-ready per the 2026-12-04 note), NOT an e4m3 tensor-core GEMM.
  - Native-e4m3-mma on native FP8 files remains UNTESTED (needs the
    FP8 checkpoint + a BF16 reference; and an fp8 mma requires e4m3
    ACTIVATIONS too, which failed independently on 2026-11-18) —
    dequant is both sufficient and strictly safer.
- (6) WHAT LANDED: kernels/src/fp8_sim.rs (mode u16;
  FP8_SIM_WROWSCALE = per-row weight scale via apply_e4m3_rows on the
  [n,k] dequant buffer; FP8_SIM_AQ8RT = Q8_1 act round-trip via
  q8_quant_group; the weight-cache cfg key extended), tools/fp8-sim
  (wrowscale/aq8rt mode parts + the ppl leg mirroring the KV-sweep
  mode's), the kernel-level test now gates ALL FIVE weight-side arms
  (0.07*abssum cancellation-aware band, measured <= 1 on every arm).
- (7) GATES + OPS: kernels lib suite 593/593 on fishtank (release)
  incl. every fp8_sim test; default path unchanged (mode 0 delegates
  verbatim; the u8 -> u16 widen is behavior-identical for all
  pre-existing modes). The Qwen4 35B spot-check was NOT RUN — it was
  conditional on Llama passing, and Llama failed; for a future round,
  the sim hook covers the 35B's Q4K/Q6K mass via deltanet_host's qmm
  dispatch (the typed Q8_0/IQ* tensors and the PLE table bypass it —
  recorded). Runs executed on fishtank in tmux `fp8sim` (own clone at
  ~/Code/github.com/smgglrs-ai/tempura-fp8sim, nice + half-core
  taskset alongside the qwen4gpu5 gate battery — no GPU used; ~70
  min/arm under contention, ~35 min/arm clean; one fp8-sim instance
  at a time per the standing ~30 GB weight-cache rule).

**STATUS 2026-12-05e (branch `qwen4-gpu5`: STAGE 3 ROUND 1 — the
device-resident decode forward LANDED and VALIDATED on the 35B. Decode
9.6 -> 17.9 tok/s (1.8x); the bridge crossings on the decode step
collapsed except the QSA/PLE host bridges, the recorded stage-B
follow-ups).**

- (1) WHAT LANDED (the hybrid-resident template applied to qwen4):
  `forward_qwen4_res` (m=1 decode only; prefill keeps the stage-1
  bridge) — the hc=4 residual stream is DEVICE-RESIDENT through the
  whole layer loop: one H2D of the embedding row per step, then
  - **HC kernels** (`kernels/src/cutile_qwen4.rs`, probe-gated vs the
    CPU reference): `q4_hc_norm` (grouped RMSNorm over the hc streams,
    the [hc,h] gamma), `q4_hc_lo_silu` (silu(lo*1/hc), m=1 on the
    merged down_inject rows — the [LR]-block partition cannot express
    the non-aligned row starts, recorded), `q4_hc_mix`
    (mean_s(xn*sigmoid(gate))), `q4_hc_combine` (res += block *
    2*sigmoid(inject*1/hc) in place), `q4_shared_add` (the sigmoid-
    gated shared expert add);
  - **the GDN chain fully on device** (the cutile_deltanet kernels +
    the new `gdn_norm_z_sig` — the qwen4 SIGMOID-z twin of norm_z):
    qkvz/beta_alpha/out_proj GEMVs, gates, conv1d with the session
    history ping-pong, post-conv, the recurrence, norm+z, out_proj.
    The GDN state is PER-SESSION (`Qwen4SessionGdn` in the session;
    synced from the CPU DeltaNetState when a host-bridged prefill
    advanced it, flushed back before the next one) — multi-client
    decode stays CORRECT (unlike the hybrid v1 global state);
  - **grouped MoE from a device input row** (`qwen4_moe_grouped_d2d`:
    the qwen4_moe_grouped body minus the input H2D; host combine kept
    — the exact ascending-expert order) + the shared expert chain on
    device (gate/up/down GEMVs + silu + shared_add);
  - head mixer + lm_head on device; logits downloaded once per step.
    TEMPURA_NO_Q4_RES=1 bisects (upload-time + runtime env).
- (2) THE THREE 35B BUGS the tiny-config test could not catch (all
  fixed, each a recorded lesson):
  (a) the slot paths return CAPACITY-sized GEMV buffers (the pool
  grows to lm_head's vocab 248320) — consumers partition by exact
  size;
  (b) PER-SITE GEMV SLOTS are load-bearing: a shared slot's buffer
  gets rewritten by the next GEMV while a retained output (lo_inject,
  x_dev) is still logically live;
  (c) THE REAL ONE: **the kpar GEMV routes (Q6K/Q4K oxide kpar)
  reuse an INTERNAL output buffer across calls** — any GEMV output
  retained past the NEXT GEMV is silently clobbered. The stage-1
  bridge never saw this (it downloads every output immediately).
  FIX: `q4_gemm_m1` D2D-copies every quant GEMV output into a
  path-owned pooled buffer (`CutileQwen4::out_buf`), with ret_arc
  discipline at the consumption points. Also: the merged
  down_inject row is scaled 1/hc BEFORE the lo/inject split — the
  combine scales inject (the L0 divergence root cause, found via the
  TEMPURA_Q4_RES_CMP ladder vs the CPU TEMPURA_Q4_TD dumps).
- (3) THE 35B RESULT (server bench, 3 runs, port 8436,
  /data/qwen4/model.gguf, --device cuda):

  |                | CPU (12-05d) | GPU stage-2 | GPU RESIDENT |        |
  |----------------|--------------|-------------|--------------|--------|
  | pp128 tok/s    | 21.9         | 82.6        | 80.0         | ~      |
  | pp512 tok/s    | 45.6         | 99.2        | 111.5        | ~      |
  | tg64 tok/s     | 2.1          | 9.6-10.1    | 17.9         | 1.8x   |
  | tg128 tok/s    | 2.1          | 9.5         | 17.5         | 1.8x   |

  Forward per-tick (TEMPURA_ENGINE_DEBUG_TICKS): 98 -> **52 ms**.
  Coherent greedy smoke: the EXACT legacy completion ("The user has
  given an incomplete prompt ... The answer: Paris."), nonstream +
  streaming. The earlier 100+s/token nonstream stall was a pathology
  of the clobbered-values build only.
- (4) GATES: tiny-config GPU-vs-CPU logits (prefill 5.7e-7; decode +
  multi-step carry + prefill-after-decode flush + decode-after-flush
  all <= 1e-3, resident-call count asserted), kernels cutile_qwen4
  probes 3/3, engine qwen4 9/9, full engine cutile + kernels +
  staticpar suites green on the round's commits. 32-chunk ppl gate:
  **PASS — tempura GPU ppl 6.1190 (0 NaN, 1519 s), llama.cpp 6.0318,
  ratio 1.0145 vs gate 1.10, RC=0** (BETTER than the qwen4-gpu4
  round's 6.1553/1.0056-vs-CPU class: the resident decode's ppl also
  improved the GPU number — 47.5 s/chunk under a competing kani load).
  Standing battery on the final tree (the staticpar `<=` causal-fix
  validation): kv-swap A/B f16 PASS + e4m3 PASS (streamed text
  byte-identical, eviction exercised), nonstream-route-smoke PASS,
  kv-restart-var PASS, bench-real-model Llama-3.1-8B: prefill
  fingerprint **170541132943326 EXACTLY the recorded baseline**,
  det=OK, decode 229 tok/s (the 231 class), probe-q4k PASS, probe-q6k
  PASS (after regenerating the STALE fishtank oxide-gemv-q6k PTX —
  the checked-in artifact predated the Lean-verified db_batch twin;
  cargo oxide rebuild + PTX re-copy + binary rebuild), decode-ops
  6/6 PASS, **sanitizer-gate PASS (memcheck q4k/q6k/decode-ops 0
  errors; racecheck+initcheck clean, ~4h under the competing kani
  load)**, ab-repro IDENTICAL (interleave + m=2/m=3 composition),
  MMLU PASS 96.8% agreement (the recorded baseline class), ppl
  spot-check Llama-3.1-8B: tempura CPU ppl 7.2198 (0 NaN) but the
  GPU arm PANICS at model.rs:6123 (`indexed_layers[layer]
  .input_ln.unwrap()` on None) — **PRE-EXISTING ON MAIN**: verified
  by building e211ddf in a worktree and reproducing the identical
  panic (the recorded 2026-11-28 battery-1.log shows the same arm
  FAILING at ratio 225x — the Llama ppl GPU arm has been broken
  independent of this branch; the real Llama GPU gates —
  bench-real-model fingerprint EXACT, MMLU, ab-repro, decode-ops,
  sanitizer — are all green). The staticpar `<=` causal fix shows NO
  regression anywhere in the battery.
- (5) OPEN (priority order): (a) STAGE B — QSA on device (the
  remaining decode wall: 10 attention layers x ~6 bridged GEMMs + the
  FULL k/v cache D2H + CPU attention per step; the design sketched in
  the session: device k/v/idx pools per session, pool-scores kernel,
  host top-k v1, gather-attention kernel, table-driven IMROPE);
  (b) PLE on device (one layer, ~4 crossings); (c) the device MoE
  combine (moe_weighted_rows — the host combine is 2 small crossings
  per layer); (d) the m=1 decode graph (the mla-graph template; the
  per-site GEMV output copies and the pooled buffers are
  capture-stable by construction); (e) resident prefill (m>1); (f)
  the nonstream-vs-stream ~30% throughput gap (aggregation overhead,
  pre-existing class); (g) PRE-EXISTING (verified on e211ddf): the
  Llama-3.1-8B bench-perplexity GPU arm panics at model.rs:6123
  (input_ln.unwrap() on a TYPED input_layernorm — the GPU arm's
  CPU-reference comparison path cannot read quantized norm weights;
  the recorded 2026-11-28 battery shows the same arm failing at
  225x) — the real Llama GPU gates are green, this comparison arm
  needs its own fix.

