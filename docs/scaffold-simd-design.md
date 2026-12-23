# The Scaffold SIMD Wave — Design of Record

Owner-reviewed 2026-12-11 (Round-0 report condensed to durable content; the
per-op probe artifacts live in /data/iqbench/scaffold-r0/ until cleaned).
This document governs the wave; deviations get recorded in round entries.

## Why this wave exists

IQ-2a's decomposition: the tiled GEMM gap is CLOSED (bit-exact, 14-19x), but
the dense-8B tiled composite is 8.17 tok/s vs llama's SIMD-only 74.08 — the
NON-GEMM scaffold owns ~95% of our forward (75% on the hybrid 27B). The
Round-0 measurement then re-ranked everything: of the ~59 s scaffold,
**~49 s is ONE op — single-threaded scalar `naive_attention`** in the
sequential fallback (1.53 s/layer x 32 layers, measured standalone at exact
shapes, Zen 5). RoPE is second (~0.33 s — the per-(tok,head,pair) powf chain,
34x its upstream theta-progression form). rmsnorm/softmax-scans/silu total
~1 s. The op graph paths are NOT used at pp512 (graph decode m=1-only +
llama-3.1 rope_scaling blocked; graph-prefill recorded broken + env-off) —
the whole chunk runs the sequential fallback, where only the qmm GEMMs
parallelize (the tiled driver) and every scaffold op is single-threaded.

## The state of each op (live paths only)

- attention prefill (seq>1): `naive_attention` — scalar `dot_f32`, AVX2
  softmax exp, d-major strided scalar V loop. THE WALL (~49 s).
- attention decode (m=1): `par_attention_decode` + AVX2 dots — already
  parallel + mostly SIMD. Not a wall (per-head ~12 us at kv 1024).
- rope: `CpuRoPE` — powf+cos+sin per (s,h,pair). 34x off upstream.
- rmsnorm: scalar f64 sum BOTH engines (ggml design, "TODO: optimize" in
  upstream); the mul is scalar on this path. Prize = mul only, ~2x of ~0.14 s.
- silu-gate: live AVX512F arm, already fast (~0.41 s unavoidable).
- activation quantize: AVX2 arm wired. Fine.
- `vec_llama::vec_dot_f32`: AVX2 4x8-unroll arm exists; NO AVX-512 arm —
  the 512-bit arms are part of this wave (fishtank is Zen 5).
- the par prefill twin EXISTS: `par_attention_prefill`, bit-identical by
  construction, TP round-26 reference (fingerprint 5fbf433ef1a48679 preserved
  EXACTLY through it), wired ONLY in tp.rs + the dead graph-prefill.

## The measurement-protocol calibration (AMENDED 2026-12-22, the owner's correction)

The R1-era "true-quiet" bar (sustained load <1.0 before measuring) is WRONG
for this hardware and produced an artificially favorable headline: fishtank
is a 16-core/32-thread box, so load 1.0 is ~3% utilization. The wave's
88.22/88.45 pp512 composite was measured at ambient 0.16 (an empty box),
while llama's standing 74.08 (SIMD-only) / 370.07 (tiled) were recorded at
ambient 3.3-4.0 (the IQ-2a entry's records). The honest apples-to-apples
comparison at MATCHED ambient is our ~68-71 tok/s class (reproduced at
ambient 2.0-3.8 across R1.5/R3) vs their ~74 — NEAR-PARITY, not 1.19x.

The protocol from here on:
- **Measure at a recorded ambient — any load, just record it** (1-min
  loadavg before/at/after each arm). No quiet-window chasing, no absolute
  load bar: a bar that only an empty box passes selects for the empty-box
  number.
- **Compare at matched ambient.** Absolute numbers at ambient ~0.2 and
  ambient ~3.5 are different measurements of the same code; foreign load
  steals cores from the 16-thread memory-bound pool directly (measured
  2026-12-21f: 23% under the standing class at ambient 2.1).
- **Record the tenant mix too (the 2026-12-22b refinement):** the R4
  re-measure found the ambient loadavg scalar is NOT a sufficient
  statistic — the composite reproduced the 87-88 class at 1-min ambient
  1.3-2.5 with a single steady single-threaded CBMC tenant (87.48/89.58
  median/best; the pre-tip control 85.80/88.53 — the code didn't move
  the number), while the R1.5/R3 68-class records sat at 1-min ambient
  ~2.1 under/after multi-core compile-storm tenants (kani bills, pd_eval
  bursts). A bandwidth-competing tenant class moves the composite ~20%
  at the SAME loadavg; record WHAT is running (the R4 driver does).
- The standing composite records, honestly read: **87.48 median at
  ambient ~1.3-2.5, single-solver tenant** (the R4 definitive record)
  and **68-71 at ambient ~2.0-3.8 under compile-storm tenants** (the
  R1.5/R3 records) — vs llama's 74.08 at its recorded ambient 3.3-4.0
  (tenant mix unrecorded). NEITHER cross-record comparison is clean;
  the 88-class is the no-bandwidth-tenant class, not purely an
  empty-box artifact, and the 68-class is tenant-depressed, not the
  moderate-ambient truth. A llama re-measure under the recorded-tenant
  discipline (or acceptance of cross-tenant risk) is the only way to a
  clean ratio; the wave records both classes with their tenants.

## The rounds (measured-prize x admission-easiness)

- **R1 — PREFILL ATTENTION (~47 s prize), three levers:**
  (1) wire the existing `par_attention_prefill` twin into the seq>1
  fallback (call-site route chosen 2026-12-11; the trait-impl +
  DualPipeline-switch architecture is the recorded R1.5 follow-up, not a
  prelude) — items independent, bit-identical per item, ~10-14x effective;
  (2) swap the scalar dot for `vec_dot_f32` (author the AVX-512 arm
  alongside, runtime-probed, family-env bisects; reassociation class);
  (3) the V accumulation d-major strided -> kv-major contiguous axpy
  (probe H2 form, matches upstream KQV reduction order; reassociation).
  Composed projection: 62.6 s -> ~7-8 s ~= **65-75 tok/s ~= llama's
  SIMD-only composite**. Oracle gaps R1 closes: no f32-dot C-vector ships
  today — add the ggml generic-vs-arch vec_dot_f32 dump pair at the pin.
  RESUME OBLIGATIONS from R1-01 (2026-12-11 partial landing or parked):
  the TP confirmatory re-gates (twin body untouched — fingerprints guard
  it), the quiet-box composite measurement, levers (2)+(3), R1.5.
  **R1.5 CLOSED (2026-12-21f): the Attention-trait architecture** —
  `CpuAttentionPrefillTwin` is now the DELEGATION-SHAPE selector at the
  pipeline construction site (seq>1 plain forward = the stock env-bisected
  twin behind TEMPURA_NO_PAR_PREFILL; windowed/paged/decode DELEGATE to
  CpuAttention verbatim), the model.rs dispatch arms dissolved into it,
  and kernel-verify's `compare_attention` grew windowed-row coverage (the
  API every later Attention impl — AVX-512 arms, NEON twins, the R5
  hybrid share — plugs its rows into; `AttentionConfig.window`). Refactor
  round: both fingerprint classes and the TP re-baselined fps EXACT;
  see the 2026-12-21f status entry.
- **R2 — RoPE upstream-chain table** (~0.3 s pp512 + real decode latency +
  un-blocks graph-decode for llama-3.1): theta-progression cache. VALUE-
  CLASS change (progressive thetas != powf) — the existing RoPE cos/sin
  C vectors pin the new arm bit-exact vs upstream; ppl gate mandatory;
  llama3 folding is SEPARATE (decision 2026-12-11).
- **R3 — elementwise polish** (half-day): rmsnorm-mul arm, softmax
  max/inv scans, scalar residual sites. ~0.3-0.5 s.
  **R3 CLOSED (2026-12-22): the dispatch audit came first** (the R2
  lesson made mandatory — the probe mapped which code actually executes
  per op at pp512 on the 8B AND gemma-3-1b): silu/residual/q8-quantize
  already armed, preq from_f32's scalar parts DECODE-ONLY at pp512, the
  softmax scans 16T-washed, gemma's GeGLU LUT at-class, rope apply
  below-bar — exactly ONE real serial prize: the rmsnorm WEIGHT-MUL
  (scalar on the default serving path, ~154 ms/chunk), landed BIT-EXACT
  (AVX2 + new AVX-512 arms) behind TEMPURA_NO_RMSNORM_MUL_SIMD; the f64
  sum stays scalar in every arm (the reassociation not taken). The
  audit's bigger finding: gemma's 21 local windowed layers run NAIVE
  SINGLE-THREADED attention (R1.5's delegation) = ~43% of gemma's
  pp512 chunk — routed as the next-ladder recommendation, out of
  elementwise scope. The projected ~0.3-0.5 s collapsed to ~90 ms
  banked; the phantom inventory is recorded with numbers in the
  2026-12-22 status entry.
- **R4 — THE GEMMA WINDOWED RE-ARM (2026-12-22, executed; the R3 audit's
  next-ladder recommendation):** gemma-3-1b's 21 local (SWA) layers ran
  naive single-threaded attention = ~43% of its pp512 chunk (0.159 s/layer,
  the R3 probe). The selector's `forward_windowed` seq>1 body now routes
  through the twin's window path (the SAME armed ②③ levers + window
  slicing; window >= kv_len never binds, so the pp512 numerics are pure
  parallelization), behind the SAME TEMPURA_NO_PAR_PREFILL bisect with its
  own windowed-dispatch counter; the engine's f32 + quantized SWA prefill
  arms route through the selector. FINDING SURFACED ON THE WAY: the
  quantized route's SWA prefill DROPPED the window (the recorded
  "quantized-decode SWA" gap) — the re-arm applies the true window there,
  a class change at kv_len > window on BOTH arms (see the 2026-12-22b
  status entry); m=1 decode keeps the standing arms (the recorded gap).
  Gates: the windowed bisect child pair (counter delta + band), the
  kernel-verify windowed re-arm comparator row, the born-split window-mask
  Kani shard, the gemma pp512 before/after A/B at recorded ambient, and
  the pd-quality gemma four-arm gate with re-recorded anchors.
  MEASURED (fishtank, record-ambient protocol, interleaved pre/post x2):
  pre 64.90/65.43 median (reproduces the standing 65.65 class) vs post
  135.73/136.82 median = **2.09x** (7.88 s -> 3.74 s/forward; the
  projection was ~2.5x — the honest shortfall recorded). pd-quality
  gemma: VERDICT PASS, all four arms BIT-EXACT vs mono, 0 NaN; the
  anchor moves to nll 14536.398604 / bits 40cc64330577bdf9 (-10.76 nll
  — the window-binding fix, the r28/r29/r30 greps re-recorded).
- **R4 (original numbering) — DECODE COMPOSITE: measure before building**
  (llama's own tg128 on this box is 8.45 tok/s — the ceiling may be low).
  One protocol run (tg128, 3 reps, recorded ambient), then decide.
  **THE m=1 CLOSE'S AUDIT ANSWER (2026-12-22c):** the recorded
  "windowed-decode-bound" reading of gemma's tg128 8.39 was WRONG — the
  m=1 windowed attention has been the PARALLEL decode kernel
  (`par_attention_decode` with `kv_start`) since 2026-06, and the tg128
  protocol's number is end-to-end (prefill amortized in). The real m=1
  gap was the ENGINE's quantized route dropping the window (a
  correctness bug that made attention do MORE work, not less) — closed
  below. The decode composite question itself (what owns the 8.4-class
  step beyond attention) remains the tiled-GEMM lane's to answer.
- **R4b — THE m=1 WINDOWED-DECODE CLOSE (2026-12-22c, the wave's last
  recorded gap):** the audit overturned the gap's framing. The
  kernel-level windowed decode twin ALREADY EXISTED
  (`CpuAttention::forward_windowed` at seq==1 → `par_attention_decode`
  with `kv_start` — parallel per-head + AVX2 dots — since 2026-06; the
  R3 note's "naive single-threaded m=1 branch" claim was wrong, and the
  pre-R4 selector comment already recorded the delegation). The REAL
  gap: `forward_quantized`'s m=1 dispatch DROPPED the window on SWA
  layers — the contiguous arm fell to `CpuAttention.forward` (full
  attention) and the paged fast path ran a `par_attention_decode_paged`
  with NO window parameter — so gemma-3-1b Q4 serving decode attended
  the FULL cache on 21/26 layers (diverging from llama.cpp and our own
  f32 route at kv>window, and doing MORE work, not less). THE FIX:
  the window arm's `seq_len > 1` gate is gone (the selector serves
  every seq — seq>1 the R4 twin window path unchanged, seq==1 the
  windowed decode kernel), and the paged twin gained `kv_start` (the
  contiguous mask verbatim — bit-exact twin by construction,
  kv_start=0 reproduces the standing class). Class change ONLY at
  kv_len>window on the quantized decode path (the correctness fix);
  at window ≥ kv_len the bits are the standing class. Admission: the
  POISON test (out-of-window cache rows invisible bit-exactly,
  in-window visible — proven to FAIL on the pre-tip in a scratch
  worktree), the paged==contiguous binding-window bit-exact pin (incl.
  the m>1 gather fallback), the kv_start arms in the kernels paged
  pin, the born-split `paged_decode_kv_start_mask_in_bounds` Kani
  shard. Surfaced + routed (NOT fixed, their own rounds): the f32
  PAGED route drops SWA windows at every seq (`forward_paged` has no
  window param), and gemma-2's softcap arm drops windows at every seq
  on the quantized route. MEASURED (fishtank, record-ambient
  interleaved A/B): see the 2026-12-22c status entry — the decode-share
  question (this round's actual perf question) answered at the
  BINDING shape (tg128 at 3800-token context).
- **R5 — hybrid attention share** (the 27B's softmax layers): rides R1's
  twin. Not its own round.

## Out of scope (explicit)

The scalar CpuDeltaNet recurrence (the 27B's other half — a chunked-state
redesign, its own future wave); mla.rs/gemma4/qwen4 host paths (assert-not-
diverge only); the broken graph-prefill (stays dead; R1 lowers its value);
m>1 hybrid CPU paths; the residual ~8-10 s untiled-by-recipe GEMV aggregate
(IQ-3's lane); ~~the gemma-3 WINDOWED-NOT-PARALLEL gap (R3's audit finding —
21 local layers × naive single-threaded attention = ~43% of gemma's pp512
chunk; R1-scope work, the twin already accepts `window`)~~ — CLOSED by the
R4 re-arm above (2026-12-22); ~~the gemma-3 m=1 windowed-DECODE gap (the
standing recorded gap — the m=1 SWA window is still not applied on the
quantized route)~~ — CLOSED by R4b above (2026-12-22c: the window is now
applied at every seq on the quantized route, contiguous + paged; the
parallel windowed-decode kernel itself had existed since 2026-06 — the gap
was the engine's dropped window, a correctness bug). STILL OPEN, routed to
their own gated rounds (surfaced by the R4b audit, NOT fixed): the f32
PAGED route's dropped SWA windows (`forward_paged` has no window param —
at every seq) and gemma-2's softcap arm (windows dropped at every seq on
the quantized route); the gemma-4 windowed route (explicit CpuAttention per
R1.5, its own gated round) stays open.

**NEON scaffold-twin reconnaissance (R3 queue item, read-only 2026-12-22 —
what the GB10 a772 leg would need):** the aarch64 SIMD inventory today is
TWO files — vec_dot_neon.rs (ONE kernel: Q2_0×Q8_0 SDOT, the Bonsai decode
path, bit-identical by integer-exact accumulation) and quants_llama_neon.rs
(the q4_K/q6_K/q4_0/q8_0 dequant/quantize kernels). EVERY scaffold-wave
lever is x86-only today — on aarch64 the host runs the scalar fallbacks:
vec_dot_f32 (the ② lever — NO NEON arm; the prefill dot wall re-appears
on the GB10s), axpy (the ③ lever), the R3 scale_mul arms, the AVX2
polynomial softmax exp, silu. The NEON twin set for a scaffold round on
a772, in value order: (1) vec_dot_f32 NEON (FMLA 4x-unroll, 128-bit — the
R1-② class: reassociation, needs the C-vector pair regenerated on the
box + the crossval host-gating pattern), (2) axpy NEON (vmlaq — the R1-③
class), (3) scale_mul NEON (the R3 class: bit-exact elementwise), (4) the
softmax exp (or keep scalar expf — upstream ggml has no NEON expf poly).
The R2 rope theta arm is SCALAR = already portable. Standing GB10 caveats
that carry: the X925/A725 big.LITTLE taskset pinning (5-9,15-19) for any
perf number, f16-KV disabled on aarch64, the nightly-bound f16 stdarch.
The 17-family vec_dot registry has NEON twins for 1 family (+4 in the
quants side) — the vec-dot NEON wave is IQ-3's lane, NOT the scaffold's.

## Hazards the gates must carry

1. Trace/replay fingerprints shift class after every reassociation rung —
   the bisect-children get the conservative pre-force treatment (force the
   scalar env inside the child before OnceLock init; the 12-10m precedent).
2. TP gate coupling: the twin IS the TP reference — its body never changes;
   the TP fingerprints re-run confirmatory after R1's call-site work.
3. GPU decode graphs pin byte-identity to per-row CPU twins — `decode_one_head`
   untouched by R1 (prefill only); any later decode work re-audits.
4. Masked-softmax domain: masked -inf flows through the SIMD exp; the
   expf underflow-flush behavior is load-bearing (all-masked-rows unit gate).
5. AVX-512 arms: laptop has no AVX-512 — every 512-bit arm is fishtank-
   tested, runtime-probed, SIGILL-audited, env-bisected.

## The measured probe table (Zen 5, LA 5.9, /data/iqbench/scaffold-r0/)

naive-attention full chunk: 1.53 s/layer single-thread -> composed
parallel+SIMD ~0.02-0.06 s/layer. KQ dots: AVX512 16T 0.023 s/chunk-layer
(65x the in-A scalar dot). V-loop: d-major-strided 1.43 s/layer ->
kv-major contiguous 0.032 s/layer (45x; reduction-order change). RoPE:
10.2 ms/layer -> 0.3 ms (34x). rmsnorm: 2.2 ms -> 1.1 ms (mul-only 2x).
silu: already at class. Decode attention: 0.4 ms/32-heads single-thread —
not a wall.
