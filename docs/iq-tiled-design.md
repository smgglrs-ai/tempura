# The IQ Tiled/Panel Prefill Wave — Design of Record

Owner-approved 2026-12-10. Source: the Round-0 read-only design research
(report condensed to its durable content; the measurements it cites live in
docs/status/current.md entries 2026-12-09e and 2026-12-10*). This document
governs the wave; deviations get recorded in the round's status entry.

## The lever

llama.cpp CPU pp512 on Qwen3.6-27B-IQ4_XS (fishtank, 16 threads): tempura
scalar 2.51 tok/s vs llama SIMD-only 17.17 vs llama TILED 112.40. Decode is
SEPARATELY SIMD-shaped (llama tg128 2.75 on / 2.32 off — no panel lever at
m<8). IQ4_NL needs NO panels (16-entry LUT = inline nibble shuffle; llama's
plain SIMD dot already hits 79-class; it is a steps-5-8-style admission).

## The mechanism (llama's shape, studied at the pin 279ba5e9)

Per-call unpack into per-thread 512 KB tile workspaces; the weights stay
mmap-typed (NO load-time repack, NO double store — the loader is untouched).
Macrotile 256 rows x 256 activation cols swept K in 256-element slabs:
weight window expanded ONCE per call into a wide tile (u8 codes biased by
+BIAS, i32 per-subblock scales, f32 d/mins), then 16x16 microtiles run pure
integer byte-MACs (maddubs/dotprod) with a 3-4-op f32 epilogue. Per-element
decode work therefore divides by m (the batch), and weight DRAM traffic by
min(m,256). The BIAS trick makes LUT formats integer-MAC-able (codes stored
value+BIAS; activations pre-biased +128 via xor 0x80 when Wmax<=64; the
sign trick for IQ4_XS: maddubs(|w|, sign(q1,w))). Engagement gate: rows>=8,
k%256==0, x86 AVX2 first; otherwise transparent fall-through to the existing
per-element path. Upstream template constants per format (SUBBLK/HAS_MIN/
BIAS/ACTBIAS) cover 13 formats incl. the K-quants; upstream tiled/ is
x86-ONLY (the native aarch64 port has no oracle to chase — a differentiator).

## The integration map (decided)

- Seam: the free function `ggml::mul_mat::mul_mat_q` (+`_preq`) — every IQ
  GEMM call site (model.rs ~10 sites, moe.rs, deltanet_host.rs, tp.rs)
  routes through it; a fall-through `mul_mat_q_tiled(...)` returns false and
  the existing path runs unchanged. ZERO engine edits light up hybrid
  prefill + MoE + TP.
- PreQuantizedQ8 (already produced by quantize_activations) maps 1:1 onto
  the activation tile; ragged-m zero-pad + tail writeback from day one
  (the 512-chunk engine always produces tails).
- Threading: par_run window-ranges, write-disjoint by construction; the
  thread_local 512 KB workspace slots follow the Q8K_BUF precedents.
- Bisects: TEMPURA_NO_TILED_MM (whole) + TEMPURA_NO_TILED_AVX2 (SIMD arm);
  min-rows PINNED at 8, no knob (owner decision).
- Memory policy: per-call unpack (owner decision); the persistent-panel
  escalation (iqp-shaped, ~2.1x expansion) is a measured-decision follow-up
  ONLY if profiling shows per-call unpack >~15% of tiled prefill time.
- MoE (mul_mat_id: group-64 windows, per-expert staging, scatter writeback)
  is DEFERRED to round IQ-4, post-first-merge (owner decision).

## The verification story (stronger than a band)

The i32 slab content is IDENTICAL arithmetic across every arm:
per-subblock raw i32 dots are exact integers, provably equal to the
scalar vec_dot's per-block sums FOR ALL INPUTS (unbounded Verus — the
flagship proof). Only the f32 epilogue folds differ:
scalar-tiled vs its own unpack: bit-exact. SIMD-tiled vs scalar-tiled:
reassociation class (wave-1 precedent: <=3.1e-7). Tiled vs per-element
vec_dot: fold-shape class, predicted <=~1e-5, NEVER bit-exact — the
registry bounds are class bands with the exact-i32 subclaim where proven.
Artifacts: registry rows (banded), a NEW kernel-verify compare_gemm
(extends compare_vec_dot to dst-matrix granularity, raw-byte closures),
Kani per unpacker (fixed-dim block->tile, no symbolic sizes), Verus
unpack index maps + the integer slab-sum equivalence + workspace bounds,
proptest identities (code-128 == kvalues[...], grid-table exactness,
debias/corr), and the C-vector extension below.

## The oracle (C-vector harness extension)

gen_test_vectors.c already links -lggml-cpu and emits iq4xs/iq4nl dequant
vectors. Add: (1) the C-TILED-OUTPUT probe — a tiny ggml graph
mul_mat(f32[>=8,k] x IQ[n,k]) with GGML_CPU_TILED_MM forced, dumped dst +
inputs; ALSO the tiled-OFF output on identical inputs (the pair measures
the true band on real data); (2) iq4xs/iq4nl ggml DOT vectors + mb arms
(the missing inputs for the decode/SIMD leg). All under the pinned-SHA
fail-closed workflow.

## The perf ladder (owner-approved bars)

Rung 1 ADMISSION: >= 17.2 tok/s pp512 on the discriminator model (mechanism
proven; below this the driver is broken, not slow). Rung 2 WAVE SUCCESS:
>= ~56 (within 2x of the 112.4 oracle = ~22x over today; honest first-cut
expectation for native Rust vs 7-pragma-tuned C is 0.5-0.7x). Rung 3
STRETCH: approach 112 (narrow path, unroll tuning, VNNI band arm).
Gates per round: the seven artifacts + ppl-gate on Qwen3.6-27B-IQ4_XS
tempura/cpu vs llama/cpu.

CALIBRATION NOTE (2026-12-10l, the composite-rung demonstration): the
17.2/56/112 bars are COMPOSITE pp512 bars, but the composite is
scaffold-dominated in this engine on BOTH archs measured (75% of the
hybrid-27B forward, ~95% of the dense-8B forward — the non-GEMM
attention/norm/rope CPU-reference paths + the untiled weight fraction;
tempura tiled 8.17 vs llama SIMD-only 74.08 vs llama tiled 370.07
pp512 on llama-3.1-8B-IQ4_XS). The GEMM slice the tiled wave owns is
CLOSED (verified bit-exact, 14-19x) and can move the composite only
by its ~5-25% share; composite bars therefore CALIBRATE THE GEMM WORK
ONLY via the bisected GEMM-slice deltas (the untiled/scalar-tiled/
tiled arm triple), never as absolute tok/s. Reaching the composite
class itself requires the non-GEMM x86 SIMD leg (the wave-2
scaffolding candidate, the 2026-12-10l decomposition). The bars stay
as written for the GEMM-slice reading of the discriminator A/B.

## Format coverage (owner-approved)

IQ4_XS first (simplest op: 4-bit LUT, no grid/sign machinery, Wmax=127 ->
the sign trick). Then the grid family IQ2_XXS/XS/S + IQ3_XXS/S (the
sign32/tern8 expansion stack — highest semantic density of the wave;
IQ-0's proptest identities MUST cover them before IQ-3 starts). K-quants
(Q6K at least; Q4K/Q5K/Q2K/Q3K rows exist upstream) INCLUDED-gated:
wire only where they beat the existing Q4kMnBlockJob/Q6kMnTiledJob.
IQ1_S/IQ1_M DEFERRED. Q2_0 (PrismML) NOT in this wave.

## The rounds

- IQ-0 (spike): the unpack layer ONLY — the shared tile struct + per-format
  scalar unpack from raw blocks, proptest identities forall-random-blocks,
  the C-tILED-OUTPUT probe + regeneration, Verus index maps. NO microtile,
  NO production wiring. The wave-1 lesson applies: the unpack is where the
  bugs live, and here they are silent.
- IQ-1: the IQ4_XS scalar driver + AVX2 sign-trick microtile (m>=8 gate,
  fall-through contract at mul_mat_q) + compare_gemm + registry row +
  fishtank Kani + the slab-sum Verus proof + ppl gate + rung-1 bar.
- IQ-2: perf rounds (the 8<=m<=16 narrow path — L1-sized K extent — plus
  measured unroll/alignment passes).
- IQ-3: the grid-format family (+ optional K-quant rows, gated).
- IQ-4 (post-merge): MoE/mm, thresholds, eligibility tuning.
- IQ-5: the aarch64/GB10 port — scalar driver + NEON dotprod microtile
  (16-col x 4-row bands, exact-i32), scalar unpack; GB10 re-gate on a772.
  First tiled mechanism on aarch64 anywhere — no oracle, our scalar twin +
  the ISA-neutral i32 proof are the evidence.
- Parallel decode leg (any time after IQ-1): IQ4_NL AVX2 dot first (cheap,
  independent, 79-class), then IQ4_XS/IQ2*/IQ3* AVX2/NEON dots — the
  steps-5-8 machinery, compare_vec_dot + the new dot C-vectors.

## IQ-2 re-scope: the measured round-0 audit (2026-12-22d, branch scaffold-iq2b)

The composite-gap decomposition at the 8B IQ4_XS pp512 (the scoping
audit's A/B + sudo-perf attribution, interleaved x2, record-ambient;
drivers at /data/iqbench/ on fishtank) OVERTURNED the original IQ-2
framing. Measured, tiled-ON composite (8.03 s / 512 tokens):

  50.0%  run_microtile_avx2_iq4xs::<256>   (the AVX2 microtile itself)
  26.8%  vec_dot_q5_k_q8_k SCALAR          (36 Q5_K tensors in the UD mix:
                                           all 32 attn_v + ffn_down blk 0-3;
                                           vec_dot_best had NO Q5K arm —
                                           the Tier-B AVX2 body existed but
                                           was only wired via the decode-path
                                           kernel_table TY_Q5K slot)
  14.9%  Vec<u8> alloc churn              (the scalar q4_k/q5_k dots
                                           allocated TWO heap Vecs per
                                           256-elem block to unpack
                                           scales/mins)
   7.2%  par_attention_prefill            (the R1 twin — NOT a wall)

The tiled ON/OFF A/B: 63.5-64.3 (ON) vs 40.5-40.8 (OFF) tok/s — the
tiled GEMM slice owns 36.4% of the untiled composite; even an infinitely
fast GEMM caps the composite at ~1.57x untiled. The honest decomposition
of the ~8x gap to llama's tiled 509-513: ~87% of our tiled-ON composite
is GEMM-side (microtile + scalar Q5_K + quantize churn), NOT scaffold —
the "scaffold owns the composite" hypothesis from IQ-2a is dead.
Attention is 7%. THE RE-RANKED LADDERS:

- IQ-2b round 1 (LANDED, 831cdcc): the Q5K vec_dot_best dispatch arm
  (TEMPURA_NO_AVX2_Q5K bisect) + the scalar-dot alloc kill (stack
  arrays, byte-identical) — the two cheap levers, 42% of the composite.
  Class change: x86 Q5_K PREFILL dots move scalar->AVX2 = the standing
  documented reassociation band (<=3.1e-7 rel; kernel-verify
  vec_dot_q5_k_avx2_vs_scalar_registry). Models WITHOUT Q5_K tensors
  (gemma Q4_K_M, qwen3 Q8_0, the 8B Q4_K_M) are BIT-UNCHANGED.
- IQ-2b round 2 (next): the AVX512VNNI microtile arm (upstream's
  512-MACs/instr dpbusd bands vs our 256-bit ~85) + the SIMD src0
  unpack (their nib4+pshufb LUT expansion vs our scalar) — the 50%
  slice. The Zen 5 box HAS avx512f+vnni (target-cpu=native already
  builds it); the narrow 8<=m<=16 path of the original IQ-2 is
  nearly irrelevant at pp512 (m=512 never binds it) and moves to
  the MoE prerequisites pile.
- The serial per-call activation quantize (upstream quantizes src0
  once per mat) is the remaining named lever after round 2.

Host-coverage closure on the way (round 1): f32dot_ggml_avx512.bin —
the crossval vector DESIGNED to be generated on avx512f hosts — was
never generated (the R1-2 round ran laptop batteries only; fishtank
crossval STRICT was never green). Generated at the pinned 279ba5e9 in
a scratch worktree (the shared checkout moved to 786da859 and
run_crossval.sh fails closed); committed so both host classes gate.
The par_prefill_bisect_wiring engine failure on fishtank is the
ALREADY-ROUTED host-class finding (pinned fingerprint is the laptop
class; Zen 5 takes the AVX-512 f32 dot rows) — pre-existing at
e83d987, reproduced, NOT this round's.

## IQ-2b ROUND 2 DESIGN — the AVX512VNNI microtile (the design study,
## 2026-12-22d; upstream citations at the PINNED oracle 279ba5e9)

THE CENTRAL FINDING: the VNNI arm is BIT-IDENTICAL to the AVX2 arm by
construction — dpbusd computes the biased dot in exact i32 and the
correction `raw - BIAS*bsums` recovers exactly our debiased `corr`
(bsums == the 16-col activation sums by quantize_row_q8_k's own
construction, pinned by the IQ-0 identities; all partials far from
i32 overflow, so every accumulation order yields the SAME integer);
the f32 epilogue is the same op sequence our AVX2 arm already matches
the C probe's tiled dst on. CONSEQUENCES: round 2 is a BIT-EXACT-CLASS
admission (the rmsnorm-mul pattern): the bisect children assert
dispatch-counter deltas + bits == forced arms, NOT value differences;
non-vacuity comes from one adversarial discriminator (corrupted bsums
-> VNNI must diverge — the correction path is live) plus the counters.
kernel-verify's registry row carries max_relative_error = 0.0 (the
ScalarVecDotRegistry pattern).

THE ARM (upstream tiled-kernel.cpp:83-207 verbatim): 8-row x 16-col
bands; per subblock one bsums 512-bit load -> bias32; per 4-elem group
one shared activation load + per row one u32 broadcast + ONE
_mm512_dpbusd_epi32; exact-i32 s1_acc; epilogue mul(d0, cvt) +
fmadd(d1). New module tiled/microtile_avx512.rs (never churn the
verified microtile_avx2.rs). THE SRC1 BAND REPACK (tiled-kernel.cpp:
572-639): in-place 16x16 int32 transpose, just-in-time per band at the
driver's j0 head — keeps TiledWs at the 512 KB slot contract.
LAYOUT FIX EN ROUTE: TileSrc1.bsums flips to GROUP-MAJOR (upstream
tiled-kernel.h:45) so the band load is one aligned 512-bit load;
nothing reads bsums today (the recorded IQ-1 deviation — our arms
compute the debiased dot directly), so the flip is free and removes
the deviation.

THE SIMD SRC0 UNPACK (tiled.cpp:238-285: tiled_unpk_nib4 +
tiled_lut8, ~20 SIMD ops per 256-code block): byte-identical placement
to our scalar unpack_iq4_xs_block (index maps verified to coincide) —
include it, but honestly re-weighted: <~3% of the pp512 composite (the
audit's attribution put the scalar unpack below attention's 7.2%);
its real value is ragged tails + future MoE shapes. AVX2-gated
OnceLock selector; scalar stays the forced/Kani entry.

GATING: runtime probe avx512f+vl+dq+vnni (the laptop builds it under
target_feature but never executes — bisects land on AVX2 there;
fishtank's native build has the ISA). Bisects: TEMPURA_NO_TILED_AVX512
(-> avx2 arm) + TEMPURA_NO_TILED_UNPACK_AVX2 (-> scalar unpack).

VERIFICATION: vnni == avx2 bits through the driver at ragged shapes +
the corrupted-bsums discriminator + the repack round-trip vs an
explicit scalar mirror + SIMD-unpack == scalar byte-identical tiles
(fixed seed + forall-random-blocks) [all fishtank-hosted, SKIP-loudly
on the laptop]; born-split Kani shards (band address chain, repack
permutation bijection, SIMD store offsets — concrete dims, symbolic
placement; the symbolic-payload microtile body stays the documented
OOM class, unnecessary given the bit-identity); ONE Verus lemma
(dpbusd_bias_correction, unbounded pure integer); the C oracle
regenerated ON FISHTANK at the pin as iq4xs_tiled_dst_on_vnni.bin
(the standing dst_on pair keeps gating; record which host generated
it); the ppl gate + the record-ambient composite A/B (default-vnni vs
NO_TILED_AVX512 vs NO_TILED_MM, interleaved x2).

GAIN PROJECTION (honest arithmetic from the audit): MAC density AVX2
~5-6/instr vs VNNI ~20/instr -> realistic 2-3x on the 4.0 s microtile
body -> composite ~2.6-3.2 s = ~160-200 tok/s pp512 (2.5-3.1x over
today's tiled-ON) — STILL ~2.6-3.5x under llama's 509-513; the
residual decomposes into band loads/u32 broadcast, unpack+quantize
(~5%), threading (upstream's dynamic chunk queue vs our static
split), and llama's fully-SIMD+MT scaffold. THE ONE UNKNOWN: Zen 5's
vpdpbusd.zmm uop throughput — if the measured microtile speedup is
<1.5x, fall back to 4-row band-width tuning before reshaping.

THE SERIAL ACTIVATION QUANTIZE: measured <1% of the pp512 composite
(7 sites x 32 layers x ~0.28 ms) — NOT round-2 scope; its own
micro-round (upstream's ith/nth split tiled.cpp:1072-1074 + the
shared-quantize-groups pattern) after round 2, likely with IQ-4's MoE
work.
