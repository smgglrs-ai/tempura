/// Hand-written PTX kernel for Q4K x Q8_1 batch GEMM using INT8 tensor cores
/// (sm_120), the llama.cpp-mmq-STRUCTURED variant (2026-11-19 restructure):
/// one CTA covers 128 NEURONS x 32 TOKENS, both operands staged through
/// shared memory per k-block via cp.async (SINGLE buffer: 29696 bytes, so
/// THREE CTAs co-reside per SM and cover each other's staging latency --
/// the earlier variants measured the kernel latency-bound: single-buffer
/// register staging 3635 tok/s pp128 at 2 CTAs/SM, double-buffered 59392 B
/// at 1 CTA/SM 3938 tok/s, J=64 3318 tok/s (grid tail); see the 2026-11-19
/// status entry for the full iteration history).
///
/// Weights are staged RAW (packed nibbles, 16 KiB per k-block) and the
/// nibble planes are unpacked at A-fragment load time (+~6 bit-ops per
/// (warp, group), amortized over 4 token-tile mmas). Buffer layout:
///   w_qs_raw 128x32 words = 16384 | w_dm 128x8 half2 = 4096 |
///   a_qs 32x64 words = 8192 | a_ds 8x32 words = 1024   -> 29696 bytes of
/// DYNAMIC shared memory (opt-in above the 48 KiB static limit is not
/// needed at this size, but the dynamic form matches the q6k batch
/// pattern and keeps the PTX free of a static buffer).
///
/// # Numerics class (DIFFERENT from mma128 -- probe-gated, not bit-identical)
///
/// The weight-side scale products (d*sc) and (dmin*mv) are computed in f16
/// at staging time (`mul.f16`, one RNE rounding each -- llama.cpp mmq's
/// load-time half2 pre-extraction class). Everything else matches the
/// mma128 class: raw nibbles in the mma (exact int32 C), exact integer q8
/// rowsum from the Q8_1 ds word, f32 scale application and f32 accumulation
/// across k-blocks in kb order. The CPU probe mirror models this op
/// sequence (ulp-level agreement, measured ~3e-8); the class band vs the
/// per-row kpar8 reference is ~5e-5 (the f16 scale rounding, 2^-11
/// relative), gated at 2e-3, and the end-to-end quality gates (MMLU / ppl)
/// are the real arbiter.
///
/// # Geometry
///
/// Grid:  (n/128, ceil(m/32), 1) -- requires n % 128 == 0 (all prefill
///        shapes: 4096, 14336), m <= 128 (the prefill chunk).
/// Block: (256, 1, 1) -- 8 warps; warp w owns neurons [16w, 16w+16).
/// Per k-block: 8 warps x 8 sub-blocks(32k) x 4 token-tiles(8 tokens)
///            = 256 mma.sync.m16n8k32 per CTA, 16 f32 accumulators/thread.
///
/// # Per-k-block schedule
///
///   bar.sync                 -- all warps done computing on the buffer
///   cp.async staging(kb)     -- raw weights + activations + ds words
///   w_dm(kb)                 -- f16 scale products (register path)
///   cp.async.wait_group 0    -- copies arrived
///   bar.sync                 -- staging visible to all warps
///   compute(kb)              -- 256 mmas + epilogues
pub const MIN_CC: u32 = 1200;
pub const ENTRY: &str = "q4k_mmq_batch_sm120";
/// FMA-form epilogue variant entry (micro-experiment 2026-11-21).
pub const ENTRY_FFMA: &str = "q4k_mmq_batch_sm120_ffma";
/// f16x2 packed-pos epilogue variant entry (micro-experiment 2026-11-21).
pub const ENTRY_H2: &str = "q4k_mmq_batch_sm120_h2";
/// Wide token-tile variants (2026-11-22 differential round): the SAME
/// kernel with J = 64 / 128 tokens per CTA so the weight staging, the
/// per-k-block barriers and the A-fragment unpack amortize over 2x / 4x
/// more token tiles (llama.cpp's mmq runs J=128 at pp128 -- its per-shape
/// advantage over our J=32 is ~2.3x on gate/up). Numerics are UNCHANGED
/// (the per-element op sequence and accumulation order are J-independent:
/// J only sets which tokens a CTA owns). J=128 needs 57344 B of dynamic
/// smem -> 1 CTA/SM; J=64 38912 B -> 2 CTAs/SM; J=32 29696 B -> 3.
pub const ENTRY_J64: &str = "q4k_mmq_batch_sm120_j64";
pub const ENTRY_J128: &str = "q4k_mmq_batch_sm120_j128";
/// Epilogue micro-experiments at J=128 (the 2026-11-21 washes were
/// measured at J=32 with 3 CTAs/SM; J=128 runs 1 CTA/SM, a different
/// issue/latency regime -- re-measured 2026-11-22).
pub const ENTRY_FFMA_J128: &str = "q4k_mmq_batch_sm120_ffma_j128";
pub const ENTRY_H2_J128: &str = "q4k_mmq_batch_sm120_h2_j128";
/// Split-reduce entry (same module): out[i] = sum_s partials[s][i], s in
/// fixed order 0..splits-1 (deterministic combine for grid.z k-splits).
pub const ENTRY_REDUCE: &str = "q4k_mmq_split_reduce";
/// GLU-fused entries (2026-11-30, the last mapped prefill delta): gate and
/// up share the SAME activation, so one CTA computes BOTH matrices (the
/// activation side -- B fragments, a_qs/a_ds staging, the Q8_1 quantize --
/// is staged once) and applies silu(gate)*up in the writeback epilogue.
/// The separate silu_mul pass (and the gate/up HBM round-trips) disappear.
/// Two aspects:
///   - j64: every thread accumulates BOTH matrices (2x J/2 f32 accs; at
///     J=64 that is 64 accs/thread -- the same budget as the unfused J=128).
///   - j128: warp-split -- warps 0-3 own gate, warps 4-7 own up (the same
///     per-thread register budget as the unfused J=128); the writeback
///     exchanges the gate accumulators through a 2 KiB smem tile (NOT L2:
///     the 2026-10-29 MXFP4 epilogue-read fusion died on scattered
///     cross-CTA HBM reads; here the partner value comes from a sibling
///     warp's registers via coalesced smem).
/// Numerics: the gate and up accumulators individually keep the exact
/// unfused op sequence and (kb, g, jt) order; silu-mul is applied to the
/// same f32 values with the cutile silu_mul op sequence (ex2.approx exp,
/// div.rn reciprocal -- probe-gated BITWISE vs the unfused pair).
/// k-split composes: splits > 1 writes gate/up partials to SEPARATE
/// buffers and the fused `q4k_mmq_glu_split_reduce` applies silu-mul after
/// the fixed-order ascending-z combine (bit-identical to the unfused
/// split + silu_mul sequence).
pub const ENTRY_GLU_J64: &str = "q4k_mmq_glu_batch_sm120_j64";
pub const ENTRY_GLU_J128: &str = "q4k_mmq_glu_batch_sm120_j128";
pub const ENTRY_GLU_REDUCE: &str = "q4k_mmq_glu_split_reduce";
/// Dynamic shared memory: the J=32 staging buffer (padded strides).
pub const DYNAMIC_SMEM: usize = 32768;
/// GLU smem layout (bytes): two weight regions + the SHARED activation
/// regions + (j128 only, allocated unconditionally for layout uniformity)
/// the 2 KiB writeback exchange tile.
pub const GLU_BUF_W_QS_G: u32 = 0;
pub const GLU_BUF_W_DM_G: u32 = 18432;
pub const GLU_BUF_W_QS_U: u32 = 23040;
pub const GLU_BUF_W_DM_U: u32 = 41472;
pub const GLU_BUF_A_QS: u32 = 46080;
pub const GLU_EXCHANGE: usize = 2048;

/// (total smem bytes, a_ds offset) for a GLU J variant.
pub fn glu_geometry(j: usize) -> (usize, u32) {
    assert!(j == 64 || j == 128, "GLU J must be 64/128; got {j}");
    let a_ds = GLU_BUF_A_QS + (j * 272) as u32;
    (GLU_BUF_A_QS as usize + j * 304 + GLU_EXCHANGE, a_ds)
}

/// Dynamic smem bytes for a GLU J variant.
pub fn glu_dynamic_smem(j: usize) -> usize {
    glu_geometry(j).0
}
/// Buffer layout offsets (bytes) -- the J-independent weight regions.
pub const BUF_W_QS: u32 = 0;
pub const BUF_W_DM: u32 = 18432;
pub const BUF_A_QS: u32 = 23040;

/// Per-J geometry: (smem bytes, a_qs offset, a_ds offset). The weight
/// sides are J-independent; the activation sides scale with J.
///
/// 2026-11-22 BANK-CONFLICT FIX (ncu on the j128 kernel: 6-way average
/// conflicts on shared loads, 78% of wavefronts, est. 67% speedup): the
/// unpadded strides (w_qs 128 B/neuron, a_qs 256 B/token, w_dm 32
/// B/neuron) are all multiples of 32 words, so the 8 neurons/tokens a
/// warp's fragment load touches map to the SAME bank set. Padded strides
/// (144 / 272 / 36 B) put lane gid*4+tid4's word in bank
/// (4*row + jt_off + tid4) % 32 -- a per-instruction bijection.
///   w_qs: 128 * 144 = 18432 | w_dm: 128 * 36 = 4608 |
///   a_qs: J * 272 | a_ds: J * 32
pub fn geometry(j: usize) -> (usize, u32, u32) {
    assert!(j == 32 || j == 64 || j == 128, "J must be 32/64/128");
    let a_qs = 23040u32;
    let a_ds = a_qs + (j * 272) as u32;
    (23040 + j * 304, a_qs, a_ds)
}

/// Dynamic smem bytes for a J variant.
pub fn dynamic_smem(j: usize) -> usize {
    geometry(j).0
}

/// Padded smem row strides (bytes).
pub const STRIDE_W_QS: u32 = 144;
pub const STRIDE_A_QS: u32 = 272;
pub const STRIDE_W_DM: u32 = 36;

/// One token-tile mma body (jt = 0..4, unrolled by the generator).
const JT_BODY: &str = r#"
        // B fragment (8 tokens x 32k): col = gid -> token jt*8+gid
        add.u32  %r201, %r150, %r60;
        add.u32  %r201, %r201, JT2048;
        ld.shared.b32 %r202, [%r201];
        ld.shared.b32 %r203, [%r201 + 16];
        // ds pair (tokens 2*tid4, 2*tid4+1 of the tile), group-major
        shl.b32  %r204, %r25, DSGSHIFT;
        add.u32  %r205, %r151, %r204;
        add.u32  %r205, %r205, JT32;
        ld.shared.v2.b32 {%r206, %r207}, [%r205];
        mov.b32 {%h10, %h11}, %r206;        // d8[c0], rowsum[c0]
        mov.b32 {%h12, %h13}, %r207;        // d8[c1], rowsum[c1]
        cvt.f32.f16 %f200, %h10;
        cvt.f32.f16 %f201, %h12;
        cvt.s32.s16 %r208, %h11;
        cvt.rn.f32.s32 %f202, %r208;
        cvt.s32.s16 %r209, %h13;
        cvt.rn.f32.s32 %f203, %r209;
        // scale products (f32; ax/ay are the f16-pre-extracted values)
        mul.f32 %f210, %f30, %f200;         // pos[lo][c0] = ax_lo * d8_c0
        mul.f32 %f211, %f30, %f201;         // pos[lo][c1]
        mul.f32 %f212, %f31, %f200;         // pos[hi][c0] = ax_hi * d8_c0
        mul.f32 %f213, %f31, %f201;         // pos[hi][c1]
        mul.f32 %f214, %f200, %f202;        // tb[c0] = d8_c0 * rs_c0
        mul.f32 %f215, %f201, %f203;        // tb[c1]
        mul.f32 %f216, %f32, %f214;         // min[lo][c0] = ay_lo * tb_c0
        mul.f32 %f217, %f32, %f215;         // min[lo][c1]
        mul.f32 %f218, %f33, %f214;         // min[hi][c0]
        mul.f32 %f219, %f33, %f215;         // min[hi][c1]
        // MMA: D = A (16 neurons x 32k) * B (8 tokens x 32k)
        mov.u32 %r220, 0; mov.u32 %r221, 0;
        mov.u32 %r222, 0; mov.u32 %r223, 0;
        mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
            {%r220, %r221, %r222, %r223},
            {%r70, %r71, %r72, %r73},
            {%r202, %r203},
            {%r220, %r221, %r222, %r223};
        // epilogue: acc += D * pos + min (f32 fma + add, kb order)
        cvt.rn.f32.s32 %f220, %r220;
        fma.rn.f32 %f{ACC0}, %f220, %f210, %f{ACC0};
        add.f32 %f{ACC0}, %f{ACC0}, %f216;
        cvt.rn.f32.s32 %f221, %r221;
        fma.rn.f32 %f{ACC1}, %f221, %f211, %f{ACC1};
        add.f32 %f{ACC1}, %f{ACC1}, %f217;
        cvt.rn.f32.s32 %f222, %r222;
        fma.rn.f32 %f{ACC2}, %f222, %f212, %f{ACC2};
        add.f32 %f{ACC2}, %f{ACC2}, %f218;
        cvt.rn.f32.s32 %f223, %r223;
        fma.rn.f32 %f{ACC3}, %f223, %f213, %f{ACC3};
        add.f32 %f{ACC3}, %f{ACC3}, %f219;
"#;

/// FMA-FORM epilogue variant (micro-experiment 2026-11-21): the min/max
/// decomposition is regrouped as acc += d8 * fma(D, ax, ay*rs) -- 12 fp ops
/// per (g, jt) instead of 18 (4 mul + 8 fma vs 10 mul + 4 fma + 4 add),
/// the cheap restructure the 2026-11-21 status entry recorded ahead of the
/// f16x2 packed form. DIFFERENT numerics class (fewer roundings: ay*rs
/// rounds once, then two fused adds) -- mirror-gated before any default
/// flip; measurement-only until then.
const JT_BODY_FFMA: &str = r#"
        add.u32  %r201, %r150, %r60;
        add.u32  %r201, %r201, JT2048;
        ld.shared.b32 %r202, [%r201];
        ld.shared.b32 %r203, [%r201 + 16];
        shl.b32  %r204, %r25, DSGSHIFT;
        add.u32  %r205, %r151, %r204;
        add.u32  %r205, %r205, JT32;
        ld.shared.v2.b32 {%r206, %r207}, [%r205];
        mov.b32 {%h10, %h11}, %r206;
        mov.b32 {%h12, %h13}, %r207;
        cvt.f32.f16 %f200, %h10;
        cvt.f32.f16 %f201, %h12;
        cvt.s32.s16 %r208, %h11;
        cvt.rn.f32.s32 %f202, %r208;
        cvt.s32.s16 %r209, %h13;
        cvt.rn.f32.s32 %f203, %r209;
        // regrouped min term: m[h][c] = ay_h * rs_c (4 muls)
        mul.f32 %f210, %f32, %f202;         // m[lo][c0]
        mul.f32 %f211, %f32, %f203;         // m[lo][c1]
        mul.f32 %f212, %f33, %f202;         // m[hi][c0]
        mul.f32 %f213, %f33, %f203;         // m[hi][c1]
        mov.u32 %r220, 0; mov.u32 %r221, 0;
        mov.u32 %r222, 0; mov.u32 %r223, 0;
        mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
            {%r220, %r221, %r222, %r223},
            {%r70, %r71, %r72, %r73},
            {%r202, %r203},
            {%r220, %r221, %r222, %r223};
        // acc += d8_c * (D*ax_h + m[h][c]) -- 8 fmas, 2 roundings per term
        cvt.rn.f32.s32 %f220, %r220;
        fma.rn.f32 %f221, %f220, %f30, %f210;
        fma.rn.f32 %f{ACC0}, %f200, %f221, %f{ACC0};
        cvt.rn.f32.s32 %f222, %r221;
        fma.rn.f32 %f223, %f222, %f30, %f211;
        fma.rn.f32 %f{ACC1}, %f201, %f223, %f{ACC1};
        cvt.rn.f32.s32 %f224, %r222;
        fma.rn.f32 %f225, %f224, %f31, %f212;
        fma.rn.f32 %f{ACC2}, %f200, %f225, %f{ACC2};
        cvt.rn.f32.s32 %f226, %r223;
        fma.rn.f32 %f227, %f226, %f31, %f213;
        fma.rn.f32 %f{ACC3}, %f201, %f227, %f{ACC3};
"#;

/// F16X2 packed-POS epilogue variant (micro-experiment 2026-11-21): the
/// four pos products ax*d8 are computed as TWO mul.f16x2 packed ops (the
/// d8 pair packed from the ds words, ax duplicated per g) and unpacked
/// with cvt.f32.f16 -- the paper analysis says the issue count is a wash
/// (8 muls + 6 cvts + 1 mov vs 10 muls + 2 cvts) unless the f16 pipe
/// dual-issues under the cvt wall. DIFFERENT numerics class (pos rounds
/// to f16 once, 2^-11). Measurement-only until mirror-gated.
/// Uses %br5 (ax_lo dup) / %br6 (ax_hi dup), packed per g by the caller.
const JT_BODY_H2: &str = r#"
        add.u32  %r201, %r150, %r60;
        add.u32  %r201, %r201, JT2048;
        ld.shared.b32 %r202, [%r201];
        ld.shared.b32 %r203, [%r201 + 16];
        shl.b32  %r204, %r25, DSGSHIFT;
        add.u32  %r205, %r151, %r204;
        add.u32  %r205, %r205, JT32;
        ld.shared.v2.b32 {%r206, %r207}, [%r205];
        mov.b32 {%h10, %h11}, %r206;
        mov.b32 {%h12, %h13}, %r207;
        cvt.f32.f16 %f200, %h10;            // d8[c0] f32 (the min chain)
        cvt.f32.f16 %f201, %h12;            // d8[c1] f32
        mov.b32 %br0, {%h10, %h12};        // packed d8 pair
        mul.f16x2 %br1, %br5, %br0;         // {pos[lo][c0], pos[lo][c1]}
        mul.f16x2 %br2, %br6, %br0;         // {pos[hi][c0], pos[hi][c1]}
        mov.b32 {%h15, %h16}, %br1;
        mov.b32 {%h17, %h18}, %br2;
        cvt.f32.f16 %f210, %h15;
        cvt.f32.f16 %f211, %h16;
        cvt.f32.f16 %f212, %h17;
        cvt.f32.f16 %f213, %h18;
        cvt.s32.s16 %r208, %h11;
        cvt.rn.f32.s32 %f202, %r208;
        cvt.s32.s16 %r209, %h13;
        cvt.rn.f32.s32 %f203, %r209;
        mul.f32 %f214, %f200, %f202;        // tb[c0]
        mul.f32 %f215, %f201, %f203;        // tb[c1]
        mul.f32 %f216, %f32, %f214;
        mul.f32 %f217, %f32, %f215;
        mul.f32 %f218, %f33, %f214;
        mul.f32 %f219, %f33, %f215;
        mov.u32 %r220, 0; mov.u32 %r221, 0;
        mov.u32 %r222, 0; mov.u32 %r223, 0;
        mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
            {%r220, %r221, %r222, %r223},
            {%r70, %r71, %r72, %r73},
            {%r202, %r203},
            {%r220, %r221, %r222, %r223};
        cvt.rn.f32.s32 %f220, %r220;
        fma.rn.f32 %f{ACC0}, %f220, %f210, %f{ACC0};
        add.f32 %f{ACC0}, %f{ACC0}, %f216;
        cvt.rn.f32.s32 %f221, %r221;
        fma.rn.f32 %f{ACC1}, %f221, %f211, %f{ACC1};
        add.f32 %f{ACC1}, %f{ACC1}, %f217;
        cvt.rn.f32.s32 %f222, %r222;
        fma.rn.f32 %f{ACC2}, %f222, %f212, %f{ACC2};
        add.f32 %f{ACC2}, %f{ACC2}, %f218;
        cvt.rn.f32.s32 %f223, %r223;
        fma.rn.f32 %f{ACC3}, %f223, %f213, %f{ACC3};
        add.f32 %f{ACC3}, %f{ACC3}, %f219;
"#;

/// cp.async staging of the k-block's WEIGHT words (w_qs raw nibbles) into
/// the buffer at base `%r28`, region `BUF_W_QS`. Thread t handles words
/// t + i*256 (16 each). Split out of the historical STAGE_BODY so the GLU
/// entries can stage TWO weight regions + ONE activation set.
const STAGE_W: &str = r#"
        // ---- w_qs raw words: thread t handles words t + i*256 (16 each)
        mov.u32 %r95, 0;
STAGE_W_LOOP:
        setp.ge.u32 %p10, %r95, 16;
        @%p10 bra STAGE_W_DONE;
        mad.lo.u32 %r53, %r95, 256, %r5;   // w
        shr.u32 %r54, %r53, 5;             // neuron (local)
        and.b32 %r55, %r53, 31;            // wi
        // global word offset: ((n_base + neuron) * k_blocks + kb) * 36 + 4 + wi
        add.u32 %r57, %r4, %r54;
        mul.lo.u32 %r58, %r57, %r1;
        add.u32 %r58, %r58, %r21;
        mul.lo.u32 %r58, %r58, 36;
        add.u32 %r58, %r58, %r55;
        add.u32 %r58, %r58, 4;
        shl.b32 %r58, %r58, 2;             // word -> byte offset
        cvt.u64.u32 %rd10, %r58;
        add.u64 %rd10, %rd10, %rd0;
        // smem dst: %r28 + neuron*144 + wi*4 (padded stride, bank conflicts)
        mul.lo.u32 %r59, %r54, 144;
        shl.b32 %r230, %r55, 2;
        add.u32 %r59, %r59, %r230;
        add.u32 %r59, %r59, %r28;
        add.u32 %r59, %r59, BUF_W_QS;
        cp.async.ca.shared.global [%r59], [%rd10], 4;
        add.u32 %r95, %r95, 1;
        bra STAGE_W_LOOP;
STAGE_W_DONE:
"#;

/// cp.async staging of the k-block's ACTIVATION words (a_qs) into the
/// buffer at base `%r28`, region `BUF_A_QS`. AQITER = a_qs words per
/// thread (J/4).
const STAGE_A: &str = r#"
        // ---- a_qs words: thread t handles words t + i*256 (J/4 each)
        mov.u32 %r95, 0;
STAGE_A_LOOP:
        setp.ge.u32 %p13, %r95, AQITER;
        @%p13 bra STAGE_A_DONE;
        mad.lo.u32 %r101, %r95, 256, %r5;  // w
        shr.u32 %r102, %r101, 6;           // token (local)
        and.b32 %r103, %r101, 63;          // word
        add.u32 %r104, %r40, %r102;        // global row
        mul.lo.u32 %r108, %r102, 272;      // token*272 (padded stride)
        shl.b32 %r109, %r103, 2;
        add.u32 %r108, %r108, %r109;
        add.u32 %r108, %r108, %r28;
        add.u32 %r108, %r108, BUF_A_QS;
        setp.ge.u32 %p14, %r104, %r6;      // row >= m -> zero-fill
        mov.u32 %r105, 0;
        @%p14 bra STAGE_A_ZFILL;
        mul.lo.u32 %r106, %r104, %r1;
        shl.b32 %r106, %r106, 6;           // row * k_blocks * 64 words
        shl.b32 %r107, %r21, 6;            // kb*64
        add.u32 %r106, %r106, %r107;
        add.u32 %r106, %r106, %r103;
        shl.b32 %r106, %r106, 2;           // word -> byte
        cvt.u64.u32 %rd12, %r106;
        add.u64 %rd12, %rd12, %rd1;
        cp.async.ca.shared.global [%r108], [%rd12], 4;
        bra STAGE_A_NEXT;
STAGE_A_ZFILL:
        st.shared.b32 [%r108], %r105;
STAGE_A_NEXT:
        add.u32 %r95, %r95, 1;
        bra STAGE_A_LOOP;
STAGE_A_DONE:
"#;

/// a_ds staging (J tokens x 8 groups, one u32 word each): thread t covers
/// words t + i*256, i in 0..J/32 -- token = (t>>3) + 32*i, g = t&7. The
/// smem layout is group-major with a J-dependent group stride (J*4 bytes),
/// matching the JT_BODY read (DSGSHIFT).
fn stage_ds(j: usize) -> String {
    let gstride = j * 4;
    let iters = j / 32;
    let mut s = String::new();
    s.push_str(&format!(
        r#"
        // ---- a_ds words: J/32 = {iters} per thread, group-major
        mov.u32 %r95, 0;
STAGE_DS_LOOP:
        setp.ge.u32 %p16, %r95, {iters};
        @%p16 bra STAGE_DS_DONE;
        shr.u32 %r110, %r5, 3;
        shl.b32 %r240, %r95, 5;             // 32*i tokens
        add.u32 %r110, %r110, %r240;
        and.b32 %r111, %r5, 7;
        add.u32 %r112, %r40, %r110;        // global row
        shl.b32 %r116, %r111, {log2g};     // g*{gstride} ({j} tokens per group)
        shl.b32 %r117, %r110, 2;           // token*4
        add.u32 %r116, %r116, %r117;
        add.u32 %r116, %r116, %r28;
        add.u32 %r116, %r116, BUF_A_DS;
        setp.ge.u32 %p15, %r112, %r6;
        mov.u32 %r113, 0;
        @%p15 bra STAGE_DS_ZFILL;
        mul.lo.u32 %r114, %r112, %r1;
        shl.b32 %r114, %r114, 3;           // row * k_blocks * 8 words
        shl.b32 %r231, %r21, 3;            // kb*8
        add.u32 %r114, %r114, %r231;
        add.u32 %r114, %r114, %r111;
        shl.b32 %r114, %r114, 2;           // word -> byte
        cvt.u64.u32 %rd13, %r114;
        add.u64 %rd13, %rd13, %rd2;
        cp.async.ca.shared.global [%r116], [%rd13], 4;
        bra STAGE_DS_NEXT;
STAGE_DS_ZFILL:
        st.shared.b32 [%r116], %r113;
STAGE_DS_NEXT:
        add.u32 %r95, %r95, 1;
        bra STAGE_DS_LOOP;
STAGE_DS_DONE:
"#,
        iters = iters,
        gstride = gstride,
        j = j,
        log2g = log2(gstride),
    ));
    s
}

/// w_dm computation + store into the buffer at base `%r28`, from the
/// header words in %r160 (d|dmin), %r161 (s0), %r162 (s1), %r163 (s2).
/// Thread t covers neuron t>>1, groups [4*(t&1), +4).
const WDM_BODY: &str = r#"
    mov.b32 {%h0, %h1}, %r160;             // d, dmin
    xor.b16 %h2, %h1, 0x8000;              // -dmin
    shr.u32 %r168, %r5, 1;                 // neuron (local)
    and.b32 %r169, %r5, 1;
    shl.b32 %r170, %r169, 2;               // g0 = half*4
    mov.u32 %r171, 0;
WDM_LOOP:
    setp.ge.u32 %p11, %r171, 4;
    @%p11 bra WDM_DONE;
    add.u32 %r232, %r170, %r171;
    setp.ge.u32 %p12, %r232, 4;
    @!%p12 bra WDM_LOW;
    sub.u32 %r173, %r232, 4;
    shl.b32 %r174, %r173, 3;               // i*8
    shr.b32 %r175, %r163, %r174;
    and.b32 %r175, %r175, 0x0F;
    shr.b32 %r176, %r161, %r174;
    and.b32 %r176, %r176, 0xC0;
    shr.u32 %r176, %r176, 2;
    or.b32  %r177, %r175, %r176;           // sc_g
    shr.b32 %r178, %r163, %r174;
    shr.u32 %r178, %r178, 4;
    and.b32 %r178, %r178, 0x0F;
    shr.b32 %r179, %r162, %r174;
    and.b32 %r179, %r179, 0xC0;
    shr.u32 %r179, %r179, 2;
    or.b32  %r180, %r178, %r179;           // mv_g
    bra WDM_HAVE;
WDM_LOW:
    shl.b32 %r174, %r232, 3;               // g*8
    shr.b32 %r177, %r161, %r174;
    and.b32 %r177, %r177, 63;
    shr.b32 %r180, %r162, %r174;
    and.b32 %r180, %r180, 63;
WDM_HAVE:
    cvt.rn.f16.u32 %h3, %r177;
    cvt.rn.f16.u32 %h4, %r180;
    mul.f16 %h5, %h0, %h3;
    mul.f16 %h6, %h2, %h4;
    mov.b32 %r181, {%h5, %h6};
    mul.lo.u32 %r182, %r168, 36;           // neuron*36 (padded stride)
    shl.b32 %r183, %r232, 2;
    add.u32 %r182, %r182, %r183;
    add.u32 %r182, %r182, %r28;
    add.u32 %r182, %r182, BUF_W_DM;
    st.shared.b32 [%r182], %r181;
    add.u32 %r171, %r171, 1;
    bra WDM_LOOP;
WDM_DONE:
"#;

/// Load the w_dm header words for k-block `%r21` (neuron = tid>>1) into
/// %r160..%r163.
const WDM_LOAD: &str = r#"
    shr.u32 %r164, %r5, 1;                 // neuron (local)
    add.u32 %r165, %r4, %r164;
    mul.lo.u32 %r166, %r165, %r1;
    add.u32 %r166, %r166, %r21;
    mul.lo.u32 %r166, %r166, 144;
    cvt.u64.u32 %rd11, %r166;
    add.u64 %rd11, %rd11, %rd0;
    ld.global.nc.b32 %r160, [%rd11];       // d | dmin
    ld.global.nc.b32 %r161, [%rd11 + 4];   // s0
    ld.global.nc.b32 %r162, [%rd11 + 8];   // s1
    ld.global.nc.b32 %r163, [%rd11 + 12];  // s2
"#;

pub fn ptx() -> &'static str {
    static PTX: OnceLock<String> = OnceLock::new();
    PTX.get_or_init(build_module)
}

/// FMA-form epilogue variant (micro-experiment 2026-11-21): entry
/// `q4k_mmq_batch_sm120_ffma`. Same staging/geometry/split machinery; only
/// the per-(g, jt) scale-chain op mix changes (12 fp ops vs 18).
pub fn ptx_ffma() -> &'static str {
    ptx()
}

/// f16x2 packed-pos epilogue variant (micro-experiment 2026-11-21): entry
/// `q4k_mmq_batch_sm120_h2`. The four pos products run as two mul.f16x2
/// packed ops (ax duplicated per g into %br5/%br6, the d8 pair packed
/// from the ds words); needs %h<24> for the pos unpack.
pub fn ptx_h2() -> &'static str {
    ptx()
}

/// Per-g setup for the h2 variant: duplicate ax into packed f16x2 operands.
const G_EXTRA_H2: &str = r#"
    mov.b32 %br5, {%h7, %h7};              // (ax_lo, ax_lo)
    mov.b32 %br6, {%h9, %h9};              // (ax_hi, ax_hi)
"#;

fn build_module() -> String {
    let header = r#".version 8.7
.target sm_120
.address_size 64

// q4k_mmq_batch_sm120 -- llama.cpp-mmq-structured Q4K x Q8_1 batch GEMM.
// 128 neurons x J tokens per CTA, cp.async smem staging (single buffer),
// raw-weight staging with load-time nibble unpack, f16 scale
// pre-extraction. Grid (n/128, ceil(m/J)), block (256,1,1).
//
// Entries: the J=32 default (+ the ffma/h2 epilogue micro-experiments,
// J=32) and the J=64/J=128 wide-token variants (2026-11-22): J only sets
// the token-tile aspect -- the per-element op sequence and accumulation
// order are J-independent, so all entries share one numerics class and
// one CPU probe mirror.
//
// Parameters:
//   param_weights:  *const u32 -- native GGUF Q4K [N * k_blocks * 36 u32]
//   param_act_qs:   *const u32 -- Q8_1 activations [M * k_blocks * 64 u32]
//   param_act_ds:   *const u32 -- Q8_1 ds words    [M * k_blocks * 8 u32]
//   param_out:      *mut f32   -- output [M * N]
//   param_n:        u32        -- N (multiple of 128)
//   param_k_blocks: u32        -- K = k_blocks * 256
//   param_m:        u32        -- M (actual rows, <= 128)
//   param_splits:   u32        -- grid.z k-split count (1 = unsplit)
//   param_partials: *mut f32   -- [splits * M * N] (split path)
// Dynamic shared memory (the staging buffer); module-scope extern, sized
// at launch via cuLaunchKernel's sharedMemBytes (J-dependent).
.extern .shared .align 16 .b8 dyn_smem[];
"#;
    let mut m = String::from(header);
    m.push_str(&build_entry(ENTRY, JT_BODY, "", 16, 32));
    m.push_str(&build_entry(ENTRY_FFMA, JT_BODY_FFMA, "", 16, 32));
    m.push_str(&build_entry(ENTRY_H2, JT_BODY_H2, G_EXTRA_H2, 24, 32));
    m.push_str(&build_entry(ENTRY_J64, JT_BODY, "", 16, 64));
    m.push_str(&build_entry(ENTRY_J128, JT_BODY, "", 16, 128));
    m.push_str(&build_entry(ENTRY_FFMA_J128, JT_BODY_FFMA, "", 16, 128));
    m.push_str(&build_entry(ENTRY_H2_J128, JT_BODY_H2, G_EXTRA_H2, 24, 128));
    m.push_str(&build_glu_entry(ENTRY_GLU_J64, 64, false));
    m.push_str(&build_glu_entry(ENTRY_GLU_J128, 128, true));
    m.push_str(SPLIT_REDUCE);
    m.push_str(GLU_REDUCE);
    m
}

fn log2(x: usize) -> usize {
    usize::BITS as usize - 1 - x.leading_zeros() as usize
}

/// Deterministic split combine (shared by every entry): out[i] =
/// sum_s partials[s*total + i], s in fixed order 0..splits-1 (f32 adds,
/// ascending s). Grid (ceil(total/256),1,1), block (256,1,1).
const SPLIT_REDUCE: &str = r#"
.visible .entry q4k_mmq_split_reduce(
    .param .u64 param_out,
    .param .u64 param_partials,
    .param .u32 param_total,
    .param .u32 param_splits
)
{
    .reg .u32  %r<12>;
    .reg .u64  %rd<12>;
    .reg .f32  %f<4>;
    .reg .pred %p<4>;

    ld.param.u64 %rd0, [param_out];
    ld.param.u64 %rd1, [param_partials];
    ld.param.u32 %r2,  [param_total];
    ld.param.u32 %r3,  [param_splits];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %tid.x;
    mad.lo.u32 %r6, %r4, 256, %r5;
    setp.ge.u32 %p1, %r6, %r2;
    @%p1 bra RED_DONE;

    cvt.u64.u32 %rd2, %r6;
    shl.b64 %rd2, %rd2, 2;

    mov.u32 %r8, 0;
    mov.f32 %f0, 0f00000000;
RED_LOOP:
    setp.ge.u32 %p2, %r8, %r3;
    @%p2 bra RED_FIN;
    mul.wide.u32 %rd3, %r8, %r2;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd4, %rd4, %rd2;
    ld.global.f32 %f1, [%rd4];
    add.f32 %f0, %f0, %f1;
    add.u32 %r8, %r8, 1;
    bra RED_LOOP;
RED_FIN:
    add.u64 %rd5, %rd0, %rd2;
    st.global.f32 [%rd5], %f0;
RED_DONE:
    ret;
}
"#;

/// Build one `.visible .entry` for a J variant. All register/predicate
/// names are entry-local (each entry is an independent function scope).
fn build_entry(entry: &str, jt_body: &str, g_extra: &str, h_regs: usize, j: usize) -> String {
    let (smem_bytes, buf_a_qs, buf_a_ds) = geometry(j);
    let jt_count = j / 8;
    let acc_count = j / 2;
    {
        let mut jt_bodies = String::new();
        for jt in 0..jt_count {
            let acc0 = 40 + jt * 4;
            let body = jt_body
                .replace("JT2048", &format!("{}", jt * 2176))
                .replace("JT32", &format!("{}", jt * 32))
                .replace("DSGSHIFT", &format!("{}", log2(j * 4)))
                .replace("{ACC0}", &format!("{acc0}"))
                .replace("{ACC1}", &format!("{}", acc0 + 1))
                .replace("{ACC2}", &format!("{}", acc0 + 2))
                .replace("{ACC3}", &format!("{}", acc0 + 3));
            jt_bodies.push_str(&body);
        }
        let mut acc_zero = String::new();
        for i in 0..acc_count {
            acc_zero.push_str(&format!("    mov.f32 %f{}, 0f00000000;\n", 40 + i));
        }
        // writeback: token = token_base + jt*8 + 2*tid4 + (i&1);
        // neuron = n_base + neuron_rel + 8*(i>>1); out[token*n + neuron]
        // When splits > 1 (grid.z k-split), the partial goes to
        // partials[z*m*n + token*n + neuron]; a fixed-order reduce kernel
        // combines them. splits == 1 keeps the direct out store.
        let mut wb = String::new();
        for jt in 0..jt_count {
            for i in 0..4usize {
                let acc = 40 + jt * 4 + i;
                wb.push_str(&format!(
                    "        add.u32 %r300, %r40, {tok};\n        add.u32 %r300, %r300, %r41;\n        setp.ge.u32 %p30, %r300, %r6;\n        @%p30 bra WB_SKIP_{jt}_{i};\n        add.u32 %r302, %r281, {neur};\n        mad.lo.u32 %r301, %r300, %r2, %r302;\n        shl.b32 %r301, %r301, 2;\n        cvt.u64.u32 %rd30, %r301;\n        setp.ne.u32 %p31, %r47, 1;\n        @%p31 bra WB_SPLIT_{jt}_{i};\n        add.u64 %rd30, %rd30, %rd3;\n        bra WB_STORE_{jt}_{i};\nWB_SPLIT_{jt}_{i}:\n        add.u64 %rd30, %rd30, %rd31;\n        add.u64 %rd30, %rd30, %rd4;\nWB_STORE_{jt}_{i}:\n        st.global.f32 [%rd30], %f{acc};\nWB_SKIP_{jt}_{i}:\n",
                    tok = jt * 8 + (i & 1),
                    neur = 8 * (i >> 1),
                    acc = acc,
                    jt = jt,
                    i = i
                ));
            }
        }
        let stage = format!("{STAGE_W}{STAGE_A}")
            .replace("AQITER", &format!("{}", j / 4))
            .to_string();
        format!(
            r#"
// J = {j}: {smem_bytes} bytes dynamic smem, {jt_count} token tiles,
// {acc_count} f32 accumulators/thread.
.visible .entry {entry}(
    .param .u64 param_weights,
    .param .u64 param_act_qs,
    .param .u64 param_act_ds,
    .param .u64 param_out,
    .param .u32 param_n,
    .param .u32 param_k_blocks,
    .param .u32 param_m,
    .param .u32 param_splits,
    .param .u64 param_partials
)
{{
    .reg .u32  %r<320>;
    .reg .b32  %br<8>;
    .reg .u64  %rd<40>;
    .reg .f32  %f<240>;
    .reg .pred %p<32>;
    .reg .b16  %h<{h_regs}>;

    ld.param.u64 %rd0, [param_weights];
    ld.param.u64 %rd1, [param_act_qs];
    ld.param.u64 %rd2, [param_act_ds];
    ld.param.u64 %rd3, [param_out];
    ld.param.u32 %r2,  [param_n];
    ld.param.u32 %r1,  [param_k_blocks];
    ld.param.u32 %r6,  [param_m];
    ld.param.u32 %r47, [param_splits];
    ld.param.u64 %rd4, [param_partials];

    mov.u32 %r18, dyn_smem;

    // ---- k-split range (grid.z): CTA z owns k-blocks [z*kb/S, (z+1)*kb/S).
    // splits == 1 (z == 0) covers [0, kb) -- the unsplit path, numerically
    // identical to the pre-split kernel.
    mov.u32 %r42, %ctaid.z;
    mul.lo.u32 %r44, %r42, %r1;
    div.u32 %r45, %r44, %r47;             // kb_lo
    add.u32 %r46, %r42, 1;
    mul.lo.u32 %r46, %r46, %r1;
    div.u32 %r46, %r46, %r47;             // kb_hi
    // partials tile offset (bytes): z * m * n * 4
    mul.lo.u32 %r43, %r6, %r2;            // m*n (u32: <= 128*14336)
    cvt.u64.u32 %rd31, %r42;
    cvt.u64.u32 %rd32, %r43;
    mul.lo.u64 %rd31, %rd31, %rd32;
    shl.b64 %rd31, %rd31, 2;

    // ---- thread decomposition ---------------------------------------------
    mov.u32 %r5, %tid.x;
    and.b32 %r19, %r5, 31;         // lane
    shr.u32 %r7, %r5, 5;           // warp_id w (0..7)
    and.b32 %r8, %r19, 3;          // tid4 = lane & 3
    shr.u32 %r9, %r19, 2;          // gid = lane >> 2 (0..7)

    // n_base = blockIdx.x * 128; token_base = blockIdx.y * J
    mov.u32 %r3, %ctaid.x;
    shl.b32 %r4, %r3, 7;           // n_base
    mov.u32 %r39, %ctaid.y;
    shl.b32 %r40, %r39, {tblog2};          // token_base = blockIdx.y * J

    // per-thread constants:
    // neuron_rel = w*16 + gid
    shl.b32 %r10, %r7, 4;
    add.u32 %r10, %r10, %r9;
    // dm word offset = neuron_rel*36 (within w_dm, padded stride)
    mul.lo.u32 %r13, %r10, 36;
    // raw weight row byte offset within w_qs: neuron_rel*144 (padded)
    mul.lo.u32 %r11, %r10, 144;
    // 2*tid4 (writeback col base)
    shl.b32 %r41, %r8, 1;
    // tid4*4 (A-fragment raw-word byte offset within a group pair)
    shl.b32 %r239, %r8, 2;
    // n_base + neuron_rel (writeback neuron base)
    add.u32 %r281, %r4, %r10;

    // ---- zero the f32 accumulators ----------------------------------------
{acc_zero}

    // ---- outer loop: k_blocks (this CTA's split range) ---------------------
    mov.u32 %r21, %r45;                   // kb = kb_lo

KB_LOOP:
    setp.ge.u32 %p5, %r21, %r46;
    @%p5 bra KB_DONE;

    // all warps done computing on the buffer before restaging it
    bar.sync 0;

    mov.u32 %r28, 0;                       // single buffer
{stage_loop}
{stage_ds}
    cp.async.commit_group;
{wdm_load}
{wdm_loop}

    cp.async.wait_group 0;
    bar.sync 0;

    // =====================================================================
    // COMPUTE(kb)
    // =====================================================================
    mov.u32 %r29, 0;                       // buffer base (dyn smem)
    shl.b32 %r60, %r8, 2;                  // goff = tid4*4
    mov.u32 %r25, 0;                       // g
G_LOOP:
    setp.ge.u32 %p16, %r25, 8;
    @%p16 bra G_DONE;

    // A fragments: raw weight words, nibble planes unpacked here.
    // word(k, row): w_qs[neuron][ (g>>1)*8 + tid4 (+4) ] -- the word index
    // depends on j = g>>1 only (both nibble planes share the word).
    shr.u32 %r26, %r25, 1;                 // j = g>>1
    shl.b32 %r27, %r26, 5;                 // j*32 bytes
    add.u32 %r233, %r29, %r11;             // buf + neuron_rel*128
    add.u32 %r233, %r233, %r27;
    add.u32 %r233, %r233, %r239;           // + tid4*4
    ld.shared.b32 %r235, [%r233];
    ld.shared.b32 %r236, [%r233 + 1152];   // neuron+8 row (8*144)
    ld.shared.b32 %r237, [%r233 + 16];
    ld.shared.b32 %r238, [%r233 + 1168];
    and.b32 %r234, %r25, 1;
    setp.eq.u32 %p17, %r234, 0;
    mov.u32 %r99, 0x0F0F0F0F;
    @%p17 bra PLANE_LO;
    shr.u32 %r70, %r235, 4; and.b32 %r70, %r70, %r99;
    shr.u32 %r71, %r236, 4; and.b32 %r71, %r71, %r99;
    shr.u32 %r72, %r237, 4; and.b32 %r72, %r72, %r99;
    shr.u32 %r73, %r238, 4; and.b32 %r73, %r73, %r99;
    bra PLANE_DONE;
PLANE_LO:
    and.b32 %r70, %r235, %r99;
    and.b32 %r71, %r236, %r99;
    and.b32 %r72, %r237, %r99;
    and.b32 %r73, %r238, %r99;
PLANE_DONE:

    // dm words -> f32 scale values: ax/ay for neurons (gid, gid+8)
    add.u32 %r121, %r29, %r13;             // buf + neuron_rel*32
    shl.b32 %r120, %r25, 2;                // g*4
    add.u32 %r121, %r121, %r120;
    add.u32 %r121, %r121, BUF_W_DM;
    ld.shared.b32 %r122, [%r121];          // (ax_lo, ay_lo) half2
    ld.shared.b32 %r123, [%r121 + 288];    // (ax_hi, ay_hi) (8*36)
    mov.b32 {{%h7, %h8}}, %r122;
    mov.b32 {{%h9, %h14}}, %r123;
    cvt.f32.f16 %f30, %h7;                 // ax_lo
    cvt.f32.f16 %f32, %h8;                 // ay_lo
    cvt.f32.f16 %f31, %h9;                 // ax_hi
    cvt.f32.f16 %f33, %h14;                // ay_hi
{g_extra}
    // per-thread a_qs / a_ds row bases (a_qs padded stride 272)
    mul.lo.u32 %r152, %r9, 272;
    add.u32 %r150, %r29, %r152;
    add.u32 %r150, %r150, BUF_A_QS;
    shl.b32 %r153, %r8, 3;                 // 2*tid4*4
    add.u32 %r151, %r29, %r153;
    add.u32 %r151, %r151, BUF_A_DS;

{jt_bodies}

    // next g
    add.u32 %r60, %r60, 32;
    add.u32 %r25, %r25, 1;
    bra G_LOOP;
G_DONE:

    add.u32 %r21, %r21, 1;
    bra KB_LOOP;
KB_DONE:

    // ---- writeback ---------------------------------------------------------
    // token = token_base + jt*8 + 2*tid4 + (i&1);
    // neuron = n_base + neuron_rel + 8*(i>>1); out[token*n + neuron]
{wb}

    ret;
}}
"#,
            acc_zero = acc_zero,
            wdm_load = WDM_LOAD,
            stage_loop = stage,
            stage_ds = stage_ds(j),
            wdm_loop = WDM_BODY,
            jt_bodies = jt_bodies,
            wb = wb,
            entry = entry,
            h_regs = h_regs,
            g_extra = g_extra,
            tblog2 = log2(j),
            j = j,
            jt_count = jt_count,
            acc_count = acc_count,
            smem_bytes = smem_bytes,
        )
        .replace("BUF_W_QS", &BUF_W_QS.to_string())
        .replace("BUF_W_DM", &BUF_W_DM.to_string())
        .replace("BUF_A_QS", &buf_a_qs.to_string())
        .replace("BUF_A_DS", &buf_a_ds.to_string())
    }
}

use std::sync::OnceLock;

/// SiLU(g) * u applied to register values, matching the cutile
/// `silu_mul_device_scratch` op sequence (the bit-identity target of the
/// fused path): cutile's default `exp` is approx-class (ex2.approx after
/// the log2e product -- see the silu precision probe in
/// cutile_elementwise.rs) and its default f32 division is
/// `cuda_tile.divf` with NearestEven rounding (div.rn.f32).
/// Placeholders: {G} gate value, {U} up value, {T*} scratch regs.
const GLU_SILU: &str = r#"
        mul.f32 {T0}, {G}, 0fBFB8AA3B;      // -g * log2(e)
        ex2.approx.f32 {T1}, {T0};          // exp(-g)
        add.f32 {T1}, {T1}, 0f3F800000;     // 1 + exp(-g)
        div.rn.f32 {T2}, {T3}, {T1};        // 1 / denom  ({T3} holds 1.0)
        mul.f32 {T4}, {G}, {T2};            // silu(g)
        mul.f32 {OUT}, {T4}, {U};           // silu(g) * u
"#;

/// Build one GLU-fused `.visible .entry`. `warp_split` selects the J=128
/// aspect (warps 0-3 = gate, 4-7 = up, register budget identical to the
/// unfused J=128; the writeback exchanges the gate accumulators through
/// the 2 KiB smem tile). Otherwise (J=64) every thread accumulates both
/// matrices (64 f32 accs/thread, the unfused-J=128 budget).
///
/// Register conventions are inherited from `build_entry`'s templates
/// (STAGE_W/STAGE_A/stage_ds/WDM_LOAD/WDM_BODY/JT_BODY): %rd0 weights,
/// %rd1/%rd2 activations, %rd3 out, %r1 k_blocks, %r2 n, %r4 n_base,
/// %r5 tid, %r6 m, %r47 splits, %rd31 the grid.z partial offset. GLU adds:
/// %rd14 up weights, %rd15 gate partials, %rd16 up partials, %f34-%f37 the
/// up ax/ay (j64), %r74-%r77 the up A-fragments (j64), %p20/%r250/%r251/
/// %rd20/%rd21 the warp-half selects (j128).
fn build_glu_entry(entry: &str, j: usize, warp_split: bool) -> String {
    let (smem_bytes, buf_a_ds) = glu_geometry(j);
    let exch_off = smem_bytes - GLU_EXCHANGE;
    let jt_count = j / 8;
    let acc_count = j / 2; // per matrix
    let acc_gate = 40; // f40.. f(40+acc_count-1)
    let acc_up = 40 + acc_count;

    // ---- staging: BOTH weight regions + ONE activation set -------------
    // Label suffixes uniquify the two STAGE_W copies within one entry.
    let stage_w_gate = STAGE_W
        .replace("BUF_W_QS", &GLU_BUF_W_QS_G.to_string())
        .replace("STAGE_W_", "STAGE_WG_");
    let stage_w_up = STAGE_W
        .replace("%rd0", "%rd14")
        .replace("BUF_W_QS", &GLU_BUF_W_QS_U.to_string())
        .replace("STAGE_W_", "STAGE_WU_");
    let stage_a = STAGE_A
        .replace("AQITER", &format!("{}", j / 4))
        .replace("BUF_A_QS", &GLU_BUF_A_QS.to_string())
        .to_string();

    // ---- w_dm computation (f16 scale pre-extraction) --------------------
    // j64: run for BOTH matrices (sequential, register reuse safe).
    // j128 warp-split: ONE run, on this thread's matrix (bases selected).
    let (wdm_gate, wdm_up) = if warp_split {
        let load = WDM_LOAD.replace("%rd0", "%rd20");
        let body = WDM_BODY
            .replace("BUF_W_DM", "%r250")
            .to_string();
        (format!("{load}{body}"), String::new())
    } else {
        let gate = format!(
            "{WDM_LOAD}{}",
            WDM_BODY
                .replace("BUF_W_DM", &GLU_BUF_W_DM_G.to_string())
                .replace("WDM_", "WDMG_")
        );
        let up = format!(
            "{}{}",
            WDM_LOAD.replace("%rd0", "%rd14"),
            WDM_BODY
                .replace("BUF_W_DM", &GLU_BUF_W_DM_U.to_string())
                .replace("WDM_", "WDMU_")
        );
        (gate, up)
    };

    // ---- G_LOOP compute section -----------------------------------------
    let g_setup = r#"
    mov.u32 %r29, 0;                       // buffer base (dyn smem)
    shl.b32 %r60, %r8, 2;                  // goff = tid4*4
    mov.u32 %r25, 0;                       // g
G_LOOP:
    setp.ge.u32 %p16, %r25, 8;
    @%p16 bra G_DONE;

    // A fragments: raw weight words, nibble planes unpacked here.
    shr.u32 %r26, %r25, 1;                 // j = g>>1
    shl.b32 %r27, %r26, 5;                 // j*32 bytes
    add.u32 %r233, %r29, %r11;             // buf + neuron_rel*144
    add.u32 %r233, %r233, %r27;
    add.u32 %r233, %r233, %r239;           // + tid4*4
"#;
    let (a_frags, plane, dm_loads, jt_bodies) = if warp_split {
        let a_frags = r#"
    add.u32 %r233, %r233, %r251;           // this thread's matrix region
    ld.shared.b32 %r235, [%r233];
    ld.shared.b32 %r236, [%r233 + 1152];   // neuron+8 row (8*144)
    ld.shared.b32 %r237, [%r233 + 16];
    ld.shared.b32 %r238, [%r233 + 1168];
    and.b32 %r234, %r25, 1;
    setp.eq.u32 %p17, %r234, 0;
    mov.u32 %r99, 0x0F0F0F0F;
    @%p17 bra PLANE_LO;
    shr.u32 %r70, %r235, 4; and.b32 %r70, %r70, %r99;
    shr.u32 %r71, %r236, 4; and.b32 %r71, %r71, %r99;
    shr.u32 %r72, %r237, 4; and.b32 %r72, %r72, %r99;
    shr.u32 %r73, %r238, 4; and.b32 %r73, %r73, %r99;
    bra PLANE_DONE;
PLANE_LO:
    and.b32 %r70, %r235, %r99;
    and.b32 %r71, %r236, %r99;
    and.b32 %r72, %r237, %r99;
    and.b32 %r73, %r238, %r99;
PLANE_DONE:
"#;
        let dm = r#"
    add.u32 %r121, %r29, %r13;             // buf + neuron_rel*36
    shl.b32 %r120, %r25, 2;                // g*4
    add.u32 %r121, %r121, %r120;
    add.u32 %r121, %r121, %r250;           // this thread's w_dm region
    ld.shared.b32 %r122, [%r121];          // (ax_lo, ay_lo) half2
    ld.shared.b32 %r123, [%r121 + 288];    // (ax_hi, ay_hi) (8*36)
    mov.b32 {%h7, %h8}, %r122;
    mov.b32 {%h9, %h14}, %r123;
    cvt.f32.f16 %f30, %h7;                 // ax_lo
    cvt.f32.f16 %f32, %h8;                 // ay_lo
    cvt.f32.f16 %f31, %h9;                 // ax_hi
    cvt.f32.f16 %f33, %h14;                // ay_hi
"#;
        let mut jt = String::new();
        for jt_i in 0..jt_count {
            jt.push_str(
                &JT_BODY
                    .replace("JT2048", &format!("{}", jt_i * 2176))
                    .replace("JT32", &format!("{}", jt_i * 32))
                    .replace("DSGSHIFT", &format!("{}", log2(j * 4)))
                    .replace("{ACC0}", &format!("{}", acc_gate + jt_i * 4))
                    .replace("{ACC1}", &format!("{}", acc_gate + jt_i * 4 + 1))
                    .replace("{ACC2}", &format!("{}", acc_gate + jt_i * 4 + 2))
                    .replace("{ACC3}", &format!("{}", acc_gate + jt_i * 4 + 3)),
            );
        }
        (a_frags.to_string(), String::new(), dm.to_string(), jt)
    } else {
        // j64 double-accumulator: gate + up A-fragments, gate + up dm.
        let a_frags = r#"
    ld.shared.b32 %r235, [%r233];
    ld.shared.b32 %r236, [%r233 + 1152];   // neuron+8 row (8*144)
    ld.shared.b32 %r237, [%r233 + 16];
    ld.shared.b32 %r238, [%r233 + 1168];
    ld.shared.b32 %r245, [%r233 + UWQS];   // up region (+23040)
    ld.shared.b32 %r246, [%r233 + 24192];
    ld.shared.b32 %r247, [%r233 + 23056];
    ld.shared.b32 %r248, [%r233 + 24208];
    and.b32 %r234, %r25, 1;
    setp.eq.u32 %p17, %r234, 0;
    mov.u32 %r99, 0x0F0F0F0F;
    @%p17 bra PLANE_LO;
    shr.u32 %r70, %r235, 4; and.b32 %r70, %r70, %r99;
    shr.u32 %r71, %r236, 4; and.b32 %r71, %r71, %r99;
    shr.u32 %r72, %r237, 4; and.b32 %r72, %r72, %r99;
    shr.u32 %r73, %r238, 4; and.b32 %r73, %r73, %r99;
    shr.u32 %r74, %r245, 4; and.b32 %r74, %r74, %r99;
    shr.u32 %r75, %r246, 4; and.b32 %r75, %r75, %r99;
    shr.u32 %r76, %r247, 4; and.b32 %r76, %r76, %r99;
    shr.u32 %r77, %r248, 4; and.b32 %r77, %r77, %r99;
    bra PLANE_DONE;
PLANE_LO:
    and.b32 %r70, %r235, %r99;
    and.b32 %r71, %r236, %r99;
    and.b32 %r72, %r237, %r99;
    and.b32 %r73, %r238, %r99;
    and.b32 %r74, %r245, %r99;
    and.b32 %r75, %r246, %r99;
    and.b32 %r76, %r247, %r99;
    and.b32 %r77, %r248, %r99;
PLANE_DONE:
"#
        .replace("UWQS", &GLU_BUF_W_QS_U.to_string());
        let dm = r#"
    add.u32 %r121, %r29, %r13;             // buf + neuron_rel*36
    shl.b32 %r120, %r25, 2;                // g*4
    add.u32 %r121, %r121, %r120;
    add.u32 %r121, %r121, GDMG;
    ld.shared.b32 %r122, [%r121];          // (ax_lo, ay_lo) half2
    ld.shared.b32 %r123, [%r121 + 288];    // (ax_hi, ay_hi) (8*36)
    mov.b32 {%h7, %h8}, %r122;
    mov.b32 {%h9, %h14}, %r123;
    cvt.f32.f16 %f30, %h7;                 // ax_lo (gate)
    cvt.f32.f16 %f32, %h8;                 // ay_lo (gate)
    cvt.f32.f16 %f31, %h9;                 // ax_hi (gate)
    cvt.f32.f16 %f33, %h14;                // ay_hi (gate)
    add.u32 %r124, %r121, GDMU;
    ld.shared.b32 %r125, [%r124];          // (ax_lo, ay_lo) half2 (up)
    ld.shared.b32 %r126, [%r124 + 288];
    mov.b32 {%h20, %h21}, %r125;
    mov.b32 {%h22, %h23}, %r126;
    cvt.f32.f16 %f34, %h20;                // ax_lo (up)
    cvt.f32.f16 %f36, %h21;                // ay_lo (up)
    cvt.f32.f16 %f35, %h22;                // ax_hi (up)
    cvt.f32.f16 %f37, %h23;                // ay_hi (up)
"#
        .replace("GDMG", &GLU_BUF_W_DM_G.to_string())
        .replace("GDMU", &(GLU_BUF_W_DM_U - GLU_BUF_W_DM_G).to_string());
        // jt bodies: one per tile, gate mma + up mma on SHARED B/ds.
        let mut jt = String::new();
        for jt_i in 0..jt_count {
            jt.push_str(
                &GLU_JT_BODY
                    .replace("JT2048", &format!("{}", jt_i * 2176))
                    .replace("JT32", &format!("{}", jt_i * 32))
                    .replace("DSGSHIFT", &format!("{}", log2(j * 4)))
                    .replace("{ACCG0}", &format!("{}", acc_gate + jt_i * 4))
                    .replace("{ACCG1}", &format!("{}", acc_gate + jt_i * 4 + 1))
                    .replace("{ACCG2}", &format!("{}", acc_gate + jt_i * 4 + 2))
                    .replace("{ACCG3}", &format!("{}", acc_gate + jt_i * 4 + 3))
                    .replace("{ACCU0}", &format!("{}", acc_up + jt_i * 4))
                    .replace("{ACCU1}", &format!("{}", acc_up + jt_i * 4 + 1))
                    .replace("{ACCU2}", &format!("{}", acc_up + jt_i * 4 + 2))
                    .replace("{ACCU3}", &format!("{}", acc_up + jt_i * 4 + 3)),
            );
        }
        (a_frags, String::new(), dm, jt)
    };

    // ---- accumulators ----------------------------------------------------
    let acc_total = if warp_split { acc_count } else { acc_count * 2 };
    let mut acc_zero = String::new();
    for i in 0..acc_total {
        acc_zero.push_str(&format!("    mov.f32 %f{}, 0f00000000;\n", 40 + i));
    }

    // ---- warp-half selects (j128) ----------------------------------------
    let half_select = if warp_split {
        r#"
    // warp half: warps 0-3 = gate, 4-7 = up. %r250/%r251 select this
    // thread's smem regions, %rd20 its weight pointer, %rd21 its partials
    // pointer (splits > 1).
    setp.ge.u32 %p20, %r7, 4;
    mov.u32 %r250, GDMGS;
    mov.u32 %r251, 0;
    @%p20 mov.u32 %r250, GDMUS;
    @%p20 mov.u32 %r251, UWQSS;
    mov.b64 %rd20, %rd0;
    @%p20 mov.b64 %rd20, %rd14;
    mov.b64 %rd21, %rd15;
    @%p20 mov.b64 %rd21, %rd16;
"#
        .replace("GDMGS", &GLU_BUF_W_DM_G.to_string())
        .replace("GDMUS", &GLU_BUF_W_DM_U.to_string())
        .replace("UWQSS", &GLU_BUF_W_QS_U.to_string())
    } else {
        String::new()
    };

    // ---- writeback ---------------------------------------------------------
    let wb = build_glu_writeback(j, warp_split, acc_gate, acc_up, exch_off);

    format!(
        r#"
// GLU-fused J = {j} ({aspect}): {smem_bytes} bytes dynamic smem.
// Grid (n/128, ceil(m/{j}), splits), block (256,1,1).
.visible .entry {entry}(
    .param .u64 param_gate_w,
    .param .u64 param_up_w,
    .param .u64 param_act_qs,
    .param .u64 param_act_ds,
    .param .u64 param_out,
    .param .u32 param_n,
    .param .u32 param_k_blocks,
    .param .u32 param_m,
    .param .u32 param_splits,
    .param .u64 param_pg,
    .param .u64 param_pu
)
{{
    .reg .u32  %r<340>;
    .reg .u64  %rd<40>;
    .reg .f32  %f<290>;
    .reg .pred %p<36>;
    .reg .b16  %h<28>;

    ld.param.u64 %rd0, [param_gate_w];
    ld.param.u64 %rd14, [param_up_w];
    ld.param.u64 %rd1, [param_act_qs];
    ld.param.u64 %rd2, [param_act_ds];
    ld.param.u64 %rd3, [param_out];
    ld.param.u32 %r2,  [param_n];
    ld.param.u32 %r1,  [param_k_blocks];
    ld.param.u32 %r6,  [param_m];
    ld.param.u32 %r47, [param_splits];
    ld.param.u64 %rd15, [param_pg];
    ld.param.u64 %rd16, [param_pu];

    mov.u32 %r18, dyn_smem;

    // ---- k-split range (grid.z): CTA z owns k-blocks [z*kb/S, (z+1)*kb/S).
    mov.u32 %r42, %ctaid.z;
    mul.lo.u32 %r44, %r42, %r1;
    div.u32 %r45, %r44, %r47;             // kb_lo
    add.u32 %r46, %r42, 1;
    mul.lo.u32 %r46, %r46, %r1;
    div.u32 %r46, %r46, %r47;             // kb_hi
    // partials tile offset (bytes): z * m * n * 4
    mul.lo.u32 %r43, %r6, %r2;            // m*n (u32: <= 128*14336)
    cvt.u64.u32 %rd31, %r42;
    cvt.u64.u32 %rd32, %r43;
    mul.lo.u64 %rd31, %rd31, %rd32;
    shl.b64 %rd31, %rd31, 2;

    // ---- thread decomposition ---------------------------------------------
    mov.u32 %r5, %tid.x;
    and.b32 %r19, %r5, 31;         // lane
    shr.u32 %r7, %r5, 5;           // warp_id w (0..7)
    and.b32 %r8, %r19, 3;          // tid4 = lane & 3
    shr.u32 %r9, %r19, 2;          // gid = lane >> 2 (0..7)

    // n_base = blockIdx.x * 128; token_base = blockIdx.y * J
    mov.u32 %r3, %ctaid.x;
    shl.b32 %r4, %r3, 7;           // n_base
    mov.u32 %r39, %ctaid.y;
    shl.b32 %r40, %r39, {tblog2};          // token_base = blockIdx.y * J

    // per-thread constants:
    shl.b32 %r10, %r7, 4;
    add.u32 %r10, %r10, %r9;       // neuron_rel = w*16 + gid
    mul.lo.u32 %r13, %r10, 36;     // dm word offset (padded stride)
    mul.lo.u32 %r11, %r10, 144;    // w_qs row byte offset (padded)
    shl.b32 %r41, %r8, 1;          // 2*tid4 (writeback col base)
    shl.b32 %r239, %r8, 2;         // tid4*4 (A-fragment word offset)
    add.u32 %r281, %r4, %r10;      // n_base + neuron_rel
{half_select}
    // silu constant
    mov.f32 %f259, 0f3F800000;     // 1.0

    // ---- zero the f32 accumulators ----------------------------------------
{acc_zero}

    // ---- outer loop: k_blocks (this CTA's split range) ---------------------
    mov.u32 %r21, %r45;                   // kb = kb_lo

KB_LOOP:
    setp.ge.u32 %p5, %r21, %r46;
    @%p5 bra KB_DONE;

    // all warps done computing on the buffer before restaging it
    bar.sync 0;

    mov.u32 %r28, 0;                       // single buffer
{stage_w_gate}
{stage_w_up}
{stage_a}
{stage_ds}
    cp.async.commit_group;
{wdm_gate}
{wdm_up}

    cp.async.wait_group 0;
    bar.sync 0;

    // =====================================================================
    // COMPUTE(kb)
    // =====================================================================
{g_setup}
{a_frags}
{plane}
{dm_loads}
    // per-thread a_qs / a_ds row bases (a_qs padded stride 272)
    mul.lo.u32 %r152, %r9, 272;
    add.u32 %r150, %r29, %r152;
    add.u32 %r150, %r150, BUF_A_QS;
    shl.b32 %r153, %r8, 3;                 // 2*tid4*4
    add.u32 %r151, %r29, %r153;
    add.u32 %r151, %r151, BUF_A_DS;

{jt_bodies}

    // next g
    add.u32 %r60, %r60, 32;
    add.u32 %r25, %r25, 1;
    bra G_LOOP;
G_DONE:

    add.u32 %r21, %r21, 1;
    bra KB_LOOP;
KB_DONE:

    // ---- writeback ---------------------------------------------------------
{wb}

    ret;
}}
"#,
        aspect = if warp_split { "warp-split" } else { "double-accumulator" },
        acc_zero = acc_zero,
        stage_w_gate = stage_w_gate,
        stage_w_up = stage_w_up,
        stage_a = stage_a,
        stage_ds = stage_ds(j),
        wdm_gate = wdm_gate,
        wdm_up = wdm_up,
        g_setup = g_setup,
        a_frags = a_frags,
        plane = plane,
        dm_loads = dm_loads,
        jt_bodies = jt_bodies,
        half_select = half_select,
        wb = wb,
        entry = entry,
        tblog2 = log2(j),
        j = j,
        smem_bytes = smem_bytes,
    )
    .replace("BUF_A_QS", &GLU_BUF_A_QS.to_string())
    .replace("BUF_A_DS", &buf_a_ds.to_string())
}

/// One (g, jt) tile of the j64 double-accumulator GLU compute: the B
/// fragment and Q8_1 ds words are loaded ONCE and feed BOTH mmas (the
/// activation-side saving of the fusion); the scale chains and epilogues
/// are the unfused JT_BODY sequences for gate (%f30-%f33, %r70-%r73,
/// {ACCG*}) and up (%f34-%f37, %r74-%r77, {ACCU*}).
const GLU_JT_BODY: &str = r#"
        // B fragment (8 tokens x 32k): col = gid -> token jt*8+gid
        add.u32  %r201, %r150, %r60;
        add.u32  %r201, %r201, JT2048;
        ld.shared.b32 %r202, [%r201];
        ld.shared.b32 %r203, [%r201 + 16];
        // ds pair (tokens 2*tid4, 2*tid4+1 of the tile), group-major
        shl.b32  %r204, %r25, DSGSHIFT;
        add.u32  %r205, %r151, %r204;
        add.u32  %r205, %r205, JT32;
        ld.shared.v2.b32 {%r206, %r207}, [%r205];
        mov.b32 {%h10, %h11}, %r206;        // d8[c0], rowsum[c0]
        mov.b32 {%h12, %h13}, %r207;        // d8[c1], rowsum[c1]
        cvt.f32.f16 %f200, %h10;
        cvt.f32.f16 %f201, %h12;
        cvt.s32.s16 %r208, %h11;
        cvt.rn.f32.s32 %f202, %r208;
        cvt.s32.s16 %r209, %h13;
        cvt.rn.f32.s32 %f203, %r209;
        // shared min-terms (matrix-independent)
        mul.f32 %f214, %f200, %f202;        // tb[c0] = d8_c0 * rs_c0
        mul.f32 %f215, %f201, %f203;        // tb[c1]
        // gate scale products
        mul.f32 %f210, %f30, %f200;
        mul.f32 %f211, %f30, %f201;
        mul.f32 %f212, %f31, %f200;
        mul.f32 %f213, %f31, %f201;
        mul.f32 %f216, %f32, %f214;
        mul.f32 %f217, %f32, %f215;
        mul.f32 %f218, %f33, %f214;
        mul.f32 %f219, %f33, %f215;
        // up scale products
        mul.f32 %f230, %f34, %f200;
        mul.f32 %f231, %f34, %f201;
        mul.f32 %f232, %f35, %f200;
        mul.f32 %f233, %f35, %f201;
        mul.f32 %f236, %f36, %f214;
        mul.f32 %f237, %f36, %f215;
        mul.f32 %f238, %f37, %f214;
        mul.f32 %f239, %f37, %f215;
        // gate MMA
        mov.u32 %r220, 0; mov.u32 %r221, 0;
        mov.u32 %r222, 0; mov.u32 %r223, 0;
        mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
            {%r220, %r221, %r222, %r223},
            {%r70, %r71, %r72, %r73},
            {%r202, %r203},
            {%r220, %r221, %r222, %r223};
        cvt.rn.f32.s32 %f220, %r220;
        fma.rn.f32 %f{ACCG0}, %f220, %f210, %f{ACCG0};
        add.f32 %f{ACCG0}, %f{ACCG0}, %f216;
        cvt.rn.f32.s32 %f221, %r221;
        fma.rn.f32 %f{ACCG1}, %f221, %f211, %f{ACCG1};
        add.f32 %f{ACCG1}, %f{ACCG1}, %f217;
        cvt.rn.f32.s32 %f222, %r222;
        fma.rn.f32 %f{ACCG2}, %f222, %f212, %f{ACCG2};
        add.f32 %f{ACCG2}, %f{ACCG2}, %f218;
        cvt.rn.f32.s32 %f223, %r223;
        fma.rn.f32 %f{ACCG3}, %f223, %f213, %f{ACCG3};
        add.f32 %f{ACCG3}, %f{ACCG3}, %f219;
        // up MMA (same B fragment)
        mov.u32 %r224, 0; mov.u32 %r225, 0;
        mov.u32 %r226, 0; mov.u32 %r227, 0;
        mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
            {%r224, %r225, %r226, %r227},
            {%r74, %r75, %r76, %r77},
            {%r202, %r203},
            {%r224, %r225, %r226, %r227};
        cvt.rn.f32.s32 %f224, %r224;
        fma.rn.f32 %f{ACCU0}, %f224, %f230, %f{ACCU0};
        add.f32 %f{ACCU0}, %f{ACCU0}, %f236;
        cvt.rn.f32.s32 %f225, %r225;
        fma.rn.f32 %f{ACCU1}, %f225, %f231, %f{ACCU1};
        add.f32 %f{ACCU1}, %f{ACCU1}, %f237;
        cvt.rn.f32.s32 %f226, %r226;
        fma.rn.f32 %f{ACCU2}, %f226, %f232, %f{ACCU2};
        add.f32 %f{ACCU2}, %f{ACCU2}, %f238;
        cvt.rn.f32.s32 %f227, %r227;
        fma.rn.f32 %f{ACCU3}, %f227, %f233, %f{ACCU3};
        add.f32 %f{ACCU3}, %f{ACCU3}, %f239;
"#;

/// Writeback generator for the GLU entries. splits == 1 applies
/// silu(gate)*up at the store (j128: gate accumulators exchanged through
/// the smem tile); splits > 1 stores gate/up partials SEPARATELY (the
/// fused reduce applies the GLU after the fixed-order combine).
fn build_glu_writeback(
    j: usize,
    warp_split: bool,
    acc_gate: usize,
    acc_up: usize,
    exch_off: usize,
) -> String {
    let jt_count = j / 8;
    // token/neuron/addr prologue per (jt, i), writing the byte offset to
    // %rd30; skips to `label_end` when token >= m.
    let addr = |jt: usize, i: usize, label_end: &str| -> String {
        format!(
            "        add.u32 %r300, %r40, {tok};\n        add.u32 %r300, %r300, %r41;\n        setp.ge.u32 %p30, %r300, %r6;\n        @%p30 bra {label_end};\n        add.u32 %r302, %r281, {neur};\n        mad.lo.u32 %r301, %r300, %r2, %r302;\n        shl.b32 %r301, %r301, 2;\n        cvt.u64.u32 %rd30, %r301;\n",
            tok = jt * 8 + (i & 1),
            neur = 8 * (i >> 1),
            label_end = label_end,
        )
    };
    let mut direct = String::new();
    let mut split = String::new();
    if !warp_split {
        // j64: both accumulators in-thread.
        for jt in 0..jt_count {
            for i in 0..4usize {
                let accg = acc_gate + jt * 4 + i;
                let accu = acc_up + jt * 4 + i;
                let end = format!("GLU_WB_D_{jt}_{i}");
                direct.push_str(&addr(jt, i, &end));
                direct.push_str(
                    &GLU_SILU
                        .replace("{G}", &format!("%f{accg}"))
                        .replace("{U}", &format!("%f{accu}"))
                        .replace("{OUT}", "%f264")
                        .replace("{T0}", "%f260")
                        .replace("{T1}", "%f261")
                        .replace("{T2}", "%f262")
                        .replace("{T3}", "%f259")
                        .replace("{T4}", "%f263"),
                );
                direct.push_str(&format!(
                    "        add.u64 %rd30, %rd30, %rd3;\n        st.global.f32 [%rd30], %f264;\n{end}:\n"
                ));
                // split path
                let end2 = format!("GLU_WB_S_{jt}_{i}");
                split.push_str(&addr(jt, i, &end2));
                split.push_str(&format!(
                    "        add.u64 %rd33, %rd30, %rd31;\n        add.u64 %rd33, %rd33, %rd15;\n        st.global.f32 [%rd33], %f{accg};\n        add.u64 %rd34, %rd30, %rd31;\n        add.u64 %rd34, %rd34, %rd16;\n        st.global.f32 [%rd34], %f{accu};\n{end2}:\n"
                ));
            }
        }
    } else {
        // j128 warp-split. Exchange slot base (bytes): dyn_smem + exch_off
        // + (((w&3)*32 + lane)*4 + i)*4. Gate half stores, bar, up half
        // reads + silu + store, bar (both bars UNCONDITIONAL -- the token
        // skips branch only across the predicated loads, never a bar).
        direct.push_str(&format!(
            "    and.u32 %r310, %r7, 3;\n    shl.b32 %r311, %r310, 7;\n    shl.b32 %r312, %r19, 2;\n    add.u32 %r313, %r311, %r312;\n    shl.b32 %r313, %r313, 2;\n    add.u32 %r313, %r313, %r18;\n    add.u32 %r313, %r313, {exch_off};\n"
        ));
        for jt in 0..jt_count {
            for i in 0..4usize {
                let acc = acc_gate + jt * 4 + i;
                direct.push_str(&format!(
                    "    @!%p20 st.shared.f32 [%r313 + {i4}], %f{acc};\n",
                    i4 = i * 4
                ));
            }
            direct.push_str("    bar.sync 0;\n");
            for i in 0..4usize {
                let acc = acc_gate + jt * 4 + i;
                let end = format!("GLU_XW_{jt}_{i}");
                direct.push_str(&format!("    @!%p20 bra {end};\n"));
                direct.push_str(&addr(jt, i, &end));
                direct.push_str(&format!(
                    "    add.u64 %rd30, %rd30, %rd3;\n    ld.shared.f32 %f270, [%r313 + {i4}];\n",
                    i4 = i * 4
                ));
                direct.push_str(
                    &GLU_SILU
                        .replace("{G}", "%f270")
                        .replace("{U}", &format!("%f{acc}"))
                        .replace("{OUT}", "%f275")
                        .replace("{T0}", "%f271")
                        .replace("{T1}", "%f272")
                        .replace("{T2}", "%f273")
                        .replace("{T3}", "%f259")
                        .replace("{T4}", "%f274"),
                );
                direct.push_str(&format!(
                    "    st.global.f32 [%rd30], %f275;\n{end}:\n"
                ));
            }
            direct.push_str("    bar.sync 0;\n");
        }
        // split path: each half stores its own partials buffer.
        for jt in 0..jt_count {
            for i in 0..4usize {
                let acc = acc_gate + jt * 4 + i;
                let end = format!("GLU_WP_{jt}_{i}");
                split.push_str(&addr(jt, i, &end));
                split.push_str(&format!(
                    "    add.u64 %rd35, %rd30, %rd31;\n    add.u64 %rd35, %rd35, %rd21;\n    st.global.f32 [%rd35], %f{acc};\n{end}:\n"
                ));
            }
        }
    }
    format!(
        r#"    setp.ne.u32 %p31, %r47, 1;
    @%p31 bra GLU_WB_SPLIT;
{direct}
    bra GLU_WB_DONE;
GLU_WB_SPLIT:
{split}
GLU_WB_DONE:
"#
    )
}

/// Fused split combine: out[i] = silu(sum_s pg[s][i]) * sum_s pu[s][i],
/// s ascending (the unfused reduce order), silu in the cutile op class.
/// Grid (ceil(total/256),1,1), block (256,1,1).
const GLU_REDUCE: &str = r#"
.visible .entry q4k_mmq_glu_split_reduce(
    .param .u64 param_out,
    .param .u64 param_pg,
    .param .u64 param_pu,
    .param .u32 param_total,
    .param .u32 param_splits
)
{
    .reg .u32  %r<12>;
    .reg .u64  %rd<14>;
    .reg .f32  %f<8>;
    .reg .pred %p<4>;

    ld.param.u64 %rd0, [param_out];
    ld.param.u64 %rd1, [param_pg];
    ld.param.u64 %rd2, [param_pu];
    ld.param.u32 %r2,  [param_total];
    ld.param.u32 %r3,  [param_splits];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %tid.x;
    mad.lo.u32 %r6, %r4, 256, %r5;
    setp.ge.u32 %p1, %r6, %r2;
    @%p1 bra RED_DONE;

    cvt.u64.u32 %rd3, %r6;
    shl.b64 %rd3, %rd3, 2;

    mov.u32 %r8, 0;
    mov.f32 %f0, 0f00000000;
    mov.f32 %f1, 0f00000000;
RED_LOOP:
    setp.ge.u32 %p2, %r8, %r3;
    @%p2 bra RED_FIN;
    mul.wide.u32 %rd4, %r8, %r2;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd5, %rd5, %rd3;
    ld.global.f32 %f2, [%rd5];
    add.f32 %f0, %f0, %f2;
    add.u64 %rd6, %rd2, %rd4;
    add.u64 %rd6, %rd6, %rd3;
    ld.global.f32 %f3, [%rd6];
    add.f32 %f1, %f1, %f3;
    add.u32 %r8, %r8, 1;
    bra RED_LOOP;
RED_FIN:
    mul.f32 %f4, %f0, 0fBFB8AA3B;         // -g * log2(e)
    ex2.approx.f32 %f5, %f4;              // exp(-g)
    add.f32 %f5, %f5, 0f3F800000;         // 1 + exp(-g)
    mov.f32 %f6, 0f3F800000;
    div.rn.f32 %f6, %f6, %f5;             // 1 / denom
    mul.f32 %f4, %f0, %f6;                // silu(g)
    mul.f32 %f4, %f4, %f1;                // silu(g) * u
    add.u64 %rd7, %rd0, %rd3;
    st.global.f32 [%rd7], %f4;
RED_DONE:
    ret;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ptx_generates() {
        let p = ptx();
        if let Ok(path) = std::env::var("TEMPURA_DUMP_PTX") {
            std::fs::write(&path, p).unwrap();
        }
        assert!(p.contains(".visible .entry q4k_mmq_batch_sm120"));
        // J variants + split-reduce entry in the same module
        assert!(p.contains(".visible .entry q4k_mmq_batch_sm120_j64"));
        assert!(p.contains(".visible .entry q4k_mmq_batch_sm120_j128"));
        assert!(p.contains(".visible .entry q4k_mmq_split_reduce"));
        assert!(p.contains(".visible .entry q4k_mmq_batch_sm120_ffma_j128"));
        assert!(p.contains(".visible .entry q4k_mmq_batch_sm120_h2_j128"));
        assert!(p.contains(".extern .shared .align 16 .b8 dyn_smem[]"));
        // GLU-fused entries + reduce (2026-11-30)
        assert!(p.contains(".visible .entry q4k_mmq_glu_batch_sm120_j64"));
        assert!(p.contains(".visible .entry q4k_mmq_glu_batch_sm120_j128"));
        assert!(p.contains(".visible .entry q4k_mmq_glu_split_reduce"));
        // jt bodies per entry: 4 (J=32 default/ffma/h2) + 8 (J=64)
        // + 16 (J=128 scalar/ffma/h2) + GLU: j64 = 8 tiles x 2 mmas,
        // j128 = 16 tiles x 1 mma (warp-split: one matrix per thread)
        assert_eq!(p.matches("mma.sync.aligned.m16n8k32").count(), 68 + 16 + 16);
        // writebacks: 16*3 + 32 + 64*3 + 1 (reduce)
        //   + GLU j64: 32 direct + 64 split (gate+up partial stores)
        //   + GLU j128: 64 direct (up half) + 64 split
        //   + GLU reduce: 1
        assert_eq!(p.matches("st.global.f32").count(), 273 + 96 + 128 + 1);
        // single-buffered staging per entry: 3 textual cp.async sites each
        // (GLU: 4 -- the second weight region)
        assert_eq!(p.matches("cp.async.ca.shared.global").count(), 21 + 4 + 4);
        assert_eq!(p.matches("cp.async.commit_group").count(), 7 + 2);
        // GLU silu: one div.rn per direct writeback element + the reduce
        assert_eq!(p.matches("div.rn.f32").count(), 32 + 64 + 1);
        assert!(p.contains(".visible .entry q4k_mmq_glu_batch_sm120_j128"));
        // GLU j64 geometry: 67584 bytes (65536 + 2048 exchange)
        assert!(p.contains("// GLU-fused J = 64 (double-accumulator): 67584 bytes dynamic smem"));
        assert!(p.contains("// GLU-fused J = 128 (warp-split): 87040 bytes dynamic smem"));
        // per-J staging iteration counts (J/4 a_qs words per thread)
        assert!(p.contains("setp.ge.u32 %p13, %r95, 8;"));
        assert!(p.contains("setp.ge.u32 %p13, %r95, 16;"));
        assert!(p.contains("setp.ge.u32 %p13, %r95, 32;"));
    }

    #[test]
    fn glu_geometry_matches() {
        // j64: 46080 weights + 64*272 a_qs + 64*4 a_ds + 2048 exchange
        assert_eq!(glu_geometry(64), (67584, 63488));
        // j128: 46080 + 128*272 + 128*4 + 2048
        assert_eq!(glu_geometry(128), (87040, 80896));
        assert_eq!(glu_dynamic_smem(128), 87040);
    }

    #[test]
    fn ptx_variants_generate() {
        // ffma: same shape, regrouped epilogue (fma count 8 per jt body)
        let p = ptx_ffma();
        assert!(p.contains(".visible .entry q4k_mmq_batch_sm120_ffma"));
        assert!(p.contains(".visible .entry q4k_mmq_split_reduce"));
        // 8 fmas per jt body in the ffma entries; module-wide: default 16
        // + ffma 32 + h2 16 + j64 32 + j128 64 + ffma_j128 128 + h2_j128 64
        assert_eq!(p.matches("fma.rn.f32").count(), 352 + 64 + 64);
        // h2: packed pos products, two per jt body
        let p = ptx_h2();
        assert!(p.contains(".visible .entry q4k_mmq_batch_sm120_h2"));
        // h2 entries: 2 packed muls per jt body (4 jt at J=32, 16 at J=128)
        assert_eq!(p.matches("mul.f16x2").count(), 40);
        assert!(p.contains("mov.b32 %br5, {%h7, %h7}"));
    }

    #[test]
    fn geometry_matches() {
        assert_eq!(geometry(32), (32768, 23040, 31744));
        assert_eq!(geometry(64).0, 42496);
        assert_eq!(geometry(128).0, 61952);
        assert_eq!(dynamic_smem(128), 61952);
    }
}
