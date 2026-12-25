//! aarch64 NEON + dotprod (SDOT) kernels for the vec_dot.rs registry formats
//! that dispatch through the arch-neutral scalar match (issue #47, round 3).
//!
//! Scope: the IQ family (iq2_xxs/xs/s, iq3_xxs/s, iq1_s/m, iq4_nl/xs) plus
//! TQ1_0/TQ2_0 and mxfp4/nvfp4 -- the formats `vec_dot_best` (mul_mat.rs)
//! falls through to `vec_dot::vec_dot`'s scalar registry on every host.
//! Round 1-2 (`quants_llama_neon.rs`) ported the arch/arm/quants.c kernels
//! serving the quants_llama.rs alias surface; this module is the same
//! translation discipline applied to the registry surface, one kernel per
//! gated commit.
//!
//! Translation source: llama.cpp ggml-cpu/arch/arm/quants.c @ 279ba5e9 (the
//! pinned tests-ggml oracle commit), `#if defined(__ARM_NEON)` branches.
//! Correctness ground truth: the scalar registry in `vec_dot.rs` (itself
//! C-vector-crossval-gated ulps=0 vs ggml's scalar generics for the dot
//! vectors that exist). The SDOT accumulations are exact integer arithmetic;
//! where the f32 reassociation order differs from the scalar (pair vs
//! per-block accumulators, integer vs f32 sub-block scaling) the tests use a
//! tight relative tolerance with the measured band documented per family
//! (the round-2 discipline: a real decode bug is percent-level).

use super::blocks::*;
use super::helpers::f16_to_f32;

// -- ggml_vec_dot_iq4_nl_q8_0 -- arch/arm/quants.c @ 279ba5e9 --

/// NEON + dotprod kernel. Translated from llama.cpp
/// ggml-cpu/arch/arm/quants.c, `#if defined __ARM_NEON` branch of
/// ggml_vec_dot_iq4_nl_q8_0: block PAIRS through the kvalues_iq4nl LUT
/// (vqtbl1q_s8) with a double vdotq_s32 per block, one f32 sumf term per
/// pair; the odd tail block runs the scalar loop (the C's own tail).
#[target_feature(enable = "neon,dotprod")]
unsafe fn vec_dot_iq4_nl_q8_0_neon(n: usize, x: &[BlockIQ4NL], y: &[BlockQ8_0]) -> f32 {
    use super::iq_tables::KVALUES_IQ4NL;
    use std::arch::aarch64::*;
    const QK: usize = 32;
    let nb = n / QK;

    let values = vld1q_s8(KVALUES_IQ4NL.as_ptr());
    let m4b = vdupq_n_u8(0x0f);
    let zero = vdupq_n_s32(0);

    let mut sumf = 0.0f32;
    let mut ib = 0usize;
    while ib + 1 < nb {
        let q4bits0 = vld1q_u8(x[ib].qs.as_ptr());
        let q4bits1 = vld1q_u8(x[ib + 1].qs.as_ptr());
        let q8_0a = vld1q_s8(y[ib].qs.as_ptr());
        let q8_0b = vld1q_s8(y[ib].qs.as_ptr().add(16));
        let q8_1a = vld1q_s8(y[ib + 1].qs.as_ptr());
        let q8_1b = vld1q_s8(y[ib + 1].qs.as_ptr().add(16));

        let q4b0 = vqtbl1q_s8(values, vandq_u8(q4bits0, m4b));
        let q4b1 = vqtbl1q_s8(values, vshrq_n_u8(q4bits0, 4));
        let q4b2 = vqtbl1q_s8(values, vandq_u8(q4bits1, m4b));
        let q4b3 = vqtbl1q_s8(values, vshrq_n_u8(q4bits1, 4));

        let prod1 = vdotq_s32(vdotq_s32(zero, q4b0, q8_0a), q4b1, q8_0b);
        let prod2 = vdotq_s32(vdotq_s32(zero, q4b2, q8_1a), q4b3, q8_1b);

        sumf += f16_to_f32(x[ib].d) * f16_to_f32(y[ib].d) * vaddvq_s32(prod1) as f32
            + f16_to_f32(x[ib + 1].d) * f16_to_f32(y[ib + 1].d) * vaddvq_s32(prod2) as f32;

        ib += 2;
    }
    // odd tail block: the C's scalar loop, op order identical to the
    // registry scalar (bit-exact on the tail contribution).
    while ib < nb {
        let d = f16_to_f32(x[ib].d) * f16_to_f32(y[ib].d);
        let mut sumi1 = 0i32;
        let mut sumi2 = 0i32;
        for j in 0..QK / 2 {
            sumi1 += y[ib].qs[j] as i32 * KVALUES_IQ4NL[(x[ib].qs[j] & 0xF) as usize] as i32;
            sumi2 +=
                y[ib].qs[j + QK / 2] as i32 * KVALUES_IQ4NL[(x[ib].qs[j] >> 4) as usize] as i32;
        }
        sumf += d * (sumi1 + sumi2) as f32;
        ib += 1;
    }
    sumf
}

/// Arch entry point: runtime dotprod detection, scalar-registry fallback.
pub fn vec_dot_iq4_nl_q8_0_best(n: usize, x: &[BlockIQ4NL], y: &[BlockQ8_0]) -> f32 {
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        unsafe { vec_dot_iq4_nl_q8_0_neon(n, x, y) }
    } else {
        super::vec_dot::vec_dot_iq4_nl_q8_0(n, x, y)
    }
}

// -- ggml_vec_dot_iq4_xs_q8_K -- arch/arm/quants.c @ 279ba5e9 --

/// NEON + dotprod kernel. Translated from llama.cpp
/// ggml-cpu/arch/arm/quants.c, `#if defined __ARM_NEON` branch of
/// ggml_vec_dot_iq4_xs_q8_K: per 64-element sub-block pair a double
/// vdotq_s32 through the kvalues_iq4nl LUT, the 6-bit scales applied as
/// INTEGER multipliers (`sumi += vaddvq(prod) * (ls - 32)`, exact) with one
/// f32 epilogue per block -- the scalar registry instead folds (ls-32) into
/// an f32 scale per 32-element sub-block, a per-sub-block rounding the NEON
/// form does not take.
#[target_feature(enable = "neon,dotprod")]
unsafe fn vec_dot_iq4_xs_q8_k_neon(n: usize, x: &[BlockIQ4XS], y: &[BlockQ8K]) -> f32 {
    use super::iq_tables::KVALUES_IQ4NL;
    use std::arch::aarch64::*;
    const QK_K: usize = 256;
    let nb = n / QK_K;

    let values = vld1q_s8(KVALUES_IQ4NL.as_ptr());
    let m4b = vdupq_n_u8(0x0f);
    let zero = vdupq_n_s32(0);

    let mut sumf = 0.0f32;
    for ibl in 0..nb {
        let q8 = y[ibl].qs.as_ptr();
        let q4 = x[ibl].qs.as_ptr();
        let mut h: u16 = x[ibl].scales_h;
        let mut sumi1 = 0i32;
        let mut sumi2 = 0i32;
        for ib in 0..QK_K / 64 {
            let q4bits0 = vld1q_u8(q4.add(ib * 32));
            let q4bits1 = vld1q_u8(q4.add(ib * 32 + 16));
            let q8b0 = vld1q_s8(q8.add(ib * 64));
            let q8b1 = vld1q_s8(q8.add(ib * 64 + 16));
            let q8b2 = vld1q_s8(q8.add(ib * 64 + 32));
            let q8b3 = vld1q_s8(q8.add(ib * 64 + 48));

            let q4b0 = vqtbl1q_s8(values, vandq_u8(q4bits0, m4b));
            let q4b1 = vqtbl1q_s8(values, vshrq_n_u8(q4bits0, 4));
            let q4b2 = vqtbl1q_s8(values, vandq_u8(q4bits1, m4b));
            let q4b3 = vqtbl1q_s8(values, vshrq_n_u8(q4bits1, 4));

            let prod1 = vdotq_s32(vdotq_s32(zero, q4b0, q8b0), q4b1, q8b1);
            let prod2 = vdotq_s32(vdotq_s32(zero, q4b2, q8b2), q4b3, q8b3);

            let ls1 = ((x[ibl].scales_l[ib] & 0xf) as i32 | ((h << 4) & 0x30) as i32) - 32;
            let ls2 = (((x[ibl].scales_l[ib] >> 4) as i32) | ((h << 2) & 0x30) as i32) - 32;
            h >>= 4;
            sumi1 += vaddvq_s32(prod1) * ls1;
            sumi2 += vaddvq_s32(prod2) * ls2;
        }
        sumf += f16_to_f32(x[ibl].d) * y[ibl].d * (sumi1 + sumi2) as f32;
    }
    sumf
}

/// Arch entry point: runtime dotprod detection, scalar-registry fallback.
pub fn vec_dot_iq4_xs_q8_k_best(n: usize, x: &[BlockIQ4XS], y: &[BlockQ8K]) -> f32 {
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        unsafe { vec_dot_iq4_xs_q8_k_neon(n, x, y) }
    } else {
        super::vec_dot::vec_dot_iq4_xs_q8_k(n, x, y)
    }
}

// -- ggml_vec_dot_iq2_xxs_q8_K -- arch/arm/quants.c @ 279ba5e9 --

// keven_signs_q2xs as 128 u64 words (the C reads its int8_t[1024] table
// through a `const uint64_t *`): 8 sign bytes per 7-bit sign pattern, LE.
// Byte-identical to the arch/x86/quants.c copy at the pinned commit and to
// quants_llama_avx.rs's KEVEN_SIGNS_Q2XS; shared by the iq2_xxs/iq2_xs/
// iq3_xxs NEON branches.
#[rustfmt::skip]
static KEVEN_SIGNS_Q2XS: [u64; 128] = [
0x0101010101010101u64, 0xFF010101010101FFu64, 0xFF0101010101FF01u64, 0x010101010101FFFFu64,
    0xFF01010101FF0101u64, 0x0101010101FF01FFu64, 0x0101010101FFFF01u64, 0xFF01010101FFFFFFu64,
    0xFF010101FF010101u64, 0x01010101FF0101FFu64, 0x01010101FF01FF01u64, 0xFF010101FF01FFFFu64,
    0x01010101FFFF0101u64, 0xFF010101FFFF01FFu64, 0xFF010101FFFFFF01u64, 0x01010101FFFFFFFFu64,
    0xFF0101FF01010101u64, 0x010101FF010101FFu64, 0x010101FF0101FF01u64, 0xFF0101FF0101FFFFu64,
    0x010101FF01FF0101u64, 0xFF0101FF01FF01FFu64, 0xFF0101FF01FFFF01u64, 0x010101FF01FFFFFFu64,
    0x010101FFFF010101u64, 0xFF0101FFFF0101FFu64, 0xFF0101FFFF01FF01u64, 0x010101FFFF01FFFFu64,
    0xFF0101FFFFFF0101u64, 0x010101FFFFFF01FFu64, 0x010101FFFFFFFF01u64, 0xFF0101FFFFFFFFFFu64,
    0xFF01FF0101010101u64, 0x0101FF01010101FFu64, 0x0101FF010101FF01u64, 0xFF01FF010101FFFFu64,
    0x0101FF0101FF0101u64, 0xFF01FF0101FF01FFu64, 0xFF01FF0101FFFF01u64, 0x0101FF0101FFFFFFu64,
    0x0101FF01FF010101u64, 0xFF01FF01FF0101FFu64, 0xFF01FF01FF01FF01u64, 0x0101FF01FF01FFFFu64,
    0xFF01FF01FFFF0101u64, 0x0101FF01FFFF01FFu64, 0x0101FF01FFFFFF01u64, 0xFF01FF01FFFFFFFFu64,
    0x0101FFFF01010101u64, 0xFF01FFFF010101FFu64, 0xFF01FFFF0101FF01u64, 0x0101FFFF0101FFFFu64,
    0xFF01FFFF01FF0101u64, 0x0101FFFF01FF01FFu64, 0x0101FFFF01FFFF01u64, 0xFF01FFFF01FFFFFFu64,
    0xFF01FFFFFF010101u64, 0x0101FFFFFF0101FFu64, 0x0101FFFFFF01FF01u64, 0xFF01FFFFFF01FFFFu64,
    0x0101FFFFFFFF0101u64, 0xFF01FFFFFFFF01FFu64, 0xFF01FFFFFFFFFF01u64, 0x0101FFFFFFFFFFFFu64,
    0xFFFF010101010101u64, 0x01FF0101010101FFu64, 0x01FF01010101FF01u64, 0xFFFF01010101FFFFu64,
    0x01FF010101FF0101u64, 0xFFFF010101FF01FFu64, 0xFFFF010101FFFF01u64, 0x01FF010101FFFFFFu64,
    0x01FF0101FF010101u64, 0xFFFF0101FF0101FFu64, 0xFFFF0101FF01FF01u64, 0x01FF0101FF01FFFFu64,
    0xFFFF0101FFFF0101u64, 0x01FF0101FFFF01FFu64, 0x01FF0101FFFFFF01u64, 0xFFFF0101FFFFFFFFu64,
    0x01FF01FF01010101u64, 0xFFFF01FF010101FFu64, 0xFFFF01FF0101FF01u64, 0x01FF01FF0101FFFFu64,
    0xFFFF01FF01FF0101u64, 0x01FF01FF01FF01FFu64, 0x01FF01FF01FFFF01u64, 0xFFFF01FF01FFFFFFu64,
    0xFFFF01FFFF010101u64, 0x01FF01FFFF0101FFu64, 0x01FF01FFFF01FF01u64, 0xFFFF01FFFF01FFFFu64,
    0x01FF01FFFFFF0101u64, 0xFFFF01FFFFFF01FFu64, 0xFFFF01FFFFFFFF01u64, 0x01FF01FFFFFFFFFFu64,
    0x01FFFF0101010101u64, 0xFFFFFF01010101FFu64, 0xFFFFFF010101FF01u64, 0x01FFFF010101FFFFu64,
    0xFFFFFF0101FF0101u64, 0x01FFFF0101FF01FFu64, 0x01FFFF0101FFFF01u64, 0xFFFFFF0101FFFFFFu64,
    0xFFFFFF01FF010101u64, 0x01FFFF01FF0101FFu64, 0x01FFFF01FF01FF01u64, 0xFFFFFF01FF01FFFFu64,
    0x01FFFF01FFFF0101u64, 0xFFFFFF01FFFF01FFu64, 0xFFFFFF01FFFFFF01u64, 0x01FFFF01FFFFFFFFu64,
    0xFFFFFFFF01010101u64, 0x01FFFFFF010101FFu64, 0x01FFFFFF0101FF01u64, 0xFFFFFFFF0101FFFFu64,
    0x01FFFFFF01FF0101u64, 0xFFFFFFFF01FF01FFu64, 0xFFFFFFFF01FFFF01u64, 0x01FFFFFF01FFFFFFu64,
    0x01FFFFFFFF010101u64, 0xFFFFFFFFFF0101FFu64, 0xFFFFFFFFFF01FF01u64, 0x01FFFFFFFF01FFFFu64,
    0xFFFFFFFFFFFF0101u64, 0x01FFFFFFFFFF01FFu64, 0x01FFFFFFFFFFFF01u64, 0xFFFFFFFFFFFFFFFFu64,
];

/// NEON + dotprod kernel. Translated from llama.cpp
/// ggml-cpu/arch/arm/quants.c, `#if defined(__ARM_NEON)` branch of
/// ggml_vec_dot_iq2_xxs_q8_K: per PAIR of 32-element groups the grid bytes
/// (iq2xxs_grid) are sign-multiplied by the keven bytes and consumed by a
/// double vdotq_s32; the 4-bit scale rides a per-group f32 accumulator
/// (`sumf1 += vaddvq(p1) * (0.5f + (aux32[1] >> 28))` -- the C folds the
/// generic's odd-integer ls into the f32 scale, making the final 0.25x the
/// scalar's 0.125x class), one f32 epilogue per block.
#[target_feature(enable = "neon,dotprod")]
unsafe fn vec_dot_iq2_xxs_q8_k_neon(n: usize, x: &[BlockIQ2XXS], y: &[BlockQ8K]) -> f32 {
    use super::iq_tables::IQ2XXS_GRID;
    use std::arch::aarch64::*;
    const QK_K: usize = 256;
    let nb = n / QK_K;

    let grid = IQ2XXS_GRID.as_ptr();
    let signs = KEVEN_SIGNS_Q2XS.as_ptr();
    let zero = vdupq_n_s32(0);

    let mut sumf = 0.0f32;
    for i in 0..nb {
        let d = f16_to_f32(x[i].d) * y[i].d;
        let q2 = x[i].qs.as_ptr();
        let q8 = y[i].qs.as_ptr();
        let mut sumf1 = 0.0f32;
        let mut sumf2 = 0.0f32;
        let mut ib32 = 0usize;
        while ib32 < QK_K / 32 {
            // memcpy(aux32, q2, 4*sizeof(uint32_t)) -- 16 bytes = 2 groups
            let mut aux32 = [0u32; 4];
            std::ptr::copy_nonoverlapping(
                q2.add(ib32 * 4) as *const u8,
                aux32.as_mut_ptr() as *mut u8,
                16,
            );
            let a0 = aux32[0];
            let a1 = aux32[1];
            let a2 = aux32[2];
            let a3 = aux32[3];

            let q8b0 = vld1q_s8(q8.add(ib32 * 32));
            let q8b1 = vld1q_s8(q8.add(ib32 * 32 + 16));
            let q8b2 = vld1q_s8(q8.add(ib32 * 32 + 32));
            let q8b3 = vld1q_s8(q8.add(ib32 * 32 + 48));

            // grid bytes: the C's aux8[0..4] (word 0) and aux8[8..12] (word 2)
            let q2u0 = vcombine_s8(
                vld1_s8(grid.add((a0 & 0xff) as usize) as *const i8),
                vld1_s8(grid.add(((a0 >> 8) & 0xff) as usize) as *const i8),
            );
            let q2u1 = vcombine_s8(
                vld1_s8(grid.add(((a0 >> 16) & 0xff) as usize) as *const i8),
                vld1_s8(grid.add(((a0 >> 24) & 0xff) as usize) as *const i8),
            );
            let q2u2 = vcombine_s8(
                vld1_s8(grid.add((a2 & 0xff) as usize) as *const i8),
                vld1_s8(grid.add(((a2 >> 8) & 0xff) as usize) as *const i8),
            );
            let q2u3 = vcombine_s8(
                vld1_s8(grid.add(((a2 >> 16) & 0xff) as usize) as *const i8),
                vld1_s8(grid.add(((a2 >> 24) & 0xff) as usize) as *const i8),
            );

            let q2s0 = vcombine_s8(
                vld1_s8(signs.add((a1 & 127) as usize) as *const i8),
                vld1_s8(signs.add(((a1 >> 7) & 127) as usize) as *const i8),
            );
            let q2s1 = vcombine_s8(
                vld1_s8(signs.add(((a1 >> 14) & 127) as usize) as *const i8),
                vld1_s8(signs.add(((a1 >> 21) & 127) as usize) as *const i8),
            );
            let q2s2 = vcombine_s8(
                vld1_s8(signs.add((a3 & 127) as usize) as *const i8),
                vld1_s8(signs.add(((a3 >> 7) & 127) as usize) as *const i8),
            );
            let q2s3 = vcombine_s8(
                vld1_s8(signs.add(((a3 >> 14) & 127) as usize) as *const i8),
                vld1_s8(signs.add(((a3 >> 21) & 127) as usize) as *const i8),
            );

            let q2u0 = vmulq_s8(q2u0, q2s0);
            let q2u1 = vmulq_s8(q2u1, q2s1);
            let q2u2 = vmulq_s8(q2u2, q2s2);
            let q2u3 = vmulq_s8(q2u3, q2s3);

            let p1 = vdotq_s32(vdotq_s32(zero, q2u0, q8b0), q2u1, q8b1);
            let p2 = vdotq_s32(vdotq_s32(zero, q2u2, q8b2), q2u3, q8b3);

            sumf1 += vaddvq_s32(p1) as f32 * (0.5 + (a1 >> 28) as f32);
            sumf2 += vaddvq_s32(p2) as f32 * (0.5 + (a3 >> 28) as f32);
            ib32 += 2;
        }
        sumf += d * (sumf1 + sumf2);
    }
    0.25 * sumf
}

/// Arch entry point: runtime dotprod detection, scalar-registry fallback.
pub fn vec_dot_iq2_xxs_q8_k_best(n: usize, x: &[BlockIQ2XXS], y: &[BlockQ8K]) -> f32 {
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        unsafe { vec_dot_iq2_xxs_q8_k_neon(n, x, y) }
    } else {
        super::vec_dot::vec_dot_iq2_xxs_q8_k(n, x, y)
    }
}

// -- ggml_vec_dot_iq2_xs_q8_K -- arch/arm/quants.c @ 279ba5e9 --

/// NEON + dotprod kernel. Translated from llama.cpp
/// ggml-cpu/arch/arm/quants.c, `#if defined(__ARM_NEON)` branch of
/// ggml_vec_dot_iq2_xs_q8_K: per 64-element chunk the iq2xs_grid bytes
/// (9-bit index + 7-bit sign pattern per u16) are sign-multiplied by the
/// keven bytes, FOUR single vdotq_s32 products vpaddq-folded per chunk and
/// vmlaq-accumulated against the nibble-expanded per-chunk scales
/// (vzip + (2n+1)) -- an i32 4-lane accumulator per block, one f32
/// epilogue. Bit-exact vs the scalar registry (bounded integer
/// magnitudes, the iq2_xxs class).
#[target_feature(enable = "neon,dotprod")]
unsafe fn vec_dot_iq2_xs_q8_k_neon(n: usize, x: &[BlockIQ2XS], y: &[BlockQ8K]) -> f32 {
    use super::iq_tables::IQ2XS_GRID;
    use std::arch::aarch64::*;
    const QK_K: usize = 256;
    let nb = n / QK_K;

    let grid = IQ2XS_GRID.as_ptr();
    let signs = KEVEN_SIGNS_Q2XS.as_ptr();
    let zero = vdupq_n_s32(0);

    let mut sumf = 0.0f32;
    for i in 0..nb {
        let d = f16_to_f32(x[i].d) * y[i].d;
        let q2 = x[i].qs.as_ptr();
        let q8 = y[i].qs.as_ptr();
        // scales: 8 nibbles -> 16 (2n+1) values in 16-element-chunk order
        // (vzip interleaves lo/hi nibbles; <<1 |1 forms the odd ls)
        let scales8 = vld1_u8(x[i].scales.as_ptr());
        let scales_l = vand_u8(scales8, vdup_n_u8(0xf));
        let scales_h = vshr_n_u8(scales8, 4);
        let scales = vcombine_u8(vzip1_u8(scales_l, scales_h), vzip2_u8(scales_l, scales_h));
        let scales = vaddq_u8(vshlq_n_u8(scales, 1), vdupq_n_u8(1));
        let s16_0 = vmovl_u8(vget_low_u8(scales));
        let s16_1 = vmovl_u8(vget_high_u8(scales));
        let s32: [int32x4_t; 4] = [
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(s16_0))),
            vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(s16_0))),
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(s16_1))),
            vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(s16_1))),
        ];
        let mut sumi = vdupq_n_s32(0);
        for ib64 in 0..QK_K / 64 {
            let q8b0 = vld1q_s8(q8.add(ib64 * 64));
            let q8b1 = vld1q_s8(q8.add(ib64 * 64 + 16));
            let q8b2 = vld1q_s8(q8.add(ib64 * 64 + 32));
            let q8b3 = vld1q_s8(q8.add(ib64 * 64 + 48));
            let q2_0 = *q2.add(ib64 * 8);
            let q2_1 = *q2.add(ib64 * 8 + 1);
            let q2_2 = *q2.add(ib64 * 8 + 2);
            let q2_3 = *q2.add(ib64 * 8 + 3);
            let q2_4 = *q2.add(ib64 * 8 + 4);
            let q2_5 = *q2.add(ib64 * 8 + 5);
            let q2_6 = *q2.add(ib64 * 8 + 6);
            let q2_7 = *q2.add(ib64 * 8 + 7);

            let q2u0 = vcombine_s8(
                vld1_s8(grid.add((q2_0 & 511) as usize) as *const i8),
                vld1_s8(grid.add((q2_1 & 511) as usize) as *const i8),
            );
            let q2u1 = vcombine_s8(
                vld1_s8(grid.add((q2_2 & 511) as usize) as *const i8),
                vld1_s8(grid.add((q2_3 & 511) as usize) as *const i8),
            );
            let q2u2 = vcombine_s8(
                vld1_s8(grid.add((q2_4 & 511) as usize) as *const i8),
                vld1_s8(grid.add((q2_5 & 511) as usize) as *const i8),
            );
            let q2u3 = vcombine_s8(
                vld1_s8(grid.add((q2_6 & 511) as usize) as *const i8),
                vld1_s8(grid.add((q2_7 & 511) as usize) as *const i8),
            );

            let q2s0 = vcombine_s8(
                vld1_s8(signs.add((q2_0 >> 9) as usize) as *const i8),
                vld1_s8(signs.add((q2_1 >> 9) as usize) as *const i8),
            );
            let q2s1 = vcombine_s8(
                vld1_s8(signs.add((q2_2 >> 9) as usize) as *const i8),
                vld1_s8(signs.add((q2_3 >> 9) as usize) as *const i8),
            );
            let q2s2 = vcombine_s8(
                vld1_s8(signs.add((q2_4 >> 9) as usize) as *const i8),
                vld1_s8(signs.add((q2_5 >> 9) as usize) as *const i8),
            );
            let q2s3 = vcombine_s8(
                vld1_s8(signs.add((q2_6 >> 9) as usize) as *const i8),
                vld1_s8(signs.add((q2_7 >> 9) as usize) as *const i8),
            );

            let q2u0 = vmulq_s8(q2u0, q2s0);
            let q2u1 = vmulq_s8(q2u1, q2s1);
            let q2u2 = vmulq_s8(q2u2, q2s2);
            let q2u3 = vmulq_s8(q2u3, q2s3);

            let p1 = vdotq_s32(zero, q2u0, q8b0);
            let p2 = vdotq_s32(zero, q2u1, q8b1);
            let p3 = vdotq_s32(zero, q2u2, q8b2);
            let p4 = vdotq_s32(zero, q2u3, q8b3);
            let p = vpaddq_s32(vpaddq_s32(p1, p2), vpaddq_s32(p3, p4));
            sumi = vmlaq_s32(sumi, p, s32[ib64]);
        }
        sumf += d * vaddvq_s32(sumi) as f32;
    }
    0.125 * sumf
}

/// Arch entry point: runtime dotprod detection, scalar-registry fallback.
pub fn vec_dot_iq2_xs_q8_k_best(n: usize, x: &[BlockIQ2XS], y: &[BlockQ8K]) -> f32 {
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        unsafe { vec_dot_iq2_xs_q8_k_neon(n, x, y) }
    } else {
        super::vec_dot::vec_dot_iq2_xs_q8_k(n, x, y)
    }
}

// -- ggml_vec_dot_iq2_s_q8_K -- arch/arm/quants.c @ 279ba5e9 --

/// NEON + dotprod kernel. Translated from llama.cpp
/// ggml-cpu/arch/arm/quants.c, `#if defined(__ARM_NEON)` branch of
/// ggml_vec_dot_iq2_s_q8_K: per 64-element pair the iq2s_grid rows
/// (8-bit index | 2 high bits from qh) are sign-multiplied through the
/// k_mask1/k_mask2 bit-extract machinery (the sign bytes live inside
/// qs[32..64], u16-viewed; mask1 selects the byte, mask2 the bit, vceq+vorr
/// builds the +-1 lane vector) and consumed by FOUR single vdotq_s32
/// products, each 16-element chunk scaled by its own (2n+1) nibble -- an
/// i32 accumulator per block, one f32 epilogue. Bit-exact vs the scalar
/// registry (bounded integer magnitudes, the iq2_xxs class).
#[target_feature(enable = "neon,dotprod")]
unsafe fn vec_dot_iq2_s_q8_k_neon(n: usize, x: &[BlockIQ2S], y: &[BlockQ8K]) -> f32 {
    use super::iq_tables::IQ2S_GRID;
    use std::arch::aarch64::*;
    const QK_K: usize = 256;
    let nb = n / QK_K;

    static K_MASK1: [u8; 32] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3,
        3, 3,
    ];
    static K_MASK2: [u8; 16] = [
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40,
        0x80,
    ];

    let grid = IQ2S_GRID.as_ptr();
    let zero = vdupq_n_s32(0);
    let mask1 = vld1q_u8_x2(K_MASK1.as_ptr());
    let mask2 = vld1q_u8(K_MASK2.as_ptr());
    let m1 = vdupq_n_u8(1);

    let mut sumf = 0.0f32;
    for i in 0..nb {
        let d = f16_to_f32(x[i].d) * y[i].d;
        let qs = x[i].qs.as_ptr();
        let qh = x[i].qh.as_ptr();
        // the sign bytes live at qs + QK_K/8, u16-viewed (the C's `signs`)
        let signs = x[i].qs.as_ptr().add(QK_K / 8) as *const u16;
        let q8 = y[i].qs.as_ptr();

        let mut sumi1 = 0i32;
        let mut sumi2 = 0i32;
        let mut ib32 = 0usize;
        while ib32 < QK_K / 32 {
            let q8b0 = vld1q_s8(q8.add(ib32 * 32));
            let q8b1 = vld1q_s8(q8.add(ib32 * 32 + 16));
            let q8b2 = vld1q_s8(q8.add(ib32 * 32 + 32));
            let q8b3 = vld1q_s8(q8.add(ib32 * 32 + 48));

            let qh0 = *qh.add(ib32) as u32;
            let qh1 = *qh.add(ib32 + 1) as u32;
            let q2s0 = vcombine_s8(
                vld1_s8(
                    grid.add(((*qs.add(ib32 * 4)) as u32 | ((qh0 << 8) & 0x300)) as usize)
                        as *const i8,
                ),
                vld1_s8(
                    grid.add(((*qs.add(ib32 * 4 + 1)) as u32 | ((qh0 << 6) & 0x300)) as usize)
                        as *const i8,
                ),
            );
            let q2s1 = vcombine_s8(
                vld1_s8(
                    grid.add(((*qs.add(ib32 * 4 + 2)) as u32 | ((qh0 << 4) & 0x300)) as usize)
                        as *const i8,
                ),
                vld1_s8(
                    grid.add(((*qs.add(ib32 * 4 + 3)) as u32 | ((qh0 << 2) & 0x300)) as usize)
                        as *const i8,
                ),
            );
            let q2s2 = vcombine_s8(
                vld1_s8(
                    grid.add(((*qs.add(ib32 * 4 + 4)) as u32 | ((qh1 << 8) & 0x300)) as usize)
                        as *const i8,
                ),
                vld1_s8(
                    grid.add(((*qs.add(ib32 * 4 + 5)) as u32 | ((qh1 << 6) & 0x300)) as usize)
                        as *const i8,
                ),
            );
            let q2s3 = vcombine_s8(
                vld1_s8(
                    grid.add(((*qs.add(ib32 * 4 + 6)) as u32 | ((qh1 << 4) & 0x300)) as usize)
                        as *const i8,
                ),
                vld1_s8(
                    grid.add(((*qs.add(ib32 * 4 + 7)) as u32 | ((qh1 << 2) & 0x300)) as usize)
                        as *const i8,
                ),
            );

            // sign lanes: 4 u16s carry the 64 sign bits (group ib32 uses the
            // first 32, group ib32+1 the rest); mask1 selects the byte,
            // mask2 the bit, vceq+vorr builds the +-1 vector
            let sg0 = *signs.add(ib32 * 2) as u32;
            let sg1 = *signs.add(ib32 * 2 + 1) as u32;
            let sg2 = *signs.add(ib32 * 2 + 2) as u32;
            let sg3 = *signs.add(ib32 * 2 + 3) as u32;

            let vs = vreinterpretq_u8_u32(vdupq_n_u32(sg0 | (sg1 << 16)));
            let vs_hi = vandq_u8(vqtbl1q_u8(vs, mask1.1), mask2);
            let vs_lo = vandq_u8(vqtbl1q_u8(vs, mask1.0), mask2);
            let vs_lo = vorrq_u8(vceqq_u8(vs_lo, mask2), m1);
            let vs_hi = vorrq_u8(vceqq_u8(vs_hi, mask2), m1);
            let q2s0 = vmulq_s8(vreinterpretq_s8_u8(vs_lo), q2s0);
            let q2s1 = vmulq_s8(vreinterpretq_s8_u8(vs_hi), q2s1);

            let vs = vreinterpretq_u8_u32(vdupq_n_u32(sg2 | (sg3 << 16)));
            let vs_hi = vandq_u8(vqtbl1q_u8(vs, mask1.1), mask2);
            let vs_lo = vandq_u8(vqtbl1q_u8(vs, mask1.0), mask2);
            let vs_lo = vorrq_u8(vceqq_u8(vs_lo, mask2), m1);
            let vs_hi = vorrq_u8(vceqq_u8(vs_hi, mask2), m1);
            let q2s2 = vmulq_s8(vreinterpretq_s8_u8(vs_lo), q2s2);
            let q2s3 = vmulq_s8(vreinterpretq_s8_u8(vs_hi), q2s3);

            let p1 = vdotq_s32(zero, q2s0, q8b0);
            let p2 = vdotq_s32(zero, q2s1, q8b1);
            let p3 = vdotq_s32(zero, q2s2, q8b2);
            let p4 = vdotq_s32(zero, q2s3, q8b3);

            sumi1 += vaddvq_s32(p1) * (1 + 2 * (x[i].scales[ib32] & 0xf) as i32);
            sumi2 += vaddvq_s32(p2) * (1 + 2 * (x[i].scales[ib32] >> 4) as i32);
            sumi1 += vaddvq_s32(p3) * (1 + 2 * (x[i].scales[ib32 + 1] & 0xf) as i32);
            sumi2 += vaddvq_s32(p4) * (1 + 2 * (x[i].scales[ib32 + 1] >> 4) as i32);
            ib32 += 2;
        }
        sumf += d * (sumi1 + sumi2) as f32;
    }
    0.125 * sumf
}

/// Arch entry point: runtime dotprod detection, scalar-registry fallback.
pub fn vec_dot_iq2_s_q8_k_best(n: usize, x: &[BlockIQ2S], y: &[BlockQ8K]) -> f32 {
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        unsafe { vec_dot_iq2_s_q8_k_neon(n, x, y) }
    } else {
        super::vec_dot::vec_dot_iq2_s_q8_k(n, x, y)
    }
}

// -- ggml_vec_dot_iq3_xxs_q8_K -- arch/arm/quants.c @ 279ba5e9 --

/// NEON + dotprod kernel. Translated from llama.cpp
/// ggml-cpu/arch/arm/quants.c, `#if defined(__ARM_NEON)` branch of
/// ggml_vec_dot_iq3_xxs_q8_K: the block's 96 qs bytes split into 64 grid
/// indices (1 byte per 4 elements) + 32 sign/scale bytes (gas); per PAIR of
/// 32-element groups the iq3xxs_grid rows (u32 = 4 element values) are
/// sign-multiplied by the keven bytes and consumed by a double vdotq_s32;
/// the 4-bit scale rides a per-group f32 accumulator (0.5f + ls, the
/// iq2_xxs fold -- the final 0.5x equals the scalar's 0.25x class).
#[target_feature(enable = "neon,dotprod")]
unsafe fn vec_dot_iq3_xxs_q8_k_neon(n: usize, x: &[BlockIQ3XXS], y: &[BlockQ8K]) -> f32 {
    use super::iq_tables::IQ3XXS_GRID;
    use std::arch::aarch64::*;
    const QK_K: usize = 256;
    let nb = n / QK_K;

    let grid = IQ3XXS_GRID.as_ptr();
    let signs = KEVEN_SIGNS_Q2XS.as_ptr();
    let zero = vdupq_n_s32(0);

    let mut sumf = 0.0f32;
    for i in 0..nb {
        let d = f16_to_f32(x[i].d) * y[i].d;
        let q3 = x[i].qs.as_ptr();
        let gas = x[i].qs.as_ptr().add(QK_K / 4);
        let q8 = y[i].qs.as_ptr();
        let mut sumf1 = 0.0f32;
        let mut sumf2 = 0.0f32;
        let mut ib32 = 0usize;
        while ib32 < QK_K / 32 {
            // memcpy(aux32, gas, 2*sizeof(uint32_t)) -- 8 sign/scale bytes
            let mut aux32 = [0u32; 2];
            std::ptr::copy_nonoverlapping(
                gas.add(ib32 * 4) as *const u8,
                aux32.as_mut_ptr() as *mut u8,
                8,
            );
            let a0 = aux32[0];
            let a1 = aux32[1];

            let q8b0 = vld1q_s8(q8.add(ib32 * 32));
            let q8b1 = vld1q_s8(q8.add(ib32 * 32 + 16));
            let q8b2 = vld1q_s8(q8.add(ib32 * 32 + 32));
            let q8b3 = vld1q_s8(q8.add(ib32 * 32 + 48));

            // 16 grid rows = 64 element values per pair; each row is a u32
            // (4 values), four rows packed per u32x4 register
            let aux32x4_0 = vld1q_u32(
                [
                    *grid.add(*q3.add(ib32 * 8) as usize),
                    *grid.add(*q3.add(ib32 * 8 + 1) as usize),
                    *grid.add(*q3.add(ib32 * 8 + 2) as usize),
                    *grid.add(*q3.add(ib32 * 8 + 3) as usize),
                ]
                .as_ptr(),
            );
            let aux32x4_1 = vld1q_u32(
                [
                    *grid.add(*q3.add(ib32 * 8 + 4) as usize),
                    *grid.add(*q3.add(ib32 * 8 + 5) as usize),
                    *grid.add(*q3.add(ib32 * 8 + 6) as usize),
                    *grid.add(*q3.add(ib32 * 8 + 7) as usize),
                ]
                .as_ptr(),
            );
            let aux32x4_2 = vld1q_u32(
                [
                    *grid.add(*q3.add(ib32 * 8 + 8) as usize),
                    *grid.add(*q3.add(ib32 * 8 + 9) as usize),
                    *grid.add(*q3.add(ib32 * 8 + 10) as usize),
                    *grid.add(*q3.add(ib32 * 8 + 11) as usize),
                ]
                .as_ptr(),
            );
            let aux32x4_3 = vld1q_u32(
                [
                    *grid.add(*q3.add(ib32 * 8 + 12) as usize),
                    *grid.add(*q3.add(ib32 * 8 + 13) as usize),
                    *grid.add(*q3.add(ib32 * 8 + 14) as usize),
                    *grid.add(*q3.add(ib32 * 8 + 15) as usize),
                ]
                .as_ptr(),
            );

            let q3s0 = vcombine_s8(
                vld1_s8(signs.add((a0 & 127) as usize) as *const i8),
                vld1_s8(signs.add(((a0 >> 7) & 127) as usize) as *const i8),
            );
            let q3s1 = vcombine_s8(
                vld1_s8(signs.add(((a0 >> 14) & 127) as usize) as *const i8),
                vld1_s8(signs.add(((a0 >> 21) & 127) as usize) as *const i8),
            );
            let q3s2 = vcombine_s8(
                vld1_s8(signs.add((a1 & 127) as usize) as *const i8),
                vld1_s8(signs.add(((a1 >> 7) & 127) as usize) as *const i8),
            );
            let q3s3 = vcombine_s8(
                vld1_s8(signs.add(((a1 >> 14) & 127) as usize) as *const i8),
                vld1_s8(signs.add(((a1 >> 21) & 127) as usize) as *const i8),
            );

            let q3s0 = vmulq_s8(q3s0, vreinterpretq_s8_u32(aux32x4_0));
            let q3s1 = vmulq_s8(q3s1, vreinterpretq_s8_u32(aux32x4_1));
            let q3s2 = vmulq_s8(q3s2, vreinterpretq_s8_u32(aux32x4_2));
            let q3s3 = vmulq_s8(q3s3, vreinterpretq_s8_u32(aux32x4_3));

            let p1 = vdotq_s32(vdotq_s32(zero, q3s0, q8b0), q3s1, q8b1);
            let p2 = vdotq_s32(vdotq_s32(zero, q3s2, q8b2), q3s3, q8b3);

            sumf1 += vaddvq_s32(p1) as f32 * (0.5 + (a0 >> 28) as f32);
            sumf2 += vaddvq_s32(p2) as f32 * (0.5 + (a1 >> 28) as f32);
            ib32 += 2;
        }
        sumf += d * (sumf1 + sumf2);
    }
    0.5 * sumf
}

/// Arch entry point: runtime dotprod detection, scalar-registry fallback.
pub fn vec_dot_iq3_xxs_q8_k_best(n: usize, x: &[BlockIQ3XXS], y: &[BlockQ8K]) -> f32 {
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        unsafe { vec_dot_iq3_xxs_q8_k_neon(n, x, y) }
    } else {
        super::vec_dot::vec_dot_iq3_xxs_q8_k(n, x, y)
    }
}

// -- ggml_vec_dot_iq3_s_q8_K -- arch/arm/quants.c @ 279ba5e9 --

/// NEON + dotprod kernel. Translated from llama.cpp
/// ggml-cpu/arch/arm/quants.c, `#if defined(__ARM_NEON)` branch of
/// ggml_vec_dot_iq3_s_q8_K: per PAIR of 32-element groups the 16 qs bytes
/// (2 per 4-element chunk) become 9-bit iq3s_grid indices (bit 8 from qh,
/// the hshift vector spreading qh's bits across the 8 index lanes), the
/// grid u32s (4 values each) are sign-multiplied through the k_mask1/
/// k_mask2 extract (the sign bytes live in the dedicated signs field) and
/// consumed by a double vdotq_s32 per group, scaled ONCE per group by the
/// preprocessed (2n+1) nibble scales -- an i32 accumulator per block, one
/// f32 epilogue. Bit-exact vs the scalar registry (bounded integer
/// magnitudes, the iq2_xxs class).
#[target_feature(enable = "neon,dotprod")]
unsafe fn vec_dot_iq3_s_q8_k_neon(n: usize, x: &[BlockIQ3S], y: &[BlockQ8K]) -> f32 {
    use super::iq_tables::IQ3S_GRID;
    use std::arch::aarch64::*;
    const QK_K: usize = 256;
    let nb = n / QK_K;

    static K_MASK1: [u8; 32] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3,
        3, 3,
    ];
    static K_MASK2: [u8; 16] = [
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40,
        0x80,
    ];
    static K_SHIFT: [i16; 8] = [8, 7, 6, 5, 4, 3, 2, 1];

    let grid = IQ3S_GRID.as_ptr();
    let zero = vdupq_n_s32(0);
    let mask1 = vld1q_u8_x2(K_MASK1.as_ptr());
    let mask2 = vld1q_u8(K_MASK2.as_ptr());
    let m1 = vdupq_n_u8(1);
    let hshift = vld1q_s16(K_SHIFT.as_ptr());
    let m256 = vdupq_n_u16(256);

    let mut sumf = 0.0f32;
    for i in 0..nb {
        let d = f16_to_f32(x[i].d) * y[i].d;
        let qs = x[i].qs.as_ptr();
        let qh = x[i].qh.as_ptr();
        let signs = x[i].signs.as_ptr() as *const u16;
        let q8 = y[i].qs.as_ptr();

        // preprocessed scales: low nibbles -> bytes 0..4, high -> 4..8,
        // each expanded to (2n+1)
        let mut scales32 = [0u32; 2];
        std::ptr::copy_nonoverlapping(x[i].scales.as_ptr(), scales32.as_mut_ptr() as *mut u8, 4);
        scales32[1] = (((scales32[0] >> 4) & 0x0f0f0f0f) << 1) | 0x01010101;
        scales32[0] = ((scales32[0] & 0x0f0f0f0f) << 1) | 0x01010101;
        let scales8: [u8; 8] = {
            let mut s = [0u8; 8];
            s[..4].copy_from_slice(&scales32[0].to_le_bytes());
            s[4..].copy_from_slice(&scales32[1].to_le_bytes());
            s
        };

        let mut sumi1 = 0i32;
        let mut sumi2 = 0i32;
        let mut ib32 = 0usize;
        while ib32 < QK_K / 32 {
            let q8b0 = vld1q_s8(q8.add(ib32 * 32));
            let q8b1 = vld1q_s8(q8.add(ib32 * 32 + 16));
            let q8b2 = vld1q_s8(q8.add(ib32 * 32 + 32));
            let q8b3 = vld1q_s8(q8.add(ib32 * 32 + 48));

            let idx_l = vld1q_u8(qs.add(ib32 * 8));
            let idx_lo = vorrq_u16(
                vmovl_u8(vget_low_u8(idx_l)),
                vandq_u16(vshlq_u16(vdupq_n_u16(*qh.add(ib32) as u16), hshift), m256),
            );
            let idx_hi = vorrq_u16(
                vmovl_u8(vget_high_u8(idx_l)),
                vandq_u16(
                    vshlq_u16(vdupq_n_u16(*qh.add(ib32 + 1) as u16), hshift),
                    m256,
                ),
            );

            // vgetq_lane_* needs const lane indices -- the C's union
            // lane reads, unrolled
            let aux32x4_0 = vld1q_u32(
                [
                    *grid.add(vgetq_lane_u16(idx_lo, 0) as usize),
                    *grid.add(vgetq_lane_u16(idx_lo, 1) as usize),
                    *grid.add(vgetq_lane_u16(idx_lo, 2) as usize),
                    *grid.add(vgetq_lane_u16(idx_lo, 3) as usize),
                ]
                .as_ptr(),
            );
            let aux32x4_1 = vld1q_u32(
                [
                    *grid.add(vgetq_lane_u16(idx_lo, 4) as usize),
                    *grid.add(vgetq_lane_u16(idx_lo, 5) as usize),
                    *grid.add(vgetq_lane_u16(idx_lo, 6) as usize),
                    *grid.add(vgetq_lane_u16(idx_lo, 7) as usize),
                ]
                .as_ptr(),
            );
            let aux32x4_2 = vld1q_u32(
                [
                    *grid.add(vgetq_lane_u16(idx_hi, 0) as usize),
                    *grid.add(vgetq_lane_u16(idx_hi, 1) as usize),
                    *grid.add(vgetq_lane_u16(idx_hi, 2) as usize),
                    *grid.add(vgetq_lane_u16(idx_hi, 3) as usize),
                ]
                .as_ptr(),
            );
            let aux32x4_3 = vld1q_u32(
                [
                    *grid.add(vgetq_lane_u16(idx_hi, 4) as usize),
                    *grid.add(vgetq_lane_u16(idx_hi, 5) as usize),
                    *grid.add(vgetq_lane_u16(idx_hi, 6) as usize),
                    *grid.add(vgetq_lane_u16(idx_hi, 7) as usize),
                ]
                .as_ptr(),
            );

            // sign lanes: 4 u16s carry the 64 sign bits (group ib32 first)
            let sg0 = *signs.add(ib32 * 2) as u32;
            let sg1 = *signs.add(ib32 * 2 + 1) as u32;
            let sg2 = *signs.add(ib32 * 2 + 2) as u32;
            let sg3 = *signs.add(ib32 * 2 + 3) as u32;

            let vs = vreinterpretq_u8_u32(vdupq_n_u32(sg0 | (sg1 << 16)));
            let vs_hi = vandq_u8(vqtbl1q_u8(vs, mask1.1), mask2);
            let vs_lo = vandq_u8(vqtbl1q_u8(vs, mask1.0), mask2);
            let vs_lo = vorrq_u8(vceqq_u8(vs_lo, mask2), m1);
            let vs_hi = vorrq_u8(vceqq_u8(vs_hi, mask2), m1);
            let q3s0 = vmulq_s8(vreinterpretq_s8_u8(vs_lo), vreinterpretq_s8_u32(aux32x4_0));
            let q3s1 = vmulq_s8(vreinterpretq_s8_u8(vs_hi), vreinterpretq_s8_u32(aux32x4_1));

            let vs = vreinterpretq_u8_u32(vdupq_n_u32(sg2 | (sg3 << 16)));
            let vs_hi = vandq_u8(vqtbl1q_u8(vs, mask1.1), mask2);
            let vs_lo = vandq_u8(vqtbl1q_u8(vs, mask1.0), mask2);
            let vs_lo = vorrq_u8(vceqq_u8(vs_lo, mask2), m1);
            let vs_hi = vorrq_u8(vceqq_u8(vs_hi, mask2), m1);
            let q3s2 = vmulq_s8(vreinterpretq_s8_u8(vs_lo), vreinterpretq_s8_u32(aux32x4_2));
            let q3s3 = vmulq_s8(vreinterpretq_s8_u8(vs_hi), vreinterpretq_s8_u32(aux32x4_3));

            let p1 = vdotq_s32(vdotq_s32(zero, q3s0, q8b0), q3s1, q8b1);
            let p2 = vdotq_s32(vdotq_s32(zero, q3s2, q8b2), q3s3, q8b3);

            sumi1 += vaddvq_s32(p1) * scales8[ib32 / 2] as i32;
            sumi2 += vaddvq_s32(p2) * scales8[ib32 / 2 + 4] as i32;
            ib32 += 2;
        }
        sumf += d * (sumi1 + sumi2) as f32;
    }
    sumf
}

/// Arch entry point: runtime dotprod detection, scalar-registry fallback.
pub fn vec_dot_iq3_s_q8_k_best(n: usize, x: &[BlockIQ3S], y: &[BlockQ8K]) -> f32 {
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        unsafe { vec_dot_iq3_s_q8_k_neon(n, x, y) }
    } else {
        super::vec_dot::vec_dot_iq3_s_q8_k(n, x, y)
    }
}

// -- ggml_vec_dot_iq1_s_q8_K -- arch/arm/quants.c @ 279ba5e9 --

/// NEON + dotprod kernel. Translated from llama.cpp
/// ggml-cpu/arch/arm/quants.c, `#if defined __ARM_NEON` branch of
/// ggml_vec_dot_iq1_s_q8_K: per PAIR of 32-element groups the iq1s_grid
/// rows (+-1 values, 12-bit index: 8 bits from qs + 4 from qh's low bits)
/// are consumed by a double vdotq_s32, scaled by the qh-bits-12..14 (2n+1)
/// integer scale; the DELTA term (IQ1S_DELTA * sum(q8)) rides the y.bsums
/// per-16 sums with the qh sign bit -- one f32 epilogue per block. Bit-
/// exact vs the scalar registry (all intermediates exact below 2^24 and
/// the delta product is a power-of-2 scale).
#[target_feature(enable = "neon,dotprod")]
unsafe fn vec_dot_iq1_s_q8_k_neon(n: usize, x: &[BlockIQ1S], y: &[BlockQ8K]) -> f32 {
    use super::iq_tables::{IQ1S_DELTA, IQ1S_GRID};
    use std::arch::aarch64::*;
    const QK_K: usize = 256;
    let nb = n / QK_K;

    let grid = IQ1S_GRID.as_ptr();
    let zero = vdupq_n_s32(0);

    let mut sumf = 0.0f32;
    for i in 0..nb {
        let q8 = y[i].qs.as_ptr();
        let qs = x[i].qs.as_ptr();
        let qh = x[i].qh.as_ptr();

        let mut sumi1 = 0i32;
        let mut sumi2 = 0i32;
        let mut sumi3 = 0i32;
        let mut ib = 0usize;
        while ib < QK_K / 32 {
            let qh0 = *qh.add(ib) as u32;
            let qh1 = *qh.add(ib + 1) as u32;
            let q1b0 = vcombine_s8(
                vld1_s8(
                    grid.add(((*qs.add(ib * 4)) as u32 | ((qh0 << 8) & 0x700)) as usize)
                        as *const i8,
                ),
                vld1_s8(
                    grid.add(((*qs.add(ib * 4 + 1)) as u32 | ((qh0 << 5) & 0x700)) as usize)
                        as *const i8,
                ),
            );
            let q1b1 = vcombine_s8(
                vld1_s8(
                    grid.add(((*qs.add(ib * 4 + 2)) as u32 | ((qh0 << 2) & 0x700)) as usize)
                        as *const i8,
                ),
                vld1_s8(
                    grid.add(((*qs.add(ib * 4 + 3)) as u32 | ((qh0 >> 1) & 0x700)) as usize)
                        as *const i8,
                ),
            );
            let q1b2 = vcombine_s8(
                vld1_s8(
                    grid.add(((*qs.add(ib * 4 + 4)) as u32 | ((qh1 << 8) & 0x700)) as usize)
                        as *const i8,
                ),
                vld1_s8(
                    grid.add(((*qs.add(ib * 4 + 5)) as u32 | ((qh1 << 5) & 0x700)) as usize)
                        as *const i8,
                ),
            );
            let q1b3 = vcombine_s8(
                vld1_s8(
                    grid.add(((*qs.add(ib * 4 + 6)) as u32 | ((qh1 << 2) & 0x700)) as usize)
                        as *const i8,
                ),
                vld1_s8(
                    grid.add(((*qs.add(ib * 4 + 7)) as u32 | ((qh1 >> 1) & 0x700)) as usize)
                        as *const i8,
                ),
            );

            let q8b0 = vld1q_s8(q8.add(ib * 32));
            let q8b1 = vld1q_s8(q8.add(ib * 32 + 16));
            let q8b2 = vld1q_s8(q8.add(ib * 32 + 32));
            let q8b3 = vld1q_s8(q8.add(ib * 32 + 48));

            let p1 = vdotq_s32(vdotq_s32(zero, q1b0, q8b0), q1b1, q8b1);
            let p2 = vdotq_s32(vdotq_s32(zero, q1b2, q8b2), q1b3, q8b3);

            let ls1 = 2 * ((qh0 >> 12) & 7) as i32 + 1;
            let ls2 = 2 * ((qh1 >> 12) & 7) as i32 + 1;
            sumi1 += vaddvq_s32(p1) * ls1;
            sumi2 += vaddvq_s32(p2) * ls2;
            sumi3 += (y[i].bsums[2 * ib] as i32 + y[i].bsums[2 * ib + 1] as i32)
                * ls1
                * if qh0 & 0x8000 != 0 { -1 } else { 1 }
                + (y[i].bsums[2 * ib + 2] as i32 + y[i].bsums[2 * ib + 3] as i32)
                    * ls2
                    * if qh1 & 0x8000 != 0 { -1 } else { 1 };
            ib += 2;
        }
        sumf += y[i].d * f16_to_f32(x[i].d) * ((sumi1 + sumi2) as f32 + IQ1S_DELTA * sumi3 as f32);
    }
    sumf
}

/// Arch entry point: runtime dotprod detection, scalar-registry fallback.
pub fn vec_dot_iq1_s_q8_k_best(n: usize, x: &[BlockIQ1S], y: &[BlockQ8K]) -> f32 {
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        unsafe { vec_dot_iq1_s_q8_k_neon(n, x, y) }
    } else {
        super::vec_dot::vec_dot_iq1_s_q8_k(n, x, y)
    }
}

// -- ggml_vec_dot_iq1_m_q8_K -- arch/arm/quants.c @ 279ba5e9 --

/// NEON + dotprod kernel. Translated from llama.cpp
/// ggml-cpu/arch/arm/quants.c, `#if defined __ARM_NEON` branch of
/// ggml_vec_dot_iq1_m_q8_K: per PAIR of 32-element groups the iq1s_grid
/// rows (12-bit index: 8 bits from qs + 4 from the pair's qh bytes) feed
/// two vpaddq-folded vdotq_s32 chains (p12, the +-1 grid dot) while the
/// delta correction rides a second chain over the q8 bytes directly
/// (p34) -- the per-chunk +-1 delta selectors extracted from qh bits
/// 3/7 into the deltas.val +-1 vector table; the pair's four 3-bit
/// scales (sc[ib/2] >> {0,3,6,9}) vmlaq both chains, and the block
/// scale is the iq1m_scale union nibble-gathered from the scales bytes.
/// Bit-exact vs the scalar registry (integer i32 lanes bounded below
/// 2^24; the delta term is a power-of-2 scale).
#[target_feature(enable = "neon,dotprod")]
unsafe fn vec_dot_iq1_m_q8_k_neon(n: usize, x: &[BlockIQ1M], y: &[BlockQ8K]) -> f32 {
    use super::iq_tables::{IQ1M_DELTA, IQ1S_GRID};
    use std::arch::aarch64::*;
    const QK_K: usize = 256;
    let nb = n / QK_K;

    let grid = IQ1S_GRID.as_ptr();
    let zero = vdupq_n_s32(0);
    let mask = vdupq_n_s32(0x7);
    let mone = vdupq_n_s32(1);

    // the +-1 delta vector table: val[s] = (chunk-l, chunk-r) signs,
    // s = bit0(l) | bit1(r)<<1
    let deltas = int8x16x4_t(
        vcombine_s8(vdup_n_s8(1), vdup_n_s8(1)),
        vcombine_s8(vdup_n_s8(-1), vdup_n_s8(1)),
        vcombine_s8(vdup_n_s8(1), vdup_n_s8(-1)),
        vcombine_s8(vdup_n_s8(-1), vdup_n_s8(-1)),
    );
    let deltas_arr = [deltas.0, deltas.1, deltas.2, deltas.3];

    let mut sumf = 0.0f32;
    for i in 0..nb {
        let q8 = y[i].qs.as_ptr();
        let qs = x[i].qs.as_ptr();
        let qh = x[i].qh.as_ptr();
        let sc = x[i].scales.as_ptr() as *const u16;

        // iq1m_scale_t: the f16 block scale nibble-gathered from the four
        // scale u16s' high nibbles
        let sc0 = *sc.add(0);
        let sc1 = *sc.add(1);
        let sc2 = *sc.add(2);
        let sc3 = *sc.add(3);
        let scale_bits =
            (sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000);
        let scale_d = f16_to_f32(scale_bits);

        let mut sumi1 = zero;
        let mut sumi2 = zero;

        let mut ib = 0usize;
        while ib < QK_K / 32 {
            let qh0 = *qh.add(ib * 2) as u32;
            let qh1 = *qh.add(ib * 2 + 1) as u32;
            let qh2 = *qh.add(ib * 2 + 2) as u32;
            let qh3 = *qh.add(ib * 2 + 3) as u32;
            let q1b0 = vcombine_s8(
                vld1_s8(
                    grid.add(((*qs.add(ib * 4)) as u32 | ((qh0 << 8) & 0x700)) as usize)
                        as *const i8,
                ),
                vld1_s8(
                    grid.add(((*qs.add(ib * 4 + 1)) as u32 | ((qh0 << 4) & 0x700)) as usize)
                        as *const i8,
                ),
            );
            let q1b1 = vcombine_s8(
                vld1_s8(
                    grid.add(((*qs.add(ib * 4 + 2)) as u32 | ((qh1 << 8) & 0x700)) as usize)
                        as *const i8,
                ),
                vld1_s8(
                    grid.add(((*qs.add(ib * 4 + 3)) as u32 | ((qh1 << 4) & 0x700)) as usize)
                        as *const i8,
                ),
            );
            let q1b2 = vcombine_s8(
                vld1_s8(
                    grid.add(((*qs.add(ib * 4 + 4)) as u32 | ((qh2 << 8) & 0x700)) as usize)
                        as *const i8,
                ),
                vld1_s8(
                    grid.add(((*qs.add(ib * 4 + 5)) as u32 | ((qh2 << 4) & 0x700)) as usize)
                        as *const i8,
                ),
            );
            let q1b3 = vcombine_s8(
                vld1_s8(
                    grid.add(((*qs.add(ib * 4 + 6)) as u32 | ((qh3 << 8) & 0x700)) as usize)
                        as *const i8,
                ),
                vld1_s8(
                    grid.add(((*qs.add(ib * 4 + 7)) as u32 | ((qh3 << 4) & 0x700)) as usize)
                        as *const i8,
                ),
            );

            let q8b0 = vld1q_s8(q8.add(ib * 32));
            let q8b1 = vld1q_s8(q8.add(ib * 32 + 16));
            let q8b2 = vld1q_s8(q8.add(ib * 32 + 32));
            let q8b3 = vld1q_s8(q8.add(ib * 32 + 48));

            let p1 = vpaddq_s32(vdotq_s32(zero, q1b0, q8b0), vdotq_s32(zero, q1b1, q8b1));
            let p2 = vpaddq_s32(vdotq_s32(zero, q1b2, q8b2), vdotq_s32(zero, q1b3, q8b3));
            let p12 = vpaddq_s32(p1, p2);

            // the delta selectors: 2 bits per 16-element chunk from qh
            // bits 3 (left half) and 7 (right half)
            let qh32 = u32::from_le_bytes([
                *qh.add(ib * 2),
                *qh.add(ib * 2 + 1),
                *qh.add(ib * 2 + 2),
                *qh.add(ib * 2 + 3),
            ]);
            let aux32 = ((qh32 >> 3) & 0x01010101) | ((qh32 >> 6) & 0x02020202);
            let aux8 = aux32.to_le_bytes();

            let p3 = vpaddq_s32(
                vdotq_s32(zero, deltas_arr[aux8[0] as usize], q8b0),
                vdotq_s32(zero, deltas_arr[aux8[1] as usize], q8b1),
            );
            let p4 = vpaddq_s32(
                vdotq_s32(zero, deltas_arr[aux8[2] as usize], q8b2),
                vdotq_s32(zero, deltas_arr[aux8[3] as usize], q8b3),
            );
            let p34 = vpaddq_s32(p3, p4);

            let sc_pair = *sc.add(ib / 2);
            let scales_4 = vld1q_u32(
                [
                    (sc_pair >> 0) as u32,
                    (sc_pair >> 3) as u32,
                    (sc_pair >> 6) as u32,
                    (sc_pair >> 9) as u32,
                ]
                .as_ptr(),
            );
            let scales_4 = vreinterpretq_s32_u32(scales_4);
            let scales_4 = vaddq_s32(vshlq_n_s32(vandq_s32(scales_4, mask), 1), mone);

            sumi1 = vmlaq_s32(sumi1, scales_4, p12);
            sumi2 = vmlaq_s32(sumi2, scales_4, p34);

            ib += 2;
        }
        sumf +=
            y[i].d * scale_d * (vaddvq_s32(sumi1) as f32 + IQ1M_DELTA * vaddvq_s32(sumi2) as f32);
    }
    sumf
}

/// Arch entry point: runtime dotprod detection, scalar-registry fallback.
pub fn vec_dot_iq1_m_q8_k_best(n: usize, x: &[BlockIQ1M], y: &[BlockQ8K]) -> f32 {
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        unsafe { vec_dot_iq1_m_q8_k_neon(n, x, y) }
    } else {
        super::vec_dot::vec_dot_iq1_m_q8_k(n, x, y)
    }
}

/// The strict C-vector crossval arms (the vec_dot_neon_tq.rs pattern,
/// #47 shard b): THIS module's dispatchers vs the tests-ggml vectors that
/// carry ggml's own SCALAR-GENERIC dot outputs -- the external oracle the
/// vec_dot.rs scalar crossval already cites (ulps=0 there). The NEON
/// kernels measured band 0.0 vs the scalar registry (structurally bounded
/// integer intermediates), so they pass the same oracle ulps=0 on every
/// fixture EXCEPT the pair-accumulator reassociation families, which gate
/// on the measured band instead (the assert_band form).
#[cfg(test)]
mod crossval {
    use super::super::blocks::{
        BlockIQ2S, BlockIQ2XS, BlockIQ2XXS, BlockIQ3S, BlockIQ3XXS, BlockIQ4NL, BlockIQ4XS,
        BlockQ8K, BlockQ8_0,
    };
    use super::*;

    fn strict() -> bool {
        std::env::var("TEMPURA_CROSSVAL_STRICT")
            .map(|v| v != "0")
            .unwrap_or(false)
    }

    fn load_bin(name: &str) -> Option<Vec<u8>> {
        let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default();
        let workspace = std::path::Path::new(&manifest)
            .parent()
            .unwrap_or(std::path::Path::new("."));
        std::fs::read(workspace.join("tests-ggml").join(name)).ok()
    }

    fn load_f32(name: &str) -> Option<f32> {
        let b = load_bin(name)?;
        Some(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn load_case(
        case: &str,
        weights_file: &str,
        acts_file: &str,
        dot_file: &str,
    ) -> Option<(Vec<u8>, Vec<u8>, f32)> {
        let (Some(w), Some(a)) = (load_bin(weights_file), load_bin(acts_file)) else {
            if strict() {
                panic!("STRICT: missing test vector {case} (run tests-ggml/run_crossval.sh)");
            }
            eprintln!("SKIP: {case} not generated (run tests-ggml/run_crossval.sh)");
            return None;
        };
        let Some(expected) = load_f32(dot_file) else {
            if strict() {
                panic!("STRICT: missing test vector {case} (run tests-ggml/run_crossval.sh)");
            }
            eprintln!("SKIP: {case} not generated (run tests-ggml/run_crossval.sh)");
            return None;
        };
        Some((w, a, expected))
    }

    fn assert_bitexact(case: &str, got: f32, expected: f32) {
        let bit_exact = got.to_bits() == expected.to_bits();
        let ulps = (got.to_bits() as i64 - expected.to_bits() as i64).unsigned_abs();
        eprintln!("{case}: got={got:.8} expected={expected:.8} bit_exact={bit_exact} ulps={ulps}");
        assert!(
            bit_exact,
            "{case}: NEON {got:.8} ({:#x}) vs ggml {expected:.8} ({:#x}), ulps={ulps} \
             -- bit-exact class violated (ggml scalar-generic oracle)",
            got.to_bits(),
            expected.to_bits()
        );
    }

    /// The reassociation-class compare (the iq4_nl pair accumulator): the
    /// oracle is ggml's scalar generic, llama.cpp's own NEON branch
    /// reassociates the same way, so the gate is the measured band.
    fn assert_band(case: &str, got: f32, expected: f32, tol: f32) {
        let diff = (got - expected).abs();
        eprintln!("{case}: got={got:.8} expected={expected:.8} abs={diff:.3e}");
        assert!(
            diff <= tol * expected.abs().max(1.0),
            "{case}: NEON {got:.8} vs ggml {expected:.8} -- outside the \
             reassociation band (tol {tol})",
        );
    }

    #[test]
    fn ggml_crossval_dot_iq2xxs_neon_mb() {
        let case = "IQ2_XXS x Q8_K NEON mb dot";
        let Some((w, a, expected)) = load_case(
            case,
            "iq2xxs_mb_weights.bin",
            "iq2xxs_mb_activations.bin",
            "iq2xxs_mb_ggml_dot.bin",
        ) else {
            return;
        };
        let nb = 1024 / 256;
        let x: &[BlockIQ2XXS] = super::super::vec_dot::cast_blocks(&w, nb);
        let y: &[BlockQ8K] = super::super::vec_dot::cast_blocks(&a, nb);
        assert_bitexact(case, vec_dot_iq2_xxs_q8_k_best(1024, x, y), expected);
    }

    #[test]
    fn ggml_crossval_dot_iq2xs_neon_mb() {
        let case = "IQ2_XS x Q8_K NEON mb dot";
        let Some((w, a, expected)) = load_case(
            case,
            "iq2xs_mb_weights.bin",
            "iq2xs_mb_activations.bin",
            "iq2xs_mb_ggml_dot.bin",
        ) else {
            return;
        };
        let nb = 1024 / 256;
        let x: &[BlockIQ2XS] = super::super::vec_dot::cast_blocks(&w, nb);
        let y: &[BlockQ8K] = super::super::vec_dot::cast_blocks(&a, nb);
        assert_bitexact(case, vec_dot_iq2_xs_q8_k_best(1024, x, y), expected);
    }

    #[test]
    fn ggml_crossval_dot_iq2s_neon_mb() {
        let case = "IQ2_S x Q8_K NEON mb dot";
        let Some((w, a, expected)) = load_case(
            case,
            "iq2s_mb_weights.bin",
            "iq2s_mb_activations.bin",
            "iq2s_mb_ggml_dot.bin",
        ) else {
            return;
        };
        let nb = 1024 / 256;
        let x: &[BlockIQ2S] = super::super::vec_dot::cast_blocks(&w, nb);
        let y: &[BlockQ8K] = super::super::vec_dot::cast_blocks(&a, nb);
        assert_bitexact(case, vec_dot_iq2_s_q8_k_best(1024, x, y), expected);
    }

    #[test]
    fn ggml_crossval_dot_iq3xxs_neon_mb() {
        let case = "IQ3_XXS x Q8_K NEON mb dot";
        let Some((w, a, expected)) = load_case(
            case,
            "iq3xxs_mb_weights.bin",
            "iq3xxs_mb_activations.bin",
            "iq3xxs_mb_ggml_dot.bin",
        ) else {
            return;
        };
        let nb = 1024 / 256;
        let x: &[BlockIQ3XXS] = super::super::vec_dot::cast_blocks(&w, nb);
        let y: &[BlockQ8K] = super::super::vec_dot::cast_blocks(&a, nb);
        assert_bitexact(case, vec_dot_iq3_xxs_q8_k_best(1024, x, y), expected);
    }

    #[test]
    fn ggml_crossval_dot_iq3s_neon_mb() {
        let case = "IQ3_S x Q8_K NEON mb dot";
        let Some((w, a, expected)) = load_case(
            case,
            "iq3s_mb_weights.bin",
            "iq3s_mb_activations.bin",
            "iq3s_mb_ggml_dot.bin",
        ) else {
            return;
        };
        let nb = 1024 / 256;
        let x: &[BlockIQ3S] = super::super::vec_dot::cast_blocks(&w, nb);
        let y: &[BlockQ8K] = super::super::vec_dot::cast_blocks(&a, nb);
        assert_bitexact(case, vec_dot_iq3_s_q8_k_best(1024, x, y), expected);
    }

    #[test]
    fn ggml_crossval_dot_iq4xs_neon() {
        let case = "IQ4_XS x Q8_K NEON dot";
        let Some((w, a, expected)) = load_case(
            case,
            "iq4xs_quantized.bin",
            "iq4xs_q8k_activations.bin",
            "iq4xs_ggml_dot.bin",
        ) else {
            return;
        };
        let nb = 256 / 256;
        let x: &[BlockIQ4XS] = super::super::vec_dot::cast_blocks(&w, nb);
        let y: &[BlockQ8K] = super::super::vec_dot::cast_blocks(&a, nb);
        assert_bitexact(case, vec_dot_iq4_xs_q8_k_best(256, x, y), expected);
    }

    #[test]
    fn ggml_crossval_dot_iq4xs_neon_mb() {
        let case = "IQ4_XS x Q8_K NEON mb dot";
        let Some((w, a, expected)) = load_case(
            case,
            "iq4xs_mb_weights.bin",
            "iq4xs_mb_activations.bin",
            "iq4xs_mb_ggml_dot.bin",
        ) else {
            return;
        };
        let nb = 1024 / 256;
        let x: &[BlockIQ4XS] = super::super::vec_dot::cast_blocks(&w, nb);
        let y: &[BlockQ8K] = super::super::vec_dot::cast_blocks(&a, nb);
        // the integer-sub-block-scale class: the NEON multiplies (ls-32)
        // into the i32 sums (exact) while the generic folds it into an
        // f32 scale per sub-block -- this mb fixture witnesses the class
        // at 1 ulp (the same divergence ggml's own arch fold takes; the
        // vec_dot.rs crossval comment documents the fixture). 1e-4, the
        // vs-scalar test's measured-band gate.
        assert_band(case, vec_dot_iq4_xs_q8_k_best(1024, x, y), expected, 1e-4);
    }

    #[test]
    fn ggml_crossval_dot_iq4nl_neon() {
        let case = "IQ4_NL x Q8_0 NEON dot";
        let Some((w, a, expected)) = load_case(
            case,
            "iq4nl_quantized.bin",
            "iq4nl_q8_0_activations.bin",
            "iq4nl_ggml_dot.bin",
        ) else {
            return;
        };
        let nb = 256 / 32;
        let x: &[BlockIQ4NL] = super::super::vec_dot::cast_blocks(&w, nb);
        let y: &[BlockQ8_0] = super::super::vec_dot::cast_blocks(&a, nb);
        // single block: the pair loop does not run; the scalar tail covers
        // it -- bit-exact.
        assert_bitexact(case, vec_dot_iq4_nl_q8_0_best(256, x, y), expected);
    }

    #[test]
    fn ggml_crossval_dot_iq4nl_neon_mb() {
        let case = "IQ4_NL x Q8_0 NEON mb dot";
        let Some((w, a, expected)) = load_case(
            case,
            "iq4nl_mb_weights.bin",
            "iq4nl_mb_activations.bin",
            "iq4nl_mb_ggml_dot.bin",
        ) else {
            return;
        };
        let nb = 1024 / 32;
        let x: &[BlockIQ4NL] = super::super::vec_dot::cast_blocks(&w, nb);
        let y: &[BlockQ8_0] = super::super::vec_dot::cast_blocks(&a, nb);
        // the pair-accumulator class: two blocks per f32 term vs the
        // generic's per-block adds (measured <=1.6e-4 band at k=11008;
        // 1e-3 gate, the vs-scalar test's tolerance)
        assert_band(case, vec_dot_iq4_nl_q8_0_best(1024, x, y), expected, 1e-3);
    }
}

#[cfg(test)]
mod tests_support {
    use super::super::blocks::{
        BlockIQ1M, BlockIQ1S, BlockIQ2S, BlockIQ2XS, BlockIQ2XXS, BlockIQ3S, BlockIQ3XXS,
        BlockIQ4NL, BlockIQ4XS, BlockQ8K, BlockQ8_0,
    };

    pub struct Rng(pub u64);
    impl Rng {
        pub fn new(seed: u64) -> Self {
            Rng(seed | 1)
        }
        pub fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545F4914F6CDD1D)
        }
        pub fn byte(&mut self) -> u8 {
            (self.next_u64() >> 32) as u8
        }
        pub fn i8(&mut self) -> i8 {
            (self.next_u64() >> 32) as i8
        }
        pub fn f16_scale(&mut self) -> u16 {
            let v = 0.001 + (self.next_u64() % 10_000) as f32 / 10_000.0 * 0.1;
            super::super::helpers::f32_to_f16(v)
        }
    }

    pub fn make_iq4nl(rng: &mut Rng) -> BlockIQ4NL {
        BlockIQ4NL {
            d: rng.f16_scale(),
            qs: [(); 16].map(|_| rng.byte()),
        }
    }

    pub fn make_q8_0(rng: &mut Rng) -> BlockQ8_0 {
        BlockQ8_0 {
            d: rng.f16_scale(),
            qs: [(); 32].map(|_| rng.i8()),
        }
    }

    pub fn make_q8k(rng: &mut Rng) -> BlockQ8K {
        let mut qs = [0i8; 256];
        for q in qs.iter_mut() {
            *q = rng.i8();
        }
        let mut bsums = [0i16; 16];
        for (j, b) in bsums.iter_mut().enumerate() {
            *b = qs[j * 16..j * 16 + 16].iter().map(|&v| v as i16).sum();
        }
        let d = 0.5 + (rng.next_u64() % 1000) as f32 / 1000.0;
        BlockQ8K { d, qs, bsums }
    }

    pub fn make_iq4xs(rng: &mut Rng) -> BlockIQ4XS {
        BlockIQ4XS {
            d: rng.f16_scale(),
            scales_h: (rng.next_u64() >> 32) as u16,
            scales_l: [(); 4].map(|_| rng.byte()),
            qs: [(); 128].map(|_| rng.byte()),
        }
    }

    pub fn make_iq2xxs(rng: &mut Rng) -> BlockIQ2XXS {
        BlockIQ2XXS {
            d: rng.f16_scale(),
            qs: [(); 32].map(|_| (rng.next_u64() >> 32) as u16),
        }
    }

    pub fn make_iq2xs(rng: &mut Rng) -> BlockIQ2XS {
        BlockIQ2XS {
            d: rng.f16_scale(),
            qs: [(); 32].map(|_| (rng.next_u64() >> 32) as u16),
            scales: [(); 8].map(|_| rng.byte()),
        }
    }

    pub fn make_iq2s(rng: &mut Rng) -> BlockIQ2S {
        BlockIQ2S {
            d: rng.f16_scale(),
            qs: [(); 64].map(|_| rng.byte()),
            qh: [(); 8].map(|_| rng.byte()),
            scales: [(); 8].map(|_| rng.byte()),
        }
    }

    pub fn make_iq3xxs(rng: &mut Rng) -> BlockIQ3XXS {
        BlockIQ3XXS {
            d: rng.f16_scale(),
            qs: [(); 96].map(|_| rng.byte()),
        }
    }

    pub fn make_iq3s(rng: &mut Rng) -> BlockIQ3S {
        BlockIQ3S {
            d: rng.f16_scale(),
            qs: [(); 64].map(|_| rng.byte()),
            qh: [(); 8].map(|_| rng.byte()),
            signs: [(); 32].map(|_| rng.byte()),
            scales: [(); 4].map(|_| rng.byte()),
        }
    }

    pub fn make_iq1s(rng: &mut Rng) -> BlockIQ1S {
        BlockIQ1S {
            d: rng.f16_scale(),
            qs: [(); 32].map(|_| rng.byte()),
            qh: [(); 8].map(|_| (rng.next_u64() >> 32) as u16),
        }
    }

    /// The iq1_m block scale is GATHERED from the four scale u16s' high
    /// nibbles (the iq1m_scale_t union) -- the high nibbles must form a
    /// valid f16 (fully random bytes can gather into an f16 NaN, which
    /// NaN-poisons both arms; the low 12 bits of each u16 carry the 3-bit
    /// ls values and stay random).
    pub fn make_iq1m(rng: &mut Rng) -> BlockIQ1M {
        let sb = rng.f16_scale();
        let mut scales = [0u8; 8];
        for k in 0..4usize {
            let lo = ((rng.next_u64() >> 32) as u16) & 0x0fff;
            let sc_k = lo | (((sb >> (4 * k as u32)) & 0xf) as u16) << 12;
            scales[k * 2..k * 2 + 2].copy_from_slice(&sc_k.to_le_bytes());
        }
        BlockIQ1M {
            qs: [(); 32].map(|_| rng.byte()),
            qh: [(); 16].map(|_| rng.byte()),
            scales,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::blocks::{
        BlockIQ1M, BlockIQ1S, BlockIQ2S, BlockIQ2XS, BlockIQ2XXS, BlockIQ3S, BlockIQ3XXS,
        BlockIQ4NL, BlockIQ4XS, BlockQ8K, BlockQ8_0,
    };
    use super::tests_support::{
        make_iq1m, make_iq1s, make_iq2s, make_iq2xs, make_iq2xxs, make_iq3s, make_iq3xxs,
        make_iq4nl, make_iq4xs, make_q8_0, make_q8k, Rng,
    };
    use super::*;

    fn check_close(got: f32, want: f32, tol: f32, ctx: &str) {
        assert!(
            (got - want).abs() <= tol * want.abs().max(1.0),
            "{ctx}: NEON={got} scalar={want} (|diff|={}, tol*max(1,|ref|)={})",
            (got - want).abs(),
            tol * want.abs().max(1.0)
        );
    }

    #[test]
    fn test_iq4nl_q8_0_neon_matches_scalar() {
        let mut rng = Rng::new(0x14A1C);
        for k in [32usize, 33 * 32, 4096, 11008] {
            let x: Vec<BlockIQ4NL> = (0..k / 32).map(|_| make_iq4nl(&mut rng)).collect();
            let y: Vec<BlockQ8_0> = (0..k / 32).map(|_| make_q8_0(&mut rng)).collect();
            let want = super::super::vec_dot::vec_dot_iq4_nl_q8_0(k, &x, &y);
            let got = vec_dot_iq4_nl_q8_0_best(k, &x, &y);
            // 1e-3: the pair accumulator folds TWO blocks per f32 term while
            // the scalar adds per block; rel-to-result inflates on
            // near-cancelling draws (measured band <=1.6e-4 over 16 seed
            // draws, worst at |result|=3.6 k=11008 -- the q5_K
            // dmin-cancellation class). Integer-exact in the quantized
            // domain; a real decode bug (LUT index / nibble plane swap) is
            // percent-level.
            check_close(got, want, 1e-3, &format!("iq4_nl x q8_0 k={k}"));
        }
    }

    #[test]
    fn test_iq4xs_q8k_neon_matches_scalar() {
        let mut rng = Rng::new(0x4A1C5);
        for k in [256usize, 512, 4096, 11008] {
            let x: Vec<BlockIQ4XS> = (0..k / 256).map(|_| make_iq4xs(&mut rng)).collect();
            let y: Vec<BlockQ8K> = (0..k / 256).map(|_| make_q8k(&mut rng)).collect();
            let want = super::super::vec_dot::vec_dot_iq4_xs_q8_k(k, &x, &y);
            let got = vec_dot_iq4_xs_q8_k_best(k, &x, &y);
            // 1e-4: both sides take ONE f32 term per 256-block (integer i32
            // sums inside); the class is the integer sub-block scale (NEON,
            // exact) vs the scalar's per-sub-block f32 (d*(ls-32)) rounding,
            // and rel-to-result inflates on small draws (measured band
            // <=1.9e-5 over 16 seed draws, worst at |result|=210 -- the
            // q4_K/q6_K scale-rounding class one decade up). A real decode
            // bug (scale nibble / LUT index) is percent-level.
            check_close(got, want, 1e-4, &format!("iq4_xs x q8_K k={k}"));
        }
    }

    #[test]
    fn test_iq2xxs_q8k_neon_matches_scalar() {
        let mut rng = Rng::new(0x2C0DE);
        for k in [256usize, 512, 4096, 11008] {
            let x: Vec<BlockIQ2XXS> = (0..k / 256).map(|_| make_iq2xxs(&mut rng)).collect();
            let y: Vec<BlockQ8K> = (0..k / 256).map(|_| make_q8k(&mut rng)).collect();
            let want = super::super::vec_dot::vec_dot_iq2_xxs_q8_k(k, &x, &y);
            let got = vec_dot_iq2_xxs_q8_k_best(k, &x, &y);
            // 1e-6 (measured BIT-EXACT: band 0.0 over 16 seed draws x 4 k):
            // both forms' integer sums are bounded below 2^24 (grid bytes
            // are 2-bit values, q8 is i8, scales 2b+1 <= 31 -> every f32
            // intermediate is an exact half-integer), so the NEON's
            // (0.5+ls) f32 scaling x 0.25 epilogue rounds identically to
            // the scalar's odd-ls integer scaling x 0.125 (a power-of-2
            // rescale of the same rounding). The 1e-6 gate keeps the
            // assert robust while staying far below decode-bug
            // percent-level errors (found in-round: the first version
            // walked q8 at ib32*64 instead of ib32*32 -- an OOB read
            // past the 256-byte block, caught by this gate at 0.62-42x).
            check_close(got, want, 1e-6, &format!("iq2_xxs x q8_K k={k}"));
        }
    }

    #[test]
    fn test_iq2xs_q8k_neon_matches_scalar() {
        let mut rng = Rng::new(0x2A2A5);
        for k in [256usize, 512, 4096, 11008] {
            let x: Vec<BlockIQ2XS> = (0..k / 256).map(|_| make_iq2xs(&mut rng)).collect();
            let y: Vec<BlockQ8K> = (0..k / 256).map(|_| make_q8k(&mut rng)).collect();
            let want = super::super::vec_dot::vec_dot_iq2_xs_q8_k(k, &x, &y);
            let got = vec_dot_iq2_xs_q8_k_best(k, &x, &y);
            // 1e-6 (measured BIT-EXACT: band 0.0 over 16 seed draws x 4 k,
            // the iq2_xxs class -- both sides take ONE f32 term per block
            // over integer i32 sums bounded below 2^24). The gate stays
            // far below decode-bug percent-level errors.
            check_close(got, want, 1e-6, &format!("iq2_xs x q8_K k={k}"));
        }
    }

    #[test]
    fn test_iq2s_q8k_neon_matches_scalar() {
        let mut rng = Rng::new(0x25255);
        for k in [256usize, 512, 4096, 11008] {
            let x: Vec<BlockIQ2S> = (0..k / 256).map(|_| make_iq2s(&mut rng)).collect();
            let y: Vec<BlockQ8K> = (0..k / 256).map(|_| make_q8k(&mut rng)).collect();
            let want = super::super::vec_dot::vec_dot_iq2_s_q8_k(k, &x, &y);
            let got = vec_dot_iq2_s_q8_k_best(k, &x, &y);
            // 1e-6 (probe-measured; the iq2_xxs class -- integer i32 sums
            // bounded below 2^24, one f32 term per block on both sides).
            check_close(got, want, 1e-6, &format!("iq2_s x q8_K k={k}"));
        }
    }

    #[test]
    fn test_iq3xxs_q8k_neon_matches_scalar() {
        let mut rng = Rng::new(0x3C0DE);
        for k in [256usize, 512, 4096, 11008] {
            let x: Vec<BlockIQ3XXS> = (0..k / 256).map(|_| make_iq3xxs(&mut rng)).collect();
            let y: Vec<BlockQ8K> = (0..k / 256).map(|_| make_q8k(&mut rng)).collect();
            let want = super::super::vec_dot::vec_dot_iq3_xxs_q8_k(k, &x, &y);
            let got = vec_dot_iq3_xxs_q8_k_best(k, &x, &y);
            // 1e-6 (measured band from the probe; the iq2_xxs class: the
            // per-group f32 (0.5+ls) scaling x 0.5 epilogue vs the scalar's
            // odd-ls integer scaling x 0.25 -- both exact when the integer
            // magnitudes stay below 2^24, which the 3-bit grid values and
            // i8 q8 guarantee).
            check_close(got, want, 1e-6, &format!("iq3_xxs x q8_K k={k}"));
        }
    }

    #[test]
    fn test_iq3s_q8k_neon_matches_scalar() {
        let mut rng = Rng::new(0x35555);
        for k in [256usize, 512, 4096, 11008] {
            let x: Vec<BlockIQ3S> = (0..k / 256).map(|_| make_iq3s(&mut rng)).collect();
            let y: Vec<BlockQ8K> = (0..k / 256).map(|_| make_q8k(&mut rng)).collect();
            let want = super::super::vec_dot::vec_dot_iq3_s_q8_k(k, &x, &y);
            let got = vec_dot_iq3_s_q8_k_best(k, &x, &y);
            // 1e-6 (probe-measured; the iq2_xxs class -- integer i32 sums
            // bounded below 2^24, one f32 term per block on both sides).
            check_close(got, want, 1e-6, &format!("iq3_s x q8_K k={k}"));
        }
    }

    #[test]
    fn test_iq1s_q8k_neon_matches_scalar() {
        let mut rng = Rng::new(0x1515C);
        for k in [256usize, 512, 4096, 11008] {
            let x: Vec<BlockIQ1S> = (0..k / 256).map(|_| make_iq1s(&mut rng)).collect();
            let y: Vec<BlockQ8K> = (0..k / 256).map(|_| make_q8k(&mut rng)).collect();
            let want = super::super::vec_dot::vec_dot_iq1_s_q8_k(k, &x, &y);
            let got = vec_dot_iq1_s_q8_k_best(k, &x, &y);
            // 1e-6 (probe-measured; bit-exact class -- all integer parts
            // bounded below 2^24 and the delta product is a power-of-2
            // scale, so both sides' single f32 add rounds identically).
            check_close(got, want, 1e-6, &format!("iq1_s x q8_K k={k}"));
        }
    }

    #[test]
    fn test_iq1m_q8k_neon_matches_scalar() {
        let mut rng = Rng::new(0x1D0E5);
        for k in [256usize, 512, 4096, 11008] {
            let x: Vec<BlockIQ1M> = (0..k / 256).map(|_| make_iq1m(&mut rng)).collect();
            let y: Vec<BlockQ8K> = (0..k / 256).map(|_| make_q8k(&mut rng)).collect();
            let want = super::super::vec_dot::vec_dot_iq1_m_q8_k(k, &x, &y);
            let got = vec_dot_iq1_m_q8_k_best(k, &x, &y);
            // 1e-6 (probe-measured; bit-exact class -- integer i32 lanes
            // bounded below 2^24, the delta product a power-of-2 scale, one
            // f32 add on both sides).
            check_close(got, want, 1e-6, &format!("iq1_m x q8_K k={k}"));
        }
    }
}

/// Release-mode perf probe, the ggml/bench.rs convention:
/// cargo test --package tempura-kernels --release --lib -- --ignored --nocapture bench_iq4_round3
///
/// NEON vs the scalar registry at decode shapes, single-threaded direct
/// kernel calls (no pool). GB/s = weight-block bytes per dot / time
/// (IQ4_NL 18 B/32 elems, IQ4_XS 136 B/256 elems).
#[cfg(test)]
mod bench_round3 {
    use super::super::blocks::{
        BlockIQ1M, BlockIQ1S, BlockIQ2S, BlockIQ2XS, BlockIQ2XXS, BlockIQ3S, BlockIQ3XXS,
        BlockIQ4NL, BlockIQ4XS, BlockQ8K, BlockQ8_0,
    };
    use super::tests_support::{
        make_iq1m, make_iq1s, make_iq2s, make_iq2xs, make_iq2xxs, make_iq3s, make_iq3xxs,
        make_iq4nl, make_iq4xs, make_q8_0, make_q8k, Rng,
    };
    use super::{
        vec_dot_iq1_m_q8_k_best, vec_dot_iq1_s_q8_k_best, vec_dot_iq2_s_q8_k_best,
        vec_dot_iq2_xs_q8_k_best, vec_dot_iq2_xxs_q8_k_best, vec_dot_iq3_s_q8_k_best,
        vec_dot_iq3_xxs_q8_k_best, vec_dot_iq4_nl_q8_0_best, vec_dot_iq4_xs_q8_k_best,
    };
    use std::time::Instant;

    fn bench<F: Fn() -> f32>(label: &str, weight_bytes: f64, iters: usize, f: F) -> f64 {
        let mut sink = 0.0f32;
        for _ in 0..iters / 10 {
            sink += f();
        }
        let start = Instant::now();
        for _ in 0..iters {
            sink += f();
        }
        let ns = start.elapsed().as_secs_f64() * 1e9 / iters as f64;
        let gbps = weight_bytes / ns;
        println!("{label}: {ns:>9.1} ns/dot, {gbps:6.2} GB/s weights (sink {sink:.3})");
        ns
    }

    #[test]
    #[ignore = "perf probe: run in --release"]
    fn bench_round3() {
        for k in [4096usize, 11008] {
            let mut rng = Rng::new(0xB3D4C0DE);
            let xnl: Vec<BlockIQ4NL> = (0..k / 32).map(|_| make_iq4nl(&mut rng)).collect();
            let ynl: Vec<BlockQ8_0> = (0..k / 32).map(|_| make_q8_0(&mut rng)).collect();
            let xxs: Vec<BlockIQ4XS> = (0..k / 256).map(|_| make_iq4xs(&mut rng)).collect();
            let yxs: Vec<BlockQ8K> = (0..k / 256).map(|_| make_q8k(&mut rng)).collect();
            let iters = 500;

            let s = bench(
                &format!("iq4_nl scalar  k={k}"),
                (k / 32) as f64 * 18.0,
                iters,
                || super::super::vec_dot::vec_dot_iq4_nl_q8_0(k, &xnl, &ynl),
            );
            let n = bench(
                &format!("iq4_nl NEON    k={k}"),
                (k / 32) as f64 * 18.0,
                iters,
                || vec_dot_iq4_nl_q8_0_best(k, &xnl, &ynl),
            );
            println!("iq4_nl speedup k={k}: {:.2}x", s / n);

            let s = bench(
                &format!("iq4_xs scalar  k={k}"),
                (k / 256) as f64 * 136.0,
                iters,
                || super::super::vec_dot::vec_dot_iq4_xs_q8_k(k, &xxs, &yxs),
            );
            let n = bench(
                &format!("iq4_xs NEON    k={k}"),
                (k / 256) as f64 * 136.0,
                iters,
                || vec_dot_iq4_xs_q8_k_best(k, &xxs, &yxs),
            );
            println!("iq4_xs speedup k={k}: {:.2}x", s / n);

            let xxxs: Vec<BlockIQ2XXS> = (0..k / 256).map(|_| make_iq2xxs(&mut rng)).collect();
            let yxxs: Vec<BlockQ8K> = (0..k / 256).map(|_| make_q8k(&mut rng)).collect();
            let s = bench(
                &format!("iq2_xxs scalar  k={k}"),
                (k / 256) as f64 * 66.0,
                iters,
                || super::super::vec_dot::vec_dot_iq2_xxs_q8_k(k, &xxxs, &yxxs),
            );
            let n = bench(
                &format!("iq2_xxs NEON    k={k}"),
                (k / 256) as f64 * 66.0,
                iters,
                || vec_dot_iq2_xxs_q8_k_best(k, &xxxs, &yxxs),
            );
            println!("iq2_xxs speedup k={k}: {:.2}x", s / n);

            let xs: Vec<BlockIQ2XS> = (0..k / 256).map(|_| make_iq2xs(&mut rng)).collect();
            let yxs2: Vec<BlockQ8K> = (0..k / 256).map(|_| make_q8k(&mut rng)).collect();
            let s = bench(
                &format!("iq2_xs  scalar  k={k}"),
                (k / 256) as f64 * 74.0,
                iters,
                || super::super::vec_dot::vec_dot_iq2_xs_q8_k(k, &xs, &yxs2),
            );
            let n = bench(
                &format!("iq2_xs  NEON    k={k}"),
                (k / 256) as f64 * 74.0,
                iters,
                || vec_dot_iq2_xs_q8_k_best(k, &xs, &yxs2),
            );
            println!("iq2_xs  speedup k={k}: {:.2}x", s / n);

            let x2s: Vec<BlockIQ2S> = (0..k / 256).map(|_| make_iq2s(&mut rng)).collect();
            let y2s: Vec<BlockQ8K> = (0..k / 256).map(|_| make_q8k(&mut rng)).collect();
            let s = bench(
                &format!("iq2_s   scalar  k={k}"),
                (k / 256) as f64 * 82.0,
                iters,
                || super::super::vec_dot::vec_dot_iq2_s_q8_k(k, &x2s, &y2s),
            );
            let n = bench(
                &format!("iq2_s   NEON    k={k}"),
                (k / 256) as f64 * 82.0,
                iters,
                || vec_dot_iq2_s_q8_k_best(k, &x2s, &y2s),
            );
            println!("iq2_s   speedup k={k}: {:.2}x", s / n);

            let x3x: Vec<BlockIQ3XXS> = (0..k / 256).map(|_| make_iq3xxs(&mut rng)).collect();
            let y3x: Vec<BlockQ8K> = (0..k / 256).map(|_| make_q8k(&mut rng)).collect();
            let s = bench(
                &format!("iq3_xxs scalar  k={k}"),
                (k / 256) as f64 * 98.0,
                iters,
                || super::super::vec_dot::vec_dot_iq3_xxs_q8_k(k, &x3x, &y3x),
            );
            let n = bench(
                &format!("iq3_xxs NEON    k={k}"),
                (k / 256) as f64 * 98.0,
                iters,
                || vec_dot_iq3_xxs_q8_k_best(k, &x3x, &y3x),
            );
            println!("iq3_xxs speedup k={k}: {:.2}x", s / n);

            let x3s: Vec<BlockIQ3S> = (0..k / 256).map(|_| make_iq3s(&mut rng)).collect();
            let y3s: Vec<BlockQ8K> = (0..k / 256).map(|_| make_q8k(&mut rng)).collect();
            let s = bench(
                &format!("iq3_s   scalar  k={k}"),
                (k / 256) as f64 * 110.0,
                iters,
                || super::super::vec_dot::vec_dot_iq3_s_q8_k(k, &x3s, &y3s),
            );
            let n = bench(
                &format!("iq3_s   NEON    k={k}"),
                (k / 256) as f64 * 110.0,
                iters,
                || vec_dot_iq3_s_q8_k_best(k, &x3s, &y3s),
            );
            println!("iq3_s   speedup k={k}: {:.2}x", s / n);

            let x1s: Vec<BlockIQ1S> = (0..k / 256).map(|_| make_iq1s(&mut rng)).collect();
            let y1s: Vec<BlockQ8K> = (0..k / 256).map(|_| make_q8k(&mut rng)).collect();
            let s = bench(
                &format!("iq1_s   scalar  k={k}"),
                (k / 256) as f64 * 50.0,
                iters,
                || super::super::vec_dot::vec_dot_iq1_s_q8_k(k, &x1s, &y1s),
            );
            let n = bench(
                &format!("iq1_s   NEON    k={k}"),
                (k / 256) as f64 * 50.0,
                iters,
                || vec_dot_iq1_s_q8_k_best(k, &x1s, &y1s),
            );
            println!("iq1_s   speedup k={k}: {:.2}x", s / n);

            let x1m: Vec<BlockIQ1M> = (0..k / 256).map(|_| make_iq1m(&mut rng)).collect();
            let y1m: Vec<BlockQ8K> = (0..k / 256).map(|_| make_q8k(&mut rng)).collect();
            let s = bench(
                &format!("iq1_m   scalar  k={k}"),
                (k / 256) as f64 * 56.0,
                iters,
                || super::super::vec_dot::vec_dot_iq1_m_q8_k(k, &x1m, &y1m),
            );
            let n = bench(
                &format!("iq1_m   NEON    k={k}"),
                (k / 256) as f64 * 56.0,
                iters,
                || vec_dot_iq1_m_q8_k_best(k, &x1m, &y1m),
            );
            println!("iq1_m   speedup k={k}: {:.2}x", s / n);
        }
    }
}
