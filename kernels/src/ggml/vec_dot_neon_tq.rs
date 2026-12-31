//! NEON+dotprod vec_dot ports for the TQ1_0/TQ2_0 ternary and MXFP4/NVFP4
//! micro-FP families -- issue #47 shard b (the quants_llama.rs alias surface
//! was rounds 1-2; these four formats dispatch through ggml/vec_dot.rs's
//! arch-neutral scalar match and are wired at mul_mat's `vec_dot_best` seam).
//!
//! Translation source: llama.cpp ggml-cpu/arch/arm/quants.c @ 279ba5e94 (the
//! pinned crossval checkout), `__ARM_NEON` + `__ARM_FEATURE_DOTPROD` branches
//! of ggml_vec_dot_tq2_0_q8_K / ggml_vec_dot_tq1_0_q8_K /
//! ggml_vec_dot_mxfp4_q8_0 / ggml_vec_dot_nvfp4_q8_0. NOTE (found while
//! porting, 2026-12-25): the #47 scoping note said llama.cpp has NO arch
//! branch for TQ1_0/TQ2_0 -- it does (quants.c:1807/:1630, full NEON+dotprod
//! paths with the bsums centering trick); all four kernels below are direct
//! translations of the C branches, which is the stronger precedent anyway.
//!
//! Correctness oracle: the scalar generics in ggml/vec_dot.rs (C-vector-gated
//! bit-exact against ggml's own generic kernels, tests-ggml tq*/mxfp4*/nvfp4*
//! vectors). TQ2_0/TQ1_0 preserve the generic's per-block f32 op order
//! exactly, so they are BIT-EXACT against both the scalar and the C vectors
//! (no reassociation tolerance). mxfp4 pairs blocks (`sumf += a + b`) and
//! nvfp4 keeps 4 sub-block lanes fused across blocks -- both reassociate the
//! f32 tail exactly as llama.cpp's own NEON branches do; the gates measure
//! that band and document it (integer-exact in the quantized domain; a real
//! decode bug is percent-level).
//!
//! Structure follows the round-2 pattern (quants_llama_neon.rs): each kernel
//! is a `#[target_feature(enable = "neon,dotprod")]` inner fn behind a plain
//! entry point that runtime-detects `dotprod` and falls back to the scalar
//! generic. Every aarch64 core that matters (Cortex-X925/A725) has dotprod;
//! the fallback keeps older cores correct.

use super::blocks::{BlockMxfp4, BlockNvfp4, BlockQ8K, BlockQ8_0, BlockTQ1_0, BlockTQ2_0};
use super::helpers::{e8m0_to_f32_half, f16_to_f32, ue4m3_to_f32};

const QK_K: usize = 256;

// -- ggml_vec_dot_tq2_0_q8_K -- arm/quants.c ggml_vec_dot_tq2_0_q8_K (NEON+DOTPROD) --

/// NEON + dotprod kernel. Translated from llama.cpp
/// ggml-cpu/arch/arm/quants.c, `#if defined(__ARM_NEON)` branch of
/// ggml_vec_dot_tq2_0_q8_K.
///
/// The raw 2-bit planes (0..3) are SDOT-ed against the stride-mapped q8_K
/// lanes (byte m of each 32-byte group carries elements group_base + l*32 +
/// m at bit-pair l -- the ggml pack geometry the scalar generic documents),
/// and the `-1` trit centering is folded into ONE per-block subtraction of
/// sum(y), read from the precomputed bsums field:
/// `sumi -= vpaddlq_s16(ysum0 + ysum1)` -- dot((raw-1), y) == dot(raw, y) -
/// sum(y), integer-identical to the scalar's per-element form.
///
/// BIT-EXACT vs the scalar generic: the per-block f32 op order is preserved
/// (one i32 -> f32 convert, one multiply by `d = y.d * f16(x.d)`, one add
/// into sumf), so the kernel matches both the scalar and the tests-ggml C
/// vectors with zero reassociation tolerance.
#[target_feature(enable = "neon,dotprod")]
unsafe fn vec_dot_tq2_0_q8_k_neon(n: usize, x: &[BlockTQ2_0], y: &[BlockQ8K]) -> f32 {
    use std::arch::aarch64::*;

    let nb = n / QK_K;

    let m3 = vdupq_n_u8(3);

    let mut sumf = 0.0f32;

    for i in 0..nb {
        let mut sumi0 = vdupq_n_s32(0);
        let mut sumi1 = vdupq_n_s32(0);

        let qs = x[i].qs.as_ptr();
        let q8 = y[i].qs.as_ptr();

        for j in [0usize, 32] {
            let qx0 = vld1q_u8(qs.add(j));
            let qx1 = vld1q_u8(qs.add(j + 16));
            let qx2 = vshrq_n_u8(qx0, 2);
            let qx3 = vshrq_n_u8(qx1, 2);
            let qx4 = vshrq_n_u8(qx0, 4);
            let qx5 = vshrq_n_u8(qx1, 4);
            let qx6 = vshrq_n_u8(qx0, 6);
            let qx7 = vshrq_n_u8(qx1, 6);

            let sqx0 = vreinterpretq_s8_u8(vandq_u8(qx0, m3));
            let sqx1 = vreinterpretq_s8_u8(vandq_u8(qx1, m3));
            let sqx2 = vreinterpretq_s8_u8(vandq_u8(qx2, m3));
            let sqx3 = vreinterpretq_s8_u8(vandq_u8(qx3, m3));
            let sqx4 = vreinterpretq_s8_u8(vandq_u8(qx4, m3));
            let sqx5 = vreinterpretq_s8_u8(vandq_u8(qx5, m3));
            let sqx6 = vreinterpretq_s8_u8(vandq_u8(qx6, m3));
            let sqx7 = vreinterpretq_s8_u8(vandq_u8(qx7, m3));

            let qy0 = vld1q_s8(q8.add(j * 4));
            let qy1 = vld1q_s8(q8.add(j * 4 + 16));
            let qy2 = vld1q_s8(q8.add(j * 4 + 32));
            let qy3 = vld1q_s8(q8.add(j * 4 + 48));
            let qy4 = vld1q_s8(q8.add(j * 4 + 64));
            let qy5 = vld1q_s8(q8.add(j * 4 + 80));
            let qy6 = vld1q_s8(q8.add(j * 4 + 96));
            let qy7 = vld1q_s8(q8.add(j * 4 + 112));

            sumi0 = vdotq_s32(sumi0, sqx0, qy0);
            sumi1 = vdotq_s32(sumi1, sqx1, qy1);
            sumi0 = vdotq_s32(sumi0, sqx2, qy2);
            sumi1 = vdotq_s32(sumi1, sqx3, qy3);
            sumi0 = vdotq_s32(sumi0, sqx4, qy4);
            sumi1 = vdotq_s32(sumi1, sqx5, qy5);
            sumi0 = vdotq_s32(sumi0, sqx6, qy6);
            sumi1 = vdotq_s32(sumi1, sqx7, qy7);
        }

        let ysum0 = vld1q_s16(y[i].bsums.as_ptr());
        let ysum1 = vld1q_s16(y[i].bsums.as_ptr().add(8));

        let d = y[i].d * f16_to_f32(x[i].d);

        sumi0 = vaddq_s32(sumi0, sumi1);
        sumi0 = vsubq_s32(sumi0, vpaddlq_s16(vaddq_s16(ysum0, ysum1)));

        sumf += vaddvq_s32(sumi0) as f32 * d;
    }

    sumf
}

/// Arch entry point: runtime dotprod detection, scalar-generic fallback.
pub fn vec_dot_tq2_0_q8_k(n: usize, x: &[BlockTQ2_0], y: &[BlockQ8K]) -> f32 {
    assert_eq!(n % QK_K, 0);
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        unsafe { vec_dot_tq2_0_q8_k_neon(n, x, y) }
    } else {
        super::vec_dot::vec_dot_tq2_0_q8_k(n, x, y)
    }
}

// -- ggml_vec_dot_tq1_0_q8_K -- arm/quants.c ggml_vec_dot_tq1_0_q8_K (NEON+DOTPROD) --

/// The l-th trit of a TQ1_0 byte, as the C's halving-add form of the
/// scalar's fixed-point cascade `xi = ((q * 3^l mod 256) * 3) >> 8`:
/// `(q + (q >> 1)) >> 7 == floor(3q / 256)` in u8 (q = byte * 3^l mod 256,
/// the wrapping multiply below). Equal to the scalar for every q: 3q == 0
/// (mod 256) requires q == 0 (3 invertible mod 256), which is even, so the
/// halving add never drops a set bit that the scalar's u16 widen would keep.
#[inline(always)]
unsafe fn tq1_sxi(q: std::arch::aarch64::uint8x16_t) -> std::arch::aarch64::int8x16_t {
    use std::arch::aarch64::*;
    vreinterpretq_s8_u8(vshrq_n_u8(vhaddq_u8(q, vshrq_n_u8(q, 1)), 6))
}

/// NEON + dotprod kernel. Translated from llama.cpp
/// ggml-cpu/arch/arm/quants.c, `#if defined(__ARM_NEON)` branch of
/// ggml_vec_dot_tq1_0_q8_K.
///
/// The 5-trits-per-byte qs geometry (32 bytes covering elements l*32+m,
/// then 16 bytes covering 160+l*16+m) and the 4-byte qh tail (elements
/// 240+l*4+m via the replicated k_shift multiply) are the ggml pack
/// geometry the scalar generic documents; each l-plane is decoded through
/// the halving-add cascade above and SDOT-ed against the matching
/// contiguous 16-lane y chunk. Like tq2_0, the -1 centering folds into one
/// per-block bsums subtraction: dot((xi-1), y) == dot(xi, y) - sum(y),
/// integer-identical to the scalar's per-element form.
///
/// BIT-EXACT vs the scalar generic: per-block f32 op order preserved (one
/// i32 -> f32 convert, one multiply by d = f16(x.d) * y.d -- the scalar's
/// exact parenthesization -- one add into sumf).
#[target_feature(enable = "neon,dotprod")]
unsafe fn vec_dot_tq1_0_q8_k_neon(n: usize, x: &[BlockTQ1_0], y: &[BlockQ8K]) -> f32 {
    use std::arch::aarch64::*;

    let nb = n / QK_K;

    let k_shift: [u8; 16] = [1, 1, 1, 1, 3, 3, 3, 3, 9, 9, 9, 9, 27, 27, 27, 27];
    let shift = vld1q_u8(k_shift.as_ptr());

    let mut sumf = 0.0f32;

    for i in 0..nb {
        let mut sumi0 = vdupq_n_s32(0);
        let mut sumi1 = vdupq_n_s32(0);

        let qs = x[i].qs.as_ptr();
        let q8 = y[i].qs.as_ptr();

        // first 32 bytes: 5 trits per byte, elements 0..160
        {
            let qx0 = vld1q_u8(qs);
            let qx1 = vld1q_u8(qs.add(16));
            let qx2 = vmulq_u8(qx0, vdupq_n_u8(3));
            let qx3 = vmulq_u8(qx1, vdupq_n_u8(3));
            let qx4 = vmulq_u8(qx0, vdupq_n_u8(9));
            let qx5 = vmulq_u8(qx1, vdupq_n_u8(9));
            let qx6 = vmulq_u8(qx0, vdupq_n_u8(27));
            let qx7 = vmulq_u8(qx1, vdupq_n_u8(27));
            let qx8 = vmulq_u8(qx0, vdupq_n_u8(81));
            let qx9 = vmulq_u8(qx1, vdupq_n_u8(81));

            let sqx0 = tq1_sxi(qx0);
            let sqx1 = tq1_sxi(qx1);
            let sqx2 = tq1_sxi(qx2);
            let sqx3 = tq1_sxi(qx3);
            let sqx4 = tq1_sxi(qx4);
            let sqx5 = tq1_sxi(qx5);
            let sqx6 = tq1_sxi(qx6);
            let sqx7 = tq1_sxi(qx7);
            let sqx8 = tq1_sxi(qx8);
            let sqx9 = tq1_sxi(qx9);

            let qy0 = vld1q_s8(q8);
            let qy1 = vld1q_s8(q8.add(16));
            let qy2 = vld1q_s8(q8.add(32));
            let qy3 = vld1q_s8(q8.add(48));
            let qy4 = vld1q_s8(q8.add(64));
            let qy5 = vld1q_s8(q8.add(80));
            let qy6 = vld1q_s8(q8.add(96));
            let qy7 = vld1q_s8(q8.add(112));
            let qy8 = vld1q_s8(q8.add(128));
            let qy9 = vld1q_s8(q8.add(144));

            sumi0 = vdotq_s32(sumi0, sqx0, qy0);
            sumi1 = vdotq_s32(sumi1, sqx1, qy1);
            sumi0 = vdotq_s32(sumi0, sqx2, qy2);
            sumi1 = vdotq_s32(sumi1, sqx3, qy3);
            sumi0 = vdotq_s32(sumi0, sqx4, qy4);
            sumi1 = vdotq_s32(sumi1, sqx5, qy5);
            sumi0 = vdotq_s32(sumi0, sqx6, qy6);
            sumi1 = vdotq_s32(sumi1, sqx7, qy7);
            sumi0 = vdotq_s32(sumi0, sqx8, qy8);
            sumi1 = vdotq_s32(sumi1, sqx9, qy9);
        }

        // last 16 bytes (elements 160..240) + the 4 qh bytes (240..256):
        // qh is byte-replicated then multiplied by k_shift so lane 4l+m
        // carries qh[m] * 3^l -- the scalar's qh tail geometry.
        {
            let qx0 = vld1q_u8(qs.add(32));
            let qx1 = vmulq_u8(qx0, vdupq_n_u8(3));
            let qx2 = vmulq_u8(qx0, vdupq_n_u8(9));
            let qx3 = vmulq_u8(qx0, vdupq_n_u8(27));
            let qx4 = vmulq_u8(qx0, vdupq_n_u8(81));
            let qh = u32::from_le_bytes(x[i].qh);
            let qx5 = vmulq_u8(vreinterpretq_u8_u32(vdupq_n_u32(qh)), shift);

            let sqx0 = tq1_sxi(qx0);
            let sqx1 = tq1_sxi(qx1);
            let sqx2 = tq1_sxi(qx2);
            let sqx3 = tq1_sxi(qx3);
            let sqx4 = tq1_sxi(qx4);
            let sqx5 = tq1_sxi(qx5);

            let qy0 = vld1q_s8(q8.add(160));
            let qy1 = vld1q_s8(q8.add(176));
            let qy2 = vld1q_s8(q8.add(192));
            let qy3 = vld1q_s8(q8.add(208));
            let qy4 = vld1q_s8(q8.add(224));
            let qy5 = vld1q_s8(q8.add(240));

            sumi0 = vdotq_s32(sumi0, sqx0, qy0);
            sumi1 = vdotq_s32(sumi1, sqx1, qy1);
            sumi0 = vdotq_s32(sumi0, sqx2, qy2);
            sumi1 = vdotq_s32(sumi1, sqx3, qy3);
            sumi0 = vdotq_s32(sumi0, sqx4, qy4);
            sumi1 = vdotq_s32(sumi1, sqx5, qy5);
        }

        let ysum0 = vld1q_s16(y[i].bsums.as_ptr());
        let ysum1 = vld1q_s16(y[i].bsums.as_ptr().add(8));

        let d = f16_to_f32(x[i].d) * y[i].d;

        sumi0 = vaddq_s32(sumi0, sumi1);
        sumi0 = vsubq_s32(sumi0, vpaddlq_s16(vaddq_s16(ysum0, ysum1)));

        sumf += vaddvq_s32(sumi0) as f32 * d;
    }

    sumf
}

/// Arch entry point: runtime dotprod detection, scalar-generic fallback.
pub fn vec_dot_tq1_0_q8_k(n: usize, x: &[BlockTQ1_0], y: &[BlockQ8K]) -> f32 {
    assert_eq!(n % QK_K, 0);
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        unsafe { vec_dot_tq1_0_q8_k_neon(n, x, y) }
    } else {
        super::vec_dot::vec_dot_tq1_0_q8_k(n, x, y)
    }
}

// -- ggml_vec_dot_mxfp4_q8_0 -- arm/quants.c ggml_vec_dot_mxfp4_q8_0 (NEON+DOTPROD) --

const QK_MXFP4: usize = 32;

/// NEON + dotprod kernel. Translated from llama.cpp
/// ggml-cpu/arch/arm/quants.c, `#if defined(__ARM_NEON)` branch of
/// ggml_vec_dot_mxfp4_q8_0: block pairs through the vqtbl1q kvalues_mxfp4
/// nibble expansion + double SDOT, odd tail through the scalar form (the
/// tempura scalar's exact op order, itself C-vector-gated).
///
/// Each block's term is BITWISE the scalar generic's term --
/// fl(fl(e8m0_half * y.d) * sumi) == fl(fl(y.d * e8m0_half) * sumi), and
/// the integer sumi is exact in both domains -- but the C pair-sums
/// `sumf += t_a + t_b` where the generic adds sequentially, so from the
/// second pair on the f32 accumulation reassociates exactly as llama.cpp's
/// own NEON branch does (the first pair is exact: 0 + (t0+t1) ==
/// (0+t0)+t1). The gates carry the measured reassociation band (16-seed
/// probe, probe_mxfp4_reassociation_band) instead of the TQ pair's
/// bitwise assert; integer-exact in the quantized domain, a real decode
/// bug is percent-level.
#[target_feature(enable = "neon,dotprod")]
unsafe fn vec_dot_mxfp4_q8_0_neon(n: usize, x: &[BlockMxfp4], y: &[BlockQ8_0]) -> f32 {
    use super::iq_tables::KVALUES_MXFP4;
    use std::arch::aarch64::*;

    let nb = n / QK_MXFP4;

    let values = vld1q_s8(KVALUES_MXFP4.as_ptr());
    let m4b = vdupq_n_u8(0x0f);
    let zero = vdupq_n_s32(0);

    let mut sumf = 0.0f32;

    let mut ib = 0usize;
    while ib + 1 < nb {
        let q4bits0 = vld1q_u8(x[ib].qs.as_ptr());
        let q4bits1 = vld1q_u8(x[ib + 1].qs.as_ptr());
        let q8b0 = vld1q_s8(y[ib].qs.as_ptr());
        let q8b1 = vld1q_s8(y[ib].qs.as_ptr().add(16));
        let q8b2 = vld1q_s8(y[ib + 1].qs.as_ptr());
        let q8b3 = vld1q_s8(y[ib + 1].qs.as_ptr().add(16));

        let q4b0 = vqtbl1q_s8(values, vandq_u8(q4bits0, m4b));
        let q4b1 = vqtbl1q_s8(values, vshrq_n_u8(q4bits0, 4));
        let q4b2 = vqtbl1q_s8(values, vandq_u8(q4bits1, m4b));
        let q4b3 = vqtbl1q_s8(values, vshrq_n_u8(q4bits1, 4));

        let prod1 = vdotq_s32(vdotq_s32(zero, q4b0, q8b0), q4b1, q8b1);
        let prod2 = vdotq_s32(vdotq_s32(zero, q4b2, q8b2), q4b3, q8b3);

        sumf += e8m0_to_f32_half(x[ib].e) * f16_to_f32(y[ib].d) * vaddvq_s32(prod1) as f32
            + e8m0_to_f32_half(x[ib + 1].e) * f16_to_f32(y[ib + 1].d) * vaddvq_s32(prod2) as f32;

        ib += 2;
    }
    // odd tail: the C's scalar loop, in the tempura scalar's exact op
    // order (bitwise for every tail block).
    for i in ib..nb {
        let d = f16_to_f32(y[i].d) * e8m0_to_f32_half(x[i].e);
        let mut sumi1 = 0i32;
        let mut sumi2 = 0i32;
        for j in 0..QK_MXFP4 / 2 {
            sumi1 += y[i].qs[j] as i32 * KVALUES_MXFP4[(x[i].qs[j] & 0xF) as usize] as i32;
            sumi2 +=
                y[i].qs[j + QK_MXFP4 / 2] as i32 * KVALUES_MXFP4[(x[i].qs[j] >> 4) as usize] as i32;
        }
        sumf += d * (sumi1 + sumi2) as f32;
    }

    sumf
}

/// Arch entry point: runtime dotprod detection, scalar-generic fallback.
pub fn vec_dot_mxfp4_q8_0(n: usize, x: &[BlockMxfp4], y: &[BlockQ8_0]) -> f32 {
    assert_eq!(n % QK_MXFP4, 0);
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        unsafe { vec_dot_mxfp4_q8_0_neon(n, x, y) }
    } else {
        super::vec_dot::vec_dot_mxfp4_q8_0(n, x, y)
    }
}

// -- ggml_vec_dot_nvfp4_q8_0 -- arm/quants.c ggml_vec_dot_nvfp4_q8_0 (NEON+DOTPROD) --

const QK_NVFP4: usize = 64;
const QK_NVFP4_SUB: usize = 16;

/// NEON + dotprod kernel. Translated from llama.cpp
/// ggml-cpu/arch/arm/quants.c, `__ARM_NEON` + `__ARM_FEATURE_DOTPROD`
/// branch of ggml_vec_dot_nvfp4_q8_0. A 64-element super-block = 4
/// 16-element sub-blocks (each with its own UE4M3 scale byte) spanning two
/// Q8_0 blocks; the four sub-block integer sums land in the four i32x4
/// lanes via the split lo/hi SDOT + vpaddq pairing (lane k = sub-block k),
/// and the scales lane vector is ue4m3(d[k]) * dy_{k/2} exactly as the C.
///
/// The f32 tail keeps ONE float32x4 accumulator across blocks with
/// vfmaq_f32 (the C's shape): acc[k] = fl(acc[k] + sumi[k]*scale[k]) --
/// fused product, lane-strided accumulation, vaddvq tree at the end. That
/// reassociates vs the scalar generic's strict per-sub-block
/// `sumf += fl(fl(dy*d) * sumi)` sequence in TWO ways (fusion + lane
/// trees), exactly as llama.cpp's own NEON branch does vs its generic;
/// the widest band of this shard's four kernels. The scales lane itself
/// is bitwise the scalar's dy*d product (fp multiply commutes); the
/// integer sumi lanes are exact.
#[target_feature(enable = "neon,dotprod")]
unsafe fn vec_dot_nvfp4_q8_0_neon(n: usize, x: &[BlockNvfp4], y: &[BlockQ8_0]) -> f32 {
    use super::iq_tables::KVALUES_MXFP4;
    use std::arch::aarch64::*;

    let nb = n / QK_NVFP4;

    let values = vld1q_s8(KVALUES_MXFP4.as_ptr());
    let m4b = vdupq_n_u8(0x0f);
    let zero = vdupq_n_s32(0);
    let mut acc = vdupq_n_f32(0.0);

    for ib in 0..nb {
        let qs = x[ib].qs.as_ptr();
        let q4bits_0 = vld1q_u8(qs);
        let q4bits_1 = vld1q_u8(qs.add(16));

        let q4_lo_0 = vqtbl1q_s8(values, vandq_u8(q4bits_0, m4b));
        let q4_hi_0 = vqtbl1q_s8(values, vshrq_n_u8(q4bits_0, 4));
        let q4_lo_1 = vqtbl1q_s8(values, vandq_u8(q4bits_1, m4b));
        let q4_hi_1 = vqtbl1q_s8(values, vshrq_n_u8(q4bits_1, 4));

        let y0 = y[2 * ib].qs.as_ptr();
        let y1 = y[2 * ib + 1].qs.as_ptr();
        let q8_0a = vld1q_s8(y0);
        let q8_0b = vld1q_s8(y0.add(16));
        let q8_lo_0 = vcombine_s8(vget_low_s8(q8_0a), vget_low_s8(q8_0b));
        let q8_hi_0 = vcombine_s8(vget_high_s8(q8_0a), vget_high_s8(q8_0b));

        let q8_1a = vld1q_s8(y1);
        let q8_1b = vld1q_s8(y1.add(16));
        let q8_lo_1 = vcombine_s8(vget_low_s8(q8_1a), vget_low_s8(q8_1b));
        let q8_hi_1 = vcombine_s8(vget_high_s8(q8_1a), vget_high_s8(q8_1b));

        let p0 = vaddq_s32(
            vdotq_s32(zero, q4_lo_0, q8_lo_0),
            vdotq_s32(zero, q4_hi_0, q8_hi_0),
        );
        let p1 = vaddq_s32(
            vdotq_s32(zero, q4_lo_1, q8_lo_1),
            vdotq_s32(zero, q4_hi_1, q8_hi_1),
        );

        let sumi = vpaddq_s32(p0, p1);

        let dy0 = f16_to_f32(y[2 * ib].d);
        let dy1 = f16_to_f32(y[2 * ib + 1].d);
        let nvsc_arr = [
            ue4m3_to_f32(x[ib].d[0]),
            ue4m3_to_f32(x[ib].d[1]),
            ue4m3_to_f32(x[ib].d[2]),
            ue4m3_to_f32(x[ib].d[3]),
        ];
        let nvsc = vld1q_f32(nvsc_arr.as_ptr());
        let dy_arr = [dy0, dy0, dy1, dy1];
        let scales = vmulq_f32(nvsc, vld1q_f32(dy_arr.as_ptr()));

        acc = vfmaq_f32(acc, vcvtq_f32_s32(sumi), scales);
    }

    vaddvq_f32(acc)
}

/// Arch entry point: runtime dotprod detection, scalar-generic fallback.
pub fn vec_dot_nvfp4_q8_0(n: usize, x: &[BlockNvfp4], y: &[BlockQ8_0]) -> f32 {
    assert_eq!(n % QK_NVFP4, 0);
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        unsafe { vec_dot_nvfp4_q8_0_neon(n, x, y) }
    } else {
        super::vec_dot::vec_dot_nvfp4_q8_0(n, x, y)
    }
}

// ---------------------------------------------------------------------------
// Tests: vs the scalar generic (bitwise -- the f32 op order is preserved),
// + the tests-ggml C-vector crossval arms through THIS module's dispatchers
// (the vec_dot.rs crossval module keeps gating the scalar registry; these
// arms gate the NEON path against the same ggml-generated oracle).
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::super::blocks::{
        BlockMxfp4, BlockNvfp4, BlockQ8K, BlockQ8_0, BlockTQ1_0, BlockTQ2_0,
    };
    use super::super::helpers::f32_to_f16;
    use super::*;

    fn check_close(got: f32, want: f32, tol: f32, ctx: &str) {
        assert!(
            (got - want).abs() <= tol * want.abs().max(1.0),
            "{ctx}: NEON={got} generic={want} (|diff|={}, tol*max(1,|ref|)={})",
            (got - want).abs(),
            tol * want.abs().max(1.0)
        );
    }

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
            f32_to_f16(v)
        }
    }

    /// Q8_K with bsums consistent with qs (the quantize_row_q8_k invariant
    /// the bsums-consuming kernels rely on).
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

    pub fn make_tq2_0(rng: &mut Rng) -> BlockTQ2_0 {
        BlockTQ2_0 {
            d: rng.f16_scale(),
            qs: [(); 64].map(|_| rng.byte()),
        }
    }

    pub fn make_tq1_0(rng: &mut Rng) -> BlockTQ1_0 {
        BlockTQ1_0 {
            d: rng.f16_scale(),
            qs: [(); 48].map(|_| rng.byte()),
            qh: [(); 4].map(|_| rng.byte()),
        }
    }

    pub fn make_q8_0(rng: &mut Rng) -> BlockQ8_0 {
        BlockQ8_0 {
            d: rng.f16_scale(),
            qs: [(); 32].map(|_| rng.i8()),
        }
    }

    pub fn make_mxfp4(rng: &mut Rng) -> BlockMxfp4 {
        BlockMxfp4 {
            // e8m0 exponents in the real-quantization band (96..144 ->
            // e8m0_half 2^-32..2^16): a raw byte hits e=255 -> 2^127 scales
            // and the dot overflows to inf, making the gates vacuous
            // (inf == inf bitwise) or NaN (inf - inf in the band check).
            e: 96 + rng.byte() % 48,
            qs: [(); 16].map(|_| rng.byte()),
        }
    }

    pub fn make_nvfp4(rng: &mut Rng) -> BlockNvfp4 {
        BlockNvfp4 {
            // any byte is a valid UE4M3 scale: ggml's decode collapses the
            // invalid encodings (0, 0x7F) to 0.0 and everything else is
            // finite (<= 240 after the *0.5 kvalues convention), so no
            // overflow/NaN hazard exists for random bytes here.
            d: [(); 4].map(|_| rng.byte()),
            qs: [(); 32].map(|_| rng.byte()),
        }
    }

    #[test]
    fn test_tq2_0_q8_k_neon_matches_generic() {
        // The dispatcher exercises the NEON path on dotprod hardware (the
        // gate target); the scalar generic is the C-vector-gated reference.
        let mut rng = Rng::new(0x7CA75);
        for k in [256usize, 512, 4096, 11008] {
            let x: Vec<BlockTQ2_0> = (0..k / 256).map(|_| make_tq2_0(&mut rng)).collect();
            let y: Vec<BlockQ8K> = (0..k / 256).map(|_| make_q8k(&mut rng)).collect();
            let want = super::super::vec_dot::vec_dot_tq2_0_q8_k(k, &x, &y);
            let got = vec_dot_tq2_0_q8_k(k, &x, &y);
            // BITWISE, not close: both sides do per-block
            // sumf += isum_f32 * (y.d * f16(x.d)) in block order, and the
            // integer isum is exact in both (SDOT lanes + bsums centering ==
            // the scalar's per-element trit*madd).
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "tq2_0_q8_k k={k}: NEON={got} generic={want}"
            );
        }
    }

    #[test]
    fn test_tq1_0_q8_k_neon_matches_generic() {
        let mut rng = Rng::new(0x7CA7B);
        for k in [256usize, 512, 4096, 11008] {
            let x: Vec<BlockTQ1_0> = (0..k / 256).map(|_| make_tq1_0(&mut rng)).collect();
            let y: Vec<BlockQ8K> = (0..k / 256).map(|_| make_q8k(&mut rng)).collect();
            let want = super::super::vec_dot::vec_dot_tq1_0_q8_k(k, &x, &y);
            let got = vec_dot_tq1_0_q8_k(k, &x, &y);
            // BITWISE for the same reason as tq2_0: the halving-add trit
            // cascade equals the scalar's fixed-point decode exactly, the
            // bsums centering is integer-exact, and the per-block f32 order
            // (isum_f32 * (f16(x.d) * y.d)) is preserved.
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "tq1_0_q8_k k={k}: NEON={got} generic={want}"
            );
        }
    }

    #[test]
    fn test_mxfp4_q8_0_neon_matches_generic() {
        let mut rng = Rng::new(0x4F9A5);
        // k=32 (scalar tail only), 64 (exactly one pair), 96 (one pair +
        // tail): the accumulation is still sequential-equivalent -- the
        // pair-sum 0 + (t0+t1) == (0+t0)+t1 is exact -- so these assert
        // BITWISE, pinning the tail loop to the generic's op order.
        for k in [32usize, 64, 96] {
            let x: Vec<BlockMxfp4> = (0..k / 32).map(|_| make_mxfp4(&mut rng)).collect();
            let y: Vec<BlockQ8_0> = (0..k / 32).map(|_| make_q8_0(&mut rng)).collect();
            let want = super::super::vec_dot::vec_dot_mxfp4_q8_0(k, &x, &y);
            let got = vec_dot_mxfp4_q8_0(k, &x, &y);
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "mxfp4_q8_0 k={k}: NEON={got} generic={want}"
            );
        }
        // k=4096/11008 (many pairs): the C's pair-sum reassociation band --
        // every block's term is bitwise the generic's, but sumf accumulates
        // fl(t_a + t_b) per pair from the second pair on. Measured band
        // <=4.2e-6 over 16 seed draws, worst on a |ref|=3.6e5 draw
        // (probe_mxfp4_reassociation_band); integer-exact in the quantized
        // domain; a real decode bug is percent-level.
        for k in [4096usize, 11008] {
            let x: Vec<BlockMxfp4> = (0..k / 32).map(|_| make_mxfp4(&mut rng)).collect();
            let y: Vec<BlockQ8_0> = (0..k / 32).map(|_| make_q8_0(&mut rng)).collect();
            let want = super::super::vec_dot::vec_dot_mxfp4_q8_0(k, &x, &y);
            let got = vec_dot_mxfp4_q8_0(k, &x, &y);
            check_close(got, want, 1e-5, &format!("mxfp4_q8_0 k={k}"));
        }
    }

    /// The 16-seed probe behind the vs-generic tolerance: prints the max
    /// NEON-vs-generic relative deviation across 16 draws at the bench
    /// shapes. Run with --ignored --nocapture; the measured band goes in
    /// the test_mxfp4 comment above.
    #[test]
    #[ignore]
    fn probe_mxfp4_reassociation_band() {
        let mut band = 0.0f64;
        let mut worst_ref = 0.0f32;
        for draw in 0..16u64 {
            let mut rng = Rng::new(0x4F9A5_0000 ^ draw.wrapping_mul(0x9E3779B9));
            for k in [4096usize, 11008] {
                let x: Vec<BlockMxfp4> = (0..k / 32).map(|_| make_mxfp4(&mut rng)).collect();
                let y: Vec<BlockQ8_0> = (0..k / 32).map(|_| make_q8_0(&mut rng)).collect();
                let want = super::super::vec_dot::vec_dot_mxfp4_q8_0(k, &x, &y);
                let got = vec_dot_mxfp4_q8_0(k, &x, &y);
                let rel = (got - want).abs() as f64 / want.abs().max(1.0) as f64;
                if rel > band {
                    band = rel;
                    worst_ref = want;
                }
            }
        }
        println!(
            "mxfp4 reassociation band: max rel {band:.3e} (worst |ref| {:.3})",
            worst_ref.abs()
        );
    }

    #[test]
    fn test_nvfp4_q8_0_neon_matches_generic() {
        let mut rng = Rng::new(0x4F9B1);
        // k=64 (one super-block): acc lanes start at zero, so the single
        // FMA per lane is fl(sumi * scale) -- bitwise the scalar's
        // fl(fl(dy*d) * sumi). Pins the lane geometry + scales product.
        {
            let k = 64usize;
            let x: Vec<BlockNvfp4> = (0..k / 64).map(|_| make_nvfp4(&mut rng)).collect();
            let y: Vec<BlockQ8_0> = (0..2 * k / 64).map(|_| make_q8_0(&mut rng)).collect();
            let want = super::super::vec_dot::vec_dot_nvfp4_q8_0(k, &x, &y);
            let got = vec_dot_nvfp4_q8_0(k, &x, &y);
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "nvfp4_q8_0 k={k}: NEON={got} generic={want}"
            );
        }
        // k=128..11008: the C's lane-strided vfmaq accumulator reassociates
        // the f32 tail vs the generic's strict per-sub-block sequence in two
        // ways (fused products + lane trees), exactly as llama.cpp's own
        // NEON branch does vs its generic. Measured band <=5.5e-6 over 16
        // seed draws, worst on a |ref|=4.9e3 draw
        // (probe_nvfp4_reassociation_band); the 1e-4 gate is the round-2
        // convention for this reassociation class. Integer-exact in the
        // quantized domain; a real decode bug is percent-level.
        for k in [128usize, 4096, 11008] {
            let x: Vec<BlockNvfp4> = (0..k / 64).map(|_| make_nvfp4(&mut rng)).collect();
            let y: Vec<BlockQ8_0> = (0..2 * k / 64).map(|_| make_q8_0(&mut rng)).collect();
            let want = super::super::vec_dot::vec_dot_nvfp4_q8_0(k, &x, &y);
            let got = vec_dot_nvfp4_q8_0(k, &x, &y);
            check_close(got, want, 1e-4, &format!("nvfp4_q8_0 k={k}"));
        }
    }

    /// The 16-seed probe behind the nvfp4 vs-generic tolerance (the same
    /// protocol as probe_mxfp4_reassociation_band).
    #[test]
    #[ignore]
    fn probe_nvfp4_reassociation_band() {
        let mut band = 0.0f64;
        let mut worst_ref = 0.0f32;
        for draw in 0..16u64 {
            let mut rng = Rng::new(0x4F9B1_0000 ^ draw.wrapping_mul(0x9E3779B9));
            for k in [4096usize, 11008] {
                let x: Vec<BlockNvfp4> = (0..k / 64).map(|_| make_nvfp4(&mut rng)).collect();
                let y: Vec<BlockQ8_0> = (0..2 * k / 64).map(|_| make_q8_0(&mut rng)).collect();
                let want = super::super::vec_dot::vec_dot_nvfp4_q8_0(k, &x, &y);
                let got = vec_dot_nvfp4_q8_0(k, &x, &y);
                let rel = (got - want).abs() as f64 / want.abs().max(1.0) as f64;
                if rel > band {
                    band = rel;
                    worst_ref = want;
                }
            }
        }
        println!(
            "nvfp4 reassociation band: max rel {band:.3e} (worst |ref| {:.3})",
            worst_ref.abs()
        );
    }
}

// ---------------------------------------------------------------------------
// C-vector cross-validation for the NEON path (tests-ggml/, the same
// ggml-generic-generated oracle the scalar registry gates against -- here
// routed through THIS module's runtime-detecting dispatchers).
// ---------------------------------------------------------------------------
#[cfg(test)]
mod crossval {
    use super::super::blocks::{
        BlockMxfp4, BlockNvfp4, BlockQ8K, BlockQ8_0, BlockTQ1_0, BlockTQ2_0,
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

    fn skip_or_fail(what: &str) {
        if strict() {
            panic!("STRICT: missing test vector {what} (run tests-ggml/run_crossval.sh)");
        }
        eprintln!("SKIP: {what} not generated (run tests-ggml/run_crossval.sh)");
    }

    /// Runs THIS module's dispatcher on `{tag}`-named vectors and compares
    /// BITWISE against ggml's generic-kernel result (the same oracle the
    /// vec_dot.rs scalar crossval cites; the NEON kernels preserve the
    /// generic's per-block f32 order, so ulps=0 is required, not a band).
    fn load_case(
        case: &str,
        weights_file: &str,
        acts_file: &str,
        dot_file: &str,
    ) -> Option<(Vec<u8>, Vec<u8>, f32)> {
        let (Some(w), Some(a)) = (load_bin(weights_file), load_bin(acts_file)) else {
            skip_or_fail(case);
            return None;
        };
        let Some(expected) = load_f32(dot_file) else {
            skip_or_fail(case);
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

    /// The reassociation-class compare for the kernels whose C shape
    /// reassociates the f32 tail (mxfp4 pair-sum, nvfp4 lane FMA): the
    /// oracle is still ggml's scalar generic, but llama.cpp's own NEON
    /// branch diverges from its generic the same way, so the gate is the
    /// measured band, not ulps=0.
    fn assert_band(case: &str, got: f32, expected: f32, tol: f32) {
        let ulps = (got.to_bits() as i64 - expected.to_bits() as i64).unsigned_abs();
        let diff = (got - expected).abs();
        eprintln!("{case}: got={got:.8} expected={expected:.8} ulps={ulps} abs={diff:.3e}");
        assert!(
            diff <= tol * expected.abs().max(1.0),
            "{case}: NEON {got:.8} vs ggml {expected:.8}, ulps={ulps} -- \
             outside the reassociation band (tol {tol})",
        );
    }

    #[test]
    fn ggml_crossval_dot_tq2_0_neon() {
        let case = "TQ2_0 x Q8_K NEON dot";
        let Some((w, a, expected)) = load_case(
            case,
            "tq2_0_quantized.bin",
            "tq2_0_q8k_activations.bin",
            "tq2_0_ggml_dot.bin",
        ) else {
            return;
        };
        let nb = 256 / 256;
        let x: &[BlockTQ2_0] = super::super::vec_dot::cast_blocks(&w, nb);
        let y: &[BlockQ8K] = super::super::vec_dot::cast_blocks(&a, nb);
        assert_bitexact(case, vec_dot_tq2_0_q8_k(256, x, y), expected);
    }

    #[test]
    fn ggml_crossval_dot_tq2_0_mb_neon() {
        let case = "TQ2_0 x Q8_K NEON mb dot";
        let Some((w, a, expected)) = load_case(
            case,
            "tq2_0_mb_weights.bin",
            "tq2_0_mb_activations.bin",
            "tq2_0_mb_ggml_dot.bin",
        ) else {
            return;
        };
        let nb = 1024 / 256;
        let x: &[BlockTQ2_0] = super::super::vec_dot::cast_blocks(&w, nb);
        let y: &[BlockQ8K] = super::super::vec_dot::cast_blocks(&a, nb);
        assert_bitexact(case, vec_dot_tq2_0_q8_k(1024, x, y), expected);
    }

    #[test]
    fn ggml_crossval_dot_tq1_0_neon() {
        let case = "TQ1_0 x Q8_K NEON dot";
        let Some((w, a, expected)) = load_case(
            case,
            "tq1_0_quantized.bin",
            "tq1_0_q8k_activations.bin",
            "tq1_0_ggml_dot.bin",
        ) else {
            return;
        };
        let nb = 256 / 256;
        let x: &[BlockTQ1_0] = super::super::vec_dot::cast_blocks(&w, nb);
        let y: &[BlockQ8K] = super::super::vec_dot::cast_blocks(&a, nb);
        assert_bitexact(case, vec_dot_tq1_0_q8_k(256, x, y), expected);
    }

    #[test]
    fn ggml_crossval_dot_tq1_0_mb_neon() {
        let case = "TQ1_0 x Q8_K NEON mb dot";
        let Some((w, a, expected)) = load_case(
            case,
            "tq1_0_mb_weights.bin",
            "tq1_0_mb_activations.bin",
            "tq1_0_mb_ggml_dot.bin",
        ) else {
            return;
        };
        let nb = 1024 / 256;
        let x: &[BlockTQ1_0] = super::super::vec_dot::cast_blocks(&w, nb);
        let y: &[BlockQ8K] = super::super::vec_dot::cast_blocks(&a, nb);
        assert_bitexact(case, vec_dot_tq1_0_q8_k(1024, x, y), expected);
    }

    // mxfp4 arms: band class -- the C NEON branch pair-sums sumf
    // (`sumf += a + b`) where ggml's generic adds sequentially, so the
    // NEON path diverges from the generic-generated oracle exactly as
    // llama.cpp's own NEON diverges from its generic. tol 1e-5: the
    // vs-generic band measured <=4.2e-6 over 16 seed draws
    // (probe_mxfp4_reassociation_band); the ulps on these fixed vectors
    // print via the eprintln and go in the issue milestone.
    #[test]
    fn ggml_crossval_dot_mxfp4_neon() {
        let case = "MXFP4 x Q8_0 NEON dot";
        let Some((w, a, expected)) = load_case(
            case,
            "mxfp4_quantized.bin",
            "mxfp4_q8_0_activations.bin",
            "mxfp4_ggml_dot.bin",
        ) else {
            return;
        };
        let nb = 256 / 32;
        let x: &[BlockMxfp4] = super::super::vec_dot::cast_blocks(&w, nb);
        let y: &[BlockQ8_0] = super::super::vec_dot::cast_blocks(&a, nb);
        assert_band(case, vec_dot_mxfp4_q8_0(256, x, y), expected, 1e-5);
    }

    #[test]
    fn ggml_crossval_dot_mxfp4_mb_neon() {
        let case = "MXFP4 x Q8_0 NEON mb dot";
        let Some((w, a, expected)) = load_case(
            case,
            "mxfp4_mb_weights.bin",
            "mxfp4_mb_activations.bin",
            "mxfp4_mb_ggml_dot.bin",
        ) else {
            return;
        };
        let nb = 1024 / 32;
        let x: &[BlockMxfp4] = super::super::vec_dot::cast_blocks(&w, nb);
        let y: &[BlockQ8_0] = super::super::vec_dot::cast_blocks(&a, nb);
        assert_band(case, vec_dot_mxfp4_q8_0(1024, x, y), expected, 1e-5);
    }

    // nvfp4 arms: band class -- the C NEON branch keeps one lane-strided
    // vfmaq accumulator across blocks (fused products + lane trees) where
    // ggml's generic adds each sub-block's rounded product sequentially;
    // llama.cpp's own NEON diverges from its generic the same way. tol
    // 1e-4 is the round-2 convention for this reassociation class; the
    // probe-measured band is <=5.5e-6 over 16 seed draws
    // (probe_nvfp4_reassociation_band).
    #[test]
    fn ggml_crossval_dot_nvfp4_neon() {
        let case = "NVFP4 x Q8_0 NEON dot";
        let Some((w, a, expected)) = load_case(
            case,
            "nvfp4_quantized.bin",
            "nvfp4_q8_0_activations.bin",
            "nvfp4_ggml_dot.bin",
        ) else {
            return;
        };
        let nb = 256 / 64;
        let x: &[BlockNvfp4] = super::super::vec_dot::cast_blocks(&w, nb);
        let y: &[BlockQ8_0] = super::super::vec_dot::cast_blocks(&a, 2 * nb);
        assert_band(case, vec_dot_nvfp4_q8_0(256, x, y), expected, 1e-4);
    }

    #[test]
    fn ggml_crossval_dot_nvfp4_mb_neon() {
        let case = "NVFP4 x Q8_0 NEON mb dot";
        let Some((w, a, expected)) = load_case(
            case,
            "nvfp4_mb_weights.bin",
            "nvfp4_mb_activations.bin",
            "nvfp4_mb_ggml_dot.bin",
        ) else {
            return;
        };
        let nb = 1024 / 64;
        let x: &[BlockNvfp4] = super::super::vec_dot::cast_blocks(&w, nb);
        let y: &[BlockQ8_0] = super::super::vec_dot::cast_blocks(&a, 2 * nb);
        assert_band(case, vec_dot_nvfp4_q8_0(1024, x, y), expected, 1e-4);
    }
}

// ---------------------------------------------------------------------------
// Bench: NEON vs scalar generic at realistic decode-GEMV shapes.
// Run: cargo test -p tempura-kernels --release -- neon_bench_tq --nocapture --ignored
// (mirrors the quants_llama_neon.rs neon_bench + x86 ggml/bench.rs pattern)
// ---------------------------------------------------------------------------
#[cfg(test)]
mod neon_bench_tq {
    use super::tests::{make_mxfp4, make_nvfp4, make_q8_0, make_q8k, make_tq1_0, make_tq2_0, Rng};
    use super::*;
    use std::time::Instant;

    fn bench<F: FnMut() -> f32>(mut f: F, iters: usize) -> (f64, f32) {
        let sink = f(); // warmup
        let t = Instant::now();
        let mut last = sink;
        for _ in 0..iters {
            last = f();
        }
        (t.elapsed().as_secs_f64() / iters as f64, last)
    }

    #[test]
    #[ignore]
    fn bench_tq2_0_q8_k_neon_vs_scalar() {
        let mut rng = Rng::new(0xBEEF);
        for k in [4096usize, 11008] {
            let x: Vec<crate::ggml::blocks::BlockTQ2_0> =
                (0..k / 256).map(|_| make_tq2_0(&mut rng)).collect();
            let y: Vec<crate::ggml::blocks::BlockQ8K> =
                (0..k / 256).map(|_| make_q8k(&mut rng)).collect();

            let (t_scalar, want) =
                bench(|| super::super::vec_dot::vec_dot_tq2_0_q8_k(k, &x, &y), 200);
            let (t_neon, got) = bench(|| vec_dot_tq2_0_q8_k(k, &x, &y), 2000);

            let bytes = (k / 256) * 66; // TQ2_0 weight traffic
            println!(
                "tq2_0_q8_k k={k}: scalar {s_ns:.1} ns ({s_gb:.2} GB/s), \
                 neon {n_ns:.1} ns ({n_gb:.2} GB/s), speedup {sp:.2}x, ok={ok}",
                s_ns = t_scalar * 1e9,
                s_gb = bytes as f64 / 1e9 / t_scalar,
                n_ns = t_neon * 1e9,
                n_gb = bytes as f64 / 1e9 / t_neon,
                sp = t_scalar / t_neon,
                ok = (got - want).abs() < 1e-3 * want.abs().max(1.0)
            );
        }
    }

    #[test]
    #[ignore]
    fn bench_tq1_0_q8_k_neon_vs_scalar() {
        let mut rng = Rng::new(0xBEEF);
        for k in [4096usize, 11008] {
            let x: Vec<crate::ggml::blocks::BlockTQ1_0> =
                (0..k / 256).map(|_| make_tq1_0(&mut rng)).collect();
            let y: Vec<crate::ggml::blocks::BlockQ8K> =
                (0..k / 256).map(|_| make_q8k(&mut rng)).collect();

            let (t_scalar, want) =
                bench(|| super::super::vec_dot::vec_dot_tq1_0_q8_k(k, &x, &y), 200);
            let (t_neon, got) = bench(|| vec_dot_tq1_0_q8_k(k, &x, &y), 2000);

            let bytes = (k / 256) * 54; // TQ1_0 weight traffic
            println!(
                "tq1_0_q8_k k={k}: scalar {s_ns:.1} ns ({s_gb:.2} GB/s), \
                 neon {n_ns:.1} ns ({n_gb:.2} GB/s), speedup {sp:.2}x, ok={ok}",
                s_ns = t_scalar * 1e9,
                s_gb = bytes as f64 / 1e9 / t_scalar,
                n_ns = t_neon * 1e9,
                n_gb = bytes as f64 / 1e9 / t_neon,
                sp = t_scalar / t_neon,
                ok = (got - want).abs() < 1e-3 * want.abs().max(1.0)
            );
        }
    }

    #[test]
    #[ignore]
    fn bench_mxfp4_q8_0_neon_vs_scalar() {
        let mut rng = Rng::new(0xBEEF);
        for k in [4096usize, 11008] {
            let x: Vec<crate::ggml::blocks::BlockMxfp4> =
                (0..k / 32).map(|_| make_mxfp4(&mut rng)).collect();
            let y: Vec<crate::ggml::blocks::BlockQ8_0> =
                (0..k / 32).map(|_| make_q8_0(&mut rng)).collect();

            let (t_scalar, want) =
                bench(|| super::super::vec_dot::vec_dot_mxfp4_q8_0(k, &x, &y), 200);
            let (t_neon, got) = bench(|| vec_dot_mxfp4_q8_0(k, &x, &y), 2000);

            let bytes = (k / 32) * 17; // MXFP4 weight traffic
            println!(
                "mxfp4_q8_0 k={k}: scalar {s_ns:.1} ns ({s_gb:.2} GB/s), \
                 neon {n_ns:.1} ns ({n_gb:.2} GB/s), speedup {sp:.2}x, ok={ok}",
                s_ns = t_scalar * 1e9,
                s_gb = bytes as f64 / 1e9 / t_scalar,
                n_ns = t_neon * 1e9,
                n_gb = bytes as f64 / 1e9 / t_neon,
                sp = t_scalar / t_neon,
                ok = (got - want).abs() < 1e-3 * want.abs().max(1.0)
            );
        }
    }

    #[test]
    #[ignore]
    fn bench_nvfp4_q8_0_neon_vs_scalar() {
        let mut rng = Rng::new(0xBEEF);
        for k in [4096usize, 11008] {
            let x: Vec<crate::ggml::blocks::BlockNvfp4> =
                (0..k / 64).map(|_| make_nvfp4(&mut rng)).collect();
            let y: Vec<crate::ggml::blocks::BlockQ8_0> =
                (0..2 * k / 64).map(|_| make_q8_0(&mut rng)).collect();

            let (t_scalar, want) =
                bench(|| super::super::vec_dot::vec_dot_nvfp4_q8_0(k, &x, &y), 200);
            let (t_neon, got) = bench(|| vec_dot_nvfp4_q8_0(k, &x, &y), 2000);

            let bytes = (k / 64) * 36; // NVFP4 weight traffic
            println!(
                "nvfp4_q8_0 k={k}: scalar {s_ns:.1} ns ({s_gb:.2} GB/s), \
                 neon {n_ns:.1} ns ({n_gb:.2} GB/s), speedup {sp:.2}x, ok={ok}",
                s_ns = t_scalar * 1e9,
                s_gb = bytes as f64 / 1e9 / t_scalar,
                n_ns = t_neon * 1e9,
                n_gb = bytes as f64 / 1e9 / t_neon,
                sp = t_scalar / t_neon,
                ok = (got - want).abs() < 1e-3 * want.abs().max(1.0)
            );
        }
    }
}
