//! Direct Rust translation of llama.cpp ggml/src/ggml-cpu/arch/arm/quants.c
//! (the `__ARM_NEON` + `__ARM_FEATURE_DOTPROD` paths).
//!
//! Structure mirrors the x86 side (`quants_llama.rs`): each arch entry point
//! is a plain `pub unsafe fn` that runtime-detects `dotprod` and dispatches to
//! a `#[target_feature(enable = "neon,dotprod")]` inner kernel, falling back
//! to the scalar generic implementation otherwise. Every aarch64 CPU that
//! matters today (Cortex-X925/A725, Apple M-series, Graviton 3+) has dotprod;
//! the fallback keeps the kernel correct on older cores.
//!
//! Correctness ground truth: `quants_llama_generic.rs` (llama.cpp quants.c
//! scalar reference). The vec_dots are integer-exact in the quantized domain;
//! where the f32 reassociation order differs from the generic code (q4_K/q6_K/
//! q5_K block-scaled sums) the tests use a tight relative tolerance instead.

use super::blocks::*;
use super::helpers::f16_to_f32;

const QK_K: usize = 256;

// -- ggml_vec_dot_q4_K_q8_K -- arm/quants.c ggml_vec_dot_q4_K_q8_K (NEON+DOTPROD) --

/// NEON + dotprod kernel. Translated from llama.cpp
/// ggml-cpu/arch/arm/quants.c, `#elif __ARM_NEON` branch of
/// ggml_vec_dot_q4_K_q8_K (ggml_vdotq_s32 variant).
#[target_feature(enable = "neon,dotprod")]
unsafe fn ggml_vec_dot_q4_k_q8_k_neon(n: usize, x: &[BlockQ4K], y: &[BlockQ8K]) -> f32 {
    use std::arch::aarch64::*;

    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    let nb = n / QK_K;

    let m4b = vdupq_n_u8(0xf);
    let mzero = vdupq_n_s32(0);

    let mut sumf = 0.0f32;

    for i in 0..nb {
        let d = y[i].d * f16_to_f32(x[i].d);
        let dmin = y[i].d * f16_to_f32(x[i].dmin);

        let q8sums = vpaddq_s16(
            vld1q_s16(y[i].bsums.as_ptr()),
            vld1q_s16(y[i].bsums.as_ptr().add(8)),
        );

        // utmp[0..2] = x[i].scales as 3 little-endian u32
        let mut utmp = [0u32; 3];
        std::ptr::copy_nonoverlapping(x[i].scales.as_ptr(), utmp.as_mut_ptr() as *mut u8, 12);

        // mins 0..7 (two u32 lanes), decoded from the 6-bit packed scales
        let mins_0_3 = utmp[1] & KMASK1;
        let mins_4_7 = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
        let mins8 = vcreate_u32(mins_0_3 as u64 | ((mins_4_7 as u64) << 32));

        // utmp[0]/utmp[1] become the 8 scale bytes
        utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
        utmp[0] &= KMASK1;
        let scales: [u8; 8] = {
            let mut s = [0u8; 8];
            s[..4].copy_from_slice(&utmp[0].to_le_bytes());
            s[4..].copy_from_slice(&utmp[1].to_le_bytes());
            s
        };

        // sumf -= dmin * sum(bsums * mins)
        let mins: int16x8_t = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mins8)));
        let prod = vaddq_s32(
            vmull_s16(vget_low_s16(q8sums), vget_low_s16(mins)),
            vmull_s16(vget_high_s16(q8sums), vget_high_s16(mins)),
        );
        sumf -= dmin * vaddvq_s32(prod) as f32;

        let q4 = x[i].qs.as_ptr();
        let q8 = y[i].qs.as_ptr();

        let mut sumi1 = 0i32;
        let mut sumi2 = 0i32;

        for j in 0..QK_K / 64 {
            // low nibbles of 32 bytes (elements 0..32 of the block pair)
            let q4bits = vld1q_u8_x2(q4.add(j * 32));
            let q8bytes_1 = vld1q_s8_x2(q8.add(j * 64));

            let q4b_lo = vreinterpretq_s8_u8(vandq_u8(q4bits.0, m4b));
            let q4b_hi = vreinterpretq_s8_u8(vandq_u8(q4bits.1, m4b));

            let p1 = vdotq_s32(vdotq_s32(mzero, q4b_lo, q8bytes_1.0), q4b_hi, q8bytes_1.1);
            sumi1 += vaddvq_s32(p1) * scales[2 * j] as i32;

            // high nibbles (elements 32..64)
            let q8bytes_2 = vld1q_s8_x2(q8.add(j * 64 + 32));

            let q4b_lo = vreinterpretq_s8_u8(vshrq_n_u8(q4bits.0, 4));
            let q4b_hi = vreinterpretq_s8_u8(vshrq_n_u8(q4bits.1, 4));

            let p2 = vdotq_s32(vdotq_s32(mzero, q4b_lo, q8bytes_2.0), q4b_hi, q8bytes_2.1);
            sumi2 += vaddvq_s32(p2) * scales[2 * j + 1] as i32;
        }

        sumf += d * (sumi1 + sumi2) as f32;
    }

    sumf
}

/// Arch entry point: runtime dotprod detection, generic fallback.
pub unsafe fn ggml_vec_dot_q4_k_q8_k(n: usize, x: &[BlockQ4K], y: &[BlockQ8K]) -> f32 {
    assert_eq!(n % QK_K, 0);
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        unsafe { ggml_vec_dot_q4_k_q8_k_neon(n, x, y) }
    } else {
        super::quants_llama_generic::ggml_vec_dot_q4_k_q8_k_generic(n, x, y)
    }
}

// -- ggml_vec_dot_q6_K_q8_K -- arm/quants.c ggml_vec_dot_q6_K_q8_K (NEON+DOTPROD) --

/// NEON + dotprod kernel. Translated from llama.cpp
/// ggml-cpu/arch/arm/quants.c, `#elif __ARM_NEON` branch of
/// ggml_vec_dot_q6_K_q8_K. Uses the `isum - 32*isum_mins` bias trick: instead
/// of subtracting 32 from each 6-bit value, subtract 32 * sum(scale*bsums)
/// once per block -- integer-identical, one fewer vector op per 16 lanes.
#[target_feature(enable = "neon,dotprod")]
unsafe fn ggml_vec_dot_q6_k_q8_k_neon(n: usize, x: &[BlockQ6K], y: &[BlockQ8K]) -> f32 {
    use std::arch::aarch64::*;

    let nb = n / QK_K;

    let m4b = vdupq_n_u8(0xF);
    let m3b = vdupq_n_u8(3);
    let mzero = vdupq_n_s32(0);

    let mut sum = 0.0f32;

    for i in 0..nb {
        let d_all = f16_to_f32(x[i].d);

        let ql = x[i].ql.as_ptr();
        let qh = x[i].qh.as_ptr();
        let q8 = y[i].qs.as_ptr();
        let mut scale = x[i].scales.as_ptr(); // i8[16]

        let q8sums = vld1q_s16_x2(y[i].bsums.as_ptr());
        let scales8 = vld1q_s8(scale);
        let q6scales_0 = vmovl_s8(vget_low_s8(scales8));
        let q6scales_1 = vmovl_s8(vget_high_s8(scales8));

        let prod = vaddq_s32(
            vaddq_s32(
                vmull_s16(vget_low_s16(q8sums.0), vget_low_s16(q6scales_0)),
                vmull_s16(vget_high_s16(q8sums.0), vget_high_s16(q6scales_0)),
            ),
            vaddq_s32(
                vmull_s16(vget_low_s16(q8sums.1), vget_low_s16(q6scales_1)),
                vmull_s16(vget_high_s16(q8sums.1), vget_high_s16(q6scales_1)),
            ),
        );
        let isum_mins = vaddvq_s32(prod);

        let mut isum = 0i32;

        for j in 0..QK_K / 128 {
            let qhbits = vld1q_u8_x2(qh.add(j * 32));
            let q6bits = vld1q_u8_x4(ql.add(j * 64));
            let q8bytes = vld1q_s8_x4(q8.add(j * 128));

            // elements 0..64: low nibbles of ql[0..64], high bits from qh>>0 and qh>>2
            let q6h_0 = vshlq_n_u8(vandq_u8(qhbits.0, m3b), 4);
            let q6h_1 = vshlq_n_u8(vandq_u8(qhbits.1, m3b), 4);
            let q6h_2 = vshlq_n_u8(vandq_u8(vshrq_n_u8(qhbits.0, 2), m3b), 4);
            let q6h_3 = vshlq_n_u8(vandq_u8(vshrq_n_u8(qhbits.1, 2), m3b), 4);

            let q6b_0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.0, m4b), q6h_0));
            let q6b_1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.1, m4b), q6h_1));
            let q6b_2 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.2, m4b), q6h_2));
            let q6b_3 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.3, m4b), q6h_3));

            isum += vaddvq_s32(vdotq_s32(mzero, q6b_0, q8bytes.0)) * *scale.add(0) as i32
                + vaddvq_s32(vdotq_s32(mzero, q6b_1, q8bytes.1)) * *scale.add(1) as i32
                + vaddvq_s32(vdotq_s32(mzero, q6b_2, q8bytes.2)) * *scale.add(2) as i32
                + vaddvq_s32(vdotq_s32(mzero, q6b_3, q8bytes.3)) * *scale.add(3) as i32;

            // elements 64..128: high nibbles of ql[0..64], high bits from qh>>4 and qh>>6
            let q8bytes = vld1q_s8_x4(q8.add(j * 128 + 64));

            let q6h_0 = vshlq_n_u8(vandq_u8(vshrq_n_u8(qhbits.0, 4), m3b), 4);
            let q6h_1 = vshlq_n_u8(vandq_u8(vshrq_n_u8(qhbits.1, 4), m3b), 4);
            let q6h_2 = vshlq_n_u8(vandq_u8(vshrq_n_u8(qhbits.0, 6), m3b), 4);
            let q6h_3 = vshlq_n_u8(vandq_u8(vshrq_n_u8(qhbits.1, 6), m3b), 4);

            let q6b_0 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.0, 4), q6h_0));
            let q6b_1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.1, 4), q6h_1));
            let q6b_2 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.2, 4), q6h_2));
            let q6b_3 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.3, 4), q6h_3));

            isum += vaddvq_s32(vdotq_s32(mzero, q6b_0, q8bytes.0)) * *scale.add(4) as i32
                + vaddvq_s32(vdotq_s32(mzero, q6b_1, q8bytes.1)) * *scale.add(5) as i32
                + vaddvq_s32(vdotq_s32(mzero, q6b_2, q8bytes.2)) * *scale.add(6) as i32
                + vaddvq_s32(vdotq_s32(mzero, q6b_3, q8bytes.3)) * *scale.add(7) as i32;

            scale = scale.add(8);
        }

        sum += d_all * y[i].d * (isum - 32 * isum_mins) as f32;
    }

    sum
}

/// Arch entry point: runtime dotprod detection, generic fallback.
pub unsafe fn ggml_vec_dot_q6_k_q8_k(n: usize, x: &[BlockQ6K], y: &[BlockQ8K]) -> f32 {
    assert_eq!(n % QK_K, 0);
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        unsafe { ggml_vec_dot_q6_k_q8_k_neon(n, x, y) }
    } else {
        super::quants_llama_generic::ggml_vec_dot_q6_k_q8_k_generic(n, x, y)
    }
}

// -- ggml_vec_dot_q8_0_q8_0 -- arm/quants.c ggml_vec_dot_q8_0_q8_0 (DOTPROD) --

/// NEON + dotprod kernel. Integer-exact vs the scalar reference (the i32
/// accumulator order differs but stays in the exact integer domain, and the
/// single f32 multiply per block is unchanged).
#[target_feature(enable = "neon,dotprod")]
unsafe fn ggml_vec_dot_q8_0_q8_0_neon(n: usize, x: &[BlockQ8_0], y: &[BlockQ8_0]) -> f32 {
    use std::arch::aarch64::*;

    let nb = n / 32;

    let mzero = vdupq_n_s32(0);
    let mut sumf = 0.0f32;

    for i in 0..nb {
        let d = f16_to_f32(x[i].d) * f16_to_f32(y[i].d);
        let qx = vld1q_s8_x2(x[i].qs.as_ptr());
        let qy = vld1q_s8_x2(y[i].qs.as_ptr());
        let p = vdotq_s32(vdotq_s32(mzero, qx.0, qy.0), qx.1, qy.1);
        sumf += vaddvq_s32(p) as f32 * d;
    }

    sumf
}

/// Arch entry point: runtime dotprod detection, generic fallback.
pub unsafe fn ggml_vec_dot_q8_0_q8_0(n: usize, x: &[BlockQ8_0], y: &[BlockQ8_0]) -> f32 {
    assert_eq!(n % 32, 0);
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        unsafe { ggml_vec_dot_q8_0_q8_0_neon(n, x, y) }
    } else {
        super::quants_llama_generic::ggml_vec_dot_q8_0_q8_0_generic(n, x, y)
    }
}

// -- ggml_vec_dot_q4_0_q8_0 -- arm/quants.c ggml_vec_dot_q4_0_q8_0 (DOTPROD) --

/// NEON + dotprod kernel. The q4_0 bias (-8 per element) is folded as
/// `- 8 * sum(q8)` per 16-lane half, integer-identical to the scalar
/// `(nibble - 8) * q8` formulation.
#[target_feature(enable = "neon,dotprod")]
unsafe fn ggml_vec_dot_q4_0_q8_0_neon(n: usize, x: &[BlockQ4_0], y: &[BlockQ8_0]) -> f32 {
    use std::arch::aarch64::*;

    let nb = n / 32;

    let m4b = vdupq_n_u8(0xf);
    let mzero = vdupq_n_s32(0);
    let ones = vdupq_n_s8(1);

    let mut sumf = 0.0f32;

    for i in 0..nb {
        let d = f16_to_f32(x[i].d) * f16_to_f32(y[i].d);

        let q4bits = vld1q_u8(x[i].qs.as_ptr());
        let q8bytes = vld1q_s8_x2(y[i].qs.as_ptr());

        let q4_lo = vreinterpretq_s8_u8(vandq_u8(q4bits, m4b));
        let q4_hi = vreinterpretq_s8_u8(vshrq_n_u8(q4bits, 4));

        // sum(q8) over each 16-lane half, via dot with ones
        let sum_q8_lo = vaddvq_s32(vdotq_s32(mzero, q8bytes.0, ones));
        let sum_q8_hi = vaddvq_s32(vdotq_s32(mzero, q8bytes.1, ones));

        let sumi = vaddvq_s32(vdotq_s32(mzero, q4_lo, q8bytes.0)) - 8 * sum_q8_lo
            + vaddvq_s32(vdotq_s32(mzero, q4_hi, q8bytes.1))
            - 8 * sum_q8_hi;

        sumf += sumi as f32 * d;
    }

    sumf
}

/// Arch entry point: runtime dotprod detection, generic fallback.
pub unsafe fn ggml_vec_dot_q4_0_q8_0(n: usize, x: &[BlockQ4_0], y: &[BlockQ8_0]) -> f32 {
    assert_eq!(n % 32, 0);
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        unsafe { ggml_vec_dot_q4_0_q8_0_neon(n, x, y) }
    } else {
        super::quants_llama_generic::ggml_vec_dot_q4_0_q8_0_generic(n, x, y)
    }
}

// -- VerifiedEquivalent: the NEON rows (#34 A3; aarch64 -- rides #7) ---------
//
// AARCH64 ARM RAN (2026-12-25 merge resolution): the neon-kernels
// round (branch neon-kernels, issue #7) executed the full set on
// gx10-d33b -- 581/581 kernels lib, 1109/1109 workspace, 72/72
// C-vector crossvals, all 12 vec_dot kernels gated vs the scalar
// generic -- so the PENDING-arm caveat is retired. The bounds remain
// the recorded bands (one order above the in-file measured <= 1e-5).
//
// The family's optimized-vs-reference pairs: the NEON+dotprod kernels
// vs the scalar generic twins in quants_llama_generic.rs (llama.cpp
// quants.c's own scalar reference -- the same code the
// ScalarVecDotRegistry row anchors bit-exact vs ggml's C via the
// ggml_crossval_dot_q4_0/q8_0/q4k/q6k C-vectors on x86; the generic
// bodies are arch-neutral, so the anchor carries):
//  - q4_K / q6_K: a REAL f32 reassociation class (the NEON bodies fold
//    per-block sums into per-sub-block i32 dot chains scaled into one
//    f32 add per block-pair, vs the generic's per-sub-block f32
//    accumulation) -- measured <= 1e-5 rel by the in-file tests at
//    k up to 11008; the 1e-4 bound is the standing reassociation band
//    one order above it, NOT a worst-case tolerance;
//  - q4_0 / q8_0: INTEGER-EXACT in the quantized domain (exact i32
//    dot-product sums + a single f32 multiply per block -- the
//    in-file tests assert BIT-EQUALITY vs the generic twin), so the
//    stronger bit-exact claim is carried by those pins; the bound
//    stays non-zero per the standing SIMD-row discipline (the
//    Q4kDotQ8Avx2 precedent: bit-identical arms keep a band, the pins
//    carry the stronger claim).

/// Optimized-side marker: `ggml_vec_dot_q4_k_q8_k`'s NEON+dotprod
/// kernel (the aarch64 production arm; live via the quants_llama
/// re-export).
pub struct NeonVecDotQ4_KQ8_K;

impl crate::VerifiedEquivalent<super::vec_dot::ScalarVecDotRegistry> for NeonVecDotQ4_KQ8_K {
    /// Regression band one order above the in-file measured <= 1e-5
    /// band, NOT a worst-case tolerance -- see the module comment
    /// above. ARM RAN (neon-kernels round, issue #7).
    fn max_relative_error() -> f64 {
        1e-4
    }
    fn proof_name() -> &'static str {
        "unit:kernels ggml::quants_llama_neon test_q4k_q8k_neon_matches_generic \
         (k-ladder 256..11008, band 1e-5; ARM RAN (neon-kernels round, issue #7)) + \
         crossval:ggml_crossval_dot_q4k + crossval:ggml_crossval_dot_q4k_mb \
         (the generic twin's own bit-exact anchor)"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }
}

/// Optimized-side marker: `ggml_vec_dot_q6_k_q8_k`'s NEON+dotprod
/// kernel (the `isum - 32*isum_mins` bias-trick body --
/// integer-identical to the per-element -32 formulation).
pub struct NeonVecDotQ6_KQ8_K;

impl crate::VerifiedEquivalent<super::vec_dot::ScalarVecDotRegistry> for NeonVecDotQ6_KQ8_K {
    /// Regression band one order above the in-file measured <= 1e-5
    /// band, NOT a worst-case tolerance -- see the module comment
    /// above. ARM RAN (neon-kernels round, issue #7).
    fn max_relative_error() -> f64 {
        1e-4
    }
    fn proof_name() -> &'static str {
        "unit:kernels ggml::quants_llama_neon test_q6k_q8k_neon_matches_generic \
         (k-ladder 256..11008, band 1e-5; ARM RAN (neon-kernels round, issue #7)) + \
         crossval:ggml_crossval_dot_q6k + crossval:ggml_crossval_dot_q6k_mb \
         (the generic twin's own bit-exact anchor)"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }
}

/// Optimized-side marker: `ggml_vec_dot_q4_0_q8_0`'s NEON+dotprod
/// kernel (the folded -8*sum(q8) bias body -- integer-identical to the
/// scalar (nibble-8)*q8 formulation).
pub struct NeonVecDotQ4_0Q8_0;

impl crate::VerifiedEquivalent<super::vec_dot::ScalarVecDotRegistry> for NeonVecDotQ4_0Q8_0 {
    /// Non-zero per the standing SIMD-row discipline; the in-file test
    /// carries the STRONGER bit-exact pin (integer-exact + single f32
    /// multiply per block) -- see the module comment above. ARM RAN
    /// (neon-kernels round, issue #7).
    fn max_relative_error() -> f64 {
        1e-4
    }
    fn proof_name() -> &'static str {
        "unit:kernels ggml::quants_llama_neon test_q4_0_q8_0_neon_matches_generic \
         (BIT-EXACT assert_eq vs the generic twin, k-ladder 32..11008; \
         ARM RAN (neon-kernels round, issue #7)) + crossval:ggml_crossval_dot_q4_0 \
         (the generic twin's own bit-exact anchor)"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }
}

/// Optimized-side marker: `ggml_vec_dot_q8_0_q8_0`'s NEON+dotprod
/// kernel (exact i32 SDOT sums + the unchanged single f32 multiply per
/// block).
pub struct NeonVecDotQ8_0Q8_0;

impl crate::VerifiedEquivalent<super::vec_dot::ScalarVecDotRegistry> for NeonVecDotQ8_0Q8_0 {
    /// Non-zero per the standing SIMD-row discipline; the in-file test
    /// carries the STRONGER bit-exact pin -- see the module comment
    /// above. ARM RAN (neon-kernels round, issue #7).
    fn max_relative_error() -> f64 {
        1e-4
    }
    fn proof_name() -> &'static str {
        "unit:kernels ggml::quants_llama_neon test_q8_0_q8_0_neon_matches_generic \
         (BIT-EXACT assert_eq vs the generic twin, k-ladder 32..11008; \
         ARM RAN (neon-kernels round, issue #7)) + crossval:ggml_crossval_dot_q8_0 \
         (the generic twin's own bit-exact anchor)"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }
}

// ---------------------------------------------------------------------------

// -- ggml_vec_dot_q5_K_q8_K -- arm/quants.c ggml_vec_dot_q5_K_q8_K (NEON+DOTPROD) --

/// NEON + dotprod kernel. Translated from llama.cpp
/// ggml-cpu/arch/arm/quants.c, `#ifdef __ARM_NEON` branch of
/// ggml_vec_dot_q5_K_q8_K. The qh high-bit planes are consumed two bits per
/// 64-element iteration (one mutable shift of the loaded qh vectors across
/// the j loop, exactly as the C).
#[target_feature(enable = "neon,dotprod")]
unsafe fn ggml_vec_dot_q5_k_q8_k_neon(n: usize, x: &[BlockQ5K], y: &[BlockQ8K]) -> f32 {
    use std::arch::aarch64::*;

    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    let nb = n / QK_K;

    let m4b = vdupq_n_u8(0xf);
    let mone = vdupq_n_u8(1);
    let mtwo = vdupq_n_u8(2);
    let mzero = vdupq_n_s32(0);

    let mut sumf = 0.0f32;

    for i in 0..nb {
        let d = y[i].d * f16_to_f32(x[i].d);
        let dmin = y[i].d * f16_to_f32(x[i].dmin);

        let q8sums = vpaddq_s16(
            vld1q_s16(y[i].bsums.as_ptr()),
            vld1q_s16(y[i].bsums.as_ptr().add(8)),
        );

        // utmp[0..2] = x[i].scales as 3 little-endian u32; utmp[3] is scratch
        // for the mins bytes 4..7 (the C reuses utmp[3] the same way).
        let mut utmp = [0u32; 4];
        std::ptr::copy_nonoverlapping(x[i].scales.as_ptr(), utmp.as_mut_ptr() as *mut u8, 12);

        utmp[3] = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
        let uaux = utmp[1] & KMASK1;
        utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
        utmp[2] = uaux;
        utmp[0] &= KMASK1;

        // mins = bytes 8..16 of utmp (utmp[2], utmp[3]); scales = bytes 0..8
        let mins8 = vld1_u8((utmp.as_ptr() as *const u8).add(8));
        let mins: int16x8_t = vreinterpretq_s16_u16(vmovl_u8(mins8));
        let prod = vaddq_s32(
            vmull_s16(vget_low_s16(q8sums), vget_low_s16(mins)),
            vmull_s16(vget_high_s16(q8sums), vget_high_s16(mins)),
        );
        let sumi_mins = vaddvq_s32(prod);

        let scales: [u8; 8] = {
            let mut s = [0u8; 8];
            s[..4].copy_from_slice(&utmp[0].to_le_bytes());
            s[4..].copy_from_slice(&utmp[1].to_le_bytes());
            s
        };

        let q5 = x[i].qs.as_ptr();
        let qh = x[i].qh.as_ptr();
        let q8 = y[i].qs.as_ptr();

        let mut qhbits = vld1q_u8_x2(qh);

        let mut sumi = 0i32;

        for j in 0..QK_K / 64 {
            let q5bits = vld1q_u8_x2(q5.add(j * 32));
            let q8bytes = vld1q_s8_x4(q8.add(j * 64));

            let q5h_0 = vshlq_n_u8(vandq_u8(qhbits.0, mone), 4);
            let q5h_1 = vshlq_n_u8(vandq_u8(qhbits.1, mone), 4);
            let q5h_2 = vshlq_n_u8(vandq_u8(qhbits.0, mtwo), 3);
            let q5h_3 = vshlq_n_u8(vandq_u8(qhbits.1, mtwo), 3);
            qhbits.0 = vshrq_n_u8(qhbits.0, 2);
            qhbits.1 = vshrq_n_u8(qhbits.1, 2);

            let q5b_0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q5bits.0, m4b), q5h_0));
            let q5b_1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q5bits.1, m4b), q5h_1));
            let q5b_2 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q5bits.0, 4), q5h_2));
            let q5b_3 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q5bits.1, 4), q5h_3));

            sumi += vaddvq_s32(vdotq_s32(
                vdotq_s32(mzero, q5b_0, q8bytes.0),
                q5b_1,
                q8bytes.1,
            )) * scales[2 * j] as i32;
            sumi += vaddvq_s32(vdotq_s32(
                vdotq_s32(mzero, q5b_2, q8bytes.2),
                q5b_3,
                q8bytes.3,
            )) * scales[2 * j + 1] as i32;
        }

        sumf += d * sumi as f32 - dmin * sumi_mins as f32;
    }

    sumf
}

/// Arch entry point: runtime dotprod detection, generic fallback.
pub unsafe fn ggml_vec_dot_q5_k_q8_k(n: usize, x: &[BlockQ5K], y: &[BlockQ8K]) -> f32 {
    assert_eq!(n % QK_K, 0);
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        unsafe { ggml_vec_dot_q5_k_q8_k_neon(n, x, y) }
    } else {
        super::quants_llama_generic::ggml_vec_dot_q5_k_q8_k_generic(n, x, y)
    }
}

// -- ggml_vec_dot_q3_K_q8_K -- arm/quants.c ggml_vec_dot_q3_K_q8_K (NEON+DOTPROD) --

/// NEON + dotprod kernel. Translated from llama.cpp
/// ggml-cpu/arch/arm/quants.c, `#elif __ARM_NEON` branch of
/// ggml_vec_dot_q3_K_q8_K. The 3-bit values are built as `(bitpair & 3) -
/// 4*(1 - hmask_bit)` (the C's vbic form), and the per-16-element scale bias
/// is folded into the scale bytes (`scale -= 32`) instead of the values.
/// The hmask planes are consumed four bits per 128-element iteration (one
/// mutable `>>= 4` after j == 0, exactly as the C).
#[target_feature(enable = "neon,dotprod")]
unsafe fn ggml_vec_dot_q3_k_q8_k_neon(n: usize, x: &[BlockQ3K], y: &[BlockQ8K]) -> f32 {
    use std::arch::aarch64::*;

    const KMASK1: u32 = 0x03030303;
    const KMASK2: u32 = 0x0f0f0f0f;

    let nb = n / QK_K;

    let m3b = vdupq_n_u8(0x3);
    let vzero = vdupq_n_s32(0);

    let m0 = vdupq_n_u8(1);
    let m1 = vshlq_n_u8(m0, 1);
    let m2 = vshlq_n_u8(m0, 2);
    let m3 = vshlq_n_u8(m0, 3);

    let mut sum = 0.0f32;

    for i in 0..nb {
        let d = y[i].d * f16_to_f32(x[i].d);

        let q3 = x[i].qs.as_ptr();
        let qh = x[i].hmask.as_ptr();
        let q8 = y[i].qs.as_ptr();

        let mut qhbits = vld1q_u8_x2(qh);

        let mut isum = 0i32;

        // aux[0..2] = x[i].scales as 3 little-endian u32
        let mut aux = [0u32; 3];
        std::ptr::copy_nonoverlapping(x[i].scales.as_ptr(), aux.as_mut_ptr() as *mut u8, 12);

        let utmp = [
            (aux[0] & KMASK2) | ((aux[2] & KMASK1) << 4),
            (aux[1] & KMASK2) | (((aux[2] >> 2) & KMASK1) << 4),
            ((aux[0] >> 4) & KMASK2) | (((aux[2] >> 4) & KMASK1) << 4),
            ((aux[1] >> 4) & KMASK2) | (((aux[2] >> 6) & KMASK1) << 4),
        ];
        let mut scale = [0i8; 16];
        for (j, s) in scale.iter_mut().enumerate() {
            *s = ((utmp[j / 4] >> (8 * (j % 4))) & 0xff) as i8 - 32;
        }

        let mut sc = 0usize;

        for j in 0..QK_K / 128 {
            let q3bits = vld1q_u8_x2(q3.add(j * 32));
            let q8bytes_1 = vld1q_s8_x4(q8.add(j * 128));
            let q8bytes_2 = vld1q_s8_x4(q8.add(j * 128 + 64));

            // elements 128j..128j+64: bitpairs 0/1, hmask bits 0/1
            let q3h_0 = vshlq_n_u8(vbicq_u8(m0, qhbits.0), 2);
            let q3h_1 = vshlq_n_u8(vbicq_u8(m0, qhbits.1), 2);
            let q3h_2 = vshlq_n_u8(vbicq_u8(m1, qhbits.0), 1);
            let q3h_3 = vshlq_n_u8(vbicq_u8(m1, qhbits.1), 1);

            let q3b_0 = vsubq_s8(
                vreinterpretq_s8_u8(vandq_u8(q3bits.0, m3b)),
                vreinterpretq_s8_u8(q3h_0),
            );
            let q3b_1 = vsubq_s8(
                vreinterpretq_s8_u8(vandq_u8(q3bits.1, m3b)),
                vreinterpretq_s8_u8(q3h_1),
            );
            let q3b_2 = vsubq_s8(
                vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.0, 2), m3b)),
                vreinterpretq_s8_u8(q3h_2),
            );
            let q3b_3 = vsubq_s8(
                vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.1, 2), m3b)),
                vreinterpretq_s8_u8(q3h_3),
            );

            isum += vaddvq_s32(vdotq_s32(vzero, q3b_0, q8bytes_1.0)) * scale[sc] as i32;
            isum += vaddvq_s32(vdotq_s32(vzero, q3b_1, q8bytes_1.1)) * scale[sc + 1] as i32;
            isum += vaddvq_s32(vdotq_s32(vzero, q3b_2, q8bytes_1.2)) * scale[sc + 2] as i32;
            isum += vaddvq_s32(vdotq_s32(vzero, q3b_3, q8bytes_1.3)) * scale[sc + 3] as i32;
            sc += 4;

            // elements 128j+64..128j+128: bitpairs 2/3, hmask bits 2/3
            let q3h_0 = vbicq_u8(m2, qhbits.0);
            let q3h_1 = vbicq_u8(m2, qhbits.1);
            let q3h_2 = vshrq_n_u8(vbicq_u8(m3, qhbits.0), 1);
            let q3h_3 = vshrq_n_u8(vbicq_u8(m3, qhbits.1), 1);

            let q3b_0 = vsubq_s8(
                vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.0, 4), m3b)),
                vreinterpretq_s8_u8(q3h_0),
            );
            let q3b_1 = vsubq_s8(
                vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.1, 4), m3b)),
                vreinterpretq_s8_u8(q3h_1),
            );
            let q3b_2 = vsubq_s8(
                vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.0, 6), m3b)),
                vreinterpretq_s8_u8(q3h_2),
            );
            let q3b_3 = vsubq_s8(
                vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.1, 6), m3b)),
                vreinterpretq_s8_u8(q3h_3),
            );

            isum += vaddvq_s32(vdotq_s32(vzero, q3b_0, q8bytes_2.0)) * scale[sc] as i32;
            isum += vaddvq_s32(vdotq_s32(vzero, q3b_1, q8bytes_2.1)) * scale[sc + 1] as i32;
            isum += vaddvq_s32(vdotq_s32(vzero, q3b_2, q8bytes_2.2)) * scale[sc + 2] as i32;
            isum += vaddvq_s32(vdotq_s32(vzero, q3b_3, q8bytes_2.3)) * scale[sc + 3] as i32;
            sc += 4;

            if j == 0 {
                qhbits.0 = vshrq_n_u8(qhbits.0, 4);
                qhbits.1 = vshrq_n_u8(qhbits.1, 4);
            }
        }

        sum += d * isum as f32;
    }

    sum
}

/// Arch entry point: runtime dotprod detection, generic fallback.
pub unsafe fn ggml_vec_dot_q3_k_q8_k(n: usize, x: &[BlockQ3K], y: &[BlockQ8K]) -> f32 {
    assert_eq!(n % QK_K, 0);
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        unsafe { ggml_vec_dot_q3_k_q8_k_neon(n, x, y) }
    } else {
        super::quants_llama_generic::ggml_vec_dot_q3_k_q8_k_generic(n, x, y)
    }
}

// -- ggml_vec_dot_q2_K_q8_K -- arm/quants.c ggml_vec_dot_q2_K_q8_K (NEON+DOTPROD) --

/// NEON + dotprod kernel. Translated from llama.cpp
/// ggml-cpu/arch/arm/quants.c, `#elif __ARM_NEON` branch of
/// ggml_vec_dot_q2_K_q8_K. The C's SHIFT_MULTIPLY_ACCUM_WITH_SCALE macro is
/// unrolled (vshrq_n_u8 needs a const immediate): byte b bitpair p covers
/// element 32p+b, so each shift re-pairs the same q2 vectors with the next
/// 32-byte q8 slice.
#[target_feature(enable = "neon,dotprod")]
unsafe fn ggml_vec_dot_q2_k_q8_k_neon(n: usize, x: &[BlockQ2K], y: &[BlockQ8K]) -> f32 {
    use std::arch::aarch64::*;

    let nb = n / QK_K;

    let m3 = vdupq_n_u8(0x3);
    let m4 = vdupq_n_u8(0xF);
    let vzero = vdupq_n_s32(0);

    let mut sum = 0.0f32;
    let mut aux = [0u8; 16];

    for i in 0..nb {
        let d = y[i].d * f16_to_f32(x[i].d);
        let dmin = -y[i].d * f16_to_f32(x[i].dmin);

        let q2 = x[i].qs.as_ptr();
        let q8 = y[i].qs.as_ptr();
        let sc = x[i].scales.as_ptr();

        let mins_and_scales = vld1q_u8(sc);
        let scales = vandq_u8(mins_and_scales, m4);
        vst1q_u8(aux.as_mut_ptr(), scales);

        let mins = vshrq_n_u8(mins_and_scales, 4);
        let q8sums = vld1q_s16_x2(y[i].bsums.as_ptr());
        let mins16_0 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(mins)));
        let mins16_1 = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(mins)));
        let s0 = vaddq_s32(
            vmull_s16(vget_low_s16(mins16_0), vget_low_s16(q8sums.0)),
            vmull_s16(vget_high_s16(mins16_0), vget_high_s16(q8sums.0)),
        );
        let s1 = vaddq_s32(
            vmull_s16(vget_low_s16(mins16_1), vget_low_s16(q8sums.1)),
            vmull_s16(vget_high_s16(mins16_1), vget_high_s16(q8sums.1)),
        );
        sum += dmin * vaddvq_s32(vaddq_s32(s0, s1)) as f32;

        let mut isum = 0i32;
        let mut is = 0usize;

        for j in 0..QK_K / 128 {
            let q2bits = vld1q_u8_x2(q2.add(j * 32));
            let q8b = q8.add(j * 128);

            // shift 0 (elements 128j..128j+32)
            let q8bytes = vld1q_s8_x2(q8b);
            let q2b_0 = vreinterpretq_s8_u8(vandq_u8(q2bits.0, m3));
            let q2b_1 = vreinterpretq_s8_u8(vandq_u8(q2bits.1, m3));
            isum += vaddvq_s32(vdotq_s32(vzero, q2b_0, q8bytes.0)) * aux[is] as i32;
            isum += vaddvq_s32(vdotq_s32(vzero, q2b_1, q8bytes.1)) * aux[is + 1] as i32;

            // shift 2 (elements 128j+32..128j+64)
            let q8bytes = vld1q_s8_x2(q8b.add(32));
            let q2b_0 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2bits.0, 2), m3));
            let q2b_1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2bits.1, 2), m3));
            isum += vaddvq_s32(vdotq_s32(vzero, q2b_0, q8bytes.0)) * aux[is + 2] as i32;
            isum += vaddvq_s32(vdotq_s32(vzero, q2b_1, q8bytes.1)) * aux[is + 3] as i32;

            // shift 4 (elements 128j+64..128j+96)
            let q8bytes = vld1q_s8_x2(q8b.add(64));
            let q2b_0 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2bits.0, 4), m3));
            let q2b_1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2bits.1, 4), m3));
            isum += vaddvq_s32(vdotq_s32(vzero, q2b_0, q8bytes.0)) * aux[is + 4] as i32;
            isum += vaddvq_s32(vdotq_s32(vzero, q2b_1, q8bytes.1)) * aux[is + 5] as i32;

            // shift 6 (elements 128j+96..128j+128)
            let q8bytes = vld1q_s8_x2(q8b.add(96));
            let q2b_0 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2bits.0, 6), m3));
            let q2b_1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2bits.1, 6), m3));
            isum += vaddvq_s32(vdotq_s32(vzero, q2b_0, q8bytes.0)) * aux[is + 6] as i32;
            isum += vaddvq_s32(vdotq_s32(vzero, q2b_1, q8bytes.1)) * aux[is + 7] as i32;

            is += 8;
        }

        sum += d * isum as f32;
    }

    sum
}

/// Arch entry point: runtime dotprod detection, generic fallback.
pub unsafe fn ggml_vec_dot_q2_k_q8_k(n: usize, x: &[BlockQ2K], y: &[BlockQ8K]) -> f32 {
    assert_eq!(n % QK_K, 0);
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        unsafe { ggml_vec_dot_q2_k_q8_k_neon(n, x, y) }
    } else {
        super::quants_llama_generic::ggml_vec_dot_q2_k_q8_k_generic(n, x, y)
    }
}

// -- ggml_vec_dot_q4_1_q8_1 -- arm/quants.c ggml_vec_dot_q4_1_q8_1 (NEON+DOTPROD) --

/// NEON + dotprod kernel. Translated from llama.cpp
/// ggml-cpu/arch/arm/quants.c, `#if defined(__ARM_NEON)` branch of
/// ggml_vec_dot_q4_1_q8_1 (the nrc==1 path; the nrc==2 MATMUL_INT8 form is
/// outside tempura's vec_dot signature). Processes block PAIRS with two
/// f32x4 accumulators plus a scalar summs, exactly as the C; an odd tail
/// block falls through to the scalar loop.
#[target_feature(enable = "neon,dotprod")]
unsafe fn ggml_vec_dot_q4_1_q8_1_neon(n: usize, x: &[BlockQ4_1], y: &[BlockQ8_1]) -> f32 {
    use std::arch::aarch64::*;

    const QK: usize = 32;
    let nb = n / QK;

    let m4b = vdupq_n_u8(0x0F);
    let mzero = vdupq_n_s32(0);

    let mut sumv0 = vdupq_n_f32(0.0);
    let mut sumv1 = vdupq_n_f32(0.0);
    let mut summs = 0.0f32;

    let mut ib = 0usize;
    while ib + 1 < nb {
        let x0 = &x[ib];
        let x1 = &x[ib + 1];
        let y0 = &y[ib];
        let y1 = &y[ib + 1];

        summs += f16_to_f32(x0.m) * f16_to_f32(y0.s) + f16_to_f32(x1.m) * f16_to_f32(y1.s);

        let v0_0 = vld1q_u8(x0.qs.as_ptr());
        let v0_1 = vld1q_u8(x1.qs.as_ptr());

        let v0_0l = vreinterpretq_s8_u8(vandq_u8(v0_0, m4b));
        let v0_0h = vreinterpretq_s8_u8(vshrq_n_u8(v0_0, 4));
        let v0_1l = vreinterpretq_s8_u8(vandq_u8(v0_1, m4b));
        let v0_1h = vreinterpretq_s8_u8(vshrq_n_u8(v0_1, 4));

        let v1_0l = vld1q_s8(y0.qs.as_ptr());
        let v1_0h = vld1q_s8(y0.qs.as_ptr().add(16));
        let v1_1l = vld1q_s8(y1.qs.as_ptr());
        let v1_1h = vld1q_s8(y1.qs.as_ptr().add(16));

        let p_0 = vdotq_s32(vdotq_s32(mzero, v0_0l, v1_0l), v0_0h, v1_0h);
        let p_1 = vdotq_s32(vdotq_s32(mzero, v0_1l, v1_1l), v0_1h, v1_1h);

        sumv0 = vmlaq_n_f32(
            sumv0,
            vcvtq_f32_s32(p_0),
            f16_to_f32(x0.d) * f16_to_f32(y0.d),
        );
        sumv1 = vmlaq_n_f32(
            sumv1,
            vcvtq_f32_s32(p_1),
            f16_to_f32(x1.d) * f16_to_f32(y1.d),
        );

        ib += 2;
    }

    let mut sumf = vaddvq_f32(sumv0) + vaddvq_f32(sumv1) + summs;

    while ib < nb {
        let mut sumi0 = 0i32;
        let mut sumi1 = 0i32;
        for j in 0..QK / 2 {
            let v0 = (x[ib].qs[j] & 0x0F) as i32;
            let v1 = (x[ib].qs[j] >> 4) as i32;
            sumi0 += v0 * y[ib].qs[j] as i32;
            sumi1 += v1 * y[ib].qs[j + QK / 2] as i32;
        }
        let sumi = sumi0 + sumi1;
        sumf += (f16_to_f32(x[ib].d) * f16_to_f32(y[ib].d)) * sumi as f32
            + f16_to_f32(x[ib].m) * f16_to_f32(y[ib].s);
        ib += 1;
    }

    sumf
}

/// Arch entry point: runtime dotprod detection, generic fallback.
pub unsafe fn ggml_vec_dot_q4_1_q8_1(n: usize, x: &[BlockQ4_1], y: &[BlockQ8_1]) -> f32 {
    assert_eq!(n % 32, 0);
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        unsafe { ggml_vec_dot_q4_1_q8_1_neon(n, x, y) }
    } else {
        super::quants_llama_generic::ggml_vec_dot_q4_1_q8_1_generic(n, x, y)
    }
}

// -- ggml_vec_dot_q5_0_q8_0 -- arm/quants.c ggml_vec_dot_q5_0_q8_0 (NEON+DOTPROD) --

/// (!b) << 4 expansion table: byte k of entry b is 0x10 when bit k of b is
/// clear, 0x00 when set (llama.cpp's table_b2b_1, B8(10, 00)).
static TABLE_B2B_1: [u64; 256] = {
    let mut t = [0u64; 256];
    let mut b = 0usize;
    while b < 256 {
        let mut w = 0u64;
        let mut k = 0;
        while k < 8 {
            let byte: u8 = if (b >> k) & 1 == 1 { 0 } else { 0x10 };
            w |= (byte as u64) << (8 * k);
            k += 1;
        }
        t[b] = w;
        b += 1;
    }
    t
};

/// NEON + dotprod kernel. Translated from llama.cpp
/// ggml-cpu/arch/arm/quants.c, `#elif defined(__ARM_NEON)` branch of
/// ggml_vec_dot_q5_0_q8_0. The 5th-bit planes are expanded through the
/// (!b)<<4 table so `(nibble) - qhl` computes the centered 5-bit value in one
/// vsubq_s8; block PAIRS with two f32x4 accumulators, odd tail scalar.
#[target_feature(enable = "neon,dotprod")]
unsafe fn ggml_vec_dot_q5_0_q8_0_neon(n: usize, x: &[BlockQ5_0], y: &[BlockQ8_0]) -> f32 {
    use std::arch::aarch64::*;

    const QK: usize = 32;
    let nb = n / QK;

    let m4b = vdupq_n_u8(0x0F);
    let mzero = vdupq_n_s32(0);

    let mut sumv0 = vdupq_n_f32(0.0);
    let mut sumv1 = vdupq_n_f32(0.0);

    let mut ib = 0usize;
    while ib + 1 < nb {
        let x0 = &x[ib];
        let x1 = &x[ib + 1];
        let y0 = &y[ib];
        let y1 = &y[ib + 1];

        let qh0 = u32::from_le_bytes(x0.qh);
        let qh1 = u32::from_le_bytes(x1.qh);

        let mut tmp0 = [0u64; 4];
        let mut tmp1 = [0u64; 4];
        for (k, t) in tmp0.iter_mut().enumerate() {
            *t = TABLE_B2B_1[((qh0 >> (8 * k)) & 0xFF) as usize];
        }
        for (k, t) in tmp1.iter_mut().enumerate() {
            *t = TABLE_B2B_1[((qh1 >> (8 * k)) & 0xFF) as usize];
        }

        let qhl0 = vld1q_s8(tmp0.as_ptr() as *const i8);
        let qhh0 = vld1q_s8(tmp0.as_ptr().add(2) as *const i8);
        let qhl1 = vld1q_s8(tmp1.as_ptr() as *const i8);
        let qhh1 = vld1q_s8(tmp1.as_ptr().add(2) as *const i8);

        let v0_0 = vld1q_u8(x0.qs.as_ptr());
        let v0_1 = vld1q_u8(x1.qs.as_ptr());

        let v0_0l = vreinterpretq_s8_u8(vandq_u8(v0_0, m4b));
        let v0_0h = vreinterpretq_s8_u8(vshrq_n_u8(v0_0, 4));
        let v0_1l = vreinterpretq_s8_u8(vandq_u8(v0_1, m4b));
        let v0_1h = vreinterpretq_s8_u8(vshrq_n_u8(v0_1, 4));

        // add high bit and sub 16 (equivalent to sub 0x10 when bit is zero)
        let v0_0lf = vsubq_s8(v0_0l, qhl0);
        let v0_0hf = vsubq_s8(v0_0h, qhh0);
        let v0_1lf = vsubq_s8(v0_1l, qhl1);
        let v0_1hf = vsubq_s8(v0_1h, qhh1);

        let v1_0l = vld1q_s8(y0.qs.as_ptr());
        let v1_0h = vld1q_s8(y0.qs.as_ptr().add(16));
        let v1_1l = vld1q_s8(y1.qs.as_ptr());
        let v1_1h = vld1q_s8(y1.qs.as_ptr().add(16));

        sumv0 = vmlaq_n_f32(
            sumv0,
            vcvtq_f32_s32(vaddq_s32(
                vdotq_s32(mzero, v0_0lf, v1_0l),
                vdotq_s32(mzero, v0_0hf, v1_0h),
            )),
            f16_to_f32(x0.d) * f16_to_f32(y0.d),
        );
        sumv1 = vmlaq_n_f32(
            sumv1,
            vcvtq_f32_s32(vaddq_s32(
                vdotq_s32(mzero, v0_1lf, v1_1l),
                vdotq_s32(mzero, v0_1hf, v1_1h),
            )),
            f16_to_f32(x1.d) * f16_to_f32(y1.d),
        );

        ib += 2;
    }

    let mut sumf = vaddvq_f32(sumv0) + vaddvq_f32(sumv1);

    // odd tail block (scalar, mirroring the generic's op order)
    while ib < nb {
        let qh = u32::from_le_bytes(x[ib].qh);
        let mut sumi0 = 0i32;
        let mut sumi1 = 0i32;
        for j in 0..QK / 2 {
            let xh_0 = (((qh & (1u32 << j)) >> j) << 4) as u8;
            let xh_1 = ((qh & (1u32 << (j + 16))) >> (j + 12)) as u8;
            let x0 = (((x[ib].qs[j] & 0x0F) | xh_0) as i8 as i32) - 16;
            let x1 = (((x[ib].qs[j] >> 4) | xh_1) as i8 as i32) - 16;
            sumi0 += x0 * y[ib].qs[j] as i32;
            sumi1 += x1 * y[ib].qs[j + QK / 2] as i32;
        }
        let sumi = sumi0 + sumi1;
        sumf += (f16_to_f32(x[ib].d) * f16_to_f32(y[ib].d)) * sumi as f32;
        ib += 1;
    }

    sumf
}

/// Arch entry point: runtime dotprod detection, generic fallback.
pub unsafe fn ggml_vec_dot_q5_0_q8_0(n: usize, x: &[BlockQ5_0], y: &[BlockQ8_0]) -> f32 {
    assert_eq!(n % 32, 0);
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        unsafe { ggml_vec_dot_q5_0_q8_0_neon(n, x, y) }
    } else {
        super::quants_llama_generic::ggml_vec_dot_q5_0_q8_0_generic(n, x, y)
    }
}

// -- ggml_vec_dot_q5_1_q8_1 -- arm/quants.c ggml_vec_dot_q5_1_q8_1 (NEON+DOTPROD) --

/// (b) << 4 expansion table: byte k of entry b is 0x10 when bit k of b is
/// set, 0x00 when clear (llama.cpp's table_b2b_0, B8(00, 10)).
static TABLE_B2B_0: [u64; 256] = {
    let mut t = [0u64; 256];
    let mut b = 0usize;
    while b < 256 {
        let mut w = 0u64;
        let mut k = 0;
        while k < 8 {
            let byte: u8 = if (b >> k) & 1 == 1 { 0x10 } else { 0 };
            w |= (byte as u64) << (8 * k);
            k += 1;
        }
        t[b] = w;
        b += 1;
    }
    t
};

/// NEON + dotprod kernel. Translated from llama.cpp
/// ggml-cpu/arch/arm/quants.c, `#elif defined(__ARM_NEON)` branch of
/// ggml_vec_dot_q5_1_q8_1 (the nrc==1 path). The 5th-bit planes expand
/// through the (b)<<4 table and OR into the nibbles (no centering -- q5_1
/// carries the min in m*s); block PAIRS with two f32x4 accumulators plus two
/// scalar summs, odd tail scalar.
#[target_feature(enable = "neon,dotprod")]
unsafe fn ggml_vec_dot_q5_1_q8_1_neon(n: usize, x: &[BlockQ5_1], y: &[BlockQ8_1]) -> f32 {
    use std::arch::aarch64::*;

    const QK: usize = 32;
    let nb = n / QK;

    let m4b = vdupq_n_u8(0x0F);
    let mzero = vdupq_n_s32(0);

    let mut sumv0 = vdupq_n_f32(0.0);
    let mut sumv1 = vdupq_n_f32(0.0);
    let mut summs0 = 0.0f32;
    let mut summs1 = 0.0f32;

    let mut ib = 0usize;
    while ib + 1 < nb {
        let x0 = &x[ib];
        let x1 = &x[ib + 1];
        let y0 = &y[ib];
        let y1 = &y[ib + 1];

        summs0 += f16_to_f32(x0.m) * f16_to_f32(y0.s);
        summs1 += f16_to_f32(x1.m) * f16_to_f32(y1.s);

        let qh0 = u32::from_le_bytes(x0.qh);
        let qh1 = u32::from_le_bytes(x1.qh);

        let mut tmp0 = [0u64; 4];
        let mut tmp1 = [0u64; 4];
        for (k, t) in tmp0.iter_mut().enumerate() {
            *t = TABLE_B2B_0[((qh0 >> (8 * k)) & 0xFF) as usize];
        }
        for (k, t) in tmp1.iter_mut().enumerate() {
            *t = TABLE_B2B_0[((qh1 >> (8 * k)) & 0xFF) as usize];
        }

        let qhl0 = vld1q_s8(tmp0.as_ptr() as *const i8);
        let qhh0 = vld1q_s8(tmp0.as_ptr().add(2) as *const i8);
        let qhl1 = vld1q_s8(tmp1.as_ptr() as *const i8);
        let qhh1 = vld1q_s8(tmp1.as_ptr().add(2) as *const i8);

        let v0_0 = vld1q_u8(x0.qs.as_ptr());
        let v0_1 = vld1q_u8(x1.qs.as_ptr());

        let v0_0l = vreinterpretq_s8_u8(vandq_u8(v0_0, m4b));
        let v0_0h = vreinterpretq_s8_u8(vshrq_n_u8(v0_0, 4));
        let v0_1l = vreinterpretq_s8_u8(vandq_u8(v0_1, m4b));
        let v0_1h = vreinterpretq_s8_u8(vshrq_n_u8(v0_1, 4));

        // add high bit
        let v0_0lf = vorrq_s8(v0_0l, qhl0);
        let v0_0hf = vorrq_s8(v0_0h, qhh0);
        let v0_1lf = vorrq_s8(v0_1l, qhl1);
        let v0_1hf = vorrq_s8(v0_1h, qhh1);

        let v1_0l = vld1q_s8(y0.qs.as_ptr());
        let v1_0h = vld1q_s8(y0.qs.as_ptr().add(16));
        let v1_1l = vld1q_s8(y1.qs.as_ptr());
        let v1_1h = vld1q_s8(y1.qs.as_ptr().add(16));

        sumv0 = vmlaq_n_f32(
            sumv0,
            vcvtq_f32_s32(vaddq_s32(
                vdotq_s32(mzero, v0_0lf, v1_0l),
                vdotq_s32(mzero, v0_0hf, v1_0h),
            )),
            f16_to_f32(x0.d) * f16_to_f32(y0.d),
        );
        sumv1 = vmlaq_n_f32(
            sumv1,
            vcvtq_f32_s32(vaddq_s32(
                vdotq_s32(mzero, v0_1lf, v1_1l),
                vdotq_s32(mzero, v0_1hf, v1_1h),
            )),
            f16_to_f32(x1.d) * f16_to_f32(y1.d),
        );

        ib += 2;
    }

    let mut sumf = vaddvq_f32(sumv0) + vaddvq_f32(sumv1) + summs0 + summs1;

    // odd tail block (scalar, mirroring the generic's op order)
    while ib < nb {
        let qh = u32::from_le_bytes(x[ib].qh);
        let mut sumi0 = 0i32;
        let mut sumi1 = 0i32;
        for j in 0..QK / 2 {
            let xh_0 = (((qh >> j) << 4) & 0x10) as u8;
            let xh_1 = ((qh >> (j + 12)) & 0x10) as u8;
            let x0 = ((x[ib].qs[j] & 0xF) | xh_0) as i32;
            let x1 = ((x[ib].qs[j] >> 4) | xh_1) as i32;
            sumi0 += x0 * y[ib].qs[j] as i32;
            sumi1 += x1 * y[ib].qs[j + QK / 2] as i32;
        }
        let sumi = sumi0 + sumi1;
        sumf += (f16_to_f32(x[ib].d) * f16_to_f32(y[ib].d)) * sumi as f32
            + f16_to_f32(x[ib].m) * f16_to_f32(y[ib].s);
        ib += 1;
    }

    sumf
}

/// Arch entry point: runtime dotprod detection, generic fallback.
pub unsafe fn ggml_vec_dot_q5_1_q8_1(n: usize, x: &[BlockQ5_1], y: &[BlockQ8_1]) -> f32 {
    assert_eq!(n % 32, 0);
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        unsafe { ggml_vec_dot_q5_1_q8_1_neon(n, x, y) }
    } else {
        super::quants_llama_generic::ggml_vec_dot_q5_1_q8_1_generic(n, x, y)
    }
}

// -- ggml_vec_dot_q2_0_q8_0 -- arm/quants.c ggml_vec_dot_q2_0_q8_0 (NEON+DOTPROD) --

/// NEON + dotprod kernel. Translated from llama.cpp
/// ggml-cpu/arch/arm/quants.c, `#if defined(__ARM_NEON)` branch of
/// ggml_vec_dot_q2_0_q8_0 (upstream Q2_0, QK=64, value=(code-1)*d). The
/// 2-bit codes unpack through a vqtbl1q byte-replication table plus per-lane
/// NEGATED shift amounts (vshlq with a negative lane = right shift), then a
/// single -1 bias -- one vsub for the whole 16-lane group.
#[target_feature(enable = "neon,dotprod")]
unsafe fn ggml_vec_dot_q2_0_q8_0_neon(n: usize, x: &[BlockQ2_0], y: &[BlockQ8_0]) -> f32 {
    use std::arch::aarch64::*;

    const QK: usize = 64;
    let nb = n / QK;

    // Replicate pattern: each byte repeated 4 times
    const TBL_IDX_LO: [u8; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3];
    const TBL_IDX_HI: [u8; 16] = [4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7];
    // Right-shift amounts: 0,2,4,6 repeated for each group of 4 (negative =
    // right shift for vshlq)
    const SHIFT_VALS: [i8; 16] = [0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6];

    let idx_lo = vld1q_u8(TBL_IDX_LO.as_ptr());
    let idx_hi = vld1q_u8(TBL_IDX_HI.as_ptr());
    let shifts = vld1q_s8(SHIFT_VALS.as_ptr());
    let mask2 = vdupq_n_u8(0x03);
    let one = vdupq_n_s8(1);
    let mzero = vdupq_n_s32(0);

    let mut sumv = vdupq_n_f32(0.0);

    for i in 0..nb {
        let d0 = f16_to_f32(x[i].d);

        // one Q2_0 block (64 weights) maps to two Q8_0 blocks
        for k in 0..2usize {
            let yb = &y[i * 2 + k];
            let d1 = f16_to_f32(yb.d);

            let raw = vld1_u8(x[i].qs.as_ptr().add(k * 8));
            let raw16 = vcombine_u8(raw, raw);

            // first 16 elements: bytes 0..4 replicated, shift, mask, -1
            let bytes0 = vqtbl1q_u8(raw16, idx_lo);
            let qv0 = vsubq_s8(
                vreinterpretq_s8_u8(vandq_u8(vshlq_u8(bytes0, shifts), mask2)),
                one,
            );

            // second 16 elements: bytes 4..8
            let bytes1 = vqtbl1q_u8(raw16, idx_hi);
            let qv1 = vsubq_s8(
                vreinterpretq_s8_u8(vandq_u8(vshlq_u8(bytes1, shifts), mask2)),
                one,
            );

            let y0 = vld1q_s8(yb.qs.as_ptr());
            let y1 = vld1q_s8(yb.qs.as_ptr().add(16));

            let p0 = vdotq_s32(mzero, qv0, y0);
            let p1 = vdotq_s32(p0, qv1, y1);

            sumv = vmlaq_n_f32(sumv, vcvtq_f32_s32(p1), d0 * d1);
        }
    }

    vaddvq_f32(sumv)
}

/// Arch entry point: runtime dotprod detection, generic fallback.
pub unsafe fn ggml_vec_dot_q2_0_q8_0(n: usize, x: &[BlockQ2_0], y: &[BlockQ8_0]) -> f32 {
    assert_eq!(n % 64, 0);
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        unsafe { ggml_vec_dot_q2_0_q8_0_neon(n, x, y) }
    } else {
        super::quants_llama_generic::ggml_vec_dot_q2_0_q8_0_generic(n, x, y)
    }
}

// -- ggml_vec_dot_q1_0_q8_0 -- arm/quants.c ggml_vec_dot_q1_0_q8_0 (NEON+DOTPROD) --

/// NEON + dotprod kernel. Translated from llama.cpp
/// ggml-cpu/arch/arm/quants.c, `#if defined(__ARM_NEON)` branch of
/// ggml_vec_dot_q1_0_q8_0 (PrismML Q1_0, QK=128: 1 bit per weight, value
/// (bit ? +1 : -1) * d). The bit planes expand through TABLE_B2B_0, shift
/// down to 0/1, and center with 2*s - 1 to build the sign vectors.
#[target_feature(enable = "neon,dotprod")]
unsafe fn ggml_vec_dot_q1_0_q8_0_neon(n: usize, x: &[BlockQ1_0], y: &[BlockQ8_0]) -> f32 {
    use std::arch::aarch64::*;

    const QK: usize = 128;
    let nb = n / QK;

    let one8 = vdup_n_s8(1);
    let mzero = vdupq_n_s32(0);

    let mut sumv = vdupq_n_f32(0.0);

    for i in 0..nb {
        let d0 = f16_to_f32(x[i].d);

        // 4 Q8_0 blocks (32 elements each) per Q1_0 block
        for k in 0..4usize {
            let yb = &y[i * 4 + k];
            let d1 = f16_to_f32(yb.d);

            let bits = x[i].qs.as_ptr().add(k * 4);

            let y0 = vld1q_s8(yb.qs.as_ptr());
            let y1 = vld1q_s8(yb.qs.as_ptr().add(16));

            // bytes 0-1: bits for y0[0..16]; bytes 2-3: bits for y1[0..16]
            let expand0 = TABLE_B2B_0[*bits as usize];
            let expand1 = TABLE_B2B_0[*bits.add(1) as usize];
            let expand2 = TABLE_B2B_0[*bits.add(2) as usize];
            let expand3 = TABLE_B2B_0[*bits.add(3) as usize];

            let e0 = vcreate_u8(expand0);
            let e1 = vcreate_u8(expand1);
            let e2 = vcreate_u8(expand2);
            let e3 = vcreate_u8(expand3);

            // shift right by 4 to get 0 or 1, then 2*s - 1 -> {-1, +1}
            let s0 = vreinterpret_s8_u8(vshr_n_u8(e0, 4));
            let s1 = vreinterpret_s8_u8(vshr_n_u8(e1, 4));
            let s2 = vreinterpret_s8_u8(vshr_n_u8(e2, 4));
            let s3 = vreinterpret_s8_u8(vshr_n_u8(e3, 4));

            let s0 = vsub_s8(vadd_s8(s0, s0), one8);
            let s1 = vsub_s8(vadd_s8(s1, s1), one8);
            let s2 = vsub_s8(vadd_s8(s2, s2), one8);
            let s3 = vsub_s8(vadd_s8(s3, s3), one8);

            let signs0 = vcombine_s8(s0, s1);
            let signs1 = vcombine_s8(s2, s3);

            let p0 = vdotq_s32(mzero, signs0, y0);
            let p1 = vdotq_s32(p0, signs1, y1);

            sumv = vmlaq_n_f32(sumv, vcvtq_f32_s32(p1), d0 * d1);
        }
    }

    vaddvq_f32(sumv)
}

/// Arch entry point: runtime dotprod detection, generic fallback.
pub unsafe fn ggml_vec_dot_q1_0_q8_0(n: usize, x: &[BlockQ1_0], y: &[BlockQ8_0]) -> f32 {
    assert_eq!(n % 128, 0);
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        unsafe { ggml_vec_dot_q1_0_q8_0_neon(n, x, y) }
    } else {
        super::quants_llama_generic::ggml_vec_dot_q1_0_q8_0_generic(n, x, y)
    }
}

// ---------------------------------------------------------------------------
// Correctness tests: NEON vs the scalar generic reference (the ground truth).
// The vec_dots are integer-exact in the quantized domain; q8_0/q4_0 match
// bit-for-bit, q4_K/q6_K differ only in f32 reassociation of the block sums
// so they get a tight relative tolerance.
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::tests_support::{
        make_q1_0, make_q2_0, make_q2k, make_q3k, make_q4_0, make_q4_1, make_q4k, make_q5_0,
        make_q5_1, make_q5k, make_q6k, make_q8_0, make_q8_1, make_q8k, Rng,
    };
    use super::*;

    fn check_close(got: f32, want: f32, tol: f32, ctx: &str) {
        assert!(
            (got - want).abs() <= tol * want.abs().max(1.0),
            "{ctx}: NEON={got} generic={want} (|diff|={}, tol*max(1,|ref|)={})",
            (got - want).abs(),
            tol * want.abs().max(1.0)
        );
    }

    #[test]
    fn test_q4k_q8k_neon_matches_generic() {
        let mut rng = Rng::new(0xC0FFEE);
        for k in [256usize, 512, 4096, 11008] {
            let x: Vec<BlockQ4K> = (0..k / 256).map(|_| make_q4k(&mut rng)).collect();
            let y: Vec<BlockQ8K> = (0..k / 256).map(|_| make_q8k(&mut rng)).collect();
            let want =
                super::super::quants_llama_generic::ggml_vec_dot_q4_k_q8_k_generic(k, &x, &y);
            let got = unsafe { ggml_vec_dot_q4_k_q8_k(k, &x, &y) };
            check_close(got, want, 1e-5, &format!("q4_K_q8_K k={k}"));
        }
    }

    #[test]
    fn test_q6k_q8k_neon_matches_generic() {
        let mut rng = Rng::new(0xBADCAFE);
        for k in [256usize, 512, 4096, 11008] {
            let x: Vec<BlockQ6K> = (0..k / 256).map(|_| make_q6k(&mut rng)).collect();
            let y: Vec<BlockQ8K> = (0..k / 256).map(|_| make_q8k(&mut rng)).collect();
            let want =
                super::super::quants_llama_generic::ggml_vec_dot_q6_k_q8_k_generic(k, &x, &y);
            let got = unsafe { ggml_vec_dot_q6_k_q8_k(k, &x, &y) };
            check_close(got, want, 1e-5, &format!("q6_K_q8_K k={k}"));
        }
    }

    #[test]
    fn test_q4_1_q8_1_neon_matches_generic() {
        let mut rng = Rng::new(0x41FA7);
        for k in [32usize, 33 * 32, 4096, 11008] {
            let x: Vec<BlockQ4_1> = (0..k / 32).map(|_| make_q4_1(&mut rng)).collect();
            let y: Vec<BlockQ8_1> = (0..k / 32).map(|_| make_q8_1(&mut rng)).collect();
            let want =
                super::super::quants_llama_generic::ggml_vec_dot_q4_1_q8_1_generic(k, &x, &y);
            let got = unsafe { ggml_vec_dot_q4_1_q8_1(k, &x, &y) };
            // 1e-4: the m*s min term can cancel against d*sumi, and
            // rel-to-result inflates on small results (measured band
            // <=3.3e-6 over 16 seed draws). Integer-exact in the quantized
            // domain; a real decode bug is percent-level.
            check_close(got, want, 1e-4, &format!("q4_1_q8_1 k={k}"));
        }
    }

    #[test]
    fn test_q5_0_q8_0_neon_matches_generic() {
        let mut rng = Rng::new(0x50A7E);
        for k in [32usize, 33 * 32, 4096, 11008] {
            let x: Vec<BlockQ5_0> = (0..k / 32).map(|_| make_q5_0(&mut rng)).collect();
            let y: Vec<BlockQ8_0> = (0..k / 32).map(|_| make_q8_0(&mut rng)).collect();
            let want =
                super::super::quants_llama_generic::ggml_vec_dot_q5_0_q8_0_generic(k, &x, &y);
            let got = unsafe { ggml_vec_dot_q5_0_q8_0(k, &x, &y) };
            // 1e-4: pair accumulators vs the generic's per-block scalar sum,
            // rel-to-result inflates on near-cancelling draws (measured band
            // <=6.1e-6 over 16 draws, worst at |result|=2.8). Integer-exact
            // in the quantized domain; a real decode bug is percent-level.
            check_close(got, want, 1e-4, &format!("q5_0_q8_0 k={k}"));
        }
    }

    #[test]
    fn test_q5_1_q8_1_neon_matches_generic() {
        let mut rng = Rng::new(0x51B13);
        for k in [32usize, 33 * 32, 4096, 11008] {
            let x: Vec<BlockQ5_1> = (0..k / 32).map(|_| make_q5_1(&mut rng)).collect();
            let y: Vec<BlockQ8_1> = (0..k / 32).map(|_| make_q8_1(&mut rng)).collect();
            let want =
                super::super::quants_llama_generic::ggml_vec_dot_q5_1_q8_1_generic(k, &x, &y);
            let got = unsafe { ggml_vec_dot_q5_1_q8_1(k, &x, &y) };
            check_close(got, want, 1e-4, &format!("q5_1_q8_1 k={k}"));
        }
    }

    #[test]
    fn test_q1_0_q8_0_neon_matches_generic() {
        let mut rng = Rng::new(0x10CA7);
        for k in [128usize, 2 * 128, 4096, 11008] {
            let x: Vec<BlockQ1_0> = (0..k / 128).map(|_| make_q1_0(&mut rng)).collect();
            let y: Vec<BlockQ8_0> = (0..k / 32).map(|_| make_q8_0(&mut rng)).collect();
            let want =
                super::super::quants_llama_generic::ggml_vec_dot_q1_0_q8_0_generic(k, &x, &y);
            let got = unsafe { ggml_vec_dot_q1_0_q8_0(k, &x, &y) };
            // 1e-4: the generic does per-Q8-block f32 adds while NEON keeps
            // one global f32x4 accumulator (measured band <=4.9e-6 over 16
            // draws incl. |result|<2). Integer-exact in the quantized
            // domain; a real decode bug is percent-level.
            check_close(got, want, 1e-4, &format!("q1_0_q8_0 k={k}"));
        }
    }

    #[test]
    fn test_q2_0_q8_0_neon_matches_generic() {
        let mut rng = Rng::new(0x20B50);
        for k in [64usize, 2 * 64, 4096, 11008] {
            let x: Vec<BlockQ2_0> = (0..k / 64).map(|_| make_q2_0(&mut rng)).collect();
            let y: Vec<BlockQ8_0> = (0..k / 32).map(|_| make_q8_0(&mut rng)).collect();
            let want =
                super::super::quants_llama_generic::ggml_vec_dot_q2_0_q8_0_generic(k, &x, &y);
            let got = unsafe { ggml_vec_dot_q2_0_q8_0(k, &x, &y) };
            // 1e-4: the generic does per-Q8-block f32 adds while NEON keeps
            // one global f32x4 accumulator (measured band <=2.1e-6 over 16
            // draws incl. |result|~1). Integer-exact in the quantized
            // domain; a real decode bug is percent-level.
            check_close(got, want, 1e-4, &format!("q2_0_q8_0 k={k}"));
        }
    }

    #[test]
    fn test_q2k_q8k_neon_matches_generic() {
        let mut rng = Rng::new(0x2BAD);
        for k in [256usize, 512, 4096, 11008] {
            let x: Vec<BlockQ2K> = (0..k / 256).map(|_| make_q2k(&mut rng)).collect();
            let y: Vec<BlockQ8K> = (0..k / 256).map(|_| make_q8k(&mut rng)).collect();
            let want =
                super::super::quants_llama_generic::ggml_vec_dot_q2_k_q8_k_generic(k, &x, &y);
            let got = unsafe { ggml_vec_dot_q2_k_q8_k(k, &x, &y) };
            // 1e-4 for the same reason as q5_K: the dmin*summins term can
            // nearly cancel d*isum, and rel-to-result inflates on small
            // results (measured band <=3.5e-6 over 16 seed draws). Integer-
            // exact in the quantized domain; a real decode bug is
            // percent-level.
            check_close(got, want, 1e-4, &format!("q2_K_q8_K k={k}"));
        }
    }

    #[test]
    fn test_q3k_q8k_neon_matches_generic() {
        let mut rng = Rng::new(0x3C0DE);
        for k in [256usize, 512, 4096, 11008] {
            let x: Vec<BlockQ3K> = (0..k / 256).map(|_| make_q3k(&mut rng)).collect();
            let y: Vec<BlockQ8K> = (0..k / 256).map(|_| make_q8k(&mut rng)).collect();
            let want =
                super::super::quants_llama_generic::ggml_vec_dot_q3_k_q8_k_generic(k, &x, &y);
            let got = unsafe { ggml_vec_dot_q3_k_q8_k(k, &x, &y) };
            check_close(got, want, 1e-5, &format!("q3_K_q8_K k={k}"));
        }
    }

    #[test]
    fn test_q5k_q8k_neon_matches_generic() {
        let mut rng = Rng::new(0xCAFE5);
        for k in [256usize, 512, 4096, 11008] {
            let x: Vec<BlockQ5K> = (0..k / 256).map(|_| make_q5k(&mut rng)).collect();
            let y: Vec<BlockQ8K> = (0..k / 256).map(|_| make_q8k(&mut rng)).collect();
            let want =
                super::super::quants_llama_generic::ggml_vec_dot_q5_k_q8_k_generic(k, &x, &y);
            let got = unsafe { ggml_vec_dot_q5_k_q8_k(k, &x, &y) };
            // 1e-4, not the q4_K/q6_K 1e-5: the generic keeps 8 lane
            // accumulators across blocks while NEON sums per block, and the
            // d*sumi - dmin*sumi_mins cancellation inflates rel-to-result on
            // small results (measured band: <=4.6e-7 at |result|>1e4 across
            // 16 seed draws, 1.4e-5 on a near-cancelling bench draw).
            // Integer-exact in the quantized domain; a real decode bug
            // (scale nibble / qh bit) is a percent-level error.
            check_close(got, want, 1e-4, &format!("q5_K_q8_K k={k}"));
        }
    }

    #[test]
    fn test_q8_0_q8_0_neon_matches_generic() {
        let mut rng = Rng::new(0x5EED);
        for k in [32usize, 4096, 11008] {
            let x: Vec<BlockQ8_0> = (0..k / 32).map(|_| make_q8_0(&mut rng)).collect();
            let y: Vec<BlockQ8_0> = (0..k / 32).map(|_| make_q8_0(&mut rng)).collect();
            let want =
                super::super::quants_llama_generic::ggml_vec_dot_q8_0_q8_0_generic(k, &x, &y);
            let got = unsafe { ggml_vec_dot_q8_0_q8_0(k, &x, &y) };
            // integer-exact in the quantized domain, single f32 mult per block
            assert_eq!(got, want, "q8_0_q8_0 k={k}");
        }
    }

    #[test]
    fn test_q4_0_q8_0_neon_matches_generic() {
        let mut rng = Rng::new(0xD00D);
        for k in [32usize, 4096, 11008] {
            let x: Vec<BlockQ4_0> = (0..k / 32).map(|_| make_q4_0(&mut rng)).collect();
            let y: Vec<BlockQ8_0> = (0..k / 32).map(|_| make_q8_0(&mut rng)).collect();
            let want =
                super::super::quants_llama_generic::ggml_vec_dot_q4_0_q8_0_generic(k, &x, &y);
            let got = unsafe { ggml_vec_dot_q4_0_q8_0(k, &x, &y) };
            assert_eq!(got, want, "q4_0_q8_0 k={k}");
        }
    }
}

// ---------------------------------------------------------------------------
// Bench: NEON vs scalar generic at realistic decode-GEMV shapes.
// Run: cargo test -p tempura-kernels --release -- neon_bench --nocapture --ignored
// Mirrors the x86-gated ggml/bench.rs pattern (Instant-based, #[ignore]d).
// ---------------------------------------------------------------------------
#[cfg(test)]
mod neon_bench {
    use super::tests_support::*;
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
    fn neon_bench_vec_dots() {
        for k in [4096usize, 11008] {
            // -- q4_K_q8_K (~62% of decode cycles per the profiling note) --
            let nb = k / 256;
            let mut rng = Rng::new(0xBE_EF0F);
            let x4: Vec<BlockQ4K> = (0..nb).map(|_| make_q4k(&mut rng)).collect();
            let y: Vec<BlockQ8K> = (0..nb).map(|_| make_q8k(&mut rng)).collect();
            let (t_scalar, want) = bench(
                || super::super::quants_llama_generic::ggml_vec_dot_q4_k_q8_k_generic(k, &x4, &y),
                200,
            );
            let (t_neon, got) = bench(|| unsafe { ggml_vec_dot_q4_k_q8_k(k, &x4, &y) }, 200);
            report("q4_K_q8_K", k, t_scalar, t_neon, want, got, 144.0 / 256.0);

            // -- q6_K_q8_K --
            let x6: Vec<BlockQ6K> = (0..nb).map(|_| make_q6k(&mut rng)).collect();
            let (t_scalar, want) = bench(
                || super::super::quants_llama_generic::ggml_vec_dot_q6_k_q8_k_generic(k, &x6, &y),
                200,
            );
            let (t_neon, got) = bench(|| unsafe { ggml_vec_dot_q6_k_q8_k(k, &x6, &y) }, 200);
            report("q6_K_q8_K", k, t_scalar, t_neon, want, got, 210.0 / 256.0);

            // -- q2_K_q8_K --
            let x2: Vec<BlockQ2K> = (0..nb).map(|_| make_q2k(&mut rng)).collect();
            let (t_scalar, want) = bench(
                || super::super::quants_llama_generic::ggml_vec_dot_q2_k_q8_k_generic(k, &x2, &y),
                200,
            );
            let (t_neon, got) = bench(|| unsafe { ggml_vec_dot_q2_k_q8_k(k, &x2, &y) }, 200);
            report("q2_K_q8_K", k, t_scalar, t_neon, want, got, 84.0 / 256.0);

            // -- q3_K_q8_K --
            let x3: Vec<BlockQ3K> = (0..nb).map(|_| make_q3k(&mut rng)).collect();
            let (t_scalar, want) = bench(
                || super::super::quants_llama_generic::ggml_vec_dot_q3_k_q8_k_generic(k, &x3, &y),
                200,
            );
            let (t_neon, got) = bench(|| unsafe { ggml_vec_dot_q3_k_q8_k(k, &x3, &y) }, 200);
            report("q3_K_q8_K", k, t_scalar, t_neon, want, got, 110.0 / 256.0);

            // -- q5_K_q8_K --
            let x5: Vec<BlockQ5K> = (0..nb).map(|_| make_q5k(&mut rng)).collect();
            let (t_scalar, want) = bench(
                || super::super::quants_llama_generic::ggml_vec_dot_q5_k_q8_k_generic(k, &x5, &y),
                200,
            );
            let (t_neon, got) = bench(|| unsafe { ggml_vec_dot_q5_k_q8_k(k, &x5, &y) }, 200);
            report("q5_K_q8_K", k, t_scalar, t_neon, want, got, 176.0 / 256.0);
        }
        for k in [4096usize, 11008] {
            let nb = k / 32;
            let mut rng = Rng::new(0xBE_EF0F0);
            let y8: Vec<BlockQ8_0> = (0..nb).map(|_| make_q8_0(&mut rng)).collect();

            let x10: Vec<BlockQ1_0> = (0..(k / 128)).map(|_| make_q1_0(&mut rng)).collect();
            let (t_scalar, want) = bench(
                || super::super::quants_llama_generic::ggml_vec_dot_q1_0_q8_0_generic(k, &x10, &y8),
                200,
            );
            let (t_neon, got) = bench(|| unsafe { ggml_vec_dot_q1_0_q8_0(k, &x10, &y8) }, 200);
            report("q1_0_q8_0", k, t_scalar, t_neon, want, got, 18.0 / 128.0);

            let x20: Vec<BlockQ2_0> = (0..(k / 64)).map(|_| make_q2_0(&mut rng)).collect();
            let (t_scalar, want) = bench(
                || super::super::quants_llama_generic::ggml_vec_dot_q2_0_q8_0_generic(k, &x20, &y8),
                200,
            );
            let (t_neon, got) = bench(|| unsafe { ggml_vec_dot_q2_0_q8_0(k, &x20, &y8) }, 200);
            report("q2_0_q8_0", k, t_scalar, t_neon, want, got, 18.0 / 64.0);

            let x4: Vec<BlockQ4_0> = (0..nb).map(|_| make_q4_0(&mut rng)).collect();
            let x41: Vec<BlockQ4_1> = (0..nb).map(|_| make_q4_1(&mut rng)).collect();
            let y81: Vec<BlockQ8_1> = (0..nb).map(|_| make_q8_1(&mut rng)).collect();
            let x8: Vec<BlockQ8_0> = (0..nb).map(|_| make_q8_0(&mut rng)).collect();

            let (t_scalar, want) = bench(
                || {
                    super::super::quants_llama_generic::ggml_vec_dot_q4_1_q8_1_generic(
                        k, &x41, &y81,
                    )
                },
                200,
            );
            let (t_neon, got) = bench(|| unsafe { ggml_vec_dot_q4_1_q8_1(k, &x41, &y81) }, 200);
            report("q4_1_q8_1", k, t_scalar, t_neon, want, got, 20.0 / 32.0);

            let x50: Vec<BlockQ5_0> = (0..nb).map(|_| make_q5_0(&mut rng)).collect();
            let (t_scalar, want) = bench(
                || super::super::quants_llama_generic::ggml_vec_dot_q5_0_q8_0_generic(k, &x50, &y8),
                200,
            );
            let (t_neon, got) = bench(|| unsafe { ggml_vec_dot_q5_0_q8_0(k, &x50, &y8) }, 200);
            report("q5_0_q8_0", k, t_scalar, t_neon, want, got, 22.0 / 32.0);

            let x51: Vec<BlockQ5_1> = (0..nb).map(|_| make_q5_1(&mut rng)).collect();
            let (t_scalar, want) = bench(
                || {
                    super::super::quants_llama_generic::ggml_vec_dot_q5_1_q8_1_generic(
                        k, &x51, &y81,
                    )
                },
                200,
            );
            let (t_neon, got) = bench(|| unsafe { ggml_vec_dot_q5_1_q8_1(k, &x51, &y81) }, 200);
            report("q5_1_q8_1", k, t_scalar, t_neon, want, got, 24.0 / 32.0);

            let (t_scalar, want) = bench(
                || super::super::quants_llama_generic::ggml_vec_dot_q4_0_q8_0_generic(k, &x4, &y8),
                200,
            );
            let (t_neon, got) = bench(|| unsafe { ggml_vec_dot_q4_0_q8_0(k, &x4, &y8) }, 200);
            report("q4_0_q8_0", k, t_scalar, t_neon, want, got, 18.0 / 32.0);

            let (t_scalar, want) = bench(
                || super::super::quants_llama_generic::ggml_vec_dot_q8_0_q8_0_generic(k, &x8, &y8),
                200,
            );
            let (t_neon, got) = bench(|| unsafe { ggml_vec_dot_q8_0_q8_0(k, &x8, &y8) }, 200);
            report("q8_0_q8_0", k, t_scalar, t_neon, want, got, 34.0 / 32.0);
        }
    }

    fn report(
        name: &str,
        k: usize,
        t_scalar: f64,
        t_neon: f64,
        want: f32,
        got: f32,
        weight_bytes_per_elem: f64,
    ) {
        let weight_bytes = k as f64 * weight_bytes_per_elem;
        let t_scalar_us = t_scalar * 1e6;
        let t_neon_us = t_neon * 1e6;
        let gb_s = weight_bytes / t_neon / 1e9;
        let scalar_gb_s = weight_bytes / t_scalar / 1e9;
        eprintln!(
            "{name} k={k}: scalar {t_scalar_us:.3} us ({scalar_gb_s:.2} GB/s) | NEON {t_neon_us:.3} us ({gb_s:.2} GB/s) | speedup {:.2}x | check: {got} vs {want}",
            t_scalar / t_neon,
        );
    }
}

// shared test-data helpers (used by both the correctness tests and the bench;
// pub(crate) so the SVE sibling module's tests/benches reuse the same makers)
#[cfg(test)]
pub(crate) mod tests_support {
    use super::super::blocks::{
        BlockQ1_0, BlockQ2K, BlockQ2_0, BlockQ3K, BlockQ4K, BlockQ4_0, BlockQ4_1, BlockQ5K,
        BlockQ5_0, BlockQ5_1, BlockQ6K, BlockQ8K, BlockQ8_0, BlockQ8_1,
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

    pub fn make_q1_0(rng: &mut Rng) -> BlockQ1_0 {
        BlockQ1_0 {
            d: rng.f16_scale(),
            qs: [(); 16].map(|_| rng.byte()),
        }
    }

    pub fn make_q2_0(rng: &mut Rng) -> BlockQ2_0 {
        BlockQ2_0 {
            d: rng.f16_scale(),
            qs: [(); 16].map(|_| rng.byte()),
        }
    }

    pub fn make_q2k(rng: &mut Rng) -> BlockQ2K {
        BlockQ2K {
            scales: [(); 16].map(|_| rng.byte()),
            qs: [(); 64].map(|_| rng.byte()),
            d: rng.f16_scale(),
            dmin: rng.f16_scale(),
        }
    }

    pub fn make_q3k(rng: &mut Rng) -> BlockQ3K {
        BlockQ3K {
            hmask: [(); 32].map(|_| rng.byte()),
            qs: [(); 64].map(|_| rng.byte()),
            scales: [(); 12].map(|_| rng.byte()),
            d: rng.f16_scale(),
        }
    }

    pub fn make_q4_1(rng: &mut Rng) -> BlockQ4_1 {
        BlockQ4_1 {
            d: rng.f16_scale(),
            m: rng.f16_scale(),
            qs: [(); 16].map(|_| rng.byte()),
        }
    }

    /// Q8_1 with the realistic s = f16(d * sum(qs)) relationship
    /// (quantize_row_q8_1's layout, exercised by quantize.rs's q8_1_sum_field).
    pub fn make_q8_1(rng: &mut Rng) -> BlockQ8_1 {
        let qs: [i8; 32] = [(); 32].map(|_| rng.i8());
        let d = 0.001 + (rng.next_u64() % 10_000) as f32 / 10_000.0 * 0.1;
        let sum: i32 = qs.iter().map(|&v| v as i32).sum();
        BlockQ8_1 {
            d: super::super::helpers::f32_to_f16(d),
            s: super::super::helpers::f32_to_f16(d * sum as f32),
            qs,
        }
    }

    pub fn make_q5_0(rng: &mut Rng) -> BlockQ5_0 {
        BlockQ5_0 {
            d: rng.f16_scale(),
            qh: [(); 4].map(|_| rng.byte()),
            qs: [(); 16].map(|_| rng.byte()),
        }
    }

    pub fn make_q5_1(rng: &mut Rng) -> BlockQ5_1 {
        BlockQ5_1 {
            d: rng.f16_scale(),
            m: rng.f16_scale(),
            qh: [(); 4].map(|_| rng.byte()),
            qs: [(); 16].map(|_| rng.byte()),
        }
    }

    pub fn make_q4k(rng: &mut Rng) -> BlockQ4K {
        BlockQ4K {
            d: rng.f16_scale(),
            dmin: rng.f16_scale(),
            scales: [(); 12].map(|_| rng.byte()),
            qs: [(); 128].map(|_| rng.byte()),
        }
    }

    pub fn make_q5k(rng: &mut Rng) -> BlockQ5K {
        BlockQ5K {
            d: rng.f16_scale(),
            dmin: rng.f16_scale(),
            scales: [(); 12].map(|_| rng.byte()),
            qh: [(); 32].map(|_| rng.byte()),
            qs: [(); 128].map(|_| rng.byte()),
        }
    }

    pub fn make_q6k(rng: &mut Rng) -> BlockQ6K {
        BlockQ6K {
            ql: [(); 128].map(|_| rng.byte()),
            qh: [(); 64].map(|_| rng.byte()),
            scales: [(); 16].map(|_| rng.i8()),
            d: rng.f16_scale(),
        }
    }

    pub fn make_q4_0(rng: &mut Rng) -> BlockQ4_0 {
        BlockQ4_0 {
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
}

// ---------------------------------------------------------------------------
// C-vector cross-validation for the q2_K/q3_K NEON kernels (tests-ggml/:
// the #47 close-out's last recorded residual closed, 2026-12-28 -- these
// two formats were the round-2 "uncovered formats" whose NEON kernels
// gated vs the scalar-generic oracle only; the mb C vectors now exist and
// the kernels gate against the EXTERNAL ggml-generic oracle like every
// other format). Routed through THIS module's runtime-detecting
// dispatchers (the vec_dot_neon_tq/iq convention); the tolerance is each
// kernel's own vs-generic reassociation class (the in-file measured
// bands: q2_K <=3.5e-6 over 16 seed draws, gated 1e-4 for the
// dmin-cancellation class; q3_K gated 1e-5) -- integer-exact in the
// quantized domain, so a real decode bug is percent-level and blows
// through the band. TEMPURA_CROSSVAL_STRICT fail-closes on missing
// vectors; ulps print for the on-node record.
// ---------------------------------------------------------------------------
#[cfg(test)]
mod crossval {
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
                panic!("STRICT: missing {case} vectors (run tests-ggml/run_crossval.sh)");
            }
            eprintln!("SKIP: {case} vectors not generated (run tests-ggml/run_crossval.sh)");
            return None;
        };
        let Some(expected) = load_f32(dot_file) else {
            if strict() {
                panic!("STRICT: missing {dot_file}");
            }
            eprintln!("SKIP: {case} dot vector not generated");
            return None;
        };
        Some((w, a, expected))
    }

    fn assert_band(case: &str, got: f32, expected: f32, tol: f32) {
        let ulps = (got.to_bits() as i64 - expected.to_bits() as i64).unsigned_abs();
        let diff = (got - expected).abs();
        eprintln!("{case}: got={got:.8} expected={expected:.8} ulps={ulps} abs={diff:.3e}");
        assert!(
            diff <= tol * expected.abs().max(1.0),
            "{case}: NEON {got:.8} ({:#x}) vs ggml {expected:.8} ({:#x}), ulps={ulps} \
             -- reassociation band violated (ggml scalar-generic oracle, tol {tol})",
            got.to_bits(),
            expected.to_bits()
        );
    }

    #[test]
    fn ggml_crossval_dot_q2k_neon() {
        let case = "Q2_K x Q8_K NEON dot";
        let Some((w, a, expected)) = load_case(
            case,
            "q2k_quantized.bin",
            "q2k_q8k_activations.bin",
            "q2k_ggml_dot.bin",
        ) else {
            return;
        };
        let n = 256;
        let x: &[BlockQ2K] =
            unsafe { std::slice::from_raw_parts(w.as_ptr() as *const BlockQ2K, n / 256) };
        let y: &[BlockQ8K] =
            unsafe { std::slice::from_raw_parts(a.as_ptr() as *const BlockQ8K, n / 256) };
        let got = unsafe { ggml_vec_dot_q2_k_q8_k(n, x, y) };
        assert_band(case, got, expected, 1e-4);
    }

    #[test]
    fn ggml_crossval_dot_q2k_mb_neon() {
        let case = "Q2_K x Q8_K NEON mb dot";
        let Some((w, a, expected)) = load_case(
            case,
            "q2k_mb_weights.bin",
            "q2k_mb_activations.bin",
            "q2k_mb_ggml_dot.bin",
        ) else {
            return;
        };
        let n = 1024;
        let x: &[BlockQ2K] =
            unsafe { std::slice::from_raw_parts(w.as_ptr() as *const BlockQ2K, n / 256) };
        let y: &[BlockQ8K] =
            unsafe { std::slice::from_raw_parts(a.as_ptr() as *const BlockQ8K, n / 256) };
        let got = unsafe { ggml_vec_dot_q2_k_q8_k(n, x, y) };
        assert_band(case, got, expected, 1e-4);
    }

    #[test]
    fn ggml_crossval_dot_q3k_neon() {
        let case = "Q3_K x Q8_K NEON dot";
        let Some((w, a, expected)) = load_case(
            case,
            "q3k_quantized.bin",
            "q3k_q8k_activations.bin",
            "q3k_ggml_dot.bin",
        ) else {
            return;
        };
        let n = 256;
        let x: &[BlockQ3K] =
            unsafe { std::slice::from_raw_parts(w.as_ptr() as *const BlockQ3K, n / 256) };
        let y: &[BlockQ8K] =
            unsafe { std::slice::from_raw_parts(a.as_ptr() as *const BlockQ8K, n / 256) };
        let got = unsafe { ggml_vec_dot_q3_k_q8_k(n, x, y) };
        assert_band(case, got, expected, 1e-5);
    }

    #[test]
    fn ggml_crossval_dot_q3k_mb_neon() {
        let case = "Q3_K x Q8_K NEON mb dot";
        let Some((w, a, expected)) = load_case(
            case,
            "q3k_mb_weights.bin",
            "q3k_mb_activations.bin",
            "q3k_mb_ggml_dot.bin",
        ) else {
            return;
        };
        let n = 1024;
        let x: &[BlockQ3K] =
            unsafe { std::slice::from_raw_parts(w.as_ptr() as *const BlockQ3K, n / 256) };
        let y: &[BlockQ8K] =
            unsafe { std::slice::from_raw_parts(a.as_ptr() as *const BlockQ8K, n / 256) };
        let got = unsafe { ggml_vec_dot_q3_k_q8_k(n, x, y) };
        assert_band(case, got, expected, 1e-5);
    }
}
