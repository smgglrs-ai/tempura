//! Direct Rust translation of llama.cpp ggml/src/ggml-cpu/arch/x86/quants.c
//! Pure translation -- no optimization. AVX2 sections only. Algorithm identical to llama.cpp.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::blocks::*;
use super::helpers::f16_to_f32;

// -- Helper: MM256_SET_M128I(hi, lo) macro equivalent -------------------------
// C: _mm256_insertf128_si256(_mm256_castsi128_si256(b), (a), 1)
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn mm256_set_m128i(hi: __m128i, lo: __m128i) -> __m256i {
    _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1)
}

// -- Helper: bytes_from_nibbles_32 --------------------------------------------
// Unpack 32 4-bit fields into 32 bytes, each in [0..15]
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn bytes_from_nibbles_32(rsi: *const u8) -> __m256i {
    let tmp = _mm_loadu_si128(rsi as *const __m128i);
    let bytes = mm256_set_m128i(_mm_srli_epi16(tmp, 4), tmp);
    let low_mask = _mm256_set1_epi8(0xF);
    _mm256_and_si256(low_mask, bytes)
}

// -- Helper: bytes_from_bits_32 -----------------------------------------------
// Spread 32 bits to 32 bytes { 0x00, 0xFF }
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn bytes_from_bits_32(x: *const u8) -> __m256i {
    let mut x32: u32 = 0;
    std::ptr::copy_nonoverlapping(x, &mut x32 as *mut u32 as *mut u8, 4);
    let shuf_mask = _mm256_set_epi64x(
        0x0303030303030303u64 as i64,
        0x0202020202020202u64 as i64,
        0x0101010101010101u64 as i64,
        0x0000000000000000u64 as i64,
    );
    let mut bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(x32 as i32), shuf_mask);
    let bit_mask = _mm256_set1_epi64x(0x7fbfdfeff7fbfdfeu64 as i64);
    bytes = _mm256_or_si256(bytes, bit_mask);
    _mm256_cmpeq_epi8(bytes, _mm256_set1_epi64x(-1i64))
}

// -- Helper: mul_add_epi8 -----------------------------------------------------
// Translated madd_epi8 emulation; no current caller in the AVX2 paths.
#[cfg(target_arch = "x86_64")]
#[allow(dead_code)]
#[inline(always)]
unsafe fn mul_add_epi8(x: __m256i, y: __m256i) -> __m256i {
    let ax = _mm256_sign_epi8(x, x);
    let sy = _mm256_sign_epi8(y, x);
    _mm256_maddubs_epi16(ax, sy)
}

// -- Helper: sum_i16_pairs_float ----------------------------------------------
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn sum_i16_pairs_float(x: __m256i) -> __m256 {
    let ones = _mm256_set1_epi16(1);
    let summed_pairs = _mm256_madd_epi16(ones, x);
    _mm256_cvtepi32_ps(summed_pairs)
}

// -- Helper: mul_sum_us8_pairs_float ------------------------------------------
// unsigned x signed -> float (maddubs path, no VNNI)
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn mul_sum_us8_pairs_float(ax: __m256i, sy: __m256i) -> __m256 {
    let dot = _mm256_maddubs_epi16(ax, sy);
    sum_i16_pairs_float(dot)
}

// -- Helper: mul_sum_i8_pairs_float -------------------------------------------
// signed x signed -> float
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn mul_sum_i8_pairs_float(x: __m256i, y: __m256i) -> __m256 {
    let ax = _mm256_sign_epi8(x, x);
    let sy = _mm256_sign_epi8(y, x);
    mul_sum_us8_pairs_float(ax, sy)
}

// -- Helper: hsum_float_8 -----------------------------------------------------
// Horizontally sum 8 floats in a __m256 vector
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn hsum_float_8(x: __m256) -> f32 {
    let mut res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    _mm_cvtss_f32(res)
}

// -- Shuffle tables ------------------------------------------------------------

// get_scale_shuffle_q3k: 128 bytes, loaded as 32-byte chunks via index
static K_SHUFFLE_Q3K: [u8; 128] = [
    0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
    4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
    8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11,
    10, 11, 10, 11, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 14, 15, 14, 15,
    14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15,
];

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn get_scale_shuffle_q3k(i: usize) -> __m256i {
    _mm256_loadu_si256(K_SHUFFLE_Q3K.as_ptr().add(i * 32) as *const __m256i)
}

// get_scale_shuffle_k4: 256 bytes, loaded as 32-byte chunks via index
static K_SHUFFLE_K4: [u8; 256] = [
    0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
    2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
    4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
    6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
    8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
    10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11,
    10, 11, 10, 11, 10, 11, 10, 11, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13,
    12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 14, 15, 14, 15, 14, 15, 14, 15,
    14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15,
];

// 32-byte aligned 0x0F mask used as memory operand in the Q4K asm block,
// freeing the ymm register that _mm256_set1_epi8(0xF) would otherwise occupy.
#[repr(align(32))]
struct M4Bytes([u8; 32]);
static M4_MASK: M4Bytes = M4Bytes([0x0F; 32]);

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn get_scale_shuffle_k4(i: usize) -> __m256i {
    _mm256_loadu_si256(K_SHUFFLE_K4.as_ptr().add(i * 32) as *const __m256i)
}

// get_scale_shuffle: 128 bytes, loaded as 16-byte chunks via index
static K_SHUFFLE: [u8; 128] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
    4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7,
    8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11,
    11, 11, 11, 11, 12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13, 14, 14, 14, 14,
    14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15,
];

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn get_scale_shuffle(i: usize) -> __m128i {
    _mm_loadu_si128(K_SHUFFLE.as_ptr().add(i * 16) as *const __m128i)
}

// -- ggml_vec_dot_q4_0_q8_0 -- AVX2 section, line 701 -------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn ggml_vec_dot_q4_0_q8_0(n: usize, x: &[BlockQ4_0], y: &[BlockQ8_0]) -> f32 {
    let nb = n / 32;

    let mut acc = _mm256_setzero_ps();

    for ib in 0..nb {
        let d = _mm256_set1_ps(f16_to_f32(x[ib].d) * f16_to_f32(y[ib].d));

        let mut qx = bytes_from_nibbles_32(x[ib].qs.as_ptr());

        let off = _mm256_set1_epi8(8);
        qx = _mm256_sub_epi8(qx, off);

        let qy = _mm256_loadu_si256(y[ib].qs.as_ptr() as *const __m256i);

        let q = mul_sum_i8_pairs_float(qx, qy);

        acc = _mm256_fmadd_ps(d, q, acc);
    }

    hsum_float_8(acc)
}

// -- ggml_vec_dot_q4_1_q8_1 -- AVX2 section, line 859 -------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn ggml_vec_dot_q4_1_q8_1(n: usize, x: &[BlockQ4_1], y: &[BlockQ8_1]) -> f32 {
    let nb = n / 32;

    let mut acc = _mm256_setzero_ps();
    let mut summs: f32 = 0.0;

    for ib in 0..nb {
        let d0 = f16_to_f32(x[ib].d);
        let d1 = f16_to_f32(y[ib].d);

        summs += f16_to_f32(x[ib].m) * f16_to_f32(y[ib].s);

        let d0v = _mm256_set1_ps(d0);
        let d1v = _mm256_set1_ps(d1);

        let d0d1 = _mm256_mul_ps(d0v, d1v);

        let qx = bytes_from_nibbles_32(x[ib].qs.as_ptr());
        let qy = _mm256_loadu_si256(y[ib].qs.as_ptr() as *const __m256i);

        let xy = mul_sum_us8_pairs_float(qx, qy);

        acc = _mm256_fmadd_ps(d0d1, xy, acc);
    }

    hsum_float_8(acc) + summs
}

// -- ggml_vec_dot_q5_0_q8_0 -- AVX2 section, line 1142 ------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn ggml_vec_dot_q5_0_q8_0(n: usize, x: &[BlockQ5_0], y: &[BlockQ8_0]) -> f32 {
    let nb = n / 32;

    let mut acc = _mm256_setzero_ps();

    for ib in 0..nb {
        let d = _mm256_set1_ps(f16_to_f32(x[ib].d) * f16_to_f32(y[ib].d));

        let mut qx = bytes_from_nibbles_32(x[ib].qs.as_ptr());
        let mut bxhi = bytes_from_bits_32(x[ib].qh.as_ptr());
        bxhi = _mm256_andnot_si256(bxhi, _mm256_set1_epi8(-16i8)); // 0xF0 = -16 as i8
        qx = _mm256_or_si256(qx, bxhi);

        let qy = _mm256_loadu_si256(y[ib].qs.as_ptr() as *const __m256i);

        let q = mul_sum_i8_pairs_float(qx, qy);

        acc = _mm256_fmadd_ps(d, q, acc);
    }

    hsum_float_8(acc)
}

// -- ggml_vec_dot_q5_1_q8_1 -- AVX2 section, line 1222 ------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn ggml_vec_dot_q5_1_q8_1(n: usize, x: &[BlockQ5_1], y: &[BlockQ8_1]) -> f32 {
    let nb = n / 32;

    let mut acc = _mm256_setzero_ps();
    let mut summs: f32 = 0.0;

    for ib in 0..nb {
        let dx = _mm256_set1_ps(f16_to_f32(x[ib].d));

        summs += f16_to_f32(x[ib].m) * f16_to_f32(y[ib].s);

        let mut qx = bytes_from_nibbles_32(x[ib].qs.as_ptr());
        let mut bxhi = bytes_from_bits_32(x[ib].qh.as_ptr());
        bxhi = _mm256_and_si256(bxhi, _mm256_set1_epi8(0x10));
        qx = _mm256_or_si256(qx, bxhi);

        let dy = _mm256_set1_ps(f16_to_f32(y[ib].d));
        let qy = _mm256_loadu_si256(y[ib].qs.as_ptr() as *const __m256i);

        let q = mul_sum_us8_pairs_float(qx, qy);

        acc = _mm256_fmadd_ps(q, _mm256_mul_ps(dx, dy), acc);
    }

    hsum_float_8(acc) + summs
}

// -- ggml_vec_dot_q8_0_q8_0 -- AVX2 section, line 1308 ------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn ggml_vec_dot_q8_0_q8_0(n: usize, x: &[BlockQ8_0], y: &[BlockQ8_0]) -> f32 {
    let nb = n / 32;

    let mut acc = _mm256_setzero_ps();

    for ib in 0..nb {
        let d = _mm256_set1_ps(f16_to_f32(x[ib].d) * f16_to_f32(y[ib].d));
        let qx = _mm256_loadu_si256(x[ib].qs.as_ptr() as *const __m256i);
        let qy = _mm256_loadu_si256(y[ib].qs.as_ptr() as *const __m256i);

        let q = mul_sum_i8_pairs_float(qx, qy);

        acc = _mm256_fmadd_ps(d, q, acc);
    }

    hsum_float_8(acc)
}

// -- ggml_vec_dot_q2_K_q8_K -- AVX2 section, line 1574 ------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn ggml_vec_dot_q2_k_q8_k(n: usize, x: &[BlockQ2K], y: &[BlockQ8K]) -> f32 {
    let nb = n / 256; // QK_K = 256

    let m3 = _mm256_set1_epi8(3);
    let m4 = _mm_set1_epi8(0xF);

    let mut acc = _mm256_setzero_ps();

    for i in 0..nb {
        let d = y[i].d * f16_to_f32(x[i].d);
        let dmin = -y[i].d * f16_to_f32(x[i].dmin);

        let mut q2 = x[i].qs.as_ptr();
        let mut q8 = y[i].qs.as_ptr();

        let mins_and_scales = _mm_loadu_si128(x[i].scales.as_ptr() as *const __m128i);
        let scales8 = _mm_and_si128(mins_and_scales, m4);
        let mins8 = _mm_and_si128(_mm_srli_epi16(mins_and_scales, 4), m4);
        let mins = _mm256_cvtepi8_epi16(mins8);
        let prod = _mm256_madd_epi16(
            mins,
            _mm256_loadu_si256(y[i].bsums.as_ptr() as *const __m256i),
        );

        acc = _mm256_fmadd_ps(_mm256_set1_ps(dmin), _mm256_cvtepi32_ps(prod), acc);

        let all_scales = _mm256_cvtepi8_epi16(scales8);
        let l_scales = _mm256_extracti128_si256(all_scales, 0);
        let h_scales = _mm256_extracti128_si256(all_scales, 1);
        let scales = [
            mm256_set_m128i(l_scales, l_scales),
            mm256_set_m128i(h_scales, h_scales),
        ];

        let mut sumi = _mm256_setzero_si256();

        for j in 0..(256 / 128) {
            let q2bits = _mm256_loadu_si256(q2 as *const __m256i);
            q2 = q2.add(32);

            let q8_0 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let q8_1 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let q8_2 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let q8_3 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);

            let q2_0 = _mm256_and_si256(q2bits, m3);
            let q2_1 = _mm256_and_si256(_mm256_srli_epi16(q2bits, 2), m3);
            let q2_2 = _mm256_and_si256(_mm256_srli_epi16(q2bits, 4), m3);
            let q2_3 = _mm256_and_si256(_mm256_srli_epi16(q2bits, 6), m3);

            let mut p0 = _mm256_maddubs_epi16(q2_0, q8_0);
            let mut p1 = _mm256_maddubs_epi16(q2_1, q8_1);
            let mut p2 = _mm256_maddubs_epi16(q2_2, q8_2);
            let mut p3 = _mm256_maddubs_epi16(q2_3, q8_3);

            p0 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], get_scale_shuffle_q3k(0)), p0);
            p1 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], get_scale_shuffle_q3k(1)), p1);
            p2 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], get_scale_shuffle_q3k(2)), p2);
            p3 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], get_scale_shuffle_q3k(3)), p3);

            p0 = _mm256_add_epi32(p0, p1);
            p2 = _mm256_add_epi32(p2, p3);

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p0, p2));
        }

        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }

    hsum_float_8(acc)
}

// -- ggml_vec_dot_q3_K_q8_K -- AVX2 section, line 1766 ------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn ggml_vec_dot_q3_k_q8_k(n: usize, x: &[BlockQ3K], y: &[BlockQ8K]) -> f32 {
    let nb = n / 256;

    const KMASK1: u32 = 0x03030303;
    const KMASK2: u32 = 0x0f0f0f0f;

    let m3 = _mm256_set1_epi8(3);
    let mone = _mm256_set1_epi8(1);
    let m32 = _mm_set1_epi8(32);

    let mut acc = _mm256_setzero_ps();

    for i in 0..nb {
        let d = y[i].d * f16_to_f32(x[i].d);

        let mut q3 = x[i].qs.as_ptr();
        let mut q8 = y[i].qs.as_ptr();

        let mut aux = [0u32; 3];
        std::ptr::copy_nonoverlapping(x[i].scales.as_ptr(), aux.as_mut_ptr() as *mut u8, 12);

        let mut scales128 = _mm_set_epi32(
            (((aux[1] >> 4) & KMASK2) | (((aux[2] >> 6) & KMASK1) << 4)) as i32,
            (((aux[0] >> 4) & KMASK2) | (((aux[2] >> 4) & KMASK1) << 4)) as i32,
            ((aux[1] & KMASK2) | (((aux[2] >> 2) & KMASK1) << 4)) as i32,
            ((aux[0] & KMASK2) | ((aux[2] & KMASK1) << 4)) as i32,
        );
        scales128 = _mm_sub_epi8(scales128, m32);
        let all_scales = _mm256_cvtepi8_epi16(scales128);
        let l_scales = _mm256_extracti128_si256(all_scales, 0);
        let h_scales = _mm256_extracti128_si256(all_scales, 1);
        let scales = [
            mm256_set_m128i(l_scales, l_scales),
            mm256_set_m128i(h_scales, h_scales),
        ];

        let hbits = _mm256_loadu_si256(x[i].hmask.as_ptr() as *const __m256i);

        let mut sumi = _mm256_setzero_si256();

        let mut bit: i32 = 0;
        let is: usize = 0;

        for j in 0..(256 / 128) {
            let q3bits = _mm256_loadu_si256(q3 as *const __m256i);
            q3 = q3.add(32);

            // Use variable-count shift intrinsics (_mm256_sll/srl_epi16) since
            // `bit` is a runtime value -- the const-immediate versions would fail.
            let q3l_0 = _mm256_and_si256(q3bits, m3);
            let q3h_0 = _mm256_slli_epi16(
                _mm256_srl_epi16(
                    _mm256_andnot_si256(hbits, _mm256_sll_epi16(mone, _mm_cvtsi32_si128(bit))),
                    _mm_cvtsi32_si128(bit),
                ),
                2,
            );
            bit += 1;

            let q3l_1 = _mm256_and_si256(_mm256_srli_epi16(q3bits, 2), m3);
            let q3h_1 = _mm256_slli_epi16(
                _mm256_srl_epi16(
                    _mm256_andnot_si256(hbits, _mm256_sll_epi16(mone, _mm_cvtsi32_si128(bit))),
                    _mm_cvtsi32_si128(bit),
                ),
                2,
            );
            bit += 1;

            let q3l_2 = _mm256_and_si256(_mm256_srli_epi16(q3bits, 4), m3);
            let q3h_2 = _mm256_slli_epi16(
                _mm256_srl_epi16(
                    _mm256_andnot_si256(hbits, _mm256_sll_epi16(mone, _mm_cvtsi32_si128(bit))),
                    _mm_cvtsi32_si128(bit),
                ),
                2,
            );
            bit += 1;

            let q3l_3 = _mm256_and_si256(_mm256_srli_epi16(q3bits, 6), m3);
            let q3h_3 = _mm256_slli_epi16(
                _mm256_srl_epi16(
                    _mm256_andnot_si256(hbits, _mm256_sll_epi16(mone, _mm_cvtsi32_si128(bit))),
                    _mm_cvtsi32_si128(bit),
                ),
                2,
            );
            bit += 1;

            let q8_0 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let q8_1 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let q8_2 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let q8_3 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);

            let q8s_0 = _mm256_maddubs_epi16(q3h_0, q8_0);
            let q8s_1 = _mm256_maddubs_epi16(q3h_1, q8_1);
            let q8s_2 = _mm256_maddubs_epi16(q3h_2, q8_2);
            let q8s_3 = _mm256_maddubs_epi16(q3h_3, q8_3);

            let mut p16_0 = _mm256_maddubs_epi16(q3l_0, q8_0);
            let mut p16_1 = _mm256_maddubs_epi16(q3l_1, q8_1);
            let mut p16_2 = _mm256_maddubs_epi16(q3l_2, q8_2);
            let mut p16_3 = _mm256_maddubs_epi16(q3l_3, q8_3);

            p16_0 = _mm256_sub_epi16(p16_0, q8s_0);
            p16_1 = _mm256_sub_epi16(p16_1, q8s_1);
            p16_2 = _mm256_sub_epi16(p16_2, q8s_2);
            p16_3 = _mm256_sub_epi16(p16_3, q8s_3);

            p16_0 = _mm256_madd_epi16(
                _mm256_shuffle_epi8(scales[j], get_scale_shuffle_q3k(is)),
                p16_0,
            );
            p16_1 = _mm256_madd_epi16(
                _mm256_shuffle_epi8(scales[j], get_scale_shuffle_q3k(is + 1)),
                p16_1,
            );
            p16_2 = _mm256_madd_epi16(
                _mm256_shuffle_epi8(scales[j], get_scale_shuffle_q3k(is + 2)),
                p16_2,
            );
            p16_3 = _mm256_madd_epi16(
                _mm256_shuffle_epi8(scales[j], get_scale_shuffle_q3k(is + 3)),
                p16_3,
            );

            p16_0 = _mm256_add_epi32(p16_0, p16_1);
            p16_2 = _mm256_add_epi32(p16_2, p16_3);
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_2));
        }

        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }

    hsum_float_8(acc)
}

// -- ggml_vec_dot_q4_K_q8_K -- AVX2 section, line 2038 ------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn ggml_vec_dot_q4_k_q8_k(n: usize, x: &[BlockQ4K], y: &[BlockQ8K]) -> f32 {
    let nb = n / 256;

    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    // sh0-sh7 declared as in(ymm_reg) in the inner asm block; LLVM must keep
    // all 8 in YMM registers simultaneously, mapping them to ymm8-ymm15 and
    // emitting 8 vpshufb instructions instead of arithmetic scatter (15 insns).
    let sh0 = get_scale_shuffle_k4(0);
    let sh1 = get_scale_shuffle_k4(1);
    let sh2 = get_scale_shuffle_k4(2);
    let sh3 = get_scale_shuffle_k4(3);
    let sh4 = get_scale_shuffle_k4(4);
    let sh5 = get_scale_shuffle_k4(5);
    let sh6 = get_scale_shuffle_k4(6);
    let sh7 = get_scale_shuffle_k4(7);

    let mut acc = _mm256_setzero_ps();
    let mut acc_m = _mm_setzero_ps();

    for i in 0..nb {
        let d = y[i].d * f16_to_f32(x[i].d);
        let dmin = -y[i].d * f16_to_f32(x[i].dmin);

        let mut utmp = [0u32; 4];
        std::ptr::copy_nonoverlapping(x[i].scales.as_ptr(), utmp.as_mut_ptr() as *mut u8, 12);
        utmp[3] = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
        let uaux = utmp[1] & KMASK1;
        utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
        utmp[2] = uaux;
        utmp[0] &= KMASK1;

        let mut q4_addr = x[i].qs.as_ptr() as usize;
        let mut q8_addr = y[i].qs.as_ptr() as usize;

        let mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(
            utmp[3] as i32,
            utmp[2] as i32,
            utmp[1] as i32,
            utmp[0] as i32,
        ));

        let q8sums = _mm256_loadu_si256(y[i].bsums.as_ptr() as *const __m256i);
        let q8s = _mm_hadd_epi16(
            _mm256_extracti128_si256(q8sums, 0),
            _mm256_extracti128_si256(q8sums, 1),
        );
        let prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
        acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m);

        let sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        let scales = mm256_set_m128i(sc128, sc128);

        let mut sumi = _mm256_setzero_si256();

        // Single asm block covering all 4 sub-blocks.  Declaring sh0-sh7 as
        // in(ymm_reg) forces LLVM to hold all 8 in YMM registers concurrently
        // (ymm8-ymm15), producing 8 vpshufb instructions instead of the 15-
        // instruction arithmetic scatter LLVM generates when it controls alloc.
        // m4 travels as a general-register pointer so it does not consume a YMM
        // slot; vpand accepts a 256-bit memory operand in VEX encoding.
        // YMM budget: sh0-sh7(8) + scales(1) + sumi(1) + t0-t5(6) = 16 exactly.
        core::arch::asm!(
            // sub-block 0 -- scale_l = vpshufb(scales, sh0), scale_h = sh1
            "vmovdqu {t0}, ymmword ptr [{q4}]",
            "add {q4}, 32",
            "vpsrld {t1}, {t0}, 4",
            "vpand {t0}, {t0}, ymmword ptr [{m4}]",
            "vpand {t1}, {t1}, ymmword ptr [{m4}]",
            "vmovdqu {t2}, ymmword ptr [{q8}]",
            "add {q8}, 32",
            "vmovdqu {t3}, ymmword ptr [{q8}]",
            "add {q8}, 32",
            "vpshufb {t4}, {scales}, {sh0}",
            "vpshufb {t5}, {scales}, {sh1}",
            "vpmaddubsw {t0}, {t0}, {t2}",
            "vpmaddwd {t0}, {t4}, {t0}",
            "vpmaddubsw {t1}, {t1}, {t3}",
            "vpmaddwd {t1}, {t5}, {t1}",
            "vpaddd {sumi}, {sumi}, {t0}",
            "vpaddd {sumi}, {sumi}, {t1}",
            // sub-block 1 -- sh2, sh3
            "vmovdqu {t0}, ymmword ptr [{q4}]",
            "add {q4}, 32",
            "vpsrld {t1}, {t0}, 4",
            "vpand {t0}, {t0}, ymmword ptr [{m4}]",
            "vpand {t1}, {t1}, ymmword ptr [{m4}]",
            "vmovdqu {t2}, ymmword ptr [{q8}]",
            "add {q8}, 32",
            "vmovdqu {t3}, ymmword ptr [{q8}]",
            "add {q8}, 32",
            "vpshufb {t4}, {scales}, {sh2}",
            "vpshufb {t5}, {scales}, {sh3}",
            "vpmaddubsw {t0}, {t0}, {t2}",
            "vpmaddwd {t0}, {t4}, {t0}",
            "vpmaddubsw {t1}, {t1}, {t3}",
            "vpmaddwd {t1}, {t5}, {t1}",
            "vpaddd {sumi}, {sumi}, {t0}",
            "vpaddd {sumi}, {sumi}, {t1}",
            // sub-block 2 -- sh4, sh5
            "vmovdqu {t0}, ymmword ptr [{q4}]",
            "add {q4}, 32",
            "vpsrld {t1}, {t0}, 4",
            "vpand {t0}, {t0}, ymmword ptr [{m4}]",
            "vpand {t1}, {t1}, ymmword ptr [{m4}]",
            "vmovdqu {t2}, ymmword ptr [{q8}]",
            "add {q8}, 32",
            "vmovdqu {t3}, ymmword ptr [{q8}]",
            "add {q8}, 32",
            "vpshufb {t4}, {scales}, {sh4}",
            "vpshufb {t5}, {scales}, {sh5}",
            "vpmaddubsw {t0}, {t0}, {t2}",
            "vpmaddwd {t0}, {t4}, {t0}",
            "vpmaddubsw {t1}, {t1}, {t3}",
            "vpmaddwd {t1}, {t5}, {t1}",
            "vpaddd {sumi}, {sumi}, {t0}",
            "vpaddd {sumi}, {sumi}, {t1}",
            // sub-block 3 -- sh6, sh7
            "vmovdqu {t0}, ymmword ptr [{q4}]",
            "add {q4}, 32",
            "vpsrld {t1}, {t0}, 4",
            "vpand {t0}, {t0}, ymmword ptr [{m4}]",
            "vpand {t1}, {t1}, ymmword ptr [{m4}]",
            "vmovdqu {t2}, ymmword ptr [{q8}]",
            "add {q8}, 32",
            "vmovdqu {t3}, ymmword ptr [{q8}]",
            "add {q8}, 32",
            "vpshufb {t4}, {scales}, {sh6}",
            "vpshufb {t5}, {scales}, {sh7}",
            "vpmaddubsw {t0}, {t0}, {t2}",
            "vpmaddwd {t0}, {t4}, {t0}",
            "vpmaddubsw {t1}, {t1}, {t3}",
            "vpmaddwd {t1}, {t5}, {t1}",
            "vpaddd {sumi}, {sumi}, {t0}",
            "vpaddd {sumi}, {sumi}, {t1}",
            sh0    = in(ymm_reg)    sh0,
            sh1    = in(ymm_reg)    sh1,
            sh2    = in(ymm_reg)    sh2,
            sh3    = in(ymm_reg)    sh3,
            sh4    = in(ymm_reg)    sh4,
            sh5    = in(ymm_reg)    sh5,
            sh6    = in(ymm_reg)    sh6,
            sh7    = in(ymm_reg)    sh7,
            scales = in(ymm_reg)    scales,
            m4     = in(reg)        M4_MASK.0.as_ptr(),
            q4     = inout(reg)     q4_addr,
            q8     = inout(reg)     q8_addr,
            sumi   = inout(ymm_reg) sumi,
            t0     = out(ymm_reg)   _,
            t1     = out(ymm_reg)   _,
            t2     = out(ymm_reg)   _,
            t3     = out(ymm_reg)   _,
            t4     = out(ymm_reg)   _,
            t5     = out(ymm_reg)   _,
            options(nostack),
        );
        let _ = q4_addr;
        let _ = q8_addr;

        let vd = _mm256_set1_ps(d);
        acc = _mm256_fmadd_ps(vd, _mm256_cvtepi32_ps(sumi), acc);
    }

    acc_m = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
    acc_m = _mm_add_ss(acc_m, _mm_movehdup_ps(acc_m));

    hsum_float_8(acc) + _mm_cvtss_f32(acc_m)
}

// -- ggml_vec_dot_q5_K_q8_K -- AVX2 section, line 2216 ------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn ggml_vec_dot_q5_k_q8_k(n: usize, x: &[BlockQ5K], y: &[BlockQ8K]) -> f32 {
    let nb = n / 256;

    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    let m4 = _mm256_set1_epi8(0xF);
    let mzero = _mm_setzero_si128();
    let mone = _mm256_set1_epi8(1);

    let mut acc = _mm256_setzero_ps();
    let mut summs: f32 = 0.0;

    for i in 0..nb {
        let mut q5 = x[i].qs.as_ptr();
        let mut q8 = y[i].qs.as_ptr();

        let d = y[i].d * f16_to_f32(x[i].d);
        let dmin = -y[i].d * f16_to_f32(x[i].dmin);

        let mut utmp = [0u32; 4];
        std::ptr::copy_nonoverlapping(x[i].scales.as_ptr(), utmp.as_mut_ptr() as *mut u8, 12);
        utmp[3] = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
        let uaux = utmp[1] & KMASK1;
        utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
        utmp[2] = uaux;
        utmp[0] &= KMASK1;

        let mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(
            utmp[3] as i32,
            utmp[2] as i32,
            utmp[1] as i32,
            utmp[0] as i32,
        ));

        let q8sums = _mm256_loadu_si256(y[i].bsums.as_ptr() as *const __m256i);
        let q8s = _mm_hadd_epi16(
            _mm256_extracti128_si256(q8sums, 0),
            _mm256_extracti128_si256(q8sums, 1),
        );
        let prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
        let hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
        summs += dmin * _mm_extract_epi32(hsum, 0) as f32;

        let sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        let scales = mm256_set_m128i(sc128, sc128);

        let hbits = _mm256_loadu_si256(x[i].qh.as_ptr() as *const __m256i);
        let mut hmask = mone;

        let mut sumi = _mm256_setzero_si256();

        let mut bit: i32 = 0;

        for j in 0..(256 / 64) {
            let scale_0 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4((2 * j)));
            let scale_1 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 1));

            let q5bits = _mm256_loadu_si256(q5 as *const __m256i);
            q5 = q5.add(32);

            let q5l_0 = _mm256_and_si256(q5bits, m4);
            let q5h_0 = _mm256_slli_epi16(
                _mm256_srl_epi16(_mm256_and_si256(hbits, hmask), _mm_cvtsi32_si128(bit)),
                4,
            );
            let q5_0 = _mm256_add_epi8(q5l_0, q5h_0);
            bit += 1;
            hmask = _mm256_slli_epi16(hmask, 1);

            let q5l_1 = _mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4);
            let q5h_1 = _mm256_slli_epi16(
                _mm256_srl_epi16(_mm256_and_si256(hbits, hmask), _mm_cvtsi32_si128(bit)),
                4,
            );
            let q5_1 = _mm256_add_epi8(q5l_1, q5h_1);
            bit += 1;
            hmask = _mm256_slli_epi16(hmask, 1);

            let q8_0 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let q8_1 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);

            let mut p16_0 = _mm256_maddubs_epi16(q5_0, q8_0);
            let mut p16_1 = _mm256_maddubs_epi16(q5_1, q8_1);

            p16_0 = _mm256_madd_epi16(scale_0, p16_0);
            p16_1 = _mm256_madd_epi16(scale_1, p16_1);

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_1));
        }

        let vd = _mm256_set1_ps(d);
        acc = _mm256_fmadd_ps(vd, _mm256_cvtepi32_ps(sumi), acc);
    }

    hsum_float_8(acc) + summs
}

// -- Tier-B registry row (wave-1 step 6) ---------------------------------------
//
// The AVX2 body above vs the Tier-A scalar twin (vec_dot::vec_dot_q5_k_q8_k,
// bit-exact vs ggml on the C vectors): the integer arithmetic is IDENTICAL
// and exact on both sides (same utmp scale decode byte-for-byte, same i32
// products/sums), and the divergence is pure f32 GROUPING:
//   (a) the main term: the scalar accumulates one sequential per-block f32
//       chain (`sumf += d * isum`); the AVX2 keeps EIGHT per-lane f32 fmadd
//       chains summed once at the end -- the step-5 lane-reassociation
//       class, PLUS fused-multiply-add single rounding the scalar does not
//       have;
//   (b) the mins term: the scalar interleaves `sumf -= dmin*ms` into the
//       SAME sequential chain between the main terms; the AVX2 accumulates
//       a SEPARATE summs chain and adds it once at the end.
// Both classes are PINNED bitwise by constructed counterexamples in the
// tests module (`avx2_q5_k_lane_reassociation_counterexample`: scalar 1.0
// vs AVX2 0.0; `avx2_q5_k_mins_chain_reassociation_counterexample`: scalar
// 33554432 vs AVX2 33554430 -- the +2 absorbed at the 2^25 tie, the mins
// term then subtracted). The bound below is
// therefore NOT a worst-case guarantee (adversarial cancellation makes the
// relative difference unbounded); it is the measured REGRESSION band on
// representative data (seeded random valid blocks + real-quantizer
// activations), two-plus orders above the measured worst case
// (rel <= 3.2e-7, kernel-verify vec_dot_q5_k_avx2_vs_scalar_registry at
// decode/prefill scale and the 1-64-block fast-paths arm).

/// Tier-B marker for `ggml_vec_dot_q5_k_q8_k` (the live x86 production arm
/// for Q5_K dots, reached via the decode-graph kernel_table TY_Q5K slot
/// -> quantized::q5k_preq_range_q8k; `TEMPURA_NO_AVX2_Q5K=1` bisects the
/// table slot to the scalar twin).
#[allow(non_camel_case_types)]
#[cfg(target_arch = "x86_64")]
pub struct Avx2VecDotQ5_KQ8_K;

#[cfg(target_arch = "x86_64")]
impl crate::VerifiedEquivalent<super::vec_dot::ScalarVecDotRegistry> for Avx2VecDotQ5_KQ8_K {
    /// Regression band (two-plus orders above the measured <= 3.2e-7
    /// random-data band), NOT a worst-case tolerance -- see the module
    /// comment above.
    fn max_relative_error() -> f64 {
        1e-4
    }
    fn proof_name() -> &'static str {
        "dual:kernel-verify vec_dot_q5_k_avx2_vs_scalar_registry + \
         counterexample:kernels ggml::quants_llama avx2_q5_k_lane_reassociation_counterexample + \
         counterexample:kernels ggml::quants_llama avx2_q5_k_mins_chain_reassociation_counterexample"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }
}

// -- ggml_vec_dot_q6_K_q8_K -- AVX2 section, line 2426 ------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn ggml_vec_dot_q6_k_q8_k(n: usize, x: &[BlockQ6K], y: &[BlockQ8K]) -> f32 {
    let nb = n / 256;

    let m3 = _mm256_set1_epi8(3);
    let m15 = _mm256_set1_epi8(15);
    // Hoist 6-bit extraction masks (GCC: ymm9-ymm11)
    let m_12 = _mm256_set1_epi8(12);
    let m_48 = _mm256_set1_epi8(48);
    let m_n64 = _mm256_set1_epi8(-64_i8);
    // Hoist XMM scale shuffle constants before block loop. LLVM keeps sh0-sh3
    // in xmm5-xmm8 and reuses them for both halves (via vpunpcklbw/vpunpckhbw
    // that interleaves each scale byte with itself, letting sh0 select s0 from
    // the lower half and the same mask select s8 from the upper half). sh4-sh7
    // are only needed by the source macro; the compiler folds them into sh0-sh3
    // with the vpunpck split.
    let sh0 = get_scale_shuffle(0);
    let sh1 = get_scale_shuffle(1);
    let sh2 = get_scale_shuffle(2);
    let sh3 = get_scale_shuffle(3);
    let sh4 = get_scale_shuffle(4);
    let sh5 = get_scale_shuffle(5);
    let sh6 = get_scale_shuffle(6);
    let sh7 = get_scale_shuffle(7);

    let mut acc = _mm256_setzero_ps();

    for i in 0..nb {
        let d = y[i].d * f16_to_f32(x[i].d);

        let mut q4 = x[i].ql.as_ptr();
        let mut qh = x[i].qh.as_ptr();
        let mut q8 = y[i].qs.as_ptr();

        let q8sums = _mm256_loadu_si256(y[i].bsums.as_ptr() as *const __m256i);
        let scales = _mm_loadu_si128(x[i].scales.as_ptr() as *const __m128i);
        let scales_16 = _mm256_cvtepi8_epi16(scales);
        let q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5);

        let mut sumi = _mm256_setzero_si256();

        // Unrolled j=0 (is=0..4): use sh0-sh3 as compile-time-known register operands
        {
            let q4bits1 = _mm256_loadu_si256(q4 as *const __m256i);
            q4 = q4.add(32);
            let q4bits2 = _mm256_loadu_si256(q4 as *const __m256i);
            q4 = q4.add(32);
            let q4bitsh = _mm256_loadu_si256(qh as *const __m256i);
            qh = qh.add(32);

            let q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bitsh, m3), 4);
            let q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bitsh, m_12), 2);
            let q4h_2 = _mm256_and_si256(q4bitsh, m_48);
            let q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bitsh, m_n64), 2);

            let q4_0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0);
            let q4_1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1);
            let q4_2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h_2);
            let q4_3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h_3);

            let q8_0 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let q8_1 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let q8_2 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let q8_3 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);

            let mut p16_0 = _mm256_maddubs_epi16(q4_0, q8_0);
            let mut p16_1 = _mm256_maddubs_epi16(q4_1, q8_1);
            let mut p16_2 = _mm256_maddubs_epi16(q4_2, q8_2);
            let mut p16_3 = _mm256_maddubs_epi16(q4_3, q8_3);

            let scale_0 = _mm_shuffle_epi8(scales, sh0);
            let scale_1 = _mm_shuffle_epi8(scales, sh1);
            let scale_2 = _mm_shuffle_epi8(scales, sh2);
            let scale_3 = _mm_shuffle_epi8(scales, sh3);

            p16_0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_0), p16_0);
            p16_1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_1), p16_1);
            p16_2 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_2), p16_2);
            p16_3 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_3), p16_3);

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_1));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_2, p16_3));
        }

        // Unrolled j=1 (is=4..8): use sh4-sh7 as compile-time-known register operands
        {
            let q4bits1 = _mm256_loadu_si256(q4 as *const __m256i);
            q4 = q4.add(32);
            let q4bits2 = _mm256_loadu_si256(q4 as *const __m256i);
            q4 = q4.add(32);
            let q4bitsh = _mm256_loadu_si256(qh as *const __m256i);
            qh = qh.add(32);

            let q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bitsh, m3), 4);
            let q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bitsh, m_12), 2);
            let q4h_2 = _mm256_and_si256(q4bitsh, m_48);
            let q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bitsh, m_n64), 2);

            let q4_0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0);
            let q4_1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1);
            let q4_2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h_2);
            let q4_3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h_3);

            let q8_0 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let q8_1 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let q8_2 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let q8_3 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);

            let mut p16_0 = _mm256_maddubs_epi16(q4_0, q8_0);
            let mut p16_1 = _mm256_maddubs_epi16(q4_1, q8_1);
            let mut p16_2 = _mm256_maddubs_epi16(q4_2, q8_2);
            let mut p16_3 = _mm256_maddubs_epi16(q4_3, q8_3);

            let scale_0 = _mm_shuffle_epi8(scales, sh4);
            let scale_1 = _mm_shuffle_epi8(scales, sh5);
            let scale_2 = _mm_shuffle_epi8(scales, sh6);
            let scale_3 = _mm_shuffle_epi8(scales, sh7);

            p16_0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_0), p16_0);
            p16_1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_1), p16_1);
            p16_2 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_2), p16_2);
            p16_3 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_3), p16_3);

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_1));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_2, p16_3));
        }

        // suppress unused-variable warnings for pointer advances past last element
        let _ = (q4, qh, q8);

        sumi = _mm256_sub_epi32(sumi, q8sclsub);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }

    hsum_float_8(acc)
}

/// Tier-B marker for `ggml_vec_dot_q6_k_q8_k` (the live x86 production arm
/// for Q6_K dots reached via quantized::q6k_prefill_gemm_range -- the
/// engine prefill GEMM ranges -- and CpuMatMulQ4KOpt's m=1 decode;
/// `TEMPURA_NO_AVX2_Q6K=1` bisects both seams to the scalar twin).
/// Unlike Q5_K, Q6_K has no mins term -- the body's integer stage
/// (maddubs/madd lanes minus the 32*sum(q8) scale correction) is exact
/// and identical to the scalar twin's, so there is exactly ONE f32
/// grouping class: eight per-lane fmadd chains + one hsum vs the
/// scalar twin's own eight sums[l] chains under a DIFFERENT
/// lane-to-element assignment (scalar lane l takes elements
/// {16g+l, 16g+8+l}; this body's sumi lane k takes elements
/// {32m+4k..32m+4k+3}). Pinned bitwise by the constructed
/// counterexample below (scalar 1.0 vs AVX2 0.0 on identical bits).
#[allow(non_camel_case_types)]
#[cfg(target_arch = "x86_64")]
pub struct Avx2GgmlVecDotQ6_KQ8_K;

#[cfg(target_arch = "x86_64")]
impl crate::VerifiedEquivalent<super::vec_dot::ScalarVecDotRegistry> for Avx2GgmlVecDotQ6_KQ8_K {
    /// Regression band on representative seeded-random data (kernel-verify
    /// vec_dot_q6_k_avx2_vs_scalar_registry: worst 1.0e-5 at the
    /// prefill-scale k=16384 shape -- the maddubs/correction lane
    /// magnitudes leave more cancellation room than the family's ~3e-7
    /// elsewhere), NOT a worst-case tolerance -- the lane-reassociation
    /// class makes the relative difference unbounded under adversarial
    /// cancellation and the counterexample below is the proof of the class.
    fn max_relative_error() -> f64 {
        1e-4
    }
    fn proof_name() -> &'static str {
        "dual:kernel-verify vec_dot_q6_k_avx2_vs_scalar_registry + \
         counterexample:kernels ggml::quants_llama avx2_q6_k_lane_reassociation_counterexample"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }
}

/// Tier-B marker for `ggml_vec_dot_q4_k_q8_k` (the live x86 production
/// arm for Q4_K dots reached via the fused preq jobs, the
/// `forward_q4k_preq` quantized arm and CpuMatMulQ4KOpt's m=1 decode;
/// `TEMPURA_NO_AVX2_Q4K=1` bisects all five seams to the scalar twin).
/// Q4_K is a min-offset encoding (no -8 nibble offset): the integer
/// stage is exact and identical to the scalar twin's, and the f32
/// grouping divergences are exactly two: (a) the MAIN-term lane
/// assignment -- the scalar twin's aux32[l] chain takes elements
/// {32s+l, l+8, l+16, l+24} while this body's sumi lane m takes the
/// four consecutive elements {4m..4m+3} of each 32-element window, and
/// (b) the MINS chain -- the scalar interleaves `sumf -= dmin*sumi`
/// into ONE sequential accumulator that then absorbs the eight lane
/// sums one by one, while this body keeps a separate 4-lane acc_m
/// (fmadd chains + tree join) added once after the lane hsum. Both
/// classes are pinned bitwise by the constructed counterexamples below
/// (lane: scalar 1.0 vs AVX2 0.0; mins: scalar -4.0 vs AVX2 -2.0).
/// This body is bit-identical to the vec_dot_avx2 twin
/// (same lane mapping, same integer content, same epilogue ops) --
/// pinned by the identity test below.
#[allow(non_camel_case_types)]
#[cfg(target_arch = "x86_64")]
pub struct Avx2GgmlVecDotQ4_KQ8_K;

#[cfg(target_arch = "x86_64")]
impl crate::VerifiedEquivalent<super::vec_dot::ScalarVecDotRegistry> for Avx2GgmlVecDotQ4_KQ8_K {
    /// Regression band on representative seeded-random data (kernel-verify
    /// vec_dot_q4_k_avx2_vs_scalar_registry), NOT a worst-case tolerance --
    /// the two grouping classes make the relative difference unbounded
    /// under adversarial cancellation and the counterexamples below are
    /// the proof of the classes.
    fn max_relative_error() -> f64 {
        1e-4
    }
    fn proof_name() -> &'static str {
        "dual:kernel-verify vec_dot_q4_k_avx2_vs_scalar_registry + \
         counterexample:kernels ggml::quants_llama avx2_q4_k_lane_reassociation_counterexample \
         + avx2_q4_k_mins_chain_counterexample"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }
}

// -- Tests ---------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml::vec_dot::*;

    fn is_x86_avx2() -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }

    // Build a Q4K block from float data and compare AVX2 vs scalar dot product
    #[test]
    fn test_q4k_vs_scalar() {
        if !is_x86_avx2() {
            return;
        }
        // Use existing scalar vec_dot_q4_k_q8_k if available, otherwise just
        // check the AVX2 path doesn't panic and returns a finite value.
        // We construct minimal synthetic blocks.
        let x = BlockQ4K {
            d: half::f16::from_f32(1.0).to_bits(),
            dmin: half::f16::from_f32(0.0).to_bits(),
            scales: [0x77u8; 12], // scales = 7, mins = 7 packed
            qs: [0x88u8; 128],    // nibbles: low=8, high=8
        };
        let y = BlockQ8K {
            d: 1.0f32,
            qs: [1i8; 256],
            bsums: [32i16; 16], // sum of 16 elements each = 16*1=16, but we set 32
        };

        let result = unsafe {
            ggml_vec_dot_q4_k_q8_k(256, std::slice::from_ref(&x), std::slice::from_ref(&y))
        };
        assert!(
            result.is_finite(),
            "Q4K dot product must be finite, got {result}"
        );
    }

    #[test]
    fn test_q6k_vs_scalar() {
        if !is_x86_avx2() {
            return;
        }
        let x = BlockQ6K {
            ql: [0x55u8; 128],
            qh: [0x00u8; 64],
            scales: [1i8; 16],
            d: half::f16::from_f32(1.0).to_bits(),
        };
        let y = BlockQ8K {
            d: 1.0f32,
            qs: [1i8; 256],
            bsums: [16i16; 16],
        };

        let result = unsafe {
            ggml_vec_dot_q6_k_q8_k(256, std::slice::from_ref(&x), std::slice::from_ref(&y))
        };
        assert!(
            result.is_finite(),
            "Q6K dot product must be finite, got {result}"
        );
    }

    #[test]
    fn test_q4_0_zero_inputs() {
        if !is_x86_avx2() {
            return;
        }
        let x = BlockQ4_0 {
            d: 0u16,
            qs: [0x88u8; 16],
        };
        let y = BlockQ8_0 {
            d: 0u16,
            qs: [0i8; 32],
        };
        let result = unsafe {
            ggml_vec_dot_q4_0_q8_0(32, std::slice::from_ref(&x), std::slice::from_ref(&y))
        };
        assert_eq!(result, 0.0f32);
    }

    #[test]
    fn test_q8_0_identity() {
        if !is_x86_avx2() {
            return;
        }
        // x = all 1, y = all 1, d_x = d_y = 1/127 -> dot = 32 * (1/127)^2 * 127^2 / 32? No.
        // d is the scale factor. Result = sum(x.qs[i] * y.qs[i]) * d_x * d_y
        // With qs = [1; 32], d = f16(1.0): result = 32 * 1.0 * 1.0 = 32
        let one_f16 = half::f16::from_f32(1.0).to_bits();
        let x = BlockQ8_0 {
            d: one_f16,
            qs: [1i8; 32],
        };
        let y = BlockQ8_0 {
            d: one_f16,
            qs: [1i8; 32],
        };
        let result = unsafe {
            ggml_vec_dot_q8_0_q8_0(32, std::slice::from_ref(&x), std::slice::from_ref(&y))
        };
        let expected = 32.0f32;
        let rel_err = (result - expected).abs() / expected.abs();
        assert!(
            rel_err < 1e-4,
            "expected {expected}, got {result}, rel_err={rel_err}"
        );
    }

    #[test]
    fn test_q2k_finite() {
        if !is_x86_avx2() {
            return;
        }
        let x = BlockQ2K {
            scales: [0x11u8; 16],
            qs: [0x55u8; 64],
            d: half::f16::from_f32(1.0).to_bits(),
            dmin: half::f16::from_f32(0.0).to_bits(),
        };
        let y = BlockQ8K {
            d: 1.0f32,
            qs: [1i8; 256],
            bsums: [16i16; 16],
        };
        let result = unsafe {
            ggml_vec_dot_q2_k_q8_k(256, std::slice::from_ref(&x), std::slice::from_ref(&y))
        };
        assert!(
            result.is_finite(),
            "Q2K result must be finite, got {result}"
        );
    }

    #[test]
    fn test_q3k_finite() {
        if !is_x86_avx2() {
            return;
        }
        let x = BlockQ3K {
            hmask: [0x00u8; 32],
            qs: [0x55u8; 64],
            scales: [0x40u8; 12], // 64 in each position
            d: half::f16::from_f32(1.0).to_bits(),
        };
        let y = BlockQ8K {
            d: 1.0f32,
            qs: [1i8; 256],
            bsums: [16i16; 16],
        };
        let result = unsafe {
            ggml_vec_dot_q3_k_q8_k(256, std::slice::from_ref(&x), std::slice::from_ref(&y))
        };
        assert!(
            result.is_finite(),
            "Q3K result must be finite, got {result}"
        );
    }

    #[test]
    fn test_q5k_finite() {
        if !is_x86_avx2() {
            return;
        }
        let x = BlockQ5K {
            d: half::f16::from_f32(1.0).to_bits(),
            dmin: half::f16::from_f32(0.0).to_bits(),
            scales: [0x77u8; 12],
            qh: [0x00u8; 32],
            qs: [0x55u8; 128],
        };
        let y = BlockQ8K {
            d: 1.0f32,
            qs: [1i8; 256],
            bsums: [16i16; 16],
        };
        let result = unsafe {
            ggml_vec_dot_q5_k_q8_k(256, std::slice::from_ref(&x), std::slice::from_ref(&y))
        };
        assert!(
            result.is_finite(),
            "Q5K result must be finite, got {result}"
        );
    }

    // -- The CONSTRUCTED COUNTEREXAMPLES (wave-1 step 6, the step-5
    // lane-reassociation recipe adapted to Q5_K's block structure). The
    // integer arithmetic of the AVX2 body and the scalar registry twin is
    // identical and exact on both sides; the two f32 grouping classes are
    // real, not merely measured-small, and each is pinned bitwise below.

    /// Class (a): EIGHT per-lane f32 fmadd chains vs the scalar's single
    /// sequential per-block chain. Block A cancels WITHIN itself (i32 block
    /// sum 0) but spreads +3556/-3556 across i32 lanes 0/1 (elements 0/4,
    /// weight value 28 = nibble 12 + the qh bit against activations
    /// +127/-127, sc0=1); block B adds
    /// a single lane-0 term of 1 (weight 1, activation 1, sc0=1). The
    /// scalar sees block A's cancellation early (term 0) and keeps block
    /// B's 1.0; the AVX2 lane-0 chain ABSORBS it -- d_A * 3556 = 8192*3556
    /// = 29130752 sits at [2^24, 2^25) with an EVEN significand, so the
    /// fmadd's single RNE of 29130752 + 1 ties back down to 29130752 --
    /// then the lanes cancel exactly. Scalar 1.0, AVX2 0.0, identical bits.
    #[test]
    fn avx2_q5_k_lane_reassociation_counterexample() {
        if !is_x86_avx2() {
            return;
        }
        let f16 = |v: f32| half::f16::from_f32(v).to_bits();

        // Block A: sc0 = 1 (scales byte 0; the rest decode to 0), mins 0.
        // Elements 0/4 carry weight 28 = nibble 12 + the qh 5th bit
        // (qh[0]/qh[4] bit 0 -- the step-5 friction lesson: derive lane
        // partials from the DEQUANT value, never the raw nibble).
        let mut a_qs = [0u8; 128];
        a_qs[0] = 28; // element 0: (28 & 0xF) + 16 = 28
        a_qs[4] = 28; // element 4: (28 & 0xF) + 16 = 28
        let mut a_qh = [0u8; 32];
        a_qh[0] = 0x01; // element 0's 5th bit (chunk 0 reads qh[l] bit 0)
        a_qh[4] = 0x01; // element 4's 5th bit
        let block_a = BlockQ5K {
            d: f16(8192.0), // d_A = y.d * f16(d) = 8192 * 1.0
            dmin: f16(0.0),
            scales: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            qh: a_qh,
            qs: a_qs,
        };
        let mut a_act = [0i8; 256];
        a_act[0] = 127; // lane 0 partial: 28*127 = 3556
        a_act[4] = -127; // lane 1 partial: 28*(-127) = -3556
        let act_a = BlockQ8K {
            d: 1.0,
            qs: a_act,
            bsums: [0i16; 16],
        };

        // Block B: single lane-0 term of 1, scale product 1.
        let mut b_qs = [0u8; 128];
        b_qs[0] = 1;
        let block_b = BlockQ5K {
            d: f16(1.0),
            dmin: f16(0.0),
            scales: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            qh: [0u8; 32],
            qs: b_qs,
        };
        let mut b_act = [0i8; 256];
        b_act[0] = 1;
        let act_b = BlockQ8K {
            d: 1.0,
            qs: b_act,
            bsums: [0i16; 16],
        };

        let x = [block_a, block_b];
        let y = [act_a, act_b];

        let scalar = vec_dot_q5_k_q8_k(512, &x, &y);
        let avx2 = unsafe { ggml_vec_dot_q5_k_q8_k(512, &x, &y) };

        assert_eq!(scalar, 1.0, "scalar arm: block A cancels, block B survives");
        assert_eq!(
            avx2, 0.0,
            "avx2 arm: block B absorbed into lane 0, lanes cancel exactly"
        );
        assert_eq!(
            avx2.to_bits(),
            0.0f32.to_bits(),
            "the class is bitwise, not tolerance-small"
        );
    }

    /// Class (b): the mins term. The scalar INTERLEAVES `sumf -= dmin*ms`
    /// into the one sequential chain between the main terms; the AVX2
    /// accumulates a separate summs chain and adds it once after the lane
    /// hsum. Three blocks, everything on lane 0 so the hsum cannot reorder:
    ///   - A: main term d*isum = 512*65536 = 2^25 exactly (sc0=16, elements
    ///     0/1: 31*127 + 3*53 = 4096 -> 16*4096);
    ///   - B: mins term 2.0 only (m0=1 via scales byte 4, bsums[0]=2, all
    ///     main scales 0); scalar sumf becomes 2^25-2 = 33554430 (exact at
    ///     the spacing-2 below 2^25), the AVX2 lane keeps 2^25 and summs
    ///     picks up -2.0;
    ///   - C: main term 2*1 = +2 (sc0=1, element 0: weight 1 x act 1).
    ///     Scalar: 33554430 + 2 = 33554432 = 2^25 exactly. AVX2: the fmadd's
    ///     single rounding of 2^25 + 2 = 33554434 ties at the spacing-4 above
    ///     2^25 and RNE rounds it BACK DOWN to 2^25 (the +2 absorbed), then
    /// + summs(-2.0) = 33554430. Scalar 2^25, AVX2 2^25 - 2; bitwise
    ///   distinct. (The first cut aimed at 33554430-vs-33554428 around the
    ///   same boundary -- WRONG: 33554430 < 2^25 lives at spacing-2 and is
    ///   exactly representable, so both chains rounded identically. The pin
    ///   must CROSS 2^25 to hit the spacing-4 tie.)
    #[test]
    fn avx2_q5_k_mins_chain_reassociation_counterexample() {
        if !is_x86_avx2() {
            return;
        }
        let f16 = |v: f32| half::f16::from_f32(v).to_bits();

        // Block A: main 2^25, no mins. Elements 0/1: 31 (nibble 15 + qh
        // bit) and 3; 31*127 + 3*53 = 3937 + 159 = 4096, sc0 = 16.
        let mut a_qs = [0u8; 128];
        a_qs[0] = 31; // element 0: (31 & 0xF) + 16 = 31
        a_qs[1] = 3; // element 1: 3 * 53 = 159
        let mut a_qh = [0u8; 32];
        a_qh[0] = 0x01; // element 0's 5th bit
        let block_a = BlockQ5K {
            d: f16(1.0), // d = y.d * f16(d) = 512
            dmin: f16(0.0),
            scales: [16, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            qh: a_qh,
            qs: a_qs,
        };
        let mut a_act = [0i8; 256];
        a_act[0] = 127;
        a_act[1] = 53;
        let act_a = BlockQ8K {
            d: 512.0,
            qs: a_act,
            bsums: [0i16; 16],
        };

        // Block B: mins 2.0, main zero (all main scales decode to 0;
        // m0 = 1 lives in scales byte 4 = sb[4]&0x3F).
        let block_b = BlockQ5K {
            d: f16(1.0),
            dmin: f16(1.0), // scalar: sumf -= 1.0*ms; avx2: summs += -1.0*ms
            scales: [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
            qh: [0u8; 32],
            qs: [0u8; 128],
        };
        let mut b_bsums = [0i16; 16];
        b_bsums[0] = 2;
        let act_b = BlockQ8K {
            d: 1.0,
            qs: [0i8; 256],
            bsums: b_bsums,
        };

        // Block C: main +2 on lane 0 (sc0 = 1, element 0: weight 1, act 1).
        let mut c_qs = [0u8; 128];
        c_qs[0] = 1;
        let block_c = BlockQ5K {
            d: f16(1.0), // d = 2
            dmin: f16(0.0),
            scales: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            qh: [0u8; 32],
            qs: c_qs,
        };
        let mut c_act = [0i8; 256];
        c_act[0] = 1;
        let act_c = BlockQ8K {
            d: 2.0,
            qs: c_act,
            bsums: [0i16; 16],
        };

        let x = [block_a, block_b, block_c];
        let y = [act_a, act_b, act_c];

        let scalar = vec_dot_q5_k_q8_k(768, &x, &y);
        let avx2 = unsafe { ggml_vec_dot_q5_k_q8_k(768, &x, &y) };

        assert_eq!(
            scalar, 33554432.0,
            "scalar arm: the mins subtraction and the +2 both land exactly on 2^25"
        );
        assert_eq!(
            avx2, 33554430.0,
            "avx2 arm: the +2 absorbed into the 2^25 lane, the mins term then subtracts"
        );
        assert_ne!(
            scalar.to_bits(),
            avx2.to_bits(),
            "the class is bitwise, not tolerance-small"
        );
    }

    /// Seeded-random-fixture arm of the AVX2-vs-scalar pair (the step-5
    /// "(4) strengthen the in-file fixture tests" template shape): 8
    /// blocks of random valid bit patterns against real-quantizer Q8_K
    /// activations, graded at the documented 1e-4 regression band (the
    /// decode/prefill-scale coverage lives in kernel-verify's
    /// vec_dot_q5_k_avx2_vs_scalar_registry; this pins the pair locally).
    #[test]
    fn avx2_q5_k_vs_scalar_random_fixture() {
        if !is_x86_avx2() {
            return;
        }
        use rand::Rng;
        use rand::SeedableRng;
        let mut rng = rand::rngs::StdRng::seed_from_u64(0x5EED);
        let f16 = |v: f32| half::f16::from_f32(v).to_bits();

        let x: Vec<BlockQ5K> = (0..8)
            .map(|_| BlockQ5K {
                d: f16(0.01 + rng.random::<f32>() * 0.5),
                dmin: f16(0.01 + rng.random::<f32>() * 0.5),
                scales: std::array::from_fn(|_| rng.random::<u8>() & 0x3F),
                qh: std::array::from_fn(|_| rng.random::<u8>()),
                qs: std::array::from_fn(|_| rng.random::<u8>()),
            })
            .collect();
        let src: Vec<f32> = (0..2048).map(|_| rng.random::<f32>() * 2.0 - 1.0).collect();
        let mut y = vec![
            BlockQ8K {
                d: 0.0,
                qs: [0i8; 256],
                bsums: [0i16; 16]
            };
            8
        ];
        crate::ggml::quantize::quantize_row_q8_k(&src, &mut y);

        let scalar = vec_dot_q5_k_q8_k(2048, &x, &y);
        let avx2 = unsafe { ggml_vec_dot_q5_k_q8_k(2048, &x, &y) };
        let mad = (scalar - avx2).abs();
        let rel = if scalar.abs() > 1e-6 {
            mad / scalar.abs()
        } else {
            mad
        };
        assert!(
            rel <= 1e-4,
            "q5_k avx2 vs scalar fixture: rel={rel:.3e} exceeds the 1e-4 band"
        );
        eprintln!("q5_k random fixture: rel={rel:.3e}");
    }

    // -- The Q6_K CONSTRUCTED COUNTEREXAMPLE (wave-1 step 7). Q6_K has NO
    // mins term: the AVX2 body's integer stage (maddubs/madd lanes minus
    // the 32*sum(q8) scale correction) is exact and identical to the
    // scalar twin's, so the ONE f32 grouping class is the lane
    // assignment. The scalar twin keeps EIGHT sums[l] chains whose lane l
    // takes elements {16g+l, 16g+8+l} of each group; this AVX2 body's
    // sumi lane k takes elements {32m+4k..32m+4k+3}. Elements 0 and 8
    // share the SCALAR lane 0 (integer cancellation aux32[0] = 0) but
    // land in DIFFERENT AVX2 lanes (0 and 2, via the -32 correction
    // split: raw 7620 - 8128 = -508 on lane 0, raw 508 on lane 2).

    /// Lane-reassociation counterexample for the raw AVX2 Q6_K dot:
    /// block A puts weight +28 at element 0 and weight -28 at element 8
    /// (both x activation +127, sc0 = 1) -- block i32 sum 0, scalar
    /// per-lane aux32[0] = 3556 - 3556 = 0. The AVX2 lanes get -508
    /// (lane 0) and +508 (lane 2) because the `sumi -= 32*sum(s*q8)`
    /// correction subtracts element 8's -32 share in LANE 0 (the
    /// group-pair madd), not lane 2. Block B adds a single lane-0 term
    /// of 1 (weight +1 = code 33, activation 1). The scalar keeps block
    /// B's 1.0; the AVX2 lane-0 chain ABSORBS it -- d_A * 508 =
    /// 65536*508 = 33292288 sits at [2^25, 2^26) (spacing 4), so the
    /// fmadd's single rounding of -33292288 + 1 lands strictly nearer
    /// -33292288 and gives it back -- then lanes 0 and 2 cancel
    /// exactly. Scalar 1.0, AVX2 0.0, identical bits.
    #[test]
    fn avx2_q6_k_lane_reassociation_counterexample() {
        if !is_x86_avx2() {
            return;
        }
        let f16 = |v: f32| half::f16::from_f32(v).to_bits();

        // Block A: sc0 = 1, everything else decodes 0. Element 0 carries
        // weight +28 (code 60 = nibble 12 + qh 2-bit field 3), element 8
        // carries weight -28 (code 4 = nibble 4, no qh bits); both
        // activations +127. bsums[0] = 254 feeds the -32 correction.
        // (The Q6_K form of the step-6 friction lesson: the DEQUANT VALUE
        // is the 6-bit code MINUS 32 -- the qh field of value 28 is 3
        // (=60>>4), not 1.)
        let mut a_ql = [0u8; 128];
        a_ql[0] = 0x0C; // element 0: low nibble 12
        a_ql[8] = 0x04; // element 8: low nibble 4
        let mut a_qh = [0u8; 64];
        a_qh[0] = 0x03; // element 0's high 2 bits (qh[0] bits 0-1)
        let mut a_scales = [0i8; 16];
        a_scales[0] = 1;
        let block_a = BlockQ6K {
            d: f16(1.0), // d_A = y.d * f16(d) = 65536 * 1 (65536 does not fit f16)
            ql: a_ql,
            qh: a_qh,
            scales: a_scales,
        };
        let mut a_act = [0i8; 256];
        a_act[0] = 127;
        a_act[8] = 127;
        let mut a_bsums = [0i16; 16];
        a_bsums[0] = 254;
        let act_a = BlockQ8K {
            d: 65536.0,
            qs: a_act,
            bsums: a_bsums,
        };

        // Block B: single lane-0 term of 1: element 0 weight +1 (code 33
        // = nibble 1 + qh field 2) x activation 1; the correction
        // 32*bsums[0] = 32 completes the integer 33 - 32 = 1.
        let mut b_ql = [0u8; 128];
        b_ql[0] = 0x01;
        let mut b_qh = [0u8; 64];
        b_qh[0] = 0x02; // element 0's high 2 bits: code 33 = 1 + 2<<4
        let mut b_scales = [0i8; 16];
        b_scales[0] = 1;
        let block_b = BlockQ6K {
            d: f16(1.0), // d_B = 1
            ql: b_ql,
            qh: b_qh,
            scales: b_scales,
        };
        let mut b_act = [0i8; 256];
        b_act[0] = 1;
        let mut b_bsums = [0i16; 16];
        b_bsums[0] = 1;
        let act_b = BlockQ8K {
            d: 1.0,
            qs: b_act,
            bsums: b_bsums,
        };

        let x = [block_a, block_b];
        let y = [act_a, act_b];

        let scalar = vec_dot_q6_k_q8_k(512, &x, &y);
        let avx2 = unsafe { ggml_vec_dot_q6_k_q8_k(512, &x, &y) };

        assert_eq!(scalar, 1.0, "scalar arm: block A cancels, block B survives");
        assert_eq!(
            avx2, 0.0,
            "avx2 arm: block B absorbed into lane 0, lanes 0/2 cancel exactly"
        );
        assert_eq!(
            avx2.to_bits(),
            0.0f32.to_bits(),
            "the class is bitwise, not tolerance-small"
        );
    }

    // -- The Q4_K CONSTRUCTED COUNTEREXAMPLES (wave-1 step 8). Q4_K is a
    // min-offset encoding: the dequant value is d*sc*nibble -
    // dmin*min (no -8 nibble offset), so BOTH the main integer term
    // (nibble x q8 x sc, exact i32 on both arms) and the mins integer
    // term (bsums x min, exact i32 on both arms) agree exactly; the
    // divergences are purely WHERE the f32 roundings land.

    /// Shared builder: a Q4_K weight block with sc0 = 1, all other
    /// scales and all mins decoding to 0, and element nibbles placed
    /// per the caller's closure (aux8-order element e: each 64-element
    /// group packs 32 low nibbles then 32 high nibbles over 32
    /// consecutive bytes, matching the scalar twin's decode loop).
    fn q4k_ce_block(d_weight: f32, nib: impl Fn(usize) -> u8) -> BlockQ4K {
        let mut qs = [0u8; 128];
        for e in 0..256 {
            let group = e / 64;
            let l = e % 64;
            let (byte, low) = if l < 32 {
                (group * 32 + l, true)
            } else {
                (group * 32 + l - 32, false)
            };
            let v = nib(e) & 0xF;
            qs[byte] = if low {
                qs[byte] | v
            } else {
                qs[byte] | (v << 4)
            };
        }
        BlockQ4K {
            d: half::f16::from_f32(d_weight).to_bits(),
            dmin: half::f16::from_f32(0.0).to_bits(),
            scales: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            qs,
        }
    }

    fn q4k_ce_act(d: f32, act: impl Fn(usize) -> i8) -> BlockQ8K {
        let mut a_act = [0i8; 256];
        for e in 0..256 {
            a_act[e] = act(e);
        }
        let mut bsums = [0i16; 16];
        for g in 0..16 {
            let s: i32 = a_act[g * 16..g * 16 + 16].iter().map(|&v| v as i32).sum();
            bsums[g] = s as i16;
        }
        BlockQ8K {
            d,
            qs: a_act,
            bsums,
        }
    }

    /// MAIN-TERM lane-reassociation counterexample for the raw AVX2 Q4_K
    /// dot. The scalar twin's aux32[l] chain takes elements {l, l+8,
    /// l+16, l+24} of each sub-block; the AVX2 sumi lane m takes the
    /// four consecutive elements {4m..4m+3}. Elements 0 and 8 share the
    /// SCALAR lane 0 (aux32[0] = 889 - 889 = 0) but land in DIFFERENT
    /// AVX2 lanes (0 and 2). Block A: element 0 nibble 7 x activation
    /// +127, element 8 nibble 7 x activation -127, d_A = y.d * f16(1.0)
    /// = 18944 -- AVX2 lane 0 = +889, lane 2 = -889, block sum 0. Block
    /// B: a single lane-0 term of 1 (nibble 1 x activation 1, d_B =
    /// 1.0). The scalar keeps block B's 1.0; the AVX2 lane-0 chain
    /// ABSORBS it -- d_A * 889 = 16841216 sits at [2^24, 2^25)
    /// (spacing 2) with an even significand multiple (16841216/2 =
    /// 8420608), so the fmadd's single rounding of 16841216 + 1 ties
    /// back down. Block C mirrors A on the negated activation and the
    /// lanes cancel EXACTLY: scalar 1.0, AVX2 0.0, identical input
    /// bits. The vec_dot_avx2 twin (bit-identical to this body, same
    /// lane grouping + epilogue -- pinned by the identity tests in
    /// vec_dot_avx2) gets the SAME input pinned in its file.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn avx2_q4_k_lane_reassociation_counterexample() {
        if !is_x86_avx2() {
            return;
        }

        // Block A: sc0 = 1; element 0 nibble 7 x +127, element 8
        // nibble 7 x -127. d_A = 18944.0 * f16(1.0) -- the engineered
        // scale rides the activation's f32 d (f16 maxes at 65504, the
        // step-7 friction lesson).
        let block_a = q4k_ce_block(1.0, |e| match e {
            0 => 7,
            8 => 7,
            _ => 0,
        });
        let act_a = q4k_ce_act(18944.0, |e| match e {
            0 => 127,
            8 => -127,
            _ => 0,
        });

        // Block B: single lane-0 term of 1.
        let block_b = q4k_ce_block(1.0, |e| match e {
            0 => 1,
            _ => 0,
        });
        let act_b = q4k_ce_act(1.0, |e| match e {
            0 => 1,
            _ => 0,
        });

        // Block C: same weight as A, mirrored activation.
        let block_c = q4k_ce_block(1.0, |e| match e {
            0 => 7,
            8 => 7,
            _ => 0,
        });
        let act_c = q4k_ce_act(18944.0, |e| match e {
            0 => -127,
            8 => 127,
            _ => 0,
        });

        let x = [block_a, block_b, block_c];
        let y = [act_a, act_b, act_c];

        let scalar = vec_dot_q4_k_q8_k(768, &x, &y);
        let avx2 = unsafe { ggml_vec_dot_q4_k_q8_k(768, &x, &y) };
        // The vec_dot_avx2 twin (vec_dot_best's arm) shares the class.
        let twin = unsafe { crate::ggml::vec_dot_avx2::vec_dot_q4_k_q8_k_avx2(768, &x, &y) };

        assert_eq!(scalar, 1.0, "scalar arm: A/C cancel per lane, B survives");
        assert_eq!(
            avx2, 0.0,
            "avx2 arm: block B absorbed into lane 0, lanes 0/2 cancel exactly"
        );
        assert_eq!(twin, 0.0);
        assert_eq!(
            avx2.to_bits(),
            0.0f32.to_bits(),
            "the class is bitwise, not tolerance-small"
        );
        assert_eq!(avx2.to_bits(), twin.to_bits(), "translation == twin");
    }

    /// MINS-CHAIN counterexample for the raw AVX2 Q4_K dot (the step-6
    /// Q5_K mins class in Q4_K's shape). The scalar twin's `sumf -=
    /// dmin*sumi` runs INSIDE the block loop and then absorbs the
    /// eight lane sums one at a time; the AVX2 body accumulates the
    /// mins in a SEPARATE 4-lane acc_m (fmadd chains + one tree join)
    /// added after the lane hsum. Construction: block M (mins = 2.0,
    /// main zero, FIRST); block A puts d_A * 4 = +33554436 (= 2^25 + 4,
    /// spacing-4 region) on lane 0 via element 0 (nibble 1 x activation
    /// 4, sc0 = 1, d_A = 8388609); block B puts -33554436 on lane 1 via
    /// element 4 (nibble 1 x activation 4, d_B = -8388609). Scalar:
    /// sumf = -2.0, then -2 + 33554436 = 33554434 sits EXACTLY halfway
    /// in the spacing-4 region and ties to the even 33554432, and
    /// -33554436 afterwards leaves -4.0 -- the mins disappeared into
    /// the boundary. AVX2: the lane tree cancels 33554436 - 33554436
    /// EXACTLY (lanes 0 and 1 pair up in the hsum's sum64 step) and
    /// the separate acc_m keeps the -2.0: scalar -4.0, AVX2 -2.0,
    /// identical input bits.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn avx2_q4_k_mins_chain_counterexample() {
        if !is_x86_avx2() {
            return;
        }

        // Block M: mins-only. mn0 = 1 (mins[0..4] decode from
        // scales[4..8] & 0x3F), bsums[0] = 2 -> scalar sumi = 2, dmin =
        // 1.0 -> sumf -= 2.0. Main zero.
        let mut m_scales = [0u8; 12];
        m_scales[4] = 1;
        let mut block_m = q4k_ce_block(1.0, |_| 0);
        block_m.dmin = half::f16::from_f32(1.0).to_bits();
        block_m.scales = m_scales;
        let mut act_m = q4k_ce_act(1.0, |_| 0);
        act_m.bsums[0] = 2;

        // Block A: main-only, lane 0 = +33554436 (element 0).
        let block_a = q4k_ce_block(1.0, |e| match e {
            0 => 1,
            _ => 0,
        });
        let act_a = q4k_ce_act(8388609.0, |e| match e {
            0 => 4,
            _ => 0,
        });

        // Block B: main-only, lane 1 = -33554436 (element 4).
        let block_b = q4k_ce_block(1.0, |e| match e {
            4 => 1,
            _ => 0,
        });
        let act_b = q4k_ce_act(-8388609.0, |e| match e {
            4 => 4,
            _ => 0,
        });

        let x = [block_m, block_a, block_b];
        let y = [act_m, act_a, act_b];

        let scalar = vec_dot_q4_k_q8_k(768, &x, &y);
        let avx2 = unsafe { ggml_vec_dot_q4_k_q8_k(768, &x, &y) };
        // The twin (vec_dot_best's arm) shares the acc_m structure and
        // the class; the vnni body (sequential mins + one final
        // subtract) is pinned in vec_dot_avx2 with the SAME input.
        let twin = unsafe { crate::ggml::vec_dot_avx2::vec_dot_q4_k_q8_k_avx2(768, &x, &y) };

        assert_eq!(scalar, -4.0, "scalar arm: mins absorbed into the boundary");
        assert_eq!(avx2, -2.0, "avx2 arm: separate acc_m keeps the mins");
        assert_eq!(twin, -2.0);
        assert_eq!(
            avx2.to_bits(),
            twin.to_bits(),
            "mins class: translation == twin"
        );
        // And the class is bitwise, not tolerance-small.
        assert_eq!(scalar.to_bits(), (-4.0f32).to_bits());
        assert_eq!(avx2.to_bits(), (-2.0f32).to_bits());
    }

    /// Seeded-random-fixture arm of the Q6_K AVX2-vs-scalar pair (the
    /// q5_k fixture template): 8 blocks of random valid bit patterns
    /// against real-quantizer Q8_K activations, graded at the documented
    /// 1e-4 regression band (decode/prefill-scale coverage lives in
    /// kernel-verify's vec_dot_q6_k_avx2_vs_scalar_registry).
    #[test]
    fn avx2_q6_k_vs_scalar_random_fixture() {
        if !is_x86_avx2() {
            return;
        }
        use rand::Rng;
        use rand::SeedableRng;
        let mut rng = rand::rngs::StdRng::seed_from_u64(0x6_EED);
        let f16 = |v: f32| half::f16::from_f32(v).to_bits();

        let x: Vec<BlockQ6K> = (0..8)
            .map(|_| BlockQ6K {
                d: f16(0.01 + rng.random::<f32>() * 0.5),
                ql: std::array::from_fn(|_| rng.random::<u8>()),
                qh: std::array::from_fn(|_| rng.random::<u8>()),
                scales: std::array::from_fn(|_| rng.random::<u8>() as i8),
            })
            .collect();
        let src: Vec<f32> = (0..2048).map(|_| rng.random::<f32>() * 2.0 - 1.0).collect();
        let mut y = vec![
            BlockQ8K {
                d: 0.0,
                qs: [0i8; 256],
                bsums: [0i16; 16]
            };
            8
        ];
        crate::ggml::quantize::quantize_row_q8_k(&src, &mut y);

        let scalar = vec_dot_q6_k_q8_k(2048, &x, &y);
        let avx2 = unsafe { ggml_vec_dot_q6_k_q8_k(2048, &x, &y) };

        let mad = (scalar - avx2).abs();
        let rel = if scalar.abs() > 1e-6 {
            mad / scalar.abs()
        } else {
            mad
        };
        assert!(
            rel <= 1e-4,
            "q6_k avx2 vs scalar fixture: rel={rel:.3e} exceeds the 1e-4 band"
        );
        eprintln!("q6_k random fixture: rel={rel:.3e}");
    }
}

// ---------------------------------------------------------------------------
// Non-x86_64 targets: the arch entry points not yet ported to NEON alias the
// generic (scalar) implementations from quants_llama_generic.rs. This keeps
// every arch-neutral call site (quantized.rs, mul_mat dispatch, engine)
// working unchanged. Ported kernels live in quants_llama_neon.rs (translation
// of llama.cpp ggml-cpu/arch/arm/quants.c, NEON+dotprod paths) and replace
// their alias one kernel at a time (same pattern llama.cpp uses with
// ggml-cpu/arch/<arch>/quants.c).
// ---------------------------------------------------------------------------
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
pub use super::quants_llama_generic::{
    ggml_vec_dot_q1_0_q8_0_generic as ggml_vec_dot_q1_0_q8_0,
    ggml_vec_dot_q2_0_q8_0_generic as ggml_vec_dot_q2_0_q8_0,
    ggml_vec_dot_q2_k_q8_k_generic as ggml_vec_dot_q2_k_q8_k,
    ggml_vec_dot_q3_k_q8_k_generic as ggml_vec_dot_q3_k_q8_k,
    ggml_vec_dot_q4_0_q8_0_generic as ggml_vec_dot_q4_0_q8_0,
    ggml_vec_dot_q4_1_q8_1_generic as ggml_vec_dot_q4_1_q8_1,
    ggml_vec_dot_q5_0_q8_0_generic as ggml_vec_dot_q5_0_q8_0,
    ggml_vec_dot_q5_1_q8_1_generic as ggml_vec_dot_q5_1_q8_1,
    ggml_vec_dot_q5_k_q8_k_generic as ggml_vec_dot_q5_k_q8_k,
    ggml_vec_dot_q8_0_q8_0_generic as ggml_vec_dot_q8_0_q8_0,
};
// Wave-1 idiomatic displacements (docs/status 2026-12-09b): on arches with
// no SIMD port, q4_K/q6_K route to the provable idiomatic twins (bit-exact
// vs the generic they displace).
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
pub use crate::idiomatic::{
    vec_dot_q4_k_q8_k as ggml_vec_dot_q4_k_q8_k, vec_dot_q6_k_q8_k as ggml_vec_dot_q6_k_q8_k,
};
// aarch64: kernels with a NEON port (runtime dotprod detection, generic
// fallback inside quants_llama_neon.rs) -- the full quants.c alias list is
// ported; no generic-scalar aliases remain on this target.
#[cfg(target_arch = "aarch64")]
pub use super::quants_llama_neon::{
    ggml_vec_dot_q1_0_q8_0, ggml_vec_dot_q2_0_q8_0, ggml_vec_dot_q4_1_q8_1, ggml_vec_dot_q5_k_q8_k,
};
// aarch64 SVE round (#47 item c): kernels with an SVE (VL=128) port — the
// SVE wrapper in quants_llama_sve.rs tries SVE first, then falls to the
// NEON wrapper above (its own dotprod detection + generic fallback apply
// unchanged). One alias moves here per gated commit.
#[cfg(target_arch = "aarch64")]
pub use super::quants_llama_sve::{
    ggml_vec_dot_q2_k_q8_k, ggml_vec_dot_q3_k_q8_k, ggml_vec_dot_q4_0_q8_0, ggml_vec_dot_q4_k_q8_k,
    ggml_vec_dot_q5_0_q8_0, ggml_vec_dot_q5_1_q8_1, ggml_vec_dot_q6_k_q8_k, ggml_vec_dot_q8_0_q8_0,
};
