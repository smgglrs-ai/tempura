#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::blocks::*;
use super::helpers::f16_to_f32;

#[inline(always)]
#[cfg(target_arch = "x86_64")]
unsafe fn hsum_i32_4(v: __m128i) -> i32 {
    let hi = _mm_unpackhi_epi64(v, v);
    let sum2 = _mm_add_epi32(v, hi);
    let hi32 = _mm_shuffle_epi32(sum2, 0b00_00_00_01);
    let sum1 = _mm_add_epi32(sum2, hi32);
    _mm_cvtsi128_si32(sum1)
}

#[inline(always)]
#[cfg(target_arch = "x86_64")]
unsafe fn hsum_i32_8(v: __m256i) -> i32 {
    let hi128 = _mm256_extracti128_si256(v, 1);
    let lo128 = _mm256_castsi256_si128(v);
    let sum128 = _mm_add_epi32(lo128, hi128);
    let hi64 = _mm_unpackhi_epi64(sum128, sum128);
    let sum64 = _mm_add_epi32(sum128, hi64);
    let hi32 = _mm_shuffle_epi32(sum64, 0b00_00_00_01);
    let sum32 = _mm_add_epi32(sum64, hi32);
    _mm_cvtsi128_si32(sum32)
}

#[inline(always)]
#[cfg(target_arch = "x86_64")]
unsafe fn hsum_f32_8(v: __m256) -> f32 {
    let hi128 = _mm256_extractf128_ps(v, 1);
    let lo128 = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo128, hi128);
    let hi64 = _mm_movehl_ps(sum128, sum128);
    let sum64 = _mm_add_ps(sum128, hi64);
    let hi32 = _mm_movehdup_ps(sum64);
    let sum32 = _mm_add_ss(sum64, hi32);
    _mm_cvtss_f32(sum32)
}

// -- Q4_0 x Q8_0 -----------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn vec_dot_q4_0_q8_0_avx2(n: usize, x: &[BlockQ4_0], y: &[BlockQ8_0]) -> f32 {
    let nb = n / 32;
    let mut acc = _mm256_setzero_ps();

    for ib in 0..nb {
        let d = f16_to_f32(x[ib].d) * f16_to_f32(y[ib].d);

        let bx_bytes = _mm_loadu_si128(x[ib].qs.as_ptr() as *const __m128i);
        let lo = _mm256_cvtepu8_epi16(bx_bytes);
        let bx_shifted = _mm_srli_epi16(bx_bytes, 4);
        let hi = _mm256_cvtepu8_epi16(bx_shifted);

        // mask to 4 bits
        let mask = _mm256_set1_epi16(0x0F);
        let lo = _mm256_and_si256(lo, mask);
        let hi = _mm256_and_si256(hi, mask);

        // subtract 8
        let off = _mm256_set1_epi16(8);
        let lo = _mm256_sub_epi16(lo, off);
        let hi = _mm256_sub_epi16(hi, off);

        // load q8
        let by_lo =
            _mm256_cvtepi8_epi16(_mm_loadu_si128(y[ib].qs[..16].as_ptr() as *const __m128i));
        let by_hi =
            _mm256_cvtepi8_epi16(_mm_loadu_si128(y[ib].qs[16..].as_ptr() as *const __m128i));

        // multiply and horizontal add: i16xi16 -> i32
        let dot_lo = _mm256_madd_epi16(lo, by_lo);
        let dot_hi = _mm256_madd_epi16(hi, by_hi);
        let sum = _mm256_add_epi32(dot_lo, dot_hi);

        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sum), acc);
    }
    hsum_f32_8(acc)
}

// -- Q8_0 x Q8_0 -----------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn vec_dot_q8_0_q8_0_avx2(n: usize, x: &[BlockQ8_0], y: &[BlockQ8_0]) -> f32 {
    let nb = n / 32;
    let mut acc = _mm256_setzero_ps();

    for ib in 0..nb {
        let d = f16_to_f32(x[ib].d) * f16_to_f32(y[ib].d);

        let bx = _mm256_loadu_si256(x[ib].qs.as_ptr() as *const __m256i);
        let by = _mm256_loadu_si256(y[ib].qs.as_ptr() as *const __m256i);

        // maddubs: treat bx as unsigned, by as signed -> pairwise i16 products summed
        // but bx is signed (i8) so we need to handle sign. Simpler: use madd_epi16 on i16
        let bx_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(bx));
        let bx_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(bx, 1));
        let by_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(by));
        let by_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(by, 1));

        let dot_lo = _mm256_madd_epi16(bx_lo, by_lo);
        let dot_hi = _mm256_madd_epi16(bx_hi, by_hi);
        let sum = _mm256_add_epi32(dot_lo, dot_hi);

        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sum), acc);
    }
    hsum_f32_8(acc)
}

// -- Q4_K x Q8_K -----------------------------------------------------------
// Direct translation of ggml's AVX2 Q4K vec_dot: maddubs on nibbles,
// scale applied via shuffle_epi8 inside madd_epi16 (no dequant buffer).

// Scale shuffle table: for each of the 8 scale groups (indexed 0..7),
// provides a 32-byte shuffle mask that broadcasts the correct i16 scale
// value to all 16 positions in the __m256i where that scale's Q4 values live.
#[cfg(target_arch = "x86_64")]
static K_SHUFFLE_Q4K: [[u8; 32]; 8] = [
    [
        0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
        0, 1,
    ],
    [
        2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
        2, 3,
    ],
    [
        4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
        4, 5,
    ],
    [
        6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
        6, 7,
    ],
    [
        8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
        8, 9,
    ],
    [
        10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10,
        11, 10, 11, 10, 11, 10, 11, 10, 11,
    ],
    [
        12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12,
        13, 12, 13, 12, 13, 12, 13, 12, 13,
    ],
    [
        14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14,
        15, 14, 15, 14, 15, 14, 15, 14, 15,
    ],
];

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn vec_dot_q4_k_q8_k_avx2(n: usize, x: &[BlockQ4K], y: &[BlockQ8K]) -> f32 {
    let nb = n / 256;
    let m4 = _mm256_set1_epi8(0x0F);

    let mut acc = _mm256_setzero_ps();
    let mut acc_m = _mm_setzero_ps();

    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;
    let mut utmp = [0u32; 4];

    let x_ptr = x.as_ptr();
    let y_ptr = y.as_ptr();

    for i in 0..nb {
        // Safety: nb = n/256, x.len() == nb, y.len() == nb (caller invariant)
        let xi = &*x_ptr.add(i);
        let yi = &*y_ptr.add(i);
        let d = yi.d * f16_to_f32(xi.d);
        let dmin = -(yi.d * f16_to_f32(xi.dmin));

        // unpack scales and mins
        std::ptr::copy_nonoverlapping(xi.scales.as_ptr(), utmp.as_mut_ptr() as *mut u8, 12);
        utmp[3] = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
        let uaux = utmp[1] & KMASK1;
        utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
        utmp[2] = uaux;
        utmp[0] &= KMASK1;

        // mins_and_scales: 8 scales (i16) in low 128 bits, 8 mins (i16) in high 128 bits
        let mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(
            utmp[3] as i32,
            utmp[2] as i32,
            utmp[1] as i32,
            utmp[0] as i32,
        ));

        // mins accumulation: hadd bsums pairs, madd with mins, fmadd into acc_m
        let q8sums = _mm256_loadu_si256(yi.bsums.as_ptr() as *const __m256i);
        let q8s = _mm_hadd_epi16(
            _mm256_castsi256_si128(q8sums),
            _mm256_extracti128_si256(q8sums, 1),
        );
        let prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
        acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m);

        // duplicate scales (low 128 bits) into both halves for shuffle
        let sc128 = _mm256_castsi256_si128(mins_and_scales);
        let scales = _mm256_set_m128i(sc128, sc128);

        let q4 = xi.qs.as_ptr();
        let q8 = yi.qs.as_ptr();
        let mut sumi = _mm256_setzero_si256();

        for j in 0..4 {
            // Safety: j < 4 -> 2*j+1 < 8 == K_SHUFFLE_Q4K.len()
            let scale_l = _mm256_shuffle_epi8(
                scales,
                _mm256_loadu_si256(K_SHUFFLE_Q4K.get_unchecked(2 * j).as_ptr() as *const __m256i),
            );
            let scale_h = _mm256_shuffle_epi8(
                scales,
                _mm256_loadu_si256(
                    K_SHUFFLE_Q4K.get_unchecked(2 * j + 1).as_ptr() as *const __m256i
                ),
            );

            // load 32 Q4 bytes, extract low/high nibbles
            let q4bits = _mm256_loadu_si256(q4.add(j * 32) as *const __m256i);
            let q4l = _mm256_and_si256(q4bits, m4);
            let q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);

            // maddubs(u8 nibbles, i8 q8) -> 16 i16 products
            // then madd(i16 scale, i16 products) -> 8 i32 scaled sums
            let q8l = _mm256_loadu_si256(q8.add(j * 64) as *const __m256i);
            let mut p16l = _mm256_maddubs_epi16(q4l, q8l);
            p16l = _mm256_madd_epi16(scale_l, p16l);

            let q8h = _mm256_loadu_si256(q8.add(j * 64 + 32) as *const __m256i);
            let mut p16h = _mm256_maddubs_epi16(q4h, q8h);
            p16h = _mm256_madd_epi16(scale_h, p16h);

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16l, p16h));
        }

        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }

    // reduce acc_m (4 f32 lanes) to scalar
    acc_m = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
    acc_m = _mm_add_ss(acc_m, _mm_movehdup_ps(acc_m));

    hsum_f32_8(acc) + _mm_cvtss_f32(acc_m)
}

// -- Q6_K x Q8_K -----------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn vec_dot_q6_k_q8_k_avx2(n: usize, x: &[BlockQ6K], y: &[BlockQ8K]) -> f32 {
    let nb = n / 256;
    let mut acc = _mm256_setzero_ps();

    for i in 0..nb {
        let d = f16_to_f32(x[i].d) * y[i].d;
        let ql = &x[i].ql;
        let qh = &x[i].qh;
        let sc = &x[i].scales;
        let q8 = &y[i].qs;

        // dequant 256 elements into aux buffer, then dot with q8 using AVX2
        let mut aux8 = [0i8; 256];
        let mut a_idx = 0usize;
        let mut ql_off = 0usize;
        let mut qh_off = 0usize;
        for _half in 0..2 {
            for l in 0..32 {
                aux8[a_idx + l] = ((ql[ql_off + l] & 0xF) | ((qh[qh_off + l] & 3) << 4)) as i8 - 32;
                aux8[a_idx + 32 + l] =
                    ((ql[ql_off + 32 + l] & 0xF) | (((qh[qh_off + l] >> 2) & 3) << 4)) as i8 - 32;
                aux8[a_idx + 64 + l] =
                    ((ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4) & 3) << 4)) as i8 - 32;
                aux8[a_idx + 96 + l] =
                    ((ql[ql_off + 32 + l] >> 4) | (((qh[qh_off + l] >> 6) & 3) << 4)) as i8 - 32;
            }
            a_idx += 128;
            ql_off += 64;
            qh_off += 32;
        }

        // dot product with scaling, 16 elements per scale group
        let mut sumi = _mm256_setzero_si256();
        for j in 0..16 {
            let scale = sc[j] as i32;
            let base = j * 16;
            // load 16 dequantized i8 values and 16 q8 values, multiply
            let a_lo = _mm_loadu_si128(aux8[base..].as_ptr() as *const __m128i);
            let b_lo = _mm_loadu_si128(q8[base..].as_ptr() as *const __m128i);
            let a16 = _mm256_cvtepi8_epi16(a_lo);
            let b16 = _mm256_cvtepi8_epi16(b_lo);
            let dot = _mm256_madd_epi16(a16, b16);
            sumi = _mm256_add_epi32(sumi, _mm256_mullo_epi32(dot, _mm256_set1_epi32(scale)));
        }

        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }
    hsum_f32_8(acc)
}

// -- Quantize Q8_0 AVX2 ----------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn quantize_row_q8_0_avx2(src: &[f32], dst: &mut [BlockQ8_0]) {
    let nb = src.len() / 32;
    assert_eq!(src.len() % 32, 0);
    assert_eq!(dst.len(), nb);

    for i in 0..nb {
        let x = &src[i * 32..][..32];
        let v0 = _mm256_loadu_ps(x[0..8].as_ptr());
        let v1 = _mm256_loadu_ps(x[8..16].as_ptr());
        let v2 = _mm256_loadu_ps(x[16..24].as_ptr());
        let v3 = _mm256_loadu_ps(x[24..32].as_ptr());

        // find absolute max
        let sign_mask = _mm256_set1_ps(f32::from_bits(0x7FFFFFFF));
        let a0 = _mm256_and_ps(v0, sign_mask);
        let a1 = _mm256_and_ps(v1, sign_mask);
        let a2 = _mm256_and_ps(v2, sign_mask);
        let a3 = _mm256_and_ps(v3, sign_mask);
        let max01 = _mm256_max_ps(a0, a1);
        let max23 = _mm256_max_ps(a2, a3);
        let max0123 = _mm256_max_ps(max01, max23);
        let amax = hmax_f32_8(max0123);

        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };

        dst[i].d = super::helpers::f32_to_f16(d);

        let mul = _mm256_set1_ps(id);
        let r0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, mul));
        let r1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, mul));
        let r2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, mul));
        let r3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, mul));

        // pack i32 -> i16 -> i8
        let r01 = _mm256_packs_epi32(r0, r1);
        let r23 = _mm256_packs_epi32(r2, r3);
        let r0123 = _mm256_packs_epi16(r01, r23);

        // fix lane crossing from 256-bit packs: need to permute
        let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let result = _mm256_permutevar8x32_epi32(r0123, perm);

        _mm256_storeu_si256(dst[i].qs.as_mut_ptr() as *mut __m256i, result);
    }
}

#[cfg(target_arch = "x86_64")]
unsafe fn hmax_f32_8(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let m128 = _mm_max_ps(lo, hi);
    let m64 = _mm_movehl_ps(m128, m128);
    let m64 = _mm_max_ps(m128, m64);
    let m32 = _mm_movehdup_ps(m64);
    let m32 = _mm_max_ss(m64, m32);
    _mm_cvtss_f32(m32)
}

// -- Quantize Q8_K AVX2 ----------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn quantize_row_q8_k_avx2(src: &[f32], dst: &mut [BlockQ8K]) {
    let nb = src.len() / 256;
    assert_eq!(src.len() % 256, 0);
    assert_eq!(dst.len(), nb);

    let sign_mask = _mm256_set1_ps(f32::from_bits(0x7FFFFFFF));
    let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    for i in 0..nb {
        let x = &src[i * 256..][..256];

        // find amax and max (signed) across 256 elements using AVX2
        let mut amax_vec = _mm256_setzero_ps();
        for chunk in 0..32 {
            let v = _mm256_loadu_ps(x[chunk * 8..].as_ptr());
            amax_vec = _mm256_max_ps(amax_vec, _mm256_and_ps(v, sign_mask));
        }
        let amax = hmax_f32_8(amax_vec);

        if amax == 0.0 {
            dst[i].d = 0.0;
            dst[i].qs = [0i8; 256];
            dst[i].bsums = [0i16; 16];
            continue;
        }

        // find signed max (same direction as ggml scalar reference)
        let mut max = 0.0f32;
        for j in 0..256 {
            if x[j].abs() >= amax - 1e-10 {
                max = x[j];
                break;
            }
        }

        let iscale = -127.0 / max;
        let mul = _mm256_set1_ps(iscale);

        // quantize 32 elements at a time using AVX2 pack chain
        for chunk in 0..8 {
            let base = chunk * 32;
            let v0 = _mm256_loadu_ps(x[base..].as_ptr());
            let v1 = _mm256_loadu_ps(x[base + 8..].as_ptr());
            let v2 = _mm256_loadu_ps(x[base + 16..].as_ptr());
            let v3 = _mm256_loadu_ps(x[base + 24..].as_ptr());

            let r0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, mul));
            let r1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, mul));
            let r2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, mul));
            let r3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, mul));

            // clamp to [-127, 127]
            let min_val = _mm256_set1_epi32(-127);
            let max_val = _mm256_set1_epi32(127);
            let r0 = _mm256_min_epi32(_mm256_max_epi32(r0, min_val), max_val);
            let r1 = _mm256_min_epi32(_mm256_max_epi32(r1, min_val), max_val);
            let r2 = _mm256_min_epi32(_mm256_max_epi32(r2, min_val), max_val);
            let r3 = _mm256_min_epi32(_mm256_max_epi32(r3, min_val), max_val);

            let r01 = _mm256_packs_epi32(r0, r1);
            let r23 = _mm256_packs_epi32(r2, r3);
            let packed = _mm256_packs_epi16(r01, r23);
            let result = _mm256_permutevar8x32_epi32(packed, perm);

            _mm256_storeu_si256(dst[i].qs[base..].as_mut_ptr() as *mut __m256i, result);
        }

        // compute bsums using AVX2
        for j in 0..16 {
            let base = j * 16;
            let v = _mm_loadu_si128(dst[i].qs[base..].as_ptr() as *const __m128i);
            let lo = _mm256_cvtepi8_epi16(v);
            let ones = _mm256_set1_epi16(1);
            let sums = _mm256_madd_epi16(lo, ones); // pairwise sum -> 8 i32
            dst[i].bsums[j] = hsum_i32_8(sums) as i16;
        }

        dst[i].d = 1.0 / iscale;
    }
}

// -- VNNI variants (AVX-VNNI: _mm256_dpbusd_avx_epi32) --------------------------
// dpbusd does u8xi8->i32 accumulate across 4 byte pairs per lane in one instruction,
// replacing the maddubs_epi16 + madd_epi16 two-step chain.

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni,fma")]
#[inline]
pub unsafe fn vec_dot_q4_k_q8_k_vnni(n: usize, x: &[BlockQ4K], y: &[BlockQ8K]) -> f32 {
    let nb = n / 256;
    let mask_lo = _mm256_set1_epi8(0x0F);

    let mut acc = _mm256_setzero_ps();
    let mut mins_total = 0.0f32;

    let x_ptr = x.as_ptr();
    let y_ptr = y.as_ptr();

    // Scale/min bitmask constants -- same as AVX2 path.
    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    for i in 0..nb {
        // Safety: nb = n/256, x.len() == nb, y.len() == nb (caller invariant)
        let xi = &*x_ptr.add(i);
        let yi = &*y_ptr.add(i);

        let d = f16_to_f32(xi.d) * yi.d;
        let dmin = f16_to_f32(xi.dmin) * yi.d;

        // Vectorized scale/min extraction (replaces 8x get_scale_min_k4 scalar calls).
        // After the bit ops: utmp[0]=sc[0..3], utmp[1]=sc[4..7], utmp[2]=mn[0..3], utmp[3]=mn[4..7]
        let mut utmp = [0u32; 4];
        std::ptr::copy_nonoverlapping(xi.scales.as_ptr(), utmp.as_mut_ptr() as *mut u8, 12);
        utmp[3] = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
        let uaux = utmp[1] & KMASK1;
        utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
        utmp[2] = uaux;
        utmp[0] &= KMASK1;

        // SIMD mins accumulation: sum_{j=0..15} bsums[j] * mn[j/2]
        // hadd pairs bsums 16->8, madd dot with 8 mins -> 4 i32, then hsum.
        let q8sums = _mm256_loadu_si256(yi.bsums.as_ptr() as *const __m256i);
        let q8s = _mm_hadd_epi16(
            _mm256_castsi256_si128(q8sums),
            _mm256_extracti128_si256(q8sums, 1),
        );
        let mins_128 = _mm_set_epi32(0, 0, utmp[3] as i32, utmp[2] as i32);
        let mins_i16 = _mm_cvtepu8_epi16(mins_128);
        let prod = _mm_madd_epi16(mins_i16, q8s);
        mins_total += dmin * hsum_i32_4(prod) as f32;

        let q4 = xi.qs.as_ptr();
        let q8 = yi.qs.as_ptr();

        // For j in 0..4: sc_lo = sc[2*j] = byte 2*j of [utmp[0], utmp[1]]
        //                 sc_hi = sc[2*j+1] = byte 2*j+1
        // j/2 selects utmp[0] or utmp[1]; 16*(j%2) shifts to the right word.
        let mut sumi = _mm256_setzero_si256();
        for j in 0..4 {
            let sc_lo = ((utmp[j / 2] >> (16 * (j % 2))) & 0xFF) as i32;
            let sc_hi = ((utmp[j / 2] >> (16 * (j % 2) + 8)) & 0xFF) as i32;

            let q4_chunk = _mm256_loadu_si256(q4.add(j * 32) as *const __m256i);
            let q4_lo = _mm256_and_si256(q4_chunk, mask_lo);
            let q4_hi = _mm256_and_si256(_mm256_srli_epi16(q4_chunk, 4), mask_lo);

            let q8_lo = _mm256_loadu_si256(q8.add(j * 64) as *const __m256i);
            let q8_hi = _mm256_loadu_si256(q8.add(j * 64 + 32) as *const __m256i);

            let dot_lo = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), q4_lo, q8_lo);
            let dot_hi = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), q4_hi, q8_hi);

            sumi = _mm256_add_epi32(sumi, _mm256_mullo_epi32(dot_lo, _mm256_set1_epi32(sc_lo)));
            sumi = _mm256_add_epi32(sumi, _mm256_mullo_epi32(dot_hi, _mm256_set1_epi32(sc_hi)));
        }

        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }
    hsum_f32_8(acc) - mins_total
}

/// Compute dot products of Q8K activation against TWO Q4K weight rows simultaneously.
/// Shares Q8K loads (activation) and bsums hadd across both rows.
/// Returns (dot(x0, y), dot(x1, y)).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni,fma")]
#[inline]
pub unsafe fn vec_dot_q4_k_q8_k_vnni_pair(
    n: usize,
    x0: &[BlockQ4K],
    x1: &[BlockQ4K],
    y: &[BlockQ8K],
) -> (f32, f32) {
    let nb = n / 256;
    let mask_lo = _mm256_set1_epi8(0x0F);

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut mins_total0 = 0.0f32;
    let mut mins_total1 = 0.0f32;

    let x0_ptr = x0.as_ptr();
    let x1_ptr = x1.as_ptr();
    let y_ptr = y.as_ptr();

    // Scale/min bitmask constants -- same as AVX2 path.
    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    for i in 0..nb {
        // Safety: nb = n/256, all slices have len == nb
        let x0i = &*x0_ptr.add(i);
        let x1i = &*x1_ptr.add(i);
        let yi = &*y_ptr.add(i);
        let d_y = yi.d;

        // Vectorized scale/min extraction for row 0.
        // After bit ops: utmp0[0]=sc[0..3], utmp0[1]=sc[4..7], utmp0[2]=mn[0..3], utmp0[3]=mn[4..7]
        let mut utmp0 = [0u32; 4];
        std::ptr::copy_nonoverlapping(x0i.scales.as_ptr(), utmp0.as_mut_ptr() as *mut u8, 12);
        utmp0[3] = ((utmp0[2] >> 4) & KMASK2) | (((utmp0[1] >> 6) & KMASK3) << 4);
        let uaux0 = utmp0[1] & KMASK1;
        utmp0[1] = (utmp0[2] & KMASK2) | (((utmp0[0] >> 6) & KMASK3) << 4);
        utmp0[2] = uaux0;
        utmp0[0] &= KMASK1;

        // Vectorized scale/min extraction for row 1.
        let mut utmp1 = [0u32; 4];
        std::ptr::copy_nonoverlapping(x1i.scales.as_ptr(), utmp1.as_mut_ptr() as *mut u8, 12);
        utmp1[3] = ((utmp1[2] >> 4) & KMASK2) | (((utmp1[1] >> 6) & KMASK3) << 4);
        let uaux1 = utmp1[1] & KMASK1;
        utmp1[1] = (utmp1[2] & KMASK2) | (((utmp1[0] >> 6) & KMASK3) << 4);
        utmp1[2] = uaux1;
        utmp1[0] &= KMASK1;

        // Shared bsums hadd -- computed ONCE for both rows.
        let q8sums = _mm256_loadu_si256(yi.bsums.as_ptr() as *const __m256i);
        let q8s = _mm_hadd_epi16(
            _mm256_castsi256_si128(q8sums),
            _mm256_extracti128_si256(q8sums, 1),
        );

        let d0 = f16_to_f32(x0i.d) * d_y;
        let dmin0 = f16_to_f32(x0i.dmin) * d_y;
        let mins0_128 = _mm_set_epi32(0, 0, utmp0[3] as i32, utmp0[2] as i32);
        let mins0_i16 = _mm_cvtepu8_epi16(mins0_128);
        let prod0 = _mm_madd_epi16(mins0_i16, q8s);
        mins_total0 += dmin0 * hsum_i32_4(prod0) as f32;

        let d1 = f16_to_f32(x1i.d) * d_y;
        let dmin1 = f16_to_f32(x1i.dmin) * d_y;
        let mins1_128 = _mm_set_epi32(0, 0, utmp1[3] as i32, utmp1[2] as i32);
        let mins1_i16 = _mm_cvtepu8_epi16(mins1_128);
        let prod1 = _mm_madd_epi16(mins1_i16, q8s);
        mins_total1 += dmin1 * hsum_i32_4(prod1) as f32;

        let q8 = yi.qs.as_ptr();
        let mut sumi0 = _mm256_setzero_si256();
        let mut sumi1 = _mm256_setzero_si256();

        // For j in 0..4: sc_lo = sc[2*j] = byte (j/2)*word + low of [utmp0/1]
        // j/2 selects utmp word (0 or 1); 16*(j%2) shifts to lower or upper pair.
        for j in 0..4 {
            let sc_lo0 = ((utmp0[j / 2] >> (16 * (j % 2))) & 0xFF) as i32;
            let sc_hi0 = ((utmp0[j / 2] >> (16 * (j % 2) + 8)) & 0xFF) as i32;
            let sc_lo1 = ((utmp1[j / 2] >> (16 * (j % 2))) & 0xFF) as i32;
            let sc_hi1 = ((utmp1[j / 2] >> (16 * (j % 2) + 8)) & 0xFF) as i32;

            // Load Q8K activation ONCE per pair (shared)
            let q8_lo = _mm256_loadu_si256(q8.add(j * 64) as *const __m256i);
            let q8_hi = _mm256_loadu_si256(q8.add(j * 64 + 32) as *const __m256i);

            // Row 0 nibbles
            let q4_chunk0 = _mm256_loadu_si256(x0i.qs.as_ptr().add(j * 32) as *const __m256i);
            let q4_lo0 = _mm256_and_si256(q4_chunk0, mask_lo);
            let q4_hi0 = _mm256_and_si256(_mm256_srli_epi16(q4_chunk0, 4), mask_lo);

            let dot_lo0 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), q4_lo0, q8_lo);
            let dot_hi0 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), q4_hi0, q8_hi);
            sumi0 = _mm256_add_epi32(
                sumi0,
                _mm256_add_epi32(
                    _mm256_mullo_epi32(dot_lo0, _mm256_set1_epi32(sc_lo0)),
                    _mm256_mullo_epi32(dot_hi0, _mm256_set1_epi32(sc_hi0)),
                ),
            );

            // Row 1 nibbles
            let q4_chunk1 = _mm256_loadu_si256(x1i.qs.as_ptr().add(j * 32) as *const __m256i);
            let q4_lo1 = _mm256_and_si256(q4_chunk1, mask_lo);
            let q4_hi1 = _mm256_and_si256(_mm256_srli_epi16(q4_chunk1, 4), mask_lo);

            let dot_lo1 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), q4_lo1, q8_lo);
            let dot_hi1 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), q4_hi1, q8_hi);
            sumi1 = _mm256_add_epi32(
                sumi1,
                _mm256_add_epi32(
                    _mm256_mullo_epi32(dot_lo1, _mm256_set1_epi32(sc_lo1)),
                    _mm256_mullo_epi32(dot_hi1, _mm256_set1_epi32(sc_hi1)),
                ),
            );
        }

        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(sumi0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(sumi1), acc1);
    }

    (
        hsum_f32_8(acc0) - mins_total0,
        hsum_f32_8(acc1) - mins_total1,
    )
}

/// The runtime avx-vnni probe governing the VEX-vnni sub-choices inside
/// the translation `*dispatch*` wrappers below (the moved-binary SIGILL
/// class -- the 94177ca precedent on the tempura-native side, applied
/// here to the interiors wave-1 step 8 left compile-time): a
/// target-cpu=native binary built on an avx_vnni host and carried to an
/// avx2+fma host WITHOUT vnni passes every outer runtime probe and would
/// fault at the first VEX-encoded vpdpbusd. Only "avxvnni" gates the
/// arm: avx512vnni does NOT imply the VEX form (Cooper Lake class), so
/// the old `any(avxvnni, avx512vnni)` cfg sub-choice was an overgrant.
/// The vnni variants compile on every x86_64 build (`#[target_feature(
/// enable)]` does not require the build feature), so the probe alone
/// routes them. Hoisted OnceLock -- the wrappers are per-dot calls (the
/// q6k_avx2_arm_enabled shape, zero per-dot cost). The avx-512 (EVEX)
/// arms stay compile-time-selected: no fleet host builds avx512, so no
/// moved-binary realization exists for them (recorded).
#[cfg(target_arch = "x86_64")]
fn avxvnni_detected() -> bool {
    static PROBE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *PROBE.get_or_init(|| is_x86_feature_detected!("avxvnni"))
}

/// Dispatch pair dot product -- uses VNNI when the runtime probe fires,
/// falls back to two scalar/dispatch calls otherwise.
#[inline(always)]
#[allow(unreachable_code)]
pub fn vec_dot_q4_k_q8_k_dispatch_pair(
    n: usize,
    x0: &[BlockQ4K],
    x1: &[BlockQ4K],
    y: &[BlockQ8K],
) -> (f32, f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if avxvnni_detected() {
            return unsafe { vec_dot_q4_k_q8_k_vnni_pair(n, x0, x1, y) };
        }
    }
    (
        vec_dot_q4_k_q8_k_dispatch(n, x0, y),
        vec_dot_q4_k_q8_k_dispatch(n, x1, y),
    )
}

/// Compute 4x2 output block: 4 activation rows x 2 weight rows = 8 outputs.
/// Q4K nibbles for both weight rows are loaded once per sub-block and reused across all 4
/// activation rows, achieving 4x better activation reuse than the pair kernel.
/// Returns `results[r][w] = dot(a_r, w_w)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni,fma")]
#[inline]
pub unsafe fn vec_dot_q4k_q8k_4x2_vnni(
    n: usize,
    w0: &[BlockQ4K],
    w1: &[BlockQ4K],
    a0: &[BlockQ8K],
    a1: &[BlockQ8K],
    a2: &[BlockQ8K],
    a3: &[BlockQ8K],
) -> [[f32; 2]; 4] {
    let nb = n / 256;
    let mask_lo = _mm256_set1_epi8(0x0F);

    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    let mut acc = [[_mm256_setzero_ps(), _mm256_setzero_ps()]; 4];
    let mut mins_total = [[0.0f32; 2]; 4];

    let w0_ptr = w0.as_ptr();
    let w1_ptr = w1.as_ptr();
    let a_ptrs = [a0.as_ptr(), a1.as_ptr(), a2.as_ptr(), a3.as_ptr()];

    for i in 0..nb {
        let w0i = &*w0_ptr.add(i);
        let w1i = &*w1_ptr.add(i);

        // Vectorized scale/min extraction -- replaces 2x8 get_scale_min_k4 scalar calls.
        let d0 = f16_to_f32(w0i.d);
        let dmin0 = f16_to_f32(w0i.dmin);
        let mut utmp0 = [0u32; 4];
        std::ptr::copy_nonoverlapping(w0i.scales.as_ptr(), utmp0.as_mut_ptr() as *mut u8, 12);
        utmp0[3] = ((utmp0[2] >> 4) & KMASK2) | (((utmp0[1] >> 6) & KMASK3) << 4);
        let uaux0 = utmp0[1] & KMASK1;
        utmp0[1] = (utmp0[2] & KMASK2) | (((utmp0[0] >> 6) & KMASK3) << 4);
        utmp0[2] = uaux0;
        utmp0[0] &= KMASK1;

        let d1 = f16_to_f32(w1i.d);
        let dmin1 = f16_to_f32(w1i.dmin);
        let mut utmp1 = [0u32; 4];
        std::ptr::copy_nonoverlapping(w1i.scales.as_ptr(), utmp1.as_mut_ptr() as *mut u8, 12);
        utmp1[3] = ((utmp1[2] >> 4) & KMASK2) | (((utmp1[1] >> 6) & KMASK3) << 4);
        let uaux1 = utmp1[1] & KMASK1;
        utmp1[1] = (utmp1[2] & KMASK2) | (((utmp1[0] >> 6) & KMASK3) << 4);
        utmp1[2] = uaux1;
        utmp1[0] &= KMASK1;

        // Precompute bsums hadd for each activation (used for mins correction).
        // hadd computed ONCE per activation, reused for both weight rows.
        let q8sums: [__m128i; 4] = std::array::from_fn(|r| {
            let bsums_v = _mm256_loadu_si256((*a_ptrs[r].add(i)).bsums.as_ptr() as *const __m256i);
            _mm_hadd_epi16(
                _mm256_castsi256_si128(bsums_v),
                _mm256_extracti128_si256(bsums_v, 1),
            )
        });
        let d_ys: [f32; 4] = std::array::from_fn(|r| (*a_ptrs[r].add(i)).d);
        let q8_ptrs: [*const i8; 4] = std::array::from_fn(|r| (*a_ptrs[r].add(i)).qs.as_ptr());

        // SIMD mins correction for each activation x weight row pair.
        for r in 0..4 {
            let d_y = d_ys[r];
            let mins0_128 = _mm_set_epi32(0, 0, utmp0[3] as i32, utmp0[2] as i32);
            let prod0 = _mm_madd_epi16(_mm_cvtepu8_epi16(mins0_128), q8sums[r]);
            mins_total[r][0] += dmin0 * d_y * hsum_i32_4(prod0) as f32;

            let mins1_128 = _mm_set_epi32(0, 0, utmp1[3] as i32, utmp1[2] as i32);
            let prod1 = _mm_madd_epi16(_mm_cvtepu8_epi16(mins1_128), q8sums[r]);
            mins_total[r][1] += dmin1 * d_y * hsum_i32_4(prod1) as f32;
        }

        let mut sumi = [[_mm256_setzero_si256(), _mm256_setzero_si256()]; 4];

        for j in 0..4 {
            // Q4K nibbles for w0 and w1 -- loaded ONCE, reused across all 4 activation rows.
            let q4_chunk0 = _mm256_loadu_si256(w0i.qs.as_ptr().add(j * 32) as *const __m256i);
            let q4_lo0 = _mm256_and_si256(q4_chunk0, mask_lo);
            let q4_hi0 = _mm256_and_si256(_mm256_srli_epi16(q4_chunk0, 4), mask_lo);
            let sc_lo0 = ((utmp0[j / 2] >> (16 * (j % 2))) & 0xFF) as i32;
            let sc_hi0 = ((utmp0[j / 2] >> (16 * (j % 2) + 8)) & 0xFF) as i32;

            let q4_chunk1 = _mm256_loadu_si256(w1i.qs.as_ptr().add(j * 32) as *const __m256i);
            let q4_lo1 = _mm256_and_si256(q4_chunk1, mask_lo);
            let q4_hi1 = _mm256_and_si256(_mm256_srli_epi16(q4_chunk1, 4), mask_lo);
            let sc_lo1 = ((utmp1[j / 2] >> (16 * (j % 2))) & 0xFF) as i32;
            let sc_hi1 = ((utmp1[j / 2] >> (16 * (j % 2) + 8)) & 0xFF) as i32;

            for r in 0..4 {
                let q8_lo = _mm256_loadu_si256(q8_ptrs[r].add(j * 64) as *const __m256i);
                let q8_hi = _mm256_loadu_si256(q8_ptrs[r].add(j * 64 + 32) as *const __m256i);

                let dot_lo0 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), q4_lo0, q8_lo);
                let dot_hi0 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), q4_hi0, q8_hi);
                sumi[r][0] = _mm256_add_epi32(
                    sumi[r][0],
                    _mm256_add_epi32(
                        _mm256_mullo_epi32(dot_lo0, _mm256_set1_epi32(sc_lo0)),
                        _mm256_mullo_epi32(dot_hi0, _mm256_set1_epi32(sc_hi0)),
                    ),
                );

                let dot_lo1 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), q4_lo1, q8_lo);
                let dot_hi1 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), q4_hi1, q8_hi);
                sumi[r][1] = _mm256_add_epi32(
                    sumi[r][1],
                    _mm256_add_epi32(
                        _mm256_mullo_epi32(dot_lo1, _mm256_set1_epi32(sc_lo1)),
                        _mm256_mullo_epi32(dot_hi1, _mm256_set1_epi32(sc_hi1)),
                    ),
                );
            }
        }

        for r in 0..4 {
            let d_y = d_ys[r];
            acc[r][0] = _mm256_fmadd_ps(
                _mm256_set1_ps(d0 * d_y),
                _mm256_cvtepi32_ps(sumi[r][0]),
                acc[r][0],
            );
            acc[r][1] = _mm256_fmadd_ps(
                _mm256_set1_ps(d1 * d_y),
                _mm256_cvtepi32_ps(sumi[r][1]),
                acc[r][1],
            );
        }
    }

    let mut result = [[0.0f32; 2]; 4];
    for r in 0..4 {
        result[r][0] = hsum_f32_8(acc[r][0]) - mins_total[r][0];
        result[r][1] = hsum_f32_8(acc[r][1]) - mins_total[r][1];
    }
    result
}

/// Dispatch 4x2 block kernel. Uses VNNI when available, falls back to four pair calls.
/// Returns `results[r][w] = dot(a_r, w_w)` for r in 0..4, w in 0..2.
#[inline(always)]
#[allow(unreachable_code)]
pub fn vec_dot_q4k_q8k_dispatch_4x2(
    n: usize,
    w0: &[BlockQ4K],
    w1: &[BlockQ4K],
    a0: &[BlockQ8K],
    a1: &[BlockQ8K],
    a2: &[BlockQ8K],
    a3: &[BlockQ8K],
) -> [[f32; 2]; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if avxvnni_detected() {
            return unsafe { vec_dot_q4k_q8k_4x2_vnni(n, w0, w1, a0, a1, a2, a3) };
        }
    }
    let p0 = vec_dot_q4_k_q8_k_dispatch_pair(n, w0, w1, a0);
    let p1 = vec_dot_q4_k_q8_k_dispatch_pair(n, w0, w1, a1);
    let p2 = vec_dot_q4_k_q8_k_dispatch_pair(n, w0, w1, a2);
    let p3 = vec_dot_q4_k_q8_k_dispatch_pair(n, w0, w1, a3);
    [[p0.0, p0.1], [p1.0, p1.1], [p2.0, p2.1], [p3.0, p3.1]]
}

// -- True 512-bit VNNI variant ---------------------------------------------
// Processes Q4K sub-block pairs using 512-bit dpbusd: one call handles 64 Q8K
// bytes instead of 32, halving dpbusd instruction count per block (4 x 512-bit
// vs 8 x 256-bit). Q8K bytes are non-contiguous within a pair (lo and hi halves
// interleaved), so 4 x 256-bit loads build the 512-bit Q8K operands via
// vinserti64x4 before each pair of dpbusd calls.
//
// Scale groups: each 512-bit dpbusd covers two sub-blocks with independent
// scales; lower/upper 256-bit halves of the result are extracted and scaled
// separately, then folded into the 256-bit sumi accumulator.
//
// avx512dq is required for vextracti64x4 / vinserti64x4 (present on every
// Intel/AMD avx512f CPU in practice; isolated in target_feature + dispatch).

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx512dq,fma")]
#[inline]
pub unsafe fn vec_dot_q4_k_q8_k_avx512(n: usize, x: &[BlockQ4K], y: &[BlockQ8K]) -> f32 {
    let nb = n / 256;
    let mask_lo = _mm512_set1_epi8(0x0F_i8);
    let zero512 = _mm512_setzero_si512();

    // Two independent f32 accumulators -- hides mullo_epi32 latency between iterations.
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut mins_total = 0.0f32;

    let x_ptr = x.as_ptr();
    let y_ptr = y.as_ptr();

    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    // Helper macro: compute `sumi` and `d` for one block, accumulate mins.
    macro_rules! block_compute {
        ($i:expr, $mins_total:expr) => {{
            let xi = &*x_ptr.add($i);
            let yi = &*y_ptr.add($i);
            let d = f16_to_f32(xi.d) * yi.d;
            let dmin = f16_to_f32(xi.dmin) * yi.d;
            let mut utmp = [0u32; 4];
            std::ptr::copy_nonoverlapping(xi.scales.as_ptr(), utmp.as_mut_ptr() as *mut u8, 12);
            utmp[3] = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
            let uaux = utmp[1] & KMASK1;
            utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
            utmp[2] = uaux;
            utmp[0] &= KMASK1;
            let q8sums = _mm256_loadu_si256(yi.bsums.as_ptr() as *const __m256i);
            let q8s = _mm_hadd_epi16(
                _mm256_castsi256_si128(q8sums),
                _mm256_extracti128_si256(q8sums, 1),
            );
            let mins_128 = _mm_set_epi32(0, 0, utmp[3] as i32, utmp[2] as i32);
            let mins_i16 = _mm_cvtepu8_epi16(mins_128);
            let prod = _mm_madd_epi16(mins_i16, q8s);
            $mins_total += dmin * hsum_i32_4(prod) as f32;
            let sc0 = (utmp[0] & 0xFF) as i32;
            let sc1 = ((utmp[0] >> 8) & 0xFF) as i32;
            let sc2 = ((utmp[0] >> 16) & 0xFF) as i32;
            let sc3 = ((utmp[0] >> 24) & 0xFF) as i32;
            let sc4 = (utmp[1] & 0xFF) as i32;
            let sc5 = ((utmp[1] >> 8) & 0xFF) as i32;
            let sc6 = ((utmp[1] >> 16) & 0xFF) as i32;
            let sc7 = ((utmp[1] >> 24) & 0xFF) as i32;
            let q4 = xi.qs.as_ptr();
            let q8 = yi.qs.as_ptr();
            let q4_512_01 = _mm512_loadu_si512(q4 as *const __m512i);
            let q4_lo01 = _mm512_and_si512(q4_512_01, mask_lo);
            let q4_hi01 = _mm512_and_si512(_mm512_srli_epi16(q4_512_01, 4), mask_lo);
            let j0_lo = _mm256_loadu_si256(q8.add(0) as *const __m256i);
            let j0_hi = _mm256_loadu_si256(q8.add(32) as *const __m256i);
            let j1_lo = _mm256_loadu_si256(q8.add(64) as *const __m256i);
            let j1_hi = _mm256_loadu_si256(q8.add(96) as *const __m256i);
            let q8_lo01 = _mm512_inserti64x4(_mm512_castsi256_si512(j0_lo), j1_lo, 1);
            let q8_hi01 = _mm512_inserti64x4(_mm512_castsi256_si512(j0_hi), j1_hi, 1);
            let dot_lo01 = _mm512_dpbusd_epi32(zero512, q4_lo01, q8_lo01);
            let dot_hi01 = _mm512_dpbusd_epi32(zero512, q4_hi01, q8_hi01);
            let lo0 = _mm512_castsi512_si256(dot_lo01);
            let lo1 = _mm512_extracti64x4_epi64(dot_lo01, 1);
            let hi0 = _mm512_castsi512_si256(dot_hi01);
            let hi1 = _mm512_extracti64x4_epi64(dot_hi01, 1);
            let mut sumi = _mm256_setzero_si256();
            sumi = _mm256_add_epi32(sumi, _mm256_mullo_epi32(lo0, _mm256_set1_epi32(sc0)));
            sumi = _mm256_add_epi32(sumi, _mm256_mullo_epi32(hi0, _mm256_set1_epi32(sc1)));
            sumi = _mm256_add_epi32(sumi, _mm256_mullo_epi32(lo1, _mm256_set1_epi32(sc2)));
            sumi = _mm256_add_epi32(sumi, _mm256_mullo_epi32(hi1, _mm256_set1_epi32(sc3)));
            let q4_512_23 = _mm512_loadu_si512(q4.add(64) as *const __m512i);
            let q4_lo23 = _mm512_and_si512(q4_512_23, mask_lo);
            let q4_hi23 = _mm512_and_si512(_mm512_srli_epi16(q4_512_23, 4), mask_lo);
            let j2_lo = _mm256_loadu_si256(q8.add(128) as *const __m256i);
            let j2_hi = _mm256_loadu_si256(q8.add(160) as *const __m256i);
            let j3_lo = _mm256_loadu_si256(q8.add(192) as *const __m256i);
            let j3_hi = _mm256_loadu_si256(q8.add(224) as *const __m256i);
            let q8_lo23 = _mm512_inserti64x4(_mm512_castsi256_si512(j2_lo), j3_lo, 1);
            let q8_hi23 = _mm512_inserti64x4(_mm512_castsi256_si512(j2_hi), j3_hi, 1);
            let dot_lo23 = _mm512_dpbusd_epi32(zero512, q4_lo23, q8_lo23);
            let dot_hi23 = _mm512_dpbusd_epi32(zero512, q4_hi23, q8_hi23);
            let lo2 = _mm512_castsi512_si256(dot_lo23);
            let lo3 = _mm512_extracti64x4_epi64(dot_lo23, 1);
            let hi2 = _mm512_castsi512_si256(dot_hi23);
            let hi3 = _mm512_extracti64x4_epi64(dot_hi23, 1);
            sumi = _mm256_add_epi32(sumi, _mm256_mullo_epi32(lo2, _mm256_set1_epi32(sc4)));
            sumi = _mm256_add_epi32(sumi, _mm256_mullo_epi32(hi2, _mm256_set1_epi32(sc5)));
            sumi = _mm256_add_epi32(sumi, _mm256_mullo_epi32(lo3, _mm256_set1_epi32(sc6)));
            sumi = _mm256_add_epi32(sumi, _mm256_mullo_epi32(hi3, _mm256_set1_epi32(sc7)));
            (d, sumi)
        }};
    }

    // 2x unrolled: process pairs of blocks into independent acc0/acc1.
    // The CPU can pipeline block (i+1)'s loads/VNNI while block i's mullo chain drains.
    let mut i = 0;
    while i + 1 < nb {
        let (d0, sumi0) = block_compute!(i, mins_total);
        let (d1, sumi1) = block_compute!(i + 1, mins_total);
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(sumi0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(sumi1), acc1);
        i += 2;
    }
    // Tail (nb=16 for decode -> always 0; kept for correctness with odd nb).
    while i < nb {
        let (d, sumi) = block_compute!(i, mins_total);
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc0);
        i += 1;
    }

    hsum_f32_8(_mm256_add_ps(acc0, acc1)) - mins_total
}

// -- AVX-512 4x4 micro-tile: 4 act rows x 4 weight rows = 16 outputs ------
//
// Uses 32 ZMM registers without spilling:
//   16 YMM (lower halves of zmm0-zmm15) for sumi[4][4] int accumulators
//   8 ZMM for Q4K nibbles of w0-w3 per sub-block pair
//   8 ZMM for Q8K 512-bit operands of a0-a3 per sub-block pair
//   = 32 ZMM total
//
// Each 512-bit dpbusd covers two sub-blocks (64 elements) vs one (32) in the
// 256-bit kernel, halving dot-product instruction count vs the 4x2 VNNI kernel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx512dq,fma")]
pub unsafe fn vec_dot_q4k_q8k_avx512_4x4(
    n: usize,
    w0: &[BlockQ4K],
    w1: &[BlockQ4K],
    w2: &[BlockQ4K],
    w3: &[BlockQ4K],
    a0: &[BlockQ8K],
    a1: &[BlockQ8K],
    a2: &[BlockQ8K],
    a3: &[BlockQ8K],
) -> [[f32; 4]; 4] {
    let nb = n / 256;
    let mask_lo = _mm512_set1_epi8(0x0F_i8);
    let zero512 = _mm512_setzero_si512();

    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    // 16 float accumulators, one per (act_row, weight_row) pair.
    let mut acc = [[_mm256_setzero_ps(); 4]; 4];
    let mut mins_total = [[0.0f32; 4]; 4];

    let w_ptrs = [w0.as_ptr(), w1.as_ptr(), w2.as_ptr(), w3.as_ptr()];
    let a_ptrs = [a0.as_ptr(), a1.as_ptr(), a2.as_ptr(), a3.as_ptr()];

    for i in 0..nb {
        // Scale / min extraction for all 4 weight rows.
        let mut utmp = [[0u32; 4]; 4];
        let mut d_w = [0.0f32; 4];
        let mut dmin_w = [0.0f32; 4];
        for w in 0..4usize {
            let wi = &*w_ptrs[w].add(i);
            d_w[w] = f16_to_f32(wi.d);
            dmin_w[w] = f16_to_f32(wi.dmin);
            std::ptr::copy_nonoverlapping(wi.scales.as_ptr(), utmp[w].as_mut_ptr() as *mut u8, 12);
            utmp[w][3] = ((utmp[w][2] >> 4) & KMASK2) | (((utmp[w][1] >> 6) & KMASK3) << 4);
            let uaux = utmp[w][1] & KMASK1;
            utmp[w][1] = (utmp[w][2] & KMASK2) | (((utmp[w][0] >> 6) & KMASK3) << 4);
            utmp[w][2] = uaux;
            utmp[w][0] &= KMASK1;
        }

        // bsums hadd and d_y for all 4 activation rows.
        let mut q8sums = [_mm_setzero_si128(); 4];
        let mut d_y = [0.0f32; 4];
        let mut q8_blk_ptrs = [std::ptr::null::<i8>(); 4];
        for r in 0..4usize {
            let ai = &*a_ptrs[r].add(i);
            d_y[r] = ai.d;
            let bsums_v = _mm256_loadu_si256(ai.bsums.as_ptr() as *const __m256i);
            q8sums[r] = _mm_hadd_epi16(
                _mm256_castsi256_si128(bsums_v),
                _mm256_extracti128_si256(bsums_v, 1),
            );
            q8_blk_ptrs[r] = ai.qs.as_ptr();
        }

        // Mins correction for all 16 (r, w) pairs.
        for r in 0..4usize {
            for w in 0..4usize {
                let mins_128 = _mm_set_epi32(0, 0, utmp[w][3] as i32, utmp[w][2] as i32);
                let prod = _mm_madd_epi16(_mm_cvtepu8_epi16(mins_128), q8sums[r]);
                mins_total[r][w] += dmin_w[w] * d_y[r] * hsum_i32_4(prod) as f32;
            }
        }

        // 16 integer sumi accumulators, reset per block.
        let mut sumi = [[_mm256_setzero_si256(); 4]; 4];

        // -- Sub-block pair 01 ----------------------------------------------
        // Q4K nibble bytes 0..63: sub-blocks j=0 (bytes 0-31) and j=1 (bytes 32-63).
        // Scales from utmp[w][0]: sc0=(b0&0xFF), sc1=(b0>>8), sc2=(b0>>16), sc3=(b0>>24).
        for w in 0..4usize {
            let q4_ptr = (*w_ptrs[w].add(i)).qs.as_ptr();
            let q4_512 = _mm512_loadu_si512(q4_ptr as *const __m512i);
            let q4_lo = _mm512_and_si512(q4_512, mask_lo);
            let q4_hi = _mm512_and_si512(_mm512_srli_epi16(q4_512, 4), mask_lo);

            let b0 = utmp[w][0];
            let sc0 = (b0 & 0xFF) as i32;
            let sc1 = ((b0 >> 8) & 0xFF) as i32;
            let sc2 = ((b0 >> 16) & 0xFF) as i32;
            let sc3 = ((b0 >> 24) & 0xFF) as i32;

            for r in 0..4usize {
                // Build 512-bit Q8K operands: [j=0_lo | j=1_lo] and [j=0_hi | j=1_hi].
                let j0_lo = _mm256_loadu_si256(q8_blk_ptrs[r].add(0) as *const __m256i);
                let j0_hi = _mm256_loadu_si256(q8_blk_ptrs[r].add(32) as *const __m256i);
                let j1_lo = _mm256_loadu_si256(q8_blk_ptrs[r].add(64) as *const __m256i);
                let j1_hi = _mm256_loadu_si256(q8_blk_ptrs[r].add(96) as *const __m256i);
                let q8_lo = _mm512_inserti64x4(_mm512_castsi256_si512(j0_lo), j1_lo, 1);
                let q8_hi = _mm512_inserti64x4(_mm512_castsi256_si512(j0_hi), j1_hi, 1);

                // 512-bit dpbusd: lower 256 bits = j=0 dot, upper 256 bits = j=1 dot.
                let dot_lo = _mm512_dpbusd_epi32(zero512, q4_lo, q8_lo);
                let dot_hi = _mm512_dpbusd_epi32(zero512, q4_hi, q8_hi);

                let lo0 = _mm512_castsi512_si256(dot_lo);
                let lo1 = _mm512_extracti64x4_epi64(dot_lo, 1);
                let hi0 = _mm512_castsi512_si256(dot_hi);
                let hi1 = _mm512_extracti64x4_epi64(dot_hi, 1);

                sumi[r][w] =
                    _mm256_add_epi32(sumi[r][w], _mm256_mullo_epi32(lo0, _mm256_set1_epi32(sc0)));
                sumi[r][w] =
                    _mm256_add_epi32(sumi[r][w], _mm256_mullo_epi32(hi0, _mm256_set1_epi32(sc1)));
                sumi[r][w] =
                    _mm256_add_epi32(sumi[r][w], _mm256_mullo_epi32(lo1, _mm256_set1_epi32(sc2)));
                sumi[r][w] =
                    _mm256_add_epi32(sumi[r][w], _mm256_mullo_epi32(hi1, _mm256_set1_epi32(sc3)));
            }
        }

        // -- Sub-block pair 23 ----------------------------------------------
        // Q4K nibble bytes 64..127: sub-blocks j=2 (bytes 64-95) and j=3 (bytes 96-127).
        // Scales from utmp[w][1]: sc4=(b1&0xFF), sc5=(b1>>8), sc6=(b1>>16), sc7=(b1>>24).
        for w in 0..4usize {
            let q4_ptr = (*w_ptrs[w].add(i)).qs.as_ptr();
            let q4_512 = _mm512_loadu_si512(q4_ptr.add(64) as *const __m512i);
            let q4_lo = _mm512_and_si512(q4_512, mask_lo);
            let q4_hi = _mm512_and_si512(_mm512_srli_epi16(q4_512, 4), mask_lo);

            let b1 = utmp[w][1];
            let sc4 = (b1 & 0xFF) as i32;
            let sc5 = ((b1 >> 8) & 0xFF) as i32;
            let sc6 = ((b1 >> 16) & 0xFF) as i32;
            let sc7 = ((b1 >> 24) & 0xFF) as i32;

            for r in 0..4usize {
                let j2_lo = _mm256_loadu_si256(q8_blk_ptrs[r].add(128) as *const __m256i);
                let j2_hi = _mm256_loadu_si256(q8_blk_ptrs[r].add(160) as *const __m256i);
                let j3_lo = _mm256_loadu_si256(q8_blk_ptrs[r].add(192) as *const __m256i);
                let j3_hi = _mm256_loadu_si256(q8_blk_ptrs[r].add(224) as *const __m256i);
                let q8_lo = _mm512_inserti64x4(_mm512_castsi256_si512(j2_lo), j3_lo, 1);
                let q8_hi = _mm512_inserti64x4(_mm512_castsi256_si512(j2_hi), j3_hi, 1);

                let dot_lo = _mm512_dpbusd_epi32(zero512, q4_lo, q8_lo);
                let dot_hi = _mm512_dpbusd_epi32(zero512, q4_hi, q8_hi);

                let lo2 = _mm512_castsi512_si256(dot_lo);
                let lo3 = _mm512_extracti64x4_epi64(dot_lo, 1);
                let hi2 = _mm512_castsi512_si256(dot_hi);
                let hi3 = _mm512_extracti64x4_epi64(dot_hi, 1);

                sumi[r][w] =
                    _mm256_add_epi32(sumi[r][w], _mm256_mullo_epi32(lo2, _mm256_set1_epi32(sc4)));
                sumi[r][w] =
                    _mm256_add_epi32(sumi[r][w], _mm256_mullo_epi32(hi2, _mm256_set1_epi32(sc5)));
                sumi[r][w] =
                    _mm256_add_epi32(sumi[r][w], _mm256_mullo_epi32(lo3, _mm256_set1_epi32(sc6)));
                sumi[r][w] =
                    _mm256_add_epi32(sumi[r][w], _mm256_mullo_epi32(hi3, _mm256_set1_epi32(sc7)));
            }
        }

        // Accumulate sumi into float accumulators.
        for r in 0..4usize {
            for w in 0..4usize {
                acc[r][w] = _mm256_fmadd_ps(
                    _mm256_set1_ps(d_w[w] * d_y[r]),
                    _mm256_cvtepi32_ps(sumi[r][w]),
                    acc[r][w],
                );
            }
        }
    }

    let mut result = [[0.0f32; 4]; 4];
    for r in 0..4usize {
        for w in 0..4usize {
            result[r][w] = hsum_f32_8(acc[r][w]) - mins_total[r][w];
        }
    }
    result
}

/// Dispatch 4x4 block kernel: 4 activation rows x 4 weight rows = 16 outputs.
/// Uses AVX-512 4x4 kernel when available; falls back to two 4x2 calls.
/// Returns `results[r][w] = dot(a_r, w_w)` for r in 0..4, w in 0..4.
#[inline(always)]
#[allow(unreachable_code)]
pub fn vec_dot_q4k_q8k_dispatch_4x4(
    n: usize,
    w0: &[BlockQ4K],
    w1: &[BlockQ4K],
    w2: &[BlockQ4K],
    w3: &[BlockQ4K],
    a0: &[BlockQ8K],
    a1: &[BlockQ8K],
    a2: &[BlockQ8K],
    a3: &[BlockQ8K],
) -> [[f32; 4]; 4] {
    #[cfg(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vnni",
        target_feature = "avx512dq"
    ))]
    {
        return unsafe { vec_dot_q4k_q8k_avx512_4x4(n, w0, w1, w2, w3, a0, a1, a2, a3) };
    }
    // Fallback: two 4x2 calls (w0+w1, w2+w3).
    let r01 = vec_dot_q4k_q8k_dispatch_4x2(n, w0, w1, a0, a1, a2, a3);
    let r23 = vec_dot_q4k_q8k_dispatch_4x2(n, w2, w3, a0, a1, a2, a3);
    [
        [r01[0][0], r01[0][1], r23[0][0], r23[0][1]],
        [r01[1][0], r01[1][1], r23[1][0], r23[1][1]],
        [r01[2][0], r01[2][1], r23[2][0], r23[2][1]],
        [r01[3][0], r01[3][1], r23[3][0], r23[3][1]],
    ]
}

// -- Runtime dispatch -------------------------------------------------------

#[allow(unreachable_code)]
pub fn vec_dot_q4_0_q8_0_dispatch(n: usize, x: &[BlockQ4_0], y: &[BlockQ8_0]) -> f32 {
    #[cfg(all(target_feature = "avx2", target_feature = "fma"))]
    {
        return unsafe { vec_dot_q4_0_q8_0_avx2(n, x, y) };
    }
    super::vec_dot::vec_dot_q4_0_q8_0(n, x, y)
}

#[allow(unreachable_code)]
pub fn vec_dot_q8_0_q8_0_dispatch(n: usize, x: &[BlockQ8_0], y: &[BlockQ8_0]) -> f32 {
    #[cfg(all(target_feature = "avx2", target_feature = "fma"))]
    {
        return unsafe { vec_dot_q8_0_q8_0_avx2(n, x, y) };
    }
    super::vec_dot::vec_dot_q8_0_q8_0(n, x, y)
}

// -- VerifiedEquivalent: the Tier-B AVX2 rows (wave-1 step 5) ------------------
//
// The scalar registry dots (vec_dot.rs ScalarVecDotRegistry) are Tier A:
// bit-exact vs ggml's own scalar generics on every C-vector (ulps=0,
// single-block and multi-block), with Kani no-panic harnesses
// (vec_dot_q4_0_q8_0_no_panic / vec_dot_q8_0_q8_0_no_panic) and Verus
// coverage. These rows are the SIMD arms ABOVE that tier: same integer
// sub-computation (the i32 madd over the quantized payloads is exact on
// both sides), different f32 accumulation -- the AVX2 kernels keep EIGHT
// per-lane f32 chains (fmadd per block, one horizontal sum at the end),
// the scalar accumulates one sumf sequentially. That reassociation class
// is REAL and pinned by constructed counterexamples
// (avx2_q4_0_lane_reassociation_counterexample /
// avx2_q8_0_lane_reassociation_counterexample in the tests below: a
// two-block input where the scalar sees the block-level cancellation
// early and the lanes carry the cancelled magnitudes to the end --
// scalar 1.0 vs AVX2 0.0, same bits in, different bits out).
//
// The bound below is therefore NOT a worst-case guarantee (under
// adversarial cancellation the relative difference is unbounded -- the
// counterexample shows 100%); it is the measured REGRESSION BAND on
// representative data (seeded random valid blocks, real-quantizer
// activations), two-plus orders above the measured worst case
// (<= 3.1e-7 at 1-64 blocks, kernel-verify
// vec_dot_avx2_fast_paths_vs_scalar_registry; decode/prefill-scale
// extension in vec_dot_avx2_decode_prefill_scale_vs_scalar_registry).
// Kani cannot see SIMD bodies (the step-5 route decision: the proofs
// ride the scalar twins; the fn bodies are untouched).

/// Tier-B marker for `vec_dot_q4_0_q8_0_avx2` (the live x86 production arm
/// for Q4_0 dots, runtime-dispatched by mul_mat::vec_dot_best).
#[cfg(target_arch = "x86_64")]
pub struct Avx2VecDotQ4_0Q8_0;

/// Tier-B marker for `vec_dot_q8_0_q8_0_avx2` (the live x86 production arm
/// for Q8_0 dots).
#[cfg(target_arch = "x86_64")]
pub struct Avx2VecDotQ8_0Q8_0;

#[cfg(target_arch = "x86_64")]
impl crate::VerifiedEquivalent<super::vec_dot::ScalarVecDotRegistry> for Avx2VecDotQ4_0Q8_0 {
    /// Regression band (two-plus orders above the measured <= 3.1e-7 random-
    /// data band), NOT a worst-case tolerance -- see the module comment.
    fn max_relative_error() -> f64 {
        1e-4
    }
    fn proof_name() -> &'static str {
        "dual:kernel-verify vec_dot_avx2_fast_paths_vs_scalar_registry + \
         dual:kernel-verify vec_dot_avx2_decode_prefill_scale_vs_scalar_registry + \
         counterexample:kernels ggml::vec_dot_avx2 avx2_q4_0_lane_reassociation_counterexample"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }
}

#[cfg(target_arch = "x86_64")]
impl crate::VerifiedEquivalent<super::vec_dot::ScalarVecDotRegistry> for Avx2VecDotQ8_0Q8_0 {
    /// Regression band (two-plus orders above the measured <= 3.1e-7 random-
    /// data band), NOT a worst-case tolerance -- see the module comment.
    fn max_relative_error() -> f64 {
        1e-4
    }
    fn proof_name() -> &'static str {
        "dual:kernel-verify vec_dot_avx2_fast_paths_vs_scalar_registry + \
         dual:kernel-verify vec_dot_avx2_decode_prefill_scale_vs_scalar_registry + \
         counterexample:kernels ggml::vec_dot_avx2 avx2_q8_0_lane_reassociation_counterexample"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }
}

// The IQ decode-leg rows (2026-12-10, docs/iq-tiled-design.md's parallel
// decode leg): the two LUT-format AVX2 dots, live via
// mul_mat::vec_dot_best's runtime avx2+fma-detected arms (the decoded
// per-row path: the tiled driver owns IQ4_XS at m >= 8, decode is
// tg-bound; IQ4_NL never tiles). Integer stages are exact on both sides
// (the mul_add_epi8 pair bound 2*127*128 = 32512 < 2^15 -- no i16
// saturation), so the class is the f32 FOLD: both AVX2 bodies keep eight
// per-lane f32 chains (per-32[-pair] i32 partials, fmadd per block; the
// iq4_nl body additionally splits even/odd blocks into two accumulators);
// the scalar registry folds per 32-element group sequentially (iq4_xs per
// SUB-BLOCK with a pre-rounded d*(ls-32) scale product, the AVX2 body
// keeps ls integer-exact and folds once per 256-block). Both classes are
// PINNED bitwise by the constructed counterexamples below (scalar 1.0 vs
// AVX2 0.0 on identical bits) and EXTRA-pinned against ggml's own AVX2
// fold by the C arch-arm crossval (ggml_crossval_iq4_avx2_fold -- the
// translation is the same fold tree term for term). NEON twins are the
// recorded IQ-5 follow-up (the aarch64 legs ride the GB10 windows).

/// Tier-B marker for `vec_dot_iq4_nl_q8_0_avx2` (the live x86 production
/// arm for IQ4_NL dots).
#[cfg(target_arch = "x86_64")]
pub struct Avx2VecDotIQ4NLQ8_0;

#[cfg(target_arch = "x86_64")]
impl crate::VerifiedEquivalent<super::vec_dot::ScalarVecDotRegistry> for Avx2VecDotIQ4NLQ8_0 {
    /// Regression band (two-plus orders above the measured random-data
    /// band, kernel-verify vec_dot_iq4_avx2dots_vs_scalar_registry), NOT a
    /// worst-case tolerance -- see the module comment above.
    fn max_relative_error() -> f64 {
        1e-4
    }
    fn proof_name() -> &'static str {
        "dual:kernel-verify vec_dot_iq4_avx2dots_vs_scalar_registry + \
         counterexample:kernels ggml::vec_dot_avx2 avx2_iq4_nl_lane_reassociation_counterexample + \
         crossval:ggml_crossval_iq4_avx2_fold + \
         bisect-child:kernels ggml::mul_mat iq4_bisect_child"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }
}

/// Tier-B marker for `vec_dot_iq4_xs_q8_k_avx2` (the live x86 production
/// arm for IQ4_XS decode dots).
#[cfg(target_arch = "x86_64")]
pub struct Avx2VecDotIQ4XSQ8K;

#[cfg(target_arch = "x86_64")]
impl crate::VerifiedEquivalent<super::vec_dot::ScalarVecDotRegistry> for Avx2VecDotIQ4XSQ8K {
    /// Regression band (two-plus orders above the measured random-data
    /// band, kernel-verify vec_dot_iq4_avx2dots_vs_scalar_registry), NOT a
    /// worst-case tolerance -- see the module comment above.
    fn max_relative_error() -> f64 {
        1e-4
    }
    fn proof_name() -> &'static str {
        "dual:kernel-verify vec_dot_iq4_avx2dots_vs_scalar_registry + \
         counterexample:kernels ggml::vec_dot_avx2 avx2_iq4_xs_subblock_fold_counterexample + \
         crossval:ggml_crossval_iq4_avx2_fold + \
         bisect-child:kernels ggml::mul_mat iq4_bisect_child"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }
}

/// Tier-B marker for `vec_dot_q6_k_q8_k_avx2` (an x86 production arm for
/// Q6_K dots -- BUT reachability is seam-specific, wave-1 step-7 finding:
/// it is reached ONLY by mul_mat::vec_dot_best's runtime-detected Q6K arm
/// on any AVX2+FMA host; the vnni-probed `vec_dot_q6_k_q8_k_dispatch`
/// prefers the `avxvnni` variant whenever the HOST has avx-vnni (any
/// x86_64 build -- a target-cpu=native Lunar Lake host among them), so
/// the kernel_table TY_Q6K slot routes `*_vnni`, NOT this fn; see
/// VnniVecDotQ6_KQ8_K below). Same deal as the Q4_0/Q8_0 rows
/// above: exact integer stage, DIFFERENT f32 lane assignment than both
/// the scalar twin (lane l takes elements {16g+l, 16g+8+l}) and the
/// quants_llama Q6_K translation (sumi lane k takes elements
/// {32m+4k..32m+4k+3}) -- this body's sumi lane k takes elements
/// {16g+2k, 16g+2k+1}. Pinned bitwise by the constructed counterexample
/// below (scalar 1.0 vs AVX2 0.0 on identical bits).
#[allow(non_camel_case_types)]
#[cfg(target_arch = "x86_64")]
pub struct Avx2VecDotQ6_KQ8_K;

#[cfg(target_arch = "x86_64")]
impl crate::VerifiedEquivalent<super::vec_dot::ScalarVecDotRegistry> for Avx2VecDotQ6_KQ8_K {
    /// Regression band (two-plus orders above the measured random-data
    /// band, kernel-verify vec_dot_q6_k_avx2_vs_scalar_registry), NOT a
    /// worst-case tolerance -- see the module comment above.
    fn max_relative_error() -> f64 {
        1e-4
    }
    fn proof_name() -> &'static str {
        "dual:kernel-verify vec_dot_avx2_fast_paths_vs_scalar_registry + \
         dual:kernel-verify vec_dot_q6_k_avx2_vs_scalar_registry + \
         counterexample:kernels ggml::vec_dot_avx2 avx2_q6_k_lane_reassociation_counterexample"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }
}

/// Tier-B marker for `vec_dot_q6_k_q8_k_vnni` (and its two-output
/// `vec_dot_q6_k_q8_k_vnni_pair` sibling -- bit-identical per output to
/// the single by test): the dispatch-preferred Q6_K dot on every host
/// the runtime avxvnni probe accepts (any x86_64 build; a
/// target-cpu=native Lunar Lake host among them), reached via the
/// kernel_table TY_Q6K slot ->
/// quantized::q6k_preq_range_q8k -> vec_dot_q6_k_q8_k_dispatch _
/// `TEMPURA_NO_AVX2_Q6K=1` bisects that seam to the scalar twin). The
/// f32 structure is the INVERSE of the other two AVX2 bodies: a fully
/// SEQUENTIAL per-block chain (`sum += d * sumi`) -- like ggml's scalar
/// -- while the Tier-A registry twin keeps eight per-lane sums[l]
/// chains; the class is the scalar twin's lane grouping, pinned bitwise
/// INVERTED (scalar 0.0 vs vnni 1.0) by the constructed counterexample
/// below. The avx-512 dp-busd arms are outside this row (compile-time
/// avx512* feature builds; not reachable on the development hosts).
#[allow(non_camel_case_types)]
#[cfg(any(target_feature = "avxvnni", target_feature = "avx512vnni"))]
pub struct VnniVecDotQ6_KQ8_K;

#[cfg(any(target_feature = "avxvnni", target_feature = "avx512vnni"))]
impl crate::VerifiedEquivalent<super::vec_dot::ScalarVecDotRegistry> for VnniVecDotQ6_KQ8_K {
    /// Regression band (two-plus orders above the measured random-data
    /// band, kernel-verify vec_dot_dispatch_vs_scalar_registry +
    /// vec_dot_q6_k_avx2_vs_scalar_registry), NOT a worst-case tolerance
    /// -- the reassociation class makes the relative difference unbounded
    /// under adversarial cancellation and the counterexample is the proof.
    fn max_relative_error() -> f64 {
        1e-4
    }
    fn proof_name() -> &'static str {
        "dual:kernel-verify vec_dot_dispatch_vs_scalar_registry + \
         dual:kernel-verify vec_dot_q6_k_avx2_vs_scalar_registry + \
         counterexample:kernels ggml::vec_dot_avx2 vnni_q6_k_single_chain_reassociation_counterexample"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }
}

/// Tier-B marker for `vec_dot_q4_k_q8_k_avx2` (wave-1 step 8). Q4_K is a
/// min-offset encoding (no -8 nibble offset): the integer stage is
/// exact and matches the scalar twin's, and this body's f32 structure
/// is BIT-IDENTICAL to the quants_llama translation
/// `ggml_vec_dot_q4_k_q8_k` (same sumi lane-to-element assignment --
/// lane m takes the four consecutive elements {4m..4m+3} of each
/// 32-element window -- same maddubs/madd integer content, same
/// per-block fmadd epilogue, same separate 4-lane acc_m mins chain;
/// pinned by the identity tests below). Reachability is seam-specific:
/// vec_dot_best's runtime-detected Q4K arm on any AVX2+FMA host, while
/// the vnni-probed dispatch prefers vnni (see VnniVecDotQ4_KQ8_K) on
/// avx-vnni hosts. TWO f32 grouping classes vs the scalar twin (both
/// shared with the translation): the main-term lane assignment (scalar
/// aux32[l] takes {l, l+8, l+16, l+24}; pinned scalar 1.0 vs AVX2 0.0)
/// and the separate mins accumulator vs the scalar's interleaved
/// sequential sumf (pinned scalar -4.0 vs AVX2 -2.0).
#[allow(non_camel_case_types)]
#[cfg(target_arch = "x86_64")]
pub struct Avx2VecDotQ4_KQ8_K;

#[cfg(target_arch = "x86_64")]
impl crate::VerifiedEquivalent<super::vec_dot::ScalarVecDotRegistry> for Avx2VecDotQ4_KQ8_K {
    /// Regression band (two-plus orders above the measured random-data
    /// band, kernel-verify vec_dot_q4_k_avx2_vs_scalar_registry), NOT a
    /// worst-case tolerance -- the two grouping classes make the
    /// relative difference unbounded under adversarial cancellation
    /// and the counterexamples are the proof.
    fn max_relative_error() -> f64 {
        1e-4
    }
    fn proof_name() -> &'static str {
        "dual:kernel-verify vec_dot_q4_k_avx2_vs_scalar_registry + \
         counterexample:kernels ggml::vec_dot_avx2 avx2_q4_k_lane_reassociation_counterexample + \
         avx2_q4_k_mins_chain_counterexample"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }
}

/// Tier-B marker for `vec_dot_q4_k_q8_k_vnni` (plus its pair and 4x2
/// siblings -- bit-identical per output to the single by test): the
/// dispatch-preferred Q4_K dot on every host the runtime avxvnni probe
/// accepts (the
/// kernel_table TY_Q4K slot via quantized::q4k_preq_range_q8k, the
/// Q4kMnBlockJob/Q4kMnTiledJob batch arms, the q4k_prefill_gemm_range
/// dispatch arms; `TEMPURA_NO_AVX2_Q4K=1` bisects the table seam to
/// the scalar twin). The MAIN term shares the translation/twin lane
/// grouping exactly (dpbusd lane m = elements {4m..4m+3}, mullo-by-
/// scale vs madd = identical exact i32), so it shares the lane
/// counterexample (scalar 1.0 vs vnni 0.0). The MINS epilogue is the
/// third distinct grouping: a fully SEQUENTIAL scalar mins_total chain
/// (`mins_total += dmin * hsum`) with ONE final subtract, vs the
/// scalar twin's interleaved sumf and the twin's 4-lane acc_m --
/// pinned by the mins-chain counterexample (scalar -4.0 vs vnni -2.0)
/// and separated from the twin's acc_m structure by the mins
/// sub-class counterexample (twin 0.0 vs vnni -4.0-class). The
/// avx512/avx512_4x4 arms are outside this row (compile-time
/// avx512* feature builds; unreachable on the development hosts).
#[allow(non_camel_case_types)]
#[cfg(any(target_feature = "avxvnni", target_feature = "avx512vnni"))]
pub struct VnniVecDotQ4_KQ8_K;

#[cfg(any(target_feature = "avxvnni", target_feature = "avx512vnni"))]
impl crate::VerifiedEquivalent<super::vec_dot::ScalarVecDotRegistry> for VnniVecDotQ4_KQ8_K {
    /// Regression band (two-plus orders above the measured random-data
    /// band, kernel-verify vec_dot_dispatch_vs_scalar_registry +
    /// vec_dot_q4_k_avx2_vs_scalar_registry), NOT a worst-case tolerance
    /// -- the reassociation classes make the relative difference
    /// unbounded under adversarial cancellation and the counterexamples
    /// are the proof.
    fn max_relative_error() -> f64 {
        1e-4
    }
    fn proof_name() -> &'static str {
        "dual:kernel-verify vec_dot_dispatch_vs_scalar_registry + \
         dual:kernel-verify vec_dot_q4_k_avx2_vs_scalar_registry + \
         counterexample:kernels ggml::vec_dot_avx2 avx2_q4_k_lane_reassociation_counterexample + \
         avx2_q4_k_mins_chain_counterexample + vnni_q4_k_mins_subclass_counterexample"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }
}

/// Tier-B marker for `vec_dot_q4_k_q8_k_avx512` (2026-12-10i: the
/// fishtank measurements consumed as data; the arm exists only on
/// compile-time avx512f/bw/vnni/dq builds -- the cfg set the dispatch
/// requires). A DISTINCT f32 fold, a FOURTH class next to the scalar /
/// twin-translation / vnni groupings: per-block sumi fmadd'd into TWO
/// PARITY-SPLIT accumulators over the 2-way-unrolled block loop, one
/// horizontal hsum epilogue; the MINS epilogue is the vnni class
/// (sequential chain, one final subtract -- the parity split touches
/// only the MAIN accumulators). BOTH-DIRECTION pins
/// (avx512_q4_k_parity_class_pins): the parity split keeps a
/// zero-weight block's epsilon OUT of the k-magnitude accumulator
/// (scalar 1.0 / every other SIMD arm 0.0 / avx512 1.0 -- same VALUE
/// as scalar by a DIFFERENT mechanism, CE-1/CE-2) and, inverted, the
/// iteration order that puts the epsilon INSIDE the +K accumulator
/// (scalar 1.0 / twin+translation+vnni 1.0 / avx512 0.0, CE-3). The
/// mins interplay pins (avx512_q4_k_mins_interplay_pins) place it in
/// the vnni column on the CE-4/5/6 inputs. MIXED-DISPATCH
/// REACHABILITY (the entry's doc section): on an avx512 host the
/// single-row dispatch runs THIS 512-bit EVEX kernel while the pair/
/// 4x2 batch dispatches keep the VEX-vnni bodies -- and the
/// dispatch's runtime avxvnni probe is DEAD CODE under the avx512 cfg
/// (the cfg arms are mutually exclusive). The avx512_4x4 sibling has
/// its OWN row below.
#[allow(non_camel_case_types)]
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni",
    target_feature = "avx512dq"
))]
pub struct Avx512VecDotQ4_KQ8_K;

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni",
    target_feature = "avx512dq"
))]
impl crate::VerifiedEquivalent<super::vec_dot::ScalarVecDotRegistry> for Avx512VecDotQ4_KQ8_K {
    /// Regression band (the step-5..8 SIMD-row discipline), NOT a
    /// worst-case tolerance -- the parity-split reassociation makes the
    /// relative difference unbounded under adversarial cancellation and
    /// the CE-1/2/3 pins are the proof. Honest-bound numbers (fishtank
    /// probe): the canonical kernel-verify pair (weight seed 0xC0FFEE /
    /// act seed 0xBADF00D, real quantize_row_q8_k activations) measured
    /// <= 3.07e-7 at EVERY k in {256,1024,4096,16384}; the wider
    /// 512-random-trial sweep hit 4.83e-4 at k=16384 on a
    /// low-denominator near-cancellation draw -- the registry caveat,
    /// not a band revision.
    fn max_relative_error() -> f64 {
        1e-4
    }
    fn proof_name() -> &'static str {
        "bitpin:kernels ggml::vec_dot_avx2 avx512_q4_k_parity_class_pins + \
         avx512_q4_k_mins_interplay_pins (executed on avx512 hardware) + \
         probe-band:canonical kernel-verify pair, fishtank, <=3.07e-7 at every k"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }
}

/// Tier-B marker for `vec_dot_q4k_q8k_avx512_4x4` (2026-12-10i): the
/// 4-activation-row x 4-weight-row EVEX micro-tile. The VNNI class --
/// BIT-IDENTICAL per output to the vnni single (fishtank probe: 0/2048
/// bit flips at k={256,4096}; the pins assert all 16 padded-row
/// outputs == the per-pair vnni bits on every CE-1..6 input; the 4x2
/// VEX-vnni tile and the pair body are the same class by their own
/// identity tests). Reachable via vec_dot_q4k_q8k_dispatch_4x4's
/// compile-time avx512 arm. A DISTINCT row from the single above: the
/// single's parity-split fold claims nothing about the micro-tile's
/// per-output chains, and vice versa.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni",
    target_feature = "avx512dq"
))]
pub struct Avx512VecDotQ4kQ8k4x4;

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni",
    target_feature = "avx512dq"
))]
impl crate::VerifiedEquivalent<super::vec_dot::ScalarVecDotRegistry> for Avx512VecDotQ4kQ8k4x4 {
    /// Regression band with headroom -- the measured class is
    /// BIT-IDENTITY to the vnni single per output (0/2048 flips), which
    /// itself carries the 1e-4 band vs the scalar registry; non-zero per
    /// the standing SIMD-row discipline (the pins carry the stronger
    /// claim).
    fn max_relative_error() -> f64 {
        1e-4
    }
    fn proof_name() -> &'static str {
        "bitpin:kernels ggml::vec_dot_avx2 avx512_q4_k_{parity_class,min}_pins \
         (4x4 all16 == vnni per-pair bits on every CE) + \
         probe:0/2048 bit flips at k={256,4096}, fishtank"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }
}

#[allow(unreachable_code)]
#[inline(always)]
pub fn vec_dot_q4_k_q8_k_dispatch(n: usize, x: &[BlockQ4K], y: &[BlockQ8K]) -> f32 {
    // Wave-1 idiomatic displacement arm (docs/status 2026-12-09b): the
    // provable, portable twin of the generic scalar oracle. Opt-in for
    // A/B measurement; bit-exact vs the generic, NOT vs the SIMD arms.
    if std::env::var_os("TEMPURA_IDIOMATIC_VEC_DOT").is_some() {
        return crate::idiomatic::vec_dot_q4_k_q8_k(n, x, y);
    }
    #[cfg(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vnni",
        target_feature = "avx512dq"
    ))]
    {
        return unsafe { vec_dot_q4_k_q8_k_avx512(n, x, y) };
    }
    #[cfg(all(
        not(all(
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vnni",
            target_feature = "avx512dq"
        )),
        target_arch = "x86_64",
        all(target_feature = "avx2", target_feature = "fma")
    ))]
    {
        // The vnni-vs-avx2 sub-choice is the runtime avxvnni probe (see
        // avxvnni_detected) -- a vnni-feature build carried to a
        // probe-false host falls to the avx2 arm instead of faulting.
        if avxvnni_detected() {
            return unsafe { vec_dot_q4_k_q8_k_vnni(n, x, y) };
        }
        return unsafe { vec_dot_q4_k_q8_k_avx2(n, x, y) };
    }
    super::vec_dot::vec_dot_q4_k_q8_k(n, x, y)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
#[inline]
pub unsafe fn vec_dot_q6_k_q8_k_vnni(n: usize, x: &[BlockQ6K], y: &[BlockQ8K]) -> f32 {
    let nb = n / 256;
    let mut sum = 0.0f32;

    // AVX2 masks for vectorized 6-bit dequant.
    let mask_lo4 = _mm256_set1_epi8(0x0F);
    let mask_hi2 = _mm256_set1_epi8(0x03);
    let bias = _mm256_set1_epi8(-32i8);

    let x_ptr = x.as_ptr();
    let y_ptr = y.as_ptr();

    for i in 0..nb {
        // Safety: nb = n/256, x.len() == nb, y.len() == nb
        let xi = &*x_ptr.add(i);
        let yi = &*y_ptr.add(i);
        let d = f16_to_f32(xi.d) * yi.d;
        let ql = xi.ql.as_ptr();
        let qh = xi.qh.as_ptr();
        let sc = xi.scales.as_ptr();
        let q8 = yi.qs.as_ptr();

        // Vectorized 6-bit dequant -> 8 AVX2 registers of 32 i8 each.
        // Each half: ql[ql_off..ql_off+64] + qh[qh_off..qh_off+32] -> a[a_base..a_base+4].
        // srli_epi16/slli_epi16 operate on 16-bit lanes; mask_hi2 (0x03) removes
        // inter-byte spillover from the right shifts before the left shift.
        let mut a = [_mm256_setzero_si256(); 8];
        for half in 0..2usize {
            let ql_off = half * 64;
            let qh_off = half * 32;
            let a_base = half * 4;

            let qll = _mm256_loadu_si256(ql.add(ql_off) as *const __m256i);
            let qlh = _mm256_loadu_si256(ql.add(ql_off + 32) as *const __m256i);
            let qhv = _mm256_loadu_si256(qh.add(qh_off) as *const __m256i);

            let h0 = _mm256_slli_epi16(_mm256_and_si256(qhv, mask_hi2), 4);
            let h1 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), mask_hi2), 4);
            let h2 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), mask_hi2), 4);
            let h3 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), mask_hi2), 4);

            a[a_base] = _mm256_add_epi8(_mm256_or_si256(_mm256_and_si256(qll, mask_lo4), h0), bias);
            a[a_base + 1] =
                _mm256_add_epi8(_mm256_or_si256(_mm256_and_si256(qlh, mask_lo4), h1), bias);
            a[a_base + 2] = _mm256_add_epi8(
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qll, 4), mask_lo4), h2),
                bias,
            );
            a[a_base + 3] = _mm256_add_epi8(
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qlh, 4), mask_lo4), h3),
                bias,
            );
        }

        // 8-iteration full 256-bit VNNI: each pass covers 32 elements (2 scale groups of 16).
        // Lower 128 bits of dot -> group j*2, upper 128 bits -> group j*2+1.
        let mut sumi = 0i32;
        for j in 0..8usize {
            let sc0 = *sc.add(j * 2) as i32;
            let sc1 = *sc.add(j * 2 + 1) as i32;
            let ax = a[j];
            let q8v = _mm256_loadu_si256(q8.add(j * 32) as *const __m256i);

            let abs_ax = _mm256_sign_epi8(ax, ax);
            let signed_q8 = _mm256_sign_epi8(q8v, ax);
            let dot = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), abs_ax, signed_q8);

            sumi += hsum_i32_4(_mm256_castsi256_si128(dot)) * sc0
                + hsum_i32_4(_mm256_extracti128_si256(dot, 1)) * sc1;
        }

        sum += d * sumi as f32;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
#[inline]
pub unsafe fn vec_dot_q6_k_q8_k_vnni_pair(
    n: usize,
    x0: &[BlockQ6K],
    x1: &[BlockQ6K],
    y: &[BlockQ8K],
) -> (f32, f32) {
    let nb = n / 256;
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;

    let mask_lo4 = _mm256_set1_epi8(0x0F);
    let mask_hi2 = _mm256_set1_epi8(0x03);
    let bias = _mm256_set1_epi8(-32i8);

    let x0_ptr = x0.as_ptr();
    let x1_ptr = x1.as_ptr();
    let y_ptr = y.as_ptr();

    for i in 0..nb {
        // Safety: nb = n/256, all slices have len == nb
        let xi0 = &*x0_ptr.add(i);
        let xi1 = &*x1_ptr.add(i);
        let yi = &*y_ptr.add(i);

        let d0 = f16_to_f32(xi0.d) * yi.d;
        let d1 = f16_to_f32(xi1.d) * yi.d;
        let q8 = yi.qs.as_ptr();

        // Dequant both Q6K rows independently; Q8K loads are shared in the dot loop.
        let mut a0 = [_mm256_setzero_si256(); 8];
        let mut a1 = [_mm256_setzero_si256(); 8];

        for half in 0..2usize {
            let ql_off = half * 64;
            let qh_off = half * 32;
            let a_base = half * 4;

            {
                let qll = _mm256_loadu_si256(xi0.ql.as_ptr().add(ql_off) as *const __m256i);
                let qlh = _mm256_loadu_si256(xi0.ql.as_ptr().add(ql_off + 32) as *const __m256i);
                let qhv = _mm256_loadu_si256(xi0.qh.as_ptr().add(qh_off) as *const __m256i);

                let h0 = _mm256_slli_epi16(_mm256_and_si256(qhv, mask_hi2), 4);
                let h1 =
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), mask_hi2), 4);
                let h2 =
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), mask_hi2), 4);
                let h3 =
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), mask_hi2), 4);

                a0[a_base] =
                    _mm256_add_epi8(_mm256_or_si256(_mm256_and_si256(qll, mask_lo4), h0), bias);
                a0[a_base + 1] =
                    _mm256_add_epi8(_mm256_or_si256(_mm256_and_si256(qlh, mask_lo4), h1), bias);
                a0[a_base + 2] = _mm256_add_epi8(
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qll, 4), mask_lo4), h2),
                    bias,
                );
                a0[a_base + 3] = _mm256_add_epi8(
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qlh, 4), mask_lo4), h3),
                    bias,
                );
            }
            {
                let qll = _mm256_loadu_si256(xi1.ql.as_ptr().add(ql_off) as *const __m256i);
                let qlh = _mm256_loadu_si256(xi1.ql.as_ptr().add(ql_off + 32) as *const __m256i);
                let qhv = _mm256_loadu_si256(xi1.qh.as_ptr().add(qh_off) as *const __m256i);

                let h0 = _mm256_slli_epi16(_mm256_and_si256(qhv, mask_hi2), 4);
                let h1 =
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), mask_hi2), 4);
                let h2 =
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), mask_hi2), 4);
                let h3 =
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), mask_hi2), 4);

                a1[a_base] =
                    _mm256_add_epi8(_mm256_or_si256(_mm256_and_si256(qll, mask_lo4), h0), bias);
                a1[a_base + 1] =
                    _mm256_add_epi8(_mm256_or_si256(_mm256_and_si256(qlh, mask_lo4), h1), bias);
                a1[a_base + 2] = _mm256_add_epi8(
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qll, 4), mask_lo4), h2),
                    bias,
                );
                a1[a_base + 3] = _mm256_add_epi8(
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qlh, 4), mask_lo4), h3),
                    bias,
                );
            }
        }

        let sc0 = xi0.scales.as_ptr();
        let sc1 = xi1.scales.as_ptr();
        let mut sumi0 = 0i32;
        let mut sumi1 = 0i32;

        for j in 0..8usize {
            let sc0_lo = *sc0.add(j * 2) as i32;
            let sc0_hi = *sc0.add(j * 2 + 1) as i32;
            let sc1_lo = *sc1.add(j * 2) as i32;
            let sc1_hi = *sc1.add(j * 2 + 1) as i32;

            // Load Q8K once per j-pair, shared across both weight rows.
            let q8v = _mm256_loadu_si256(q8.add(j * 32) as *const __m256i);

            let abs0 = _mm256_sign_epi8(a0[j], a0[j]);
            let sq0 = _mm256_sign_epi8(q8v, a0[j]);
            let dot0 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), abs0, sq0);

            let abs1 = _mm256_sign_epi8(a1[j], a1[j]);
            let sq1 = _mm256_sign_epi8(q8v, a1[j]);
            let dot1 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), abs1, sq1);

            sumi0 += hsum_i32_4(_mm256_castsi256_si128(dot0)) * sc0_lo
                + hsum_i32_4(_mm256_extracti128_si256(dot0, 1)) * sc0_hi;
            sumi1 += hsum_i32_4(_mm256_castsi256_si128(dot1)) * sc1_lo
                + hsum_i32_4(_mm256_extracti128_si256(dot1, 1)) * sc1_hi;
        }

        sum0 += d0 * sumi0 as f32;
        sum1 += d1 * sumi1 as f32;
    }

    (sum0, sum1)
}

#[inline(always)]
#[allow(unreachable_code)]
pub fn vec_dot_q6_k_q8_k_dispatch(n: usize, x: &[BlockQ6K], y: &[BlockQ8K]) -> f32 {
    #[cfg(all(
        target_arch = "x86_64",
        all(target_feature = "avx2", target_feature = "fma")
    ))]
    {
        // The vnni-vs-avx2 sub-choice is the runtime avxvnni probe (see
        // avxvnni_detected) -- not the compile-time vnni feature.
        if avxvnni_detected() {
            return unsafe { vec_dot_q6_k_q8_k_vnni(n, x, y) };
        }
        return unsafe { vec_dot_q6_k_q8_k_avx2(n, x, y) };
    }
    super::vec_dot::vec_dot_q6_k_q8_k(n, x, y)
}

#[inline(always)]
#[allow(unreachable_code)]
pub fn vec_dot_q6_k_q8_k_dispatch_pair(
    n: usize,
    x0: &[BlockQ6K],
    x1: &[BlockQ6K],
    y: &[BlockQ8K],
) -> (f32, f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if avxvnni_detected() {
            return unsafe { vec_dot_q6_k_q8_k_vnni_pair(n, x0, x1, y) };
        }
    }
    (
        vec_dot_q6_k_q8_k_dispatch(n, x0, y),
        vec_dot_q6_k_q8_k_dispatch(n, x1, y),
    )
}

// -- IQ4_NL / IQ4_XS decode dots (the IQ decode leg, 2026-12-10) --------------
//
// Direct translations of ggml's own AVX2 arms (arch/x86/quants.c at the
// 279ba5e9 pin): ggml_vec_dot_iq4_nl_q8_0 `#if defined __AVX2__` and
// ggml_vec_dot_iq4_xs_q8_K `#if defined __AVX2__` -- the kvalues-shuffle +
// packed-dequant chains. The kept quants_llama_avx.rs holds the plain-AVX
// (128-bit split) arms as the never-wired reference; these are the
// production 256-bit arms for the DECODE path (mul_mat::vec_dot_best --
// the tiled driver owns IQ4_XS prefill at m >= 8, decode is tg-bound and
// needs no panels per docs/iq-tiled-design.md's decode-leg section).
//
// Integer stage is EXACT: mul_add_epi8 = maddubs(|x|, sign(y,x)) with
// KVALUES_IQ4NL's range |v| <= 127 bounds the i16 pairs at
// 2*127*128 = 32512 < 2^15 (no saturation), and the madd widening is
// exact -- so like every admitted vec_dot family the class is the f32
// FOLD only: the AVX2 arms keep eight per-lane f32 chains (fmadd per
// block[s]) with one horizontal sum at the end, the scalar registry
// accumulates one sumf sequentially per 32[-pair] fold.

#[inline(always)]
#[cfg(target_arch = "x86_64")]
unsafe fn mul_add_epi8(x: __m256i, y: __m256i) -> __m256i {
    // quants.c:69: this exact helper body. abs(x) fits u8 (kvalues range),
    // sign(y, x) keeps i8, and the pair bound above stays unsaturated.
    _mm256_maddubs_epi16(_mm256_sign_epi8(x, x), _mm256_sign_epi8(y, x))
}

// ggml_vec_dot_iq4_nl_q8_0, quants.c:4071-4098 (AVX2 section) at the pin.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn vec_dot_iq4_nl_q8_0_avx2(n: usize, x: &[BlockIQ4NL], y: &[BlockQ8_0]) -> f32 {
    use super::iq_tables::KVALUES_IQ4NL;
    let nb = n / 32;
    let mut ib = 0usize;
    let mut sumf;
    let values128 = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
    let m4b = _mm_set1_epi8(0x0f);
    let mone = _mm256_set1_epi16(1);

    let mut accum1 = _mm256_setzero_ps();
    let mut accum2 = _mm256_setzero_ps();
    while ib + 1 < nb {
        let q4bits_1 = _mm_loadu_si128(x[ib].qs.as_ptr() as *const __m128i);
        let q4bits_2 = _mm_loadu_si128(x[ib + 1].qs.as_ptr() as *const __m128i);
        let q8b_1 = _mm256_loadu_si256(y[ib].qs.as_ptr() as *const __m256i);
        let q8b_2 = _mm256_loadu_si256(y[ib + 1].qs.as_ptr() as *const __m256i);
        let q4b_1 = _mm256_set_m128i(
            _mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_1, 4), m4b)),
            _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_1, m4b)),
        );
        let q4b_2 = _mm256_set_m128i(
            _mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_2, 4), m4b)),
            _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_2, m4b)),
        );
        let p16_1 = mul_add_epi8(q4b_1, q8b_1);
        let p16_2 = mul_add_epi8(q4b_2, q8b_2);
        let p_1 = _mm256_madd_epi16(p16_1, mone);
        let p_2 = _mm256_madd_epi16(p16_2, mone);
        accum1 = _mm256_fmadd_ps(
            _mm256_set1_ps(f16_to_f32(y[ib].d) * f16_to_f32(x[ib].d)),
            _mm256_cvtepi32_ps(p_1),
            accum1,
        );
        accum2 = _mm256_fmadd_ps(
            _mm256_set1_ps(f16_to_f32(y[ib + 1].d) * f16_to_f32(x[ib + 1].d)),
            _mm256_cvtepi32_ps(p_2),
            accum2,
        );
        ib += 2;
    }
    sumf = hsum_f32_8(_mm256_add_ps(accum1, accum2));

    // Upstream's scalar tail loop (the shared #endif block): the odd block.
    while ib < nb {
        let d = f16_to_f32(y[ib].d) * f16_to_f32(x[ib].d);
        let mut sumi1 = 0i32;
        let mut sumi2 = 0i32;
        for j in 0..16 {
            sumi1 += y[ib].qs[j] as i32 * KVALUES_IQ4NL[(x[ib].qs[j] & 0xf) as usize] as i32;
            sumi2 += y[ib].qs[j + 16] as i32 * KVALUES_IQ4NL[(x[ib].qs[j] >> 4) as usize] as i32;
        }
        sumf += d * (sumi1 + sumi2) as f32;
        ib += 1;
    }
    sumf
}

// ggml_vec_dot_iq4_xs_q8_K, quants.c:4146-4181 (AVX2 section) at the pin.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn vec_dot_iq4_xs_q8_k_avx2(n: usize, x: &[BlockIQ4XS], y: &[BlockQ8K]) -> f32 {
    use super::iq_tables::KVALUES_IQ4NL;
    let nb = n / 256;
    let values128 = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
    let m4b = _mm_set1_epi8(0x0f);

    let mut accum = _mm256_setzero_ps();
    for ibl in 0..nb {
        let mut qs = x[ibl].qs.as_ptr();
        let mut q8 = y[ibl].qs.as_ptr();
        let mut sh = x[ibl].scales_h;
        let mut sumi1 = _mm256_setzero_si256();
        let mut sumi2 = _mm256_setzero_si256();
        for ib in (0..8usize).step_by(2) {
            let q4bits_1 = _mm_loadu_si128(qs as *const __m128i);
            qs = qs.add(16);
            let q4bits_2 = _mm_loadu_si128(qs as *const __m128i);
            qs = qs.add(16);
            let q8b_1 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let q8b_2 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let q4b_1 = _mm256_set_m128i(
                _mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_1, 4), m4b)),
                _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_1, m4b)),
            );
            let q4b_2 = _mm256_set_m128i(
                _mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_2, 4), m4b)),
                _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_2, m4b)),
            );
            let p16_1 = mul_add_epi8(q4b_1, q8b_1);
            let p16_2 = mul_add_epi8(q4b_2, q8b_2);
            // The exact int16 scale extraction upstream uses ((...) | ((sh << k) & 0x30)) - 32:
            // sh's consumed bits are its low 2 per sub-block, so the u16
            // wrap of the shift never reaches the 0x30 mask (C's int
            // promotion and this form agree on bits 4-5).
            let ls1 = ((((x[ibl].scales_l[ib / 2] & 0xf) as i32) | (((sh as i32) << 4) & 0x30))
                - 32) as i16;
            let ls2 = ((((x[ibl].scales_l[ib / 2] >> 4) as i32) | (((sh as i32) << 2) & 0x30)) - 32)
                as i16;
            sh >>= 4;
            let p_1 = _mm256_madd_epi16(p16_1, _mm256_set1_epi16(ls1));
            let p_2 = _mm256_madd_epi16(p16_2, _mm256_set1_epi16(ls2));
            sumi1 = _mm256_add_epi32(p_1, sumi1);
            sumi2 = _mm256_add_epi32(p_2, sumi2);
        }
        accum = _mm256_fmadd_ps(
            _mm256_set1_ps(f16_to_f32(x[ibl].d) * y[ibl].d),
            _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)),
            accum,
        );
    }
    hsum_f32_8(accum)
}

/// Scalar 4-activation x 8-weight-row GEMM for Q4Kx8 weights and Q8Kx4 activations.
///
/// Translates `ggml_gemm_q4_K_8x8_q8_K_generic` (blocklen=8) from llama.cpp exactly.
///
/// - `packed_w`: `(nc/8) * nb` entries, weight rows pre-packed via `repack_q4k_to_q4kx8`
/// - `packed_a`: `(nr/4) * nb` entries, activations pre-packed via `quantize_mat_q8k_4x8`
/// - `output`:   `nr x nc` f32 matrix, row-major
/// - `nr`:       activation rows, must be a multiple of 4
/// - `nc`:       weight rows, must be a multiple of 8
/// - `nb`:       K-blocks per row (k / 256)
pub fn gemm_q4k_8x8_scalar(
    nb: usize,
    packed_w: &[BlockQ4Kx8],
    packed_a: &[BlockQ8Kx4],
    output: &mut [f32],
    nr: usize,
    nc: usize,
) {
    assert_eq!(nr % 4, 0);
    assert_eq!(nc % 8, 0);
    assert!(packed_w.len() >= (nc / 8) * nb);
    assert!(packed_a.len() >= (nr / 4) * nb);
    assert_eq!(output.len(), nr * nc);

    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    for act_grp in 0..nr / 4 {
        let a_base = act_grp * nb;
        for w_grp in 0..nc / 8 {
            let b_base = w_grp * nb;
            let mut sumf = [[0.0f32; 8]; 4];
            let mut sum_minf = [[0.0f32; 8]; 4];

            for l in 0..nb {
                let b = &packed_w[b_base + l];
                let a = &packed_a[a_base + l];

                // Decode 8 sub-block scale groups (each 12 bytes) into utmp[32].
                // After decode, each group sb occupies utmp[sb*4..sb*4+4]:
                //   [s0..s3][s4..s7][m0..m3][m4..m7] (6-bit values in each byte).
                let mut utmp = [0u32; 32];
                for sb in 0..8usize {
                    let src = &b.scales[sb * 12..];
                    let u0 = u32::from_le_bytes([src[0], src[1], src[2], src[3]]);
                    let u1 = u32::from_le_bytes([src[4], src[5], src[6], src[7]]);
                    let u2 = u32::from_le_bytes([src[8], src[9], src[10], src[11]]);
                    utmp[sb * 4 + 3] = ((u2 >> 4) & KMASK2) | (((u1 >> 6) & KMASK3) << 4);
                    let uaux0 = u1 & KMASK1;
                    utmp[sb * 4 + 1] = (u2 & KMASK2) | (((u0 >> 6) & KMASK3) << 4);
                    utmp[sb * 4 + 2] = uaux0;
                    utmp[sb * 4 + 0] = u0 & KMASK1;
                }

                // Materialise as bytes (little-endian, consistent with C memcpy view).
                let mut utmp_bytes = [0u8; 128];
                for (i, &w) in utmp.iter().enumerate() {
                    utmp_bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
                }

                // k-loop: QK_K / (2 * blocklen) = 256 / 16 = 16 iterations.
                // Each iteration processes blocklen=8 consecutive weight elements (lower + upper nibble).
                for k in 0..16usize {
                    let scales_base = (k / 4) * 32;
                    for m in 0..4usize {
                        for j in 0..8usize {
                            let mut sumi = 0i32;
                            for i in 0..8usize {
                                let byte_val = b.qs[k * 64 + j * 8 + i];
                                let v0 = (byte_val & 0xF) as i32;
                                let v1 = (byte_val >> 4) as i32;
                                let a_off = (k >> 2) * 256 + (k % 4) * 32 + m * 8 + i;
                                let act0 = a.qs[a_off] as i32;
                                let act1 = a.qs[a_off + 128] as i32;
                                let sc0 = utmp_bytes[scales_base + j] as i32;
                                let sc1 = utmp_bytes[scales_base + 16 + j] as i32;
                                sumi += v0 * act0 * sc0 + v1 * act1 * sc1;
                            }
                            sumf[m][j] += sumi as f32 * f16_to_f32(b.d[j]) * a.d[m];
                        }
                    }
                }

                // Mins correction: for each of 8 Q4K sub-blocks, subtract the min
                // contribution weighted by the sum of 32 activation elements per row.
                for sb in 0..8usize {
                    let mins_base = 8 + sb * 16;
                    for m in 0..4usize {
                        let bsum_off = sb * 8 + m * 4 - (sb % 2) * 6;
                        let bsum = (a.bsums[bsum_off] as i32 + a.bsums[bsum_off + 1] as i32) as f32;
                        for j in 0..8usize {
                            let min = utmp_bytes[mins_base + j] as f32;
                            sum_minf[m][j] += min * bsum * f16_to_f32(b.dmin[j]) * a.d[m];
                        }
                    }
                }
            }

            for m in 0..4usize {
                for j in 0..8usize {
                    output[(act_grp * 4 + m) * nc + w_grp * 8 + j] = sumf[m][j] - sum_minf[m][j];
                }
            }
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::super::helpers::f32_to_f16;
    use super::super::quantize::{quantize_row_q8_0, quantize_row_q8_k};
    use super::super::vec_dot;
    use super::*;

    #[test]
    fn avx2_q4_0_matches_scalar() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }

        let w = BlockQ4_0 {
            d: f32_to_f16(0.5),
            qs: [0x37; 16], // nibbles: 7 and 3 -> values -1 and -5
        };
        let act: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) / 16.0).collect();
        let mut act_q8 = vec![BlockQ8_0 { d: 0, qs: [0; 32] }];
        quantize_row_q8_0(&act, &mut act_q8);

        let scalar = vec_dot::vec_dot_q4_0_q8_0(32, &[w], &act_q8);
        let avx2 = unsafe { vec_dot_q4_0_q8_0_avx2(32, &[w], &act_q8) };

        // Registry-grade band (wave-1 step 5): the grader convention of
        // kernel-verify's compare_vec_dot at the documented class tolerance
        // (measured <= 3.1e-7 on random data; 1e-4 = the regression band,
        // two-plus orders above). Was a loose abs 0.01 before.
        let rel_err = if scalar.abs() > 1e-6 {
            (scalar - avx2).abs() / scalar.abs()
        } else {
            (scalar - avx2).abs()
        };
        assert!(
            rel_err <= 1e-4,
            "scalar={scalar}, avx2={avx2}, rel_err={rel_err}"
        );
    }

    #[test]
    fn avx2_q8_0_matches_scalar() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }

        let src: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) / 16.0).collect();
        let mut blocks = vec![BlockQ8_0 { d: 0, qs: [0; 32] }];
        quantize_row_q8_0(&src, &mut blocks);

        let scalar = vec_dot::vec_dot_q8_0_q8_0(32, &blocks, &blocks);
        let avx2 = unsafe { vec_dot_q8_0_q8_0_avx2(32, &blocks, &blocks) };

        // Registry-grade band (wave-1 step 5) -- see avx2_q4_0_matches_scalar.
        let rel_err = if scalar.abs() > 1e-6 {
            (scalar - avx2).abs() / scalar.abs()
        } else {
            (scalar - avx2).abs()
        };
        assert!(
            rel_err <= 1e-4,
            "scalar={scalar}, avx2={avx2}, rel_err={rel_err}"
        );
    }

    // -- The CONSTRUCTED COUNTEREXAMPLES (wave-1 step 5, the quantize.rs:587
    // precedent): the AVX2-vs-scalar reassociation class is REAL, not merely
    // measured-small. Mechanism: the scalar arm sums each block's FULL i32
    // dot (exact) and accumulates per-block f32 terms sequentially; the
    // AVX2 arm keeps EIGHT per-lane f32 chains (fmadd of the lane's i32
    // partial per block) and only combines lanes at the final hsum. Block A
    // below cancels WITHIN itself (S_A = 0) but spreads +M / -M across
    // lanes 0 / 1; block B adds a tiny lane-0 term. The scalar sees the
    // cancellation early (t_A = 0) and keeps block B's term; the AVX2 lane
    // chain absorbs it by rounding (d_A*M sits at [2^24, 2^25) where the
    // ulp is 2 and RNE ties d_A*M + 1 back to d_A*M), then the lanes
    // cancel EXACTLY -- scalar 1.0, AVX2 0.0, identical input bits.

    #[test]
    fn avx2_q4_0_lane_reassociation_counterexample() {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            return;
        }

        // Block A: bytes 0-3 = 0xFF -> elements 0,1,16,17 (nibble 15 =
        // value +7) hit lane 0 against act +127s, elements 2,3,18,19 hit
        // lane 1 against act -127s: lane partials +3556 / -3556, block sum
        // 0. d_A = 8192 makes lane 0 exactly 8192*3556 = 29130752 (sig
        // 14565376, EVEN -- the RNE tie in block B rounds back down to it).
        let mut a_qs = [0u8; 16];
        a_qs[0] = 0xFF;
        a_qs[1] = 0xFF;
        a_qs[2] = 0xFF;
        a_qs[3] = 0xFF;
        let block_a = BlockQ4_0 {
            d: f32_to_f16(8192.0),
            qs: a_qs,
        };
        let mut a_act = [0i8; 32];
        for j in [0, 1, 16, 17] {
            a_act[j] = 127;
        }
        for j in [2, 3, 18, 19] {
            a_act[j] = -127;
        }
        let act_a = BlockQ8_0 {
            d: f32_to_f16(1.0),
            qs: a_act,
        };

        // Block B: element 0 = nibble 9 -> value 1, act element 0 = 1:
        // block sum 1, all in lane 0. Scale product 1.
        let mut b_qs = [0x88u8; 16];
        b_qs[0] = 0x89; // el0 = 9 (value 1), el16 = 8 (value 0)
        let block_b = BlockQ4_0 {
            d: f32_to_f16(1.0),
            qs: b_qs,
        };
        let mut b_act = [0i8; 32];
        b_act[0] = 1;
        let act_b = BlockQ8_0 {
            d: f32_to_f16(1.0),
            qs: b_act,
        };

        let x = [block_a, block_b];
        let y = [act_a, act_b];

        let scalar = vec_dot::vec_dot_q4_0_q8_0(64, &x, &y);
        let avx2 = unsafe { vec_dot_q4_0_q8_0_avx2(64, &x, &y) };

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

    #[test]
    fn avx2_q8_0_lane_reassociation_counterexample() {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            return;
        }

        // Block A: weight 127 at elements 0,1,16,17 vs act 127 (lane 0 =
        // +64516) and at elements 2,3,18,19 vs act -127 (lane 1 = -64516);
        // block sum 0. d_A = 512 -> lane 0 exactly 512*64516 = 33032192
        // (sig 16516096, EVEN).
        let mut w_qs = [0i8; 32];
        let mut a_qs = [0i8; 32];
        for j in [0, 1, 16, 17] {
            w_qs[j] = 127;
            a_qs[j] = 127;
        }
        for j in [2, 3, 18, 19] {
            w_qs[j] = 127;
            a_qs[j] = -127;
        }
        let block_a = BlockQ8_0 {
            d: f32_to_f16(512.0),
            qs: w_qs,
        };
        let act_a = BlockQ8_0 {
            d: f32_to_f16(1.0),
            qs: a_qs,
        };

        // Block B: weight[0] = 1, act[0] = 1: block sum 1 in lane 0.
        let mut w2_qs = [0i8; 32];
        w2_qs[0] = 1;
        let block_b = BlockQ8_0 {
            d: f32_to_f16(1.0),
            qs: w2_qs,
        };
        let mut a2_qs = [0i8; 32];
        a2_qs[0] = 1;
        let act_b = BlockQ8_0 {
            d: f32_to_f16(1.0),
            qs: a2_qs,
        };

        let x = [block_a, block_b];
        let y = [act_a, act_b];

        let scalar = vec_dot::vec_dot_q8_0_q8_0(64, &x, &y);
        let avx2 = unsafe { vec_dot_q8_0_q8_0_avx2(64, &x, &y) };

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

    // -- The IQ decode-leg tests (2026-12-10) --------------------------------
    //
    // CEs: the steps-5-8 construction applied to the LUT formats. Block A
    // cancels WITHIN the scalar's integer fold (block sum 0 exact) while
    // spreading +K/-K across AVX2 lanes 0/1 (K = 113*100 = 11300, the
    // kvalues[15]=113 x act 100 pair; 8192*K = 92569600 sits in [2^26,
    // 2^27) where the f32 ulp is 8, so block B's lane-0 term of 1.0 --
    // 1/8 ulp -- rounds BACK into the lane magnitude); the lanes then
    // cancel exactly while the scalar kept block B's 1.0. IQ4_XS's block
    // A additionally exercises the integer ls path (raw scale 33 -> ls-32
    // = +1) where the scalar rounds d*(ls-32) per sub-block and the AVX2
    // body keeps ls exact -- both produce 0 for the cancelled block.

    #[test]
    fn avx2_iq4_nl_lane_reassociation_counterexample() {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            return;
        }
        use super::super::iq_tables::KVALUES_IQ4NL;

        // Block A: element 0 = kvalue 113 x act 100 (lane 0), element 4 =
        // kvalue 113 x act -100 (lane 1); block integer sum 0, d_A = 8192.
        let mut a_qs = [0u8; 16];
        a_qs[0] = 0x0F; // element 0 low nibble -> kvalues[15] = 113
        a_qs[4] = 0x0F; // element 4 low nibble -> kvalues[15] = 113
        let block_a = BlockIQ4NL {
            d: f32_to_f16(8192.0),
            qs: a_qs,
        };
        let mut a_act = [0i8; 32];
        a_act[0] = 100;
        a_act[4] = -100;
        let act_a = BlockQ8_0 {
            d: f32_to_f16(1.0),
            qs: a_act,
        };

        // Block B: element 0 = kvalue 1 (nibble 8) x act 1: block sum 1,
        // all in lane 0. Scale product 1.
        let mut b_qs = [0u8; 16];
        b_qs[0] = 0x08;
        let block_b = BlockIQ4NL {
            d: f32_to_f16(1.0),
            qs: b_qs,
        };
        let mut b_act = [0i8; 32];
        b_act[0] = 1;
        let act_b = BlockQ8_0 {
            d: f32_to_f16(1.0),
            qs: b_act,
        };

        let x = [block_a, block_b];
        let y = [act_a, act_b];

        let scalar = vec_dot::vec_dot_iq4_nl_q8_0(64, &x, &y);
        let avx2 = unsafe { vec_dot_iq4_nl_q8_0_avx2(64, &x, &y) };

        // Construction sanity: the block-A cancellation is integer-exact
        // per the scalar's own fold (both CE halves depend on it).
        let mut k_sum = 0i32;
        for j in 0..16 {
            k_sum += a_act[j] as i32 * KVALUES_IQ4NL[(a_qs[j] & 0xf) as usize] as i32;
            k_sum += a_act[j + 16] as i32 * KVALUES_IQ4NL[(a_qs[j] >> 4) as usize] as i32;
        }
        assert_eq!(k_sum, 0, "CE construction: block A must cancel exactly");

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

    #[test]
    fn avx2_iq4_xs_subblock_fold_counterexample() {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            return;
        }

        let a_scales_l = [0x01u8, 0, 0, 0];
        let a_scales_h = 0x0002u16; // raw ls1 = 0x21 = 33 -> (ls1 - 32) = +1
        let mut a_qs = [0u8; 128];
        a_qs[0] = 0x0F; // sub-block 0 element 0 -> kvalues[15] = 113
        a_qs[4] = 0x0F; // sub-block 0 element 4 -> kvalues[15] = 113
        let block_a = BlockIQ4XS {
            d: f32_to_f16(8192.0),
            scales_h: a_scales_h,
            scales_l: a_scales_l,
            qs: a_qs,
        };
        let mut a_act = [0i8; 256];
        a_act[0] = 100;
        a_act[4] = -100;
        let act_a = BlockQ8K {
            d: 1.0,
            qs: a_act,
            bsums: [0i16; 16],
        };

        let mut b_qs = [0u8; 128];
        b_qs[0] = 0x08; // sub-block 0 element 0 -> kvalues[8] = +1
        let block_b = BlockIQ4XS {
            d: f32_to_f16(1.0),
            scales_h: a_scales_h,
            scales_l: a_scales_l,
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

        let scalar = vec_dot::vec_dot_iq4_xs_q8_k(512, &x, &y);
        let avx2 = unsafe { vec_dot_iq4_xs_q8_k_avx2(512, &x, &y) };

        assert_eq!(scalar, 1.0, "scalar arm: block A cancels, block B survives");
        assert_eq!(
            avx2, 0.0,
            "avx2 arm: block B absorbed into lane 0 across blocks, lanes cancel"
        );
        assert_eq!(
            avx2.to_bits(),
            0.0f32.to_bits(),
            "the class is bitwise, not tolerance-small"
        );
    }

    fn iq4_band_check(scalar: f32, avx2: f32, tag: &str) {
        let rel_err = if scalar.abs() > 1e-6 {
            (scalar - avx2).abs() / scalar.abs()
        } else {
            (scalar - avx2).abs()
        };
        assert!(
            rel_err <= 1e-4,
            "{tag}: scalar={scalar}, avx2={avx2}, rel_err={rel_err}"
        );
    }

    /// Deterministic random-ish IQ4_NL data at EVEN and ODD block counts
    /// (the odd count exercises the upstream scalar-tail block of the
    /// AVX2 body -- a region the CEs never reach).
    #[test]
    fn avx2_iq4_nl_matches_scalar() {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            return;
        }
        for nb in [16usize, 5] {
            let n = nb * 32;
            let x: Vec<BlockIQ4NL> = (0..nb)
                .map(|b| {
                    let d = f32_to_f16(0.01 + ((b * 37) % 99) as f32 / 200.0);
                    let qs = std::array::from_fn(|j| (b * 31 + j * 7 + 5) as u8);
                    BlockIQ4NL { d, qs }
                })
                .collect();
            let src: Vec<f32> = (0..n)
                .map(|i| ((i as i32 * 13 % 251 - 125) as f32) / 125.0)
                .collect();
            let mut y = vec![BlockQ8_0 { d: 0, qs: [0; 32] }; nb];
            quantize_row_q8_0(&src, &mut y);

            let scalar = vec_dot::vec_dot_iq4_nl_q8_0(n, &x, &y);
            let avx2 = unsafe { vec_dot_iq4_nl_q8_0_avx2(n, &x, &y) };
            iq4_band_check(scalar, avx2, &format!("iq4_nl nb={nb}"));
        }
    }

    /// Deterministic random-ish IQ4_XS data at 1 and 4 superblocks (the
    /// single-block shape exercises one full 8-sub-block sweep).
    #[test]
    fn avx2_iq4_xs_matches_scalar() {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            return;
        }
        for nb in [1usize, 4] {
            let n = nb * 256;
            let x: Vec<BlockIQ4XS> = (0..nb)
                .map(|b| {
                    let d = f32_to_f16(0.01 + ((b * 41) % 97) as f32 / 200.0);
                    let scales_h = ((b * 131 + 17) & 0xFFFF) as u16;
                    let scales_l = [
                        (b * 29 + 3) as u8,
                        (b * 43 + 11) as u8,
                        (b * 17 + 1) as u8,
                        0,
                    ];
                    let qs = std::array::from_fn(|j| (b * 251 + j * 5 + 3) as u8);
                    BlockIQ4XS {
                        d,
                        scales_h,
                        scales_l,
                        qs,
                    }
                })
                .collect();
            let src: Vec<f32> = (0..n)
                .map(|i| ((i as i32 * 29 % 249 - 124) as f32) / 124.0)
                .collect();
            let mut y = vec![
                BlockQ8K {
                    d: 0.0,
                    qs: [0i8; 256],
                    bsums: [0i16; 16],
                };
                nb
            ];
            quantize_row_q8_k(&src, &mut y);

            let scalar = vec_dot::vec_dot_iq4_xs_q8_k(n, &x, &y);
            let avx2 = unsafe { vec_dot_iq4_xs_q8_k_avx2(n, &x, &y) };
            iq4_band_check(scalar, avx2, &format!("iq4_xs nb={nb}"));
        }
    }

    #[test]
    fn avx2_q4k_matches_scalar() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }

        let w = BlockQ4K {
            d: f32_to_f16(1.0),
            dmin: f32_to_f16(0.0),
            scales: [1, 2, 3, 4, 0, 0, 0, 0, 0, 0, 0, 0],
            qs: [0x21; 128],
        };
        let act: Vec<f32> = (0..256).map(|i| (i as f32 - 128.0) / 128.0).collect();
        let mut act_q8k = vec![BlockQ8K {
            d: 0.0,
            qs: [0i8; 256],
            bsums: [0i16; 16],
        }];
        quantize_row_q8_k(&act, &mut act_q8k);

        let scalar = vec_dot::vec_dot_q4_k_q8_k(256, &[w], &act_q8k);
        let avx2 = unsafe { vec_dot_q4_k_q8_k_avx2(256, &[w], &act_q8k) };

        let rel = if scalar.abs() > 0.01 {
            ((scalar - avx2) / scalar).abs()
        } else {
            (scalar - avx2).abs()
        };
        assert!(rel < 0.05, "scalar={scalar}, avx2={avx2}, rel_err={rel}");
    }

    #[test]
    fn scalar_q4k_matches_dequant_dot() {
        use super::super::dequantize::dequantize_row_q4_k;

        let b: u8 = 1;
        let blk = BlockQ4K {
            d: f32_to_f16(0.1 + 0.02 * b as f32),
            dmin: f32_to_f16(0.01 * b as f32),
            scales: std::array::from_fn(|i| (b + i as u8 * 3) & 63),
            qs: std::array::from_fn(|i| {
                let lo = b.wrapping_add(i as u8) & 0x0F;
                let hi = b.wrapping_add(i as u8).wrapping_mul(5) & 0x0F;
                lo | (hi << 4)
            }),
        };

        let mut w_f32 = [0.0f32; 256];
        dequantize_row_q4_k(&[blk], &mut w_f32);

        let act: Vec<f32> = (0..256).map(|i| (i as f32 - 128.0) / 128.0).collect();
        let mut act_q8k = vec![BlockQ8K {
            d: 0.0,
            qs: [0i8; 256],
            bsums: [0i16; 16],
        }];
        quantize_row_q8_k(&act, &mut act_q8k);

        // reconstruct f32 activations from Q8K
        let mut act_recon = [0.0f32; 256];
        for j in 0..256 {
            act_recon[j] = act_q8k[0].d * act_q8k[0].qs[j] as f32;
        }

        let ref_dot: f32 = w_f32.iter().zip(&act_recon).map(|(a, b)| a * b).sum();
        let scalar_dot = vec_dot::vec_dot_q4_k_q8_k(256, &[blk], &act_q8k);

        eprintln!("ref_dot (dequant)={ref_dot}, scalar_dot={scalar_dot}");
        let rel = if ref_dot.abs() > 0.01 {
            ((scalar_dot - ref_dot) / ref_dot).abs()
        } else {
            (scalar_dot - ref_dot).abs()
        };
        eprintln!("rel_err between scalar and dequant: {rel}");
    }

    #[test]
    fn avx2_q4k_multiblock_matches_scalar() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }

        // Test per-block first to isolate the bug
        for b in 0..4u8 {
            let blk = BlockQ4K {
                d: f32_to_f16(0.1 + 0.02 * b as f32),
                dmin: f32_to_f16(0.01 * b as f32),
                scales: std::array::from_fn(|i| (b + i as u8 * 3) & 63),
                qs: std::array::from_fn(|i| {
                    let lo = b.wrapping_add(i as u8) & 0x0F;
                    let hi = b.wrapping_add(i as u8).wrapping_mul(5) & 0x0F;
                    lo | (hi << 4)
                }),
            };
            let act: Vec<f32> = (0..256).map(|i| (i as f32 - 128.0) / 128.0).collect();
            let mut act_q8k = vec![BlockQ8K {
                d: 0.0,
                qs: [0i8; 256],
                bsums: [0i16; 16],
            }];
            super::super::quantize::quantize_row_q8_k(&act, &mut act_q8k);

            let scalar = super::super::vec_dot::vec_dot_q4_k_q8_k(256, &[blk], &act_q8k);
            let avx2 = unsafe { vec_dot_q4_k_q8_k_avx2(256, &[blk], &act_q8k) };
            let rel = if scalar.abs() > 0.01 {
                ((scalar - avx2) / scalar).abs()
            } else {
                (scalar - avx2).abs()
            };
            assert!(
                rel < 0.001,
                "block {b}: scalar={scalar}, avx2={avx2}, rel_err={rel}"
            );
        }

        // Now multi-block
        let blocks: Vec<BlockQ4K> = (0..4)
            .map(|b| BlockQ4K {
                d: f32_to_f16(0.1 + 0.02 * b as f32),
                dmin: f32_to_f16(0.01 * b as f32),
                scales: std::array::from_fn(|i| (b as u8 + i as u8 * 3) & 63),
                qs: std::array::from_fn(|i| {
                    let lo = (b as u8).wrapping_add(i as u8) & 0x0F;
                    let hi = (b as u8).wrapping_add(i as u8).wrapping_mul(5) & 0x0F;
                    lo | (hi << 4)
                }),
            })
            .collect();
        let act: Vec<f32> = (0..1024).map(|i| (i as f32 - 512.0) / 512.0).collect();
        let mut act_q8k: Vec<BlockQ8K> = (0..4)
            .map(|_| BlockQ8K {
                d: 0.0,
                qs: [0i8; 256],
                bsums: [0i16; 16],
            })
            .collect();
        super::super::quantize::quantize_row_q8_k(&act, &mut act_q8k);

        let scalar = super::super::vec_dot::vec_dot_q4_k_q8_k(1024, &blocks, &act_q8k);
        let avx2 = unsafe { vec_dot_q4_k_q8_k_avx2(1024, &blocks, &act_q8k) };

        let rel = if scalar.abs() > 0.01 {
            ((scalar - avx2) / scalar).abs()
        } else {
            (scalar - avx2).abs()
        };
        assert!(
            rel < 0.001,
            "multiblock: scalar={scalar}, avx2={avx2}, rel_err={rel}"
        );
    }

    #[test]
    fn avx2_q6k_matches_scalar() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }

        let w = BlockQ6K {
            ql: [0x11; 128],
            qh: [0; 64],
            scales: [2; 16],
            d: f32_to_f16(0.5),
        };
        let act: Vec<f32> = (0..256).map(|i| (i as f32 - 128.0) / 128.0).collect();
        let mut act_q8k = vec![BlockQ8K {
            d: 0.0,
            qs: [0i8; 256],
            bsums: [0i16; 16],
        }];
        quantize_row_q8_k(&act, &mut act_q8k);

        let scalar = vec_dot::vec_dot_q6_k_q8_k(256, &[w], &act_q8k);
        let avx2 = unsafe { vec_dot_q6_k_q8_k_avx2(256, &[w], &act_q8k) };

        let rel = if scalar.abs() > 0.01 {
            ((scalar - avx2) / scalar).abs()
        } else {
            (scalar - avx2).abs()
        };
        assert!(rel < 0.05, "scalar={scalar}, avx2={avx2}, rel_err={rel}");
    }

    /// The Q6_K lane-reassociation counterexample (wave-1 step 7; the
    /// step-5 recipe adapted to THIS body's lane assignment -- sumi lane
    /// k takes elements {16g+2k, 16g+2k+1} of each 16-element scale
    /// group, while the scalar registry twin's lane l takes elements
    /// {16g+l, 16g+8+l}). Elements 0 and 8 share the SCALAR lane 0
    /// (integer cancellation aux32[0] = 0) but land in DIFFERENT AVX2
    /// lanes (0 and 4: 28*127 = 3556 and -28*127 = -3556). Block A
    /// (sc0=1, activations +127 at both, d = 65536) leaves the scalar
    /// untouched and the AVX2 lanes at +-65536*3556 = +-233046016
    /// ([2^27, 2^28), spacing 16). Block B adds a single lane-0 term
    /// of 1 (element 0: value +1 = code 33, activation 1, d = 1): the
    /// scalar keeps 1.0; the AVX2 lane-0 fmadd of 233046016 + 1 rounds
    /// strictly back to 233046016 (absorbed), and lanes 0/4 cancel at
    /// the hsum. Scalar 1.0, AVX2 0.0, identical bits. (The Q6_K form
    /// of the step-6 friction lesson: the DEQUANT VALUE is the 6-bit
    /// code MINUS 32 -- value +28 is code 60, qh field 3, not field 1.)
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn avx2_q6_k_lane_reassociation_counterexample() {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
            eprintln!("SKIP: host lacks AVX2+FMA");
            return;
        }

        // Block A: sc0 = 1, everything else zero.
        let mut a_ql = [0u8; 128];
        a_ql[0] = 0x0C; // element 0: low nibble 12 -> code 60 with the qh field
        a_ql[8] = 0x04; // element 8: low nibble 4 -> code 4 (value -28)
        let mut a_qh = [0u8; 64];
        a_qh[0] = 0x03; // element 0's high 2 bits: code 60 -> value +28
        let mut a_scales = [0i8; 16];
        a_scales[0] = 1;
        let block_a = BlockQ6K {
            d: f32_to_f16(1.0), // d_A = f16(d) * y.d = 65536
            ql: a_ql,
            qh: a_qh,
            scales: a_scales,
        };
        let mut a_act = [0i8; 256];
        a_act[0] = 127;
        a_act[8] = 127;
        let act_a = BlockQ8K {
            d: 65536.0,
            qs: a_act,
            bsums: [0i16; 16], // this body never reads bsums
        };

        // Block B: single lane-0 term of 1.
        let mut b_ql = [0u8; 128];
        b_ql[0] = 0x01;
        let mut b_qh = [0u8; 64];
        b_qh[0] = 0x02; // element 0: code 33 -> value +1
        let mut b_scales = [0i8; 16];
        b_scales[0] = 1;
        let block_b = BlockQ6K {
            d: f32_to_f16(1.0), // d_B = 1
            ql: b_ql,
            qh: b_qh,
            scales: b_scales,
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

        let scalar = vec_dot::vec_dot_q6_k_q8_k(512, &x, &y);
        let avx2 = unsafe { vec_dot_q6_k_q8_k_avx2(512, &x, &y) };

        assert_eq!(scalar, 1.0, "scalar arm: block A cancels, block B survives");
        assert_eq!(
            avx2, 0.0,
            "avx2 arm: block B absorbed into lane 0, lanes 0/4 cancel exactly"
        );
        assert_eq!(
            avx2.to_bits(),
            0.0f32.to_bits(),
            "the class is bitwise, not tolerance-small"
        );
    }

    /// Seeded-random-fixture arm of the Q6_K pair at the documented 1e-4
    /// regression band (decode/prefill-scale coverage lives in
    /// kernel-verify's vec_dot_q6_k_avx2_vs_scalar_registry).
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn avx2_q6_k_vs_scalar_random_fixture() {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
            eprintln!("SKIP: host lacks AVX2+FMA");
            return;
        }
        use rand::Rng;
        use rand::SeedableRng;
        let mut rng = rand::rngs::StdRng::seed_from_u64(0x6_EED);

        let x: Vec<BlockQ6K> = (0..8)
            .map(|_| BlockQ6K {
                d: f32_to_f16(0.01 + rng.random::<f32>() * 0.5),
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
        quantize_row_q8_k(&src, &mut y);

        let scalar = vec_dot::vec_dot_q6_k_q8_k(2048, &x, &y);
        let avx2 = unsafe { vec_dot_q6_k_q8_k_avx2(2048, &x, &y) };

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
        eprintln!("q6_k mixed-twin random fixture: rel={rel:.3e}");

        // The vnni body (the dispatch-preferred arm on avx-vnni hosts,
        // runtime-probed) at the same band -- covered by
        // vec_dot_dispatch_vs_scalar_
        // registry at 1-64 blocks; this pins the 8-block shape locally.
        #[cfg(any(target_feature = "avxvnni", target_feature = "avx512vnni"))]
        {
            let vnni = unsafe { vec_dot_q6_k_q8_k_vnni(2048, &x, &y) };
            let mad = (scalar - vnni).abs();
            let rel = if scalar.abs() > 1e-6 {
                mad / scalar.abs()
            } else {
                mad
            };
            assert!(
                rel <= 1e-4,
                "q6_k vnni vs scalar fixture: rel={rel:.3e} exceeds the 1e-4 band"
            );
            eprintln!("q6_k vnni random fixture: rel={rel:.3e}");
        }
    }

    /// The vnni body's INVERTED counterexample (wave-1 step 7): unlike the
    /// other two Q6_K AVX2 bodies, `vec_dot_q6_k_q8_k_vnni` accumulates
    /// ONE fully sequential f32 chain (per block: `sum += d * sumi` with
    /// the whole-block i32) -- the reassociation class vs the Tier-A
    /// scalar twin is the twin's OWN eight lanes (lane l takes elements
    /// {16g+l, 16g+8+l}). Block A: element 0 (+28) and element 1 (-28),
    /// both x activation +127, sc0 = 1 -- block i32 sum 0, so the vnni
    /// term is exactly 0, but the scalar lanes 0/1 carry
    /// +-65536*3556 = +-233046016. Block B: a single lane-0 term of 1
    /// (element 0: value +1, activation 1, d = 1) -- the vnni chain
    /// keeps it (0.0 + 1.0); the scalar lane-0 chain ABSORBS it
    /// (233046016 + 1 rounds back to 233046016 at the spacing-16 region
    /// [2^27, 2^28)), and the lanes cancel at the final hsum. Scalar
    /// 0.0, vnni 1.0, identical bits.
    #[test]
    #[cfg(any(target_feature = "avxvnni", target_feature = "avx512vnni"))]
    fn vnni_q6_k_single_chain_reassociation_counterexample() {
        let f16 = |v: f32| f32_to_f16(v);

        // Block A: sc0 = 1.
        let mut a_ql = [0u8; 128];
        a_ql[0] = 0x0C; // element 0: low nibble 12 -> code 60 (value +28)
        a_ql[1] = 0x04; // element 1: low nibble 4 -> code 4 (value -28)
        let mut a_qh = [0u8; 64];
        a_qh[0] = 0x03; // element 0's high 2 bits
        let mut a_scales = [0i8; 16];
        a_scales[0] = 1;
        let block_a = BlockQ6K {
            d: f16(1.0), // d_A = f16(d) * y.d = 65536
            ql: a_ql,
            qh: a_qh,
            scales: a_scales,
        };
        let mut a_act = [0i8; 256];
        a_act[0] = 127;
        a_act[1] = 127;
        let act_a = BlockQ8K {
            d: 65536.0,
            qs: a_act,
            bsums: [0i16; 16],
        };

        // Block B: single lane-0 term of 1.
        let mut b_ql = [0u8; 128];
        b_ql[0] = 0x01;
        let mut b_qh = [0u8; 64];
        b_qh[0] = 0x02; // element 0: code 33 -> value +1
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
        let act_b = BlockQ8K {
            d: 1.0,
            qs: b_act,
            bsums: [0i16; 16],
        };

        let x = [block_a, block_b];
        let y = [act_a, act_b];

        let scalar = vec_dot::vec_dot_q6_k_q8_k(512, &x, &y);
        let vnni = unsafe { vec_dot_q6_k_q8_k_vnni(512, &x, &y) };

        assert_eq!(
            scalar, 0.0,
            "scalar arm: lanes 0/1 carry the magnitude; block B absorbed"
        );
        assert_eq!(vnni, 1.0, "vnni arm: sequential chain keeps block B's 1.0");
        assert_eq!(
            vnni.to_bits(),
            1.0f32.to_bits(),
            "the class is bitwise, not tolerance-small"
        );
    }

    /// The two-output `vec_dot_q6_k_q8_k_vnni_pair` sibling (the live
    /// Q6kMnTiledJob batch arm on avx-vnni hosts) must be BIT-IDENTICAL
    /// per output to running the single twice -- the pair keeps the two
    /// sequential chains independent, so no cross-row reassociation
    /// exists. Checked on the vnni counterexample rows AND a seeded
    /// 8-block random fixture.
    #[test]
    #[cfg(any(target_feature = "avxvnni", target_feature = "avx512vnni"))]
    fn vnni_q6_k_pair_matches_two_singles() {
        use rand::Rng;
        use rand::SeedableRng;
        let f16 = |v: f32| f32_to_f16(v);

        // Counterexample rows (block B of the inverted pin, doubled):
        // x0 = x1 = [value+1 @ element 0 x act 1], y = same -> 1.0 each.
        let mk = |v: f32| {
            let mut ql = [0u8; 128];
            let mut qh = [0u8; 64];
            let mut sc = [0i8; 16];
            let mut act = [0i8; 256];
            match v as i32 {
                28 => {
                    ql[0] = 0x0C;
                    qh[0] = 0x03;
                    act[0] = 127;
                }
                1 => {
                    ql[0] = 0x01;
                    qh[0] = 0x02;
                    act[0] = 1;
                }
                _ => {
                    ql[4] = 0x08; // code 8 -> -24
                    act[4] = 7;
                }
            }
            sc[0] = 1;
            let bsum = act.iter().map(|&q| q as i16).sum::<i16>();
            let mut bsums = [0i16; 16];
            bsums[0] = bsum;
            (
                BlockQ6K {
                    d: f16(1.0),
                    ql,
                    qh,
                    scales: sc,
                },
                BlockQ8K {
                    d: 1.0,
                    qs: act,
                    bsums,
                },
            )
        };
        for v in [28.0f32, 1.0, -24.0] {
            let (w, a) = mk(v);
            let (p0, p1) = unsafe {
                vec_dot_q6_k_q8_k_vnni_pair(
                    256,
                    std::slice::from_ref(&w),
                    std::slice::from_ref(&w),
                    std::slice::from_ref(&a),
                )
            };
            let s = unsafe {
                vec_dot_q6_k_q8_k_vnni(256, std::slice::from_ref(&w), std::slice::from_ref(&a))
            };
            assert_eq!(p0.to_bits(), s.to_bits(), "pair x0 mismatch at v={v}");
            assert_eq!(p1.to_bits(), s.to_bits(), "pair x1 mismatch at v={v}");
        }

        // Random fixture: 8 blocks, x0/x1 independently generated.
        let mut rng = rand::rngs::StdRng::seed_from_u64(0x6_EED);
        let mut gen = || -> Vec<BlockQ6K> {
            (0..8)
                .map(|_| {
                    let ql: [u8; 128] = std::array::from_fn(|_| rng.random::<u8>());
                    let qh: [u8; 64] = std::array::from_fn(|_| rng.random::<u8>());
                    let scales: [i8; 16] = std::array::from_fn(|_| rng.random::<u8>() as i8);
                    BlockQ6K {
                        d: f16(0.01 + rng.random::<f32>() * 0.5),
                        ql,
                        qh,
                        scales,
                    }
                })
                .collect()
        };
        let x0 = gen();
        let x1 = gen();
        let src: Vec<f32> = (0..2048).map(|_| rng.random::<f32>() * 2.0 - 1.0).collect();
        let mut y = vec![
            BlockQ8K {
                d: 0.0,
                qs: [0i8; 256],
                bsums: [0i16; 16]
            };
            8
        ];
        quantize_row_q8_k(&src, &mut y);
        let (p0, p1) = unsafe { vec_dot_q6_k_q8_k_vnni_pair(2048, &x0, &x1, &y) };
        let s0 = unsafe { vec_dot_q6_k_q8_k_vnni(2048, &x0, &y) };
        let s1 = unsafe { vec_dot_q6_k_q8_k_vnni(2048, &x1, &y) };
        assert_eq!(
            p0.to_bits(),
            s0.to_bits(),
            "pair x0 mismatch on the fixture"
        );
        assert_eq!(
            p1.to_bits(),
            s1.to_bits(),
            "pair x1 mismatch on the fixture"
        );
    }

    // -- The Q4_K CONSTRUCTED COUNTEREXAMPLES + identity gates (wave-1
    // step 8). Q4_K is a min-offset encoding (no -8 nibble offset): the
    // integer stage is exact on every arm; the classes are pure f32
    // grouping. The twin's two classes vs the scalar twin (lane
    // assignment + separate acc_m mins) are pinned in quants_llama's
    // avx2_q4_k_{lane,min}_counterexample tests (this body is
    // bit-identical to the translation); the tests below pin the vnni
    // bodies and the pair/4x2 identities on the SAME inputs.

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
            d: f32_to_f16(d_weight),
            dmin: f32_to_f16(0.0),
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

    /// Lane-reassociation counterexample, the vec_dot_avx2/vnni arms:
    /// same input as quants_llama::avx2_q4_k_lane_reassociation_counter
    /// example -- scalar 1.0, every SIMD arm 0.0 (the twin and the
    /// translation share the class bitwise; the vnni dp-busd lane
    /// mapping {4m..4m+3} is identical to the maddubs->madd chain's).
    #[test]
    fn avx2_q4_k_lane_reassociation_counterexample() {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            return;
        }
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
        let block_b = q4k_ce_block(1.0, |e| match e {
            0 => 1,
            _ => 0,
        });
        let act_b = q4k_ce_act(1.0, |e| match e {
            0 => 1,
            _ => 0,
        });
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

        let scalar = vec_dot::vec_dot_q4_k_q8_k(768, &x, &y);
        let twin = unsafe { vec_dot_q4_k_q8_k_avx2(768, &x, &y) };
        // The twin is bit-identical to the quants_llama translation.
        let translation =
            unsafe { super::super::quants_llama::ggml_vec_dot_q4_k_q8_k(768, &x, &y) };
        assert_eq!(scalar, 1.0);
        assert_eq!(twin, 0.0);
        assert_eq!(translation, 0.0);
        assert_eq!(twin.to_bits(), translation.to_bits());
        assert_eq!(twin.to_bits(), 0.0f32.to_bits());

        #[cfg(any(target_feature = "avxvnni", target_feature = "avx512vnni"))]
        {
            let vnni = unsafe { vec_dot_q4_k_q8_k_vnni(768, &x, &y) };
            assert_eq!(vnni, 0.0, "vnni shares the lane grouping");
            assert_eq!(vnni.to_bits(), 0.0f32.to_bits());
            // The dispatch (the kernel_table TY_Q4K slot's arm,
            // runtime-probed on non-avx512 builds) routes the same
            // class -- EXCEPT on avx512 build hosts, where the
            // compile-time cfg routes the avx512 SINGLE and CE-1's
            // parity class applies (avx512 1.0 == scalar, NOT the
            // vnni 0.0 -- found by the first kernels --lib execution
            // on avx512 silicon, 2026-12-10i; the dispatch-4x4/pair
            // forms keep the vnni class there).
            let d = vec_dot_q4_k_q8_k_dispatch(768, &x, &y);
            #[cfg(all(
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "avx512vnni",
                target_feature = "avx512dq"
            ))]
            {
                let a512 = unsafe { vec_dot_q4_k_q8_k_avx512(768, &x, &y) };
                assert_eq!(d.to_bits(), a512.to_bits());
                assert_eq!(a512, 1.0, "the avx512 parity class keeps b out of acc0");
            }
            #[cfg(not(all(
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "avx512vnni",
                target_feature = "avx512dq"
            )))]
            {
                assert_eq!(d.to_bits(), vnni.to_bits());
            }
            // Pair + 4x2 are bit-identical per output to the single.
            let (p0, p1) = unsafe { vec_dot_q4_k_q8_k_vnni_pair(768, &x, &x, &y) };
            assert_eq!(p0.to_bits(), vnni.to_bits());
            assert_eq!(p1.to_bits(), vnni.to_bits());
            let r = unsafe { vec_dot_q4k_q8k_4x2_vnni(768, &x, &x, &y, &y, &y, &y) };
            for rr in 0..4 {
                assert_eq!(r[rr][0].to_bits(), vnni.to_bits());
                assert_eq!(r[rr][1].to_bits(), vnni.to_bits());
            }
        }
    }

    /// Mins-chain counterexample, the vec_dot_avx2/vnni arms: same input
    /// as quants_llama::avx2_q4_k_mins_chain_counterexample -- scalar
    /// -4.0 (the mins absorbed into the 2^25 boundary it crosses in the
    /// interleaved sumf), every SIMD arm -2.0 (the mins live in a
    /// separate accumulator that survives the exact lane cancellation).
    #[test]
    fn avx2_q4_k_mins_chain_counterexample() {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            return;
        }
        let mut m_scales = [0u8; 12];
        m_scales[4] = 1; // mn0 = 1
        let mut block_m = q4k_ce_block(1.0, |_| 0);
        block_m.dmin = f32_to_f16(1.0);
        block_m.scales = m_scales;
        let mut act_m = q4k_ce_act(1.0, |_| 0);
        act_m.bsums[0] = 2;

        let block_a = q4k_ce_block(1.0, |e| match e {
            0 => 1,
            _ => 0,
        });
        let act_a = q4k_ce_act(8388609.0, |e| match e {
            0 => 4,
            _ => 0,
        });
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

        let scalar = vec_dot::vec_dot_q4_k_q8_k(768, &x, &y);
        let twin = unsafe { vec_dot_q4_k_q8_k_avx2(768, &x, &y) };
        // The twin is bit-identical to the quants_llama translation.
        let translation =
            unsafe { super::super::quants_llama::ggml_vec_dot_q4_k_q8_k(768, &x, &y) };
        assert_eq!(scalar, -4.0);
        assert_eq!(twin, -2.0);
        assert_eq!(translation, -2.0);
        assert_eq!(twin.to_bits(), translation.to_bits());
        assert_eq!(twin.to_bits(), (-2.0f32).to_bits());

        #[cfg(any(target_feature = "avxvnni", target_feature = "avx512vnni"))]
        {
            let vnni = unsafe { vec_dot_q4_k_q8_k_vnni(768, &x, &y) };
            assert_eq!(
                vnni, -2.0,
                "vnni: sequential mins + one final subtract keeps the -2.0"
            );
            assert_eq!(vnni.to_bits(), (-2.0f32).to_bits());
            let d = vec_dot_q4_k_q8_k_dispatch(768, &x, &y);
            assert_eq!(d.to_bits(), vnni.to_bits());
        }
    }

    /// The MINS SUB-CLASS: {twin, translation} vs {vnni} -- the twin's
    /// 4-lane acc_m (tree join (a0+a2)+(a1+a3)) vs the vnni's fully
    /// SEQUENTIAL mins chain. Four mins-only blocks spread the SAME
    /// multiset {+33554436, +2, -2, -33554436} over the four acc_m
    /// lanes in block order: the vnni chain folds them IN BLOCK ORDER
    /// (33554436, +2 -> 33554440, -2 -> 33554440, -33554436 -> 4.0),
    /// and the scalar twin does the same (its interleaved sumf takes
    /// the minus of that chain, lane adds are all zero) -> both -4.0.
    /// The twin's acc_m tree instead pairs lane 0 with lane
    /// 2 (-33554436+2 -> ties to -33554432) and lane 1 with lane
    /// 3 (-2+33554436 -> ties to +33554432), which cancel to 0.0 --
    /// the SAME multiset, three different f32 foldings, and the lane
    /// tree is the structure that drops the mins.
    #[test]
    fn vnni_q4_k_mins_subclass_counterexample() {
        #[cfg(any(target_feature = "avxvnni", target_feature = "avx512vnni"))]
        {
            if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
                return;
            }
            // Four mins-only blocks, all main (qs/scales-sc) zero.
            // b1: mn0=2, bsums[0]+bsums[1]=2 -> prod lane0 = 4,
            //     dmin term = 1.0*8388609*4 = +33554436.
            let mut s1 = [0u8; 12];
            s1[4] = 2; // mn0 = 2
            let mut b1 = q4k_ce_block(1.0, |_| 0);
            b1.dmin = f32_to_f16(1.0);
            b1.scales = s1;
            let mut a1 = q4k_ce_act(8388609.0, |_| 0);
            a1.bsums[0] = 2;

            // b2: mn2=1, bsums[4]=2 -> prod lane1 = +2, term +2.
            let mut s2 = [0u8; 12];
            s2[6] = 1; // mn2 = 1
            let mut b2 = q4k_ce_block(1.0, |_| 0);
            b2.dmin = f32_to_f16(1.0);
            b2.scales = s2;
            let mut a2 = q4k_ce_act(1.0, |_| 0);
            a2.bsums[4] = 2;

            // b3: mn4=1 (scales[8] high nibble), bsums[8]=-2 -> prod
            //     lane2 = -2, term -2.
            let mut s3 = [0u8; 12];
            s3[8] = 0x10; // (scales[8]>>4)&0xF = 1 -> mn4 = 1
            let mut b3 = q4k_ce_block(1.0, |_| 0);
            b3.dmin = f32_to_f16(1.0);
            b3.scales = s3;
            let mut a3 = q4k_ce_act(1.0, |_| 0);
            a3.bsums[8] = -2;

            // b4: mn6=2 (scales[10] high nibble), bsums[12]=-2 -> prod
            //     lane3 = -4, term -33554436.
            let mut s4 = [0u8; 12];
            s4[10] = 0x20; // (scales[10]>>4)&0xF = 2 -> mn6 = 2
            let mut b4 = q4k_ce_block(1.0, |_| 0);
            b4.dmin = f32_to_f16(1.0);
            b4.scales = s4;
            let mut a4 = q4k_ce_act(8388609.0, |_| 0);
            a4.bsums[12] = -2;

            let x = [b1, b2, b3, b4];
            let y = [a1, a2, a3, a4];

            let scalar = vec_dot::vec_dot_q4_k_q8_k(1024, &x, &y);
            let twin = unsafe { vec_dot_q4_k_q8_k_avx2(1024, &x, &y) };
            let translation =
                unsafe { super::super::quants_llama::ggml_vec_dot_q4_k_q8_k(1024, &x, &y) };
            let vnni = unsafe { vec_dot_q4_k_q8_k_vnni(1024, &x, &y) };

            assert_eq!(scalar, -4.0);
            assert_eq!(vnni, -4.0);
            assert_eq!(
                twin, 0.0,
                "the acc_m lane tree drops the mins; vnni's sequential chain keeps them"
            );
            assert_eq!(translation, 0.0);
            assert_eq!(twin.to_bits(), translation.to_bits());
            assert_eq!(twin.to_bits(), 0.0f32.to_bits());
            assert_eq!(vnni.to_bits(), (-4.0f32).to_bits());
            assert_eq!(scalar.to_bits(), (-4.0f32).to_bits());
        }
        #[cfg(not(any(target_feature = "avxvnni", target_feature = "avx512vnni")))]
        {
            eprintln!("SKIP: build lacks the avxvnni target feature");
        }
    }

    /// The translation is bit-identical to the twin on random fixtures
    /// (the two CEs pin it on constructed inputs; this pins it on
    /// representative data at 8 blocks): same integer content, same
    /// lane mapping, same epilogue ops.
    #[test]
    fn q4_k_translation_bit_identical_to_twin() {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            return;
        }
        use rand::Rng;
        use rand::SeedableRng;
        let mut rng = rand::rngs::StdRng::seed_from_u64(0x51B1100E);
        let x: Vec<BlockQ4K> = (0..8)
            .map(|_| BlockQ4K {
                d: f32_to_f16(0.01 + rng.random::<f32>() * 0.5),
                dmin: f32_to_f16(0.01 + rng.random::<f32>() * 0.5),
                scales: std::array::from_fn(|_| rng.random::<u8>()),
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
        quantize_row_q8_k(&src, &mut y);

        let t = unsafe { super::super::quants_llama::ggml_vec_dot_q4_k_q8_k(2048, &x, &y) };
        let w = unsafe { vec_dot_q4_k_q8_k_avx2(2048, &x, &y) };
        assert_eq!(t.to_bits(), w.to_bits(), "translation != twin on fixture");
    }

    /// The pair + 4x2 siblings (the Q4kMnTiledJob/Q4kMnBlockJob batch
    /// arms on avx-vnni hosts) must be BIT-IDENTICAL per output to
    /// running the vnni single: both keep per-output accumulator /
    /// mins chains independent (integer adds are exact regardless of
    /// order). Checked on both counterexample inputs AND seeded random
    /// fixtures.
    #[test]
    #[cfg(any(target_feature = "avxvnni", target_feature = "avx512vnni"))]
    fn vnni_q4_k_pair_and_4x2_match_singles() {
        use rand::Rng;
        use rand::SeedableRng;

        // Counterexample rows: a lane-CE weight/activation pair
        // (spread lanes 0/2, mirrored activation -> nonzero per-lane
        // magnitudes that all arms see identically per row).
        let lw = q4k_ce_block(1.0, |e| match e {
            0 => 7,
            8 => 7,
            _ => 0,
        });
        let la = q4k_ce_act(18944.0, |e| match e {
            0 => -127,
            8 => 127,
            _ => 0,
        });
        let (p0, p1) = unsafe {
            vec_dot_q4_k_q8_k_vnni_pair(
                256,
                std::slice::from_ref(&lw),
                std::slice::from_ref(&lw),
                std::slice::from_ref(&la),
            )
        };
        let s = unsafe {
            vec_dot_q4_k_q8_k_vnni(256, std::slice::from_ref(&lw), std::slice::from_ref(&la))
        };
        assert_eq!(p0.to_bits(), s.to_bits());
        assert_eq!(p1.to_bits(), s.to_bits());
        let r = unsafe {
            vec_dot_q4k_q8k_4x2_vnni(
                256,
                std::slice::from_ref(&lw),
                std::slice::from_ref(&lw),
                std::slice::from_ref(&la),
                std::slice::from_ref(&la),
                std::slice::from_ref(&la),
                std::slice::from_ref(&la),
            )
        };
        for rr in 0..4 {
            assert_eq!(r[rr][0].to_bits(), s.to_bits());
            assert_eq!(r[rr][1].to_bits(), s.to_bits());
        }

        // Random fixture: 8 blocks, independent rows.
        let mut rng = rand::rngs::StdRng::seed_from_u64(0x51B1100F);
        let mut gen = || -> Vec<BlockQ4K> {
            (0..8)
                .map(|_| BlockQ4K {
                    d: f32_to_f16(0.01 + rng.random::<f32>() * 0.5),
                    dmin: f32_to_f16(0.01 + rng.random::<f32>() * 0.5),
                    scales: std::array::from_fn(|_| rng.random::<u8>()),
                    qs: std::array::from_fn(|_| rng.random::<u8>()),
                })
                .collect()
        };
        let w0 = gen();
        let w1 = gen();
        let mut mk_act = || -> Vec<BlockQ8K> {
            let src: Vec<f32> = (0..2048).map(|_| rng.random::<f32>() * 2.0 - 1.0).collect();
            let mut y = vec![
                BlockQ8K {
                    d: 0.0,
                    qs: [0i8; 256],
                    bsums: [0i16; 16]
                };
                8
            ];
            quantize_row_q8_k(&src, &mut y);
            y
        };
        let a0 = mk_act();
        let a1 = mk_act();

        let (p0, p1) = unsafe { vec_dot_q4_k_q8_k_vnni_pair(2048, &w0, &w1, &a0) };
        let s00 = unsafe { vec_dot_q4_k_q8_k_vnni(2048, &w0, &a0) };
        let s10 = unsafe { vec_dot_q4_k_q8_k_vnni(2048, &w1, &a0) };
        assert_eq!(p0.to_bits(), s00.to_bits());
        assert_eq!(p1.to_bits(), s10.to_bits());

        let r = unsafe { vec_dot_q4k_q8k_4x2_vnni(2048, &w0, &w1, &a0, &a1, &a1, &a1) };
        let s01 = unsafe { vec_dot_q4_k_q8_k_vnni(2048, &w0, &a1) };
        let s11 = unsafe { vec_dot_q4_k_q8_k_vnni(2048, &w1, &a1) };
        // results[r][w] over activation rows [a0, a1, a1, a1] and
        // weight rows [w0, w1].
        let expect = [[s00, s10], [s01, s11], [s01, s11], [s01, s11]];
        for rr in 0..4 {
            for ww in 0..2 {
                assert_eq!(
                    r[rr][ww].to_bits(),
                    expect[rr][ww].to_bits(),
                    "4x2 mismatch at r={rr} w={ww}"
                );
            }
        }
        // The 4x4 decomposition (dispatch_4x4 falls to two 4x2 calls
        // on a non-avx512 host) must agree bitwise with the vnni
        // singles: weights (w0,w1,w1,w0), acts (a0,a1,a1,a1).
        let d44 = vec_dot_q4k_q8k_dispatch_4x4(2048, &w0, &w1, &w1, &w0, &a0, &a1, &a1, &a1);
        let acts = [&a0, &a1, &a1, &a1];
        let wts = [&w0, &w1, &w1, &w0];
        for (rr, row) in d44.iter().enumerate() {
            for (ww, got) in row.iter().enumerate() {
                let single = unsafe { vec_dot_q4_k_q8_k_vnni(2048, wts[ww], acts[rr]) };
                assert_eq!(
                    got.to_bits(),
                    single.to_bits(),
                    "dispatch_4x4 mismatch at r={rr} w={ww}"
                );
            }
        }
    }

    /// The dispatch interiors' vnni sub-choice is the RUNTIME avxvnni
    /// probe (the moved-binary class closed per the 94177ca pattern; see
    /// avxvnni_detected): whenever the probe fires -- on ANY x86_64
    /// build, not merely builds carrying the avxvnni target feature --
    /// every dispatch form must route the vnni arm BIT-EXACTLY. The
    /// cfg-gated asserts above cover only vnni-feature builds; this pins
    /// the probe-true route build-independently (the routing change the
    /// probe introduces: a non-vnni build on a vnni host now routes
    /// vnni, which cfg alone could never select). Probe-false routing
    /// is BY CONSTRUCTION only: no fleet host can flip CPUID in
    /// process, so the false arm is unexercisable here -- it falls to
    /// the avx2/scalar arms, the value-proven side of kernel-verify's
    /// registry (the range_raw precedent's vacuity recording).
    #[test]
    fn dispatch_vnni_subchoice_is_runtime_probed() {
        #[cfg(target_arch = "x86_64")]
        {
            if !avxvnni_detected() {
                eprintln!("SKIP: host lacks avx-vnni (probe-false arm by-construction)");
                return;
            }
            if cfg!(all(
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "avx512vnni",
                target_feature = "avx512dq"
            )) || !cfg!(all(target_feature = "avx2", target_feature = "fma"))
            {
                // An avx512-feature build routes the compile-time EVEX
                // arm; an avx2/fma-less build has no SIMD subtree.
                eprintln!("SKIP: build routes outside the VEX-vnni sub-choice");
                return;
            }
            use rand::Rng;
            use rand::SeedableRng;
            let mut rng = rand::rngs::StdRng::seed_from_u64(0x51B11010);

            // Q4K side: 8 seeded random weight blocks + two
            // production-quantized activation rows.
            let w4: Vec<BlockQ4K> = (0..8)
                .map(|_| BlockQ4K {
                    d: f32_to_f16(0.01 + rng.random::<f32>() * 0.5),
                    dmin: f32_to_f16(0.01 + rng.random::<f32>() * 0.5),
                    scales: std::array::from_fn(|_| rng.random::<u8>()),
                    qs: std::array::from_fn(|_| rng.random::<u8>()),
                })
                .collect();
            let mk_act = |rng: &mut rand::rngs::StdRng| -> Vec<BlockQ8K> {
                let src: Vec<f32> = (0..2048).map(|_| rng.random::<f32>() * 2.0 - 1.0).collect();
                let mut y = vec![
                    BlockQ8K {
                        d: 0.0,
                        qs: [0i8; 256],
                        bsums: [0i16; 16]
                    };
                    8
                ];
                quantize_row_q8_k(&src, &mut y);
                y
            };
            let a0 = mk_act(&mut rng);
            let a1 = mk_act(&mut rng);

            let v = unsafe { vec_dot_q4_k_q8_k_vnni(2048, &w4, &a0) };
            assert_eq!(
                vec_dot_q4_k_q8_k_dispatch(2048, &w4, &a0).to_bits(),
                v.to_bits(),
                "q4_k dispatch did not route the vnni arm under the probe"
            );
            let (p0, p1) = unsafe { vec_dot_q4_k_q8_k_vnni_pair(2048, &w4, &w4, &a0) };
            let (d0, d1) = vec_dot_q4_k_q8_k_dispatch_pair(2048, &w4, &w4, &a0);
            assert_eq!(d0.to_bits(), p0.to_bits());
            assert_eq!(d1.to_bits(), p1.to_bits());
            let r = unsafe { vec_dot_q4k_q8k_4x2_vnni(2048, &w4, &w4, &a0, &a1, &a1, &a1) };
            let rd = vec_dot_q4k_q8k_dispatch_4x2(2048, &w4, &w4, &a0, &a1, &a1, &a1);
            for rr in 0..4 {
                for ww in 0..2 {
                    assert_eq!(
                        rd[rr][ww].to_bits(),
                        r[rr][ww].to_bits(),
                        "dispatch_4x2 did not route the vnni arm at r={rr} w={ww}"
                    );
                }
            }

            // Q6K side: 8 seeded random weight blocks (any byte pattern
            // is a valid Q6K block) over the same activations.
            let w6: Vec<BlockQ6K> = (0..8)
                .map(|_| BlockQ6K {
                    d: f32_to_f16(0.01 + rng.random::<f32>() * 0.5),
                    ql: std::array::from_fn(|_| rng.random::<u8>()),
                    qh: std::array::from_fn(|_| rng.random::<u8>()),
                    scales: std::array::from_fn(|_| rng.random::<i8>()),
                })
                .collect();
            let v = unsafe { vec_dot_q6_k_q8_k_vnni(2048, &w6, &a0) };
            assert_eq!(
                vec_dot_q6_k_q8_k_dispatch(2048, &w6, &a0).to_bits(),
                v.to_bits(),
                "q6_k dispatch did not route the vnni arm under the probe"
            );
            let (p0, p1) = unsafe { vec_dot_q6_k_q8_k_vnni_pair(2048, &w6, &w6, &a0) };
            let (d0, d1) = vec_dot_q6_k_q8_k_dispatch_pair(2048, &w6, &w6, &a0);
            assert_eq!(d0.to_bits(), p0.to_bits());
            assert_eq!(d1.to_bits(), p1.to_bits());
        }
    }

    /// Seeded-random-fixture band arm for the vnni body vs the scalar
    /// registry twin (the decode/prefill-scale coverage lives in
    /// kernel-verify's vec_dot_q4_k_avx2_vs_scalar_registry): 8 blocks
    /// of random valid Q4_K bit patterns against a real-quantizer Q8_K
    /// activation, graded at the documented 1e-4 regression band.
    #[test]
    #[cfg(any(target_feature = "avxvnni", target_feature = "avx512vnni"))]
    fn vnni_q4_k_vs_scalar_random_fixture() {
        use rand::Rng;
        use rand::SeedableRng;
        let mut rng = rand::rngs::StdRng::seed_from_u64(0x51B11010);
        let x: Vec<BlockQ4K> = (0..8)
            .map(|_| BlockQ4K {
                d: f32_to_f16(0.01 + rng.random::<f32>() * 0.5),
                dmin: f32_to_f16(0.01 + rng.random::<f32>() * 0.5),
                scales: std::array::from_fn(|_| rng.random::<u8>()),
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
        quantize_row_q8_k(&src, &mut y);

        for k in [256, 1024, 2048] {
            let nb = k / 256;
            let scalar = vec_dot::vec_dot_q4_k_q8_k(k, &x[..nb], &y[..nb]);
            let vnni = unsafe { vec_dot_q4_k_q8_k_vnni(k, &x[..nb], &y[..nb]) };
            let mad = (scalar - vnni).abs();
            let rel = if scalar.abs() > 1e-6 {
                mad / scalar.abs()
            } else {
                mad
            };
            assert!(
                rel <= 1e-4,
                "q4_k vnni vs scalar fixture: rel={rel:.3e} exceeds the 1e-4 band"
            );
            eprintln!("q4_k vnni fixture k={k}: rel={rel:.3e}");
        }
    }

    #[test]
    fn avx2_quantize_q8_0_matches_scalar() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }

        let src: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) / 16.0).collect();

        let mut scalar_out = vec![BlockQ8_0 { d: 0, qs: [0; 32] }];
        quantize_row_q8_0(&src, &mut scalar_out);

        let mut avx2_out = vec![BlockQ8_0 { d: 0, qs: [0; 32] }];
        unsafe {
            quantize_row_q8_0_avx2(&src, &mut avx2_out);
        }

        assert_eq!(scalar_out[0].d, avx2_out[0].d, "d mismatch");
        for j in 0..32 {
            let diff = (scalar_out[0].qs[j] as i32 - avx2_out[0].qs[j] as i32).abs();
            assert!(
                diff <= 1,
                "qs[{j}]: scalar={}, avx2={}",
                scalar_out[0].qs[j],
                avx2_out[0].qs[j]
            );
        }
    }

    #[test]
    fn avx2_quantize_q8_k_matches_scalar() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }

        let src: Vec<f32> = (0..256).map(|i| (i as f32 - 128.0) / 128.0).collect();

        let mut scalar_out = vec![BlockQ8K {
            d: 0.0,
            qs: [0i8; 256],
            bsums: [0i16; 16],
        }];
        quantize_row_q8_k(&src, &mut scalar_out);

        let mut avx2_out = vec![BlockQ8K {
            d: 0.0,
            qs: [0i8; 256],
            bsums: [0i16; 16],
        }];
        unsafe {
            quantize_row_q8_k_avx2(&src, &mut avx2_out);
        }

        let d_diff = (scalar_out[0].d - avx2_out[0].d).abs();
        assert!(
            d_diff < 1e-6,
            "d mismatch: scalar={}, avx2={}",
            scalar_out[0].d,
            avx2_out[0].d
        );

        let mut max_qs_diff = 0i32;
        for j in 0..256 {
            let diff = (scalar_out[0].qs[j] as i32 - avx2_out[0].qs[j] as i32).abs();
            max_qs_diff = max_qs_diff.max(diff);
        }
        assert!(max_qs_diff <= 1, "qs max_diff={max_qs_diff}");

        for j in 0..16 {
            let diff = (scalar_out[0].bsums[j] as i32 - avx2_out[0].bsums[j] as i32).abs();
            assert!(diff <= 16, "bsums[{j}] diff={diff}");
        }
    }

    #[test]
    fn dispatch_selects_avx2() {
        let src: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) / 16.0).collect();
        let mut blocks = vec![BlockQ8_0 { d: 0, qs: [0; 32] }];
        quantize_row_q8_0(&src, &mut blocks);

        let dispatch_result = vec_dot_q8_0_q8_0_dispatch(32, &blocks, &blocks);
        let scalar_result = vec_dot::vec_dot_q8_0_q8_0(32, &blocks, &blocks);

        let diff = (dispatch_result - scalar_result).abs();
        assert!(
            diff < 0.01,
            "dispatch={dispatch_result}, scalar={scalar_result}"
        );
    }

    // -- AVX-512 real 512-bit kernel correctness -------------------------------

    #[test]
    fn avx512_q4k_matches_vnni_single_block() {
        if !is_x86_feature_detected!("avx512f")
            || !is_x86_feature_detected!("avx512bw")
            || !is_x86_feature_detected!("avx512vnni")
            || !is_x86_feature_detected!("avx512dq")
        {
            return;
        }

        for b in 0..8u8 {
            let blk = BlockQ4K {
                d: f32_to_f16(0.1 + 0.02 * b as f32),
                dmin: f32_to_f16(0.01 * b as f32),
                scales: std::array::from_fn(|i| (b.wrapping_add(i as u8 * 3)) & 63),
                qs: std::array::from_fn(|i| {
                    let lo = b.wrapping_add(i as u8) & 0x0F;
                    let hi = b.wrapping_add(i as u8).wrapping_mul(7) & 0x0F;
                    lo | (hi << 4)
                }),
            };
            let act: Vec<f32> = (0..256).map(|i| (i as f32 - 128.0) / 128.0).collect();
            let mut act_q8k = vec![BlockQ8K {
                d: 0.0,
                qs: [0i8; 256],
                bsums: [0i16; 16],
            }];
            super::super::quantize::quantize_row_q8_k(&act, &mut act_q8k);

            let vnni = unsafe { vec_dot_q4_k_q8_k_vnni(256, &[blk], &act_q8k) };
            let avx512 = unsafe { vec_dot_q4_k_q8_k_avx512(256, &[blk], &act_q8k) };

            let rel = if vnni.abs() > 0.01 {
                ((vnni - avx512) / vnni).abs()
            } else {
                (vnni - avx512).abs()
            };
            assert!(
                rel < 1e-4,
                "block {b}: vnni={vnni}, avx512={avx512}, rel_err={rel}"
            );
        }
    }

    #[test]
    fn avx512_q4k_matches_vnni_multiblock() {
        if !is_x86_feature_detected!("avx512f")
            || !is_x86_feature_detected!("avx512bw")
            || !is_x86_feature_detected!("avx512vnni")
            || !is_x86_feature_detected!("avx512dq")
        {
            return;
        }

        let blocks: Vec<BlockQ4K> = (0..8)
            .map(|b| BlockQ4K {
                d: f32_to_f16(0.05 + 0.03 * b as f32),
                dmin: f32_to_f16(0.02 * b as f32),
                scales: std::array::from_fn(|i| {
                    (b as u8).wrapping_add(i as u8).wrapping_mul(11) & 63
                }),
                qs: std::array::from_fn(|i| {
                    let lo = (b as u8).wrapping_add(i as u8).wrapping_mul(3) & 0x0F;
                    let hi = (b as u8).wrapping_add(i as u8).wrapping_mul(13) & 0x0F;
                    lo | (hi << 4)
                }),
            })
            .collect();
        let act: Vec<f32> = (0..2048).map(|i| (i as f32 - 1024.0) / 1024.0).collect();
        let mut act_q8k: Vec<BlockQ8K> = (0..8)
            .map(|_| BlockQ8K {
                d: 0.0,
                qs: [0i8; 256],
                bsums: [0i16; 16],
            })
            .collect();
        super::super::quantize::quantize_row_q8_k(&act, &mut act_q8k);

        let vnni = unsafe { vec_dot_q4_k_q8_k_vnni(2048, &blocks, &act_q8k) };
        let avx512 = unsafe { vec_dot_q4_k_q8_k_avx512(2048, &blocks, &act_q8k) };

        let rel = if vnni.abs() > 0.01 {
            ((vnni - avx512) / vnni).abs()
        } else {
            (vnni - avx512).abs()
        };
        assert!(
            rel < 1e-4,
            "multiblock: vnni={vnni}, avx512={avx512}, rel_err={rel}"
        );
    }

    #[test]
    fn avx512_q4k_dispatch_selects_512bit() {
        // Verify that when avx512 features are available the dispatch reaches the
        // 512-bit kernel (same result as vnni, which is already validated above).
        if !is_x86_feature_detected!("avx512f")
            || !is_x86_feature_detected!("avx512bw")
            || !is_x86_feature_detected!("avx512vnni")
            || !is_x86_feature_detected!("avx512dq")
        {
            return;
        }

        let blk = BlockQ4K {
            d: f32_to_f16(0.25),
            dmin: f32_to_f16(0.05),
            scales: std::array::from_fn(|i| (i as u8 * 5 + 3) & 63),
            qs: std::array::from_fn(|i| {
                let lo = (i as u8).wrapping_mul(3) & 0x0F;
                let hi = (i as u8).wrapping_mul(7) & 0x0F;
                lo | (hi << 4)
            }),
        };
        let act: Vec<f32> = (0..256).map(|i| (i as f32 - 128.0) / 128.0).collect();
        let mut act_q8k = vec![BlockQ8K {
            d: 0.0,
            qs: [0i8; 256],
            bsums: [0i16; 16],
        }];
        super::super::quantize::quantize_row_q8_k(&act, &mut act_q8k);

        let dispatch = vec_dot_q4_k_q8_k_dispatch(256, &[blk], &act_q8k);
        let avx512 = unsafe { vec_dot_q4_k_q8_k_avx512(256, &[blk], &act_q8k) };

        let diff = (dispatch - avx512).abs();
        assert!(
            diff < 1e-5,
            "dispatch={dispatch}, avx512={avx512}, diff={diff}"
        );
    }

    // -- avx512 4x4 micro-tile correctness ------------------------------------

    #[test]
    fn avx512_4x4_matches_pair_reference() {
        if !is_x86_feature_detected!("avx512f")
            || !is_x86_feature_detected!("avx512bw")
            || !is_x86_feature_detected!("avx512vnni")
            || !is_x86_feature_detected!("avx512dq")
        {
            return;
        }

        // Build 4 distinct weight blocks and 4 distinct activation blocks.
        let w_blocks: [BlockQ4K; 4] = std::array::from_fn(|w| BlockQ4K {
            d: f32_to_f16(0.1 + 0.05 * w as f32),
            dmin: f32_to_f16(0.01 * (w + 1) as f32),
            scales: std::array::from_fn(|i| (w as u8 * 7 + i as u8 * 3) & 63),
            qs: std::array::from_fn(|i| {
                let lo = (w as u8 * 5).wrapping_add(i as u8).wrapping_mul(3) & 0x0F;
                let hi = (w as u8 * 5).wrapping_add(i as u8).wrapping_mul(11) & 0x0F;
                lo | (hi << 4)
            }),
        });
        let act_f: Vec<Vec<f32>> = (0..4)
            .map(|r| {
                (0..256)
                    .map(|i| (r as f32 * 64.0 + i as f32 - 128.0) / 128.0)
                    .collect()
            })
            .collect();
        let a_blocks: Vec<Vec<BlockQ8K>> = (0..4)
            .map(|r| {
                let mut blk = vec![BlockQ8K {
                    d: 0.0,
                    qs: [0i8; 256],
                    bsums: [0i16; 16],
                }];
                super::super::quantize::quantize_row_q8_k(&act_f[r], &mut blk);
                blk
            })
            .collect();

        // Reference: 16 individual pair or single calls.
        let mut ref_results = [[0.0f32; 4]; 4];
        for r in 0..4 {
            for w in 0..4 {
                ref_results[r][w] = vec_dot_q4_k_q8_k_dispatch(256, &[w_blocks[w]], &a_blocks[r]);
            }
        }

        // AVX-512 4x4 kernel.
        let got = unsafe {
            vec_dot_q4k_q8k_avx512_4x4(
                256,
                &[w_blocks[0]],
                &[w_blocks[1]],
                &[w_blocks[2]],
                &[w_blocks[3]],
                &a_blocks[0],
                &a_blocks[1],
                &a_blocks[2],
                &a_blocks[3],
            )
        };

        for r in 0..4 {
            for w in 0..4 {
                let ref_v = ref_results[r][w];
                let got_v = got[r][w];
                let rel = if ref_v.abs() > 0.01 {
                    ((got_v - ref_v) / ref_v).abs()
                } else {
                    (got_v - ref_v).abs()
                };
                assert!(
                    rel < 1e-4,
                    "({r},{w}): ref={ref_v}, got={got_v}, rel_err={rel}"
                );
            }
        }
    }

    #[test]
    fn avx512_4x4_dispatch_matches_4x2_fallback() {
        // Validate dispatch_4x4 matches two dispatch_4x2 calls regardless of CPU.
        let w_blocks: [BlockQ4K; 4] = std::array::from_fn(|w| BlockQ4K {
            d: f32_to_f16(0.2 + 0.03 * w as f32),
            dmin: f32_to_f16(0.01),
            scales: std::array::from_fn(|i| (w * 13 + i * 7) as u8 & 63),
            qs: std::array::from_fn(|i| {
                let lo = (w as u8).wrapping_add((i as u8).wrapping_mul(5)) & 0x0F;
                let hi = (w as u8)
                    .wrapping_mul(7)
                    .wrapping_add((i as u8).wrapping_mul(3))
                    & 0x0F;
                lo | (hi << 4)
            }),
        });
        let act_f: Vec<Vec<f32>> = (0..4)
            .map(|r| {
                (0..256)
                    .map(|i| (i as f32 * (r as f32 + 1.0) - 128.0) / 256.0)
                    .collect()
            })
            .collect();
        let a_blocks: Vec<Vec<BlockQ8K>> = (0..4)
            .map(|r| {
                let mut blk = vec![BlockQ8K {
                    d: 0.0,
                    qs: [0i8; 256],
                    bsums: [0i16; 16],
                }];
                super::super::quantize::quantize_row_q8_k(&act_f[r], &mut blk);
                blk
            })
            .collect();

        // Reference via two 4x2 calls.
        let r01 = vec_dot_q4k_q8k_dispatch_4x2(
            256,
            &[w_blocks[0]],
            &[w_blocks[1]],
            &a_blocks[0],
            &a_blocks[1],
            &a_blocks[2],
            &a_blocks[3],
        );
        let r23 = vec_dot_q4k_q8k_dispatch_4x2(
            256,
            &[w_blocks[2]],
            &[w_blocks[3]],
            &a_blocks[0],
            &a_blocks[1],
            &a_blocks[2],
            &a_blocks[3],
        );
        let ref4x4 = [
            [r01[0][0], r01[0][1], r23[0][0], r23[0][1]],
            [r01[1][0], r01[1][1], r23[1][0], r23[1][1]],
            [r01[2][0], r01[2][1], r23[2][0], r23[2][1]],
            [r01[3][0], r01[3][1], r23[3][0], r23[3][1]],
        ];

        let got = vec_dot_q4k_q8k_dispatch_4x4(
            256,
            &[w_blocks[0]],
            &[w_blocks[1]],
            &[w_blocks[2]],
            &[w_blocks[3]],
            &a_blocks[0],
            &a_blocks[1],
            &a_blocks[2],
            &a_blocks[3],
        );

        for r in 0..4 {
            for w in 0..4 {
                let ref_v = ref4x4[r][w];
                let got_v = got[r][w];
                let rel = if ref_v.abs() > 0.01 {
                    ((got_v - ref_v) / ref_v).abs()
                } else {
                    (got_v - ref_v).abs()
                };
                assert!(
                    rel < 1e-4,
                    "({r},{w}): ref={ref_v}, got={got_v}, rel_err={rel}"
                );
            }
        }
    }

    // -- The AVX-512 CONSTRUCTED-COUNTEREXAMPLE PINS (2026-12-10i) -------------
    //
    // The avx512 SINGLE is a DISTINCT f32 fold, a FOURTH class next to
    // the scalar twin / the avx2-twin+translation / the vnni bodies:
    // per-block sumi is fmadd'd into TWO PARITY-SPLIT accumulators
    // acc0/acc1 over the 2-way-unrolled block loop (even-index blocks
    // -> acc0, odd -> acc1; the odd tail folds into acc0), one
    // horizontal hsum epilogue -- while the MINS epilogue is the vnni
    // class (sequential mins_total chain, ONE final subtract). The
    // BOTH-DIRECTION pins below are the fishtank probe's measured
    // findings, codified: CE-1/CE-2 (the parity split keeps a
    // zero-weight-class block's "+1" OUT of the k-magnitude lanes'
    // accumulator: avx512 1.0 where scalar=1.0 but twin/translation/
    // vnni all 0.0 -- same VALUE as scalar by a DIFFERENT mechanism)
    // and CE-3 (the inversion: the epsilon lands INSIDE the +K
    // accumulator and the parity split absorbs it: avx512/dispatch
    // 0.0 while scalar/twin/translation/vnni all 1.0) plus the
    // mins interplay (CE-4/5/6: parity does NOT touch the sequential
    // mins chain; avx512 tracks the vnni column). The 4x4
    // micro-tile is pinned BIT-IDENTICAL per output to the vnni
    // single (the probe measured 0/2048 bit flips at k={256,4096});
    // the pins below assert all 16 padded-row outputs == the
    // per-pair vnni bits on every CE input.
    //
    // CALIBRATION REFERENCE: the fishtank probe byte-dumps
    // (/tmp/q4k512-pins-bytes.txt; 6 canonical INPUT-BYTES sections)
    // were produced from EXACTLY these q4k_ce_block/q4k_ce_act
    // constructions -- the executed-on-fishtank cross-check reruns
    // them. The tests compile ONLY on avx512 build hosts (the
    // 689a8c1 lesson: never reference the arms where they do not
    // exist, never run them vacuously) and a companion test prints a
    // LOUD skip on x86_64 hosts without the feature set.

    #[cfg(all(
        target_arch = "x86_64",
        not(all(
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vnni",
            target_feature = "avx512dq"
        ))
    ))]
    #[test]
    fn avx512_q4_k_pins_loud_skip() {
        eprintln!(
            "SKIP: avx512_q4_k parity-class/min pins -- build lacks \
             avx512f/bw/vnni/dq target features (the pins are dead code \
             here by design)"
        );
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vnni",
        target_feature = "avx512dq"
    ))]
    mod avx512_pins {
        use super::*;

        fn zero_block_row(nb: usize) -> Vec<BlockQ4K> {
            vec![
                BlockQ4K {
                    d: f32_to_f16(1.0),
                    dmin: f32_to_f16(0.0),
                    scales: [0u8; 12],
                    qs: [0u8; 128],
                };
                nb
            ]
        }

        fn zero_act_row(nb: usize) -> Vec<BlockQ8K> {
            vec![
                BlockQ8K {
                    d: 1.0,
                    qs: [0i8; 256],
                    bsums: [0i16; 16]
                };
                nb
            ]
        }

        /// One CE evaluated on every arm: scalar twin, avx2 twin,
        /// translation, vnni, avx512 single, dispatch (the cfg set
        /// guarantees dispatch routes the avx512 single), and the 4x4
        /// micro-tile padded with zero rows -- asserting the per-arm
        /// expected BITS from the fishtank pins and the all-16
        /// 4x4==vnni bit-identity.
        fn ce_pins(
            n: usize,
            x: &[BlockQ4K],
            y: &[BlockQ8K],
            scalar_e: f32,
            twin_e: f32,
            vnni_e: f32,
            avx512_e: f32,
        ) {
            let scalar = vec_dot::vec_dot_q4_k_q8_k(n, x, y);
            let twin = unsafe { vec_dot_q4_k_q8_k_avx2(n, x, y) };
            let translation =
                unsafe { super::super::super::quants_llama::ggml_vec_dot_q4_k_q8_k(n, x, y) };
            let vnni = unsafe { vec_dot_q4_k_q8_k_vnni(n, x, y) };
            let a512 = unsafe { vec_dot_q4_k_q8_k_avx512(n, x, y) };
            let dispatch = vec_dot_q4_k_q8_k_dispatch(n, x, y);

            assert_eq!(scalar.to_bits(), scalar_e.to_bits(), "scalar arm");
            assert_eq!(twin.to_bits(), twin_e.to_bits(), "avx2 twin arm");
            assert_eq!(
                translation.to_bits(),
                twin_e.to_bits(),
                "translation arm (bit-identical to the twin)"
            );
            assert_eq!(vnni.to_bits(), vnni_e.to_bits(), "vnni arm");
            assert_eq!(a512.to_bits(), avx512_e.to_bits(), "avx512 arm");
            assert_eq!(
                dispatch.to_bits(),
                a512.to_bits(),
                "dispatch routes the avx512 single under the avx512 cfg"
            );

            let nb = n / 256;
            let z = zero_block_row(nb);
            let za = zero_act_row(nb);
            let w = [x.to_vec(), z.clone(), z.clone(), z.clone()];
            let a = [y.to_vec(), za.clone(), za.clone(), za.clone()];
            let a44 = unsafe {
                vec_dot_q4k_q8k_avx512_4x4(
                    n, &w[0], &w[1], &w[2], &w[3], &a[0], &a[1], &a[2], &a[3],
                )
            };
            let d44 = vec_dot_q4k_q8k_dispatch_4x4(
                n, &w[0], &w[1], &w[2], &w[3], &a[0], &a[1], &a[2], &a[3],
            );
            for r in 0..4usize {
                for c in 0..4usize {
                    let v = unsafe { vec_dot_q4_k_q8_k_vnni(n, &w[c], &a[r]) };
                    assert_eq!(
                        a44[r][c].to_bits(),
                        v.to_bits(),
                        "CE 4x4[r={r}][c={c}] != vnni per-pair bits"
                    );
                    assert_eq!(
                        d44[r][c].to_bits(),
                        a44[r][c].to_bits(),
                        "dispatch_4x4[r={r}][c={c}] != avx512_4x4 bits"
                    );
                }
            }
        }

        /// The PARITY class, both directions (fishtank pins CE-1/CE-2/CE-3):
        /// CE-1 (odd nb=3, the in-tree lane CE input; parity puts b's +1
        /// in acc1, away from the +/-K block a/c pair) and CE-2 (even
        /// nb=4, same layout padded with a zero block): scalar 1.0 /
        /// twin+translation+vnni 0.0 / avx512 1.0. CE-3 inverts it (b's
        /// epsilon lands WITH the +K block in acc0: the parity split
        /// absorbs it): scalar 1.0 / twin+translation+vnni 1.0 /
        /// avx512 0.0.
        #[test]
        fn avx512_q4_k_parity_class_pins() {
            let a = q4k_ce_block(1.0, |e| match e {
                0 => 7,
                8 => 7,
                _ => 0,
            });
            let act_a = q4k_ce_act(18944.0, |e| match e {
                0 => 127,
                8 => -127,
                _ => 0,
            });
            let b = q4k_ce_block(1.0, |e| match e {
                0 => 1,
                _ => 0,
            });
            let act_b = q4k_ce_act(1.0, |e| match e {
                0 => 1,
                _ => 0,
            });
            let c = q4k_ce_block(1.0, |e| match e {
                0 => 7,
                8 => 7,
                _ => 0,
            });
            let act_c = q4k_ce_act(18944.0, |e| match e {
                0 => -127,
                8 => 127,
                _ => 0,
            });
            let z = q4k_ce_block(1.0, |_| 0);
            let za = q4k_ce_act(1.0, |_| 0);

            ce_pins(
                768,
                &[a.clone(), b.clone(), c.clone()],
                &[act_a.clone(), act_b.clone(), act_c.clone()],
                1.0,
                0.0,
                0.0,
                1.0,
            );
            ce_pins(
                1024,
                &[a.clone(), b.clone(), c.clone(), z.clone()],
                &[act_a.clone(), act_b.clone(), act_c.clone(), za.clone()],
                1.0,
                0.0,
                0.0,
                1.0,
            );
            ce_pins(
                1024,
                &[a, c, b, z],
                &[act_a, act_c, act_b, za],
                1.0,
                1.0,
                1.0,
                0.0,
            );
        }

        /// The MINS interplay (fishtank pins CE-4/CE-5/CE-6): the parity
        /// split does NOT touch the mins chain (avx512 shares the vnni
        /// sequential mins_total + one final subtract on every input):
        /// CE-4 (the in-tree mins-chain CE: scalar -4.0 / SIMD -2.0),
        /// CE-5 (the in-tree vnni mins SUB-class: scalar -4.0 / twin
        /// 0.0 / vnni -4.0 -- avx512 keeps the vnni column), CE-6 (the
        /// parity x mins interplay: all arms -4.0).
        #[test]
        fn avx512_q4_k_mins_interplay_pins() {
            // CE-4/CE-6 share the mins+pair block set.
            let m_scales = {
                let mut s = [0u8; 12];
                s[4] = 1; // mn0 = 1
                s
            };
            let mut block_m = q4k_ce_block(1.0, |_| 0);
            block_m.dmin = f32_to_f16(1.0);
            block_m.scales = m_scales;
            let mut act_m = q4k_ce_act(1.0, |_| 0);
            act_m.bsums[0] = 2;

            let a = q4k_ce_block(1.0, |e| match e {
                0 => 1,
                _ => 0,
            });
            let act_a = q4k_ce_act(8388609.0, |e| match e {
                0 => 4,
                _ => 0,
            });
            let b = q4k_ce_block(1.0, |e| match e {
                4 => 1,
                _ => 0,
            });
            let act_b = q4k_ce_act(-8388609.0, |e| match e {
                4 => 4,
                _ => 0,
            });

            // CE-5's four mins-only blocks. b1's mn0=2 (scales[4]) rides in
            // the tuple; the probe's INPUT BYTES 5 w[0] is the calibration.
            let mins_only = |(s_bytes, bsum_g, bsum_v, act_d): ([u8; 12], usize, i16, f32)| {
                let mut blk = q4k_ce_block(1.0, |_| 0);
                blk.dmin = f32_to_f16(1.0);
                blk.scales = s_bytes;
                let mut act = q4k_ce_act(act_d, |_| 0);
                act.bsums[bsum_g] = bsum_v;
                (blk, act)
            };
            let mut s1 = [0u8; 12];
            s1[4] = 2; // mn0 = 2
            let (b1, a1) = mins_only((s1, 0, 2, 8388609.0));
            let mut s2 = [0u8; 12];
            s2[6] = 1; // mn2 = 1
            let (b2, a2) = mins_only((s2, 4, 2, 1.0));
            let mut s3 = [0u8; 12];
            s3[8] = 0x10; // (scales[8]>>4)&0xF = 1 -> mn4 = 1
            let (b3, a3) = mins_only((s3, 8, -2, 1.0));
            let mut s4 = [0u8; 12];
            s4[10] = 0x20; // (scales[10]>>4)&0xF = 2 -> mn6 = 2
            let (b4, a4) = mins_only((s4, 12, -2, 8388609.0));

            ce_pins(
                768,
                &[block_m.clone(), a.clone(), b.clone()],
                &[act_m.clone(), act_a.clone(), act_b.clone()],
                -4.0,
                -2.0,
                -2.0,
                -2.0,
            );
            ce_pins(
                1024,
                &[b1, b2, b3, b4],
                &[a1, a2, a3, a4],
                -4.0,
                0.0,
                -4.0,
                -4.0,
            );
            ce_pins(
                1024,
                &[block_m, a, b2, b],
                &[act_m, act_a, a2, act_b],
                -4.0,
                -4.0,
                -4.0,
                -4.0,
            );
        }
    }

    // -- gemm_q4k_8x8 tests ---------------------------------------------------

    #[test]
    fn gemm_q4k_8x8_scalar_output_size() {
        use crate::ggml::repack::{quantize_mat_q8k_4x8, repack_q4k_to_q4kx8};
        let k = 256usize;
        let nr = 4usize;
        let nc = 8usize;
        let nb = k / 256;

        let src_blocks: Vec<super::super::blocks::BlockQ4K> = (0..nc * nb)
            .map(|r| {
                let d = 0.5 + (r as f32) * 0.1;
                let mut b = super::super::blocks::BlockQ4K {
                    d: f32_to_f16(d),
                    dmin: f32_to_f16(0.0),
                    scales: [0u8; 12],
                    qs: [0x44u8; 128],
                };
                b.scales[0] = 1;
                b.scales[1] = 1;
                b.scales[2] = 1;
                b.scales[3] = 1;
                b.scales[8] = 1;
                b.scales[9] = 1;
                b.scales[10] = 1;
                b.scales[11] = 1;
                b
            })
            .collect();

        let a_flat: Vec<f32> = (0..nr * k)
            .map(|i| ((i as f32) * 0.001 - 0.1).clamp(-0.5, 0.5))
            .collect();

        let packed_w = repack_q4k_to_q4kx8(&src_blocks, nc, nb);
        let packed_a = quantize_mat_q8k_4x8(&a_flat, nr, k);
        let mut output = vec![0.0f32; nr * nc];

        super::gemm_q4k_8x8_scalar(nb, &packed_w, &packed_a, &mut output, nr, nc);

        assert_eq!(output.len(), nr * nc);
        let all_finite = output.iter().all(|x| x.is_finite());
        assert!(all_finite, "output contains non-finite values");
    }

    #[test]
    fn gemm_q4k_8x8_scalar_matches_per_row_dot() {
        use crate::ggml::repack::{quantize_mat_q8k_4x8, repack_q4k_to_q4kx8};
        use crate::quantized::{q4k_dot_block, Q4K_BLOCK_BYTES};

        let k = 256usize;
        let nr = 4usize;
        let nc = 8usize;
        let nb = 1;

        let src_blocks: Vec<super::super::blocks::BlockQ4K> = (0..nc * nb)
            .map(|r| {
                use super::super::blocks::BlockQ4K;
                let d = 0.1 + (r as f32) * 0.05;
                let dmin = 0.02f32;
                let mut b = BlockQ4K {
                    d: f32_to_f16(d),
                    dmin: f32_to_f16(dmin),
                    scales: [0u8; 12],
                    qs: [0u8; 128],
                };
                for q in b.qs.iter_mut() {
                    *q = ((r * 3 + 7) % 16) as u8 | (((r * 5 + 3) % 16) as u8) << 4;
                }
                b.scales[0] = 8;
                b.scales[1] = 8;
                b.scales[2] = 8;
                b.scales[3] = 8;
                b.scales[4] = 4;
                b.scales[5] = 4;
                b.scales[6] = 4;
                b.scales[7] = 4;
                b.scales[8] = 8;
                b.scales[9] = 8;
                b.scales[10] = 8;
                b.scales[11] = 8;
                b
            })
            .collect();

        let a_flat: Vec<f32> = (0..nr * k)
            .map(|i| (i as f32 - (nr * k / 2) as f32) / (nr * k) as f32)
            .collect();

        // Reference: per-row scalar dot product
        let b_bytes: Vec<u8> = unsafe {
            std::slice::from_raw_parts(
                src_blocks.as_ptr() as *const u8,
                src_blocks.len() * Q4K_BLOCK_BYTES,
            )
            .to_vec()
        };
        let mut ref_out = vec![0.0f32; nr * nc];
        for m in 0..nr {
            let a_row = &a_flat[m * k..(m + 1) * k];
            for j in 0..nc {
                let blk_bytes = &b_bytes[j * Q4K_BLOCK_BYTES..(j + 1) * Q4K_BLOCK_BYTES];
                ref_out[m * nc + j] = q4k_dot_block(blk_bytes, a_row);
            }
        }

        // GEMM path
        let packed_w = repack_q4k_to_q4kx8(&src_blocks, nc, nb);
        let packed_a = quantize_mat_q8k_4x8(&a_flat, nr, k);
        let mut got_out = vec![0.0f32; nr * nc];
        super::gemm_q4k_8x8_scalar(nb, &packed_w, &packed_a, &mut got_out, nr, nc);

        // Allow generous tolerance due to quantization in both paths
        for m in 0..nr {
            for j in 0..nc {
                let r = ref_out[m * nc + j];
                let g = got_out[m * nc + j];
                let rel = if r.abs() > 0.001 {
                    ((g - r) / r).abs()
                } else {
                    (g - r).abs()
                };
                assert!(
                    rel < 0.15,
                    "({m},{j}): ref={r:.4}, got={g:.4}, rel={rel:.4}"
                );
            }
        }
    }
}
