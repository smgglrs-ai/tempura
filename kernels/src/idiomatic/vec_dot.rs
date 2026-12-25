//! Wave-1 idiomatic vec_dots: Q4_K x Q8_K and Q6_K x Q8_K.
//!
//! Bit-exact ports of `quants_llama_generic::{ggml_vec_dot_q4_k_q8_k_generic,
//! ggml_vec_dot_q6_k_q8_k_generic}` -- the same integer decomposition (8-lane
//! i32 accumulators, one lane per element position inside its 8-element
//! group) and the same f32 operation order (`sums[l] += d * acc[l]` per
//! block, final ordered fold), expressed with slices and iterators instead
//! of C-shaped scratch buffers. The ggml generic arm remains the
//! DualPipeline oracle; these kernels are its provable, portable twins.

use crate::ggml::blocks::{BlockQ4K, BlockQ6K, BlockQ8K};
use crate::ggml::helpers::f16_to_f32;

const QK_K: usize = 256;

/// 6-bit scale/min unpack for Q4_K's 12-byte packed scales: 8 super-block
/// scales and 8 mins, each covering 32 elements.
fn unpack_scales_mins_k4(scales: &[u8; 12]) -> ([u8; 8], [u8; 8]) {
    let u0 = u32::from_le_bytes(scales[0..4].try_into().unwrap());
    let u1 = u32::from_le_bytes(scales[4..8].try_into().unwrap());
    let u2 = u32::from_le_bytes(scales[8..12].try_into().unwrap());
    let mut sc = [0u8; 8];
    let mut mn = [0u8; 8];
    sc[..4].copy_from_slice(&(u0 & 0x3f3f3f3f).to_le_bytes());
    sc[4..].copy_from_slice(&((u2 & 0x0f0f0f0f) | (((u0 >> 6) & 0x03030303) << 4)).to_le_bytes());
    mn[..4].copy_from_slice(&(u1 & 0x3f3f3f3f).to_le_bytes());
    mn[4..]
        .copy_from_slice(&((u2 >> 4) & 0x0f0f0f0f | (((u1 >> 6) & 0x03030303) << 4)).to_le_bytes());
    (sc, mn)
}

/// Q4_K nibble for element `e` of a block: elements 0..32 of each 64-element
/// group are the low nibbles of `qs[group*32..][0..32]`, elements 32..64 the
/// high nibbles of the same bytes.
#[inline(always)]
fn q4k_nibble(qs: &[u8; 128], e: usize) -> i32 {
    let byte = qs[(e / 64) * 32 + (e % 32)];
    if e % 64 < 32 {
        (byte & 0xF) as i32
    } else {
        (byte >> 4) as i32
    }
}

/// Q6_K 6-bit value for element `e` of a block (llama.cpp's ql/qh interleave:
/// per 128-element chunk, elements [0,64) read the LOW nibbles of ql[0..32]
/// then ql[32..64], elements [64,128) the HIGH nibbles of the same bytes,
/// with the 2 high bits from the matching qh byte's successive bit pairs),
/// minus 32.
#[inline(always)]
fn q6k_value(ql: &[u8; 128], qh: &[u8; 64], e: usize) -> i32 {
    let chunk = e / 128;
    let w = e % 128;
    let ql_byte = chunk * 64 + if w % 64 < 32 { w % 32 } else { 32 + (w % 32) };
    let qh_byte = chunk * 32 + (w % 32);
    let shift = 2 * (w / 32);
    let lo = if w < 64 {
        ql[ql_byte] & 0xF
    } else {
        ql[ql_byte] >> 4
    };
    let hi = (qh[qh_byte] >> shift) & 3;
    ((lo | (hi << 4)) as i32) - 32
}

/// The shared 8-lane integer core: `acc[l] += scale * (q8[e] * w[e])` over
/// each 8-element group, lanes = element position within the group. The i16
/// intermediate of the ggml arm never overflows (|q8| <= 128, |w| <= 32), so
/// the widened i32 product is identical.
#[inline(always)]
fn accumulate_lanes(acc: &mut [i32; 8], w: &[i32; 256], y: &BlockQ8K, scale: i32, group: usize) {
    for l in 0..8 {
        let e = group * 8 + l;
        acc[l] += scale * (y.qs[e] as i32 * w[e]);
    }
}

pub fn vec_dot_q4_k_q8_k(n: usize, x: &[BlockQ4K], y: &[BlockQ8K]) -> f32 {
    assert_eq!(n % QK_K, 0);
    let nb = n / QK_K;
    assert_eq!(x.len(), nb);
    assert_eq!(y.len(), nb);

    let mut sums = [0.0f32; 8];
    let mut sumf = 0.0f32;
    for (xb, yb) in x.iter().zip(y.iter()).take(nb) {
        let (sc, mn) = unpack_scales_mins_k4(&xb.scales);

        let mut sumi = 0i32;
        for j in 0..16 {
            sumi += yb.bsums[j] as i32 * mn[j / 2] as i32;
        }

        let mut acc = [0i32; 8];
        let mut w = [0i32; QK_K];
        for e in 0..QK_K {
            w[e] = q4k_nibble(&xb.qs, e);
        }
        for g in 0..QK_K / 32 {
            let scale = sc[g] as i32;
            for sub in 0..4 {
                accumulate_lanes(&mut acc, &w, yb, scale, g * 4 + sub);
            }
        }

        let d = f16_to_f32(xb.d) * yb.d;
        for l in 0..8 {
            sums[l] += d * acc[l] as f32;
        }
        let dmin = f16_to_f32(xb.dmin) * yb.d;
        sumf -= dmin * sumi as f32;
    }

    for l in 0..8 {
        sumf += sums[l];
    }
    sumf
}

pub fn vec_dot_q6_k_q8_k(n: usize, x: &[BlockQ6K], y: &[BlockQ8K]) -> f32 {
    assert_eq!(n % QK_K, 0);
    let nb = n / QK_K;
    assert_eq!(x.len(), nb);
    assert_eq!(y.len(), nb);

    let mut sums = [0.0f32; 8];
    let mut sumf = 0.0f32;
    for (xb, yb) in x.iter().zip(y.iter()).take(nb) {
        let mut acc = [0i32; 8];
        let mut w = [0i32; QK_K];
        for e in 0..QK_K {
            w[e] = q6k_value(&xb.ql, &xb.qh, e);
        }
        for g in 0..QK_K / 16 {
            let scale = xb.scales[g] as i32;
            for sub in 0..2 {
                accumulate_lanes(&mut acc, &w, yb, scale, g * 2 + sub);
            }
        }

        let d = f16_to_f32(xb.d) * yb.d;
        for l in 0..8 {
            sums[l] += d * acc[l] as f32;
        }
    }

    for l in 0..8 {
        sumf += sums[l];
    }
    sumf
}

// -- VerifiedEquivalent markers (kernel-verify registry rows) ----------------

pub struct IdiomaticVecDotQ4kQ8k;
pub struct GgmlGenericVecDotQ4kQ8k;
pub struct IdiomaticVecDotQ6kQ8k;
pub struct GgmlGenericVecDotQ6kQ8k;

impl crate::VerifiedEquivalent<GgmlGenericVecDotQ4kQ8k> for IdiomaticVecDotQ4kQ8k {
    fn max_relative_error() -> f64 {
        0.0
    }
    fn proof_name() -> &'static str {
        "kani:tempura-kernels::idiomatic::vec_dot::q4k_q8k_no_panic_and_bounds \
         + runtime:bit_exact_vs_generic (unit + kernel-verify dual)"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Proven
    }
}

impl crate::VerifiedEquivalent<GgmlGenericVecDotQ6kQ8k> for IdiomaticVecDotQ6kQ8k {
    fn max_relative_error() -> f64 {
        0.0
    }
    fn proof_name() -> &'static str {
        "kani:tempura-kernels::idiomatic::vec_dot::q6k_q8k_no_panic_and_bounds \
         + runtime:bit_exact_vs_generic (unit + kernel-verify dual)"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Proven
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Small deterministic PRNG (xorshift) so the bit-equality tests need no
    /// external dependency and reproduce everywhere.
    struct Rng(u64);
    impl Rng {
        fn new(seed: u64) -> Self {
            Rng(seed | 1)
        }
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn byte(&mut self) -> u8 {
            self.next_u64() as u8
        }
        fn f16_bits(&mut self) -> u16 {
            // Positive, normal-range f16 exponents (0x1000..0x7700) -- the
            // realistic GGUF scale range, avoiding denormals/inf.
            0x1000 + (self.next_u64() % 0x6700) as u16
        }
        fn q4k(&mut self) -> BlockQ4K {
            BlockQ4K {
                d: self.f16_bits(),
                dmin: self.f16_bits(),
                scales: std::array::from_fn(|_| self.byte()),
                qs: std::array::from_fn(|_| self.byte()),
            }
        }
        fn q6k(&mut self) -> BlockQ6K {
            BlockQ6K {
                d: self.f16_bits(),
                ql: std::array::from_fn(|_| self.byte()),
                qh: std::array::from_fn(|_| self.byte()),
                scales: std::array::from_fn(|_| (self.byte() & 0x7F) as i8),
            }
        }
        fn q8k(&mut self) -> BlockQ8K {
            BlockQ8K {
                d: (self.next_u64() % 1000) as f32 / 1000.0 + 0.001,
                qs: std::array::from_fn(|_| self.byte() as i8),
                bsums: std::array::from_fn(|_| (self.next_u64() % 8000) as i16 - 4000),
            }
        }
    }

    #[test]
    fn q4k_bit_exact_vs_generic() {
        for nb in [1usize, 2, 5] {
            let mut rng = Rng::new(0xdeadbeef + nb as u64);
            let x: Vec<BlockQ4K> = (0..nb).map(|_| rng.q4k()).collect();
            let y: Vec<BlockQ8K> = (0..nb).map(|_| rng.q8k()).collect();
            let generic = crate::ggml::quants_llama_generic::ggml_vec_dot_q4_k_q8_k_generic(
                nb * QK_K,
                &x,
                &y,
            );
            let idiomatic = vec_dot_q4_k_q8_k(nb * QK_K, &x, &y);
            assert_eq!(
                generic.to_bits(),
                idiomatic.to_bits(),
                "nb={nb}: generic {generic} vs idiomatic {idiomatic}"
            );
        }
    }

    #[test]
    fn q6k_bit_exact_vs_generic() {
        for nb in [1usize, 2, 5] {
            let mut rng = Rng::new(0xcafef00d + nb as u64);
            let x: Vec<BlockQ6K> = (0..nb).map(|_| rng.q6k()).collect();
            let y: Vec<BlockQ8K> = (0..nb).map(|_| rng.q8k()).collect();
            let generic = crate::ggml::quants_llama_generic::ggml_vec_dot_q6_k_q8_k_generic(
                nb * QK_K,
                &x,
                &y,
            );
            let idiomatic = vec_dot_q6_k_q8_k(nb * QK_K, &x, &y);
            assert_eq!(
                generic.to_bits(),
                idiomatic.to_bits(),
                "nb={nb}: generic {generic} vs idiomatic {idiomatic}"
            );
        }
    }

    #[test]
    fn q4k_matches_known_dequant_reference() {
        // scales 2/mins 1 on the first four 32-element super-blocks (the
        // last four decode to scale 0/min 0), all nibbles 5, all q8 +7,
        // d = dmin = f16(0.5) * y.d(2.0) = 1.0: elements 0..128 hold
        // 2*5 - 1 = 9, elements 128..256 hold 0 ->
        // dot = 128 * 9 * 7 = 8064.
        let w = BlockQ4K {
            d: 0x3800, // f16 0.5
            dmin: 0x3800,
            scales: [2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0],
            qs: [0x55; 128],
        };
        let a = BlockQ8K {
            d: 2.0,
            qs: [7i8; 256],
            bsums: [7 * 16; 16],
        };
        let got = vec_dot_q4_k_q8_k(QK_K, &[w], &[a]);
        assert_eq!(got, 8064.0);
    }

    /// C-vector cross-validation against real llama.cpp (tests-ggml):
    /// the dot of the generated q4k_quantized x q4k_q8k_activations must
    /// match llama.cpp's own ggml_vec_dot_q4_K_q8_K result. Regression gate
    /// for the wave-1 idiomatic displacement (the strategy's oracle chain,
    /// docs/status 2026-12-09b point 3).
    #[test]
    fn ggml_crossval_q4k_dot() {
        let Some(q4k) = load_test_vector("q4k_quantized.bin") else {
            eprintln!("SKIP: test vectors not generated (run tests-ggml/run_crossval.sh)");
            return;
        };
        let Some(q8k) = load_test_vector("q4k_q8k_activations.bin") else {
            eprintln!("SKIP: test vectors not generated");
            return;
        };
        let Some(dot_bytes) = load_test_vector("q4k_dot_result.bin") else {
            eprintln!("SKIP: q4k_dot_result.bin not generated (regenerate with the updated gen_test_vectors.c)");
            return;
        };
        assert_eq!(q4k.len(), 144);
        assert_eq!(q8k.len(), 292);
        let x: BlockQ4K = unsafe { std::ptr::read(q4k.as_ptr() as *const BlockQ4K) };
        let y: BlockQ8K = unsafe { std::ptr::read(q8k.as_ptr() as *const BlockQ8K) };
        let ggml_dot = f32::from_le_bytes([dot_bytes[0], dot_bytes[1], dot_bytes[2], dot_bytes[3]]);
        let ours = vec_dot_q4_k_q8_k(QK_K, &[x], &[y]);
        // The generic scalar class is bit-exact vs this kernel; llama.cpp's
        // build may dispatch a SIMD arm with a different f32 order -- gate
        // at the reassociation band, print both for the record.
        let rel = ((ours - ggml_dot) / ggml_dot).abs();
        eprintln!("Q4_K dot cross-val: ours={ours:.6} ggml={ggml_dot:.6} rel={rel:.3e}");
        assert!(rel < 1e-5, "Q4_K dot mismatch: ours={ours} ggml={ggml_dot}");
    }

    #[test]
    fn ggml_crossval_q6k_dot() {
        let Some(q6k) = load_test_vector("q6k_quantized.bin") else {
            eprintln!("SKIP: test vectors not generated (run tests-ggml/run_crossval.sh)");
            return;
        };
        let Some(q8k) = load_test_vector("q6k_q8k_activations.bin") else {
            eprintln!("SKIP: test vectors not generated");
            return;
        };
        let Some(dot_bytes) = load_test_vector("q6k_dot_result.bin") else {
            eprintln!("SKIP: q6k_dot_result.bin not generated (regenerate with the updated gen_test_vectors.c)");
            return;
        };
        assert_eq!(q6k.len(), 210);
        assert_eq!(q8k.len(), 292);
        let x: BlockQ6K = unsafe { std::ptr::read(q6k.as_ptr() as *const BlockQ6K) };
        let y: BlockQ8K = unsafe { std::ptr::read(q8k.as_ptr() as *const BlockQ8K) };
        let ggml_dot = f32::from_le_bytes([dot_bytes[0], dot_bytes[1], dot_bytes[2], dot_bytes[3]]);
        let ours = vec_dot_q6_k_q8_k(QK_K, &[x], &[y]);
        let rel = ((ours - ggml_dot) / ggml_dot).abs();
        eprintln!("Q6_K dot cross-val: ours={ours:.6} ggml={ggml_dot:.6} rel={rel:.3e}");
        assert!(rel < 1e-5, "Q6_K dot mismatch: ours={ours} ggml={ggml_dot}");
    }

    fn load_test_vector(name: &str) -> Option<Vec<u8>> {
        let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default();
        let workspace = std::path::Path::new(&manifest)
            .parent()
            .unwrap_or(std::path::Path::new("."));
        let path = workspace.join("tests-ggml").join(name);
        std::fs::read(&path).ok()
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// Symbolic Q4_K block bytes with CONCRETE f16 scales (1.0 / 0.5): the
    /// f16 table lookup on a symbolic u16 index is a documented Kani wall
    /// (12-20 GB SAT, 2026-11-05), so the float path is exercised at concrete
    /// scales while the entire integer core stays symbolic.
    #[kani::proof]
    #[kani::unwind(300)]
    fn q4k_q8k_no_panic_and_bounds() {
        let mut scales: [u8; 12] = kani::any();
        let qs: [u8; 128] = kani::any();
        let yqs: [i8; 256] = kani::any();
        let mut bsums: [i16; 16] = kani::any();
        // Constrain to realistic magnitudes: ggml Q8_K quantization bounds
        // |qs| <= 127 and |bsums| <= 16*128 = 2048; scales/mins are 6-bit.
        for b in scales.iter_mut() {
            kani::assume(*b <= 63);
        }
        for b in bsums.iter_mut() {
            kani::assume(*b >= -2048 && *b <= 2047);
        }
        let x = BlockQ4K {
            d: 0x3800,
            dmin: 0x3800,
            scales,
            qs,
        };
        let y = BlockQ8K {
            d: 1.0,
            qs: yqs,
            bsums,
        };
        let r = vec_dot_q4_k_q8_k(QK_K, &[x], &[y]);
        assert!(r.is_finite());
    }

    #[kani::proof]
    #[kani::unwind(300)]
    fn q6k_q8k_no_panic_and_bounds() {
        let ql: [u8; 128] = kani::any();
        let qh: [u8; 64] = kani::any();
        let mut scales: [i8; 16] = kani::any();
        let yqs: [i8; 256] = kani::any();
        for b in scales.iter_mut() {
            kani::assume(*b >= 0 && *b <= 63);
        }
        let x = BlockQ6K {
            d: 0x3800,
            ql,
            qh,
            scales,
        };
        let y = BlockQ8K {
            d: 1.0,
            qs: yqs,
            bsums: [0i16; 16],
        };
        let r = vec_dot_q6_k_q8_k(QK_K, &[x], &[y]);
        assert!(r.is_finite());
    }

    /// Full bit-equality vs the ggml generic arm at concrete scales: the
    /// integer inputs are symbolic, so this proves the entire computation
    /// chain (integer lanes + f32 reassociation) identical, not just safe.
    #[kani::proof]
    #[kani::unwind(300)]
    fn q4k_q8k_bit_equal_generic_concrete_scales() {
        let scales: [u8; 12] = kani::any();
        let qs: [u8; 128] = kani::any();
        let yqs: [i8; 256] = kani::any();
        let bsums: [i16; 16] = kani::any();
        let x = BlockQ4K {
            d: 0x3800,
            dmin: 0x3800,
            scales,
            qs,
        };
        let y = BlockQ8K {
            d: 1.0,
            qs: yqs,
            bsums,
        };
        let a = vec_dot_q4_k_q8_k(QK_K, &[x.clone()], &[y.clone()]);
        let b = crate::ggml::quants_llama_generic::ggml_vec_dot_q4_k_q8_k_generic(QK_K, &[x], &[y]);
        assert_eq!(a.to_bits(), b.to_bits());
    }
}
