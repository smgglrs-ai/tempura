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
            sumi2 += y[ib].qs[j + QK / 2] as i32 * KVALUES_IQ4NL[(x[ib].qs[j] >> 4) as usize] as i32;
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

#[cfg(test)]
mod tests_support {
    use super::super::blocks::{BlockIQ4NL, BlockIQ4XS, BlockQ8K, BlockQ8_0};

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
}

#[cfg(test)]
mod tests {
    use super::super::blocks::{BlockIQ4NL, BlockIQ4XS, BlockQ8K, BlockQ8_0};
    use super::tests_support::{make_iq4nl, make_iq4xs, make_q8_0, make_q8k, Rng};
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
}

/// Release-mode perf probe, the ggml/bench.rs convention:
/// cargo test --package tempura-kernels --release --lib -- --ignored --nocapture bench_iq4_round3
///
/// NEON vs the scalar registry at decode shapes, single-threaded direct
/// kernel calls (no pool). GB/s = weight-block bytes per dot / time
/// (IQ4_NL 18 B/32 elems, IQ4_XS 136 B/256 elems).
#[cfg(test)]
mod bench_iq4_round3 {
    use super::super::blocks::{BlockIQ4NL, BlockIQ4XS, BlockQ8K, BlockQ8_0};
    use super::tests_support::{make_iq4nl, make_iq4xs, make_q8_0, make_q8k, Rng};
    use super::{vec_dot_iq4_nl_q8_0_best, vec_dot_iq4_xs_q8_k_best};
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
    fn bench_iq4_round3() {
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
        }
    }
}
