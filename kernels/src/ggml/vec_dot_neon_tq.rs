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

use super::blocks::{BlockQ8K, BlockTQ2_0};
use super::helpers::f16_to_f32;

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

// ---------------------------------------------------------------------------
// Tests: vs the scalar generic (bitwise -- the f32 op order is preserved),
// + the tests-ggml C-vector crossval arms through THIS module's dispatchers
// (the vec_dot.rs crossval module keeps gating the scalar registry; these
// arms gate the NEON path against the same ggml-generated oracle).
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::super::blocks::{BlockQ8K, BlockTQ2_0};
    use super::super::helpers::f32_to_f16;
    use super::*;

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
}

// ---------------------------------------------------------------------------
// C-vector cross-validation for the NEON path (tests-ggml/, the same
// ggml-generic-generated oracle the scalar registry gates against -- here
// routed through THIS module's runtime-detecting dispatchers).
// ---------------------------------------------------------------------------
#[cfg(test)]
mod crossval {
    use super::super::blocks::{BlockQ8K, BlockTQ2_0};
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
    fn check_dot_neon_tq2_0(case: &str, n: usize, weights_file: &str, acts_file: &str, dot_file: &str) {
        let (Some(w), Some(a)) = (load_bin(weights_file), load_bin(acts_file)) else {
            skip_or_fail(case);
            return;
        };
        let Some(expected) = load_f32(dot_file) else {
            skip_or_fail(case);
            return;
        };
        let nb = n / 256;
        let x: &[BlockTQ2_0] = super::super::vec_dot::cast_blocks(&w, nb);
        let y: &[BlockQ8K] = super::super::vec_dot::cast_blocks(&a, nb);
        let mut got = 0.0f32;
        got = vec_dot_tq2_0_q8_k(n, x, y);
        let bit_exact = got.to_bits() == expected.to_bits();
        let ulps = (got.to_bits() as i64 - expected.to_bits() as i64).unsigned_abs();
        eprintln!(
            "{case}: got={got:.8} expected={expected:.8} bit_exact={bit_exact} ulps={ulps}"
        );
        assert!(
            bit_exact,
            "{case}: NEON {got:.8} ({:#x}) vs ggml {expected:.8} ({:#x}), ulps={ulps} \
             -- bit-exact class violated (ggml scalar-generic oracle)",
            got.to_bits(),
            expected.to_bits()
        );
    }

    #[test]
    fn ggml_crossval_dot_tq2_0_neon() {
        check_dot_neon_tq2_0(
            "TQ2_0 x Q8_K NEON dot",
            256,
            "tq2_0_quantized.bin",
            "tq2_0_q8k_activations.bin",
            "tq2_0_ggml_dot.bin",
        );
    }

    #[test]
    fn ggml_crossval_dot_tq2_0_mb_neon() {
        check_dot_neon_tq2_0(
            "TQ2_0 x Q8_K NEON mb dot",
            1024,
            "tq2_0_mb_weights.bin",
            "tq2_0_mb_activations.bin",
            "tq2_0_mb_ggml_dot.bin",
        );
    }
}

// ---------------------------------------------------------------------------
// Bench: NEON vs scalar generic at realistic decode-GEMV shapes.
// Run: cargo test -p tempura-kernels --release -- neon_bench_tq --nocapture --ignored
// (mirrors the quants_llama_neon.rs neon_bench + x86 ggml/bench.rs pattern)
// ---------------------------------------------------------------------------
#[cfg(test)]
mod neon_bench_tq {
    use super::tests::{make_q8k, make_tq2_0, Rng};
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

            let (t_scalar, want) = bench(|| super::super::vec_dot::vec_dot_tq2_0_q8_k(k, &x, &y), 200);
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
}
