use rand::{Rng, SeedableRng};
use rand::RngCore;
use serde::Serialize;
use tempura_kernel_api::{
    Attention, MatMul, MatMulQ, RMSNorm, RoPE, Q4K_BLOCK_BYTES, Q4K_BLOCK_SIZE,
    Q6K_BLOCK_BYTES, Q6K_BLOCK_SIZE, I2S_BLOCK_SIZE,
};

pub mod bitnet;
pub mod composition;
pub mod q4k;
pub mod test_generators;

pub use composition::{CompositionReport, CompositionVerifier, OpShape};

#[derive(Debug, Clone, Serialize)]
pub struct VerificationReport {
    pub kernel_name: String,
    pub results: Vec<KernelTestResult>,
    pub pass: bool,
    pub tier: VerificationTier,
}

pub use tempura_kernel_api::VerificationTier;

#[derive(Debug, Clone, Serialize)]
pub struct KernelTestResult {
    pub test_name: String,
    pub pass: bool,
    pub max_abs_diff: f32,
    pub l2_distance: f32,
    pub detail: String,
}

pub struct DualPipelineRunner {
    pub epsilon: f32,
}

impl Default for DualPipelineRunner {
    fn default() -> Self {
        Self { epsilon: 1e-4 }
    }
}

impl DualPipelineRunner {
    pub fn new(epsilon: f32) -> Self {
        Self { epsilon }
    }

    pub fn compare_attention(
        &self,
        name: &str,
        impl_a: &dyn Attention,
        impl_b: &dyn Attention,
        configs: &[AttentionConfig],
    ) -> VerificationReport {
        let mut results = Vec::new();
        for cfg in configs {
            let result = compare_attention_single(impl_a, impl_b, cfg, self.epsilon);
            results.push(result);
        }
        let pass = results.iter().all(|r| r.pass);
        VerificationReport {
            kernel_name: name.into(),
            results,
            pass,
            tier: if pass {
                VerificationTier::Tested
            } else {
                VerificationTier::Compiled
            },
        }
    }

    pub fn compare_matmul(
        &self,
        name: &str,
        impl_a: &dyn MatMul,
        impl_b: &dyn MatMul,
        configs: &[MatMulConfig],
    ) -> VerificationReport {
        let mut results = Vec::new();
        for cfg in configs {
            let result = compare_matmul_single(impl_a, impl_b, cfg, self.epsilon);
            results.push(result);
        }
        let pass = results.iter().all(|r| r.pass);
        VerificationReport {
            kernel_name: name.into(),
            results,
            pass,
            tier: if pass {
                VerificationTier::Tested
            } else {
                VerificationTier::Compiled
            },
        }
    }

    pub fn compare_rmsnorm(
        &self,
        name: &str,
        impl_a: &dyn RMSNorm,
        impl_b: &dyn RMSNorm,
        configs: &[RMSNormConfig],
    ) -> VerificationReport {
        let mut results = Vec::new();
        for cfg in configs {
            let result = compare_rmsnorm_single(impl_a, impl_b, cfg, self.epsilon);
            results.push(result);
        }
        let pass = results.iter().all(|r| r.pass);
        VerificationReport {
            kernel_name: name.into(),
            results,
            pass,
            tier: if pass {
                VerificationTier::Tested
            } else {
                VerificationTier::Compiled
            },
        }
    }

    /// Compare two `MatMulQ` implementations on Q4K workloads.
    ///
    /// `rel_tol` is the maximum permissible relative error between outputs.
    /// Use 0.02 (2%) for CPU ref ??? SIMD opt (CpuMatMulQ4KOpt): Q8 activation quantization error.
    /// Use 0.001 (0.1%) for CPU ref ??? GPU (CutileQuantizedGemm): reduction-order rounding only;
    /// the Verus-proven formal bound is 0.01% (max_relative_error = 0.0001).
    pub fn compare_q4k(
        &self,
        name: &str,
        ref_impl: &dyn MatMulQ,
        opt_impl: &dyn MatMulQ,
        configs: &[Q4kConfig],
        rel_tol: f32,
    ) -> VerificationReport {
        let mut results = Vec::new();
        for cfg in configs {
            let result = compare_q4k_single(ref_impl, opt_impl, cfg, rel_tol);
            results.push(result);
        }
        let pass = results.iter().all(|r| r.pass);
        VerificationReport {
            kernel_name: name.into(),
            results,
            pass,
            tier: if pass {
                VerificationTier::Tested
            } else {
                VerificationTier::Compiled
            },
        }
    }

    /// Compare two `MatMulQ` implementations on Q6K matmuls.
    /// Uses 1% relative tolerance -- Q6K's i16 activation quantization is
    /// 256x more precise than Q4K's i8, so errors are much smaller.
    pub fn compare_q6k(
        &self,
        name: &str,
        ref_impl: &dyn MatMulQ,
        opt_impl: &dyn MatMulQ,
        configs: &[Q6kConfig],
        rel_tol: f32,
    ) -> VerificationReport {
        let mut results = Vec::new();
        for cfg in configs {
            let result = compare_q6k_single(ref_impl, opt_impl, cfg, rel_tol);
            results.push(result);
        }
        let pass = results.iter().all(|r| r.pass);
        VerificationReport {
            kernel_name: name.into(),
            results,
            pass,
            tier: if pass {
                VerificationTier::Tested
            } else {
                VerificationTier::Compiled
            },
        }
    }

    pub fn compare_rope(
        &self,
        name: &str,
        impl_a: &dyn RoPE,
        impl_b: &dyn RoPE,
        configs: &[RoPEConfig],
    ) -> VerificationReport {
        let mut results = Vec::new();
        for cfg in configs {
            let result = compare_rope_single(impl_a, impl_b, cfg, self.epsilon);
            results.push(result);
        }
        let pass = results.iter().all(|r| r.pass);
        VerificationReport {
            kernel_name: name.into(),
            results,
            pass,
            tier: if pass {
                VerificationTier::Tested
            } else {
                VerificationTier::Compiled
            },
        }
    }

    pub fn compare_i2s(
        &self,
        name: &str,
        ref_impl: &dyn MatMulQ,
        opt_impl: &dyn MatMulQ,
        configs: &[I2SConfig],
        rel_tol: f32,
    ) -> VerificationReport {
        let mut results = Vec::new();
        for cfg in configs {
            let result = compare_i2s_single(ref_impl, opt_impl, cfg, rel_tol);
            results.push(result);
        }
        let pass = results.iter().all(|r| r.pass);
        VerificationReport {
            kernel_name: name.into(),
            results,
            pass,
            tier: if pass {
                VerificationTier::Tested
            } else {
                VerificationTier::Compiled
            },
        }
    }

    /// Compare two vec_dot implementations at the (format, n) level.
    ///
    /// Both implementations are supplied as raw-byte closures in the scalar
    /// registry's convention -- `f(n, weight_bytes, activation_bytes) -> f32`
    /// -- so the scalar dispatcher (`ggml::vec_dot::vec_dot`), the SIMD fast
    /// paths (`ggml::vec_dot_avx2`), and a future idiomatic twin all plug in
    /// as either side with the same shape. Seeded random quantized weights and
    /// activations are generated per (format, n) and run through both impls;
    /// the pair is graded like the trait-level arms (max_abs_diff / l2 /
    /// relative-to-max-reference).
    ///
    /// Tolerance classes (the design-decision-#7 divergent-optimized
    /// discipline -- pick per PAIR, not per format):
    ///   - bit-exact twin (identical op order): `rel_tol = 0.0` is meaningful
    ///     here -- the grade compares the raw f32 outputs, so a same-order
    ///     twin must produce identical bits;
    ///   - SIMD fast path vs scalar registry: a REASSOCIATION class -- the
    ///     integer sub-computation (i32 madd) is identical but the f32
    ///     accumulation order differs (SIMD lane accumulators + FMA vs the
    ///     sequential per-block sumf). Use a tolerance above the measured
    ///     ulp-growth band (rel <= ~3e-7 at 16-64 blocks), e.g. 1e-4, and
    ///     document the class in the calling test.
    pub fn compare_vec_dot(
        &self,
        name: &str,
        format: VecDotFormat,
        ref_dot: &dyn Fn(usize, &[u8], &[u8]) -> f32,
        opt_dot: &dyn Fn(usize, &[u8], &[u8]) -> f32,
        ns: &[usize],
        rel_tol: f32,
    ) -> VerificationReport {
        let mut results = Vec::new();
        for &n in ns {
            results.push(compare_vec_dot_single(
                format, ref_dot, opt_dot, n, rel_tol,
            ));
        }
        let pass = results.iter().all(|r| r.pass);
        VerificationReport {
            kernel_name: name.into(),
            results,
            pass,
            tier: if pass {
                VerificationTier::Tested
            } else {
                VerificationTier::Compiled
            },
        }
    }

    /// Compare two PREQ-Q8 dot implementations at the (format, k) level --
    /// the tempura-native `q4k_dot_q8_*` family (wave-2, 2026-12-10f),
    /// sibling of `compare_vec_dot` for the preq-Q8 shape: weight bytes per
    /// the Q4KQ8K maker, PLUS the production-quantized preq row
    /// (PreQuantizedActivations::from_f32 over a seeded random f32 row --
    /// the REAL quantizer, so the arms measure the production input class;
    /// both impls share the SAME (q8, scales, group_sums) inputs).
    ///
    /// Closure convention: `f(k, weight_bytes, a_q8, scales, group_sums) ->
    /// f32` -- the row dot over k/256 blocks, each block's
    /// (weight_block, a_q8[blk*256..], scales[blk], gsums[blk*8..]).
    ///
    /// rel_tol = 0.0 is meaningful for this family: the integer stage is
    /// exact on every lane grouping and the f32 epilogue order is shared,
    /// so the arms are bit-identical for ALL inputs (pinned in kernels);
    /// any nonzero diff is a regression.
    pub fn compare_preq_dot_q8(
        &self,
        name: &str,
        ref_dot: &dyn Fn(usize, &[u8], &[i8], &[f32], &[f32]) -> f32,
        opt_dot: &dyn Fn(usize, &[u8], &[i8], &[f32], &[f32]) -> f32,
        ns: &[usize],
        rel_tol: f32,
    ) -> VerificationReport {
        let mut results = Vec::new();
        for &n in ns {
            results.push(compare_preq_dot_q8_single(
                ref_dot, opt_dot, n, rel_tol,
            ));
        }
        let pass = results.iter().all(|r| r.pass);
        VerificationReport {
            kernel_name: name.into(),
            results,
            pass,
            tier: if pass {
                VerificationTier::Tested
            } else {
                VerificationTier::Compiled
            },
        }
    }

    /// Compare two F32 preq dot implementations at the (format, k) level --
    /// the tempura-native `q6k_dot_block*` family (wave-2, 2026-12-10f):
    /// weight bytes per the Q6KQ8K maker, activations a seeded random f32
    /// row (the normalized-activation magnitude class). Closure
    /// convention: `f(k, weight_bytes, act_f32) -> f32` -- the row dot over
    /// k/256 blocks.
    ///
    /// Tolerance: a REASSOCIATION class (the scalar rounds per element and
    /// accumulates sequentially; the AVX2 body FMADDs exact-integer w
    /// products into eight lanes + a horizontal tree) -- gate above the
    /// measured band, documenting the class in the calling test.
    pub fn compare_f32_dot_q6k(
        &self,
        name: &str,
        ref_dot: &dyn Fn(usize, &[u8], &[f32]) -> f32,
        opt_dot: &dyn Fn(usize, &[u8], &[f32]) -> f32,
        ns: &[usize],
        rel_tol: f32,
    ) -> VerificationReport {
        let mut results = Vec::new();
        for &n in ns {
            results.push(compare_f32_dot_q6k_single(
                ref_dot, opt_dot, n, rel_tol,
            ));
        }
        let pass = results.iter().all(|r| r.pass);
        VerificationReport {
            kernel_name: name.into(),
            results,
            pass,
            tier: if pass {
                VerificationTier::Tested
            } else {
                VerificationTier::Compiled
            },
        }
    }

    /// SCAFFOLD SIMD R1-②: compare two RAW f32-dot implementations at the
    /// n level -- the strict f32-sequential chain vs the lever's SIMD
    /// dispatch (the AVX2 4x8 arm, or the AVX-512 x16 arm on 512-capable
    /// hosts). Sibling of `compare_f32_dot_q6k` without the quantized
    /// weight side: both closures take plain `(&[f32], &[f32])` rows.
    ///
    /// CLASS: REASSOCIATION, banded (never 0.0 on SIMD hosts at n >= 32):
    /// same products, lane-accumulated FMA fold + horizontal sum vs the
    /// sequential chain. Grading is CANCELLATION-AWARE (the q6k-mmq
    /// lesson): `|got - ref| <= rel_tol * absum + 1e-6` where `absum` is
    /// the f64 sum of |x_i*y_i| -- rel-to-result false-positives on
    /// cancellative sums. `rel_tol = 0.0` demands bit-identity (the
    /// scalar-fallback / degenerate-lane case).
    pub fn compare_f32_dot(
        &self,
        name: &str,
        ref_dot: &dyn Fn(&[f32], &[f32]) -> f32,
        opt_dot: &dyn Fn(&[f32], &[f32]) -> f32,
        ns: &[usize],
        rel_tol: f32,
    ) -> VerificationReport {
        let mut results = Vec::new();
        for &n in ns {
            results.push(compare_f32_dot_single(ref_dot, opt_dot, n, rel_tol));
        }
        let pass = results.iter().all(|r| r.pass);
        VerificationReport {
            kernel_name: name.into(),
            results,
            pass,
            tier: if pass {
                VerificationTier::Tested
            } else {
                VerificationTier::Compiled
            },
        }
    }

    /// Compare two IQ4_XS GEMM implementations at DST-MATRIX granularity
    /// (the IQ-1 tiled driver's compare leg -- extends compare_vec_dot's
    /// shape to the mul_mat surface): sides are raw-byte closures
    /// `f(m, n, k, weights_bytes, acts_q8k_bytes, dst: &mut [f32])`
    /// filling `dst[m*n]`, so the scalar-tiled driver, the AVX2-tiled
    /// driver, and the per-element vec_dot reference all plug in as
    /// either side (all three consume the SAME pre-quantized q8_K
    /// activation bytes -- the quantizer is out of the measured class).
    ///
    /// Payload per shape: IQ4_XS weights (seeded random blocks, any bit
    /// pattern decodable -- C0FFEE seed) and q8_K activations from the
    /// PRODUCTION quantizer over seeded random f32 rows (BADF00D).
    ///
    /// Grading: per element `|got - ref| <= rel_tol * absum + 1e-6` where
    /// `absum` is the per-element sum of |(d*yd*ls)*gd| over the generic
    /// integer stage's 32-element groups -- the CANCELLATION-AWARE bound
    /// (the q6k-mmq lesson: rel-to-result false-positives on
    /// cancellative sums; the fold arms agree to ulps OF THE TERMS). The
    /// report's `max_abs_diff` is the measured max |got-ref| and the
    /// detail line carries the worst |diff|/absum ratio. `rel_tol = 0.0`
    /// demands bit-identity per element.
    pub fn compare_gemm_iq4xs(
        &self,
        name: &str,
        ref_gemm: &dyn Fn(usize, usize, usize, &[u8], &[u8], &mut [f32]),
        opt_gemm: &dyn Fn(usize, usize, usize, &[u8], &[u8], &mut [f32]),
        shapes: &[(usize, usize, usize)],
        rel_tol: f32,
    ) -> VerificationReport {
        let mut results = Vec::new();
        for &(m, n, k) in shapes {
            results.push(compare_gemm_iq4xs_single(
                ref_gemm, opt_gemm, m, n, k, rel_tol,
            ));
        }
        let pass = results.iter().all(|r| r.pass);
        VerificationReport {
            kernel_name: name.into(),
            results,
            pass,
            tier: if pass {
                VerificationTier::Tested
            } else {
                VerificationTier::Compiled
            },
        }
    }

    /// The grid-family gemm comparator (IQ-3 close-out): the
    /// compare_gemm_iq4xs structure generalized over the format via the
    /// production forced cores. `ref_gemm`/`opt_gemm` closures receive
        /// RAW BLOCK BYTES (the same buffers forced_nb8/16 consume);
    /// `rel_tol = 0.0` demands bit-identity per element, `rel_tol > 0`
    /// is the cancellation-aware absum bound (the tile-extraction
    /// denominator below).
    pub fn compare_gemm_grid(
        &self,
        name: &str,
        fmt: tempura_kernels::ggml::tiled::TiledFormat,
        ref_gemm: &dyn Fn(usize, usize, usize, &[u8], &[u8], &mut [f32]),
        opt_gemm: &dyn Fn(usize, usize, usize, &[u8], &[u8], &mut [f32]),
        shapes: &[(usize, usize, usize)],
        rel_tol: f32,
    ) -> VerificationReport {
        let mut results = Vec::new();
        for &(m, n, k) in shapes {
            results.push(compare_gemm_grid_single(
                name, fmt, ref_gemm, opt_gemm, m, n, k, rel_tol,
            ));
        }
        let pass = results.iter().all(|r| r.pass);
        VerificationReport {
            kernel_name: name.into(),
            results,
            pass,
            tier: if pass {
                VerificationTier::Tested
            } else {
                VerificationTier::Compiled
            },
        }
    }

    /// Compare two row-quantize implementations at the (format, n) level.
    ///
    /// Both implementations are raw-byte closures in the
    /// `quantize_activations` convention -- `f(src: &[f32], dst: &mut [u8])`
    /// writing `quantized_row_size(n, ty)` bytes -- so the scalar path
    /// (`ggml::quantize::quantize_activations_scalar`), the SIMD fast paths
    /// (`ggml::vec_dot_avx2::quantize_row_q8_{0,k}_avx2`), and a future
    /// idiomatic twin all plug in as either side with the same shape. Per
    /// (format, n), a seeded random f32 row runs through both impls and the
    /// quantized outputs are graded BYTewise:
    ///   - `rel_tol = 0.0` demands byte-identity -- meaningful for the
    ///     Tier-A shape (a bit/byte-exact twin, or the scalar path against
    ///     itself);
    ///   - `rel_tol > 0` is the maximum permissible fraction of differing
    ///     bytes; the graded `max_abs_diff` IS that fraction. The byte-tie
    ///     classes (roundf vs cvtps RNE; the q8_k signed-max window) are
    ///     pinned by kernels tests and gate above their measured band.
    pub fn compare_quantize(
        &self,
        name: &str,
        format: QuantizeFormat,
        ref_q: &dyn Fn(&[f32], &mut [u8]),
        opt_q: &dyn Fn(&[f32], &mut [u8]),
        ns: &[usize],
        rel_tol: f32,
    ) -> VerificationReport {
        let mut results = Vec::new();
        for &n in ns {
            results.push(compare_quantize_single(
                format, ref_q, opt_q, n, rel_tol,
            ));
        }
        let pass = results.iter().all(|r| r.pass);
        VerificationReport {
            kernel_name: name.into(),
            results,
            pass,
            tier: if pass {
                VerificationTier::Tested
            } else {
                VerificationTier::Compiled
            },
        }
    }

    /// Compare two dequantize implementations at the (format, n) level.
    ///
    /// Both implementations are raw-byte closures in the `dequantize_row`
    /// convention -- `f(weight_bytes: &[u8], out: &mut [f32], n: usize)` --
    /// so the type-erased dispatcher (`ggml::dequantize::dequantize_row`),
    /// the alloc wrapper (`dequantize_to_f32`), the fail-closed
    /// `ScalarDequantRegistry`, and a future idiomatic twin all plug in as
    /// either side with the same shape. Per (format, n), a seeded random
    /// quantized weight row runs through both impls and the f32 outputs are
    /// graded ELEMENTwise by bits:
    ///   - `rel_tol = 0.0` demands bit-identity -- the dequant class is a
    ///     single bit-exact scalar arm (no SIMD dequant exists on any
    ///     shipping path, tempura or ggml), so the meaningful gate is
    ///     exact -- rel_tol=0 stays meaningful as the arm a wave-1 twin
    ///     plugs into;
    ///   - `rel_tol > 0` is the maximum permissible fraction of differing
    ///     elements; the graded `max_abs_diff` IS that fraction.
    pub fn compare_dequant(
        &self,
        name: &str,
        format: DequantFormat,
        ref_d: &dyn Fn(&[u8], &mut [f32], usize),
        opt_d: &dyn Fn(&[u8], &mut [f32], usize),
        ns: &[usize],
        rel_tol: f32,
    ) -> VerificationReport {
        let mut results = Vec::new();
        for &n in ns {
            results.push(compare_dequant_single(
                format, ref_d, opt_d, n, rel_tol,
            ));
        }
        let pass = results.iter().all(|r| r.pass);
        VerificationReport {
            kernel_name: name.into(),
            results,
            pass,
            tier: if pass {
                VerificationTier::Tested
            } else {
                VerificationTier::Compiled
            },
        }
    }

    // -- #34 A3 kernels-family arms (the registry-repair round, w2k1) --------
    //
    // Purpose-built DualPipeline comparisons for the CPU families admitted
    // to the registry this round. One arm per equivalence class; the
    // registry rows' proof strings cite these tests by name.

    /// Compare two single-row f32 transforms elementwise, BY BITS.
    ///
    /// Both sides are closures `f(x: &mut [f32], aux: &[f32]) -> Vec<f32>`
    /// over the SAME seeded payload (`x` random, `aux` random; the fused
    /// family's two-input shapes split `aux` inside the closure). The
    /// returned Vec is the graded output (the in-place row, a fused
    /// output buffer, or a concatenation where a pair of outputs exists).
    /// `rel_tol` is the maximum permissible fraction of differing
    /// elements; `rel_tol = 0.0` demands bit-identity -- the meaningful
    /// gate for the fused family's per-element classes (no lane
    /// reassociation exists: every output element depends on one input
    /// lane pair, and the q8snap fusions share the sequential f64 sum
    /// and the per-element expression tree with the unfused composition).
    pub fn compare_fused_pair(
        &self,
        name: &str,
        ref_f: &dyn Fn(&mut [f32], &[f32]) -> Vec<f32>,
        opt_f: &dyn Fn(&mut [f32], &[f32]) -> Vec<f32>,
        ns: &[usize],
        rel_tol: f32,
    ) -> VerificationReport {
        let mut results = Vec::new();
        for (i, &n) in ns.iter().enumerate() {
            results.push(compare_fused_pair_single(
                name, ref_f, opt_f, n, rel_tol, i as u64,
            ));
        }
        let pass = results.iter().all(|r| r.pass);
        VerificationReport {
            kernel_name: name.into(),
            results,
            pass,
            tier: if pass {
                VerificationTier::Tested
            } else {
                VerificationTier::Compiled
            },
        }
    }

    /// Compare the TL2 LUT-GEMV against its scalar oracle, BY BITS.
    ///
    /// Both sides are closures `f(activations, i2s_bytes, out, m, k) ->
    /// bool` over the SAME seeded payload: random ternary I2S weights
    /// (every trit in {-1, 0, +1}, plus the 4-byte f32 weight scale the
    /// format stores at `m*k/4`) and random f32 activations. The AVX2
    /// side repacks I2S -> TL2 inside the closure (the production
    /// preprocess) and runs `tl2_forward`; the reference side runs
    /// `tl2_gemv_direct_scalar`. `rel_tol = 0.0` demands bit-identity --
    /// the integer stage is exact for all inputs (the Kani triplet/pair
    /// equivalence proofs) and the only divergence class is the
    /// activation-quantization tie (half-even vs half-away-from-zero),
    /// measure-zero on the seeded fixtures. Shapes are scoped to the
    /// I2S group + two-part block contract (k % 128 == 0 and
    /// two_k = k % 96 a multiple of 32 -- every real BitNet dim).
    pub fn compare_gemv_tl2(
        &self,
        name: &str,
        ref_gemv: &dyn Fn(&[f32], &[u8], &mut [f32], usize, usize) -> bool,
        opt_gemv: &dyn Fn(&[f32], &[u8], &mut [f32], usize, usize) -> bool,
        shapes: &[(usize, usize)],
        rel_tol: f32,
    ) -> VerificationReport {
        let mut results = Vec::new();
        for (i, &(m, k)) in shapes.iter().enumerate() {
            results.push(compare_gemv_tl2_single(
                ref_gemv, opt_gemv, m, k, rel_tol, i as u64,
            ));
        }
        let pass = results.iter().all(|r| r.pass);
        VerificationReport {
            kernel_name: name.into(),
            results,
            pass,
            tier: if pass {
                VerificationTier::Tested
            } else {
                VerificationTier::Compiled
            },
        }
    }

    /// Compare two decode-path samplers by TOKEN AGREEMENT.
    ///
    /// Both sides are closures `f(logits, params, rng) -> Option<u32>` --
    /// the fused arm (`sample_from_logits`) and the full path (`apply` +
    /// `sample_token`) plug in with the same shape. Per case, `trials`
    /// draws run through BOTH arms with identically-seeded RNGs (same
    /// stream => same r per trial), and the graded `max_abs_diff` is the
    /// fraction of trials whose tokens differ. `rel_tol = 0.0` demands
    /// exact token agreement on every trial -- the samplers' discrete
    /// output makes a partial-tolerance meaningless, and the one
    /// documented divergence class (top-k boundary tie order) is
    /// unspecified in the REFERENCE path itself, so the fixtures use
    /// random continuous logits where ties are measure-zero.
    pub fn compare_sampler_decode(
        &self,
        name: &str,
        ref_f: &dyn Fn(&[f32], &tempura_kernel_api::SamplingParams, &mut dyn RngCore) -> Option<u32>,
        opt_f: &dyn Fn(&[f32], &tempura_kernel_api::SamplingParams, &mut dyn RngCore) -> Option<u32>,
        cases: &[(usize, tempura_kernel_api::SamplingParams)],
        trials: u32,
        rel_tol: f32,
    ) -> VerificationReport {
        let mut results = Vec::new();
        for (ci, &(n, ref params)) in cases.iter().enumerate() {
            results.push(compare_sampler_decode_single(
                ref_f, opt_f, n, params, trials, rel_tol, ci as u64,
            ));
        }
        let pass = results.iter().all(|r| r.pass);
        VerificationReport {
            kernel_name: name.into(),
            results,
            pass,
            tier: if pass {
                VerificationTier::Tested
            } else {
                VerificationTier::Compiled
            },
        }
    }

    /// Compare two f32 GEMM arms CANCELLATION-AWARE (the
    /// compare_gemm_iq4xs grading, f32 operands): per element
    /// `|got - ref| <= rel_tol * absum + 1e-6` where `absum` is the f64
    /// sum of `|a[i,k] * b[k,j]|` over the reduction -- rel-to-result
    /// false-positives on cancellative sums are the q6k-mmq lesson.
    /// `rel_tol = 0.0` demands bit-identity per element. Both sides are
    /// closures `f(m, n, k, a, b, dst)` filling `dst[m*n]` from the SAME
    /// row-major `a[m*k]` / `b[k*n]` (a layout arm transposes inside its
    /// closure).
    pub fn compare_gemm_f32(
        &self,
        name: &str,
        ref_gemm: &dyn Fn(usize, usize, usize, &[f32], &[f32], &mut [f32]),
        opt_gemm: &dyn Fn(usize, usize, usize, &[f32], &[f32], &mut [f32]),
        shapes: &[(usize, usize, usize)],
        rel_tol: f32,
    ) -> VerificationReport {
        let mut results = Vec::new();
        for (i, &(m, n, k)) in shapes.iter().enumerate() {
            results.push(compare_gemm_f32_single(
                name, ref_gemm, opt_gemm, m, n, k, rel_tol, i as u64,
            ));
        }
        let pass = results.iter().all(|r| r.pass);
        VerificationReport {
            kernel_name: name.into(),
            results,
            pass,
            tier: if pass {
                VerificationTier::Tested
            } else {
                VerificationTier::Compiled
            },
        }
    }

    /// Compare the polar-quant INCREMENTAL quantizer against the FULL
    /// quantizer, BY BITS: `compress(data1) + compress_append(data2)`
    /// must equal `compress(data1 ++ data2)` -- the mins/maxs/quantized
    /// payloads AND the decompressed rows all compared elementwise.
    /// `rel_tol` is the maximum permissible fraction of differing
    /// elements; 0.0 demands bit-identity (the per-group arithmetic is
    /// the same op sequence in both paths).
    pub fn compare_kv_append(
        &self,
        name: &str,
        bits: u8,
        group_size: usize,
        shapes: &[(usize, usize, usize)],
        rel_tol: f32,
    ) -> VerificationReport {
        let mut results = Vec::new();
        for (i, &(first, second, head_dim)) in shapes.iter().enumerate() {
            results.push(compare_kv_append_single(
                bits, group_size, first, second, head_dim, rel_tol, i as u64,
            ));
        }
        let pass = results.iter().all(|r| r.pass);
        VerificationReport {
            kernel_name: name.into(),
            results,
            pass,
            tier: if pass {
                VerificationTier::Tested
            } else {
                VerificationTier::Compiled
            },
        }
    }
}

/// Quantized vec_dot format identifier for `compare_vec_dot`: the
/// (weight-block, activation-block) pair at ggml's own granularity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VecDotFormat {
    /// Q4_0 weights x Q8_0 activations (QK = 32)
    Q4_0Q8_0,
    /// Q8_0 weights x Q8_0 activations (QK = 32)
    Q8_0Q8_0,
    /// Q4_K weights x Q8_K activations (QK_K = 256)
    Q4KQ8K,
    /// Q5_K weights x Q8_K activations (QK_K = 256, the qh bit plane +
    /// the mins chain) -- wave-1 step 6
    Q5KQ8K,
    /// Q6_K weights x Q8_K activations (QK_K = 256)
    Q6KQ8K,
    /// Upstream Q2_0 weights x Q8_0 activations (QK = 64, the Bonsai
    /// format; two Q8_0 halves per weight block) -- wave-1 step 3
    Q2_0Q8_0,
    /// TQ2_0 weights x Q8_K activations (QK_K = 256, stride geometry)
    TQ2_0Q8K,
    /// TQ1_0 weights x Q8_K activations (QK_K = 256, fixed-point cascade)
    TQ1_0Q8K,
    /// Q4_1 weights x Q8_1 activations (QK = 32, f16 min + q8_1 sum term)
    Q4_1Q8_1,
    /// Q5_0 weights x Q8_0 activations (QK = 32, qh 5th-bit plane)
    Q5_0Q8_0,
    /// Q5_1 weights x Q8_1 activations (QK = 32, qh plane + min/sum terms)
    Q5_1Q8_1,
    /// MXFP4 weights x Q8_0 activations (QK = 32, E8M0 block scale)
    MXFP4Q8_0,
    /// NVFP4 weights x Q8_0 activations (QK = 64, UE4M3 per-16 scales;
    /// two Q8_0 blocks per weight block)
    NVFP4Q8_0,
    /// IQ4_NL weights x Q8_0 activations (QK = 32, the non-linear
    /// kvalues LUT; the decode leg of the IQ wave, 2026-12-10)
    IQ4NLQ8_0,
    /// IQ4_XS weights x Q8_K activations (QK_K = 256, kvalues LUT +
    /// per-32 sub-block scales)
    IQ4XSQ8K,
}

impl VecDotFormat {
    /// Elements per weight block -- `n` must be a multiple of this.
    pub fn block_size(&self) -> usize {
        match self {
            VecDotFormat::Q4_0Q8_0
            | VecDotFormat::Q8_0Q8_0
            | VecDotFormat::Q4_1Q8_1
            | VecDotFormat::Q5_0Q8_0
            | VecDotFormat::Q5_1Q8_1
            | VecDotFormat::MXFP4Q8_0 => 32,
            VecDotFormat::Q4KQ8K | VecDotFormat::Q5KQ8K | VecDotFormat::Q6KQ8K => 256,
            VecDotFormat::Q2_0Q8_0 => 64,
            VecDotFormat::TQ2_0Q8K | VecDotFormat::TQ1_0Q8K => 256,
            VecDotFormat::NVFP4Q8_0 => 64,
            VecDotFormat::IQ4NLQ8_0 => 32,
            VecDotFormat::IQ4XSQ8K => 256,
        }
    }

    /// The scalar registry's `GgmlType` tag for this format.
    pub fn ggml_type(&self) -> tempura_kernels::ggml::GgmlType {
        use tempura_kernels::ggml::GgmlType;
        match self {
            VecDotFormat::Q4_0Q8_0 => GgmlType::Q4_0,
            VecDotFormat::Q8_0Q8_0 => GgmlType::Q8_0,
            VecDotFormat::Q4KQ8K => GgmlType::Q4K,
            VecDotFormat::Q5KQ8K => GgmlType::Q5K,
            VecDotFormat::Q6KQ8K => GgmlType::Q6K,
            VecDotFormat::Q2_0Q8_0 => GgmlType::Q2_0,
            VecDotFormat::TQ2_0Q8K => GgmlType::TQ2_0,
            VecDotFormat::TQ1_0Q8K => GgmlType::TQ1_0,
            VecDotFormat::Q4_1Q8_1 => GgmlType::Q4_1,
            VecDotFormat::Q5_0Q8_0 => GgmlType::Q5_0,
            VecDotFormat::Q5_1Q8_1 => GgmlType::Q5_1,
            VecDotFormat::MXFP4Q8_0 => GgmlType::MXFP4,
            VecDotFormat::NVFP4Q8_0 => GgmlType::NVFP4,
            VecDotFormat::IQ4NLQ8_0 => GgmlType::IQ4NL,
            VecDotFormat::IQ4XSQ8K => GgmlType::IQ4XS,
        }
    }
}

/// Quantized activation format for `compare_quantize`: which row quantizer
/// the (src, dst) pair runs through.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantizeFormat {
    /// Q8_0 activations (QK = 32, 34-byte blocks)
    Q8_0,
    /// Q8_1 activations (QK = 32, 36-byte blocks, the ds rowsum layout)
    Q8_1,
    /// Q8_K activations (QK_K = 256, 292-byte blocks, f32 scale + bsums)
    Q8K,
}

impl QuantizeFormat {
    /// Elements per block -- `n` must be a multiple of this.
    pub fn block_size(&self) -> usize {
        match self {
            QuantizeFormat::Q8_0 | QuantizeFormat::Q8_1 => 32,
            QuantizeFormat::Q8K => 256,
        }
    }

    /// The activation-side `GgmlType` tag for this format.
    pub fn ggml_type(&self) -> tempura_kernels::ggml::GgmlType {
        use tempura_kernels::ggml::GgmlType;
        match self {
            QuantizeFormat::Q8_0 => GgmlType::Q8_0,
            QuantizeFormat::Q8_1 => GgmlType::Q8_1,
            QuantizeFormat::Q8K => GgmlType::Q8K,
        }
    }
}

/// Quantized weight format for `compare_dequant`: which row dequantizer the
/// (bytes, out, n) triple runs through. The set mirrors
/// `ScalarDequantRegistry::COVERED` -- the formats with bit-exact C-vector
/// crossval evidence (kernels/src/ggml/dequantize.rs, wave-1 step 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DequantFormat {
    /// Q4_0 weights (QK = 32, 18-byte blocks)
    Q4_0,
    /// IQ4_NL weights (QK = 32, 18-byte blocks, non-linear kvalues)
    IQ4NL,
    /// Q4_K weights (QK_K = 256)
    Q4K,
    /// Q6_K weights (QK_K = 256)
    Q6K,
    /// Q5_K weights (QK_K = 256)
    Q5K,
    /// Q2_K weights (QK_K = 256)
    Q2K,
    /// Q3_K weights (QK_K = 256)
    Q3K,
    /// IQ4_XS weights (QK_K = 256)
    IQ4XS,
    /// Upstream Q2_0 weights (QK = 64, 18-byte blocks, the Bonsai format)
    Q2_0,
    /// TQ2_0 weights (QK_K = 256, stride geometry)
    TQ2_0,
    /// TQ1_0 weights (QK_K = 256, fixed-point cascade)
    TQ1_0,
    /// Q4_1 weights (QK = 32, f16 scale + min)
    Q4_1,
    /// Q5_0 weights (QK = 32, qh 5th-bit plane)
    Q5_0,
    /// Q5_1 weights (QK = 32, qh plane + f16 min)
    Q5_1,
    /// MXFP4 weights (QK = 32, E8M0 block scale + E2M1 nibbles)
    MXFP4,
    /// NVFP4 weights (QK = 64, UE4M3 per-16 sub-block scales)
    NVFP4,
}

impl DequantFormat {
    /// Elements per weight block -- `n` must be a multiple of this.
    pub fn block_size(&self) -> usize {
        match self {
            DequantFormat::Q4_0 | DequantFormat::IQ4NL => 32,
            DequantFormat::Q4_1 | DequantFormat::Q5_0 | DequantFormat::Q5_1
            | DequantFormat::MXFP4 => 32,
            DequantFormat::Q2_0 | DequantFormat::NVFP4 => 64,
            _ => 256,
        }
    }

    /// The weight-side `GgmlType` tag for this format.
    pub fn ggml_type(&self) -> tempura_kernels::ggml::GgmlType {
        use tempura_kernels::ggml::GgmlType;
        match self {
            DequantFormat::Q4_0 => GgmlType::Q4_0,
            DequantFormat::IQ4NL => GgmlType::IQ4NL,
            DequantFormat::Q4K => GgmlType::Q4K,
            DequantFormat::Q6K => GgmlType::Q6K,
            DequantFormat::Q5K => GgmlType::Q5K,
            DequantFormat::Q2K => GgmlType::Q2K,
            DequantFormat::Q3K => GgmlType::Q3K,
            DequantFormat::IQ4XS => GgmlType::IQ4XS,
            DequantFormat::Q2_0 => GgmlType::Q2_0,
            DequantFormat::TQ2_0 => GgmlType::TQ2_0,
            DequantFormat::TQ1_0 => GgmlType::TQ1_0,
            DequantFormat::Q4_1 => GgmlType::Q4_1,
            DequantFormat::Q5_0 => GgmlType::Q5_0,
            DequantFormat::Q5_1 => GgmlType::Q5_1,
            DequantFormat::MXFP4 => GgmlType::MXFP4,
            DequantFormat::NVFP4 => GgmlType::NVFP4,
        }
    }
}

#[derive(Debug, Clone)]
pub struct AttentionConfig {
    pub batch: usize,
    pub seq_len: usize,
    pub kv_len: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    /// SCAFFOLD SIMD R1.5: `Some(w)` routes the comparison through
    /// `Attention::forward_windowed` (the SWA arm) instead of `forward` —
    /// the coverage a future twin (NEON window arms, the R5 hybrid share)
    /// plugs its window class into. `None` = the plain arm.
    pub window: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct MatMulConfig {
    pub m: usize,
    pub n: usize,
    pub k: usize,
}

#[derive(Debug, Clone)]
pub struct RMSNormConfig {
    pub tokens: usize,
    pub hidden_size: usize,
    pub eps: f32,
}

#[derive(Debug, Clone)]
pub struct RoPEConfig {
    pub batch: usize,
    pub seq_len: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub theta: f32,
}

/// Configuration for a single Q4K matrix-multiply comparison.
#[derive(Debug, Clone)]
pub struct Q4kConfig {
    /// Number of activation rows (batch size / tokens)
    pub m: usize,
    /// Number of weight rows (output features)
    pub n: usize,
    /// Inner dimension (must be a multiple of Q4K_BLOCK_SIZE = 256)
    pub k: usize,
}

/// Generate structurally valid Q4K weight bytes for `n` rows, each of width `k`.
///
/// Layout per block (144 bytes):
///   [0..2]   d     (f16 scale)
///   [2..4]   dmin  (f16 min scale)
///   [4..16]  scales (12 bytes, 6-bit packed)
///   [16..144] qs   (128 bytes, 4-bit nibble pairs)
fn make_q4k_weights(n: usize, k: usize, seed: u8) -> Vec<u8> {
    let blocks_per_row = k / Q4K_BLOCK_SIZE;
    let mut out = vec![0u8; n * blocks_per_row * Q4K_BLOCK_BYTES];
    for row in 0..n {
        for blk in 0..blocks_per_row {
            let s = seed.wrapping_add(row as u8).wrapping_add(blk as u8);
            let base = (row * blocks_per_row + blk) * Q4K_BLOCK_BYTES;
            // d (f16): small positive value
            let d_bits = half::f16::from_f32(0.01 + 0.001 * s as f32).to_bits();
            out[base] = d_bits as u8;
            out[base + 1] = (d_bits >> 8) as u8;
            // dmin (f16)
            let dm_bits = half::f16::from_f32(0.005 * s as f32).to_bits();
            out[base + 2] = dm_bits as u8;
            out[base + 3] = (dm_bits >> 8) as u8;
            // scales: 12 bytes, each nibble-field in [0,63]
            for i in 0..12usize {
                out[base + 4 + i] = s.wrapping_mul(i as u8 + 3) & 0x3F;
            }
            // qs: 128 bytes of nibble-packed 4-bit values
            for i in 0..128usize {
                let lo = s.wrapping_add(i as u8) & 0x0F;
                let hi = s.wrapping_add(i as u8).wrapping_mul(3) & 0x0F;
                out[base + 16 + i] = lo | (hi << 4);
            }
        }
    }
    out
}

fn compare_q4k_single(
    ref_impl: &dyn MatMulQ,
    opt_impl: &dyn MatMulQ,
    cfg: &Q4kConfig,
    rel_tol: f32,
) -> KernelTestResult {
    let test_name = format!("q4k m={} n={} k={}", cfg.m, cfg.n, cfg.k);

    if cfg.k % Q4K_BLOCK_SIZE != 0 {
        return KernelTestResult {
            test_name,
            pass: false,
            max_abs_diff: f32::NAN,
            l2_distance: f32::NAN,
            detail: format!("k={} not divisible by Q4K_BLOCK_SIZE={}", cfg.k, Q4K_BLOCK_SIZE),
        };
    }

    let weights = make_q4k_weights(cfg.n, cfg.k, 42);
    let activations: Vec<f32> = {
        let mut rng = rand::rngs::StdRng::seed_from_u64(99);
        (0..cfg.m * cfg.k).map(|_| rng.random::<f32>() * 2.0 - 1.0).collect()
    };

    let mut out_ref = vec![0.0f32; cfg.m * cfg.n];
    let mut out_opt = vec![0.0f32; cfg.m * cfg.n];

    let res_ref = ref_impl.forward_b_transposed_q4k(&activations, &weights, &mut out_ref, cfg.m, cfg.n, cfg.k);
    let res_opt = opt_impl.forward_b_transposed_q4k(&activations, &weights, &mut out_opt, cfg.m, cfg.n, cfg.k);

    match (res_ref, res_opt) {
        (Ok(()), Ok(())) => {
            let mad = max_abs_diff(&out_ref, &out_opt);
            let l2 = l2_distance(&out_ref, &out_opt);

            // Relative error: normalise by the max magnitude of the reference output
            let max_ref = out_ref.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
            let rel_err = if max_ref > 1e-6 { mad / max_ref } else { mad };

            let pass = rel_err <= rel_tol;
            KernelTestResult {
                test_name,
                pass,
                max_abs_diff: mad,
                l2_distance: l2,
                detail: if pass {
                    format!("rel_err={rel_err:.4} within tol={rel_tol:.3}")
                } else {
                    format!("rel_err={rel_err:.4} exceeds tol={rel_tol:.3} (mad={mad:.6}, max_ref={max_ref:.6})")
                },
            }
        }
        (Err(e), _) => KernelTestResult {
            test_name,
            pass: false,
            max_abs_diff: f32::NAN,
            l2_distance: f32::NAN,
            detail: format!("ref_impl error: {e}"),
        },
        (_, Err(e)) => KernelTestResult {
            test_name,
            pass: false,
            max_abs_diff: f32::NAN,
            l2_distance: f32::NAN,
            detail: format!("opt_impl error: {e}"),
        },
    }
}

/// Configuration for a single Q6K matrix-multiply comparison.
#[derive(Debug, Clone)]
pub struct Q6kConfig {
    pub m: usize,
    pub n: usize,
    /// Inner dimension -- must be a multiple of Q6K_BLOCK_SIZE (256)
    pub k: usize,
}

#[derive(Debug, Clone)]
pub struct I2SConfig {
    pub m: usize,
    pub n: usize,
    pub k: usize,
}

/// Generate structurally valid Q6K weight bytes for `n` rows, each of width `k`.
///
/// Q6K block layout (210 bytes):
///   [0..128]   ql  -- 4-bit low parts of 256 weights (2 weights/byte)
///   [128..192] qh  -- 2-bit high parts of 256 weights (4 weights/byte)
///   [192..208] scales -- 16 i8 group scales
///   [208..210] d   -- f16 block scale
fn make_q6k_weights(n: usize, k: usize, seed: u8) -> Vec<u8> {
    let blocks_per_row = k / Q6K_BLOCK_SIZE;
    let total_bytes = n * blocks_per_row * Q6K_BLOCK_BYTES;
    let mut weights = vec![0u8; total_bytes];
    let mut cursor = 0usize;
    for row in 0..n {
        for blk in 0..blocks_per_row {
            let base = cursor;
            // ql: 128 bytes -- low 4 bits of each weight
            for i in 0..128 {
                weights[base + i] = ((row * 128 + blk * 7 + i * 13 + seed as usize) % 256) as u8;
            }
            // qh: 64 bytes -- high 2 bits of each weight
            for i in 0..64 {
                weights[base + 128 + i] =
                    ((row * 64 + blk * 11 + i * 7 + seed as usize) % 4) as u8;
            }
            // scales: 16 i8 values (kept small and positive to avoid cancellation)
            for i in 0..16 {
                weights[base + 192 + i] = ((blk + row + i + seed as usize) % 31 + 1) as u8;
            }
            // d: f16 block scale -- use a small positive value
            let d_f16 = half::f16::from_f32(0.005 + (blk % 8) as f32 * 0.001);
            let d_bits = d_f16.to_bits();
            weights[base + 208] = d_bits as u8;
            weights[base + 209] = (d_bits >> 8) as u8;
            cursor += Q6K_BLOCK_BYTES;
        }
    }
    weights
}


fn make_i2s_weights(n: usize, k: usize, seed: u8) -> Vec<u8> {
    // Layout: n*(k/4) bytes of packed 2-bit weights, then 4 bytes of f32 w_scale.
    // The forward_b_transposed_i2s reads w_scale at b_quantized[n*k/4].
    let packed_bytes = n * k / 4;
    let row_packed_bytes = k / 4;
    let mut out = vec![0u8; packed_bytes + 4];
    for row in 0..n {
        for i in 0..row_packed_bytes {
            let s = seed.wrapping_add(row as u8);
            let b0 = (s.wrapping_add((i as u8).wrapping_mul(4))     % 4) as u8;
            let b1 = (s.wrapping_add((i as u8).wrapping_mul(4).wrapping_add(1)) % 4) as u8;
            let b2 = (s.wrapping_add((i as u8).wrapping_mul(4).wrapping_add(2)) % 4) as u8;
            let b3 = (s.wrapping_add((i as u8).wrapping_mul(4).wrapping_add(3)) % 4) as u8;
            out[row * row_packed_bytes + i] = (b0 << 6) | (b1 << 4) | (b2 << 2) | b3;
        }
    }
    // Append w_scale as f32 (small positive value, same for all rows)
    let scale_bits = 0.01f32.to_ne_bytes();
    out[packed_bytes..packed_bytes + 4].copy_from_slice(&scale_bits);
    out
}

// -- vec_dot-granularity data generation --------------------------------------
//
// Structurally valid quantized weight bytes + real-quantizer activation bytes
// for compare_vec_dot. Weights use seeded random block payloads (any bit
// pattern inside the block is decodable); scales are masked to their valid
// ranges; activations go through the production scalar quantizers
// (quantize_row_q8_0 / quantize_row_q8_k) so the values are the class real
// inference produces.

fn blocks_to_bytes<T: Copy>(blocks: &[T]) -> Vec<u8> {
    let bytes = blocks.len() * std::mem::size_of::<T>();
    unsafe { std::slice::from_raw_parts(blocks.as_ptr() as *const u8, bytes).to_vec() }
}

fn make_vec_dot_weights(format: VecDotFormat, n: usize, seed: u64) -> Vec<u8> {
    use tempura_kernels::ggml::blocks::{
        BlockIQ4NL, BlockIQ4XS, BlockMxfp4, BlockNvfp4, BlockQ2_0, BlockQ4_0, BlockQ4_1, BlockQ4K,
        BlockQ5_0, BlockQ5_1, BlockQ5K, BlockQ6K, BlockQ8_0, BlockTQ1_0, BlockTQ2_0,
    };
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let f16_scale = |rng: &mut rand::rngs::StdRng| {
        half::f16::from_f32(0.01 + rng.random::<f32>() * 0.5).to_bits()
    };
    match format {
        VecDotFormat::Q4_0Q8_0 => {
            let blocks: Vec<BlockQ4_0> = (0..n / 32)
                .map(|_| BlockQ4_0 {
                    d: f16_scale(&mut rng),
                    qs: std::array::from_fn(|_| rng.random::<u8>()),
                })
                .collect();
            blocks_to_bytes(&blocks)
        }
        // Q8_0 weights: quantize a second random f32 row (realistic values,
        // same class the C crossval generates on the activation side).
        VecDotFormat::Q8_0Q8_0 => {
            let src: Vec<f32> = (0..n).map(|_| rng.random::<f32>() * 2.0 - 1.0).collect();
            let mut blocks = vec![BlockQ8_0 { d: 0, qs: [0; 32] }; n / 32];
            tempura_kernels::ggml::quantize::quantize_row_q8_0(&src, &mut blocks);
            blocks_to_bytes(&blocks)
        }
        VecDotFormat::Q4KQ8K => {
            let blocks: Vec<BlockQ4K> = (0..n / 256)
                .map(|_| BlockQ4K {
                    d: f16_scale(&mut rng),
                    dmin: f16_scale(&mut rng),
                    scales: std::array::from_fn(|_| rng.random::<u8>() & 0x3F),
                    qs: std::array::from_fn(|_| rng.random::<u8>()),
                })
                .collect();
            blocks_to_bytes(&blocks)
        }
        // Q5_K (wave-1 step 6): decodable-anywhere payload like the Q4K
        // arm -- random 6-bit scale bytes decode to scales AND mins on
        // both sides identically, so the mins chain participates in the
        // measured band; qh bits make every value 0..31.
        VecDotFormat::Q5KQ8K => {
            let blocks: Vec<BlockQ5K> = (0..n / 256)
                .map(|_| BlockQ5K {
                    d: f16_scale(&mut rng),
                    dmin: f16_scale(&mut rng),
                    scales: std::array::from_fn(|_| rng.random::<u8>() & 0x3F),
                    qh: std::array::from_fn(|_| rng.random::<u8>()),
                    qs: std::array::from_fn(|_| rng.random::<u8>()),
                })
                .collect();
            blocks_to_bytes(&blocks)
        }
        VecDotFormat::Q6KQ8K => {
            let blocks: Vec<BlockQ6K> = (0..n / 256)
                .map(|_| BlockQ6K {
                    ql: std::array::from_fn(|_| rng.random::<u8>()),
                    qh: std::array::from_fn(|_| rng.random::<u8>()),
                    scales: std::array::from_fn(|_| rng.random::<i8>()),
                    d: f16_scale(&mut rng),
                })
                .collect();
            blocks_to_bytes(&blocks)
        }
        // Upstream Q2_0 (the Bonsai format): any payload bit pattern is a
        // decodable 2-bit code; d lives in the first two bytes.
        VecDotFormat::Q2_0Q8_0 => {
            let blocks: Vec<BlockQ2_0> = (0..n / 64)
                .map(|_| BlockQ2_0 {
                    d: f16_scale(&mut rng),
                    qs: std::array::from_fn(|_| rng.random::<u8>()),
                })
                .collect();
            blocks_to_bytes(&blocks)
        }
        VecDotFormat::TQ2_0Q8K => {
            let blocks: Vec<BlockTQ2_0> = (0..n / 256)
                .map(|_| BlockTQ2_0 {
                    qs: std::array::from_fn(|_| rng.random::<u8>()),
                    d: f16_scale(&mut rng),
                })
                .collect();
            blocks_to_bytes(&blocks)
        }
        VecDotFormat::TQ1_0Q8K => {
            let blocks: Vec<BlockTQ1_0> = (0..n / 256)
                .map(|_| BlockTQ1_0 {
                    qs: std::array::from_fn(|_| rng.random::<u8>()),
                    qh: std::array::from_fn(|_| rng.random::<u8>()),
                    d: f16_scale(&mut rng),
                })
                .collect();
            blocks_to_bytes(&blocks)
        }
        // Legacy scalar-only basic quants (wave-1 step 4): structurally
        // valid blocks (f16 scales, any nibble/qh payload decodable).
        VecDotFormat::Q4_1Q8_1 => {
            let blocks: Vec<BlockQ4_1> = (0..n / 32)
                .map(|_| BlockQ4_1 {
                    d: f16_scale(&mut rng),
                    m: f16_scale(&mut rng),
                    qs: std::array::from_fn(|_| rng.random::<u8>()),
                })
                .collect();
            blocks_to_bytes(&blocks)
        }
        VecDotFormat::Q5_0Q8_0 => {
            let blocks: Vec<BlockQ5_0> = (0..n / 32)
                .map(|_| BlockQ5_0 {
                    d: f16_scale(&mut rng),
                    qh: std::array::from_fn(|_| rng.random::<u8>()),
                    qs: std::array::from_fn(|_| rng.random::<u8>()),
                })
                .collect();
            blocks_to_bytes(&blocks)
        }
        VecDotFormat::Q5_1Q8_1 => {
            let blocks: Vec<BlockQ5_1> = (0..n / 32)
                .map(|_| BlockQ5_1 {
                    d: f16_scale(&mut rng),
                    m: f16_scale(&mut rng),
                    qh: std::array::from_fn(|_| rng.random::<u8>()),
                    qs: std::array::from_fn(|_| rng.random::<u8>()),
                })
                .collect();
            blocks_to_bytes(&blocks)
        }
        // Micro-FP: qs any nibble payload; e constrained to the range real
        // quantizers emit for ~0.01-3 magnitude weights (amax ~ 0.5 ->
        // e ~ 124). An unconstrained random e byte hits e ~ 254 and the
        // dot overflows f32 to +-inf (identically on both impls -- the
        // bit-exact class holds, but the helper's rel-to-ref grader NaNs).
        VecDotFormat::MXFP4Q8_0 => {
            let blocks: Vec<BlockMxfp4> = (0..n / 32)
                .map(|_| BlockMxfp4 {
                    e: rng.random_range(100..=150),
                    qs: std::array::from_fn(|_| rng.random::<u8>()),
                })
                .collect();
            blocks_to_bytes(&blocks)
        }
        // NVFP4: d[s] any UE4M3 byte, qs any nibble payload.
        VecDotFormat::NVFP4Q8_0 => {
            let blocks: Vec<BlockNvfp4> = (0..n / 64)
                .map(|_| BlockNvfp4 {
                    d: std::array::from_fn(|_| rng.random::<u8>()),
                    qs: std::array::from_fn(|_| rng.random::<u8>()),
                })
                .collect();
            blocks_to_bytes(&blocks)
        }
        // The IQ LUT formats (the decode leg): structurally valid blocks --
        // every qs nibble and every scale bit pattern decodes on both sides
        // (the kvalues LUT is total; the iq4xs ls extraction folds any 6-bit
        // scale identically in both arms).
        VecDotFormat::IQ4NLQ8_0 => {
            let blocks: Vec<BlockIQ4NL> = (0..n / 32)
                .map(|_| BlockIQ4NL {
                    d: f16_scale(&mut rng),
                    qs: std::array::from_fn(|_| rng.random::<u8>()),
                })
                .collect();
            blocks_to_bytes(&blocks)
        }
        VecDotFormat::IQ4XSQ8K => {
            let blocks: Vec<BlockIQ4XS> = (0..n / 256)
                .map(|_| BlockIQ4XS {
                    d: f16_scale(&mut rng),
                    scales_h: rng.random::<u16>(),
                    scales_l: std::array::from_fn(|_| rng.random::<u8>()),
                    qs: std::array::from_fn(|_| rng.random::<u8>()),
                })
                .collect();
            blocks_to_bytes(&blocks)
        }
    }
}

fn make_vec_dot_activations(format: VecDotFormat, n: usize, seed: u64) -> Vec<u8> {
    use tempura_kernels::ggml::blocks::{BlockQ8K, BlockQ8_0, BlockQ8_1};
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let src: Vec<f32> = (0..n).map(|_| rng.random::<f32>() * 2.0 - 1.0).collect();
    match format {
        VecDotFormat::Q4_0Q8_0 | VecDotFormat::Q8_0Q8_0 | VecDotFormat::Q2_0Q8_0
        | VecDotFormat::Q5_0Q8_0 | VecDotFormat::MXFP4Q8_0 | VecDotFormat::NVFP4Q8_0
        | VecDotFormat::IQ4NLQ8_0 => {
            let mut blocks = vec![BlockQ8_0 { d: 0, qs: [0; 32] }; n / 32];
            tempura_kernels::ggml::quantize::quantize_row_q8_0(&src, &mut blocks);
            blocks_to_bytes(&blocks)
        }
        // The Q8_1 activation side (f16 d + f16 s sum term), via tempura's
        // real scalar quantizer -- the same class the C vectors generate.
        VecDotFormat::Q4_1Q8_1 | VecDotFormat::Q5_1Q8_1 => {
            let mut blocks = vec![BlockQ8_1 { d: 0, s: 0, qs: [0; 32] }; n / 32];
            tempura_kernels::ggml::quantize::quantize_row_q8_1(&src, &mut blocks);
            blocks_to_bytes(&blocks)
        }
        VecDotFormat::Q4KQ8K | VecDotFormat::Q5KQ8K | VecDotFormat::Q6KQ8K
        | VecDotFormat::TQ2_0Q8K
        | VecDotFormat::TQ1_0Q8K
        | VecDotFormat::IQ4XSQ8K => {
            let mut blocks = vec![
                BlockQ8K {
                    d: 0.0,
                    qs: [0i8; 256],
                    bsums: [0i16; 16],
                };
                n / 256
            ];
            tempura_kernels::ggml::quantize::quantize_row_q8_k(&src, &mut blocks);
            blocks_to_bytes(&blocks)
        }
    }
}

fn compare_vec_dot_single(
    format: VecDotFormat,
    ref_dot: &dyn Fn(usize, &[u8], &[u8]) -> f32,
    opt_dot: &dyn Fn(usize, &[u8], &[u8]) -> f32,
    n: usize,
    rel_tol: f32,
) -> KernelTestResult {
    let test_name = format!("vec_dot {:?} n={}", format, n);
    let bs = format.block_size();
    if n % bs != 0 || n == 0 {
        return KernelTestResult {
            test_name,
            pass: false,
            max_abs_diff: f32::NAN,
            l2_distance: f32::NAN,
            detail: format!("n={n} not a positive multiple of block size {bs}"),
        };
    }

    // Distinct seeds per side so a pathological case (both impls reading the
    // same buffer, aliasing bugs) cannot pass by construction.
    let weights = make_vec_dot_weights(format, n, 0xC0FFEE);
    let activations = make_vec_dot_activations(format, n, 0xBADF00D);

    let out_ref = ref_dot(n, &weights, &activations);
    let out_opt = opt_dot(n, &weights, &activations);

    let mad = (out_ref - out_opt).abs();
    let l2 = mad; // single output element: l2 == abs diff
    let rel_err = if out_ref.abs() > 1e-6 {
        mad / out_ref.abs()
    } else {
        mad
    };

    let pass = rel_err <= rel_tol;
    KernelTestResult {
        test_name,
        pass,
        max_abs_diff: mad,
        l2_distance: l2,
        detail: if pass {
            format!("rel_err={rel_err:.3e} within tol={rel_tol:.3e}")
        } else {
            format!(
                "rel_err={rel_err:.3e} exceeds tol={rel_tol:.3e} (ref={out_ref:.6}, opt={out_opt:.6})"
            )
        },
    }
}

fn compare_preq_dot_q8_single(
    ref_dot: &dyn Fn(usize, &[u8], &[i8], &[f32], &[f32]) -> f32,
    opt_dot: &dyn Fn(usize, &[u8], &[i8], &[f32], &[f32]) -> f32,
    n: usize,
    rel_tol: f32,
) -> KernelTestResult {
    let test_name = format!("preq_dot_q8 n={n}");
    if n == 0 || n % 256 != 0 {
        return KernelTestResult {
            test_name,
            pass: false,
            max_abs_diff: f32::NAN,
            l2_distance: f32::NAN,
            detail: format!("n={n} not a positive multiple of block size 256"),
        };
    }
    let weights = make_vec_dot_weights(VecDotFormat::Q4KQ8K, n, 0xC0FFEE);
    // Production quantizer over the same seeded-activation class the
    // vec_dot arms use; distinct seed from the weights.
    let src: Vec<f32> = {
        let mut rng = rand::rngs::StdRng::seed_from_u64(0xBADF00D);
        (0..n).map(|_| rng.random::<f32>() * 2.0 - 1.0).collect()
    };
    let preq = tempura_kernels::quantized::PreQuantizedActivations::from_f32(&src);
    if preq.q8.len() != n || preq.scales.len() != n / 256 || preq.group_sums_q4k.len() != n / 32 {
        return KernelTestResult {
            test_name,
            pass: false,
            max_abs_diff: f32::NAN,
            l2_distance: f32::NAN,
            detail: "production quantizer did not fill the preq row (host without \
                     AVX2+FMA fills q8 empty -- the q8k-family arms skip there; \
                     this arm is x86_64+AVX2-gated at the test)"
                .into(),
        };
    }
    let out_ref = ref_dot(n, &weights, &preq.q8, &preq.scales, &preq.group_sums_q4k);
    let out_opt = opt_dot(n, &weights, &preq.q8, &preq.scales, &preq.group_sums_q4k);
    let mad = (out_ref - out_opt).abs();
    let rel_err = if out_ref.abs() > 1e-6 {
        mad / out_ref.abs()
    } else {
        mad
    };
    grade_single_output(&test_name, out_ref, out_opt, rel_err, rel_tol)
}

fn compare_f32_dot_q6k_single(
    ref_dot: &dyn Fn(usize, &[u8], &[f32]) -> f32,
    opt_dot: &dyn Fn(usize, &[u8], &[f32]) -> f32,
    n: usize,
    rel_tol: f32,
) -> KernelTestResult {
    let test_name = format!("f32_dot_q6k n={n}");
    if n == 0 || n % 256 != 0 {
        return KernelTestResult {
            test_name,
            pass: false,
            max_abs_diff: f32::NAN,
            l2_distance: f32::NAN,
            detail: format!("n={n} not a positive multiple of block size 256"),
        };
    }
    let weights = make_vec_dot_weights(VecDotFormat::Q6KQ8K, n, 0xC0FFEE);
    let acts: Vec<f32> = {
        let mut rng = rand::rngs::StdRng::seed_from_u64(0xBADF00D);
        (0..n).map(|_| rng.random::<f32>() * 2.0 - 1.0).collect()
    };
    let out_ref = ref_dot(n, &weights, &acts);
    let out_opt = opt_dot(n, &weights, &acts);
    let mad = (out_ref - out_opt).abs();
    let rel_err = if out_ref.abs() > 1e-6 {
        mad / out_ref.abs()
    } else {
        mad
    };
    grade_single_output(&test_name, out_ref, out_opt, rel_err, rel_tol)
}

/// SCAFFOLD SIMD R1-②: one shape of the `compare_f32_dot` arms -- raw
/// f32 rows through both impls, graded CANCELLATION-AWARE against the
/// f64 sum of |x_i*y_i| (see the method docs).
fn compare_f32_dot_single(
    ref_dot: &dyn Fn(&[f32], &[f32]) -> f32,
    opt_dot: &dyn Fn(&[f32], &[f32]) -> f32,
    n: usize,
    rel_tol: f32,
) -> KernelTestResult {
    use rand::rngs::StdRng;
    use rand::SeedableRng;
    let test_name = format!("f32_dot n={n}");
    if n == 0 {
        return KernelTestResult {
            test_name,
            pass: false,
            max_abs_diff: f32::NAN,
            l2_distance: f32::NAN,
            detail: "n=0".to_string(),
        };
    }
    let mut rng = StdRng::seed_from_u64(0x5CAFF01D);
    let x: Vec<f32> = (0..n).map(|_| rng.random::<f32>() * 2.0 - 1.0).collect();
    let y: Vec<f32> = (0..n).map(|_| rng.random::<f32>() * 2.0 - 1.0).collect();
    let out_ref = ref_dot(&x, &y);
    let out_opt = opt_dot(&x, &y);
    let absum: f64 = x
        .iter()
        .zip(&y)
        .map(|(a, b)| ((a * b) as f64).abs())
        .sum();
    let mad = (out_ref - out_opt).abs();
    let rel_err = (mad as f64 / (absum + 1e-30)) as f32;
    let detail = format!(
        "ref={out_ref:.9} opt={out_opt:.9} |diff|={mad:.3e} absum={absum:.3e} rel-to-absum={rel_err:.3e}"
    );
    let pass = (mad as f64) <= rel_tol as f64 * absum + 1e-6;
    KernelTestResult {
        test_name,
        pass,
        max_abs_diff: mad,
        l2_distance: mad,
        detail,
    }
}

/// IQ-1 (tiled driver): one shape of the compare_gemm_iq4xs arms. The
/// absum grader mirrors the generic integer stage's term magnitudes (the
/// cancellation-aware denominator -- see the method docs).
fn compare_gemm_iq4xs_single(
    ref_gemm: &dyn Fn(usize, usize, usize, &[u8], &[u8], &mut [f32]),
    opt_gemm: &dyn Fn(usize, usize, usize, &[u8], &[u8], &mut [f32]),
    m: usize,
    n: usize,
    k: usize,
    rel_tol: f32,
) -> KernelTestResult {
    let test_name = format!("gemm_iq4xs m={m} n={n} k={k}");
    if m < 8 || k == 0 || k % 256 != 0 || n == 0 {
        return KernelTestResult {
            test_name,
            pass: false,
            max_abs_diff: f32::NAN,
            l2_distance: f32::NAN,
            detail: format!("shape ({m},{n},{k}) outside the tiled surface (m>=8, n>=1, k%256==0)"),
        };
    }
    let weights = make_gemm_iq4xs_weights(n, k, 0xC0FFEE);
    let acts_q8k = make_gemm_iq4xs_acts(m, k, 0xBADF00D);

    let mut out_ref = vec![0.0f32; m * n];
    let mut out_opt = vec![0.0f32; m * n];
    ref_gemm(m, n, k, &weights, &acts_q8k, &mut out_ref);
    opt_gemm(m, n, k, &weights, &acts_q8k, &mut out_opt);

    let absum = gemm_iq4xs_absum(&weights, &acts_q8k, m, n, k);
    let mut max_abs = 0.0f32;
    let mut max_ratio = 0.0f32;
    let mut worst = usize::MAX;
    let mut bad: Option<(usize, f32, f32, f32)> = None;
    for i in 0..m * n {
        let d = (out_ref[i] - out_opt[i]).abs();
        if rel_tol == 0.0 {
            if out_ref[i].to_bits() != out_opt[i].to_bits() && bad.is_none() {
                bad = Some((i, out_ref[i], out_opt[i], absum[i]));
            }
        } else if d > rel_tol * absum[i] + 1e-6 && bad.is_none() {
            bad = Some((i, out_ref[i], out_opt[i], absum[i]));
        }
        max_abs = max_abs.max(d);
        let ratio = d / absum[i].max(1e-6);
        if ratio > max_ratio {
            max_ratio = ratio;
            worst = i;
        }
    }
    let pass = bad.is_none();
    KernelTestResult {
        test_name,
        pass,
        max_abs_diff: max_abs,
        l2_distance: max_abs, // dst-matrix grade: max_abs is the l-inf distance
        detail: if pass {
            format!(
                "max_|got-ref|/absum={max_ratio:.3e} (worst idx {worst}) within tol={rel_tol:.3e}"
            )
        } else {
            format!(
                "exceeds {rel_tol:.3e}*absum at idx {:?} (ref={:?} opt={:?} absum={:?})",
                bad.map(|b| b.0),
                bad.map(|b| b.1),
                bad.map(|b| b.2),
                bad.map(|b| b.3)
            )
        },
    }
}

/// Seeded random IQ4_XS weight blocks for the gemm arms: any payload bit
/// pattern inside a block is decodable (scales_h random u16, scales_l/qs
/// random bytes), d a positive f16 scale.
fn make_gemm_iq4xs_weights(n: usize, k: usize, seed: u64) -> Vec<u8> {
    use tempura_kernels::ggml::blocks::BlockIQ4XS;
    use tempura_kernels::ggml::helpers::f32_to_f16;
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let blocks: Vec<BlockIQ4XS> = (0..n * (k / 256))
        .map(|_| BlockIQ4XS {
            d: f32_to_f16(0.05 + rng.random::<f32>() * 0.5),
            scales_h: rng.random::<u16>(),
            scales_l: std::array::from_fn(|_| rng.random::<u8>()),
            qs: std::array::from_fn(|_| rng.random::<u8>()),
        })
        .collect();
    let bytes = blocks.len() * std::mem::size_of::<BlockIQ4XS>();
    unsafe { std::slice::from_raw_parts(blocks.as_ptr() as *const u8, bytes).to_vec() }
}

/// The PRE-QUANTIZED q8_K activation bytes via the production scalar
/// quantizer over seeded random f32 rows: [m, k] ROW-MAJOR q8_K blocks
/// (the PreQuantizedQ8/mul_mat_q format both tiled arms consume).
fn make_gemm_iq4xs_acts(m: usize, k: usize, seed: u64) -> Vec<u8> {
    use tempura_kernels::ggml::blocks::BlockQ8K;
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let src: Vec<f32> = (0..m * k).map(|_| rng.random::<f32>() * 2.0 - 1.0).collect();
    let kblocks = k / 256;
    let mut blocks = vec![unsafe { std::mem::zeroed::<BlockQ8K>() }; m * kblocks];
    for r in 0..m {
        let mut row = &mut blocks[r * kblocks..(r + 1) * kblocks];
        tempura_kernels::ggml::quantize::quantize_row_q8_k(&src[r * k..(r + 1) * k], &mut row);
    }
    let bytes = blocks.len() * std::mem::size_of::<BlockQ8K>();
    unsafe { std::slice::from_raw_parts(blocks.as_ptr() as *const u8, bytes).to_vec() }
}

/// Per-element sum of |(d*yd*ls)*gd| over the generic integer stage -- the
/// cancellation-aware band denominator (mirrors
/// ggml_vec_dot_iq4_xs_q8_k_generic's extraction exactly).
fn gemm_iq4xs_absum(w: &[u8], aq: &[u8], m: usize, n: usize, k: usize) -> Vec<f32> {
    use tempura_kernels::ggml::blocks::{cast_blocks, BlockIQ4XS, BlockQ8K};
    use tempura_kernels::ggml::helpers::f16_to_f32;
    use tempura_kernels::ggml::iq_tables::KVALUES_IQ4NL;
    let kblocks = k / 256;
    let w_blocks: &[BlockIQ4XS] = cast_blocks(w, std::mem::size_of::<BlockIQ4XS>());
    let a_blocks: &[BlockQ8K] = cast_blocks(aq, std::mem::size_of::<BlockQ8K>());
    let mut out = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut absum = 0.0f32;
            for b in 0..kblocks {
                let x = &w_blocks[col * kblocks + b];
                let y = &a_blocks[row * kblocks + b];
                let d4d8 = f16_to_f32(x.d) * y.d;
                let mut h = x.scales_h;
                for ib in (0..8usize).step_by(2) {
                    let l1 = (((x.scales_l[ib / 2] & 0xF) | (((h << 4) as u8 & 0x30))) as i32)
                        - 32;
                    let l2 = (((x.scales_l[ib / 2] >> 4) | (((h << 2) as u8 & 0x30))) as i32)
                        - 32;
                    h >>= 4;
                    for (g, ls) in [(ib, l1), (ib + 1, l2)] {
                        let mut gd = 0i32;
                        for j in 0..16 {
                            gd += y.qs[32 * g + j] as i32
                                * KVALUES_IQ4NL[(x.qs[16 * g + j] & 0xF) as usize] as i32;
                            gd += y.qs[32 * g + 16 + j] as i32
                                * KVALUES_IQ4NL[(x.qs[16 * g + j] >> 4) as usize] as i32;
                        }
                        absum += (d4d8 * ls as f32).abs() * gd.abs() as f32;
                    }
                }
            }
            out[row * n + col] = absum;
        }
    }
    out
}

/// Seeded random GRID weight blocks for the gemm arms: the byte-level
/// builder (the gemm_slice_bench pattern -- every landed grid block has
/// d: u16 as its FIRST field per the C static asserts; any payload bit
/// pattern inside a block is decodable per the IQ-0 no-panic harnesses).
fn make_gemm_grid_weights(
    n: usize,
    k: usize,
    seed: u64,
    fmt: tempura_kernels::ggml::tiled::TiledFormat,
) -> Vec<u8> {
    use tempura_kernels::ggml::helpers::f32_to_f16;
    use tempura_kernels::ggml::tiled::TiledFormat;
    let bs = fmt.block_size();
    let kblocks = k / 256;
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut w: Vec<u8> = Vec::with_capacity(n * kblocks * bs);
    for _ in 0..n * kblocks {
        let mut blk = vec![0u8; bs];
        let d = f32_to_f16(0.05 + rng.random::<f32>() * 0.5);
        blk[0..2].copy_from_slice(&d.to_le_bytes());
        // IQ-3b: the min-bearing K-quants carry dmin at offset 2 -- a
        // random u16 there hits the f16 NaN/Inf classes and the absum
        // arms grade garbage. Controlled finite f16 for Q4K/Q5K; for
        // Q6K offset 2..4 is ql (any byte valid, so the write is
        // harmless and keeps ONE builder for the family).
        let kq = matches!(fmt, TiledFormat::Q4K | TiledFormat::Q5K | TiledFormat::Q6K);
        if kq {
            let dmin = f32_to_f16(0.02 + rng.random::<f32>() * 0.3);
            blk[2..4].copy_from_slice(&dmin.to_le_bytes());
        } else {
            blk[2] = rng.random::<u8>();
            blk[3] = rng.random::<u8>();
        }
        for b in 4..bs {
            blk[b] = rng.random::<u8>();
        }
        w.extend_from_slice(&blk);
    }
    w
}

/// Per-element cancellation-aware band denominator for the grid arms --
/// computed THROUGH THE TILE (the format-agnostic route that decouples
/// this comparator from the five per-format code extractions): each
/// weight block unpacks via the production IQ-0 unpacker into a 1-row
/// tile (biased codes + scales + the format-folded d -- the SAME values
/// the tiled arms consume), then absum += |d1 * d0 * scale_s| * |corr_s|
/// per subblock, mirroring the arms' fold terms.
#[allow(clippy::too_many_arguments)]
fn gemm_grid_absum(
    fmt: tempura_kernels::ggml::tiled::TiledFormat,
    w: &[u8],
    aq: &[u8],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f32> {
    use tempura_kernels::ggml::blocks::{cast_blocks, BlockIQ2S, BlockIQ2XS, BlockIQ2XXS, BlockIQ3S, BlockIQ3XXS, BlockQ4K, BlockQ5K, BlockQ6K, BlockQ8K};
    use tempura_kernels::ggml::tiled::unpack::{
        unpack_iq2_s, unpack_iq2_xs, unpack_iq2_xxs, unpack_iq3_s, unpack_iq3_xxs, unpack_q4_k,
        unpack_q5_k, unpack_q6_k,
    };
    use tempura_kernels::ggml::tiled::tile::{TileSrc0, TILE_K};

    let kblocks = k / 256;
    let subblk = match fmt.nb() {
        16 => 16usize,
        _ => 32,
    };
    let nb = 256 / subblk;
    let bs = fmt.block_size();
    // IQ-3b: the K-quant class pins -- raw codes (BIAS=0) + the live
    // mins chain for Q4K/Q5K; the debiased 6-bit field (BIAS=32) for
    // Q6K. The grid family keeps BIAS=128/HAS_MIN=false.
    let (bias, has_min) = match fmt {
        tempura_kernels::ggml::tiled::TiledFormat::Q4K
        | tempura_kernels::ggml::tiled::TiledFormat::Q5K => (0i32, true),
        tempura_kernels::ggml::tiled::TiledFormat::Q6K => (32i32, false),
        _ => (128i32, false),
    };
    let a_blocks: &[BlockQ8K] = cast_blocks(aq, std::mem::size_of::<BlockQ8K>());
    let mut out = vec![0.0f32; m * n];
    // one-block tile, reused per column-block (the unpackers overwrite
    // every field they read; zeroing is the pad contract for rows > n_rows)
    let mut t0_8: TileSrc0<1, 1, 8> = TileSrc0::zeroed();
    let mut t0_16: TileSrc0<1, 1, 16> = TileSrc0::zeroed();
    for col in 0..n {
        for b in 0..kblocks {
            let wblk = &w[(col * kblocks + b) * bs..(col * kblocks + b + 1) * bs];
            match fmt {
                tempura_kernels::ggml::tiled::TiledFormat::Iq2Xxs => {
                    let wb: &[BlockIQ2XXS] = cast_blocks(wblk, bs);
                    unpack_iq2_xxs(wb, 1, 1, &mut t0_8);
                }
                tempura_kernels::ggml::tiled::TiledFormat::Iq3Xxs => {
                    let wb: &[BlockIQ3XXS] = cast_blocks(wblk, bs);
                    unpack_iq3_xxs(wb, 1, 1, &mut t0_8);
                }
                tempura_kernels::ggml::tiled::TiledFormat::Iq3S => {
                    let wb: &[BlockIQ3S] = cast_blocks(wblk, bs);
                    unpack_iq3_s(wb, 1, 1, &mut t0_8);
                }
                tempura_kernels::ggml::tiled::TiledFormat::Iq2Xs => {
                    let wb: &[BlockIQ2XS] = cast_blocks(wblk, bs);
                    unpack_iq2_xs(wb, 1, 1, &mut t0_16);
                }
                tempura_kernels::ggml::tiled::TiledFormat::Iq2S => {
                    let wb: &[BlockIQ2S] = cast_blocks(wblk, bs);
                    unpack_iq2_s(wb, 1, 1, &mut t0_16);
                }
                tempura_kernels::ggml::tiled::TiledFormat::Iq4Xs => unreachable!("iq4xs uses the iq4xs comparator"),
                tempura_kernels::ggml::tiled::TiledFormat::Q4K => {
                    let wb: &[BlockQ4K] = cast_blocks(wblk, bs);
                    unpack_q4_k(wb, 1, 1, &mut t0_8);
                }
                tempura_kernels::ggml::tiled::TiledFormat::Q5K => {
                    let wb: &[BlockQ5K] = cast_blocks(wblk, bs);
                    unpack_q5_k(wb, 1, 1, &mut t0_8);
                }
                tempura_kernels::ggml::tiled::TiledFormat::Q6K => {
                    let wb: &[BlockQ6K] = cast_blocks(wblk, bs);
                    unpack_q6_k(wb, 1, 1, &mut t0_16);
                }
            };
            // the two tile instantiations differ only in the scales width;
            // walk them separately (the arrays are different TYPES)
            if nb == 8 {
                let codes = &t0_8.q[0][0];
                let scales = &t0_8.scales[0][0];
                let d0 = t0_8.d[0][0];
                let dmin0 = t0_8.dmin[0][0];
                let mins = &t0_8.mins[0][0];
                for row in 0..m {
                    let y = &a_blocks[row * kblocks + b];
                    let mut absum = 0.0f32;
                    for sb in 0..nb {
                        let mut corr = 0i32;
                        for e in 0..subblk {
                            corr += (codes[sb * subblk + e] as i32 - bias)
                                * y.qs[sb * subblk + e] as i32;
                        }
                        absum += (y.d * d0 * scales[sb] as f32).abs() * corr.abs() as f32;
                        if has_min {
                            // the mins fold's denominator term: the
                            // subblock's per-16 bsums (the quantizer's
                            // own sums, exactly what the arms consume)
                            let bsum = y.bsums[2 * sb] as i32 + y.bsums[2 * sb + 1] as i32;
                            absum += (y.d * dmin0 * mins[sb] as f32).abs() * bsum.abs() as f32;
                        }
                    }
                    out[row * n + col] += absum;
                }
            } else {
                let codes = &t0_16.q[0][0];
                let scales = &t0_16.scales[0][0];
                let d0 = t0_16.d[0][0];
                for row in 0..m {
                    let y = &a_blocks[row * kblocks + b];
                    let mut absum = 0.0f32;
                    for sb in 0..nb {
                        let mut corr = 0i32;
                        for e in 0..subblk {
                            corr += (codes[sb * subblk + e] as i32 - bias)
                                * y.qs[sb * subblk + e] as i32;
                        }
                        absum += (y.d * d0 * scales[sb] as f32).abs() * corr.abs() as f32;
                        if has_min {
                            // SUBBLK=16: one bsum per subblock
                            let bsum = y.bsums[sb] as i32;
                            let dmin0 = t0_16.dmin[0][0];
                            let mins = &t0_16.mins[0][0];
                            absum += (y.d * dmin0 * mins[sb] as f32).abs() * bsum.abs() as f32;
                        }
                    }
                    out[row * n + col] += absum;
                }
            }
        }
    }
    let _ = TILE_K;
    out
}

/// One shape of the grid gemm arms (the compare_gemm_iq4xs_single
/// structure; the format-coupled pieces -- weight builder + absum
/// extraction -- are the grid generics above).
#[allow(clippy::too_many_arguments)]
fn compare_gemm_grid_single(
    name: &str,
    fmt: tempura_kernels::ggml::tiled::TiledFormat,
    ref_gemm: &dyn Fn(usize, usize, usize, &[u8], &[u8], &mut [f32]),
    opt_gemm: &dyn Fn(usize, usize, usize, &[u8], &[u8], &mut [f32]),
    m: usize,
    n: usize,
    k: usize,
    rel_tol: f32,
) -> KernelTestResult {
    let test_name = format!("gemm_grid[{name}] m={m} n={n} k={k}");
    if m < 8 || k == 0 || k % 256 != 0 || n == 0 {
        return KernelTestResult {
            test_name,
            pass: false,
            max_abs_diff: f32::NAN,
            l2_distance: f32::NAN,
            detail: format!("shape ({m},{n},{k}) outside the tiled surface"),
        };
    }
    let weights = make_gemm_grid_weights(n, k, 0xC0FFEE, fmt);
    let acts_q8k = make_gemm_iq4xs_acts(m, k, 0xBADF00D);

    let mut out_ref = vec![0.0f32; m * n];
    let mut out_opt = vec![0.0f32; m * n];
    ref_gemm(m, n, k, &weights, &acts_q8k, &mut out_ref);
    opt_gemm(m, n, k, &weights, &acts_q8k, &mut out_opt);

    let absum = gemm_grid_absum(fmt, &weights, &acts_q8k, m, n, k);
    let mut max_abs = 0.0f32;
    let mut max_ratio = 0.0f32;
    let mut worst = usize::MAX;
    let mut bad: Option<(usize, f32, f32, f32)> = None;
    for i in 0..m * n {
        let d = (out_ref[i] - out_opt[i]).abs();
        if rel_tol == 0.0 {
            if out_ref[i].to_bits() != out_opt[i].to_bits() && bad.is_none() {
                bad = Some((i, out_ref[i], out_opt[i], absum[i]));
            }
        } else if d > rel_tol * absum[i] + 1e-6 && bad.is_none() {
            bad = Some((i, out_ref[i], out_opt[i], absum[i]));
        }
        max_abs = max_abs.max(d);
        let ratio = d / absum[i].max(1e-6);
        if ratio > max_ratio {
            max_ratio = ratio;
            worst = i;
        }
    }
    let pass = bad.is_none();
    KernelTestResult {
        test_name,
        pass,
        max_abs_diff: max_abs,
        l2_distance: max_abs,
        detail: if pass {
            format!(
                "max_|got-ref|/absum={max_ratio:.3e} (worst idx {worst}) within tol={rel_tol:.3e}"
            )
        } else {
            format!(
                "exceeds {rel_tol:.3e}*absum at idx {:?} (ref={:?} opt={:?} absum={:?})",
                bad.map(|b| b.0),
                bad.map(|b| b.1),
                bad.map(|b| b.2),
                bad.map(|b| b.3)
            )
        },
    }
}

/// Shared tail of the single-output compare arms (the compare_vec_dot
/// grading, factored for the wave-2 preq siblings).
fn grade_single_output(
    test_name: &str,
    out_ref: f32,
    out_opt: f32,
    rel_err: f32,
    rel_tol: f32,
) -> KernelTestResult {
    let pass = rel_err <= rel_tol;
    let mad = (out_ref - out_opt).abs();
    KernelTestResult {
        test_name: test_name.into(),
        pass,
        max_abs_diff: mad,
        l2_distance: mad,
        detail: if pass {
            format!("rel_err={rel_err:.3e} within tol={rel_tol:.3e}")
        } else {
            format!(
                "rel_err={rel_err:.3e} exceeds tol={rel_tol:.3e} (ref={out_ref:.6}, opt={out_opt:.6})"
            )
        },
    }
}

fn compare_quantize_single(
    format: QuantizeFormat,
    ref_q: &dyn Fn(&[f32], &mut [u8]),
    opt_q: &dyn Fn(&[f32], &mut [u8]),
    n: usize,
    rel_tol: f32,
) -> KernelTestResult {
    let test_name = format!("quantize {:?} n={}", format, n);
    let bs = format.block_size();
    if n % bs != 0 || n == 0 {
        return KernelTestResult {
            test_name,
            pass: false,
            max_abs_diff: f32::NAN,
            l2_distance: f32::NAN,
            detail: format!("n={n} not a positive multiple of block size {bs}"),
        };
    }

    let ty = format.ggml_type();
    let out_bytes = tempura_kernels::ggml::quantize::quantized_row_size(n, ty);
    let src: Vec<f32> = {
        let mut rng = rand::rngs::StdRng::seed_from_u64(0x5EED);
        (0..n).map(|_| rng.random::<f32>() * 2.0 - 1.0).collect()
    };

    let mut a = vec![0u8; out_bytes];
    let mut b = vec![0u8; out_bytes];
    ref_q(&src, &mut a);
    opt_q(&src, &mut b);

    // Both buffers are zero-initialized: bytes neither impl writes match
    // trivially -- ABSOLUTE drift of a skipped byte is caught by the C-vector
    // crossval, this arm grades the two impls against each other.
    let mismatches = a
        .iter()
        .zip(b.iter())
        .filter(|(x, y)| x != y)
        .count();
    let fraction = mismatches as f32 / a.len() as f32;
    let pass = fraction <= rel_tol;
    KernelTestResult {
        test_name,
        pass,
        max_abs_diff: fraction,
        l2_distance: 0.0, // byte grading has no l2; the fraction is in max_abs_diff
        detail: if pass {
            format!("{mismatches}/{} bytes differ (fraction {fraction:.3e} <= tol {rel_tol:.3e})", a.len())
        } else {
            format!("{mismatches}/{} bytes differ (fraction {fraction:.3e} EXCEEDS tol {rel_tol:.3e})", a.len())
        },
    }
}

fn make_dequant_weights(format: DequantFormat, n: usize, seed: u64) -> Vec<u8> {
    use tempura_kernels::ggml::blocks::*;
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let f16_scale = |rng: &mut rand::rngs::StdRng| {
        half::f16::from_f32(0.01 + rng.random::<f32>() * 0.5).to_bits()
    };
    match format {
        DequantFormat::Q4_0 => {
            let blocks: Vec<BlockQ4_0> = (0..n / 32)
                .map(|_| BlockQ4_0 {
                    d: f16_scale(&mut rng),
                    qs: std::array::from_fn(|_| rng.random::<u8>()),
                })
                .collect();
            blocks_to_bytes(&blocks)
        }
        DequantFormat::IQ4NL => {
            let blocks: Vec<BlockIQ4NL> = (0..n / 32)
                .map(|_| BlockIQ4NL {
                    d: f16_scale(&mut rng),
                    qs: std::array::from_fn(|_| rng.random::<u8>()),
                })
                .collect();
            blocks_to_bytes(&blocks)
        }
        DequantFormat::Q4K => {
            let blocks: Vec<BlockQ4K> = (0..n / 256)
                .map(|_| BlockQ4K {
                    d: f16_scale(&mut rng),
                    dmin: f16_scale(&mut rng),
                    scales: std::array::from_fn(|_| rng.random::<u8>() & 0x3F),
                    qs: std::array::from_fn(|_| rng.random::<u8>()),
                })
                .collect();
            blocks_to_bytes(&blocks)
        }
        DequantFormat::Q6K => {
            let blocks: Vec<BlockQ6K> = (0..n / 256)
                .map(|_| BlockQ6K {
                    ql: std::array::from_fn(|_| rng.random::<u8>()),
                    qh: std::array::from_fn(|_| rng.random::<u8>()),
                    scales: std::array::from_fn(|_| rng.random::<i8>()),
                    d: f16_scale(&mut rng),
                })
                .collect();
            blocks_to_bytes(&blocks)
        }
        DequantFormat::Q5K => {
            let blocks: Vec<BlockQ5K> = (0..n / 256)
                .map(|_| BlockQ5K {
                    d: f16_scale(&mut rng),
                    dmin: f16_scale(&mut rng),
                    scales: std::array::from_fn(|_| rng.random::<u8>() & 0x3F),
                    qh: std::array::from_fn(|_| rng.random::<u8>()),
                    qs: std::array::from_fn(|_| rng.random::<u8>()),
                })
                .collect();
            blocks_to_bytes(&blocks)
        }
        DequantFormat::Q2K => {
            let blocks: Vec<BlockQ2K> = (0..n / 256)
                .map(|_| BlockQ2K {
                    scales: std::array::from_fn(|_| rng.random::<u8>()),
                    qs: std::array::from_fn(|_| rng.random::<u8>()),
                    d: f16_scale(&mut rng),
                    dmin: f16_scale(&mut rng),
                })
                .collect();
            blocks_to_bytes(&blocks)
        }
        DequantFormat::Q3K => {
            let blocks: Vec<BlockQ3K> = (0..n / 256)
                .map(|_| BlockQ3K {
                    hmask: std::array::from_fn(|_| rng.random::<u8>()),
                    qs: std::array::from_fn(|_| rng.random::<u8>()),
                    scales: std::array::from_fn(|_| rng.random::<u8>()),
                    d: f16_scale(&mut rng),
                })
                .collect();
            blocks_to_bytes(&blocks)
        }
        DequantFormat::IQ4XS => {
            let blocks: Vec<BlockIQ4XS> = (0..n / 256)
                .map(|_| BlockIQ4XS {
                    d: f16_scale(&mut rng),
                    scales_h: rng.random::<u16>(),
                    scales_l: std::array::from_fn(|_| rng.random::<u8>()),
                    qs: std::array::from_fn(|_| rng.random::<u8>()),
                })
                .collect();
            blocks_to_bytes(&blocks)
        }
        DequantFormat::Q2_0 => {
            let blocks: Vec<BlockQ2_0> = (0..n / 64)
                .map(|_| BlockQ2_0 {
                    d: f16_scale(&mut rng),
                    qs: std::array::from_fn(|_| rng.random::<u8>()),
                })
                .collect();
            blocks_to_bytes(&blocks)
        }
        DequantFormat::TQ2_0 => {
            let blocks: Vec<BlockTQ2_0> = (0..n / 256)
                .map(|_| BlockTQ2_0 {
                    qs: std::array::from_fn(|_| rng.random::<u8>()),
                    d: f16_scale(&mut rng),
                })
                .collect();
            blocks_to_bytes(&blocks)
        }
        DequantFormat::TQ1_0 => {
            let blocks: Vec<BlockTQ1_0> = (0..n / 256)
                .map(|_| BlockTQ1_0 {
                    qs: std::array::from_fn(|_| rng.random::<u8>()),
                    qh: std::array::from_fn(|_| rng.random::<u8>()),
                    d: f16_scale(&mut rng),
                })
                .collect();
            blocks_to_bytes(&blocks)
        }
        // Legacy scalar-only basic quants + micro-FP (wave-1 step 4).
        DequantFormat::Q4_1 => {
            let blocks: Vec<BlockQ4_1> = (0..n / 32)
                .map(|_| BlockQ4_1 {
                    d: f16_scale(&mut rng),
                    m: f16_scale(&mut rng),
                    qs: std::array::from_fn(|_| rng.random::<u8>()),
                })
                .collect();
            blocks_to_bytes(&blocks)
        }
        DequantFormat::Q5_0 => {
            let blocks: Vec<BlockQ5_0> = (0..n / 32)
                .map(|_| BlockQ5_0 {
                    d: f16_scale(&mut rng),
                    qh: std::array::from_fn(|_| rng.random::<u8>()),
                    qs: std::array::from_fn(|_| rng.random::<u8>()),
                })
                .collect();
            blocks_to_bytes(&blocks)
        }
        DequantFormat::Q5_1 => {
            let blocks: Vec<BlockQ5_1> = (0..n / 32)
                .map(|_| BlockQ5_1 {
                    d: f16_scale(&mut rng),
                    m: f16_scale(&mut rng),
                    qh: std::array::from_fn(|_| rng.random::<u8>()),
                    qs: std::array::from_fn(|_| rng.random::<u8>()),
                })
                .collect();
            blocks_to_bytes(&blocks)
        }
        DequantFormat::MXFP4 => {
            let blocks: Vec<BlockMxfp4> = (0..n / 32)
                .map(|_| BlockMxfp4 {
                    e: rng.random_range(100..=150),
                    qs: std::array::from_fn(|_| rng.random::<u8>()),
                })
                .collect();
            blocks_to_bytes(&blocks)
        }
        DequantFormat::NVFP4 => {
            let blocks: Vec<BlockNvfp4> = (0..n / 64)
                .map(|_| BlockNvfp4 {
                    d: std::array::from_fn(|_| rng.random::<u8>()),
                    qs: std::array::from_fn(|_| rng.random::<u8>()),
                })
                .collect();
            blocks_to_bytes(&blocks)
        }
    }
}

fn compare_dequant_single(
    format: DequantFormat,
    ref_d: &dyn Fn(&[u8], &mut [f32], usize),
    opt_d: &dyn Fn(&[u8], &mut [f32], usize),
    n: usize,
    rel_tol: f32,
) -> KernelTestResult {
    let test_name = format!("dequant {:?} n={}", format, n);
    let bs = format.block_size();
    if n % bs != 0 || n == 0 {
        return KernelTestResult {
            test_name,
            pass: false,
            max_abs_diff: f32::NAN,
            l2_distance: f32::NAN,
            detail: format!("n={n} not a positive multiple of block size {bs}"),
        };
    }

    let weights = make_dequant_weights(format, n, 0xB0B5EED);
    let mut out_ref = vec![0.0f32; n];
    let mut out_opt = vec![0.0f32; n];
    ref_d(&weights, &mut out_ref, n);
    opt_d(&weights, &mut out_opt, n);

    // Zero-initialized outs: elements neither impl writes match trivially --
    // absolute drift of a skipped element is caught by the C-vector crossval
    // (every dequantize_row_* writes all n elements); this arm grades the
    // two impls against each other.
    let mismatches = out_ref
        .iter()
        .zip(out_opt.iter())
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let fraction = mismatches as f32 / n as f32;
    let pass = fraction <= rel_tol;
    KernelTestResult {
        test_name,
        pass,
        max_abs_diff: fraction,
        l2_distance: 0.0, // bitwise grading has no l2; the fraction is in max_abs_diff
        detail: if pass {
            format!("{mismatches}/{n} elements differ in bits (fraction {fraction:.3e} <= tol {rel_tol:.3e})")
        } else {
            format!("{mismatches}/{n} elements differ in bits (fraction {fraction:.3e} EXCEEDS tol {rel_tol:.3e})")
        },
    }
}

// -- #34 A3 grading arms (w2k1) ----------------------------------------------

/// Seeded payload for the fused-family arms: one random f32 row + a
/// random aux row of TWICE that length (the two-input shapes split it --
/// e.g. residual ++ weight for the residual-variant closures; single-
/// input closures use the first half).
fn compare_fused_pair_single(
    name: &str,
    ref_f: &dyn Fn(&mut [f32], &[f32]) -> Vec<f32>,
    opt_f: &dyn Fn(&mut [f32], &[f32]) -> Vec<f32>,
    n: usize,
    rel_tol: f32,
    case: u64,
) -> KernelTestResult {
    let test_name = format!("{name} n={n}");
    if n == 0 {
        return KernelTestResult {
            test_name,
            pass: false,
            max_abs_diff: f32::NAN,
            l2_distance: f32::NAN,
            detail: "n=0".into(),
        };
    }
    let x = random_vec(n, 0x5EED_0000 + case);
    let aux = random_vec(2 * n, 0xB0B5_0000 + case);
    let out_ref = ref_f(&mut x.clone(), &aux);
    let out_opt = opt_f(&mut x.clone(), &aux);
    if out_ref.len() != out_opt.len() {
        return KernelTestResult {
            test_name,
            pass: false,
            max_abs_diff: f32::NAN,
            l2_distance: f32::NAN,
            detail: format!(
                "output lengths differ: ref {} vs opt {}",
                out_ref.len(),
                out_opt.len()
            ),
        };
    }
    let mismatches = out_ref
        .iter()
        .zip(out_opt.iter())
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let fraction = mismatches as f32 / out_ref.len() as f32;
    let pass = fraction <= rel_tol;
    KernelTestResult {
        test_name,
        pass,
        max_abs_diff: fraction,
        l2_distance: 0.0, // bitwise grading; the fraction is in max_abs_diff
        detail: if pass {
            format!(
                "{mismatches}/{} elements differ in bits (fraction {fraction:.3e} <= tol {rel_tol:.3e})",
                out_ref.len()
            )
        } else {
            format!(
                "{mismatches}/{} elements differ in bits (fraction {fraction:.3e} EXCEEDS tol {rel_tol:.3e})",
                out_ref.len()
            )
        },
    }
}

/// Seeded ternary I2S weights + random activations for the TL2 arms:
/// every trit in {-1, 0, +1} (2-bit codes 0..2 -- a raw random byte would
/// produce the invalid code 3 = trit +2, which overflows the base-3 LUT
/// index and the 4-bit nibble packing), a positive random f32 weight
/// scale in the 4 tail bytes (read by BOTH sides -- repack derives the
/// TL2 scale from it, the oracle takes it as the w_scale parameter).
fn make_tl2_payload(m: usize, k: usize, seed: u64) -> (Vec<u8>, Vec<f32>) {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut i2s = vec![0u8; m * k / 4 + 4];
    for byte in i2s.iter_mut().take(m * k / 4) {
        let t: [u8; 4] = std::array::from_fn(|_| rng.random_range(0u8..3));
        *byte = (t[0] << 6) | (t[1] << 4) | (t[2] << 2) | t[3];
    }
    let scale: f32 = 0.5 + rng.random::<f32>();
    i2s[m * k / 4..].copy_from_slice(&scale.to_ne_bytes());
    let acts: Vec<f32> = (0..k)
        .map(|_| {
            // Tie-free by construction on the seeded fixtures: random f32
            // draws do not land act*scale on an exact n+0.5 boundary (the
            // documented divergence class is pinned by the bound's doc,
            // not exercised here).
            rng.random::<f32>() * 2.0 - 1.0
        })
        .collect();
    (i2s, acts)
}

fn compare_gemv_tl2_single(
    ref_gemv: &dyn Fn(&[f32], &[u8], &mut [f32], usize, usize) -> bool,
    opt_gemv: &dyn Fn(&[f32], &[u8], &mut [f32], usize, usize) -> bool,
    m: usize,
    k: usize,
    rel_tol: f32,
    case: u64,
) -> KernelTestResult {
    let test_name = format!("tl2 m={m} k={k}");
    // The I2S ternary decode is 128-element-grouped (k % 128 == 0) and the
    // two-part tail covers BK2=32-column blocks (two_k % 32 == 0). Both
    // hold for every real BitNet dim (2560/640/6912/8640/3200); k=96
    // (pre-packed-converter data only) and two_k % 32 != 0 are outside
    // the repack+oracle contract -- see the marker block in tl2.rs.
    if k % 128 != 0 || k % 96 % 32 != 0 {
        return KernelTestResult {
            test_name,
            pass: false,
            max_abs_diff: f32::NAN,
            l2_distance: f32::NAN,
            detail: format!(
                "k={k}: outside the gated class (k % 128 == 0, two_k = {} a multiple of 32)",
                k % 96
            ),
        };
    }
    let (i2s, acts) = make_tl2_payload(m, k, 0x7E2_5EED + case);
    let mut out_ref = vec![0.0f32; m];
    let mut out_opt = vec![0.0f32; m];
    let ok_ref = ref_gemv(&acts, &i2s, &mut out_ref, m, k);
    let ok_opt = opt_gemv(&acts, &i2s, &mut out_opt, m, k);
    if !ok_ref || !ok_opt {
        return KernelTestResult {
            test_name,
            pass: false,
            max_abs_diff: f32::NAN,
            l2_distance: f32::NAN,
            detail: format!("impl returned false (ref={ok_ref}, opt={ok_opt})"),
        };
    }
    let mismatches = out_ref
        .iter()
        .zip(out_opt.iter())
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let fraction = mismatches as f32 / m as f32;
    let mad = max_abs_diff(&out_ref, &out_opt);
    let pass = fraction <= rel_tol;
    KernelTestResult {
        test_name,
        pass,
        max_abs_diff: mad,
        l2_distance: 0.0,
        detail: if pass {
            format!(
                "{mismatches}/{m} outputs differ in bits (max_abs_diff {mad:.6}, tol {rel_tol:.3e})"
            )
        } else {
            format!(
                "{mismatches}/{m} outputs differ in bits (max_abs_diff {mad:.6} EXCEEDS tol {rel_tol:.3e})"
            )
        },
    }
}

fn compare_sampler_decode_single(
    ref_f: &dyn Fn(&[f32], &tempura_kernel_api::SamplingParams, &mut dyn RngCore) -> Option<u32>,
    opt_f: &dyn Fn(&[f32], &tempura_kernel_api::SamplingParams, &mut dyn RngCore) -> Option<u32>,
    n: usize,
    params: &tempura_kernel_api::SamplingParams,
    trials: u32,
    rel_tol: f32,
    case: u64,
) -> KernelTestResult {
    let test_name = format!(
        "sampler n={n} temp={} k={} p={} min_p={}",
        params.temperature, params.top_k, params.top_p, params.min_p
    );
    let mut rng = rand::rngs::StdRng::seed_from_u64(0x5EED_0000 + case);
    let logits: Vec<f32> = (0..n)
        .map(|_| rng.random::<f32>() * 20.0 - 10.0)
        .collect();
    let mut mismatches = 0usize;
    let mut bail: Option<String> = None;
    for t in 0..trials {
        let seed = 0xBEEF_0000u64 + case * 1000 + t as u64;
        let mut rng_ref = rand::rngs::StdRng::seed_from_u64(seed);
        let mut rng_opt = rand::rngs::StdRng::seed_from_u64(seed);
        let ref_tok = ref_f(&logits, params, &mut rng_ref);
        let opt_tok = opt_f(&logits, params, &mut rng_opt);
        match (ref_tok, opt_tok) {
            (Some(a), Some(b)) => {
                if a != b {
                    mismatches += 1;
                }
            }
            (None, None) => {
                bail = Some(format!("both arms bailed (trial {t}) -- fused path does not cover this config"));
                break;
            }
            (a, b) => {
                bail = Some(format!(
                    "coverage mismatch at trial {t}: ref={a:?} opt={b:?}"
                ));
                break;
            }
        }
    }
    if let Some(msg) = bail {
        return KernelTestResult {
            test_name,
            pass: false,
            max_abs_diff: f32::NAN,
            l2_distance: f32::NAN,
            detail: msg,
        };
    }
    let fraction = mismatches as f32 / trials as f32;
    let pass = fraction <= rel_tol;
    KernelTestResult {
        test_name,
        pass,
        max_abs_diff: fraction,
        l2_distance: 0.0, // token agreement; the mismatch fraction is in max_abs_diff
        detail: if pass {
            format!("{mismatches}/{trials} trials disagree (fraction {fraction:.3e} <= tol {rel_tol:.3e})")
        } else {
            format!("{mismatches}/{trials} trials disagree (fraction {fraction:.3e} EXCEEDS tol {rel_tol:.3e})")
        },
    }
}

fn compare_gemm_f32_single(
    name: &str,
    ref_gemm: &dyn Fn(usize, usize, usize, &[f32], &[f32], &mut [f32]),
    opt_gemm: &dyn Fn(usize, usize, usize, &[f32], &[f32], &mut [f32]),
    m: usize,
    n: usize,
    k: usize,
    rel_tol: f32,
    case: u64,
) -> KernelTestResult {
    let test_name = format!("{name} m={m} n={n} k={k}");
    if m == 0 || n == 0 || k == 0 {
        return KernelTestResult {
            test_name,
            pass: false,
            max_abs_diff: f32::NAN,
            l2_distance: f32::NAN,
            detail: "zero dimension".into(),
        };
    }
    let a = random_vec(m * k, 0x0A11_0000 + case);
    let b = random_vec(k * n, 0x0B22_0000 + case);
    let mut out_ref = vec![0.0f32; m * n];
    let mut out_opt = vec![0.0f32; m * n];
    ref_gemm(m, n, k, &a, &b, &mut out_ref);
    opt_gemm(m, n, k, &a, &b, &mut out_opt);

    // Cancellation-aware absum: sum_k |a[i,k] * b[k,j]| in f64.
    let mut max_abs = 0.0f32;
    let mut max_ratio = 0.0f32;
    let mut worst = usize::MAX;
    let mut bad: Option<(usize, f32, f32, f64)> = None;
    for i in 0..m {
        for j in 0..n {
            let idx = i * n + j;
            let mut absum = 0.0f64;
            for c in 0..k {
                absum +=
                    (a[i * k + c] as f64).abs() * (b[c * n + j] as f64).abs();
            }
            let d = (out_ref[idx] - out_opt[idx]).abs();
            if rel_tol == 0.0 {
                if out_ref[idx].to_bits() != out_opt[idx].to_bits() && bad.is_none() {
                    bad = Some((idx, out_ref[idx], out_opt[idx], absum));
                }
            } else if d as f64 > rel_tol as f64 * absum + 1e-6 && bad.is_none() {
                bad = Some((idx, out_ref[idx], out_opt[idx], absum));
            }
            max_abs = max_abs.max(d);
            let ratio = d as f64 / absum.max(1e-6);
            if ratio > max_ratio as f64 {
                max_ratio = ratio as f32;
                worst = idx;
            }
        }
    }
    let pass = bad.is_none();
    KernelTestResult {
        test_name,
        pass,
        max_abs_diff: max_abs,
        l2_distance: max_abs, // dst-matrix grade: max_abs is the l-inf distance
        detail: if pass {
            format!(
                "max_|got-ref|/absum={max_ratio:.3e} (worst idx {worst}) within tol={rel_tol:.3e}"
            )
        } else {
            format!(
                "exceeds {rel_tol:.3e}*absum at idx {:?} (ref={:?} opt={:?} absum={:?})",
                bad.map(|b| b.0),
                bad.map(|b| b.1),
                bad.map(|b| b.2),
                bad.map(|b| b.3)
            )
        },
    }
}

fn compare_kv_append_single(
    bits: u8,
    group_size: usize,
    first: usize,
    second: usize,
    head_dim: usize,
    rel_tol: f32,
    case: u64,
) -> KernelTestResult {
    use tempura_kernels::turboquant::CpuPolarQuant;
    use tempura_kernels::KvCacheCompressor;
    let test_name = format!("turboquant append first={first} second={second} head={head_dim}");
    let pq = match CpuPolarQuant::new(bits, group_size) {
        Ok(pq) => pq,
        Err(e) => {
            return KernelTestResult {
                test_name,
                pass: false,
                max_abs_diff: f32::NAN,
                l2_distance: f32::NAN,
                detail: format!("bad quantizer config: {e}"),
            }
        }
    };
    let data1 = random_vec(first * head_dim, 0x3EED_0000 + case * 2);
    let data2 = random_vec(second * head_dim, 0x3EED_0001 + case * 2);
    let mut combined = data1.clone();
    combined.extend_from_slice(&data2);

    let full = pq.compress(&combined, head_dim).unwrap();
    let mut inc = pq.compress(&data1, head_dim).unwrap();
    pq.compress_append(&mut inc, &data2).unwrap();

    let mut mismatches = 0usize;
    let mut total = 0usize;
    // Field-wise comparison: byte-exact for the u8 payloads, bit-exact for
    // the f32 scales and the decompressed rows.
    fn cmp_field<T>(
        a: &[T],
        b: &[T],
        what: &str,
        eq: impl Fn(&T, &T) -> bool,
        mismatches: &mut usize,
        total: &mut usize,
    ) -> Option<String> {
        if a.len() != b.len() {
            return Some(format!(
                "{what} length differs: {} vs {}",
                a.len(),
                b.len()
            ));
        }
        *total += a.len();
        for (x, y) in a.iter().zip(b.iter()) {
            if !eq(x, y) {
                *mismatches += 1;
            }
        }
        None
    }
    for (what, res) in [
        (
            "mins",
            cmp_field(
                &full.mins,
                &inc.mins,
                "mins",
                |x: &f32, y: &f32| x.to_bits() == y.to_bits(),
                &mut mismatches,
                &mut total,
            ),
        ),
        (
            "maxs",
            cmp_field(
                &full.maxs,
                &inc.maxs,
                "maxs",
                |x: &f32, y: &f32| x.to_bits() == y.to_bits(),
                &mut mismatches,
                &mut total,
            ),
        ),
        (
            "quantized",
            cmp_field(
                &full.quantized,
                &inc.quantized,
                "quantized",
                |x: &u8, y: &u8| x == y,
                &mut mismatches,
                &mut total,
            ),
        ),
    ] {
        if let Some(msg) = res {
            return KernelTestResult {
                test_name,
                pass: false,
                max_abs_diff: f32::NAN,
                l2_distance: f32::NAN,
                detail: format!("{what}: {msg}"),
            };
        }
    }
    if full.num_vectors != inc.num_vectors {
        return KernelTestResult {
            test_name,
            pass: false,
            max_abs_diff: f32::NAN,
            l2_distance: f32::NAN,
            detail: format!(
                "num_vectors differs: {} vs {}",
                full.num_vectors, inc.num_vectors
            ),
        };
    }
    let dec_full = pq.decompress(&full).unwrap();
    let dec_inc = pq.decompress(&inc).unwrap();
    if let Some(msg) = cmp_field(
        &dec_full,
        &dec_inc,
        "decompressed",
        |x: &f32, y: &f32| x.to_bits() == y.to_bits(),
        &mut mismatches,
        &mut total,
    ) {
        return KernelTestResult {
            test_name,
            pass: false,
            max_abs_diff: f32::NAN,
            l2_distance: f32::NAN,
            detail: msg,
        };
    }
    let fraction = if total == 0 {
        0.0
    } else {
        mismatches as f32 / total as f32
    };
    let pass = fraction <= rel_tol;
    KernelTestResult {
        test_name,
        pass,
        max_abs_diff: fraction,
        l2_distance: 0.0, // bitwise grading; the fraction is in max_abs_diff
        detail: if pass {
            format!("{mismatches}/{total} elements differ (fraction {fraction:.3e} <= tol {rel_tol:.3e})")
        } else {
            format!("{mismatches}/{total} elements differ (fraction {fraction:.3e} EXCEEDS tol {rel_tol:.3e})")
        },
    }
}

fn compare_q6k_single(
    ref_impl: &dyn MatMulQ,
    opt_impl: &dyn MatMulQ,
    cfg: &Q6kConfig,
    rel_tol: f32,
) -> KernelTestResult {
    let test_name = format!("q6k m={} n={} k={}", cfg.m, cfg.n, cfg.k);

    if cfg.k % Q6K_BLOCK_SIZE != 0 {
        return KernelTestResult {
            test_name,
            pass: false,
            max_abs_diff: f32::NAN,
            l2_distance: f32::NAN,
            detail: format!("k={} not divisible by Q6K_BLOCK_SIZE={}", cfg.k, Q6K_BLOCK_SIZE),
        };
    }

    let weights = make_q6k_weights(cfg.n, cfg.k, 42);
    let activations: Vec<f32> = {
        let mut rng = rand::rngs::StdRng::seed_from_u64(17);
        (0..cfg.m * cfg.k).map(|_| rng.random::<f32>() * 2.0 - 1.0).collect()
    };

    let mut out_ref = vec![0.0f32; cfg.m * cfg.n];
    let mut out_opt = vec![0.0f32; cfg.m * cfg.n];

    let res_ref = ref_impl.forward_b_transposed_q6k(
        &activations, &weights, &mut out_ref, cfg.m, cfg.n, cfg.k,
    );
    let res_opt = opt_impl.forward_b_transposed_q6k(
        &activations, &weights, &mut out_opt, cfg.m, cfg.n, cfg.k,
    );

    match (res_ref, res_opt) {
        (Ok(()), Ok(())) => {
            let mad = max_abs_diff(&out_ref, &out_opt);
            let l2 = l2_distance(&out_ref, &out_opt);
            let max_ref = out_ref.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
            let rel_err = if max_ref > 1e-6 { mad / max_ref } else { mad };
            let pass = rel_err <= rel_tol;
            KernelTestResult {
                test_name,
                pass,
                max_abs_diff: mad,
                l2_distance: l2,
                detail: if pass {
                    format!("rel_err={rel_err:.4} within tol={rel_tol:.3}")
                } else {
                    format!(
                        "rel_err={rel_err:.4} exceeds tol={rel_tol:.3} (mad={mad:.6}, max_ref={max_ref:.6})"
                    )
                },
            }
        }
        (Err(e), _) => KernelTestResult {
            test_name,
            pass: false,
            max_abs_diff: f32::NAN,
            l2_distance: f32::NAN,
            detail: format!("ref_impl error: {e}"),
        },
        (_, Err(e)) => KernelTestResult {
            test_name,
            pass: false,
            max_abs_diff: f32::NAN,
            l2_distance: f32::NAN,
            detail: format!("opt_impl error: {e}"),
        },
    }
}


fn compare_i2s_single(
    ref_impl: &dyn MatMulQ,
    opt_impl: &dyn MatMulQ,
    cfg: &I2SConfig,
    rel_tol: f32,
) -> KernelTestResult {
    let test_name = format!("i2s m={} n={} k={}", cfg.m, cfg.n, cfg.k);

    if cfg.k % I2S_BLOCK_SIZE != 0 {
        return KernelTestResult {
            test_name,
            pass: false,
            max_abs_diff: f32::NAN,
            l2_distance: f32::NAN,
            detail: format!("k={} not divisible by I2S_BLOCK_SIZE={}", cfg.k, I2S_BLOCK_SIZE),
        };
    }

    let weights = make_i2s_weights(cfg.n, cfg.k, 42);
    let activations: Vec<f32> = {
        let mut rng = rand::rngs::StdRng::seed_from_u64(17);
        (0..cfg.m * cfg.k).map(|_| rng.random::<f32>() * 2.0 - 1.0).collect()
    };

    let mut out_ref = vec![0.0f32; cfg.m * cfg.n];
    let mut out_opt = vec![0.0f32; cfg.m * cfg.n];

    let res_ref = ref_impl.forward_b_transposed_i2s(
        &activations, &weights, &mut out_ref, cfg.m, cfg.n, cfg.k,
    );
    let res_opt = opt_impl.forward_b_transposed_i2s(
        &activations, &weights, &mut out_opt, cfg.m, cfg.n, cfg.k,
    );

    match (res_ref, res_opt) {
        (Ok(()), Ok(())) => {
            let mad = max_abs_diff(&out_ref, &out_opt);
            let l2 = l2_distance(&out_ref, &out_opt);
            let max_ref = out_ref.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
            let rel_err = if max_ref > 1e-6 { mad / max_ref } else { mad };
            let pass = rel_err <= rel_tol;
            KernelTestResult {
                test_name,
                pass,
                max_abs_diff: mad,
                l2_distance: l2,
                detail: if pass {
                    format!("rel_err={rel_err:.4} within tol={rel_tol:.3}")
                } else {
                    format!(
                        "rel_err={rel_err:.4} exceeds tol={rel_tol:.3} (mad={mad:.6}, max_ref={max_ref:.6})"
                    )
                },
            }
        }
        (Err(e), _) => KernelTestResult {
            test_name,
            pass: false,
            max_abs_diff: f32::NAN,
            l2_distance: f32::NAN,
            detail: format!("ref_impl error: {e}"),
        },
        (_, Err(e)) => KernelTestResult {
            test_name,
            pass: false,
            max_abs_diff: f32::NAN,
            l2_distance: f32::NAN,
            detail: format!("opt_impl error: {e}"),
        },
    }
}

fn random_vec(len: usize, seed: u64) -> Vec<f32> {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    (0..len).map(|_| rng.random::<f32>() * 2.0 - 1.0).collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn l2_distance(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f32>()
        .sqrt()
}

fn compare_attention_single(
    a: &dyn Attention,
    b: &dyn Attention,
    cfg: &AttentionConfig,
    epsilon: f32,
) -> KernelTestResult {
    let q_len = cfg.batch * cfg.seq_len * cfg.num_heads * cfg.head_dim;
    let kv_len = cfg.batch * cfg.kv_len * cfg.num_kv_heads * cfg.head_dim;
    let out_len = cfg.batch * cfg.seq_len * cfg.num_heads * cfg.head_dim;

    let q = random_vec(q_len, 1);
    let k = random_vec(kv_len, 2);
    let v = random_vec(kv_len, 3);
    let scale = 1.0 / (cfg.head_dim as f32).sqrt();

    let mut out_a = vec![0.0f32; out_len];
    let mut out_b = vec![0.0f32; out_len];

    // R1.5: windowed rows compare through forward_windowed; the buffers
    // and shapes are identical to the plain arm (the window only changes
    // which rows each query attends to).
    let (res_a, res_b) = if let Some(w) = cfg.window {
        (
            a.forward_windowed(
                &q,
                &k,
                &v,
                &mut out_a,
                cfg.batch,
                cfg.seq_len,
                cfg.kv_len,
                cfg.num_heads,
                cfg.num_kv_heads,
                cfg.head_dim,
                scale,
                w,
            ),
            b.forward_windowed(
                &q,
                &k,
                &v,
                &mut out_b,
                cfg.batch,
                cfg.seq_len,
                cfg.kv_len,
                cfg.num_heads,
                cfg.num_kv_heads,
                cfg.head_dim,
                scale,
                w,
            ),
        )
    } else {
        (
            a.forward(
                &q,
                &k,
                &v,
                &mut out_a,
                cfg.batch,
                cfg.seq_len,
                cfg.kv_len,
                cfg.num_heads,
                cfg.num_kv_heads,
                cfg.head_dim,
                scale,
            ),
            b.forward(
                &q,
                &k,
                &v,
                &mut out_b,
                cfg.batch,
                cfg.seq_len,
                cfg.kv_len,
                cfg.num_heads,
                cfg.num_kv_heads,
                cfg.head_dim,
                scale,
            ),
        )
    };

    if let (Ok(()), Ok(())) = (res_a, res_b) {
        let mad = max_abs_diff(&out_a, &out_b);
        let l2 = l2_distance(&out_a, &out_b);
        let pass = mad <= epsilon;
        KernelTestResult {
            test_name: format!(
                "attention b={} s={} kv={} h={} d={} w={}",
                cfg.batch,
                cfg.seq_len,
                cfg.kv_len,
                cfg.num_heads,
                cfg.head_dim,
                cfg.window.map(|w| w.to_string()).unwrap_or_else(|| "-".into())
            ),
            pass,
            max_abs_diff: mad,
            l2_distance: l2,
            detail: if pass {
                "within epsilon".into()
            } else {
                format!("max_abs_diff {mad:.6} exceeds epsilon {epsilon:.6}")
            },
        }
    } else {
        KernelTestResult {
            test_name: format!("attention b={} s={}", cfg.batch, cfg.seq_len),
            pass: false,
            max_abs_diff: f32::NAN,
            l2_distance: f32::NAN,
            detail: "one or both implementations returned an error".into(),
        }
    }
}

fn compare_matmul_single(
    a: &dyn MatMul,
    b: &dyn MatMul,
    cfg: &MatMulConfig,
    epsilon: f32,
) -> KernelTestResult {
    let a_data = random_vec(cfg.m * cfg.k, 10);
    let b_data = random_vec(cfg.k * cfg.n, 11);

    let mut out_a = vec![0.0f32; cfg.m * cfg.n];
    let mut out_b = vec![0.0f32; cfg.m * cfg.n];

    let res_a = a.forward(&a_data, &b_data, &mut out_a, cfg.m, cfg.n, cfg.k);
    let res_b = b.forward(&a_data, &b_data, &mut out_b, cfg.m, cfg.n, cfg.k);

    if let (Ok(()), Ok(())) = (res_a, res_b) {
        let mad = max_abs_diff(&out_a, &out_b);
        let l2 = l2_distance(&out_a, &out_b);
        let pass = mad <= epsilon;
        KernelTestResult {
            test_name: format!("matmul m={} n={} k={}", cfg.m, cfg.n, cfg.k),
            pass,
            max_abs_diff: mad,
            l2_distance: l2,
            detail: if pass {
                "within epsilon".into()
            } else {
                format!("max_abs_diff {mad:.6} exceeds epsilon {epsilon:.6}")
            },
        }
    } else {
        KernelTestResult {
            test_name: format!("matmul m={} n={} k={}", cfg.m, cfg.n, cfg.k),
            pass: false,
            max_abs_diff: f32::NAN,
            l2_distance: f32::NAN,
            detail: "one or both implementations returned an error".into(),
        }
    }
}

fn compare_rmsnorm_single(
    a: &dyn RMSNorm,
    b: &dyn RMSNorm,
    cfg: &RMSNormConfig,
    epsilon: f32,
) -> KernelTestResult {
    let x_data = random_vec(cfg.tokens * cfg.hidden_size, 20);
    let weight = random_vec(cfg.hidden_size, 21);

    let mut x_a = x_data.clone();
    let mut x_b = x_data.clone();

    let res_a = a.forward(&mut x_a, &weight, cfg.hidden_size, cfg.eps);
    let res_b = b.forward(&mut x_b, &weight, cfg.hidden_size, cfg.eps);

    if let (Ok(()), Ok(())) = (res_a, res_b) {
        let mad = max_abs_diff(&x_a, &x_b);
        let l2 = l2_distance(&x_a, &x_b);
        let pass = mad <= epsilon;
        KernelTestResult {
            test_name: format!("rmsnorm tokens={} hidden={}", cfg.tokens, cfg.hidden_size),
            pass,
            max_abs_diff: mad,
            l2_distance: l2,
            detail: if pass {
                "within epsilon".into()
            } else {
                format!("max_abs_diff {mad:.6} exceeds epsilon {epsilon:.6}")
            },
        }
    } else {
        KernelTestResult {
            test_name: format!("rmsnorm tokens={} hidden={}", cfg.tokens, cfg.hidden_size),
            pass: false,
            max_abs_diff: f32::NAN,
            l2_distance: f32::NAN,
            detail: "one or both implementations returned an error".into(),
        }
    }
}

fn compare_rope_single(
    a: &dyn RoPE,
    b: &dyn RoPE,
    cfg: &RoPEConfig,
    epsilon: f32,
) -> KernelTestResult {
    let x_data = random_vec(cfg.batch * cfg.seq_len * cfg.num_heads * cfg.head_dim, 30);
    let positions: Vec<u32> = (0..cfg.batch * cfg.seq_len).map(|i| i as u32).collect();

    let mut x_a = x_data.clone();
    let mut x_b = x_data.clone();

    let res_a = a.forward(
        &mut x_a,
        cfg.batch,
        cfg.seq_len,
        cfg.num_heads,
        cfg.head_dim,
        &positions,
        cfg.theta,
        1.0,
    );
    let res_b = b.forward(
        &mut x_b,
        cfg.batch,
        cfg.seq_len,
        cfg.num_heads,
        cfg.head_dim,
        &positions,
        cfg.theta,
        1.0,
    );

    if let (Ok(()), Ok(())) = (res_a, res_b) {
        let mad = max_abs_diff(&x_a, &x_b);
        let l2 = l2_distance(&x_a, &x_b);
        let pass = mad <= epsilon;
        KernelTestResult {
            test_name: format!(
                "rope b={} s={} h={} d={}",
                cfg.batch, cfg.seq_len, cfg.num_heads, cfg.head_dim
            ),
            pass,
            max_abs_diff: mad,
            l2_distance: l2,
            detail: if pass {
                "within epsilon".into()
            } else {
                format!("max_abs_diff {mad:.6} exceeds epsilon {epsilon:.6}")
            },
        }
    } else {
        KernelTestResult {
            test_name: format!("rope b={} s={}", cfg.batch, cfg.seq_len),
            pass: false,
            max_abs_diff: f32::NAN,
            l2_distance: f32::NAN,
            detail: "one or both implementations returned an error".into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempura_kernels::attention::{CpuAttention, CpuAttentionF16, CpuAttentionGgml, CpuFlashAttention};
    use tempura_kernels::matmul::CpuMatMul;
    use tempura_kernels::quantized::{CpuMatMulQ4K, CpuMatMulQ4KOpt};
    use tempura_kernels::rmsnorm::{CpuRMSNorm, CpuRMSNormDet, CpuRMSNormGgml};
    use tempura_kernels::rope::{CpuRoPE, CpuRoPETable};

    #[test]
    fn attention_self_identical() {
        let runner = DualPipelineRunner::new(1e-6);
        let cpu = CpuAttention;
        let configs = test_generators::attention_configs();
        let report = runner.compare_attention("CpuAttention-self", &cpu, &cpu, &configs);
        assert!(report.pass);
        assert_eq!(report.tier, VerificationTier::Tested);
        for r in &report.results {
            assert_eq!(r.max_abs_diff, 0.0);
        }
    }

    #[test]
    fn matmul_self_identical() {
        let runner = DualPipelineRunner::new(1e-6);
        let cpu = CpuMatMul;
        let configs = test_generators::matmul_configs();
        let report = runner.compare_matmul("CpuMatMul-self", &cpu, &cpu, &configs);
        assert!(report.pass);
        for r in &report.results {
            assert_eq!(r.max_abs_diff, 0.0);
        }
    }

    #[test]
    fn rmsnorm_self_identical() {
        let runner = DualPipelineRunner::new(1e-6);
        let cpu = CpuRMSNorm;
        let configs = test_generators::rmsnorm_configs();
        let report = runner.compare_rmsnorm("CpuRMSNorm-self", &cpu, &cpu, &configs);
        assert!(report.pass);
    }

    #[test]
    fn rope_self_identical() {
        let runner = DualPipelineRunner::new(1e-6);
        let cpu = CpuRoPE;
        let configs = test_generators::rope_configs();
        let report = runner.compare_rope("CpuRoPE-self", &cpu, &cpu, &configs);
        assert!(report.pass);
    }

    #[test]
    fn rmsnorm_ref_vs_ggml() {
        let runner = DualPipelineRunner::new(1e-4);
        let ref_k = CpuRMSNorm;
        let opt_k = CpuRMSNormGgml;
        let configs = test_generators::rmsnorm_configs();
        let report = runner.compare_rmsnorm("CpuRMSNorm vs CpuRMSNormGgml", &ref_k, &opt_k, &configs);
        assert!(report.pass, "rmsnorm ref vs ggml: {:?}", report.results);
    }

    #[test]
    fn rmsnorm_ref_vs_det() {
        let runner = DualPipelineRunner::new(1e-6);
        let ref_k = CpuRMSNorm;
        let opt_k = CpuRMSNormDet;
        let configs = test_generators::rmsnorm_configs();
        let report = runner.compare_rmsnorm("CpuRMSNorm vs CpuRMSNormDet", &ref_k, &opt_k, &configs);
        assert!(report.pass, "rmsnorm ref vs det: {:?}", report.results);
    }

    #[test]
    fn rope_ref_vs_table() {
        let runner = DualPipelineRunner::new(1e-4);
        let ref_k = CpuRoPE;
        // CpuRoPETable is built for a fixed head_dim; use head_dim=64 to match the
        // head_dim=64 config in rope_configs().
        let opt_k = CpuRoPETable::new(512, 64, 10000.0);
        let configs: Vec<_> = test_generators::rope_configs()
            .into_iter()
            .filter(|c| c.head_dim == 64)
            .collect();
        let report = runner.compare_rope("CpuRoPE vs CpuRoPETable", &ref_k, &opt_k, &configs);
        assert!(report.pass, "rope ref vs table: {:?}", report.results);
    }

    #[test]
    fn rope_theta_vs_powf_class_row() {
        // SCAFFOLD SIMD R2: the VALUE-CLASS row. The armed
        // theta-progression arm (the new DEFAULT -- pinned bit-exact vs
        // ggml's own rope_cache_init through the C-transcription oracle)
        // vs the historical per-pair powf arm. The classes are
        // GENUINELY different values (never 0.0), banded at the class
        // envelope; the roles are inverted vs the usual row -- the
        // theta arm is the reference class now.
        let runner = DualPipelineRunner::new(1e-5);
        let theta_k = tempura_kernels::rope::CpuRoPETheta;
        let powf_k = tempura_kernels::rope::CpuRoPEPowf;
        let configs = test_generators::rope_configs();
        let report = runner.compare_rope("CpuRoPETheta vs CpuRoPEPowf", &theta_k, &powf_k, &configs);
        assert!(
            report.pass,
            "rope theta-vs-powf class band exceeded: {:?}",
            report.results
        );
        // Non-vacuity: the classes differ in bits at these configs.
        let any_diff = report
            .results
            .iter()
            .any(|r| r.max_abs_diff > 0.0);
        assert!(
            any_diff,
            "theta and powf classes produced identical bits -- vacuous class row"
        );
        let max = report
            .results
            .iter()
            .map(|r| r.max_abs_diff)
            .fold(0.0f32, f32::max);
        eprintln!("rope class row: max_abs_diff={max:.6e} (band 1e-5)");
    }

    #[test]
    fn attention_ref_vs_flash() {
        let runner = DualPipelineRunner::new(1e-4);
        let ref_k = CpuAttention;
        let opt_k = CpuFlashAttention;
        let configs = test_generators::attention_configs();
        let report = runner.compare_attention("CpuAttention vs CpuFlashAttention", &ref_k, &opt_k, &configs);
        assert!(report.pass, "attention ref vs flash: {:?}", report.results);
    }

    /// SCAFFOLD SIMD R1-②: the DOT-LEVEL arm -- the strict f32-sequential
    /// chain (the bisected reference arm) vs the lever's SIMD dispatch,
    /// at the attention head-dim classes + tail cases. CLASS:
    /// REASSOCIATION, BANDED (never 0.0 on SIMD hosts at n >= 32);
    /// cancellation-aware grading (see compare_f32_dot).
    #[test]
    fn attn_prefill_dot_simd_vs_scalar_chain() {
        let runner = DualPipelineRunner::new(1e-4);
        let chain = |x: &[f32], y: &[f32]| -> f32 {
            x.iter().zip(y).map(|(a, b)| a * b).sum()
        };
        let simd = |x: &[f32], y: &[f32]| -> f32 {
            tempura_kernels::ggml::vec_llama::vec_dot_f32(x, y)
        };
        let ns = [64usize, 100, 128, 256, 1024];
        let report = runner.compare_f32_dot(
            "f32-dot scalar-chain vs SIMD (R1-2)",
            &chain,
            &simd,
            &ns,
            1e-4,
        );
        assert!(report.pass, "dot-level ② arm: {:?}", report.results);
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                assert!(
                    report.results.iter().any(|r| r.max_abs_diff > 0.0),
                    "the SIMD arm must differ from the chain somewhere (banded, never 0.0)"
                );
            }
        }
    }

    /// SCAFFOLD SIMD R1-③/R1.5: the ATTENTION-TENSOR-LEVEL arm -- a dot-level
    /// compare cannot express the per-output-element axpy accumulation,
    /// so the ③ evidence rides the full attention tensors:
    /// CpuAttention (the strict naive_attention + scalar dot_f32
    /// reference marker) vs CpuAttentionPrefillTwin (the R1.5
    /// construction-site Attention SELECTOR: its seq>1 plain arm is the
    /// armed twin at the host's probed class in a clean-env process; the
    /// TEMPURA_NO_* bisects collapse it onto the reference — the
    /// fresh-process wiring children own that proof). Shapes past the
    /// twin's pool gate (kv_len >= 64, items > 1) with head_dim >= 64 so
    /// both levers are live on every SIMD host class, plus one below-gate
    /// config where the arms must collapse to the reference bit-exactly.
    /// Every later Attention impl (AVX-512 arms, NEON twins, the R5
    /// hybrid share) plugs into this comparator + the VerifiedEquivalent
    /// registry row with the same shape.
    #[test]
    fn attention_ref_vs_prefill_twin() {
        let runner = DualPipelineRunner::new(1e-4);
        let ref_k = CpuAttention;
        let opt_k = tempura_kernels::attention::CpuAttentionPrefillTwin;
        let configs = vec![
            AttentionConfig {
                batch: 1,
                seq_len: 80,
                kv_len: 80,
                num_heads: 4,
                num_kv_heads: 2,
                head_dim: 128,
                window: None,
            },
            AttentionConfig {
                batch: 2,
                seq_len: 64,
                kv_len: 64,
                num_heads: 2,
                num_kv_heads: 2,
                head_dim: 64,
                window: None,
            },
            AttentionConfig {
                batch: 1,
                seq_len: 4,
                kv_len: 4,
                num_heads: 4,
                num_kv_heads: 4,
                head_dim: 8,
                window: None,
            },
        ];
        let report = runner.compare_attention(
            "CpuAttention vs CpuAttentionPrefillTwin (R1-2/3)",
            &ref_k,
            &opt_k,
            &configs,
        );
        assert!(report.pass, "tensor-level ③ arm: {:?}", report.results);
        // Below the gate the twin collapses to the reference: bit-exact.
        assert_eq!(report.results[2].max_abs_diff, 0.0, "below-gate config must be bit-identical");
        // On a SIMD host the live-lever configs must differ SOMEWHERE
        // (the arms are real; banded, never 0.0) — unless an ambient
        // bisect env armed the reference class (the OnceLocks cache it;
        // the fresh-process wiring children own that proof).
        let env_bisected = [
            "TEMPURA_NO_PAR_PREFILL",
            "TEMPURA_NO_ATTN_DOT_SIMD",
            "TEMPURA_NO_ATTN_V_AXPY",
            "TEMPURA_NO_ATTN_AVX512",
        ]
        .iter()
        .any(|k| std::env::var(k).map(|v| v != "0").unwrap_or(false));
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && !env_bisected {
                assert!(
                    report.results[0].max_abs_diff > 0.0 || report.results[1].max_abs_diff > 0.0,
                    "armed twin is bit-identical to the reference on a SIMD host -- vacuous"
                );
            }
        }
    }

    /// SCAFFOLD SIMD R1.5/R4: the DELEGATION pin — the selector's
    /// still-delegated arms (windowed decode seq==1, batch>1 seq==1)
    /// route to CpuAttention's bodies verbatim, so through the trait
    /// they must be BIT-EXACT vs the reference on every host,
    /// env-INDEPENDENTLY (the delegated arms never consult the bisect
    /// OnceLocks). The windowed seq>1 row MOVED OUT in R4 (the gemma
    /// windowed re-arm: it now routes through the twin's window path on
    /// the armed arm) — its env-aware banded coverage is
    /// `attention_windowed_twin_rearm_banded` below.
    #[test]
    fn attention_prefill_twin_delegation_bit_exact() {
        let runner = DualPipelineRunner::new(1e-4);
        let ref_k = CpuAttention;
        let opt_k = tempura_kernels::attention::CpuAttentionPrefillTwin;
        let configs = vec![
            // windowed decode shape (seq==1): the windowed decode kernel
            // arm, still delegated.
            AttentionConfig {
                batch: 1,
                seq_len: 1,
                kv_len: 96,
                num_heads: 4,
                num_kv_heads: 2,
                head_dim: 64,
                window: Some(32),
            },
            // batch>1 seq==1: the reference's naive body, delegated
            // (the twin's dispatch condition is seq>1 only).
            AttentionConfig {
                batch: 2,
                seq_len: 1,
                kv_len: 96,
                num_heads: 4,
                num_kv_heads: 4,
                head_dim: 32,
                window: None,
            },
        ];
        let report = runner.compare_attention(
            "CpuAttention vs CpuAttentionPrefillTwin delegation (R1.5/R4)",
            &ref_k,
            &opt_k,
            &configs,
        );
        assert!(report.pass, "delegation arm: {:?}", report.results);
        for r in &report.results {
            assert_eq!(
                r.max_abs_diff, 0.0,
                "delegated arm must be bit-identical to the reference: {r:?}"
            );
        }
    }

    /// SCAFFOLD SIMD R4 (the gemma windowed re-arm): the WINDOWED seq>1
    /// row through the selector. The BISECTED arm (TEMPURA_NO_PAR_PREFILL
    /// set) delegates to CpuAttention's naive windowed body and must be
    /// BIT-EXACT vs the reference; the ARMED arm on a SIMD host runs the
    /// twin's window path — the ②③ reassociation band, and it MUST differ
    /// from the reference somewhere (the re-arm is real). The shapes sit
    /// above the twin's pool gate (kv_len >= 64, items > 1) with head_dim
    /// 64 so every SIMD lane width is live; the window (32) BINDS below
    /// kv_len 80, exercising the window slicing the armed path carries.
    #[test]
    fn attention_windowed_twin_rearm_banded() {
        let runner = DualPipelineRunner::new(1e-4);
        let ref_k = CpuAttention;
        let opt_k = tempura_kernels::attention::CpuAttentionPrefillTwin;
        let configs = vec![
            AttentionConfig {
                batch: 1,
                seq_len: 80,
                kv_len: 80,
                num_heads: 4,
                num_kv_heads: 2,
                head_dim: 64,
                window: Some(32),
            },
            // window >= kv_len: the window never binds — the pp512
            // gemma shape class (w=512, kv=512).
            AttentionConfig {
                batch: 2,
                seq_len: 64,
                kv_len: 64,
                num_heads: 2,
                num_kv_heads: 2,
                head_dim: 64,
                window: Some(512),
            },
        ];
        let env_bisected = [
            "TEMPURA_NO_PAR_PREFILL",
            "TEMPURA_NO_ATTN_DOT_SIMD",
            "TEMPURA_NO_ATTN_V_AXPY",
            "TEMPURA_NO_ATTN_AVX512",
        ]
        .iter()
        .any(|k| std::env::var(k).map(|v| v != "0").unwrap_or(false));
        let report = runner.compare_attention(
            "CpuAttention vs CpuAttentionPrefillTwin windowed (R4 re-arm)",
            &ref_k,
            &opt_k,
            &configs,
        );
        assert!(report.pass, "windowed re-arm arm: {:?}", report.results);
        if env_bisected {
            // Delegation collapse: bit-exact on every host.
            for r in &report.results {
                assert_eq!(
                    r.max_abs_diff, 0.0,
                    "bisected windowed arm must be bit-identical: {r:?}"
                );
            }
        } else {
            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                    assert!(
                        report.results[0].max_abs_diff > 0.0,
                        "armed windowed twin is bit-identical to the reference on a SIMD host -- vacuous"
                    );
                }
            }
        }
    }

    #[test]
    fn attention_ref_vs_f16() {
        let runner = DualPipelineRunner::new(1e-3);
        let ref_k = CpuAttention;
        let opt_k = CpuAttentionF16;
        let configs = test_generators::attention_configs();
        let report = runner.compare_attention("CpuAttention vs CpuAttentionF16", &ref_k, &opt_k, &configs);
        assert!(report.pass, "attention ref vs f16: {:?}", report.results);
    }

    #[test]
    fn attention_ref_vs_ggml() {
        let runner = DualPipelineRunner::new(1e-4);
        let ref_k = CpuAttention;
        let opt_k = CpuAttentionGgml;
        let configs = test_generators::attention_configs();
        let report = runner.compare_attention("CpuAttention vs CpuAttentionGgml", &ref_k, &opt_k, &configs);
        assert!(report.pass, "attention ref vs ggml: {:?}", report.results);
    }

    #[test]
    fn q4k_cpu_ref_vs_opt() {
        let runner = DualPipelineRunner::new(1e-6);
        let ref_k = CpuMatMulQ4K;
        let opt_k = CpuMatMulQ4KOpt;
        let configs = test_generators::q4k_configs();
        let report = runner.compare_q4k("Q4K ref vs opt", &ref_k, &opt_k, &configs, 0.02);
        assert!(report.pass, "q4k ref vs opt: {:?}", report.results);
    }

    #[test]
    fn i2s_cpu_ref_vs_opt() {
        let runner = DualPipelineRunner::new(1e-6);
        let ref_k = CpuMatMulQ4K;
        let opt_k = CpuMatMulQ4KOpt;
        let configs = test_generators::i2s_configs();
        let report = runner.compare_i2s("I2S ref vs opt", &ref_k, &opt_k, &configs, 0.005);
        assert!(report.pass, "i2s ref vs opt: {:?}", report.results);
    }

    /// Bit-exact grading path: the scalar registry against itself must be
    /// bit-identical (rel_tol = 0.0). This is the shape a future idiomatic
    /// twin plugs into as the second impl when its op order matches the
    /// scalar registry exactly.
    #[test]
    fn vec_dot_scalar_self_bit_exact() {
        use tempura_kernels::ggml::vec_dot as scalar_registry;

        let runner = DualPipelineRunner::new(1e-6);
        for format in [
            VecDotFormat::Q4_0Q8_0,
            VecDotFormat::Q8_0Q8_0,
            VecDotFormat::Q4KQ8K,
            VecDotFormat::Q6KQ8K,
            // Ternary set (wave-1 step 3): the formats whose crossval arms
            // are now bit-exact vs the ggml scalar generics. No AVX2 twin
            // exists for these -- the registry arm is the ONLY x86 impl,
            // so the self arm also exercises the dispatch for each new
            // format.
            VecDotFormat::Q2_0Q8_0,
            VecDotFormat::TQ2_0Q8K,
            VecDotFormat::TQ1_0Q8K,
            // Legacy scalar-only basic quants + micro-FP (wave-1 step 4):
            // scalar-only (no SIMD twin); the self arm exercises the
            // fail-closed COVERED dispatch per format.
            VecDotFormat::Q4_1Q8_1,
            VecDotFormat::Q5_0Q8_0,
            VecDotFormat::Q5_1Q8_1,
            VecDotFormat::MXFP4Q8_0,
            VecDotFormat::NVFP4Q8_0,
            // The IQ LUT formats (the decode leg): crossval-admitted scalar
            // arms as of the iq4nl/iq4xs dot vectors (ulps=0 single + mb).
            VecDotFormat::IQ4NLQ8_0,
            VecDotFormat::IQ4XSQ8K,
        ] {
            let ty = format.ggml_type();
            let scalar = |n: usize, w: &[u8], a: &[u8]| -> f32 {
                let mut r = 0.0f32;
                scalar_registry::vec_dot(n, &mut r, w, a, ty);
                r
            };
            let bs = format.block_size();
            let ns = [bs, bs * 4, bs * 16, bs * 64];
            let report = runner.compare_vec_dot(
                "scalar-registry-self",
                format,
                &scalar,
                &scalar,
                &ns,
                0.0,
            );
            assert!(report.pass, "{format:?} self: {:?}", report.results);
            for r in &report.results {
                assert_eq!(r.max_abs_diff, 0.0, "{format:?} self must be bit-identical");
            }
        }
    }

    /// The REAL pair that exists today: the AVX2 fast paths
    /// (ggml/vec_dot_avx2.rs) vs the scalar registry (ggml/vec_dot.rs).
    ///
    /// CLASS: REASSOCIATION, not bit-exact. The integer sub-computation
    /// (i32 madd over the quantized payloads) is identical on both sides;
    /// the difference is the f32 accumulation order -- the AVX2 paths
    /// accumulate per-block products into 8 f32 lanes with FMA and
    /// horizontal-sum once at the end, the scalar registry accumulates
    /// sequentially into one sumf. Measured band: rel <= 3.2e-7 across all
    /// five formats at 1-64 blocks (worst: Q5_K at 64 blocks, the
    /// lane+mins reassociation classes pinned in quants_llama's tests).
    /// The tolerance (1e-4 rel) is two-plus
    /// orders above that band, NOT a semantic tolerance. A wave-1 idiomatic
    /// twin claiming bit-exactness would pin this same arm at rel_tol = 0.0.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn vec_dot_avx2_fast_paths_vs_scalar_registry() {
        use tempura_kernels::ggml::blocks::{
            BlockQ4K, BlockQ4_0, BlockQ5K, BlockQ6K, BlockQ8K, BlockQ8_0,
        };
        use tempura_kernels::ggml::vec_dot as scalar_registry;
        use tempura_kernels::ggml::vec_dot_avx2;

        fn cast<T: Copy>(bytes: &[u8], len: usize) -> &[T] {
            assert!(bytes.len() >= len * std::mem::size_of::<T>());
            unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const T, len) }
        }

        if !(std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma"))
        {
            eprintln!("SKIP: host lacks AVX2+FMA -- avx2-vs-scalar pair cannot run");
            return;
        }

        let runner = DualPipelineRunner::new(1e-6);
        for format in [
            VecDotFormat::Q4_0Q8_0,
            VecDotFormat::Q8_0Q8_0,
            VecDotFormat::Q4KQ8K,
            VecDotFormat::Q5KQ8K,
            VecDotFormat::Q6KQ8K,
        ] {
            let ty = format.ggml_type();
            let scalar = |n: usize, w: &[u8], a: &[u8]| -> f32 {
                let mut r = 0.0f32;
                scalar_registry::vec_dot(n, &mut r, w, a, ty);
                r
            };
            // The raw AVX2 fast-path fns (not the dispatch wrappers) -- the
            // exact kernels a wave-1 idiomatic twin would displace.
            let avx2 = |n: usize, w: &[u8], a: &[u8]| -> f32 {
                unsafe {
                    match format {
                        VecDotFormat::Q4_0Q8_0 => vec_dot_avx2::vec_dot_q4_0_q8_0_avx2(
                            n,
                            cast::<BlockQ4_0>(w, n / 32),
                            cast::<BlockQ8_0>(a, n / 32),
                        ),
                        VecDotFormat::Q8_0Q8_0 => vec_dot_avx2::vec_dot_q8_0_q8_0_avx2(
                            n,
                            cast::<BlockQ8_0>(w, n / 32),
                            cast::<BlockQ8_0>(a, n / 32),
                        ),
                        VecDotFormat::Q4KQ8K => vec_dot_avx2::vec_dot_q4_k_q8_k_avx2(
                            n,
                            cast::<BlockQ4K>(w, n / 256),
                            cast::<BlockQ8K>(a, n / 256),
                        ),
                        // The Q5_K twin is the quants_llama raw AVX2 body
                        // (the live kernel_table TY_Q5K path -- no
                        // vec_dot_avx2.rs variant exists).
                        VecDotFormat::Q5KQ8K => {
                            tempura_kernels::ggml::quants_llama::ggml_vec_dot_q5_k_q8_k(
                                n,
                                cast::<BlockQ5K>(w, n / 256),
                                cast::<BlockQ8K>(a, n / 256),
                            )
                        }
                        VecDotFormat::Q6KQ8K => vec_dot_avx2::vec_dot_q6_k_q8_k_avx2(
                            n,
                            cast::<BlockQ6K>(w, n / 256),
                            cast::<BlockQ8K>(a, n / 256),
                        ),
                        // Ternary/legacy/micro-FP formats: no AVX2 twin (the
                        // scalar registry arm is the only x86 impl). The IQ4
                        // pair HAS AVX2 twins but rides its own dedicated
                        // ladder test below (the loop list here never
                        // selects any of these) -- fail closed if that
                        // ever changes without a kernel to compare against.
                        scalar_only @ (VecDotFormat::Q2_0Q8_0
                        | VecDotFormat::TQ2_0Q8K
                        | VecDotFormat::TQ1_0Q8K
                        | VecDotFormat::Q4_1Q8_1
                        | VecDotFormat::Q5_0Q8_0
                        | VecDotFormat::Q5_1Q8_1
                        | VecDotFormat::MXFP4Q8_0
                        | VecDotFormat::NVFP4Q8_0
                        | VecDotFormat::IQ4NLQ8_0
                        | VecDotFormat::IQ4XSQ8K) => {
                            unreachable!("no AVX2 fast path in this loop for {scalar_only:?}")
                        }
                    }
                }
            };
            let bs = format.block_size();
            let ns = [bs, bs * 4, bs * 16, bs * 64];
            let report = runner.compare_vec_dot(
                "avx2-fast-path vs scalar-registry",
                format,
                &scalar,
                &avx2,
                &ns,
                1e-4,
            );
            for r in &report.results {
                eprintln!("  {}: {}", r.test_name, r.detail);
            }
            assert!(
                report.pass,
                "{format:?} avx2 vs scalar (reassociation class): {:?}",
                report.results
            );
        }
    }

    /// Wave-1 step 5: the Q4_0/Q8_0 AVX2-vs-scalar reassociation class
    /// MEASURED at the sizes that matter on the real dispatch path --
    /// decode (k = 256..4096: the GEMV k of serving decode shapes) and
    /// prefill-scale k = 16384 (512 blocks -- the sequential-vs-lane f32
    /// accumulation has maximal room to drift). Extends the 1-64-block
    /// band of `vec_dot_avx2_fast_paths_vs_scalar_registry`; the gate is
    /// the SAME documented class band (1e-4, two-plus orders above the
    /// measured worst). The class itself is pinned bitwise by the
    /// constructed counterexamples in kernels (scalar 1.0 vs AVX2 0.0 on
    /// identical bits) -- this arm pins that representative data sits
    /// far below it.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn vec_dot_avx2_decode_prefill_scale_vs_scalar_registry() {
        use tempura_kernels::ggml::blocks::{BlockQ4_0, BlockQ8_0};
        use tempura_kernels::ggml::vec_dot as scalar_registry;
        use tempura_kernels::ggml::vec_dot_avx2;

        fn cast<T: Copy>(bytes: &[u8], len: usize) -> &[T] {
            assert!(bytes.len() >= len * std::mem::size_of::<T>());
            unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const T, len) }
        }

        if !(std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma"))
        {
            eprintln!("SKIP: host lacks AVX2+FMA -- avx2-vs-scalar pair cannot run");
            return;
        }

        let runner = DualPipelineRunner::new(1e-6);
        // decode k 256/1024/4096 + prefill-scale k 16384 (block = 32)
        let ns = [256, 1024, 4096, 16384];
        for format in [VecDotFormat::Q4_0Q8_0, VecDotFormat::Q8_0Q8_0] {
            let ty = format.ggml_type();
            let scalar = |n: usize, w: &[u8], a: &[u8]| -> f32 {
                let mut r = 0.0f32;
                scalar_registry::vec_dot(n, &mut r, w, a, ty);
                r
            };
            let avx2 = |n: usize, w: &[u8], a: &[u8]| -> f32 {
                unsafe {
                    match format {
                        VecDotFormat::Q4_0Q8_0 => vec_dot_avx2::vec_dot_q4_0_q8_0_avx2(
                            n,
                            cast::<BlockQ4_0>(w, n / 32),
                            cast::<BlockQ8_0>(a, n / 32),
                        ),
                        VecDotFormat::Q8_0Q8_0 => vec_dot_avx2::vec_dot_q8_0_q8_0_avx2(
                            n,
                            cast::<BlockQ8_0>(w, n / 32),
                            cast::<BlockQ8_0>(a, n / 32),
                        ),
                        _ => unreachable!("loop list is the step-5 pair only"),
                    }
                }
            };
            let report = runner.compare_vec_dot(
                "avx2-vs-scalar decode/prefill scale",
                format,
                &scalar,
                &avx2,
                &ns,
                1e-4,
            );
            for r in &report.results {
                eprintln!("  {}: {}", r.test_name, r.detail);
            }
            assert!(
                report.pass,
                "{format:?} avx2 vs scalar at decode/prefill scale: {:?}",
                report.results
            );
        }
    }

    /// The IQ decode leg (2026-12-10): the IQ4_NL / IQ4_XS AVX2 decode
    /// kernels vs the scalar registry at the standard k ladder (decode k
    /// 256/1024/4096 + prefill-scale 16384). CLASS: REASSOCIATION/fold
    /// shape -- the integer stage is exact on both sides (the
    /// mul_add_epi8 pair bound 2*127*128 = 32512 < 2^15), the difference
    /// is the f32 fold: eight per-lane chains with per-32[-pair] i32
    /// partials + one horizontal sum vs the sequential per-group sumf
    /// (iq4_xs additionally folds the sub-block scale product per group
    /// on the scalar side while the AVX2 body keeps ls integer-exact).
    /// Pinned bitwise by the constructed counterexamples in kernels
    /// (scalar 1.0 vs AVX2 0.0); this arm pins that representative data
    /// sits far below the documented 1e-4 regression band.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn vec_dot_iq4_avx2dots_vs_scalar_registry() {
        use tempura_kernels::ggml::blocks::{BlockIQ4NL, BlockIQ4XS, BlockQ8K, BlockQ8_0};
        use tempura_kernels::ggml::vec_dot as scalar_registry;
        use tempura_kernels::ggml::vec_dot_avx2;

        fn cast<T: Copy>(bytes: &[u8], len: usize) -> &[T] {
            assert!(bytes.len() >= len * std::mem::size_of::<T>());
            unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const T, len) }
        }

        if !(std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma"))
        {
            eprintln!("SKIP: host lacks AVX2+FMA -- the IQ4 avx2 pair cannot run");
            return;
        }

        let runner = DualPipelineRunner::new(1e-6);
        // The standard k ladder: iq4_nl consumes 8..512 blocks,
        // iq4_xs 1..64 superblocks.
        let ns = [256, 1024, 4096, 16384];
        for format in [VecDotFormat::IQ4NLQ8_0, VecDotFormat::IQ4XSQ8K] {
            let ty = format.ggml_type();
            let scalar = |n: usize, w: &[u8], a: &[u8]| -> f32 {
                let mut r = 0.0f32;
                scalar_registry::vec_dot(n, &mut r, w, a, ty);
                r
            };
            let avx2 = |n: usize, w: &[u8], a: &[u8]| -> f32 {
                unsafe {
                    match format {
                        VecDotFormat::IQ4NLQ8_0 => vec_dot_avx2::vec_dot_iq4_nl_q8_0_avx2(
                            n,
                            cast::<BlockIQ4NL>(w, n / 32),
                            cast::<BlockQ8_0>(a, n / 32),
                        ),
                        VecDotFormat::IQ4XSQ8K => vec_dot_avx2::vec_dot_iq4_xs_q8_k_avx2(
                            n,
                            cast::<BlockIQ4XS>(w, n / 256),
                            cast::<BlockQ8K>(a, n / 256),
                        ),
                        _ => unreachable!("loop list is the IQ4 pair only"),
                    }
                }
            };
            let report = runner.compare_vec_dot(
                "iq4 avx2 dot vs scalar-registry",
                format,
                &scalar,
                &avx2,
                &ns,
                1e-4,
            );
            for r in &report.results {
                eprintln!("  {}: {}", r.test_name, r.detail);
            }
            assert!(
                report.pass,
                "{format:?} avx2 vs scalar (reassociation class): {:?}",
                report.results
            );
        }
    }

    /// Wave-1 step 6: the Q5_K AVX2-vs-scalar class MEASURED at
    /// decode/prefill scale through the registry-grade compare. The live
    /// Q5_K production arm is `quants_llama::ggml_vec_dot_q5_k_q8_k` (the
    /// raw AVX2 body behind the decode-graph kernel_table TY_Q5K slot),
    /// measured here against the Tier-A scalar registry at
    /// `vec_dot::vec_dot`'s own granularity. TWO grouping classes ride
    /// this pair (see the Tier-B row in quants_llama.rs): the step-5
    /// lane-fmadd reassociation of the main term, plus the mins term
    /// riding a separate accumulator on the AVX2 side -- both are PINNED
    /// bitwise by constructed counterexamples in kernels; this arm pins
    /// that representative data sits far below the documented 1e-4
    /// regression band (two-plus orders above the measured worst).
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn vec_dot_q5_k_avx2_vs_scalar_registry() {
        use tempura_kernels::ggml::blocks::{BlockQ5K, BlockQ8K};
        use tempura_kernels::ggml::quants_llama;
        use tempura_kernels::ggml::vec_dot as scalar_registry;

        fn cast<T: Copy>(bytes: &[u8], len: usize) -> &[T] {
            assert!(bytes.len() >= len * std::mem::size_of::<T>());
            unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const T, len) }
        }

        if !(std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma"))
        {
            eprintln!("SKIP: host lacks AVX2+FMA -- avx2-vs-scalar pair cannot run");
            return;
        }

        let runner = DualPipelineRunner::new(1e-6);
        // decode k 256/1024/4096 + prefill-scale k 16384 (block = 256)
        let ns = [256, 1024, 4096, 16384];
        let format = VecDotFormat::Q5KQ8K;
        let ty = format.ggml_type();
        let scalar = |n: usize, w: &[u8], a: &[u8]| -> f32 {
            let mut r = 0.0f32;
            scalar_registry::vec_dot(n, &mut r, w, a, ty);
            r
        };
        let avx2 = |n: usize, w: &[u8], a: &[u8]| -> f32 {
            unsafe {
                quants_llama::ggml_vec_dot_q5_k_q8_k(
                    n,
                    cast::<BlockQ5K>(w, n / 256),
                    cast::<BlockQ8K>(a, n / 256),
                )
            }
        };
        let report = runner.compare_vec_dot(
            "q5_k avx2-vs-scalar decode/prefill scale",
            format,
            &scalar,
            &avx2,
            &ns,
            1e-4,
        );
        for r in &report.results {
            eprintln!("  {}: {}", r.test_name, r.detail);
        }
        assert!(
            report.pass,
            "Q5KQ8K avx2 vs scalar at decode/prefill scale: {:?}",
            report.results
        );
    }

    // -- IQ-1: the tiled-driver compare_gemm arms (docs/iq-tiled-design.md) --

    use tempura_kernels::ggml::tiled::{mul_mat_q_tiled_forced, TiledArm, TiledFormat};

    fn tiled_scalar_gemm(m: usize, n: usize, k: usize, w: &[u8], aq: &[u8], dst: &mut [f32]) {
        mul_mat_q_tiled_forced(TiledArm::ScalarTiled, w, aq, dst, m, n, k);
    }

    #[cfg(target_arch = "x86_64")]
    fn tiled_avx2_gemm(m: usize, n: usize, k: usize, w: &[u8], aq: &[u8], dst: &mut [f32]) {
        mul_mat_q_tiled_forced(TiledArm::Avx2, w, aq, dst, m, n, k);
    }

    /// Per-element registry vec_dot reference: the stock mul_mat path's
    /// arithmetic (the raw registry dispatcher over the SAME quantized
    /// activation rows -- the pluggable vec_dot side of the design).
    fn vec_dot_reference_gemm(m: usize, n: usize, k: usize, w: &[u8], aq: &[u8], dst: &mut [f32]) {
        use tempura_kernels::ggml::GgmlType;
        let kblocks = k / 256;
        let w_row = kblocks * 136;
        let a_row = kblocks * 292;
        for row in 0..m {
            let act = &aq[row * a_row..(row + 1) * a_row];
            for col in 0..n {
                let wcol = &w[col * w_row..(col + 1) * w_row];
                let mut r = 0.0f32;
                tempura_kernels::ggml::vec_dot::vec_dot(
                    k,
                    &mut r,
                    wcol,
                    act,
                    GgmlType::IQ4XS,
                );
                dst[row * n + col] = r;
            }
        }
    }

    /// Arm 0 (the sanity pivot): scalar-tiled vs ITSELF gates 0.0 -- any
    /// nonzero bit means the driver is not deterministic (workspace
    /// contamination across workers/windows).
    #[test]
    fn gemm_iq4xs_scalar_tiled_vs_itself() {
        let runner = DualPipelineRunner::new(0.0);
        let shapes = [(8usize, 48usize, 256usize), (24, 40, 512), (256, 72, 256)];
        let report = runner.compare_gemm_iq4xs(
            "iq4xs scalar-tiled vs itself (determinism)",
            &tiled_scalar_gemm,
            &tiled_scalar_gemm,
            &shapes,
            0.0,
        );
        for r in &report.results {
            eprintln!("  {}: {}", r.test_name, r.detail);
        }
        assert!(report.pass, "{:?}", report.results);
    }

    /// Arm 1 (the registry row's evidence): avx2-tiled vs scalar-tiled --
    /// the REASSOCIATION class (identical exact-i32 slab content for all
    /// inputs per the Verus flagship; only the f32 epilogue folds
    /// differ). Gate 1e-5 on the absum denominator -- two-plus orders
    /// above the measured worst.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn gemm_iq4xs_avx2_vs_scalar_tiled() {
        if !tempura_kernels::ggml::tiled::tiled_avx2_supported() {
            eprintln!("SKIP: host lacks AVX2+FMA");
            return;
        }
        let runner = DualPipelineRunner::new(1e-5);
        let shapes = [
            (8usize, 48usize, 256usize),
            (24, 40, 512),
            (32, 64, 768),
            (256, 72, 256),
        ];
        let report = runner.compare_gemm_iq4xs(
            "iq4xs avx2-tiled vs scalar-tiled (reassociation)",
            &tiled_scalar_gemm,
            &tiled_avx2_gemm,
            &shapes,
            1e-5,
        );
        for r in &report.results {
            eprintln!("  {}: {}", r.test_name, r.detail);
        }
        assert!(report.pass, "{:?}", report.results);
    }

    /// Arm 2 (the folded class): both tiled arms vs the per-element
    /// registry vec_dot -- the FOLD-SHAPE class (the design's
    /// never-bit-exact pair: the generic folds (d*yd*ls)*gd per 32-group
    /// per block into sumf; the tiled arms fold d0*(ls*corr) per
    /// subblock / once per slab -- same exact integers, different f32
    /// rounding chain). The C-tiled-vector leg of this class lives in
    /// kernels (the ggml_crossval_iq4xs_tiled_dst consumer: real C
    /// data, both C dsts, plus the quantizer byte-pin).
    #[test]
    fn gemm_iq4xs_tiled_vs_vec_dot_reference() {        let runner = DualPipelineRunner::new(1e-5);
        let shapes = [(8usize, 48usize, 256usize), (24, 40, 512), (32, 64, 768)];
        let report = runner.compare_gemm_iq4xs(
            "iq4xs scalar-tiled vs per-element vec_dot (fold shape)",
            &vec_dot_reference_gemm,
            &tiled_scalar_gemm,
            &shapes,
            1e-5,
        );
        for r in &report.results {
            eprintln!("  {}: {}", r.test_name, r.detail);
        }
        assert!(report.pass, "{:?}", report.results);
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn gemm_iq4xs_avx2_vs_vec_dot_reference() {
        if !tempura_kernels::ggml::tiled::tiled_avx2_supported() {
            eprintln!("SKIP: host lacks AVX2+FMA");
            return;
        }
        let runner = DualPipelineRunner::new(1e-5);
        let shapes = [(8usize, 48usize, 256usize), (24, 40, 512), (32, 64, 768)];
        let report = runner.compare_gemm_iq4xs(
            "iq4xs avx2-tiled vs per-element vec_dot (fold shape)",
            &vec_dot_reference_gemm,
            &tiled_avx2_gemm,
            &shapes,
            1e-5,
        );
        for r in &report.results {
            eprintln!("  {}: {}", r.test_name, r.detail);
        }
        assert!(report.pass, "{:?}", report.results);
    }

    /// IQ-2b round 2: the AVX512VNNI tiled arm vs the AVX2 arm at
    /// rel_tol = 0.0 -- the BIT-IDENTITY claim at the driver level
    /// (dpbusd's biased dot minus BIAS*bsums = the AVX2 debiased corr;
    /// the same f32 fold). SKIP-loudly on non-avx512 hosts (the laptop
    /// bisects land on the AVX2 arm there); fishtank hosts pin it.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn gemm_iq4xs_vnni_vs_avx2_bitidentical() {
        if !tempura_kernels::ggml::tiled::tiled_vnni_supported()
            || !tempura_kernels::ggml::tiled::tiled_avx2_supported()
        {
            eprintln!("SKIP: host lacks AVX512F+VNNI or AVX2+FMA");
            return;
        }
        fn tiled_vnni_gemm(m: usize, n: usize, k: usize, w: &[u8], aq: &[u8], dst: &mut [f32]) {
            mul_mat_q_tiled_forced(TiledArm::Avx512Vnni, w, aq, dst, m, n, k);
        }
        let runner = DualPipelineRunner::new(0.0);
        let shapes = [
            (8usize, 48usize, 256usize),
            (24, 40, 512),
            (32, 64, 768),
            (256, 72, 256),
        ];
        let report = runner.compare_gemm_iq4xs(
            "iq4xs vnni-tiled vs avx2-tiled (bit-identity)",
            &tiled_avx2_gemm,
            &tiled_vnni_gemm,
            &shapes,
            0.0,
        );
        for r in &report.results {
            eprintln!("  {}: {}", r.test_name, r.detail);
        }
        assert!(report.pass, "{:?}", report.results);
    }

    /// IQ-3 close-out: the per-format grid gemm comparators. For each of
    /// the five grid formats, TWO relations at the standing ragged
    /// shape ladder:
    ///   (a) avx2-tiled vs scalar-tiled at 1e-5 on the tile-extracted
    ///       cancellation-aware absum (the reassociation class -- the
    ///       laptop-runnable arm; SKIP only off-AVX2 hosts);
    ///   (b) vnni vs avx2 at rel_tol 0.0 (the BIT-IDENTITY claim at the
    ///       format's own SUBBLK geometry -- SKIP-loudly off-VNNI hosts,
    ///       the gemm_iq4xs_vnni_vs_avx2_bitidentical pattern).
    /// The registry rows (one per format, 0.0) cite arm (b).
    /// The per-format grid suite body (IQ-3 close-out): (a) avx2-vs-scalar
    /// banded (laptop-runnable), (b) vnni-vs-avx2 at rel_tol 0.0 (the
    /// bit-identity; SKIP-loudly off-VNNI hosts).
    fn grid_format_comparator_suite(name: &str, fmt: TiledFormat) {
        use tempura_kernels::ggml::tiled::{forced_nb16, forced_nb8};
        if !tempura_kernels::ggml::tiled::tiled_avx2_supported() {
            eprintln!("SKIP {name}: host lacks AVX2+FMA");
            return;
        }
        let nb = fmt.nb();
        let mk = |arm: TiledArm| -> Box<dyn Fn(usize, usize, usize, &[u8], &[u8], &mut [f32])> {
            match nb {
                8 => Box::new(move |m, n, k, w, aq, dst| {
                    forced_nb8(arm, fmt, w, aq, dst, m, n, k)
                }),
                _ => Box::new(move |m, n, k, w, aq, dst| {
                    forced_nb16(arm, fmt, w, aq, dst, m, n, k)
                }),
            }
        };
        let shapes = [(8usize, 48usize, 256usize), (24, 40, 512), (32, 64, 768)];
        let runner = DualPipelineRunner::new(1e-5);

        // (a) the reassociation class: avx2-tiled vs the scalar-tiled
        // reference, cancellation-aware absum gate
        let report = runner.compare_gemm_grid(
            &format!("{name} avx2-tiled vs scalar-tiled (reassociation)"),
            fmt,
            &mk(TiledArm::ScalarTiled),
            &mk(TiledArm::Avx2),
            &shapes,
            1e-5,
        );
        for r in &report.results {
            eprintln!("  {}: {}", r.test_name, r.detail);
        }
        assert!(report.pass, "{:?}", report.results);

        // (b) the bit-identity: vnni vs avx2 at rel_tol 0.0
        if !tempura_kernels::ggml::tiled::tiled_vnni_supported() {
            eprintln!("SKIP {name}: host lacks AVX512F+VNNI -- the bit-identity arm");
            return;
        }
        let report = runner.compare_gemm_grid(
            &format!("{name} vnni vs avx2 (bit-identity)"),
            fmt,
            &mk(TiledArm::Avx2),
            &mk(TiledArm::Avx512Vnni),
            &shapes,
            0.0,
        );
        for r in &report.results {
            eprintln!("  {}: {}", r.test_name, r.detail);
        }
        assert!(report.pass, "{:?}", report.results);
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn gemm_grid_iq2_xxs_comparators() {
        grid_format_comparator_suite("iq2_xxs", TiledFormat::Iq2Xxs);
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn gemm_grid_iq2_xs_comparators() {
        grid_format_comparator_suite("iq2_xs", TiledFormat::Iq2Xs);
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn gemm_grid_iq2_s_comparators() {
        grid_format_comparator_suite("iq2_s", TiledFormat::Iq2S);
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn gemm_grid_iq3_xxs_comparators() {
        grid_format_comparator_suite("iq3_xxs", TiledFormat::Iq3Xxs);
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn gemm_grid_iq3_s_comparators() {
        grid_format_comparator_suite("iq3_s", TiledFormat::Iq3S);
    }

    /// IQ-3b: the K-QUANT rows (the min-bearing class) -- the same
    /// two-arm discipline: avx2-tiled vs the scalar-tiled reference at
    /// the cancellation-aware absum band, then vnni-vs-avx2 at
    /// rel_tol 0.0 (the bit-identity claim extended to the mins chain:
    /// both arms' s1/s2 are exact-i32 with identical content and one
    /// cvt per chain).
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn gemm_grid_q4k_comparators() {
        grid_format_comparator_suite("q4_k", TiledFormat::Q4K);
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn gemm_grid_q5k_comparators() {
        grid_format_comparator_suite("q5_k", TiledFormat::Q5K);
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn gemm_grid_q6k_comparators() {
        grid_format_comparator_suite("q6_k", TiledFormat::Q6K);
    }

    /// Wave-1 step 7: the THREE reachable Q6_K AVX2-class bodies vs the
    /// scalar registry at the sizes that matter -- decode k =
    /// 256/1024/4096 + prefill-scale k = 16384 (64 blocks):
    ///  - the quants_llama file-by-file translation (the live prefill
    ///    GEMM range + m=1 decode body),
    ///  - the vec_dot_avx2 mixed twin (vec_dot_best's arm),
    ///  - the vnni dp-busd body (the compile-time dispatch target on
    ///    avx_vnni builds -- the kernel_table TY_Q6K slot's arm).
    /// Gate = the documented 1e-4 class band (two-plus orders above the
    /// measured worst). Each body's reassociation class is pinned
    /// BITWISE by a constructed counterexample in kernels (scalar 1.0 vs
    /// avx2 0.0 for the first two; the inverted scalar 0.0 vs vnni 1.0
    /// for the sequential-chain body) -- this arm pins that
    /// representative data sits far below the band.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn vec_dot_q6_k_avx2_vs_scalar_registry() {
        use tempura_kernels::ggml::blocks::{BlockQ6K, BlockQ8K};
        use tempura_kernels::ggml::quants_llama;
        use tempura_kernels::ggml::vec_dot as scalar_registry;
        use tempura_kernels::ggml::vec_dot_avx2;

        fn cast<T: Copy>(bytes: &[u8], len: usize) -> &[T] {
            assert!(bytes.len() >= len * std::mem::size_of::<T>());
            unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const T, len) }
        }

        if !(std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma"))
        {
            eprintln!("SKIP: host lacks AVX2+FMA -- avx2-vs-scalar pair cannot run");
            return;
        }

        let runner = DualPipelineRunner::new(1e-6);
        // decode k 256/1024/4096 + prefill-scale k 16384 (block = 256)
        let ns = [256, 1024, 4096, 16384];
        let format = VecDotFormat::Q6KQ8K;
        let ty = format.ggml_type();
        let scalar = |n: usize, w: &[u8], a: &[u8]| -> f32 {
            let mut r = 0.0f32;
            scalar_registry::vec_dot(n, &mut r, w, a, ty);
            r
        };
        let translation = |n: usize, w: &[u8], a: &[u8]| -> f32 {
            unsafe {
                quants_llama::ggml_vec_dot_q6_k_q8_k(
                    n,
                    cast::<BlockQ6K>(w, n / 256),
                    cast::<BlockQ8K>(a, n / 256),
                )
            }
        };
        let twin = |n: usize, w: &[u8], a: &[u8]| -> f32 {
            unsafe {
                vec_dot_avx2::vec_dot_q6_k_q8_k_avx2(
                    n,
                    cast::<BlockQ6K>(w, n / 256),
                    cast::<BlockQ8K>(a, n / 256),
                )
            }
        };
        type DotFn = fn(usize, &[u8], &[u8]) -> f32;
        let mut arms: Vec<(&str, DotFn)> = vec![
            ("q6_k quants_llama translation", translation),
            ("q6_k mixed twin", twin),
        ];
        #[cfg(any(target_feature = "avxvnni", target_feature = "avx512vnni"))]
        arms.push((
            "q6_k vnni dp-busd",
            |n: usize, w: &[u8], a: &[u8]| -> f32 {
                unsafe {
                    vec_dot_avx2::vec_dot_q6_k_q8_k_vnni(
                        n,
                        cast::<BlockQ6K>(w, n / 256),
                        cast::<BlockQ8K>(a, n / 256),
                    )
                }
            },
        ));
        for (name, avx2) in arms {
            let report = runner.compare_vec_dot(name, format, &scalar, &avx2, &ns, 1e-4);
            for r in &report.results {
                eprintln!("  {}: {}", r.test_name, r.detail);
            }
            assert!(
                report.pass,
                "{name}: q6_k avx2 vs scalar at decode/prefill scale: {:?}",
                report.results
            );
        }
    }

    /// Wave-1 step 8: the THREE reachable Q4_K AVX2-class bodies vs the
    /// scalar registry at the sizes that matter -- decode k =
    /// 256/1024/4096 + prefill-scale k = 16384 (64 blocks):
    ///  - the quants_llama file-by-file translation (the literal asm!
    ///    body, live via the fused preq jobs + forward_q4k_preq + the
    ///    m=1 decode),
    ///  - the vec_dot_avx2 twin (bit-identical to the translation;
    ///    vec_dot_best's arm),
    ///  - the vnni dp-busd body (the compile-time dispatch target on
    ///    avx_vnni builds -- the kernel_table TY_Q4K slot's arm).
    /// Gate = the documented 1e-4 class band (two-plus orders above the
    /// measured worst). The TWO grouping classes (lane assignment +
    /// separate acc_m mins) and the vnni mins sub-class are pinned
    /// BITWISE by the constructed counterexamples in kernels (scalar
    /// 1.0 vs SIMD 0.0; scalar -4.0 vs SIMD -2.0; twin 0.0 vs vnni -4.0)
    /// -- this arm pins that representative data sits far below the
    /// band. The pair/4x2 siblings are additionally gated bit-identical
    /// per output to the vnni single at every n.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn vec_dot_q4_k_avx2_vs_scalar_registry() {
        use tempura_kernels::ggml::blocks::{BlockQ4K, BlockQ8K};
        use tempura_kernels::ggml::quants_llama;
        use tempura_kernels::ggml::vec_dot as scalar_registry;
        use tempura_kernels::ggml::vec_dot_avx2;

        fn cast<T: Copy>(bytes: &[u8], len: usize) -> &[T] {
            assert!(bytes.len() >= len * std::mem::size_of::<T>());
            unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const T, len) }
        }

        if !(std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma"))
        {
            eprintln!("SKIP: host lacks AVX2+FMA -- avx2-vs-scalar pair cannot run");
            return;
        }

        let runner = DualPipelineRunner::new(1e-6);
        // decode k 256/1024/4096 + prefill-scale k 16384 (block = 256)
        let ns = [256, 1024, 4096, 16384];
        let format = VecDotFormat::Q4KQ8K;
        let ty = format.ggml_type();
        let scalar = |n: usize, w: &[u8], a: &[u8]| -> f32 {
            let mut r = 0.0f32;
            scalar_registry::vec_dot(n, &mut r, w, a, ty);
            r
        };
        let translation = |n: usize, w: &[u8], a: &[u8]| -> f32 {
            unsafe {
                quants_llama::ggml_vec_dot_q4_k_q8_k(
                    n,
                    cast::<BlockQ4K>(w, n / 256),
                    cast::<BlockQ8K>(a, n / 256),
                )
            }
        };
        let twin = |n: usize, w: &[u8], a: &[u8]| -> f32 {
            unsafe {
                vec_dot_avx2::vec_dot_q4_k_q8_k_avx2(
                    n,
                    cast::<BlockQ4K>(w, n / 256),
                    cast::<BlockQ8K>(a, n / 256),
                )
            }
        };
        type DotFn = fn(usize, &[u8], &[u8]) -> f32;
        let mut arms: Vec<(&str, DotFn)> = vec![
            ("q4_k quants_llama translation", translation),
            ("q4_k twin", twin),
        ];
        #[cfg(any(target_feature = "avxvnni", target_feature = "avx512vnni"))]
        arms.push((
            "q4_k vnni dp-busd",
            |n: usize, w: &[u8], a: &[u8]| -> f32 {
                unsafe {
                    vec_dot_avx2::vec_dot_q4_k_q8_k_vnni(
                        n,
                        cast::<BlockQ4K>(w, n / 256),
                        cast::<BlockQ8K>(a, n / 256),
                    )
                }
            },
        ));
        for (name, avx2) in arms {
            let report = runner.compare_vec_dot(name, format, &scalar, &avx2, &ns, 1e-4);
            for r in &report.results {
                eprintln!("  {}: {}", r.test_name, r.detail);
            }
            assert!(
                report.pass,
                "{name}: q4_k avx2 vs scalar at decode/prefill scale: {:?}",
                report.results
            );
        }
    }

    /// Wave-2 (2026-12-10f): the tempura-native PREQ-Q8 family --
    /// `q4k_dot_q8_{avx2,vnni}` vs the scalar twin `q4k_dot_q8_scalar` at
    /// decode/prefill k scale (256/1024/4096/16384), over the PRODUCTION
    /// preq quantizer's activations (PreQuantizedActivations::from_f32).
    /// Gate rel_tol = 0.0 -- the family is BIT-IDENTICAL for ALL inputs
    /// (exact integer stage on every lane grouping: scalar sequential i32
    /// |partial| <= 32*15*128 < 2^31; maddubs i16 pairs <= 2*15*128 = 3840
    /// < 2^15, no saturation even for hostile -128 activations; dpbusd
    /// likewise -- and the f32 epilogue is the same expression at the same
    /// order in all three bodies). Pinned bitwise in kernels on random +
    /// adversarial max-magnitude fixtures; any nonzero diff here is a
    /// regression. HISTORY NOTE: this arm's first run is what exposed the
    /// scalar twin's OOB panic (it read qs[j*64+i] off a 128-byte plane --
    /// wave-1 step 8 added the twin swinging and no gate ever exercised
    /// it); the twin is fixed and now carries this row as evidence.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn q4k_dot_q8_family_vs_scalar_preq() {
        use tempura_kernels::quantized::{q4k_dot_q8_avx2, q4k_dot_q8_scalar, q4k_dot_q8_vnni};
        use tempura_kernels::{Q4K_BLOCK_BYTES, Q4K_BLOCK_SIZE, Q4K_GROUPS};

        if !(std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma"))
        {
            eprintln!("SKIP: host lacks AVX2+FMA -- preq-q8 family arm cannot run");
            return;
        }

        let runner = DualPipelineRunner::new(1e-6);
        let ns = [256, 1024, 4096, 16384];

        let scalar = |n: usize, w: &[u8], q8: &[i8], sc: &[f32], gs: &[f32]| -> f32 {
            let mut sum = 0.0f32;
            for blk in 0..n / 256 {
                let off = blk * Q4K_BLOCK_BYTES;
                sum += q4k_dot_q8_scalar(
                    &w[off..off + Q4K_BLOCK_BYTES],
                    &q8[blk * Q4K_BLOCK_SIZE..(blk + 1) * Q4K_BLOCK_SIZE],
                    sc[blk],
                    &gs[blk * Q4K_GROUPS..(blk + 1) * Q4K_GROUPS],
                );
            }
            sum
        };
        let avx2 = |n: usize, w: &[u8], q8: &[i8], sc: &[f32], gs: &[f32]| -> f32 {
            let mut sum = 0.0f32;
            for blk in 0..n / 256 {
                let off = blk * Q4K_BLOCK_BYTES;
                sum += unsafe {
                    q4k_dot_q8_avx2(
                        &w[off..off + Q4K_BLOCK_BYTES],
                        &q8[blk * Q4K_BLOCK_SIZE..(blk + 1) * Q4K_BLOCK_SIZE],
                        sc[blk],
                        &gs[blk * Q4K_GROUPS..(blk + 1) * Q4K_GROUPS],
                    )
                };
            }
            sum
        };
        let vnni = |n: usize, w: &[u8], q8: &[i8], sc: &[f32], gs: &[f32]| -> f32 {
            let mut sum = 0.0f32;
            for blk in 0..n / 256 {
                let off = blk * Q4K_BLOCK_BYTES;
                sum += unsafe {
                    q4k_dot_q8_vnni(
                        &w[off..off + Q4K_BLOCK_BYTES],
                        &q8[blk * Q4K_BLOCK_SIZE..(blk + 1) * Q4K_BLOCK_SIZE],
                        sc[blk],
                        &gs[blk * Q4K_GROUPS..(blk + 1) * Q4K_GROUPS],
                    )
                };
            }
            sum
        };
        type PreqDotFn = fn(usize, &[u8], &[i8], &[f32], &[f32]) -> f32;
        for (name, opt) in [("q4k_dot_q8 avx2", avx2 as PreqDotFn), ("q4k_dot_q8 vnni", vnni as PreqDotFn)] {
            if name.contains("vnni") && !std::arch::is_x86_feature_detected!("avxvnni") {
                continue; // the runtime probe's own arm (wave-2): not compiled in reach here
            }
            let report = runner.compare_preq_dot_q8(name, &scalar, &opt, &ns, 0.0);
            for r in &report.results {
                eprintln!("  {}: {}", r.test_name, r.detail);
            }
            assert!(
                report.pass,
                "{name}: q4k preq-q8 vs scalar (bit-identity gate 0.0): {:?}",
                report.results
            );
        }
    }

    /// Wave-2 (2026-12-10f): the tempura-native F32 preq family's live arm
    /// -- `q6k_dot_block_avx2` vs the scalar twin `q6k_dot_block` at
    /// decode/prefill k scale (256/1024/4096/16384), over seeded random f32
    /// activations (the normalized-activation class the three production
    /// seams feed it). A real REASSOCIATION class -- the scalar rounds per
    /// element (up to two inexact products: ((a*d)*sc)*q) and accumulates
    /// one sequential sumf; the AVX2 body computes the exact integer
    /// w = sc*(q6-32) per chunk, FMADDs a*w into eight lane accumulators and
    /// folds them in a fixed horizontal tree -- pinned bitwise by the
    /// constructed single-element grid in kernels (24/128 candidates differ
    /// in bits, worst rel 1.135e-7); gate = the family band, two-plus
    /// orders above the measured worst case.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn q6k_dot_block_avx2_vs_scalar_preq() {
        use tempura_kernels::quantized::{q6k_dot_block, q6k_dot_block_avx2};
        use tempura_kernels::{Q6K_BLOCK_BYTES, Q6K_BLOCK_SIZE};

        if !(std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma"))
        {
            eprintln!("SKIP: host lacks AVX2+FMA -- q6k f32-preq arm cannot run");
            return;
        }

        let runner = DualPipelineRunner::new(1e-6);
        let ns = [256, 1024, 4096, 16384];

        let scalar = |n: usize, w: &[u8], a: &[f32]| -> f32 {
            let mut sum = 0.0f32;
            for blk in 0..n / 256 {
                let off = blk * Q6K_BLOCK_BYTES;
                sum += q6k_dot_block(
                    &w[off..off + Q6K_BLOCK_BYTES],
                    &a[blk * Q6K_BLOCK_SIZE..(blk + 1) * Q6K_BLOCK_SIZE],
                );
            }
            sum
        };
        let avx2 = |n: usize, w: &[u8], a: &[f32]| -> f32 {
            let mut sum = 0.0f32;
            for blk in 0..n / 256 {
                let off = blk * Q6K_BLOCK_BYTES;
                sum += unsafe {
                    q6k_dot_block_avx2(
                        &w[off..off + Q6K_BLOCK_BYTES],
                        &a[blk * Q6K_BLOCK_SIZE..(blk + 1) * Q6K_BLOCK_SIZE],
                    )
                };
            }
            sum
        };
        let report = runner.compare_f32_dot_q6k("q6k_dot_block avx2", &scalar, &avx2, &ns, 1e-4);
        for r in &report.results {
            eprintln!("  {}: {}", r.test_name, r.detail);
        }
        assert!(
            report.pass,
            "q6k f32-preq avx2 vs scalar at decode/prefill scale: {:?}",
            report.results
        );
    }

    /// The production dispatch fns (vec_dot_{q4_0_q8_0,q8_0_q8_0,q4_k_q8_k,
    /// q6_k_q8_k}_dispatch) vs the scalar registry. The dispatch arm is
    /// compile-time selected (avx512 > vnni > avx2 > scalar by
    /// target_feature); the cfg! check guarantees at least the AVX2 arm is
    /// compiled in, so this comparison is never vacuously scalar-vs-scalar.
    /// Same reassociation class and tolerance as the raw-fn arm above.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn vec_dot_dispatch_vs_scalar_registry() {
        use tempura_kernels::ggml::blocks::{
            BlockQ4K, BlockQ4_0, BlockQ6K, BlockQ8K, BlockQ8_0,
        };
        use tempura_kernels::ggml::vec_dot as scalar_registry;
        use tempura_kernels::ggml::vec_dot_avx2;

        fn cast<T: Copy>(bytes: &[u8], len: usize) -> &[T] {
            assert!(bytes.len() >= len * std::mem::size_of::<T>());
            unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const T, len) }
        }

        if !cfg!(all(target_feature = "avx2", target_feature = "fma")) {
            eprintln!(
                "SKIP: built without AVX2+FMA codegen -- dispatch would fall back to scalar"
            );
            return;
        }

        let runner = DualPipelineRunner::new(1e-6);
        for format in [
            VecDotFormat::Q4_0Q8_0,
            VecDotFormat::Q8_0Q8_0,
            VecDotFormat::Q4KQ8K,
            VecDotFormat::Q6KQ8K,
        ] {
            let ty = format.ggml_type();
            let scalar = |n: usize, w: &[u8], a: &[u8]| -> f32 {
                let mut r = 0.0f32;
                scalar_registry::vec_dot(n, &mut r, w, a, ty);
                r
            };
            let dispatch = |n: usize, w: &[u8], a: &[u8]| -> f32 {
                match format {
                    VecDotFormat::Q4_0Q8_0 => vec_dot_avx2::vec_dot_q4_0_q8_0_dispatch(
                        n,
                        cast::<BlockQ4_0>(w, n / 32),
                        cast::<BlockQ8_0>(a, n / 32),
                    ),
                    VecDotFormat::Q8_0Q8_0 => vec_dot_avx2::vec_dot_q8_0_q8_0_dispatch(
                        n,
                        cast::<BlockQ8_0>(w, n / 32),
                        cast::<BlockQ8_0>(a, n / 32),
                    ),
                    VecDotFormat::Q4KQ8K => vec_dot_avx2::vec_dot_q4_k_q8_k_dispatch(
                        n,
                        cast::<BlockQ4K>(w, n / 256),
                        cast::<BlockQ8K>(a, n / 256),
                    ),
                    VecDotFormat::Q6KQ8K => vec_dot_avx2::vec_dot_q6_k_q8_k_dispatch(
                        n,
                        cast::<BlockQ6K>(w, n / 256),
                        cast::<BlockQ8K>(a, n / 256),
                    ),
                    // No AVX2 dispatch wrapper exists for the ternary
                    // formats, the wave-1 step-4 scalar-only set, Q5_K
                    // (whose live seam is the decode-graph kernel_table
                    // slot, gated by kernel_table tests in
                    // tempura-kernels), or the IQ4 pair whose live seam
                    // is mul_mat::vec_dot_best (gated by the
                    // TEMPURA_NO_AVX2_IQ4 bisect children in
                    // tempura-kernels); the loop list never selects them.
                    scalar_only @ (VecDotFormat::Q2_0Q8_0
                    | VecDotFormat::TQ2_0Q8K
                    | VecDotFormat::TQ1_0Q8K
                    | VecDotFormat::Q4_1Q8_1
                    | VecDotFormat::Q5_0Q8_0
                    | VecDotFormat::Q5_1Q8_1
                    | VecDotFormat::Q5KQ8K
                    | VecDotFormat::MXFP4Q8_0
                    | VecDotFormat::NVFP4Q8_0
                    | VecDotFormat::IQ4NLQ8_0
                    | VecDotFormat::IQ4XSQ8K) => {
                        unreachable!("no AVX2 dispatch for {scalar_only:?}")
                    }
                }
            };
            let bs = format.block_size();
            let ns = [bs, bs * 4, bs * 16, bs * 64];
            let report = runner.compare_vec_dot(
                "dispatch vs scalar-registry",
                format,
                &scalar,
                &dispatch,
                &ns,
                1e-4,
            );
            for r in &report.results {
                eprintln!("  {}: {}", r.test_name, r.detail);
            }
            assert!(
                report.pass,
                "{format:?} dispatch vs scalar (reassociation class): {:?}",
                report.results
            );
        }
    }

    /// The quantize Tier-A shape: the scalar path against itself must be
    /// BYTE-identical (rel_tol = 0.0). This is the arm a wave-1 idiomatic
    /// twin plugs into as the second impl when its op sequence matches
    /// the admitted scalar translation exactly.
    #[test]
    fn quantize_scalar_self_byte_exact() {
        use tempura_kernels::ggml::quantize::quantize_activations_scalar;

        let runner = DualPipelineRunner::new(1e-6);
        for format in [
            QuantizeFormat::Q8_0,
            QuantizeFormat::Q8_1,
            QuantizeFormat::Q8K,
        ] {
            let ty = format.ggml_type();
            let scalar = |src: &[f32], dst: &mut [u8]| quantize_activations_scalar(src, dst, ty);
            let bs = format.block_size();
            let ns = [bs, bs * 4, bs * 16, bs * 64];
            let report = runner.compare_quantize(
                "scalar-quantize-self",
                format,
                &scalar,
                &scalar,
                &ns,
                0.0,
            );
            assert!(report.pass, "{format:?} self: {:?}", report.results);
            for r in &report.results {
                assert_eq!(
                    r.max_abs_diff, 0.0,
                    "{format:?} self must be byte-identical ({})",
                    r.detail
                );
            }
        }
    }

    /// The REAL quantize pair that exists today: the AVX2 fast paths
    /// (ggml/vec_dot_avx2.rs quantize_row_q8_0_avx2 / quantize_row_q8_k_avx2,
    /// the shipping arm of `quantize_activations` on x86) vs the scalar
    /// path.
    ///
    /// CLASS: BYTE TIE-BREAK, not byte-exact -- provably, not just measured:
    /// the scalar path rounds half away from zero (roundf, ggml's ref
    /// semantics) while cvtps_epi32 rounds half to even, and the q8_k AVX2
    /// signed-max scan takes the first element within a 1e-10 absolute
    /// window of amax. Both divergences are PINNED by the kernels tests
    /// q8_0_avx2_scalar_tie_break_class / q8_k_avx2_scalar_signed_max_window_
    /// class (constructed counterexamples), which is why the registry's
    /// byte-exact claim covers only the scalar arm. On seeded random rows the
    /// measured mismatch fraction is 0 (exact .5 ties and window collisions
    /// have ~zero probability); the 1e-3 gate here is a regression band two
    /// orders above the worst plausible measurement, NOT an equivalence
    /// claim.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn quantize_avx2_vs_scalar_measured_class() {
        use tempura_kernels::ggml::blocks::{BlockQ8K, BlockQ8_0};
        use tempura_kernels::ggml::quantize::quantize_activations_scalar;
        use tempura_kernels::ggml::vec_dot_avx2;

        fn cast_mut<T: Copy>(bytes: &mut [u8], len: usize) -> &mut [T] {
            assert!(bytes.len() >= len * std::mem::size_of::<T>());
            unsafe { std::slice::from_raw_parts_mut(bytes.as_mut_ptr() as *mut T, len) }
        }

        if !(std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma"))
        {
            eprintln!("SKIP: host lacks AVX2+FMA -- avx2-vs-scalar quantize pair cannot run");
            return;
        }

        let runner = DualPipelineRunner::new(1e-6);
        for format in [QuantizeFormat::Q8_0, QuantizeFormat::Q8K] {
            let ty = format.ggml_type();
            let scalar = |src: &[f32], dst: &mut [u8]| quantize_activations_scalar(src, dst, ty);
            // The raw AVX2 fast-path fns (exactly what a wave-1 twin would
            // displace from the shipping dispatcher).
            let avx2 = |src: &[f32], dst: &mut [u8]| unsafe {
                match format {
                    QuantizeFormat::Q8_0 => vec_dot_avx2::quantize_row_q8_0_avx2(
                        src,
                        cast_mut::<BlockQ8_0>(dst, src.len() / 32),
                    ),
                    QuantizeFormat::Q8K => vec_dot_avx2::quantize_row_q8_k_avx2(
                        src,
                        cast_mut::<BlockQ8K>(dst, src.len() / 256),
                    ),
                    QuantizeFormat::Q8_1 => unreachable!("no AVX2 q8_1 variant"),
                }
            };
            let bs = format.block_size();
            let ns = [bs, bs * 4, bs * 16, bs * 64];
            let report = runner.compare_quantize(
                "avx2-fast-path vs scalar-quantize",
                format,
                &scalar,
                &avx2,
                &ns,
                1e-3,
            );
            for r in &report.results {
                eprintln!("  {}: {}", r.test_name, r.detail);
            }
            assert!(
                report.pass,
                "{format:?} avx2 vs scalar (byte tie-break class): {:?}",
                report.results
            );
        }
    }

    /// The dequant Tier-A shape (wave-1 step 2): the scalar registry path
    /// against itself must be BIT-identical (rel_tol = 0.0) on every COVERED
    /// format -- the single-class arm a wave-1 idiomatic twin plugs into as
    /// the second impl when its op sequence matches the admitted scalar
    /// translation exactly. Also exercises the registry's fail-closed
    /// COVERED assert on every COVERED format.
    #[test]
    fn dequant_scalar_self_bit_exact() {
        use tempura_kernels::ggml::dequantize::ScalarDequantRegistry;

        let runner = DualPipelineRunner::new(1e-6);
        let registry = ScalarDequantRegistry;
        for format in [
            DequantFormat::Q4_0,
            DequantFormat::IQ4NL,
            DequantFormat::Q4K,
            DequantFormat::Q6K,
            DequantFormat::Q5K,
            DequantFormat::Q2K,
            DequantFormat::Q3K,
            DequantFormat::IQ4XS,
            // Ternary set (wave-1 step 3): COVERED since the 2026-12-10
            // mapping fixes; the self arm exercises the fail-closed
            // registry dispatch for each.
            DequantFormat::Q2_0,
            DequantFormat::TQ2_0,
            DequantFormat::TQ1_0,
            // Legacy scalar-only basic quants + micro-FP (wave-1 step 4).
            DequantFormat::Q4_1,
            DequantFormat::Q5_0,
            DequantFormat::Q5_1,
            DequantFormat::MXFP4,
            DequantFormat::NVFP4,
        ] {
            let ty = format.ggml_type();
            let scalar =
                |w: &[u8], out: &mut [f32], n: usize| registry.dequantize_row(w, out, ty, n);
            let bs = format.block_size();
            let ns = [bs, bs * 4, bs * 16, bs * 64];
            let report = runner.compare_dequant(
                "scalar-dequant-self",
                format,
                &scalar,
                &scalar,
                &ns,
                0.0,
            );
            assert!(report.pass, "{format:?} self: {:?}", report.results);
            for r in &report.results {
                assert_eq!(
                    r.max_abs_diff, 0.0,
                    "{format:?} self must be bit-identical ({})",
                    r.detail
                );
            }
        }
    }

    /// The two raw-byte shipping entries against each other: the
    /// type-erased dispatcher `dequantize_row` (match + cast_blocks_aligned)
    /// vs the alloc wrapper `dequantize_to_f32` (its own match + the same
    /// casts). Same inner scalar fns => bit-identical at every shape; this
    /// gates the dispatch/cast seam a future twin would have to preserve.
    #[test]
    fn dequant_row_vs_dequantize_to_f32_bit_exact() {
        use tempura_kernels::ggml::dequantize::{dequantize_row, dequantize_to_f32};

        let runner = DualPipelineRunner::new(1e-6);
        for format in [
            DequantFormat::Q4_0,
            DequantFormat::IQ4NL,
            DequantFormat::Q4K,
            DequantFormat::Q6K,
            DequantFormat::Q5K,
            DequantFormat::Q2K,
            DequantFormat::Q3K,
            DequantFormat::IQ4XS,
            DequantFormat::Q2_0,
            DequantFormat::TQ2_0,
            DequantFormat::TQ1_0,
            DequantFormat::Q4_1,
            DequantFormat::Q5_0,
            DequantFormat::Q5_1,
            DequantFormat::MXFP4,
            DequantFormat::NVFP4,
        ] {
            let ty = format.ggml_type();
            let via_row = |w: &[u8], out: &mut [f32], n: usize| dequantize_row(w, out, ty, n);
            let via_to_f32 = |w: &[u8], out: &mut [f32], n: usize| {
                out.copy_from_slice(&dequantize_to_f32(ty, w, n))
            };
            let bs = format.block_size();
            let ns = [bs, bs * 4, bs * 16, bs * 64];
            let report = runner.compare_dequant(
                "dequantize_row vs dequantize_to_f32",
                format,
                &via_row,
                &via_to_f32,
                &ns,
                0.0,
            );
            for r in &report.results {
                eprintln!("  {}: {}", r.test_name, r.detail);
            }
            assert!(
                report.pass,
                "{format:?} dequantize_row vs dequantize_to_f32: {:?}",
                report.results
            );
        }
    }

    #[test]
    fn q6k_cpu_ref_vs_opt() {
        use tempura_kernels::quantized::{CpuMatMulQ4K, CpuMatMulQ4KOpt};
        let runner = DualPipelineRunner::new(1e-6);
        let ref_k = CpuMatMulQ4K;
        let opt_k = CpuMatMulQ4KOpt;
        let configs = vec![
            Q6kConfig { m: 1, n: 16, k: 256 },
            Q6kConfig { m: 1, n: 64, k: 512 },
            Q6kConfig { m: 4, n: 32, k: 256 },
        ];
        // 1% rel tol -- Q6K i16 quant is 256x finer than Q4K i8
        let report = runner.compare_q6k("Q6K-ref-vs-opt", &ref_k, &opt_k, &configs, 0.01);
        for r in &report.results {
            eprintln!("  {}: {}", r.test_name, r.detail);
        }
        assert!(report.pass, "Q6K dual-pipeline ref vs opt failed");
    }

    #[test]
    fn report_serializes_to_json() {
        let runner = DualPipelineRunner::default();
        let cpu = CpuAttention;
        let configs = vec![test_generators::attention_configs()[0].clone()];
        let report = runner.compare_attention("test", &cpu, &cpu, &configs);
        let json = serde_json::to_string_pretty(&report).unwrap();
        assert!(json.contains("\"pass\": true"));
        assert!(json.contains("\"tier\": \"tested\""));
    }

    /// q6k_configs is accessible from gpu_tests via test_generators
    #[test]
    fn q6k_configs_accessible() {
        let configs = test_generators::q6k_configs();
        assert_eq!(configs.len(), 3);
    }

    // -- #34 A3 kernels-family dual-pipeline tests (w2k1) ---------------------
    //
    // One arm per admitted family; the registry rows' proof strings cite
    // these tests by name. Mirror the existing style: bounded configs,
    // explicit tolerance, assert report.pass.

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fused_avx2_arms_vs_scalar_bit_identical() {
        use tempura_kernels::fused::{fused_sqrelu_mul_avx2, residual_add_avx2};
        // The graded arms call the RAW AVX2 bodies (not the runtime
        // dispatcher), so the pinned arm is the AVX2 one specifically.
        // Guarded reachability: without AVX2 the arm is unreachable and
        // the run records a SKIP (the standing SIMD-row scoping rule --
        // this host has AVX2, so the gate runs here).
        if !std::arch::is_x86_feature_detected!("avx2") {
            eprintln!("skip: fused_avx2_arms_vs_scalar_bit_identical -- host lacks avx2");
            return;
        }
        let runner = DualPipelineRunner::new(0.0);

        // fused_sqrelu_mul: the raw AVX2 arm vs the scalar body it
        // dispatches over. Per element max(g,0)^2 * u -- identical
        // expression tree, no lane reassociation (one output lane per
        // input lane pair). Odd n exercises the AVX2 tail loop.
        let sqrelu_scalar = |g: &mut [f32], aux: &[f32]| -> Vec<f32> {
            let n = g.len();
            let up = &aux[..n];
            for i in 0..n {
                let r = g[i].max(0.0);
                g[i] = r * r * up[i];
            }
            g.to_vec()
        };
        let sqrelu_avx2 = |g: &mut [f32], aux: &[f32]| -> Vec<f32> {
            let n = g.len();
            let up = &aux[..n];
            unsafe {
                fused_sqrelu_mul_avx2(g, up, n);
            }
            g.to_vec()
        };
        let report = runner.compare_fused_pair(
            "fused_sqrelu_mul avx2 vs scalar",
            &sqrelu_scalar,
            &sqrelu_avx2,
            &[8, 17, 64, 128],
            0.0,
        );
        for r in &report.results {
            eprintln!("  {}: {}", r.test_name, r.detail);
        }
        assert!(report.pass, "fused_sqrelu_mul avx2 vs scalar failed");

        // residual_add: the raw AVX2 arm vs the scalar body.
        let add_scalar = |d: &mut [f32], aux: &[f32]| -> Vec<f32> {
            let s = &aux[..d.len()];
            for i in 0..d.len() {
                d[i] += s[i];
            }
            d.to_vec()
        };
        let add_avx2 = |d: &mut [f32], aux: &[f32]| -> Vec<f32> {
            let n = d.len();
            let s = &aux[..n];
            unsafe {
                residual_add_avx2(d, s, n);
            }
            d.to_vec()
        };
        let report = runner.compare_fused_pair(
            "residual_add avx2 vs scalar",
            &add_scalar,
            &add_avx2,
            &[8, 17, 64, 128],
            0.0,
        );
        for r in &report.results {
            eprintln!("  {}: {}", r.test_name, r.detail);
        }
        assert!(report.pass, "residual_add avx2 vs scalar failed");
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fused_q8snap_vs_sequential_bit_identical() {
        use tempura_kernels::fused::{fused_residual_rmsnorm_q8snap, fused_rmsnorm_q8snap};
        use tempura_kernels::portable_math::q8_snap;
        use tempura_kernels::rmsnorm::CpuRMSNormGgml;
        use tempura_kernels::RMSNorm;

        let runner = DualPipelineRunner::new(0.0);
        let eps = 1e-5f32;

        // The unfused reference: CpuRMSNormGgml::forward + q8_snap as two
        // sequential passes. n spans full q8 blocks (multiples of 32) and
        // a partial-block tail (100). aux = weight.
        let seq = |x: &mut [f32], aux: &[f32]| -> Vec<f32> {
            let n = x.len();
            let w = &aux[..n];
            CpuRMSNormGgml.forward(x, w, n, eps).unwrap();
            q8_snap(x);
            x.to_vec()
        };
        let fused = |x: &mut [f32], aux: &[f32]| -> Vec<f32> {
            let n = x.len();
            let w = &aux[..n];
            fused_rmsnorm_q8snap(x, w, n, eps);
            x.to_vec()
        };
        let report = runner.compare_fused_pair(
            "fused_rmsnorm_q8snap vs CpuRMSNormGgml+q8_snap",
            &seq,
            &fused,
            &[32, 64, 100, 128],
            0.0,
        );
        for r in &report.results {
            eprintln!("  {}: {}", r.test_name, r.detail);
        }
        assert!(report.pass, "fused_rmsnorm_q8snap vs sequential failed");

        // The residual variant: aux carries residual ++ weight; the graded
        // output is the hidden update ++ the normed row.
        let seq_res = |hidden: &mut [f32], aux: &[f32]| -> Vec<f32> {
            let n = hidden.len();
            let (residual, weight) = aux.split_at(n);
            for i in 0..n {
                hidden[i] += residual[i];
            }
            let mut normed = hidden.to_vec();
            CpuRMSNormGgml.forward(&mut normed, weight, n, eps).unwrap();
            q8_snap(&mut normed);
            let mut out = hidden.to_vec();
            out.extend_from_slice(&normed);
            out
        };
        let fused_res = |hidden: &mut [f32], aux: &[f32]| -> Vec<f32> {
            let n = hidden.len();
            let (residual, weight) = aux.split_at(n);
            let mut normed = vec![0.0f32; n];
            fused_residual_rmsnorm_q8snap(hidden, residual, &mut normed, weight, n, eps);
            let mut out = hidden.to_vec();
            out.extend_from_slice(&normed);
            out
        };
        let report = runner.compare_fused_pair(
            "fused_residual_rmsnorm_q8snap vs sequential",
            &seq_res,
            &fused_res,
            &[32, 64, 100, 128],
            0.0,
        );
        for r in &report.results {
            eprintln!("  {}: {}", r.test_name, r.detail);
        }
        assert!(report.pass, "fused_residual_rmsnorm_q8snap vs sequential failed");
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn tl2_gemv_lut_vs_direct_scalar() {
        use tempura_kernels::tl2::{repack_i2s_to_tl2, tl2_forward, tl2_gemv_direct_scalar};

        // Reachability guard: the LUT path runtime-dispatches to AVX2 and
        // silently no-ops without it (tl2_gemv_tiles_cfg returns false
        // inside the pool closure), which would compare the oracle against
        // a zeroed buffer -- record a SKIP instead of grading a vacuous
        // arm. This host has AVX2, so the gate runs here.
        if !std::arch::is_x86_feature_detected!("avx2") {
            eprintln!("skip: tl2_gemv_lut_vs_direct_scalar -- host lacks avx2");
            return;
        }
        let runner = DualPipelineRunner::new(0.0);

        // The AVX2 LUT-GEMV side: repack I2S -> TL2 (the production
        // preprocess; both scales derive from the same 4 tail bytes) then
        // run the tiled LUT path.
        let lut_arm = |acts: &[f32], i2s: &[u8], out: &mut [f32], m: usize, k: usize| -> bool {
            let (tl2_data, tl2_scale) = match repack_i2s_to_tl2(i2s, m, k) {
                Some(x) => x,
                None => return false,
            };
            tl2_forward(acts, &tl2_data, tl2_scale, out, m, k)
        };
        // The scalar oracle: the module's designated ground truth, run
        // over the raw I2S bytes with the weight scale they store.
        let scalar_arm = |acts: &[f32], i2s: &[u8], out: &mut [f32], m: usize, k: usize| -> bool {
            let off = m * k / 4;
            let w_scale = f32::from_ne_bytes([
                i2s[off],
                i2s[off + 1],
                i2s[off + 2],
                i2s[off + 3],
            ]);
            tl2_gemv_direct_scalar(acts, i2s, w_scale, out, m, k);
            true
        };

        // Shapes scoped to the real-BitNet dim class: k a multiple of 128
        // (the I2S 128-element group contract -- repack and the scalar
        // oracle both decode by group) with two_k = k % 96 a multiple of
        // 32 (the two-part BK2 block). k=128 -> two_k=32 (the two-part
        // tail path); 256/640 -> two_k=64; 384 -> pure three-part.
        let report = runner.compare_gemv_tl2(
            "tl2_lut_gemv vs direct_scalar",
            &scalar_arm,
            &lut_arm,
            &[(128, 128), (128, 256), (256, 384), (128, 640)],
            0.0,
        );
        for r in &report.results {
            eprintln!("  {}: {}", r.test_name, r.detail);
        }
        assert!(report.pass, "tl2 lut gemv vs direct scalar failed");
    }

    #[test]
    fn sampler_fused_vs_full_token_agreement() {
        use tempura_kernels::sampling::CpuSampler;
        use tempura_kernels::{Sampler, SamplingParams};

        let runner = DualPipelineRunner::new(0.0);

        // The full path: apply + sample_token over the dense probs.
        let full = |logits: &[f32],
                    params: &SamplingParams,
                    rng: &mut dyn RngCore|
         -> Option<u32> {
            let mut probs = vec![0.0f32; logits.len()];
            CpuSampler.apply(logits, &mut probs, params).unwrap();
            Some(CpuSampler.sample_token(&probs, Some(rng)))
        };
        // The fused decode path: top-k heap + O(k) softmax over the
        // surviving candidates.
        let fused = |logits: &[f32],
                     params: &SamplingParams,
                     rng: &mut dyn RngCore|
         -> Option<u32> {
            CpuSampler.sample_from_logits(logits, params, Some(rng))
        };

        // Mirrors the in-kernels fused_sampler_matches_full_path case
        // table: (temperature, top_k, top_p, min_p), typical_p disabled so
        // the fused path covers the config.
        let mk = |temp: f32, k: usize, p: f32, min_p: f32| SamplingParams {
            temperature: temp,
            top_k: k,
            top_p: p,
            min_p,
            ..SamplingParams::default()
        };
        let cases: Vec<(usize, SamplingParams)> = vec![
            (1000, mk(1.0, 50, 1.0, 0.0)),
            (1000, mk(0.8, 40, 0.95, 0.0)),
            (1000, mk(1.3, 10, 0.9, 0.0)),
            (1000, mk(0.7, 128, 1.0, 0.0)),
            (1000, mk(0.9, 25, 0.9, 0.05)),
        ];
        let report = runner.compare_sampler_decode(
            "CpuSampler fused vs full (token agreement)",
            &full,
            &fused,
            &cases,
            20,
            0.0,
        );
        for r in &report.results {
            eprintln!("  {}: {}", r.test_name, r.detail);
        }
        assert!(report.pass, "sampler fused vs full token agreement failed");
    }

    #[test]
    fn matmul_bt_vs_rowmajor() {
        use tempura_kernels::matmul::CpuMatMul;
        use tempura_kernels::MatMul;

        let runner = DualPipelineRunner::new(0.0);

        // The canonical row-major arm: forward over b stored [k, n].
        let rowmajor =
            |m: usize, n: usize, k: usize, a: &[f32], b: &[f32], dst: &mut [f32]| {
                CpuMatMul.forward(a, b, dst, m, n, k).unwrap();
            };
        // The layout arm: forward_b_transposed over the SAME values laid
        // out [n, k] (the transpose the arm exists to avoid).
        let bt = |m: usize, n: usize, k: usize, a: &[f32], b: &[f32], dst: &mut [f32]| {
            let mut b_t = vec![0.0f32; n * k];
            for i in 0..n {
                for c in 0..k {
                    b_t[i * k + c] = b[c * n + i];
                }
            }
            CpuMatMul
                .forward_b_transposed(a, &b_t, dst, m, n, k)
                .unwrap();
        };

        // REASSOCIATION class (the gemm crate packs the two stride
        // configs differently): cancellation-aware 1e-4 band, matching the
        // row's documented class -- NOT bit-identity, NOT a worst-case
        // tolerance.
        let report = runner.compare_gemm_f32(
            "CpuMatMul forward_b_transposed vs forward",
            &rowmajor,
            &bt,
            &[(1, 16, 8), (4, 32, 16), (8, 64, 64), (1, 1024, 512)],
            1e-4,
        );
        for r in &report.results {
            eprintln!("  {}: {}", r.test_name, r.detail);
        }
        assert!(report.pass, "matmul bt vs rowmajor failed");
    }

    #[test]
    fn turboquant_append_vs_full_bit_exact() {
        // compare_kv_append drives CpuPolarQuant internally (both arms
        // over the same seeded data): compress(first) + compress_append(
        // second) must equal compress(first ++ second), bits compared
        // across mins/maxs/quantized payloads AND the decompressed rows.
        let runner = DualPipelineRunner::new(0.0);
        let report = runner.compare_kv_append(
            "CpuPolarQuant append vs full",
            3,
            32,
            &[(3, 2, 64), (2, 5, 128), (4, 1, 96), (1, 3, 33)],
            0.0,
        );
        for r in &report.results {
            eprintln!("  {}: {}", r.test_name, r.detail);
        }
        assert!(report.pass, "turboquant append vs full failed");
    }

    // =========================================================================
    // #34 A3 llama-family dual-pipeline comparators (#34-llama block -- the
    // six families this round brought into the registry contract: mul_mat,
    // repack_llama (Q6K), repack_llama2 (Q4K/Q4_0), flash_attn_llama,
    // vec_llama SIMD arms, quants_llama_neon [aarch64 rows, pending arm]).
    // Keep this block contiguous for the parallel w2k1 merge.
    // =========================================================================

    /// #34 A3 mul_mat: the dispatching production arm (mul_mat_q ->
    /// vec_dot_best runtime SIMD dispatch + par_run) vs the scalar
    /// reference (mul_mat_q_scalar -> the ScalarVecDotRegistry arm).
    /// Both sides share the SAME activation quantizer, so the measured
    /// class is exactly the dispatched dot-arm reassociation; graded
    /// like the q4k/q6k matmul comparators (mad / max_ref). Non-vacuous
    /// on SIMD hosts: the AVX2 arms are a reassociation class.
    #[test]
    fn mul_mat_q_dispatch_vs_scalar_reference() {
        use tempura_kernels::ggml::mul_mat::{mul_mat_q, mul_mat_q_scalar};
        use tempura_kernels::ggml::{GgmlType, blocks::*};

        // Weight makers: seeded random valid blocks, n rows x k cols
        // row-major (the layout both mul_mat arms consume).
        let make_q4_0_weights = |n: usize, k: usize| -> Vec<u8> {
            let mut rng = rand::rngs::StdRng::seed_from_u64(0xC0FFEE);
            let blocks: Vec<BlockQ4_0> = (0..n * (k / 32))
                .map(|_| BlockQ4_0 {
                    d: half::f16::from_f32(0.01 + rng.random::<f32>() * 0.5).to_bits(),
                    qs: std::array::from_fn(|_| rng.random::<u8>()),
                })
                .collect();
            blocks_to_bytes(&blocks)
        };
        let make_q8_0_weights = |n: usize, k: usize| -> Vec<u8> {
            let mut rng = rand::rngs::StdRng::seed_from_u64(0xBADF00D);
            let src: Vec<f32> = (0..n * k).map(|_| rng.random::<f32>() * 2.0 - 1.0).collect();
            let mut blocks = vec![BlockQ8_0 { d: 0, qs: [0; 32] }; n * (k / 32)];
            for i in 0..blocks.len() {
                tempura_kernels::ggml::quantize::quantize_row_q8_0(
                    &src[i * 32..(i + 1) * 32],
                    &mut blocks[i..i + 1],
                );
            }
            blocks_to_bytes(&blocks)
        };
        let make_q5_k_weights = |n: usize, k: usize| -> Vec<u8> {
            let mut rng = rand::rngs::StdRng::seed_from_u64(0x5EED5);
            let blocks: Vec<BlockQ5K> = (0..n * (k / 256))
                .map(|_| BlockQ5K {
                    d: half::f16::from_f32(0.01 + rng.random::<f32>() * 0.5).to_bits(),
                    dmin: half::f16::from_f32(0.01 + rng.random::<f32>() * 0.5).to_bits(),
                    scales: std::array::from_fn(|_| rng.random::<u8>() & 0x3F),
                    qh: std::array::from_fn(|_| rng.random::<u8>()),
                    qs: std::array::from_fn(|_| rng.random::<u8>()),
                })
                .collect();
            blocks_to_bytes(&blocks)
        };

        // (type, weights, m, n, k) -- the five dispatched formats with a
        // live AVX2 arm, decode + prefill shapes.
        let mut worst = 0.0f32;
        let mut any_diff = false;
        for (ty, weights, m, n, k) in [
            (GgmlType::Q4_0, make_q4_0_weights(16, 256), 1usize, 16usize, 256usize),
            (GgmlType::Q4_0, make_q4_0_weights(16, 256), 4, 16, 256),
            (GgmlType::Q8_0, make_q8_0_weights(32, 256), 1, 32, 256),
            (GgmlType::Q4K, make_q4k_weights(16, 256, 42), 1, 16, 256),
            (GgmlType::Q4K, make_q4k_weights(16, 512, 42), 4, 16, 512),
            (GgmlType::Q6K, make_q6k_weights(16, 256, 42), 1, 16, 256),
            (GgmlType::Q6K, make_q6k_weights(8, 256, 42), 4, 8, 256),
            (GgmlType::Q5K, make_q5_k_weights(16, 256), 1, 16, 256),
        ] {
            let acts: Vec<f32> = {
                let mut rng = rand::rngs::StdRng::seed_from_u64(99);
                (0..m * k).map(|_| rng.random::<f32>() * 2.0 - 1.0).collect()
            };
            let mut out_ref = vec![0.0f32; m * n];
            let mut out_opt = vec![0.0f32; m * n];
            mul_mat_q_scalar(ty, &weights, &acts, &mut out_ref, m, n, k);
            mul_mat_q(ty, &weights, &acts, &mut out_opt, m, n, k);
            let mad = max_abs_diff(&out_ref, &out_opt);
            let max_ref = out_ref.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
            let rel_err = if max_ref > 1e-6 { mad / max_ref } else { mad };
            eprintln!(
                "mul_mat dispatch-vs-scalar {ty:?} m={m} n={n} k={k}: mad={mad:.6e} max_ref={max_ref:.6e} rel={rel_err:.3e}"
            );
            assert!(
                rel_err <= 1e-4,
                "{ty:?} m={m} n={n} k={k}: dispatch-vs-scalar rel={rel_err:.3e} exceeds the 1e-4 band"
            );
            worst = worst.max(rel_err);
            any_diff |= mad > 0.0;
        }
        eprintln!(
            "mul_mat dispatch-vs-scalar: worst rel={worst:.3e} (band 1e-4), any_bit_diff={any_diff}"
        );
    }

    /// #34 A3 repack_llama (Q6K): the repacked-layout GEMV (m=1 decode)
    /// and 8x4 GEMM (m>=4 prefill) vs the strided scalar reference
    /// (mul_mat_q_scalar -> ScalarVecDotRegistry Q6K). The repack is a
    /// lossless permutation; the GEMV shares the strided quantizer with
    /// the reference (pure reassociation class), the GEMM additionally
    /// carries the 4x4-interleave quantizer's tie-break class. Graded
    /// mad / max_ref.
    #[test]
    fn repack_q6k_gemv_vs_strided_scalar() {
        use tempura_kernels::ggml::blocks::*;
        use tempura_kernels::ggml::mul_mat::mul_mat_q_scalar;
        use tempura_kernels::ggml::quantize::quantize_row_q8_k;
        use tempura_kernels::ggml::repack_llama::{
            ggml_gemv_q6_k_8x8_q8_k, repack_q6_k_to_q6_k_8_bl,
        };
        use tempura_kernels::ggml::GgmlType;

        let (m, n, k) = (1usize, 16usize, 256usize);
        let weights = make_q6k_weights(n, k, 42);
        let acts: Vec<f32> = {
            let mut rng = rand::rngs::StdRng::seed_from_u64(17);
            (0..m * k).map(|_| rng.random::<f32>() * 2.0 - 1.0).collect()
        };

        // Reference: the strided scalar path.
        let mut out_ref = vec![0.0f32; m * n];
        mul_mat_q_scalar(GgmlType::Q6K, &weights, &acts, &mut out_ref, m, n, k);

        // Optimized: repack (interleave=8) + the strided-quantizer GEMV.
        let blocks: &[BlockQ6K] = unsafe {
            std::slice::from_raw_parts(weights.as_ptr() as *const BlockQ6K, n * (k / 256))
        };
        let mut packed = Vec::new();
        repack_q6_k_to_q6_k_8_bl(blocks, n, k / 256, 8, &mut packed).unwrap();
        let mut q8k = vec![BlockQ8K { d: 0.0, qs: [0i8; 256], bsums: [0i16; 16] }; k / 256];
        quantize_row_q8_k(&acts, &mut q8k);
        let mut out_opt = vec![0.0f32; m * n];
        unsafe {
            ggml_gemv_q6_k_8x8_q8_k(
                k,
                out_opt.as_mut_ptr(),
                packed.as_ptr() as *const u8,
                q8k.as_ptr() as *const u8,
                m,
                n,
            );
        }

        let mad = max_abs_diff(&out_ref, &out_opt);
        let max_ref = out_ref.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        let rel_err = if max_ref > 1e-6 { mad / max_ref } else { mad };
        eprintln!(
            "repack q6k gemv n={n} k={k}: mad={mad:.6e} max_ref={max_ref:.6e} rel={rel_err:.3e}"
        );
        assert!(
            rel_err <= 1e-4,
            "q6k gemv repacked-vs-strided rel={rel_err:.3e} exceeds the 1e-4 band"
        );
    }

    #[test]
    fn repack_q6k_gemm_vs_strided_scalar() {
        use tempura_kernels::ggml::blocks::*;
        use tempura_kernels::ggml::mul_mat::mul_mat_q_scalar;
        use tempura_kernels::ggml::repack::quantize_mat_q8k_4x4;
        use tempura_kernels::ggml::repack_llama::{
            ggml_gemm_q6_k_8x4_q8_k, repack_q6_k_to_q6_k_8_bl,
        };
        use tempura_kernels::ggml::GgmlType;

        for (m, n, k) in [(4usize, 16usize, 256usize), (8usize, 16usize, 512usize)] {
            let weights = make_q6k_weights(n, k, 42);
            let acts: Vec<f32> = {
                let mut rng = rand::rngs::StdRng::seed_from_u64(17);
                (0..m * k).map(|_| rng.random::<f32>() * 2.0 - 1.0).collect()
            };

            let mut out_ref = vec![0.0f32; m * n];
            mul_mat_q_scalar(GgmlType::Q6K, &weights, &acts, &mut out_ref, m, n, k);

            let blocks: &[BlockQ6K] = unsafe {
                std::slice::from_raw_parts(weights.as_ptr() as *const BlockQ6K, n * (k / 256))
            };
            let mut packed = Vec::new();
            repack_q6_k_to_q6_k_8_bl(blocks, n, k / 256, 4, &mut packed).unwrap();
            let packed_a = quantize_mat_q8k_4x4(&acts, m, k);
            let mut out_opt = vec![0.0f32; m * n];
            unsafe {
                ggml_gemm_q6_k_8x4_q8_k(
                    k,
                    out_opt.as_mut_ptr(),
                    n,
                    packed.as_ptr() as *const u8,
                    packed_a.as_ptr() as *const u8,
                    m,
                    n,
                );
            }

            let mad = max_abs_diff(&out_ref, &out_opt);
            let max_ref = out_ref.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
            let rel_err = if max_ref > 1e-6 { mad / max_ref } else { mad };
            eprintln!(
                "repack q6k gemm m={m} n={n} k={k}: mad={mad:.6e} max_ref={max_ref:.6e} rel={rel_err:.3e}"
            );
            assert!(
                rel_err <= 1e-4,
                "q6k gemm m={m} n={n} k={k}: repacked-vs-strided rel={rel_err:.3e} exceeds the 1e-4 band"
            );
        }
    }

    /// #34 A3 repack_llama2 (Q4K): the repacked 8x8 GEMM vs the strided
    /// scalar reference. Exercises the ENTRY (runtime avxvnni-probed --
    /// records which body ran), the direct avxvnni body, and the
    /// avx512vnni body when the host allows (PENDING HOST ARM on this
    /// AVX2+avxvnni development laptop).
    #[test]
    fn repack_q4k_gemm_vs_strided_scalar() {
        use tempura_kernels::ggml::blocks::*;
        use tempura_kernels::ggml::mul_mat::mul_mat_q_scalar;
        use tempura_kernels::ggml::repack::quantize_mat_q8k_4x8;
        use tempura_kernels::ggml::repack_llama::repack_q4_k_to_q4_k_8_bl;
        use tempura_kernels::ggml::repack_llama2::{
            ggml_gemm_q4_k_8x8_q8_k, ggml_gemm_q4_k_8x8_q8_k_avx512vnni,
            ggml_gemm_q4_k_8x8_q8_k_avxvnni,
        };
        use tempura_kernels::ggml::GgmlType;

        for (m, n, k) in [(4usize, 16usize, 256usize), (8usize, 24usize, 512usize)] {
            let weights = make_q4k_weights(n, k, 42);
            let acts: Vec<f32> = {
                let mut rng = rand::rngs::StdRng::seed_from_u64(99);
                (0..m * k).map(|_| rng.random::<f32>() * 2.0 - 1.0).collect()
            };

            let mut out_ref = vec![0.0f32; m * n];
            mul_mat_q_scalar(GgmlType::Q4K, &weights, &acts, &mut out_ref, m, n, k);

            let blocks: &[BlockQ4K] = unsafe {
                std::slice::from_raw_parts(weights.as_ptr() as *const BlockQ4K, n * (k / 256))
            };
            let mut packed = Vec::new();
            repack_q4_k_to_q4_k_8_bl(blocks, n, k / 256, 8, &mut packed).unwrap();
            let packed_a = quantize_mat_q8k_4x8(&acts, m, k);

            let run = |label: &str, gemm: unsafe fn(usize, *mut f32, usize, *const u8, *const u8, usize, usize)| unsafe {
                let mut out_opt = vec![0.0f32; m * n];
                gemm(
                    k,
                    out_opt.as_mut_ptr(),
                    n,
                    packed.as_ptr() as *const u8,
                    packed_a.as_ptr() as *const u8,
                    m,
                    n,
                );
                let mad = max_abs_diff(&out_ref, &out_opt);
                let max_ref = out_ref.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
                let rel_err = if max_ref > 1e-6 { mad / max_ref } else { mad };
                eprintln!(
                    "repack q4k gemm [{label}] m={m} n={n} k={k}: mad={mad:.6e} max_ref={max_ref:.6e} rel={rel_err:.3e}"
                );
                assert!(
                    rel_err <= 1e-4,
                    "q4k gemm [{label}] m={m} n={n} k={k}: repacked-vs-strided rel={rel_err:.3e} exceeds the 1e-4 band"
                );
            };

            run("entry", ggml_gemm_q4_k_8x8_q8_k);
            if std::arch::is_x86_feature_detected!("avxvnni") {
                run("avxvnni", ggml_gemm_q4_k_8x8_q8_k_avxvnni);
            } else {
                eprintln!("repack q4k gemm [avxvnni]: SKIP -- host lacks avxvnni");
            }
            if std::arch::is_x86_feature_detected!("avx512vnni") {
                run("avx512vnni", ggml_gemm_q4_k_8x8_q8_k_avx512vnni);
            } else {
                eprintln!(
                    "repack q4k gemm [avx512vnni]: SKIP -- host lacks avx512vnni (PENDING HOST ARM)"
                );
            }
        }
    }

    /// #34 A3 repack_llama2 (Q4_0): the unwired AVX2 LUT GEMV vs the
    /// strided scalar reference (both sides share quantize_row_q8_0
    /// activations -- pure lane-fold reassociation class).
    #[test]
    fn repack_q4_0_gemv_vs_strided_scalar() {
        use tempura_kernels::ggml::blocks::*;
        use tempura_kernels::ggml::mul_mat::mul_mat_q_scalar;
        use tempura_kernels::ggml::quantize::quantize_row_q8_0;
        use tempura_kernels::ggml::repack_llama2::{
            ggml_gemv_q4_0_8x8_q8_0, repack_q4_0_to_q4_0_8_bl,
        };
        use tempura_kernels::ggml::GgmlType;

        for (n, k) in [(16usize, 256usize), (8usize, 1024usize)] {
            let m = 1usize;
            let mut rng = rand::rngs::StdRng::seed_from_u64(0xC0FFEE);
            let blocks: Vec<BlockQ4_0> = (0..n * (k / 32))
                .map(|_| BlockQ4_0 {
                    d: half::f16::from_f32(0.01 + rng.random::<f32>() * 0.5).to_bits(),
                    qs: std::array::from_fn(|_| rng.random::<u8>()),
                })
                .collect();
            let weights = blocks_to_bytes(&blocks);
            let acts: Vec<f32> = {
                let mut rng = rand::rngs::StdRng::seed_from_u64(99);
                (0..m * k).map(|_| rng.random::<f32>() * 2.0 - 1.0).collect()
            };

            let mut out_ref = vec![0.0f32; m * n];
            mul_mat_q_scalar(GgmlType::Q4_0, &weights, &acts, &mut out_ref, m, n, k);

            let mut packed = Vec::new();
            repack_q4_0_to_q4_0_8_bl(&blocks, n, k / 32, 8, &mut packed).unwrap();
            let mut q8 = vec![BlockQ8_0 { d: 0, qs: [0i8; 32] }; k / 32];
            quantize_row_q8_0(&acts, &mut q8);
            let mut out_opt = vec![0.0f32; m * n];
            unsafe {
                ggml_gemv_q4_0_8x8_q8_0(
                    k,
                    out_opt.as_mut_ptr(),
                    packed.as_ptr() as *const u8,
                    q8.as_ptr() as *const u8,
                    m,
                    n,
                );
            }

            let mad = max_abs_diff(&out_ref, &out_opt);
            let max_ref = out_ref.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
            let rel_err = if max_ref > 1e-6 { mad / max_ref } else { mad };
            eprintln!(
                "repack q4_0 gemv n={n} k={k}: mad={mad:.6e} max_ref={max_ref:.6e} rel={rel_err:.3e}"
            );
            assert!(
                rel_err <= 1e-4,
                "q4_0 gemv n={n} k={k}: repacked-vs-strided rel={rel_err:.3e} exceeds the 1e-4 band"
            );
        }
    }

    /// #34 A3 flash_attn_llama: the fused f16 K/V attention (all three
    /// arms of the translated dispatch -- one_chunk decode, tiled
    /// prefill, chunked partials + reduce) vs the naive f32 reference
    /// (CpuAttention). Class: f16 K/V storage (the CpuAttentionF16
    /// row's 0.001 envelope) + online-softmax rescaling. Layout note:
    /// the flash kernel packs K/V head-major and Q head-major, the
    /// Attention trait pos-major -- both are built from the same
    /// logical values here. Graded like compare_attention (abs mad).
    #[test]
    fn flash_attn_ext_f16_vs_cpu_attention() {
        use tempura_kernels::ggml::flash_attn_llama::{
            flash_attn_ext_f16, flash_attn_ext_f16_one_chunk, flash_attn_ext_reduce_partials,
        };

        let to_f16 = |x: f32| half::f16::from_f32(x).to_bits();
        let f16_inf: u16 = 0xFC00; // f16 -inf

        // (seq_len, kv_len, n_heads, n_kv_heads, head_dim) -- bounded
        // configs covering the one_chunk decode, tiled prefill (neq1>=64)
        // and GQA shapes.
        for (seq_len, kv_len, n_heads, n_kv_heads, head_dim) in [
            (1usize, 128usize, 4usize, 4usize, 16usize),
            (1usize, 700usize, 8usize, 2usize, 32usize),
            (8usize, 8usize, 4usize, 4usize, 32usize),
            (64usize, 64usize, 4usize, 2usize, 16usize),
        ] {
            let scale = 1.0 / (head_dim as f32).sqrt();
            // Logical values, seeded.
            let q = random_vec(seq_len * n_heads * head_dim, 1);
            let k = random_vec(kv_len * n_kv_heads * head_dim, 2);
            let v = random_vec(kv_len * n_kv_heads * head_dim, 3);

            // Reference: the naive f32 arm (causal masking internal).
            let mut out_ref = vec![0.0f32; seq_len * n_heads * head_dim];
            CpuAttention
                .forward(
                    &q,
                    &k,
                    &v,
                    &mut out_ref,
                    1,
                    seq_len,
                    kv_len,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    scale,
                )
                .unwrap();

            // Flash-side layouts: q [head][token], k/v [kv_head][pos]
            // (both f16); causal f16 mask [token][pos].
            let kv_prev = kv_len - seq_len;
            let mut q_f = vec![0.0f32; q.len()];
            for s in 0..seq_len {
                for h in 0..n_heads {
                    for d in 0..head_dim {
                        q_f[(h * seq_len + s) * head_dim + d] =
                            q[(s * n_heads + h) * head_dim + d];
                    }
                }
            }
            let (mut k_f, mut v_f) = (
                vec![0u16; k.len()],
                vec![0u16; v.len()],
            );
            for p in 0..kv_len {
                for h in 0..n_kv_heads {
                    for d in 0..head_dim {
                        k_f[(h * kv_len + p) * head_dim + d] =
                            to_f16(k[(p * n_kv_heads + h) * head_dim + d]);
                        v_f[(h * kv_len + p) * head_dim + d] =
                            to_f16(v[(p * n_kv_heads + h) * head_dim + d]);
                    }
                }
            }
            let mut mask = vec![0u16; seq_len * kv_len];
            for s in 0..seq_len {
                for p in 0..kv_len {
                    mask[s * kv_len + p] = if p <= kv_prev + s { 0 } else { f16_inf };
                }
            }

            // Arm 1: the entry (one_chunk or tiled per neq1).
            let mut out_opt = vec![0.0f32; seq_len * n_heads * head_dim];
            flash_attn_ext_f16(
                &q_f,
                &k_f,
                &v_f,
                Some(&mask),
                None,
                &mut out_opt,
                seq_len,
                n_heads,
                1,
                kv_len,
                n_kv_heads,
                1,
                head_dim,
                head_dim,
                scale,
                0.0,
                0.0,
                None,
                0,
                0,
                seq_len * n_heads,
                0,
                kv_len,
            );
            let mad = max_abs_diff(&out_ref, &out_opt);
            eprintln!(
                "flash_attn [entry] s={seq_len} kv={kv_len} h={n_heads} d={head_dim}: mad={mad:.6e}"
            );
            assert!(
                mad <= 1e-3,
                "flash_attn [entry] s={seq_len} kv={kv_len}: mad={mad:.6e} exceeds the 1e-3 f16 band"
            );

            // Arm 2: the chunked partials + reduce composition (the
            // long-context dispatch; two KV chunks merged by
            // reduce_partials). Decode shapes only (neq1=1) -- the
            // partials path is the decode/long-context form. Layout:
            // reduce_partials reads head-major
            // (q_head * n_chunks + chunk) * partial_size, so each
            // chunk call gets its slice offset by ci*partial_size with
            // partial_stride = n_chunks * partial_size.
            if seq_len == 1 {
                let chunk = kv_len / 2;
                let n_chunks = 2usize;
                let partial_size = 2 + head_dim;
                let mut partials = vec![0.0f32; n_heads * n_chunks * partial_size];
                for (ci, (ic0, ic1)) in [(0usize, chunk), (chunk, kv_len)].into_iter().enumerate()
                {
                    let pchunk = &mut partials[ci * partial_size..];
                    flash_attn_ext_f16_one_chunk(
                        &q_f,
                        &k_f,
                        &v_f,
                        Some(&mask),
                        None,
                        &mut out_opt,
                        seq_len,
                        n_heads,
                        1,
                        kv_len,
                        n_kv_heads,
                        1,
                        head_dim,
                        head_dim,
                        scale,
                        0.0,
                        0.0,
                        0,
                        seq_len * n_heads,
                        ic0,
                        ic1,
                        Some(pchunk),
                        n_chunks * partial_size,
                    );
                }
                let mut out_red = vec![0.0f32; seq_len * n_heads * head_dim];
                flash_attn_ext_reduce_partials(
                    &partials,
                    &mut out_red,
                    n_heads * seq_len,
                    n_chunks,
                    kv_len,
                    chunk,
                    head_dim,
                    seq_len,
                    n_heads,
                    0,
                    1,
                );
                let mad = max_abs_diff(&out_ref, &out_red);
                eprintln!(
                    "flash_attn [chunked-reduce] s={seq_len} kv={kv_len}: mad={mad:.6e}"
                );
                assert!(
                    mad <= 1e-3,
                    "flash_attn [chunked-reduce] s={seq_len} kv={kv_len}: mad={mad:.6e} exceeds the 1e-3 f16 band"
                );
            }
        }
    }

    /// #34 A3 vec_llama: the live AVX2 f32-dot arm vs the ggml scalar
    /// generic mirror (f64 accumulation -- C-vector bit-exact). The
    /// class is lane-fold reassociation + f32-vs-f64 accumulation;
    /// cancellation-aware grading (the compare_f32_dot absum form).
    #[test]
    fn vec_dot_f32_avx2_vs_generic_mirror() {
        let runner = DualPipelineRunner::new(1e-4);
        let generic = |x: &[f32], y: &[f32]| -> f32 {
            tempura_kernels::ggml::vec_llama::vec_dot_f32_generic(x, y)
        };
        let simd = |x: &[f32], y: &[f32]| -> f32 {
            tempura_kernels::ggml::vec_llama::vec_dot_f32(x, y)
        };
        let ns = [64usize, 100, 128, 256, 1024];
        let report = runner.compare_f32_dot(
            "vec_dot_f32 avx2 vs ggml generic mirror",
            &generic,
            &simd,
            &ns,
            1e-4,
        );
        for r in &report.results {
            eprintln!("  {}", r.detail);
        }
        assert!(
            report.pass,
            "vec_dot_f32 avx2-vs-generic mirror: {:?}",
            report.results
        );
    }

    /// #34 A3 vec_llama: the AVX-512 x16 arm vs the generic mirror
    /// (host-gated: the laptop SKIPS -- PENDING HOST ARM on avx512f
    /// hardware; the bit-exact pin vs the pin's own x16 arm is the
    /// crossval cited by the row).
    #[test]
    fn vec_dot_f32_avx512_vs_generic_mirror() {
        #[cfg(not(target_arch = "x86_64"))]
        {
            eprintln!("SKIP: non-x86 host");
            return;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if !std::arch::is_x86_feature_detected!("avx512f") {
                eprintln!(
                    "SKIP: host lacks avx512f (PENDING HOST ARM -- the laptop-asserts-AVX2-only class)"
                );
                return;
            }
            let runner = DualPipelineRunner::new(1e-4);
            let generic = |x: &[f32], y: &[f32]| -> f32 {
                tempura_kernels::ggml::vec_llama::vec_dot_f32_generic(x, y)
            };
            let simd = |x: &[f32], y: &[f32]| -> f32 {
                tempura_kernels::ggml::vec_llama::vec_dot_f32_avx512(x, y)
            };
            let ns = [64usize, 128, 256, 1024];
            let report = runner.compare_f32_dot(
                "vec_dot_f32_avx512 vs ggml generic mirror",
                &generic,
                &simd,
                &ns,
                1e-4,
            );
            for r in &report.results {
                eprintln!("  {}", r.detail);
            }
            assert!(
                report.pass,
                "vec_dot_f32_avx512-vs-generic mirror: {:?}",
                report.results
            );
        }
    }

    /// #34 A3 vec_llama: the live softmax AVX2 arm (vec_soft_max_f32_
    /// inplace) vs its scalar tail. Both exps are the SAME polynomial
    /// (expf_avx2 / ggml_exp), so per-element values should match to
    /// bits; the class is the sum grouping (f32 lane sums -> f64 vs
    /// sequential f64). Reports both bands.
    #[test]
    fn soft_max_avx2_vs_scalar_class() {
        for n in [8usize, 17, 64, 256, 1024] {
            let x: Vec<f32> = {
                let mut rng = rand::rngs::StdRng::seed_from_u64(0x50F7);
                (0..n).map(|_| -30.0f32 * rng.random::<f32>()).collect()
            };
            let max = 0.0f32; // the post-subtraction domain: scores - max <= 0

            let mut y_vec = x.clone();
            let sum_vec = tempura_kernels::ggml::vec_llama::vec_soft_max_f32_inplace(&mut y_vec, max);

            let mut y_scalar = x.clone();
            let mut sum_scalar = 0.0f64;
            for v in y_scalar.iter_mut() {
                let e = tempura_kernels::portable_math::ggml_exp(*v - max);
                *v = e;
                sum_scalar += e as f64;
            }

            let mut bit_diffs = 0usize;
            let mut worst_el = 0.0f32;
            for i in 0..n {
                if y_vec[i].to_bits() != y_scalar[i].to_bits() {
                    bit_diffs += 1;
                }
                worst_el = worst_el.max((y_vec[i] - y_scalar[i]).abs());
            }
            let sum_band = ((sum_vec - sum_scalar) / sum_scalar).abs() as f32;
            eprintln!(
                "soft_max avx2-vs-scalar n={n}: bit_diffs={bit_diffs}/{n} worst_el={worst_el:.3e} sum_rel={sum_band:.3e}"
            );
            assert!(
                worst_el <= 1e-4,
                "soft_max n={n}: per-element abs {worst_el:.3e} exceeds the 1e-4 band"
            );
            assert!(
                sum_band <= 1e-4,
                "soft_max n={n}: sum rel {sum_band:.3e} exceeds the 1e-4 band"
            );
        }
    }

    /// #34 A3 vec_llama: the live silu AVX2 arm (vec_silu_gate_inplace /
    /// vec_swiglu_f32 share silu_avx2) vs the scalar silu_f32 tail. The
    /// class is the exp approximation (expf_avx2 polynomial vs libm
    /// expf). Hybrid grading: relative where |silu| is meaningful,
    /// absolute floor near the zero crossing.
    #[test]
    fn silu_avx2_vs_scalar_class() {
        for n in [8usize, 17, 64, 256, 4096] {
            let x: Vec<f32> = {
                let mut rng = rand::rngs::StdRng::seed_from_u64(0x511u64);
                (0..n).map(|_| rng.random::<f32>() * 24.0 - 12.0).collect()
            };
            let g: Vec<f32> = {
                let mut rng = rand::rngs::StdRng::seed_from_u64(0x512u64);
                (0..n).map(|_| rng.random::<f32>() * 2.0 - 1.0).collect()
            };

            // vec_swiglu_f32: y = silu(x) * g (the fused.rs live form).
            let mut y_vec = vec![0.0f32; n];
            tempura_kernels::ggml::vec_llama::vec_swiglu_f32(&mut y_vec, &x, &g);
            // vec_silu_gate_inplace: x = silu(x) * g (the model.rs/tp.rs live form).
            let mut x_gate = x.clone();
            tempura_kernels::ggml::vec_llama::vec_silu_gate_inplace(&mut x_gate, &g);

            let silu = tempura_kernels::ggml::vec_llama::silu_f32;
            let mut worst_rel = 0.0f32;
            let mut worst_abs = 0.0f32;
            for i in 0..n {
                let expected = silu(x[i]) * g[i];
                for got in [y_vec[i], x_gate[i]] {
                    let diff = (got - expected).abs();
                    worst_abs = worst_abs.max(diff);
                    if expected.abs() > 1e-3 {
                        worst_rel = worst_rel.max(diff / expected.abs());
                    }
                }
            }
            eprintln!(
                "silu avx2-vs-scalar n={n}: worst_rel={worst_rel:.3e} worst_abs={worst_abs:.3e}"
            );
            assert!(
                worst_rel <= 1e-4 && worst_abs <= 1e-4,
                "silu n={n}: rel={worst_rel:.3e} abs={worst_abs:.3e} exceeds the 1e-4 band"
            );
        }
    }

    /// Registry of all MatMulQ implementors with formal dual-channel verification.
    ///
    /// When adding a new optimized kernel, add its VerifiedEquivalent impl to
    /// kernels/src/quantized.rs and a row to this table. A missing impl will
    /// surface here at review time -- this test is the checklist.
    ///
    /// GPU-row contract (#34 A1): the Cuda* kernels are cfg-gated in
    /// tempura-kernels (feature `cuda`; the Cuda* names alias the cutile
    /// types), so their rows live in the `#[cfg(feature = "cutile")]`
    /// extension below. The plain suite compiles that block out and prints
    /// the pre-GPU length; `cargo test --features cutile` (the fishtank
    /// leg) checks the rows. A new Cuda* impl without a row there is the
    /// same review-time miss as a CPU one; a row whose impl disappears
    /// fails the cutile compile; a drifted bound/proof/tier fails the
    /// loop asserts below.
    #[test]
    fn verified_equivalent_registry() {
        use tempura_kernels::quantized::{CpuMatMulQ4K, CpuMatMulQ4KOpt};
        use tempura_kernels::rmsnorm::{CpuRMSNorm, CpuRMSNormDet, CpuRMSNormGgml};
        use tempura_kernels::attention::{CpuAttention, CpuAttentionF16, CpuAttentionGgml, CpuFlashAttention};
        use tempura_kernels::ggml::dequantize::{GgmlRefDequant, ScalarDequantRegistry};
        use tempura_kernels::ggml::quantize::{GgmlRefQuantize, ScalarQuantizeRegistry};
        use tempura_kernels::ggml::vec_dot::{GgmlGenericVecDot, ScalarVecDotRegistry};
        use tempura_kernels::VerifiedEquivalent;

        struct Row {
            kernel: &'static str,
            reference: &'static str,
            error_bound: f64,
            proof: &'static str,
            tier: &'static str,
        }

        let mut rows = vec![
            Row {
                kernel: "CpuMatMulQ4KOpt",
                reference: "CpuMatMulQ4K",
                error_bound: <CpuMatMulQ4KOpt as VerifiedEquivalent<CpuMatMulQ4K>>::max_relative_error(),
                proof: <CpuMatMulQ4KOpt as VerifiedEquivalent<CpuMatMulQ4K>>::proof_name(),
                tier: "proven",
            },
            Row {
                kernel: "CpuRMSNormGgml",
                reference: "CpuRMSNorm",
                error_bound: <CpuRMSNormGgml as VerifiedEquivalent<CpuRMSNorm>>::max_relative_error(),
                proof: <CpuRMSNormGgml as VerifiedEquivalent<CpuRMSNorm>>::proof_name(),
                tier: "tested",
            },
            Row {
                kernel: "CpuRMSNormDet",
                reference: "CpuRMSNorm",
                error_bound: <CpuRMSNormDet as VerifiedEquivalent<CpuRMSNorm>>::max_relative_error(),
                proof: <CpuRMSNormDet as VerifiedEquivalent<CpuRMSNorm>>::proof_name(),
                tier: "tested",
            },
            Row {
                kernel: "CpuFlashAttention",
                reference: "CpuAttention",
                error_bound: <CpuFlashAttention as VerifiedEquivalent<CpuAttention>>::max_relative_error(),
                proof: <CpuFlashAttention as VerifiedEquivalent<CpuAttention>>::proof_name(),
                tier: "tested",
            },
            // SCAFFOLD SIMD R1-②③: the armed prefill twin -- BANDED
            // (never 0.0: the SIMD arms are a reassociation class).
            Row {
                kernel: "CpuAttentionPrefillTwin",
                reference: "CpuAttention",
                error_bound: <tempura_kernels::attention::CpuAttentionPrefillTwin as VerifiedEquivalent<CpuAttention>>::max_relative_error(),
                proof: <tempura_kernels::attention::CpuAttentionPrefillTwin as VerifiedEquivalent<CpuAttention>>::proof_name(),
                tier: "tested",
            },
            Row {
                kernel: "CpuAttentionF16",
                reference: "CpuAttention",
                error_bound: <CpuAttentionF16 as VerifiedEquivalent<CpuAttention>>::max_relative_error(),
                proof: <CpuAttentionF16 as VerifiedEquivalent<CpuAttention>>::proof_name(),
                tier: "tested",
            },
            Row {
                kernel: "CpuAttentionGgml",
                reference: "CpuAttention",
                error_bound: <CpuAttentionGgml as VerifiedEquivalent<CpuAttention>>::max_relative_error(),
                proof: <CpuAttentionGgml as VerifiedEquivalent<CpuAttention>>::proof_name(),
                tier: "tested",
            },
            Row {
                kernel: "CpuPagedAttention",
                reference: "CpuAttention",
                error_bound: <tempura_kernels::attention::CpuPagedAttention as VerifiedEquivalent<CpuAttention>>::max_relative_error(),
                proof: <tempura_kernels::attention::CpuPagedAttention as VerifiedEquivalent<CpuAttention>>::proof_name(),
                tier: "proven",
            },
            // SCAFFOLD SIMD R2: the rope VALUE-CLASS row -- roles
            // inverted vs the usual direction: the theta-progression
            // arm is pinned BIT-EXACT vs ggml's own rope_cache_init
            // (the C-transcription oracle), so this band documents how
            // far the historical powf class sits from upstream's own
            // values. BANDED, never 0.0 (the classes differ in bits:
            // 157/512 at the oracle positions).
            Row {
                kernel: "CpuRoPETheta",
                reference: "CpuRoPEPowf",
                error_bound: <tempura_kernels::rope::CpuRoPETheta as VerifiedEquivalent<tempura_kernels::rope::CpuRoPEPowf>>::max_relative_error(),
                proof: <tempura_kernels::rope::CpuRoPETheta as VerifiedEquivalent<tempura_kernels::rope::CpuRoPEPowf>>::proof_name(),
                tier: "tested",
            },
            // The first QUANTIZED bit-exact row (the CpuPagedAttention 0.0
            // pattern applied to a quantized kernel): the scalar registry
            // vec_dot is measured ulps=0 vs ggml's own scalar generic
            // kernels on every C-vector for the seven covered formats
            // (single-block + multi-block). The 0.0 bound cites that
            // crossval evidence for the deterministic arithmetic, not a
            // numerical tolerance; the claim is scoped to COVERED and does
            // NOT extend to the SIMD fast paths (reassociation class).
            Row {
                kernel: "ScalarVecDotRegistry",
                reference: "GgmlGenericVecDot",
                error_bound: <ScalarVecDotRegistry as VerifiedEquivalent<GgmlGenericVecDot>>::max_relative_error(),
                proof: <ScalarVecDotRegistry as VerifiedEquivalent<GgmlGenericVecDot>>::proof_name(),
                tier: "tested",
            },
            // The QUANTIZE-path twin of the row above (wave-1 step 1): the
            // scalar q8 row quantizers are byte-exact vs ggml's own
            // quantize_row_q8_{0,1,K}_ref on every C-vector (the
            // *_scalar_byte_exact crossval tests, fail-closed on one byte).
            // The 0.0 bound cites that byte-exactness evidence; the AVX2
            // quantize fast paths are a byte tie-break class (pinned by
            // constructed counterexamples in kernels) and are NOT covered.
            Row {
                kernel: "ScalarQuantizeRegistry",
                reference: "GgmlRefQuantize",
                error_bound: <ScalarQuantizeRegistry as VerifiedEquivalent<GgmlRefQuantize>>::max_relative_error(),
                proof: <ScalarQuantizeRegistry as VerifiedEquivalent<GgmlRefQuantize>>::proof_name(),
                tier: "tested",
            },
            // The DEQUANT-path twin of the rows above (wave-1 step 2): the
            // scalar dequantize_row_* set is bit-exact vs ggml's own scalar
            // dequantize kernels on every C-vector for the eight covered
            // formats (the ggml_crossval_*_dequantize tests, fail-closed on
            // one differing BIT; the phase-0 Q2_K/Q3_K fixes were gated in
            // at 256/256, and IQ4_XS/IQ4_NL measured 256/256 too -- the old
            // 1e-4 tolerance gates were measuring zero). Single-class claim:
            // no SIMD dequant arm exists on any shipping path, tempura or
            // ggml, so no counterexample pinning is needed.
            Row {
                kernel: "ScalarDequantRegistry",
                reference: "GgmlRefDequant",
                error_bound: <ScalarDequantRegistry as VerifiedEquivalent<GgmlRefDequant>>::max_relative_error(),
                proof: <ScalarDequantRegistry as VerifiedEquivalent<GgmlRefDequant>>::proof_name(),
                tier: "tested",
            },
        ];

        // The first SIMD TIER-B rows (wave-1 step 5): the live Q4_0/Q8_0
        // AVX2 dots vs the scalar registry arm. NOT 0.0 -- the class is f32
        // lane-accumulation reassociation (identical exact-integer madd on
        // both sides), PINNED bitwise by constructed counterexamples in
        // kernels (avx2_q4_0/q8_0_lane_reassociation_counterexample:
        // scalar 1.0 vs AVX2 0.0 on identical input bits -- so the bound
        // below is a measured REGRESSION band on representative data, not
        // a worst-case tolerance). Scoped to the arm REACHABLE on the
        // build host (compile-time cfg in the dispatch wrappers; runtime
        // detection in mut_mat::vec_dot_best): the avx512/vnni variants
        // are cfg-gated out on hosts without them and need their own
        // measurement when a host reaches them.
        #[cfg(target_arch = "x86_64")]
        rows.extend(vec![
            Row {
                kernel: "Avx2VecDotQ4_0Q8_0",
                reference: "ScalarVecDotRegistry",
                error_bound: <tempura_kernels::ggml::vec_dot_avx2::Avx2VecDotQ4_0Q8_0 as VerifiedEquivalent<ScalarVecDotRegistry>>::max_relative_error(),
                proof: <tempura_kernels::ggml::vec_dot_avx2::Avx2VecDotQ4_0Q8_0 as VerifiedEquivalent<ScalarVecDotRegistry>>::proof_name(),
                tier: "tested",
            },
            Row {
                kernel: "Avx2VecDotQ8_0Q8_0",
                reference: "ScalarVecDotRegistry",
                error_bound: <tempura_kernels::ggml::vec_dot_avx2::Avx2VecDotQ8_0Q8_0 as VerifiedEquivalent<ScalarVecDotRegistry>>::max_relative_error(),
                proof: <tempura_kernels::ggml::vec_dot_avx2::Avx2VecDotQ8_0Q8_0 as VerifiedEquivalent<ScalarVecDotRegistry>>::proof_name(),
                tier: "tested",
            },
            // Wave-1 step 6: the Q5_K live AVX2 arm (the decode-graph
            // kernel_table TY_Q5K slot -> quantized::q5k_preq_range_q8k ->
            // quants_llama::ggml_vec_dot_q5_k_q8_k). Two grouping classes
            // vs the scalar twin, both PINNED bitwise by constructed
            // counterexamples in kernels (lane-fmadd reassociation of the
            // main term: scalar 1.0 vs avx2 0.0; the mins term's separate
            // accumulator: scalar 33554432 vs avx2 33554430) -- the bound
            // is a measured REGRESSION band on representative data, not a
            // worst-case tolerance. TEMPURA_NO_AVX2_Q5K=1 bisects the
            // table slot to the scalar twin (wiring gated by a
            // child-process test in kernels).
            Row {
                kernel: "Avx2VecDotQ5_KQ8_K",
                reference: "ScalarVecDotRegistry",
                error_bound: <tempura_kernels::ggml::quants_llama::Avx2VecDotQ5_KQ8_K as VerifiedEquivalent<ScalarVecDotRegistry>>::max_relative_error(),
                proof: <tempura_kernels::ggml::quants_llama::Avx2VecDotQ5_KQ8_K as VerifiedEquivalent<ScalarVecDotRegistry>>::proof_name(),
                tier: "tested",
            },
            // IQ-1 (2026-12-10, the tiled wave): the AVX2 sign-trick
            // tiled driver vs its scalar-tiled reference. The integer
            // slab content is IDENTICAL for ALL inputs (the flagship
            // Verus proofs iq4xs_group_dot_equal_generic +
            // iq4xs_slab_sums_equal_generic -- exact-i32 per-subblock
            // equality); only the f32 epilogue folds differ, so the band
            // is a measured reassociation class (gated on the
            // cancellation-aware absum denominator by compare_gemm_iq4xs,
            // measured <= ~3e-7). EXTRA evidence: the AVX2 driver is
            // BIT-EXACT vs llama.cpp's own tiled dst on the C probe
            // (ggml_crossval_iq4xs_tiled_dst -- a 0.000e0 arm), and
            // TEMPURA_NO_TILED_AVX2/NO_TILED_MM bisect wiring is gated by
            // child-process value-signature tests in kernels.
            Row {
                kernel: "TiledAvx2GemmIq4xs",
                reference: "TiledScalarGemmIq4xs",
                error_bound: <tempura_kernels::ggml::tiled::TiledAvx2GemmIq4xs as VerifiedEquivalent<tempura_kernels::ggml::tiled::TiledScalarGemmIq4xs>>::max_relative_error(),
                proof: <tempura_kernels::ggml::tiled::TiledAvx2GemmIq4xs as VerifiedEquivalent<tempura_kernels::ggml::tiled::TiledScalarGemmIq4xs>>::proof_name(),
                tier: "tested",
            },
            // IQ-2b round 2 (2026-12-22): the AVX512VNNI tiled driver vs
            // the AVX2 arm -- BIT-IDENTICAL (0.0, the
            // ScalarVecDotRegistry bit-exact-row pattern): dpbusd's
            // biased dot minus BIAS*bsums is exactly the AVX2 arm's
            // debiased corr (the dpbusd_bias_correction Verus lemma),
            // every partial far from i32 overflow so the accumulation
            // order cannot change the integer, and the f32 epilogue is
            // the same op sequence. Pinned by the fishtank-hosted
            // gemm_iq4xs_vnni_vs_avx2_bitidentical comparator (SKIPs
            // elsewhere) + the kernels unit/child pairs; the
            // TEMPURA_NO_TILED_AVX512 bisect wiring is gated by the
            // counter-delta child (the bit-exact class cannot use a
            // value discriminator).
            Row {
                kernel: "TiledAvx512VnniGemmIq4xs",
                reference: "TiledAvx2GemmIq4xs",
                error_bound: <tempura_kernels::ggml::tiled::TiledAvx512VnniGemmIq4xs as VerifiedEquivalent<tempura_kernels::ggml::tiled::TiledAvx2GemmIq4xs>>::max_relative_error(),
                proof: <tempura_kernels::ggml::tiled::TiledAvx512VnniGemmIq4xs as VerifiedEquivalent<tempura_kernels::ggml::tiled::TiledAvx2GemmIq4xs>>::proof_name(),
                tier: "tested",
            },
            // IQ-3 (2026-12-22): the grid family (iq2_xxs/xs/s,
            // iq3_xxs/s) through the NB-generic arms -- ONE row set for
            // the five formats (the arm kernels are shared; the
            // per-format evidence is the kernels-side band table +
            // the per-geometry microtile bands each row cites). The
            // AVX2-vs-scalar pair is the standing REASSOCIATION class;
            // the VNNI-vs-AVX2 pair is BIT-IDENTICAL at both grid
            // geometries (the round-2 claim extended -- the same
            // one-cvt-per-slab fold, the exact-i32 content proven by
            // the dpbusd_bias_correction Verus lemma at both SUBBLKs).
            // NOTE: the tiled-vs-stock fold-shape row is carried
            // kernels-side (driver_grid_band_table) -- the grid
            // compare_gemm arms are the recorded follow-up (the
            // IQ4_XS comparator's payload builders are
            // format-coupled); the band test's discovery of the
            // registry's iq2_xxs aux8 bug is the evidence that row is
            // non-vacuous.
            Row {
                kernel: "TiledAvx2GemmGrid",
                reference: "TiledScalarGemmGrid",
                error_bound: <tempura_kernels::ggml::tiled::TiledAvx2GemmGrid as VerifiedEquivalent<tempura_kernels::ggml::tiled::TiledScalarGemmGrid>>::max_relative_error(),
                proof: <tempura_kernels::ggml::tiled::TiledAvx2GemmGrid as VerifiedEquivalent<tempura_kernels::ggml::tiled::TiledScalarGemmGrid>>::proof_name(),
                tier: "tested",
            },
            Row {
                kernel: "TiledAvx512VnniGemmGrid",
                reference: "TiledAvx2GemmGrid",
                error_bound: <tempura_kernels::ggml::tiled::TiledAvx512VnniGemmGrid as VerifiedEquivalent<tempura_kernels::ggml::tiled::TiledAvx2GemmGrid>>::max_relative_error(),
                proof: <tempura_kernels::ggml::tiled::TiledAvx512VnniGemmGrid as VerifiedEquivalent<tempura_kernels::ggml::tiled::TiledAvx2GemmGrid>>::proof_name(),
                tier: "tested",
            },
            // IQ-3 close-out (2026-12-23): the PER-FORMAT grid rows -- one
            // vnni-vs-avx2 pair per format at 0.0 (the bit-identity at the
            // format's own SUBBLK geometry), each citing its grid gemm
            // comparator's rel_tol-0.0 arm + the avx2-vs-scalar
            // reassociation leg (the same test, the laptop-runnable
            // evidence). The ScalarVecDotRegistry 0.0 pattern.
            Row {
                kernel: "TiledAvx512VnniGemmIq2Xxs",
                reference: "TiledAvx2GemmIq2Xxs",
                error_bound: <tempura_kernels::ggml::tiled::TiledAvx512VnniGemmIq2Xxs as VerifiedEquivalent<tempura_kernels::ggml::tiled::TiledAvx2GemmIq2Xxs>>::max_relative_error(),
                proof: <tempura_kernels::ggml::tiled::TiledAvx512VnniGemmIq2Xxs as VerifiedEquivalent<tempura_kernels::ggml::tiled::TiledAvx2GemmIq2Xxs>>::proof_name(),
                tier: "tested",
            },
            Row {
                kernel: "TiledAvx512VnniGemmIq2Xs",
                reference: "TiledAvx2GemmIq2Xs",
                error_bound: <tempura_kernels::ggml::tiled::TiledAvx512VnniGemmIq2Xs as VerifiedEquivalent<tempura_kernels::ggml::tiled::TiledAvx2GemmIq2Xs>>::max_relative_error(),
                proof: <tempura_kernels::ggml::tiled::TiledAvx512VnniGemmIq2Xs as VerifiedEquivalent<tempura_kernels::ggml::tiled::TiledAvx2GemmIq2Xs>>::proof_name(),
                tier: "tested",
            },
            Row {
                kernel: "TiledAvx512VnniGemmIq2S",
                reference: "TiledAvx2GemmIq2S",
                error_bound: <tempura_kernels::ggml::tiled::TiledAvx512VnniGemmIq2S as VerifiedEquivalent<tempura_kernels::ggml::tiled::TiledAvx2GemmIq2S>>::max_relative_error(),
                proof: <tempura_kernels::ggml::tiled::TiledAvx512VnniGemmIq2S as VerifiedEquivalent<tempura_kernels::ggml::tiled::TiledAvx2GemmIq2S>>::proof_name(),
                tier: "tested",
            },
            Row {
                kernel: "TiledAvx512VnniGemmIq3Xxs",
                reference: "TiledAvx2GemmIq3Xxs",
                error_bound: <tempura_kernels::ggml::tiled::TiledAvx512VnniGemmIq3Xxs as VerifiedEquivalent<tempura_kernels::ggml::tiled::TiledAvx2GemmIq3Xxs>>::max_relative_error(),
                proof: <tempura_kernels::ggml::tiled::TiledAvx512VnniGemmIq3Xxs as VerifiedEquivalent<tempura_kernels::ggml::tiled::TiledAvx2GemmIq3Xxs>>::proof_name(),
                tier: "tested",
            },
            Row {
                kernel: "TiledAvx512VnniGemmIq3S",
                reference: "TiledAvx2GemmIq3S",
                error_bound: <tempura_kernels::ggml::tiled::TiledAvx512VnniGemmIq3S as VerifiedEquivalent<tempura_kernels::ggml::tiled::TiledAvx2GemmIq3S>>::max_relative_error(),
                proof: <tempura_kernels::ggml::tiled::TiledAvx512VnniGemmIq3S as VerifiedEquivalent<tempura_kernels::ggml::tiled::TiledAvx2GemmIq3S>>::proof_name(),
                tier: "tested",
            },
            // Wave-1 step 7: the Q6_K row-wise family -- THREE reachable
            // x86 bodies, one distinct f32 grouping class each, every one
            // PINNED bitwise by a constructed counterexample in kernels:
            //  - Avx2GgmlVecDotQ6_KQ8_K: the llama.cpp file-by-file
            //    translation (lanes {32m+4k..+3}, the group-pair -32
            //    correction splits lanes 0/2: scalar 1.0 vs avx2 0.0),
            //    live via q6k_prefill_gemm_range + CpuMatMulQ4KOpt m=1
            //    decode (the runtime probe + TEMPURA_NO_AVX2_Q6K bisect
            //    close the latent SIGILL class at both raw call sites);
            //  - Avx2VecDotQ6_KQ8_K: the mixed twin (lanes {16g+2k,+1}),
            //    live via mul_mat::vec_dot_best's runtime-detected arm
            //    (scalar 1.0 vs avx2 0.0);
            //  - VnniVecDotQ6_KQ8_K: the dp-busd body whose f32 chain is
            //    fully SEQUENTIAL -- the INVERSE class (the scalar twin's
            //    own eight lanes), pinned inverted (scalar 0.0 vs vnni
            //    1.0) -- live via the compile-time dispatch (the
            //    kernel_table TY_Q6K slot and Q6kMnTiledJob on every
            //    avx_vnni target-cpu=native build; the pair variant is
            //    bit-identical per output by test).
            // The bounds are measured REGRESSION bands on representative
            // data, not worst-case tolerances. The avx-512 dp-busd arms
            // are outside these rows (no reachable host yet).
            Row {
                kernel: "Avx2GgmlVecDotQ6_KQ8_K",
                reference: "ScalarVecDotRegistry",
                error_bound: <tempura_kernels::ggml::quants_llama::Avx2GgmlVecDotQ6_KQ8_K as VerifiedEquivalent<ScalarVecDotRegistry>>::max_relative_error(),
                proof: <tempura_kernels::ggml::quants_llama::Avx2GgmlVecDotQ6_KQ8_K as VerifiedEquivalent<ScalarVecDotRegistry>>::proof_name(),
                tier: "tested",
            },
            Row {
                kernel: "Avx2VecDotQ6_KQ8_K",
                reference: "ScalarVecDotRegistry",
                error_bound: <tempura_kernels::ggml::vec_dot_avx2::Avx2VecDotQ6_KQ8_K as VerifiedEquivalent<ScalarVecDotRegistry>>::max_relative_error(),
                proof: <tempura_kernels::ggml::vec_dot_avx2::Avx2VecDotQ6_KQ8_K as VerifiedEquivalent<ScalarVecDotRegistry>>::proof_name(),
                tier: "tested",
            },
            #[cfg(any(target_feature = "avxvnni", target_feature = "avx512vnni"))]
            Row {
                kernel: "VnniVecDotQ6_KQ8_K",
                reference: "ScalarVecDotRegistry",
                error_bound: <tempura_kernels::ggml::vec_dot_avx2::VnniVecDotQ6_KQ8_K as VerifiedEquivalent<ScalarVecDotRegistry>>::max_relative_error(),
                proof: <tempura_kernels::ggml::vec_dot_avx2::VnniVecDotQ6_KQ8_K as VerifiedEquivalent<ScalarVecDotRegistry>>::proof_name(),
                tier: "tested",
            },
            // Wave-1 step 8: the Q4_K row-wise family -- the BIGGEST
            // Tier-B surface. THREE reachable x86 bodies carrying TWO
            // shared classes + one sub-class, all PINNED bitwise by
            // constructed counterexamples in kernels:
            //  - Avx2GgmlVecDotQ4_KQ8_K: the llama.cpp file-by-file
            //    translation WITH the literal asm! block (never touched)
            //    -- live via the fused preq jobs, forward_q4k_preq and
            //    the m=1 decode (the runtime probe +
            //    TEMPURA_NO_AVX2_Q4K bisect close the latent SIGILL
            //    class at all FIVE raw call sites);
            //  - Avx2VecDotQ4_KQ8_K: the vec_dot_avx2 twin --
            //    BIT-IDENTICAL to the translation (same lane mapping,
            //    same epilogue -- pinned by an identity test on random
            //    fixtures), live via mul_mat::vec_dot_best's
            //    runtime-detected arm; both share the TWO classes (lane
            //    assignment: scalar 1.0 vs avx2 0.0; separate acc_m
            //    mins: scalar -4.0 vs avx2 -2.0);
            //  - VnniVecDotQ4_KQ8_K: the dp-busd body (the
            //    compile-time dispatch target on avx_vnni builds: the
            //    kernel_table TY_Q4K slot, the Q4kMnBlock/Tiled batch
            //    arms, the q4k_prefill_gemm_range dispatch arms; the
            //    pair + 4x2 siblings are bit-identical per output by
            //    test) -- same MAIN-lane class (vnni 0.0 on the lane
            //    CE), a THIRD mins epilogue grouping (sequential
            //    mins_total + one final subtract), separated from the
            //    twin's 4-lane acc_m by the mins sub-class
            //    counterexample (twin 0.0 vs vnni -4.0 on the same
            //    input).
            // The bounds are measured REGRESSION bands on representative
            // data, not worst-case tolerances. The avx512/avx512_4x4
            // dispatch arms are OUTSIDE these rows (compile-time
            // avx512* feature builds -- unreachable on the development
            // hosts; own admission if an AVX-512 host is wired).
            Row {
                kernel: "Avx2GgmlVecDotQ4_KQ8_K",
                reference: "ScalarVecDotRegistry",
                error_bound: <tempura_kernels::ggml::quants_llama::Avx2GgmlVecDotQ4_KQ8_K as VerifiedEquivalent<ScalarVecDotRegistry>>::max_relative_error(),
                proof: <tempura_kernels::ggml::quants_llama::Avx2GgmlVecDotQ4_KQ8_K as VerifiedEquivalent<ScalarVecDotRegistry>>::proof_name(),
                tier: "tested",
            },
            Row {
                kernel: "Avx2VecDotQ4_KQ8_K",
                reference: "ScalarVecDotRegistry",
                error_bound: <tempura_kernels::ggml::vec_dot_avx2::Avx2VecDotQ4_KQ8_K as VerifiedEquivalent<ScalarVecDotRegistry>>::max_relative_error(),
                proof: <tempura_kernels::ggml::vec_dot_avx2::Avx2VecDotQ4_KQ8_K as VerifiedEquivalent<ScalarVecDotRegistry>>::proof_name(),
                tier: "tested",
            },
            #[cfg(any(target_feature = "avxvnni", target_feature = "avx512vnni"))]
            Row {
                kernel: "VnniVecDotQ4_KQ8_K",
                reference: "ScalarVecDotRegistry",
                error_bound: <tempura_kernels::ggml::vec_dot_avx2::VnniVecDotQ4_KQ8_K as VerifiedEquivalent<ScalarVecDotRegistry>>::max_relative_error(),
                proof: <tempura_kernels::ggml::vec_dot_avx2::VnniVecDotQ4_KQ8_K as VerifiedEquivalent<ScalarVecDotRegistry>>::proof_name(),
                tier: "tested",
            },
            // The IQ decode leg (2026-12-10): the two LUT-format AVX2 dots,
            // live via mul_mat::vec_dot_best's runtime avx2+fma arms
            // (TEMPURA_NO_AVX2_IQ4 bisects); exact integer stage, the f32
            // FOLD is the class -- pinned bitwise by the kernels
            // counterexamples (scalar 1.0 vs avx2 0.0), measured by the
            // kernel-verify ladder, and pinned against ggml's own AVX2
            // fold by the arch-arm C crossval (the mb fixtures witness the
            // class: ggml's generic and arch folds differ there, and the
            // Rust arms reproduce BOTH sides ulps=0).
            #[cfg(target_arch = "x86_64")]
            Row {
                kernel: "Avx2VecDotIQ4NLQ8_0",
                reference: "ScalarVecDotRegistry",
                error_bound: <tempura_kernels::ggml::vec_dot_avx2::Avx2VecDotIQ4NLQ8_0 as VerifiedEquivalent<ScalarVecDotRegistry>>::max_relative_error(),
                proof: <tempura_kernels::ggml::vec_dot_avx2::Avx2VecDotIQ4NLQ8_0 as VerifiedEquivalent<ScalarVecDotRegistry>>::proof_name(),
                tier: "tested",
            },
            #[cfg(target_arch = "x86_64")]
            Row {
                kernel: "Avx2VecDotIQ4XSQ8K",
                reference: "ScalarVecDotRegistry",
                error_bound: <tempura_kernels::ggml::vec_dot_avx2::Avx2VecDotIQ4XSQ8K as VerifiedEquivalent<ScalarVecDotRegistry>>::max_relative_error(),
                proof: <tempura_kernels::ggml::vec_dot_avx2::Avx2VecDotIQ4XSQ8K as VerifiedEquivalent<ScalarVecDotRegistry>>::proof_name(),
                tier: "tested",
            },
            // Wave-2 (2026-12-10f): the TEMPURA-NATIVE preq dot families
            // -- the reference tier is PreqDotScalarRegistry (the scalar
            // twins q4k_dot_q8_scalar / q6k_dot_block / q4k_dot_block; no
            // ggml counterpart exists -- the family predates the
            // translation, so no C-vector crossval row covers the
            // reference itself). NUMERICS:
            //  - the preq-Q8 arms are BIT-IDENTICAL to the scalar twin for
            //    ALL inputs (exact integer stage on every lane grouping +
            //    the identical f32 epilogue expression; pinned bitwise in
            //    kernels on random + adversarial max-magnitude fixtures,
            //    and graded 0.000e0 by the kernel-verify
            //    q4k_dot_q8_family_vs_scalar_preq arm at decode + prefill
            //    scale over the PRODUCTION quantizer's activations). The
            //    1e-4 bounds stay non-zero per the standing SIMD-row
            //    discipline -- the pins carry the stronger claim. The
            //    q4k_preq_range_raw seam's bisect wiring is by
            //    CONSTRUCTION only (bit-identical arms admit no
            //    value-calibrated child); the runtime avxvnni sub-choice
            //    (the wave-2 moved-binary fix) lives inside the same
            //    seam.
            //    HISTORY: this admission's first arm run exposed the
            //    scalar twin's OOB PANIC (qs[j*64+i] off a 128-byte
            //    plane -- added in wave-1 step 8, never exercised by any
            //    gate); fixed the same round, and both rows below cite
            //    the arms that now gate it.
            //  - the q6k f32 arm is a REAL reassociation class (per-
            //    element double rounding + eight-lane FMA tree vs the
            //    sequential sumf), pinned bitwise by the constructed
            //    single-element grid in kernels (24/128 candidates differ
            //    in bits, worst rel 1.135e-7) -- the bound is a measured
            //    REGRESSION band (decode/prefill worst 3.120e-7 at
            //    k=16384), not a worst-case tolerance. The
            //    TEMPURA_NO_AVX2_Q6K bisect now covers the family's
            //    THREE live seams (child-process pairs in kernels).
            Row {
                kernel: "Q4kDotQ8Avx2",
                reference: "PreqDotScalarRegistry",
                error_bound: <tempura_kernels::quantized::Q4kDotQ8Avx2 as VerifiedEquivalent<tempura_kernels::quantized::PreqDotScalarRegistry>>::max_relative_error(),
                proof: <tempura_kernels::quantized::Q4kDotQ8Avx2 as VerifiedEquivalent<tempura_kernels::quantized::PreqDotScalarRegistry>>::proof_name(),
                tier: "tested",
            },
            Row {
                kernel: "Q4kDotQ8Vnni",
                reference: "PreqDotScalarRegistry",
                error_bound: <tempura_kernels::quantized::Q4kDotQ8Vnni as VerifiedEquivalent<tempura_kernels::quantized::PreqDotScalarRegistry>>::max_relative_error(),
                proof: <tempura_kernels::quantized::Q4kDotQ8Vnni as VerifiedEquivalent<tempura_kernels::quantized::PreqDotScalarRegistry>>::proof_name(),
                tier: "tested",
            },
            Row {
                kernel: "Q6kDotBlockAvx2",
                reference: "PreqDotScalarRegistry",
                error_bound: <tempura_kernels::quantized::Q6kDotBlockAvx2 as VerifiedEquivalent<tempura_kernels::quantized::PreqDotScalarRegistry>>::max_relative_error(),
                proof: <tempura_kernels::quantized::Q6kDotBlockAvx2 as VerifiedEquivalent<tempura_kernels::quantized::PreqDotScalarRegistry>>::proof_name(),
                tier: "tested",
            },
            // 2026-12-10i: THE AVX-512 ADMISSION -- the deferred rows the
            // step-7/8 comments below foreshadowed ("own admission if an
            // AVX-512 host is wired"). Rows exist ONLY on compile-time
            // avx512f/bw/vnni/dq builds (the dispatch cfg set); on every
            // other host they compile out and the table prints its
            // pre-2026-12-10i length. Evidence = the fishtank probe
            // measurements consumed as data + the in-kernels
            // avx512-gated pin tests (both executed on avx512 hardware):
            //  - the SINGLE is a DISTINCT fold (parity-split acc0/acc1
            //    over the 2x-unrolled block loop, hsum epilogue; vnni-
            //    class sequential mins), pinned BOTH DIRECTIONS by
            //    constructed counterexamples: CE-1/2 (scalar 1.0, every
            //    other SIMD arm 0.0, avx512 1.0) and CE-3 INVERTED
            //    (scalar/twin/translation/vnni 1.0, avx512 0.0). Honest
            //    bound: canonical kernel-verify pair <= 3.07e-7 at every
            //    k; the 512-trial low-denominator sweep hit 4.83e-4 at
            //    k=16384 (the unbounded-cancellation registry caveat --
            //    the CE pins are the class proof, the band is a
            //    regression band on representative data).
            //  - the 4x4 micro-tile is the VNNI class, BIT-IDENTICAL per
            //    output (0/2048 measured flips; all-16 == vnni asserted
            //    on every CE input) -- a DISTINCT row.
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "avx512vnni",
                target_feature = "avx512dq"
            ))]
            Row {
                kernel: "Avx512VecDotQ4_KQ8_K",
                reference: "ScalarVecDotRegistry",
                error_bound: <tempura_kernels::ggml::vec_dot_avx2::Avx512VecDotQ4_KQ8_K as VerifiedEquivalent<ScalarVecDotRegistry>>::max_relative_error(),
                proof: <tempura_kernels::ggml::vec_dot_avx2::Avx512VecDotQ4_KQ8_K as VerifiedEquivalent<ScalarVecDotRegistry>>::proof_name(),
                tier: "tested",
            },
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "avx512vnni",
                target_feature = "avx512dq"
            ))]
            Row {
                kernel: "Avx512VecDotQ4kQ8k4x4",
                reference: "ScalarVecDotRegistry",
                error_bound: <tempura_kernels::ggml::vec_dot_avx2::Avx512VecDotQ4kQ8k4x4 as VerifiedEquivalent<ScalarVecDotRegistry>>::max_relative_error(),
                proof: <tempura_kernels::ggml::vec_dot_avx2::Avx512VecDotQ4kQ8k4x4 as VerifiedEquivalent<ScalarVecDotRegistry>>::proof_name(),
                tier: "tested",
            },
        ]);

        // [#34-A1:gpu-rows:BEGIN] --------------------------------------------------
        //
        // The GPU (cuda/cutile) rows -- issue #34 class A1: the five Cuda*
        // VerifiedEquivalent impls (kernels/src/{quantized,matmul,rmsnorm,
        // rope,attention}.rs -- all `#[cfg(feature = "cuda")]` type aliases
        // of the cutile kernels) previously carried ZERO rows here. The rows
        // are gated on THIS crate's `cutile` feature, which forwards
        // tempura-kernels' cuda+cutile (see kernel-verify/Cargo.toml -- the
        // cuda forward is what makes these turbofishes resolve at all; the
        // plain suite compiles this block out with zero behavior change).
        // The cutile suite (the fishtank wave-3 leg) is the ONLY run that
        // checks them -- its greenness is UNCLAIMED until that run happens
        // (an unrun harness is a vacuous pass). Checklist property: a new
        // Cuda* impl without a row here surfaces at review time exactly
        // like a CPU one; a row whose impl disappeared fails the cutile
        // compile; a drifted bound/proof/tier fails the loop asserts below
        // or the tier pin after the extend.
        #[cfg(feature = "cutile")]
        rows.extend(vec![
            // CutileQuantizedGemm handles Q4K/Q6K/I2S; the Q4K path
            // dequantizes identically to CpuMatMulQ4K, Q6K/I2S ride
            // activation-quant paths with looser bounds -- the impl's
            // bound is the conservative multi-format ceiling, and the
            // proof cites the dual-pipeline q6k arm (gpu_tests).
            Row {
                kernel: "CudaMatMulQ4K",
                reference: "CpuMatMulQ4K",
                error_bound: <tempura_kernels::quantized::CudaMatMulQ4K as VerifiedEquivalent<tempura_kernels::quantized::CpuMatMulQ4K>>::max_relative_error(),
                proof: <tempura_kernels::quantized::CudaMatMulQ4K as VerifiedEquivalent<tempura_kernels::quantized::CpuMatMulQ4K>>::proof_name(),
                tier: "proven",
            },
            Row {
                kernel: "CudaMatMul",
                reference: "CpuMatMul",
                error_bound: <tempura_kernels::matmul::CudaMatMul as VerifiedEquivalent<tempura_kernels::matmul::CpuMatMul>>::max_relative_error(),
                proof: <tempura_kernels::matmul::CudaMatMul as VerifiedEquivalent<tempura_kernels::matmul::CpuMatMul>>::proof_name(),
                tier: "proven",
            },
            Row {
                kernel: "CudaRMSNorm",
                reference: "CpuRMSNorm",
                error_bound: <tempura_kernels::rmsnorm::CudaRMSNorm as VerifiedEquivalent<tempura_kernels::rmsnorm::CpuRMSNorm>>::max_relative_error(),
                proof: <tempura_kernels::rmsnorm::CudaRMSNorm as VerifiedEquivalent<tempura_kernels::rmsnorm::CpuRMSNorm>>::proof_name(),
                tier: "proven",
            },
            Row {
                kernel: "CudaRoPE",
                reference: "CpuRoPE",
                error_bound: <tempura_kernels::rope::CudaRoPE as VerifiedEquivalent<tempura_kernels::rope::CpuRoPE>>::max_relative_error(),
                proof: <tempura_kernels::rope::CudaRoPE as VerifiedEquivalent<tempura_kernels::rope::CpuRoPE>>::proof_name(),
                tier: "proven",
            },
            // 1% bound: online-softmax flash attention vs the naive
            // reference -- the loosest row in the table but within the
            // loop's 5% assert.
            Row {
                kernel: "CudaAttention",
                reference: "CpuAttention",
                error_bound: <tempura_kernels::attention::CudaAttention as VerifiedEquivalent<tempura_kernels::attention::CpuAttention>>::max_relative_error(),
                proof: <tempura_kernels::attention::CudaAttention as VerifiedEquivalent<tempura_kernels::attention::CpuAttention>>::proof_name(),
                tier: "proven",
            },
        ]);

        // Tier pin for the rows above: all five impls claim Proven
        // (read from their verification_tier()s at wiring time). The
        // hardcoded `tier:` strings must not silently drift from the
        // impls if a future round downgrades one.
        #[cfg(feature = "cutile")]
        assert!(
            <tempura_kernels::quantized::CudaMatMulQ4K as VerifiedEquivalent<tempura_kernels::quantized::CpuMatMulQ4K>>::verification_tier()
                == tempura_kernels::VerificationTier::Proven
                && <tempura_kernels::matmul::CudaMatMul as VerifiedEquivalent<tempura_kernels::matmul::CpuMatMul>>::verification_tier()
                    == tempura_kernels::VerificationTier::Proven
                && <tempura_kernels::rmsnorm::CudaRMSNorm as VerifiedEquivalent<tempura_kernels::rmsnorm::CpuRMSNorm>>::verification_tier()
                    == tempura_kernels::VerificationTier::Proven
                && <tempura_kernels::rope::CudaRoPE as VerifiedEquivalent<tempura_kernels::rope::CpuRoPE>>::verification_tier()
                    == tempura_kernels::VerificationTier::Proven
                && <tempura_kernels::attention::CudaAttention as VerifiedEquivalent<tempura_kernels::attention::CpuAttention>>::verification_tier()
                    == tempura_kernels::VerificationTier::Proven,
            "#34 A1: a Cuda* impl's verification_tier() is no longer Proven -- update its row's tier string"
        );
        // [#34-A1:gpu-rows:END] ----------------------------------------------------
        // #34 A3 kernels-family rows (w2k1, the registry-repair round) --
        // the CPU families that previously carried NO VerifiedEquivalent
        // impl at all. One row per admitted pair; the proof strings cite
        // the dual-pipeline arms above (this file) and the standing
        // in-kernels bit gates / Kani harnesses. Appended as ONE
        // contiguous block per the shared-file protocol (the parallel
        // w2k2 child owns the repack/flash_attn/mul_mat/vec_llama/neon
        // rows); existing rows are never edited.
        rows.extend(vec![
            // sampling.rs: the fused decode-path sampler vs the full-vocab
            // sort path. Token-exact agreement on the same RNG stream
            // (discrete output; the top-k-boundary tie order is
            // unspecified in the REFERENCE itself and pinned separately).
            Row {
                kernel: "CpuSamplerFused",
                reference: "CpuSamplerFull",
                error_bound: <tempura_kernels::sampling::CpuSamplerFused as VerifiedEquivalent<tempura_kernels::sampling::CpuSamplerFull>>::max_relative_error(),
                proof: <tempura_kernels::sampling::CpuSamplerFused as VerifiedEquivalent<tempura_kernels::sampling::CpuSamplerFull>>::proof_name(),
                tier: "tested",
            },
            // sampler_chain.rs: the f32 LogitProcessor chain vs the
            // analytic f64 model of its documented semantics (the E1
            // #38 gate; margin-gated against tie-unspecified configs).
            Row {
                kernel: "SamplerChainF32",
                reference: "AnalyticChainReference",
                error_bound: <tempura_kernels::sampler_chain::SamplerChainF32 as VerifiedEquivalent<tempura_kernels::sampler_chain::AnalyticChainReference>>::max_relative_error(),
                proof: <tempura_kernels::sampler_chain::SamplerChainF32 as VerifiedEquivalent<tempura_kernels::sampler_chain::AnalyticChainReference>>::proof_name(),
                tier: "tested",
            },
            // turboquant.rs: the incremental append quantizer vs the
            // full-batch reference -- bit-identity (same per-group op
            // sequence, same group order).
            Row {
                kernel: "PolarQuantAppend",
                reference: "PolarQuantFull",
                error_bound: <tempura_kernels::turboquant::PolarQuantAppend as VerifiedEquivalent<tempura_kernels::turboquant::PolarQuantFull>>::max_relative_error(),
                proof: <tempura_kernels::turboquant::PolarQuantAppend as VerifiedEquivalent<tempura_kernels::turboquant::PolarQuantFull>>::proof_name(),
                tier: "tested",
            },
            // mxfp4.rs: the padding-mask contract of the tiled activation
            // quantizer -- poisoned vs clean padding, byte-identity. (The
            // family's GPU-vs-CPU axis is a PENDING ARM: cutile/sm_120a,
            // no impl exists -- see the marker block in kernels/src/
            // mxfp4.rs.)
            Row {
                kernel: "Mxfp4TiledQuantMasked",
                reference: "Mxfp4TiledQuantClean",
                error_bound: <tempura_kernels::mxfp4::Mxfp4TiledQuantMasked as VerifiedEquivalent<tempura_kernels::mxfp4::Mxfp4TiledQuantClean>>::max_relative_error(),
                proof: <tempura_kernels::mxfp4::Mxfp4TiledQuantMasked as VerifiedEquivalent<tempura_kernels::mxfp4::Mxfp4TiledQuantClean>>::proof_name(),
                tier: "tested",
            },
            // allreduce.rs: the ring bridge vs the order-faithful
            // tp-ring reference -- bit-exact (the reduction order IS the
            // spec), pinned by the in-kernels world/shape/seg sweeps.
            Row {
                kernel: "RingAllReduceMemWire",
                reference: "RingReference",
                error_bound: <tempura_kernels::allreduce::RingAllReduceMemWire as VerifiedEquivalent<tempura_kernels::allreduce::RingReference>>::max_relative_error(),
                proof: <tempura_kernels::allreduce::RingAllReduceMemWire as VerifiedEquivalent<tempura_kernels::allreduce::RingReference>>::proof_name(),
                tier: "tested",
            },
            // matmul.rs (CPU side): the transposed-B layout arm vs the
            // canonical row-major arm -- a gemm-crate packing
            // REASSOCIATION class, banded cancellation-aware.
            Row {
                kernel: "CpuMatMulBt",
                reference: "CpuMatMul",
                error_bound: <tempura_kernels::matmul::CpuMatMulBt as VerifiedEquivalent<tempura_kernels::matmul::CpuMatMul>>::max_relative_error(),
                proof: <tempura_kernels::matmul::CpuMatMulBt as VerifiedEquivalent<tempura_kernels::matmul::CpuMatMul>>::proof_name(),
                tier: "tested",
            },
        ]);

        // #34 A3 x86_64-only rows (w2k1): the AVX2-armed families. On
        // other arches these compile out and the table prints its
        // arch-independent length.
        #[cfg(target_arch = "x86_64")]
        rows.extend(vec![
            // fused.rs: the one-pass q8snap fusions vs their sequential
            // compositions -- bit-identity (same f64 sum, same
            // double-rounded mean, same per-element expression tree).
            Row {
                kernel: "FusedRmsNormQ8Snap",
                reference: "UnfusedRmsNormQ8Snap",
                error_bound: <tempura_kernels::fused::FusedRmsNormQ8Snap as VerifiedEquivalent<tempura_kernels::fused::UnfusedRmsNormQ8Snap>>::max_relative_error(),
                proof: <tempura_kernels::fused::FusedRmsNormQ8Snap as VerifiedEquivalent<tempura_kernels::fused::UnfusedRmsNormQ8Snap>>::proof_name(),
                tier: "tested",
            },
            Row {
                kernel: "FusedResidualRmsNormQ8Snap",
                reference: "UnfusedResidualRmsNormQ8Snap",
                error_bound: <tempura_kernels::fused::FusedResidualRmsNormQ8Snap as VerifiedEquivalent<tempura_kernels::fused::UnfusedResidualRmsNormQ8Snap>>::max_relative_error(),
                proof: <tempura_kernels::fused::FusedResidualRmsNormQ8Snap as VerifiedEquivalent<tempura_kernels::fused::UnfusedResidualRmsNormQ8Snap>>::proof_name(),
                tier: "tested",
            },
            // fused.rs: the raw AVX2 elementwise arms vs their scalar
            // bodies -- bit-identity (no lane reassociation exists).
            Row {
                kernel: "FusedSqreluMulAvx2",
                reference: "FusedSqreluMulScalar",
                error_bound: <tempura_kernels::fused::FusedSqreluMulAvx2 as VerifiedEquivalent<tempura_kernels::fused::FusedSqreluMulScalar>>::max_relative_error(),
                proof: <tempura_kernels::fused::FusedSqreluMulAvx2 as VerifiedEquivalent<tempura_kernels::fused::FusedSqreluMulScalar>>::proof_name(),
                tier: "tested",
            },
            Row {
                kernel: "ResidualAddAvx2",
                reference: "ResidualAddScalar",
                error_bound: <tempura_kernels::fused::ResidualAddAvx2 as VerifiedEquivalent<tempura_kernels::fused::ResidualAddScalar>>::max_relative_error(),
                proof: <tempura_kernels::fused::ResidualAddAvx2 as VerifiedEquivalent<tempura_kernels::fused::ResidualAddScalar>>::proof_name(),
                tier: "tested",
            },
            // tl2.rs: the AVX2 LUT-GEMM vs the scalar ternary oracle --
            // the integer stage is exact for all inputs (Kani-proven
            // triplet/pair equivalence); the band covers the
            // activation-quantization tie class (half-even vs
            // half-away), measure-zero on representative data. Scoped to
            // the repack contract (k % 128 == 0, two_k a multiple of 32
            // -- every real BitNet dim).
            Row {
                kernel: "Tl2Avx2Lut",
                reference: "Tl2DirectScalar",
                error_bound: <tempura_kernels::tl2::Tl2Avx2Lut as VerifiedEquivalent<tempura_kernels::tl2::Tl2DirectScalar>>::max_relative_error(),
                proof: <tempura_kernels::tl2::Tl2Avx2Lut as VerifiedEquivalent<tempura_kernels::tl2::Tl2DirectScalar>>::proof_name(),
                tier: "tested",
            },
        ]);


        // The first SIMD TIER-B rows (wave-1 step 5): the live Q4_0/Q8_0
        // AVX2 dots vs the scalar registry arm. NOT 0.0 -- the class is f32
        // lane-accumulation reassociation (identical exact-integer madd on
        // both sides), PINNED bitwise by constructed counterexamples in
        // kernels (avx2_q4_0/q8_0_lane_reassociation_counterexample:
        // scalar 1.0 vs AVX2 0.0 on identical input bits -- so the bound
        // below is a measured REGRESSION band on representative data, not
        // a worst-case tolerance). Scoped to the arm REACHABLE on the
        // build host (compile-time cfg in the dispatch wrappers; runtime
        // detection in mut_mat::vec_dot_best): the avx512/vnni variants
        // are cfg-gated out on hosts without them and need their own
        // measurement when a host reaches them.
        #[cfg(target_arch = "x86_64")]
        rows.extend(vec![
            Row {
                kernel: "Avx2VecDotQ4_0Q8_0",
                reference: "ScalarVecDotRegistry",
                error_bound: <tempura_kernels::ggml::vec_dot_avx2::Avx2VecDotQ4_0Q8_0 as VerifiedEquivalent<ScalarVecDotRegistry>>::max_relative_error(),
                proof: <tempura_kernels::ggml::vec_dot_avx2::Avx2VecDotQ4_0Q8_0 as VerifiedEquivalent<ScalarVecDotRegistry>>::proof_name(),
                tier: "tested",
            },
            Row {
                kernel: "Avx2VecDotQ8_0Q8_0",
                reference: "ScalarVecDotRegistry",
                error_bound: <tempura_kernels::ggml::vec_dot_avx2::Avx2VecDotQ8_0Q8_0 as VerifiedEquivalent<ScalarVecDotRegistry>>::max_relative_error(),
                proof: <tempura_kernels::ggml::vec_dot_avx2::Avx2VecDotQ8_0Q8_0 as VerifiedEquivalent<ScalarVecDotRegistry>>::proof_name(),
                tier: "tested",
            },
            // Wave-1 step 6: the Q5_K live AVX2 arm (the decode-graph
            // kernel_table TY_Q5K slot -> quantized::q5k_preq_range_q8k ->
            // quants_llama::ggml_vec_dot_q5_k_q8_k). Two grouping classes
            // vs the scalar twin, both PINNED bitwise by constructed
            // counterexamples in kernels (lane-fmadd reassociation of the
            // main term: scalar 1.0 vs avx2 0.0; the mins term's separate
            // accumulator: scalar 33554432 vs avx2 33554430) -- the bound
            // is a measured REGRESSION band on representative data, not a
            // worst-case tolerance. TEMPURA_NO_AVX2_Q5K=1 bisects the
            // table slot to the scalar twin (wiring gated by a
            // child-process test in kernels).
            Row {
                kernel: "Avx2VecDotQ5_KQ8_K",
                reference: "ScalarVecDotRegistry",
                error_bound: <tempura_kernels::ggml::quants_llama::Avx2VecDotQ5_KQ8_K as VerifiedEquivalent<ScalarVecDotRegistry>>::max_relative_error(),
                proof: <tempura_kernels::ggml::quants_llama::Avx2VecDotQ5_KQ8_K as VerifiedEquivalent<ScalarVecDotRegistry>>::proof_name(),
                tier: "tested",
            },
            // IQ-1 (2026-12-10, the tiled wave): the AVX2 sign-trick
            // tiled driver vs its scalar-tiled reference. The integer
            // slab content is IDENTICAL for ALL inputs (the flagship
            // Verus proofs iq4xs_group_dot_equal_generic +
            // iq4xs_slab_sums_equal_generic -- exact-i32 per-subblock
            // equality); only the f32 epilogue folds differ, so the band
            // is a measured reassociation class (gated on the
            // cancellation-aware absum denominator by compare_gemm_iq4xs,
            // measured <= ~3e-7). EXTRA evidence: the AVX2 driver is
            // BIT-EXACT vs llama.cpp's own tiled dst on the C probe
            // (ggml_crossval_iq4xs_tiled_dst -- a 0.000e0 arm), and
            // TEMPURA_NO_TILED_AVX2/NO_TILED_MM bisect wiring is gated by
            // child-process value-signature tests in kernels.
            Row {
                kernel: "TiledAvx2GemmIq4xs",
                reference: "TiledScalarGemmIq4xs",
                error_bound: <tempura_kernels::ggml::tiled::TiledAvx2GemmIq4xs as VerifiedEquivalent<tempura_kernels::ggml::tiled::TiledScalarGemmIq4xs>>::max_relative_error(),
                proof: <tempura_kernels::ggml::tiled::TiledAvx2GemmIq4xs as VerifiedEquivalent<tempura_kernels::ggml::tiled::TiledScalarGemmIq4xs>>::proof_name(),
                tier: "tested",
            },
            // IQ-2b round 2 (2026-12-22): the AVX512VNNI tiled driver vs
            // the AVX2 arm -- BIT-IDENTICAL (0.0, the
            // ScalarVecDotRegistry bit-exact-row pattern): dpbusd's
            // biased dot minus BIAS*bsums is exactly the AVX2 arm's
            // debiased corr (the dpbusd_bias_correction Verus lemma),
            // every partial far from i32 overflow so the accumulation
            // order cannot change the integer, and the f32 epilogue is
            // the same op sequence. Pinned by the fishtank-hosted
            // gemm_iq4xs_vnni_vs_avx2_bitidentical comparator (SKIPs
            // elsewhere) + the kernels unit/child pairs; the
            // TEMPURA_NO_TILED_AVX512 bisect wiring is gated by the
            // counter-delta child (the bit-exact class cannot use a
            // value discriminator).
            Row {
                kernel: "TiledAvx512VnniGemmIq4xs",
                reference: "TiledAvx2GemmIq4xs",
                error_bound: <tempura_kernels::ggml::tiled::TiledAvx512VnniGemmIq4xs as VerifiedEquivalent<tempura_kernels::ggml::tiled::TiledAvx2GemmIq4xs>>::max_relative_error(),
                proof: <tempura_kernels::ggml::tiled::TiledAvx512VnniGemmIq4xs as VerifiedEquivalent<tempura_kernels::ggml::tiled::TiledAvx2GemmIq4xs>>::proof_name(),
                tier: "tested",
            },
            // IQ-3 (2026-12-22): the grid family (iq2_xxs/xs/s,
            // iq3_xxs/s) through the NB-generic arms -- ONE row set for
            // the five formats (the arm kernels are shared; the
            // per-format evidence is the kernels-side band table +
            // the per-geometry microtile bands each row cites). The
            // AVX2-vs-scalar pair is the standing REASSOCIATION class;
            // the VNNI-vs-AVX2 pair is BIT-IDENTICAL at both grid
            // geometries (the round-2 claim extended -- the same
            // one-cvt-per-slab fold, the exact-i32 content proven by
            // the dpbusd_bias_correction Verus lemma at both SUBBLKs).
            // NOTE: the tiled-vs-stock fold-shape row is carried
            // kernels-side (driver_grid_band_table) -- the grid
            // compare_gemm arms are the recorded follow-up (the
            // IQ4_XS comparator's payload builders are
            // format-coupled); the band test's discovery of the
            // registry's iq2_xxs aux8 bug is the evidence that row is
            // non-vacuous.
            Row {
                kernel: "TiledAvx2GemmGrid",
                reference: "TiledScalarGemmGrid",
                error_bound: <tempura_kernels::ggml::tiled::TiledAvx2GemmGrid as VerifiedEquivalent<tempura_kernels::ggml::tiled::TiledScalarGemmGrid>>::max_relative_error(),
                proof: <tempura_kernels::ggml::tiled::TiledAvx2GemmGrid as VerifiedEquivalent<tempura_kernels::ggml::tiled::TiledScalarGemmGrid>>::proof_name(),
                tier: "tested",
            },
            Row {
                kernel: "TiledAvx512VnniGemmGrid",
                reference: "TiledAvx2GemmGrid",
                error_bound: <tempura_kernels::ggml::tiled::TiledAvx512VnniGemmGrid as VerifiedEquivalent<tempura_kernels::ggml::tiled::TiledAvx2GemmGrid>>::max_relative_error(),
                proof: <tempura_kernels::ggml::tiled::TiledAvx512VnniGemmGrid as VerifiedEquivalent<tempura_kernels::ggml::tiled::TiledAvx2GemmGrid>>::proof_name(),
                tier: "tested",
            },
            // IQ-3 close-out (2026-12-23): the PER-FORMAT grid rows -- one
            // vnni-vs-avx2 pair per format at 0.0 (the bit-identity at the
            // format's own SUBBLK geometry), each citing its grid gemm
            // comparator's rel_tol-0.0 arm + the avx2-vs-scalar
            // reassociation leg (the same test, the laptop-runnable
            // evidence). The ScalarVecDotRegistry 0.0 pattern.
            Row {
                kernel: "TiledAvx512VnniGemmIq2Xxs",
                reference: "TiledAvx2GemmIq2Xxs",
                error_bound: <tempura_kernels::ggml::tiled::TiledAvx512VnniGemmIq2Xxs as VerifiedEquivalent<tempura_kernels::ggml::tiled::TiledAvx2GemmIq2Xxs>>::max_relative_error(),
                proof: <tempura_kernels::ggml::tiled::TiledAvx512VnniGemmIq2Xxs as VerifiedEquivalent<tempura_kernels::ggml::tiled::TiledAvx2GemmIq2Xxs>>::proof_name(),
                tier: "tested",
            },
            Row {
                kernel: "TiledAvx512VnniGemmIq2Xs",
                reference: "TiledAvx2GemmIq2Xs",
                error_bound: <tempura_kernels::ggml::tiled::TiledAvx512VnniGemmIq2Xs as VerifiedEquivalent<tempura_kernels::ggml::tiled::TiledAvx2GemmIq2Xs>>::max_relative_error(),
                proof: <tempura_kernels::ggml::tiled::TiledAvx512VnniGemmIq2Xs as VerifiedEquivalent<tempura_kernels::ggml::tiled::TiledAvx2GemmIq2Xs>>::proof_name(),
                tier: "tested",
            },
            Row {
                kernel: "TiledAvx512VnniGemmIq2S",
                reference: "TiledAvx2GemmIq2S",
                error_bound: <tempura_kernels::ggml::tiled::TiledAvx512VnniGemmIq2S as VerifiedEquivalent<tempura_kernels::ggml::tiled::TiledAvx2GemmIq2S>>::max_relative_error(),
                proof: <tempura_kernels::ggml::tiled::TiledAvx512VnniGemmIq2S as VerifiedEquivalent<tempura_kernels::ggml::tiled::TiledAvx2GemmIq2S>>::proof_name(),
                tier: "tested",
            },
            Row {
                kernel: "TiledAvx512VnniGemmIq3Xxs",
                reference: "TiledAvx2GemmIq3Xxs",
                error_bound: <tempura_kernels::ggml::tiled::TiledAvx512VnniGemmIq3Xxs as VerifiedEquivalent<tempura_kernels::ggml::tiled::TiledAvx2GemmIq3Xxs>>::max_relative_error(),
                proof: <tempura_kernels::ggml::tiled::TiledAvx512VnniGemmIq3Xxs as VerifiedEquivalent<tempura_kernels::ggml::tiled::TiledAvx2GemmIq3Xxs>>::proof_name(),
                tier: "tested",
            },
            Row {
                kernel: "TiledAvx512VnniGemmIq3S",
                reference: "TiledAvx2GemmIq3S",
                error_bound: <tempura_kernels::ggml::tiled::TiledAvx512VnniGemmIq3S as VerifiedEquivalent<tempura_kernels::ggml::tiled::TiledAvx2GemmIq3S>>::max_relative_error(),
                proof: <tempura_kernels::ggml::tiled::TiledAvx512VnniGemmIq3S as VerifiedEquivalent<tempura_kernels::ggml::tiled::TiledAvx2GemmIq3S>>::proof_name(),
                tier: "tested",
            },
            // Wave-1 step 7: the Q6_K row-wise family -- THREE reachable
            // x86 bodies, one distinct f32 grouping class each, every one
            // PINNED bitwise by a constructed counterexample in kernels:
            //  - Avx2GgmlVecDotQ6_KQ8_K: the llama.cpp file-by-file
            //    translation (lanes {32m+4k..+3}, the group-pair -32
            //    correction splits lanes 0/2: scalar 1.0 vs avx2 0.0),
            //    live via q6k_prefill_gemm_range + CpuMatMulQ4KOpt m=1
            //    decode (the runtime probe + TEMPURA_NO_AVX2_Q6K bisect
            //    close the latent SIGILL class at both raw call sites);
            //  - Avx2VecDotQ6_KQ8_K: the mixed twin (lanes {16g+2k,+1}),
            //    live via mul_mat::vec_dot_best's runtime-detected arm
            //    (scalar 1.0 vs avx2 0.0);
            //  - VnniVecDotQ6_KQ8_K: the dp-busd body whose f32 chain is
            //    fully SEQUENTIAL -- the INVERSE class (the scalar twin's
            //    own eight lanes), pinned inverted (scalar 0.0 vs vnni
            //    1.0) -- live via the compile-time dispatch (the
            //    kernel_table TY_Q6K slot and Q6kMnTiledJob on every
            //    avx_vnni target-cpu=native build; the pair variant is
            //    bit-identical per output by test).
            // The bounds are measured REGRESSION bands on representative
            // data, not worst-case tolerances. The avx-512 dp-busd arms
            // are outside these rows (no reachable host yet).
            Row {
                kernel: "Avx2GgmlVecDotQ6_KQ8_K",
                reference: "ScalarVecDotRegistry",
                error_bound: <tempura_kernels::ggml::quants_llama::Avx2GgmlVecDotQ6_KQ8_K as VerifiedEquivalent<ScalarVecDotRegistry>>::max_relative_error(),
                proof: <tempura_kernels::ggml::quants_llama::Avx2GgmlVecDotQ6_KQ8_K as VerifiedEquivalent<ScalarVecDotRegistry>>::proof_name(),
                tier: "tested",
            },
            Row {
                kernel: "Avx2VecDotQ6_KQ8_K",
                reference: "ScalarVecDotRegistry",
                error_bound: <tempura_kernels::ggml::vec_dot_avx2::Avx2VecDotQ6_KQ8_K as VerifiedEquivalent<ScalarVecDotRegistry>>::max_relative_error(),
                proof: <tempura_kernels::ggml::vec_dot_avx2::Avx2VecDotQ6_KQ8_K as VerifiedEquivalent<ScalarVecDotRegistry>>::proof_name(),
                tier: "tested",
            },
            #[cfg(any(target_feature = "avxvnni", target_feature = "avx512vnni"))]
            Row {
                kernel: "VnniVecDotQ6_KQ8_K",
                reference: "ScalarVecDotRegistry",
                error_bound: <tempura_kernels::ggml::vec_dot_avx2::VnniVecDotQ6_KQ8_K as VerifiedEquivalent<ScalarVecDotRegistry>>::max_relative_error(),
                proof: <tempura_kernels::ggml::vec_dot_avx2::VnniVecDotQ6_KQ8_K as VerifiedEquivalent<ScalarVecDotRegistry>>::proof_name(),
                tier: "tested",
            },
            // Wave-1 step 8: the Q4_K row-wise family -- the BIGGEST
            // Tier-B surface. THREE reachable x86 bodies carrying TWO
            // shared classes + one sub-class, all PINNED bitwise by
            // constructed counterexamples in kernels:
            //  - Avx2GgmlVecDotQ4_KQ8_K: the llama.cpp file-by-file
            //    translation WITH the literal asm! block (never touched)
            //    -- live via the fused preq jobs, forward_q4k_preq and
            //    the m=1 decode (the runtime probe +
            //    TEMPURA_NO_AVX2_Q4K bisect close the latent SIGILL
            //    class at all FIVE raw call sites);
            //  - Avx2VecDotQ4_KQ8_K: the vec_dot_avx2 twin --
            //    BIT-IDENTICAL to the translation (same lane mapping,
            //    same epilogue -- pinned by an identity test on random
            //    fixtures), live via mul_mat::vec_dot_best's
            //    runtime-detected arm; both share the TWO classes (lane
            //    assignment: scalar 1.0 vs avx2 0.0; separate acc_m
            //    mins: scalar -4.0 vs avx2 -2.0);
            //  - VnniVecDotQ4_KQ8_K: the dp-busd body (the
            //    compile-time dispatch target on avx_vnni builds: the
            //    kernel_table TY_Q4K slot, the Q4kMnBlock/Tiled batch
            //    arms, the q4k_prefill_gemm_range dispatch arms; the
            //    pair + 4x2 siblings are bit-identical per output by
            //    test) -- same MAIN-lane class (vnni 0.0 on the lane
            //    CE), a THIRD mins epilogue grouping (sequential
            //    mins_total + one final subtract), separated from the
            //    twin's 4-lane acc_m by the mins sub-class
            //    counterexample (twin 0.0 vs vnni -4.0 on the same
            //    input).
            // The bounds are measured REGRESSION bands on representative
            // data, not worst-case tolerances. The avx512/avx512_4x4
            // dispatch arms are OUTSIDE these rows (compile-time
            // avx512* feature builds -- unreachable on the development
            // hosts; own admission if an AVX-512 host is wired).
            Row {
                kernel: "Avx2GgmlVecDotQ4_KQ8_K",
                reference: "ScalarVecDotRegistry",
                error_bound: <tempura_kernels::ggml::quants_llama::Avx2GgmlVecDotQ4_KQ8_K as VerifiedEquivalent<ScalarVecDotRegistry>>::max_relative_error(),
                proof: <tempura_kernels::ggml::quants_llama::Avx2GgmlVecDotQ4_KQ8_K as VerifiedEquivalent<ScalarVecDotRegistry>>::proof_name(),
                tier: "tested",
            },
            Row {
                kernel: "Avx2VecDotQ4_KQ8_K",
                reference: "ScalarVecDotRegistry",
                error_bound: <tempura_kernels::ggml::vec_dot_avx2::Avx2VecDotQ4_KQ8_K as VerifiedEquivalent<ScalarVecDotRegistry>>::max_relative_error(),
                proof: <tempura_kernels::ggml::vec_dot_avx2::Avx2VecDotQ4_KQ8_K as VerifiedEquivalent<ScalarVecDotRegistry>>::proof_name(),
                tier: "tested",
            },
            #[cfg(any(target_feature = "avxvnni", target_feature = "avx512vnni"))]
            Row {
                kernel: "VnniVecDotQ4_KQ8_K",
                reference: "ScalarVecDotRegistry",
                error_bound: <tempura_kernels::ggml::vec_dot_avx2::VnniVecDotQ4_KQ8_K as VerifiedEquivalent<ScalarVecDotRegistry>>::max_relative_error(),
                proof: <tempura_kernels::ggml::vec_dot_avx2::VnniVecDotQ4_KQ8_K as VerifiedEquivalent<ScalarVecDotRegistry>>::proof_name(),
                tier: "tested",
            },
            // The IQ decode leg (2026-12-10): the two LUT-format AVX2 dots,
            // live via mul_mat::vec_dot_best's runtime avx2+fma arms
            // (TEMPURA_NO_AVX2_IQ4 bisects); exact integer stage, the f32
            // FOLD is the class -- pinned bitwise by the kernels
            // counterexamples (scalar 1.0 vs avx2 0.0), measured by the
            // kernel-verify ladder, and pinned against ggml's own AVX2
            // fold by the arch-arm C crossval (the mb fixtures witness the
            // class: ggml's generic and arch folds differ there, and the
            // Rust arms reproduce BOTH sides ulps=0).
            #[cfg(target_arch = "x86_64")]
            Row {
                kernel: "Avx2VecDotIQ4NLQ8_0",
                reference: "ScalarVecDotRegistry",
                error_bound: <tempura_kernels::ggml::vec_dot_avx2::Avx2VecDotIQ4NLQ8_0 as VerifiedEquivalent<ScalarVecDotRegistry>>::max_relative_error(),
                proof: <tempura_kernels::ggml::vec_dot_avx2::Avx2VecDotIQ4NLQ8_0 as VerifiedEquivalent<ScalarVecDotRegistry>>::proof_name(),
                tier: "tested",
            },
            #[cfg(target_arch = "x86_64")]
            Row {
                kernel: "Avx2VecDotIQ4XSQ8K",
                reference: "ScalarVecDotRegistry",
                error_bound: <tempura_kernels::ggml::vec_dot_avx2::Avx2VecDotIQ4XSQ8K as VerifiedEquivalent<ScalarVecDotRegistry>>::max_relative_error(),
                proof: <tempura_kernels::ggml::vec_dot_avx2::Avx2VecDotIQ4XSQ8K as VerifiedEquivalent<ScalarVecDotRegistry>>::proof_name(),
                tier: "tested",
            },
            // Wave-2 (2026-12-10f): the TEMPURA-NATIVE preq dot families
            // -- the reference tier is PreqDotScalarRegistry (the scalar
            // twins q4k_dot_q8_scalar / q6k_dot_block / q4k_dot_block; no
            // ggml counterpart exists -- the family predates the
            // translation, so no C-vector crossval row covers the
            // reference itself). NUMERICS:
            //  - the preq-Q8 arms are BIT-IDENTICAL to the scalar twin for
            //    ALL inputs (exact integer stage on every lane grouping +
            //    the identical f32 epilogue expression; pinned bitwise in
            //    kernels on random + adversarial max-magnitude fixtures,
            //    and graded 0.000e0 by the kernel-verify
            //    q4k_dot_q8_family_vs_scalar_preq arm at decode + prefill
            //    scale over the PRODUCTION quantizer's activations). The
            //    1e-4 bounds stay non-zero per the standing SIMD-row
            //    discipline -- the pins carry the stronger claim. The
            //    q4k_preq_range_raw seam's bisect wiring is by
            //    CONSTRUCTION only (bit-identical arms admit no
            //    value-calibrated child); the runtime avxvnni sub-choice
            //    (the wave-2 moved-binary fix) lives inside the same
            //    seam.
            //    HISTORY: this admission's first arm run exposed the
            //    scalar twin's OOB PANIC (qs[j*64+i] off a 128-byte
            //    plane -- added in wave-1 step 8, never exercised by any
            //    gate); fixed the same round, and both rows below cite
            //    the arms that now gate it.
            //  - the q6k f32 arm is a REAL reassociation class (per-
            //    element double rounding + eight-lane FMA tree vs the
            //    sequential sumf), pinned bitwise by the constructed
            //    single-element grid in kernels (24/128 candidates differ
            //    in bits, worst rel 1.135e-7) -- the bound is a measured
            //    REGRESSION band (decode/prefill worst 3.120e-7 at
            //    k=16384), not a worst-case tolerance. The
            //    TEMPURA_NO_AVX2_Q6K bisect now covers the family's
            //    THREE live seams (child-process pairs in kernels).
            Row {
                kernel: "Q4kDotQ8Avx2",
                reference: "PreqDotScalarRegistry",
                error_bound: <tempura_kernels::quantized::Q4kDotQ8Avx2 as VerifiedEquivalent<tempura_kernels::quantized::PreqDotScalarRegistry>>::max_relative_error(),
                proof: <tempura_kernels::quantized::Q4kDotQ8Avx2 as VerifiedEquivalent<tempura_kernels::quantized::PreqDotScalarRegistry>>::proof_name(),
                tier: "tested",
            },
            Row {
                kernel: "Q4kDotQ8Vnni",
                reference: "PreqDotScalarRegistry",
                error_bound: <tempura_kernels::quantized::Q4kDotQ8Vnni as VerifiedEquivalent<tempura_kernels::quantized::PreqDotScalarRegistry>>::max_relative_error(),
                proof: <tempura_kernels::quantized::Q4kDotQ8Vnni as VerifiedEquivalent<tempura_kernels::quantized::PreqDotScalarRegistry>>::proof_name(),
                tier: "tested",
            },
            Row {
                kernel: "Q6kDotBlockAvx2",
                reference: "PreqDotScalarRegistry",
                error_bound: <tempura_kernels::quantized::Q6kDotBlockAvx2 as VerifiedEquivalent<tempura_kernels::quantized::PreqDotScalarRegistry>>::max_relative_error(),
                proof: <tempura_kernels::quantized::Q6kDotBlockAvx2 as VerifiedEquivalent<tempura_kernels::quantized::PreqDotScalarRegistry>>::proof_name(),
                tier: "tested",
            },
            // 2026-12-10i: THE AVX-512 ADMISSION -- the deferred rows the
            // step-7/8 comments below foreshadowed ("own admission if an
            // AVX-512 host is wired"). Rows exist ONLY on compile-time
            // avx512f/bw/vnni/dq builds (the dispatch cfg set); on every
            // other host they compile out and the table prints its
            // pre-2026-12-10i length. Evidence = the fishtank probe
            // measurements consumed as data + the in-kernels
            // avx512-gated pin tests (both executed on avx512 hardware):
            //  - the SINGLE is a DISTINCT fold (parity-split acc0/acc1
            //    over the 2x-unrolled block loop, hsum epilogue; vnni-
            //    class sequential mins), pinned BOTH DIRECTIONS by
            //    constructed counterexamples: CE-1/2 (scalar 1.0, every
            //    other SIMD arm 0.0, avx512 1.0) and CE-3 INVERTED
            //    (scalar/twin/translation/vnni 1.0, avx512 0.0). Honest
            //    bound: canonical kernel-verify pair <= 3.07e-7 at every
            //    k; the 512-trial low-denominator sweep hit 4.83e-4 at
            //    k=16384 (the unbounded-cancellation registry caveat --
            //    the CE pins are the class proof, the band is a
            //    regression band on representative data).
            //  - the 4x4 micro-tile is the VNNI class, BIT-IDENTICAL per
            //    output (0/2048 measured flips; all-16 == vnni asserted
            //    on every CE input) -- a DISTINCT row.
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "avx512vnni",
                target_feature = "avx512dq"
            ))]
            Row {
                kernel: "Avx512VecDotQ4_KQ8_K",
                reference: "ScalarVecDotRegistry",
                error_bound: <tempura_kernels::ggml::vec_dot_avx2::Avx512VecDotQ4_KQ8_K as VerifiedEquivalent<ScalarVecDotRegistry>>::max_relative_error(),
                proof: <tempura_kernels::ggml::vec_dot_avx2::Avx512VecDotQ4_KQ8_K as VerifiedEquivalent<ScalarVecDotRegistry>>::proof_name(),
                tier: "tested",
            },
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "avx512vnni",
                target_feature = "avx512dq"
            ))]
            Row {
                kernel: "Avx512VecDotQ4kQ8k4x4",
                reference: "ScalarVecDotRegistry",
                error_bound: <tempura_kernels::ggml::vec_dot_avx2::Avx512VecDotQ4kQ8k4x4 as VerifiedEquivalent<ScalarVecDotRegistry>>::max_relative_error(),
                proof: <tempura_kernels::ggml::vec_dot_avx2::Avx512VecDotQ4kQ8k4x4 as VerifiedEquivalent<ScalarVecDotRegistry>>::proof_name(),
                tier: "tested",
            },
        ]);

        // #34 A3 llama-family rows --------------------------------------------
        // ONE contiguous append-only block (the parallel w2k1 child adds
        // other families' rows in its own delimited block; never edit the
        // rows above). The six families this round brought from zero
        // impls into the contract: mul_mat (dispatch vs scalar), repack
        // Q6K (repacked vs strided scalar), repack Q4K/Q4_0 (repacked vs
        // strided scalar, three GEMM bodies), flash_attn_llama (fused f16
        // vs the naive reference), vec_llama SIMD arms (vs their
        // ggml-anchored scalar tails), quants_llama_neon (aarch64 --
        // PENDING AARCH64 ARM, rides issue #7: the module + these rows
        // compile only on aarch64; run evidence pending a GB10 window).
        // All bounds are measured REGRESSION bands (each row's impl doc
        // derives its class), all tiers Tested -- the dual-pipeline
        // comparators in this file are the run evidence, EXCEPT the two
        // recorded pending host arms (avx512vnni GEMM body: needs an
        // avx512 build host; vec_dot_f32_avx512: same class) and the
        // neon rows (need aarch64 hardware).
        rows.extend(vec![
            Row {
                kernel: "MulMatQBest",
                reference: "MulMatQScalar",
                error_bound: <tempura_kernels::ggml::mul_mat::MulMatQBest as VerifiedEquivalent<tempura_kernels::ggml::mul_mat::MulMatQScalar>>::max_relative_error(),
                proof: <tempura_kernels::ggml::mul_mat::MulMatQBest as VerifiedEquivalent<tempura_kernels::ggml::mul_mat::MulMatQScalar>>::proof_name(),
                tier: "tested",
            },
            Row {
                kernel: "GgmlGemvQ6Kx8",
                reference: "ScalarVecDotRegistry",
                error_bound: <tempura_kernels::ggml::repack_llama::GgmlGemvQ6Kx8 as VerifiedEquivalent<tempura_kernels::ggml::vec_dot::ScalarVecDotRegistry>>::max_relative_error(),
                proof: <tempura_kernels::ggml::repack_llama::GgmlGemvQ6Kx8 as VerifiedEquivalent<tempura_kernels::ggml::vec_dot::ScalarVecDotRegistry>>::proof_name(),
                tier: "tested",
            },
            Row {
                kernel: "GgmlGemmQ6Kx8",
                reference: "ScalarVecDotRegistry",
                error_bound: <tempura_kernels::ggml::repack_llama::GgmlGemmQ6Kx8 as VerifiedEquivalent<tempura_kernels::ggml::vec_dot::ScalarVecDotRegistry>>::max_relative_error(),
                proof: <tempura_kernels::ggml::repack_llama::GgmlGemmQ6Kx8 as VerifiedEquivalent<tempura_kernels::ggml::vec_dot::ScalarVecDotRegistry>>::proof_name(),
                tier: "tested",
            },
            #[cfg(target_arch = "x86_64")]
            Row {
                kernel: "GgmlGemmQ4Kx8",
                reference: "ScalarVecDotRegistry",
                error_bound: <tempura_kernels::ggml::repack_llama2::GgmlGemmQ4Kx8 as VerifiedEquivalent<tempura_kernels::ggml::vec_dot::ScalarVecDotRegistry>>::max_relative_error(),
                proof: <tempura_kernels::ggml::repack_llama2::GgmlGemmQ4Kx8 as VerifiedEquivalent<tempura_kernels::ggml::vec_dot::ScalarVecDotRegistry>>::proof_name(),
                tier: "tested",
            },
            #[cfg(target_arch = "x86_64")]
            Row {
                kernel: "GgmlGemmQ4Kx8AvxVnni",
                reference: "ScalarVecDotRegistry",
                error_bound: <tempura_kernels::ggml::repack_llama2::GgmlGemmQ4Kx8AvxVnni as VerifiedEquivalent<tempura_kernels::ggml::vec_dot::ScalarVecDotRegistry>>::max_relative_error(),
                proof: <tempura_kernels::ggml::repack_llama2::GgmlGemmQ4Kx8AvxVnni as VerifiedEquivalent<tempura_kernels::ggml::vec_dot::ScalarVecDotRegistry>>::proof_name(),
                tier: "tested",
            },
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "avx512vnni"
            ))]
            Row {
                kernel: "GgmlGemmQ4Kx8Avx512Vnni",
                reference: "ScalarVecDotRegistry",
                error_bound: <tempura_kernels::ggml::repack_llama2::GgmlGemmQ4Kx8Avx512Vnni as VerifiedEquivalent<tempura_kernels::ggml::vec_dot::ScalarVecDotRegistry>>::max_relative_error(),
                proof: <tempura_kernels::ggml::repack_llama2::GgmlGemmQ4Kx8Avx512Vnni as VerifiedEquivalent<tempura_kernels::ggml::vec_dot::ScalarVecDotRegistry>>::proof_name(),
                tier: "tested",
            },
            #[cfg(target_arch = "x86_64")]
            Row {
                kernel: "GgmlGemvQ4_0x8",
                reference: "ScalarVecDotRegistry",
                error_bound: <tempura_kernels::ggml::repack_llama2::GgmlGemvQ4_0x8 as VerifiedEquivalent<tempura_kernels::ggml::vec_dot::ScalarVecDotRegistry>>::max_relative_error(),
                proof: <tempura_kernels::ggml::repack_llama2::GgmlGemvQ4_0x8 as VerifiedEquivalent<tempura_kernels::ggml::vec_dot::ScalarVecDotRegistry>>::proof_name(),
                tier: "tested",
            },
            Row {
                kernel: "FlashAttnExtF16",
                reference: "CpuAttention",
                error_bound: <tempura_kernels::ggml::flash_attn_llama::FlashAttnExtF16 as VerifiedEquivalent<tempura_kernels::attention::CpuAttention>>::max_relative_error(),
                proof: <tempura_kernels::ggml::flash_attn_llama::FlashAttnExtF16 as VerifiedEquivalent<tempura_kernels::attention::CpuAttention>>::proof_name(),
                tier: "tested",
            },
            #[cfg(target_arch = "x86_64")]
            Row {
                kernel: "VecDotF32Avx2",
                reference: "VecDotF32Generic",
                error_bound: <tempura_kernels::ggml::vec_llama::VecDotF32Avx2 as VerifiedEquivalent<tempura_kernels::ggml::vec_llama::VecDotF32Generic>>::max_relative_error(),
                proof: <tempura_kernels::ggml::vec_llama::VecDotF32Avx2 as VerifiedEquivalent<tempura_kernels::ggml::vec_llama::VecDotF32Generic>>::proof_name(),
                tier: "tested",
            },
            #[cfg(target_arch = "x86_64")]
            Row {
                kernel: "VecDotF32Avx512",
                reference: "VecDotF32Generic",
                error_bound: <tempura_kernels::ggml::vec_llama::VecDotF32Avx512 as VerifiedEquivalent<tempura_kernels::ggml::vec_llama::VecDotF32Generic>>::max_relative_error(),
                proof: <tempura_kernels::ggml::vec_llama::VecDotF32Avx512 as VerifiedEquivalent<tempura_kernels::ggml::vec_llama::VecDotF32Generic>>::proof_name(),
                tier: "tested",
            },
            #[cfg(target_arch = "x86_64")]
            Row {
                kernel: "SoftMaxF32Avx2",
                reference: "SoftMaxF32Scalar",
                error_bound: <tempura_kernels::ggml::vec_llama::SoftMaxF32Avx2 as VerifiedEquivalent<tempura_kernels::ggml::vec_llama::SoftMaxF32Scalar>>::max_relative_error(),
                proof: <tempura_kernels::ggml::vec_llama::SoftMaxF32Avx2 as VerifiedEquivalent<tempura_kernels::ggml::vec_llama::SoftMaxF32Scalar>>::proof_name(),
                tier: "tested",
            },
            #[cfg(target_arch = "x86_64")]
            Row {
                kernel: "SiluF32Avx2",
                reference: "SiluF32Scalar",
                error_bound: <tempura_kernels::ggml::vec_llama::SiluF32Avx2 as VerifiedEquivalent<tempura_kernels::ggml::vec_llama::SiluF32Scalar>>::max_relative_error(),
                proof: <tempura_kernels::ggml::vec_llama::SiluF32Avx2 as VerifiedEquivalent<tempura_kernels::ggml::vec_llama::SiluF32Scalar>>::proof_name(),
                tier: "tested",
            },
            // aarch64 rows (PENDING AARCH64 ARM -- issue #7): the module
            // compiles only on aarch64, so these rows + their run
            // evidence exist only there; on x86 they compile out and the
            // table keeps its x86 length (the standing per-row cfg
            // pattern). The GB10s hold the run.
            #[cfg(target_arch = "aarch64")]
            Row {
                kernel: "NeonVecDotQ4_KQ8_K",
                reference: "ScalarVecDotRegistry",
                error_bound: <tempura_kernels::ggml::quants_llama_neon::NeonVecDotQ4_KQ8_K as VerifiedEquivalent<tempura_kernels::ggml::vec_dot::ScalarVecDotRegistry>>::max_relative_error(),
                proof: <tempura_kernels::ggml::quants_llama_neon::NeonVecDotQ4_KQ8_K as VerifiedEquivalent<tempura_kernels::ggml::vec_dot::ScalarVecDotRegistry>>::proof_name(),
                tier: "tested",
            },
            #[cfg(target_arch = "aarch64")]
            Row {
                kernel: "NeonVecDotQ6_KQ8_K",
                reference: "ScalarVecDotRegistry",
                error_bound: <tempura_kernels::ggml::quants_llama_neon::NeonVecDotQ6_KQ8_K as VerifiedEquivalent<tempura_kernels::ggml::vec_dot::ScalarVecDotRegistry>>::max_relative_error(),
                proof: <tempura_kernels::ggml::quants_llama_neon::NeonVecDotQ6_KQ8_K as VerifiedEquivalent<tempura_kernels::ggml::vec_dot::ScalarVecDotRegistry>>::proof_name(),
                tier: "tested",
            },
            #[cfg(target_arch = "aarch64")]
            Row {
                kernel: "NeonVecDotQ4_0Q8_0",
                reference: "ScalarVecDotRegistry",
                error_bound: <tempura_kernels::ggml::quants_llama_neon::NeonVecDotQ4_0Q8_0 as VerifiedEquivalent<tempura_kernels::ggml::vec_dot::ScalarVecDotRegistry>>::max_relative_error(),
                proof: <tempura_kernels::ggml::quants_llama_neon::NeonVecDotQ4_0Q8_0 as VerifiedEquivalent<tempura_kernels::ggml::vec_dot::ScalarVecDotRegistry>>::proof_name(),
                tier: "tested",
            },
            #[cfg(target_arch = "aarch64")]
            Row {
                kernel: "NeonVecDotQ8_0Q8_0",
                reference: "ScalarVecDotRegistry",
                error_bound: <tempura_kernels::ggml::quants_llama_neon::NeonVecDotQ8_0Q8_0 as VerifiedEquivalent<tempura_kernels::ggml::vec_dot::ScalarVecDotRegistry>>::max_relative_error(),
                proof: <tempura_kernels::ggml::quants_llama_neon::NeonVecDotQ8_0Q8_0 as VerifiedEquivalent<tempura_kernels::ggml::vec_dot::ScalarVecDotRegistry>>::proof_name(),
                tier: "tested",
            },
        ]);

        println!("\n{:<22} {:<16} {:>12} {}", "Kernel", "Reference", "Error bound", "Proof");
        println!("{}", "-".repeat(90));
        for r in &rows {
            println!("{:<22} {:<16} {:>11.4}% {}", r.kernel, r.reference, r.error_bound * 100.0, r.proof);
            assert!(r.error_bound <= 0.05, "{}: error bound {:.4} exceeds 5%", r.kernel, r.error_bound);
            assert!(!r.proof.is_empty(), "{}: proof_name() must not be empty", r.kernel);
            assert!(r.tier == "proven" || r.tier == "tested",
                "{}: verification_tier() must be Proven or Tested, got {}", r.kernel, r.tier);
        }
        println!("{}", "-".repeat(90));
        println!("{} kernel(s) registered with formal equivalence proofs.", rows.len());
    }
}

#[cfg(all(test, feature = "cutile"))]
mod gpu_tests {
    use super::*;
    use tempura_kernels::attention::CpuAttention;
    use tempura_kernels::cutile_flash_attention::CutileFlashAttention;
    use tempura_kernels::cutile_matmul::CutileMatMul;
    use tempura_kernels::cutile_quantized_gemm::CutileQuantizedGemm;
    use tempura_kernels::cutile_rmsnorm::CutileRmsNorm;
    use tempura_kernels::cutile_rope::CutileRoPE;
    use tempura_kernels::matmul::CpuMatMul;
    use tempura_kernels::quantized::CpuMatMulQ4K;
    use tempura_kernels::rmsnorm::CpuRMSNorm;
    use tempura_kernels::rope::CpuRoPE;

    #[test]
    fn rmsnorm_cpu_vs_gpu() {
        let gpu = CutileRmsNorm::new().unwrap();
        let cpu = CpuRMSNorm;
        let runner = DualPipelineRunner::new(1e-3);
        let configs = test_generators::rmsnorm_configs();
        let report = runner.compare_rmsnorm("CpuRMSNorm vs CutileRmsNorm", &cpu, &gpu, &configs);
        for r in &report.results {
            eprintln!("  {}: {}", r.test_name, r.detail);
        }
        assert!(report.pass, "rmsnorm cpu vs gpu failed");
    }

    #[test]
    fn rope_cpu_vs_gpu() {
        let gpu = CutileRoPE::new().unwrap();
        let cpu = CpuRoPE;
        let runner = DualPipelineRunner::new(1e-3);
        let configs = test_generators::rope_configs();
        let report = runner.compare_rope("CpuRoPE vs CutileRoPE", &cpu, &gpu, &configs);
        for r in &report.results {
            eprintln!("  {}: {}", r.test_name, r.detail);
        }
        assert!(report.pass, "rope cpu vs gpu failed");
    }

    #[test]
    fn matmul_cpu_vs_gpu() {
        let gpu = CutileMatMul::new().unwrap();
        let cpu = CpuMatMul;
        let runner = DualPipelineRunner::new(1e-3);
        let configs = test_generators::matmul_configs();
        let report = runner.compare_matmul("CpuMatMul vs CutileMatMul", &cpu, &gpu, &configs);
        for r in &report.results {
            eprintln!("  {}: {}", r.test_name, r.detail);
        }
        assert!(report.pass, "matmul cpu vs gpu failed");
    }

    #[test]
    fn attention_cpu_vs_gpu() {
        let gpu = CutileFlashAttention::new().unwrap();
        let cpu = CpuAttention;
        // Flash attention uses online softmax; naive uses standard -- 1% tolerance
        let runner = DualPipelineRunner::new(1e-2);
        let configs = test_generators::attention_configs();
        let report = runner.compare_attention("CpuAttention vs CutileFlashAttention", &cpu, &gpu, &configs);
        for r in &report.results {
            eprintln!("  {}: max_abs_diff={:.6}", r.test_name, r.max_abs_diff);
        }
        assert!(report.pass, "attention cpu vs gpu failed");
    }

    #[test]
    fn q4k_cpu_vs_gpu() {
        let gpu = CutileQuantizedGemm::new().unwrap();
        let cpu = CpuMatMulQ4K;
        let runner = DualPipelineRunner::new(1e-6);
        let configs = test_generators::q4k_configs();
        let report = runner.compare_q4k("CpuMatMulQ4K vs CutileQuantizedGemm", &cpu, &gpu, &configs, 0.001);
        for r in &report.results {
            eprintln!("  {}: {}", r.test_name, r.detail);
        }
        assert!(report.pass, "q4k cpu vs gpu failed");
    }

    #[test]
    fn q6k_cpu_vs_gpu() {
        let gpu = CutileQuantizedGemm::new().unwrap();
        let cpu = CpuMatMulQ4K;
        let runner = DualPipelineRunner::new(1e-6);
        let configs = test_generators::q6k_configs();
        let report = runner.compare_q6k("CpuMatMulQ4K vs CutileQuantizedGemm (Q6K)", &cpu, &gpu, &configs, 0.001);
        for r in &report.results {
            eprintln!("  {}: {}", r.test_name, r.detail);
        }
        assert!(report.pass, "q6k cpu vs gpu failed");
    }

    #[test]
    fn i2s_cpu_vs_gpu() {
        let gpu = CutileQuantizedGemm::new().unwrap();
        let cpu = CpuMatMulQ4K;
        let runner = DualPipelineRunner::new(1e-6);
        let configs = test_generators::i2s_configs();
        let report = runner.compare_i2s("CpuMatMulQ4K vs CutileQuantizedGemm (I2S)", &cpu, &gpu, &configs, 0.005);
        for r in &report.results {
            eprintln!("  {}: {}", r.test_name, r.detail);
        }
        assert!(report.pass, "i2s cpu vs gpu failed");
    }
}
