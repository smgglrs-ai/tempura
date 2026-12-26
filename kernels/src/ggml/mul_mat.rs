use super::quantize::{quantize_activations, quantized_row_size};
use super::GgmlType;

fn vec_dot_best(n: usize, result: &mut f32, vx: &[u8], vy: &[u8], weight_type: GgmlType) {
    use super::blocks::*;
    use super::vec_dot::cast_blocks;

    #[cfg(target_arch = "x86_64")]
    {
        // TEMPURA_NO_AVX2_DOT=1 bisects the Q4_0/Q8_0 dots to the scalar
        // registry arm (wave-1 step 5) -- the arm the bit-exact crossval
        // claims are made for. OnceLock-cached like the NEON bisect below:
        // vec_dot_best runs PER OUTPUT ROW, and a per-dot env read holds the
        // global environ lock and serializes the whole pool.
        static NO_AVX2_DOT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let no_avx2_dot = *NO_AVX2_DOT.get_or_init(|| {
            std::env::var("TEMPURA_NO_AVX2_DOT")
                .map(|v| v != "0")
                .unwrap_or(false)
        });
        // TEMPURA_NO_AVX2_Q6K=1 bisects the Q6_K dot (wave-1 step 7, the
        // per-family env pattern of steps 5/6) -- ONE knob for the whole
        // Q6_K row-wise surface (this seam, the kernel_table TY_Q6K slot,
        // and the two quants_llama-body seams in quantized.rs).
        static NO_AVX2_Q6K: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let no_avx2_q6k = *NO_AVX2_Q6K.get_or_init(|| {
            std::env::var("TEMPURA_NO_AVX2_Q6K")
                .map(|v| v != "0")
                .unwrap_or(false)
        });
        // TEMPURA_NO_AVX2_IQ4=1 bisects the IQ4_NL/IQ4_XS decode dots to
        // the scalar registry arms (the IQ decode leg of the tiled wave,
        // 2026-12-10 -- docs/iq-tiled-design.md's parallel decode leg; the
        // steps-6/7/8 per-family env pattern). OnceLock for the same
        // reason as the two above: vec_dot_best runs per output row.
        static NO_AVX2_IQ4: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let no_avx2_iq4 = *NO_AVX2_IQ4.get_or_init(|| {
            std::env::var("TEMPURA_NO_AVX2_IQ4")
                .map(|v| v != "0")
                .unwrap_or(false)
        });
        // AVX2 + FMA (benchmarked faster than VNNI for Q4K due to dequant amortization)
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            match weight_type {
                GgmlType::IQ4NL if !no_avx2_iq4 => {
                    let x = cast_blocks::<BlockIQ4NL>(vx, n / 32);
                    let y = cast_blocks::<BlockQ8_0>(vy, n / 32);
                    *result = unsafe { super::vec_dot_avx2::vec_dot_iq4_nl_q8_0_avx2(n, x, y) };
                    return;
                }
                GgmlType::IQ4XS if !no_avx2_iq4 => {
                    let x = cast_blocks::<BlockIQ4XS>(vx, n / 256);
                    let y = cast_blocks::<BlockQ8K>(vy, n / 256);
                    *result = unsafe { super::vec_dot_avx2::vec_dot_iq4_xs_q8_k_avx2(n, x, y) };
                    return;
                }
                GgmlType::Q4_0 if !no_avx2_dot => {
                    let x = cast_blocks::<BlockQ4_0>(vx, n / 32);
                    let y = cast_blocks::<BlockQ8_0>(vy, n / 32);
                    *result = unsafe { super::vec_dot_avx2::vec_dot_q4_0_q8_0_avx2(n, x, y) };
                    return;
                }
                GgmlType::Q8_0 if !no_avx2_dot => {
                    let x = cast_blocks::<BlockQ8_0>(vx, n / 32);
                    let y = cast_blocks::<BlockQ8_0>(vy, n / 32);
                    *result = unsafe { super::vec_dot_avx2::vec_dot_q8_0_q8_0_avx2(n, x, y) };
                    return;
                }
                GgmlType::Q4K => {
                    // TEMPURA_NO_AVX2_Q4K=1 bisects the Q4_K dot to the
                    // scalar registry arm (wave-1 step 8, the per-family
                    // env pattern of steps 5/6/7) -- once-per-process
                    // OnceLock, ~0.3 ns/row cached read (the step-5
                    // measurement: sub-noise next to the detection
                    // guard below it).
                    static NO_AVX2_Q4K: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    let no_avx2_q4k = *NO_AVX2_Q4K.get_or_init(|| {
                        std::env::var("TEMPURA_NO_AVX2_Q4K")
                            .map(|v| v != "0")
                            .unwrap_or(false)
                    });
                    if !no_avx2_q4k {
                        let x = cast_blocks::<BlockQ4K>(vx, n / 256);
                        let y = cast_blocks::<BlockQ8K>(vy, n / 256);
                        *result = unsafe { super::vec_dot_avx2::vec_dot_q4_k_q8_k_avx2(n, x, y) };
                        return;
                    }
                }
                GgmlType::Q6K if !no_avx2_q6k => {
                    let x = cast_blocks::<BlockQ6K>(vx, n / 256);
                    let y = cast_blocks::<BlockQ8K>(vy, n / 256);
                    *result = unsafe { super::vec_dot_avx2::vec_dot_q6_k_q8_k_avx2(n, x, y) };
                    return;
                }
                GgmlType::Q5K => {
                    // TEMPURA_NO_AVX2_Q5K=1 bisects the Q5_K dot to the
                    // scalar registry arm (the IQ-2b round-1 dispatch fix:
                    // the AVX2 body -- quants_llama::ggml_vec_dot_q5_k_q8_k,
                    // the Tier-B decode-graph production arm -- existed but
                    // vec_dot_best never routed to it, so every prefill
                    // Q5_K projection ran scalar: 27% of the 8B IQ4_XS
                    // pp512 composite, the tiled-ON profile's #2 symbol).
                    // The steps-5..8 per-family env pattern, OnceLock for
                    // the per-row call rate.
                    static NO_AVX2_Q5K: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    let no_avx2_q5k = *NO_AVX2_Q5K.get_or_init(|| {
                        std::env::var("TEMPURA_NO_AVX2_Q5K")
                            .map(|v| v != "0")
                            .unwrap_or(false)
                    });
                    if !no_avx2_q5k {
                        let x = cast_blocks::<BlockQ5K>(vx, n / 256);
                        let y = cast_blocks::<BlockQ8K>(vy, n / 256);
                        *result = unsafe { super::quants_llama::ggml_vec_dot_q5_k_q8_k(n, x, y) };
                        return;
                    }
                }
                GgmlType::Q2K => {
                    // the format-coverage audit fix (2026-12-23c): the
                    // AVX2 body existed translated but unwired -- same
                    // class as the Q5K round-1 gap. TEMPURA_NO_AVX2_Q2K
                    // bisects; OnceLock for the per-row call rate.
                    static NO_AVX2_Q2K: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    let no_avx2_q2k = *NO_AVX2_Q2K.get_or_init(|| {
                        std::env::var("TEMPURA_NO_AVX2_Q2K")
                            .map(|v| v != "0")
                            .unwrap_or(false)
                    });
                    if !no_avx2_q2k {
                        let x = cast_blocks::<BlockQ2K>(vx, n / 256);
                        let y = cast_blocks::<BlockQ8K>(vy, n / 256);
                        *result = unsafe { super::quants_llama::ggml_vec_dot_q2_k_q8_k(n, x, y) };
                        return;
                    }
                }
                GgmlType::Q3K => {
                    // the format-coverage audit fix (2026-12-23c):
                    // translated-but-unwired, the Q5K round-1 class.
                    // TEMPURA_NO_AVX2_Q3K bisects.
                    static NO_AVX2_Q3K: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    let no_avx2_q3k = *NO_AVX2_Q3K.get_or_init(|| {
                        std::env::var("TEMPURA_NO_AVX2_Q3K")
                            .map(|v| v != "0")
                            .unwrap_or(false)
                    });
                    if !no_avx2_q3k {
                        let x = cast_blocks::<BlockQ3K>(vx, n / 256);
                        let y = cast_blocks::<BlockQ8K>(vy, n / 256);
                        *result = unsafe { super::quants_llama::ggml_vec_dot_q3_k_q8_k(n, x, y) };
                        return;
                    }
                }
                GgmlType::Q5_0 => {
                    // the format-coverage audit fix (2026-12-23c): the
                    // legacy-quant pair's AVX2 body, translated but
                    // unwired; gemma-3-1b's Q5_0 mix rides this once the
                    // typed path carries it (same commit family).
                    // TEMPURA_NO_AVX2_Q5_0 bisects.
                    static NO_AVX2_Q5_0: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    let no_avx2_q5_0 = *NO_AVX2_Q5_0.get_or_init(|| {
                        std::env::var("TEMPURA_NO_AVX2_Q5_0")
                            .map(|v| v != "0")
                            .unwrap_or(false)
                    });
                    if !no_avx2_q5_0 {
                        let x = cast_blocks::<BlockQ5_0>(vx, n / 32);
                        let y = cast_blocks::<BlockQ8_0>(vy, n / 32);
                        *result = unsafe { super::quants_llama::ggml_vec_dot_q5_0_q8_0(n, x, y) };
                        return;
                    }
                }
                _ => {}
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        // NEON dotprod (2026-12-01 GB10 hunt): the scalar fallback ran the
        // hybrid host-bridge Q2_0 projections at ~600 MB/s -- 109 ms/token
        // of decode. Bit-identical to the scalar reference (exact i32 SDOT
        // sums + the same f32 scaling order); see vec_dot_neon.rs docs.
        // TEMPURA_NO_NEON_DOT=1 bisects to the scalar path. The env read is
        // cached in a OnceLock: vec_dot_best runs PER OUTPUT ROW, and a
        // per-dot std::env::var (global environ lock) serializes the whole
        // par_run pool (measured: 20 threads collapsed to ~1x throughput).
        static NEON_DOT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let use_neon = *NEON_DOT.get_or_init(|| {
            std::arch::is_aarch64_feature_detected!("dotprod")
                && std::env::var("TEMPURA_NO_NEON_DOT").is_err()
        });
        // TEMPURA_NO_NEON_IQ=1 bisects the round-3 registry arms (issue #47:
        // the IQ family + TQ/mxfp4/nvfp4) to the scalar registry -- the
        // TEMPURA_NO_AVX2_IQ4 per-family pattern. OnceLock for the per-row
        // call rate (the same measurement as the NEON_DOT init above).
        static NO_NEON_IQ: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let no_neon_iq = *NO_NEON_IQ.get_or_init(|| {
            std::env::var("TEMPURA_NO_NEON_IQ")
                .map(|v| v != "0")
                .unwrap_or(false)
        });
        if use_neon {
            match weight_type {
                GgmlType::Q2_0 => {
                    let y = cast_blocks::<BlockQ8_0>(vy, n / 32);
                    *result = unsafe { super::vec_dot_neon::vec_dot_q2_0_q8_0_neon(n, vx, y) };
                    return;
                }
                GgmlType::IQ4NL if !no_neon_iq => {
                    let x = cast_blocks::<BlockIQ4NL>(vx, n / 32);
                    let y = cast_blocks::<BlockQ8_0>(vy, n / 32);
                    *result = super::vec_dot_neon_iq::vec_dot_iq4_nl_q8_0_best(n, x, y);
                    return;
                }
                GgmlType::IQ4XS if !no_neon_iq => {
                    let x = cast_blocks::<BlockIQ4XS>(vx, n / 256);
                    let y = cast_blocks::<BlockQ8K>(vy, n / 256);
                    *result = super::vec_dot_neon_iq::vec_dot_iq4_xs_q8_k_best(n, x, y);
                    return;
                }
                GgmlType::IQ2XXS if !no_neon_iq => {
                    let x = cast_blocks::<BlockIQ2XXS>(vx, n / 256);
                    let y = cast_blocks::<BlockQ8K>(vy, n / 256);
                    *result = super::vec_dot_neon_iq::vec_dot_iq2_xxs_q8_k_best(n, x, y);
                    return;
                }
                GgmlType::IQ2XS if !no_neon_iq => {
                    let x = cast_blocks::<BlockIQ2XS>(vx, n / 256);
                    let y = cast_blocks::<BlockQ8K>(vy, n / 256);
                    *result = super::vec_dot_neon_iq::vec_dot_iq2_xs_q8_k_best(n, x, y);
                    return;
                }
                GgmlType::IQ2S if !no_neon_iq => {
                    let x = cast_blocks::<BlockIQ2S>(vx, n / 256);
                    let y = cast_blocks::<BlockQ8K>(vy, n / 256);
                    *result = super::vec_dot_neon_iq::vec_dot_iq2_s_q8_k_best(n, x, y);
                    return;
                }
                GgmlType::IQ3XXS if !no_neon_iq => {
                    let x = cast_blocks::<BlockIQ3XXS>(vx, n / 256);
                    let y = cast_blocks::<BlockQ8K>(vy, n / 256);
                    *result = super::vec_dot_neon_iq::vec_dot_iq3_xxs_q8_k_best(n, x, y);
                    return;
                }
                GgmlType::IQ3S if !no_neon_iq => {
                    let x = cast_blocks::<BlockIQ3S>(vx, n / 256);
                    let y = cast_blocks::<BlockQ8K>(vy, n / 256);
                    *result = super::vec_dot_neon_iq::vec_dot_iq3_s_q8_k_best(n, x, y);
                    return;
                }
                GgmlType::IQ1S if !no_neon_iq => {
                    let x = cast_blocks::<BlockIQ1S>(vx, n / 256);
                    let y = cast_blocks::<BlockQ8K>(vy, n / 256);
                    *result = super::vec_dot_neon_iq::vec_dot_iq1_s_q8_k_best(n, x, y);
                    return;
                }
                GgmlType::IQ1M if !no_neon_iq => {
                    let x = cast_blocks::<BlockIQ1M>(vx, n / 256);
                    let y = cast_blocks::<BlockQ8K>(vy, n / 256);
                    *result = super::vec_dot_neon_iq::vec_dot_iq1_m_q8_k_best(n, x, y);
                    return;
                }
                // The #47 shard-b rows (TQ1_0/TQ2_0 ternary + mxfp4/nvfp4
                // micro-FP): the kernels live in vec_dot_neon_tq.rs behind
                // their own runtime dotprod detection + scalar-generic
                // fallback, so the rows here stay trivial. NOTE: the
                // shard-a IQ rows land at this same anchor on the sibling
                // branch -- the merge interleaves both row groups.
                GgmlType::TQ2_0 if !no_neon_iq => {
                    let x = cast_blocks::<BlockTQ2_0>(vx, n / 256);
                    let y = cast_blocks::<BlockQ8K>(vy, n / 256);
                    *result = super::vec_dot_neon_tq::vec_dot_tq2_0_q8_k(n, x, y);
                    return;
                }
                GgmlType::TQ1_0 if !no_neon_iq => {
                    let x = cast_blocks::<BlockTQ1_0>(vx, n / 256);
                    let y = cast_blocks::<BlockQ8K>(vy, n / 256);
                    *result = super::vec_dot_neon_tq::vec_dot_tq1_0_q8_k(n, x, y);
                    return;
                }
                GgmlType::MXFP4 if !no_neon_iq => {
                    let x = cast_blocks::<BlockMxfp4>(vx, n / 32);
                    let y = cast_blocks::<BlockQ8_0>(vy, n / 32);
                    *result = super::vec_dot_neon_tq::vec_dot_mxfp4_q8_0(n, x, y);
                    return;
                }
                GgmlType::NVFP4 if !no_neon_iq => {
                    let x = cast_blocks::<BlockNvfp4>(vx, n / 64);
                    let y = cast_blocks::<BlockQ8_0>(vy, n / 32);
                    *result = super::vec_dot_neon_tq::vec_dot_nvfp4_q8_0(n, x, y);
                    return;
                }
                _ => {}
            }
        }
    }

    super::vec_dot::vec_dot(n, result, vx, vy, weight_type);
}

/// Registry-driven quantized mat-mul, matching ggml's `ggml_compute_forward_mul_mat` pattern.
///
/// src0 (weights) is quantized with type `src0_type`, stored row-major.
/// src1 (activations) is f32, stored row-major as m rows x k cols.
/// dst is f32, stored row-major as m rows x n cols.
///
/// Each weight row is `k / block_size * type_size` bytes.
/// n = number of weight rows = number of output columns.
///
/// Algorithm:
/// 1. Quantize each src1 row to vec_dot_type (Q8_0 or Q8_K)
/// 2. For each (src1_row, weight_row), call vec_dot -> one output element
pub fn mul_mat_q(
    src0_type: GgmlType,
    src0: &[u8],
    src1: &[f32],
    dst: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) {
    let vdt = src0_type.vec_dot_type();
    let weight_row_bytes = quantized_row_size(k, src0_type);
    let act_row_bytes = quantized_row_size(k, vdt);

    assert_eq!(src0.len(), n * weight_row_bytes, "src0 size mismatch");
    assert_eq!(src1.len(), m * k, "src1 size mismatch");
    assert_eq!(dst.len(), m * n, "dst size mismatch");

    // quantize all activation rows
    let mut act_quantized = vec![0u8; m * act_row_bytes];
    for row in 0..m {
        let src_row = &src1[row * k..(row + 1) * k];
        let dst_row = &mut act_quantized[row * act_row_bytes..(row + 1) * act_row_bytes];
        quantize_activations(src_row, dst_row, vdt);
    }

    // The IQ tiled driver's fall-through seam (IQ-1): engages behind the
    // eligibility gate (IQ4_XS, m >= 8, k % 256 == 0, x86-avx2 +
    // TEMPURA_NO_TILED_MM off); returns false -> the stock per-element
    // path below runs unchanged.
    if super::tiled::mul_mat_q_tiled(src0_type, src0, &act_quantized, dst, m, n, k) {
        return;
    }

    // The aarch64 MMLA 2x2 batching seam (#47 item c — the nrc==2 MATMUL
    // path): on even m and n, the nrc==2 kernels compute a 2x2 output
    // tile per pass (2 weight rows x 2 activation rows, the weights
    // streamed once — the prefill weight-traffic halfer). Q4_0 is the
    // #47 close-out's recorded follow-up (the q4_1 sibling; llama.cpp
    // carries its own `__ARM_FEATURE_MATMUL_INT8` nrc==2 body).
    // TEMPURA_NO_MMLA=1 bisects to the per-dot path below (identical
    // results within the standing reassociation band).
    // Q4K is DEFAULT-OFF (owner ruling 2026-12-26: the q4_K nrc==2 tile
    // measured 0.89x vs the NEON nrc==1 per-dot route — an active
    // pessimization; even m/n Q4K GEMMs fall through to the per-dot
    // path). TEMPURA_Q4K_MMLA_SEAM=1 forces the q4_K tile back on for
    // attribution.
    #[cfg(target_arch = "aarch64")]
    if (src0_type == GgmlType::Q4_0
        || src0_type == GgmlType::Q4_1
        || src0_type == GgmlType::Q4K
        || src0_type == GgmlType::Q6K)
        && (src0_type != GgmlType::Q4K
            || crate::ggml::quants_llama_sve::q4k_mmla_seam_active())
        && m % 2 == 0
        && n % 2 == 0
        && m >= 2
        && crate::ggml::quants_llama_sve::mmla_batching_active()
    {
        let dst_ptr = dst.as_mut_ptr();
        let src0_ptr = src0.as_ptr();
        let act_ptr = act_quantized.as_ptr();
        let tiles = (m / 2) * (n / 2);
        let half_n = n / 2;
        let blocks_per_row = if src0_type == GgmlType::Q4_0 || src0_type == GgmlType::Q4_1 {
            k / 32
        } else {
            k / 256
        };
        crate::inference_pool::par_run(tiles, |start, end| {
            let mut tmp = [0.0f32; 4];
            for t in start..end {
                let r = 2 * (t / half_n);
                let c = 2 * (t % half_n);
                unsafe {
                    if src0_type == GgmlType::Q6K {
                        use super::blocks::{BlockQ6K, BlockQ8K};
                        let x0 = std::slice::from_raw_parts(
                            src0_ptr.add(c * weight_row_bytes) as *const BlockQ6K,
                            blocks_per_row,
                        );
                        let x1 = std::slice::from_raw_parts(
                            src0_ptr.add((c + 1) * weight_row_bytes) as *const BlockQ6K,
                            blocks_per_row,
                        );
                        let y0 = std::slice::from_raw_parts(
                            act_ptr.add(r * act_row_bytes) as *const BlockQ8K,
                            blocks_per_row,
                        );
                        let y1 = std::slice::from_raw_parts(
                            act_ptr.add((r + 1) * act_row_bytes) as *const BlockQ8K,
                            blocks_per_row,
                        );
                        crate::ggml::quants_llama_sve::ggml_vec_dot_q6_k_q8_k_nrc2(
                            k, &mut tmp, x0, x1, y0, y1,
                        );
                    } else if src0_type == GgmlType::Q4K {
                        use super::blocks::{BlockQ4K, BlockQ8K};
                        let x0 = std::slice::from_raw_parts(
                            src0_ptr.add(c * weight_row_bytes) as *const BlockQ4K,
                            blocks_per_row,
                        );
                        let x1 = std::slice::from_raw_parts(
                            src0_ptr.add((c + 1) * weight_row_bytes) as *const BlockQ4K,
                            blocks_per_row,
                        );
                        let y0 = std::slice::from_raw_parts(
                            act_ptr.add(r * act_row_bytes) as *const BlockQ8K,
                            blocks_per_row,
                        );
                        let y1 = std::slice::from_raw_parts(
                            act_ptr.add((r + 1) * act_row_bytes) as *const BlockQ8K,
                            blocks_per_row,
                        );
                        crate::ggml::quants_llama_sve::ggml_vec_dot_q4_k_q8_k_nrc2(
                            k, &mut tmp, x0, x1, y0, y1,
                        );
                    } else if src0_type == GgmlType::Q4_0 {
                        use super::blocks::{BlockQ4_0, BlockQ8_0};
                        let x0 = std::slice::from_raw_parts(
                            src0_ptr.add(c * weight_row_bytes) as *const BlockQ4_0,
                            blocks_per_row,
                        );
                        let x1 = std::slice::from_raw_parts(
                            src0_ptr.add((c + 1) * weight_row_bytes) as *const BlockQ4_0,
                            blocks_per_row,
                        );
                        let y0 = std::slice::from_raw_parts(
                            act_ptr.add(r * act_row_bytes) as *const BlockQ8_0,
                            blocks_per_row,
                        );
                        let y1 = std::slice::from_raw_parts(
                            act_ptr.add((r + 1) * act_row_bytes) as *const BlockQ8_0,
                            blocks_per_row,
                        );
                        crate::ggml::quants_llama_sve::ggml_vec_dot_q4_0_q8_0_nrc2(
                            k, &mut tmp, x0, x1, y0, y1,
                        );
                    } else {
                        use super::blocks::{BlockQ4_1, BlockQ8_1};
                        let x0 = std::slice::from_raw_parts(
                            src0_ptr.add(c * weight_row_bytes) as *const BlockQ4_1,
                            blocks_per_row,
                        );
                        let x1 = std::slice::from_raw_parts(
                            src0_ptr.add((c + 1) * weight_row_bytes) as *const BlockQ4_1,
                            blocks_per_row,
                        );
                        let y0 = std::slice::from_raw_parts(
                            act_ptr.add(r * act_row_bytes) as *const BlockQ8_1,
                            blocks_per_row,
                        );
                        let y1 = std::slice::from_raw_parts(
                            act_ptr.add((r + 1) * act_row_bytes) as *const BlockQ8_1,
                            blocks_per_row,
                        );
                        crate::ggml::quants_llama_sve::ggml_vec_dot_q4_1_q8_1_nrc2(
                            k, &mut tmp, x0, x1, y0, y1,
                        );
                    }
                    // tmp[0..2] = activation row r's pair (cols c, c+1);
                    // tmp[2..4] = row r+1's pair (the kernel lane contract)
                    *dst_ptr.add(r * n + c) = tmp[0];
                    *dst_ptr.add(r * n + c + 1) = tmp[1];
                    *dst_ptr.add((r + 1) * n + c) = tmp[2];
                    *dst_ptr.add((r + 1) * n + c + 1) = tmp[3];
                }
            }
        });
        return;
    }

    // SAFETY (the step-10 structural-unsafe map): the raw pointers below feed
    // par_run's closures, which the pool executes on multiple worker threads
    // and which therefore CANNOT borrow src0/act_quantized/dst directly (a
    // &mut cannot be shared across the Fn's concurrent invocations; par_run's
    // run_raw deliberately bypasses the Sync bound -- changing that would
    // churn the job-dispatch architecture, so the safe-chunked-range form is
    // RECORDED as a wave-2 follow-up: a pool entry handing each range a
    // pre-split dst subslice). Soundness here rests on (1) the three
    // assert_eq!s above: src0.len() == n*weight_row_bytes pins every
    // col*weight_row_bytes offset, act_quantized.len() == m*act_row_bytes
    // pins every row*act_row_bytes offset, dst.len() == m*n pins every write
    // index; (2) par_run's contract: [0, total) is partitioned into disjoint
    // [start, end) ranges, so each output element is written by exactly one
    // range and the &mut derefs never alias across workers.
    let dst_ptr = dst.as_mut_ptr();
    let src0_ptr = src0.as_ptr();
    let act_ptr = act_quantized.as_ptr();
    if m == 1 {
        let act_row = &act_quantized[..act_row_bytes];
        crate::inference_pool::par_run(n, |start, end| {
            for col in start..end {
                let weight_row = unsafe {
                    std::slice::from_raw_parts(
                        src0_ptr.add(col * weight_row_bytes),
                        weight_row_bytes,
                    )
                };
                vec_dot_best(
                    k,
                    unsafe { &mut *dst_ptr.add(col) },
                    weight_row,
                    act_row,
                    src0_type,
                );
            }
        });
    } else {
        // The flat idx = row*n + col decomposition: dst[idx] writes are the
        // contiguous range [start, end) the pool handed this closure, and
        // row = idx/n, col = idx%n (bounds: idx < m*n, per the dst assert).
        crate::inference_pool::par_run(m * n, |start, end| {
            for idx in start..end {
                let row = idx / n;
                let col = idx % n;
                let act_row = unsafe {
                    std::slice::from_raw_parts(act_ptr.add(row * act_row_bytes), act_row_bytes)
                };
                let weight_row = unsafe {
                    std::slice::from_raw_parts(
                        src0_ptr.add(col * weight_row_bytes),
                        weight_row_bytes,
                    )
                };
                vec_dot_best(
                    k,
                    unsafe { &mut *dst_ptr.add(row * n + col) },
                    weight_row,
                    act_row,
                    src0_type,
                );
            }
        });
    }
}

/// Pre-quantized activations for reuse across multiple mul_mat_q calls.
pub struct PreQuantizedQ8 {
    pub data: Vec<u8>,
    pub vec_dot_type: GgmlType,
    pub k: usize,
    pub m: usize,
}

impl PreQuantizedQ8 {
    pub fn from_f32(src: &[f32], k: usize, weight_type: GgmlType) -> Self {
        let vdt = weight_type.vec_dot_type();
        let m = src.len() / k;
        let act_row_bytes = quantized_row_size(k, vdt);
        let mut data = vec![0u8; m * act_row_bytes];
        for row in 0..m {
            let src_row = &src[row * k..(row + 1) * k];
            let dst_row = &mut data[row * act_row_bytes..(row + 1) * act_row_bytes];
            quantize_activations(src_row, dst_row, vdt);
        }
        Self {
            data,
            vec_dot_type: vdt,
            k,
            m,
        }
    }

    pub fn row_bytes(&self) -> usize {
        quantized_row_size(self.k, self.vec_dot_type)
    }
}

/// mul_mat with pre-quantized activations -- avoids re-quantizing when
/// the same activations are used across multiple weight tensors.
pub fn mul_mat_q_preq(
    src0_type: GgmlType,
    src0: &[u8],
    preq: &PreQuantizedQ8,
    dst: &mut [f32],
    n: usize,
) {
    let k = preq.k;
    let m = preq.m;
    let weight_row_bytes = quantized_row_size(k, src0_type);
    let act_row_bytes = preq.row_bytes();

    assert_eq!(src0.len(), n * weight_row_bytes, "src0 size mismatch");
    assert_eq!(dst.len(), m * n, "dst size mismatch");

    // The IQ tiled driver's fall-through seam (IQ-1) -- same gate as
    // mul_mat_q's; the preq buffer is the same q8_K row format.
    if super::tiled::mul_mat_q_tiled(src0_type, src0, &preq.data, dst, m, n, k) {
        return;
    }

    // SAFETY: same shape as mul_mat_q's par_run block (see the SAFETY comment
    // there -- the asserts above pin every offset: src0.len() ==
    // n*weight_row_bytes, dst.len() == m*n, and preq.data.len() ==
    // m*act_row_bytes by PreQuantizedQ8::from_f32 construction); the
    // disjoint-range contract pins write exclusivity.
    let dst_ptr = dst.as_mut_ptr();
    let src0_ptr = src0.as_ptr();
    let data_ptr = preq.data.as_ptr();
    crate::inference_pool::par_run(m * n, |start, end| {
        for idx in start..end {
            let row = idx / n;
            let col = idx % n;
            let act_row = unsafe {
                std::slice::from_raw_parts(data_ptr.add(row * act_row_bytes), act_row_bytes)
            };
            let weight_row = unsafe {
                std::slice::from_raw_parts(src0_ptr.add(col * weight_row_bytes), weight_row_bytes)
            };
            vec_dot_best(
                k,
                unsafe { &mut *dst_ptr.add(row * n + col) },
                weight_row,
                act_row,
                src0_type,
            );
        }
    });
}

/// Scalar-only mul_mat (no AVX2). Used for DualPipeline validation.
pub fn mul_mat_q_scalar(
    src0_type: GgmlType,
    src0: &[u8],
    src1: &[f32],
    dst: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) {
    let vdt = src0_type.vec_dot_type();
    let weight_row_bytes = quantized_row_size(k, src0_type);
    let act_row_bytes = quantized_row_size(k, vdt);

    assert_eq!(src0.len(), n * weight_row_bytes, "src0 size mismatch");
    assert_eq!(src1.len(), m * k, "src1 size mismatch");
    assert_eq!(dst.len(), m * n, "dst size mismatch");

    let mut act_quantized = vec![0u8; m * act_row_bytes];
    for row in 0..m {
        let src_row = &src1[row * k..(row + 1) * k];
        let dst_row = &mut act_quantized[row * act_row_bytes..(row + 1) * act_row_bytes];
        quantize_activations(src_row, dst_row, vdt);
    }

    for row in 0..m {
        let act_row = &act_quantized[row * act_row_bytes..(row + 1) * act_row_bytes];
        for col in 0..n {
            let weight_row = &src0[col * weight_row_bytes..(col + 1) * weight_row_bytes];
            super::vec_dot::vec_dot(k, &mut dst[row * n + col], weight_row, act_row, src0_type);
        }
    }
}

// -- VerifiedEquivalent: the dispatch-vs-scalar row (#34 A3) ------------------
//
// The mul_mat family's optimized-vs-reference pair: `mul_mat_q` /
// `mul_mat_q_preq` (the production dispatching arm -- engine/model.rs,
// engine/moe.rs, engine/tp.rs) vs `mul_mat_q_scalar` (the scalar-only
// reference, built for DualPipeline validation). Both sides share the
// SAME activation quantizer (`quantize_activations`), so the measured
// class is exactly the dot-arm difference the dispatcher introduces:
// every format `vec_dot_best` routes to a registered Tier-B SIMD arm
// (Avx2VecDotQ4_0Q8_0 / Q8_0 / Q4_K / Q6_K, the quants_llama Q5K/Q2K/
// Q3K/Q5_0 translations -- each carries its own row + pins in
// vec_dot_avx2.rs / quants_llama.rs), or, where no SIMD arm exists,
// the SAME ScalarVecDotRegistry fn the reference calls (bit-identical);
// the IQ4_XS m>=8 seam routes to the registered tiled driver
// (TiledAvx2GemmIq4xs et al.). The bound is the reassociation-class
// envelope of the dispatched arms -- the standing 1e-4 regression band,
// NOT a worst-case tolerance (under adversarial cancellation the
// relative difference is unbounded; see the vec_dot_avx2 module comment
// for the class analysis). The kani harnesses below pin the par_run
// flat-index seam (row = idx/n, col = idx%n and its offsets) -- index
// safety, not numerics; the numerical evidence is the kernel-verify
// comparator this row cites.

/// Reference-side marker: `mul_mat_q_scalar` (the per-element loop over
/// `vec_dot::vec_dot` -- the ScalarVecDotRegistry dispatcher).
pub struct MulMatQScalar;

/// Optimized-side marker: `mul_mat_q` / `mul_mat_q_preq` (par_run +
/// `vec_dot_best` runtime SIMD dispatch + the IQ tiled-driver seam).
pub struct MulMatQBest;

impl crate::VerifiedEquivalent<MulMatQScalar> for MulMatQBest {
    /// Regression band over the dispatched arms' own measured bands
    /// (each SIMD arm's row carries its band + pins), NOT a worst-case
    /// tolerance -- see the module comment above.
    fn max_relative_error() -> f64 {
        1e-4
    }
    fn proof_name() -> &'static str {
        "dual:kernel-verify mul_mat_q_dispatch_vs_scalar_reference (the \
         dispatched formats at decode/prefill shapes; the per-shape \
         measured band is printed by the test) + kani:kernels \
         ggml::mul_mat flat_index_decomposition_roundtrip + \
         par_run_pointer_offsets_in_bounds (the dispatch loop's index \
         safety) + registry:the dispatched SIMD arms' own Tier-B rows"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {

    #[test]
    fn test_q6k_q8k_dot_outlier_activations() {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(99);
        let k = 1536usize;
        let row_bytes = crate::ggml::quantize::quantized_row_size(k, crate::ggml::GgmlType::Q6K);
        let mut wbytes: Vec<u8> = vec![0u8; row_bytes];
        rng.fill(&mut wbytes[..]);
        for b in 0..(row_bytes / 210) {
            wbytes[b * 210 + 208] = 0x00;
            wbytes[b * 210 + 209] = 0x3c;
        }
        // one big outlier at dim 16, rest small (the real normed shape)
        let mut src: Vec<f32> = (0..k).map(|_| rng.random::<f32>() * 0.1).collect();
        src[16] = 30.0;
        let nb = k / 256;
        use crate::ggml::blocks::{BlockQ6K, BlockQ8K};
        let wx: &[BlockQ6K] =
            unsafe { std::slice::from_raw_parts(wbytes.as_ptr() as *const BlockQ6K, nb) };
        let mut act_scalar: Vec<BlockQ8K> = vec![unsafe { std::mem::zeroed() }; nb];
        crate::ggml::quantize::quantize_row_q8_k(&src, &mut act_scalar);
        let mut act_avx: Vec<BlockQ8K> = vec![unsafe { std::mem::zeroed() }; nb];
        unsafe { crate::ggml::vec_dot_avx2::quantize_row_q8_k_avx2(&src, &mut act_avx) };
        let mut r_avx =
            unsafe { crate::ggml::vec_dot_avx2::vec_dot_q6_k_q8_k_avx2(k, wx, &act_avx) };
        let mut r_scalar: f32 = 0.0;
        crate::ggml::vec_dot::vec_dot(
            k,
            &mut r_scalar,
            &wbytes,
            unsafe {
                std::slice::from_raw_parts(
                    act_scalar.as_ptr() as *const u8,
                    nb * std::mem::size_of::<BlockQ8K>(),
                )
            },
            crate::ggml::GgmlType::Q6K,
        );
        let w = crate::ggml::dequantize::dequantize_to_f32(crate::ggml::GgmlType::Q6K, &wbytes, k);
        let r_ref: f32 = w.iter().zip(src.iter()).map(|(a, b)| a * b).sum();
        let _ = &mut r_avx;
        let da = (r_avx - r_ref).abs() / r_ref.abs().max(1.0);
        let ds = (r_scalar - r_ref).abs() / r_ref.abs().max(1.0);
        assert!(da < 0.03, "avx2 {r_avx} vs ref {r_ref}");
        assert!(ds < 0.03, "scalar {r_scalar} vs ref {r_ref}");
    }

    #[test]
    fn test_q8k_quantize_avx2_matches_scalar() {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        let n = 1536usize;
        let src: Vec<f32> = (0..n).map(|_| rng.random::<f32>() - 0.5).collect();
        let nb = n / 256;
        use crate::ggml::blocks::BlockQ8K;
        let mut a: Vec<BlockQ8K> = vec![unsafe { std::mem::zeroed() }; nb];
        let mut b: Vec<BlockQ8K> = vec![unsafe { std::mem::zeroed() }; nb];
        crate::ggml::quantize::quantize_row_q8_k(&src, &mut a);
        unsafe { crate::ggml::vec_dot_avx2::quantize_row_q8_k_avx2(&src, &mut b) };
        for i in 0..nb {
            assert_eq!(a[i].d, b[i].d, "block {i} scale mismatch");
            for j in 0..256 {
                assert_eq!(a[i].qs[j], b[i].qs[j], "block {i} elem {j} mismatch");
            }
        }
    }

    #[test]
    fn test_vec_dot_q6k_q8k_avx2_matches_scalar() {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(11);
        let n = 1536usize;
        let row_bytes = crate::ggml::quantize::quantized_row_size(n, crate::ggml::GgmlType::Q6K);
        let mut wbytes: Vec<u8> = vec![0u8; row_bytes];
        rng.fill(&mut wbytes[..]);
        // force finite f16 block scales (random bytes give NaN patterns)
        for b in 0..(row_bytes / 210) {
            // BlockQ6K: ql[128] qh[64] scales[16] d(f16) -- d is LAST
            wbytes[b * 210 + 208] = 0x00;
            wbytes[b * 210 + 209] = 0x3c;
        }
        let src: Vec<f32> = (0..n).map(|_| rng.random::<f32>() - 0.5).collect();
        let nb = n / 256;
        use crate::ggml::blocks::{BlockQ6K, BlockQ8K};
        let mut act: Vec<BlockQ8K> = vec![unsafe { std::mem::zeroed() }; nb];
        crate::ggml::quantize::quantize_row_q8_k(&src, &mut act);
        let wx: &[BlockQ6K] =
            unsafe { std::slice::from_raw_parts(wbytes.as_ptr() as *const BlockQ6K, nb) };
        let mut r_avx: f32 = 0.0;
        unsafe {
            r_avx = crate::ggml::vec_dot_avx2::vec_dot_q6_k_q8_k_avx2(n, wx, &act);
        }
        let mut r_sc: f32 = 0.0;
        let act_bytes = unsafe {
            std::slice::from_raw_parts(
                act.as_ptr() as *const u8,
                nb * std::mem::size_of::<BlockQ8K>(),
            )
        };
        crate::ggml::vec_dot::vec_dot(n, &mut r_sc, &wbytes, act_bytes, crate::ggml::GgmlType::Q6K);
        // exact f32 reference over the dequantized weights x raw src
        let w = crate::ggml::dequantize::dequantize_to_f32(crate::ggml::GgmlType::Q6K, &wbytes, n);
        let r_ref: f32 = w.iter().zip(src.iter()).map(|(a, b)| a * b).sum();
        let da = (r_avx - r_ref).abs() / r_ref.abs().max(1.0);
        let ds = (r_sc - r_ref).abs() / r_ref.abs().max(1.0);
        assert!(
            da < 0.03 && ds < 0.03,
            "avx2 {r_avx} scalar {r_sc} vs ref {r_ref}"
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_vec_dot_best_routes_q5k_to_avx2() {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(202612221);
        let n = 1536usize;
        let row_bytes = crate::ggml::quantize::quantized_row_size(n, crate::ggml::GgmlType::Q5K);
        let mut wbytes: Vec<u8> = vec![0u8; row_bytes];
        rng.fill(&mut wbytes[..]);
        // BlockQ5K: d(f16) dmin(f16) scales[12] qh[32] qs[128] -- d is FIRST;
        // force finite f16 d/dmin (random bytes give NaN patterns)
        for b in 0..(row_bytes / 176) {
            wbytes[b * 176] = 0x00;
            wbytes[b * 176 + 1] = 0x3c;
            wbytes[b * 176 + 2] = 0x00;
            wbytes[b * 176 + 3] = 0x3c;
        }
        let src: Vec<f32> = (0..n).map(|_| rng.random::<f32>() - 0.5).collect();
        let nb = n / 256;
        use crate::ggml::blocks::{BlockQ5K, BlockQ8K};
        let mut act: Vec<BlockQ8K> = vec![unsafe { std::mem::zeroed() }; nb];
        crate::ggml::quantize::quantize_row_q8_k(&src, &mut act);
        let wx: &[BlockQ5K] =
            unsafe { std::slice::from_raw_parts(wbytes.as_ptr() as *const BlockQ5K, nb) };
        let r_direct = unsafe { crate::ggml::quants_llama::ggml_vec_dot_q5_k_q8_k(n, wx, &act) };
        let act_bytes = unsafe {
            std::slice::from_raw_parts(
                act.as_ptr() as *const u8,
                nb * std::mem::size_of::<BlockQ8K>(),
            )
        };
        let mut r_best: f32 = 0.0;
        super::vec_dot_best(n, &mut r_best, &wbytes, act_bytes, crate::ggml::GgmlType::Q5K);
        // exact f32 reference over the dequantized weights x raw src
        let w = crate::ggml::dequantize::dequantize_to_f32(crate::ggml::GgmlType::Q5K, &wbytes, n);
        let r_ref: f32 = w.iter().zip(src.iter()).map(|(a, b)| a * b).sum();
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // the wiring pin: vec_dot_best must return the AVX2 body's
            // EXACT bits (the IQ-2b round-1 dispatch fix -- the pre-fix
            // arm fell through to the scalar registry, whose reassociation
            // band differs on this random data)
            assert_eq!(r_best.to_bits(), r_direct.to_bits());
        }
        let d = (r_best - r_ref).abs() / r_ref.abs().max(1.0);
        assert!(d < 0.03, "best {r_best} vs ref {r_ref}");
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_vec_dot_best_routes_audit_trio_to_avx2() {
        // the format-coverage audit arms (2026-12-23c): Q2K/Q3K/Q5_0 --
        // each must return its AVX2 body's EXACT bits through the
        // production seam (the round-1 q5k wiring-pin pattern, compacted)
        use rand::{Rng, SeedableRng};
        use crate::ggml::blocks::*;
        let f16 = |v: f32| half::f16::from_f32(v).to_bits();
        let cases: &[(&str, crate::ggml::GgmlType, usize, usize, bool)] = &[
            ("q2k", crate::ggml::GgmlType::Q2K, 84, 80, true),
            ("q3k", crate::ggml::GgmlType::Q3K, 110, 108, false),
            ("q5_0", crate::ggml::GgmlType::Q5_0, 22, 0, false),
        ];
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            eprintln!("SKIP: host lacks AVX2+FMA");
            return;
        }
        for &(tag, gt, bsize, d_off, has_dmin) in cases {
            let mut rng = rand::rngs::StdRng::seed_from_u64(0xC0FFEE);
            let n = match gt {
                crate::ggml::GgmlType::Q5_0 => 1024usize,
                _ => 1536usize,
            };
            let nb = n / match gt {
                crate::ggml::GgmlType::Q5_0 => 32,
                _ => 256,
            };
            let mut wbytes: Vec<u8> = vec![0u8; nb * bsize];
            rng.fill(&mut wbytes[..]);
            for b in 0..nb {
                let dmin_off = if has_dmin { d_off + 2 } else { d_off };
                wbytes[b * bsize + d_off] = 0x00;
                wbytes[b * bsize + d_off + 1] = 0x3c;
                if has_dmin {
                    wbytes[b * bsize + dmin_off] = 0x00;
                    wbytes[b * bsize + dmin_off + 1] = 0x3c;
                }
            }
            let src: Vec<f32> = (0..n).map(|_| rng.random::<f32>() - 0.5).collect();
            // quantize the activation row to the weight format's vec_dot
            // pairing (Q8_K for the K-quants, Q8_0 for the legacy pair)
            let mut act_bytes: Vec<u8>;
            match gt {
                crate::ggml::GgmlType::Q5_0 => {
                    let mut act = vec![unsafe { std::mem::zeroed::<BlockQ8_0>() }; nb];
                    crate::ggml::quantize::quantize_row_q8_0(&src, &mut act);
                    act_bytes = unsafe {
                        std::slice::from_raw_parts(
                            act.as_ptr() as *const u8,
                            nb * std::mem::size_of::<BlockQ8_0>(),
                        )
                        .to_vec()
                    };
                }
                _ => {
                    let mut act = vec![unsafe { std::mem::zeroed::<BlockQ8K>() }; nb];
                    crate::ggml::quantize::quantize_row_q8_k(&src, &mut act);
                    act_bytes = unsafe {
                        std::slice::from_raw_parts(
                            act.as_ptr() as *const u8,
                            nb * std::mem::size_of::<BlockQ8K>(),
                        )
                        .to_vec()
                    };
                }
            }
            let mut r_best: f32 = 0.0;
            super::vec_dot_best(n, &mut r_best, &wbytes, &act_bytes, gt);
            let r_direct: f32 = match gt {
                crate::ggml::GgmlType::Q2K => {
                    let x = crate::ggml::vec_dot::cast_blocks::<BlockQ2K>(&wbytes, nb);
                    let y = crate::ggml::vec_dot::cast_blocks::<BlockQ8K>(&act_bytes, nb);
                    unsafe { crate::ggml::quants_llama::ggml_vec_dot_q2_k_q8_k(n, x, y) }
                }
                crate::ggml::GgmlType::Q3K => {
                    let x = crate::ggml::vec_dot::cast_blocks::<BlockQ3K>(&wbytes, nb);
                    let y = crate::ggml::vec_dot::cast_blocks::<BlockQ8K>(&act_bytes, nb);
                    unsafe { crate::ggml::quants_llama::ggml_vec_dot_q3_k_q8_k(n, x, y) }
                }
                _ => {
                    let x = crate::ggml::vec_dot::cast_blocks::<BlockQ5_0>(&wbytes, nb);
                    let y = crate::ggml::vec_dot::cast_blocks::<BlockQ8_0>(&act_bytes, nb);
                    unsafe { crate::ggml::quants_llama::ggml_vec_dot_q5_0_q8_0(n, x, y) }
                }
            };
            assert_eq!(
                r_best.to_bits(),
                r_direct.to_bits(),
                "{tag}: vec_dot_best must return the AVX2 body's exact bits"
            );
        }
    }

    #[test]
    fn test_mul_mat_q_q6k_matches_dequant_reference() {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(202611292);
        let k = 1536usize;
        let n = 256usize;
        let m = 512usize;
        // Random Q6_K weight bytes (finite f16 block scales).
        let row_bytes = crate::ggml::quantize::quantized_row_size(k, crate::ggml::GgmlType::Q6K);
        let mut bytes: Vec<u8> = vec![0u8; n * row_bytes];
        rng.fill(&mut bytes[..]);
        for b in 0..(n * row_bytes / 210) {
            bytes[b * 210 + 208] = 0x00;
            bytes[b * 210 + 209] = 0x3c;
        }
        // Outlier-heavy activations (the gemma-4 normed-row shape that
        // exposed the Q8_K class difference vs llamafile).
        let a: Vec<f32> = (0..m * k)
            .map(|i| {
                let mut v = rng.random::<f32>() - 0.5;
                if i % 97 == 0 {
                    v *= 40.0;
                }
                v
            })
            .collect();
        let mut out_batch = vec![0.0f32; m * n];
        crate::ggml::mul_mat::mul_mat_q(
            crate::ggml::GgmlType::Q6K,
            &bytes,
            &a,
            &mut out_batch,
            m,
            n,
            k,
        );
        // The m>1 orchestration must agree with the m==1 path on the same
        // rows (per-row quantization, no cross-row state). IQ-3b: at
        // m=512/k=1536 the batched arm runs the TILED driver while the
        // m=1 probe stays on the per-row vec_dot -- a documented
        // reassociation class (per-256-slab fold vs per-subblock fold,
        // the driver band table's q6_k rows measure max_rel ~2.7e-5) --
        // so the pin is the standing band, not bit-equality. A cross-row
        // or placement bug moves values by orders of magnitude; only the
        // fold ORDER differs here.
        let mut worst_rel = 0.0f32;
        for probe in [0usize, 1, 29, m / 2, m - 1] {
            let mut out_row = vec![0.0f32; n];
            crate::ggml::mul_mat::mul_mat_q(
                crate::ggml::GgmlType::Q6K,
                &bytes,
                &a[probe * k..(probe + 1) * k],
                &mut out_row,
                1,
                n,
                k,
            );
            for c in 0..n {
                let d = (out_batch[probe * n + c] - out_row[c]).abs();
                let rel = d / out_row[c].abs().max(1e-3);
                worst_rel = worst_rel.max(rel);
                assert!(
                    rel <= 1e-4,
                    "row {probe} col {c}: batched m>1 outside the reassociation band:                      batch={} row={}",
                    out_batch[probe * n + c],
                    out_row[c]
                );
            }
        }
        eprintln!("q6k batch-vs-m1 worst rel {worst_rel:.3e}");
    }

    use super::super::blocks::*;
    use super::super::dequantize::dequantize_row_q4_k;
    use super::super::helpers::f32_to_f16;
    use super::*;

    fn naive_matmul(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f32;
                for p in 0..k {
                    sum += a[i * k + p] * b[j * k + p]; // b is transposed (row-major weight rows)
                }
                c[i * n + j] = sum;
            }
        }
    }

    #[test]
    fn mul_mat_q4k_matches_dequant_matmul() {
        let n = 2; // 2 weight rows (output cols)
        let k = 256; // must be multiple of 256 for Q4K

        // create Q4K weight blocks (2 rows x 1 block each)
        let mut weights = Vec::new();
        for row_idx in 0..n {
            let blk = BlockQ4K {
                d: f32_to_f16(1.0),
                dmin: f32_to_f16(0.0),
                scales: [((row_idx + 1) & 63) as u8; 12],
                qs: [(row_idx as u8 + 1) | ((row_idx as u8 + 2) << 4); 128],
            };
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    &blk as *const BlockQ4K as *const u8,
                    std::mem::size_of::<BlockQ4K>(),
                )
            };
            weights.extend_from_slice(bytes);
        }

        // dequantize for reference
        let mut w_f32 = vec![0.0f32; n * k];
        for row_idx in 0..n {
            let blk_bytes = &weights[row_idx * BLOCK_Q4K_SIZE..(row_idx + 1) * BLOCK_Q4K_SIZE];
            let blk = unsafe { &*(blk_bytes.as_ptr() as *const BlockQ4K) };
            dequantize_row_q4_k(
                std::slice::from_ref(blk),
                &mut w_f32[row_idx * k..(row_idx + 1) * k],
            );
        }

        let m = 1;
        let activations: Vec<f32> = (0..k).map(|i| (i as f32 - 128.0) / 128.0).collect();

        // reference: f32 matmul
        let mut ref_out = vec![0.0f32; m * n];
        naive_matmul(&activations, &w_f32, &mut ref_out, m, n, k);

        // quantized: mul_mat_q
        let mut q_out = vec![0.0f32; m * n];
        mul_mat_q(GgmlType::Q4K, &weights, &activations, &mut q_out, m, n, k);

        for j in 0..n {
            let rel_err = if ref_out[j].abs() > 0.01 {
                ((q_out[j] - ref_out[j]) / ref_out[j]).abs()
            } else {
                (q_out[j] - ref_out[j]).abs()
            };
            assert!(
                rel_err < 0.15,
                "col {j}: q_out={}, ref_out={}, rel_err={rel_err}",
                q_out[j],
                ref_out[j]
            );
        }
    }

    #[test]
    fn mul_mat_q4_0_small() {
        let k = 32;
        let n = 1;

        // create a Q4_0 block: all nibbles = 8 (value = 0 after -8 offset)
        let blk = BlockQ4_0 {
            d: f32_to_f16(1.0),
            qs: [0x88; 16],
        };
        let weights = unsafe {
            std::slice::from_raw_parts(
                &blk as *const BlockQ4_0 as *const u8,
                std::mem::size_of::<BlockQ4_0>(),
            )
        };

        let activations = vec![1.0f32; k];
        let mut out = vec![99.0f32; 1];
        mul_mat_q(GgmlType::Q4_0, weights, &activations, &mut out, 1, n, k);
        // all weight values are 0 (nibble 8 - 8 = 0), so dot should be 0
        assert!(out[0].abs() < 0.1, "expected ~0, got {}", out[0]);
    }

    // -- Determinism: same input -> bit-identical output --

    #[test]
    fn determinism_q4k_avx2() {
        let n = 16;
        let k = 1024;
        let m = 1;
        let weights = make_q4k_weights(n, k, 42);
        let activations = make_activations(m, k);

        let mut out1 = vec![0.0f32; m * n];
        let mut out2 = vec![0.0f32; m * n];

        mul_mat_q(GgmlType::Q4K, &weights, &activations, &mut out1, m, n, k);
        mul_mat_q(GgmlType::Q4K, &weights, &activations, &mut out2, m, n, k);

        for j in 0..m * n {
            assert_eq!(
                out1[j].to_bits(),
                out2[j].to_bits(),
                "Q4K determinism failure at [{j}]: run1={} run2={}",
                out1[j],
                out2[j]
            );
        }
    }

    #[test]
    fn determinism_q6k_avx2() {
        let n = 16;
        let k = 1024;
        let m = 1;
        let weights = make_q6k_weights(n, k, 17);
        let activations = make_activations(m, k);

        let mut out1 = vec![0.0f32; m * n];
        let mut out2 = vec![0.0f32; m * n];

        mul_mat_q(GgmlType::Q6K, &weights, &activations, &mut out1, m, n, k);
        mul_mat_q(GgmlType::Q6K, &weights, &activations, &mut out2, m, n, k);

        for j in 0..m * n {
            assert_eq!(
                out1[j].to_bits(),
                out2[j].to_bits(),
                "Q6K determinism failure at [{j}]: run1={} run2={}",
                out1[j],
                out2[j]
            );
        }
    }

    // -- Scalar vs AVX2 equivalence (not bit-identical due to f32 associativity) --
    // madd_epi16(scale, maddubs(q4, q8)) computes scale*(a0*b0+a1*b1)
    // scalar computes scale*a0*b0 + scale*a1*b1 -- different rounding.
    // Tolerance: < 0.01 relative error (acceptable for quantized inference).

    fn make_q4k_weights(n: usize, k: usize, seed: u8) -> Vec<u8> {
        let blocks_per_row = k / 256;
        let mut weights = Vec::with_capacity(n * blocks_per_row * BLOCK_Q4K_SIZE);
        for row in 0..n {
            for blk_idx in 0..blocks_per_row {
                let s = seed.wrapping_add(row as u8).wrapping_add(blk_idx as u8);
                let blk = BlockQ4K {
                    d: f32_to_f16(0.1 + 0.01 * s as f32),
                    dmin: f32_to_f16(0.005 * s as f32),
                    scales: [
                        (s.wrapping_mul(3)) & 63,
                        (s.wrapping_mul(7)) & 63,
                        (s.wrapping_mul(11)) & 63,
                        (s.wrapping_mul(13)) & 63,
                        (s.wrapping_mul(17)) & 63,
                        (s.wrapping_mul(19)) & 63,
                        (s.wrapping_mul(23)) & 63,
                        (s.wrapping_mul(29)) & 63,
                        s & 0x0F,
                        s.wrapping_add(1) & 0x0F,
                        s.wrapping_add(2) & 0x0F,
                        s.wrapping_add(3) & 0x0F,
                    ],
                    qs: std::array::from_fn(|i| {
                        let lo = (s.wrapping_add(i as u8)) & 0x0F;
                        let hi = (s.wrapping_add(i as u8).wrapping_mul(3)) & 0x0F;
                        lo | (hi << 4)
                    }),
                };
                let bytes = unsafe {
                    std::slice::from_raw_parts(
                        &blk as *const BlockQ4K as *const u8,
                        std::mem::size_of::<BlockQ4K>(),
                    )
                };
                weights.extend_from_slice(bytes);
            }
        }
        weights
    }

    fn make_q6k_weights(n: usize, k: usize, seed: u8) -> Vec<u8> {
        let blocks_per_row = k / 256;
        let mut weights = Vec::with_capacity(n * blocks_per_row * BLOCK_Q6K_SIZE);
        for row in 0..n {
            for blk_idx in 0..blocks_per_row {
                let s = seed.wrapping_add(row as u8).wrapping_add(blk_idx as u8);
                let blk = BlockQ6K {
                    ql: std::array::from_fn(|i| s.wrapping_add(i as u8).wrapping_mul(7)),
                    qh: std::array::from_fn(|i| s.wrapping_add(i as u8).wrapping_mul(3) & 0x3F),
                    scales: std::array::from_fn(|i| (s.wrapping_add(i as u8) % 16) as i8),
                    d: f32_to_f16(0.05 + 0.01 * s as f32),
                };
                let bytes = unsafe {
                    std::slice::from_raw_parts(
                        &blk as *const BlockQ6K as *const u8,
                        std::mem::size_of::<BlockQ6K>(),
                    )
                };
                weights.extend_from_slice(bytes);
            }
        }
        weights
    }

    fn make_q4_0_weights(n: usize, k: usize, seed: u8) -> Vec<u8> {
        let blocks_per_row = k / 32;
        let mut weights = Vec::with_capacity(n * blocks_per_row * BLOCK_Q4_0_SIZE);
        for row in 0..n {
            for blk_idx in 0..blocks_per_row {
                let s = seed.wrapping_add(row as u8).wrapping_add(blk_idx as u8);
                let blk = BlockQ4_0 {
                    d: f32_to_f16(0.1 + 0.02 * s as f32),
                    qs: std::array::from_fn(|i| {
                        let lo = (s.wrapping_add(i as u8)) & 0x0F;
                        let hi = (s.wrapping_add(i as u8).wrapping_mul(5)) & 0x0F;
                        lo | (hi << 4)
                    }),
                };
                let bytes = unsafe {
                    std::slice::from_raw_parts(
                        &blk as *const BlockQ4_0 as *const u8,
                        std::mem::size_of::<BlockQ4_0>(),
                    )
                };
                weights.extend_from_slice(bytes);
            }
        }
        weights
    }

    fn make_activations(m: usize, k: usize) -> Vec<f32> {
        (0..m * k)
            .map(|i| {
                let phase = i as f32 * 0.1;
                (phase.sin() * 0.5 + 0.1) / (1.0 + (i % k) as f32 * 0.001)
            })
            .collect()
    }

    #[test]
    fn dual_pipeline_q4k_scalar_vs_avx2() {
        let n = 16;
        let k = 1024; // 4 Q4K blocks per row
        let m = 1;
        let weights = make_q4k_weights(n, k, 42);
        let activations = make_activations(m, k);

        let mut out_avx2 = vec![0.0f32; m * n];
        let mut out_scalar = vec![0.0f32; m * n];

        mul_mat_q(
            GgmlType::Q4K,
            &weights,
            &activations,
            &mut out_avx2,
            m,
            n,
            k,
        );
        mul_mat_q_scalar(
            GgmlType::Q4K,
            &weights,
            &activations,
            &mut out_scalar,
            m,
            n,
            k,
        );

        let mut max_diff = 0.0f32;
        for j in 0..m * n {
            let diff = (out_avx2[j] - out_scalar[j]).abs();
            max_diff = max_diff.max(diff);
            let rel = if out_scalar[j].abs() > 0.01 {
                diff / out_scalar[j].abs()
            } else {
                diff
            };
            assert!(
                rel < 0.001,
                "Q4K dual_pipeline mismatch at [{j}]: scalar={}, avx2={}, rel_err={rel}",
                out_scalar[j],
                out_avx2[j]
            );
        }
        eprintln!("Q4K dual_pipeline: max_abs_diff={max_diff:.6e} across {n} outputs (k={k})");
    }

    #[test]
    fn dual_pipeline_q6k_scalar_vs_avx2() {
        let n = 16;
        let k = 1024;
        let m = 1;
        let weights = make_q6k_weights(n, k, 17);
        let activations = make_activations(m, k);

        let mut out_avx2 = vec![0.0f32; m * n];
        let mut out_scalar = vec![0.0f32; m * n];

        mul_mat_q(
            GgmlType::Q6K,
            &weights,
            &activations,
            &mut out_avx2,
            m,
            n,
            k,
        );
        mul_mat_q_scalar(
            GgmlType::Q6K,
            &weights,
            &activations,
            &mut out_scalar,
            m,
            n,
            k,
        );

        let mut max_diff = 0.0f32;
        for j in 0..m * n {
            let diff = (out_avx2[j] - out_scalar[j]).abs();
            max_diff = max_diff.max(diff);
            let rel = if out_scalar[j].abs() > 0.01 {
                diff / out_scalar[j].abs()
            } else {
                diff
            };
            assert!(
                rel < 0.001,
                "Q6K dual_pipeline mismatch at [{j}]: scalar={}, avx2={}, rel_err={rel}",
                out_scalar[j],
                out_avx2[j]
            );
        }
        eprintln!("Q6K dual_pipeline: max_abs_diff={max_diff:.6e} across {n} outputs (k={k})");
    }

    #[test]
    fn dual_pipeline_q4_0_scalar_vs_avx2() {
        let n = 32;
        let k = 512; // 16 Q4_0 blocks per row
        let m = 2;
        let weights = make_q4_0_weights(n, k, 7);
        let activations = make_activations(m, k);

        let mut out_avx2 = vec![0.0f32; m * n];
        let mut out_scalar = vec![0.0f32; m * n];

        mul_mat_q(
            GgmlType::Q4_0,
            &weights,
            &activations,
            &mut out_avx2,
            m,
            n,
            k,
        );
        mul_mat_q_scalar(
            GgmlType::Q4_0,
            &weights,
            &activations,
            &mut out_scalar,
            m,
            n,
            k,
        );

        let mut max_diff = 0.0f32;
        for j in 0..m * n {
            let diff = (out_avx2[j] - out_scalar[j]).abs();
            max_diff = max_diff.max(diff);
            let rel = if out_scalar[j].abs() > 0.01 {
                diff / out_scalar[j].abs()
            } else {
                diff
            };
            assert!(
                rel < 0.001,
                "Q4_0 dual_pipeline mismatch at [{j}]: scalar={}, avx2={}, rel_err={rel}",
                out_scalar[j],
                out_avx2[j]
            );
        }
        eprintln!(
            "Q4_0 dual_pipeline: max_abs_diff={max_diff:.6e} across {} outputs (k={k})",
            m * n
        );
    }

    #[test]
    fn dual_pipeline_q4k_batch_scalar_vs_avx2() {
        let n = 8;
        let k = 512;
        let m = 4; // batch of 4 -- exercises batched activation quantization
        let weights = make_q4k_weights(n, k, 99);
        let activations = make_activations(m, k);

        let mut out_avx2 = vec![0.0f32; m * n];
        let mut out_scalar = vec![0.0f32; m * n];

        mul_mat_q(
            GgmlType::Q4K,
            &weights,
            &activations,
            &mut out_avx2,
            m,
            n,
            k,
        );
        mul_mat_q_scalar(
            GgmlType::Q4K,
            &weights,
            &activations,
            &mut out_scalar,
            m,
            n,
            k,
        );

        let mut max_diff = 0.0f32;
        for j in 0..m * n {
            let diff = (out_avx2[j] - out_scalar[j]).abs();
            max_diff = max_diff.max(diff);
        }
        assert!(
            max_diff < 0.01,
            "Q4K batch dual_pipeline: max_abs_diff={max_diff:.6e} exceeds tolerance"
        );
        eprintln!("Q4K batch dual_pipeline: max_abs_diff={max_diff:.6e} across {} outputs (m={m}, n={n}, k={k})", m * n);
    }

    // -- TEMPURA_NO_AVX2_DOT bisect wiring (wave-1 step 5) ----------------------
    //
    // The env is read through a OnceLock in vec_dot_best, so the reachability
    // proof needs a FRESH process (an in-process env mutation would race the
    // cache against every other test). The parent below re-executes the test
    // binary with --exact, once with the env set (must produce the SCALAR
    // registry arm) and once without (must produce the AVX2 arm); the
    // discriminator is the lane-reassociation counterexample from
    // vec_dot_avx2's tests -- scalar 1.0, AVX2 0.0, so a wrong-arm answer
    // cannot pass either child.

    fn bisect_counterexample_rows() -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
        use super::super::helpers::f32_to_f16;
        // q4_0 weights x q8_0 activations, n = 64 (see the counterexample
        // test in vec_dot_avx2.rs for the derivation).
        let x4 = [
            BlockQ4_0 {
                d: f32_to_f16(8192.0),
                qs: [0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            },
            BlockQ4_0 {
                d: f32_to_f16(1.0),
                qs: [0x89, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88,
                     0x88, 0x88, 0x88, 0x88, 0x88],
            },
        ];
        let mut y4a = [0i8; 32];
        for j in [0usize, 1, 16, 17] {
            y4a[j] = 127;
        }
        for j in [2usize, 3, 18, 19] {
            y4a[j] = -127;
        }
        let mut y4b = [0i8; 32];
        y4b[0] = 1;
        let y4 = [
            BlockQ8_0 { d: f32_to_f16(1.0), qs: y4a },
            BlockQ8_0 { d: f32_to_f16(1.0), qs: y4b },
        ];
        let mut x8_a = [0i8; 32];
        let mut y8_a = [0i8; 32];
        for j in [0usize, 1, 16, 17] {
            x8_a[j] = 127;
            y8_a[j] = 127;
        }
        for j in [2usize, 3, 18, 19] {
            x8_a[j] = 127;
            y8_a[j] = -127;
        }
        let mut x8_b = [0i8; 32];
        x8_b[0] = 1;
        let mut y8_b = [0i8; 32];
        y8_b[0] = 1;
        let x8 = [
            BlockQ8_0 { d: f32_to_f16(512.0), qs: x8_a },
            BlockQ8_0 { d: f32_to_f16(1.0), qs: x8_b },
        ];
        let y8 = [
            BlockQ8_0 { d: f32_to_f16(1.0), qs: y8_a },
            BlockQ8_0 { d: f32_to_f16(1.0), qs: y8_b },
        ];
        fn as_bytes<T>(blocks: &[T]) -> Vec<u8> {
            unsafe {
                std::slice::from_raw_parts(
                    blocks.as_ptr() as *const u8,
                    blocks.len() * std::mem::size_of::<T>(),
                )
                .to_vec()
            }
        }
        (as_bytes(&x4), as_bytes(&y4), as_bytes(&x8), as_bytes(&y8))
    }

    #[cfg(target_arch = "x86_64")]
    fn bisect_child_check(tag: &str) {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            eprintln!("SKIP {tag}: host lacks AVX2+FMA");
            return;
        }
        let (x4, y4, x8, y8) = bisect_counterexample_rows();
        let bisected = std::env::var("TEMPURA_NO_AVX2_DOT")
            .map(|v| v != "0")
            .unwrap_or(false);
        // The counterexample: scalar arm 1.0, AVX2 arm 0.0 (bitwise).
        let expected = if bisected { 1.0f32 } else { 0.0f32 };
        let mut r = 0.0f32;
        super::vec_dot_best(64, &mut r, &x4, &y4, GgmlType::Q4_0);
        assert_eq!(r.to_bits(), expected.to_bits(), "{tag}: Q4_0 arm got {r}");
        super::vec_dot_best(64, &mut r, &x8, &y8, GgmlType::Q8_0);
        assert_eq!(r.to_bits(), expected.to_bits(), "{tag}: Q8_0 arm got {r}");
        eprintln!("{tag}: both arms produced {expected} (bisected={bisected})");
    }

    /// Child half of `avx2_dot_bisect_reaches_scalar_arm`: run by the parent
    /// via `--exact` in a fresh process so the OnceLock initializes with the
    /// parent-chosen environment. Under a plain full-suite run (no env) it
    /// asserts the DEFAULT arm (AVX2) instead -- a live regression test of
    /// the production seam.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn avx2_dot_bisect_child() {
        bisect_child_check("bisect-child");
    }

    // -- TEMPURA_NO_AVX2_IQ4 bisect wiring (the IQ decode leg, 2026-12-10) ---
    //
    // Same child-process contract as the step-5 pair (the env caches in a
    // OnceLock inside vec_dot_best). The discriminators are the two IQ4
    // counterexamples from vec_dot_avx2's tests -- scalar 1.0 vs AVX2
    // 0.0, bitwise -- regenerated HERE through the same block
    // constructors so the fixture and the class pin cannot drift apart
    // (the 12-10f constructor-generated-children discipline).

    #[cfg(target_arch = "x86_64")]
    fn iq4_bisect_counterexample_rows() -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
        use super::super::helpers::f32_to_f16;
        // IQ4_NL pair (see avx2_iq4_nl_lane_reassociation_counterexample
        // for the derivation): block A cancels exactly while spreading
        // +-8192*11300 across lanes 0/1; block B carries the lane-0 1.0.
        let mut a_qs = [0u8; 16];
        a_qs[0] = 0x0F;
        a_qs[4] = 0x0F;
        let mut a_act = [0i8; 32];
        a_act[0] = 100;
        a_act[4] = -100;
        let nl_x = [
            BlockIQ4NL {
                d: f32_to_f16(8192.0),
                qs: a_qs,
            },
            BlockIQ4NL {
                d: f32_to_f16(1.0),
                qs: [0x08, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            },
        ];
        let nl_y = [
            BlockQ8_0 {
                d: f32_to_f16(1.0),
                qs: a_act,
            },
            BlockQ8_0 {
                d: f32_to_f16(1.0),
                qs: {
                    let mut b = [0i8; 32];
                    b[0] = 1;
                    b
                },
            },
        ];
        // IQ4_XS pair (see avx2_iq4_xs_subblock_fold_counterexample):
        // raw scale 33 -> ls-32 = +1, same lane construction.
        let scales_l = [0x01u8, 0, 0, 0];
        let scales_h = 0x0002u16;
        let mut xs_a_qs = [0u8; 128];
        xs_a_qs[0] = 0x0F;
        xs_a_qs[4] = 0x0F;
        let mut xs_a_act = [0i8; 256];
        xs_a_act[0] = 100;
        xs_a_act[4] = -100;
        let mut xs_b_qs = [0u8; 128];
        xs_b_qs[0] = 0x08;
        let mut xs_b_act = [0i8; 256];
        xs_b_act[0] = 1;
        let xs_x = [
            BlockIQ4XS {
                d: f32_to_f16(8192.0),
                scales_h,
                scales_l,
                qs: xs_a_qs,
            },
            BlockIQ4XS {
                d: f32_to_f16(1.0),
                scales_h,
                scales_l,
                qs: xs_b_qs,
            },
        ];
        let xs_y = [
            BlockQ8K {
                d: 1.0,
                qs: xs_a_act,
                bsums: [0i16; 16],
            },
            BlockQ8K {
                d: 1.0,
                qs: xs_b_act,
                bsums: [0i16; 16],
            },
        ];
        fn as_bytes<T>(blocks: &[T]) -> Vec<u8> {
            unsafe {
                std::slice::from_raw_parts(
                    blocks.as_ptr() as *const u8,
                    blocks.len() * std::mem::size_of::<T>(),
                )
                .to_vec()
            }
        }
        (
            as_bytes(&nl_x),
            as_bytes(&nl_y),
            as_bytes(&xs_x),
            as_bytes(&xs_y),
        )
    }

    #[cfg(target_arch = "x86_64")]
    fn iq4_bisect_child_check(tag: &str) {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            eprintln!("SKIP {tag}: host lacks AVX2+FMA");
            return;
        }
        let (nl_x, nl_y, xs_x, xs_y) = iq4_bisect_counterexample_rows();
        let bisected = std::env::var("TEMPURA_NO_AVX2_IQ4")
            .map(|v| v != "0")
            .unwrap_or(false);
        // The counterexamples: scalar arms 1.0, AVX2 arms 0.0 (bitwise).
        let expected = if bisected { 1.0f32 } else { 0.0f32 };
        let other = if bisected { 0.0f32 } else { 1.0f32 };
        assert_ne!(
            expected.to_bits(),
            other.to_bits(),
            "{tag}: non-vacuity -- the two arms' CE values must differ"
        );
        let mut r = 0.0f32;
        super::vec_dot_best(64, &mut r, &nl_x, &nl_y, GgmlType::IQ4NL);
        assert_eq!(r.to_bits(), expected.to_bits(), "{tag}: IQ4NL arm got {r}");
        let mut r = 0.0f32;
        super::vec_dot_best(512, &mut r, &xs_x, &xs_y, GgmlType::IQ4XS);
        assert_eq!(r.to_bits(), expected.to_bits(), "{tag}: IQ4XS arm got {r}");
        eprintln!("{tag}: both IQ4 arms produced {expected} (bisected={bisected})");
    }

    /// Child half of `iq4_bisect_reaches_scalar_arm`; also a live
    /// regression test of the DEFAULT (AVX2) arms under a plain suite run.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn iq4_bisect_child() {
        iq4_bisect_child_check("iq4-bisect-child");
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn iq4_bisect_reaches_scalar_arm() {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            eprintln!("SKIP: host lacks AVX2+FMA -- IQ4 bisect pair cannot run");
            return;
        }
        let exe = std::env::current_exe().expect("test binary path");
        let child_name = "ggml::mul_mat::tests::iq4_bisect_child";
        for (env_set, tag) in [(true, "iq4-bisected"), (false, "iq4-default")] {
            let mut cmd = std::process::Command::new(&exe);
            cmd.args(["--exact", child_name, "--nocapture", "--test-threads=1"]);
            if env_set {
                cmd.env("TEMPURA_NO_AVX2_IQ4", "1");
            } else {
                cmd.env_remove("TEMPURA_NO_AVX2_IQ4");
            }
            let out = cmd.output().expect("spawn test binary");
            assert!(
                out.status.success(),
                "{tag} child failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    /// The Q6_K counterexample rows in the MIXED-TWIN form (wave-1 step 7):
    /// vec_dot_best's Q6K arm calls the raw `vec_dot_q6_k_q8_k_avx2`
    /// directly (runtime-detected, NOT the vnni-probed dispatch -- whose
    /// vnni arm this host would otherwise route), so the scalar/AVX2
    /// pair discriminates 1.0/0.0 (see
    /// vec_dot_avx2::tests::avx2_q6_k_lane_reassociation_counterexample).
    #[cfg(target_arch = "x86_64")]
    fn q6k_bisect_counterexample_rows() -> (Vec<u8>, Vec<u8>) {
        let f16 = |v: f32| f32_to_f16(v);
        // Block A: sc0=1; elements 0/8 carry values +28/-28 against
        // activations +127 -> the twin's AVX2 lanes 0/4 at +-65536*3556,
        // the scalar lane 0 cancels exactly.
        let mut a_ql = [0u8; 128];
        a_ql[0] = 0x0C;
        a_ql[8] = 0x04;
        let mut a_qh = [0u8; 64];
        a_qh[0] = 0x03;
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
        a_act[8] = 127;
        let act_a = BlockQ8K {
            d: 65536.0,
            qs: a_act,
            bsums: [0i16; 16],
        };
        // Block B: single lane-0 term of 1 (element 0 value +1 = code 33).
        let mut b_ql = [0u8; 128];
        b_ql[0] = 0x01;
        let mut b_qh = [0u8; 64];
        b_qh[0] = 0x02;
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
        fn as_bytes<T>(blocks: &[T]) -> Vec<u8> {
            unsafe {
                std::slice::from_raw_parts(
                    blocks.as_ptr() as *const u8,
                    blocks.len() * std::mem::size_of::<T>(),
                )
                .to_vec()
            }
        }
        (
            as_bytes(&[block_a, block_b]),
            as_bytes(&[act_a, act_b]),
        )
    }

    /// Child half of `q6k_dot_bisect_reaches_scalar_arm` (the step-5
    /// pattern): drives the counterexample rows through the PRODUCTION
    /// vec_dot_best seam (n=512, Q6K). Bisected -> the SCALAR registry
    /// arm's 1.0; default -> the raw AVX2 twin's 0.0 -- a wrong-arm
    /// answer cannot pass either child. Under a plain full-suite run it
    /// asserts the DEFAULT arm -- a live seam regression test.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn q6k_dot_bisect_child() {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            eprintln!("SKIP q6k-bisect-child: host lacks AVX2+FMA");
            return;
        }
        let (w, a) = q6k_bisect_counterexample_rows();
        let bisected = std::env::var("TEMPURA_NO_AVX2_Q6K")
            .map(|v| v != "0")
            .unwrap_or(false);
        let expected = if bisected { 1.0f32 } else { 0.0f32 };
        let mut r = 0.0f32;
        super::vec_dot_best(512, &mut r, &w, &a, GgmlType::Q6K);
        assert_eq!(
            r.to_bits(),
            expected.to_bits(),
            "q6k-bisect-child: vec_dot_best Q6K arm got {r} (bisected={bisected})"
        );
        eprintln!("q6k-bisect-child: Q6K arm produced {expected} (bisected={bisected})");
    }

    // -- Wave-1 step 8: the Q4K arm (vec_dot_best) child pair ----------------

    /// The Q4_K lane-CE rows in the raw-twin form (vec_dot_best's Q4K
    /// arm calls the raw `vec_dot_q4_k_q8_k_avx2` directly,
    /// runtime-detected -- NOT the vnni-probed dispatch whose vnni
    /// arm this host would otherwise route): scalar 1.0, twin 0.0.
    #[cfg(target_arch = "x86_64")]
    fn q4k_bisect_counterexample_rows() -> (Vec<u8>, Vec<u8>) {
        let mk_w = |nib0: u8, nib8: u8| {
            let mut qs = [0u8; 128];
            qs[0] = nib0; // element 0: low nibble
            qs[8] = nib8; // element 8: low nibble of byte 8
            BlockQ4K {
                d: f32_to_f16(1.0),
                dmin: f32_to_f16(0.0),
                scales: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                qs,
            }
        };
        let mk_a = |d: f32, s0: i8, s8: i8| {
            let mut act = [0i8; 256];
            act[0] = 127 * s0;
            act[8] = 127 * s8;
            let mut bsums = [0i16; 16];
            bsums[0] = (127 * (s0 as i32 + s8 as i32)) as i16;
            BlockQ8K {
                d,
                qs: act,
                bsums,
            }
        };
        let mut mk_a1 = || {
            let mut act = [0i8; 256];
            act[0] = 1;
            let mut bsums = [0i16; 16];
            bsums[0] = 1;
            BlockQ8K {
                d: 1.0,
                qs: act,
                bsums,
            }
        };
        let w = [mk_w(7, 7), mk_w(1, 0), mk_w(7, 7)];
        let a = [mk_a(18944.0, 1, -1), mk_a1(), mk_a(18944.0, -1, 1)];
        fn as_bytes<T>(blocks: &[T]) -> Vec<u8> {
            unsafe {
                std::slice::from_raw_parts(
                    blocks.as_ptr() as *const u8,
                    blocks.len() * std::mem::size_of::<T>(),
                )
                .to_vec()
            }
        }
        (as_bytes(&w), as_bytes(&a))
    }

    /// Child half of `q4k_dot_bisect_reaches_scalar_arm` (the step-5/7
    /// pattern): drives the CE rows through the PRODUCTION vec_dot_best
    /// seam (n=768, Q4K). Bisected -> the SCALAR registry arm's 1.0;
    /// default -> the raw AVX2 twin's 0.0. Under a plain full-suite run
    /// it asserts the DEFAULT arm -- a live seam regression test.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn q4k_dot_bisect_child() {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            eprintln!("SKIP q4k-bisect-child: host lacks AVX2+FMA");
            return;
        }
        let (w, a) = q4k_bisect_counterexample_rows();
        let bisected = std::env::var("TEMPURA_NO_AVX2_Q4K")
            .map(|v| v != "0")
            .unwrap_or(false);
        let expected = if bisected { 1.0f32 } else { 0.0f32 };
        let mut r = 0.0f32;
        super::vec_dot_best(768, &mut r, &w, &a, GgmlType::Q4K);
        assert_eq!(
            r.to_bits(),
            expected.to_bits(),
            "q4k-bisect-child: vec_dot_best Q4K arm got {r} (bisected={bisected})"
        );
        eprintln!("q4k-bisect-child: Q4K arm produced {expected} (bisected={bisected})");
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn q4k_dot_bisect_reaches_scalar_arm() {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            eprintln!("SKIP: host lacks AVX2+FMA -- q4k bisect pair cannot run");
            return;
        }
        let exe = std::env::current_exe().expect("test binary path");
        let child_name = "ggml::mul_mat::tests::q4k_dot_bisect_child";
        for (env_set, tag) in [(true, "bisected"), (false, "default")] {
            let mut cmd = std::process::Command::new(&exe);
            cmd.args(["--exact", child_name, "--nocapture", "--test-threads=1"]);
            if env_set {
                cmd.env("TEMPURA_NO_AVX2_Q4K", "1");
            } else {
                cmd.env_remove("TEMPURA_NO_AVX2_Q4K");
            }
            let out = cmd.output().expect("spawn test binary");
            assert!(
                out.status.success(),
                "{tag} child failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn q6k_dot_bisect_reaches_scalar_arm() {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            eprintln!("SKIP: host lacks AVX2+FMA -- q6k bisect pair cannot run");
            return;
        }
        let exe = std::env::current_exe().expect("test binary path");
        let child_name = "ggml::mul_mat::tests::q6k_dot_bisect_child";
        for (env_set, tag) in [(true, "bisected"), (false, "default")] {
            let mut cmd = std::process::Command::new(&exe);
            cmd.args(["--exact", child_name, "--nocapture", "--test-threads=1"]);
            if env_set {
                cmd.env("TEMPURA_NO_AVX2_Q6K", "1");
            } else {
                cmd.env_remove("TEMPURA_NO_AVX2_Q6K");
            }
            let out = cmd.output().expect("spawn test binary");
            assert!(
                out.status.success(),
                "{tag} child failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    /// The q5_k bisect pair's counterexample rows (the quants_llama
    /// avx2_q5_k_lane_reassociation_counterexample data verbatim: scalar
    /// 1.0 vs AVX2 0.0, bitwise).
    fn q5k_bisect_counterexample_rows() -> (Vec<u8>, Vec<u8>) {
        let f16 = |v: f32| half::f16::from_f32(v).to_bits();
        let mut a_qs = [0u8; 128];
        a_qs[0] = 28;
        a_qs[4] = 28;
        let mut a_qh = [0u8; 32];
        a_qh[0] = 0x01;
        a_qh[4] = 0x01;
        let block_a = BlockQ5K {
            d: f16(8192.0),
            dmin: f16(0.0),
            scales: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            qh: a_qh,
            qs: a_qs,
        };
        let mut a_act = [0i8; 256];
        a_act[0] = 127;
        a_act[4] = -127;
        let act_a = BlockQ8K {
            d: 1.0,
            qs: a_act,
            bsums: [0i16; 16],
        };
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
        fn as_bytes<T>(blocks: &[T]) -> Vec<u8> {
            unsafe {
                std::slice::from_raw_parts(
                    blocks.as_ptr() as *const u8,
                    blocks.len() * std::mem::size_of::<T>(),
                )
                .to_vec()
            }
        }
        (as_bytes(&[block_a, block_b]), as_bytes(&[act_a, act_b]))
    }

    /// Child half of `q5k_dot_bisect_reaches_scalar_arm` (the step-5/7
    /// pattern, the IQ-2b round-1 Q5K dispatch arm): bisected -> the
    /// SCALAR registry arm's 1.0; default -> the AVX2 body's 0.0.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn q5k_dot_bisect_child() {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            eprintln!("SKIP q5k-bisect-child: host lacks AVX2+FMA");
            return;
        }
        let (w, a) = q5k_bisect_counterexample_rows();
        let bisected = std::env::var("TEMPURA_NO_AVX2_Q5K")
            .map(|v| v != "0")
            .unwrap_or(false);
        let expected = if bisected { 1.0f32 } else { 0.0f32 };
        let mut r = 0.0f32;
        super::vec_dot_best(512, &mut r, &w, &a, GgmlType::Q5K);
        assert_eq!(
            r.to_bits(),
            expected.to_bits(),
            "q5k-bisect-child: vec_dot_best Q5K arm got {r} (bisected={bisected})"
        );
        eprintln!("q5k-bisect-child: Q5K arm produced {expected} (bisected={bisected})");
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn q5k_dot_bisect_reaches_scalar_arm() {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            eprintln!("SKIP: host lacks AVX2+FMA -- q5k bisect pair cannot run");
            return;
        }
        let exe = std::env::current_exe().expect("test binary path");
        let child_name = "ggml::mul_mat::tests::q5k_dot_bisect_child";
        for (env_set, tag) in [(true, "bisected"), (false, "default")] {
            let mut cmd = std::process::Command::new(&exe);
            cmd.args(["--exact", child_name, "--nocapture", "--test-threads=1"]);
            if env_set {
                cmd.env("TEMPURA_NO_AVX2_Q5K", "1");
            } else {
                cmd.env_remove("TEMPURA_NO_AVX2_Q5K");
            }
            let out = cmd.output().expect("spawn test binary");
            assert!(
                out.status.success(),
                "{tag} child failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn avx2_dot_bisect_reaches_scalar_arm() {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            eprintln!("SKIP: host lacks AVX2+FMA -- bisect pair cannot run");
            return;
        }
        let exe = std::env::current_exe().expect("test binary path");
        let child_name = "ggml::mul_mat::tests::avx2_dot_bisect_child";
        for (env_set, tag) in [(true, "bisected"), (false, "default")] {
            let mut cmd = std::process::Command::new(&exe);
            cmd.args(["--exact", child_name, "--nocapture", "--test-threads=1"]);
            if env_set {
                cmd.env("TEMPURA_NO_AVX2_DOT", "1");
            } else {
                cmd.env_remove("TEMPURA_NO_AVX2_DOT");
            }
            let out = cmd.output().expect("spawn test binary");
            assert!(
                out.status.success(),
                "{tag} child failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }
}


#[cfg(kani)]
mod kani_proofs {
    #[kani::proof]
    fn weight_row_bytes_no_overflow() {
        let k: usize = kani::any();
        kani::assume(k > 0 && k <= 4096);
        kani::assume(k % 256 == 0);
        // Q4K: block_size=256, type_size=144
        let block_size = 256usize;
        let type_size = 144usize;
        let nb = k / block_size;
        let row_bytes = nb.checked_mul(type_size);
        assert!(row_bytes.is_some());
        let row_bytes = row_bytes.unwrap();
        assert!(row_bytes <= k);
    }

    #[kani::proof]
    fn dst_index_in_bounds() {
        let m: usize = kani::any();
        let n: usize = kani::any();
        kani::assume(m > 0 && m <= 8);
        kani::assume(n > 0 && n <= 8);
        let total = m * n;
        let row: usize = kani::any();
        let col: usize = kani::any();
        kani::assume(row < m && col < n);
        let idx = row * n + col;
        assert!(idx < total);
    }

    // Wave-1 step 10: the flat-index decomposition the m>1 / preq par_run
    // closures use (row = idx/n, col = idx%n) -- the INVERSE direction of
    // dst_index_in_bounds, and the bounded twin of the Verus proof
    // flat_index_decomposition_roundtrip (verus-verified/src/matmul.rs).
    #[kani::proof]
    fn flat_index_decomposition_roundtrip() {
        let m: usize = 8;
        let n: usize = 8;
        let idx: usize = kani::any();
        kani::assume(idx < m * n);
        let row = idx / n;
        let col = idx % n;
        assert!(row < m);
        assert!(col < n);
        assert!(row * n + col == idx);
    }

    // Every raw offset expression in the par_run closures stays inside the
    // slice lengths the entry asserts pin (src0 == n*weight_row_bytes,
    // act_quantized == m*act_row_bytes, dst == m*n), fixed k=256 with the
    // Q4K/Q8_K row geometry.
    #[kani::proof]
    fn par_run_pointer_offsets_in_bounds() {
        let k: usize = 256;
        let weight_row_bytes: usize = (k / 256) * 144; // Q4K
        let act_row_bytes: usize = (k / 256) * 292; // Q8_K
        let m: usize = kani::any();
        let n: usize = kani::any();
        kani::assume(m > 0 && m <= 4);
        kani::assume(n > 0 && n <= 4);
        let idx: usize = kani::any();
        kani::assume(idx < m * n);
        let row = idx / n;
        let col = idx % n;
        assert!(col * weight_row_bytes + weight_row_bytes <= n * weight_row_bytes);
        assert!(row * act_row_bytes + act_row_bytes <= m * act_row_bytes);
        assert!(row * n + col < m * n);
    }
}
