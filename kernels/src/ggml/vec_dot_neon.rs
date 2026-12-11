//! aarch64 NEON + dotprod (SDOT) kernels for the ggml quantized vec-dot.
//!
//! Motivation (2026-12-01, GB10 aarch64 perf hunt): `vec_dot_best` only had
//! x86_64/AVX2 dispatch, so every aarch64 host ran the scalar `vec_dot`
//! fallback. On the GB10 (Cortex-A725, 20 cores) the host-bridged hybrid
//! attention sublayers (Bonsai Q2_0 q/k/v/o projections) were measured at
//! ~0.85 GB/s of weight traffic through the scalar Q2_0 x Q8_0 dot --
//! ~91 ms/token for the 8 attention layers, the dominant share of the
//! decode regression.
//!
//! Numerics contract: the SDOT accumulations are EXACT integer arithmetic
//! (`sum c_i * q_i` and `sum q_i` are order-independent in i32), and the
//! f32 epilogue keeps the scalar path's exact operation order (ggml's
//! generic form: per-block `sumi += d1 * sumi_block` over the two halves,
//! then `sumf += d0 * sumi`), so the NEON path is BIT-IDENTICAL to
//! `vec_dot_q2_0_q8_0`. That is what lets it drop in under the engine's
//! determinism/fingerprint guarantees without a quality-gate round.

use super::blocks::BlockQ8_0;
use super::helpers::f16_to_f32;

/// Upstream ggml Q2_0 x Q8_0 dot (QK=64, 18 B/block; value = (code-1)*d),
/// NEON dotprod implementation. Bit-identical to the scalar reference
/// `vec_dot_q2_0_q8_0` (see module docs).
///
/// Requires `dotprod` at runtime (ARMv8.2); callers must gate on
/// `is_aarch64_feature_detected!("dotprod")`.
///
/// # Safety
/// `x` must hold `n / 64 * 18` readable bytes and `y` `n / 32` Q8_0 blocks;
/// `n` must be a multiple of 64.
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn vec_dot_q2_0_q8_0_neon(n: usize, x: &[u8], y: &[BlockQ8_0]) -> f32 {
    use std::arch::aarch64::*;
    const QK: usize = 64;
    const BLOCK_BYTES: usize = 2 + QK / 4; // 18
    debug_assert_eq!(n % QK, 0);
    let nb = n / QK;
    debug_assert!(x.len() >= nb * BLOCK_BYTES);
    debug_assert!(y.len() >= nb * 2);

    let mut sumf = 0.0f32;
    for i in 0..nb {
        let off = i * BLOCK_BYTES;
        let d0 = f16_to_f32(u16::from_le_bytes([x[off], x[off + 1]]));
        let qs = x.as_ptr().add(off + 2); // 16 bytes: 64 2-bit codes
                                          // ggml op order: ONE f32 accumulator
                                          // per block; each Q8_0 half contributes
                                          // `sumi += d1 * sumi_block`.
        let mut sumi = 0.0f32;
        for half in 0..2 {
            let yb = &y[i * 2 + half];
            let d1 = f16_to_f32(yb.d);
            // 8 code bytes cover this half's 32 elements; element jj lives
            // in byte jj/4 at bit-pair (jj%4)*2.
            let codes: uint8x8_t = vld1_u8(qs.add(half * 8));
            // De-interleave the 32 q8 values into the four stride-4 lanes
            // matching bit-pair positions s = 0..4.
            let q8 = vld4_u8(yb.qs.as_ptr() as *const u8);
            let q8v = [q8.0, q8.1, q8.2, q8.3];
            let mut acc: int32x2_t = vdup_n_s32(0);
            let mut sumq: i64 = 0;
            for s in 0..4 {
                // codes for bit-pair position s: (byte >> 2s) & 3
                let shifted = match s {
                    0 => codes,
                    1 => vshr_n_u8(codes, 2),
                    2 => vshr_n_u8(codes, 4),
                    _ => vshr_n_u8(codes, 6),
                };
                let c = vand_u8(shifted, vdup_n_u8(3));
                let qv = q8v[s];
                acc = vdot_s32(acc, vreinterpret_s8_u8(c), vreinterpret_s8_u8(qv));
                sumq += vaddlv_s8(vreinterpret_s8_u8(qv)) as i64;
            }
            // sumi_block = sum(codes * q8) - sum(q8) == sum((codes-1) * q8),
            // exactly the scalar reference's i32 accumulator.
            let sumi_block = vaddv_s32(acc).wrapping_sub(sumq as i32);
            sumi += d1 * sumi_block as f32;
        }
        sumf += d0 * sumi;
    }
    sumf
}

/// Runtime-gated wrapper: NEON dotprod when available, scalar otherwise.
pub fn vec_dot_q2_0_q8_0_best(n: usize, x: &[u8], y: &[BlockQ8_0]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: feature checked; slice bounds validated by the callee.
            return unsafe { vec_dot_q2_0_q8_0_neon(n, x, y) };
        }
    }
    super::vec_dot::vec_dot_q2_0_q8_0(n, x, y)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bit-identity vs the scalar reference on random blocks (the contract
    /// the engine's determinism guarantees depend on). Skipped on non-dotprod
    /// hosts (the NEON path would be unavailable).
    #[test]
    fn q2_0_neon_bit_identical_to_scalar() {
        #[cfg(target_arch = "aarch64")]
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            eprintln!("skipping: no dotprod");
            return;
        }
        let (x, y) = bench_blocks(4096, 0xDEAD_BEEF);
        #[cfg(target_arch = "aarch64")]
        {
            let neon = unsafe { vec_dot_q2_0_q8_0_neon(4096, &x, &y) };
            let scalar = super::super::vec_dot::vec_dot_q2_0_q8_0(4096, &x, &y);
            assert_eq!(neon.to_bits(), scalar.to_bits());
        }
    }

    fn bench_blocks(n: usize, seed: u64) -> (Vec<u8>, Vec<BlockQ8_0>) {
        let mut s = seed;
        let mut next = move || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 33) as u32
        };
        let nb = n / 64;
        let mut x = vec![0u8; nb * 18];
        for b in x.iter_mut() {
            *b = next() as u8;
        }
        let mut y = vec![
            BlockQ8_0 {
                d: 0,
                qs: [0i8; 32],
            };
            n / 32
        ];
        for yb in y.iter_mut() {
            yb.d = (next() & 0xFFFF) as u16;
            for q in yb.qs.iter_mut() {
                *q = next() as i8;
            }
        }
        (x, y)
    }

    /// Throughput micro-bench: scalar vs NEON single-thread Q2_0 dot rate.
    /// Run: cargo test -p tempura-kernels --release vecdot_bench -- --nocapture
    #[test]
    fn vecdot_bench() {
        let n = 2560usize;
        let (x, y) = bench_blocks(n, 42);
        let iters = 2000usize;

        let t0 = std::time::Instant::now();
        let mut acc = 0.0f32;
        for _ in 0..iters {
            acc += super::super::vec_dot::vec_dot_q2_0_q8_0(n, &x, &y);
        }
        let dt = t0.elapsed().as_secs_f64();
        let bytes = iters * (n / 64 * 18);
        println!(
            "scalar: {:.2} us/dot  {:.2} GB/s  (acc {acc})",
            dt / iters as f64 * 1e6,
            bytes as f64 / dt / 1e9
        );

        #[cfg(target_arch = "aarch64")]
        {
            let t0 = std::time::Instant::now();
            let mut acc = 0.0f32;
            for _ in 0..iters {
                acc += unsafe { vec_dot_q2_0_q8_0_neon(n, &x, &y) };
            }
            let dt = t0.elapsed().as_secs_f64();
            let bytes = iters * (n / 64 * 18);
            println!(
                "neon:   {:.2} us/dot  {:.2} GB/s  (acc {acc})",
                dt / iters as f64 * 1e6,
                bytes as f64 / dt / 1e9
            );
        }
    }

    /// Parallel dot bench: same dots as `vecdot_bench` but spread over the
    /// StaticPool at the real q_proj shape (n=8192 rows).
    #[test]
    fn vecdot_par_bench() {
        let k = 2560usize;
        let rows = 8192usize;
        // One weight row (18 B/block) per output, activations shared.
        // DISTINCT rows (random data): repeated identical rows would be
        // L1-resident and overstate throughput.
        let y = {
            let (_, y) = bench_blocks(k, 7);
            y
        };
        let weight_row_bytes = k / 64 * 18;
        let mut weights = vec![0u8; rows * weight_row_bytes];
        {
            let mut s = 0xC0FF_EE01u64;
            let mut next = move || {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (s >> 33) as u32
            };
            for b in weights.iter_mut() {
                *b = next() as u8;
            }
        }
        let mut out = vec![0.0f32; rows];
        let out_ptr = out.as_mut_ptr();
        let iters = 20usize;
        // warm
        unsafe {
            crate::inference_pool::par_run(rows, |s, e| {
                for col in s..e {
                    let w = &weights[col * weight_row_bytes..(col + 1) * weight_row_bytes];
                    *out_ptr.add(col) = super::vec_dot_q2_0_q8_0_best(k, w, &y);
                }
            });
        }
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            unsafe {
                crate::inference_pool::par_run(rows, |s, e| {
                    for col in s..e {
                        let w = &weights[col * weight_row_bytes..(col + 1) * weight_row_bytes];
                        *out_ptr.add(col) = super::vec_dot_q2_0_q8_0_best(k, w, &y);
                    }
                });
            }
        }
        let dt = t0.elapsed().as_secs_f64() / iters as f64;
        println!(
            "par dots: {:.2} ms per {}x{} -> {:.2} GB/s aggregate",
            dt * 1e3,
            rows,
            k,
            (rows * weight_row_bytes) as f64 / dt / 1e9
        );
    }

    /// StaticPool dispatch overhead micro-bench.
    #[test]
    fn parrun_bench() {
        let n = 1024usize;
        let iters = 1000usize;
        let sink = std::sync::atomic::AtomicUsize::new(0);
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            crate::inference_pool::par_run(n, |s, e| {
                sink.fetch_add(e - s, std::sync::atomic::Ordering::Relaxed);
            });
        }
        let dt = t0.elapsed().as_secs_f64();
        println!(
            "par_run dispatch: {:.1} us/call (n={n}, threads={})",
            dt / iters as f64 * 1e6,
            crate::inference_pool::n_threads()
        );
    }
}
