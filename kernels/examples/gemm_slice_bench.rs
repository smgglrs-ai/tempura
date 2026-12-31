//! The IQ-3 GEMM-slice bench: the synthetic tiled-vs-stock A/B per
//! format (the honest measurement when no model on the box carries
//! grid-format tensors — the IQ-2a slice discipline). Drives the
//! PRODUCTION seam `ggml::mul_mat::mul_mat_q` so the standing bisect
//! envs arm it for free:
//!
//!   default                    -> the tiled arm chain (vnni | avx2)
//!   TEMPURA_NO_TILED_AVX512=1  -> avx2
//!   TEMPURA_NO_TILED_MM=1      -> the stock per-element path
//!
//! Weights are random VALID format bytes (all grid tables are
//! all-entries-defined — the IQ-0 no-panic harnesses pin it; the d field
//! is set to a controlled f16 so outputs stay finite), activations are
//! seeded-random f32 quantized to q8_K inside the seam. Deterministic:
//! seeded RNG, a printed dst checksum + NaN count per arm so the arms
//! are comparable for class (the band table tests pin the band itself).
//!
//! Usage: `cargo run --release -p tempura-kernels --example gemm_slice_bench
//!         -- [m] [n] [k] [reps]` (defaults 512, 4096, 4096, 3; runs
//! every landed format at the given shape).

use rand::{Rng, SeedableRng};
use std::time::Instant;
use tempura_kernels::ggml::blocks::*;
use tempura_kernels::ggml::mul_mat::mul_mat_q;
use tempura_kernels::ggml::GgmlType;

fn d16(rng: &mut impl rand::Rng) -> u16 {
    // f16 in (0.05, 0.55): finite, avoids NaN/Inf outputs
    tempura_kernels::ggml::helpers::f32_to_f16(0.05 + rng.random::<f32>() * 0.5)
}

macro_rules! fmt_bench {
    ($name:expr, $ggml:expr, $blk:ty, $n:expr, $k:expr, $m:expr, $reps:expr) => {{
        let kblocks = $k / 256;
        let mut rng = rand::rngs::StdRng::seed_from_u64(0xC0FFEE + $n as u64);
        let mut w: Vec<u8> = Vec::with_capacity($n * kblocks * std::mem::size_of::<$blk>());
        for _ in 0..$n * kblocks {
            let mut blk: $blk = unsafe { std::mem::zeroed() };
            let d = d16(&mut rng);
            unsafe {
                let p = &mut blk as *mut $blk as *mut u8;
                std::ptr::write_unaligned(p as *mut u16, d);
                for b in 2..std::mem::size_of::<$blk>() {
                    *p.add(b) = rng.random::<u8>();
                }
            }
            w.extend_from_slice(unsafe {
                std::slice::from_raw_parts(
                    &blk as *const $blk as *const u8,
                    std::mem::size_of::<$blk>(),
                )
            });
        }
        let mut rng2 = rand::rngs::StdRng::seed_from_u64(0xBADF00D);
        let acts: Vec<f32> = (0..$m * $k)
            .map(|_| rng2.random::<f32>() * 2.0 - 1.0)
            .collect();
        let mut dst = vec![0.0f32; $m * $n];
        // warmup (pool spin-up + allocator steady state)
        mul_mat_q($ggml, &w, &acts, &mut dst, $m, $n, $k);
        let mut best = f64::INFINITY;
        let mut med = f64::INFINITY;
        let mut times = Vec::with_capacity($reps);
        for _ in 0..$reps {
            let t = Instant::now();
            mul_mat_q($ggml, &w, &acts, &mut dst, $m, $n, $k);
            let el = t.elapsed().as_secs_f64();
            times.push(el);
            best = best.min(el);
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        med = times[times.len() / 2];
        let nan = dst.iter().filter(|v| v.is_nan()).count();
        // checksum: f64 sum of bits-stable f32 partials
        let ck: u64 = dst.iter().map(|v| (v * 1e6).round() as i64 as u64).fold(0u64, |a, b| a.wrapping_add(b));
        let bytes = ($n as f64) * ($k as f64) * std::mem::size_of::<$blk>() as f64 / 256.0;
        println!(
            "{:8} m={:4} n={:5} k={:5}  med {:8.1} ms  best {:8.1} ms  w {:.2} GiB  nan={}  ck={:016x}",
            $name, $m, $n, $k, med * 1e3, best * 1e3, bytes / (1 << 30) as f64, nan, ck
        );
    }};
}

/// The K-quant bench arm (IQ-3b): typed block construction (d AND dmin
/// controlled -- the raw-bytes trick leaves the min-bearing formats' dmin
/// a random u16 with NaN/Inf classes). Random scale/codes bytes are
/// all-valid per the IQ-0 discipline (the 6-bit packed decode handles
/// any byte; Q6K's sign-extended int8 scales too).
macro_rules! kq_bench {
    ($name:expr, $ggml:expr, $blk:ty, $mk:expr, $n:expr, $k:expr, $m:expr, $reps:expr) => {{
        let kblocks = $k / 256;
        let mut rng = rand::rngs::StdRng::seed_from_u64(0xC0FFEE + $n as u64);
        let mut w: Vec<u8> = Vec::with_capacity($n * kblocks * std::mem::size_of::<$blk>());
        for _ in 0..$n * kblocks {
            let blk: $blk = $mk(&mut rng);
            w.extend_from_slice(unsafe {
                std::slice::from_raw_parts(
                    &blk as *const $blk as *const u8,
                    std::mem::size_of::<$blk>(),
                )
            });
        }
        let mut rng2 = rand::rngs::StdRng::seed_from_u64(0xBADF00D);
        let acts: Vec<f32> = (0..$m * $k)
            .map(|_| rng2.random::<f32>() * 2.0 - 1.0)
            .collect();
        let mut dst = vec![0.0f32; $m * $n];
        mul_mat_q($ggml, &w, &acts, &mut dst, $m, $n, $k);
        let mut best = f64::INFINITY;
        let mut times = Vec::with_capacity($reps);
        for _ in 0..$reps {
            let t = Instant::now();
            mul_mat_q($ggml, &w, &acts, &mut dst, $m, $n, $k);
            let el = t.elapsed().as_secs_f64();
            times.push(el);
            best = best.min(el);
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = times[times.len() / 2];
        let nan = dst.iter().filter(|v| v.is_nan()).count();
        let ck: u64 = dst.iter().map(|v| (v * 1e6).round() as i64 as u64).fold(0u64, |a, b| a.wrapping_add(b));
        let bytes = ($n as f64) * ($k as f64) * std::mem::size_of::<$blk>() as f64 / 256.0;
        println!(
            "{:8} m={:4} n={:5} k={:5}  med {:8.1} ms  best {:8.1} ms  w {:.2} GiB  nan={}  ck={:016x}",
            $name, $m, $n, $k, med * 1e3, best * 1e3, bytes / (1 << 30) as f64, nan, ck
        );
    }};
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let m: usize = args.get(1).map(|s| s.parse().unwrap()).unwrap_or(512);
    let n: usize = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(4096);
    let k: usize = args.get(3).map(|s| s.parse().unwrap()).unwrap_or(4096);
    let reps: usize = args.get(4).map(|s| s.parse().unwrap()).unwrap_or(3);
    assert!(k % 256 == 0, "k must be % 256 (the tiled gate)");
    println!(
        "gemm_slice_bench: arms via env (default={:?}, NO_TILED_AVX512, NO_TILED_MM)",
        [
            std::env::var("TEMPURA_NO_TILED_MM").is_err(),
            std::env::var("TEMPURA_NO_TILED_AVX512").is_err()
        ]
    );
    for (n_sh, k_sh) in [(n, k), (if n == 4096 { 14336 } else { n }, k)] {
        fmt_bench!("iq4_xs", GgmlType::IQ4XS, BlockIQ4XS, n_sh, k_sh, m, reps);
        fmt_bench!(
            "iq2_xxs",
            GgmlType::IQ2XXS,
            BlockIQ2XXS,
            n_sh,
            k_sh,
            m,
            reps
        );
        fmt_bench!("iq2_xs", GgmlType::IQ2XS, BlockIQ2XS, n_sh, k_sh, m, reps);
        fmt_bench!("iq2_s", GgmlType::IQ2S, BlockIQ2S, n_sh, k_sh, m, reps);
        fmt_bench!(
            "iq3_xxs",
            GgmlType::IQ3XXS,
            BlockIQ3XXS,
            n_sh,
            k_sh,
            m,
            reps
        );
        fmt_bench!("iq3_s", GgmlType::IQ3S, BlockIQ3S, n_sh, k_sh, m, reps);
        kq_bench!(
            "q4_k",
            GgmlType::Q4K,
            BlockQ4K,
            |rng: &mut rand::rngs::StdRng| BlockQ4K {
                d: d16(rng),
                dmin: d16(rng),
                scales: std::array::from_fn(|_| rng.random::<u8>()),
                qs: std::array::from_fn(|_| rng.random::<u8>()),
            },
            n_sh,
            k_sh,
            m,
            reps
        );
        kq_bench!(
            "q5_k",
            GgmlType::Q5K,
            BlockQ5K,
            |rng: &mut rand::rngs::StdRng| BlockQ5K {
                d: d16(rng),
                dmin: d16(rng),
                scales: std::array::from_fn(|_| rng.random::<u8>()),
                qh: std::array::from_fn(|_| rng.random::<u8>()),
                qs: std::array::from_fn(|_| rng.random::<u8>()),
            },
            n_sh,
            k_sh,
            m,
            reps
        );
        kq_bench!(
            "q6_k",
            GgmlType::Q6K,
            BlockQ6K,
            |rng: &mut rand::rngs::StdRng| BlockQ6K {
                d: d16(rng),
                ql: std::array::from_fn(|_| rng.random::<u8>()),
                qh: std::array::from_fn(|_| rng.random::<u8>()),
                scales: std::array::from_fn(|_| rng.random::<u8>() as i8),
            },
            n_sh,
            k_sh,
            m,
            reps
        );
    }
}
