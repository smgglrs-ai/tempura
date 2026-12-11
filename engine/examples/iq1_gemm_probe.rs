//! IQ-1 rung attribution probe: time `ggml::mul_mat::mul_mat_q` on the
//! Qwen3.6-27B-IQ4_XS projection shapes with the tiled driver on (default)
//! and off (TEMPURA_NO_TILED_MM), so the pp512 residual decomposes into
//! GEMM time vs non-GEMM engine paths. Throwaway diagnostics (the round's
//! "find out why" leg); build with
//! `cargo build --release -p tempura-engine --example iq1_gemm_probe`.

use rand::{Rng, SeedableRng};
use std::time::Instant;
use tempura_kernels::ggml::mul_mat::mul_mat_q;
use tempura_kernels::ggml::{blocks::BlockIQ4XS, GgmlType};

fn make_iq4xs(n: usize, k: usize, seed: u64) -> Vec<u8> {
    let kblocks = k / 256;
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut out = Vec::with_capacity(n * kblocks * 136);
    for _ in 0..n * kblocks {
        let blk = BlockIQ4XS {
            d: tempura_kernels::ggml::helpers::f32_to_f16(0.05 + rng.random::<f32>() * 0.5),
            scales_h: rng.random::<u16>(),
            scales_l: std::array::from_fn(|_| rng.random::<u8>()),
            qs: std::array::from_fn(|_| rng.random::<u8>()),
        };
        out.extend_from_slice(unsafe {
            std::slice::from_raw_parts(
                &blk as *const BlockIQ4XS as *const u8,
                std::mem::size_of::<BlockIQ4XS>(),
            )
        });
    }
    out
}

fn probe(m: usize, n: usize, k: usize) {
    let w = make_iq4xs(n, k, 42 + n as u64);
    let acts: Vec<f32> = (0..m * k)
        .map(|i| ((i as i64 * 2654435761).rem_euclid(65521) as f32 / 65521.0) - 0.5)
        .collect();
    let mut dst = vec![0.0f32; m * n];
    // warmup (JIT-less but cache/allocator warm; incl. the thread-local ws)
    mul_mat_q(GgmlType::IQ4XS, &w, &acts, &mut dst, m, n, k);
    let t0 = Instant::now();
    let reps = 3;
    for _ in 0..reps {
        mul_mat_q(GgmlType::IQ4XS, &w, &acts, &mut dst, m, n, k);
    }
    let dt = t0.elapsed().as_secs_f64() / reps as f64;
    let macs = m as f64 * n as f64 * k as f64;
    println!(
        "shape m={m} n={n} k={k}: {dt:.3}s  {macs:.3} GMAC  {:.2} GMAC/s  tiled={}:: {}",
        macs / dt / 1e9,
        std::env::var("TEMPURA_NO_TILED_MM").is_err(),
        dst[0]
    );
}

fn main() {
    println!(
        "pool threads: {}",
        tempura_kernels::inference_pool::n_threads()
    );
    // Qwen3.6-27B-IQ4_XS projection classes (hidden 5120):
    // in/out proj 5120x5120, FFN gate/up 5120 -> ffn, down ffn -> 5120.
    // FFN intermediate from the GGUF record; sweep the two classes.
    for (m, n, k) in [
        (512usize, 5120usize, 5120usize),
        (512, 15360, 5120),
        (512, 5120, 15360),
        (512, 8960, 5120),
    ] {
        probe(m, n, k);
    }
}
