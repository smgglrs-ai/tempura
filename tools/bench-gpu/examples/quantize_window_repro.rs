//! quantize_window_repro -- the GB10 m>16 whole-window failure (issue #23
//! residual, bisected 2026-12-28) reduced to its mechanism: the COVERAGE of
//! `OxideQ4kGemv::quantize_q8_1_window`.
//!
//! The whole-window prefill arms (mma128 / mma128w / mmq) quantize their
//! activations through `quantize_q8_1_window`, whose host grid assumes the
//! PRODUCTION 8-lane `quantize_q8_1` (16 Q8 blocks per 128-thread CTA;
//! grid = ceil(blocks/16)). The stale pre-2026-11-28 oxide_q4k_gemv.ptx
//! embed (32-lane butterfly body, 4 Q8 blocks per CTA, no
//! `quantize_q8_1_verified` twin entry) under-launches that grid 4x: only
//! the first quarter of the Q8 blocks is written, the rest of the
//! zero-initialized x_qs/x_ds scratch is NEVER written, and every GEMM row
//! past the covered prefix consumes all-zero activations -> exactly the
//! probe's 48/64 (m=64) and 96/128 (m=128) bad-row signature, identical
//! max-rel-err across three otherwise-independent kernels.
//!
//! The probe's m<=16 whole-window arms PASS VACUOUSLY with the stale embed:
//! the preceding kpar8-batch arm quantizes the same scratch region via a
//! blocks/4 launch site (correct for the stale geometry) and the partial
//! whole-window rewrite lands on already-correct data. This repro gives
//! every shape a FRESH zeroed scratch, so the under-launch is visible at
//! m=16 too (covered prefix = m*k/4 elements = the first m/4 rows).
//!
//! With the production embed the coverage is 100% at every shape and no
//! GEMM row is all-zero.
//!
//! Run under BOTH embeds to see the flip:
//!   cargo build -p tempura-bench-gpu --release --example quantize_window_repro
//!   target/release/examples/quantize_window_repro

use std::sync::Arc;

use cuda_core::Stream;
use cutile::api;
use cutile::prelude::{DeviceOp, ToHostVec};
use cutile::tensor::Tensor;
use tempura_kernels::oxide_q4k_gemv_host::OxideQ4kGemv;

/// Deterministic xorshift RNG (no external crates) -- verbatim from
/// bench_probe_q4k_batch (low 32 bits of the state word).
struct Rng(u64);

impl Rng {
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x as u32
    }
    fn f32_in(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (self.next_u32() as f64 / u32::MAX as f64) as f32 * (hi - lo)
    }
}

/// Snap to exactly-representable f16 values -- verbatim from the probe.
fn f16_snap(v: f32) -> u16 {
    let scaled = (v * 2048.0).round() as i32;
    let sign = if scaled < 0 { 1u16 << 15 } else { 0 };
    sign | scaled.unsigned_abs() as u16
}

/// Build one native-GGUF Q4K block (36 u32) from random parameters --
/// verbatim from bench_probe_q4k_batch (f16-snapped d/dmin, 6-bit
/// cross-byte scale packing, raw nibbles).
fn build_block(rng: &mut Rng, out: &mut [u32]) {
    assert_eq!(out.len(), 36);
    let d = f16_snap(rng.f32_in(0.0005, 0.05));
    let dmin = f16_snap(rng.f32_in(0.0, 0.01));
    out[0] = d as u32 | ((dmin as u32) << 16);

    let mut sc = [0u8; 8];
    let mut mv = [0u8; 8];
    for i in 0..8 {
        sc[i] = (rng.next_u32() % 64) as u8;
        mv[i] = (rng.next_u32() % 64) as u8;
    }
    let mut q = [0u8; 12];
    for j in 0..4 {
        q[j] = (sc[j] & 0x3F) | ((sc[4 + j] & 0x30) << 2);
        q[4 + j] = (mv[j] & 0x3F) | ((mv[4 + j] & 0x30) << 2);
        q[8 + j] = (sc[4 + j] & 0xF) | ((mv[4 + j] & 0xF) << 4);
    }
    out[1] = u32::from_le_bytes([q[0], q[1], q[2], q[3]]);
    out[2] = u32::from_le_bytes([q[4], q[5], q[6], q[7]]);
    out[3] = u32::from_le_bytes([q[8], q[9], q[10], q[11]]);
    for w in 0..32usize {
        let mut word = 0u32;
        for j in 0..4usize {
            word |= ((rng.next_u32() & 0xFF) as u32) << (j * 8);
        }
        out[4 + w] = word;
    }
}

fn upload<T: cutile::DType + Default + Clone>(host: &[T], stream: &Arc<Stream>) -> Arc<Tensor<T>> {
    api::copy_host_vec_to_device(&Arc::new(host.to_vec()))
        .sync_on(stream)
        .expect("host->device upload")
        .into()
}

/// Compress a sorted row-index set into "a..b" ranges for compact printing.
fn row_ranges(rows: &[usize]) -> String {
    let mut out = String::new();
    let mut i = 0;
    while i < rows.len() {
        let start = rows[i];
        let mut end = start;
        while i + 1 < rows.len() && rows[i + 1] == end + 1 {
            end = rows[i + 1];
            i += 1;
        }
        if !out.is_empty() {
            out.push_str(", ");
        }
        if start == end {
            out.push_str(&start.to_string());
        } else {
            out.push_str(&format!("{start}..{}", end + 1));
        }
        i += 1;
    }
    out
}

fn main() {
    let device = Arc::new(cuda_core::Device::new(0).expect("device"));
    let stream: Arc<Stream> = device
        .primary_context()
        .expect("ctx")
        .new_stream()
        .expect("stream");
    let oxide = OxideQ4kGemv::try_load(stream.clone()).expect("oxide q4k load");
    println!(
        "quantize_window_repro: sm120_kpar={} mma128={}",
        oxide.has_sm120_kpar(),
        oxide.has_mma128_batch()
    );

    // --- Part 1: quantize_q8_1_window coverage on a FRESH zeroed scratch ---
    // x = 1.0 everywhere: every written qs word is nonzero (8 packed q8
    // bytes of +-1/d8), so a zero word = a block the launch never covered.
    println!("\n[coverage] quantize_q8_1_window(x=1.0) on fresh zeroed scratch:");
    println!(
        "  {:>10} {:>14} {:>14} {:>14} {:>14}",
        "(m, k)", "qs words", "qs ZERO", "first-zero", "ds ZERO"
    );
    let mut coverage_fail = false;
    for &(m, k) in &[
        (1usize, 4096usize),
        (16, 4096),
        (17, 4096),
        (32, 4096),
        (64, 4096),
        (64, 256),
        (128, 4096),
    ] {
        let x_host = vec![1.0f32; m * k];
        let x = upload(&x_host, &stream);
        let x_qs = Arc::new(
            api::zeros::<u32>(&[m * k / 4])
                .sync_on(&stream)
                .expect("qs"),
        );
        let x_ds = Arc::new(
            api::zeros::<u32>(&[m * k.div_ceil(32)])
                .sync_on(&stream)
                .expect("ds"),
        );
        oxide
            .quantize_q8_1_window(&x, 0, &x_qs, &x_ds, m, k)
            .expect("quantize_q8_1_window");
        let qs = x_qs.to_host_vec().sync_on(&stream).expect("qs dl");
        let ds = x_ds.to_host_vec().sync_on(&stream).expect("ds dl");
        let qs_zero = qs.iter().filter(|w| **w == 0).count();
        let ds_zero = ds.iter().filter(|w| **w == 0).count();
        let first_zero = qs.iter().position(|w| *w == 0);
        let covered_pct = 100.0 * (qs.len() - qs_zero) as f64 / qs.len() as f64;
        println!(
            "  {:>10} {:>14} {:>14} {:>14} {:>14}",
            format!("({m},{k})"),
            qs.len(),
            qs_zero,
            first_zero
                .map(|i| i.to_string())
                .unwrap_or_else(|| "-".into()),
            ds_zero,
        );
        if qs_zero != 0 || ds_zero != 0 {
            coverage_fail = true;
            println!("    -> UNDER-LAUNCH: only {covered_pct:.1}% of the Q8 blocks written; unwritten rows read as ZERO activations");
        }
    }

    // --- Part 2: the GEMM-level signature (no ground truth needed) ---
    // With zeroed q8 rows the Q4K dot product is EXACTLY 0.0 (both the
    // sc term and the min term multiply a zero rowsum), so unquantized
    // rows surface as all-zero output rows -- including at m<=16 where
    // the probe's stale-scratch arm ordering masks them.
    println!("\n[gemm] q4k_mma128_batch_sm120, random weights, x=1.0, fresh scratch per call:");
    let (n, k_blocks) = (256usize, 16usize);
    let k = k_blocks * 256;
    let mut rng = Rng(0xB15E_C0DE);
    let mut packed_host = vec![0u32; n * k_blocks * 36];
    for row in 0..n {
        for blk in 0..k_blocks {
            let base = (row * k_blocks + blk) * 36;
            build_block(&mut rng, &mut packed_host[base..base + 36]);
        }
    }
    let packed = upload(&packed_host, &stream);
    let mut gemm_fail = false;
    for &m in &[16usize, 17, 64, 128] {
        let x_host = vec![1.0f32; m * k];
        let x = upload(&x_host, &stream);
        let x_qs = Arc::new(
            api::zeros::<u32>(&[m * k / 4])
                .sync_on(&stream)
                .expect("qs"),
        );
        let x_ds = Arc::new(
            api::zeros::<u32>(&[m * k.div_ceil(32)])
                .sync_on(&stream)
                .expect("ds"),
        );
        let out = Arc::new(api::zeros::<f32>(&[m * n]).sync_on(&stream).expect("out"));
        oxide
            .forward_mma128_batch_d2d_rows(&x, 0, &packed, &out, 0, m, n, k_blocks, &x_qs, &x_ds)
            .expect("mma128 launch");
        let got = out.to_host_vec().sync_on(&stream).expect("out dl");
        let zero_rows: Vec<usize> = (0..m)
            .filter(|&r| got[r * n..(r + 1) * n].iter().all(|v| v.to_bits() == 0))
            .collect();
        let status = if zero_rows.is_empty() {
            "OK"
        } else {
            "ZERO-ROWS"
        };
        println!(
            "  m={m:>3}: {status} (all-zero rows: {} of {m})",
            if zero_rows.is_empty() {
                "none".into()
            } else {
                row_ranges(&zero_rows)
            }
        );
        if !zero_rows.is_empty() {
            gemm_fail = true;
        }
    }

    println!(
        "\nquantize_window_repro: {} (coverage {} / gemm {})",
        if coverage_fail || gemm_fail {
            "FAIL -- the embed's quantize_q8_1 geometry mismatches quantize_q8_1_window's grid (stale pre-2026-11-28 oxide PTX)"
        } else {
            "PASS -- full coverage, no zero rows (production 8-lane embed)"
        },
        if coverage_fail { "FAIL" } else { "OK" },
        if gemm_fail { "FAIL" } else { "OK" },
    );
    if coverage_fail || gemm_fail {
        std::process::exit(1);
    }
}
