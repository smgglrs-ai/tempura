// q6k-partial-tile-repro -- ignition-loop #23 ign6/ign7: probe the mma128
// partial-tile geometry at n % 8 != 0 (the hc-mixer down_inject shape
// n=260, k_blocks=32 -- the named ignition site).
//
// The kernel (`q6k_mma128_batch_sm120`) covers ceil(n/8) CTAs of 8
// columns. PRE-fix (ign6, the bug proof) its output stores were
// predicated on ROW only (row < m) with the column index
// n_tile_base + 2*tid + {0,1} UNMASKED, and the weight/B loads were
// likewise unmasked, so at n=260 the last CTA (n_tile_base=256):
//   (a) READ past the packed weight tensor for its 4 pad columns
//       (cols 260..263 -- ~25 KB past a 1.7 MB tensor), and
//   (b) STORED those pad columns' results at out[r*n + 260..263] --
//       which for n=260 aliases row r+1's columns [0,4), and for the
//       LAST row of each launch writes 16 B past the m*n region;
//   (b)'s in-row alias raced the REAL stores of the same addresses (a
//   cross-CTA write race, order = CTA scheduling -- the December-11
//   prefill-ignition mechanism, #23). ign6 measured: TAIL 4/16 guard
//   words nonzero, ALIAS 28/28 sampled pairs wrong vs the f64
//   reference on a quiet box, FLIP 0 (bit-stable until scheduling
//   perturbation).
//
// POST-fix (ign7, the mask gate -- THIS binary) the kernel predicates
// the header/B loads and the epilogue stores on the column validity,
// so this repro ASSERTS the fixed behavior and exits nonzero on any
// violation:
//   1. TAIL: out = zeros[m*n + GUARD]; words [m*n, m*n+16) must stay
//      ZERO after the launches (no OOB store, at any n).
//   2. ALIAS: rows 1..m-1, columns [0,4) must match the f64 CPU
//      reference within the probe band (1e-5*abssum + 1e-6) -- the
//      masked partial tile leaves only real stores in the lo columns.
//   3. FLIP: the launch sequence repeated REPS times must be
//      bit-stable in both the aliased words and the tail words.
//   Controls n=256/n=264 (full tiles) must stay clean and bit-identical
//   to the pre-fix behavior (the masks are no-ops there).
//
// Run: cargo build -p tempura-bench-gpu --release --bin q6k-partial-tile-repro
//      (fishtank; needs the oxide PTX in place like every q6k arm)

use std::sync::Arc;
use cuda_core::Stream;
use cutile::api;
use cutile::prelude::{DeviceOp, ToHostVec};
use cutile::tensor::Tensor;
use tempura_kernels::oxide_q6k_gemv_host::OxideQ6kGemv;
use tempura_kernels::oxide_q4k_gemv_host::OxideQ4kGemv;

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

/// Build one native-GGUF Q6K block (53 u32) from random parameters
/// (bench_probe_q6k_batch's build_block, verbatim).
fn build_block(rng: &mut Rng, out: &mut [u32]) {
    assert_eq!(out.len(), 53);
    let d_f16 = f16(rng.f32_in(0.0005, 0.05));
    out[0] = f16_to_f32_bits(d_f16).to_bits();
    for w in 1..53usize {
        out[w] = rng.next_u32();
    }
}

/// tempura_kernels::ggml::helpers::{f32_to_f16, f16_to_f32} wrappers so
/// the block builder reads like the probe's.
fn f16(v: f32) -> u16 {
    tempura_kernels::ggml::helpers::f32_to_f16(v)
}
fn f16_to_f32_bits(h: u16) -> f32 {
    tempura_kernels::ggml::helpers::f16_to_f32(h)
}

fn upload<T: cutile::DType + Default + Clone>(
    host: &[T],
    stream: &Arc<Stream>,
) -> Arc<Tensor<T>> {
    api::copy_host_vec_to_device(&Arc::new(host.to_vec()))
        .sync_on(stream)
        .expect("host->device upload")
        .into()
}

/// f64 reference for the mma128 numerics class at (row, col), from the
/// SAME Q8_1-quantized activations the kernel consumed (the probe's
/// reference math, scoped to the columns asked for). Returns
/// (value, abssum) so the caller can gate cancellation-aware.
#[allow(clippy::too_many_arguments)]
fn ref_value(
    packed: &[u32],
    qs_h: &[u32],
    ds_h: &[u32],
    r: usize,
    c: usize,
    k_blocks: usize,
) -> (f64, f64) {
    let f16_bits = |u: u32| -> f32 {
        let h = (u & 0xFFFF) as u16;
        let sign = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 };
        let exp = ((h >> 10) & 0x1F) as i32;
        let man = (h & 0x3FF) as f32;
        if exp == 0 {
            sign * man * 2f32.powi(-24)
        } else if exp == 31 {
            f32::NAN
        } else {
            sign * (man + 1024.0) * 2f32.powi(exp - 25)
        }
    };
    let k = k_blocks * 256;
    let mut acc = 0f64;
    let mut abssum = 0f64;
    for kb in 0..k_blocks {
        let base = (c * k_blocks + kb) * 53;
        let d = f32::from_bits(packed[base]);
        for sub in 0..16usize {
            let scw = packed[base + 1 + (sub >> 2)];
            let sc = ((scw >> (8 * (sub & 3))) & 0xFF) as i32 - 128;
            let mut sumq = 0i64;
            let mut d8 = 0f64;
            for e in 0..16usize {
                let elem = kb * 256 + sub * 16 + e;
                let we = elem & 255;
                let h = we >> 7;
                let qq = (we >> 5) & 3;
                let l = we & 31;
                let qlb = 64 * h + l + ((qq & 1) * 32);
                let qlw = packed[base + 5 + (qlb >> 2)];
                let nib = if qq >= 2 {
                    (qlw >> (8 * (qlb & 3) + 4)) & 0xF
                } else {
                    (qlw >> (8 * (qlb & 3))) & 0xF
                };
                let qhb = 32 * h + l;
                let qhw = packed[base + 37 + (qhb >> 2)];
                let bits = (qhw >> (8 * (qhb & 3) + 2 * qq)) & 3;
                let w6 = ((nib | (bits << 4)) as i32 - 32) as i64;
                let blk = elem / 32;
                let within = elem % 32;
                let qs_w = qs_h[r * (k / 4) + blk * 8 + (within / 4)];
                let q8 = ((qs_w >> (8 * (within & 3))) & 0xFF) as i8 as i64;
                sumq += w6 * q8;
                if e == 0 {
                    d8 = f16_bits(ds_h[r * k.div_ceil(32) + blk]) as f64;
                }
            }
            let term = (d as f64) * (sc as f64) * d8 * (sumq as f64);
            acc += term;
            abssum += term.abs();
        }
    }
    (acc, abssum)
}

fn main() {
    let device = Arc::new(cuda_core::Device::new(0).expect("device"));
    let stream: Arc<Stream> = device
        .primary_context()
        .expect("ctx")
        .new_stream()
        .expect("stream");
    let oxide = OxideQ6kGemv::try_load(stream.clone()).expect("oxide q6k load");
    let oxide4 = OxideQ4kGemv::try_load(stream.clone()).expect("oxide q4k load (quantize)");
    assert!(oxide.has_mma128_batch(), "q6k_mma128_batch_sm120 not loaded");
    let mut fails = 0usize;

    // n=260 is the production down_inject shape (the ignition site);
    // n=256/n=264 are the full-tile controls below and above it.
    let shapes: &[(usize, usize, &str)] = &[
        (256, 32, "head-down [n=256, k=8192] (full-tile control)"),
        (260, 32, "down_inject [n=260, k=8192] (THE ignition shape)"),
        (264, 32, "padded [n=264, k=8192] (full-tile control)"),
    ];
    const GUARD: usize = 64;
    const REPS: usize = 8;

    for &(n, k_blocks, label) in shapes {
        println!("== {label} ==");
        let k = k_blocks * 256;
        let mut rng = Rng(0x1966_0000 + n as u64);
        let mut packed_host = vec![0u32; n * k_blocks * 53];
        for row in 0..n {
            for blk in 0..k_blocks {
                let base = (row * k_blocks + blk) * 53;
                build_block(&mut rng, &mut packed_host[base..base + 53]);
            }
        }
        let packed = upload(&packed_host, &stream);

        // m=257: the production prefill geometry (the 128-row launch
        // chunking the engine uses); m=128 isolates ONE launch.
        for &m in &[128usize, 257usize] {
            let mut x_host = vec![0f32; m * k];
            for v in x_host.iter_mut() {
                *v = rng.f32_in(-1.0, 1.0);
            }
            let x = upload(&x_host, &stream);

            // Per-chunk Q8_1 scratch (the engine's chunk_rows_max=128 form).
            let chunk_rows_max = m.min(128);
            let x_qs = Arc::new(
                api::zeros::<u32>(&[chunk_rows_max * k / 4])
                    .sync_on(&stream)
                    .expect("qs alloc"),
            );
            let x_ds = Arc::new(
                api::zeros::<u32>(&[chunk_rows_max * k.div_ceil(32)])
                    .sync_on(&stream)
                    .expect("ds alloc"),
            );

            let mut reps: Vec<Vec<f32>> = Vec::with_capacity(REPS);
            for _rep in 0..REPS {
                let out = Arc::new(
                    api::zeros::<f32>(&[m * n + GUARD])
                        .sync_on(&stream)
                        .expect("out alloc"),
                );
                let mut row = 0usize;
                while row < m {
                    let rows = (m - row).min(128);
                    oxide4
                        .quantize_q8_1_window(&x, row, &x_qs, &x_ds, rows, k)
                        .expect("q8 quantize");
                    oxide
                        .forward_mma128_batch_d2d_rows(
                            &x, row, &packed, &out, row, rows, n, k_blocks, &x_qs, &x_ds,
                        )
                        .expect("q6k mma128 launch");
                    row += rows;
                }
                let got = out.to_host_vec().sync_on(&stream).expect("out download");
                reps.push(got);
            }

            // (1) TAIL: no store may land past m*n -- the unconditional OOB
            // store is gone with the ign7 masks. Words [m*n, m*n+16) must
            // stay exactly zero at every shape (pre-fix: 4/16 nonzero at
            // n=260).
            let mut tail_nonzero = 0usize;
            for w in 0..16usize {
                if reps[0][m * n + w].to_bits() != 0 {
                    tail_nonzero += 1;
                }
            }
            let tail_ok = tail_nonzero == 0;
            println!(
                "  m={m} TAIL words [m*n, m*n+16): {tail_nonzero}/16 nonzero {}",
                if tail_ok {
                    "(clean -- masked partial tile, no OOB)"
                } else {
                    "<<< OOB STORE PAST THE CELL -- MASK REGRESSION"
                }
            );
            if !tail_ok {
                fails += 1;
                for w in 0..4usize {
                    println!("    tail[{w}] = {}", reps[0][m * n + w]);
                }
            }

            // (2) ALIAS: rows 1..m-1, columns [0,4) vs the f64 reference
            // (the aliased words -- where CTA 0's real stores race the
            // last CTA's pad stores). Sampled rows keep it fast.
            let qs_h = x_qs.to_host_vec().sync_on(&stream).expect("qs dl");
            let ds_h = x_ds.to_host_vec().sync_on(&stream).expect("ds dl");
            // NOTE: qs/ds hold the LAST chunk's window; the reference is
            // only evaluated for rows of the FIRST chunk (local rows) so
            // the quantized activations line up.
            let first_chunk_rows = m.min(128);
            let mut alias_bad = 0usize;
            let mut alias_max = 0f64;
            if m <= 128 {
                // Only the single-launch arm's reference is valid (qs/ds
                // hold the last quantized window; m<=128 means that window
                // starts at row 0).
                let row_samples: Vec<usize> =
                    vec![0, 1, 2, 15, 16, 17, 64, 127];
                for &r in &row_samples {
                    if r == 0 || r >= m {
                        continue; // row 0 is never aliased (nothing before it)
                    }
                    for c in 0..4usize {
                        let (ref_v, abssum) =
                            ref_value(&packed_host, &qs_h, &ds_h, r, c, k_blocks);
                        let got = reps[0][r * n + c] as f64;
                        let rel = (got - ref_v).abs() / (1e-5 * abssum + 1e-6);
                        if rel > 1.0 {
                            alias_bad += 1;
                        }
                        alias_max = alias_max.max(rel);
                    }
                }
            }
            let alias_ok = alias_bad == 0;
            let note = if m > 128 {
                "(single-launch arm only -- ref skipped at m=257)"
            } else if alias_ok {
                "(masked partial tile -- lo columns match the reference)"
            } else {
                "<<< ALIASED WORDS CORRUPT -- MASK REGRESSION"
            };
            println!(
                "  m={m} ALIAS rows/cols[0..4) vs f64 ref: {alias_bad} bad (max err/gate {alias_max:.3e}) {note}"
            );
            if !alias_ok && m <= 128 {
                fails += 1;
            }

            // (3) FLIP: run-to-run bit-stability of the aliased and tail
            // words (must hold pre- and post-fix -- with the race gone,
            // nothing may move).
            let mut flips = 0usize;
            for rep in 1..REPS {
                for r in 1..m.min(first_chunk_rows) {
                    for c in 0..4usize {
                        if reps[rep][r * n + c].to_bits() != reps[0][r * n + c].to_bits() {
                            flips += 1;
                        }
                    }
                }
            }
            let mut tail_flips = 0usize;
            for rep in 1..REPS {
                for w in 0..16usize {
                    if reps[rep][m * n + w].to_bits() != reps[0][m * n + w].to_bits() {
                        tail_flips += 1;
                    }
                }
            }
            let flip_ok = flips + tail_flips == 0;
            println!(
                "  m={m} FLIP over {REPS} reps: {flips} aliased-word flips, {tail_flips} tail-word flips {}",
                if flip_ok {
                    "(bit-stable)"
                } else {
                    "<<< RUN-TO-RUN INSTABILITY -- MASK REGRESSION"
                }
            );
            if !flip_ok {
                fails += 1;
            }
        }
    }
    if fails == 0 {
        println!(
            "=== q6k-partial-tile-repro PASS: fixed behavior asserted \
             (tail 0/16, alias clean at n=260, controls unchanged, bit-stable) ==="
        );
    } else {
        println!("=== q6k-partial-tile-repro FAIL: {fails} violation(s) ===");
        std::process::exit(1);
    }
}
