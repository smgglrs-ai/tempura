// q4k-mma16-partial-tile-repro -- the #23 residual close-out (the ign7
// sibling): probe the mma16 partial-tile geometry at n % 8 != 0 (n=260,
// k_blocks=32 -- the same hc-mixer down_inject shape the q6k ign6/ign7
// round proved catastrophic). EXTENDED in the streamk-mask round to run
// the SAME arms against `q4k_streamk_batch_sm120` -- the last ungated
// partial-tile skeleton of the proven-catastrophic class (identical
// m16n8k32 geometry, identical defect, identical fix).
//
// Both kernels cover ceil(n/8) column tiles of 8 columns.
// PRE-fix their output stores were predicated on ROW only (row < m) with
// the column index n_tile_base + col0 + {0,1} UNMASKED, and the header
// and B (nibble) loads were likewise unmasked, so at n=260 the last tile
// (n_tile_base=256):
//   (a) READ past the packed weight tensor for its 4 pad columns
//       (cols 260..263 -- up to 4*k_blocks*144 bytes past the tensor),
//   (b) STORED those pad columns' results at out[r*n + 260..263] --
//       which for n=260 aliases row r+1's columns [0,4), and for the
//       LAST row of each launch writes 16 B past the m*n region;
//   (b)'s in-row alias raced the REAL stores of the same addresses (a
//   cross-CTA write race, order = CTA scheduling -- the same mechanism
//   class as the December-11 prefill ignition, #23). Unexposed only
//   because every production Q4K n is %8==0 today.
//
// POST-fix (the mma16-mask + streamk-mask rounds -- THIS binary) both
// kernels CLAMP the header/B load neuron indices to n-1 (pad columns
// read the last valid neuron's data -- never past the tensor) and
// predicate the epilogue stores on the column validity, so this repro
// ASSERTS the fixed behavior and exits nonzero on any violation:
//   1. TAIL: out = zeros[m*n + GUARD]; words [m*n, m*n+16) must stay
//      ZERO after the launches (no OOB store, at any n).
//   2. ALIAS: rows 1..m-1, columns [0,4) must match the f64 CPU
//      reference within the probe band (1e-5*abssum + 1e-6) -- the
//      masked partial tile leaves only real stores in the lo columns.
//   3. FLIP: the launch sequence repeated REPS times must be
//      bit-stable in both the aliased words and the tail words.
//   4. INTO: the `forward_{mma,streamk}_batch_d2d_into` launch must be
//      f64-REFERENCE-CLEAN and BIT-IDENTICAL to the chunked `_rows`
//      output at m<=16. For mma16 this gates the block-dim fix (the
//      mma16-mask round: `_into` still carried the pre-8-warp 4-warp
//      pick, so it ran half the k-range on uninit smem partials); for
//      streamk it gates the launcher wiring (no known bug -- the
//      streamk `_into` launches (SM_COUNT,1,1)/(256,1,1) correctly).
//      LAUNCH ORDER IS LOAD-BEARING: the _into launch runs BEFORE the
//      _rows reps -- a stale-smem coincidence (a prior 256-thread
//      launch of the SAME GEMM seeding exactly the right partials)
//      made the mma16 arm vacuous before the reorder (measured on
//      gx10-d33b: fresh-process _into 128/128 words bad at err/gate
//      1.5e4; the same launch after the reps: 0/128 bad).
//   Controls n=256/n=264 (full tiles) must stay clean and bit-identical
//   to the pre-fix behavior (the masks are no-ops there).
//
// Run: cargo build -p tempura-bench-gpu --release --bin q4k-mma16-partial-tile-repro
//      (fishtank or a GB10; the q4k oxide PTX builds natively on both)

use cuda_core::Stream;
use cutile::api;
use cutile::prelude::{DeviceOp, ToHostVec};
use cutile::tensor::Tensor;
use std::sync::Arc;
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

/// Build one native-GGUF Q4K block (36 u32) from random parameters
/// (bench_probe_q4k_batch's build_block, verbatim -- real weights
/// exercise every bit of the 6-bit cross-byte scale packing).
fn build_block(rng: &mut Rng, out: &mut [u32]) {
    assert_eq!(out.len(), 36);
    let f16_snap = |v: f32| -> u16 {
        let scaled = (v * 2048.0).round() as i32;
        let sign = if scaled < 0 { 1u16 << 15 } else { 0 };
        sign | scaled.unsigned_abs() as u16
    };
    let d = f16_snap(rng.f32_in(0.0005, 0.05));
    let dmin = f16_snap(rng.f32_in(0.0, 0.01));
    out[0] = d as u32 | ((dmin as u32) << 16);

    let mut sc = [0u8; 8];
    let mut mv = [0u8; 8];
    for i in 0..8 {
        sc[i] = (rng.next_u32() % 64) as u8;
        mv[i] = (rng.next_u32() % 64) as u8;
    }
    // Invert get_scale_min_k4 (q = the 12 scale bytes):
    //   j < 4:  sc[j] = q[j] & 63;           mv[j] = q[j+4] & 63
    //   j >= 4: sc[j] = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4)
    //           mv[j] = (q[j+4] >> 4) | ((q[j]   >> 6) << 4)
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

fn h16_to_f32(h: u16) -> f32 {
    tempura_kernels::ggml::helpers::f16_to_f32(h)
}

/// Which kernel the arms exercise (the streamk-mask round extended the
/// mma16 repro to the sibling -- identical geometry, defect, and fix).
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Mma16,
    Streamk,
}

impl Kind {
    fn tag(self) -> &'static str {
        match self {
            Kind::Mma16 => "mma16",
            Kind::Streamk => "streamk",
        }
    }
}

/// Chunked row-window launcher (the engine's chunking form).
#[allow(clippy::too_many_arguments)]
fn launch_rows(
    oxide: &OxideQ4kGemv,
    kind: Kind,
    x: &Arc<Tensor<f32>>,
    x_row: usize,
    packed: &Arc<Tensor<u32>>,
    out: &Arc<Tensor<f32>>,
    out_row: usize,
    rows: usize,
    n: usize,
    k_blocks: usize,
    x_qs: &Arc<Tensor<u32>>,
    x_ds: &Arc<Tensor<u32>>,
) -> tempura_kernels::Result<()> {
    match kind {
        Kind::Mma16 => oxide.forward_mma_batch_d2d_rows(
            x, x_row, packed, out, out_row, rows, n, k_blocks, x_qs, x_ds,
        ),
        Kind::Streamk => oxide.forward_streamk_batch_d2d_rows(
            x, x_row, packed, out, out_row, rows, n, k_blocks, x_qs, x_ds,
        ),
    }
}

/// Whole-window `_into` launcher (runs BEFORE the reps -- see the header).
#[allow(clippy::too_many_arguments)]
fn launch_into(
    oxide: &OxideQ4kGemv,
    kind: Kind,
    x: &Arc<Tensor<f32>>,
    packed: &Arc<Tensor<u32>>,
    m: usize,
    n: usize,
    k_blocks: usize,
    x_qs: &Arc<Tensor<u32>>,
    x_ds: &Arc<Tensor<u32>>,
    out: &Arc<Tensor<f32>>,
) -> tempura_kernels::Result<()> {
    match kind {
        Kind::Mma16 => oxide.forward_mma_batch_d2d_into(x, packed, m, n, k_blocks, x_qs, x_ds, out),
        Kind::Streamk => {
            oxide.forward_streamk_batch_d2d_into(x, packed, m, n, k_blocks, x_qs, x_ds, out)
        }
    }
}

/// f64 reference for the mma16 numerics class at (row, col), from the
/// SAME Q8_1-quantized activations the kernel consumed. The kernel's
/// per-(k-block, sub-block) term is
///   D * ((d*sc)*d8) - rowsum * ((dmin*mv)*d8)
/// with D = sum(q8 * raw_nibble) (exact int32 in the mma), rowsum =
/// the row's 32 signed q8 bytes, raw 6-bit sc/mv, f16 d/dmin/d8 -- the
/// kpar8-identical dequant convention (no -8 nibble offset; the min
/// term carries it). Returns (value, abssum) for the cancellation-aware
/// gate. The f32 accumulation ORDER (per-warp stripes + the 8-partial
/// smem reduction) differs from this f64 sum -- the band absorbs it.
#[allow(clippy::too_many_arguments)]
fn ref_value(
    packed: &[u32],
    qs_h: &[u32],
    ds_h: &[u32],
    r: usize,
    c: usize,
    k_blocks: usize,
) -> (f64, f64) {
    let k = k_blocks * 256;
    let gpr = k / 32; // q8 groups per row
    let mut acc = 0f64;
    let mut abssum = 0f64;
    for kb in 0..k_blocks {
        let base = (c * k_blocks + kb) * 36;
        let d = h16_to_f32(packed[base] as u16);
        let dmin = h16_to_f32((packed[base] >> 16) as u16);
        let mut q = [0u8; 12];
        for b in 0..12 {
            q[b] = (packed[base + 1 + b / 4] >> (8 * (b % 4))) as u8;
        }
        let mut sc = [0u32; 8];
        let mut mv = [0u32; 8];
        for j in 0..4 {
            sc[j] = (q[j] & 63) as u32;
            mv[j] = (q[4 + j] & 63) as u32;
            sc[4 + j] = ((q[8 + j] & 0x0F) as u32) | (((q[j] >> 6) as u32) << 4);
            mv[4 + j] = ((q[8 + j] >> 4) as u32) | (((q[4 + j] >> 6) as u32) << 4);
        }
        for mw in 0..8usize {
            let j = mw >> 1;
            let hi = mw & 1;
            let blk = kb * 8 + mw;
            let d8 = h16_to_f32((ds_h[r * gpr + blk] & 0xFFFF) as u16) as f64;
            let mut d_int = 0i64;
            let mut rs = 0i64;
            for t in 0..32usize {
                // Q8_1 element: the 32-element sub-block IS one Q8_1
                // block (blk = kb*8 + mw; within = elem % 32 = t).
                let qs_w = qs_h[r * (k / 4) + blk * 8 + (t / 4)];
                let q8 = ((qs_w >> (8 * (t & 3))) & 0xFF) as i8 as i64;
                // Weight nibble: byte group j, byte 32*j + t, hi nibble
                // iff mw is odd (the native-GGUF sub-block pairing).
                let bidx = j * 32 + t;
                let wword = packed[base + 4 + bidx / 4];
                let wbyte = (wword >> (8 * (bidx & 3))) & 0xFF;
                let nib = ((wbyte >> (4 * hi)) & 0xF) as i64;
                d_int += q8 * nib;
                rs += q8;
            }
            let pos = (d as f64) * (sc[mw] as f64) * d8;
            let min = (dmin as f64) * (mv[mw] as f64) * d8;
            let term = (d_int as f64) * pos - (rs as f64) * min;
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
    let oxide = OxideQ4kGemv::try_load(stream.clone()).expect("oxide q4k load");
    assert!(oxide.has_mma_batch(), "q4k_mma_batch_sm120 not loaded");
    assert!(
        oxide.has_streamk_batch(),
        "q4k_streamk_batch_sm120 not loaded"
    );
    let mut fails = 0usize;

    // n=260 is the partial-tile shape (the q6k down_inject ignition
    // geometry -- 4 valid columns in the last CTA); n=256/n=264 are the
    // full-tile controls below and above it.
    let shapes: &[(usize, usize, &str)] = &[
        (256, 32, "head-down [n=256, k=8192] (full-tile control)"),
        (260, 32, "partial-tile [n=260, k=8192] (THE geometry)"),
        (264, 32, "padded [n=264, k=8192] (full-tile control)"),
    ];
    const GUARD: usize = 64;
    const REPS: usize = 8;

    for &(n, k_blocks, label) in shapes {
        println!("== {label} ==");
        let k = k_blocks * 256;
        let mut rng = Rng(0x1966_0000 + n as u64);
        let mut packed_host = vec![0u32; n * k_blocks * 36];
        for row in 0..n {
            for blk in 0..k_blocks {
                let base = (row * k_blocks + blk) * 36;
                build_block(&mut rng, &mut packed_host[base..base + 36]);
            }
        }
        let packed = upload(&packed_host, &stream);

        // m=16: the kernels' full tile (single launch); m=17: the
        // production chunking (16+1 -- the row-window boundary).
        for &m in &[16usize, 17usize] {
            // The streamk-mask round: the SAME arms against BOTH masked
            // siblings (identical geometry, defect, and fix). Kind order
            // is mma16 first -- its arms were the standing gate.
            for kind in [Kind::Mma16, Kind::Streamk] {
                let tag = kind.tag();
                let mut x_host = vec![0f32; m * k];
                for v in x_host.iter_mut() {
                    *v = rng.f32_in(-1.0, 1.0);
                }
                let x = upload(&x_host, &stream);

                // (4a) The _into launch runs FIRST -- before any 256-thread
                // launch of this GEMM can seed the smem its missing warps
                // would read (see the header note; the stale-smem coincidence
                // made this arm vacuous pre-reorder).
                let mut got2: Option<Vec<f32>> = None;
                let mut qs2_h: Vec<u32> = Vec::new();
                let mut ds2_h: Vec<u32> = Vec::new();
                if m <= 16 {
                    let x_qs2 = Arc::new(
                        api::zeros::<u32>(&[m * k / 4])
                            .sync_on(&stream)
                            .expect("qs2 alloc"),
                    );
                    let x_ds2 = Arc::new(
                        api::zeros::<u32>(&[m * k.div_ceil(32)])
                            .sync_on(&stream)
                            .expect("ds2 alloc"),
                    );
                    let out2 = Arc::new(
                        api::zeros::<f32>(&[m * n])
                            .sync_on(&stream)
                            .expect("out2 alloc"),
                    );
                    launch_into(
                        &oxide, kind, &x, &packed, m, n, k_blocks, &x_qs2, &x_ds2, &out2,
                    )
                    .unwrap_or_else(|e| panic!("{tag} into launch: {e}"));
                    got2 = Some(out2.to_host_vec().sync_on(&stream).expect("out2 dl"));
                    qs2_h = x_qs2.to_host_vec().sync_on(&stream).expect("qs2 dl");
                    ds2_h = x_ds2.to_host_vec().sync_on(&stream).expect("ds2 dl");
                }

                // Per-chunk Q8_1 scratch (the engine's chunk_rows_max=16 form).
                let chunk_rows_max = m.min(16);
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
                        let rows = (m - row).min(16);
                        launch_rows(
                            &oxide, kind, &x, row, &packed, &out, row, rows, n, k_blocks, &x_qs,
                            &x_ds,
                        )
                        .unwrap_or_else(|e| panic!("{tag} chunk launch: {e}"));
                        row += rows;
                    }
                    let got = out.to_host_vec().sync_on(&stream).expect("out download");
                    reps.push(got);
                }

                // (1) TAIL: no store may land past m*n -- the unconditional OOB
                // store is gone with the masks. Words [m*n, m*n+16) must stay
                // exactly zero at every shape (pre-fix: 4/16 nonzero at n=260).
                let mut tail_nonzero = 0usize;
                for w in 0..16usize {
                    if reps[0][m * n + w].to_bits() != 0 {
                        tail_nonzero += 1;
                    }
                }
                let tail_ok = tail_nonzero == 0;
                println!(
                    "  [{tag}] m={m} TAIL words [m*n, m*n+16): {tail_nonzero}/16 nonzero {}",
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
                // (the aliased words -- where tile 0's real stores race the
                // last tile's pad stores pre-fix). The single-launch arm only:
                // qs/ds hold the LAST chunk's quantized window.
                let qs_h = x_qs.to_host_vec().sync_on(&stream).expect("qs dl");
                let ds_h = x_ds.to_host_vec().sync_on(&stream).expect("ds dl");
                let mut alias_bad = 0usize;
                let mut alias_max = 0f64;
                if m <= 16 {
                    let row_samples: Vec<usize> = vec![1, 2, 8, 15];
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
                let note = if m > 16 {
                    "(chunked arm -- ref skipped at m=17)"
                } else if alias_ok {
                    "(masked partial tile -- lo columns match the reference)"
                } else {
                    "<<< ALIASED WORDS CORRUPT -- MASK REGRESSION"
                };
                println!(
                    "  [{tag}] m={m} ALIAS rows/cols[0..4) vs f64 ref: {alias_bad} bad (max err/gate {alias_max:.3e}) {note}"
                );
                if !alias_ok && m <= 16 {
                    fails += 1;
                }

                // (3) FLIP: run-to-run bit-stability of the aliased and tail
                // words (must hold pre- and post-fix -- with the race gone,
                // nothing may move).
                let mut flips = 0usize;
                for rep in 1..REPS {
                    for r in 1..m {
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
                    "  [{tag}] m={m} FLIP over {REPS} reps: {flips} aliased-word flips, {tail_flips} tail-word flips {}",
                    if flip_ok {
                        "(bit-stable)"
                    } else {
                        "<<< RUN-TO-RUN INSTABILITY -- MASK REGRESSION"
                    }
                );
                if !flip_ok {
                    fails += 1;
                }

                // (4) INTO: the whole-window `forward_*_batch_d2d_into`
                // launch (run BEFORE the reps, see 4a) must be f64-reference-
                // clean AND BIT-IDENTICAL to the chunked `_rows` output at
                // m <= 16 (same kernel, same grid/block). For mma16 this
                // gates the block-dim fix (the mma16-mask round: `_into`
                // still carried the pre-8-warp 4-warp pick -- half the
                // k-range accumulated over UNINIT smem partials; the
                // fresh-process measurement: 128/128 words bad, err/gate
                // 1.5e4, correct ONLY when a prior 256-thread launch of the
                // same GEMM had seeded the smem by accident). For streamk it
                // gates the launcher wiring (no known bug -- both launchers
                // are (SM_COUNT,1,1)/(256,1,1)).
                if let Some(got2) = got2 {
                    // (4b) f64-reference cleanliness of the fresh _into output.
                    let mut into_ref_bad = 0usize;
                    let mut into_ref_max = 0f64;
                    for &r in &[0usize, 1, 8, 15] {
                        if r >= m {
                            continue;
                        }
                        for c in 0..8usize {
                            let (ref_v, abssum) =
                                ref_value(&packed_host, &qs2_h, &ds2_h, r, c, k_blocks);
                            let got = got2[r * n + c] as f64;
                            let rel = (got - ref_v).abs() / (1e-5 * abssum + 1e-6);
                            if rel > 1.0 {
                                into_ref_bad += 1;
                            }
                            into_ref_max = into_ref_max.max(rel);
                        }
                    }
                    let into_ref_ok = into_ref_bad == 0;
                    println!(
                        "  [{tag}] m={m} INTO vs f64 ref (fresh launch): {into_ref_bad} bad (max err/gate {into_ref_max:.3e}) {}",
                        if into_ref_ok {
                            "(clean -- 256-thread launch)"
                        } else {
                            "<<< INTO LAUNCH WRONG -- LAUNCHER REGRESSION"
                        }
                    );
                    if !into_ref_ok {
                        fails += 1;
                    }

                    // (4c) bit-identity vs the chunked _rows output.
                    let mut into_mismatch = 0usize;
                    for i in 0..m * n {
                        if got2[i].to_bits() != reps[0][i].to_bits() {
                            into_mismatch += 1;
                        }
                    }
                    let into_ok = into_mismatch == 0;
                    println!(
                        "  [{tag}] m={m} INTO vs ROWS bit-identity: {into_mismatch}/{m}*{n} mismatched words {}",
                        if into_ok {
                            "(bit-identical)"
                        } else {
                            "<<< INTO LAUNCH MISMATCH -- LAUNCHER REGRESSION"
                        }
                    );
                    if !into_ok {
                        fails += 1;
                    }
                }
            }
        }
    }
    if fails == 0 {
        println!(
            "=== q4k-mma16-partial-tile-repro PASS: fixed behavior asserted, both kernels \
             (tail 0/16, alias clean at n=260, controls unchanged, into ref-clean + == rows, \
             bit-stable) ==="
        );
    } else {
        println!("=== q4k-mma16-partial-tile-repro FAIL: {fails} violation(s) ===");
        std::process::exit(1);
    }
}
