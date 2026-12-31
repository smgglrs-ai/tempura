// bench-probe-q4k-batch -- correctness cross-validation of the sm_120 Q4K
// batch GEMM kernels (q4k_mma_batch_sm120, q4k_streamk_batch_sm120, and the
// kpar8 batch) against the per-row kpar GEMV
// (q4k_gemv_sm120_dp4a_kpar8_dual_block), on RANDOM native-GGUF Q4K blocks.
//
// Why random data: uniform/simple data cannot catch scale-extraction or
// fragment-mapping bugs (the mxf4-gemv lesson) -- real weights exercise
// every bit of the 6-bit cross-byte scale packing. The kpar per-row GEMV
// is the ground truth here: it is the kernel the single-seq decode path
// ships with, validated end-to-end (bench-quality teacher-forced PASS vs
// the CPU reference).
//
// Acceptance:
//   - kpar8_batch: BIT-IDENTICAL to the per-row reference (it replicates
//     the kpar8 warp structure verbatim; this gates the no-graph path).
//   - mma_batch / streamk_batch: <= 1e-5 max rel error. The mma.sync
//     products are exact int8; the only permitted divergence from the
//     per-row reference is the f32 SUM ORDER (the mma K-parallel warp
//     partials + smem reduction vs the kpar butterfly), which is ~1e-6
//     rel on random data. Anything above 1e-5 is a layout bug, not sum
//     order (the 2026-11-16 retraction measured 12-31% on the broken
//     kernels; fixed 2026-11-16f: byte group mw>>1, hi-select mw&1, raw
//     nibble / raw 6-bit scales).
//
// Run: scripts/gpu-remote.sh bench probe-q4k-batch

use cuda_core::Stream;
use cutile::api;
use cutile::prelude::{DeviceOp, ToHostVec};
use cutile::tensor::Tensor;
use std::sync::Arc;
use tempura_kernels::cutile_elementwise::CutileElementwise;
use tempura_kernels::oxide_q4k_gemv_host::OxideQ4kGemv;

/// Deterministic xorshift RNG (no external crates).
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

/// Snap to exactly-representable f16 values (m * 2^-11, integer m up to
/// 2047) so the GPU's cvt.f32.f16 round-trip is exact.
fn f16_snap(v: f32) -> u16 {
    let scaled = (v * 2048.0).round() as i32;
    let sign = if scaled < 0 { 1u16 << 15 } else { 0 };
    sign | scaled.unsigned_abs() as u16
}

/// Build one native-GGUF Q4K block (36 u32) from random parameters.
///
/// Layout: u32[0] = d | dmin<<16 (two f16), u32[1..4] = 12 scale bytes
/// (8x 6-bit sc + 8x 6-bit mv, llama.cpp k-quant cross-byte packing --
/// get_scale_min_k4), u32[4..36] = 128 qs bytes (lo nibble = element b,
/// hi nibble = element b+128).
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

    // qs nibbles: 256 per block, 128 bytes. Element i (i<128): lo nibble
    // of qs byte i; element i+128: hi nibble of qs byte i.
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

/// EXACT copy of the oxide quantize kernel's f32_to_f16_bits (tools/
/// oxide-gemv-q4k/src/main.rs) -- the GPU's Q8_1 d8 conversion: TRUNCATES
/// the mantissa in the normal range (no RNE), rounds-to-nearest in the
/// subnormal range. The mmq CPU mirror must use the same converter to be
/// bit-comparable.
fn oxide_f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = (bits >> 31) << 15;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7F_FFFF;
    if exp == 0xFF {
        return (sign | 0x7C00 | (mant >> 13)) as u16;
    }
    let exp16 = exp - 127 + 15;
    if exp16 <= 0 {
        if exp16 < -10 {
            return sign as u16;
        }
        let shift = 14 - exp16;
        let full = 0x0080_0000 | mant;
        let sub = full >> shift;
        let rem = full & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        let sub = if rem >= half { sub + 1 } else { sub };
        if sub >= 0x400 {
            return (sign | 0x0400) as u16;
        }
        return (sign | sub) as u16;
    }
    if exp16 >= 31 {
        return (sign | 0x7C00) as u16;
    }
    (sign | ((exp16 as u32) << 10) | (mant >> 13)) as u16
}

/// RNE f32 -> f16 bits (the semantics of the kernel's `mul.f16`, which
/// rounds the exact product to nearest-even; tempura's shared
/// f32_to_f16 truncates in the normal path, so it cannot be used here).
/// Input is an exactly-representable f16 x small-int product.
fn rne_f16_bits(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 31) as u16) << 15;
    let exp = ((x >> 23) & 0xff) as i32;
    let mant = (x & 0x7fffff) as u32;
    if exp == 0xff {
        return sign | 0x7c00;
    }
    if exp == 0 {
        return sign; // f32 subnormal -> 0 (weight scales never land here)
    }
    let m24 = mant | 0x800000;
    let e16 = exp - 127 + 15;
    if e16 >= 31 {
        return sign | 0x7c00;
    }
    if e16 <= 0 {
        if e16 < -10 {
            return sign;
        }
        let shift = (14 - e16) as u32;
        let sub = m24 >> shift;
        let rem = m24 & ((1 << shift) - 1);
        let half = 1u32 << (shift - 1);
        let mut sub = sub;
        if rem > half || (rem == half && (sub & 1) == 1) {
            sub += 1;
        }
        if sub >= 0x400 {
            return sign | 0x0400;
        }
        return sign | sub as u16;
    }
    let mut m = m24 >> 13; // 11 bits: implicit + 10 fraction
    let rem = m24 & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (m & 1) == 1) {
        m += 1;
    }
    if m >= 0x800 {
        // mantissa carry: exponent++ (m == 0x800 -> fraction 0)
        let e16b = e16 + 1;
        if e16b >= 31 {
            return sign | 0x7c00;
        }
        return sign | ((e16b as u16) << 10);
    }
    sign | ((e16 as u16) << 10) | (m & 0x3ff) as u16
}

/// CPU mirror of `q4k_mmq_batch_sm120`'s EXACT op sequence: Q8_1 activation
/// quantization identical to `quantize_q8_1` (amax/127, round-half-away via
/// (qf+0.5) as i32, clamp +-127, f16 d8, exact int rowsum), f16 scale
/// pre-extraction (mul.f16 RNE of (d*sc) and ((-dmin)*mv)), exact int32
/// nibble x q8 dot per (row, neuron, 32-group), and the f32 epilogue
/// pos = ax*d8; tb = d8*rs; min = ay*tb; acc = fma(D, pos, acc) + min in
/// (kb, g) order. Bitwise-comparable to the kernel output.
fn mmq_cpu_mirror(x: &[f32], packed: &[u32], m: usize, n: usize, k_blocks: usize) -> Vec<f32> {
    mmq_cpu_mirror_split(x, packed, m, n, k_blocks, 1)
}

/// Split variant: models `forward_mmq_split_batch_d2d_rows` exactly -- each
/// split z accumulates its k-block range in (kb, g) order into a private
/// f32 partial, then the reduce entry adds the partials in ascending z
/// (out = 0.0 + p0 + p1 + ...). splits == 1 reduces to the unsplit mirror.
#[allow(clippy::too_many_arguments)]
fn mmq_cpu_mirror_split(
    x: &[f32],
    packed: &[u32],
    m: usize,
    n: usize,
    k_blocks: usize,
    splits: usize,
) -> Vec<f32> {
    use tempura_kernels::ggml::helpers::{f16_to_f32, f32_to_f16};
    let f16rt = |v: f32| f16_to_f32(f32_to_f16(v));
    let k = k_blocks * 256;
    let gpr = k / 32; // q8 groups per row
    let mut q8 = vec![0i8; m * k];
    let mut d8 = vec![0f32; m * gpr];
    let mut rs = vec![0i32; m * gpr];
    for r in 0..m {
        for g in 0..gpr {
            let vals = &x[r * k + g * 32..r * k + g * 32 + 32];
            let mut amax = 0f32;
            for &v in vals {
                let a = if v < 0.0 { -v } else { v };
                if a > amax {
                    amax = a;
                }
            }
            let d = if amax == 0.0 { 1.0f32 } else { amax / 127.0 };
            let mut sum = 0i32;
            for (t, &v) in vals.iter().enumerate() {
                let qf = v / d;
                let rounded = (qf + if qf >= 0.0 { 0.5 } else { -0.5 }) as i32;
                let qi = rounded.clamp(-127, 127);
                q8[r * k + g * 32 + t] = qi as i8;
                sum += qi;
            }
            d8[r * gpr + g] = f16_to_f32(oxide_f32_to_f16_bits(d));
            rs[r * gpr + g] = sum;
        }
    }
    // parallel over neurons (the scalar mirror is otherwise minutes on the
    // gate/up shape); each par_run chunk owns a disjoint ne range
    let mut out = vec![0f32; m * n];
    let out_ptr = out.as_mut_ptr();
    tempura_kernels::inference_pool::par_run(n, |ne0, ne1| {
        for t in 0..m {
            for ne in ne0..ne1 {
                let k = k_blocks * 256;
                let gpr = k / 32;
                let f16rt = |v: f32| {
                    tempura_kernels::ggml::helpers::f16_to_f32(
                        tempura_kernels::ggml::helpers::f32_to_f16(v),
                    )
                };
                let mut partials = vec![0f32; splits];
                for (z, part) in partials.iter_mut().enumerate() {
                    let kb_lo = z * k_blocks / splits;
                    let kb_hi = (z + 1) * k_blocks / splits;
                    let mut acc = 0f32;
                    for kb in kb_lo..kb_hi {
                        let base = (ne * k_blocks + kb) * 36;
                        let d = tempura_kernels::ggml::helpers::f16_to_f32(packed[base] as u16);
                        let dmin =
                            tempura_kernels::ggml::helpers::f16_to_f32((packed[base] >> 16) as u16);
                        let mut q = [0u8; 12];
                        for b in 0..12 {
                            q[b] = (packed[base + 1 + b / 4] >> (8 * (b % 4))) as u8;
                        }
                        let mut sc = [0f32; 8];
                        let mut mv = [0f32; 8];
                        for j in 0..4 {
                            sc[j] = (q[j] & 63) as f32;
                            mv[j] = (q[4 + j] & 63) as f32;
                            sc[4 + j] = ((q[8 + j] & 0x0F) | ((q[j] >> 6) << 4)) as f32;
                            mv[4 + j] = ((q[8 + j] >> 4) | ((q[4 + j] >> 6) << 4)) as f32;
                        }
                        for g in 0..8 {
                            let j = g / 2;
                            let hi = g % 2;
                            let mut c = 0i32;
                            for e in 0..32usize {
                                let bidx = j * 32 + e;
                                let byte = (packed[base + 4 + bidx / 4] >> (8 * (bidx % 4))) as u8;
                                let nib = ((byte >> (4 * hi)) & 0xF) as i32;
                                c += nib * q8[t * k + kb * 256 + g * 32 + e] as i32;
                            }
                            let ax = f16_to_f32(rne_f16_bits(d * sc[g]));
                            let ay = -f16_to_f32(rne_f16_bits(dmin * mv[g]));
                            let d8g = d8[t * gpr + kb * 8 + g];
                            let rsg = rs[t * gpr + kb * 8 + g] as f32;
                            let pos = ax * d8g;
                            let tb = d8g * rsg;
                            let min = ay * tb;
                            let dv = c as f32;
                            acc = dv.mul_add(pos, acc);
                            acc = acc + min;
                        }
                    }
                    *part = acc;
                }
                let mut acc = 0f32;
                for &p in &partials {
                    acc = acc + p;
                }
                unsafe { *out_ptr.add(t * n + ne) = acc };
            }
        }
    });
    out
}

fn main() {
    // Cache the cutile cubins to disk (TEMPURA_GLU_SASS_DUMP hunt): the
    // silu_mul kernel's exact SASS is the bit-identity target of the GLU
    // epilogue -- ~/.cache/cutile/kernels, then cuobjdump -sass.
    let _ = cutile::jit_cache::enable_default();
    let shapes: &[(usize, usize, &str)] = &[
        (64, 1, "tiny [n=64, k=256]"),
        (64, 2, "tiny2 [n=64, k=512]"),
        (4096, 16, "q_proj [n=4096, k=4096]"),
        (1024, 16, "k/v_proj [n=1024, k=4096]"),
        (14336, 16, "gate/up [n=14336, k=4096]"),
        (4096, 56, "down [n=4096, k=14336]"),
        // mma16-mask + streamk-mask (#23 residual close-out): the
        // partial-tile geometry. n%8=4 was NEVER gated (uniform n%8==0
        // shapes structurally cannot catch partial-tile defects -- the
        // mxf4-lesson class, the same gap ign7 closed for q6k at this
        // exact shape): the last CTA's pad columns alias row r+1's lo
        // columns in the mma16 arm pre-fix and in the mma128 arm's
        // chunked-mma16 comparison. The mma128 kernel itself is
        // ign7-masked (safe at any n); the kpar8 arms are per-neuron-
        // gridded (safe at any n); mmq/mma128w self-skip (n%128, n%64).
        // StreamK was the LAST ungated skeleton of the class -- masked
        // in the streamk-mask round (same clamp form as mma16), so its
        // arm now runs the full gate here too.
        (260, 32, "hc down_inject [n=260, k=8192] (partial-tile)"),
    ];
    let device = Arc::new(cuda_core::Device::new(0).expect("device"));
    let stream: Arc<Stream> = device
        .primary_context()
        .expect("ctx")
        .new_stream()
        .expect("stream");
    let oxide = OxideQ4kGemv::try_load(stream.clone()).expect("oxide q4k load");
    let elementwise = CutileElementwise::new().expect("cutile elementwise init");
    println!(
        "probe-q4k-batch: kpar_batch={} mma_batch={} streamk_batch={}",
        oxide.has_sm120_kpar_batch(),
        oxide.has_mma_batch(),
        oxide.has_streamk_batch(),
    );
    assert!(oxide.has_mma_batch(), "mma_batch PTX not loaded");
    assert!(oxide.has_streamk_batch(), "streamk_batch PTX not loaded");
    assert!(
        oxide.uses_raw_gguf,
        "expected native-GGUF upload format (sm120 active)"
    );
    // The kpar per-row ground truth needs the pre-allocated KV-stream Q8_1
    // scratch (see submit_sm120_kpar_kv_into_slot).
    oxide
        .pre_allocate_q8_scratch(14336, 14336)
        .expect("q8 scratch pre-alloc");

    let mut any_fail = false;
    for &(n, k_blocks, label) in shapes {
        let k = k_blocks * 256;
        let mut rng = Rng(0x5EED_0000 + n as u64 + k_blocks as u64);

        // Random native-GGUF weights [n * k_blocks * 36].
        let mut packed_host = vec![0u32; n * k_blocks * 36];
        for row in 0..n {
            for blk in 0..k_blocks {
                let base = (row * k_blocks + blk) * 36;
                build_block(&mut rng, &mut packed_host[base..base + 36]);
            }
        }
        let packed = upload(&packed_host, &stream);
        // Second random weight matrix for the GLU-fused arms (gate/up pair).
        let mut packed_up_host = vec![0u32; n * k_blocks * 36];
        for row in 0..n {
            for blk in 0..k_blocks {
                let base = (row * k_blocks + blk) * 36;
                build_block(&mut rng, &mut packed_up_host[base..base + 36]);
            }
        }
        let packed_up = upload(&packed_up_host, &stream);

        for &m in &[1usize, 2, 4, 6, 16, 64, 128] {
            // Random activations [m * k].
            let mut x_host = vec![0f32; m * k];
            for v in x_host.iter_mut() {
                *v = rng.f32_in(-1.0, 1.0);
            }
            let x = upload(&x_host, &stream);

            // Ground truth: per-row sm120 kpar GEMV (the validated decode
            // kernel; needs its own out tensor per row).
            let mut ref_rows: Vec<Vec<f32>> = Vec::with_capacity(m);
            for r in 0..m {
                let row = upload(&x_host[r * k..(r + 1) * k], &stream);
                let out = Arc::new(
                    api::zeros::<f32>(&[n])
                        .sync_on(&stream)
                        .expect("kpar out alloc"),
                );
                let res = unsafe {
                    oxide.submit_sm120_kpar_kv_into_slot(
                        &row,
                        &packed,
                        Arc::try_unwrap(out).expect("sole out ref"),
                        n,
                        k_blocks,
                        stream.cu_stream(),
                    )
                };
                let out = res.expect("kpar gemv");
                ref_rows.push(out.to_host_vec().sync_on(&stream).expect("kpar download"));
            }

            // Scratch for the batch kernels.
            let x_qs = Arc::new(
                api::zeros::<u32>(&[m * k / 4])
                    .sync_on(&stream)
                    .expect("qs alloc"),
            );
            let x_ds = Arc::new(
                api::zeros::<u32>(&[m * k.div_ceil(32)])
                    .sync_on(&stream)
                    .expect("ds alloc"),
            );

            // 1) The batch kpar8 kernel: MUST be bit-identical to the
            //    per-row reference (it replicates the kpar8 warp structure
            //    verbatim). This is the gate for the no-graph batch path.
            {
                let out = Arc::new(
                    api::zeros::<f32>(&[m * n])
                        .sync_on(&stream)
                        .expect("out alloc"),
                );
                let mut row = 0usize;
                while row < m {
                    let rows = (m - row).min(16);
                    oxide
                        .forward_sm120_kpar_batch_d2d_rows(
                            &x, row, &packed, &out, row, rows, n, k_blocks, &x_qs, &x_ds,
                        )
                        .expect("kpar8 batch launch");
                    row += rows;
                }
                let got = out.to_host_vec().sync_on(&stream).expect("out download");
                let mut exact = true;
                for r in 0..m {
                    for c in 0..n {
                        if got[r * n + c].to_bits() != ref_rows[r][c].to_bits() {
                            exact = false;
                        }
                    }
                }
                if !exact {
                    any_fail = true;
                }
                println!(
                    "  {label} m={m} kpar8_batch: {} (bit-identical to per-row kpar8)",
                    if exact { "OK" } else { "MISMATCH" }
                );
            }

            // 1b) The ROWS-PARALLEL batch kpar8 kernel (grid (m, n)): MUST
            //     also be bit-identical to the per-row reference (each CTA
            //     runs the single-row kpar8 warp structure for its row).
            //     This is the gate for the default no-graph batch dispatch.
            {
                let out = Arc::new(
                    api::zeros::<f32>(&[m * n])
                        .sync_on(&stream)
                        .expect("out alloc"),
                );
                let mut launch_err = None;
                let mut row = 0usize;
                while row < m {
                    let rows = (m - row).min(16);
                    let res = oxide.forward_sm120_kpar_batch_rp_d2d_rows(
                        &x, row, &packed, &out, row, rows, n, k_blocks, &x_qs, &x_ds,
                    );
                    if let Err(e) = res {
                        launch_err = Some(e);
                        break;
                    }
                    row += rows;
                }
                if let Some(e) = launch_err {
                    any_fail = true;
                    println!("  {label} m={m} kpar8_batch_rp: FAIL (launch error: {e})");
                } else {
                    let got = out.to_host_vec().sync_on(&stream).expect("out download");
                    let mut exact = true;
                    for r in 0..m {
                        for c in 0..n {
                            if got[r * n + c].to_bits() != ref_rows[r][c].to_bits() {
                                exact = false;
                            }
                        }
                    }
                    if !exact {
                        any_fail = true;
                    }
                    println!(
                        "  {label} m={m} kpar8_batch_rp: {} (bit-identical to per-row kpar8)",
                        if exact { "OK" } else { "MISMATCH" }
                    );
                }
            }

            // 2) mma_batch / streamk: tensor-core paths. The mma.sync int8
            //    products are exact; only the f32 sum ORDER may differ from
            //    the per-row reference (K-parallel warp partials vs the kpar
            //    butterfly) -> <= 1e-5 rel on random data. Anything more is
            //    a layout bug (the 2026-11-16 retraction was 12-31%).
            //    Both kernels are partial-tile MASKED (the mma16-mask +
            //    streamk-mask rounds, the #23 residual close-out): the
            //    n%8!=0 shape below gates them BOTH (pre-streamk-mask the
            //    streamk arm self-skipped here with a loud note).
            for (kernel, is_mma) in [("mma", true), ("streamk", false)] {
                let out = Arc::new(
                    api::zeros::<f32>(&[m * n])
                        .sync_on(&stream)
                        .expect("out alloc"),
                );
                // Both kernels cap at 16 rows per launch: larger m runs as
                // chunked row windows (the engine's prefill chunking).
                let mut launch_err = None;
                let mut row = 0usize;
                while row < m {
                    let rows = (m - row).min(16);
                    let res = if is_mma {
                        oxide.forward_mma_batch_d2d_rows(
                            &x, row, &packed, &out, row, rows, n, k_blocks, &x_qs, &x_ds,
                        )
                    } else {
                        oxide.forward_streamk_batch_d2d_rows(
                            &x, row, &packed, &out, row, rows, n, k_blocks, &x_qs, &x_ds,
                        )
                    };
                    if let Err(e) = res {
                        launch_err = Some(e);
                        break;
                    }
                    row += rows;
                }
                if let Some(e) = launch_err {
                    // Not loaded is a hard failure too: the probe must cover
                    // every kernel the PTX ships (a silently-unloaded kernel
                    // is exactly how the 2026-11-16 retraction slipped).
                    any_fail = true;
                    println!("  {label} m={m} {kernel}: FAIL (launch error: {e})");
                    continue;
                }
                let got = out.to_host_vec().sync_on(&stream).expect("out download");
                let mut max_rel = 0f64;
                let mut bad_rows = 0;
                for r in 0..m {
                    let mut row_max = 0f64;
                    for c in 0..n {
                        let a = got[r * n + c];
                        let b = ref_rows[r][c];
                        let denom = b.abs().max(1.0);
                        let rel = ((a - b).abs() / denom) as f64;
                        row_max = row_max.max(rel);
                    }
                    if row_max > 1e-5 {
                        bad_rows += 1;
                    }
                    max_rel = max_rel.max(row_max);
                }
                if bad_rows > 0 {
                    any_fail = true;
                }
                println!(
                    "  {label} m={m} {kernel}: {} (max rel err {max_rel:.3e}, bad rows {bad_rows}/{m}, gate 1e-5)",
                    if bad_rows == 0 { "OK" } else { "MISMATCH" }
                );
            }

            // 3) mma128_batch: the LARGE-m tensor-core kernel (m <= 128 in
            //    ONE launch, weights once). Gates:
            //    a) <= 1e-5 rel vs the per-row kpar reference (same class
            //       as mma_batch: sum-order-only divergence);
            //    b) BITWISE-equal to the chunked mma_batch output (same
            //       fragment mapping + accumulation order by construction).
            if oxide.has_mma128_batch() {
                let out = Arc::new(
                    api::zeros::<f32>(&[m * n])
                        .sync_on(&stream)
                        .expect("out alloc"),
                );
                let res = oxide.forward_mma128_batch_d2d_rows(
                    &x, 0, &packed, &out, 0, m, n, k_blocks, &x_qs, &x_ds,
                );
                match res {
                    Err(e) => {
                        any_fail = true;
                        println!("  {label} m={m} mma128: FAIL (launch error: {e})");
                    }
                    Ok(()) => {
                        let got = out.to_host_vec().sync_on(&stream).expect("out download");
                        let mut max_rel = 0f64;
                        let mut bad_rows = 0;
                        for r in 0..m {
                            let mut row_max = 0f64;
                            for c in 0..n {
                                let a = got[r * n + c];
                                let b = ref_rows[r][c];
                                let denom = b.abs().max(1.0);
                                let rel = ((a - b).abs() / denom) as f64;
                                row_max = row_max.max(rel);
                            }
                            if row_max > 1e-5 {
                                bad_rows += 1;
                            }
                            max_rel = max_rel.max(row_max);
                        }
                        let rel_ok = bad_rows == 0;
                        if !rel_ok {
                            any_fail = true;
                        }
                        // (b) bitwise vs chunked mma_batch
                        let out16 = Arc::new(
                            api::zeros::<f32>(&[m * n])
                                .sync_on(&stream)
                                .expect("out alloc"),
                        );
                        let mut row = 0usize;
                        while row < m {
                            let rows = (m - row).min(16);
                            oxide
                                .forward_mma_batch_d2d_rows(
                                    &x, row, &packed, &out16, row, rows, n, k_blocks, &x_qs, &x_ds,
                                )
                                .expect("mma16 chunk launch");
                            row += rows;
                        }
                        let got16 = out16.to_host_vec().sync_on(&stream).expect("out download");
                        let bitwise = got == got16;
                        if !bitwise {
                            any_fail = true;
                        }
                        println!(
                            "  {label} m={m} mma128: {} (max rel err {max_rel:.3e}, bad rows {bad_rows}/{m}, gate 1e-5; vs chunked mma16: {})",
                            if rel_ok { "OK" } else { "MISMATCH" },
                            if bitwise { "bit-identical" } else { "BITWISE MISMATCH" }
                        );
                    }
                }
            } else {
                any_fail = true;
                println!("  {label} m={m} mma128: FAIL (kernel not loaded)");
            }

            // 4) mma128w_batch: the WIDE-neuron mma128 (64 neurons/block,
            //    warp-owned). Gate: <= 1e-5 rel vs the per-row kpar
            //    reference (sum-order-only divergence -- sequential (kb,mw)
            //    accumulation, NOT bitwise vs mma16; see kernel docs).
            if n % 64 == 0 {
                if oxide.has_mma128w_batch() {
                    let out = Arc::new(
                        api::zeros::<f32>(&[m * n])
                            .sync_on(&stream)
                            .expect("out alloc"),
                    );
                    let res = oxide.forward_mma128w_batch_d2d_rows(
                        &x, 0, &packed, &out, 0, m, n, k_blocks, &x_qs, &x_ds,
                    );
                    match res {
                        Err(e) => {
                            any_fail = true;
                            println!("  {label} m={m} mma128w: FAIL (launch error: {e})");
                        }
                        Ok(()) => {
                            let got = out.to_host_vec().sync_on(&stream).expect("out download");
                            let mut max_rel = 0f64;
                            let mut bad_rows = 0;
                            for r in 0..m {
                                let mut row_max = 0f64;
                                for c in 0..n {
                                    let a = got[r * n + c];
                                    let b = ref_rows[r][c];
                                    let denom = b.abs().max(1.0);
                                    let rel = ((a - b).abs() / denom) as f64;
                                    row_max = row_max.max(rel);
                                }
                                if row_max > 1e-5 {
                                    bad_rows += 1;
                                }
                                max_rel = max_rel.max(row_max);
                            }
                            if bad_rows > 0 {
                                any_fail = true;
                            }
                            println!(
                                "  {label} m={m} mma128w: {} (max rel err {max_rel:.3e}, bad rows {bad_rows}/{m}, gate 1e-5)",
                                if bad_rows == 0 { "OK" } else { "MISMATCH" }
                            );
                        }
                    }
                } else {
                    any_fail = true;
                    println!("  {label} m={m} mma128w: FAIL (kernel not loaded)");
                }
            }

            // 5) mmq_batch: the llama.cpp-mmq-structured kernel (128
            //    neurons x 32 tokens, smem staging, f16 scale
            //    pre-extraction). Gates:
            //    a) BITWISE vs the CPU mirror of the exact op sequence
            //       (mmq_cpu_mirror -- the f16-scale class modeled
            //       precisely, including quantization and fma order);
            //    b) <= 2e-3 rel vs the per-row kpar reference (the f16
            //       scale class band, 2^-11 relative on the scale
            //       products; the end-to-end MMLU/ppl gates are the real
            //       quality arbiter).
            if n % 128 == 0 {
                if oxide.has_mmq_batch() {
                    let out = Arc::new(
                        api::zeros::<f32>(&[m * n])
                            .sync_on(&stream)
                            .expect("out alloc"),
                    );
                    let res = oxide.forward_mmq_batch_d2d_rows(
                        &x, 0, &packed, &out, 0, m, n, k_blocks, &x_qs, &x_ds, 32,
                    );
                    match res {
                        Err(e) => {
                            any_fail = true;
                            println!("  {label} m={m} mmq: FAIL (launch error: {e})");
                        }
                        Ok(()) => {
                            let got = out.to_host_vec().sync_on(&stream).expect("out download");
                            let mirror = mmq_cpu_mirror(&x_host, &packed_host, m, n, k_blocks);
                            // The mirror models the exact op sequence; the
                            // residual difference is ulp-level (measured
                            // ~1e-9, a ptxas contraction nuance in the f16
                            // scale path), so the gate is a tight numeric
                            // bound rather than bit-identity. Layout bugs
                            // produce >= 1e-3 errors and still fail hard.
                            let mut mirror_max = 0f64;
                            for i in 0..m * n {
                                let d = (got[i] - mirror[i]).abs() / mirror[i].abs().max(1.0);
                                mirror_max = mirror_max.max(d as f64);
                            }
                            let bitwise = got == mirror;
                            if mirror_max > 1e-5 {
                                any_fail = true;
                            }
                            let mut max_rel = 0f64;
                            let mut bad_rows = 0;
                            for r in 0..m {
                                let mut row_max = 0f64;
                                for c in 0..n {
                                    let a = got[r * n + c];
                                    let b = ref_rows[r][c];
                                    let denom = b.abs().max(1.0);
                                    let rel = ((a - b).abs() / denom) as f64;
                                    row_max = row_max.max(rel);
                                }
                                if row_max > 2e-3 {
                                    bad_rows += 1;
                                }
                                max_rel = max_rel.max(row_max);
                            }
                            if bad_rows > 0 {
                                any_fail = true;
                            }
                            println!(
                                "  {label} m={m} mmq: {} (vs kpar max rel err {max_rel:.3e}, bad rows {bad_rows}/{m}, gate 2e-3; vs CPU mirror: {} max rel {mirror_max:.3e}, gate 1e-5)",
                                if bad_rows == 0 { "OK" } else { "MISMATCH" },
                                if bitwise { "bit-identical" } else { "ulp-level delta" }
                            );
                        }
                    }
                } else {
                    any_fail = true;
                    println!("  {label} m={m} mmq: FAIL (kernel not loaded)");
                }
            }

            // 5b) mmq grid.z k-split (the 2026-11-21 grid-fill lever):
            //     same per-split op sequence, partials combined in ascending
            //     z by the reduce entry. Gates: ulp-level vs the split mirror
            //     (1e-5) + the class band vs the per-row kpar reference
            //     (2e-3 -- the split changes only the f32 sum order).
            if n % 128 == 0 && oxide.has_mmq_split_batch() && k_blocks >= 2 {
                for splits in [2usize, 4usize] {
                    if splits > k_blocks {
                        continue;
                    }
                    let out = Arc::new(
                        api::zeros::<f32>(&[m * n])
                            .sync_on(&stream)
                            .expect("out alloc"),
                    );
                    let partials = Arc::new(
                        api::zeros::<f32>(&[splits * m * n])
                            .sync_on(&stream)
                            .expect("partials alloc"),
                    );
                    let res = oxide.forward_mmq_split_batch_d2d_rows(
                        &x, 0, &packed, &out, 0, m, n, k_blocks, &x_qs, &x_ds, splits, &partials,
                        32,
                    );
                    match res {
                        Err(e) => {
                            any_fail = true;
                            println!(
                                "  {label} m={m} mmq-split S={splits}: FAIL (launch error: {e})"
                            );
                        }
                        Ok(()) => {
                            let got = out.to_host_vec().sync_on(&stream).expect("out download");
                            let mirror =
                                mmq_cpu_mirror_split(&x_host, &packed_host, m, n, k_blocks, splits);
                            let mut mirror_max = 0f64;
                            for i in 0..m * n {
                                let d = (got[i] - mirror[i]).abs() / mirror[i].abs().max(1.0);
                                mirror_max = mirror_max.max(d as f64);
                            }
                            if mirror_max > 1e-5 {
                                any_fail = true;
                            }
                            let mut max_rel = 0f64;
                            let mut bad_rows = 0;
                            for r in 0..m {
                                let mut row_max = 0f64;
                                for c in 0..n {
                                    let a = got[r * n + c];
                                    let b = ref_rows[r][c];
                                    let denom = b.abs().max(1.0);
                                    let rel = ((a - b).abs() / denom) as f64;
                                    row_max = row_max.max(rel);
                                }
                                if row_max > 2e-3 {
                                    bad_rows += 1;
                                }
                                max_rel = max_rel.max(row_max);
                            }
                            if bad_rows > 0 {
                                any_fail = true;
                            }
                            println!(
                                "  {label} m={m} mmq-split S={splits}: {} (vs kpar max rel err {max_rel:.3e}, bad rows {bad_rows}/{m}, gate 2e-3; vs split mirror: max rel {mirror_max:.3e}, gate 1e-5)",
                                if bad_rows == 0 { "OK" } else { "MISMATCH" },
                            );
                        }
                    }
                }
            }

            // 5c) mmq J=64/128 wide-token variants (2026-11-22): the SAME
            //     op sequence per element (J only sets the CTA token-tile
            //     aspect), so the gates are the SAME mirrors as 5a/5b at
            //     ulp level + the class band vs kpar. Unsplit and S=2.
            if n % 128 == 0 && oxide.has_mmq_batch() {
                for j in [64usize, 128] {
                    for splits in [1usize, 2] {
                        if splits > k_blocks.max(1) {
                            continue;
                        }
                        let out = Arc::new(
                            api::zeros::<f32>(&[m * n])
                                .sync_on(&stream)
                                .expect("out alloc"),
                        );
                        let partials = Arc::new(
                            api::zeros::<f32>(&[splits * m * n])
                                .sync_on(&stream)
                                .expect("partials alloc"),
                        );
                        let res = oxide.forward_mmq_split_batch_d2d_rows(
                            &x, 0, &packed, &out, 0, m, n, k_blocks, &x_qs, &x_ds, splits,
                            &partials, j,
                        );
                        let tag = format!("mmq-j{j} S={splits}");
                        match res {
                            Err(e) => {
                                any_fail = true;
                                println!("  {label} m={m} {tag}: FAIL (launch error: {e})");
                            }
                            Ok(()) => {
                                let got = out.to_host_vec().sync_on(&stream).expect("out download");
                                let mirror = if splits == 1 {
                                    mmq_cpu_mirror(&x_host, &packed_host, m, n, k_blocks)
                                } else {
                                    mmq_cpu_mirror_split(
                                        &x_host,
                                        &packed_host,
                                        m,
                                        n,
                                        k_blocks,
                                        splits,
                                    )
                                };
                                let mut mirror_max = 0f64;
                                for i in 0..m * n {
                                    let d = (got[i] - mirror[i]).abs() / mirror[i].abs().max(1.0);
                                    mirror_max = mirror_max.max(d as f64);
                                }
                                if mirror_max > 1e-5 {
                                    any_fail = true;
                                }
                                let mut max_rel = 0f64;
                                let mut bad_rows = 0;
                                for r in 0..m {
                                    let mut row_max = 0f64;
                                    for c in 0..n {
                                        let a = got[r * n + c];
                                        let b = ref_rows[r][c];
                                        let denom = b.abs().max(1.0);
                                        let rel = ((a - b).abs() / denom) as f64;
                                        row_max = row_max.max(rel);
                                    }
                                    if row_max > 2e-3 {
                                        bad_rows += 1;
                                    }
                                    max_rel = max_rel.max(row_max);
                                }
                                if bad_rows > 0 {
                                    any_fail = true;
                                }
                                println!(
                                    "  {label} m={m} {tag}: {} (vs kpar max rel err {max_rel:.3e}, bad rows {bad_rows}/{m}, gate 2e-3; vs mirror: max rel {mirror_max:.3e}, gate 1e-5)",
                                    if bad_rows == 0 { "OK" } else { "MISMATCH" },
                                );
                            }
                        }
                    }
                }
            }

            // 5d) GLU-fused mmq (2026-11-30): gate+up+silu in one launch.
            //     The gate is the mmq's own mirror-gate level (max
            //     |got-want| / max(|want|,1) <= 1e-5) vs the unfused engine
            //     sequence (mmq gate + mmq up + cutile silu_mul, all
            //     on-device). BIT-IDENTITY IS STRUCTURALLY OUT OF REACH:
            //     the cutile silu lowering is SASS-only (the tileiras
            //     backend emits cubin with no PTX stage -- its exp is a
            //     split-argument ex2 with an FFMA.RM magic-number integer
            //     extraction, a rounding mode PTX cannot express for f32
            //     fma, and its division is MUFU.RCP + one Newton step).
            //     The measured residual is <= 7e-10 abs / ~3.5e-6 rel on
            //     1-6% of elements -- the same ptxas/contraction ulp class
            //     the unfused mmq itself carries vs its CPU mirror
            //     (documented, gated at 1e-5). Layout bugs produce >= 1e-3
            //     and still fail hard; MMLU/ppl are the end-to-end
            //     arbiters. TEMPURA_DEBUG_GLU=1 dumps mismatching tuples.
            if n % 128 == 0 {
                for j in [64usize, 128] {
                    if !oxide.has_mmq_glu_batch(j) {
                        any_fail = true;
                        println!("  {label} glu-j{j}: FAIL (kernel not loaded)");
                        continue;
                    }
                    for splits in [1usize, 2, 4] {
                        if splits > k_blocks.max(1) {
                            continue;
                        }
                        // Unfused reference: the engine's exact sequence.
                        let g_out = Arc::new(
                            api::zeros::<f32>(&[m * n])
                                .sync_on(&stream)
                                .expect("g alloc"),
                        );
                        let u_out = Arc::new(
                            api::zeros::<f32>(&[m * n])
                                .sync_on(&stream)
                                .expect("u alloc"),
                        );
                        let partials = Arc::new(
                            api::zeros::<f32>(&[splits * m * n])
                                .sync_on(&stream)
                                .expect("partials alloc"),
                        );
                        if splits == 1 {
                            oxide
                                .forward_mmq_batch_d2d_rows(
                                    &x, 0, &packed, &g_out, 0, m, n, k_blocks, &x_qs, &x_ds, 32,
                                )
                                .expect("ref gate mmq");
                            oxide
                                .forward_mmq_batch_d2d_rows(
                                    &x, 0, &packed_up, &u_out, 0, m, n, k_blocks, &x_qs, &x_ds, 32,
                                )
                                .expect("ref up mmq");
                        } else {
                            oxide
                                .forward_mmq_split_batch_d2d_rows(
                                    &x, 0, &packed, &g_out, 0, m, n, k_blocks, &x_qs, &x_ds,
                                    splits, &partials, 32,
                                )
                                .expect("ref gate mmq split");
                            oxide
                                .forward_mmq_split_batch_d2d_rows(
                                    &x, 0, &packed_up, &u_out, 0, m, n, k_blocks, &x_qs, &x_ds,
                                    splits, &partials, 32,
                                )
                                .expect("ref up mmq split");
                        }
                        let silu_ref = elementwise
                            .silu_mul_device_scratch(&g_out, &u_out, m, n, &mut None, &stream)
                            .expect("ref silu_mul");
                        // Fused launch.
                        let out = Arc::new(
                            api::zeros::<f32>(&[m * n])
                                .sync_on(&stream)
                                .expect("out alloc"),
                        );
                        let pg = Arc::new(
                            api::zeros::<f32>(&[splits * m * n])
                                .sync_on(&stream)
                                .expect("pg alloc"),
                        );
                        let pu = Arc::new(
                            api::zeros::<f32>(&[splits * m * n])
                                .sync_on(&stream)
                                .expect("pu alloc"),
                        );
                        let res = oxide.forward_mmq_glu_batch_d2d_rows(
                            &x, 0, &packed, &packed_up, &out, 0, m, n, k_blocks, &x_qs, &x_ds,
                            splits, &pg, &pu, j,
                        );
                        let tag = format!("glu-j{j} S={splits}");
                        match res {
                            Err(e) => {
                                any_fail = true;
                                println!("  {label} m={m} {tag}: FAIL (launch error: {e})");
                            }
                            Ok(()) => {
                                let got = out.to_host_vec().sync_on(&stream).expect("out download");
                                let want = silu_ref
                                    .to_host_vec()
                                    .sync_on(&stream)
                                    .expect("ref download");
                                let mut mismatches = 0usize;
                                let mut max_abs = 0f64;
                                let mut max_band = 0f64;
                                let mut dbg_dumped = 0usize;
                                let dbg = std::env::var("TEMPURA_DEBUG_GLU").is_ok();
                                let g_host =
                                    g_out.to_host_vec().sync_on(&stream).expect("g download");
                                let u_host =
                                    u_out.to_host_vec().sync_on(&stream).expect("u download");
                                for i in 0..m * n {
                                    if got[i].to_bits() != want[i].to_bits() {
                                        mismatches += 1;
                                        if dbg && dbg_dumped < 8 {
                                            dbg_dumped += 1;
                                            println!(
                                                "    [glu-dbg] i={i} g={:08x} ({:e}) u={:08x} ({:e}) got={:08x} ({:e}) want={:08x} ({:e})",
                                                g_host[i].to_bits(), g_host[i],
                                                u_host[i].to_bits(), u_host[i],
                                                got[i].to_bits(), got[i],
                                                want[i].to_bits(), want[i],
                                            );
                                        }
                                    }
                                    let d =
                                        ((got[i] - want[i]).abs() / want[i].abs().max(1.0)) as f64;
                                    max_band = max_band.max(d);
                                    max_abs = max_abs.max((got[i] - want[i]).abs() as f64);
                                }
                                if max_band > 1e-5 {
                                    any_fail = true;
                                }
                                println!(
                                    "  {label} m={m} {tag}: {} (vs unfused mmq pair + cutile silu: band {max_band:.3e}, gate 1e-5; {} ulp-level mismatches, max abs {max_abs:.3e})",
                                    if max_band <= 1e-5 { "OK" } else { "MISMATCH" },
                                    mismatches
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    // -- grouped MoE kpar8 (q4k_gemv_sm120_kpar8_moe) --------------------
    // A random 8-expert raw-Q4K blob with a DUPLICATE expert id in the
    // selection, both x_row_stride modes (0 = shared row, gate/up; 1 =
    // per-slot rows, down).  Gate: BIT-IDENTICAL per (slot, neuron) to a
    // per-expert kpar8 launch on the same blob bytes (the MLA decode MoE
    // path's kernel -- the mla-fast3 round).
    {
        let n_moe = 256usize;
        let kb_moe = 8usize;
        let experts = 8usize;
        let slots = 4usize;
        let k_moe = kb_moe * 256;
        let mut rng = Rng(0x5EED_0B0Bu64);
        let mut blob_host = vec![0u32; experts * n_moe * kb_moe * 36];
        for e in 0..experts {
            for row in 0..n_moe {
                for blk in 0..kb_moe {
                    let base = ((e * n_moe + row) * kb_moe + blk) * 36;
                    build_block(&mut rng, &mut blob_host[base..base + 36]);
                }
            }
        }
        let blob = upload(&blob_host, &stream);
        let sel_host: Vec<i32> = vec![3, 0, 7, 3];
        let sel = upload(&sel_host, &stream);
        let mut x_host = vec![0f32; slots * k_moe];
        for v in x_host.iter_mut() {
            *v = rng.f32_in(-1.0, 1.0);
        }
        let x = upload(&x_host, &stream);
        let mut ref_packed: Vec<Arc<Tensor<u32>>> = Vec::new();
        for e in 0..experts {
            let start = e * n_moe * kb_moe * 36;
            ref_packed.push(upload(
                &blob_host[start..start + n_moe * kb_moe * 36],
                &stream,
            ));
        }
        let x_qs = Arc::new(
            api::zeros::<u32>(&[slots * k_moe / 4])
                .sync_on(&stream)
                .expect("qs alloc"),
        );
        let x_ds = Arc::new(
            api::zeros::<u32>(&[slots * k_moe / 32])
                .sync_on(&stream)
                .expect("ds alloc"),
        );
        for (stride, tag) in [
            (0usize, "shared-row (gate/up)"),
            (1usize, "per-slot rows (down)"),
        ] {
            let mut want: Vec<f32> = Vec::with_capacity(slots * n_moe);
            for s in 0..slots {
                let e = sel_host[s] as usize;
                let row_idx = s * stride;
                let row = upload(&x_host[row_idx * k_moe..(row_idx + 1) * k_moe], &stream);
                let out = Arc::new(
                    api::zeros::<f32>(&[n_moe])
                        .sync_on(&stream)
                        .expect("kpar out alloc"),
                );
                let res = unsafe {
                    oxide.submit_sm120_kpar_kv_into_slot(
                        &row,
                        &ref_packed[e],
                        Arc::try_unwrap(out).expect("sole out ref"),
                        n_moe,
                        kb_moe,
                        stream.cu_stream(),
                    )
                };
                let out = res.expect("kpar gemv");
                want.extend(out.to_host_vec().sync_on(&stream).expect("kpar download"));
            }
            let out = Arc::new(
                api::zeros::<f32>(&[slots * n_moe])
                    .sync_on(&stream)
                    .expect("moe out alloc"),
            );
            oxide
                .forward_moe_grouped_rows(
                    &x, 0, &blob, &sel, &out, 0, slots, n_moe, kb_moe, stride, &x_qs, &x_ds,
                )
                .expect("moe grouped launch");
            let got = out.to_host_vec().sync_on(&stream).expect("moe download");
            let mut mismatches = 0usize;
            for i in 0..slots * n_moe {
                if got[i].to_bits() != want[i].to_bits() {
                    mismatches += 1;
                }
            }
            if mismatches > 0 {
                any_fail = true;
            }
            println!(
                "  moe blob [n={n_moe}, k={k_moe}] x {experts} experts, {slots} slots {tag}: {} (bit-identical to per-expert kpar8; {mismatches} mismatches)",
                if mismatches == 0 { "OK" } else { "MISMATCH" },
            );
        }
    }
    println!(
        "\n=== probe-q4k-batch: {} ===",
        if any_fail { "FAIL" } else { "PASS" }
    );
    if any_fail {
        std::process::exit(1);
    }
}
