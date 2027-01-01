// bench-probe-q6k-batch -- correctness cross-validation of the sm_120 Q6K
// batch GEMV kernels against the per-row kpar GEMV on RANDOM native-GGUF
// Q6K blocks.
//
// Kernels probed:
//   1. q6k_gemv_sm120_kpar8_db_batch (the NEW no-graph batch kernel): MUST
//      be bit-identical per row to the per-row kpar dispatch (which selects
//      the dual-block direct-load kpar8_db variant by default -- the kernel
//      the no-graph serving path launches per row). This is the gate for
//      routing gemm_any_d2d_batch's Q6K arm through it.
//   2. q6k_gemv_sm120_batch (the EXISTING two-phase graph-path kernel):
//      informational. Its cross-warp reduction is a 3-step lane butterfly,
//      not the per-row kernel's sequential thread-0 sum, so bit-identity is
//      NOT expected -- printed for the record (it stays on the equal-
//      position graph paths where the captured composition is fixed).
//   3. q6k_mma128_batch_sm120 (exact-int f32-scale class) vs a CPU f64
//      reference from the same quantized activations (cancellation-aware
//      gate).
//   4. q6k_mmq_batch_sm120 (the mmq-structured kernel, f16 (d*sc) class,
//      2026-11-20): gated TWO ways -- ulp-level vs a CPU mirror of the
//      EXACT op sequence (q6k_mmq_cpu_mirror, incl. the quantizer's
//      truncating f16 d8 and the single product->f16 rounding), and the
//      f16 class band vs the mma128 output with a cancellation-aware
//      2e-3*abssum gate (a naive rel-to-result gate false-positives on
//      cancellative sums -- the mirror's abssum bug on 2026-11-20 did
//      exactly that and cost a long divergence hunt; keep |.| on the
//      abssum terms).
//
// Why random data: uniform/simple data cannot catch layout bugs (the
// mxf4-gemv / q4k-streamk lessons). Includes an lm_head-shaped probe
// (n = 128256) -- the largest n the no-graph path dispatches.
//
// Run: scripts/gpu-remote.sh bench probe-q6k-batch

use cuda_core::Stream;
use cutile::api;
use cutile::prelude::{DeviceOp, ToHostVec};
use cutile::tensor::Tensor;
use std::sync::Arc;
use tempura_kernels::ggml::helpers::{f16_to_f32, f32_to_f16};
use tempura_kernels::oxide_q6k_gemv_host::OxideQ6kGemv;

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
/// rounds the exact product to nearest-even). Input is an exactly-
/// representable f16 x small-int product (d is f16-exact, |sc| <= 128).
fn rne_f16_bits(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 31) as u16) << 15;
    let exp = ((x >> 23) & 0xff) as i32;
    let mant = (x & 0x7fffff) as u32;
    if exp == 0xff {
        return sign | 0x7c00;
    }
    if exp == 0 {
        return sign;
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
    let mut m = m24 >> 13;
    let rem = m24 & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (m & 1) == 1) {
        m += 1;
    }
    if m >= 0x800 {
        let e16b = e16 + 1;
        if e16b >= 31 {
            return sign | 0x7c00;
        }
        return sign | ((e16b as u16) << 10);
    }
    sign | ((e16 as u16) << 10) | (m & 0x3ff) as u16
}

/// CPU mirror of `q6k_mmq_batch_sm120`'s EXACT op sequence: Q8_1 activation
/// quantization identical to `quantize_q8_1` (amax/127, round-half-away,
/// clamp +-127, f16 d8 via the TRUNCATING converter), f16 (d*sc) scale
/// pre-extraction (`mul.f16` RNE -- d is exactly f16-representable since
/// the GGUF stores it as f16), exact int32 (weight-32-bias-corrected) x q8
/// dot per (row, neuron, k16 sub-block) via the SWAR-equivalent values, and
/// the f32 epilogue acc = fma(cvt(D_sub), ax_sub * d8, acc) in (kb, gw,
/// sub) order. Ulp-comparable to the kernel output. Also returns the
/// per-element abssum (Σ|D*P| terms) for the cancellation-aware class
/// band gate.
fn q6k_mmq_cpu_mirror(
    x: &[f32],
    packed: &[u32],
    m: usize,
    n: usize,
    k_blocks: usize,
) -> (Vec<f32>, Vec<f64>) {
    q6k_mmq_cpu_mirror_split(x, packed, m, n, k_blocks, 1)
}

/// Split variant: models `forward_mmq_split_batch_d2d_rows` exactly -- each
/// split z accumulates its k-block range in (kb, gw, sub) order into a
/// private f32 partial, then the reduce entry adds the partials in ascending
/// z (out = 0.0 + p0 + p1 + ...). splits == 1 reduces to the unsplit mirror.
#[allow(clippy::too_many_arguments)]
fn q6k_mmq_cpu_mirror_split(
    x: &[f32],
    packed: &[u32],
    m: usize,
    n: usize,
    k_blocks: usize,
    splits: usize,
) -> (Vec<f32>, Vec<f64>) {
    let k = k_blocks * 256;
    let gpr = k / 32;
    let mut q8 = vec![0i8; m * k];
    let mut d8g = vec![0f32; m * gpr];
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
            for (t, &v) in vals.iter().enumerate() {
                let qf = v / d;
                let rounded = (qf + if qf >= 0.0 { 0.5 } else { -0.5 }) as i32;
                q8[r * k + g * 32 + t] = rounded.clamp(-127, 127) as i8;
            }
            d8g[r * gpr + g] = f16_to_f32(oxide_f32_to_f16_bits(d));
        }
    }
    let mut out = vec![0f32; m * n];
    let mut abssum = vec![0f64; m * n];
    let out_ptr = out.as_mut_ptr();
    let abs_ptr = abssum.as_mut_ptr();
    tempura_kernels::inference_pool::par_run(n, |ne0, ne1| {
        for t in 0..m {
            for ne in ne0..ne1 {
                let mut partials = vec![0f32; splits];
                for (z, part) in partials.iter_mut().enumerate() {
                    let kb_lo = z * k_blocks / splits;
                    let kb_hi = (z + 1) * k_blocks / splits;
                    let mut acc = 0f32;
                    let mut ab = 0f64;
                    for kb in kb_lo..kb_hi {
                        let base = (ne * k_blocks + kb) * 53;
                        let d = f32::from_bits(packed[base]);
                        let mut ax = [0f32; 16];
                        for s in 0..16usize {
                            let scw = packed[base + 1 + (s >> 2)];
                            let sc = ((scw >> (8 * (s & 3))) & 0xFF) as i32 - 128;
                            ax[s] = f16_to_f32(rne_f16_bits(d * sc as f32));
                        }
                        for gw in 0..8usize {
                            let fal = ax[2 * gw];
                            let fah = ax[2 * gw + 1];
                            let d8v = d8g[t * gpr + kb * 8 + gw];
                            let p = fal * d8v;
                            let q = fah * d8v;
                            let mut d1 = 0i32;
                            let mut d2 = 0i32;
                            for b in 0..32usize {
                                let elem = kb * 256 + gw * 32 + b;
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
                                let w6 = ((nib | (bits << 4)) as i32 - 32) as i8 as i32;
                                let a8 = q8[t * k + elem] as i32;
                                if b < 16 {
                                    d1 += w6 * a8;
                                } else {
                                    d2 += w6 * a8;
                                }
                            }
                            acc = (d1 as f32).mul_add(p, acc);
                            acc = (d2 as f32).mul_add(q, acc);
                            ab += (d1 as f32 * p).abs() as f64;
                            ab += (d2 as f32 * q).abs() as f64;
                        }
                    }
                    *part = acc;
                    unsafe {
                        *abs_ptr.add(t * n + ne) += ab;
                    }
                }
                let mut acc = 0f32;
                for &p in &partials {
                    acc = acc + p;
                }
                unsafe {
                    *out_ptr.add(t * n + ne) = acc;
                }
            }
        }
    });
    (out, abssum)
}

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

/// Build one native-GGUF Q6K block (53 u32) from random parameters.
///
/// Layout: u32[0] = d (f32 bits, super-scale), u32[1..5] = 16 group scales
/// as bias-128 u8, u32[5..37] = ql[0..128] (lower 4 bits of each weight),
/// u32[37..53] = qh[0..64] (upper 2 bits of each weight).
fn build_block(rng: &mut Rng, out: &mut [u32]) {
    assert_eq!(out.len(), 53);
    // d is f16-exact (the real GGUF stores Q6K d as f16; the packed f32 is
    // an exact upconversion -- keep the probe faithful to that so the f16
    // scale-product class is measured, not a d pre-rounding artifact).
    out[0] = f16_to_f32(f32_to_f16(rng.f32_in(0.0005, 0.05))).to_bits();
    for w in 1..53usize {
        out[w] = rng.next_u32();
    }
}

fn upload<T: cutile::DType + Default + Clone>(host: &[T], stream: &Arc<Stream>) -> Arc<Tensor<T>> {
    api::copy_host_vec_to_device(&Arc::new(host.to_vec()))
        .sync_on(stream)
        .expect("host->device upload")
        .into()
}

fn main() {
    // Cap on m for the mmq-split / J-variant arms (the ones allocating
    // splits*m*n f32 partials). Unset = no cap. sanitizer-gate's racecheck
    // run sets 16: racecheck's per-access tracking consumes most of the
    // 32 GB card over the full battery, and the lm_head m=128 split S=4
    // partials (263 MB) OOM'd with every kernel gate already exercised at
    // m<=16 on every shape (the split kernels are m-independent dispatches
    // of the same mmq entry -- the m<=16 arms gate them against the same
    // CPU mirrors).
    let split_m_cap: usize = std::env::var("TEMPURA_Q6K_PROBE_MAX_SPLIT_M")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(usize::MAX);

    let shapes: &[(usize, usize, &str)] = &[
        (1024, 16, "v_proj [n=1024, k=4096]"),
        (4096, 16, "proj [n=4096, k=4096]"),
        (4096, 56, "down [n=4096, k=14336]"),
        // ign7 (#23) probe-gap closure: the hc-mixer down_inject geometry
        // (n%8=4 partial tile) was NEVER gated -- uniform n%8==0 shapes
        // structurally cannot catch partial-tile defects. Pre-ign7 this
        // shape failed the mma128 arm's CPU-f64 gate (the pad-column
        // stores alias row r+1's lo[0..4)); with the masks it must pass
        // like any full tile. The mmq/mmq-split arms self-skip (n%128!=0).
        (
            260,
            32,
            "hc down_inject [n=260, k=8192] (partial tile n%8=4)",
        ),
        (128256, 16, "lm_head [n=128256, k=4096]"),
    ];
    let device = Arc::new(cuda_core::Device::new(0).expect("device"));
    let stream: Arc<Stream> = device
        .primary_context()
        .expect("ctx")
        .new_stream()
        .expect("stream");
    let oxide = OxideQ6kGemv::try_load(stream.clone()).expect("oxide q6k load");
    // The Q8_1 quantize kernel lives in the q4k oxide module; the mma128
    // route shares it (same activation format as the Q4K batch kernels).
    let oxide4 = tempura_kernels::oxide_q4k_gemv_host::OxideQ4kGemv::try_load(stream.clone())
        .expect("oxide q4k load (for quantize_q8_1_window)");
    println!(
        "probe-q6k-batch: kpar={} db={} db_batch={} two_phase_batch={} mma128={} mmq={} verified_twin={} mbar_twin={} verified_db_batch={} verified_moe={}",
        oxide.has_kpar(),
        oxide.has_sm120_mbar(),
        oxide.has_sm120_db_batch(),
        oxide.has_sm120_batch(),
        oxide.has_mma128_batch(),
        oxide.has_mmq_batch(),
        oxide.has_verified_db(),
        oxide.has_mbar_db(),
        oxide.has_verified_db_batch(),
        oxide.has_verified_moe(),
    );
    if !oxide.has_verified_db() {
        println!("probe-q6k-batch: WARNING: Lean-verified kpar8_db twin not loaded (or TEMPURA_NO_VERIFIED_Q6K=1) -- arm 0 verified gate skipped");
    }
    if !oxide.has_verified_db_batch() || !oxide.has_verified_moe() {
        println!("probe-q6k-batch: WARNING: Lean-verified db_batch/moe twins not loaded (or TEMPURA_NO_VERIFIED_Q6K=1) -- forced verified gates skipped");
    }
    assert!(
        oxide.has_mma128_batch(),
        "q6k_mma128_batch_sm120 not loaded"
    );
    assert!(oxide.has_mmq_batch(), "q6k_mmq_batch_sm120 not loaded");
    assert!(
        oxide.has_sm120_db_batch(),
        "q6k_gemv_sm120_kpar8_db_batch not loaded (PTX load failed?)"
    );
    assert!(
        oxide.has_kpar_moe(),
        "q6k_gemv_sm120_kpar8_moe not loaded (PTX load failed?)"
    );

    let mut any_fail = false;
    for &(n, k_blocks, label) in shapes {
        let k = k_blocks * 256;
        let mut rng = Rng(0x6E6B_0000 + n as u64 + k_blocks as u64);

        // Random native-GGUF weights [n * k_blocks * 53].
        let mut packed_host = vec![0u32; n * k_blocks * 53];
        for row in 0..n {
            for blk in 0..k_blocks {
                let base = (row * k_blocks + blk) * 53;
                build_block(&mut rng, &mut packed_host[base..base + 53]);
            }
        }
        let packed = upload(&packed_host, &stream);

        for &m in &[1usize, 2, 4, 6, 16, 64, 128] {
            // Random activations [m * k].
            let mut x_host = vec![0f32; m * k];
            for v in x_host.iter_mut() {
                *v = rng.f32_in(-1.0, 1.0);
            }
            let x = upload(&x_host, &stream);

            // Ground truth: the per-row kpar dispatch (selects the
            // Lean-verified kpar8_db twin by default -- the kernel the
            // no-graph path launches per row via gemm_q6k_d2d_slot ->
            // forward_kpar_d2d; TEMPURA_NO_VERIFIED_Q6K=1 bisects to the
            // PTX db kernel).
            let mut ref_rows: Vec<Vec<f32>> = Vec::with_capacity(m);
            for r in 0..m {
                let row = upload(&x_host[r * k..(r + 1) * k], &stream);
                let out = oxide
                    .forward_kpar_d2d(&row, &packed, n, k_blocks)
                    .expect("per-row kpar gemv");
                ref_rows.push(out.to_host_vec().sync_on(&stream).expect("kpar download"));
            }

            // 0) The Lean-verified twins vs the hand-written PTX db kernel,
            //    FORCED launches on the same device data (the 2026-12-03
            //    production-swap wiring gate): the twins are bit-identical
            //    to the PTX kernel by construction, so any mismatch is a
            //    host/ABI wiring bug. Gates THREE things per row: the
            //    forced PTX db output vs the default dispatch's ref_rows
            //    (the wiring; valid under both TEMPURA_NO_VERIFIED_Q6K
            //    states since every selectable kernel is bit-identical),
            //    the forced verified twin vs the forced PTX (the twin's
            //    ABI), and the forced mbarrier twin vs the forced PTX
            //    (same reduction order; the mbarrier replaces only the
            //    synchronization).
            {
                // TEMPURA_Q6K_PROBE_NO_PTX_ARMS=1 (set by the racecheck
                // sanitizer-gate run): skip the forced PTX launches so
                // racecheck never sees the retired-from-production PTX
                // db kernel; the twins then compare against the per-row
                // refs (the same wiring gate -- the twins are
                // bit-identical to the PTX kernel by construction).
                let no_ptx_arms = std::env::var("TEMPURA_Q6K_PROBE_NO_PTX_ARMS").is_ok();
                let mut exact_dispatch = true;
                let mut exact_v = oxide.has_verified_db();
                let mut exact_m = oxide.has_mbar_db();
                for r in 0..m {
                    let row = upload(&x_host[r * k..(r + 1) * k], &stream);
                    let got_ptx: Vec<f32> = if no_ptx_arms {
                        Vec::new()
                    } else {
                        let ptx = oxide
                            .forward_ptx_db_d2d(&row, &packed, n, k_blocks)
                            .expect("forced PTX db launch");
                        ptx.to_host_vec().sync_on(&stream).expect("ptx download")
                    };
                    if !no_ptx_arms {
                        for c in 0..n {
                            if got_ptx[c].to_bits() != ref_rows[r][c].to_bits() {
                                exact_dispatch = false;
                            }
                        }
                    }
                    let ptx_or_ref = |c: usize| -> u32 {
                        if no_ptx_arms {
                            ref_rows[r][c].to_bits()
                        } else {
                            got_ptx[c].to_bits()
                        }
                    };
                    if oxide.has_verified_db() {
                        let v = oxide
                            .forward_verified_db_d2d(&row, &packed, n, k_blocks)
                            .expect("forced verified twin launch");
                        let got_v = v.to_host_vec().sync_on(&stream).expect("verified download");
                        for c in 0..n {
                            if got_v[c].to_bits() != ptx_or_ref(c) {
                                exact_v = false;
                            }
                        }
                    }
                    if oxide.has_mbar_db() {
                        let mbar = oxide
                            .forward_mbar_db_d2d(&row, &packed, n, k_blocks)
                            .expect("forced mbar twin launch");
                        let got_m = mbar.to_host_vec().sync_on(&stream).expect("mbar download");
                        for c in 0..n {
                            if got_m[c].to_bits() != ptx_or_ref(c) {
                                exact_m = false;
                            }
                        }
                    }
                }
                if !exact_dispatch || !exact_v || !exact_m {
                    any_fail = true;
                }
                if !no_ptx_arms {
                    println!(
                        "  {label} m={m} dispatch-vs-ptx_db: {}",
                        if exact_dispatch { "OK" } else { "MISMATCH" }
                    );
                }
                if oxide.has_verified_db() {
                    println!(
                        "  {label} m={m} verified_twin: {} (bit-identical to forced PTX kpar8_db)",
                        if exact_v { "OK" } else { "MISMATCH" }
                    );
                }
                if oxide.has_mbar_db() {
                    println!(
                        "  {label} m={m} mbar_twin: {} (bit-identical to forced PTX kpar8_db)",
                        if exact_m { "OK" } else { "MISMATCH" }
                    );
                }
            }

            // 1) q6k_gemv_sm120_kpar8_db_batch: MUST be bit-identical to the
            //    per-row reference. This is the gate for the no-graph batch
            //    path's Q6K arm. (m <= 16 per launch: larger m chunks.)
            {
                // 16-row padded out (the Lean-verified twin's linear out
                // contract; the PTX kernel writes rows [0, m) only).
                let out_rows = (m + 15) / 16 * 16;
                let out = Arc::new(
                    api::zeros::<f32>(&[out_rows * n])
                        .sync_on(&stream)
                        .expect("out alloc"),
                );
                let mut row = 0usize;
                while row < m {
                    let rows = (m - row).min(16);
                    oxide
                        .forward_sm120_db_batch_d2d_rows(
                            &x,
                            row,
                            &packed,
                            &out,
                            row,
                            rows,
                            n,
                            k_blocks,
                            stream.cu_stream(),
                        )
                        .expect("db batch launch");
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
                    "  {label} m={m} db_batch: {} (bit-identical to per-row kpar8_db)",
                    if exact { "OK" } else { "MISMATCH" }
                );

                // 1a-forced) The db_batch wiring gate (the 2026-12-03
                // verified-swap pattern): forced PTX db_batch vs the
                // per-row refs (the default dispatch above may have
                // routed through the Lean-verified twin), and the forced
                // verified twin vs the forced PTX on the SAME device
                // data (the twin's ABI). m capped at 16 (the kernel's
                // local row budget). TEMPURA_Q6K_PROBE_NO_PTX_ARMS=1
                // (the racecheck run) skips the PTX launch; the twin
                // then compares against the per-row refs.
                {
                    let m_c = m.min(16);
                    let x_c = upload(&x_host[0..m_c * k], &stream);
                    let no_ptx_arms = std::env::var("TEMPURA_Q6K_PROBE_NO_PTX_ARMS").is_ok();
                    let mut exact_ptx = true;
                    let mut exact_v = oxide.has_verified_db_batch();
                    let got_ptx: Vec<f32> = if no_ptx_arms {
                        Vec::new()
                    } else {
                        let ptx_out = oxide
                            .forward_ptx_db_batch_d2d(&x_c, &packed, m_c, n, k_blocks)
                            .expect("forced PTX db_batch launch");
                        ptx_out
                            .to_host_vec()
                            .sync_on(&stream)
                            .expect("ptx download")
                    };
                    if !no_ptx_arms {
                        for r in 0..m_c {
                            for c in 0..n {
                                if got_ptx[r * n + c].to_bits() != ref_rows[r][c].to_bits() {
                                    exact_ptx = false;
                                }
                            }
                        }
                    }
                    if oxide.has_verified_db_batch() {
                        let v_out = oxide
                            .forward_verified_db_batch_d2d(&x_c, &packed, m_c, n, k_blocks)
                            .expect("forced verified db_batch launch");
                        let got_v = v_out.to_host_vec().sync_on(&stream).expect("v download");
                        for r in 0..m_c {
                            for c in 0..n {
                                let want = if no_ptx_arms {
                                    ref_rows[r][c].to_bits()
                                } else {
                                    got_ptx[r * n + c].to_bits()
                                };
                                if got_v[r * n + c].to_bits() != want {
                                    exact_v = false;
                                }
                            }
                        }
                    }
                    if !exact_ptx || !exact_v {
                        any_fail = true;
                    }
                    if !no_ptx_arms {
                        println!(
                            "  {label} m={m} db_batch forced-ptx: {}",
                            if exact_ptx { "OK" } else { "MISMATCH" }
                        );
                    }
                    if oxide.has_verified_db_batch() {
                        println!(
                            "  {label} m={m} db_batch verified_twin: {} (bit-identical to forced PTX db_batch)",
                            if exact_v { "OK" } else { "MISMATCH" }
                        );
                    }
                }
            }

            // 1b) q6k_gemv_sm120_kpar8_moe (mla-fast4 grouped MoE down):
            //     MUST be bit-identical per (slot, neuron) to per-expert
            //     kpar8_db launches on the same blob bytes -- an 8-expert
            //     blob with INDEPENDENT random bytes per expert (uniform
            //     data cannot catch offset bugs), DUPLICATE-expert
            //     selections, both x_row_stride modes (per-slot rows +
            //     shared row 0) and a padded out_row_stride.
            //     (Down-projection-sized shapes only -- an 8x lm_head
            //     blob would be ~27 GB.)
            if n <= 4096 {
                const N_EXPERTS: usize = 8;
                let n_slots = m.min(6);
                let per_expert = n * k_blocks * 53;
                let mut blob_host = vec![0u32; N_EXPERTS * per_expert];
                for e in 0..N_EXPERTS {
                    let mut erng = Rng(0x6D6F_6500 + e as u64 * 7919 + n as u64);
                    for row in 0..n {
                        for blk in 0..k_blocks {
                            let base = e * per_expert + (row * k_blocks + blk) * 53;
                            build_block(&mut erng, &mut blob_host[base..base + 53]);
                        }
                    }
                }
                let blob = upload(&blob_host, &stream);
                // Duplicate-heavy selection (incl. the same expert across
                // consecutive slots -- the offset math must not alias).
                let sel_host: Vec<i32> = (0..n_slots)
                    .map(|s| ((s * 5 + 1) % N_EXPERTS) as i32)
                    .collect();
                let sel = upload(&sel_host, &stream);
                // Per-(slot, expert) references: per-expert kpar8_db
                // launches on the expert's blob slice, fed the SAME x row
                // the moe kernel reads for that slot.
                let mut moe_refs: Vec<Vec<f32>> = Vec::with_capacity(n_slots);
                for s in 0..n_slots {
                    let e = sel_host[s] as usize;
                    let view: Arc<Tensor<u32>> = unsafe {
                        Tensor::<u32>::borrow_raw_parts(
                            blob.device_pointer().cu_deviceptr() + ((e * per_expert) as u64 * 4),
                            blob.context().clone(),
                            vec![per_expert as i32],
                            vec![1],
                        )
                    }
                    .into();
                    let row = upload(&x_host[s * k..(s + 1) * k], &stream);
                    let out = oxide
                        .forward_kpar_d2d(&row, &view, n, k_blocks)
                        .expect("per-expert kpar gemv");
                    moe_refs.push(out.to_host_vec().sync_on(&stream).expect("kpar download"));
                }
                let out_stride = n + 16;
                let out = Arc::new(
                    api::zeros::<f32>(&[n_slots * out_stride])
                        .sync_on(&stream)
                        .expect("out alloc"),
                );
                // Mode A: per-slot activation rows (the down path).
                oxide
                    .forward_moe_grouped_rows(
                        &x, 0, &blob, &sel, &out, 0, n_slots, n, k_blocks, k, out_stride,
                    )
                    .expect("moe gemv per-slot");
                let got = out.to_host_vec().sync_on(&stream).expect("out download");
                let mut exact = true;
                for s in 0..n_slots {
                    for c in 0..n {
                        if got[s * out_stride + c].to_bits() != moe_refs[s][c].to_bits() {
                            exact = false;
                        }
                    }
                }
                if !exact {
                    any_fail = true;
                }
                println!(
                    "  {label} m={m} kpar8_moe per-slot-rows: {} (bit-identical to per-expert kpar8_db)",
                    if exact { "OK" } else { "MISMATCH" }
                );
                // 1b-forced) The moe wiring gate (the verified-swap
                // pattern): forced verified twin vs forced PTX moe on the
                // SAME device data (the twin has a DIFFERENT ABI -- the
                // comparison catches host/ABI bugs; the per-expert
                // bit-identity is already gated above through the default
                // dispatch).
                if oxide.has_verified_moe() {
                    let v_out = oxide
                        .forward_verified_moe_d2d(
                            &x, &blob, &sel, n_slots, n, k_blocks, k, out_stride,
                        )
                        .expect("forced verified moe launch");
                    let got_v = v_out.to_host_vec().sync_on(&stream).expect("v download");
                    let mut exact_v = true;
                    for s in 0..n_slots {
                        for c in 0..n {
                            if got_v[s * out_stride + c].to_bits() != moe_refs[s][c].to_bits() {
                                exact_v = false;
                            }
                        }
                    }
                    if !exact_v {
                        any_fail = true;
                    }
                    println!(
                        "  {label} m={m} kpar8_moe verified_twin: {} (bit-identical to per-expert kpar8_db)",
                        if exact_v { "OK" } else { "MISMATCH" }
                    );
                }
                // Mode B: shared activation row 0 (x_row_stride = 0).
                let mut shared_refs: Vec<Vec<f32>> = Vec::with_capacity(n_slots);
                for s in 0..n_slots {
                    let e = sel_host[s] as usize;
                    let view: Arc<Tensor<u32>> = unsafe {
                        Tensor::<u32>::borrow_raw_parts(
                            blob.device_pointer().cu_deviceptr() + ((e * per_expert) as u64 * 4),
                            blob.context().clone(),
                            vec![per_expert as i32],
                            vec![1],
                        )
                    }
                    .into();
                    let row = upload(&x_host[0..k], &stream);
                    let out = oxide
                        .forward_kpar_d2d(&row, &view, n, k_blocks)
                        .expect("per-expert kpar gemv");
                    shared_refs.push(out.to_host_vec().sync_on(&stream).expect("kpar download"));
                }
                let out2 = Arc::new(
                    api::zeros::<f32>(&[n_slots * n])
                        .sync_on(&stream)
                        .expect("out alloc"),
                );
                let x0 = upload(&x_host[0..k], &stream);
                oxide
                    .forward_moe_grouped_rows(
                        &x0, 0, &blob, &sel, &out2, 0, n_slots, n, k_blocks, 0, n,
                    )
                    .expect("moe gemv shared-row");
                let got2 = out2.to_host_vec().sync_on(&stream).expect("out download");
                let mut exact2 = true;
                for s in 0..n_slots {
                    for c in 0..n {
                        if got2[s * n + c].to_bits() != shared_refs[s][c].to_bits() {
                            exact2 = false;
                        }
                    }
                }
                if !exact2 {
                    any_fail = true;
                }
                println!(
                    "  {label} m={m} kpar8_moe shared-row: {} (bit-identical to per-expert kpar8_db)",
                    if exact2 { "OK" } else { "MISMATCH" }
                );
            }

            // 2) The existing two-phase q6k_gemv_sm120_batch (graph path):
            //    informational -- bit-identity NOT expected (3-step lane
            //    butterfly cross-warp reduce vs the per-row sequential sum).
            //    Only defined for m in 2..=16.
            if m >= 2 && m <= 16 {
                let out = Arc::new(
                    api::zeros::<f32>(&[m * n])
                        .sync_on(&stream)
                        .expect("out alloc"),
                );
                let res = oxide.forward_sm120_batch_d2d_into(
                    &x,
                    &packed,
                    &out,
                    n,
                    k_blocks,
                    m,
                    stream.cu_stream(),
                );
                match res {
                    Ok(()) => {
                        let got = out.to_host_vec().sync_on(&stream).expect("out download");
                        let mut max_rel = 0f64;
                        let mut exact = true;
                        for r in 0..m {
                            for c in 0..n {
                                if got[r * n + c].to_bits() != ref_rows[r][c].to_bits() {
                                    exact = false;
                                }
                                let a = got[r * n + c];
                                let b = ref_rows[r][c];
                                let denom = b.abs().max(1.0);
                                max_rel = max_rel.max(((a - b).abs() / denom) as f64);
                            }
                        }
                        println!(
                            "  {label} m={m} two_phase_batch: {} (max rel err {max_rel:.3e}) \
                             [informational: graph-path kernel, reduce order differs]",
                            if exact {
                                "bit-identical"
                            } else {
                                "not bit-identical"
                            }
                        );
                    }
                    Err(e) => {
                        println!("  {label} m={m} two_phase_batch: SKIP ({e})");
                    }
                }
            }

            // 3) q6k_mma128_batch_sm120: the LARGE-m tensor-core kernel
            //    (m <= 128 per launch, weights once, Q8_1 activations).
            //    DIFFERENT numerical class from the references above (Q8_1
            //    activations vs raw f32) -- the gate is a CPU f64 reference
            //    computed from the SAME quantized activations (downloads
            //    x_qs/x_ds), at <= 1e-5 rel: the mma s8 products are exact
            //    and only the f32 accumulation order may differ. Anything
            //    above 1e-5 is a fragment/layout bug (uniform data cannot
            //    catch those -- the mxf4-gemv lesson).
            {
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
                oxide4
                    .quantize_q8_1_window(&x, 0, &x_qs, &x_ds, m, k)
                    .expect("q8 quantize");
                let out = Arc::new(
                    api::zeros::<f32>(&[m * n])
                        .sync_on(&stream)
                        .expect("out alloc"),
                );
                let mut row = 0usize;
                while row < m {
                    let rows = (m - row).min(128);
                    oxide
                        .forward_mma128_batch_d2d_rows(
                            &x, row, &packed, &out, row, rows, n, k_blocks, &x_qs, &x_ds,
                        )
                        .expect("q6k mma128 launch");
                    row += rows;
                }
                let got = out.to_host_vec().sync_on(&stream).expect("out download");
                let qs_h = x_qs.to_host_vec().sync_on(&stream).expect("qs download");
                let ds_h = x_ds.to_host_vec().sync_on(&stream).expect("ds download");

                // CPU f64 reference from the same quantized activations.
                // GATE NOTE: the reference is f64, the kernel accumulates in
                // f32 -- on cancellative sums the pure rounding difference
                // reaches ~1e-7 x sum(|terms|), which can exceed a naive
                // 1e-5 rel-to-result gate. The gate below is
                //   |got - ref| <= 1e-5 * sum(|terms|) + 1e-6
                // (rounding noise is ~1e-7 x abssum; any fragment/layout
                // bug misplaces whole sub-blocks, >= ~1e-3 x abssum).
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
                // Sample rows/cols for the CPU reference (O(m*n*k) in f64 is
                // too slow at the lm_head shape; fragment/layout bugs are
                // systematic across the tile, so a spread sample catches
                // them). Rows cover tile boundaries; cols cover n8 tiles.
                let row_samples: Vec<usize> = if m <= 8 {
                    (0..m).collect()
                } else {
                    vec![0, 1, 15, (16).min(m - 1), m / 2, m - 2, m - 1]
                        .into_iter()
                        .filter(|&r| r < m)
                        .collect()
                };
                let col_stride = (n / 256).max(1);
                let mut max_rel = 0f64;
                let mut bad_rows = 0;
                for &r in &row_samples {
                    let mut row_max = 0f64;
                    for c in (0..n).step_by(col_stride) {
                        let mut acc = 0f64;
                        let mut abssum = 0f64;
                        for kb in 0..k_blocks {
                            let base = (c * k_blocks + kb) * 53;
                            let d = f32::from_bits(packed_host[base]);
                            // 16 sub-blocks of 16 elements each.
                            for sub in 0..16usize {
                                let scw = packed_host[base + 1 + (sub >> 2)];
                                let sc = ((scw >> (8 * (sub & 3))) & 0xFF) as i32 - 128;
                                let mut sumq = 0i64;
                                let mut d8 = 0f64;
                                for e in 0..16usize {
                                    let elem = kb * 256 + sub * 16 + e;
                                    // element -> ql/qh bits (q6k_dot_block
                                    // convention)
                                    let we = elem & 255;
                                    let h = we >> 7;
                                    let qq = (we >> 5) & 3;
                                    let l = we & 31;
                                    let qlb = 64 * h + l + ((qq & 1) * 32);
                                    let qlw = packed_host[base + 5 + (qlb >> 2)];
                                    let nib = if qq >= 2 {
                                        (qlw >> (8 * (qlb & 3) + 4)) & 0xF
                                    } else {
                                        (qlw >> (8 * (qlb & 3))) & 0xF
                                    };
                                    let qhb = 32 * h + l;
                                    let qhw = packed_host[base + 37 + (qhb >> 2)];
                                    let bits = (qhw >> (8 * (qhb & 3) + 2 * qq)) & 3;
                                    let w6 = ((nib | (bits << 4)) as i32 - 32) as i64;
                                    // activation q8 byte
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
                        let b = acc;
                        let a = got[r * n + c] as f64;
                        let diff = (a - b).abs();
                        let gate = 1e-5 * abssum + 1e-6;
                        row_max = row_max.max(diff / gate);
                    }
                    if row_max > 1.0 {
                        bad_rows += 1;
                    }
                    max_rel = max_rel.max(row_max);
                }
                if bad_rows > 0 {
                    any_fail = true;
                }
                println!(
                    "  {label} m={m} mma128: {} (max err/gate {max_rel:.3e}, bad rows {bad_rows}/{}, gate 1e-5*abssum, Q8_1-act CPU f64 ref)",
                    if bad_rows == 0 { "OK" } else { "MISMATCH" },
                    row_samples.len()
                );
            }

            // 4) q6k_mmq_batch_sm120: the mmq-structured LARGE-m kernel
            //    (128 neurons x 32 tokens, cp.async staging, f16 (d*sc)
            //    pre-extraction). Gates:
            //    a) ulp-level vs the CPU mirror of the EXACT op sequence
            //       (q6k_mmq_cpu_mirror, gate 1e-5 -- layout bugs produce
            //       >= 1e-3 and fail hard);
            //    b) <= 2e-3 rel vs the mma128 output (same Q8_1
            //       activations, exact-int scale class) -- the f16 scale
            //       rounding band (2^-11 relative); the end-to-end MMLU /
            //       ppl gates are the real quality arbiter.
            if n % 128 == 0 {
                if oxide.has_mmq_batch() {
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
                    oxide4
                        .quantize_q8_1_window(&x, 0, &x_qs, &x_ds, m, k)
                        .expect("q8 quantize");
                    // mma128 reference output (the exact-int class).
                    let out_ref = Arc::new(
                        api::zeros::<f32>(&[m * n])
                            .sync_on(&stream)
                            .expect("out alloc"),
                    );
                    let mut row = 0usize;
                    while row < m {
                        let rows = (m - row).min(128);
                        oxide
                            .forward_mma128_batch_d2d_rows(
                                &x, row, &packed, &out_ref, row, rows, n, k_blocks, &x_qs, &x_ds,
                            )
                            .expect("q6k mma128 launch (mmq ref)");
                        row += rows;
                    }
                    let ref_got = out_ref
                        .to_host_vec()
                        .sync_on(&stream)
                        .expect("mma128 ref download");
                    // mmq output.
                    let out = Arc::new(
                        api::zeros::<f32>(&[m * n])
                            .sync_on(&stream)
                            .expect("out alloc"),
                    );
                    let mut row = 0usize;
                    while row < m {
                        let rows = (m - row).min(128);
                        oxide
                            .forward_mmq_batch_d2d_rows(
                                &x, row, &packed, &out, row, rows, n, k_blocks, &x_qs, &x_ds, 32,
                            )
                            .expect("q6k mmq launch");
                        row += rows;
                    }
                    let got = out.to_host_vec().sync_on(&stream).expect("out download");
                    let (mirror, mirror_abssum) =
                        q6k_mmq_cpu_mirror(&x_host, &packed_host, m, n, k_blocks);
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
                            let b = ref_got[r * n + c];
                            // cancellation-aware class band (the f16 scale
                            // rounding is ~2^-11 x Σ|terms|, which a naive
                            // rel-to-result gate false-positives on
                            // cancellative sums -- the mma128 arm's lesson)
                            let gate = 2e-3 * mirror_abssum[r * n + c] + 1e-6;
                            let rel = (a - b).abs() as f64 / gate;
                            row_max = row_max.max(rel);
                        }
                        if row_max > 1.0 {
                            bad_rows += 1;
                        }
                        max_rel = max_rel.max(row_max);
                    }
                    if bad_rows > 0 {
                        any_fail = true;
                    }
                    println!(
                        "  {label} m={m} mmq: {} (vs mma128 max err/gate {max_rel:.3e}, bad rows {bad_rows}/{m}, gate 2e-3*abssum; vs CPU mirror: {} max rel {mirror_max:.3e}, gate 1e-5)",
                        if bad_rows == 0 { "OK" } else { "MISMATCH" },
                        if bitwise { "bit-identical" } else { "ulp-level delta" },
                    );

                    // 4b) q6k mmq grid.z k-split (the 2026-11-21 port of
                    //     the q4k lever): same per-split op sequence,
                    //     partials combined in ascending z by the reduce
                    //     entry. Gates: ulp-level vs the split mirror
                    //     (1e-5) + the class band vs the mma128 reference
                    //     (2e-3*abssum -- the split changes only the f32
                    //     sum order).
                    if oxide.has_mmq_split_batch() && k_blocks >= 2 && m <= split_m_cap {
                        for splits in [2usize, 4usize] {
                            if splits > k_blocks {
                                continue;
                            }
                            let partials = Arc::new(
                                api::zeros::<f32>(&[splits * m * n])
                                    .sync_on(&stream)
                                    .expect("q6k split partials alloc"),
                            );
                            let out = Arc::new(
                                api::zeros::<f32>(&[m * n])
                                    .sync_on(&stream)
                                    .expect("out alloc"),
                            );
                            let res = oxide.forward_mmq_split_batch_d2d_rows(
                                &x, 0, &packed, &out, 0, m, n, k_blocks, &x_qs, &x_ds, splits,
                                &partials, 32,
                            );
                            match res {
                                Err(e) => {
                                    any_fail = true;
                                    println!(
                                        "  {label} m={m} mmq-split S={splits}: FAIL (launch error: {e})"
                                    );
                                }
                                Ok(()) => {
                                    let got =
                                        out.to_host_vec().sync_on(&stream).expect("out download");
                                    let (mirror, mirror_abssum) = q6k_mmq_cpu_mirror_split(
                                        &x_host,
                                        &packed_host,
                                        m,
                                        n,
                                        k_blocks,
                                        splits,
                                    );
                                    let mut mirror_max = 0f64;
                                    for i in 0..m * n {
                                        let d =
                                            (got[i] - mirror[i]).abs() / mirror[i].abs().max(1.0);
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
                                            let b = ref_got[r * n + c];
                                            let gate = 2e-3 * mirror_abssum[r * n + c] + 1e-6;
                                            let rel = (a - b).abs() as f64 / gate;
                                            row_max = row_max.max(rel);
                                        }
                                        if row_max > 1.0 {
                                            bad_rows += 1;
                                        }
                                        max_rel = max_rel.max(row_max);
                                    }
                                    if bad_rows > 0 {
                                        any_fail = true;
                                    }
                                    println!(
                                        "  {label} m={m} mmq-split S={splits}: {} (vs mma128 max err/gate {max_rel:.3e}, bad rows {bad_rows}/{m}, gate 2e-3*abssum; vs split mirror: max rel {mirror_max:.3e}, gate 1e-5)",
                                        if bad_rows == 0 { "OK" } else { "MISMATCH" },
                                    );
                                }
                            }
                        }
                    }
                    // 4c) q6k mmq J=64/128 wide-token variants (2026-11-22,
                    //     the q4k treatment ported): the per-element op
                    //     sequence is J-independent, so the SAME mirrors gate
                    //     them (ulp-level vs the mirror, class band vs mma128).
                    for j in [64usize, 128] {
                        if m > split_m_cap {
                            continue;
                        }
                        for splits in [1usize, 2] {
                            if splits > k_blocks.max(1) {
                                continue;
                            }
                            let partials = Arc::new(
                                api::zeros::<f32>(&[splits * m * n])
                                    .sync_on(&stream)
                                    .expect("q6k j partials alloc"),
                            );
                            let out = Arc::new(
                                api::zeros::<f32>(&[m * n])
                                    .sync_on(&stream)
                                    .expect("out alloc"),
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
                                    let got =
                                        out.to_host_vec().sync_on(&stream).expect("out download");
                                    let (mirror, mirror_abssum) = if splits == 1 {
                                        q6k_mmq_cpu_mirror(&x_host, &packed_host, m, n, k_blocks)
                                    } else {
                                        q6k_mmq_cpu_mirror_split(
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
                                        let d =
                                            (got[i] - mirror[i]).abs() / mirror[i].abs().max(1.0);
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
                                            let b = ref_got[r * n + c];
                                            let gate = 2e-3 * mirror_abssum[r * n + c] + 1e-6;
                                            let rel = (a - b).abs() as f64 / gate;
                                            row_max = row_max.max(rel);
                                        }
                                        if row_max > 1.0 {
                                            bad_rows += 1;
                                        }
                                        max_rel = max_rel.max(row_max);
                                    }
                                    if bad_rows > 0 {
                                        any_fail = true;
                                    }
                                    println!(
                                        "  {label} m={m} {tag}: {} (vs mma128 max err/gate {max_rel:.3e}, bad rows {bad_rows}/{m}, gate 2e-3*abssum; vs mirror: max rel {mirror_max:.3e}, gate 1e-5)",
                                        if bad_rows == 0 { "OK" } else { "MISMATCH" },
                                    );
                                }
                            }
                        }
                    }
                } else {
                    any_fail = true;
                    println!("  {label} m={m} mmq: FAIL (kernel not loaded)");
                }
            }
        }
    }
    // ---- #57 requant arm: encode_q6k_packed-produced blocks (the W4A16
    // rung-2a class) at the census-model shapes, vs a CPU f64 mirror.
    // The standing shapes above are all k_blocks >= 16 with random GGUF
    // blocks; the requant class (k=896 -> k_store=1024, k_blocks=4, the
    // d=0 pad block, subnormal-f16 d) was never probed -- and it is the
    // class the Qwen2.5-0.5B GPTQ serving path exercises on EVERY
    // projection except down_proj.
    println!("\n--- requant arm (encode_q6k_packed; #57) ---");
    {
        /// Value-level dequant of the GPU packed form (the encoder's own
        /// layout, pinned by the pack/serialize identity + the kernel
        /// probe arms): element `within` -> half=within/128,
        /// sub=(within%128)/32, l=within%32, g=within/16.
        fn dequant_packed_row(packed: &[u32], row: usize, k_blocks: usize, out: &mut Vec<f32>) {
            out.clear();
            out.reserve(k_blocks * 256);
            for blk in 0..k_blocks {
                let base = (row * k_blocks + blk) * 53;
                let d = f32::from_bits(packed[base]);
                let mut sc = [0f32; 16];
                for w in 0..4usize {
                    for b in 0..4usize {
                        sc[w * 4 + b] = ((packed[base + 1 + w] >> (b * 8)) & 255) as f32 - 128.0;
                    }
                }
                let ql_byte =
                    |i: usize| -> u8 { ((packed[base + 5 + i / 4] >> ((i % 4) * 8)) & 255) as u8 };
                let qh_byte =
                    |i: usize| -> u8 { ((packed[base + 37 + i / 4] >> ((i % 4) * 8)) & 255) as u8 };
                for within in 0..256usize {
                    let half = within / 128;
                    let sub = (within % 128) / 32;
                    let l = within % 32;
                    let g = within / 16;
                    let ql_idx = half * 64 + l + (sub % 2) * 32;
                    let nib = (ql_byte(ql_idx) >> ((sub / 2) * 4)) & 0xF;
                    let qh_idx = half * 32 + l;
                    let hi = (qh_byte(qh_idx) >> (sub * 2)) & 0x3;
                    let q6 = nib | (hi << 4);
                    out.push((q6 as f32 - 32.0) * d * sc[g]);
                }
            }
        }

        for &(n, k, k_store) in &[
            (896usize, 896usize, 1024usize),    // q/o_proj (k side padded)
            (4864usize, 896usize, 1024usize),   // gate/up (n side)
            (896usize, 4864usize, 4864usize),   // down_proj (unpadded control)
            (151936usize, 896usize, 1024usize), // lm_head
        ] {
            let k_blocks = k_store / 256;
            let mut rng = Rng(0x574A_1600 + n as u64 + k as u64);
            // Census-scale weights: |w| <= 0.06 (d subnormal in f16).
            let w: Vec<f32> = (0..n * k).map(|_| rng.f32_in(-0.06, 0.06)).collect();
            let packed_host =
                tempura_engine::q6k_encode::encode_q6k_packed(&w, n, k, k_store).expect("encode");
            let packed = upload(&packed_host, &stream);
            let mut x_host = vec![0f32; k_store];
            for v in x_host.iter_mut().take(k) {
                *v = rng.f32_in(-1.0, 1.0);
            }
            // CPU f64 reference per row
            let mut w_dec = Vec::new();
            let mut ref_out = vec![0f64; n];
            for row in 0..n {
                dequant_packed_row(&packed_host, row, k_blocks, &mut w_dec);
                let mut acc = 0f64;
                for i in 0..k_store {
                    acc += w_dec[i] as f64 * x_host[i] as f64;
                }
                ref_out[row] = acc;
            }

            // The ENGINE call shape: m=257, capped 16-row chunks with
            // row_offset stepping (the q6k batch path's exact production
            // geometry -- the single m=16 probe chunk above does not
            // cover the offset stepping or the tail chunk).
            {
                let m = 257usize;
                let label = format!("requant [n={n}, k={k}, k_store={k_store}]");
                let mut xm = vec![0f32; m * k_store];
                for r in 0..m {
                    for i in 0..k {
                        xm[r * k_store + i] = x_host[i] + (r as f32) * 1e-3;
                    }
                }
                let xm_dev = upload(&xm, &stream);
                let out: Arc<Tensor<f32>> = api::zeros::<f32>(&[m * n])
                    .sync_on(&stream)
                    .expect("engine-shape out alloc")
                    .into();
                let mut row = 0usize;
                for &rows in &tempura_engine::pipeline::capped_batch_chunks(m, 2, 16) {
                    oxide
                        .forward_sm120_batch_rows(
                            &xm_dev,
                            row,
                            &packed,
                            &out,
                            row,
                            n,
                            k_blocks,
                            rows,
                            stream.cu_stream(),
                        )
                        .expect("engine-shape db_batch rows");
                    row += rows;
                }
                let got = out.to_host_vec().sync_on(&stream).expect("engine-shape dl");
                // reference: row r uses x_r = x_host + r*1e-3
                let mut bad = 0usize;
                let mut max_rel = 0f64;
                let mut w_dec2 = Vec::new();
                dequant_packed_row(&packed_host, 0, k_blocks, &mut w_dec2);
                for r in 0..m {
                    let mut ref_acc = 0f64;
                    for i in 0..k_store {
                        ref_acc += w_dec2[i] as f64 * (x_host[i] as f64 + r as f64 * 1e-3);
                    }
                    let wsum: f64 = w_dec2.iter().map(|v| (*v as f64).abs()).sum();
                    let e = (got[r * n] as f64 - ref_acc).abs();
                    let rel = e / (wsum * 0.5 + 1e-30);
                    if rel > 1e-4 {
                        bad += 1;
                    }
                    max_rel = max_rel.max(rel);
                }
                // note: reference checks only column 0 per row (the full
                // row set was gated at m=16 above; this arm pins the
                // chunked/offset geometry).
                let ok = bad == 0;
                if !ok {
                    any_fail = true;
                }
                println!(
                    "  {label} m=257 chunked {}: max_rel(col0)={max_rel:.3e} bad={bad}/{m}",
                    if ok { "OK" } else { "MISMATCH" },
                );
            }

            // The SLOT-SUBMIT route (#57 aliasing fix): the engine's m=1
            // decode dispatch takes the scratch slot and submits
            // kpar_d2d_into_on into it -- a wrapper the forward_kpar_d2d
            // arms above do not cover.
            {
                let label = format!("requant-slot [n={n}, k={k}, k_store={k_store}]");
                let out_tensor: Tensor<f32> = api::zeros::<f32>(&[n])
                    .sync_on(&stream)
                    .expect("slot out alloc");
                let x1 = upload(&x_host, &stream);
                let returned: Arc<Tensor<f32>> = unsafe {
                    oxide
                        .submit_kpar_d2d_into_on(
                            &x1,
                            &packed,
                            out_tensor,
                            n,
                            k_blocks,
                            stream.cu_stream(),
                        )
                        .expect("slot submit")
                };
                let got = returned.to_host_vec().sync_on(&stream).expect("slot dl");
                let mut max_rel = 0f64;
                let mut bad = 0usize;
                let mut w_dec2 = Vec::new();
                for row in 0..n {
                    dequant_packed_row(&packed_host, row, k_blocks, &mut w_dec2);
                    let wsum: f64 = w_dec2.iter().map(|v| (*v as f64).abs()).sum();
                    let e = (got[row] as f64 - ref_out[row]).abs();
                    let r = e / (wsum * 0.5 + 1e-30);
                    if r > 1e-4 {
                        bad += 1;
                    }
                    max_rel = max_rel.max(r);
                }
                let ok = bad == 0;
                if !ok {
                    any_fail = true;
                }
                println!(
                    "  {label}: {} max_rel={max_rel:.3e} bad={bad}/{n} (gate 1e-4)",
                    if ok { "OK" } else { "MISMATCH" },
                );
            }

            for &m in &[1usize, 16] {
                let label = format!("requant [n={n}, k={k}, k_store={k_store}]");
                let got: Vec<f32> = if m == 1 {
                    let x1 = upload(&x_host, &stream);
                    let out = oxide
                        .forward_kpar_d2d(&x1, &packed, n, k_blocks)
                        .expect("kpar gemv");
                    out.to_host_vec().sync_on(&stream).expect("kpar dl")
                } else {
                    let mut xm = vec![0f32; m * k_store];
                    for r in 0..m {
                        xm[r * k_store..(r + 1) * k_store].copy_from_slice(&x_host);
                    }
                    let xm_dev = upload(&xm, &stream);
                    let out: Arc<Tensor<f32>> = api::zeros::<f32>(&[m * n])
                        .sync_on(&stream)
                        .expect("batch out alloc")
                        .into();
                    oxide
                        .forward_sm120_batch_rows(
                            &xm_dev,
                            0,
                            &packed,
                            &out,
                            0,
                            n,
                            k_blocks,
                            m,
                            stream.cu_stream(),
                        )
                        .expect("db_batch rows");
                    let all = out.to_host_vec().sync_on(&stream).expect("batch dl");
                    all.into_iter().take(n).collect()
                };
                let mut max_rel = 0f64;
                let mut bad = 0usize;
                for row in 0..n {
                    let mut w_dec2 = Vec::new();
                    dequant_packed_row(&packed_host, row, k_blocks, &mut w_dec2);
                    let wsum: f64 = w_dec2.iter().map(|v| (*v as f64).abs()).sum();
                    let e = (got[row] as f64 - ref_out[row]).abs();
                    let r = e / (wsum * 0.5 + 1e-30);
                    if r > 1e-4 {
                        bad += 1;
                    }
                    max_rel = max_rel.max(r);
                }
                let ok = bad == 0;
                if !ok {
                    any_fail = true;
                    for row in 0..n {
                        let mut w_dec2 = Vec::new();
                        dequant_packed_row(&packed_host, row, k_blocks, &mut w_dec2);
                        let wsum: f64 = w_dec2.iter().map(|v| (*v as f64).abs()).sum();
                        let e = (got[row] as f64 - ref_out[row]).abs();
                        if e / (wsum * 0.5 + 1e-30) > 1e-4 {
                            println!(
                                "    row {row}: got={:.6} ref={:.6} |e|={:.3e} wsum={:.3e}",
                                got[row], ref_out[row], e, wsum
                            );
                            break;
                        }
                    }
                }
                println!(
                    "  {label} m={m} {}: max_rel={max_rel:.3e} bad={bad}/{n} (gate 1e-4 vs w-abs-sum)",
                    if ok { "OK" } else { "MISMATCH" },
                );
            }
        }
    }
    println!(
        "\n=== probe-q6k-batch: {} ===",
        if any_fail { "FAIL" } else { "PASS" }
    );
    if any_fail {
        std::process::exit(1);
    }
}
