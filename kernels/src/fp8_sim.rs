//! CPU-side FP8 (e4m3) prefill-path simulation.
//!
//! Purpose (2026-11-18, mid-precision prefill investigation): quantify,
//! BEFORE any GPU kernel work, the quality effect of the planned
//! e4m3-activation x e4m3-weight GEMM class -- the middle ground between
//! TEMPURA_PREFILL_PRECISION=exact (2508 tok/s pp128, MMLU 62.8% /
//! 98.0% agreement) and the MXFP4 default (7790 tok/s, 48.8% / 58.0% --
//! quality-FAILING). The hypothesis under test: the quality failure is the
//! E2M1 activation quantization (0-1 mantissa bits, rel~0.1 logit band)
//! plus the Q6K->MXFP4 weight double-quantization; e4m3 (3 mantissa bits,
//! own exponent) should shrink the band ~4-16x.
//!
//! The simulation runs INSIDE the real CPU quantized forward: every
//! Q4K/Q6K projection rounds its activations and/or dequantized weights
//! through e4m3 (the shared bit-exact helpers in crate::e4m3 -- the same
//! encoding the e4m3 KV pool uses) and then computes the GEMM in f32.
//! That is the numerics class of a Blackwell e4m3 x e4m3 mma with f32
//! accumulation, modulo sum order (which the MMLU choice metric is
//! robust to by design).
//!
//! This is NOT an optimized kernel and is default-off: the dispatch in
//! crate::quantized::matmulq_dispatch() returns the real
//! CpuMatMulQ4KOpt unless TEMPURA_FP8_SIM selects a simulation mode.
//! tools/fp8-sim drives it over the MMLU sample and reports the
//! choice-agreement / logit-band vs the unmodified CPU reference.
//!
//! 2026-11-19 extension (mmq-class study): the "q8act"/"mmq" modes simulate
//! the Q8_1-activation int8-GEMM classes instead of e4m3 -- "q8act" is the
//! exact-GPU prefill class (f32 scale chain, exact int rowsum), "mmq" adds
//! llama.cpp's mmq f16 scale arithmetic ((d*sc)/(dmin*mv) half2 products +
//! the Q8_1 f16 `sum` field). Go/no-go for the mmq-class kernel restructure.
//!
//! 2026-12-05 extension (e4m3-WEIGHTS verdict round): "wrowscale" scales
//! each weight row (output channel) independently -- the weight_scale_inv
//! granularity many HF FP8 checkpoints ship, vs GGUF F8_E4M3's scale-free
//! 1-byte blocks (type 43, block size 1; scales are producer-side metadata).
//! "aq8rt" round-trips activations through Q8_1 quant-dequant (per-32-group)
//! while keeping the f32 GEMM -- paired with e4m3 weights it simulates the
//! "e4m3-weights x Q8-activations" storage class exactly.

use crate::e4m3::f32_to_e4m3_bits;
use crate::quantized::{f16_to_f32, q4k_dequant_block, CpuMatMulQ4KOpt};
use crate::{
    KernelError, MatMulQ, Result, Q4K_BLOCK_BYTES, Q4K_BLOCK_SIZE, Q6K_BLOCK_BYTES, Q6K_BLOCK_SIZE,
};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU16, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// Hardware-faithful e4m3 decode: subnormals preserved (man * 2^-9),
/// unlike the KV-cache helper (which flushes them -- a KV convention).
/// 0x7F/0xFF are the e4m3fn NaN encodings.
#[inline]
pub fn hw_e4m3_bits_to_f32(b: u8) -> f32 {
    let neg = b & 0x80 != 0;
    let exp = ((b >> 3) & 0x0F) as i32;
    let man = (b & 0x07) as i32;
    if exp == 15 && man == 7 {
        return f32::NAN;
    }
    let v = if exp == 0 {
        man as f32 * 2.0f32.powi(-9)
    } else {
        (1.0 + man as f32 / 8.0) * 2.0f32.powi(exp - 7)
    };
    if neg {
        -v
    } else {
        v
    }
}

/// Hardware-faithful e4m3 encode: RNE onto the full e4m3 grid INCLUDING
/// subnormals (steps of 2^-9 below the 2^-6 min normal), saturation to
/// +-448, NaN -> 0x7F. The normal range delegates to the shared
/// `f32_to_e4m3_bits` (RNE, exact there).
#[inline]
pub fn hw_f32_to_e4m3_bits(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7F;
    }
    let x = x.clamp(-448.0, 448.0);
    let ax = x.abs();
    if ax < 2.0f32.powi(-6) {
        let sign = if x.is_sign_negative() { 0x80u8 } else { 0x00 };
        // subnormal grid: RNE onto multiples of 2^-9 in [0, 8)
        let steps = ax * 512.0;
        let f = steps.floor();
        let frac = steps - f;
        let q = if frac > 0.5 || (frac == 0.5 && (f as i32) % 2 == 1) {
            f + 1.0
        } else {
            f
        };
        if q >= 8.0 {
            return sign | 0x08; // rounded up to the min normal
        }
        return sign | q as u8;
    }
    f32_to_e4m3_bits(x)
}

/// e4m3 round-trip (hardware semantics: subnormals preserved): the operand
/// value a Blackwell FP8 mma would see.
#[inline]
pub fn e4m3_roundtrip(x: f32) -> f32 {
    hw_e4m3_bits_to_f32(hw_f32_to_e4m3_bits(x))
}

/// FTZ variant: the KV-cache helper convention (subnormals flush to signed
/// zero). Selected with the FP8_SIM_FTZ mode bit -- relevant if the GPU
/// kernel ends up FTZ (e.g. an oxide-dialect conversion that reuses the
/// shared helpers).
#[inline]
pub fn e4m3_roundtrip_ftz(x: f32) -> f32 {
    crate::e4m3::e4m3_bits_to_f32(f32_to_e4m3_bits(x))
}

// -- mode bits ----------------------------------------------------------------

pub const FP8_SIM_ACT: u16 = 1; // round activations through e4m3
pub const FP8_SIM_WEIGHT: u16 = 2; // round dequantized weights through e4m3
pub const FP8_SIM_WSCALE: u16 = 4; // per-tensor scale on the weight side
pub const FP8_SIM_AROWSCALE: u16 = 8; // per-row scale on the activation side
pub const FP8_SIM_FTZ: u16 = 16; // KV-style subnormal flush instead of hw semantics
pub const FP8_SIM_NOOP: u16 = 32; // activate the Sim dispatch WITHOUT any quantization
                                  // (path-switch control: measures the generic-route vs x8-route divergence)
pub const FP8_SIM_Q8ACT: u16 = 64; // Q8_1 activations + f32 scale chain (the exact-GPU
                                   // prefill class; control for the mmq simulation)
pub const FP8_SIM_MMQF16: u16 = 128; // + llama.cpp-mmq f16 scale class: (d*sc)/(dmin*mv)
                                     // weight products and the per-group activation f32 sum rounded through f16
pub const FP8_SIM_WROWSCALE: u16 = 0x100; // per-output-channel (per weight row) scale on
                                          // the weight side -- the vLLM weight_scale_inv granularity many FP8 checkpoints ship
pub const FP8_SIM_AQ8RT: u16 = 0x200; // Q8_1 activation round-trip (quant-dequant per
                                      // 32-group) with the f32 GEMM -- pairs with e4m3 weights for the
                                      // "e4m3-weights x Q8-activations" class (2026-12-05 verdict round)

static FP8_SIM_MODE: AtomicU16 = AtomicU16::new(u16::MAX); // MAX = not yet parsed

fn parse_env_mode() -> u16 {
    let Ok(spec) = std::env::var("TEMPURA_FP8_SIM") else {
        return 0;
    };
    let mut mode = 0u16;
    for part in spec.split('+') {
        match part.trim() {
            "off" | "" => {}
            "act" => mode |= FP8_SIM_ACT,
            "weight" => mode |= FP8_SIM_WEIGHT,
            "wscale" => mode |= FP8_SIM_WSCALE,
            "arowscale" => mode |= FP8_SIM_AROWSCALE,
            "ftz" => mode |= FP8_SIM_FTZ,
            "noop" => mode |= FP8_SIM_NOOP,
            "q8act" => mode |= FP8_SIM_Q8ACT,
            "mmq" => mode |= FP8_SIM_Q8ACT | FP8_SIM_MMQF16,
            "wrowscale" => mode |= FP8_SIM_WROWSCALE,
            "aq8rt" => mode |= FP8_SIM_AQ8RT,
            other => {
                eprintln!("[fp8_sim] ignoring unknown TEMPURA_FP8_SIM part {other:?}");
            }
        }
    }
    mode
}

/// Current simulation mode (env TEMPURA_FP8_SIM, cached; overridable
/// in-process for harnesses).
pub fn fp8_sim_mode() -> u16 {
    let m = FP8_SIM_MODE.load(Ordering::Relaxed);
    if m != u16::MAX {
        return m;
    }
    let parsed = parse_env_mode();
    FP8_SIM_MODE.store(parsed, Ordering::Relaxed);
    parsed
}

/// In-process override (tools/fp8-sim): avoids env mutation in a
/// multithreaded process.
pub fn fp8_sim_set_mode(mode: u16) {
    FP8_SIM_MODE.store(mode, Ordering::Relaxed);
}

// -- weight conversion cache ---------------------------------------------------
//
// Keyed on (pointer, byte length, conversion config). Weight tensors are
// owned by the model's QuantizedWeights and stable for the process lifetime;
// the pointer key is therefore safe in the harness/single-model context this
// simulation targets. Do NOT reuse this pattern for engine production paths
// with tensor churn.

struct WeightCache(OnceLock<Mutex<HashMap<(usize, usize, u8), Arc<Vec<f32>>>>>);

impl WeightCache {
    fn get() -> &'static Mutex<HashMap<(usize, usize, u8), Arc<Vec<f32>>>> {
        static CACHE: WeightCache = WeightCache(OnceLock::new());
        CACHE.0.get_or_init(|| Mutex::new(HashMap::new()))
    }
}

fn dequant_rows(b: &[u8], n: usize, k: usize, q6k: bool) -> Vec<f32> {
    let mut out = vec![0.0f32; n * k];
    let out_ptr = out.as_mut_ptr();
    let b_ptr = b.as_ptr();
    let (block_bytes, block_size) = if q6k {
        (Q6K_BLOCK_BYTES, Q6K_BLOCK_SIZE)
    } else {
        (Q4K_BLOCK_BYTES, Q4K_BLOCK_SIZE)
    };
    let bpr = k / block_size;
    crate::inference_pool::par_run(n, |start, end| {
        let mut tmp = [0.0f32; Q6K_BLOCK_SIZE]; // Q6K block >= Q4K block
        for j in start..end {
            let row = unsafe { std::slice::from_raw_parts_mut(out_ptr.add(j * k), k) };
            for blk in 0..bpr {
                let block = unsafe {
                    std::slice::from_raw_parts(
                        b_ptr.add((j * bpr + blk) * block_bytes),
                        block_bytes,
                    )
                };
                let dst = &mut row[blk * block_size..(blk + 1) * block_size];
                if q6k {
                    q6k_dequant_block(block, dst);
                } else {
                    q4k_dequant_block(block, &mut tmp);
                    dst.copy_from_slice(&tmp[..block_size]);
                }
            }
        }
    });
    out
}

/// Q6_K block -> f32, the q6k_dot_block layout verbatim (per-16-element
/// scales, raw 6-bit values offset by 32).
pub fn q6k_dequant_block(block: &[u8], output: &mut [f32]) {
    let ql = &block[0..128];
    let qh = &block[128..192];
    let scales = &block[192..208];
    let d = f16_to_f32(u16::from_le_bytes([block[208], block[209]]));

    for half in 0..2 {
        let ql_off = half * 64;
        let qh_off = half * 32;
        let y_off = half * 128;

        for l in 0..32 {
            let is = l / 16;
            let q1 = ((ql[ql_off + l] & 0xF) | ((qh[qh_off + l] & 3) << 4)) as i32 - 32;
            let q2 = ((ql[ql_off + l + 32] & 0xF) | (((qh[qh_off + l] >> 2) & 3) << 4)) as i32 - 32;
            let q3 = ((ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4) & 3) << 4)) as i32 - 32;
            let q4 = ((ql[ql_off + l + 32] >> 4) | (((qh[qh_off + l] >> 6) & 3) << 4)) as i32 - 32;

            let sc0 = scales[half * 8 + is] as i8 as f32;
            let sc1 = scales[half * 8 + is + 2] as i8 as f32;
            let sc2 = scales[half * 8 + is + 4] as i8 as f32;
            let sc3 = scales[half * 8 + is + 6] as i8 as f32;

            output[y_off + l] = d * sc0 * q1 as f32;
            output[y_off + l + 32] = d * sc1 * q2 as f32;
            output[y_off + l + 64] = d * sc2 * q3 as f32;
            output[y_off + l + 96] = d * sc3 * q4 as f32;
        }
    }
}

#[inline]
fn rt(x: f32, ftz: bool) -> f32 {
    if ftz {
        e4m3_roundtrip_ftz(x)
    } else {
        e4m3_roundtrip(x)
    }
}

/// Apply the e4m3 round-trip in place. With `per_tensor_scale`, the values
/// are first scaled so the tensor absmax lands mid-range in e4m3 (224 of
/// 448) -- lifting small magnitudes out of the subnormal range, where e4m3
/// loses mantissa bits. The scale is divided back out, so the result stays
/// in the original units.
fn apply_e4m3(buf: &mut [f32], per_tensor_scale: bool, ftz: bool) {
    if per_tensor_scale {
        let mut amax = 0.0f32;
        for &v in buf.iter() {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        if amax > 0.0 && amax.is_finite() {
            let s = 224.0 / amax;
            for v in buf.iter_mut() {
                *v = rt(*v * s, ftz) / s;
            }
            return;
        }
    }
    for v in buf.iter_mut() {
        *v = rt(*v, ftz);
    }
}

/// Per-row scale variant: each row's absmax lands at 224 before
/// quantization. Used for activations (row = token, FP8_SIM_AROWSCALE) and
/// for weights (row = output neuron, FP8_SIM_WROWSCALE).
fn apply_e4m3_rows(buf: &mut [f32], k: usize, ftz: bool) {
    for row in buf.chunks_mut(k) {
        let mut amax = 0.0f32;
        for &v in row.iter() {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        if amax > 0.0 && amax.is_finite() {
            let s = 224.0 / amax;
            for v in row.iter_mut() {
                *v = rt(*v * s, ftz) / s;
            }
        } else {
            for v in row.iter_mut() {
                *v = rt(*v, ftz);
            }
        }
    }
}

fn converted_weights(b: &[u8], n: usize, k: usize, q6k: bool, mode: u16) -> Arc<Vec<f32>> {
    let quant = mode & FP8_SIM_WEIGHT != 0;
    let wscale = mode & FP8_SIM_WSCALE != 0;
    let wrowscale = mode & FP8_SIM_WROWSCALE != 0;
    let ftz = mode & FP8_SIM_FTZ != 0;
    let cfg = (quant as u8)
        | ((wscale as u8) << 1)
        | ((q6k as u8) << 2)
        | ((ftz as u8) << 3)
        | ((wrowscale as u8) << 4);
    let key = (b.as_ptr() as usize, b.len(), cfg);
    let cache = WeightCache::get();
    if let Ok(map) = cache.lock() {
        if let Some(hit) = map.get(&key) {
            return hit.clone();
        }
    }
    let mut w = dequant_rows(b, n, k, q6k);
    if quant {
        if wrowscale {
            // per-output-channel scale: each weight row (neuron, length k)
            // absmax lands at 224 -- the weight_scale_inv granularity many
            // FP8 checkpoints ship (per-tensor when one scale covers all rows)
            apply_e4m3_rows(&mut w, k, ftz);
        } else {
            apply_e4m3(&mut w, wscale, ftz);
        }
    }
    let arc = Arc::new(w);
    if let Ok(mut map) = cache.lock() {
        map.insert(key, arc.clone());
    }
    arc
}

/// f32 GEMM with B in [n, k] row-major (the CpuMatMul::forward_b_transposed
/// layout), Rayon-parallel via the gemm crate.
fn gemm_bt(a: &[f32], b: &[f32], output: &mut [f32], m: usize, n: usize, k: usize) {
    unsafe {
        gemm::gemm(
            m,
            n,
            k,
            output.as_mut_ptr(),
            1,
            n as isize,
            false,
            a.as_ptr(),
            1,
            k as isize,
            b.as_ptr(),
            k as isize,
            1,
            0.0f32,
            1.0f32,
            false,
            false,
            false,
            gemm::Parallelism::Rayon(0),
        );
    }
}

/// The simulated quantized GEMM. `mode` comes from fp8_sim_mode(); a mode
/// of 0 must never reach here (the dispatch returns the real kernel).
fn sim_gemm(
    a: &[f32],
    b_quantized: &[u8],
    output: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    q6k: bool,
    mode: u16,
) -> Result<()> {
    if a.len() != m * k {
        return Err(KernelError::DimensionMismatch {
            expected: m * k,
            got: a.len(),
        });
    }
    if output.len() != m * n {
        return Err(KernelError::DimensionMismatch {
            expected: m * n,
            got: output.len(),
        });
    }
    let (block_bytes, block_size) = if q6k {
        (Q6K_BLOCK_BYTES, Q6K_BLOCK_SIZE)
    } else {
        (Q4K_BLOCK_BYTES, Q4K_BLOCK_SIZE)
    };
    if !k.is_multiple_of(block_size) {
        return Err(KernelError::InvalidConfig(format!(
            "k={k} must be divisible by block size {block_size}"
        )));
    }
    let blocks_per_row = k / block_size;
    let expected_b_bytes = n * blocks_per_row * block_bytes;
    if b_quantized.len() != expected_b_bytes {
        return Err(KernelError::DimensionMismatch {
            expected: expected_b_bytes,
            got: b_quantized.len(),
        });
    }

    if mode & (FP8_SIM_Q8ACT | FP8_SIM_MMQF16) != 0 {
        let f16_scales = mode & FP8_SIM_MMQF16 != 0;
        sim_gemm_q8(a, b_quantized, output, m, n, k, q6k, f16_scales);
        return Ok(());
    }

    let weights = converted_weights(b_quantized, n, k, q6k, mode);

    let mut act_scratch: Vec<f32>;
    let a_used: &[f32] = if mode & FP8_SIM_ACT != 0 {
        let ftz = mode & FP8_SIM_FTZ != 0;
        act_scratch = a.to_vec();
        if mode & FP8_SIM_AROWSCALE != 0 {
            apply_e4m3_rows(&mut act_scratch, k, ftz);
        } else {
            for v in act_scratch.iter_mut() {
                *v = rt(*v, ftz);
            }
        }
        &act_scratch
    } else if mode & FP8_SIM_AQ8RT != 0 {
        // Q8_1 activation round-trip (quant-dequant per 32-group): the
        // activation storage/traffic class of the exact-GPU route, paired
        // here with e4m3 weights and an f32-accumulated GEMM.
        act_scratch = a.to_vec();
        let mut q8 = [0i8; 32];
        for row in act_scratch.chunks_mut(k) {
            for g in row.chunks_mut(32) {
                let (d, _sum) = q8_quant_group(g, &mut q8);
                for (t, qi) in g.iter_mut().zip(q8.iter()) {
                    *t = d * *qi as f32;
                }
            }
        }
        &act_scratch
    } else {
        a
    };

    gemm_bt(a_used, &weights, output, m, n, k);
    Ok(())
}

// -- Q8_1-activation / mmq-f16-scale simulation (2026-11-19) -------------------
//
// The numerics class of llama.cpp's mmq (the 7335 tok/s reference) and of
// tempura's TEMPURA_PREFILL_PRECISION=exact GPU route, computed on the CPU:
// activations quantized to Q8_1 (per-32 d = amax/127 stored f16, q int8),
// weights kept native-quantized, the dot product as an exact int32 C plus a
// scale chain. Two classes:
//  - f16_scales = false: the exact-GPU class -- all scale arithmetic in f32,
//    the min-term rowsum is the exact integer sum of the q8 values (what
//    q4k_mma128 computes today; control arm "q8act").
//  - f16_scales = true: llama.cpp's mmq class -- per (neuron, 32-group) the
//    weight products (d*sc) and (dmin*mv) are rounded through f16 (their
//    load-time half2 pre-extraction, one __hmul2), and the activation-side
//    min-term operand is the f32 sum of the RAW activations rounded to f16
//    (their Q8_1 `sum` field, make_half2(d, sum)). The Q6_K side has NO f16
//    scale rounding in mmq (x_df/y_df are f32) -- modeled identically here.
//    Arm "mmq" = q8act + this.

#[inline]
fn f16rt(x: f32) -> f32 {
    f16_to_f32(crate::ggml::helpers::f32_to_f16(x))
}

/// Quantize one 32-element activation group to Q8_1 (the GPU kernel's
/// convention): d = amax/127 (f32, stored f16 downstream), q = round(a/d)
/// clamped to +-127. Returns (d_f32, exact integer rowsum of q).
#[inline]
fn q8_quant_group(vals: &[f32], q: &mut [i8; 32]) -> (f32, i32) {
    let mut amax = 0.0f32;
    for &v in vals {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    let d = if amax == 0.0 { 1.0f32 } else { amax / 127.0 };
    let mut sum = 0i32;
    for (t, &v) in vals.iter().enumerate() {
        let r = (v / d).round();
        let qi = if r > 127.0 {
            127
        } else if r < -127.0 {
            -127
        } else {
            r as i32
        };
        q[t] = qi as i8;
        sum += qi;
    }
    (d, sum)
}

/// Per-element Q6_K int values (q - 32) and scale-index map, mirroring
/// q6k_dot_block's decode exactly.
fn q6k_block_ints(block: &[u8]) -> ([i32; Q6K_BLOCK_SIZE], [u8; Q6K_BLOCK_SIZE]) {
    let ql = &block[0..128];
    let qh = &block[128..192];
    let mut vals = [0i32; Q6K_BLOCK_SIZE];
    let mut scidx = [0u8; Q6K_BLOCK_SIZE];
    for half in 0..2usize {
        let ql_off = half * 64;
        let qh_off = half * 32;
        let y_off = half * 128;
        for l in 0..32usize {
            let is = l / 16;
            let q1 = ((ql[ql_off + l] & 0xF) | ((qh[qh_off + l] & 3) << 4)) as i32 - 32;
            let q2 = ((ql[ql_off + l + 32] & 0xF) | (((qh[qh_off + l] >> 2) & 3) << 4)) as i32 - 32;
            let q3 = ((ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4) & 3) << 4)) as i32 - 32;
            let q4 = ((ql[ql_off + l + 32] >> 4) | (((qh[qh_off + l] >> 6) & 3) << 4)) as i32 - 32;
            vals[y_off + l] = q1;
            vals[y_off + l + 32] = q2;
            vals[y_off + l + 64] = q3;
            vals[y_off + l + 96] = q4;
            for s in 0..4usize {
                let sc = (half * 8 + is + 2 * s) as u8;
                scidx[y_off + l + 32 * s] = sc;
            }
        }
    }
    (vals, scidx)
}

/// Q4_K per-32-group nibbles + scales, mirroring q4k_dequant_block's decode:
/// group g (0..8): j = g/2, hi = g%2, elements e = j*64 + hi*32 + t (t<32),
/// nibble = (qs[j*32 + t] >> (4*hi)) & 0xF, scale sc[g], min m[g].
fn q4k_group(block: &[u8], g: usize) -> (f32, f32, f32, f32, [u8; 32]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let (sc, m) = crate::quantized::q4k_unpack_scales(&block[4..16]);
    let qs = &block[16..144];
    let j = g / 2;
    let hi = g % 2;
    let mut nib = [0u8; 32];
    for t in 0..32 {
        nib[t] = (qs[j * 32 + t] >> (4 * hi)) & 0xF;
    }
    (d, sc[g], dmin, m[g], nib)
}

fn sim_gemm_q8(
    a: &[f32],
    b_quantized: &[u8],
    output: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    q6k: bool,
    f16_scales: bool,
) {
    let (block_bytes, block_size) = if q6k {
        (Q6K_BLOCK_BYTES, Q6K_BLOCK_SIZE)
    } else {
        (Q4K_BLOCK_BYTES, Q4K_BLOCK_SIZE)
    };
    let bpr = k / block_size;
    let b_ptr = b_quantized.as_ptr();
    let out_ptr = output.as_mut_ptr();
    crate::inference_pool::par_run(n, |j0, j1| {
        let mut q8 = [0i8; 32];
        for j in j0..j1 {
            for i in 0..m {
                let arow = &a[i * k..];
                let mut acc = 0.0f32;
                for kb in 0..bpr {
                    let block = unsafe {
                        std::slice::from_raw_parts(
                            b_ptr.add((j * bpr + kb) * block_bytes),
                            block_bytes,
                        )
                    };
                    let ablk = &arow[kb * block_size..][..block_size];
                    if q6k {
                        // Q6_K: 16 sub-blocks of 16 elements, per-sub-block
                        // i8 scale, d f16; all scale arithmetic f32 in BOTH
                        // classes (llama.cpp's mmq Q6_K path keeps f32).
                        let (q_int, scidx) = q6k_block_ints(block);
                        let d = f16_to_f32(u16::from_le_bytes([block[208], block[209]]));
                        for g in 0..8 {
                            let (da, _sumq) = q8_quant_group(&ablk[g * 32..][..32], &mut q8);
                            let d8 = f16rt(da);
                            for s in 0..2 {
                                let e0 = g * 32 + s * 16;
                                let mut c = 0i64;
                                for t in 0..16 {
                                    c += q8[s * 16 + t] as i64 * q_int[e0 + t] as i64;
                                }
                                let sc = block[192 + scidx[e0] as usize] as i8 as f32;
                                acc += c as f32 * sc * d * d8;
                            }
                        }
                    } else {
                        for g in 0..8 {
                            let (d, sc, dmin, mv, nib) = q4k_group(block, g);
                            let vals = &ablk[g * 32..][..32];
                            let (da, sumq) = q8_quant_group(vals, &mut q8);
                            let d8 = f16rt(da);
                            let mut c = 0i64;
                            for t in 0..32 {
                                c += q8[t] as i64 * nib[t] as i64;
                            }
                            if f16_scales {
                                // llama.cpp mmq class: (d*sc) and (dmin*mv)
                                // rounded to f16 at load; the min-term
                                // activation operand is the f32 sum of the
                                // RAW activations rounded to f16 (the Q8_1
                                // `sum` field).
                                let dma = f16rt(d * sc);
                                let dmy = f16rt(-(dmin * mv));
                                let mut suma = 0.0f32;
                                for &v in vals {
                                    suma += v;
                                }
                                acc += dma * d8 * c as f32;
                                acc += dmy * f16rt(suma);
                            } else {
                                // exact-GPU class: f32 scales, exact int
                                // rowsum read from the ds word.
                                acc += (d * sc) * d8 * c as f32;
                                acc += -(dmin * mv) * d8 * sumq as f32;
                            }
                        }
                    }
                }
                unsafe { *out_ptr.add(i * n + j) = acc };
            }
        }
    });
}

/// Simulation MatMulQ: implements the Q4K/Q6K entries with the e4m3
/// round-trips; every other format delegates to the real
/// CpuMatMulQ4KOpt unchanged.
pub struct Fp8SimMatMulQ;

impl MatMulQ for Fp8SimMatMulQ {
    fn forward_b_transposed_q4k(
        &self,
        a: &[f32],
        b_quantized: &[u8],
        output: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        sim_gemm(a, b_quantized, output, m, n, k, false, fp8_sim_mode())
    }

    fn forward_b_transposed_q6k(
        &self,
        a: &[f32],
        b_quantized: &[u8],
        output: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        sim_gemm(a, b_quantized, output, m, n, k, true, fp8_sim_mode())
    }

    fn forward_b_transposed_i2s(
        &self,
        a: &[f32],
        b_quantized: &[u8],
        output: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        CpuMatMulQ4KOpt.forward_b_transposed_i2s(a, b_quantized, output, m, n, k)
    }

    fn forward_i2s_preq(
        &self,
        preq_q8: &[i8],
        preq_scale: f32,
        preq_sum: i32,
        b_quantized: &[u8],
        output: &mut [f32],
        n: usize,
        k: usize,
    ) -> Result<()> {
        CpuMatMulQ4KOpt.forward_i2s_preq(preq_q8, preq_scale, preq_sum, b_quantized, output, n, k)
    }

    fn forward_i2s_lut(
        &self,
        a: &[f32],
        b_transposed: &[u8],
        output: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        CpuMatMulQ4KOpt.forward_i2s_lut(a, b_transposed, output, m, n, k)
    }
}

// The e4m3 round-trip error is a per-operand property (half-ulp of a
// 3-mantissa format = 2^-4 worst case, proptest-gated in the tests below);
// the dot-level bound is data-dependent (cancellative sums), so the
// equivalence claim is carried by the runtime comparison: the
// tools/fp8-sim MMLU/logit-band harness vs the unmodified CPU reference.
// NOT in the kernel-verify registry table: that gate enforces <= 5% for
// OPTIMIZED kernels; this is an intentional-approximation simulation
// harness (slower than the reference, default-off), not an optimization.
impl crate::VerifiedEquivalent<CpuMatMulQ4KOpt> for Fp8SimMatMulQ {
    fn max_relative_error() -> f64 {
        0.0625
    }
    fn proof_name() -> &'static str {
        "proptest:e4m3_roundtrip_bounds + dualpipeline:tools/fp8-sim (MMLU agreement \
         + logit band vs unmodified CPU reference)"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }
}

/// Engine-facing dispatch: the real kernel unless a simulation mode is
/// active. Default path cost is one atomic load (plus a one-time env parse).
pub enum MatMulQDispatch {
    Real(CpuMatMulQ4KOpt),
    Sim(Fp8SimMatMulQ),
}

impl MatMulQ for MatMulQDispatch {
    fn forward_b_transposed_q4k(
        &self,
        a: &[f32],
        b_quantized: &[u8],
        output: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        match self {
            MatMulQDispatch::Real(kk) => {
                kk.forward_b_transposed_q4k(a, b_quantized, output, m, n, k)
            }
            MatMulQDispatch::Sim(kk) => {
                kk.forward_b_transposed_q4k(a, b_quantized, output, m, n, k)
            }
        }
    }

    fn forward_b_transposed_q6k(
        &self,
        a: &[f32],
        b_quantized: &[u8],
        output: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        match self {
            MatMulQDispatch::Real(kk) => {
                kk.forward_b_transposed_q6k(a, b_quantized, output, m, n, k)
            }
            MatMulQDispatch::Sim(kk) => {
                kk.forward_b_transposed_q6k(a, b_quantized, output, m, n, k)
            }
        }
    }

    fn forward_b_transposed_i2s(
        &self,
        a: &[f32],
        b_quantized: &[u8],
        output: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        match self {
            MatMulQDispatch::Real(kk) => {
                kk.forward_b_transposed_i2s(a, b_quantized, output, m, n, k)
            }
            MatMulQDispatch::Sim(kk) => {
                kk.forward_b_transposed_i2s(a, b_quantized, output, m, n, k)
            }
        }
    }

    fn forward_i2s_preq(
        &self,
        preq_q8: &[i8],
        preq_scale: f32,
        preq_sum: i32,
        b_quantized: &[u8],
        output: &mut [f32],
        n: usize,
        k: usize,
    ) -> Result<()> {
        match self {
            MatMulQDispatch::Real(kk) => {
                kk.forward_i2s_preq(preq_q8, preq_scale, preq_sum, b_quantized, output, n, k)
            }
            MatMulQDispatch::Sim(kk) => {
                kk.forward_i2s_preq(preq_q8, preq_scale, preq_sum, b_quantized, output, n, k)
            }
        }
    }

    fn forward_i2s_lut(
        &self,
        a: &[f32],
        b_transposed: &[u8],
        output: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        match self {
            MatMulQDispatch::Real(kk) => kk.forward_i2s_lut(a, b_transposed, output, m, n, k),
            MatMulQDispatch::Sim(kk) => kk.forward_i2s_lut(a, b_transposed, output, m, n, k),
        }
    }
}

pub fn matmulq_dispatch() -> MatMulQDispatch {
    if fp8_sim_mode() == 0 {
        MatMulQDispatch::Real(CpuMatMulQ4KOpt)
    } else {
        MatMulQDispatch::Sim(Fp8SimMatMulQ)
    }
}

// Inherent-method delegation: forward_quantized also uses CpuMatMulQ4KOpt's
// non-trait methods. The m==1/decode-class entries (preq, fused) stay on the
// real kernel in Sim mode too (the fp8 target is the PREFILL projections);
// forward_prefill_q4kx8 DECLINES so callers fall back to the generic
// qmm_indexed route, which the simulation covers.
impl MatMulQDispatch {
    pub fn forward_q4k_preq(
        &self,
        preq: &crate::quantized::PreQuantizedActivations,
        a_f32: &[f32],
        b_quantized: &[u8],
        output: &mut [f32],
        n: usize,
    ) -> Result<()> {
        CpuMatMulQ4KOpt.forward_q4k_preq(preq, a_f32, b_quantized, output, n)
    }

    pub fn forward_q6k_preq(
        &self,
        preq: &crate::quantized::PreQuantizedActivations,
        a_f32: &[f32],
        b_quantized: &[u8],
        output: &mut [f32],
        n: usize,
    ) -> Result<()> {
        CpuMatMulQ4KOpt.forward_q6k_preq(preq, a_f32, b_quantized, output, n)
    }

    pub fn forward_prefill_q4kx8(
        &self,
        a: &[f32],
        b_repacked: &[crate::ggml::blocks::BlockQ4Kx8],
        output: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> bool {
        match self {
            MatMulQDispatch::Real(kk) => kk.forward_prefill_q4kx8(a, b_repacked, output, m, n, k),
            MatMulQDispatch::Sim(_) => false, // force the simulated generic route
        }
    }

    pub fn fused_q4k_preq_2(
        &self,
        preq: &crate::quantized::PreQuantizedActivations,
        b1: &[u8],
        out1: &mut [f32],
        n1: usize,
        b2: &[u8],
        out2: &mut [f32],
        n2: usize,
    ) {
        CpuMatMulQ4KOpt.fused_q4k_preq_2(preq, b1, out1, n1, b2, out2, n2)
    }

    pub fn fused_q4k_preq_3(
        &self,
        preq: &crate::quantized::PreQuantizedActivations,
        b1: &[u8],
        out1: &mut [f32],
        n1: usize,
        b2: &[u8],
        out2: &mut [f32],
        n2: usize,
        b3: &[u8],
        out3: &mut [f32],
        n3: usize,
    ) {
        CpuMatMulQ4KOpt.fused_q4k_preq_3(preq, b1, out1, n1, b2, out2, n2, b3, out3, n3)
    }

    pub fn fused_q6k_preq_2(
        &self,
        a_f32: &[f32],
        b1: &[u8],
        out1: &mut [f32],
        n1: usize,
        b2: &[u8],
        out2: &mut [f32],
        n2: usize,
        k: usize,
    ) {
        CpuMatMulQ4KOpt.fused_q6k_preq_2(a_f32, b1, out1, n1, b2, out2, n2, k)
    }

    pub fn fused_q6k_preq_3(
        &self,
        a_f32: &[f32],
        b1: &[u8],
        out1: &mut [f32],
        n1: usize,
        b2: &[u8],
        out2: &mut [f32],
        n2: usize,
        b3: &[u8],
        out3: &mut [f32],
        n3: usize,
        k: usize,
    ) {
        CpuMatMulQ4KOpt.fused_q6k_preq_3(a_f32, b1, out1, n1, b2, out2, n2, b3, out3, n3, k)
    }

    pub fn fused_q4k_2_f16_1_preq(
        &self,
        preq: &crate::quantized::PreQuantizedActivations,
        b1: &[u8],
        out1: &mut [f32],
        n1: usize,
        b2: &[u8],
        out2: &mut [f32],
        n2: usize,
        f16_bytes: &[u8],
        out3: &mut [f32],
        n3: usize,
        k: usize,
        a_f32: &[f32],
    ) {
        CpuMatMulQ4KOpt.fused_q4k_2_f16_1_preq(
            preq, b1, out1, n1, b2, out2, n2, f16_bytes, out3, n3, k, a_f32,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sim_gemm_matches_cpu_q4k_within_e4m3_band() {
        // random native-GGUF Q4K blocks (uniform data cannot catch layout
        // bugs -- the standing rule); the sim must agree with the real
        // CpuMatMulQ4KOpt within the e4m3 operand band, gated
        // cancellation-aware: |got - ref| <= 0.07 * sum|terms| + 1e-6.
        use crate::quantized::{q4k_dot_block, CpuMatMulQ4KOpt, MatMulQ};
        let (m, n, k) = (4usize, 64usize, 256usize);
        let bpr = k / Q4K_BLOCK_SIZE;
        let mut b = vec![0u8; n * bpr * Q4K_BLOCK_BYTES];
        let mut x = 0xdeadbeefu32;
        for blk in b.chunks_mut(Q4K_BLOCK_BYTES) {
            // realistic magnitudes: d=0.01, dmin=0.001 (weights land in
            // roughly +-0.5 like real Llama Q4K tensors)
            blk[0..2].copy_from_slice(&crate::ggml::helpers::f32_to_f16(0.01).to_le_bytes());
            blk[2..4].copy_from_slice(&crate::ggml::helpers::f32_to_f16(0.001).to_le_bytes());
            for byte in blk[4..].iter_mut() {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                *byte = (x >> 24) as u8;
            }
        }
        // random activations in a post-RMSNorm-ish range
        let mut a = vec![0.0f32; m * k];
        for v in a.iter_mut() {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = ((x >> 8) as i32 as f32 / 8388608.0) - 1.0;
        }

        let mut ref_out = vec![0.0f32; m * n];
        CpuMatMulQ4KOpt
            .forward_b_transposed_q4k(&a, &b, &mut ref_out, m, n, k)
            .unwrap();

        let saved = fp8_sim_mode();
        // every weight-side arm of the 2026-12-05 verdict round must stay
        // inside the e4m3 operand band (aq8rt adds the ~1% Q8_1 class)
        for mode in [
            FP8_SIM_ACT | FP8_SIM_WEIGHT | FP8_SIM_WSCALE,
            FP8_SIM_WEIGHT | FP8_SIM_WSCALE,
            FP8_SIM_WEIGHT | FP8_SIM_WROWSCALE,
            FP8_SIM_WEIGHT | FP8_SIM_WSCALE | FP8_SIM_AQ8RT,
            FP8_SIM_WEIGHT | FP8_SIM_WROWSCALE | FP8_SIM_AQ8RT,
        ] {
            fp8_sim_set_mode(mode);
            let mut sim_out = vec![0.0f32; m * n];
            Fp8SimMatMulQ
                .forward_b_transposed_q4k(&a, &b, &mut sim_out, m, n, k)
                .unwrap();
            fp8_sim_set_mode(saved);

            let mut worst = 0.0f64;
            for i in 0..m {
                for j in 0..n {
                    // cancellation-aware reference: sum of |a * w| per output
                    let mut abssum = 0.0f64;
                    for blk in 0..bpr {
                        let block = &b[(j * bpr + blk) * Q4K_BLOCK_BYTES..][..Q4K_BLOCK_BYTES];
                        let a_slice = &a[i * k + blk * Q4K_BLOCK_SIZE..][..Q4K_BLOCK_SIZE];
                        // |terms| via the same dot on sign-flipped activations is
                        // awkward; approximate with |dot| terms using dequant
                        let mut deq = [0.0f32; Q4K_BLOCK_SIZE];
                        q4k_dequant_block(block, &mut deq);
                        for t in 0..Q4K_BLOCK_SIZE {
                            abssum += (a_slice[t].abs() * deq[t].abs()) as f64;
                        }
                    }
                    let diff = (sim_out[i * n + j] - ref_out[i * n + j]).abs() as f64;
                    let gate = 0.07 * abssum + 1e-6;
                    let ratio = diff / gate;
                    if ratio > worst {
                        worst = ratio;
                    }
                }
            }
            assert!(
                worst <= 1.0,
                "mode {mode:#06x}: sim vs real max err/gate = {worst} (layout bug if >> 1)"
            );
        }
    }

    #[test]
    fn mmq_f16_sim_within_f16_scale_band() {
        // The mmq-class sim (Q8_1 acts + f16 scale products) must agree with
        // the real CpuMatMulQ4KOpt within the f16-scale band: each of the
        // three f16 roundings contributes <= 2^-11 relative, so gate
        // |got - ref| <= 0.01 * sum|terms| + 1e-6 (cancellation-aware).
        use crate::quantized::{CpuMatMulQ4KOpt, MatMulQ};
        let (m, n, k) = (4usize, 64usize, 256usize);
        let bpr = k / Q4K_BLOCK_SIZE;
        let mut b = vec![0u8; n * bpr * Q4K_BLOCK_BYTES];
        let mut x = 0xdeadbeefu32;
        for blk in b.chunks_mut(Q4K_BLOCK_BYTES) {
            blk[0..2].copy_from_slice(&crate::ggml::helpers::f32_to_f16(0.01).to_le_bytes());
            blk[2..4].copy_from_slice(&crate::ggml::helpers::f32_to_f16(0.001).to_le_bytes());
            for byte in blk[4..].iter_mut() {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                *byte = (x >> 24) as u8;
            }
        }
        let mut a = vec![0.0f32; m * k];
        for v in a.iter_mut() {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = ((x >> 8) as i32 as f32 / 8388608.0) - 1.0;
        }

        let mut ref_out = vec![0.0f32; m * n];
        CpuMatMulQ4KOpt
            .forward_b_transposed_q4k(&a, &b, &mut ref_out, m, n, k)
            .unwrap();

        for (label, mode) in [
            ("q8act", FP8_SIM_Q8ACT),
            ("mmq", FP8_SIM_Q8ACT | FP8_SIM_MMQF16),
        ] {
            let saved = fp8_sim_mode();
            fp8_sim_set_mode(mode);
            let mut sim_out = vec![0.0f32; m * n];
            Fp8SimMatMulQ
                .forward_b_transposed_q4k(&a, &b, &mut sim_out, m, n, k)
                .unwrap();
            fp8_sim_set_mode(saved);

            let mut worst = 0.0f64;
            for i in 0..m {
                for j in 0..n {
                    let mut abssum = 0.0f64;
                    for blk in 0..bpr {
                        let block = &b[(j * bpr + blk) * Q4K_BLOCK_BYTES..][..Q4K_BLOCK_BYTES];
                        let a_slice = &a[i * k + blk * Q4K_BLOCK_SIZE..][..Q4K_BLOCK_SIZE];
                        let mut deq = [0.0f32; Q4K_BLOCK_SIZE];
                        q4k_dequant_block(block, &mut deq);
                        for t in 0..Q4K_BLOCK_SIZE {
                            abssum += (a_slice[t].abs() * deq[t].abs()) as f64;
                        }
                    }
                    let diff = (sim_out[i * n + j] - ref_out[i * n + j]).abs() as f64;
                    let gate = 0.01 * abssum + 1e-6;
                    let ratio = diff / gate;
                    if ratio > worst {
                        worst = ratio;
                    }
                }
            }
            assert!(
                worst <= 1.0,
                "{label} sim vs real max err/gate = {worst} (layout bug if >> 1)"
            );
        }
    }

    #[test]
    fn q6k_dequant_matches_dot_block() {
        // dequant must reproduce q6k_dot_block's value convention: dotting
        // the dequantized block against a one-hot activation picks out the
        // element q6k_dot_block computes for the same index.
        use crate::quantized::q6k_dot_block;
        let mut block = vec![0u8; Q6K_BLOCK_BYTES];
        // deterministic pseudo-random block
        let mut x = 0x12345678u32;
        for b in block.iter_mut() {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (x >> 24) as u8;
        }
        block[208] = 0x00;
        block[209] = 0x3c; // d = 1.0
        let mut deq = vec![0.0f32; Q6K_BLOCK_SIZE];
        q6k_dequant_block(&block, &mut deq);
        for hot in [0usize, 1, 63, 64, 100, 200, 255] {
            let mut a = vec![0.0f32; Q6K_BLOCK_SIZE];
            a[hot] = 1.0;
            let dot = q6k_dot_block(&block, &a);
            assert!(
                (dot - deq[hot]).abs() <= 1e-5 * deq[hot].abs().max(1.0),
                "hot={hot}: dot={dot} deq={}",
                deq[hot]
            );
        }
    }

    #[test]
    fn e4m3_roundtrip_is_identity_on_grid() {
        // every finite encoding (incl. subnormals) round-trips to the same
        // byte; the NaN encodings 0x7f/0xff are excluded (the writer
        // normalizes NaN to 0x7f)
        for b in 0u16..=255 {
            let byte = b as u8;
            if byte & 0x7F == 0x7F {
                continue; // NaN encodings
            }
            let v = hw_e4m3_bits_to_f32(byte);
            let back = hw_f32_to_e4m3_bits(v);
            assert_eq!(back, byte, "b={b:#04x} v={v:e}");
        }
    }

    #[test]
    fn hw_e4m3_decode_known_values() {
        assert_eq!(hw_e4m3_bits_to_f32(0x00), 0.0);
        assert_eq!(hw_e4m3_bits_to_f32(0x80), -0.0);
        assert_eq!(hw_e4m3_bits_to_f32(0x01), 2.0f32.powi(-9)); // min subnormal
        assert_eq!(hw_e4m3_bits_to_f32(0x07), 7.0 * 2.0f32.powi(-9));
        assert_eq!(hw_e4m3_bits_to_f32(0x08), 2.0f32.powi(-6)); // min normal
        assert_eq!(hw_e4m3_bits_to_f32(0x38), 1.0);
        assert_eq!(hw_e4m3_bits_to_f32(0x7E), 448.0); // max finite
        assert!(hw_e4m3_bits_to_f32(0x7F).is_nan());
    }

    #[test]
    fn hw_e4m3_encode_edges() {
        assert_eq!(hw_f32_to_e4m3_bits(0.0), 0x00);
        assert_eq!(hw_f32_to_e4m3_bits(-0.0), 0x80);
        // RNE tie between subnormal 6 and 7 -> even (6)
        assert_eq!(hw_f32_to_e4m3_bits(6.5 * 2.0f32.powi(-9)), 0x06);
        // tie between 7 and 8(min normal) -> even (8 = min normal)
        assert_eq!(hw_f32_to_e4m3_bits(7.5 * 2.0f32.powi(-9)), 0x08);
        assert_eq!(hw_f32_to_e4m3_bits(1e30), 0x7E);
        assert!(hw_f32_to_e4m3_bits(f32::NAN) == 0x7F);
    }

    #[test]
    fn roundtrip_rel_error_bounded() {
        // every finite f32 in the representable range round-trips with
        // worst-case relative error 2^-4 (half-ulp of a 3-mantissa format)
        let mut x = 0.1f32;
        let mut worst = 0.0f32;
        for i in 0..20000 {
            x = (x * 1.0001 + 0.0003 * (i as f32 % 7.0)).fract().abs() * 400.0;
            if x == 0.0 || !x.is_finite() {
                continue;
            }
            let back = e4m3_roundtrip(x);
            let rel = ((back - x) / x).abs();
            if rel > worst {
                worst = rel;
            }
        }
        assert!(worst <= 0.0625 + 1e-6, "worst rel err {worst}");
    }

    mod prop_tests {
        use super::*;
        use proptest::prelude::*;

        /// The full 32-bit pattern space -- f32 subnormals, e4m3-range
        /// values, the saturation ceiling, infinities and NaN payloads all
        /// reach their documented branch, so one strategy exercises every
        /// class the round-trip contract names.
        fn any_f32_bits() -> impl Strategy<Value = f32> {
            any::<u32>().prop_map(f32::from_bits)
        }

        proptest! {
            #![proptest_config(ProptestConfig::with_cases(1024))]

            /// THE proptest `Fp8SimMatMulQ::proof_name()` cites
            /// ("proptest:e4m3_roundtrip_bounds") -- the citation was
            /// written 2026-11-18 ahead of the proptest that never landed
            /// (issue #35 / ledger B4). Semantics, per the comment above the
            /// VerifiedEquivalent impl: the e4m3 round-trip error is a
            /// per-operand property, half-ulp of a 3-mantissa format =
            /// 2^-4 worst case. Both encoders Fp8SimMatMulQ's GEMM operands
            /// go through (`rt(x, ftz)` -- `e4m3_roundtrip` with hardware
            /// semantics, subnormals preserved; `e4m3_roundtrip_ftz` with
            /// the KV-cache helper's flush-to-zero convention, selected by
            /// the FP8_SIM_FTZ mode bit) must satisfy, for EVERY f32:
            ///
            /// * finite |x| <= 448 (e4m3's dynamic range):
            ///   - |x| >= 2^-6 (normal): relative error <= 2^-4;
            ///   - 0 < |x| < 2^-6: hw keeps the subnormal grid, absolute
            ///     error <= 2^-10; ftz flushes to SIGNED zero;
            ///   - sign preserved, round-trip idempotent (re-encoding a
            ///     decoded value is the identity);
            /// * finite |x| > 448 or +-inf: saturation to +-448 (E4M3FN
            ///   has no infinity), sign preserved;
            /// * NaN: hw -> NaN (0x7F is an e4m3fn NaN encoding); ftz ->
            ///   +-480.0 (0x7F through the shared decoder's documented
            ///   normal path -- e4m3.rs: "documented rather than
            ///   special-cased").
            #[test]
            fn e4m3_roundtrip_bounds(x in any_f32_bits()) {
                let hw = e4m3_roundtrip(x);
                let ftz = e4m3_roundtrip_ftz(x);

                if x.is_nan() {
                    // NaN payloads are not preserved by either encoder;
                    // only the documented class is pinned: the shared
                    // writer normalizes NaN to 0x7F (sign dropped --
                    // e4m3.rs: "NaN -> 0x7F"), hw decodes that byte as a
                    // NaN, the KV helper's documented normal path maps it
                    // to +480.0.
                    prop_assert!(hw.is_nan());
                    prop_assert_eq!(ftz, 480.0);
                    return Ok(());
                }
                if x.is_infinite() || x.abs() > 448.0 {
                    // Saturation: E4M3FN has no infinity; both encoders
                    // clamp first (hw explicitly, the shared writer via
                    // its +-448 clamp), so the class is sign * 448.
                    let sat = if x.is_sign_negative() { -448.0 } else { 448.0 };
                    prop_assert_eq!(hw, sat);
                    prop_assert_eq!(ftz, sat);
                    // The saturated value is a fixed point.
                    prop_assert_eq!(e4m3_roundtrip(sat), sat);
                    prop_assert_eq!(e4m3_roundtrip_ftz(sat), sat);
                    return Ok(());
                }
                if x == 0.0 {
                    // Signed zero is preserved bitwise by both variants.
                    prop_assert_eq!(hw.to_bits(), x.to_bits());
                    prop_assert_eq!(ftz.to_bits(), x.to_bits());
                    return Ok(());
                }

                let ax = x.abs();
                if ax >= 2.0f32.powi(-6) {
                    // Normal range: half-ulp of a 3-mantissa format.
                    let rel_hw = ((hw as f64) - (x as f64)).abs() / (ax as f64);
                    let rel_ftz = ((ftz as f64) - (x as f64)).abs() / (ax as f64);
                    prop_assert!(
                        rel_hw <= 0.0625 + 1e-9,
                        "hw rel err {rel_hw:.6} for x={x:e}"
                    );
                    prop_assert!(
                        rel_ftz <= 0.0625 + 1e-9,
                        "ftz rel err {rel_ftz:.6} for x={x:e}"
                    );
                } else {
                    // Subnormal range: hw RNEs onto the 2^-9 grid
                    // (abs err <= half-step = 2^-10); the KV helper's
                    // documented convention flushes to signed zero.
                    prop_assert!(
                        ((hw as f64) - (x as f64)).abs() <= 2f64.powi(-10) + 1e-15,
                        "hw abs err for x={x:e}: {hw:e}"
                    );
                    prop_assert_eq!(ftz.to_bits(), if x.is_sign_negative() {
                        (-0.0f32).to_bits()
                    } else {
                        0.0f32.to_bits()
                    });
                }

                // Sign preservation + idempotence hold across every
                // finite in-range class (the decoded value sits exactly
                // on the e4m3 grid, so its re-encode is the identity).
                prop_assert_eq!(hw.is_sign_negative(), x.is_sign_negative());
                prop_assert_eq!(ftz.is_sign_negative(), x.is_sign_negative());
                prop_assert_eq!(e4m3_roundtrip(hw).to_bits(), hw.to_bits());
                prop_assert_eq!(e4m3_roundtrip_ftz(ftz).to_bits(), ftz.to_bits());
            }
        }
    }
}
