//! The Q6_K requant encoder — the single home of the f32 -> Q6_K class
//! the GPU bridge's load-time requant uses (the qwen4 stage-1
//! double-quantization precedent) and the nemochonk staging converter
//! emits (#50 R8: the official-class Flash product whose trunk is Q6K —
//! `engine/examples/nemo_official_export.rs`).
//!
//! One encoder, two byte forms:
//! - **GPU packed** (53 u32/block: f32 `d` + 16 scale bytes biased +128 +
//!   raw ql/qh): [`encode_q6k_packed`] — moved VERBATIM from
//!   `cutile_gpu_forward::CutileGpuModel::encode_q6k_padded` (the only
//!   Q6_K encoder this repo had); the byte stream is unchanged and the
//!   cutile upload path delegates here.
//! - **ggml on-disk blocks** (210 B/block: `ql[128] | qh[64] |
//!   scales[16] (i8) | d (f16)`): [`serialize_q6k_gguf_blocks`] — the
//!   exact inverse of [`pack_q6k_gguf_bytes`] (the standing
//!   GGUF-bytes -> packed bridge), so
//!   `pack(serialize(encode(x))) == encode(x)` holds bit-for-bit
//!   (unit-pinned below).
//!
//! Encoder class (unchanged from the cutile original): naive uniform —
//! per 256-block `d = amax/(31*127)`, group scales
//! `sc = ceil(gmax/(31*d))` clamped to `[1,127]`, codes
//! `q = round(w/(d*sc)) + 32` clamped to `[0,63]`. NOT ggml's
//! make_qx_quants search; the qwen4 stage-1 ppl gate bounds the class.
//! The ggml form stores `d` as RNE f16 (the format's width) while the
//! codes were computed against the f32 `d` — ggml's own encoders share
//! this property, and the per-block round-trip error stays within
//! `amax_block * (0.5 + 32*2^-11)/31` (unit-pinned below).

use tempura_kernels::gpu_block_layout::{Q6K_PACKED_U32S, Q6K_QK};

/// f16 bit pattern -> f32 (the same semantics as the cutile file's
/// `f16_bits_to_f32_inline` — kept local so this module stands alone).
#[inline(always)]
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x3ff) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign << 31);
        }
        let mut e = exp;
        let mut f = frac;
        while (f & 0x400) == 0 {
            f <<= 1;
            e = e.wrapping_sub(1);
        }
        f &= 0x3ff;
        // Subnormals push e below 0 (wrapping); the two's-complement sum
        // reproduces the correct f32 exponent bits -- keep it wrapping so
        // debug builds don't panic (Qwen2.5 imatrix scales hit this).
        let f32_exp = 113u32.wrapping_add(e);
        f32::from_bits((sign << 31) | (f32_exp << 23) | (f << 13))
    } else if exp == 31 {
        if frac == 0 {
            f32::from_bits((sign << 31) | (0xff << 23))
        } else {
            f32::from_bits((sign << 31) | (0xff << 23) | (frac << 13))
        }
    } else {
        let f32_exp = exp + 127 - 15;
        f32::from_bits((sign << 31) | (f32_exp << 23) | (frac << 13))
    }
}

/// Requantize an f32 weight into the GPU Q6_K format with the K axis
/// ZERO-PADDED up to a multiple of 256 (MLA MoE: the Q8_0 expert
/// down-projections have k=1408, not Q4K/Q6K-divisible and unsupported
/// by any GPU weight format -- the values are dequantized to f32 and
/// re-encoded at Q6K-class precision with k_store = 1536; the padded
/// tail is exactly zero and the caller zero-pads the activations to
/// match).  `weights` is [n][k] row-major; `k_store` must be a multiple
/// of Q6K_QK and >= k.
///
/// Encoder (naive uniform, ~Q6_K-class RMSE): per 256-block,
/// d = amax/(31*127) so the largest 16-group runs sc=127, and each
/// group's scale is sc_g = round(amax_g/(31*d)) clamped to [1,127];
/// q = round(w/(d*sc)) + 32 clamped to [0,63].  NOT ggml's
/// make_qx_quants search -- good enough that the double-quantization
/// (Q8_0 -> f32 -> this) stays inside the ppl gate; the unit test
/// bounds the round-trip error vs the Q6K reference class.
pub fn encode_q6k_packed(
    weights: &[f32],
    n: usize,
    k: usize,
    k_store: usize,
) -> Result<Vec<u32>, tempura_kernels::KernelError> {
    if !k_store.is_multiple_of(Q6K_QK) || k_store < k || weights.len() != n * k {
        return Err(tempura_kernels::KernelError::InvalidConfig(format!(
            "encode_q6k_packed: n={n} k={k} k_store={k_store} len={}",
            weights.len()
        )));
    }
    let k_blocks = k_store / Q6K_QK;
    let total_u32s = n * k_blocks * Q6K_PACKED_U32S;
    let mut packed: Vec<u32> = Vec::with_capacity(total_u32s);

    let mut vals = [0.0f32; Q6K_QK];
    let mut scales = [0i8; 16];
    let mut ql = [0u8; 128];
    let mut qh = [0u8; 64];
    for row in 0..n {
        for blk in 0..k_blocks {
            let base = blk * Q6K_QK;
            for (i, v) in vals.iter_mut().enumerate() {
                let idx = base + i;
                *v = if idx < k { weights[row * k + idx] } else { 0.0 };
            }
            // Per-block super-scale + 16 group scales.
            let mut amax = 0.0f32;
            for &v in vals.iter() {
                amax = amax.max(v.abs());
            }
            let d = if amax > 0.0 {
                amax / (31.0 * 127.0)
            } else {
                0.0
            };
            for g in 0..16usize {
                let mut gmax = 0.0f32;
                for l in 0..16usize {
                    gmax = gmax.max(vals[g * 16 + l].abs());
                }
                // CEIL, not nearest: a nearest-rounded sc can leave a
                // group's values outside the +/-31 code range, and the
                // clamped encode then CLIPS them (found on the real
                // V2-Lite expert downs: outlier blocks produced ~12%
                // output errors).  ceil guarantees no clipping at a
                // slightly coarser step for small groups.
                let sc = if d > 0.0 {
                    (gmax / (31.0 * d)).ceil().clamp(1.0, 127.0) as i8
                } else {
                    1
                };
                scales[g] = sc;
            }
            // Codes + ql/qh packing (the ggml Q6_K byte layout this
            // repo's dequantizer reads: element `within` ->
            // half=within/128, sub=(within%128)/32, l=within%32).
            for within in 0..Q6K_QK {
                let half = within / 128;
                let sub = (within % 128) / 32;
                let l = within % 32;
                let g = within / 16;
                let step = d * scales[g] as f32;
                let q = if step > 0.0 {
                    ((vals[within] / step).round() as i64 + 32).clamp(0, 63) as u8
                } else {
                    32
                };
                let ql_idx = half * 64 + l + (sub % 2) * 32;
                let nibble = q & 0xF;
                let shift = (sub / 2) * 4;
                // Two subs share one ql byte at nibbles 0 and 4.
                ql[ql_idx] |= nibble << shift;
                let qh_idx = half * 32 + l;
                qh[qh_idx] |= (q >> 4) << (sub * 2);
            }
            // GPU packed layout (see upload_q6k_bytes).
            packed.push(d.to_bits());
            for w in 0..4usize {
                let b0 = ((scales[w * 4] as i32 + 128) as u8) as u32;
                let b1 = ((scales[w * 4 + 1] as i32 + 128) as u8) as u32;
                let b2 = ((scales[w * 4 + 2] as i32 + 128) as u8) as u32;
                let b3 = ((scales[w * 4 + 3] as i32 + 128) as u8) as u32;
                packed.push(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
            }
            for i in 0..32usize {
                let w = (ql[i * 4] as u32)
                    | ((ql[i * 4 + 1] as u32) << 8)
                    | ((ql[i * 4 + 2] as u32) << 16)
                    | ((ql[i * 4 + 3] as u32) << 24);
                packed.push(w);
            }
            for i in 0..16usize {
                let w = (qh[i * 4] as u32)
                    | ((qh[i * 4 + 1] as u32) << 8)
                    | ((qh[i * 4 + 2] as u32) << 16)
                    | ((qh[i * 4 + 3] as u32) << 24);
                packed.push(w);
            }
            ql.fill(0);
            qh.fill(0);
        }
    }
    debug_assert_eq!(packed.len(), total_u32s);
    Ok(packed)
}

/// Pack raw GGUF Q6_K block bytes (210 per block) into the GPU's
/// 53-u32-per-block layout (the per-block body of `upload_q6k_bytes`,
/// extracted so the qwen4 MoE down blob can concat the IDENTICAL
/// per-expert encoding).
pub fn pack_q6k_gguf_bytes(bytes: &[u8], n: usize, k: usize) -> Vec<u32> {
    debug_assert!(k.is_multiple_of(Q6K_QK));
    let k_blocks = k / Q6K_QK;
    let mut packed: Vec<u32> = Vec::with_capacity(n * k_blocks * Q6K_PACKED_U32S);
    const Q6K_BYTES: usize = 210;
    for row in 0..n {
        for blk in 0..k_blocks {
            let off = (row * k_blocks + blk) * Q6K_BYTES;
            let block = &bytes[off..off + Q6K_BYTES];
            let ql = &block[0..128];
            let qh = &block[128..192];
            let scales = &block[192..208];
            let d_bits = u16::from_le_bytes([block[208], block[209]]);
            let d_f32 = f16_bits_to_f32(d_bits);
            packed.push(d_f32.to_bits());
            for w in 0..4usize {
                let b0 = ((scales[w * 4] as i8) as i32 + 128) as u8;
                let b1 = ((scales[w * 4 + 1] as i8) as i32 + 128) as u8;
                let b2 = ((scales[w * 4 + 2] as i8) as i32 + 128) as u8;
                let b3 = ((scales[w * 4 + 3] as i8) as i32 + 128) as u8;
                packed.push(
                    (b0 as u32) | ((b1 as u32) << 8) | ((b2 as u32) << 16) | ((b3 as u32) << 24),
                );
            }
            for i in 0..32usize {
                let w = (ql[i * 4] as u32)
                    | ((ql[i * 4 + 1] as u32) << 8)
                    | ((ql[i * 4 + 2] as u32) << 16)
                    | ((ql[i * 4 + 3] as u32) << 24);
                packed.push(w);
            }
            for i in 0..16usize {
                let w = (qh[i * 4] as u32)
                    | ((qh[i * 4 + 1] as u32) << 8)
                    | ((qh[i * 4 + 2] as u32) << 16)
                    | ((qh[i * 4 + 3] as u32) << 24);
                packed.push(w);
            }
        }
    }
    packed
}

/// Serialize GPU-packed Q6_K blocks (53 u32 each, [`encode_q6k_packed`]'s
/// output) into ggml on-disk blocks (210 B each: `ql | qh | scales(i8) |
/// d(f16)`). The exact inverse of [`pack_q6k_gguf_bytes`]; `d` narrows
/// f32 -> RNE f16 (the on-disk width).
pub fn serialize_q6k_gguf_blocks(packed: &[u32], n_blocks: usize, out: &mut Vec<u8>) {
    assert_eq!(packed.len(), n_blocks * Q6K_PACKED_U32S);
    out.reserve(n_blocks * 210);
    for blk in 0..n_blocks {
        let p = &packed[blk * Q6K_PACKED_U32S..][..Q6K_PACKED_U32S];
        // ql: u32[5..37] -> 128 raw bytes.
        for i in 5..37 {
            let w = p[i].to_le_bytes();
            out.extend_from_slice(&w);
        }
        // qh: u32[37..53] -> 64 raw bytes.
        for i in 37..53 {
            let w = p[i].to_le_bytes();
            out.extend_from_slice(&w);
        }
        // scales: u32[1..5] carry (sc+128) as u8; the on-disk form is the
        // raw i8 (pack_q6k_gguf_bytes re-adds the +128 bias on read —
        // sc in [1,127] makes wrapping_sub(128) the exact inverse).
        for i in 1..5 {
            let w = p[i].to_le_bytes();
            for b in w {
                out.push(b.wrapping_sub(128));
            }
        }
        // d: f32 bits -> RNE f16.
        let d_f16 = tempura_kernels::ggml::helpers::f32_to_f16(f32::from_bits(p[0]));
        out.extend_from_slice(&d_f16.to_le_bytes());
    }
}

/// Requantize an f32 weight (`weights` = [n][k] row-major) into ggml
/// on-disk Q6_K blocks, K zero-padded to `k_store` (multiple of 256,
/// >= k). The converter-facing form: bytes are ready for a GGUF tensor.
pub fn encode_q6k_gguf_blocks(
    weights: &[f32],
    n: usize,
    k: usize,
    k_store: usize,
) -> Result<Vec<u8>, tempura_kernels::KernelError> {
    let packed = encode_q6k_packed(weights, n, k, k_store)?;
    let mut out = Vec::with_capacity(n * (k_store / Q6K_QK) * 210);
    serialize_q6k_gguf_blocks(&packed, n * (k_store / Q6K_QK), &mut out);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic LCG (no test-dep on rand).
    fn lcg(seed: &mut u64) -> u64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *seed >> 33
    }
    fn rand_f32(seed: &mut u64, scale: f32) -> f32 {
        let v = lcg(seed) as f32 / (u32::MAX as f32 / 2.0) - 1.0;
        v * scale
    }

    #[test]
    fn test_serialize_is_packs_inverse() {
        // pack(serialize(encode(x))) == encode(x) modulo the d field's f16
        // narrowing (the on-disk width; codes/scales/ql/qh exact): a GGUF
        // written from serialize() loads through the standing upload path
        // byte-identically.
        let mut seed = 0x5eedu64;
        let widen = |bits: u32| -> u32 {
            tempura_kernels::ggml::helpers::f16_to_f32(tempura_kernels::ggml::helpers::f32_to_f16(
                f32::from_bits(bits),
            ))
            .to_bits()
        };
        for &(n, k, k_store) in &[(4usize, 512usize, 512usize), (3, 256, 512), (2, 768, 768)] {
            let w: Vec<f32> = (0..n * k).map(|_| rand_f32(&mut seed, 3.0)).collect();
            let packed = encode_q6k_packed(&w, n, k, k_store).unwrap();
            let mut bytes = Vec::new();
            serialize_q6k_gguf_blocks(&packed, n * (k_store / Q6K_QK), &mut bytes);
            assert_eq!(bytes.len(), n * (k_store / Q6K_QK) * 210);
            let mut expected = packed.clone();
            for blk in 0..expected.len() / Q6K_PACKED_U32S {
                expected[blk * Q6K_PACKED_U32S] = widen(expected[blk * Q6K_PACKED_U32S]);
            }
            let repacked = pack_q6k_gguf_bytes(&bytes, n, k_store);
            assert_eq!(repacked, expected, "forms diverge at n={n} k={k}");
        }
    }

    #[test]
    fn test_roundtrip_within_class_bound() {
        // dequant(serialize(encode(x))) vs x: per 256-block the error is
        // bounded by amax_block * (0.5 + 32*2^-11)/31 (rounding to the
        // group grid + the f16 narrowing of d; no clamping occurs because
        // sc = ceil(gmax/(31*d)) keeps every group inside the code range).
        use tempura_kernels::ggml::blocks::BlockQ6K;
        use tempura_kernels::ggml::dequantize::dequantize_row_q6_k;
        let mut seed = 0xC0FFEEu64;
        for &n in &[1usize, 4, 9] {
            let k = 512usize;
            let mut w: Vec<f32> = (0..n * k).map(|_| rand_f32(&mut seed, 7.0)).collect();
            // Edge classes: an all-zero block and an outlier block.
            for i in 0..256 {
                w[i] = 0.0;
            }
            w[256] = 100.0;
            let packed = encode_q6k_packed(&w, n, k, k).unwrap();
            let mut bytes = Vec::new();
            serialize_q6k_gguf_blocks(&packed, n * (k / Q6K_QK), &mut bytes);
            let blocks: &[BlockQ6K] =
                unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const BlockQ6K, n * 2) };
            let mut y = vec![0.0f32; n * k];
            dequantize_row_q6_k(blocks, &mut y);
            for blk in 0..n * (k / Q6K_QK) {
                let amax = w[blk * 256..blk * 256 + 256]
                    .iter()
                    .fold(0.0f32, |a, &v| a.max(v.abs()));
                let bound = amax * (0.5 + 32.0 * f32::powi(2.0, -11)) / 31.0 + 1e-30;
                for i in 0..256 {
                    let e = (y[blk * 256 + i] - w[blk * 256 + i]).abs();
                    assert!(
                        e <= bound,
                        "block {blk} elem {i}: |e|={e} > bound={bound} (amax={amax})"
                    );
                }
            }
        }
    }

    #[test]
    fn test_encoder_is_deterministic() {
        let mut seed = 7u64;
        let w: Vec<f32> = (0..1024).map(|_| rand_f32(&mut seed, 1.0)).collect();
        let a = encode_q6k_gguf_blocks(&w, 4, 256, 256).unwrap();
        let b = encode_q6k_gguf_blocks(&w, 4, 256, 256).unwrap();
        assert_eq!(a, b);
    }
}

#[cfg(test)]
mod w4a16_shape_tests {
    use super::*;

    fn lcg(seed: &mut u64) -> u64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *seed >> 33
    }

    /// The #57 rung-2a shape class: k=896 -> k_store=1024 (the exact
    /// q/o/gate/up/lm_head shapes of the Qwen2.5-0.5B census model).
    /// Round-trip vs the ggml reference dequant with a PER-ELEMENT bound:
    /// half the group step (d*sc_g) + the d f16-narrowing at the element's
    /// own magnitude. The census scales make d SUBNORMAL in f16 (~1.3e-5:
    /// relative rounding up to ~0.24%, not 2^-11) -- a flat amax-based
    /// bound under-covers that class. The pad block must dequantize to
    /// EXACT zeros.
    #[test]
    fn roundtrip_at_w4a16_padded_shape() {
        use tempura_kernels::ggml::blocks::BlockQ6K;
        use tempura_kernels::ggml::dequantize::dequantize_row_q6_k;
        let mut seed = 0xBEEFu64;
        let (n, k, k_store) = (3usize, 896usize, 1024usize);
        let w: Vec<f32> = (0..n * k)
            .map(|i| {
                if i == 900 {
                    42.0 // an outlier in the second row's first block
                } else {
                    let v = lcg(&mut seed) as f32 / (u32::MAX as f32 / 2.0) - 1.0;
                    v * 0.05
                }
            })
            .collect();
        let packed = encode_q6k_packed(&w, n, k, k_store).unwrap();
        let n_blocks = n * (k_store / Q6K_QK);
        let mut bytes = Vec::new();
        serialize_q6k_gguf_blocks(&packed, n_blocks, &mut bytes);
        let blocks: &[BlockQ6K] =
            unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const BlockQ6K, n_blocks) };
        let mut y = vec![0.0f32; n * k_store];
        for (r, row) in y.chunks_mut(k_store).enumerate() {
            let blk: &[BlockQ6K] = unsafe {
                std::slice::from_raw_parts(blocks[r * 4..].as_ptr() as *const BlockQ6K, 4)
            };
            dequantize_row_q6_k(blk, &mut row[..]);
        }
        let f32_to_f16 = |v: f32| {
            tempura_kernels::ggml::helpers::f16_to_f32(tempura_kernels::ggml::helpers::f32_to_f16(
                v,
            ))
        };
        for r in 0..n {
            for blk in 0..4 {
                // Re-derive the encoder's per-block d and per-group sc to
                // build the per-element bound (the encoder's exact math).
                let vals: Vec<f32> = (0..256)
                    .map(|i| {
                        let idx = blk * 256 + i;
                        if idx < k {
                            w[r * k + idx]
                        } else {
                            0.0
                        }
                    })
                    .collect();
                let amax = vals.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                let d = if amax > 0.0 {
                    amax / (31.0 * 127.0)
                } else {
                    0.0
                };
                let d16 = f32_to_f16(d);
                let rel_d = if d > 0.0 { ((d16 - d) / d).abs() } else { 0.0 };
                for g in 0..16usize {
                    let gmax = vals[g * 16..g * 16 + 16]
                        .iter()
                        .fold(0.0f32, |a, &v| a.max(v.abs()));
                    let sc = if d > 0.0 {
                        (gmax / (31.0 * d)).ceil().clamp(1.0, 127.0)
                    } else {
                        1.0
                    };
                    let step = d * sc;
                    for l in 0..16 {
                        let idx = blk * 256 + g * 16 + l;
                        if idx < k {
                            let e = (y[r * k_store + idx] - w[r * k + idx]).abs();
                            let bound = step / 2.0 + w[r * k + idx].abs() * rel_d + 1e-30;
                            assert!(
                                e <= bound,
                                "row {r} blk {blk} group {g} elem {idx}: |e|={e} > {bound}"
                            );
                        } else {
                            assert_eq!(y[r * k_store + idx], 0.0, "pad elem {idx} not zero");
                        }
                    }
                }
            }
        }
    }
}
