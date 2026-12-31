use super::blocks::*;
use super::helpers::{bf16_to_f32, e8m0_to_f32_half, f16_to_f32, get_scale_min_k4, ue4m3_to_f32};
use super::iq_tables::KVALUES_MXFP4;

// -- Basic quants (QK = 32) -------------------------------------------------

pub fn dequantize_row_q4_0(blocks: &[BlockQ4_0], output: &mut [f32]) {
    const QK: usize = 32;
    assert_eq!(output.len(), blocks.len() * QK);
    for (i, blk) in blocks.iter().enumerate() {
        let d = f16_to_f32(blk.d);
        let y = &mut output[i * QK..][..QK];
        for j in 0..QK / 2 {
            let v0 = (blk.qs[j] & 0x0F) as i32 - 8;
            let v1 = (blk.qs[j] >> 4) as i32 - 8;
            y[j] = d * v0 as f32;
            y[j + QK / 2] = d * v1 as f32;
        }
    }
}

pub fn dequantize_row_q4_1(blocks: &[BlockQ4_1], output: &mut [f32]) {
    const QK: usize = 32;
    assert_eq!(output.len(), blocks.len() * QK);
    for (i, blk) in blocks.iter().enumerate() {
        let d = f16_to_f32(blk.d);
        let m = f16_to_f32(blk.m);
        let y = &mut output[i * QK..][..QK];
        for j in 0..QK / 2 {
            let v0 = (blk.qs[j] & 0x0F) as f32;
            let v1 = (blk.qs[j] >> 4) as f32;
            y[j] = d * v0 + m;
            y[j + QK / 2] = d * v1 + m;
        }
    }
}

pub fn dequantize_row_q5_0(blocks: &[BlockQ5_0], output: &mut [f32]) {
    const QK: usize = 32;
    assert_eq!(output.len(), blocks.len() * QK);
    for (i, blk) in blocks.iter().enumerate() {
        let d = f16_to_f32(blk.d);
        let qh = u32::from_le_bytes(blk.qh);
        let y = &mut output[i * QK..][..QK];
        for j in 0..QK / 2 {
            let xh_0 = ((qh >> j) & 1) as i32;
            let xh_1 = ((qh >> (j + 16)) & 1) as i32;
            let v0 = ((blk.qs[j] & 0x0F) as i32 | (xh_0 << 4)) - 16;
            let v1 = ((blk.qs[j] >> 4) as i32 | (xh_1 << 4)) - 16;
            y[j] = d * v0 as f32;
            y[j + QK / 2] = d * v1 as f32;
        }
    }
}

pub fn dequantize_row_q5_1(blocks: &[BlockQ5_1], output: &mut [f32]) {
    const QK: usize = 32;
    assert_eq!(output.len(), blocks.len() * QK);
    for (i, blk) in blocks.iter().enumerate() {
        let d = f16_to_f32(blk.d);
        let m = f16_to_f32(blk.m);
        let qh = u32::from_le_bytes(blk.qh);
        let y = &mut output[i * QK..][..QK];
        for j in 0..QK / 2 {
            let xh_0 = (qh >> j) & 1;
            let xh_1 = (qh >> (j + 16)) & 1;
            let v0 = (blk.qs[j] & 0x0F) as u32 | (xh_0 << 4);
            let v1 = (blk.qs[j] >> 4) as u32 | (xh_1 << 4);
            y[j] = d * v0 as f32 + m;
            y[j + QK / 2] = d * v1 as f32 + m;
        }
    }
}

pub fn dequantize_row_q8_0(blocks: &[BlockQ8_0], output: &mut [f32]) {
    const QK: usize = 32;
    assert_eq!(output.len(), blocks.len() * QK);
    for (i, blk) in blocks.iter().enumerate() {
        let d = f16_to_f32(blk.d);
        let y = &mut output[i * QK..][..QK];
        for j in 0..QK {
            y[j] = d * blk.qs[j] as f32;
        }
    }
}

pub fn dequantize_row_q1_0(data: &[u8], output: &mut [f32], num_elements: usize) {
    const QK: usize = 128;
    assert_eq!(num_elements % QK, 0);
    let nb = num_elements / QK;
    assert!(data.len() >= nb * BLOCK_Q1_0_SIZE);
    for i in 0..nb {
        let base = i * BLOCK_Q1_0_SIZE;
        let d = f16_to_f32(u16::from_le_bytes([data[base], data[base + 1]]));
        let qs = &data[base + 2..base + 18];
        let y = &mut output[i * QK..][..QK];
        for j in 0..QK {
            let byte_idx = j / 8;
            let bit_idx = j % 8;
            let bit = (qs[byte_idx] >> bit_idx) & 1;
            y[j] = if bit == 0 { -d } else { d };
        }
    }
}

// -- K-quants (QK_K = 256) --------------------------------------------------

/// Pure element mapping of the ggml Q2_K dequant loop
/// (ggml-quants.c dequantize_row_q2_K): block element (half, pass, sub, l)
/// writes output slot `y`, reads qs byte `qs` shifted by `shift` bit-pairs,
/// under scale byte `scale`. Extracted so Kani/Verus pin the PLANE
/// STRUCTURE itself — the pre-398f2a0 linear j/4 extraction was a silent
/// per-element permutation that no bounds-only proof can catch.
#[inline(always)]
fn q2_k_elem_map(half: usize, pass: usize, sub: usize, l: usize) -> (usize, usize, u32, usize) {
    (
        ((half * 4 + pass) * 2 + sub) * 16 + l, // y
        half * 32 + sub * 16 + l,               // qs byte
        (pass * 2) as u32,                      // bit-pair shift within the byte
        half * 8 + pass * 2 + sub,              // scale byte
    )
}

pub fn dequantize_row_q2_k(blocks: &[BlockQ2K], output: &mut [f32]) {
    const QK: usize = 256;
    assert_eq!(output.len(), blocks.len() * QK);
    for (i, blk) in blocks.iter().enumerate() {
        let d = f16_to_f32(blk.d);
        let min = f16_to_f32(blk.dmin);
        let y = &mut output[i * QK..][..QK];
        // ggml layout (ggml-quants.c dequantize_row_q2_K): per 128-element
        // half, four shift passes over the same 32 qs bytes; scales are
        // consumed 2 per pass (8 per half). The OLD sequential j/4 extraction
        // was a silent per-element permutation (found by the ggml-dot
        // crossval, 2026-12-09e).
        for half in 0..2 {
            for pass in 0..4 {
                for sub in 0..2 {
                    let sc = blk.scales[q2_k_elem_map(half, pass, sub, 0).3];
                    let dl = d * (sc & 0xF) as f32;
                    let ml = min * (sc >> 4) as f32;
                    for l in 0..16 {
                        let (yi, qs_idx, shift, _) = q2_k_elem_map(half, pass, sub, l);
                        y[yi] = dl * ((blk.qs[qs_idx] >> shift) & 3) as f32 - ml;
                    }
                }
            }
        }
    }
}

/// Pure element mapping of the ggml Q3_K dequant loop
/// (ggml-quants.c dequantize_row_q3_K): element (half, pass, sub, l) writes
/// output slot `y`, reads qs byte `qs` shifted by `shift` bit-pairs, reads
/// hmask byte `hmask_byte` at bit `hmask_bit`, under unpacked scale slot
/// `scale`. The hmask bytes are SHARED by both halves (bit = half*4+pass);
/// qs/y/shift/scale follow the same plane structure as Q2_K. Extracted so
/// Kani/Verus pin the mapping + hmask indexing the pre-398f2a0 code got
/// wrong (sequential j%8 bits).
#[inline(always)]
fn q3_k_elem_map(
    half: usize,
    pass: usize,
    sub: usize,
    l: usize,
) -> (usize, usize, u32, usize, usize, usize) {
    (
        ((half * 4 + pass) * 2 + sub) * 16 + l, // y
        half * 32 + sub * 16 + l,               // qs byte
        (pass * 2) as u32,                      // bit-pair shift
        sub * 16 + l,                           // hmask byte (no half offset)
        half * 4 + pass,                        // hmask bit within the byte
        half * 8 + pass * 2 + sub,              // scale slot (of the 16 unpacked)
    )
}

/// The ggml Q3_K scale unpack (ggml-quants.c dequantize_row_q3_K): 16
/// six-bit scales packed into 12 bytes via the aux u32 shuffle, then read
/// back as i8 on [-32, 31] after the -32 offset. Replaces the INVENTED
/// nibble/correction unpack that lived here before the 398f2a0 fix; pure
/// so Kani/Verus pin the exact bit shuffle.
#[inline(always)]
fn q3_k_unpack_scales(scales: &[u8; 12]) -> [i8; 16] {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    let mut aux = [0u32; 4];
    aux[0] = u32::from_le_bytes(scales[0..4].try_into().unwrap());
    aux[1] = u32::from_le_bytes(scales[4..8].try_into().unwrap());
    aux[2] = u32::from_le_bytes(scales[8..12].try_into().unwrap());
    let tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
    aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
    aux[0] = (aux[0] & KMASK2) | ((tmp & KMASK1) << 4);
    aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
    bytemuck_aux_to_scales(&aux)
}

pub fn dequantize_row_q3_k(blocks: &[BlockQ3K], output: &mut [f32]) {
    const QK: usize = 256;
    assert_eq!(output.len(), blocks.len() * QK);
    // ggml layout (ggml-quants.c dequantize_row_q3_K): 16 six-bit scales
    // unpacked via the aux u32 shuffle, qs read as four shift passes per
    // 128-element half with the hmask bit advancing per pass (m <<= 1 across
    // the WHOLE block — hmask bytes are shared by both halves, bits 0-3 for
    // the first, 4-7 for the second). The old sequential j/4 extraction +
    // invented nibble/correction scale unpack was a silent permutation
    // (found by the ggml-dot crossval, 2026-12-09e).
    for (i, blk) in blocks.iter().enumerate() {
        let d = f16_to_f32(blk.d);
        let y = &mut output[i * QK..][..QK];

        let scales: [i8; 16] = q3_k_unpack_scales(&blk.scales);

        for half in 0..2 {
            for pass in 0..4 {
                for sub in 0..2 {
                    let sc = scales[q3_k_elem_map(half, pass, sub, 0).5] as i32;
                    let dl = d * (sc - 32) as f32;
                    for l in 0..16 {
                        let (yi, qs_idx, shift, hm_idx, hm_bit, _) =
                            q3_k_elem_map(half, pass, sub, l);
                        let qv = (blk.qs[qs_idx] >> shift) & 3;
                        let qv = qv as i32
                            - if blk.hmask[hm_idx] & (1u8 << hm_bit) != 0 {
                                0
                            } else {
                                4
                            };
                        y[yi] = dl * qv as f32;
                    }
                }
            }
        }
    }
}

fn bytemuck_aux_to_scales(aux: &[u32; 4]) -> [i8; 16] {
    let mut out = [0i8; 16];
    for w in 0..4 {
        let bytes = aux[w].to_le_bytes();
        for b in 0..4 {
            out[w * 4 + b] = bytes[b] as i8;
        }
    }
    out
}

pub fn dequantize_row_q4_k(blocks: &[BlockQ4K], output: &mut [f32]) {
    const QK: usize = 256;
    assert_eq!(output.len(), blocks.len() * QK);
    for (i, blk) in blocks.iter().enumerate() {
        let d = f16_to_f32(blk.d);
        let dmin = f16_to_f32(blk.dmin);
        let y = &mut output[i * QK..][..QK];
        let q = &blk.qs;
        let mut is = 0usize;
        let mut q_offset = 0usize;
        let mut y_offset = 0usize;
        for _j in 0..QK / 64 {
            let (sc0, m0) = get_scale_min_k4(is, &blk.scales);
            let d1 = d * sc0 as f32;
            let m1 = dmin * m0 as f32;
            let (sc1, m1v) = get_scale_min_k4(is + 1, &blk.scales);
            let d2 = d * sc1 as f32;
            let m2 = dmin * m1v as f32;
            for l in 0..32 {
                y[y_offset + l] = d1 * (q[q_offset + l] & 0xF) as f32 - m1;
            }
            for l in 0..32 {
                y[y_offset + 32 + l] = d2 * (q[q_offset + l] >> 4) as f32 - m2;
            }
            q_offset += 32;
            y_offset += 64;
            is += 2;
        }
    }
}

pub fn dequantize_row_q5_k(blocks: &[BlockQ5K], output: &mut [f32]) {
    // C-faithful port of llama.cpp dequantize_row_q5_K (ggml-quants.c:1741):
    // the 5th bit of element l of each 64-group is bit (2j) / (2j+1) of
    // qh[l] -- u1/u2 masks shifting left by 2 per group, NO qh offset. (The
    // previous translation advanced qh_offset by 32 when is==4 and read
    // qh[32..64] on a 32-byte array -- a real OOB found by Kani, 2026-11-05.)
    const QK: usize = 256;
    assert_eq!(output.len(), blocks.len() * QK);
    for (i, blk) in blocks.iter().enumerate() {
        let d = f16_to_f32(blk.d);
        let dmin = f16_to_f32(blk.dmin);
        let y = &mut output[i * QK..][..QK];
        let ql = &blk.qs;
        let qh = &blk.qh;
        let mut is = 0usize;
        let mut ql_offset = 0usize;
        let mut y_offset = 0usize;
        let mut u1: u8 = 1;
        let mut u2: u8 = 2;
        for _j in 0..QK / 64 {
            let (sc0, m0) = get_scale_min_k4(is, &blk.scales);
            let d1 = d * sc0 as f32;
            let m1 = dmin * m0 as f32;
            let (sc1, m1v) = get_scale_min_k4(is + 1, &blk.scales);
            let d2 = d * sc1 as f32;
            let m2 = dmin * m1v as f32;
            for l in 0..32 {
                let h = if qh[l] & u1 != 0 { 16.0f32 } else { 0.0 };
                y[y_offset + l] = d1 * ((ql[ql_offset + l] & 0xF) as f32 + h) - m1;
            }
            for l in 0..32 {
                let h = if qh[l] & u2 != 0 { 16.0f32 } else { 0.0 };
                y[y_offset + 32 + l] = d2 * ((ql[ql_offset + l] >> 4) as f32 + h) - m2;
            }
            ql_offset += 32;
            y_offset += 64;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

pub fn dequantize_row_q6_k(blocks: &[BlockQ6K], output: &mut [f32]) {
    const QK: usize = 256;
    assert_eq!(output.len(), blocks.len() * QK);
    for (i, blk) in blocks.iter().enumerate() {
        let d = f16_to_f32(blk.d);
        let y = &mut output[i * QK..][..QK];
        let ql = &blk.ql;
        let qh = &blk.qh;
        let sc = &blk.scales;

        let mut ql_off = 0usize;
        let mut qh_off = 0usize;
        let mut sc_off = 0usize;
        let mut y_off = 0usize;

        for _n in 0..QK / 128 {
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[ql_off + l] & 0xF) | ((qh[qh_off + l] & 3) << 4)) as i32 - 32;
                let q2 =
                    ((ql[ql_off + 32 + l] & 0xF) | (((qh[qh_off + l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 =
                    ((ql[ql_off + 32 + l] >> 4) | (((qh[qh_off + l] >> 6) & 3) << 4)) as i32 - 32;
                y[y_off + l] = d * sc[sc_off + is] as f32 * q1 as f32;
                y[y_off + 32 + l] = d * sc[sc_off + is + 2] as f32 * q2 as f32;
                y[y_off + 64 + l] = d * sc[sc_off + is + 4] as f32 * q3 as f32;
                y[y_off + 96 + l] = d * sc[sc_off + is + 6] as f32 * q4 as f32;
            }
            y_off += 128;
            ql_off += 64;
            qh_off += 32;
            sc_off += 8;
        }
    }
}

// -- Ternary quants ---------------------------------------------------------

pub fn dequantize_row_tq2_0(blocks: &[BlockTQ2_0], output: &mut [f32]) {
    const QK: usize = 256;
    assert_eq!(output.len(), blocks.len() * QK);
    for (i, blk) in blocks.iter().enumerate() {
        let d = f16_to_f32(blk.d);
        let y = &mut output[i * QK..][..QK];
        // ggml geometry (dequantize_row_tq2_0, ggml-quants.c): byte m of
        // each 32-byte group holds elements group_base + l*32 + m at
        // bit-pair l -- STRIDE, not 4-consecutive-per-byte (the old
        // consecutive mapping was a translation bug found by the C-vector
        // oracle 2026-12-10, wave-1 step 3).
        let mut idx = 0usize;
        let mut j = 0;
        while j < 64 {
            for l in 0..4 {
                for m in 0..32 {
                    let trit = ((blk.qs[j + m] >> (l * 2)) & 3) as i32 - 1;
                    y[idx] = trit as f32 * d;
                    idx += 1;
                }
            }
            j += 32;
        }
    }
}

pub fn dequantize_row_tq1_0(blocks: &[BlockTQ1_0], output: &mut [f32]) {
    const QK: usize = 256;
    assert_eq!(output.len(), blocks.len() * QK);
    const POW3: [u8; 6] = [1, 3, 9, 27, 81, 243];
    for (i, blk) in blocks.iter().enumerate() {
        let d = f16_to_f32(blk.d);
        let y = &mut output[i * QK..][..QK];
        // ggml decode (dequantize_row_tq1_0, ggml-quants.c): 5 trits per
        // qs byte via the fixed-point cascade xi = ((byte * 3^l mod 256)
        // * 3) >> 8 (encoder: byte = ceil(q*256/243), most-significant
        // trit first) -- NOT a raw %3//3 base-3 decomposition (the old
        // decode was a translation bug found by the C-vector oracle
        // 2026-12-10). Geometry: qs byte m covers elements l*32+m (first
        // 32-byte group) then 160+l*16+m (16-byte group); qh byte m
        // covers 240+l*4+m.
        let mut idx = 0usize;
        let mut j = 0;
        while j < 32 {
            for l in 0..5 {
                for m in 0..32 {
                    let q = blk.qs[j + m].wrapping_mul(POW3[l]);
                    let xi = ((q as u16 * 3) >> 8) as i32;
                    y[idx] = (xi - 1) as f32 * d;
                    idx += 1;
                }
            }
            j += 32;
        }
        while j < 48 {
            for l in 0..5 {
                for m in 0..16 {
                    let q = blk.qs[j + m].wrapping_mul(POW3[l]);
                    let xi = ((q as u16 * 3) >> 8) as i32;
                    y[idx] = (xi - 1) as f32 * d;
                    idx += 1;
                }
            }
            j += 16;
        }
        for l in 0..4 {
            for m in 0..4 {
                let q = blk.qh[m].wrapping_mul(POW3[l]);
                let xi = ((q as u16 * 3) >> 8) as i32;
                y[idx] = (xi - 1) as f32 * d;
                idx += 1;
            }
        }
    }
}

// -- Micro-FP quants --------------------------------------------------------

pub fn dequantize_row_mxfp4(blocks: &[BlockMxfp4], output: &mut [f32]) {
    // C-faithful port of llama.cpp dequantize_row_mxfp4: split nibble layout
    // (byte j: lo nibble = element j, hi nibble = element j + QK/2) and the
    // half-scale E8M0 decode (kvalues are 2x E2M1, so kvalue * half = value).
    const QK: usize = 32;
    assert_eq!(output.len(), blocks.len() * QK);
    for (i, blk) in blocks.iter().enumerate() {
        let d = e8m0_to_f32_half(blk.e);
        let y = &mut output[i * QK..][..QK];
        for j in 0..QK / 2 {
            let x0 = KVALUES_MXFP4[(blk.qs[j] & 0x0F) as usize] as f32;
            let x1 = KVALUES_MXFP4[(blk.qs[j] >> 4) as usize] as f32;
            y[j] = x0 * d;
            y[j + QK / 2] = x1 * d;
        }
    }
}

pub fn dequantize_row_nvfp4(blocks: &[BlockNvfp4], output: &mut [f32]) {
    // C-faithful port of llama.cpp dequantize_row_nvfp4: per-16-element
    // sub-blocks with UE4M3 scales (half-convention decode, kvalues are 2x
    // E2M1) and split nibble layout within each sub-block (byte j of the
    // sub-block: lo nibble = element j, hi nibble = element j + 8).
    const QK: usize = 64;
    const SUB: usize = 16;
    assert_eq!(output.len(), blocks.len() * QK);
    for (i, blk) in blocks.iter().enumerate() {
        let y = &mut output[i * QK..][..QK];
        for sub in 0..QK / SUB {
            let d = ue4m3_to_f32(blk.d[sub]);
            let yb = &mut y[sub * SUB..][..SUB];
            for j in 0..SUB / 2 {
                let byte = blk.qs[sub * (SUB / 2) + j];
                let v0 = KVALUES_MXFP4[(byte & 0x0F) as usize] as f32;
                let v1 = KVALUES_MXFP4[(byte >> 4) as usize] as f32;
                yb[j] = v0 * d;
                yb[j + SUB / 2] = v1 * d;
            }
        }
    }
}

// -- IQ quants --------------------------------------------------------------

pub fn dequantize_row_iq2_xxs(blocks: &[BlockIQ2XXS], output: &mut [f32]) {
    use super::iq_tables::*;
    const QK: usize = 256;
    assert_eq!(output.len(), blocks.len() * QK);
    for (i, blk) in blocks.iter().enumerate() {
        let d = f16_to_f32(blk.d);
        let y = &mut output[i * QK..][..QK];
        let q2 = &blk.qs;
        let mut y_idx = 0usize;
        for ib32 in 0..QK / 32 {
            let aux32_0 = q2[ib32 * 4] as u32 | ((q2[ib32 * 4 + 1] as u32) << 16);
            let aux32_1 = q2[ib32 * 4 + 2] as u32 | ((q2[ib32 * 4 + 3] as u32) << 16);
            // 2026-12-10j fix: the grid-index bytes are the FOUR LE BYTES OF
            // aux32_0 (the C `memcpy(aux32, q2 + 4*ib32, 8)` convention, same
            // as ggml_vec_dot_iq2_xxs_q8_K_generic): the first two u16s. The
            // old form took the low bytes of u16s 0 and 2 -- a silent
            // mis-index (plausible-value corruption) that survived because no
            // C dequant vector gated this format; the tiled-unpack identities
            // caught it.
            let aux8 = [
                (aux32_0 & 0xFF) as u8,
                ((aux32_0 >> 8) & 0xFF) as u8,
                ((aux32_0 >> 16) & 0xFF) as u8,
                ((aux32_0 >> 24) & 0xFF) as u8,
            ];
            let db = d * (0.5 + (aux32_1 >> 28) as f32) * 0.25;
            for l in 0..4 {
                let grid = IQ2XXS_GRID[aux8[l] as usize].to_le_bytes();
                let sign_bits = KSIGNS_IQ2XS[((aux32_1 >> (7 * l as u32)) & 127) as usize];
                for j in 0..8 {
                    let sign: f32 = if sign_bits & KMASK_IQ2XS[j] != 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    y[y_idx] = db * grid[j] as f32 * sign;
                    y_idx += 1;
                }
            }
        }
    }
}

pub fn dequantize_row_iq2_xs(blocks: &[BlockIQ2XS], output: &mut [f32]) {
    use super::iq_tables::*;
    const QK: usize = 256;
    assert_eq!(output.len(), blocks.len() * QK);
    for (i, blk) in blocks.iter().enumerate() {
        let d = f16_to_f32(blk.d);
        let y = &mut output[i * QK..][..QK];
        let q2 = &blk.qs;
        let sc = &blk.scales;
        let mut y_idx = 0usize;
        for ib32 in 0..QK / 32 {
            let ls_lo = (sc[ib32] & 0xF) as f32;
            let ls_hi = (sc[ib32] >> 4) as f32;
            let db1 = d * (0.5 + ls_lo) * 0.25;
            let db2 = d * (0.5 + ls_hi) * 0.25;
            for l in 0..2 {
                let grid = IQ2XS_GRID[(q2[ib32 * 4 + l] & 511) as usize].to_le_bytes();
                let sign_bits = KSIGNS_IQ2XS[(q2[ib32 * 4 + l] >> 9) as usize];
                for j in 0..8 {
                    let sign: f32 = if sign_bits & KMASK_IQ2XS[j] != 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    y[y_idx] = db1 * grid[j] as f32 * sign;
                    y_idx += 1;
                }
            }
            for l in 2..4 {
                let grid = IQ2XS_GRID[(q2[ib32 * 4 + l] & 511) as usize].to_le_bytes();
                let sign_bits = KSIGNS_IQ2XS[(q2[ib32 * 4 + l] >> 9) as usize];
                for j in 0..8 {
                    let sign: f32 = if sign_bits & KMASK_IQ2XS[j] != 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    y[y_idx] = db2 * grid[j] as f32 * sign;
                    y_idx += 1;
                }
            }
        }
    }
}

pub fn dequantize_row_iq2_s(blocks: &[BlockIQ2S], output: &mut [f32]) {
    use super::iq_tables::*;
    const QK: usize = 256;
    assert_eq!(output.len(), blocks.len() * QK);
    for (i, blk) in blocks.iter().enumerate() {
        let d = f16_to_f32(blk.d);
        let y = &mut output[i * QK..][..QK];
        let qs = &blk.qs;
        let qh = &blk.qh;
        let signs = &qs[QK / 8..];
        let mut y_idx = 0usize;
        let mut qs_idx = 0usize;
        let mut signs_idx = 0usize;
        for ib32 in 0..QK / 32 {
            let db1 = d * (0.5 + (blk.scales[ib32] & 0xF) as f32) * 0.25;
            let db2 = d * (0.5 + (blk.scales[ib32] >> 4) as f32) * 0.25;
            for l in 0..2usize {
                let grid_idx =
                    qs[qs_idx + l] as usize | ((qh[ib32] as usize) << (8 - 2 * l) & 0x300);
                let grid = IQ2S_GRID[grid_idx].to_le_bytes();
                for j in 0..8 {
                    let sign: f32 = if signs[signs_idx + l] & KMASK_IQ2XS[j] != 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    y[y_idx] = db1 * grid[j] as f32 * sign;
                    y_idx += 1;
                }
            }
            for l in 2..4usize {
                let grid_idx =
                    qs[qs_idx + l] as usize | ((qh[ib32] as usize) << (8 - 2 * l) & 0x300);
                let grid = IQ2S_GRID[grid_idx].to_le_bytes();
                for j in 0..8 {
                    let sign: f32 = if signs[signs_idx + l] & KMASK_IQ2XS[j] != 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    y[y_idx] = db2 * grid[j] as f32 * sign;
                    y_idx += 1;
                }
            }
            qs_idx += 4;
            signs_idx += 4;
        }
    }
}

pub fn dequantize_row_iq3_xxs(blocks: &[BlockIQ3XXS], output: &mut [f32]) {
    use super::iq_tables::*;
    const QK: usize = 256;
    assert_eq!(output.len(), blocks.len() * QK);
    for (i, blk) in blocks.iter().enumerate() {
        let d = f16_to_f32(blk.d);
        let y = &mut output[i * QK..][..QK];
        let q3 = &blk.qs[..QK / 4];
        let gas = &blk.qs[QK / 4..];
        let mut y_idx = 0usize;
        let mut q3_idx = 0usize;
        let mut gas_idx = 0usize;
        for _ib32 in 0..QK / 32 {
            let aux32 = u32::from_le_bytes([
                gas[gas_idx],
                gas[gas_idx + 1],
                gas[gas_idx + 2],
                gas[gas_idx + 3],
            ]);
            gas_idx += 4;
            let db = d * (0.5 + (aux32 >> 28) as f32) * 0.5;
            for l in 0..4 {
                let grid1 = IQ3XXS_GRID[q3[q3_idx + 2 * l] as usize].to_le_bytes();
                let grid2 = IQ3XXS_GRID[q3[q3_idx + 2 * l + 1] as usize].to_le_bytes();
                let sign_bits = KSIGNS_IQ2XS[((aux32 >> (7 * l as u32)) & 127) as usize];
                for j in 0..4 {
                    let sign1: f32 = if sign_bits & KMASK_IQ2XS[j] != 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    y[y_idx] = db * grid1[j] as f32 * sign1;
                    y_idx += 1;
                }
                for j in 0..4 {
                    let sign2: f32 = if sign_bits & KMASK_IQ2XS[j + 4] != 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    y[y_idx] = db * grid2[j] as f32 * sign2;
                    y_idx += 1;
                }
            }
            q3_idx += 8;
        }
    }
}

pub fn dequantize_row_iq3_s(blocks: &[BlockIQ3S], output: &mut [f32]) {
    use super::iq_tables::*;
    const QK: usize = 256;
    assert_eq!(output.len(), blocks.len() * QK);
    for (i, blk) in blocks.iter().enumerate() {
        let d = f16_to_f32(blk.d);
        let y = &mut output[i * QK..][..QK];
        let qs = &blk.qs;
        let qh = &blk.qh;
        let signs = &blk.signs;
        let mut y_idx = 0usize;
        let mut qs_idx = 0usize;
        let mut signs_idx = 0usize;
        for ib32 in (0..QK / 32).step_by(2) {
            let db1 = d * (1 + 2 * (blk.scales[ib32 / 2] & 0xF)) as f32;
            let db2 = d * (1 + 2 * (blk.scales[ib32 / 2] >> 4)) as f32;
            for l in 0..4 {
                let idx1 = qs[qs_idx + 2 * l] as usize | ((qh[ib32] as usize) << (8 - 2 * l) & 256);
                let idx2 =
                    qs[qs_idx + 2 * l + 1] as usize | ((qh[ib32] as usize) << (7 - 2 * l) & 256);
                let grid1 = IQ3S_GRID[idx1].to_le_bytes();
                let grid2 = IQ3S_GRID[idx2].to_le_bytes();
                for j in 0..4 {
                    let sign1: f32 = if signs[signs_idx + l] & KMASK_IQ2XS[j] != 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    y[y_idx] = db1 * grid1[j] as f32 * sign1;
                    y_idx += 1;
                }
                for j in 0..4 {
                    let sign2: f32 = if signs[signs_idx + l] & KMASK_IQ2XS[j + 4] != 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    // 2026-12-10j fix: ALL 32 elements of the first 32-group
                    // share db1 (the C dequantize_row_iq3_s / the generic
                    // vec_dot's `bsum += sumi * ls1`): the old form crossed in
                    // db2 on the j+4 lanes of each pair -- a silent scale
                    // mispair on 16 of every 64 elements, un-gated before the
                    // IQ-0 C-vector consumers.
                    y[y_idx] = db1 * grid2[j] as f32 * sign2;
                    y_idx += 1;
                }
            }
            qs_idx += 8;
            signs_idx += 4;
            for l in 0..4 {
                let idx1 =
                    qs[qs_idx + 2 * l] as usize | ((qh[ib32 + 1] as usize) << (8 - 2 * l) & 256);
                let idx2 = qs[qs_idx + 2 * l + 1] as usize
                    | ((qh[ib32 + 1] as usize) << (7 - 2 * l) & 256);
                let grid1 = IQ3S_GRID[idx1].to_le_bytes();
                let grid2 = IQ3S_GRID[idx2].to_le_bytes();
                for j in 0..4 {
                    let sign1: f32 = if signs[signs_idx + l] & KMASK_IQ2XS[j] != 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    y[y_idx] = db2 * grid1[j] as f32 * sign1;
                    y_idx += 1;
                }
                for j in 0..4 {
                    let sign2: f32 = if signs[signs_idx + l] & KMASK_IQ2XS[j + 4] != 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    y[y_idx] = db2 * grid2[j] as f32 * sign2;
                    y_idx += 1;
                }
            }
            qs_idx += 8;
            signs_idx += 4;
        }
    }
}

pub fn dequantize_row_iq1_s(blocks: &[BlockIQ1S], output: &mut [f32]) {
    use super::iq_tables::*;
    const QK: usize = 256;
    assert_eq!(output.len(), blocks.len() * QK);
    for (i, blk) in blocks.iter().enumerate() {
        let d = f16_to_f32(blk.d);
        let y = &mut output[i * QK..][..QK];
        let qs = &blk.qs;
        let qh = &blk.qh;
        let mut y_idx = 0usize;
        let mut qs_idx = 0usize;
        for ib in 0..QK / 32 {
            let dl = d * (2 * ((qh[ib] >> 12) & 7) + 1) as f32;
            let delta = if qh[ib] & 0x8000 != 0 {
                -IQ1S_DELTA * dl
            } else {
                IQ1S_DELTA * dl
            };
            for l in 0..4 {
                let grid_idx =
                    qs[qs_idx + l] as usize | (((qh[ib] >> (3 * l as u16)) & 7) as usize) << 8;
                let grid = IQ1S_GRID[grid_idx].to_le_bytes();
                for j in 0..8 {
                    y[y_idx] = dl * grid[j] as i8 as f32 + delta;
                    y_idx += 1;
                }
            }
            qs_idx += 4;
        }
    }
}

pub fn dequantize_row_iq1_m(blocks: &[BlockIQ1M], output: &mut [f32]) {
    use super::iq_tables::*;
    const QK: usize = 256;
    assert_eq!(output.len(), blocks.len() * QK);
    for (i, blk) in blocks.iter().enumerate() {
        let y = &mut output[i * QK..][..QK];
        let qs = &blk.qs;
        let qh = &blk.qh;
        let sc = &blk.scales;
        let sc16 = [
            sc[0] as u16 | ((sc[1] as u16) << 8),
            sc[2] as u16 | ((sc[3] as u16) << 8),
            sc[4] as u16 | ((sc[5] as u16) << 8),
            sc[6] as u16 | ((sc[7] as u16) << 8),
        ];
        let scale_bits = (sc16[0] >> 12)
            | ((sc16[1] >> 8) & 0x00F0)
            | ((sc16[2] >> 4) & 0x0F00)
            | (sc16[3] & 0xF000);
        let d = f16_to_f32(scale_bits);
        let mut y_idx = 0usize;
        let mut qs_idx = 0usize;
        let mut qh_idx = 0usize;
        for ib in 0..QK / 32 {
            let ls1 = (2 * ((sc16[ib / 2] >> (6 * (ib % 2))) & 0x7) + 1) as f32;
            let ls2 = (2 * ((sc16[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1) as f32;
            let delta = [
                if qh[qh_idx] & 0x08 != 0 {
                    -IQ1M_DELTA
                } else {
                    IQ1M_DELTA
                },
                if qh[qh_idx] & 0x80 != 0 {
                    -IQ1M_DELTA
                } else {
                    IQ1M_DELTA
                },
                if qh[qh_idx + 1] & 0x08 != 0 {
                    -IQ1M_DELTA
                } else {
                    IQ1M_DELTA
                },
                if qh[qh_idx + 1] & 0x80 != 0 {
                    -IQ1M_DELTA
                } else {
                    IQ1M_DELTA
                },
            ];
            for l in 0..4usize {
                let grid_idx = qs[qs_idx + l] as usize
                    | (((qh[qh_idx + l / 2] as u16) << (8 - 4 * (l % 2) as u16)) & 0x700) as usize;
                let grid = IQ1S_GRID[grid_idx].to_le_bytes();
                let dl = d * if l < 2 { ls1 } else { ls2 };
                let dd = dl * delta[l];
                for j in 0..8 {
                    y[y_idx] = dl * grid[j] as i8 as f32 + dd;
                    y_idx += 1;
                }
            }
            qs_idx += 4;
            qh_idx += 2;
        }
    }
}

pub fn dequantize_row_iq4_xs(blocks: &[BlockIQ4XS], output: &mut [f32]) {
    use super::iq_tables::KVALUES_IQ4NL;
    const QK_K: usize = 256;
    assert_eq!(output.len(), blocks.len() * QK_K);
    for (blk_i, blk) in blocks.iter().enumerate() {
        let d = f16_to_f32(blk.d);
        let y = &mut output[blk_i * QK_K..][..QK_K];
        let qs = &blk.qs;
        let mut y_off = 0usize;
        let mut qs_off = 0usize;
        for ib in 0..QK_K / 32 {
            let ls = ((blk.scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) as i32
                | (((blk.scales_h >> (2 * ib)) & 3) as i32) << 4;
            let dl = d * (ls - 32) as f32;
            for j in 0..16 {
                y[y_off + j] = dl * KVALUES_IQ4NL[(qs[qs_off + j] & 0xF) as usize] as f32;
                y[y_off + j + 16] = dl * KVALUES_IQ4NL[(qs[qs_off + j] >> 4) as usize] as f32;
            }
            y_off += 32;
            qs_off += 16;
        }
    }
}

pub fn dequantize_row_iq4_nl(blocks: &[BlockIQ4NL], output: &mut [f32]) {
    use super::iq_tables::KVALUES_IQ4NL;
    const QK: usize = 32;
    assert_eq!(output.len(), blocks.len() * QK);
    for (i, blk) in blocks.iter().enumerate() {
        let d = f16_to_f32(blk.d);
        let y = &mut output[i * QK..][..QK];
        for j in 0..QK / 2 {
            y[j] = d * KVALUES_IQ4NL[(blk.qs[j] & 0xF) as usize] as f32;
            y[j + QK / 2] = d * KVALUES_IQ4NL[(blk.qs[j] >> 4) as usize] as f32;
        }
    }
}

// -- Raw-byte interface for type-erased dispatch ----------------------------

pub fn dequantize_row(
    data: &[u8],
    output: &mut [f32],
    ggml_type: super::GgmlType,
    num_elements: usize,
) {
    use super::GgmlType::*;
    match ggml_type {
        F32 => {
            assert!(data.len() >= num_elements * 4);
            for i in 0..num_elements {
                let bytes = [
                    data[i * 4],
                    data[i * 4 + 1],
                    data[i * 4 + 2],
                    data[i * 4 + 3],
                ];
                output[i] = f32::from_le_bytes(bytes);
            }
        }
        F16 => {
            assert!(data.len() >= num_elements * 2);
            for i in 0..num_elements {
                let bits = u16::from_le_bytes([data[i * 2], data[i * 2 + 1]]);
                output[i] = f16_to_f32(bits);
            }
        }
        BF16 => {
            assert!(data.len() >= num_elements * 2);
            for i in 0..num_elements {
                let bits = u16::from_le_bytes([data[i * 2], data[i * 2 + 1]]);
                output[i] = bf16_to_f32(bits);
            }
        }
        Q4_0 => {
            let blocks = cast_blocks_aligned::<BlockQ4_0>(data, num_elements, 32);
            dequantize_row_q4_0(blocks, output);
        }
        Q4_1 => {
            let blocks = cast_blocks_aligned::<BlockQ4_1>(data, num_elements, 32);
            dequantize_row_q4_1(blocks, output);
        }
        Q5_0 => {
            let blocks = cast_blocks_aligned::<BlockQ5_0>(data, num_elements, 32);
            dequantize_row_q5_0(blocks, output);
        }
        Q5_1 => {
            let blocks = cast_blocks_aligned::<BlockQ5_1>(data, num_elements, 32);
            dequantize_row_q5_1(blocks, output);
        }
        Q8_0 => {
            let blocks = cast_blocks_aligned::<BlockQ8_0>(data, num_elements, 32);
            dequantize_row_q8_0(blocks, output);
        }
        Q2K => {
            let blocks = cast_blocks_aligned::<BlockQ2K>(data, num_elements, 256);
            dequantize_row_q2_k(blocks, output);
        }
        Q3K => {
            let blocks = cast_blocks_aligned::<BlockQ3K>(data, num_elements, 256);
            dequantize_row_q3_k(blocks, output);
        }
        Q4K => {
            let blocks = cast_blocks_aligned::<BlockQ4K>(data, num_elements, 256);
            dequantize_row_q4_k(blocks, output);
        }
        Q5K => {
            let blocks = cast_blocks_aligned::<BlockQ5K>(data, num_elements, 256);
            dequantize_row_q5_k(blocks, output);
        }
        Q6K => {
            let blocks = cast_blocks_aligned::<BlockQ6K>(data, num_elements, 256);
            dequantize_row_q6_k(blocks, output);
        }
        TQ1_0 => {
            let blocks = cast_blocks_aligned::<BlockTQ1_0>(data, num_elements, 256);
            dequantize_row_tq1_0(blocks, output);
        }
        TQ2_0 => {
            let blocks = cast_blocks_aligned::<BlockTQ2_0>(data, num_elements, 256);
            dequantize_row_tq2_0(blocks, output);
        }
        Q1_0 => {
            dequantize_row_q1_0(data, output, num_elements);
        }
        Q2_0 => {
            let blocks = cast_blocks_aligned::<BlockQ2_0>(data, num_elements, 64);
            dequantize_row_q2_0(blocks, output);
        }
        MXFP4 => {
            let blocks = cast_blocks_aligned::<BlockMxfp4>(data, num_elements, 32);
            dequantize_row_mxfp4(blocks, output);
        }
        NVFP4 => {
            let blocks = cast_blocks_aligned::<BlockNvfp4>(data, num_elements, 64);
            dequantize_row_nvfp4(blocks, output);
        }
        IQ4NL => {
            let blocks = cast_blocks_aligned::<BlockIQ4NL>(data, num_elements, 32);
            dequantize_row_iq4_nl(blocks, output);
        }
        IQ4XS => {
            let blocks = cast_blocks_aligned::<BlockIQ4XS>(data, num_elements, 256);
            dequantize_row_iq4_xs(blocks, output);
        }
        IQ2XXS => {
            let blocks = cast_blocks_aligned::<BlockIQ2XXS>(data, num_elements, 256);
            dequantize_row_iq2_xxs(blocks, output);
        }
        IQ2XS => {
            let blocks = cast_blocks_aligned::<BlockIQ2XS>(data, num_elements, 256);
            dequantize_row_iq2_xs(blocks, output);
        }
        IQ2S => {
            let blocks = cast_blocks_aligned::<BlockIQ2S>(data, num_elements, 256);
            dequantize_row_iq2_s(blocks, output);
        }
        IQ3XXS => {
            let blocks = cast_blocks_aligned::<BlockIQ3XXS>(data, num_elements, 256);
            dequantize_row_iq3_xxs(blocks, output);
        }
        IQ3S => {
            let blocks = cast_blocks_aligned::<BlockIQ3S>(data, num_elements, 256);
            dequantize_row_iq3_s(blocks, output);
        }
        IQ1S => {
            let blocks = cast_blocks_aligned::<BlockIQ1S>(data, num_elements, 256);
            dequantize_row_iq1_s(blocks, output);
        }
        IQ1M => {
            let blocks = cast_blocks_aligned::<BlockIQ1M>(data, num_elements, 256);
            dequantize_row_iq1_m(blocks, output);
        }
        // intermediate / non-quantized types + the tempura-internal bitnet
        // I2_S transport tag (never carries ggml block semantics)
        Q8_1 | Q8K | I8 | I16 | I32 | I64 | F64 | I2S => {
            unimplemented!("dequantize not applicable for {}", ggml_type.name())
        }
    }
}

fn cast_blocks_aligned<T: Copy>(data: &[u8], num_elements: usize, block_elems: usize) -> &[T] {
    let type_size = std::mem::size_of::<T>();
    let nb = num_elements / block_elems;
    assert_eq!(num_elements % block_elems, 0);
    assert!(data.len() >= nb * type_size);
    // SAFETY: every Block* type is #[repr(C)] with no padding (blocks.rs
    // assert_block_size! pins size_of::<Block>() == BLOCK_*_SIZE at compile
    // time, so a padding hole would fail the build), the assert above proves
    // nb * size_of::<T>() bytes are in bounds, and callers pass GGUF tensor
    // data or heap row buffers whose base pointers are at least
    // align_of::<T>()-aligned (GGUF tensors are >= 32-byte aligned; Vec/mmap
    // buffers are malloc/page-aligned). Every byte inside a block is covered
    // by the dequant loops' fixed-size field reads.
    unsafe { std::slice::from_raw_parts(data.as_ptr() as *const T, nb) }
}

/// Dequantize a raw byte buffer of ggml-quantized weights to f32.
///
/// `n_elements` must be divisible by the dtype's block size.
/// Panics on unsupported dtypes (F16, BF16, iX scalar types, Q8_1, Q8K).
pub fn dequantize_to_f32(dtype: super::GgmlType, bytes: &[u8], n_elements: usize) -> Vec<f32> {
    use super::blocks::*;
    use super::GgmlType;

    let mut out = vec![0.0f32; n_elements];
    match dtype {
        GgmlType::F32 => {
            assert_eq!(bytes.len(), n_elements * 4, "F32 byte length mismatch");
            let floats =
                unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f32, n_elements) };
            out.copy_from_slice(floats);
        }
        GgmlType::Q4_0 => {
            let blocks = cast_blocks_aligned::<BlockQ4_0>(bytes, n_elements, 32);
            dequantize_row_q4_0(blocks, &mut out);
        }
        GgmlType::Q4_1 => {
            let blocks = cast_blocks_aligned::<BlockQ4_1>(bytes, n_elements, 32);
            dequantize_row_q4_1(blocks, &mut out);
        }
        GgmlType::Q5_0 => {
            let blocks = cast_blocks_aligned::<BlockQ5_0>(bytes, n_elements, 32);
            dequantize_row_q5_0(blocks, &mut out);
        }
        GgmlType::Q5_1 => {
            let blocks = cast_blocks_aligned::<BlockQ5_1>(bytes, n_elements, 32);
            dequantize_row_q5_1(blocks, &mut out);
        }
        GgmlType::Q8_0 => {
            let blocks = cast_blocks_aligned::<BlockQ8_0>(bytes, n_elements, 32);
            dequantize_row_q8_0(blocks, &mut out);
        }
        GgmlType::Q2K => {
            let blocks = cast_blocks_aligned::<BlockQ2K>(bytes, n_elements, 256);
            dequantize_row_q2_k(blocks, &mut out);
        }
        GgmlType::Q3K => {
            let blocks = cast_blocks_aligned::<BlockQ3K>(bytes, n_elements, 256);
            dequantize_row_q3_k(blocks, &mut out);
        }
        GgmlType::Q4K => {
            let blocks = cast_blocks_aligned::<BlockQ4K>(bytes, n_elements, 256);
            dequantize_row_q4_k(blocks, &mut out);
        }
        GgmlType::Q5K => {
            let blocks = cast_blocks_aligned::<BlockQ5K>(bytes, n_elements, 256);
            dequantize_row_q5_k(blocks, &mut out);
        }
        GgmlType::Q6K => {
            let blocks = cast_blocks_aligned::<BlockQ6K>(bytes, n_elements, 256);
            dequantize_row_q6_k(blocks, &mut out);
        }
        GgmlType::TQ2_0 => {
            let blocks = cast_blocks_aligned::<BlockTQ2_0>(bytes, n_elements, 256);
            dequantize_row_tq2_0(blocks, &mut out);
        }
        GgmlType::TQ1_0 => {
            let blocks = cast_blocks_aligned::<BlockTQ1_0>(bytes, n_elements, 256);
            dequantize_row_tq1_0(blocks, &mut out);
        }
        GgmlType::IQ2XXS => {
            let blocks = cast_blocks_aligned::<BlockIQ2XXS>(bytes, n_elements, 256);
            dequantize_row_iq2_xxs(blocks, &mut out);
        }
        GgmlType::IQ2XS => {
            let blocks = cast_blocks_aligned::<BlockIQ2XS>(bytes, n_elements, 256);
            dequantize_row_iq2_xs(blocks, &mut out);
        }
        GgmlType::IQ2S => {
            let blocks = cast_blocks_aligned::<BlockIQ2S>(bytes, n_elements, 256);
            dequantize_row_iq2_s(blocks, &mut out);
        }
        GgmlType::IQ3XXS => {
            let blocks = cast_blocks_aligned::<BlockIQ3XXS>(bytes, n_elements, 256);
            dequantize_row_iq3_xxs(blocks, &mut out);
        }
        GgmlType::IQ3S => {
            let blocks = cast_blocks_aligned::<BlockIQ3S>(bytes, n_elements, 256);
            dequantize_row_iq3_s(blocks, &mut out);
        }
        GgmlType::MXFP4 => {
            let blocks = cast_blocks_aligned::<BlockMxfp4>(bytes, n_elements, 32);
            dequantize_row_mxfp4(blocks, &mut out);
        }
        GgmlType::Q2_0 => {
            // Upstream ggml Q2_0 (QK=64, 18 B/block, codes -1/0/+1/+2) --
            // the Bonsai 2 format; needed by the GPU f32-dequant upload.
            let blocks = cast_blocks_aligned::<BlockQ2_0>(bytes, n_elements, 64);
            dequantize_row_q2_0(blocks, &mut out);
        }
        GgmlType::NVFP4 => {
            let blocks = cast_blocks_aligned::<BlockNvfp4>(bytes, n_elements, 64);
            dequantize_row_nvfp4(blocks, &mut out);
        }
        GgmlType::IQ4NL => {
            // qwen4's PLE n-gram table (unsloth UD quants): rows are
            // gathered through the covering-block dequant
            let blocks = cast_blocks_aligned::<BlockIQ4NL>(bytes, n_elements, 32);
            dequantize_row_iq4_nl(blocks, &mut out);
        }
        GgmlType::IQ4XS => {
            let blocks = cast_blocks_aligned::<BlockIQ4XS>(bytes, n_elements, 256);
            dequantize_row_iq4_xs(blocks, &mut out);
        }
        GgmlType::IQ2S => {
            let blocks = cast_blocks_aligned::<BlockIQ2S>(bytes, n_elements, 256);
            dequantize_row_iq2_s(blocks, &mut out);
        }
        other => panic!("dequantize_to_f32: unsupported dtype {:?}", other),
    }
    out
}

// ----------------------------------------------------------------------------
// Displacement admission (wave-1 step 2): the dequant equivalence class
//
// The scalar dequantize_row_* set above is the ONLY dequant implementation
// on any shipping path -- the engine loaders, the model forward, the GPU
// upload bridges and the typed registries all call these fns, and ggml
// itself ships dequantize as a single scalar function per format (no
// dispatched SIMD dequant exists in libggml, unlike the quantize/vec_dot
// sides). Deterministic pure-f32 op order on both sides of the C vectors =>
// a SINGLE bit-exact class: a one-class row, no counterexample pinning
// needed (there is no second arm to diverge).

/// Reference-side marker: ggml's own scalar dequantize_row_* kernels
/// (ggml-quants.c), executed by tests-ggml/gen_test_vectors.c to produce the
/// C reference vectors. Not a Rust implementor -- the crossval vectors carry
/// its outputs.
pub struct GgmlRefDequant;

/// The scalar dequantize_row_* set behind [`dequantize_row`] /
/// [`dequantize_to_f32`], restricted to the formats with bit-exact C-vector
/// crossval evidence. Dispatching any other format through this type is
/// outside the admitted claim and panics (fail-closed).
pub struct ScalarDequantRegistry;

impl ScalarDequantRegistry {
    /// Formats with bit-exact C-vector crossval evidence (the
    /// `ggml_crossval_*_dequantize` tests above, fail-closed on any
    /// differing bit). IQ4_XS/IQ4_NL measured 256/256 bit-exact too
    /// (2026-12-09g) -- the pre-existing 1e-4/1e-5 tolerance gates were
    /// measuring zero and are now bit-exact gates. The ternary set
    /// (Q2_0/TQ2_0/TQ1_0) joined 2026-12-10, wave-1 step 3: 256/256 after
    /// the TQ2_0 stride-geometry + TQ1_0 fixed-point-cascade mapping
    /// fixes (the oracle vectors).
    pub const COVERED: [super::GgmlType; 16] = [
        super::GgmlType::Q4_0,
        super::GgmlType::Q4K,
        super::GgmlType::Q6K,
        super::GgmlType::Q5K,
        super::GgmlType::Q2K,
        super::GgmlType::Q3K,
        super::GgmlType::IQ4XS,
        super::GgmlType::IQ4NL,
        super::GgmlType::Q2_0,
        super::GgmlType::TQ2_0,
        super::GgmlType::TQ1_0,
        // Legacy scalar-only basic quants + micro-FP (wave-1 step 4,
        // 2026-12-10): all five measured 256/256 on their first oracle
        // exposure -- the kernels-side dequants never carried the loader's
        // 2026-11-28 legacy-nibble bug.
        super::GgmlType::Q4_1,
        super::GgmlType::Q5_0,
        super::GgmlType::Q5_1,
        super::GgmlType::MXFP4,
        super::GgmlType::NVFP4,
    ];

    pub fn dequantize_row(
        &self,
        data: &[u8],
        output: &mut [f32],
        ggml_type: super::GgmlType,
        num_elements: usize,
    ) {
        assert!(
            Self::COVERED.contains(&ggml_type),
            "ScalarDequantRegistry: {ggml_type:?} has no bit-exact crossval evidence \
             (covered: Q4_0/Q4_K/Q6_K/Q5_K/Q2_K/Q3_K/IQ4XS/IQ4NL/Q2_0/TQ2_0/TQ1_0/\
             Q4_1/Q5_0/Q5_1/MXFP4/NVFP4)"
        );
        dequantize_row(data, output, ggml_type, num_elements)
    }
}

impl crate::VerifiedEquivalent<GgmlRefDequant> for ScalarDequantRegistry {
    /// Bit-exact (measured 0 differing bits on every C-vector for every
    /// COVERED format -- scalar-only deterministic op order on both sides;
    /// the phase-0 Q2_K/Q3_K fixes were gated in at 256/256, and the
    /// ternary set at the 2026-12-10 mapping fixes). The 0.0 bound
    /// cites that external crossval evidence, NOT a numerical tolerance
    /// (the ScalarVecDotRegistry/ScalarQuantizeRegistry pattern). Scoped to
    /// COVERED; the un-listed formats (micro-FP, grid-indexed IQ*) have no
    /// dequant C-vectors and are outside this claim. PrismML Q1_0 is
    /// tempura-only (no upstream encoder) and stays oracle-less.
    fn max_relative_error() -> f64 {
        0.0
    }
    fn proof_name() -> &'static str {
        "crossval:ggml_crossval_q4_0_dequantize + crossval:ggml_crossval_q4k_dequantize + \
         crossval:ggml_crossval_q6k_dequantize + crossval:ggml_crossval_q5k_dequantize + \
         crossval:ggml_crossval_q2k_dequantize + crossval:ggml_crossval_q3k_dequantize + \
         crossval:ggml_crossval_iq4xs_dequantize + crossval:ggml_crossval_iq4nl_dequantize + \
         crossval:ggml_crossval_q2_0_dequantize + crossval:ggml_crossval_tq2_0_dequantize + \
         crossval:ggml_crossval_tq1_0_dequantize + crossval:ggml_crossval_q4_1_dequantize + \
         crossval:ggml_crossval_q5_0_dequantize + crossval:ggml_crossval_q5_1_dequantize + \
         crossval:ggml_crossval_mxfp4_dequantize + crossval:ggml_crossval_nvfp4_dequantize"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }
}

#[cfg(test)]
mod tests {
    use super::super::helpers::f32_to_f16;
    use super::*;

    #[test]
    fn dequant_q4_0_zero_block() {
        let blk = BlockQ4_0 {
            d: f32_to_f16(1.0),
            qs: [0x88; 16], // all nibbles = 8, so value = 8-8 = 0
        };
        let mut out = [0.0f32; 32];
        dequantize_row_q4_0(&[blk], &mut out);
        for &v in &out {
            assert_eq!(v, 0.0);
        }
    }

    #[test]
    fn dequant_q8_0_identity() {
        let mut blk = BlockQ8_0 {
            d: f32_to_f16(0.5),
            qs: [0i8; 32],
        };
        blk.qs[0] = 2;
        blk.qs[31] = -4;
        let mut out = [0.0f32; 32];
        dequantize_row_q8_0(&[blk], &mut out);
        assert!((out[0] - 1.0).abs() < 0.01);
        assert!((out[31] - (-2.0)).abs() < 0.01);
    }

    #[test]
    fn dequant_q4k_zero_block() {
        let blk = BlockQ4K {
            d: f32_to_f16(0.0),
            dmin: f32_to_f16(0.0),
            scales: [0; 12],
            qs: [0; 128],
        };
        let mut out = [1.0f32; 256];
        dequantize_row_q4_k(&[blk], &mut out);
        for &v in &out {
            assert_eq!(v, 0.0);
        }
    }

    #[test]
    fn dequant_q6k_zero_block() {
        let blk = BlockQ6K {
            ql: [0; 128],
            qh: [0; 64],
            scales: [0; 16],
            d: f32_to_f16(0.0),
        };
        let mut out = [1.0f32; 256];
        dequantize_row_q6_k(&[blk], &mut out);
        // all values should be d * scale * (q - 32) = 0
        for &v in &out {
            assert_eq!(v, 0.0);
        }
    }

    #[test]
    fn dequant_tq2_0_ternary() {
        let mut blk = BlockTQ2_0 {
            qs: [0; 64],
            d: f32_to_f16(1.0),
        };
        // byte 0: pairs [0,2,1,0] (LSB pair first) = values [-1,+1,0,-1].
        // ggml stride geometry: pair l of byte m -> element l*32 + m.
        blk.qs[0] = 0b00_01_10_00;
        let mut out = [0.0f32; 256];
        dequantize_row_tq2_0(&[blk], &mut out);
        assert!((out[0] - (-1.0)).abs() < 0.01);
        assert!((out[32] - (1.0)).abs() < 0.01);
        assert!((out[64] - (0.0)).abs() < 0.01);
        assert!((out[96] - (-1.0)).abs() < 0.01);
        // every other element: pair 0 of bytes 1..31 -> trit 0 -> -1
        for m in 1..32 {
            assert!((out[m] - (-1.0)).abs() < 0.01);
        }
    }

    fn load_test_vector(name: &str) -> Option<Vec<u8>> {
        let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default();
        let workspace = std::path::Path::new(&manifest)
            .parent()
            .unwrap_or(std::path::Path::new("."));
        let path = workspace.join("tests-ggml").join(name);
        std::fs::read(&path).ok()
    }

    fn load_f32_vector(name: &str) -> Option<Vec<f32>> {
        let data = load_test_vector(name)?;
        let n = data.len() / 4;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(f32::from_le_bytes([
                data[i * 4],
                data[i * 4 + 1],
                data[i * 4 + 2],
                data[i * 4 + 3],
            ]));
        }
        Some(out)
    }

    /// Displacement-admission gate: under TEMPURA_CROSSVAL_STRICT=1 a missing
    /// vector FAILS the test instead of skipping it — a vacuous pass must
    /// never gate a kernel swap.
    fn require_vector(name: &str) -> Option<Vec<u8>> {
        match load_test_vector(name) {
            Some(v) => Some(v),
            None if std::env::var("TEMPURA_CROSSVAL_STRICT")
                .map(|v| v != "0")
                .unwrap_or(false) =>
            {
                panic!("TEMPURA_CROSSVAL_STRICT: missing tests-ggml/{name} (run tests-ggml/run_crossval.sh)")
            }
            None => {
                eprintln!("SKIP: {name} not generated (run tests-ggml/run_crossval.sh)");
                None
            }
        }
    }

    #[test]
    fn ggml_crossval_q4_0_dequantize() {
        let Some(q4_data) = require_vector("q4_0_quantized.bin") else {
            return;
        };
        let ggml_deq = load_f32_vector("q4_0_dequantized.bin").unwrap();
        let k = ggml_deq.len();
        let mut our_deq = vec![0.0f32; k];
        dequantize_row(&q4_data, &mut our_deq, super::super::GgmlType::Q4_0, k);

        let mut exact = 0usize;
        for i in 0..k {
            if our_deq[i].to_bits() == ggml_deq[i].to_bits() {
                exact += 1;
            }
        }
        eprintln!("Q4_0 dequant cross-val: {exact}/{k} bit-exact (bit-exact gate)");
        assert_eq!(
            exact, k,
            "scalar dequantize_row_q4_0 must be bit-exact vs ggml dequantize_row_q4_0"
        );
    }

    #[test]
    fn ggml_crossval_q4k_dequantize() {
        let Some(q4k_data) = require_vector("q4k_quantized.bin") else {
            return;
        };
        let ggml_deq = load_f32_vector("q4k_dequantized.bin").unwrap();
        let k = ggml_deq.len();
        let mut our_deq = vec![0.0f32; k];
        dequantize_row(&q4k_data, &mut our_deq, super::super::GgmlType::Q4K, k);

        let mut exact = 0usize;
        for i in 0..k {
            if our_deq[i].to_bits() == ggml_deq[i].to_bits() {
                exact += 1;
            }
        }
        eprintln!("Q4_K dequant cross-val: {exact}/{k} bit-exact (bit-exact gate)");
        assert_eq!(
            exact, k,
            "scalar dequantize_row_q4_K must be bit-exact vs ggml dequantize_row_q4_K"
        );
    }

    #[test]
    fn ggml_crossval_q6k_dequantize() {
        let Some(q6k_data) = require_vector("q6k_quantized.bin") else {
            return;
        };
        let ggml_deq = load_f32_vector("q6k_dequantized.bin").unwrap();
        let k = ggml_deq.len();
        let mut our_deq = vec![0.0f32; k];
        dequantize_row(&q6k_data, &mut our_deq, super::super::GgmlType::Q6K, k);

        let mut exact = 0usize;
        for i in 0..k {
            if our_deq[i].to_bits() == ggml_deq[i].to_bits() {
                exact += 1;
            }
        }
        eprintln!("Q6_K dequant cross-val: {exact}/{k} bit-exact (bit-exact gate)");
        assert_eq!(
            exact, k,
            "scalar dequantize_row_q6_K must be bit-exact vs ggml dequantize_row_q6_K"
        );
    }

    #[test]
    fn ggml_crossval_q4_0_quantize_q8_0() {
        let Some(src_data) = require_vector_f32("q4_0_src.bin") else {
            return;
        };
        let ggml_q8 = load_test_vector("q4_0_q8_0_activations.bin").unwrap();
        let k = src_data.len();
        let nb = k / 32;
        let mut our_q8 = vec![0u8; nb * 34];
        super::super::quantize::quantize_activations(
            &src_data,
            &mut our_q8,
            super::super::GgmlType::Q8_0,
        );

        let mut max_diff = 0u8;
        let mut diff_count = 0usize;
        for i in 0..our_q8.len() {
            let diff = (our_q8[i] as i16 - ggml_q8[i] as i16).unsigned_abs() as u8;
            if diff > 0 {
                diff_count += 1;
                let blk = i / 34;
                let off = i % 34;
                if off >= 2 {
                    let j = off - 2;
                    let sv = src_data[blk * 32 + j];
                    let blk_src = &src_data[blk * 32..(blk + 1) * 32];
                    let amax: f32 = blk_src.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                    let d = amax / 127.0;
                    let scaled = sv / d;
                    eprintln!(
                        "  DIFF blk {blk} qs[{j}]: ggml={} ours={} src={sv:.8} scaled={scaled:.8}",
                        ggml_q8[i] as i8, our_q8[i] as i8
                    );
                } else {
                    eprintln!(
                        "  DIFF blk {blk} d_byte[{off}]: ggml=0x{:02x} ours=0x{:02x}",
                        ggml_q8[i], our_q8[i]
                    );
                }
            }
            max_diff = max_diff.max(diff);
        }
        eprintln!(
            "Q8_0 quantize cross-val: max_byte_diff={max_diff}, {diff_count} diffs across {} bytes",
            our_q8.len()
        );
        assert!(max_diff <= 1, "Q8_0 quantize mismatch: max_diff={max_diff}");
    }

    fn require_vector_f32(name: &str) -> Option<Vec<f32>> {
        match load_f32_vector(name) {
            Some(v) => Some(v),
            None if std::env::var("TEMPURA_CROSSVAL_STRICT")
                .map(|v| v != "0")
                .unwrap_or(false) =>
            {
                panic!("TEMPURA_CROSSVAL_STRICT: missing tests-ggml/{name} (run tests-ggml/run_crossval.sh)")
            }
            None => {
                eprintln!("SKIP: {name} not generated (run tests-ggml/run_crossval.sh)");
                None
            }
        }
    }

    #[test]
    fn ggml_crossval_q4k_quantize_q8k() {
        let Some(src_data) = require_vector_f32("q4k_src.bin") else {
            return;
        };
        let ggml_q8k = load_test_vector("q4k_q8k_activations.bin").unwrap();
        let k = src_data.len();
        let nb = k / 256;
        let mut our_q8k = vec![0u8; nb * 292];
        super::super::quantize::quantize_activations(
            &src_data,
            &mut our_q8k,
            super::super::GgmlType::Q8K,
        );

        // Compare d (f32) at offset 0
        let ggml_d = f32::from_le_bytes([ggml_q8k[0], ggml_q8k[1], ggml_q8k[2], ggml_q8k[3]]);
        let our_d = f32::from_le_bytes([our_q8k[0], our_q8k[1], our_q8k[2], our_q8k[3]]);
        let d_diff = (ggml_d - our_d).abs();
        eprintln!("Q8_K quantize cross-val: d_diff={d_diff:.6e} (ggml={ggml_d}, ours={our_d})");
        assert!(d_diff < 1e-6, "Q8_K d mismatch");

        // Compare qs bytes (offset 4..260)
        let mut max_qs_diff = 0u8;
        for i in 4..260 {
            let diff = (our_q8k[i] as i16 - ggml_q8k[i] as i16).unsigned_abs() as u8;
            max_qs_diff = max_qs_diff.max(diff);
        }
        eprintln!("Q8_K quantize cross-val: max_qs_diff={max_qs_diff}");
        assert!(max_qs_diff <= 1, "Q8_K qs mismatch: max_diff={max_qs_diff}");
    }

    #[test]
    fn ggml_crossval_iq4nl_dequantize() {
        let Some(iq4nl_data) = require_vector("iq4nl_quantized.bin") else {
            return;
        };
        let ggml_deq = load_f32_vector("iq4nl_dequantized.bin").unwrap();
        let k = ggml_deq.len();
        let mut our_deq = vec![0.0f32; k];
        dequantize_row(&iq4nl_data, &mut our_deq, super::super::GgmlType::IQ4NL, k);

        let mut exact = 0usize;
        for i in 0..k {
            if our_deq[i].to_bits() == ggml_deq[i].to_bits() {
                exact += 1;
            }
        }
        eprintln!("IQ4_NL dequant cross-val: {exact}/{k} bit-exact");
        assert_eq!(
            exact, k,
            "scalar dequantize_row_iq4_nl must be bit-exact vs ggml dequantize_row_iq4_nl \
             (measured 256/256, 2026-12-09g -- the old 1e-4 tolerance gate was measuring zero)"
        );
    }

    #[test]
    fn ggml_crossval_iq4xs_dequantize() {
        let Some(iq4xs_data) = require_vector("iq4xs_quantized.bin") else {
            return;
        };
        let ggml_deq = load_f32_vector("iq4xs_dequantized.bin").unwrap();
        let k = ggml_deq.len();
        let mut our_deq = vec![0.0f32; k];
        dequantize_row(&iq4xs_data, &mut our_deq, super::super::GgmlType::IQ4XS, k);

        let mut exact = 0usize;
        for i in 0..k {
            if our_deq[i].to_bits() == ggml_deq[i].to_bits() {
                exact += 1;
            }
        }
        eprintln!("IQ4_XS dequant cross-val: {exact}/{k} bit-exact");
        assert_eq!(
            exact, k,
            "scalar dequantize_row_iq4_xs must be bit-exact vs ggml dequantize_row_iq4_xs \
             (measured 256/256, 2026-12-09g -- the old 1e-4 tolerance gate was measuring zero)"
        );
    }

    #[test]
    fn ggml_crossval_q5k_dequantize() {
        let Some(q5k_data) = require_vector("q5k_quantized.bin") else {
            return;
        };
        let ggml_deq = load_f32_vector("q5k_dequantized.bin").unwrap();
        let k = ggml_deq.len();
        let mut our_deq = vec![0.0f32; k];
        dequantize_row(&q5k_data, &mut our_deq, super::super::GgmlType::Q5K, k);

        let mut exact = 0usize;
        for i in 0..k {
            if our_deq[i].to_bits() == ggml_deq[i].to_bits() {
                exact += 1;
            }
        }
        eprintln!("Q5_K dequant cross-val: {exact}/{k} bit-exact (bit-exact gate)");
        assert_eq!(
            exact, k,
            "scalar dequantize_row_q5_K must be bit-exact vs ggml dequantize_row_q5_K"
        );
    }

    #[test]
    fn ggml_crossval_q2k_dequantize() {
        let Some(q2k_data) = require_vector("q2k_quantized.bin") else {
            return;
        };
        let ggml_deq = load_f32_vector("q2k_dequantized.bin").unwrap();
        let k = ggml_deq.len();
        let mut our_deq = vec![0.0f32; k];
        dequantize_row(&q2k_data, &mut our_deq, super::super::GgmlType::Q2K, k);

        let mut exact = 0usize;
        for i in 0..k {
            if our_deq[i].to_bits() == ggml_deq[i].to_bits() {
                exact += 1;
            }
        }
        eprintln!("Q2_K dequant cross-val: {exact}/{k} bit-exact (bit-exact gate)");
        assert_eq!(
            exact, k,
            "scalar dequantize_row_q2_K must be bit-exact vs ggml dequantize_row_q2_K \
             (the 398f2a0 plane-structure fix)"
        );
    }

    #[test]
    fn ggml_crossval_q3k_dequantize() {
        let Some(q3k_data) = require_vector("q3k_quantized.bin") else {
            return;
        };
        let ggml_deq = load_f32_vector("q3k_dequantized.bin").unwrap();
        let k = ggml_deq.len();
        let mut our_deq = vec![0.0f32; k];
        dequantize_row(&q3k_data, &mut our_deq, super::super::GgmlType::Q3K, k);

        let mut exact = 0usize;
        for i in 0..k {
            if our_deq[i].to_bits() == ggml_deq[i].to_bits() {
                exact += 1;
            }
        }
        eprintln!("Q3_K dequant cross-val: {exact}/{k} bit-exact (bit-exact gate)");
        assert_eq!(
            exact, k,
            "scalar dequantize_row_q3_K must be bit-exact vs ggml dequantize_row_q3_K \
             (the 398f2a0 aux-shuffle + hmask fix)"
        );
    }

    // Ternary dequant crossvals (wave-1 step 3; the vectors gate the
    // 2026-12-10 mapping fixes: TQ2_0 stride geometry, TQ1_0 fixed-point
    // cascade -- both were translation bugs vs the ggml encoder).
    #[test]
    fn ggml_crossval_q2_0_dequantize() {
        let Some(q2_0_data) = require_vector("q2_0_quantized.bin") else {
            return;
        };
        let ggml_deq = load_f32_vector("q2_0_dequantized.bin").unwrap();
        let k = ggml_deq.len();
        let mut our_deq = vec![0.0f32; k];
        dequantize_row(&q2_0_data, &mut our_deq, super::super::GgmlType::Q2_0, k);

        let mut exact = 0usize;
        for i in 0..k {
            if our_deq[i].to_bits() == ggml_deq[i].to_bits() {
                exact += 1;
            }
        }
        eprintln!("Q2_0 dequant cross-val: {exact}/{k} bit-exact (bit-exact gate)");
        assert_eq!(
            exact, k,
            "scalar dequantize_row_q2_0 must be bit-exact vs ggml dequantize_row_q2_0"
        );
    }

    #[test]
    fn ggml_crossval_tq2_0_dequantize() {
        let Some(tq2_0_data) = require_vector("tq2_0_quantized.bin") else {
            return;
        };
        let ggml_deq = load_f32_vector("tq2_0_dequantized.bin").unwrap();
        let k = ggml_deq.len();
        let mut our_deq = vec![0.0f32; k];
        dequantize_row(&tq2_0_data, &mut our_deq, super::super::GgmlType::TQ2_0, k);

        let mut exact = 0usize;
        for i in 0..k {
            if our_deq[i].to_bits() == ggml_deq[i].to_bits() {
                exact += 1;
            }
        }
        eprintln!("TQ2_0 dequant cross-val: {exact}/{k} bit-exact (bit-exact gate)");
        assert_eq!(
            exact, k,
            "scalar dequantize_row_tq2_0 must be bit-exact vs ggml dequantize_row_tq2_0 \
             (the 2026-12-10 stride-geometry fix)"
        );
    }

    #[test]
    fn ggml_crossval_tq1_0_dequantize() {
        let Some(tq1_0_data) = require_vector("tq1_0_quantized.bin") else {
            return;
        };
        let ggml_deq = load_f32_vector("tq1_0_dequantized.bin").unwrap();
        let k = ggml_deq.len();
        let mut our_deq = vec![0.0f32; k];
        dequantize_row(&tq1_0_data, &mut our_deq, super::super::GgmlType::TQ1_0, k);

        let mut exact = 0usize;
        for i in 0..k {
            if our_deq[i].to_bits() == ggml_deq[i].to_bits() {
                exact += 1;
            }
        }
        eprintln!("TQ1_0 dequant cross-val: {exact}/{k} bit-exact (bit-exact gate)");
        assert_eq!(
            exact, k,
            "scalar dequantize_row_tq1_0 must be bit-exact vs ggml dequantize_row_tq1_0 \
             (the 2026-12-10 fixed-point-cascade fix)"
        );
    }

    // Legacy scalar-only basic quants (wave-1 step 4): the dequant arms for
    // Q4_1/Q5_0/Q5_1 -- the loader's legacy dequants were fixed 2026-11-28
    // (split-half nibble permutation), these are the first C-vector gates.
    #[test]
    fn ggml_crossval_q4_1_dequantize() {
        let Some(data) = require_vector("q4_1_quantized.bin") else {
            return;
        };
        let ggml_deq = load_f32_vector("q4_1_dequantized.bin").unwrap();
        let k = ggml_deq.len();
        let mut our_deq = vec![0.0f32; k];
        dequantize_row(&data, &mut our_deq, super::super::GgmlType::Q4_1, k);

        let mut exact = 0usize;
        for i in 0..k {
            if our_deq[i].to_bits() == ggml_deq[i].to_bits() {
                exact += 1;
            }
        }
        eprintln!("Q4_1 dequant cross-val: {exact}/{k} bit-exact (bit-exact gate)");
        assert_eq!(
            exact, k,
            "scalar dequantize_row_q4_1 must be bit-exact vs ggml dequantize_row_q4_1"
        );
    }

    #[test]
    fn ggml_crossval_q5_0_dequantize() {
        let Some(data) = require_vector("q5_0_quantized.bin") else {
            return;
        };
        let ggml_deq = load_f32_vector("q5_0_dequantized.bin").unwrap();
        let k = ggml_deq.len();
        let mut our_deq = vec![0.0f32; k];
        dequantize_row(&data, &mut our_deq, super::super::GgmlType::Q5_0, k);

        let mut exact = 0usize;
        for i in 0..k {
            if our_deq[i].to_bits() == ggml_deq[i].to_bits() {
                exact += 1;
            }
        }
        eprintln!("Q5_0 dequant cross-val: {exact}/{k} bit-exact (bit-exact gate)");
        assert_eq!(
            exact, k,
            "scalar dequantize_row_q5_0 must be bit-exact vs ggml dequantize_row_q5_0 \
             (the 2026-11-28 loader-bug class: Q5_x high bits are split nibbles)"
        );
    }

    #[test]
    fn ggml_crossval_q5_1_dequantize() {
        let Some(data) = require_vector("q5_1_quantized.bin") else {
            return;
        };
        let ggml_deq = load_f32_vector("q5_1_dequantized.bin").unwrap();
        let k = ggml_deq.len();
        let mut our_deq = vec![0.0f32; k];
        dequantize_row(&data, &mut our_deq, super::super::GgmlType::Q5_1, k);

        let mut exact = 0usize;
        for i in 0..k {
            if our_deq[i].to_bits() == ggml_deq[i].to_bits() {
                exact += 1;
            }
        }
        eprintln!("Q5_1 dequant cross-val: {exact}/{k} bit-exact (bit-exact gate)");
        assert_eq!(
            exact, k,
            "scalar dequantize_row_q5_1 must be bit-exact vs ggml dequantize_row_q5_1"
        );
    }

    // Micro-FP dequant arms (wave-1 step 4; layouts verified byte-level vs
    // ggml-common.h before the vectors were added).
    #[test]
    fn ggml_crossval_mxfp4_dequantize() {
        let Some(data) = require_vector("mxfp4_quantized.bin") else {
            return;
        };
        let ggml_deq = load_f32_vector("mxfp4_dequantized.bin").unwrap();
        let k = ggml_deq.len();
        let mut our_deq = vec![0.0f32; k];
        dequantize_row(&data, &mut our_deq, super::super::GgmlType::MXFP4, k);

        let mut exact = 0usize;
        for i in 0..k {
            if our_deq[i].to_bits() == ggml_deq[i].to_bits() {
                exact += 1;
            }
        }
        eprintln!("MXFP4 dequant cross-val: {exact}/{k} bit-exact (bit-exact gate)");
        assert_eq!(
            exact, k,
            "scalar dequantize_row_mxfp4 must be bit-exact vs ggml dequantize_row_mxfp4"
        );
    }

    #[test]
    fn ggml_crossval_nvfp4_dequantize() {
        let Some(data) = require_vector("nvfp4_quantized.bin") else {
            return;
        };
        let ggml_deq = load_f32_vector("nvfp4_dequantized.bin").unwrap();
        let k = ggml_deq.len();
        let mut our_deq = vec![0.0f32; k];
        dequantize_row(&data, &mut our_deq, super::super::GgmlType::NVFP4, k);

        let mut exact = 0usize;
        for i in 0..k {
            if our_deq[i].to_bits() == ggml_deq[i].to_bits() {
                exact += 1;
            }
        }
        eprintln!("NVFP4 dequant cross-val: {exact}/{k} bit-exact (bit-exact gate)");
        assert_eq!(
            exact, k,
            "scalar dequantize_row_nvfp4 must be bit-exact vs ggml dequantize_row_nvfp4"
        );
    }

    // NVFP4 weight-quantize byte gate (wave-1 step 4; closes the 2026-12-09f
    // follow-up (b)): ggml's quantize_row_nvfp4_ref vs tempura's
    // quantize_row_nvfp4 -- the same-block-layout twin.
    #[test]
    fn ggml_crossval_quantize_nvfp4() {
        let Some(src_data) = require_vector_f32("nvfp4_src.bin") else {
            return;
        };
        let ggml_q = load_test_vector("nvfp4_quantized.bin").unwrap();
        let k = src_data.len();
        let nb = k / 64;
        assert_eq!(ggml_q.len(), nb * 36);
        let mut our_q = vec![0u8; nb * 36];
        let blocks = unsafe {
            std::slice::from_raw_parts_mut(our_q.as_mut_ptr() as *mut super::BlockNvfp4, nb)
        };
        super::super::quantize::quantize_row_nvfp4(&src_data, blocks);

        let mut diffs = 0usize;
        for i in 0..our_q.len() {
            if our_q[i] != ggml_q[i] {
                diffs += 1;
            }
        }
        eprintln!(
            "NVFP4 quantize cross-val: {diffs} differing bytes across {} (byte-exact gate)",
            our_q.len()
        );
        assert_eq!(
            diffs, 0,
            "quantize_row_nvfp4 must be byte-exact vs ggml quantize_row_nvfp4_ref"
        );
    }

    #[test]
    fn ggml_crossval_quantize_q8_1() {
        let Some(src_data) = require_vector_f32("q8_1_src.bin") else {
            return;
        };
        let ggml_q8 = load_test_vector("q8_1_quantized.bin").unwrap();
        let k = src_data.len();
        let nb = k / 32;
        assert_eq!(ggml_q8.len(), nb * 36);
        let mut our_q8 = vec![0u8; nb * 36];
        super::super::quantize::quantize_activations(
            &src_data,
            &mut our_q8,
            super::super::GgmlType::Q8_1,
        );

        let mut max_diff = 0u8;
        let mut diff_count = 0usize;
        for i in 0..our_q8.len() {
            let diff = (our_q8[i] as i16 - ggml_q8[i] as i16).unsigned_abs() as u8;
            if diff > 0 {
                diff_count += 1;
            }
            max_diff = max_diff.max(diff);
        }
        eprintln!(
            "Q8_1 quantize cross-val: max_byte_diff={max_diff}, {diff_count} diffs across {} bytes",
            our_q8.len()
        );
        assert!(max_diff <= 1, "Q8_1 quantize mismatch: max_diff={max_diff}");
    }

    // -- Scalar-arm twins (wave-1 admission): the byte-exact evidence for the
    // ScalarQuantizeRegistry row. The C vectors are generated with ggml's
    // SCALAR quantize_row_q8_{0,1,K}_ref kernels; the tests above measure the
    // DISPATCHER (AVX2 on x86) against them at <= 1 byte (the tie-break
    // class), while these gate the scalar arm at ZERO differing bytes --
    // fail-closed on any future drift of the admitted translation.

    #[test]
    fn ggml_crossval_q4_0_quantize_q8_0_scalar_byte_exact() {
        let Some(src_data) = require_vector_f32("q4_0_src.bin") else {
            return;
        };
        let ggml_q8 = load_test_vector("q4_0_q8_0_activations.bin").unwrap();
        let k = src_data.len();
        let nb = k / 32;
        let mut our_q8 = vec![0u8; nb * 34];
        super::super::quantize::quantize_activations_scalar(
            &src_data,
            &mut our_q8,
            super::super::GgmlType::Q8_0,
        );
        let mut diffs = 0usize;
        for i in 0..our_q8.len() {
            if our_q8[i] != ggml_q8[i] {
                diffs += 1;
            }
        }
        eprintln!(
            "Q8_0 SCALAR quantize cross-val: {diffs} differing bytes across {} (byte-exact gate)",
            our_q8.len()
        );
        assert_eq!(
            diffs, 0,
            "scalar quantize_row_q8_0 must be byte-exact vs ggml quantize_row_q8_0_ref"
        );
    }

    #[test]
    fn ggml_crossval_q4k_quantize_q8k_scalar_byte_exact() {
        let Some(src_data) = require_vector_f32("q4k_src.bin") else {
            return;
        };
        let ggml_q8k = load_test_vector("q4k_q8k_activations.bin").unwrap();
        let k = src_data.len();
        let nb = k / 256;
        let mut our_q8k = vec![0u8; nb * 292];
        super::super::quantize::quantize_activations_scalar(
            &src_data,
            &mut our_q8k,
            super::super::GgmlType::Q8K,
        );
        let mut diffs = 0usize;
        for i in 0..our_q8k.len() {
            if our_q8k[i] != ggml_q8k[i] {
                diffs += 1;
            }
        }
        eprintln!(
            "Q8_K SCALAR quantize cross-val: {diffs} differing bytes across {} (byte-exact gate)",
            our_q8k.len()
        );
        assert_eq!(
            diffs, 0,
            "scalar quantize_row_q8_k must be byte-exact vs ggml quantize_row_q8_K_ref"
        );
    }

    #[test]
    fn ggml_crossval_quantize_q8_1_scalar_byte_exact() {
        let Some(src_data) = require_vector_f32("q8_1_src.bin") else {
            return;
        };
        let ggml_q8 = load_test_vector("q8_1_quantized.bin").unwrap();
        let k = src_data.len();
        let nb = k / 32;
        assert_eq!(ggml_q8.len(), nb * 36);
        let mut our_q8 = vec![0u8; nb * 36];
        super::super::quantize::quantize_activations_scalar(
            &src_data,
            &mut our_q8,
            super::super::GgmlType::Q8_1,
        );
        let mut diffs = 0usize;
        for i in 0..our_q8.len() {
            if our_q8[i] != ggml_q8[i] {
                diffs += 1;
            }
        }
        eprintln!(
            "Q8_1 SCALAR quantize cross-val: {diffs} differing bytes across {} (byte-exact gate)",
            our_q8.len()
        );
        assert_eq!(
            diffs, 0,
            "scalar quantize_row_q8_1 must be byte-exact vs ggml quantize_row_q8_1_ref"
        );
    }

    #[test]
    fn dequant_row_dispatch_q4k() {
        let blk = BlockQ4K {
            d: f32_to_f16(0.0),
            dmin: f32_to_f16(0.0),
            scales: [0; 12],
            qs: [0; 128],
        };
        let data = unsafe {
            std::slice::from_raw_parts(
                &blk as *const BlockQ4K as *const u8,
                std::mem::size_of::<BlockQ4K>(),
            )
        };
        let mut out = [1.0f32; 256];
        dequantize_row(data, &mut out, super::super::GgmlType::Q4K, 256);
        for &v in &out {
            assert_eq!(v, 0.0);
        }
    }
}

#[cfg(test)]
mod prop_tests {
    use super::super::helpers::f16_to_f32;
    use super::super::iq_tables::KVALUES_IQ4NL;
    use super::*;
    use proptest::prelude::*;

    /// Any finite f16 bit pattern (magnitude < 0x7C00), random sign. The
    /// dequant scales are decoded by f16_to_f32, so generating the raw bits
    /// makes d16 exact and the value-range bound checkable in f64.
    fn finite_f16_bits() -> impl Strategy<Value = u16> {
        (0u16..0x7C00, any::<bool>()).prop_map(|(m, neg)| if neg { m | 0x8000 } else { m })
    }

    proptest! {
        /// Q4_0: codes in [-8, 7] -> |y| <= |d16| * 8 (one f32 multiply).
        #[test]
        fn prop_q4_0_dequant_value_range(d_bits in finite_f16_bits(), qs in proptest::collection::vec(any::<u8>(), 16usize)) {
            let mut blk = BlockQ4_0 { d: d_bits, qs: [0; 16] };
            blk.qs.copy_from_slice(&qs);
            let d16 = f16_to_f32(blk.d);
            let mut out = [0.0f32; 32];
            dequantize_row_q4_0(&[blk], &mut out);
            let bound = (d16 as f64).abs() * 8.0 * (1.0 + 1e-6) + 1e-30;
            for y in out {
                prop_assert!((y as f64).abs() <= bound, "q4_0: y={y} d16={d16}");
            }
        }

        /// Q4_K: sc/m in [0, 63], codes in [0, 15] ->
        /// |y| <= |d16|*63*15 + |dmin16|*63 (f16 exact scales, two products
        /// per element).
        #[test]
        fn prop_q4_k_dequant_value_range(
            d_bits in finite_f16_bits(),
            dmin_bits in finite_f16_bits(),
            scales in proptest::collection::vec(any::<u8>(), 12usize),
            qs in proptest::collection::vec(any::<u8>(), 128usize),
        ) {
            let mut blk = BlockQ4K { d: d_bits, dmin: dmin_bits, scales: [0; 12], qs: [0; 128] };
            blk.scales.copy_from_slice(&scales);
            blk.qs.copy_from_slice(&qs);
            let d16 = f16_to_f32(blk.d);
            let dm16 = f16_to_f32(blk.dmin);
            let mut out = [0.0f32; 256];
            dequantize_row_q4_k(&[blk], &mut out);
            let bound = ((d16 as f64).abs() * 63.0 * 15.0 + (dm16 as f64).abs() * 63.0)
                * (1.0 + 1e-6) + 1e-30;
            for y in out {
                prop_assert!((y as f64).abs() <= bound, "q4_k: y={y} d16={d16} dmin16={dm16}");
            }
        }

        /// Q5_K: codes in [0, 31] (5th bit via qh), sc/m in [0, 63] ->
        /// |y| <= |d16|*63*31 + |dmin16|*63.
        #[test]
        fn prop_q5_k_dequant_value_range(
            d_bits in finite_f16_bits(),
            dmin_bits in finite_f16_bits(),
            scales in proptest::collection::vec(any::<u8>(), 12usize),
            qh in proptest::collection::vec(any::<u8>(), 32usize),
            qs in proptest::collection::vec(any::<u8>(), 128usize),
        ) {
            let mut blk = BlockQ5K {
                d: d_bits, dmin: dmin_bits, scales: [0; 12], qh: [0; 32], qs: [0; 128],
            };
            blk.scales.copy_from_slice(&scales);
            blk.qh.copy_from_slice(&qh);
            blk.qs.copy_from_slice(&qs);
            let d16 = f16_to_f32(blk.d);
            let dm16 = f16_to_f32(blk.dmin);
            let mut out = [0.0f32; 256];
            dequantize_row_q5_k(&[blk], &mut out);
            let bound = ((d16 as f64).abs() * 63.0 * 31.0 + (dm16 as f64).abs() * 63.0)
                * (1.0 + 1e-6) + 1e-30;
            for y in out {
                prop_assert!((y as f64).abs() <= bound, "q5_k: y={y} d16={d16} dmin16={dm16}");
            }
        }

        /// Q6_K: raw i8 scales in [-128, 127], codes in [-32, 31] ->
        /// |y| <= |d16|*128*32.
        #[test]
        fn prop_q6_k_dequant_value_range(
            d_bits in finite_f16_bits(),
            scales in proptest::collection::vec(any::<i8>(), 16usize),
            ql in proptest::collection::vec(any::<u8>(), 128usize),
            qh in proptest::collection::vec(any::<u8>(), 64usize),
        ) {
            let mut blk = BlockQ6K { ql: [0; 128], qh: [0; 64], scales: [0; 16], d: d_bits };
            blk.ql.copy_from_slice(&ql);
            blk.qh.copy_from_slice(&qh);
            blk.scales.copy_from_slice(&scales);
            let d16 = f16_to_f32(blk.d);
            let mut out = [0.0f32; 256];
            dequantize_row_q6_k(&[blk], &mut out);
            let bound = (d16 as f64).abs() * 128.0 * 32.0 * (1.0 + 1e-6) + 1e-30;
            for y in out {
                prop_assert!((y as f64).abs() <= bound, "q6_k: y={y} d16={d16}");
            }
        }

        /// Q2_K: scale/min nibbles in [0, 15], codes in [0, 3] ->
        /// |y| <= |d16|*15*3 + |dmin16|*15.
        #[test]
        fn prop_q2_k_dequant_value_range(
            d_bits in finite_f16_bits(),
            dmin_bits in finite_f16_bits(),
            scales in proptest::collection::vec(any::<u8>(), 16usize),
            qs in proptest::collection::vec(any::<u8>(), 64usize),
        ) {
            let mut blk = BlockQ2K { scales: [0; 16], qs: [0; 64], d: d_bits, dmin: dmin_bits };
            blk.scales.copy_from_slice(&scales);
            blk.qs.copy_from_slice(&qs);
            let d16 = f16_to_f32(blk.d);
            let dm16 = f16_to_f32(blk.dmin);
            let mut out = [0.0f32; 256];
            dequantize_row_q2_k(&[blk], &mut out);
            let bound = ((d16 as f64).abs() * 15.0 * 3.0 + (dm16 as f64).abs() * 15.0)
                * (1.0 + 1e-6) + 1e-30;
            for y in out {
                prop_assert!((y as f64).abs() <= bound, "q2_k: y={y} d16={d16} dmin16={dm16}");
            }
        }

        /// Q3_K: unpacked six-bit scales in [0, 63] -> dl in [-32d16, 31d16],
        /// codes in [-4, 3] (hmask) -> |y| <= |d16|*32*4.
        #[test]
        fn prop_q3_k_dequant_value_range(
            d_bits in finite_f16_bits(),
            hmask in proptest::collection::vec(any::<u8>(), 32usize),
            qs in proptest::collection::vec(any::<u8>(), 64usize),
            scales in proptest::collection::vec(any::<u8>(), 12usize),
        ) {
            let mut blk = BlockQ3K { hmask: [0; 32], qs: [0; 64], scales: [0; 12], d: d_bits };
            blk.hmask.copy_from_slice(&hmask);
            blk.qs.copy_from_slice(&qs);
            blk.scales.copy_from_slice(&scales);
            let d16 = f16_to_f32(blk.d);
            let mut out = [0.0f32; 256];
            dequantize_row_q3_k(&[blk], &mut out);
            let bound = (d16 as f64).abs() * 32.0 * 4.0 * (1.0 + 1e-6) + 1e-30;
            for y in out {
                prop_assert!((y as f64).abs() <= bound, "q3_k: y={y} d16={d16}");
            }
        }

        /// IQ4_NL: non-linear kvalues decode -> |y| <= |d16| * max|KVALUES|.
        #[test]
        fn prop_iq4_nl_dequant_value_range(d_bits in finite_f16_bits(), qs in proptest::collection::vec(any::<u8>(), 16usize)) {
            let mut blk = BlockIQ4NL { d: d_bits, qs: [0; 16] };
            blk.qs.copy_from_slice(&qs);
            let d16 = f16_to_f32(blk.d);
            let kmax = KVALUES_IQ4NL.iter().map(|&v| v as i32).map(|v| v.abs()).max().unwrap() as f64;
            let mut out = [0.0f32; 32];
            dequantize_row_iq4_nl(&[blk], &mut out);
            let bound = (d16 as f64).abs() * kmax * (1.0 + 1e-6) + 1e-30;
            for y in out {
                prop_assert!((y as f64).abs() <= bound, "iq4nl: y={y} d16={d16}");
            }
        }

        /// IQ4_XS: 6-bit sub-block scales in [0, 63] -> dl in [-32d16, 31d16],
        /// non-linear codes -> |y| <= |d16|*32*max|KVALUES|.
        #[test]
        fn prop_iq4_xs_dequant_value_range(
            d_bits in finite_f16_bits(),
            scales_h in any::<u16>(),
            scales_l in proptest::collection::vec(any::<u8>(), 4usize),
            qs in proptest::collection::vec(any::<u8>(), 128usize),
        ) {
            let mut blk = BlockIQ4XS { d: d_bits, scales_h, scales_l: [0; 4], qs: [0; 128] };
            blk.scales_l.copy_from_slice(&scales_l);
            blk.qs.copy_from_slice(&qs);
            let d16 = f16_to_f32(blk.d);
            let kmax = KVALUES_IQ4NL.iter().map(|&v| v as i32).map(|v| v.abs()).max().unwrap() as f64;
            let mut out = [0.0f32; 256];
            dequantize_row_iq4_xs(&[blk], &mut out);
            let bound = (d16 as f64).abs() * 32.0 * kmax * (1.0 + 1e-6) + 1e-30;
            for y in out {
                prop_assert!((y as f64).abs() <= bound, "iq4xs: y={y} d16={d16}");
            }
        }
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    fn dequant_q4_0_no_panic() {
        let blk = BlockQ4_0 {
            // Concrete f16 scale (1.0): a symbolic u16 index into the 65536-entry
            // f16_to_f32 table made this family cost 12-20 GB of SAT (found
            // 2026-11-05). Arbitrary-scale decode has f16_to_f32_no_panic;
            // the payload stays fully symbolic (the indexing safety here).
            d: 0x3C00,
            qs: kani::any(),
        };
        let mut out = [0.0f32; 32];
        dequantize_row_q4_0(&[blk], &mut out);
    }

    #[kani::proof]
    fn dequant_q8_0_no_panic() {
        let blk = BlockQ8_0 {
            // Concrete scale (f16 1.0): a symbolic u16 index into the
            // 65536-entry f16_to_f32 table is what made this family cost
            // 12-20 GB of SAT (found 2026-11-05). The decode of arbitrary
            // scale bits has its own harness (f16_to_f32_no_panic); here the
            // quantized payload stays fully symbolic, which is the indexing
            // safety this harness exists for.
            d: 0x3C00,
            qs: kani::any(),
        };
        let mut out = [0.0f32; 32];
        dequantize_row_q8_0(&[blk], &mut out);
    }

    #[kani::proof]
    fn dequant_q4k_no_panic() {
        let blk = BlockQ4K {
            // Concrete f16 scale (1.0): a symbolic u16 index into the 65536-entry
            // f16_to_f32 table made this family cost 12-20 GB of SAT (found
            // 2026-11-05). Arbitrary-scale decode has f16_to_f32_no_panic;
            // the payload stays fully symbolic (the indexing safety here).
            d: 0x3C00,
            dmin: 0x3C00,
            scales: kani::any(),
            qs: kani::any(),
        };
        let mut out = [0.0f32; 256];
        dequantize_row_q4_k(&[blk], &mut out);
    }

    #[kani::proof]
    fn dequant_q6k_no_panic() {
        let blk = BlockQ6K {
            // Concrete f16 scale (1.0): a symbolic u16 index into the 65536-entry
            // f16_to_f32 table made this family cost 12-20 GB of SAT (found
            // 2026-11-05). Arbitrary-scale decode has f16_to_f32_no_panic;
            // the payload stays fully symbolic (the indexing safety here).
            ql: kani::any(),
            qh: kani::any(),
            scales: kani::any(),
            d: 0x3C00,
        };
        let mut out = [0.0f32; 256];
        dequantize_row_q6_k(&[blk], &mut out);
    }

    #[kani::proof]
    fn dequant_tq2_0_no_panic() {
        let blk = BlockTQ2_0 {
            // Concrete f16 scale (1.0): a symbolic u16 index into the 65536-entry
            // f16_to_f32 table made this family cost 12-20 GB of SAT (found
            // 2026-11-05). Arbitrary-scale decode has f16_to_f32_no_panic;
            // the payload stays fully symbolic (the indexing safety here).
            qs: kani::any(),
            d: 0x3C00,
        };
        let mut out = [0.0f32; 256];
        dequantize_row_tq2_0(&[blk], &mut out);
    }

    #[kani::proof]
    fn dequant_q4_0_nibble_range() {
        let byte: u8 = kani::any();
        let lo = byte & 0x0F;
        let hi = byte >> 4;
        assert!(lo <= 15);
        assert!(hi <= 15);
        let v0 = lo as i32 - 8;
        let v1 = hi as i32 - 8;
        assert!(v0 >= -8 && v0 <= 7);
        assert!(v1 >= -8 && v1 <= 7);
    }

    #[kani::proof]
    fn dequant_q6k_6bit_range() {
        let ql_byte: u8 = kani::any();
        let qh_byte: u8 = kani::any();
        let shift: u32 = kani::any();
        kani::assume(shift < 4);
        let low = ql_byte & 0x0F;
        let high = (qh_byte >> (shift * 2)) & 0x03;
        let q6 = low | (high << 4);
        assert!(q6 <= 63);
    }

    #[kani::proof]
    fn get_scale_min_k4_in_range() {
        let j: usize = kani::any();
        kani::assume(j < 8);
        let scales: [u8; 12] = kani::any();
        let (s, m) = get_scale_min_k4(j, &scales);
        assert!(s <= 63);
        assert!(m <= 63);
    }

    // -- Q2_K/Q3_K element-mapping pins (wave-1 step 2) ---------------------
    // The 398f2a0 fixes were ELEMENT-MAPPING bugs (silent per-element
    // permutations) that every bounds-only proof survives; these harnesses
    // pin the extracted mapping helpers the shipping loops now call --
    // q2_k_elem_map / q3_k_elem_map -- so a regression to the old linear
    // extraction changes the helper and these together with it.

    #[kani::proof]
    fn dequant_q2k_elem_map_in_bounds() {
        let half: usize = kani::any();
        let pass: usize = kani::any();
        let sub: usize = kani::any();
        let l: usize = kani::any();
        kani::assume(half < 2);
        kani::assume(pass < 4);
        kani::assume(sub < 2);
        kani::assume(l < 16);
        let (y, qs_idx, shift, scale_idx) = q2_k_elem_map(half, pass, sub, l);
        assert!(y < 256);
        assert!(qs_idx < 64);
        assert!(shift < 8);
        assert!(scale_idx < 16);
    }

    #[kani::proof]
    fn dequant_q3k_elem_map_in_bounds() {
        let half: usize = kani::any();
        let pass: usize = kani::any();
        let sub: usize = kani::any();
        let l: usize = kani::any();
        kani::assume(half < 2);
        kani::assume(pass < 4);
        kani::assume(sub < 2);
        kani::assume(l < 16);
        let (y, qs_idx, shift, hmask_idx, hmask_bit, scale_idx) = q3_k_elem_map(half, pass, sub, l);
        assert!(y < 256);
        assert!(qs_idx < 64);
        assert!(shift < 8);
        assert!(hmask_idx < 32);
        assert!(hmask_bit < 8);
        assert!(scale_idx < 16);
    }

    /// The aux u32 shuffle unpack: every one of the 16 scales lands in
    /// [0, 63] for ANY 12 scale bytes, so the loop's (sc as i32 - 32) is
    /// always in [-32, 31]. The VALUES the shuffle produces (vs the
    /// invented pre-398f2a0 unpack) are pinned by the C-vector bit-exact
    /// gate, not here. unwind 25: Kani counts the inner bytemuck loop's
    /// back edges ACROSS nested re-entries (4 outer x 4 inner = 16), so a
    /// per-trip bound of 5 is an unwind wall, not a SAT wall (found on
    /// fishtank 2026-12-09g).
    #[kani::proof]
    #[kani::unwind(25)]
    fn dequant_q3k_scale_unpack_in_range() {
        let scales: [u8; 12] = kani::any();
        let out: [i8; 16] = q3_k_unpack_scales(&scales);
        for v in out {
            let vi = v as i32;
            assert!(vi >= 0 && vi <= 63);
        }
    }

    #[kani::proof]
    #[kani::unwind(17)]
    fn dequant_q4_1_no_panic() {
        let blk = BlockQ4_1 {
            // Concrete f16 scale (1.0): a symbolic u16 index into the 65536-entry
            // f16_to_f32 table made this family cost 12-20 GB of SAT (found
            // 2026-11-05). Arbitrary-scale decode has f16_to_f32_no_panic;
            // the payload stays fully symbolic (the indexing safety here).
            d: 0x3C00,
            m: 0x3C00,
            qs: kani::any(),
        };
        let mut out = [0.0f32; 32];
        dequantize_row_q4_1(&[blk], &mut out);
    }

    #[kani::proof]
    #[kani::unwind(17)]
    fn dequant_q5_0_no_panic() {
        let blk = BlockQ5_0 {
            // Concrete f16 scale (1.0): a symbolic u16 index into the 65536-entry
            // f16_to_f32 table made this family cost 12-20 GB of SAT (found
            // 2026-11-05). Arbitrary-scale decode has f16_to_f32_no_panic;
            // the payload stays fully symbolic (the indexing safety here).
            d: 0x3C00,
            qh: kani::any(),
            qs: kani::any(),
        };
        let mut out = [0.0f32; 32];
        dequantize_row_q5_0(&[blk], &mut out);
    }

    #[kani::proof]
    fn dequant_q5_0_5bit_range() {
        let qs_byte: u8 = kani::any();
        let qh: u32 = kani::any();
        let j: usize = kani::any();
        kani::assume(j < 16);
        let xh_0 = ((qh >> j) & 1) as i32;
        let xh_1 = ((qh >> (j + 16)) & 1) as i32;
        let v0 = (qs_byte & 0x0F) as i32 | (xh_0 << 4);
        let v1 = (qs_byte >> 4) as i32 | (xh_1 << 4);
        assert!(v0 >= 0 && v0 <= 31);
        assert!(v1 >= 0 && v1 <= 31);
    }

    #[kani::proof]
    #[kani::unwind(17)]
    fn dequant_q5_1_no_panic() {
        let blk = BlockQ5_1 {
            // Concrete f16 scale (1.0): a symbolic u16 index into the 65536-entry
            // f16_to_f32 table made this family cost 12-20 GB of SAT (found
            // 2026-11-05). Arbitrary-scale decode has f16_to_f32_no_panic;
            // the payload stays fully symbolic (the indexing safety here).
            d: 0x3C00,
            m: 0x3C00,
            qh: kani::any(),
            qs: kani::any(),
        };
        let mut out = [0.0f32; 32];
        dequantize_row_q5_1(&[blk], &mut out);
    }

    #[kani::proof]
    fn dequant_q2k_2bit_range() {
        let qs_byte: u8 = kani::any();
        let shift: usize = kani::any();
        kani::assume(shift < 4);
        let q = (qs_byte >> (shift * 2)) & 3;
        assert!(q <= 3);
    }

    #[kani::proof]
    fn dequant_q1_0_bit_value() {
        let byte: u8 = kani::any();
        let bit_idx: usize = kani::any();
        kani::assume(bit_idx < 8);
        let bit = (byte >> bit_idx) & 1;
        assert!(bit == 0 || bit == 1);
    }

    #[kani::proof]
    fn dequant_tq1_0_cascade_trit_range() {
        // ggml TQ1_0 fixed-point decode: xi = ((byte * 3^l mod 256) * 3)
        // >> 8 is in [0, 2] for ANY byte and any level l < 5 (the old
        // harness modeled the dead %3//3 decode, retired with the
        // mapping fix 2026-12-10).
        const POW3: [u8; 6] = [1, 3, 9, 27, 81, 243];
        let byte: u8 = kani::any();
        let l: usize = kani::any();
        kani::assume(l < 5);
        let q = byte.wrapping_mul(POW3[l]);
        let xi = ((q as u16 * 3) >> 8) as i32;
        assert!(xi >= 0 && xi <= 2);
    }

    #[kani::proof]
    #[kani::unwind(17)]
    fn dequant_q2k_no_panic() {
        let blk = BlockQ2K {
            // Concrete f16 scale (1.0): a symbolic u16 index into the 65536-entry
            // f16_to_f32 table made this family cost 12-20 GB of SAT (found
            // 2026-11-05). Arbitrary-scale decode has f16_to_f32_no_panic;
            // the payload stays fully symbolic (the indexing safety here).
            scales: kani::any(),
            qs: kani::any(),
            d: 0x3C00,
            dmin: 0x3C00,
        };
        let mut out = [0.0f32; 256];
        dequantize_row_q2_k(&[blk], &mut out);
    }

    #[kani::proof]
    #[kani::unwind(257)]
    fn dequant_q3k_no_panic() {
        let blk = BlockQ3K {
            // Concrete f16 scale (1.0): a symbolic u16 index into the 65536-entry
            // f16_to_f32 table made this family cost 12-20 GB of SAT (found
            // 2026-11-05). Arbitrary-scale decode has f16_to_f32_no_panic;
            // the payload stays fully symbolic (the indexing safety here).
            hmask: kani::any(),
            qs: kani::any(),
            scales: kani::any(),
            d: 0x3C00,
        };
        let mut out = [0.0f32; 256];
        dequantize_row_q3_k(&[blk], &mut out);
    }

    #[kani::proof]
    #[kani::unwind(33)]
    fn dequant_q5k_no_panic() {
        let blk = BlockQ5K {
            // Concrete f16 scale (1.0): a symbolic u16 index into the 65536-entry
            // f16_to_f32 table made this family cost 12-20 GB of SAT (found
            // 2026-11-05). Arbitrary-scale decode has f16_to_f32_no_panic;
            // the payload stays fully symbolic (the indexing safety here).
            d: 0x3C00,
            dmin: 0x3C00,
            scales: kani::any(),
            qh: kani::any(),
            qs: kani::any(),
        };
        let mut out = [0.0f32; 256];
        dequantize_row_q5_k(&[blk], &mut out);
    }

    #[kani::proof]
    #[kani::unwind(49)]
    fn dequant_tq1_0_no_panic() {
        let blk = BlockTQ1_0 {
            // Concrete f16 scale (1.0): a symbolic u16 index into the 65536-entry
            // f16_to_f32 table made this family cost 12-20 GB of SAT (found
            // 2026-11-05). Arbitrary-scale decode has f16_to_f32_no_panic;
            // the payload stays fully symbolic (the indexing safety here).
            qs: kani::any(),
            qh: kani::any(),
            d: 0x3C00,
        };
        let mut out = [0.0f32; 256];
        dequantize_row_tq1_0(&[blk], &mut out);
    }

    #[kani::proof]
    #[kani::unwind(129)]
    fn dequant_q1_0_no_panic() {
        let data: [u8; BLOCK_Q1_0_SIZE] = kani::any();
        let mut out = [0.0f32; 128];
        dequantize_row_q1_0(&data, &mut out, 128);
    }

    #[kani::proof]
    #[kani::unwind(17)]
    fn dequant_mxfp4_no_panic() {
        let blk = BlockMxfp4 {
            e: kani::any(),
            qs: kani::any(),
        };
        let mut out = [0.0f32; 32];
        dequantize_row_mxfp4(&[blk], &mut out);
    }

    #[kani::proof]
    #[kani::unwind(9)]
    fn dequant_nvfp4_no_panic() {
        let blk = BlockNvfp4 {
            d: kani::any(),
            qs: kani::any(),
        };
        let mut out = [0.0f32; 64];
        dequantize_row_nvfp4(&[blk], &mut out);
    }

    #[kani::proof]
    #[kani::unwind(17)]
    fn dequant_iq4_nl_no_panic() {
        let blk = BlockIQ4NL {
            d: kani::any(),
            qs: kani::any(),
        };
        let mut out = [0.0f32; 32];
        dequantize_row_iq4_nl(&[blk], &mut out);
    }

    #[kani::proof]
    fn iq2xxs_grid_index_bounds() {
        let aux8: u8 = kani::any();
        assert!((aux8 as usize) < 256);
    }

    #[kani::proof]
    fn iq2xs_grid_index_bounds() {
        let q2: u16 = kani::any();
        let idx = (q2 & 511) as usize;
        assert!(idx < 512);
    }

    #[kani::proof]
    fn iq2s_grid_index_bounds() {
        let qs_byte: u8 = kani::any();
        let qh_byte: u8 = kani::any();
        let l: usize = kani::any();
        kani::assume(l < 4);
        let grid_idx = qs_byte as usize | ((qh_byte as usize) << (8 - 2 * l) & 0x300);
        assert!(grid_idx < 1024);
    }

    #[kani::proof]
    fn iq3xxs_grid_index_bounds() {
        let q3: u8 = kani::any();
        assert!((q3 as usize) < 256);
    }

    #[kani::proof]
    fn iq3s_grid_index_bounds() {
        let qs_byte: u8 = kani::any();
        let qh_byte: u8 = kani::any();
        let l: usize = kani::any();
        kani::assume(l < 4);
        let idx1 = qs_byte as usize | ((qh_byte as usize) << (8 - 2 * l) & 256);
        let idx2 = qs_byte as usize | ((qh_byte as usize) << (7 - 2 * l) & 256);
        assert!(idx1 < 512);
        assert!(idx2 < 512);
    }

    #[kani::proof]
    fn iq1s_grid_index_bounds() {
        let qs_byte: u8 = kani::any();
        let qh: u16 = kani::any();
        let l: u16 = kani::any();
        kani::assume(l < 4);
        let grid_idx = qs_byte as usize | (((qh >> (3 * l)) & 7) as usize) << 8;
        assert!(grid_idx < 2048);
    }

    #[kani::proof]
    fn ksigns_index_bounds() {
        let val: u32 = kani::any();
        let l: u32 = kani::any();
        kani::assume(l < 4);
        let idx = ((val >> (7 * l)) & 127) as usize;
        assert!(idx < 128);
    }
}

// -- From ggml-quants.c:439 ------------------------------------------------
pub fn dequantize_row_q2_0(blocks: &[BlockQ2_0], output: &mut [f32]) {
    const QK: usize = 64;
    assert_eq!(output.len(), blocks.len() * QK);
    for (i, blk) in blocks.iter().enumerate() {
        let d = f16_to_f32(blk.d);
        for j in 0..QK {
            let byte_index = j / 4;
            let bit_offset = (j % 4) * 2;
            let q = ((blk.qs[byte_index] >> bit_offset) & 0x03) as i32;
            output[i * QK + j] = (q - 1) as f32 * d;
        }
    }
}

// -- From ggml-quants.c:2807 -----------------------------------------------
pub fn dequantize_row_q8_k(blocks: &[BlockQ8K], output: &mut [f32]) {
    const QK: usize = 256;
    assert_eq!(output.len(), blocks.len() * QK);
    for (i, blk) in blocks.iter().enumerate() {
        for j in 0..QK {
            output[i * QK + j] = blk.d * blk.qs[j] as f32;
        }
    }
}
