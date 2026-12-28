use super::blocks::*;
use super::helpers::f16_to_f32;

// -- Q8_0 family (basic quants, QK = 32) ------------------------------------

/// Upstream ggml Q2_0 x Q8_0 dot (QK=64, 18 B/block weight layout; value
/// = (code-1)*d). Matches llama.cpp's ggml_vec_dot_q2_0_q8_0_generic op
/// order EXACTLY: per Q8_0 half an i32 accumulation of (code-1)*q8, the
/// half products accumulated in an f32 per-block sumi (`sumi += d1 *
/// sumi_block`), scaled once by d0 -- gated bit-exact by the C-vector
/// crossval. (Was `sumf += sumi * d * d1` per half: semantically the same
/// dot, a 1-ulp reassociation class vs ggml -- fixed 2026-12-10, wave-1
/// step 3.)
pub fn vec_dot_q2_0_q8_0(n: usize, x: &[u8], y: &[BlockQ8_0]) -> f32 {
    const QK: usize = 64;
    const BLOCK_BYTES: usize = 2 + QK / 4;
    assert_eq!(n % QK, 0);
    let nb = n / QK;
    assert!(x.len() >= nb * BLOCK_BYTES);
    assert!(y.len() >= nb * 2);
    // Two Q8_0 blocks (32 el) per Q2_0 block (64 el), each with its own scale.
    let mut sumf = 0.0f32;
    for i in 0..nb {
        let off = i * BLOCK_BYTES;
        let d0 = f16_to_f32(u16::from_le_bytes([x[off], x[off + 1]]));
        let qs = &x[off + 2..off + BLOCK_BYTES];
        let mut sumi = 0.0f32;
        for half in 0..2 {
            let yb = &y[i * 2 + half];
            let d1 = f16_to_f32(yb.d);
            let mut sumi_block: i32 = 0;
            for j in 0..QK / 2 {
                let jj = half * (QK / 2) + j;
                let q = (qs[jj / 4] >> ((jj % 4) * 2)) & 0x03;
                sumi_block += (q as i32 - 1) * yb.qs[j] as i32;
            }
            sumi += d1 * sumi_block as f32;
        }
        sumf += d0 * sumi;
    }
    sumf
}

pub fn vec_dot_q4_0_q8_0(n: usize, x: &[BlockQ4_0], y: &[BlockQ8_0]) -> f32 {
    const QK: usize = 32;
    let nb = n / QK;
    assert_eq!(n % QK, 0);
    let mut sumf = 0.0f32;
    for ib in 0..nb {
        let mut sumi0 = 0i32;
        let mut sumi1 = 0i32;
        for j in 0..QK / 2 {
            let v0 = (x[ib].qs[j] & 0x0F) as i32 - 8;
            let v1 = (x[ib].qs[j] >> 4) as i32 - 8;
            sumi0 += v0 * y[ib].qs[j] as i32;
            sumi1 += v1 * y[ib].qs[j + QK / 2] as i32;
        }
        sumf += (sumi0 + sumi1) as f32 * f16_to_f32(x[ib].d) * f16_to_f32(y[ib].d);
    }
    sumf
}

/// Upstream ggml Q4_1 x Q8_1 dot, matching llama.cpp's
/// `ggml_vec_dot_q4_1_q8_1_generic` op order EXACTLY (quants.c @ 279ba5e9):
/// two i32 accumulators (lo/hi nibble planes), `sumi = sumi0 + sumi1`, and
/// the epilogue `(dx*dy)*sumi + mx*my` -- the scale product rounds BEFORE
/// the sumi multiply (a `sumi*dx*dy` left-assoc form is a reassociation
/// class vs ggml, fixed 2026-12-10, wave-1 step 4; the Q2_0 precedent).
/// Gated bit-exact by the C-vector crossval.
pub fn vec_dot_q4_1_q8_1(n: usize, x: &[BlockQ4_1], y: &[BlockQ8_1]) -> f32 {
    const QK: usize = 32;
    let nb = n / QK;
    assert_eq!(n % QK, 0);
    let mut sumf = 0.0f32;
    for ib in 0..nb {
        let mut sumi0 = 0i32;
        let mut sumi1 = 0i32;
        for j in 0..QK / 2 {
            let v0 = (x[ib].qs[j] & 0x0F) as i32;
            let v1 = (x[ib].qs[j] >> 4) as i32;
            sumi0 += v0 * y[ib].qs[j] as i32;
            sumi1 += v1 * y[ib].qs[j + QK / 2] as i32;
        }
        let sumi = sumi0 + sumi1;
        sumf += (f16_to_f32(x[ib].d) * f16_to_f32(y[ib].d)) * sumi as f32
            + f16_to_f32(x[ib].m) * f16_to_f32(y[ib].s);
    }
    sumf
}

/// Upstream ggml Q5_0 x Q8_0 dot, matching `ggml_vec_dot_q5_0_q8_0_generic`
/// op order EXACTLY: qh bit j is element j's 5th bit, qh bit (j+16) is
/// element (j+16)'s, and the epilogue `(dx*dy)*sumi` (restructured 2026-12-10,
/// wave-1 step 4 -- the left-assoc `sumi*dx*dy` form reassociates the f32
/// products vs ggml). Gated bit-exact by the C-vector crossval.
pub fn vec_dot_q5_0_q8_0(n: usize, x: &[BlockQ5_0], y: &[BlockQ8_0]) -> f32 {
    const QK: usize = 32;
    let nb = n / QK;
    assert_eq!(n % QK, 0);
    let mut sumf = 0.0f32;
    for ib in 0..nb {
        let qh = u32::from_le_bytes(x[ib].qh);
        let mut sumi0 = 0i32;
        let mut sumi1 = 0i32;
        for j in 0..QK / 2 {
            let xh_0 = ((qh >> j) & 1) as i32;
            let xh_1 = ((qh >> (j + 16)) & 1) as i32;
            let v0 = ((x[ib].qs[j] & 0x0F) as i32 | (xh_0 << 4)) - 16;
            let v1 = ((x[ib].qs[j] >> 4) as i32 | (xh_1 << 4)) - 16;
            sumi0 += v0 * y[ib].qs[j] as i32;
            sumi1 += v1 * y[ib].qs[j + QK / 2] as i32;
        }
        let sumi = sumi0 + sumi1;
        sumf += (f16_to_f32(x[ib].d) * f16_to_f32(y[ib].d)) * sumi as f32;
    }
    sumf
}

/// Upstream ggml Q5_1 x Q8_1 dot, matching `ggml_vec_dot_q5_1_q8_1_generic`
/// op order EXACTLY. MEASURED 1 ulp on the C-vector single-block arm before
/// the 2026-12-10 restructure (34.66481781 vs ggml 34.66482162): the epilogue
/// was the left-assoc `sumi*dx*dy + mx*my` reassociation; ggml computes the
/// scale product first (`(dx*dy)*sumi + mx*my`). The multi-block arm measured
/// ulps=0 before AND after -- the divergence needed the exact sb-scale data.
/// Gated bit-exact by the C-vector crossval.
pub fn vec_dot_q5_1_q8_1(n: usize, x: &[BlockQ5_1], y: &[BlockQ8_1]) -> f32 {
    const QK: usize = 32;
    let nb = n / QK;
    assert_eq!(n % QK, 0);
    let mut sumf = 0.0f32;
    for ib in 0..nb {
        let qh = u32::from_le_bytes(x[ib].qh);
        let mut sumi0 = 0i32;
        let mut sumi1 = 0i32;
        for j in 0..QK / 2 {
            let xh_0 = ((qh >> j) & 1) as i32;
            let xh_1 = ((qh >> (j + 16)) & 1) as i32;
            let v0 = (x[ib].qs[j] & 0x0F) as i32 | (xh_0 << 4);
            let v1 = (x[ib].qs[j] >> 4) as i32 | (xh_1 << 4);
            sumi0 += v0 * y[ib].qs[j] as i32;
            sumi1 += v1 * y[ib].qs[j + QK / 2] as i32;
        }
        let sumi = sumi0 + sumi1;
        sumf += (f16_to_f32(x[ib].d) * f16_to_f32(y[ib].d)) * sumi as f32
            + f16_to_f32(x[ib].m) * f16_to_f32(y[ib].s);
    }
    sumf
}

pub fn vec_dot_q8_0_q8_0(n: usize, x: &[BlockQ8_0], y: &[BlockQ8_0]) -> f32 {
    const QK: usize = 32;
    let nb = n / QK;
    assert_eq!(n % QK, 0);
    let mut sumf = 0.0f32;
    for ib in 0..nb {
        let mut sumi = 0i32;
        for j in 0..QK {
            sumi += x[ib].qs[j] as i32 * y[ib].qs[j] as i32;
        }
        sumf += sumi as f32 * f16_to_f32(x[ib].d) * f16_to_f32(y[ib].d);
    }
    sumf
}

// -- Q8_K family (K-quants, QK_K = 256) -------------------------------------

pub fn vec_dot_q4_k_q8_k(n: usize, x: &[BlockQ4K], y: &[BlockQ8K]) -> f32 {
    const QK: usize = 256;
    let nb = n / QK;
    assert_eq!(n % QK, 0);

    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    let mut sums = [0.0f32; 8];
    let mut sumf = 0.0f32;

    for i in 0..nb {
        let q4 = &x[i].qs;
        let q8 = &y[i].qs;

        // unpack scales/mins from 12 bytes using ggml's bitmask approach
        let mut utmp = [0u32; 4];
        let scale_bytes: &[u8; 12] = &x[i].scales;
        utmp[0] = u32::from_le_bytes([
            scale_bytes[0],
            scale_bytes[1],
            scale_bytes[2],
            scale_bytes[3],
        ]);
        utmp[1] = u32::from_le_bytes([
            scale_bytes[4],
            scale_bytes[5],
            scale_bytes[6],
            scale_bytes[7],
        ]);
        utmp[2] = u32::from_le_bytes([
            scale_bytes[8],
            scale_bytes[9],
            scale_bytes[10],
            scale_bytes[11],
        ]);

        utmp[3] = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
        let uaux = utmp[1] & KMASK1;
        utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
        utmp[2] = uaux;
        utmp[0] &= KMASK1;

        // stack arrays, not Vec: this ran per output row per block and the
        // two heap allocs were 15% of the 8B IQ4_XS pp512 composite
        // (the IQ-2b round-1 alloc fix; byte-identical values)
        let mut scales = [0u8; 8];
        scales[..4].copy_from_slice(&utmp[0].to_le_bytes());
        scales[4..].copy_from_slice(&utmp[1].to_le_bytes());
        let mut mins = [0u8; 8];
        mins[..4].copy_from_slice(&utmp[2].to_le_bytes());
        mins[4..].copy_from_slice(&utmp[3].to_le_bytes());

        // unpack Q4 nibbles to aux8
        let mut aux8 = [0i8; QK];
        {
            let mut a_idx = 0usize;
            let mut q4_off = 0usize;
            for _j in 0..QK / 64 {
                for l in 0..32 {
                    aux8[a_idx + l] = (q4[q4_off + l] & 0xF) as i8;
                }
                a_idx += 32;
                for l in 0..32 {
                    aux8[a_idx + l] = (q4[q4_off + l] >> 4) as i8;
                }
                a_idx += 32;
                q4_off += 32;
            }
        }

        // compute sum of mins * bsums
        let mut sumi = 0i32;
        for j in 0..QK / 16 {
            sumi += y[i].bsums[j] as i32 * mins[j / 2] as i32;
        }

        // main dot product
        let mut aux32 = [0i32; 8];
        let mut a_idx = 0usize;
        let mut q8_idx = 0usize;
        for (is, _j) in (0..QK / 32).enumerate() {
            let scale = scales[is] as i32;
            for l in 0..8 {
                aux32[l] += scale * (q8[q8_idx + l] as i32 * aux8[a_idx + l] as i32);
            }
            q8_idx += 8;
            a_idx += 8;
            for l in 0..8 {
                aux32[l] += scale * (q8[q8_idx + l] as i32 * aux8[a_idx + l] as i32);
            }
            q8_idx += 8;
            a_idx += 8;
            for l in 0..8 {
                aux32[l] += scale * (q8[q8_idx + l] as i32 * aux8[a_idx + l] as i32);
            }
            q8_idx += 8;
            a_idx += 8;
            for l in 0..8 {
                aux32[l] += scale * (q8[q8_idx + l] as i32 * aux8[a_idx + l] as i32);
            }
            q8_idx += 8;
            a_idx += 8;
        }

        let d = f16_to_f32(x[i].d) * y[i].d;
        for l in 0..8 {
            sums[l] += d * aux32[l] as f32;
        }
        let dmin = f16_to_f32(x[i].dmin) * y[i].d;
        sumf -= dmin * sumi as f32;
    }
    for l in 0..8 {
        sumf += sums[l];
    }
    sumf
}

pub fn vec_dot_q6_k_q8_k(n: usize, x: &[BlockQ6K], y: &[BlockQ8K]) -> f32 {
    const QK: usize = 256;
    let nb = n / QK;
    assert_eq!(n % QK, 0);

    let mut sums = [0.0f32; 8];
    let mut sumf = 0.0f32;

    for i in 0..nb {
        let ql = &x[i].ql;
        let qh = &x[i].qh;
        let q8 = &y[i].qs;
        let sc = &x[i].scales;

        let mut aux8 = [0i8; QK];
        {
            let mut a_idx = 0usize;
            let mut ql_off = 0usize;
            let mut qh_off = 0usize;
            for _j in 0..QK / 128 {
                for l in 0..32 {
                    aux8[a_idx + l] =
                        ((ql[ql_off + l] & 0xF) | ((qh[qh_off + l] & 3) << 4)) as i8 - 32;
                    aux8[a_idx + 32 + l] =
                        ((ql[ql_off + 32 + l] & 0xF) | (((qh[qh_off + l] >> 2) & 3) << 4)) as i8
                            - 32;
                    aux8[a_idx + 64 + l] =
                        ((ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4) & 3) << 4)) as i8 - 32;
                    aux8[a_idx + 96 + l] =
                        ((ql[ql_off + 32 + l] >> 4) | (((qh[qh_off + l] >> 6) & 3) << 4)) as i8
                            - 32;
                }
                a_idx += 128;
                ql_off += 64;
                qh_off += 32;
            }
        }

        let mut aux32 = [0i32; 8];
        let mut a_idx = 0usize;
        let mut q8_idx = 0usize;
        for (is, _j) in (0..QK / 16).enumerate() {
            let scale = sc[is] as i32;
            for l in 0..8 {
                aux32[l] += scale * (q8[q8_idx + l] as i32 * aux8[a_idx + l] as i32);
            }
            q8_idx += 8;
            a_idx += 8;
            for l in 0..8 {
                aux32[l] += scale * (q8[q8_idx + l] as i32 * aux8[a_idx + l] as i32);
            }
            q8_idx += 8;
            a_idx += 8;
        }

        let d = f16_to_f32(x[i].d) * y[i].d;
        for l in 0..8 {
            sums[l] += d * aux32[l] as f32;
        }
    }
    for l in 0..8 {
        sumf += sums[l];
    }
    sumf
}

pub fn vec_dot_q2_k_q8_k(n: usize, x: &[BlockQ2K], y: &[BlockQ8K]) -> f32 {
    const QK: usize = 256;
    let nb = n / QK;
    assert_eq!(n % QK, 0);
    let mut sumf = 0.0f32;

    for i in 0..nb {
        let sc = &x[i].scales;
        let mut summs = 0i32;
        for j in 0..QK / 16 {
            summs += y[i].bsums[j] as i32 * (sc[j] >> 4) as i32;
        }
        let dall = y[i].d * f16_to_f32(x[i].d);
        let dmin = y[i].d * f16_to_f32(x[i].dmin);

        // ggml generic (ggml-cpu/quants.c): per 128-element half, four shift
        // passes; q8 advances 32 per pass, q2 re-read with shifts 0/2/4/6.
        let mut isum = 0i32;
        let mut is = 0usize;
        let mut q8base = 0usize;
        let mut q2base = 0usize;
        for _half in 0..2 {
            let mut shift = 0u32;
            for _j in 0..4 {
                let d = (sc[is] & 0xF) as i32;
                is += 1;
                let mut isuml = 0i32;
                for l in 0..16 {
                    isuml += y[i].qs[q8base + l] as i32 * ((x[i].qs[q2base + l] >> shift) & 3) as i32;
                }
                isum += d * isuml;
                let d = (sc[is] & 0xF) as i32;
                is += 1;
                let mut isuml = 0i32;
                for l in 16..32 {
                    isuml += y[i].qs[q8base + l] as i32 * ((x[i].qs[q2base + l] >> shift) & 3) as i32;
                }
                isum += d * isuml;
                shift += 2;
                q8base += 32;
            }
            q2base += 32;
        }
        sumf += dall * isum as f32 - dmin * summs as f32;
    }
    sumf
}

pub fn vec_dot_q3_k_q8_k(n: usize, x: &[BlockQ3K], y: &[BlockQ8K]) -> f32 {
    const QK: usize = 256;
    let nb = n / QK;
    assert_eq!(n % QK, 0);
    // ggml generic (ggml-cpu/quants.c, the scalar form): codes unpacked into
    // aux8 (four shift passes per half, hmask bit m advancing per pass), 8
    // i32 accumulators fed per 8-element group, 8 f32 lane sums combined
    // ONCE at the end. Replicated exactly — the reduction order is the spec.
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;

    let mut sums = [0f32; 8];
    let mut aux8 = [0i8; QK];

    for i in 0..nb {
        let mut m = 1u8;
        let mut q3base = 0usize;
        let mut abase = 0usize;
        for _half in 0..2 {
            for shift in [0u32, 2, 4, 6] {
                for l in 0..32 {
                    aux8[abase + l] = ((x[i].qs[q3base + l] >> shift) & 3) as i8;
                }
                for l in 0..32 {
                    if x[i].hmask[l] & m == 0 {
                        aux8[abase + l] -= 4;
                    }
                }
                abase += 32;
                m <<= 1;
            }
            q3base += 32;
        }

        let mut aux = [0u32; 4];
        aux[0] = u32::from_le_bytes(x[i].scales[0..4].try_into().unwrap());
        aux[1] = u32::from_le_bytes(x[i].scales[4..8].try_into().unwrap());
        aux[2] = u32::from_le_bytes(x[i].scales[8..12].try_into().unwrap());
        let tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
        aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
        aux[0] = (aux[0] & KMASK2) | ((tmp & KMASK1) << 4);
        aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
        let mut scales = [0i8; 16];
        for w in 0..4 {
            let bytes = aux[w].to_le_bytes();
            for b in 0..4 {
                scales[w * 4 + b] = bytes[b] as i8;
            }
        }

        let mut aux32 = [0i32; 8];
        let mut q8base = 0usize;
        for j in 0..QK / 16 {
            let s = (scales[j] as i32 - 32) as i32;
            for l in 0..8 {
                aux32[l] += s * (y[i].qs[q8base + l] as i32 * aux8[j * 16 + l] as i32);
            }
            q8base += 8;
            for l in 0..8 {
                aux32[l] += s * (y[i].qs[q8base + l] as i32 * aux8[j * 16 + 8 + l] as i32);
            }
            q8base += 8;
        }
        let d = f16_to_f32(x[i].d) * y[i].d;
        for l in 0..8 {
            sums[l] += d * aux32[l] as f32;
        }
    }
    let mut sumf = 0.0f32;
    for l in 0..8 {
        sumf += sums[l];
    }
    sumf
}

pub fn vec_dot_q5_k_q8_k(n: usize, x: &[BlockQ5K], y: &[BlockQ8K]) -> f32 {
    const QK: usize = 256;
    let nb = n / QK;
    assert_eq!(n % QK, 0);

    let mut sumf = 0.0f32;

    for i in 0..nb {
        let d = f16_to_f32(x[i].d) * y[i].d;
        let dmin = f16_to_f32(x[i].dmin) * y[i].d;

        // unpack scales/mins
        let mut utmp = [0u32; 4];
        let sb: &[u8; 12] = &x[i].scales;
        utmp[0] = u32::from_le_bytes([sb[0], sb[1], sb[2], sb[3]]);
        utmp[1] = u32::from_le_bytes([sb[4], sb[5], sb[6], sb[7]]);
        utmp[2] = u32::from_le_bytes([sb[8], sb[9], sb[10], sb[11]]);

        const KMASK1: u32 = 0x3f3f3f3f;
        const KMASK2: u32 = 0x0f0f0f0f;
        const KMASK3: u32 = 0x03030303;

        utmp[3] = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
        let uaux = utmp[1] & KMASK1;
        utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
        utmp[2] = uaux;
        utmp[0] &= KMASK1;

        // stack arrays, not Vec (the IQ-2b round-1 alloc fix -- same class
        // as the q4_k dot above; byte-identical values)
        let mut scales_bytes = [0u8; 8];
        scales_bytes[..4].copy_from_slice(&utmp[0].to_le_bytes());
        scales_bytes[4..].copy_from_slice(&utmp[1].to_le_bytes());
        let mut mins_bytes = [0u8; 8];
        mins_bytes[..4].copy_from_slice(&utmp[2].to_le_bytes());
        mins_bytes[4..].copy_from_slice(&utmp[3].to_le_bytes());

        let mut summs = 0i32;
        for j in 0..QK / 16 {
            summs += y[i].bsums[j] as i32 * mins_bytes[j / 2] as i32;
        }
        sumf -= dmin * summs as f32;

        let ql = &x[i].qs;
        let qh = &x[i].qh;

        let mut isum = 0i32;
        let mut is = 0usize;
        let mut ql_off = 0usize;
        let mut q8_off = 0usize;

        // ggml-quants.c dequantize_row_q5_K: chunk j covers elements
        // [64j, 64j+64); element 64j+l takes bit 2j of qh[l] and element
        // 64j+32+l takes bit 2j+1 of qh[l] (u1 = 1<<2j, u2 = 2<<2j).
        // (The old code read qh as element-indexed bits -- wrong layout,
        // found via the qwen4 UD-Q4_K_M expert-down divergence ladder.)
        for chunk in 0..QK / 64 {
            let sc0 = scales_bytes[is] as i32;
            let sc1 = scales_bytes[is + 1] as i32;
            is += 2;
            let u1 = 1u8 << (2 * chunk);
            let u2 = 2u8 << (2 * chunk);
            for l in 0..32 {
                let q_lo = (ql[ql_off + l] & 0xF) as i32 + if qh[l] & u1 != 0 { 16 } else { 0 };
                isum += sc0 * q_lo * y[i].qs[q8_off + l] as i32;
            }
            for l in 0..32 {
                let q_hi = (ql[ql_off + l] >> 4) as i32 + if qh[l] & u2 != 0 { 16 } else { 0 };
                isum += sc1 * q_hi * y[i].qs[q8_off + 32 + l] as i32;
            }
            ql_off += 32;
            q8_off += 64;
        }
        sumf += d * isum as f32;
    }
    sumf
}

// -- Ternary quants ---------------------------------------------------------

pub fn vec_dot_tq2_0_q8_k(n: usize, x: &[BlockTQ2_0], y: &[BlockQ8K]) -> f32 {
    const QK: usize = 256;
    let nb = n / QK;
    assert_eq!(n % QK, 0);
    let mut sumf = 0.0f32;
    for i in 0..nb {
        let mut isum = 0i32;
        // ggml geometry (quantize_row_tq2_0_ref packs x[m + n*32] at
        // bit-pair n of byte m): byte m of each 32-byte group holds
        // elements group_base + l*32 + m at bit-pair l -- a STRIDE
        // mapping, not 4-consecutive-per-byte. The old consecutive
        // mapping was a translation bug (found by the C-vector oracle
        // 2026-12-10, wave-1 step 3: dot 4.43 vs ggml 40.18).
        let mut j = 0;
        while j < 64 {
            for l in 0..4 {
                for m in 0..32 {
                    let trit = ((x[i].qs[j + m] >> (l * 2)) & 3) as i32 - 1;
                    isum += trit * y[i].qs[j * 4 + l * 32 + m] as i32;
                }
            }
            j += 32;
        }
        let d = y[i].d * f16_to_f32(x[i].d);
        sumf += isum as f32 * d;
    }
    sumf
}

pub fn vec_dot_tq1_0_q8_k(n: usize, x: &[BlockTQ1_0], y: &[BlockQ8K]) -> f32 {
    const QK: usize = 256;
    let nb = n / QK;
    assert_eq!(n % QK, 0);
    const POW3: [u8; 6] = [1, 3, 9, 27, 81, 243];
    let mut sumf = 0.0f32;
    for i in 0..nb {
        let mut isum = 0i32;
        // ggml decode (ggml-cpu/quants.c ggml_vec_dot_tq1_0_q8_K_generic):
        // the encoder packs 5 trits per qs byte in the fixed-point form
        // byte = ceil(q * 256 / 243), q <= 242 -- the decode is the
        // cascade xi = ((byte * 3^l mod 256) * 3) >> 8 (l-th trit,
        // most-significant first), NOT a raw base-3 %3//3 decomposition.
        // qs geometry: byte m of the 32-byte group covers elements
        // l*32 + m (group 0), then 160 + l*16 + m (16-byte group);
        // qh byte m covers elements 240 + l*4 + m. The old %3//3
        // little-endian consecutive decode was a translation bug (dot
        // 6.64 vs ggml -107.53; found by the C-vector oracle 2026-12-10).
        let mut j = 0;
        while j < 32 {
            for l in 0..5 {
                for m in 0..32 {
                    let q = x[i].qs[j + m].wrapping_mul(POW3[l]);
                    let xi = ((q as u16 * 3) >> 8) as i32;
                    isum += (xi - 1) * y[i].qs[j * 5 + l * 32 + m] as i32;
                }
            }
            j += 32;
        }
        while j < 48 {
            for l in 0..5 {
                for m in 0..16 {
                    let q = x[i].qs[j + m].wrapping_mul(POW3[l]);
                    let xi = ((q as u16 * 3) >> 8) as i32;
                    isum += (xi - 1) * y[i].qs[j * 5 + l * 16 + m] as i32;
                }
            }
            j += 16;
        }
        for l in 0..4 {
            for m in 0..4 {
                let q = x[i].qh[m].wrapping_mul(POW3[l]);
                let xi = ((q as u16 * 3) >> 8) as i32;
                isum += (xi - 1) * y[i].qs[240 + l * 4 + m] as i32;
            }
        }
        sumf += isum as f32 * (f16_to_f32(x[i].d) * y[i].d);
    }
    sumf
}

// -- IQ quants --------------------------------------------------------------

pub fn vec_dot_iq4_nl_q8_0(n: usize, x: &[BlockIQ4NL], y: &[BlockQ8_0]) -> f32 {
    use super::iq_tables::KVALUES_IQ4NL;
    const QK: usize = 32;
    let nb = n / QK;
    assert_eq!(n % QK, 0);
    let mut sumf = 0.0f32;
    for ib in 0..nb {
        let d = f16_to_f32(x[ib].d) * f16_to_f32(y[ib].d);
        let mut sumi1 = 0i32;
        let mut sumi2 = 0i32;
        for j in 0..QK / 2 {
            sumi1 += y[ib].qs[j] as i32 * KVALUES_IQ4NL[(x[ib].qs[j] & 0xF) as usize] as i32;
            sumi2 +=
                y[ib].qs[j + QK / 2] as i32 * KVALUES_IQ4NL[(x[ib].qs[j] >> 4) as usize] as i32;
        }
        sumf += d * (sumi1 + sumi2) as f32;
    }
    sumf
}

/// MXFP4 x Q8_0 dot, matching `ggml_vec_dot_mxfp4_q8_0_generic` op order
/// EXACTLY (quants.c @ 279ba5e9): `d = fp16(y.d) *
/// GGML_E8M0_TO_FP32_HALF(e)` -- ONE exact power-of-two product -- then
/// `sumf += d * (sumi1 + sumi2)`. Restructured 2026-12-10 (wave-1 step 4):
/// the old inline decode `from_bits(e << 23) * 0.5` plus a redundant
/// `e == 0 -> 0.0` branch reassociated the scale product and diverged from
/// ggml's half decode at the subnormal edge (ggml decodes e=0 as the
/// denormal pattern 2^-128; the old branch returned 0.0). The table decode
/// is the same `e8m0_to_f32_half` `dequantize_row_mxfp4` uses -- measured
/// 0 ulps on the C vectors both before (e ~ 124, no subnormal edge) and
/// after the restructure.
pub fn vec_dot_mxfp4_q8_0(n: usize, x: &[BlockMxfp4], y: &[BlockQ8_0]) -> f32 {
    use super::helpers::e8m0_to_f32_half;
    use super::iq_tables::KVALUES_MXFP4;
    const QK: usize = 32;
    let nb = n / QK;
    assert_eq!(n % QK, 0);
    let mut sumf = 0.0f32;
    for ib in 0..nb {
        let d = f16_to_f32(y[ib].d) * e8m0_to_f32_half(x[ib].e);
        let mut sumi1 = 0i32;
        let mut sumi2 = 0i32;
        for j in 0..QK / 2 {
            sumi1 += y[ib].qs[j] as i32 * KVALUES_MXFP4[(x[ib].qs[j] & 0xF) as usize] as i32;
            sumi2 +=
                y[ib].qs[j + QK / 2] as i32 * KVALUES_MXFP4[(x[ib].qs[j] >> 4) as usize] as i32;
        }
        sumf += d * (sumi1 + sumi2) as f32;
    }
    sumf
}

pub fn vec_dot_nvfp4_q8_0(n: usize, x: &[BlockNvfp4], y: &[BlockQ8_0]) -> f32 {
    use super::helpers::ue4m3_to_f32;
    use super::iq_tables::KVALUES_MXFP4;
    const QK: usize = 64;
    const SUB: usize = 16;
    let nb = n / QK;
    assert_eq!(n % QK, 0);
    let mut sumf = 0.0f32;
    for ib in 0..nb {
        for s_idx in 0..4usize {
            let ue4m3_byte = x[ib].d[s_idx];
            let d_sub = ue4m3_to_f32(ue4m3_byte);
            let q8_block = s_idx / 2;
            let q8_off = (s_idx % 2) * SUB;
            let dy = f16_to_f32(y[2 * ib + q8_block].d);
            let mut sumi_lo = 0i32;
            let mut sumi_hi = 0i32;
            for j in 0..SUB / 2 {
                let qv = x[ib].qs[s_idx * (SUB / 2) + j];
                sumi_lo += y[2 * ib + q8_block].qs[q8_off + j] as i32
                    * KVALUES_MXFP4[(qv & 0xF) as usize] as i32;
                sumi_hi += y[2 * ib + q8_block].qs[q8_off + j + SUB / 2] as i32
                    * KVALUES_MXFP4[(qv >> 4) as usize] as i32;
            }
            sumf += dy * d_sub * (sumi_lo + sumi_hi) as f32;
        }
    }
    sumf
}

pub fn vec_dot_q1_0_q8_0(n: usize, x: &[BlockQ1_0], y: &[BlockQ8_0]) -> f32 {
    const QK: usize = 128; // Q1_0 block = 128 elements, spans 4 Q8_0 blocks
    let nb = n / QK;
    assert_eq!(n % QK, 0);
    let mut sumf = 0.0f32;
    for i in 0..nb {
        let d0 = f16_to_f32(x[i].d);
        let mut sumi = 0.0f32;
        for k in 0..4 {
            let yb = &y[i * 4 + k];
            let d1 = f16_to_f32(yb.d);
            let mut sumi_block = 0i32;
            let bits = &x[i].qs[k * 4..k * 4 + 4];
            let mut q8_idx = 0usize;
            for b in 0..4u8 {
                let mask = bits[b as usize];
                for bit in 0..8u8 {
                    let sign = if (mask >> bit) & 1 == 1 { 1i32 } else { -1 };
                    sumi_block += sign * yb.qs[q8_idx] as i32;
                    q8_idx += 1;
                }
            }
            sumi += d1 * sumi_block as f32;
        }
        sumf += d0 * sumi;
    }
    sumf
}

fn grid_u64_bytes(grid: &[u64], idx: usize) -> [u8; 8] {
    grid[idx].to_le_bytes()
}

fn grid_u32_bytes(grid: &[u32], idx: usize) -> [u8; 4] {
    grid[idx].to_le_bytes()
}

pub fn vec_dot_iq2_xxs_q8_k(n: usize, x: &[BlockIQ2XXS], y: &[BlockQ8K]) -> f32 {
    use super::iq_tables::*;
    const QK: usize = 256;
    let nb = n / QK;
    assert_eq!(n % QK, 0);
    let mut sumf = 0.0f32;
    for i in 0..nb {
        let d = f16_to_f32(x[i].d) * y[i].d;
        let q2 = &x[i].qs;
        let q8 = &y[i].qs;
        let mut bsum = 0i32;
        let mut q8_idx = 0usize;
        for ib32 in 0..QK / 32 {
            let aux32_0 = q2[ib32 * 4] as u32 | ((q2[ib32 * 4 + 1] as u32) << 16);
            let aux32_1 = q2[ib32 * 4 + 2] as u32 | ((q2[ib32 * 4 + 3] as u32) << 16);
            // the four bytes of aux32_0 ONLY (llama.cpp's
            // (const uint8_t*)aux32 -- aux8[2..4] are aux32_0's bits
            // 16..31, NOT aux32_1's low bytes). The pre-IQ-3 form read
            // aux32_1's low bytes here -- a silent per-element corruption
            // on every stock IQ2_XXS dot since the translation, caught by
            // driver_grid_band_table's tiled-vs-stock band (the IQ-0
            // tile proptest had pinned the TILE against the _generic, so
            // the tiled arm was the CORRECT side); no C-vector covers the
            // registry row (the recorded oracle gap).
            let aux8 = [
                (aux32_0 & 0xFF) as u8,
                ((aux32_0 >> 8) & 0xFF) as u8,
                ((aux32_0 >> 16) & 0xFF) as u8,
                ((aux32_0 >> 24) & 0xFF) as u8,
            ];
            let ls = 2 * ((aux32_1 >> 28) as i32) + 1;
            let mut sumi = 0i32;
            for l in 0..4 {
                let grid = grid_u64_bytes(&IQ2XXS_GRID, aux8[l] as usize);
                let sign_bits = KSIGNS_IQ2XS[((aux32_1 >> (7 * l as u32)) & 127) as usize];
                for j in 0..8 {
                    let sign = if sign_bits & KMASK_IQ2XS[j] != 0 {
                        -1i32
                    } else {
                        1
                    };
                    sumi += grid[j] as i32 * q8[q8_idx + j] as i32 * sign;
                }
                q8_idx += 8;
            }
            bsum += sumi * ls;
        }
        sumf += d * bsum as f32;
    }
    0.125 * sumf
}

pub fn vec_dot_iq2_xs_q8_k(n: usize, x: &[BlockIQ2XS], y: &[BlockQ8K]) -> f32 {
    use super::iq_tables::*;
    const QK: usize = 256;
    let nb = n / QK;
    assert_eq!(n % QK, 0);
    let mut sumf = 0.0f32;
    for i in 0..nb {
        let d = f16_to_f32(x[i].d) * y[i].d;
        let q2 = &x[i].qs;
        let sc = &x[i].scales;
        let q8 = &y[i].qs;
        let mut bsum = 0i32;
        let mut q8_idx = 0usize;
        for ib32 in 0..QK / 32 {
            let ls1 = (2 * (sc[ib32] & 0xF) + 1) as i32;
            let ls2 = (2 * (sc[ib32] >> 4) + 1) as i32;
            let mut sumi = 0i32;
            for l in 0..2 {
                let grid = grid_u64_bytes(&IQ2XS_GRID, (q2[ib32 * 4 + l] & 511) as usize);
                let sign_bits = KSIGNS_IQ2XS[(q2[ib32 * 4 + l] >> 9) as usize];
                for j in 0..8 {
                    let sign = if sign_bits & KMASK_IQ2XS[j] != 0 {
                        -1i32
                    } else {
                        1
                    };
                    sumi += grid[j] as i32 * q8[q8_idx + j] as i32 * sign;
                }
                q8_idx += 8;
            }
            bsum += sumi * ls1;
            sumi = 0;
            for l in 2..4 {
                let grid = grid_u64_bytes(&IQ2XS_GRID, (q2[ib32 * 4 + l] & 511) as usize);
                let sign_bits = KSIGNS_IQ2XS[(q2[ib32 * 4 + l] >> 9) as usize];
                for j in 0..8 {
                    let sign = if sign_bits & KMASK_IQ2XS[j] != 0 {
                        -1i32
                    } else {
                        1
                    };
                    sumi += grid[j] as i32 * q8[q8_idx + j] as i32 * sign;
                }
                q8_idx += 8;
            }
            bsum += sumi * ls2;
        }
        sumf += d * bsum as f32;
    }
    0.125 * sumf
}

pub fn vec_dot_iq2_s_q8_k(n: usize, x: &[BlockIQ2S], y: &[BlockQ8K]) -> f32 {
    use super::iq_tables::*;
    const QK: usize = 256;
    let nb = n / QK;
    assert_eq!(n % QK, 0);
    let mut sumf = 0.0f32;
    for i in 0..nb {
        let d = f16_to_f32(x[i].d) * y[i].d;
        let q8 = &y[i].qs;
        let qs = &x[i].qs;
        let qh = &x[i].qh;
        let signs = &qs[QK / 8..]; // signs start at qs + QK/8 = qs + 32

        let mut bsum = 0i32;
        let mut q8_idx = 0usize;
        let mut qs_idx = 0usize;
        let mut signs_idx = 0usize;
        for ib32 in 0..QK / 32 {
            let ls1 = (1 + 2 * (x[i].scales[ib32] & 0xF)) as i32;
            let ls2 = (1 + 2 * (x[i].scales[ib32] >> 4)) as i32;
            let mut sumi1 = 0i32;
            let mut sumi2 = 0i32;
            for l in 0..2usize {
                let grid_idx =
                    qs[qs_idx + l] as usize | ((qh[ib32] as usize) << (8 - 2 * l) & 0x300);
                let grid = grid_u64_bytes(&IQ2S_GRID, grid_idx);
                for j in 0..8 {
                    let sign = if signs[signs_idx + l] & KMASK_IQ2XS[j] != 0 {
                        -1i32
                    } else {
                        1
                    };
                    sumi1 += q8[q8_idx + j] as i32 * grid[j] as i32 * sign;
                }
                q8_idx += 8;
            }
            for l in 2..4usize {
                let grid_idx =
                    qs[qs_idx + l] as usize | ((qh[ib32] as usize) << (8 - 2 * l) & 0x300);
                let grid = grid_u64_bytes(&IQ2S_GRID, grid_idx);
                for j in 0..8 {
                    let sign = if signs[signs_idx + l] & KMASK_IQ2XS[j] != 0 {
                        -1i32
                    } else {
                        1
                    };
                    sumi2 += q8[q8_idx + j] as i32 * grid[j] as i32 * sign;
                }
                q8_idx += 8;
            }
            bsum += ls1 * sumi1 + ls2 * sumi2;
            qs_idx += 4;
            signs_idx += 4;
        }
        sumf += d * bsum as f32;
    }
    0.125 * sumf
}

pub fn vec_dot_iq3_xxs_q8_k(n: usize, x: &[BlockIQ3XXS], y: &[BlockQ8K]) -> f32 {
    use super::iq_tables::*;
    const QK: usize = 256;
    let nb = n / QK;
    assert_eq!(n % QK, 0);
    let mut sumf = 0.0f32;
    for i in 0..nb {
        let d = f16_to_f32(x[i].d) * y[i].d;
        let q3 = &x[i].qs[..QK / 4]; // first 64 bytes are grid indices
        let gas = &x[i].qs[QK / 4..]; // remaining bytes are scales+signs
        let q8 = &y[i].qs;
        let mut bsum = 0i32;
        let mut q8_idx = 0usize;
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
            let ls = (2 * (aux32 >> 28) + 1) as i32;
            let mut sumi = 0i32;
            for l in 0..4 {
                let grid1 = grid_u32_bytes(&IQ3XXS_GRID, q3[q3_idx + 2 * l] as usize);
                let grid2 = grid_u32_bytes(&IQ3XXS_GRID, q3[q3_idx + 2 * l + 1] as usize);
                let sign_bits = KSIGNS_IQ2XS[((aux32 >> (7 * l as u32)) & 127) as usize];
                for j in 0..4 {
                    let sign1 = if sign_bits & KMASK_IQ2XS[j] != 0 {
                        -1i32
                    } else {
                        1
                    };
                    let sign2 = if sign_bits & KMASK_IQ2XS[j + 4] != 0 {
                        -1i32
                    } else {
                        1
                    };
                    sumi += grid1[j] as i32 * q8[q8_idx + j] as i32 * sign1;
                    sumi += grid2[j] as i32 * q8[q8_idx + j + 4] as i32 * sign2;
                }
                q8_idx += 8;
            }
            q3_idx += 8;
            bsum += sumi * ls;
        }
        sumf += d * bsum as f32;
    }
    0.25 * sumf
}

pub fn vec_dot_iq3_s_q8_k(n: usize, x: &[BlockIQ3S], y: &[BlockQ8K]) -> f32 {
    use super::iq_tables::*;
    const QK: usize = 256;
    let nb = n / QK;
    assert_eq!(n % QK, 0);
    let mut sumf = 0.0f32;
    for i in 0..nb {
        let d = f16_to_f32(x[i].d) * y[i].d;
        let qs = &x[i].qs;
        let qh = &x[i].qh;
        let signs = &x[i].signs;
        let q8 = &y[i].qs;
        let mut bsum = 0i32;
        let mut q8_idx = 0usize;
        let mut qs_idx = 0usize;
        let mut signs_idx = 0usize;
        for ib32 in (0..QK / 32).step_by(2) {
            let ls1 = (2 * (x[i].scales[ib32 / 2] & 0xF) + 1) as i32;
            let ls2 = (2 * (x[i].scales[ib32 / 2] >> 4) + 1) as i32;
            let mut sumi = 0i32;
            for l in 0..4 {
                let idx1 = qs[qs_idx + 2 * l] as usize | ((qh[ib32] as usize) << (8 - 2 * l) & 256);
                let idx2 =
                    qs[qs_idx + 2 * l + 1] as usize | ((qh[ib32] as usize) << (7 - 2 * l) & 256);
                let grid1 = grid_u32_bytes(&IQ3S_GRID, idx1);
                let grid2 = grid_u32_bytes(&IQ3S_GRID, idx2);
                for j in 0..4 {
                    let sign1 = if signs[signs_idx + l] & KMASK_IQ2XS[j] != 0 {
                        -1i32
                    } else {
                        1
                    };
                    let sign2 = if signs[signs_idx + l] & KMASK_IQ2XS[j + 4] != 0 {
                        -1i32
                    } else {
                        1
                    };
                    sumi += grid1[j] as i32 * q8[q8_idx + j] as i32 * sign1;
                    sumi += grid2[j] as i32 * q8[q8_idx + j + 4] as i32 * sign2;
                }
                q8_idx += 8;
            }
            qs_idx += 8;
            signs_idx += 4;
            bsum += sumi * ls1;
            sumi = 0;
            for l in 0..4 {
                let idx1 =
                    qs[qs_idx + 2 * l] as usize | ((qh[ib32 + 1] as usize) << (8 - 2 * l) & 256);
                let idx2 = qs[qs_idx + 2 * l + 1] as usize
                    | ((qh[ib32 + 1] as usize) << (7 - 2 * l) & 256);
                let grid1 = grid_u32_bytes(&IQ3S_GRID, idx1);
                let grid2 = grid_u32_bytes(&IQ3S_GRID, idx2);
                for j in 0..4 {
                    let sign1 = if signs[signs_idx + l] & KMASK_IQ2XS[j] != 0 {
                        -1i32
                    } else {
                        1
                    };
                    let sign2 = if signs[signs_idx + l] & KMASK_IQ2XS[j + 4] != 0 {
                        -1i32
                    } else {
                        1
                    };
                    sumi += grid1[j] as i32 * q8[q8_idx + j] as i32 * sign1;
                    sumi += grid2[j] as i32 * q8[q8_idx + j + 4] as i32 * sign2;
                }
                q8_idx += 8;
            }
            qs_idx += 8;
            signs_idx += 4;
            bsum += sumi * ls2;
        }
        sumf += d * bsum as f32;
    }
    sumf
}

pub fn vec_dot_iq1_s_q8_k(n: usize, x: &[BlockIQ1S], y: &[BlockQ8K]) -> f32 {
    use super::iq_tables::*;
    const QK: usize = 256;
    let nb = n / QK;
    assert_eq!(n % QK, 0);
    let mut sumf = 0.0f32;
    for i in 0..nb {
        let q8 = &y[i].qs;
        let qs = &x[i].qs;
        let qh = &x[i].qh;
        let mut sumi = 0i32;
        let mut sumi1 = 0i32;
        let mut q8_idx = 0usize;
        let mut qs_idx = 0usize;
        for ib in 0..QK / 32 {
            let ls = (2 * ((qh[ib] >> 12) & 7) + 1) as i32;
            let delta: i32 = if qh[ib] & 0x8000 != 0 { -1 } else { 1 };
            let mut lsum = 0i32;
            for l in 0..4 {
                let grid_idx =
                    qs[qs_idx + l] as usize | (((qh[ib] >> (3 * l as u16)) & 7) as usize) << 8;
                let grid = grid_u64_bytes(&IQ1S_GRID, grid_idx);
                for j in 0..8 {
                    lsum += q8[q8_idx + j] as i32 * grid[j] as i8 as i32;
                }
                q8_idx += 8;
            }
            sumi += ls * lsum;
            sumi1 += ls * delta * (y[i].bsums[2 * ib] as i32 + y[i].bsums[2 * ib + 1] as i32);
            qs_idx += 4;
        }
        sumf += f16_to_f32(x[i].d) * y[i].d * (sumi as f32 + IQ1S_DELTA * sumi1 as f32);
    }
    sumf
}

pub fn vec_dot_iq1_m_q8_k(n: usize, x: &[BlockIQ1M], y: &[BlockQ8K]) -> f32 {
    use super::iq_tables::*;
    const QK: usize = 256;
    let nb = n / QK;
    assert_eq!(n % QK, 0);
    let mut sumf = 0.0f32;
    for i in 0..nb {
        let q8 = &y[i].qs;
        let qs = &x[i].qs;
        let qh = &x[i].qh;
        let sc = &x[i].scales;

        // reconstruct f16 scale from packed scales bytes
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
        let scale_d = f16_to_f32(scale_bits);

        let mut sumi1 = 0i32;
        let mut sumi2 = 0i32;
        let mut q8_idx = 0usize;
        let mut qs_idx = 0usize;
        let mut qh_idx = 0usize;
        for ib in 0..QK / 32 {
            let delta = [
                if qh[qh_idx] & 0x08 != 0 { -1i32 } else { 1 },
                if qh[qh_idx] & 0x80 != 0 { -1i32 } else { 1 },
                if qh[qh_idx + 1] & 0x08 != 0 { -1i32 } else { 1 },
                if qh[qh_idx + 1] & 0x80 != 0 { -1i32 } else { 1 },
            ];
            let mut sum1 = [0i32; 2];
            let mut sum2 = [0i32; 2];
            for l in 0..4usize {
                let grid_idx = qs[qs_idx + l] as usize
                    | (((qh[qh_idx + l / 2] as u16) << (8 - 4 * (l % 2) as u16)) & 0x700) as usize;
                let grid = grid_u64_bytes(&IQ1S_GRID, grid_idx);
                let mut lsum1 = 0i32;
                let mut lsum2 = 0i32;
                for j in 0..8 {
                    lsum1 += q8[q8_idx + j] as i32 * grid[j] as i8 as i32;
                    lsum2 += q8[q8_idx + j] as i32;
                }
                q8_idx += 8;
                sum1[l / 2] += lsum1;
                sum2[l / 2] += lsum2 * delta[l];
            }

            let ls1 = (2 * ((sc16[ib / 2] >> (6 * (ib % 2))) & 0x7) + 1) as i32;
            let ls2 = (2 * ((sc16[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1) as i32;

            sumi1 += sum1[0] * ls1 + sum1[1] * ls2;
            sumi2 += sum2[0] * ls1 + sum2[1] * ls2;
            qs_idx += 4;
            qh_idx += 2;
        }
        sumf += scale_d * y[i].d * (sumi1 as f32 + IQ1M_DELTA * sumi2 as f32);
    }
    sumf
}

pub fn vec_dot_iq4_xs_q8_k(n: usize, x: &[BlockIQ4XS], y: &[BlockQ8K]) -> f32 {
    use super::iq_tables::KVALUES_IQ4NL;
    const QK: usize = 256;
    let nb = n / QK;
    assert_eq!(n % QK, 0);
    let mut sumf = 0.0f32;
    for ibl in 0..nb {
        let d4d8 = f16_to_f32(x[ibl].d) * y[ibl].d;
        let mut h = x[ibl].scales_h;
        let qs = &x[ibl].qs;
        let q8 = &y[ibl].qs;
        let mut qs_idx = 0usize;
        let mut q8_idx = 0usize;
        for ib in (0..QK / 32).step_by(2) {
            let ls1 = ((x[ibl].scales_l[ib / 2] & 0xF) | ((h << 4) as u8 & 0x30)) as i32;
            let ls2 = ((x[ibl].scales_l[ib / 2] >> 4) | ((h << 2) as u8 & 0x30)) as i32;
            h >>= 4;
            let d1 = d4d8 * (ls1 - 32) as f32;
            let d2 = d4d8 * (ls2 - 32) as f32;
            let mut sumi1 = 0i32;
            let mut sumi2 = 0i32;
            for j in 0..16 {
                sumi1 +=
                    q8[q8_idx + j] as i32 * KVALUES_IQ4NL[(qs[qs_idx + j] & 0xF) as usize] as i32;
                sumi2 += q8[q8_idx + j + 16] as i32
                    * KVALUES_IQ4NL[(qs[qs_idx + j] >> 4) as usize] as i32;
            }
            sumf += d1 * (sumi1 + sumi2) as f32;
            qs_idx += 16;
            q8_idx += 32;
            sumi1 = 0;
            sumi2 = 0;
            for j in 0..16 {
                sumi1 +=
                    q8[q8_idx + j] as i32 * KVALUES_IQ4NL[(qs[qs_idx + j] & 0xF) as usize] as i32;
                sumi2 += q8[q8_idx + j + 16] as i32
                    * KVALUES_IQ4NL[(qs[qs_idx + j] >> 4) as usize] as i32;
            }
            sumf += d2 * (sumi1 + sumi2) as f32;
            qs_idx += 16;
            q8_idx += 32;
        }
    }
    sumf
}

// -- Raw-byte interface for type-erased dispatch ----------------------------

/// Cast the first `nb` blocks' worth of a raw byte buffer to a typed block
/// slice -- the ONE unsafe location of the dispatcher (the seam a Tier-A
/// idiomatic twin must preserve). The `dequantize::cast_blocks_aligned`
/// pattern (wave-1 step 2) applied to the vec_dot side (wave-1 step 4);
/// shared with mul_mat's `vec_dot_best` seam since wave-1 step 10.
pub(super) fn cast_blocks<T: Copy>(bytes: &[u8], nb: usize) -> &[T] {
    assert!(bytes.len() >= nb * std::mem::size_of::<T>());
    // SAFETY: every Block* type is #[repr(C)] with no padding (blocks.rs
    // assert_block_size! pins size_of::<Block>() == BLOCK_*_SIZE at compile
    // time, so a padding hole would fail the build), the assert above proves
    // nb * size_of::<T>() bytes are in bounds (the raw from_raw_parts forms
    // previously constructed the slice WITHOUT this check -- a short buffer
    // was UB, now it is a clean panic), and callers pass GGUF tensor data or
    // heap row buffers whose base pointers are at least align_of::<T>()-
    // aligned (GGUF tensors are >= 32-byte aligned; Vec/malloc buffers are
    // >= 16-byte aligned at offset 0 of the passed slice; every Block*'s
    // alignment is <= 4). Every byte inside a block is covered by the dot
    // loops' fixed-size field reads.
    unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const T, nb) }
}

pub fn vec_dot(n: usize, result: &mut f32, vx: &[u8], vy: &[u8], weight_type: super::GgmlType) {
    use super::GgmlType::*;
    match weight_type {
        Q4_0 => {
            let x = cast_blocks::<BlockQ4_0>(vx, n / 32);
            let y = cast_blocks::<BlockQ8_0>(vy, n / 32);
            *result = vec_dot_q4_0_q8_0(n, x, y);
        }
        Q4_1 => {
            let x = cast_blocks::<BlockQ4_1>(vx, n / 32);
            let y = cast_blocks::<BlockQ8_1>(vy, n / 32);
            *result = vec_dot_q4_1_q8_1(n, x, y);
        }
        Q5_0 => {
            let x = cast_blocks::<BlockQ5_0>(vx, n / 32);
            let y = cast_blocks::<BlockQ8_0>(vy, n / 32);
            *result = vec_dot_q5_0_q8_0(n, x, y);
        }
        Q5_1 => {
            let x = cast_blocks::<BlockQ5_1>(vx, n / 32);
            let y = cast_blocks::<BlockQ8_1>(vy, n / 32);
            *result = vec_dot_q5_1_q8_1(n, x, y);
        }
        Q8_0 => {
            let x = cast_blocks::<BlockQ8_0>(vx, n / 32);
            let y = cast_blocks::<BlockQ8_0>(vy, n / 32);
            *result = vec_dot_q8_0_q8_0(n, x, y);
        }
        Q4K => {
            let x = cast_blocks::<BlockQ4K>(vx, n / 256);
            let y = cast_blocks::<BlockQ8K>(vy, n / 256);
            *result = vec_dot_q4_k_q8_k(n, x, y);
        }
        Q6K => {
            let x = cast_blocks::<BlockQ6K>(vx, n / 256);
            let y = cast_blocks::<BlockQ8K>(vy, n / 256);
            *result = vec_dot_q6_k_q8_k(n, x, y);
        }
        Q2K => {
            let x = cast_blocks::<BlockQ2K>(vx, n / 256);
            let y = cast_blocks::<BlockQ8K>(vy, n / 256);
            *result = vec_dot_q2_k_q8_k(n, x, y);
        }
        Q2_0 => {
            // activations are Q8_0: n/32 blocks (two per Q2_0 block)
            let y = cast_blocks::<BlockQ8_0>(vy, n / 32);
            *result = vec_dot_q2_0_q8_0(n, vx, y);
        }
        Q3K => {
            let x = cast_blocks::<BlockQ3K>(vx, n / 256);
            let y = cast_blocks::<BlockQ8K>(vy, n / 256);
            *result = vec_dot_q3_k_q8_k(n, x, y);
        }
        Q5K => {
            let x = cast_blocks::<BlockQ5K>(vx, n / 256);
            let y = cast_blocks::<BlockQ8K>(vy, n / 256);
            *result = vec_dot_q5_k_q8_k(n, x, y);
        }
        TQ2_0 => {
            let x =
                cast_blocks::<BlockTQ2_0>(vx, n / 256);
            let y = cast_blocks::<BlockQ8K>(vy, n / 256);
            *result = vec_dot_tq2_0_q8_k(n, x, y);
        }
        TQ1_0 => {
            let x =
                cast_blocks::<BlockTQ1_0>(vx, n / 256);
            let y = cast_blocks::<BlockQ8K>(vy, n / 256);
            *result = vec_dot_tq1_0_q8_k(n, x, y);
        }
        IQ4NL => {
            let x = cast_blocks::<BlockIQ4NL>(vx, n / 32);
            let y = cast_blocks::<BlockQ8_0>(vy, n / 32);
            *result = vec_dot_iq4_nl_q8_0(n, x, y);
        }
        IQ4XS => {
            let x =
                cast_blocks::<BlockIQ4XS>(vx, n / 256);
            let y = cast_blocks::<BlockQ8K>(vy, n / 256);
            *result = vec_dot_iq4_xs_q8_k(n, x, y);
        }
        IQ2XXS => {
            let x =
                cast_blocks::<BlockIQ2XXS>(vx, n / 256);
            let y = cast_blocks::<BlockQ8K>(vy, n / 256);
            *result = vec_dot_iq2_xxs_q8_k(n, x, y);
        }
        IQ2XS => {
            let x =
                cast_blocks::<BlockIQ2XS>(vx, n / 256);
            let y = cast_blocks::<BlockQ8K>(vy, n / 256);
            *result = vec_dot_iq2_xs_q8_k(n, x, y);
        }
        IQ2S => {
            let x = cast_blocks::<BlockIQ2S>(vx, n / 256);
            let y = cast_blocks::<BlockQ8K>(vy, n / 256);
            *result = vec_dot_iq2_s_q8_k(n, x, y);
        }
        IQ3XXS => {
            let x =
                cast_blocks::<BlockIQ3XXS>(vx, n / 256);
            let y = cast_blocks::<BlockQ8K>(vy, n / 256);
            *result = vec_dot_iq3_xxs_q8_k(n, x, y);
        }
        IQ3S => {
            let x = cast_blocks::<BlockIQ3S>(vx, n / 256);
            let y = cast_blocks::<BlockQ8K>(vy, n / 256);
            *result = vec_dot_iq3_s_q8_k(n, x, y);
        }
        IQ1S => {
            let x = cast_blocks::<BlockIQ1S>(vx, n / 256);
            let y = cast_blocks::<BlockQ8K>(vy, n / 256);
            *result = vec_dot_iq1_s_q8_k(n, x, y);
        }
        IQ1M => {
            let x = cast_blocks::<BlockIQ1M>(vx, n / 256);
            let y = cast_blocks::<BlockQ8K>(vy, n / 256);
            *result = vec_dot_iq1_m_q8_k(n, x, y);
        }
        MXFP4 => {
            let x = cast_blocks::<BlockMxfp4>(vx, n / 32);
            let y = cast_blocks::<BlockQ8_0>(vy, n / 32);
            *result = vec_dot_mxfp4_q8_0(n, x, y);
        }
        NVFP4 => {
            let x = cast_blocks::<BlockNvfp4>(vx, n / 64);
            let y = cast_blocks::<BlockQ8_0>(vy, n / 32);
            *result = vec_dot_nvfp4_q8_0(n, x, y);
        }
        Q1_0 => {
            let x = cast_blocks::<BlockQ1_0>(vx, n / 128);
            let y = cast_blocks::<BlockQ8_0>(vy, n / 32);
            *result = vec_dot_q1_0_q8_0(n, x, y);
        }
        _ => unimplemented!("vec_dot not implemented for {}", weight_type.name()),
    }
}

// -- VerifiedEquivalent: the bit-exact crossval row ----------------------------
//
// The CpuPagedAttention precedent (kernels/src/attention.rs): a
// max_relative_error() of 0.0 cites EXTERNAL bit-exactness evidence, not a
// numerical tolerance. Here the evidence is the C-vector cross-validation
// (tests-ggml/, generated by run_crossval.sh against real llama.cpp): the
// scalar registry vec_dot is bit-identical (measured ulps=0 on every
// generated vector, single-block and multi-block) to ggml's own SCALAR
// GENERIC vec_dot kernels for the formats listed in COVERED -- the
// deterministic integer sub-computation plus the identical f32
// accumulation order. The crossval gate is bit-exact-only for these arms;
// a regenerated vector that disagrees by even one ulp fails it.

/// Reference-side marker: ggml's own scalar generic vec_dot kernels
/// (libggml-cpu), executed by tests-ggml/gen_test_vectors.c to produce the
/// C reference vectors. Not a Rust implementor -- the crossval vectors
/// carry its outputs.
pub struct GgmlGenericVecDot;

/// The scalar registry dispatcher (`vec_dot` above), restricted to the
/// formats the C-vector cross-validation proves bit-exact against
/// [`GgmlGenericVecDot`]. Dispatching any other format through this type
/// is outside the admitted claim and panics (fail-closed).
pub struct ScalarVecDotRegistry;

impl ScalarVecDotRegistry {
    /// Formats with bit-exact C-vector crossval evidence
    /// (tests-ggml vectors + the `crossval` test module in this file).
    pub const COVERED: [super::GgmlType; 17] = [
        super::GgmlType::Q4_0,
        super::GgmlType::Q8_0,
        super::GgmlType::Q4K,
        super::GgmlType::Q5K,
        super::GgmlType::Q6K,
        super::GgmlType::Q2K,
        super::GgmlType::Q3K,
        // Ternary set (wave-1 step 3, 2026-12-10): the TQ2_0/TQ1_0 dots
        // were mapping bugs and the Q2_0 dot a 1-ulp reassociation until
        // the oracle landed -- all three now measure ulps=0 single-block
        // AND multi-block vs the ggml scalar generics.
        super::GgmlType::Q2_0,
        super::GgmlType::TQ2_0,
        super::GgmlType::TQ1_0,
        // Legacy scalar-only basic quants + micro-FP (wave-1 step 4,
        // 2026-12-10): Q5_1 measured 1 ulp before the epilogue
        // restructure (the `(dx*dy)*sumi` reassociation class); Q4_1/Q5_0
        // measured 0 ulps but carried the same class and were restructured
        // for Tier-A faithfulness; MXFP4/NVFP4 required only the
        // e8m0-decode mirror fix / no change at all.
        super::GgmlType::Q4_1,
        super::GgmlType::Q5_0,
        super::GgmlType::Q5_1,
        super::GgmlType::MXFP4,
        super::GgmlType::NVFP4,
        // The IQ LUT formats (the decode leg, 2026-12-10): the dot vectors
        // landed with this round (single-block + mb, the oracle extension
        // the IQ-0 spike deferred) and measure ulps=0 vs ggml's scalar
        // generics -- the same admission the dequant vectors carried since
        // phase-0, now on the dot side.
        super::GgmlType::IQ4NL,
        super::GgmlType::IQ4XS,
    ];

    pub fn vec_dot(
        &self,
        n: usize,
        result: &mut f32,
        vx: &[u8],
        vy: &[u8],
        weight_type: super::GgmlType,
    ) {
        assert!(
            Self::COVERED.contains(&weight_type),
            "ScalarVecDotRegistry: {weight_type:?} has no bit-exact crossval evidence \
             (covered: Q4_0/Q8_0/Q4_K/Q5_K/Q6_K/Q2_K/Q3_K/Q2_0/TQ2_0/TQ1_0/\
             Q4_1/Q5_0/Q5_1/MXFP4/NVFP4/IQ4_NL/IQ4_XS)"
        );
        vec_dot(n, result, vx, vy, weight_type)
    }
}

impl crate::VerifiedEquivalent<GgmlGenericVecDot> for ScalarVecDotRegistry {
    /// Bit-exact (measured ulps=0 vs ggml's scalar generic kernels on every
    /// C-vector, single-block and multi-block). The 0.0 bound cites the
    /// crossval evidence for the deterministic arithmetic, NOT a numerical
    /// tolerance -- the CpuPagedAttention pattern. It is scoped to COVERED;
    /// the SIMD fast paths (vec_dot_avx2) are a different, reassociation
    /// class and are NOT covered by this claim -- they carry their own
    /// Tier-B rows there (Avx2VecDotQ4_0Q8_0 / Avx2VecDotQ8_0Q8_0,
    /// regression-band bounds + constructed counterexamples).
    fn max_relative_error() -> f64 {
        0.0
    }
    fn proof_name() -> &'static str {
        "crossval:ggml_crossval_dot_q4_0 + crossval:ggml_crossval_dot_q4_0_mb + \
         crossval:ggml_crossval_dot_q8_0 + crossval:ggml_crossval_dot_q4k + \
         crossval:ggml_crossval_dot_q4k_mb + crossval:ggml_crossval_dot_q5k + \
         crossval:ggml_crossval_dot_q5k_mb + crossval:ggml_crossval_dot_q6k + \
         crossval:ggml_crossval_dot_q6k_mb + crossval:ggml_crossval_dot_q2k + \
         crossval:ggml_crossval_dot_q3k + crossval:ggml_crossval_dot_q2_0 + \
         crossval:ggml_crossval_dot_q2_0_mb + crossval:ggml_crossval_dot_tq2_0 + \
         crossval:ggml_crossval_dot_tq2_0_mb + crossval:ggml_crossval_dot_tq1_0 + \
         crossval:ggml_crossval_dot_tq1_0_mb + crossval:ggml_crossval_dot_q4_1 + \
         crossval:ggml_crossval_dot_q4_1_mb + crossval:ggml_crossval_dot_q5_0 + \
         crossval:ggml_crossval_dot_q5_0_mb + crossval:ggml_crossval_dot_q5_1 + \
         crossval:ggml_crossval_dot_q5_1_mb + crossval:ggml_crossval_dot_mxfp4 + \
         crossval:ggml_crossval_dot_mxfp4_mb + crossval:ggml_crossval_dot_nvfp4 + \
         crossval:ggml_crossval_dot_nvfp4_mb + crossval:ggml_crossval_dot_iq4nl + \
         crossval:ggml_crossval_dot_iq4nl_mb + crossval:ggml_crossval_dot_iq4xs + \
         crossval:ggml_crossval_dot_iq4xs_mb"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }
}

#[cfg(test)]
mod tests {
    use super::super::dequantize::{dequantize_row_q4_0, dequantize_row_q4_k, dequantize_row_q6_k};
    use super::super::helpers::f32_to_f16;
    use super::super::quantize::{quantize_row_q8_0, quantize_row_q8_k};
    use super::*;

    fn f32_dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    #[test]
    fn q8_0_self_dot() {
        let src: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) / 16.0).collect();
        let mut blocks = vec![BlockQ8_0 { d: 0, qs: [0; 32] }];
        quantize_row_q8_0(&src, &mut blocks);
        let dot = vec_dot_q8_0_q8_0(32, &blocks, &blocks);
        let expected = {
            let d = f16_to_f32(blocks[0].d);
            let mut s = 0i32;
            for j in 0..32 {
                s += blocks[0].qs[j] as i32 * blocks[0].qs[j] as i32;
            }
            s as f32 * d * d
        };
        assert!(
            (dot - expected).abs() < 0.001,
            "dot={dot}, expected={expected}"
        );
    }

    /// Q5_K vec_dot vs the dequant reference (ggml-quants.c layout:
    /// element 64j+l takes bit 2j of qh[l], element 64j+32+l bit 2j+1).
    /// The dot previously read qh as element-indexed bits -- found via the
    /// qwen4 UD-Q4_K_M expert-down divergence ladder (norms inflated
    /// ~1.2x, [0] values wrong) while TEMPURA_QMM_F32 matched llama.cpp
    /// exactly. Q5K was never in the C cross-validation set.
    #[test]
    fn q5_k_dot_vs_dequant() {
        use super::super::dequantize::dequantize_row_q5_k;
        use super::super::helpers::{f16_to_f32, f32_to_f16};
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};
        let mut rng = StdRng::seed_from_u64(1234);

        let blk = BlockQ5K {
            d: f32_to_f16(0.75),
            dmin: f32_to_f16(0.5),
            scales: {
                let mut sc = [0u8; 12];
                for b in sc.iter_mut() {
                    *b = rng.random_range(0..63);
                }
                sc
            },
            qh: {
                let mut qh = [0u8; 32];
                for b in qh.iter_mut() {
                    *b = rng.random_range(0..=255);
                }
                qh
            },
            qs: {
                let mut qs = [0u8; 128];
                for b in qs.iter_mut() {
                    *b = rng.random_range(0..=255);
                }
                qs
            },
        };
        let mut deq = [0.0f32; 256];
        dequantize_row_q5_k(&[blk], &mut deq);

        let act: Vec<f32> = (0..256).map(|_| rng.random_range(-1.0..1.0)).collect();
        let mut q8 = [BlockQ8K {
            d: 0.0,
            qs: [0i8; 256],
            bsums: [0i16; 16],
        }];
        quantize_row_q8_k(&act, &mut q8);
        let dot = vec_dot_q5_k_q8_k(256, &[blk], &q8);

        let d = q8[0].d;
        let mut expected = 0.0f32;
        for i in 0..256 {
            expected += deq[i] * (q8[0].qs[i] as f32 * d);
        }
        assert!(
            (dot - expected).abs() < 0.02 * expected.abs().max(1.0),
            "q5_k dot={dot} expected~{expected}"
        );
    }

    #[test]
    fn q4_0_dot_vs_dequant() {
        let w_data = BlockQ4_0 {
            d: f32_to_f16(0.5),
            qs: [0x48; 16], // nibbles: 8 and 4 -> values 0 and -4
        };
        let mut w_f32 = [0.0f32; 32];
        dequantize_row_q4_0(&[w_data], &mut w_f32);

        let act: Vec<f32> = (0..32).map(|i| i as f32 / 32.0).collect();
        let mut act_q8 = vec![BlockQ8_0 { d: 0, qs: [0; 32] }];
        quantize_row_q8_0(&act, &mut act_q8);
        let mut act_f32 = [0.0f32; 32];
        super::super::dequantize::dequantize_row_q8_0(&act_q8, &mut act_f32);

        let ref_dot = f32_dot(&w_f32, &act_f32);
        let q_dot = vec_dot_q4_0_q8_0(32, &[w_data], &act_q8);
        let rel_err = if ref_dot.abs() > 0.001 {
            ((q_dot - ref_dot) / ref_dot).abs()
        } else {
            (q_dot - ref_dot).abs()
        };
        assert!(
            rel_err < 0.05,
            "q_dot={q_dot}, ref_dot={ref_dot}, rel_err={rel_err}"
        );
    }

    #[test]
    fn q4k_dot_vs_dequant() {
        // create a Q4K block with known values
        let w = BlockQ4K {
            d: f32_to_f16(1.0),
            dmin: f32_to_f16(0.0),
            scales: [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0], // scale=1 for first 4 groups, min=0
            qs: [0x11; 128],                              // all nibbles = 1
        };
        let mut w_f32 = [0.0f32; 256];
        dequantize_row_q4_k(&[w], &mut w_f32);

        let act: Vec<f32> = (0..256).map(|i| (i as f32 - 128.0) / 128.0).collect();
        let mut act_q8k = vec![BlockQ8K {
            d: 0.0,
            qs: [0i8; 256],
            bsums: [0i16; 16],
        }];
        quantize_row_q8_k(&act, &mut act_q8k);
        let mut act_f32 = [0.0f32; 256];
        for j in 0..256 {
            act_f32[j] = act_q8k[0].d * act_q8k[0].qs[j] as f32;
        }

        let ref_dot = f32_dot(&w_f32, &act_f32);
        let q_dot = vec_dot_q4_k_q8_k(256, &[w], &act_q8k);
        let rel_err = if ref_dot.abs() > 0.001 {
            ((q_dot - ref_dot) / ref_dot).abs()
        } else {
            (q_dot - ref_dot).abs()
        };
        assert!(
            rel_err < 0.1,
            "q_dot={q_dot}, ref_dot={ref_dot}, rel_err={rel_err}"
        );
    }

    #[test]
    fn q6k_dot_vs_dequant() {
        let w = BlockQ6K {
            ql: [0; 128],
            qh: [0; 64],
            scales: [1; 16],
            d: f32_to_f16(1.0),
        };
        let mut w_f32 = [0.0f32; 256];
        dequantize_row_q6_k(&[w], &mut w_f32);

        let act: Vec<f32> = (0..256).map(|i| (i as f32 - 128.0) / 128.0).collect();
        let mut act_q8k = vec![BlockQ8K {
            d: 0.0,
            qs: [0i8; 256],
            bsums: [0i16; 16],
        }];
        quantize_row_q8_k(&act, &mut act_q8k);
        let mut act_f32 = [0.0f32; 256];
        for j in 0..256 {
            act_f32[j] = act_q8k[0].d * act_q8k[0].qs[j] as f32;
        }

        let ref_dot = f32_dot(&w_f32, &act_f32);
        let q_dot = vec_dot_q6_k_q8_k(256, &[w], &act_q8k);
        let rel_err = if ref_dot.abs() > 0.001 {
            ((q_dot - ref_dot) / ref_dot).abs()
        } else {
            (q_dot - ref_dot).abs()
        };
        assert!(
            rel_err < 0.1,
            "q_dot={q_dot}, ref_dot={ref_dot}, rel_err={rel_err}"
        );
    }

    #[test]
    fn tq2_0_dot_identity() {
        // all trits = 1 (value = 0), dot should be ~0
        let w = BlockTQ2_0 {
            qs: [0x55; 64], // 0b01_01_01_01 = all trits 1 -> all values 0
            d: f32_to_f16(1.0),
        };
        let act: Vec<f32> = (0..256).map(|i| i as f32).collect();
        let mut act_q8k = vec![BlockQ8K {
            d: 0.0,
            qs: [0i8; 256],
            bsums: [0i16; 16],
        }];
        quantize_row_q8_k(&act, &mut act_q8k);
        let dot = vec_dot_tq2_0_q8_k(256, &[w], &act_q8k);
        assert!(dot.abs() < 0.01, "expected ~0, got {dot}");
    }
}

#[cfg(test)]
mod prop_tests {
    use super::super::helpers::f16_to_f32;
    use super::super::quantize::{quantize_row_q8_0, quantize_row_q8_k};
    use super::*;
    use proptest::prelude::*;

    /// Any finite f16 bit pattern (magnitude < 0x7C00), random sign: the
    /// scale decode is exact and the value-range bound checkable in f64.
    fn finite_f16_bits() -> impl Strategy<Value = u16> {
        (0u16..0x7C00, any::<bool>()).prop_map(|(m, neg)| if neg { m | 0x8000 } else { m })
    }

    fn act_row(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
            })
            .collect()
    }

    proptest! {
        /// Q2_0 value range: |dot| <= |d0| * (|d1_lo| + |d1_hi|) * 8192 --
        /// per half |sumi_block| <= 32 * 2 * 128 (code value <= 2, |q8| <=
        /// 127) -- the f32 scale-multiply property the integer provers
        /// cannot take. The activation scales come from the REAL
        /// quantizer (quantize overwrites d), read back after.
        #[test]
        fn prop_q2_0_dot_value_range(d0 in finite_f16_bits(), payload in [any::<u8>(); 16]) {
            let mut x = Vec::with_capacity(18);
            x.extend_from_slice(&d0.to_le_bytes());
            x.extend_from_slice(&payload);
            let act = act_row(64, 0xABCD);
            let mut q8 = vec![BlockQ8_0 { d: 0, qs: [0; 32] }; 2];
            quantize_row_q8_0(&act, &mut q8);
            let d1_abs: f64 = q8
                .iter()
                .map(|blk| (f16_to_f32(blk.d) as f64).abs())
                .sum();
            let dot = vec_dot_q2_0_q8_0(64, &x, &q8) as f64;
            let bound = (f16_to_f32(d0) as f64).abs() * d1_abs * 8192.0;
            prop_assert!(dot.abs() <= bound, "dot {dot} exceeds bound {bound}");
            prop_assert!(dot.is_finite());
        }

        /// TQ2_0 value range: per 256-block |isum| <= 256 * 2 * 127, one
        /// f32 scale product d16 * dy per block (dy = the real quantizer's
        /// super-block scale).
        #[test]
        fn prop_tq2_0_dot_value_range(d16 in finite_f16_bits(), payload in [any::<u8>(); 64]) {
            let x = [BlockTQ2_0 { qs: payload, d: d16 }];
            let act = act_row(256, 0x1234);
            let mut q8k = vec![BlockQ8K { d: 0.0, qs: [0i8; 256], bsums: [0i16; 16] }];
            quantize_row_q8_k(&act, &mut q8k);
            let dy = q8k[0].d as f64;
            let dot = vec_dot_tq2_0_q8_k(256, &x, &q8k) as f64;
            let bound = (f16_to_f32(d16) as f64).abs() * dy.abs() * 256.0 * 2.0 * 127.0;
            prop_assert!(dot.abs() <= bound, "dot {dot} exceeds bound {bound}");
            prop_assert!(dot.is_finite());
        }

        /// TQ1_0 value range: trits in {-1, 0, +1} -> per 256-block
        /// |isum| <= 256 * 127 (codes decoding to 0 contribute nothing).
        #[test]
        fn prop_tq1_0_dot_value_range(d16 in finite_f16_bits(), qs in [any::<u8>(); 48], qh in [any::<u8>(); 4]) {
            let x = [BlockTQ1_0 { qs, qh, d: d16 }];
            let act = act_row(256, 0x5678);
            let mut q8k = vec![BlockQ8K { d: 0.0, qs: [0i8; 256], bsums: [0i16; 16] }];
            quantize_row_q8_k(&act, &mut q8k);
            let dy = q8k[0].d as f64;
            let dot = vec_dot_tq1_0_q8_k(256, &x, &q8k) as f64;
            let bound = (f16_to_f32(d16) as f64).abs() * dy.abs() * 256.0 * 127.0;
            prop_assert!(dot.abs() <= bound, "dot {dot} exceeds bound {bound}");
            prop_assert!(dot.is_finite());
        }

        /// Q1_0 value range: signs +-1 -> per 32-element half
        /// |sumi_block| <= 32 * 127; four halves per weight block.
        #[test]
        fn prop_q1_0_dot_value_range(d0 in finite_f16_bits(), payload in [any::<u8>(); 16]) {
            let x = [BlockQ1_0 { qs: payload, d: d0 }];
            let act = act_row(128, 0x9ABC);
            let mut q8 = vec![BlockQ8_0 { d: 0, qs: [0; 32] }; 4];
            quantize_row_q8_0(&act, &mut q8);
            let d1_abs: f64 = q8
                .iter()
                .map(|blk| (f16_to_f32(blk.d) as f64).abs())
                .sum();
            let dot = vec_dot_q1_0_q8_0(128, &x, &q8) as f64;
            let bound = (f16_to_f32(d0) as f64).abs() * d1_abs * 32.0 * 127.0;
            prop_assert!(dot.abs() <= bound, "dot {dot} exceeds bound {bound}");
            prop_assert!(dot.is_finite());
        }

        /// Q4_1 value range: nibbles in [0,15] -> |sumi| <= 32*15*128; the
        /// two-term epilogue adds |m * s| (both f16-decodable exactly).
        #[test]
        fn prop_q4_1_dot_value_range(d0 in finite_f16_bits(), m0 in finite_f16_bits(), payload in [any::<u8>(); 16]) {
            let x = [BlockQ4_1 { d: d0, m: m0, qs: payload }];
            let act = act_row(32, 0x4141);
            let mut q8 = vec![BlockQ8_1 { d: 0, s: 0, qs: [0; 32] }];
            super::super::quantize::quantize_row_q8_1(&act, &mut q8);
            let dy = f16_to_f32(q8[0].d) as f64;
            let sy = f16_to_f32(q8[0].s) as f64;
            let dot = vec_dot_q4_1_q8_1(32, &x, &q8) as f64;
            let bound = (f16_to_f32(d0) as f64).abs() * dy.abs() * 32.0 * 15.0 * 128.0
                + (f16_to_f32(m0) as f64).abs() * sy.abs();
            prop_assert!(dot.abs() <= bound, "dot {dot} exceeds bound {bound}");
            prop_assert!(dot.is_finite());
        }

        /// Q5_0 value range: 5-bit values in [-16, 15] -> |sumi| <=
        /// 32 * 16 * 128.
        #[test]
        fn prop_q5_0_dot_value_range(d0 in finite_f16_bits(), qh in [any::<u8>(); 4], payload in [any::<u8>(); 16]) {
            let x = [BlockQ5_0 { d: d0, qh, qs: payload }];
            let act = act_row(32, 0x5150);
            let mut q8 = vec![BlockQ8_0 { d: 0, qs: [0; 32] }];
            quantize_row_q8_0(&act, &mut q8);
            let dy = f16_to_f32(q8[0].d) as f64;
            let dot = vec_dot_q5_0_q8_0(32, &x, &q8) as f64;
            let bound = (f16_to_f32(d0) as f64).abs() * dy.abs() * 32.0 * 16.0 * 128.0;
            prop_assert!(dot.abs() <= bound, "dot {dot} exceeds bound {bound}");
            prop_assert!(dot.is_finite());
        }

        /// Q5_1 value range: 5-bit values in [0, 31] + the m*s term.
        #[test]
        fn prop_q5_1_dot_value_range(d0 in finite_f16_bits(), m0 in finite_f16_bits(), qh in [any::<u8>(); 4], payload in [any::<u8>(); 16]) {
            let x = [BlockQ5_1 { d: d0, m: m0, qh, qs: payload }];
            let act = act_row(32, 0x6161);
            let mut q8 = vec![BlockQ8_1 { d: 0, s: 0, qs: [0; 32] }];
            super::super::quantize::quantize_row_q8_1(&act, &mut q8);
            let dy = f16_to_f32(q8[0].d) as f64;
            let sy = f16_to_f32(q8[0].s) as f64;
            let dot = vec_dot_q5_1_q8_1(32, &x, &q8) as f64;
            let bound = (f16_to_f32(d0) as f64).abs() * dy.abs() * 32.0 * 31.0 * 128.0
                + (f16_to_f32(m0) as f64).abs() * sy.abs();
            prop_assert!(dot.abs() <= bound, "dot {dot} exceeds bound {bound}");
            prop_assert!(dot.is_finite());
        }

        /// MXFP4 value range: |kvalues| <= 12 -> |sumi| <= 32*12*128; the
        /// block scale is the f16 activation scale times the exact
        /// E8M0 half decode 2^(e-128). e is constrained to <= 200 (the
        /// decode-valid non-overflow range: e ~ 254 legitimately rounds the
        /// f32 dot to +-inf, which is not an is_finite violation of the
        /// kernel; real quantizers emit e ~ 124 for ~0.5-magnitude blocks).
        #[test]
        fn prop_mxfp4_dot_value_range(e8m0 in 0u8..=200, payload in [any::<u8>(); 16]) {
            let x = [BlockMxfp4 { e: e8m0, qs: payload }];
            let act = act_row(32, 0x7170);
            let mut q8 = vec![BlockQ8_0 { d: 0, qs: [0; 32] }];
            quantize_row_q8_0(&act, &mut q8);
            let dy = f16_to_f32(q8[0].d) as f64;
            let half = super::super::helpers::e8m0_to_f32_half(e8m0) as f64;
            let dot = vec_dot_mxfp4_q8_0(32, &x, &q8) as f64;
            let bound = dy.abs() * half.abs() * 32.0 * 12.0 * 128.0;
            prop_assert!(dot.abs() <= bound, "dot {dot} exceeds bound {bound}");
            prop_assert!(dot.is_finite());
        }

        /// NVFP4 value range: per 16-element sub-block |sumi| <=
        /// 16*12*128; the sub-block scale is the UE4M3 half-convention
        /// decode (0x7F decodes to 0.0).
        #[test]
        fn prop_nvfp4_dot_value_range(scales in [any::<u8>(); 4], payload in [any::<u8>(); 32]) {
            let x = [BlockNvfp4 { d: scales, qs: payload }];
            let act = act_row(64, 0x8180);
            let mut q8 = vec![BlockQ8_0 { d: 0, qs: [0; 32] }; 2];
            quantize_row_q8_0(&act, &mut q8);
            let dy_abs: f64 = q8
                .iter()
                .map(|blk| (f16_to_f32(blk.d) as f64).abs())
                .sum();
            let d_sub_abs: f64 = (0..4)
                .map(|s| (super::super::helpers::ue4m3_to_f32(scales[s]) as f64).abs())
                .sum();
            let dot = vec_dot_nvfp4_q8_0(64, &x, &q8) as f64;
            let bound = dy_abs * d_sub_abs * 16.0 * 12.0 * 128.0;
            prop_assert!(dot.abs() <= bound, "dot {dot} exceeds bound {bound}");
            prop_assert!(dot.is_finite());
        }
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    fn q4_0_nibble_extraction() {
        let byte: u8 = kani::any();
        let j: usize = kani::any();
        kani::assume(j < 16);
        let v0 = (byte & 0x0F) as i32 - 8;
        let v1 = (byte >> 4) as i32 - 8;
        assert!(v0 >= -8 && v0 <= 7);
        assert!(v1 >= -8 && v1 <= 7);
        assert!(j < 16);
        assert!(j + 16 < 32);
    }

    #[kani::proof]
    fn q4k_scale_unpack_bounds() {
        let scales: [u8; 12] = kani::any();
        let mut utmp = [0u32; 4];
        utmp[0] = u32::from_le_bytes([scales[0], scales[1], scales[2], scales[3]]);
        utmp[1] = u32::from_le_bytes([scales[4], scales[5], scales[6], scales[7]]);
        utmp[2] = u32::from_le_bytes([scales[8], scales[9], scales[10], scales[11]]);

        const KMASK1: u32 = 0x3f3f3f3f;
        const KMASK2: u32 = 0x0f0f0f0f;
        const KMASK3: u32 = 0x03030303;

        utmp[3] = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
        let uaux = utmp[1] & KMASK1;
        utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
        utmp[2] = uaux;
        utmp[0] &= KMASK1;

        // each byte in utmp[0..2] (scales) should be <= 63
        for byte in utmp[0].to_le_bytes() {
            assert!(byte <= 63);
        }
        for byte in utmp[2].to_le_bytes() {
            assert!(byte <= 63);
        }
        // each byte in utmp[1], utmp[3] (mins) should be <= 63
        for byte in utmp[1].to_le_bytes() {
            assert!(byte <= 63);
        }
        for byte in utmp[3].to_le_bytes() {
            assert!(byte <= 63);
        }
    }

    #[kani::proof]
    fn q5k_scale_unpack_bounds() {
        // the q5_k unpack is the same KMASK chain as q4_k; born-split at
        // the IQ-2b round-1 alloc fix (first touch naming this fn)
        let scales: [u8; 12] = kani::any();
        let mut utmp = [0u32; 4];
        utmp[0] = u32::from_le_bytes([scales[0], scales[1], scales[2], scales[3]]);
        utmp[1] = u32::from_le_bytes([scales[4], scales[5], scales[6], scales[7]]);
        utmp[2] = u32::from_le_bytes([scales[8], scales[9], scales[10], scales[11]]);

        const KMASK1: u32 = 0x3f3f3f3f;
        const KMASK2: u32 = 0x0f0f0f0f;
        const KMASK3: u32 = 0x03030303;

        utmp[3] = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
        let uaux = utmp[1] & KMASK1;
        utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
        utmp[2] = uaux;
        utmp[0] &= KMASK1;

        let mut scales_bytes = [0u8; 8];
        scales_bytes[..4].copy_from_slice(&utmp[0].to_le_bytes());
        scales_bytes[4..].copy_from_slice(&utmp[1].to_le_bytes());
        let mut mins_bytes = [0u8; 8];
        mins_bytes[..4].copy_from_slice(&utmp[2].to_le_bytes());
        mins_bytes[4..].copy_from_slice(&utmp[3].to_le_bytes());

        for byte in scales_bytes {
            assert!(byte <= 63);
        }
        for byte in mins_bytes {
            assert!(byte <= 63);
        }
        // the q5_k consumer bounds: is in 0..8 (QK/64 chunks x 2 scales),
        // mins index j/2 with j < QK/16 = 16 -> max 7
        let is: usize = kani::any();
        kani::assume(is < 8);
        let j: usize = kani::any();
        kani::assume(j < 16);
        assert!(scales_bytes[is] <= 63);
        assert!(mins_bytes[j / 2] <= 63);
    }

    #[kani::proof]
    fn q6k_dequant_indices() {
        let half: usize = kani::any();
        let l: usize = kani::any();
        kani::assume(half < 2 && l < 32);
        let ql_off = half * 64;
        let qh_off = half * 32;
        let y_off = half * 128;
        assert!(ql_off + l < 128);
        assert!(ql_off + 32 + l < 128);
        assert!(qh_off + l < 64);
        assert!(y_off + l < 256);
        assert!(y_off + 32 + l < 256);
        assert!(y_off + 64 + l < 256);
        assert!(y_off + 96 + l < 256);
    }

    #[kani::proof]
    fn tq2_trit_range() {
        let byte: u8 = kani::any();
        let b: usize = kani::any();
        kani::assume(b < 4);
        let trit = ((byte >> (b * 2)) & 3) as i32;
        assert!(trit >= 0 && trit <= 3);
        let value = trit - 1;
        assert!(value >= -1 && value <= 2);
    }

    #[kani::proof]
    #[kani::unwind(17)]
    fn q4_0_accumulator_no_i32_overflow() {
        let qs: [u8; 16] = kani::any();
        let y_qs: [i8; 32] = kani::any();
        let mut sumi0 = 0i32;
        let mut sumi1 = 0i32;
        for j in 0..16 {
            let v0 = (qs[j] & 0x0F) as i32 - 8; // [-8, 7]
            let v1 = (qs[j] >> 4) as i32 - 8; // [-8, 7]
                                              // max product: 8 * 128 = 1024, 16 terms: 16384
            sumi0 += v0 * y_qs[j] as i32;
            sumi1 += v1 * y_qs[j + 16] as i32;
        }
        // 16 * 8 * 128 = 16384, well within i32
        let total = sumi0 + sumi1;
        assert!(total >= -32768 && total <= 32768);
    }

    #[kani::proof]
    fn q4k_aux8_and_q8_indices() {
        let j: usize = kani::any();
        kani::assume(j < 256);
        // aux8 index: q4 nibbles are unpacked into 256-element array
        // for each 64-element chunk: 32 low nibbles + 32 high nibbles
        let chunk = j / 64;
        let within = j % 64;
        let q4_off = chunk * 32;
        if within < 32 {
            assert!(q4_off + within < 128); // qs array is [u8; 128]
        } else {
            assert!(q4_off + (within - 32) < 128);
        }
        // q8 index: matches j directly
        assert!(j < 256); // qs array is [i8; 256]
    }

    #[kani::proof]
    #[kani::unwind(17)]
    fn vec_dot_q4_0_q8_0_no_panic() {
        // Concrete f16 scales (1.0): a symbolic u16 index into the
        // 65536-entry f16_to_f32 table made this family cost 12-20 GB of
        // SAT (found 2026-11-05; see the dequant_*_no_panic note). The
        // payloads stay fully symbolic.
        let x = BlockQ4_0 {
            d: 0x3C00,
            qs: kani::any(),
        };
        let y = BlockQ8_0 {
            d: 0x3C00,
            qs: kani::any(),
        };
        let _ = vec_dot_q4_0_q8_0(32, &[x], &[y]);
    }

    #[kani::proof]
    #[kani::unwind(33)]
    fn vec_dot_q8_0_q8_0_no_panic() {
        let x = BlockQ8_0 {
            d: 0x3C00,
            qs: kani::any(),
        };
        let y = BlockQ8_0 {
            d: 0x3C00,
            qs: kani::any(),
        };
        let _ = vec_dot_q8_0_q8_0(32, &[x], &[y]);
    }

    #[kani::proof]
    #[kani::unwind(65)]
    fn vec_dot_tq2_0_q8_k_no_panic() {
        let x = BlockTQ2_0 {
            qs: kani::any(),
            d: 0x3C00,
        };
        let y = BlockQ8K {
            d: 0.5, // f32 super-block scale (Q8K d is f32, not f16)
            qs: kani::any(),
            bsums: kani::any(),
        };
        let _ = vec_dot_tq2_0_q8_k(256, &[x], &[y]);
    }

    #[kani::proof]
    #[kani::unwind(65)]
    fn vec_dot_tq1_0_q8_k_no_panic() {
        let x = BlockTQ1_0 {
            // Concrete f16 scale (1.0): a symbolic u16 index into the
            // 65536-entry f16_to_f32 table is the documented 12-20 GB SAT
            // wall; the payload stays fully symbolic (the indexing safety
            // of the fixed-point cascade decode + the stride geometry).
            qs: kani::any(),
            qh: kani::any(),
            d: 0x3C00,
        };
        let y = BlockQ8K {
            d: 0.5,
            qs: kani::any(),
            bsums: kani::any(),
        };
        let _ = vec_dot_tq1_0_q8_k(256, &[x], &[y]);
    }

    #[kani::proof]
    #[kani::unwind(40)]
    fn vec_dot_q2_0_q8_0_no_panic() {
        // One 18-byte Q2_0 block (concrete f16 scale 1.0 in the first two
        // bytes, symbolic payload) x two Q8_0 halves (concrete scales).
        let mut x = [0u8; 18];
        x[0] = 0x00;
        x[1] = 0x3C;
        x[2..].fill_with(|| kani::any());
        let ys = [
            BlockQ8_0 {
                d: 0x3C00,
                qs: kani::any(),
            },
            BlockQ8_0 {
                d: 0x3C00,
                qs: kani::any(),
            },
        ];
        let _ = vec_dot_q2_0_q8_0(64, &x, &ys);
    }

    #[kani::proof]
    fn q2_0_code_value_range() {
        // Q2_0 element decode: 2-bit code c from any byte/pair offset,
        // value = c - 1 in [-1, 2] (the {-1, 0, +1} ternary subset plus
        // ggml's +2 level -- code 3 is a legal encoding).
        let byte: u8 = kani::any();
        let pair: usize = kani::any();
        kani::assume(pair < 4);
        let code = ((byte >> (pair * 2)) & 0x03) as i32;
        assert!(code >= 0 && code <= 3);
        let value = code - 1;
        assert!(value >= -1 && value <= 2);
        // element jj lives in byte jj/4 (<= 15) at bit-pair (jj%4)*2 (< 8)
        let jj: usize = kani::any();
        kani::assume(jj < 64);
        assert!(jj / 4 < 16);
        assert!((jj % 4) * 2 < 8);
    }

    #[kani::proof]
    #[kani::unwind(48)]
    fn vec_dot_q1_0_q8_0_no_panic() {
        // PrismML Q1_0 (tempura-only): one 128-element block = 16 payload
        // bytes + f16 scale, x four Q8_0 halves (concrete scales).
        let x = BlockQ1_0 {
            qs: kani::any(),
            d: 0x3C00,
        };
        let ys = [
            BlockQ8_0 {
                d: 0x3C00,
                qs: kani::any(),
            },
            BlockQ8_0 {
                d: 0x3C00,
                qs: kani::any(),
            },
            BlockQ8_0 {
                d: 0x3C00,
                qs: kani::any(),
            },
            BlockQ8_0 {
                d: 0x3C00,
                qs: kani::any(),
            },
        ];
        let _ = vec_dot_q1_0_q8_0(128, &[x], &ys);
    }

    #[kani::proof]
    fn q1_0_sign_value_range() {
        // Q1_0 element decode: the weight is sign(bit) * 1, in {-1, +1}
        // -- the pure ternary-bipolar case (no zero level).
        let byte: u8 = kani::any();
        let bit: usize = kani::any();
        kani::assume(bit < 8);
        let sign = if (byte >> bit) & 1 == 1 { 1i32 } else { -1 };
        assert!(sign == -1 || sign == 1);
    }

    // -- Legacy scalar-only basic quants (wave-1 step 4) -------------------
    // Fixed-dims, concrete f16 scales (the documented 12-20 GB LUT wall for
    // symbolic u16 indices), fully symbolic payloads: 4/5-bit nibble + qh-bit
    // extractions -- the pure-integer decidability class.

    #[kani::proof]
    #[kani::unwind(33)]
    fn vec_dot_q4_1_q8_1_no_panic() {
        let x = BlockQ4_1 {
            d: 0x3C00,
            m: 0x3C00,
            qs: kani::any(),
        };
        let y = BlockQ8_1 {
            d: 0x3C00,
            s: 0x3C00,
            qs: kani::any(),
        };
        let _ = vec_dot_q4_1_q8_1(32, &[x], &[y]);
    }

    #[kani::proof]
    fn q4_1_nibble_value_range() {
        // Q4_1 element decode: nibble value in [0, 15] -- no offset (the
        // min term carries the shift).
        let byte: u8 = kani::any();
        let v0 = (byte & 0x0F) as i32;
        let v1 = (byte >> 4) as i32;
        assert!(v0 >= 0 && v0 <= 15);
        assert!(v1 >= 0 && v1 <= 15);
    }

    #[kani::proof]
    #[kani::unwind(33)]
    fn vec_dot_q5_0_q8_0_no_panic() {
        let x = BlockQ5_0 {
            d: 0x3C00,
            qh: kani::any(),
            qs: kani::any(),
        };
        let y = BlockQ8_0 {
            d: 0x3C00,
            qs: kani::any(),
        };
        let _ = vec_dot_q5_0_q8_0(32, &[x], &[y]);
    }

    #[kani::proof]
    fn q5_x_qh_bit_mapping() {
        // Q5_0/Q5_1 element mapping: qh bit j is element j's 5th bit, qh
        // bit (j + 16) is element (j + 16)'s -- the element-indexed scheme
        // (NOT Q5_K's interleaved pairing; the 2026-11-28 loader-bug class
        // lives in confusing the two).
        let qh: u32 = kani::any();
        let j: usize = kani::any();
        kani::assume(j < 16);
        let xh_0 = ((qh >> j) & 1) as i32;
        let xh_1 = ((qh >> (j + 16)) & 1) as i32;
        assert!(xh_0 == 0 || xh_0 == 1);
        assert!(xh_1 == 0 || xh_1 == 1);
        // reconstruct value <= 31 for either format's formula
        let byte: u8 = kani::any();
        let v_q5_0 = (((byte & 0x0F) as i32 | (xh_0 << 4)) - 16);
        assert!(v_q5_0 >= -16 && v_q5_0 <= 15);
        let v_q5_1 = (byte & 0x0F) as i32 | (xh_0 << 4);
        assert!(v_q5_1 >= 0 && v_q5_1 <= 31);
        assert!(j + 16 < 32);
    }

    #[kani::proof]
    #[kani::unwind(33)]
    fn vec_dot_q5_1_q8_1_no_panic() {
        let x = BlockQ5_1 {
            d: 0x3C00,
            m: 0x3C00,
            qh: kani::any(),
            qs: kani::any(),
        };
        let y = BlockQ8_1 {
            d: 0x3C00,
            s: 0x3C00,
            qs: kani::any(),
        };
        let _ = vec_dot_q5_1_q8_1(32, &[x], &[y]);
    }

    // -- Micro-FP (wave-1 step 4) -----------------------------------------

    #[kani::proof]
    #[kani::unwind(33)]
    fn vec_dot_mxfp4_q8_0_no_panic() {
        // e symbolic: every u8 decodes through the e8m0 half table (the
        // bound-dim harness keeps the f16 scale concrete per the LUT wall).
        let x = BlockMxfp4 {
            e: kani::any(),
            qs: kani::any(),
        };
        let y = BlockQ8_0 {
            d: 0x3C00,
            qs: kani::any(),
        };
        let _ = vec_dot_mxfp4_q8_0(32, &[x], &[y]);
    }

    #[kani::proof]
    fn mxfp4_kvalue_index_in_bounds() {
        // Any nibble indexes the 16-entry kvalues table.
        let nibble: u8 = kani::any();
        let idx = (nibble & 0x0F) as usize;
        assert!(idx < 16);
        let hi = (nibble >> 4) as usize;
        assert!(hi < 16);
    }

    #[kani::proof]
    #[kani::unwind(81)]
    fn vec_dot_nvfp4_q8_0_no_panic() {
        // One 64-element weight block (4 sub-blocks) x two Q8_0 halves.
        let x = BlockNvfp4 {
            d: kani::any(),
            qs: kani::any(),
        };
        let ys = [
            BlockQ8_0 {
                d: 0x3C00,
                qs: kani::any(),
            },
            BlockQ8_0 {
                d: 0x3C00,
                qs: kani::any(),
            },
        ];
        let _ = vec_dot_nvfp4_q8_0(64, &[x], &ys);
    }
}

#[cfg(test)]
mod q2_0_tests {
    use super::*;

    #[test]
    fn vec_dot_q2_0_q8_0_matches_dequant_reference() {
        use super::super::blocks::{BlockQ2_0, BlockQ8_0};
        use super::super::quantize::quantize_row_q8_0;
        let k = 512usize; // 8 blocks of 64
        fn next(rng: &mut u64) -> u64 {
            *rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *rng
        }
        fn rand_f32(rng: &mut u64) -> f32 {
            ((next(rng) >> 33) as f64 / u32::MAX as f64 - 0.5) as f32 * 2.0
        }
        fn rand_u8(rng: &mut u64) -> u8 {
            (next(rng) >> 33) as u8
        }
        let mut rng = 1123581321u64;
        // random Q2_0 weights: block scale + random 2-bit codes
        let nb = k / 64;
        let mut w = vec![0u8; nb * 18];
        for b in 0..nb {
            let d = (0.5 + rand_f32(&mut rng).abs() * 3.0) as f32;
            let bits = super::super::helpers::f32_to_f16(d);
            w[b * 18] = (bits & 0xFF) as u8;
            w[b * 18 + 1] = (bits >> 8) as u8;
            for j in 0..16 {
                w[b * 18 + 2 + j] = rand_u8(&mut rng);
            }
        }
        // random f32 activations -> Q8_0
        let act: Vec<f32> = (0..k).map(|_| rand_f32(&mut rng)).collect();
        let mut q8 = vec![BlockQ8_0 { d: 0, qs: [0; 32] }; k / 32];
        quantize_row_q8_0(&act, &mut q8);
        // reference: dequant weights, exact f32 dot with the Q8_0-dequantized act
        let mut w_f32 = vec![0.0f32; k];
        let blocks = unsafe { std::slice::from_raw_parts(w.as_ptr() as *const BlockQ2_0, k / 64) };
        super::super::dequantize::dequantize_row_q2_0(blocks, &mut w_f32);
        let mut a_f32 = vec![0.0f32; k];
        for (i, blk) in q8.iter().enumerate() {
            let d = super::super::helpers::f16_to_f32(blk.d);
            for j in 0..32 {
                a_f32[i * 32 + j] = blk.qs[j] as f32 * d;
            }
        }
        let ref_dot: f32 = w_f32.iter().zip(a_f32.iter()).map(|(a, b)| a * b).sum();
        let got = vec_dot_q2_0_q8_0(k, &w, &q8);
        assert!(
            (got - ref_dot).abs() < 1e-3 * ref_dot.abs().max(1.0),
            "got {got} vs ref {ref_dot}"
        );
    }
}

#[cfg(test)]
mod q1_0_tests {
    use super::*;

    /// PrismML Q1_0 (tempura-only format, no upstream encoder): the
    /// in-tree oracle is internal consistency — vec_dot vs the dequant
    /// reference on random blocks. The element mapping (byte*8 + bit,
    /// value sign(bit)) is pinned here + by the Kani/Verus range lemmas;
    /// real-model evidence is the recorded Bonsai ppl validation via the
    /// engine's typed paths.
    #[test]
    fn vec_dot_q1_0_q8_0_matches_dequant_reference() {
        use super::super::blocks::{BlockQ1_0, BlockQ8_0};
        use super::super::quantize::quantize_row_q8_0;
        let k = 512usize; // 4 blocks of 128
        fn next(rng: &mut u64) -> u64 {
            *rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *rng
        }
        fn rand_f32(rng: &mut u64) -> f32 {
            ((next(rng) >> 33) as f64 / u32::MAX as f64 - 0.5) as f32 * 2.0
        }
        let mut rng = 2718281828u64;
        let nb = k / 128;
        let mut w = vec![BlockQ1_0 {
            d: 0,
            qs: [0; 16],
        }; nb];
        for blk in w.iter_mut() {
            blk.d = super::super::helpers::f32_to_f16(0.5 + rand_f32(&mut rng).abs() * 2.0);
            for j in 0..16 {
                blk.qs[j] = (next(&mut rng) >> 33) as u8;
            }
        }
        let act: Vec<f32> = (0..k).map(|_| rand_f32(&mut rng)).collect();
        let mut q8 = vec![BlockQ8_0 { d: 0, qs: [0; 32] }; k / 32];
        quantize_row_q8_0(&act, &mut q8);

        // reference: dequantized weights dotted with the Q8_0-dequantized
        // activations in f64 (the vec_dot's exact integer part makes the
        // f32 gap tiny; the 1e-3 band is the q2_0-test class).
        let mut w_f32 = vec![0.0f32; k];
        super::super::dequantize::dequantize_row_q1_0(
            unsafe { std::slice::from_raw_parts(w.as_ptr() as *const u8, nb * 18) },
            &mut w_f32,
            k,
        );
        let mut a_f32 = vec![0.0f32; k];
        for (i, blk) in q8.iter().enumerate() {
            let d = super::super::helpers::f16_to_f32(blk.d);
            for j in 0..32 {
                a_f32[i * 32 + j] = blk.qs[j] as f32 * d;
            }
        }
        let ref_dot: f64 = w_f32
            .iter()
            .zip(a_f32.iter())
            .map(|(a, b)| *a as f64 * *b as f64)
            .sum();
        let got = vec_dot_q1_0_q8_0(k, &w, &q8);
        assert!(
            (got as f64 - ref_dot).abs() < 1e-3 * ref_dot.abs().max(1.0),
            "got {got} vs ref {ref_dot}"
        );
    }
}

// -- C-vector cross-validation (tests-ggml/, generated by run_crossval.sh) --
//
// The oracle is ggml's own SCALAR generic vec_dot (libggml-cpu), called on
// the same quantized bytes our registry consumes. TEMPURA_CROSSVAL_STRICT=1
// makes a missing vector FAIL instead of SKIP — the displacement admission
// mode (a vacuous pass must never gate a kernel swap). The gate is
// BIT-EXACT (ulps=0): the oracle shares our op order, so the dot arms are
// the evidence behind the ScalarVecDotRegistry VerifiedEquivalent row
// (max_relative_error = 0.0).
#[cfg(test)]
mod crossval {
    use super::super::GgmlType;

    fn strict() -> bool {
        std::env::var("TEMPURA_CROSSVAL_STRICT").map(|v| v != "0").unwrap_or(false)
    }

    fn load_bin(name: &str) -> Option<Vec<u8>> {
        let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default();
        let workspace = std::path::Path::new(&manifest)
            .parent()
            .unwrap_or(std::path::Path::new("."));
        std::fs::read(workspace.join("tests-ggml").join(name)).ok()
    }

    fn load_f32(name: &str) -> Option<f32> {
        let b = load_bin(name)?;
        Some(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn skip_or_fail(what: &str) {
        if strict() {
            panic!("STRICT: missing test vector {what} (run tests-ggml/run_crossval.sh)");
        }
        eprintln!("SKIP: {what} not generated (run tests-ggml/run_crossval.sh)");
    }

    /// Runs the registry vec_dot on `{tag}`-named vectors and compares
    /// against ggml's own generic-kernel result. `weights_file`/
    /// `acts_file`/`dot_file` are the tests-ggml basenames.
    fn check_dot(case: &str, ty: GgmlType, n: usize, weights_file: &str, acts_file: &str, dot_file: &str) {
        let (Some(w), Some(a)) = (load_bin(weights_file), load_bin(acts_file)) else {
            skip_or_fail(case);
            return;
        };
        let Some(expected) = load_f32(dot_file) else {
            skip_or_fail(case);
            return;
        };
        let mut got = 0.0f32;
        super::vec_dot(n, &mut got, &w, &a, ty);
        let bit_exact = got.to_bits() == expected.to_bits();
        let abs = (got - expected).abs();
        let ulps = (got.to_bits() as i64 - expected.to_bits() as i64).unsigned_abs();
        eprintln!(
            "{case}: got={got:.8} expected={expected:.8} bit_exact={bit_exact} ulps={ulps} abs={abs:.3e}"
        );
        // BIT-EXACT ONLY: the oracle is ggml's own SCALAR GENERIC kernel --
        // same integer madd, same f32 accumulation order -- so any ulp of
        // difference is drift from ggml semantics, not rounding. This is the
        // evidence the ScalarVecDotRegistry VerifiedEquivalent row (0.0
        // bound) cites; a tolerance fallback here would make that row
        // vacuous. All arms measured ulps=0 as of 2026-12-09.
        assert!(
            bit_exact,
            "{case}: got {got:.8} ({:#x}) vs ggml {expected:.8} ({:#x}), ulps={ulps} -- \
             bit-exact class violated (ggml scalar-generic oracle)",
            got.to_bits(),
            expected.to_bits()
        );
    }

    #[test]
    fn ggml_crossval_dot_q4_0() {
        check_dot(
            "Q4_0 x Q8_0 dot",
            GgmlType::Q4_0,
            256,
            "q4_0_quantized.bin",
            "q4_0_q8_0_activations.bin",
            "q4_0_ggml_dot.bin",
        );
    }

    #[test]
    fn ggml_crossval_dot_q8_0() {
        // The C side quantized the same src twice (weights + activations are
        // byte-identical Q8_0 rows).
        check_dot(
            "Q8_0 x Q8_0 dot",
            GgmlType::Q8_0,
            256,
            "q8_0_quantized.bin",
            "q4_0_q8_0_activations.bin",
            "q8_0_ggml_dot.bin",
        );
    }

    #[test]
    fn ggml_crossval_dot_q4k() {
        check_dot(
            "Q4_K x Q8_K dot",
            GgmlType::Q4K,
            256,
            "q4k_quantized.bin",
            "q4k_q8k_activations.bin",
            "q4k_ggml_dot.bin",
        );
    }

    #[test]
    fn ggml_crossval_dot_q6k() {
        check_dot(
            "Q6_K x Q8_K dot",
            GgmlType::Q6K,
            256,
            "q6k_quantized.bin",
            "q6k_q8k_activations.bin",
            "q6k_ggml_dot.bin",
        );
    }

    #[test]
    fn ggml_crossval_dot_q5k() {
        check_dot(
            "Q5_K x Q8_K dot",
            GgmlType::Q5K,
            256,
            "q5k_quantized.bin",
            "q5k_q8k_activations.bin",
            "q5k_ggml_dot.bin",
        );
    }

    #[test]
    fn ggml_crossval_dot_q2k() {
        check_dot(
            "Q2_K x Q8_K dot",
            GgmlType::Q2K,
            256,
            "q2k_quantized.bin",
            "q2k_q8k_activations.bin",
            "q2k_ggml_dot.bin",
        );
    }

    #[test]
    fn ggml_crossval_dot_q3k() {
        check_dot(
            "Q3_K x Q8_K dot",
            GgmlType::Q3K,
            256,
            "q3k_quantized.bin",
            "q3k_q8k_activations.bin",
            "q3k_ggml_dot.bin",
        );
    }

    // Multi-block arms (k = 1024) — the block-stride regression class.
    #[test]
    fn ggml_crossval_dot_q4k_mb() {
        check_dot(
            "Q4_K x Q8_K mb dot",
            GgmlType::Q4K,
            1024,
            "q4k_mb_weights.bin",
            "q4k_mb_activations.bin",
            "q4k_mb_ggml_dot.bin",
        );
    }

    #[test]
    fn ggml_crossval_dot_q6k_mb() {
        check_dot(
            "Q6_K x Q8_K mb dot",
            GgmlType::Q6K,
            1024,
            "q6k_mb_weights.bin",
            "q6k_mb_activations.bin",
            "q6k_mb_ggml_dot.bin",
        );
    }

    #[test]
    fn ggml_crossval_dot_q5k_mb() {
        check_dot(
            "Q5_K x Q8_K mb dot",
            GgmlType::Q5K,
            1024,
            "q5k_mb_weights.bin",
            "q5k_mb_activations.bin",
            "q5k_mb_ggml_dot.bin",
        );
    }

    // The q2k/q3k mb arms close #47's last recorded residual (the
    // q2k/q3k mb-vector oracle gap): the same seeds/src/act pair every
    // other mb arm rides, generated at the pinned checkout by the
    // extended gen_test_vectors.c.
    #[test]
    fn ggml_crossval_dot_q2k_mb() {
        check_dot(
            "Q2_K x Q8_K mb dot",
            GgmlType::Q2K,
            1024,
            "q2k_mb_weights.bin",
            "q2k_mb_activations.bin",
            "q2k_mb_ggml_dot.bin",
        );
    }

    #[test]
    fn ggml_crossval_dot_q3k_mb() {
        check_dot(
            "Q3_K x Q8_K mb dot",
            GgmlType::Q3K,
            1024,
            "q3k_mb_weights.bin",
            "q3k_mb_activations.bin",
            "q3k_mb_ggml_dot.bin",
        );
    }

    #[test]
    fn ggml_crossval_dot_q4_0_mb() {
        check_dot(
            "Q4_0 x Q8_0 mb dot",
            GgmlType::Q4_0,
            1024,
            "q4_0_mb_weights.bin",
            "q4_0_mb_activations.bin",
            "q4_0_mb_ggml_dot.bin",
        );
    }

    // Ternary arms (wave-1 step 3; vectors generated by the extended
    // gen_test_vectors.c against the pinned llama.cpp checkout).
    #[test]
    fn ggml_crossval_dot_q2_0() {
        check_dot(
            "Q2_0 x Q8_0 dot",
            GgmlType::Q2_0,
            256,
            "q2_0_quantized.bin",
            "q2_0_q8_0_activations.bin",
            "q2_0_ggml_dot.bin",
        );
    }

    #[test]
    fn ggml_crossval_dot_q2_0_mb() {
        check_dot(
            "Q2_0 x Q8_0 mb dot",
            GgmlType::Q2_0,
            1024,
            "q2_0_mb_weights.bin",
            "q2_0_mb_activations.bin",
            "q2_0_mb_ggml_dot.bin",
        );
    }

    #[test]
    fn ggml_crossval_dot_tq2_0() {
        check_dot(
            "TQ2_0 x Q8_K dot",
            GgmlType::TQ2_0,
            256,
            "tq2_0_quantized.bin",
            "tq2_0_q8k_activations.bin",
            "tq2_0_ggml_dot.bin",
        );
    }

    #[test]
    fn ggml_crossval_dot_tq2_0_mb() {
        check_dot(
            "TQ2_0 x Q8_K mb dot",
            GgmlType::TQ2_0,
            1024,
            "tq2_0_mb_weights.bin",
            "tq2_0_mb_activations.bin",
            "tq2_0_mb_ggml_dot.bin",
        );
    }

    #[test]
    fn ggml_crossval_dot_tq1_0() {
        check_dot(
            "TQ1_0 x Q8_K dot",
            GgmlType::TQ1_0,
            256,
            "tq1_0_quantized.bin",
            "tq1_0_q8k_activations.bin",
            "tq1_0_ggml_dot.bin",
        );
    }

    #[test]
    fn ggml_crossval_dot_tq1_0_mb() {
        check_dot(
            "TQ1_0 x Q8_K mb dot",
            GgmlType::TQ1_0,
            1024,
            "tq1_0_mb_weights.bin",
            "tq1_0_mb_activations.bin",
            "tq1_0_mb_ggml_dot.bin",
        );
    }

    // Legacy scalar-only basic quants (wave-1 step 4): these vec_dot refs
    // ship scalar-only (no SIMD twin) and were never exercised by a real
    // model before this oracle.
    #[test]
    fn ggml_crossval_dot_q4_1() {
        check_dot(
            "Q4_1 x Q8_1 dot",
            GgmlType::Q4_1,
            256,
            "q4_1_quantized.bin",
            "q4_1_q8_1_activations.bin",
            "q4_1_ggml_dot.bin",
        );
    }

    #[test]
    fn ggml_crossval_dot_q4_1_mb() {
        check_dot(
            "Q4_1 x Q8_1 mb dot",
            GgmlType::Q4_1,
            1024,
            "q4_1_mb_weights.bin",
            "q4_1_mb_activations.bin",
            "q4_1_mb_ggml_dot.bin",
        );
    }

    #[test]
    fn ggml_crossval_dot_q5_0() {
        check_dot(
            "Q5_0 x Q8_0 dot",
            GgmlType::Q5_0,
            256,
            "q5_0_quantized.bin",
            "q5_0_q8_0_activations.bin",
            "q5_0_ggml_dot.bin",
        );
    }

    #[test]
    fn ggml_crossval_dot_q5_0_mb() {
        check_dot(
            "Q5_0 x Q8_0 mb dot",
            GgmlType::Q5_0,
            1024,
            "q5_0_mb_weights.bin",
            "q5_0_mb_activations.bin",
            "q5_0_mb_ggml_dot.bin",
        );
    }

    #[test]
    fn ggml_crossval_dot_q5_1() {
        check_dot(
            "Q5_1 x Q8_1 dot",
            GgmlType::Q5_1,
            256,
            "q5_1_quantized.bin",
            "q5_1_q8_1_activations.bin",
            "q5_1_ggml_dot.bin",
        );
    }

    #[test]
    fn ggml_crossval_dot_q5_1_mb() {
        check_dot(
            "Q5_1 x Q8_1 mb dot",
            GgmlType::Q5_1,
            1024,
            "q5_1_mb_weights.bin",
            "q5_1_mb_activations.bin",
            "q5_1_mb_ggml_dot.bin",
        );
    }

    // Micro-FP arms (wave-1 step 4): layouts verified byte-level against
    // ggml-common.h (BlockMxfp4 == block_mxfp4 17 B, BlockNvfp4 ==
    // block_nvfp4 36 B) before the vectors were added.
    #[test]
    fn ggml_crossval_dot_mxfp4() {
        check_dot(
            "MXFP4 x Q8_0 dot",
            GgmlType::MXFP4,
            256,
            "mxfp4_quantized.bin",
            "mxfp4_q8_0_activations.bin",
            "mxfp4_ggml_dot.bin",
        );
    }

    #[test]
    fn ggml_crossval_dot_mxfp4_mb() {
        check_dot(
            "MXFP4 x Q8_0 mb dot",
            GgmlType::MXFP4,
            1024,
            "mxfp4_mb_weights.bin",
            "mxfp4_mb_activations.bin",
            "mxfp4_mb_ggml_dot.bin",
        );
    }

    #[test]
    fn ggml_crossval_dot_nvfp4() {
        check_dot(
            "NVFP4 x Q8_0 dot",
            GgmlType::NVFP4,
            256,
            "nvfp4_quantized.bin",
            "nvfp4_q8_0_activations.bin",
            "nvfp4_ggml_dot.bin",
        );
    }

    #[test]
    fn ggml_crossval_dot_nvfp4_mb() {
        check_dot(
            "NVFP4 x Q8_0 mb dot",
            GgmlType::NVFP4,
            1024,
            "nvfp4_mb_weights.bin",
            "nvfp4_mb_activations.bin",
            "nvfp4_mb_ggml_dot.bin",
        );
    }

    // -- The IQ-format dot arms (the decode leg oracle extension,
    // docs/iq-tiled-design.md oracle item 2) ------------------------------
    //
    // Two consumers per fixture pair: (a) the SCALAR REGISTRY arm vs the
    // ggml scalar-generic dot (bit-exact -- the ScalarVecDotRegistry 0.0
    // admission for IQ4NL/IQ4XS, mirroring every other format); (b) the
    // Rust AVX2 decode kernels vs ggml's own ARCH arm value (the pin
    // build is AVX2-only, so the vector carries upstream's AVX2 fold --
    // the mla-graph-class fold pin). As regenerated (2026-12-10) this is
    // the full FOUR-CORNER identity: both Rust arms match their ggml
    // counterparts ulps=0 on every fixture, and the mb fixtures
    // legitimately WITNESS the reassociation class (ggml's own generic
    // and arch folds differ there: iq4nl mb -90.49271393 vs
    // -90.49272919) -- the single-block fixtures happen to fold to
    // identical bits. The kernels counterexamples pin the class
    // constructively.

    #[test]
    fn ggml_crossval_dot_iq4nl() {
        check_dot(
            "IQ4_NL x Q8_0 dot",
            GgmlType::IQ4NL,
            256,
            "iq4nl_quantized.bin",
            "iq4nl_q8_0_activations.bin",
            "iq4nl_ggml_dot.bin",
        );
    }

    #[test]
    fn ggml_crossval_dot_iq4nl_mb() {
        check_dot(
            "IQ4_NL x Q8_0 mb dot",
            GgmlType::IQ4NL,
            1024,
            "iq4nl_mb_weights.bin",
            "iq4nl_mb_activations.bin",
            "iq4nl_mb_ggml_dot.bin",
        );
    }

    #[test]
    fn ggml_crossval_dot_iq4xs() {
        check_dot(
            "IQ4_XS x Q8_K dot",
            GgmlType::IQ4XS,
            256,
            "iq4xs_quantized.bin",
            "iq4xs_q8k_activations.bin",
            "iq4xs_ggml_dot.bin",
        );
    }

    #[test]
    fn ggml_crossval_dot_iq4xs_mb() {
        check_dot(
            "IQ4_XS x Q8_K mb dot",
            GgmlType::IQ4XS,
            1024,
            "iq4xs_mb_weights.bin",
            "iq4xs_mb_activations.bin",
            "iq4xs_mb_ggml_dot.bin",
        );
    }

    // -- IQ-3 (2026-12-22): the grid-family DOT vectors -- the REGISTRY-row
    // oracle gap closed. The bit-exact class here is the strongest form:
    // our registry rows are scalar translations of ggml's own scalar
    // generic kernels, so ulps=0 is the expectation on every fixture (the
    // iq2_xxs row's pre-IQ-3 aux8 bug would have failed this by ~686x --
    // the detection chain that DID catch it was the driver band table;
    // this vector set makes the class regressable at the unit level).

    #[test]
    fn ggml_crossval_dot_iq2_xxs_mb() {
        check_dot(
            "IQ2_XXS x Q8_K mb dot",
            GgmlType::IQ2XXS,
            1024,
            "iq2xxs_mb_weights.bin",
            "iq2xxs_mb_activations.bin",
            "iq2xxs_mb_ggml_dot.bin",
        );
    }

    #[test]
    fn ggml_crossval_dot_iq2_xs_mb() {
        check_dot(
            "IQ2_XS x Q8_K mb dot",
            GgmlType::IQ2XS,
            1024,
            "iq2xs_mb_weights.bin",
            "iq2xs_mb_activations.bin",
            "iq2xs_mb_ggml_dot.bin",
        );
    }

    #[test]
    fn ggml_crossval_dot_iq2_s_mb() {
        check_dot(
            "IQ2_S x Q8_K mb dot",
            GgmlType::IQ2S,
            1024,
            "iq2s_mb_weights.bin",
            "iq2s_mb_activations.bin",
            "iq2s_mb_ggml_dot.bin",
        );
    }

    #[test]
    fn ggml_crossval_dot_iq3_xxs_mb() {
        check_dot(
            "IQ3_XXS x Q8_K mb dot",
            GgmlType::IQ3XXS,
            1024,
            "iq3xxs_mb_weights.bin",
            "iq3xxs_mb_activations.bin",
            "iq3xxs_mb_ggml_dot.bin",
        );
    }

    #[test]
    fn ggml_crossval_dot_iq3_s_mb() {
        check_dot(
            "IQ3_S x Q8_K mb dot",
            GgmlType::IQ3S,
            1024,
            "iq3s_mb_weights.bin",
            "iq3s_mb_activations.bin",
            "iq3s_mb_ggml_dot.bin",
        );
    }

    /// The Rust AVX2 decode kernels vs ggml's own AVX2 fold (the arch-arm
    /// dump of the fixtures above). BIT-EXACT gated: both sides are the
    /// same fold tree term for term (explicit intrinsics, no reordering
    /// room), so a single differing bit is translation drift.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn ggml_crossval_iq4_avx2_fold() {
        use super::super::blocks::{BlockIQ4NL, BlockIQ4XS, BlockQ8K, BlockQ8_0};

        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
            eprintln!("SKIP: host lacks AVX2+FMA -- the avx2 fold pin cannot run");
            if strict() {
                panic!("STRICT: the IQ4 avx2 fold pin requires avx2+fma hardware");
            }
            return;
        }
        for (case, ty, n, weights_file, acts_file, dot_file) in [
            (
                "IQ4_NL avx2 fold",
                GgmlType::IQ4NL,
                256usize,
                "iq4nl_quantized.bin",
                "iq4nl_q8_0_activations.bin",
                "iq4nl_ggml_avx_dot.bin",
            ),
            (
                "IQ4_NL avx2 fold mb",
                GgmlType::IQ4NL,
                1024,
                "iq4nl_mb_weights.bin",
                "iq4nl_mb_activations.bin",
                "iq4nl_mb_ggml_avx_dot.bin",
            ),
            (
                "IQ4_XS avx2 fold",
                GgmlType::IQ4XS,
                256,
                "iq4xs_quantized.bin",
                "iq4xs_q8k_activations.bin",
                "iq4xs_ggml_avx_dot.bin",
            ),
            (
                "IQ4_XS avx2 fold mb",
                GgmlType::IQ4XS,
                1024,
                "iq4xs_mb_weights.bin",
                "iq4xs_mb_activations.bin",
                "iq4xs_mb_ggml_avx_dot.bin",
            ),
        ] {
            let (Some(w), Some(a)) = (load_bin(weights_file), load_bin(acts_file)) else {
                skip_or_fail(case);
                continue;
            };
            let Some(expected) = load_f32(dot_file) else {
                skip_or_fail(case);
                continue;
            };
            let got = unsafe {
                match ty {
                    GgmlType::IQ4NL => super::super::vec_dot_avx2::vec_dot_iq4_nl_q8_0_avx2(
                        n,
                        super::cast_blocks::<BlockIQ4NL>(&w, n / 32),
                        super::cast_blocks::<BlockQ8_0>(&a, n / 32),
                    ),
                    GgmlType::IQ4XS => super::super::vec_dot_avx2::vec_dot_iq4_xs_q8_k_avx2(
                        n,
                        super::cast_blocks::<BlockIQ4XS>(&w, n / 256),
                        super::cast_blocks::<BlockQ8K>(&a, n / 256),
                    ),
                    _ => unreachable!("loop list is the IQ4 pair only"),
                }
            };
            let bit_exact = got.to_bits() == expected.to_bits();
            let ulps = (got.to_bits() as i64 - expected.to_bits() as i64).unsigned_abs();
            eprintln!(
                "{case}: got={got:.8} arch={expected:.8} bit_exact={bit_exact} ulps={ulps}"
            );
            assert!(
                bit_exact,
                "{case}: got {got:.8} ({:#x}) vs ggml arch {expected:.8} ({:#x}), ulps={ulps}",
                got.to_bits(),
                expected.to_bits()
            );
        }
    }
}
