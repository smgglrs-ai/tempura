//! The IQ-1 AVX2 microtile -- the PRODUCTION arm of the tiled matmul,
//! the sign-trick form of upstream `tiled_run_microtile_avx2` at the pin
//! 279ba5e9 (ggml/src/ggml-cpu/tiled/tiled-kernel.cpp:226, the
//! `BIAS != 0 && !ACTBIAS` arm -- IQ4_XS is the format whose Wmax=127
//! overflows the act-bias correction, hence `maddubs(|w|, sign(q1, w))`).
//!
//! Integer content: IDENTICAL to the scalar arm, exactly (the flagship
//! Verus equivalence): per subblock s,
//!   maddubs(|w|, sign(q1, w)) pairs = |w_e| * (q1_e * sgn(w_e))
//!   which sums pairwise to the exact i32 dot sum w_e * q1_e over the
//!   32-element subblock (both operands <= 127 so the i16 pair products
//!   never overflow: 2*127*127 < 32767), and
//!   madd(scales16, pairsums) = scales[s] * (pair sums) exact in i32
//!   (|scale| <= 32 -> |scaled dot| <= 32 * 32 * 2*127*127 * ... well
//!   under i32; the bounds are proven in ggml_tiled_unpack.rs).
//!
//! Fold vs the scalar arm (the reassociation class the registry row
//! gates): the s-loop accumulates the scaled dots in EXACT i32 and the
//! f32 conversion happens ONCE per slab (`d0 * cvt(s1)`), versus the
//! scalar arm's per-subblock `d0 * (scale*corr) as f32` f32
//! accumulation. Both then `buf += d1 * partial` (FMA here).
//!
//! `fma` is in the target-feature enable set on purpose (the FMA-round
//! lesson: without it rustc cannot fuse the epilogue and emits call+
//! vzeroupper overhead; the family precedent is vec_dot_avx2).

use super::tile::{TileAcc, TileSrc0, TileSrc1, MICRO, TILE_K};
use super::unpack::NB_IQ4_XS;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Runtime gate (the family precedent: runtime detection + forced pub
/// entries for the verification arms). Cached by the driver's OnceLock.
#[cfg(target_arch = "x86_64")]
pub fn tiled_avx2_supported() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}
// non-x86 hosts: the AVX2 microtile does not exist (the NEON twin is the
// ggml-displace open item). The constant-false keeps the driver's runtime
// skips and its OnceLock gate compiling; the tiled driver never engages
// (tiled_arch_ok() is false off x86).
#[cfg(not(target_arch = "x86_64"))]
pub fn tiled_avx2_supported() -> bool {
    false
}

/// The AVX2 sign-trick microtile. See the module docs for the arithmetic
/// contract; the loop structure mirrors upstream (i-outer over the 16
/// src0 rows, then two 8-column groups, then the 8-subblock sweep, then
/// the hadd-tree epilogue).
///
/// # Safety
/// AVX2+FMA must be available at runtime (the caller gates on
/// [`tiled_avx2_supported`]); the intrinsics are `#[target_feature]`-gated.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn run_microtile_avx2_iq4xs<const AW: usize>(
    t0: &TileSrc0<256, 1, NB_IQ4_XS>,
    t1: &TileSrc1<256, 1>,
    i0: usize,
    j0: usize,
    acc: &mut TileAcc<AW>,
) {
    run_microtile_avx2::<NB_IQ4_XS, AW>(t0, t1, i0, j0, acc)
}

/// The NB-generic AVX2 sign-trick microtile (IQ-3): the standing
/// SUBBLK=32 body (NB=8, codegen identical to the pre-IQ-3 form) plus
/// the SUBBLK=16 packed-scales branch ported from upstream
/// tiled-kernel.cpp:321-338 -- one 32-byte load covers TWO 16-element
/// subblocks, so the two per-subblock scales ride a single
/// `_mm256_set_m128i` pair and the madd folds each half with its own
/// scale (the exact-i32 content is unchanged: per subblock
/// scales[sp]*corr_sp accumulated in s order). The sign trick's
/// |w| <= 127 bound holds for EVERY landed format (the grids' Wmax is
/// 43/62/15 vs IQ4_XS's 127), so the grid family runs the SAME
/// sign-trick arm upstream routes through ACTBIAS -- same integer,
/// different lane mechanics.
///
/// # Safety
/// AVX2+FMA must be available at runtime (the caller gates on
/// [`tiled_avx2_supported`]).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn run_microtile_avx2<const NB: usize, const AW: usize>(
    t0: &TileSrc0<256, 1, NB>,
    t1: &TileSrc1<256, 1>,
    i0: usize,
    j0: usize,
    acc: &mut TileAcc<AW>,
) {
    const { assert!(NB == 8 || NB == 16, "the landed formats are SUBBLK=32/16") };
    let subblk = TILE_K / NB;
    const GROUP: usize = 8; // src1 rows per group (one YMM per accumulator)
    debug_assert!(i0 + MICRO <= AW && j0 + MICRO <= AW);

    // The 16 src1 row base pointers (hoisted: upstream recomputes them
    // per (i, g); the loads must see the same bytes either way).
    let mut q1_row: [*const i8; MICRO] = [std::ptr::null(); MICRO];
    for t in 0..MICRO {
        q1_row[t] = t1.q[j0 + t][0].as_ptr();
    }

    for i in 0..MICRO {
        let ar = i0 + i;
        let d0 = t0.d[0][ar];
        let q0 = t0.q[ar][0].as_ptr();
        let scales = &t0.scales[ar][0];
        let acc_row = acc.v[ar].as_mut_ptr();

        for g in (0..MICRO).step_by(GROUP) {
            // eight column accumulators, per upstream's acc[GROUP]
            let mut accv = [_mm256_setzero_si256(); GROUP];
            if subblk == 32 {
                // the standing SUBBLK=32 body (upstream tiled-kernel.cpp:269-297)
                for s in 0..NB {
                    // SAFETY: q0 + s*32 is 32B-aligned (the tile is
                    // #[repr(align(64))] and every q row offset is a
                    // multiple of 256), but we use unaligned loads -- the
                    // guarantees make them alignment-preferring, and no UB
                    // either way.
                    let q0_32 = _mm256_loadu_si256(q0.add(s * subblk) as *const __m256i);
                    // debiased weight w = q0 - 128, then the sign trick:
                    // ax = |w| (unsigned, fits maddubs' u8 operand),
                    // sign(q1, w) = q1 * sgn(w) lane-wise; their maddubs
                    // product sums to sum w*q1 exactly (see module docs).
                    let w = _mm256_sub_epi8(q0_32, _mm256_set1_epi8(-128));
                    let ax = _mm256_sign_epi8(w, w);
                    let scales16 = _mm256_set1_epi16(scales[s] as i16);
                    for t in 0..GROUP {
                        let q1_32 =
                            _mm256_loadu_si256(q1_row[g + t].add(s * subblk) as *const __m256i);
                        let product = _mm256_maddubs_epi16(ax, _mm256_sign_epi8(q1_32, w));
                        accv[t] = _mm256_add_epi32(accv[t], _mm256_madd_epi16(scales16, product));
                    }
                }
            } else {
                // the SUBBLK=16 packed-scales branch (upstream
                // tiled-kernel.cpp:321-338): sp steps by 2 -- one 32-byte
                // load covers subblocks sp (low 128) and sp+1 (high 128)
                for sp in (0..NB).step_by(2) {
                    let q0_32 = _mm256_loadu_si256(q0.add(sp * subblk) as *const __m256i);
                    let w = _mm256_sub_epi8(q0_32, _mm256_set1_epi8(-128));
                    let ax = _mm256_sign_epi8(w, w);
                    let scalesv = _mm256_set_m128i(
                        _mm_set1_epi16(scales[sp + 1] as i16),
                        _mm_set1_epi16(scales[sp] as i16),
                    );
                    for t in 0..GROUP {
                        let q1_32 =
                            _mm256_loadu_si256(q1_row[g + t].add(sp * subblk) as *const __m256i);
                        let product = _mm256_maddubs_epi16(ax, _mm256_sign_epi8(q1_32, w));
                        accv[t] = _mm256_add_epi32(accv[t], _mm256_madd_epi16(scalesv, product));
                    }
                }
            }

            // Reduce the eight accumulators to column sums in
            // acc[0]..acc[7] order, with additions modulo 2^32 -- the
            // upstream hadd tree verbatim.
            let ab = _mm256_hadd_epi32(accv[0], accv[1]);
            let cd = _mm256_hadd_epi32(accv[2], accv[3]);
            let ef = _mm256_hadd_epi32(accv[4], accv[5]);
            let gh = _mm256_hadd_epi32(accv[6], accv[7]);
            let abcd = _mm256_hadd_epi32(ab, cd);
            let efgh = _mm256_hadd_epi32(ef, gh);
            let lo = _mm256_permute2x128_si256::<0x20>(abcd, efgh);
            let hi = _mm256_permute2x128_si256::<0x31>(abcd, efgh);
            let s1_vec = _mm256_add_epi32(lo, hi);

            // epilogue: one i32 -> f32 per column, d0 once, d1-folded FMA
            // into the accumulator
            let src1_d_vec = _mm256_loadu_ps(t1.d[0][j0 + g..].as_ptr());
            let res_vec = _mm256_mul_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(s1_vec));
            let buf_ptr = acc_row.add(j0 + g);
            let current = _mm256_loadu_ps(buf_ptr);
            // SAFETY: 8 f32 at (j0+g) multiple of 8 inside a 256-wide row
            let updated = _mm256_fmadd_ps(res_vec, src1_d_vec, current);
            _mm256_storeu_ps(buf_ptr, updated);
        }
    }
}

/// The K-QUANT AVX2 microtile (IQ-3b): the BIAS/HAS_MIN-generic arm.
/// Three BIAS paths (upstream tiled-kernel.cpp:269-345 verbatim):
///   - BIAS == 0 (Q4_K/Q5_K): a PLAIN `_mm256_maddubs_epi16(q0, q1)` --
///     PMADDUBSW's first operand is UNSIGNED and the second SIGNED, so
///     the raw-code dot needs no bias machinery at all;
///   - BIAS != 0 (Q6_K: 32): the sign trick (w = q0 - BIAS fits i8 for
///     Wmax+BIAS <= 127; maddubs(|w|, sign(q1, w))) -- the same body the
///     IQ4_XS arm runs at BIAS=128.
///     The HAS_MIN chain (upstream :297-310): `s2` accumulates
///     `mins[s] * bsums` per subblock in exact i32 (the per-16 bsums loaded
///     as i32 vectors and summed for SUBBLK=32), and the epilogue folds
///     `result = d0*cvt(s1) - dmin0*cvt(s2)` (fnmadd) before the d1 FMA --
///     ONE cvt per chain per slab, the same fold shape as the VNNI arm
///     (BIT-IDENTICAL, the round-2 claim extended to the mins chain).
///
/// # Safety
/// AVX2+FMA must be available at runtime (the caller gates on
/// [`tiled_avx2_supported`]).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn run_microtile_avx2_kq<
    const NB: usize,
    const AW: usize,
    const BIAS: i32,
    const HAS_MIN: bool,
>(
    t0: &TileSrc0<256, 1, NB>,
    t1: &TileSrc1<256, 1>,
    i0: usize,
    j0: usize,
    acc: &mut TileAcc<AW>,
) {
    const {
        assert!(
            NB == 8 || NB == 16,
            "the landed K-quant classes are SUBBLK=32/16"
        )
    };
    let subblk = TILE_K / NB;
    const GROUP: usize = 8;
    debug_assert!(i0 + MICRO <= AW && j0 + MICRO <= AW);

    let mut q1_row: [*const i8; MICRO] = [std::ptr::null(); MICRO];
    for t in 0..MICRO {
        q1_row[t] = t1.q[j0 + t][0].as_ptr();
    }

    for i in 0..MICRO {
        let ar = i0 + i;
        let d0 = t0.d[0][ar];
        let dmin0 = if HAS_MIN { t0.dmin[0][ar] } else { 0.0 };
        let q0 = t0.q[ar][0].as_ptr();
        let scales = &t0.scales[ar][0];
        let mins = &t0.mins[ar][0];
        let acc_row = acc.v[ar].as_mut_ptr();

        for g in (0..MICRO).step_by(GROUP) {
            let mut accv = [_mm256_setzero_si256(); GROUP];
            let mut s2 = _mm256_setzero_si256();
            if subblk == 32 {
                for s in 0..NB {
                    let q0_32 = _mm256_loadu_si256(q0.add(s * subblk) as *const __m256i);
                    let (ax, w) = if BIAS == 0 {
                        // BIAS == 0: the raw unsigned codes dot the SIGNED
                        // q8 directly (PMADDUBSW u8 x i8) -- no bias chain
                        (q0_32, _mm256_setzero_si256())
                    } else {
                        let w = _mm256_sub_epi8(q0_32, _mm256_set1_epi8(BIAS as i8));
                        (_mm256_sign_epi8(w, w), w)
                    };
                    let scales16 = _mm256_set1_epi16(scales[s] as i16);
                    for t in 0..GROUP {
                        let q1_32 =
                            _mm256_loadu_si256(q1_row[g + t].add(s * subblk) as *const __m256i);
                        let product = if BIAS == 0 {
                            _mm256_maddubs_epi16(q0_32, q1_32)
                        } else {
                            _mm256_maddubs_epi16(ax, _mm256_sign_epi8(q1_32, w))
                        };
                        accv[t] = _mm256_add_epi32(accv[t], _mm256_madd_epi16(scales16, product));
                    }
                    if HAS_MIN {
                        // s2 += mins[s] * (bsums[2s] + bsums[2s+1]) over the
                        // column group's 8 columns (group-major rows; the
                        // + g offsets to THIS group's rows -- upstream's
                        // `... + j0 + g`, missed on first port and caught
                        // by the band table's row-8 divergence)
                        let mut bsums_v = _mm256_loadu_si256(
                            t1.bsums[0][s * 2].as_ptr().add(j0 + g) as *const __m256i,
                        );
                        bsums_v = _mm256_add_epi32(
                            bsums_v,
                            _mm256_loadu_si256(
                                t1.bsums[0][s * 2 + 1].as_ptr().add(j0 + g) as *const __m256i
                            ),
                        );
                        s2 = _mm256_add_epi32(
                            s2,
                            _mm256_mullo_epi32(bsums_v, _mm256_set1_epi32(mins[s])),
                        );
                    }
                }
            } else {
                // SUBBLK == 16 (Q6_K): the packed-scales branch + the
                // sign trick at BIAS=32
                for sp in (0..NB).step_by(2) {
                    let q0_32 = _mm256_loadu_si256(q0.add(sp * subblk) as *const __m256i);
                    let w = _mm256_sub_epi8(q0_32, _mm256_set1_epi8(BIAS as i8));
                    let ax = _mm256_sign_epi8(w, w);
                    let scalesv = _mm256_set_m128i(
                        _mm_set1_epi16(scales[sp + 1] as i16),
                        _mm_set1_epi16(scales[sp] as i16),
                    );
                    for t in 0..GROUP {
                        let q1_32 =
                            _mm256_loadu_si256(q1_row[g + t].add(sp * subblk) as *const __m256i);
                        let product = _mm256_maddubs_epi16(ax, _mm256_sign_epi8(q1_32, w));
                        accv[t] = _mm256_add_epi32(accv[t], _mm256_madd_epi16(scalesv, product));
                    }
                    if HAS_MIN {
                        let bsums_v = _mm256_loadu_si256(
                            t1.bsums[0][sp].as_ptr().add(j0 + g) as *const __m256i
                        );
                        s2 = _mm256_add_epi32(
                            s2,
                            _mm256_mullo_epi32(bsums_v, _mm256_set1_epi32(mins[sp])),
                        );
                        let bsums_v2 = _mm256_loadu_si256(
                            t1.bsums[0][sp + 1].as_ptr().add(j0 + g) as *const __m256i
                        );
                        s2 = _mm256_add_epi32(
                            s2,
                            _mm256_mullo_epi32(bsums_v2, _mm256_set1_epi32(mins[sp + 1])),
                        );
                    }
                }
            }

            // the hadd tree (upstream verbatim)
            let ab = _mm256_hadd_epi32(accv[0], accv[1]);
            let cd = _mm256_hadd_epi32(accv[2], accv[3]);
            let ef = _mm256_hadd_epi32(accv[4], accv[5]);
            let gh = _mm256_hadd_epi32(accv[6], accv[7]);
            let abcd = _mm256_hadd_epi32(ab, cd);
            let efgh = _mm256_hadd_epi32(ef, gh);
            let lo = _mm256_permute2x128_si256::<0x20>(abcd, efgh);
            let hi = _mm256_permute2x128_si256::<0x31>(abcd, efgh);
            let s1_vec = _mm256_add_epi32(lo, hi);

            // epilogue: one cvt per chain, the min fold, the d1 FMA
            let src1_d_vec = _mm256_loadu_ps(t1.d[0][j0 + g..].as_ptr());
            let mut res_vec = _mm256_mul_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(s1_vec));
            if HAS_MIN {
                res_vec = _mm256_fnmadd_ps(_mm256_set1_ps(dmin0), _mm256_cvtepi32_ps(s2), res_vec);
            }
            let buf_ptr = acc_row.add(j0 + g);
            let current = _mm256_loadu_ps(buf_ptr);
            let updated = _mm256_fmadd_ps(res_vec, src1_d_vec, current);
            _mm256_storeu_ps(buf_ptr, updated);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::microtile::run_microtile_scalar;
    use super::super::microtile::run_microtile_scalar_iq4xs;
    use super::super::tile::TileAcc;
    use super::super::unpack::{unpack_iq2_xs, unpack_iq3_xxs, unpack_iq4_xs, unpack_src1_q8_k};
    use super::*;
    use crate::ggml::blocks::{BlockIQ2XS, BlockIQ3XXS, BlockIQ4XS, BlockQ8K};
    use crate::ggml::helpers::f32_to_f16;

    fn make_blocks(seed: u64, n_blocks: usize) -> Vec<BlockIQ4XS> {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        (0..n_blocks)
            .map(|_| BlockIQ4XS {
                d: f32_to_f16(0.05 + rng.random::<f32>() * 0.5),
                scales_h: rng.random::<u16>(),
                scales_l: std::array::from_fn(|_| rng.random::<u8>()),
                qs: std::array::from_fn(|_| rng.random::<u8>()),
            })
            .collect()
    }

    /// avx2-vs-scalar-tiled over full 16x16 microtiles: the reassociation
    /// class (identical exact-i32 slab content; f32 fold differences only).
    /// Prints the measured band at this shape (the deterministic seed keeps
    /// the printed number stable for the status entry).
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn microtile_avx2_vs_scalar_band() {
        if !tiled_avx2_supported() {
            eprintln!("SKIP: host lacks AVX2+FMA");
            return;
        }
        let weights = make_blocks(4242, 256);
        let acts: Vec<f32> = (0..64 * 256)
            .map(|i| ((i as i64 * 2654435761).rem_euclid(65521) as f32 / 65521.0) - 0.5)
            .collect();
        let mut q8rows: Vec<Vec<BlockQ8K>> = Vec::new();
        for r in 0..64 {
            let mut blocks = vec![unsafe { std::mem::zeroed::<BlockQ8K>() }]; // 1 slab
            crate::ggml::quantize::quantize_row_q8_k(&acts[r * 256..(r + 1) * 256], &mut blocks);
            q8rows.push(blocks);
        }
        let row_refs: Vec<&[BlockQ8K]> = q8rows.iter().map(|r| r.as_slice()).collect();

        let mut t0: TileSrc0<256, 1, NB_IQ4_XS> = TileSrc0::zeroed();
        unpack_iq4_xs(&weights, 1, 256, &mut t0);
        let mut t1: TileSrc1<256, 1> = TileSrc1::zeroed();
        unpack_src1_q8_k(&row_refs, 0, 64, &mut t1);

        // four 16x16 microtile positions incl. non-zero bases
        for (i0, j0) in [(0usize, 0usize), (16, 16), (128, 32), (240, 48)] {
            let mut a_s: TileAcc<256> = TileAcc::zeroed();
            let mut a_x: TileAcc<256> = TileAcc::zeroed();
            run_microtile_scalar_iq4xs(&t0, &t1, i0, j0, &mut a_s);
            unsafe { run_microtile_avx2_iq4xs(&t0, &t1, i0, j0, &mut a_x) };
            let mut max_rel = 0.0f32;
            let mut max_abs = 0.0f32;
            for i in 0..MICRO {
                for j in 0..MICRO {
                    let r = a_s.v[i0 + i][j0 + j];
                    let o = a_x.v[i0 + i][j0 + j];
                    let d = (r - o).abs();
                    max_abs = max_abs.max(d);
                    let rel = d / r.abs().max(1e-3);
                    max_rel = max_rel.max(rel);
                }
            }
            eprintln!("avx2 microtile @({i0},{j0}): max_abs={max_abs:.3e} max_rel={max_rel:.3e}");
            assert!(
                max_rel <= 1e-4,
                "reassociation band exceeded: {max_rel:.3e}"
            );
        }
    }

    /// Determinism: the AVX2 arm is bit-stable across calls (the loads read
    /// only the tiles; the hadd tree is fixed).
    /// The IQ-3 SUBBLK=16 packed-scales branch (NB=16, the iq2_xs/iq2_s
    /// class): the generalized AVX2 arm vs the NB-generic scalar
    /// reference at the documented reassociation band, plus determinism
    /// and the value-liveness guard. Laptop-runnable (AVX2+FMA).
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn microtile_avx2_grid_nb16_vs_scalar_band() {
        use super::super::tile::TileSrc0;
        use rand::{Rng, SeedableRng};
        if !tiled_avx2_supported() {
            eprintln!("SKIP: host lacks AVX2+FMA");
            return;
        }
        let mut rng = rand::rngs::StdRng::seed_from_u64(0x6210);
        let d = f32_to_f16(0.05 + rng.random::<f32>() * 0.5);
        let w2xs: Vec<BlockIQ2XS> = (0..256)
            .map(|_| BlockIQ2XS {
                d,
                qs: std::array::from_fn(|_| rng.random::<u16>()),
                scales: std::array::from_fn(|_| rng.random::<u8>()),
            })
            .collect();
        let acts: Vec<f32> = (0..16 * 256)
            .map(|_| rng.random::<f32>() * 2.0 - 1.0)
            .collect();
        let mut q8blk = vec![unsafe { std::mem::zeroed::<BlockQ8K>() }];
        crate::ggml::quantize::quantize_row_q8_k(&acts[..256], &mut q8blk);
        let row_refs: Vec<&[BlockQ8K]> = (0..16).map(|_| q8blk[0..].as_ref()).collect();
        // heap-construct the big tiles (the debug-frame stack lesson)
        fn t0_16() -> Box<TileSrc0<256, 1, 16>> {
            Box::new(TileSrc0::zeroed())
        }
        fn t1_256(rows: &[&[BlockQ8K]]) -> Box<super::super::tile::TileSrc1<256, 1>> {
            let mut t = Box::new(super::super::tile::TileSrc1::zeroed());
            unpack_src1_q8_k(rows, 0, 16, &mut t);
            t
        }
        let mut t0 = t0_16();
        unpack_iq2_xs(&w2xs, 1, 256, &mut t0);
        let t1 = t1_256(&row_refs);

        let mut acc_scalar: Box<TileAcc<256>> = Box::new(TileAcc::zeroed());
        run_microtile_scalar::<256, 256, 256, 16>(&t0, &t1, 0, 0, &mut acc_scalar);
        let mut acc_avx2: Box<TileAcc<256>> = Box::new(TileAcc::zeroed());
        // SAFETY: gated on the runtime AVX2 probe above
        unsafe { run_microtile_avx2::<16, 256>(&t0, &t1, 0, 0, &mut acc_avx2) };
        let mut acc_avx2_2: Box<TileAcc<256>> = Box::new(TileAcc::zeroed());
        // SAFETY: gated above
        unsafe { run_microtile_avx2::<16, 256>(&t0, &t1, 0, 0, &mut acc_avx2_2) };
        for i in 0..MICRO {
            for j in 0..MICRO {
                assert_eq!(
                    acc_avx2.v[i][j].to_bits(),
                    acc_avx2_2.v[i][j].to_bits(),
                    "det"
                );
                let d = (acc_avx2.v[i][j] - acc_scalar.v[i][j]).abs();
                assert!(
                    d <= 1e-4 * acc_scalar.v[i][j].abs().max(1e-3),
                    "iq2_xs band exceeded at ({i},{j}): avx2={} scalar={}",
                    acc_avx2.v[i][j],
                    acc_scalar.v[i][j]
                );
            }
        }
        assert!(acc_scalar.v[0][0] != 0.0);
    }

    /// The IQ-3 grid arm at the NB=8 geometry (iq3_xxs): the generalized
    /// AVX2 arm (SUBBLK=32 branch -- the codegen the IQ4_XS class has
    /// always run) vs the scalar reference, banded.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn microtile_avx2_grid_nb8_vs_scalar_band() {
        use super::super::tile::TileSrc0;
        use super::super::unpack::NB_IQ4_XS;
        use rand::{Rng, SeedableRng};
        if !tiled_avx2_supported() {
            eprintln!("SKIP: host lacks AVX2+FMA");
            return;
        }
        let mut rng = rand::rngs::StdRng::seed_from_u64(0x6211);
        let d = f32_to_f16(0.05 + rng.random::<f32>() * 0.5);
        let w3xxs: Vec<BlockIQ3XXS> = (0..256)
            .map(|_| BlockIQ3XXS {
                d,
                qs: std::array::from_fn(|_| rng.random::<u8>()),
            })
            .collect();
        let acts: Vec<f32> = (0..16 * 256)
            .map(|_| rng.random::<f32>() * 2.0 - 1.0)
            .collect();
        let mut q8blk = vec![unsafe { std::mem::zeroed::<BlockQ8K>() }];
        crate::ggml::quantize::quantize_row_q8_k(&acts[..256], &mut q8blk);
        let row_refs: Vec<&[BlockQ8K]> = (0..16).map(|_| q8blk[0..].as_ref()).collect();
        fn t0_8() -> Box<TileSrc0<256, 1, 8>> {
            Box::new(TileSrc0::zeroed())
        }
        fn t1_256(rows: &[&[BlockQ8K]]) -> Box<super::super::tile::TileSrc1<256, 1>> {
            let mut t = Box::new(super::super::tile::TileSrc1::zeroed());
            unpack_src1_q8_k(rows, 0, 16, &mut t);
            t
        }
        let mut t0 = t0_8();
        unpack_iq3_xxs(&w3xxs, 1, 256, &mut t0);
        let t1 = t1_256(&row_refs);

        let mut acc_scalar: Box<TileAcc<256>> = Box::new(TileAcc::zeroed());
        run_microtile_scalar::<256, 256, 256, NB_IQ4_XS>(&t0, &t1, 0, 0, &mut acc_scalar);
        let mut acc_avx2: Box<TileAcc<256>> = Box::new(TileAcc::zeroed());
        // SAFETY: gated on the runtime AVX2 probe above
        unsafe { run_microtile_avx2::<NB_IQ4_XS, 256>(&t0, &t1, 0, 0, &mut acc_avx2) };
        for i in 0..MICRO {
            for j in 0..MICRO {
                let d = (acc_avx2.v[i][j] - acc_scalar.v[i][j]).abs();
                assert!(
                    d <= 1e-4 * acc_scalar.v[i][j].abs().max(1e-3),
                    "iq3_xxs band exceeded at ({i},{j})"
                );
            }
        }
        assert!(acc_scalar.v[0][0] != 0.0);
    }

    /// IQ-3b: the K-QUANT microtile admission (born-split, one test per
    /// format -- the debug-build stack slots of a three-case macro made
    /// the monolith overflow the 2 MiB test stack). Each format:
    /// (a) the scalar-tiled reference vs the element-by-element
    /// doc-formula mirror (BIT-EXACT, the fold pin), (b) the avx2 KQ arm
    /// vs the scalar reference (the standing reassociation band),
    /// (c) a value-liveness guard. The vnni-vs-avx2 bit-identity pin is
    /// fishtank-hosted (the KQ vnni test in microtile_avx512).
    macro_rules! kq_admission {
        ($test_name:ident, $name:expr, $blkty:ty, $unpack:path, $nb:expr,
         $bias:expr, $has_min:expr, $mkblk:expr) => {
            #[test]
            #[cfg(target_arch = "x86_64")]
            fn $test_name() {
                use super::super::microtile::run_microtile_scalar_kq;
                use super::super::tile::{TileAcc, TileSrc0, TileSrc1, NB_MAX};
                use super::super::unpack::{unpack_src1_q8_k, $unpack};
                use crate::ggml::blocks::{$blkty, BlockQ8K};
                use rand::{Rng, SeedableRng};
                if !tiled_avx2_supported() {
                    eprintln!("SKIP: host lacks AVX2+FMA");
                    return;
                }
                let mut rng = rand::rngs::StdRng::seed_from_u64(0x6B1D);
                let acts: Vec<f32> = (0..16 * 256)
                    .map(|_| rng.random::<f32>() * 2.0 - 1.0)
                    .collect();
                let mut q8rows: Vec<Vec<BlockQ8K>> = Vec::new();
                for r in 0..16 {
                    let mut blocks = vec![unsafe { std::mem::zeroed::<BlockQ8K>() }];
                    crate::ggml::quantize::quantize_row_q8_k(
                        &acts[r * 256..(r + 1) * 256],
                        &mut blocks,
                    );
                    q8rows.push(blocks);
                }
                let row_refs: Vec<&[BlockQ8K]> = q8rows.iter().map(|r| r.as_slice()).collect();

                let w: Vec<$blkty> = (0..256).map(|_| $mkblk(&mut rng)).collect();
                let mut t0 = TileSrc0::<256, 1, $nb>::zeroed();
                $unpack(&w, 1, 256, &mut t0);
                let mut t1 = TileSrc1::<256, 1>::zeroed();
                unpack_src1_q8_k(&row_refs, 0, 16, &mut t1);

                let mut acc_scalar = TileAcc::<256>::zeroed();
                run_microtile_scalar_kq::<256, 256, 256, $nb, $bias, $has_min>(
                    &t0,
                    &t1,
                    0,
                    0,
                    &mut acc_scalar,
                );

                // (a) the doc-formula mirror, element by element
                let subblk = 256 / $nb;
                let ns = subblk / 16;
                for j in 0..16 {
                    let d1 = t1.d[0][j];
                    let mut bsums_row = [0i32; NB_MAX];
                    for (g, b) in bsums_row.iter_mut().enumerate() {
                        *b = t1.bsums[0][g][j];
                    }
                    for i in 0..16 {
                        let d0 = t0.d[0][i];
                        let dmin0 = t0.dmin[0][i];
                        let mut macc = 0.0f32;
                        for sb in 0..$nb {
                            let mut corr = 0i32;
                            for e in 0..subblk {
                                corr += (t0.q[i][0][sb * subblk + e] as i32 - $bias)
                                    * t1.q[j][0][sb * subblk + e] as i32;
                            }
                            macc += d0 * (t0.scales[i][0][sb] * corr) as f32;
                            if $has_min {
                                let mut bsum = 0i32;
                                for u in 0..ns {
                                    bsum += bsums_row[sb * ns + u];
                                }
                                macc -= dmin0 * (t0.mins[i][0][sb] * bsum) as f32;
                            }
                        }
                        let want = d1 * macc;
                        assert_eq!(
                            acc_scalar.v[i][j].to_bits(),
                            want.to_bits(),
                            "{} fold mismatch at ({i},{j})",
                            $name
                        );
                    }
                }
                assert!(acc_scalar.v[0][0] != 0.0, "{}: vacuous", $name);

                // (b) the avx2 band vs the scalar reference
                let mut acc_avx2 = TileAcc::<256>::zeroed();
                // SAFETY: gated on the runtime AVX2 probe above
                unsafe {
                    run_microtile_avx2_kq::<$nb, 256, $bias, $has_min>(
                        &t0,
                        &t1,
                        0,
                        0,
                        &mut acc_avx2,
                    )
                };
                let mut worst = 0.0f32;
                for i in 0..16 {
                    for j in 0..16 {
                        let dd = (acc_avx2.v[i][j] - acc_scalar.v[i][j]).abs();
                        let rel = dd / acc_scalar.v[i][j].abs().max(1e-3);
                        worst = worst.max(rel);
                        assert!(
                            rel <= 1e-3,
                            "{} band exceeded at ({i},{j}): avx2={} scalar={}",
                            $name,
                            acc_avx2.v[i][j],
                            acc_scalar.v[i][j]
                        );
                    }
                }
                eprintln!("{}: worst avx2-vs-scalar rel {worst:.3e}", $name);
            }
        };
    }

    kq_admission!(
        microtile_kq_q4k,
        "q4_k",
        BlockQ4K,
        unpack_q4_k,
        { crate::ggml::tiled::unpack::NB_Q4_K },
        0,
        true,
        |rng: &mut rand::rngs::StdRng| BlockQ4K {
            d: f32_to_f16(0.05 + rng.random::<f32>() * 0.5),
            dmin: f32_to_f16(0.02 + rng.random::<f32>() * 0.3),
            scales: std::array::from_fn(|_| rng.random::<u8>()),
            qs: std::array::from_fn(|_| rng.random::<u8>()),
        }
    );
    kq_admission!(
        microtile_kq_q5k,
        "q5_k",
        BlockQ5K,
        unpack_q5_k,
        { crate::ggml::tiled::unpack::NB_Q4_K },
        0,
        true,
        |rng: &mut rand::rngs::StdRng| BlockQ5K {
            d: f32_to_f16(0.05 + rng.random::<f32>() * 0.5),
            dmin: f32_to_f16(0.02 + rng.random::<f32>() * 0.3),
            scales: std::array::from_fn(|_| rng.random::<u8>()),
            qh: std::array::from_fn(|_| rng.random::<u8>()),
            qs: std::array::from_fn(|_| rng.random::<u8>()),
        }
    );
    kq_admission!(
        microtile_kq_q6k,
        "q6_k",
        BlockQ6K,
        unpack_q6_k,
        { crate::ggml::tiled::unpack::NB_Q6_K },
        32,
        false,
        |rng: &mut rand::rngs::StdRng| BlockQ6K {
            d: f32_to_f16(0.05 + rng.random::<f32>() * 0.5),
            ql: std::array::from_fn(|_| rng.random::<u8>()),
            qh: std::array::from_fn(|_| rng.random::<u8>()),
            scales: std::array::from_fn(|_| rng.random::<u8>() as i8),
        }
    );

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn microtile_avx2_deterministic() {
        if !tiled_avx2_supported() {
            eprintln!("SKIP: host lacks AVX2+FMA");
            return;
        }
        let weights = make_blocks(77, 16);
        let acts: Vec<f32> = (0..16 * 256)
            .map(|i| ((i as i64 * 48271).rem_euclid(8191) as f32 / 8191.0) - 0.3)
            .collect();
        let mut q8rows: Vec<Vec<BlockQ8K>> = Vec::new();
        for r in 0..16 {
            let mut blocks = vec![unsafe { std::mem::zeroed::<BlockQ8K>() }];
            crate::ggml::quantize::quantize_row_q8_k(&acts[r * 256..(r + 1) * 256], &mut blocks);
            q8rows.push(blocks);
        }
        let row_refs: Vec<&[BlockQ8K]> = q8rows.iter().map(|r| r.as_slice()).collect();

        let mut t0: TileSrc0<256, 1, NB_IQ4_XS> = TileSrc0::zeroed();
        let mut t1: TileSrc1<256, 1> = TileSrc1::zeroed();
        unpack_iq4_xs(&weights, 1, 16, &mut t0);
        unpack_src1_q8_k(&row_refs, 0, 16, &mut t1);

        let mut a1: TileAcc<256> = TileAcc::zeroed();
        let mut a2: TileAcc<256> = TileAcc::zeroed();
        unsafe { run_microtile_avx2_iq4xs(&t0, &t1, 0, 0, &mut a1) };
        unsafe { run_microtile_avx2_iq4xs(&t0, &t1, 0, 0, &mut a2) };
        for i in 0..MICRO {
            for j in 0..MICRO {
                assert_eq!(a1.v[i][j].to_bits(), a2.v[i][j].to_bits());
            }
        }
    }
}
