//! The IQ-1 scalar microtile -- the REFERENCE arm of the tiled matmul
//! (docs/iq-tiled-design.md), a direct port of upstream
//! `tiled_run_microtile_scalar` at the pin 279ba5e9
//! (ggml/src/ggml-cpu/tiled/tiled-kernel.cpp:15) specialized to IQ4_XS
//! (SUBBLK=32, NB=8, BIAS=128, HAS_MIN=false, the sign-trick family: no
//! bsums correction needed).
//!
//! FOLD OF RECORD (the verification story's anchor -- every band claim
//! in the design measures against THIS fold):
//! per microtile call (one 256-K slab), per output element (i, j):
//!
//! ```text
//! corr(i,j,s) = sum_{e<32} (q0[i][s*32+e] - 128) * q1[j][s*32+e]   (exact i32)
//! macc(i,j)   = sum_{s<8} d0[i] * (scales[i][s] * corr(i,j,s)) as f32
//! acc[i][j]  += d1[j] * macc(i,j)                                  (f32, per slab)
//! ```
//!
//! which is upstream's exact op sequence (`acc[i][j] += (float)d *
//! (float)(scale * corr)` per subblock; `buf += src1.d * acc` per slab).
//! DEVIATION (recorded): upstream computes `corr = raw - BIAS*bsum` from
//! the BIASED raw dot and the src1 bsums; we compute the debiased dot
//! directly. The two are equal as exact integers iff
//! `bsum == sum_{e<32} q1` -- which is quantize_row_q8_k's own
//! construction (pinned by the IQ-0 proptest identities), so both forms
//! describe the same integer; ours removes the bsums input entirely
//! (the AVX2 sign-trick arm never reads bsums either) and with it one
//! more way the arms could drift.
//!
//! The integer content is IDENTICAL to the AVX2 arm and to the scalar
//! vec_dot generic's per-block sums FOR ALL INPUTS (the flagship Verus
//! proof, verus-verified/ggml_tiled_unpack.rs
//! `iq4xs_slab_sums_equal_generic`): per-(i,j,s), scales[i][s] * corr
//! is the same exact i32 in every arm. Only the f32 epilogue folds
//! differ (see the driver docs for the band table).

use super::tile::{TileAcc, TileSrc0, TileSrc1, MICRO, NB_MAX, TILE_K};
use super::unpack::NB_IQ4_XS;

/// The MAC body atom (component 1 of the shard split, 2026-12-10l): the
/// per-subblock debiased integer dot, `sum_e (q0[e] - 128) * q1[e]`,
/// exact in i32. For ALL u8 x i8 payloads |term| <= 128*128 and 32
/// terms give |corr| <= 524,288 << i32::MAX (the raw no-LUT bound this
/// component's Kani shard pins; the tighter production bound 520,192
/// through the biased-LUT range is the Verus lemma
/// iq4xs_slab_sum_no_overflow).
#[inline]
fn corr_iq4xs_subblock(q0_sub: &[u8], q1_sub: &[i8]) -> i32 {
    debug_assert!(q0_sub.len() == 32 && q1_sub.len() == 32);
    let mut corr = 0i32;
    for e in 0..32 {
        corr += (q0_sub[e] as i32 - 128) * q1_sub[e] as i32;
    }
    corr
}

/// The epilogue term (component 2): `d0 * (scale * corr) as f32` --
/// upstream's per-subblock f32 fold. The i32 product is exact for all
/// production inputs (|scale| <= 32 pinned by the unpacker's [-32,31]
/// stored range, |corr| <= 524,288 pinned by the MAC shard -> |product|
/// <= 16,777,216); the f32 side cannot panic (Rust f32 arithmetic never
/// panics) and its magnitudes are the Verus/proptest lane (recorded).
#[inline]
fn epilogue_term_iq4xs(scale: i32, corr: i32, d0: f32) -> f32 {
    d0 * (scale * corr) as f32
}

/// One output element's full fold over the 8 subblocks (the per-(i,j)
/// cell -- upstream's inner loop body of tiled_run_microtile_scalar).
/// The function boundary is the Kani shard seam (2a): the deleted 16x16
/// no-panic monolith's value surface at 1/256th the term count, exactly
/// the per-(i,j)-column carve-up the recorded consolidation trigger
/// named.
#[inline]
fn microtile_cell_iq4xs(
    q0: &[u8; TILE_K],
    scales: &[i32; NB_IQ4_XS],
    d0: f32,
    q1: &[i8; TILE_K],
    d1: f32,
) -> f32 {
    // macc accumulates the per-subblock terms in s order -- the
    // upstream scalar fold, bit-exact against
    // tiled_run_microtile_scalar's acc[i][j] contribution
    let mut macc = 0.0f32;
    for s in 0..NB_IQ4_XS {
        let corr = corr_iq4xs_subblock(&q0[32 * s..32 * s + 32], &q1[32 * s..32 * s + 32]);
        macc += epilogue_term_iq4xs(scales[s], corr, d0);
    }
    d1 * macc
}

/// Accumulate one 16x16 microtile (src0 rows [i0, i0+16) x src1 rows
/// [j0, j0+16)) over ONE 256-element K slab into the macrotile
/// accumulator.
///
/// Both tiles hold a single slab (SLABS=1 -- the driver sweeps K in
/// slabs and re-unpacks per slab; the multi-slab narrow path is IQ-2
/// scope). `ROWS` generic exists for the fixed-dim Kani harness class:
/// production instantiates 256, Kani 16.
///
/// No clipping: the tiles' pad rows are ZERO by construction (the
/// driver zero-pads src0 tail rows; unpack_src1_q8_k pads the ragged m
/// tail), so microtiles may run past a ragged window edge and the pad
/// results are defined zeros the store never emits.
#[inline]
pub fn run_microtile_scalar_iq4xs<const R0: usize, const R1: usize, const AW: usize>(
    t0: &TileSrc0<R0, 1, NB_IQ4_XS>,
    t1: &TileSrc1<R1, 1>,
    i0: usize,
    j0: usize,
    acc: &mut TileAcc<AW>,
) {
    debug_assert!(i0 + MICRO <= R0);
    debug_assert!(j0 + MICRO <= R1);
    debug_assert!(i0 + MICRO <= AW && j0 + MICRO <= AW);
    for j in 0..MICRO {
        let br = j0 + j;
        let q1 = &t1.q[br][0];
        let d1 = t1.d[0][br];
        for i in 0..MICRO {
            let ar = i0 + i;
            // the storeback (component 3): the ONLY write this microtile
            // makes, to the one anchored cell -- the containment law the
            // addressing shard pins with sentinel-dirty accumulators
            acc.v[ar][br] +=
                microtile_cell_iq4xs(&t0.q[ar][0], &t0.scales[ar][0], t0.d[0][ar], q1, d1);
        }
    }
}

// ---------------------------------------------------------------------------
// IQ-3: the NB-GENERIC scalar microtile (the grid family's reference arm)
// ---------------------------------------------------------------------------

/// SUBBLK for a scale-slot count: `SUBBLK = TILE_K / NB` (NB=8 -> 32,
/// the IQ4_XS class; NB=16 -> 16, the iq2_xs/iq2_s class). Upstream's
/// template pair <SUBBLK, NB> collapses to one constant.
pub const fn subblk_of_nb(nb: usize) -> usize {
    TILE_K / nb
}

/// The per-(i,j) cell over `NB` subblocks of `SUBBLK` elements: the
/// SAME fold as [`microtile_cell_iq4xs`] with the subblock geometry
/// derived from NB (upstream `tiled_run_microtile_scalar`'s generic
/// form -- per-subblock `macc += d0 * (scale*corr) as f32` in s order).
/// At NB=8 this is bit-identical to the IQ4_XS cell (the delegation
/// pin below); the grid family's reference fold.
#[inline]
fn microtile_cell_generic<const NB: usize>(
    q0: &[u8; TILE_K],
    scales: &[i32; NB],
    d0: f32,
    q1: &[i8; TILE_K],
    d1: f32,
) -> f32 {
    const { assert!(NB == 8 || NB == 16, "the landed formats are SUBBLK=32/16") };
    let subblk = subblk_of_nb(NB);
    let mut macc = 0.0f32;
    for s in 0..NB {
        let mut corr = 0i32;
        for e in 0..subblk {
            corr += (q0[s * subblk + e] as i32 - 128) * q1[s * subblk + e] as i32;
        }
        macc += d0 * (scales[s] * corr) as f32;
    }
    d1 * macc
}

/// The NB-generic scalar microtile (IQ-3): the grid family's reference
/// arm and the driver's scalar arm for every landed format. NB=8 must
/// reproduce [`run_microtile_scalar_iq4xs`] BIT-FOR-BIT (the
/// `microtile_scalar_generic_matches_iq4xs` pin -- same loop structure,
/// same fold order).
#[inline]
pub fn run_microtile_scalar<const R0: usize, const R1: usize, const AW: usize, const NB: usize>(
    t0: &TileSrc0<R0, 1, NB>,
    t1: &TileSrc1<R1, 1>,
    i0: usize,
    j0: usize,
    acc: &mut TileAcc<AW>,
) {
    debug_assert!(i0 + MICRO <= R0);
    debug_assert!(j0 + MICRO <= R1);
    debug_assert!(i0 + MICRO <= AW && j0 + MICRO <= AW);
    for j in 0..MICRO {
        let br = j0 + j;
        let q1 = &t1.q[br][0];
        let d1 = t1.d[0][br];
        for i in 0..MICRO {
            let ar = i0 + i;
            acc.v[ar][br] +=
                microtile_cell_generic::<NB>(&t0.q[ar][0], &t0.scales[ar][0], t0.d[0][ar], q1, d1);
        }
    }
}

// ---------------------------------------------------------------------------
// IQ-3b: the K-QUANT scalar reference microtile (BIAS/HAS_MIN-generic)
// ---------------------------------------------------------------------------

/// The K-quant per-(i,j) cell: per subblock, `corr = Σ (code - BIAS)*q`
/// (exact i32) and the min term `bsum = Σ q` over the subblock (the
/// per-16 bsums summed), folded as upstream's tiled_run_microtile_scalar
/// (tiled-kernel.cpp:49-77): `macc += d0*(scale*corr) - dmin0*(min*bsum)`
/// per subblock in s order. At <NB=8, BIAS=0, HAS_MIN=true> this is
/// Q4_K/Q5_K; at <NB=16, BIAS=32, HAS_MIN=false> it is Q6_K (the debias
/// inside corr).
#[inline]
fn microtile_cell_kq<const NB: usize, const BIAS: i32, const HAS_MIN: bool>(
    q0: &[u8; TILE_K],
    scales: &[i32; NB],
    mins: &[i32; NB],
    d0: f32,
    dmin0: f32,
    q1: &[i8; TILE_K],
    d1: f32,
    bsums_row: &[i32; NB_MAX],
) -> f32 {
    const {
        assert!(
            NB == 8 || NB == 16,
            "the landed K-quant classes are SUBBLK=32/16"
        )
    };
    let subblk = subblk_of_nb(NB);
    let ns = subblk / 16;
    let mut macc = 0.0f32;
    for s in 0..NB {
        let mut corr = 0i32;
        for e in 0..subblk {
            corr += (q0[s * subblk + e] as i32 - BIAS) * q1[s * subblk + e] as i32;
        }
        macc += d0 * (scales[s] * corr) as f32;
        if HAS_MIN {
            let mut bsum = 0i32;
            for u in 0..ns {
                bsum += bsums_row[s * ns + u];
            }
            macc -= dmin0 * (mins[s] * bsum) as f32;
        }
    }
    d1 * macc
}

/// The K-quant scalar-tiled microtile (IQ-3b): the reference arm. The
/// bsums are GATHERED per activation row (group-major tile -> a stack
/// row) -- the scalar reference's cost shape; the SIMD arms read the
/// group-major layout directly. The avx2/vnni arms gate against this
/// (avx2-vs-scalar: the standing reassociation band; vnni-vs-avx2:
/// BIT-IDENTICAL, the round-2 claim extended to the mins chain).
#[inline]
pub fn run_microtile_scalar_kq<
    const R0: usize,
    const R1: usize,
    const AW: usize,
    const NB: usize,
    const BIAS: i32,
    const HAS_MIN: bool,
>(
    t0: &TileSrc0<R0, 1, NB>,
    t1: &TileSrc1<R1, 1>,
    i0: usize,
    j0: usize,
    acc: &mut TileAcc<AW>,
) {
    debug_assert!(i0 + MICRO <= R0);
    debug_assert!(j0 + MICRO <= R1);
    debug_assert!(i0 + MICRO <= AW && j0 + MICRO <= AW);
    for j in 0..MICRO {
        let br = j0 + j;
        let q1 = &t1.q[br][0];
        let d1 = t1.d[0][br];
        // gather the row's per-16 bsums (group-major [slab][group][row])
        let mut bsums_row = [0i32; NB_MAX];
        for (g, b) in bsums_row.iter_mut().enumerate() {
            *b = t1.bsums[0][g][br];
        }
        for i in 0..MICRO {
            let ar = i0 + i;
            acc.v[ar][br] += microtile_cell_kq::<NB, BIAS, HAS_MIN>(
                &t0.q[ar][0],
                &t0.scales[ar][0],
                &t0.mins[ar][0],
                t0.d[0][ar],
                t0.dmin[0][ar],
                q1,
                d1,
                &bsums_row,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tile::{TileAcc, TILE_K};
    use super::super::unpack::{unpack_iq4_xs, unpack_src1_q8_k, KVALUES_IQ4NL_BIASED};
    use super::*;
    use crate::ggml::blocks::{BlockIQ4XS, BlockQ8K};
    use crate::ggml::helpers::f32_to_f16;
    use rand::{Rng, SeedableRng};

    /// The NB-generic scalar microtile's delegation pin: at NB=8 it must
    /// reproduce the IQ4_XS-specialized body BIT-FOR-BIT (same loop
    /// structure, same fold order -- the driver routes every format
    /// through the generic form, so this pin is what keeps the verified
    /// IQ-1 body as the reference).
    #[test]
    fn microtile_scalar_generic_matches_iq4xs() {
        let weights = make_blocks(9182, 256);
        let acts: Vec<f32> = (0..16 * TILE_K)
            .map(|i| ((i as i64 * 2654435761).rem_euclid(9973) as f32 / 9973.0) - 0.5)
            .collect();
        let q8rows: Vec<Vec<BlockQ8K>> = (0..16)
            .map(|r| make_q8k(&acts[r * TILE_K..(r + 1) * TILE_K]))
            .collect();
        let row_refs: Vec<&[BlockQ8K]> = q8rows.iter().map(|r| r.as_slice()).collect();

        let mut t0: TileSrc0<256, 1, NB_IQ4_XS> = TileSrc0::zeroed();
        unpack_iq4_xs(&weights, 1, 256, &mut t0);
        let mut t1: TileSrc1<256, 1> = TileSrc1::zeroed();
        unpack_src1_q8_k(&row_refs, 0, 16, &mut t1);

        let mut a_ref: TileAcc<256> = TileAcc::zeroed();
        run_microtile_scalar_iq4xs(&t0, &t1, 0, 0, &mut a_ref);
        let mut a_gen: TileAcc<256> = TileAcc::zeroed();
        run_microtile_scalar::<256, 256, 256, NB_IQ4_XS>(&t0, &t1, 0, 0, &mut a_gen);
        for i in 0..MICRO {
            for j in 0..MICRO {
                assert_eq!(
                    a_ref.v[i][j].to_bits(),
                    a_gen.v[i][j].to_bits(),
                    "generic(NB=8) vs iq4xs fold mismatch at ({i},{j})"
                );
            }
        }
        assert!(a_ref.v[0][0] != 0.0);
    }

    /// The grid family's reference fold (IQ-3): for EVERY landed format,
    /// one microtile call over one slab must equal, BIT-EXACTLY, the
    /// same NB-generic fold computed element-by-element from the same
    /// tile (the doc-formula mirror at the format's own SUBBLK/NB --
    /// the microtile_scalar_fold_matches_doc_formula pattern).
    #[test]
    fn microtile_scalar_grid_fold_matches_doc_formula() {
        use super::super::unpack::{
            unpack_iq2_s, unpack_iq2_xs, unpack_iq2_xxs, unpack_iq3_s, unpack_iq3_xxs,
        };
        use crate::ggml::blocks::{BlockIQ2S, BlockIQ2XS, BlockIQ2XXS, BlockIQ3S, BlockIQ3XXS};

        let mut rng = rand::rngs::StdRng::seed_from_u64(0x600D1);
        let d = |rng: &mut rand::rngs::StdRng| f32_to_f16(0.05 + rng.random::<f32>() * 0.5);

        // random blocks per format (any bytes are valid grid indices --
        // the tables are all-entries-defined, pinned by the IQ-0
        // no-panic harnesses)
        let w2xxs: Vec<BlockIQ2XXS> = (0..256)
            .map(|_| BlockIQ2XXS {
                d: d(&mut rng),
                qs: std::array::from_fn(|_| rng.random::<u16>()),
            })
            .collect();
        let w2xs: Vec<BlockIQ2XS> = (0..256)
            .map(|_| BlockIQ2XS {
                d: d(&mut rng),
                qs: std::array::from_fn(|_| rng.random::<u16>()),
                scales: std::array::from_fn(|_| rng.random::<u8>()),
            })
            .collect();
        let w2s: Vec<BlockIQ2S> = (0..256)
            .map(|_| BlockIQ2S {
                d: d(&mut rng),
                qs: std::array::from_fn(|_| rng.random::<u8>()),
                qh: std::array::from_fn(|_| rng.random::<u8>()),
                scales: std::array::from_fn(|_| rng.random::<u8>()),
            })
            .collect();
        let w3xxs: Vec<BlockIQ3XXS> = (0..256)
            .map(|_| BlockIQ3XXS {
                d: d(&mut rng),
                qs: std::array::from_fn(|_| rng.random::<u8>()),
            })
            .collect();
        let w3s: Vec<BlockIQ3S> = (0..256)
            .map(|_| BlockIQ3S {
                d: d(&mut rng),
                qs: std::array::from_fn(|_| rng.random::<u8>()),
                qh: std::array::from_fn(|_| rng.random::<u8>()),
                signs: std::array::from_fn(|_| rng.random::<u8>()),
                scales: std::array::from_fn(|_| rng.random::<u8>()),
            })
            .collect();

        let acts: Vec<f32> = (0..16 * TILE_K)
            .map(|_| rng.random::<f32>() * 2.0 - 1.0)
            .collect();
        let q8rows: Vec<Vec<BlockQ8K>> = (0..16)
            .map(|r| make_q8k(&acts[r * TILE_K..(r + 1) * TILE_K]))
            .collect();
        let row_refs: Vec<&[BlockQ8K]> = q8rows.iter().map(|r| r.as_slice()).collect();
        let mut t1: TileSrc1<256, 1> = TileSrc1::zeroed();
        unpack_src1_q8_k(&row_refs, 0, 16, &mut t1);

        // (t0 build, NB) per format; run the generic microtile and the
        // element-by-element mirror at the format's SUBBLK
        let mut check = |nb: usize, t0: &TileSrc0<256, 1, 16>, name: &str| {
            let subblk = subblk_of_nb(nb);
            let mut acc: TileAcc<256> = TileAcc::zeroed();
            run_microtile_scalar::<256, 256, 256, 16>(t0, &t1, 0, 0, &mut acc);
            for j in 0..MICRO {
                let d1 = t1.d[0][j];
                for i in 0..MICRO {
                    let d0 = t0.d[0][i];
                    let mut macc = 0.0f32;
                    for s in 0..nb {
                        let mut corr = 0i32;
                        for e in 0..subblk {
                            corr += (t0.q[i][0][s * subblk + e] as i32 - 128)
                                * t1.q[j][0][s * subblk + e] as i32;
                        }
                        macc += d0 * (t0.scales[i][0][s] * corr) as f32;
                    }
                    let want = d1 * macc;
                    assert_eq!(
                        acc.v[i][j].to_bits(),
                        want.to_bits(),
                        "{name} fold mismatch at ({i},{j})"
                    );
                }
            }
            assert!(acc.v[0][0] != 0.0, "{name}: vacuous (all-zero outputs)");
        };

        // NB=16 formats (SUBBLK=16)
        {
            let mut t0: TileSrc0<256, 1, 16> = TileSrc0::zeroed();
            unpack_iq2_xs(&w2xs, 1, 256, &mut t0);
            check(16, &t0, "iq2_xs");
        }
        {
            let mut t0: TileSrc0<256, 1, 16> = TileSrc0::zeroed();
            unpack_iq2_s(&w2s, 1, 256, &mut t0);
            check(16, &t0, "iq2_s");
        }
        // NB=8 formats (SUBBLK=32) -- TileSrc0<.., 8> needs the NB=8
        // check variant
        let mut check8 = |t0: &TileSrc0<256, 1, NB_IQ4_XS>, name: &str| {
            let subblk = subblk_of_nb(NB_IQ4_XS);
            let mut acc: TileAcc<256> = TileAcc::zeroed();
            run_microtile_scalar::<256, 256, 256, NB_IQ4_XS>(t0, &t1, 0, 0, &mut acc);
            for j in 0..MICRO {
                let d1 = t1.d[0][j];
                for i in 0..MICRO {
                    let d0 = t0.d[0][i];
                    let mut macc = 0.0f32;
                    for s in 0..NB_IQ4_XS {
                        let mut corr = 0i32;
                        for e in 0..subblk {
                            corr += (t0.q[i][0][s * subblk + e] as i32 - 128)
                                * t1.q[j][0][s * subblk + e] as i32;
                        }
                        macc += d0 * (t0.scales[i][0][s] * corr) as f32;
                    }
                    let want = d1 * macc;
                    assert_eq!(acc.v[i][j].to_bits(), want.to_bits(), "{name} ({i},{j})");
                }
            }
            assert!(acc.v[0][0] != 0.0, "{name}: vacuous");
        };
        {
            let mut t0: TileSrc0<256, 1, NB_IQ4_XS> = TileSrc0::zeroed();
            unpack_iq2_xxs(&w2xxs, 1, 256, &mut t0);
            check8(&t0, "iq2_xxs");
        }
        {
            let mut t0: TileSrc0<256, 1, NB_IQ4_XS> = TileSrc0::zeroed();
            unpack_iq3_xxs(&w3xxs, 1, 256, &mut t0);
            check8(&t0, "iq3_xxs");
        }
        {
            let mut t0: TileSrc0<256, 1, NB_IQ4_XS> = TileSrc0::zeroed();
            unpack_iq3_s(&w3s, 1, 256, &mut t0);
            check8(&t0, "iq3_s");
        }
    }

    fn make_blocks(seed: u64, n_blocks: usize) -> Vec<BlockIQ4XS> {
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

    fn make_q8k(vals: &[f32]) -> Vec<BlockQ8K> {
        let k = vals.len();
        assert_eq!(k % TILE_K, 0);
        let nb = k / TILE_K;
        let mut blocks = vec![unsafe { std::mem::zeroed::<BlockQ8K>() }; nb];
        crate::ggml::quantize::quantize_row_q8_k(vals, &mut blocks);
        blocks
    }

    /// The microtile's integer content defers to the identity already pinned
    /// in unpack.rs's proptests; the load-bearing check HERE is the fold
    /// itself: one microtile call over one slab must equal, BIT-EXACTLY, the
    /// same fold computed element-by-element from the same tile (a written
    /// mirror of the doc formula -- a mis-ported loop order or a wrong d1
    /// placement cannot pass it).
    #[test]
    fn microtile_scalar_fold_matches_doc_formula() {
        let k = TILE_K;
        let weights = make_blocks(31, 16);
        let acts: Vec<f32> = (0..16 * k)
            .map(|i| ((i as i64 * 2654435761).rem_euclid(9973) as f32 / 9973.0) - 0.5)
            .collect();
        let q8rows: Vec<Vec<BlockQ8K>> = (0..16)
            .map(|r| make_q8k(&acts[r * k..(r + 1) * k]))
            .collect();

        let mut t0: TileSrc0<16, 1, NB_IQ4_XS> = TileSrc0::zeroed();
        unpack_iq4_xs(&weights, 1, 16, &mut t0);
        let row_refs: Vec<&[BlockQ8K]> = q8rows.iter().map(|r| r.as_slice()).collect();
        let mut t1: TileSrc1<16, 1> = TileSrc1::zeroed();
        unpack_src1_q8_k(&row_refs, 0, 16, &mut t1);

        let mut acc: TileAcc<256> = TileAcc::zeroed();
        run_microtile_scalar_iq4xs(&t0, &t1, 0, 0, &mut acc);

        // the doc-formula mirror, element by element
        for j in 0..MICRO {
            let d1 = t1.d[0][j];
            for i in 0..MICRO {
                let d0 = t0.d[0][i];
                let mut macc = 0.0f32;
                for s in 0..NB_IQ4_XS {
                    let mut corr = 0i32;
                    for e in 0..32 {
                        corr +=
                            (t0.q[i][0][32 * s + e] as i32 - 128) * t1.q[j][0][32 * s + e] as i32;
                    }
                    macc += d0 * (t0.scales[i][0][s] * corr) as f32;
                }
                assert_eq!(
                    acc.v[i][j].to_bits(),
                    (d1 * macc).to_bits(),
                    "fold mismatch at (i={i}, j={j}): acc={} mirror={}",
                    acc.v[i][j],
                    d1 * macc
                );
            }
        }
        // everything outside the 16x16 microtile is untouched
        assert_eq!(acc.v[16][0], 0.0);
    }

    /// Two slabs accumulate into acc in order, and the second call sees the
    /// first's partials -- the driver's K-sweep contract.
    #[test]
    fn microtile_scalar_accumulates_across_slabs() {
        // two 256-element K-slabs per activation row (the second unpack
        // sweeps kblk 1 of the same rows -- the driver's K-sweep shape)
        let acts: Vec<f32> = (0..4 * 2 * TILE_K)
            .map(|i| ((i as i64 * 48271).rem_euclid(8191) as f32 / 8191.0) - 0.4)
            .collect();
        let q8rows: Vec<Vec<BlockQ8K>> = (0..4)
            .map(|r| make_q8k(&acts[r * 2 * TILE_K..(r + 1) * 2 * TILE_K]))
            .collect();
        let row_refs: Vec<&[BlockQ8K]> = q8rows.iter().map(|r| r.as_slice()).collect();
        assert_eq!(row_refs[0].len(), 2);

        let w0 = make_blocks(101, 16);
        let w1 = make_blocks(202, 16);

        let mut t0: TileSrc0<16, 1, NB_IQ4_XS> = TileSrc0::zeroed();
        let mut t1: TileSrc1<16, 1> = TileSrc1::zeroed();
        let mut acc: TileAcc<256> = TileAcc::zeroed();

        unpack_iq4_xs(&w0, 1, 4, &mut t0);
        unpack_src1_q8_k(&row_refs, 0, 4, &mut t1);
        run_microtile_scalar_iq4xs(&t0, &t1, 0, 0, &mut acc);
        let first = acc.v[0][0];

        unpack_iq4_xs(&w1, 1, 4, &mut t0);
        unpack_src1_q8_k(&row_refs, 1, 4, &mut t1);
        run_microtile_scalar_iq4xs(&t0, &t1, 0, 0, &mut acc);

        assert_ne!(first, 0.0);
        assert!(acc.v[0][0] != first, "second slab must accumulate");
    }

    /// Pad rows produce exact zeros: the src1 pad (unpack_src1_q8_k's ragged
    /// tail) makes j >= n_rows columns of the microtile zero, and the
    /// driver's src0 zero-pad does the same for i -- the pad-clip contract
    /// the ragged store relies on.
    #[test]
    fn microtile_scalar_pad_rows_are_zero() {
        let weights = make_blocks(55, 16);
        let acts: Vec<f32> = (0..8 * TILE_K)
            .map(|i| ((i as i64 * 40503).rem_euclid(65521) as f32 / 65521.0) - 0.5)
            .collect();
        let q8rows: Vec<Vec<BlockQ8K>> = (0..8)
            .map(|r| make_q8k(&acts[r * TILE_K..(r + 1) * TILE_K]))
            .collect();
        let row_refs: Vec<&[BlockQ8K]> = q8rows.iter().map(|r| r.as_slice()).collect();

        let mut t0: TileSrc0<16, 1, NB_IQ4_XS> = TileSrc0::zeroed();
        unpack_iq4_xs(&weights, 1, 8, &mut t0);
        // src0 pad: rows 8..16 zeroed (the driver's tail-zeroing)
        for r in 8..16 {
            t0.q[r][0] = [0u8; TILE_K];
            t0.scales[r][0] = [0i32; NB_IQ4_XS];
            t0.d[0][r] = 0.0;
        }
        let mut t1: TileSrc1<16, 1> = TileSrc1::zeroed();
        // n_rows=8: rows 8..16 zero-padded by the unpacker
        unpack_src1_q8_k(&row_refs, 0, 8, &mut t1);

        let mut acc: TileAcc<256> = TileAcc::zeroed();
        run_microtile_scalar_iq4xs(&t0, &t1, 0, 0, &mut acc);
        for i in 8..16 {
            assert_eq!(acc.v[i][0].to_bits(), 0, "src0 pad row {i} must be zero");
        }
        for j in 8..16 {
            assert_eq!(acc.v[0][j].to_bits(), 0, "src1 pad col {j} must be zero");
        }
        assert_ne!(acc.v[0][0], 0.0);
    }

    /// The biased code vs the debiased kvalue: a pinned sanity that the
    /// microtile's `(code - 128)` equals the KVALUES table entry the generic
    /// vec_dot uses (the flagship proof's pointwise identity, in-tool).
    #[test]
    fn biased_code_minus_128_is_kvalue() {
        for nib in 0..16u8 {
            let code = KVALUES_IQ4NL_BIASED[nib as usize];
            assert_eq!(
                (code as i32 - 128) as i8,
                crate::ggml::iq_tables::KVALUES_IQ4NL[nib as usize],
                "nibble {nib}"
            );
        }
    }
}

/// The microtile Kani SHARDS (the 2026-12-10l harness-shard contract:
/// one component per harness -- the retro-split of the deleted 16x16
/// no-panic monolith whose five-cut boundary is recorded in the
/// 2026-12-10k status entry and the driver.rs boundary note).
///
/// Component map (the manifest rows in scripts/kani_manifest.tsv):
/// - MAC body (the per-subblock integer dot): `microtile_corr_subblock_no_overflow`
/// - epilogue fold (the scale*corr compose + f32 term): `microtile_epilogue_term_compose_no_overflow`
/// - the per-(i,j) cell compose (the recorded consolidation entry
///   point, now a seam): `microtile_cell_all_payload_no_overflow`
/// - storeback (the anchored acc write + containment): `microtile_storeback_addressing`
///
/// What stays OUTSIDE Kani, per the recorded coverage map: the f32
/// magnitudes (Verus `iq4xs_slab_sum_no_overflow` + proptest +
/// compare_gemm) and the AVX2 arm (stdarch intrinsics are outside the
/// CBMC class; its correctness rides compare_gemm + the BIT-EXACT
/// C-tiled dst).
#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// MAC body shard: the 32-element debiased dot over FULLY symbolic
    /// bytes -- no panic and the composed bound |corr| <= 32*128*128 =
    /// 524,288 for ALL u8 x i8 payloads (no LUT assumption: any-byte
    /// safety, the coverage map's (b)).
    #[kani::proof]
    #[kani::unwind(40)]
    fn microtile_corr_subblock_no_overflow() {
        let mut q0 = [0u8; 32];
        let mut q1 = [0i8; 32];
        for e in 0..32 {
            q0[e] = kani::any();
            q1[e] = kani::any();
        }
        let corr = corr_iq4xs_subblock(&q0, &q1);
        assert!(corr <= 524_288, "corr upper bound");
        assert!(corr >= -524_288, "corr lower bound");
    }

    /// Epilogue-fold shard: the COMPOSE of the two pinned ranges -- scale
    /// in the unpacker's stored [-32,31] (pinned by
    /// iq4xs_unpack_no_panic's scale-range assert) times corr in the MAC
    /// shard's raw bound -- never overflows i32 (<= 32*524,288 =
    /// 16,777,216 -- verified at the PRODUCTION seam epilogue_term_iq4xs
    /// by check 1 of the first probe run), and the f32 term is NaN-free
    /// for every FINITE d0 (production d0 = f16_to_f32 of a weight scale;
    /// NaN payload weights are out of contract -- upstream produces NaN
    /// outputs for NaN inputs too, matching semantics). The f32 magnitude
    /// story stays in the Verus/proptest lane (recorded division of
    /// labor); the first probe run's unfenced symbolic-d0 NaN flag is the
    /// recorded evidence for the fence.
    #[kani::proof]
    fn microtile_epilogue_term_compose_no_overflow() {
        let scale: i32 = kani::any();
        let corr: i32 = kani::any();
        let d0: f32 = kani::any();
        kani::assume(scale >= -32 && scale <= 31);
        kani::assume(corr >= -524_288 && corr <= 524_288);
        kani::assume(d0.is_finite());
        let prod = scale * corr;
        assert!(prod <= 16_777_216 && prod >= -16_777_216);
        let _term = epilogue_term_iq4xs(scale, corr, d0);
    }

    /// The per-(i,j)-cell compose: the full cell fold (8 symbolic
    /// subblock dots + epilogue + the d1 fold) over fully symbolic tile
    /// rows -- the deleted monolith's value surface at 1/256th the term
    /// count, i.e. exactly the recorded consolidation entry point, now
    /// reachable because the cell is a seam. No value assert beyond the
    /// Kani-checked i32 overflow: the f32 magnitudes are the
    /// Verus/proptest/compare_gemm lane (recorded division of labor).
    /// d0/d1 concrete per the 12-10j lesson (the f16 decode lane is
    /// production-proven crossval-wide; d carries no index arithmetic).
    #[kani::proof]
    #[kani::unwind(280)]
    fn microtile_cell_all_payload_no_overflow() {
        let mut q0 = [0u8; TILE_K];
        let mut q1 = [0i8; TILE_K];
        for e in 0..TILE_K {
            q0[e] = kani::any();
            q1[e] = kani::any();
        }
        let mut scales = [0i32; NB_IQ4_XS];
        for s in 0..NB_IQ4_XS {
            scales[s] = kani::any();
            kani::assume(scales[s] >= -32 && scales[s] <= 31);
        }
        let _r = microtile_cell_iq4xs(
            &q0,
            &scales,
            crate::ggml::helpers::f16_to_f32(0x3C00),
            &q1,
            crate::ggml::helpers::f16_to_f32(0x3C00),
        );
    }

    /// The NB-GENERIC cell (IQ-3) at the NEW geometry NB=16/SUBBLK=16
    /// (the iq2_xs/iq2_s class): no overflow for ALL payloads. The
    /// bounds: |corr| <= 16 * 255 * 128 = 522_240 (biased u8 x i8),
    /// |scale| <= 31 (the grid family's odd-expanded stored form),
    /// |scale*corr| <= 16_189_440, and the 16-subblock i32 accumulation
    /// stays far under i32::MAX. The NB=8 geometry is the standing
    /// microtile_cell_all_payload_no_overflow class (same bound shape).
    #[kani::proof]
    fn microtile_cell_generic_nb16_no_overflow() {
        const NB16: usize = 16;
        let mut q0 = [0u8; TILE_K];
        let mut q1 = [0i8; TILE_K];
        for e in 0..TILE_K {
            q0[e] = kani::any();
            q1[e] = kani::any();
        }
        let mut scales = [0i32; NB16];
        for s in 0..NB16 {
            scales[s] = kani::any();
            kani::assume(scales[s] >= -32 && scales[s] <= 31);
        }
        let _r = microtile_cell_generic::<NB16>(
            &q0,
            &scales,
            crate::ggml::helpers::f16_to_f32(0x3C00),
            &q1,
            crate::ggml::helpers::f16_to_f32(0x3C00),
        );
    }

    // NOTE (the storeback shard's recorded boundary, 2026-12-10l — the
    // e2cca6f class, now with a SHARPER attribution): the storeback
    // component's harness is OUTSIDE the Kani instance class in ANY
    // payload configuration. The first form (symbolic anchors, all-1024
    // concrete asserts) died at the 240 s probe — the 256 writes across
    // symbolic (i0, j0) bit-blast into 256 x 1024-way ite-trees; the
    // reshaped form (concrete corner anchors {0,16}^2 + one symbolic
    // sampled cell, zero symbolic bytes) STILL died at a 900 s cap —
    // because executing run_microtile AT ALL drags ~256 cells x ~18
    // bit-precise IEEE soft-float ops per call (production d1*macc /
    // macc += d0*(...) folds): soft-float op VOLUME, value- and
    // payload-INDEPENDENT, is the wall — the five-cut record's
    // "~10K nonlinear-term surface" decomposes as: symbolic-product
    // terms (cuts 1-5, BLAMING THE PAYLOAD) + soft-float op volume
    // (the residual, now isolated by an all-concrete run). The harness
    // is DELETED (a red #[kani::proof] breaks the CI gate). The
    // storeback coverage map instead:
    // (a) index safety — const-generic bounds-checked tiles +
    //     TileAcc debug asserts (a wrong instantiation is a compile
    //     error via tile.rs's const pins);
    // (b) write containment + accumulation VALUES — the unit tests
    //     (microtile_scalar_fold_matches_doc_formula,
    //     microtile_scalar_pad_rows_are_zero: every pad row/col exact
    //     zero; microtile_scalar_accumulates_across_slabs) +
    //     driver_band_table's full-matrix arms + kernel-verify's
    //     compare_gemm: any stray/misdirected write breaks the
    //     full-matrix dst discrimination;
    // (c) the per-cell fold safety — the three VERIFIED microtile
    //     shards (MAC atom / epilogue compose / per-(i,j)-cell
    //     carve-up), which is where the soft-float ops were affordable.
    // Consolidation trigger: a Kani/CBMC soft-float constant-folding
    // change; the entry point would be a `#[kani::proof]` run at ONE
    // concrete anchor with a pruned fold — never a bigger cap.

    // -- IQ-3b: the K-QUANT cell shards (born-split by geometry class;
    // the soft-float discipline of the standing cell harnesses: d0/
    // dmin0/d1 pinned to finite constants, the integer planes symbolic
    // with range assumes matching the unpacker shards' pinned ranges) --

    /// The SUBBLK=32 min-bearing class (<NB=8, BIAS=0, HAS_MIN=true> --
    /// Q4_K/Q5_K): no overflow for ANY code payload. The composed
    /// bounds: |corr| <= 32*255*128 = 1,044,480 (any-byte raw codes x
    /// i8), scales/mins in the unpacker's pinned [0,63], bsums in the
    /// quantizer's per-16 range [-2048,2032] -> |scale*corr| <=
    /// 65,801,760 and |min*bsum| <= 129,024, both far under i32::MAX
    /// with 8-subblock accumulation headroom.
    #[kani::proof]
    #[kani::unwind(280)]
    fn microtile_kq_cell_subblk32_no_overflow() {
        let mut q0 = [0u8; TILE_K];
        let mut q1 = [0i8; TILE_K];
        for e in 0..TILE_K {
            q0[e] = kani::any();
            q1[e] = kani::any();
        }
        let mut scales = [0i32; 8];
        let mut mins = [0i32; 8];
        for s in 0..8 {
            scales[s] = kani::any();
            kani::assume(scales[s] >= 0 && scales[s] <= 63);
            mins[s] = kani::any();
            kani::assume(mins[s] >= 0 && mins[s] <= 63);
        }
        let mut bsums = [0i32; NB_MAX];
        for g in 0..NB_MAX {
            bsums[g] = kani::any();
            kani::assume(bsums[g] >= -2048 && bsums[g] <= 2032);
        }
        let d = crate::ggml::helpers::f16_to_f32(0x3C00);
        let _r = microtile_cell_kq::<8, 0, true>(&q0, &scales, &mins, d, d, &q1, d, &bsums);
    }

    /// The SUBBLK=16 debiased class (<NB=16, BIAS=32, HAS_MIN=false> --
    /// Q6_K): no overflow for ANY code payload. |w| = |code-32| <= 223
    /// (any-byte) -> |corr| <= 16*223*128 = 456,704; scales in the
    /// sign-extended [-128,127] -> |scale*corr| <= 58,003,712, and the
    /// 16-subblock accumulation stays under i32::MAX.
    #[kani::proof]
    #[kani::unwind(280)]
    fn microtile_kq_cell_subblk16_no_overflow() {
        let mut q0 = [0u8; TILE_K];
        let mut q1 = [0i8; TILE_K];
        for e in 0..TILE_K {
            q0[e] = kani::any();
            q1[e] = kani::any();
        }
        let mut scales = [0i32; 16];
        let mut mins = [0i32; 16];
        for s in 0..16 {
            scales[s] = kani::any();
            kani::assume(scales[s] >= -128 && scales[s] <= 127);
        }
        let bsums = [0i32; NB_MAX];
        let d = crate::ggml::helpers::f16_to_f32(0x3C00);
        let _r = microtile_cell_kq::<16, 32, false>(&q0, &scales, &mins, d, d, &q1, d, &bsums);
    }
}
