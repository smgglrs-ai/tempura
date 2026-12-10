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

use super::tile::{MICRO, TileAcc, TileSrc0, TileSrc1};
use super::unpack::NB_IQ4_XS;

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
            let d0 = t0.d[0][ar];
            let q0 = &t0.q[ar][0];
            let scales = &t0.scales[ar][0];
            // macc accumulates the per-subblock terms in s order -- the
            // upstream scalar fold, bit-exact against
            // tiled_run_microtile_scalar's acc[i][j]
            let mut macc = 0.0f32;
            for s in 0..NB_IQ4_XS {
                let mut corr = 0i32;
                for e in 0..32 {
                    corr += (q0[32 * s + e] as i32 - 128) * q1[32 * s + e] as i32;
                }
                macc += d0 * (scales[s] * corr) as f32;
            }
            acc.v[ar][br] += d1 * macc;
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
                        corr += (t0.q[i][0][32 * s + e] as i32 - 128)
                            * t1.q[j][0][32 * s + e] as i32;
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
