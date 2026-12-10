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

use super::tile::{MICRO, TILE_K, TileAcc, TileSrc0, TileSrc1};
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

    /// Storeback shard: run_microtile at each corner anchor over
    /// sentinel-dirty accumulators -- the containment law: a symbolic
    /// SAMPLED cell (si, sj) must be (sentinel + the concrete fold) iff
    /// inside the anchored 16x16 window, bit-identical to its sentinel
    /// outside -- proven for ALL cells by the arbitrary sample.
    /// PROBE-COST RESHAPE (recorded): the first form (symbolic anchors +
    /// all-1024-cells concrete asserts) timed out at the 240 s probe --
    /// run_microtile's 256 writes ACROSS SYMBOLIC (i0, j0) bit-blast into
    /// 256 x 1024-way ite-trees. The reshaped form pins the anchors to
    /// the 2x2 corner set {0,16}^2 (every writes becomes concrete-indexed
    /// and folds) and proves the all-cells claim through ONE symbolic
    /// sample per case; concrete payload keeps the term surface zero (the
    /// five-cut lesson). The addressing law is position-uniform, so the
    /// four corner cases on a 32-wide plane exercise every edge.
    #[kani::proof]
    #[kani::unwind(40)]
    fn microtile_storeback_addressing() {
        for a0 in [0usize, 16] {
            for b0 in [0usize, 16] {
                let mut t0: TileSrc0<32, 1, NB_IQ4_XS> = TileSrc0::zeroed();
                let mut t1: TileSrc1<32, 1> = TileSrc1::zeroed();
                // recognizing concrete payload: code 129 (debiased +1),
                // q8 +1, scales 1, d 1.0 -> corr = 32 per subblock,
                // macc = 8*32.0, cell contribution = 256.0 exactly
                for r in 0..32 {
                    t0.q[r][0] = [129u8; TILE_K];
                    t0.scales[r][0] = [1i32; NB_IQ4_XS];
                    t0.d[0][r] = 1.0;
                    t1.q[r][0] = [1i8; TILE_K];
                    t1.d[0][r] = 1.0;
                }
                let mut acc: TileAcc<32> = TileAcc::zeroed();
                for i in 0..32 {
                    for j in 0..32 {
                        acc.v[i][j] = (i * 32 + j) as f32 + 0.5;
                    }
                }
                run_microtile_scalar_iq4xs(&t0, &t1, a0, b0, &mut acc);
                // the arbitrary sampled cell: proves the containment law
                // for EVERY cell of this anchored case
                let si: usize = kani::any();
                let sj: usize = kani::any();
                kani::assume(si < 32 && sj < 32);
                let sentinel = (si * 32 + sj) as f32 + 0.5;
                let inside = si >= a0 && si < a0 + MICRO && sj >= b0 && sj < b0 + MICRO;
                if inside {
                    assert_eq!(
                        acc.v[si][sj],
                        sentinel + 256.0,
                        "in-window cell ({si},{sj}) at anchor ({a0},{b0})"
                    );
                } else {
                    assert_eq!(
                        acc.v[si][sj].to_bits(),
                        sentinel.to_bits(),
                        "out-of-window cell ({si},{sj}) must be untouched at anchor ({a0},{b0})"
                    );
                }
            }
        }
    }
}
