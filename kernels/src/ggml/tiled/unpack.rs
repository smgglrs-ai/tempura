//! IQ tiled/panel unpack layer (wave IQ-0 -- docs/iq-tiled-design.md).
//!
//! Scalar unpack of raw mmap-typed IQ blocks into the shared wide tile
//! (`TileSrc0`), and of pre-quantized q8_K rows into the activation tile
//! (`TileSrc1`). Semantics follow the pinned llama.cpp 279ba5e9
//! tiled/tiled.cpp `tiled_unpack_src0` arm per format EXACTLY (code bias,
//! scale expansion, d folds); each unpacker's doc cites the upstream arm.
//!
//! IQ-0 deliberately contains NO microtile and NO driver: the tile's
//! correctness is pinned by the identities in `tests`/`prop_tests` (the
//! code-bias / grid-table / sign / scale exactness identities against the
//! C-anchored scalar vec_dot generics, bit-exact through the i32 slab
//! content) and the C-vector consumers. The wave-1 lesson is the round's
//! animating fear: the unpack is where the bugs live, and here they are
//! silent (a wrong index is a plausible-value corruption).
//!
//! Landed formats: IQ4_XS complete (the wave's first target -- 4-bit LUT,
//! no grid/sign machinery, the sign-trick arm) + the grid family
//! IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S.

use super::super::blocks::{
    BlockIQ2S, BlockIQ2XS, BlockIQ2XXS, BlockIQ3S, BlockIQ3XXS, BlockIQ4XS, BlockQ4K, BlockQ5K,
    BlockQ6K, BlockQ8K,
};
use super::super::helpers::f16_to_f32;
use super::super::iq_tables::{
    IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS, KVALUES_IQ4NL,
};
use super::tile::{TileSrc0, TileSrc1, NB_MAX, TILE_K};

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Scale slots per 256-slab for each landed format (256 / SUBBLK).
pub const NB_IQ4_XS: usize = 8;
pub const NB_IQ2_XXS: usize = 8;
pub const NB_IQ2_XS: usize = 16;
pub const NB_IQ2_S: usize = 16;
pub const NB_IQ3_XXS: usize = 8;
pub const NB_IQ3_S: usize = 8;
/// K-quant scale slots per 256-slab (IQ-3b): Q4_K/Q5_K are SUBBLK=32
/// (NB=8); Q6_K is SUBBLK=16 (NB=16).
pub const NB_Q4_K: usize = 8;
pub const NB_Q5_K: usize = 8;
pub const NB_Q6_K: usize = 16;

/// kvalues_iq4nl pre-biased by +128, so the tile's code plane is a plain
/// table lookup (upstream tiled.cpp's `lut[16]`: "the +128 is folded into
/// the table up front so the expansion is a plain lookup").
pub const KVALUES_IQ4NL_BIASED: [u8; 16] = {
    let mut t = [0u8; 16];
    let mut i = 0;
    while i < 16 {
        t[i] = (KVALUES_IQ4NL[i] as i32 + 128) as u8;
        i += 1;
    }
    t
};

/// The window-span precondition shared by every src0 unpacker: `rows` must
/// cover row r at `r * row_stride` for every unpacked row, plus SLABS
/// consecutive k-blocks per row (upstream indexes `rows[r * row_stride +
/// slab]`; the caller slices the weight window at the k-block base).
/// Checked math throughout -- the panic-safety contract Kani proves.
#[inline]
fn check_src0_span(rows_len: usize, row_stride: usize, n_rows: usize, slabs: usize) {
    assert!(n_rows >= 1, "empty src0 window");
    assert!(
        row_stride >= slabs,
        "row_stride {row_stride} < SLABS {slabs}"
    );
    let needed = row_stride
        .saturating_mul(n_rows.saturating_sub(1))
        .saturating_add(slabs);
    assert!(
        rows_len >= needed,
        "rows window too small: {rows_len} < {needed}"
    );
}

/// sign32 primitive (upstream scalar `tiled_unpk_sign32`): grid byte `v`
/// under sign bit `neg` -> biased code `128 -/+ v`.
#[inline]
fn sign32_code(v: u8, neg: bool) -> u8 {
    if neg {
        (128 - v as i32) as u8
    } else {
        (128 + v as i32) as u8
    }
}

// ---------------------------------------------------------------------------
// IQ4_XS -- upstream tiled.cpp:238 (tiled_unpack_src0(block_iq4_xs)).
// 4-bit codes through the kvalues_iq4nl LUT (biased +128 up front),
// 6-bit scales per 32 stored as (ls - 32), d with NO fold.
// ---------------------------------------------------------------------------

/// One-block core: writes 256 biased codes, NB_IQ4_XS scales, one d.
#[inline]
pub fn unpack_iq4_xs_block(
    blk: &BlockIQ4XS,
    q_row: &mut [u8; TILE_K],
    scales_row: &mut [i32; NB_IQ4_XS],
    d_out: &mut f32,
) {
    *d_out = f16_to_f32(blk.d);
    for s in 0..NB_IQ4_XS {
        // same extraction as dequantize_row_iq4_xs (the 6-bit scale)
        let ls = ((blk.scales_l[s / 2] >> (4 * (s % 2))) & 0xF) as u16
            | (((blk.scales_h >> (2 * s)) & 3) << 4);
        scales_row[s] = ls as i32 - 32;
    }
    // 4-bit codes through the biased LUT: within each 32-element chunk the
    // low nibbles of the 16 source bytes come first, then the high nibbles
    // (the generic/dequant layout: y[32*ib + j] = lo, y[32*ib + 16 + j] = hi).
    // The upstream tiled `unpk_nib4 + lut8` chunking produces the identical
    // placement.
    for ib in 0..8 {
        for j in 0..16 {
            let b = blk.qs[16 * ib + j];
            q_row[32 * ib + j] = KVALUES_IQ4NL_BIASED[(b & 0xF) as usize];
            q_row[32 * ib + 16 + j] = KVALUES_IQ4NL_BIASED[(b >> 4) as usize];
        }
    }
}

/// Window unpack (upstream tiled_unpack_src0 signature shape): `slabs`
/// consecutive k-blocks per row at row stride `row_stride` (in blocks).
pub fn unpack_iq4_xs<const ROWS: usize, const SLABS: usize>(
    rows: &[BlockIQ4XS],
    row_stride: usize,
    n_rows: usize,
    tile: &mut TileSrc0<ROWS, SLABS, NB_IQ4_XS>,
) {
    assert!(n_rows <= ROWS);
    check_src0_span(rows.len(), row_stride, n_rows, SLABS);
    for r in 0..n_rows {
        for slab in 0..SLABS {
            let blk = &rows[r * row_stride + slab];
            unpack_iq4_xs_block(
                blk,
                &mut tile.q[r][slab],
                &mut tile.scales[r][slab],
                &mut tile.d[slab][r],
            );
        }
    }
}

// ---------------------------------------------------------------------------
// IQ4_XS SIMD src0 unpack (IQ-2b round 2): upstream tiled.cpp:238-285's
// `tiled_unpk_nib4` (one 256-bit load + mask/shift + 2 stores per 32
// bytes) + `tiled_lut8` (pshufb, 16 codes per op) -- ~20 SIMD ops per
// 256-code block vs the scalar loop's ~1300, BYTE-IDENTICAL placement
// (verified: u processes 32 source bytes = two scalar ib chunks; the
// per-half store order lo0/hi0/lo1/hi1 reproduces the scalar's
// [32ib+j]=lo, [32ib+16+j]=hi map exactly). The 6-bit scale extraction
// and the f16 d stay scalar (upstream keeps them scalar too).
// ---------------------------------------------------------------------------

/// The SIMD unpack's dispatch counter (the wiring proof's non-vacuity:
/// the arm produces BYTE-IDENTICAL tiles, so the counter delta proves
/// engagement; the TILED_VNNI_DISPATCH_CALLS pattern).
pub static TILED_UNPACK_SIMD_CALLS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// The SIMD block unpack's SOURCE-load offset (the #35/B2
/// extract-and-prove seam, the interleave_offset pattern): `u`'s
/// 32-byte chunk of the 128-byte qs plane starts at `32*u`. Pure and
/// SHARED -- the AVX2 body calls it for its raw-pointer load, and the
/// Kani shard `unpack_iq4xs_simd_store_bounds` proves the SAME
/// arithmetic the body executes (the pre-repair shard restated the
/// math inline and could not fail on drift).
#[inline]
pub fn iq4xs_simd_src_offset(u: usize) -> usize {
    32 * u
}

/// The SIMD block unpack's STORE offset: the 16-byte store `(u, half)`
/// lands at `64*u + 16*half` of the 256-byte q row, store order
/// lo0/hi0/lo1/hi1 (the register-to-half pairing is pinned by the
/// byte-identity proptest against the scalar arm; THIS fn is the
/// address chain the Kani shard proves -- see
/// [`iq4xs_simd_src_offset`]).
#[inline]
pub fn iq4xs_simd_store_offset(u: usize, half: usize) -> usize {
    64 * u + 16 * half
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn unpack_iq4_xs_block_simd(
    blk: &BlockIQ4XS,
    q_row: &mut [u8; TILE_K],
    scales_row: &mut [i32; NB_IQ4_XS],
    d_out: &mut f32,
) {
    *d_out = f16_to_f32(blk.d);
    for s in 0..NB_IQ4_XS {
        let ls = ((blk.scales_l[s / 2] >> (4 * (s % 2))) & 0xF) as u16
            | (((blk.scales_h >> (2 * s)) & 3) << 4);
        scales_row[s] = ls as i32 - 32;
    }
    let lut = _mm_loadu_si128(KVALUES_IQ4NL_BIASED.as_ptr() as *const __m128i);
    for u in 0..4 {
        // every raw-pointer offset goes through the pure index fns above
        // (the #35/B2 extract): the Kani shard proves the SAME arithmetic
        // this body executes -- a hand-edit here cannot drift from the proof
        let v = _mm256_loadu_si256(blk.qs.as_ptr().add(iq4xs_simd_src_offset(u)) as *const __m256i);
        let lo = _mm256_and_si256(v, _mm256_set1_epi8(0x0F));
        let hi = _mm256_srli_epi32(_mm256_and_si256(v, _mm256_set1_epi8(0xF0u8 as i8)), 4);
        let lo0 = _mm256_extracti128_si256::<0>(lo);
        let hi0 = _mm256_extracti128_si256::<0>(hi);
        let lo1 = _mm256_extracti128_si256::<1>(lo);
        let hi1 = _mm256_extracti128_si256::<1>(hi);
        let q = q_row.as_mut_ptr();
        _mm_storeu_si128(
            q.add(iq4xs_simd_store_offset(u, 0)) as *mut __m128i,
            _mm_shuffle_epi8(lut, lo0),
        );
        _mm_storeu_si128(
            q.add(iq4xs_simd_store_offset(u, 1)) as *mut __m128i,
            _mm_shuffle_epi8(lut, hi0),
        );
        _mm_storeu_si128(
            q.add(iq4xs_simd_store_offset(u, 2)) as *mut __m128i,
            _mm_shuffle_epi8(lut, lo1),
        );
        _mm_storeu_si128(
            q.add(iq4xs_simd_store_offset(u, 3)) as *mut __m128i,
            _mm_shuffle_epi8(lut, hi1),
        );
    }
}

/// Window-level SIMD wrapper: same loop shape as [`unpack_iq4_xs`].
///
/// # Safety
/// AVX2 must be available at runtime (the caller gates on the runtime
/// probe).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn unpack_iq4_xs_simd<const ROWS: usize, const SLABS: usize>(
    rows: &[BlockIQ4XS],
    row_stride: usize,
    n_rows: usize,
    tile: &mut TileSrc0<ROWS, SLABS, NB_IQ4_XS>,
) {
    assert!(n_rows <= ROWS);
    check_src0_span(rows.len(), row_stride, n_rows, SLABS);
    for r in 0..n_rows {
        for slab in 0..SLABS {
            let blk = &rows[r * row_stride + slab];
            unpack_iq4_xs_block_simd(
                blk,
                &mut tile.q[r][slab],
                &mut tile.scales[r][slab],
                &mut tile.d[slab][r],
            );
        }
    }
}

fn unpack_env_flag(name: &str) -> bool {
    std::env::var(name).map(|v| v != "0").unwrap_or(false)
}

/// The driver's unpack seam: SIMD on AVX2 hosts unless
/// TEMPURA_NO_TILED_UNPACK_AVX2 (the IQ-2b bisect), scalar otherwise.
/// The scalar entry stays the forced/Kani path; the two arms produce
/// BYTE-IDENTICAL tiles (the unit pin + the forall-random-blocks
/// proptest), so the counter delta is the wiring proof's non-vacuity.
pub fn unpack_iq4_xs_best<const ROWS: usize, const SLABS: usize>(
    rows: &[BlockIQ4XS],
    row_stride: usize,
    n_rows: usize,
    tile: &mut TileSrc0<ROWS, SLABS, NB_IQ4_XS>,
) {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let enabled = *ENABLED.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            !unpack_env_flag("TEMPURA_NO_TILED_UNPACK_AVX2") && is_x86_feature_detected!("avx2")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    });
    if enabled {
        #[cfg(target_arch = "x86_64")]
        {
            TILED_UNPACK_SIMD_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // SAFETY: ENABLED was built from the runtime AVX2 probe.
            unsafe { unpack_iq4_xs_simd(rows, row_stride, n_rows, tile) }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            unreachable!("the non-x86 ENABLED is const-false")
        }
    } else {
        unpack_iq4_xs(rows, row_stride, n_rows, tile);
    }
}

// ---------------------------------------------------------------------------
// IQ2_XXS -- upstream tiled.cpp:285.
// 2-bit grids (iq2xxs_grid), 4-bit scale per 32 stored (2*ls + 1),
// d folded by 0.125. Codes biased +128 (sign32).
// ---------------------------------------------------------------------------

#[inline]
pub fn unpack_iq2_xxs_block(
    blk: &BlockIQ2XXS,
    q_row: &mut [u8; TILE_K],
    scales_row: &mut [i32; NB_IQ2_XXS],
    d_out: &mut f32,
) {
    *d_out = f16_to_f32(blk.d) * 0.125;
    for ib32 in 0..NB_IQ2_XXS {
        let aux32_0 = (blk.qs[4 * ib32] as u32) | ((blk.qs[4 * ib32 + 1] as u32) << 16);
        let aux32_1 = (blk.qs[4 * ib32 + 2] as u32) | ((blk.qs[4 * ib32 + 3] as u32) << 16);
        scales_row[ib32] = (2 * (aux32_1 >> 28) + 1) as i32;
        // grid index bytes = the LE bytes of aux32_0 (memcpy convention: the
        // four bytes of the first two u16s)
        let idx = [
            (aux32_0 & 0xFF) as u8,
            ((aux32_0 >> 8) & 0xFF) as u8,
            ((aux32_0 >> 16) & 0xFF) as u8,
            ((aux32_0 >> 24) & 0xFF) as u8,
        ];
        for l in 0..4usize {
            let g = IQ2XXS_GRID[idx[l] as usize].to_le_bytes();
            let signs = KSIGNS_IQ2XS[((aux32_1 >> (7 * l as u32)) & 127) as usize];
            for j in 0..8 {
                q_row[32 * ib32 + 8 * l + j] = sign32_code(g[j], signs & (1 << j) != 0);
            }
        }
    }
}

pub fn unpack_iq2_xxs<const ROWS: usize, const SLABS: usize>(
    rows: &[BlockIQ2XXS],
    row_stride: usize,
    n_rows: usize,
    tile: &mut TileSrc0<ROWS, SLABS, NB_IQ2_XXS>,
) {
    assert!(n_rows <= ROWS);
    check_src0_span(rows.len(), row_stride, n_rows, SLABS);
    for r in 0..n_rows {
        for slab in 0..SLABS {
            unpack_iq2_xxs_block(
                &rows[r * row_stride + slab],
                &mut tile.q[r][slab],
                &mut tile.scales[r][slab],
                &mut tile.d[slab][r],
            );
        }
    }
}

// ---------------------------------------------------------------------------
// IQ2_XS -- upstream tiled.cpp:318.
// 2-bit grids (iq2xs_grid, 9-bit index + 7-bit sign selector per u16),
// one odd-expanded scale per 16 (two per 32), d folded by 0.125.
// ---------------------------------------------------------------------------

#[inline]
pub fn unpack_iq2_xs_block(
    blk: &BlockIQ2XS,
    q_row: &mut [u8; TILE_K],
    scales_row: &mut [i32; NB_IQ2_XS],
    d_out: &mut f32,
) {
    *d_out = f16_to_f32(blk.d) * 0.125;
    for ib32 in 0..TILE_K / 32 {
        scales_row[2 * ib32] = (2 * (blk.scales[ib32] & 0xF) + 1) as i32;
        scales_row[2 * ib32 + 1] = (2 * (blk.scales[ib32] >> 4) + 1) as i32;
        for l in 0..4usize {
            let q = blk.qs[4 * ib32 + l];
            let g = IQ2XS_GRID[(q & 511) as usize].to_le_bytes();
            let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
            for j in 0..8 {
                q_row[32 * ib32 + 8 * l + j] = sign32_code(g[j], signs & (1 << j) != 0);
            }
        }
    }
}

pub fn unpack_iq2_xs<const ROWS: usize, const SLABS: usize>(
    rows: &[BlockIQ2XS],
    row_stride: usize,
    n_rows: usize,
    tile: &mut TileSrc0<ROWS, SLABS, NB_IQ2_XS>,
) {
    assert!(n_rows <= ROWS);
    check_src0_span(rows.len(), row_stride, n_rows, SLABS);
    for r in 0..n_rows {
        for slab in 0..SLABS {
            unpack_iq2_xs_block(
                &rows[r * row_stride + slab],
                &mut tile.q[r][slab],
                &mut tile.scales[r][slab],
                &mut tile.d[slab][r],
            );
        }
    }
}

// ---------------------------------------------------------------------------
// IQ2_S -- upstream tiled.cpp:350.
// 2-bit grids (iq2s_grid, 8-bit qs byte + 2-bit qh extension), packed sign
// bytes share the qs array's tail, one odd-expanded scale per 16, d*0.125.
// ---------------------------------------------------------------------------

#[inline]
pub fn unpack_iq2_s_block(
    blk: &BlockIQ2S,
    q_row: &mut [u8; TILE_K],
    scales_row: &mut [i32; NB_IQ2_S],
    d_out: &mut f32,
) {
    *d_out = f16_to_f32(blk.d) * 0.125;
    let signs_base = 32usize; // x.qs + QK_K/8 (the packed sign bytes)
    for ib32 in 0..TILE_K / 32 {
        scales_row[2 * ib32] = (2 * (blk.scales[ib32] & 0xF) + 1) as i32;
        scales_row[2 * ib32 + 1] = (2 * (blk.scales[ib32] >> 4) + 1) as i32;
        for l in 0..4usize {
            let g = IQ2S_GRID[(blk.qs[4 * ib32 + l] as usize)
                | (((blk.qh[ib32] as usize) << (8 - 2 * l)) & 0x300)]
                .to_le_bytes();
            let signs = blk.qs[signs_base + 4 * ib32 + l];
            for j in 0..8 {
                q_row[32 * ib32 + 8 * l + j] = sign32_code(g[j], signs & (1 << j) != 0);
            }
        }
    }
}

pub fn unpack_iq2_s<const ROWS: usize, const SLABS: usize>(
    rows: &[BlockIQ2S],
    row_stride: usize,
    n_rows: usize,
    tile: &mut TileSrc0<ROWS, SLABS, NB_IQ2_S>,
) {
    assert!(n_rows <= ROWS);
    check_src0_span(rows.len(), row_stride, n_rows, SLABS);
    for r in 0..n_rows {
        for slab in 0..SLABS {
            unpack_iq2_s_block(
                &rows[r * row_stride + slab],
                &mut tile.q[r][slab],
                &mut tile.scales[r][slab],
                &mut tile.d[slab][r],
            );
        }
    }
}

// ---------------------------------------------------------------------------
// IQ3_XXS -- upstream tiled.cpp:383.
// 3-bit grids (iq3xxs_grid): per group l the low entry e1 (4 values, j 0..3)
// then the high entry e2 (j 4..7) packed into one u64; scale+signs in the
// 4 tail bytes per 32 (scale in the top nibble), d folded by 0.25.
// ---------------------------------------------------------------------------

#[inline]
pub fn unpack_iq3_xxs_block(
    blk: &BlockIQ3XXS,
    q_row: &mut [u8; TILE_K],
    scales_row: &mut [i32; NB_IQ3_XXS],
    d_out: &mut f32,
) {
    *d_out = f16_to_f32(blk.d) * 0.25;
    let qs = &blk.qs[..64];
    let gas_base = 64usize; // qs + QK_K/4: 4 scale/sign bytes per 32
    for ib32 in 0..NB_IQ3_XXS {
        let aux32 = u32::from_le_bytes([
            blk.qs[gas_base + 4 * ib32],
            blk.qs[gas_base + 4 * ib32 + 1],
            blk.qs[gas_base + 4 * ib32 + 2],
            blk.qs[gas_base + 4 * ib32 + 3],
        ]);
        scales_row[ib32] = (2 * (aux32 >> 28) + 1) as i32;
        for l in 0..4usize {
            // g bytes 0..3 = grid[qs[2l]] LE (values j 0..3),
            // bytes 4..7 = grid[qs[2l+1]] LE (values j 4..7)
            let g = IQ3XXS_GRID[qs[8 * ib32 + 2 * l] as usize].to_le_bytes();
            let g_hi = IQ3XXS_GRID[qs[8 * ib32 + 2 * l + 1] as usize].to_le_bytes();
            let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l as u32)) & 127) as usize];
            for j in 0..4 {
                q_row[32 * ib32 + 8 * l + j] = sign32_code(g[j], signs & (1 << j) != 0);
                q_row[32 * ib32 + 8 * l + 4 + j] =
                    sign32_code(g_hi[j], signs & (1 << (j + 4)) != 0);
            }
        }
    }
}

pub fn unpack_iq3_xxs<const ROWS: usize, const SLABS: usize>(
    rows: &[BlockIQ3XXS],
    row_stride: usize,
    n_rows: usize,
    tile: &mut TileSrc0<ROWS, SLABS, NB_IQ3_XXS>,
) {
    assert!(n_rows <= ROWS);
    check_src0_span(rows.len(), row_stride, n_rows, SLABS);
    for r in 0..n_rows {
        for slab in 0..SLABS {
            unpack_iq3_xxs_block(
                &rows[r * row_stride + slab],
                &mut tile.q[r][slab],
                &mut tile.scales[r][slab],
                &mut tile.d[slab][r],
            );
        }
    }
}

// ---------------------------------------------------------------------------
// IQ3_S -- upstream tiled.cpp:418.
// 3-bit grids (iq3s_grid, 9-bit index: qs byte + 1 qh bit), explicit sign
// bytes (4 per 32), nibble-pair scales per 32 stored (1 + 2*ls), no fold.
// ---------------------------------------------------------------------------

#[inline]
pub fn unpack_iq3_s_block(
    blk: &BlockIQ3S,
    q_row: &mut [u8; TILE_K],
    scales_row: &mut [i32; NB_IQ3_S],
    d_out: &mut f32,
) {
    *d_out = f16_to_f32(blk.d);
    let mut qs_off = 0usize;
    let mut signs_off = 0usize;
    let mut ib32 = 0usize;
    while ib32 < TILE_K / 32 {
        scales_row[ib32] = (1 + 2 * (blk.scales[ib32 / 2] & 0xF)) as i32;
        scales_row[ib32 + 1] = (1 + 2 * (blk.scales[ib32 / 2] >> 4)) as i32;
        for h in 0..2usize {
            let qh = blk.qh[ib32 + h];
            for l in 0..4usize {
                let idx_lo =
                    blk.qs[qs_off + 2 * l] as usize | (((qh as usize) << (8 - 2 * l)) & 256);
                let idx_hi =
                    blk.qs[qs_off + 2 * l + 1] as usize | (((qh as usize) << (7 - 2 * l)) & 256);
                let g = IQ3S_GRID[idx_lo].to_le_bytes();
                let g_hi = IQ3S_GRID[idx_hi].to_le_bytes();
                let signs = blk.signs[signs_off + l];
                for j in 0..4 {
                    q_row[32 * (ib32 + h) + 8 * l + j] = sign32_code(g[j], signs & (1 << j) != 0);
                    q_row[32 * (ib32 + h) + 8 * l + 4 + j] =
                        sign32_code(g_hi[j], signs & (1 << (j + 4)) != 0);
                }
            }
            qs_off += 8;
            signs_off += 4;
        }
        ib32 += 2;
    }
}

pub fn unpack_iq3_s<const ROWS: usize, const SLABS: usize>(
    rows: &[BlockIQ3S],
    row_stride: usize,
    n_rows: usize,
    tile: &mut TileSrc0<ROWS, SLABS, NB_IQ3_S>,
) {
    assert!(n_rows <= ROWS);
    check_src0_span(rows.len(), row_stride, n_rows, SLABS);
    for r in 0..n_rows {
        for slab in 0..SLABS {
            unpack_iq3_s_block(
                &rows[r * row_stride + slab],
                &mut tile.q[r][slab],
                &mut tile.scales[r][slab],
                &mut tile.d[slab][r],
            );
        }
    }
}

// ---------------------------------------------------------------------------
// IQ-3b: the K-QUANT unpackers (upstream tiled.cpp:55-148 verbatim -- the
// codes are RAW values, NO LUT, NO bias folding: Q4_K nibbles [0,15],
// Q5_K 5-bit [0,31], Q6_K the 6-bit field [0,63] = the signed value +32;
// the debias is the MICROTile's BIAS param). The 12-byte packed
// scale/min decode is the reference kernels' own extraction (the
// vec_dot_q4_k_q8_k kmask chain); scales/mins land as PLAIN i32 (0-63,
// upstream's convention -- the dmin fold lives in the arms).
// ---------------------------------------------------------------------------

/// The Q4_K scale/min decode shared with Q5_K (the 12-byte kmask chain,
/// ggml's `utmp` extraction verbatim -- pinned bit-exact by the proptest
/// identities below against the scalar vec_dot generics).
#[inline]
pub fn unpack_q4k_scales_mins(
    scales_bytes: &[u8; 12],
    scales_row: &mut [i32; NB_Q4_K],
    mins_row: &mut [i32; NB_Q4_K],
) {
    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;
    let mut utmp = [0u32; 4];
    utmp[0] = u32::from_le_bytes([
        scales_bytes[0],
        scales_bytes[1],
        scales_bytes[2],
        scales_bytes[3],
    ]);
    utmp[1] = u32::from_le_bytes([
        scales_bytes[4],
        scales_bytes[5],
        scales_bytes[6],
        scales_bytes[7],
    ]);
    utmp[2] = u32::from_le_bytes([
        scales_bytes[8],
        scales_bytes[9],
        scales_bytes[10],
        scales_bytes[11],
    ]);
    utmp[3] = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
    let uaux = utmp[1] & KMASK1;
    utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
    utmp[2] = uaux;
    utmp[0] &= KMASK1;
    let mut scales = [0u8; 8];
    scales[..4].copy_from_slice(&utmp[0].to_le_bytes());
    scales[4..].copy_from_slice(&utmp[1].to_le_bytes());
    let mut mins = [0u8; 8];
    mins[..4].copy_from_slice(&utmp[2].to_le_bytes());
    mins[4..].copy_from_slice(&utmp[3].to_le_bytes());
    for s in 0..NB_Q4_K {
        scales_row[s] = scales[s] as i32;
        mins_row[s] = mins[s] as i32;
    }
}

/// Q4_K window unpack: raw nibble codes (the Q4K generic's exact
/// placement -- 32-byte source chunk -> 32 lo then 32 hi, upstream
/// tiled_unpk_nib4 without the LUT).
pub fn unpack_q4_k<const ROWS: usize, const SLABS: usize>(
    rows: &[BlockQ4K],
    row_stride: usize,
    n_rows: usize,
    tile: &mut TileSrc0<ROWS, SLABS, NB_Q4_K>,
) {
    assert!(n_rows <= ROWS);
    check_src0_span(rows.len(), row_stride, n_rows, SLABS);
    for r in 0..n_rows {
        for slab in 0..SLABS {
            let blk = &rows[r * row_stride + slab];
            tile.d[slab][r] = f16_to_f32(blk.d);
            tile.dmin[slab][r] = f16_to_f32(blk.dmin);
            unpack_q4k_scales_mins(
                &blk.scales,
                &mut tile.scales[r][slab],
                &mut tile.mins[r][slab],
            );
            // codes: raw nibbles, lo-then-hi per 32 source bytes
            for ib in 0..4 {
                for j in 0..32 {
                    let b = blk.qs[32 * ib + j];
                    tile.q[r][slab][64 * ib + j] = b & 0xF;
                    tile.q[r][slab][64 * ib + 32 + j] = b >> 4;
                }
            }
        }
    }
    // zero-pad the ragged tail (the driver's pad contract)
    for r in n_rows..ROWS {
        for slab in 0..SLABS {
            tile.q[r][slab] = [0u8; TILE_K];
            tile.scales[r][slab] = [0i32; NB_Q4_K];
            tile.mins[r][slab] = [0i32; NB_Q4_K];
            tile.d[slab][r] = 0.0;
            tile.dmin[slab][r] = 0.0;
        }
    }
}

/// Q5_K window unpack: the 5-bit codes = the Q4K nibbles | (qh bit << 4)
/// (the reference dequant's exact qh pairing: 64-element chunk j uses qh
/// bits 2j/2j+1; upstream's tiled_unpk_or<*, 4, 1> produces the identical
/// placement).
pub fn unpack_q5_k<const ROWS: usize, const SLABS: usize>(
    rows: &[BlockQ5K],
    row_stride: usize,
    n_rows: usize,
    tile: &mut TileSrc0<ROWS, SLABS, NB_Q5_K>,
) {
    assert!(n_rows <= ROWS);
    check_src0_span(rows.len(), row_stride, n_rows, SLABS);
    for r in 0..n_rows {
        for slab in 0..SLABS {
            let blk = &rows[r * row_stride + slab];
            tile.d[slab][r] = f16_to_f32(blk.d);
            tile.dmin[slab][r] = f16_to_f32(blk.dmin);
            unpack_q4k_scales_mins(
                &blk.scales,
                &mut tile.scales[r][slab],
                &mut tile.mins[r][slab],
            );
            for ib in 0..4 {
                for j in 0..32 {
                    let b = blk.qs[32 * ib + j];
                    tile.q[r][slab][64 * ib + j] = b & 0xF;
                    tile.q[r][slab][64 * ib + 32 + j] = b >> 4;
                }
            }
            // the 5th bit (the reference dequant's exact pairing: 64-element
            // chunk j, elements [64j..64j+32) read qh[l] bit 2j, elements
            // [64j+32..64j+64) read qh[l] bit 2j+1 -- the BYTE index is
            // always l in 0..32, the BIT index varies by chunk; upstream's
            // tiled_unpk_or<S,4,1> with S = the 32-code chunk index)
            for j in 0..4 {
                for l in 0..32 {
                    tile.q[r][slab][64 * j + l] |= ((blk.qh[l] >> (2 * j)) & 1) << 4;
                    tile.q[r][slab][64 * j + 32 + l] |= ((blk.qh[l] >> (2 * j + 1)) & 1) << 4;
                }
            }
        }
    }
    for r in n_rows..ROWS {
        for slab in 0..SLABS {
            tile.q[r][slab] = [0u8; TILE_K];
            tile.scales[r][slab] = [0i32; NB_Q5_K];
            tile.mins[r][slab] = [0i32; NB_Q5_K];
            tile.d[slab][r] = 0.0;
            tile.dmin[slab][r] = 0.0;
        }
    }
}

/// Q6_K window unpack: the 6-bit codes = ql nibbles | (qh 2-bit << 4)
/// (the reference dequant's half-split layout), stored RAW [0,63] -- the
/// signed value is code - 32, debiased by the arms' BIAS=32; scales are
/// int8 per 16-element subblock, SIGN-EXTENDED to i32 (upstream
/// `(int32_t)(int8_t)x.scales[s]`).
pub fn unpack_q6_k<const ROWS: usize, const SLABS: usize>(
    rows: &[BlockQ6K],
    row_stride: usize,
    n_rows: usize,
    tile: &mut TileSrc0<ROWS, SLABS, NB_Q6_K>,
) {
    assert!(n_rows <= ROWS);
    check_src0_span(rows.len(), row_stride, n_rows, SLABS);
    for r in 0..n_rows {
        for slab in 0..SLABS {
            let blk = &rows[r * row_stride + slab];
            tile.d[slab][r] = f16_to_f32(blk.d);
            for s in 0..NB_Q6_K {
                tile.scales[r][slab][s] = blk.scales[s] as i32;
                tile.mins[r][slab][s] = 0;
            }
            // the generic's exact half-split layout: per 128-element
            // half, [ql lo(0:32) | qh0<<4] [ql lo(32:64) | qh1<<4]
            // [ql hi(0:32) | qh2<<4] [ql hi(32:64) | qh3<<4]
            let q = &mut tile.q[r][slab];
            for half in 0..2 {
                let out = 128 * half;
                for l in 0..32 {
                    q[out + l] = (blk.ql[64 * half + l] & 0xF) | ((blk.qh[32 * half + l] & 3) << 4);
                    q[out + 32 + l] = (blk.ql[64 * half + 32 + l] & 0xF)
                        | (((blk.qh[32 * half + l] >> 2) & 3) << 4);
                    q[out + 64 + l] =
                        (blk.ql[64 * half + l] >> 4) | (((blk.qh[32 * half + l] >> 4) & 3) << 4);
                    q[out + 96 + l] = (blk.ql[64 * half + 32 + l] >> 4)
                        | (((blk.qh[32 * half + l] >> 6) & 3) << 4);
                }
            }
        }
    }
    for r in n_rows..ROWS {
        for slab in 0..SLABS {
            tile.q[r][slab] = [0u8; TILE_K];
            tile.scales[r][slab] = [0i32; NB_Q6_K];
            tile.mins[r][slab] = [0i32; NB_Q6_K];
            tile.d[slab][r] = 0.0;
            tile.dmin[slab][r] = 0.0;
        }
    }
}

// ---------------------------------------------------------------------------
// src1 (activation) tile -- upstream tiled.cpp:540
// (tiled_unpack_src1_q8_K): q8 codes as i8, per-16 bsums widened i16 -> i32,
// d f32; ragged tail rows zero-padded (the driver's zero-pad, done at the
// mapping so no consumer ever reads stale workspace bytes).
// ---------------------------------------------------------------------------

/// Unpack `n_rows` activation rows into the tile. `rows[r][kblk + slab]`
/// is row r's k-th block (the row-pointer indirection upstream uses for
/// ragged batches; PreQuantizedQ8 rows slice directly into it). Rows
/// `n_rows..ROWS` are zero-filled.
pub fn unpack_src1_q8_k<const ROWS: usize, const SLABS: usize>(
    rows: &[&[BlockQ8K]],
    kblk: usize,
    n_rows: usize,
    tile: &mut TileSrc1<ROWS, SLABS>,
) {
    assert!(n_rows <= ROWS);
    assert!(n_rows <= rows.len());
    for r in 0..n_rows {
        let row = rows[r];
        assert!(
            row.len() >= kblk.saturating_add(SLABS),
            "src1 row {r} window too small"
        );
        for slab in 0..SLABS {
            let blk = &row[kblk + slab];
            tile.q[r][slab] = blk.qs;
            for s in 0..NB_MAX {
                tile.bsums[slab][s][r] = blk.bsums[s] as i32;
            }
            tile.d[slab][r] = blk.d;
        }
    }
    // zero-pad the ragged tail (upstream pads each unpack; the driver relies
    // on it, and correctness must never depend on workspace prior state)
    for r in n_rows..ROWS {
        for slab in 0..SLABS {
            tile.q[r][slab] = [0i8; TILE_K];
            for s in 0..NB_MAX {
                tile.bsums[slab][s][r] = 0;
            }
            tile.d[slab][r] = 0.0;
        }
    }
}

/// CONTIGUOUS-rows variant (IQ-1 driver route): row r's blocks live at
/// `rows[r * row_stride + k]` -- the plain mul_mat activation layout
/// (upstream's `&[&[Block]]` indirection exists for MUL_MAT_ID's gathered
/// rows, which is IQ-4 scope). Same pad contract: rows `n_rows..ROWS`
/// are zero-filled.
pub fn unpack_src1_q8_k_contig<const ROWS: usize, const SLABS: usize>(
    rows: &[BlockQ8K],
    row_stride: usize,
    kblk: usize,
    n_rows: usize,
    tile: &mut TileSrc1<ROWS, SLABS>,
) {
    assert!(n_rows <= ROWS);
    assert!(
        row_stride >= SLABS,
        "row_stride {row_stride} < SLABS {SLABS}"
    );
    let needed = row_stride
        .saturating_mul(n_rows.saturating_sub(1))
        .saturating_add(kblk.saturating_add(SLABS));
    assert!(
        rows.len() >= needed,
        "src1 window too small: {} < {needed}",
        rows.len()
    );
    for r in 0..n_rows {
        for slab in 0..SLABS {
            let blk = &rows[r * row_stride + kblk + slab];
            tile.q[r][slab] = blk.qs;
            for s in 0..NB_MAX {
                tile.bsums[slab][s][r] = blk.bsums[s] as i32;
            }
            tile.d[slab][r] = blk.d;
        }
    }
    for r in n_rows..ROWS {
        for slab in 0..SLABS {
            tile.q[r][slab] = [0i8; TILE_K];
            for s in 0..NB_MAX {
                tile.bsums[slab][s][r] = 0;
            }
            tile.d[slab][r] = 0.0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d_bits_f16(x: f32) -> u16 {
        crate::ggml::helpers::f32_to_f16(x)
    }

    /// Deterministic payload maker -- byte-identical to the C probe in
    /// tests-ggml/gen_test_vectors.c (`make_probe_iq4xs_row`; kernel-verify
    /// maker style: f16 d in-range, masked scales, valid qs) so the dumped
    /// vectors are reproducible on both sides and the consumer can pin the
    /// dump against re-derivation.
    pub(super) fn make_iq4xs_blocks(n_blocks: usize, row0: usize) -> Vec<BlockIQ4XS> {
        (0..n_blocks)
            .map(|bi| {
                let row = row0 + bi;
                let s = (row * 7 + 13) as u8;
                BlockIQ4XS {
                    d: d_bits_f16(0.01 + 0.001 * (s % 40) as f32),
                    scales_h: (s as u16).wrapping_mul(3851),
                    scales_l: std::array::from_fn(|i| {
                        s.wrapping_mul(3 + 2 * i as u8).wrapping_add(i as u8)
                    }),
                    qs: std::array::from_fn(|i| s.wrapping_add(29u8.wrapping_mul(i as u8))),
                }
            })
            .collect()
    }

    /// The IQ-2b SIMD src0 unpack == the scalar unpack, BYTE-IDENTICAL
    /// tiles (fixed-seed arm; the forall-random-blocks proptest carries
    /// the full payload coverage). Laptop-runnable (AVX2).
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn unpack_iq4xs_simd_matches_scalar() {
        if !is_x86_feature_detected!("avx2") {
            eprintln!("SKIP: host lacks AVX2");
            return;
        }
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(0x51DE5);
        let blocks: Vec<BlockIQ4XS> = (0..24)
            .map(|_| BlockIQ4XS {
                d: d_bits_f16(0.05 + rng.random::<f32>() * 0.5),
                scales_h: rng.random::<u16>(),
                scales_l: std::array::from_fn(|_| rng.random::<u8>()),
                qs: std::array::from_fn(|_| rng.random::<u8>()),
            })
            .collect();
        let mut t_scalar: TileSrc0<24, 1, NB_IQ4_XS> = TileSrc0::zeroed();
        unpack_iq4_xs(&blocks, 1, 24, &mut t_scalar);
        let mut t_simd: TileSrc0<24, 1, NB_IQ4_XS> = TileSrc0::zeroed();
        // SAFETY: gated on the runtime AVX2 probe above
        unsafe { unpack_iq4_xs_simd(&blocks, 1, 24, &mut t_simd) };
        for r in 0..24 {
            assert_eq!(t_simd.q[r][0], t_scalar.q[r][0], "q row {r}");
            assert_eq!(t_simd.scales[r][0], t_scalar.scales[r][0], "scales row {r}");
            assert_eq!(
                t_simd.d[0][r].to_bits(),
                t_scalar.d[0][r].to_bits(),
                "d row {r}"
            );
        }
    }

    #[test]
    fn tile_iq4xs_known_block() {
        // One block with all-zero payload: scales_l = 0, scales_h = 0 -> every
        // ls = 0 -> scales = -32; qs = 0 -> every nibble 0.
        let blk = BlockIQ4XS {
            d: d_bits_f16(1.0),
            scales_h: 0,
            scales_l: [0; 4],
            qs: [0; 128],
        };
        let mut tile: TileSrc0<2, 1, NB_IQ4_XS> = TileSrc0::zeroed();
        unpack_iq4_xs(&[blk], 1, 1, &mut tile);
        assert_eq!(tile.d[0][0], 1.0f32);
        for s in 0..NB_IQ4_XS {
            assert_eq!(tile.scales[0][0][s], -32, "scale slot {s}");
        }
        // kvalues_iq4nl[0] == -127: the all-zero nibble block codes as
        // 128 - 127 = 1, NOT 128 (the biased-code convention's floor)
        for e in 0..TILE_K {
            assert_eq!(
                tile.q[0][0][e], 1,
                "element {e} code (kvalue -127 + bias 128)"
            );
        }
        // scale extraction spot-check: scales_l[1] = 0x10 -> slot 3's ls
        // (s=3 reads scales_l[1] >> 4) = 1 -> scale = -31; slot 2 reads the
        // low nibble (0) -> -32; scales_h = 1 -> slot 0's ls = 16 -> -16
        let blk2 = BlockIQ4XS {
            d: 0,
            scales_h: 1,
            scales_l: [0, 0x10, 0, 0],
            qs: [0; 128],
        };
        let mut t2: TileSrc0<1, 1, NB_IQ4_XS> = TileSrc0::zeroed();
        unpack_iq4_xs(&[blk2], 1, 1, &mut t2);
        assert_eq!(t2.scales[0][0][0], (16 - 32) as i32);
        assert_eq!(t2.scales[0][0][3], (1 - 32) as i32);
        assert_eq!(t2.scales[0][0][1], -32);
    }

    #[test]
    fn tile_grid_codes_biased_and_bounded() {
        // forall maker blocks: every code in [128 - Wmax, 128 + Wmax] and the
        // odd-expanded scales in [1, 31] (finite-bound form of the no-wrap
        // fact; the full forall-random-blocks identities live in prop_tests).
        let mk2xxs = |seed: u8| -> BlockIQ2XXS {
            BlockIQ2XXS {
                d: d_bits_f16(2.0),
                qs: std::array::from_fn(|i| {
                    (i as u16)
                        .wrapping_mul(251 * seed as u16)
                        .wrapping_add((i * i) as u16)
                }),
            }
        };
        let mk2xs = |seed: u8| -> BlockIQ2XS {
            BlockIQ2XS {
                d: d_bits_f16(2.0),
                qs: std::array::from_fn(|i| {
                    (i as u16)
                        .wrapping_mul(449 * seed as u16)
                        .wrapping_add(30331)
                }),
                scales: std::array::from_fn(|i| (i as u8).wrapping_mul(29).wrapping_add(seed)),
            }
        };
        let mk2s = |seed: u8| -> BlockIQ2S {
            BlockIQ2S {
                d: d_bits_f16(2.0),
                qs: std::array::from_fn(|i| (i as u8).wrapping_mul(17).wrapping_add(seed)),
                qh: std::array::from_fn(|i| (i as u8).wrapping_mul(13).wrapping_add(seed)),
                scales: std::array::from_fn(|i| (i as u8).wrapping_mul(11).wrapping_add(seed)),
            }
        };
        let mk3xxs = |seed: u8| -> BlockIQ3XXS {
            BlockIQ3XXS {
                d: d_bits_f16(2.0),
                qs: std::array::from_fn(|i| (i as u8).wrapping_mul(31).wrapping_add(seed)),
            }
        };
        let mk3s = |seed: u8| -> BlockIQ3S {
            BlockIQ3S {
                d: d_bits_f16(2.0),
                qs: std::array::from_fn(|i| (i as u8).wrapping_mul(19).wrapping_add(seed)),
                qh: std::array::from_fn(|i| (i as u8).wrapping_mul(23).wrapping_add(seed)),
                signs: std::array::from_fn(|i| (i as u8).wrapping_mul(37).wrapping_add(seed)),
                scales: std::array::from_fn(|i| (i as u8).wrapping_mul(41).wrapping_add(seed)),
            }
        };
        for seed in 0..8u8 {
            let mut t_xx: TileSrc0<1, 1, NB_IQ2_XXS> = TileSrc0::zeroed();
            unpack_iq2_xxs(&[mk2xxs(seed)], 1, 1, &mut t_xx);
            for e in 0..TILE_K {
                let c = t_xx.q[0][0][e] as i32;
                assert!((128 - 43..=128 + 43).contains(&c), "iq2xxs code {c}");
            }
            let mut t_xs: TileSrc0<1, 1, NB_IQ2_XS> = TileSrc0::zeroed();
            unpack_iq2_xs(&[mk2xs(seed)], 1, 1, &mut t_xs);
            for e in 0..TILE_K {
                let c = t_xs.q[0][0][e] as i32;
                assert!((128 - 43..=128 + 43).contains(&c), "iq2xs code {c}");
            }
            let mut t_2s: TileSrc0<1, 1, NB_IQ2_S> = TileSrc0::zeroed();
            unpack_iq2_s(&[mk2s(seed)], 1, 1, &mut t_2s);
            for e in 0..TILE_K {
                let c = t_2s.q[0][0][e] as i32;
                assert!((128 - 43..=128 + 43).contains(&c), "iq2s code {c}");
            }
            let mut t_3x: TileSrc0<1, 1, NB_IQ3_XXS> = TileSrc0::zeroed();
            unpack_iq3_xxs(&[mk3xxs(seed)], 1, 1, &mut t_3x);
            for e in 0..TILE_K {
                let c = t_3x.q[0][0][e] as i32;
                assert!((128 - 62..=128 + 62).contains(&c), "iq3xxs code {c}");
            }
            let mut t_3s: TileSrc0<1, 1, NB_IQ3_S> = TileSrc0::zeroed();
            unpack_iq3_s(&[mk3s(seed)], 1, 1, &mut t_3s);
            for e in 0..TILE_K {
                let c = t_3s.q[0][0][e] as i32;
                assert!((128 - 15..=128 + 15).contains(&c), "iq3s code {c}");
            }
            // odd-expanded scales are always in [1, 31]
            for s in 0..NB_IQ2_XS {
                assert!((1..=31).contains(&t_xs.scales[0][0][s]));
                assert!((1..=31).contains(&t_2s.scales[0][0][s]));
            }
            for s in 0..NB_IQ2_XXS {
                assert!((1..=31).contains(&t_xx.scales[0][0][s]));
                assert!((1..=31).contains(&t_3x.scales[0][0][s]));
                assert!((1..=31).contains(&t_3s.scales[0][0][s]));
            }
        }
    }

    /// The CONTIGUOUS variant must reproduce the indirection variant exactly
    /// on the same (shared, contiguous) rows -- the driver's route is
    /// behavior-identical to upstream's layout.
    #[test]
    fn tile_src1_contig_matches_indirection() {
        let row0: Vec<BlockQ8K> = (0..2)
            .map(|b| BlockQ8K {
                d: 0.5 + b as f32,
                qs: std::array::from_fn(|i| (((i + b * 37) % 251) as i32 - 125) as i8),
                bsums: std::array::from_fn(|g| (g as i16 * 7 + b as i16) - 40),
            })
            .collect();
        let row1: Vec<BlockQ8K> = (0..2)
            .map(|b| BlockQ8K {
                d: 1.5 + b as f32,
                qs: std::array::from_fn(|i| (((i * 3 + b * 11) % 199) as i32 - 99) as i8),
                bsums: std::array::from_fn(|g| (g as i16 * -3 + b as i16) + 20),
            })
            .collect();
        let rows: [&[BlockQ8K]; 2] = [&row0, &row1];
        let mut t_ind: TileSrc1<4, 1> = TileSrc1::zeroed();
        unpack_src1_q8_k(&rows, 0, 2, &mut t_ind);

        let flat: Vec<BlockQ8K> = row0.iter().chain(row1.iter()).cloned().collect();
        let mut t_ct: TileSrc1<4, 1> = TileSrc1::zeroed();
        // pre-dirty the pad region: the pad contract must hold here too
        t_ct.q[2][0][0] = 77;
        t_ct.bsums[0][15][3] = 999;
        unpack_src1_q8_k_contig(&flat, 2, 0, 2, &mut t_ct);

        for r in 0..4 {
            assert_eq!(t_ct.d[0][r], t_ind.d[0][r]);
            for g in 0..NB_MAX {
                assert_eq!(t_ct.bsums[0][g][r], t_ind.bsums[0][g][r]);
            }
            for e in 0..TILE_K {
                assert_eq!(t_ct.q[r][0][e], t_ind.q[r][0][e]);
            }
        }
    }

    #[test]
    fn tile_src1_mapping_and_pad() {
        let row0: Vec<BlockQ8K> = (0..2)
            .map(|b| BlockQ8K {
                d: 0.5 + b as f32,
                qs: std::array::from_fn(|i| (((i + b * 37) % 251) as i32 - 125) as i8),
                bsums: std::array::from_fn(|g| (g as i16 * 7 + b as i16) - 40),
            })
            .collect();
        let row1: Vec<BlockQ8K> = (0..2)
            .map(|b| BlockQ8K {
                d: 1.5 + b as f32,
                qs: std::array::from_fn(|i| (((i * 3 + b * 11) % 199) as i32 - 99) as i8),
                bsums: std::array::from_fn(|g| (g as i16 * -3 + b as i16) + 20),
            })
            .collect();
        let rows: [&[BlockQ8K]; 2] = [&row0, &row1];
        let mut t1: TileSrc1<4, 1> = TileSrc1::zeroed();
        // pre-dirty the pad region: the zero-pad contract must hold
        t1.q[2][0][0] = 77;
        t1.bsums[0][15][3] = 999;
        unpack_src1_q8_k(&rows, 0, 2, &mut t1);
        assert_eq!(t1.q[0][0][7], (((7 + 0 * 37) % 251) - 125) as i32 as i8); // = -118
        assert_eq!(t1.q[1][0][255], (((255 * 3) % 199) - 99) as i32 as i8); // = 70
        assert_eq!(t1.bsums[0][3][0], 3 * 7 + 0 - 40);
        assert_eq!(t1.d[0][0], 0.5);
        assert_eq!(t1.d[0][1], 1.5);
        // pad rows zeroed
        for r in 2..4 {
            assert_eq!(t1.d[0][r], 0.0);
            for g in 0..NB_MAX {
                assert_eq!(t1.bsums[0][g][r], 0);
            }
            for e in 0..TILE_K {
                assert_eq!(t1.q[r][0][e], 0);
            }
        }
    }

    #[test]
    fn tile_iq4xs_biased_lut_matches_kvalues() {
        for i in 0..16 {
            assert_eq!(
                KVALUES_IQ4NL_BIASED[i],
                (KVALUES_IQ4NL[i] as i32 + 128) as u8,
                "biased LUT entry {i}"
            );
        }
    }
}

#[cfg(test)]
mod prop_tests {
    use super::*;
    use crate::ggml::quants_llama_generic::{
        ggml_vec_dot_iq2_s_q8_k_generic, ggml_vec_dot_iq2_xs_q8_k_generic,
        ggml_vec_dot_iq2_xxs_q8_k_generic, ggml_vec_dot_iq3_s_q8_k_generic,
        ggml_vec_dot_iq3_xxs_q8_k_generic, ggml_vec_dot_iq4_xs_q8_k_generic,
    };
    use crate::ggml::vec_dot::{vec_dot_q4_k_q8_k, vec_dot_q5_k_q8_k, vec_dot_q6_k_q8_k};
    use proptest::prelude::*;

    fn any_bytes<const N: usize>() -> impl Strategy<Value = [u8; N]> {
        proptest::collection::vec(any::<u8>(), N).prop_map(|v| {
            let mut a = [0u8; N];
            a.copy_from_slice(&v);
            a
        })
    }

    fn any_u16s<const N: usize>() -> impl Strategy<Value = [u16; N]> {
        proptest::collection::vec(any::<u16>(), N).prop_map(|v| {
            let mut a = [0u16; N];
            a.copy_from_slice(&v);
            a
        })
    }

    fn finite_f32() -> impl Strategy<Value = f32> {
        any::<f32>().prop_filter("finite", |v| v.is_finite() && v.abs() < 1e30)
    }

    /// A fully random q8_K activation block for the src1 twin: every
    /// payload bit pattern, d included as raw f32 bits -- the src1 copy
    /// path does no float arithmetic, so nothing needs pinning (the
    /// Kani harness assumes d finite; this carries the full space).
    fn any_q8k_block() -> impl Strategy<Value = BlockQ8K> {
        (any::<u32>(), any_bytes::<TILE_K>(), any_u16s::<NB_MAX>()).prop_map(
            |(d_bits, qs, bsums)| BlockQ8K {
                d: f32::from_bits(d_bits),
                qs: core::array::from_fn(|i| qs[i] as i8),
                bsums: core::array::from_fn(|g| bsums[g] as i16),
            },
        )
    }

    fn q8_block(qs: [i8; TILE_K], d: f32) -> BlockQ8K {
        BlockQ8K {
            d,
            qs,
            bsums: [0i16; NB_MAX],
        }
    }

    /// The bsums-populating twin (the K-quant identity tests: the min
    /// chain consumes the quantizer's per-16 sums -- zeroed bsums make
    /// both sides' min terms trivially zero, a VACUOUS identity).
    fn q8_block_bsums(qs: [i8; TILE_K], d: f32) -> BlockQ8K {
        let mut bsums = [0i16; NB_MAX];
        for j in 0..NB_MAX {
            let mut s = 0i32;
            for e in 0..16 {
                s += qs[16 * j + e] as i32;
            }
            bsums[j] = s as i16;
        }
        BlockQ8K { d, qs, bsums }
    }

    /// The integer slab content: sum over scale slots of
    /// scales[s] * sum((code - 128) * q8) over the slot's span. For the
    /// SUBBLK=16 formats this is EXACTLY the generic vec_dot's per-16 ls
    /// grouping (ls1/ls2 pairs); for SUBBLK=32 the per-32 ls grouping.
    /// Integer-exact by construction -- the identity the design's flagship
    /// Verus proof (IQ-1) generalizes.
    fn tile_bsum<const NB: usize, const SUBBLK: usize>(
        codes: &[u8; TILE_K],
        scales: &[i32; NB],
        q8: &[i8; TILE_K],
    ) -> i32 {
        assert_eq!(NB * SUBBLK, TILE_K);
        let mut bsum = 0i32;
        for s in 0..NB {
            let mut slot = 0i32;
            for e in 0..SUBBLK {
                slot += (codes[s * SUBBLK + e] as i32 - 128) * q8[s * SUBBLK + e] as i32;
            }
            bsum += slot * scales[s];
        }
        bsum
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        /// IQ2_XXS identity: one fully random block x one random q8 row --
        /// the generic's one-block result is EXACTLY 0.125 * ((f16d * y_d) *
        /// bsum), and the bsum derivable from the tile (codes de-biased,
        /// scales odd-expanded) must reproduce it bit-for-bit. This pins the
        /// grid-table lookup, the sign32 application, the scale extraction
        /// and the 0.125 d-fold -- the "silent plausible-value corruption"
        /// class this round exists to fence.
        #[test]
        fn prop_tile_iq2_xxs_block_identity(
            d_bits in any::<u16>().prop_map(|v| v & 0x7BFF),
            qs in any_u16s::<32>(),
            yd in finite_f32(),
            q8b in any_bytes::<256>(),
        ) {
            let blk = BlockIQ2XXS { d: d_bits, qs };
            let mut q8 = [0i8; TILE_K];
            for i in 0..TILE_K { q8[i] = q8b[i] as i8; }
            let y = q8_block(q8, yd);

            let mut t: TileSrc0<1, 1, NB_IQ2_XXS> = TileSrc0::zeroed();
            unpack_iq2_xxs(&[blk], 1, 1, &mut t);

            // attribute identities
            prop_assert_eq!(t.d[0][0].to_bits(), (f16_to_f32(blk.d) * 0.125f32).to_bits());
            for s in 0..NB_IQ2_XXS {
                prop_assert!((1..=31).contains(&t.scales[0][0][s]), "scale {}", t.scales[0][0][s]);
            }

            let generic = ggml_vec_dot_iq2_xxs_q8_k_generic(TILE_K, &[blk], &[y]);
            let bsum = tile_bsum::<NB_IQ2_XXS, 32>(&t.q[0][0], &t.scales[0][0], &q8);
            // mirror the generic's op order exactly -- sumf starts at +0.0
            // and += (IEEE +0 + -0 = +0 canonicalizes the negative-zero corner)
            let mut sumf = 0.0f32;
            sumf += (f16_to_f32(blk.d) * yd) * bsum as f32;
            let recon = 0.125f32 * sumf;
            prop_assert_eq!(generic.to_bits(), recon.to_bits(),
                "iq2_xxs identity broken: generic={} recon={} bsum={} blk={:?}",
                generic, recon, bsum, blk);
        }

        /// IQ2_XS identity (16-wide scale slots: two odd-expanded per 32).
        #[test]
        fn prop_tile_iq2_xs_block_identity(
            d_bits in any::<u16>().prop_map(|v| v & 0x7BFF),
            qs in any_u16s::<32>(),
            scales in any_bytes::<8>(),
            yd in finite_f32(),
            q8b in any_bytes::<256>(),
        ) {
            let blk = BlockIQ2XS { d: d_bits, qs, scales };
            let mut q8 = [0i8; TILE_K];
            for i in 0..TILE_K { q8[i] = q8b[i] as i8; }
            let y = q8_block(q8, yd);

            let mut t: TileSrc0<1, 1, NB_IQ2_XS> = TileSrc0::zeroed();
            unpack_iq2_xs(&[blk], 1, 1, &mut t);

            prop_assert_eq!(t.d[0][0].to_bits(), (f16_to_f32(blk.d) * 0.125f32).to_bits());
            for s in 0..NB_IQ2_XS {
                prop_assert!((1..=31).contains(&t.scales[0][0][s]));
            }

            let generic = ggml_vec_dot_iq2_xs_q8_k_generic(TILE_K, &[blk], &[y]);
            let bsum = tile_bsum::<NB_IQ2_XS, 16>(&t.q[0][0], &t.scales[0][0], &q8);
            let mut sumf = 0.0f32;
            sumf += (f16_to_f32(blk.d) * yd) * bsum as f32;
            let recon = 0.125f32 * sumf;
            prop_assert_eq!(generic.to_bits(), recon.to_bits(),
                "iq2_xs identity broken: generic={} recon={} bsum={} blk={:?}",
                generic, recon, bsum, blk);
        }

        /// IQ2_S identity (packed signs in the qs tail, qh 2-bit grid
        /// extension).
        #[test]
        fn prop_tile_iq2_s_block_identity(
            d_bits in any::<u16>().prop_map(|v| v & 0x7BFF),
            qs in any_bytes::<64>(),
            qh in any_bytes::<8>(),
            scales in any_bytes::<8>(),
            yd in finite_f32(),
            q8b in any_bytes::<256>(),
        ) {
            let blk = BlockIQ2S { d: d_bits, qs, qh, scales };
            let mut q8 = [0i8; TILE_K];
            for i in 0..TILE_K { q8[i] = q8b[i] as i8; }
            let y = q8_block(q8, yd);

            let mut t: TileSrc0<1, 1, NB_IQ2_S> = TileSrc0::zeroed();
            unpack_iq2_s(&[blk], 1, 1, &mut t);

            prop_assert_eq!(t.d[0][0].to_bits(), (f16_to_f32(blk.d) * 0.125f32).to_bits());
            let generic = ggml_vec_dot_iq2_s_q8_k_generic(TILE_K, &[blk], &[y]);
            let bsum = tile_bsum::<NB_IQ2_S, 16>(&t.q[0][0], &t.scales[0][0], &q8);
            let mut sumf = 0.0f32;
            sumf += (f16_to_f32(blk.d) * yd) * bsum as f32;
            let recon = 0.125f32 * sumf;
            prop_assert_eq!(generic.to_bits(), recon.to_bits(),
                "iq2_s identity broken: generic={} recon={} bsum={} blk={:?}",
                generic, recon, bsum, blk);
        }

        /// IQ3_XXS identity (e1/e2 entry pairing into 8 values per group,
        /// scale+signs in the 4 tail bytes).
        #[test]
        fn prop_tile_iq3_xxs_block_identity(
            d_bits in any::<u16>().prop_map(|v| v & 0x7BFF),
            qs in any_bytes::<96>(),
            yd in finite_f32(),
            q8b in any_bytes::<256>(),
        ) {
            let blk = BlockIQ3XXS { d: d_bits, qs };
            let mut q8 = [0i8; TILE_K];
            for i in 0..TILE_K { q8[i] = q8b[i] as i8; }
            let y = q8_block(q8, yd);

            let mut t: TileSrc0<1, 1, NB_IQ3_XXS> = TileSrc0::zeroed();
            unpack_iq3_xxs(&[blk], 1, 1, &mut t);

            prop_assert_eq!(t.d[0][0].to_bits(), (f16_to_f32(blk.d) * 0.25f32).to_bits());
            for s in 0..NB_IQ3_XXS {
                prop_assert!((1..=31).contains(&t.scales[0][0][s]));
            }
            let generic = ggml_vec_dot_iq3_xxs_q8_k_generic(TILE_K, &[blk], &[y]);
            let bsum = tile_bsum::<NB_IQ3_XXS, 32>(&t.q[0][0], &t.scales[0][0], &q8);
            let mut sumf = 0.0f32;
            sumf += (f16_to_f32(blk.d) * yd) * bsum as f32;
            let recon = 0.25f32 * sumf;
            prop_assert_eq!(generic.to_bits(), recon.to_bits(),
                "iq3_xxs identity broken: generic={} recon={} bsum={} blk={:?}",
                generic, recon, bsum, blk);
        }

        /// IQ3_S identity (nibble-pair scales 1+2*ls, explicit sign bytes,
        /// 9-bit grid indices via qh).
        #[test]
        fn prop_tile_iq3_s_block_identity(
            d_bits in any::<u16>().prop_map(|v| v & 0x7BFF),
            qs in any_bytes::<64>(),
            qh in any_bytes::<8>(),
            signs in any_bytes::<32>(),
            scales in any_bytes::<4>(),
            yd in finite_f32(),
            q8b in any_bytes::<256>(),
        ) {
            let blk = BlockIQ3S { d: d_bits, qs, qh, signs, scales };
            let mut q8 = [0i8; TILE_K];
            for i in 0..TILE_K { q8[i] = q8b[i] as i8; }
            let y = q8_block(q8, yd);

            let mut t: TileSrc0<1, 1, NB_IQ3_S> = TileSrc0::zeroed();
            unpack_iq3_s(&[blk], 1, 1, &mut t);

            prop_assert_eq!(t.d[0][0].to_bits(), f16_to_f32(blk.d).to_bits());
            for s in 0..NB_IQ3_S {
                prop_assert!((1..=31).contains(&t.scales[0][0][s]));
            }
            let generic = ggml_vec_dot_iq3_s_q8_k_generic(TILE_K, &[blk], &[y]);
            let bsum = tile_bsum::<NB_IQ3_S, 32>(&t.q[0][0], &t.scales[0][0], &q8);
            let mut sumf = 0.0f32;
            sumf += (f16_to_f32(blk.d) * yd) * bsum as f32;
            let recon = sumf;
            prop_assert_eq!(generic.to_bits(), recon.to_bits(),
                "iq3_s identity broken: generic={} recon={} bsum={} blk={:?}",
                generic, recon, bsum, blk);
        }

        /// IQ4_XS identity: per-32-group dots under (ls-32) with the
        /// per-group f32 epilogue accumulated in group order -- EXACTLY the
        /// generic's one-block op sequence.
        #[test]
        fn prop_tile_iq4_xs_block_identity(
            d_bits in any::<u16>().prop_map(|v| v & 0x7BFF),
            scales_h in any::<u16>(),
            scales_l in any_bytes::<4>(),
            qs in any_bytes::<128>(),
            yd in finite_f32(),
            q8b in any_bytes::<256>(),
        ) {
            let blk = BlockIQ4XS { d: d_bits, scales_h, scales_l, qs };
            let mut q8 = [0i8; TILE_K];
            for i in 0..TILE_K { q8[i] = q8b[i] as i8; }
            let y = q8_block(q8, yd);

            let mut t: TileSrc0<1, 1, NB_IQ4_XS> = TileSrc0::zeroed();
            unpack_iq4_xs(&[blk], 1, 1, &mut t);

            prop_assert_eq!(t.d[0][0].to_bits(), f16_to_f32(blk.d).to_bits());
            for s in 0..NB_IQ4_XS {
                prop_assert!((-32..=31).contains(&t.scales[0][0][s]));
            }
            // codes are the biased kvalues -- debias equals the table exactly
            for e in 0..TILE_K {
                let nib = if (e % 32) < 16 {
                    blk.qs[16 * (e / 32) + (e % 32)] & 0xF
                } else {
                    blk.qs[16 * (e / 32) + (e % 32) - 16] >> 4
                };
                prop_assert_eq!((t.q[0][0][e] as i32 - 128) as i8, KVALUES_IQ4NL[nib as usize],
                    "iq4_xs code identity broken at e={}", e);
            }

            let generic = ggml_vec_dot_iq4_xs_q8_k_generic(TILE_K, &[blk], &[y]);
            let d4d8 = f16_to_f32(blk.d) * yd;
            let mut recon = 0.0f32;
            for g in 0..NB_IQ4_XS {
                let mut gd = 0i32;
                for e in 0..32 {
                    gd += (t.q[0][0][32 * g + e] as i32 - 128) * q8[32 * g + e] as i32;
                }
                recon += (d4d8 * t.scales[0][0][g] as f32) * gd as f32;
            }
            prop_assert_eq!(generic.to_bits(), recon.to_bits(),
                "iq4_xs identity broken: generic={} recon={} blk={:?}", generic, recon, blk);
        }

        /// The IQ-2b SIMD src0 unpack == the scalar arm over
        /// forall-random-blocks: BYTE-IDENTICAL tiles (the pshufb LUT
        /// expansion is the scalar LUT lookup element-for-element; the
        /// placement maps were verified to coincide at the design
        /// study). AVX2 hosts only; others don't compile the test.
        #[test]
        #[cfg(target_arch = "x86_64")]
        fn prop_tile_iq4_xs_simd_matches_scalar(
            d_bits in any::<u16>().prop_map(|v| v & 0x7BFF),
            scales_h in any::<u16>(),
            scales_l in any_bytes::<4>(),
            qs in any_bytes::<128>(),
        ) {
            if !is_x86_feature_detected!("avx2") {
                eprintln!("SKIP: host lacks AVX2");
                return Ok(());
            }
            let blk = BlockIQ4XS { d: d_bits, scales_h, scales_l, qs };
            let mut t_scalar: TileSrc0<1, 1, NB_IQ4_XS> = TileSrc0::zeroed();
            unpack_iq4_xs(&[blk], 1, 1, &mut t_scalar);
            let mut t_simd: TileSrc0<1, 1, NB_IQ4_XS> = TileSrc0::zeroed();
            // SAFETY: gated on the runtime AVX2 probe above
            unsafe { unpack_iq4_xs_simd(&[blk], 1, 1, &mut t_simd) };
            prop_assert_eq!(t_simd.q[0][0], t_scalar.q[0][0]);
            prop_assert_eq!(t_simd.scales[0][0], t_scalar.scales[0][0]);
            prop_assert_eq!(t_simd.d[0][0].to_bits(), t_scalar.d[0][0].to_bits());
        }

        /// src1_unpack_no_panic's proptest twin (the #35/B3 holding
        /// gate): the Kani harness covers ONE concrete window (1 row,
        /// kblk 0, SLABS 1) -- this carries the forall-random-blocks
        /// leg the fixed-config class cannot. EVERY q8_K bit pattern
        /// through BOTH production routes at a non-trivial window
        /// (2 rows x kblk 1 x SLABS 2 -- the driver's real windowing
        /// shape): the copy contract (codes exact, bsums sign-extended
        /// i16 -> i32 exact, d bit-exact), the pad contract under
        /// random prior tile state, and the contiguous route
        /// reproducing the indirection route exactly.
        #[test]
        fn prop_src1_unpack_random_bytes(
            row0 in proptest::collection::vec(any_q8k_block(), 3),
            row1 in proptest::collection::vec(any_q8k_block(), 3),
            dirty_q in any::<u8>(),
            dirty_bsum in any::<i16>(),
            dirty_d in any::<u32>(),
        ) {
            let rows: [&[BlockQ8K]; 2] = [&row0[..], &row1[..]];
            let mut t: TileSrc1<4, 2> = TileSrc1::zeroed();
            // pre-dirty the pad rows (2..4): the zero-pad contract must
            // hold for ANY prior tile state
            for r in 2..4 {
                for slab in 0..2 {
                    t.q[r][slab][0] = dirty_q as i8;
                    t.bsums[slab][0][r] = dirty_bsum as i32;
                    t.d[slab][r] = f32::from_bits(dirty_d);
                }
            }
            unpack_src1_q8_k(&rows, 1, 2, &mut t);
            // the copy contract through the kblk window: every code, every
            // widened bsum, the d bit pattern
            for r in 0..2 {
                for slab in 0..2 {
                    let blk = &rows[r][1 + slab];
                    for e in 0..TILE_K {
                        prop_assert_eq!(t.q[r][slab][e], blk.qs[e], "q r={} slab={} e={}", r, slab, e);
                    }
                    for g in 0..NB_MAX {
                        prop_assert_eq!(
                            t.bsums[slab][g][r],
                            blk.bsums[g] as i32,
                            "bsum r={} slab={} g={}",
                            r,
                            slab,
                            g
                        );
                    }
                    prop_assert_eq!(t.d[slab][r].to_bits(), blk.d.to_bits(), "d r={} slab={}", r, slab);
                }
            }
            // the pad contract: rows 2..4 zeroed regardless of prior state
            for r in 2..4 {
                for slab in 0..2 {
                    for e in 0..TILE_K {
                        prop_assert_eq!(t.q[r][slab][e], 0i8, "pad q r={} slab={} e={}", r, slab, e);
                    }
                    for g in 0..NB_MAX {
                        prop_assert_eq!(t.bsums[slab][g][r], 0, "pad bsum r={} slab={} g={}", r, slab, g);
                    }
                    prop_assert_eq!(
                        t.d[slab][r].to_bits(),
                        0.0f32.to_bits(),
                        "pad d r={} slab={}",
                        r,
                        slab
                    );
                }
            }
            // the driver's contiguous route over the SAME random rows
            // (flat layout, row_stride 3, same kblk window): the
            // tile_src1_contig_matches_indirection unit pin, forall-random
            let flat: Vec<BlockQ8K> = row0.iter().chain(row1.iter()).cloned().collect();
            let mut t_ct: TileSrc1<4, 2> = TileSrc1::zeroed();
            for r in 2..4 {
                for slab in 0..2 {
                    t_ct.q[r][slab][0] = dirty_q as i8;
                    t_ct.bsums[slab][0][r] = dirty_bsum as i32;
                    t_ct.d[slab][r] = f32::from_bits(dirty_d);
                }
            }
            unpack_src1_q8_k_contig(&flat, 3, 1, 2, &mut t_ct);
            for r in 0..4 {
                for slab in 0..2 {
                    for e in 0..TILE_K {
                        prop_assert_eq!(
                            t_ct.q[r][slab][e],
                            t.q[r][slab][e],
                            "contig q r={} slab={} e={}",
                            r,
                            slab,
                            e
                        );
                    }
                    for g in 0..NB_MAX {
                        prop_assert_eq!(
                            t_ct.bsums[slab][g][r],
                            t.bsums[slab][g][r],
                            "contig bsum r={} slab={} g={}",
                            r,
                            slab,
                            g
                        );
                    }
                    prop_assert_eq!(
                        t_ct.d[slab][r].to_bits(),
                        t.d[slab][r].to_bits(),
                        "contig d r={} slab={}",
                        r,
                        slab
                    );
                }
            }
        }
    }
    // -- IQ-3b: the K-QUANT tile identities (the IQ-0 discipline -- the
    // unpack is where the bugs live and here they are silent) --------------
    proptest! {
        #![proptest_config(ProptestConfig::with_cases(32))]

        /// Q4_K: the tile reconstructs the registry vec_dot within the
        /// fold-shape band (placement/scale bugs move values by orders of
        /// magnitude, not ulps), and the scale/min attributes pin the
        /// extraction exactly.
        #[test]
        fn prop_tile_q4_k_identity(
            d_bits in any::<u16>().prop_map(|v| v & 0x7BFF),
            dmin_bits in any::<u16>().prop_map(|v| v & 0x7BFF),
            scales in any_bytes::<12>(),
            qs in any_bytes::<128>(),
            yd in finite_f32(),
            q8b in any_bytes::<256>(),
        ) {
            let blk = BlockQ4K { d: d_bits, dmin: dmin_bits, scales: core::array::from_fn(|i| scales[i]), qs: core::array::from_fn(|i| qs[i]) };
            let mut q8 = [0i8; TILE_K];
            for i in 0..TILE_K { q8[i] = q8b[i] as i8; }
            let y = q8_block_bsums(q8, yd);

            let mut t: TileSrc0<1, 1, NB_Q4_K> = TileSrc0::zeroed();
            unpack_q4_k(&[blk], 1, 1, &mut t);
            prop_assert_eq!(t.d[0][0].to_bits(), f16_to_f32(blk.d).to_bits());
            prop_assert_eq!(t.dmin[0][0].to_bits(), f16_to_f32(blk.dmin).to_bits());
            for s in 0..NB_Q4_K {
                prop_assert!((0..=63).contains(&t.scales[0][0][s]), "scale {}", t.scales[0][0][s]);
                prop_assert!((0..=63).contains(&t.mins[0][0][s]), "min {}", t.mins[0][0][s]);
            }
            // codes are raw nibbles [0,15]
            for e in 0..TILE_K {
                prop_assert!((0..=15).contains(&(t.q[0][0][e] as i32)));
            }
            // reconstruct the generic's dot from the tile (d*sc*corr - dmin*m*bsum
            // per subblock, then the bsum needs the per-16 activation sums)
            let mut recon = 0.0f32;
            let mut sumi = 0i32;
            // Σ|terms| (the term-magnitude sum): the f32 fold noise between the
            // two op orders scales with the TERM magnitudes, not |generic| — a
            // cancelling draw (rare on random payloads; replayed seeds in
            // proptest-regressions/ggml/tiled/unpack.txt) makes a
            // result-relative band infeasibly tight (measured: d=1.12e-2 vs
            // bound 1.09e-2 at |generic|=108.7 with terms ~1e4). A
            // placement/scale bug still moves recon by ~mag, so the test's
            // discrimination is unchanged.
            let mut mag = 0.0f64;
            for sb in 0..NB_Q4_K {
                let mut corr = 0i32;
                for e in 0..32 {
                    corr += t.q[0][0][32 * sb + e] as i32 * q8[32 * sb + e] as i32;
                }
                // the min term consumes the BlockQ8K's OWN bsums (what the
                // generic AND the tiled arms consume -- the quantizer's
                // per-16 sums, not raw recomputation)
                let bsum = y.bsums[2 * sb] as i32 + y.bsums[2 * sb + 1] as i32;
                let term = f16_to_f32(blk.d) * yd * (t.scales[0][0][sb] * corr) as f32;
                recon += term;
                mag += term.abs() as f64;
                sumi += t.mins[0][0][sb] * bsum;
            }
            let min_term = f16_to_f32(blk.dmin) * yd * sumi as f32;
            recon -= min_term;
            mag += min_term.abs() as f64;
            let generic = vec_dot_q4_k_q8_k(TILE_K, &[blk], &[y]);
            // the overflow class (large finite d * yd exceeding f32 range on
            // random payloads) lands both sides at the same infinity -- the
            // identity holds trivially; only FINITE pairs carry the band
            if recon.is_finite() && generic.is_finite() {
                let d = (recon - generic).abs() as f64;
                prop_assert!(d <= 1e-4 * mag.max(generic.abs() as f64) + 1e-6,
                    "q4_k identity broken: generic={} recon={} mag={}", generic, recon, mag);
            }
        }

        /// Q5_K: same shape as Q4_K with the 5th bit folded in.
        #[test]
        fn prop_tile_q5_k_identity(
            d_bits in any::<u16>().prop_map(|v| v & 0x7BFF),
            dmin_bits in any::<u16>().prop_map(|v| v & 0x7BFF),
            scales in any_bytes::<12>(),
            qh in any_bytes::<32>(),
            qs in any_bytes::<128>(),
            yd in finite_f32(),
            q8b in any_bytes::<256>(),
        ) {
            let blk = BlockQ5K {
                d: d_bits, dmin: dmin_bits,
                scales: core::array::from_fn(|i| scales[i]),
                qh: core::array::from_fn(|i| qh[i]),
                qs: core::array::from_fn(|i| qs[i]),
            };
            let mut q8 = [0i8; TILE_K];
            for i in 0..TILE_K { q8[i] = q8b[i] as i8; }
            let y = q8_block_bsums(q8, yd);

            let mut t: TileSrc0<1, 1, NB_Q5_K> = TileSrc0::zeroed();
            unpack_q5_k(&[blk], 1, 1, &mut t);
            prop_assert_eq!(t.d[0][0].to_bits(), f16_to_f32(blk.d).to_bits());
            prop_assert_eq!(t.dmin[0][0].to_bits(), f16_to_f32(blk.dmin).to_bits());
            for e in 0..TILE_K {
                prop_assert!((0..=31).contains(&(t.q[0][0][e] as i32)));
            }
            let mut recon = 0.0f32;
            let mut sumi = 0i32;
            // Σ|terms| — see the q4_k twin for the class record
            let mut mag = 0.0f64;
            for sb in 0..NB_Q5_K {
                let mut corr = 0i32;
                for e in 0..32 {
                    corr += t.q[0][0][32 * sb + e] as i32 * q8[32 * sb + e] as i32;
                }
                // the min term consumes the BlockQ8K's OWN bsums (what the
                // generic AND the tiled arms consume -- the quantizer's
                // per-16 sums, not raw recomputation)
                let bsum = y.bsums[2 * sb] as i32 + y.bsums[2 * sb + 1] as i32;
                let term = f16_to_f32(blk.d) * yd * (t.scales[0][0][sb] * corr) as f32;
                recon += term;
                mag += term.abs() as f64;
                sumi += t.mins[0][0][sb] * bsum;
            }
            let min_term = f16_to_f32(blk.dmin) * yd * sumi as f32;
            recon -= min_term;
            mag += min_term.abs() as f64;
            let generic = vec_dot_q5_k_q8_k(TILE_K, &[blk], &[y]);
            // the overflow class (large finite d * yd exceeding f32 range on
            // random payloads) lands both sides at the same infinity -- the
            // identity holds trivially; only FINITE pairs carry the band
            if recon.is_finite() && generic.is_finite() {
                let d = (recon - generic).abs() as f64;
                prop_assert!(d <= 1e-4 * mag.max(generic.abs() as f64) + 1e-6,
                    "q5_k identity broken: generic={} recon={} mag={}", generic, recon, mag);
            }
        }

        /// Q6_K: the 6-bit codes are the raw field [0,63] (the arms debias by
        /// BIAS=32); the scales are SIGN-EXTENDED int8.
        #[test]
        fn prop_tile_q6_k_identity(
            d_bits in any::<u16>().prop_map(|v| v & 0x7BFF),
            ql in any_bytes::<128>(),
            qh in any_bytes::<64>(),
            sc in any_bytes::<16>(),
            yd in finite_f32(),
            q8b in any_bytes::<256>(),
        ) {
            let blk = BlockQ6K {
                d: d_bits,
                ql: core::array::from_fn(|i| ql[i]),
                qh: core::array::from_fn(|i| qh[i]),
                scales: core::array::from_fn(|i| sc[i] as i8),
            };
            let mut q8 = [0i8; TILE_K];
            for i in 0..TILE_K { q8[i] = q8b[i] as i8; }
            let y = q8_block_bsums(q8, yd);

            let mut t: TileSrc0<1, 1, NB_Q6_K> = TileSrc0::zeroed();
            unpack_q6_k(&[blk], 1, 1, &mut t);
            prop_assert_eq!(t.d[0][0].to_bits(), f16_to_f32(blk.d).to_bits());
            for s in 0..NB_Q6_K {
                prop_assert_eq!(t.scales[0][0][s], blk.scales[s] as i32, "scale sign-extension at {}", s);
            }
            for e in 0..TILE_K {
                prop_assert!((0..=63).contains(&(t.q[0][0][e] as i32)));
            }
            // reconstruct: per 16-subblock, d*(sc*(Σ(code-32)*q8)) -- the
            // generic folds per-16 with int8 scales
            let mut recon = 0.0f32;
            // Σ|terms| — see the q4_k twin for the class record
            let mut mag = 0.0f64;
            for sb in 0..NB_Q6_K {
                let mut corr = 0i32;
                for e in 0..16 {
                    corr += (t.q[0][0][16 * sb + e] as i32 - 32) * q8[16 * sb + e] as i32;
                }
                let term = f16_to_f32(blk.d) * yd * (t.scales[0][0][sb] * corr) as f32;
                recon += term;
                mag += term.abs() as f64;
            }
            let generic = vec_dot_q6_k_q8_k(TILE_K, &[blk], &[y]);
            // the overflow class (large finite d * yd exceeding f32 range on
            // random payloads) lands both sides at the same infinity -- the
            // identity holds trivially; only FINITE pairs carry the band
            if recon.is_finite() && generic.is_finite() {
                let d = (recon - generic).abs() as f64;
                prop_assert!(d <= 1e-4 * mag.max(generic.abs() as f64) + 1e-6,
                    "q6_k identity broken: generic={} recon={} mag={}", generic, recon, mag);
            }
        }
    }
}

/// C-vector consumers (the IQ-0 oracle leg). Under
/// `TEMPURA_CROSSVAL_STRICT=1` a missing vector FAILS instead of skipping --
/// these tests are the fail-closed gates of the round's identity claims.
#[cfg(test)]
mod crossval_tests {
    use super::*;
    use crate::ggml::blocks::cast_blocks;
    use crate::ggml::dequantize::{
        dequantize_row_iq2_s, dequantize_row_iq2_xs, dequantize_row_iq2_xxs, dequantize_row_iq3_s,
        dequantize_row_iq3_xxs,
    };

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

    fn require_vector(name: &str) -> Option<Vec<u8>> {
        match load_test_vector(name) {
            Some(v) => Some(v),
            None if std::env::var("TEMPURA_CROSSVAL_STRICT")
                .map(|v| v != "0")
                .unwrap_or(false) =>
            {
                panic!(
                    "TEMPURA_CROSSVAL_STRICT: missing tests-ggml/{name} (run tests-ggml/run_crossval.sh)"
                )
            }
            None => {
                eprintln!("SKIP: {name} not generated (run tests-ggml/run_crossval.sh)");
                None
            }
        }
    }

    /// The EXISTING iq4xs dequant vectors consumed AT THE INTEGER LEVEL:
    /// unpack the block into the tile, reconstruct each element as
    /// (tile.d * tile.scale as f32) * (code - 128) -- the C dequantize_-
    /// row_iq4_xs op order -- and require bit-equality vs the C f32 record.
    /// The tile's codes never touch a float here: the identity is that the
    /// biased code plus the stored scale plus the d fold ARE the dequant.
    #[test]
    fn ggml_crossval_iq4xs_tile_unpack_dequant_identity() {
        let Some(data) = require_vector("iq4xs_quantized.bin") else {
            return;
        };
        let Some(ggml_deq) = load_f32_vector("iq4xs_dequantized.bin") else {
            return;
        };
        let blocks: &[BlockIQ4XS] = cast_blocks(&data, std::mem::size_of::<BlockIQ4XS>());
        assert_eq!(blocks.len() * TILE_K, ggml_deq.len());
        let mut t: TileSrc0<1, 1, NB_IQ4_XS> = TileSrc0::zeroed();
        unpack_iq4_xs(blocks, 1, 1, &mut t);
        let mut exact = 0usize;
        for e in 0..TILE_K {
            let dl = t.d[0][0] * t.scales[0][0][e / 32] as f32;
            let recon = dl * ((t.q[0][0][e] as i32 - 128) as i8 as f32);
            if recon.to_bits() == ggml_deq[e].to_bits() {
                exact += 1;
            } else {
                eprintln!("  e={e}: recon={recon} ggml={}", ggml_deq[e]);
            }
        }
        eprintln!(
            "IQ4_XS tile-unpack dequant identity: {exact}/{} bit-exact",
            ggml_deq.len()
        );
        assert_eq!(
            exact,
            ggml_deq.len(),
            "the unpacked tile must reproduce dequantize_row_iq4_xs bit-exactly \
             (code-128 == kvalue, scales == ls-32, d unfolded)"
        );
    }

    // -- grid-family dequant gates (bit-exact; close the two finds of this
    // round: iq2_xxs's wrong grid-index bytes and iq3_s's crossed db lanes
    // survived for exactly as long as these formats had no C dequant
    // vectors) ---------------------------------------------------------------

    fn bit_exact_dequant_512(name: &str, ours: impl FnOnce(&mut [f32]), ggml_deq: &[f32]) {
        let mut our_deq = vec![0.0f32; ggml_deq.len()];
        ours(&mut our_deq);
        let mut exact = 0usize;
        for i in 0..ggml_deq.len() {
            if our_deq[i].to_bits() == ggml_deq[i].to_bits() {
                exact += 1;
            } else {
                eprintln!("  {name} i={i}: ours={} ggml={}", our_deq[i], ggml_deq[i]);
            }
        }
        eprintln!("{name}: {exact}/{} bit-exact", ggml_deq.len());
        assert_eq!(exact, ggml_deq.len(), "{name} must be bit-exact vs ggml");
    }

    #[test]
    fn ggml_crossval_iq2xxs_dequantize() {
        let Some(data) = require_vector("iq2xxs_dq_quantized.bin") else {
            return;
        };
        let Some(ggml_deq) = load_f32_vector("iq2xxs_dq_dequantized.bin") else {
            return;
        };
        let blocks: &[BlockIQ2XXS] = cast_blocks(&data, std::mem::size_of::<BlockIQ2XXS>());
        bit_exact_dequant_512(
            "IQ2_XXS dequant cross-val",
            |o| dequantize_row_iq2_xxs(blocks, o),
            &ggml_deq,
        );
    }

    #[test]
    fn ggml_crossval_iq2xs_dequantize() {
        let Some(data) = require_vector("iq2xs_dq_quantized.bin") else {
            return;
        };
        let Some(ggml_deq) = load_f32_vector("iq2xs_dq_dequantized.bin") else {
            return;
        };
        let blocks: &[BlockIQ2XS] = cast_blocks(&data, std::mem::size_of::<BlockIQ2XS>());
        bit_exact_dequant_512(
            "IQ2_XS dequant cross-val",
            |o| dequantize_row_iq2_xs(blocks, o),
            &ggml_deq,
        );
    }

    #[test]
    fn ggml_crossval_iq2s_dequantize() {
        let Some(data) = require_vector("iq2s_dq_quantized.bin") else {
            return;
        };
        let Some(ggml_deq) = load_f32_vector("iq2s_dq_dequantized.bin") else {
            return;
        };
        let blocks: &[BlockIQ2S] = cast_blocks(&data, std::mem::size_of::<BlockIQ2S>());
        bit_exact_dequant_512(
            "IQ2_S dequant cross-val",
            |o| dequantize_row_iq2_s(blocks, o),
            &ggml_deq,
        );
    }

    #[test]
    fn ggml_crossval_iq3xxs_dequantize() {
        let Some(data) = require_vector("iq3xxs_dq_quantized.bin") else {
            return;
        };
        let Some(ggml_deq) = load_f32_vector("iq3xxs_dq_dequantized.bin") else {
            return;
        };
        let blocks: &[BlockIQ3XXS] = cast_blocks(&data, std::mem::size_of::<BlockIQ3XXS>());
        bit_exact_dequant_512(
            "IQ3_XXS dequant cross-val",
            |o| dequantize_row_iq3_xxs(blocks, o),
            &ggml_deq,
        );
    }

    #[test]
    fn ggml_crossval_iq3s_dequantize() {
        let Some(data) = require_vector("iq3s_dq_quantized.bin") else {
            return;
        };
        let Some(ggml_deq) = load_f32_vector("iq3s_dq_dequantized.bin") else {
            return;
        };
        let blocks: &[BlockIQ3S] = cast_blocks(&data, std::mem::size_of::<BlockIQ3S>());
        bit_exact_dequant_512(
            "IQ3_S dequant cross-val",
            |o| dequantize_row_iq3_s(blocks, o),
            &ggml_deq,
        );
    }

    /// THE C-TILED-OUTPUT PROBE consumers (IQ-0 scope): (1) the dumped
    /// weights reproduce from the identical Rust-side maker byte-for-byte;
    /// (2) the tile unpack reproduces the C's own dequant of the FULL
    /// dumped weight matrix bit-exactly; (3) the tiled-ON vs tiled-OFF dst
    /// pair is measured and gated (the true measured band on real data --
    /// the pair guards upstream behavior drift on every re-pin). The full
    /// dst-level Rust-vs-C comparison WAITS FOR IQ-1's driver by scope
    /// contract (no driver exists in IQ-0) -- recorded in the status entry.
    #[test]
    fn ggml_crossval_iq4xs_tiled_probe() {
        const PROBE_N: usize = 64;
        const PROBE_M: usize = 16;

        let Some(ws) = require_vector("iq4xs_tiled_weights.bin") else {
            return;
        };
        let Some(_acts) = load_test_vector("iq4xs_tiled_activations.bin") else {
            return;
        };
        let Some(dq) = load_f32_vector("iq4xs_tiled_weights_dequant.bin") else {
            return;
        };
        let Some(dst_on) = load_f32_vector("iq4xs_tiled_dst_on.bin") else {
            return;
        };
        let Some(dst_off) = load_f32_vector("iq4xs_tiled_dst_off.bin") else {
            return;
        };

        assert_eq!(ws.len(), PROBE_N * std::mem::size_of::<BlockIQ4XS>());
        assert_eq!(dq.len(), PROBE_N * TILE_K);
        assert_eq!(dst_on.len(), PROBE_M * PROBE_N);
        assert_eq!(dst_off.len(), PROBE_M * PROBE_N);

        // (1) maker parity: the dump reproduces from the Rust side exactly
        let rust_blocks = super::tests::make_iq4xs_blocks(PROBE_N, 0);
        assert_eq!(ws.len(), std::mem::size_of_val(rust_blocks.as_slice()));
        for (row, blk) in rust_blocks.iter().enumerate() {
            let off = row * std::mem::size_of::<BlockIQ4XS>();
            let got = &ws[off..off + std::mem::size_of::<BlockIQ4XS>()];
            let want = unsafe {
                std::slice::from_raw_parts(
                    blk as *const BlockIQ4XS as *const u8,
                    std::mem::size_of::<BlockIQ4XS>(),
                )
            };
            assert_eq!(got, want, "maker parity broken at row {row}");
        }

        // (2) the integer-level identity on the FULL dumped matrix: unpack
        // every weight row into one tile window, reconstruct each element
        // in the C dequant op order, compare vs the C-computed dequant.
        let blocks: &[BlockIQ4XS] = cast_blocks(&ws, std::mem::size_of::<BlockIQ4XS>());
        let mut t: TileSrc0<PROBE_N, 1, NB_IQ4_XS> = TileSrc0::zeroed();
        unpack_iq4_xs(blocks, 1, PROBE_N, &mut t);
        let mut exact = 0usize;
        for r in 0..PROBE_N {
            for e in 0..TILE_K {
                let dl = t.d[0][r] * t.scales[r][0][e / 32] as f32;
                let recon = dl * ((t.q[r][0][e] as i32 - 128) as i8 as f32);
                if recon.to_bits() == dq[r * TILE_K + e].to_bits() {
                    exact += 1;
                } else {
                    eprintln!("  row={r} e={e}: recon={} c={}", recon, dq[r * TILE_K + e]);
                }
            }
        }
        eprintln!(
            "IQ4_XS tiled probe: full-matrix tile-unpack dequant identity {exact}/{} bit-exact",
            PROBE_N * TILE_K
        );
        assert_eq!(exact, PROBE_N * TILE_K);

        // (3) the ON/OFF pair: measured band + regression gate
        let mut max_abs = 0.0f32;
        let mut max_rel = 0.0f32;
        let mut worst = 0usize;
        for i in 0..dst_on.len() {
            let d = (dst_on[i] - dst_off[i]).abs();
            if d > max_abs {
                max_abs = d;
            }
            let scale = dst_off[i].abs().max(1e-3);
            let rel = d / scale;
            if rel > max_rel {
                max_rel = rel;
                worst = i;
            }
        }
        eprintln!(
            "IQ4_XS tiled probe: tiled-ON vs tiled-OFF band: max_abs={:.3e} max_rel={:.3e} (worst idx {}, dst_on={} dst_off={})",
            max_abs, max_rel, worst, dst_on[worst], dst_off[worst]
        );
        // the design's predicted class: fold shape <= ~1e-5; band two orders
        // above as the regression gate
        assert!(
            max_rel <= 1e-4,
            "tiled vs untiled band regressed: {max_rel:.3e}"
        );
    }
}

/// Fixed-dim Kani harnesses (the round-9 class: fixed dims + fully
/// symbolic block bytes; no symbolic sizes). Staged 2026-12-10j for the
/// fishtank windows (the standing rule: Kani runs on FISHTANK ONLY, one
/// harness at a time under the ulimit/timeout protocol).
///
/// COST FIX (the first fishtank attempt, same class as the q6k wall): the
/// first cut asserted the bias identities per element over ALL 256
/// elements -- the assert loops' LUT/grid selects blew the instance to
/// 36360 VCCs (4178 after slicing) and the run DIED IN THE PROPOSITIONAL
/// REDUCTION at the 2400s cap. Per the recorded fix class (cut the
/// symbolic count, never the cap) and the wave-1 division of labor, the
/// VALUE identities (codes == kvalues/grid-byte biased, ranges, scale
/// expansions) are proven UNBOUNDED in verus-verified/ggml_tiled_unpack.rs
/// and forall-random-blocks by the proptest identities + the bit-exact
/// C-vector consumers -- the Kani leg keeps the PANIC/LAYOUT safety
/// (fully symbolic bytes, the unpack runs, Kani's implicit checks) plus
/// ONE SAMPLED-ELEMENT identity (a symbolic index carrying the same
/// select, one per plane) as the in-tool spot pin, and unwinds are
/// right-sized to the real loop structure.
///
/// SECOND COST FIX (same fishtank weather, next step): the slimmed cut
/// STILL died at the cap -- the remaining giant is the 65536-way f16-LUT
/// select that a symbolic d feeds through the production f16_to_f32;
/// the q4k 12-10i precedent survived ONE such read (294.7s) but these
/// harnesses' table selects on top push the propositional reduction over.
/// d carries NO index arithmetic in the unpack (a plain copy/fold into
/// the tile's f32 slot -- no layout content), so it is CONCRETE (f16
/// 1.0) here: every PAYLOAD byte stays fully symbolic, which is the
/// load-bearing content; the f16 decode itself is production-proven by
/// the whole crossval suite. Recorded honestly: the symbolic-d fence is
/// feasible only under a smaller table-select budget than this harness
/// family has.
#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(140)]
    fn iq4xs_unpack_no_panic() {
        let mut blk = BlockIQ4XS {
            d: 0,
            scales_h: 0,
            scales_l: [0; 4],
            qs: [0; 128],
        };
        blk.d = 0x3C00; // f16 1.0
        blk.scales_h = kani::any();
        for i in 0..4 {
            blk.scales_l[i] = kani::any();
        }
        for i in 0..128 {
            blk.qs[i] = kani::any();
        }
        let mut q = [0u8; TILE_K];
        let mut sc = [0i32; NB_IQ4_XS];
        let mut d = 0.0f32;
        unpack_iq4_xs_block(&blk, &mut q, &mut sc, &mut d);
        // sampled-element identity: code == kvalues[nib] + 128 in [1, 241],
        // scale == ls - 32 in [-32, 31]
        let e: usize = kani::any();
        kani::assume(e < TILE_K);
        assert!((1..=241).contains(&(q[e] as i32)), "biased kvalue range");
        let g: usize = kani::any();
        kani::assume(g < NB_IQ4_XS);
        assert!((-32..=31).contains(&sc[g]), "scale range");
    }

    /// The SIMD src0 unpack's store-offset decomposition (the IQ-2b
    /// round-2 born-split shard), RE-POINTED at the production index map
    /// (the #35/B2 repair, 2026-12-24): the address chain lives in the
    /// pure fns the AVX2 body calls (`iq4xs_simd_src_offset` /
    /// `iq4xs_simd_store_offset`), and this shard proves THOSE -- a
    /// drift in the production offset math now FAILS the proof (the
    /// pre-repair harness restated the arithmetic inline and could not).
    /// For EVERY in-range (u, half): the 32-byte source load stays
    /// inside the 128-byte qs plane, the 16-byte store stays inside the
    /// TILE_K q row (overflow is Kani-implicit under checked
    /// arithmetic), and the offset map is INJECTIVE -- the 16 stores
    /// partition the row. The SIMD body itself is probe-gated machine
    /// code (the vec_llama.rs manifest precedent); the byte-identity
    /// pin against the scalar arm is the value evidence, this shard
    /// carries the index math.
    #[kani::proof]
    fn unpack_iq4xs_simd_store_bounds() {
        let u: usize = kani::any();
        let h: usize = kani::any();
        kani::assume(u < 4 && h < 4);
        // source load through the production offset fn: qs[src..src+32]
        // inside the 128-byte qs plane
        let src = iq4xs_simd_src_offset(u);
        assert!(src + 32 <= 128);
        // the 16-byte store at the production offset: [off, off+16)
        // inside the TILE_K-byte q row
        let off = iq4xs_simd_store_offset(u, h);
        assert!(off + 16 <= TILE_K);
        // injectivity: a second in-range store colliding with this one's
        // offset must be the same (u, h)
        let u2: usize = kani::any();
        let h2: usize = kani::any();
        kani::assume(u2 < 4 && h2 < 4);
        if iq4xs_simd_store_offset(u2, h2) == off {
            assert!(u2 == u && h2 == h);
        }
    }

    #[kani::proof]
    #[kani::unwind(50)]
    fn iq2xxs_unpack_no_panic() {
        let mut blk = BlockIQ2XXS { d: 0, qs: [0; 32] };
        blk.d = 0x3C00; // f16 1.0
        for i in 0..32 {
            blk.qs[i] = kani::any();
        }
        let mut q = [0u8; TILE_K];
        let mut sc = [0i32; NB_IQ2_XXS];
        let mut d = 0.0f32;
        unpack_iq2_xxs_block(&blk, &mut q, &mut sc, &mut d);
        let e: usize = kani::any();
        kani::assume(e < TILE_K);
        assert!(
            (128 - 43..=128 + 43).contains(&(q[e] as i32)),
            "iq2xxs code range"
        );
        let g: usize = kani::any();
        kani::assume(g < NB_IQ2_XXS);
        assert!((1..=31).contains(&sc[g]), "scale range");
    }

    #[kani::proof]
    #[kani::unwind(50)]
    fn iq2xs_unpack_no_panic() {
        let mut blk = BlockIQ2XS {
            d: 0,
            qs: [0; 32],
            scales: [0; 8],
        };
        blk.d = 0x3C00; // f16 1.0
        for i in 0..32 {
            blk.qs[i] = kani::any();
        }
        for i in 0..8 {
            blk.scales[i] = kani::any();
        }
        let mut q = [0u8; TILE_K];
        let mut sc = [0i32; NB_IQ2_XS];
        let mut d = 0.0f32;
        unpack_iq2_xs_block(&blk, &mut q, &mut sc, &mut d);
        let e: usize = kani::any();
        kani::assume(e < TILE_K);
        assert!(
            (128 - 43..=128 + 43).contains(&(q[e] as i32)),
            "iq2xs code range"
        );
        let g: usize = kani::any();
        kani::assume(g < NB_IQ2_XS);
        assert!((1..=31).contains(&sc[g]), "scale range");
    }

    #[kani::proof]
    #[kani::unwind(70)]
    fn iq2s_unpack_no_panic() {
        let mut blk = BlockIQ2S {
            d: 0,
            qs: [0; 64],
            qh: [0; 8],
            scales: [0; 8],
        };
        blk.d = 0x3C00; // f16 1.0
        for i in 0..64 {
            blk.qs[i] = kani::any();
        }
        for i in 0..8 {
            blk.qh[i] = kani::any();
            blk.scales[i] = kani::any();
        }
        let mut q = [0u8; TILE_K];
        let mut sc = [0i32; NB_IQ2_S];
        let mut d = 0.0f32;
        unpack_iq2_s_block(&blk, &mut q, &mut sc, &mut d);
        let e: usize = kani::any();
        kani::assume(e < TILE_K);
        assert!(
            (128 - 43..=128 + 43).contains(&(q[e] as i32)),
            "iq2s code range"
        );
        let g: usize = kani::any();
        kani::assume(g < NB_IQ2_S);
        assert!((1..=31).contains(&sc[g]), "scale range");
    }

    #[kani::proof]
    #[kani::unwind(105)]
    fn iq3xxs_unpack_no_panic() {
        let mut blk = BlockIQ3XXS { d: 0, qs: [0; 96] };
        blk.d = 0x3C00; // f16 1.0
        for i in 0..96 {
            blk.qs[i] = kani::any();
        }
        let mut q = [0u8; TILE_K];
        let mut sc = [0i32; NB_IQ3_XXS];
        let mut d = 0.0f32;
        unpack_iq3_xxs_block(&blk, &mut q, &mut sc, &mut d);
        let e: usize = kani::any();
        kani::assume(e < TILE_K);
        assert!(
            (128 - 62..=128 + 62).contains(&(q[e] as i32)),
            "iq3xxs code range"
        );
        let g: usize = kani::any();
        kani::assume(g < NB_IQ3_XXS);
        assert!((1..=31).contains(&sc[g]), "scale range");
    }

    #[kani::proof]
    #[kani::unwind(70)]
    fn iq3s_unpack_no_panic() {
        let mut blk = BlockIQ3S {
            d: 0,
            qs: [0; 64],
            qh: [0; 8],
            signs: [0; 32],
            scales: [0; 4],
        };
        blk.d = 0x3C00; // f16 1.0
        for i in 0..64 {
            blk.qs[i] = kani::any();
        }
        for i in 0..8 {
            blk.qh[i] = kani::any();
        }
        for i in 0..32 {
            blk.signs[i] = kani::any();
        }
        for i in 0..4 {
            blk.scales[i] = kani::any();
        }
        let mut q = [0u8; TILE_K];
        let mut sc = [0i32; NB_IQ3_S];
        let mut d = 0.0f32;
        unpack_iq3_s_block(&blk, &mut q, &mut sc, &mut d);
        let e: usize = kani::any();
        kani::assume(e < TILE_K);
        assert!(
            (128 - 15..=128 + 15).contains(&(q[e] as i32)),
            "iq3s code range"
        );
        let g: usize = kani::any();
        kani::assume(g < NB_IQ3_S);
        assert!((1..=31).contains(&sc[g]), "scale range");
    }

    /// The src1 activation mapping: codes/bsums copied exactly, d kept, the
    /// ragged tail zero-padded -- sampled indices over fully symbolic q8_K
    /// bytes.
    #[kani::proof]
    #[kani::unwind(280)]
    fn src1_unpack_no_panic() {
        let mut row0 = BlockQ8K {
            d: 0.0,
            qs: [0i8; TILE_K],
            bsums: [0i16; NB_MAX],
        };
        let dv: f32 = kani::any();
        kani::assume(dv.is_finite());
        row0.d = dv;
        for i in 0..TILE_K {
            row0.qs[i] = kani::any();
        }
        for g in 0..NB_MAX {
            row0.bsums[g] = kani::any();
        }
        let rows: [&[BlockQ8K]; 1] = [&[row0]];
        let mut t1: TileSrc1<4, 1> = TileSrc1::zeroed();
        // pre-dirty pad rows: the zero-pad contract must hold for any prior
        t1.q[3][0][0] = 42i8;
        t1.bsums[0][0][2] = 7;
        t1.d[0][3] = 1.0;
        unpack_src1_q8_k(&rows, 0, 1, &mut t1);
        let e: usize = kani::any();
        kani::assume(e < TILE_K);
        let g: usize = kani::any();
        kani::assume(g < NB_MAX);
        assert_eq!(t1.q[0][0][e], row0.qs[e]);
        assert_eq!(t1.bsums[0][g][0], row0.bsums[g] as i32);
        assert_eq!(t1.d[0][0].to_bits(), row0.d.to_bits());
        let r: usize = kani::any();
        kani::assume(r >= 1 && r < 4);
        assert_eq!(t1.q[r][0][0], 0i8);
        assert_eq!(t1.bsums[0][0][r], 0);
        assert_eq!(t1.d[0][r], 0.0f32);
    }

    /// The window wrapper's index map on the concrete worst-case shape
    /// (3 rows x stride 2 over a 5-block byte window, middle block
    /// symbolic): the addressing runs the actual code path; the
    /// forall-(n_rows, stride) span safety is the Verus lemma
    /// iq4xs_window_span_no_overflow in ggml_tiled_unpack.rs. COST HISTORY, recorded honestly: cut 1
    /// (symbolic n_rows/row_stride over a [BlockIQ4XS; 5] struct-array
    /// literal) OOM'd in the propositional reduction under the 33.4 GB
    /// cap; the "cut 2" commit fixed only this doc (the body replace
    /// silently no-op'd -- the fishtank retry was the SAME harness, and
    /// the SAME OOM was expected, not new evidence). THIS cut is the real
    /// second form: concrete shape + the window built as a RAW BYTE ARRAY
    /// and cast through the production cast_blocks (the real mmap-typed
    /// route; same borrow shape as the src1 harness, which verifies
    /// fine -- Kani's per-element update encoding of the 5-element
    /// STRUCT-array literal is the pathology, 1030s Symex / 18.6M steps).
    #[kani::proof]
    #[kani::unwind(160)]
    fn iq4xs_window_stride_index_safety() {
        use crate::ggml::blocks::cast_blocks;
        let mut window = [0u8; 5 * 136];
        // middle block (index 2) fully symbolic
        for i in 0..136 {
            window[2 * 136 + i] = kani::any();
        }
        let rows: &[BlockIQ4XS] = cast_blocks(&window, 136);
        let mut t: TileSrc0<4, 1, NB_IQ4_XS> = TileSrc0::zeroed();
        unpack_iq4_xs(rows, 2, 3, &mut t);
    }

    /// The span-precondition shard (2026-12-10l split: this component was
    /// previously only exercised incidentally, via the concrete window
    /// shape above): `check_src0_span` ACCEPTS every window the driver
    /// can legally hand it -- n_rows within the tile ROWS bound,
    /// row_stride >= slabs, rows_len covering the (rows-1)*stride+slabs
    /// span -- for ALL such shapes (no panic; the rejection side is the
    /// assert's own fail-closed text, pinned by the unit tests).
    #[kani::proof]
    fn src0_span_check_accepts_valid_windows() {
        let rows_len: usize = kani::any();
        let row_stride: usize = kani::any();
        let n_rows: usize = kani::any();
        let slabs: usize = kani::any();
        kani::assume(1 <= n_rows && n_rows <= 256);
        kani::assume(1 <= slabs && slabs <= 16);
        kani::assume(row_stride >= slabs && row_stride <= 64);
        kani::assume(rows_len >= (n_rows - 1) * row_stride + slabs);
        kani::assume(rows_len <= 1 << 22);
        check_src0_span(rows_len, row_stride, n_rows, slabs);
    }
    // -- IQ-3b: the K-QUANT shards (born-split, one property each;
    // subtraction-form assumes only where INDEX bounds appear -- the
    // element-index forms are the standing pattern) ---------------------

    /// The 12-byte kmask scales/mins decode: ANY byte payload decodes
    /// without panic, and both extracted planes land in [0, 63] (6-bit
    /// fields; the mins chain's input range -- the HAS_MIN fold's
    /// overflow story composes with the cell shard's assumed range).
    #[kani::proof]
    #[kani::unwind(30)]
    fn q4k_scales_mins_decode_no_panic() {
        let mut scales = [0u8; 12];
        for i in 0..12 {
            scales[i] = kani::any();
        }
        let mut sc = [0i32; NB_Q4_K];
        let mut mn = [0i32; NB_Q4_K];
        unpack_q4k_scales_mins(&scales, &mut sc, &mut mn);
        for s in 0..NB_Q4_K {
            assert!((0..=63).contains(&sc[s]), "scale range");
            assert!((0..=63).contains(&mn[s]), "min range");
        }
    }

    /// Q4_K block unpack: ANY payload bytes, no panic; codes are RAW
    /// nibbles [0,15] (no LUT, no bias -- the arms' BIAS=0 class), and
    /// the tile's d/dmin carry the block's exact f16 bits (finite here:
    /// d/dmin pinned to 1.0 -- NaN payload weights are out of contract,
    /// the iq4xs precedent).
    #[kani::proof]
    #[kani::unwind(160)]
    fn q4k_unpack_block_no_panic() {
        let mut blk = BlockQ4K {
            d: 0x3C00,
            dmin: 0x3C00,
            scales: [0; 12],
            qs: [0; 128],
        };
        for i in 0..12 {
            blk.scales[i] = kani::any();
        }
        for i in 0..128 {
            blk.qs[i] = kani::any();
        }
        let mut t: TileSrc0<1, 1, NB_Q4_K> = TileSrc0::zeroed();
        unpack_q4_k(&[blk], 1, 1, &mut t);
        let e: usize = kani::any();
        kani::assume(e < TILE_K);
        assert!(
            (0..=15).contains(&(t.q[0][0][e] as i32)),
            "raw nibble range"
        );
        let g: usize = kani::any();
        kani::assume(g < NB_Q4_K);
        assert!((0..=63).contains(&t.scales[0][0][g]), "tile scale range");
        assert!((0..=63).contains(&t.mins[0][0][g]), "tile min range");
    }

    /// Q5_K block unpack: codes [0,31] (the 5th bit folded at unpack),
    /// scales/mins [0,63], no panic for ANY payload.
    #[kani::proof]
    #[kani::unwind(160)]
    fn q5k_unpack_block_no_panic() {
        let mut blk = BlockQ5K {
            d: 0x3C00,
            dmin: 0x3C00,
            scales: [0; 12],
            qh: [0; 32],
            qs: [0; 128],
        };
        for i in 0..12 {
            blk.scales[i] = kani::any();
        }
        for i in 0..32 {
            blk.qh[i] = kani::any();
        }
        for i in 0..128 {
            blk.qs[i] = kani::any();
        }
        let mut t: TileSrc0<1, 1, NB_Q4_K> = TileSrc0::zeroed();
        unpack_q5_k(&[blk], 1, 1, &mut t);
        let e: usize = kani::any();
        kani::assume(e < TILE_K);
        assert!(
            (0..=31).contains(&(t.q[0][0][e] as i32)),
            "5-bit code range"
        );
        let g: usize = kani::any();
        kani::assume(g < NB_Q4_K);
        assert!((0..=63).contains(&t.scales[0][0][g]), "tile scale range");
        assert!((0..=63).contains(&t.mins[0][0][g]), "tile min range");
    }

    /// Q6_K block unpack: the 6-bit field is the RAW code [0,63] (the
    /// arms debias by BIAS=32), scales are SIGN-EXTENDED int8
    /// [-128,127], single d. No panic for ANY payload.
    #[kani::proof]
    #[kani::unwind(160)]
    fn q6k_unpack_block_no_panic() {
        let mut blk = BlockQ6K {
            d: 0x3C00,
            ql: [0; 128],
            qh: [0; 64],
            scales: [0; 16],
        };
        for i in 0..128 {
            blk.ql[i] = kani::any();
        }
        for i in 0..64 {
            blk.qh[i] = kani::any();
        }
        for i in 0..16 {
            blk.scales[i] = kani::any();
        }
        let mut t: TileSrc0<1, 1, NB_Q6_K> = TileSrc0::zeroed();
        unpack_q6_k(&[blk], 1, 1, &mut t);
        let e: usize = kani::any();
        kani::assume(e < TILE_K);
        assert!((0..=63).contains(&(t.q[0][0][e] as i32)), "raw 6-bit range");
        let g: usize = kani::any();
        kani::assume(g < NB_Q6_K);
        assert!(
            (-128..=127).contains(&t.scales[0][0][g]),
            "sign-extended scale range"
        );
    }
}
