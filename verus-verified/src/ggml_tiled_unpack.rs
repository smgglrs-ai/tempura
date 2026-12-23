//! Verus-verified IQ tiled-unpack index maps -- unbounded
//!
//! IQ-0 (2026-12-10j): generalizes the fixed-dims Kani harnesses in
//! kernels/src/ggml/tiled/unpack.rs to ALL inputs (pure integer/bit
//! arithmetic only -- the f32 folds and the f16 decode are out of Verus
//! class per the wave-1 division of labor and stay in the Kani harnesses
//! + proptest identities):
//!   - `iq4xs_element_source_byte`: the nibble map -- EVERY element e in
//!     [0,256) reads qs byte 16*(e/32) + (e%32)%16 at shift
//!     4*((e%32)/16), in bounds for the 128-byte qs field for ANY e
//!     (the index class where the wave-1 bugs lived);
//!   - `iq4xs_code_biased_no_wrap`: code = kvalues(nibble) + 128 for ANY
//!     nibble, with the CONCRETE kvalues table proven in [-127, 113] --
//!     the biased code NEVER wraps u8 (the tile's no-overflow contract);
//!   - `iq4xs_scale_extraction_bounds`: EVERY 6-bit scale slot decodes to
//!     ls in [0, 63] regardless of the scales_l/scales_h bytes, so the
//!     stored (ls - 32) is in [-32, 31];
//!   - `iq2xxs_index_maps` / `iq2xs_index_maps` / `iq2s_grid_index` /
//!     `iq3xxs_index_maps` / `iq3s_index_maps`: the grid-index, sign-
//!     selector and scale extractions stay in their table ranges for ANY
//!     block bytes;
//!   - `iq3xxs_packed_entry_byte_map`: the e1/e2 pairing -- byte j of the
//!     packed (g_hi << 32 | g_lo) is g_lo byte j for j < 4 and g_hi byte
//!     (j - 4) for j in [4, 8) -- proving the j+0/j+4 element placement
//!     of the upstream `tiled_unpk_sign32` (upstream tiled.cpp:383);
//!   - `iq3s_group_offsets`: the pair-iteration addressing -- qs at
//!     8*(ib32+h), signs at 4*(ib32+h), qh at (ib32+h) -- stays in its
//!     fields' bounds and the write spans partition the 256 row;
//!   - `sign32_code_no_wrap`: 128 -/+ v for ANY grid byte bounded by
//!     Wmax; the CONCRETE table bounds are pinned on the Rust side
//!     (iq2 grids 43, iq3xxs 62, iq3s 15, measured 2026-12-10j) and enter
//!     here as `requires v <= 127` -- the recorded split (a Verus proof
//!     of the table bound would just re-state the Rust table fact);
//!   - `iq4xs_window_span_no_overflow`: the driver addressing
//!     r * row_stride + slab stays inside the rows window for ANY
//!     (n_rows, row_stride) satisfying the checked-span contract (the
//!     multi-block form of the mul_mat_dst_index lemma; generalizes the
//!     Kani window-stride harness);
//!   - `dpbusd_bias_correction` (IQ-2b round 2, 2026-12-22): the VNNI
//!     arm's load-bearing identity for ALL inputs -- dpbusd's biased
//!     dot `sum (w+128)*q` minus `128 * (the two per-16 activation
//!     sums)` equals exactly the debiased dot `sum w*q` the
//!     scalar/AVX2 arms compute directly (distributivity by an
//!     inductive suffix walk; with the standing bounds this makes every
//!     dpbusd dword-lane accumulation exact and the VNNI arm's integer
//!     IDENTICAL to the AVX2 arm's -- the bit-identity claim's
//!     arithmetic core).
//!
//! Block layout constants live in ggml_quants.rs (BOUND to blocks.rs by
//! the drift rows in scripts/run-verus.sh: BLOCK_IQ2XXS/IQ2XS/IQ2S/
//! IQ3XXS/IQ3S/IQ4XS_SIZE).

use vstd::prelude::*;

verus! {

// ============================================================================
// IQ4_XS -- the kvalues table, the nibble map, the biased code
// ============================================================================

// The concrete kvalues_iq4nl table (kernels/src/ggml/iq_tables.rs
// KVALUES_IQ4NL = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25,
// 38, 53, 69, 89, 113]) as a spec function.
spec fn kvalues_iq4nl(i: int) -> int
    decreases if i <= 15 { 15 - i } else { 0 - i },
{
    if i >= 15 { 113 }
    else if i == 14 { 89 }
    else if i == 13 { 69 }
    else if i == 12 { 53 }
    else if i == 11 { 38 }
    else if i == 10 { 25 }
    else if i == 9 { 13 }
    else if i == 8 { 1 }
    else if i == 7 { -10 }
    else if i == 6 { -22 }
    else if i == 5 { -35 }
    else if i == 4 { -49 }
    else if i >= 3 {
        if i == 3 { -65 } else if i == 2 { -83 } else { -104 }
    } else { -127 }
}

// The table range: every entry in [-127, 113].
proof fn kvalues_iq4nl_range(i: int)
    requires 0 <= i <= 15,
    ensures -127 <= kvalues_iq4nl(i) <= 113,
{
    // the spec's if-chain case-splits the symbolic i; every branch is a
    // concrete constant inside the bound
}

/// The nibble source map: element e reads qs byte 16*(e/32) + (e%32)%16
/// at shift 4*((e%32)/16) -- in bounds for EVERY e < 256 over the
/// 128-byte qs field.
proof fn iq4xs_element_source_byte(e: int)
    requires 0 <= e < 256,
    ensures
        ({
            let byte = 16 * (e / 32) + (e % 32) % 16;
            let shift = 4 * ((e % 32) / 16);
            &&& 0 <= byte
            &&& byte < 128
            &&& (shift == 0 || shift == 4)
        }),
{
    let byte = 16 * (e / 32) + (e % 32) % 16;
    assert(e / 32 < 8) by (nonlinear_arith) requires e < 256;
    assert((e % 32) % 16 <= 15) by (nonlinear_arith);
    assert((e % 32) / 16 <= 1) by (nonlinear_arith) requires e % 32 < 32;
}

/// The biased code never wraps u8 for ANY nibble: kvalues in [-127, 113]
/// so code = value + 128 lands in [1, 241]. The unpack's u8 write
/// no-overflow contract, generalized past the Kani byte sampling.
proof fn iq4xs_code_biased_no_wrap(nib: u8)
    ensures
        (nib & 0x0Fu8) < 16u8,
        ({
            let v = kvalues_iq4nl((nib & 0x0Fu8) as int);
            &&& 0 <= v + 128
            &&& v + 128 <= 255
        }),
{
    assert((nib & 0x0Fu8) as int <= 15) by (bit_vector);
    kvalues_iq4nl_range((nib & 0x0Fu8) as int);
}

// ============================================================================
// IQ4_XS -- the 6-bit scales
// ============================================================================

/// Every scale slot's 6-bit ls extracts to [0, 63] for ANY bytes: low
/// nibble from scales_l[s/2] at half s%2, high two bits from scales_h
/// bits [2s, 2s+2) -- so the tile's stored (ls - 32) is in [-32, 31].
proof fn iq4xs_scale_extraction_bounds(s: int, scales_l_byte: u8, scales_h: u16)
    requires 0 <= s < 8,
    ensures
        ({
            let nib = if s % 2 == 0 { scales_l_byte & 0x0Fu8 } else { scales_l_byte >> 4u8 };
            let hi = ((scales_h >> (2 * s) as u16) & 3u16) as u8;
            &&& nib <= 15
            &&& hi <= 3
            &&& (nib as u16) | ((hi as u16) << 4) <= 63
        }),
{
    assert(s % 2 <= 1) by (nonlinear_arith);
    assert(forall |x: u8| (x & 0x0Fu8) <= 15u8) by (bit_vector);
    assert(forall |x: u8| (x >> 4u8) <= 15u8) by (bit_vector);
    assert(2 * s < 16) by (nonlinear_arith) requires s < 8;
    assert(forall |x: u16, h: u16| h < 16u16 ==>
        #[trigger] ((x >> h) & 3u16) <= 3u16) by (bit_vector);
    assert(forall |n: u16, h: u16| n <= 15u16 && h <= 3u16 ==>
        #[trigger] (n | (h << 4u16)) <= 63u16) by (bit_vector);
}

// ============================================================================
// The grid family -- sign32 + index maps
// ============================================================================

/// sign32: the biased code 128 -/+ v never wraps u8 for any grid byte
/// bounded by the format's Wmax (see the module docs for the
/// Rust-side/table-side split of the concrete bound).
proof fn sign32_code_no_wrap(v: u8, neg: bool)
    requires v <= 127,
    ensures
        128 - v as int >= 0,
        (128 + v as int) <= 255,
{
    assert(v as int <= 127);
}

/// IQ2_XXS: the l-th grid-index byte is the l-th LE byte of the first
/// u32 (the memcpy convention: bytes of qs[4*ib] and qs[4*ib+1]) -- in
/// [0, 256); the sign selector (aux32_1 >> 7l) & 127 in [0, 128); the
/// scale 2*(aux32_1 >> 28) + 1 in [1, 31].
proof fn iq2xxs_index_maps(l: int, aux0: u32, aux1: u32)
    requires 0 <= l < 4,
    ensures
        ({
            let sh = (8 * l) as u32;
            let sh7 = (7 * l) as u32;
            let grid_byte = (aux0 >> sh) & 0xFFu32;
            let signs_idx = (aux1 >> sh7) & 127u32;
            let scale = 2 * (aux1 >> 28u32) + 1;
            &&& grid_byte < 256
            &&& signs_idx < 128
            &&& 1 <= scale <= 31
        }),
{
    let sh = (8 * l) as u32;
    let sh7 = (7 * l) as u32;
    assert(8 * l <= 24) by (nonlinear_arith) requires l < 4;
    assert(7 * l <= 21) by (nonlinear_arith) requires l < 4;
    assert(sh <= 24u32);
    assert(sh7 <= 21u32);
    assert(forall |x: u32, s: u32| s <= 24u32 ==>
        #[trigger] ((x >> s) & 0xFFu32) <= 0xFFu32) by (bit_vector);
    assert(forall |x: u32, s: u32| s <= 21u32 ==>
        #[trigger] ((x >> s) & 127u32) <= 127u32) by (bit_vector);
    assert((aux1 >> 28u32) <= 15u32) by (bit_vector);
}

/// IQ2_XS: one u16 carries a 9-bit grid index and a 7-bit sign selector;
/// the nibble scale pair expands odd into [1, 31].
proof fn iq2xs_index_maps(q: u16, sc: u8)
    ensures
        (q & 511u16) < 512u16,
        (q >> 9u16) < 128u16,
        ({
            let ls_lo = 2 * ((sc & 0x0Fu8) as int) + 1;
            let ls_hi = 2 * ((sc >> 4u8) as int) + 1;
            &&& 1 <= ls_lo <= 31
            &&& 1 <= ls_hi <= 31
        }),
{
    assert((q & 511u16) < 512u16) by (bit_vector);
    assert((q >> 9u16) < 128u16) by (bit_vector);
    assert((sc & 0x0Fu8) <= 15u8) by (bit_vector);
    assert((sc >> 4u8) <= 15u8) by (bit_vector);
}

/// IQ2_S: the 10-bit grid index (8-bit qs byte OR the 2-bit qh extension
/// at shift 8-2l) is always < 1024.
proof fn iq2s_grid_index(qs_b: u8, qh: u8, l: int)
    requires 0 <= l < 4,
    ensures
        ({
            let sh = (8 - 2 * l) as u32;
            let ext = ((qh as u32) << sh) & 0x300u32;
            let idx = (qs_b as u32) | ext;
            idx < 1024
        }),
{
    assert(0 <= 8 - 2 * l <= 8) by (nonlinear_arith) requires 0 <= l < 4;
    let sh = (8 - 2 * l) as u32;
    let ext = ((qh as u32) << sh) & 0x300u32;
    let idx = (qs_b as u32) | ext;
    assert(forall |x: u32, s: u32| s <= 8u32 ==>
        #[trigger] ((x << s) & 0x300u32) <= 0x300u32) by (bit_vector);
    assert(qs_b as u32 <= 0xFFu32) by (bit_vector);
    assert(forall |lo: u32, hi: u32| lo <= 0xFFu32 && hi <= 0x300u32 ==>
        #[trigger] (lo | hi) <= 0x3FFu32) by (bit_vector);
}

/// IQ3_XXS: the packed per-group entry g = (g_hi as u64) << 32 | g_lo --
/// byte j of g is g_lo's LE byte j for j < 4 and g_hi's LE byte (j - 4)
/// for j in [4, 8). This is the mapping that places the SECOND grid
/// entry's values at element offsets +4 (the vec_dot e1/e2 pairing and
/// upstream tiled's g[l] = grid[qs[2l+1]] << 32 | grid[qs[2l]]).
proof fn iq3xxs_packed_entry_byte_map(lo: u32, hi: u32, j: int)
    requires 0 <= j < 8,
    ensures
        ({
            let g = ((hi as u64) << 32) | (lo as u64);
            let sh = (8 * j) as u64;
            let b = (g >> sh) & 0xFFu64;
            if j < 4 {
                b == (((lo >> ((8 * j) as u32)) & 0xFFu32) as u64)
            } else {
                b == (((hi >> ((8 * (j - 4)) as u32)) & 0xFFu32) as u64)
            }
        }),
{
    // concrete 8-case split: every shift is a literal, so each branch is a
    // pure bit_vector fact (the y-variables only select the branch)
    if j == 0 {
        assert(((((hi as u64) << 32) | (lo as u64)) >> 0u64) & 0xFFu64
            == (((lo >> 0u32) & 0xFFu32) as u64)) by (bit_vector);
    } else if j == 1 {
        assert(((((hi as u64) << 32) | (lo as u64)) >> 8u64) & 0xFFu64
            == (((lo >> 8u32) & 0xFFu32) as u64)) by (bit_vector);
    } else if j == 2 {
        assert(((((hi as u64) << 32) | (lo as u64)) >> 16u64) & 0xFFu64
            == (((lo >> 16u32) & 0xFFu32) as u64)) by (bit_vector);
    } else if j == 3 {
        assert(((((hi as u64) << 32) | (lo as u64)) >> 24u64) & 0xFFu64
            == (((lo >> 24u32) & 0xFFu32) as u64)) by (bit_vector);
    } else if j == 4 {
        assert(((((hi as u64) << 32) | (lo as u64)) >> 32u64) & 0xFFu64
            == (((hi >> 0u32) & 0xFFu32) as u64)) by (bit_vector);
    } else if j == 5 {
        assert(((((hi as u64) << 32) | (lo as u64)) >> 40u64) & 0xFFu64
            == (((hi >> 8u32) & 0xFFu32) as u64)) by (bit_vector);
    } else if j == 6 {
        assert(((((hi as u64) << 32) | (lo as u64)) >> 48u64) & 0xFFu64
            == (((hi >> 16u32) & 0xFFu32) as u64)) by (bit_vector);
    } else {
        assert(((((hi as u64) << 32) | (lo as u64)) >> 56u64) & 0xFFu64
            == (((hi >> 24u32) & 0xFFu32) as u64)) by (bit_vector);
    }
}

/// IQ3_XXS selectors: sign selector < 128, scale in [1, 31], grid idx
/// bytes < 256 (table size).
proof fn iq3xxs_index_maps(l: int, aux32: u32)
    requires 0 <= l < 4,
    ensures
        ({
            let sh7 = (7 * l) as u32;
            ((aux32 >> sh7) & 127u32) < 128u32
        }),
        1 <= 2 * (aux32 >> 28u32) + 1 <= 31,
{
    let sh7 = (7 * l) as u32;
    assert(7 * l <= 21) by (nonlinear_arith) requires l < 4;
    assert(sh7 <= 21u32);
    assert(forall |x: u32, s: u32| s <= 21u32 ==>
        #[trigger] ((x >> s) & 127u32) <= 127u32) by (bit_vector);
    assert((aux32 >> 28u32) <= 15u32) by (bit_vector);
}

/// IQ3_S: the 9-bit grid indices (qs byte OR one qh bit at shifts 8-2l /
/// 7-2l) stay < 512; the nibble-pair scale 1 + 2*nibble stays in [1, 31].
proof fn iq3s_index_maps(qs_b: u8, qh: u8, sc_byte: u8, half: int, l: int)
    requires 0 <= l < 4,
        half == 0 || half == 1,
    ensures
        ({
            let sh_lo = (8 - 2 * l) as u32;
            let sh_hi = (7 - 2 * l) as u32;
            let idx_lo = (qs_b as u32) | (((qh as u32) << sh_lo) & 256u32);
            let idx_hi = (qs_b as u32) | (((qh as u32) << sh_hi) & 256u32);
            let nib = if half == 0 { sc_byte & 0x0Fu8 } else { sc_byte >> 4u8 };
            &&& idx_lo < 512
            &&& idx_hi < 512
            &&& 1 <= 1 + 2 * (nib as int) <= 31
        }),
{
    assert(0 <= 8 - 2 * l <= 8) by (nonlinear_arith) requires 0 <= l < 4;
    assert(0 <= 7 - 2 * l <= 7) by (nonlinear_arith) requires 0 <= l < 4;
    let sh_lo = (8 - 2 * l) as u32;
    let sh_hi = (7 - 2 * l) as u32;
    if half == 0 {
        assert(sc_byte & 0x0Fu8 <= 15u8) by (bit_vector);
    } else {
        assert(sc_byte >> 4u8 <= 15u8) by (bit_vector);
    }
    assert(qs_b as u32 <= 0xFFu32) by (bit_vector);
    assert(forall |x: u32, s: u32| s <= 8u32 ==>
        #[trigger] ((x << s) & 256u32) <= 256u32) by (bit_vector);
    assert(forall |x: u32, s: u32| s <= 7u32 ==>
        #[trigger] ((x << s) & 256u32) <= 256u32) by (bit_vector);
    assert(forall |lo: u32, hi: u32| lo <= 0xFFu32 && hi <= 0x100u32 ==>
        #[trigger] (lo | hi) <= 0x1FFu32) by (bit_vector);
}

/// IQ3_S group addressing: for the pair iteration ib32 in {0, 2, 4, 6}
/// and half h in [0, 2), every fixed offset -- qs at 8*(ib32+h), signs at
/// 4*(ib32+h), qh at (ib32+h) -- is inside its field (64/32/8 bytes) and
/// the 32-element write span 32*(ib32+h) + [0, 32) partitions the row.
proof fn iq3s_group_offsets(ib32: int, h: int)
    requires ib32 == 0 || ib32 == 2 || ib32 == 4 || ib32 == 6,
        h == 0 || h == 1,
    ensures
        ({
            let g = ib32 + h;
            &&& 8 * g + 8 <= 64
            &&& 4 * g + 4 <= 32
            &&& g < 8
            &&& 32 * g + 32 <= 256
        }),
{
    assert(ib32 + h <= 7) by (nonlinear_arith) requires ib32 <= 6, h <= 1;
    assert(8 * (ib32 + h) + 8 <= 64) by (nonlinear_arith) requires ib32 + h <= 7;
    assert(4 * (ib32 + h) + 4 <= 32) by (nonlinear_arith) requires ib32 + h <= 7;
    assert(32 * (ib32 + h) + 32 <= 256) by (nonlinear_arith) requires ib32 + h <= 7;
}

// ============================================================================
// The driver addressing span (the multi-block tile window)
// ============================================================================

/// For ANY (n_rows, row_stride) satisfying the unpacker's checked-span
/// contract (stride >= slabs >= 1, window covering the last row's
/// slabs), every block access r * row_stride + slab lands inside the
/// window -- no overflow, no undershoot. Generalizes the Kani
/// `iq4xs_window_stride_index_safety` harness (which fixes the 5-block
/// window and 1 <= n_rows <= 3).
proof fn iq4xs_window_span_no_overflow(
    n_rows: int,
    row_stride: int,
    slabs: int,
    r: int,
    slab: int,
)
    requires
        1 <= n_rows,
        1 <= slabs,
        slabs <= row_stride,
        0 <= r < n_rows,
        0 <= slab < slabs,
    ensures
        0 <= r * row_stride + slab,
        r * row_stride + slab <= (n_rows - 1) * row_stride + slabs,
{
    assert(r * row_stride + slab
        <= (n_rows - 1) * row_stride + slabs)
        by (nonlinear_arith)
        requires r < n_rows, 1 <= row_stride, slab < slabs;
}

// ============================================================================
// IQ-1 FLAGSHIP: the integer slab-sum equivalence, for ALL inputs
// ============================================================================
//
// The tiled microtiles (the scalar debiased dot AND the AVX2 sign-trick
// arm) and the scalar vec_dot generic share the same exact integer
// content per 256-K slab: for every subblock (32-element group) g,
//     tile_scale(g) * tile_corr(g)  ==  (generic_ls(g) - 32) * generic_gd(g)
// as exact integers. The chain:
//   - POINTWISE (iq4xs_tile_code_eq_kvalue): the tile's biased code at
//     element e minus 128 equals kvalues(nibble(qs, e)) -- the biased
//     LUT is CONSTRUCTED from KVALUES_IQ4NL (the Rust test
//     tile_iq4xs_biased_lut_matches_kvalues pins the source table), and
//     the nibble map is the shared extraction (IQ-0's
//     iq4xs_element_source_byte proved the map's bounds; here it is at
//     value level).
//   - GROUP (iq4xs_group_dot_equal_generic): the tile's 32-element
//     debiased dot equals the generic's 16+16 kvalue dot by sum
//     congruence (a joint walk over the shared products).
//   - SCALE (iq4xs_scale_equal_generic): the generic vec_dot's
//     h-evolution (h >>= 4 per PAIR of groups, ls bit-packing via
//     (h<<4)&0x30 / (h<<2)&0x30) selects exactly bits [2s, 2s+2) of
//     scales_h -- the closed form the tile's unpacker uses. Proved by an
//     8-way literal case split (symbolic shifts are outside bit_vector --
//     the banked authoring lesson).
//   - SLAB (iq4xs_slab_sums_equal_generic): chaining the two, per-block
//     sums are equal for ALL inputs, with the NO-OVERFLOW bounds
//     (|q8| <= 127 by type, |kvalues| <= 127, |scales| <= 32 ->
//     |slab sum| <= 8 * 32 * 32 * 127 * 127 = 132_128_768 < i32::MAX)
//     that make every arm's i32 accumulation EXACT, not wrapped.

spec fn iq4xs_tile_term(qs: Seq<u8>, q8: Seq<i8>, g: int, e: int) -> int
    recommends qs.len() == 128, q8.len() == 256, 0 <= g < 8, 0 <= e < 32,
{
    (iq4xs_tile_code(qs, 32 * g + e) as int - 128) * q8[32 * g + e] as int
}

/// The tile's corr over group g from element e (suffix sum): the scalar
/// microtile's inner loop value.
spec fn iq4xs_tile_group_sum(qs: Seq<u8>, q8: Seq<i8>, g: int, e: int) -> int
    recommends qs.len() == 128, q8.len() == 256, 0 <= g < 8, 0 <= e <= 32,
    decreases 32 - e,
{
    if e >= 32 { 0 } else {
        iq4xs_tile_term(qs, q8, g, e) + iq4xs_tile_group_sum(qs, q8, g, e + 1)
    }
}

/// The generic's low-nibble half (sumi1): 16 products
/// q8[32g+j] * kvalues(qs[16g+j] & 0xF), suffix from j.
spec fn iq4xs_gdot_lo_sum(qs: Seq<u8>, q8: Seq<i8>, g: int, j: int) -> int
    recommends qs.len() == 128, q8.len() == 256, 0 <= g < 8, 0 <= j <= 16,
    decreases 16 - j,
{
    if j >= 16 { 0 } else {
        q8[32 * g + j] as int * kvalues_iq4nl((qs[16 * g + j] & 0x0F) as int)
            + iq4xs_gdot_lo_sum(qs, q8, g, j + 1)
    }
}

/// The generic's high-nibble half (sumi2): 16 products
/// q8[32g+16+j] * kvalues(qs[16g+j] >> 4), suffix from j.
spec fn iq4xs_gdot_hi_sum(qs: Seq<u8>, q8: Seq<i8>, g: int, j: int) -> int
    recommends qs.len() == 128, q8.len() == 256, 0 <= g < 8, 0 <= j <= 16,
    decreases 16 - j,
{
    if j >= 16 { 0 } else {
        q8[32 * g + 16 + j] as int * kvalues_iq4nl((qs[16 * g + j] >> 4) as int)
            + iq4xs_gdot_hi_sum(qs, q8, g, j + 1)
    }
}

/// Prefix sums (increasing recursion) for the joint walk.
spec fn imin(a: int, b: int) -> int
{
    if a <= b { a } else { b }
}

spec fn imax(a: int, b: int) -> int
{
    if a >= b { a } else { b }
}

spec fn iq4xs_tile_prefix(qs: Seq<u8>, q8: Seq<i8>, g: int, e: int) -> int
    recommends qs.len() == 128, q8.len() == 256, 0 <= g < 8, 0 <= e <= 32,
    decreases e,
{
    if e <= 0 { 0 } else {
        iq4xs_tile_prefix(qs, q8, g, e - 1) + iq4xs_tile_term(qs, q8, g, e - 1)
    }
}

spec fn iq4xs_lo_prefix(qs: Seq<u8>, q8: Seq<i8>, g: int, j: int) -> int
    recommends 0 <= j <= 16,
    decreases j,
{
    if j <= 0 { 0 } else {
        iq4xs_lo_prefix(qs, q8, g, j - 1)
            + q8[32 * g + j - 1] as int * kvalues_iq4nl((qs[16 * g + (j - 1)] & 0x0F) as int)
    }
}

spec fn iq4xs_hi_prefix(qs: Seq<u8>, q8: Seq<i8>, g: int, j: int) -> int
    recommends 0 <= j <= 16,
    decreases j,
{
    if j <= 0 { 0 } else {
        iq4xs_hi_prefix(qs, q8, g, j - 1)
            + q8[32 * g + 16 + (j - 1)] as int * kvalues_iq4nl((qs[16 * g + (j - 1)] >> 4) as int)
    }
}

spec fn iq4xs_generic_group_dot(qs: Seq<u8>, q8: Seq<i8>, g: int) -> int
    recommends qs.len() == 128, q8.len() == 256, 0 <= g < 8,
{
    iq4xs_gdot_lo_sum(qs, q8, g, 0) + iq4xs_gdot_hi_sum(qs, q8, g, 0)
}

// -- the pointwise code identity ------------------------------------------------

/// The tile's biased code at element e (the unpack's LUT write; the LUT
/// is kvalues + 128 by construction).
spec fn iq4xs_tile_code(qs: Seq<u8>, e: int) -> u8
    recommends qs.len() == 128, 0 <= e < 256,
    decreases if 0 <= e < 256 { 256 - e } else { 0 },
{
    if e < 0 || e >= 256 { 0 }
    else if (e % 32) < 16 {
        biased_code(qs[16 * (e / 32) + (e % 32)] & 0x0F)
    } else {
        biased_code(qs[16 * (e / 32) + (e % 32) - 16] >> 4)
    }
}

spec fn biased_code(nib: u8) -> u8
{
    (kvalues_iq4nl((nib & 0x0F) as int) + 128) as u8
}

proof fn biased_code_eq_kvalue_bytes(nib: u8)
    ensures
        0 <= kvalues_iq4nl((nib & 0x0F) as int) + 128,
        kvalues_iq4nl((nib & 0x0F) as int) + 128 <= 255,
        (biased_code(nib) as int)
            == kvalues_iq4nl((nib & 0x0F) as int) + 128,
{
    assert((nib & 0x0F) <= 15u8) by (bit_vector);
    kvalues_iq4nl_range((nib & 0x0F) as int);
    assert((biased_code(nib) as int) == (kvalues_iq4nl((nib & 0x0F) as int) + 128) as u8 as int);
    assert((kvalues_iq4nl((nib & 0x0F) as int) + 128) as u8 as int
        == kvalues_iq4nl((nib & 0x0F) as int) + 128);
}

/// The masked-byte form of the pointwise identity (the arg is the RAW
/// source byte; avoids the tactic hazards of Seq-index expressions and
/// the biased LUT's double mask -- the idempotence is proven here).
proof fn biased_code_of_masked_byte(b: u8)
    ensures
        (biased_code(b & 0x0Fu8) as int - 128)
            == kvalues_iq4nl((b & 0x0Fu8) as int),
{
    assert(((b & 0x0Fu8) & 0x0Fu8) == (b & 0x0Fu8)) by (bit_vector);
    biased_code_eq_kvalue_bytes(b & 0x0Fu8);
}

proof fn biased_code_of_high_nibble(b: u8)
    ensures
        (biased_code(b >> 4u8) as int - 128)
            == kvalues_iq4nl((b >> 4u8) as int),
{
    assert(((b >> 4u8) & 0x0Fu8) == (b >> 4u8)) by (bit_vector);
    biased_code_eq_kvalue_bytes(b >> 4u8);
}

/// POINTWISE, low half: for group g element j < 16, the tile's biased
/// code minus 128 equals the generic's kvalue of qs[16g+j]'s low nibble.
proof fn iq4xs_tile_code_eq_kvalue_lo(qs: Seq<u8>, g: int, j: int)
    requires qs.len() == 128, 0 <= g < 8, 0 <= j < 16,
    ensures
        (iq4xs_tile_code(qs, 32 * g + j) as int - 128)
            == kvalues_iq4nl((qs[16 * g + j] & 0x0Fu8) as int),
{
    assert(32 * g <= 32 * g + j) by (nonlinear_arith) requires 0 <= g, 0 <= j;
    assert(32 * g + j < 32 * (g + 1)) by (nonlinear_arith)
        requires 0 <= g < 8, 0 <= j < 16;
    assert((32 * g + j) % 32 == j) by (nonlinear_arith)
        requires 32 * g <= 32 * g + j, 32 * g + j < 32 * g + 32, 0 <= j < 16;
    assert((32 * g + j) / 32 == g) by (nonlinear_arith)
        requires 32 * g <= 32 * g + j, 32 * g + j < 32 * g + 32, 0 <= g;
    assert((32 * g + j) % 32 % 16 == j) by (nonlinear_arith) requires 0 <= j < 16;
    assert(32 * g + j < 256) by (nonlinear_arith) requires 0 <= g < 8, j < 16;
    assert(16 * g + j < 128) by (nonlinear_arith) requires 0 <= g < 8, j < 16;
    assert(iq4xs_tile_code(qs, 32 * g + j) == biased_code(qs[16 * g + j] & 0x0Fu8));
    biased_code_of_masked_byte(qs[16 * g + j]);
}

/// POINTWISE, high half: for group g element 16+j, the tile's biased
/// code minus 128 equals the generic's kvalue of qs[16g+j]'s high
/// nibble.
proof fn iq4xs_tile_code_eq_kvalue_hi(qs: Seq<u8>, g: int, j: int)
    requires qs.len() == 128, 0 <= g < 8, 0 <= j < 16,
    ensures
        (iq4xs_tile_code(qs, 32 * g + 16 + j) as int - 128)
            == kvalues_iq4nl((qs[16 * g + j] >> 4u8) as int),
{
    assert(32 * g + 16 <= 32 * g + 16 + j) by (nonlinear_arith) requires 0 <= g, 0 <= j;
    assert(32 * g + 16 + j < 32 * (g + 1)) by (nonlinear_arith)
        requires 0 <= g < 8, j < 16;
    assert((32 * g + 16 + j) % 32 == 16 + j) by (nonlinear_arith)
        requires 32 * g + 16 <= 32 * g + 16 + j, 32 * g + 16 + j < 32 * g + 32, 0 <= j < 16;
    assert((32 * g + 16 + j) / 32 == g) by (nonlinear_arith)
        requires 32 * g <= 32 * g + 16 + j, 32 * g + 16 + j < 32 * g + 32, 0 <= g;
    assert((32 * g + 16 + j) % 32 % 16 == j) by (nonlinear_arith) requires 0 <= j < 16;
    assert(32 * g + 16 + j < 256) by (nonlinear_arith) requires 0 <= g < 8, j < 16;
    assert(16 * g + j < 128) by (nonlinear_arith) requires 0 <= g < 8, j < 16;
    assert(iq4xs_tile_code(qs, 32 * g + 16 + j)
        == biased_code(qs[16 * g + j] >> 4u8));
    biased_code_of_high_nibble(qs[16 * g + j]);
}

// -- the group-dot equality -----------------------------------------------------

/// Telescoping: prefix(e) + suffix(e) == suffix(0) (prefix ascends by
/// term e-1, the suffix descends from e -- the joint induction below is
/// one step each).
proof fn tile_prefix_suffix_telescope(qs: Seq<u8>, q8: Seq<i8>, g: int, e: int)
    requires qs.len() == 128, q8.len() == 256, 0 <= g < 8, 0 <= e <= 32,
    ensures
        iq4xs_tile_prefix(qs, q8, g, e) + iq4xs_tile_group_sum(qs, q8, g, e)
            == iq4xs_tile_group_sum(qs, q8, g, 0),
    decreases e,
{
    if e > 0 {
        tile_prefix_suffix_telescope(qs, q8, g, e - 1);
    }
}

proof fn lo_prefix_suffix_telescope(qs: Seq<u8>, q8: Seq<i8>, g: int, j: int)
    requires qs.len() == 128, q8.len() == 256, 0 <= g < 8, 0 <= j <= 16,
    ensures
        iq4xs_lo_prefix(qs, q8, g, j) + iq4xs_gdot_lo_sum(qs, q8, g, j)
            == iq4xs_gdot_lo_sum(qs, q8, g, 0),
    decreases j,
{
    if j > 0 {
        lo_prefix_suffix_telescope(qs, q8, g, j - 1);
    }
}

proof fn hi_prefix_suffix_telescope(qs: Seq<u8>, q8: Seq<i8>, g: int, j: int)
    requires qs.len() == 128, q8.len() == 256, 0 <= g < 8, 0 <= j <= 16,
    ensures
        iq4xs_hi_prefix(qs, q8, g, j) + iq4xs_gdot_hi_sum(qs, q8, g, j)
            == iq4xs_gdot_hi_sum(qs, q8, g, 0),
    decreases j,
{
    if j > 0 {
        hi_prefix_suffix_telescope(qs, q8, g, j - 1);
    }
}

/// Equality of the group dots for ALL inputs (the shared exact integer,
/// per group). The joint walk ties the tile's 32-element prefix to the
/// generic's 16+16 prefixes; the telescopes tie prefixes to the
/// suffix-sum specs both sides' public forms use.
proof fn iq4xs_group_dot_equal_generic(qs: Seq<u8>, q8: Seq<i8>, g: int)
    requires qs.len() == 128, q8.len() == 256, 0 <= g < 8,
    ensures
        iq4xs_tile_group_sum(qs, q8, g, 0) == iq4xs_generic_group_dot(qs, q8, g),
{
    tile_prefix_suffix_telescope(qs, q8, g, 32);
    assert(iq4xs_tile_group_sum(qs, q8, g, 32) == 0);
    assert(iq4xs_tile_prefix(qs, q8, g, 32) == iq4xs_tile_group_sum(qs, q8, g, 0));
    lo_prefix_suffix_telescope(qs, q8, g, 16);
    assert(iq4xs_gdot_lo_sum(qs, q8, g, 16) == 0);
    assert(iq4xs_lo_prefix(qs, q8, g, 16) == iq4xs_gdot_lo_sum(qs, q8, g, 0));
    hi_prefix_suffix_telescope(qs, q8, g, 16);
    assert(iq4xs_gdot_hi_sum(qs, q8, g, 16) == 0);
    assert(iq4xs_hi_prefix(qs, q8, g, 16) == iq4xs_gdot_hi_sum(qs, q8, g, 0));
    assert(iq4xs_tile_prefix(qs, q8, g, 0) == 0);
    assert(iq4xs_lo_prefix(qs, q8, g, 0) == 0);
    assert(iq4xs_hi_prefix(qs, q8, g, 0) == 0);
    assert(imin(0, 16) == 0);
    assert(imax(0 - 16, 0) == 0);
    joint_walk(qs, q8, g, 0);
}

/// Invariant at e (0 <= e <= 32):
///   tile_prefix(e) == lo_prefix(min(e,16)) + hi_prefix(max(0, e-16))
/// Base e=0: all zero. Step: the tile's element e equals the generic's
/// element (e mod 16) of its respective half.
proof fn joint_walk(qs: Seq<u8>, q8: Seq<i8>, g: int, e: int)
    requires
        qs.len() == 128, q8.len() == 256, 0 <= g < 8, 0 <= e <= 32,
        iq4xs_tile_prefix(qs, q8, g, e)
            == iq4xs_lo_prefix(qs, q8, g, imin(e, 16))
                + iq4xs_hi_prefix(qs, q8, g, imax(e - 16, 0)),
    ensures
        iq4xs_tile_prefix(qs, q8, g, 32)
            == iq4xs_lo_prefix(qs, q8, g, 16) + iq4xs_hi_prefix(qs, q8, g, 16),
    decreases 32 - e,
{
    if e < 16 {
        // element e = the generic's lo term j=e
        let byte = 16 * g + e;
        assert(32 * g + e < 256) by (nonlinear_arith) requires 0 <= g < 8, 0 <= e < 16;
        iq4xs_tile_code_eq_kvalue_lo(qs, g, e);
        assert((iq4xs_tile_code(qs, 32 * g + e) as int - 128)
            == kvalues_iq4nl((qs[byte] & 0x0F) as int));
        assert(iq4xs_tile_term(qs, q8, g, e)
            == (iq4xs_tile_code(qs, 32 * g + e) as int - 128)
                * (q8[32 * g + e] as int));
        assert(iq4xs_tile_term(qs, q8, g, e)
            == q8[32 * g + e] as int * kvalues_iq4nl((qs[byte] & 0x0F) as int));
        assert(iq4xs_lo_prefix(qs, q8, g, e + 1)
            == iq4xs_lo_prefix(qs, q8, g, e)
                + q8[32 * g + e] as int * kvalues_iq4nl((qs[byte] & 0x0F) as int));
        assert(imin(e + 1, 16) == e + 1);
        assert(imax(e + 1 - 16, 0) == 0);
        joint_walk(qs, q8, g, e + 1);
    } else if e < 32 {
        // element e = the generic's hi term j=e-16
        let j = e - 16;
        let byte = 16 * g + j;
        assert(32 * g + e < 256) by (nonlinear_arith) requires 0 <= g < 8, 16 <= e < 32;
        // IQ-3 note: the explicit index equalities below pin the term
        // unfold's argument equality (e == 16 + j) that the automation
        // carried implicitly before the dpbusd NS=1 additions shifted the
        // file's global trigger selection -- the banked authoring lesson
        // (make the index chain local, don't lean on global automation).
        assert(e == 16 + j);
        assert(32 * g + e == 32 * g + 16 + j);
        iq4xs_tile_code_eq_kvalue_hi(qs, g, j);
        assert((iq4xs_tile_code(qs, 32 * g + 16 + j) as int - 128)
            == kvalues_iq4nl((qs[byte] >> 4) as int));
        assert(iq4xs_tile_term(qs, q8, g, e)
            == (iq4xs_tile_code(qs, 32 * g + 16 + j) as int - 128)
                * (q8[32 * g + 16 + j] as int));
        assert(iq4xs_tile_term(qs, q8, g, e)
            == q8[32 * g + 16 + j] as int * kvalues_iq4nl((qs[byte] >> 4) as int));
        assert(iq4xs_hi_prefix(qs, q8, g, j + 1)
            == iq4xs_hi_prefix(qs, q8, g, j)
                + q8[32 * g + 16 + j] as int * kvalues_iq4nl((qs[byte] >> 4) as int));
        assert(imin(e + 1, 16) == 16);
        assert(imax(e + 1 - 16, 0) == j + 1);
        joint_walk(qs, q8, g, e + 1);
    }
    // e == 32: the invariant IS the claim (imin/imax collapse)
    assert(imin(32, 16) == 16);
    assert(imax(32 - 16, 0) == 16);
}

// -- the scale equality ---------------------------------------------------------

/// The tile's stored scale for slot s (the closed form BOTH our unpacker
/// and dequantize_row_iq4_xs use): nibble from scales_l, two bits from
/// scales_h at [2s, 2s+2), minus 32.
spec fn iq4xs_tile_scale(s: int, slb: u8, sh: u16) -> int
    recommends 0 <= s < 8,
{
    let nib = (slb >> ((4 * (s % 2)) as u8)) & 0x0F;
    let hi = ((sh >> ((2 * s) as u16)) & 3u16) as u8;
    ((nib | (hi << 4)) as int) - 32
}

/// The generic vec_dot's ls before the -32 (the h-evolution closed
/// form): iteration k = s/2 holds h = scales_h >> 4k; ls1 (s even) packs
/// (h << 4) & 0x30, ls2 (s odd) packs (h << 2) & 0x30.
spec fn iq4xs_generic_ls(s: int, slb: u8, sh: u16) -> int
    recommends 0 <= s < 8,
{
    let h = sh >> ((4 * (s / 2)) as u16);
    if s % 2 == 0 {
        ((slb & 0x0Fu8) | (((h << 4u16) & 0x30u16) as u8)) as int
    } else {
        ((slb >> 4u8) | (((h << 2u16) & 0x30u16) as u8)) as int
    }
}

/// SCALE equality for ALL bytes: the two extractions agree on every slot
/// -- the h-evolution selects exactly bits [2s, 2s+2). Eight literal
/// cases (no symbolic shifts -- the banked bit_vector lesson).
proof fn iq4xs_scale_equal_generic(s: int, slb: u8, sh: u16)
    requires 0 <= s < 8,
    ensures
        iq4xs_tile_scale(s, slb, sh) == iq4xs_generic_ls(s, slb, sh) - 32,
{
    if s == 0 {
        assert(2 * s == 0) by (nonlinear_arith) requires s == 0;
        assert(4 * (s / 2) == 0) by (nonlinear_arith) requires s == 0;
        assert(((sh >> 0u16) << 4u16) & 0x30u16 == ((sh >> 0u16) & 3u16) << 4u16) by (bit_vector);
        assert((((sh >> 0u16) << 4u16) & 0x30u16) as u8 == (((sh >> 0u16) & 3u16) as u8) << 4) by (bit_vector);
        assert((slb >> 0u8) == slb) by (bit_vector);
        assert((slb & 0x0Fu8) == (slb & 0x0Fu8));
    } else if s == 1 {
        assert(2 * s == 2) by (nonlinear_arith) requires s == 1;
        assert(4 * (s / 2) == 0) by (nonlinear_arith) requires s == 1;
        assert(((sh >> 0u16) << 2u16) & 0x30u16 == ((sh >> 2u16) & 3u16) << 4u16) by (bit_vector);
        assert((((sh >> 0u16) << 2u16) & 0x30u16) as u8 == (((sh >> 2u16) & 3u16) as u8) << 4) by (bit_vector);
        assert(((slb >> 4u8) & 0x0Fu8) == (slb >> 4u8)) by (bit_vector);
    } else if s == 2 {
        assert(2 * s == 4) by (nonlinear_arith) requires s == 2;
        assert(4 * (s / 2) == 4) by (nonlinear_arith) requires s == 2;
        assert(((sh >> 4u16) << 4u16) & 0x30u16 == ((sh >> 4u16) & 3u16) << 4u16) by (bit_vector);
        assert((((sh >> 4u16) << 4u16) & 0x30u16) as u8 == (((sh >> 4u16) & 3u16) as u8) << 4) by (bit_vector);
        assert((slb >> 0u8) == slb) by (bit_vector);
    } else if s == 3 {
        assert(2 * s == 6) by (nonlinear_arith) requires s == 3;
        assert(4 * (s / 2) == 4) by (nonlinear_arith) requires s == 3;
        assert(((sh >> 4u16) << 2u16) & 0x30u16 == ((sh >> 6u16) & 3u16) << 4u16) by (bit_vector);
        assert((((sh >> 4u16) << 2u16) & 0x30u16) as u8 == (((sh >> 6u16) & 3u16) as u8) << 4) by (bit_vector);
        assert(((slb >> 4u8) & 0x0Fu8) == (slb >> 4u8)) by (bit_vector);
    } else if s == 4 {
        assert(2 * s == 8) by (nonlinear_arith) requires s == 4;
        assert(4 * (s / 2) == 8) by (nonlinear_arith) requires s == 4;
        assert(((sh >> 8u16) << 4u16) & 0x30u16 == ((sh >> 8u16) & 3u16) << 4u16) by (bit_vector);
        assert((((sh >> 8u16) << 4u16) & 0x30u16) as u8 == (((sh >> 8u16) & 3u16) as u8) << 4) by (bit_vector);
        assert((slb >> 0u8) == slb) by (bit_vector);
    } else if s == 5 {
        assert(2 * s == 10) by (nonlinear_arith) requires s == 5;
        assert(4 * (s / 2) == 8) by (nonlinear_arith) requires s == 5;
        assert(((sh >> 8u16) << 2u16) & 0x30u16 == ((sh >> 10u16) & 3u16) << 4u16) by (bit_vector);
        assert((((sh >> 8u16) << 2u16) & 0x30u16) as u8 == (((sh >> 10u16) & 3u16) as u8) << 4) by (bit_vector);
        assert(((slb >> 4u8) & 0x0Fu8) == (slb >> 4u8)) by (bit_vector);
    } else if s == 6 {
        assert(2 * s == 12) by (nonlinear_arith) requires s == 6;
        assert(4 * (s / 2) == 12) by (nonlinear_arith) requires s == 6;
        assert(((sh >> 12u16) << 4u16) & 0x30u16 == ((sh >> 12u16) & 3u16) << 4u16) by (bit_vector);
        assert((((sh >> 12u16) << 4u16) & 0x30u16) as u8 == (((sh >> 12u16) & 3u16) as u8) << 4) by (bit_vector);
        assert((slb >> 0u8) == slb) by (bit_vector);
    } else {
        assert(s == 7);
        assert(2 * s == 14) by (nonlinear_arith) requires s == 7;
        assert(4 * (s / 2) == 12) by (nonlinear_arith) requires s == 7;
        assert(((sh >> 12u16) << 2u16) & 0x30u16 == ((sh >> 14u16) & 3u16) << 4u16) by (bit_vector);
        assert((((sh >> 12u16) << 2u16) & 0x30u16) as u8 == (((sh >> 14u16) & 3u16) as u8) << 4) by (bit_vector);
        assert(((slb >> 4u8) & 0x0Fu8) == (slb >> 4u8)) by (bit_vector);
    }
}

// -- bounds + the full slab-sum equivalence --------------------------------------

/// kvalues range facts on the two nibble forms (param-based so the
/// bit_vector tactic never sees a Seq index -- the recorded hazard).
proof fn kv_masked_bound(b: u8)
    ensures
        -127 <= kvalues_iq4nl((b & 0x0F) as int) <= 113,
{
    assert((b & 0x0F) <= 15u8) by (bit_vector);
    kvalues_iq4nl_range((b & 0x0F) as int);
}

proof fn kv_high_nibble_bound(b: u8)
    ensures
        -127 <= kvalues_iq4nl((b >> 4) as int) <= 113,
{
    assert((b >> 4) <= 15u8) by (bit_vector);
    kvalues_iq4nl_range((b >> 4) as int);
}

/// Per-group bound for ALL inputs: the exact 32-element debiased dot is
/// within +-(32 * 127 * 128) (|kvalue| <= 127; q8 is FULL i8, so |q8|
/// <= 128 -- the all-inputs bound, not the quantizer's 127).
proof fn iq4xs_group_dot_bound(qs: Seq<u8>, q8: Seq<i8>, g: int)
    requires qs.len() == 128, q8.len() == 256, 0 <= g < 8,
    ensures
        -520_192 <= iq4xs_tile_group_sum(qs, q8, g, 0) <= 520_192,
{
    group_bound_walk(qs, q8, g, 0);
    assert(32 * 16256 == 520_192) by (nonlinear_arith);
}

proof fn group_bound_walk(qs: Seq<u8>, q8: Seq<i8>, g: int, e: int)
    requires qs.len() == 128, q8.len() == 256, 0 <= g < 8, 0 <= e <= 32,
    ensures
        -((32 - e) * 16256) <= iq4xs_tile_group_sum(qs, q8, g, e),
        iq4xs_tile_group_sum(qs, q8, g, e) <= (32 - e) * 16256,
    decreases 32 - e,
{
    if e < 32 {
        group_bound_walk(qs, q8, g, e + 1);
        // the term: |code - 128| <= 127 for the element (the biased LUT
        // value is a kvalues entry), |q8| <= 128 (full i8 range)
        if e < 16 {
            iq4xs_tile_code_eq_kvalue_lo(qs, g, e);
            kv_masked_bound(qs[16 * g + e]);
        } else {
            iq4xs_tile_code_eq_kvalue_hi(qs, g, e - 16);
            kv_high_nibble_bound(qs[16 * g + (e - 16)]);
        }
        assert(-127 <= iq4xs_tile_code(qs, 32 * g + e) as int - 128 <= 127);
        assert(-(127 * 128) <= iq4xs_tile_term(qs, q8, g, e) <= 127 * 128)
            by (nonlinear_arith)
            requires -127 <= iq4xs_tile_code(qs, 32 * g + e) as int - 128 <= 127,
                -128 <= q8[32 * g + e] as int <= 127;
        assert(-((31 - e) * 16256) <= iq4xs_tile_group_sum(qs, q8, g, e + 1)
            <= (31 - e) * 16256);
        assert(-((32 - e) * 16256)
            <= iq4xs_tile_group_sum(qs, q8, g, e + 1) + iq4xs_tile_term(qs, q8, g, e)
            <= (32 - e) * 16256)
            by (nonlinear_arith)
            requires -(127 * 128) <= iq4xs_tile_term(qs, q8, g, e) <= 127 * 128,
                -((31 - e) * 16256) <= iq4xs_tile_group_sum(qs, q8, g, e + 1)
                <= (31 - e) * 16256;
    }
}

/// The packed 6-bit scale byte bound (param-based: the bit_vector
/// tactic must never see the symbolic shifts inside the caller).
proof fn packed_scale_byte_bound(nib: u8, hi: u8)
    requires nib <= 15u8, hi <= 3u8,
    ensures
        (nib | (hi << 4u8)) as int <= 63,
{
    assert((hi << 4u8) <= 48u8) by (bit_vector)
        requires hi <= 3u8;
    assert((nib | (hi << 4u8)) == (nib + (hi << 4u8))) by (bit_vector)
        requires nib <= 15u8, hi <= 3u8;
    assert((nib + (hi << 4u8)) <= 63u8) by (nonlinear_arith)
        requires nib <= 15u8, (hi << 4u8) <= 48u8;
    assert((nib | (hi << 4u8)) as int <= 63);
}

/// The tile scale magnitude for ALL bytes: |ls - 32| <= 32.
proof fn iq4xs_tile_scale_bound(s: int, slb: u8, sh: u16)
    requires 0 <= s < 8,
    ensures
        -32 <= iq4xs_tile_scale(s, slb, sh) <= 31,
{
    assert(forall |x: u8| (x & 0x0Fu8) <= 15u8) by (bit_vector);
    assert(forall |x: u16| (x & 3u16) <= 3u16) by (bit_vector);
    assert(((slb >> ((4 * (s % 2)) as u8)) & 0x0Fu8) <= 15u8);
    assert((((sh >> ((2 * s) as u16)) & 3u16) as u8) <= 3u8);
    packed_scale_byte_bound(
        ((slb >> ((4 * (s % 2)) as u8)) & 0x0Fu8),
        (((sh >> ((2 * s) as u16)) & 3u16) as u8),
    );
}

/// The tile's per-slab folded integer suffix (what both microtiles
/// accumulate, exactly, before any f32 conversion).
spec fn iq4xs_tile_slab_sum(
    qs: Seq<u8>,
    sl4: Seq<u8>,
    sh: u16,
    q8: Seq<i8>,
    g: int,
) -> int
    recommends qs.len() == 128, sl4.len() == 4, q8.len() == 256, 0 <= g <= 8,
    decreases 8 - g,
{
    if g >= 8 { 0 } else {
        iq4xs_tile_scale(g, sl4[g / 2], sh)
            * iq4xs_tile_group_sum(qs, q8, g, 0)
            + iq4xs_tile_slab_sum(qs, sl4, sh, q8, g + 1)
    }
}

/// The generic's per-slab folded integer suffix (its per-group
/// ((d4d8*ls)*gd) terms carry ls-32 times the same exact group dot).
spec fn iq4xs_generic_slab_sum(
    qs: Seq<u8>,
    sl4: Seq<u8>,
    sh: u16,
    q8: Seq<i8>,
    g: int,
) -> int
    recommends qs.len() == 128, sl4.len() == 4, q8.len() == 256, 0 <= g <= 8,
    decreases 8 - g,
{
    if g >= 8 { 0 } else {
        (iq4xs_generic_ls(g, sl4[g / 2], sh) - 32)
            * iq4xs_generic_group_dot(qs, q8, g)
            + iq4xs_generic_slab_sum(qs, sl4, sh, q8, g + 1)
    }
}

/// THE FLAGSHIP: for ALL inputs (any block bytes, any q8 bytes), the
/// tiled microtile's per-slab integer content equals the scalar
/// vec_dot generic's -- per group, scale * corr == (ls - 32) * gd, all
/// exact -- and both fit i32 with huge margin, so every arm's
/// accumulation is EXACT for all inputs.
proof fn iq4xs_slab_sums_equal_generic(
    qs: Seq<u8>,
    sl4: Seq<u8>,
    sh: u16,
    q8: Seq<i8>,
)
    requires qs.len() == 128, sl4.len() == 4, q8.len() == 256,
    ensures
        (forall |g: int| 0 <= g < 8 ==>
            #[trigger] iq4xs_tile_scale(g, sl4[g / 2], sh)
                * iq4xs_tile_group_sum(qs, q8, g, 0)
            == (iq4xs_generic_ls(g, sl4[g / 2], sh) - 32)
                * iq4xs_generic_group_dot(qs, q8, g)),
        iq4xs_tile_slab_sum(qs, sl4, sh, q8, 0)
            == iq4xs_generic_slab_sum(qs, sl4, sh, q8, 0),
{
    assert forall |g: int| 0 <= g < 8 implies
        iq4xs_tile_scale(g, sl4[g / 2], sh)
            * iq4xs_tile_group_sum(qs, q8, g, 0)
        == (iq4xs_generic_ls(g, sl4[g / 2], sh) - 32)
            * iq4xs_generic_group_dot(qs, q8, g) by {
        iq4xs_scale_equal_generic(g, sl4[g / 2], sh);
        iq4xs_group_dot_equal_generic(qs, q8, g);
    };
    slab_walk(qs, sl4, sh, q8, 0);
}

proof fn slab_walk(qs: Seq<u8>, sl4: Seq<u8>, sh: u16, q8: Seq<i8>, g: int)
    requires
        qs.len() == 128, sl4.len() == 4, q8.len() == 256, 0 <= g <= 8,
        (forall |h: int| g <= h < 8 ==>
            #[trigger] iq4xs_tile_scale(h, sl4[h / 2], sh)
                * iq4xs_tile_group_sum(qs, q8, h, 0)
            == (iq4xs_generic_ls(h, sl4[h / 2], sh) - 32)
                * iq4xs_generic_group_dot(qs, q8, h)),
    ensures
        iq4xs_tile_slab_sum(qs, sl4, sh, q8, g)
            == iq4xs_generic_slab_sum(qs, sl4, sh, q8, g),
    decreases 8 - g,
{
    if g < 8 {
        slab_walk(qs, sl4, sh, q8, g + 1);
    }
}

spec fn iq4xs_group_fold_bounded(
    qs: Seq<u8>,
    sl4: Seq<u8>,
    sh: u16,
    q8: Seq<i8>,
    g: int,
) -> bool
    recommends qs.len() == 128, sl4.len() == 4, q8.len() == 256, 0 <= g < 8,
{
    -16_646_144 <= iq4xs_group_fold(qs, sl4, sh, q8, g)
    && iq4xs_group_fold(qs, sl4, sh, q8, g) <= 16_646_144
}

/// The per-group folded integer (the microtiles' per-subblock content).
spec fn iq4xs_group_fold(
    qs: Seq<u8>,
    sl4: Seq<u8>,
    sh: u16,
    q8: Seq<i8>,
    g: int,
) -> int
    recommends qs.len() == 128, sl4.len() == 4, q8.len() == 256, 0 <= g < 8,
{
    iq4xs_tile_scale(g, sl4[g / 2], sh)
        * iq4xs_tile_group_sum(qs, q8, g, 0)
}

/// The no-overflow leg: the slab sum's magnitude for ALL inputs is
/// <= 8 groups * |scale| <= 32 * |group dot| <= 520_192 = 16_646_144 per
/// group, 133_169_152 per slab -- comfortably inside i32, so every
/// arm's i32 accumulation is EXACT (not wrapped) for all inputs (q8
/// covers the FULL i8 range; the honest all-inputs bound).
proof fn iq4xs_slab_sum_no_overflow(
    qs: Seq<u8>,
    sl4: Seq<u8>,
    sh: u16,
    q8: Seq<i8>,
)
    requires qs.len() == 128, sl4.len() == 4, q8.len() == 256,
    ensures
        -133_169_152 <= iq4xs_tile_slab_sum(qs, sl4, sh, q8, 0) <= 133_169_152,
        (forall |h: int| 0 <= h < 8 ==>
            #[trigger] iq4xs_group_fold_bounded(qs, sl4, sh, q8, h)),
{
    assert forall |g: int| 0 <= g < 8 implies
        iq4xs_group_fold_bounded(qs, sl4, sh, q8, g) by {
        iq4xs_tile_scale_bound(g, sl4[g / 2], sh);
        iq4xs_group_dot_bound(qs, q8, g);
        assert(-16_646_144 <= iq4xs_tile_scale(g, sl4[g / 2], sh)
            * iq4xs_tile_group_sum(qs, q8, g, 0)
        &&  iq4xs_tile_scale(g, sl4[g / 2], sh)
            * iq4xs_tile_group_sum(qs, q8, g, 0) <= 16_646_144) by (nonlinear_arith)
            requires -32 <= iq4xs_tile_scale(g, sl4[g / 2], sh) <= 31,
                -520_192 <= iq4xs_tile_group_sum(qs, q8, g, 0) <= 520_192;
    };
    assert(8 * 16_646_144 == 133_169_152) by (nonlinear_arith);
    slab_bound_walk(qs, sl4, sh, q8, 0);
}

proof fn slab_bound_walk(qs: Seq<u8>, sl4: Seq<u8>, sh: u16, q8: Seq<i8>, g: int)
    requires
        qs.len() == 128, sl4.len() == 4, q8.len() == 256, 0 <= g <= 8,
        (forall |h: int| g <= h < 8 ==>
            #[trigger] iq4xs_group_fold_bounded(qs, sl4, sh, q8, h)),
    ensures
        -((8 - g) * 16_646_144) <= iq4xs_tile_slab_sum(qs, sl4, sh, q8, g),
        iq4xs_tile_slab_sum(qs, sl4, sh, q8, g) <= (8 - g) * 16_646_144,
    decreases 8 - g,
{
    if g < 8 {
        slab_bound_walk(qs, sl4, sh, q8, g + 1);
        let sg = iq4xs_group_fold(qs, sl4, sh, q8, g);
        assert(iq4xs_group_fold_bounded(qs, sl4, sh, q8, g));
        let rest = iq4xs_tile_slab_sum(qs, sl4, sh, q8, g + 1);
        assert(-((7 - g) * 16_646_144) <= rest <= (7 - g) * 16_646_144);
        assert(-((8 - g) * 16_646_144) <= sg + rest <= (8 - g) * 16_646_144)
            by (nonlinear_arith)
            requires -16_646_144 <= sg <= 16_646_144,
                -((7 - g) * 16_646_144) <= rest <= (7 - g) * 16_646_144;
    }
}

// ============================================================================
// IQ-2b round 2 -- the VNNI arm's bias-correction identity (all inputs)
// ============================================================================

/// The dpbusd biased dot over a 32-element subblock, suffix-sum form:
/// sum of b[e] * q[e] where b holds the BIASED u8 codes (w + 128) and q
/// the i8 q8_K activations.
spec fn dpbusd_biased_dot(b: Seq<u8>, q: Seq<i8>, e: int) -> int
    recommends b.len() == q.len(), b.len() == 32 || b.len() == 16, 0 <= e <= b.len(),
    decreases b.len() - e,
{
    if e >= b.len() {
        0
    } else {
        b[e] as int * q[e] as int + dpbusd_biased_dot(b, q, e + 1)
    }
}

/// The debiased dot (the scalar/AVX2 arms' corr): sum of
/// (b[e] - 128) * q[e].
spec fn dpbusd_debiased_dot(b: Seq<u8>, q: Seq<i8>, e: int) -> int
    recommends b.len() == q.len(), b.len() == 32 || b.len() == 16, 0 <= e <= b.len(),
    decreases b.len() - e,
{
    if e >= b.len() {
        0
    } else {
        (b[e] as int - 128) * q[e] as int + dpbusd_debiased_dot(b, q, e + 1)
    }
}

/// The activation code sum over [lo, hi).
spec fn q8_sum_range(q: Seq<i8>, lo: int, hi: int) -> int
    recommends q.len() == 32 || q.len() == 16, 0 <= lo <= hi <= q.len(),
    decreases hi - lo,
{
    if lo >= hi {
        0
    } else {
        q[lo] as int + q8_sum_range(q, lo + 1, hi)
    }
}

/// Range additivity: the sum over [lo, hi) splits at mid.
proof fn q8_sum_range_split(q: Seq<i8>, lo: int, mid: int, hi: int)
    requires
        0 <= lo <= mid <= hi <= q.len(),
    ensures
        q8_sum_range(q, lo, hi) == q8_sum_range(q, lo, mid) + q8_sum_range(q, mid, hi),
    decreases mid - lo,
{
    if lo < mid {
        q8_sum_range_split(q, lo + 1, mid, hi);
        assert(q8_sum_range(q, lo, hi) == q[lo] as int + q8_sum_range(q, lo + 1, hi));
        assert(q8_sum_range(q, lo, mid) == q[lo] as int + q8_sum_range(q, lo + 1, mid));
    }
}

/// The induction step: the identity at suffix e implies it at e-1 (the
/// debiased product's distributivity over the leading term).
proof fn dpbusd_bias_correction_step(b: Seq<u8>, q: Seq<i8>, e: int, n: int)
    requires
        b.len() == n, q.len() == n, 1 <= e <= n,
        dpbusd_biased_dot(b, q, e) - 128 * q8_sum_range(q, e, n)
            == dpbusd_debiased_dot(b, q, e),
    ensures
        dpbusd_biased_dot(b, q, e - 1) - 128 * q8_sum_range(q, e - 1, n)
            == dpbusd_debiased_dot(b, q, e - 1),
    decreases e,
{
    // name the leading terms so the distributivity instance is visible
    // to the arithmetic solver as plain products (a let-bound product
    // compound does not trigger nonlinear_arith's product probes)
    let be = b[e - 1] as int;
    let qe = q[e - 1] as int;
    assert(dpbusd_biased_dot(b, q, e - 1) == be * qe + dpbusd_biased_dot(b, q, e));
    assert(dpbusd_debiased_dot(b, q, e - 1) == (be - 128) * qe + dpbusd_debiased_dot(b, q, e));
    assert(q8_sum_range(q, e - 1, n) == qe + q8_sum_range(q, e, n));
    assert(be * qe - 128 * qe == (be - 128) * qe) by (nonlinear_arith);
}

/// The walk driver: the identity at suffix e propagates down to 0.
proof fn dpbusd_bias_correction_walk(b: Seq<u8>, q: Seq<i8>, e: int, n: int)
    requires
        b.len() == n, q.len() == n, 0 <= e <= n,
        dpbusd_biased_dot(b, q, e) - 128 * q8_sum_range(q, e, n)
            == dpbusd_debiased_dot(b, q, e),
    ensures
        dpbusd_biased_dot(b, q, 0) - 128 * q8_sum_range(q, 0, n)
            == dpbusd_debiased_dot(b, q, 0),
    decreases e,
{
    if e > 0 {
        dpbusd_bias_correction_step(b, q, e, n);
        dpbusd_bias_correction_walk(b, q, e - 1, n);
    }
}

/// THE VNNI ARM'S LOAD-BEARING IDENTITY (IQ-2b round 2, all inputs):
/// dpbusd computes the BIASED dot `sum (w+128)*q` over the subblock in
/// exact i32, and the correction `raw - BIAS*bsums` -- BIAS = 128, bsums
/// = the two per-16 activation sums the tile carries (by
/// quantize_row_q8_k's construction) -- recovers exactly the DEBIASED
/// dot the scalar/AVX2 arms compute directly:
///
///   sum_{e<32} b[e]*q[e] - 128 * (sum_{e<16} q[e] + sum_{16<=e<32} q[e])
///     == sum_{e<32} (b[e] - 128) * q[e]
///
/// Since all partials are bounded (|b| <= 255, |q| <= 128 -> the
/// subblock raw dot <= 32 * 255 * 128 = 1_044_480 << i32::MAX), dpbusd's
/// dword-lane accumulation is EXACT for every input, and the integer the
/// VNNI arm folds onward is the SAME exact i32 the AVX2 sign-trick arm
/// produces -- the bit-identity claim's arithmetic core.
proof fn dpbusd_bias_correction(b: Seq<u8>, q: Seq<i8>)
    requires
        b.len() == 32,
        q.len() == 32,
    ensures
        dpbusd_biased_dot(b, q, 0)
            - 128 * (q8_sum_range(q, 0, 16) + q8_sum_range(q, 16, 32))
            == dpbusd_debiased_dot(b, q, 0),
{
    // the two per-16 halves partition the 32-element sum
    q8_sum_range_split(q, 0, 16, 32);
    // the identity at the empty suffix seeds the induction
    assert(dpbusd_biased_dot(b, q, 32) == 0);
    assert(dpbusd_debiased_dot(b, q, 32) == 0);
    assert(q8_sum_range(q, 32, 32) == 0);
    dpbusd_bias_correction_walk(b, q, 32, 32);
}

/// The SUBBLK=16 variant (IQ-3, the iq2_xs/iq2_s class): the identity
/// over a 16-element subblock with ONE per-16 activation sum (NS=1 --
/// the dpbusd band's bias32 loads a single group's bsums, not two).
/// The same distributivity; the same exactness bounds (the raw dot
/// <= 16 * 255 * 128 = 522_240 << i32::MAX).
proof fn dpbusd_bias_correction_ns1(b: Seq<u8>, q: Seq<i8>)
    requires
        b.len() == 16,
        q.len() == 16,
    ensures
        dpbusd_biased_dot(b, q, 0) - 128 * q8_sum_range(q, 0, 16)
            == dpbusd_debiased_dot(b, q, 0),
{
    assert(dpbusd_biased_dot(b, q, 16) == 0);
    assert(dpbusd_debiased_dot(b, q, 16) == 0);
    assert(q8_sum_range(q, 16, 16) == 0);
    dpbusd_bias_correction_walk(b, q, 16, 16);
}


// ============================================================================
// IQ-3b -- the K-QUANT bias/mins identities (Q4_K/Q5_K/Q6_K)
//
// The K-quants move the tiled family to two NEW bias classes: BIAS=0
// with a live mins chain (Q4_K/Q5_K: raw codes, dmin*mins*bsums folded
// in the epilogue) and BIAS=32 at SUBBLK=16 (Q6_K: the 6-bit field IS
// v+32). The dpbusd correction family above pins BIAS=128; these
// lemmas generalize the constant and carry the mins chain's
// exactness bound.
// ============================================================================

/// The debiased dot at an ARBITRARY bias: sum of (b[e] - bias)*q[e]
/// over [e, n).
spec fn kq_debiased_dot(b: Seq<u8>, q: Seq<i8>, e: int, bias: int) -> int
    recommends
        b.len() == q.len(),
        b.len() == 32 || b.len() == 16,
        0 <= e <= b.len(),
        0 <= bias <= 255,
    decreases b.len() - e,
{
    if e >= b.len() {
        0
    } else {
        (b[e] as int - bias) * q[e] as int + kq_debiased_dot(b, q, e + 1, bias)
    }
}

/// The generalized correction step: the identity at suffix e implies
/// the identity at e-1, for ANY bias (the 128 constant of the standing
/// step lemma is an instance).
proof fn kq_bias_correction_step(b: Seq<u8>, q: Seq<i8>, e: int, n: int, bias: int)
    requires
        b.len() == n,
        q.len() == n,
        1 <= e <= n,
        0 <= bias <= 255,
        dpbusd_biased_dot(b, q, e) - bias * q8_sum_range(q, e, n)
            == kq_debiased_dot(b, q, e, bias),
    ensures
        dpbusd_biased_dot(b, q, e - 1) - bias * q8_sum_range(q, e - 1, n)
            == kq_debiased_dot(b, q, e - 1, bias),
    decreases e,
{
    // name the leading terms so the distributivity instance is visible
    // to the arithmetic solver (the standing step lemma's trick); the
    // SYMBOLIC bias needs the distribution of bias*(qe + suffix-sum)
    // spelled out too (the 128 twin folds constants in linear arith)
    let be = b[e - 1] as int;
    let qe = q[e - 1] as int;
    assert(dpbusd_biased_dot(b, q, e - 1) == be * qe + dpbusd_biased_dot(b, q, e));
    assert(kq_debiased_dot(b, q, e - 1, bias)
        == (be - bias) * qe + kq_debiased_dot(b, q, e, bias));
    let ssum = q8_sum_range(q, e, n);
    assert(q8_sum_range(q, e - 1, n) == qe + ssum);
    assert(bias * (qe + ssum) == bias * qe + bias * ssum) by (nonlinear_arith);
    assert(be * qe - bias * qe == (be - bias) * qe) by (nonlinear_arith);
}

/// The walk driver at the generalized bias.
proof fn kq_bias_correction_walk(b: Seq<u8>, q: Seq<i8>, e: int, n: int, bias: int)
    requires
        b.len() == n,
        q.len() == n,
        0 <= e <= n,
        0 <= bias <= 255,
        dpbusd_biased_dot(b, q, e) - bias * q8_sum_range(q, e, n)
            == kq_debiased_dot(b, q, e, bias),
    ensures
        dpbusd_biased_dot(b, q, 0) - bias * q8_sum_range(q, 0, n)
            == kq_debiased_dot(b, q, 0, bias),
    decreases e,
{
    if e > 0 {
        kq_bias_correction_step(b, q, e, n, bias);
        kq_bias_correction_walk(b, q, e - 1, n, bias);
    }
}

/// THE GENERALIZED CORRECTION IDENTITY (IQ-3b, all inputs, any bias in
/// [0,255], any length): the raw dot minus `bias * (the activation
/// sum)` equals exactly the debiased dot --
///
///   sum b[e]*q[e] - bias * sum q[e] == sum (b[e] - bias) * q[e]
///
/// The VNNI KQ arm's correction `raw - BIAS*bsums` (the bsums sum to
/// the subblock's activation sum by q8_sum_range_split) recovers the
/// exact i32 the scalar/AVX2 arms compute directly.
proof fn kq_bias_correction_gen(b: Seq<u8>, q: Seq<i8>, bias: int)
    requires
        b.len() == q.len(),
        b.len() == 32 || b.len() == 16,
        0 <= bias <= 255,
    ensures
        dpbusd_biased_dot(b, q, 0) - bias * q8_sum_range(q, 0, b.len() as int)
            == kq_debiased_dot(b, q, 0, bias),
{
    let n = b.len() as int;
    assert(dpbusd_biased_dot(b, q, n) == 0);
    assert(kq_debiased_dot(b, q, n, bias) == 0);
    assert(q8_sum_range(q, n, n) == 0);
    kq_bias_correction_walk(b, q, n, n, bias);
}

/// The Q6_K instance (SUBBLK=16, BIAS=32): the VNNI KQ arm's
/// `raw - 32*bsum` recovers the debiased dot; the raw dot is bounded
/// by 16*255*128 = 522_240 and the correction by 32*2048, both exact
/// in i32 for every input.
proof fn kq_bias_correction_q6k(b: Seq<u8>, q: Seq<i8>)
    requires
        b.len() == 16,
        q.len() == 16,
    ensures
        dpbusd_biased_dot(b, q, 0) - 32 * q8_sum_range(q, 0, 16)
            == kq_debiased_dot(b, q, 0, 32),
{
    kq_bias_correction_gen(b, q, 32);
}

/// The Q4_K/Q5_K instance (SUBBLK=32, BIAS=0): the correction
/// VANISHES -- the raw dot IS the debiased dot (the AVX2 BIAS==0
/// path's plain maddubs needs no correction term; the VNNI arm's
/// bias32 stays the zero vector).
proof fn kq_bias_correction_q45k(b: Seq<u8>, q: Seq<i8>)
    requires
        b.len() == 32,
        q.len() == 32,
    ensures
        dpbusd_biased_dot(b, q, 0) == kq_debiased_dot(b, q, 0, 0),
{
    kq_bias_correction_gen(b, q, 0);
}

/// The mins chain (the HAS_MIN epilogue's s2): sum over subblocks of
/// `mins[s] * (the subblock's activation sum)` -- the per-16 bsums
/// paired per q8_sum_range_split.
spec fn kq_mins_chain(mins: Seq<i32>, bsums: Seq<i32>, s: int) -> int
    recommends
        mins.len() == 8,
        bsums.len() == 16,
        0 <= s <= mins.len(),
    decreases mins.len() - s,
{
    if s >= mins.len() {
        0
    } else {
        mins[s] as int * (bsums[2 * s] as int + bsums[2 * s + 1] as int)
            + kq_mins_chain(mins, bsums, s + 1)
    }
}

/// THE MINS-CHAIN EXACTNESS BOUND (IQ-3b, all inputs): with mins in
/// the kmask decode's pinned [0,63] and bsums in the quantizer's
/// per-16 range (|i8 sums| <= 2048), the chain stays within
/// 8 * 63 * 4096 = 2_064_384 -- exact in i32, so the epilogue's
/// `d0*cvt(s1) - dmin0*cvt(s2)` folds the SAME exact integer on the
/// scalar, AVX2, and VNNI arms (the bit-identity claim's mins-chain
/// core).
proof fn kq_mins_chain_bound_ind(mins: Seq<i32>, bsums: Seq<i32>, s: int)
    requires
        mins.len() == 8,
        bsums.len() == 16,
        0 <= s <= 8,
        forall |i: int| 0 <= i < 8 ==> mins[i] >= 0 && mins[i] <= 63,
        forall |g: int| 0 <= g < 16 ==> bsums[g] >= -2048 && bsums[g] <= 2048,
    ensures
        kq_mins_chain(mins, bsums, s) <= 63 * 4096 * (8 - s),
        kq_mins_chain(mins, bsums, s) >= -(63 * 4096 * (8 - s)),
    decreases 8 - s,
{
    if s < 8 {
        let m = mins[s] as int;
        let b1 = bsums[2 * s] as int;
        let b2 = bsums[2 * s + 1] as int;
        // the quantifier bounds, instantiated at THIS s (the explicit
        // asserts put them in the ambient context)
        assert(m >= 0 && m <= 63);
        assert(b1 >= -2048 && b1 <= 2048);
        assert(b2 >= -2048 && b2 <= 2048);
        let bs = b1 + b2;
        assert(bs <= 4096 && bs >= -4096);
        // the bounded product by sign case split. THE NONLINEAR_ARITH
        // LESSON (this Verus build): inequality facts about products
        // need the hypotheses passed EXPLICITLY via the tactic's
        // `requires` clause -- the tactic does NOT see the ambient
        // context (ring identities like distributivity do; the
        // activations_moe.rs proofs use the same requires pattern)
        let p = m * bs;
        if bs >= 0 {
            assert(p <= 63 * 4096) by (nonlinear_arith)
                requires p == m * bs, 0 <= m, m <= 63, 0 <= bs, bs <= 4096;
            assert(p >= 0) by (nonlinear_arith)
                requires p == m * bs, 0 <= m, 0 <= bs;
        } else {
            assert(p <= 0) by (nonlinear_arith)
                requires p == m * bs, 0 <= m, bs < 0;
            assert(p >= 63 * bs) by (nonlinear_arith)
                requires p == m * bs, 0 <= m, m <= 63, bs < 0;
            assert(63 * bs >= -(63 * 4096));
        }
        kq_mins_chain_bound_ind(mins, bsums, s + 1);
        assert(kq_mins_chain(mins, bsums, s)
            == m * (b1 + b2) + kq_mins_chain(mins, bsums, s + 1));
        assert(63 * 4096 * (8 - s) == 63 * 4096 + 63 * 4096 * (8 - s - 1))
            by (nonlinear_arith);
    }
}

proof fn kq_mins_chain_no_overflow(mins: Seq<i32>, bsums: Seq<i32>)
    requires
        mins.len() == 8,
        bsums.len() == 16,
        forall |s: int| 0 <= s < 8 ==> mins[s] >= 0 && mins[s] <= 63,
        forall |g: int| 0 <= g < 16 ==> bsums[g] >= -2048 && bsums[g] <= 2048,
    ensures
        kq_mins_chain(mins, bsums, 0) <= 2_064_384,
        kq_mins_chain(mins, bsums, 0) >= -2_064_384,
{
    kq_mins_chain_bound_ind(mins, bsums, 0);
    assert(63 * 4096 * (8 - 0) == 2_064_384) by (nonlinear_arith);
}
} // verus!

fn main() {}
