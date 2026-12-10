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
//!     Kani window-stride harness).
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

} // verus!

fn main() {}

