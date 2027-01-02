//! The IQ tiled/panel wave's shared tile structs -- the ISA-neutral wide
//! layout of docs/iq-tiled-design.md (owner-approved 2026-12-10), studied
//! at the pinned llama.cpp checkout 279ba5e9
//! (ggml/src/ggml-cpu/tiled/tiled-kernel.h).
//!
//! IQ-0 scope: the unpack layer ONLY. No microtile, no driver, no
//! production wiring (`mul_mat_q` is untouched). The tile struct is the
//! contract IQ-1's driver will consume; its exact semantics follow
//! upstream's `tiled_tile_src0`/`tiled_tile_src1`:
//!
//! - `q[r][s][e]`: u8 weight codes BIASED by the format's BIAS (upstream
//!   stores value+BIAS so the LUT/grid formats become integer-MAC-able; the
//!   debias happens at the microtile MAC, `w = q0 - BIAS`).
//! - `scales[r][s][g]`: i32 per-subblock scale, ALREADY expanded to the
//!   format's stored form (e.g. iq4_xs keeps `ls - 32`, the grid family
//!   keeps the odd-expanded `2*ls + 1`) -- exactly upstream's convention,
//!   so the microtile's `s1_acc += scales[g] * (raw - BIAS*bsums)` int
//!   algebra carries over unchanged.
//! - `d[s][r]` / `dmin[s][r]`: f32 block scales with the format's fold
//!   applied (iq2* 0.125, iq3_xxs 0.25) -- upstream folds these into the
//!   `d[d_off]` slot the same way (upstream packs them
//!   `d[slab * MICRO + row]` with a rows<=16 constraint on multi-slab
//!   windows; we use the explicit `[slab][row]` indexing instead -- a
//!   recorded deviation, same information, no row-count constraint).
//!
//! LAYOUT NOTE (deviation, recorded in the 2026-12-10j status entry):
//! upstream lays the tile fields out flat (`q[r * qk_stride + ..]`,
//! `scales[r * nb_stride + ..]`) with runtime `num_k` strides. This module
//! uses const-generic nested arrays (`[[[u8; TILE_K]; SLABS]; ROWS]`):
//! every access is bounds-checked BY CONSTRUCTION (a wrong index is a Rust
//! panic, and the Kani no-panic harnesses prove the index maps for all
//! byte patterns), and the fixed-dim Kani class instantiates small windows
//! (`TileSrc0<4, 1, 8>`) with zero symbolic sizes. Production (IQ-1) will
//! instantiate `TileSrc0<256, 1, 8>`-class windows.
//!
//! The per-format template constants (SUBBLK / HAS_MIN / BIAS / ACTBIAS)
//! mirror upstream's dispatch table (tiled.cpp
//! ggml_tiled_matmul_type_dispatch) -- they are consumed by IQ-1's
//! microtile; IQ-0 pins them beside the unpackers they parameterize so the
//! tile content and its MAC contract cannot drift apart.

/// One QK_K slab of K (upstream TILED_TILE_K).
pub const TILE_K: usize = 256;
/// Microtile edge; also the bsums granularity (upstream TILED_MICRO).
pub const MICRO: usize = 16;
/// Max subblocks per 256-element slab (SUBBLK=16 formats; 32-wide formats
/// use NB=8 and leave the extra slots unused -- upstream NB_MAX).
pub const NB_MAX: usize = TILE_K / MICRO;
/// Per-thread workspace slot size (upstream TILED_WS_SLOT; 512 KB).
pub const WS_SLOT: usize = 512 * 1024;

/// The per-format tile contract constants (upstream's template parameter
/// set; see tiled-kernel.cpp "explicit instantiations for the in-use
/// formats" and the dispatch table in tiled.cpp).
///
/// - `SUBBLK`: elements per scale slot. The unpacker stores one i32 scale
///   per SUBBLK span (iq2_xs/iq2_s expand their per-16 scales into 16-wide
///   slots; iq4_xs pools its 6-bit scale over 32).
/// - `BIAS`: the code bias stored in the q plane (`w + BIAS`). Nonzero for
///   every IQ format here (128); the microtile debiases at the MAC.
/// - `HAS_MIN`: whether dmin/mins are live (none of the IQ wave-1 set).
/// - `ACTBIAS`: the activation +128 pre-bias MAC arm (Wmax <= 64); iq4_xs
///   (Wmax = 127) keeps the sign-trick arm instead.
/// - `WMAX`: max |debiased| code value the format's tables produce (pins
///   `code + BIAS` <= 255 / `code - BIAS >= 0` -- the no-wrap fact).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TiledFormatSpec {
    pub subblk: usize,
    pub bias: i32,
    pub has_min: bool,
    pub actbias: bool,
    pub wmax: i32,
}

/// IQ4_XS: 4-bit LUT codes, 6-bit scales per 32 stored as `ls - 32`,
/// BIAS=128, Wmax=127 -> the SIGN-TRICK arm (ACTBIAS=false).
pub const IQ4_XS_SPEC: TiledFormatSpec = TiledFormatSpec {
    subblk: 32,
    bias: 128,
    has_min: false,
    actbias: false,
    wmax: 127,
};
/// IQ2_XXS: 2-bit grids, 4-bit scale per 32 stored `2*ls + 1`, act-bias.
/// Wmax=43 = the max byte of iq2xxs_grid (measured over the table).
pub const IQ2_XXS_SPEC: TiledFormatSpec = TiledFormatSpec {
    subblk: 32,
    bias: 128,
    has_min: false,
    actbias: true,
    wmax: 43,
};
/// IQ2_XS: 2-bit grids, one odd-expanded scale per 16, act-bias.
pub const IQ2_XS_SPEC: TiledFormatSpec = TiledFormatSpec {
    subblk: 16,
    bias: 128,
    has_min: false,
    actbias: true,
    wmax: 43,
};
/// IQ2_S: 2-bit grids, one odd-expanded scale per 16, act-bias.
pub const IQ2_S_SPEC: TiledFormatSpec = TiledFormatSpec {
    subblk: 16,
    bias: 128,
    has_min: false,
    actbias: true,
    wmax: 43,
};
/// IQ3_XXS: 3-bit grids, 4-bit scale per 32 stored `2*ls + 1`, act-bias.
/// Wmax=62 = max byte of iq3xxs_grid (the act-bias arm's <=64 edge case).
pub const IQ3_XXS_SPEC: TiledFormatSpec = TiledFormatSpec {
    subblk: 32,
    bias: 128,
    has_min: false,
    actbias: true,
    wmax: 62,
};
/// IQ3_S: 3-bit grids, 4-bit scale per 32 (nibble pairs) stored
/// `1 + 2*ls`, act-bias. Wmax=15 = max byte of iq3s_grid.
pub const IQ3_S_SPEC: TiledFormatSpec = TiledFormatSpec {
    subblk: 32,
    bias: 128,
    has_min: false,
    actbias: true,
    wmax: 15,
};

/// The weight-side tile. `ROWS` window rows, `SLABS` K-slabs of 256,
/// `NB` scale slots per slab (= 256 / SUBBLK).
///
/// Codes `q[r][s][e]` are the biased u8 plane; the debiased weight is
/// `q - BIAS` (i32). `d` carries the format's fold (see the module docs).
///
/// `repr(align(64))` (IQ-1): upstream aligns the tile fields to 64B in the
/// per-thread workspace (tiled-kernel.h's static_asserts); the nested
/// arrays keep every 256-byte q row at a 32B-multiple offset, so the
/// microtile's 32B vector loads/strokes are alignment-sound by
/// construction. The 64-alignment is also the SIMD-friendly case for the
/// unpack vectorization later rounds may add.
#[repr(align(64))]
pub struct TileSrc0<const ROWS: usize, const SLABS: usize, const NB: usize> {
    pub q: [[[u8; TILE_K]; SLABS]; ROWS],
    pub d: [[f32; ROWS]; SLABS],
    pub dmin: [[f32; ROWS]; SLABS],
    pub scales: [[[i32; NB]; SLABS]; ROWS],
    pub mins: [[[i32; NB]; SLABS]; ROWS],
}

impl<const ROWS: usize, const SLABS: usize, const NB: usize> TileSrc0<ROWS, SLABS, NB> {
    /// All-zero tile (upstream's workspace slots are calloc'd).
    pub fn zeroed() -> Self {
        Self {
            q: [[[0u8; TILE_K]; SLABS]; ROWS],
            d: [[0.0f32; ROWS]; SLABS],
            dmin: [[0.0f32; ROWS]; SLABS],
            scales: [[[0i32; NB]; SLABS]; ROWS],
            mins: [[[0i32; NB]; SLABS]; ROWS],
        }
    }

    /// Compile-time pins tying the tile's generic dims to the format
    /// contract: `NB` must equal `256 / SUBBLK` and every scale slot span
    /// divides the slab. (The assert_block_size! discipline applied to the
    /// tile itself -- a wrong instantiation is a compile error, not a
    /// silent corruption.)
    pub const fn spec_asserts(spec: TiledFormatSpec) {
        assert!(TILE_K.is_multiple_of(spec.subblk));
        assert!(NB == TILE_K / spec.subblk);
        assert!(spec.bias + spec.wmax <= 255);
        // the no-wrap pin applies to the DEBIAS formats (codes stored as
        // value+BIAS with |value| <= wmax); BIAS=0 formats store the raw
        // code in [0, wmax] with no negative offset
        if spec.bias != 0 {
            assert!(spec.bias - spec.wmax >= 0);
        }
    }
}

/// The K-quant specs (IQ-3b): HAS_MIN lands with the BIAS=0 class
/// (Q4_K/Q5_K -- raw nibble/5-bit codes, scales+mins from the 12-byte
/// packed decode, d+dmin both live) and the BIAS=32 act-bias class
/// (Q6_K -- the 6-bit field IS v+32, int8 scales per 16, single d).
/// Upstream's dispatch table (tiled.cpp:1170-1180).
pub const Q4_K_SPEC: TiledFormatSpec = TiledFormatSpec {
    subblk: 32,
    bias: 0,
    has_min: true,
    actbias: false,
    wmax: 15,
};
pub const Q5_K_SPEC: TiledFormatSpec = TiledFormatSpec {
    subblk: 32,
    bias: 0,
    has_min: true,
    actbias: false,
    wmax: 31,
};
pub const Q6_K_SPEC: TiledFormatSpec = TiledFormatSpec {
    subblk: 16,
    bias: 32,
    has_min: false,
    actbias: true,
    wmax: 31,
};

/// The activation-side tile, built from pre-quantized q8_K rows
/// (`PreQuantizedQ8` bytes -- the `quantize_activations` output that every
/// mul_mat call site already produces). Upstream tiled_tile_src1.
///
/// `q[r][s][e]`: i8 q8_K codes; `bsums[s][g][r]`: the per-16 code sums
/// widened to i32 (q8_K stores i16), GROUP-MAJOR (upstream
/// `bsums[(k/16)*TILED_TILE_ROWS + row]`, tiled-kernel.h -- the IQ-2b
/// round-2 fix: the VNNI band loads one group's 16 rows as a single
/// 512-bit load; the recorded IQ-1 row-major deviation is removed);
/// `d[s][r]`: the q8_K f32 row scale.
#[repr(align(64))]
pub struct TileSrc1<const ROWS: usize, const SLABS: usize> {
    pub q: [[[i8; TILE_K]; SLABS]; ROWS],
    pub bsums: [[[i32; ROWS]; NB_MAX]; SLABS],
    pub d: [[f32; ROWS]; SLABS],
}

impl<const ROWS: usize, const SLABS: usize> TileSrc1<ROWS, SLABS> {
    pub fn zeroed() -> Self {
        Self {
            q: [[[0i8; TILE_K]; SLABS]; ROWS],
            bsums: [[[0i32; ROWS]; NB_MAX]; SLABS],
            d: [[0.0f32; ROWS]; SLABS],
        }
    }
}

// Compile-time pins for the fixed-dim harness class AND the production
// window: every generic slot the IQ-0 unpackers parameterize must satisfy
// the format spec at the instantiation site.
const _: () = {
    // production windows (IQ-1): 256-row x 1-slab at NB=8 and NB=16
    TileSrc0::<256, 1, 8>::spec_asserts(IQ4_XS_SPEC);
    TileSrc0::<256, 1, 8>::spec_asserts(IQ2_XXS_SPEC);
    TileSrc0::<256, 1, 8>::spec_asserts(IQ3_XXS_SPEC);
    TileSrc0::<256, 1, 8>::spec_asserts(IQ3_S_SPEC);
    TileSrc0::<256, 1, 16>::spec_asserts(IQ2_XS_SPEC);
    TileSrc0::<256, 1, 16>::spec_asserts(IQ2_S_SPEC);
    // narrow-path windows (upstream num_k up to 16, rows <= 16)
    TileSrc0::<16, 16, 8>::spec_asserts(IQ4_XS_SPEC);
    TileSrc0::<16, 16, 16>::spec_asserts(IQ2_XS_SPEC);
    // Kani fixed-dim windows
    TileSrc0::<4, 1, 8>::spec_asserts(IQ4_XS_SPEC);
    TileSrc0::<4, 1, 8>::spec_asserts(IQ2_XXS_SPEC);
    TileSrc0::<4, 1, 8>::spec_asserts(IQ3_XXS_SPEC);
    TileSrc0::<4, 1, 8>::spec_asserts(IQ3_S_SPEC);
    TileSrc0::<4, 1, 16>::spec_asserts(IQ2_XS_SPEC);
    TileSrc0::<4, 1, 16>::spec_asserts(IQ2_S_SPEC);
    // IQ-1 Kani microtile windows (driver-scale at miniature dims)
    TileSrc0::<16, 1, 8>::spec_asserts(IQ4_XS_SPEC);
    // IQ-2a storeback-shard windows (32-wide anchors for symbolic
    // (i0, j0) microtile placement)
    TileSrc0::<32, 1, 8>::spec_asserts(IQ4_XS_SPEC);
    // IQ-3b: the K-quants (Q4_K/Q5_K at NB=8 with mins; Q6_K at NB=16)
    TileSrc0::<256, 1, 8>::spec_asserts(Q4_K_SPEC);
    TileSrc0::<256, 1, 8>::spec_asserts(Q5_K_SPEC);
    TileSrc0::<256, 1, 16>::spec_asserts(Q6_K_SPEC);
};

/// The driver's macrotile accumulator: src0 (weight) row i, src1
/// (activation) row j -- `acc[i][j]` accumulates the per-slab microtile
/// partials in K-slab order; the writeback stores `dst[(j)*n + (i)]`
/// (upstream `ws->acc` with `TILED_TILE_ROWS` stride; the j-major
/// orientation is upstream tiled_store_window's transpose-on-store).
///
/// `W` is the plane width (the macrotile edge; production instantiates
/// [`TILE_ROWS`] = 256). Const-generic by the IQ-0 recorded lesson: a
/// Kani harness on the microtile needs the 16-wide instantiation -- the
/// 256x256 plane (65,536 cells) is outside every verified harness class
/// regardless of payload budget (three cuts OOM'd at the 33.4 GB cap).
#[repr(align(64))]
pub struct TileAcc<const W: usize> {
    pub v: [[f32; W]; W],
}

/// Macrotile edge in the dst dimension (upstream TILED_TILE_ROWS).
pub const TILE_ROWS: usize = 256;

impl<const W: usize> TileAcc<W> {
    #[inline]
    pub fn zeroed() -> Self {
        Self {
            v: [[0.0f32; W]; W],
        }
    }

    /// Zero the used rows (`n0` weight rows, full width). Columns past a
    /// ragged m edge and rows past a ragged n edge are clipped at the
    /// store; zeroing the used rows makes every stored cell start from
    /// +0.0 (the pad rows the microtiles may touch read defined state or
    /// are never emitted).
    #[inline]
    pub fn zero_window(&mut self, n0: usize) {
        for i in 0..n0 {
            self.v[i].fill(0.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_zeroed_layout() {
        let t: TileSrc0<8, 2, 16> = TileSrc0::zeroed();
        assert_eq!(t.q[7][1][255], 0);
        assert_eq!(t.scales[7][1][15], 0);
        let t1: TileSrc1<8, 2> = TileSrc1::zeroed();
        assert_eq!(t1.bsums[0][15][7], 0);
        assert_eq!(t1.q[7][1][255], 0);
    }

    #[test]
    fn spec_constants_match_upstream_dispatch() {
        // The table from ggml_tiled_matmul_type_dispatch (tiled.cpp) and
        // the explicit-instantiation comments in tiled-kernel.cpp:
        // <block, SUBBLK, HAS_MIN, BIAS, ACTBIAS>.
        assert_eq!(
            IQ4_XS_SPEC,
            TiledFormatSpec {
                subblk: 32,
                bias: 128,
                has_min: false,
                actbias: false,
                wmax: 127
            }
        );
        // Wmax facts pinned from the tables (iq2 grids max byte 43,
        // iq3xxs 62, iq3s 15 -- measured 2026-12-10j): the act-bias arm
        // requires Wmax <= 64.
        for spec in [
            IQ2_XXS_SPEC,
            IQ2_XS_SPEC,
            IQ2_S_SPEC,
            IQ3_XXS_SPEC,
            IQ3_S_SPEC,
        ] {
            assert!(spec.actbias);
            assert!(spec.wmax <= 64);
        }
        const { assert!(!IQ4_XS_SPEC.actbias) };
        const { assert!(IQ4_XS_SPEC.wmax > 64) };
        // IQ-3b: the K-quant classes (Q4K/Q5K BIAS=0 with mins; Q6K
        // BIAS=32 act-bias at SUBBLK=16)
        const { assert!(Q4_K_SPEC.has_min && Q5_K_SPEC.has_min) };
        assert_eq!(Q4_K_SPEC.bias, 0);
        assert_eq!(Q5_K_SPEC.bias, 0);
        const { assert!(!Q6_K_SPEC.has_min) };
        assert_eq!(Q6_K_SPEC.bias, 32);
        assert_eq!(Q6_K_SPEC.subblk, 16);
    }
}
