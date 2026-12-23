//! The IQ tiled/panel wave (docs/iq-tiled-design.md -- the owner-approved
//! design of record). IQ-0 landed the UNPACK LAYER: the shared tile
//! structs and the per-format scalar unpackers, identity-pinned against the
//! C-anchored scalar vec_dot generics. IQ-1 adds the DRIVER + the IQ4_XS
//! microtile pair: `driver::mul_mat_q_tiled` engages from
//! `ggml::mul_mat::mul_mat_q`/`_preq` behind the fall-through contract
//! (IQ4_XS, m >= 8, k % 256 == 0, x86-avx2; bisects TEMPURA_NO_TILED_MM /
//! TEMPURA_NO_TILED_AVX2), with the scalar reference arm
//! (`microtile::run_microtile_scalar_iq4xs`) and the AVX2 sign-trick
//! production arm (`microtile_avx2`).

pub mod driver;
pub mod microtile;
pub mod microtile_avx2;
pub mod microtile_avx512;
pub mod tile;
pub mod unpack;

pub use driver::{
    mul_mat_q_tiled, mul_mat_q_tiled_forced, tiled_eligible, TiledArm, TiledAvx2GemmGrid,
    TiledAvx2GemmIq2S, TiledAvx2GemmIq2Xs, TiledAvx2GemmIq2Xxs, TiledAvx2GemmIq3S,
    TiledAvx2GemmIq3Xxs, TiledAvx2GemmIq4xs, TiledAvx512VnniGemmGrid,
    TiledAvx512VnniGemmIq2S, TiledAvx512VnniGemmIq2Xs, TiledAvx512VnniGemmIq2Xxs,
    TiledAvx512VnniGemmIq3S, TiledAvx512VnniGemmIq3Xxs, TiledAvx512VnniGemmIq4xs,
    TiledFormat, TiledScalarGemmGrid, TiledScalarGemmIq4xs, forced_nb16, forced_nb8,
};
pub use microtile::run_microtile_scalar_iq4xs;
#[cfg(target_arch = "x86_64")]
pub use microtile_avx2::tiled_avx2_supported;
pub use microtile_avx512::{repack_src1_band_scalar, tiled_vnni_supported};
pub use tile::{
    NB_MAX, TILE_K, TILE_ROWS, TileAcc, TiledFormatSpec, TileSrc0, TileSrc1, IQ2_S_SPEC,
    IQ2_XS_SPEC, IQ2_XXS_SPEC, IQ3_S_SPEC, IQ3_XXS_SPEC, IQ4_XS_SPEC, MICRO, WS_SLOT,
};
pub use unpack::{
    unpack_iq2_s, unpack_iq2_s_block, unpack_iq2_xs, unpack_iq2_xs_block, unpack_iq2_xxs,
    unpack_iq2_xxs_block, unpack_iq3_s, unpack_iq3_s_block, unpack_iq3_xxs, unpack_iq3_xxs_block,
    unpack_iq4_xs, unpack_iq4_xs_best, unpack_iq4_xs_block, unpack_src1_q8_k, KVALUES_IQ4NL_BIASED,
    NB_IQ2_S, NB_IQ2_XS, NB_IQ2_XXS, NB_IQ3_S, NB_IQ3_XXS, NB_IQ4_XS,
};
