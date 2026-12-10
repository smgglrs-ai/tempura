//! The IQ tiled/panel wave (docs/iq-tiled-design.md -- the owner-approved
//! design of record). IQ-0 landed the UNPACK LAYER ONLY: the shared tile
//! structs and the per-format scalar unpackers, identity-pinned against the
//! C-anchored scalar vec_dot generics. No microtile, no driver; the engine
//! and `mul_mat_q` are untouched. Later rounds (IQ-1..) consume this module.

pub mod tile;
pub mod unpack;

pub use tile::{
    NB_MAX, TILE_K, TiledFormatSpec, TileSrc0, TileSrc1, IQ2_S_SPEC, IQ2_XS_SPEC, IQ2_XXS_SPEC,
    IQ3_S_SPEC, IQ3_XXS_SPEC, IQ4_XS_SPEC, MICRO, WS_SLOT,
};
pub use unpack::{
    unpack_iq2_s, unpack_iq2_s_block, unpack_iq2_xs, unpack_iq2_xs_block, unpack_iq2_xxs,
    unpack_iq2_xxs_block, unpack_iq3_s, unpack_iq3_s_block, unpack_iq3_xxs, unpack_iq3_xxs_block,
    unpack_iq4_xs, unpack_iq4_xs_block, unpack_src1_q8_k, KVALUES_IQ4NL_BIASED, NB_IQ2_S,
    NB_IQ2_XS, NB_IQ2_XXS, NB_IQ3_S, NB_IQ3_XXS, NB_IQ4_XS,
};
