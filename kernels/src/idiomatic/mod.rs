//! Idiomatic first-wave displacements for the ggml/ translation
//! (docs/status 2026-12-09b, the displacement strategy).
//!
//! Tier rules for this module:
//! - No `unsafe`, no raw pointers, no `target_feature` -- portable to every
//!   arch the workspace builds on (x86_64, aarch64/GB10) by construction.
//! - BIT-EXACT vs the ggml generic scalar arm (`quants_llama_generic.rs`):
//!   the same integer decomposition and the same f32 operation order, so
//!   the ggml arm stays usable as the DualPipeline oracle and every
//!   downstream fingerprint is preserved.
//! - Every kernel carries a `VerifiedEquivalent` impl (registry-gated in
//!   kernel-verify), a Kani harness for the pure-integer core, and runtime
//!   bit-equality tests against the ggml arm.
//! - Dispatch admission is per-site and bisectable; the ggml arm is never
//!   deleted, only demoted to oracle.

pub mod vec_dot;

pub use vec_dot::{
    vec_dot_q4_k_q8_k, vec_dot_q6_k_q8_k, GgmlGenericVecDotQ4kQ8k, GgmlGenericVecDotQ6kQ8k,
    IdiomaticVecDotQ4kQ8k, IdiomaticVecDotQ6kQ8k,
};
