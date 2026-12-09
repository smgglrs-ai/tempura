//! Per-type CPU kernel dispatch table -- translation of llama.cpp's `type_traits_cpu`.
//!
//! Populated once at startup via [`init()`] based on detected CPU features.
//! The hot path (graph decode) does a single table lookup with no branch on hardware.

use crate::ggml::blocks::BlockQ8K;
use std::sync::OnceLock;

/// Kernel set for one quantization type -- translation of `ggml_type_traits_cpu`.
#[derive(Clone, Copy)]
pub struct TypeKernels {
    /// GEMV: dot(weight_row[s..e], activation_q8k) -> out[s..e].
    /// For F16 weights the function reads raw f16 bytes and ignores q8k;
    /// for quantized weights it ignores a_f32.
    pub vec_dot_q8k: unsafe fn(
        weight_bytes: *const u8,
        q8k: *const BlockQ8K,
        a_f32: *const f32,
        bpr: usize,
        k: usize,
        out: *mut f32,
        row_start: usize,
        row_end: usize,
    ),
}

// -- concrete kernel wrappers --------------------------------------------------

unsafe fn vec_dot_q4k(
    b: *const u8,
    q8k: *const BlockQ8K,
    _f32: *const f32,
    bpr: usize,
    k: usize,
    out: *mut f32,
    s: usize,
    e: usize,
) {
    crate::quantized::q4k_preq_range_q8k(b, q8k, bpr, k, out, s, e)
}

unsafe fn vec_dot_q5k(
    b: *const u8,
    q8k: *const BlockQ8K,
    _f32: *const f32,
    bpr: usize,
    k: usize,
    out: *mut f32,
    s: usize,
    e: usize,
) {
    crate::quantized::q5k_preq_range_q8k(b, q8k, bpr, k, out, s, e)
}

/// Scalar-arm twin of `vec_dot_q5k` (wave-1 step 6 bisect target).
#[cfg(target_arch = "x86_64")]
unsafe fn vec_dot_q5k_scalar(
    b: *const u8,
    q8k: *const BlockQ8K,
    _f32: *const f32,
    bpr: usize,
    k: usize,
    out: *mut f32,
    s: usize,
    e: usize,
) {
    crate::quantized::q5k_preq_range_q8k_scalar(b, q8k, bpr, k, out, s, e)
}

unsafe fn vec_dot_q6k(
    b: *const u8,
    q8k: *const BlockQ8K,
    _f32: *const f32,
    bpr: usize,
    k: usize,
    out: *mut f32,
    s: usize,
    e: usize,
) {
    crate::quantized::q6k_preq_range_q8k(b, q8k, bpr, k, out, s, e)
}

unsafe fn vec_dot_f16(
    b: *const u8,
    _q8k: *const BlockQ8K,
    a_f32: *const f32,
    _bpr: usize,
    k: usize,
    out: *mut f32,
    s: usize,
    e: usize,
) {
    crate::quantized::f16_preq_range(b, a_f32, k, out, s, e)
}

// -- type index constants (match GdLayerWeights ty values in model.rs) --------

pub const TY_Q4K: usize = 0;
pub const TY_Q5K: usize = 1;
pub const TY_Q6K: usize = 2;
pub const TY_F16: usize = 3;
pub const N_TYPES: usize = 4;

// -- table ---------------------------------------------------------------------

static TABLE: OnceLock<[TypeKernels; N_TYPES]> = OnceLock::new();

/// Initialise and return the kernel dispatch table.
/// Safe to call from multiple threads; the table is populated exactly once.
///
/// The Q5K slot is chosen HERE, once per process (wave-1 step 6):
///  - default on an AVX2+FMA host: the raw AVX2 dot (unchanged hot path);
///  - `TEMPURA_NO_AVX2_Q5K=1`: the scalar registry arm (the bisect);
///  - host without AVX2+FMA: the scalar registry arm. This closes the
///    latent SIGILL class the raw `#[target_feature]` call had -- the
///    Q4K/Q6K slots never carried it (they route through the cfg-gated
///    `vec_dot_avx2::*_dispatch` wrappers), but `q5k_preq_range_q8k`
///    called `ggml_vec_dot_q5_k_q8_k` unconditionally on x86_64.
/// The env read and the feature probe happen INSIDE get_or_init, so the
/// bisect costs nothing per dot -- the hot path is the same fn-pointer
/// call either way. Lazy-init ordering: an in-process env mutation after
/// the first init() is silently ignored (the table is cached); the
/// wiring test below therefore drives children through `--exact` in
/// fresh processes.
pub fn init() -> &'static [TypeKernels; N_TYPES] {
    TABLE.get_or_init(|| {
        #[allow(unused_mut)]
        let mut vec_dot_q5k_slot: unsafe fn(
            *const u8,
            *const BlockQ8K,
            *const f32,
            usize,
            usize,
            *mut f32,
            usize,
            usize,
        ) = vec_dot_q5k;
        #[cfg(target_arch = "x86_64")]
        {
            let no_avx2_q5k = std::env::var("TEMPURA_NO_AVX2_Q5K")
                .map(|v| v != "0")
                .unwrap_or(false);
            let host_has_avx2_fma =
                is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
            if no_avx2_q5k || !host_has_avx2_fma {
                vec_dot_q5k_slot = vec_dot_q5k_scalar;
            }
        }
        [
            TypeKernels {
                vec_dot_q8k: vec_dot_q4k,
            }, // TY_Q4K
            TypeKernels {
                vec_dot_q8k: vec_dot_q5k_slot,
            }, // TY_Q5K
            TypeKernels {
                vec_dot_q8k: vec_dot_q6k,
            }, // TY_Q6K
            TypeKernels {
                vec_dot_q8k: vec_dot_f16,
            }, // TY_F16
        ]
    })
}

/// Return the already-initialised table.  Panics if `init()` was not called first.
#[inline(always)]
pub fn get() -> &'static [TypeKernels; N_TYPES] {
    TABLE.get().expect("kernel_table::init() not called")
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::ggml::blocks::{BlockQ5K, BlockQ8K};

    fn is_x86_avx2_fma() -> bool {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }

    /// The wave-1 step-6 lane-reassociation counterexample (see
    /// quants_llama::tests::avx2_q5_k_lane_reassociation_counterexample for
    /// the full derivation): two Q5K blocks where the SCALAR registry dot
    /// yields 1.0 and the raw AVX2 dot yields 0.0 on identical bits.
    /// Passing these rows through the TY_Q5K table slot makes a wrong
    /// bisect arm unable to pass either child below.
    fn counterexample_rows() -> (Vec<u8>, Vec<u8>) {
        let f16 = |v: f32| half::f16::from_f32(v).to_bits();
        // Block A: sc0=1; elements 0 and 4 carry weight 28 (nibble 12 + the
        // qh 5th bit) against activations +127/-127 -> lane partials
        // +3556/-3556, block i32 sum 0.
        let mut a_qs = [0u8; 128];
        a_qs[0] = 28; // element 0: (28 & 0xF) + 16 = 28
        a_qs[4] = 28; // element 4: (28 & 0xF) + 16 = 28
        let mut a_qh = [0u8; 32];
        a_qh[0] = 0x01;
        a_qh[4] = 0x01;
        let block_a = BlockQ5K {
            d: f16(8192.0),
            dmin: f16(0.0),
            scales: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            qh: a_qh,
            qs: a_qs,
        };
        let mut a_act = [0i8; 256];
        a_act[0] = 127;
        a_act[4] = -127;
        let act_a = BlockQ8K {
            d: 1.0,
            qs: a_act,
            bsums: [0i16; 16],
        };
        // Block B: single lane-0 term of 1.
        let mut b_qs = [0u8; 128];
        b_qs[0] = 1; // element 0 low nibble
        let block_b = BlockQ5K {
            d: f16(1.0),
            dmin: f16(0.0),
            scales: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            qh: [0u8; 32],
            qs: b_qs,
        };
        let mut b_act = [0i8; 256];
        b_act[0] = 1;
        let act_b = BlockQ8K {
            d: 1.0,
            qs: b_act,
            bsums: [0i16; 16],
        };
        let weights = [block_a, block_b];
        let activations = [act_a, act_b];
        fn as_bytes<T>(blocks: &[T]) -> Vec<u8> {
            unsafe {
                std::slice::from_raw_parts(
                    blocks.as_ptr() as *const u8,
                    blocks.len() * std::mem::size_of::<T>(),
                )
                .to_vec()
            }
        }
        (as_bytes(&weights), as_bytes(&activations))
    }

    /// Runs the counterexample rows through the PRODUCTION seam (the
    /// TY_Q5K table slot, exactly what engine's dispatch_qk calls) and
    /// asserts the arm the env selected: bisected -> the SCALAR registry
    /// value 1.0, default -> the raw AVX2 value 0.0.
    fn q5k_bisect_child_check(tag: &str) {
        if !is_x86_avx2_fma() {
            eprintln!("SKIP {tag}: host lacks AVX2+FMA");
            return;
        }
        let (w, a) = counterexample_rows();
        let bisected = std::env::var("TEMPURA_NO_AVX2_Q5K")
            .map(|v| v != "0")
            .unwrap_or(false);
        let expected = if bisected { 1.0f32 } else { 0.0f32 };
        let k = 512usize;
        let bpr = 2usize;
        let mut out = [0.0f32; 1];
        let table = init();
        unsafe {
            (table[TY_Q5K].vec_dot_q8k)(
                w.as_ptr(),
                a.as_ptr() as *const BlockQ8K,
                std::ptr::null(),
                bpr,
                k,
                out.as_mut_ptr(),
                0,
                1,
            );
        }
        assert_eq!(
            out[0].to_bits(),
            expected.to_bits(),
            "{tag}: Q5K table slot produced {} (bisected={bisected})",
            out[0]
        );
        eprintln!("{tag}: table slot produced {expected} (bisected={bisected})");
    }

    /// Child half of `q5k_bisect_reaches_scalar_arm`: run by the parent via
    /// `--exact` in a fresh process so the table initializes with the
    /// parent-chosen environment. Under a plain full-suite run (no env) it
    /// asserts the DEFAULT arm (raw AVX2) -- a live regression test of the
    /// production seam.
    #[test]
    fn q5k_bisect_child() {
        q5k_bisect_child_check("bisect-child");
    }

    #[test]
    fn q5k_bisect_reaches_scalar_arm() {
        if !is_x86_avx2_fma() {
            eprintln!("SKIP: host lacks AVX2+FMA -- bisect pair cannot run");
            return;
        }
        let exe = std::env::current_exe().expect("test binary path");
        let child_name = "ggml::kernel_table::tests::q5k_bisect_child";
        for (env_set, tag) in [(true, "bisected"), (false, "default")] {
            let mut cmd = std::process::Command::new(&exe);
            cmd.args(["--exact", child_name, "--nocapture", "--test-threads=1"]);
            if env_set {
                cmd.env("TEMPURA_NO_AVX2_Q5K", "1");
            } else {
                cmd.env_remove("TEMPURA_NO_AVX2_Q5K");
            }
            let out = cmd.output().expect("spawn test binary");
            assert!(
                out.status.success(),
                "{tag} child failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }
}
