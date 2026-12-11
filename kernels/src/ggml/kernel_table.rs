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

/// Scalar-arm twin of `vec_dot_q4k` (wave-1 step 8 bisect target --
/// mirrors the step-6 Q5K slot shape).
#[cfg(target_arch = "x86_64")]
unsafe fn vec_dot_q4k_scalar(
    b: *const u8,
    q8k: *const BlockQ8K,
    _f32: *const f32,
    bpr: usize,
    k: usize,
    out: *mut f32,
    s: usize,
    e: usize,
) {
    crate::quantized::q4k_preq_range_q8k_scalar(b, q8k, bpr, k, out, s, e)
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

/// Scalar-arm twin of `vec_dot_q6k` (wave-1 step 7 bisect target).
#[cfg(target_arch = "x86_64")]
unsafe fn vec_dot_q6k_scalar(
    b: *const u8,
    q8k: *const BlockQ8K,
    _f32: *const f32,
    bpr: usize,
    k: usize,
    out: *mut f32,
    s: usize,
    e: usize,
) {
    crate::quantized::q6k_preq_range_q8k_scalar(b, q8k, bpr, k, out, s, e)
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
/// The Q4K, Q5K and Q6K slots are chosen HERE, once per process (wave-1
/// steps 6/7/8):
///  - default on an AVX2+FMA host: the AVX2 dot routes (unchanged hot
///    path -- Q4K's `vec_dot_avx2` dispatch whose arm this host selects
///    (the vnni sub-choice is the runtime avxvnni probe), Q5K's raw
///    `ggml_vec_dot_q5_k_q8_k`, Q6K's `vec_dot_avx2` dispatch);
///  - `TEMPURA_NO_AVX2_Q5K=1` / `TEMPURA_NO_AVX2_Q6K=1`: the scalar
///    registry arm (the per-family bisect);
///  - host without AVX2+FMA: the scalar registry arm. This closes the
///    latent SIGILL class the raw `#[target_feature]` calls had (and, for
///    Q6K, the moved-binary class a compile-time cfg dispatch cannot
///    see): `q5k_preq_range_q8k` called `ggml_vec_dot_q5_k_q8_k`
///    unconditionally on x86_64, and a target-cpu=native binary carried
///    to a non-AVX2 host would fault in the Q6K dispatch arm too.
/// The env read and the feature probe happen INSIDE get_or_init, so the
/// bisect costs nothing per dot -- the hot path is the same fn-pointer
/// call either way. Lazy-init ordering: an in-process env mutation after
/// the first init() is silently ignored (the table is cached); the
/// wiring tests below therefore drive children through `--exact` in
/// fresh processes.
pub fn init() -> &'static [TypeKernels; N_TYPES] {
    TABLE.get_or_init(|| {
        #[allow(unused_mut)]
        let mut vec_dot_q4k_slot: unsafe fn(
            *const u8,
            *const BlockQ8K,
            *const f32,
            usize,
            usize,
            *mut f32,
            usize,
            usize,
        ) = vec_dot_q4k;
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
        #[allow(unused_mut)]
        let mut vec_dot_q6k_slot: unsafe fn(
            *const u8,
            *const BlockQ8K,
            *const f32,
            usize,
            usize,
            *mut f32,
            usize,
            usize,
        ) = vec_dot_q6k;
        #[cfg(target_arch = "x86_64")]
        {
            let host_has_avx2_fma =
                is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
            // Wave-1 step 8: the Q4K slot gets the same init-time
            // env+probe choice as Q5K/Q6K (steps 6/7) -- the bisect
            // (TEMPURA_NO_AVX2_Q4K) AND the moved-binary class a
            // compile-time cfg dispatch cannot see (a native-target
            // binary carried to a non-AVX2 host would fault inside
            // the dispatch's vnni/avx2 arm).
            if std::env::var("TEMPURA_NO_AVX2_Q4K")
                .map(|v| v != "0")
                .unwrap_or(false)
                || !host_has_avx2_fma
            {
                vec_dot_q4k_slot = vec_dot_q4k_scalar;
            }
            if std::env::var("TEMPURA_NO_AVX2_Q5K")
                .map(|v| v != "0")
                .unwrap_or(false)
                || !host_has_avx2_fma
            {
                vec_dot_q5k_slot = vec_dot_q5k_scalar;
            }
            if std::env::var("TEMPURA_NO_AVX2_Q6K")
                .map(|v| v != "0")
                .unwrap_or(false)
                || !host_has_avx2_fma
            {
                vec_dot_q6k_slot = vec_dot_q6k_scalar;
            }
        }
        [
            TypeKernels {
                vec_dot_q8k: vec_dot_q4k_slot,
            }, // TY_Q4K
            TypeKernels {
                vec_dot_q8k: vec_dot_q5k_slot,
            }, // TY_Q5K
            TypeKernels {
                vec_dot_q8k: vec_dot_q6k_slot,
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

    /// The wave-1 step-7 Q6_K lane-reassociation counterexample, in the
    /// VNNI-DISCRIMINATING form: the table slot's default arm is the
    /// vnni-probed `vec_dot_q6_k_q8_k_dispatch`, and on this host
    /// (target-cpu=native Lunar Lake, avx_vnni) that resolves to
    /// `vec_dot_q6_k_q8_k_vnni` -- whose f32 structure is the INVERSE
    /// class (one fully sequential per-block chain vs the scalar twin's
    /// eight per-lane chains). Elements 0/1 split across the SCALAR
    /// twin's lanes 0/1 (so the twin carries +-65536*3556 and absorbs
    /// block B into lane 0 -> 0.0) while the block i32 sums cancel every
    ///where else; the vnni chain keeps block B's 1.0. Bisected -> 0.0,
    /// default (vnni) -> 1.0; on avx2-only builds the dispatch resolves
    /// to the plain AVX2 twin, which cancels elements 0/1 within its
    /// lane 0 -> 0.0 (see the child check's tiered expectation). Full
    /// derivation:
    /// vec_dot_avx2::tests::vnni_q6_k_single_chain_reassociation_counterexample.
    fn q6k_counterexample_rows() -> (Vec<u8>, Vec<u8>) {
        use crate::ggml::blocks::BlockQ6K;
        let f16 = |v: f32| half::f16::from_f32(v).to_bits();
        // Block A: sc0=1; element 0 value +28 (code 60 = nibble 12 + qh
        // field 3), element 1 value -28 (code 4); activations +127 at
        // both. d = f16(1.0) * y.d = 65536 -> the twin's lanes 0/1 carry
        // +-65536*3556 = +-233046016.
        let mut a_ql = [0u8; 128];
        a_ql[0] = 0x0C;
        a_ql[1] = 0x04;
        let mut a_qh = [0u8; 64];
        a_qh[0] = 0x03;
        let mut a_scales = [0i8; 16];
        a_scales[0] = 1;
        let block_a = BlockQ6K {
            d: f16(1.0),
            ql: a_ql,
            qh: a_qh,
            scales: a_scales,
        };
        let mut a_act = [0i8; 256];
        a_act[0] = 127;
        a_act[1] = 127;
        let act_a = BlockQ8K {
            d: 65536.0,
            qs: a_act,
            bsums: [0i16; 16],
        };
        // Block B: single scalar-lane-0 term of 1 (element 0 value +1 =
        // code 33).
        let mut b_ql = [0u8; 128];
        b_ql[0] = 0x01;
        let mut b_qh = [0u8; 64];
        b_qh[0] = 0x02;
        let mut b_scales = [0i8; 16];
        b_scales[0] = 1;
        let block_b = BlockQ6K {
            d: f16(1.0),
            ql: b_ql,
            qh: b_qh,
            scales: b_scales,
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
    /// TY_Q6K table slot, exactly what engine's dispatch_qk calls) and
    /// asserts the arm the env selected: bisected -> the SCALAR registry
    /// value 0.0 (the twin's lanes absorb block B and cancel); default ->
    /// the dispatch value, tiered by the build's cfg:
    ///   - avxvnni/avx512vnni feature builds: the vnni arm -> 1.0;
    ///   - avx2+fma-only builds: the plain AVX2 twin -> 0.0;
    ///   - neither: the scalar registry arm itself -> 0.0.
    /// A wrong-arm answer cannot pass both halves of the pair.
    fn q6k_bisect_child_check(tag: &str) {
        if !is_x86_avx2_fma() {
            eprintln!("SKIP {tag}: host lacks AVX2+FMA");
            return;
        }
        let (w, a) = q6k_counterexample_rows();
        let bisected = std::env::var("TEMPURA_NO_AVX2_Q6K")
            .map(|v| v != "0")
            .unwrap_or(false);
        let expected = if bisected {
            0.0f32
        } else if cfg!(any(target_feature = "avxvnni", target_feature = "avx512vnni")) {
            1.0
        } else {
            0.0
        };
        let bpr = 2usize;
        let k = 512usize;
        let mut out = [0.0f32; 1];
        let table = init();
        unsafe {
            (table[TY_Q6K].vec_dot_q8k)(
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
            "{tag}: Q6K table slot produced {} (bisected={bisected})",
            out[0]
        );
        eprintln!("{tag}: Q6K table slot produced {expected} (bisected={bisected})");
    }

    /// Child half of `q6k_bisect_reaches_scalar_arm` (wave-1 step 7, the
    /// step-6 pattern): fresh process so the table initializes with the
    /// parent-chosen environment. Under a plain full-suite run it asserts
    /// the DEFAULT arm (the AVX2 dispatch) -- a live seam regression test.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn q6k_bisect_child() {
        q6k_bisect_child_check("q6k-bisect-child");
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn q6k_bisect_reaches_scalar_arm() {
        if !is_x86_avx2_fma() {
            eprintln!("SKIP: host lacks AVX2+FMA -- q6k bisect pair cannot run");
            return;
        }
        let exe = std::env::current_exe().expect("test binary path");
        let child_name = "ggml::kernel_table::tests::q6k_bisect_child";
        for (env_set, tag) in [(true, "bisected"), (false, "default")] {
            let mut cmd = std::process::Command::new(&exe);
            cmd.args(["--exact", child_name, "--nocapture", "--test-threads=1"]);
            if env_set {
                cmd.env("TEMPURA_NO_AVX2_Q6K", "1");
            } else {
                cmd.env_remove("TEMPURA_NO_AVX2_Q6K");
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

    // -- Wave-1 step 8: the Q4_K slot (TY_Q4K) child pair -------------------

    /// The lane CE rows for Q4_K (the transposed activation form the
    /// table slot receives): block A d = 18944 with activations +127/-127
    /// at elements 0/8, weight nibble 7 at both -> dword0 = -889,
    /// dword2 = +889, scalar lane 0 = 0; block B d = 1.0 with a single
    /// +1 element-0 term; block C mirrors A on the flipped activation.
    /// Scalar registry 1.0; every AVX2/VNNI arm 0.0 (block B absorbed
    /// into the dword-0 chain at [2^24, 2^25), lanes cancel).
    fn q4k_counterexample_rows() -> (Vec<u8>, Vec<u8>) {
        use crate::ggml::blocks::BlockQ4K;
        let mk_w = |nib0: u8, nib8: u8| {
            let mut qs = [0u8; 128];
            qs[0] = nib0; // element 0: low nibble
            qs[8] = nib8; // element 8: low nibble of byte 8
            BlockQ4K {
                d: half::f16::from_f32(1.0).to_bits(),
                dmin: half::f16::from_f32(0.0).to_bits(),
                scales: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                qs,
            }
        };
        let mk_a = |d: f32, s0: i8, s8: i8| {
            let mut act = [0i8; 256];
            act[0] = 127 * s0;
            act[8] = 127 * s8;
            let mut bsums = [0i16; 16];
            bsums[0] = (127 * (s0 as i32 + s8 as i32)) as i16;
            BlockQ8K {
                d,
                qs: act,
                bsums,
            }
        };
        let mut mk_a1 = || {
            let mut act = [0i8; 256];
            act[0] = 1;
            let mut bsums = [0i16; 16];
            bsums[0] = 1;
            BlockQ8K {
                d: 1.0,
                qs: act,
                bsums,
            }
        };
        let w = [mk_w(7, 7), mk_w(1, 0), mk_w(7, 7)];
        let a = [mk_a(18944.0, 1, -1), mk_a1(), mk_a(18944.0, -1, 1)];
        fn as_bytes<T>(blocks: &[T]) -> Vec<u8> {
            unsafe {
                std::slice::from_raw_parts(
                    blocks.as_ptr() as *const u8,
                    blocks.len() * std::mem::size_of::<T>(),
                )
                .to_vec()
            }
        }
        (as_bytes(&w), as_bytes(&a))
    }

    /// Runs the CE rows through the TY_Q4K table slot and asserts the
    /// arm the env selected: bisected -> SCALAR 1.0; default -> the
    /// vnni-probed dispatch value 0.0 (BOTH the avxvnni arm and the
    /// plain avx2 twin absorb-and-cancel on this input -- the lane
    /// grouping is shared -- so a wrong-arm answer cannot pass either
    /// child; the avx512 dispatch arm is OUT of the step-8 scope on
    /// avx512-feature builds and gets skipped pending its own
    /// admission on an AVX-512 host).
    #[allow(dead_code)]
    fn q4k_bisect_child_check(tag: &str) {
        if !is_x86_avx2_fma() {
            eprintln!("SKIP {tag}: host lacks AVX2+FMA");
            return;
        }
        let (w, a) = q4k_counterexample_rows();
        let bisected = std::env::var("TEMPURA_NO_AVX2_Q4K")
            .map(|v| v != "0")
            .unwrap_or(false);
        if !bisected
            && cfg!(all(
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "avx512vnni",
                target_feature = "avx512dq"
            ))
        {
            eprintln!(
                "SKIP {tag}: avx512-feature build routes the out-of-scope \
                 vec_dot_q4_k_q8_k_avx512 dispatch arm"
            );
            return;
        }
        // Both the vnni and avx2 dispatch arms give 0.0; the scalar
        // arm gives 1.0.
        let expected = if bisected { 1.0f32 } else { 0.0 };
        let bpr = 3usize;
        let k = 768usize;
        let mut out = [0.0f32; 1];
        let table = init();
        unsafe {
            (table[TY_Q4K].vec_dot_q8k)(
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
            "{tag}: Q4K table slot produced {} (bisected={bisected})",
            out[0]
        );
        eprintln!("{tag}: Q4K table slot produced {expected} (bisected={bisected})");
    }

    /// Child half of `q4k_bisect_reaches_scalar_arm` (wave-1 step 8):
    /// fresh process so the table initializes with the parent-chosen
    /// environment. Under a plain full-suite run it asserts the DEFAULT
    /// arm (the AVX/VNNI dispatch) -- a live seam regression test.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn q4k_bisect_child() {
        q4k_bisect_child_check("q4k-bisect-child");
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn q4k_bisect_reaches_scalar_arm() {
        if !is_x86_avx2_fma() {
            eprintln!("SKIP: host lacks AVX2+FMA -- q4k bisect pair cannot run");
            return;
        }
        let exe = std::env::current_exe().expect("test binary path");
        let child_name = "ggml::kernel_table::tests::q4k_bisect_child";
        for (env_set, tag) in [(true, "bisected"), (false, "default")] {
            let mut cmd = std::process::Command::new(&exe);
            cmd.args(["--exact", child_name, "--nocapture", "--test-threads=1"]);
            if env_set {
                cmd.env("TEMPURA_NO_AVX2_Q4K", "1");
            } else {
                cmd.env_remove("TEMPURA_NO_AVX2_Q4K");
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
