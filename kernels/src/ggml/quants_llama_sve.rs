//! SVE translations of llama.cpp ggml/src/ggml-cpu/arch/arm/quants.c's
//! `__ARM_FEATURE_SVE` branches (issue #47 item c — the last open item of
//! the #47 NEON program; branch `neon-sve`).
//!
//! THE TOOLCHAIN CONSTRAINT (probed on gx10-d33b, pinned
//! nightly-2026-04-03): `core::arch::aarch64` on this pin has NO `sve`
//! module — only neon/mte/rand/prefetch (SVE intrinsics were never
//! stabilized into stdarch), and `vmmlaq_s32` is unstable
//! (`stdarch_neon_i8mm`, rust#117223). The kernels are therefore written as
//! inline `asm!` inside `#[target_feature(enable = "sve")]` fns — one
//! instruction per ACLE call of the C branch, transcribed against clang
//! 22's own codegen of the same C on the node. The transcription rules the
//! probe + reference dump established: AND/SUB (immediate) are destructive
//! (Zdn, Zdn, #imm), LSR (immediate) is 3-operand, SCVTF/FMLA take Pg/M
//! with Zdn accumulating, the predicated FP FADD is the 4-operand
//! destructive form (Zdn, Pg/M, Zm==Zdn, Za), FADDV's predicate takes no
//! element suffix, and SVE loads have no shifted-register offsets with
//! tiny immediate ranges (LD1RQB imm is a 16-multiple; LD1B imm spans
//! -8..7) — so every non-trivial offset is a derived base pointer or a
//! register offset, exactly as clang's own codegen does it.
//! Hard-coded z/p register names are used deliberately: the compiler cannot
//! allocate p-regs (no SVE codegen on the pin), and every z-reg the asm
//! touches is declared as an explicit `out("vN") _` operand so the NEON
//! allocator (which DOES overlap z-regs) cannot keep live values across
//! the asm-only call — the release battery caught this class before
//! landing (debug passed by luck, release corrupted results). Each such fn
//! is `#[inline(never)]` + asm-only.
//!
//! THE HARDWARE CONSTRAINT (the round's scoping fact, gx10-d33b dmesg):
//! "SVE: maximum available vector length 16 bytes per vector" — the GB10s'
//! SVE is 128-bit MAX on both core classes (X925 part 0xd85 cores 5-9/
//! 15-19, A725 part 0xd87 cores 0-4/10-14; `prctl(PR_SVE_SET_VL, 32)`
//! clamps to 16 even pinned to a X925; sysctl default = 16 bytes). Only
//! the C's `case 128:` bodies are gateable on real hardware here. **The
//! `case 256:`/`case 512:` bodies stay unported — fail-closed: ungated
//! code is worse than absent code** (revisit when 256-bit SVE hardware
//! enters the lab). `sve_arm_active()` dispatches to SVE only when SVE is
//! detected AND the thread's vector length is exactly 128 bits (`cntb ==
//! 16`); every other configuration falls through to the NEON+dotprod arm
//! unchanged. The VL is read once into a OnceLock: tempura never calls
//! `prctl(PR_SVE_SET_VL)`, so the VL is uniform across the pool's threads.
//!
//! Runtime detection: `is_aarch64_feature_detected!("sve")` (HWCAP-backed,
//! works on the pin — the same mechanism the NEON rounds use for
//! "dotprod"). `TEMPURA_NO_SVE=1` bisects to the NEON wrapper (which itself
//! bisects to the scalar generic via the existing `TEMPURA_NO_NEON_DOT`);
//! the OnceLock caching follows the vec_dot per-output-row call-rate
//! convention recorded in mul_mat.rs.
//!
//! THE NRC==2 MMLA TIERS (the 2026-12-26 redesign round, branch
//! `mmla-redesign`): the q4_K/q6_K nrc==2 entries carry TWO MMLA tiers —
//! the NEON-MMLA bodies (llama.cpp's own `#elif defined
//! (__ARM_FEATURE_MATMUL_INT8)` branches, @279ba5e94:2802/:3410 — stable
//! stdarch NEON except `vmmlaq_s32`, which rides one asm! block per chain,
//! the q4_1 pattern) and the SVE-MMLA case-128 bodies (this module's
//! originals). Tier order per the on-node exit table (gx10-d33b,
//! X925-pinned, k=4096/11008, the #47 comment): **NEON-MMLA first** —
//! q4_K 1.25–1.27x and q6_K 1.56–1.59x vs the 4x-nrc1 route, against the
//! SVE tier's 0.82–0.86x / 1.17x; `TEMPURA_NO_NEON_MMLA=1` drops the
//! NEON tier (SVE-MMLA attribution), `TEMPURA_NO_SVE=1` the SVE tier,
//! `TEMPURA_NO_MMLA=1` the whole tile. The mul_mat_q seam batches
//! Q4_0/Q4_1/Q4K/Q6K by default — Q4K re-enabled by the same table (the
//! interim default-off after the SVE-MMLA 0.89x is superseded).
//!
//! Numerics: the SVE bodies carry llama.cpp's own SVE-vs-generic
//! reassociation (per-block-pair fused FMLA into 4-lane f32 accumulators +
//! one final FADDV lane fold, vs the generic's sequential per-block adds) —
//! integer-exact in the quantized domain, the standing 1e-4 reassociation
//! band class, measured per kernel by the in-file tests (16 seed draws).
//!
//! Correctness ground truth: `quants_llama_generic.rs` (llama.cpp quants.c
//! scalar reference — the twin the ScalarVecDotRegistry rows anchor
//! bit-exact vs ggml's C vectors) + the tests-ggml C-vector crossval arms
//! in this module's `crossval` mod, which run the RAW SVE kernel against
//! ggml's own generated dots (band/ulps-asserted: the SVE reassociation
//! class is real, unlike the scalar registry's bit-exact class).

use super::blocks::*;
use super::helpers::f16_to_f32;

const QK_K: usize = 256;

/// Is the MMLA (nrc==2) arm active? FEAT_I8MM (SMMLA), OnceLock-cached
/// per the vec_dot per-row-call-rate convention. `TEMPURA_NO_MMLA=1`
/// bisects to the per-dot path (the nrc==1 wrapper chain).
fn mmla_arm_active() -> bool {
    static MMLA_ARM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *MMLA_ARM.get_or_init(|| {
        std::arch::is_aarch64_feature_detected!("i8mm") && std::env::var("TEMPURA_NO_MMLA").is_err()
    })
}

/// The mul_mat 2x2 batching seam's gate (pub wrapper — the seam lives in
/// mul_mat.rs; the same OnceLock backs both).
pub fn mmla_batching_active() -> bool {
    mmla_arm_active()
}

/// Is the SVE (VL=128) arm active on this machine? OnceLock-cached: the
/// wrappers run per output row, and a per-call env read would hold the
/// global environ lock (the NEON_DOT measurement). VL assumption: uniform
/// across threads (tempura never changes it; see the module docs).
fn sve_arm_active() -> bool {
    static SVE_ARM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SVE_ARM.get_or_init(|| {
        std::arch::is_aarch64_feature_detected!("sve")
            && std::env::var("TEMPURA_NO_SVE").is_err()
            && unsafe { sve_cntb() } == 16
    })
}

/// `cntb` — the thread's SVE vector length in bytes (16 = 128 bits).
#[target_feature(enable = "sve")]
#[inline(never)]
unsafe fn sve_cntb() -> usize {
    let n: u64;
    unsafe {
        core::arch::asm!("cntb {n}", n = out(reg) n);
    }
    n as usize
}

// -- ggml_vec_dot_q4_0_q8_0 -- arm/quants.c ggml_vec_dot_q4_0_q8_0 (SVE, case 128) --

/// SVE kernel, `vector_length == 128`. Direct translation of llama.cpp
/// arch/arm/quants.c `#if defined(__ARM_FEATURE_SVE)` `case 128:` branch of
/// `ggml_vec_dot_q4_0_q8_0` (@279ba5e94).
///
/// THE C'S CROSSED-NAME TRAP (recorded for the next translator): the C's
/// `case 128:` body names are crossed in PAIRS — `qx0ls = qx0h - 8` /
/// `qy0l = y0->qs + 16` — so the net pairing is still the standard
/// `(lo-8)·y[0..16] + (hi-8)·y[16..32]`. This asm pairs by semantics.
///
/// Per block pair: the two 16-byte qs planes load replicated (LD1RQB),
/// split lo/hi nibbles, subtract 8, and SDOT against the y halves into a
/// fresh zeroed i32 accumulator (exact integer, 2 SDOT chains); one SCVTF
/// + one fused FMLA per block scales by `x->d * y->d` (f16 loads + FCVT +
/// FMUL inside the loop, as the C). The tail (odd last block) runs the
/// C's own scalar epilogue in Rust.
#[target_feature(enable = "sve")]
#[inline(never)]
unsafe fn ggml_vec_dot_q4_0_q8_0_sve_vl128(n: usize, x: &[BlockQ4_0], y: &[BlockQ8_0]) -> f32 {
    let nb = n / 32;
    let pairs = nb / 2;
    let mut sumf = 0.0f32;
    if pairs > 0 {
        let s: f32;
        unsafe {
            core::arch::asm!(
                // sumv0/sumv1: 4-lane f32 accumulators; p0 activates the 4
                // f32 lanes (svptrue_pat_b32(SV_VL4) at VL=128 = all lanes).
                "mov z0.s, #0",
                "mov z1.s, #0",
                "ptrue p0.s, vl4",
                "ptrue p1.b",
                "ptrue p2.s",
                "mov x16, #16",                     // the +16 offset register (ld1b imm range is -8..7)
                "mov x10, {x}",
                "mov x11, {y}",
                "mov x9, {np}",
                // block-pair loop (ib += 2, strict pairs — the C's for(; ib+1 < nb))
                "2:",
                // derived per-load bases (ld1rqb imm must be a 16-multiple;
                // ld1b imm range -8..7 — so all non-trivial offsets are
                // register-based, exactly as clang's codegen does)
                "add x12, x10, #2",                 // x0->qs
                "add x13, x10, #20",                // x1->qs
                "add x14, x11, #2",                 // y0->qs
                "add x15, x11, #36",                // y1->qs
                // -- x0/y0 --
                "ld1rqb {{z2.b}}, p1/z, [x12]",     // qx0r: x0->qs replicated
                "ld1b {{z8.b}}, p1/z, [x14]",       // y0->qs[0..16]
                "ld1b {{z9.b}}, p1/z, [x14, x16]",  // y0->qs[16..32]
                "lsr z5.b, z2.b, #4",               // hi nibbles
                "and z2.b, z2.b, #0xf",             // lo nibbles (destructive)
                "sub z2.b, z2.b, #8",
                "sub z5.b, z5.b, #8",
                "mov z12.s, #0",                    // fresh sdot accumulator (svdup_n_s32(0))
                "sdot z12.s, z2.b, z8.b",           // (lo-8) · y[0..16]
                "sdot z12.s, z5.b, z9.b",           // (hi-8) · y[16..32]
                "scvtf z12.s, p0/m, z12.s",
                "ldur h20, [x10]",                  // x0->d (f16)
                "ldur h21, [x11]",                  // y0->d (f16)
                "fcvt s20, h20",
                "fcvt s21, h21",
                "fmul s22, s20, s21",
                "dup z13.s, z22.s[0]",              // broadcast d*d1 (the svmla_n scalar)
                "fmla z0.s, p0/m, z12.s, z13.s",    // sumv0 += cvt(intsum) * (d*d1) — fused
                // -- x1/y1 --
                "ld1rqb {{z3.b}}, p1/z, [x13]",
                "ld1b {{z10.b}}, p1/z, [x15]",
                "ld1b {{z11.b}}, p1/z, [x15, x16]",
                "lsr z6.b, z3.b, #4",
                "and z3.b, z3.b, #0xf",
                "sub z3.b, z3.b, #8",
                "sub z6.b, z6.b, #8",
                "mov z14.s, #0",
                "sdot z14.s, z3.b, z10.b",
                "sdot z14.s, z6.b, z11.b",
                "scvtf z14.s, p0/m, z14.s",
                "ldur h23, [x10, #18]",
                "ldur h24, [x11, #34]",
                "fcvt s23, h23",
                "fcvt s24, h24",
                "fmul s25, s23, s24",
                "dup z15.s, z25.s[0]",
                "fmla z1.s, p0/m, z14.s, z15.s",
                // advance (SVE loads take no shifted reg+reg; bases walk)
                "add x10, x10, #36",                // 2 * sizeof(BlockQ4_0) = 36
                "add x11, x11, #68",                // 2 * sizeof(BlockQ8_0) = 68
                "sub x9, x9, #1",
                "cbnz x9, 2b",
                // sumf = svaddv(svptrue_b32(), sumv0 + sumv1) — the SVE FP
                // ADD is the 4-operand predicated form (Zdn, Pg/M, Zm, Za)
                "fadd z0.s, p2/m, z0.s, z1.s",
                "faddv s26, p2, z0.s",
                "fmov {o:w}, s26",
                x = in(reg) x.as_ptr(),
                y = in(reg) y.as_ptr(),
                np = in(reg) pairs,
                o = out(reg) s,
                out("x9") _,
                out("x10") _,
                out("x11") _,
                out("x12") _,
                out("x13") _,
                out("x14") _,
                out("x15") _,
                out("x16") _,
                // The hard-coded z-regs overlap the NEON v-regs the
                // compiler DOES allocate: without these declarations the
                // release optimizer keeps live NEON values across this
                // asm-only call and the kernel smashes them (debug passed
                // by luck; release corrupted results + caller state —
                // caught by the release battery, the round-2 lesson).
                // v7/v16-v19/v27-v31 stay untouched by the asm.
                out("v0") _,
                out("v1") _,
                out("v2") _,
                out("v3") _,
                out("v4") _,
                out("v5") _,
                out("v6") _,
                out("v8") _,
                out("v9") _,
                out("v10") _,
                out("v11") _,
                out("v12") _,
                out("v13") _,
                out("v14") _,
                out("v15") _,
                out("v20") _,
                out("v21") _,
                out("v22") _,
                out("v23") _,
                out("v24") _,
                out("v25") _,
                out("v26") _,
            );
        }
        sumf = s;
    }
    // the C's scalar epilogue: the odd tail block
    if nb % 2 == 1 {
        let ib = nb - 1;
        let mut sumi0 = 0i32;
        let mut sumi1 = 0i32;
        for j in 0..16 {
            let v0 = (x[ib].qs[j] & 0x0F) as i32 - 8;
            let v1 = (x[ib].qs[j] >> 4) as i32 - 8;
            sumi0 += v0 * y[ib].qs[j] as i32;
            sumi1 += v1 * y[ib].qs[j + 16] as i32;
        }
        sumf += (sumi0 + sumi1) as f32 * f16_to_f32(x[ib].d) * f16_to_f32(y[ib].d);
    }
    sumf
}

/// Arch entry point: SVE (VL=128) → the NEON wrapper (its own dotprod
/// detection + generic fallback apply unchanged). `TEMPURA_NO_SVE=1`
/// bisects to the NEON arm.
pub unsafe fn ggml_vec_dot_q4_0_q8_0(n: usize, x: &[BlockQ4_0], y: &[BlockQ8_0]) -> f32 {
    assert_eq!(n % 32, 0);
    if sve_arm_active() {
        unsafe { ggml_vec_dot_q4_0_q8_0_sve_vl128(n, x, y) }
    } else {
        unsafe { super::quants_llama_neon::ggml_vec_dot_q4_0_q8_0(n, x, y) }
    }
}

// -- ggml_vec_dot_q8_0_q8_0 -- arm/quants.c ggml_vec_dot_q8_0_q8_0 (SVE, case 128) --

/// SVE kernel, `vector_length == 128`. Direct translation of llama.cpp
/// arch/arm/quants.c `ggml_vec_dot_q8_0_q8_0`'s `#if defined(__ARM_FEATURE_SVE)`
/// `case 128:` branch (@279ba5e94). Same accumulation shape as the q4_0 SVE
/// kernel (two 4-lane f32 accumulators, one fused FMLA per block, FADDV
/// fold) minus the nibble decode: the qs halves SDOT directly (ph16 loads,
/// pl16 = SV_VL4/b32 accumulate, exactly the C's predicates).
#[target_feature(enable = "sve")]
#[inline(never)]
unsafe fn ggml_vec_dot_q8_0_q8_0_sve_vl128(n: usize, x: &[BlockQ8_0], y: &[BlockQ8_0]) -> f32 {
    let nb = n / 32;
    let pairs = nb / 2;
    let mut sumf = 0.0f32;
    if pairs > 0 {
        let s: f32;
        unsafe {
            core::arch::asm!(
                "mov z0.s, #0",
                "mov z1.s, #0",
                "ptrue p0.b, vl16",                // ph16: the 16-int8 load lanes
                "ptrue p1.s, vl4",                 // pl16: the 4-f32 accumulate lanes
                "mov x16, #16",
                "mov x10, {x}",
                "mov x11, {y}",
                "mov x9, {np}",
                "2:",
                "add x12, x10, #2",                // x0->qs
                "add x13, x10, #36",               // x1->qs
                "add x14, x11, #2",                // y0->qs
                "add x15, x11, #36",               // y1->qs
                // -- x0/y0 --
                "ld1b {{z2.b}}, p0/z, [x12]",
                "ld1b {{z3.b}}, p0/z, [x12, x16]",
                "ld1b {{z8.b}}, p0/z, [x14]",
                "ld1b {{z9.b}}, p0/z, [x14, x16]",
                "mov z12.s, #0",
                "sdot z12.s, z2.b, z8.b",
                "sdot z12.s, z3.b, z9.b",
                "scvtf z12.s, p1/m, z12.s",
                "ldur h20, [x10]",
                "ldur h21, [x11]",
                "fcvt s20, h20",
                "fcvt s21, h21",
                "fmul s22, s20, s21",
                "dup z13.s, z22.s[0]",
                "fmla z0.s, p1/m, z12.s, z13.s",
                // -- x1/y1 --
                "ld1b {{z4.b}}, p0/z, [x13]",
                "ld1b {{z5.b}}, p0/z, [x13, x16]",
                "ld1b {{z10.b}}, p0/z, [x15]",
                "ld1b {{z11.b}}, p0/z, [x15, x16]",
                "mov z14.s, #0",
                "sdot z14.s, z4.b, z10.b",
                "sdot z14.s, z5.b, z11.b",
                "scvtf z14.s, p1/m, z14.s",
                "ldur h23, [x10, #34]",
                "ldur h24, [x11, #34]",
                "fcvt s23, h23",
                "fcvt s24, h24",
                "fmul s25, s23, s24",
                "dup z15.s, z25.s[0]",
                "fmla z1.s, p1/m, z14.s, z15.s",
                "add x10, x10, #68",               // 2 * sizeof(BlockQ8_0)
                "add x11, x11, #68",
                "sub x9, x9, #1",
                "cbnz x9, 2b",
                // sumf = svaddv(pl16, sumv0 + sumv1)
                "fadd z0.s, p1/m, z0.s, z1.s",
                "faddv s26, p1, z0.s",
                "fmov {o:w}, s26",
                x = in(reg) x.as_ptr(),
                y = in(reg) y.as_ptr(),
                np = in(reg) pairs,
                o = out(reg) s,
                out("x9") _,
                out("x10") _,
                out("x11") _,
                out("x12") _,
                out("x13") _,
                out("x14") _,
                out("x15") _,
                out("x16") _,
                // every z-reg the asm touches, in its NEON v-reg identity
                // (see the q4_0 kernel's comment for the class)
                out("v0") _,
                out("v1") _,
                out("v2") _,
                out("v3") _,
                out("v4") _,
                out("v5") _,
                out("v8") _,
                out("v9") _,
                out("v10") _,
                out("v11") _,
                out("v12") _,
                out("v13") _,
                out("v14") _,
                out("v15") _,
                out("v20") _,
                out("v21") _,
                out("v22") _,
                out("v23") _,
                out("v24") _,
                out("v25") _,
                out("v26") _,
            );
        }
        sumf = s;
    }
    // the C's scalar epilogue: the odd tail block
    if nb % 2 == 1 {
        let ib = nb - 1;
        let mut sumi = 0i32;
        for j in 0..32 {
            sumi += x[ib].qs[j] as i32 * y[ib].qs[j] as i32;
        }
        sumf += sumi as f32 * (f16_to_f32(x[ib].d) * f16_to_f32(y[ib].d));
    }
    sumf
}

/// Arch entry point: SVE (VL=128) → the NEON wrapper. `TEMPURA_NO_SVE=1`
/// bisects to the NEON arm.
pub unsafe fn ggml_vec_dot_q8_0_q8_0(n: usize, x: &[BlockQ8_0], y: &[BlockQ8_0]) -> f32 {
    assert_eq!(n % 32, 0);
    if sve_arm_active() {
        unsafe { ggml_vec_dot_q8_0_q8_0_sve_vl128(n, x, y) }
    } else {
        unsafe { super::quants_llama_neon::ggml_vec_dot_q8_0_q8_0(n, x, y) }
    }
}

// -- ggml_vec_dot_q5_0_q8_0 -- arm/quants.c ggml_vec_dot_q5_0_q8_0 (SVE, case 128) --

/// SVE kernel, `vector_length == 128`. Direct translation of llama.cpp
/// arch/arm/quants.c `ggml_vec_dot_q5_0_q8_0`'s `__ARM_FEATURE_SVE`
/// `case 128:` branch (@279ba5e94).
///
/// THE 5TH-BIT TRICK (the `load_as_svbool` helper, :926): the qh bit-plane
/// loads DIRECTLY into a predicate register (`ldr p, [x]` — at VL=128 a
/// predicate is exactly 2 bytes = the 16 one-bit lanes), then
/// `svdup_n_s8_z(svnot_b_z(p16, qh_pred), 0x10)` builds the 0x10-subtract
/// plane (16 where the bit is CLEAR), and the plain SUB applies it. The C's
/// NEON branch needs the table_b2b_1 LUT expansion for the same result —
/// the predicate form is the SVE-specific win.
#[target_feature(enable = "sve")]
#[inline(never)]
unsafe fn ggml_vec_dot_q5_0_q8_0_sve_vl128(n: usize, x: &[BlockQ5_0], y: &[BlockQ8_0]) -> f32 {
    let nb = n / 32;
    let pairs = nb / 2;
    let mut sumf = 0.0f32;
    if pairs > 0 {
        let s: f32;
        unsafe {
            core::arch::asm!(
                "mov z0.s, #0",
                "mov z1.s, #0",
                "ptrue p0.b, vl16",                // p16: the 16-int8 lanes
                "ptrue p1.s, vl4",                 // p4: the 4-f32 lanes
                "mov x16, #16",                    // the +16 offset register
                "mov x17, #-38",                   // x0->qs offset (pair-end base)
                "mov x10, {x}",
                "mov x11, {y}",
                "add x10, x10, #44",               // x pair-END base (2 * 22)
                "add x11, x11, #68",               // y pair-END base
                "mov x9, {np}",
                "2:",
                // -- the qh predicates (load_as_svbool = ldr p, [x]) --
                "add x12, x10, #-42",              // x0->qh
                "add x13, x12, #2",                // x0->qh + 2
                "add x14, x10, #-20",              // x1->qh
                "add x15, x14, #2",                // x1->qh + 2
                "ldr p3, [x12]",
                "ldr p4, [x13]",
                "ldr p5, [x14]",
                "ldr p7, [x15]",
                // -- x qs planes (ld1rqb: x0 via register offset, x1 imm) --
                "ld1rqb {{z2.b}}, p0/z, [x10, x17]",   // x0->qs
                "ld1rqb {{z3.b}}, p0/z, [x10, #-16]",  // x1->qs
                // nibble split
                "lsr z5.b, z2.b, #4",                  // hi0
                "and z2.b, z2.b, #0xf",                // lo0 (destructive)
                "lsr z4.b, z3.b, #4",                  // hi1
                "and z3.b, z3.b, #0xf",                // lo1
                // -- the 5th-bit subtract planes --
                // qxlf = lo - 0x10·(qh_bit == 0), via NOT-pred + DUP #16
                "not p6.b, p0/z, p3.b",
                "mov z6.b, p6/z, #16",
                "sub z2.b, z2.b, z6.b",                // qx0lf
                "not p6.b, p0/z, p4.b",
                "mov z6.b, p6/z, #16",
                "sub z5.b, z5.b, z6.b",                // qx0hf
                "not p6.b, p0/z, p5.b",
                "mov z6.b, p6/z, #16",
                "sub z3.b, z3.b, z6.b",                // qx1lf
                "not p6.b, p0/z, p7.b",
                "mov z6.b, p6/z, #16",
                "sub z4.b, z4.b, z6.b",                // qx1hf
                // -- y halves --
                "add x12, x11, #-66",                  // y0->qs
                "ld1b {{z8.b}}, p0/z, [x12]",
                "ld1b {{z9.b}}, p0/z, [x12, x16]",
                "add x12, x11, #-32",                  // y1->qs
                "ld1b {{z10.b}}, p0/z, [x12]",
                "ld1b {{z11.b}}, p0/z, [x12, x16]",
                // -- x0 dot --
                "mov z12.s, #0",
                "sdot z12.s, z2.b, z8.b",
                "sdot z12.s, z5.b, z9.b",
                "scvtf z12.s, p1/m, z12.s",
                "ldur h20, [x10, #-44]",               // x0->d
                "ldur h21, [x11, #-68]",               // y0->d
                "fcvt s20, h20",
                "fcvt s21, h21",
                "fmul s22, s20, s21",
                "dup z13.s, z22.s[0]",
                "fmla z0.s, p1/m, z12.s, z13.s",
                // -- x1 dot --
                "mov z14.s, #0",
                "sdot z14.s, z3.b, z10.b",
                "sdot z14.s, z4.b, z11.b",
                "scvtf z14.s, p1/m, z14.s",
                "ldur h23, [x10, #-22]",               // x1->d
                "ldur h24, [x11, #-34]",               // y1->d
                "fcvt s23, h23",
                "fcvt s24, h24",
                "fmul s25, s23, s24",
                "dup z15.s, z25.s[0]",
                "fmla z1.s, p1/m, z14.s, z15.s",
                // advance (bases are pair-END pointers)
                "add x10, x10, #44",
                "add x11, x11, #68",
                "sub x9, x9, #1",
                "cbnz x9, 2b",
                // sumf = svaddv(p4, sumv0 + sumv1)
                "fadd z0.s, p1/m, z0.s, z1.s",
                "faddv s26, p1, z0.s",
                "fmov {o:w}, s26",
                x = in(reg) x.as_ptr(),
                y = in(reg) y.as_ptr(),
                np = in(reg) pairs,
                o = out(reg) s,
                out("x9") _,
                out("x10") _,
                out("x11") _,
                out("x12") _,
                out("x13") _,
                out("x14") _,
                out("x15") _,
                out("x16") _,
                out("x17") _,
                // every z-reg the asm touches, in its NEON v-reg identity
                // (see the q4_0 kernel's comment for the class)
                out("v0") _,
                out("v1") _,
                out("v2") _,
                out("v3") _,
                out("v4") _,
                out("v5") _,
                out("v6") _,
                out("v8") _,
                out("v9") _,
                out("v10") _,
                out("v11") _,
                out("v12") _,
                out("v13") _,
                out("v14") _,
                out("v15") _,
                out("v20") _,
                out("v21") _,
                out("v22") _,
                out("v23") _,
                out("v24") _,
                out("v25") _,
                out("v26") _,
            );
        }
        sumf = s;
    }
    // the C's scalar epilogue: the odd tail block (note the C's op order:
    // (dx*dy) * sumi — the product first, unlike the q4_0 tail)
    if nb % 2 == 1 {
        let ib = nb - 1;
        let mut qh = 0u32;
        unsafe {
            std::ptr::copy_nonoverlapping(x[ib].qh.as_ptr(), &mut qh as *mut u32 as *mut u8, 4);
        }
        let mut sumi0 = 0i32;
        let mut sumi1 = 0i32;
        for j in 0..16 {
            let xh_0 = (((qh & (1u32 << j)) >> j) << 4) as u8;
            let xh_1 = ((qh & (1u32 << (j + 16))) >> (j + 12)) as u8;
            let x0 = (((x[ib].qs[j] & 0x0F) | xh_0) as i8).wrapping_sub(16) as i32;
            let x1 = (((x[ib].qs[j] >> 4) | xh_1) as i8).wrapping_sub(16) as i32;
            sumi0 += x0 * y[ib].qs[j] as i32;
            sumi1 += x1 * y[ib].qs[j + 16] as i32;
        }
        sumf += (f16_to_f32(x[ib].d) * f16_to_f32(y[ib].d)) * (sumi0 + sumi1) as f32;
    }
    sumf
}

/// Arch entry point: SVE (VL=128) → the NEON wrapper. `TEMPURA_NO_SVE=1`
/// bisects to the NEON arm.
pub unsafe fn ggml_vec_dot_q5_0_q8_0(n: usize, x: &[BlockQ5_0], y: &[BlockQ8_0]) -> f32 {
    assert_eq!(n % 32, 0);
    if sve_arm_active() {
        unsafe { ggml_vec_dot_q5_0_q8_0_sve_vl128(n, x, y) }
    } else {
        unsafe { super::quants_llama_neon::ggml_vec_dot_q5_0_q8_0(n, x, y) }
    }
}

// -- ggml_vec_dot_q5_1_q8_1 -- arm/quants.c ggml_vec_dot_q5_1_q8_1 (SVE, case 128) --

/// SVE kernel, `vector_length == 128`. Direct translation of llama.cpp
/// arch/arm/quants.c `ggml_vec_dot_q5_1_q8_1`'s `__ARM_FEATURE_SVE`
/// `case 128:` branch (@279ba5e94). The 5th-bit plane is the q5_0 trick's
/// OR-form (q5_1 values are UNSIGNED: the plane is 0x10 WHERE the bit is
/// set — `svdup_n_s8_z(qhl_pred, 0x10)`, no NOT — and ORs into the nibble;
/// the SVE2 unpredicated ORR at .d width, exactly as clang emits). The
/// m*s min terms accumulate in scalar f32 registers across the loop
/// (summs0/summs1) and add once at the end, exactly the C.
#[target_feature(enable = "sve")]
#[inline(never)]
unsafe fn ggml_vec_dot_q5_1_q8_1_sve_vl128(n: usize, x: &[BlockQ5_1], y: &[BlockQ8_1]) -> f32 {
    let nb = n / 32;
    let pairs = nb / 2;
    let mut sumf = 0.0f32;
    if pairs > 0 {
        let s: f32;
        unsafe {
            core::arch::asm!(
                "mov z0.s, #0",
                "mov z1.s, #0",
                "movi v27.2d, #0",                // summs0 (scalar s27)
                "movi v28.2d, #0",                // summs1 (scalar s28)
                "ptrue p0.b, vl16",               // p16: the 16-int8 lanes
                "ptrue p1.s, vl4",                // p4: the 4-f32 lanes
                "mov x16, #16",
                "mov x17, #-40",                  // x0->qs offset (pair-end base)
                "mov x18, #-16",                  // x1->qs offset
                "mov x10, {x}",
                "mov x11, {y}",
                "add x10, x10, #48",              // x pair-END base (2 * 24)
                "add x11, x11, #72",              // y pair-END base (2 * 36)
                "mov x9, {np}",
                "2:",
                // -- the m*s min terms (scalar f32 accumulators) --
                "ldur h20, [x10, #-46]",          // x0->m
                "ldur h21, [x11, #-70]",          // y0->s
                "fcvt s20, h20",
                "fcvt s21, h21",
                "fmul s20, s20, s21",
                "fadd s27, s27, s20",
                "ldur h22, [x10, #-22]",          // x1->m
                "ldur h23, [x11, #-34]",          // y1->s
                "fcvt s22, h22",
                "fcvt s23, h23",
                "fmul s22, s22, s23",
                "fadd s28, s28, s22",
                // -- the qh predicates --
                "add x12, x10, #-44",             // x0->qh
                "add x13, x12, #2",               // x0->qh + 2
                "add x14, x10, #-20",             // x1->qh
                "ldr p3, [x12]",
                "ldr p4, [x13]",
                "add x13, x14, #2",               // x1->qh + 2
                "ldr p5, [x14]",
                "ldr p7, [x13]",
                // -- x qs planes (both via register offsets) --
                "ld1rqb {{z2.b}}, p0/z, [x10, x17]",   // x0->qs
                "ld1rqb {{z3.b}}, p0/z, [x10, x18]",   // x1->qs
                // nibble split
                "lsr z5.b, z2.b, #4",                  // hi0
                "and z2.b, z2.b, #0xf",                // lo0 (destructive)
                "lsr z4.b, z3.b, #4",                  // hi1
                "and z3.b, z3.b, #0xf",                // lo1
                // -- the 5th-bit OR planes (0x10 where the bit IS set) --
                "mov z6.b, p3/z, #16",
                "orr z2.d, z2.d, z6.d",                // qx0lf
                "mov z6.b, p4/z, #16",
                "orr z5.d, z5.d, z6.d",                // qx0hf
                "mov z6.b, p5/z, #16",
                "orr z3.d, z3.d, z6.d",                // qx1lf
                "mov z6.b, p7/z, #16",
                "orr z4.d, z4.d, z6.d",                // qx1hf
                // -- y halves --
                "add x12, x11, #-68",                  // y0->qs
                "ld1b {{z8.b}}, p0/z, [x12]",
                "ld1b {{z9.b}}, p0/z, [x12, x16]",
                "add x12, x11, #-32",                  // y1->qs
                "ld1b {{z10.b}}, p0/z, [x12]",
                "ld1b {{z11.b}}, p0/z, [x12, x16]",
                // -- x0 dot --
                "mov z12.s, #0",
                "sdot z12.s, z2.b, z8.b",
                "sdot z12.s, z5.b, z9.b",
                "scvtf z12.s, p1/m, z12.s",
                "ldur h20, [x10, #-48]",               // x0->d
                "ldur h21, [x11, #-72]",               // y0->d
                "fcvt s20, h20",
                "fcvt s21, h21",
                "fmul s22, s20, s21",
                "dup z13.s, z22.s[0]",
                "fmla z0.s, p1/m, z12.s, z13.s",
                // -- x1 dot --
                "mov z14.s, #0",
                "sdot z14.s, z3.b, z10.b",
                "sdot z14.s, z4.b, z11.b",
                "scvtf z14.s, p1/m, z14.s",
                "ldur h23, [x10, #-24]",               // x1->d
                "ldur h24, [x11, #-36]",               // y1->d
                "fcvt s23, h23",
                "fcvt s24, h24",
                "fmul s25, s23, s24",
                "dup z15.s, z25.s[0]",
                "fmla z1.s, p1/m, z14.s, z15.s",
                // advance (bases are pair-END pointers)
                "add x10, x10, #48",
                "add x11, x11, #72",
                "sub x9, x9, #1",
                "cbnz x9, 2b",
                // sumf = svaddv(p4, sumv0 + sumv1) + summs0 + summs1
                "fadd z0.s, p1/m, z0.s, z1.s",
                "faddv s26, p1, z0.s",
                "fadd s26, s26, s27",
                "fadd s26, s26, s28",
                "fmov {o:w}, s26",
                x = in(reg) x.as_ptr(),
                y = in(reg) y.as_ptr(),
                np = in(reg) pairs,
                o = out(reg) s,
                out("x9") _,
                out("x10") _,
                out("x11") _,
                out("x12") _,
                out("x13") _,
                out("x14") _,
                out("x16") _,
                out("x17") _,
                out("x18") _,
                // every z-reg the asm touches, in its NEON v-reg identity
                // (see the q4_0 kernel's comment for the class)
                out("v0") _,
                out("v1") _,
                out("v2") _,
                out("v3") _,
                out("v4") _,
                out("v5") _,
                out("v6") _,
                out("v8") _,
                out("v9") _,
                out("v10") _,
                out("v11") _,
                out("v12") _,
                out("v13") _,
                out("v14") _,
                out("v15") _,
                out("v20") _,
                out("v21") _,
                out("v22") _,
                out("v23") _,
                out("v24") _,
                out("v25") _,
                out("v26") _,
                out("v27") _,
                out("v28") _,
            );
        }
        sumf = s;
    }
    // the C's scalar epilogue: the odd tail block
    if nb % 2 == 1 {
        let ib = nb - 1;
        let mut qh = 0u32;
        unsafe {
            std::ptr::copy_nonoverlapping(x[ib].qh.as_ptr(), &mut qh as *mut u32 as *mut u8, 4);
        }
        let mut sumi0 = 0i32;
        let mut sumi1 = 0i32;
        for j in 0..16 {
            let xh_0 = (((qh >> j) << 4) & 0x10) as u8;
            let xh_1 = ((qh >> (j + 12)) & 0x10) as u8;
            let x0 = ((x[ib].qs[j] & 0xF) | xh_0) as i32;
            let x1 = ((x[ib].qs[j] >> 4) | xh_1) as i32;
            sumi0 += x0 * y[ib].qs[j] as i32;
            sumi1 += x1 * y[ib].qs[j + 16] as i32;
        }
        sumf += (f16_to_f32(x[ib].d) * f16_to_f32(y[ib].d)) * (sumi0 + sumi1) as f32
            + f16_to_f32(x[ib].m) * f16_to_f32(y[ib].s);
    }
    sumf
}

/// Arch entry point: SVE (VL=128) → the NEON wrapper. `TEMPURA_NO_SVE=1`
/// bisects to the NEON arm.
pub unsafe fn ggml_vec_dot_q5_1_q8_1(n: usize, x: &[BlockQ5_1], y: &[BlockQ8_1]) -> f32 {
    assert_eq!(n % 32, 0);
    if sve_arm_active() {
        unsafe { ggml_vec_dot_q5_1_q8_1_sve_vl128(n, x, y) }
    } else {
        unsafe { super::quants_llama_neon::ggml_vec_dot_q5_1_q8_1(n, x, y) }
    }
}

// -- ggml_vec_dot_q2_K_q8_K -- arm/quants.c ggml_vec_dot_q2_K_q8_K (SVE, case 128) --

/// SVE kernel, `vector_length == 128`. Direct translation of llama.cpp
/// arch/arm/quants.c `ggml_vec_dot_q2_K_q8_K`'s `__ARM_FEATURE_SVE`
/// `case 128:` branch (@279ba5e94) — the K-family template.
///
/// Per block (no pairing): the 16 scale/min nibbles load WIDENED
/// (`ld1b {z.s}` — 4 bytes zero-extended to 4 i32 lanes, one load per
/// scale word), the mins are the >>4 halves and the scales the &0xf halves
/// of the SAME loaded vector (the C reloads per use; loading once is
/// load-idempotent and halves the scale traffic). The bsums load
/// sign-widened (`ld1sh {z.s}`). The min term folds into the f32
/// accumulator FIRST (one fused FMLA per block with the negated-dmin
/// broadcast), then 16 integer sub-dots accumulate into ONE i32
/// accumulator through `SDOT` + predicated integer `MLA` (each scaled by
/// its own broadcast scale lane), and one final SCVTF + fused FMLA applies
/// d. The q8 walker advances 16 bytes per sub-dot exactly as the C's
/// `q8_sv += 16`.
#[target_feature(enable = "sve")]
#[inline(never)]
unsafe fn ggml_vec_dot_q2_k_q8_k_sve_vl128(n: usize, x: &[BlockQ2K], y: &[BlockQ8K]) -> f32 {
    let nb = n / QK_K;
    let s: f32;
    unsafe {
        core::arch::asm!(
            "mov z0.s, #0",                    // acc_sum (f32)
            "ptrue p0.s",                      // all-true b32 (the C's svptrue_b32)
            "ptrue p1.b",                      // all-true b8
            "mov x10, {x}",
            "mov x11, {y}",
            "mov x9, {nb}",
            "2:",
            // -- scales/mins: one widened load per scale word --
            "mov x13, x10",                    // sc walker (BlockQ2K.scales @ 0)
            "ld1b {{z16.s}}, p0/z, [x13]",
            "add x13, x13, #4",
            "ld1b {{z14.s}}, p0/z, [x13]",
            "add x13, x13, #4",
            "ld1b {{z17.s}}, p0/z, [x13]",
            "add x13, x13, #4",
            "ld1b {{z15.s}}, p0/z, [x13]",
            // mins (>>4) and scales (&0xf) from each
            "lsr z19.s, z16.s, #4",
            "and z16.s, z16.s, #0xf",
            "lsr z20.s, z14.s, #4",
            "and z14.s, z14.s, #0xf",
            "lsr z21.s, z17.s, #4",
            "and z17.s, z17.s, #0xf",
            "lsr z22.s, z15.s, #4",
            "and z15.s, z15.s, #0xf",
            // -- bsums (sign-widened; BlockQ8K.bsums @ 260) --
            "add x13, x11, #260",
            "ld1sh {{z23.s}}, p0/z, [x13]",
            "add x13, x13, #8",
            "ld1sh {{z24.s}}, p0/z, [x13]",
            "add x13, x13, #8",
            "ld1sh {{z25.s}}, p0/z, [x13]",
            "add x13, x13, #8",
            "ld1sh {{z26.s}}, p0/z, [x13]",
            // s0 = mins_1*bsums_1 + mins_2*bsums_2; s1 = mins_3*bsums_3 + mins_4*bsums_4
            "mov z6.s, #0",
            "mla z6.s, p0/m, z19.s, z23.s",
            "mla z6.s, p0/m, z20.s, z24.s",
            "mov z7.s, #0",
            "mla z7.s, p0/m, z21.s, z25.s",
            "mla z7.s, p0/m, z22.s, z26.s",
            // temp = cvt(s0 + s1)
            "add z6.s, z7.s, z6.s",
            "scvtf z6.s, p0/m, z6.s",
            // -- d / dmin broadcasts --
            "ldr s20, [x11]",                  // y[i].d (f32)
            "ldur h21, [x10, #80]",            // x[i].d (f16)
            "fcvt s21, h21",
            "fmul s20, s20, s21",
            "dup z27.s, z20.s[0]",             // d_broad
            "ldr s22, [x11]",
            "fneg s22, s22",
            "ldur h23, [x10, #82]",            // x[i].dmin (f16)
            "fcvt s23, h23",
            "fmul s22, s22, s23",
            "dup z28.s, z22.s[0]",             // dmin_broad (negated)
            // acc_sum += temp * dmin_broad (the MIN term, fused)
            "fmla z0.s, p0/m, z6.s, z28.s",
            // -- the 16 sub-dots --
            "mov z12.s, #0",                   // sumi1
            "add x12, x11, #4",                // q8 walker (BlockQ8K.qs @ 4)
            "add x13, x10, #16",               // q2 = x[i].qs
            // q2bits_1 / q2bits_3
            "ld1b {{z2.b}}, p1/z, [x13]",
            "add x17, x13, #16",
            "ld1b {{z3.b}}, p1/z, [x17]",
            // sv_0 lane 0: bits_1 >> 0
            "mov z10.d, z2.d",
            "and z10.b, z10.b, #3",
            "ld1b {{z8.b}}, p1/z, [x12]",
            "add x12, x12, #16",
            "mov z22.s, #0",
            "sdot z22.s, z10.b, z8.b",
            "dup z13.s, z16.s[0]",
            "mla z12.s, p0/m, z22.s, z13.s",
            // sv_0 lane 1: bits_3 >> 0
            "mov z10.d, z3.d",
            "and z10.b, z10.b, #3",
            "ld1b {{z8.b}}, p1/z, [x12]",
            "add x12, x12, #16",
            "mov z22.s, #0",
            "sdot z22.s, z10.b, z8.b",
            "dup z13.s, z16.s[1]",
            "mla z12.s, p0/m, z22.s, z13.s",
            // sv_0 lane 2: bits_1 >> 2
            "lsr z10.b, z2.b, #2",
            "and z10.b, z10.b, #3",
            "ld1b {{z8.b}}, p1/z, [x12]",
            "add x12, x12, #16",
            "mov z22.s, #0",
            "sdot z22.s, z10.b, z8.b",
            "dup z13.s, z16.s[2]",
            "mla z12.s, p0/m, z22.s, z13.s",
            // sv_0 lane 3: bits_3 >> 2
            "lsr z10.b, z3.b, #2",
            "and z10.b, z10.b, #3",
            "ld1b {{z8.b}}, p1/z, [x12]",
            "add x12, x12, #16",
            "mov z22.s, #0",
            "sdot z22.s, z10.b, z8.b",
            "dup z13.s, z16.s[3]",
            "mla z12.s, p0/m, z22.s, z13.s",
            // sv_1 lanes 0-3: bits_1/bits_3 >> 4, >> 6
            "lsr z10.b, z2.b, #4",
            "and z10.b, z10.b, #3",
            "ld1b {{z8.b}}, p1/z, [x12]",
            "add x12, x12, #16",
            "mov z22.s, #0",
            "sdot z22.s, z10.b, z8.b",
            "dup z13.s, z14.s[0]",
            "mla z12.s, p0/m, z22.s, z13.s",
            "lsr z10.b, z3.b, #4",
            "and z10.b, z10.b, #3",
            "ld1b {{z8.b}}, p1/z, [x12]",
            "add x12, x12, #16",
            "mov z22.s, #0",
            "sdot z22.s, z10.b, z8.b",
            "dup z13.s, z14.s[1]",
            "mla z12.s, p0/m, z22.s, z13.s",
            "lsr z10.b, z2.b, #6",
            "and z10.b, z10.b, #3",
            "ld1b {{z8.b}}, p1/z, [x12]",
            "add x12, x12, #16",
            "mov z22.s, #0",
            "sdot z22.s, z10.b, z8.b",
            "dup z13.s, z14.s[2]",
            "mla z12.s, p0/m, z22.s, z13.s",
            "lsr z10.b, z3.b, #6",
            "and z10.b, z10.b, #3",
            "ld1b {{z8.b}}, p1/z, [x12]",
            "add x12, x12, #16",
            "mov z22.s, #0",
            "sdot z22.s, z10.b, z8.b",
            "dup z13.s, z14.s[3]",
            "mla z12.s, p0/m, z22.s, z13.s",
            // q2 += 32: q2bits_2 / q2bits_4
            "add x13, x13, #32",
            "ld1b {{z4.b}}, p1/z, [x13]",
            "add x17, x13, #16",
            "ld1b {{z5.b}}, p1/z, [x17]",
            // sv_2 lanes 0-3
            "mov z10.d, z4.d",
            "and z10.b, z10.b, #3",
            "ld1b {{z8.b}}, p1/z, [x12]",
            "add x12, x12, #16",
            "mov z22.s, #0",
            "sdot z22.s, z10.b, z8.b",
            "dup z13.s, z17.s[0]",
            "mla z12.s, p0/m, z22.s, z13.s",
            "mov z10.d, z5.d",
            "and z10.b, z10.b, #3",
            "ld1b {{z8.b}}, p1/z, [x12]",
            "add x12, x12, #16",
            "mov z22.s, #0",
            "sdot z22.s, z10.b, z8.b",
            "dup z13.s, z17.s[1]",
            "mla z12.s, p0/m, z22.s, z13.s",
            "lsr z10.b, z4.b, #2",
            "and z10.b, z10.b, #3",
            "ld1b {{z8.b}}, p1/z, [x12]",
            "add x12, x12, #16",
            "mov z22.s, #0",
            "sdot z22.s, z10.b, z8.b",
            "dup z13.s, z17.s[2]",
            "mla z12.s, p0/m, z22.s, z13.s",
            "lsr z10.b, z5.b, #2",
            "and z10.b, z10.b, #3",
            "ld1b {{z8.b}}, p1/z, [x12]",
            "add x12, x12, #16",
            "mov z22.s, #0",
            "sdot z22.s, z10.b, z8.b",
            "dup z13.s, z17.s[3]",
            "mla z12.s, p0/m, z22.s, z13.s",
            // sv_3 lanes 0-3
            "lsr z10.b, z4.b, #4",
            "and z10.b, z10.b, #3",
            "ld1b {{z8.b}}, p1/z, [x12]",
            "add x12, x12, #16",
            "mov z22.s, #0",
            "sdot z22.s, z10.b, z8.b",
            "dup z13.s, z15.s[0]",
            "mla z12.s, p0/m, z22.s, z13.s",
            "lsr z10.b, z5.b, #4",
            "and z10.b, z10.b, #3",
            "ld1b {{z8.b}}, p1/z, [x12]",
            "add x12, x12, #16",
            "mov z22.s, #0",
            "sdot z22.s, z10.b, z8.b",
            "dup z13.s, z15.s[1]",
            "mla z12.s, p0/m, z22.s, z13.s",
            "lsr z10.b, z4.b, #6",
            "and z10.b, z10.b, #3",
            "ld1b {{z8.b}}, p1/z, [x12]",
            "add x12, x12, #16",
            "mov z22.s, #0",
            "sdot z22.s, z10.b, z8.b",
            "dup z13.s, z15.s[2]",
            "mla z12.s, p0/m, z22.s, z13.s",
            "lsr z10.b, z5.b, #6",
            "and z10.b, z10.b, #3",
            "ld1b {{z8.b}}, p1/z, [x12]",
            "add x12, x12, #16",
            "mov z22.s, #0",
            "sdot z22.s, z10.b, z8.b",
            "dup z13.s, z15.s[3]",
            "mla z12.s, p0/m, z22.s, z13.s",
            // acc_sum += cvt(sumi1) * d_broad (fused)
            "scvtf z12.s, p0/m, z12.s",
            "fmla z0.s, p0/m, z12.s, z27.s",
            // advance
            "add x10, x10, #84",
            "add x11, x11, #292",
            "sub x9, x9, #1",
            "cbnz x9, 2b",
            // *s = svaddv(svptrue_b32(), acc_sum)
            "faddv s26, p0, z0.s",
            "fmov {o:w}, s26",
            x = in(reg) x.as_ptr(),
            y = in(reg) y.as_ptr(),
            nb = in(reg) nb,
            o = out(reg) s,
            out("x9") _,
            out("x10") _,
            out("x11") _,
            out("x12") _,
            out("x13") _,
            out("x17") _,
            // every z-reg the asm touches, in its NEON v-reg identity
            // (see the q4_0 kernel's comment for the class)
            out("v0") _,
            out("v2") _,
            out("v3") _,
            out("v4") _,
            out("v5") _,
            out("v6") _,
            out("v7") _,
            out("v8") _,
            out("v10") _,
            out("v12") _,
            out("v13") _,
            out("v14") _,
            out("v15") _,
            out("v16") _,
            out("v17") _,
            out("v19") _,
            out("v20") _,
            out("v21") _,
            out("v22") _,
            out("v23") _,
            out("v24") _,
            out("v25") _,
            out("v26") _,
            out("v27") _,
            out("v28") _,
        );
    }
    s
}

/// Arch entry point: SVE (VL=128) → the NEON wrapper. `TEMPURA_NO_SVE=1`
/// bisects to the NEON arm.
pub unsafe fn ggml_vec_dot_q2_k_q8_k(n: usize, x: &[BlockQ2K], y: &[BlockQ8K]) -> f32 {
    assert_eq!(n % QK_K, 0);
    if sve_arm_active() {
        unsafe { ggml_vec_dot_q2_k_q8_k_sve_vl128(n, x, y) }
    } else {
        unsafe { super::quants_llama_neon::ggml_vec_dot_q2_k_q8_k(n, x, y) }
    }
}

// -- ggml_vec_dot_q3_K_q8_K -- arm/quants.c ggml_vec_dot_q3_K_q8_K (SVE, case 128) --

/// SVE kernel, `vector_length == 128`. Direct translation of llama.cpp
/// arch/arm/quants.c `ggml_vec_dot_q3_K_q8_K`'s `__ARM_FEATURE_SVE`
/// `case 128:` branch (@279ba5e94). The C splits per block into a SCALAR
/// scale decode (the 6-bit packed scales, minus 32) + the vector j loop;
/// this translation keeps that shape: the scale decode and the f32
/// epilogue (`sum += d * isum`, unfused — the generic's op order) run in
/// Rust per block, and the asm! block below is the j loop (2 iterations:
/// 8 SDOT+MLA sub-dots each with the hmask BIC/LSL/LSR plane extraction,
/// the per-sub-dot broadcast scale via MOV z.s, w (the svdup_n_s32 form),
/// and the j==0 `qhbits >> 4` shift inside the loop, exactly the C).
/// Returns the block's integer sum (SADDV) — the caller applies d.
#[target_feature(enable = "sve")]
#[inline(never)]
unsafe fn q3_k_block_sve_vl128(x_ptr: *const u8, y_ptr: *const u8, scale_ptr: *const i8) -> i64 {
    let isum: i64;
    unsafe {
        core::arch::asm!(
            "mov z12.s, #0",                  // sumi1_1
            "mov z14.b, #1",                  // m0
            "mov z15.b, #2",                  // m1
            "mov z16.b, #4",                  // m2
            "mov z17.b, #8",                  // m3
            "ptrue p0.s",
            "ptrue p1.b",
            // qhbits: hmask @0, +16
            "ld1b {{z4.b}}, p1/z, [{x}]",
            "add x12, {x}, #16",
            "ld1b {{z5.b}}, p1/z, [x12]",
            "add x12, {x}, #32",              // q3 walker (qs @32)
            "mov x13, {y}",
            "add x13, x13, #4",               // q8 walker (qs @4)
            "mov x14, {sc}",
            "mov x15, #2",                    // j counter (QK_K/128)
            "3:",                             // j loop
            // q3bits pair + first q8 pair
            "ld1b {{z2.b}}, p1/z, [x12]",
            "add x12, x12, #16",
            "ld1b {{z3.b}}, p1/z, [x12]",
            "add x12, x12, #16",
            "ld1b {{z8.b}}, p1/z, [x13]",
            "add x13, x13, #16",
            "ld1b {{z9.b}}, p1/z, [x13]",
            "add x13, x13, #16",
            // -- sub-dot 0: m0 & ~qh1, <<2; q3bits&3; q8_1; scale[0] --
            "bic z6.d, z14.d, z4.d",
            "lsl z6.b, z6.b, #2",
            "mov z10.d, z2.d",
            "and z10.b, z10.b, #3",
            "sub z10.b, z10.b, z6.b",
            "mov z18.s, #0",
            "sdot z18.s, z10.b, z8.b",
            "ldrsb w20, [x14]",
            "add x14, x14, #1",
            "mov z13.s, w20",
            "mla z12.s, p0/m, z18.s, z13.s",
            // -- sub-dot 1: m0 & ~qh2, <<2; q3bits_1&3; q8_2; scale[1] --
            "bic z6.d, z14.d, z5.d",
            "lsl z6.b, z6.b, #2",
            "mov z10.d, z3.d",
            "and z10.b, z10.b, #3",
            "sub z10.b, z10.b, z6.b",
            "mov z18.s, #0",
            "sdot z18.s, z10.b, z9.b",
            "ldrsb w20, [x14]",
            "add x14, x14, #1",
            "mov z13.s, w20",
            "mla z12.s, p0/m, z18.s, z13.s",
            // q8 reload pair
            "ld1b {{z8.b}}, p1/z, [x13]",
            "add x13, x13, #16",
            "ld1b {{z9.b}}, p1/z, [x13]",
            "add x13, x13, #16",
            // -- sub-dot 2: m1 & ~qh1, <<1; (q3bits>>2)&3; q8_1; scale[2] --
            "bic z6.d, z15.d, z4.d",
            "lsl z6.b, z6.b, #1",
            "lsr z10.b, z2.b, #2",
            "and z10.b, z10.b, #3",
            "sub z10.b, z10.b, z6.b",
            "mov z18.s, #0",
            "sdot z18.s, z10.b, z8.b",
            "ldrsb w20, [x14]",
            "add x14, x14, #1",
            "mov z13.s, w20",
            "mla z12.s, p0/m, z18.s, z13.s",
            // -- sub-dot 3: m1 & ~qh2, <<1; (q3bits_1>>2)&3; q8_2; scale[3] --
            "bic z6.d, z15.d, z5.d",
            "lsl z6.b, z6.b, #1",
            "lsr z10.b, z3.b, #2",
            "and z10.b, z10.b, #3",
            "sub z10.b, z10.b, z6.b",
            "mov z18.s, #0",
            "sdot z18.s, z10.b, z9.b",
            "ldrsb w20, [x14]",
            "add x14, x14, #1",
            "mov z13.s, w20",
            "mla z12.s, p0/m, z18.s, z13.s",
            // q8 reload pair
            "ld1b {{z8.b}}, p1/z, [x13]",
            "add x13, x13, #16",
            "ld1b {{z9.b}}, p1/z, [x13]",
            "add x13, x13, #16",
            // -- sub-dot 4: m2 & ~qh1 (no shift); (q3bits>>4)&3; q8_1 --
            "bic z6.d, z16.d, z4.d",
            "lsr z10.b, z2.b, #4",
            "and z10.b, z10.b, #3",
            "sub z10.b, z10.b, z6.b",
            "mov z18.s, #0",
            "sdot z18.s, z10.b, z8.b",
            "ldrsb w20, [x14]",
            "add x14, x14, #1",
            "mov z13.s, w20",
            "mla z12.s, p0/m, z18.s, z13.s",
            // -- sub-dot 5: m2 & ~qh2; (q3bits_1>>4)&3; q8_2 --
            "bic z6.d, z16.d, z5.d",
            "lsr z10.b, z3.b, #4",
            "and z10.b, z10.b, #3",
            "sub z10.b, z10.b, z6.b",
            "mov z18.s, #0",
            "sdot z18.s, z10.b, z9.b",
            "ldrsb w20, [x14]",
            "add x14, x14, #1",
            "mov z13.s, w20",
            "mla z12.s, p0/m, z18.s, z13.s",
            // q8 reload pair
            "ld1b {{z8.b}}, p1/z, [x13]",
            "add x13, x13, #16",
            "ld1b {{z9.b}}, p1/z, [x13]",
            "add x13, x13, #16",
            // -- sub-dot 6: m3 & ~qh1, >>1; (q3bits>>6)&3; q8_1 --
            "bic z6.d, z17.d, z4.d",
            "lsr z6.b, z6.b, #1",
            "lsr z10.b, z2.b, #6",
            "and z10.b, z10.b, #3",
            "sub z10.b, z10.b, z6.b",
            "mov z18.s, #0",
            "sdot z18.s, z10.b, z8.b",
            "ldrsb w20, [x14]",
            "add x14, x14, #1",
            "mov z13.s, w20",
            "mla z12.s, p0/m, z18.s, z13.s",
            // -- sub-dot 7: m3 & ~qh2, >>1; (q3bits_1>>6)&3; q8_2 --
            "bic z6.d, z17.d, z5.d",
            "lsr z6.b, z6.b, #1",
            "lsr z10.b, z3.b, #6",
            "and z10.b, z10.b, #3",
            "sub z10.b, z10.b, z6.b",
            "mov z18.s, #0",
            "sdot z18.s, z10.b, z9.b",
            "ldrsb w20, [x14]",
            "add x14, x14, #1",
            "mov z13.s, w20",
            "mla z12.s, p0/m, z18.s, z13.s",
            // j == 0 (the FIRST pass, x15 == 2): qhbits >>= 4 (both planes)
            "cmp x15, #2",
            "b.ne 4f",
            "lsr z4.b, z4.b, #4",
            "lsr z5.b, z5.b, #4",
            "4:",
            "sub x15, x15, #1",
            "cbnz x15, 3b",
            // isum = svaddv_s32(sumi1_1) — integer reduce
            "saddv d21, p0, z12.s",
            "mov {isum}, v21.d[0]",
            x = in(reg) x_ptr,
            y = in(reg) y_ptr,
            sc = in(reg) scale_ptr,
            isum = out(reg) isum,
            out("x12") _,
            out("x13") _,
            out("x14") _,
            out("x15") _,
            out("x20") _,
            // every z-reg the asm touches, in its NEON v-reg identity
            out("v2") _,
            out("v3") _,
            out("v4") _,
            out("v5") _,
            out("v6") _,
            out("v8") _,
            out("v9") _,
            out("v10") _,
            out("v12") _,
            out("v13") _,
            out("v14") _,
            out("v15") _,
            out("v16") _,
            out("v17") _,
            out("v18") _,
            out("v20") _,
            out("v21") _,
        );
    }
    isum
}

/// The q3_K SVE body: the per-block Rust scale decode (the C's scalar
/// aux/utmp machinery) + the f32 epilogue in the generic's op order.
#[target_feature(enable = "sve")]
unsafe fn ggml_vec_dot_q3_k_q8_k_sve_vl128(n: usize, x: &[BlockQ3K], y: &[BlockQ8K]) -> f32 {
    const KMASK1: u32 = 0x03030303;
    const KMASK2: u32 = 0x0f0f0f0f;

    let nb = n / QK_K;
    let mut sum = 0.0f32;

    for i in 0..nb {
        let d = y[i].d * f16_to_f32(x[i].d);

        // the C's scalar scale decode (aux/utmp, minus 32)
        let mut aux = [0u32; 3];
        unsafe {
            std::ptr::copy_nonoverlapping(x[i].scales.as_ptr(), aux.as_mut_ptr() as *mut u8, 12);
        }
        let utmp = [
            (aux[0] & KMASK2) | ((aux[2] & KMASK1) << 4),
            (aux[1] & KMASK2) | (((aux[2] >> 2) & KMASK1) << 4),
            ((aux[0] >> 4) & KMASK2) | (((aux[2] >> 4) & KMASK1) << 4),
            ((aux[1] >> 4) & KMASK2) | (((aux[2] >> 6) & KMASK1) << 4),
        ];
        let mut scale = [0i8; 16];
        for (j, s) in scale.iter_mut().enumerate() {
            *s = ((utmp[j / 4] >> (8 * (j % 4))) & 0xff) as i8 - 32;
        }

        let isum = unsafe {
            q3_k_block_sve_vl128(
                x[i].hmask.as_ptr(),
                &y[i] as *const BlockQ8K as *const u8,
                scale.as_ptr(),
            )
        };
        sum += d * isum as f32;
    }
    sum
}

/// Arch entry point: SVE (VL=128) → the NEON wrapper. `TEMPURA_NO_SVE=1`
/// bisects to the NEON arm.
pub unsafe fn ggml_vec_dot_q3_k_q8_k(n: usize, x: &[BlockQ3K], y: &[BlockQ8K]) -> f32 {
    assert_eq!(n % QK_K, 0);
    if sve_arm_active() {
        unsafe { ggml_vec_dot_q3_k_q8_k_sve_vl128(n, x, y) }
    } else {
        unsafe { super::quants_llama_neon::ggml_vec_dot_q3_k_q8_k(n, x, y) }
    }
}

// -- ggml_vec_dot_q4_K_q8_K (nrc == 1) -- arm/quants.c (SVE, case 128) --

/// SVE kernel, `vector_length == 128`, the nrc==1 body. Direct translation
/// of llama.cpp arch/arm/quants.c `ggml_vec_dot_q4_K_q8_K`'s
/// `__ARM_FEATURE_SVE` `case 128:` branch (@279ba5e94; the nrc==2 MMLA
/// form is a separate path). The C's per-block mins term is NEON lane
/// math in scalar dress (q8sums pairwise sums × the widened 6-bit mins,
/// one `sumf -= dmin * sum(prod)`); the scales decode (kmask shuffle) is
/// scalar — both transcribed in Rust exactly (integer-exact). The j loop
/// (4 iterations × 4 SDOT+MLA sub-dots into FOUR i32 accumulators, the
/// C's reassociation) is the asm! block, one call per block.
#[target_feature(enable = "sve")]
unsafe fn ggml_vec_dot_q4_k_q8_k_sve_vl128(n: usize, x: &[BlockQ4K], y: &[BlockQ8K]) -> f32 {
    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    let nb = n / QK_K;
    let mut sumf = 0.0f32;

    for i in 0..nb {
        let d = y[i].d * f16_to_f32(x[i].d);
        let dmin = y[i].d * f16_to_f32(x[i].dmin);

        // the C's NEON mins term, scalar-exact
        let q8sums: [i32; 8] =
            std::array::from_fn(|k| y[i].bsums[2 * k] as i32 + y[i].bsums[2 * k + 1] as i32);
        let mut utmp = [0u32; 4];
        unsafe {
            std::ptr::copy_nonoverlapping(x[i].scales.as_ptr(), utmp.as_mut_ptr() as *mut u8, 12);
        }
        let mins8_lo = utmp[1] & KMASK1;
        let mins8_hi = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
        utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
        utmp[0] &= KMASK1;

        let mut mins = [0i32; 8];
        mins[..4].copy_from_slice(&mins8_lo.to_le_bytes().map(|b| b as i32));
        mins[4..].copy_from_slice(&mins8_hi.to_le_bytes().map(|b| b as i32));
        // prod lanes: (low + high fold), then the vaddvq sequential fold
        // (integer-exact — the order is transcription, not numerics)
        let total = (0..4)
            .map(|k| q8sums[k] * mins[k] + q8sums[k + 4] * mins[k + 4])
            .sum::<i32>();
        sumf -= dmin * total as f32;

        // the 8 scale bytes for the j loop
        let scales: [u8; 8] = {
            let mut s = [0u8; 8];
            s[..4].copy_from_slice(&utmp[0].to_le_bytes());
            s[4..].copy_from_slice(&utmp[1].to_le_bytes());
            s
        };

        let isum = unsafe { q4_k_block_sve_vl128(x[i].qs.as_ptr(), y[i].qs.as_ptr(), &scales) };
        sumf += d * isum as f32;
    }
    sumf
}

/// The q4_K SVE j loop (4 × 4 SDOT+MLA sub-dots, four i32 accumulators).
#[target_feature(enable = "sve")]
#[inline(never)]
unsafe fn q4_k_block_sve_vl128(q4_ptr: *const u8, q8_ptr: *const i8, scales: &[u8; 8]) -> i64 {
    let isum: i64;
    unsafe {
        core::arch::asm!(
            "mov z12.s, #0",                  // sumi1_1
            "mov z14.s, #0",                  // sumi1_2
            "mov z16.s, #0",                  // sumi2_1
            "mov z18.s, #0",                  // sumi2_2
            "ptrue p0.s",
            "ptrue p1.b",
            "mov x12, {q4}",                  // q4 walker (qs)
            "mov x13, {q8}",                  // q8 walker (qs @4; passed direct)
            "mov x14, {sc}",
            "mov x15, #4",                    // j counter (QK_K/64)
            "3:",
            // the two scale broadcasts for this j (scales[2j], scales[2j+1])
            "ldrb w20, [x14]",
            "mov z20.s, w20",
            "ldrb w21, [x14, #1]",
            "mov z21.s, w21",
            "add x14, x14, #2",
            // q4bits halves
            "ld1b {{z2.b}}, p1/z, [x12]",
            "add x17, x12, #16",
            "ld1b {{z3.b}}, p1/z, [x17]",
            "add x12, x12, #32",
            // -- sumi1_1: (q4lo & 0xf) · q8[0..16], scale_lo --
            "ld1b {{z8.b}}, p1/z, [x13]",
            "add x13, x13, #16",
            "mov z10.d, z2.d",
            "and z10.b, z10.b, #0xf",
            "mov z22.s, #0",
            "sdot z22.s, z10.b, z8.b",
            "mla z12.s, p0/m, z22.s, z20.s",
            // -- sumi1_2: (q4hi & 0xf) · q8[16..32], scale_lo --
            "ld1b {{z8.b}}, p1/z, [x13]",
            "add x13, x13, #16",
            "mov z10.d, z3.d",
            "and z10.b, z10.b, #0xf",
            "mov z22.s, #0",
            "sdot z22.s, z10.b, z8.b",
            "mla z14.s, p0/m, z22.s, z20.s",
            // -- sumi2_1: (q4lo >> 4) · q8[32..48], scale_hi --
            "ld1b {{z8.b}}, p1/z, [x13]",
            "add x13, x13, #16",
            "lsr z10.b, z2.b, #4",
            "mov z22.s, #0",
            "sdot z22.s, z10.b, z8.b",
            "mla z16.s, p0/m, z22.s, z21.s",
            // -- sumi2_2: (q4hi >> 4) · q8[48..64], scale_hi --
            "ld1b {{z8.b}}, p1/z, [x13]",
            "add x13, x13, #16",
            "lsr z10.b, z3.b, #4",
            "mov z22.s, #0",
            "sdot z22.s, z10.b, z8.b",
            "mla z18.s, p0/m, z22.s, z21.s",
            "sub x15, x15, #1",
            "cbnz x15, 3b",
            // isum = saddv(sumi1_1 + sumi1_2 + sumi2_1 + sumi2_2)
            "add z12.s, z14.s, z12.s",
            "add z16.s, z18.s, z16.s",
            "add z12.s, z16.s, z12.s",
            "saddv d20, p0, z12.s",
            "mov {isum}, v20.d[0]",
            q4 = in(reg) q4_ptr,
            q8 = in(reg) q8_ptr,
            sc = in(reg) scales.as_ptr(),
            isum = out(reg) isum,
            out("x12") _,
            out("x13") _,
            out("x14") _,
            out("x15") _,
            out("x17") _,
            out("x20") _,
            out("x21") _,
            // every z-reg the asm touches, in its NEON v-reg identity
            out("v2") _,
            out("v3") _,
            out("v8") _,
            out("v10") _,
            out("v12") _,
            out("v14") _,
            out("v16") _,
            out("v18") _,
            out("v20") _,
            out("v21") _,
            out("v22") _,
        );
    }
    isum
}

/// Arch entry point: SVE (VL=128) → the NEON wrapper. `TEMPURA_NO_SVE=1`
/// bisects to the NEON arm.
pub unsafe fn ggml_vec_dot_q4_k_q8_k(n: usize, x: &[BlockQ4K], y: &[BlockQ8K]) -> f32 {
    assert_eq!(n % QK_K, 0);
    if sve_arm_active() {
        unsafe { ggml_vec_dot_q4_k_q8_k_sve_vl128(n, x, y) }
    } else {
        unsafe { super::quants_llama_neon::ggml_vec_dot_q4_k_q8_k(n, x, y) }
    }
}

// -- ggml_vec_dot_q6_K_q8_K (nrc == 1) -- arm/quants.c (SVE, case 128) --

/// SVE kernel, `vector_length == 128`, the nrc==1 body. Direct translation
/// of llama.cpp arch/arm/quants.c `ggml_vec_dot_q6_K_q8_K`'s
/// `__ARM_FEATURE_SVE` `case 128:` branch (@279ba5e94; the nrc==2 MMLA
/// form is a separate path). The mins term uses the WIDENING SDOT to 64
/// bits (q8sums i16 lanes × sign-unpacked i16 scales, `sdot z.d, z.h,
/// z.h` — the C's svdot_s64), reduced with SADDV; the j loop (2
/// iterations × 2 passes × 4 SDOT+MLA sub-dots into ONE i32 accumulator)
/// builds the 6-bit values as (ql nibble) | (qhbits-derived 0x30 plane)
/// with the pass-1 shifts <<4/<<2 and the pass-2 >>2, exactly the C.
/// Returns (isum, isum_mins); the caller applies the epilogue
/// `sum += d_all * y.d * (isum - 32*isum_mins)` in the generic's op
/// order.
#[target_feature(enable = "sve")]
#[inline(never)]
unsafe fn q6_k_block_sve_vl128(
    ql_ptr: *const u8,
    qh_ptr: *const u8,
    q8_ptr: *const i8,
    scale_ptr: *const i8,
    bsums_ptr: *const i16,
) -> (i64, i64) {
    let isum: i64;
    let isum_mins: i64;
    unsafe {
        core::arch::asm!(
            // -- the mins term: widening SDOT to 64 bits --
            "ptrue p2.h, vl8",                // pg16_8
            "ptrue p3.b, vl8",
            "ptrue p4.d",                     // for the saddv reduce
            "mov x12, {bs}",
            "ld1h {{z2.h}}, p2/z, [x12]",     // q8sums_1 (8 i16 lanes)
            "add x16, x12, #16",
            "ld1h {{z3.h}}, p2/z, [x16]",     // q8sums_2
            "mov x12, {sc}",
            "ld1b {{z4.b}}, p3/z, [x12]",     // 8 scale bytes
            "sunpklo z5.h, z4.b",             // q6scales_1 (sign-extended)
            "add x16, x12, #8",
            "ld1b {{z6.b}}, p3/z, [x16]",
            "sunpklo z7.h, z6.b",             // q6scales_2
            "mov z8.d, #0",
            "sdot z8.d, z2.h, z5.h",
            "sdot z8.d, z3.h, z7.h",
            // no SADDV .d form: extract both lanes and add scalar (i64-exact)
            "mov x20, v8.d[0]",
            "mov x21, v8.d[1]",
            "add {imins}, x20, x21",
            // -- the j loop --
            "mov z12.s, #0",                  // isum_tmp
            "mov z24.b, #0x30",               // mone
            "ptrue p0.s",                     // pg32_4 (the mla predicate)
            "ptrue p1.b",                     // pg8_16 (the load predicate)
            "mov x12, {ql}",                  // q6 walker
            "mov x13, {qh}",                  // qh walker
            "mov x14, {q8}",                  // q8 walker
            "mov x15, {sc}",                  // scale walker (restarts)
            "mov x17, #2",                    // j counter (QK_K/128)
            "3:",
            // qhbits pair
            "ld1b {{z6.b}}, p1/z, [x13]",
            "add x16, x13, #16",
            "ld1b {{z7.b}}, p1/z, [x16]",
            "add x13, x13, #32",
            // q6bits quad
            "ld1b {{z2.b}}, p1/z, [x12]",
            "add x16, x12, #16",
            "ld1b {{z3.b}}, p1/z, [x16]",
            "add x16, x12, #32",
            "ld1b {{z4.b}}, p1/z, [x16]",
            "add x16, x12, #48",
            "ld1b {{z5.b}}, p1/z, [x16]",
            "add x12, x12, #64",
            // q8bytes quad (pass 1)
            "ld1b {{z8.b}}, p1/z, [x14]",
            "add x16, x14, #16",
            "ld1b {{z10.b}}, p1/z, [x16]",
            "add x16, x14, #32",
            "ld1b {{z14.b}}, p1/z, [x16]",
            "add x16, x14, #48",
            "ld1b {{z16.b}}, p1/z, [x16]",
            "add x14, x14, #64",
            // the four scale broadcasts (SIGNED bytes)
            "ldrsb w20, [x15]",
            "mov z20.s, w20",
            "ldrsb w21, [x15, #1]",
            "mov z21.s, w21",
            "ldrsb w22, [x15, #2]",
            "mov z22.s, w22",
            "ldrsb w23, [x15, #3]",
            "mov z23.s, w23",
            // -- pass 1, sub-dot 1: (q6bits_1 & 0xf) | ((qh1 <<4) & 0x30), q8_1 --
            "mov z17.d, z6.d",
            "lsl z17.b, z17.b, #4",
            "and z17.d, z17.d, z24.d",
            "mov z19.d, z2.d",
            "and z19.b, z19.b, #0xf",
            "orr z19.d, z19.d, z17.d",
            "mov z18.s, #0",
            "sdot z18.s, z19.b, z8.b",
            "mla z12.s, p0/m, z18.s, z20.s",
            // -- sub-dot 2: q6bits_2, qh2<<4, q8_2, scale[1] --
            "mov z17.d, z7.d",
            "lsl z17.b, z17.b, #4",
            "and z17.d, z17.d, z24.d",
            "mov z19.d, z3.d",
            "and z19.b, z19.b, #0xf",
            "orr z19.d, z19.d, z17.d",
            "mov z18.s, #0",
            "sdot z18.s, z19.b, z10.b",
            "mla z12.s, p0/m, z18.s, z21.s",
            // -- sub-dot 3: q6bits_3, qh1<<2, q8_3, scale[2] --
            "mov z17.d, z6.d",
            "lsl z17.b, z17.b, #2",
            "and z17.d, z17.d, z24.d",
            "mov z19.d, z4.d",
            "and z19.b, z19.b, #0xf",
            "orr z19.d, z19.d, z17.d",
            "mov z18.s, #0",
            "sdot z18.s, z19.b, z14.b",
            "mla z12.s, p0/m, z18.s, z22.s",
            // -- sub-dot 4: q6bits_4, qh2<<2, q8_4, scale[3] --
            "mov z17.d, z7.d",
            "lsl z17.b, z17.b, #2",
            "and z17.d, z17.d, z24.d",
            "mov z19.d, z5.d",
            "and z19.b, z19.b, #0xf",
            "orr z19.d, z19.d, z17.d",
            "mov z18.s, #0",
            "sdot z18.s, z19.b, z16.b",
            "mla z12.s, p0/m, z18.s, z23.s",
            // q8bytes quad (pass 2)
            "ld1b {{z8.b}}, p1/z, [x14]",
            "add x16, x14, #16",
            "ld1b {{z10.b}}, p1/z, [x16]",
            "add x16, x14, #32",
            "ld1b {{z14.b}}, p1/z, [x16]",
            "add x16, x14, #48",
            "ld1b {{z16.b}}, p1/z, [x16]",
            "add x14, x14, #64",
            // scales [4..7]
            "add x15, x15, #4",
            "ldrsb w20, [x15]",
            "mov z20.s, w20",
            "ldrsb w21, [x15, #1]",
            "mov z21.s, w21",
            "ldrsb w22, [x15, #2]",
            "mov z22.s, w22",
            "ldrsb w23, [x15, #3]",
            "mov z23.s, w23",
            // -- pass 2, sub-dot 1: (q6bits_1 >> 4) | (qh1 & 0x30), q8_1 --
            "mov z17.d, z6.d",
            "and z17.d, z17.d, z24.d",
            "mov z19.d, z2.d",
            "lsr z19.b, z19.b, #4",
            "orr z19.d, z19.d, z17.d",
            "mov z18.s, #0",
            "sdot z18.s, z19.b, z8.b",
            "mla z12.s, p0/m, z18.s, z20.s",
            // -- sub-dot 2: q6bits_2>>4, qh2&0x30, q8_2 --
            "mov z17.d, z7.d",
            "and z17.d, z17.d, z24.d",
            "mov z19.d, z3.d",
            "lsr z19.b, z19.b, #4",
            "orr z19.d, z19.d, z17.d",
            "mov z18.s, #0",
            "sdot z18.s, z19.b, z10.b",
            "mla z12.s, p0/m, z18.s, z21.s",
            // -- sub-dot 3: q6bits_3>>4, (qh1>>2)&0x30, q8_3 --
            "mov z17.d, z6.d",
            "lsr z17.b, z17.b, #2",
            "and z17.d, z17.d, z24.d",
            "mov z19.d, z4.d",
            "lsr z19.b, z19.b, #4",
            "orr z19.d, z19.d, z17.d",
            "mov z18.s, #0",
            "sdot z18.s, z19.b, z14.b",
            "mla z12.s, p0/m, z18.s, z22.s",
            // -- sub-dot 4: q6bits_4>>4, (qh2>>2)&0x30, q8_4 --
            "mov z17.d, z7.d",
            "lsr z17.b, z17.b, #2",
            "and z17.d, z17.d, z24.d",
            "mov z19.d, z5.d",
            "lsr z19.b, z19.b, #4",
            "orr z19.d, z19.d, z17.d",
            "mov z18.s, #0",
            "sdot z18.s, z19.b, z16.b",
            "mla z12.s, p0/m, z18.s, z23.s",
            "add x15, x15, #4",
            "sub x17, x17, #1",
            "cbnz x17, 3b",
            // isum = svaddv_s32(isum_tmp)
            "saddv d21, p0, z12.s",
            "mov {isum}, v21.d[0]",
            ql = in(reg) ql_ptr,
            qh = in(reg) qh_ptr,
            q8 = in(reg) q8_ptr,
            sc = in(reg) scale_ptr,
            bs = in(reg) bsums_ptr,
            isum = out(reg) isum,
            imins = out(reg) isum_mins,
            out("x12") _,
            out("x13") _,
            out("x14") _,
            out("x15") _,
            out("x16") _,
            out("x17") _,
            out("x20") _,
            out("x21") _,
            out("x22") _,
            out("x23") _,
            // every z-reg the asm touches, in its NEON v-reg identity
            out("v2") _,
            out("v3") _,
            out("v4") _,
            out("v5") _,
            out("v6") _,
            out("v7") _,
            out("v8") _,
            out("v10") _,
            out("v12") _,
            out("v14") _,
            out("v16") _,
            out("v17") _,
            out("v18") _,
            out("v19") _,
            out("v20") _,
            out("v21") _,
            out("v22") _,
            out("v23") _,
            out("v24") _,
        );
    }
    (isum, isum_mins)
}

/// The q6_K SVE body: the per-block asm j loop + the generic's epilogue
/// op order.
#[target_feature(enable = "sve")]
unsafe fn ggml_vec_dot_q6_k_q8_k_sve_vl128(n: usize, x: &[BlockQ6K], y: &[BlockQ8K]) -> f32 {
    let nb = n / QK_K;
    let mut sum = 0.0f32;

    for i in 0..nb {
        let d_all = f16_to_f32(x[i].d);
        let (isum, isum_mins) = unsafe {
            q6_k_block_sve_vl128(
                x[i].ql.as_ptr(),
                x[i].qh.as_ptr(),
                y[i].qs.as_ptr(),
                x[i].scales.as_ptr(),
                y[i].bsums.as_ptr(),
            )
        };
        sum += d_all * y[i].d * (isum - 32 * isum_mins) as f32;
    }
    sum
}

/// Arch entry point: SVE (VL=128) → the NEON wrapper. `TEMPURA_NO_SVE=1`
/// bisects to the NEON arm.
pub unsafe fn ggml_vec_dot_q6_k_q8_k(n: usize, x: &[BlockQ6K], y: &[BlockQ8K]) -> f32 {
    assert_eq!(n % QK_K, 0);
    if sve_arm_active() {
        unsafe { ggml_vec_dot_q6_k_q8_k_sve_vl128(n, x, y) }
    } else {
        unsafe { super::quants_llama_neon::ggml_vec_dot_q6_k_q8_k(n, x, y) }
    }
}

// -- ggml_vec_dot_q4_1_q8_1 nrc == 2 -- arm/quants.c (MATMUL_INT8, NEON SMMLA) --

/// The nrc==2 MMLA kernel — the #47 item-c path NAMED BY THE MANDATE.
/// Direct translation of llama.cpp arch/arm/quants.c
/// `ggml_vec_dot_q4_1_q8_1`'s `#if defined(__ARM_FEATURE_MATMUL_INT8)`
/// nrc==2 branch (@279ba5e94): 2 weight rows x 2 activation rows per
/// pass (a 2x2 output tile; weights streamed once). NEON SMMLA form
/// (`vmmlaq_s32` in the C — UNSTABLE in stdarch, rust#117223
/// `stdarch_neon_i8mm`), so the four chained SMMLAs ride one asm! block
/// with `#[target_feature(enable = "neon,i8mm")]`; everything else is
/// stable NEON. LANE CONTRACT (transcribed exactly): `_scale` is row-major
/// [x0·y0, x0·y1, x1·y0, x1·y1] matching the SMMLA lanes; `summs_t` is
/// INTERLEAVED [x0m·y0s, x1m·y0s, x0m·y1s, x1m·y1s] matching the
/// unscrambled (vext+vzip) epilogue layout; outputs
/// `s[0..2] = [x0·y0, x1·y0]` (activation row 0's pair) and
/// `s[2..4] = [x0·y1, x1·y1]` (row 1's pair) — the C's `s`/`s+bs`.
#[target_feature(enable = "neon,i8mm")]
#[inline(never)]
unsafe fn ggml_vec_dot_q4_1_q8_1_nrc2_mmla(
    n: usize,
    s: &mut [f32; 4],
    x0: &[BlockQ4_1],
    x1: &[BlockQ4_1],
    y0: &[BlockQ8_1],
    y1: &[BlockQ8_1],
) {
    use std::arch::aarch64::*;

    let nb = n / 32;

    let mut sumv0 = vdupq_n_f32(0.0);
    let mut summs0 = vdupq_n_f32(0.0);

    for i in 0..nb {
        let b_x0 = &x0[i];
        let b_x1 = &x1[i];
        let b_y0 = &y0[i];
        let b_y1 = &y1[i];

        // the C's INTERLEAVED min-term lanes (matched to the unscrambled
        // epilogue layout below)
        let summs_t = [
            f16_to_f32(b_x0.m) * f16_to_f32(b_y0.s),
            f16_to_f32(b_x1.m) * f16_to_f32(b_y0.s),
            f16_to_f32(b_x0.m) * f16_to_f32(b_y1.s),
            f16_to_f32(b_x1.m) * f16_to_f32(b_y1.s),
        ];
        summs0 = vaddq_f32(summs0, vld1q_f32(summs_t.as_ptr()));

        let m4b = vdupq_n_u8(0x0F);

        let v0_0 = vld1q_u8(b_x0.qs.as_ptr());
        let v0_1 = vld1q_u8(b_x1.qs.as_ptr());

        // 4-bit -> 8-bit (q4_1 values are UNSIGNED — no bias)
        let x0_l = vreinterpretq_s8_u8(vandq_u8(v0_0, m4b));
        let x0_h = vreinterpretq_s8_u8(vshrq_n_u8(v0_0, 4));
        let x1_l = vreinterpretq_s8_u8(vandq_u8(v0_1, m4b));
        let x1_h = vreinterpretq_s8_u8(vshrq_n_u8(v0_1, 4));

        let y0_l = vld1q_s8(b_y0.qs.as_ptr());
        let y0_h = vld1q_s8(b_y0.qs.as_ptr().add(16));
        let y1_l = vld1q_s8(b_y1.qs.as_ptr());
        let y1_h = vld1q_s8(b_y1.qs.as_ptr().add(16));

        // the C's ROW-MAJOR scale lanes (matched to the SMMLA lanes)
        let _scale = [
            f16_to_f32(b_x0.d) * f16_to_f32(b_y0.d),
            f16_to_f32(b_x0.d) * f16_to_f32(b_y1.d),
            f16_to_f32(b_x1.d) * f16_to_f32(b_y0.d),
            f16_to_f32(b_x1.d) * f16_to_f32(b_y1.d),
        ];
        let scale = vld1q_f32(_scale.as_ptr());

        let zip64 = |a: int8x16_t, b: int8x16_t, which: u32| -> int8x16_t {
            let a = vreinterpretq_s64_s8(a);
            let b = vreinterpretq_s64_s8(b);
            let z = if which == 0 {
                vzip1q_s64(a, b)
            } else {
                vzip2q_s64(a, b)
            };
            vreinterpretq_s8_s64(z)
        };
        let l0 = zip64(x0_l, x1_l, 0);
        let l1 = zip64(x0_l, x1_l, 1);
        let l2 = zip64(x0_h, x1_h, 0);
        let l3 = zip64(x0_h, x1_h, 1);
        let r0 = zip64(y0_l, y1_l, 0);
        let r1 = zip64(y0_l, y1_l, 1);
        let r2 = zip64(y0_h, y1_h, 0);
        let r3 = zip64(y0_h, y1_h, 1);

        // the four chained SMMLAs (vmmlaq_s32 — unstable in stdarch, so
        // one asm! block; integer-exact into a single i32 accumulator)
        let mut acc = vdupq_n_s32(0);
        unsafe {
            core::arch::asm!(
                "smmla {acc}.4s, {l0}.16b, {r0}.16b",
                "smmla {acc}.4s, {l1}.16b, {r1}.16b",
                "smmla {acc}.4s, {l2}.16b, {r2}.16b",
                "smmla {acc}.4s, {l3}.16b, {r3}.16b",
                acc = inout(vreg) acc,
                l0 = in(vreg) l0,
                r0 = in(vreg) r0,
                l1 = in(vreg) l1,
                r1 = in(vreg) r1,
                l2 = in(vreg) l2,
                r2 = in(vreg) r2,
                l3 = in(vreg) l3,
                r3 = in(vreg) r3,
            );
        }

        sumv0 = vmlaq_f32(sumv0, vcvtq_f32_s32(acc), scale);
    }

    let sumv1 = vextq_f32(sumv0, sumv0, 2);
    let mut sumv2 = vzip1q_f32(sumv0, sumv1);
    sumv2 = vaddq_f32(sumv2, summs0);

    // s[0..2] = activation row 0's pair; s[2..4] = row 1's pair (the C's
    // vst1_f32(s, ..) / vst1_f32(s + bs, ..))
    vst1_f32(s.as_mut_ptr(), vget_low_f32(sumv2));
    vst1_f32(s.as_mut_ptr().add(2), vget_high_f32(sumv2));
}

/// The nrc==2 arch entry point: i8mm runtime detection with the per-dot
/// fallback (four nrc==1 wrapper calls — correct everywhere, the batched
/// form only engages on MMLA hardware). `TEMPURA_NO_MMLA=1` bisects to
/// the fallback.
pub unsafe fn ggml_vec_dot_q4_1_q8_1_nrc2(
    n: usize,
    s: &mut [f32; 4],
    x0: &[BlockQ4_1],
    x1: &[BlockQ4_1],
    y0: &[BlockQ8_1],
    y1: &[BlockQ8_1],
) {
    assert_eq!(n % 32, 0);
    if mmla_arm_active() {
        unsafe { ggml_vec_dot_q4_1_q8_1_nrc2_mmla(n, s, x0, x1, y0, y1) }
    } else {
        s[0] = unsafe { super::quants_llama_neon::ggml_vec_dot_q4_1_q8_1(n, x0, y0) };
        s[1] = unsafe { super::quants_llama_neon::ggml_vec_dot_q4_1_q8_1(n, x1, y0) };
        s[2] = unsafe { super::quants_llama_neon::ggml_vec_dot_q4_1_q8_1(n, x0, y1) };
        s[3] = unsafe { super::quants_llama_neon::ggml_vec_dot_q4_1_q8_1(n, x1, y1) };
    }
}

// -- ggml_vec_dot_q4_0_q8_0 nrc == 2 -- arm/quants.c (MATMUL_INT8, NEON SMMLA) --

/// The q4_0 nrc==2 MMLA kernel — the #47 close-out's recorded follow-up
/// ("q4_0's nrc==2 — same class as the landed q4_1"). ROUTE RECORDED:
/// llama.cpp's arch source DOES carry the q4_0 nrc==2 body — the
/// `#if defined(__ARM_FEATURE_MATMUL_INT8)` branch of
/// `ggml_vec_dot_q4_0_q8_0` (@279ba5e94, :321-390) — so this is a DIRECT
/// TRANSLATION of the C (the stronger precedent), not a tile-seam
/// extrapolation from q4_1. Same 2x2 output-tile shape as the q4_1
/// kernel; the q4_0 differences transcribed exactly:
/// - q4_0 values are SIGNED: the nibble planes take the -8 bias
///   (`vsubq_s8(nibble, 0x8)` — q4_1 has no bias);
/// - NO min terms (no m/s block fields, no `summs` accumulator — the
///   epilogue stores straight from the vext+vzip fold);
/// - the activations are Q8_0 (d + 32 qs, no s sum field).
/// LANE CONTRACT identical to q4_1: `_scale` is row-major
/// [x0·y0, x0·y1, x1·y0, x1·y1] matching the SMMLA lanes; outputs
/// `s[0..2] = [x0·y0, x1·y0]` (activation row 0's pair) and
/// `s[2..4] = [x0·y1, x1·y1]` (row 1's pair) — the C's `s`/`s+bs`.
#[target_feature(enable = "neon,i8mm")]
#[inline(never)]
unsafe fn ggml_vec_dot_q4_0_q8_0_nrc2_mmla(
    n: usize,
    s: &mut [f32; 4],
    x0: &[BlockQ4_0],
    x1: &[BlockQ4_0],
    y0: &[BlockQ8_0],
    y1: &[BlockQ8_0],
) {
    use std::arch::aarch64::*;

    let nb = n / 32;

    let mut sumv0 = vdupq_n_f32(0.0);

    for i in 0..nb {
        let b_x0 = &x0[i];
        let b_x1 = &x1[i];
        let b_y0 = &y0[i];
        let b_y1 = &y1[i];

        let m4b = vdupq_n_u8(0x0F);
        let s8b = vdupq_n_s8(0x8);

        let v0_0 = vld1q_u8(b_x0.qs.as_ptr());
        let v0_1 = vld1q_u8(b_x1.qs.as_ptr());

        // 4-bit -> 8-bit, then the -8 bias (q4_0 values are SIGNED)
        let x0_l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v0_0, m4b)), s8b);
        let x0_h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v0_0, 4)), s8b);
        let x1_l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v0_1, m4b)), s8b);
        let x1_h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v0_1, 4)), s8b);

        let y0_l = vld1q_s8(b_y0.qs.as_ptr());
        let y0_h = vld1q_s8(b_y0.qs.as_ptr().add(16));
        let y1_l = vld1q_s8(b_y1.qs.as_ptr());
        let y1_h = vld1q_s8(b_y1.qs.as_ptr().add(16));

        // the C's ROW-MAJOR scale lanes (matched to the SMMLA lanes)
        let _scale = [
            f16_to_f32(b_x0.d) * f16_to_f32(b_y0.d),
            f16_to_f32(b_x0.d) * f16_to_f32(b_y1.d),
            f16_to_f32(b_x1.d) * f16_to_f32(b_y0.d),
            f16_to_f32(b_x1.d) * f16_to_f32(b_y1.d),
        ];
        let scale = vld1q_f32(_scale.as_ptr());

        let zip64 = |a: int8x16_t, b: int8x16_t, which: u32| -> int8x16_t {
            let a = vreinterpretq_s64_s8(a);
            let b = vreinterpretq_s64_s8(b);
            let z = if which == 0 {
                vzip1q_s64(a, b)
            } else {
                vzip2q_s64(a, b)
            };
            vreinterpretq_s8_s64(z)
        };
        let l0 = zip64(x0_l, x1_l, 0);
        let l1 = zip64(x0_l, x1_l, 1);
        let l2 = zip64(x0_h, x1_h, 0);
        let l3 = zip64(x0_h, x1_h, 1);
        let r0 = zip64(y0_l, y1_l, 0);
        let r1 = zip64(y0_l, y1_l, 1);
        let r2 = zip64(y0_h, y1_h, 0);
        let r3 = zip64(y0_h, y1_h, 1);

        // the four chained SMMLAs (vmmlaq_s32 — unstable in stdarch, so
        // one asm! block; integer-exact into a single i32 accumulator)
        let mut acc = vdupq_n_s32(0);
        unsafe {
            core::arch::asm!(
                "smmla {acc}.4s, {l0}.16b, {r0}.16b",
                "smmla {acc}.4s, {l1}.16b, {r1}.16b",
                "smmla {acc}.4s, {l2}.16b, {r2}.16b",
                "smmla {acc}.4s, {l3}.16b, {r3}.16b",
                acc = inout(vreg) acc,
                l0 = in(vreg) l0,
                r0 = in(vreg) r0,
                l1 = in(vreg) l1,
                r1 = in(vreg) r1,
                l2 = in(vreg) l2,
                r2 = in(vreg) r2,
                l3 = in(vreg) l3,
                r3 = in(vreg) r3,
            );
        }

        sumv0 = vmlaq_f32(sumv0, vcvtq_f32_s32(acc), scale);
    }

    let sumv1 = vextq_f32(sumv0, sumv0, 2);
    let sumv2 = vzip1q_f32(sumv0, sumv1);

    // s[0..2] = activation row 0's pair; s[2..4] = row 1's pair (the C's
    // vst1_f32(s, ..) / vst1_f32(s + bs, ..) — no summs term for q4_0)
    vst1_f32(s.as_mut_ptr(), vget_low_f32(sumv2));
    vst1_f32(s.as_mut_ptr().add(2), vget_high_f32(sumv2));
}

/// The q4_0 nrc==2 arch entry point: i8mm runtime detection with the
/// per-dot fallback (four nrc==1 wrapper calls — the SVE-first chain,
/// q4_0's own nrc==1 wrapper; correct everywhere, the batched form only
/// engages on MMLA hardware). `TEMPURA_NO_MMLA=1` bisects to the
/// fallback.
pub unsafe fn ggml_vec_dot_q4_0_q8_0_nrc2(
    n: usize,
    s: &mut [f32; 4],
    x0: &[BlockQ4_0],
    x1: &[BlockQ4_0],
    y0: &[BlockQ8_0],
    y1: &[BlockQ8_0],
) {
    assert_eq!(n % 32, 0);
    if mmla_arm_active() {
        unsafe { ggml_vec_dot_q4_0_q8_0_nrc2_mmla(n, s, x0, x1, y0, y1) }
    } else {
        s[0] = unsafe { ggml_vec_dot_q4_0_q8_0(n, x0, y0) };
        s[1] = unsafe { ggml_vec_dot_q4_0_q8_0(n, x1, y0) };
        s[2] = unsafe { ggml_vec_dot_q4_0_q8_0(n, x0, y1) };
        s[3] = unsafe { ggml_vec_dot_q4_0_q8_0(n, x1, y1) };
    }
}

/// The combined gate for the SVE-MMLA nrc==2 arms (both features needed).
fn sve_mmla_active() -> bool {
    static SVE_MMLA: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SVE_MMLA.get_or_init(|| sve_arm_active() && mmla_arm_active())
}

/// The gate for the NEON-MMLA (nrc==2 `#elif`) tier — i8mm only, no SVE
/// needed. `TEMPURA_NO_NEON_MMLA=1` drops the tier (the SVE-MMLA tier /
/// per-dot fallback serve) — the attribution bisect for the formats
/// that carry TWO MMLA tiers (q4_K/q6_K; q4_1's single tier bisects via
/// TEMPURA_NO_MMLA).
fn neon_mmla_active() -> bool {
    static NEON_MMLA: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *NEON_MMLA.get_or_init(|| mmla_arm_active() && std::env::var("TEMPURA_NO_NEON_MMLA").is_err())
}

/// The q4_K nrc==2 arch entry point: tiered MMLA dispatch with the
/// per-dot fallback (four nrc==1 wrapper calls — correct everywhere).
/// Tier order NEON-MMLA → SVE-MMLA per the on-node exit table
/// (gx10-d33b, X925-pinned, k=4096/11008): the NEON-MMLA tier measures
/// 1.25–1.27x vs the 4x-nrc1 route against the SVE tier's 0.82–0.86x —
/// the SVE tier stays landed as the attribution arm.
/// `TEMPURA_NO_NEON_MMLA=1` drops the NEON tier (SVE-MMLA attribution);
/// `TEMPURA_NO_SVE=1` drops the SVE tier; `TEMPURA_NO_MMLA=1` bisects
/// the whole tile to the fallback.
pub unsafe fn ggml_vec_dot_q4_k_q8_k_nrc2(
    n: usize,
    s: &mut [f32; 4],
    x0: &[BlockQ4K],
    x1: &[BlockQ4K],
    y0: &[BlockQ8K],
    y1: &[BlockQ8K],
) {
    assert_eq!(n % QK_K, 0);
    if neon_mmla_active() {
        unsafe { ggml_vec_dot_q4_k_q8_k_nrc2_neon_mmla(n, s, x0, x1, y0, y1) }
    } else if sve_mmla_active() {
        unsafe { ggml_vec_dot_q4_k_q8_k_nrc2_sve_vl128(n, s, x0, x1, y0, y1) }
    } else {
        s[0] = unsafe { super::quants_llama_neon::ggml_vec_dot_q4_k_q8_k(n, x0, y0) };
        s[1] = unsafe { super::quants_llama_neon::ggml_vec_dot_q4_k_q8_k(n, x1, y0) };
        s[2] = unsafe { super::quants_llama_neon::ggml_vec_dot_q4_k_q8_k(n, x0, y1) };
        s[3] = unsafe { super::quants_llama_neon::ggml_vec_dot_q4_k_q8_k(n, x1, y1) };
    }
}

// -- ggml_vec_dot_q6_K_q8_K nrc == 2 -- arm/quants.c (SVE+MATMUL_INT8, case 128) --

/// The q6_K nrc==2 SVE-MMLA body. Direct translation of llama.cpp
/// arch/arm/quants.c `ggml_vec_dot_q6_K_q8_K`'s
/// `#if defined(__ARM_FEATURE_SVE) && defined(__ARM_FEATURE_MATMUL_INT8)`
/// `case 128:` branch (@279ba5e94). Same decomposition as the q4_K nrc==2:
/// the mins term (the C's svdot_s64/trn lane shuffle over the RAW bsums x
/// the sign-extended i8 scales) runs SCALAR-EXACT in Rust; the j loop
/// (2 iterations x 8 unrolled k-bodies: the 6-bit value assembly —
/// (ql nibble) + (qhbits & (0x3 << qh_pos)) * (1 << (4 - qh_pos)) for
/// qh_pos <= 4, the OR form for qh_pos == 6 — plus ZIP+SMMLA chains and
/// per-k scale-byte MLAs) is the asm! block; the epilogue applies
/// isum - 32*mins per lane then the super-block scales (the C's single
/// fused FMLA — this adds one rounding per block, the documented class).
/// LANE CONTRACT: the C's (r, l) MMLA order — [x0·y0, x1·y0, x0·y1,
/// x1·y1], stored directly (the C's svst1/svext pair at :3405).
#[target_feature(enable = "sve,i8mm")]
unsafe fn ggml_vec_dot_q6_k_q8_k_nrc2_sve_vl128(
    n: usize,
    s: &mut [f32; 4],
    x0: &[BlockQ6K],
    x1: &[BlockQ6K],
    y0: &[BlockQ8K],
    y1: &[BlockQ8K],
) {
    let nb = n / QK_K;
    let mut sum = [0.0f32; 4];

    for i in 0..nb {
        // the scale pairs: [[s0_k, s1_k] for k 0..16] (32 bytes; the
        // sign-extended i8 scales of both rows interleaved)
        let mut scale_pairs = [0i8; 32];
        for k in 0..16 {
            scale_pairs[2 * k] = x0[i].scales[k];
            scale_pairs[2 * k + 1] = x1[i].scales[k];
        }

        // the mins term, scalar-exact (the C's svdot_s64 + trn shuffle):
        // lanes [x0sc·y0bs, x1sc·y0bs, x0sc·y1bs, x1sc·y1bs]
        let mins_bias = [
            y0[i]
                .bsums
                .iter()
                .zip(&x0[i].scales)
                .map(|(&b, &sc)| b as i32 * sc as i32)
                .sum::<i32>(),
            y0[i]
                .bsums
                .iter()
                .zip(&x1[i].scales)
                .map(|(&b, &sc)| b as i32 * sc as i32)
                .sum::<i32>(),
            y1[i]
                .bsums
                .iter()
                .zip(&x0[i].scales)
                .map(|(&b, &sc)| b as i32 * sc as i32)
                .sum::<i32>(),
            y1[i]
                .bsums
                .iter()
                .zip(&x1[i].scales)
                .map(|(&b, &sc)| b as i32 * sc as i32)
                .sum::<i32>(),
        ];

        // the super-block scales (the C's uzp1/zip1: [x0y0, x1y0, x0y1, x1y1])
        let dx0 = f16_to_f32(x0[i].d);
        let dx1 = f16_to_f32(x1[i].d);
        let dy0 = y0[i].d;
        let dy1 = y1[i].d;
        let super_scales = [dx0 * dy0, dx1 * dy0, dx0 * dy1, dx1 * dy1];

        let mut isum = [0i32; 4];
        unsafe {
            q6_k_nrc2_block_sve_vl128(
                x0[i].qh.as_ptr(),
                x1[i].qh.as_ptr(),
                x0[i].ql.as_ptr(),
                x1[i].ql.as_ptr(),
                y0[i].qs.as_ptr(),
                y1[i].qs.as_ptr(),
                scale_pairs.as_ptr(),
                &mut isum,
            )
        };

        // the epilogue: isum - 32*mins per lane (integer-exact), then the
        // super-block scale (the C's fused FMLA — one extra rounding here,
        // the documented class)
        for l in 0..4 {
            let t = isum[l] - 32 * mins_bias[l];
            sum[l] += super_scales[l] * t as f32;
        }
    }

    s[0] = sum[0];
    s[1] = sum[1];
    s[2] = sum[2];
    s[3] = sum[3];
}

/// The q6_K nrc==2 j loop: 8 unrolled k-bodies of value-assembly +
/// ZIP+SMMLA chains with per-k scale MLAs.
#[target_feature(enable = "sve,i8mm")]
#[inline(never)]
unsafe fn q6_k_nrc2_block_sve_vl128(
    qh0_ptr: *const u8,
    qh1_ptr: *const u8,
    ql0_ptr: *const u8,
    ql1_ptr: *const u8,
    q80_ptr: *const i8,
    q81_ptr: *const i8,
    scale_pairs: *const i8,
    isum: &mut [i32; 4],
) {
    unsafe {
        core::arch::asm!(
            "mov z19.s, #0",                 // isum_tmp
            "ptrue p1.b",
            "mov x11, {qh0}",
            "mov x12, {qh1}",
            "mov x13, {ql0}",
            "mov x14, {ql1}",
            "mov x15, {q80}",
            "mov x16, {q81}",
            "mov x17, {scp}",
            "mov x20, #2",                   // j counter (QK_K/128)
            "3:",
            // -- k = 0 --
            "ld1b {{z2.b}}, p1/z, [x11]",
            "ld1b {{z3.b}}, p1/z, [x12]",
            "ld1b {{z4.b}}, p1/z, [x13]",
            "ld1b {{z5.b}}, p1/z, [x14]",
            "and z4.b, z4.b, #0xf",
            "and z5.b, z5.b, #0xf",
            "and z2.b, z2.b, #0x3",
            "and z3.b, z3.b, #0x3",
            "mov z16.b, #16",
            "mla z4.b, p1/m, z2.b, z16.b",
            "mla z5.b, p1/m, z3.b, z16.b",
            "ld1b {{z8.b}}, p1/z, [x15]",
            "ld1b {{z9.b}}, p1/z, [x16]",
            "zip1 z6.d, z4.d, z5.d",   // l0
            "zip2 z7.d, z4.d, z5.d",   // l1
            "zip1 z10.d, z8.d, z9.d",  // r0
            "zip2 z11.d, z8.d, z9.d",  // r1
            "ldrsb w21, [x17, #0]",
            "ldrsb w22, [x17, #1]",
            "mov z20.s, w21",
            "mov z21.s, w22",
            "trn1 z22.s, z20.s, z21.s", // svscale = [s0,s1,s0,s1]
            "mov z18.s, #0",
            "smmla z18.s, z10.b, z6.b",
            "smmla z18.s, z11.b, z7.b",
            "mla z19.s, p1/m, z22.s, z18.s",
            // -- k = 1 --
            "add x9, x11, #16",
            "ld1b {{z2.b}}, p1/z, [x9]",
            "add x9, x12, #16",
            "ld1b {{z3.b}}, p1/z, [x9]",
            "add x9, x13, #16",
            "ld1b {{z4.b}}, p1/z, [x9]",
            "add x9, x14, #16",
            "ld1b {{z5.b}}, p1/z, [x9]",
            "and z4.b, z4.b, #0xf",
            "and z5.b, z5.b, #0xf",
            "and z2.b, z2.b, #0x3",
            "and z3.b, z3.b, #0x3",
            "mov z16.b, #16",
            "mla z4.b, p1/m, z2.b, z16.b",
            "mla z5.b, p1/m, z3.b, z16.b",
            "add x9, x15, #16",
            "ld1b {{z8.b}}, p1/z, [x9]",
            "add x10, x16, #16",
            "ld1b {{z9.b}}, p1/z, [x10]",
            "zip1 z6.d, z4.d, z5.d",   // l0
            "zip2 z7.d, z4.d, z5.d",   // l1
            "zip1 z10.d, z8.d, z9.d",  // r0
            "zip2 z11.d, z8.d, z9.d",  // r1
            "ldrsb w21, [x17, #2]",
            "ldrsb w22, [x17, #3]",
            "mov z20.s, w21",
            "mov z21.s, w22",
            "trn1 z22.s, z20.s, z21.s", // svscale = [s0,s1,s0,s1]
            "mov z18.s, #0",
            "smmla z18.s, z10.b, z6.b",
            "smmla z18.s, z11.b, z7.b",
            "mla z19.s, p1/m, z22.s, z18.s",
            // -- k = 2 --
            "ld1b {{z2.b}}, p1/z, [x11]",
            "ld1b {{z3.b}}, p1/z, [x12]",
            "add x9, x13, #32",
            "ld1b {{z4.b}}, p1/z, [x9]",
            "add x9, x14, #32",
            "ld1b {{z5.b}}, p1/z, [x9]",
            "and z4.b, z4.b, #0xf",
            "and z5.b, z5.b, #0xf",
            "and z2.b, z2.b, #0xc",
            "and z3.b, z3.b, #0xc",
            "mov z16.b, #4",
            "mla z4.b, p1/m, z2.b, z16.b",
            "mla z5.b, p1/m, z3.b, z16.b",
            "add x9, x15, #32",
            "ld1b {{z8.b}}, p1/z, [x9]",
            "add x10, x16, #32",
            "ld1b {{z9.b}}, p1/z, [x10]",
            "zip1 z6.d, z4.d, z5.d",   // l0
            "zip2 z7.d, z4.d, z5.d",   // l1
            "zip1 z10.d, z8.d, z9.d",  // r0
            "zip2 z11.d, z8.d, z9.d",  // r1
            "ldrsb w21, [x17, #4]",
            "ldrsb w22, [x17, #5]",
            "mov z20.s, w21",
            "mov z21.s, w22",
            "trn1 z22.s, z20.s, z21.s", // svscale = [s0,s1,s0,s1]
            "mov z18.s, #0",
            "smmla z18.s, z10.b, z6.b",
            "smmla z18.s, z11.b, z7.b",
            "mla z19.s, p1/m, z22.s, z18.s",
            // -- k = 3 --
            "add x9, x11, #16",
            "ld1b {{z2.b}}, p1/z, [x9]",
            "add x9, x12, #16",
            "ld1b {{z3.b}}, p1/z, [x9]",
            "add x9, x13, #48",
            "ld1b {{z4.b}}, p1/z, [x9]",
            "add x9, x14, #48",
            "ld1b {{z5.b}}, p1/z, [x9]",
            "and z4.b, z4.b, #0xf",
            "and z5.b, z5.b, #0xf",
            "and z2.b, z2.b, #0xc",
            "and z3.b, z3.b, #0xc",
            "mov z16.b, #4",
            "mla z4.b, p1/m, z2.b, z16.b",
            "mla z5.b, p1/m, z3.b, z16.b",
            "add x9, x15, #48",
            "ld1b {{z8.b}}, p1/z, [x9]",
            "add x10, x16, #48",
            "ld1b {{z9.b}}, p1/z, [x10]",
            "zip1 z6.d, z4.d, z5.d",   // l0
            "zip2 z7.d, z4.d, z5.d",   // l1
            "zip1 z10.d, z8.d, z9.d",  // r0
            "zip2 z11.d, z8.d, z9.d",  // r1
            "ldrsb w21, [x17, #6]",
            "ldrsb w22, [x17, #7]",
            "mov z20.s, w21",
            "mov z21.s, w22",
            "trn1 z22.s, z20.s, z21.s", // svscale = [s0,s1,s0,s1]
            "mov z18.s, #0",
            "smmla z18.s, z10.b, z6.b",
            "smmla z18.s, z11.b, z7.b",
            "mla z19.s, p1/m, z22.s, z18.s",
            // -- k = 4 --
            "ld1b {{z2.b}}, p1/z, [x11]",
            "ld1b {{z3.b}}, p1/z, [x12]",
            "ld1b {{z4.b}}, p1/z, [x13]",
            "ld1b {{z5.b}}, p1/z, [x14]",
            "lsr z4.b, z4.b, #4",
            "lsr z5.b, z5.b, #4",
            "and z2.b, z2.b, #0x30",
            "and z3.b, z3.b, #0x30",
            "mov z16.b, #1",
            "mla z4.b, p1/m, z2.b, z16.b",
            "mla z5.b, p1/m, z3.b, z16.b",
            "add x9, x15, #64",
            "ld1b {{z8.b}}, p1/z, [x9]",
            "add x10, x16, #64",
            "ld1b {{z9.b}}, p1/z, [x10]",
            "zip1 z6.d, z4.d, z5.d",   // l0
            "zip2 z7.d, z4.d, z5.d",   // l1
            "zip1 z10.d, z8.d, z9.d",  // r0
            "zip2 z11.d, z8.d, z9.d",  // r1
            "ldrsb w21, [x17, #8]",
            "ldrsb w22, [x17, #9]",
            "mov z20.s, w21",
            "mov z21.s, w22",
            "trn1 z22.s, z20.s, z21.s", // svscale = [s0,s1,s0,s1]
            "mov z18.s, #0",
            "smmla z18.s, z10.b, z6.b",
            "smmla z18.s, z11.b, z7.b",
            "mla z19.s, p1/m, z22.s, z18.s",
            // -- k = 5 --
            "add x9, x11, #16",
            "ld1b {{z2.b}}, p1/z, [x9]",
            "add x9, x12, #16",
            "ld1b {{z3.b}}, p1/z, [x9]",
            "add x9, x13, #16",
            "ld1b {{z4.b}}, p1/z, [x9]",
            "add x9, x14, #16",
            "ld1b {{z5.b}}, p1/z, [x9]",
            "lsr z4.b, z4.b, #4",
            "lsr z5.b, z5.b, #4",
            "and z2.b, z2.b, #0x30",
            "and z3.b, z3.b, #0x30",
            "mov z16.b, #1",
            "mla z4.b, p1/m, z2.b, z16.b",
            "mla z5.b, p1/m, z3.b, z16.b",
            "add x9, x15, #80",
            "ld1b {{z8.b}}, p1/z, [x9]",
            "add x10, x16, #80",
            "ld1b {{z9.b}}, p1/z, [x10]",
            "zip1 z6.d, z4.d, z5.d",   // l0
            "zip2 z7.d, z4.d, z5.d",   // l1
            "zip1 z10.d, z8.d, z9.d",  // r0
            "zip2 z11.d, z8.d, z9.d",  // r1
            "ldrsb w21, [x17, #10]",
            "ldrsb w22, [x17, #11]",
            "mov z20.s, w21",
            "mov z21.s, w22",
            "trn1 z22.s, z20.s, z21.s", // svscale = [s0,s1,s0,s1]
            "mov z18.s, #0",
            "smmla z18.s, z10.b, z6.b",
            "smmla z18.s, z11.b, z7.b",
            "mla z19.s, p1/m, z22.s, z18.s",
            // -- k = 6 --
            "ld1b {{z2.b}}, p1/z, [x11]",
            "ld1b {{z3.b}}, p1/z, [x12]",
            "add x9, x13, #32",
            "ld1b {{z4.b}}, p1/z, [x9]",
            "add x9, x14, #32",
            "ld1b {{z5.b}}, p1/z, [x9]",
            "lsr z4.b, z4.b, #4",
            "lsr z5.b, z5.b, #4",
            "and z2.b, z2.b, #0xc0",
            "and z3.b, z3.b, #0xc0",
            "lsr z2.b, z2.b, #2",
            "lsr z3.b, z3.b, #2",
            "orr z4.d, z4.d, z2.d",
            "orr z5.d, z5.d, z3.d",
            "add x9, x15, #96",
            "ld1b {{z8.b}}, p1/z, [x9]",
            "add x10, x16, #96",
            "ld1b {{z9.b}}, p1/z, [x10]",
            "zip1 z6.d, z4.d, z5.d",   // l0
            "zip2 z7.d, z4.d, z5.d",   // l1
            "zip1 z10.d, z8.d, z9.d",  // r0
            "zip2 z11.d, z8.d, z9.d",  // r1
            "ldrsb w21, [x17, #12]",
            "ldrsb w22, [x17, #13]",
            "mov z20.s, w21",
            "mov z21.s, w22",
            "trn1 z22.s, z20.s, z21.s", // svscale = [s0,s1,s0,s1]
            "mov z18.s, #0",
            "smmla z18.s, z10.b, z6.b",
            "smmla z18.s, z11.b, z7.b",
            "mla z19.s, p1/m, z22.s, z18.s",
            // -- k = 7 --
            "add x9, x11, #16",
            "ld1b {{z2.b}}, p1/z, [x9]",
            "add x9, x12, #16",
            "ld1b {{z3.b}}, p1/z, [x9]",
            "add x9, x13, #48",
            "ld1b {{z4.b}}, p1/z, [x9]",
            "add x9, x14, #48",
            "ld1b {{z5.b}}, p1/z, [x9]",
            "lsr z4.b, z4.b, #4",
            "lsr z5.b, z5.b, #4",
            "and z2.b, z2.b, #0xc0",
            "and z3.b, z3.b, #0xc0",
            "lsr z2.b, z2.b, #2",
            "lsr z3.b, z3.b, #2",
            "orr z4.d, z4.d, z2.d",
            "orr z5.d, z5.d, z3.d",
            "add x9, x15, #112",
            "ld1b {{z8.b}}, p1/z, [x9]",
            "add x10, x16, #112",
            "ld1b {{z9.b}}, p1/z, [x10]",
            "zip1 z6.d, z4.d, z5.d",   // l0
            "zip2 z7.d, z4.d, z5.d",   // l1
            "zip1 z10.d, z8.d, z9.d",  // r0
            "zip2 z11.d, z8.d, z9.d",  // r1
            "ldrsb w21, [x17, #14]",
            "ldrsb w22, [x17, #15]",
            "mov z20.s, w21",
            "mov z21.s, w22",
            "trn1 z22.s, z20.s, z21.s", // svscale = [s0,s1,s0,s1]
            "mov z18.s, #0",
            "smmla z18.s, z10.b, z6.b",
            "smmla z18.s, z11.b, z7.b",
            "mla z19.s, p1/m, z22.s, z18.s",
            // advance per j
            "add x11, x11, #32",
            "add x12, x12, #32",
            "add x13, x13, #64",
            "add x14, x14, #64",
            "add x15, x15, #128",
            "add x16, x16, #128",
            "add x17, x17, #16",
            "sub x20, x20, #1",
            "cbnz x20, 3b",
            // isum_tmp, 4 lanes out
            "mov {a0:w}, v19.s[0]",
            "mov {a1:w}, v19.s[1]",
            "mov {a2:w}, v19.s[2]",
            "mov {a3:w}, v19.s[3]",
            qh0 = in(reg) qh0_ptr,
            qh1 = in(reg) qh1_ptr,
            ql0 = in(reg) ql0_ptr,
            ql1 = in(reg) ql1_ptr,
            q80 = in(reg) q80_ptr,
            q81 = in(reg) q81_ptr,
            scp = in(reg) scale_pairs,
            a0 = out(reg) isum[0],
            a1 = out(reg) isum[1],
            a2 = out(reg) isum[2],
            a3 = out(reg) isum[3],
            out("x9") _,
            out("x10") _,
            out("x11") _,
            out("x12") _,
            out("x13") _,
            out("x14") _,
            out("x15") _,
            out("x16") _,
            out("x17") _,
            out("x20") _,
            out("x21") _,
            out("x22") _,
            // every z-reg the asm touches, in its NEON v-reg identity
            out("v2") _,
            out("v3") _,
            out("v4") _,
            out("v5") _,
            out("v6") _,
            out("v7") _,
            out("v8") _,
            out("v9") _,
            out("v10") _,
            out("v11") _,
            out("v16") _,
            out("v18") _,
            out("v19") _,
            out("v20") _,
            out("v21") _,
            out("v22") _,
        );
    }
}

/// The q6_K nrc==2 arch entry point: tiered MMLA dispatch with the
/// per-dot fallback. Tier order NEON-MMLA → SVE-MMLA per the on-node
/// exit table (gx10-d33b, X925-pinned, k=4096/11008): the NEON-MMLA
/// tier measures 1.56–1.59x vs the 4x-nrc1 route against the SVE
/// tier's 1.17x — the SVE tier stays landed as the attribution arm.
/// `TEMPURA_NO_NEON_MMLA=1` drops the NEON tier; `TEMPURA_NO_MMLA=1`
/// bisects the whole tile to the per-dot fallback.
pub unsafe fn ggml_vec_dot_q6_k_q8_k_nrc2(
    n: usize,
    s: &mut [f32; 4],
    x0: &[BlockQ6K],
    x1: &[BlockQ6K],
    y0: &[BlockQ8K],
    y1: &[BlockQ8K],
) {
    assert_eq!(n % QK_K, 0);
    if neon_mmla_active() {
        unsafe { ggml_vec_dot_q6_k_q8_k_nrc2_neon_mmla(n, s, x0, x1, y0, y1) }
    } else if sve_mmla_active() {
        unsafe { ggml_vec_dot_q6_k_q8_k_nrc2_sve_vl128(n, s, x0, x1, y0, y1) }
    } else {
        s[0] = unsafe { super::quants_llama_neon::ggml_vec_dot_q6_k_q8_k(n, x0, y0) };
        s[1] = unsafe { super::quants_llama_neon::ggml_vec_dot_q6_k_q8_k(n, x1, y0) };
        s[2] = unsafe { super::quants_llama_neon::ggml_vec_dot_q6_k_q8_k(n, x0, y1) };
        s[3] = unsafe { super::quants_llama_neon::ggml_vec_dot_q6_k_q8_k(n, x1, y1) };
    }
}

// -- ggml_vec_dot_q6_K_q8_K nrc == 2, NEON-MMLA tier -- arm/quants.c
//    (MATMUL_INT8 #elif, :3410) --

/// The q6_K nrc==2 NEON-MMLA body. Direct translation of llama.cpp
/// arch/arm/quants.c `ggml_vec_dot_q6_K_q8_K`'s
/// `#elif defined(__ARM_FEATURE_MATMUL_INT8)` nrc==2 branch
/// (@279ba5e94:3410). Same decomposition and asm! pattern as the q4_K
/// NEON-MMLA tier above (everything stable stdarch except the two
/// chained SMMLAs per 16-element block); the 6-bit value assembly is
/// the nrc==1 wrapper's own (lo/hi ql nibbles OR the mone-masked qh
/// planes at the four bit positions — qh bits 0-1 shift-left-4 for
/// elements 0-31, bits 2-3 shift-left-2 for 32-63, bits 4-5 raw for
/// 64-95, bits 6-7 shift-right-2 for 96-127 of each ql chunk).
///
/// LANE CONTRACT (transcribed exactly — ROW-MAJOR, the q4_K/q4_1 class,
/// REVERSED from the SVE-MMLA bodies' (r,l) order): vr lanes
/// [x0·y0, x0·y1, x1·y0, x1·y1]; `block_scale` =
/// vcombine_s32(dup(x0s), dup(x1s)) = [x0s, x0s, x1s, x1s], the
/// vibias/superblock lanes match, and the vzip1q+vextq epilogue
/// unscrambles ABCD → ACBD into the landed s[0..2] = [x0·y0, x1·y0] /
/// s[2..4] = [x0·y1, x1·y1] contract.
///
/// Numerics: the −32 offset is corrected in the INTEGER domain per
/// block (`visum −= 32·Σ scales[j]·bsums[j]`, exact) and the single
/// fused vmlaq folds the super-block scale — llama.cpp's own
/// NEON-vs-generic reassociation class, gated at the standing 1e-4 band
/// and measured by the band probe below. Overflow (the C's own note):
/// `block_scale * sum(int6*int8) <= 2^(8+8+6+8) = 30 bits`.
#[target_feature(enable = "neon,i8mm")]
#[inline(never)]
unsafe fn ggml_vec_dot_q6_k_q8_k_nrc2_neon_mmla(
    n: usize,
    s: &mut [f32; 4],
    x0: &[BlockQ6K],
    x1: &[BlockQ6K],
    y0: &[BlockQ8K],
    y1: &[BlockQ8K],
) {
    use std::arch::aarch64::*;

    let nb = n / QK_K;

    let mone = vdupq_n_u8(0x30);
    let m4b = vdupq_n_u8(0x0F);
    let mut vfsum = vdupq_n_f32(0.0);

    // the C's s64 zip: [a bytes 0-7 | b bytes 0-7] (which=0) /
    // [a bytes 8-15 | b bytes 8-15] (which=1) — the SMMLA row pairing
    let zip64 = |a: int8x16_t, b: int8x16_t, which: u32| -> int8x16_t {
        let a = vreinterpretq_s64_s8(a);
        let b = vreinterpretq_s64_s8(b);
        let z = if which == 0 {
            vzip1q_s64(a, b)
        } else {
            vzip2q_s64(a, b)
        };
        vreinterpretq_s8_s64(z)
    };

    for i in 0..nb {
        let mut visum = vdupq_n_s32(0);

        // process 8 blocks per iteration, totally 16 blocks
        let mut qh_off = 0usize;
        let mut ql_off = 0usize;
        let mut qy_off = 0usize;
        for j in 0..2usize {
            // de-quantize vx0[8]
            let vx0 = {
                let qh_bits = vld1q_u8_x2(x0[i].qh.as_ptr().add(qh_off));
                let ql_bits = vld1q_u8_x4(x0[i].ql.as_ptr().add(ql_off));
                let q6h_0 = vandq_u8(mone, vshlq_n_u8(qh_bits.0, 4));
                let q6h_1 = vandq_u8(mone, vshlq_n_u8(qh_bits.1, 4));
                let q6h_2 = vandq_u8(mone, vshlq_n_u8(qh_bits.0, 2));
                let q6h_3 = vandq_u8(mone, vshlq_n_u8(qh_bits.1, 2));
                [
                    vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql_bits.0, m4b), q6h_0)),
                    vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql_bits.1, m4b), q6h_1)),
                    vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql_bits.2, m4b), q6h_2)),
                    vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql_bits.3, m4b), q6h_3)),
                    vreinterpretq_s8_u8(vorrq_u8(
                        vshrq_n_u8(ql_bits.0, 4),
                        vandq_u8(mone, qh_bits.0),
                    )),
                    vreinterpretq_s8_u8(vorrq_u8(
                        vshrq_n_u8(ql_bits.1, 4),
                        vandq_u8(mone, qh_bits.1),
                    )),
                    vreinterpretq_s8_u8(vorrq_u8(
                        vshrq_n_u8(ql_bits.2, 4),
                        vandq_u8(mone, vshrq_n_u8(qh_bits.0, 2)),
                    )),
                    vreinterpretq_s8_u8(vorrq_u8(
                        vshrq_n_u8(ql_bits.3, 4),
                        vandq_u8(mone, vshrq_n_u8(qh_bits.1, 2)),
                    )),
                ]
            };
            // de-quantize vx1[8]
            let vx1 = {
                let qh_bits = vld1q_u8_x2(x1[i].qh.as_ptr().add(qh_off));
                let ql_bits = vld1q_u8_x4(x1[i].ql.as_ptr().add(ql_off));
                let q6h_0 = vandq_u8(mone, vshlq_n_u8(qh_bits.0, 4));
                let q6h_1 = vandq_u8(mone, vshlq_n_u8(qh_bits.1, 4));
                let q6h_2 = vandq_u8(mone, vshlq_n_u8(qh_bits.0, 2));
                let q6h_3 = vandq_u8(mone, vshlq_n_u8(qh_bits.1, 2));
                [
                    vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql_bits.0, m4b), q6h_0)),
                    vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql_bits.1, m4b), q6h_1)),
                    vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql_bits.2, m4b), q6h_2)),
                    vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql_bits.3, m4b), q6h_3)),
                    vreinterpretq_s8_u8(vorrq_u8(
                        vshrq_n_u8(ql_bits.0, 4),
                        vandq_u8(mone, qh_bits.0),
                    )),
                    vreinterpretq_s8_u8(vorrq_u8(
                        vshrq_n_u8(ql_bits.1, 4),
                        vandq_u8(mone, qh_bits.1),
                    )),
                    vreinterpretq_s8_u8(vorrq_u8(
                        vshrq_n_u8(ql_bits.2, 4),
                        vandq_u8(mone, vshrq_n_u8(qh_bits.0, 2)),
                    )),
                    vreinterpretq_s8_u8(vorrq_u8(
                        vshrq_n_u8(ql_bits.3, 4),
                        vandq_u8(mone, vshrq_n_u8(qh_bits.1, 2)),
                    )),
                ]
            };

            // process 16 elements (one block with same scale) per
            // iteration — vy = the interleaved rows; r lanes
            // [x0·y0, x0·y1, x1·y0, x1·y1]
            for k in 0..8usize {
                let blk = j * 8 + k;
                let vy0 = vld1q_s8(y0[i].qs.as_ptr().add(qy_off + 16 * k));
                let vy1 = vld1q_s8(y1[i].qs.as_ptr().add(qy_off + 16 * k));
                let block_scale = vcombine_s32(
                    vdup_n_s32(x0[i].scales[blk] as i32),
                    vdup_n_s32(x1[i].scales[blk] as i32),
                );
                let vx_l = zip64(vx0[k], vx1[k], 0);
                let vx_h = zip64(vx0[k], vx1[k], 1);
                let vy_l = zip64(vy0, vy1, 0);
                let vy_h = zip64(vy0, vy1, 1);

                // calculate four results at once with outer product
                // (the two chained SMMLAs — vmmlaq_s32 unstable in
                // stdarch, one asm! block; integer-exact into vr)
                let mut vr = vdupq_n_s32(0);
                unsafe {
                    core::arch::asm!(
                        "smmla {acc}.4s, {l}.16b, {r}.16b",
                        "smmla {acc}.4s, {h}.16b, {r2}.16b",
                        acc = inout(vreg) vr,
                        l = in(vreg) vx_l,
                        r = in(vreg) vy_l,
                        h = in(vreg) vx_h,
                        r2 = in(vreg) vy_h,
                    );
                }
                // apply block scale, will NOT overflow
                // block_scale * sum_256(int6*int8) <= 2^(8+8+6+8) = 30 bits
                visum = vmlaq_s32(visum, vr, block_scale);
            }

            qh_off += 32;
            ql_off += 64;
            qy_off += 128;
        }

        // adjust bias, apply superblock scale
        {
            // NEON doesn't support int16 dot product, fallback to
            // separated mul and add (the C) — bias[i] = Σ_j
            // bsums_y[j]·scales_x[j], exact in i32
            let q8sums0 = vld1q_s16_x2(y0[i].bsums.as_ptr());
            let q8sums1 = vld1q_s16_x2(y1[i].bsums.as_ptr());
            let scales_s8 = vld1q_s8(x0[i].scales.as_ptr());
            let q6scales0 = int16x8x2_t(
                vmovl_s8(vget_low_s8(scales_s8)),
                vmovl_s8(vget_high_s8(scales_s8)),
            );
            let scales_s8 = vld1q_s8(x1[i].scales.as_ptr());
            let q6scales1 = int16x8x2_t(
                vmovl_s8(vget_low_s8(scales_s8)),
                vmovl_s8(vget_high_s8(scales_s8)),
            );
            let prod = |s: &int16x8x2_t, q: &int16x8x2_t| -> i32 {
                vaddvq_s32(vaddq_s32(
                    vaddq_s32(
                        vmull_s16(vget_low_s16(s.0), vget_low_s16(q.0)),
                        vmull_s16(vget_high_s16(s.0), vget_high_s16(q.0)),
                    ),
                    vaddq_s32(
                        vmull_s16(vget_low_s16(s.1), vget_low_s16(q.1)),
                        vmull_s16(vget_high_s16(s.1), vget_high_s16(q.1)),
                    ),
                ))
            };
            let bias = [
                prod(&q8sums0, &q6scales0),
                prod(&q8sums1, &q6scales0),
                prod(&q8sums0, &q6scales1),
                prod(&q8sums1, &q6scales1),
            ];
            let vibias = vmulq_n_s32(vld1q_s32(bias.as_ptr()), 32);

            let superblock_scale = [
                f16_to_f32(x0[i].d) * y0[i].d,
                f16_to_f32(x0[i].d) * y1[i].d,
                f16_to_f32(x1[i].d) * y0[i].d,
                f16_to_f32(x1[i].d) * y1[i].d,
            ];

            visum = vsubq_s32(visum, vibias);
            vfsum = vmlaq_f32(
                vfsum,
                vcvtq_f32_s32(visum),
                vld1q_f32(superblock_scale.as_ptr()),
            );
        }
    }

    // vfsum = ABCD -> ACBD
    // AC -> s, BD -> (s+2) (the C's s / s+bs)
    let vfsum1 = vextq_f32(vfsum, vfsum, 2);
    let vfsum2 = vzip1q_f32(vfsum, vfsum1);
    vst1_f32(s.as_mut_ptr(), vget_low_f32(vfsum2));
    vst1_f32(s.as_mut_ptr().add(2), vget_high_f32(vfsum2));
}

// -- ggml_vec_dot_q4_K_q8_K nrc == 2 -- arm/quants.c (SVE+MATMUL_INT8, case 128) --

/// The q4_K nrc==2 SVE-MMLA body. Direct translation of llama.cpp
/// arch/arm/quants.c `ggml_vec_dot_q4_K_q8_K`'s
/// `#if defined(__ARM_FEATURE_SVE) && defined(__ARM_FEATURE_MATMUL_INT8)`
/// `case 128:` branch (@279ba5e94). The C's per-block machinery splits
/// three ways here: the kmask scale/min decode and the mins-bias dot run
/// SCALAR-EXACT in Rust (the C's `ggml_decode_q4scales_and_mins_for_mmla`
/// predicate surgery + the svdot_s64/trn lane shuffle exist to arrange
/// exactly these values — the decode is the nrc==1 wrapper's own, already
/// gated); the j loop (4 iterations x 2 passes of ZIP+MMLA chains into
/// two i32 accumulators, the per-pass scale bytes applied by predicated
/// integer MLA) is the asm! block; the f32 epilogue applies the
/// super-block scales and the negated dmin products per lane in the
/// generic's op class. LANE CONTRACT (the C's (r, l) MMLA operand order —
/// REVERSED from q4_1's): lanes are [x0·y0, x1·y0, x0·y1, x1·y1] — the
/// activation-row-0 pair first; the outputs store directly (the C's
/// svst1/svext pair). The reassociation note: the C fuses both block
/// terms into the running sumf1 (two FMLAs); this returns the block's
/// contribution and adds it in Rust — one extra f32 add per block, the
/// documented band class.
#[target_feature(enable = "sve,i8mm")]
unsafe fn ggml_vec_dot_q4_k_q8_k_nrc2_sve_vl128(
    n: usize,
    s: &mut [f32; 4],
    x0: &[BlockQ4K],
    x1: &[BlockQ4K],
    y0: &[BlockQ8K],
    y1: &[BlockQ8K],
) {
    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    let nb = n / QK_K;
    let mut sumf1 = [0.0f32; 4];

    for i in 0..nb {
        // -- the kmask decode, scalar-exact (the nrc==1 wrapper's own) --
        let decode = |blk: &BlockQ4K| -> ([u8; 8], [u8; 8]) {
            let mut utmp = [0u32; 4];
            unsafe {
                std::ptr::copy_nonoverlapping(
                    blk.scales.as_ptr(),
                    utmp.as_mut_ptr() as *mut u8,
                    12,
                );
            }
            let mins8_lo = utmp[1] & KMASK1;
            let mins8_hi = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
            utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
            utmp[0] &= KMASK1;
            let mut scales = [0u8; 8];
            scales[..4].copy_from_slice(&utmp[0].to_le_bytes());
            scales[4..].copy_from_slice(&utmp[1].to_le_bytes());
            let mut mins = [0u8; 8];
            mins[..4].copy_from_slice(&mins8_lo.to_le_bytes());
            mins[4..].copy_from_slice(&mins8_hi.to_le_bytes());
            (scales, mins)
        };
        let (scales0, mins0) = decode(&x0[i]);
        let (scales1, mins1) = decode(&x1[i]);

        // the scale-pair bytes for the asm j loop: [[x0_t, x1_t] for t]
        let mut scale_pairs = [0u8; 16];
        for t in 0..8 {
            scale_pairs[2 * t] = scales0[t];
            scale_pairs[2 * t + 1] = scales1[t];
        }

        // -- the mins bias (the C's svdot_s64 + trn lane shuffle,
        // scalar-exact): lanes [x0m·y0s, x1m·y0s, x0m·y1s, x1m·y1s] --
        let q8sums = |y: &BlockQ8K| -> [i32; 8] {
            std::array::from_fn(|k| y.bsums[2 * k] as i32 + y.bsums[2 * k + 1] as i32)
        };
        let qs0 = q8sums(&y0[i]);
        let qs1 = q8sums(&y1[i]);
        let bias = [
            mins0
                .iter()
                .zip(&qs0)
                .map(|(m, q)| *m as i32 * q)
                .sum::<i32>(),
            mins1
                .iter()
                .zip(&qs0)
                .map(|(m, q)| *m as i32 * q)
                .sum::<i32>(),
            mins0
                .iter()
                .zip(&qs1)
                .map(|(m, q)| *m as i32 * q)
                .sum::<i32>(),
            mins1
                .iter()
                .zip(&qs1)
                .map(|(m, q)| *m as i32 * q)
                .sum::<i32>(),
        ];

        // -- the super-block scales + negated dmin products (the C's
        // uzp1/zip1 lane construction, scalar: lanes
        // [x0·y0, x1·y0, x0·y1, x1·y1]) --
        let dx0 = f16_to_f32(x0[i].d);
        let dx1 = f16_to_f32(x1[i].d);
        let dmx0 = f16_to_f32(x0[i].dmin);
        let dmx1 = f16_to_f32(x1[i].dmin);
        let dy0 = y0[i].d;
        let dy1 = y1[i].d;
        let super_scales = [dx0 * dy0, dx1 * dy0, dx0 * dy1, dx1 * dy1];
        let dmins = [-(dy0 * dmx0), -(dy0 * dmx1), -(dy1 * dmx0), -(dy1 * dmx1)];

        // -- the j loop (the MMLA core) --
        let mut acc = [0i32; 4];
        unsafe {
            q4_k_nrc2_block_sve_vl128(
                x0[i].qs.as_ptr(),
                x1[i].qs.as_ptr(),
                y0[i].qs.as_ptr(),
                y1[i].qs.as_ptr(),
                scale_pairs.as_ptr(),
                &mut acc,
            )
        };

        // -- the f32 epilogue (the C's two fused FMLAs; this adds the
        // block contribution — one extra add, the documented class) --
        for l in 0..4 {
            sumf1[l] += super_scales[l] * acc[l] as f32 + dmins[l] * bias[l] as f32;
        }
    }

    // s[0..2] = the y0 pair; s[2..4] = the y1 pair (the C's svst1/svext)
    s[0] = sumf1[0];
    s[1] = sumf1[1];
    s[2] = sumf1[2];
    s[3] = sumf1[3];
}

/// The q4_K nrc==2 j loop: ZIP+MMLA chains into two i32 accumulators with
/// per-pass scale-byte MLAs. LANE CONTRACT: MMLA (r, l) — lanes
/// [x0·y0, x1·y0, x0·y1, x1·y1].
#[target_feature(enable = "sve,i8mm")]
#[inline(never)]
unsafe fn q4_k_nrc2_block_sve_vl128(
    q4_0_ptr: *const u8,
    q4_1_ptr: *const u8,
    q8_0_ptr: *const i8,
    q8_1_ptr: *const i8,
    scale_pairs: *const u8,
    acc: &mut [i32; 4],
) {
    unsafe {
        core::arch::asm!(
            "mov z16.s, #0",                 // acc_sumif1
            "mov z17.s, #0",                 // acc_sumif2
            "ptrue p1.b",
            "mov x12, {q40}",
            "mov x13, {q41}",
            "mov x14, {q80}",
            "mov x15, {q81}",
            "mov x16, {scp}",
            "mov x17, #4",                   // j counter (QK_K/64)
            "3:",
            // -- pass 1 scale bytes: [x0_t, x1_t] -> the 4-lane pair --
            "ldrb w20, [x16]",
            "ldrb w21, [x16, #1]",
            "mov z20.s, w20",
            "mov z21.s, w21",
            "trn1 z22.s, z20.s, z21.s",      // svscales = [x0t, x1t, x0t, x1t]
            // -- q4 loads (x0 first/second 16B, x1 first/second) --
            "ld1b {{z2.b}}, p1/z, [x12]",
            "add x9, x12, #16",
            "ld1b {{z3.b}}, p1/z, [x9]",
            "ld1b {{z4.b}}, p1/z, [x13]",
            "add x10, x13, #16",
            "ld1b {{z5.b}}, p1/z, [x10]",
            // lo nibbles (q4_K values are UNSIGNED — no bias)
            "and z2.b, z2.b, #0xf",
            "and z3.b, z3.b, #0xf",
            "and z4.b, z4.b, #0xf",
            "and z5.b, z5.b, #0xf",
            // l zips: [x0 | x1] row pairs (first/second halves)
            "zip1 z8.d, z2.d, z4.d",         // l0
            "zip2 z9.d, z2.d, z4.d",         // l1
            "zip1 z10.d, z3.d, z5.d",        // l2
            "zip2 z11.d, z3.d, z5.d",        // l3
            // q8 loads (y0/y1 first/second 16B)
            "ld1b {{z23.b}}, p1/z, [x14]",
            "add x9, x14, #16",
            "ld1b {{z24.b}}, p1/z, [x9]",
            "ld1b {{z25.b}}, p1/z, [x15]",
            "add x10, x15, #16",
            "ld1b {{z26.b}}, p1/z, [x10]",
            // r zips: [y0 | y1] row pairs
            "zip1 z12.d, z23.d, z25.d",      // r0
            "zip2 z13.d, z23.d, z25.d",      // r1
            "zip1 z14.d, z24.d, z26.d",      // r2
            "zip2 z15.d, z24.d, z26.d",      // r3
            // sumi1 = the four MMLA chains (the C's (r, l) operand order —
            // lanes [x0y0, x1y0, x0y1, x1y1])
            "mov z18.s, #0",
            "smmla z18.s, z12.b, z8.b",
            "smmla z18.s, z13.b, z9.b",
            "smmla z18.s, z14.b, z10.b",
            "smmla z18.s, z15.b, z11.b",
            // acc_sumif1 += svscales * sumi1 (predicated integer MLA)
            "mla z16.s, p1/m, z22.s, z18.s",
            // -- pass 2: the SAME q4 bytes reloaded, hi nibbles (>>4) --
            "ldrb w20, [x16, #2]",
            "ldrb w21, [x16, #3]",
            "mov z20.s, w20",
            "mov z21.s, w21",
            "trn1 z22.s, z20.s, z21.s",
            "ld1b {{z2.b}}, p1/z, [x12]",
            "add x9, x12, #16",
            "ld1b {{z3.b}}, p1/z, [x9]",
            "ld1b {{z4.b}}, p1/z, [x13]",
            "add x10, x13, #16",
            "ld1b {{z5.b}}, p1/z, [x10]",
            "lsr z2.b, z2.b, #4",
            "lsr z3.b, z3.b, #4",
            "lsr z4.b, z4.b, #4",
            "lsr z5.b, z5.b, #4",
            "zip1 z8.d, z2.d, z4.d",
            "zip2 z9.d, z2.d, z4.d",
            "zip1 z10.d, z3.d, z5.d",
            "zip2 z11.d, z3.d, z5.d",
            // q8 at +32/+48
            "add x9, x14, #32",
            "ld1b {{z23.b}}, p1/z, [x9]",
            "add x9, x14, #48",
            "ld1b {{z24.b}}, p1/z, [x9]",
            "add x10, x15, #32",
            "ld1b {{z25.b}}, p1/z, [x10]",
            "add x10, x15, #48",
            "ld1b {{z26.b}}, p1/z, [x10]",
            "zip1 z12.d, z23.d, z25.d",
            "zip2 z13.d, z23.d, z25.d",
            "zip1 z14.d, z24.d, z26.d",
            "zip2 z15.d, z24.d, z26.d",
            "mov z18.s, #0",
            "smmla z18.s, z12.b, z8.b",
            "smmla z18.s, z13.b, z9.b",
            "smmla z18.s, z14.b, z10.b",
            "smmla z18.s, z15.b, z11.b",
            "mla z17.s, p1/m, z22.s, z18.s",
            // advance
            "add x12, x12, #32",
            "add x13, x13, #32",
            "add x14, x14, #64",
            "add x15, x15, #64",
            "add x16, x16, #4",
            "sub x17, x17, #1",
            "cbnz x17, 3b",
            // acc = acc_sumif1 + acc_sumif2, 4 lanes out
            "add z16.s, z17.s, z16.s",
            "mov {a0:w}, v16.s[0]",
            "mov {a1:w}, v16.s[1]",
            "mov {a2:w}, v16.s[2]",
            "mov {a3:w}, v16.s[3]",
            q40 = in(reg) q4_0_ptr,
            q41 = in(reg) q4_1_ptr,
            q80 = in(reg) q8_0_ptr,
            q81 = in(reg) q8_1_ptr,
            scp = in(reg) scale_pairs,
            a0 = out(reg) acc[0],
            a1 = out(reg) acc[1],
            a2 = out(reg) acc[2],
            a3 = out(reg) acc[3],
            out("x9") _,
            out("x10") _,
            out("x12") _,
            out("x13") _,
            out("x14") _,
            out("x15") _,
            out("x16") _,
            out("x17") _,
            out("x20") _,
            out("x21") _,
            // every z-reg the asm touches, in its NEON v-reg identity
            out("v2") _,
            out("v3") _,
            out("v4") _,
            out("v5") _,
            out("v6") _,
            out("v7") _,
            out("v8") _,
            out("v9") _,
            out("v10") _,
            out("v11") _,
            out("v12") _,
            out("v13") _,
            out("v14") _,
            out("v15") _,
            out("v16") _,
            out("v17") _,
            out("v18") _,
            out("v20") _,
            out("v21") _,
            out("v22") _,
            out("v23") _,
            out("v24") _,
            out("v25") _,
            out("v26") _,
        );
    }
}

// -- ggml_vec_dot_q4_K_q8_K nrc == 2, NEON-MMLA tier -- arm/quants.c
//    (MATMUL_INT8 #elif, :2802) --

/// The q4_K nrc==2 NEON-MMLA body. Direct translation of llama.cpp
/// arch/arm/quants.c `ggml_vec_dot_q4_K_q8_K`'s
/// `#elif defined(__ARM_FEATURE_MATMUL_INT8)` nrc==2 branch
/// (@279ba5e94:2802) — the body llama.cpp itself ships on MMLA hardware
/// without SVE, and this round's redesign candidate (the owner's A
/// ruling; the SVE-MMLA tier measured 0.89x vs the NEON nrc==1 route).
/// Everything is stable stdarch NEON except `vmmlaq_s32` (unstable on
/// the pin, rust#117223) — the four chained SMMLAs per 32-element
/// sub-block ride one asm! block (the landed q4_1 nrc==2 pattern).
///
/// LANE CONTRACT (transcribed exactly — ROW-MAJOR, the q4_1 class,
/// REVERSED from the SVE-MMLA bodies' (r,l) order): SMMLA rows are
/// [x0|x1] / [y0|y1], so `vr` lanes are [x0·y0, x0·y1, x1·y0, x1·y1];
/// `block_scale` = [x0s, x0s, x1s, x1s], the bias/dmins/superblock lanes
/// all match, and the `vzip1q_f32(vfsum, vextq_f32(vfsum, vfsum, 2))`
/// epilogue unscrambles ABCD → ACBD so `s[0..2] = [x0·y0, x1·y0]`
/// (activation row 0's pair) and `s[2..4] = [x0·y1, x1·y1]` — the landed
/// nrc==2 contract.
///
/// Numerics: each block's four dots accumulate into ONE i32x4 `visum`
/// (the scale applied per 32-element sub-block — the C's own overflow
/// note: `block_scale * sum(int4*int8) <= 2^28`), folded into ONE f32x4
/// accumulator by two fused MLAs per block (mlsq for the mins bias, mlaq
/// for the scaled isum) — llama.cpp's own NEON-vs-generic reassociation
/// class, gated at the standing 1e-4 band and measured by the band
/// probe below.
#[target_feature(enable = "neon,i8mm")]
#[inline(never)]
unsafe fn ggml_vec_dot_q4_k_q8_k_nrc2_neon_mmla(
    n: usize,
    s: &mut [f32; 4],
    x0: &[BlockQ4K],
    x1: &[BlockQ4K],
    y0: &[BlockQ8K],
    y1: &[BlockQ8K],
) {
    use std::arch::aarch64::*;

    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    let nb = n / QK_K;

    let m4b = vdupq_n_u8(0x0F);
    let mut vfsum = vdupq_n_f32(0.0);

    // the C's s64 zip: [a bytes 0-7 | b bytes 0-7] (which=0) /
    // [a bytes 8-15 | b bytes 8-15] (which=1) — the SMMLA row pairing
    let zip64 = |a: int8x16_t, b: int8x16_t, which: u32| -> int8x16_t {
        let a = vreinterpretq_s64_s8(a);
        let b = vreinterpretq_s64_s8(b);
        let z = if which == 0 {
            vzip1q_s64(a, b)
        } else {
            vzip2q_s64(a, b)
        };
        vreinterpretq_s8_s64(z)
    };

    for i in 0..nb {
        // -- decode scales and mins (the C's memcpy/kmask decode,
        //    scalar-exact — the nrc==1 wrapper's own, already gated) --
        let decode = |blk: &BlockQ4K| -> ([u8; 8], int16x8_t) {
            let mut utmp = [0u32; 4];
            unsafe {
                std::ptr::copy_nonoverlapping(
                    blk.scales.as_ptr(),
                    utmp.as_mut_ptr() as *mut u8,
                    12,
                );
            }
            let mins8_lo = utmp[1] & KMASK1;
            let mins8_hi = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
            let mins = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(vcreate_u32(
                mins8_lo as u64 | ((mins8_hi as u64) << 32),
            ))));
            utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
            utmp[0] &= KMASK1;
            let mut scales = [0u8; 8];
            scales[..4].copy_from_slice(&utmp[0].to_le_bytes());
            scales[4..].copy_from_slice(&utmp[1].to_le_bytes());
            (scales, mins)
        };
        let (x0_scales, x0_mins) = decode(&x0[i]);
        let (x1_scales, x1_mins) = decode(&x1[i]);

        let qx0 = &x0[i].qs;
        let qx1 = &x1[i].qs;
        let qy0 = &y0[i].qs;
        let qy1 = &y1[i].qs;

        let mut visum = vdupq_n_s32(0);

        // process 64 data points per iteration, totally 256 data points
        let mut q4_off = 0usize;
        let mut q8_off = 0usize;
        for _j in 0..QK_K / 64 {
            let vy0 = vld1q_s8_x4(qy0.as_ptr().add(q8_off));
            let vy1 = vld1q_s8_x4(qy1.as_ptr().add(q8_off));
            let vy0v = [vy0.0, vy0.1, vy0.2, vy0.3];
            let vy1v = [vy1.0, vy1.1, vy1.2, vy1.3];

            let vv0 = vld1q_u8_x2(qx0.as_ptr().add(q4_off));
            let vv1 = vld1q_u8_x2(qx1.as_ptr().add(q4_off));
            let vx0 = [
                vreinterpretq_s8_u8(vandq_u8(vv0.0, m4b)),
                vreinterpretq_s8_u8(vandq_u8(vv0.1, m4b)),
                vreinterpretq_s8_u8(vshrq_n_u8(vv0.0, 4)),
                vreinterpretq_s8_u8(vshrq_n_u8(vv0.1, 4)),
            ];
            let vx1 = [
                vreinterpretq_s8_u8(vandq_u8(vv1.0, m4b)),
                vreinterpretq_s8_u8(vandq_u8(vv1.1, m4b)),
                vreinterpretq_s8_u8(vshrq_n_u8(vv1.0, 4)),
                vreinterpretq_s8_u8(vshrq_n_u8(vv1.1, 4)),
            ];

            // process 32 data points (share same block scale) per iteration
            for k in 0..2usize {
                let blk = _j * 2 + k;
                let bs = [
                    x0_scales[blk] as i32,
                    x0_scales[blk] as i32,
                    x1_scales[blk] as i32,
                    x1_scales[blk] as i32,
                ];
                let block_scale = vld1q_s32(bs.as_ptr());

                // idx = k*2 + l, l in 0..2 — two 16-byte operand pairs
                // per sub-block half
                let a = k * 2;
                let b = k * 2 + 1;
                let vx_l0 = zip64(vx0[a], vx1[a], 0);
                let vx_h0 = zip64(vx0[a], vx1[a], 1);
                let vy_l0 = zip64(vy0v[a], vy1v[a], 0);
                let vy_h0 = zip64(vy0v[a], vy1v[a], 1);
                let vx_l1 = zip64(vx0[b], vx1[b], 0);
                let vx_h1 = zip64(vx0[b], vx1[b], 1);
                let vy_l1 = zip64(vy0v[b], vy1v[b], 0);
                let vy_h1 = zip64(vy0v[b], vy1v[b], 1);

                // the four chained SMMLAs (vmmlaq_s32 — unstable in
                // stdarch, so one asm! block; integer-exact into vr)
                let mut vr = vdupq_n_s32(0);
                unsafe {
                    core::arch::asm!(
                        "smmla {acc}.4s, {l0}.16b, {r0}.16b",
                        "smmla {acc}.4s, {h0}.16b, {r1}.16b",
                        "smmla {acc}.4s, {l1}.16b, {r2}.16b",
                        "smmla {acc}.4s, {h1}.16b, {r3}.16b",
                        acc = inout(vreg) vr,
                        l0 = in(vreg) vx_l0,
                        r0 = in(vreg) vy_l0,
                        h0 = in(vreg) vx_h0,
                        r1 = in(vreg) vy_h0,
                        l1 = in(vreg) vx_l1,
                        r2 = in(vreg) vy_l1,
                        h1 = in(vreg) vx_h1,
                        r3 = in(vreg) vy_h1,
                    );
                }
                // apply block scale, will NOT overflow
                // block_scale * sum_256(int4*int8) <= 2^(8+8+4+8) = 28 bits
                visum = vmlaq_s32(visum, vr, block_scale);
            }

            q4_off += 32;
            q8_off += 64;
        }

        // adjust bias, apply superblock scale
        {
            // no obvious uplift from sve sdot-16, just use neon mul add
            // (the C) — vpaddq pairs the 16 per-16-element bsums into the
            // 8 per-32-element sums the 6-bit mins pair with
            let y0_sums = vpaddq_s16(
                vld1q_s16(y0[i].bsums.as_ptr()),
                vld1q_s16(y0[i].bsums.as_ptr().add(8)),
            );
            let y1_sums = vpaddq_s16(
                vld1q_s16(y1[i].bsums.as_ptr()),
                vld1q_s16(y1[i].bsums.as_ptr().add(8)),
            );
            let bias = [
                vaddvq_s32(vaddq_s32(
                    vmull_s16(vget_low_s16(y0_sums), vget_low_s16(x0_mins)),
                    vmull_s16(vget_high_s16(y0_sums), vget_high_s16(x0_mins)),
                )),
                vaddvq_s32(vaddq_s32(
                    vmull_s16(vget_low_s16(y1_sums), vget_low_s16(x0_mins)),
                    vmull_s16(vget_high_s16(y1_sums), vget_high_s16(x0_mins)),
                )),
                vaddvq_s32(vaddq_s32(
                    vmull_s16(vget_low_s16(y0_sums), vget_low_s16(x1_mins)),
                    vmull_s16(vget_high_s16(y0_sums), vget_high_s16(x1_mins)),
                )),
                vaddvq_s32(vaddq_s32(
                    vmull_s16(vget_low_s16(y1_sums), vget_low_s16(x1_mins)),
                    vmull_s16(vget_high_s16(y1_sums), vget_high_s16(x1_mins)),
                )),
            ];
            let dmins = [
                f16_to_f32(x0[i].dmin) * y0[i].d,
                f16_to_f32(x0[i].dmin) * y1[i].d,
                f16_to_f32(x1[i].dmin) * y0[i].d,
                f16_to_f32(x1[i].dmin) * y1[i].d,
            ];
            vfsum = vmlsq_f32(
                vfsum,
                vcvtq_f32_s32(vld1q_s32(bias.as_ptr())),
                vld1q_f32(dmins.as_ptr()),
            );

            let superblock_scale = [
                f16_to_f32(x0[i].d) * y0[i].d,
                f16_to_f32(x0[i].d) * y1[i].d,
                f16_to_f32(x1[i].d) * y0[i].d,
                f16_to_f32(x1[i].d) * y1[i].d,
            ];
            vfsum = vmlaq_f32(
                vfsum,
                vcvtq_f32_s32(visum),
                vld1q_f32(superblock_scale.as_ptr()),
            );
        }
    }

    // vfsum = ABCD -> ACBD
    // AC -> s, BD -> (s+2) (the C's s / s+bs)
    let vfsum1 = vextq_f32(vfsum, vfsum, 2);
    let vfsum2 = vzip1q_f32(vfsum, vfsum1);
    vst1_f32(s.as_mut_ptr(), vget_low_f32(vfsum2));
    vst1_f32(s.as_mut_ptr().add(2), vget_high_f32(vfsum2));
}

// ---------------------------------------------------------------------------
// Tests: raw SVE kernel vs the scalar generic (k-ladder, fresh seed, the
// standing reassociation band) + vs the NEON wrapper + the dispatch wiring
// pin + the 16-seed band probe. Skipped unless sve_arm_active().
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::super::quants_llama_neon::tests_support::{
        make_q2k, make_q3k, make_q4_0, make_q4_1, make_q4k, make_q5_0, make_q5_1, make_q6k,
        make_q8_0, make_q8_1, make_q8k, Rng,
    };
    use super::*;

    fn check_close(got: f32, want: f32, tol: f32, ctx: &str) {
        assert!(
            (got - want).abs() <= tol * want.abs().max(1.0),
            "{ctx}: SVE={got} reference={want} (|diff|={}, tol*max(1,|ref|)={})",
            (got - want).abs(),
            tol * want.abs().max(1.0)
        );
    }

    #[test]
    fn test_q4_0_q8_0_sve_matches_generic() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive (no SVE / VL!=128 / TEMPURA_NO_SVE)");
            return;
        }
        let mut rng = Rng::new(0x5DE40);
        for k in [32usize, 33 * 32, 4096, 11008] {
            let x: Vec<BlockQ4_0> = (0..k / 32).map(|_| make_q4_0(&mut rng)).collect();
            let y: Vec<BlockQ8_0> = (0..k / 32).map(|_| make_q8_0(&mut rng)).collect();
            let want =
                super::super::quants_llama_generic::ggml_vec_dot_q4_0_q8_0_generic(k, &x, &y);
            let got = unsafe { ggml_vec_dot_q4_0_q8_0_sve_vl128(k, &x, &y) };
            // 1e-4: per-pair fused fmla + svaddv lane fold vs the generic's
            // sequential per-block adds (measured band by the probe below).
            check_close(got, want, 1e-4, &format!("q4_0_q8_0 SVE k={k}"));
        }
    }

    #[test]
    fn test_q4_0_q8_0_sve_matches_neon() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let mut rng = Rng::new(0x5DE41);
        for k in [32usize, 33 * 32, 4096, 11008] {
            let x: Vec<BlockQ4_0> = (0..k / 32).map(|_| make_q4_0(&mut rng)).collect();
            let y: Vec<BlockQ8_0> = (0..k / 32).map(|_| make_q8_0(&mut rng)).collect();
            let want =
                unsafe { super::super::quants_llama_neon::ggml_vec_dot_q4_0_q8_0(k, &x, &y) };
            let got = unsafe { ggml_vec_dot_q4_0_q8_0_sve_vl128(k, &x, &y) };
            // the two arms carry different reassociation classes vs each
            // other (per-pair fused SVE fmla vs per-block NEON sumi + f32)
            check_close(got, want, 1e-4, &format!("q4_0_q8_0 SVE-vs-NEON k={k}"));
        }
    }

    #[test]
    fn test_q4_0_q8_0_sve_dispatch() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        // wiring pin: the quants_llama alias must route to the SVE arm
        let mut rng = Rng::new(0x5DE42);
        let k = 33 * 32;
        let x: Vec<BlockQ4_0> = (0..k / 32).map(|_| make_q4_0(&mut rng)).collect();
        let y: Vec<BlockQ8_0> = (0..k / 32).map(|_| make_q8_0(&mut rng)).collect();
        let via_alias = unsafe { super::super::quants_llama::ggml_vec_dot_q4_0_q8_0(k, &x, &y) };
        let raw = unsafe { ggml_vec_dot_q4_0_q8_0_sve_vl128(k, &x, &y) };
        assert_eq!(
            via_alias.to_bits(),
            raw.to_bits(),
            "the alias must return the SVE arm's exact bits on SVE hardware"
        );
    }

    #[test]
    fn test_q4_0_q8_0_sve_band_probe() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        // the measured reassociation band, 16 seed draws at the worst shape
        let mut worst = 0.0f64;
        for seed in 0..16 {
            let mut rng = Rng::new(0x5DE50 + seed);
            let k = 11008;
            let x: Vec<BlockQ4_0> = (0..k / 32).map(|_| make_q4_0(&mut rng)).collect();
            let y: Vec<BlockQ8_0> = (0..k / 32).map(|_| make_q8_0(&mut rng)).collect();
            let want =
                super::super::quants_llama_generic::ggml_vec_dot_q4_0_q8_0_generic(k, &x, &y);
            let got = unsafe { ggml_vec_dot_q4_0_q8_0_sve_vl128(k, &x, &y) };
            worst = worst.max(((got - want).abs() / want.abs().max(1.0)) as f64);
        }
        eprintln!("q4_0_q8_0 SVE-vs-generic band: {worst:.3e} over 16 seeds (k=11008)");
        assert!(worst < 1e-4, "band {worst:.3e} exceeds the 1e-4 class");
    }

    #[test]
    fn test_q8_0_q8_0_sve_matches_generic() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let mut rng = Rng::new(0x8D0E5);
        for k in [32usize, 33 * 32, 4096, 11008] {
            let x: Vec<BlockQ8_0> = (0..k / 32).map(|_| make_q8_0(&mut rng)).collect();
            let y: Vec<BlockQ8_0> = (0..k / 32).map(|_| make_q8_0(&mut rng)).collect();
            let want =
                super::super::quants_llama_generic::ggml_vec_dot_q8_0_q8_0_generic(k, &x, &y);
            let got = unsafe { ggml_vec_dot_q8_0_q8_0_sve_vl128(k, &x, &y) };
            check_close(got, want, 1e-4, &format!("q8_0_q8_0 SVE k={k}"));
        }
    }

    #[test]
    fn test_q8_0_q8_0_sve_matches_neon() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let mut rng = Rng::new(0x8D0E6);
        for k in [32usize, 33 * 32, 4096, 11008] {
            let x: Vec<BlockQ8_0> = (0..k / 32).map(|_| make_q8_0(&mut rng)).collect();
            let y: Vec<BlockQ8_0> = (0..k / 32).map(|_| make_q8_0(&mut rng)).collect();
            let want =
                unsafe { super::super::quants_llama_neon::ggml_vec_dot_q8_0_q8_0(k, &x, &y) };
            let got = unsafe { ggml_vec_dot_q8_0_q8_0_sve_vl128(k, &x, &y) };
            check_close(got, want, 1e-4, &format!("q8_0_q8_0 SVE-vs-NEON k={k}"));
        }
    }

    #[test]
    fn test_q8_0_q8_0_sve_dispatch() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let mut rng = Rng::new(0x8D0E7);
        let k = 33 * 32;
        let x: Vec<BlockQ8_0> = (0..k / 32).map(|_| make_q8_0(&mut rng)).collect();
        let y: Vec<BlockQ8_0> = (0..k / 32).map(|_| make_q8_0(&mut rng)).collect();
        let via_alias = unsafe { super::super::quants_llama::ggml_vec_dot_q8_0_q8_0(k, &x, &y) };
        let raw = unsafe { ggml_vec_dot_q8_0_q8_0_sve_vl128(k, &x, &y) };
        assert_eq!(
            via_alias.to_bits(),
            raw.to_bits(),
            "the alias must return the SVE arm's exact bits on SVE hardware"
        );
    }

    #[test]
    fn test_q8_0_q8_0_sve_band_probe() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let mut worst = 0.0f64;
        for seed in 0..16 {
            let mut rng = Rng::new(0x8D0F0 + seed);
            let k = 11008;
            let x: Vec<BlockQ8_0> = (0..k / 32).map(|_| make_q8_0(&mut rng)).collect();
            let y: Vec<BlockQ8_0> = (0..k / 32).map(|_| make_q8_0(&mut rng)).collect();
            let want =
                super::super::quants_llama_generic::ggml_vec_dot_q8_0_q8_0_generic(k, &x, &y);
            let got = unsafe { ggml_vec_dot_q8_0_q8_0_sve_vl128(k, &x, &y) };
            worst = worst.max(((got - want).abs() / want.abs().max(1.0)) as f64);
        }
        eprintln!("q8_0_q8_0 SVE-vs-generic band: {worst:.3e} over 16 seeds (k=11008)");
        assert!(worst < 1e-4, "band {worst:.3e} exceeds the 1e-4 class");
    }

    #[test]
    fn test_q5_0_q8_0_sve_matches_generic() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let mut rng = Rng::new(0x5A0C5);
        for k in [32usize, 33 * 32, 4096, 11008] {
            let x: Vec<BlockQ5_0> = (0..k / 32).map(|_| make_q5_0(&mut rng)).collect();
            let y: Vec<BlockQ8_0> = (0..k / 32).map(|_| make_q8_0(&mut rng)).collect();
            let want =
                super::super::quants_llama_generic::ggml_vec_dot_q5_0_q8_0_generic(k, &x, &y);
            let got = unsafe { ggml_vec_dot_q5_0_q8_0_sve_vl128(k, &x, &y) };
            check_close(got, want, 1e-4, &format!("q5_0_q8_0 SVE k={k}"));
        }
    }

    #[test]
    fn test_q5_0_q8_0_sve_matches_neon() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let mut rng = Rng::new(0x5A0C6);
        for k in [32usize, 33 * 32, 4096, 11008] {
            let x: Vec<BlockQ5_0> = (0..k / 32).map(|_| make_q5_0(&mut rng)).collect();
            let y: Vec<BlockQ8_0> = (0..k / 32).map(|_| make_q8_0(&mut rng)).collect();
            let want =
                unsafe { super::super::quants_llama_neon::ggml_vec_dot_q5_0_q8_0(k, &x, &y) };
            let got = unsafe { ggml_vec_dot_q5_0_q8_0_sve_vl128(k, &x, &y) };
            check_close(got, want, 1e-4, &format!("q5_0_q8_0 SVE-vs-NEON k={k}"));
        }
    }

    #[test]
    fn test_q5_0_q8_0_sve_dispatch() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let mut rng = Rng::new(0x5A0C7);
        let k = 33 * 32;
        let x: Vec<BlockQ5_0> = (0..k / 32).map(|_| make_q5_0(&mut rng)).collect();
        let y: Vec<BlockQ8_0> = (0..k / 32).map(|_| make_q8_0(&mut rng)).collect();
        let via_alias = unsafe { super::super::quants_llama::ggml_vec_dot_q5_0_q8_0(k, &x, &y) };
        let raw = unsafe { ggml_vec_dot_q5_0_q8_0_sve_vl128(k, &x, &y) };
        assert_eq!(
            via_alias.to_bits(),
            raw.to_bits(),
            "the alias must return the SVE arm's exact bits on SVE hardware"
        );
    }

    #[test]
    fn test_q5_1_q8_1_sve_matches_generic() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let mut rng = Rng::new(0x51C5A);
        for k in [32usize, 33 * 32, 4096, 11008] {
            let x: Vec<BlockQ5_1> = (0..k / 32).map(|_| make_q5_1(&mut rng)).collect();
            let y: Vec<BlockQ8_1> = (0..k / 32).map(|_| make_q8_1(&mut rng)).collect();
            let want =
                super::super::quants_llama_generic::ggml_vec_dot_q5_1_q8_1_generic(k, &x, &y);
            let got = unsafe { ggml_vec_dot_q5_1_q8_1_sve_vl128(k, &x, &y) };
            check_close(got, want, 1e-4, &format!("q5_1_q8_1 SVE k={k}"));
        }
    }

    #[test]
    fn test_q5_1_q8_1_sve_matches_neon() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let mut rng = Rng::new(0x51C5B);
        for k in [32usize, 33 * 32, 4096, 11008] {
            let x: Vec<BlockQ5_1> = (0..k / 32).map(|_| make_q5_1(&mut rng)).collect();
            let y: Vec<BlockQ8_1> = (0..k / 32).map(|_| make_q8_1(&mut rng)).collect();
            let want =
                unsafe { super::super::quants_llama_neon::ggml_vec_dot_q5_1_q8_1(k, &x, &y) };
            let got = unsafe { ggml_vec_dot_q5_1_q8_1_sve_vl128(k, &x, &y) };
            check_close(got, want, 1e-4, &format!("q5_1_q8_1 SVE-vs-NEON k={k}"));
        }
    }

    #[test]
    fn test_q5_1_q8_1_sve_dispatch() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let mut rng = Rng::new(0x51C5C);
        let k = 33 * 32;
        let x: Vec<BlockQ5_1> = (0..k / 32).map(|_| make_q5_1(&mut rng)).collect();
        let y: Vec<BlockQ8_1> = (0..k / 32).map(|_| make_q8_1(&mut rng)).collect();
        let via_alias = unsafe { super::super::quants_llama::ggml_vec_dot_q5_1_q8_1(k, &x, &y) };
        let raw = unsafe { ggml_vec_dot_q5_1_q8_1_sve_vl128(k, &x, &y) };
        assert_eq!(
            via_alias.to_bits(),
            raw.to_bits(),
            "the alias must return the SVE arm's exact bits on SVE hardware"
        );
    }

    #[test]
    fn test_q2_k_q8_k_sve_matches_generic() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let mut rng = Rng::new(0x2C0DE);
        for k in [256usize, 512, 4096, 11008] {
            let x: Vec<BlockQ2K> = (0..k / 256).map(|_| make_q2k(&mut rng)).collect();
            let y: Vec<BlockQ8K> = (0..k / 256).map(|_| make_q8k(&mut rng)).collect();
            let want =
                super::super::quants_llama_generic::ggml_vec_dot_q2_k_q8_k_generic(k, &x, &y);
            let got = unsafe { ggml_vec_dot_q2_k_q8_k_sve_vl128(k, &x, &y) };
            check_close(got, want, 1e-4, &format!("q2_K_q8_K SVE k={k}"));
        }
    }

    #[test]
    fn test_q2_k_q8_k_sve_matches_neon() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let mut rng = Rng::new(0x2C0DF);
        for k in [256usize, 512, 4096, 11008] {
            let x: Vec<BlockQ2K> = (0..k / 256).map(|_| make_q2k(&mut rng)).collect();
            let y: Vec<BlockQ8K> = (0..k / 256).map(|_| make_q8k(&mut rng)).collect();
            let want =
                unsafe { super::super::quants_llama_neon::ggml_vec_dot_q2_k_q8_k(k, &x, &y) };
            let got = unsafe { ggml_vec_dot_q2_k_q8_k_sve_vl128(k, &x, &y) };
            check_close(got, want, 1e-4, &format!("q2_K_q8_K SVE-vs-NEON k={k}"));
        }
    }

    #[test]
    fn test_q2_k_q8_k_sve_dispatch() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let mut rng = Rng::new(0x2C0E0);
        let k = 256;
        let x: Vec<BlockQ2K> = (0..k / 256).map(|_| make_q2k(&mut rng)).collect();
        let y: Vec<BlockQ8K> = (0..k / 256).map(|_| make_q8k(&mut rng)).collect();
        let via_alias = unsafe { super::super::quants_llama::ggml_vec_dot_q2_k_q8_k(k, &x, &y) };
        let raw = unsafe { ggml_vec_dot_q2_k_q8_k_sve_vl128(k, &x, &y) };
        assert_eq!(
            via_alias.to_bits(),
            raw.to_bits(),
            "the alias must return the SVE arm's exact bits on SVE hardware"
        );
    }

    #[test]
    fn test_q3_k_q8_k_sve_matches_generic() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let mut rng = Rng::new(0x3CA7E);
        for k in [256usize, 512, 4096, 11008] {
            let x: Vec<BlockQ3K> = (0..k / 256).map(|_| make_q3k(&mut rng)).collect();
            let y: Vec<BlockQ8K> = (0..k / 256).map(|_| make_q8k(&mut rng)).collect();
            let want =
                super::super::quants_llama_generic::ggml_vec_dot_q3_k_q8_k_generic(k, &x, &y);
            let got = unsafe { ggml_vec_dot_q3_k_q8_k_sve_vl128(k, &x, &y) };
            check_close(got, want, 1e-4, &format!("q3_K_q8_K SVE k={k}"));
        }
    }

    #[test]
    fn test_q3_k_q8_k_sve_matches_neon() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let mut rng = Rng::new(0x3CA7F);
        for k in [256usize, 512, 4096, 11008] {
            let x: Vec<BlockQ3K> = (0..k / 256).map(|_| make_q3k(&mut rng)).collect();
            let y: Vec<BlockQ8K> = (0..k / 256).map(|_| make_q8k(&mut rng)).collect();
            let want =
                unsafe { super::super::quants_llama_neon::ggml_vec_dot_q3_k_q8_k(k, &x, &y) };
            let got = unsafe { ggml_vec_dot_q3_k_q8_k_sve_vl128(k, &x, &y) };
            check_close(got, want, 1e-4, &format!("q3_K_q8_K SVE-vs-NEON k={k}"));
        }
    }

    #[test]
    fn test_q3_k_q8_k_sve_dispatch() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let mut rng = Rng::new(0x3CA80);
        let k = 256;
        let x: Vec<BlockQ3K> = (0..k / 256).map(|_| make_q3k(&mut rng)).collect();
        let y: Vec<BlockQ8K> = (0..k / 256).map(|_| make_q8k(&mut rng)).collect();
        let via_alias = unsafe { super::super::quants_llama::ggml_vec_dot_q3_k_q8_k(k, &x, &y) };
        let raw = unsafe { ggml_vec_dot_q3_k_q8_k_sve_vl128(k, &x, &y) };
        assert_eq!(
            via_alias.to_bits(),
            raw.to_bits(),
            "the alias must return the SVE arm's exact bits on SVE hardware"
        );
    }

    #[test]
    fn test_q4_k_q8_k_sve_matches_generic() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let mut rng = Rng::new(0x4A1C5);
        for k in [256usize, 512, 4096, 11008] {
            let x: Vec<BlockQ4K> = (0..k / 256).map(|_| make_q4k(&mut rng)).collect();
            let y: Vec<BlockQ8K> = (0..k / 256).map(|_| make_q8k(&mut rng)).collect();
            let want =
                super::super::quants_llama_generic::ggml_vec_dot_q4_k_q8_k_generic(k, &x, &y);
            let got = unsafe { ggml_vec_dot_q4_k_q8_k_sve_vl128(k, &x, &y) };
            check_close(got, want, 1e-4, &format!("q4_K_q8_K SVE k={k}"));
        }
    }

    #[test]
    fn test_q4_k_q8_k_sve_matches_neon() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let mut rng = Rng::new(0x4A1C6);
        for k in [256usize, 512, 4096, 11008] {
            let x: Vec<BlockQ4K> = (0..k / 256).map(|_| make_q4k(&mut rng)).collect();
            let y: Vec<BlockQ8K> = (0..k / 256).map(|_| make_q8k(&mut rng)).collect();
            let want =
                unsafe { super::super::quants_llama_neon::ggml_vec_dot_q4_k_q8_k(k, &x, &y) };
            let got = unsafe { ggml_vec_dot_q4_k_q8_k_sve_vl128(k, &x, &y) };
            check_close(got, want, 1e-4, &format!("q4_K_q8_K SVE-vs-NEON k={k}"));
        }
    }

    #[test]
    fn test_q4_k_q8_k_sve_dispatch() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let mut rng = Rng::new(0x4A1C7);
        let k = 256;
        let x: Vec<BlockQ4K> = (0..k / 256).map(|_| make_q4k(&mut rng)).collect();
        let y: Vec<BlockQ8K> = (0..k / 256).map(|_| make_q8k(&mut rng)).collect();
        let via_alias = unsafe { super::super::quants_llama::ggml_vec_dot_q4_k_q8_k(k, &x, &y) };
        let raw = unsafe { ggml_vec_dot_q4_k_q8_k_sve_vl128(k, &x, &y) };
        assert_eq!(
            via_alias.to_bits(),
            raw.to_bits(),
            "the alias must return the SVE arm's exact bits on SVE hardware"
        );
    }

    #[test]
    fn test_q6_k_q8_k_sve_matches_generic() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let mut rng = Rng::new(0x6C0DE);
        for k in [256usize, 512, 4096, 11008] {
            let x: Vec<BlockQ6K> = (0..k / 256).map(|_| make_q6k(&mut rng)).collect();
            let y: Vec<BlockQ8K> = (0..k / 256).map(|_| make_q8k(&mut rng)).collect();
            let want =
                super::super::quants_llama_generic::ggml_vec_dot_q6_k_q8_k_generic(k, &x, &y);
            let got = unsafe { ggml_vec_dot_q6_k_q8_k_sve_vl128(k, &x, &y) };
            check_close(got, want, 1e-4, &format!("q6_K_q8_K SVE k={k}"));
        }
    }

    #[test]
    fn test_q6_k_q8_k_sve_matches_neon() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let mut rng = Rng::new(0x6C0DF);
        for k in [256usize, 512, 4096, 11008] {
            let x: Vec<BlockQ6K> = (0..k / 256).map(|_| make_q6k(&mut rng)).collect();
            let y: Vec<BlockQ8K> = (0..k / 256).map(|_| make_q8k(&mut rng)).collect();
            let want =
                unsafe { super::super::quants_llama_neon::ggml_vec_dot_q6_k_q8_k(k, &x, &y) };
            let got = unsafe { ggml_vec_dot_q6_k_q8_k_sve_vl128(k, &x, &y) };
            check_close(got, want, 1e-4, &format!("q6_K_q8_K SVE-vs-NEON k={k}"));
        }
    }

    #[test]
    fn test_q6_k_q8_k_sve_dispatch() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let mut rng = Rng::new(0x6C0E0);
        let k = 256;
        let x: Vec<BlockQ6K> = (0..k / 256).map(|_| make_q6k(&mut rng)).collect();
        let y: Vec<BlockQ8K> = (0..k / 256).map(|_| make_q8k(&mut rng)).collect();
        let via_alias = unsafe { super::super::quants_llama::ggml_vec_dot_q6_k_q8_k(k, &x, &y) };
        let raw = unsafe { ggml_vec_dot_q6_k_q8_k_sve_vl128(k, &x, &y) };
        assert_eq!(
            via_alias.to_bits(),
            raw.to_bits(),
            "the alias must return the SVE arm's exact bits on SVE hardware"
        );
    }

    #[test]
    fn test_q6_k_q8_k_nrc2_matches_nrc1() {
        if !mmla_arm_active() {
            eprintln!("SKIP: MMLA arm inactive");
            return;
        }
        // the ENTRY's default tier (SVE-MMLA first on SVE hardware;
        // TEMPURA_NO_SVE exercises the NEON-MMLA tier — the attribution
        // run) vs four nrc==1 dots
        let mut rng = Rng::new(0x6AC2D);
        for k in [256usize, 512, 4096, 11008] {
            let nb = k / 256;
            let x0: Vec<BlockQ6K> = (0..nb).map(|_| make_q6k(&mut rng)).collect();
            let x1: Vec<BlockQ6K> = (0..nb).map(|_| make_q6k(&mut rng)).collect();
            let y0: Vec<BlockQ8K> = (0..nb).map(|_| make_q8k(&mut rng)).collect();
            let y1: Vec<BlockQ8K> = (0..nb).map(|_| make_q8k(&mut rng)).collect();
            let want = [
                unsafe { super::super::quants_llama_neon::ggml_vec_dot_q6_k_q8_k(k, &x0, &y0) },
                unsafe { super::super::quants_llama_neon::ggml_vec_dot_q6_k_q8_k(k, &x1, &y0) },
                unsafe { super::super::quants_llama_neon::ggml_vec_dot_q6_k_q8_k(k, &x0, &y1) },
                unsafe { super::super::quants_llama_neon::ggml_vec_dot_q6_k_q8_k(k, &x1, &y1) },
            ];
            let mut got = [0.0f32; 4];
            unsafe { ggml_vec_dot_q6_k_q8_k_nrc2(k, &mut got, &x0, &x1, &y0, &y1) };
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                check_close(*g, *w, 1e-4, &format!("q6_K nrc2 tile lane {i} k={k}"));
            }
        }
    }

    #[test]
    fn test_q6_k_q8_k_nrc2_neon_matches_nrc1() {
        if !neon_mmla_active() {
            eprintln!("SKIP: NEON-MMLA tier inactive (no i8mm / bisect env)");
            return;
        }
        // the RAW NEON-MMLA tier vs four nrc==1 dots (entry-independent:
        // stable under every bisect combination)
        let mut rng = Rng::new(0x6D2A1);
        for k in [256usize, 512, 4096, 11008] {
            let nb = k / 256;
            let x0: Vec<BlockQ6K> = (0..nb).map(|_| make_q6k(&mut rng)).collect();
            let x1: Vec<BlockQ6K> = (0..nb).map(|_| make_q6k(&mut rng)).collect();
            let y0: Vec<BlockQ8K> = (0..nb).map(|_| make_q8k(&mut rng)).collect();
            let y1: Vec<BlockQ8K> = (0..nb).map(|_| make_q8k(&mut rng)).collect();
            let want = [
                unsafe { super::super::quants_llama_neon::ggml_vec_dot_q6_k_q8_k(k, &x0, &y0) },
                unsafe { super::super::quants_llama_neon::ggml_vec_dot_q6_k_q8_k(k, &x1, &y0) },
                unsafe { super::super::quants_llama_neon::ggml_vec_dot_q6_k_q8_k(k, &x0, &y1) },
                unsafe { super::super::quants_llama_neon::ggml_vec_dot_q6_k_q8_k(k, &x1, &y1) },
            ];
            let mut got = [0.0f32; 4];
            unsafe { ggml_vec_dot_q6_k_q8_k_nrc2_neon_mmla(k, &mut got, &x0, &x1, &y0, &y1) };
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                check_close(*g, *w, 1e-4, &format!("q6_K nrc2-NEON tile lane {i} k={k}"));
            }
        }
    }

    #[test]
    fn test_q6_k_q8_k_nrc2_neon_matches_generic() {
        if !neon_mmla_active() {
            eprintln!("SKIP: NEON-MMLA tier inactive (no i8mm / bisect env)");
            return;
        }
        // the vs-scalar k-ladder (fresh seed): the tile's four dots vs the
        // generic — the integer-domain −32·bsums correction + single fused
        // vmlaq fold vs the generic's sequential per-element adds
        let mut rng = Rng::new(0x6D2A2);
        for k in [256usize, 512, 4096, 11008] {
            let nb = k / 256;
            let x0: Vec<BlockQ6K> = (0..nb).map(|_| make_q6k(&mut rng)).collect();
            let x1: Vec<BlockQ6K> = (0..nb).map(|_| make_q6k(&mut rng)).collect();
            let y0: Vec<BlockQ8K> = (0..nb).map(|_| make_q8k(&mut rng)).collect();
            let y1: Vec<BlockQ8K> = (0..nb).map(|_| make_q8k(&mut rng)).collect();
            let want = [
                super::super::quants_llama_generic::ggml_vec_dot_q6_k_q8_k_generic(k, &x0, &y0),
                super::super::quants_llama_generic::ggml_vec_dot_q6_k_q8_k_generic(k, &x1, &y0),
                super::super::quants_llama_generic::ggml_vec_dot_q6_k_q8_k_generic(k, &x0, &y1),
                super::super::quants_llama_generic::ggml_vec_dot_q6_k_q8_k_generic(k, &x1, &y1),
            ];
            let mut got = [0.0f32; 4];
            unsafe { ggml_vec_dot_q6_k_q8_k_nrc2_neon_mmla(k, &mut got, &x0, &x1, &y0, &y1) };
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                check_close(
                    *g,
                    *w,
                    1e-4,
                    &format!("q6_K nrc2-NEON-vs-generic lane {i} k={k}"),
                );
            }
        }
    }

    #[test]
    fn test_q6_k_q8_k_nrc2_neon_band_probe() {
        if !neon_mmla_active() {
            eprintln!("SKIP: NEON-MMLA tier inactive (no i8mm / bisect env)");
            return;
        }
        // 16-seed band vs the scalar generic, CANCELLATION-AWARE (the
        // prop_tile / q6k-mmq lesson: f32 fold noise scales with the SUM
        // OF PER-BLOCK TERM MAGNITUDES, not with |result| — the naive
        // rel-to-result bound false-positives on a cancelling draw; the
        // naive form measured 1.317e-4 on one of 16 seeds at k=11008
        // while every value-level gate stays green). sum|terms| is
        // oracle-pure — the generic's OWN per-block contributions, one
        // 256-element generic call per block per lane. The naive band
        // still prints for the ledger; the gate is the term-aware form.
        let mut worst_naive = 0.0f64;
        let mut worst_term_ratio = 0.0f64;
        for seed in 0..16 {
            let mut rng = Rng::new(0x6D1D0 + seed);
            let k = 11008;
            let nb = k / 256;
            let x0: Vec<BlockQ6K> = (0..nb).map(|_| make_q6k(&mut rng)).collect();
            let x1: Vec<BlockQ6K> = (0..nb).map(|_| make_q6k(&mut rng)).collect();
            let y0: Vec<BlockQ8K> = (0..nb).map(|_| make_q8k(&mut rng)).collect();
            let y1: Vec<BlockQ8K> = (0..nb).map(|_| make_q8k(&mut rng)).collect();
            let want = [
                super::super::quants_llama_generic::ggml_vec_dot_q6_k_q8_k_generic(k, &x0, &y0),
                super::super::quants_llama_generic::ggml_vec_dot_q6_k_q8_k_generic(k, &x1, &y0),
                super::super::quants_llama_generic::ggml_vec_dot_q6_k_q8_k_generic(k, &x0, &y1),
                super::super::quants_llama_generic::ggml_vec_dot_q6_k_q8_k_generic(k, &x1, &y1),
            ];
            let mut got = [0.0f32; 4];
            unsafe { ggml_vec_dot_q6_k_q8_k_nrc2_neon_mmla(k, &mut got, &x0, &x1, &y0, &y1) };
            let sum_abs = |xs: &[BlockQ6K], ys: &[BlockQ8K]| -> f64 {
                (0..nb)
                    .map(|b| {
                        super::super::quants_llama_generic::ggml_vec_dot_q6_k_q8_k_generic(
                            256,
                            &xs[b..b + 1],
                            &ys[b..b + 1],
                        )
                        .abs() as f64
                    })
                    .sum()
            };
            let sa = [
                sum_abs(&x0, &y0),
                sum_abs(&x1, &y0),
                sum_abs(&x0, &y1),
                sum_abs(&x1, &y1),
            ];
            for (l, ((g, w), s)) in got.iter().zip(&want).zip(&sa).enumerate() {
                let d = (*g - *w).abs() as f64;
                let bound = 1e-5 * s + 1e-6;
                worst_naive = worst_naive.max(d / w.abs().max(1.0) as f64);
                worst_term_ratio = worst_term_ratio.max(d / bound);
                assert!(
                    d <= bound,
                    "seed {seed} lane {l}: |got-want|={d:.3e} exceeds \
                     1e-5*sum|terms|({s:.3e})+1e-6 — real divergence, not the fold class"
                );
            }
        }
        eprintln!(
            "q6_K_q8_K nrc2-NEON-vs-generic: naive band {worst_naive:.3e} (ledger form) | \
             term-aware worst |got-want|/(1e-5*sum|t|+1e-6) = {worst_term_ratio:.4} over \
             16 seeds x 4 lanes (k=11008)"
        );
        assert!(
            worst_term_ratio <= 1.0,
            "the term-aware band must hold on every draw"
        );
    }

    #[test]
    fn test_mul_mat_q_q6k_batched_matches_perdot() {
        if !mmla_arm_active() {
            eprintln!("SKIP: MMLA arm inactive");
            return;
        }
        // THE SEAM GATE for the Q6K arm (seam stays ON for Q6K — the
        // measured 1.17x; the tile serves from the entry's tier order)
        use crate::ggml::mul_mat::mul_mat_q;
        use crate::ggml::GgmlType;
        let mut rng = Rng::new(0x6AC2E);
        let (m, n, k) = (4usize, 6usize, 4096);
        let nb = n * (k / 256);
        let mut w = Vec::with_capacity(nb * 210);
        for _ in 0..nb {
            let blk = make_q6k(&mut rng);
            let bytes: [u8; 210] = unsafe { std::mem::transmute(blk) };
            w.extend_from_slice(&bytes);
        }
        let src1: Vec<f32> = (0..m * k)
            .map(|_| (rng.next_u64() % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        let mut dst_batched = vec![0.0f32; m * n];
        mul_mat_q(GgmlType::Q6K, &w, &src1, &mut dst_batched, m, n, k);

        let act_row_bytes = crate::ggml::quantize::quantized_row_size(k, GgmlType::Q8K);
        let mut act = vec![0u8; m * act_row_bytes];
        for row in 0..m {
            crate::ggml::quantize::quantize_activations(
                &src1[row * k..(row + 1) * k],
                &mut act[row * act_row_bytes..(row + 1) * act_row_bytes],
                GgmlType::Q8K,
            );
        }
        let mut dst_ref = vec![0.0f32; m * n];
        for r in 0..m {
            let y: &[BlockQ8K] = unsafe {
                std::slice::from_raw_parts(
                    act.as_ptr().add(r * act_row_bytes) as *const BlockQ8K,
                    k / 256,
                )
            };
            for c in 0..n {
                let x: &[BlockQ6K] = unsafe {
                    std::slice::from_raw_parts(
                        w.as_ptr().add(c * 210 * (k / 256)) as *const BlockQ6K,
                        k / 256,
                    )
                };
                dst_ref[r * n + c] =
                    unsafe { super::super::quants_llama_neon::ggml_vec_dot_q6_k_q8_k(k, x, y) };
            }
        }
        for (i, (g, wnt)) in dst_batched.iter().zip(&dst_ref).enumerate() {
            let d = (g - wnt).abs();
            assert!(
                d <= 1e-4 * wnt.abs().max(1.0),
                "batched mul_mat (Q6K) diverged at {i}: batched={g} per-dot={wnt}"
            );
        }
    }

    #[test]
    fn test_q4_k_q8_k_nrc2_matches_nrc1() {
        if !mmla_arm_active() {
            eprintln!("SKIP: MMLA arm inactive");
            return;
        }
        // the ENTRY's default tier (NEON-MMLA first; TEMPURA_NO_NEON_MMLA
        // exercises the SVE-MMLA tier — the attribution run) vs four
        // nrc==1 dots
        let mut rng = Rng::new(0x4AC2D);
        for k in [256usize, 512, 4096, 11008] {
            let nb = k / 256;
            let x0: Vec<BlockQ4K> = (0..nb).map(|_| make_q4k(&mut rng)).collect();
            let x1: Vec<BlockQ4K> = (0..nb).map(|_| make_q4k(&mut rng)).collect();
            let y0: Vec<BlockQ8K> = (0..nb).map(|_| make_q8k(&mut rng)).collect();
            let y1: Vec<BlockQ8K> = (0..nb).map(|_| make_q8k(&mut rng)).collect();
            let want = [
                unsafe { super::super::quants_llama_neon::ggml_vec_dot_q4_k_q8_k(k, &x0, &y0) },
                unsafe { super::super::quants_llama_neon::ggml_vec_dot_q4_k_q8_k(k, &x1, &y0) },
                unsafe { super::super::quants_llama_neon::ggml_vec_dot_q4_k_q8_k(k, &x0, &y1) },
                unsafe { super::super::quants_llama_neon::ggml_vec_dot_q4_k_q8_k(k, &x1, &y1) },
            ];
            let mut got = [0.0f32; 4];
            unsafe { ggml_vec_dot_q4_k_q8_k_nrc2(k, &mut got, &x0, &x1, &y0, &y1) };
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                check_close(*g, *w, 1e-4, &format!("q4_K nrc2 tile lane {i} k={k}"));
            }
        }
    }

    #[test]
    fn test_q4_k_q8_k_nrc2_neon_matches_nrc1() {
        if !neon_mmla_active() {
            eprintln!("SKIP: NEON-MMLA tier inactive (no i8mm / bisect env)");
            return;
        }
        // the RAW NEON-MMLA tier vs four nrc==1 dots (entry-independent:
        // stable under every bisect combination)
        let mut rng = Rng::new(0x4D2A1);
        for k in [256usize, 512, 4096, 11008] {
            let nb = k / 256;
            let x0: Vec<BlockQ4K> = (0..nb).map(|_| make_q4k(&mut rng)).collect();
            let x1: Vec<BlockQ4K> = (0..nb).map(|_| make_q4k(&mut rng)).collect();
            let y0: Vec<BlockQ8K> = (0..nb).map(|_| make_q8k(&mut rng)).collect();
            let y1: Vec<BlockQ8K> = (0..nb).map(|_| make_q8k(&mut rng)).collect();
            let want = [
                unsafe { super::super::quants_llama_neon::ggml_vec_dot_q4_k_q8_k(k, &x0, &y0) },
                unsafe { super::super::quants_llama_neon::ggml_vec_dot_q4_k_q8_k(k, &x1, &y0) },
                unsafe { super::super::quants_llama_neon::ggml_vec_dot_q4_k_q8_k(k, &x0, &y1) },
                unsafe { super::super::quants_llama_neon::ggml_vec_dot_q4_k_q8_k(k, &x1, &y1) },
            ];
            let mut got = [0.0f32; 4];
            unsafe { ggml_vec_dot_q4_k_q8_k_nrc2_neon_mmla(k, &mut got, &x0, &x1, &y0, &y1) };
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                check_close(*g, *w, 1e-4, &format!("q4_K nrc2-NEON tile lane {i} k={k}"));
            }
        }
    }

    #[test]
    fn test_q4_k_q8_k_nrc2_neon_matches_generic() {
        if !neon_mmla_active() {
            eprintln!("SKIP: NEON-MMLA tier inactive (no i8mm / bisect env)");
            return;
        }
        // the vs-scalar k-ladder (fresh seed): the tile's four dots vs the
        // generic — the per-block fused vmlsq/vmlaq fold vs the generic's
        // sequential adds
        let mut rng = Rng::new(0x4D2A2);
        for k in [256usize, 512, 4096, 11008] {
            let nb = k / 256;
            let x0: Vec<BlockQ4K> = (0..nb).map(|_| make_q4k(&mut rng)).collect();
            let x1: Vec<BlockQ4K> = (0..nb).map(|_| make_q4k(&mut rng)).collect();
            let y0: Vec<BlockQ8K> = (0..nb).map(|_| make_q8k(&mut rng)).collect();
            let y1: Vec<BlockQ8K> = (0..nb).map(|_| make_q8k(&mut rng)).collect();
            let want = [
                super::super::quants_llama_generic::ggml_vec_dot_q4_k_q8_k_generic(k, &x0, &y0),
                super::super::quants_llama_generic::ggml_vec_dot_q4_k_q8_k_generic(k, &x1, &y0),
                super::super::quants_llama_generic::ggml_vec_dot_q4_k_q8_k_generic(k, &x0, &y1),
                super::super::quants_llama_generic::ggml_vec_dot_q4_k_q8_k_generic(k, &x1, &y1),
            ];
            let mut got = [0.0f32; 4];
            unsafe { ggml_vec_dot_q4_k_q8_k_nrc2_neon_mmla(k, &mut got, &x0, &x1, &y0, &y1) };
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                check_close(
                    *g,
                    *w,
                    1e-4,
                    &format!("q4_K nrc2-NEON-vs-generic lane {i} k={k}"),
                );
            }
        }
    }

    #[test]
    fn test_q4_k_q8_k_nrc2_neon_band_probe() {
        if !neon_mmla_active() {
            eprintln!("SKIP: NEON-MMLA tier inactive (no i8mm / bisect env)");
            return;
        }
        // 16-seed band vs the scalar generic, CANCELLATION-AWARE (the
        // prop_tile / q6k-mmq lesson — see the q6_K twin's comment: the
        // naive rel-to-result bound false-positives on cancelling
        // draws; sum|terms| is the generic's own per-block
        // contributions, oracle-pure). The naive band still prints for
        // the ledger; the gate is the term-aware form.
        let mut worst_naive = 0.0f64;
        let mut worst_term_ratio = 0.0f64;
        for seed in 0..16 {
            let mut rng = Rng::new(0x4D1D0 + seed);
            let k = 11008;
            let nb = k / 256;
            let x0: Vec<BlockQ4K> = (0..nb).map(|_| make_q4k(&mut rng)).collect();
            let x1: Vec<BlockQ4K> = (0..nb).map(|_| make_q4k(&mut rng)).collect();
            let y0: Vec<BlockQ8K> = (0..nb).map(|_| make_q8k(&mut rng)).collect();
            let y1: Vec<BlockQ8K> = (0..nb).map(|_| make_q8k(&mut rng)).collect();
            let want = [
                super::super::quants_llama_generic::ggml_vec_dot_q4_k_q8_k_generic(k, &x0, &y0),
                super::super::quants_llama_generic::ggml_vec_dot_q4_k_q8_k_generic(k, &x1, &y0),
                super::super::quants_llama_generic::ggml_vec_dot_q4_k_q8_k_generic(k, &x0, &y1),
                super::super::quants_llama_generic::ggml_vec_dot_q4_k_q8_k_generic(k, &x1, &y1),
            ];
            let mut got = [0.0f32; 4];
            unsafe { ggml_vec_dot_q4_k_q8_k_nrc2_neon_mmla(k, &mut got, &x0, &x1, &y0, &y1) };
            let sum_abs = |xs: &[BlockQ4K], ys: &[BlockQ8K]| -> f64 {
                (0..nb)
                    .map(|b| {
                        super::super::quants_llama_generic::ggml_vec_dot_q4_k_q8_k_generic(
                            256,
                            &xs[b..b + 1],
                            &ys[b..b + 1],
                        )
                        .abs() as f64
                    })
                    .sum()
            };
            let sa = [
                sum_abs(&x0, &y0),
                sum_abs(&x1, &y0),
                sum_abs(&x0, &y1),
                sum_abs(&x1, &y1),
            ];
            for (l, ((g, w), s)) in got.iter().zip(&want).zip(&sa).enumerate() {
                let d = (*g - *w).abs() as f64;
                let bound = 1e-5 * s + 1e-6;
                worst_naive = worst_naive.max(d / w.abs().max(1.0) as f64);
                worst_term_ratio = worst_term_ratio.max(d / bound);
                assert!(
                    d <= bound,
                    "seed {seed} lane {l}: |got-want|={d:.3e} exceeds \
                     1e-5*sum|terms|({s:.3e})+1e-6 — real divergence, not the fold class"
                );
            }
        }
        eprintln!(
            "q4_K_q8_K nrc2-NEON-vs-generic: naive band {worst_naive:.3e} (ledger form) | \
             term-aware worst |got-want|/(1e-5*sum|t|+1e-6) = {worst_term_ratio:.4} over \
             16 seeds x 4 lanes (k=11008)"
        );
        assert!(
            worst_term_ratio <= 1.0,
            "the term-aware band must hold on every draw"
        );
    }

    #[test]
    fn test_mul_mat_q_q4k_batched_matches_perdot() {
        if !mmla_arm_active() {
            eprintln!("SKIP: MMLA arm inactive");
            return;
        }
        // THE SEAM GATE for the Q4K arm (seam re-enabled by the exit
        // table: the NEON-MMLA tile at 1.25-1.27x vs 4x nrc1)
        use crate::ggml::mul_mat::mul_mat_q;
        use crate::ggml::GgmlType;
        let mut rng = Rng::new(0x4AC2E);
        let (m, n, k) = (4usize, 6usize, 4096);
        let nb = n * (k / 256);
        let mut w = Vec::with_capacity(nb * 144);
        for _ in 0..nb {
            let blk = make_q4k(&mut rng);
            let bytes: [u8; 144] = unsafe { std::mem::transmute(blk) };
            w.extend_from_slice(&bytes);
        }
        let src1: Vec<f32> = (0..m * k)
            .map(|_| (rng.next_u64() % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        let mut dst_batched = vec![0.0f32; m * n];
        mul_mat_q(GgmlType::Q4K, &w, &src1, &mut dst_batched, m, n, k);

        let act_row_bytes = crate::ggml::quantize::quantized_row_size(k, GgmlType::Q8K);
        let mut act = vec![0u8; m * act_row_bytes];
        for row in 0..m {
            crate::ggml::quantize::quantize_activations(
                &src1[row * k..(row + 1) * k],
                &mut act[row * act_row_bytes..(row + 1) * act_row_bytes],
                GgmlType::Q8K,
            );
        }
        let mut dst_ref = vec![0.0f32; m * n];
        for r in 0..m {
            let y: &[BlockQ8K] = unsafe {
                std::slice::from_raw_parts(
                    act.as_ptr().add(r * act_row_bytes) as *const BlockQ8K,
                    k / 256,
                )
            };
            for c in 0..n {
                let x: &[BlockQ4K] = unsafe {
                    std::slice::from_raw_parts(
                        w.as_ptr().add(c * 144 * (k / 256)) as *const BlockQ4K,
                        k / 256,
                    )
                };
                dst_ref[r * n + c] =
                    unsafe { super::super::quants_llama_neon::ggml_vec_dot_q4_k_q8_k(k, x, y) };
            }
        }
        for (i, (g, wnt)) in dst_batched.iter().zip(&dst_ref).enumerate() {
            let d = (g - wnt).abs();
            assert!(
                d <= 1e-4 * wnt.abs().max(1.0),
                "batched mul_mat (Q4K) diverged at {i}: batched={g} per-dot={wnt}"
            );
        }
    }

    #[test]
    fn test_q4_1_q8_1_nrc2_matches_nrc1() {
        if !mmla_arm_active() {
            eprintln!("SKIP: MMLA arm inactive (no i8mm / TEMPURA_NO_MMLA)");
            return;
        }
        let mut rng = Rng::new(0x41C2D);
        for k in [32usize, 33 * 32, 4096, 11008] {
            let nb = k / 32;
            let x0: Vec<BlockQ4_1> = (0..nb).map(|_| make_q4_1(&mut rng)).collect();
            let x1: Vec<BlockQ4_1> = (0..nb).map(|_| make_q4_1(&mut rng)).collect();
            let y0: Vec<BlockQ8_1> = (0..nb).map(|_| make_q8_1(&mut rng)).collect();
            let y1: Vec<BlockQ8_1> = (0..nb).map(|_| make_q8_1(&mut rng)).collect();
            let want = [
                unsafe { super::super::quants_llama_neon::ggml_vec_dot_q4_1_q8_1(k, &x0, &y0) },
                unsafe { super::super::quants_llama_neon::ggml_vec_dot_q4_1_q8_1(k, &x1, &y0) },
                unsafe { super::super::quants_llama_neon::ggml_vec_dot_q4_1_q8_1(k, &x0, &y1) },
                unsafe { super::super::quants_llama_neon::ggml_vec_dot_q4_1_q8_1(k, &x1, &y1) },
            ];
            let mut got = [0.0f32; 4];
            unsafe { ggml_vec_dot_q4_1_q8_1_nrc2(k, &mut got, &x0, &x1, &y0, &y1) };
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                check_close(*g, *w, 1e-4, &format!("q4_1 nrc2 tile lane {i} k={k}"));
            }
        }
    }

    #[test]
    fn test_q4_1_q8_1_nrc2_matches_generic() {
        if !mmla_arm_active() {
            eprintln!("SKIP: MMLA arm inactive");
            return;
        }
        // the tile's four dots vs the scalar generic (the band class:
        // per-block fused vmlaq + lane-tree epilogue vs the generic's
        // sequential per-block adds)
        let mut rng = Rng::new(0x41C2E);
        let k = 4096;
        let nb = k / 32;
        let x0: Vec<BlockQ4_1> = (0..nb).map(|_| make_q4_1(&mut rng)).collect();
        let x1: Vec<BlockQ4_1> = (0..nb).map(|_| make_q4_1(&mut rng)).collect();
        let y0: Vec<BlockQ8_1> = (0..nb).map(|_| make_q8_1(&mut rng)).collect();
        let y1: Vec<BlockQ8_1> = (0..nb).map(|_| make_q8_1(&mut rng)).collect();
        let want = [
            super::super::quants_llama_generic::ggml_vec_dot_q4_1_q8_1_generic(k, &x0, &y0),
            super::super::quants_llama_generic::ggml_vec_dot_q4_1_q8_1_generic(k, &x1, &y0),
            super::super::quants_llama_generic::ggml_vec_dot_q4_1_q8_1_generic(k, &x0, &y1),
            super::super::quants_llama_generic::ggml_vec_dot_q4_1_q8_1_generic(k, &x1, &y1),
        ];
        let mut got = [0.0f32; 4];
        unsafe { ggml_vec_dot_q4_1_q8_1_nrc2(k, &mut got, &x0, &x1, &y0, &y1) };
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            check_close(
                *g,
                *w,
                1e-4,
                &format!("q4_1 nrc2-vs-generic lane {i} k={k}"),
            );
        }
    }

    #[test]
    fn test_mul_mat_q_q4_1_batched_matches_perdot() {
        if !mmla_arm_active() {
            eprintln!("SKIP: MMLA arm inactive");
            return;
        }
        // THE SEAM GATE: mul_mat_q with even m/n must match the per-dot
        // computation within the standing band (the batched path engages
        // only on even dims; odd dims fall through unchanged).
        use crate::ggml::mul_mat::mul_mat_q;
        use crate::ggml::GgmlType;
        let mut rng = Rng::new(0x41C2F);
        let (m, n, k) = (4usize, 6usize, 4096);
        let nb = n * (k / 32);
        let mut w = Vec::with_capacity(nb * 20);
        for _ in 0..nb {
            let blk = make_q4_1(&mut rng);
            let bytes: [u8; 20] = unsafe { std::mem::transmute(blk) };
            w.extend_from_slice(&bytes);
        }
        let src1: Vec<f32> = (0..m * k)
            .map(|_| (rng.next_u64() % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        let mut dst_batched = vec![0.0f32; m * n];
        mul_mat_q(GgmlType::Q4_1, &w, &src1, &mut dst_batched, m, n, k);

        // the per-dot reference: same weights/activations through the
        // nrc==1 alias (activations quantized by the same quantizer)
        let act_row_bytes = crate::ggml::quantize::quantized_row_size(k, GgmlType::Q8_1);
        let mut act = vec![0u8; m * act_row_bytes];
        for row in 0..m {
            crate::ggml::quantize::quantize_activations(
                &src1[row * k..(row + 1) * k],
                &mut act[row * act_row_bytes..(row + 1) * act_row_bytes],
                GgmlType::Q8_1,
            );
        }
        let mut dst_ref = vec![0.0f32; m * n];
        for r in 0..m {
            let y: &[BlockQ8_1] = unsafe {
                std::slice::from_raw_parts(
                    act.as_ptr().add(r * act_row_bytes) as *const BlockQ8_1,
                    k / 32,
                )
            };
            for c in 0..n {
                let x: &[BlockQ4_1] = unsafe {
                    std::slice::from_raw_parts(
                        w.as_ptr().add(c * 20 * (k / 32)) as *const BlockQ4_1,
                        k / 32,
                    )
                };
                dst_ref[r * n + c] =
                    unsafe { super::super::quants_llama_neon::ggml_vec_dot_q4_1_q8_1(k, x, y) };
            }
        }
        for (i, (g, wnt)) in dst_batched.iter().zip(&dst_ref).enumerate() {
            let d = (g - wnt).abs();
            assert!(
                d <= 1e-4 * wnt.abs().max(1.0),
                "batched mul_mat diverged at {i}: batched={g} per-dot={wnt}"
            );
        }
    }

    #[test]
    fn test_q4_0_q8_0_nrc2_matches_nrc1() {
        if !mmla_arm_active() {
            eprintln!("SKIP: MMLA arm inactive (no i8mm / TEMPURA_NO_MMLA)");
            return;
        }
        let mut rng = Rng::new(0x41C3A);
        for k in [32usize, 33 * 32, 4096, 11008] {
            let nb = k / 32;
            let x0: Vec<BlockQ4_0> = (0..nb).map(|_| make_q4_0(&mut rng)).collect();
            let x1: Vec<BlockQ4_0> = (0..nb).map(|_| make_q4_0(&mut rng)).collect();
            let y0: Vec<BlockQ8_0> = (0..nb).map(|_| make_q8_0(&mut rng)).collect();
            let y1: Vec<BlockQ8_0> = (0..nb).map(|_| make_q8_0(&mut rng)).collect();
            // the per-dot baseline is q4_0's own nrc==1 wrapper chain
            // (SVE-first on this hardware; NEON/scalar elsewhere)
            let want = [
                unsafe { ggml_vec_dot_q4_0_q8_0(k, &x0, &y0) },
                unsafe { ggml_vec_dot_q4_0_q8_0(k, &x1, &y0) },
                unsafe { ggml_vec_dot_q4_0_q8_0(k, &x0, &y1) },
                unsafe { ggml_vec_dot_q4_0_q8_0(k, &x1, &y1) },
            ];
            let mut got = [0.0f32; 4];
            unsafe { ggml_vec_dot_q4_0_q8_0_nrc2(k, &mut got, &x0, &x1, &y0, &y1) };
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                check_close(*g, *w, 1e-4, &format!("q4_0 nrc2 tile lane {i} k={k}"));
            }
        }
    }

    #[test]
    fn test_q4_0_q8_0_nrc2_matches_generic() {
        if !mmla_arm_active() {
            eprintln!("SKIP: MMLA arm inactive");
            return;
        }
        // the tile's four dots vs the scalar generic (the band class:
        // per-block fused vmlaq + lane-tree epilogue vs the generic's
        // sequential per-block adds)
        let mut rng = Rng::new(0x41C3B);
        let k = 4096;
        let nb = k / 32;
        let x0: Vec<BlockQ4_0> = (0..nb).map(|_| make_q4_0(&mut rng)).collect();
        let x1: Vec<BlockQ4_0> = (0..nb).map(|_| make_q4_0(&mut rng)).collect();
        let y0: Vec<BlockQ8_0> = (0..nb).map(|_| make_q8_0(&mut rng)).collect();
        let y1: Vec<BlockQ8_0> = (0..nb).map(|_| make_q8_0(&mut rng)).collect();
        let want = [
            super::super::quants_llama_generic::ggml_vec_dot_q4_0_q8_0_generic(k, &x0, &y0),
            super::super::quants_llama_generic::ggml_vec_dot_q4_0_q8_0_generic(k, &x1, &y0),
            super::super::quants_llama_generic::ggml_vec_dot_q4_0_q8_0_generic(k, &x0, &y1),
            super::super::quants_llama_generic::ggml_vec_dot_q4_0_q8_0_generic(k, &x1, &y1),
        ];
        let mut got = [0.0f32; 4];
        unsafe { ggml_vec_dot_q4_0_q8_0_nrc2(k, &mut got, &x0, &x1, &y0, &y1) };
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            check_close(
                *g,
                *w,
                1e-4,
                &format!("q4_0 nrc2-vs-generic lane {i} k={k}"),
            );
        }
    }

    #[test]
    fn test_mul_mat_q_q4_0_batched_matches_perdot() {
        if !mmla_arm_active() {
            eprintln!("SKIP: MMLA arm inactive");
            return;
        }
        // THE SEAM GATE: mul_mat_q with even m/n must match the per-dot
        // computation within the standing band (the batched path engages
        // only on even dims; odd dims fall through unchanged).
        use crate::ggml::mul_mat::mul_mat_q;
        use crate::ggml::GgmlType;
        let mut rng = Rng::new(0x41C3C);
        let (m, n, k) = (4usize, 6usize, 4096);
        let nb = n * (k / 32);
        let mut w = Vec::with_capacity(nb * 18);
        for _ in 0..nb {
            let blk = make_q4_0(&mut rng);
            let bytes: [u8; 18] = unsafe { std::mem::transmute(blk) };
            w.extend_from_slice(&bytes);
        }
        let src1: Vec<f32> = (0..m * k)
            .map(|_| (rng.next_u64() % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        let mut dst_batched = vec![0.0f32; m * n];
        mul_mat_q(GgmlType::Q4_0, &w, &src1, &mut dst_batched, m, n, k);

        // the per-dot reference: same weights/activations through the
        // nrc==1 wrapper (activations quantized by the same quantizer)
        let act_row_bytes = crate::ggml::quantize::quantized_row_size(k, GgmlType::Q8_0);
        let mut act = vec![0u8; m * act_row_bytes];
        for row in 0..m {
            crate::ggml::quantize::quantize_activations(
                &src1[row * k..(row + 1) * k],
                &mut act[row * act_row_bytes..(row + 1) * act_row_bytes],
                GgmlType::Q8_0,
            );
        }
        let mut dst_ref = vec![0.0f32; m * n];
        for r in 0..m {
            let y: &[BlockQ8_0] = unsafe {
                std::slice::from_raw_parts(
                    act.as_ptr().add(r * act_row_bytes) as *const BlockQ8_0,
                    k / 32,
                )
            };
            for c in 0..n {
                let x: &[BlockQ4_0] = unsafe {
                    std::slice::from_raw_parts(
                        w.as_ptr().add(c * 18 * (k / 32)) as *const BlockQ4_0,
                        k / 32,
                    )
                };
                dst_ref[r * n + c] = unsafe { ggml_vec_dot_q4_0_q8_0(k, x, y) };
            }
        }
        for (i, (g, wnt)) in dst_batched.iter().zip(&dst_ref).enumerate() {
            let d = (g - wnt).abs();
            assert!(
                d <= 1e-4 * wnt.abs().max(1.0),
                "batched mul_mat diverged at {i}: batched={g} per-dot={wnt}"
            );
        }
    }

    #[test]
    fn test_q6_k_q8_k_sve_band_probe() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let mut worst = 0.0f64;
        for seed in 0..16 {
            let mut rng = Rng::new(0x6C0F0 + seed);
            let k = 11008;
            let x: Vec<BlockQ6K> = (0..k / 256).map(|_| make_q6k(&mut rng)).collect();
            let y: Vec<BlockQ8K> = (0..k / 256).map(|_| make_q8k(&mut rng)).collect();
            let want =
                super::super::quants_llama_generic::ggml_vec_dot_q6_k_q8_k_generic(k, &x, &y);
            let got = unsafe { ggml_vec_dot_q6_k_q8_k_sve_vl128(k, &x, &y) };
            worst = worst.max(((got - want).abs() / want.abs().max(1.0)) as f64);
        }
        eprintln!("q6_K_q8_K SVE-vs-generic band: {worst:.3e} over 16 seeds (k=11008)");
        assert!(worst < 1e-4, "band {worst:.3e} exceeds the 1e-4 class");
    }

    #[test]
    fn test_q4_k_q8_k_sve_band_probe() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let mut worst = 0.0f64;
        for seed in 0..16 {
            let mut rng = Rng::new(0x4A1D0 + seed);
            let k = 11008;
            let x: Vec<BlockQ4K> = (0..k / 256).map(|_| make_q4k(&mut rng)).collect();
            let y: Vec<BlockQ8K> = (0..k / 256).map(|_| make_q8k(&mut rng)).collect();
            let want =
                super::super::quants_llama_generic::ggml_vec_dot_q4_k_q8_k_generic(k, &x, &y);
            let got = unsafe { ggml_vec_dot_q4_k_q8_k_sve_vl128(k, &x, &y) };
            worst = worst.max(((got - want).abs() / want.abs().max(1.0)) as f64);
        }
        eprintln!("q4_K_q8_K SVE-vs-generic band: {worst:.3e} over 16 seeds (k=11008)");
        assert!(worst < 1e-4, "band {worst:.3e} exceeds the 1e-4 class");
    }

    #[test]
    fn test_q3_k_q8_k_sve_band_probe() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let mut worst = 0.0f64;
        for seed in 0..16 {
            let mut rng = Rng::new(0x3CAF0 + seed);
            let k = 11008;
            let x: Vec<BlockQ3K> = (0..k / 256).map(|_| make_q3k(&mut rng)).collect();
            let y: Vec<BlockQ8K> = (0..k / 256).map(|_| make_q8k(&mut rng)).collect();
            let want =
                super::super::quants_llama_generic::ggml_vec_dot_q3_k_q8_k_generic(k, &x, &y);
            let got = unsafe { ggml_vec_dot_q3_k_q8_k_sve_vl128(k, &x, &y) };
            worst = worst.max(((got - want).abs() / want.abs().max(1.0)) as f64);
        }
        eprintln!("q3_K_q8_K SVE-vs-generic band: {worst:.3e} over 16 seeds (k=11008)");
        assert!(worst < 1e-4, "band {worst:.3e} exceeds the 1e-4 class");
    }

    #[test]
    fn test_q2_k_q8_k_sve_band_probe() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let mut worst = 0.0f64;
        for seed in 0..16 {
            let mut rng = Rng::new(0x2C0F0 + seed);
            let k = 11008;
            let x: Vec<BlockQ2K> = (0..k / 256).map(|_| make_q2k(&mut rng)).collect();
            let y: Vec<BlockQ8K> = (0..k / 256).map(|_| make_q8k(&mut rng)).collect();
            let want =
                super::super::quants_llama_generic::ggml_vec_dot_q2_k_q8_k_generic(k, &x, &y);
            let got = unsafe { ggml_vec_dot_q2_k_q8_k_sve_vl128(k, &x, &y) };
            worst = worst.max(((got - want).abs() / want.abs().max(1.0)) as f64);
        }
        eprintln!("q2_K_q8_K SVE-vs-generic band: {worst:.3e} over 16 seeds (k=11008)");
        assert!(worst < 1e-4, "band {worst:.3e} exceeds the 1e-4 class");
    }

    #[test]
    fn test_q5_1_q8_1_sve_band_probe() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let mut worst = 0.0f64;
        for seed in 0..16 {
            let mut rng = Rng::new(0x51C60 + seed);
            let k = 11008;
            let x: Vec<BlockQ5_1> = (0..k / 32).map(|_| make_q5_1(&mut rng)).collect();
            let y: Vec<BlockQ8_1> = (0..k / 32).map(|_| make_q8_1(&mut rng)).collect();
            let want =
                super::super::quants_llama_generic::ggml_vec_dot_q5_1_q8_1_generic(k, &x, &y);
            let got = unsafe { ggml_vec_dot_q5_1_q8_1_sve_vl128(k, &x, &y) };
            worst = worst.max(((got - want).abs() / want.abs().max(1.0)) as f64);
        }
        eprintln!("q5_1_q8_1 SVE-vs-generic band: {worst:.3e} over 16 seeds (k=11008)");
        assert!(worst < 1e-4, "band {worst:.3e} exceeds the 1e-4 class");
    }

    #[test]
    fn test_q5_0_q8_0_sve_band_probe() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let mut worst = 0.0f64;
        for seed in 0..16 {
            let mut rng = Rng::new(0x5A0D0 + seed);
            let k = 11008;
            let x: Vec<BlockQ5_0> = (0..k / 32).map(|_| make_q5_0(&mut rng)).collect();
            let y: Vec<BlockQ8_0> = (0..k / 32).map(|_| make_q8_0(&mut rng)).collect();
            let want =
                super::super::quants_llama_generic::ggml_vec_dot_q5_0_q8_0_generic(k, &x, &y);
            let got = unsafe { ggml_vec_dot_q5_0_q8_0_sve_vl128(k, &x, &y) };
            worst = worst.max(((got - want).abs() / want.abs().max(1.0)) as f64);
        }
        eprintln!("q5_0_q8_0 SVE-vs-generic band: {worst:.3e} over 16 seeds (k=11008)");
        assert!(worst < 1e-4, "band {worst:.3e} exceeds the 1e-4 class");
    }
}

// ---------------------------------------------------------------------------
// C-vector crossval arms (the shard-b pattern): run the RAW SVE kernel on
// the tests-ggml vectors carrying ggml's own dot outputs. The scalar
// registry's arms assert bit-exact (same op order); the SVE arms assert the
// reassociation band (ulps printed, fail-closed on missing vectors under
// TEMPURA_CROSSVAL_STRICT).
// ---------------------------------------------------------------------------
#[cfg(test)]
mod crossval {
    use super::super::blocks::{
        BlockQ2K, BlockQ3K, BlockQ4K, BlockQ4_0, BlockQ5_0, BlockQ5_1, BlockQ6K, BlockQ8K,
        BlockQ8_0, BlockQ8_1,
    };
    use super::*;

    fn strict() -> bool {
        std::env::var("TEMPURA_CROSSVAL_STRICT")
            .map(|v| v != "0")
            .unwrap_or(false)
    }

    fn load_bin(name: &str) -> Option<Vec<u8>> {
        let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default();
        let workspace = std::path::Path::new(&manifest)
            .parent()
            .unwrap_or(std::path::Path::new("."));
        std::fs::read(workspace.join("tests-ggml").join(name)).ok()
    }

    fn load_f32(name: &str) -> Option<f32> {
        let b = load_bin(name)?;
        Some(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn assert_band(case: &str, got: f32, expected: f32, tol: f32) {
        let abs = (got - expected).abs();
        let ulps = (got.to_bits() as i64 - expected.to_bits() as i64).unsigned_abs();
        eprintln!("{case}: got={got:.8} expected={expected:.8} ulps={ulps} abs={abs:.3e}");
        assert!(
            abs <= tol * expected.abs().max(1.0),
            "{case}: SVE {got:.8} ({:#x}) vs ggml {expected:.8} ({:#x}), ulps={ulps} \
             -- reassociation band violated (ggml scalar-generic oracle)",
            got.to_bits(),
            expected.to_bits()
        );
    }

    /// The q4_0 C-vector pair (single-block-row k=256 + mb k=1024) through
    /// the raw SVE kernel.
    #[test]
    fn ggml_crossval_dot_q4_0_sve() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let (Some(w), Some(a)) = (
            load_bin("q4_0_quantized.bin"),
            load_bin("q4_0_q8_0_activations.bin"),
        ) else {
            if strict() {
                panic!("STRICT: missing q4_0 vectors (run tests-ggml/run_crossval.sh)");
            }
            eprintln!("SKIP: q4_0 vectors not generated");
            return;
        };
        let Some(expected) = load_f32("q4_0_ggml_dot.bin") else {
            if strict() {
                panic!("STRICT: missing q4_0_ggml_dot.bin");
            }
            eprintln!("SKIP: q4_0 dot vector not generated");
            return;
        };
        let n = 256;
        let x: &[BlockQ4_0] =
            unsafe { std::slice::from_raw_parts(w.as_ptr() as *const BlockQ4_0, n / 32) };
        let y: &[BlockQ8_0] =
            unsafe { std::slice::from_raw_parts(a.as_ptr() as *const BlockQ8_0, n / 32) };
        let got = unsafe { ggml_vec_dot_q4_0_q8_0_sve_vl128(n, x, y) };
        assert_band("Q4_0 x Q8_0 dot (SVE)", got, expected, 1e-4);
    }

    #[test]
    fn ggml_crossval_dot_q4_0_mb_sve() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let (Some(w), Some(a)) = (
            load_bin("q4_0_mb_weights.bin"),
            load_bin("q4_0_mb_activations.bin"),
        ) else {
            if strict() {
                panic!("STRICT: missing q4_0 mb vectors (run tests-ggml/run_crossval.sh)");
            }
            eprintln!("SKIP: q4_0 mb vectors not generated");
            return;
        };
        let Some(expected) = load_f32("q4_0_mb_ggml_dot.bin") else {
            if strict() {
                panic!("STRICT: missing q4_0_mb_ggml_dot.bin");
            }
            eprintln!("SKIP: q4_0 mb dot vector not generated");
            return;
        };
        let n = 1024;
        let x: &[BlockQ4_0] =
            unsafe { std::slice::from_raw_parts(w.as_ptr() as *const BlockQ4_0, n / 32) };
        let y: &[BlockQ8_0] =
            unsafe { std::slice::from_raw_parts(a.as_ptr() as *const BlockQ8_0, n / 32) };
        let got = unsafe { ggml_vec_dot_q4_0_q8_0_sve_vl128(n, x, y) };
        assert_band("Q4_0 x Q8_0 mb dot (SVE)", got, expected, 1e-4);
    }

    /// The q4_0 C-vector pair through the nrc==2 MMLA TILE, single-block
    /// k=256 arm. The oracle carries ONE (x, y) pair, so the tile runs in
    /// its degenerate form (x0 == x1, y0 == y1): all four lanes must land
    /// on ggml's own dot within the band. Lane-ORDER discrimination comes
    /// from the random-data vs-nrc1 tile gate (all-distinct rows); this
    /// arm anchors the tile's numerics to the EXTERNAL ggml oracle.
    #[test]
    fn ggml_crossval_dot_q4_0_nrc2_mmla() {
        if !mmla_arm_active() {
            eprintln!("SKIP: MMLA arm inactive");
            return;
        }
        let (Some(w), Some(a)) = (
            load_bin("q4_0_quantized.bin"),
            load_bin("q4_0_q8_0_activations.bin"),
        ) else {
            if strict() {
                panic!("STRICT: missing q4_0 vectors (run tests-ggml/run_crossval.sh)");
            }
            eprintln!("SKIP: q4_0 vectors not generated");
            return;
        };
        let Some(expected) = load_f32("q4_0_ggml_dot.bin") else {
            if strict() {
                panic!("STRICT: missing q4_0_ggml_dot.bin");
            }
            eprintln!("SKIP: q4_0 dot vector not generated");
            return;
        };
        let n = 256;
        let x: &[BlockQ4_0] =
            unsafe { std::slice::from_raw_parts(w.as_ptr() as *const BlockQ4_0, n / 32) };
        let y: &[BlockQ8_0] =
            unsafe { std::slice::from_raw_parts(a.as_ptr() as *const BlockQ8_0, n / 32) };
        let mut got = [0.0f32; 4];
        unsafe { ggml_vec_dot_q4_0_q8_0_nrc2(n, &mut got, x, x, y, y) };
        for (lane, g) in got.iter().enumerate() {
            assert_band(
                &format!("Q4_0 x Q8_0 nrc2 tile lane {lane} (MMLA)"),
                *g,
                expected,
                1e-4,
            );
        }
    }

    /// The q4_0 mb C-vector through the nrc==2 MMLA tile (k=1024, the
    /// degenerate x0==x1 / y0==y1 form — the single-arm comment above).
    #[test]
    fn ggml_crossval_dot_q4_0_mb_nrc2_mmla() {
        if !mmla_arm_active() {
            eprintln!("SKIP: MMLA arm inactive");
            return;
        }
        let (Some(w), Some(a)) = (
            load_bin("q4_0_mb_weights.bin"),
            load_bin("q4_0_mb_activations.bin"),
        ) else {
            if strict() {
                panic!("STRICT: missing q4_0 mb vectors (run tests-ggml/run_crossval.sh)");
            }
            eprintln!("SKIP: q4_0 mb vectors not generated");
            return;
        };
        let Some(expected) = load_f32("q4_0_mb_ggml_dot.bin") else {
            if strict() {
                panic!("STRICT: missing q4_0_mb_ggml_dot.bin");
            }
            eprintln!("SKIP: q4_0 mb dot vector not generated");
            return;
        };
        let n = 1024;
        let x: &[BlockQ4_0] =
            unsafe { std::slice::from_raw_parts(w.as_ptr() as *const BlockQ4_0, n / 32) };
        let y: &[BlockQ8_0] =
            unsafe { std::slice::from_raw_parts(a.as_ptr() as *const BlockQ8_0, n / 32) };
        let mut got = [0.0f32; 4];
        unsafe { ggml_vec_dot_q4_0_q8_0_nrc2(n, &mut got, x, x, y, y) };
        for (lane, g) in got.iter().enumerate() {
            assert_band(
                &format!("Q4_0 x Q8_0 nrc2 tile lane {lane} mb (MMLA)"),
                *g,
                expected,
                1e-4,
            );
        }
    }

    /// The q8_0 C-vector through the raw SVE kernel (the C side quantized
    /// the same src twice — weights + activations are byte-identical Q8_0
    /// rows; the scalar arm's comment records this).
    /// The q5_0 C-vector pair through the raw SVE kernel (the
    /// predicate-from-qh 5th-bit trick rides the same oracle).
    #[test]
    fn ggml_crossval_dot_q5_0_sve() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let (Some(w), Some(a)) = (
            load_bin("q5_0_quantized.bin"),
            load_bin("q5_0_q8_0_activations.bin"),
        ) else {
            if strict() {
                panic!("STRICT: missing q5_0 vectors (run tests-ggml/run_crossval.sh)");
            }
            eprintln!("SKIP: q5_0 vectors not generated");
            return;
        };
        let Some(expected) = load_f32("q5_0_ggml_dot.bin") else {
            if strict() {
                panic!("STRICT: missing q5_0_ggml_dot.bin");
            }
            eprintln!("SKIP: q5_0 dot vector not generated");
            return;
        };
        let n = 256;
        let x: &[BlockQ5_0] =
            unsafe { std::slice::from_raw_parts(w.as_ptr() as *const BlockQ5_0, n / 32) };
        let y: &[BlockQ8_0] =
            unsafe { std::slice::from_raw_parts(a.as_ptr() as *const BlockQ8_0, n / 32) };
        let got = unsafe { ggml_vec_dot_q5_0_q8_0_sve_vl128(n, x, y) };
        assert_band("Q5_0 x Q8_0 dot (SVE)", got, expected, 1e-4);
    }

    #[test]
    fn ggml_crossval_dot_q5_0_mb_sve() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let (Some(w), Some(a)) = (
            load_bin("q5_0_mb_weights.bin"),
            load_bin("q5_0_mb_activations.bin"),
        ) else {
            if strict() {
                panic!("STRICT: missing q5_0 mb vectors (run tests-ggml/run_crossval.sh)");
            }
            eprintln!("SKIP: q5_0 mb vectors not generated");
            return;
        };
        let Some(expected) = load_f32("q5_0_mb_ggml_dot.bin") else {
            if strict() {
                panic!("STRICT: missing q5_0_mb_ggml_dot.bin");
            }
            eprintln!("SKIP: q5_0 mb dot vector not generated");
            return;
        };
        let n = 1024;
        let x: &[BlockQ5_0] =
            unsafe { std::slice::from_raw_parts(w.as_ptr() as *const BlockQ5_0, n / 32) };
        let y: &[BlockQ8_0] =
            unsafe { std::slice::from_raw_parts(a.as_ptr() as *const BlockQ8_0, n / 32) };
        let got = unsafe { ggml_vec_dot_q5_0_q8_0_sve_vl128(n, x, y) };
        assert_band("Q5_0 x Q8_0 mb dot (SVE)", got, expected, 1e-4);
    }

    /// The q5_1 C-vector pair through the raw SVE kernel.
    #[test]
    fn ggml_crossval_dot_q5_1_sve() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let (Some(w), Some(a)) = (
            load_bin("q5_1_quantized.bin"),
            load_bin("q5_1_q8_1_activations.bin"),
        ) else {
            if strict() {
                panic!("STRICT: missing q5_1 vectors (run tests-ggml/run_crossval.sh)");
            }
            eprintln!("SKIP: q5_1 vectors not generated");
            return;
        };
        let Some(expected) = load_f32("q5_1_ggml_dot.bin") else {
            if strict() {
                panic!("STRICT: missing q5_1_ggml_dot.bin");
            }
            eprintln!("SKIP: q5_1 dot vector not generated");
            return;
        };
        let n = 256;
        let x: &[BlockQ5_1] =
            unsafe { std::slice::from_raw_parts(w.as_ptr() as *const BlockQ5_1, n / 32) };
        let y: &[BlockQ8_1] =
            unsafe { std::slice::from_raw_parts(a.as_ptr() as *const BlockQ8_1, n / 32) };
        let got = unsafe { ggml_vec_dot_q5_1_q8_1_sve_vl128(n, x, y) };
        assert_band("Q5_1 x Q8_1 dot (SVE)", got, expected, 1e-4);
    }

    #[test]
    fn ggml_crossval_dot_q5_1_mb_sve() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let (Some(w), Some(a)) = (
            load_bin("q5_1_mb_weights.bin"),
            load_bin("q5_1_mb_activations.bin"),
        ) else {
            if strict() {
                panic!("STRICT: missing q5_1 mb vectors (run tests-ggml/run_crossval.sh)");
            }
            eprintln!("SKIP: q5_1 mb vectors not generated");
            return;
        };
        let Some(expected) = load_f32("q5_1_mb_ggml_dot.bin") else {
            if strict() {
                panic!("STRICT: missing q5_1_mb_ggml_dot.bin");
            }
            eprintln!("SKIP: q5_1 mb dot vector not generated");
            return;
        };
        let n = 1024;
        let x: &[BlockQ5_1] =
            unsafe { std::slice::from_raw_parts(w.as_ptr() as *const BlockQ5_1, n / 32) };
        let y: &[BlockQ8_1] =
            unsafe { std::slice::from_raw_parts(a.as_ptr() as *const BlockQ8_1, n / 32) };
        let got = unsafe { ggml_vec_dot_q5_1_q8_1_sve_vl128(n, x, y) };
        assert_band("Q5_1 x Q8_1 mb dot (SVE)", got, expected, 1e-4);
    }

    /// The q2_K C-vector through the raw SVE kernel (single k=256 + the
    /// mb k=1024 pair -- the #47 close-out's recorded mb-vector oracle
    /// gap, closed 2026-12-28).
    #[test]
    fn ggml_crossval_dot_q2k_sve() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let (Some(w), Some(a)) = (
            load_bin("q2k_quantized.bin"),
            load_bin("q2k_q8k_activations.bin"),
        ) else {
            if strict() {
                panic!("STRICT: missing q2k vectors (run tests-ggml/run_crossval.sh)");
            }
            eprintln!("SKIP: q2k vectors not generated");
            return;
        };
        let Some(expected) = load_f32("q2k_ggml_dot.bin") else {
            if strict() {
                panic!("STRICT: missing q2k_ggml_dot.bin");
            }
            eprintln!("SKIP: q2k dot vector not generated");
            return;
        };
        let n = 256;
        let x: &[BlockQ2K] =
            unsafe { std::slice::from_raw_parts(w.as_ptr() as *const BlockQ2K, n / 256) };
        let y: &[BlockQ8K] =
            unsafe { std::slice::from_raw_parts(a.as_ptr() as *const BlockQ8K, n / 256) };
        let got = unsafe { ggml_vec_dot_q2_k_q8_k_sve_vl128(n, x, y) };
        assert_band("Q2_K x Q8_K dot (SVE)", got, expected, 1e-4);
    }

    /// The q2_K C-vector mb arm (k=1024, 4 blocks -- the block-stride
    /// regression class).
    #[test]
    fn ggml_crossval_dot_q2k_mb_sve() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let (Some(w), Some(a)) = (
            load_bin("q2k_mb_weights.bin"),
            load_bin("q2k_mb_activations.bin"),
        ) else {
            if strict() {
                panic!("STRICT: missing q2k mb vectors (run tests-ggml/run_crossval.sh)");
            }
            eprintln!("SKIP: q2k mb vectors not generated");
            return;
        };
        let Some(expected) = load_f32("q2k_mb_ggml_dot.bin") else {
            if strict() {
                panic!("STRICT: missing q2k_mb_ggml_dot.bin");
            }
            eprintln!("SKIP: q2k mb dot vector not generated");
            return;
        };
        let n = 1024;
        let x: &[BlockQ2K] =
            unsafe { std::slice::from_raw_parts(w.as_ptr() as *const BlockQ2K, n / 256) };
        let y: &[BlockQ8K] =
            unsafe { std::slice::from_raw_parts(a.as_ptr() as *const BlockQ8K, n / 256) };
        let got = unsafe { ggml_vec_dot_q2_k_q8_k_sve_vl128(n, x, y) };
        assert_band("Q2_K x Q8_K mb dot (SVE)", got, expected, 1e-4);
    }

    /// The q3_K C-vector through the raw SVE kernel (single + the mb pair,
    /// q2k's sibling arm).
    #[test]
    fn ggml_crossval_dot_q3k_sve() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let (Some(w), Some(a)) = (
            load_bin("q3k_quantized.bin"),
            load_bin("q3k_q8k_activations.bin"),
        ) else {
            if strict() {
                panic!("STRICT: missing q3k vectors (run tests-ggml/run_crossval.sh)");
            }
            eprintln!("SKIP: q3k vectors not generated");
            return;
        };
        let Some(expected) = load_f32("q3k_ggml_dot.bin") else {
            if strict() {
                panic!("STRICT: missing q3k_ggml_dot.bin");
            }
            eprintln!("SKIP: q3k dot vector not generated");
            return;
        };
        let n = 256;
        let x: &[BlockQ3K] =
            unsafe { std::slice::from_raw_parts(w.as_ptr() as *const BlockQ3K, n / 256) };
        let y: &[BlockQ8K] =
            unsafe { std::slice::from_raw_parts(a.as_ptr() as *const BlockQ8K, n / 256) };
        let got = unsafe { ggml_vec_dot_q3_k_q8_k_sve_vl128(n, x, y) };
        assert_band("Q3_K x Q8_K dot (SVE)", got, expected, 1e-4);
    }

    /// The q3_K C-vector mb arm (k=1024, 4 blocks -- the block-stride
    /// regression class).
    #[test]
    fn ggml_crossval_dot_q3k_mb_sve() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let (Some(w), Some(a)) = (
            load_bin("q3k_mb_weights.bin"),
            load_bin("q3k_mb_activations.bin"),
        ) else {
            if strict() {
                panic!("STRICT: missing q3k mb vectors (run tests-ggml/run_crossval.sh)");
            }
            eprintln!("SKIP: q3k mb vectors not generated");
            return;
        };
        let Some(expected) = load_f32("q3k_mb_ggml_dot.bin") else {
            if strict() {
                panic!("STRICT: missing q3k_mb_ggml_dot.bin");
            }
            eprintln!("SKIP: q3k mb dot vector not generated");
            return;
        };
        let n = 1024;
        let x: &[BlockQ3K] =
            unsafe { std::slice::from_raw_parts(w.as_ptr() as *const BlockQ3K, n / 256) };
        let y: &[BlockQ8K] =
            unsafe { std::slice::from_raw_parts(a.as_ptr() as *const BlockQ8K, n / 256) };
        let got = unsafe { ggml_vec_dot_q3_k_q8_k_sve_vl128(n, x, y) };
        assert_band("Q3_K x Q8_K mb dot (SVE)", got, expected, 1e-4);
    }

    /// The q4_K C-vector pair through the raw SVE kernel (both variants
    /// exist for q4k).
    #[test]
    fn ggml_crossval_dot_q4k_sve() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let (Some(w), Some(a)) = (
            load_bin("q4k_quantized.bin"),
            load_bin("q4k_q8k_activations.bin"),
        ) else {
            if strict() {
                panic!("STRICT: missing q4k vectors (run tests-ggml/run_crossval.sh)");
            }
            eprintln!("SKIP: q4k vectors not generated");
            return;
        };
        let Some(expected) = load_f32("q4k_ggml_dot.bin") else {
            if strict() {
                panic!("STRICT: missing q4k_ggml_dot.bin");
            }
            eprintln!("SKIP: q4k dot vector not generated");
            return;
        };
        let n = 256;
        let x: &[BlockQ4K] =
            unsafe { std::slice::from_raw_parts(w.as_ptr() as *const BlockQ4K, n / 256) };
        let y: &[BlockQ8K] =
            unsafe { std::slice::from_raw_parts(a.as_ptr() as *const BlockQ8K, n / 256) };
        let got = unsafe { ggml_vec_dot_q4_k_q8_k_sve_vl128(n, x, y) };
        assert_band("Q4_K x Q8_K dot (SVE)", got, expected, 1e-4);
    }

    #[test]
    fn ggml_crossval_dot_q4k_mb_sve() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let (Some(w), Some(a)) = (
            load_bin("q4k_mb_weights.bin"),
            load_bin("q4k_mb_activations.bin"),
        ) else {
            if strict() {
                panic!("STRICT: missing q4k mb vectors (run tests-ggml/run_crossval.sh)");
            }
            eprintln!("SKIP: q4k mb vectors not generated");
            return;
        };
        let Some(expected) = load_f32("q4k_mb_ggml_dot.bin") else {
            if strict() {
                panic!("STRICT: missing q4k_mb_ggml_dot.bin");
            }
            eprintln!("SKIP: q4k mb dot vector not generated");
            return;
        };
        let n = 1024;
        let x: &[BlockQ4K] =
            unsafe { std::slice::from_raw_parts(w.as_ptr() as *const BlockQ4K, n / 256) };
        let y: &[BlockQ8K] =
            unsafe { std::slice::from_raw_parts(a.as_ptr() as *const BlockQ8K, n / 256) };
        let got = unsafe { ggml_vec_dot_q4_k_q8_k_sve_vl128(n, x, y) };
        assert_band("Q4_K x Q8_K mb dot (SVE)", got, expected, 1e-4);
    }

    /// The q4_K C-vector pair through the raw NEON-MMLA nrc==2 kernel as
    /// a duplicated-row 2x2 tile (x0==x1, y0==y1): every lane must
    /// reproduce the ggml-generic dot within the reassociation band.
    /// The duplicated rows pin VALUES to the external oracle; the
    /// DISTINCT-row lane contract is pinned by the tile tests vs
    /// 4x nrc==1.
    #[test]
    fn ggml_crossval_dot_q4k_nrc2_neon() {
        if !neon_mmla_active() {
            eprintln!("SKIP: NEON-MMLA tier inactive");
            return;
        }
        let (Some(w), Some(a)) = (
            load_bin("q4k_quantized.bin"),
            load_bin("q4k_q8k_activations.bin"),
        ) else {
            if strict() {
                panic!("STRICT: missing q4k vectors (run tests-ggml/run_crossval.sh)");
            }
            eprintln!("SKIP: q4k vectors not generated");
            return;
        };
        let Some(expected) = load_f32("q4k_ggml_dot.bin") else {
            if strict() {
                panic!("STRICT: missing q4k_ggml_dot.bin");
            }
            eprintln!("SKIP: q4k dot vector not generated");
            return;
        };
        let n = 256;
        let x: &[BlockQ4K] =
            unsafe { std::slice::from_raw_parts(w.as_ptr() as *const BlockQ4K, n / 256) };
        let y: &[BlockQ8K] =
            unsafe { std::slice::from_raw_parts(a.as_ptr() as *const BlockQ8K, n / 256) };
        let mut got = [0.0f32; 4];
        unsafe { ggml_vec_dot_q4_k_q8_k_nrc2_neon_mmla(n, &mut got, x, x, y, y) };
        for (i, g) in got.iter().enumerate() {
            assert_band(
                &format!("Q4_K x Q8_K nrc2-NEON lane {i}"),
                *g,
                expected,
                1e-4,
            );
        }
    }

    #[test]
    fn ggml_crossval_dot_q4k_mb_nrc2_neon() {
        if !neon_mmla_active() {
            eprintln!("SKIP: NEON-MMLA tier inactive");
            return;
        }
        let (Some(w), Some(a)) = (
            load_bin("q4k_mb_weights.bin"),
            load_bin("q4k_mb_activations.bin"),
        ) else {
            if strict() {
                panic!("STRICT: missing q4k mb vectors (run tests-ggml/run_crossval.sh)");
            }
            eprintln!("SKIP: q4k mb vectors not generated");
            return;
        };
        let Some(expected) = load_f32("q4k_mb_ggml_dot.bin") else {
            if strict() {
                panic!("STRICT: missing q4k_mb_ggml_dot.bin");
            }
            eprintln!("SKIP: q4k mb dot vector not generated");
            return;
        };
        let n = 1024;
        let x: &[BlockQ4K] =
            unsafe { std::slice::from_raw_parts(w.as_ptr() as *const BlockQ4K, n / 256) };
        let y: &[BlockQ8K] =
            unsafe { std::slice::from_raw_parts(a.as_ptr() as *const BlockQ8K, n / 256) };
        let mut got = [0.0f32; 4];
        unsafe { ggml_vec_dot_q4_k_q8_k_nrc2_neon_mmla(n, &mut got, x, x, y, y) };
        for (i, g) in got.iter().enumerate() {
            assert_band(
                &format!("Q4_K x Q8_K mb nrc2-NEON lane {i}"),
                *g,
                expected,
                1e-4,
            );
        }
    }

    /// The q6_K C-vector pair through the raw SVE kernel.
    #[test]
    fn ggml_crossval_dot_q6k_sve() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let (Some(w), Some(a)) = (
            load_bin("q6k_quantized.bin"),
            load_bin("q6k_q8k_activations.bin"),
        ) else {
            if strict() {
                panic!("STRICT: missing q6k vectors (run tests-ggml/run_crossval.sh)");
            }
            eprintln!("SKIP: q6k vectors not generated");
            return;
        };
        let Some(expected) = load_f32("q6k_ggml_dot.bin") else {
            if strict() {
                panic!("STRICT: missing q6k_ggml_dot.bin");
            }
            eprintln!("SKIP: q6k dot vector not generated");
            return;
        };
        let n = 256;
        let x: &[BlockQ6K] =
            unsafe { std::slice::from_raw_parts(w.as_ptr() as *const BlockQ6K, n / 256) };
        let y: &[BlockQ8K] =
            unsafe { std::slice::from_raw_parts(a.as_ptr() as *const BlockQ8K, n / 256) };
        let got = unsafe { ggml_vec_dot_q6_k_q8_k_sve_vl128(n, x, y) };
        assert_band("Q6_K x Q8_K dot (SVE)", got, expected, 1e-4);
    }

    #[test]
    fn ggml_crossval_dot_q6k_mb_sve() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let (Some(w), Some(a)) = (
            load_bin("q6k_mb_weights.bin"),
            load_bin("q6k_mb_activations.bin"),
        ) else {
            if strict() {
                panic!("STRICT: missing q6k mb vectors (run tests-ggml/run_crossval.sh)");
            }
            eprintln!("SKIP: q6k mb vectors not generated");
            return;
        };
        let Some(expected) = load_f32("q6k_mb_ggml_dot.bin") else {
            if strict() {
                panic!("STRICT: missing q6k_mb_ggml_dot.bin");
            }
            eprintln!("SKIP: q6k mb dot vector not generated");
            return;
        };
        let n = 1024;
        let x: &[BlockQ6K] =
            unsafe { std::slice::from_raw_parts(w.as_ptr() as *const BlockQ6K, n / 256) };
        let y: &[BlockQ8K] =
            unsafe { std::slice::from_raw_parts(a.as_ptr() as *const BlockQ8K, n / 256) };
        let got = unsafe { ggml_vec_dot_q6_k_q8_k_sve_vl128(n, x, y) };
        assert_band("Q6_K x Q8_K mb dot (SVE)", got, expected, 1e-4);
    }

    /// The q6_K C-vector pair through the raw NEON-MMLA nrc==2 kernel as
    /// a duplicated-row 2x2 tile (x0==x1, y0==y1): every lane must
    /// reproduce the ggml-generic dot within the reassociation band.
    /// The duplicated rows pin VALUES to the external oracle; the
    /// DISTINCT-row lane contract is pinned by the tile tests vs
    /// 4x nrc==1.
    #[test]
    fn ggml_crossval_dot_q6k_nrc2_neon() {
        if !neon_mmla_active() {
            eprintln!("SKIP: NEON-MMLA tier inactive");
            return;
        }
        let (Some(w), Some(a)) = (
            load_bin("q6k_quantized.bin"),
            load_bin("q6k_q8k_activations.bin"),
        ) else {
            if strict() {
                panic!("STRICT: missing q6k vectors (run tests-ggml/run_crossval.sh)");
            }
            eprintln!("SKIP: q6k vectors not generated");
            return;
        };
        let Some(expected) = load_f32("q6k_ggml_dot.bin") else {
            if strict() {
                panic!("STRICT: missing q6k_ggml_dot.bin");
            }
            eprintln!("SKIP: q6k dot vector not generated");
            return;
        };
        let n = 256;
        let x: &[BlockQ6K] =
            unsafe { std::slice::from_raw_parts(w.as_ptr() as *const BlockQ6K, n / 256) };
        let y: &[BlockQ8K] =
            unsafe { std::slice::from_raw_parts(a.as_ptr() as *const BlockQ8K, n / 256) };
        let mut got = [0.0f32; 4];
        unsafe { ggml_vec_dot_q6_k_q8_k_nrc2_neon_mmla(n, &mut got, x, x, y, y) };
        for (i, g) in got.iter().enumerate() {
            assert_band(
                &format!("Q6_K x Q8_K nrc2-NEON lane {i}"),
                *g,
                expected,
                1e-4,
            );
        }
    }

    #[test]
    fn ggml_crossval_dot_q6k_mb_nrc2_neon() {
        if !neon_mmla_active() {
            eprintln!("SKIP: NEON-MMLA tier inactive");
            return;
        }
        let (Some(w), Some(a)) = (
            load_bin("q6k_mb_weights.bin"),
            load_bin("q6k_mb_activations.bin"),
        ) else {
            if strict() {
                panic!("STRICT: missing q6k mb vectors (run tests-ggml/run_crossval.sh)");
            }
            eprintln!("SKIP: q6k mb vectors not generated");
            return;
        };
        let Some(expected) = load_f32("q6k_mb_ggml_dot.bin") else {
            if strict() {
                panic!("STRICT: missing q6k_mb_ggml_dot.bin");
            }
            eprintln!("SKIP: q6k mb dot vector not generated");
            return;
        };
        let n = 1024;
        let x: &[BlockQ6K] =
            unsafe { std::slice::from_raw_parts(w.as_ptr() as *const BlockQ6K, n / 256) };
        let y: &[BlockQ8K] =
            unsafe { std::slice::from_raw_parts(a.as_ptr() as *const BlockQ8K, n / 256) };
        let mut got = [0.0f32; 4];
        unsafe { ggml_vec_dot_q6_k_q8_k_nrc2_neon_mmla(n, &mut got, x, x, y, y) };
        for (i, g) in got.iter().enumerate() {
            assert_band(
                &format!("Q6_K x Q8_K mb nrc2-NEON lane {i}"),
                *g,
                expected,
                1e-4,
            );
        }
    }

    #[test]
    fn ggml_crossval_dot_q8_0_sve() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        let (Some(w), Some(a)) = (
            load_bin("q8_0_quantized.bin"),
            load_bin("q4_0_q8_0_activations.bin"),
        ) else {
            if strict() {
                panic!("STRICT: missing q8_0 vectors (run tests-ggml/run_crossval.sh)");
            }
            eprintln!("SKIP: q8_0 vectors not generated");
            return;
        };
        let Some(expected) = load_f32("q8_0_ggml_dot.bin") else {
            if strict() {
                panic!("STRICT: missing q8_0_ggml_dot.bin");
            }
            eprintln!("SKIP: q8_0 dot vector not generated");
            return;
        };
        let n = 256;
        let x: &[BlockQ8_0] =
            unsafe { std::slice::from_raw_parts(w.as_ptr() as *const BlockQ8_0, n / 32) };
        let y: &[BlockQ8_0] =
            unsafe { std::slice::from_raw_parts(a.as_ptr() as *const BlockQ8_0, n / 32) };
        let got = unsafe { ggml_vec_dot_q8_0_q8_0_sve_vl128(n, x, y) };
        assert_band("Q8_0 x Q8_0 dot (SVE)", got, expected, 1e-4);
    }
}

// ---------------------------------------------------------------------------
// Bench: SVE vs NEON vs scalar generic at decode-GEMV shapes.
// Run: cargo test -p tempura-kernels --release -- sve_bench --nocapture --ignored
// (the quants_llama_neon::neon_bench pattern).
// ---------------------------------------------------------------------------
#[cfg(test)]
mod sve_bench {
    use super::super::quants_llama_neon::tests_support::{
        make_q2k, make_q3k, make_q4_0, make_q4_1, make_q4k, make_q5_0, make_q5_1, make_q6k,
        make_q8_0, make_q8_1, make_q8k, Rng,
    };
    use super::*;
    use std::time::Instant;

    fn bench<F: FnMut() -> f32>(mut f: F, iters: usize) -> (f64, f32) {
        let sink = f();
        let t = Instant::now();
        let mut last = sink;
        for _ in 0..iters {
            last = f();
        }
        (t.elapsed().as_secs_f64() / iters as f64, last)
    }

    #[test]
    #[ignore]
    fn sve_bench_q4_0() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        for k in [4096usize, 11008] {
            let nb = k / 32;
            let mut rng = Rng::new(0xBEEF40);
            let x: Vec<BlockQ4_0> = (0..nb).map(|_| make_q4_0(&mut rng)).collect();
            let y: Vec<BlockQ8_0> = (0..nb).map(|_| make_q8_0(&mut rng)).collect();
            let (t_scalar, want) = bench(
                || super::super::quants_llama_generic::ggml_vec_dot_q4_0_q8_0_generic(k, &x, &y),
                500,
            );
            let (t_neon, got_n) = bench(
                || unsafe { super::super::quants_llama_neon::ggml_vec_dot_q4_0_q8_0(k, &x, &y) },
                500,
            );
            let (t_sve, got_s) = bench(
                || unsafe { ggml_vec_dot_q4_0_q8_0_sve_vl128(k, &x, &y) },
                500,
            );
            let bw = |t: f64| (nb * (18 + 34)) as f64 / t / 1e9;
            eprintln!(
                "q4_0_q8_0 k={k}: scalar {t_scalar:.3e}s ({sc_gb:.2} GB/s) | NEON \
                 {t_neon:.3e}s ({n_gb:.2} GB/s, {n_x:.2}x vs scalar) | SVE {t_sve:.3e}s \
                 ({s_gb:.2} GB/s, {s_x:.2}x vs scalar, {sn_x:.2}x vs NEON) | results: \
                 scalar={want:.6} neon={got_n:.6} sve={got_s:.6}",
                sc_gb = bw(t_scalar),
                n_gb = bw(t_neon),
                n_x = t_scalar / t_neon,
                s_gb = bw(t_sve),
                s_x = t_scalar / t_sve,
                sn_x = t_neon / t_sve,
            );
        }
    }

    #[test]
    #[ignore]
    fn sve_bench_q5_0() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        for k in [4096usize, 11008] {
            let nb = k / 32;
            let mut rng = Rng::new(0xBEEF50);
            let x: Vec<BlockQ5_0> = (0..nb).map(|_| make_q5_0(&mut rng)).collect();
            let y: Vec<BlockQ8_0> = (0..nb).map(|_| make_q8_0(&mut rng)).collect();
            let (t_scalar, want) = bench(
                || super::super::quants_llama_generic::ggml_vec_dot_q5_0_q8_0_generic(k, &x, &y),
                500,
            );
            let (t_neon, got_n) = bench(
                || unsafe { super::super::quants_llama_neon::ggml_vec_dot_q5_0_q8_0(k, &x, &y) },
                500,
            );
            let (t_sve, got_s) = bench(
                || unsafe { ggml_vec_dot_q5_0_q8_0_sve_vl128(k, &x, &y) },
                500,
            );
            let bw = |t: f64| (nb * (22 + 34)) as f64 / t / 1e9;
            eprintln!(
                "q5_0_q8_0 k={k}: scalar {t_scalar:.3e}s ({sc_gb:.2} GB/s) | NEON \
                 {t_neon:.3e}s ({n_gb:.2} GB/s, {n_x:.2}x vs scalar) | SVE {t_sve:.3e}s \
                 ({s_gb:.2} GB/s, {s_x:.2}x vs scalar, {sn_x:.2}x vs NEON) | results: \
                 scalar={want:.6} neon={got_n:.6} sve={got_s:.6}",
                sc_gb = bw(t_scalar),
                n_gb = bw(t_neon),
                n_x = t_scalar / t_neon,
                s_gb = bw(t_sve),
                s_x = t_scalar / t_sve,
                sn_x = t_neon / t_sve,
            );
        }
    }

    #[test]
    #[ignore]
    fn sve_bench_q5_1() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        for k in [4096usize, 11008] {
            let nb = k / 32;
            let mut rng = Rng::new(0xBEEF51);
            let x: Vec<BlockQ5_1> = (0..nb).map(|_| make_q5_1(&mut rng)).collect();
            let y: Vec<BlockQ8_1> = (0..nb).map(|_| make_q8_1(&mut rng)).collect();
            let (t_scalar, want) = bench(
                || super::super::quants_llama_generic::ggml_vec_dot_q5_1_q8_1_generic(k, &x, &y),
                500,
            );
            let (t_neon, got_n) = bench(
                || unsafe { super::super::quants_llama_neon::ggml_vec_dot_q5_1_q8_1(k, &x, &y) },
                500,
            );
            let (t_sve, got_s) = bench(
                || unsafe { ggml_vec_dot_q5_1_q8_1_sve_vl128(k, &x, &y) },
                500,
            );
            let bw = |t: f64| (nb * (24 + 36)) as f64 / t / 1e9;
            eprintln!(
                "q5_1_q8_1 k={k}: scalar {t_scalar:.3e}s ({sc_gb:.2} GB/s) | NEON \
                 {t_neon:.3e}s ({n_gb:.2} GB/s, {n_x:.2}x vs scalar) | SVE {t_sve:.3e}s \
                 ({s_gb:.2} GB/s, {s_x:.2}x vs scalar, {sn_x:.2}x vs NEON) | results: \
                 scalar={want:.6} neon={got_n:.6} sve={got_s:.6}",
                sc_gb = bw(t_scalar),
                n_gb = bw(t_neon),
                n_x = t_scalar / t_neon,
                s_gb = bw(t_sve),
                s_x = t_scalar / t_sve,
                sn_x = t_neon / t_sve,
            );
        }
    }

    #[test]
    #[ignore]
    fn sve_bench_q2_k() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        for k in [4096usize, 11008] {
            let nb = k / 256;
            let mut rng = Rng::new(0xBEEF20);
            let x: Vec<BlockQ2K> = (0..nb).map(|_| make_q2k(&mut rng)).collect();
            let y: Vec<BlockQ8K> = (0..nb).map(|_| make_q8k(&mut rng)).collect();
            let (t_scalar, want) = bench(
                || super::super::quants_llama_generic::ggml_vec_dot_q2_k_q8_k_generic(k, &x, &y),
                500,
            );
            let (t_neon, got_n) = bench(
                || unsafe { super::super::quants_llama_neon::ggml_vec_dot_q2_k_q8_k(k, &x, &y) },
                500,
            );
            let (t_sve, got_s) = bench(
                || unsafe { ggml_vec_dot_q2_k_q8_k_sve_vl128(k, &x, &y) },
                500,
            );
            let bw = |t: f64| (nb * (84 + 292)) as f64 / t / 1e9;
            eprintln!(
                "q2_K_q8_K k={k}: scalar {t_scalar:.3e}s ({sc_gb:.2} GB/s) | NEON \
                 {t_neon:.3e}s ({n_gb:.2} GB/s, {n_x:.2}x vs scalar) | SVE {t_sve:.3e}s \
                 ({s_gb:.2} GB/s, {s_x:.2}x vs scalar, {sn_x:.2}x vs NEON) | results: \
                 scalar={want:.6} neon={got_n:.6} sve={got_s:.6}",
                sc_gb = bw(t_scalar),
                n_gb = bw(t_neon),
                n_x = t_scalar / t_neon,
                s_gb = bw(t_sve),
                s_x = t_scalar / t_sve,
                sn_x = t_neon / t_sve,
            );
        }
    }

    #[test]
    #[ignore]
    fn sve_bench_q3_k() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        for k in [4096usize, 11008] {
            let nb = k / 256;
            let mut rng = Rng::new(0xBEEF30);
            let x: Vec<BlockQ3K> = (0..nb).map(|_| make_q3k(&mut rng)).collect();
            let y: Vec<BlockQ8K> = (0..nb).map(|_| make_q8k(&mut rng)).collect();
            let (t_scalar, want) = bench(
                || super::super::quants_llama_generic::ggml_vec_dot_q3_k_q8_k_generic(k, &x, &y),
                500,
            );
            let (t_neon, got_n) = bench(
                || unsafe { super::super::quants_llama_neon::ggml_vec_dot_q3_k_q8_k(k, &x, &y) },
                500,
            );
            let (t_sve, got_s) = bench(
                || unsafe { ggml_vec_dot_q3_k_q8_k_sve_vl128(k, &x, &y) },
                500,
            );
            let bw = |t: f64| (nb * (110 + 292)) as f64 / t / 1e9;
            eprintln!(
                "q3_K_q8_K k={k}: scalar {t_scalar:.3e}s ({sc_gb:.2} GB/s) | NEON \
                 {t_neon:.3e}s ({n_gb:.2} GB/s, {n_x:.2}x vs scalar) | SVE {t_sve:.3e}s \
                 ({s_gb:.2} GB/s, {s_x:.2}x vs scalar, {sn_x:.2}x vs NEON) | results: \
                 scalar={want:.6} neon={got_n:.6} sve={got_s:.6}",
                sc_gb = bw(t_scalar),
                n_gb = bw(t_neon),
                n_x = t_scalar / t_neon,
                s_gb = bw(t_sve),
                s_x = t_scalar / t_sve,
                sn_x = t_neon / t_sve,
            );
        }
    }

    #[test]
    #[ignore]
    fn sve_bench_q4_k() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        for k in [4096usize, 11008] {
            let nb = k / 256;
            let mut rng = Rng::new(0xBEEF40);
            let x: Vec<BlockQ4K> = (0..nb).map(|_| make_q4k(&mut rng)).collect();
            let y: Vec<BlockQ8K> = (0..nb).map(|_| make_q8k(&mut rng)).collect();
            let (t_scalar, want) = bench(
                || super::super::quants_llama_generic::ggml_vec_dot_q4_k_q8_k_generic(k, &x, &y),
                500,
            );
            let (t_neon, got_n) = bench(
                || unsafe { super::super::quants_llama_neon::ggml_vec_dot_q4_k_q8_k(k, &x, &y) },
                500,
            );
            let (t_sve, got_s) = bench(
                || unsafe { ggml_vec_dot_q4_k_q8_k_sve_vl128(k, &x, &y) },
                500,
            );
            let bw = |t: f64| (nb * (144 + 292)) as f64 / t / 1e9;
            eprintln!(
                "q4_K_q8_K k={k}: scalar {t_scalar:.3e}s ({sc_gb:.2} GB/s) | NEON \
                 {t_neon:.3e}s ({n_gb:.2} GB/s, {n_x:.2}x vs scalar) | SVE {t_sve:.3e}s \
                 ({s_gb:.2} GB/s, {s_x:.2}x vs scalar, {sn_x:.2}x vs NEON) | results: \
                 scalar={want:.6} neon={got_n:.6} sve={got_s:.6}",
                sc_gb = bw(t_scalar),
                n_gb = bw(t_neon),
                n_x = t_scalar / t_neon,
                s_gb = bw(t_sve),
                s_x = t_scalar / t_sve,
                sn_x = t_neon / t_sve,
            );
        }
    }

    #[test]
    #[ignore]
    fn sve_bench_q6_k() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        for k in [4096usize, 11008] {
            let nb = k / 256;
            let mut rng = Rng::new(0xBEEF60);
            let x: Vec<BlockQ6K> = (0..nb).map(|_| make_q6k(&mut rng)).collect();
            let y: Vec<BlockQ8K> = (0..nb).map(|_| make_q8k(&mut rng)).collect();
            let (t_scalar, want) = bench(
                || super::super::quants_llama_generic::ggml_vec_dot_q6_k_q8_k_generic(k, &x, &y),
                500,
            );
            let (t_neon, got_n) = bench(
                || unsafe { super::super::quants_llama_neon::ggml_vec_dot_q6_k_q8_k(k, &x, &y) },
                500,
            );
            let (t_sve, got_s) = bench(
                || unsafe { ggml_vec_dot_q6_k_q8_k_sve_vl128(k, &x, &y) },
                500,
            );
            let bw = |t: f64| (nb * (210 + 292)) as f64 / t / 1e9;
            eprintln!(
                "q6_K_q8_K k={k}: scalar {t_scalar:.3e}s ({sc_gb:.2} GB/s) | NEON \
                 {t_neon:.3e}s ({n_gb:.2} GB/s, {n_x:.2}x vs scalar) | SVE {t_sve:.3e}s \
                 ({s_gb:.2} GB/s, {s_x:.2}x vs scalar, {sn_x:.2}x vs NEON) | results: \
                 scalar={want:.6} neon={got_n:.6} sve={got_s:.6}",
                sc_gb = bw(t_scalar),
                n_gb = bw(t_neon),
                n_x = t_scalar / t_neon,
                s_gb = bw(t_sve),
                s_x = t_scalar / t_sve,
                sn_x = t_neon / t_sve,
            );
        }
    }

    #[test]
    #[ignore]
    fn sve_bench_q4_1_nrc2() {
        if !mmla_arm_active() {
            eprintln!("SKIP: MMLA arm inactive");
            return;
        }
        // the nrc==2 2x2 tile vs FOUR nrc==1 dots (the weight-traffic
        // comparison at prefill shapes)
        for k in [4096usize, 11008] {
            let nb = k / 32;
            let mut rng = Rng::new(0xBEEF41);
            let x0: Vec<BlockQ4_1> = (0..nb).map(|_| make_q4_1(&mut rng)).collect();
            let x1: Vec<BlockQ4_1> = (0..nb).map(|_| make_q4_1(&mut rng)).collect();
            let y0: Vec<BlockQ8_1> = (0..nb).map(|_| make_q8_1(&mut rng)).collect();
            let y1: Vec<BlockQ8_1> = (0..nb).map(|_| make_q8_1(&mut rng)).collect();
            let (t_nrc1, want) = bench(
                || {
                    let s = unsafe {
                        super::super::quants_llama_neon::ggml_vec_dot_q4_1_q8_1(k, &x0, &y0)
                            + super::super::quants_llama_neon::ggml_vec_dot_q4_1_q8_1(k, &x1, &y0)
                            + super::super::quants_llama_neon::ggml_vec_dot_q4_1_q8_1(k, &x0, &y1)
                            + super::super::quants_llama_neon::ggml_vec_dot_q4_1_q8_1(k, &x1, &y1)
                    };
                    s
                },
                500,
            );
            let (t_nrc2, got) = bench(
                || {
                    let mut tmp = [0.0f32; 4];
                    unsafe { ggml_vec_dot_q4_1_q8_1_nrc2(k, &mut tmp, &x0, &x1, &y0, &y1) };
                    tmp[0] + tmp[1] + tmp[2] + tmp[3]
                },
                500,
            );
            // weight traffic: the nrc2 pass reads 2 weight rows once for
            // 4 dots; the nrc1 path reads them once per dot = 2x
            let bw1 = |t: f64| (4.0 * nb as f64 * 20.0) / t / 1e9;
            let bw2 = |t: f64| (2.0 * nb as f64 * 20.0) / t / 1e9;
            eprintln!(
                "q4_1_nrc2 k={k}: 4x nrc1 {t_nrc1:.3e}s ({n1:.2} GB/s weight) | nrc2 tile \
                 {t_nrc2:.3e}s ({n2:.2} GB/s weight, {x:.2}x vs 4x-nrc1) | results: \
                 nrc1-sum={want:.6} nrc2-sum={got:.6}",
                n1 = bw1(t_nrc1),
                n2 = bw2(t_nrc2),
                x = t_nrc1 / t_nrc2,
            );
        }
    }

    #[test]
    #[ignore]
    fn sve_bench_q4_0_nrc2() {
        if !mmla_arm_active() {
            eprintln!("SKIP: MMLA arm inactive");
            return;
        }
        // the nrc==2 2x2 tile vs FOUR nrc==1 dots — BOTH baselines: the
        // NEON arm (the round's ledger convention) and q4_0's own
        // SVE-first wrapper chain (the default per-dot arm on this
        // hardware, the fastest nrc==1 in the surface at +16-18% vs NEON
        // — the honest seam-displacement baseline).
        for k in [4096usize, 11008] {
            let nb = k / 32;
            let mut rng = Rng::new(0xBEEF41);
            let x0: Vec<BlockQ4_0> = (0..nb).map(|_| make_q4_0(&mut rng)).collect();
            let x1: Vec<BlockQ4_0> = (0..nb).map(|_| make_q4_0(&mut rng)).collect();
            let y0: Vec<BlockQ8_0> = (0..nb).map(|_| make_q8_0(&mut rng)).collect();
            let y1: Vec<BlockQ8_0> = (0..nb).map(|_| make_q8_0(&mut rng)).collect();
            let (t_neon, want_n) = bench(
                || {
                    let s = unsafe {
                        super::super::quants_llama_neon::ggml_vec_dot_q4_0_q8_0(k, &x0, &y0)
                            + super::super::quants_llama_neon::ggml_vec_dot_q4_0_q8_0(k, &x1, &y0)
                            + super::super::quants_llama_neon::ggml_vec_dot_q4_0_q8_0(k, &x0, &y1)
                            + super::super::quants_llama_neon::ggml_vec_dot_q4_0_q8_0(k, &x1, &y1)
                    };
                    s
                },
                500,
            );
            let (t_sve, want_s) = bench(
                || {
                    let s = unsafe {
                        ggml_vec_dot_q4_0_q8_0(k, &x0, &y0)
                            + ggml_vec_dot_q4_0_q8_0(k, &x1, &y0)
                            + ggml_vec_dot_q4_0_q8_0(k, &x0, &y1)
                            + ggml_vec_dot_q4_0_q8_0(k, &x1, &y1)
                    };
                    s
                },
                500,
            );
            let (t_nrc2, got) = bench(
                || {
                    let mut tmp = [0.0f32; 4];
                    unsafe { ggml_vec_dot_q4_0_q8_0_nrc2(k, &mut tmp, &x0, &x1, &y0, &y1) };
                    tmp[0] + tmp[1] + tmp[2] + tmp[3]
                },
                500,
            );
            // weight traffic: the nrc2 pass reads 2 weight rows once for
            // 4 dots; the nrc1 path reads them once per dot = 2x
            let bw1 = |t: f64| (4.0 * nb as f64 * 18.0) / t / 1e9;
            let bw2 = |t: f64| (2.0 * nb as f64 * 18.0) / t / 1e9;
            eprintln!(
                "q4_0_nrc2 k={k}: 4x NEON-nrc1 {t_neon:.3e}s ({n_gb:.2} GB/s weight) | \
                 4x SVE-nrc1 {t_sve:.3e}s ({s_gb:.2} GB/s weight) | nrc2 tile {t_nrc2:.3e}s \
                 ({m_gb:.2} GB/s weight, {xn:.2}x vs 4x-NEON-nrc1, {xs:.2}x vs 4x-SVE-nrc1) \
                 | results: neon-sum={want_n:.6} sve-sum={want_s:.6} nrc2-sum={got:.6}",
                n_gb = bw1(t_neon),
                s_gb = bw1(t_sve),
                m_gb = bw2(t_nrc2),
                xn = t_neon / t_nrc2,
                xs = t_sve / t_nrc2,
            );
        }
    }

    #[test]
    #[ignore]
    fn bench_q4_k_nrc2() {
        if !mmla_arm_active() {
            eprintln!("SKIP: MMLA arm inactive");
            return;
        }
        // THE EXIT-TABLE PROBE (the round's 3-way instrument): 4x nrc1
        // vs the RAW NEON-MMLA tile vs the RAW SVE-MMLA tile, k=4096/
        // 11008 — the numbers that set the nrc==2 tier order and the
        // seam default. (Probe fix, recorded: the previous form used
        // nb = k/32 — 8x-oversized vecs for a 256-element format — so
        // the printed GB/s was 8x inflated; the RATIOS were correct and
        // the round's 0.89x stands.)
        for k in [4096usize, 11008] {
            let nb = k / 256;
            let mut rng = Rng::new(0xBEEF41);
            let x0: Vec<BlockQ4K> = (0..nb).map(|_| make_q4k(&mut rng)).collect();
            let x1: Vec<BlockQ4K> = (0..nb).map(|_| make_q4k(&mut rng)).collect();
            let y0: Vec<BlockQ8K> = (0..nb).map(|_| make_q8k(&mut rng)).collect();
            let y1: Vec<BlockQ8K> = (0..nb).map(|_| make_q8k(&mut rng)).collect();
            let (t_nrc1, want) = bench(
                || {
                    let s = unsafe {
                        super::super::quants_llama_neon::ggml_vec_dot_q4_k_q8_k(k, &x0, &y0)
                            + super::super::quants_llama_neon::ggml_vec_dot_q4_k_q8_k(k, &x1, &y0)
                            + super::super::quants_llama_neon::ggml_vec_dot_q4_k_q8_k(k, &x0, &y1)
                            + super::super::quants_llama_neon::ggml_vec_dot_q4_k_q8_k(k, &x1, &y1)
                    };
                    s
                },
                500,
            );
            let (t_neon, got_n) = bench(
                || {
                    let mut tmp = [0.0f32; 4];
                    unsafe {
                        ggml_vec_dot_q4_k_q8_k_nrc2_neon_mmla(k, &mut tmp, &x0, &x1, &y0, &y1)
                    };
                    tmp[0] + tmp[1] + tmp[2] + tmp[3]
                },
                500,
            );
            // weight traffic: the tile reads 2 weight rows once for 4
            // dots; the nrc1 path reads them once per dot = 2x
            let bw1 = |t: f64| (4.0 * nb as f64 * 144.0) / t / 1e9;
            let bw2 = |t: f64| (2.0 * nb as f64 * 144.0) / t / 1e9;
            eprintln!(
                "q4_K_nrc2 k={k}: 4x nrc1 {t_nrc1:.3e}s ({n1:.2} GB/s weight) | NEON-MMLA tile \
                 {t_neon:.3e}s ({n2:.2} GB/s weight, {x:.2}x vs 4x-nrc1) | results: \
                 nrc1-sum={want:.6} neon-sum={got_n:.6}",
                n1 = bw1(t_nrc1),
                n2 = bw2(t_neon),
                x = t_nrc1 / t_neon,
            );
            if sve_mmla_active() {
                let (t_sve, got_s) = bench(
                    || {
                        let mut tmp = [0.0f32; 4];
                        unsafe {
                            ggml_vec_dot_q4_k_q8_k_nrc2_sve_vl128(k, &mut tmp, &x0, &x1, &y0, &y1)
                        };
                        tmp[0] + tmp[1] + tmp[2] + tmp[3]
                    },
                    500,
                );
                eprintln!(
                    "           SVE-MMLA tile {t_sve:.3e}s ({n3:.2} GB/s weight, {y:.2}x vs \
                     4x-nrc1, {sn:.2}x vs NEON-MMLA) | sve-sum={got_s:.6}",
                    n3 = bw2(t_sve),
                    y = t_nrc1 / t_sve,
                    sn = t_neon / t_sve,
                );
            } else {
                eprintln!("           SVE-MMLA tier inactive (TEMPURA_NO_SVE / VL!=128)");
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_q6_k_nrc2() {
        if !mmla_arm_active() {
            eprintln!("SKIP: MMLA arm inactive");
            return;
        }
        // THE EXIT-TABLE PROBE (the round's 3-way instrument): 4x nrc1
        // vs the RAW NEON-MMLA tile vs the RAW SVE-MMLA tile, k=4096/
        // 11008. (Probe fix, recorded: the previous form used nb = k/32
        // — 8x-oversized vecs for a 256-element format — so the printed
        // GB/s was 8x inflated; the RATIOS were correct and the round's
        // 1.17x stands.)
        for k in [4096usize, 11008] {
            let nb = k / 256;
            let mut rng = Rng::new(0xBEEF61);
            let x0: Vec<BlockQ6K> = (0..nb).map(|_| make_q6k(&mut rng)).collect();
            let x1: Vec<BlockQ6K> = (0..nb).map(|_| make_q6k(&mut rng)).collect();
            let y0: Vec<BlockQ8K> = (0..nb).map(|_| make_q8k(&mut rng)).collect();
            let y1: Vec<BlockQ8K> = (0..nb).map(|_| make_q8k(&mut rng)).collect();
            let (t_nrc1, want) = bench(
                || {
                    let s = unsafe {
                        super::super::quants_llama_neon::ggml_vec_dot_q6_k_q8_k(k, &x0, &y0)
                            + super::super::quants_llama_neon::ggml_vec_dot_q6_k_q8_k(k, &x1, &y0)
                            + super::super::quants_llama_neon::ggml_vec_dot_q6_k_q8_k(k, &x0, &y1)
                            + super::super::quants_llama_neon::ggml_vec_dot_q6_k_q8_k(k, &x1, &y1)
                    };
                    s
                },
                500,
            );
            let (t_neon, got_n) = bench(
                || {
                    let mut tmp = [0.0f32; 4];
                    unsafe {
                        ggml_vec_dot_q6_k_q8_k_nrc2_neon_mmla(k, &mut tmp, &x0, &x1, &y0, &y1)
                    };
                    tmp[0] + tmp[1] + tmp[2] + tmp[3]
                },
                500,
            );
            // weight traffic: the tile reads 2 weight rows once for 4
            // dots; the nrc1 path reads them once per dot = 2x
            let bw1 = |t: f64| (4.0 * nb as f64 * 210.0) / t / 1e9;
            let bw2 = |t: f64| (2.0 * nb as f64 * 210.0) / t / 1e9;
            eprintln!(
                "q6_K_nrc2 k={k}: 4x nrc1 {t_nrc1:.3e}s ({n1:.2} GB/s weight) | NEON-MMLA tile \
                 {t_neon:.3e}s ({n2:.2} GB/s weight, {x:.2}x vs 4x-nrc1) | results: \
                 nrc1-sum={want:.6} neon-sum={got_n:.6}",
                n1 = bw1(t_nrc1),
                n2 = bw2(t_neon),
                x = t_nrc1 / t_neon,
            );
            if sve_mmla_active() {
                let (t_sve, got_s) = bench(
                    || {
                        let mut tmp = [0.0f32; 4];
                        unsafe {
                            ggml_vec_dot_q6_k_q8_k_nrc2_sve_vl128(k, &mut tmp, &x0, &x1, &y0, &y1)
                        };
                        tmp[0] + tmp[1] + tmp[2] + tmp[3]
                    },
                    500,
                );
                eprintln!(
                    "           SVE-MMLA tile {t_sve:.3e}s ({n3:.2} GB/s weight, {y:.2}x vs \
                     4x-nrc1, {sn:.2}x vs NEON-MMLA) | sve-sum={got_s:.6}",
                    n3 = bw2(t_sve),
                    y = t_nrc1 / t_sve,
                    sn = t_neon / t_sve,
                );
            } else {
                eprintln!("           SVE-MMLA tier inactive (TEMPURA_NO_SVE / VL!=128)");
            }
        }
    }

    #[test]
    #[ignore]
    fn sve_bench_q8_0() {
        if !sve_arm_active() {
            eprintln!("SKIP: SVE arm inactive");
            return;
        }
        for k in [4096usize, 11008] {
            let nb = k / 32;
            let mut rng = Rng::new(0xBEEF80);
            let x: Vec<BlockQ8_0> = (0..nb).map(|_| make_q8_0(&mut rng)).collect();
            let y: Vec<BlockQ8_0> = (0..nb).map(|_| make_q8_0(&mut rng)).collect();
            let (t_scalar, want) = bench(
                || super::super::quants_llama_generic::ggml_vec_dot_q8_0_q8_0_generic(k, &x, &y),
                500,
            );
            let (t_neon, got_n) = bench(
                || unsafe { super::super::quants_llama_neon::ggml_vec_dot_q8_0_q8_0(k, &x, &y) },
                500,
            );
            let (t_sve, got_s) = bench(
                || unsafe { ggml_vec_dot_q8_0_q8_0_sve_vl128(k, &x, &y) },
                500,
            );
            let bw = |t: f64| (nb * (34 + 34)) as f64 / t / 1e9;
            eprintln!(
                "q8_0_q8_0 k={k}: scalar {t_scalar:.3e}s ({sc_gb:.2} GB/s) | NEON \
                 {t_neon:.3e}s ({n_gb:.2} GB/s, {n_x:.2}x vs scalar) | SVE {t_sve:.3e}s \
                 ({s_gb:.2} GB/s, {s_x:.2}x vs scalar, {sn_x:.2}x vs NEON) | results: \
                 scalar={want:.6} neon={got_n:.6} sve={got_s:.6}",
                sc_gb = bw(t_scalar),
                n_gb = bw(t_neon),
                n_x = t_scalar / t_neon,
                s_gb = bw(t_sve),
                s_x = t_scalar / t_sve,
                sn_x = t_neon / t_sve,
            );
        }
    }
}
