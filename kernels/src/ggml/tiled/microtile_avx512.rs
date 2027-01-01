//! The IQ-2b round-2 AVX512VNNI microtile -- the 512-bit production arm
//! of the tiled matmul (docs/iq-tiled-design.md "IQ-2b ROUND 2 DESIGN"),
//! a direct port of upstream `tiled_run_micro_vnni_8x16` +
//! `tiled_repack_src1` at the pin 279ba5e9
//! (ggml/src/ggml-cpu/tiled/tiled-kernel.cpp:83-207 and :572-639).
//!
//! # THE BIT-IDENTITY CLAIM (the design's central finding)
//!
//! dpbusd computes the BIASED dot in exact i32 (`sum (w+128)*q1` per
//! 4-element group, accumulated per dword lane -- no i16 squeeze), and
//! the correction `raw - BIAS*bsums` recovers exactly the debiased
//! `corr = sum w*q1` our scalar/AVX2 arms compute directly (bsums are
//! the per-16 activation sums by quantize_row_q8_k's own construction,
//! pinned by the IQ-0 identities; every partial is far from i32
//! overflow, so every accumulation order yields the SAME integer). The
//! f32 epilogue is the same op sequence the AVX2 arm runs (one cvt per
//! (i,j) per slab, x d0, FMA with d1): **VNNI == AVX2 bit-for-bit by
//! construction**. Consequences: the bisect children assert
//! dispatch-counter deltas + bits == forced arms (NOT value
//! differences); non-vacuity comes from the corrupted-bsums
//! discriminator (a corrupted bsum must DIVERGE -- proving the
//! correction path is live) plus the counters. The kernel-verify
//! registry row carries max_relative_error = 0.0.
//!
//! # The band structure (upstream tiled-kernel.cpp:95-204)
//!
//! 8 weight rows x 16 activation columns per band; the 16x16 microtile
//! is two band calls (:201-204). Per subblock s (NB=8, NS=2, NG=8):
//! one 512-bit bsums load -> bias32 = BIAS*bsums (:133-141); per
//! 4-element k-group ONE shared activation load (the interleaved
//! layout below) + per row ONE u32 broadcast of the weight's 4 biased
//! codes + ONE `_mm512_dpbusd_epi32` (:148-156); `s1_acc +=
//! mullo(raw - bias32, scales[row][s])` in exact i32 (:158-166); the
//! epilogue once per row: `mul(d0, cvt(s1_acc))` + FMA with d1_vec
//! (:191-201).
//!
//! # The src1 band repack (upstream tiled-kernel.cpp:572-639)
//!
//! dpbusd's shared operand must hold, at dword lane r, activation row
//! (j0+r)'s 4 bytes for k-group kg -- the INTERLEAVE layout
//! `[band][(kg%16) @ 256][(kg/16) @ 64][row @ 4]`. The repack is an
//! IN-PLACE 16x16 int32 transpose of each band's four 64-byte tiles,
//! run JUST-IN-TIME at the driver's j0 head (upstream tiled.cpp:1010)
//! so the same repacked bytes serve every weight-row window of the
//! band and stay L1-hot; the in-place form keeps TiledWs inside the
//! 512 KB slot contract. The arm is fixed per CALL, so the destructive
//! in-place form can never serve the natural-layout AVX2/scalar arms.
//! `repack_src1_band_scalar` is the explicit scalar mirror of the
//! permutation (the round-trip oracle for the SIMD form, and the
//! pure-integer subject of the born-split Kani shard).

use super::tile::{TileAcc, TileSrc0, TileSrc1, MICRO, TILE_K};
use super::unpack::NB_IQ4_XS;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Runtime gate (upstream's dispatch triple `__AVX512VNNI__ &&
/// __AVX512VL__ && __AVX512DQ__` at tiled-kernel.cpp:509, plus the
/// avx512f the 512-bit intrinsics need). The laptop builds the kernel
/// under target_feature but never executes it; fishtank's
/// target-cpu=native build has the ISA.
#[cfg(target_arch = "x86_64")]
pub fn tiled_vnni_supported() -> bool {
    is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("avx512dq")
        && is_x86_feature_detected!("avx512vnni")
}
#[cfg(not(target_arch = "x86_64"))]
pub fn tiled_vnni_supported() -> bool {
    false
}

/// The interleave offset (pure; shared by the scalar mirror, the Kani
/// shard, and the microtile's load address derivation): the byte
/// offset, relative to the band base (row j0, slab 0), where
/// activation row (j0+r)'s byte b of k-group kg lives after the
/// repack. Layout: `[band][(kg%16) @ 256][(kg/16) @ 64][row @ 4]`
/// (upstream tiled-kernel.cpp:150-152).
#[inline]
pub fn interleave_offset(kg: usize, r: usize, b: usize) -> usize {
    (kg % MICRO) * TILE_K + (kg / MICRO) * (MICRO * 4) + r * 4 + b
}

/// The scalar mirror of the band repack (the round-trip oracle + the
/// Kani shard's subject). Snapshot-then-scatter: reads the band's
/// natural bytes, then writes the interleave layout in place.
pub fn repack_src1_band_scalar<const ROWS: usize, const SLABS: usize>(
    t1: &mut TileSrc1<ROWS, SLABS>,
    j0: usize,
) {
    debug_assert!(SLABS == 1, "the repack serves the SLABS=1 standard path");
    debug_assert!(j0.is_multiple_of(MICRO) && j0 + MICRO <= ROWS);
    let mut band = [[0u8; TILE_K]; MICRO];
    for (t, row) in band.iter_mut().enumerate() {
        for (e, dst) in row.iter_mut().enumerate() {
            *dst = t1.q[j0 + t][0][e] as u8;
        }
    }
    for kg in 0..TILE_K / 4 {
        for r in 0..MICRO {
            for b in 0..4 {
                let off = interleave_offset(kg, r, b);
                let dst_row = j0 + off / TILE_K;
                let dst_byte = off % TILE_K;
                t1.q[dst_row][0][dst_byte] = band[r][kg * 4 + b] as i8;
            }
        }
    }
}

/// The AVX512 band repack: upstream's 16x16 int32 transpose verbatim
/// (tiled-kernel.cpp:572-639) -- 4 butterfly phases of
/// `_mm512_permutex2var_epi32` per 64-byte tile, then the `col_order`
/// store permutation that compensates the butterflies' own output
/// order (net effect = the plain transpose = [`interleave_offset`]).
///
/// # Safety
/// AVX512F must be available at runtime (the caller gates on
/// [`tiled_vnni_supported`]); every load/store stays inside the band's
/// 16x256-byte region (offsets are multiples of 4 within [0, 4096) --
/// the born-split Kani shard pins the address chain).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512vl", enable = "avx512dq")]
pub unsafe fn repack_src1_band_avx512<const ROWS: usize, const SLABS: usize>(
    t1: &mut TileSrc1<ROWS, SLABS>,
    j0: usize,
) {
    debug_assert!(SLABS == 1, "the repack serves the SLABS=1 standard path");
    debug_assert!(j0.is_multiple_of(MICRO) && j0 + MICRO <= ROWS);
    let q_ptr = t1.q.as_mut_ptr() as *mut u8;
    const ROW_STRIDE: usize = TILE_K; // SLABS == 1
    let band_base = j0 * ROW_STRIDE;
    for t in 0..TILE_K / (MICRO * 4) {
        let cbase = band_base + t * (MICRO * 4);
        let mut v = [_mm512_setzero_si512(); MICRO];
        for (r, vr) in v.iter_mut().enumerate() {
            *vr = _mm512_loadu_si512(q_ptr.add(cbase + r * ROW_STRIDE) as *const __m512i);
        }
        // Phase 1: 1-element interleave, pairs (0,1), (2,3), ..., (14,15)
        {
            let idx_a = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
            let idx_b =
                _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
            let mut i = 0;
            while i < MICRO {
                let a = v[i];
                let b = v[i + 1];
                v[i] = _mm512_permutex2var_epi32(a, idx_a, b);
                v[i + 1] = _mm512_permutex2var_epi32(a, idx_b, b);
                i += 2;
            }
        }
        // Phase 2: 2-element interleave, pairs (i,i+2), (i+1,i+3)
        {
            let idx_a = _mm512_setr_epi32(0, 1, 16, 17, 4, 5, 20, 21, 8, 9, 24, 25, 12, 13, 28, 29);
            let idx_b =
                _mm512_setr_epi32(2, 3, 18, 19, 6, 7, 22, 23, 10, 11, 26, 27, 14, 15, 30, 31);
            let mut i = 0;
            while i < MICRO {
                for j in 0..2 {
                    let a = v[i + j];
                    let b = v[i + j + 2];
                    v[i + j] = _mm512_permutex2var_epi32(a, idx_a, b);
                    v[i + j + 2] = _mm512_permutex2var_epi32(a, idx_b, b);
                }
                i += 4;
            }
        }
        // Phase 3: 4-element interleave, pairs (i+j, i+4+j)
        {
            let idx_a = _mm512_setr_epi32(0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23);
            let idx_b =
                _mm512_setr_epi32(8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31);
            let mut i = 0;
            while i < MICRO {
                for j in 0..4 {
                    let a = v[i + j];
                    let b = v[i + 4 + j];
                    v[i + j] = _mm512_permutex2var_epi32(a, idx_a, b);
                    v[i + 4 + j] = _mm512_permutex2var_epi32(a, idx_b, b);
                }
                i += 8;
            }
        }
        // Phase 4: 8-element interleave, pairs (i, i+8)
        {
            let idx_a = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23);
            let idx_b =
                _mm512_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31);
            for i in 0..MICRO / 2 {
                let a = v[i];
                let b = v[i + 8];
                v[i] = _mm512_permutex2var_epi32(a, idx_a, b);
                v[i + 8] = _mm512_permutex2var_epi32(a, idx_b, b);
            }
        }
        // store: v[g] holds 16 int32s for k-group COL_ORDER[g] (the
        // butterflies produce groups in a permuted order; storing at
        // the COL_ORDER[g] column lands each group's data where the
        // interleave reader expects it -- upstream tiled-kernel.cpp:635)
        const COL_ORDER: [usize; MICRO] = [0, 8, 1, 9, 4, 12, 5, 13, 2, 10, 3, 11, 6, 14, 7, 15];
        for (g, vg) in v.iter().enumerate() {
            _mm512_storeu_si512(
                q_ptr.add(cbase + COL_ORDER[g] * ROW_STRIDE) as *mut __m512i,
                *vg,
            );
        }
    }
}

/// The 8x16 VNNI band pass (upstream tiled_run_micro_vnni_8x16,
/// tiled-kernel.cpp:95-202). `t1` must carry the REPACKED band
/// ([`repack_src1_band_avx512`] / [`repack_src1_band_scalar`] at j0).
///
/// NB-GENERIC (IQ-3): `SUBBLK = TILE_K / NB` (NB=8 -> the IQ4_XS class
/// NS=2/NG=8; NB=16 -> the iq2_xs/iq2_s class NS=1/NG=4) -- upstream's
/// template pair <SUBBLK, NB> collapses to one const-generic. BIAS=128,
/// HAS_MIN=false for every landed format (tile.rs's spec_asserts pins
/// it); the kg = s*NG + g interleave addressing is NB-independent (kg
/// still spans 0..64 over the slab).
///
/// # Safety
/// AVX512F+VL+DQ+VNNI (+FMA) must be available at runtime; the caller
/// gates on [`tiled_vnni_supported`]. The tile/acc dims are pinned by
/// the debug_asserts and the driver's entry asserts.
#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512vl",
    enable = "avx512dq",
    enable = "avx512vnni",
    enable = "fma"
)]
pub unsafe fn run_microtile_vnni_8x16<const NB: usize, const AW: usize>(
    t0: &TileSrc0<256, 1, NB>,
    t1: &TileSrc1<256, 1>,
    i0: usize,
    j0: usize,
    acc: &mut TileAcc<AW>,
) {
    const { assert!(NB == 8 || NB == 16, "the landed formats are SUBBLK=32/16") };
    const BIAS: i32 = 128;
    const NUM_ROWS: usize = 8;
    let subblk = TILE_K / NB;
    let ns = subblk / MICRO;
    let ng = subblk / 4;
    debug_assert!(i0 + NUM_ROWS <= 256 && j0 + MICRO <= 256);
    debug_assert!(i0 + NUM_ROWS <= AW && j0 + MICRO <= AW);

    let d1_vec = _mm512_loadu_ps(t1.d[0].as_ptr().add(j0));

    let mut s1_acc = [_mm512_setzero_si512(); NUM_ROWS];

    let q_base = t1.q.as_ptr() as *const u8;
    let band_base = j0 * TILE_K;

    for s in 0..NB {
        // bsums32 = bsums[s*NS] + bsums[s*NS+1] over the band's 16 rows
        // (group-major layout: one unaligned 512-bit load per group)
        let mut bsums32 =
            _mm512_loadu_si512(t1.bsums[0][s * ns].as_ptr().add(j0) as *const __m512i);
        for u in 1..ns {
            bsums32 = _mm512_add_epi32(
                bsums32,
                _mm512_loadu_si512(t1.bsums[0][s * ns + u].as_ptr().add(j0) as *const __m512i),
            );
        }
        let bias32 = _mm512_mullo_epi32(bsums32, _mm512_set1_epi32(BIAS));

        let mut acc16 = [_mm512_setzero_si512(); NUM_ROWS];
        for g in 0..ng {
            let kg = s * ng + g;
            // the shared activation operand: dword lane r holds row
            // (j0+r)'s 4 bytes for k-group kg (the interleave layout)
            let codes = _mm512_loadu_si512(
                q_base.add(band_base + (kg % MICRO) * TILE_K + (kg / MICRO) * (MICRO * 4))
                    as *const __m512i,
            );
            for t in 0..NUM_ROWS {
                let ar = i0 + t;
                // SAFETY: the u32 load is 4-aligned (q rows are
                // 256-byte multiples off the 64-aligned struct base)
                let u4 = std::ptr::read(t0.q[ar][0].as_ptr().add(kg * 4) as *const u32);
                let u4b = _mm512_set1_epi32(u4 as i32);
                acc16[t] = _mm512_dpbusd_epi32(acc16[t], u4b, codes);
            }
        }
        // int correction: s1_acc += scales * (raw - BIAS*bsums), exact i32
        for t in 0..NUM_ROWS {
            let ar = i0 + t;
            let rawi = _mm512_sub_epi32(acc16[t], bias32);
            s1_acc[t] = _mm512_add_epi32(
                s1_acc[t],
                _mm512_mullo_epi32(rawi, _mm512_set1_epi32(t0.scales[ar][0][s])),
            );
        }
    }

    // epilogue: int -> float once per row, x d0, FMA with d1 -- the
    // AVX2 arm's exact f32 op sequence (bit-identity, see module docs)
    for t in 0..NUM_ROWS {
        let ar = i0 + t;
        let f1 = _mm512_cvtepi32_ps(s1_acc[t]);
        let result = _mm512_mul_ps(f1, _mm512_set1_ps(t0.d[0][ar]));
        let p = acc.v[ar].as_mut_ptr().add(j0);
        let current = _mm512_loadu_ps(p);
        let updated = _mm512_fmadd_ps(result, d1_vec, current);
        _mm512_storeu_ps(p, updated);
    }
}

/// The 16x16 VNNI microtile: two explicit 8x16 band passes (upstream
/// tiled_run_microtile_vnni, tiled-kernel.cpp:201-204). The wrapper
/// mirrors `run_microtile_avx2_iq4xs`'s shape (fixed 256-row tiles,
/// const-generic accumulator width for the 16-wide Kani windows).
///
/// # Safety
/// See [`run_microtile_vnni_8x16`]; `t1` must be repacked at j0.
#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512vl",
    enable = "avx512dq",
    enable = "avx512vnni",
    enable = "fma"
)]
pub unsafe fn run_microtile_vnni_iq4xs<const AW: usize>(
    t0: &TileSrc0<256, 1, NB_IQ4_XS>,
    t1: &TileSrc1<256, 1>,
    i0: usize,
    j0: usize,
    acc: &mut TileAcc<AW>,
) {
    run_microtile_vnni_8x16::<NB_IQ4_XS, AW>(t0, t1, i0, j0, acc);
    run_microtile_vnni_8x16::<NB_IQ4_XS, AW>(t0, t1, i0 + 8, j0, acc);
}

/// The NB-generic 16x16 VNNI microtile (IQ-3): the grid family's
/// production arm on vnni hosts.
///
/// # Safety
/// See [`run_microtile_vnni_8x16`]; `t1` must be repacked at j0.
#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512vl",
    enable = "avx512dq",
    enable = "avx512vnni",
    enable = "fma"
)]
pub unsafe fn run_microtile_vnni<const NB: usize, const AW: usize>(
    t0: &TileSrc0<256, 1, NB>,
    t1: &TileSrc1<256, 1>,
    i0: usize,
    j0: usize,
    acc: &mut TileAcc<AW>,
) {
    run_microtile_vnni_8x16::<NB, AW>(t0, t1, i0, j0, acc);
    run_microtile_vnni_8x16::<NB, AW>(t0, t1, i0 + 8, j0, acc);
}

/// The K-QUANT VNNI band pass (IQ-3b): the <BIAS, HAS_MIN>-generic twin
/// of [`run_microtile_vnni_8x16`] (upstream tiled-kernel.cpp:95-204 -- the
/// ONE generic kernel serves every format; ours splits only because the
/// grid arm's pinned signature predates the K-quants). The differences:
///   - BIAS is a const param (Q4K/Q5K: 0 -> bias32 stays zero; Q6K: 32);
///   - HAS_MIN carries the `s2_acc += mins[b]*bsums` chain (upstream
///     :170-183 -- computed AFTER the band pass, no dpbusd dependency,
///     no register pressure) and the epilogue's
///     `result = d0*cvt(s1) - dmin0*cvt(s2)` (fnmadd, :191-199).
///     The src1 interleave repack is UNCHANGED (format-agnostic) -- the KQ
///     caller repacks at the j0 head exactly like the grid arm.
///
/// # Safety
/// AVX512F+VL+DQ+VNNI (+FMA) must be available at runtime; `t1` must
/// carry the repacked band at j0.
#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512vl",
    enable = "avx512dq",
    enable = "avx512vnni",
    enable = "fma"
)]
pub unsafe fn run_microtile_vnni_8x16_kq<
    const NB: usize,
    const AW: usize,
    const BIAS: i32,
    const HAS_MIN: bool,
>(
    t0: &TileSrc0<256, 1, NB>,
    t1: &TileSrc1<256, 1>,
    i0: usize,
    j0: usize,
    acc: &mut TileAcc<AW>,
) {
    const {
        assert!(
            NB == 8 || NB == 16,
            "the landed K-quant classes are SUBBLK=32/16"
        )
    };
    let subblk = TILE_K / NB;
    let ns = subblk / MICRO;
    let ng = subblk / 4;
    const NUM_ROWS: usize = 8;
    debug_assert!(i0 + NUM_ROWS <= 256 && j0 + MICRO <= 256);
    debug_assert!(i0 + NUM_ROWS <= AW && j0 + MICRO <= AW);

    let d1_vec = _mm512_loadu_ps(t1.d[0].as_ptr().add(j0));

    let mut s1_acc = [_mm512_setzero_si512(); NUM_ROWS];
    let mut s2_acc = [_mm512_setzero_si512(); NUM_ROWS];

    let q_base = t1.q.as_ptr() as *const u8;
    let band_base = j0 * TILE_K;

    for s in 0..NB {
        let mut bsums32 =
            _mm512_loadu_si512(t1.bsums[0][s * ns].as_ptr().add(j0) as *const __m512i);
        for u in 1..ns {
            bsums32 = _mm512_add_epi32(
                bsums32,
                _mm512_loadu_si512(t1.bsums[0][s * ns + u].as_ptr().add(j0) as *const __m512i),
            );
        }
        let bias32 = if BIAS == 0 {
            _mm512_setzero_si512()
        } else {
            _mm512_mullo_epi32(bsums32, _mm512_set1_epi32(BIAS))
        };

        let mut acc16 = [_mm512_setzero_si512(); NUM_ROWS];
        for g in 0..ng {
            let kg = s * ng + g;
            let codes = _mm512_loadu_si512(
                q_base.add(band_base + (kg % MICRO) * TILE_K + (kg / MICRO) * (MICRO * 4))
                    as *const __m512i,
            );
            for t in 0..NUM_ROWS {
                let ar = i0 + t;
                // SAFETY: the u32 load is 4-aligned (q rows are
                // 256-byte multiples off the 64-aligned struct base)
                let u4 = std::ptr::read(t0.q[ar][0].as_ptr().add(kg * 4) as *const u32);
                let u4b = _mm512_set1_epi32(u4 as i32);
                acc16[t] = _mm512_dpbusd_epi32(acc16[t], u4b, codes);
            }
        }
        for t in 0..NUM_ROWS {
            let ar = i0 + t;
            let rawi = _mm512_sub_epi32(acc16[t], bias32);
            s1_acc[t] = _mm512_add_epi32(
                s1_acc[t],
                _mm512_mullo_epi32(rawi, _mm512_set1_epi32(t0.scales[ar][0][s])),
            );
        }
    }

    // the min chain (upstream :170-183): independent of the dpbusd
    // results, computed after the band pass
    if HAS_MIN {
        for s in 0..NB {
            let mut bsums32 =
                _mm512_loadu_si512(t1.bsums[0][s * ns].as_ptr().add(j0) as *const __m512i);
            for u in 1..ns {
                bsums32 = _mm512_add_epi32(
                    bsums32,
                    _mm512_loadu_si512(t1.bsums[0][s * ns + u].as_ptr().add(j0) as *const __m512i),
                );
            }
            for t in 0..NUM_ROWS {
                let ar = i0 + t;
                s2_acc[t] = _mm512_add_epi32(
                    s2_acc[t],
                    _mm512_mullo_epi32(bsums32, _mm512_set1_epi32(t0.mins[ar][0][s])),
                );
            }
        }
    }

    // epilogue: one cvt per chain, the min fold, the d1 FMA
    for t in 0..NUM_ROWS {
        let ar = i0 + t;
        let f1 = _mm512_cvtepi32_ps(s1_acc[t]);
        let mut result = _mm512_mul_ps(f1, _mm512_set1_ps(t0.d[0][ar]));
        if HAS_MIN {
            let f2 = _mm512_cvtepi32_ps(s2_acc[t]);
            result = _mm512_fnmadd_ps(_mm512_set1_ps(t0.dmin[0][ar]), f2, result);
        }
        let p = acc.v[ar].as_mut_ptr().add(j0);
        let current = _mm512_loadu_ps(p);
        let updated = _mm512_fmadd_ps(result, d1_vec, current);
        _mm512_storeu_ps(p, updated);
    }
}

/// The 16x16 KQ VNNI microtile: two band passes (upstream :201-204).
///
/// # Safety
/// See [`run_microtile_vnni_8x16_kq`]; `t1` must be repacked at j0.
#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512vl",
    enable = "avx512dq",
    enable = "avx512vnni",
    enable = "fma"
)]
pub unsafe fn run_microtile_vnni_kq<
    const NB: usize,
    const AW: usize,
    const BIAS: i32,
    const HAS_MIN: bool,
>(
    t0: &TileSrc0<256, 1, NB>,
    t1: &TileSrc1<256, 1>,
    i0: usize,
    j0: usize,
    acc: &mut TileAcc<AW>,
) {
    run_microtile_vnni_8x16_kq::<NB, AW, BIAS, HAS_MIN>(t0, t1, i0, j0, acc);
    run_microtile_vnni_8x16_kq::<NB, AW, BIAS, HAS_MIN>(t0, t1, i0 + 8, j0, acc);
}

#[cfg(test)]
mod tests {
    use super::super::tile::{TileAcc, TILE_K};
    use super::super::unpack::{unpack_src1_q8_k, unpack_src1_q8_k_contig, NB_IQ4_XS};
    use super::*;
    use crate::ggml::blocks::{BlockIQ4XS, BlockQ8K};
    use crate::ggml::helpers::f32_to_f16;
    use rand::{Rng, SeedableRng};

    fn make_blocks(seed: u64, n_blocks: usize) -> Vec<BlockIQ4XS> {
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        (0..n_blocks)
            .map(|_| BlockIQ4XS {
                d: f32_to_f16(0.05 + rng.random::<f32>() * 0.5),
                scales_h: rng.random::<u16>(),
                scales_l: std::array::from_fn(|_| rng.random::<u8>()),
                qs: std::array::from_fn(|_| rng.random::<u8>()),
            })
            .collect()
    }

    fn make_q8k(seed: u64, n_rows: usize) -> Vec<BlockQ8K> {
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        (0..n_rows)
            .map(|_| {
                let vals: Vec<f32> = (0..TILE_K)
                    .map(|_| rng.random::<f32>() * 2.0 - 1.0)
                    .collect();
                let mut blocks = vec![unsafe { std::mem::zeroed::<BlockQ8K>() }];
                crate::ggml::quantize::quantize_row_q8_k(&vals, &mut blocks);
                blocks.pop().unwrap()
            })
            .collect()
    }

    fn build_t1<const ROWS: usize>(q8rows: &[BlockQ8K], n_rows: usize) -> TileSrc1<ROWS, 1> {
        let row_refs: Vec<&[BlockQ8K]> = q8rows.iter().map(|r| std::slice::from_ref(r)).collect();
        let mut t = TileSrc1::<ROWS, 1>::zeroed();
        unpack_src1_q8_k(&row_refs, 0, n_rows, &mut t);
        t
    }

    /// The interleave contract, laptop-runnable: the scalar mirror is a
    /// PERMUTATION of the band (every source byte lands exactly once --
    /// byte-multiset equality), and the placement matches the address
    /// formula `interleave_offset` the microtile reads (a wrong index
    /// map cannot pass both).
    #[test]
    fn repack_mirror_is_permutation_matching_contract() {
        let q8rows = make_q8k(0xBEEF, 16);
        let mut t1: TileSrc1<16, 1> = build_t1(&q8rows, 16);

        let natural: Vec<u8> = (0..16)
            .flat_map(|r| t1.q[r][0].iter().map(|&b| b as u8))
            .collect();
        repack_src1_band_scalar(&mut t1, 0);
        let repacked: Vec<u8> = (0..16)
            .flat_map(|r| t1.q[r][0].iter().map(|&b| b as u8))
            .collect();

        // permutation: same byte multiset
        let mut a = natural.clone();
        let mut b = repacked.clone();
        a.sort_unstable();
        b.sort_unstable();
        assert_eq!(a, b, "the repack must be a permutation of the band");
        // contract: interleave_offset(kg, r, b) holds original row r's
        // byte kg*4+b
        for kg in 0..TILE_K / 4 {
            for r in 0..MICRO {
                for bidx in 0..4 {
                    let off = interleave_offset(kg, r, bidx);
                    assert_eq!(
                        repacked[off],
                        natural[r * TILE_K + kg * 4 + bidx],
                        "interleave contract broken at kg={kg} r={r} b={bidx}"
                    );
                }
            }
        }
    }

    /// The SIMD repack == the scalar mirror, byte for byte (fishtank-
    /// hosted: the butterfly phases are AVX512F machine code).
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn repack_avx512_matches_scalar_mirror() {
        if !tiled_vnni_supported() {
            eprintln!("SKIP: host lacks AVX512F+VNNI");
            return;
        }
        for seed in [0xC0FFEEu64, 0x5EED] {
            let q8rows = make_q8k(seed, 16);
            // two independent unpacks of the same deterministic rows
            // (the tiles are not Clone; identical inputs -> identical
            // bytes)
            let mut t_simd: TileSrc1<16, 1> = build_t1(&q8rows, 16);
            let mut t_mirror: TileSrc1<16, 1> = build_t1(&q8rows, 16);
            // SAFETY: gated on tiled_vnni_supported above
            unsafe { repack_src1_band_avx512(&mut t_simd, 0) };
            repack_src1_band_scalar(&mut t_mirror, 0);
            for r in 0..MICRO {
                assert_eq!(t_simd.q[r][0], t_mirror.q[r][0], "seed {seed} row {r}");
            }
        }
    }

    /// THE BIT-IDENTITY PIN (the design's central claim, fishtank-
    /// hosted): the VNNI arm through the full microtile == the AVX2
    /// arm, bit for bit, at the production tile shape.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn microtile_vnni_matches_avx2_bitexact() {
        use super::super::microtile::run_microtile_scalar_iq4xs;
        use super::super::microtile_avx2::tiled_avx2_supported;
        if !tiled_vnni_supported() || !tiled_avx2_supported() {
            eprintln!("SKIP: host lacks AVX512F+VNNI or AVX2+FMA");
            return;
        }
        let weights = make_blocks(4242, 256);
        let q8rows = make_q8k(0xD00D, 16);

        let mut t0: TileSrc0<256, 1, NB_IQ4_XS> = TileSrc0::zeroed();
        super::super::unpack::unpack_iq4_xs(&weights, 1, 256, &mut t0);
        let mut t1: TileSrc1<256, 1> = build_t1(&q8rows, 16);
        let mut t1_v: TileSrc1<256, 1> = build_t1(&q8rows, 16);

        let mut acc_avx2: TileAcc<256> = TileAcc::zeroed();
        unsafe {
            super::super::microtile_avx2::run_microtile_avx2_iq4xs::<256>(
                &t0,
                &t1,
                0,
                0,
                &mut acc_avx2,
            )
        };
        // SAFETY: gated above; t1_v repacked at band 0
        unsafe { repack_src1_band_avx512(&mut t1_v, 0) };
        let mut acc_vnni: TileAcc<256> = TileAcc::zeroed();
        // SAFETY: gated above; t1_v repacked at band 0
        unsafe { run_microtile_vnni_iq4xs::<256>(&t0, &t1_v, 0, 0, &mut acc_vnni) };
        for i in 0..MICRO {
            for j in 0..MICRO {
                assert_eq!(
                    acc_vnni.v[i][j].to_bits(),
                    acc_avx2.v[i][j].to_bits(),
                    "vnni vs avx2 bit mismatch at ({i},{j})"
                );
            }
        }
        // non-vacuity sanity: the values are live (not all zero)
        assert!(acc_avx2.v[0][0] != 0.0);
        // and the scalar reference stays in the standing reassociation
        // band (the AVX2 arm's documented class vs the scalar fold)
        let mut acc_scalar: TileAcc<256> = TileAcc::zeroed();
        run_microtile_scalar_iq4xs(&t0, &t1, 0, 0, &mut acc_scalar);
        for i in 0..MICRO {
            for j in 0..MICRO {
                let d = (acc_avx2.v[i][j] - acc_scalar.v[i][j]).abs();
                assert!(d / acc_scalar.v[i][j].abs().max(1e-3) <= 1e-4);
            }
        }
    }

    /// THE CORRUPTED-BSUMS DISCRIMINATOR (fishtank-hosted): the VNNI
    /// arm's bias correction is LOAD-BEARING -- corrupting one bsum
    /// must diverge the VNNI output while the AVX2 arm (which never
    /// reads bsums) is unchanged. Proves the correction path is live
    /// and the bit-identity pin is not vacuously equal-zeroes.
    // Heap-construction helpers: a debug-build test frame allocates a
    // stack slot for EVERY Box::new(x) temporary, so this test's frame
    // alone would exceed the 2-MB test-thread stack (found live: the
    // naively-boxed test still overflowed). Routing each construction
    // through a small fn keeps the temporaries in short-lived frames.
    fn acc256() -> Box<TileAcc<256>> {
        Box::new(TileAcc::zeroed())
    }
    fn t0_nb16() -> Box<TileSrc0<256, 1, 16>> {
        Box::new(TileSrc0::zeroed())
    }
    fn t0_nb8() -> Box<TileSrc0<256, 1, NB_IQ4_XS>> {
        Box::new(TileSrc0::zeroed())
    }
    fn t1_256(q8rows: &[BlockQ8K]) -> Box<TileSrc1<256, 1>> {
        Box::new(build_t1(q8rows, 16))
    }

    /// The grid family's VNNI-vs-scalar arm (IQ-3, fishtank-hosted): the
    /// documented REASSOCIATION class (one cvt of the exact i32 per
    /// slab vs the per-subblock f32 folds -- NEVER bit-exact, the IQ-1
    /// avx2-vs-scalar pattern), the determinism arm, and the
    /// corrupted-bsums discriminator proving the bias-correction path
    /// is live for the grids too.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn microtile_vnni_grid_vs_scalar_band() {
        use super::super::microtile::run_microtile_scalar;
        use super::super::unpack::{unpack_iq2_xs, unpack_iq3_xxs};
        use crate::ggml::blocks::{BlockIQ2XS, BlockIQ3XXS};
        use crate::ggml::helpers::f32_to_f16;
        if !tiled_vnni_supported() {
            eprintln!("SKIP: host lacks AVX512F+VNNI");
            return;
        }
        let mut rng = rand::rngs::StdRng::seed_from_u64(0x621D);
        let d = f32_to_f16(0.05 + rng.random::<f32>() * 0.5);

        // (a) NB=16 geometry (iq2_xs, SUBBLK=16). The tiles/accumulators
        // are BOXED: six 256-KB accumulator planes on the test thread's
        // 2-MB stack overflow (the round-2 tests fit; this one does not).
        let w2xs: Vec<BlockIQ2XS> = (0..256)
            .map(|_| BlockIQ2XS {
                d,
                qs: std::array::from_fn(|_| rng.random::<u16>()),
                scales: std::array::from_fn(|_| rng.random::<u8>()),
            })
            .collect();
        let q8rows = make_q8k(0x621E, 16);
        let mut t0 = t0_nb16();
        unpack_iq2_xs(&w2xs, 1, 256, &mut t0);
        let mut t1 = t1_256(&q8rows);
        let mut t1_v = t1_256(&q8rows);

        let mut acc_scalar = acc256();
        run_microtile_scalar::<256, 256, 256, 16>(&t0, &t1, 0, 0, &mut acc_scalar);
        // SAFETY: gated above; t1_v repacked at band 0
        unsafe { repack_src1_band_avx512(&mut t1_v, 0) };
        let mut acc_vnni = acc256();
        unsafe { run_microtile_vnni::<16, 256>(&t0, &t1_v, 0, 0, &mut acc_vnni) };
        // determinism arm
        let mut acc_vnni2 = acc256();
        unsafe { run_microtile_vnni::<16, 256>(&t0, &t1_v, 0, 0, &mut acc_vnni2) };
        // the reassociation band
        for i in 0..MICRO {
            for j in 0..MICRO {
                assert_eq!(
                    acc_vnni.v[i][j].to_bits(),
                    acc_vnni2.v[i][j].to_bits(),
                    "det ({i},{j})"
                );
                let d = (acc_vnni.v[i][j] - acc_scalar.v[i][j]).abs();
                assert!(
                    d <= 1e-4 * acc_scalar.v[i][j].abs().max(1e-3),
                    "iq2_xs band exceeded at ({i},{j}): vnni={} scalar={}",
                    acc_vnni.v[i][j],
                    acc_scalar.v[i][j]
                );
            }
        }
        assert!(acc_scalar.v[0][0] != 0.0);
        // the corrupted-bsums discriminator at NB=16 (NS=1: one bsum
        // group per subblock)
        let mut t1_bad = t1_256(&q8rows);
        t1_bad.bsums[0][0][3] = t1_bad.bsums[0][0][3].wrapping_add(0x4000);
        let mut acc_bad = acc256();
        // SAFETY: gated above
        unsafe {
            repack_src1_band_avx512(&mut t1_bad, 0);
            run_microtile_vnni::<16, 256>(&t0, &t1_bad, 0, 0, &mut acc_bad)
        };
        let mut diff = 0usize;
        for i in 0..MICRO {
            for j in 0..MICRO {
                if acc_vnni.v[i][j].to_bits() != acc_bad.v[i][j].to_bits() {
                    diff += 1;
                }
            }
        }
        assert!(
            diff > 0,
            "iq2_xs: corrupted bsums must diverge the VNNI arm"
        );

        // (b) NB=8 grid geometry (iq3_xxs, SUBBLK=32)
        let w3xxs: Vec<BlockIQ3XXS> = (0..256)
            .map(|_| BlockIQ3XXS {
                d,
                qs: std::array::from_fn(|_| rng.random::<u8>()),
            })
            .collect();
        let mut t0b = t0_nb8();
        unpack_iq3_xxs(&w3xxs, 1, 256, &mut t0b);
        let mut t1b = t1_256(&q8rows);
        let mut t1bv = t1_256(&q8rows);
        let mut acc_scalar_b = acc256();
        run_microtile_scalar::<256, 256, 256, NB_IQ4_XS>(&t0b, &t1b, 0, 0, &mut acc_scalar_b);
        // SAFETY: gated above
        unsafe { repack_src1_band_avx512(&mut t1bv, 0) };
        let mut acc_vnni_b = acc256();
        unsafe { run_microtile_vnni::<NB_IQ4_XS, 256>(&t0b, &t1bv, 0, 0, &mut acc_vnni_b) };
        for i in 0..MICRO {
            for j in 0..MICRO {
                let d = (acc_vnni_b.v[i][j] - acc_scalar_b.v[i][j]).abs();
                assert!(
                    d <= 1e-4 * acc_scalar_b.v[i][j].abs().max(1e-3),
                    "iq3_xxs band exceeded at ({i},{j})"
                );
            }
        }
        assert!(acc_scalar_b.v[0][0] != 0.0);

        // THE BIT-IDENTITY PIN at BOTH grid geometries: the vnni and avx2
        // arms share the one-cvt-per-slab fold, so they must agree
        // BIT-FOR-BIT (the round-2 claim extended to the grids -- the
        // band comparisons above are vs the scalar reference and cannot
        // establish this).
        if super::super::microtile_avx2::tiled_avx2_supported() {
            let mut acc_avx2_a = acc256();
            // SAFETY: gated on avx2 support just above
            unsafe {
                super::super::microtile_avx2::run_microtile_avx2::<16, 256>(
                    &t0,
                    &t1,
                    0,
                    0,
                    &mut acc_avx2_a,
                )
            };
            for i in 0..MICRO {
                for j in 0..MICRO {
                    assert_eq!(
                        acc_vnni.v[i][j].to_bits(),
                        acc_avx2_a.v[i][j].to_bits(),
                        "iq2_xs: vnni vs avx2 bit mismatch at ({i},{j})"
                    );
                }
            }
            let mut acc_avx2_b = acc256();
            // SAFETY: gated on avx2 support just above
            unsafe {
                super::super::microtile_avx2::run_microtile_avx2::<NB_IQ4_XS, 256>(
                    &t0b,
                    &t1b,
                    0,
                    0,
                    &mut acc_avx2_b,
                )
            };
            for i in 0..MICRO {
                for j in 0..MICRO {
                    assert_eq!(
                        acc_vnni_b.v[i][j].to_bits(),
                        acc_avx2_b.v[i][j].to_bits(),
                        "iq3_xxs: vnni vs avx2 bit mismatch at ({i},{j})"
                    );
                }
            }
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn microtile_vnni_corrupted_bsums_diverges() {
        use super::super::microtile_avx2::tiled_avx2_supported;
        if !tiled_vnni_supported() || !tiled_avx2_supported() {
            eprintln!("SKIP: host lacks AVX512F+VNNI or AVX2+FMA");
            return;
        }
        let weights = make_blocks(1717, 256);
        let q8rows = make_q8k(0xFEED, 16);
        let mut t0: TileSrc0<256, 1, NB_IQ4_XS> = TileSrc0::zeroed();
        super::super::unpack::unpack_iq4_xs(&weights, 1, 256, &mut t0);
        let mut t1_clean: TileSrc1<256, 1> = build_t1(&q8rows, 16);
        let mut t1_bad: TileSrc1<256, 1> = build_t1(&q8rows, 16);
        // corrupt bsum group 0 of row 3 (lives in the s=0 bias32)
        t1_bad.bsums[0][0][3] = t1_bad.bsums[0][0][3].wrapping_add(0x4000);

        let mut acc_clean: TileAcc<256> = TileAcc::zeroed();
        // SAFETY: gated above
        unsafe {
            repack_src1_band_avx512(&mut t1_clean, 0);
            run_microtile_vnni_iq4xs::<256>(&t0, &t1_clean, 0, 0, &mut acc_clean)
        };
        let mut acc_bad: TileAcc<256> = TileAcc::zeroed();
        // SAFETY: gated above
        unsafe {
            repack_src1_band_avx512(&mut t1_bad, 0);
            run_microtile_vnni_iq4xs::<256>(&t0, &t1_bad, 0, 0, &mut acc_bad)
        };
        let mut diff = 0usize;
        for i in 0..MICRO {
            for j in 0..MICRO {
                if acc_clean.v[i][j].to_bits() != acc_bad.v[i][j].to_bits() {
                    diff += 1;
                }
            }
        }
        assert!(diff > 0, "corrupted bsums must diverge the VNNI arm");
    }

    /// The repack must be a BAND-LOCAL permutation: repacking band 0
    /// cannot touch band 16 (the driver repacks per band just-in-time,
    /// so earlier bands' repacked bytes stay live while later bands
    /// are still natural).
    #[test]
    fn repack_mirror_is_band_local() {
        let q8rows = make_q8k(0x1010, 32);
        let mut flat: Vec<BlockQ8K> = Vec::new();
        for r in &q8rows {
            flat.push(*r);
        }
        let mut t1: TileSrc1<32, 1> = TileSrc1::zeroed();
        unpack_src1_q8_k_contig(&flat, 1, 0, 32, &mut t1);
        let band1_before: Vec<u8> = (16..32)
            .flat_map(|r| t1.q[r][0].iter().map(|&b| b as u8))
            .collect();
        repack_src1_band_scalar(&mut t1, 0);
        let band1_after: Vec<u8> = (16..32)
            .flat_map(|r| t1.q[r][0].iter().map(|&b| b as u8))
            .collect();
        assert_eq!(
            band1_before, band1_after,
            "the band-0 repack touched band 1"
        );
    }
}

/// Fixed-dim Kani SHARDS (the 2026-12-10l harness-shard contract):
/// pure-integer models of the new index math, concrete dims,
/// symbolic placement. The symbolic-payload microtile body is the
/// documented OOM class (the IQ-1 five-cuts record) and is unnecessary
/// given the bit-identity to the AVX2 arm; the SIMD bodies are
/// probe-gated machine code (the vec_llama.rs manifest precedent).
#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// The band address chain of `run_microtile_vnni_8x16`
    /// (model): for EVERY in-range placement (i0, j0, s, g, t) the four
    /// addresses the kernel derives -- the bsums load, the interleave
    /// codes load, the weight u32 load, and the acc store -- stay
    /// inside their planes' bounds. The NB=16 twin covers the IQ-3
    /// grid geometry (NS=1/NG=4; the kg span is unchanged).
    #[kani::proof]
    fn vnni_band_address_in_bounds() {
        const NB: usize = NB_IQ4_XS; // 8
        const SUBBLK: usize = TILE_K / NB;
        const NS: usize = SUBBLK / MICRO;
        const NG: usize = SUBBLK / 4;

        let j0: usize = kani::any();
        // the bound as a subtraction: j0 + MICRO in the assume itself
        // overflows on unconstrained symbolic usize (the CBMC round-9
        // class -- the 2026-12-22f bill caught this harness bug, the
        // production arm only ever sees bounded values)
        kani::assume(j0 % MICRO == 0 && j0 <= 256 - MICRO);
        let i0: usize = kani::any();
        kani::assume(i0 <= 256 - 8);
        let s: usize = kani::any();
        kani::assume(s < NB);
        let g: usize = kani::any();
        kani::assume(g < NG);
        let t: usize = kani::any();
        kani::assume(t < 8);

        // bsums load: group s*NS (+u), row j0 -- inside [0, 16*256) i32
        let bs_off = (s * NS) * 256 + j0;
        assert!(bs_off + 16 <= 16 * 256);

        // interleave codes load: band_base + (kg%16)*256 + (kg/16)*64
        let kg = s * NG + g;
        assert!(kg < 64);
        let band_base = j0 * TILE_K;
        let codes_off = band_base + (kg % MICRO) * TILE_K + (kg / MICRO) * (MICRO * 4);
        assert!(codes_off + 64 <= band_base + MICRO * TILE_K);

        // weight u32 load: row i0+t, slab 0, byte kg*4
        let ar = i0 + t;
        assert!(ar < 256);
        let w_off = ar * TILE_K + kg * 4;
        assert!(w_off + 4 <= 256 * TILE_K);

        // acc store: row ar, col j0..j0+16 (AW == 256 at production)
        assert!(ar * 256 + j0 + 16 <= 256 * 256);
    }

    /// The NB=16 twin (IQ-3): the same address chain at the grid
    /// geometry (SUBBLK=16 -> NS=1/NG=4; NB=16 scale slots).
    #[kani::proof]
    fn vnni_band_address_in_bounds_nb16() {
        const NB: usize = 16;
        const SUBBLK: usize = TILE_K / NB;
        const NS: usize = SUBBLK / MICRO;
        const NG: usize = SUBBLK / 4;

        let j0: usize = kani::any();
        kani::assume(j0 % MICRO == 0 && j0 <= 256 - MICRO);
        let i0: usize = kani::any();
        kani::assume(i0 <= 256 - 8);
        let s: usize = kani::any();
        kani::assume(s < NB);
        let g: usize = kani::any();
        kani::assume(g < NG);
        let t: usize = kani::any();
        kani::assume(t < 8);

        let bs_off = (s * NS) * 256 + j0;
        assert!(bs_off + 16 <= 16 * 256);

        let kg = s * NG + g;
        assert!(kg < 64);
        let band_base = j0 * TILE_K;
        let codes_off = band_base + (kg % MICRO) * TILE_K + (kg / MICRO) * (MICRO * 4);
        assert!(codes_off + 64 <= band_base + MICRO * TILE_K);

        let ar = i0 + t;
        assert!(ar < 256);
        let w_off = ar * TILE_K + kg * 4;
        assert!(w_off + 4 <= 256 * TILE_K);

        assert!(ar * 256 + j0 + 16 <= 256 * 256);
    }

    /// The repack permutation (model of `repack_src1_band_scalar`'s
    /// address derivation): for EVERY (kg, r, b) the derived
    /// (dst_row, dst_byte) stays inside the band, and the map is
    /// INJECTIVE (distinct (kg, r, b) land at distinct offsets -- the
    /// permutation property the round-trip pin exercises over full
    /// payloads, proven here for the index arithmetic alone).
    #[kani::proof]
    fn repack_src1_band_permutation_in_bounds() {
        let kg: usize = kani::any();
        kani::assume(kg < 64);
        let r: usize = kani::any();
        kani::assume(r < MICRO);
        let b: usize = kani::any();
        kani::assume(b < 4);

        let off = interleave_offset(kg, r, b);
        // inside the band
        assert!(off < MICRO * TILE_K);
        let dst_row = off / TILE_K;
        let dst_byte = off % TILE_K;
        assert!(dst_row < MICRO);
        // injectivity: a second symbolic point colliding with this one
        // must be the same (kg, r, b)
        let kg2: usize = kani::any();
        let r2: usize = kani::any();
        let b2: usize = kani::any();
        kani::assume(kg2 < 64 && r2 < MICRO && b2 < 4);
        if interleave_offset(kg2, r2, b2) == off {
            assert!(kg2 == kg && r2 == r && b2 == b);
        }
    }
}
