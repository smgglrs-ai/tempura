//! The IQ-1 tiled matmul DRIVER (docs/iq-tiled-design.md): macrotile
//! windows over (weight rows x activation rows) swept K in 256-element
//! slabs, engaging from `ggml::mul_mat::mul_mat_q`/`mul_mat_q_preq` via
//! the fall-through contract -- `mul_mat_q_tiled(..)` returns false and
//! the existing per-element vec_dot path runs unchanged whenever the
//! eligibility gate does not fire.
//!
//! Structure (upstream `ggml_compute_forward_mul_mat_tiled_driver` +
//! `_one_chunk` at the pin 279ba5e9, adapted to the IQ-0 const-generic
//! tiles + this codebase's par_run pool):
//!
//! - ENGAGEMENT (the design's gate, owner-pinned): `IQ4_XS && m >= 8 &&
//!   k % 256 == 0 && x86-avx2` (min-rows PINNED at 8, no knob). Returns
//!   false otherwise. Bisects: `TEMPURA_NO_TILED_MM` opts the whole
//!   driver off; `TEMPURA_NO_TILED_AVX2` selects the scalar-tiled
//!   microtile (the correctness arm; the classes differ -- the wiring
//!   proofs below pin distinct value signatures).
//! - WINDOWS: weight-side windows of `win_n` rows (<= 256, stepped down
//!   with n so the macrotile grid keeps >= ~8x-thread tiles),
//!   activation-side windows of <= 256 rows. Each (wn, wm) macrotile is
//!   one par_run work unit: writes are DISJOINT BY CONSTRUCTION (each
//!   output element (act row, weight row) belongs to exactly one
//!   macrotile, and par_run partitions the macrotile index range).
//! - PER MACROTILE: sweep K in slabs; per slab unpack the weight window
//!   (per-call unpack -- the owner memory decision; persistent panels
//!   are the recorded follow-up gate) and the activation window
//!   (ragged-m zero-pad at the map, IQ-0's contract), zero-pad the
//!   weight tail rows (upstream leaves them stale-but-clipped; we zero
//!   so every microtile read is defined zero state), then run the 16x16
//!   microtiles (j-band outer, i inner -- upstream's order).
//! - THREADING: the per-thread 512 KB-class workspace (upstream
//!   TILED_WS_SLOT) as a thread_local Box -- one per pool worker, the
//!   Q8K_BUF precedent's lazy-init shape. raw pointers inside the
//!   par_run closure follow the step-10 SAFETY discipline (every offset
//!   bound is pinned by the entry asserts + the macrotile partition).
//!
//! # The band table (the design's verification story, as landed)
//!
//! | arm vs arm                          | class           | gate |
//! |-------------------------------------|-----------------|------|
//! | scalar-tiled vs its own doc fold    | bit-exact       | 0.0  |
//! | scalar-tiled vs scalar-tiled        | determinism     | 0.0  |
//! | avx2-tiled vs scalar-tiled          | reassociation   | 1e-4 |
//! | vnni-tiled vs avx2-tiled            | BIT-IDENTICAL   | 0.0  |
//! |   (the IQ-2b round-2 arm: dpbusd's biased dot minus BIAS*bsums  |
//! |    is exactly the avx2 debiased corr, and the f32 fold is the   |
//! |    same op sequence -- microtile_avx512's module docs)          |
//! | tiled (either) vs per-element vec_dot| fold-shape     | 1e-4 |
//! | tiled (either) vs C tiled-ON dst     | fold-shape      | 1e-4 |
//! | per-element vs C tiled-OFF dst       | quantizer+fold  | 1e-4 |
//!
//! The INTEGER slab content is identical across every arm for ALL
//! inputs (the flagship Verus proof,
//! verus-verified/ggml_tiled_unpack.rs `iq4xs_slab_sums_equal_generic`):
//! per (row, col, subblock), `scales[s] * corr` is the same exact i32
//! whether it comes from the biased-codes tile + debiased dot (scalar
//! arm), the sign-trick maddubs/madd chain (AVX2 arm), or the scalar
//! vec_dot generic's per-group sums.

use super::microtile::{run_microtile_scalar, run_microtile_scalar_kq};
use super::tile::{TileAcc, TileSrc0, TileSrc1, MICRO, TILE_K, TILE_ROWS};
use super::unpack::{unpack_iq4_xs_best, unpack_src1_q8_k_contig};
// NB_IQ4_XS is consumed only by the non-x86 run_avx2 stub below.
#[cfg(not(target_arch = "x86_64"))]
use super::unpack::NB_IQ4_XS;
use crate::ggml::blocks::{
    cast_blocks, BlockIQ2S, BlockIQ2XS, BlockIQ2XXS, BlockIQ3S, BlockIQ3XXS, BlockIQ4XS, BlockQ4K,
    BlockQ5K, BlockQ6K, BlockQ8K,
};
use crate::ggml::GgmlType;

/// The per-thread workspace (upstream `struct tiled_ws` in the 512 KB
/// TILED_WS_SLOT; ours is ~423 KB, allocated lazily per pool worker).
/// IQ-3: const-generic over NB -- the SUBBLK=16 formats' scale plane is
/// twice the size; a pool thread serving both classes holds one of each
/// (~510 KB, still inside the slot-class budget).
pub(crate) struct TiledWs<const NB: usize> {
    pub t0: TileSrc0<TILE_ROWS, 1, NB>,
    pub t1: TileSrc1<TILE_ROWS, 1>,
    pub acc: TileAcc<TILE_ROWS>,
}

impl<const NB: usize> TiledWs<NB> {
    #[inline]
    pub(crate) fn zeroed() -> Self {
        Self {
            t0: TileSrc0::zeroed(),
            t1: TileSrc1::zeroed(),
            acc: TileAcc::zeroed(),
        }
    }
}

thread_local! {
    /// One workspace per pool worker thread (the Q8K_BUF precedent's
    /// lazy-init shape; the pool never runs two closures concurrently on
    /// one thread, so RefCell's exclusive borrow is structural). IQ-3:
    /// one slot per NB class (thread_locals cannot be const-generic;
    /// lazily allocated per class actually used).
    static TILED_WS_NB8: std::cell::RefCell<Option<Box<TiledWs<8>>>> =
        const { std::cell::RefCell::new(None) };
    static TILED_WS_NB16: std::cell::RefCell<Option<Box<TiledWs<16>>>> =
        const { std::cell::RefCell::new(None) };
}

/// Which microtile arm a call runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TiledArm {
    /// The reference fold (upstream tiled_run_microtile_scalar).
    ScalarTiled,
    /// The production sign-trick AVX2 arm.
    Avx2,
    /// The IQ-2b round-2 AVX512VNNI arm (upstream
    /// tiled_run_microtile_vnni) -- BIT-IDENTICAL to Avx2 by
    /// construction (see microtile_avx512's module docs); requires the
    /// src1 band repack (interleave layout) at each j0 head.
    Avx512Vnni,
}

/// The landed tiled formats (IQ-3): upstream's dispatch table at
/// tiled.cpp:1170-1196 restricted to the BIAS=128/HAS_MIN=false family
/// our tile structs + arms serve (the K-quants' HAS_MIN arms and
/// IQ1_S/IQ1_M stay out per the design's format-coverage decision).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TiledFormat {
    Iq4Xs,
    Iq2Xxs,
    Iq2Xs,
    Iq2S,
    Iq3Xxs,
    Iq3S,
    Q4K,
    Q5K,
    Q6K,
}

impl TiledFormat {
    pub fn from_type(t: GgmlType) -> Option<Self> {
        match t {
            GgmlType::IQ4XS => Some(Self::Iq4Xs),
            GgmlType::IQ2XXS => Some(Self::Iq2Xxs),
            GgmlType::IQ2XS => Some(Self::Iq2Xs),
            GgmlType::IQ2S => Some(Self::Iq2S),
            GgmlType::IQ3XXS => Some(Self::Iq3Xxs),
            GgmlType::IQ3S => Some(Self::Iq3S),
            GgmlType::Q4K => Some(Self::Q4K),
            GgmlType::Q5K => Some(Self::Q5K),
            GgmlType::Q6K => Some(Self::Q6K),
            _ => None,
        }
    }

    /// Scale slots per 256-slab (= 256 / SUBBLK; the microtile arms'
    /// const-generic parameter).
    pub fn nb(&self) -> usize {
        match self {
            Self::Iq2Xs | Self::Iq2S | Self::Q6K => 16,
            _ => 8,
        }
    }

    /// The K-quant class pin (the microtile arms' BIAS/HAS_MIN const
    /// params): Q4_K/Q5_K are <32, true, 0> (raw codes, mins live),
    /// Q6_K is <16, false, 32> (the 6-bit field IS v+32).
    pub fn is_kq(&self) -> bool {
        matches!(self, Self::Q4K | Self::Q5K | Self::Q6K)
    }

    /// Raw block size in bytes (the driver's cast/stride unit).
    pub fn block_size(&self) -> usize {
        match self {
            Self::Iq4Xs => std::mem::size_of::<BlockIQ4XS>(),
            Self::Iq2Xxs => std::mem::size_of::<BlockIQ2XXS>(),
            Self::Iq2Xs => std::mem::size_of::<BlockIQ2XS>(),
            Self::Iq2S => std::mem::size_of::<BlockIQ2S>(),
            Self::Iq3Xxs => std::mem::size_of::<BlockIQ3XXS>(),
            Self::Iq3S => std::mem::size_of::<BlockIQ3S>(),
            Self::Q4K => std::mem::size_of::<BlockQ4K>(),
            Self::Q5K => std::mem::size_of::<BlockQ5K>(),
            Self::Q6K => std::mem::size_of::<BlockQ6K>(),
        }
    }
}

// -- eligibility ---------------------------------------------------------------

fn env_flag(name: &str) -> bool {
    std::env::var(name).map(|v| v != "0").unwrap_or(false)
}

/// TEMPURA_NO_TILED_MM: opts the whole tiled driver off (fall-through).
fn tiled_mm_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| !env_flag("TEMPURA_NO_TILED_MM"))
}

/// TEMPURA_NO_TILED_AVX2: selects the scalar-tiled microtile arm.
fn tiled_avx2_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| !env_flag("TEMPURA_NO_TILED_AVX2"))
}

/// TEMPURA_NO_TILED_AVX512: selects the AVX2 microtile arm (the
/// IQ-2b round-2 bisect; the VNNI arm is the default wherever the
/// host probes avx512f+vl+dq+vnni).
fn tiled_vnni_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !env_flag("TEMPURA_NO_TILED_AVX512") && super::microtile_avx512::tiled_vnni_supported()
    })
}

/// The VNNI arm's dispatch counter (the bisect wiring proof's
/// non-vacuity: the arm is BIT-IDENTICAL to Avx2, so the counter delta
/// -- not a value difference -- proves the default arm engaged; the
/// PAR_PREFILL_WINDOWED_DISPATCH_CALLS pattern).
pub static TILED_VNNI_DISPATCH_CALLS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

#[cfg(target_arch = "x86_64")]
fn tiled_arch_ok() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(super::microtile_avx2::tiled_avx2_supported)
}
#[cfg(not(target_arch = "x86_64"))]
fn tiled_arch_ok() -> bool {
    false
}

/// The engagement gate (owner-pinned): a landed tiled format, m >= 8,
/// k % 256 == 0, x86 AVX2+FMA, and the master bisect unset.
pub fn tiled_eligible(src0_type: GgmlType, m: usize, k: usize) -> bool {
    TiledFormat::from_type(src0_type).is_some()
        && m >= 8
        && k % 256 == 0
        && k >= 256
        && tiled_mm_enabled()
        && tiled_arch_ok()
}

// -- window decomposition (pure; extracted for the Kani harnesses) --------------

/// Macrotile (wn, wm) -> (col0, n_win, row0, m_win). Pure usize math on
/// the driver's fixed invariants; the harnesses prove every derived
/// offset stays inside the asserted matrix sizes.
#[inline]
pub(crate) fn macrotile_of(
    idx: usize,
    wm_count: usize,
    win_n: usize,
    n: usize,
    m: usize,
) -> (usize, usize, usize, usize) {
    debug_assert!(win_n > 0 && win_n.is_multiple_of(MICRO));
    let wn = idx / wm_count;
    let wm = idx % wm_count;
    let col0 = wn * win_n;
    let n_win = win_n.min(n - col0);
    let row0 = wm * TILE_ROWS;
    let m_win = TILE_ROWS.min(m - row0);
    debug_assert!(n_win >= 1 && m_win >= 1);
    (col0, n_win, row0, m_win)
}

/// The unpack window slice lengths for macrotile row counts (n_win
/// weight rows, m_win act rows) at k-block `kblk`: the LAST row only
/// needs block 0 of the slab, so the span is (rows-1)*stride + kblk + 1
/// blocks (the src0 seam pre-offsets at the k-block base; src1 takes
/// the kblk argument its contig unpack owns).
#[inline]
pub(crate) fn window_span_blocks(rows: usize, kblocks: usize, kblk: usize) -> usize {
    (rows - 1) * kblocks + kblk + 1
}

/// Weight-side macrotile sizing: step `win_n` down from 256 while the
/// macrotile grid is far below the pool parallelism (upstream steps its
/// chunk_size down the same way). Never below 64 (weight-reuse
/// amortization vs window overhead).
pub(crate) fn choose_win_n(n: usize, m: usize, threads: usize) -> usize {
    let wm_count = m.div_ceil(TILE_ROWS);
    let mut win_n = TILE_ROWS;
    while win_n > 64 && n.div_ceil(win_n) * wm_count < threads * 8 {
        win_n /= 2;
    }
    win_n
}

// -- the core ------------------------------------------------------------------

/// The fall-through entry: computes dst via the tiled path when
/// eligible, returns false when the caller must run the stock path.
///
/// `act_q8k` is the pre-quantized activation buffer -- q8_K rows
/// (the `vec_dot_type` of IQ4_XS), exactly what `mul_mat_q` /
/// `PreQuantizedQ8` already produce.
pub fn mul_mat_q_tiled(
    src0_type: GgmlType,
    src0: &[u8],
    act_q8k: &[u8],
    dst: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) -> bool {
    let Some(fmt) = TiledFormat::from_type(src0_type) else {
        return false;
    };
    if !tiled_eligible(src0_type, m, k) {
        return false;
    }
    let arm = if tiled_vnni_enabled() {
        TILED_VNNI_DISPATCH_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        TiledArm::Avx512Vnni
    } else if tiled_avx2_enabled() {
        TiledArm::Avx2
    } else {
        TiledArm::ScalarTiled
    };
    match fmt.nb() {
        8 => forced_nb8(arm, fmt, src0, act_q8k, dst, m, n, k),
        _ => forced_nb16(arm, fmt, src0, act_q8k, dst, m, n, k),
    }
    true
}

/// The forced-arm core (public for kernel-verify's `compare_gemm` sides
/// and the bisect wiring proofs; the arm is a parameter so the callers
/// are env-independent). Ignores the bisect envs entirely.
///
/// Panics (fail-closed) on shape violations: src0.len() == n*k/256*136,
/// act_q8k.len() == m*k/256*292, dst.len() == m*n, m >= 8, k % 256 == 0.
#[expect(clippy::too_many_arguments)]
/// The IQ4_XS forced entry (the round-2 signature preserved for
/// kernel-verify's compare_gemm sides and the bisect wiring proofs).
pub fn mul_mat_q_tiled_forced(
    arm: TiledArm,
    src0: &[u8],
    act_q8k: &[u8],
    dst: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) {
    forced_nb8(arm, TiledFormat::Iq4Xs, src0, act_q8k, dst, m, n, k)
}

/// The per-format src0 window unpack at NB=8 (the four SUBBLK=32
/// formats share the TileSrc0<.., 8> tile type; each arm calls its
/// IQ-0 unpacker on the window's raw bytes).
fn unpack_win_nb8(
    w_win: &[u8],
    kblocks: usize,
    n_win: usize,
    fmt: TiledFormat,
    t0: &mut TileSrc0<TILE_ROWS, 1, 8>,
) {
    match fmt {
        TiledFormat::Iq2Xxs => {
            let wb: &[BlockIQ2XXS] = cast_blocks(w_win, std::mem::size_of::<BlockIQ2XXS>());
            super::unpack::unpack_iq2_xxs(wb, kblocks, n_win, t0);
        }
        TiledFormat::Iq3Xxs => {
            let wb: &[BlockIQ3XXS] = cast_blocks(w_win, std::mem::size_of::<BlockIQ3XXS>());
            super::unpack::unpack_iq3_xxs(wb, kblocks, n_win, t0);
        }
        TiledFormat::Iq3S => {
            let wb: &[BlockIQ3S] = cast_blocks(w_win, std::mem::size_of::<BlockIQ3S>());
            super::unpack::unpack_iq3_s(wb, kblocks, n_win, t0);
        }
        TiledFormat::Q4K => {
            let wb: &[BlockQ4K] = cast_blocks(w_win, std::mem::size_of::<BlockQ4K>());
            super::unpack::unpack_q4_k(wb, kblocks, n_win, t0);
        }
        TiledFormat::Q5K => {
            let wb: &[BlockQ5K] = cast_blocks(w_win, std::mem::size_of::<BlockQ5K>());
            super::unpack::unpack_q5_k(wb, kblocks, n_win, t0);
        }
        // IQ4_XS (the default/forced case): the round-2 SIMD selector.
        _ => unpack_iq4_xs_best(
            cast_blocks(w_win, std::mem::size_of::<BlockIQ4XS>()),
            kblocks,
            n_win,
            t0,
        ),
    }
}

/// The per-format src0 window unpack at NB=16 (the two SUBBLK=16
/// formats).
fn unpack_win_nb16(
    w_win: &[u8],
    kblocks: usize,
    n_win: usize,
    fmt: TiledFormat,
    t0: &mut TileSrc0<TILE_ROWS, 1, 16>,
) {
    match fmt {
        TiledFormat::Iq2S => {
            let wb: &[BlockIQ2S] = cast_blocks(w_win, std::mem::size_of::<BlockIQ2S>());
            super::unpack::unpack_iq2_s(wb, kblocks, n_win, t0);
        }
        TiledFormat::Q6K => {
            let wb: &[BlockQ6K] = cast_blocks(w_win, std::mem::size_of::<BlockQ6K>());
            super::unpack::unpack_q6_k(wb, kblocks, n_win, t0);
        }
        _ => {
            let wb: &[BlockIQ2XS] = cast_blocks(w_win, std::mem::size_of::<BlockIQ2XS>());
            super::unpack::unpack_iq2_xs(wb, kblocks, n_win, t0);
        }
    }
}

/// The NB-class forced cores. Two concrete fns (NOT one const-generic
/// core): the workspace thread_local and the unpack fn-pointer are
/// NB-typed, and a generic core's dead branch would not typecheck --
/// the named-fn pattern keeps each instantiation sound by construction.
/// The ~80-line macrotile body is shared via [`macrotile_range`].
macro_rules! forced_core {
    ($name:ident, $nb:expr, $ws:ident, $unpack_win:ident) => {
        #[allow(clippy::too_many_arguments)]
        pub fn $name(
            arm: TiledArm,
            fmt: TiledFormat,
            src0: &[u8],
            act_q8k: &[u8],
            dst: &mut [f32],
            m: usize,
            n: usize,
            k: usize,
        ) {
            assert!(m >= 8, "tiled driver is m>=8-gated (owner-pinned)");
            assert!(
                k >= 256 && k % 256 == 0,
                "tiled driver needs k % 256 == 0, got {k}"
            );
            let kblocks = k / 256;
            let bs = fmt.block_size();
            let w_row_bytes = kblocks * bs;
            let a_row_bytes = kblocks * std::mem::size_of::<BlockQ8K>();
            assert_eq!(src0.len(), n * w_row_bytes, "tiled: src0 size mismatch");
            assert_eq!(act_q8k.len(), m * a_row_bytes, "tiled: act size mismatch");
            assert_eq!(dst.len(), m * n, "tiled: dst size mismatch");

            let a_blocks: &[BlockQ8K] = cast_blocks(act_q8k, std::mem::size_of::<BlockQ8K>());
            debug_assert_eq!(a_blocks.len(), m * kblocks);

            let threads = crate::inference_pool::n_threads().max(1);
            let win_n = choose_win_n(n, m, threads);
            let wm_count = m.div_ceil(TILE_ROWS);
            let wn_count = n.div_ceil(win_n);
            let total = wn_count * wm_count;

            // SAFETY (the step-10 discipline): the three raw pointers below
            // feed par_run's closures, which the pool executes on multiple
            // workers and which cannot borrow src0/act/dst (par_run's
            // run_raw bypasses the Sync bound -- the same structural-unsafe
            // map as mul_mat_q's stock block). Soundness rests on (1) the
            // three asserts above: every block offset below is bounded by
            // (col0 + n_win)*kblocks <= n*kblocks (w), (row0 +
            // m_win)*kblocks <= m*kblocks (a), and every write index by
            // (row0+j)*n + col0+i < m*n (dst) -- the macrotile partition
            // derives them from idx < wn_count*wm_count; (2) par_run's
            // contract: [0, total) partitions into disjoint ranges, so each
            // macrotile -- and therefore each dst element -- is written by
            // exactly one worker; (3) the workspace: thread_local, one
            // worker thread = one slot, RefCell-exclusively borrowed while
            // the macrotiles run.
            let dst_ptr = dst.as_mut_ptr();
            let w_bytes_ptr = src0.as_ptr();
            let a_ptr = a_blocks.as_ptr();

            crate::inference_pool::par_run(total, move |start, end| {
                $ws.with_borrow_mut(|slot| {
                    let ws = slot.get_or_insert_with(|| Box::new(TiledWs::<$nb>::zeroed()));
                    macrotile_range::<$nb>(
                        ws.as_mut(),
                        arm,
                        fmt,
                        $unpack_win,
                        dst_ptr,
                        w_bytes_ptr,
                        a_ptr,
                        kblocks,
                        n,
                        m,
                        win_n,
                        wm_count,
                        start,
                        end,
                    );
                });
            });
        }
    };
}

forced_core!(forced_nb8, 8, TILED_WS_NB8, unpack_win_nb8);
forced_core!(forced_nb16, 16, TILED_WS_NB16, unpack_win_nb16);

/// One worker's macrotile range over the NB-generic workspace (the
/// shared body of the two forced cores).
#[allow(clippy::too_many_arguments)]
fn macrotile_range<const NB: usize>(
    ws: &mut TiledWs<NB>,
    arm: TiledArm,
    fmt: TiledFormat,
    unpack_win: fn(&[u8], usize, usize, TiledFormat, &mut TileSrc0<TILE_ROWS, 1, NB>),
    dst_ptr: *mut f32,
    w_bytes_ptr: *const u8,
    a_ptr: *const BlockQ8K,
    kblocks: usize,
    n: usize,
    m: usize,
    win_n: usize,
    wm_count: usize,
    start: usize,
    end: usize,
) {
    let bs = fmt.block_size();
    for idx in start..end {
        let (col0, n_win, row0, m_win) = macrotile_of(idx, wm_count, win_n, n, m);
        ws.acc.zero_window(n_win);

        for kblk in 0..kblocks {
            // SAFETY: per the entry asserts + macrotile partition (the
            // forced cores' step-10 block comment): base
            // (col0*kblocks+kblk)*bs, span window_span_blocks(n_win,
            // kblocks, 0)*bs bytes -- inside src0 by the src0.len()
            // assert.
            let w_win = unsafe {
                std::slice::from_raw_parts(
                    w_bytes_ptr.add((col0 * kblocks + kblk) * bs),
                    window_span_blocks(n_win, kblocks, 0) * bs,
                )
            };
            unpack_win(w_win, kblocks, n_win, fmt, &mut ws.t0);
            zero_pad_t0_tail_nb::<NB>(&mut ws.t0, n_win);

            // SAFETY: base row0*kblocks, span (m_win-1)*kblocks +
            // kblk+1 <= (row0+m_win)*kblocks <= m*kblocks.
            let a_win = unsafe {
                std::slice::from_raw_parts(
                    a_ptr.add(row0 * kblocks),
                    window_span_blocks(m_win, kblocks, kblk),
                )
            };
            unpack_src1_q8_k_contig(a_win, kblocks, kblk, m_win, &mut ws.t1);

            for j0 in (0..m_win).step_by(MICRO) {
                // The VNNI arm reads the INTERLEAVE layout: repack the
                // band JUST-IN-TIME (upstream tiled.cpp:1010) so the same
                // repacked bytes serve every weight-row window of the
                // band and stay L1-hot. Destructive in place, but the arm
                // is fixed per call -- the natural-layout arms never run
                // alongside it.
                // SAFETY: gated on tiled_vnni_supported() at the seam
                // (and forced-entry callers gate themselves); offsets
                // stay inside the band (the repack shard pins the
                // address chain).
                if matches!(arm, TiledArm::Avx512Vnni) {
                    // cfg-gated: the AVX-512 repack is x86-only; the arm
                    // selection below never yields Vnni on other arches
                    // (tiled_arch_ok is x86-gated), but this call must
                    // still COMPILE there (the aarch64 gap found by the
                    // r2 round; the fast-track merge fix, 2026-12-23e)
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        super::microtile_avx512::repack_src1_band_avx512(&mut ws.t1, j0)
                    }
                }
                for i0 in (0..n_win).step_by(MICRO) {
                    // K-quant formats route through the KQ kernels (the
                    // BIAS/HAS_MIN const-param arms); the IQ family keeps
                    // the round-2/3 generic arms. Every call site
                    // typechecks at both NB instantiations (the kernels
                    // accept NB in {8,16}); the runtime format dispatch
                    // guarantees the geometry (Q4K/Q5K only ever reach
                    // the NB=8 core, Q6K the NB=16 core).
                    match fmt {
                        TiledFormat::Q4K | TiledFormat::Q5K => {
                            // <32, true, 0>: raw codes, mins live
                            match arm {
                                TiledArm::ScalarTiled => {
                                    run_microtile_scalar_kq::<
                                        TILE_ROWS,
                                        TILE_ROWS,
                                        TILE_ROWS,
                                        NB,
                                        0,
                                        true,
                                    >(
                                        &ws.t0, &ws.t1, i0, j0, &mut ws.acc
                                    );
                                }
                                // the SIMD arms are x86-only fns: the arm
                                // selection never yields them on other
                                // arches, but the arms must compile there
                                // (the fast-track merge aarch64 fix)
                                #[cfg(target_arch = "x86_64")]
                                TiledArm::Avx2 => {
                                    run_avx2_kq::<NB, 0, true>(&ws.t0, &ws.t1, i0, j0, &mut ws.acc);
                                }
                                #[cfg(target_arch = "x86_64")]
                                TiledArm::Avx512Vnni => {
                                    run_vnni_kq::<NB, 0, true>(&ws.t0, &ws.t1, i0, j0, &mut ws.acc);
                                }
                                #[cfg(not(target_arch = "x86_64"))]
                                _ => unreachable!("the tiled arm selection is x86-only"),
                            }
                        }
                        TiledFormat::Q6K => {
                            // <16, false, 32>: the 6-bit field IS v+32
                            match arm {
                                TiledArm::ScalarTiled => {
                                    run_microtile_scalar_kq::<
                                        TILE_ROWS,
                                        TILE_ROWS,
                                        TILE_ROWS,
                                        NB,
                                        32,
                                        false,
                                    >(
                                        &ws.t0, &ws.t1, i0, j0, &mut ws.acc
                                    );
                                }
                                #[cfg(target_arch = "x86_64")]
                                TiledArm::Avx2 => {
                                    run_avx2_kq::<NB, 32, false>(
                                        &ws.t0,
                                        &ws.t1,
                                        i0,
                                        j0,
                                        &mut ws.acc,
                                    );
                                }
                                #[cfg(target_arch = "x86_64")]
                                TiledArm::Avx512Vnni => {
                                    run_vnni_kq::<NB, 32, false>(
                                        &ws.t0,
                                        &ws.t1,
                                        i0,
                                        j0,
                                        &mut ws.acc,
                                    );
                                }
                                #[cfg(not(target_arch = "x86_64"))]
                                _ => unreachable!("the tiled arm selection is x86-only"),
                            }
                        }
                        _ => match arm {
                            TiledArm::ScalarTiled => {
                                run_microtile_scalar::<TILE_ROWS, TILE_ROWS, TILE_ROWS, NB>(
                                    &ws.t0,
                                    &ws.t1,
                                    i0,
                                    j0,
                                    &mut ws.acc,
                                );
                            }
                            #[cfg(target_arch = "x86_64")]
                            TiledArm::Avx2 => {
                                run_avx2_nb::<NB>(&ws.t0, &ws.t1, i0, j0, &mut ws.acc);
                            }
                            #[cfg(target_arch = "x86_64")]
                            TiledArm::Avx512Vnni => {
                                run_vnni_nb::<NB>(&ws.t0, &ws.t1, i0, j0, &mut ws.acc);
                            }
                            #[cfg(not(target_arch = "x86_64"))]
                            _ => unreachable!("the tiled arm selection is x86-only"),
                        },
                    }
                }
            }
        }

        // writeback: dst[(row0+j)*n + col0+i] = acc[i][j] -- the inner i
        // loop is sequential in dst
        // SAFETY: (row0+j)*n + col0, len n_win, with row0+j+m_win <= m,
        // col0+n_win <= n: inside dst by the entry assert; disjoint
        // across (wn, wm) by par_run's partition.
        for j in 0..m_win {
            let dst_row = unsafe {
                std::slice::from_raw_parts_mut(dst_ptr.add((row0 + j) * n + col0), n_win)
            };
            for i in 0..n_win {
                dst_row[i] = ws.acc.v[i][j];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn run_avx2_nb<const NB: usize>(
    t0: &TileSrc0<TILE_ROWS, 1, NB>,
    t1: &TileSrc1<TILE_ROWS, 1>,
    i0: usize,
    j0: usize,
    acc: &mut TileAcc<TILE_ROWS>,
) {
    // SAFETY: tiled_arch_ok()/tiled_eligible() gated the entry on
    // runtime AVX2+FMA detection, and the forced entry asserts the
    // production window dims the kernel is written for.
    unsafe { super::microtile_avx2::run_microtile_avx2::<NB, TILE_ROWS>(t0, t1, i0, j0, acc) }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn run_vnni_nb<const NB: usize>(
    t0: &TileSrc0<TILE_ROWS, 1, NB>,
    t1: &TileSrc1<TILE_ROWS, 1>,
    i0: usize,
    j0: usize,
    acc: &mut TileAcc<TILE_ROWS>,
) {
    // SAFETY: tiled_vnni_enabled() gated the seam on runtime
    // avx512f+vl+dq+vnni detection (forced-entry callers gate
    // themselves); ws.t1 carries the repacked band at j0 (the driver
    // repacks just-in-time before this call).
    unsafe { super::microtile_avx512::run_microtile_vnni::<NB, TILE_ROWS>(t0, t1, i0, j0, acc) }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn run_avx2_kq<const NB: usize, const BIAS: i32, const HAS_MIN: bool>(
    t0: &TileSrc0<TILE_ROWS, 1, NB>,
    t1: &TileSrc1<TILE_ROWS, 1>,
    i0: usize,
    j0: usize,
    acc: &mut TileAcc<TILE_ROWS>,
) {
    // SAFETY: the same runtime gates as run_avx2_nb (the KQ kernel is a
    // const-param superset of the same body).
    unsafe {
        super::microtile_avx2::run_microtile_avx2_kq::<NB, TILE_ROWS, BIAS, HAS_MIN>(
            t0, t1, i0, j0, acc,
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn run_vnni_kq<const NB: usize, const BIAS: i32, const HAS_MIN: bool>(
    t0: &TileSrc0<TILE_ROWS, 1, NB>,
    t1: &TileSrc1<TILE_ROWS, 1>,
    i0: usize,
    j0: usize,
    acc: &mut TileAcc<TILE_ROWS>,
) {
    // SAFETY: the same runtime gates as run_vnni_nb; ws.t1 carries the
    // repacked band at j0 (the JIT repack is format-agnostic).
    unsafe {
        super::microtile_avx512::run_microtile_vnni_kq::<NB, TILE_ROWS, BIAS, HAS_MIN>(
            t0, t1, i0, j0, acc,
        )
    }
}
// non-x86 hosts: the AVX2 arm is unreachable in production (tiled_arch_ok()
// is false, so mul_mat_q_tiled falls through before ever selecting it) and
// the intrinsics do not exist off x86. Forcing the arm here is an API
// misuse -- fail loudly rather than silently running a different numerics
// class (the scalar fold).
#[cfg(not(target_arch = "x86_64"))]
#[inline]
fn run_avx2(
    _t0: &TileSrc0<TILE_ROWS, 1, NB_IQ4_XS>,
    _t1: &TileSrc1<TILE_ROWS, 1>,
    _i0: usize,
    _j0: usize,
    _acc: &mut TileAcc<TILE_ROWS>,
) {
    panic!("TiledArm::Avx2 forced on a non-x86_64 host (production never selects it)");
}

/// Zero the weight tile's ragged tail rows (upstream leaves them stale
/// and clips at the store; we zero so every microtile read is defined
/// zero state -- the same discipline as the src1 pad).
#[inline]
fn zero_pad_t0_tail_nb<const NB: usize>(t0: &mut TileSrc0<TILE_ROWS, 1, NB>, n_rows: usize) {
    for r in n_rows..TILE_ROWS {
        t0.q[r][0] = [0u8; TILE_K];
        t0.scales[r][0] = [0i32; NB];
        t0.d[0][r] = 0.0;
    }
}

// -- VerifiedEquivalent registry rows -------------------------------------------

/// Reference-side marker: the scalar-tiled driver (upstream's
/// `tiled_run_microtile_scalar` fold; the driver's own reference arm,
/// reachable in production via TEMPURA_NO_TILED_AVX2=1).
pub struct TiledScalarGemmIq4xs;

/// Optimized-side marker: the AVX2 sign-trick driver (the default arm).
pub struct TiledAvx2GemmIq4xs;

impl crate::VerifiedEquivalent<TiledScalarGemmIq4xs> for TiledAvx2GemmIq4xs {
    /// Reassociation band: identical EXACT-i32 slab content (the
    /// unbounded Verus flagship `iq4xs_slab_sums_equal_generic` +
    /// `iq4xs_group_dot_equal_generic` in
    /// verus-verified/ggml_tiled_unpack.rs prove the integer stage
    /// equal for ALL inputs); only the f32 epilogue folds differ
    /// (scalar: per-subblock d0*(scale*corr) f32 accumulation; avx2:
    /// one d0*cvt(exact i32) per slab + FMA). Measured band is printed
    /// by the compare_gemm arms; the gate sits two-plus orders above it
    /// (the wave-1 precedent for reassociation classes).
    fn max_relative_error() -> f64 {
        1e-4
    }

    fn proof_name() -> &'static str {
        "verus:ggml_tiled_unpack::iq4xs_group_dot_equal_generic + \
         verus:ggml_tiled_unpack::iq4xs_slab_sums_equal_generic (exact-i32 \
         slab equality for all inputs) + kernel-verify compare_gemm (the \
         measured reassociation band)"
    }

    fn verification_tier() -> tempura_kernel_api::VerificationTier {
        tempura_kernel_api::VerificationTier::Tested
    }
}

/// Optimized-side marker: the IQ-2b round-2 AVX512VNNI driver (the
/// default arm on avx512f+vl+dq+vnni hosts).
pub struct TiledAvx512VnniGemmIq4xs;

impl crate::VerifiedEquivalent<TiledAvx2GemmIq4xs> for TiledAvx512VnniGemmIq4xs {
    /// BIT-IDENTICAL to the AVX2 arm (the round-2 design's central
    /// finding): dpbusd computes the biased dot in exact i32 and the
    /// correction `raw - BIAS*bsums` recovers exactly the AVX2 arm's
    /// debiased corr (bsums by quantize_row_q8_k's construction, the
    /// IQ-0 identities), every partial far from i32 overflow so every
    /// accumulation order yields the SAME integer, and the f32
    /// epilogue is the same op sequence (one cvt per (i,j) per slab,
    /// x d0, FMA with d1) -- so the bound is 0.0 (the
    /// ScalarVecDotRegistry bit-exact-row pattern), pinned by
    /// microtile_avx512::tests::microtile_vnni_matches_avx2_bitexact +
    /// the driver-level child assertions (fishtank-hosted).
    fn max_relative_error() -> f64 {
        0.0
    }

    fn proof_name() -> &'static str {
        "test:microtile_avx512::tests::microtile_vnni_matches_avx2_bitexact + \
         test:driver::tiled_mm_bisect_child (the driver-level f_vnni == \
         f_avx2 bit-identity, counter-delta wiring) + \
         verus:ggml_tiled_unpack::dpbusd_bias_correction (the biased-dot \
         correction identity, all inputs)"
    }

    fn verification_tier() -> tempura_kernel_api::VerificationTier {
        tempura_kernel_api::VerificationTier::Tested
    }
}

// -- IQ-3: the grid family's arm markers -----------------------------------

/// Reference-side marker: the NB-generic scalar-tiled driver over the
/// grid family (iq2_xxs/xs/s, iq3_xxs/s -- one set for all five; the
/// arm kernels are shared, the per-format bands are pinned by the
/// kernels-side tests each row cites).
pub struct TiledScalarGemmGrid;

/// Optimized-side marker: the NB-generic AVX2 sign-trick arm (the
/// SUBBLK=16 packed-scales branch + the standing SUBBLK=32 body).
pub struct TiledAvx2GemmGrid;

impl crate::VerifiedEquivalent<TiledScalarGemmGrid> for TiledAvx2GemmGrid {
    /// Reassociation band (the IQ-1 avx2-vs-scalar class): identical
    /// EXACT-i32 slab content, only the f32 epilogue folds differ (the
    /// per-subblock scalar accumulation vs the one-cvt-per-slab SIMD
    /// fold). Measured by the kernels-side band tests at both grid
    /// geometries; the gate sits two-plus orders above the measured
    /// 6.4e-4 worst rel-to-stock class.
    fn max_relative_error() -> f64 {
        1e-4
    }

    fn proof_name() -> &'static str {
        "test:microtile_avx2::tests::microtile_avx2_grid_nb16_vs_scalar_band + \
         test:microtile_avx2::tests::microtile_avx2_grid_nb8_vs_scalar_band + \
         test:driver::tests::driver_grid_band_table (the seam vs the stock \
         per-element path, all five formats, three ragged shapes) + \
         verus:ggml_tiled_unpack::dpbusd_bias_correction (the exact-i32 \
         correction identity, all inputs)"
    }

    fn verification_tier() -> tempura_kernel_api::VerificationTier {
        tempura_kernel_api::VerificationTier::Tested
    }
}

/// Optimized-side marker: the NB-generic AVX512VNNI arm over the grid
/// family.
pub struct TiledAvx512VnniGemmGrid;

impl crate::VerifiedEquivalent<TiledAvx2GemmGrid> for TiledAvx512VnniGemmGrid {
    /// BIT-IDENTICAL to the AVX2 arm at both grid geometries (the
    /// round-2 claim extended: dpbusd's biased dot minus BIAS*bsums is
    /// exactly the sign-trick arm's debiased corr at SUBBLK=32 AND at
    /// SUBBLK=16, and the f32 epilogue is the same one-cvt-per-slab
    /// fold) -- 0.0, pinned by the fishtank-hosted grid bit-identity
    /// arm of microtile_avx512::tests::microtile_vnni_grid_vs_scalar_band.
    fn max_relative_error() -> f64 {
        0.0
    }

    fn proof_name() -> &'static str {
        "test:microtile_avx512::tests::microtile_vnni_grid_vs_scalar_band \
         (the vnni-vs-avx2 bit-identity arm at NB=16 and NB=8-grid, \
         fishtank-hosted) + test:driver::tests::tiled_grid_bisect_child \
         (the driver-level bit-identity + counter-delta wiring) + \
         verus:ggml_tiled_unpack::dpbusd_bias_correction"
    }

    fn verification_tier() -> tempura_kernel_api::VerificationTier {
        tempura_kernel_api::VerificationTier::Tested
    }
}

// -- IQ-3 close-out: per-format grid markers ---------------------------------
// One vnni-vs-avx2 VerifiedEquivalent pair PER FORMAT (the registry rows
// the kernel-verify grid comparators cite; the family-level Grid markers
// above stay for the shared band rows). 0.0 = the bit-identity (the
// round-2 claim at the format's own SUBBLK geometry), the
// ScalarVecDotRegistry pattern.
macro_rules! grid_format_markers {
    ($fmt:ident, $avx2:ident, $vnni:ident, $test:literal, $name:literal) => {
        pub struct $avx2;
        pub struct $vnni;
        impl crate::VerifiedEquivalent<$avx2> for $vnni {
            fn max_relative_error() -> f64 {
                0.0
            }
            fn proof_name() -> &'static str {
                concat!(
                    "test:kernel-verify::gemm_grid_",
                    $test,
                    "_comparators (the rel_tol 0.0 vnni-vs-avx2 arm at \
                     the ragged shape ladder) + \
                     test:driver::tests::driver_grid_band_table (",
                    $name,
                    " seam vs stock, the non-vacuity evidence) + \
                     verus:ggml_tiled_unpack::dpbusd_bias_correction"
                )
            }
            fn verification_tier() -> tempura_kernel_api::VerificationTier {
                tempura_kernel_api::VerificationTier::Tested
            }
        }
    };
}
grid_format_markers!(
    Iq2Xxs,
    TiledAvx2GemmIq2Xxs,
    TiledAvx512VnniGemmIq2Xxs,
    "iq2_xxs",
    "iq2_xxs"
);
grid_format_markers!(
    Iq2Xs,
    TiledAvx2GemmIq2Xs,
    TiledAvx512VnniGemmIq2Xs,
    "iq2_xs",
    "iq2_xs"
);
grid_format_markers!(
    Iq2S,
    TiledAvx2GemmIq2S,
    TiledAvx512VnniGemmIq2S,
    "iq2_s",
    "iq2_s"
);
grid_format_markers!(
    Iq3Xxs,
    TiledAvx2GemmIq3Xxs,
    TiledAvx512VnniGemmIq3Xxs,
    "iq3_xxs",
    "iq3_xxs"
);
grid_format_markers!(
    Iq3S,
    TiledAvx2GemmIq3S,
    TiledAvx512VnniGemmIq3S,
    "iq3_s",
    "iq3_s"
);

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::ggml::blocks::{BlockIQ4XS, BlockQ8K};
    use crate::ggml::helpers::f32_to_f16;
    use crate::ggml::mul_mat::{mul_mat_q, mul_mat_q_scalar, PreQuantizedQ8};
    use crate::ggml::GgmlType;
    use rand::{Rng, SeedableRng};

    fn make_weights(seed: u64, n: usize, k: usize) -> Vec<u8> {
        let kblocks = k / 256;
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let mut out = Vec::with_capacity(n * kblocks * 136);
        for _ in 0..n * kblocks {
            let blk = BlockIQ4XS {
                d: f32_to_f16(0.05 + rng.random::<f32>() * 0.5),
                scales_h: rng.random::<u16>(),
                scales_l: std::array::from_fn(|_| rng.random::<u8>()),
                qs: std::array::from_fn(|_| rng.random::<u8>()),
            };
            out.extend_from_slice(unsafe {
                std::slice::from_raw_parts(
                    &blk as *const BlockIQ4XS as *const u8,
                    std::mem::size_of::<BlockIQ4XS>(),
                )
            });
        }
        out
    }

    fn make_acts(seed: u64, len: usize) -> Vec<f32> {
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        (0..len).map(|_| rng.random::<f32>() * 2.0 - 1.0).collect()
    }

    fn band(dst_a: &[f32], dst_b: &[f32]) -> (f32, f32) {
        assert_eq!(dst_a.len(), dst_b.len());
        let mut max_abs = 0.0f32;
        let mut max_rel = 0.0f32;
        for i in 0..dst_a.len() {
            let d = (dst_a[i] - dst_b[i]).abs();
            max_abs = max_abs.max(d);
            let scale = dst_b[i].abs().max(1e-3);
            max_rel = max_rel.max(d / scale);
        }
        (max_abs, max_rel)
    }

    /// Cancellation-aware band grade (the q6k-mmq lesson: a naive
    /// rel-to-result gate false-positives on cancellative sums -- the
    /// fold arms agree to ulps OF THE TERMS, and dst elements where
    /// terms cancel are legitimately off by large relative-to-result
    /// factors): |got - ref| <= tol * sum|per-group terms| + eps.
    /// `absum` is the per-element sum of |(d*yd*ls)*gd| terms (the
    /// generic integer stage's magnitudes, computed by `fold_absum`).
    fn check_band(a: &[f32], b: &[f32], absum: &[f32], name: &str, tol: f32) -> (f32, f32) {
        assert_eq!(a.len(), b.len());
        let mut max_abs = 0.0f32;
        let mut max_ratio = 0.0f32;
        let mut worst = usize::MAX;
        for i in 0..a.len() {
            let d = (a[i] - b[i]).abs();
            let bound = tol * absum[i] + 1e-6;
            if d > bound {
                panic!(
                    "{name}: [{i}] |{:.3e}| exceeds {:.3e} * absum {:.3e} + 1e-6 ({a:?} vs {b:?})",
                    d, tol, absum[i]
                );
            }
            let ratio = d / absum[i].max(1e-6);
            if ratio > max_ratio {
                max_ratio = ratio;
                worst = i;
            }
            max_abs = max_abs.max(d);
        }
        eprintln!(
            "{name}: max_abs={max_abs:.3e} max_|diff|/absum={max_ratio:.3e} (worst idx {worst})"
        );
        (max_abs, max_ratio)
    }

    /// Per-element sum of |(d*yd*ls)*gd| over the generic integer stage:
    /// the term-magnitude denominator that makes the fold-class bands
    /// cancellation-honest (mirrors the extraction of
    /// ggml_vec_dot_iq4_xs_q8_k_generic exactly).
    fn fold_absum(w: &[u8], aq: &[u8], m: usize, n: usize, k: usize) -> Vec<f32> {
        use crate::ggml::helpers::f16_to_f32;
        use crate::ggml::iq_tables::KVALUES_IQ4NL;
        let kblocks = k / 256;
        let w_blocks: &[BlockIQ4XS] = cast_blocks(w, std::mem::size_of::<BlockIQ4XS>());
        let a_blocks: &[BlockQ8K] = cast_blocks(aq, std::mem::size_of::<BlockQ8K>());
        let mut out = vec![0.0f32; m * n];
        for row in 0..m {
            for col in 0..n {
                let mut absum = 0.0f32;
                for b in 0..kblocks {
                    let x = &w_blocks[col * kblocks + b];
                    let y = &a_blocks[row * kblocks + b];
                    let d4d8 = f16_to_f32(x.d) * y.d;
                    let mut h = x.scales_h;
                    for ib in (0..8usize).step_by(2) {
                        let l1 =
                            (((x.scales_l[ib / 2] & 0xF) | ((h << 4) as u8 & 0x30)) as i32) - 32;
                        let l2 =
                            (((x.scales_l[ib / 2] >> 4) | ((h << 2) as u8 & 0x30)) as i32) - 32;
                        h >>= 4;
                        for (g, ls) in [(ib, l1), (ib + 1, l2)] {
                            let mut gd = 0i32;
                            for j in 0..16 {
                                gd += y.qs[32 * g + j] as i32
                                    * KVALUES_IQ4NL[(x.qs[16 * g + j] & 0xF) as usize] as i32;
                                gd += y.qs[32 * g + 16 + j] as i32
                                    * KVALUES_IQ4NL[(x.qs[16 * g + j] >> 4) as usize] as i32;
                            }
                            absum += (d4d8 * ls as f32).abs() * gd.abs() as f32;
                        }
                    }
                }
                out[row * n + col] = absum;
            }
        }
        out
    }

    /// The band arms of the design's verification story, end to end through
    /// the DRIVER (not just the microtile): scalar-tiled vs per-element
    /// vec_dot (fold-shape), avx2 vs scalar-tiled (reassociation), and the
    /// determinism arm. Shapes include every ragged edge the driver owns:
    /// m = 8 (the gate edge), m = 24 (ragged j band), n = 48 (ragged i
    /// bands), k = 768 (multi-slab sweep).
    #[test]
    fn driver_band_table() {
        if !super::super::microtile_avx2::tiled_avx2_supported() {
            eprintln!("SKIP: host lacks AVX2+FMA");
            return;
        }
        for (m, n, k) in [
            (8usize, 48usize, 256usize),
            (24, 40, 512),
            (32, 64, 768),
            (256, 300, 256),
        ] {
            let w = make_weights(0xC0FFEE + m as u64, n, k);
            let acts = make_acts(0xBADF00D + k as u64, m * k);
            let preq = PreQuantizedQ8::from_f32(&acts, k, GgmlType::IQ4XS);

            let mut dst_stock = vec![0.0f32; m * n];
            mul_mat_q_scalar(GgmlType::IQ4XS, &w, &acts, &mut dst_stock, m, n, k);

            let mut dst_scalar = vec![0.0f32; m * n];
            mul_mat_q_tiled_forced(
                TiledArm::ScalarTiled,
                &w,
                &preq.data,
                &mut dst_scalar,
                m,
                n,
                k,
            );

            let mut dst_avx2 = vec![0.0f32; m * n];
            mul_mat_q_tiled_forced(TiledArm::Avx2, &w, &preq.data, &mut dst_avx2, m, n, k);

            // determinism arm: same forced arm twice = 0.0
            let mut dst_avx2_2 = vec![0.0f32; m * n];
            mul_mat_q_tiled_forced(TiledArm::Avx2, &w, &preq.data, &mut dst_avx2_2, m, n, k);
            for i in 0..m * n {
                assert_eq!(
                    dst_avx2[i].to_bits(),
                    dst_avx2_2[i].to_bits(),
                    "det @({m},{n},{k})[{i}]"
                );
            }

            let (sa, sr) = band(&dst_scalar, &dst_stock);
            let (xa, xr) = band(&dst_avx2, &dst_scalar);
            eprintln!("driver bands m={m} n={n} k={k} (rel-to-result, floor 1e-3): scalar-vs-vec_dot max_abs={sa:.3e} max_rel={sr:.3e} | avx2-vs-scalar max_abs={xa:.3e} max_rel={xr:.3e}");
            // the GATES are the cancellation-aware form (the terms'
            // ulps, not the result's): fold-shape and reassociation both
            let absum = fold_absum(&w, &preq.data, m, n, k);
            check_band(
                &dst_scalar,
                &dst_stock,
                &absum,
                "scalar-tiled vs vec_dot",
                1e-5,
            );
            check_band(&dst_avx2, &dst_scalar, &absum, "avx2 vs scalar-tiled", 1e-5);
            let _ = (sr, xr);
        }
    }

    /// The flat-index dst write math on the ragged shapes (a bounded mirror
    /// of the Kani harness): each of the FOUR corners/edges of every
    /// macrotile lands inside dst and matches the stock path band-wise --
    /// already covered by driver_band_table's full-matrix band; this test
    /// adds the m-edge elements explicitly being NONZERO (an off-by-one in
    /// the m_win/row0 clip would zero a row or clobber a neighbor, both of
    /// which blow the full-matrix band at these shapes).
    #[test]
    fn driver_ragged_edges_nonzero_and_bounded() {
        if !super::super::microtile_avx2::tiled_avx2_supported() {
            eprintln!("SKIP: host lacks AVX2+FMA");
            return;
        }
        let (m, n, k) = (9usize, 33usize, 512usize);
        let w = make_weights(0x5EED, n, k);
        let acts = make_acts(0xD00D, m * k);
        let preq = PreQuantizedQ8::from_f32(&acts, k, GgmlType::IQ4XS);
        let mut dst = vec![0.0f32; m * n];
        mul_mat_q_tiled_forced(TiledArm::Avx2, &w, &preq.data, &mut dst, m, n, k);
        let mut dst_stock = vec![0.0f32; m * n];
        mul_mat_q_scalar(GgmlType::IQ4XS, &w, &acts, &mut dst_stock, m, n, k);
        // the last row (m=9, ragged 16-band) and last col (n=33, ragged
        // band interior) must be live values within the fold band
        for (r, c) in [
            (0usize, 0usize),
            (m - 1, 0),
            (0, n - 1),
            (m - 1, n - 1),
            (8, 16),
            (16.min(m - 1), 32),
        ] {
            let got = dst[r * n + c];
            let want = dst_stock[r * n + c];
            assert!(
                (got - want).abs() <= 1e-4 * want.abs().max(1e-3),
                "edge ({r},{c}): {got} vs {want}"
            );
            assert!(
                got != 0.0 || want == 0.0,
                "edge ({r},{c}) unexpectedly zero"
            );
        }
    }

    // -- the C-tiled-probe dst consumers (the IQ-0 deferred item) -------------

    fn load_vec(name: &str) -> Option<Vec<u8>> {
        let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default();
        let ws = std::path::Path::new(&manifest)
            .parent()
            .unwrap_or(std::path::Path::new("."));
        let path = ws.join("tests-ggml").join(name);
        std::fs::read(&path).ok()
    }

    fn load_f32_vec(name: &str) -> Option<Vec<f32>> {
        let data = load_vec(name)?;
        Some(
            data.chunks(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        )
    }

    fn require_vec(name: &str) -> Option<Vec<u8>> {
        match load_vec(name) {
            Some(v) => Some(v),
            None if std::env::var("TEMPURA_CROSSVAL_STRICT")
                .map(|v| v != "0")
                .unwrap_or(false) =>
            {
                panic!("TEMPURA_CROSSVAL_STRICT: missing tests-ggml/{name}")
            }
            None => {
                eprintln!("SKIP: {name} not generated (run tests-ggml/run_crossval.sh)");
                None
            }
        }
    }

    /// THE dst-level Rust-vs-C comparison on the C-tiled probe (the item
    /// IQ-0 deferred to this round): our drivers over the EXACT q8_K wdata
    /// ggml consumed (the new acts_q8k dump) vs both C dsts. Arms:
    /// (a) our quantizer byte-equality vs the C wdata (the quantizer pin);
    /// (b) scalar-tiled vs C dst_off (fold-shape: our scalar fold vs
    ///     llama's stock vec_dot -- same exact integers, different epilogue);
    /// (c) avx2 vs C dst_on (both tiled: llama's own SIMD microtile fold vs
    ///     ours -- a two-sided reassociation band);
    /// (d) avx2 vs C dst_off (the full one-sided band; the IQ-0-measured
    ///     C-internal ON-vs-OFF pair is 4.578e-5 max_abs / 2.890e-5 max_rel,
    ///     so anything up to the same class x a small factor is expected).
    #[test]
    fn ggml_crossval_iq4xs_tiled_dst() {
        if !super::super::microtile_avx2::tiled_avx2_supported() {
            eprintln!("SKIP: host lacks AVX2+FMA");
            return;
        }
        const PROBE_N: usize = 64;
        const PROBE_M: usize = 16;
        const PROBE_K: usize = 256;

        let Some(w) = require_vec("iq4xs_tiled_weights.bin") else {
            return;
        };
        let Some(acts_f32) = load_f32_vec("iq4xs_tiled_activations.bin") else {
            return;
        };
        assert_eq!(acts_f32.len(), PROBE_M * PROBE_K);
        let Some(aq) = require_vec("iq4xs_tiled_acts_q8k.bin") else {
            return;
        };
        let Some(dst_on) = load_f32_vec("iq4xs_tiled_dst_on.bin") else {
            return;
        };
        let Some(dst_off) = load_f32_vec("iq4xs_tiled_dst_off.bin") else {
            return;
        };
        assert_eq!(aq.len(), PROBE_M * std::mem::size_of::<BlockQ8K>());

        // (a) quantizer pin: our quantize_row_q8_k == ggml's from_float
        // on the same f32 acts, byte for byte (d + qs + bsums)
        {
            let mut ours = vec![unsafe { std::mem::zeroed::<BlockQ8K>() }; PROBE_M];
            for r in 0..PROBE_M {
                crate::ggml::quantize::quantize_row_q8_k(
                    &acts_f32[r * PROBE_K..(r + 1) * PROBE_K],
                    &mut ours[r..r + 1],
                );
            }
            let ours_bytes = unsafe {
                std::slice::from_raw_parts(
                    ours.as_ptr() as *const u8,
                    PROBE_M * std::mem::size_of::<BlockQ8K>(),
                )
            };
            let mut eq = 0usize;
            let mut first_diff = None;
            for i in 0..aq.len() {
                if ours_bytes[i] == aq[i] {
                    eq += 1;
                } else if first_diff.is_none() {
                    first_diff = Some((i, ours_bytes[i], aq[i]));
                }
            }
            eprintln!("quantizer pin: {eq}/{} bytes equal vs ggml wdata", aq.len());
            assert_eq!(
                eq,
                aq.len(),
                "our quantize_row_q8_k differs from ggml's (first diff {first_diff:?}) \
                 -- the TILED-vs-C bands below would mix the quantizer class in"
            );
        }

        // (b)+(c)+(d): both forced arms over the C wdata
        let mut got_scalar = vec![0.0f32; PROBE_M * PROBE_N];
        mul_mat_q_tiled_forced(
            TiledArm::ScalarTiled,
            &w,
            &aq,
            &mut got_scalar,
            PROBE_M,
            PROBE_N,
            PROBE_K,
        );
        let mut got_avx2 = vec![0.0f32; PROBE_M * PROBE_N];
        mul_mat_q_tiled_forced(
            TiledArm::Avx2,
            &w,
            &aq,
            &mut got_avx2,
            PROBE_M,
            PROBE_N,
            PROBE_K,
        );

        for (name, ours, cdst) in [
            ("scalar-tiled vs C dst_off", &got_scalar, &dst_off),
            ("avx2 vs C dst_on", &got_avx2, &dst_on),
            ("avx2 vs C dst_off", &got_avx2, &dst_off),
        ] {
            let (a, r) = band(ours, cdst);
            eprintln!("{name}: max_abs={a:.3e} max_rel={r:.3e}");
            assert!(r <= 1e-4, "{name} band: {r:.3e}");
        }

        // and ours vs the vec_dot stock path over the SAME bytes: the
        // fold-shape band pair on real C data -- GATED cancellation-aware
        // (the C probe's mild sin-class activations make the plain
        // rel-to-result form pass too, but the class deserves the honest
        // form everywhere)
        let mut stock = vec![0.0f32; PROBE_M * PROBE_N];
        mul_mat_q_scalar(
            GgmlType::IQ4XS,
            &w,
            &acts_f32,
            &mut stock,
            PROBE_M,
            PROBE_N,
            PROBE_K,
        );
        let absum = fold_absum(&w, &aq, PROBE_M, PROBE_N, PROBE_K);
        check_band(
            &got_scalar,
            &stock,
            &absum,
            "scalar-tiled vs stock (C data)",
            1e-5,
        );
        check_band(&got_avx2, &stock, &absum, "avx2 vs stock (C data)", 1e-5);
    }

    // -- bisect wiring proofs (the family convention) --------------------------
    //
    // The eligibility + arm bisects read envs through OnceLocks, so the
    // reachability proof needs FRESH processes. The child below drives the
    // PRODUCTION seam (mul_mat_q) and asserts the exact value signature of
    // the arm the parent's env selected, computed env-independently by the
    // forced entries + the stock path:
    //   - TEMPURA_NO_TILED_MM=1     -> seam == mul_mat_q_scalar BIT-EXACT
    //   - TEMPURA_NO_TILED_AVX2=1   -> seam == forced ScalarTiled BIT-EXACT,
    //                                   != forced Avx2 (the classes differ)
    //   - default                   -> seam == forced Avx2 BIT-EXACT,
    //                                   != forced ScalarTiled, != stock

    fn bisect_input() -> (Vec<u8>, Vec<f32>, usize, usize, usize) {
        // fixed seed; the parent test verifies the three arms produce
        // pairwise-different signatures on this input before spawning
        let (m, n, k) = (16usize, 48usize, 512usize);
        (
            make_weights(0xB15EC0, n, k),
            make_acts(0xF00D, m * k),
            m,
            n,
            k,
        )
    }

    fn run_bisect_child(tag: &str) {
        if !super::super::microtile_avx2::tiled_avx2_supported() {
            eprintln!("SKIP {tag}: host lacks AVX2+FMA");
            return;
        }
        // The IQ decode leg (2026-12-10) put an AVX2 arm on the STOCK
        // per-row path (mul_mat::vec_dot_best's IQ4XS arm), so the
        // MM-bisected seam's bit-identity below needs the dot arm
        // bisected TOO -- set BEFORE any vec_dot_best call initializes
        // its OnceLock. The assertion's proof content is unchanged: with
        // both envs off/forced the seam must equal the scalar stock
        // bit-exactly, i.e. NO_TILED_MM really routes around the driver.
        // (The default-arm arm-bisect cases below never reach the
        // per-row path, so this is scoped to the MM-bisected child only.)
        std::env::set_var("TEMPURA_NO_AVX2_IQ4", "1");
        let (w, acts, m, n, k) = bisect_input();
        let preq = PreQuantizedQ8::from_f32(&acts, k, GgmlType::IQ4XS);

        let mm_bisected = std::env::var("TEMPURA_NO_TILED_MM")
            .map(|v| v != "0")
            .unwrap_or(false);
        let avx2_bisected = std::env::var("TEMPURA_NO_TILED_AVX2")
            .map(|v| v != "0")
            .unwrap_or(false);
        let vnni_bisected = std::env::var("TEMPURA_NO_TILED_AVX512")
            .map(|v| v != "0")
            .unwrap_or(false);
        let unpack_bisected = std::env::var("TEMPURA_NO_TILED_UNPACK_AVX2")
            .map(|v| v != "0")
            .unwrap_or(false);
        let vnni_host = super::super::microtile_avx512::tiled_vnni_supported();

        // the dispatch counters (the bit-exact-class wiring proof: the
        // vnni/unpack-simd arms are BIT/BYTE-IDENTICAL to their
        // fallbacks, so the COUNTER DELTA -- not a value difference --
        // proves which arm the seam engaged)
        let vnni_before = TILED_VNNI_DISPATCH_CALLS.load(std::sync::atomic::Ordering::Relaxed);
        let unpack_before = super::super::unpack::TILED_UNPACK_SIMD_CALLS
            .load(std::sync::atomic::Ordering::Relaxed);

        let mut seam = vec![0.0f32; m * n];
        mul_mat_q(GgmlType::IQ4XS, &w, &acts, &mut seam, m, n, k);

        let vnni_delta =
            TILED_VNNI_DISPATCH_CALLS.load(std::sync::atomic::Ordering::Relaxed) - vnni_before;
        let unpack_delta = super::super::unpack::TILED_UNPACK_SIMD_CALLS
            .load(std::sync::atomic::Ordering::Relaxed)
            - unpack_before;

        if mm_bisected {
            let mut stock = vec![0.0f32; m * n];
            mul_mat_q_scalar(GgmlType::IQ4XS, &w, &acts, &mut stock, m, n, k);
            for i in 0..m * n {
                assert_eq!(
                    seam[i].to_bits(),
                    stock[i].to_bits(),
                    "{tag}: MM-bisected seam must equal stock [{i}]"
                );
            }
            eprintln!("{tag}: seam == stock (MM off) -- the fall-through contract");
            return;
        }

        let mut f_scalar = vec![0.0f32; m * n];
        mul_mat_q_tiled_forced(
            TiledArm::ScalarTiled,
            &w,
            &preq.data,
            &mut f_scalar,
            m,
            n,
            k,
        );
        let mut f_avx2 = vec![0.0f32; m * n];
        mul_mat_q_tiled_forced(TiledArm::Avx2, &w, &preq.data, &mut f_avx2, m, n, k);

        if avx2_bisected {
            // the scalar-arm case: on vnni hosts the vnni bisect must be
            // set TOO (the selection checks vnni first)
            if vnni_host {
                assert!(
                    vnni_bisected,
                    "{tag}: the scalar-arm case needs NO_TILED_AVX512 too on vnni hosts"
                );
            }
            let mut arm_collisions = 0usize;
            for i in 0..m * n {
                assert_eq!(
                    seam[i].to_bits(),
                    f_scalar[i].to_bits(),
                    "{tag}: AVX2-bisected seam must equal scalar-tiled [{i}]"
                );
                if seam[i].to_bits() == f_avx2[i].to_bits() {
                    arm_collisions += 1;
                }
            }
            // the arms agree bit-exactly on MANY elements (near-cancelling
            // folds round identically); the signature requires they differ
            // SOMEWHERE -- the value discriminator of the bisect
            assert!(
                arm_collisions < m * n,
                "{tag}: scalar-tiled == avx2 everywhere (discriminator input degraded)"
            );
            assert_eq!(
                vnni_delta, 0,
                "{tag}: the vnni arm must not engage when bisected"
            );
            eprintln!(
                "{tag}: seam == scalar-tiled (AVX2 off); arms differ at {}/{}",
                m * n - arm_collisions,
                m * n
            );
        } else {
            // default / vnni-bisected / unpack-bisected: all produce the
            // SAME bits (the bit-identity claim -- vnni == avx2, and the
            // simd unpack is byte-identical); the counters discriminate
            let mut arm_collisions = 0usize;
            for i in 0..m * n {
                assert_eq!(
                    seam[i].to_bits(),
                    f_avx2[i].to_bits(),
                    "{tag}: default seam must equal avx2-tiled [{i}]"
                );
                if seam[i].to_bits() == f_scalar[i].to_bits() {
                    arm_collisions += 1;
                }
            }
            assert!(
                arm_collisions < m * n,
                "{tag}: scalar-tiled == avx2 everywhere (discriminator input degraded)"
            );
            // engaged-vs-not, not the exact count (the 2026-12-23a fishtank
            // lesson: the vnni counter ticks per band dispatch -- 2 per
            // 16x16 microtile on vnni hosts; the exact-count pin was the
            // laptop AVX2-only class)
            if vnni_host && !vnni_bisected {
                assert!(
                    vnni_delta > 0,
                    "{tag}: the vnni arm must engage by default (delta {vnni_delta})"
                );
            } else {
                assert_eq!(
                    vnni_delta, 0,
                    "{tag}: the vnni arm must not engage when bisected/off-host"
                );
            }
            // the unpack counter ticks per (macrotile, kblk) -- the
            // discriminator is engaged-vs-not, not the exact count
            if unpack_bisected {
                assert_eq!(
                    unpack_delta, 0,
                    "{tag}: the simd unpack must not engage when bisected"
                );
            } else {
                assert!(
                    unpack_delta > 0,
                    "{tag}: the simd unpack must engage by default on avx2 hosts"
                );
            }
            // on vnni hosts the default arm is vnni: pin the
            // driver-level bit-identity + the engagement
            if vnni_host && !vnni_bisected {
                let mut f_vnni = vec![0.0f32; m * n];
                mul_mat_q_tiled_forced(TiledArm::Avx512Vnni, &w, &preq.data, &mut f_vnni, m, n, k);
                for i in 0..m * n {
                    assert_eq!(
                        seam[i].to_bits(),
                        f_vnni[i].to_bits(),
                        "{tag}: default seam must equal vnni-tiled [{i}]"
                    );
                    assert_eq!(
                        f_vnni[i].to_bits(),
                        f_avx2[i].to_bits(),
                        "{tag}: the bit-identity claim broken at [{i}]"
                    );
                }
            }
            // the stock path never engages when the driver runs: the seam
            // must NOT be bit-equal to stock SOMEWHERE (the fold classes
            // differ)
            let mut stock = vec![0.0f32; m * n];
            mul_mat_q_scalar(GgmlType::IQ4XS, &w, &acts, &mut stock, m, n, k);
            let mut stock_hits = 0usize;
            for i in 0..m * n {
                if seam[i].to_bits() == stock[i].to_bits() {
                    stock_hits += 1;
                }
            }
            assert!(
                stock_hits < m * n,
                "{tag}: seam == stock everywhere (tiled path did not engage)"
            );
            eprintln!("{tag}: seam == avx2-tiled (default); {stock_hits}/{} elements coincide with stock bit-exactly", m * n);
        }
    }

    #[test]
    fn tiled_mm_bisect_child() {
        run_bisect_child("tiled-bisect-child");
    }

    /// The NB=16 grid bisect child (IQ-3): the same five-case env matrix
    /// on an IQ2_XS input -- the wiring proof at the SUBBLK=16 class.
    /// The unpack-simd counter does not apply (only IQ4_XS has the SIMD
    /// unpacker; the grids run the scalar IQ-0 unpackers).
    fn run_grid_bisect_child(tag: &str) {
        if !super::super::microtile_avx2::tiled_avx2_supported() {
            eprintln!("SKIP {tag}: host lacks AVX2+FMA");
            return;
        }
        let (m, n, k) = (16usize, 48usize, 512usize);
        let kblocks = k / 256;
        let mut rng = rand::rngs::StdRng::seed_from_u64(0x6210);
        let w: Vec<u8> = (0..n * kblocks)
            .map(|_| {
                let blk = BlockIQ2XS {
                    d: f32_to_f16(0.05 + rng.random::<f32>() * 0.5),
                    qs: std::array::from_fn(|_| rng.random::<u16>()),
                    scales: std::array::from_fn(|_| rng.random::<u8>()),
                };
                unsafe {
                    std::slice::from_raw_parts(
                        &blk as *const BlockIQ2XS as *const u8,
                        std::mem::size_of::<BlockIQ2XS>(),
                    )
                    .to_vec()
                }
            })
            .flatten()
            .collect();
        let acts = make_acts(0x6211, m * k);
        let preq = PreQuantizedQ8::from_f32(&acts, k, GgmlType::IQ2XS);

        let mm_bisected = std::env::var("TEMPURA_NO_TILED_MM")
            .map(|v| v != "0")
            .unwrap_or(false);
        let avx2_bisected = std::env::var("TEMPURA_NO_TILED_AVX2")
            .map(|v| v != "0")
            .unwrap_or(false);
        let vnni_bisected = std::env::var("TEMPURA_NO_TILED_AVX512")
            .map(|v| v != "0")
            .unwrap_or(false);
        let vnni_host = super::super::microtile_avx512::tiled_vnni_supported();

        let vnni_before = TILED_VNNI_DISPATCH_CALLS.load(std::sync::atomic::Ordering::Relaxed);
        let mut seam = vec![0.0f32; m * n];
        mul_mat_q(GgmlType::IQ2XS, &w, &acts, &mut seam, m, n, k);
        let vnni_delta =
            TILED_VNNI_DISPATCH_CALLS.load(std::sync::atomic::Ordering::Relaxed) - vnni_before;

        if mm_bisected {
            let mut stock = vec![0.0f32; m * n];
            mul_mat_q_scalar(GgmlType::IQ2XS, &w, &acts, &mut stock, m, n, k);
            for i in 0..m * n {
                assert_eq!(
                    seam[i].to_bits(),
                    stock[i].to_bits(),
                    "{tag}: MM-bisected seam must equal stock [{i}]"
                );
            }
            eprintln!("{tag}: seam == stock (MM off) -- the fall-through contract");
            return;
        }

        let mut f_scalar = vec![0.0f32; m * n];
        forced_nb16(
            TiledArm::ScalarTiled,
            TiledFormat::Iq2Xs,
            &w,
            &preq.data,
            &mut f_scalar,
            m,
            n,
            k,
        );
        let mut f_avx2 = vec![0.0f32; m * n];
        forced_nb16(
            TiledArm::Avx2,
            TiledFormat::Iq2Xs,
            &w,
            &preq.data,
            &mut f_avx2,
            m,
            n,
            k,
        );

        if avx2_bisected {
            if vnni_host {
                assert!(
                    vnni_bisected,
                    "{tag}: the scalar-arm case needs NO_TILED_AVX512 too on vnni hosts"
                );
            }
            let mut collisions = 0usize;
            for i in 0..m * n {
                assert_eq!(
                    seam[i].to_bits(),
                    f_scalar[i].to_bits(),
                    "{tag}: scalar-bisected seam must equal scalar-tiled [{i}]"
                );
                if seam[i].to_bits() == f_avx2[i].to_bits() {
                    collisions += 1;
                }
            }
            assert!(
                collisions < m * n,
                "{tag}: scalar == avx2 everywhere (discriminator degraded)"
            );
            assert_eq!(
                vnni_delta, 0,
                "{tag}: the vnni arm must not engage when bisected"
            );
            eprintln!(
                "{tag}: seam == scalar-tiled (AVX2 off); arms differ at {}/{}",
                m * n - collisions,
                m * n
            );
        } else {
            let mut collisions = 0usize;
            for i in 0..m * n {
                assert_eq!(
                    seam[i].to_bits(),
                    f_avx2[i].to_bits(),
                    "{tag}: default seam must equal avx2-tiled [{i}]"
                );
                if seam[i].to_bits() == f_scalar[i].to_bits() {
                    collisions += 1;
                }
            }
            assert!(
                collisions < m * n,
                "{tag}: scalar == avx2 everywhere (discriminator degraded)"
            );
            // the vnni counter ticks per band dispatch -- a 16x16 microtile
            // is TWO 8x16 band calls on vnni hosts (observed delta 2 on the
            // Zen 5 host; the laptop's AVX2-only class never engages it and
            // the original exact-count pin was written from that class --
            // the 2026-12-23a fishtank battery caught it). Engaged-vs-not
            // is the wiring proof's non-vacuity, not the exact count.
            if vnni_host && !vnni_bisected {
                assert!(
                    vnni_delta > 0,
                    "{tag}: the vnni arm must engage by default (delta {vnni_delta})"
                );
            } else {
                assert_eq!(
                    vnni_delta, 0,
                    "{tag}: the vnni arm must not engage when bisected/off-host"
                );
            }
            if vnni_host && !vnni_bisected {
                let mut f_vnni = vec![0.0f32; m * n];
                forced_nb16(
                    TiledArm::Avx512Vnni,
                    TiledFormat::Iq2Xs,
                    &w,
                    &preq.data,
                    &mut f_vnni,
                    m,
                    n,
                    k,
                );
                for i in 0..m * n {
                    assert_eq!(
                        seam[i].to_bits(),
                        f_vnni[i].to_bits(),
                        "{tag}: default seam must equal vnni-tiled [{i}]"
                    );
                    assert_eq!(
                        f_vnni[i].to_bits(),
                        f_avx2[i].to_bits(),
                        "{tag}: the bit-identity claim broken at [{i}]"
                    );
                }
            }
            eprintln!("{tag}: seam == avx2-tiled (default)");
        }
    }

    #[test]
    fn tiled_grid_bisect_child() {
        run_grid_bisect_child("tiled-grid-bisect-child");
    }

    /// The fresh-process spawner for the grid bisect child (the
    /// tiled_mm_bisect_reaches_arms pattern on the NB=16 class): the
    /// OnceLock bisects are env-read at child init, so the wiring proof
    /// needs one process per env combination.
    #[test]
    fn tiled_grid_bisect_reaches_arms() {
        if !super::super::microtile_avx2::tiled_avx2_supported() {
            eprintln!("SKIP: host lacks AVX2+FMA -- bisect pair cannot run");
            return;
        }
        let exe = std::env::current_exe().expect("test binary path");
        let child_name = "ggml::tiled::driver::tests::tiled_grid_bisect_child";
        for (mm, scalar_arms, vnni_off, tag) in [
            (false, false, false, "default"),
            (false, false, true, "vnni-bisected"),
            (false, true, true, "scalar-bisected"),
            (true, false, false, "mm-bisected"),
        ] {
            let mut cmd = std::process::Command::new(&exe);
            cmd.args(["--exact", child_name, "--nocapture", "--test-threads=1"]);
            if mm {
                cmd.env("TEMPURA_NO_TILED_MM", "1");
            } else {
                cmd.env_remove("TEMPURA_NO_TILED_MM");
            }
            if scalar_arms {
                cmd.env("TEMPURA_NO_TILED_AVX2", "1");
            } else {
                cmd.env_remove("TEMPURA_NO_TILED_AVX2");
            }
            if vnni_off {
                cmd.env("TEMPURA_NO_TILED_AVX512", "1");
            } else {
                cmd.env_remove("TEMPURA_NO_TILED_AVX512");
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

    /// The grid driver's value admission: every landed grid format
    /// through the SEAM (default arm) vs the stock per-element path at
    /// the fold-shape band, at ragged shapes (the driver_band_table
    /// pattern, one format per NB class + the remaining three).
    #[test]
    fn driver_grid_band_table() {
        use crate::ggml::blocks::{BlockIQ2S, BlockIQ2XXS, BlockIQ3S, BlockIQ3XXS};
        if !super::super::microtile_avx2::tiled_avx2_supported() {
            eprintln!("SKIP: host lacks AVX2+FMA");
            return;
        }
        let shapes = [(8usize, 48usize, 256usize), (24, 40, 512), (32, 64, 768)];

        // Byte-level block builder, uniform across the five grid layouts
        // (d: u16 is the FIRST field of every landed grid block; random
        // payload bytes are all-tables-valid per the IQ-0 no-panic
        // harnesses; the controlled d keeps the outputs finite).
        macro_rules! grid_weights {
            ($ty:ty, $seed:expr, $n_blocks:expr) => {{
                let mut rng = rand::rngs::StdRng::seed_from_u64($seed);
                let mut w: Vec<u8> = Vec::with_capacity($n_blocks * std::mem::size_of::<$ty>());
                for _ in 0..$n_blocks {
                    let mut blk: $ty = unsafe { std::mem::zeroed() };
                    let d_bits = f32_to_f16(0.05 + rng.random::<f32>() * 0.5);
                    // SAFETY: d is the first field (blocks.rs's
                    // assert_block_size! pins the layouts); the payload
                    // bytes [2..size) are random
                    unsafe {
                        let p = &mut blk as *mut $ty as *mut u8;
                        std::ptr::write_unaligned(p as *mut u16, d_bits);
                        for b in 2..std::mem::size_of::<$ty>() {
                            *p.add(b) = rng.random::<u8>();
                        }
                    }
                    w.extend_from_slice(unsafe {
                        std::slice::from_raw_parts(
                            &blk as *const $ty as *const u8,
                            std::mem::size_of::<$ty>(),
                        )
                    });
                }
                w
            }};
        }
        macro_rules! grid_arm {
            ($ty:ty, $ggml:ident, $seed:expr, $name:expr) => {
                for &(m, n, k) in &shapes {
                    let kblocks = k / 256;
                    let w = grid_weights!($ty, $seed + m as u64, n * kblocks);
                    let acts = make_acts($seed + k as u64, m * k);
                    let mut seam = vec![0.0f32; m * n];
                    mul_mat_q(GgmlType::$ggml, &w, &acts, &mut seam, m, n, k);
                    let mut stock = vec![0.0f32; m * n];
                    mul_mat_q_scalar(GgmlType::$ggml, &w, &acts, &mut stock, m, n, k);
                    let (max_abs, max_rel) = band(&seam, &stock);
                    eprintln!(
                        "grid band {}: m={m} n={n} k={k} max_abs={max_abs:.3e} max_rel={max_rel:.3e}",
                        $name
                    );
                    assert!(
                        max_rel <= 1e-3,
                        "{}: fold-shape band exceeded at ({m},{n},{k}): {max_rel:.3e}",
                        $name
                    );
                    assert!(!seam.iter().all(|&v| v == 0.0), "{}: all-zero seam", $name);
                }
            };
        }
        grid_arm!(BlockIQ2XS, IQ2XS, 0x6300, "iq2_xs");
        grid_arm!(BlockIQ2S, IQ2S, 0x6310, "iq2_s");
        grid_arm!(BlockIQ2XXS, IQ2XXS, 0x6320, "iq2_xxs");
        grid_arm!(BlockIQ3XXS, IQ3XXS, 0x6330, "iq3_xxs");
        grid_arm!(BlockIQ3S, IQ3S, 0x6340, "iq3_s");
        // IQ-3b: the K-quants (the dmin-bearing class -- the band table's
        // first min-chain rows; the tile-vs-stock fold-shape comparison
        // exercises the FULL min chain on random payloads)
        grid_arm!(BlockQ4K, Q4K, 0x6400, "q4_k");
        grid_arm!(BlockQ5K, Q5K, 0x6410, "q5_k");
        grid_arm!(BlockQ6K, Q6K, 0x6420, "q6_k");
    }

    #[test]
    fn tiled_mm_bisect_reaches_arms() {
        if !super::super::microtile_avx2::tiled_avx2_supported() {
            eprintln!("SKIP: host lacks AVX2+FMA -- bisect pair cannot run");
            return;
        }
        // the discriminator input must give the three arms pairwise
        // distinct signatures, else the children's inequality asserts are
        // vacuous -- checked here, in-parent, once
        let (w, acts, m, n, k) = bisect_input();
        let preq = PreQuantizedQ8::from_f32(&acts, k, GgmlType::IQ4XS);
        let mut stock = vec![0.0f32; m * n];
        mul_mat_q_scalar(GgmlType::IQ4XS, &w, &acts, &mut stock, m, n, k);
        let mut f_scalar = vec![0.0f32; m * n];
        mul_mat_q_tiled_forced(
            TiledArm::ScalarTiled,
            &w,
            &preq.data,
            &mut f_scalar,
            m,
            n,
            k,
        );
        let mut f_avx2 = vec![0.0f32; m * n];
        mul_mat_q_tiled_forced(TiledArm::Avx2, &w, &preq.data, &mut f_avx2, m, n, k);
        let distinct = |a: &[f32], b: &[f32], ta: &str, tb: &str| {
            let n_diff = (0..m * n)
                .filter(|&i| a[i].to_bits() != b[i].to_bits())
                .count();
            assert!(
                n_diff > 0,
                "{ta} vs {tb}: no differing signature (bisect discriminator vacuous)"
            );
            eprintln!(
                "bisect discriminator: {ta} vs {tb} differ at {n_diff}/{} elements",
                m * n
            );
        };
        distinct(&stock, &f_scalar, "stock", "scalar-tiled");
        distinct(&stock, &f_avx2, "stock", "avx2-tiled");
        distinct(&f_scalar, &f_avx2, "scalar-tiled", "avx2-tiled");

        // the round-2 bit-identity at the DRIVER level (host-gated --
        // fishtank): the forced vnni arm's full dst == the forced avx2
        // arm's, bit for bit, through the repack + band structure
        if super::super::microtile_avx512::tiled_vnni_supported() {
            let mut f_vnni = vec![0.0f32; m * n];
            mul_mat_q_tiled_forced(TiledArm::Avx512Vnni, &w, &preq.data, &mut f_vnni, m, n, k);
            for i in 0..m * n {
                assert_eq!(
                    f_vnni[i].to_bits(),
                    f_avx2[i].to_bits(),
                    "the bit-identity claim broken at [{i}] (driver level)"
                );
            }
            eprintln!("driver-level bit-identity: vnni == avx2 at {m}x{n}x{k}");
        }

        let exe = std::env::current_exe().expect("test binary path");
        let child_name = "ggml::tiled::driver::tests::tiled_mm_bisect_child";
        // (mm, scalar-arms, vnni, unpack-simd, tag): the scalar-arm case
        // sets BOTH arm bisects on vnni hosts (the selection checks
        // vnni first); the vnni-bisected and unpack-bisected cases are
        // the new round-2 bit-exact-class rows (bits unchanged, the
        // counters discriminate -- the child asserts the deltas).
        for (mm, scalar_arms, vnni_off, unpack_off, tag) in [
            (false, false, false, false, "default"),
            (false, false, true, false, "vnni-bisected"),
            (false, true, true, false, "scalar-bisected"),
            (false, false, false, true, "unpack-bisected"),
            (true, false, false, false, "mm-bisected"),
        ] {
            let mut cmd = std::process::Command::new(&exe);
            cmd.args(["--exact", child_name, "--nocapture", "--test-threads=1"]);
            if mm {
                cmd.env("TEMPURA_NO_TILED_MM", "1");
            } else {
                cmd.env_remove("TEMPURA_NO_TILED_MM");
            }
            if scalar_arms {
                cmd.env("TEMPURA_NO_TILED_AVX2", "1");
            } else {
                cmd.env_remove("TEMPURA_NO_TILED_AVX2");
            }
            if vnni_off {
                cmd.env("TEMPURA_NO_TILED_AVX512", "1");
            } else {
                cmd.env_remove("TEMPURA_NO_TILED_AVX512");
            }
            if unpack_off {
                cmd.env("TEMPURA_NO_TILED_UNPACK_AVX2", "1");
            } else {
                cmd.env_remove("TEMPURA_NO_TILED_UNPACK_AVX2");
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

/// Fixed-dim Kani SHARDS for the driver's index math (the 2026-12-10l
/// harness-shard contract: one component per harness). Staged here for
/// the fishtank windows (Kani runs on FISHTANK ONLY).
///
/// Division of labor (recorded in the design): the VALUE identities are
/// unbounded Verus (ggml_tiled_unpack.rs) + forall-random-blocks
/// proptests; these harnesses carry the PANIC/INDEX safety of the
/// window decomposition and the scalar microtile on the production
/// layouts. SHARD PROVENANCE: `driver_macrotile_partition_bounds`,
/// `driver_span_blocks_window_bounds` and
/// `driver_dst_write_range_safety` are the 2026-12-10l split of the
/// IQ-1 monolith `driver_window_and_span_index_safety` (one harness
/// over three components); each shard now GENERALIZES its component
/// (symbolic shapes where the monolith pinned one concrete shape).
#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// Component: `macrotile_of` (the (wn, wm) window decomposition).
    /// For ALL shapes the driver admits and every symbolic macrotile
    /// idx, the derived window is nonempty and stays inside the matrix
    /// (the partition law the write-disjointness argument rests on).
    #[kani::proof]
    fn driver_macrotile_partition_bounds() {
        let n: usize = kani::any();
        let m: usize = kani::any();
        let threads: usize = kani::any();
        kani::assume(1 <= n && n <= 4096);
        kani::assume(8 <= m && m <= 2048);
        kani::assume(1 <= threads && threads <= 128);
        let win_n = choose_win_n(n, m, threads);
        let wm_count = m.div_ceil(TILE_ROWS);
        let wn_count = n.div_ceil(win_n);
        let total = wn_count * wm_count;
        let idx: usize = kani::any();
        kani::assume(idx < total);
        let (col0, n_win, row0, m_win) = macrotile_of(idx, wm_count, win_n, n, m);
        assert!(n_win >= 1 && n_win <= win_n);
        assert!(m_win >= 1 && m_win <= TILE_ROWS);
        assert!(col0 + n_win <= n, "window must stay inside the weight rows");
        assert!(row0 + m_win <= m, "window must stay inside the act rows");
    }

    /// Component: `window_span_blocks` (the unpack window slice spans).
    /// For ALL production spans (rows <= TILE_ROWS, kblocks <= 64,
    /// kblk < kblocks): the span covers the last row's kblk+1 blocks and
    /// the dense-window containment `span <= rows*kblocks` holds -- the
    /// conservative bound the driver's SAFETY argument leans on.
    #[kani::proof]
    fn driver_span_blocks_window_bounds() {
        let rows: usize = kani::any();
        let kblocks: usize = kani::any();
        let kblk: usize = kani::any();
        kani::assume(1 <= rows && rows <= 256);
        kani::assume(1 <= kblocks && kblocks <= 64);
        kani::assume(kblk < kblocks);
        let span = window_span_blocks(rows, kblocks, kblk);
        assert!(span >= kblk + 1, "span covers the slab block");
        assert!(span <= rows * kblocks, "dense-window containment");
    }

    /// Component: the dst writeback range (the store math inside
    /// `mul_mat_q_tiled_forced`'s par_run closure). For ALL macrotile
    /// windows inside the admitted matrices, the first and last written
    /// dst elements are in bounds. PROBE-COST RESHAPE (recorded): the
    /// first form (fully symbolic m,n <= 4096) timed out at the 240 s
    /// probe — the (row+m_win-1)*n assert bit-blasts symbolic x symbolic
    /// 13-bit multipliers and CBMC burned >2:50 on ONE check's formula
    /// (single core, quiet of foreign starvation). The reshaped form
    /// keeps every multiplier CONSTANT on one side (the production form:
    /// n is a per-call constant): (a) a fully symbolic window over
    /// matrices capped at 128 (the scale-invariant algebra with small
    /// multipliers) and (b) the production n=4096 scale concretely with
    /// a symbolic window (constant multiply = shift/adds, cheap). The
    /// all-shapes unbounded generalization is the Verus lane (pure
    /// integer).
    #[kani::proof]
    fn driver_dst_write_range_safety() {
        // (a) small-cap symbolic shapes: the full law under capacity 128.
        // Atomic range assumes FIRST: a relational assume like
        // `row0 + m_win <= m` itself computes the sum, which panics on
        // unconstrained atoms before the relation can exclude them (the
        // first-run "attempt to add with overflow" at these very lines,
        // found by the reprobe).
        let m: usize = kani::any();
        let n: usize = kani::any();
        let row0: usize = kani::any();
        let m_win: usize = kani::any();
        let col0: usize = kani::any();
        let n_win: usize = kani::any();
        kani::assume(row0 <= 128);
        kani::assume(col0 <= 128);
        kani::assume(m_win <= 128);
        kani::assume(n_win <= 128);
        kani::assume(1 <= m && m <= 128);
        kani::assume(1 <= n && n <= 128);
        kani::assume(m_win >= 1 && n_win >= 1);
        kani::assume(row0 + m_win <= m);
        kani::assume(col0 + n_win <= n);
        let dst_first = row0 * n + col0;
        let dst_last = (row0 + m_win - 1) * n + col0 + n_win - 1;
        assert!(dst_first < m * n, "dst write start in bounds");
        assert!(dst_last < m * n, "dst write end in bounds");

        // (b) the production n=4096 scale: constant n, symbolic window
        const N2: usize = 4096;
        let m2: usize = kani::any();
        let row0b: usize = kani::any();
        let m_winb: usize = kani::any();
        kani::assume(row0b <= 2048);
        kani::assume(8 <= m2 && m2 <= 2048);
        kani::assume(m_winb >= 1 && m_winb <= TILE_ROWS);
        kani::assume(row0b + m_winb <= m2);
        let col0b: usize = kani::any();
        let n_winb: usize = kani::any();
        kani::assume(col0b <= N2);
        kani::assume(n_winb >= 1 && n_winb <= 256);
        kani::assume(col0b + n_winb <= N2);
        let dst_first_b = row0b * N2 + col0b;
        let dst_last_b = (row0b + m_winb - 1) * N2 + col0b + n_winb - 1;
        assert!(dst_first_b < m2 * N2);
        assert!(dst_last_b < m2 * N2);
    }

    /// choose_win_n over the shape space the driver admits: the result is
    /// always a multiple of 16 between 64 and 256, and the tile grid it
    /// yields covers n exactly (no window runs past the matrix).
    #[kani::proof]
    fn driver_choose_win_n_shapes() {
        let n: usize = kani::any();
        let m: usize = kani::any();
        let threads: usize = kani::any();
        kani::assume(n >= 1 && n <= 4096);
        kani::assume(threads >= 1 && threads <= 128);
        // m is only used through its window count; keep it bounded
        kani::assume(8 <= m && m <= 2048);
        let win_n = choose_win_n(n, m, threads);
        assert!(win_n >= 64 && win_n <= 256);
        assert!(win_n % 16 == 0);
        let wn_count = n.div_ceil(win_n);
        assert!(wn_count * win_n >= n);
        assert!((wn_count - 1) * win_n < n || wn_count == 1);
    }

    // NOTE (the microtile no-panic Kani leg, FIVE CUTS, RECORDED
    // BOUNDARY -- the q6k-unsplit verdict class): the 16x16 microtile
    // BODY as one harness is outside this Kani instance class no matter
    // how the payload is budgeted. Cuts: (1) 16 fully-symbolic block rows
    // through the unpackers -- unwind wall; (2) one symbolic row per
    // side through the unpackers -- OOM (CBMC status 6) at the 33.4 GB
    // cap; (3) + mem::zeroed accus -- OOM; (4) tiles built DIRECTLY
    // (no unpackers, ~300 symbolic bytes) -- OOM; (5) const-generic
    // TileAcc<16> (this commit) -- OOM on a QUIET box (load 2.08), so
    // neither foreign load nor the 65K-cell acc nor the unpacker path
    // is the cause; the residual is the microtile's own ~10K nonlinear
    // term surface (the (code-128)*q8 products against 16 j-columns
    // resist constant folding even when the intersecting payload is
    // tiny).
    //
    // THE 2026-12-10l RESOLUTION (the harness-shard contract): the
    // monolith is REPLACED by per-component SHARDS in microtile.rs's
    // kani_proofs (MAC atom / epilogue compose / per-(i,j)-cell carve-up
    // / storeback addressing) -- exactly the per-(i,j) entry point the
    // consolidation trigger recorded, plus the component seams. The
    // cell shard IS the carve-up, at 1/256th the monolith's term count.
    // The extrinsic coverage that carries the fold-value story is
    // unchanged: (a) index/layout safety -- const-generic pins +
    // concrete arithmetic (now plus the storeback shard's containment
    // law); (b) ALL-inputs overflow -- the Verus bounds lemma + the MAC
    // shard's raw i32 bound; (c) fold/value equivalence -- compare_gemm
    // + proptests + the bit-exact C-tiled dst; (d) unpacker any-byte
    // no-panic -- the eight VERIFIED IQ-0 harnesses.
}
