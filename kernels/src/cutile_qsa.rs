//! Qwen4 QSA (sparse attention) device kernels: the device twin of the
//! CPU reference's `qsa_sublayer` post-GEMV chain (`engine/src/qwen4.rs`)
//! -- per-head QK-norm with a strided source (the fused [q|gate]
//! projection), table-driven partial IMROPE, the MQA indexer pool
//! scores, and the selected-cells gather attention (cell-index
//! indirection into the per-session k/v pools, the gemma-4
//! KV-indirection pattern on the `cutile_flash_attn_head` skeleton).
//! Op-for-op with the CPU reference per element; the gather attention
//! uses online softmax (the CPU two-pass order differs -- the usual
//! class band, probe-gated).
//!
//! Layouts: `src` tensors are FLAT row-major; a "block" is one
//! partition tile. The fused q|gate GEMV output `qfull` is [2*q_dim]
//! (head h's q at block 2h, gate at block 2h+1, blocks of head_dim).

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use cuda_core::Stream;
use cutile::api;
use cutile::prelude::{DeviceOp, TileKernel};
use cutile::tensor::{IntoPartition, Reshape, Tensor};

use crate::{KernelError, Result};

#[cutile::module]
pub mod kernels {
    use cutile::core::*;

    /// Per-head RMSNorm over a STRIDED source (the fused [q|gate]
    /// projection form): head `pid` reads src blocks
    /// `[src_off + pid*src_stride, +HD)`; the gamma is [HD] shared
    /// across heads (the CPU `apply_head_rmsnorm`).
    /// out = x * rsqrt(sum(x*x)*inv_hd + eps) * w. Grid: n_heads.
    #[cutile::entry()]
    pub fn qsa_head_rmsnorm<const HD: i32>(
        out: &mut Tensor<f32, { [HD] }>,
        src: &Tensor<f32, { [-1] }>,
        w: &Tensor<f32, { [-1] }>,
        src_stride: i32,
        src_off: i32,
        inv_hd: f32,
        eps: f32,
    ) {
        let pid = program_id(0);
        let x: Tile<f32, { [HD] }> = src.partition(shape![HD]).load([src_off + pid * src_stride]);
        let w_t: Tile<f32, { [HD] }> = w.partition(shape![HD]).load([0]);
        let sq: Tile<f32, { [HD] }> = x * x;
        let sum: Tile<f32, { [] }> = reduce_sum(sq, 0i32);
        let sum_tile: Tile<f32, { [1] }> = sum.reshape(shape![1]);
        let mean_eps =
            sum_tile * broadcast_scalar(inv_hd, shape![1]) + broadcast_scalar(eps, shape![1]);
        let scale_tile: Tile<f32, { [1] }> = rsqrt(mean_eps, ftz::Disabled);
        let s_broad: Tile<f32, { [HD] }> =
            broadcast_scalar(tile_to_scalar(reduce_sum(scale_tile, 0i32)), shape![HD]);
        out.store(x * s_broad * w_t);
    }

    /// Table-driven partial IMROPE (split-half pairs (j, j+pairs) over
    /// the first rope_dim = 2*PAIRS channels of each head). The table
    /// is [2*pairs]: block 0 = cos, block 1 = sin, with (1, 0) on the
    /// FROZEN pairs (the h/w sectors see position 0 -- identity, which
    /// a (1,0) rotation reproduces bit-exactly). Grid: n_heads *
    /// (HD/PAIRS) -- one program per [PAIRS] block; blocks 0/1 of each
    /// head rotate against their partner, the tail copies through.
    #[cutile::entry()]
    pub fn qsa_imrope<const HD: i32, const PAIRS: i32>(
        out: &mut Tensor<f32, { [PAIRS] }>,
        src: &Tensor<f32, { [-1] }>,
        table: &Tensor<f32, { [-1] }>,
    ) {
        let pid = program_id(0);
        let bph = HD / PAIRS;
        let sub = pid % bph;
        let cos_t: Tile<f32, { [PAIRS] }> = table.partition(shape![PAIRS]).load([0]);
        let sin_t: Tile<f32, { [PAIRS] }> = table.partition(shape![PAIRS]).load([1]);
        let own: Tile<f32, { [PAIRS] }> = src.partition(shape![PAIRS]).load([pid]);
        let rot = if sub == 0 {
            // low half: a' = a*cos - b*sin (b = the block above)
            let b: Tile<f32, { [PAIRS] }> = src.partition(shape![PAIRS]).load([pid + 1]);
            own * cos_t - b * sin_t
        } else if sub == 1 {
            // high half: b' = a*sin + b*cos (a = the block below)
            let a: Tile<f32, { [PAIRS] }> = src.partition(shape![PAIRS]).load([pid - 1]);
            a * sin_t + own * cos_t
        } else {
            own
        };
        out.store(rot);
    }

    /// MQA indexer pool scores: score[j] = inv_sqrt_idx *
    /// sum_hh max(dot(q_idx[hh], pooled[j]), 0) over the idx query
    /// heads (the CPU reference's positive-part sum, head order
    /// ascending). Grid: n_visible.
    #[cutile::entry()]
    pub fn qsa_pool_scores<const IDX: i32>(
        out: &mut Tensor<f32, { [1] }>,
        q_idx: &Tensor<f32, { [-1] }>,
        pooled: &Tensor<f32, { [-1] }>,
        n_idx_h: i32,
        inv_sqrt_idx: f32,
    ) {
        let pid = program_id(0);
        let zero: Tile<f32, { [1] }> = constant(0.0_f32, shape![1]);
        let mut acc: Tile<f32, { [1] }> = constant(0.0_f32, shape![1]);
        let mut hh: i32 = 0;
        while hh < n_idx_h {
            let qt: Tile<f32, { [IDX] }> = q_idx.partition(shape![IDX]).load([hh]);
            let pt: Tile<f32, { [IDX] }> = pooled.partition(shape![IDX]).load([pid]);
            let dot: Tile<f32, { [] }> = reduce_sum(qt * pt, 0i32);
            let dot1: Tile<f32, { [1] }> = dot.reshape(shape![1]);
            acc = acc + select(gt_tile(dot1, zero), dot1, zero);
            hh = hh + 1;
        }
        out.store(acc * broadcast_scalar(inv_sqrt_idx, shape![1]));
    }

    /// The pooled-indexer-key builder for ONE pool (the device twin of
    /// `qwen4.rs::qsa_pool_rows` for a single row): mean of the kpool
    /// member RAW indexer-k rows (the row0 base is DEVICE-READ from
    /// `meta[2]` -- a non-completing step points it at row 0 and the
    /// output goes to the throwaway pooled row), then RMSNorm with the
    /// indexer_k_norm gamma. Grid: 1.
    #[cutile::entry()]
    pub fn qsa_pool_mean_norm<const IDX: i32>(
        out: &mut Tensor<f32, { [IDX] }>,
        idx_raw: &Tensor<f32, { [-1] }>,
        w: &Tensor<f32, { [-1] }>,
        meta: &Tensor<i32, { [-1] }>,
        kpool: i32,
        inv_kpool: f32,
        inv_idx: f32,
        eps: f32,
    ) {
        let row0_t: Tile<i32, { [1] }> = meta.partition(shape![1]).load([2]);
        let row0: i32 = tile_to_scalar(row0_t.reshape(shape![]));
        let part = idx_raw.partition(shape![IDX]);
        let mut acc: Tile<f32, { [IDX] }> = constant(0.0_f32, shape![IDX]);
        let mut kk: i32 = 0;
        while kk < kpool {
            let row: Tile<f32, { [IDX] }> = part.load([row0 + kk]);
            acc = acc + row;
            kk = kk + 1;
        }
        // the CPU reference's /= kpool (the host passes the exact
        // reciprocal; kpool is a power of two in every shipped model)
        let mean: Tile<f32, { [IDX] }> = acc * broadcast_scalar(inv_kpool, shape![IDX]);
        // RMSNorm (the hc_norm formula)
        let sq: Tile<f32, { [IDX] }> = mean * mean;
        let sum: Tile<f32, { [] }> = reduce_sum(sq, 0i32);
        let sum_tile: Tile<f32, { [1] }> = sum.reshape(shape![1]);
        let mean_eps =
            sum_tile * broadcast_scalar(inv_idx, shape![1]) + broadcast_scalar(eps, shape![1]);
        let scale_tile: Tile<f32, { [1] }> = rsqrt(mean_eps, ftz::Disabled);
        let s_broad: Tile<f32, { [IDX] }> =
            broadcast_scalar(tile_to_scalar(reduce_sum(scale_tile, 0i32)), shape![IDX]);
        let w_t: Tile<f32, { [IDX] }> = w.partition(shape![IDX]).load([0]);
        out.store(mean * s_broad * w_t);
    }

    /// Selected-cells gather attention, SPLIT over cells (flash-decoding,
    /// the cutile_flash_attn_heads_paged_mla_split pattern): grid
    /// n_heads*splits, program (h, s) covers cells
    /// [s*chunk, (s+1)*chunk) with chunk = ceil(n_cells/splits); writes
    /// partial (acc, m, l) into `pacc` [n_heads*splits*HD] and the
    /// per-program scalars `pm`/`pl` [n_heads*splits] (empty ranges
    /// store m=-inf, l=0, acc=0 -- the combine treats them as no-ops).
    /// Online softmax per split.
    #[cutile::entry()]
    pub fn qsa_gather_attn_split<const HD: i32>(
        pacc: &mut Tensor<f32, { [HD] }>,
        pm: &mut Tensor<f32, { [1] }>,
        pl: &mut Tensor<f32, { [1] }>,
        q: &Tensor<f32, { [-1] }>,
        k_pool: &Tensor<f32, { [-1] }>,
        v_pool: &Tensor<f32, { [-1] }>,
        cells: &Tensor<i32, { [-1] }>,
        n_cells: i32,
        splits: i32,
        kv_blocks: i32,
        rep: i32,
        scale: f32,
    ) {
        let pid = program_id(0);
        let h = pid / splits;
        let s = pid % splits;
        let kv_h = h / rep;
        let chunk = (n_cells + splits - 1) / splits;
        let c0 = s * chunk;
        let c1 = if c0 + chunk < n_cells {
            c0 + chunk
        } else {
            n_cells
        };
        let q_tile: Tile<f32, { [HD] }> = q.partition(shape![HD]).load([h]);
        let part_k = k_pool.partition(shape![HD]);
        let part_v = v_pool.partition(shape![HD]);
        let cs = cells.partition(shape![1]);
        let mut m: Tile<f32, { [1] }> = constant(f32::NEG_INFINITY, shape![1]);
        let mut l: Tile<f32, { [1] }> = constant(0.0_f32, shape![1]);
        let mut acc: Tile<f32, { [HD] }> = constant(0.0_f32, shape![HD]);
        let two: Tile<f32, { [] }> = constant(2.0_f32, shape![]);
        let log2_val: f32 = tile_to_scalar(log(two));
        let scale_log2: Tile<f32, { [1] }> = broadcast_scalar(scale / log2_val, shape![1]);
        let mut c: i32 = c0;
        while c < c1 {
            let cell_t: Tile<i32, { [1] }> = cs.load([c]);
            let cell: i32 = tile_to_scalar(cell_t.reshape(shape![]));
            // sentinel padding (-1): the cells buffer is FIXED-SIZE for
            // CUDA-graph capture (the real selection length is
            // data-dependent); padded slots contribute nothing.
            if cell >= 0 {
                let blk = cell * kv_blocks + kv_h;
                let k_tile: Tile<f32, { [HD] }> = part_k.load([blk]);
                let qk_sum: Tile<f32, { [] }> = reduce_sum(q_tile * k_tile, 0i32);
                let score: Tile<f32, { [1] }> = qk_sum.reshape(shape![1]) * scale_log2;
                let m_new: Tile<f32, { [1] }> = max_tile(m, score);
                let alpha: Tile<f32, { [1] }> = exp2(m - m_new, ftz::Disabled);
                let p: Tile<f32, { [1] }> = exp2(score - m_new, ftz::Disabled);
                let v_tile: Tile<f32, { [HD] }> = part_v.load([blk]);
                l = l * alpha + p;
                acc = acc * alpha.broadcast(shape![HD]) + v_tile * p.broadcast(shape![HD]);
                m = m_new;
            }
            c = c + 1;
        }
        pacc.store(acc);
        pm.store(m);
        pl.store(l);
    }

    /// Combine the split gather partials in ASCENDING split order
    /// (fixed, deterministic): out = (sum_s acc_s * exp2(m_s - m_g)) /
    /// (sum_s l_s * exp2(m_s - m_g)). Grid: n_heads.
    #[cutile::entry()]
    pub fn qsa_attn_combine<const HD: i32>(
        out: &mut Tensor<f32, { [HD] }>,
        pacc: &Tensor<f32, { [-1] }>,
        pm: &Tensor<f32, { [-1] }>,
        pl: &Tensor<f32, { [-1] }>,
        splits: i32,
    ) {
        let h = program_id(0);
        let m_part = pm.partition(shape![1]);
        let l_part = pl.partition(shape![1]);
        let acc_part = pacc.partition(shape![HD]);
        // global max over the splits (ascending order)
        let mut m_g: Tile<f32, { [1] }> = constant(f32::NEG_INFINITY, shape![1]);
        let mut s: i32 = 0;
        while s < splits {
            let m_s: Tile<f32, { [1] }> = m_part.load([h * splits + s]);
            m_g = max_tile(m_g, m_s);
            s = s + 1;
        }
        let mut l_g: Tile<f32, { [1] }> = constant(0.0_f32, shape![1]);
        let mut acc: Tile<f32, { [HD] }> = constant(0.0_f32, shape![HD]);
        s = 0;
        while s < splits {
            let m_s: Tile<f32, { [1] }> = m_part.load([h * splits + s]);
            let l_s: Tile<f32, { [1] }> = l_part.load([h * splits + s]);
            let w: Tile<f32, { [1] }> = exp2(m_s - m_g, ftz::Disabled);
            l_g = l_g + l_s * w;
            let a_s: Tile<f32, { [HD] }> = acc_part.load([h * splits + s]);
            acc = acc + a_s * w.broadcast(shape![HD]);
            s = s + 1;
        }
        out.store(true_div(acc, l_g.broadcast(shape![HD])));
    }

    /// Sigmoid output gate, in place on the attention output:
    /// io[h] *= sigmoid(gate[h]) where the gate is the fused q|gate
    /// projection's high half (block 2*pid+1 of `gate_src`).
    /// Grid: n_heads.
    #[cutile::entry()]
    pub fn qsa_sigmoid_mul<const HD: i32>(
        io: &mut Tensor<f32, { [HD] }>,
        gate_src: &Tensor<f32, { [-1] }>,
    ) {
        let pid = program_id(0);
        let g: Tile<f32, { [HD] }> = gate_src.partition(shape![HD]).load([pid * 2 + 1]);
        let one: Tile<f32, { [HD] }> = broadcast_scalar(1.0_f32, shape![HD]);
        let neg: Tile<f32, { [HD] }> = broadcast_scalar(-1.0_f32, shape![HD]);
        let sig: Tile<f32, { [HD] }> = one / (one + exp(g * neg));
        let r: Tile<f32, { [HD] }> = io.load();
        io.store(r * sig);
    }
}

fn err(e: impl std::fmt::Display) -> KernelError {
    KernelError::InvalidConfig(e.to_string())
}

/// ignition-loop (#23 follow-up, Arm 2): one `take_buf` checkout
/// record -- the per-replay-checksum discriminator's baked-buffer
/// registry. `site` is the take call site (`#[track_caller]`), `raw`
/// distinguishes the capture-legal raw allocs (the S1 class), and
/// `capture` marks takes that happened INSIDE the graph-capture
/// window (their fills are recorded into the graph and re-execute on
/// every replay; those buffers are the captured-read candidates).
#[derive(Clone)]
pub struct QsaTakeRec {
    pub seq: u64,
    pub capture: bool,
    /// "pop" (pooled checkout), "raw" (capture-legal raw alloc, the
    /// S1 recycled-page class), or "fresh" (creation alloc).
    pub kind: &'static str,
    pub n: usize,
    pub ptr: u64,
    pub site: (&'static str, u32),
}

static QSA_TAKE_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static QSA_TAKE_LOG: std::sync::OnceLock<std::sync::Mutex<Vec<QsaTakeRec>>> =
    std::sync::OnceLock::new();

fn qsa_take_log_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TEMPURA_Q4_TAKE_LOG").is_ok())
}

/// The take log so far (empty when TEMPURA_Q4_TAKE_LOG is unset).
/// Seq order is global and deterministic, so a clean run and a poison
/// run align record-for-record.
pub fn qsa_take_log_snapshot() -> Vec<QsaTakeRec> {
    match QSA_TAKE_LOG.get() {
        Some(m) => m.lock().map(|g| g.clone()).unwrap_or_default(),
        None => Vec::new(),
    }
}

fn qsa_take_log_push(kind: &'static str, n: usize, ptr: u64, site: (&'static str, u32)) {
    if !qsa_take_log_enabled() {
        return;
    }
    let log = QSA_TAKE_LOG.get_or_init(|| std::sync::Mutex::new(Vec::new()));
    if let Ok(mut g) = log.lock() {
        g.push(QsaTakeRec {
            seq: QSA_TAKE_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1,
            capture: crate::q4_capture_active(),
            kind,
            n,
            ptr,
            site,
        });
    }
}

/// Host launcher with a size-keyed LIFO buffer pool (the
/// CutileQwen4 discipline: single-stream ordering makes pooled reuse
/// safe; the pool keeps addresses stable across steps).
///
/// SIZE CLASSES ARE THE pow2 LADDER of the request (issue #24, the
/// qwen4oom round's ragged-prefill-m follow-up): a request for n pops a
/// next_pow2(n)-sized OWNING anchor and hands out a non-owning [n] view
/// of it (reshape cannot shrink, so the view wraps the anchor's pointer;
/// launch grids come from the [n] views, so numerics are unchanged).
/// Ragged prefill m collapses onto the ladder rungs -- retained classes
/// are bounded by the rung count, not the distinct-m count.
pub struct CutileQsa {
    bufs: RefCell<HashMap<usize, Vec<Tensor<f32>>>>,
    /// In-flight anchors keyed by the handed-out view's device pointer:
    /// `ret` recovers the owner and pushes it back onto its class stack.
    /// A pointer absent here on put is a capture-path raw view (never
    /// freed, never re-pooled) or a foreign tensor -- dropped either way
    /// (`ret` is an ownership transfer).
    in_use: RefCell<HashMap<usize, Tensor<f32>>>,
}

unsafe impl Send for CutileQsa {}
unsafe impl Sync for CutileQsa {}

impl Default for CutileQsa {
    fn default() -> Self {
        Self::new()
    }
}

impl CutileQsa {
    pub fn new() -> Self {
        Self {
            bufs: RefCell::new(HashMap::new()),
            in_use: RefCell::new(HashMap::new()),
        }
    }

    #[track_caller]
    fn take_buf(&self, stream: &Arc<Stream>, n: usize) -> Result<Tensor<f32>> {
        let class = n.next_power_of_two();
        let (owner, kind) = match self
            .bufs
            .borrow_mut()
            .get_mut(&class)
            .and_then(|v| v.pop())
        {
            Some(t) => {
                let p = t.device_pointer().cu_deviceptr() as usize;
                if self.in_use.borrow().contains_key(&p) {
                    crate::pool_dbg::danger(
                        "qsa",
                        "POOLED-IN-FLIGHT (pop returned a ptr in_use still holds)",
                        p,
                        n,
                        std::panic::Location::caller(),
                    );
                }
                (t, "pop")
            }
            None => {
                if crate::q4_capture_active() {
                    // capture-legal raw alloc: plain cuMemAlloc (no stream op,
                    // no DeviceOp execution lock). The pooled scratch is
                    // write-before-read within every step, so the uninitialized
                    // memory is fine; the view is non-owning and never
                    // re-pooled (a bounded permanent scratch buffer).
                    // ignition2 (#23) FIX: zero-fill the raw allocation too
                    // (stream-ordered; recorded into the graph when taken during
                    // capture, matching the mla_take_buf discipline) -- recycled
                    // pages carry allocator history (the churn trigger).
                    // Bisect: TEMPURA_NO_Q4_ZERO_TAKE=1.
                    let ctx = stream.context();
                    let ptr = unsafe { cuda_core::memory::malloc_sync(n * 4) }.map_err(err)?;
                    if std::env::var("TEMPURA_NO_Q4_ZERO_TAKE").is_err() {
                        unsafe {
                            cuda_core::memset_d8_async(ptr, 0, n * 4, stream)
                                .expect("qsa zero-take raw fill failed");
                        }
                    }
                    crate::pool_poison::poison_fill("qsa", "raw", n, ptr, stream);
                    crate::pool_dbg::log(
                        "qsa",
                        "alloc-raw (never re-pooled)",
                        ptr as usize,
                        n,
                        std::panic::Location::caller(),
                    );
                    // ignition-loop (#23 follow-up, Arm 2): record the raw
                    // allocation (the S1 recycled-page class)
                    qsa_take_log_push("raw", n, ptr, {
                        let l = std::panic::Location::caller();
                        (l.file(), l.line())
                    });
                    let t: Tensor<f32> = unsafe {
                        Tensor::<f32>::borrow_raw_parts(ptr, ctx.clone(), vec![n as i32], vec![1])
                    };
                    return Ok(t);
                }
                if std::env::var("TEMPURA_QSA_BUF_DEBUG").is_ok() {
                    eprintln!("[qsa-buf] MISS n={n} (stack empty)");
                }
                (
                    api::zeros::<f32>(&[class]).sync_on(stream).map_err(err)?,
                    "fresh",
                )
            }
        };
        let ptr = owner.device_pointer().cu_deviceptr();
        // ignition2 (#23) FIX: zero-fill every pop. The captured
        // body reads take-time content through a baked-pointer path
        // it does not write first within the same replay (the
        // culprit-#2 channel); pinning the content to zeros is
        // BIT-IDENTICAL to the pre-fix quiet-box reference (which
        // reads creation zeros here -- measured, 510/510 positions)
        // and makes the channel deterministic under allocator churn
        // (the ignition's fuel). Bisect: TEMPURA_NO_Q4_ZERO_TAKE=1.
        if kind == "pop" && std::env::var("TEMPURA_NO_Q4_ZERO_TAKE").is_err() {
            unsafe {
                cuda_core::memset_d8_async(ptr, 0, n * 4, stream)
                    .expect("qsa zero-take fill failed");
            }
        }
        crate::pool_poison::poison_fill("qsa", kind, n, ptr, stream);
        // ignition-loop (#23 follow-up, Arm 2): record the checkout
        // (pop/fresh; the raw arm records at its early return above)
        qsa_take_log_push(kind, n, ptr, {
            let l = std::panic::Location::caller();
            (l.file(), l.line())
        });
        let view = unsafe {
            Tensor::<f32>::borrow_raw_parts(
                ptr,
                owner.context().clone(),
                vec![n as i32],
                vec![1],
            )
        };
        {
            let mut iu = self.in_use.borrow_mut();
            if iu.contains_key(&(ptr as usize)) {
                crate::pool_dbg::danger(
                    "qsa",
                    "STALE-INSERT (ptr already in_use: the old anchor was freed outside the protocol)",
                    ptr as usize,
                    n,
                    std::panic::Location::caller(),
                );
                // Fail loud, never corrupt silently: the insert below
                // would REPLACE + DROP the registered owner -- freeing
                // in-flight device memory (the #24 mid-flight free).
                // Unreachable under the take/put protocol.
                panic!(
                    "qsa pool: take_buf stale-insert at ptr {ptr:#x} (n={n}) -- the in-flight anchor would be dropped mid-use; pool protocol violation"
                );
            }
            iu.insert(ptr as usize, owner);
        }
        crate::pool_dbg::log(
            "qsa",
            kind,
            ptr as usize,
            n,
            std::panic::Location::caller(),
        );
        Ok(view)
    }

    #[track_caller]
    fn put_buf(&self, n: usize, t: Tensor<f32>) {
        let at = std::panic::Location::caller();
        let ptr = t.device_pointer().cu_deviceptr() as usize;
        let t_size = t.size();
        if t_size != n {
            crate::pool_dbg::danger(
                "qsa",
                "PUT-NONVIEW (put received a tensor sized != n: an owning/foreign tensor was ret'd; drop(t) frees memory the pool believes is anchored)",
                ptr,
                n,
                at,
            );
        }
        drop(t);
        match self.in_use.borrow_mut().remove(&ptr) {
            Some(owner) => {
                debug_assert!(owner.size() >= n);
                crate::pool_dbg::log("qsa", "put-hit (owner recovered+pooled)", ptr, n, at);
                let class = owner.size();
                self.bufs.borrow_mut().entry(class).or_default().push(owner);
            }
            None => {
                crate::pool_dbg::log(
                    "qsa",
                    "put-miss (raw view or foreign -- dropped)",
                    ptr,
                    n,
                    at,
                );
            }
        }
    }

    /// Instrumentation (TEMPURA_Q4_POOL_STATS): (size classes, pooled
    /// buffers, pooled bytes) currently retained by this LIFO pool.
    pub fn pool_stats(&self) -> (usize, usize, u64) {
        let b = self.bufs.borrow();
        let n: usize = b.values().map(|v| v.len()).sum();
        let bytes: u64 = b.iter().map(|(k, v)| *k as u64 * v.len() as u64 * 4).sum();
        (b.len(), n, bytes)
    }

    /// ignition-loop (#23 follow-up, Arm 2): the pool's retained
    /// buffers as (size class, slot index, device ptr, elems), sorted
    /// class-then-slot so the per-replay checksum walker's names are
    /// run-to-run stable (HashMap iteration order is not).
    pub fn pool_cksum_entries(&self) -> Vec<(usize, usize, u64, usize)> {
        let b = self.bufs.borrow();
        let mut v: Vec<(usize, usize, u64, usize)> = Vec::new();
        for (n, stack) in b.iter() {
            for (i, t) in stack.iter().enumerate() {
                v.push((*n, i, t.device_pointer().cu_deviceptr(), t.size()));
            }
        }
        v.sort_unstable();
        v
    }

    /// Return a pooled buffer once every consumer launch has been
    /// issued (stream-ordered).
    #[track_caller]
    pub fn ret_arc(&self, t: Arc<Tensor<f32>>) {
        if crate::pool_dbg::on() {
            let sc = Arc::strong_count(&t);
            crate::pool_dbg::log(
                "qsa",
                &format!("ret_arc sc={sc}"),
                t.device_pointer().cu_deviceptr() as usize,
                t.size(),
                std::panic::Location::caller(),
            );
        }
        match Arc::try_unwrap(t) {
            Ok(t) => self.put_buf(t.size(), t),
            Err(t) => {
                if crate::pool_dbg::on() {
                    let sc = Arc::strong_count(&t);
                    crate::pool_dbg::log(
                        "qsa",
                        &format!("ret_arc DROP-LOSS (live clones, sc={sc})"),
                        t.device_pointer().cu_deviceptr() as usize,
                        t.size(),
                        std::panic::Location::caller(),
                    );
                }
                if crate::q4_capture_active() {
                    let n = t.size();
                    eprintln!(
                        "[q4-graph] ret_arc DROP-LOSS: a buffer with live clones (size {n}) freed instead of pooled"
                    );
                }
            }
        }
    }

    /// Top every size class currently in the pool up to AT LEAST
    /// `extra` FREE buffers. DEPTH-BOUNDED, not additive (the
    /// 2026-12-09 multi-session OOM -- see CutileQwen4::deepen_pool).
    #[track_caller]
    pub fn deepen_pool(&self, stream: &Arc<Stream>, extra: usize) {
        let keys: Vec<usize> = self.bufs.borrow().keys().copied().collect();
        for n in keys {
            loop {
                let have = self
                    .bufs
                    .borrow()
                    .get(&n)
                    .map_or(0, |v: &Vec<Tensor<f32>>| v.len());
                if have >= extra {
                    break;
                }
                // Push the fresh anchor DIRECTLY (put_buf recovers owners
                // by in-flight pointer; a fresh allocation has none).
                let t = api::zeros::<f32>(&[n])
                    .sync_on(stream)
                    .expect("CutileQsa::deepen_pool: alloc failed");
                crate::pool_dbg::log(
                    "qsa",
                    "deepen-push",
                    t.device_pointer().cu_deviceptr() as usize,
                    n,
                    std::panic::Location::caller(),
                );
                self.bufs.borrow_mut().entry(n).or_default().push(t);
            }
        }
    }

    /// Per-head RMSNorm from a strided source. `src` is flat;
    /// `src_stride` is in [hd] blocks between consecutive heads (2 for
    /// the fused q|gate form, 1 otherwise); `src_off` is the first
    /// head's block (0 for q, `hd` blocks in for the gate half when
    /// used standalone). `w` is [hd]. Returns [n_heads*hd] (pooled).
    #[allow(clippy::too_many_arguments)]
    pub fn head_rmsnorm(
        &self,
        stream: &Arc<Stream>,
        src: &Arc<Tensor<f32>>,
        w: &Arc<Tensor<f32>>,
        n_heads: usize,
        hd: usize,
        eps: f32,
        src_stride: usize,
        src_off: usize,
    ) -> Result<Arc<Tensor<f32>>> {
        let n = n_heads * hd;
        let need = src_off + (n_heads - 1) * src_stride * hd + hd;
        if src.size() < need || w.size() < hd {
            return Err(KernelError::DimensionMismatch {
                expected: need,
                got: src.size(),
            });
        }
        let out = self.take_buf(stream, n)?;
        let srcf: Arc<Tensor<f32>> = src.reshape(&[src.size()]).map_err(err)?.into();
        let (out_p, _, _, _, _, _, _) = unsafe {
            kernels::qsa_head_rmsnorm(
                out.partition([hd]),
                srcf.clone(),
                w.clone(),
                src_stride as i32,
                src_off as i32,
                1.0 / hd as f32,
                eps,
            )
            .generics(vec![hd.to_string()])
            .async_on(stream)
            .map_err(err)?
        };
        Ok(Arc::new(out_p.unpartition()))
    }

    /// Table-driven partial IMROPE over the first `2*pairs` channels
    /// of each head. `src` [n_heads*head_dim], `table` [2*pairs]
    /// (cos block, sin block; (1,0) on frozen pairs). Returns
    /// [n_heads*head_dim] (pooled).
    pub fn imrope(
        &self,
        stream: &Arc<Stream>,
        src: &Arc<Tensor<f32>>,
        table: &Arc<Tensor<f32>>,
        n_heads: usize,
        head_dim: usize,
        pairs: usize,
    ) -> Result<Arc<Tensor<f32>>> {
        let n = n_heads * head_dim;
        if src.size() < n || table.size() < 2 * pairs {
            return Err(KernelError::DimensionMismatch {
                expected: n,
                got: src.size(),
            });
        }
        assert!(
            head_dim % pairs == 0 && (head_dim / pairs) >= 2,
            "qsa_imrope: head_dim {head_dim} not divisible by pairs {pairs}"
        );
        let out = self.take_buf(stream, n)?;
        let srcf: Arc<Tensor<f32>> = src.reshape(&[n]).map_err(err)?.into();
        let (out_p, _, _) = unsafe {
            kernels::qsa_imrope(out.partition([pairs]), srcf.clone(), table.clone())
                .generics(vec![head_dim.to_string(), pairs.to_string()])
                .async_on(stream)
                .map_err(err)?
        };
        Ok(Arc::new(out_p.unpartition()))
    }

    /// [`Self::imrope`] writing into a caller-owned persistent cell
    /// (no pool take/ret -- the CUDA-graph path's pooled-key builder
    /// scratch). `out` must hold n_heads*head_dim elements.
    pub fn imrope_into(
        &self,
        stream: &Arc<Stream>,
        src: &Arc<Tensor<f32>>,
        table: &Arc<Tensor<f32>>,
        out: &Arc<Tensor<f32>>,
        n_heads: usize,
        head_dim: usize,
        pairs: usize,
    ) -> Result<()> {
        let n = n_heads * head_dim;
        if src.size() < n || table.size() < 2 * pairs || out.size() < n {
            return Err(KernelError::DimensionMismatch {
                expected: n,
                got: src.size(),
            });
        }
        assert!(
            head_dim % pairs == 0 && (head_dim / pairs) >= 2,
            "qsa_imrope_into: head_dim {head_dim} not divisible by pairs {pairs}"
        );
        let srcf: Arc<Tensor<f32>> = src.reshape(&[n]).map_err(err)?.into();
        // a non-owning mut view of the persistent cell (the pool keeps
        // the real allocation alive; the view is a temporary handle)
        let out_view: Tensor<f32> = unsafe {
            Tensor::<f32>::borrow_raw_parts(
                out.device_pointer().cu_deviceptr(),
                out.context().clone(),
                vec![n as i32],
                vec![1],
            )
        };
        unsafe {
            kernels::qsa_imrope(out_view.partition([pairs]), srcf.clone(), table.clone())
                .generics(vec![head_dim.to_string(), pairs.to_string()])
                .async_on(stream)
                .map_err(err)?;
        }
        Ok(())
    }

    /// MQA indexer pool scores over the visible pools. `q_idx`
    /// [n_idx_h*idx_dim] (normed + roped), `pooled` the device pool
    /// (>= n_visible*idx_dim; only the first n_visible rows are read).
    /// Launches the FULL cap-sized grid (the parent buffer's capacity,
    /// not the n_visible prefix): the grid must be STEP-STABLE for
    /// CUDA-graph capture, and n_visible grows every kpool steps. The
    /// blocks past n_visible read the pooled buffer's (in-allocation,
    /// uninitialized) tail rows and write score rows the host never
    /// reads -- `pooled` must hold >= cap*idx_dim elements. Returns the
    /// pow2-capacity parent buffer -- read the result through
    /// [`Self::prefix_view`](&parent, n_visible) and ret_arc the parent
    /// after the download (the view is a non-owning alias).
    #[allow(clippy::too_many_arguments)]
    pub fn pool_scores(
        &self,
        stream: &Arc<Stream>,
        q_idx: &Arc<Tensor<f32>>,
        pooled: &Arc<Tensor<f32>>,
        n_visible: usize,
        n_idx_h: usize,
        idx_dim: usize,
    ) -> Result<Arc<Tensor<f32>>> {
        let cap = n_visible.max(64).next_power_of_two();
        if q_idx.size() < n_idx_h * idx_dim
            || pooled.size() < n_visible * idx_dim
            || pooled.size() < cap * idx_dim
            || n_visible == 0
        {
            return Err(KernelError::DimensionMismatch {
                expected: cap * idx_dim,
                got: pooled.size(),
            });
        }
        let buf = self.take_buf(stream, cap)?;
        // the OUT partition defines the grid: the FULL cap-sized parent
        // (grid = cap blocks, step-stable while n_visible grows within
        // the cap; re-launched only when the cap doubles).
        let (out_p, _, _, _, _) = unsafe {
            kernels::qsa_pool_scores(
                buf.partition([1]),
                q_idx.clone(),
                pooled.clone(),
                n_idx_h as i32,
                1.0 / (idx_dim as f32).sqrt(),
            )
            .generics(vec![idx_dim.to_string()])
            .async_on(stream)
            .map_err(err)?
        };
        let parent: Arc<Tensor<f32>> = Arc::new(out_p.unpartition());
        Ok(parent)
    }

    /// [`Self::pool_scores`] with an EXPLICIT grid capacity (the
    /// session pool's pooled_cap): the CUDA-graph-captured launch bakes
    /// the grid, so it must be the buffer capacity, not the growing
    /// n_visible prefix.
    #[allow(clippy::too_many_arguments)]
    pub fn pool_scores_cap(
        &self,
        stream: &Arc<Stream>,
        q_idx: &Arc<Tensor<f32>>,
        pooled: &Arc<Tensor<f32>>,
        cap: usize,
        n_idx_h: usize,
        idx_dim: usize,
    ) -> Result<Arc<Tensor<f32>>> {
        if cap == 0
            || cap > crate::qsa_topk_ptx::MAX_POOLS
            || q_idx.size() < n_idx_h * idx_dim
            || pooled.size() < cap * idx_dim
        {
            return Err(KernelError::DimensionMismatch {
                expected: cap * idx_dim,
                got: pooled.size(),
            });
        }
        let buf = self.take_buf(stream, cap)?;
        let (out_p, _, _, _, _) = unsafe {
            kernels::qsa_pool_scores(
                buf.partition([1]),
                q_idx.clone(),
                pooled.clone(),
                n_idx_h as i32,
                1.0 / (idx_dim as f32).sqrt(),
            )
            .generics(vec![idx_dim.to_string()])
            .async_on(stream)
            .map_err(err)?
        };
        let parent: Arc<Tensor<f32>> = Arc::new(out_p.unpartition());
        Ok(parent)
    }

    /// The pooled-key builder for one pool (see `qsa_pool_mean_norm`):
    /// mean + RMSNorm of the kpool raw rows starting at the DEVICE-READ
    /// meta[2] row, into `out` [idx_dim] (a persistent cell). Async,
    /// no allocs -- CUDA-graph capture-legal.
    pub fn pool_mean_norm(
        &self,
        stream: &Arc<Stream>,
        idx_raw: &Arc<Tensor<f32>>,
        w: &Arc<Tensor<f32>>,
        meta: &Arc<Tensor<i32>>,
        out: &Arc<Tensor<f32>>,
        kpool: usize,
        idx_dim: usize,
        eps: f32,
    ) -> Result<()> {
        debug_assert_eq!(
            kpool,
            kpool.next_power_of_two(),
            "qsa_pool_mean_norm: kpool pow2 (exact /= kpool)"
        );
        if idx_raw.size() < kpool * idx_dim
            || w.size() < idx_dim
            || meta.size() < 3
            || out.size() < idx_dim
        {
            return Err(KernelError::DimensionMismatch {
                expected: idx_dim,
                got: out.size(),
            });
        }
        let idxr: Arc<Tensor<f32>> = idx_raw.reshape(&[idx_raw.size()]).map_err(err)?.into();
        let wf: Arc<Tensor<f32>> = w.reshape(&[idx_dim]).map_err(err)?.into();
        let metaf: Arc<Tensor<i32>> = meta.reshape(&[meta.size()]).map_err(err)?.into();
        let out_view: Tensor<f32> = unsafe {
            Tensor::<f32>::borrow_raw_parts(
                out.device_pointer().cu_deviceptr(),
                out.context().clone(),
                vec![idx_dim as i32],
                vec![1],
            )
        };
        unsafe {
            kernels::qsa_pool_mean_norm(
                out_view.partition([idx_dim]),
                idxr,
                wf,
                metaf,
                kpool as i32,
                1.0 / kpool as f32,
                1.0 / idx_dim as f32,
                eps,
            )
            .generics(vec![idx_dim.to_string()])
            .async_on(stream)
            .map_err(err)?;
        }
        Ok(())
    }

    /// An owned exact-length alias view of the first `n` elements (the
    /// partition grid must equal the valid region; the pooled buffer's
    /// tail stays untouched).
    pub fn prefix_view(t: &Arc<Tensor<f32>>, n: usize) -> Arc<Tensor<f32>> {
        let view: Tensor<f32> = unsafe {
            Tensor::<f32>::borrow_raw_parts(
                t.device_pointer().cu_deviceptr(),
                t.context().clone(),
                vec![n as i32],
                vec![1],
            )
        };
        Arc::new(view)
    }

    /// An exact-length i32 alias view (the cells buffer prefix).
    pub fn prefix_view_i32(t: &Arc<Tensor<i32>>, n: usize) -> Arc<Tensor<i32>> {
        let view: Tensor<i32> = unsafe {
            Tensor::<i32>::borrow_raw_parts(
                t.device_pointer().cu_deviceptr(),
                t.context().clone(),
                vec![n as i32],
                vec![1],
            )
        };
        Arc::new(view)
    }

    /// Selected-cells gather attention (flash-decoding: split over
    /// cells + fixed-order combine). `q` [n_heads*hd] (normed + roped);
    /// `k_pool`/`v_pool` flat [len*kv_dim] rows; `cells` [n_cells] i32
    /// cell indices (a -1 sentinel = padded slot, skipped -- the
    /// CUDA-graph path pads the selection to a FIXED n_cells). Returns
    /// [n_heads*hd] (pooled). The split count is
    /// n_cells-only (deterministic, composition-stable).
    #[allow(clippy::too_many_arguments)]
    pub fn gather_attn(
        &self,
        stream: &Arc<Stream>,
        q: &Arc<Tensor<f32>>,
        k_pool: &Arc<Tensor<f32>>,
        v_pool: &Arc<Tensor<f32>>,
        cells: &Arc<Tensor<i32>>,
        n_cells: usize,
        n_heads: usize,
        hd: usize,
        kv_dim: usize,
        n_kv_heads: usize,
        scale: f32,
    ) -> Result<Arc<Tensor<f32>>> {
        let n = n_heads * hd;
        if q.size() < n || kv_dim % hd != 0 || n_heads % n_kv_heads != 0 || cells.size() < n_cells {
            return Err(KernelError::DimensionMismatch {
                expected: n,
                got: q.size(),
            });
        }
        // FIXED split count: the partials sizes (and therefore the
        // pooled buffers) must be step-invariant -- an n_cells-derived
        // count grows a NEW buffer size every step (a synced alloc +
        // full pipeline drain per layer, the measured 4ms regression).
        // 64 splits: ~24 cells/program at the 2051-cell selection max.
        let splits = 64usize;
        let out = self.take_buf(stream, n)?;
        let pacc = self.take_buf(stream, n_heads * splits * hd)?;
        let pm = self.take_buf(stream, n_heads * splits)?;
        let pl = self.take_buf(stream, n_heads * splits)?;
        let (pacc_p, pm_p, pl_p, _, _, _, _, _, _, _, _, _) = unsafe {
            kernels::qsa_gather_attn_split(
                pacc.partition([hd]),
                pm.partition([1]),
                pl.partition([1]),
                q.clone(),
                k_pool.clone(),
                v_pool.clone(),
                cells.clone(),
                n_cells as i32,
                splits as i32,
                (kv_dim / hd) as i32,
                (n_heads / n_kv_heads) as i32,
                scale,
            )
            .generics(vec![hd.to_string()])
            .async_on(stream)
            .map_err(err)?
        };
        let pacc_t = Arc::new(pacc_p.unpartition());
        let pm_t = Arc::new(pm_p.unpartition());
        let pl_t = Arc::new(pl_p.unpartition());
        let (out_p, _, _, _, _) = unsafe {
            kernels::qsa_attn_combine(
                out.partition([hd]),
                pacc_t.clone(),
                pm_t.clone(),
                pl_t.clone(),
                splits as i32,
            )
            .generics(vec![hd.to_string()])
            .async_on(stream)
            .map_err(err)?
        };
        // the partials are consumed by the combine launch -- return
        // them to the pool (stream-ordered; the next take reuses)
        self.ret_arc(pacc_t);
        self.ret_arc(pm_t);
        self.ret_arc(pl_t);
        Ok(Arc::new(out_p.unpartition()))
    }

    /// Sigmoid output gate IN PLACE on `io` [n_heads*hd] (an owned
    /// pooled tensor): io[h] *= sigmoid(gate_src block 2h+1). Returns
    /// `io`.
    pub fn sigmoid_mul(
        &self,
        stream: &Arc<Stream>,
        io: Tensor<f32>,
        gate_src: &Arc<Tensor<f32>>,
        n_heads: usize,
        hd: usize,
    ) -> Result<Tensor<f32>> {
        debug_assert_eq!(io.size(), n_heads * hd);
        if gate_src.size() < 2 * n_heads * hd {
            return Err(KernelError::DimensionMismatch {
                expected: 2 * n_heads * hd,
                got: gate_src.size(),
            });
        }
        let gf: Arc<Tensor<f32>> = gate_src.reshape(&[2 * n_heads * hd]).map_err(err)?.into();
        let (io_p, _) = unsafe {
            kernels::qsa_sigmoid_mul(io.partition([hd]), gf.clone())
                .generics(vec![hd.to_string()])
                .async_on(stream)
                .map_err(err)?
        };
        Ok(io_p.unpartition())
    }
}

// ---------------------------------------------------------------------------
// Probes (the standing rule: random data vs the CPU reference in
// engine/src/qwen4.rs, same op order)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use cutile::prelude::ToHostVec;

    /// Issue #24: the pool's size classes are the pow2 LADDER of the
    /// request -- one rung anchor recycles across a ragged take/ret run
    /// (the CutileQwen4 twin test is the full protocol gate).
    #[test]
    fn qsa_pool_pow2_ladder_collapse() {
        let (_d, stream) = dev_stream();
        let p = CutileQsa::new();
        let mut seen = std::collections::HashSet::new();
        for m in 33..=64usize {
            let n = m * 64;
            let t = p.take_buf(&stream, n).unwrap();
            assert_eq!(t.size(), n);
            seen.insert(t.device_pointer().cu_deviceptr());
            p.ret_arc(Arc::new(t));
        }
        assert_eq!(seen.len(), 1, "one anchor serves the whole rung");
        let (classes, bufs, bytes) = p.pool_stats();
        assert_eq!(classes, 1);
        assert_eq!(bufs, 1);
        assert_eq!(bytes, 4096 * 4);
    }

    fn dev_stream() -> (Arc<cuda_core::Device>, Arc<Stream>) {
        let device = Arc::new(cuda_core::Device::new(0).expect("cuda device"));
        let stream = device
            .primary_context()
            .expect("ctx")
            .new_stream()
            .expect("stream");
        (device, stream)
    }

    fn up(stream: &Arc<Stream>, v: &[f32]) -> Arc<Tensor<f32>> {
        api::copy_host_vec_to_device(&Arc::new(v.to_vec()))
            .sync_on(stream)
            .map_err(|e| e.to_string())
            .unwrap()
            .into()
    }

    fn up_i32(stream: &Arc<Stream>, v: &[i32]) -> Arc<Tensor<i32>> {
        api::copy_host_vec_to_device(&Arc::new(v.to_vec()))
            .sync_on(stream)
            .map_err(|e| e.to_string())
            .unwrap()
            .into()
    }

    fn down(stream: &Arc<Stream>, t: &Arc<Tensor<f32>>) -> Vec<f32> {
        t.to_host_vec()
            .sync_on(stream)
            .map_err(|e| e.to_string())
            .unwrap()
    }

    fn rand_vec(n: usize, seed: u64) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let h = (seed.wrapping_mul(i as u64 + 1)).wrapping_mul(6364136223846793005);
                ((h >> 33) as i32 % 2001) as f32 / 1000.0 - 1.0
            })
            .collect()
    }

    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    #[test]
    fn qsa_head_rmsnorm_matches_cpu() {
        let (_d, stream) = dev_stream();
        // fused q|gate form: 6 heads of 32, qfull [2*q_dim]
        let (n_heads, hd) = (6usize, 32usize);
        let qfull = rand_vec(2 * n_heads * hd, 11);
        let w = rand_vec(hd, 12);
        let eps = 1e-5f32;
        let mut expect = vec![0.0f32; n_heads * hd];
        for h in 0..n_heads {
            let off = 2 * h * hd;
            let mut sum_sq = 0.0f32;
            for i in 0..hd {
                sum_sq += qfull[off + i] * qfull[off + i];
            }
            let inv = 1.0 / ((sum_sq / hd as f32 + eps).sqrt());
            for i in 0..hd {
                expect[h * hd + i] = qfull[off + i] * inv * w[i];
            }
        }
        let q = CutileQsa::new();
        let out = q
            .head_rmsnorm(
                &stream,
                &up(&stream, &qfull),
                &up(&stream, &w),
                n_heads,
                hd,
                eps,
                2,
                0,
            )
            .unwrap();
        let got = down(&stream, &out);
        let max = got
            .iter()
            .zip(&expect)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max <= 1e-5, "head_rmsnorm max diff {max:.3e}");

        // plain stride-1 form (k / q_idx)
        let src = rand_vec(n_heads * hd, 13);
        let mut expect = vec![0.0f32; n_heads * hd];
        for h in 0..n_heads {
            let off = h * hd;
            let mut sum_sq = 0.0f32;
            for i in 0..hd {
                sum_sq += src[off + i] * src[off + i];
            }
            let inv = 1.0 / ((sum_sq / hd as f32 + eps).sqrt());
            for i in 0..hd {
                expect[off + i] = src[off + i] * inv * w[i];
            }
        }
        let out = q
            .head_rmsnorm(
                &stream,
                &up(&stream, &src),
                &up(&stream, &w),
                n_heads,
                hd,
                eps,
                1,
                0,
            )
            .unwrap();
        let got = down(&stream, &out);
        let max = got
            .iter()
            .zip(&expect)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max <= 1e-5, "head_rmsnorm (plain) max diff {max:.3e}");
    }

    /// The CPU reference's uses_p derivation (imrope_text) for the
    /// probe tables.
    fn uses_p(sections: &[u32; 4], pairs: usize) -> Vec<bool> {
        let (s0, s1, s2) = (
            sections[0] as usize,
            sections[1] as usize,
            sections[2] as usize,
        );
        (0..pairs)
            .map(|j| {
                if j % 3 == 0 && j < 3 * s0 {
                    true
                } else if j % 3 == 1 && j < 3 * s1 {
                    false
                } else if j % 3 == 2 && j < 3 * s2 {
                    false
                } else {
                    true
                }
            })
            .collect()
    }

    #[test]
    fn qsa_imrope_matches_cpu() {
        let (_d, stream) = dev_stream();
        // 35B class: head_dim 256, rope_dim 64 (pairs 32), sections
        // [11, 11, 10, 0] -- 2 rotating + 6 tail blocks per head
        let (n_heads, hd, rope_dim) = (4usize, 256usize, 64usize);
        let pairs = rope_dim / 2;
        let sections = [11u32, 11, 10, 0];
        let base = 1e7f32;
        let attn_factor = 1.0f32;
        let pos = 37u32;
        let theta_scale = base.powf(-2.0 / rope_dim as f32);
        let mut table = vec![0.0f32; 2 * pairs];
        let rot = uses_p(&sections, pairs);
        for j in 0..pairs {
            if rot[j] {
                let theta = pos as f32 * theta_scale.powi(j as i32);
                table[j] = theta.cos() * attn_factor;
                table[pairs + j] = theta.sin() * attn_factor;
            } else {
                table[j] = 1.0;
                table[pairs + j] = 0.0;
            }
        }
        let src = rand_vec(n_heads * hd, 21);
        // CPU reference (imrope_text, m=1)
        let mut expect = src.clone();
        for hh in 0..n_heads {
            let base_off = hh * hd;
            for j in 0..pairs {
                if !rot[j] {
                    continue;
                }
                let cos = table[j];
                let sin = table[pairs + j];
                let (a, b) = (base_off + j, base_off + j + pairs);
                let (x0, x1) = (expect[a], expect[b]);
                expect[a] = x0 * cos - x1 * sin;
                expect[b] = x0 * sin + x1 * cos;
            }
        }
        let q = CutileQsa::new();
        let out = q
            .imrope(
                &stream,
                &up(&stream, &src),
                &up(&stream, &table),
                n_heads,
                hd,
                pairs,
            )
            .unwrap();
        let got = down(&stream, &out);
        let max = got
            .iter()
            .zip(&expect)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max <= 1e-5, "imrope max diff {max:.3e}");

        // tiny-config class: head_dim 32 == rope_dim (bph = 2)
        let (n_heads, hd, rope_dim) = (3usize, 32usize, 32usize);
        let pairs = rope_dim / 2;
        let sections = [2u32, 2, 1, 0];
        let mut table = vec![0.0f32; 2 * pairs];
        let rot = uses_p(&sections, pairs);
        for j in 0..pairs {
            if rot[j] {
                let theta = pos as f32 * 10000f32.powf(-2.0 / rope_dim as f32).powi(j as i32);
                table[j] = theta.cos();
                table[pairs + j] = theta.sin();
            } else {
                table[j] = 1.0;
                table[pairs + j] = 0.0;
            }
        }
        let src = rand_vec(n_heads * hd, 22);
        let mut expect = src.clone();
        for hh in 0..n_heads {
            let base_off = hh * hd;
            for j in 0..pairs {
                if !rot[j] {
                    continue;
                }
                let (cos, sin) = (table[j], table[pairs + j]);
                let (a, b) = (base_off + j, base_off + j + pairs);
                let (x0, x1) = (expect[a], expect[b]);
                expect[a] = x0 * cos - x1 * sin;
                expect[b] = x0 * sin + x1 * cos;
            }
        }
        let out = q
            .imrope(
                &stream,
                &up(&stream, &src),
                &up(&stream, &table),
                n_heads,
                hd,
                pairs,
            )
            .unwrap();
        let got = down(&stream, &out);
        let max = got
            .iter()
            .zip(&expect)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max <= 1e-5, "imrope (tiny) max diff {max:.3e}");
    }

    #[test]
    fn qsa_pool_scores_matches_cpu() {
        let (_d, stream) = dev_stream();
        let (n_idx_h, idx_dim, n_visible) = (4usize, 128usize, 37usize);
        let q_idx = rand_vec(n_idx_h * idx_dim, 31);
        // the launcher now runs the FULL cap-sized grid (capture
        // stability): the pooled buffer must cover the cap rows.
        let cap = n_visible.max(64).next_power_of_two();
        let pooled = rand_vec(cap * idx_dim, 32); // tail rows unread
        let inv_sqrt_idx = 1.0 / (idx_dim as f32).sqrt();
        let mut expect = vec![0.0f32; n_visible];
        for j in 0..n_visible {
            let mut s = 0.0f32;
            for hh in 0..n_idx_h {
                let mut dot = 0.0f32;
                for i in 0..idx_dim {
                    dot += q_idx[hh * idx_dim + i] * pooled[j * idx_dim + i];
                }
                if dot > 0.0 {
                    s += dot;
                }
            }
            expect[j] = s * inv_sqrt_idx;
        }
        let q = CutileQsa::new();
        let parent = q
            .pool_scores(
                &stream,
                &up(&stream, &q_idx),
                &up(&stream, &pooled),
                n_visible,
                n_idx_h,
                idx_dim,
            )
            .unwrap();
        let out = CutileQsa::prefix_view(&parent, n_visible);
        let got = down(&stream, &out);
        q.ret_arc(parent);
        assert_eq!(got.len(), n_visible);
        let max = got
            .iter()
            .zip(&expect)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max <= 1e-4, "pool_scores max diff {max:.3e}");
    }

    /// The CUDA-graph capture form: the cells selection padded to a
    /// FIXED count with -1 sentinels must match the CPU reference on
    /// the real cells (the sentinel slots contribute nothing; the
    /// split boundaries differ from the exact-length form -- the class
    /// band, not bit-identity, is the gate).
    #[test]
    fn qsa_gather_attn_sentinel_padded_matches_cpu() {
        let (_d, stream) = dev_stream();
        let (n_heads, n_kv, hd, n_cells_total) = (16usize, 2usize, 256usize, 40usize);
        let kv_dim = n_kv * hd;
        let q = rand_vec(n_heads * hd, 61);
        let k_pool = rand_vec(n_cells_total * kv_dim, 62);
        let v_pool = rand_vec(n_cells_total * kv_dim, 63);
        let mut cells: Vec<i32> = (0..n_cells_total as i32).collect();
        cells.retain(|&c| c % 3 != 0);
        let n_real = cells.len();
        let n_fixed = n_cells_total; // padded to the buffer capacity
        let scale = 1.0 / (hd as f32).sqrt();
        let rep = n_heads / n_kv;
        let mut expect = vec![0.0f32; n_heads * hd];
        for hh in 0..n_heads {
            let kh = hh / rep;
            let mut cell_scores = vec![0.0f32; n_real];
            let mut max_s = f32::NEG_INFINITY;
            for (ci, &c) in cells.iter().enumerate() {
                let mut dot = 0.0f32;
                for i in 0..hd {
                    dot += q[hh * hd + i] * k_pool[c as usize * kv_dim + kh * hd + i];
                }
                let sc = dot * scale;
                cell_scores[ci] = sc;
                if sc > max_s {
                    max_s = sc;
                }
            }
            let mut denom = 0.0f32;
            for cs in cell_scores.iter_mut() {
                *cs = (*cs - max_s).exp();
                denom += *cs;
            }
            for i in 0..hd {
                expect[hh * hd + i] = 0.0;
            }
            for (ci, &c) in cells.iter().enumerate() {
                let p = cell_scores[ci] / denom;
                for i in 0..hd {
                    expect[hh * hd + i] += p * v_pool[c as usize * kv_dim + kh * hd + i];
                }
            }
        }
        let mut padded = cells.clone();
        padded.resize(n_fixed, -1);
        let qa = CutileQsa::new();
        let cells_t = up_i32(&stream, &padded);
        let out = qa
            .gather_attn(
                &stream,
                &up(&stream, &q),
                &up(&stream, &k_pool),
                &up(&stream, &v_pool),
                &cells_t,
                n_fixed,
                n_heads,
                hd,
                kv_dim,
                n_kv,
                scale,
            )
            .unwrap();
        let got = down(&stream, &out);
        let max = got
            .iter()
            .zip(&expect)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max <= 1e-4, "gather_attn (padded) max diff {max:.3e}");
    }

    #[test]
    fn qsa_gather_attn_and_sigmoid_mul_match_cpu() {
        let (_d, stream) = dev_stream();
        // 35B class: 16 heads, 2 kv heads, hd 256; a pool of 40 cells,
        // 13 selected (sorted, with dups impossible by construction)
        let (n_heads, n_kv, hd, n_cells_total) = (16usize, 2usize, 256usize, 40usize);
        let kv_dim = n_kv * hd;
        let q = rand_vec(n_heads * hd, 41);
        let k_pool = rand_vec(n_cells_total * kv_dim, 42);
        let v_pool = rand_vec(n_cells_total * kv_dim, 43);
        let mut cells: Vec<i32> = (0..n_cells_total as i32).collect();
        // deterministic "selection": drop every 3rd cell
        cells.retain(|&c| c % 3 != 0);
        let n_cells = cells.len();
        let scale = 1.0 / (hd as f32).sqrt();
        let rep = n_heads / n_kv;
        // CPU reference (the qsa_sublayer two-pass order)
        let mut expect = vec![0.0f32; n_heads * hd];
        for hh in 0..n_heads {
            let kh = hh / rep;
            let mut cell_scores = vec![0.0f32; n_cells];
            let mut max_s = f32::NEG_INFINITY;
            for (ci, &c) in cells.iter().enumerate() {
                let mut dot = 0.0f32;
                for i in 0..hd {
                    dot += q[hh * hd + i] * k_pool[c as usize * kv_dim + kh * hd + i];
                }
                let sc = dot * scale;
                cell_scores[ci] = sc;
                if sc > max_s {
                    max_s = sc;
                }
            }
            let mut denom = 0.0f32;
            for cs in cell_scores.iter_mut() {
                *cs = (*cs - max_s).exp();
                denom += *cs;
            }
            for i in 0..hd {
                expect[hh * hd + i] = 0.0;
            }
            for (ci, &c) in cells.iter().enumerate() {
                let p = cell_scores[ci] / denom;
                for i in 0..hd {
                    expect[hh * hd + i] += p * v_pool[c as usize * kv_dim + kh * hd + i];
                }
            }
        }
        let qa = CutileQsa::new();
        let cells_t = up_i32(&stream, &cells);
        let out = qa
            .gather_attn(
                &stream,
                &up(&stream, &q),
                &up(&stream, &k_pool),
                &up(&stream, &v_pool),
                &cells_t,
                n_cells,
                n_heads,
                hd,
                kv_dim,
                n_kv,
                scale,
            )
            .unwrap();
        let got = down(&stream, &out);
        // online softmax vs two-pass: sum-order class band
        let max = got
            .iter()
            .zip(&expect)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max <= 1e-4, "gather_attn max diff {max:.3e}");

        // sigmoid_mul (fused q|gate source)
        let qfull = rand_vec(2 * n_heads * hd, 44);
        let mut expect2 = got.clone();
        for h in 0..n_heads {
            for i in 0..hd {
                let g = qfull[2 * h * hd + hd + i];
                expect2[h * hd + i] *= sigmoid(g);
            }
        }
        let io = Arc::try_unwrap(out).unwrap();
        let io = qa
            .sigmoid_mul(&stream, io, &up(&stream, &qfull), n_heads, hd)
            .unwrap();
        let got2 = down(&stream, &Arc::new(io));
        let max = got2
            .iter()
            .zip(&expect2)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max <= 1e-5, "sigmoid_mul max diff {max:.3e}");
    }



    /// ignition2 (#23): the scores+topk chain must be stale-scratch
    /// insensitive: pool_scores_cap's output buffer is pooled (cap
    /// class) and the topk's cells output feeds the gather. Dirty the
    /// cap-class buffer with different patterns and demand identical
    /// selected cells.
    #[test]
    fn qsa_scores_topk_stale_scratch_insensitive() {
        use crate::qsa_topk_ptx::QsaTopkPtx;
        let (_d, stream) = dev_stream();
        let (idx_dim, n_idx_h, kpool, top_pools) = (128usize, 4usize, 4usize, 8usize);
        let n_visible = 37usize;
        let cap = 64usize;
        let n_cells_fixed = top_pools * kpool + kpool - 1;
        let qi = rand_vec(n_idx_h * idx_dim, 81);
        let pooled = rand_vec(cap * idx_dim, 82);
        let meta = vec![n_visible as i32, n_visible as i32 - 1];
        let qa = CutileQsa::new();
        let topk = QsaTopkPtx::try_load(&stream).expect("topk ptx");
        let qi_t = up(&stream, &qi);
        let pooled_t = up(&stream, &pooled);
        let meta_t = up_i32(&stream, &meta);
        let cells_t = Arc::new(
            api::zeros::<i32>(&[n_cells_fixed])
                .sync_on(&stream)
                .unwrap(),
        );

        let dirty = |byte: u8| {
            let n = cap;
            let t = qa.take_buf(&stream, n).unwrap();
            unsafe {
                cuda_core::memset_d8_async(t.device_pointer().cu_deviceptr(), byte, n * 4, &stream)
                    .expect("dirty fill failed");
            }
            qa.put_buf(n, t);
        };

        let run = |topk: &QsaTopkPtx| -> Vec<i32> {
            let scores = qa
                .pool_scores_cap(&stream, &qi_t, &pooled_t, cap, n_idx_h, idx_dim)
                .unwrap();
            topk
                .topk(
                    &stream, &cells_t, &scores, &meta_t, n_visible, top_pools, kpool,
                    n_cells_fixed,
                )
                .unwrap();
            qa.ret_arc(scores);
            let cells = cells_t
                .clone()
                .to_host_vec()
                .sync_on(&stream)
                .map_err(|e| e.to_string())
                .unwrap();
            cells
        };

        dirty(0x5A);
        let a = run(&topk);
        dirty(0xC3);
        let b = run(&topk);
        dirty(0x00);
        let c = run(&topk);
        for (name, (x, y)) in [("5A-vs-C3", (&a, &b)), ("5A-vs-00", (&a, &c))] {
            let bad: Vec<(usize, i32, i32)> = x
                .iter()
                .zip(y.iter())
                .enumerate()
                .filter(|(_, (u, v))| u != v)
                .map(|(i, (u, v))| (i, *u, *v))
                .collect();
            assert!(
                bad.is_empty(),
                "scores+topk stale-scratch sensitivity [{name}]: {bad:?}"
            );
        }
    }


    /// ignition2 (#23): pooled scratch handed out by take_buf must be
    /// write-before-read for EVERY consumer. Dirty the pool's buffers
    /// with two different nonzero patterns between calls and demand
    /// bit-identical gather_attn output -- any stale-content read
    /// escapes as a bit diff (the prefill-ignition class).
    #[test]
    fn qsa_gather_attn_stale_scratch_insensitive() {
        let (_d, stream) = dev_stream();
        let (n_heads, n_kv, hd, n_cells_total) = (16usize, 2usize, 256usize, 40usize);
        let kv_dim = n_kv * hd;
        let scale = 1.0 / (hd as f32).sqrt();
        let q = rand_vec(n_heads * hd, 71);
        let k_pool = rand_vec(n_cells_total * kv_dim, 72);
        let v_pool = rand_vec(n_cells_total * kv_dim, 73);
        let mut cells: Vec<i32> = (0..n_cells_total as i32).collect();
        cells.retain(|&c| c % 3 != 0);
        let n_fixed = n_cells_total;
        cells.resize(n_fixed, -1);
        let qa = CutileQsa::new();
        let q_t = up(&stream, &q);
        let k_t = up(&stream, &k_pool);
        let v_t = up(&stream, &v_pool);
        let cells_t = up_i32(&stream, &cells);

        // dirty the pool at the gather's exact size classes. Push order
        // is the reverse of the take order (LIFO): gather takes
        // out(4096), pacc(262144), pm(1024), pl(1024).
        let dirty = |byte: u8| {
            for &(n, cnt) in &[
                (n_heads * 64usize, 2usize), // pm, pl
                (n_heads * 64 * hd, 1usize), // pacc
                (n_heads * hd, 1usize),      // out
            ] {
                for _ in 0..cnt {
                    let t = qa.take_buf(&stream, n).unwrap();
                    unsafe {
                        cuda_core::memset_d8_async(
                            t.device_pointer().cu_deviceptr(),
                            byte,
                            n * 4,
                            &stream,
                        )
                        .expect("dirty fill failed");
                    }
                    qa.put_buf(n, t);
                }
            }
        };

        let run = || -> Vec<f32> {
            let out = qa
                .gather_attn(
                    &stream, &q_t, &k_t, &v_t, &cells_t, n_fixed, n_heads, hd, kv_dim, n_kv,
                    scale,
                )
                .unwrap();
            down(&stream, &out)
        };

        dirty(0x5A);
        let a = run();
        dirty(0xC3);
        let b = run();
        dirty(0x00);
        let c = run();
        for (name, (x, y)) in [("5A-vs-C3", (&a, &b)), ("5A-vs-00", (&a, &c))] {
            let bad: Vec<(usize, f32, f32)> = x
                .iter()
                .zip(y.iter())
                .enumerate()
                .filter(|(_, (u, v))| u.to_bits() != v.to_bits())
                .map(|(i, (u, v))| (i, *u, *v))
                .collect();
            assert!(
                bad.is_empty(),
                "gather_attn stale-scratch sensitivity [{name}]: {} elems differ, first at {} (head {}): {:#?} vs {:#?}",
                bad.len(),
                bad[0].0,
                bad[0].0 / hd,
                bad[0].1,
                bad[0].2
            );
        }
    }

    #[test]
    fn qsa_launch_overhead_probe() {
        let (_d, stream) = dev_stream();
        // 35B shapes: isolate the HOST cost of repeated wrapper calls
        // (the decode-step launch storm attribution).
        let (n_heads, n_kv, hd, idx_dim, n_idx_h) = (16usize, 2usize, 256usize, 128usize, 4usize);
        let q_dim = n_heads * hd;
        let kv_dim = n_kv * hd;
        let src = rand_vec(2 * q_dim, 51);
        let w = rand_vec(hd, 52);
        let src_t = up(&stream, &src);
        let w_t = up(&stream, &w);
        let q = CutileQsa::new();
        // warm-up (site cache + buffer pool)
        for _ in 0..20 {
            let o = q
                .head_rmsnorm(&stream, &src_t, &w_t, n_heads, hd, 1e-5, 2, 0)
                .unwrap();
            q.ret_arc(o);
        }
        let _ = stream.synchronize();
        let n = 300usize;
        let t0 = std::time::Instant::now();
        for _ in 0..n {
            let o = q
                .head_rmsnorm(&stream, &src_t, &w_t, n_heads, hd, 1e-5, 2, 0)
                .unwrap();
            q.ret_arc(o);
        }
        let host_us = t0.elapsed().as_secs_f64() * 1e6 / n as f64;
        let _ = stream.synchronize();
        eprintln!("[qsa-probe] head_rmsnorm host {:.1}us/call", host_us);

        // gather_attn with a 700-cell selection (decode-class)
        let n_cells_total = 700usize;
        let k_pool = rand_vec(n_cells_total * kv_dim, 53);
        let v_pool = rand_vec(n_cells_total * kv_dim, 54);
        let qv = rand_vec(q_dim, 55);
        let cells: Vec<i32> = (0..n_cells_total as i32).collect();
        let cells_t = up_i32(&stream, &cells);
        let k_t = up(&stream, &k_pool);
        let v_t = up(&stream, &v_pool);
        let q_t = up(&stream, &qv);
        let scale = 1.0 / (hd as f32).sqrt();
        for _ in 0..20 {
            let o = q
                .gather_attn(
                    &stream,
                    &q_t,
                    &k_t,
                    &v_t,
                    &cells_t,
                    n_cells_total,
                    n_heads,
                    hd,
                    kv_dim,
                    n_kv,
                    scale,
                )
                .unwrap();
            q.ret_arc(o);
        }
        let _ = stream.synchronize();
        let t0 = std::time::Instant::now();
        for _ in 0..n {
            let o = q
                .gather_attn(
                    &stream,
                    &q_t,
                    &k_t,
                    &v_t,
                    &cells_t,
                    n_cells_total,
                    n_heads,
                    hd,
                    kv_dim,
                    n_kv,
                    scale,
                )
                .unwrap();
            q.ret_arc(o);
        }
        let host_us = t0.elapsed().as_secs_f64() * 1e6 / n as f64;
        let _ = stream.synchronize();
        let wall_us = t0.elapsed().as_secs_f64() * 1e6 / n as f64;
        eprintln!(
            "[qsa-probe] gather_attn(700 cells) host {:.1}us wall {:.1}us/call",
            host_us, wall_us
        );
    }
}

#[cfg(test)]
mod ple_pool_tests {
    use super::*;
    use cutile::prelude::ToHostVec;

    fn dev_stream() -> (Arc<cuda_core::Device>, Arc<Stream>) {
        let device = Arc::new(cuda_core::Device::new(0).expect("cuda device"));
        let stream = device
            .primary_context()
            .expect("ctx")
            .new_stream()
            .expect("stream");
        (device, stream)
    }

    fn up(stream: &Arc<Stream>, v: &[f32]) -> Arc<Tensor<f32>> {
        api::copy_host_vec_to_device(&Arc::new(v.to_vec()))
            .sync_on(stream)
            .map_err(|e| e.to_string())
            .unwrap()
            .into()
    }

    fn up_i32(stream: &Arc<Stream>, v: &[i32]) -> Arc<Tensor<i32>> {
        api::copy_host_vec_to_device(&Arc::new(v.to_vec()))
            .sync_on(stream)
            .map_err(|e| e.to_string())
            .unwrap()
            .into()
    }

    fn rand_vec(n: usize, seed: u64) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let x = (i as u64)
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(seed);
                ((x >> 33) % 2001) as i32 as f32 / 91.0 - 10.0
            })
            .collect()
    }

    /// The pooled-key builder vs the CPU reference (qwen4.rs
    /// qsa_pool_rows for one pool): the mean of the kpool raw rows,
    /// /= kpool, RMSNorm with the indexer_k_norm gamma.
    #[test]
    fn qsa_pool_mean_norm_matches_cpu() {
        let (_d, stream) = dev_stream();
        let (idx_dim, kpool, n_rows) = (128usize, 4usize, 16usize);
        let raw = rand_vec(n_rows * idx_dim, 41);
        let w = rand_vec(idx_dim, 42);
        let eps = 1e-5f32;
        let q = CutileQsa::new();
        for row0 in [0usize, 3, 12] {
            // CPU reference
            let mut row = vec![0.0f32; idx_dim];
            for kk in 0..kpool {
                let src = (row0 + kk) * idx_dim;
                for i in 0..idx_dim {
                    row[i] += raw[src + i];
                }
            }
            for v in row.iter_mut() {
                *v /= kpool as f32;
            }
            let mut sum_sq = 0.0f32;
            for i in 0..idx_dim {
                sum_sq += row[i] * row[i];
            }
            let inv = 1.0 / ((sum_sq / idx_dim as f32 + eps).sqrt());
            for i in 0..idx_dim {
                row[i] = row[i] * inv * w[i];
            }
            let out = up(&stream, &vec![0.0f32; idx_dim]);
            let meta = up_i32(&stream, &[0, 0, row0 as i32, 0]);
            q.pool_mean_norm(
                &stream,
                &up(&stream, &raw),
                &up(&stream, &w),
                &meta,
                &out,
                kpool,
                idx_dim,
                eps,
            )
            .unwrap();
            let got = out
                .to_host_vec()
                .sync_on(&stream)
                .map_err(|e| e.to_string())
                .unwrap();
            let max = got
                .iter()
                .zip(&row)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max <= 1e-5,
                "pool_mean_norm (row0={row0}) max diff {max:.3e}"
            );
        }
    }
}
