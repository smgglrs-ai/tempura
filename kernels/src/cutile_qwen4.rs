//! Qwen4 (qwen4exp) device-resident kernels: the hyper-connection
//! elementwise chain (grouped RMSNorm over the hc streams, the
//! low-rank mixer epilogue, the stream-mean mix, the inject combine,
//! the sigmoid-gated shared-expert add). The device twin of the CPU
//! reference in `engine/src/qwen4.rs` (`hc_mix` / `hc_combine` /
//! `moe_ffn`'s shared expert), op-for-op with the same accumulation
//! order per element.
//!
//! Layouts (host reference): the residual `res_hc` is [m, hc*h]
//! (token-major, stream s, channel i) -- contiguous as [m*hc, h] rows,
//! which is what the row-partitioned kernels here consume. The
//! low-rank mixer's merged down_inject output is [m, lr+hc] (`n_lo`
//! row stride); the inject slice sits at column `lr`.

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

    /// Grouped RMSNorm over the hc residual streams (qwen4 hc_mix /
    /// PLE grouped norms): rows are (t, s) pairs of h; the gamma is
    /// [hc, h] with row s for stream s. Same formula as rmsnorm_fused
    /// (rsqrt(sum/H + eps), x * scale * w). Grid: m*hc programs.
    #[cutile::entry()]
    pub fn q4_hc_norm<const H: i32, const HC: i32>(
        out: &mut Tensor<f32, { [H] }>,
        x: &Tensor<f32, { [-1] }>,
        w: &Tensor<f32, { [-1] }>,
        inv_h: f32,
        eps: f32,
    ) {
        let pid = program_id(0);
        let s = pid % HC;
        let tile_x: Tile<f32, { [H] }> = x.partition(shape![H]).load([pid]);
        let tile_w: Tile<f32, { [H] }> = w.partition(shape![H]).load([s]);
        let sq: Tile<f32, { [H] }> = tile_x * tile_x;
        let sum: Tile<f32, { [] }> = reduce_sum(sq, 0i32);
        let sum_tile: Tile<f32, { [1] }> = sum.reshape(shape![1]);
        let mean_eps =
            sum_tile * broadcast_scalar(inv_h, shape![1]) + broadcast_scalar(eps, shape![1]);
        let scale_tile: Tile<f32, { [1] }> = rsqrt(mean_eps, ftz::Disabled);
        let s_broad: Tile<f32, { [H] }> =
            broadcast_scalar(tile_to_scalar(reduce_sum(scale_tile, 0i32)), shape![H]);
        out.store(tile_x * s_broad * tile_w);
    }

    /// Low-rank mixer epilogue: lo = silu(lo_inject[..lr] * inv_hc).
    /// `src` is the merged [m, n_lo] down_inject output (or the plain
    /// [m, lr] head-mixer down with n_lo == lr). Grid: m programs.
    /// m == 1 ONLY on the merged form (the host wrapper asserts): the
    /// [LR]-block partition cannot express non-aligned row starts
    /// (n_lo = lr + hc is not a multiple of lr in general); prefill
    /// keeps the host-bridged forward (stage-A scope is the decode).
    #[cutile::entry()]
    pub fn q4_hc_lo_silu<const LR: i32>(
        out: &mut Tensor<f32, { [LR] }>,
        src: &Tensor<f32, { [-1] }>,
        row_stride: i32,
        inv_hc: f32,
    ) {
        let pid = program_id(0);
        // partition loads are BLOCK indices: the row's element offset
        // pid*n_lo maps to block pid*n_lo/LR (the host passes the
        // pre-computed block stride; m=1 merged rows sit at block 0).
        let lo: Tile<f32, { [LR] }> = src.partition(shape![LR]).load([pid * row_stride]);
        let scaled: Tile<f32, { [LR] }> = lo * broadcast_scalar(inv_hc, shape![LR]);
        let one: Tile<f32, { [LR] }> = broadcast_scalar(1.0_f32, shape![LR]);
        let neg: Tile<f32, { [LR] }> = broadcast_scalar(-1.0_f32, shape![LR]);
        out.store(scaled / (one + exp(scaled * neg)));
    }

    /// Merged down_inject column-slice extraction at ANY m (the m>1
    /// twin of `q4_hc_lo_silu`): one [C]-tile per program over the
    /// `cols`-wide slice starting at column `col0` of each [n_lo] row.
    /// C must divide n_lo, col0 and cols (the wrapper pins C=4: hc=4,
    /// lr is 4-aligned in every shipped config) so every tile lies in
    /// one row and one slice. `apply_silu` selects the lo slice's
    /// silu(x * inv_hc) vs the inject slice's plain x * inv_hc (the
    /// CPU reference scales the WHOLE merged GEMM output by 1/hc
    /// before the split). Grid: m * cols/C.
    #[cutile::entry()]
    pub fn q4_hc_split_silu<const C: i32>(
        out: &mut Tensor<f32, { [C] }>,
        src: &Tensor<f32, { [-1] }>,
        n_lo: i32,
        col0: i32,
        cols: i32,
        inv_hc: f32,
        apply_silu: i32,
    ) {
        let pid = program_id(0);
        let blocks_per_row = cols / C;
        let t = pid / blocks_per_row;
        let cb = pid % blocks_per_row;
        let src_block = (t * n_lo + col0) / C + cb;
        let x: Tile<f32, { [C] }> = src.partition(shape![C]).load([src_block]);
        let scaled: Tile<f32, { [C] }> = x * broadcast_scalar(inv_hc, shape![C]);
        let one: Tile<f32, { [C] }> = broadcast_scalar(1.0_f32, shape![C]);
        let neg: Tile<f32, { [C] }> = broadcast_scalar(-1.0_f32, shape![C]);
        let silu_v: Tile<f32, { [C] }> = scaled / (one + exp(scaled * neg));
        let flag: Tile<i32, { [C] }> = broadcast_scalar(apply_silu, shape![C]);
        let one_i: Tile<i32, { [C] }> = broadcast_scalar(1, shape![C]);
        let cond: Tile<bool, { [C] }> = eq_tile(flag, one_i);
        let v: Tile<f32, { [C] }> = select(cond, silu_v, scaled);
        out.store(v);
    }

    /// HC mix epilogue: mixed[t] = (sum_s xn[t,s] * sigmoid(gate[t,s]))
    /// * inv_hc. Stream sum in ascending s (the CPU order). Grid: m.
    /// NOTE: partition loads are BLOCK indices -- (t, s) rows are
    /// H-aligned blocks, so stream s of token t is block t*HC + s.
    #[cutile::entry()]
    pub fn q4_hc_mix<const H: i32, const HC: i32>(
        out: &mut Tensor<f32, { [H] }>,
        xn: &Tensor<f32, { [-1] }>,
        gate: &Tensor<f32, { [-1] }>,
        inv_hc: f32,
    ) {
        let pid = program_id(0);
        let one: Tile<f32, { [H] }> = broadcast_scalar(1.0_f32, shape![H]);
        let neg: Tile<f32, { [H] }> = broadcast_scalar(-1.0_f32, shape![H]);
        let mut acc: Tile<f32, { [H] }> = constant(0.0_f32, shape![H]);
        let mut s: i32 = 0;
        while s < HC {
            let xn_s: Tile<f32, { [H] }> = xn.partition(shape![H]).load([pid * HC + s]);
            let g_s: Tile<f32, { [H] }> = gate.partition(shape![H]).load([pid * HC + s]);
            let sig: Tile<f32, { [H] }> = one / (one + exp(g_s * neg));
            acc = acc + xn_s * sig;
            s = s + 1;
        }
        out.store(acc * broadcast_scalar(inv_hc, shape![H]));
    }

    /// HC combine (IN PLACE on `res`): res[t,s] += block[t] *
    /// 2*sigmoid(inject[t*n_lo + lr + s] * inv_hc) -- the merged
    /// down_inject row is scaled 1/hc BEFORE the lo/inject split (the
    /// CPU reference scales the whole GEMM output). `res` rows are
    /// (t, s) pairs of h (the [m*hc, h] view). Grid: m*hc programs.
    #[cutile::entry()]
    pub fn q4_hc_combine<const H: i32, const HC: i32>(
        res: &mut Tensor<f32, { [H] }>,
        block: &Tensor<f32, { [-1] }>,
        inj: &Tensor<f32, { [-1] }>,
        n_lo: i32,
        lr: i32,
        inv_hc: f32,
    ) {
        let pid = program_id(0);
        let t = pid / HC;
        let s = pid % HC;
        let g: Tile<f32, { [1] }> = inj.partition(shape![1]).load([t * n_lo + lr + s]);
        let g: Tile<f32, { [1] }> = g * broadcast_scalar(inv_hc, shape![1]);
        let one: Tile<f32, { [1] }> = broadcast_scalar(1.0_f32, shape![1]);
        let neg: Tile<f32, { [1] }> = broadcast_scalar(-1.0_f32, shape![1]);
        let two: Tile<f32, { [1] }> = broadcast_scalar(2.0_f32, shape![1]);
        let sig: Tile<f32, { [1] }> = one / (one + exp(g * neg));
        let w: Tile<f32, { [1] }> = sig * two;
        let b: Tile<f32, { [H] }> = block.partition(shape![H]).load([t]);
        // `res` is the OUTPUT block view (the host partition) -- read it
        // directly, not through another partition (the gdn_recurrent
        // state pattern).
        let r: Tile<f32, { [H] }> = res.load();
        res.store(r + b * w.broadcast(shape![H]));
    }

    /// Sigmoid-gated shared-expert add (IN PLACE on `io`):
    /// io[t] += sh[t] * sigmoid(gate[t]). Grid: m programs.
    #[cutile::entry()]
    pub fn q4_shared_add<const H: i32>(
        io: &mut Tensor<f32, { [H] }>,
        sh: &Tensor<f32, { [-1] }>,
        gate: &Tensor<f32, { [-1] }>,
    ) {
        let pid = program_id(0);
        let g: Tile<f32, { [1] }> = gate.partition(shape![1]).load([pid]);
        let one: Tile<f32, { [1] }> = broadcast_scalar(1.0_f32, shape![1]);
        let neg: Tile<f32, { [1] }> = broadcast_scalar(-1.0_f32, shape![1]);
        let sig: Tile<f32, { [1] }> = one / (one + exp(g * neg));
        let s_t: Tile<f32, { [H] }> = sh.partition(shape![H]).load([pid]);
        // `io` is the OUTPUT block view -- read it directly.
        let r: Tile<f32, { [H] }> = io.load();
        io.store(r + s_t * sig.broadcast(shape![H]));
    }

    /// Grouped-MoE m=1 combine in ASCENDING-EXPERT order (the host
    /// combine's exact accumulation order, replacing the D2H + host
    /// loop + H2D so the decode step has no per-layer host crossing):
    /// out[j] = sum over the selected slots ordered by sel_e of
    /// sel_w[s] * slots[s*h + j]. Expert ids are distinct (top-k
    /// without replacement), so the r-th smallest is well defined by
    /// strict-threshold scanning. Grid: h/C programs.
    #[cutile::entry()]
    pub fn q4_moe_combine<const C: i32>(
        out: &mut Tensor<f32, { [C] }>,
        slots: &Tensor<f32, { [-1] }>,
        sel_e: &Tensor<i32, { [-1] }>,
        sel_w: &Tensor<f32, { [-1] }>,
        n_used: i32,
        h_blocks: i32,
    ) {
        let pid = program_id(0);
        let ep = sel_e.partition(shape![1]);
        let wp = sel_w.partition(shape![1]);
        let sp = slots.partition(shape![C]);
        let mut acc: Tile<f32, { [C] }> = constant(0.0_f32, shape![C]);
        let mut prev: i32 = -2147483647; // i32::MIN + 1 (below every id)
        let mut r: i32 = 0;
        while r < n_used {
            let mut best: i32 = 2147483647;
            let mut best_s: i32 = -1;
            let mut s: i32 = 0;
            while s < n_used {
                let e_t: Tile<i32, { [1] }> = ep.load([s]);
                let e: i32 = tile_to_scalar(e_t.reshape(shape![]));
                if e > prev && e < best {
                    best = e;
                    best_s = s;
                }
                s = s + 1;
            }
            let w_t: Tile<f32, { [1] }> = wp.load([best_s]);
            let w: f32 = tile_to_scalar(w_t.reshape(shape![]));
            let row: Tile<f32, { [C] }> = sp.load([best_s * h_blocks + pid]);
            acc = acc + row * broadcast_scalar(w, shape![C]);
            prev = best;
            r = r + 1;
        }
        out.store(acc);
    }

    /// PLE stream gate (the device twin of apply_ple's gate loop,
    /// m=1): program s computes sv = <key_n[s], query_n[s]> / sqrt(h),
    /// mag = max(|sv|, 1e-6).sqrt(), g = sigmoid(signum(sv) * mag), and
    /// writes gated[s*h..] = value[..h] * g. Grid: hc programs.
    #[cutile::entry()]
    pub fn q4_ple_gate<const H: i32>(
        out: &mut Tensor<f32, { [H] }>,
        key: &Tensor<f32, { [-1] }>,
        query: &Tensor<f32, { [-1] }>,
        value: &Tensor<f32, { [-1] }>,
        sqrt_h: f32,
    ) {
        let pid = program_id(0);
        let k: Tile<f32, { [H] }> = key.partition(shape![H]).load([pid]);
        let q: Tile<f32, { [H] }> = query.partition(shape![H]).load([pid]);
        let dot: Tile<f32, { [] }> = reduce_sum(k * q, 0i32);
        let dot1: Tile<f32, { [1] }> = dot.reshape(shape![1]);
        // sv = dot / sqrt(h) (the CPU reference's true division)
        let sqrt_t: Tile<f32, { [1] }> = broadcast_scalar(sqrt_h, shape![1]);
        let sv: Tile<f32, { [1] }> = true_div(dot1, sqrt_t);
        // mag = max(|sv|, 1e-6).sqrt()
        let neg_sv: Tile<f32, { [1] }> = sv * broadcast_scalar(-1.0_f32, shape![1]);
        let abs_sv: Tile<f32, { [1] }> = max_tile(sv, neg_sv);
        let floor_t: Tile<f32, { [1] }> = broadcast_scalar(1e-6_f32, shape![1]);
        let clamped: Tile<f32, { [1] }> = max_tile(abs_sv, floor_t);
        let mag: Tile<f32, { [1] }> = sqrt(clamped, rounding::NearestEven, ftz::Disabled);
        // signum(sv)
        let zero: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
        let one: Tile<f32, { [1] }> = broadcast_scalar(1.0_f32, shape![1]);
        let neg: Tile<f32, { [1] }> = broadcast_scalar(-1.0_f32, shape![1]);
        let pos_sel: Tile<f32, { [1] }> = select(gt_tile(sv, zero), one, zero);
        let sgn: Tile<f32, { [1] }> = select(lt_tile(sv, zero), neg, pos_sel);
        // g = sigmoid(sgn * mag)
        let sig: Tile<f32, { [1] }> = one / (one + exp(sgn * mag * neg));
        let v: Tile<f32, { [H] }> = value.partition(shape![H]).load([0]);
        out.store(v * sig.broadcast(shape![H]));
    }

    /// PLE dilated causal depthwise conv + residual add, m=1 (the
    /// device twin of apply_ple's tail): program owns an [H] channel
    /// block of the hc_dim channels. conv:
    /// out[c] = silu(sum_k w[k,c] * x[c, -(KERN-1-k)*DIL]) where the
    /// k=KERN-1 tap reads the CURRENT normed row (one past the hist
    /// buffer); res[c] += gated[c] + silu(conv). The history SHIFT is
    /// two plain D2D copies issued by the host (hist is a ping-pong
    /// pair -- no read/write overlap). `conv_w` is the TRANSPOSED
    /// [KERN, hc_dim] layout. Grid: hc.
    #[cutile::entry()]
    pub fn q4_ple_conv_res<const H: i32>(
        res: &mut Tensor<f32, { [H] }>,
        gated: &Tensor<f32, { [-1] }>,
        gated_n: &Tensor<f32, { [-1] }>,
        conv_w: &Tensor<f32, { [-1] }>,
        hist_in: &Tensor<f32, { [-1] }>,
        blocks: i32,
        kern: i32,
        dil: i32,
    ) {
        let pid = program_id(0);
        let hist: i32 = (kern - 1) * dil;
        let w_part = conv_w.partition(shape![H]);
        let in_part = hist_in.partition(shape![H]);
        let mut acc: Tile<f32, { [H] }> = constant(0.0_f32, shape![H]);
        let mut k: i32 = 0;
        while k < kern - 1 {
            let row: i32 = hist - (kern - 1 - k) * dil;
            let w_t: Tile<f32, { [H] }> = w_part.load([k * blocks + pid]);
            let x_t: Tile<f32, { [H] }> = in_part.load([row * blocks + pid]);
            acc = acc + w_t * x_t;
            k = k + 1;
        }
        // the k == KERN-1 tap reads the current (normed) row
        let w_last: Tile<f32, { [H] }> = w_part.load([(kern - 1) * blocks + pid]);
        let cur: Tile<f32, { [H] }> = gated_n.partition(shape![H]).load([pid]);
        acc = acc + w_last * cur;
        // silu(acc) = acc / (1 + exp(-acc))
        let one: Tile<f32, { [H] }> = broadcast_scalar(1.0_f32, shape![H]);
        let neg: Tile<f32, { [H] }> = broadcast_scalar(-1.0_f32, shape![H]);
        let silu_t: Tile<f32, { [H] }> = true_div(acc, one + exp(acc * neg));
        // res += gated + silu(conv)
        let g_t: Tile<f32, { [H] }> = gated.partition(shape![H]).load([pid]);
        let r: Tile<f32, { [H] }> = res.load();
        res.store(r + g_t + silu_t);
    }
}

fn err(e: impl std::fmt::Display) -> KernelError {
    KernelError::InvalidConfig(e.to_string())
}

/// Host launcher with a size-keyed LIFO buffer pool (the CutileDeltaNet
/// discipline: single-stream ordering makes pooled reuse safe; the pool
/// keeps addresses stable across steps).
///
/// SIZE CLASSES ARE THE pow2 LADDER of the request (issue #24, the
/// qwen4oom round's ragged-prefill-m follow-up): a request for n pops a
/// next_pow2(n)-sized OWNING anchor and hands out a non-owning [n] view
/// of it (reshape cannot shrink, so the view wraps the anchor's pointer).
/// Ragged prefill m therefore collapses onto the ladder rungs -- the
/// retained classes are bounded by the rung count, not the distinct-m
/// count (the c=40 stress run's ~1 GB per few hundred sessions). The
/// launch grids come from the [n] views, so numerics are unchanged.
pub struct CutileQwen4 {
    bufs: RefCell<HashMap<usize, Vec<Tensor<f32>>>>,
    /// In-flight anchors keyed by the handed-out view's device pointer:
    /// `ret` recovers the owner and pushes it back onto its class stack.
    /// A pointer absent here on put is a capture-path raw view (never
    /// freed, never re-pooled) or a foreign tensor -- dropped either way
    /// (`ret` is an ownership transfer).
    in_use: RefCell<HashMap<usize, Tensor<f32>>>,
}

unsafe impl Send for CutileQwen4 {}
unsafe impl Sync for CutileQwen4 {}

impl Default for CutileQwen4 {
    fn default() -> Self {
        Self::new()
    }
}

impl CutileQwen4 {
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
                        "q4",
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
                    let ctx = stream.context();
                    let ptr = unsafe { cuda_core::memory::malloc_sync(n * 4) }.map_err(err)?;
                    crate::pool_poison::poison_fill("q4", "raw", n, ptr, stream);
                    crate::pool_dbg::log(
                        "q4",
                        "alloc-raw (never re-pooled)",
                        ptr as usize,
                        n,
                        std::panic::Location::caller(),
                    );
                    let t: Tensor<f32> = unsafe {
                        Tensor::<f32>::borrow_raw_parts(ptr, ctx.clone(), vec![n as i32], vec![1])
                    };
                    return Ok(t);
                }
                (
                    api::zeros::<f32>(&[class]).sync_on(stream).map_err(err)?,
                    "fresh",
                )
            }
        };
        let ptr = owner.device_pointer().cu_deviceptr();
        crate::pool_poison::poison_fill("q4", kind, n, ptr, stream);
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
                    "q4",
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
                    "q4 pool: take_buf stale-insert at ptr {ptr:#x} (n={n}) -- the in-flight anchor would be dropped mid-use; pool protocol violation"
                );
            }
            iu.insert(ptr as usize, owner);
        }
        crate::pool_dbg::log(
            "q4",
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
                "q4",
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
                crate::pool_dbg::log("q4", "put-hit (owner recovered+pooled)", ptr, n, at);
                let class = owner.size();
                self.bufs.borrow_mut().entry(class).or_default().push(owner);
            }
            None => {
                crate::pool_dbg::log(
                    "q4",
                    "put-miss (raw view or foreign -- dropped)",
                    ptr,
                    n,
                    at,
                );
            }
        }
    }

    /// An Arc-wrapped pooled output buffer (the qwen4 resident path's
    /// GEMV-output copies: the kpar GEMVs reuse an INTERNAL output
    /// buffer across calls, so any output retained past the next GEMV
    /// must be copied into a buffer this path owns).
    pub fn out_buf(&self, stream: &Arc<Stream>, n: usize) -> Result<Arc<Tensor<f32>>> {
        Ok(Arc::new(self.take_buf(stream, n)?))
    }

    /// Grouped-MoE m=1 combine on device (ascending-expert order, the
    /// host combine's exact accumulation order): out [h] =
    /// sum_{s ordered by sel_e} sel_w[s] * slots[s*h ..]. `slots`
    /// [n_used*h]; `sel_e`/`sel_w` [n_used]. Returns out (pooled).
    pub fn moe_combine(
        &self,
        stream: &Arc<Stream>,
        slots: &Arc<Tensor<f32>>,
        sel_e: &Arc<Tensor<i32>>,
        sel_w: &Arc<Tensor<f32>>,
        n_used: usize,
        h: usize,
    ) -> Result<Arc<Tensor<f32>>> {
        if slots.size() < n_used * h || sel_e.size() < n_used || sel_w.size() < n_used {
            return Err(KernelError::DimensionMismatch {
                expected: n_used * h,
                got: slots.size(),
            });
        }
        // C must divide h (partition blocks are C-wide).
        let c = if h % 256 == 0 {
            256
        } else if h % 128 == 0 {
            128
        } else if h % 64 == 0 {
            64
        } else {
            32
        };
        let h_blocks = h / c;
        let out = self.take_buf(stream, h)?;
        let slots_f: Arc<Tensor<f32>> = slots.reshape(&[n_used * h]).map_err(err)?.into();
        let (out_p, _, _, _, _, _) = unsafe {
            kernels::q4_moe_combine(
                out.partition([c]),
                slots_f.clone(),
                sel_e.clone(),
                sel_w.clone(),
                n_used as i32,
                h_blocks as i32,
            )
            .generics(vec![c.to_string()])
            .async_on(stream)
            .map_err(err)?
        };
        Ok(Arc::new(out_p.unpartition()))
    }

    /// PLE stream gate (see `q4_ple_gate`): `key`/`query` [hc*h]
    /// (normed), `value` [h]; returns gated [hc*h] (pooled). m=1.
    pub fn ple_gate(
        &self,
        stream: &Arc<Stream>,
        key: &Arc<Tensor<f32>>,
        query: &Arc<Tensor<f32>>,
        value: &Arc<Tensor<f32>>,
        h: usize,
        hc: usize,
    ) -> Result<Arc<Tensor<f32>>> {
        let n = hc * h;
        if key.size() < n || query.size() < n || value.size() < h {
            return Err(KernelError::DimensionMismatch {
                expected: n,
                got: key.size(),
            });
        }
        let out = self.take_buf(stream, n)?;
        let key_f: Arc<Tensor<f32>> = key.reshape(&[n]).map_err(err)?.into();
        let query_f: Arc<Tensor<f32>> = query.reshape(&[n]).map_err(err)?.into();
        let value_f: Arc<Tensor<f32>> = value.reshape(&[h]).map_err(err)?.into();
        let (out_p, _, _, _, _) = unsafe {
            kernels::q4_ple_gate(
                out.partition([h]),
                key_f.clone(),
                query_f.clone(),
                value_f.clone(),
                (h as f32).sqrt(),
            )
            .generics(vec![h.to_string()])
            .async_on(stream)
            .map_err(err)?
        };
        Ok(Arc::new(out_p.unpartition()))
    }

    /// PLE conv + residual add (see `q4_ple_conv_res`), IN PLACE on
    /// `res` [hc*h] (a persistent cell): gated [hc*h], gated_n [hc*h]
    /// (the conv input), conv_w the TRANSPOSED [KERN, hc_dim] weights,
    /// hist_in [hist*hc_dim] the ping-pong READ buffer. m=1. The
    /// history SHIFT (into the other ping-pong buffer) is the caller's
    /// two D2D copies.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_conv_res(
        &self,
        stream: &Arc<Stream>,
        res: Tensor<f32>,
        gated: &Arc<Tensor<f32>>,
        gated_n: &Arc<Tensor<f32>>,
        conv_w: &Arc<Tensor<f32>>,
        hist_in: &Arc<Tensor<f32>>,
        h: usize,
        hc: usize,
        kern: usize,
        dil: usize,
    ) -> Result<Tensor<f32>> {
        let hc_dim = hc * h;
        let hist = (kern - 1) * dil;
        debug_assert_eq!(res.size(), hc_dim);
        if gated.size() < hc_dim
            || gated_n.size() < hc_dim
            || conv_w.size() < kern * hc_dim
            || hist_in.size() < hist * hc_dim
        {
            return Err(KernelError::DimensionMismatch {
                expected: hc_dim,
                got: res.size(),
            });
        }
        let gated_f: Arc<Tensor<f32>> = gated.reshape(&[hc_dim]).map_err(err)?.into();
        let gated_n_f: Arc<Tensor<f32>> = gated_n.reshape(&[hc_dim]).map_err(err)?.into();
        let conv_w_f: Arc<Tensor<f32>> = conv_w.reshape(&[conv_w.size()]).map_err(err)?.into();
        let hist_f: Arc<Tensor<f32>> = hist_in.reshape(&[hist_in.size()]).map_err(err)?.into();
        let (res_p, _, _, _, _, _, _, _) = unsafe {
            kernels::q4_ple_conv_res(
                res.partition([h]),
                gated_f.clone(),
                gated_n_f.clone(),
                conv_w_f.clone(),
                hist_f.clone(),
                hc as i32,
                kern as i32,
                dil as i32,
            )
            .generics(vec![h.to_string()])
            .async_on(stream)
            .map_err(err)?
        };
        Ok(res_p.unpartition())
    }

    /// Instrumentation (TEMPURA_Q4_POOL_STATS): (size classes, pooled
    /// buffers, pooled bytes) currently retained by this LIFO pool.
    /// The size classes are the pow2 ladder keys (q4_prefill_m_key /
    /// issue #24); `in_use` buffers (handed out, not yet ret'd) are not
    /// counted here -- the idle-retention curve.
    pub fn pool_stats(&self) -> (usize, usize, u64) {
        let b = self.bufs.borrow();
        let n: usize = b.values().map(|v| v.len()).sum();
        let bytes: u64 = b.iter().map(|(k, v)| *k as u64 * v.len() as u64 * 4).sum();
        (b.len(), n, bytes)
    }

    /// Grouped RMSNorm over the hc streams: `x` [m*hc*h] (rows (t,s)),
    /// `w` [hc*h]. Returns xn [m*hc*h] (pooled).
    pub fn hc_norm(
        &self,
        stream: &Arc<Stream>,
        x: &Arc<Tensor<f32>>,
        w: &Arc<Tensor<f32>>,
        m: usize,
        h: usize,
        hc: usize,
        eps: f32,
    ) -> Result<Arc<Tensor<f32>>> {
        let n = m * hc * h;
        if x.size() < n || w.size() < hc * h {
            return Err(KernelError::DimensionMismatch {
                expected: n,
                got: x.size(),
            });
        }
        let out = self.take_buf(stream, n)?;
        let xf: Arc<Tensor<f32>> = x.reshape(&[n]).map_err(err)?.into();
        let (out_p, _, _, _, _) = unsafe {
            kernels::q4_hc_norm(
                out.partition([h]),
                xf.clone(),
                w.clone(),
                1.0 / h as f32,
                eps,
            )
            .generics(vec![h.to_string(), hc.to_string()])
            .async_on(stream)
            .map_err(err)?
        };
        let out = Arc::new(out_p.unpartition());
        Ok(out)
    }

    /// Low-rank mixer epilogue: lo = silu(src[..lr] * inv_hc).
    /// `src` [m, n_lo]; returns lo [m*lr] (pooled).
    pub fn lo_silu(
        &self,
        stream: &Arc<Stream>,
        src: &Arc<Tensor<f32>>,
        m: usize,
        lr: usize,
        hc: usize,
        n_lo: usize,
    ) -> Result<Arc<Tensor<f32>>> {
        let n = m * lr;
        if src.size() < m * n_lo {
            return Err(KernelError::DimensionMismatch {
                expected: m * n_lo,
                got: src.size(),
            });
        }
        if n_lo != lr {
            assert_eq!(
                m, 1,
                "q4_hc_lo_silu: merged down_inject rows are m=1 only (stage A)"
            );
        }
        // block stride between consecutive rows' [LR] prefixes
        let row_stride = if n_lo % lr == 0 {
            (n_lo / lr) as i32
        } else {
            1 // m == 1 (asserted above): every row's prefix is block 0
        };
        let out = self.take_buf(stream, n)?;
        // NO reshape: the pooled GEMM output may be capacity-larger than
        // m*n_lo (packed rows at stride n_lo) -- the kernels read the
        // valid prefix by flat block index.
        let srcf: Arc<Tensor<f32>> = src.clone();
        let (out_p, _, _, _) = unsafe {
            kernels::q4_hc_lo_silu(
                out.partition([lr]),
                srcf.clone(),
                row_stride,
                1.0 / hc as f32,
            )
            .generics(vec![lr.to_string()])
            .async_on(stream)
            .map_err(err)?
        };
        Ok(Arc::new(out_p.unpartition()))
    }

    /// The m>1 merged down_inject split: lo = silu(src[..lr] * inv_hc),
    /// inject = src[lr..lr+hc] * inv_hc, from the [m, n_lo] GEMM output
    /// (packed rows). Returns (lo [m*lr], inject [m*hc]) (pooled).
    pub fn split_silu(
        &self,
        stream: &Arc<Stream>,
        src: &Arc<Tensor<f32>>,
        m: usize,
        lr: usize,
        hc: usize,
        n_lo: usize,
    ) -> Result<(Arc<Tensor<f32>>, Arc<Tensor<f32>>)> {
        const C: usize = 4;
        if src.size() < m * n_lo || n_lo != lr + hc {
            return Err(KernelError::DimensionMismatch {
                expected: m * n_lo,
                got: src.size(),
            });
        }
        if n_lo % C != 0 || lr % C != 0 || hc % C != 0 {
            return Err(KernelError::InvalidConfig(format!(
                "split_silu: n_lo {n_lo}, lr {lr}, hc {hc} must be {C}-aligned"
            )));
        }
        let lo = self.take_buf(stream, m * lr)?;
        let inj = self.take_buf(stream, m * hc)?;
        // NO reshape (capacity-sized pooled GEMM outputs -- see lo_silu)
        let srcf: Arc<Tensor<f32>> = src.clone();
        let inv_hc = 1.0 / hc as f32;
        let (lo_p, _, _, _, _, _, _) = unsafe {
            kernels::q4_hc_split_silu(
                lo.partition([C]),
                srcf.clone(),
                n_lo as i32,
                0,
                lr as i32,
                inv_hc,
                1,
            )
            .generics(vec![C.to_string()])
            .async_on(stream)
            .map_err(err)?
        };
        let (inj_p, _, _, _, _, _, _) = unsafe {
            kernels::q4_hc_split_silu(
                inj.partition([C]),
                srcf,
                n_lo as i32,
                lr as i32,
                hc as i32,
                inv_hc,
                0,
            )
            .generics(vec![C.to_string()])
            .async_on(stream)
            .map_err(err)?
        };
        Ok((
            Arc::new(lo_p.unpartition().reshape(&[m * lr]).map_err(err)?),
            Arc::new(inj_p.unpartition().reshape(&[m * hc]).map_err(err)?),
        ))
    }

    /// HC mix epilogue: mixed = mean_s(xn * sigmoid(gate)) [m*h]
    /// (pooled).
    pub fn hc_mix(
        &self,
        stream: &Arc<Stream>,
        xn: &Arc<Tensor<f32>>,
        gate: &Arc<Tensor<f32>>,
        m: usize,
        h: usize,
        hc: usize,
    ) -> Result<Arc<Tensor<f32>>> {
        let hc_dim = hc * h;
        let n = m * h;
        if xn.size() < m * hc_dim || gate.size() < m * hc_dim {
            return Err(KernelError::DimensionMismatch {
                expected: m * hc_dim,
                got: xn.size().min(gate.size()),
            });
        }
        let out = self.take_buf(stream, n)?;
        // NO reshapes (capacity-sized pooled GEMM outputs)
        let xnf: Arc<Tensor<f32>> = xn.clone();
        let gf: Arc<Tensor<f32>> = gate.clone();
        let (out_p, _, _, _) = unsafe {
            kernels::q4_hc_mix(out.partition([h]), xnf.clone(), gf.clone(), 1.0 / hc as f32)
                .generics(vec![h.to_string(), hc.to_string()])
                .async_on(stream)
                .map_err(err)?
        };
        Ok(Arc::new(out_p.unpartition()))
    }

    /// HC combine IN PLACE on `res` (an owned [m*hc*h] tensor):
    /// res[t,s] += block[t] * 2*sigmoid(inject[t, s]). Returns `res`.
    pub fn hc_combine(
        &self,
        stream: &Arc<Stream>,
        res: Tensor<f32>,
        block: &Arc<Tensor<f32>>,
        inj: &Arc<Tensor<f32>>,
        m: usize,
        h: usize,
        hc: usize,
        n_lo: usize,
        lr: usize,
    ) -> Result<Tensor<f32>> {
        let n = m * hc * h;
        debug_assert_eq!(res.size(), n);
        if block.size() < m * h || inj.size() < m * n_lo {
            return Err(KernelError::DimensionMismatch {
                expected: m * n_lo,
                got: inj.size().min(block.size() * n_lo / h),
            });
        }
        let blockf: Arc<Tensor<f32>> = block.reshape(&[m * h]).map_err(err)?.into();
        let injf: Arc<Tensor<f32>> = inj.reshape(&[m * n_lo]).map_err(err)?.into();
        let (res_p, _, _, _, _, _) = unsafe {
            kernels::q4_hc_combine(
                res.partition([h]),
                blockf.clone(),
                injf.clone(),
                n_lo as i32,
                lr as i32,
                1.0 / hc as f32,
            )
            .generics(vec![h.to_string(), hc.to_string()])
            .async_on(stream)
            .map_err(err)?
        };
        Ok(res_p.unpartition())
    }

    /// Sigmoid-gated shared-expert add IN PLACE on `io` [m*h]:
    /// io[t] += sh[t] * sigmoid(gate[t]). Returns `io`.
    pub fn shared_add(
        &self,
        stream: &Arc<Stream>,
        io: Tensor<f32>,
        sh: &Arc<Tensor<f32>>,
        gate: &Arc<Tensor<f32>>,
        m: usize,
        h: usize,
    ) -> Result<Tensor<f32>> {
        debug_assert_eq!(io.size(), m * h);
        let shf: Arc<Tensor<f32>> = sh.reshape(&[m * h]).map_err(err)?.into();
        let gatef: Arc<Tensor<f32>> = gate.reshape(&[m]).map_err(err)?.into();
        let (io_p, _, _) = unsafe {
            kernels::q4_shared_add(io.partition([h]), shf.clone(), gatef.clone())
                .generics(vec![h.to_string()])
                .async_on(stream)
                .map_err(err)?
        };
        Ok(io_p.unpartition())
    }

    /// Return a pooled buffer once every consumer launch has been
    /// issued (stream-ordered).
    #[track_caller]
    pub fn ret(&self, t: Tensor<f32>) {
        let n = t.size();
        self.put_buf(n, t);
    }

    /// Reclaim an Arc-wrapped pooled buffer (no-op when other Arc
    /// holders keep it alive).
    #[track_caller]
    pub fn ret_arc(&self, t: Arc<Tensor<f32>>) {
        if crate::pool_dbg::on() {
            let sc = Arc::strong_count(&t);
            crate::pool_dbg::log(
                "q4",
                &format!("ret_arc sc={sc}"),
                t.device_pointer().cu_deviceptr() as usize,
                t.size(),
                std::panic::Location::caller(),
            );
        }
        match Arc::try_unwrap(t) {
            Ok(t) => self.ret(t),
            Err(t) => {
                if crate::pool_dbg::on() {
                    let sc = Arc::strong_count(&t);
                    crate::pool_dbg::log(
                        "q4",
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
    /// `extra` FREE buffers (the CUDA-graph capture pass holds some
    /// buffers the eager ret discipline returns -- the break-meta
    /// Arcs, the logits buffer; a mid-capture take miss is a synced
    /// alloc, which is capture-illegal). DEPTH-BOUNDED, not additive:
    /// a class already at depth >= `extra` gets NOTHING (the
    /// 2026-12-09 multi-session OOM: the additive form grew the pools
    /// ~340 MB per session capture -- sessions dropped, the size
    /// classes never shrank, the engine OOM-panicked at ~6-8 sessions;
    /// a take miss past the target still falls back to the
    /// capture-legal raw alloc, so under-supply degrades, never
    /// fails). Called before begin_capture.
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
                    .expect("CutileQwen4::deepen_pool: alloc failed");
                crate::pool_dbg::log(
                    "q4",
                    "deepen-push",
                    t.device_pointer().cu_deviceptr() as usize,
                    n,
                    std::panic::Location::caller(),
                );
                self.bufs.borrow_mut().entry(n).or_default().push(t);
            }
        }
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

    /// deepen_pool is DEPTH-BOUNDED: repeated captures must not grow
    /// the pool past the target depth (the multi-session OOM: the
    /// additive form retained ~340 MB per session capture forever).
    #[test]
    fn q4_deepen_pool_is_depth_bounded() {
        let (_d, stream) = dev_stream();
        let p = CutileQwen4::new();
        // seed one size class the way an eager step would (take + ret --
        // a foreign tensor's ret is an ownership transfer, not a pool
        // insert, under the anchor pool)
        let seed = p.take_buf(&stream, 64).unwrap();
        p.ret(seed);
        p.deepen_pool(&stream, 6);
        let (classes, bufs, _) = p.pool_stats();
        assert_eq!(classes, 1);
        assert_eq!(bufs, 6);
        // a second session's capture: NOTHING added
        p.deepen_pool(&stream, 6);
        let (_, bufs2, _) = p.pool_stats();
        assert_eq!(bufs2, 6);
        // a failed capture's unwind dropped buffers: re-topped, not
        // stacked
        p.deepen_pool(&stream, 6);
        let (_, bufs3, _) = p.pool_stats();
        assert_eq!(bufs3, 6);
    }

    /// Issue #24: the pool's size classes are the pow2 LADDER of the
    /// request (the ragged-prefill-m collapse). One rung anchor serves
    /// every request size inside the rung; the handed-out buffer is a
    /// non-owning [n] view of the anchor (reshape cannot shrink), and
    /// concurrent takes hand out DISTINCT anchors (LIFO exclusivity).
    #[test]
    fn q4_pool_pow2_ladder_collapse() {
        let (_d, stream) = dev_stream();
        let p = CutileQwen4::new();
        // 32 ragged request sizes inside ONE rung (m*64 for m in 33..=64
        // spans 2112..4096 elements -- all ladder to class 4096): one
        // anchor recycles for the whole run.
        let mut seen_ptrs = std::collections::HashSet::new();
        for m in 33..=64usize {
            let n = m * 64;
            let t = p.take_buf(&stream, n).unwrap();
            assert_eq!(t.size(), n, "the view carries the requested size");
            seen_ptrs.insert(t.device_pointer().cu_deviceptr());
            p.ret(t);
        }
        assert_eq!(
            seen_ptrs.len(),
            1,
            "sequential take/ret must recycle one anchor across the rung"
        );
        let (classes, bufs, bytes) = p.pool_stats();
        assert_eq!(classes, 1, "one rung class for the whole ragged run");
        assert_eq!(bufs, 1, "one anchor serves every size in the rung");
        assert_eq!(bytes, 4096 * 4);

        // exclusivity: two concurrent takes of the SAME size hand out
        // distinct anchors.
        let a = p.take_buf(&stream, 4_096).unwrap();
        let b = p.take_buf(&stream, 3_100).unwrap();
        assert_ne!(
            a.device_pointer().cu_deviceptr(),
            b.device_pointer().cu_deviceptr(),
            "concurrent takes must not alias"
        );
        // the views stay within their anchors: writing a's full extent
        // and b's full extent must not race (verified by distinct ptrs).
        p.ret(a);
        p.ret(b);

        // a request BELOW the smallest anchor still gets a view of a
        // fresh rung anchor; ret returns it.
        let small = p.take_buf(&stream, 100).unwrap();
        assert_eq!(small.size(), 100);
        p.ret(small);

        // deepen stays depth-bounded per class under the ladder keys.
        p.deepen_pool(&stream, 2);
        let (classes2, _, _) = p.pool_stats();
        assert_eq!(classes2, 2); // class 4096 + class next_pow2(100)=128
    }

    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    /// CUDA-graph capture legality probe: the qwen4 elementwise chain
    /// (hc_norm -> lo_silu -> hc_mix -> hc_combine, with the pool rets
    /// between launches) must capture and end cleanly (the pool-depth
    /// discipline: a take miss is a synced alloc, capture-illegal).
    #[test]
    fn q4_elementwise_capture_legal() {
        let (_d, stream) = dev_stream();
        let (m, h, hc, lr) = (1usize, 256usize, 4usize, 128usize);
        let n_lo = lr + hc;
        let q = CutileQwen4::new();
        let x = up(&stream, &rand_vec(m * hc * h, 91));
        let w = up(&stream, &rand_vec(hc * h, 92));
        let src = up(&stream, &rand_vec(m * n_lo, 93));
        let inj = up(&stream, &rand_vec(m * n_lo, 94));
        let block = up(&stream, &rand_vec(m * h, 95));
        let gate = up(&stream, &rand_vec(m * hc * h, 97));
        let eps = 1e-5f32;

        // eager reference (JIT + pool warm-up)
        let xn = q.hc_norm(&stream, &x, &w, m, h, hc, eps).unwrap();
        let lo = q.lo_silu(&stream, &src, m, lr, hc, n_lo).unwrap();
        let mixed = q.hc_mix(&stream, &xn, &gate, m, h, hc).unwrap();
        q.ret_arc(xn);
        q.ret_arc(lo);
        q.ret_arc(mixed);

        // the combine's residual buffer is allocated OUTSIDE the capture
        let res_buf = api::copy_host_vec_to_device(&Arc::new(rand_vec(m * hc * h, 99)))
            .sync_on(&stream)
            .map_err(|e| e.to_string())
            .unwrap();

        let relaxed = cuda_core::sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_RELAXED;
        unsafe { stream.begin_capture(relaxed) }.expect("begin_capture");
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let xn = q.hc_norm(&stream, &x, &w, m, h, hc, eps).unwrap();
            let lo = q.lo_silu(&stream, &src, m, lr, hc, n_lo).unwrap();
            let mixed = q.hc_mix(&stream, &xn, &gate, m, h, hc).unwrap();
            q.ret_arc(xn);
            q.ret_arc(lo);
            q.ret_arc(mixed);
            let _ = q
                .hc_combine(&stream, res_buf, &block, &inj, m, h, hc, n_lo, lr)
                .unwrap();
        }));
        let ended = matches!(unsafe { stream.end_capture() }, Ok(_));
        assert!(panicked.is_ok(), "a launch panicked under capture");
        assert!(ended, "end_capture failed");
        stream.synchronize().ok();
    }

    /// The grouped-MoE combine: ascending-expert accumulation order
    /// (the host loop it replaces), exact per element up to the JIT's
    /// mul/add-vs-fma ulp class.
    #[test]
    fn q4_moe_combine_matches_host_ascending_order() {
        let (_d, stream) = dev_stream();
        let (n_used, h) = (8usize, 256usize);
        let slots = rand_vec(n_used * h, 71);
        // sel_e: a shuffled distinct-id selection (NOT slot order --
        // the kernel must sort by id, not accumulate in slot order).
        let sel_e: Vec<i32> = [5, 0, 7, 2, 6, 1, 4, 3].to_vec();
        let sel_w = rand_vec(n_used, 72);
        let mut order: Vec<usize> = (0..n_used).collect();
        order.sort_by_key(|&s| sel_e[s]);
        let mut expect = vec![0.0f32; h];
        for s in order {
            let w = sel_w[s];
            for (o, v) in expect.iter_mut().zip(&slots[s * h..(s + 1) * h]) {
                *o += w * v;
            }
        }
        let q = CutileQwen4::new();
        let out = q
            .moe_combine(
                &stream,
                &up(&stream, &slots),
                &api::copy_host_vec_to_device(&Arc::new(sel_e.clone()))
                    .sync_on(&stream)
                    .map_err(|e| e.to_string())
                    .unwrap()
                    .into(),
                &up(&stream, &sel_w),
                n_used,
                h,
            )
            .unwrap();
        let got = down(&stream, &out);
        let max = got
            .iter()
            .zip(&expect)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max <= 1e-5 * h as f32,
            "moe_combine max diff {max:.3e} (h={h})"
        );
        // and a non-multiple-of-256 h (the C fallback)
        let (n_used, h) = (4usize, 192usize);
        let slots = rand_vec(n_used * h, 73);
        let sel_e: Vec<i32> = [3, 1, 0, 2].to_vec();
        let sel_w = rand_vec(n_used, 74);
        let mut order: Vec<usize> = (0..n_used).collect();
        order.sort_by_key(|&s| sel_e[s]);
        let mut expect = vec![0.0f32; h];
        for s in order {
            let w = sel_w[s];
            for (o, v) in expect.iter_mut().zip(&slots[s * h..(s + 1) * h]) {
                *o += w * v;
            }
        }
        let out = q
            .moe_combine(
                &stream,
                &up(&stream, &slots),
                &api::copy_host_vec_to_device(&Arc::new(sel_e.clone()))
                    .sync_on(&stream)
                    .map_err(|e| e.to_string())
                    .unwrap()
                    .into(),
                &up(&stream, &sel_w),
                n_used,
                h,
            )
            .unwrap();
        let got = down(&stream, &out);
        let max = got
            .iter()
            .zip(&expect)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max <= 1e-5 * h as f32,
            "moe_combine (h=192) max diff {max:.3e}"
        );
    }

    #[test]
    fn q4_hc_norm_matches_cpu() {
        let (_d, stream) = dev_stream();
        let (m, h, hc) = (3usize, 64usize, 4usize);
        let x = rand_vec(m * hc * h, 11);
        let w = rand_vec(hc * h, 12);
        let eps = 1e-5f32;
        let mut expect = x.clone();
        for r in 0..m * hc {
            let off = r * h;
            let mut sum_sq = 0.0f32;
            for v in &x[off..off + h] {
                sum_sq += v * v;
            }
            let inv = 1.0 / ((sum_sq / h as f32 + eps).sqrt());
            let s = r % hc;
            for i in 0..h {
                expect[off + i] = x[off + i] * inv * w[s * h + i];
            }
        }
        let q = CutileQwen4::new();
        let out = q
            .hc_norm(&stream, &up(&stream, &x), &up(&stream, &w), m, h, hc, eps)
            .unwrap();
        let got = down(&stream, &out);
        let max = got
            .iter()
            .zip(&expect)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max <= 1e-5, "hc_norm max diff {max:.3e}");
    }

    #[test]
    fn q4_hc_lo_silu_and_mix_match_cpu() {
        let (_d, stream) = dev_stream();
        let (h, hc, lr) = (64usize, 4usize, 16usize);
        // lo_silu, merged down_inject rows (m=1 -- the [LR]-block
        // partition cannot express non-aligned row starts)
        let m = 1usize;
        let n_lo = lr + hc;
        let src = rand_vec(m * n_lo, 21);
        let mut lo_exp = vec![0.0f32; m * lr];
        for t in 0..m {
            for i in 0..lr {
                lo_exp[t * lr + i] = silu(src[t * n_lo + i] * (1.0 / hc as f32));
            }
        }
        let q = CutileQwen4::new();
        let lo = q
            .lo_silu(&stream, &up(&stream, &src), m, lr, hc, n_lo)
            .unwrap();
        let got = down(&stream, &lo);
        let max = got
            .iter()
            .zip(&lo_exp)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max <= 1e-6, "lo_silu max diff {max:.3e}");

        // lo_silu, plain head-mixer rows (n_lo == lr, any m)
        let m = 3usize;
        let src = rand_vec(m * lr, 21);
        let mut lo_exp = vec![0.0f32; m * lr];
        for t in 0..m {
            for i in 0..lr {
                lo_exp[t * lr + i] = silu(src[t * lr + i] * (1.0 / hc as f32));
            }
        }
        let lo = q
            .lo_silu(&stream, &up(&stream, &src), m, lr, hc, lr)
            .unwrap();
        let got = down(&stream, &lo);
        let max = got
            .iter()
            .zip(&lo_exp)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max <= 1e-6, "lo_silu (plain) max diff {max:.3e}");

        // hc_mix
        let m = 3usize;
        let xn = rand_vec(m * hc * h, 22);
        let gate = rand_vec(m * hc * h, 23);
        let mut mix_exp = vec![0.0f32; m * h];
        for t in 0..m {
            for i in 0..h {
                let mut acc = 0.0f32;
                for s in 0..hc {
                    acc += xn[t * hc * h + s * h + i] * sigmoid(gate[t * hc * h + s * h + i]);
                }
                mix_exp[t * h + i] = acc / hc as f32;
            }
        }
        let mixed = q
            .hc_mix(&stream, &up(&stream, &xn), &up(&stream, &gate), m, h, hc)
            .unwrap();
        let got = down(&stream, &mixed);
        let max = got
            .iter()
            .zip(&mix_exp)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max <= 1e-5, "hc_mix max diff {max:.3e}");
    }

    #[test]
    fn q4_hc_combine_and_shared_add_match_cpu() {
        let (_d, stream) = dev_stream();
        let (m, h, hc, lr) = (3usize, 64usize, 4usize, 16usize);
        let n_lo = lr + hc;
        let mut res = rand_vec(m * hc * h, 31);
        let block = rand_vec(m * h, 32);
        let inj = rand_vec(m * n_lo, 33);
        let mut res_exp = res.clone();
        for t in 0..m {
            for s in 0..hc {
                // the merged row is scaled 1/hc before the split
                let w = 2.0 * sigmoid(inj[t * n_lo + lr + s] * (1.0 / hc as f32));
                for i in 0..h {
                    res_exp[t * hc * h + s * h + i] += block[t * h + i] * w;
                }
            }
        }
        let q = CutileQwen4::new();
        let res_t = Arc::try_unwrap(up(&stream, &res)).unwrap();
        let res_t = q
            .hc_combine(
                &stream,
                res_t,
                &up(&stream, &block),
                &up(&stream, &inj),
                m,
                h,
                hc,
                n_lo,
                lr,
            )
            .unwrap();
        let got = down(&stream, &Arc::new(res_t));
        let max = got
            .iter()
            .zip(&res_exp)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max <= 1e-5, "hc_combine max diff {max:.3e}");

        // shared_add
        let mut io = rand_vec(m * h, 34);
        let sh = rand_vec(m * h, 35);
        let gate = rand_vec(m, 36);
        let mut io_exp = io.clone();
        for t in 0..m {
            let g = sigmoid(gate[t]);
            for i in 0..h {
                io_exp[t * h + i] += sh[t * h + i] * g;
            }
        }
        let io_t = Arc::try_unwrap(up(&stream, &io)).unwrap();
        let io_t = q
            .shared_add(&stream, io_t, &up(&stream, &sh), &up(&stream, &gate), m, h)
            .unwrap();
        let got = down(&stream, &Arc::new(io_t));
        let max = got
            .iter()
            .zip(&io_exp)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max <= 1e-5, "shared_add max diff {max:.3e}");
    }

    /// The device PLE stream gate vs the CPU reference (apply_ple's
    /// gate loop, m=1): sv = <key_s, query_s>/sqrt(h) (sequential sum),
    /// mag = max(|sv|,1e-6).sqrt(), g = sigmoid(signum(sv)*mag),
    /// gated_s = value * g.
    #[test]
    fn q4_ple_gate_matches_cpu() {
        let (_d, stream) = dev_stream();
        let (h, hc) = (64usize, 4usize);
        let key = rand_vec(hc * h, 21);
        let query = rand_vec(hc * h, 22);
        let value = rand_vec(h, 23);
        let mut expect = vec![0.0f32; hc * h];
        for s in 0..hc {
            let mut dot = 0.0f32;
            for i in 0..h {
                dot += key[s * h + i] * query[s * h + i];
            }
            let sv = dot / (h as f32).sqrt();
            let mag = sv.abs().max(1e-6).sqrt();
            let g = 1.0 / (1.0 + (-(sv.signum() * mag)).exp());
            for i in 0..h {
                expect[s * h + i] = value[i] * g;
            }
        }
        let q = CutileQwen4::new();
        let got_t = q
            .ple_gate(
                &stream,
                &up(&stream, &key),
                &up(&stream, &query),
                &up(&stream, &value),
                h,
                hc,
            )
            .unwrap();
        let got = down(&stream, &got_t);
        let max = got
            .iter()
            .zip(&expect)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max <= 1e-5, "ple_gate max diff {max:.3e}");
    }

    /// The device PLE conv + residual vs the CPU reference (apply_ple's
    /// tail, m=1): the dilated causal depthwise conv over the history +
    /// the current row, silu, res += gated + conv.
    #[test]
    fn q4_ple_conv_res_matches_cpu() {
        let (_d, stream) = dev_stream();
        let (h, hc, kern, dil) = (64usize, 4usize, 3usize, 3usize);
        let hist_rows = (kern - 1) * dil;
        let hc_dim = hc * h;
        let gated = rand_vec(hc_dim, 31);
        let gated_n = rand_vec(hc_dim, 32);
        let res = rand_vec(hc_dim, 33);
        let hist = rand_vec(hist_rows * hc_dim, 34);
        // conv_w [c*kern + k] -> transposed [k*hc_dim + c]
        let conv_w_raw = rand_vec(hc_dim * kern, 35);
        let mut conv_w_t = vec![0.0f32; conv_w_raw.len()];
        for k in 0..kern {
            for c in 0..hc_dim {
                conv_w_t[k * hc_dim + c] = conv_w_raw[c * kern + k];
            }
        }
        // CPU reference (apply_ple's conv, m=1)
        let mut expect = res.clone();
        for c in 0..hc_dim {
            let mut acc = 0.0f32;
            for k in 0..kern {
                // out[c] = sum_k w[k,c] * x[c, -(KERN-1-k)*DIL]; the
                // k=KERN-1 tap is the current row (gated_n)
                let row = (hist_rows as isize) - ((kern - 1 - k) as isize * dil as isize);
                let x = if row == hist_rows as isize {
                    gated_n[c]
                } else {
                    hist[(row as usize) * hc_dim + c]
                };
                acc += conv_w_raw[c * kern + k] * x;
            }
            expect[c] = res[c] + gated[c] + acc / (1.0 + (-acc).exp());
        }
        let q = CutileQwen4::new();
        let res_t = Arc::try_unwrap(up(&stream, &res)).unwrap();
        let res_t = q
            .ple_conv_res(
                &stream,
                res_t,
                &up(&stream, &gated),
                &up(&stream, &gated_n),
                &up(&stream, &conv_w_t),
                &up(&stream, &hist),
                h,
                hc,
                kern,
                dil,
            )
            .unwrap();
        let got = down(&stream, &Arc::new(res_t));
        let max = got
            .iter()
            .zip(&expect)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max <= 1e-5, "ple_conv_res max diff {max:.3e}");
    }
}
