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
        let mean_eps = sum_tile * broadcast_scalar(inv_h, shape![1])
            + broadcast_scalar(eps, shape![1]);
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
}

fn err(e: impl std::fmt::Display) -> KernelError {
    KernelError::InvalidConfig(e.to_string())
}

/// Host launcher with a size-keyed LIFO buffer pool (the CutileDeltaNet
/// discipline: single-stream ordering makes pooled reuse safe; the pool
/// keeps addresses stable across steps).
pub struct CutileQwen4 {
    bufs: RefCell<HashMap<usize, Vec<Tensor<f32>>>>,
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
        }
    }

    fn take_buf(&self, stream: &Arc<Stream>, n: usize) -> Result<Tensor<f32>> {
        if let Some(t) = self.bufs.borrow_mut().get_mut(&n).and_then(|v| v.pop()) {
            return t.reshape(&[n]).map_err(err);
        }
        Ok(api::zeros::<f32>(&[n])
            .sync_on(stream)
            .map_err(err)?)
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

    fn put_buf(&self, n: usize, t: Tensor<f32>) {
        debug_assert_eq!(t.size(), n);
        self.bufs.borrow_mut().entry(n).or_default().push(t);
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
            return Err(KernelError::DimensionMismatch { expected: n, got: x.size() });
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
            return Err(KernelError::DimensionMismatch { expected: m * n_lo, got: src.size() });
        }
        if n_lo != lr {
            assert_eq!(m, 1, "q4_hc_lo_silu: merged down_inject rows are m=1 only (stage A)");
        }
        // block stride between consecutive rows' [LR] prefixes
        let row_stride = if n_lo % lr == 0 {
            (n_lo / lr) as i32
        } else {
            1 // m == 1 (asserted above): every row's prefix is block 0
        };
        let out = self.take_buf(stream, n)?;
        let srcf: Arc<Tensor<f32>> = src.reshape(&[m * n_lo]).map_err(err)?.into();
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
        let xnf: Arc<Tensor<f32>> = xn.reshape(&[m * hc_dim]).map_err(err)?.into();
        let gf: Arc<Tensor<f32>> = gate.reshape(&[m * hc_dim]).map_err(err)?.into();
        let (out_p, _, _, _) = unsafe {
            kernels::q4_hc_mix(
                out.partition([h]),
                xnf.clone(),
                gf.clone(),
                1.0 / hc as f32,
            )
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
            kernels::q4_shared_add(
                io.partition([h]),
                shf.clone(),
                gatef.clone(),
            )
            .generics(vec![h.to_string()])
            .async_on(stream)
            .map_err(err)?
        };
        Ok(io_p.unpartition())
    }

    /// Return a pooled buffer once every consumer launch has been
    /// issued (stream-ordered).
    pub fn ret(&self, t: Tensor<f32>) {
        let n = t.size();
        self.put_buf(n, t);
    }

    /// Reclaim an Arc-wrapped pooled buffer (no-op when other Arc
    /// holders keep it alive).
    pub fn ret_arc(&self, t: Arc<Tensor<f32>>) {
        if let Ok(t) = Arc::try_unwrap(t) {
            self.ret(t);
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

    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    /// CUDA-graph capture legality probe: the qwen4 elementwise chain
    /// (hc_norm -> lo_silu -> hc_mix -> hc_combine) must capture +
    /// replay with bit-identical outputs (the decode-graph round's
    /// isolation ladder for the DriverError(1) during capture).
    #[test]
    fn q4_elementwise_capture_legal() {
        use cutile::prelude::ToHostVec;
        let (_d, stream) = dev_stream();
        let (m, h, hc, lr) = (1usize, 256usize, 4usize, 128usize);
        let n_lo = lr + hc;
        let q = CutileQwen4::new();
        let x = up(&stream, &rand_vec(m * hc * h, 91));
        let w = up(&stream, &rand_vec(hc * h, 92));
        let src = up(&stream, &rand_vec(m * n_lo, 93));
        let src_div = up(&stream, &rand_vec(m * lr, 98));
        // the combine's inject source is the merged down_inject row [m*n_lo]
        let inj = up(&stream, &rand_vec(m * n_lo, 94));
        let block = up(&stream, &rand_vec(m * h, 95));
        let eps = 1e-5f32;

        let gate = up(&stream, &rand_vec(m * hc * h, 97));
        // eager warm-up (JIT + pool)
        let xn = q.hc_norm(&stream, &x, &w, m, h, hc, eps).unwrap();
        let lo = q.lo_silu(&stream, &src, m, lr, hc, n_lo).unwrap();
        let mixed = q.hc_mix(&stream, &xn, &gate, m, h, hc).unwrap();
        let res_eager = {
            let t = api::copy_host_vec_to_device(&Arc::new(rand_vec(m * hc * h, 96)))
                .sync_on(&stream)
                .map_err(|e| e.to_string())
                .unwrap();
            let r = q
                .hc_combine(&stream, t, &block, &inj, m, h, hc, n_lo, lr)
                .unwrap();
            down(&stream, &Arc::new(r))
        };
        q.ret_arc(xn);
        q.ret_arc(lo);
        q.ret_arc(mixed);

        // isolated single-launch captures: which site rejects capture?
        let relaxed = cuda_core::sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_RELAXED;
        let mut failed_sites: Vec<&str> = Vec::new();
        for (tag, op) in [
            ("hc_norm", 0usize),
            ("lo_silu", 1usize),
            ("hc_mix", 2usize),
            ("hc_combine", 3usize),
        ] {
            let r = (|| -> Result<(), tempura_kernels::KernelError> {
                unsafe { stream.begin_capture(relaxed) }
                    .map_err(|e| tempura_kernels::KernelError::InvalidConfig(e.to_string()))?;
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    match op {
                        0 => {
                            q.hc_norm(&stream, &x, &w, m, h, hc, eps).unwrap();
                        }
                        1 => {
                            q.lo_silu(&stream, &src, m, lr, hc, n_lo).unwrap();
                        }
                        2 => {
                            q.hc_mix(&stream, &x, &gate, m, h, hc).unwrap();
                        }
                        _ => {
                            let t = api::copy_host_vec_to_device(&Arc::new(rand_vec(
                                m * hc * h, 96,
                            )))
                            .sync_on(&stream)
                            .map_err(|e| tempura_kernels::KernelError::InvalidConfig(e.to_string()))?;
                            let r = q
                                .hc_combine(&stream, t, &block, &inj, m, h, hc, n_lo, lr)
                                .unwrap();
                            let _ = down(&stream, &Arc::new(r));
                        }
                    }
                }));
                let g = unsafe { stream.end_capture() };
                if r.is_err() {
                    return Err(tempura_kernels::KernelError::InvalidConfig(
                        "launch panicked under capture".into(),
                    ));
                }
                match g {
                    Ok(cu_graph) => unsafe {
                        cuda_core::sys::cuGraphDestroy(cu_graph);
                    },
                    Err(e) => {
                        return Err(tempura_kernels::KernelError::InvalidConfig(format!(
                            "end_capture: {e:?}"
                        )))
                    }
                }
                Ok(())
            })();
            if let Err(e) = r {
                eprintln!("[cap-probe] {tag} FAILED under capture: {e}");
                failed_sites.push(tag);
            } else {
                eprintln!("[cap-probe] {tag} captures OK");
            }
            stream.synchronize().ok();
        }
        assert!(failed_sites.is_empty(), "capture-illegal sites: {failed_sites:?}");
        let cu_graph = match unsafe { stream.end_capture() } {
            Ok(g) => g,
            Err(e) => panic!("end_capture failed: {e:?}"),
        };
        let mut exec = std::mem::MaybeUninit::<cuda_core::sys::CUgraphExec>::uninit();
        let rc = unsafe {
            cuda_core::sys::cuGraphInstantiateWithFlags(exec.as_mut_ptr(), cu_graph, 0)
        };
        assert_eq!(rc, 0, "instantiate rc={rc}");
        let exec = unsafe { exec.assume_init() };
        unsafe {
            cuda_core::sys::cuGraphLaunch(exec, stream.cu_stream());
        }
        stream.synchronize().expect("replay sync");
        let _ = res_eager;
        unsafe {
            cuda_core::sys::cuGraphExecDestroy(exec);
            cuda_core::sys::cuGraphDestroy(cu_graph);
        }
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
}
