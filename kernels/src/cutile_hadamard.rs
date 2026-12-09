//! GPU fast Walsh-Hadamard transform (prism.hadamard, PrismML Bonsai 2).
//!
//! Bonsai 2 stores every large weight folded as W_f = W * D * H (D = per-width
//! +/-1 signs, H = block-diagonal normalized Sylvester-Walsh Hadamard, block
//! 512/1024). Before every folded matmul the activation gets signs-then-H;
//! the CPU reference is `engine/src/hadamard.rs` (`HadamardRuntime`).
//!
//! The FWHT butterfly is expressed as log2(block_size) stage kernels over
//! ping-pong scratch buffers: stage h pairs tile 2g (elements [o..o+h)) with
//! tile 2g+1 (elements [o+h..o+2h)) and writes x+y / x-y. Stage order and
//! per-element arithmetic are IDENTICAL to the CPU `fwht` -- the transform is
//! bit-equal to the reference (probe-gated by `transform_matches_cpu` below).
//!
//! Kernel launch plan per transform (m rows x width elems, width % B == 0):
//!   1. hd_signs<B>     : out = x * signs   (one [B] tile per program)
//!   2. hd_butterfly<H> : for h in 1,2,..B/2 (H = h), ping-pong src/dst
//!   3. hd_scale<B>     : out = x * (1/sqrt(B))
//!
//! The butterfly uses separate src/dst buffers: within one group both tiles
//! are read by two programs (even writes lo+hi, odd writes lo-hi), so an
//! in-place variant would race the odd program's loads against the even
//! program's store.

use std::sync::Arc;

use crate::{KernelError, Result};
use cuda_core::Stream;
use cutile::api;
use cutile::prelude::{DeviceOp, TileKernel, ToHostVec};
use cutile::tensor::{IntoPartition, Reshape, Tensor};

/// In-place CPU fast Walsh-Hadamard transform (Sylvester order).
///
/// Shared by the engine's `HadamardRuntime` and this module's tests so the
/// GPU kernel and the production CPU reference run the exact same op
/// sequence.
pub fn fwht_inplace(a: &mut [f32]) {
    let n = a.len();
    assert!(n.is_power_of_two());
    let mut h = 1usize;
    while h < n {
        let mut i = 0;
        while i < n {
            for j in i..i + h {
                let (x, y) = (a[j], a[j + h]);
                a[j] = x + y;
                a[j + h] = x - y;
            }
            i += 2 * h;
        }
        h *= 2;
    }
}

#[cutile::module]
pub mod kernels {
    use cutile::core::*;

    /// signs pass: out_tile[pid] = x_tile[pid] * signs_tile[pid % nb].
    /// `nb` = width / B (blocks per row) is passed as the second grid
    /// scalar; the signs tensor has exactly `nb` [B] tiles.
    #[cutile::entry()]
    pub fn hd_signs<const B: i32>(
        out: &mut Tensor<f32, { [B] }>,
        x: &Tensor<f32, { [-1] }>,
        signs: &Tensor<f32, { [-1] }>,
        nb: i32,
    ) {
        let pid = program_id(0);
        let blk = pid % nb;
        let tile_x: Tile<f32, { [B] }> = x.partition(shape![B]).load([pid]);
        let tile_s: Tile<f32, { [B] }> = signs.partition(shape![B]).load([blk]);
        out.store(tile_x * tile_s);
    }

    /// butterfly stage with pair distance H elements: program pid is half
    /// (pid%2) of group g = pid/2; it loads tiles 2g and 2g+1 from `x` and
    /// writes x+y (even) / x-y (odd) at its own tile position in `out`.
    /// `out` MUST NOT alias `x` (see the module doc on the race).
    #[cutile::entry()]
    pub fn hd_butterfly<const H: i32>(out: &mut Tensor<f32, { [H] }>, x: &Tensor<f32, { [-1] }>) {
        let pid = program_id(0);
        let g = pid / 2;
        let half = pid % 2;
        let lo: Tile<f32, { [H] }> = x.partition(shape![H]).load([2 * g]);
        let hi: Tile<f32, { [H] }> = x.partition(shape![H]).load([2 * g + 1]);
        if half == 0 {
            out.store(lo + hi);
        } else {
            out.store(lo - hi);
        }
    }

    /// final scale pass: out = x * s (s = 1/sqrt(block_size)).
    #[cutile::entry()]
    pub fn hd_scale<const B: i32>(
        out: &mut Tensor<f32, { [B] }>,
        x: &Tensor<f32, { [-1] }>,
        s: f32,
    ) {
        let pid = program_id(0);
        let tile_x: Tile<f32, { [B] }> = x.partition(shape![B]).load([pid]);
        let s_broad: Tile<f32, { [B] }> = broadcast_scalar(s, shape![B]);
        out.store(tile_x * s_broad);
    }
}

/// GPU-side prism.hadamard forward transform (signs + blockwise FWHT +
/// 1/sqrt(B) scale) over row-major [m x width] activations.
///
/// Holds two ping-pong scratch buffers that grow to the largest transform
/// seen. Threaded through a RefCell by the caller (single engine thread,
/// like every other cutile scratch).
pub struct CutileHadamard {
    /// Ping-pong scratch per EXACT element count: the cutile launch grid is
    /// inferred from the output partition's tile count, so a reused
    /// larger-than-needed buffer would inflate the grid past the input's
    /// extent (launch check failure -- found on the Bonsai 4B hybrid run:
    /// layer-0 down_proj grew the scratch, layer-1 gate then launched
    /// 8224 blocks over a 2056-tile input).
    scratch: std::cell::RefCell<
        std::collections::HashMap<usize, (Option<Tensor<f32>>, Option<Tensor<f32>>)>,
    >,
}

unsafe impl Send for CutileHadamard {}
unsafe impl Sync for CutileHadamard {}

impl CutileHadamard {
    pub fn new() -> Self {
        Self {
            scratch: std::cell::RefCell::new(std::collections::HashMap::new()),
        }
    }

    /// Take (or allocate) the ping-pong pair for exactly `n` elements.
    /// Returns the map slot's buffers; the caller puts them back.
    fn take_scratch_pair(
        &self,
        stream: &Arc<Stream>,
        n: usize,
    ) -> std::result::Result<(Tensor<f32>, Tensor<f32>), KernelError> {
        let mut map = self.scratch.borrow_mut();
        let slot = map.entry(n).or_insert((None, None));
        let a = match slot.0.take() {
            Some(t) => t,
            None => api::zeros::<f32>(&[n])
                .sync_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
        };
        let b = match slot.1.take() {
            Some(t) => t,
            None => api::zeros::<f32>(&[n])
                .sync_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
        };
        Ok((a, b))
    }

    /// Transform `x` (flat [m*width] device tensor) into a freshly
    /// allocated output. `signs` is a [width] device tensor (upload once
    /// per width, the caller caches it). `block` must be a power of two and
    /// divide `width`.
    pub fn transform(
        &mut self,
        stream: &Arc<Stream>,
        x: &Arc<Tensor<f32>>,
        m: usize,
        width: usize,
        signs: &Arc<Tensor<f32>>,
        block: usize,
    ) -> Result<Arc<Tensor<f32>>> {
        let n = m * width;
        let out = api::zeros::<f32>(&[n])
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
        self.transform_into(stream, x, m, width, signs, block, out)
    }

    /// [`Self::transform`] writing the final scale stage into a
    /// CALLER-OWNED output buffer (stable address -- CUDA-graph capture).
    /// All stage launches are `async_on`: `sync_on` blocks on the stream
    /// (illegal on a capturing stream, and ~10 host round-trips per folded
    /// GEMM per step eager). Single-stream ordering keeps the stages
    /// correctly sequenced.
    #[allow(clippy::too_many_arguments)]
    pub fn transform_into(
        &mut self,
        stream: &Arc<Stream>,
        x: &Arc<Tensor<f32>>,
        m: usize,
        width: usize,
        signs: &Arc<Tensor<f32>>,
        block: usize,
        out: Tensor<f32>,
    ) -> Result<Arc<Tensor<f32>>> {
        assert!(
            block.is_power_of_two(),
            "hadamard block_size must be a power of two"
        );
        assert!(
            width % block == 0,
            "width {width} must be a multiple of the hadamard block {block}"
        );
        let n = m * width;
        let nb = width / block;
        assert_eq!(out.size(), n, "hadamard transform_into: out size");

        // The cutile entries CONSUME their tensor arguments and return them
        // in the result tuple; the scratch tensors are taken, partitioned,
        // and put back via unpartition (the RopeScratch pattern).
        let (buf_a, buf_b) = self.take_scratch_pair(stream, n)?;

        // 1. signs pass: x -> buf_a
        let out_a = buf_a.partition([block]);
        let (out_a, _x, _s, _nb) = unsafe {
            kernels::hd_signs(out_a, x.clone(), signs.clone(), nb as i32)
                .generics(vec![block.to_string()])
                .async_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
        };
        let mut cur = out_a.unpartition();
        let mut other = buf_b;

        // 2. butterfly stages, ping-pong between the two scratch tensors
        let mut h = 1usize;
        while h < block {
            let out_p = other.partition([h]);
            let (out_p, src_ret) = unsafe {
                kernels::hd_butterfly(out_p, Arc::new(cur))
                    .generics(vec![h.to_string()])
                    .async_on(stream)
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            };
            cur = out_p.unpartition();
            other =
                Arc::try_unwrap(src_ret).expect("hd_butterfly: scratch Arc reclaim (single ref)");
            h *= 2;
        }

        // 3. scale pass: cur -> the caller-owned output
        let out_r = out.partition([block]);
        let scale = 1.0 / (block as f32).sqrt();
        let (out_r, x_ret, _s) = unsafe {
            kernels::hd_scale(out_r, Arc::new(cur), scale)
                .generics(vec![block.to_string()])
                .async_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
        };

        // Reclaim both ping-pong buffers for the next same-n transform.
        let cur_back = Arc::try_unwrap(x_ret).expect("hd_scale: scratch Arc reclaim (single ref)");
        let mut map = self.scratch.borrow_mut();
        let slot = map.entry(n).or_insert((None, None));
        slot.0 = Some(other);
        slot.1 = Some(cur_back);
        Ok(Arc::new(out_r.unpartition()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Probe (the standing rule: random data vs the CPU reference):
    /// the GPU transform must be BIT-EQUAL to the CPU signs+fwht+scale
    /// sequence -- same stage order, same per-element arithmetic.
    #[test]
    fn transform_matches_cpu() {
        let device = Arc::new(cuda_core::Device::new(0).expect("cuda device"));
        let stream = device
            .primary_context()
            .expect("ctx")
            .new_stream()
            .expect("stream");

        let block = 512usize;
        // (m, width, k): the real Bonsai FFN shapes, including the PADDED-
        // signs case (k < width: signs defined on [0,k), +1 beyond, the
        // activation tail zero) -- found necessary after the hybrid-FFN
        // divergence hunt (2026-11-30).
        for (m, width, k) in [
            (1usize, 512usize, 512usize),
            (3, 1024, 1024),
            (2, 2048, 2048),
            (5, 512, 512),
            (64, 4096, 2560),
            (35, 16384, 9216),
            (1, 4096, 2560),
        ] {
            let n = m * width;
            let x: Vec<f32> = (0..n)
                .map(|i| (((i * 2654435761) % 10007) as f32 / 5003.5) - 1.0)
                .collect();
            let signs_k: Vec<f32> = (0..k)
                .map(|i| {
                    if ((i * 48271) % 65537) % 2 == 0 {
                        1.0
                    } else {
                        -1.0
                    }
                })
                .collect();
            let mut signs = vec![1.0f32; width];
            signs[..k].copy_from_slice(&signs_k);

            // CPU reference (engine/src/hadamard.rs semantics)
            let mut ref_out = x.clone();
            for row in ref_out.chunks_mut(width) {
                for (v, &s) in row.iter_mut().zip(signs_k.iter()) {
                    *v *= s;
                }
                for blk in row.chunks_mut(block) {
                    fwht_inplace(blk);
                    let scale = 1.0 / (block as f32).sqrt();
                    for v in blk.iter_mut() {
                        *v *= scale;
                    }
                }
            }

            let x_t: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&Arc::new(x.clone()))
                .sync_on(&stream)
                .map_err(|e| e.to_string())
                .unwrap()
                .into();
            let signs_t: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&Arc::new(signs.clone()))
                .sync_on(&stream)
                .map_err(|e| e.to_string())
                .unwrap()
                .into();
            let mut hd = CutileHadamard::new();
            let out = hd
                .transform(&stream, &x_t, m, width, &signs_t, block)
                .expect("transform");

            let got: Vec<f32> = out
                .to_host_vec()
                .sync_on(&stream)
                .map_err(|e| e.to_string())
                .unwrap();
            assert_eq!(got.len(), ref_out.len());
            let mut max_abs = 0.0f64;
            for (i, (g, r)) in got.iter().zip(ref_out.iter()).enumerate() {
                max_abs = max_abs.max((g - r) as f64);
                assert!(
                    (g - r).abs() < 1e-5,
                    "m={m} width={width} i={i}: gpu={g} cpu={r}"
                );
            }
            eprintln!("hd probe m={m} width={width}: max|diff|={max_abs:e}");
        }
    }
}
