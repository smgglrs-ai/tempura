//! cuTile-JIT MXFP4 kernels for the nemochonk (#50 rung 2) composed GPU
//! engine: grouped rows-GEMV over the routed expert slots, reading the
//! GGUF's NATIVE MXFP4 bytes (ggml type 39) in place.
//!
//! Weight layout (ggml-faithful, `ggml::dequantize::dequantize_row_mxfp4`):
//! a `[E, N, K]` expert-major blob where each of the N rows per expert is
//! `K_BLOCKS = K/32` blocks of 17 bytes -- ONE UE8M0 scale byte FIRST, then
//! 16 data bytes in the SPLIT nibble layout (byte j: lo nibble = element j,
//! hi nibble = element j + 16). Element value =
//! `KVALUES_MXFP4[nibble] * e8m0_to_f32_half(scale)` where
//! `KVALUES_MXFP4 = [0,1,2,3,4,6,8,12; negatives]` is 2x E2M1 and
//! `e8m0_to_f32_half(e) = 2^(e-128)` (denormal bit patterns at e < 2,
//! `kernels/build.rs`'s `e8m0_to_f32_half_build` -- the exact ggml table).
//!
//! The kernel computes `z[r, n] = sum_k W[e_r][n][k] * x[r][k]` over the R
//! ROUTED rows (slot-major: row r belongs to expert `expert_ids[r]`) -- the
//! mla-fast3 grouped-MoE shape: ONE launch per projection covers every
//! selected expert, the expert id is a DEVICE-LOADED tile scalar
//! (`tile_to_scalar`, the cutile_qsa gather-attn precedent), and the blob
//! never moves: the engine registers the GGUF mmap pages with
//! `cuMemHostRegister(DEVICEMAP)` and hands the kernel device-VA views.
//!
//! Byte access: 17-byte blocks misalign u32 words, but the row stride
//! `17*K_BLOCKS` and the expert stride `N*17*K_BLOCKS` are 4-aligned for
//! every nemochonk projection (K_BLOCKS = 24 and 128), so each block is
//! covered by a 5-u32-word window at word `floor(17*b/4)` with the byte
//! shift `8*(b%4)` -- all loads are naturally aligned u32s and every data
//! byte is extracted with plain shifts (bytes never straddle words).
//!
//! Accumulation is f32, ascending k within each block in the split-nibble
//! pair order (j then j+16), deterministic by construction. Activations
//! are f32 -- a DIFFERENT numerics class than the CPU reference's
//! Q8_0-quantized vec_dot; the ppl gate holds it in a ratio band (the
//! qwen4 stage-1 precedent).

use crate::{KernelError, Result};
use cuda_core::Stream;
use cutile::api;
use cutile::prelude::{DeviceOp, IntoPartition, TileKernel};
use cutile::tensor::{Reshape, Tensor};
use std::sync::Arc;

/// Bytes per 32-element MXFP4 block (1 scale byte + 16 data bytes).
pub const MXFP4_BLOCK_BYTES: usize = 17;

#[cutile::module]
pub mod kernels {
    use cutile::core::*;

    /// Grouped rows-GEMV over the routed expert slots:
    /// `z[r*n + nn] = sum_k dequant(W[e_r][nn][k]) * x[r*k + k]`.
    ///
    /// `z` partitioned `[1]` sets the grid: R*N programs, one per output
    /// element. `weights` is the raw `[E, N, K_BLOCKS*17]` blob bytes as a
    /// u32 device view; `expert_ids[r]` is the expert ordinal for slot r
    /// (device-loaded through `tile_to_scalar` -- the cutile_qsa
    /// gather-attn precedent). Requires `K_BLOCKS % 4 == 0` (both
    /// nemochonk projections satisfy it) so every row/expert base is
    /// 4-byte aligned for the u32 window loads.
    ///
    /// Dequant is the ggml-faithful split-nibble semantics without a LUT:
    /// `kv = select(e2==0, m, ((2+m) << e2) >> 1)` gives the integer
    /// KVALUES_MXFP4 magnitude (2x E2M1, max 12), the IEEE trick
    /// `bitcast(kv | 0x4B000000) - 8388608.0` converts it to f32, and the
    /// sign comes from bit 3 via `bitcast(0x3F800000 | (s << 28))` (+-1.0,
    /// an exact flip). The block scale is `2^(e-128)`:
    /// `bitcast(e << 23) * 0.5` for e >= 1 (both exact -- power-of-2
    /// products never round) and the denormal `bitcast(0x00200000)` for
    /// e == 0, matching `e8m0_to_f32_half_build` bit-for-bit.
    #[cutile::entry()]
    pub fn mxfp4_rows_gemm<const K_BLOCKS: i32>(
        z: &mut Tensor<f32, { [1] }>,
        x: &Tensor<f32, { [-1] }>,
        weights: &Tensor<u32, { [-1] }>,
        expert_ids: &Tensor<i32, { [-1] }>,
        n: i32,
        k: i32,
    ) {
        let pid = program_id(0);
        let r = pid / n;
        let nn = pid % n;
        let part_x = x.partition(shape![1]);
        let part_w = weights.partition(shape![1]);
        let es = expert_ids.partition(shape![1]);
        let e_t: Tile<i32, { [1] }> = es.load([r]);
        let e: i32 = tile_to_scalar(e_t.reshape(shape![]));

        let row_bytes = K_BLOCKS * 17;
        // word (u32) index of the expert's first byte, then of row nn
        let e_words = e * n * row_bytes / 4;
        let row_w = e_words + nn * row_bytes / 4;
        let x_base = r * k;

        let magic: Tile<u32, { [1] }> = broadcast_scalar(0x4B000000_u32, shape![1]);
        let bias: Tile<f32, { [1] }> = broadcast_scalar(8388608.0_f32, shape![1]);
        let mask_ff: Tile<u32, { [1] }> = broadcast_scalar(0xFF_u32, shape![1]);
        let mask_f: Tile<u32, { [1] }> = broadcast_scalar(0xF_u32, shape![1]);
        let mask_3: Tile<u32, { [1] }> = broadcast_scalar(3_u32, shape![1]);
        let mask_8: Tile<u32, { [1] }> = broadcast_scalar(8_u32, shape![1]);
        let mask_1: Tile<u32, { [1] }> = broadcast_scalar(1_u32, shape![1]);
        let two: Tile<u32, { [1] }> = broadcast_scalar(2_u32, shape![1]);
        let zero_u: Tile<u32, { [1] }> = broadcast_scalar(0_u32, shape![1]);
        let half: Tile<f32, { [1] }> = broadcast_scalar(0.5_f32, shape![1]);
        let one_pos: Tile<u32, { [1] }> = broadcast_scalar(0x3F800000_u32, shape![1]);
        let shift_28: Tile<u32, { [1] }> = broadcast_scalar(28_u32, shape![1]);
        let shift_4: Tile<u32, { [1] }> = broadcast_scalar(4_u32, shape![1]);
        let shift_23: Tile<u32, { [1] }> = broadcast_scalar(23_u32, shape![1]);
        let shift_1: Tile<u32, { [1] }> = broadcast_scalar(1_u32, shape![1]);
        // e == 0 -> e8m0_to_f32_half(0) = 2^-128 (denormal bits 0x00200000)
        let denorm0: Tile<f32, { [1] }> =
            bitcast(broadcast_scalar(0x00200000_u32, shape![1]));

        let mut acc: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);

        for blk in 0i32..K_BLOCKS {
            // word window base covering bytes [17*blk, 17*blk+17) of the row
            let base_w = row_w + (17 * blk) / 4;
            let w0: Tile<u32, { [1] }> = part_w.load([base_w]);
            let c: i32 = blk % 4; // byte position of the scale in word 0

            // scale: byte c of word 0 -> 2^(e-128); e == 0 -> the denormal
            let sc_bits: Tile<u32, { [1] }> = andi(
                shri(w0, broadcast_scalar((c * 8) as u32, shape![1])),
                mask_ff,
            );
            let pow2_full: Tile<f32, { [1] }> =
                bitcast(shli(sc_bits, shift_23, overflow::NoUnsignedWrap));
            let scale_half: Tile<f32, { [1] }> = pow2_full * half;
            let scale: Tile<f32, { [1] }> = select(
                eq_tile(sc_bits, zero_u),
                denorm0,
                scale_half,
            );

            // 16 data bytes at window bytes (c+1)..(c+17); byte j covers
            // elements (blk*32 + j) [lo] and (blk*32 + 16 + j) [hi].
            for j in 0i32..16 {
                let wpos = (c + 1 + j) / 4; // 0..4
                let bshift = ((c + 1 + j) % 4) * 8;
                let word: Tile<u32, { [1] }> = part_w.load([base_w + wpos]);
                let byte: Tile<u32, { [1] }> = andi(
                    shri(word, broadcast_scalar(bshift as u32, shape![1])),
                    mask_ff,
                );
                let lo: Tile<u32, { [1] }> = andi(byte, mask_f);
                let hi: Tile<u32, { [1] }> = shri(byte, shift_4);

                // KVALUES_MXFP4 magnitude (integer, 2x E2M1):
                // e2 = (nib >> 1) & 3, m = nib & 1;
                // kv = e2 == 0 ? m : ((2+m) << e2) >> 1
                let e2_lo: Tile<u32, { [1] }> =
                    andi(shri(lo, shift_1), mask_3);
                let m_lo: Tile<u32, { [1] }> = andi(lo, mask_1);
                let e2_hi: Tile<u32, { [1] }> =
                    andi(shri(hi, shift_1), mask_3);
                let m_hi: Tile<u32, { [1] }> = andi(hi, mask_1);

                let shifted_lo: Tile<u32, { [1] }> = shri(
                    shli(
                        ori(m_lo, two),
                        e2_lo,
                        overflow::NoUnsignedWrap,
                    ),
                    shift_1,
                );
                let kv_lo: Tile<u32, { [1] }> = select(
                    eq_tile(e2_lo, zero_u),
                    m_lo,
                    shifted_lo,
                );
                let shifted_hi: Tile<u32, { [1] }> = shri(
                    shli(
                        ori(m_hi, two),
                        e2_hi,
                        overflow::NoUnsignedWrap,
                    ),
                    shift_1,
                );
                let kv_hi: Tile<u32, { [1] }> = select(
                    eq_tile(e2_hi, zero_u),
                    m_hi,
                    shifted_hi,
                );

                // kv (<= 12) -> f32 via the IEEE trick; sign from bit 3.
                let kvf_lo: Tile<f32, { [1] }> =
                    bitcast(ori(kv_lo, magic)) - bias;
                let kvf_hi: Tile<f32, { [1] }> =
                    bitcast(ori(kv_hi, magic)) - bias;
                let s_lo: Tile<u32, { [1] }> = andi(lo, mask_8);
                let s_hi: Tile<u32, { [1] }> = andi(hi, mask_8);
                let sign_lo: Tile<f32, { [1] }> = bitcast(ori(
                    one_pos,
                    shli(s_lo, shift_28, overflow::NoUnsignedWrap),
                ));
                let sign_hi: Tile<f32, { [1] }> = bitcast(ori(
                    one_pos,
                    shli(s_hi, shift_28, overflow::NoUnsignedWrap),
                ));

                let w_lo: Tile<f32, { [1] }> = kvf_lo * sign_lo * scale;
                let w_hi: Tile<f32, { [1] }> = kvf_hi * sign_hi * scale;

                let x_lo: Tile<f32, { [1] }> = part_x.load([x_base + blk * 32 + j]);
                let x_hi: Tile<f32, { [1] }> = part_x.load([x_base + blk * 32 + 16 + j]);
                acc = acc + w_lo * x_lo;
                acc = acc + w_hi * x_hi;
            }
        }
        z.store(acc);
    }

    /// The clamped squared-ReLU (llama.cpp build_relu_clamp), elementwise:
    /// `out[i] = relu(tanh(x[i] / limit) * limit)^2` -- the rung-1 port
    /// trap; device tanh (the SASS tanh.approx class) vs the CPU libm
    /// class, band-absorbed by the ppl gate. Grid: len programs over a
    /// [1]-partition; IN-PLACE safe (single stream ordering).
    #[cutile::entry()]
    pub fn relu_clamp_sq_inplace(x: &mut Tensor<f32, { [1] }>, limit: f32) {
        let v: Tile<f32, { [1] }> = x.load();
        let lim: Tile<f32, { [1] }> = broadcast_scalar(limit, shape![1]);
        let t: Tile<f32, { [1] }> = tanh(v / lim);
        let clamped: Tile<f32, { [1] }> = t * lim;
        let zero: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
        let r: Tile<f32, { [1] }> = select(gt_tile(clamped, zero), clamped, zero);
        x.store(r * r);
    }
}

/// GPU-side grouped rows-GEMV dispatcher (the CutileQ2Gemv pattern).
pub struct CutileMxfp4Gemm {
    stream: Arc<Stream>,
}

unsafe impl Send for CutileMxfp4Gemm {}
unsafe impl Sync for CutileMxfp4Gemm {}

impl CutileMxfp4Gemm {
    pub fn from_stream(stream: Arc<Stream>) -> Self {
        Self { stream }
    }

    pub fn stream(&self) -> &Arc<Stream> {
        &self.stream
    }

    /// Blob byte length the kernel expects for `[E, N, K]` native MXFP4.
    pub fn blob_bytes(n_experts: usize, n: usize, k: usize) -> usize {
        n_experts * n * (k / 32) * MXFP4_BLOCK_BYTES
    }

    /// Elementwise `out[i] = relu(tanh(x[i]/limit)*limit)^2` IN-PLACE over
    /// the first `len` elements (the rest of a pooled buffer is ignored).
    pub fn relu_clamp_sq(&self, buf: &Tensor<f32>, limit: f32, len: usize) -> Result<()> {
        if buf.size() < len {
            return Err(KernelError::InvalidConfig(format!(
                "relu_clamp_sq: buf.len()={} < {len}",
                buf.size()
            )));
        }
        let stream = &self.stream;
        let view: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                buf.device_pointer().cu_deviceptr(),
                buf.context().clone(),
                vec![len as i32],
                vec![1],
            )
        };
        let (_b, _lim) = kernels::relu_clamp_sq_inplace(view.partition([1]), limit as f32)
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
        Ok(())
    }

    /// `rows_gemm` allocating its output (see `rows_gemm_into` for the
    /// pooled-buffer form the bridge uses).
    pub fn rows_gemm(
        &self,
        x: &Arc<Tensor<f32>>,
        weights: &Arc<Tensor<u32>>,
        expert_ids: &Arc<Tensor<i32>>,
        r: usize,
        n: usize,
        k: usize,
    ) -> Result<Arc<Tensor<f32>>> {
        let stream = &self.stream;
        let z = api::zeros::<f32>(&[r * n])
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
        let out = self.rows_gemm_into(&z, x, weights, expert_ids, r, n, k)?;
        Ok(out)
    }

    /// `rows_gemm` writing into a caller-owned buffer: `out` must hold at
    /// least `r*n` f32 elements; an EXACT `[r*n]` view is built over its
    /// storage (the kernel grid comes from the output partition, so a
    /// capacity-padded buffer would over-launch -- the q2_0 dispatcher's
    /// exact-shape rule). The kernel fully overwrites the `r*n` prefix, so
    /// pooling across calls is safe (the round-1 qwen4 lesson: no per-call
    /// synced allocs on the decode path).
    #[allow(clippy::too_many_arguments)]
    pub fn rows_gemm_into(
        &self,
        out: &Tensor<f32>,
        x: &Arc<Tensor<f32>>,
        weights: &Arc<Tensor<u32>>,
        expert_ids: &Arc<Tensor<i32>>,
        r: usize,
        n: usize,
        k: usize,
    ) -> Result<Arc<Tensor<f32>>> {
        let k_blocks = k / 32;
        if k % 32 != 0 || k_blocks % 4 != 0 {
            return Err(KernelError::InvalidConfig(format!(
                "mxfp4_rows_gemm: k={k} must be a multiple of 128 (K_BLOCKS % 4 == 0)"
            )));
        }
        if out.size() < r * n {
            return Err(KernelError::InvalidConfig(format!(
                "mxfp4_rows_gemm: out.len()={} < r*n={r}*{n}",
                out.size()
            )));
        }
        if x.size() < r * k {
            return Err(KernelError::InvalidConfig(format!(
                "mxfp4_rows_gemm: x.len()={} < r*k={r}*{k}",
                x.size()
            )));
        }
        if expert_ids.size() < r {
            return Err(KernelError::InvalidConfig(format!(
                "mxfp4_rows_gemm: expert_ids.len()={} < r={r}",
                expert_ids.size()
            )));
        }
        let stream = &self.stream;
        // exact-size view over the pooled storage (reshape cannot shrink)
        let z_view: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                out.device_pointer().cu_deviceptr(),
                out.context().clone(),
                vec![(r * n) as i32],
                vec![1],
            )
        };
        let (z, _x, _w, _e, _n, _k) = kernels::mxfp4_rows_gemm(
            z_view.partition([1]),
            Arc::clone(x),
            Arc::clone(weights),
            Arc::clone(expert_ids),
            n as i32,
            k as i32,
        )
        .generics(vec![k_blocks.to_string()])
        .sync_on(stream)
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
        let out = z
            .unpartition()
            .reshape(&[r * n])
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
        Ok(Arc::new(out))
    }
}
