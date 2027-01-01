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
use cuda_core::{f4e2m1fnx2, f8e8m0fnu, Stream};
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
        let denorm0: Tile<f32, { [1] }> = bitcast(broadcast_scalar(0x00200000_u32, shape![1]));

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
            let scale: Tile<f32, { [1] }> = select(eq_tile(sc_bits, zero_u), denorm0, scale_half);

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
                let e2_lo: Tile<u32, { [1] }> = andi(shri(lo, shift_1), mask_3);
                let m_lo: Tile<u32, { [1] }> = andi(lo, mask_1);
                let e2_hi: Tile<u32, { [1] }> = andi(shri(hi, shift_1), mask_3);
                let m_hi: Tile<u32, { [1] }> = andi(hi, mask_1);

                let shifted_lo: Tile<u32, { [1] }> = shri(
                    shli(ori(m_lo, two), e2_lo, overflow::NoUnsignedWrap),
                    shift_1,
                );
                let kv_lo: Tile<u32, { [1] }> = select(eq_tile(e2_lo, zero_u), m_lo, shifted_lo);
                let shifted_hi: Tile<u32, { [1] }> = shri(
                    shli(ori(m_hi, two), e2_hi, overflow::NoUnsignedWrap),
                    shift_1,
                );
                let kv_hi: Tile<u32, { [1] }> = select(eq_tile(e2_hi, zero_u), m_hi, shifted_hi);

                // kv (<= 12) -> f32 via the IEEE trick; sign from bit 3.
                let kvf_lo: Tile<f32, { [1] }> = bitcast(ori(kv_lo, magic)) - bias;
                let kvf_hi: Tile<f32, { [1] }> = bitcast(ori(kv_hi, magic)) - bias;
                let s_lo: Tile<u32, { [1] }> = andi(lo, mask_8);
                let s_hi: Tile<u32, { [1] }> = andi(hi, mask_8);
                let sign_lo: Tile<f32, { [1] }> =
                    bitcast(ori(one_pos, shli(s_lo, shift_28, overflow::NoUnsignedWrap)));
                let sign_hi: Tile<f32, { [1] }> =
                    bitcast(ori(one_pos, shli(s_hi, shift_28, overflow::NoUnsignedWrap)));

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

    /// The rung-2 WIDE clamp (the same restructure class as the fat mma):
    /// [128]-element tiles per program, len/128 programs -- identical
    /// per-element op sequence (bit-identical by construction), 128x
    /// fewer programs. Requires `len % 128 == 0` (the dispatcher routes
    /// the tail to the [1]-wide kernel).
    #[cutile::entry()]
    pub fn relu_clamp_sq_inplace_wide(x: &mut Tensor<f32, { [128] }>, limit: f32) {
        let v: Tile<f32, { [128] }> = x.load();
        let lim: Tile<f32, { [128] }> = broadcast_scalar(limit, shape![128]);
        let t: Tile<f32, { [128] }> = tanh(v / lim);
        let clamped: Tile<f32, { [128] }> = t * lim;
        let zero: Tile<f32, { [128] }> = broadcast_scalar(0.0_f32, shape![128]);
        let r: Tile<f32, { [128] }> = select(gt_tile(clamped, zero), clamped, zero);
        x.store(r * r);
    }

    /// The rung-2 WIDE quantizer (the same restructure class): TILE/16
    /// blocks per program with computed tile stores -- identical
    /// per-block op sequence (bit-identical by construction; each
    /// block's max/scale/ladder/pack is independent). `TILE` is the
    /// packed-bytes tile length (16 x blocks-per-program); the host
    /// passes TILE = 16*TBL so the grid is blocks/TBL.
    #[cutile::entry()]
    pub unsafe fn mxfp4_quantize_blocks<const TBL: i32>(
        grid_hint: &mut Tensor<u8, { [TBL] }>,
        packed: &Tensor<u8, { [-1] }>,
        scales: &Tensor<u8, { [-1] }>,
        x: &Tensor<f32, { [-1] }>,
    ) {
        // the grid comes from grid_hint's [TBL] partition (blocks/TBL
        // programs); grid_hint is never read or stored -- a full-mut
        // re-partition of the grid-setting arg is scoped to the
        // PROGRAM'S OWN TILE (the partition grammar's constraint, the
        // conv-history CUDA-719 class), so packed/scales/x stay RAW
        // here and take computed-index access.
        let pid = program_id(0);
        let part_x = x.partition(shape![16]);
        let mut part_p = packed.partition_full_mut(shape![16]);
        let mut part_s = scales.partition_full_mut(shape![1]);
        let mut tb: i32 = 0;
        while tb < TBL {
            let blk_id = pid * TBL + tb;
            let a: Tile<f32, { [16] }> = part_x.load([blk_id * 2]);
            let b: Tile<f32, { [16] }> = part_x.load([blk_id * 2 + 1]);
            let zero_f: Tile<f32, { [16] }> = broadcast_scalar(0.0_f32, shape![16]);
            let abs_a: Tile<f32, { [16] }> = select(gt_tile(a, zero_f), a, zero_f - a);
            let abs_b: Tile<f32, { [16] }> = select(gt_tile(b, zero_f), b, zero_f - b);
            let max_a: Tile<f32, { [] }> = reduce_max(abs_a, 0i32);
            let max_b: Tile<f32, { [] }> = reduce_max(abs_b, 0i32);
            let max_ab: Tile<f32, { [] }> = maxf(max_a, max_b, nan::Disabled, ftz::Disabled);
            let max_t: Tile<f32, { [1] }> = max_ab.reshape(shape![1]);
            // scale = 2^ceil(log2(max/6)) (compute_ue8m0_scale), e in [1,254]
            let six: Tile<f32, { [1] }> = broadcast_scalar(6.0_f32, shape![1]);
            let ratio: Tile<f32, { [1] }> = max_t / six;
            let log2e: Tile<f32, { [1] }> = broadcast_scalar(1.4426950408889634_f32, shape![1]);
            let l2: Tile<f32, { [1] }> = log(ratio) * log2e;
            let fl: Tile<f32, { [1] }> = floor(l2);
            let one_f1: Tile<f32, { [1] }> = broadcast_scalar(1.0_f32, shape![1]);
            let zero_f1: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
            let ceil_l2: Tile<f32, { [1] }> = fl + select(gt_tile(l2, fl), one_f1, zero_f1);
            let e127: Tile<f32, { [1] }> = ceil_l2 + broadcast_scalar(127.0_f32, shape![1]);
            let e_clamped: Tile<f32, { [1] }> = minf(
                maxf(
                    e127,
                    broadcast_scalar(1.0_f32, shape![1]),
                    nan::Disabled,
                    ftz::Disabled,
                ),
                broadcast_scalar(254.0_f32, shape![1]),
                nan::Disabled,
                ftz::Disabled,
            );
            let magic_bias1: Tile<f32, { [1] }> = broadcast_scalar(8388608.0_f32, shape![1]);
            let e_bits: Tile<u32, { [1] }> = andi(
                bitcast(e_clamped + magic_bias1),
                broadcast_scalar(0xFF_u32, shape![1]),
            );
            // scale value = 2^(e-127)
            let scale_pow2: Tile<f32, { [1] }> = bitcast(shli(
                e_bits,
                broadcast_scalar(23_u32, shape![1]),
                overflow::NoUnsignedWrap,
            ));
            let qa: Tile<f32, { [16] }> = a / scale_pow2.broadcast(shape![16]);
            let qb: Tile<f32, { [16] }> = b / scale_pow2.broadcast(shape![16]);
            let abs_qa: Tile<f32, { [16] }> = select(gt_tile(qa, zero_f), qa, zero_f - qa);
            let abs_qb: Tile<f32, { [16] }> = select(gt_tile(qb, zero_f), qb, zero_f - qb);
            // the E2M1 midpoint ladder, INLINED (the DSL rejects closures
            // as standalone values) -- midpoint boundaries, ties up
            let ladder_a: Tile<f32, { [16] }> = select(
                lt_tile(abs_qa, broadcast_scalar(0.25_f32, shape![16])),
                broadcast_scalar(0.0_f32, shape![16]),
                select(
                    lt_tile(abs_qa, broadcast_scalar(0.75_f32, shape![16])),
                    broadcast_scalar(1.0_f32, shape![16]),
                    select(
                        lt_tile(abs_qa, broadcast_scalar(1.25_f32, shape![16])),
                        broadcast_scalar(2.0_f32, shape![16]),
                        select(
                            lt_tile(abs_qa, broadcast_scalar(1.75_f32, shape![16])),
                            broadcast_scalar(3.0_f32, shape![16]),
                            select(
                                lt_tile(abs_qa, broadcast_scalar(2.5_f32, shape![16])),
                                broadcast_scalar(4.0_f32, shape![16]),
                                select(
                                    lt_tile(abs_qa, broadcast_scalar(3.5_f32, shape![16])),
                                    broadcast_scalar(5.0_f32, shape![16]),
                                    select(
                                        lt_tile(abs_qa, broadcast_scalar(5.0_f32, shape![16])),
                                        broadcast_scalar(6.0_f32, shape![16]),
                                        broadcast_scalar(7.0_f32, shape![16]),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            );
            let ladder_b: Tile<f32, { [16] }> = select(
                lt_tile(abs_qb, broadcast_scalar(0.25_f32, shape![16])),
                broadcast_scalar(0.0_f32, shape![16]),
                select(
                    lt_tile(abs_qb, broadcast_scalar(0.75_f32, shape![16])),
                    broadcast_scalar(1.0_f32, shape![16]),
                    select(
                        lt_tile(abs_qb, broadcast_scalar(1.25_f32, shape![16])),
                        broadcast_scalar(2.0_f32, shape![16]),
                        select(
                            lt_tile(abs_qb, broadcast_scalar(1.75_f32, shape![16])),
                            broadcast_scalar(3.0_f32, shape![16]),
                            select(
                                lt_tile(abs_qb, broadcast_scalar(2.5_f32, shape![16])),
                                broadcast_scalar(4.0_f32, shape![16]),
                                select(
                                    lt_tile(abs_qb, broadcast_scalar(3.5_f32, shape![16])),
                                    broadcast_scalar(5.0_f32, shape![16]),
                                    select(
                                        lt_tile(abs_qb, broadcast_scalar(5.0_f32, shape![16])),
                                        broadcast_scalar(6.0_f32, shape![16]),
                                        broadcast_scalar(7.0_f32, shape![16]),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            );
            let idx_a: Tile<f32, { [16] }> = ladder_a;
            let idx_b: Tile<f32, { [16] }> = ladder_b;
            let mb: Tile<f32, { [16] }> = broadcast_scalar(8388608.0_f32, shape![16]);
            let nib_a: Tile<u32, { [16] }> =
                andi(bitcast(idx_a + mb), broadcast_scalar(0x7_u32, shape![16]));
            let nib_b: Tile<u32, { [16] }> =
                andi(bitcast(idx_b + mb), broadcast_scalar(0x7_u32, shape![16]));
            // the sign mask as 1<<31 (the JIT literal parser overflows at 2^31)
            let sign_mask: Tile<u32, { [16] }> = shli(
                broadcast_scalar(1_u32, shape![16]),
                broadcast_scalar(31_u32, shape![16]),
                overflow::NoUnsignedWrap,
            );
            let sign_a: Tile<u32, { [16] }> = shri(
                andi(bitcast(a), sign_mask),
                broadcast_scalar(28_u32, shape![16]),
            );
            let sign_b: Tile<u32, { [16] }> = shri(
                andi(bitcast(b), sign_mask),
                broadcast_scalar(28_u32, shape![16]),
            );
            let sa: Tile<u32, { [16] }> = ori(nib_a, sign_a);
            let sb: Tile<u32, { [16] }> = ori(nib_b, sign_b);
            // byte j = lo(elem j) | hi(elem j+16) << 4 -- elementwise pairing
            let bytes: Tile<u32, { [16] }> = ori(
                sa,
                shli(
                    sb,
                    broadcast_scalar(4_u32, shape![16]),
                    overflow::NoUnsignedWrap,
                ),
            );
            let bytes8: Tile<u8, { [16] }> = trunci(bytes, overflow::NoUnsignedWrap);
            part_p.store(bytes8, [blk_id]);
            // the scale byte at the computed block index
            let scale8: Tile<u8, { [1] }> = trunci(e_bits, overflow::NoUnsignedWrap);
            part_s.store(scale8, [blk_id]);
            tb = tb + 1;
        }
    }
    /// #50 rung 5 lever 2 — the ROW-SELECTIVE quantizer: the g16 padding (16-row
    /// groups for the mma's m16 tile at r real slots) made the full-buffer
    /// quantizer walk g16/r x the valid rows. This kernel walks ONLY the r
    /// valid rows via `row_src` (slot -> padded row), keeping the per-block
    /// op sequence IDENTICAL to `mxfp4_quantize_blocks` (bit-identical for
    /// the valid rows by construction). The pad rows of packed/scales keep
    /// their previous contents — stale quantized bytes, always finite (e
    /// clamped to [1,254] by every writer); the mma's pad-row outputs are
    /// never read by the gather (row_src rows only).
    #[cutile::entry()]
    pub unsafe fn mxfp4_quantize_rows_sel<const TBL: i32>(
        grid_hint: &mut Tensor<u8, { [TBL] }>,
        packed: &Tensor<u8, { [-1] }>,
        scales: &Tensor<u8, { [-1] }>,
        x: &Tensor<f32, { [-1] }>,
        row_src: &Tensor<i32, { [-1] }>,
        r: i32,
        k: i32,
    ) {
        let pid = program_id(0);
        let kb = k / 32;
        let part_x = x.partition(shape![16]);
        let mut part_p = packed.partition_full_mut(shape![16]);
        let mut part_s = scales.partition_full_mut(shape![1]);
        let rs = row_src.partition(shape![1]);
        let mut tb: i32 = 0;
        while tb < TBL {
            let vblk = pid * TBL + tb;
            if vblk < r * kb {
                let slot = vblk / kb;
                let cb = vblk - slot * kb;
                let prow_t: Tile<i32, { [1] }> = rs.load([slot]);
                let prow: i32 = tile_to_scalar(prow_t.reshape(shape![]));
                let xt: i32 = prow * k + cb * 32;
                let a: Tile<f32, { [16] }> = part_x.load([xt / 16]);
                let b: Tile<f32, { [16] }> = part_x.load([xt / 16 + 1]);
                let zero_f: Tile<f32, { [16] }> = broadcast_scalar(0.0_f32, shape![16]);
                let abs_a: Tile<f32, { [16] }> = select(gt_tile(a, zero_f), a, zero_f - a);
                let abs_b: Tile<f32, { [16] }> = select(gt_tile(b, zero_f), b, zero_f - b);
                let max_a: Tile<f32, { [] }> = reduce_max(abs_a, 0i32);
                let max_b: Tile<f32, { [] }> = reduce_max(abs_b, 0i32);
                let max_ab: Tile<f32, { [] }> = maxf(max_a, max_b, nan::Disabled, ftz::Disabled);
                let max_t: Tile<f32, { [1] }> = max_ab.reshape(shape![1]);
                // scale = 2^ceil(log2(max/6)) (compute_ue8m0_scale), e in [1,254]
                let six: Tile<f32, { [1] }> = broadcast_scalar(6.0_f32, shape![1]);
                let ratio: Tile<f32, { [1] }> = max_t / six;
                let log2e: Tile<f32, { [1] }> = broadcast_scalar(1.4426950408889634_f32, shape![1]);
                let l2: Tile<f32, { [1] }> = log(ratio) * log2e;
                let fl: Tile<f32, { [1] }> = floor(l2);
                let one_f1: Tile<f32, { [1] }> = broadcast_scalar(1.0_f32, shape![1]);
                let zero_f1: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
                let ceil_l2: Tile<f32, { [1] }> = fl + select(gt_tile(l2, fl), one_f1, zero_f1);
                let e127: Tile<f32, { [1] }> = ceil_l2 + broadcast_scalar(127.0_f32, shape![1]);
                let e_clamped: Tile<f32, { [1] }> = minf(
                    maxf(
                        e127,
                        broadcast_scalar(1.0_f32, shape![1]),
                        nan::Disabled,
                        ftz::Disabled,
                    ),
                    broadcast_scalar(254.0_f32, shape![1]),
                    nan::Disabled,
                    ftz::Disabled,
                );
                let magic_bias1: Tile<f32, { [1] }> = broadcast_scalar(8388608.0_f32, shape![1]);
                let e_bits: Tile<u32, { [1] }> = andi(
                    bitcast(e_clamped + magic_bias1),
                    broadcast_scalar(0xFF_u32, shape![1]),
                );
                // scale value = 2^(e-127)
                let scale_pow2: Tile<f32, { [1] }> = bitcast(shli(
                    e_bits,
                    broadcast_scalar(23_u32, shape![1]),
                    overflow::NoUnsignedWrap,
                ));
                let qa: Tile<f32, { [16] }> = a / scale_pow2.broadcast(shape![16]);
                let qb: Tile<f32, { [16] }> = b / scale_pow2.broadcast(shape![16]);
                let abs_qa: Tile<f32, { [16] }> = select(gt_tile(qa, zero_f), qa, zero_f - qa);
                let abs_qb: Tile<f32, { [16] }> = select(gt_tile(qb, zero_f), qb, zero_f - qb);
                // the E2M1 midpoint ladder, INLINED (the DSL rejects closures
                // as standalone values) -- midpoint boundaries, ties up
                let ladder_a: Tile<f32, { [16] }> = select(
                    lt_tile(abs_qa, broadcast_scalar(0.25_f32, shape![16])),
                    broadcast_scalar(0.0_f32, shape![16]),
                    select(
                        lt_tile(abs_qa, broadcast_scalar(0.75_f32, shape![16])),
                        broadcast_scalar(1.0_f32, shape![16]),
                        select(
                            lt_tile(abs_qa, broadcast_scalar(1.25_f32, shape![16])),
                            broadcast_scalar(2.0_f32, shape![16]),
                            select(
                                lt_tile(abs_qa, broadcast_scalar(1.75_f32, shape![16])),
                                broadcast_scalar(3.0_f32, shape![16]),
                                select(
                                    lt_tile(abs_qa, broadcast_scalar(2.5_f32, shape![16])),
                                    broadcast_scalar(4.0_f32, shape![16]),
                                    select(
                                        lt_tile(abs_qa, broadcast_scalar(3.5_f32, shape![16])),
                                        broadcast_scalar(5.0_f32, shape![16]),
                                        select(
                                            lt_tile(abs_qa, broadcast_scalar(5.0_f32, shape![16])),
                                            broadcast_scalar(6.0_f32, shape![16]),
                                            broadcast_scalar(7.0_f32, shape![16]),
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                );
                let ladder_b: Tile<f32, { [16] }> = select(
                    lt_tile(abs_qb, broadcast_scalar(0.25_f32, shape![16])),
                    broadcast_scalar(0.0_f32, shape![16]),
                    select(
                        lt_tile(abs_qb, broadcast_scalar(0.75_f32, shape![16])),
                        broadcast_scalar(1.0_f32, shape![16]),
                        select(
                            lt_tile(abs_qb, broadcast_scalar(1.25_f32, shape![16])),
                            broadcast_scalar(2.0_f32, shape![16]),
                            select(
                                lt_tile(abs_qb, broadcast_scalar(1.75_f32, shape![16])),
                                broadcast_scalar(3.0_f32, shape![16]),
                                select(
                                    lt_tile(abs_qb, broadcast_scalar(2.5_f32, shape![16])),
                                    broadcast_scalar(4.0_f32, shape![16]),
                                    select(
                                        lt_tile(abs_qb, broadcast_scalar(3.5_f32, shape![16])),
                                        broadcast_scalar(5.0_f32, shape![16]),
                                        select(
                                            lt_tile(abs_qb, broadcast_scalar(5.0_f32, shape![16])),
                                            broadcast_scalar(6.0_f32, shape![16]),
                                            broadcast_scalar(7.0_f32, shape![16]),
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                );
                let idx_a: Tile<f32, { [16] }> = ladder_a;
                let idx_b: Tile<f32, { [16] }> = ladder_b;
                let mb: Tile<f32, { [16] }> = broadcast_scalar(8388608.0_f32, shape![16]);
                let nib_a: Tile<u32, { [16] }> =
                    andi(bitcast(idx_a + mb), broadcast_scalar(0x7_u32, shape![16]));
                let nib_b: Tile<u32, { [16] }> =
                    andi(bitcast(idx_b + mb), broadcast_scalar(0x7_u32, shape![16]));
                // the sign mask as 1<<31 (the JIT literal parser overflows at 2^31)
                let sign_mask: Tile<u32, { [16] }> = shli(
                    broadcast_scalar(1_u32, shape![16]),
                    broadcast_scalar(31_u32, shape![16]),
                    overflow::NoUnsignedWrap,
                );
                let sign_a: Tile<u32, { [16] }> = shri(
                    andi(bitcast(a), sign_mask),
                    broadcast_scalar(28_u32, shape![16]),
                );
                let sign_b: Tile<u32, { [16] }> = shri(
                    andi(bitcast(b), sign_mask),
                    broadcast_scalar(28_u32, shape![16]),
                );
                let sa: Tile<u32, { [16] }> = ori(nib_a, sign_a);
                let sb: Tile<u32, { [16] }> = ori(nib_b, sign_b);
                // byte j = lo(elem j) | hi(elem j+16) << 4 -- elementwise pairing
                let bytes: Tile<u32, { [16] }> = ori(
                    sa,
                    shli(
                        sb,
                        broadcast_scalar(4_u32, shape![16]),
                        overflow::NoUnsignedWrap,
                    ),
                );
                let bytes8: Tile<u8, { [16] }> = trunci(bytes, overflow::NoUnsignedWrap);
                part_p.store(bytes8, [prow * kb + cb]);
                // the scale byte at the computed block index
                let scale8: Tile<u8, { [1] }> = trunci(e_bits, overflow::NoUnsignedWrap);
                part_s.store(scale8, [prow * kb + cb]);
            }
            tb = tb + 1;
        }
    }
    /// #50 rung 5 lever 2 — the ROW-SELECTIVE FUSED clamp+quantize: the wide
    /// clamp's op sequence (`tanh(v/limit)*limit`, relu, square — the rung-1
    /// port trap, band-absorbed) applied INLINE on the loaded tiles before
    /// the quantize math, so the act_pad intermediate is read once and the
    /// standalone clamp launch disappears. Bit-identical to the
    /// clamp-then-quantize pair for the valid rows (elementwise op sequence
    /// unchanged; the [16]-tile width changes nothing elementwise).
    #[cutile::entry()]
    pub unsafe fn relu_clamp_sq_quantize_rows_sel<const TBL: i32>(
        grid_hint: &mut Tensor<u8, { [TBL] }>,
        packed: &Tensor<u8, { [-1] }>,
        scales: &Tensor<u8, { [-1] }>,
        x: &Tensor<f32, { [-1] }>,
        row_src: &Tensor<i32, { [-1] }>,
        r: i32,
        k: i32,
        limit: f32,
    ) {
        let pid = program_id(0);
        let kb = k / 32;
        let part_x = x.partition(shape![16]);
        let mut part_p = packed.partition_full_mut(shape![16]);
        let mut part_s = scales.partition_full_mut(shape![1]);
        let rs = row_src.partition(shape![1]);
        let mut tb: i32 = 0;
        while tb < TBL {
            let vblk = pid * TBL + tb;
            if vblk < r * kb {
                let slot = vblk / kb;
                let cb = vblk - slot * kb;
                let prow_t: Tile<i32, { [1] }> = rs.load([slot]);
                let prow: i32 = tile_to_scalar(prow_t.reshape(shape![]));
                let xt: i32 = prow * k + cb * 32;
                let a: Tile<f32, { [16] }> = part_x.load([xt / 16]);
                let b: Tile<f32, { [16] }> = part_x.load([xt / 16 + 1]);
                let lim16: Tile<f32, { [16] }> = broadcast_scalar(limit, shape![16]);
                let t_a: Tile<f32, { [16] }> = tanh(a / lim16);
                let c_a: Tile<f32, { [16] }> = t_a * lim16;
                let z16: Tile<f32, { [16] }> = broadcast_scalar(0.0_f32, shape![16]);
                let rr_a: Tile<f32, { [16] }> = select(gt_tile(c_a, z16), c_a, z16);
                let a: Tile<f32, { [16] }> = rr_a * rr_a;
                let t_b: Tile<f32, { [16] }> = tanh(b / lim16);
                let c_b: Tile<f32, { [16] }> = t_b * lim16;
                let rr_b: Tile<f32, { [16] }> = select(gt_tile(c_b, z16), c_b, z16);
                let b: Tile<f32, { [16] }> = rr_b * rr_b;
                let zero_f: Tile<f32, { [16] }> = broadcast_scalar(0.0_f32, shape![16]);
                let abs_a: Tile<f32, { [16] }> = select(gt_tile(a, zero_f), a, zero_f - a);
                let abs_b: Tile<f32, { [16] }> = select(gt_tile(b, zero_f), b, zero_f - b);
                let max_a: Tile<f32, { [] }> = reduce_max(abs_a, 0i32);
                let max_b: Tile<f32, { [] }> = reduce_max(abs_b, 0i32);
                let max_ab: Tile<f32, { [] }> = maxf(max_a, max_b, nan::Disabled, ftz::Disabled);
                let max_t: Tile<f32, { [1] }> = max_ab.reshape(shape![1]);
                // scale = 2^ceil(log2(max/6)) (compute_ue8m0_scale), e in [1,254]
                let six: Tile<f32, { [1] }> = broadcast_scalar(6.0_f32, shape![1]);
                let ratio: Tile<f32, { [1] }> = max_t / six;
                let log2e: Tile<f32, { [1] }> = broadcast_scalar(1.4426950408889634_f32, shape![1]);
                let l2: Tile<f32, { [1] }> = log(ratio) * log2e;
                let fl: Tile<f32, { [1] }> = floor(l2);
                let one_f1: Tile<f32, { [1] }> = broadcast_scalar(1.0_f32, shape![1]);
                let zero_f1: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
                let ceil_l2: Tile<f32, { [1] }> = fl + select(gt_tile(l2, fl), one_f1, zero_f1);
                let e127: Tile<f32, { [1] }> = ceil_l2 + broadcast_scalar(127.0_f32, shape![1]);
                let e_clamped: Tile<f32, { [1] }> = minf(
                    maxf(
                        e127,
                        broadcast_scalar(1.0_f32, shape![1]),
                        nan::Disabled,
                        ftz::Disabled,
                    ),
                    broadcast_scalar(254.0_f32, shape![1]),
                    nan::Disabled,
                    ftz::Disabled,
                );
                let magic_bias1: Tile<f32, { [1] }> = broadcast_scalar(8388608.0_f32, shape![1]);
                let e_bits: Tile<u32, { [1] }> = andi(
                    bitcast(e_clamped + magic_bias1),
                    broadcast_scalar(0xFF_u32, shape![1]),
                );
                // scale value = 2^(e-127)
                let scale_pow2: Tile<f32, { [1] }> = bitcast(shli(
                    e_bits,
                    broadcast_scalar(23_u32, shape![1]),
                    overflow::NoUnsignedWrap,
                ));
                let qa: Tile<f32, { [16] }> = a / scale_pow2.broadcast(shape![16]);
                let qb: Tile<f32, { [16] }> = b / scale_pow2.broadcast(shape![16]);
                let abs_qa: Tile<f32, { [16] }> = select(gt_tile(qa, zero_f), qa, zero_f - qa);
                let abs_qb: Tile<f32, { [16] }> = select(gt_tile(qb, zero_f), qb, zero_f - qb);
                // the E2M1 midpoint ladder, INLINED (the DSL rejects closures
                // as standalone values) -- midpoint boundaries, ties up
                let ladder_a: Tile<f32, { [16] }> = select(
                    lt_tile(abs_qa, broadcast_scalar(0.25_f32, shape![16])),
                    broadcast_scalar(0.0_f32, shape![16]),
                    select(
                        lt_tile(abs_qa, broadcast_scalar(0.75_f32, shape![16])),
                        broadcast_scalar(1.0_f32, shape![16]),
                        select(
                            lt_tile(abs_qa, broadcast_scalar(1.25_f32, shape![16])),
                            broadcast_scalar(2.0_f32, shape![16]),
                            select(
                                lt_tile(abs_qa, broadcast_scalar(1.75_f32, shape![16])),
                                broadcast_scalar(3.0_f32, shape![16]),
                                select(
                                    lt_tile(abs_qa, broadcast_scalar(2.5_f32, shape![16])),
                                    broadcast_scalar(4.0_f32, shape![16]),
                                    select(
                                        lt_tile(abs_qa, broadcast_scalar(3.5_f32, shape![16])),
                                        broadcast_scalar(5.0_f32, shape![16]),
                                        select(
                                            lt_tile(abs_qa, broadcast_scalar(5.0_f32, shape![16])),
                                            broadcast_scalar(6.0_f32, shape![16]),
                                            broadcast_scalar(7.0_f32, shape![16]),
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                );
                let ladder_b: Tile<f32, { [16] }> = select(
                    lt_tile(abs_qb, broadcast_scalar(0.25_f32, shape![16])),
                    broadcast_scalar(0.0_f32, shape![16]),
                    select(
                        lt_tile(abs_qb, broadcast_scalar(0.75_f32, shape![16])),
                        broadcast_scalar(1.0_f32, shape![16]),
                        select(
                            lt_tile(abs_qb, broadcast_scalar(1.25_f32, shape![16])),
                            broadcast_scalar(2.0_f32, shape![16]),
                            select(
                                lt_tile(abs_qb, broadcast_scalar(1.75_f32, shape![16])),
                                broadcast_scalar(3.0_f32, shape![16]),
                                select(
                                    lt_tile(abs_qb, broadcast_scalar(2.5_f32, shape![16])),
                                    broadcast_scalar(4.0_f32, shape![16]),
                                    select(
                                        lt_tile(abs_qb, broadcast_scalar(3.5_f32, shape![16])),
                                        broadcast_scalar(5.0_f32, shape![16]),
                                        select(
                                            lt_tile(abs_qb, broadcast_scalar(5.0_f32, shape![16])),
                                            broadcast_scalar(6.0_f32, shape![16]),
                                            broadcast_scalar(7.0_f32, shape![16]),
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                );
                let idx_a: Tile<f32, { [16] }> = ladder_a;
                let idx_b: Tile<f32, { [16] }> = ladder_b;
                let mb: Tile<f32, { [16] }> = broadcast_scalar(8388608.0_f32, shape![16]);
                let nib_a: Tile<u32, { [16] }> =
                    andi(bitcast(idx_a + mb), broadcast_scalar(0x7_u32, shape![16]));
                let nib_b: Tile<u32, { [16] }> =
                    andi(bitcast(idx_b + mb), broadcast_scalar(0x7_u32, shape![16]));
                // the sign mask as 1<<31 (the JIT literal parser overflows at 2^31)
                let sign_mask: Tile<u32, { [16] }> = shli(
                    broadcast_scalar(1_u32, shape![16]),
                    broadcast_scalar(31_u32, shape![16]),
                    overflow::NoUnsignedWrap,
                );
                let sign_a: Tile<u32, { [16] }> = shri(
                    andi(bitcast(a), sign_mask),
                    broadcast_scalar(28_u32, shape![16]),
                );
                let sign_b: Tile<u32, { [16] }> = shri(
                    andi(bitcast(b), sign_mask),
                    broadcast_scalar(28_u32, shape![16]),
                );
                let sa: Tile<u32, { [16] }> = ori(nib_a, sign_a);
                let sb: Tile<u32, { [16] }> = ori(nib_b, sign_b);
                // byte j = lo(elem j) | hi(elem j+16) << 4 -- elementwise pairing
                let bytes: Tile<u32, { [16] }> = ori(
                    sa,
                    shli(
                        sb,
                        broadcast_scalar(4_u32, shape![16]),
                        overflow::NoUnsignedWrap,
                    ),
                );
                let bytes8: Tile<u8, { [16] }> = trunci(bytes, overflow::NoUnsignedWrap);
                part_p.store(bytes8, [prow * kb + cb]);
                // the scale byte at the computed block index
                let scale8: Tile<u8, { [1] }> = trunci(e_bits, overflow::NoUnsignedWrap);
                part_s.store(scale8, [prow * kb + cb]);
            }
            tb = tb + 1;
        }
    }

    /// The scalar rows-GEMV over the REPACKED staging layout (the accurate
    /// tier): per row `[KB*16 data bytes][KB scale bytes]` -- the 16-byte
    /// data blocks are word-aligned (no 17-byte window math), scales at
    /// `row_base + KB*16`. One program per output element (the same
    /// grid discipline as the original kernel; f32 activations, the
    /// ggml-faithful per-row scales -- probe-verified end to end).
    #[cutile::entry()]
    pub fn mxfp4_rows_gemm_repacked<const KB: i32>(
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

        let row_bytes = KB * 17; // repacked: KB*16 data + KB scales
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
        let denorm0: Tile<f32, { [1] }> = bitcast(broadcast_scalar(0x00200000_u32, shape![1]));

        let mut acc: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);

        let mut blk: i32 = 0;
        while blk < KB {
            // the scale byte lives in the row's scale region (byte KB*16
            // + blk), read through its word: (KB*16 + blk)/4, byte (blk%4)
            let sc_word_idx = row_w + (KB * 16 + blk) / 4;
            let sc_word: Tile<u32, { [1] }> = part_w.load([sc_word_idx]);
            let sc_byte_shift: Tile<u32, { [1] }> =
                broadcast_scalar((((KB * 16 + blk) % 4) * 8) as u32, shape![1]);
            let sc_bits: Tile<u32, { [1] }> = andi(shri(sc_word, sc_byte_shift), mask_ff);
            let pow2_full: Tile<f32, { [1] }> =
                bitcast(shli(sc_bits, shift_23, overflow::NoUnsignedWrap));
            let scale_half: Tile<f32, { [1] }> = pow2_full * half;
            let scale: Tile<f32, { [1] }> = select(eq_tile(sc_bits, zero_u), denorm0, scale_half);

            // 16 data bytes: byte j = word j/4 -- no `match` on runtime
            // values (the JIT rejects it); reload the word per byte (L1)
            let mut j: i32 = 0;
            while j < 16 {
                let word: Tile<u32, { [1] }> = part_w.load([row_w + blk * 4 + j / 4]);
                let bshift: u32 = ((j % 4) * 8) as u32;
                let byte: Tile<u32, { [1] }> =
                    andi(shri(word, broadcast_scalar(bshift, shape![1])), mask_ff);
                let lo: Tile<u32, { [1] }> = andi(byte, mask_f);
                let hi: Tile<u32, { [1] }> = shri(byte, shift_4);

                let e2_lo: Tile<u32, { [1] }> = andi(shri(lo, shift_1), mask_3);
                let m_lo: Tile<u32, { [1] }> = andi(lo, mask_1);
                let e2_hi: Tile<u32, { [1] }> = andi(shri(hi, shift_1), mask_3);
                let m_hi: Tile<u32, { [1] }> = andi(hi, mask_1);

                let shifted_lo: Tile<u32, { [1] }> = shri(
                    shli(ori(m_lo, two), e2_lo, overflow::NoUnsignedWrap),
                    shift_1,
                );
                let kv_lo: Tile<u32, { [1] }> = select(eq_tile(e2_lo, zero_u), m_lo, shifted_lo);
                let shifted_hi: Tile<u32, { [1] }> = shri(
                    shli(ori(m_hi, two), e2_hi, overflow::NoUnsignedWrap),
                    shift_1,
                );
                let kv_hi: Tile<u32, { [1] }> = select(eq_tile(e2_hi, zero_u), m_hi, shifted_hi);

                let kvf_lo: Tile<f32, { [1] }> = bitcast(ori(kv_lo, magic)) - bias;
                let kvf_hi: Tile<f32, { [1] }> = bitcast(ori(kv_hi, magic)) - bias;
                let s_lo: Tile<u32, { [1] }> = andi(lo, mask_8);
                let s_hi: Tile<u32, { [1] }> = andi(hi, mask_8);
                let sign_lo: Tile<f32, { [1] }> =
                    bitcast(ori(one_pos, shli(s_lo, shift_28, overflow::NoUnsignedWrap)));
                let sign_hi: Tile<f32, { [1] }> =
                    bitcast(ori(one_pos, shli(s_hi, shift_28, overflow::NoUnsignedWrap)));

                let w_lo: Tile<f32, { [1] }> = kvf_lo * sign_lo * scale;
                let w_hi: Tile<f32, { [1] }> = kvf_hi * sign_hi * scale;

                let x_lo: Tile<f32, { [1] }> = part_x.load([x_base + blk * 32 + j]);
                let x_hi: Tile<f32, { [1] }> = part_x.load([x_base + blk * 32 + 16 + j]);
                acc = acc + w_lo * x_lo;
                acc = acc + w_hi * x_hi;
                j = j + 1;
            }
            blk = blk + 1;
        }
        z.store(acc);
    }

    /// The MXFP4 activation quantizer (stage 2b): one program per
    /// (row, 32-element block). The `packed` arg's [16]-byte tile blocks
    /// set the grid (rows*K/32 programs -- exactly the block count);
    /// `scales` stores one UE8M0 byte per program at a computed index.
    ///
    /// Writes the GGML SPLIT-nibble layout (byte j: lo = element j, hi =
    /// element j+16) so the weights' native bytes unpack consistently
    /// (the dot is permute-invariant when both sides share the order).
    /// The E2M1 ladder uses midpoints (the CPU reference's exact-tie
    /// even-index rule differs on measure-zero inputs -- the noted
    /// class).
    #[cutile::entry()]
    pub unsafe fn mxfp4_quantize_block(
        packed: &mut Tensor<u8, { [16] }>,
        scales: &Tensor<u8, { [-1] }>,
        x: &Tensor<f32, { [-1] }>,
    ) {
        let pid = program_id(0);
        let part_x = x.partition(shape![16]);
        let a: Tile<f32, { [16] }> = part_x.load([pid * 2]);
        let b: Tile<f32, { [16] }> = part_x.load([pid * 2 + 1]);
        let zero_f: Tile<f32, { [16] }> = broadcast_scalar(0.0_f32, shape![16]);
        let abs_a: Tile<f32, { [16] }> = select(gt_tile(a, zero_f), a, zero_f - a);
        let abs_b: Tile<f32, { [16] }> = select(gt_tile(b, zero_f), b, zero_f - b);
        let max_a: Tile<f32, { [] }> = reduce_max(abs_a, 0i32);
        let max_b: Tile<f32, { [] }> = reduce_max(abs_b, 0i32);
        let max_ab: Tile<f32, { [] }> = maxf(max_a, max_b, nan::Disabled, ftz::Disabled);
        let max_t: Tile<f32, { [1] }> = max_ab.reshape(shape![1]);
        // scale = 2^ceil(log2(max/6)) (compute_ue8m0_scale), e in [1,254]
        let six: Tile<f32, { [1] }> = broadcast_scalar(6.0_f32, shape![1]);
        let ratio: Tile<f32, { [1] }> = max_t / six;
        let log2e: Tile<f32, { [1] }> = broadcast_scalar(1.4426950408889634_f32, shape![1]);
        let l2: Tile<f32, { [1] }> = log(ratio) * log2e;
        let fl: Tile<f32, { [1] }> = floor(l2);
        let one_f1: Tile<f32, { [1] }> = broadcast_scalar(1.0_f32, shape![1]);
        let zero_f1: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
        let ceil_l2: Tile<f32, { [1] }> = fl + select(gt_tile(l2, fl), one_f1, zero_f1);
        let e127: Tile<f32, { [1] }> = ceil_l2 + broadcast_scalar(127.0_f32, shape![1]);
        let e_clamped: Tile<f32, { [1] }> = minf(
            maxf(
                e127,
                broadcast_scalar(1.0_f32, shape![1]),
                nan::Disabled,
                ftz::Disabled,
            ),
            broadcast_scalar(254.0_f32, shape![1]),
            nan::Disabled,
            ftz::Disabled,
        );
        let magic_bias1: Tile<f32, { [1] }> = broadcast_scalar(8388608.0_f32, shape![1]);
        let e_bits: Tile<u32, { [1] }> = andi(
            bitcast(e_clamped + magic_bias1),
            broadcast_scalar(0xFF_u32, shape![1]),
        );
        // scale value = 2^(e-127)
        let scale_pow2: Tile<f32, { [1] }> = bitcast(shli(
            e_bits,
            broadcast_scalar(23_u32, shape![1]),
            overflow::NoUnsignedWrap,
        ));
        let qa: Tile<f32, { [16] }> = a / scale_pow2.broadcast(shape![16]);
        let qb: Tile<f32, { [16] }> = b / scale_pow2.broadcast(shape![16]);
        let abs_qa: Tile<f32, { [16] }> = select(gt_tile(qa, zero_f), qa, zero_f - qa);
        let abs_qb: Tile<f32, { [16] }> = select(gt_tile(qb, zero_f), qb, zero_f - qb);
        // the E2M1 midpoint ladder, INLINED (the DSL rejects closures as
        // standalone values) -- midpoint boundaries, ties up (the CPU
        // reference's exact-tie even-index rule differs on measure-zero
        // inputs; the noted class)
        let ladder_a: Tile<f32, { [16] }> = select(
            lt_tile(abs_qa, broadcast_scalar(0.25_f32, shape![16])),
            broadcast_scalar(0.0_f32, shape![16]),
            select(
                lt_tile(abs_qa, broadcast_scalar(0.75_f32, shape![16])),
                broadcast_scalar(1.0_f32, shape![16]),
                select(
                    lt_tile(abs_qa, broadcast_scalar(1.25_f32, shape![16])),
                    broadcast_scalar(2.0_f32, shape![16]),
                    select(
                        lt_tile(abs_qa, broadcast_scalar(1.75_f32, shape![16])),
                        broadcast_scalar(3.0_f32, shape![16]),
                        select(
                            lt_tile(abs_qa, broadcast_scalar(2.5_f32, shape![16])),
                            broadcast_scalar(4.0_f32, shape![16]),
                            select(
                                lt_tile(abs_qa, broadcast_scalar(3.5_f32, shape![16])),
                                broadcast_scalar(5.0_f32, shape![16]),
                                select(
                                    lt_tile(abs_qa, broadcast_scalar(5.0_f32, shape![16])),
                                    broadcast_scalar(6.0_f32, shape![16]),
                                    broadcast_scalar(7.0_f32, shape![16]),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        );
        let ladder_b: Tile<f32, { [16] }> = select(
            lt_tile(abs_qb, broadcast_scalar(0.25_f32, shape![16])),
            broadcast_scalar(0.0_f32, shape![16]),
            select(
                lt_tile(abs_qb, broadcast_scalar(0.75_f32, shape![16])),
                broadcast_scalar(1.0_f32, shape![16]),
                select(
                    lt_tile(abs_qb, broadcast_scalar(1.25_f32, shape![16])),
                    broadcast_scalar(2.0_f32, shape![16]),
                    select(
                        lt_tile(abs_qb, broadcast_scalar(1.75_f32, shape![16])),
                        broadcast_scalar(3.0_f32, shape![16]),
                        select(
                            lt_tile(abs_qb, broadcast_scalar(2.5_f32, shape![16])),
                            broadcast_scalar(4.0_f32, shape![16]),
                            select(
                                lt_tile(abs_qb, broadcast_scalar(3.5_f32, shape![16])),
                                broadcast_scalar(5.0_f32, shape![16]),
                                select(
                                    lt_tile(abs_qb, broadcast_scalar(5.0_f32, shape![16])),
                                    broadcast_scalar(6.0_f32, shape![16]),
                                    broadcast_scalar(7.0_f32, shape![16]),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        );
        let idx_a: Tile<f32, { [16] }> = ladder_a;
        let idx_b: Tile<f32, { [16] }> = ladder_b;
        let mb: Tile<f32, { [16] }> = broadcast_scalar(8388608.0_f32, shape![16]);
        let nib_a: Tile<u32, { [16] }> =
            andi(bitcast(idx_a + mb), broadcast_scalar(0x7_u32, shape![16]));
        let nib_b: Tile<u32, { [16] }> =
            andi(bitcast(idx_b + mb), broadcast_scalar(0x7_u32, shape![16]));
        // the sign mask as 1<<31 (the JIT literal parser overflows at 2^31)
        let sign_mask: Tile<u32, { [16] }> = shli(
            broadcast_scalar(1_u32, shape![16]),
            broadcast_scalar(31_u32, shape![16]),
            overflow::NoUnsignedWrap,
        );
        let sign_a: Tile<u32, { [16] }> = shri(
            andi(bitcast(a), sign_mask),
            broadcast_scalar(28_u32, shape![16]),
        );
        let sign_b: Tile<u32, { [16] }> = shri(
            andi(bitcast(b), sign_mask),
            broadcast_scalar(28_u32, shape![16]),
        );
        let sa: Tile<u32, { [16] }> = ori(nib_a, sign_a);
        let sb: Tile<u32, { [16] }> = ori(nib_b, sign_b);
        // byte j = lo(elem j) | hi(elem j+16) << 4 -- elementwise pairing
        let bytes: Tile<u32, { [16] }> = ori(
            sa,
            shli(
                sb,
                broadcast_scalar(4_u32, shape![16]),
                overflow::NoUnsignedWrap,
            ),
        );
        let bytes8: Tile<u8, { [16] }> = trunci(bytes, overflow::NoUnsignedWrap);
        packed.store(bytes8);
        // the scale byte at computed index (a second mut arg would need a
        // matching tile count -- the [1]-tile grid differs from [16])
        let mut part_s = scales.partition_full_mut(shape![1]);
        let scale8: Tile<u8, { [1] }> = trunci(e_bits, overflow::NoUnsignedWrap);
        part_s.store(scale8, [pid]);
    }

    /// The grouped MXFP4 tensor-core GEMM (stage 2b, `mmaf_scaled`):
    /// `out[g*16 + r, n] = sum_k W[e_g][n][k] * act[g*16 + r, k]` over G
    /// expert groups of <= 16 slot rows (m-padded; pad rows write into
    /// the padded region -- the gather reads only valid rows).
    ///
    /// `out`'s [16, 8] tile blocks set the grid: (G, N/8) programs.
    /// Weights read the REPACKED staging layout -- per row
    /// `[KB*16 data bytes][KB scale bytes]` -- through the dispatcher's
    /// strided 2D views (data at byte 0, scales at byte KB*16). Both
    /// operands carry the GGML split-nibble order (the activation
    /// quantizer writes it; the weights were born with it) so the
    /// unpack is consistent and the dot is the permute-invariant one.
    /// The hardware mma applies per-k32-group scales: lhs [16, 2],
    /// rhs [2, 8] per k64 tile -- exactly the MXFP4 group size.
    #[cutile::entry()]
    pub unsafe fn mxfp4_mma_grouped<const KB: i32>(
        out: &mut Tensor<f32, { [16, 8] }>,
        lhs_packed: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        lhs_scales: &Tensor<f8e8m0fnu, { [-1, -1] }>,
        rhs_data: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        rhs_scales: &Tensor<f8e8m0fnu, { [-1, -1] }>,
        group_expert: &Tensor<i32, { [-1] }>,
        n: i32,
    ) {
        let g = program_id(0);
        let n_tile = program_id(1);
        let es = group_expert.partition(shape![1]);
        let e_t: Tile<i32, { [1] }> = es.load([g]);
        let e: i32 = tile_to_scalar(e_t.reshape(shape![]));
        let n0 = n_tile * 8;
        let lhs_row0 = g * 16;
        let row = e * n + n0; // the rhs view's row base (8 n-rows)
        let mut acc: Tile<f32, { [16, 8] }> = constant(0.0_f32, shape![16, 8]);
        let k64_tiles = KB / 2;
        let part_l = lhs_packed.partition(shape![16, 32]);
        let part_ls = lhs_scales.partition(shape![16, 2]);
        let part_r = rhs_data.partition(shape![8, 32]);
        let part_rs = rhs_scales.partition(shape![8, 2]);
        // partition loads take TILE-BLOCK indices: the [16,32] lhs tile
        // (g, kt) covers rows [g*16, +16) x bytes [kt*32, +32)
        let row_tile = row / 8; // (e*n + n0)/8 -- n0 is 8-aligned
        let mut kt: i32 = 0;
        while kt < k64_tiles {
            let lp: Tile<f4e2m1fnx2, { [16, 32] }> = part_l.load([g, kt]);
            let lf: Tile<f4e2m1fn, { [16, 64] }> = lp.unpack(shape![16, 64]);
            let rp: Tile<f4e2m1fnx2, { [8, 32] }> = part_r.load([row_tile, kt]);
            let rf0: Tile<f4e2m1fn, { [8, 64] }> = rp.unpack(shape![8, 64]);
            let rf: Tile<f4e2m1fn, { [64, 8] }> = rf0.transpose();
            // the scale tiles: [16, 2] per k64 (2 UE8M0 bytes = the two
            // k32 halves); rhs [8, 2] -> transpose [2, 8]
            let ls: Tile<f8e8m0fnu, { [16, 2] }> = part_ls.load([g, kt]);
            let rs0: Tile<f8e8m0fnu, { [8, 2] }> = part_rs.load([row_tile, kt]);
            let rs: Tile<f8e8m0fnu, { [2, 8] }> = rs0.transpose();
            acc = mmaf_scaled(lf, rf, acc, ls, rs);
            kt = kt + 1;
        }
        out.store(acc);
    }

    /// The FAT grouped tensor-core GEMM (the rung-3 rung-2 restructure,
    /// the 8215350937 discriminator's fix class): same math as
    /// [`mxfp4_mma_grouped`] -- same `mmaf_scaled` op sequence per output
    /// element, same k64-ascending accumulation -- but BN n-columns per
    /// program instead of 8: the grid drops (G, N/8) -> (G, N/BN), the
    /// rhs loads fatten [8,32] -> [BN,32], and the per-program fixed
    /// cost (setup, expert-id load, launch) amortizes over BN/8x more
    /// work. BIT-IDENTICAL to the 8-wide kernel by construction: BN
    /// only changes which n-columns a program owns, never the
    /// per-element op order.
    ///
    /// Requires `BN | n` and `BN | 8` (BN a multiple of 8; the nemochonk
    /// projections satisfy both at BN in {16,32,64,128}).
    #[cutile::entry()]
    pub unsafe fn mxfp4_mma_grouped_fat<const KB: i32, const BN: i32>(
        out: &mut Tensor<f32, { [16, BN] }>,
        lhs_packed: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        lhs_scales: &Tensor<f8e8m0fnu, { [-1, -1] }>,
        rhs_data: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        rhs_scales: &Tensor<f8e8m0fnu, { [-1, -1] }>,
        group_expert: &Tensor<i32, { [-1] }>,
        n: i32,
    ) {
        let g = program_id(0);
        let n_tile = program_id(1);
        let es = group_expert.partition(shape![1]);
        let e_t: Tile<i32, { [1] }> = es.load([g]);
        let e: i32 = tile_to_scalar(e_t.reshape(shape![]));
        let n0 = n_tile * BN;
        let lhs_row0 = g * 16;
        let row = e * n + n0; // the rhs view's row base (BN n-rows)
        let mut acc: Tile<f32, { [16, BN] }> = constant(0.0_f32, shape![16, BN]);
        let k64_tiles = KB / 2;
        let part_l = lhs_packed.partition(shape![16, 32]);
        let part_ls = lhs_scales.partition(shape![16, 2]);
        let part_r = rhs_data.partition(shape![BN, 32]);
        let part_rs = rhs_scales.partition(shape![BN, 2]);
        // tile-block index of this program's BN rhs rows: rows
        // [row, row+BN) of the [E*N, KB*16] view -- n0 is BN-aligned and
        // BN | n, so the block base is (e*n + n0)/BN exactly.
        let row_tile = row / BN;
        let mut kt: i32 = 0;
        while kt < k64_tiles {
            let lp: Tile<f4e2m1fnx2, { [16, 32] }> = part_l.load([g, kt]);
            let lf: Tile<f4e2m1fn, { [16, 64] }> = lp.unpack(shape![16, 64]);
            let rp: Tile<f4e2m1fnx2, { [BN, 32] }> = part_r.load([row_tile, kt]);
            let rf0: Tile<f4e2m1fn, { [BN, 64] }> = rp.unpack(shape![BN, 64]);
            let rf: Tile<f4e2m1fn, { [64, BN] }> = rf0.transpose();
            let ls: Tile<f8e8m0fnu, { [16, 2] }> = part_ls.load([g, kt]);
            let rs0: Tile<f8e8m0fnu, { [BN, 2] }> = part_rs.load([row_tile, kt]);
            let rs: Tile<f8e8m0fnu, { [2, BN] }> = rs0.transpose();
            acc = mmaf_scaled(lf, rf, acc, ls, rs);
            kt = kt + 1;
        }
        out.store(acc);
    }

    /// The padded-to-compact row gather (stage 2b): one program per
    /// output element; `row_src[r]` is the padded row index for slot r.
    #[cutile::entry()]
    pub fn gather_rows(
        out: &mut Tensor<f32, { [1] }>,
        padded: &Tensor<f32, { [-1] }>,
        row_src: &Tensor<i32, { [-1] }>,
        n: i32,
    ) {
        let pid = program_id(0);
        let r = pid / n;
        let nn = pid % n;
        let rs = row_src.partition(shape![1]);
        let src_t: Tile<i32, { [1] }> = rs.load([r]);
        let src: i32 = tile_to_scalar(src_t.reshape(shape![]));
        let pp = padded.partition(shape![1]);
        let v: Tile<f32, { [1] }> = pp.load([src * n + nn]);
        out.store(v);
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

    /// The repacked-layout scalar rows-GEMV (the accurate tier) writing
    /// into a pooled buffer (see `rows_gemm_into` for the contract).
    #[allow(clippy::too_many_arguments)]
    pub fn rows_gemm_repacked_into(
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
                "mxfp4_rows_gemm_repacked: k={k} must be a multiple of 128"
            )));
        }
        if out.size() < r * n || x.size() < r * k || expert_ids.size() < r {
            return Err(KernelError::InvalidConfig(
                "rows_gemm_repacked: sizes".into(),
            ));
        }
        let stream = &self.stream;
        let z_view: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                out.device_pointer().cu_deviceptr(),
                out.context().clone(),
                vec![(r * n) as i32],
                vec![1],
            )
        };
        // the weights arg is a u32 view over the REPACKED staging blob
        let (z, _x, _w, _e, _n, _k) = kernels::mxfp4_rows_gemm_repacked(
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

    /// [`Self::relu_clamp_sq`] WITHOUT the trailing sync.
    pub fn relu_clamp_sq_async(&self, buf: &Tensor<f32>, limit: f32, len: usize) -> Result<()> {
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
        // the rung-2 wide path: [128]-tiles when the length divides (the
        // bridge's g16*N lengths always do); the [1] kernel keeps the
        // tails. TEMPURA_NO_WIDE_CLAMP=1 bisects.
        let wide = len % 128 == 0 && std::env::var("TEMPURA_NO_WIDE_CLAMP").as_deref() != Ok("1");
        if wide {
            let (_b, _lim) = unsafe {
                kernels::relu_clamp_sq_inplace_wide(view.partition([128]), limit as f32)
                    .async_on(stream)
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            };
        } else {
            let (_b, _lim) = unsafe {
                kernels::relu_clamp_sq_inplace(view.partition([1]), limit as f32)
                    .async_on(stream)
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            };
        }
        Ok(())
    }

    /// The rung-2 fat quantizer: TB blocks per program (identical
    /// per-block op sequence -- bit-identical by construction). Routes
    /// to the [16]-block kernel when blocks % TB != 0 (TEMPURA_NO_FAT_QUANT
    /// bisects). [`Self::quantize_rows`] contract otherwise.
    pub fn quantize_rows_wide_async(
        &self,
        x: &Tensor<f32>,
        packed: &Tensor<u8>,
        scales: &Tensor<u8>,
        rows: usize,
        k: usize,
    ) -> Result<()> {
        if k % 32 != 0 {
            return Err(KernelError::InvalidConfig("quantize_rows: k%32".into()));
        }
        let blocks = rows * k / 32;
        if x.size() < rows * k || packed.size() < rows * k / 2 || scales.size() < blocks {
            return Err(KernelError::InvalidConfig(
                "quantize_rows: buffer sizes".into(),
            ));
        }
        let stream = &self.stream;
        let ctx = x.context().clone();
        let x_v: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                x.device_pointer().cu_deviceptr(),
                ctx.clone(),
                vec![(rows * k) as i32],
                vec![1],
            )
        };
        let p_v: Tensor<u8> = unsafe {
            Tensor::borrow_raw_parts(
                packed.device_pointer().cu_deviceptr(),
                ctx.clone(),
                vec![(rows * k / 2) as i32],
                vec![1],
            )
        };
        let s_v: Tensor<u8> = unsafe {
            Tensor::borrow_raw_parts(
                scales.device_pointer().cu_deviceptr(),
                ctx,
                vec![blocks as i32],
                vec![1],
            )
        };
        let tb: usize = std::env::var("TEMPURA_NEMO_QUANT_TB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(8);
        let fat = blocks % tb == 0
            && tb >= 2
            && std::env::var("TEMPURA_NO_FAT_QUANT").as_deref() != Ok("1");
        if fat {
            // the grid hint: a throwaway [blocks]-wide u8 view of the
            // packed storage (never accessed by the kernel)
            let g_v: Tensor<u8> = unsafe {
                Tensor::borrow_raw_parts(
                    packed.device_pointer().cu_deviceptr(),
                    x.context().clone(),
                    vec![blocks as i32],
                    vec![1],
                )
            };
            let (_g, _p, _s, _x) = unsafe {
                kernels::mxfp4_quantize_blocks(g_v.partition([tb]), &p_v, &s_v, &x_v)
                    .generics(vec![tb.to_string()])
                    .async_on(stream)
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            };
        } else {
            let (_p, _s, _x) = unsafe {
                kernels::mxfp4_quantize_block(p_v.partition([16]), &s_v, &x_v)
                    .async_on(stream)
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            };
        }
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

    /// Quantize activations for the mma path: `x` [rows*K] f32 ->
    /// `packed` [rows*K/2] u8 (GGML split nibbles) + `scales`
    /// [rows*K/32] u8 (UE8M0). All three must be pooled buffers of at
    /// least the exact sizes (exact views are built here).
    pub fn quantize_rows(
        &self,
        x: &Tensor<f32>,
        packed: &Tensor<u8>,
        scales: &Tensor<u8>,
        rows: usize,
        k: usize,
    ) -> Result<()> {
        if k % 32 != 0 {
            return Err(KernelError::InvalidConfig("quantize_rows: k%32".into()));
        }
        let blocks = rows * k / 32;
        if x.size() < rows * k || packed.size() < rows * k / 2 || scales.size() < blocks {
            return Err(KernelError::InvalidConfig(
                "quantize_rows: buffer sizes".into(),
            ));
        }
        let stream = &self.stream;
        let ctx = x.context().clone();
        let x_v: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                x.device_pointer().cu_deviceptr(),
                ctx.clone(),
                vec![(rows * k) as i32],
                vec![1],
            )
        };
        let p_v: Tensor<u8> = unsafe {
            Tensor::borrow_raw_parts(
                packed.device_pointer().cu_deviceptr(),
                ctx.clone(),
                vec![(rows * k / 2) as i32],
                vec![1],
            )
        };
        let s_v: Tensor<u8> = unsafe {
            Tensor::borrow_raw_parts(
                scales.device_pointer().cu_deviceptr(),
                ctx,
                vec![blocks as i32],
                vec![1],
            )
        };
        let (_p, _s, _x) =
            unsafe { kernels::mxfp4_quantize_block(p_v.partition([16]), &s_v, &x_v) }
                .sync_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
        Ok(())
    }

    /// #50 rung 5 lever 2 — the ROW-SELECTIVE quantizer: only the `r`
    /// valid rows (via `row_src`, slot -> padded row) of the g16-padded
    /// [rows, k] activation are quantized; the pad rows of packed/scales
    /// keep their previous (always-finite) contents — the mma's pad-row
    /// outputs are never read by the gather. Bit-identical to
    /// [`Self::quantize_rows_wide_async`] for the valid rows.
    /// TEMPURA_NO_ROWSEL_QUANT=1 keeps the full-buffer wide quantizer
    /// (checked by the CALLER; this method is the sel arm only).
    pub fn quantize_rows_sel_async(
        &self,
        x: &Tensor<f32>,
        packed: &Tensor<u8>,
        scales: &Tensor<u8>,
        row_src: &Arc<Tensor<i32>>,
        r: usize,
        rows: usize,
        k: usize,
        tb: usize,
    ) -> Result<()> {
        if k % 32 != 0 || r == 0 || rows < r || row_src.size() < r {
            return Err(KernelError::InvalidConfig(
                "quantize_rows_sel: shape".into(),
            ));
        }
        let blocks = r * k / 32;
        if blocks % tb != 0 || tb < 2 {
            return Err(KernelError::InvalidConfig(
                "quantize_rows_sel: blocks % tb".into(),
            ));
        }
        if x.size() < rows * k || packed.size() < rows * k / 2 || scales.size() < rows * k / 32 {
            return Err(KernelError::InvalidConfig(
                "quantize_rows_sel: sizes".into(),
            ));
        }
        let stream = &self.stream;
        let ctx = x.context().clone();
        let x_v: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                x.device_pointer().cu_deviceptr(),
                ctx.clone(),
                vec![(rows * k) as i32],
                vec![1],
            )
        };
        let p_v: Tensor<u8> = unsafe {
            Tensor::borrow_raw_parts(
                packed.device_pointer().cu_deviceptr(),
                ctx.clone(),
                vec![(rows * k / 2) as i32],
                vec![1],
            )
        };
        let s_v: Tensor<u8> = unsafe {
            Tensor::borrow_raw_parts(
                scales.device_pointer().cu_deviceptr(),
                ctx.clone(),
                vec![(rows * k / 32) as i32],
                vec![1],
            )
        };
        // the grid hint: a [blocks]-wide throwaway view (never accessed)
        let g_v: Tensor<u8> = unsafe {
            Tensor::borrow_raw_parts(
                packed.device_pointer().cu_deviceptr(),
                ctx,
                vec![blocks as i32],
                vec![1],
            )
        };
        let (_g, _p, _s, _x, _rs, _r, _k) = unsafe {
            kernels::mxfp4_quantize_rows_sel(
                g_v.partition([tb]),
                &p_v,
                &s_v,
                &x_v,
                row_src.clone(),
                r as i32,
                k as i32,
            )
            .generics(vec![tb.to_string()])
            .async_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
        };
        Ok(())
    }

    /// #50 rung 5 lever 2 — the ROW-SELECTIVE FUSED clamp+quantize: the
    /// wide clamp's op sequence applied INLINE before the quantize math
    /// (the act_pad intermediate is read once; the standalone clamp
    /// launch disappears). Bit-identical to the clamp-then-quantize
    /// pair for the valid rows.
    pub fn relu_clamp_sq_quantize_rows_sel_async(
        &self,
        x: &Tensor<f32>,
        packed: &Tensor<u8>,
        scales: &Tensor<u8>,
        row_src: &Arc<Tensor<i32>>,
        r: usize,
        rows: usize,
        k: usize,
        limit: f32,
        tb: usize,
    ) -> Result<()> {
        if k % 32 != 0 || r == 0 || rows < r || row_src.size() < r {
            return Err(KernelError::InvalidConfig("clamp_quant_sel: shape".into()));
        }
        let blocks = r * k / 32;
        if blocks % tb != 0 || tb < 2 {
            return Err(KernelError::InvalidConfig(
                "clamp_quant_sel: blocks % tb".into(),
            ));
        }
        if x.size() < rows * k || packed.size() < rows * k / 2 || scales.size() < rows * k / 32 {
            return Err(KernelError::InvalidConfig("clamp_quant_sel: sizes".into()));
        }
        let stream = &self.stream;
        let ctx = x.context().clone();
        let x_v: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                x.device_pointer().cu_deviceptr(),
                ctx.clone(),
                vec![(rows * k) as i32],
                vec![1],
            )
        };
        let p_v: Tensor<u8> = unsafe {
            Tensor::borrow_raw_parts(
                packed.device_pointer().cu_deviceptr(),
                ctx.clone(),
                vec![(rows * k / 2) as i32],
                vec![1],
            )
        };
        let s_v: Tensor<u8> = unsafe {
            Tensor::borrow_raw_parts(
                scales.device_pointer().cu_deviceptr(),
                ctx.clone(),
                vec![(rows * k / 32) as i32],
                vec![1],
            )
        };
        let g_v: Tensor<u8> = unsafe {
            Tensor::borrow_raw_parts(
                packed.device_pointer().cu_deviceptr(),
                ctx,
                vec![blocks as i32],
                vec![1],
            )
        };
        let (_g, _p, _s, _x, _rs, _r, _k, _lim) = unsafe {
            kernels::relu_clamp_sq_quantize_rows_sel(
                g_v.partition([tb]),
                &p_v,
                &s_v,
                &x_v,
                row_src.clone(),
                r as i32,
                k as i32,
                limit,
            )
            .generics(vec![tb.to_string()])
            .async_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
        };
        Ok(())
    }

    /// [`Self::quantize_rows`] WITHOUT the trailing sync (the pipelined
    /// bridge chain syncs once per layer, not per launch).
    pub fn quantize_rows_async(
        &self,
        x: &Tensor<f32>,
        packed: &Tensor<u8>,
        scales: &Tensor<u8>,
        rows: usize,
        k: usize,
    ) -> Result<()> {
        if k % 32 != 0 {
            return Err(KernelError::InvalidConfig("quantize_rows: k%32".into()));
        }
        let blocks = rows * k / 32;
        if x.size() < rows * k || packed.size() < rows * k / 2 || scales.size() < blocks {
            return Err(KernelError::InvalidConfig(
                "quantize_rows: buffer sizes".into(),
            ));
        }
        let stream = &self.stream;
        let ctx = x.context().clone();
        let x_v: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                x.device_pointer().cu_deviceptr(),
                ctx.clone(),
                vec![(rows * k) as i32],
                vec![1],
            )
        };
        let p_v: Tensor<u8> = unsafe {
            Tensor::borrow_raw_parts(
                packed.device_pointer().cu_deviceptr(),
                ctx.clone(),
                vec![(rows * k / 2) as i32],
                vec![1],
            )
        };
        let s_v: Tensor<u8> = unsafe {
            Tensor::borrow_raw_parts(
                scales.device_pointer().cu_deviceptr(),
                ctx,
                vec![blocks as i32],
                vec![1],
            )
        };
        let (_p, _s, _x) = unsafe {
            kernels::mxfp4_quantize_block(p_v.partition([16]), &s_v, &x_v)
                .async_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
        };
        Ok(())
    }

    /// The grouped tensor-core GEMM (stage 2b):
    /// `out[g*16 + r, n] = sum_k W[e_g][n][k] * act[g*16 + r, k]`.
    ///
    /// - `out`: [G16, N] f32 (G16 = G*16, m-padded rows).
    /// - `lhs_packed`/`lhs_scales`: the quantized activations
    ///   ([G16, K/2] u8 + [G16, K/32] u8, quantize_rows' output).
    /// - `rhs_data`/`rhs_scales`: STRIDED VIEWS over the repacked staging
    ///   blob -- shape [E*N, KB*16] / [E*N, KB] with row stride KB*17
    ///   (the dispatcher of the ENGINE builds them; the byte layout is
    ///   the repacked [data][scales] row).
    /// - `group_expert`: [G] i32.
    #[allow(clippy::too_many_arguments)]
    pub fn mma_grouped(
        &self,
        out: &Tensor<f32>,
        lhs_packed: &Arc<Tensor<f4e2m1fnx2>>,
        lhs_scales: &Arc<Tensor<f8e8m0fnu>>,
        rhs_data: &Arc<Tensor<f4e2m1fnx2>>,
        rhs_scales: &Arc<Tensor<f8e8m0fnu>>,
        group_expert: &Arc<Tensor<i32>>,
        g16: usize,
        n: usize,
        k_blocks: usize,
    ) -> Result<()> {
        if n % 8 != 0 || g16 % 16 != 0 {
            return Err(KernelError::InvalidConfig(
                "mma_grouped: n%8 / g16%16".into(),
            ));
        }
        if out.size() < g16 * n {
            return Err(KernelError::InvalidConfig("mma_grouped: out size".into()));
        }
        let stream = &self.stream;
        let ctx = out.context().clone();
        let out_v: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                out.device_pointer().cu_deviceptr(),
                ctx,
                vec![g16 as i32, n as i32],
                vec![n as i32, 1],
            )
        };
        let (_o, _l, _ls, _r, _rs, _ge, _n) = unsafe {
            kernels::mxfp4_mma_grouped(
                out_v.partition([16, 8]),
                Arc::clone(lhs_packed),
                Arc::clone(lhs_scales),
                Arc::clone(rhs_data),
                Arc::clone(rhs_scales),
                Arc::clone(group_expert),
                n as i32,
            )
        }
        .generics(vec![k_blocks.to_string()])
        .sync_on(stream)
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
        Ok(())
    }

    /// [`Self::mma_grouped`] WITHOUT the trailing sync (the pipelined
    /// bridge chain).
    #[allow(clippy::too_many_arguments)]
    pub fn mma_grouped_async(
        &self,
        out: &Tensor<f32>,
        lhs_packed: &Arc<Tensor<f4e2m1fnx2>>,
        lhs_scales: &Arc<Tensor<f8e8m0fnu>>,
        rhs_data: &Arc<Tensor<f4e2m1fnx2>>,
        rhs_scales: &Arc<Tensor<f8e8m0fnu>>,
        group_expert: &Arc<Tensor<i32>>,
        g16: usize,
        n: usize,
        k_blocks: usize,
    ) -> Result<()> {
        if n % 8 != 0 || g16 % 16 != 0 {
            return Err(KernelError::InvalidConfig(
                "mma_grouped: n%8 / g16%16".into(),
            ));
        }
        if out.size() < g16 * n {
            return Err(KernelError::InvalidConfig("mma_grouped: out size".into()));
        }
        let stream = &self.stream;
        let ctx = out.context().clone();
        let out_v: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                out.device_pointer().cu_deviceptr(),
                ctx,
                vec![g16 as i32, n as i32],
                vec![n as i32, 1],
            )
        };
        let (_o, _l, _ls, _r, _rs, _ge, _n) = unsafe {
            kernels::mxfp4_mma_grouped(
                out_v.partition([16, 8]),
                Arc::clone(lhs_packed),
                Arc::clone(lhs_scales),
                Arc::clone(rhs_data),
                Arc::clone(rhs_scales),
                Arc::clone(group_expert),
                n as i32,
            )
            .generics(vec![k_blocks.to_string()])
            .async_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
        };
        Ok(())
    }

    /// The FAT grouped tensor-core GEMM (the rung-2 restructure): same
    /// contract as [`Self::mma_grouped`] with BN n-columns per program
    /// (see `mxfp4_mma_grouped_fat`). Requires `bn` a multiple of 8 with
    /// `bn | n` -- the dispatcher falls back to the CALLER (which routes
    /// the 8-wide kernel) on any violation.
    #[allow(clippy::too_many_arguments)]
    pub fn mma_grouped_fat(
        &self,
        out: &Tensor<f32>,
        lhs_packed: &Arc<Tensor<f4e2m1fnx2>>,
        lhs_scales: &Arc<Tensor<f8e8m0fnu>>,
        rhs_data: &Arc<Tensor<f4e2m1fnx2>>,
        rhs_scales: &Arc<Tensor<f8e8m0fnu>>,
        group_expert: &Arc<Tensor<i32>>,
        g16: usize,
        n: usize,
        k_blocks: usize,
        bn: usize,
    ) -> Result<()> {
        self.mma_grouped_fat_async(
            out,
            lhs_packed,
            lhs_scales,
            rhs_data,
            rhs_scales,
            group_expert,
            g16,
            n,
            k_blocks,
            bn,
        )?;
        self.stream
            .synchronize()
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
        Ok(())
    }

    /// [`Self::mma_grouped_fat`] WITHOUT the trailing sync (the pipelined
    /// bridge chain).
    #[allow(clippy::too_many_arguments)]
    pub fn mma_grouped_fat_async(
        &self,
        out: &Tensor<f32>,
        lhs_packed: &Arc<Tensor<f4e2m1fnx2>>,
        lhs_scales: &Arc<Tensor<f8e8m0fnu>>,
        rhs_data: &Arc<Tensor<f4e2m1fnx2>>,
        rhs_scales: &Arc<Tensor<f8e8m0fnu>>,
        group_expert: &Arc<Tensor<i32>>,
        g16: usize,
        n: usize,
        k_blocks: usize,
        bn: usize,
    ) -> Result<()> {
        if n % bn != 0 || bn % 8 != 0 || g16 % 16 != 0 {
            return Err(KernelError::InvalidConfig(
                "mma_grouped_fat: n%bn / bn%8 / g16%16".into(),
            ));
        }
        if out.size() < g16 * n {
            return Err(KernelError::InvalidConfig(
                "mma_grouped_fat: out size".into(),
            ));
        }
        let stream = &self.stream;
        let ctx = out.context().clone();
        let out_v: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                out.device_pointer().cu_deviceptr(),
                ctx,
                vec![g16 as i32, n as i32],
                vec![n as i32, 1],
            )
        };
        let (_o, _l, _ls, _r, _rs, _ge, _n) = unsafe {
            kernels::mxfp4_mma_grouped_fat(
                out_v.partition([16, bn]),
                Arc::clone(lhs_packed),
                Arc::clone(lhs_scales),
                Arc::clone(rhs_data),
                Arc::clone(rhs_scales),
                Arc::clone(group_expert),
                n as i32,
            )
            .generics(vec![k_blocks.to_string(), bn.to_string()])
            .async_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
        };
        Ok(())
    }

    /// The padded-to-compact gather: `out[r*N + nn] = padded[src[r]*N + nn]`.
    /// `padded_len` must be the padded buffer's element count (the kernel
    /// indexes it raw; the view needs a concrete shape).
    #[allow(clippy::too_many_arguments)]
    pub fn gather_rows(
        &self,
        out: &Tensor<f32>,
        padded: &Tensor<f32>,
        row_src: &Arc<Tensor<i32>>,
        r: usize,
        n: usize,
        padded_len: usize,
    ) -> Result<()> {
        let stream = &self.stream;
        let ctx = out.context().clone();
        let out_v: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                out.device_pointer().cu_deviceptr(),
                ctx.clone(),
                vec![(r * n) as i32],
                vec![1],
            )
        };
        let padded_v: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                padded.device_pointer().cu_deviceptr(),
                ctx,
                vec![padded_len as i32],
                vec![1],
            )
        };
        let (_o, _p, _s, _n) = kernels::gather_rows(
            out_v.partition([1]),
            Arc::new(padded_v),
            Arc::clone(row_src),
            n as i32,
        )
        .sync_on(stream)
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
        Ok(())
    }

    /// [`Self::gather_rows`] WITHOUT the trailing sync.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_rows_async(
        &self,
        out: &Tensor<f32>,
        padded: &Tensor<f32>,
        row_src: &Arc<Tensor<i32>>,
        r: usize,
        n: usize,
        padded_len: usize,
    ) -> Result<()> {
        let stream = &self.stream;
        let ctx = out.context().clone();
        let out_v: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                out.device_pointer().cu_deviceptr(),
                ctx.clone(),
                vec![(r * n) as i32],
                vec![1],
            )
        };
        let padded_v: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                padded.device_pointer().cu_deviceptr(),
                ctx,
                vec![padded_len as i32],
                vec![1],
            )
        };
        let (_o, _p, _s, _n) = unsafe {
            kernels::gather_rows(
                out_v.partition([1]),
                Arc::new(padded_v),
                Arc::clone(row_src),
                n as i32,
            )
            .async_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
        };
        Ok(())
    }
}

#[cfg(test)]
#[cfg(feature = "cutile")]
mod tests {
    use super::*;
    use crate::ggml::{blocks::BlockMxfp4, dequantize::dequantize_row_mxfp4};
    use cutile::prelude::ToHostVec;

    fn dev_stream() -> (Arc<cuda_core::Device>, Arc<cuda_core::Stream>) {
        let device = Arc::new(cuda_core::Device::new(0).expect("cuda device"));
        let stream = device
            .primary_context()
            .expect("ctx")
            .new_stream()
            .expect("stream");
        (device, stream)
    }

    fn down_f32(stream: &Arc<Stream>, t: &Arc<Tensor<f32>>) -> Vec<f32> {
        t.to_host_vec()
            .sync_on(stream)
            .map_err(|e| e.to_string())
            .unwrap()
    }

    fn up_f32(stream: &Arc<Stream>, v: &[f32]) -> Arc<Tensor<f32>> {
        api::copy_host_vec_to_device(&Arc::new(v.to_vec()))
            .sync_on(stream)
            .map_err(|e| e.to_string())
            .unwrap()
            .into()
    }

    fn up_u8(stream: &Arc<Stream>, v: &[u8]) -> Arc<Tensor<u8>> {
        api::copy_host_vec_to_device(&Arc::new(v.to_vec()))
            .sync_on(stream)
            .map_err(|e| e.to_string())
            .unwrap()
            .into()
    }

    fn down_u8(stream: &Arc<Stream>, t: &Arc<Tensor<u8>>) -> Vec<u8> {
        t.to_host_vec()
            .sync_on(stream)
            .map_err(|e| e.to_string())
            .unwrap()
    }

    /// #50 rung 5 lever 2: the ROW-SELECTIVE quantizer must be
    /// BIT-IDENTICAL to the full-buffer wide quantizer on the VALID
    /// rows (the sel arm walks only row_src rows; the pad rows keep
    /// their sentinel contents, never read past the gather).
    #[test]
    #[cfg(feature = "cutile")]
    fn rowsel_quantize_bit_identical_to_wide() {
        use cutile::prelude::ToHostVec;
        let (_d, stream) = dev_stream();
        let gemm = CutileMxfp4Gemm::from_stream(stream.clone());
        let rows = 160usize; // g16 at g = 10 groups
        let r = 10usize;
        let k = 768usize;
        let tb = 8usize;
        let mut seed = 0x5EED_7777u64;
        let mut rnd = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as i32) as f32 / (i32::MAX as f32) * 2.0 - 1.0
        };
        let x: Vec<f32> = (0..rows * k).map(|_| rnd()).collect();
        // slot -> padded row: the g16 layout (group*16 + pos)
        let row_src: Vec<i32> = (0..r).map(|slot| (slot * 16 + 3) as i32).collect();
        let row_src_dev: Arc<Tensor<i32>> =
            api::copy_host_vec_to_device(&Arc::new(row_src.clone()))
                .sync_on(&stream)
                .map_err(|e| e.to_string())
                .unwrap()
                .into();

        let run = |sel: bool| -> (Vec<u8>, Vec<u8>) {
            let x_dev = up_f32(&stream, &x);
            let mut packed = vec![0xA5u8; rows * k / 2];
            let mut scales = vec![0xA5u8; rows * k / 32];
            // upload the sentinels so untouched pad rows are visible
            let p_dev: Arc<Tensor<u8>> = api::copy_host_vec_to_device(&Arc::new(packed.clone()))
                .sync_on(&stream)
                .map_err(|e| e.to_string())
                .unwrap()
                .into();
            let s_dev: Arc<Tensor<u8>> = api::copy_host_vec_to_device(&Arc::new(scales.clone()))
                .sync_on(&stream)
                .map_err(|e| e.to_string())
                .unwrap()
                .into();
            if sel {
                gemm.quantize_rows_sel_async(&x_dev, &p_dev, &s_dev, &row_src_dev, r, rows, k, tb)
                    .unwrap();
            } else {
                gemm.quantize_rows_wide_async(&x_dev, &p_dev, &s_dev, rows, k)
                    .unwrap();
            }
            let p: Vec<u8> = p_dev
                .to_host_vec()
                .sync_on(&stream)
                .map_err(|e| e.to_string())
                .unwrap();
            let sc: Vec<u8> = s_dev
                .to_host_vec()
                .sync_on(&stream)
                .map_err(|e| e.to_string())
                .unwrap();
            (p, sc)
        };

        let (wide_p, wide_s) = run(false);
        let (sel_p, sel_s) = run(true);
        for slot in 0..r {
            let prow = row_src[slot] as usize;
            let pb = prow * k / 2;
            let sb = prow * k / 32;
            assert_eq!(
                &sel_p[pb..pb + k / 2],
                &wide_p[pb..pb + k / 2],
                "packed row {prow} (slot {slot}) differs"
            );
            assert_eq!(
                &sel_s[sb..sb + k / 32],
                &wide_s[sb..sb + k / 32],
                "scale row {prow} (slot {slot}) differs"
            );
        }
        // the pad rows in the sel arm keep the sentinel (selectivity)
        for prow in 0..rows {
            if row_src.contains(&(prow as i32)) {
                continue;
            }
            let pb = prow * k / 2;
            assert!(
                sel_p[pb..pb + k / 2].iter().all(|&b| b == 0xA5),
                "pad row {prow} was written by the sel kernel"
            );
        }
    }

    /// #50 rung 5 lever 2: the FUSED row-selective clamp+quantize must
    /// be BIT-IDENTICAL to the wide-clamp-then-quantize pair on the
    /// VALID rows (the fused arm reads the RAW activation and applies
    /// the clamp op sequence inline before the quantize math).
    #[test]
    #[cfg(feature = "cutile")]
    fn rowsel_fused_clamp_quantize_bit_identical() {
        use cutile::prelude::ToHostVec;
        let (_d, stream) = dev_stream();
        let gemm = CutileMxfp4Gemm::from_stream(stream.clone());
        let rows = 160usize;
        let r = 10usize;
        let f = 4096usize;
        let tb = 8usize;
        let limit = 16.0f32;
        let mut seed = 0x5EED_4242u64;
        let mut rnd = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as i32) as f32 / (i32::MAX as f32) * 40.0 - 20.0 // spans the clamp
        };
        let act: Vec<f32> = (0..rows * f).map(|_| rnd()).collect();
        let row_src: Vec<i32> = (0..r).map(|slot| (slot * 16 + 5) as i32).collect();
        let row_src_dev: Arc<Tensor<i32>> =
            api::copy_host_vec_to_device(&Arc::new(row_src.clone()))
                .sync_on(&stream)
                .map_err(|e| e.to_string())
                .unwrap()
                .into();

        // arm A: the pair (clamp IN PLACE on a device copy, then quantize)
        let (pair_p, pair_s) = {
            let act_dev = up_f32(&stream, &act);
            let p_dev: Arc<Tensor<u8>> = api::zeros::<u8>(&[rows * f / 2])
                .sync_on(&stream)
                .map_err(|e| e.to_string())
                .unwrap()
                .into();
            let s_dev: Arc<Tensor<u8>> = api::zeros::<u8>(&[rows * f / 32])
                .sync_on(&stream)
                .map_err(|e| e.to_string())
                .unwrap()
                .into();
            gemm.relu_clamp_sq_async(&act_dev, limit, rows * f).unwrap();
            gemm.quantize_rows_wide_async(&act_dev, &p_dev, &s_dev, rows, f)
                .unwrap();
            let p: Vec<u8> = p_dev
                .to_host_vec()
                .sync_on(&stream)
                .map_err(|e| e.to_string())
                .unwrap();
            let sc: Vec<u8> = s_dev
                .to_host_vec()
                .sync_on(&stream)
                .map_err(|e| e.to_string())
                .unwrap();
            (p, sc)
        };

        // arm B: the fused sel kernel over the RAW activation
        let (fused_p, fused_s) = {
            let act_dev = up_f32(&stream, &act);
            let mut packed = vec![0xA5u8; rows * f / 2];
            let mut scales = vec![0xA5u8; rows * f / 32];
            let p_dev: Arc<Tensor<u8>> = api::copy_host_vec_to_device(&Arc::new(packed.clone()))
                .sync_on(&stream)
                .map_err(|e| e.to_string())
                .unwrap()
                .into();
            let s_dev: Arc<Tensor<u8>> = api::copy_host_vec_to_device(&Arc::new(scales.clone()))
                .sync_on(&stream)
                .map_err(|e| e.to_string())
                .unwrap()
                .into();
            gemm.relu_clamp_sq_quantize_rows_sel_async(
                &act_dev,
                &p_dev,
                &s_dev,
                &row_src_dev,
                r,
                rows,
                f,
                limit,
                tb,
            )
            .unwrap();
            let p: Vec<u8> = p_dev
                .to_host_vec()
                .sync_on(&stream)
                .map_err(|e| e.to_string())
                .unwrap();
            let sc: Vec<u8> = s_dev
                .to_host_vec()
                .sync_on(&stream)
                .map_err(|e| e.to_string())
                .unwrap();
            (p, sc)
        };

        for slot in 0..r {
            let prow = row_src[slot] as usize;
            let pb = prow * f / 2;
            let sb = prow * f / 32;
            assert_eq!(
                &fused_p[pb..pb + f / 2],
                &pair_p[pb..pb + f / 2],
                "fused packed row {prow} (slot {slot}) differs"
            );
            assert_eq!(
                &fused_s[sb..sb + f / 32],
                &pair_s[sb..sb + f / 32],
                "fused scale row {prow} (slot {slot}) differs"
            );
        }
        for prow in 0..rows {
            if row_src.contains(&(prow as i32)) {
                continue;
            }
            let pb = prow * f / 2;
            assert!(
                fused_p[pb..pb + f / 2].iter().all(|&b| b == 0xA5),
                "pad row {prow} was written by the fused kernel"
            );
        }
    }

    /// The rung-2 wide clamp must be BIT-IDENTICAL to the [1]-wide kernel
    /// (identical per-element op sequence, elementwise).
    #[test]
    fn relu_clamp_sq_wide_bit_identical() {
        let (_d, stream) = dev_stream();
        let gemm = CutileMxfp4Gemm::from_stream(stream.clone());
        let ctx = stream.context().clone();
        let len = 4096usize;
        let mut seed = 0x5EED_1234u64;
        let mut xh = vec![0.0f32; len];
        for v in xh.iter_mut() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            *v = f32::from_bits((seed >> 40) as u32 & 0x3F800000 | 0x20000000) - 3.0;
        }
        let run = |wide: bool| -> Vec<f32> {
            let buf = up_f32(&stream, &xh);
            let view: Tensor<f32> = unsafe {
                Tensor::borrow_raw_parts(
                    buf.device_pointer().cu_deviceptr(),
                    ctx.clone(),
                    vec![len as i32],
                    vec![1],
                )
            };
            if wide {
                let (_b, _l) = unsafe {
                    kernels::relu_clamp_sq_inplace_wide(view.partition([128]), 7.3_f32)
                        .sync_on(&stream)
                        .map_err(|e| e.to_string())
                        .unwrap()
                };
            } else {
                let (_b, _l) = unsafe {
                    kernels::relu_clamp_sq_inplace(view.partition([1]), 7.3_f32)
                        .sync_on(&stream)
                        .map_err(|e| e.to_string())
                        .unwrap()
                };
            }
            down_f32(&stream, &buf)
        };
        let got1 = run(false);
        let gotw = run(true);
        for (a, b) in got1.iter().zip(gotw.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "wide clamp must be bit-identical");
        }
        // the dispatcher routes by length divisibility (smoke)
        let buf = up_f32(&stream, &xh);
        let _ = gemm.relu_clamp_sq(&buf, 7.3, len).unwrap();
    }

    /// The rung-2 fat quantizer must be BIT-IDENTICAL to the per-block
    /// kernel (identical per-block op sequence; blocks are independent).
    #[test]
    fn mxfp4_quantize_blocks_bit_identical() {
        let (_d, stream) = dev_stream();
        let gemm = CutileMxfp4Gemm::from_stream(stream.clone());
        let ctx = stream.context().clone();
        let (rows, k) = (64usize, 768usize);
        let blocks = rows * k / 32;
        let mut seed = 0x9E37_79B9u64;
        let mut xh = vec![0.0f32; rows * k];
        for v in xh.iter_mut() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            *v = ((seed >> 33) as i32 as f32) / 1e7;
        }
        let run = |fat: bool, tb: usize| -> (Vec<u8>, Vec<u8>) {
            let x = up_f32(&stream, &xh);
            let p = up_u8(&stream, &vec![0u8; rows * k / 2]);
            let s = up_u8(&stream, &vec![0u8; blocks]);
            let x_v: Tensor<f32> = unsafe {
                Tensor::borrow_raw_parts(
                    x.device_pointer().cu_deviceptr(),
                    ctx.clone(),
                    vec![(rows * k) as i32],
                    vec![1],
                )
            };
            let p_v: Tensor<u8> = unsafe {
                Tensor::borrow_raw_parts(
                    p.device_pointer().cu_deviceptr(),
                    ctx.clone(),
                    vec![(rows * k / 2) as i32],
                    vec![1],
                )
            };
            let s_v: Tensor<u8> = unsafe {
                Tensor::borrow_raw_parts(
                    s.device_pointer().cu_deviceptr(),
                    ctx.clone(),
                    vec![blocks as i32],
                    vec![1],
                )
            };
            if fat {
                let g_v: Tensor<u8> = unsafe {
                    Tensor::borrow_raw_parts(
                        p.device_pointer().cu_deviceptr(),
                        ctx.clone(),
                        vec![blocks as i32],
                        vec![1],
                    )
                };
                let (_g, _p, _s, _x) = unsafe {
                    kernels::mxfp4_quantize_blocks(g_v.partition([tb]), &p_v, &s_v, &x_v)
                        .generics(vec![tb.to_string()])
                        .sync_on(&stream)
                        .map_err(|e| e.to_string())
                        .unwrap()
                };
            } else {
                let (_p, _s, _x) = unsafe {
                    kernels::mxfp4_quantize_block(p_v.partition([16]), &s_v, &x_v)
                        .sync_on(&stream)
                        .map_err(|e| e.to_string())
                        .unwrap()
                };
            }
            (down_u8(&stream, &p), down_u8(&stream, &s))
        };
        let (p1, s1) = run(false, 1);
        for tb in [2usize, 8] {
            let (pf, sf) = run(true, tb);
            assert_eq!(p1, pf, "fat quantizer packed bytes (tb={tb})");
            assert_eq!(s1, sf, "fat quantizer scale bytes (tb={tb})");
        }
        // the dispatcher's fat route (smoke)
        let x = up_f32(&stream, &xh);
        let p = up_u8(&stream, &vec![0u8; rows * k / 2]);
        let s = up_u8(&stream, &vec![0u8; blocks]);
        let x_v: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                x.device_pointer().cu_deviceptr(),
                ctx.clone(),
                vec![(rows * k) as i32],
                vec![1],
            )
        };
        let _ = gemm
            .quantize_rows_wide_async(&x_v, &p, &s, rows, k)
            .unwrap();
    }

    /// The rung-2 fat-tile A/B + the CPU-dequant anchor, at both recorded
    /// nemochonk projection shapes' kb classes: bn=16 must be BIT-IDENTICAL
    /// to the 8-wide kernel; bn>=32 is the backend's wide-tiling class,
    /// gated at the cancellation-aware band (measured 2-3 ulp x abs_acc)
    /// against the ggml-faithful dequant reference (external truth).
    #[test]
    fn mma_grouped_fat_matches_8wide_and_cpu() {
        let (_d, stream) = dev_stream();
        let gemm = CutileMxfp4Gemm::from_stream(stream.clone());
        let ctx = stream.context().clone();
        for (label, n, k, kb) in [
            ("up", 128usize, 768usize, 24usize),
            ("down", 128usize, 4096usize, 128usize),
        ] {
            let e_pool = 4usize;
            let row_bytes = kb * 17;
            let mut pool = vec![0u8; e_pool * n * row_bytes];
            let mut seed = 0xBEEF_C0DEu64;
            for b in pool.iter_mut() {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                *b = (seed >> 33) as u8;
            }
            for e in 0..e_pool {
                for r in 0..n {
                    let row = (e * n + r) * row_bytes;
                    for s in 0..kb {
                        pool[row + kb * 16 + s] %= 201;
                    }
                }
            }
            let ids = [1i32, 2];
            let mut xh = vec![0.0f32; 32 * k];
            for gi in 0..2 {
                for kk in 0..k {
                    xh[gi * 16 * k + kk] = ((gi as f32 * 7.3 + kk as f32 * 0.11).sin()) * 0.9;
                }
            }
            let mk_dev = |v: &[f32]| -> Arc<Tensor<f32>> {
                api::copy_host_vec_to_device(&Arc::new(v.to_vec()))
                    .sync_on(&stream)
                    .map_err(|e| e.to_string())
                    .unwrap()
                    .into()
            };
            let x = mk_dev(&xh);
            let x_v = unsafe {
                Tensor::<f32>::borrow_raw_parts(
                    x.device_pointer().cu_deviceptr(),
                    ctx.clone(),
                    vec![(32 * k) as i32],
                    vec![1],
                )
            };
            let mk_dev_u8 = |len: usize| -> Arc<Tensor<u8>> {
                api::copy_host_vec_to_device(&Arc::new(vec![0u8; len]))
                    .sync_on(&stream)
                    .map_err(|e| e.to_string())
                    .unwrap()
                    .into()
            };
            let packed_dev = mk_dev_u8(32 * k / 2);
            let scales_dev = mk_dev_u8(32 * k / 32);
            let flat = |b: &Arc<Tensor<u8>>, len: usize| -> Tensor<u8> {
                unsafe {
                    Tensor::<u8>::borrow_raw_parts(
                        b.device_pointer().cu_deviceptr(),
                        ctx.clone(),
                        vec![len as i32],
                        vec![1],
                    )
                }
            };
            gemm.quantize_rows(
                &x_v,
                &flat(&packed_dev, 32 * k / 2),
                &flat(&scales_dev, 32 * k / 32),
                32,
                k,
            )
            .expect("quantize");
            let typed = |b: &Arc<Tensor<u8>>, cols: usize| -> Arc<Tensor<f4e2m1fnx2>> {
                Arc::new(unsafe {
                    Tensor::<f4e2m1fnx2>::borrow_raw_parts(
                        b.device_pointer().cu_deviceptr(),
                        ctx.clone(),
                        vec![32 as i32, cols as i32],
                        vec![cols as i32, 1],
                    )
                })
            };
            let typed_s = |b: &Arc<Tensor<u8>>, cols: usize| -> Arc<Tensor<f8e8m0fnu>> {
                Arc::new(unsafe {
                    Tensor::<f8e8m0fnu>::borrow_raw_parts(
                        b.device_pointer().cu_deviceptr(),
                        ctx.clone(),
                        vec![32 as i32, cols as i32],
                        vec![cols as i32, 1],
                    )
                })
            };
            let lhs_packed = typed(&packed_dev, k / 2);
            let lhs_scales = typed_s(&scales_dev, k / 32);
            // rhs views over the pool bytes: data [E*N, KB*16], scales
            // [E*N, KB], row stride KB*17 (the engine's blob layout)
            let pool_dev: Arc<Tensor<u8>> = api::copy_host_vec_to_device(&Arc::new(pool.clone()))
                .sync_on(&stream)
                .map_err(|e| e.to_string())
                .unwrap()
                .into();
            let p = pool_dev.device_pointer().cu_deviceptr();
            let rhs_data = Arc::new(unsafe {
                Tensor::<f4e2m1fnx2>::borrow_raw_parts(
                    p,
                    ctx.clone(),
                    vec![(e_pool * n) as i32, (kb * 16) as i32],
                    vec![row_bytes as i32, 1],
                )
            });
            let rhs_scales = Arc::new(unsafe {
                Tensor::<f8e8m0fnu>::borrow_raw_parts(
                    p + (kb * 16) as u64,
                    ctx.clone(),
                    vec![(e_pool * n) as i32, kb as i32],
                    vec![row_bytes as i32, 1],
                )
            });
            let ids_dev: Arc<Tensor<i32>> = api::copy_host_vec_to_device(&Arc::new(ids.to_vec()))
                .sync_on(&stream)
                .map_err(|e| e.to_string())
                .unwrap()
                .into();
            let ids_a = Arc::new(unsafe {
                Tensor::<i32>::borrow_raw_parts(
                    ids_dev.device_pointer().cu_deviceptr(),
                    ctx.clone(),
                    vec![2],
                    vec![1],
                )
            });
            let run = |bn: usize| -> Vec<f32> {
                let out: Arc<Tensor<f32>> =
                    api::copy_host_vec_to_device(&Arc::new(vec![0.0f32; 32 * n]))
                        .sync_on(&stream)
                        .map_err(|e| e.to_string())
                        .unwrap()
                        .into();
                let out_v: Arc<Tensor<f32>> = Arc::new(unsafe {
                    Tensor::<f32>::borrow_raw_parts(
                        out.device_pointer().cu_deviceptr(),
                        ctx.clone(),
                        vec![(32 * n) as i32],
                        vec![1],
                    )
                });
                if bn == 8 {
                    gemm.mma_grouped(
                        &out_v,
                        &lhs_packed,
                        &lhs_scales,
                        &rhs_data,
                        &rhs_scales,
                        &ids_a,
                        32,
                        n,
                        kb,
                    )
                    .expect("mma8");
                } else {
                    gemm.mma_grouped_fat(
                        &out_v,
                        &lhs_packed,
                        &lhs_scales,
                        &rhs_data,
                        &rhs_scales,
                        &ids_a,
                        32,
                        n,
                        kb,
                        bn,
                    )
                    .expect("mma fat");
                }
                down_f32(&stream, &out_v)
            };
            let got8 = run(8);
            for bn in [16usize, 32, 64, 128] {
                if n % bn != 0 {
                    continue;
                }
                let gotf = run(bn);
                // CPU reference + cancellation-aware band
                let mut deq = vec![0.0f32; 32];
                let mut worst_ab = 0.0f64;
                let mut mism = 0u64;
                let mut worst_cpu = 0.0f64;
                for gi in 0..2 {
                    let e = ids[gi] as usize;
                    let xr = &xh[gi * 16 * k..gi * 16 * k + k];
                    for nn in 0..n {
                        let row = (e * n + nn) * row_bytes;
                        let mut acc = 0.0f64;
                        let mut abs_acc = 0.0f64;
                        for b in 0..kb {
                            let mut blk = [0u8; 17];
                            blk[0] = pool[row + kb * 16 + b];
                            blk[1..17].copy_from_slice(&pool[row + b * 16..row + b * 16 + 16]);
                            let rb: &[BlockMxfp4] = unsafe {
                                std::slice::from_raw_parts(
                                    &blk as *const u8 as *const BlockMxfp4,
                                    1,
                                )
                            };
                            dequantize_row_mxfp4(rb, &mut deq);
                            for kk in 0..32 {
                                let term = deq[kk] as f64 * xr[b * 32 + kk] as f64;
                                acc += term;
                                abs_acc += term.abs();
                            }
                        }
                        let idx = gi * 16 * n + nn;
                        let gv = gotf[idx] as f64;
                        assert!(gv.is_finite(), "nan at bn={bn}");
                        let rel = (gv - acc).abs() / (abs_acc * 0.1 + 1e-3);
                        worst_cpu = worst_cpu.max(rel);
                        if gotf[idx].to_bits() != got8[idx].to_bits() {
                            mism += 1;
                            worst_ab = worst_ab
                                .max((gotf[idx] - got8[idx]).abs() as f64 / (abs_acc + 1e-9));
                        }
                    }
                }
                if bn == 16 {
                    assert_eq!(
                        mism, 0,
                        "{label}: bn=16 must be bit-identical to the 8-wide kernel"
                    );
                } else {
                    assert!(
                        worst_ab <= 1.0e-5,
                        "{label}: bn={bn} ab band {worst_ab:.3e} exceeds the class gate"
                    );
                }
                assert!(
                    worst_cpu <= 1.0,
                    "{label}: bn={bn} cpu gate {worst_cpu:.3e} (act-quant band)"
                );
            }
        }
    }
}
