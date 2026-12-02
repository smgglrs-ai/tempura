use crate::{KernelError, Result};
use cuda_core::{Device, Stream};
use cutile::api;
use cutile::prelude::{DeviceOp, TileKernel, ToHostVec};
use cutile::tensor::{IntoPartition, Reshape, Tensor};
use std::sync::Arc;

#[cutile::module]
pub mod kernels {
    use cutile::core::*;

    /// Element-wise addition: out[i] = a[i] + b[i]
    #[cutile::entry()]
    pub fn cutile_vector_add<const B: i32>(
        out: &mut Tensor<f32, { [B] }>,
        a: &Tensor<f32, { [-1] }>,
        b: &Tensor<f32, { [-1] }>,
    ) {
        let pid = program_id(0);
        let tile_a = a.partition(shape![B]).load([pid]);
        let tile_b = b.partition(shape![B]).load([pid]);
        out.store(tile_a + tile_b);
    }

    /// In-place row-broadcast bias add: out[row, :] += bias[:].
    /// `out` is flat row-major [rows*N] partitioned by [N] (one program per
    /// row); `bias` is [N]. In-place via out.load/out.store (same pattern
    /// as the upstream `increment` test kernel). Rows beyond the valid
    /// region (m_pad padding) receive the bias too -- harmless: pad rows
    /// never enter the KV cache or downstream reads.
    #[cutile::entry()]
    pub fn cutile_bias_add_rows<const N: i32>(
        out: &mut Tensor<f32, { [N] }>,
        bias: &Tensor<f32, { [-1] }>,
    ) {
        let tile_b = bias.partition(shape![N]).load([0i32]);
        let x = out.load();
        out.store(x + tile_b);
    }

    /// Row-broadcast bias add for NON-power-of-two column counts (Qwen2
    /// q_dim 3584 = 2^9 * 7 -- cutile tile dims must be powers of two, so
    /// cutile_bias_add_rows cannot partition by [cols]). `out` is flat
    /// row-major [rows * cols] partitioned into B-element tiles (B a power
    /// of two dividing cols, TPR = cols / B tiles per row); program pid
    /// handles flat tile pid, whose bias tile within its row is pid % TPR.
    /// Same math as cutile_bias_add_rows -- bitwise-equal when TPR == 1.
    #[cutile::entry()]
    pub fn cutile_bias_add_rows_tiled<const B: i32, const TPR: i32>(
        out: &mut Tensor<f32, { [B] }>,
        bias: &Tensor<f32, { [-1] }>,
    ) {
        let pid = program_id(0);
        let tile_b = bias.partition(shape![B]).load([pid % TPR]);
        let x = out.load();
        out.store(x + tile_b);
    }

    /// SiLU-gated MLP: out[i] = SiLU(gate[i]) * up[i]
    ///
    /// SiLU(x) = x * sigmoid(x) = x / (1 + exp(-x))
    #[cutile::entry()]
    pub fn cutile_silu_mul<const B: i32>(
        out: &mut Tensor<f32, { [B] }>,
        gate: &Tensor<f32, { [-1] }>,
        up: &Tensor<f32, { [-1] }>,
    ) {
        let pid = program_id(0);
        let tile_g = gate.partition(shape![B]).load([pid]);
        let tile_up = up.partition(shape![B]).load([pid]);
        let neg_one = broadcast_scalar(-1.0_f32, shape![B]);
        let pos_one = broadcast_scalar(1.0_f32, shape![B]);
        let denom = pos_one + exp(tile_g * neg_one);
        // SiLU: x / (1 + exp(-x))
        let silu = tile_g * (pos_one / denom);
        out.store(silu * tile_up);
    }

    /// Qwen3.5-family fused Q+sigmoid-gate split: the q_proj GEMM emits
    /// per head [q_head | gate_head] (2*HD per head). One program per
    /// (m*heads) head loads its two fused tiles and stores them into the
    /// compact q [m*heads*HD] and gate [m*heads*HD] outputs. The q tile
    /// gets the per-head bias tile added (forward_quantized's semantics:
    /// the first q_dim bias entries on the SPLIT q, no gate bias --
    /// callers without a q bias pass zeros).
    #[cutile::entry()]
    pub fn cutile_qgate_split<const B: i32, const N_HEADS: i32>(
        q_out: &mut Tensor<f32, { [B] }>,
        g_out: &mut Tensor<f32, { [B] }>,
        fused: &Tensor<f32, { [-1] }>,
        q_bias: &Tensor<f32, { [-1] }>,
    ) {
        let pid = program_id(0);
        let h = pid % N_HEADS;
        let fp = fused.partition(shape![B]);
        let b = q_bias.partition(shape![B]).load([h]);
        q_out.store(fp.load([2 * pid]) + b);
        g_out.store(fp.load([2 * pid + 1]));
    }

    /// Sigmoid-gated attention output (qwen35): out[i] = sigmoid(gate[i]) * x[i].
    #[cutile::entry()]
    pub fn cutile_sigmoid_mul<const B: i32>(
        out: &mut Tensor<f32, { [B] }>,
        gate: &Tensor<f32, { [-1] }>,
        x: &Tensor<f32, { [-1] }>,
    ) {
        let pid = program_id(0);
        let tile_g = gate.partition(shape![B]).load([pid]);
        let tile_x = x.partition(shape![B]).load([pid]);
        let neg_one = broadcast_scalar(-1.0_f32, shape![B]);
        let pos_one = broadcast_scalar(1.0_f32, shape![B]);
        let sig = pos_one / (pos_one + exp(tile_g * neg_one));
        out.store(sig * tile_x);
    }

    /// f32 -> f16 element cast (p24 f16 KV pool): one program per B-element
    /// block.  Used by the KV append path -- the pool stores half the
    /// bytes; conversion happens in registers.
    #[cutile::entry()]
    pub fn cutile_cast_f32_f16<const B: i32>(
        out: &mut Tensor<half::f16, { [B] }>,
        src: &Tensor<f32, { [-1] }>,
    ) {
        let pid = program_id(0);
        let tile: Tile<f32, { [B] }> = src.partition(shape![B]).load([pid]);
        let cast: Tile<half::f16, { [B] }> = convert_tile(tile);
        out.store(cast);
    }

    /// f16 -> f32 element cast (p24 f16 KV pool): one program per B-element
    /// block.  Used by the swap path to rebuild the f32 host mirror from
    /// an f16 pool (the DRAM tier keeps an f32 mirror for now).
    #[cutile::entry()]
    pub fn cutile_cast_f16_f32<const B: i32>(
        out: &mut Tensor<f32, { [B] }>,
        src: &Tensor<half::f16, { [-1] }>,
    ) {
        let pid = program_id(0);
        let tile: Tile<half::f16, { [B] }> = src.partition(shape![B]).load([pid]);
        let cast: Tile<f32, { [B] }> = convert_tile(tile);
        out.store(cast);
    }

    /// f32 -> e4m3 element cast (e4m3 KV pool): one program per B-element
    /// block.  Tile-level port of `tempura_kernels::e4m3::f32_to_e4m3_bits`
    /// (the ONE shared implementation, which this mirrors bit-for-bit):
    /// RNE on the 20 dropped mantissa bits, saturation to +-448, subnormal
    /// flush, NaN -> 0x7F.  Storage is raw u8.
    #[cutile::entry()]
    pub fn cutile_cast_f32_e4m3<const B: i32>(
        out: &mut Tensor<u8, { [B] }>,
        src: &Tensor<f32, { [-1] }>,
    ) {
        let pid = program_id(0);
        let x: Tile<f32, { [B] }> = src.partition(shape![B]).load([pid]);

        // NaN detect on the ORIGINAL bits (float min/max would swallow
        // NaN -- max(NaN, 448) = 448 on PTX).  abs > inf-bits <=> NaN;
        // both fit positive-i32 so the tile compare is sign-agnostic.
        let xb: Tile<u32, { [B] }> = bitcast(x);
        let m_abs: Tile<u32, { [B] }> = broadcast_scalar(0x7FFF_FFFF_u32, shape![B]);
        let m_inf: Tile<u32, { [B] }> = broadcast_scalar(0x7F80_0000_u32, shape![B]);
        let is_nan: Tile<bool, { [B] }> = gt_tile(andi(xb, m_abs), m_inf);

        // Saturate to +-448 (E4M3FN has no infinity).
        let lo: Tile<f32, { [B] }> = broadcast_scalar(-448.0_f32, shape![B]);
        let hi: Tile<f32, { [B] }> = broadcast_scalar(448.0_f32, shape![B]);
        let xc = min_tile(max_tile(x, lo), hi);

        let bits: Tile<u32, { [B] }> = bitcast(xc);
        // Sign bit via the top byte (bits >> 24 & 0x80) -- the DSL cannot
        // parse the u32 literal 0x8000_0000 (i32 literal overflow).
        let c_24: Tile<u32, { [B] }> = broadcast_scalar(24_u32, shape![B]);
        let c_80: Tile<u32, { [B] }> = broadcast_scalar(0x80_u32, shape![B]);
        let sign8: Tile<u32, { [B] }> = andi(shri(bits, c_24), c_80);
        let abs: Tile<u32, { [B] }> = andi(bits, m_abs);
        let c_23: Tile<u32, { [B] }> = broadcast_scalar(23_u32, shape![B]);
        let exp: Tile<u32, { [B] }> = shri(abs, c_23);
        let c_man: Tile<u32, { [B] }> = broadcast_scalar(0x007F_FFFF_u32, shape![B]);
        let man: Tile<u32, { [B] }> = andi(abs, c_man);

        // Normal iff f32 exponent >= 121 (2^-6, the smallest e4m3
        // normal); below that -> signed zero (subnormal flush).
        let c_120: Tile<u32, { [B] }> = broadcast_scalar(120_u32, shape![B]);
        let is_norm: Tile<bool, { [B] }> = gt_tile(exp, c_120);

        // RNE on the 20 dropped mantissa bits.
        let c_20: Tile<u32, { [B] }> = broadcast_scalar(20_u32, shape![B]);
        let kept: Tile<u32, { [B] }> = shri(man, c_20);
        let c_drop: Tile<u32, { [B] }> = broadcast_scalar(0x000F_FFFF_u32, shape![B]);
        let dropped: Tile<u32, { [B] }> = andi(man, c_drop);
        let c_half: Tile<u32, { [B] }> = broadcast_scalar(0x0008_0000_u32, shape![B]);
        let gt_half: Tile<bool, { [B] }> = gt_tile(dropped, c_half);
        let eq_half: Tile<bool, { [B] }> = eq_tile(dropped, c_half);
        let c_1: Tile<u32, { [B] }> = broadcast_scalar(1_u32, shape![B]);
        let odd: Tile<bool, { [B] }> = eq_tile(andi(kept, c_1), c_1);
        let round_up: Tile<bool, { [B] }> = gt_half | (eq_half & odd);
        let c_0: Tile<u32, { [B] }> = broadcast_scalar(0_u32, shape![B]);
        let kept2: Tile<u32, { [B] }> = kept + select(round_up, c_1, c_0);
        // Carry: kept2 == 8 -> mantissa 0, exponent +1.  (e2 = 16 is
        // unreachable: the 448 clamp caps the top binade -- see the
        // shared helper's docs.)
        let c_8: Tile<u32, { [B] }> = broadcast_scalar(8_u32, shape![B]);
        let carry: Tile<bool, { [B] }> = eq_tile(kept2, c_8);
        let man_f: Tile<u32, { [B] }> = select(carry, c_0, kept2);
        let e2f: Tile<u32, { [B] }> =
            (exp - c_120) + select(carry, c_1, c_0); // wraps on flush lanes; discarded
        let c_3: Tile<u32, { [B] }> = broadcast_scalar(3_u32, shape![B]);
        let body: Tile<u32, { [B] }> = ori(ori(shli(e2f, c_3, overflow::NoUnsignedWrap), man_f), sign8);
        let res: Tile<u32, { [B] }> = select(is_norm, body, sign8);
        let res: Tile<u32, { [B] }> = select(is_nan, broadcast_scalar(0x7F_u32, shape![B]), res);
        let c_ff: Tile<u32, { [B] }> = broadcast_scalar(0xFF_u32, shape![B]);
        let b8: Tile<u8, { [B] }> = trunci(andi(res, c_ff), overflow::NoUnsignedWrap);
        out.store(b8);
    }

    /// e4m3 -> f32 element cast (e4m3 KV pool): one program per B-element
    /// block.  Tile-level port of `tempura_kernels::e4m3::e4m3_bits_to_f32`
    /// (EXACT for normals; subnormals flush to signed zero; the exp==15
    /// NaN encodings map through the normal path -- unreachable from our
    /// writer).  Used by the swap path to rebuild the f32 host mirror.
    #[cutile::entry()]
    pub fn cutile_cast_e4m3_f32<const B: i32>(
        out: &mut Tensor<f32, { [B] }>,
        src: &Tensor<u8, { [-1] }>,
    ) {
        let pid = program_id(0);
        let raw: Tile<u8, { [B] }> = src.partition(shape![B]).load([pid]);
        let w: Tile<u32, { [B] }> = exti(raw);
        let c_80: Tile<u32, { [B] }> = broadcast_scalar(0x80_u32, shape![B]);
        let c_3: Tile<u32, { [B] }> = broadcast_scalar(3_u32, shape![B]);
        let c_0f: Tile<u32, { [B] }> = broadcast_scalar(0x0F_u32, shape![B]);
        let c_07: Tile<u32, { [B] }> = broadcast_scalar(0x07_u32, shape![B]);
        let c_20: Tile<u32, { [B] }> = broadcast_scalar(20_u32, shape![B]);
        let c_23: Tile<u32, { [B] }> = broadcast_scalar(23_u32, shape![B]);
        let c_24: Tile<u32, { [B] }> = broadcast_scalar(24_u32, shape![B]);
        let c_120: Tile<u32, { [B] }> = broadcast_scalar(120_u32, shape![B]);
        let c_0: Tile<u32, { [B] }> = broadcast_scalar(0_u32, shape![B]);
        let sign: Tile<u32, { [B] }> = shli(andi(w, c_80), c_24, overflow::NoUnsignedWrap);
        let exp: Tile<u32, { [B] }> = andi(shri(w, c_3), c_0f);
        let man: Tile<u32, { [B] }> = shli(andi(w, c_07), c_20, overflow::NoUnsignedWrap);
        // f32 bits = sign | (exp + 120) << 23 | man << 20; exp == 0
        // (subnormal encodings) -> signed zero.
        let norm: Tile<u32, { [B] }> =
            ori(ori(sign, shli(exp + c_120, c_23, overflow::NoUnsignedWrap)), man);
        let bits: Tile<u32, { [B] }> = select(ne_tile(exp, c_0), norm, sign);
        let f: Tile<f32, { [B] }> = bitcast(bits);
        out.store(f);
    }

    /// GELU-gated MLP (Gemma GeGLU): out[i] = gelu(gate[i]) * up[i].
    /// gelu(x) = 0.5*x*(1 + tanh(sqrt(2/pi) * (x + 0.044715*x^3)));
    /// tanh via 1 - 2/(exp(2y)+1) (overflow-safe: y -> inf gives 1).
    #[cutile::entry()]
    pub fn cutile_gelu_mul<const B: i32>(
        out: &mut Tensor<f32, { [B] }>,
        gate: &Tensor<f32, { [-1] }>,
        up: &Tensor<f32, { [-1] }>,
    ) {
        let pid = program_id(0);
        let tile_g = gate.partition(shape![B]).load([pid]);
        let tile_up = up.partition(shape![B]).load([pid]);
        let half: Tile<f32, { [B] }> = broadcast_scalar(0.5_f32, shape![B]);
        let one: Tile<f32, { [B] }> = broadcast_scalar(1.0_f32, shape![B]);
        let two: Tile<f32, { [B] }> = broadcast_scalar(2.0_f32, shape![B]);
        let sqrt_2_over_pi: Tile<f32, { [B] }> =
            broadcast_scalar(0.797_884_56_f32, shape![B]);
        let gelu_coef: Tile<f32, { [B] }> = broadcast_scalar(0.044_715_f32, shape![B]);
        // x + 0.044715 * x^3, scaled by sqrt(2/pi).
        let y = (tile_g + tile_g * tile_g * tile_g * gelu_coef) * sqrt_2_over_pi;
        let e = exp(y * two);
        let tanh_y = one - two / (e + one);
        let g = half * tile_g * (one + tanh_y);
        out.store(g * tile_up);
    }

    /// Gemma-4 SWA-layer zero-pad: scatter compact per-head C-blocks into a
    /// wider (C*ratio) per-head layout.  `dst` is flat [rows * nblocks *
    /// ratio * C]; program pid owns dst block pid -- data blocks (j % ratio
    /// == 0) copy src block (r*nblocks + j/ratio), pad blocks store zeros
    /// (every call, so the dst never needs separate zeroing).  Grid is
    /// inferred from the dst partition.
    #[cutile::entry()]
    pub fn cutile_pad_blocks<const C: i32>(
        dst: &mut Tensor<f32, { [C] }>,
        src: &Tensor<f32, { [-1] }>,
        nblocks: i32,
        ratio: i32,
    ) {
        let pid = program_id(0);
        let dst_bpr = nblocks * ratio;
        let r = pid / dst_bpr;
        let j = pid % dst_bpr;
        if j % ratio == 0 {
            let t = src.partition(shape![C]).load([r * nblocks + j / ratio]);
            dst.store(t);
        } else {
            let z: Tile<f32, { [C] }> = constant(0.0_f32, shape![C]);
            dst.store(z);
        }
    }

    /// Inverse of [`cutile_pad_blocks`]: gather the compact [rows * nblocks
    /// * C] layout back out of the padded [rows * nblocks * ratio * C]
    /// tensor (Gemma-4 SWA attention output -> o_proj input).
    #[cutile::entry()]
    pub fn cutile_gather_blocks<const C: i32>(
        dst: &mut Tensor<f32, { [C] }>,
        src: &Tensor<f32, { [-1] }>,
        nblocks: i32,
        ratio: i32,
    ) {
        let pid = program_id(0);
        let src_bpr = nblocks * ratio;
        let r = pid / nblocks;
        let h = pid % nblocks;
        let t = src.partition(shape![C]).load([r * src_bpr + h * ratio]);
        dst.store(t);
    }

    /// Column-block gather: dst row r (C elements) = src block
    /// (r * blocks_per_row + offset_blocks).  Extracts a contiguous
    /// [rows, C] slice out of a [rows, blocks_per_row * C] tensor (Gemma-4
    /// PLE: layer l's [m, ple] slice of the [m, n_layers*ple]
    /// per-layer-input tensor).
    #[cutile::entry()]
    pub fn cutile_gather_cols<const C: i32>(
        dst: &mut Tensor<f32, { [C] }>,
        src: &Tensor<f32, { [-1] }>,
        blocks_per_row: i32,
        offset_blocks: i32,
    ) {
        let pid = program_id(0);
        let t = src.partition(shape![C]).load([pid * blocks_per_row + offset_blocks]);
        dst.store(t);
    }

    /// Strided block gather (MLA): dst tile pid = src tile
    /// (row * src_stride_c + src_off_c + ch), where pid decomposes as
    /// (row, ch) with ch in 0..chunks.  Extracts a [rows, chunks*C] slice
    /// at a C-aligned offset out of a [rows, src_stride_c*C] tensor --
    /// e.g. head h's q_nope block out of the [seq, heads, q_head_dim] q
    /// projection.  All offsets/strides are in C-tile units.
    #[cutile::entry()]
    pub fn cutile_gather_off<const C: i32>(
        dst: &mut Tensor<f32, { [C] }>,
        src: &Tensor<f32, { [-1] }>,
        src_stride_c: i32,
        src_off_c: i32,
        chunks: i32,
    ) {
        let pid = program_id(0);
        let r = pid / chunks;
        let ch = pid % chunks;
        let t = src.partition(shape![C]).load([r * src_stride_c + src_off_c + ch]);
        dst.store(t);
    }

    /// Strided block scatter (MLA): the inverse of [`cutile_gather_off`] --
    /// writes src tile pid into dst tile (row * dst_stride_c + dst_off_c +
    /// ch).  Launched over the FULL destination tile count (rows *
    /// dst_stride_c); programs outside the target block range store
    /// nothing, so the rest of dst is preserved (zero-fill it beforehand
    /// when the tail must read as zero, e.g. the pow2-padded latent rows).
    #[cutile::entry()]
    pub fn cutile_scatter_off<const C: i32>(
        dst: &mut Tensor<f32, { [C] }>,
        src: &Tensor<f32, { [-1] }>,
        dst_stride_c: i32,
        dst_off_c: i32,
        chunks: i32,
        rows: i32,
    ) {
        let pid = program_id(0);
        let r = pid / dst_stride_c;
        let c = pid % dst_stride_c;
        if c >= dst_off_c && c < dst_off_c + chunks && r < rows {
            let t = src
                .partition(shape![C])
                .load([r * chunks + (c - dst_off_c)]);
            dst.store(t);
        }
    }

    /// Norm-mode (adjacent-pair) RoPE over a compact rope-portion tensor
    /// (MLA): the device twin of `engine/src/mla.rs` `MlaRope::apply`.
    /// x is flat [num_sh * rope_dim] (num_sh = seq * heads); pair j of
    /// head sh is (x[2p], x[2p+1]) with p = sh*half + j, rotated by
    /// (cos, sin) from CALLER-SUPPLIED tables -- the exact llama.cpp
    /// deepseek2 YaRN chain (corr dims, mscale) cannot be expressed as
    /// (theta, attn_factor), so the engine computes the tables with the
    /// same `MlaRope::cos_sin` the CPU reference uses and uploads them
    /// once per positions slice (cached across layers).
    ///
    /// Grid: one [2]-tile program per pair (z.size()/2). The rotation
    /// arithmetic (x0*c - x1*s, x0*s + x1*c on [1]-tiles) is op-for-op
    /// the host reference -- BIT-IDENTICAL output.
    #[cutile::entry()]
    pub fn cutile_rope_norm(
        z: &mut Tensor<f32, { [2] }>,
        x: &Tensor<f32, { [-1] }>,
        cos_table: &Tensor<f32, { [-1] }>,
        sin_table: &Tensor<f32, { [-1] }>,
        heads: i32,
        half: i32,
    ) {
        let pid = program_id(0);
        let sh = pid / half;
        let j = pid % half;
        let t = sh / heads;
        let c: Tile<f32, { [1] }> = cos_table.partition(shape![1]).load([t * half + j]);
        let s: Tile<f32, { [1] }> = sin_table.partition(shape![1]).load([t * half + j]);
        let x0: Tile<f32, { [1] }> = x.partition(shape![1]).load([2 * pid]);
        let x1: Tile<f32, { [1] }> = x.partition(shape![1]).load([2 * pid + 1]);
        let o0: Tile<f32, { [1] }> = x0 * c - x1 * s;
        let o1: Tile<f32, { [1] }> = x0 * s + x1 * c;
        let idx: Tile<i32, { [2] }> = iota(shape![2]);
        let zero: i32 = 0;
        let mask: Tile<bool, { [2] }> = eq_tile(idx, broadcast_scalar(zero, shape![2]));
        let out: Tile<f32, { [2] }> = select(mask, o0.broadcast(shape![2]), o1.broadcast(shape![2]));
        z.store(out);
    }

    /// Indexed row gather (MoE): dst row r = src row idx[r].  One program
    /// per (row, C-tile); `width_c` is the row width in C-tiles.  Gathers
    /// the token rows routed to one expert into a compact activation.
    #[cutile::entry()]
    pub fn cutile_gather_rows<const C: i32>(
        dst: &mut Tensor<f32, { [C] }>,
        src: &Tensor<f32, { [-1] }>,
        idx: &Tensor<i32, { [-1] }>,
        width_c: i32,
    ) {
        let pid = program_id(0);
        let r = pid / width_c;
        let c = pid % width_c;
        let src_row: i32 = tile_to_scalar(
            idx.partition(shape![1]).load([r]).reshape(shape![]),
        );
        let t = src.partition(shape![C]).load([src_row * width_c + c]);
        dst.store(t);
    }

    /// MoE scatter-accumulate (one expert, race-free): for token t,
    /// dst[t] = acc[t] + (inv_idx[t] >= 0 ? w[t] * src[inv_idx[t]] : 0).
    /// `inv_idx` maps each token to its row in this expert's gathered
    /// activation (-1 = not routed here), so every token has at most one
    /// contributing row and the pure-functional update needs no atomics.
    /// `acc` and `dst` are separate buffers (ping-pong across experts).
    #[cutile::entry()]
    pub fn cutile_moe_accum<const C: i32>(
        dst: &mut Tensor<f32, { [C] }>,
        acc: &Tensor<f32, { [-1] }>,
        src: &Tensor<f32, { [-1] }>,
        inv_idx: &Tensor<i32, { [-1] }>,
        w: &Tensor<f32, { [-1] }>,
        width_c: i32,
    ) {
        let pid = program_id(0);
        let t = pid / width_c;
        let c = pid % width_c;
        let r: i32 = tile_to_scalar(
            inv_idx.partition(shape![1]).load([t]).reshape(shape![]),
        );
        let cur = acc.partition(shape![C]).load([pid]);
        if r >= 0 {
            let wt: f32 = tile_to_scalar(w.partition(shape![1]).load([t]).reshape(shape![]));
            let add = src.partition(shape![C]).load([r * width_c + c]);
            dst.store(cur + add * broadcast_scalar(wt, shape![C]));
        } else {
            dst.store(cur);
        }
    }

    /// Indexed row gather at a global offset (MoE): dst row r = src row
    /// idx_all[start + r].  Same as [`cutile_gather_rows`] but the index
    /// vector is the ONE routing-metadata upload (rows sorted by expert,
    /// `start` = the expert's offset) -- no per-expert H2D.
    #[cutile::entry()]
    pub fn cutile_gather_rows_off<const C: i32>(
        dst: &mut Tensor<f32, { [C] }>,
        src: &Tensor<f32, { [-1] }>,
        idx_all: &Tensor<i32, { [-1] }>,
        start: i32,
        width_c: i32,
    ) {
        let pid = program_id(0);
        let r = pid / width_c;
        let c = pid % width_c;
        let src_row: i32 = tile_to_scalar(
            idx_all.partition(shape![1]).load([start + r]).reshape(shape![]),
        );
        let t = src.partition(shape![C]).load([src_row * width_c + c]);
        dst.store(t);
    }

    /// MoE scatter-accumulate from the selection metadata: for token t,
    /// dst[t] = acc[t] + w * src[row] where (w, row) is the entry of t's
    /// top-k selection list matching `expert` (scanned in selection
    /// order -- a token selects an expert at most once, so at most one
    /// entry matches).  Same op order as [`cutile_moe_accum`].
    #[cutile::entry()]
    pub fn cutile_moe_accum_sel<const C: i32>(
        dst: &mut Tensor<f32, { [C] }>,
        acc: &Tensor<f32, { [-1] }>,
        src: &Tensor<f32, { [-1] }>,
        sel_expert: &Tensor<i32, { [-1] }>,
        sel_weight: &Tensor<f32, { [-1] }>,
        sel_row: &Tensor<i32, { [-1] }>,
        expert: i32,
        n_used: i32,
        width_c: i32,
    ) {
        let pid = program_id(0);
        let t = pid / width_c;
        let c = pid % width_c;
        let mut row: i32 = -1;
        let mut wt: f32 = 0.0;
        let mut k: i32 = 0;
        while k < n_used {
            let e_k: i32 = tile_to_scalar(
                sel_expert.partition(shape![1]).load([t * n_used + k]).reshape(shape![]),
            );
            if e_k == expert {
                wt = tile_to_scalar(
                    sel_weight.partition(shape![1]).load([t * n_used + k]).reshape(shape![]),
                );
                row = tile_to_scalar(
                    sel_row.partition(shape![1]).load([t * n_used + k]).reshape(shape![]),
                );
            }
            k = k + 1;
        }
        let cur = acc.partition(shape![C]).load([pid]);
        if row >= 0 {
            let add = src.partition(shape![C]).load([row * width_c + c]);
            dst.store(cur + add * broadcast_scalar(wt, shape![C]));
        } else {
            dst.store(cur);
        }
    }

    /// Device-side MoE routing (mla-fast4): the EXACT host semantics of
    /// forward_mla_moe's routing (sigmoid/softmax scores, V3 selection
    /// bias, stable-sort top-k, unbiased weights, optional weights_norm +
    /// routed scale) computed from the on-device router logits -- kills
    /// the per-layer router D2H sync of the decode loop.
    ///
    /// Grid: [n_used] programs; EVERY program redundantly computes the
    /// full top-n_used selection and stores ONLY its own slot's (expert,
    /// weight). Construction (every op a pattern proven in shipped
    /// kernels -- the cutile JIT cannot instantiate some [1]-tile
    /// reductions/exps, see the round-4 log):
    ///   - scores as an [E]-tile (sigmoid: 1/(1+exp(-l)) exactly the
    ///     cutile_silu_mul formula; softmax: scalar max fold, [E]-tile
    ///     exp, SEQUENTIAL scalar sum from the scratch readback = the
    ///     host `exps.iter().sum()` order), stored to `score_buf`;
    ///     per-access scores are scalar loads from that buffer (every
    ///     program writes IDENTICAL bytes -- a benign same-value race)
    ///   - selection: scalar argmax with strict > over ascending index
    ///     (the host stable descending sort's first n_used; ties ->
    ///     smallest index); the selected set is an [E]-wide f32 mask
    ///     tile, stored to `mask_buf` and read back with own-store
    ///     scalar loads (same-thread global coherence)
    ///   - weights = the UNBIASED scores in selection order; wsum
    ///     accumulated sequentially (the host `weights.iter().sum()`);
    ///     weights_norm: w /= wsum when wsum > 0; then w *= routed_scale
    ///
    /// E must be a power of two (the tile width). exp is the device f32
    /// exp -- ulp-class differences vs the host libm can flip near-tied
    /// selections; gated by the kernels unit test + the real-model ppl.
    #[cutile::entry()]
    pub fn cutile_moe_route<const E: i32>(
        sel_expert: &mut Tensor<i32, { [1] }>,
        sel_weight: &mut Tensor<f32, { [1] }>,
        score_buf: &mut Tensor<f32, { [E] }>,
        mask_buf: &mut Tensor<f32, { [E] }>,
        logits: &Tensor<f32, { [-1] }>,
        bias: &Tensor<f32, { [-1] }>,
        n_used: i32,
        sigmoid_gating: i32,
        weights_norm: i32,
        routed_scale: f32,
    ) {
        let k = program_id(0);
        let lt: Tile<f32, { [E] }> = logits.partition(shape![E]).load([0]);
        let one: Tile<f32, { [E] }> = broadcast_scalar(1.0_f32, shape![E]);
        let scores: Tile<f32, { [E] }> = if sigmoid_gating != 0 {
            let neg_one = broadcast_scalar(-1.0_f32, shape![E]);
            one / (one + exp(lt * neg_one))
        } else {
            // scalar max fold (host order)
            let mut smax: f32 = -3.4028234663852886e38;
            let mut i: i32 = 0;
            while i < E {
                let l: f32 = tile_to_scalar(
                    logits.partition(shape![1]).load([i]).reshape(shape![]),
                );
                if l > smax {
                    smax = l;
                }
                i = i + 1;
            }
            let exps: Tile<f32, { [E] }> = exp(lt - broadcast_scalar(smax, shape![E]));
            score_buf.store(exps);
            // sequential ascending sum (the host exps.iter().sum() order)
            let mut ssum: f32 = 0.0;
            let mut i: i32 = 0;
            while i < E {
                let e: f32 = tile_to_scalar(
                    score_buf.partition(shape![1]).load([i]).reshape(shape![]),
                );
                ssum = ssum + e;
                i = i + 1;
            }
            exps / broadcast_scalar(ssum, shape![E])
        };
        score_buf.store(scores);

        let zero_f: Tile<f32, { [E] }> = constant(0.0_f32, shape![E]);
        let one_f: Tile<f32, { [E] }> = constant(1.0_f32, shape![E]);
        let idx: Tile<i32, { [E] }> = iota(shape![E]);
        let mut sel_mask: Tile<f32, { [E] }> = zero_f;
        mask_buf.store(sel_mask);

        let mut wsum: f32 = 0.0;
        let mut my_e: i32 = 0;
        let mut my_w: f32 = 0.0;
        let mut s: i32 = 0;
        while s < n_used {
            let mut best_key: f32 = -3.4028234663852886e38;
            let mut best_i: i32 = -1;
            let mut best_sc: f32 = 0.0;
            let mut i: i32 = 0;
            while i < E {
                let member: f32 = tile_to_scalar(
                    mask_buf.partition(shape![1]).load([i]).reshape(shape![]),
                );
                if member < 0.5 {
                    let sc: f32 = tile_to_scalar(
                        score_buf.partition(shape![1]).load([i]).reshape(shape![]),
                    );
                    let b_i: f32 = tile_to_scalar(
                        bias.partition(shape![1]).load([i]).reshape(shape![]),
                    );
                    let key: f32 = sc + b_i;
                    if key > best_key {
                        best_key = key;
                        best_i = i;
                        best_sc = sc;
                    }
                }
                i = i + 1;
            }
            wsum = wsum + best_sc;
            if s == k {
                my_e = best_i;
                my_w = best_sc;
            }
            let lane_eq: Tile<bool, { [E] }> =
                eq_tile(idx, broadcast_scalar(best_i, shape![E]));
            sel_mask = select(lane_eq, one_f, sel_mask);
            mask_buf.store(sel_mask);
            s = s + 1;
        }
        if weights_norm != 0 && wsum > 0.0 {
            my_w = my_w / wsum;
        }
        if routed_scale != 1.0 {
            my_w = my_w * routed_scale;
        }
        sel_expert.store(broadcast_scalar(my_e, shape![1]));
        sel_weight.store(broadcast_scalar(my_w, shape![1]));
    }

    /// Slot-major MoE combine (decode): dst[j] = acc[j] + sum_k
    /// sel_weight[k] * src[k * width + j] over the [n_slots, width]
    /// grouped down-projection output -- fixed ascending k order
    /// (deterministic). The grouped-arm twin of [`cutile_moe_accum_sel`].
    #[cutile::entry()]
    pub fn cutile_moe_weighted_rows<const C: i32>(
        dst: &mut Tensor<f32, { [C] }>,
        acc: &Tensor<f32, { [-1] }>,
        src: &Tensor<f32, { [-1] }>,
        sel_weight: &Tensor<f32, { [-1] }>,
        n_slots: i32,
        width_c: i32,
    ) {
        let pid = program_id(0);
        let c = pid % width_c;
        let mut out = acc.partition(shape![C]).load([pid]);
        let mut k: i32 = 0;
        while k < n_slots {
            let wt: f32 = tile_to_scalar(
                sel_weight.partition(shape![1]).load([k]).reshape(shape![]),
            );
            let add = src.partition(shape![C]).load([k * width_c + c]);
            out = out + add * broadcast_scalar(wt, shape![C]);
            k = k + 1;
        }
        dst.store(out);
    }

    /// Element-wise scale: out[i] = x[i] * s (Gemma-4 layer_output_scale).
    #[cutile::entry()]
    pub fn cutile_scale<const B: i32>(
        out: &mut Tensor<f32, { [B] }>,
        x: &Tensor<f32, { [-1] }>,
        s: f32,
    ) {
        let pid = program_id(0);
        let tile = x.partition(shape![B]).load([pid]);
        let st = broadcast_scalar(s, shape![B]);
        out.store(tile * st);
    }

    /// Q8 quantize-dequantize round-trip over 32-element blocks.
    ///
    /// Snaps each element to the nearest int8-representable value within
    /// its block, then restores to f32.  B must equal 32.
    ///
    ///   amax  = max |x_in[i]|
    ///   scale = amax / 127.0
    ///   q     = clamp(round(x / scale), -128, 127)
    ///   out   = q * scale
    #[cutile::entry()]
    pub fn cutile_q8_snap<const B: i32>(
        out: &mut Tensor<f32, { [B] }>,
        x_in: &Tensor<f32, { [-1] }>,
    ) {
        let pid = program_id(0);
        let tile = x_in.partition(shape![B]).load([pid]);
        let abs_tile = absf(tile);
        // reduce broadcasts the max back across all B elements (same output shape as input).
        let amax = reduce(abs_tile, 0i32, 0.0f32, |acc, x| max(acc, x));
        let eps = broadcast_scalar(1e-9_f32, shape![B]);
        let c127 = broadcast_scalar(127.0_f32, shape![B]);
        let inv_scale = c127 / (amax + eps);
        let scale = (amax + eps) / c127;
        // Quantise then dequantise: truncation toward zero is acceptable
        // since the error is at most 0.5 * scale per element.
        let q = tile * inv_scale;
        out.store(q * scale);
    }
}

/// Tile width for 1D elementwise and q8 kernels (32 elements = one Q8 block).
const B: usize = 32;

/// Tile width for the device-side SiLU-gated multiply: 256 f32 (1KB) per
/// program. The 32-element tiles moved only 384B per block; 256 keeps the
/// same math (elementwise -- bitwise-identical for any tile size) with
/// properly sized memory transactions.
const SILU_B: usize = 256;

/// Tile width for the f32<->f16 cast kernels (4KB reads / 2KB writes).
pub const CAST_B: usize = 1024;

/// Cast the first `n` elements of an f32 device tensor into an f16 device
/// tensor (p24 f16 KV pool append path).  `src` must hold at least
/// `n` rounded up to a CAST_B multiple; `dst` is RESIZED to that count
/// (the returned Arc replaces the caller's).  Async on `stream`.
pub fn cast_f32_to_f16_dev(
    src: &Arc<Tensor<f32>>,
    dst: Arc<Tensor<half::f16>>,
    n: usize,
    stream: &Arc<Stream>,
) -> Result<Arc<Tensor<half::f16>>> {
    let n_pad = n.div_ceil(CAST_B) * CAST_B;
    if src.size() < n_pad {
        return Err(KernelError::InvalidConfig(format!(
            "cast_f32_to_f16: src holds {} elements, need {n_pad}",
            src.size()
        )));
    }
    let dst_tensor = match Arc::try_unwrap(dst) {
        Ok(t) if t.size() == n_pad => t,
        Ok(t) => t
            .reshape(&[n_pad])
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
        Err(_) => {
            return Err(KernelError::InvalidConfig(
                "cast_f32_to_f16: dst Arc has live clones".into(),
            ))
        }
    };
    let dst_part = dst_tensor.partition([CAST_B]);
    // SAFETY: tensors are re-Arc'd from the launch return; accessed only
    // after subsequent stream ops.
    let (dst_out, _src) = unsafe {
        kernels::cutile_cast_f32_f16(dst_part, src.clone())
            .generics(vec![CAST_B.to_string()])
            .async_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
    };
    Ok(Arc::new(dst_out.unpartition()))
}

/// Cast the first `n` elements of an f16 device tensor into an f32 device
/// tensor (p24 f16 KV pool: rebuild the f32 host-mirror staging).  Same
/// contract as [`cast_f32_to_f16_dev`] with the dtypes swapped.
pub fn cast_f16_to_f32_dev(
    src: &Arc<Tensor<half::f16>>,
    dst: Arc<Tensor<f32>>,
    n: usize,
    stream: &Arc<Stream>,
) -> Result<Arc<Tensor<f32>>> {
    let n_pad = n.div_ceil(CAST_B) * CAST_B;
    if src.size() < n_pad {
        return Err(KernelError::InvalidConfig(format!(
            "cast_f16_to_f32: src holds {} elements, need {n_pad}",
            src.size()
        )));
    }
    let dst_tensor = match Arc::try_unwrap(dst) {
        Ok(t) if t.size() == n_pad => t,
        Ok(t) => t
            .reshape(&[n_pad])
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
        Err(_) => {
            return Err(KernelError::InvalidConfig(
                "cast_f16_to_f32: dst Arc has live clones".into(),
            ))
        }
    };
    let dst_part = dst_tensor.partition([CAST_B]);
    // SAFETY: see cast_f32_to_f16_dev.
    let (dst_out, _src) = unsafe {
        kernels::cutile_cast_f16_f32(dst_part, src.clone())
            .generics(vec![CAST_B.to_string()])
            .async_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
    };
    Ok(Arc::new(dst_out.unpartition()))
}

/// Cast the first `n` elements of an f32 device tensor into an e4m3
/// (u8) device tensor (e4m3 KV pool append path).  Same contract as
/// [`cast_f32_to_f16_dev`] with e4m3 storage; the kernel mirrors the
/// shared `tempura_kernels::e4m3::f32_to_e4m3_bits` bit-for-bit.
pub fn cast_f32_to_e4m3_dev(
    src: &Arc<Tensor<f32>>,
    dst: Arc<Tensor<u8>>,
    n: usize,
    stream: &Arc<Stream>,
) -> Result<Arc<Tensor<u8>>> {
    let n_pad = n.div_ceil(CAST_B) * CAST_B;
    if src.size() < n_pad {
        return Err(KernelError::InvalidConfig(format!(
            "cast_f32_to_e4m3: src holds {} elements, need {n_pad}",
            src.size()
        )));
    }
    let dst_tensor = match Arc::try_unwrap(dst) {
        Ok(t) if t.size() == n_pad => t,
        Ok(t) => t
            .reshape(&[n_pad])
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
        Err(_) => {
            return Err(KernelError::InvalidConfig(
                "cast_f32_to_e4m3: dst Arc has live clones".into(),
            ))
        }
    };
    let dst_part = dst_tensor.partition([CAST_B]);
    // SAFETY: tensors are re-Arc'd from the launch return; accessed only
    // after subsequent stream ops.
    let (dst_out, _src) = unsafe {
        kernels::cutile_cast_f32_e4m3(dst_part, src.clone())
            .generics(vec![CAST_B.to_string()])
            .async_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
    };
    Ok(Arc::new(dst_out.unpartition()))
}

/// Cast the first `n` elements of an e4m3 (u8) device tensor into an f32
/// device tensor (e4m3 KV pool: rebuild the f32 host-mirror staging).
/// Same contract as [`cast_f32_to_f16_dev`] with the dtypes swapped.
pub fn cast_e4m3_to_f32_dev(
    src: &Arc<Tensor<u8>>,
    dst: Arc<Tensor<f32>>,
    n: usize,
    stream: &Arc<Stream>,
) -> Result<Arc<Tensor<f32>>> {
    let n_pad = n.div_ceil(CAST_B) * CAST_B;
    if src.size() < n_pad {
        return Err(KernelError::InvalidConfig(format!(
            "cast_e4m3_to_f32: src holds {} elements, need {n_pad}",
            src.size()
        )));
    }
    let dst_tensor = match Arc::try_unwrap(dst) {
        Ok(t) if t.size() == n_pad => t,
        Ok(t) => t
            .reshape(&[n_pad])
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
        Err(_) => {
            return Err(KernelError::InvalidConfig(
                "cast_e4m3_to_f32: dst Arc has live clones".into(),
            ))
        }
    };
    let dst_part = dst_tensor.partition([CAST_B]);
    // SAFETY: see cast_f32_to_e4m3_dev.
    let (dst_out, _src) = unsafe {
        kernels::cutile_cast_e4m3_f32(dst_part, src.clone())
            .generics(vec![CAST_B.to_string()])
            .async_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
    };
    Ok(Arc::new(dst_out.unpartition()))
}

/// Gemma-4 SWA zero-pad (see `cutile_pad_blocks`): scatter the compact
/// [rows * nblocks * c] tensor into `dst` at [rows * nblocks * ratio * c].
/// `dst` is reclaimed via `Arc::try_unwrap` (same contract as the cast
/// helpers); its size must be exactly rows*nblocks*ratio*c. `c` must be a
/// power of two. Async on `stream`.
pub fn pad_blocks_dev(
    src: &Arc<Tensor<f32>>,
    dst: Arc<Tensor<f32>>,
    rows: usize,
    nblocks: usize,
    ratio: usize,
    c: usize,
    stream: &Arc<Stream>,
) -> Result<Arc<Tensor<f32>>> {
    let n_dst = rows * nblocks * ratio * c;
    let dst_tensor = match Arc::try_unwrap(dst) {
        Ok(t) if t.size() == n_dst => t,
        Ok(t) => t
            .reshape(&[n_dst])
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
        Err(_) => {
            return Err(KernelError::InvalidConfig(
                "pad_blocks_dev: dst Arc has live clones".into(),
            ))
        }
    };
    let dst_part = dst_tensor.partition([c]);
    // SAFETY: tensors are re-Arc'd from the launch return; accessed only
    // after subsequent stream ops.
    let launched = unsafe {
        kernels::cutile_pad_blocks(
            dst_part,
            src.clone(),
            nblocks as i32,
            ratio as i32,
        )
        .generics(vec![c.to_string()])
        .async_on(stream)
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
    };
    let dst_out = launched.0;
    Ok(Arc::new(dst_out.unpartition()))
}

/// Gemma-4 SWA compaction (see `cutile_gather_blocks`): the inverse of
/// [`pad_blocks_dev`] -- gather [rows * nblocks * c] back out of the padded
/// src. Same reclaim/async contract.
pub fn gather_blocks_dev(
    src: &Arc<Tensor<f32>>,
    dst: Arc<Tensor<f32>>,
    rows: usize,
    nblocks: usize,
    ratio: usize,
    c: usize,
    stream: &Arc<Stream>,
) -> Result<Arc<Tensor<f32>>> {
    let n_dst = rows * nblocks * c;
    let dst_tensor = match Arc::try_unwrap(dst) {
        Ok(t) if t.size() == n_dst => t,
        Ok(t) => t
            .reshape(&[n_dst])
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
        Err(_) => {
            return Err(KernelError::InvalidConfig(
                "gather_blocks_dev: dst Arc has live clones".into(),
            ))
        }
    };
    let dst_part = dst_tensor.partition([c]);
    // SAFETY: see pad_blocks_dev.
    let launched = unsafe {
        kernels::cutile_gather_blocks(
            dst_part,
            src.clone(),
            nblocks as i32,
            ratio as i32,
        )
        .generics(vec![c.to_string()])
        .async_on(stream)
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
    };
    let dst_out = launched.0;
    Ok(Arc::new(dst_out.unpartition()))
}

/// Column-block gather (see `cutile_gather_cols`): contiguous [rows * c]
/// slice at block offset `offset_blocks` of the [rows * blocks_per_row * c]
/// tensor. Same reclaim/async contract as [`pad_blocks_dev`].
pub fn gather_cols_dev(
    src: &Arc<Tensor<f32>>,
    dst: Arc<Tensor<f32>>,
    rows: usize,
    blocks_per_row: usize,
    offset_blocks: usize,
    c: usize,
    stream: &Arc<Stream>,
) -> Result<Arc<Tensor<f32>>> {
    let n_dst = rows * c;
    let dst_tensor = match Arc::try_unwrap(dst) {
        Ok(t) if t.size() == n_dst => t,
        Ok(t) => t
            .reshape(&[n_dst])
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
        Err(_) => {
            return Err(KernelError::InvalidConfig(
                "gather_cols_dev: dst Arc has live clones".into(),
            ))
        }
    };
    let dst_part = dst_tensor.partition([c]);
    // SAFETY: see pad_blocks_dev.
    let launched = unsafe {
        kernels::cutile_gather_cols(
            dst_part,
            src.clone(),
            blocks_per_row as i32,
            offset_blocks as i32,
        )
        .generics(vec![c.to_string()])
        .async_on(stream)
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
    };
    let dst_out = launched.0;
    Ok(Arc::new(dst_out.unpartition()))
}

/// Element-wise scale of the first `n` elements (Gemma-4
/// layer_output_scale). Same reclaim/async contract as the cast helpers;
/// `dst` is resized to exactly n.
pub fn scale_dev(
    src: &Arc<Tensor<f32>>,
    dst: Arc<Tensor<f32>>,
    n: usize,
    s: f32,
    stream: &Arc<Stream>,
) -> Result<Arc<Tensor<f32>>> {
    let n_pad = n.div_ceil(CAST_B) * CAST_B;
    if src.size() < n_pad {
        return Err(KernelError::InvalidConfig(format!(
            "scale_dev: src holds {} elements, need {n_pad}",
            src.size()
        )));
    }
    let dst_tensor = match Arc::try_unwrap(dst) {
        Ok(t) if t.size() == n_pad => t,
        Ok(t) => t
            .reshape(&[n])
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
        Err(_) => {
            return Err(KernelError::InvalidConfig(
                "scale_dev: dst Arc has live clones".into(),
            ))
        }
    };
    let dst_part = dst_tensor.partition([CAST_B]);
    // SAFETY: see pad_blocks_dev.
    let launched = unsafe {
        kernels::cutile_scale(dst_part, src.clone(), s)
            .generics(vec![CAST_B.to_string()])
            .async_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
    };
    let dst_out = launched.0;
    Ok(Arc::new(dst_out.unpartition()))
}

/// Strided block gather (see `cutile_gather_off`): dst [rows * chunks * c]
/// = the C-aligned (src_off, width chunks*c) slice of the [rows *
/// src_stride * c] tensor.  Same reclaim/async contract as
/// [`pad_blocks_dev`].
pub fn gather_off_dev(
    src: &Arc<Tensor<f32>>,
    dst: Arc<Tensor<f32>>,
    rows: usize,
    src_stride: usize,
    src_off: usize,
    width: usize,
    c: usize,
    stream: &Arc<Stream>,
) -> Result<Arc<Tensor<f32>>> {
    let chunks = width / c;
    if width % c != 0 || src_off % c != 0 || src_stride % c != 0 {
        return Err(KernelError::InvalidConfig(format!(
            "gather_off_dev: width {width}, off {src_off}, stride {src_stride} \
             must all be multiples of C={c}"
        )));
    }
    let n_dst = rows * width;
    let dst_tensor = match Arc::try_unwrap(dst) {
        Ok(t) if t.size() == n_dst => t,
        Ok(t) => t
            .reshape(&[n_dst])
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
        Err(_) => {
            return Err(KernelError::InvalidConfig(
                "gather_off_dev: dst Arc has live clones".into(),
            ))
        }
    };
    let src = src
        .clone()
        .reshape(&[src.size()])
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
    let dst_part = dst_tensor.partition([c]);
    // SAFETY: see pad_blocks_dev.
    let launched = unsafe {
        kernels::cutile_gather_off(
            dst_part,
            src.clone(),
            (src_stride / c) as i32,
            (src_off / c) as i32,
            chunks as i32,
        )
        .generics(vec![c.to_string()])
        .async_on(stream)
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
    };
    let dst_out = launched.0;
    Ok(Arc::new(dst_out.unpartition()))
}

/// Strided block scatter (see `cutile_scatter_off`): writes src [rows *
/// chunks * c] into the C-aligned (dst_off, width chunks*c) block of the
/// [rows * dst_stride * c] tensor; the rest of dst is PRESERVED (launch
/// covers the full destination).  Same reclaim/async contract.
pub fn scatter_off_dev(
    src: &Arc<Tensor<f32>>,
    dst: Arc<Tensor<f32>>,
    rows: usize,
    dst_stride: usize,
    dst_off: usize,
    width: usize,
    c: usize,
    stream: &Arc<Stream>,
) -> Result<Arc<Tensor<f32>>> {
    let chunks = width / c;
    if width % c != 0 || dst_off % c != 0 || dst_stride % c != 0 {
        return Err(KernelError::InvalidConfig(format!(
            "scatter_off_dev: width {width}, off {dst_off}, stride {dst_stride} \
             must all be multiples of C={c}"
        )));
    }
    let n_dst = rows * dst_stride;
    let dst_tensor = match Arc::try_unwrap(dst) {
        Ok(t) if t.size() == n_dst => t,
        Ok(t) => t
            .reshape(&[n_dst])
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
        Err(_) => {
            return Err(KernelError::InvalidConfig(
                "scatter_off_dev: dst Arc has live clones".into(),
            ))
        }
    };
    let src = src
        .clone()
        .reshape(&[src.size()])
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
    let dst_part = dst_tensor.partition([c]);
    // SAFETY: see pad_blocks_dev.
    let launched = unsafe {
        kernels::cutile_scatter_off(
            dst_part,
            src.clone(),
            (dst_stride / c) as i32,
            (dst_off / c) as i32,
            chunks as i32,
            rows as i32,
        )
        .generics(vec![c.to_string()])
        .async_on(stream)
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
    };
    let dst_out = launched.0;
    Ok(Arc::new(dst_out.unpartition()))
}

/// Norm-mode (adjacent-pair) RoPE (see `cutile_rope_norm`): rotates the
/// flat [num_sh * rope_dim] tensor in place into `dst` (reclaimed, same
/// contract as `gather_off_dev`).  `cos_table`/`sin_table` are
/// [seq * (rope_dim/2)] -- row t holds the rotation for positions[t]
/// (the engine builds them with `MlaRope::cos_sin`, cached per positions
/// slice so ONE upload serves every layer of a forward).
pub fn rope_norm_dev(
    x: &Arc<Tensor<f32>>,
    dst: Arc<Tensor<f32>>,
    cos_table: &Arc<Tensor<f32>>,
    sin_table: &Arc<Tensor<f32>>,
    num_sh: usize,
    rope_dim: usize,
    heads: usize,
    stream: &Arc<Stream>,
) -> Result<Arc<Tensor<f32>>> {
    let half = rope_dim / 2;
    if rope_dim % 2 != 0 {
        return Err(KernelError::InvalidConfig(format!(
            "rope_norm_dev: rope_dim {rope_dim} must be even"
        )));
    }
    let n = num_sh * rope_dim;
    if cos_table.size() != num_sh / heads * half || sin_table.size() != num_sh / heads * half {
        return Err(KernelError::InvalidConfig(format!(
            "rope_norm_dev: table size {} != seq*half {}",
            cos_table.size(),
            num_sh / heads * half
        )));
    }
    let dst_tensor = match Arc::try_unwrap(dst) {
        Ok(t) if t.size() == n => t,
        Ok(t) => t
            .reshape(&[n])
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
        Err(_) => {
            return Err(KernelError::InvalidConfig(
                "rope_norm_dev: dst Arc has live clones".into(),
            ))
        }
    };
    let x = x
        .clone()
        .reshape(&[x.size()])
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
    let dst_part = dst_tensor.partition([2]);
    // SAFETY: see pad_blocks_dev.
    let launched = unsafe {
        kernels::cutile_rope_norm(
            dst_part,
            x,
            cos_table.as_ref(),
            sin_table.as_ref(),
            heads as i32,
            half as i32,
        )
        .async_on(stream)
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
    };
    let dst_out = launched.0;
    Ok(Arc::new(dst_out.unpartition()))
}

/// Indexed row gather (see `cutile_gather_rows`): dst [rows * width] rows
/// gathered by `idx` [rows] out of the [n_tokens * width] src.
pub fn gather_rows_dev(
    src: &Arc<Tensor<f32>>,
    dst: Arc<Tensor<f32>>,
    idx: &Arc<Tensor<i32>>,
    rows: usize,
    width: usize,
    c: usize,
    stream: &Arc<Stream>,
) -> Result<Arc<Tensor<f32>>> {
    if width % c != 0 {
        return Err(KernelError::InvalidConfig(format!(
            "gather_rows_dev: width {width} must be a multiple of C={c}"
        )));
    }
    let n_dst = rows * width;
    // dst must be EXACTLY n_dst (cutile infers the launch grid from the
    // output partition); the caller reallocs on row-count changes.
    let dst_tensor = match Arc::try_unwrap(dst) {
        Ok(t) if t.size() == n_dst => t,
        Ok(t) => {
            return Err(KernelError::InvalidConfig(format!(
                "gather_rows_dev: dst holds {} elements, need {n_dst}",
                t.size()
            )))
        }
        Err(_) => {
            return Err(KernelError::InvalidConfig(
                "gather_rows_dev: dst Arc has live clones".into(),
            ))
        }
    };
    let src = src
        .clone()
        .reshape(&[src.size()])
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
    let dst_part = dst_tensor.partition([c]);
    // SAFETY: see pad_blocks_dev.
    let launched = unsafe {
        kernels::cutile_gather_rows(
            dst_part,
            src.clone(),
            idx.clone(),
            (width / c) as i32,
        )
        .generics(vec![c.to_string()])
        .async_on(stream)
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
    };
    let dst_out = launched.0;
    Ok(Arc::new(dst_out.unpartition()))
}

/// MoE scatter-accumulate (see `cutile_moe_accum`): dst [n_tokens * width]
/// = acc + w * src[inv_idx] (tokens with inv_idx < 0 pass through acc).
pub fn moe_accum_dev(
    acc: &Arc<Tensor<f32>>,
    src: &Arc<Tensor<f32>>,
    dst: Arc<Tensor<f32>>,
    inv_idx: &Arc<Tensor<i32>>,
    w: &Arc<Tensor<f32>>,
    n_tokens: usize,
    width: usize,
    c: usize,
    stream: &Arc<Stream>,
) -> Result<Arc<Tensor<f32>>> {
    if width % c != 0 {
        return Err(KernelError::InvalidConfig(format!(
            "moe_accum_dev: width {width} must be a multiple of C={c}"
        )));
    }
    let n_dst = n_tokens * width;
    let dst_tensor = match Arc::try_unwrap(dst) {
        Ok(t) if t.size() == n_dst => t,
        Ok(t) => {
            return Err(KernelError::InvalidConfig(format!(
                "moe_accum_dev: dst holds {} elements, need {n_dst}",
                t.size()
            )))
        }
        Err(_) => {
            return Err(KernelError::InvalidConfig(
                "moe_accum_dev: dst Arc has live clones".into(),
            ))
        }
    };
    let src = src
        .clone()
        .reshape(&[src.size()])
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
    let acc = acc
        .clone()
        .reshape(&[acc.size()])
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
    let dst_part = dst_tensor.partition([c]);
    // SAFETY: see pad_blocks_dev.
    let launched = unsafe {
        kernels::cutile_moe_accum(
            dst_part,
            acc.clone(),
            src.clone(),
            inv_idx.clone(),
            w.clone(),
            (width / c) as i32,
        )
        .generics(vec![c.to_string()])
        .async_on(stream)
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
    };
    let dst_out = launched.0;
    Ok(Arc::new(dst_out.unpartition()))
}

/// Indexed row gather at a global offset (see `cutile_gather_rows_off`):
/// dst [rows * width] rows gathered from `idx_all[start..start+rows]` out
/// of the [n_tokens * width] src.  Same reclaim contract as
/// [`gather_rows_dev`].
pub fn gather_rows_off_dev(
    src: &Arc<Tensor<f32>>,
    dst: Arc<Tensor<f32>>,
    idx_all: &Arc<Tensor<i32>>,
    start: usize,
    rows: usize,
    width: usize,
    c: usize,
    stream: &Arc<Stream>,
) -> Result<Arc<Tensor<f32>>> {
    if width % c != 0 {
        return Err(KernelError::InvalidConfig(format!(
            "gather_rows_off_dev: width {width} must be a multiple of C={c}"
        )));
    }
    if start + rows > idx_all.size() {
        return Err(KernelError::InvalidConfig(format!(
            "gather_rows_off_dev: start {start} + rows {rows} exceeds idx_all {}",
            idx_all.size()
        )));
    }
    let n_dst = rows * width;
    let dst_tensor = match Arc::try_unwrap(dst) {
        Ok(t) if t.size() == n_dst => t,
        Ok(t) => t
            .reshape(&[n_dst])
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
        Err(_) => {
            return Err(KernelError::InvalidConfig(
                "gather_rows_off_dev: dst Arc has live clones".into(),
            ))
        }
    };
    let src = src
        .clone()
        .reshape(&[src.size()])
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
    let dst_part = dst_tensor.partition([c]);
    // SAFETY: see pad_blocks_dev.
    let launched = unsafe {
        kernels::cutile_gather_rows_off(
            dst_part,
            src,
            idx_all.clone(),
            start as i32,
            (width / c) as i32,
        )
        .generics(vec![c.to_string()])
        .async_on(stream)
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
    };
    let dst_out = launched.0;
    Ok(Arc::new(dst_out.unpartition()))
}

/// MoE scatter-accumulate from the selection metadata (see
/// `cutile_moe_accum_sel`): dst [n_tokens * width] = acc + w*src[row]
/// for the tokens whose top-k list contains `expert`, passthrough
/// otherwise.  Same reclaim contract as [`moe_accum_dev`].
pub fn moe_accum_sel_dev(
    acc: &Arc<Tensor<f32>>,
    src: &Arc<Tensor<f32>>,
    dst: Arc<Tensor<f32>>,
    sel_expert: &Arc<Tensor<i32>>,
    sel_weight: &Arc<Tensor<f32>>,
    sel_row: &Arc<Tensor<i32>>,
    expert: usize,
    n_used: usize,
    n_tokens: usize,
    width: usize,
    c: usize,
    stream: &Arc<Stream>,
) -> Result<Arc<Tensor<f32>>> {
    if width % c != 0 {
        return Err(KernelError::InvalidConfig(format!(
            "moe_accum_sel_dev: width {width} must be a multiple of C={c}"
        )));
    }
    let n_dst = n_tokens * width;
    let dst_tensor = match Arc::try_unwrap(dst) {
        Ok(t) if t.size() == n_dst => t,
        Ok(t) => {
            return Err(KernelError::InvalidConfig(format!(
                "moe_accum_sel_dev: dst holds {} elements, need {n_dst}",
                t.size()
            )))
        }
        Err(_) => {
            return Err(KernelError::InvalidConfig(
                "moe_accum_sel_dev: dst Arc has live clones".into(),
            ))
        }
    };
    let src = src
        .clone()
        .reshape(&[src.size()])
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
    let acc = acc
        .clone()
        .reshape(&[acc.size()])
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
    let dst_part = dst_tensor.partition([c]);
    // SAFETY: see pad_blocks_dev.
    let launched = unsafe {
        kernels::cutile_moe_accum_sel(
            dst_part,
            acc,
            src,
            sel_expert.clone(),
            sel_weight.clone(),
            sel_row.clone(),
            expert as i32,
            n_used as i32,
            (width / c) as i32,
        )
        .generics(vec![c.to_string()])
        .async_on(stream)
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
    };
    let dst_out = launched.0;
    Ok(Arc::new(dst_out.unpartition()))
}

/// Slot-major MoE combine (see [`kernels::cutile_moe_weighted_rows`]):
/// dst = acc + sum_k sel_weight[k] * src[k, :] over the [n_slots, width]
/// grouped down-projection output, fixed ascending k order. `dst` follows
/// the reclaim contract (exactly width elements).
#[allow(clippy::too_many_arguments)]
pub fn moe_weighted_rows_dev(
    acc: &Arc<Tensor<f32>>,
    src: &Arc<Tensor<f32>>,
    sel_weight: &Arc<Tensor<f32>>,
    dst: Arc<Tensor<f32>>,
    n_slots: usize,
    width: usize,
    c: usize,
    stream: &Arc<Stream>,
) -> Result<Arc<Tensor<f32>>> {
    if width % c != 0 {
        return Err(KernelError::InvalidConfig(format!(
            "moe_weighted_rows_dev: width {width} must be a multiple of C={c}"
        )));
    }
    if src.size() < n_slots * width {
        return Err(KernelError::InvalidConfig(format!(
            "moe_weighted_rows_dev: src holds {} elements, need {}",
            src.size(),
            n_slots * width
        )));
    }
    if sel_weight.size() < n_slots {
        return Err(KernelError::InvalidConfig(format!(
            "moe_weighted_rows_dev: sel_weight holds {} entries, need {n_slots}",
            sel_weight.size()
        )));
    }
    let n_dst = width;
    let dst_tensor = match Arc::try_unwrap(dst) {
        Ok(t) if t.size() == n_dst => t,
        Ok(t) => {
            return Err(KernelError::InvalidConfig(format!(
                "moe_weighted_rows_dev: dst holds {} elements, need {n_dst}",
                t.size()
            )))
        }
        Err(_) => {
            return Err(KernelError::InvalidConfig(
                "moe_weighted_rows_dev: dst Arc has live clones".into(),
            ))
        }
    };
    let src = src
        .clone()
        .reshape(&[src.size()])
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
    let acc = acc
        .clone()
        .reshape(&[acc.size()])
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
    let dst_part = dst_tensor.partition([c]);
    // SAFETY: see pad_blocks_dev.
    let launched = unsafe {
        kernels::cutile_moe_weighted_rows(
            dst_part,
            acc,
            src,
            sel_weight.clone(),
            n_slots as i32,
            (width / c) as i32,
        )
        .generics(vec![c.to_string()])
        .async_on(stream)
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
    };
    let dst_out = launched.0;
    Ok(Arc::new(dst_out.unpartition()))
}

/// Device-side MoE routing launch (see [`kernels::cutile_moe_route`]):
/// computes sel_expert[n_used] / sel_weight[n_used] from the on-device
/// router logits [n_experts] + bias [n_experts] (pass zeros when the
/// model has no e_score_correction_bias). `n_experts` must be a power
/// of two (the tile width). All four output/scratch tensors are
/// CALLER-MANAGED persistent buffers (score/mask are written every call
/// and read back by the same program; sel tensors are read downstream on
/// the same stream) -- no alloc, no sync.
#[allow(clippy::too_many_arguments)]
pub fn moe_route_dev(
    logits: &Arc<Tensor<f32>>,
    bias: &Arc<Tensor<f32>>,
    sel_expert: &Arc<Tensor<i32>>,
    sel_weight: &Arc<Tensor<f32>>,
    score_buf: &Arc<Tensor<f32>>,
    mask_buf: &Arc<Tensor<f32>>,
    n_experts: usize,
    n_used: usize,
    sigmoid_gating: bool,
    weights_norm: bool,
    routed_scale: f32,
    stream: &Arc<Stream>,
) -> Result<()> {
    if !n_experts.is_power_of_two() {
        return Err(KernelError::InvalidConfig(format!(
            "moe_route_dev: n_experts {n_experts} must be a power of two (tile width)"
        )));
    }
    if n_used == 0 || n_used > 16 {
        return Err(KernelError::InvalidConfig(format!(
            "moe_route_dev: n_used must be in 1..=16; got {n_used}"
        )));
    }
    if logits.size() < n_experts || bias.size() < n_experts {
        return Err(KernelError::InvalidConfig(format!(
            "moe_route_dev: logits {} / bias {} < n_experts {n_experts}",
            logits.size(),
            bias.size()
        )));
    }
    if sel_expert.size() < n_used || sel_weight.size() < n_used {
        return Err(KernelError::InvalidConfig(format!(
            "moe_route_dev: sel tensors hold {}/{}, need {n_used}",
            sel_expert.size(),
            sel_weight.size()
        )));
    }
    if score_buf.size() < n_experts || mask_buf.size() < n_experts {
        return Err(KernelError::InvalidConfig(format!(
            "moe_route_dev: scratch {}/{} < n_experts {n_experts}",
            score_buf.size(),
            mask_buf.size()
        )));
    }
    let logits = logits
        .clone()
        .reshape(&[n_experts])
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
    let bias = bias
        .clone()
        .reshape(&[n_experts])
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
    let sel_expert = sel_expert
        .clone()
        .reshape(&[n_used])
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
    let sel_weight = sel_weight
        .clone()
        .reshape(&[n_used])
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
    let score_buf = score_buf
        .clone()
        .reshape(&[n_experts])
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
    let mask_buf = mask_buf
        .clone()
        .reshape(&[n_experts])
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
    // The sel/scratch tensors are persistent cells -- partition takes the
    // tensor by value, so partition cheap alias views.
    // SAFETY: read/alias views of buffers kept alive by the caller's Arcs.
    let se_view: Tensor<i32> = unsafe {
        Tensor::<i32>::borrow_raw_parts(
            sel_expert.device_pointer().cu_deviceptr(),
            sel_expert.context().clone(),
            vec![n_used as i32],
            vec![1],
        )
    };
    let sw_view: Tensor<f32> = unsafe {
        Tensor::<f32>::borrow_raw_parts(
            sel_weight.device_pointer().cu_deviceptr(),
            sel_weight.context().clone(),
            vec![n_used as i32],
            vec![1],
        )
    };
    let score_view: Tensor<f32> = unsafe {
        Tensor::<f32>::borrow_raw_parts(
            score_buf.device_pointer().cu_deviceptr(),
            score_buf.context().clone(),
            vec![n_experts as i32],
            vec![1],
        )
    };
    let mask_view: Tensor<f32> = unsafe {
        Tensor::<f32>::borrow_raw_parts(
            mask_buf.device_pointer().cu_deviceptr(),
            mask_buf.context().clone(),
            vec![n_experts as i32],
            vec![1],
        )
    };
    let se_part = se_view.partition([1]);
    let sw_part = sw_view.partition([1]);
    let score_part = score_view.partition([1]);
    let mask_part = mask_view.partition([1]);
    // SAFETY: see moe_weighted_rows_dev.
    unsafe {
        kernels::cutile_moe_route(
            se_part,
            sw_part,
            score_part,
            mask_part,
            logits,
            bias,
            n_used as i32,
            sigmoid_gating as i32,
            weights_norm as i32,
            routed_scale,
        )
        .generics(vec![n_experts.to_string()])
        .async_on(stream)
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
    }
    Ok(())
}

/// GPU-accelerated elementwise operations using NVIDIA cuTile Rust (`cutile-rs`).
///
/// Covers: vector add, SiLU-gated projection, and Q8 round-trip quantisation.
/// Column-slice extraction is performed on the host for architectural reasons
/// (the operation requires non-uniform column strides that do not map to
/// uniform cutile tile partitions).
pub struct CutileElementwise {
    device: Arc<Device>,
    stream: Arc<Stream>,
}

unsafe impl Send for CutileElementwise {}
unsafe impl Sync for CutileElementwise {}

impl CutileElementwise {
    /// Initialise with the default CUDA device (ordinal 0).
    pub fn new() -> Result<Self> {
        Self::with_device(0)
    }

    /// Initialise with a specific CUDA device ordinal.
    pub fn with_device(ordinal: usize) -> Result<Self> {
        let device = Arc::new(Device::new(ordinal).map_err(|e| KernelError::InvalidConfig(e.to_string()))?);
        let stream = device
            .primary_context()
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .new_stream()
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
        Ok(Self { device, stream })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn stream(&self) -> &Arc<Stream> {
        &self.stream
    }

    /// Element-wise addition: `output[i] = a[i] + b[i]`.
    pub fn vector_add(&self, a: &[f32], b: &[f32], output: &mut [f32]) -> Result<()> {
        let n = a.len();
        if b.len() != n || output.len() != n {
            return Err(KernelError::DimensionMismatch {
                expected: n,
                got: b.len(),
            });
        }
        let n_pad = n.div_ceil(B) * B;
        let (a_vec, b_vec) = pad_pair(a, b, n, n_pad);
        let stream = &self.stream;

        let out_t = api::zeros::<f32>(&[n_pad])
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .partition([B]);

        let a_t: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&a_vec)
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .into();

        let b_t: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&b_vec)
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .into();

        let (out_t, _a, _b) = kernels::cutile_vector_add(out_t, a_t, b_t)
            .generics(vec![B.to_string()])
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;

        let host: Vec<f32> = out_t
            .unpartition()
            .to_host_vec()
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;

        output.copy_from_slice(&host[..n]);
        Ok(())
    }

    /// SiLU-gated projection: `output[i] = SiLU(gate[i]) * up[i]`.
    pub fn silu_mul(&self, gate: &[f32], up: &[f32], output: &mut [f32]) -> Result<()> {
        let n = gate.len();
        if up.len() != n || output.len() != n {
            return Err(KernelError::DimensionMismatch {
                expected: n,
                got: up.len(),
            });
        }
        let n_pad = n.div_ceil(B) * B;
        let (gate_vec, up_vec) = pad_pair(gate, up, n, n_pad);
        let stream = &self.stream;

        let out_t = api::zeros::<f32>(&[n_pad])
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .partition([B]);

        let gate_t: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&gate_vec)
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .into();

        let up_t: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&up_vec)
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .into();

        let (out_t, _g, _u) = kernels::cutile_silu_mul(out_t, gate_t, up_t)
            .generics(vec![B.to_string()])
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;

        let host: Vec<f32> = out_t
            .unpartition()
            .to_host_vec()
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;

        output.copy_from_slice(&host[..n]);
        Ok(())
    }

    /// SiLU-gated projection operating entirely on device tensors.
    ///
    /// `gate` and `up` must already reside on the GPU (`seq_len x inter` elements
    /// each, flat 1-D).  The result is computed on the GPU and returned as a
    /// device tensor of `seq_len x inter` elements -- no host round-trip for the
    /// gate or up inputs.
    ///
    /// When `inter` is already a multiple of `B` (true for all standard models,
    /// e.g. 11008 = 344 x 32) the inputs are used directly; otherwise a small
    /// host-side zero-padding pass is inserted.
    ///
    /// PCIe transfers: 0 D->H + 0 H->D for the standard (B-aligned) path.
    /// Compare to the CPU path: 2 D->H (gate + up) + 1 H->D (silu result) = 3 transfers.
    pub fn silu_mul_device(
        &self,
        gate: &Arc<Tensor<f32>>,
        up: &Arc<Tensor<f32>>,
        seq_len: usize,
        inter: usize,
        stream: &Arc<Stream>,
    ) -> Result<Arc<Tensor<f32>>> {
        let n = seq_len * inter;
        let n_pad = n.div_ceil(SILU_B) * SILU_B;
        // Launch on the CALLER's stream: this struct owns a private stream,
        // and running the kernel there races with the producers of gate/up and
        // the consumers of the output, which all run on the caller's stream
        // with no cross-stream events (found via bench-batch fresh-cache
        // replay: allocation-history-dependent logits).

        let out_t = api::zeros::<f32>(&[n_pad])
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .partition([SILU_B]);

        let (gate_t, up_t): (Arc<Tensor<f32>>, Arc<Tensor<f32>>) = if n_pad == n {
            // Already B-aligned: pass device tensors directly -- 0 PCIe transfers.
            (gate.clone(), up.clone())
        } else {
            // Rare: inter not a multiple of B.  Download, pad, upload.
            // The inputs may be SLOT-POOLED GEMM outputs LARGER than
            // seq_len*inter (the prefill batch reuses a buffer when one of
            // >= m*n already exists at the slot -- models whose per-call n
            // varies, e.g. the MLA MoE experts): download only the first n
            // elements (the kernel reads exactly that prefix).
            let gate_full = gate
                .to_host_vec()
                .sync_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
            let up_full = up
                .to_host_vec()
                .sync_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
            if gate_full.len() < n || up_full.len() < n {
                return Err(KernelError::DimensionMismatch {
                    expected: n,
                    got: gate_full.len().min(up_full.len()),
                });
            }
            let (gv, uv) = pad_pair(&gate_full[..n], &up_full[..n], n, n_pad);
            let gt = api::copy_host_vec_to_device(&gv)
                .sync_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                .into();
            let ut = api::copy_host_vec_to_device(&uv)
                .sync_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                .into();
            (gt, ut)
        };

        // SAFETY: kernel is queued async; GPU-side consumers on the same stream
        // execute after this kernel completes.  Caller syncs before CPU read.
        let (out_t, _g, _u) = unsafe {
            kernels::cutile_silu_mul(out_t, gate_t, up_t)
                .generics(vec![SILU_B.to_string()])
                .async_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
        };

        Ok(Arc::new(out_t.unpartition()))
    }

    /// Split the fused Q+sigmoid-gate projection (qwen35 attention):
    /// `fused` is [m, heads, 2*head_dim] with per-head [q | gate]; returns
    /// compact (q, gate) each [m, heads*head_dim]. head_dim must be a power
    /// of two (the [head_dim] partition). Pooled via the caller's scratches
    /// (the silu take/try_unwrap discipline).
    pub fn qgate_split_device_scratch(
        &self,
        fused: &Arc<Tensor<f32>>,
        q_bias: &Arc<Tensor<f32>>,
        m: usize,
        heads: usize,
        head_dim: usize,
        q_scratch: &mut Option<Arc<Tensor<f32>>>,
        g_scratch: &mut Option<Arc<Tensor<f32>>>,
        stream: &Arc<Stream>,
    ) -> Result<(Arc<Tensor<f32>>, Arc<Tensor<f32>>)> {
        if !head_dim.is_power_of_two() {
            return Err(KernelError::InvalidConfig(format!(
                "qgate_split: head_dim {head_dim} must be a power of two"
            )));
        }
        if q_bias.size() != heads * head_dim {
            return Err(KernelError::DimensionMismatch {
                expected: heads * head_dim,
                got: q_bias.size(),
            });
        }
        let n = m * heads * head_dim;
        let fused: Arc<Tensor<f32>> = fused
            .reshape(&[fused.size()])
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .into();
        let take = |scratch: &mut Option<Arc<Tensor<f32>>>| -> Tensor<f32> {
            match scratch.take().and_then(|arc| Arc::try_unwrap(arc).ok()) {
                Some(t) if t.size() == n => t,
                _ => api::zeros::<f32>(&[n])
                    .sync_on(stream)
                    .expect("qgate_split: alloc failed"),
            }
        };
        let q_tensor = take(q_scratch);
        let g_tensor = take(g_scratch);
        let (q_p, g_p, _, _) = unsafe {
            kernels::cutile_qgate_split(
                q_tensor.partition([head_dim]),
                g_tensor.partition([head_dim]),
                fused.clone(),
                q_bias.clone(),
            )
            .generics(vec![head_dim.to_string(), heads.to_string()])
            .async_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
        };
        let q = Arc::new(q_p.unpartition());
        let g = Arc::new(g_p.unpartition());
        *q_scratch = Some(q.clone());
        *g_scratch = Some(g.clone());
        Ok((q, g))
    }

    /// Sigmoid-gated multiply (qwen35 attention output gating):
    /// out[i] = sigmoid(gate[i]) * x[i], exact-size [n] inputs, pooled out.
    pub fn sigmoid_mul_device_scratch(
        &self,
        gate: &Arc<Tensor<f32>>,
        x: &Arc<Tensor<f32>>,
        n: usize,
        scratch: &mut Option<Arc<Tensor<f32>>>,
        stream: &Arc<Stream>,
    ) -> Result<Arc<Tensor<f32>>> {
        if gate.size() != n || x.size() != n {
            return Err(KernelError::DimensionMismatch {
                expected: n,
                got: gate.size().min(x.size()),
            });
        }
        // The attention output arrives rank-2 [m, q_dim]; the kernel takes
        // rank-1 (the gdn flat() pattern).
        let gate: Arc<Tensor<f32>> = gate
            .reshape(&[n])
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .into();
        let x: Arc<Tensor<f32>> = x
            .reshape(&[n])
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .into();
        let out_tensor = match scratch.take().and_then(|arc| Arc::try_unwrap(arc).ok()) {
            Some(t) if t.size() == n => t,
            _ => api::zeros::<f32>(&[n])
                .sync_on(stream)
                .expect("sigmoid_mul: alloc failed"),
        };
        let (out_p, _, _) = unsafe {
            kernels::cutile_sigmoid_mul(out_tensor.partition([SILU_B]), gate.clone(), x.clone())
                .generics(vec![SILU_B.to_string()])
                .async_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
        };
        let out = Arc::new(out_p.unpartition());
        *scratch = Some(out.clone());
        Ok(out)
    }

    /// SiLU-gated multiply reusing a pre-allocated output buffer.
    ///
    /// Identical to `silu_mul_device` but avoids the `api::zeros.sync_on` allocation
    /// (a full stream synchronize + cudaMallocAsync) by reclaiming the previous call's
    /// buffer via `Arc::try_unwrap`.  Falls back to a fresh allocation on a pool miss.
    ///
    /// Caller must synchronise the stream before any CPU read of the output.
    pub fn silu_mul_device_scratch(
        &self,
        gate: &Arc<Tensor<f32>>,
        up: &Arc<Tensor<f32>>,
        seq_len: usize,
        inter: usize,
        scratch: &mut Option<Arc<Tensor<f32>>>,
        stream: &Arc<Stream>,
    ) -> Result<Arc<Tensor<f32>>> {
        let n = seq_len * inter;
        let n_pad = n.div_ceil(SILU_B) * SILU_B;
        let n_pad = n.div_ceil(SILU_B) * SILU_B;
        // Launch on the CALLER's stream (see silu_mul_device): this struct's
        // private stream has no events tying it to the surrounding ops.

        let out_tensor = match scratch.take() {
            Some(arc) => match Arc::try_unwrap(arc) {
                Ok(tensor) => {
                    if tensor.size() == n_pad {
                        tensor
                            .reshape(&[n_pad])
                            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                    } else {
                        // Pre-allocated for a different seq_len; discard and re-allocate.
                        if std::env::var("TEMPURA_DEBUG_GELU").is_ok() {
                            eprintln!(
                                "[gelu] scratch size mismatch: {} != n_pad {n_pad}",
                                tensor.size()
                            );
                        }
                        api::zeros::<f32>(&[n_pad])
                            .sync_on(stream)
                            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                    }
                }
                Err(arc_back) => {
                    if std::env::var("TEMPURA_DEBUG_GELU").is_ok() {
                        eprintln!("[gelu] scratch not uniquely owned");
                    }
                    *scratch = Some(arc_back);
                    api::zeros::<f32>(&[n_pad])
                        .sync_on(stream)
                        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                }
            },
            None => {
                if std::env::var("TEMPURA_DEBUG_GELU").is_ok() {
                    eprintln!("[gelu] scratch EMPTY (n_pad {n_pad})");
                }
                api::zeros::<f32>(&[n_pad])
                    .sync_on(stream)
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            }
        };
        let out_t = out_tensor.partition([SILU_B]);

        let (gate_t, up_t): (Arc<Tensor<f32>>, Arc<Tensor<f32>>) = if n_pad == n {
            (gate.clone(), up.clone())
        } else {
            // The inputs may be SLOT-POOLED GEMM outputs LARGER than
            // seq_len*inter (the prefill batch reuses a buffer when one of
            // >= m*n already exists at the slot -- models whose per-call n
            // varies, e.g. the MLA MoE experts): download only the first n
            // elements (the kernel reads exactly that prefix).
            let gate_full = gate
                .to_host_vec()
                .sync_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
            let up_full = up
                .to_host_vec()
                .sync_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
            if gate_full.len() < n || up_full.len() < n {
                return Err(KernelError::DimensionMismatch {
                    expected: n,
                    got: gate_full.len().min(up_full.len()),
                });
            }
            let (gv, uv) = pad_pair(&gate_full[..n], &up_full[..n], n, n_pad);
            let gt = api::copy_host_vec_to_device(&gv)
                .sync_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                .into();
            let ut = api::copy_host_vec_to_device(&uv)
                .sync_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                .into();
            (gt, ut)
        };

        // SAFETY: kernel queued async; GPU stream ordering ensures correct execution.
        // Caller syncs before CPU read.
        let (out_t, _g, _u) = unsafe {
            kernels::cutile_silu_mul(out_t, gate_t, up_t)
                .generics(vec![SILU_B.to_string()])
                .async_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
        };

        let result = Arc::new(out_t.unpartition());
        *scratch = Some(result.clone());
        Ok(result)
    }

    /// GELU-gated multiply (Gemma GeGLU) reusing a pre-allocated output
    /// buffer -- identical buffer lifecycle to `silu_mul_device_scratch`,
    /// with the SiLU swapped for tanh-approximation GELU.
    pub fn gelu_mul_device_scratch(
        &self,
        gate: &Arc<Tensor<f32>>,
        up: &Arc<Tensor<f32>>,
        seq_len: usize,
        inter: usize,
        scratch: &mut Option<Arc<Tensor<f32>>>,
        stream: &Arc<Stream>,
    ) -> Result<Arc<Tensor<f32>>> {
        let n = seq_len * inter;
        let n_pad = n.div_ceil(SILU_B) * SILU_B;

        let out_tensor = match scratch.take() {
            Some(arc) => match Arc::try_unwrap(arc) {
                Ok(tensor) => {
                    if tensor.size() == n_pad {
                        tensor
                            .reshape(&[n_pad])
                            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                    } else {
                        api::zeros::<f32>(&[n_pad])
                            .sync_on(stream)
                            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                    }
                }
                Err(arc_back) => {
                    *scratch = Some(arc_back);
                    api::zeros::<f32>(&[n_pad])
                        .sync_on(stream)
                        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                }
            },
            None => api::zeros::<f32>(&[n_pad])
                .sync_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
        };
        let out_t = out_tensor.partition([SILU_B]);

        let (gate_t, up_t): (Arc<Tensor<f32>>, Arc<Tensor<f32>>) = if n_pad == n {
            (gate.clone(), up.clone())
        } else {
            // The inputs may be SLOT-POOLED GEMM outputs LARGER than
            // seq_len*inter (the prefill batch reuses a buffer when one of
            // >= m*n already exists at the slot -- models whose per-call n
            // varies, e.g. the MLA MoE experts): download only the first n
            // elements (the kernel reads exactly that prefix).
            let gate_full = gate
                .to_host_vec()
                .sync_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
            let up_full = up
                .to_host_vec()
                .sync_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
            if gate_full.len() < n || up_full.len() < n {
                return Err(KernelError::DimensionMismatch {
                    expected: n,
                    got: gate_full.len().min(up_full.len()),
                });
            }
            let (gv, uv) = pad_pair(&gate_full[..n], &up_full[..n], n, n_pad);
            let gt = api::copy_host_vec_to_device(&gv)
                .sync_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                .into();
            let ut = api::copy_host_vec_to_device(&uv)
                .sync_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                .into();
            (gt, ut)
        };

        // SAFETY: kernel queued async; GPU stream ordering ensures correct
        // execution. Caller syncs before CPU read.
        let (out_t, _g, _u) = unsafe {
            kernels::cutile_gelu_mul(out_t, gate_t, up_t)
                .generics(vec![SILU_B.to_string()])
                .async_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
        };

        let result = Arc::new(out_t.unpartition());
        *scratch = Some(result.clone());
        Ok(result)
    }

    /// Q8 round-trip quantisation: snaps each element to the nearest
    /// int8-representable value within its 32-element block.
    pub fn q8_snap(&self, data: &mut [f32]) -> Result<()> {
        let n = data.len();
        // Align to multiples of B (= 32 = Q8 block size).
        let n_pad = n.div_ceil(SILU_B) * SILU_B;
        let mut padded = data.to_vec();
        padded.resize(n_pad, 0.0f32);

        let stream = &self.stream;

        let out_t = api::zeros::<f32>(&[n_pad])
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .partition([SILU_B]);

        let in_t: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&Arc::new(padded))
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .into();

        let (out_t, _in) = kernels::cutile_q8_snap(out_t, in_t)
            .generics(vec![SILU_B.to_string()])
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;

        let host: Vec<f32> = out_t
            .unpartition()
            .to_host_vec()
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;

        data.copy_from_slice(&host[..n]);
        Ok(())
    }

    /// Extract a column slice from a row-major matrix.
    ///
    /// `src` has shape `[rows, total_cols]`; `dst` receives
    /// `src[row, col_offset..col_offset+slice_cols]` for every row.
    ///
    /// Implemented on the host: the operation involves non-uniform column
    /// strides that do not map cleanly to uniform cutile tile partitions.
    pub fn slice_columns(
        &self,
        src: &[f32],
        dst: &mut [f32],
        rows: usize,
        total_cols: usize,
        col_offset: usize,
        slice_cols: usize,
    ) -> Result<()> {
        if src.len() != rows * total_cols {
            return Err(KernelError::DimensionMismatch {
                expected: rows * total_cols,
                got: src.len(),
            });
        }
        if dst.len() != rows * slice_cols {
            return Err(KernelError::DimensionMismatch {
                expected: rows * slice_cols,
                got: dst.len(),
            });
        }
        for row in 0..rows {
            let src_start = row * total_cols + col_offset;
            let dst_start = row * slice_cols;
            dst[dst_start..dst_start + slice_cols]
                .copy_from_slice(&src[src_start..src_start + slice_cols]);
        }
        Ok(())
    }
}

/// Pad two slices to `n_pad` and return `Arc<Vec<f32>>` for each.
fn pad_pair(a: &[f32], b: &[f32], n: usize, n_pad: usize) -> (Arc<Vec<f32>>, Arc<Vec<f32>>) {
    if n_pad == n {
        (Arc::new(a.to_vec()), Arc::new(b.to_vec()))
    } else {
        let mut av = vec![0.0f32; n_pad];
        let mut bv = vec![0.0f32; n_pad];
        av[..n].copy_from_slice(a);
        bv[..n].copy_from_slice(b);
        (Arc::new(av), Arc::new(bv))
    }
}

#[cfg(test)]
mod silu_precision_tests {
    use super::*;

    /// silu precision probe: the cutile `exp` op vs the CPU libm exp.
    /// Found via the Bonsai hybrid FFN divergence hunt (2026-11-30): the
    /// default (approx) exp carries ~1e-4-class relative error -- harmless
    /// for Llama-style models, AMPLIFIED by Bonsai's GDN state feedback
    /// into a 25% state drift / 2x ppl.
    #[test]
    fn silu_mul_matches_cpu_exp() {
        use cutile::api;
        let el = CutileElementwise::new().expect("init");
        let stream = el.stream().clone();
        let n = 1 << 16;
        let mut rng: u32 = 0x12345678;
        let next = |rng: &mut u32| {
            *rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            ((*rng >> 8) as f32 / 8388608.0) * 20.0 - 10.0
        };
        let gate: Vec<f32> = (0..n).map(|_| next(&mut rng)).collect();
        let up: Vec<f32> = (0..n).map(|_| next(&mut rng)).collect();
        let gate_t: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&Arc::new(gate.clone()))
            .sync_on(&stream).expect("up").into();
        let up_t: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&Arc::new(up.clone()))
            .sync_on(&stream).expect("up").into();
        let out = el
            .silu_mul_device_scratch(&gate_t, &up_t, 1, n, &mut None, &stream)
            .expect("silu");
        let got: Vec<f32> = out.to_host_vec().sync_on(&stream).expect("dl");
        let mut max_rel = 0.0f64;
        let mut max_abs = 0.0f64;
        for i in 0..n {
            let cpu = gate[i] / (1.0 + (-gate[i]).exp()) * up[i];
            let d = (got[i] - cpu).abs();
            max_abs = max_abs.max(d as f64);
            let denom = cpu.abs().max(1e-6);
            max_rel = max_rel.max(d as f64 / denom as f64);
        }
        eprintln!("silu probe: max_abs={max_abs:e} max_rel={max_rel:e}");
        assert!(max_rel < 1e-5, "silu precision: max_rel={max_rel:e}");
    }
}

#[cfg(test)]
mod gelu_tests {
    use super::*;

    fn cpu_gelu(x: f32) -> f32 {
        // ggml gelu_f32 formula (ops_llama::gelu_f32 equivalent)
        let sqrt_2_over_pi = 0.797_884_560_8_f32;
        let c = 0.044_715_f32;
        0.5 * x * (1.0 + (sqrt_2_over_pi * x * (1.0 + c * x * x)).tanh())
    }

    /// cutile_gelu_mul vs the CPU formula on random data: catches constant,
    /// operand-order, and tile-math errors (uniform data cannot).
    #[test]
    fn gelu_mul_matches_cpu_formula() {
        use cutile::api;
        let el = CutileElementwise::new().expect("init");
        let stream = el.stream().clone();
        let n = 4096usize;
        let mut rng: u32 = 0x12345678;
        let mut next = || {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            ((rng >> 8) as f32 / 8388608.0) - 3.0 // [-3, 3) + fat tails via cubes below
        };
        let gate: Vec<f32> = (0..n).map(|_| next() * next() * 4.0).collect();
        let up: Vec<f32> = (0..n).map(|_| next()).collect();
        let gate_t: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&Arc::new(gate.clone()))
            .sync_on(&stream)
            .expect("upload gate")
            .into();
        let up_t: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&Arc::new(up.clone()))
            .sync_on(&stream)
            .expect("upload up")
            .into();
        let out = el
            .gelu_mul_device_scratch(&gate_t, &up_t, 1, n, &mut None, &stream)
            .expect("gelu mul");
        let got: Vec<f32> = Arc::try_unwrap(out)
            .expect("unique")
            .to_host_vec()
            .sync_on(&stream)
            .expect("download");
        let mut max_err = 0.0f32;
        for i in 0..n {
            let want = cpu_gelu(gate[i]) * up[i];
            let err = (got[i] - want).abs();
            assert!(got[i].is_finite(), "NaN/inf at {i}");
            max_err = max_err.max(err);
        }
        assert!(max_err < 1e-4, "max err {max_err}");
        eprintln!("gelu_mul max err {max_err:.2e}");
    }
}

#[cfg(test)]
mod qwen35_tests {
    use super::*;
    use cutile::api;

    fn rand_vec(n: usize, seed: u64) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let h = (seed.wrapping_mul(i as u64 + 1)).wrapping_mul(6364136223846793005);
                ((h >> 33) as i32 % 2001) as f32 / 1000.0 - 1.0
            })
            .collect()
    }

    fn upload(stream: &Arc<cuda_core::Stream>, v: &[f32]) -> Arc<Tensor<f32>> {
        api::copy_host_vec_to_device(&Arc::new(v.to_vec()))
            .sync_on(stream)
            .expect("upload")
            .into()
    }

    fn download(stream: &Arc<cuda_core::Stream>, t: &Arc<Tensor<f32>>) -> Vec<f32> {
        t.to_host_vec().sync_on(stream).expect("download")
    }

    /// cutile_qgate_split vs the host reference on random data (the fused
    /// [q|gate] per-head layout + the split-layout q bias).
    #[test]
    fn qgate_split_matches_cpu() {
        let el = CutileElementwise::new().expect("init");
        let stream = el.stream().clone();
        let (m, heads, hd) = (3usize, 4usize, 256usize);
        let cols = heads * 2 * hd;
        let fused = rand_vec(m * cols, 7);
        let bias = rand_vec(heads * hd, 8);
        let (q, g) = el
            .qgate_split_device_scratch(
                &upload(&stream, &fused),
                &upload(&stream, &bias),
                m,
                heads,
                hd,
                &mut None,
                &mut None,
                &stream,
            )
            .expect("qgate split");
        let q_got = download(&stream, &q);
        let g_got = download(&stream, &g);
        for t in 0..m {
            for h in 0..heads {
                let src = t * cols + h * hd * 2;
                for d in 0..hd {
                    let qi = t * heads * hd + h * hd + d;
                    assert!(
                        (q_got[qi] - (fused[src + d] + bias[h * hd + d])).abs() < 1e-6,
                        "q[{qi}] (t={t} h={h} d={d})"
                    );
                    assert_eq!(
                        g_got[qi], fused[src + hd + d],
                        "g[{qi}] (t={t} h={h} d={d})"
                    );
                }
            }
        }
    }

    /// cutile_sigmoid_mul vs the CPU formula on random data.
    #[test]
    fn sigmoid_mul_matches_cpu() {
        let el = CutileElementwise::new().expect("init");
        let stream = el.stream().clone();
        let n = 8192usize;
        let gate = rand_vec(n, 9);
        let x = rand_vec(n, 10);
        let out = el
            .sigmoid_mul_device_scratch(
                &upload(&stream, &gate),
                &upload(&stream, &x),
                n,
                &mut None,
                &stream,
            )
            .expect("sigmoid mul");
        let got = download(&stream, &out);
        for i in 0..n {
            let sig = 1.0f32 / (1.0 + (-gate[i]).exp());
            let want = sig * x[i];
            assert!(
                (got[i] - want).abs() < 1e-6,
                "sigmoid_mul[{i}]: gpu={} cpu={}",
                got[i],
                want
            );
        }
    }
}

#[cfg(all(test, feature = "cutile"))]
mod tests {
    use super::*;

    /// The EXACT host routing semantics of forward_mla_moe (engine):
    /// sigmoid/softmax scores, V3 selection bias, stable descending sort
    /// + truncate, unbiased weights, weights_norm, routed scale.
    fn host_route(
        logits: &[f32],
        bias: &[f32],
        n_used: usize,
        sigmoid_gating: bool,
        weights_norm: bool,
        scale: f32,
    ) -> (Vec<usize>, Vec<f32>) {
        let scores: Vec<f32> = if sigmoid_gating {
            logits.iter().map(|l| 1.0 / (1.0 + (-l).exp())).collect()
        } else {
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = logits.iter().map(|l| (l - max).exp()).collect();
            let sum: f32 = exps.iter().sum();
            exps.iter().map(|e| e / sum).collect()
        };
        let mut indexed: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
        for (i, s) in indexed.iter_mut().enumerate() {
            s.1 += bias[i];
        }
        indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        indexed.truncate(n_used);
        let mut weights: Vec<f32> = indexed.iter().map(|(i, _)| scores[*i]).collect();
        if weights_norm {
            let sum: f32 = weights.iter().sum();
            if sum > 0.0 {
                for w in &mut weights {
                    *w /= sum;
                }
            }
        }
        if scale != 1.0 {
            for w in &mut weights {
                *w *= scale;
            }
        }
        (indexed.iter().map(|(i, _)| *i).collect(), weights)
    }

    /// cutile_moe_route vs the host reference: both gating modes, bias on
    /// (V3 selection bias) and off (zeros), weights_norm + routed scale,
    /// E in {8, 64}, n_used in {1, 6}. Expert IDs must match EXACTLY
    /// (random wide-range logits -- score gaps far above the device-exp
    /// ulp class); weights gated at 2e-6 abs (device vs host exp ulps).
    #[test]
    fn test_cutile_moe_route_matches_host() {
        let device = Arc::new(Device::new(0).expect("device"));
        let stream = device
            .primary_context()
            .expect("ctx")
            .new_stream()
            .expect("stream");
        struct Rng(u64);
        impl Rng {
            fn next_u32(&mut self) -> u32 {
                let mut x = self.0;
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                self.0 = x;
                x as u32
            }
            fn f32_in(&mut self, lo: f32, hi: f32) -> f32 {
                lo + (self.next_u32() as f64 / u32::MAX as f64) as f32 * (hi - lo)
            }
        }
        let mut rng = Rng(0x524F_5554);
        for &e in &[8usize, 64] {
            for &n_used in &[1usize, 6] {
                for &sigmoid in &[true, false] {
                    for &has_bias in &[false, true] {
                        for &wnorm in &[false, true] {
                            let scale = if wnorm { 2.5f32 } else { 1.0 };
                            let logits_h: Vec<f32> =
                                (0..e).map(|_| rng.f32_in(-6.0, 6.0)).collect();
                            let bias_h: Vec<f32> = if has_bias {
                                (0..e).map(|_| rng.f32_in(-0.3, 0.3)).collect()
                            } else {
                                vec![0.0; e]
                            };
                            let logits: Arc<Tensor<f32>> = api::copy_host_vec_to_device(
                                &Arc::new(logits_h.clone()),
                            )
                            .sync_on(&stream)
                            .expect("logits upload")
                            .into();
                            let bias: Arc<Tensor<f32>> = api::copy_host_vec_to_device(
                                &Arc::new(bias_h.clone()),
                            )
                            .sync_on(&stream)
                            .expect("bias upload")
                            .into();
                            let sel_e: Arc<Tensor<i32>> =
                                api::zeros::<i32>(&[n_used]).sync_on(&stream).expect("se").into();
                            let sel_w: Arc<Tensor<f32>> =
                                api::zeros::<f32>(&[n_used]).sync_on(&stream).expect("sw").into();
                            let sc_buf: Arc<Tensor<f32>> =
                                api::zeros::<f32>(&[e]).sync_on(&stream).expect("sc").into();
                            let mk_buf: Arc<Tensor<f32>> =
                                api::zeros::<f32>(&[e]).sync_on(&stream).expect("mk").into();
                            moe_route_dev(
                                &logits,
                                &bias,
                                &sel_e,
                                &sel_w,
                                &sc_buf,
                                &mk_buf,
                                e,
                                n_used,
                                sigmoid,
                                wnorm,
                                scale,
                                &stream,
                            )
                            .expect("route launch");
                            let got_e = sel_e.to_host_vec().sync_on(&stream).expect("se dl");
                            let got_w = sel_w.to_host_vec().sync_on(&stream).expect("sw dl");
                            let (want_e, want_w) = host_route(
                                &logits_h, &bias_h, n_used, sigmoid, wnorm, scale,
                            );
                            assert_eq!(
                                got_e.iter().map(|&v| v as usize).collect::<Vec<_>>(),
                                want_e,
                                "expert ids differ (E={e} k={n_used} sig={sigmoid} bias={has_bias})"
                            );
                            for k in 0..n_used {
                                assert!(
                                    (got_w[k] - want_w[k]).abs() <= 2e-6,
                                    "weight[{k}] {} vs {} (E={e} k={n_used} sig={sigmoid} \
                                     bias={has_bias} wnorm={wnorm})",
                                    got_w[k],
                                    want_w[k]
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
