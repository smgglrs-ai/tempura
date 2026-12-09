//! Batched MLA (deepseek2) GPU kernels: the per-head k_b absorb, the
//! per-head v_b up-projection, and the split-width paged flash attention
//! over the latent KV rows.
//!
//! The mla-gpu round ran these as 2*n_heads tiny GEMMs + 4*n_heads
//! gather/scatter launches per layer (nsys 2026-12-01b: 234k tiny
//! `cutile_gemm_b_transposed` launches + 1.4M gather/scatters = 36% of
//! GPU time and most of the 3.4M-launch host storm). The kernels here
//! batch the work across heads:
//!
//! - [`kernels::cutile_mla_absorb`] computes the absorbed q for ALL heads
//!   in ONE launch, reading q_nope strided straight out of the q
//!   projection and writing the compact [seq*n_heads, kv_lora] q_lat.
//! - [`kernels::cutile_mla_vproj`] up-projects the attention output for
//!   ALL heads in ONE launch ([seq*n_heads, kv_lora] -> [seq, vo_dim]).
//! - [`kernels::cutile_flash_attn_heads_paged_mla`] is the two-slice FA
//!   split the mla-fast round recorded as the top lever: the latent row
//!   (kv_lora + qk_rope, 576 on V2-Lite) is attended as a D=KL slice
//!   (the latent, which is also V) plus a D=RD slice (the roped part),
//!   with the QK partials SUMMED before the softmax -- no cross-slice
//!   softmax combine is needed and the 44% zero padding of the pow2
//!   pool width (576 -> 1024) is never read.
//!
//! Access-pattern convention (the `gdn_norm_z` / `cutile_gather_off`
//! pattern): every tensor is typed at a pow2 tile width and indexed by
//! ARBITRARY sparse row indices through `GatherScatterView`s -- the
//! sparse index is an absolute row of the typed view, so C-aligned
//! strided layouts (head slices of 3D blobs, column slices of pool
//! rows) are expressed as computed row indices. The tile width always
//! equals the tensor's typed width (the proven configuration; narrower
//! tiles over wider tensors are not relied upon).

use crate::{KernelError, Result};
use cuda_core::Stream;
use cutile::api;
use cutile::prelude::{DeviceOp, TileKernel, ToHostVec};
use cutile::tensor::{Reshape, Tensor};
use std::sync::Arc;

/// Absorb tile defaults (measured knobs live here; BM tokens x BN output
/// columns per program, BK-deep K chunks of the q_nope/k_b contraction).
pub const MLA_ABSORB_BM: usize = 16;
pub const MLA_ABSORB_BN: usize = 64;
pub const MLA_ABSORB_BK: usize = 64;

/// v_b up-projection tile defaults.
pub const MLA_VPROJ_BM: usize = 16;
pub const MLA_VPROJ_BN: usize = 64;
pub const MLA_VPROJ_BK: usize = 64;

/// FA tile defaults for the MLA kernel (BR mirrors the f32 paged kernel's
/// measured BR=4 optimum; BC must equal the pool block size -- one page
/// per KV tile, the kernel's scalar page-lookup invariant).
pub const MLA_FA_BR: usize = 4;
pub const MLA_FA_BC: usize = 16;

/// Decode FA split target: the m=1 FA launch ran n_heads=16 CTAs on 170
/// SMs (nsys 2026-12-01c: 57% of GPU time, avg 280 us -- grid-starved,
/// each CTA sequentially streaming the whole growing KV). The split
/// kernel multiplies the grid by `n_splits` (flash-decoding); the auto
/// value targets ~256 CTAs.
pub const MLA_FA_DEC_CTA_TARGET: usize = 256;

#[cutile::module]
pub mod kernels {
    use cutile::core::*;
    use cutile::tileir::*;

    /// Batched-across-heads k_b absorb (the llama.cpp lever):
    /// q_lat[t, hd, c] = sum_j q_full[t, hd*q_head_d + j] * kb[hd, c, j]
    /// for ALL heads in one launch.
    ///
    /// Typed layouts (tile width == typed width, arbitrary sparse rows):
    /// - `q_full` typed [-1, BK]: row (t, kh) = t*q_dim_c + hd*q_head_c +
    ///   kh, where kh in 0..nope_c covers the head's q_nope block
    ///   (q_head_d and q_dim_m are BK-multiples -- enforced host-side).
    /// - `kb` typed [-1, BK]: row = hd*kb_head_c + c*nope_c + kh (the
    ///   [n_heads, kv_lora, nope] f32 blob, head-major).
    /// - `q_lat` typed [-1, BN]: row = (t*n_heads + hd)*kv_lora_c + ct.
    ///
    /// Grid: EXPLICIT (n_heads * m_tiles * kv_lora_c, 1, 1); pid
    /// decomposes (hd, mt, ct). Q pad rows (t >= seq_len) load zero via
    /// view padding and their stores fall out of bounds -- masked by the
    /// scatter view's padding mode (the f32 paged FA's store contract).
    #[cutile::entry()]
    pub unsafe fn cutile_mla_absorb<const BM: i32, const BN: i32, const BK: i32>(
        q_lat: &Tensor<f32, { [-1, BN] }>,
        q_full: &Tensor<f32, { [-1, BK] }>,
        kb: &Tensor<f32, { [-1, BK] }>,
        n_heads: i32,
        m_tiles: i32,
        q_dim_c: i32,
        q_head_c: i32,
        nope_c: i32,
        kv_lora_c: i32,
        kb_head_c: i32,
    ) {
        let pid = program_id(0);
        let ct: i32 = pid % kv_lora_c;
        let mt: i32 = (pid / kv_lora_c) % m_tiles;
        let hd: i32 = pid / (kv_lora_c * m_tiles);

        // q_nope rows for this (hd, token tile): [BM, BK] per K chunk.
        let q_view: GatherScatterView<f32, { [BM, BK] }, 0> =
            make_gather_scatter_view(q_full, shape![BM, BK], padding::Zero);
        // k_b rows: [BN, BK] per K chunk (c = ct*BN + i within the head).
        let kb_view: GatherScatterView<f32, { [BN, BK] }, 0> =
            make_gather_scatter_view(kb, shape![BN, BK], padding::None);
        // Output rows: (t*n_heads + hd)*kv_lora_c + ct.
        let out_view: GatherScatterView<f32, { [BM, BN] }, 0> =
            make_gather_scatter_view(q_lat, shape![BM, BN], padding::Zero);

        let q_rows_base: Tile<i32, { [BM] }> = (iota(shape![BM])
            + broadcast_scalar(mt * BM, shape![BM]))
            * broadcast_scalar(q_dim_c, shape![BM])
            + broadcast_scalar(hd * q_head_c, shape![BM]);

        let mut acc: Tile<f32, { [BM, BN] }> = broadcast_scalar(0.0f32, shape![BM, BN]);
        for kh in 0..nope_c {
            let q_rows: Tile<i32, { [BM] }> = q_rows_base + broadcast_scalar(kh, shape![BM]);
            let (tq, _): (Tile<f32, { [BM, BK] }>, Token) = load_view_raw(
                &q_view,
                (q_rows, 0i32),
                None,
                ordering::Weak,
                scope::Device,
                tma::Disabled,
                None,
                [false, false],
                shape![BM, BK],
            );
            // kb row for output column i of this tile: hd*kb_head_c +
            // (ct*BN + i)*nope_c + kh.
            let kb_rows: Tile<i32, { [BN] }> = (iota(shape![BN])
                + broadcast_scalar(ct * BN, shape![BN]))
                * broadcast_scalar(nope_c, shape![BN])
                + broadcast_scalar(hd * kb_head_c + kh, shape![BN]);
            let (tw, _): (Tile<f32, { [BN, BK] }>, Token) = load_view_raw(
                &kb_view,
                (kb_rows, 0i32),
                None,
                ordering::Weak,
                scope::Device,
                tma::Disabled,
                None,
                [false, false],
                shape![BN, BK],
            );
            acc = mma(tq, tw.transpose(), acc);
        }

        let out_rows: Tile<i32, { [BM] }> = (iota(shape![BM])
            + broadcast_scalar(mt * BM, shape![BM]))
            * broadcast_scalar(n_heads * kv_lora_c, shape![BM])
            + broadcast_scalar(hd * kv_lora_c + ct, shape![BM]);
        let _stored: Token = store_view_raw(
            &out_view,
            acc,
            (out_rows, 0i32),
            None,
            ordering::Weak,
            scope::Device,
            tma::Disabled,
            None,
            [false, false],
        );
    }

    /// Batched-across-heads v_b up-projection:
    /// attn_out[t, hd*v_head + v] = sum_c attn_lat[t, hd, c] * vb[hd, v, c]
    /// for ALL heads in one launch.
    ///
    /// Typed layouts:
    /// - `attn_lat` typed [-1, BK]: row = (t*n_heads + hd)*kv_lora_c + kc.
    /// - `vb` typed [-1, BK]: row = hd*vb_head_c + v*kv_lora_c + kc (the
    ///   [n_heads, v_head, kv_lora] f32 blob, head-major).
    /// - `attn_out` typed [-1, BN]: row = t*vo_c + hd*v_head_c + vt.
    ///
    /// Grid: EXPLICIT (n_heads * m_tiles * v_head_c, 1, 1); pid
    /// decomposes (hd, mt, vt). Same pad-row contract as the absorb.
    #[cutile::entry()]
    pub unsafe fn cutile_mla_vproj<const BM: i32, const BN: i32, const BK: i32>(
        attn_out: &Tensor<f32, { [-1, BN] }>,
        attn_lat: &Tensor<f32, { [-1, BK] }>,
        vb: &Tensor<f32, { [-1, BK] }>,
        n_heads: i32,
        m_tiles: i32,
        kv_lora_c: i32,
        vb_head_c: i32,
        vo_c: i32,
        v_head_c: i32,
    ) {
        let pid = program_id(0);
        let vt: i32 = pid % v_head_c;
        let mt: i32 = (pid / v_head_c) % m_tiles;
        let hd: i32 = pid / (v_head_c * m_tiles);

        let x_view: GatherScatterView<f32, { [BM, BK] }, 0> =
            make_gather_scatter_view(attn_lat, shape![BM, BK], padding::Zero);
        let vb_view: GatherScatterView<f32, { [BN, BK] }, 0> =
            make_gather_scatter_view(vb, shape![BN, BK], padding::None);
        let out_view: GatherScatterView<f32, { [BM, BN] }, 0> =
            make_gather_scatter_view(attn_out, shape![BM, BN], padding::Zero);

        // x row for token t: (t*n_heads + hd)*kv_lora_c + kc.
        let x_rows_base: Tile<i32, { [BM] }> = (iota(shape![BM])
            + broadcast_scalar(mt * BM, shape![BM]))
            * broadcast_scalar(n_heads * kv_lora_c, shape![BM])
            + broadcast_scalar(hd * kv_lora_c, shape![BM]);

        let mut acc: Tile<f32, { [BM, BN] }> = broadcast_scalar(0.0f32, shape![BM, BN]);
        for kc in 0..kv_lora_c {
            let x_rows: Tile<i32, { [BM] }> = x_rows_base + broadcast_scalar(kc, shape![BM]);
            let (tx, _): (Tile<f32, { [BM, BK] }>, Token) = load_view_raw(
                &x_view,
                (x_rows, 0i32),
                None,
                ordering::Weak,
                scope::Device,
                tma::Disabled,
                None,
                [false, false],
                shape![BM, BK],
            );
            // vb row for output row i of this tile: hd*vb_head_c +
            // (vt*BN + i)*kv_lora_c + kc.
            let vb_rows: Tile<i32, { [BN] }> = (iota(shape![BN])
                + broadcast_scalar(vt * BN, shape![BN]))
                * broadcast_scalar(kv_lora_c, shape![BN])
                + broadcast_scalar(hd * vb_head_c + kc, shape![BN]);
            let (tw, _): (Tile<f32, { [BN, BK] }>, Token) = load_view_raw(
                &vb_view,
                (vb_rows, 0i32),
                None,
                ordering::Weak,
                scope::Device,
                tma::Disabled,
                None,
                [false, false],
                shape![BN, BK],
            );
            acc = mma(tx, tw.transpose(), acc);
        }

        let out_rows: Tile<i32, { [BM] }> = (iota(shape![BM])
            + broadcast_scalar(mt * BM, shape![BM]))
            * broadcast_scalar(vo_c, shape![BM])
            + broadcast_scalar(hd * v_head_c + vt, shape![BM]);
        let _stored: Token = store_view_raw(
            &out_view,
            acc,
            (out_rows, 0i32),
            None,
            ordering::Weak,
            scope::Device,
            tma::Disabled,
            None,
            [false, false],
        );
    }

    /// Split-width paged flash attention for MLA (the two-slice lever,
    /// FUSED: QK partials are summed in-registers BEFORE the softmax, so
    /// no cross-slice combine pass exists and the softmax statistics are
    /// single-pass). The latent KV row [c_kv || k_pe] is read as TWO pow2
    /// views of the SAME pool storage:
    /// - the latent slice `k_lat`/`v_lat` typed [-1, KL] (row =
    ///   pool_row * kl_row_mul; V is the latent prefix of K -- V := K),
    /// - the roped slice `k_rope` typed [-1, RD] (row = pool_row *
    ///   rd_row_mul + rd_row_off).
    ///
    /// Q likewise arrives as two compact tensors: `q_lat` [seq*n_heads,
    /// KL] (the absorbed q, [`cutile_mla_absorb`]'s output) and `q_rope`
    /// [seq*n_heads, RD] (the roped q_pe). The output is the ATTENTION
    /// LATENT only: out [seq*n_heads, KL] (the v_b up-projection's input)
    /// -- the garbage columns the pool-width kernel wrote beyond kv_lora
    /// are dropped by construction.
    ///
    /// Control flow, masking, online softmax, exp2 trick, and the
    /// depth-2 K/V prefetch follow `cutile_flash_attn_heads_paged` (the
    /// f32 paged kernel); the compute differences are exactly:
    /// qk = mma(q_lat, k_lat^T) + mma(q_rope, k_rope^T) (a reduction-
    /// order class change vs the single pool-width mma -- ulp-level,
    /// ppl-gated), and P·V over the 512-wide latent slice only. No
    /// softcap, no sliding window (MLA uses neither).
    ///
    /// Grid: EXPLICIT (q_tiles_per_head * n_heads, 1, 1).
    #[cutile::entry()]
    pub unsafe fn cutile_flash_attn_heads_paged_mla<
        const BR: i32,
        const BC: i32,
        const KL: i32,
        const RD: i32,
    >(
        q_lat: &Tensor<f32, { [-1, KL] }>,
        q_rope: &Tensor<f32, { [-1, RD] }>,
        k_lat: &Tensor<f32, { [-1, KL] }>,
        k_rope: &Tensor<f32, { [-1, RD] }>,
        v_lat: &Tensor<f32, { [-1, KL] }>,
        out: &Tensor<f32, { [-1, KL] }>,
        block_table: &Tensor<i32, { [-1, 1] }>,
        kv_len_dev: &Tensor<i32, { [-1] }>,
        scale: f32,
        seq_len: i32,
        q_tiles_per_head: i32,
        n_heads: i32,
        n_kv_heads: i32,
        heads_per_group: i32,
        kl_row_mul: i32,
        rd_row_mul: i32,
        rd_row_off: i32,
    ) {
        // kv_len from device memory at EXECUTION TIME (graph-safe).
        let kv_len_t: Tile<i32, { [1] }> = kv_len_dev.partition(shape![1]).load([0]);
        let kv_len: i32 = tile_to_scalar(kv_len_t.reshape(shape![]));
        let cache_offset: i32 = kv_len - seq_len;

        let q_tile_global = program_id(0);
        let head = q_tile_global / q_tiles_per_head;
        let q_tile_idx = q_tile_global % q_tiles_per_head;
        let kv_head = head / heads_per_group;

        // Q tiles: gathered from the two compact tensors; pad rows zero.
        let ql_view: GatherScatterView<f32, { [BR, KL] }, 0> =
            make_gather_scatter_view(q_lat, shape![BR, KL], padding::Zero);
        let qr_view: GatherScatterView<f32, { [BR, RD] }, 0> =
            make_gather_scatter_view(q_rope, shape![BR, RD], padding::Zero);
        let q_rows: Tile<i32, { [BR] }> = (iota(shape![BR])
            + broadcast_scalar(q_tile_idx * BR, shape![BR]))
            * broadcast_scalar(n_heads, shape![BR])
            + broadcast_scalar(head, shape![BR]);
        let (tql, _): (Tile<f32, { [BR, KL] }>, Token) = load_view_raw(
            &ql_view,
            (q_rows, 0i32),
            None,
            ordering::Weak,
            scope::Device,
            tma::Disabled,
            None,
            [false, false],
            shape![BR, KL],
        );
        let (tqr, _): (Tile<f32, { [BR, RD] }>, Token) = load_view_raw(
            &qr_view,
            (q_rows, 0i32),
            None,
            ordering::Weak,
            scope::Device,
            tma::Disabled,
            None,
            [false, false],
            shape![BR, RD],
        );

        // exp2 trick: use scale / log2 so exp2(qk * scale/log2) = exp(qk * scale).
        let two: Tile<f32, { [] }> = constant(2.0f32, shape![]);
        let log2: f32 = tile_to_scalar(log(two));
        let qk_scale: Tile<f32, { [BR, BC] }> = broadcast_scalar(scale / log2, shape![BR, BC]);

        // Running statistics for online softmax.
        let mut m_i: Tile<f32, { [BR, 1] }> = constant(f32::NEG_INFINITY, shape![BR, 1]);
        let mut l_i: Tile<f32, { [BR, 1] }> = constant(0.0f32, shape![BR, 1]);
        let mut acc: Tile<f32, { [BR, KL] }> = constant(0.0f32, shape![BR, KL]);

        // Gather views over the paged pool (built once, before the loop).
        let kl_view: GatherScatterView<f32, { [BC, KL] }, 0> =
            make_gather_scatter_view(k_lat, shape![BC, KL], padding::None);
        let kr_view: GatherScatterView<f32, { [BC, RD] }, 0> =
            make_gather_scatter_view(k_rope, shape![BC, RD], padding::None);
        let vl_view: GatherScatterView<f32, { [BC, KL] }, 0> =
            make_gather_scatter_view(v_lat, shape![BC, KL], padding::None);

        let num_kv_tiles: i32 = ceil_div(kv_len, BC);

        // Causal boundary: only process KV tiles reachable from this Q tile.
        let last_q_row: i32 = q_tile_idx * BR + BR - 1;
        let causal_limit_row: i32 = if last_q_row < seq_len {
            last_q_row
        } else {
            seq_len - 1
        };
        let causal_kv_max: i32 = cache_offset + causal_limit_row;
        let max_kv_tile: i32 = ceil_div(causal_kv_max + 1, BC);
        let tile_count: i32 = min(num_kv_tiles, max_kv_tile);

        // Precompute per-lane Q row indices (absolute, including cache offset).
        let offs_m_iota: Tile<i32, { [BR] }> = iota(shape![BR]);
        let offs_m_base: Tile<i32, { [BR, 1] }> =
            broadcast_scalar(q_tile_idx * BR + cache_offset, shape![BR, 1])
                + offs_m_iota.reshape(shape![BR, 1]);
        let offs_m: Tile<i32, { [BR, BC] }> = offs_m_base.broadcast(shape![BR, BC]);

        // KV column iota (reused across tiles; each tile adds j*BC).
        let offs_n_iota: Tile<i32, { [BC] }> = iota(shape![BC]);
        let offs_n_base: Tile<i32, { [BR, BC] }> =
            offs_n_iota.reshape(shape![1, BC]).broadcast(shape![BR, BC]);

        let kv_len_tile: Tile<i32, { [BR, BC] }> = broadcast_scalar(kv_len, shape![BR, BC]);
        let mask_add_true: Tile<f32, { [BR, BC] }> = constant(0.0f32, shape![BR, BC]);
        let mask_add_false: Tile<f32, { [BR, BC] }> = constant(f32::NEG_INFINITY, shape![BR, BC]);

        // Page-resolution invariants (block_size == BC, asserted by the
        // host): tile j's page id is a single SCALAR table load and the
        // pool rows are affine in the column index. The typed-view rows
        // scale by the slice multipliers (kl_row_mul / rd_row_mul+off).
        let kvh_mul: Tile<i32, { [BC] }> = broadcast_scalar(n_kv_heads, shape![BC]);
        let kvh_add: Tile<i32, { [BC] }> = broadcast_scalar(kv_head, shape![BC]);
        let part_bt = block_table.partition(shape![1, 1]);

        // Manual software pipelining (depth-2, the f32 kernel's pattern):
        // K_lat/K_rope/V_lat(j+1) prefetched before the compute of tile j.
        // tile_count >= 1 always (kv_len >= 1, causal_kv_max >= 0).
        let page0_t: Tile<i32, { [1, 1] }> = part_bt.load([0i32, 0i32]);
        let page0: i32 = tile_to_scalar(page0_t.reshape(shape![]));
        let pool_rows0: Tile<i32, { [BC] }> =
            (broadcast_scalar(page0 * BC, shape![BC]) + offs_n_iota) * kvh_mul + kvh_add;
        let kl_rows0: Tile<i32, { [BC] }> = pool_rows0 * broadcast_scalar(kl_row_mul, shape![BC]);
        let kr_rows0: Tile<i32, { [BC] }> = pool_rows0 * broadcast_scalar(rd_row_mul, shape![BC])
            + broadcast_scalar(rd_row_off, shape![BC]);
        let (kl_cur_t, _): (Tile<f32, { [BC, KL] }>, Token) = load_view_raw(
            &kl_view,
            (kl_rows0, 0i32),
            None,
            ordering::Weak,
            scope::Device,
            tma::Disabled,
            None,
            [false, false],
            shape![BC, KL],
        );
        let mut kl_cur = kl_cur_t;
        let (kr_cur_t, _): (Tile<f32, { [BC, RD] }>, Token) = load_view_raw(
            &kr_view,
            (kr_rows0, 0i32),
            None,
            ordering::Weak,
            scope::Device,
            tma::Disabled,
            None,
            [false, false],
            shape![BC, RD],
        );
        let mut kr_cur = kr_cur_t;
        let (vl_cur_t, _): (Tile<f32, { [BC, KL] }>, Token) = load_view_raw(
            &vl_view,
            (kl_rows0, 0i32),
            None,
            ordering::Weak,
            scope::Device,
            tma::Disabled,
            None,
            [false, false],
            shape![BC, KL],
        );
        let mut vl_cur = vl_cur_t;

        for j in 0..tile_count {
            // -- prefetch K_lat/K_rope/V_lat(j+1) (branch-free clamp) ----
            let jn: i32 = if j + 1 < tile_count {
                j + 1
            } else {
                tile_count - 1
            };
            let page_n_t: Tile<i32, { [1, 1] }> = part_bt.load([jn, 0i32]);
            let page_n: i32 = tile_to_scalar(page_n_t.reshape(shape![]));
            let pool_rows_n: Tile<i32, { [BC] }> =
                (broadcast_scalar(page_n * BC, shape![BC]) + offs_n_iota) * kvh_mul + kvh_add;
            let kl_rows_n: Tile<i32, { [BC] }> =
                pool_rows_n * broadcast_scalar(kl_row_mul, shape![BC]);
            let kr_rows_n: Tile<i32, { [BC] }> = pool_rows_n
                * broadcast_scalar(rd_row_mul, shape![BC])
                + broadcast_scalar(rd_row_off, shape![BC]);
            let (kl_next, _): (Tile<f32, { [BC, KL] }>, Token) = load_view_raw(
                &kl_view,
                (kl_rows_n, 0i32),
                None,
                ordering::Weak,
                scope::Device,
                tma::Disabled,
                None,
                [false, false],
                shape![BC, KL],
            );
            let (kr_next, _): (Tile<f32, { [BC, RD] }>, Token) = load_view_raw(
                &kr_view,
                (kr_rows_n, 0i32),
                None,
                ordering::Weak,
                scope::Device,
                tma::Disabled,
                None,
                [false, false],
                shape![BC, RD],
            );
            let (vl_next, _): (Tile<f32, { [BC, KL] }>, Token) = load_view_raw(
                &vl_view,
                (kl_rows_n, 0i32),
                None,
                ordering::Weak,
                scope::Device,
                tma::Disabled,
                None,
                [false, false],
                shape![BC, KL],
            );
            let tile_v = vl_cur;

            // S = Q_lat @ K_lat^T + Q_rope @ K_rope^T  [BR x BC]
            let mut qk: Tile<f32, { [BR, BC] }> = constant(0.0f32, shape![BR, BC]);
            qk = mma(tql, kl_cur.transpose(), qk);
            qk = mma(tqr, kr_cur.transpose(), qk);
            qk = qk * qk_scale;

            // Causal + bounds mask.
            let offs_n: Tile<i32, { [BR, BC] }> =
                offs_n_base + broadcast_scalar(j * BC, shape![BR, BC]);
            let causal_mask: Tile<bool, { [BR, BC] }> = ge_tile(offs_m, offs_n);
            let bounds_mask: Tile<bool, { [BR, BC] }> = lt_tile(offs_n, kv_len_tile);
            let combined_mask: Tile<bool, { [BR, BC] }> = causal_mask & bounds_mask;
            qk = qk + select(combined_mask, mask_add_true, mask_add_false);

            // Online softmax update.
            let qk_max_1d: Tile<f32, { [BR] }> = reduce_max(qk, 1);
            let qk_max: Tile<f32, { [BR, 1] }> = qk_max_1d.reshape(shape![BR, 1]);
            let m_ij: Tile<f32, { [BR, 1] }> = max_tile(m_i, qk_max);
            let alpha: Tile<f32, { [BR, 1] }> = exp2(m_i - m_ij, ftz::Disabled);
            let qk_shifted: Tile<f32, { [BR, BC] }> = qk - m_ij.broadcast(shape![BR, BC]);
            let p: Tile<f32, { [BR, BC] }> = exp2(qk_shifted, ftz::Disabled);
            let l_ij_1d: Tile<f32, { [BR] }> = reduce_sum(p, 1);
            let l_ij: Tile<f32, { [BR, 1] }> = l_ij_1d.reshape(shape![BR, 1]);
            l_i = l_i * alpha + l_ij;
            acc = acc * alpha.broadcast(shape![BR, KL]);
            acc = mma(p, tile_v, acc);
            m_i = m_ij;
            kl_cur = kl_next;
            kr_cur = kr_next;
            vl_cur = vl_next;
        }

        // Normalize, then store DIRECTLY to the interleaved output (rows
        // = s*n_heads + head) through a scatter view with padding::Zero
        // (the f32 kernel's masked-store contract for pad Q rows).
        let norm: Tile<f32, { [BR, KL] }> = true_div(acc, l_i.broadcast(shape![BR, KL]));
        let out_rows: Tile<i32, { [BR] }> =
            iota(shape![BR]) + broadcast_scalar(q_tile_idx * BR, shape![BR]);
        let elem_rows: Tile<i32, { [BR] }> =
            out_rows * broadcast_scalar(n_heads, shape![BR]) + broadcast_scalar(head, shape![BR]);
        let out_view: GatherScatterView<f32, { [BR, KL] }, 0> =
            make_gather_scatter_view(out, shape![BR, KL], padding::Zero);
        let _stored: Token = store_view_raw(
            &out_view,
            norm,
            (elem_rows, 0i32),
            None,
            ordering::Weak,
            scope::Device,
            tma::Disabled,
            None,
            [false, false],
        );
    }

    /// Split-KV (flash-decoding) variant of the MLA FA for DECODE: the
    /// m=1 launch of the fused kernel ran n_heads CTAs (16 on V2-Lite)
    /// on 170 SMs -- grid-starved, 57% of GPU time at 280 us avg (nsys
    /// 2026-12-01c). This kernel multiplies the grid by `n_splits`:
    /// program (head, q_tile, split) owns the kv-tile sub-range
    /// [split*tps, min((split+1)*tps, tile_count)) and writes
    /// UNNORMALIZED partials (m, l, acc) at partial row
    /// split*r_total + elem_row; [`cutile_fa_mla_combine`] merges them.
    ///
    /// Splits whose range is empty (early decode steps, kv shorter
    /// than n_splits*BC) store m=-inf, l=0, acc=0 -- the combine's
    /// exp2(m_s - m*) folds them to exact zeros. The per-tile loop
    /// body is op-for-op the fused kernel's (same masking, same
    /// online-softmax arithmetic, same depth-2 prefetch); the
    /// numerics class change is ONLY the cross-split combine order --
    /// gated by the tiny-config logits test + ppl.
    #[cutile::entry()]
    pub unsafe fn cutile_flash_attn_heads_paged_mla_split<
        const BR: i32,
        const BC: i32,
        const KL: i32,
        const RD: i32,
    >(
        q_lat: &Tensor<f32, { [-1, KL] }>,
        q_rope: &Tensor<f32, { [-1, RD] }>,
        k_lat: &Tensor<f32, { [-1, KL] }>,
        k_rope: &Tensor<f32, { [-1, RD] }>,
        v_lat: &Tensor<f32, { [-1, KL] }>,
        m_parts: &Tensor<f32, { [-1, 1] }>,
        l_parts: &Tensor<f32, { [-1, 1] }>,
        acc_parts: &Tensor<f32, { [-1, KL] }>,
        block_table: &Tensor<i32, { [-1, 1] }>,
        kv_len_dev: &Tensor<i32, { [-1] }>,
        scale: f32,
        seq_len: i32,
        q_tiles_per_head: i32,
        n_heads: i32,
        n_kv_heads: i32,
        heads_per_group: i32,
        kl_row_mul: i32,
        rd_row_mul: i32,
        rd_row_off: i32,
        n_splits: i32,
        r_total: i32,
    ) {
        let kv_len_t: Tile<i32, { [1] }> = kv_len_dev.partition(shape![1]).load([0]);
        let kv_len: i32 = tile_to_scalar(kv_len_t.reshape(shape![]));
        let cache_offset: i32 = kv_len - seq_len;

        let pid = program_id(0);
        let split: i32 = pid % n_splits;
        let q_tile_idx: i32 = (pid / n_splits) % q_tiles_per_head;
        let head: i32 = pid / (n_splits * q_tiles_per_head);
        let kv_head = head / heads_per_group;

        let ql_view: GatherScatterView<f32, { [BR, KL] }, 0> =
            make_gather_scatter_view(q_lat, shape![BR, KL], padding::Zero);
        let qr_view: GatherScatterView<f32, { [BR, RD] }, 0> =
            make_gather_scatter_view(q_rope, shape![BR, RD], padding::Zero);
        let q_rows: Tile<i32, { [BR] }> = (iota(shape![BR])
            + broadcast_scalar(q_tile_idx * BR, shape![BR]))
            * broadcast_scalar(n_heads, shape![BR])
            + broadcast_scalar(head, shape![BR]);
        let (tql, _): (Tile<f32, { [BR, KL] }>, Token) = load_view_raw(
            &ql_view,
            (q_rows, 0i32),
            None,
            ordering::Weak,
            scope::Device,
            tma::Disabled,
            None,
            [false, false],
            shape![BR, KL],
        );
        let (tqr, _): (Tile<f32, { [BR, RD] }>, Token) = load_view_raw(
            &qr_view,
            (q_rows, 0i32),
            None,
            ordering::Weak,
            scope::Device,
            tma::Disabled,
            None,
            [false, false],
            shape![BR, RD],
        );

        let two: Tile<f32, { [] }> = constant(2.0f32, shape![]);
        let log2: f32 = tile_to_scalar(log(two));
        let qk_scale: Tile<f32, { [BR, BC] }> = broadcast_scalar(scale / log2, shape![BR, BC]);

        // m_i starts at FINITE -FLT_MAX, not -inf: a split whose range
        // STARTS on a fully-masked tile (the row's causal boundary sits
        // in an earlier split's range) would compute
        // exp2(-inf - (-inf)) = NaN. With -FLT_MAX every alpha/p term
        // underflows to exactly 0 as before (bit-identical partials) and
        // the all-masked case stays finite. The FUSED kernel cannot hit
        // this (tile 0 always contains column 0, valid for every row).
        // (f32::MIN as a literal: the DSL's constant() rejects the
        // associated const -- -FLT_MAX = -3.4028235e38.)
        let mut m_i: Tile<f32, { [BR, 1] }> = constant(-3.4028234663852886e38f32, shape![BR, 1]);
        let mut l_i: Tile<f32, { [BR, 1] }> = constant(0.0f32, shape![BR, 1]);
        let mut acc: Tile<f32, { [BR, KL] }> = constant(0.0f32, shape![BR, KL]);

        // This program's kv-tile sub-range of the fused kernel's
        // [0, tile_count) loop.
        let num_kv_tiles: i32 = ceil_div(kv_len, BC);
        let last_q_row: i32 = q_tile_idx * BR + BR - 1;
        let causal_limit_row: i32 = if last_q_row < seq_len {
            last_q_row
        } else {
            seq_len - 1
        };
        let causal_kv_max: i32 = cache_offset + causal_limit_row;
        let max_kv_tile: i32 = ceil_div(causal_kv_max + 1, BC);
        let tile_count: i32 = min(num_kv_tiles, max_kv_tile);
        let tiles_per_split: i32 = ceil_div(tile_count, n_splits);
        let tile_lo: i32 = split * tiles_per_split;
        let tile_hi: i32 = min(tile_lo + tiles_per_split, tile_count);

        let offs_m_iota: Tile<i32, { [BR] }> = iota(shape![BR]);
        let offs_m_base: Tile<i32, { [BR, 1] }> =
            broadcast_scalar(q_tile_idx * BR + cache_offset, shape![BR, 1])
                + offs_m_iota.reshape(shape![BR, 1]);
        let offs_m: Tile<i32, { [BR, BC] }> = offs_m_base.broadcast(shape![BR, BC]);
        let offs_n_iota: Tile<i32, { [BC] }> = iota(shape![BC]);
        let offs_n_base: Tile<i32, { [BR, BC] }> =
            offs_n_iota.reshape(shape![1, BC]).broadcast(shape![BR, BC]);
        let kv_len_tile: Tile<i32, { [BR, BC] }> = broadcast_scalar(kv_len, shape![BR, BC]);
        let mask_add_true: Tile<f32, { [BR, BC] }> = constant(0.0f32, shape![BR, BC]);
        let mask_add_false: Tile<f32, { [BR, BC] }> = constant(f32::NEG_INFINITY, shape![BR, BC]);

        let kvh_mul: Tile<i32, { [BC] }> = broadcast_scalar(n_kv_heads, shape![BC]);
        let kvh_add: Tile<i32, { [BC] }> = broadcast_scalar(kv_head, shape![BC]);
        let part_bt = block_table.partition(shape![1, 1]);

        // The partial row index (split-major over the [seq_pad*n_heads]
        // elem-row space; pad q rows land in-bounds of the partial
        // buffers and are never read by the combine).
        let out_rows: Tile<i32, { [BR] }> =
            iota(shape![BR]) + broadcast_scalar(q_tile_idx * BR, shape![BR]);
        let elem_rows: Tile<i32, { [BR] }> =
            out_rows * broadcast_scalar(n_heads, shape![BR]) + broadcast_scalar(head, shape![BR]);
        let part_rows: Tile<i32, { [BR] }> =
            elem_rows + broadcast_scalar(split * r_total, shape![BR]);

        let kl_view: GatherScatterView<f32, { [BC, KL] }, 0> =
            make_gather_scatter_view(k_lat, shape![BC, KL], padding::None);
        let kr_view: GatherScatterView<f32, { [BC, RD] }, 0> =
            make_gather_scatter_view(k_rope, shape![BC, RD], padding::None);
        let vl_view: GatherScatterView<f32, { [BC, KL] }, 0> =
            make_gather_scatter_view(v_lat, shape![BC, KL], padding::None);

        // Depth-2 prefetch, clamped into [0, tile_count) -- an empty
        // range (tile_lo >= tile_hi) never enters the loop, so the
        // clamped loads are dead values and the final stores write the
        // initial (-inf, 0, 0) partials (the combine's empty case).
        let first: i32 = min(tile_lo, tile_count - 1);
        let page0_t: Tile<i32, { [1, 1] }> = part_bt.load([first, 0i32]);
        let page0: i32 = tile_to_scalar(page0_t.reshape(shape![]));
        let pool_rows0: Tile<i32, { [BC] }> =
            (broadcast_scalar(page0 * BC, shape![BC]) + offs_n_iota) * kvh_mul + kvh_add;
        let kl_rows0: Tile<i32, { [BC] }> = pool_rows0 * broadcast_scalar(kl_row_mul, shape![BC]);
        let kr_rows0: Tile<i32, { [BC] }> = pool_rows0 * broadcast_scalar(rd_row_mul, shape![BC])
            + broadcast_scalar(rd_row_off, shape![BC]);
        let (kl_cur_t, _): (Tile<f32, { [BC, KL] }>, Token) = load_view_raw(
            &kl_view,
            (kl_rows0, 0i32),
            None,
            ordering::Weak,
            scope::Device,
            tma::Disabled,
            None,
            [false, false],
            shape![BC, KL],
        );
        let mut kl_cur = kl_cur_t;
        let (kr_cur_t, _): (Tile<f32, { [BC, RD] }>, Token) = load_view_raw(
            &kr_view,
            (kr_rows0, 0i32),
            None,
            ordering::Weak,
            scope::Device,
            tma::Disabled,
            None,
            [false, false],
            shape![BC, RD],
        );
        let mut kr_cur = kr_cur_t;
        let (vl_cur_t, _): (Tile<f32, { [BC, KL] }>, Token) = load_view_raw(
            &vl_view,
            (kl_rows0, 0i32),
            None,
            ordering::Weak,
            scope::Device,
            tma::Disabled,
            None,
            [false, false],
            shape![BC, KL],
        );
        let mut vl_cur = vl_cur_t;

        for j in tile_lo..tile_hi {
            let jn: i32 = if j + 1 < tile_hi { j + 1 } else { tile_hi - 1 };
            let page_n_t: Tile<i32, { [1, 1] }> = part_bt.load([jn, 0i32]);
            let page_n: i32 = tile_to_scalar(page_n_t.reshape(shape![]));
            let pool_rows_n: Tile<i32, { [BC] }> =
                (broadcast_scalar(page_n * BC, shape![BC]) + offs_n_iota) * kvh_mul + kvh_add;
            let kl_rows_n: Tile<i32, { [BC] }> =
                pool_rows_n * broadcast_scalar(kl_row_mul, shape![BC]);
            let kr_rows_n: Tile<i32, { [BC] }> = pool_rows_n
                * broadcast_scalar(rd_row_mul, shape![BC])
                + broadcast_scalar(rd_row_off, shape![BC]);
            let (kl_next, _): (Tile<f32, { [BC, KL] }>, Token) = load_view_raw(
                &kl_view,
                (kl_rows_n, 0i32),
                None,
                ordering::Weak,
                scope::Device,
                tma::Disabled,
                None,
                [false, false],
                shape![BC, KL],
            );
            let (kr_next, _): (Tile<f32, { [BC, RD] }>, Token) = load_view_raw(
                &kr_view,
                (kr_rows_n, 0i32),
                None,
                ordering::Weak,
                scope::Device,
                tma::Disabled,
                None,
                [false, false],
                shape![BC, RD],
            );
            let (vl_next, _): (Tile<f32, { [BC, KL] }>, Token) = load_view_raw(
                &vl_view,
                (kl_rows_n, 0i32),
                None,
                ordering::Weak,
                scope::Device,
                tma::Disabled,
                None,
                [false, false],
                shape![BC, KL],
            );
            let tile_v = vl_cur;

            let mut qk: Tile<f32, { [BR, BC] }> = constant(0.0f32, shape![BR, BC]);
            qk = mma(tql, kl_cur.transpose(), qk);
            qk = mma(tqr, kr_cur.transpose(), qk);
            qk = qk * qk_scale;

            let offs_n: Tile<i32, { [BR, BC] }> =
                offs_n_base + broadcast_scalar(j * BC, shape![BR, BC]);
            let causal_mask: Tile<bool, { [BR, BC] }> = ge_tile(offs_m, offs_n);
            let bounds_mask: Tile<bool, { [BR, BC] }> = lt_tile(offs_n, kv_len_tile);
            let combined_mask: Tile<bool, { [BR, BC] }> = causal_mask & bounds_mask;
            qk = qk + select(combined_mask, mask_add_true, mask_add_false);

            let qk_max_1d: Tile<f32, { [BR] }> = reduce_max(qk, 1);
            let qk_max: Tile<f32, { [BR, 1] }> = qk_max_1d.reshape(shape![BR, 1]);
            let m_ij: Tile<f32, { [BR, 1] }> = max_tile(m_i, qk_max);
            let alpha: Tile<f32, { [BR, 1] }> = exp2(m_i - m_ij, ftz::Disabled);
            let qk_shifted: Tile<f32, { [BR, BC] }> = qk - m_ij.broadcast(shape![BR, BC]);
            let p: Tile<f32, { [BR, BC] }> = exp2(qk_shifted, ftz::Disabled);
            let l_ij_1d: Tile<f32, { [BR] }> = reduce_sum(p, 1);
            let l_ij: Tile<f32, { [BR, 1] }> = l_ij_1d.reshape(shape![BR, 1]);
            l_i = l_i * alpha + l_ij;
            acc = acc * alpha.broadcast(shape![BR, KL]);
            acc = mma(p, tile_v, acc);
            m_i = m_ij;
            kl_cur = kl_next;
            kr_cur = kr_next;
            vl_cur = vl_next;
        }

        // UNNORMALIZED partials at (split, elem_row).
        let mp_view: GatherScatterView<f32, { [BR, 1] }, 0> =
            make_gather_scatter_view(m_parts, shape![BR, 1], padding::Zero);
        let lp_view: GatherScatterView<f32, { [BR, 1] }, 0> =
            make_gather_scatter_view(l_parts, shape![BR, 1], padding::Zero);
        let ap_view: GatherScatterView<f32, { [BR, KL] }, 0> =
            make_gather_scatter_view(acc_parts, shape![BR, KL], padding::Zero);
        let _s1: Token = store_view_raw(
            &mp_view,
            m_i,
            (part_rows, 0i32),
            None,
            ordering::Weak,
            scope::Device,
            tma::Disabled,
            None,
            [false, false],
        );
        let _s2: Token = store_view_raw(
            &lp_view,
            l_i,
            (part_rows, 0i32),
            None,
            ordering::Weak,
            scope::Device,
            tma::Disabled,
            None,
            [false, false],
        );
        let _s3: Token = store_view_raw(
            &ap_view,
            acc,
            (part_rows, 0i32),
            None,
            ordering::Weak,
            scope::Device,
            tma::Disabled,
            None,
            [false, false],
        );
    }

    /// Combine the split-KV FA partials: one program per output elem row
    /// (t*n_heads + head). m* = max_s m_s; l* = sum_s exp2(m_s - m*) l_s;
    /// out = (sum_s exp2(m_s - m*) acc_s) / l* -- fixed ascending split
    /// order (deterministic). Empty splits stored m=-inf/l=0/acc=0 and
    /// fold to exact zeros (exp2(-inf - m*) = 0 when m* is finite; m* is
    /// always finite because split 0 always owns at least tile 0).
    #[cutile::entry()]
    pub unsafe fn cutile_fa_mla_combine<const KL: i32>(
        out: &Tensor<f32, { [-1, KL] }>,
        m_parts: &Tensor<f32, { [-1, 1] }>,
        l_parts: &Tensor<f32, { [-1, 1] }>,
        acc_parts: &Tensor<f32, { [-1, KL] }>,
        n_splits: i32,
        r_total: i32,
    ) {
        let e: i32 = program_id(0);
        let m_view = m_parts.partition(shape![1, 1]);
        let l_view = l_parts.partition(shape![1, 1]);
        let acc_pv: GatherScatterView<f32, { [1, KL] }, 0> =
            make_gather_scatter_view(acc_parts, shape![1, KL], padding::None);

        // All-scalar math stays in [1,1] tiles: the DSL rejects f32
        // associated consts and scalar fp expressions in the kernel body.
        let mut m_star_t: Tile<f32, { [1, 1] }> = constant(f32::NEG_INFINITY, shape![1, 1]);
        for s in 0..n_splits {
            let ms_t: Tile<f32, { [1, 1] }> = m_view.load([s * r_total + e, 0i32]);
            m_star_t = max_tile(m_star_t, ms_t);
        }

        let mut acc: Tile<f32, { [1, KL] }> = constant(0.0f32, shape![1, KL]);
        let mut l_star_t: Tile<f32, { [1, 1] }> = constant(0.0f32, shape![1, 1]);
        for s in 0..n_splits {
            let ms_t: Tile<f32, { [1, 1] }> = m_view.load([s * r_total + e, 0i32]);
            let ls_t: Tile<f32, { [1, 1] }> = l_view.load([s * r_total + e, 0i32]);
            // alpha = exp2(m_s - m*): 0 for the empty splits (-inf).
            let alpha_t: Tile<f32, { [1, 1] }> = exp2(ms_t - m_star_t, ftz::Disabled);
            let row: Tile<i32, { [1] }> = broadcast_scalar(s * r_total + e, shape![1]);
            let (as_row, _): (Tile<f32, { [1, KL] }>, Token) = load_view_raw(
                &acc_pv,
                (row, 0i32),
                None,
                ordering::Weak,
                scope::Device,
                tma::Disabled,
                None,
                [false, false],
                shape![1, KL],
            );
            acc = acc + alpha_t.broadcast(shape![1, KL]) * as_row;
            l_star_t = l_star_t + alpha_t * ls_t;
        }
        let norm: Tile<f32, { [1, KL] }> = true_div(acc, l_star_t.broadcast(shape![1, KL]));
        let out_pv: GatherScatterView<f32, { [1, KL] }, 0> =
            make_gather_scatter_view(out, shape![1, KL], padding::Zero);
        let out_row: Tile<i32, { [1] }> = broadcast_scalar(e, shape![1]);
        let _stored: Token = store_view_raw(
            &out_pv,
            norm,
            (out_row, 0i32),
            None,
            ordering::Weak,
            scope::Device,
            tma::Disabled,
            None,
            [false, false],
        );
    }
}

/// Batched k_b absorb host wrapper (see [`kernels::cutile_mla_absorb`]).
/// `q_full` is the flat [seq, n_heads*q_head_d] q projection; `kb` is the
/// flat [n_heads, kv_lora, nope] f32 blob; `q_lat` (the reclaimed dst)
/// becomes the flat [seq*n_heads, kv_lora] absorbed q. Same reclaim
/// contract as [`crate::cutile_elementwise::gather_off_dev`].
#[allow(clippy::too_many_arguments)]
pub fn mla_absorb_dev(
    q_full: &Arc<Tensor<f32>>,
    kb: &Arc<Tensor<f32>>,
    q_lat: Arc<Tensor<f32>>,
    seq_len: usize,
    n_heads: usize,
    q_head_d: usize,
    nope: usize,
    kv_lora: usize,
    stream: &Arc<Stream>,
) -> Result<Arc<Tensor<f32>>> {
    let bm = MLA_ABSORB_BM;
    let bn = MLA_ABSORB_BN;
    let bk = MLA_ABSORB_BK;
    let q_dim_m = n_heads * q_head_d;
    for (what, v, m) in [
        ("q_dim_m", q_dim_m, bk),
        ("q_head_d", q_head_d, bk),
        ("nope", nope, bk),
        ("kv_lora", kv_lora, bn),
    ] {
        if v % m != 0 {
            return Err(KernelError::InvalidConfig(format!(
                "mla_absorb_dev: {what}={v} not a multiple of {m}"
            )));
        }
    }
    let n_out = seq_len * n_heads * kv_lora;
    let q_lat_base = match Arc::try_unwrap(q_lat) {
        Ok(t) if t.size() == n_out => Arc::new(t),
        Ok(t) => Arc::new(
            t.reshape(&[n_out])
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
        ),
        Err(_) => {
            return Err(KernelError::InvalidConfig(
                "mla_absorb_dev: q_lat Arc has live clones".into(),
            ))
        }
    };
    let q_full_t = q_full
        .reshape(&[q_full.size() / bk, bk])
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
    let kb_t = kb
        .reshape(&[kb.size() / bk, bk])
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
    let out_view = q_lat_base
        .reshape(&[n_out / bn, bn])
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
    let m_tiles = seq_len.div_ceil(bm);
    let grid = (n_heads * m_tiles * (kv_lora / bn)) as u32;
    let _ = unsafe {
        kernels::cutile_mla_absorb(
            out_view.clone(),
            q_full_t.clone(),
            kb_t.clone(),
            n_heads as i32,
            m_tiles as i32,
            (q_dim_m / bk) as i32,
            (q_head_d / bk) as i32,
            (nope / bk) as i32,
            (kv_lora / bn) as i32,
            (kv_lora * nope / bk) as i32,
        )
        .generics(vec![bm.to_string(), bn.to_string(), bk.to_string()])
        .grid((grid, 1, 1))
        .async_on(stream)
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
    };
    Ok(q_lat_base)
}

/// Batched v_b up-projection host wrapper (see
/// [`kernels::cutile_mla_vproj`]). `attn_lat` is the flat
/// [seq*n_heads, kv_lora] attention latent output; `vb` is the flat
/// [n_heads, v_head, kv_lora] f32 blob; `attn_out` (the reclaimed dst)
/// becomes the flat [seq, n_heads*v_head] o_proj input.
#[allow(clippy::too_many_arguments)]
pub fn mla_vproj_dev(
    attn_lat: &Arc<Tensor<f32>>,
    vb: &Arc<Tensor<f32>>,
    attn_out: Arc<Tensor<f32>>,
    seq_len: usize,
    n_heads: usize,
    kv_lora: usize,
    v_head: usize,
    stream: &Arc<Stream>,
) -> Result<Arc<Tensor<f32>>> {
    let bm = MLA_VPROJ_BM;
    let bn = MLA_VPROJ_BN;
    let bk = MLA_VPROJ_BK;
    let vo_dim = n_heads * v_head;
    for (what, v, m) in [
        ("kv_lora", kv_lora, bk),
        ("v_head", v_head, bn),
        ("vo_dim", vo_dim, bn),
    ] {
        if v % m != 0 {
            return Err(KernelError::InvalidConfig(format!(
                "mla_vproj_dev: {what}={v} not a multiple of {m}"
            )));
        }
    }
    let n_out = seq_len * vo_dim;
    let out_base = match Arc::try_unwrap(attn_out) {
        Ok(t) if t.size() == n_out => Arc::new(t),
        Ok(t) => Arc::new(
            t.reshape(&[n_out])
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
        ),
        Err(_) => {
            return Err(KernelError::InvalidConfig(
                "mla_vproj_dev: attn_out Arc has live clones".into(),
            ))
        }
    };
    let x_t = attn_lat
        .reshape(&[attn_lat.size() / bk, bk])
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
    let vb_t = vb
        .reshape(&[vb.size() / bk, bk])
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
    let out_view = out_base
        .reshape(&[n_out / bn, bn])
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
    let m_tiles = seq_len.div_ceil(bm);
    let grid = (n_heads * m_tiles * (v_head / bn)) as u32;
    let _ = unsafe {
        kernels::cutile_mla_vproj(
            out_view.clone(),
            x_t.clone(),
            vb_t.clone(),
            n_heads as i32,
            m_tiles as i32,
            (kv_lora / bk) as i32,
            (v_head * kv_lora / bk) as i32,
            (vo_dim / bn) as i32,
            (v_head / bn) as i32,
        )
        .generics(vec![bm.to_string(), bn.to_string(), bk.to_string()])
        .grid((grid, 1, 1))
        .async_on(stream)
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
    };
    Ok(out_base)
}

/// Split-width paged flash attention for MLA (see
/// [`kernels::cutile_flash_attn_heads_paged_mla`]).
///
/// `q_lat`/`q_rope` are the compact [seq*n_heads, kv_lora]/[seq*n_heads,
/// rope_d] q tensors. `pool` is the paged latent pool storage (flat,
/// pool_d-wide rows: [latent || rope || zero pad]); it is viewed at
/// kv_lora width for K/V and at rope_d width for the roped K slice.
/// `out` (the reclaimed dst) becomes the flat [seq*n_heads, kv_lora]
/// attention latent. `block_table`/`kv_len_dev` follow the standard
/// paged-attention contract (block size = [`MLA_FA_BC`]).
#[allow(clippy::too_many_arguments)]
pub fn flash_attn_mla_dev(
    q_lat: &Arc<Tensor<f32>>,
    q_rope: &Arc<Tensor<f32>>,
    pool: &Arc<Tensor<f32>>,
    block_table: &Arc<Tensor<i32>>,
    kv_len_dev: &Arc<Tensor<i32>>,
    out: Arc<Tensor<f32>>,
    seq_len: usize,
    kv_len: usize,
    n_heads: usize,
    kv_lora: usize,
    rope_d: usize,
    pool_d: usize,
    scale: f32,
    stream: &Arc<Stream>,
) -> Result<Arc<Tensor<f32>>> {
    let br = MLA_FA_BR;
    let bc = MLA_FA_BC;
    if pool_d % kv_lora != 0 || pool_d % rope_d != 0 {
        return Err(KernelError::InvalidConfig(format!(
            "flash_attn_mla_dev: pool_d {pool_d} not a multiple of kv_lora {kv_lora} / rope_d {rope_d}"
        )));
    }
    let n_out = seq_len * n_heads * kv_lora;
    let out_base = match Arc::try_unwrap(out) {
        Ok(t) if t.size() == n_out => Arc::new(t),
        Ok(t) => Arc::new(
            t.reshape(&[n_out])
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
        ),
        Err(_) => {
            return Err(KernelError::InvalidConfig(
                "flash_attn_mla_dev: out Arc has live clones".into(),
            ))
        }
    };
    let ql_t = q_lat
        .reshape(&[seq_len * n_heads, kv_lora])
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
    let qr_t = q_rope
        .reshape(&[seq_len * n_heads, rope_d])
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
    let pool_elems = pool.size();
    let kl_t = pool
        .reshape(&[pool_elems / kv_lora, kv_lora])
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
    let kr_t = pool
        .reshape(&[pool_elems / rope_d, rope_d])
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
    let out_view = out_base
        .reshape(&[n_out / kv_lora, kv_lora])
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
    let seq_pad = seq_len.div_ceil(br) * br;
    let grid = ((seq_pad / br) * n_heads) as u32;
    let _ = unsafe {
        kernels::cutile_flash_attn_heads_paged_mla(
            ql_t.clone(),
            qr_t.clone(),
            kl_t.clone(),
            kr_t.clone(),
            kl_t.clone(),
            out_view.clone(),
            block_table.clone(),
            kv_len_dev.clone(),
            scale,
            seq_len as i32,
            (seq_pad / br) as i32,
            n_heads as i32,
            1,
            n_heads as i32,
            (pool_d / kv_lora) as i32,
            (pool_d / rope_d) as i32,
            (kv_lora / rope_d) as i32,
        )
        .generics(vec![
            br.to_string(),
            bc.to_string(),
            kv_lora.to_string(),
            rope_d.to_string(),
        ])
        .grid((grid, 1, 1))
        .async_on(stream)
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
    };
    Ok(out_base)
}

/// Split-KV (flash-decoding) decode FA (see
/// [`kernels::cutile_flash_attn_heads_paged_mla_split`]): each of the
/// `n_splits` programs per (q_tile, head) owns a kv-tile sub-range and
/// writes unnormalized (m, l, acc) partials; the fixed-order
/// [`kernels::cutile_fa_mla_combine`] merges them into `out`.
///
/// `m_parts`/`l_parts`/`acc_parts` are caller-managed scratch sized
/// n_splits*seq_pad*n_heads (values) and n_splits*seq_pad*n_heads*
/// kv_lora (acc) -- CONSTANT across steps when n_splits is fixed, so
/// the engine reclaims them via buffer cells. `out` follows the
/// [`flash_attn_mla_dev`] reclaim contract.
///
/// Numerics: S>1 changes the softmax reduction order (cross-split
/// combine) -- ulp-class vs the fused kernel, NOT bit-identical; gated
/// by the tiny-config logits test + the ppl gate.
#[allow(clippy::too_many_arguments)]
pub fn flash_attn_mla_split_dev(
    q_lat: &Arc<Tensor<f32>>,
    q_rope: &Arc<Tensor<f32>>,
    pool: &Arc<Tensor<f32>>,
    block_table: &Arc<Tensor<i32>>,
    kv_len_dev: &Arc<Tensor<i32>>,
    out: Arc<Tensor<f32>>,
    m_parts: Arc<Tensor<f32>>,
    l_parts: Arc<Tensor<f32>>,
    acc_parts: Arc<Tensor<f32>>,
    seq_len: usize,
    kv_len: usize,
    n_heads: usize,
    kv_lora: usize,
    rope_d: usize,
    pool_d: usize,
    scale: f32,
    n_splits: usize,
    stream: &Arc<Stream>,
) -> Result<Arc<Tensor<f32>>> {
    let br = MLA_FA_BR;
    let bc = MLA_FA_BC;
    if n_splits == 0 {
        return Err(KernelError::InvalidConfig(
            "flash_attn_mla_split_dev: n_splits must be >= 1".into(),
        ));
    }
    if pool_d % kv_lora != 0 || pool_d % rope_d != 0 {
        return Err(KernelError::InvalidConfig(format!(
            "flash_attn_mla_split_dev: pool_d {pool_d} not a multiple of kv_lora {kv_lora} / rope_d {rope_d}"
        )));
    }
    let n_out = seq_len * n_heads * kv_lora;
    let out_base = match Arc::try_unwrap(out) {
        Ok(t) if t.size() == n_out => Arc::new(t),
        Ok(t) => Arc::new(
            t.reshape(&[n_out])
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
        ),
        Err(_) => {
            return Err(KernelError::InvalidConfig(
                "flash_attn_mla_split_dev: out Arc has live clones".into(),
            ))
        }
    };
    let seq_pad = seq_len.div_ceil(br) * br;
    let r_total = seq_pad * n_heads;
    let want_parts = n_splits * r_total;
    if m_parts.size() != want_parts
        || l_parts.size() != want_parts
        || acc_parts.size() != want_parts * kv_lora
    {
        return Err(KernelError::InvalidConfig(format!(
            "flash_attn_mla_split_dev: partial buffers sized {}/{}/{}, need {} / {} / {}",
            m_parts.size(),
            l_parts.size(),
            acc_parts.size(),
            want_parts,
            want_parts,
            want_parts * kv_lora
        )));
    }
    let ql_t = q_lat
        .reshape(&[seq_len * n_heads, kv_lora])
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
    let qr_t = q_rope
        .reshape(&[seq_len * n_heads, rope_d])
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
    let pool_elems = pool.size();
    let kl_t = pool
        .reshape(&[pool_elems / kv_lora, kv_lora])
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
    let kr_t = pool
        .reshape(&[pool_elems / rope_d, rope_d])
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
    let out_view = out_base
        .reshape(&[n_out / kv_lora, kv_lora])
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
    let mp_t = m_parts
        .reshape(&[want_parts, 1])
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
    let lp_t = l_parts
        .reshape(&[want_parts, 1])
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
    let ap_t = acc_parts
        .reshape(&[want_parts, kv_lora])
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
    let grid = ((seq_pad / br) * n_heads * n_splits) as u32;
    let _ = unsafe {
        kernels::cutile_flash_attn_heads_paged_mla_split(
            ql_t.clone(),
            qr_t.clone(),
            kl_t.clone(),
            kr_t.clone(),
            kl_t.clone(),
            mp_t.clone(),
            lp_t.clone(),
            ap_t.clone(),
            block_table.clone(),
            kv_len_dev.clone(),
            scale,
            seq_len as i32,
            (seq_pad / br) as i32,
            n_heads as i32,
            1,
            n_heads as i32,
            (pool_d / kv_lora) as i32,
            (pool_d / rope_d) as i32,
            (kv_lora / rope_d) as i32,
            n_splits as i32,
            r_total as i32,
        )
        .generics(vec![
            br.to_string(),
            bc.to_string(),
            kv_lora.to_string(),
            rope_d.to_string(),
        ])
        .grid((grid, 1, 1))
        .async_on(stream)
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
    };
    let _ = unsafe {
        kernels::cutile_fa_mla_combine(
            out_view.clone(),
            mp_t.clone(),
            lp_t.clone(),
            ap_t.clone(),
            n_splits as i32,
            r_total as i32,
        )
        .generics(vec![kv_lora.to_string()])
        .grid(((seq_len * n_heads) as u32, 1, 1))
        .async_on(stream)
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
    };
    Ok(out_base)
}

#[cfg(test)]
mod tests {
    use super::*;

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

    fn zbuf(stream: &Arc<Stream>, n: usize) -> Arc<Tensor<f32>> {
        Arc::new(
            api::zeros::<f32>(&[n])
                .sync_on(stream)
                .map_err(|e| e.to_string())
                .unwrap(),
        )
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

    fn assert_close(got: &[f32], want: &[f32], band: f32, what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        for (i, (g, r)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - r).abs() <= band * (1.0 + r.abs()),
                "{what}[{i}]: gpu={g} cpu={r}"
            );
        }
    }

    fn absorb_ref(
        q_full: &[f32],
        kb: &[f32],
        seq: usize,
        nh: usize,
        q_head_d: usize,
        nope: usize,
        kv_lora: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; seq * nh * kv_lora];
        for t in 0..seq {
            for hd in 0..nh {
                for c in 0..kv_lora {
                    let mut s = 0.0f32;
                    for j in 0..nope {
                        s += q_full[t * nh * q_head_d + hd * q_head_d + j]
                            * kb[hd * kv_lora * nope + c * nope + j];
                    }
                    out[(t * nh + hd) * kv_lora + c] = s;
                }
            }
        }
        out
    }

    fn vproj_ref(
        attn_lat: &[f32],
        vb: &[f32],
        seq: usize,
        nh: usize,
        kv_lora: usize,
        v_head: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; seq * nh * v_head];
        for t in 0..seq {
            for hd in 0..nh {
                for v in 0..v_head {
                    let mut s = 0.0f32;
                    for c in 0..kv_lora {
                        s += attn_lat[(t * nh + hd) * kv_lora + c]
                            * vb[hd * v_head * kv_lora + v * kv_lora + c];
                    }
                    out[t * nh * v_head + hd * v_head + v] = s;
                }
            }
        }
        out
    }

    #[test]
    fn mla_absorb_matches_cpu() {
        let (_d, stream) = dev_stream();
        // seq 13 (non-multiple of BM=16 -- exercises the pad-row
        // masking), 4 heads, q_head_d 192 (nope 128 + rope 64).
        let (seq, nh, nope, rope, kv_lora) = (13usize, 4usize, 128usize, 64usize, 128usize);
        let q_head_d = nope + rope;
        let q_full = rand_vec(seq * nh * q_head_d, 31);
        let kb = rand_vec(nh * kv_lora * nope, 41);
        let want = absorb_ref(&q_full, &kb, seq, nh, q_head_d, nope, kv_lora);
        let got = mla_absorb_dev(
            &up(&stream, &q_full),
            &up(&stream, &kb),
            zbuf(&stream, seq * nh * kv_lora),
            seq,
            nh,
            q_head_d,
            nope,
            kv_lora,
            &stream,
        )
        .unwrap();
        assert_close(&down(&stream, &got), &want, 1e-4, "absorb");
    }

    #[test]
    fn mla_absorb_matches_cpu_m1() {
        let (_d, stream) = dev_stream();
        let (seq, nh, nope, rope, kv_lora) = (1usize, 4usize, 128usize, 64usize, 128usize);
        let q_head_d = nope + rope;
        let q_full = rand_vec(seq * nh * q_head_d, 51);
        let kb = rand_vec(nh * kv_lora * nope, 61);
        let want = absorb_ref(&q_full, &kb, seq, nh, q_head_d, nope, kv_lora);
        let got = mla_absorb_dev(
            &up(&stream, &q_full),
            &up(&stream, &kb),
            zbuf(&stream, seq * nh * kv_lora),
            seq,
            nh,
            q_head_d,
            nope,
            kv_lora,
            &stream,
        )
        .unwrap();
        assert_close(&down(&stream, &got), &want, 1e-4, "absorb m=1");
    }

    #[test]
    fn mla_vproj_matches_cpu() {
        let (_d, stream) = dev_stream();
        let (seq, nh, kv_lora, v_head) = (13usize, 4usize, 128usize, 128usize);
        let x = rand_vec(seq * nh * kv_lora, 71);
        let vb = rand_vec(nh * v_head * kv_lora, 81);
        let want = vproj_ref(&x, &vb, seq, nh, kv_lora, v_head);
        let got = mla_vproj_dev(
            &up(&stream, &x),
            &up(&stream, &vb),
            zbuf(&stream, seq * nh * v_head),
            seq,
            nh,
            kv_lora,
            v_head,
            &stream,
        )
        .unwrap();
        assert_close(&down(&stream, &got), &want, 1e-4, "vproj");
    }

    /// CPU reference for the split-width paged FA: causal attention over
    /// the pool rows [latent || rope || pad], scores = q_lat.k_lat +
    /// q_rope.k_rope, output = P.v_lat (V is the latent prefix of K).
    fn fa_mla_ref(
        q_lat: &[f32],
        q_rope: &[f32],
        pool: &[f32],
        block_table: &[i32],
        seq: usize,
        kv_len: usize,
        cache_offset: usize,
        nh: usize,
        kv_lora: usize,
        rope_d: usize,
        pool_d: usize,
        scale: f32,
    ) -> Vec<f32> {
        let bc = MLA_FA_BC;
        let mut out = vec![0.0f32; seq * nh * kv_lora];
        for t in 0..seq {
            for hd in 0..nh {
                let qr = t * nh + hd;
                let mut scores = vec![f32::NEG_INFINITY; kv_len];
                for i in 0..kv_len {
                    if i > cache_offset + t {
                        continue;
                    }
                    let page = block_table[i / bc] as usize;
                    let pool_row = page * bc + i % bc;
                    let krow = &pool[pool_row * pool_d..(pool_row + 1) * pool_d];
                    let mut s = 0.0f32;
                    for c in 0..kv_lora {
                        s += q_lat[qr * kv_lora + c] * krow[c];
                    }
                    for j in 0..rope_d {
                        s += q_rope[qr * rope_d + j] * krow[kv_lora + j];
                    }
                    scores[i] = s * scale;
                }
                let m = scores[..cache_offset + t + 1]
                    .iter()
                    .copied()
                    .fold(f32::NEG_INFINITY, f32::max);
                let mut denom = 0.0f32;
                let mut acc = vec![0.0f32; kv_lora];
                for i in 0..cache_offset + t + 1 {
                    let p = (scores[i] - m).exp();
                    denom += p;
                    let page = block_table[i / bc] as usize;
                    let pool_row = page * bc + i % bc;
                    let vrow = &pool[pool_row * pool_d..pool_row * pool_d + kv_lora];
                    for c in 0..kv_lora {
                        acc[c] += p * vrow[c];
                    }
                }
                for c in 0..kv_lora {
                    out[qr * kv_lora + c] = acc[c] / denom;
                }
            }
        }
        out
    }

    #[test]
    fn flash_attn_mla_matches_cpu() {
        let (_d, stream) = dev_stream();
        // seq 13 (pad rows in the BR=4 tiling), 4 heads, kv_lora 128,
        // rope 64, pool 256 wide, 20 cached tokens (2 pages + tail) --
        // covers the block-table indirection and the causal boundary.
        let (seq, nh, kv_lora, rope_d, pool_d) = (13usize, 4usize, 128usize, 64usize, 256usize);
        let cache_offset = 7usize;
        let kv_len = cache_offset + seq;
        let scale = 0.08f32;
        let q_lat = rand_vec(seq * nh * kv_lora, 91);
        let q_rope = rand_vec(seq * nh * rope_d, 92);
        let pool = rand_vec(kv_len * pool_d, 93);
        let n_pages = kv_len.div_ceil(MLA_FA_BC);
        let block_table: Vec<i32> = (0..n_pages as i32).collect();
        let bt_dev = up_i32(&stream, &block_table)
            .reshape(&[n_pages, 1])
            .expect("bt reshape");
        let want = fa_mla_ref(
            &q_lat,
            &q_rope,
            &pool,
            &block_table,
            seq,
            kv_len,
            cache_offset,
            nh,
            kv_lora,
            rope_d,
            pool_d,
            scale,
        );
        let got = flash_attn_mla_dev(
            &up(&stream, &q_lat),
            &up(&stream, &q_rope),
            &up(&stream, &pool),
            &bt_dev,
            &up_i32(&stream, &[kv_len as i32]),
            zbuf(&stream, seq * nh * kv_lora),
            seq,
            kv_len,
            nh,
            kv_lora,
            rope_d,
            pool_d,
            scale,
            &stream,
        )
        .unwrap();
        assert_close(&down(&stream, &got), &want, 1e-4, "fa mla");
    }

    #[test]
    fn flash_attn_mla_split_matches_cpu() {
        let (_d, stream) = dev_stream();
        // Prefill-shaped: seq 13 (pad rows in the BR=4 tiling, causal
        // boundaries per q tile), 4 heads, kv 20 (2 pages), S=3 -- the
        // last q tile has only 2 kv tiles so split 2 runs EMPTY (the
        // -inf/0/0 partial path through the combine).
        let (seq, nh, kv_lora, rope_d, pool_d) = (13usize, 4usize, 128usize, 64usize, 256usize);
        let cache_offset = 7usize;
        let kv_len = cache_offset + seq;
        let scale = 0.08f32;
        let splits = 3usize;
        let q_lat = rand_vec(seq * nh * kv_lora, 191);
        let q_rope = rand_vec(seq * nh * rope_d, 192);
        let pool = rand_vec(kv_len * pool_d, 193);
        let n_pages = kv_len.div_ceil(MLA_FA_BC);
        let block_table: Vec<i32> = (0..n_pages as i32).collect();
        let bt_dev = up_i32(&stream, &block_table)
            .reshape(&[n_pages, 1])
            .expect("bt reshape");
        let want = fa_mla_ref(
            &q_lat,
            &q_rope,
            &pool,
            &block_table,
            seq,
            kv_len,
            cache_offset,
            nh,
            kv_lora,
            rope_d,
            pool_d,
            scale,
        );
        let seq_pad = seq.div_ceil(MLA_FA_BR) * MLA_FA_BR;
        let r_total = seq_pad * nh;
        let got = flash_attn_mla_split_dev(
            &up(&stream, &q_lat),
            &up(&stream, &q_rope),
            &up(&stream, &pool),
            &bt_dev,
            &up_i32(&stream, &[kv_len as i32]),
            zbuf(&stream, seq * nh * kv_lora),
            zbuf(&stream, splits * r_total),
            zbuf(&stream, splits * r_total),
            zbuf(&stream, splits * r_total * kv_lora),
            seq,
            kv_len,
            nh,
            kv_lora,
            rope_d,
            pool_d,
            scale,
            splits,
            &stream,
        )
        .unwrap();
        assert_close(&down(&stream, &got), &want, 1e-4, "fa mla split");
    }

    #[test]
    fn flash_attn_mla_split_matches_cpu_decode() {
        let (_d, stream) = dev_stream();
        // Decode-shaped: seq 1 over a 100-token cache (6 pages + tail),
        // S=8 -- 7 kv tiles so split 7 runs empty; the m=1 case the
        // engine routes here.
        let (seq, nh, kv_lora, rope_d, pool_d) = (1usize, 4usize, 128usize, 64usize, 256usize);
        let cache_offset = 99usize;
        let kv_len = cache_offset + seq;
        let scale = 0.08f32;
        let splits = 8usize;
        let q_lat = rand_vec(seq * nh * kv_lora, 291);
        let q_rope = rand_vec(seq * nh * rope_d, 292);
        let pool = rand_vec(kv_len * pool_d, 293);
        let n_pages = kv_len.div_ceil(MLA_FA_BC);
        let block_table: Vec<i32> = (0..n_pages as i32).collect();
        let bt_dev = up_i32(&stream, &block_table)
            .reshape(&[n_pages, 1])
            .expect("bt reshape");
        let want = fa_mla_ref(
            &q_lat,
            &q_rope,
            &pool,
            &block_table,
            seq,
            kv_len,
            cache_offset,
            nh,
            kv_lora,
            rope_d,
            pool_d,
            scale,
        );
        let seq_pad = seq.div_ceil(MLA_FA_BR) * MLA_FA_BR;
        let r_total = seq_pad * nh;
        let got = flash_attn_mla_split_dev(
            &up(&stream, &q_lat),
            &up(&stream, &q_rope),
            &up(&stream, &pool),
            &bt_dev,
            &up_i32(&stream, &[kv_len as i32]),
            zbuf(&stream, seq * nh * kv_lora),
            zbuf(&stream, splits * r_total),
            zbuf(&stream, splits * r_total),
            zbuf(&stream, splits * r_total * kv_lora),
            seq,
            kv_len,
            nh,
            kv_lora,
            rope_d,
            pool_d,
            scale,
            splits,
            &stream,
        )
        .unwrap();
        assert_close(&down(&stream, &got), &want, 1e-4, "fa mla split decode");
    }

    fn up_i32(stream: &Arc<Stream>, v: &[i32]) -> Arc<Tensor<i32>> {
        api::copy_host_vec_to_device(&Arc::new(v.to_vec()))
            .sync_on(stream)
            .map_err(|e| e.to_string())
            .unwrap()
            .into()
    }
}
