//! GPU gated-DeltaNet (GDN) op chain -- the device twin of the validated
//! host sublayer (`engine/src/deltanet_host.rs`, itself copied op-for-op
//! from the CPU hybrid forward, ppl-gated 2026-11-28).
//!
//! Ops: conv1d(+bias, with history) -> SiLU + GQA round-robin split +
//! per-head L2 norm -> beta/alpha gates -> the delta-rule recurrence ->
//! per-head RMSNorm + z-gating. The projections (qkv/in_proj, gate,
//! beta/alpha, out_proj) run through the engine's standard GEMM
//! machinery and are NOT here.
//!
//! KEY STRUCTURE (the reason this fits the cutile tile DSL): the
//! delta-rule recurrence is ROW-PARALLEL. With the state stored as
//! S[h][j][i] (CPU layout, `state[h*d2 + j*hd + i]`), every output row j
//! of head h evolves independently:
//!   S_j <- S_j * decay;  delta_j = beta*(v_j - <S_j, k>);
//!   S_j <- S_j + k*delta_j;  out_j = <S_j, q> * scale
//! so one program per (head, j) runs the whole token loop with NO
//! cross-program communication. The per-token output scalar is folded
//! into a [M]-tile accumulator via select(iota == t) and stored once
//! (transposed [dn_dim, M] layout) -- cutile infers the launch grid
//! from output partitions and rejects mismatches, so the recurrence's
//! two outputs (state: [HD]-tiles x dn_dim, out_t: [M]-tiles x dn_dim)
//! share the grid dn_dim exactly.
//!
//! Numerics vs the CPU reference (`kernels/src/deltanet.rs`): all
//! elementwise ops match op-for-op; the three dot products use the
//! cutile reduce_sum tree order where the CPU sums sequentially
//! (bounded ~1e-6 relative -- probe-gated at 1e-5, the standing rule).
//! m=1 and chunked m>1 runs of the SAME kernel are bit-identical (the
//! per-token arithmetic does not depend on m).

use std::sync::Arc;

use crate::{KernelError, Result};
use cuda_core::Stream;
use cutile::api;
use cutile::prelude::{DeviceOp, TileKernel, ToHostVec};
use cutile::tensor::{IntoPartition, Reshape, Tensor};

fn next_pow2(x: usize) -> usize {
    if x <= 1 {
        return 1;
    }
    1usize << (usize::BITS - (x - 1).leading_zeros()) as usize
}

// ---------------------------------------------------------------------------
// CPU reference ops (the deltanet_host semantics, shared by the probes so
// the GPU kernels and the production host code run the exact same sequence).
// ---------------------------------------------------------------------------

/// beta = sigmoid(beta_raw); alpha = softplus(alpha_raw + dt_bias) * ssm_a.
pub fn gdn_gates_ref(
    alpha_raw: &[f32],
    beta_raw: &[f32],
    dt_bias: &[f32],
    a_log: &[f32],
    m: usize,
    heads: usize,
    row_stride: usize,
    alpha_off: usize,
    beta_off: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut alpha_g = vec![0.0f32; m * heads];
    let mut beta_g = vec![0.0f32; m * heads];
    for t in 0..m {
        for hd in 0..heads {
            let idx = t * heads + hd;
            let b = beta_raw[t * row_stride + beta_off + hd];
            let a = alpha_raw[t * row_stride + alpha_off + hd];
            let dtb = dt_bias.get(hd).copied().unwrap_or(0.0);
            let sa = a_log.get(hd).copied().unwrap_or(-1.0);
            beta_g[idx] = 1.0 / (1.0 + (-b).exp());
            alpha_g[idx] = (1.0 + (a + dtb).exp()).ln() * sa;
        }
    }
    (alpha_g, beta_g)
}

/// conv1d with history (the deltanet_host conv block): x is the projection
/// output ([m, proj_cols], conv input = the first conv_dim columns),
/// conv_w is [conv_dim, K] ch-major (the GGUF layout), hist is
/// [(K-1), conv_dim].
pub fn gdn_conv_ref(
    x: &[f32],
    proj_cols: usize,
    conv_w: &[f32],
    bias: &[f32],
    hist: &[f32],
    m: usize,
    conv_dim: usize,
    kernel_size: usize,
) -> Vec<f32> {
    let history = kernel_size - 1;
    let mut out = vec![0.0f32; m * conv_dim];
    for ch in 0..conv_dim {
        for t in 0..m {
            let mut s = 0.0f32;
            for ki in 0..kernel_size {
                let src_t = t as isize - (kernel_size as isize - 1 - ki as isize);
                if src_t >= 0 {
                    s += x[src_t as usize * proj_cols + ch] * conv_w[ch * kernel_size + ki];
                } else {
                    let hist_t = (history as isize + src_t) as usize;
                    s += hist[hist_t * conv_dim + ch] * conv_w[ch * kernel_size + ki];
                }
            }
            if let Some(b) = bias.get(ch) {
                s += b;
            }
            out[t * conv_dim + ch] = s;
        }
    }
    out
}

/// New history = last (K-1) rows of [hist || x-conv-prefix].
pub fn gdn_hist_update_ref(
    x: &[f32],
    proj_cols: usize,
    hist: &[f32],
    m: usize,
    conv_dim: usize,
    kernel_size: usize,
) -> Vec<f32> {
    let history = kernel_size - 1;
    let mut out = vec![0.0f32; history * conv_dim];
    for r in 0..history {
        let src = m + r; // combined index: hist rows then x rows
        for ch in 0..conv_dim {
            out[r * conv_dim + ch] = if src >= history {
                x[(src - history) * proj_cols + ch]
            } else {
                hist[src * conv_dim + ch]
            };
        }
    }
    out
}

/// SiLU + split + GQA round-robin repeat + per-head L2 norm
/// (the deltanet_host post-conv block).
pub fn gdn_post_conv_ref(
    conv: &[f32],
    m: usize,
    heads: usize,
    nk_heads: usize,
    hd: usize,
    conv_dim: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let dn_dim = heads * hd;
    let mut q = vec![0.0f32; m * dn_dim];
    let mut k = vec![0.0f32; m * dn_dim];
    let mut v = vec![0.0f32; m * dn_dim];
    let silu = |x: f32| x / (1.0 + (-x).exp());
    for t in 0..m {
        let src = &conv[t * conv_dim..(t + 1) * conv_dim];
        for vh in 0..heads {
            let kh = vh % nk_heads;
            let q_src = kh * hd;
            let k_src = nk_heads * hd + kh * hd;
            let v_src = 2 * nk_heads * hd + vh * hd;
            let off = t * dn_dim + vh * hd;
            q[off..off + hd].copy_from_slice(&src[q_src..q_src + hd]);
            k[off..off + hd].copy_from_slice(&src[k_src..k_src + hd]);
            v[off..off + hd].copy_from_slice(&src[v_src..v_src + hd]);
            for slice in [&mut q[..], &mut k[..]] {
                let s = &mut slice[off..off + hd];
                for x in s.iter_mut() {
                    *x = silu(*x);
                }
                let norm = s.iter().map(|x| x * x).sum::<f32>().sqrt().max(eps);
                for x in s.iter_mut() {
                    *x /= norm;
                }
            }
            for x in v[off..off + hd].iter_mut() {
                *x = silu(*x);
            }
        }
    }
    (q, k, v)
}

/// Per-head RMSNorm (shared [hd] weight) + SiLU z-gating. `dn_out_t` is the
/// TRANSPOSED recurrence output [dn_dim, m]; `z` is the gate tensor
/// ([m, z_cols], z slice at column z_off_elems).
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_norm_z_ref(
    dn_out_t: &[f32],
    z: &[f32],
    z_cols: usize,
    z_off_elems: usize,
    norm_w: &[f32],
    m: usize,
    heads: usize,
    hd: usize,
    eps: f32,
    v_nk: usize,
    v_rep: usize,
) -> Vec<f32> {
    let dn_dim = heads * hd;
    let m_pad = next_pow2(m.max(1));
    // Pass 1: per-head RMSNorm + z-gating in TILED order.
    let mut tiled = vec![0.0f32; m * dn_dim];
    for t in 0..m {
        for h in 0..heads {
            let off = t * dn_dim + h * hd;
            for j in 0..hd {
                tiled[off + j] = dn_out_t[(h * hd + j) * m_pad + t];
            }
            let sum: f32 = tiled[off..off + hd].iter().map(|x| x * x).sum();
            let scale = 1.0 / (sum / hd as f32 + eps).sqrt();
            for j in 0..hd {
                tiled[off + j] = tiled[off + j] * scale * norm_w[j];
                let zv = z[t * z_cols + z_off_elems + h * hd + j];
                let z_silu = zv / (1.0 + (-zv).exp());
                tiled[off + j] *= z_silu;
            }
        }
    }
    // Pass 2: tiled -> grouped v-head permutation (perm_gdn_v): the head
    // slice for tiled position h = r*nk + k lands at grouped position
    // g = k*rep + r (identity when nk == heads).
    let mut out = vec![0.0f32; m * dn_dim];
    for t in 0..m {
        for h in 0..heads {
            let r = h / v_nk;
            let k = h % v_nk;
            let gpos = k * v_rep + r;
            out[t * dn_dim + gpos * hd..t * dn_dim + (gpos + 1) * hd]
                .copy_from_slice(&tiled[t * dn_dim + h * hd..t * dn_dim + (h + 1) * hd]);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// cuTile kernels
// ---------------------------------------------------------------------------

#[cutile::module]
pub mod kernels {
    use cutile::core::*;
    use cutile::tileir::*;

    /// beta = sigmoid(beta_raw), alpha = softplus(a + dt_bias) * ssm_a.
    /// Grid: m*heads programs over [1]-tiles. `row_stride`/`*_off` express
    /// both weight forms (separate [m, heads] tensors, or one fused
    /// [m, 2*heads] beta_alpha GEMM output).
    #[cutile::entry()]
    pub fn gdn_gates(
        alpha_out: &mut Tensor<f32, { [1] }>,
        beta_out: &mut Tensor<f32, { [1] }>,
        alpha_raw: &Tensor<f32, { [-1] }>,
        beta_raw: &Tensor<f32, { [-1] }>,
        dt_bias: &Tensor<f32, { [-1] }>,
        a_log: &Tensor<f32, { [-1] }>,
        row_stride: i32,
        alpha_off: i32,
        beta_off: i32,
        heads: i32,
    ) {
        let pid = program_id(0);
        let t = pid / heads;
        let hd = pid % heads;
        let one = shape![1];
        let ar: Tile<f32, { [1] }> = alpha_raw
            .partition(one)
            .load([t * row_stride + alpha_off + hd]);
        let br: Tile<f32, { [1] }> = beta_raw
            .partition(one)
            .load([t * row_stride + beta_off + hd]);
        let dtb: Tile<f32, { [1] }> = dt_bias.partition(one).load([hd]);
        let sa: Tile<f32, { [1] }> = a_log.partition(one).load([hd]);
        let pos1: Tile<f32, { [1] }> = broadcast_scalar(1.0_f32, one);
        let neg1: Tile<f32, { [1] }> = broadcast_scalar(-1.0_f32, one);
        let sig: Tile<f32, { [1] }> = pos1 / (pos1 + exp(br * neg1));
        let sp: Tile<f32, { [1] }> = log(pos1 + exp(ar + dtb)) * sa;
        beta_out.store(sig);
        alpha_out.store(sp);
    }

    /// conv1d (+ bias) over the conv-input prefix of the projection output
    /// `x` ([m, proj_cols]); history rows come from `hist`
    /// ([(K-1), conv_dim]). `w` is TRANSPOSED at upload to [K, conv_dim]
    /// so each (ki, channel-tile) load is contiguous. Grid: m * conv_dim/C
    /// programs over [C]-tiles.
    #[cutile::entry()]
    pub fn gdn_conv<const C: i32>(
        out: &mut Tensor<f32, { [C] }>,
        x: &Tensor<f32, { [-1] }>,
        w: &Tensor<f32, { [-1] }>,
        hist: &Tensor<f32, { [-1] }>,
        bias: &Tensor<f32, { [-1] }>,
        m: i32,
        x_cpc: i32,
        cpc: i32,
        hist_rows: i32,
        ks: i32,
    ) {
        let pid = program_id(0);
        let t = pid / cpc;
        let c = pid % cpc;
        let zero: Tile<f32, { [C] }> = constant(0.0_f32, shape![C]);
        let mut acc: Tile<f32, { [C] }> = zero;
        let mut ki: i32 = 0;
        while ki < ks {
            let src_t = t - (hist_rows - ki);
            let xt: Tile<f32, { [C] }> = if src_t >= 0 {
                x.partition(shape![C]).load([src_t * x_cpc + c])
            } else {
                hist.partition(shape![C])
                    .load([(hist_rows + src_t) * cpc + c])
            };
            let wt: Tile<f32, { [C] }> = w.partition(shape![C]).load([ki * cpc + c]);
            acc = acc + xt * wt;
            ki = ki + 1;
        }
        let bt: Tile<f32, { [C] }> = bias.partition(shape![C]).load([c]);
        out.store(acc + bt);
    }

    /// history roll: hist_out[r] = row (m + r) of [hist_in || x-prefix]
    /// (the LAST K-1 rows of the combined stream). hist_in and hist_out
    /// MUST be distinct buffers (ping-pong). Grid: (K-1) * cpc.
    #[cutile::entry()]
    pub fn gdn_hist_update<const C: i32>(
        hist_out: &mut Tensor<f32, { [C] }>,
        x: &Tensor<f32, { [-1] }>,
        hist_in: &Tensor<f32, { [-1] }>,
        m: i32,
        x_cpc: i32,
        cpc: i32,
        hist_rows: i32,
    ) {
        let pid = program_id(0);
        let r = pid / cpc;
        let c = pid % cpc;
        let src = m + r;
        let tile: Tile<f32, { [C] }> = if src >= hist_rows {
            x.partition(shape![C]).load([(src - hist_rows) * x_cpc + c])
        } else {
            hist_in.partition(shape![C]).load([src * cpc + c])
        };
        hist_out.store(tile);
    }

    /// SiLU + GQA round-robin split + per-head L2 norm from the conv
    /// output. Grid: m*heads programs over [HD]-tiles. `nk` = key heads
    /// (round-robin source), `cpc` = conv_dim / HD.
    #[cutile::entry()]
    pub fn gdn_post_conv<const HD: i32>(
        q_out: &mut Tensor<f32, { [HD] }>,
        k_out: &mut Tensor<f32, { [HD] }>,
        v_out: &mut Tensor<f32, { [HD] }>,
        conv: &Tensor<f32, { [-1] }>,
        eps: f32,
        heads: i32,
        nk: i32,
        cpc: i32,
    ) {
        let pid = program_id(0);
        let t = pid / heads;
        let vh = pid % heads;
        let kh = vh % nk;
        let qt: Tile<f32, { [HD] }> = conv.partition(shape![HD]).load([t * cpc + kh]);
        let kt: Tile<f32, { [HD] }> = conv.partition(shape![HD]).load([t * cpc + nk + kh]);
        let vt: Tile<f32, { [HD] }> = conv.partition(shape![HD]).load([t * cpc + 2 * nk + vh]);
        let one: Tile<f32, { [HD] }> = broadcast_scalar(1.0_f32, shape![HD]);
        let neg1: Tile<f32, { [HD] }> = broadcast_scalar(-1.0_f32, shape![HD]);
        let q_s: Tile<f32, { [HD] }> = qt * (one / (one + exp(qt * neg1)));
        let k_s: Tile<f32, { [HD] }> = kt * (one / (one + exp(kt * neg1)));
        let v_s: Tile<f32, { [HD] }> = vt * (one / (one + exp(vt * neg1)));
        // Norm math in [1]-tiles (rank-0 tile ops are not supported by
        // the JIT -- the rmsnorm_fused pattern).
        let sq_q0: Tile<f32, { [] }> = reduce_sum(q_s * q_s, 0i32);
        let sq_q: Tile<f32, { [1] }> = sq_q0.reshape(shape![1]);
        let nq: Tile<f32, { [1] }> = max_tile(
            sqrt(sq_q, rounding::NearestEven, ftz::Disabled),
            broadcast_scalar(eps, shape![1]),
        );
        let sq_k0: Tile<f32, { [] }> = reduce_sum(k_s * k_s, 0i32);
        let sq_k: Tile<f32, { [1] }> = sq_k0.reshape(shape![1]);
        let nk_: Tile<f32, { [1] }> = max_tile(
            sqrt(sq_k, rounding::NearestEven, ftz::Disabled),
            broadcast_scalar(eps, shape![1]),
        );
        q_out.store(q_s / broadcast_scalar(tile_to_scalar(reduce_sum(nq, 0i32)), shape![HD]));
        k_out.store(k_s / broadcast_scalar(tile_to_scalar(reduce_sum(nk_, 0i32)), shape![HD]));
        v_out.store(v_s);
    }

    /// The delta-rule recurrence (row-parallel -- see the module doc).
    /// Grid: dn_dim = heads*HD programs. `state` is read+written in place
    /// at the program's own [HD] tile (row j of head h). `out_t` receives
    /// the TRANSPOSED outputs [dn_dim, M] (one [M] tile per program, token
    /// t's scalar folded in via select(iota == t)); M is a power of two
    /// >= m (recompiled per distinct M -- in practice {1, 512, ragged
    /// tails}). alpha/beta are the PRE-COMPUTED gates ([m, heads]):
    /// decay = exp(alpha), beta used directly (the ssm_a == 1.0 sentinel
    /// of the CPU recurrent API).
    #[cutile::entry()]
    pub fn gdn_recurrent<const HD: i32, const M: i32>(
        state: &mut Tensor<f32, { [HD] }>,
        out_t: &mut Tensor<f32, { [M] }>,
        q: &Tensor<f32, { [-1] }>,
        k: &Tensor<f32, { [-1] }>,
        v: &Tensor<f32, { [-1] }>,
        alpha: &Tensor<f32, { [-1] }>,
        beta: &Tensor<f32, { [-1] }>,
        m: i32,
        heads: i32,
        hd: i32,
        dn_dim: i32,
        scale: f32,
    ) {
        let p = program_id(0);
        let h = p / hd;
        let mut s: Tile<f32, { [HD] }> = state.load();
        let mut acc: Tile<f32, { [M] }> = constant(0.0_f32, shape![M]);
        let mut t: i32 = 0;
        while t < m {
            let a_t: Tile<f32, { [1] }> = alpha.partition(shape![1]).load([t * heads + h]);
            let b_t: Tile<f32, { [1] }> = beta.partition(shape![1]).load([t * heads + h]);
            let decay: Tile<f32, { [1] }> = exp(a_t);
            let k_t: Tile<f32, { [HD] }> = k.partition(shape![HD]).load([t * heads + h]);
            let v_j: Tile<f32, { [1] }> = v.partition(shape![1]).load([t * dn_dim + p]);
            s = s * decay.broadcast(shape![HD]);
            let ret0: Tile<f32, { [] }> = reduce_sum(s * k_t, 0i32);
            let retrieved: Tile<f32, { [1] }> = ret0.reshape(shape![1]);
            let d: Tile<f32, { [1] }> = b_t * (v_j - retrieved);
            s = s + k_t * d.broadcast(shape![HD]);
            let q_t: Tile<f32, { [HD] }> = q.partition(shape![HD]).load([t * heads + h]);
            let o0: Tile<f32, { [] }> = reduce_sum(s * q_t, 0i32);
            let o: Tile<f32, { [1] }> = o0.reshape(shape![1]) * broadcast_scalar(scale, shape![1]);
            let idx: Tile<i32, { [M] }> = iota(shape![M]);
            let mask: Tile<bool, { [M] }> = eq_tile(idx, broadcast_scalar(t, shape![M]));
            acc = select(mask, o.broadcast(shape![M]), acc);
            t = t + 1;
        }
        state.store(s);
        out_t.store(acc);
    }

    /// Per-head RMSNorm (shared [HD] weight) + SiLU z-gating, reading the
    /// transposed recurrence output through a rank-2 [-1, 1] gather view
    /// (the paged_gather workaround: rank-1 gather views fail to JIT).
    /// Grid: m*heads programs over [HD]-tiles.
    ///
    /// `nk`/`rep` express the prism.hadamard GDN v-head tiled->grouped
    /// permutation (the host bridge's `perm_gdn_v`, applied to the
    /// out_proj operand): program pid is the GROUPED v-head position
    /// g = k*rep + r; its head slice (dn_out_t gather AND the z gate)
    /// is read from the TILED position h = r*nk + k. nk == heads
    /// (rep == 1) is the identity.
    #[cutile::entry()]
    pub unsafe fn gdn_norm_z<const HD: i32, const M: i32>(
        out: &mut Tensor<f32, { [HD] }>,
        dn_out_t: &Tensor<f32, { [-1, 1] }>,
        z: &Tensor<f32, { [-1] }>,
        norm_w: &Tensor<f32, { [-1] }>,
        eps: f32,
        inv_hd: f32,
        heads: i32,
        hd: i32,
        m_pad: i32,
        nk: i32,
        rep: i32,
        z_cpc: i32,
        z_off: i32,
    ) {
        let pid = program_id(0);
        let t = pid / heads;
        let g = pid % heads;
        // grouped -> tiled v-head position (g = k*rep + r)
        let k = g / rep;
        let r = g % rep;
        let h = r * nk + k;
        let base: Tile<i32, { [HD] }> = broadcast_scalar(h * hd, shape![HD]);
        let idxs: Tile<i32, { [HD] }> = (iota(shape![HD]) + base)
            * broadcast_scalar(m_pad, shape![HD])
            + broadcast_scalar(t, shape![HD]);
        let view: GatherScatterView<f32, { [HD, 1] }, 0> =
            make_gather_scatter_view(dn_out_t, shape![HD, 1], padding::None);
        let (tile2, _): (Tile<f32, { [HD, 1] }>, Token) = load_view_raw(
            &view,
            (idxs, 0i32),
            None,
            ordering::Weak,
            scope::Device,
            tma::Disabled,
            None,
            [false, false],
            shape![HD, 1],
        );
        let x: Tile<f32, { [HD] }> = tile2.reshape(shape![HD]);
        let sum0: Tile<f32, { [] }> = reduce_sum(x * x, 0i32);
        let sum1: Tile<f32, { [1] }> = sum0.reshape(shape![1]);
        let me: Tile<f32, { [1] }> =
            sum1 * broadcast_scalar(inv_hd, shape![1]) + broadcast_scalar(eps, shape![1]);
        let sc: Tile<f32, { [1] }> = rsqrt(me, ftz::Disabled);
        let w: Tile<f32, { [HD] }> = norm_w.partition(shape![HD]).load([0i32]);
        let nx: Tile<f32, { [HD] }> =
            x * broadcast_scalar(tile_to_scalar(reduce_sum(sc, 0i32)), shape![HD]) * w;
        let zt: Tile<f32, { [HD] }> = z.partition(shape![HD]).load([t * z_cpc + z_off + h]);
        let one: Tile<f32, { [HD] }> = broadcast_scalar(1.0_f32, shape![HD]);
        let neg1: Tile<f32, { [HD] }> = broadcast_scalar(-1.0_f32, shape![HD]);
        let z_s: Tile<f32, { [HD] }> = zt * (one / (one + exp(zt * neg1)));
        out.store(nx * z_s);
    }

    /// Qwen4 twin of [`gdn_norm_z`]: the z gate is a plain SIGMOID
    /// (qwen4's gdn_sigmoid_z; qwen35 multiplies by silu(z)). Same
    /// geometry/params otherwise.
    #[cutile::entry()]
    pub unsafe fn gdn_norm_z_sig<const HD: i32, const M: i32>(
        out: &mut Tensor<f32, { [HD] }>,
        dn_out_t: &Tensor<f32, { [-1, 1] }>,
        z: &Tensor<f32, { [-1] }>,
        norm_w: &Tensor<f32, { [-1] }>,
        eps: f32,
        inv_hd: f32,
        heads: i32,
        hd: i32,
        m_pad: i32,
        nk: i32,
        rep: i32,
        z_cpc: i32,
        z_off: i32,
    ) {
        let pid = program_id(0);
        let t = pid / heads;
        let g = pid % heads;
        let k = g / rep;
        let r = g % rep;
        let h = r * nk + k;
        let base: Tile<i32, { [HD] }> = broadcast_scalar(h * hd, shape![HD]);
        let idxs: Tile<i32, { [HD] }> = (iota(shape![HD]) + base)
            * broadcast_scalar(m_pad, shape![HD])
            + broadcast_scalar(t, shape![HD]);
        let view: GatherScatterView<f32, { [HD, 1] }, 0> =
            make_gather_scatter_view(dn_out_t, shape![HD, 1], padding::None);
        let (tile2, _): (Tile<f32, { [HD, 1] }>, Token) = load_view_raw(
            &view,
            (idxs, 0i32),
            None,
            ordering::Weak,
            scope::Device,
            tma::Disabled,
            None,
            [false, false],
            shape![HD, 1],
        );
        let x: Tile<f32, { [HD] }> = tile2.reshape(shape![HD]);
        let sum0: Tile<f32, { [] }> = reduce_sum(x * x, 0i32);
        let sum1: Tile<f32, { [1] }> = sum0.reshape(shape![1]);
        let me: Tile<f32, { [1] }> =
            sum1 * broadcast_scalar(inv_hd, shape![1]) + broadcast_scalar(eps, shape![1]);
        let sc: Tile<f32, { [1] }> = rsqrt(me, ftz::Disabled);
        let w: Tile<f32, { [HD] }> = norm_w.partition(shape![HD]).load([0i32]);
        let nx: Tile<f32, { [HD] }> =
            x * broadcast_scalar(tile_to_scalar(reduce_sum(sc, 0i32)), shape![HD]) * w;
        let zt: Tile<f32, { [HD] }> = z.partition(shape![HD]).load([t * z_cpc + z_off + h]);
        let one: Tile<f32, { [HD] }> = broadcast_scalar(1.0_f32, shape![HD]);
        let neg1: Tile<f32, { [HD] }> = broadcast_scalar(-1.0_f32, shape![HD]);
        let z_s: Tile<f32, { [HD] }> = one / (one + exp(zt * neg1));
        out.store(nx * z_s);
    }
}

// ---------------------------------------------------------------------------
// Host launchers
// ---------------------------------------------------------------------------

/// Launcher with a pooled-output buffer pool whose SIZE CLASSES ARE THE
/// pow2 LADDER of the request (issue #24, the qwen4oom round's
/// ragged-prefill-m follow-up): a request for n pops a next_pow2(n)-sized
/// OWNING anchor and hands out a non-owning [n] view of it (cutile infers
/// the launch grid from the output partition and reshape cannot shrink,
/// so the view wraps the anchor's pointer -- the grid comes from the [n]
/// view, never the anchor, preserving the CutileHadamard lesson). Ragged
/// prefill m collapses onto the ladder rungs: retained classes are
/// bounded by the rung count, not the distinct-m count. Single-stream
/// discipline: a pooled buffer is reused only after every consumer
/// launch on the shared stream, so reuse is ordered by the stream (the
/// gemm-slot pattern).
pub struct CutileDeltaNet {
    /// Size-keyed buffer STACK (LIFO). The old single-entry map dropped
    /// same-size puts (insert replaces) -- q/k/v and alpha/beta share sizes,
    /// so every step re-allocated 3-4 buffers and no address was ever stable
    /// across steps (fatal under CUDA-graph capture, which bakes addresses).
    /// A stack keeps every put: the take/put sequence of a deterministic
    /// decode step cycles the same buffer set, so addresses stabilize after
    /// the first step. The stack entries are the OWNING class-sized
    /// anchors; the handed-out buffers are [n] views of them.
    bufs: std::cell::RefCell<std::collections::HashMap<usize, Vec<Tensor<f32>>>>,
    /// In-flight anchors keyed by the handed-out view's device pointer:
    /// `ret` recovers the owner and pushes it back onto its class stack.
    /// A pointer absent here on put is a capture-path raw view (never
    /// freed, never re-pooled) or a foreign tensor -- dropped either way
    /// (`ret` is an ownership transfer).
    in_use: std::cell::RefCell<std::collections::HashMap<usize, Tensor<f32>>>,
}

unsafe impl Send for CutileDeltaNet {}
unsafe impl Sync for CutileDeltaNet {}

impl Default for CutileDeltaNet {
    fn default() -> Self {
        Self::new()
    }
}

impl CutileDeltaNet {
    pub fn new() -> Self {
        Self {
            bufs: std::cell::RefCell::new(std::collections::HashMap::new()),
            in_use: std::cell::RefCell::new(std::collections::HashMap::new()),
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
                        "gdn",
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
                    crate::pool_poison::poison_fill("gdn", "raw", n, ptr, stream);
                    crate::pool_dbg::log(
                        "gdn",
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
                if std::env::var("TEMPURA_GDN_BUF_DEBUG").is_ok() {
                    eprintln!("[gdn-buf] MISS n={n} (stack empty)");
                }
                (
                    api::zeros::<f32>(&[class]).sync_on(stream).map_err(err)?,
                    "fresh",
                )
            }
        };
        let ptr = owner.device_pointer().cu_deviceptr();
        crate::pool_poison::poison_fill("gdn", kind, n, ptr, stream);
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
                    "gdn",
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
                    "gdn pool: take_buf stale-insert at ptr {ptr:#x} (n={n}) -- the in-flight anchor would be dropped mid-use; pool protocol violation"
                );
            }
            iu.insert(ptr as usize, owner);
        }
        crate::pool_dbg::log(
            "gdn",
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
                "gdn",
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
                crate::pool_dbg::log("gdn", "put-hit (owner recovered+pooled)", ptr, n, at);
                let class = owner.size();
                self.bufs
                    .borrow_mut()
                    .entry(class)
                    .or_default()
                    .push(owner);
            }
            None => {
                crate::pool_dbg::log(
                    "gdn",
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

    /// Largest power-of-two channel tile dividing `conv_dim` (and the
    /// projection width), capped at 128.
    pub fn conv_tile(proj_cols: usize, conv_dim: usize) -> usize {
        let mut c = 128usize;
        while c > 16 && (proj_cols % c != 0 || conv_dim % c != 0) {
            c /= 2;
        }
        c
    }

    /// beta/alpha gates. Returns (alpha_g, beta_g) as [m*heads] pooled
    /// tensors.
    #[allow(clippy::too_many_arguments)]
    pub fn gates(
        &self,
        stream: &Arc<Stream>,
        alpha_raw: &Arc<Tensor<f32>>,
        beta_raw: &Arc<Tensor<f32>>,
        dt_bias: &Arc<Tensor<f32>>,
        a_log: &Arc<Tensor<f32>>,
        m: usize,
        heads: usize,
        row_stride: usize,
        alpha_off: usize,
        beta_off: usize,
    ) -> Result<(Tensor<f32>, Tensor<f32>)> {
        let n = m * heads;
        let a_out = self.take_buf(stream, n)?;
        let b_out = self.take_buf(stream, n)?;
        let (a_part, b_part, ar, br, dtb, al, _, _, _, _) = unsafe {
            kernels::gdn_gates(
                a_out.partition([1]),
                b_out.partition([1]),
                flat(alpha_raw)?,
                flat(beta_raw)?,
                dt_bias.clone(),
                a_log.clone(),
                row_stride as i32,
                alpha_off as i32,
                beta_off as i32,
                heads as i32,
            )
            .async_on(stream)
            .map_err(err)?
        };
        let _ = (ar, br, dtb, al);
        Ok((a_part.unpartition(), b_part.unpartition()))
    }

    /// conv1d (+bias, with history). `x` is the projection output
    /// ([m, proj_cols]); returns conv_out [m*conv_dim] (pooled).
    #[allow(clippy::too_many_arguments)]
    pub fn conv(
        &self,
        stream: &Arc<Stream>,
        x: &Arc<Tensor<f32>>,
        w_t: &Arc<Tensor<f32>>,
        hist: &Arc<Tensor<f32>>,
        bias: &Arc<Tensor<f32>>,
        m: usize,
        proj_cols: usize,
        conv_dim: usize,
        kernel_size: usize,
    ) -> Result<Tensor<f32>> {
        let c = Self::conv_tile(proj_cols, conv_dim);
        let out = self.take_buf(stream, m * conv_dim)?;
        let (out_part, _x, _w, _h, _b, _, _, _, _, _) = unsafe {
            kernels::gdn_conv(
                out.partition([c]),
                flat(x)?,
                w_t.clone(),
                hist.clone(),
                bias.clone(),
                m as i32,
                (proj_cols / c) as i32,
                (conv_dim / c) as i32,
                (kernel_size - 1) as i32,
                kernel_size as i32,
            )
            .generics(vec![c.to_string()])
            .async_on(stream)
            .map_err(err)?
        };
        Ok(out_part.unpartition())
    }

    /// history roll INTO a caller-owned buffer (the engine's per-layer
    /// ping-pong pair -- no allocation on the decode path). Returns the
    /// buffer back.
    pub fn hist_update(
        &self,
        stream: &Arc<Stream>,
        out: Tensor<f32>,
        x: &Arc<Tensor<f32>>,
        hist_in: &Arc<Tensor<f32>>,
        m: usize,
        proj_cols: usize,
        conv_dim: usize,
        kernel_size: usize,
    ) -> Result<Tensor<f32>> {
        let c = Self::conv_tile(proj_cols, conv_dim);
        let hist_rows = kernel_size - 1;
        debug_assert_eq!(out.size(), hist_rows * conv_dim);
        let (out_part, _x, _h, _, _, _, _) = unsafe {
            kernels::gdn_hist_update(
                out.partition([c]),
                flat(x)?,
                hist_in.clone(),
                m as i32,
                (proj_cols / c) as i32,
                (conv_dim / c) as i32,
                hist_rows as i32,
            )
            .generics(vec![c.to_string()])
            .async_on(stream)
            .map_err(err)?
        };
        Ok(out_part.unpartition())
    }

    /// SiLU + split + L2 norm. Returns (q, k, v) each [m*dn_dim] (pooled).
    #[allow(clippy::too_many_arguments)]
    pub fn post_conv(
        &self,
        stream: &Arc<Stream>,
        conv_out: Tensor<f32>,
        m: usize,
        heads: usize,
        nk_heads: usize,
        hd: usize,
        conv_dim: usize,
        eps: f32,
    ) -> Result<(Tensor<f32>, Tensor<f32>, Tensor<f32>)> {
        let n = m * heads * hd;
        let q_out = self.take_buf(stream, n)?;
        let k_out = self.take_buf(stream, n)?;
        let v_out = self.take_buf(stream, n)?;
        let (q_part, k_part, v_part, conv_back, _, _, _, _) = unsafe {
            kernels::gdn_post_conv(
                q_out.partition([hd]),
                k_out.partition([hd]),
                v_out.partition([hd]),
                Arc::new(conv_out.reshape(&[m * conv_dim]).map_err(err)?),
                eps,
                heads as i32,
                nk_heads as i32,
                (conv_dim / hd) as i32,
            )
            .generics(vec![hd.to_string()])
            .async_on(stream)
            .map_err(err)?
        };
        let conv_back = Arc::try_unwrap(conv_back).expect("gdn_post_conv: conv Arc reclaim");
        self.put_buf(m * conv_dim, conv_back);
        Ok((
            q_part.unpartition(),
            k_part.unpartition(),
            v_part.unpartition(),
        ))
    }

    /// The recurrence: `state` ([heads*hd*hd]) is updated IN PLACE and
    /// returned alongside the transposed output [dn_dim * M] (pooled --
    /// return it via [`Self::recurrent_ret`] once consumed). q/k/v and
    /// the gates are recovered into the pool.
    #[allow(clippy::too_many_arguments)]
    pub fn recurrent(
        &self,
        stream: &Arc<Stream>,
        state: Tensor<f32>,
        q: Tensor<f32>,
        k: Tensor<f32>,
        v: Tensor<f32>,
        alpha_g: Tensor<f32>,
        beta_g: Tensor<f32>,
        m: usize,
        heads: usize,
        hd: usize,
    ) -> Result<(Tensor<f32>, Tensor<f32>)> {
        let dn_dim = heads * hd;
        let m_pad = next_pow2(m.max(1));
        let out_t = self.take_buf(stream, dn_dim * m_pad)?;
        let (state_part, out_part, q, k, v, a, b, _, _, _, _, _) = unsafe {
            kernels::gdn_recurrent(
                state.partition([hd]),
                out_t.partition([m_pad]),
                Arc::new(q),
                Arc::new(k),
                Arc::new(v),
                Arc::new(alpha_g),
                Arc::new(beta_g),
                m as i32,
                heads as i32,
                hd as i32,
                (heads * hd) as i32,
                1.0 / (hd as f32).sqrt(),
            )
            .generics(vec![hd.to_string(), m_pad.to_string()])
            .async_on(stream)
            .map_err(err)?
        };
        let n = m * dn_dim;
        for (t, sz) in [(q, n), (k, n), (v, n), (a, m * heads), (b, m * heads)] {
            self.put_buf(
                sz,
                Arc::try_unwrap(t).expect("gdn_recurrent: input Arc reclaim"),
            );
        }
        Ok((state_part.unpartition(), out_part.unpartition()))
    }

    /// Return a pooled output buffer after its consumer launched (the
    /// gemm-slot reuse discipline: single stream, consumed-before-reuse).
    pub fn recurrent_ret(&self, t: Tensor<f32>) {
        self.put_buf(t.size(), t);
    }

    /// [`Self::recurrent_ret`] from an Arc the consumer held (best effort:
    /// if a reference is still live the buffer is dropped and reallocated
    /// on the next call -- correct, just slower).
    #[track_caller]
    pub fn ret_arc(&self, t: Arc<Tensor<f32>>) {
        if crate::pool_dbg::on() {
            let sc = Arc::strong_count(&t);
            crate::pool_dbg::log(
                "gdn",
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
                        "gdn",
                        &format!("ret_arc DROP-LOSS (live clones, sc={sc})"),
                        t.device_pointer().cu_deviceptr() as usize,
                        t.size(),
                        std::panic::Location::caller(),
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
                    .expect("CutileDeltaNet::deepen_pool: alloc failed");
                crate::pool_dbg::log(
                    "gdn",
                    "deepen-push",
                    t.device_pointer().cu_deviceptr() as usize,
                    n,
                    std::panic::Location::caller(),
                );
                self.bufs.borrow_mut().entry(n).or_default().push(t);
            }
        }
    }
    /// Per-head RMSNorm + z-gating; returns [m*dn_dim] (pooled -- return
    /// it via [`Self::ret`] once the out_proj GEMM launched).
    #[allow(clippy::too_many_arguments)]
    pub fn norm_z(
        &self,
        stream: &Arc<Stream>,
        dn_out_t: Tensor<f32>,
        z: &Arc<Tensor<f32>>,
        norm_w: &Arc<Tensor<f32>>,
        m: usize,
        heads: usize,
        hd: usize,
        eps: f32,
        v_nk: usize,
        v_rep: usize,
        z_cols: usize,
        z_off_elems: usize,
    ) -> Result<Tensor<f32>> {
        let dn_dim = heads * hd;
        let m_pad = next_pow2(m.max(1));
        let out = self.take_buf(stream, m * dn_dim)?;
        let dn_size = dn_out_t.size();
        let dn_r2: Arc<Tensor<f32>> = dn_out_t.reshape(&[dn_dim * m_pad, 1]).map_err(err)?.into();
        let (out_part, dn, _z, _w, _, _, _, _, _, _, _, _, _) = unsafe {
            kernels::gdn_norm_z(
                out.partition([hd]),
                dn_r2,
                flat(z)?,
                norm_w.clone(),
                eps,
                1.0 / hd as f32,
                heads as i32,
                hd as i32,
                m_pad as i32,
                v_nk as i32,
                v_rep as i32,
                (z_cols / hd) as i32,
                (z_off_elems / hd) as i32,
            )
            .generics(vec![hd.to_string(), m_pad.to_string()])
            .async_on(stream)
            .map_err(err)?
        };
        let dn_back = Arc::try_unwrap(dn).expect("gdn_norm_z: dn Arc reclaim");
        // Through the protocol: put_buf recovers the OWNING anchor by the
        // view's in-flight pointer. A direct bufs push pools this view
        // while in_use still holds the owner -- the next take's
        // replace-insert frees the anchor mid-flight (#24 root cause).
        self.put_buf(dn_size, dn_back);
        Ok(out_part.unpartition())
    }

    /// Qwen4 twin of [`Self::norm_z`]: SIGMOID z gate
    /// (gdn_sigmoid_z) instead of silu(z).
    #[allow(clippy::too_many_arguments)]
    pub fn norm_z_sig(
        &self,
        stream: &Arc<Stream>,
        dn_out_t: Tensor<f32>,
        z: &Arc<Tensor<f32>>,
        norm_w: &Arc<Tensor<f32>>,
        m: usize,
        heads: usize,
        hd: usize,
        eps: f32,
        v_nk: usize,
        v_rep: usize,
        z_cols: usize,
        z_off_elems: usize,
    ) -> Result<Tensor<f32>> {
        let dn_dim = heads * hd;
        let m_pad = next_pow2(m.max(1));
        let out = self.take_buf(stream, m * dn_dim)?;
        let dn_size = dn_out_t.size();
        let dn_r2: Arc<Tensor<f32>> = dn_out_t.reshape(&[dn_dim * m_pad, 1]).map_err(err)?.into();
        let (out_part, dn, _z, _w, _, _, _, _, _, _, _, _, _) = unsafe {
            kernels::gdn_norm_z_sig(
                out.partition([hd]),
                dn_r2,
                flat(z)?,
                norm_w.clone(),
                eps,
                1.0 / hd as f32,
                heads as i32,
                hd as i32,
                m_pad as i32,
                v_nk as i32,
                v_rep as i32,
                (z_cols / hd) as i32,
                (z_off_elems / hd) as i32,
            )
            .generics(vec![hd.to_string(), m_pad.to_string()])
            .async_on(stream)
            .map_err(err)?
        };
        let dn_back = Arc::try_unwrap(dn).expect("gdn_norm_z_sig: dn Arc reclaim");
        // Through the protocol: put_buf recovers the OWNING anchor by the
        // view's in-flight pointer. A direct bufs push pools this view
        // while in_use still holds the owner -- the next take's
        // replace-insert frees the anchor mid-flight (#24 root cause).
        self.put_buf(dn_size, dn_back);
        Ok(out_part.unpartition())
    }
}

fn err(e: impl std::fmt::Display) -> KernelError {
    KernelError::InvalidConfig(e.to_string())
}

/// Flatten any rank-1-or-2 f32 tensor to a rank-1 view for the [-1]-typed
/// kernel params (zero-copy reshape).
fn flat(t: &Arc<Tensor<f32>>) -> Result<Arc<Tensor<f32>>> {
    Ok(t.reshape(&[t.size()]).map_err(err)?.into())
}

// ---------------------------------------------------------------------------
// Probes (the standing rule: random data vs the CPU reference)
// ---------------------------------------------------------------------------

#[cfg(test)]
#[cfg(test)]
mod tests {
    use super::*;
    use crate::DeltaNet;

    /// Issue #24: the pool's size classes are the pow2 LADDER of the
    /// request -- one rung anchor recycles across a ragged take/ret run
    /// (the CutileQwen4 twin test is the full protocol gate).
    #[test]
    fn dn_pool_pow2_ladder_collapse() {
        let (_d, stream) = dev_stream();
        let p = CutileDeltaNet::new();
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

    fn up_owned(stream: &Arc<Stream>, v: &[f32]) -> Tensor<f32> {
        Arc::try_unwrap(up(stream, v)).expect("probe: unique ref")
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

    fn zip2<'a>(a: &'a [f32], b: &'a [f32]) -> impl Iterator<Item = (f32, f32)> + 'a {
        a.iter().zip(b.iter()).map(|(x, y)| (*x, *y))
    }

    #[test]
    fn gdn_gates_matches_cpu() {
        let (_d, stream) = dev_stream();
        let (m, heads) = (7usize, 4usize);
        // fused beta_alpha form: [m, 2*heads] (beta | alpha)
        let alpha_raw = rand_vec(m * 2 * heads, 11);
        let beta_raw = rand_vec(m * 2 * heads, 12);
        let dt_bias = rand_vec(heads, 13);
        let a_log = rand_vec(heads, 14);
        let dn = CutileDeltaNet::new();
        let (a_g, b_g) = dn
            .gates(
                &stream,
                &up(&stream, &alpha_raw),
                &up(&stream, &beta_raw),
                &up(&stream, &dt_bias),
                &up(&stream, &a_log),
                m,
                heads,
                2 * heads,
                heads,
                0,
            )
            .unwrap();
        let (a_ref, b_ref) = gdn_gates_ref(
            &alpha_raw,
            &beta_raw,
            &dt_bias,
            &a_log,
            m,
            heads,
            2 * heads,
            heads,
            0,
        );
        let a_g = Arc::new(a_g);
        for (g, r) in zip2(&down(&stream, &a_g), &a_ref) {
            assert!((g - r).abs() < 1e-6, "alpha gpu={g} cpu={r}");
        }
        let b_g = Arc::new(b_g);
        for (g, r) in zip2(&down(&stream, &b_g), &b_ref) {
            assert!((g - r).abs() < 1e-6, "beta gpu={g} cpu={r}");
        }
    }

    #[test]
    fn gdn_conv_and_hist_match_cpu() {
        let (_d, stream) = dev_stream();
        let (m, heads, nk, hd, k) = (9usize, 4usize, 2usize, 8usize, 4usize);
        let dn_dim = heads * hd;
        let key_dim = nk * hd;
        let conv_dim = 2 * key_dim + dn_dim;
        let proj_cols = conv_dim; // qkv form
        let x = rand_vec(m * proj_cols, 21);
        let conv_w = rand_vec(conv_dim * k, 22);
        let bias = rand_vec(conv_dim, 23);
        let hist0 = rand_vec((k - 1) * conv_dim, 24);
        // transposed weight upload [K, conv_dim]
        let mut w_t = vec![0.0f32; k * conv_dim];
        for ch in 0..conv_dim {
            for ki in 0..k {
                w_t[ki * conv_dim + ch] = conv_w[ch * k + ki];
            }
        }

        let dn = CutileDeltaNet::new();
        let x_dev = up(&stream, &x);
        let conv_out = dn
            .conv(
                &stream,
                &x_dev,
                &up(&stream, &w_t),
                &up(&stream, &hist0),
                &up(&stream, &bias),
                m,
                proj_cols,
                conv_dim,
                k,
            )
            .unwrap();
        let hist1 = Arc::new(
            dn.hist_update(
                &stream,
                up_owned(&stream, &vec![0.0f32; (k - 1) * conv_dim]),
                &x_dev,
                &up(&stream, &hist0),
                m,
                proj_cols,
                conv_dim,
                k,
            )
            .unwrap(),
        );
        let conv_ref = gdn_conv_ref(&x, proj_cols, &conv_w, &bias, &hist0, m, conv_dim, k);
        let conv_out = Arc::new(conv_out);
        for (g, r) in zip2(&down(&stream, &conv_out), &conv_ref) {
            assert!((g - r).abs() < 1e-5, "conv gpu={g} cpu={r}");
        }
        let hist_ref = gdn_hist_update_ref(&x, proj_cols, &hist0, m, conv_dim, k);
        for (g, r) in zip2(&down(&stream, &hist1), &hist_ref) {
            assert!((g - r).abs() < 1e-6, "hist gpu={g} cpu={r}");
        }

        // second call with the rolled history (the cross-chunk contract)
        let conv_out2 = dn
            .conv(
                &stream,
                &x_dev,
                &up(&stream, &w_t),
                &hist1,
                &up(&stream, &bias),
                m,
                proj_cols,
                conv_dim,
                k,
            )
            .unwrap();
        let conv_ref2 = gdn_conv_ref(&x, proj_cols, &conv_w, &bias, &hist_ref, m, conv_dim, k);
        let conv_out2 = Arc::new(conv_out2);
        for (g, r) in zip2(&down(&stream, &conv_out2), &conv_ref2) {
            assert!((g - r).abs() < 1e-5, "conv2 gpu={g} cpu={r}");
        }
    }

    #[test]
    fn gdn_post_conv_matches_cpu() {
        let (_d, stream) = dev_stream();
        let (m, heads, nk, hd) = (5usize, 4usize, 2usize, 8usize);
        let dn_dim = heads * hd;
        let conv_dim = 2 * nk * hd + dn_dim;
        let conv = rand_vec(m * conv_dim, 31);
        let eps = 1e-6;
        let dn = CutileDeltaNet::new();
        let (q, k, v) = dn
            .post_conv(
                &stream,
                up_owned(&stream, &conv),
                m,
                heads,
                nk,
                hd,
                conv_dim,
                eps,
            )
            .unwrap();
        let (q_ref, k_ref, v_ref) = gdn_post_conv_ref(&conv, m, heads, nk, hd, conv_dim, eps);
        let (q, k, v) = (Arc::new(q), Arc::new(k), Arc::new(v));
        for (g, r) in zip2(&down(&stream, &q), &q_ref) {
            assert!((g - r).abs() < 1e-5, "q gpu={g} cpu={r}");
        }
        for (g, r) in zip2(&down(&stream, &k), &k_ref) {
            assert!((g - r).abs() < 1e-5, "k gpu={g} cpu={r}");
        }
        for (g, r) in zip2(&down(&stream, &v), &v_ref) {
            assert!((g - r).abs() < 1e-5, "v gpu={g} cpu={r}");
        }
    }

    /// The recurrence probe: vs `CpuDeltaNet::forward_chunk` (bounded --
    /// tree-order reduce_sum vs the CPU's sequential sums) AND
    /// chunked-vs-sequential ON GPU (bit-identical: the per-token
    /// arithmetic does not depend on m).
    #[test]
    fn gdn_recurrent_matches_cpu_and_chunked() {
        let (_d, stream) = dev_stream();
        let (m, heads, hd) = (6usize, 4usize, 8usize);
        let dn_dim = heads * hd;
        let d2 = hd * hd;
        let m_pad = next_pow2(m);
        let q = rand_vec(m * dn_dim, 41);
        let k = rand_vec(m * dn_dim, 42);
        let v = rand_vec(m * dn_dim, 43);
        let alpha_raw = rand_vec(m * heads, 44);
        let beta_raw = rand_vec(m * heads, 45);
        let dt_bias = rand_vec(heads, 46);
        let a_log = vec![-1.0f32; heads];
        let (alpha_g, beta_g) = gdn_gates_ref(
            &alpha_raw, &beta_raw, &dt_bias, &a_log, m, heads, heads, 0, 0,
        );

        let dn = CutileDeltaNet::new();
        let (state, out_t) = dn
            .recurrent(
                &stream,
                up_owned(&stream, &vec![0.0f32; heads * d2]),
                up_owned(&stream, &q),
                up_owned(&stream, &k),
                up_owned(&stream, &v),
                up_owned(&stream, &alpha_g),
                up_owned(&stream, &beta_g),
                m,
                heads,
                hd,
            )
            .unwrap();
        let out_t = Arc::new(out_t);
        let got_t = down(&stream, &out_t);
        let state_after = down(&stream, &Arc::new(state));

        // CPU reference via CpuDeltaNet (gates pre-computed, ssm_a = 1.0)
        let mut cpu_state = vec![0.0f32; heads * d2];
        let mut cpu_out = vec![0.0f32; m * dn_dim];
        crate::deltanet::CpuDeltaNet
            .forward_chunk(
                &q,
                &k,
                &v,
                &alpha_g,
                &beta_g,
                &mut cpu_state,
                &mut cpu_out,
                m,
                heads,
                hd,
                1.0,
            )
            .unwrap();
        for j in 0..dn_dim {
            for t in 0..m {
                let g = got_t[j * m_pad + t];
                let c = cpu_out[t * dn_dim + j];
                assert!((g - c).abs() < 1e-5, "out j={j} t={t} gpu={g} cpu={c}");
            }
        }
        for (g, r) in zip2(&state_after, &cpu_state) {
            assert!((g - r).abs() < 1e-5, "state gpu={g} cpu={r}");
        }

        // Chunked-vs-sequential on GPU: m x m=1 must be BIT-IDENTICAL.
        let mut state_seq = up_owned(&stream, &vec![0.0f32; heads * d2]);
        let mut outs = Vec::new();
        for t in 0..m {
            let sl = |x: &[f32]| x[t * dn_dim..(t + 1) * dn_dim].to_vec();
            let gl = |x: &[f32], n: usize| x[t * n..(t + 1) * n].to_vec();
            let (st, o) = dn
                .recurrent(
                    &stream,
                    state_seq,
                    up_owned(&stream, &sl(&q)),
                    up_owned(&stream, &sl(&k)),
                    up_owned(&stream, &sl(&v)),
                    up_owned(&stream, &gl(&alpha_g, heads)),
                    up_owned(&stream, &gl(&beta_g, heads)),
                    1,
                    heads,
                    hd,
                )
                .unwrap();
            state_seq = st;
            let o = Arc::new(o);
            outs.push(down(&stream, &o));
            let o = Arc::try_unwrap(o).expect("probe: unique");
            dn.recurrent_ret(o);
        }
        let state_seq_after = down(&stream, &Arc::new(state_seq));
        for t in 0..m {
            for j in 0..dn_dim {
                let g = outs[t][j];
                let c = got_t[j * m_pad + t];
                assert!((g - c).abs() < 1e-7, "seq j={j} t={t} seq={g} chunk={c}");
            }
        }
        for (g, r) in zip2(&state_seq_after, &state_after) {
            assert!((g - r).abs() < 1e-7, "seq state gpu={g} chunk={r}");
        }
    }

    #[test]
    fn gdn_norm_z_matches_cpu() {
        let (_d, stream) = dev_stream();
        let (m, heads, hd) = (5usize, 4usize, 8usize);
        let dn_dim = heads * hd;
        let m_pad = next_pow2(m);
        let mut dn_out_t = rand_vec(dn_dim * m, 51);
        dn_out_t.resize(dn_dim * m_pad, 0.0);
        let z = rand_vec(m * dn_dim, 52);
        let norm_w = rand_vec(hd, 53);
        let eps = 1e-6;
        let dn = CutileDeltaNet::new();
        let out = dn
            .norm_z(
                &stream,
                up_owned(&stream, &dn_out_t),
                &up(&stream, &z),
                &up(&stream, &norm_w),
                m,
                heads,
                hd,
                eps,
                heads,
                1,
                dn_dim,
                0,
            )
            .unwrap();
        let ref_out = gdn_norm_z_ref(
            &dn_out_t, &z, dn_dim, 0, &norm_w, m, heads, hd, eps, heads, 1,
        );
        let out = Arc::new(out);
        for (g, r) in zip2(&down(&stream, &out), &ref_out) {
            assert!((g - r).abs() < 1e-5, "norm_z gpu={g} cpu={r}");
        }

        // Non-identity GDN v-head permutation (nk=2, rep=2 -- the Bonsai
        // geometry class): grouped position g = k*rep + r reads the head
        // slice from tiled position h = r*nk + k.
        let out_p = Arc::new(
            dn.norm_z(
                &stream,
                up_owned(&stream, &dn_out_t),
                &up(&stream, &z),
                &up(&stream, &norm_w),
                m,
                heads,
                hd,
                eps,
                2,
                2,
                dn_dim,
                0,
            )
            .unwrap(),
        );
        let ref_p = gdn_norm_z_ref(&dn_out_t, &z, dn_dim, 0, &norm_w, m, heads, hd, eps, 2, 2);
        for (g, r) in zip2(&down(&stream, &out_p), &ref_p) {
            assert!((g - r).abs() < 1e-5, "norm_z perm gpu={g} cpu={r}");
        }
    }
}
