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
// GDP CPU reference ops (#50 rung 3 -- the nemochonk.rs gdp_sublayer
// semantics, scalar twins for the kernel tests; the f64-dot reference for
// the proj GEMM's cancellation-aware band).
// ---------------------------------------------------------------------------

/// The Q8_0-REPACKED row GEMV reference: f64 dot of dequantized weights
/// against f32 activations. Repacked layout per row:
/// `[kb*32 s8 data | kb f32 scales]` (the f16 d widened -- exact).
pub fn gdp_proj_gemm_ref(
    x: &[f32],
    w_data: &[i8],
    w_scales: &[f32], // f16 values already widened
    row: usize,
    k: usize,
) -> f64 {
    let kb = k / 32;
    let data_base = row * kb * 32;
    let sc_base = row * kb;
    let mut acc = 0.0f64;
    let mut blk = 0;
    while blk < kb {
        let d = w_scales[sc_base + blk] as f64;
        for e in 0..32 {
            let w = (w_data[data_base + blk * 32 + e] as f64) * d;
            acc += w * x[blk * 32 + e] as f64;
        }
        blk += 1;
    }
    acc
}

/// The Householder GDP recurrence reference (the transposed-state
/// row-parallel op order; gates folded exactly like the kernel).
/// `q/k` are L2-NORMED inputs `[m, groups*hd]` / `[m, r*groups*hd]`,
/// `v` the silu'd conv output `[m, r*groups*vpw]`; state is
/// `[groups, hd, hd]` transposed (row jj = S[:, jj]).
pub fn gdp_recurrent_ref(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    alpha_raw: &[f32],
    beta_raw: &[f32],
    dt_b: &[f32],
    a_log: &[f32],
    state: &mut [f32],
    out_t: &mut [f32], // [groups*hd, m_pad] transposed
    m: usize,
    groups: usize,
    r: usize,
    hd: usize,
    vpw: usize,
    m_pad: usize,
    scale: f32,
) {
    let kd = groups * hd;
    let vd = groups * vpw;
    for t in 0..m {
        for gi in 0..groups {
            let s_off = gi * hd * hd;
            let a = alpha_raw[t * groups + gi] + dt_b[gi];
            let dec_raw = (1.0f32 + a.exp()).ln() * a_log[gi];
            for j in 0..r {
                let dec = if j == 0 { dec_raw.exp() } else { 1.0 };
                let k_off = t * (r * kd) + j * kd + gi * hd;
                let v_off = t * (r * vd) + j * vd + gi * vpw;
                let beta = {
                    let b = beta_raw[t * (groups * r) + j * groups + gi];
                    1.0 / (1.0 + (-b).exp())
                };
                for jj in 0..hd {
                    let row = &mut state[s_off + jj * hd..s_off + (jj + 1) * hd];
                    for e in row.iter_mut() {
                        *e *= dec;
                    }
                    let mut ret = 0.0f32;
                    for e in 0..hd {
                        ret += row[e] * k[k_off + e];
                    }
                    let v_j = if jj < vpw { v[v_off + jj] } else { 0.0 };
                    let dlt = beta * (v_j - ret);
                    for e in 0..hd {
                        row[e] += k[k_off + e] * dlt;
                    }
                }
                if j == r - 1 {
                    let q_off = t * kd + gi * hd;
                    for jj in 0..hd {
                        let row = &state[s_off + jj * hd..s_off + (jj + 1) * hd];
                        let mut o = 0.0f32;
                        for e in 0..hd {
                            o += row[e] * q[q_off + e];
                        }
                        out_t[(gi * hd + jj) * m_pad + t] = o * scale;
                    }
                }
            }
        }
    }
}

/// The z-gate + per-group RMSNorm reference (nemochonk ORDER: silu(z)
/// first, then RMSNorm over vpw).
pub fn gdp_norm_z_ref(
    dn_out_t: &[f32],
    z: &[f32],
    norm_w: &[f32],
    m: usize,
    groups: usize,
    hd: usize,
    vpw: usize,
    m_pad: usize,
    eps: f32,
) -> Vec<f32> {
    let inner = groups * vpw;
    let mut out = vec![0.0f32; m * inner];
    for t in 0..m {
        for gi in 0..groups {
            let mut g = [0.0f32; 512];
            for j in 0..vpw {
                let x = dn_out_t[(gi * hd + j) * m_pad + t];
                let zv = z[t * inner + gi * vpw + j];
                g[j] = x * (zv / (1.0 + (-zv).exp()));
            }
            let sum: f32 = g[..vpw].iter().map(|v| v * v).sum();
            let sc = 1.0 / (sum / vpw as f32 + eps).sqrt();
            for j in 0..vpw {
                out[t * inner + gi * vpw + j] = g[j] * sc * norm_w[gi * vpw + j];
            }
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

    /// The GDP projection GEMV over Q8_0-REPACKED rows (#50 rung 3: the
    /// Householder-GDP sublayer on this chain). Per row the repacked
    /// layout is `[KB*32 s8 data | KB f32 scales]` -- two word-aligned
    /// regions (the native 34-byte blocks interleaved with their f16
    /// scales never tile-align; scales are stored WIDENED to f32 --
    /// exact, and the [1]-f16 tile load is outside the DSL's load
    /// grammar). One program owns ROWS output rows; the [C]-tile
    /// k-loop dequants with the per-32-block scale (ggml Q8_0
    /// semantics: w = d * s8, `convert_tile` for the s8 -> f32
    /// widening -- exact), FMAs against f32 activations
    /// element-wise, and reduces ONE [C]-accumulator per row at the
    /// end (the dot as lane-partials + one reduce -- a reassociation
    /// class vs the CPU block-sequential dot, probe-gated with the
    /// cancellation-aware band). The `scales` tensor carries a 4-f32
    /// slack tail: at C==32 the folded-away s1..s3 loads of the last
    /// block stay in-bounds. m==1 (the bridge's decode shape).
    #[cutile::entry()]
    pub fn gdp_proj_gemm<const KB: i32, const ROWS: i32, const C: i32>(
        out: &mut Tensor<f32, { [ROWS] }>,
        x: &Tensor<f32, { [-1] }>,
        w: &Tensor<i8, { [-1] }>,
        scales: &Tensor<f32, { [-1] }>,
    ) {
        let pid = program_id(0);
        let row0 = pid * ROWS;
        let bpt = C / 32; // blocks per tile
        let tiles = KB / bpt;
        let data_tiles_per_row = KB * 32 / C;
        let mut assembled: Tile<f32, { [ROWS] }> = constant(0.0_f32, shape![ROWS]);
        let row_sel: Tile<i32, { [ROWS] }> = iota(shape![ROWS]);
        let mut r: i32 = 0;
        while r < ROWS {
            let row = row0 + r;
            let data_base = row * data_tiles_per_row;
            let sc_base = row * KB;
            let mut acc: Tile<f32, { [C] }> = constant(0.0_f32, shape![C]);
            let mut ti: i32 = 0;
            while ti < tiles {
                let blk0 = ti * bpt;
                let w8: Tile<i8, { [C] }> = w.partition(shape![C]).load([data_base + ti]);
                let xt: Tile<f32, { [C] }> = x.partition(shape![C]).load([ti]);
                let s0f: Tile<f32, { [1] }> = scales.partition(shape![1]).load([sc_base + blk0]);
                let s1f: Tile<f32, { [1] }> =
                    scales.partition(shape![1]).load([sc_base + blk0 + 1]);
                let s2f: Tile<f32, { [1] }> =
                    scales.partition(shape![1]).load([sc_base + blk0 + 2]);
                let s3f: Tile<f32, { [1] }> =
                    scales.partition(shape![1]).load([sc_base + blk0 + 3]);
                // per-element scale: block sub-range bpt==1 folds every
                // select to s0 (the JIT const-folds the iota>>5 zeros)
                let sub: Tile<i32, { [C] }> =
                    shri(iota(shape![C]), broadcast_scalar(5_i32, shape![C]));
                let sel01: Tile<f32, { [C] }> = select(
                    eq_tile(sub, broadcast_scalar(0_i32, shape![C])),
                    s0f.broadcast(shape![C]),
                    s1f.broadcast(shape![C]),
                );
                let sel23: Tile<f32, { [C] }> = select(
                    eq_tile(sub, broadcast_scalar(2_i32, shape![C])),
                    s2f.broadcast(shape![C]),
                    s3f.broadcast(shape![C]),
                );
                let scale: Tile<f32, { [C] }> = select(
                    eq_tile(
                        shri(sub, broadcast_scalar(1_i32, shape![C])),
                        broadcast_scalar(0_i32, shape![C]),
                    ),
                    sel01,
                    sel23,
                );
                let wt: Tile<f32, { [C] }> = convert_tile(w8);
                acc = acc + wt * scale * xt;
                ti = ti + 1;
            }
            let dot0: Tile<f32, { [] }> = reduce_sum(acc, 0i32);
            let dot: Tile<f32, { [1] }> = dot0.reshape(shape![1]);
            let mask: Tile<bool, { [ROWS] }> =
                eq_tile(row_sel, broadcast_scalar(r, shape![ROWS]));
            assembled = select(mask, dot.broadcast(shape![ROWS]), assembled);
            r = r + 1;
        }
        out.store(assembled);
    }

    /// GDP conv1d (no bias, SiLU at store) over ONE projection part of
    /// the interleaved conv row `[q | k_0..k_{r-1} | v_0..v_{r-1}]`, with
    /// the history read as a strided slice of the `[hist, channels]`
    /// conv_state (tile-unit strides -- hist_cpc/hist_off pre-divided by
    /// C; the nemochonk conv_state is ONE buffer across all three parts).
    /// Grid: m*cpc programs over [C]-tiles.
    #[cutile::entry()]
    pub fn gdp_conv<const C: i32>(
        out: &mut Tensor<f32, { [C] }>,
        x: &Tensor<f32, { [-1] }>,
        w_t: &Tensor<f32, { [-1] }>,
        hist: &Tensor<f32, { [-1] }>,
        m: i32,
        x_cpc: i32,
        cpc: i32,
        w_cpc: i32,
        w_off: i32,
        hist_cpc: i32,
        hist_off: i32,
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
                hist
                    .partition(shape![C])
                    .load([(hist_rows + src_t) * hist_cpc + hist_off + c])
            };
            let wt: Tile<f32, { [C] }> = w_t
                .partition(shape![C])
                .load([ki * w_cpc + w_off + c]);
            acc = acc + xt * wt;
            ki = ki + 1;
        }
        let one: Tile<f32, { [C] }> = broadcast_scalar(1.0_f32, shape![C]);
        let neg1: Tile<f32, { [C] }> = broadcast_scalar(-1.0_f32, shape![C]);
        out.store(acc * (one / (one + exp(acc * neg1))));
    }

    /// GDP history roll into the ping-pong pair (see [`gdp_conv`] for
    /// the strided-slice params). Grid: hist_rows*cpc programs.
    #[cutile::entry()]
    pub fn gdp_hist_update<const C: i32>(
        out: &mut Tensor<f32, { [C] }>,
        x: &Tensor<f32, { [-1] }>,
        hist_in: &Tensor<f32, { [-1] }>,
        m: i32,
        x_cpc: i32,
        cpc: i32,
        hist_cpc: i32,
        hist_off: i32,
        hist_rows: i32,
    ) {
        let pid = program_id(0);
        let r = pid / cpc;
        let c = pid % cpc;
        let src = m + r;
        let tile: Tile<f32, { [C] }> = if src >= hist_rows {
            x.partition(shape![C]).load([(src - hist_rows) * x_cpc + c])
        } else {
            hist_in
                .partition(shape![C])
                .load([src * hist_cpc + hist_off + c])
        };
        out.store(tile);
    }

    /// GDP post-conv L2 norm: norm the [HD]-wide q (steps==1) or k_j
    /// (steps==r) group rows of one conv part. The CPU form
    /// (nemochonk.rs l2_norm_in_place): scale = 1/max(sqrt(f32 sum),
    /// eps), multiply -- mirrored exactly (the f64-accumulated CPU sum
    /// is the band in the test). Grid: m*groups*steps programs.
    #[cutile::entry()]
    pub fn gdp_l2norm<const HD: i32>(
        out: &mut Tensor<f32, { [HD] }>,
        src: &Tensor<f32, { [-1] }>,
        eps: f32,
        groups: i32,
        steps: i32,
        src_stride: i32,
        src_step_stride: i32,
    ) {
        let pid = program_id(0);
        let per_row = groups * steps;
        let t = pid / per_row;
        let rem = pid % per_row;
        let j = rem / groups;
        let gi = rem % groups;
        let x: Tile<f32, { [HD] }> =
            src
                .partition(shape![HD])
                .load([t * src_stride + j * src_step_stride + gi]);
        let sq0: Tile<f32, { [] }> = reduce_sum(x * x, 0i32);
        let sq: Tile<f32, { [1] }> = sq0.reshape(shape![1]);
        let s: Tile<f32, { [1] }> = max_tile(
            sqrt(sq, rounding::NearestEven, ftz::Disabled),
            broadcast_scalar(eps, shape![1]),
        );
        let inv: Tile<f32, { [1] }> =
            broadcast_scalar(1.0_f32, shape![1]) / s;
        out.store(x * inv.broadcast(shape![HD]));
    }

    /// The Householder GDP recurrence (the nemochonk r-step replay:
    /// decay applied on the FIRST step, the query read on the LAST --
    /// ggml's one-chunk front-pad-q/end-pad-g semantics). Row-parallel
    /// over the TRANSPOSED [groups, d, d] state exactly like
    /// [`gdn_recurrent`]: program p owns state row (gi = p/HD,
    /// jj = p%HD) as an [HD]-tile. Gates fold in-kernel: beta_j =
    /// sigmoid(beta_raw[t*g*r + j*g + gi]), decay = exp(softplus(
    /// alpha_raw + dt_b) * a_log) at j==0. v reads the CONV OUTPUT
    /// directly (rows jj >= vpw take zero -- the CPU's v_pad, via the
    /// scalar-if form). out_t receives the transposed [g*d, M] rows
    /// (rows jj >= vpw hold the never-read q-dot).
    #[cutile::entry()]
    pub fn gdp_recurrent<const HD: i32, const M: i32>(
        state: &mut Tensor<f32, { [HD] }>,
        out_t: &mut Tensor<f32, { [M] }>,
        q: &Tensor<f32, { [-1] }>,
        k: &Tensor<f32, { [-1] }>,
        v: &Tensor<f32, { [-1] }>,
        alpha_raw: &Tensor<f32, { [-1] }>,
        beta_raw: &Tensor<f32, { [-1] }>,
        dt_b: &Tensor<f32, { [-1] }>,
        a_log: &Tensor<f32, { [-1] }>,
        m: i32,
        groups: i32,
        r: i32,
        vpw: i32,
        q_stride: i32,
        k_stride: i32,
        k_step_stride: i32,
        v_stride: i32,
        v_step_stride: i32,
        v_group_stride: i32,
        scale: f32,
    ) {
        let p = program_id(0);
        let gi = p / HD;
        let jj = p % HD;
        let mut s: Tile<f32, { [HD] }> = state.load();
        let mut acc: Tile<f32, { [M] }> = constant(0.0_f32, shape![M]);
        let one: Tile<f32, { [1] }> = broadcast_scalar(1.0_f32, shape![1]);
        let neg1: Tile<f32, { [1] }> = broadcast_scalar(-1.0_f32, shape![1]);
        let zero_i: Tile<i32, { [1] }> = broadcast_scalar(0_i32, shape![1]);
        let rm1_i: Tile<i32, { [1] }> = broadcast_scalar(r - 1, shape![1]);
        let zero_f: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
        let mut t: i32 = 0;
        while t < m {
            let a_t: Tile<f32, { [1] }> = alpha_raw
                .partition(shape![1])
                .load([t * groups + gi]);
            let dtb: Tile<f32, { [1] }> = dt_b.partition(shape![1]).load([gi]);
            let al: Tile<f32, { [1] }> = a_log.partition(shape![1]).load([gi]);
            let dec_raw: Tile<f32, { [1] }> = log(one + exp(a_t + dtb)) * al;
            let q_t: Tile<f32, { [HD] }> =
                q.partition(shape![HD]).load([t * q_stride + gi]);
            let mut j: i32 = 0;
            while j < r {
                let j_tile: Tile<i32, { [1] }> = broadcast_scalar(j, shape![1]);
                let dec: Tile<f32, { [1] }> = select(
                    eq_tile(j_tile, zero_i),
                    exp(dec_raw),
                    one,
                );
                let k_t: Tile<f32, { [HD] }> = k
                    .partition(shape![HD])
                    .load([t * k_stride + j * k_step_stride + gi]);
                let v_j: Tile<f32, { [1] }> = if jj < vpw {
                    v.partition(shape![1])
                        .load([t * v_stride + j * v_step_stride + gi * v_group_stride + jj])
                } else {
                    zero_f
                };
                let b_t: Tile<f32, { [1] }> = beta_raw
                    .partition(shape![1])
                    .load([t * (groups * r) + j * groups + gi]);
                let beta_j: Tile<f32, { [1] }> = one / (one + exp(b_t * neg1));
                s = s * dec.broadcast(shape![HD]);
                let ret0: Tile<f32, { [] }> = reduce_sum(s * k_t, 0i32);
                let retrieved: Tile<f32, { [1] }> = ret0.reshape(shape![1]);
                let dlt: Tile<f32, { [1] }> = beta_j * (v_j - retrieved);
                s = s + k_t * dlt.broadcast(shape![HD]);
                let o0: Tile<f32, { [] }> = reduce_sum(s * q_t, 0i32);
                let o: Tile<f32, { [1] }> =
                    o0.reshape(shape![1]) * broadcast_scalar(scale, shape![1]);
                let o_sel: Tile<f32, { [1] }> =
                    select(eq_tile(j_tile, rm1_i), o, zero_f);
                let idx: Tile<i32, { [M] }> = iota(shape![M]);
                let mask: Tile<bool, { [M] }> =
                    eq_tile(idx, broadcast_scalar(t, shape![M]));
                acc = select(mask, o_sel.broadcast(shape![M]), acc);
                j = j + 1;
            }
            t = t + 1;
        }
        state.store(s);
        out_t.store(acc);
    }

    /// GDP z-gate + per-group RMSNorm in the nemochonk ORDER (silu(z)
    /// multiplies FIRST, then RMSNorm over vpw with ssm_norm -- the
    /// REVERSE of [`gdn_norm_z`]'s norm-then-gate). Reads the
    /// transposed recurrence output through the rank-2 gather view.
    /// Grid: m*groups programs over [VPW]-tiles.
    #[cutile::entry()]
    pub unsafe fn gdp_norm_z<const VPW: i32>(
        out: &mut Tensor<f32, { [VPW] }>,
        dn_out_t: &Tensor<f32, { [-1, 1] }>,
        z: &Tensor<f32, { [-1] }>,
        norm_w: &Tensor<f32, { [-1] }>,
        eps: f32,
        inv_vpw: f32,
        groups: i32,
        d: i32,
        m_pad: i32,
    ) {
        let pid = program_id(0);
        let t = pid / groups;
        let gi = pid % groups;
        let base: Tile<i32, { [VPW] }> = broadcast_scalar(gi * d, shape![VPW]);
        let idxs: Tile<i32, { [VPW] }> = (iota(shape![VPW]) + base)
            * broadcast_scalar(m_pad, shape![VPW])
            + broadcast_scalar(t, shape![VPW]);
        let view: GatherScatterView<f32, { [VPW, 1] }, 0> =
            make_gather_scatter_view(dn_out_t, shape![VPW, 1], padding::None);
        let (tile2, _): (Tile<f32, { [VPW, 1] }>, Token) = load_view_raw(
            &view,
            (idxs, 0i32),
            None,
            ordering::Weak,
            scope::Device,
            tma::Disabled,
            None,
            [false, false],
            shape![VPW, 1],
        );
        let x: Tile<f32, { [VPW] }> = tile2.reshape(shape![VPW]);
        let zt: Tile<f32, { [VPW] }> = z.partition(shape![VPW]).load([t * groups + gi]);
        let one: Tile<f32, { [VPW] }> = broadcast_scalar(1.0_f32, shape![VPW]);
        let neg1: Tile<f32, { [VPW] }> = broadcast_scalar(-1.0_f32, shape![VPW]);
        let z_s: Tile<f32, { [VPW] }> = zt * (one / (one + exp(zt * neg1)));
        let g: Tile<f32, { [VPW] }> = x * z_s;
        let sum0: Tile<f32, { [] }> = reduce_sum(g * g, 0i32);
        let sum1: Tile<f32, { [1] }> = sum0.reshape(shape![1]);
        let me: Tile<f32, { [1] }> =
            sum1 * broadcast_scalar(inv_vpw, shape![1]) + broadcast_scalar(eps, shape![1]);
        let sc: Tile<f32, { [1] }> =
            broadcast_scalar(1.0_f32, shape![1]) / sqrt(me, rounding::NearestEven, ftz::Disabled);
        let w: Tile<f32, { [VPW] }> = norm_w.partition(shape![VPW]).load([gi]);
        out.store(
            g * broadcast_scalar(tile_to_scalar(reduce_sum(sc, 0i32)), shape![VPW]) * w,
        );
    }

    /// #50 rung 3 rung 1 — the GB10 load-path ceiling probes. The v1
    /// proj GEMV measured 3.5-19.9 GB/s with ~8 per-iteration [1]-tile
    /// ops (scale loads + select broadcasts) — the suspected CTA
    /// serializer. These kernels isolate the primitives: pure [C]-tile
    /// streaming loads (zero cross-thread ops in the loop), the
    /// broadcast_scalar cost, and the reduce_sum cost. (Four concrete
    /// typed twins — the entry macro does not expose `.generics` for
    /// type-generic kernels.)
    #[cutile::entry()]
    pub fn gdp_stream_read_f32<const C: i32>(
        out: &mut Tensor<f32, { [1] }>,
        src: &Tensor<f32, { [-1] }>,
        tiles: i32,
    ) {
        let pid = program_id(0);
        let base = pid * tiles;
        let mut acc: Tile<f32, { [C] }> = constant(0.0_f32, shape![C]);
        let mut ti: i32 = 0;
        while ti < tiles {
            let t: Tile<f32, { [C] }> = src.partition(shape![C]).load([base + ti]);
            acc = acc + t;
            ti = ti + 1;
        }
        let s: Tile<f32, { [] }> = reduce_sum(acc, 0i32);
        out.store(s.reshape(shape![1]));
    }

    #[cutile::entry()]
    pub fn gdp_stream_read_i8<const C: i32>(
        out: &mut Tensor<f32, { [1] }>,
        src: &Tensor<i8, { [-1] }>,
        tiles: i32,
    ) {
        let pid = program_id(0);
        let base = pid * tiles;
        let mut acc: Tile<f32, { [C] }> = constant(0.0_f32, shape![C]);
        let mut ti: i32 = 0;
        while ti < tiles {
            let t: Tile<i8, { [C] }> = src.partition(shape![C]).load([base + ti]);
            let f: Tile<f32, { [C] }> = convert_tile(t);
            acc = acc + f;
            ti = ti + 1;
        }
        let s: Tile<f32, { [] }> = reduce_sum(acc, 0i32);
        out.store(s.reshape(shape![1]));
    }

    #[cutile::entry()]
    pub fn gdp_stream_read_u32<const C: i32>(
        out: &mut Tensor<f32, { [1] }>,
        src: &Tensor<u32, { [-1] }>,
        tiles: i32,
    ) {
        let pid = program_id(0);
        let base = pid * tiles;
        let mut acc: Tile<f32, { [C] }> = constant(0.0_f32, shape![C]);
        let mut ti: i32 = 0;
        while ti < tiles {
            let t: Tile<u32, { [C] }> = src.partition(shape![C]).load([base + ti]);
            let f: Tile<f32, { [C] }> = convert_tile(t);
            acc = acc + f;
            ti = ti + 1;
        }
        let s: Tile<f32, { [] }> = reduce_sum(acc, 0i32);
        out.store(s.reshape(shape![1]));
    }

    /// u32 WITHOUT convert_tile (integer acc): isolates whether the
    /// convert op is the i8/u32 arms' 4x penalty.
    #[cutile::entry()]
    pub fn gdp_stream_read_u32_int<const C: i32>(
        out: &mut Tensor<f32, { [1] }>,
        src: &Tensor<u32, { [-1] }>,
        tiles: i32,
    ) {
        let pid = program_id(0);
        let base = pid * tiles;
        let mut acc: Tile<u32, { [C] }> = constant(0_u32, shape![C]);
        let mut ti: i32 = 0;
        while ti < tiles {
            let t: Tile<u32, { [C] }> = src.partition(shape![C]).load([base + ti]);
            acc = acc + t;
            ti = ti + 1;
        }
        let f: Tile<f32, { [C] }> = convert_tile(acc);
        let s: Tile<f32, { [] }> = reduce_sum(f, 0i32);
        out.store(s.reshape(shape![1]));
    }

    #[cutile::entry()]
    pub fn gdp_stream_read_f16<const C: i32>(
        out: &mut Tensor<f32, { [1] }>,
        src: &Tensor<half::f16, { [-1] }>,
        tiles: i32,
    ) {
        let pid = program_id(0);
        let base = pid * tiles;
        let mut acc: Tile<f32, { [C] }> = constant(0.0_f32, shape![C]);
        let mut ti: i32 = 0;
        while ti < tiles {
            let t: Tile<half::f16, { [C] }> = src.partition(shape![C]).load([base + ti]);
            let f: Tile<f32, { [C] }> = convert_tile(t);
            acc = acc + f;
            ti = ti + 1;
        }
        let s: Tile<f32, { [] }> = reduce_sum(acc, 0i32);
        out.store(s.reshape(shape![1]));
    }

    /// + ONE broadcast_scalar per tile (the broadcast cost arm).
    #[cutile::entry()]
    pub fn gdp_stream_read_bcast<const C: i32>(
        out: &mut Tensor<f32, { [1] }>,
        src: &Tensor<f32, { [-1] }>,
        tiles: i32,
    ) {
        let pid = program_id(0);
        let base = pid * tiles;
        let mut acc: Tile<f32, { [C] }> = constant(0.0_f32, shape![C]);
        let one: Tile<f32, { [C] }> = broadcast_scalar(1.0_f32, shape![C]);
        let mut ti: i32 = 0;
        while ti < tiles {
            let t: Tile<f32, { [C] }> = src.partition(shape![C]).load([base + ti]);
            acc = acc + t + one;
            ti = ti + 1;
        }
        let s: Tile<f32, { [] }> = reduce_sum(acc, 0i32);
        out.store(s.reshape(shape![1]));
    }

    /// + ONE reduce_sum per tile (the cross-lane sync cost arm).
    #[cutile::entry()]
    pub fn gdp_stream_read_reduce<const C: i32>(
        out: &mut Tensor<f32, { [1] }>,
        src: &Tensor<f32, { [-1] }>,
        tiles: i32,
    ) {
        let pid = program_id(0);
        let base = pid * tiles;
        let mut acc: Tile<f32, { [1] }> = constant(0.0_f32, shape![1]);
        let mut ti: i32 = 0;
        while ti < tiles {
            let t: Tile<f32, { [C] }> = src.partition(shape![C]).load([base + ti]);
            let s: Tile<f32, { [] }> = reduce_sum(t, 0i32);
            acc = acc + s.reshape(shape![1]);
            ti = ti + 1;
        }
        out.store(acc);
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

// ---------------------------------------------------------------------------
// GDP host launchers (#50 rung 3 -- the nemochonk Householder sublayer)
// ---------------------------------------------------------------------------

/// The GDP kernel set's host launcher. The bridge owns ONE instance and
/// ONE persistent scratch set (fixed decode shapes, single-session v1:
/// every buffer is written before it is read each step, so dedicated
/// OWNERS + non-owning [n] views per call -- the take_buf discipline
/// without the pool -- keep the addresses stable across steps). Every
/// launch is `.async_on(stream)`; ordering is the stream's.
pub struct CutileGdp {
    proj_out: Option<Arc<Tensor<f32>>>,
    conv_q: Option<Arc<Tensor<f32>>>,
    conv_k: Option<Arc<Tensor<f32>>>,
    conv_v: Option<Arc<Tensor<f32>>>,
    q_n: Option<Arc<Tensor<f32>>>,
    k_n: Option<Arc<Tensor<f32>>>,
    out_t: Option<Arc<Tensor<f32>>>,
    normed: Option<Arc<Tensor<f32>>>,
}

unsafe impl Send for CutileGdp {}
unsafe impl Sync for CutileGdp {}

impl Default for CutileGdp {
    fn default() -> Self {
        Self::new()
    }
}

impl CutileGdp {
    pub fn new() -> Self {
        Self {
            proj_out: None,
            conv_q: None,
            conv_k: None,
            conv_v: None,
            q_n: None,
            k_n: None,
            out_t: None,
            normed: None,
        }
    }

    fn ensure(
        slot: &mut Option<Arc<Tensor<f32>>>,
        stream: &Arc<Stream>,
        n: usize,
    ) -> Result<Arc<Tensor<f32>>> {
        if slot.is_none() {
            *slot = Some(Arc::new(
                api::zeros::<f32>(&[n]).sync_on(stream).map_err(err)?,
            ));
        }
        Ok(slot.as_ref().expect("just-set").clone())
    }

    /// A non-owning [n] view over an owner (the take_buf view pattern:
    /// the anchor stays in the struct, the view feeds the partition).
    fn view_of(owner: &Arc<Tensor<f32>>, n: usize) -> Tensor<f32> {
        let ptr = owner.device_pointer().cu_deviceptr();
        unsafe {
            Tensor::<f32>::borrow_raw_parts(
                ptr,
                owner.context().clone(),
                vec![n as i32],
                vec![1],
            )
        }
    }

    /// The [n] proj_out buffer (the concat GEMV output view).
    pub fn proj_out_view(&mut self, stream: &Arc<Stream>, n: usize) -> Result<Tensor<f32>> {
        let owner = Self::ensure(&mut self.proj_out, stream, n)?;
        Ok(Self::view_of(&owner, n))
    }

    /// The concat projection GEMV (m==1). `x` is [k] f32; `w_data`
    /// [n, kb*32] i8; `w_scales` [n*kb + 4] f32 (widened from the
    /// GGUF's f16 -- exact; the 4-f32 slack tail).
    pub fn proj_gemm(
        &mut self,
        stream: &Arc<Stream>,
        out_view: Tensor<f32>,
        x: &Arc<Tensor<f32>>,
        w_data: &Arc<Tensor<i8>>,
        w_scales: &Arc<Tensor<f32>>,
        n: usize,
        kb: usize,
        rows: usize,
        c: usize,
    ) -> Result<()> {
        debug_assert_eq!(out_view.size(), n);
        debug_assert_eq!(n % rows, 0);
        let (out_part, _x, _w, _s) = unsafe {
            kernels::gdp_proj_gemm(
                out_view.partition([rows]),
                x.clone(),
                w_data.clone(),
                w_scales.clone(),
            )
            .generics(vec![kb.to_string(), rows.to_string(), c.to_string()])
            .async_on(stream)
            .map_err(err)?
        };
        drop(out_part.unpartition());
        Ok(())
    }

    /// One conv part (silu folded at store). `hist` is the FULL
    /// `[hist_rows, channels]` conv_state; the strided-slice params are
    /// pre-divided by `c` (tile units). `out_view`/`x` are the part's
    /// own buffers ([m*part_cols] / [m*part_cols]).
    #[allow(clippy::too_many_arguments)]
    pub fn conv_part(
        &self,
        stream: &Arc<Stream>,
        out_view: Tensor<f32>,
        x: &Arc<Tensor<f32>>,
        w_t: &Arc<Tensor<f32>>,
        hist: &Arc<Tensor<f32>>,
        m: usize,
        part_cols: usize,
        c: usize,
        channels: usize,
        part_off: usize,
        hist_rows: usize,
        ks: usize,
    ) -> Result<()> {
        debug_assert_eq!(out_view.size(), m * part_cols);
        let cpc = part_cols / c;
        let (out_part, _x, _w, _h, _, _, _, _, _, _, _, _, _) = unsafe {
            kernels::gdp_conv(
                out_view.partition([c]),
                x.clone(),
                w_t.clone(),
                hist.clone(),
                m as i32,
                cpc as i32,
                cpc as i32,
                (channels / c) as i32,
                (part_off / c) as i32,
                (channels / c) as i32,
                (part_off / c) as i32,
                hist_rows as i32,
                ks as i32,
            )
            .generics(vec![c.to_string()])
            .async_on(stream)
            .map_err(err)?
        };
        drop(out_part.unpartition());
        Ok(())
    }

    /// One conv part's history roll (into the ping-pong pair's FULL
    /// [hist_rows*channels] buffer; the part slice via tile offsets).
    #[allow(clippy::too_many_arguments)]
    pub fn hist_update_part(
        &self,
        stream: &Arc<Stream>,
        out_view: Tensor<f32>,
        x: &Arc<Tensor<f32>>,
        hist_in: &Arc<Tensor<f32>>,
        m: usize,
        part_cols: usize,
        c: usize,
        channels: usize,
        part_off: usize,
        hist_rows: usize,
    ) -> Result<()> {
        debug_assert_eq!(out_view.size(), hist_rows * channels);
        let cpc = part_cols / c;
        let (out_part, _x, _h, _, _, _, _, _, _) = unsafe {
            kernels::gdp_hist_update(
                out_view.partition([c]),
                x.clone(),
                hist_in.clone(),
                m as i32,
                cpc as i32,
                cpc as i32,
                (channels / c) as i32,
                (part_off / c) as i32,
                hist_rows as i32,
            )
            .generics(vec![c.to_string()])
            .async_on(stream)
            .map_err(err)?
        };
        drop(out_part.unpartition());
        Ok(())
    }

    /// The post-conv L2 norm for the q part (steps==1) or the k part
    /// (steps==r). `out_view` is [m*steps*groups*hd].
    #[allow(clippy::too_many_arguments)]
    pub fn l2norm(
        &self,
        stream: &Arc<Stream>,
        out_view: Tensor<f32>,
        src: &Arc<Tensor<f32>>,
        eps: f32,
        m: usize,
        groups: usize,
        steps: usize,
        part_cols: usize,
        step_stride: usize,
        hd: usize,
    ) -> Result<()> {
        debug_assert_eq!(out_view.size(), m * steps * groups * hd);
        let (out_part, _s, _, _, _, _, _) = unsafe {
            kernels::gdp_l2norm(
                out_view.partition([hd]),
                src.clone(),
                eps,
                groups as i32,
                steps as i32,
                (part_cols / hd) as i32,
                (step_stride / hd) as i32,
            )
            .generics(vec![hd.to_string()])
            .async_on(stream)
            .map_err(err)?
        };
        drop(out_part.unpartition());
        Ok(())
    }

    /// The Householder recurrence (state in-place through `state_view`;
    /// out_t the transposed [g*d, m_pad] rows). Gates folded
    /// (alpha_raw/beta_raw straight from the proj GEMV output slices).
    #[allow(clippy::too_many_arguments)]
    pub fn recurrent(
        &self,
        stream: &Arc<Stream>,
        state_view: Tensor<f32>,
        out_t_view: Tensor<f32>,
        q: &Arc<Tensor<f32>>,
        k: &Arc<Tensor<f32>>,
        v: &Arc<Tensor<f32>>,
        alpha_raw: &Arc<Tensor<f32>>,
        beta_raw: &Arc<Tensor<f32>>,
        dt_b: &Arc<Tensor<f32>>,
        a_log: &Arc<Tensor<f32>>,
        m: usize,
        groups: usize,
        r: usize,
        hd: usize,
        vpw: usize,
        m_pad: usize,
        scale: f32,
    ) -> Result<()> {
        debug_assert_eq!(state_view.size(), groups * hd * hd);
        debug_assert_eq!(out_t_view.size(), groups * hd * m_pad);
        let qd = groups * hd;
        let kd = groups * hd * r;
        let vd = groups * vpw * r;
        let (state_part, out_part, _q, _k, _v, _a, _b, _d, _l, _, _, _, _, _, _, _, _, _, _, _) =
            unsafe {
                kernels::gdp_recurrent(
                    state_view.partition([hd]),
                    out_t_view.partition([m_pad]),
                    q.clone(),
                    k.clone(),
                    v.clone(),
                    alpha_raw.clone(),
                    beta_raw.clone(),
                    dt_b.clone(),
                    a_log.clone(),
                    m as i32,
                    groups as i32,
                    r as i32,
                    vpw as i32,
                    (qd / hd) as i32,
                    (kd / hd) as i32,
                    (qd / hd) as i32,
                    vd as i32,
                    (groups * vpw) as i32,
                    vpw as i32,
                    scale,
                )
                .generics(vec![hd.to_string(), m_pad.to_string()])
                .async_on(stream)
                .map_err(err)?
            };
        drop(state_part.unpartition());
        drop(out_part.unpartition());
        Ok(())
    }

    /// The z-gate + per-group RMSNorm (nemochonk order). `out_view` is
    /// [m*groups*vpw]; `dn_out_t` the persistent [g*d*m_pad] buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn norm_z(
        &self,
        stream: &Arc<Stream>,
        out_view: Tensor<f32>,
        dn_out_t: &Arc<Tensor<f32>>,
        z: &Arc<Tensor<f32>>,
        norm_w: &Arc<Tensor<f32>>,
        eps: f32,
        m: usize,
        groups: usize,
        hd: usize,
        vpw: usize,
        m_pad: usize,
    ) -> Result<()> {
        debug_assert_eq!(out_view.size(), m * groups * vpw);
        let dn_r2: Arc<Tensor<f32>> = dn_out_t
            .reshape(&[groups * hd * m_pad, 1])
            .map_err(err)?
            .into();
        let (out_part, _dn, _z, _w, _, _, _, _, _) = unsafe {
            kernels::gdp_norm_z(
                out_view.partition([vpw]),
                dn_r2,
                z.clone(),
                norm_w.clone(),
                eps,
                1.0 / vpw as f32,
                groups as i32,
                hd as i32,
                m_pad as i32,
            )
            .generics(vec![vpw.to_string()])
            .async_on(stream)
            .map_err(err)?
        };
        drop(out_part.unpartition());
        Ok(())
    }

    /// Scratch buffers for the bridge (fixed shapes; allocated on
    /// first use). Returns (proj_out, conv_q, conv_k, conv_v, q_n, k_n,
    /// out_t, normed) owners.
    #[allow(clippy::type_complexity)]
    pub fn ensure_scratch(
        &mut self,
        stream: &Arc<Stream>,
        n_proj: usize,
        qd: usize,
        kd: usize,
        vd: usize,
        gd: usize,
        inner: usize,
        m_pad: usize,
    ) -> Result<()> {
        Self::ensure(&mut self.proj_out, stream, n_proj)?;
        Self::ensure(&mut self.conv_q, stream, qd)?;
        Self::ensure(&mut self.conv_k, stream, kd)?;
        Self::ensure(&mut self.conv_v, stream, vd)?;
        Self::ensure(&mut self.q_n, stream, qd)?;
        Self::ensure(&mut self.k_n, stream, kd)?;
        Self::ensure(&mut self.out_t, stream, gd * m_pad)?;
        Self::ensure(&mut self.normed, stream, inner)?;
        Ok(())
    }

    pub fn conv_q(&mut self, stream: &Arc<Stream>, n: usize) -> Result<Tensor<f32>> {
        let owner = Self::ensure(&mut self.conv_q, stream, n)?;
        Ok(Self::view_of(&owner, n))
    }
    pub fn conv_k(&mut self, stream: &Arc<Stream>, n: usize) -> Result<Tensor<f32>> {
        let owner = Self::ensure(&mut self.conv_k, stream, n)?;
        Ok(Self::view_of(&owner, n))
    }
    pub fn conv_v(&mut self, stream: &Arc<Stream>, n: usize) -> Result<Tensor<f32>> {
        let owner = Self::ensure(&mut self.conv_v, stream, n)?;
        Ok(Self::view_of(&owner, n))
    }
    pub fn q_n(&mut self, stream: &Arc<Stream>, n: usize) -> Result<Tensor<f32>> {
        let owner = Self::ensure(&mut self.q_n, stream, n)?;
        Ok(Self::view_of(&owner, n))
    }
    pub fn k_n(&mut self, stream: &Arc<Stream>, n: usize) -> Result<Tensor<f32>> {
        let owner = Self::ensure(&mut self.k_n, stream, n)?;
        Ok(Self::view_of(&owner, n))
    }
    pub fn out_t(&mut self, stream: &Arc<Stream>, n: usize) -> Result<Tensor<f32>> {
        let owner = Self::ensure(&mut self.out_t, stream, n)?;
        Ok(Self::view_of(&owner, n))
    }
    pub fn normed(&mut self, stream: &Arc<Stream>, n: usize) -> Result<Tensor<f32>> {
        let owner = Self::ensure(&mut self.normed, stream, n)?;
        Ok(Self::view_of(&owner, n))
    }
    /// Take the proj_out owner (probe/battery download path).
    pub fn take_proj_out(&mut self) -> Option<Arc<Tensor<f32>>> {
        self.proj_out.take()
    }

    /// Arc accessors (the bridge's kpar/DSL interop: the kernels write
    /// through views, the bridge hands the SAME owners to the next
    /// kernel as inputs).
    pub fn proj_out_arc(&mut self, stream: &Arc<Stream>, n: usize) -> Result<Arc<Tensor<f32>>> {
        Self::ensure(&mut self.proj_out, stream, n)
    }
    pub fn conv_q_arc(&mut self, stream: &Arc<Stream>, n: usize) -> Result<Arc<Tensor<f32>>> {
        Self::ensure(&mut self.conv_q, stream, n)
    }
    pub fn conv_k_arc(&mut self, stream: &Arc<Stream>, n: usize) -> Result<Arc<Tensor<f32>>> {
        Self::ensure(&mut self.conv_k, stream, n)
    }
    pub fn conv_v_arc(&mut self, stream: &Arc<Stream>, n: usize) -> Result<Arc<Tensor<f32>>> {
        Self::ensure(&mut self.conv_v, stream, n)
    }
    pub fn q_n_arc(&mut self, stream: &Arc<Stream>, n: usize) -> Result<Arc<Tensor<f32>>> {
        Self::ensure(&mut self.q_n, stream, n)
    }
    pub fn k_n_arc(&mut self, stream: &Arc<Stream>, n: usize) -> Result<Arc<Tensor<f32>>> {
        Self::ensure(&mut self.k_n, stream, n)
    }
    pub fn out_t_arc(&mut self, stream: &Arc<Stream>, n: usize) -> Result<Arc<Tensor<f32>>> {
        Self::ensure(&mut self.out_t, stream, n)
    }
    pub fn normed_arc(&mut self, stream: &Arc<Stream>, n: usize) -> Result<Arc<Tensor<f32>>> {
        Self::ensure(&mut self.normed, stream, n)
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

    fn up_generic<T: cutile::core::ElementType + Clone>(
        stream: &Arc<Stream>,
        v: Vec<T>,
    ) -> Arc<Tensor<T>> {
        api::copy_host_vec_to_device(&Arc::new(v))
            .sync_on(stream)
            .map_err(|e| e.to_string())
            .unwrap()
            .into()
    }

    /// The Q8_0-repacked proj GEMM vs the f64 CPU reference
    /// (cancellation-aware band -- the reassociation class).
    #[test]
    fn gdp_proj_gemm_matches_cpu() {
        let (_d, stream) = dev_stream();
        let (n, k) = (8usize, 256usize);
        let kb = k / 32;
        let (rows, c) = (2usize, 128usize);
        // random weights: s8 data + f16-representable scales
        let mut seed = 0xC0FFEE_u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 33) as i32
        };
        let w_data: Vec<i8> = (0..n * kb * 32).map(|_| (rnd() % 256 - 128) as i8).collect();
        let w_scales: Vec<f32> = (0..n * kb)
            .map(|_| {
                let e = rnd() % 12 - 6;
                let m = 1 + (rnd() % 16);
                (m as f32 / 16.0) * (2.0f32).powi(e)
            })
            .chain(std::iter::repeat(0.0).take(4))
            .collect();
        let x: Vec<f32> = (0..k).map(|_| rnd() as f32 / 1e6).collect();

        let gd = CutileGdp::new();
        let out = gd.proj_out_view(&stream, n).unwrap();
        gd.proj_gemm(
            &stream,
            out,
            &up(&stream, &x),
            &up_generic::<i8>(stream.clone(), w_data.clone()),
            &up(&stream, &w_scales),
            n,
            kb,
            rows,
            c,
        )
        .unwrap();
        let got = down(&stream, &Arc::new(Arc::try_unwrap(gd.proj_out.take().unwrap()).unwrap()));
        for row in 0..n {
            let want = gdp_proj_gemm_ref(&x, &w_data, &w_scales, row, k);
            // cancellation-aware: |got-ref| <= 1e-4 * sum|terms| + 1e-6
            let terms: f64 = (0..k)
                .map(|i| {
                    let d = w_scales[row * kb + i / 32] as f64;
                    (w_data[row * kb * 32 + i] as f64) * d * x[i] as f64
                })
                .map(|t| t.abs())
                .sum();
            let diff = (got[row] as f64 - want).abs();
            assert!(
                diff <= 1e-4 * terms + 1e-6,
                "proj row={row} gpu={} cpu={want} diff={diff} terms={terms}"
            );
        }
    }

    /// The GDP conv1d (3 strided parts, silu at store) + hist roll vs
    /// scalar CPU twins.
    #[test]
    fn gdp_conv_hist_match_cpu() {
        let (_d, stream) = dev_stream();
        let (m, ks) = (4usize, 4usize);
        // three parts: q [64], k [128], v [64] -> channels 256
        let (pq, pk, pv) = (64usize, 128usize, 64usize);
        let channels = pq + pk + pv;
        let hist_rows = ks - 1;
        let c = 32usize;
        let mut seed = 0x5EED_u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 33) as f32) / 2.0e9 - 1.0
        };
        let xq: Vec<f32> = (0..m * pq).map(|_| rnd()).collect();
        let xk: Vec<f32> = (0..m * pk).map(|_| rnd()).collect();
        let xv: Vec<f32> = (0..m * pv).map(|_| rnd()).collect();
        let conv_w: Vec<f32> = (0..channels * ks).map(|_| rnd()).collect();
        let mut w_t = vec![0.0f32; ks * channels];
        for ki in 0..ks {
            for ch in 0..channels {
                w_t[ki * channels + ch] = conv_w[ch * ks + ki];
            }
        }
        let hist_in: Vec<f32> = (0..hist_rows * channels).map(|_| rnd()).collect();

        let gd = CutileGdp::new();
        let w_t_t = up(&stream, &w_t);
        let hist_t = up(&stream, &hist_in);
        // the hist ping-pong OUT buffer (owned; the roll writes it)
        let hist_out = up(&stream, &vec![0.0f32; hist_rows * channels]);
        let hist_out_view = unsafe {
            Tensor::<f32>::borrow_raw_parts(
                hist_out.device_pointer().cu_deviceptr(),
                hist_out.context().clone(),
                vec![(hist_rows * channels) as i32],
                vec![1],
            )
        };
        let x_all = [&xq, &xk, &xv];
        let parts = [pq, pk, pv];
        let offs = [0usize, pq, pq + pk];
        let mut conv_outs = Vec::new();
        for (pi, &pc) in parts.iter().enumerate() {
            let x_p = up(&stream, x_all[pi]);
            let conv_v = match pi {
                0 => gd.conv_q(&stream, m * pc).unwrap(),
                1 => gd.conv_k(&stream, m * pc).unwrap(),
                _ => gd.conv_v(&stream, m * pc).unwrap(),
            };
            gd.conv_part(
                &stream,
                conv_v,
                &x_p,
                &w_t_t,
                &hist_t,
                m,
                pc,
                c,
                channels,
                offs[pi],
                hist_rows,
                ks,
            )
            .unwrap();
            let conv_owner = match pi {
                0 => gd.conv_q.take().unwrap(),
                1 => gd.conv_k.take().unwrap(),
                _ => gd.conv_v.take().unwrap(),
            };
            conv_outs.push(down(&stream, &conv_owner));
            gd.hist_update_part(
                &stream,
                unsafe {
                    Tensor::<f32>::borrow_raw_parts(
                        hist_out_view.device_pointer().cu_deviceptr(),
                        hist_out_view.context().clone(),
                        vec![(hist_rows * channels) as i32],
                        vec![1],
                    )
                },
                &x_p,
                &hist_t,
                m,
                pc,
                c,
                channels,
                offs[pi],
                hist_rows,
            )
            .unwrap();
        }
        drop(hist_out_view);

        // CPU twins
        let silu = |v: f32| v / (1.0 + (-v).exp());
        for (pi, &pc) in parts.iter().enumerate() {
            let x_p = x_all[pi];
            for t in 0..m {
                for ch in 0..pc {
                    let mut acc = 0.0f32;
                    for ki in 0..ks {
                        let src_t = t as isize - hist_rows as isize + ki as isize;
                        let val = if src_t >= 0 {
                            x_p[src_t as usize * pc + ch]
                        } else {
                            hist_in[(hist_rows as isize + src_t) as usize * channels
                                + offs[pi]
                                + ch]
                        };
                        acc += val * conv_w[(offs[pi] + ch) * ks + ki];
                    }
                    let want = silu(acc);
                    let got = conv_outs[pi][t * pc + ch];
                    assert!(
                        (got - want).abs() < 1e-5,
                        "conv part={pi} t={t} ch={ch} gpu={got} cpu={want}"
                    );
                }
            }
        }
        // hist roll: new hist = rows [m, m+hist_rows) of [hist || x]
        let hist_got = down(&stream, &hist_out);
        for hi in 0..hist_rows {
            for ch in 0..channels {
                let src = m + hi;
                let want = if src >= hist_rows {
                    let (pi, lch) = if ch < pq {
                        (0, ch)
                    } else if ch < pq + pk {
                        (1, ch - pq)
                    } else {
                        (2, ch - pq - pk)
                    };
                    x_all[pi][(src - hist_rows) * parts[pi] + lch]
                } else {
                    hist_in[src * channels + ch]
                };
                let got = hist_got[hi * channels + ch];
                assert!(
                    (got - want).abs() < 1e-6,
                    "hist r={hi} ch={ch} gpu={got} cpu={want}"
                );
            }
        }
    }

    /// The Householder GDP recurrence vs the scalar CPU twin (band: the
    /// f32 lane-sum order vs the sequential dot).
    #[test]
    fn gdp_recurrent_matches_cpu() {
        let (_d, stream) = dev_stream();
        let (m, groups, hd, r, vpw) = (3usize, 2usize, 16usize, 2usize, 8usize);
        let m_pad = next_pow2(m);
        let qd = groups * hd;
        let kd = groups * hd * r;
        let vd = groups * vpw * r;
        let gd_dim = groups * hd;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut seed = 0x1234_u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 33) as f32) / 2.0e9 - 1.0
        };
        let q: Vec<f32> = (0..m * qd).map(|_| rnd()).collect();
        let k: Vec<f32> = (0..m * kd).map(|_| rnd()).collect();
        let v: Vec<f32> = (0..m * vd).map(|_| rnd()).collect();
        let alpha_raw: Vec<f32> = (0..m * groups).map(|_| rnd()).collect();
        let beta_raw: Vec<f32> = (0..m * groups * r).map(|_| rnd()).collect();
        let dt_b: Vec<f32> = (0..groups).map(|_| rnd()).collect();
        let a_log: Vec<f32> = (0..groups).map(|_| -0.5 - rnd()).collect();

        let gd = CutileGdp::new();
        let state = up(&stream, &vec![0.0f32; groups * hd * hd]);
        let out_t = up(&stream, &vec![0.0f32; gd_dim * m_pad]);
        let view = |t: &Arc<Tensor<f32>>, n: usize| unsafe {
            Tensor::<f32>::borrow_raw_parts(
                t.device_pointer().cu_deviceptr(),
                t.context().clone(),
                vec![n as i32],
                vec![1],
            )
        };
        gd.recurrent(
            &stream,
            view(&state, groups * hd * hd),
            view(&out_t, gd_dim * m_pad),
            &up(&stream, &q),
            &up(&stream, &k),
            &up(&stream, &v),
            &up(&stream, &alpha_raw),
            &up(&stream, &beta_raw),
            &up(&stream, &dt_b),
            &up(&stream, &a_log),
            m,
            groups,
            r,
            hd,
            vpw,
            m_pad,
            scale,
        )
        .unwrap();

        let mut cpu_state = vec![0.0f32; groups * hd * hd];
        let mut cpu_out_t = vec![0.0f32; gd_dim * m_pad];
        gdp_recurrent_ref(
            &q, &k, &v, &alpha_raw, &beta_raw, &dt_b, &a_log, &mut cpu_state,
            &mut cpu_out_t, m, groups, r, hd, vpw, m_pad, scale,
        );
        let got_state = down(&stream, &state);
        let got_out_t = down(&stream, &out_t);
        let mut worst = 0.0f32;
        for (g, r) in zip2(&got_state, &cpu_state) {
            let d = (g - r).abs();
            worst = worst.max(d);
            assert!(d < 2e-4, "state gpu={g} cpu={r} (worst {worst})");
        }
        for (g, r) in zip2(&got_out_t, &cpu_out_t) {
            let d = (g - r).abs();
            assert!(d < 2e-4, "out_t gpu={g} cpu={r}");
        }
    }

    /// The z-gate + per-group RMSNorm (nemochonk order) vs the CPU twin.
    #[test]
    fn gdp_norm_z_matches_cpu() {
        let (_d, stream) = dev_stream();
        let (m, groups, hd, vpw) = (2usize, 2usize, 8usize, 4usize);
        let m_pad = next_pow2(m);
        let gd_dim = groups * hd;
        let eps = 1e-6f32;
        let mut seed = 0x777_u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 33) as f32) / 2.0e9 - 1.0
        };
        let dn_out_t: Vec<f32> = (0..gd_dim * m_pad).map(|_| rnd()).collect();
        let z: Vec<f32> = (0..m * groups * vpw).map(|_| rnd()).collect();
        let norm_w: Vec<f32> = (0..groups * vpw).map(|_| rnd()).collect();

        let gd = CutileGdp::new();
        let out_v = gd.normed(&stream, m * groups * vpw).unwrap();
        gd.norm_z(
            &stream,
            out_v,
            &up(&stream, &dn_out_t),
            &up(&stream, &z),
            &up(&stream, &norm_w),
            eps,
            m,
            groups,
            hd,
            vpw,
            m_pad,
        )
        .unwrap();
        let normed_owner = gd.normed.take().unwrap();
        let got = down(&stream, &normed_owner);
        let want = gdp_norm_z_ref(
            &dn_out_t, &z, &norm_w, m, groups, hd, vpw, m_pad, eps,
        );
        for (g, r) in zip2(&got, &want) {
            assert!((g - r).abs() < 1e-5, "norm_z gpu={g} cpu={r}");
        }
    }
}
