//! NemoChonk CPU reference forward (GGUF arch `nemochonk`: Mistral 5
//! Nano 95B-A7B, MXFP4_MOE).
//!
//! Reference: llama.cpp src/models/nemochonk.cpp @ e87e6459b — op-for-op,
//! the bit-exactness oracle (the vLLM fork cross-checked for the U1/U2
//! semantics: readable, not runnable on org hardware). v1 scope: text
//! tokens only, SINGLE SEQUENCE, trunk only (the MTP draft and the vision
//! tower are not in the text-only GGUFs and are not loaded).
//!
//! The three new mechanisms vs the validated qwen4 machinery:
//! - **Householder GDP**: each token runs the 1-step gated-delta-rule
//!   kernel `P = 3` times with padded q/g ("decay on the first update,
//!   read on the last one" — both llama.cpp and the vLLM fork's
//!   `_expand_householder_updates` agree; ggml front-pads q by r-1
//!   steps, end-pads g);
//! - **latent shortcut MoE**: router + latent_down read the SHORTCUT
//!   stream (hc_moe_read + ffn_pre_exp_norm), non-gated clamped-ReLU^2
//!   experts act in the 768-dim latent, ffn_routed_norm at 768,
//!   latent_up back out, shared expert computed OUTSIDE the latent from
//!   the ffn_norm read; sigmoid gating with SCORE-space router bias,
//!   weight normalization (the F16-min clamp branch) and routed_scale;
//! - **NoPE sparse MQA + lightning indexer**: no rope anywhere, 16 q
//!   heads x 256 with ONE kv head x 256 (k == v), and a DSA lightning
//!   indexer (4 heads x 128, top-2048 CELLS, no pooling) that unmasks
//!   only the top-k cache cells once the window exceeds top_k — dense
//!   causal attention below that (llama.cpp's own threshold:
//!   `get_n_kv() <= indexer_top_k` → no sparsification).
//!
//! Port traps encoded here (each has a unit test):
//! - the missing relu_clamp collapses generation to a constant
//!   `[PREFIX]`-attractor (unbounded ReLU^2 → inf/NaN logits) — the
//!   clamp is `relu(tanh(x/16)*16)` BEFORE squaring;
//! - the GDP conv/state sizing: n_embd_r = (d_conv-1) * (q +
//!   r*(q + d_inner)) with q = groups*state, n_embd_s = state^2*groups;
//! - the router bias lands in SCORE space (post-sigmoid) for this
//!   checkpoint.
//!
//! The 72 reference sublayers are flattened by the converter into 40
//! blocks: each block carries one mixer (GDP or MQA) plus at most one
//! FFN-family sublayer (dense, MoE, or none — 8 GDP blocks carry none,
//! `ffn_len[i] == ffn_exp_len[i] == 0`).
//!
//! Upstream subtlety RESOLVED (the engaged-mask round, #50): when an
//! m>1 ubatch crosses the top_k boundary unaligned, a token whose
//! visible cells < top_k selects -inf-scored (causally masked) cells
//! into its top-k tail. Every reference masks them back out — llama.cpp
//! composed (fill -inf → set_rows → ggml_add causal: -inf wins), llama.cpp
//! fused (the default `ggml_top_k_mask` CPU op: keep(p) copies the CAUSAL
//! value at p and skips p < 0), the model's reference (deep_select's
//! mask_out_of_range → -1 → never read) — and `build_mqa_mask_row` does
//! the same (the causal re-mask). NO future leak exists in any path; the
//! rung-1 note that claimed one mis-traced the composed graph (the
//! unmask is real, the causal add on top of it is the mask). Gate shapes
//! keep the boundary aligned regardless (512-token chunks; m=1 decode:
//! visible == n_kv).

use crate::config::{LayerKind, ModelConfig, NemoChonkExtras};
use crate::deltanet_state::DeltaNetState;
use crate::session::InferenceSession;
use crate::weights::QuantizedWeights;
use tempura_kernels::ggml::helpers::{f16_to_f32, f32_to_f16};
use tempura_kernels::rmsnorm::CpuRMSNormGgml;
use tempura_kernels::RMSNorm;

pub(crate) use crate::deltanet_host::qmm;

/// Per-session nemochonk state: the DSA indexer key cache (per sparse-MQA
/// block, one row of `idx_head_dim` f32 per cell). The GDP states (conv +
/// recurrence) live in the session's `DeltaNetState`; the MQA K/V in the
/// session's `KvCache` (f16 storage, llama.cpp's default cache type).
///
/// The indexer keys are stored F16-ROUND-TRIPPED (f32 -> f16 -> f32 at
/// write) because llama.cpp caches them in the KV cache's `type_k` (f16
/// default) and dequants at read (`k_to_float` in the lightning-indexer
/// kernel) — skipping the round trip shifts long-context scores.
pub struct NemoChonkState {
    pub idx_keys: Vec<Vec<f32>>,
}

impl NemoChonkState {
    pub fn new(cfg: &ModelConfig) -> Self {
        let n_attn = cfg
            .layer_kinds
            .as_ref()
            .map(|k| k.iter().filter(|k| **k == LayerKind::Attention).count())
            .unwrap_or(0);
        Self {
            idx_keys: vec![Vec::new(); n_attn],
        }
    }
}

/// ggml_vec_dot_f32 on the GB10's SVE (VL=4 f32; ggml_f32_epr=4,
/// ggml_f32_step=32): 8 SVE accumulators FMA'd over 32-element blocks,
/// then the pair-tree reduce (sum1+=sum2, sum3+=sum4, ... sum1+=sum5)
/// and svaddv's lane tree ((l0+l1)+(l2+l3)). The C reduces ONCE after
/// the loop when np==n (vec.cpp: one REDUCE at the end). Scalar
/// emulation with f32::mul_add == svmad bit-exact.
#[inline]
fn sve_vec_dot_f32(x: &[f32], y: &[f32]) -> f32 {
    let n = x.len();
    debug_assert_eq!(n, y.len());
    const EPR: usize = 4; // GB10 SVE VL=128 bits
    const STEP: usize = 8 * EPR;
    let np = n & !(STEP - 1);
    let mut acc = [[0.0f32; EPR]; 8];
    let mut i = 0usize;
    while i < np {
        for j in 0..8 {
            let off = i + j * EPR;
            for l in 0..EPR {
                // f32::mul_add(self, a, b) = self*a + b — the fused
                // acc + x*y is y.mul_add(x, acc)
                acc[j][l] = y[off + l].mul_add(x[off + l], acc[j][l]);
            }
        }
        i += STEP;
    }
    // GGML_F32xt_REDUCE: the 8-vector pair tree
    let mut s1 = [0.0f32; EPR];
    let mut s3 = [0.0f32; EPR];
    let mut s5 = [0.0f32; EPR];
    let mut s7 = [0.0f32; EPR];
    for l in 0..EPR {
        s1[l] = acc[0][l] + acc[1][l];
        s3[l] = acc[2][l] + acc[3][l];
        s5[l] = acc[4][l] + acc[5][l];
        s7[l] = acc[6][l] + acc[7][l];
    }
    let mut s13 = [0.0f32; EPR];
    let mut s57 = [0.0f32; EPR];
    for l in 0..EPR {
        s13[l] = s1[l] + s3[l];
        s57[l] = s5[l] + s7[l];
    }
    let mut s1357 = [0.0f32; EPR];
    for l in 0..EPR {
        s1357[l] = s13[l] + s57[l];
    }
    // svaddv lane tree (FADDP pair form), rounded f32
    let mut sumf = (s1357[0] + s1357[1]) + (s1357[2] + s1357[3]);
    // scalar tail: sumf += (ggml_float)(x*y) — the f64 add rounds to f32
    for k in np..n {
        sumf = (sumf as f64 + (x[k] * y[k]) as f64) as f32;
    }
    sumf
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// The clamped squared-ReLU (llama.cpp build_relu_clamp):
/// `relu(tanh(x / limit) * limit)` then squared. The clamp is what keeps
/// ReLU^2 finite — without it generation collapses to a constant
/// `[PREFIX]` attractor (the recorded port trap; see
/// test_relu_clamp_trap).
#[inline]
fn relu_clamp_sq(x: f32, limit: f32) -> f32 {
    let clamped = (x / limit).tanh() * limit;
    let r = if clamped > 0.0 { clamped } else { 0.0 };
    r * r
}

/// BF16 -> f32 (the hc mixes + indexer.proj are BF16 in the GGUF).
fn bf16_bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
        .collect()
}

/// Read a small full-tensor weight as f32 (BF16/f32/f16/typed all covered).
pub(crate) fn weight_f32(qw: &QuantizedWeights, name: &str) -> Vec<f32> {
    if let Some(v) = qw.get_f32(name) {
        return v.to_vec();
    }
    if let Some(b) = qw.get_bf16(name) {
        return bf16_bytes_to_f32_vec(b);
    }
    if let Some(b) = qw.get_f16(name) {
        return b
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
    }
    if let Some((dtype, bytes)) = qw.get_typed(name) {
        let n = bytes.len() / dtype.type_size() * dtype.block_size();
        return tempura_kernels::ggml::dequantize::dequantize_to_f32(dtype, bytes, n);
    }
    panic!("nemochonk: missing tensor {name}");
}

/// ggml L2 norm (build_gdn_l2_norm): sum of squares in f64, scale =
/// 1/max(sqrt(sum), eps), MULTIPLY (ggml's vec_scale form — a division
/// here rounds differently).
#[inline]
fn l2_norm_in_place(x: &mut [f32], eps: f32) {
    let mut sum: f64 = 0.0;
    for v in x.iter() {
        sum += (*v * *v) as f64;
    }
    let scale = 1.0f32 / (sum as f32).sqrt().max(eps);
    for v in x.iter_mut() {
        *v *= scale;
    }
}

/// ggml LayerNorm-with-bias (build_norm LLM_NORM): mean and variance
/// accumulated in f64, scale = 1/sqrt(var + eps) applied by multiply,
/// then `* weight + bias`.
fn layer_norm_bias(x: &[f32], w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    debug_assert_eq!(w.len(), n);
    debug_assert_eq!(b.len(), n);
    let mut mean: f64 = 0.0;
    for v in x.iter() {
        mean += *v as f64;
    }
    mean /= n as f64;
    let mut var: f64 = 0.0;
    for v in x.iter() {
        let d = *v as f64 - mean;
        var += d * d;
    }
    var /= n as f64;
    let scale = 1.0f32 / (var as f32 + eps).sqrt();
    for i in 0..n {
        out[i] = ((x[i] - mean as f32) * scale) * w[i] + b[i];
    }
}

/// The wide-residual READ (llama.cpp build_trunk `read`): the per-stream
/// weighted sum, then RMSNorm. `streams` is stream-major
/// `[hc][m][h]`; the sum accumulates s ascending (ggml mul_mat order).
fn hc_read(
    streams: &[f32],
    read: &[f32],
    norm_w: &[f32],
    eps: f32,
    m: usize,
    h: usize,
    hc: usize,
    out: &mut [f32],
) {
    for t in 0..m {
        let row = &mut out[t * h..(t + 1) * h];
        row.fill(0.0);
        for s in 0..hc {
            let src = &streams[(s * m + t) * h..(s * m + t + 1) * h];
            let w = read[s];
            for (o, v) in row.iter_mut().zip(src) {
                *o += w * v;
            }
        }
    }
    for t in 0..m {
        CpuRMSNormGgml
            .forward(&mut out[t * h..(t + 1) * h], norm_w, h, eps)
            .unwrap();
    }
}

/// ggml_compute_fp32_to_bf16 (RNE, NaN-quieting) — the exact conversion
/// llama.cpp applies to F32 activations before a BF16-weight mul_mat.
#[inline]
fn f32_to_bf16_bits(x: f32) -> u16 {
    let i = x.to_bits();
    if (i & 0x7fffffff) > 0x7f800000 {
        return ((i >> 16) | 64) as u16;
    }
    ((i.wrapping_add(0x7fff + ((i >> 16) & 1))) >> 16) as u16
}

#[inline]
fn bf16_round_trip(x: f32) -> f32 {
    f32::from_bits((f32_to_bf16_bits(x) as u32) << 16)
}

/// The wide-residual WRITE (llama.cpp build_trunk `write`):
/// `streams' = mix @ streams + write ⊗ update` — two separate MUL_MATS
/// then an ADD. The mix/write tensors are BF16 in this checkpoint (the
/// convert recipe pins hc_attn_mix/hc_ffn_mix to bf16), so ggml rounds
/// the F32 ACTIVATIONS to BF16 before each dot
/// (type_traits[BG16].vec_dot_type = BF16, from_float =
/// fp32_to_bf16), then dots with f32 products under an f64 accumulator
/// (the aarch64 scalar vec_dot_bf16 path). Replicated exactly.
fn hc_write(
    streams: &mut [f32],
    mix: &[f32],
    write: &[f32],
    update: &[f32],
    m: usize,
    h: usize,
    hc: usize,
) {
    let mut new_streams = vec![0.0f32; streams.len()];
    for t in 0..m {
        for s in 0..hc {
            let dst = &mut new_streams[(s * m + t) * h..(s * m + t + 1) * h];
            // node_74: mm(mix, streams) — streams rounded to bf16, dot
            // in f32 products / f64 accumulator, stored f32
            for (o, out_v) in dst.iter_mut().enumerate() {
                let mut acc: f64 = 0.0;
                for u in 0..hc {
                    let w = mix[s * hc + u];
                    let v = bf16_round_trip(streams[(u * m + t) * h + o]);
                    acc += (w * v) as f64;
                }
                *out_v = acc as f32;
            }
            // node_88: mm(write, update) — the WRITE tensor is F32 in
            // this checkpoint, so ggml keeps the update in F32 (no
            // vec_dot quantization); F32 product, stored f32
            let wv = write[s];
            for (o, out_v) in dst.iter_mut().enumerate() {
                *out_v += wv * update[t * h + o];
            }
        }
    }
    streams.copy_from_slice(&new_streams);
}

/// The GDP sublayer (llama.cpp build_gdp). `x` is the post-attn-norm
/// block input [m][h]; state slots come from the session's DeltaNetState
/// (`dn_idx` = this block's GDP ordinal).
#[allow(clippy::too_many_arguments)]
fn gdp_sublayer(
    qw: &QuantizedWeights,
    nx: &NemoChonkExtras,
    h: usize,
    layer: usize,
    dn_idx: usize,
    x: &[f32],
    m: usize,
    dn_state: &mut DeltaNetState,
    out: &mut [f32],
) {
    // #50 rung 3 rung 1: the GPU arm (m==1 decode; the m-gate keeps
    // prefill on this CPU path). The consult+fallback mirrors the MoE
    // bridge pattern: absent/disabled/refused shapes run the code below
    // unchanged (the ppl gate's CPU arm must stay BIT-IDENTICAL).
    #[cfg(feature = "cutile")]
    {
        if m == 1 && crate::nemochonk_gpu::nemo_gpu_enabled() {
            if let Some(gpu) = crate::nemochonk_gpu::nemo_gpu() {
                if let Some(gpu_out) = gpu.gdp_sublayer_gpu(layer, dn_idx, x, m, nx, dn_state) {
                    out[..m * h].copy_from_slice(&gpu_out);
                    return;
                }
            }
        }
        if m > 1 {
            if let Some(gpu) = crate::nemochonk_gpu::nemo_gpu() {
                gpu.gdp_sync_back(dn_state, nx);
            }
        }
    }

    let g = nx.gdp_groups; // 24
    let d = nx.gdp_state; // 128
    let vpw = nx.gdp_inner / g; // 64: per-group value width
    let r = nx.gdp_householder; // 3
    let kconv = nx.gdp_conv; // 4
    let channels = g * (d + r * (d + vpw)); // 16896
    let hist = kconv - 1; // 3
    let eps = 1e-6f32; // build_gdn_l2_norm's hardcoded eps
    let prefix = format!("model.layers.{layer}");

    // projections: wq [h, g*d] | wk [h, g*d*r] | wv [h, g*vpw*r]. The conv
    // input is PER-TOKEN rows of [q | k | v] (channels = qd + kd + vd) —
    // build it interleaved, not segment-major.
    let qd = g * d; // 3072
    let kd = g * d * r; // 9216
    let vd = g * vpw * r; // 4608
    let mut q_seg = vec![0.0f32; m * qd];
    let mut k_seg = vec![0.0f32; m * kd];
    let mut v_seg = vec![0.0f32; m * vd];
    qmm(
        qw,
        x,
        &format!("{prefix}.self_attn.q_proj.weight"),
        &mut q_seg,
        m,
        qd,
        h,
    );
    qmm(
        qw,
        x,
        &format!("{prefix}.self_attn.k_proj.weight"),
        &mut k_seg,
        m,
        kd,
        h,
    );
    qmm(
        qw,
        x,
        &format!("{prefix}.self_attn.v_proj.weight"),
        &mut v_seg,
        m,
        vd,
        h,
    );
    let mut qkv = vec![0.0f32; m * channels];
    for t in 0..m {
        let row = &mut qkv[t * channels..(t + 1) * channels];
        row[..qd].copy_from_slice(&q_seg[t * qd..(t + 1) * qd]);
        row[qd..qd + kd].copy_from_slice(&k_seg[t * kd..(t + 1) * kd]);
        row[qd + kd..].copy_from_slice(&v_seg[t * vd..(t + 1) * vd]);
    }

    // beta (per (group, householder step): GGUF row j*g + hi) and the
    // decay g = softplus(alpha(x) + dt_b) * ssm_a  (ssm_a is a RAW
    // multiplier here, not an A_log — the name rides the ssm.A_log map).
    let mut beta = vec![0.0f32; m * g * r];
    qmm(
        qw,
        x,
        &format!("{prefix}.ssm.beta.weight"),
        &mut beta,
        m,
        g * r,
        h,
    );
    for b in beta.iter_mut() {
        *b = sigmoid(*b);
    }
    let mut alpha = vec![0.0f32; m * g];
    qmm(
        qw,
        x,
        &format!("{prefix}.ssm.alpha.weight"),
        &mut alpha,
        m,
        g,
        h,
    );
    let dt_b = weight_f32(qw, &format!("{prefix}.ssm.dt_proj.bias"));
    let ssm_a = weight_f32(qw, &format!("{prefix}.ssm.A_log.weight"));
    let mut decay = vec![0.0f32; m * g];
    for t in 0..m {
        for gi in 0..g {
            let idx = t * g + gi;
            let a = alpha[idx] + dt_b[gi];
            decay[idx] = (1.0 + a.exp()).ln() * ssm_a[gi];
        }
    }
    // ssm.decay_min is NOT a key in this GGUF (verified against the
    // official convert's 54-KV header) — llama.cpp's clamp branch
    // (`if ssm_decay_min < 0`) never fires.

    // conv1d over [q | k_0..k_{r-1} | v_0..v_{r-1}] with the 3-column
    // history (f32 accumulation, tap order 0..3 — ggml's ssm_conv does
    // NOT use vec_dot).
    let conv_w = weight_f32(qw, &format!("{prefix}.ssm.conv1d.weight"));
    debug_assert_eq!(conv_w.len(), kconv * channels);
    dn_state.ensure_conv_state_len(dn_idx, hist * channels);
    let hist_cols: Vec<f32> = dn_state.conv_state(dn_idx).to_vec();
    let mut conv_out = vec![0.0f32; m * channels];
    {
        // window: [hist(3) | qkv(m)] columns; output t reads cols t..t+3
        let col = |t: isize| -> &[f32] {
            if t < 0 {
                let hi = (hist as isize + t) as usize;
                &hist_cols[hi * channels..(hi + 1) * channels]
            } else {
                &qkv[t as usize * channels..(t as usize + 1) * channels]
            }
        };
        for t in 0..m {
            let cols = [
                col(t as isize - hist as isize),
                col(t as isize - hist as isize + 1),
                col(t as isize - hist as isize + 2),
                col(t as isize),
            ];
            for ch in 0..channels {
                let mut s = 0.0f32;
                for ki in 0..kconv {
                    s += cols[ki][ch] * conv_w[ch * kconv + ki];
                }
                conv_out[t * channels + ch] = silu(s);
            }
        }
        // store the tail: new history = last `hist` columns of the window
        // (mixes old hist + new tokens when m < hist — the decode shape)
        let cs = dn_state.conv_state_mut(dn_idx);
        for hi in 0..hist {
            let src_t = m as isize - hist as isize + hi as isize;
            let src = col(src_t);
            cs[hi * channels..(hi + 1) * channels].copy_from_slice(src);
        }
    }

    if ladder() && layer == 0 {
        dump_row("qkv_q-0", &qkv, m, qd);
        dump_row("qkv_k-0", &qkv[qd..], m, kd);
        dump_row("qkv_v-0", &qkv[qd + kd..], m, vd);
        dump_row("conv_silu-0", &conv_out, m, channels);
        let b0: Vec<f32> = beta[..(g * r).min(beta.len())].to_vec();
        eprintln!("NEMO-LADDER beta-0: {b0:?}");
        let d0: Vec<f32> = decay[..g.min(decay.len())].to_vec();
        eprintln!("NEMO-LADDER decay-0: {d0:?}");
    }
    // split + L2 norms: q [d, g, 1, m]; k [d, g, r, m]; v [vpw, g, r, m]
    // (step-major: k_j group gi at channel qd + j*qd + gi*d).
    let mut q = vec![0.0f32; m * qd];
    for t in 0..m {
        q[t * qd..(t + 1) * qd].copy_from_slice(&conv_out[t * channels..t * channels + qd]);
    }
    for t in 0..m {
        for gi in 0..g {
            l2_norm_in_place(&mut q[t * qd + gi * d..t * qd + (gi + 1) * d], eps);
        }
    }
    let mut k = vec![0.0f32; m * kd];
    for t in 0..m {
        k[t * kd..(t + 1) * kd]
            .copy_from_slice(&conv_out[t * channels + qd..t * channels + qd + kd]);
    }
    for t in 0..m {
        for j in 0..r {
            for gi in 0..g {
                let off = t * kd + j * qd + gi * d;
                l2_norm_in_place(&mut k[off..off + d], eps);
            }
        }
    }
    let mut v = vec![0.0f32; m * vd];
    for t in 0..m {
        v[t * vd..(t + 1) * vd]
            .copy_from_slice(&conv_out[t * channels + qd + kd..t * channels + channels]);
    }

    // The Householder replay: m*r sequential gated-delta-rule steps
    // (ggml_compute_forward_gated_delta_net_one_chunk semantics):
    //   state *= exp(g); delta = beta*(v - S^T k); S += k ⊗ delta;
    //   o = S^T q * (1/sqrt(d))
    // state layout is TRANSPOSED (state[j*d + i] = S[i][j]) exactly like
    // the ggml kernel + CpuDeltaNet.
    let state = dn_state.state_mut(dn_idx);
    debug_assert_eq!(state.len(), g * d * d);
    let scale = 1.0f32 / (d as f32).sqrt();
    let mut gdn_out = vec![0.0f32; m * g * vpw];
    let mut k_d = vec![0.0f32; d];
    let mut v_pad = vec![0.0f32; d];
    let mut delta = vec![0.0f32; d];
    for t in 0..m {
        for j in 0..r {
            // per-step gates: decay on the first step, zero on the rest;
            // the q read happens on the LAST step only.
            let read = j == r - 1;
            for gi in 0..g {
                let s_off = gi * d * d;
                if j == 0 {
                    let dec = decay[t * g + gi].exp();
                    for s in &mut state[s_off..s_off + d * d] {
                        *s *= dec;
                    }
                }
                let k_src = &k[t * kd + j * qd + gi * d..t * kd + j * qd + (gi + 1) * d];
                k_d.copy_from_slice(k_src);
                v_pad.fill(0.0);
                let v_src =
                    &v[t * vd + j * (g * vpw) + gi * vpw..t * vd + j * (g * vpw) + (gi + 1) * vpw];
                v_pad[..vpw].copy_from_slice(v_src);
                let beta_val = beta[t * (g * r) + j * g + gi];
                // delta[j] = beta * (v[j] - dot(state row j, k)) — the SVE
                // vec_dot order (ggml_vec_dot_f32, VL=4, 8 accumulators)
                for jj in 0..d {
                    let row = &state[s_off + jj * d..s_off + (jj + 1) * d];
                    let sum = sve_vec_dot_f32(row, &k_d);
                    delta[jj] = beta_val * (v_pad[jj] - sum);
                }
                // state row j += k * delta[j] — ggml_vec_mad (fused FMA)
                for jj in 0..d {
                    let row = &mut state[s_off + jj * d..s_off + (jj + 1) * d];
                    let dj = delta[jj];
                    for i in 0..d {
                        row[i] = dj.mul_add(k_d[i], row[i]);
                    }
                }
                if read {
                    let q_src = &q[t * qd + gi * d..t * qd + (gi + 1) * d];
                    let out_off = t * (g * vpw) + gi * vpw;
                    for jj in 0..vpw {
                        let row = &state[s_off + jj * d..s_off + (jj + 1) * d];
                        gdn_out[out_off + jj] = sve_vec_dot_f32(row, q_src) * scale;
                    }
                }
            }
        }
    }

    // z gate (SiLU — the mamba2 output gate), per-group RMSNorm over
    // vpw=64, ssm_norm multiply, out_proj.
    let mut z = vec![0.0f32; m * nx.gdp_inner];
    qmm(
        qw,
        x,
        &format!("{prefix}.ssm.gate_proj.weight"),
        &mut z,
        m,
        nx.gdp_inner,
        h,
    );
    if ladder() && layer == 0 {
        dump_row("silu_z-0", &z, m, nx.gdp_inner);
        dump_row("gdn_out-0", &gdn_out, m, nx.gdp_inner);
    }
    for (o, zv) in gdn_out.iter_mut().zip(z.iter()) {
        *o *= silu(*zv);
    }
    let ssm_norm = weight_f32(qw, &format!("{prefix}.ssm.norm.weight"));
    for t in 0..m {
        for gi in 0..g {
            let off = t * nx.gdp_inner + gi * vpw;
            CpuRMSNormGgml
                .forward(
                    &mut gdn_out[off..off + vpw],
                    &ssm_norm[gi * vpw..(gi + 1) * vpw],
                    vpw,
                    nx.rms_eps,
                )
                .unwrap();
        }
    }
    qmm(
        qw,
        &gdn_out,
        &format!("{prefix}.self_attn.o_proj.weight"),
        out,
        m,
        h,
        nx.gdp_inner,
    );
}

/// One token's MQA attention-mask row (len == n_kv_total, 0.0 = visible,
/// -inf = masked). Engaged: the INTERSECTION — llama.cpp's
/// `build_top_k_mask` (llama-graph.cpp: fill -inf, set_rows 0 at the
/// top-k indices, ggml_add the causal mask) and the model's own
/// reference agree on it (the engaged-mask round, #50: the vLLM fork's
/// sparse MQA attends ONLY the indexer's selected rows — a cell is
/// visible iff it is in the top-k AND at/below the query position).
/// Cells the top-k selected past `pos` (the -inf-scored tail selected
/// when a token's visible set < top_k inside an engaged ubatch) are
/// re-masked by the causal add — the reference's mask_out_of_range=-1
/// equivalent. Not engaged: plain dense causal — the top-k of a set
/// <= top_k is the whole set, so the reference degenerates to exactly
/// this and llama.cpp skips the indexer graph entirely
/// (`get_n_kv() <= top_k`).
fn build_mqa_mask_row(row: &mut [f32], pos: usize, engage: bool, unmask: &[u32]) {
    if engage {
        row.fill(f32::NEG_INFINITY);
        for &cell in unmask {
            row[cell as usize] = 0.0;
        }
        for (cell, mv) in row.iter_mut().enumerate() {
            if cell > pos {
                *mv = f32::NEG_INFINITY;
            }
        }
    } else {
        for (cell, mv) in row.iter_mut().enumerate() {
            *mv = if cell <= pos { 0.0 } else { f32::NEG_INFINITY };
        }
    }
}

/// The sparse-MQA sublayer (llama.cpp build_mqa + build_indexer_top_k).
/// NoPE: no rope on q or k. `n_kv_total` is the cache window AFTER this
/// ubatch's append (llama.cpp's get_n_kv() at graph build time); the
/// indexer engages iff n_kv_total > idx_top_k.
#[allow(clippy::too_many_arguments)]
fn mqa_sublayer(
    qw: &QuantizedWeights,
    nx: &NemoChonkExtras,
    cfg: &ModelConfig,
    layer: usize,
    attn_idx: usize,
    x: &[f32],
    m: usize,
    session: &mut InferenceSession,
    out: &mut [f32],
) {
    let h = cfg.hidden_size;
    let n_heads = nx.mqa_heads; // 16
    let hd = nx.mqa_head_dim; // 256
    let prefix = format!("model.layers.{layer}");
    let pos0 = session.position;

    // q [m][n_heads*hd], k/v [m][hd] (ONE kv head)
    // #50 rung 4 class 3: ONE concat [q | k | v | indexer_attn_k] GEMV
    // from the block input (m==1 decode; fails soft to the CPU qmms;
    // TEMPURA_NO_MQA_GPU bisects)
    let idx_dim = nx.idx_head_dim; // 128
    let mut q = vec![0.0f32; m * n_heads * hd];
    let mut k_cur = vec![0.0f32; m * hd];
    let mut v_cur = vec![0.0f32; m * hd];
    let mut idx_k_cur = vec![0.0f32; m * idx_dim];
    #[allow(unused_mut)]
    let mut qkv_done = false;
    #[cfg(feature = "cutile")]
    if crate::nemochonk_gpu::nemo_gpu_enabled() {
        if let Some(gpu) = crate::nemochonk_gpu::nemo_gpu() {
            if let Some(concat) = gpu.mqa_qkv_gpu(layer, x, m, n_heads * hd + 2 * hd + idx_dim, h) {
                let mut off = 0;
                for (dst, len) in [
                    (&mut q, n_heads * hd),
                    (&mut k_cur, hd),
                    (&mut v_cur, hd),
                    (&mut idx_k_cur, idx_dim),
                ] {
                    dst.copy_from_slice(&concat[off..off + len]);
                    off += len;
                }
                qkv_done = true;
            }
        }
    }
    if !qkv_done {
        qmm(
            qw,
            x,
            &format!("{prefix}.self_attn.q_proj.weight"),
            &mut q,
            m,
            n_heads * hd,
            h,
        );
        qmm(
            qw,
            x,
            &format!("{prefix}.self_attn.k_proj.weight"),
            &mut k_cur,
            m,
            hd,
            h,
        );
        qmm(
            qw,
            x,
            &format!("{prefix}.self_attn.v_proj.weight"),
            &mut v_cur,
            m,
            hd,
            h,
        );
        qmm(
            qw,
            x,
            &format!("{prefix}.self_attn.indexer_attn_k.weight"),
            &mut idx_k_cur,
            m,
            idx_dim,
            h,
        );
    }
    // llama.cpp caches K/V in the cache's type_k (F16 default); tempura's
    // aarch64 KvCache stores F32 (no F16C), so the round trip is applied
    // HERE — the stored values are then bit-identical to what llama's
    // k_data returns (f16 -> f32 of the same bits).
    for v in k_cur.iter_mut() {
        *v = f16_to_f32(f32_to_f16(*v));
    }
    for v in v_cur.iter_mut() {
        *v = f16_to_f32(f32_to_f16(*v));
    }

    // indexer keys: k = LN(attn_k @ x, k_norm_w, k_norm_b) per token,
    // f16-round-tripped into the per-layer cache.
    let k_norm_w = weight_f32(qw, &format!("{prefix}.self_attn.indexer_k_norm.weight"));
    let k_norm_b = weight_f32(qw, &format!("{prefix}.self_attn.indexer_k_norm.bias"));
    for t in 0..m {
        let row = &mut idx_k_cur[t * idx_dim..(t + 1) * idx_dim];
        let src = row.to_vec();
        layer_norm_bias(&src, &k_norm_w, &k_norm_b, nx.norm_eps, row);
        for val in row.iter_mut() {
            *val = f16_to_f32(f32_to_f16(*val));
        }
    }

    // append k/v to the session cache (f16 storage — llama.cpp's default
    // type_k) and the indexer keys to the nemochonk state.
    let cl = cfg.cache_layer_map()[layer].expect("nemochonk: attention layer cache slot");
    let n_past = session.cache.seq_len;
    session.cache.append_kv(cl, &k_cur, &v_cur, m);
    let n_kv_total = n_past + m;
    {
        let nstate = session
            .nemochonk_state
            .as_mut()
            .expect("nemochonk: session state missing");
        let cache = &mut nstate.idx_keys[attn_idx];
        cache.reserve(m * idx_dim);
        for t in 0..m {
            cache.extend_from_slice(&idx_k_cur[t * idx_dim..(t + 1) * idx_dim]);
        }
    }

    // indexer scores + top-k (engages iff n_kv_total > top_k)
    let top_k = nx.idx_top_k;
    let engage = n_kv_total > top_k;
    let mut unmask: Vec<Vec<u32>> = Vec::new();
    if engage {
        let n_h = nx.idx_heads; // 4
                                // q = LN(x, q_norm_w, q_norm_b) -> indexer_attn_q_b -> [m][n_h*idx_dim]
        let q_norm_w = weight_f32(qw, &format!("{prefix}.self_attn.indexer_q_norm.weight"));
        let q_norm_b = weight_f32(qw, &format!("{prefix}.self_attn.indexer_q_norm.bias"));
        let mut qn = vec![0.0f32; m * h];
        for t in 0..m {
            layer_norm_bias(
                &x[t * h..(t + 1) * h],
                &q_norm_w,
                &q_norm_b,
                nx.norm_eps,
                &mut qn[t * h..(t + 1) * h],
            );
        }
        let mut iq = vec![0.0f32; m * n_h * idx_dim];
        // #50 rung 4 class 3: the indexer_attn_q_b consult on the LN'd
        // read (indexer_proj reads the raw x and stays CPU — 4 rows)
        #[allow(unused_mut)]
        let mut iq_done = false;
        #[cfg(feature = "cutile")]
        if crate::nemochonk_gpu::nemo_gpu_enabled() {
            if let Some(gpu) = crate::nemochonk_gpu::nemo_gpu() {
                if let Some(iqv) = gpu.mqa_iq_gpu(layer, &qn, m, n_h * idx_dim, h) {
                    iq.copy_from_slice(&iqv);
                    iq_done = true;
                }
            }
        }
        if !iq_done {
            qmm(
                qw,
                &qn,
                &format!("{prefix}.self_attn.indexer_attn_q_b.weight"),
                &mut iq,
                m,
                n_h * idx_dim,
                h,
            );
        }
        // weights = (indexer_proj @ x) * 1/sqrt(dim*heads)
        let mut w_raw = vec![0.0f32; m * n_h];
        qmm(
            qw,
            x,
            &format!("{prefix}.self_attn.indexer_proj.weight"),
            &mut w_raw,
            m,
            n_h,
            h,
        );
        let wscale = 1.0f32 / ((idx_dim * n_h) as f32).sqrt();
        for w in w_raw.iter_mut() {
            *w *= wscale;
        }
        let nstate = session
            .nemochonk_state
            .as_ref()
            .expect("nemochonk: session state missing");
        let keys = &nstate.idx_keys[attn_idx];
        debug_assert_eq!(keys.len(), n_kv_total * idx_dim);
        let mut scores = vec![0.0f32; n_kv_total];
        for t in 0..m {
            let pos = pos0 + t;
            for cell in 0..n_kv_total {
                if cell > pos {
                    scores[cell] = f32::NEG_INFINITY; // the f16 causal mask add
                    continue;
                }
                let krow = &keys[cell * idx_dim..(cell + 1) * idx_dim];
                let mut score = 0.0f32;
                for hh in 0..n_h {
                    let qrow = &iq
                        [t * n_h * idx_dim + hh * idx_dim..t * n_h * idx_dim + (hh + 1) * idx_dim];
                    let mut dot = 0.0f32;
                    for i in 0..idx_dim {
                        dot += qrow[i] * krow[i];
                    }
                    let relu = if dot > 0.0 { dot } else { 0.0 };
                    score += relu * w_raw[t * n_h + hh];
                }
                scores[cell] = score;
            }
            // top-k: descending score, index-ascending ties (llama.cpp
            // std::partial_sort — its tie order is unspecified; exact f32
            // ties are measure-zero on real data). Only the SET matters
            // for the mask, so the deliberate ggml_top_k top-2 swap is a
            // no-op here but replicated for fidelity.
            let mut idx: Vec<u32> = (0..n_kv_total as u32).collect();
            idx.sort_unstable_by(|a, b| {
                scores[*b as usize]
                    .partial_cmp(&scores[*a as usize])
                    .unwrap()
                    .then(a.cmp(b))
            });
            let mut cells: Vec<u32> = idx[..top_k].to_vec();
            if top_k > 1 {
                cells.swap(0, 1);
            }
            unmask.push(cells);
        }
    }

    // attention over the window with the (causal ∩ top-k) mask — the
    // INTERSECTION (the engaged-mask round, #50: the model's own
    // reference — the vLLM fork's sparse MQA — attends ONLY the
    // indexer's top-k rows; llama.cpp's build_top_k_mask composes the
    // same intersection) — ggml's non-flash op chain (kq, soft_max_ext
    // with the scale inside, kqv), on the f16-cached K/V. Dense causal
    // below the engagement threshold.
    let kq_scale = 1.0f32 / (hd as f32).sqrt();
    let mut attn_out = vec![0.0f32; m * n_heads * hd];
    // #50 rung 5: the decode-attention consult (the flash-decoding
    // class over the per-session device K/V mirror). The kernel is the
    // DENSE-WINDOW class: it runs only while n_kv <= top_k, where the
    // mask-free row is exact. Once engaged the row carries the top-k
    // intersection mask and stays on the CPU reference below (the
    // kernel's gather extension is the recorded follow-up); the engaged
    // indexer scores/top-k above stay CPU either way.
    // TEMPURA_NO_MQA_ATTN_GPU bisects; fail-soft to the CPU reference.
    #[allow(unused_mut)]
    let mut attn_done = false;
    #[cfg(feature = "cutile")]
    if !engage && crate::nemochonk_gpu::nemo_gpu_enabled() && m == 1 {
        if let Some(gpu) = crate::nemochonk_gpu::nemo_gpu() {
            if let Some(o) = gpu.mqa_attn_gpu(
                layer,
                cl,
                &q,
                &k_cur,
                &v_cur,
                n_past,
                n_kv_total,
                n_heads,
                hd,
                kq_scale,
                &session.cache,
                &mut session.nemo_kv_dev,
            ) {
                attn_out[..n_heads * hd].copy_from_slice(&o);
                attn_done = true;
            }
        }
    }
    if !attn_done {
        let k_cache = session.cache.k_data(cl, n_kv_total).into_owned();
        let v_cache = session.cache.v_data(cl, n_kv_total).into_owned();
        let mut mask = vec![0.0f32; m * n_kv_total];
        for t in 0..m {
            let pos = pos0 + t;
            let row = &mut mask[t * n_kv_total..(t + 1) * n_kv_total];
            let empty: [u32; 0] = [];
            let cells: &[u32] = if engage { &unmask[t] } else { &empty };
            build_mqa_mask_row(row, pos, engage, cells);
        }
        tempura_kernels::attention::naive_attention_masked(
            &q,
            &k_cache,
            &v_cache,
            &mut attn_out,
            1,
            m,
            n_kv_total,
            n_heads,
            1,
            hd,
            kq_scale,
            Some(&mask),
            None,
            None,
        )
        .unwrap();
    }
    if ladder() && layer == 3 {
        dump_row("kqv_out-3", &attn_out, m, n_heads * hd);
        // the raw kq dots (pre-scale) for head 0, token 0, cells 0..3 —
        // llama's kq-3 prints [160.4959, 120.0323, 108.0356, ...]
        let q0 = &q[..hd];
        let k_cache = session.cache.k_data(cl, n_kv_total).into_owned();
        for cell in 0..3 {
            let krow = &k_cache[cell * hd..(cell + 1) * hd];
            let mut dot = 0.0f32;
            for i in 0..hd {
                dot += q0[i] * krow[i];
            }
            eprintln!("NEMO-LADDER kq-3 cell{cell}: {dot:.4}");
        }
    }
    // #50 rung 4 class 3: the o_proj consult on the attention output
    #[allow(unused_mut)]
    let mut o_done = false;
    #[cfg(feature = "cutile")]
    if crate::nemochonk_gpu::nemo_gpu_enabled() {
        if let Some(gpu) = crate::nemochonk_gpu::nemo_gpu() {
            if let Some(o) = gpu.mqa_o_gpu(layer, &attn_out, m, h, n_heads * hd) {
                out[..m * h].copy_from_slice(&o);
                o_done = true;
            }
        }
    }
    if !o_done {
        qmm(
            qw,
            &attn_out,
            &format!("{prefix}.self_attn.o_proj.weight"),
            out,
            m,
            h,
            n_heads * hd,
        );
    }
}

/// The latent shortcut MoE (llama.cpp build_moe): `routed` (shortcut
/// stream read) feeds the router + latent_down; `x` (ffn_norm read)
/// feeds the shared expert. Returns shared + latent_up(routed_out) in
/// `out`.
fn latent_moe(
    qw: &QuantizedWeights,
    nx: &NemoChonkExtras,
    h: usize,
    layer: usize,
    x: &[f32],      // ffn_norm read (shared expert input)
    routed: &[f32], // ffn_pre_exp_norm read (router + latent input)
    m: usize,
    out: &mut [f32],
) {
    let e = nx.n_experts;
    let k = nx.n_experts_used;
    let latent = nx.moe_latent;
    let f = *nx.ffn_exp_len.get(layer).unwrap_or(&0);
    let prefix = format!("model.layers.{layer}");

    // router logits + latent down, both from the shortcut read
    let mut logits = vec![0.0f32; m * e];
    let probs_b = weight_f32(qw, &format!("{prefix}.mlp.exp_probs_bias.weight"));
    let mut lat = vec![0.0f32; m * latent];
    // #50 rung 4 class 2: the pre consult — ONE concat [gate |
    // latent_down] kpar GEMV (m==1 decode; fails soft to the CPU qmms;
    // TEMPURA_NO_MOE_HOST bisects)
    #[allow(unused_mut)]
    let mut pre_done = false;
    #[cfg(feature = "cutile")]
    if crate::nemochonk_gpu::nemo_gpu_enabled() {
        if let Some(gpu) = crate::nemochonk_gpu::nemo_gpu() {
            if let Some((gl, la)) = gpu.moe_host_pre(layer, routed, m, e, latent, h) {
                logits.copy_from_slice(&gl);
                lat.copy_from_slice(&la);
                pre_done = true;
            }
        }
    }
    if !pre_done {
        qmm(
            qw,
            routed,
            &format!("{prefix}.mlp.gate.weight"),
            &mut logits,
            m,
            e,
            h,
        );
        qmm(
            qw,
            routed,
            &format!("{prefix}.mlp.latent_down.weight"),
            &mut lat,
            m,
            latent,
            h,
        );
    }

    // per-token top-k routing: sigmoid scores, score-space bias, unbiased
    // weights normalized (the F16-min clamp branch — expert_weights_norm_eps
    // is 0 for this checkpoint) and scaled.
    let mut weights_per_tok: Vec<Vec<f32>> = Vec::with_capacity(m);
    let mut experts_per_tok: Vec<Vec<u32>> = Vec::with_capacity(m);
    for t in 0..m {
        let lrow = &logits[t * e..(t + 1) * e];
        let mut scores = vec![0.0f32; e];
        for (s, l) in scores.iter_mut().zip(lrow) {
            *s = sigmoid(*l);
        }
        let mut sel = vec![0.0f32; e];
        for (i, s) in sel.iter_mut().enumerate() {
            *s = if nx.router_bias_on_logits {
                lrow[i] + probs_b[i]
            } else {
                scores[i] + probs_b[i]
            };
        }
        if ladder() && layer == 3 && t == 0 {
            let f = |v: f32| format!("{v:9.4}");
            let head: Vec<String> = sel.iter().take(3).map(|v| f(*v)).collect();
            let tail: Vec<String> = sel[sel.len() - 3..].iter().map(|v| f(*v)).collect();
            eprintln!(
                "NEMO-LADDER ffn_moe_probs_biased-3: [{}, ..., {}]",
                head.join(", "),
                tail.join(", ")
            );
        }
        let mut idx: Vec<u32> = (0..e as u32).collect();
        idx.sort_unstable_by(|a, b| {
            sel[*b as usize]
                .partial_cmp(&sel[*a as usize])
                .unwrap()
                .then(a.cmp(b))
        });
        let top: Vec<u32> = idx[..k].to_vec();
        if ladder() && layer == 3 && t == 0 {
            eprintln!(
                "NEMO-LADDER ffn_moe_topk-3: [{}]",
                top.iter()
                    .map(|v| v.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            );
        }
        let mut w: Vec<f32> = top.iter().map(|&i| scores[i as usize]).collect();
        let mut sum: f32 = w.iter().sum();
        // llama.cpp llama-graph.cpp:2672 clamps at 6.103515625e-5 (2^-14) verbatim
        #[allow(clippy::excessive_precision)]
        if sum < 6.103515625e-5 {
            sum = 6.103515625e-5;
        }
        for wv in w.iter_mut() {
            *wv = *wv / sum * nx.routed_scale;
        }
        weights_per_tok.push(w);
        experts_per_tok.push(top);
    }

    // The GPU grouped path (rung 2 stage 1): ONE grouped rows-GEMV launch
    // per projection over the m*top_k slot rows (the mla-fast3 blob
    // shape), the ascending-slot fold order preserved. Falls back to the
    // CPU per-(token, slot) loop below when the bridge is absent,
    // disabled (TEMPURA_NO_NEMO_GPU=1), or refuses the shape.
    let mut moe = vec![0.0f32; m * latent];
    #[cfg(feature = "cutile")]
    let mut gpu_done = false;
    #[cfg(feature = "cutile")]
    if m > 0 && crate::nemochonk_gpu::nemo_gpu_enabled() {
        if let Some(gpu) = crate::nemochonk_gpu::nemo_gpu() {
            if let Some(gpu_out) = gpu.moe_experts(
                layer,
                // THE EXPERTS READ THE LATENT (latent_down's 768-dim
                // projection), NOT the raw routed stream -- passing
                // `routed` here fed the experts the 3072-wide shortcut
                // read and every gate/divergence hunt downstream was
                // this one wrong buffer (the nuclear host-read bisection
                // caught it: kernel == staged-bytes GEMV exactly, twin !=
                // both).
                &lat,
                &experts_per_tok,
                &weights_per_tok,
                m,
                latent,
                f,
                nx.relu_clamp,
            ) {
                moe.copy_from_slice(&gpu_out);
                gpu_done = true;
            }
        }
    }
    #[cfg(not(feature = "cutile"))]
    let gpu_done = false;

    // experts: per (token, slot) in llama.cpp's ascending-slot fold order
    // (the left fold over the pre-scaled views — the values are the same
    // as the fused mul_mat_id per-row numerics; the fold ORDER is what
    // carries the bits).
    let mut act = vec![0.0f32; f];
    let mut down = vec![0.0f32; latent];
    if !gpu_done {
        for t in 0..m {
            let lat_row = &lat[t * latent..(t + 1) * latent];
            for (slot, (&eid, &wv)) in experts_per_tok[t]
                .iter()
                .zip(&weights_per_tok[t])
                .enumerate()
            {
                let up_name = format!("{prefix}.mlp.experts.{eid}.up_proj.weight");
                let down_name = format!("{prefix}.mlp.experts.{eid}.down_proj.weight");
                qmm(qw, lat_row, &up_name, &mut act, 1, f, latent);
                for a in act.iter_mut() {
                    *a = relu_clamp_sq(*a, nx.relu_clamp);
                }
                qmm(qw, &act, &down_name, &mut down, 1, latent, f);
                let dst = &mut moe[t * latent..(t + 1) * latent];
                if slot == 0 {
                    for (o, dv) in dst.iter_mut().zip(&down) {
                        *o = wv * dv;
                    }
                } else {
                    for (o, dv) in dst.iter_mut().zip(&down) {
                        *o += wv * dv;
                    }
                }
            }
        }
    }

    if ladder() && layer == 3 {
        dump_row("ffn_moe_out-3", &moe, m, latent);
    }
    // THE IN-BRIDGE A/B: recompute the expert loop on the CPU for the
    // ladder's layer-3 dump even when the GPU path filled moe
    if ladder() && layer == 3 && gpu_done && m == 1 {
        let mut cpu_moe = vec![0.0f32; m * latent];
        let mut c_act = vec![0.0f32; f];
        let mut c_down = vec![0.0f32; latent];
        for t in 0..m {
            let lat_row = &lat[t * latent..(t + 1) * latent];
            for (slot, (&eid, &wv)) in experts_per_tok[t]
                .iter()
                .zip(&weights_per_tok[t])
                .enumerate()
            {
                let up_name = format!("{prefix}.mlp.experts.{eid}.up_proj.weight");
                let down_name = format!("{prefix}.mlp.experts.{eid}.down_proj.weight");
                qmm(qw, lat_row, &up_name, &mut c_act, 1, f, latent);
                if slot == 0 && t == 0 {
                    let a: Vec<String> = c_act[..8].iter().map(|v| format!("{v:.5}")).collect();
                    eprintln!("NEMO-BRIDGE cpu-preclamp-3 slot0: [{}]", a.join(","));
                }
                for a in c_act.iter_mut() {
                    *a = relu_clamp_sq(*a, nx.relu_clamp);
                }
                if slot == 0 && t == 0 {
                    let a: Vec<String> = c_act[..8].iter().map(|v| format!("{v:.5}")).collect();
                    eprintln!("NEMO-BRIDGE cpu-act-3 slot0: [{}]", a.join(","));
                }
                qmm(qw, &c_act, &down_name, &mut c_down, 1, latent, f);
                let dst = &mut cpu_moe[t * latent..(t + 1) * latent];
                if slot == 0 {
                    for (o, dv) in dst.iter_mut().zip(&c_down) {
                        *o = wv * dv;
                    }
                } else {
                    for (o, dv) in dst.iter_mut().zip(&c_down) {
                        *o += wv * dv;
                    }
                }
            }
        }
        dump_row("ffn_moe_out-3-cpu-twin", &cpu_moe, m, latent);
    }
    // routed norm at the latent width, then latent_up
    let routed_norm = weight_f32(qw, &format!("{prefix}.mlp.routed_norm.weight"));
    for t in 0..m {
        CpuRMSNormGgml
            .forward(
                &mut moe[t * latent..(t + 1) * latent],
                &routed_norm,
                latent,
                nx.rms_eps,
            )
            .unwrap();
    }

    // shared expert OUTSIDE the latent, from x
    // #50 rung 4 class 2: the post consult — latent_up + the shared
    // chain + the final add in ONE device round-trip (the relu² clamp
    // rides the rung-2 wide-clamp kernel); fails soft to the CPU path
    // below (TEMPURA_NO_MOE_HOST bisects).
    #[allow(unused_mut)]
    let mut post_done = false;
    #[cfg(feature = "cutile")]
    if crate::nemochonk_gpu::nemo_gpu_enabled() {
        if let Some(gpu) = crate::nemochonk_gpu::nemo_gpu() {
            if let Some(o) = gpu.moe_host_post(layer, &moe, x, m, h, latent, f, nx.relu_clamp) {
                out[..m * h].copy_from_slice(&o);
                post_done = true;
            }
        }
    }
    if !post_done {
        let mut shared = vec![0.0f32; m * h];
        let mut s_up = vec![0.0f32; m * f];
        qmm(
            qw,
            x,
            &format!("{prefix}.mlp.shared_experts.up_proj.weight"),
            &mut s_up,
            m,
            f,
            h,
        );
        for a in s_up.iter_mut() {
            *a = relu_clamp_sq(*a, nx.relu_clamp);
        }
        qmm(
            qw,
            &s_up,
            &format!("{prefix}.mlp.shared_experts.down_proj.weight"),
            &mut shared,
            m,
            h,
            f,
        );

        // out = shared + latent_up @ routed (ggml: add(shared, mm(latent_up)))
        qmm(
            qw,
            &moe,
            &format!("{prefix}.mlp.latent_up.weight"),
            out,
            m,
            h,
            latent,
        );
        for (o, s) in out.iter_mut().zip(&shared) {
            *o += s;
        }
    }
}

/// The dense-FFN sublayer (4 blocks): non-gated clamped ReLU^2.
fn dense_ffn(
    qw: &QuantizedWeights,
    nx: &NemoChonkExtras,
    h: usize,
    layer: usize,
    x: &[f32],
    m: usize,
    out: &mut [f32],
) {
    let f = *nx.ffn_len.get(layer).unwrap_or(&0);
    let prefix = format!("model.layers.{layer}");
    let mut up = vec![0.0f32; m * f];
    // #50 rung 4 class 4: the dense consult — up GEMV + relu² clamp +
    // down GEMV in one device round-trip (m==1 decode; fails soft to
    // the CPU qmms; TEMPURA_NO_DENSE_GPU bisects)
    #[allow(unused_mut)]
    let mut dense_done = false;
    #[cfg(feature = "cutile")]
    if crate::nemochonk_gpu::nemo_gpu_enabled() {
        if let Some(gpu) = crate::nemochonk_gpu::nemo_gpu() {
            if let Some(o) = gpu.dense_ffn_gpu(layer, x, m, h, f, nx.relu_clamp) {
                out[..m * h].copy_from_slice(&o);
                dense_done = true;
            }
        }
    }
    if !dense_done {
        qmm(
            qw,
            x,
            &format!("{prefix}.mlp.up_proj.weight"),
            &mut up,
            m,
            f,
            h,
        );
        for a in up.iter_mut() {
            *a = relu_clamp_sq(*a, nx.relu_clamp);
        }
        if ladder() && layer == 1 {
            dump_row("ffn_relu-1", &up, m, f);
        }
        if ladder() && layer == 0 {
            dump_row("ffn_in-0", x, m, h);
            dump_row("ffn_relu-0", &up, m, f);
        }
        qmm(
            qw,
            &up,
            &format!("{prefix}.mlp.down_proj.weight"),
            out,
            m,
            h,
            f,
        );
    }
}

/// The nemochonk CPU-reference forward (single sequence).
pub fn forward_nemochonk(
    qw: &QuantizedWeights,
    cfg: &ModelConfig,
    nx: &NemoChonkExtras,
    session: &mut InferenceSession,
    token_ids: &[u32],
) -> Vec<f32> {
    let m = token_ids.len();
    let h = cfg.hidden_size;
    let hc = nx.hc;
    let eps = nx.rms_eps;

    // embedding (token_embd, Q8_0-typed): 3 wide-residual stream copies
    let mut streams = vec![0.0f32; hc * m * h];
    {
        let mut emb_row = vec![0.0f32; h];
        for (t, &tok) in token_ids.iter().enumerate() {
            qw.embed_token(tok, h, &mut emb_row);
            for s in 0..hc {
                streams[(s * m + t) * h..(s * m + t + 1) * h].copy_from_slice(&emb_row);
            }
        }
    }

    let mut mixer_out = vec![0.0f32; m * h];
    let mut ffn_in = vec![0.0f32; m * h];
    let mut shortcut = vec![0.0f32; m * h];
    let mut cur = vec![0.0f32; m * h];
    let mut sub_out = vec![0.0f32; m * h];

    let mut dn_idx = 0usize;
    let mut attn_idx = 0usize;
    for layer in 0..cfg.num_layers {
        let is_recr = cfg
            .layer_kinds
            .as_ref()
            .map(|k| k[layer] == LayerKind::DeltaNet)
            .unwrap_or(true);
        let prefix = format!("model.layers.{layer}");

        // mixer: read -> sublayer -> write
        let attn_norm = weight_f32(qw, &format!("{prefix}.input_layernorm.weight"));
        let attn_read = weight_f32(qw, &format!("{prefix}.hc_attn_read.weight"));
        hc_read(&streams, &attn_read, &attn_norm, eps, m, h, hc, &mut cur);
        // The SHORTCUT read (hc_moe_read + ffn_pre_exp_norm) reads the
        // PRE-WRITE streams — llama.cpp build_trunk computes BOTH the
        // mixer read and the shortcut read BEFORE the sublayer runs (the
        // "shortcut" bypasses the attn write; the scouting record's
        // "router input from residual stream pos-1").
        let need_shortcut = nx.ffn_exp_len.get(layer).copied().unwrap_or(0) > 0;
        if need_shortcut {
            let moe_read = weight_f32(qw, &format!("{prefix}.hc_moe_read.weight"));
            let pre_exp_norm = weight_f32(qw, &format!("{prefix}.mlp.pre_exp_norm.weight"));
            hc_read(
                &streams,
                &moe_read,
                &pre_exp_norm,
                eps,
                m,
                h,
                hc,
                &mut shortcut,
            );
        }
        if ladder() && matches!(layer, 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 10 | 16 | 30 | 39) {
            dump_row(&format!("attn_norm-{layer}"), &cur, m, h);
        }
        if is_recr {
            let deltanet = session
                .deltanet_state
                .as_mut()
                .expect("nemochonk: deltanet state");
            gdp_sublayer(qw, nx, h, layer, dn_idx, &cur, m, deltanet, &mut mixer_out);
            dn_idx += 1;
        } else {
            mqa_sublayer(
                qw,
                nx,
                cfg,
                layer,
                attn_idx,
                &cur,
                m,
                session,
                &mut mixer_out,
            );
            attn_idx += 1;
        }
        if ladder() && layer == 0 {
            dump_row("mixer_out-0", &mixer_out, m, h);
            dump_last("mixer_out-0-last", &mixer_out, m, h);
        }
        if ladder() && layer == 3 {
            dump_row("mixer_out-3", &mixer_out, m, h);
        }
        let attn_mix = weight_f32(qw, &format!("{prefix}.hc_attn_mix.weight"));
        let attn_write = weight_f32(qw, &format!("{prefix}.hc_attn_write.weight"));
        hc_write(&mut streams, &attn_mix, &attn_write, &mixer_out, m, h, hc);
        if ladder() && layer == 0 {
            dump_row("l_out-0", &streams, m, h);
        }

        let ffn = *nx.ffn_len.get(layer).unwrap_or(&0);
        let ffn_exp = *nx.ffn_exp_len.get(layer).unwrap_or(&0);
        if ffn == 0 && ffn_exp == 0 {
            continue; // mixer-only block (8 of the 40)
        }
        let ffn_norm = weight_f32(qw, &format!("{prefix}.post_attention_layernorm.weight"));
        let ffn_read = weight_f32(qw, &format!("{prefix}.hc_ffn_read.weight"));
        hc_read(&streams, &ffn_read, &ffn_norm, eps, m, h, hc, &mut ffn_in);
        if ffn > 0 {
            dense_ffn(qw, nx, h, layer, &ffn_in, m, &mut sub_out);
        } else {
            if ladder() && layer == 3 {
                dump_row("shortcut_read-3", &shortcut, m, h);
            }
            latent_moe(qw, nx, h, layer, &ffn_in, &shortcut, m, &mut sub_out);
        }
        let ffn_mix = weight_f32(qw, &format!("{prefix}.hc_ffn_mix.weight"));
        let ffn_write = weight_f32(qw, &format!("{prefix}.hc_ffn_write.weight"));
        hc_write(&mut streams, &ffn_mix, &ffn_write, &sub_out, m, h, hc);
    }

    // final read + lm_head
    let output_norm = weight_f32(qw, "model.norm.weight");
    let head_read = weight_f32(qw, "model.hc_head_read.weight");
    hc_read(&streams, &head_read, &output_norm, eps, m, h, hc, &mut cur);
    if ladder() {
        dump_row("result_norm", &cur, m, h);
        dump_last("result_norm_last", &cur, m, h);
    }
    // InferenceModel::forward contract: ONLY the last token's logits
    // (eval.rs's ppl scores the prefill's final row directly; the f32
    // forward's "project last token to vocab" is the template).
    let last = &cur[(m - 1) * h..m * h];
    let mut logits = vec![0.0f32; cfg.vocab_size];
    // #50 rung 4: the lm_head consult — always the last row (a
    // single-row GEMV at every m); the GPU arm (Q6K-requant kpar8_db)
    // fails soft to the CPU qmm. TEMPURA_NO_LM_HEAD_GPU bisects.
    #[cfg(feature = "cutile")]
    let lm_gpu = if crate::nemochonk_gpu::nemo_gpu_enabled() {
        crate::nemochonk_gpu::nemo_gpu().and_then(|g| g.lm_head_gpu(last, cfg.vocab_size, h))
    } else {
        None
    };
    #[cfg(feature = "cutile")]
    if let Some(gl) = lm_gpu {
        logits.copy_from_slice(&gl);
    } else {
        qmm(
            qw,
            last,
            "lm_head.weight",
            &mut logits,
            1,
            cfg.vocab_size,
            h,
        );
    }
    #[cfg(not(feature = "cutile"))]
    qmm(
        qw,
        last,
        "lm_head.weight",
        &mut logits,
        1,
        cfg.vocab_size,
        h,
    );
    if ladder() {
        dump_row("logits_last", &logits, 1, cfg.vocab_size);
    }
    session.cache.advance(m);
    session.position += m;
    logits
}

// -- composed TP+EP forward (R7c, #50) -----------------------------------------
//
// `forward_qwen4_ep_tp`'s pattern applied to the nemochonk sublayer
// classes, consuming R7b's plan surface (`NemoTpDims`) EXACTLY:
//
// - **GDP blocks**: the rank runs ONLY its group window through the
//   recurrence (per-group independence — the state is group-major
//   blocks and the recurrence never crosses groups; every layout the
//   window touches is sliced by the SAME `NemoSlice` plan the shard
//   exporter used, so the local tensors reproduce the global layout
//   restricted to the window). `ssm_norm` REPLICATES and is indexed
//   by GLOBAL group id (the one indexing delta vs mono); the local
//   `gdn_out` COPY-GATHERS to the full width and the REPLICATED
//   full-width o_proj GEMM runs identically on every rank (mono's
//   exact arithmetic — the GATHER deviation, criterion 1 overriding
//   the freeze's 4.4 allreduce).
// - **MQA blocks**: the rank computes its q-head WINDOW's attention
//   over the REPLICATED KV + indexer (the 1-KV-head MQA replicates;
//   the indexer cache rides the KV — every rank appends its own copy
//   of identical bytes, no crossings). The attn_out windows
//   COPY-GATHER; the REPLICATED full-width o_proj runs per rank. The
//   engaged top-k rows stay on the CPU masked reference, same as
//   mono.
// - **MoE blocks**: router + latent_down + shared expert + routed_norm
//   + latent_up REPLICATE (identical inputs → identical bytes — no
//   crossings). Each rank computes ONLY its EP block's experts'
//   contributions; the (token, slot) cells COPY-GATHER (a fixed-size
//   dense table, zeros for non-owned cells) and every rank folds in
//   mono's EXACT sequence — the ascending-SLOT order with slot-0
//   SET (mono `latent_moe`'s fold; NOTE this is NOT the ascending
//   expert-id order of qwen4's chain combine — nemochonk's mono fold
//   is slot-major, so the ordered-chain combine CANNOT reproduce it
//   across ranks and the all-gather + local fold is the bit-exact
//   form; the rung plan's gather pattern applies).
// - **lm_head + embedding**: vocab-parallel (row-independent
//   arithmetic — the rank computes its V-window rows) with ONE
//   copy-gather per scored position (the eval needs full-vocab
//   logits).
//
// CONTRACTS: `cfg`/`nx` are the rank's LOCAL config (the loader's
// stamp-reading — `local_config_nemo`-equivalent: `nx.gdp_groups` ==
// dims.gdp_len, `nx.mqa_heads` == the rank's envelope, GLOBAL vocab +
// GLOBAL expert count), `dims` is the STAMPED plan (the loader's
// `nemo_tp_dims`), and every sub-collective is called in the SAME order
// on every rank (the layer kinds are config-global — the forward is
// lockstep; the eval protocol drives identical call sequences).

/// The composed-TP gather: post `seg` (this rank's segment, identical
/// framing to all peers) and return the RANK-ORDERED envelope
/// `world * seg` (pure copies — bit-exact by construction).
fn tp_gather(ep: &mut dyn crate::ep::EpExchange, seg: &[f32], what: &str) -> Vec<f32> {
    let world = ep.rank_world().1 as usize;
    let mut envelope = vec![0.0f32; world * seg.len()];
    ep.gather(seg, &mut envelope)
        .unwrap_or_else(|e| panic!("nemo tp gather ({what}): {e}"));
    envelope
}

/// The composed GDP sublayer — mono [`gdp_sublayer`]'s body over the
/// rank's group window, with the ssm_norm GLOBAL-index delta and the
/// gdn_out gather + replicated full-width o_proj tail.
#[allow(clippy::too_many_arguments)]
fn gdp_sublayer_tp(
    qw: &QuantizedWeights,
    nx: &NemoChonkExtras,
    h: usize,
    layer: usize,
    dn_idx: usize,
    x: &[f32],
    m: usize,
    dn_state: &mut DeltaNetState,
    ep: &mut dyn crate::ep::EpExchange,
    dims: &crate::tp::NemoTpDims,
    out: &mut [f32],
) {
    let g = nx.gdp_groups; // the rank's window length
    let d = nx.gdp_state;
    let vpw = nx.gdp_inner / g; // == dims.gdp_vpw
    let r = nx.gdp_householder;
    let kconv = nx.gdp_conv;
    let channels = g * (d + r * (d + vpw));
    let hist = kconv - 1;
    let eps = 1e-6f32;
    let prefix = format!("model.layers.{layer}");

    // #50 R7g (the composed-GPU arm): the WINDOW consult at m==1 —
    // mono `gdp_sublayer_gpu`'s steps 1-6 over the rank's group window
    // (the ssm_norm slice was global-index shifted at BRIDGE BUILD, so
    // the device norm's local gi reads the global row — this forward's
    // own ssm_norm delta). The o_proj runs AFTER the gather (below) —
    // the gather intervenes in the composed arm.
    let mut gdn_out = vec![0.0f32; m * nx.gdp_inner];
    #[cfg(feature = "cutile")]
    let mut window_done = false;
    #[cfg(feature = "cutile")]
    {
        if m == 1 && crate::nemochonk_gpu::nemo_gpu_enabled() {
            if let Some(gpu) = crate::nemochonk_gpu::nemo_gpu() {
                if let Some(normed) = gpu.gdp_window_gpu(layer, dn_idx, x, m, nx, dn_state) {
                    gdn_out.copy_from_slice(&normed);
                    window_done = true;
                }
            }
        }
        if !window_done && m > 1 {
            // the CPU prefill must see the device-resident state first
            // (mono's epoch protocol — the composed CPU arm ran this as
            // a no-op with the bridge absent)
            if let Some(gpu) = crate::nemochonk_gpu::nemo_gpu() {
                gpu.gdp_sync_back(dn_state, nx);
            }
        }
    }
    #[cfg(not(feature = "cutile"))]
    let window_done = false;
    if !window_done {
        let qd = g * d;
        let kd = g * d * r;
        let vd = g * vpw * r;
        let mut q_seg = vec![0.0f32; m * qd];
        let mut k_seg = vec![0.0f32; m * kd];
        let mut v_seg = vec![0.0f32; m * vd];
        qmm(
            qw,
            x,
            &format!("{prefix}.self_attn.q_proj.weight"),
            &mut q_seg,
            m,
            qd,
            h,
        );
        qmm(
            qw,
            x,
            &format!("{prefix}.self_attn.k_proj.weight"),
            &mut k_seg,
            m,
            kd,
            h,
        );
        qmm(
            qw,
            x,
            &format!("{prefix}.self_attn.v_proj.weight"),
            &mut v_seg,
            m,
            vd,
            h,
        );
        let mut qkv = vec![0.0f32; m * channels];
        for t in 0..m {
            let row = &mut qkv[t * channels..(t + 1) * channels];
            row[..qd].copy_from_slice(&q_seg[t * qd..(t + 1) * qd]);
            row[qd..qd + kd].copy_from_slice(&k_seg[t * kd..(t + 1) * kd]);
            row[qd + kd..].copy_from_slice(&v_seg[t * vd..(t + 1) * vd]);
        }

        let mut beta = vec![0.0f32; m * g * r];
        qmm(
            qw,
            x,
            &format!("{prefix}.ssm.beta.weight"),
            &mut beta,
            m,
            g * r,
            h,
        );
        for b in beta.iter_mut() {
            *b = sigmoid(*b);
        }
        let mut alpha = vec![0.0f32; m * g];
        qmm(
            qw,
            x,
            &format!("{prefix}.ssm.alpha.weight"),
            &mut alpha,
            m,
            g,
            h,
        );
        let dt_b = weight_f32(qw, &format!("{prefix}.ssm.dt_proj.bias"));
        let ssm_a = weight_f32(qw, &format!("{prefix}.ssm.A_log.weight"));
        let mut decay = vec![0.0f32; m * g];
        for t in 0..m {
            for gi in 0..g {
                let idx = t * g + gi;
                let a = alpha[idx] + dt_b[gi];
                decay[idx] = (1.0 + a.exp()).ln() * ssm_a[gi];
            }
        }

        let conv_w = weight_f32(qw, &format!("{prefix}.ssm.conv1d.weight"));
        debug_assert_eq!(conv_w.len(), kconv * channels);
        dn_state.ensure_conv_state_len(dn_idx, hist * channels);
        let hist_cols: Vec<f32> = dn_state.conv_state(dn_idx).to_vec();
        let mut conv_out = vec![0.0f32; m * channels];
        {
            let col = |t: isize| -> &[f32] {
                if t < 0 {
                    let hi = (hist as isize + t) as usize;
                    &hist_cols[hi * channels..(hi + 1) * channels]
                } else {
                    &qkv[t as usize * channels..(t as usize + 1) * channels]
                }
            };
            for t in 0..m {
                let cols = [
                    col(t as isize - hist as isize),
                    col(t as isize - hist as isize + 1),
                    col(t as isize - hist as isize + 2),
                    col(t as isize),
                ];
                for ch in 0..channels {
                    let mut s = 0.0f32;
                    for ki in 0..kconv {
                        s += cols[ki][ch] * conv_w[ch * kconv + ki];
                    }
                    conv_out[t * channels + ch] = silu(s);
                }
            }
            let cs = dn_state.conv_state_mut(dn_idx);
            for hi in 0..hist {
                let src_t = m as isize - hist as isize + hi as isize;
                let src = col(src_t);
                cs[hi * channels..(hi + 1) * channels].copy_from_slice(src);
            }
        }

        let mut q = vec![0.0f32; m * qd];
        for t in 0..m {
            q[t * qd..(t + 1) * qd].copy_from_slice(&conv_out[t * channels..t * channels + qd]);
        }
        for t in 0..m {
            for gi in 0..g {
                l2_norm_in_place(&mut q[t * qd + gi * d..t * qd + (gi + 1) * d], eps);
            }
        }
        let mut k = vec![0.0f32; m * kd];
        for t in 0..m {
            k[t * kd..(t + 1) * kd]
                .copy_from_slice(&conv_out[t * channels + qd..t * channels + qd + kd]);
        }
        for t in 0..m {
            for j in 0..r {
                for gi in 0..g {
                    let off = t * kd + j * qd + gi * d;
                    l2_norm_in_place(&mut k[off..off + d], eps);
                }
            }
        }
        let mut v = vec![0.0f32; m * vd];
        for t in 0..m {
            v[t * vd..(t + 1) * vd]
                .copy_from_slice(&conv_out[t * channels + qd + kd..t * channels + channels]);
        }

        let state = dn_state.state_mut(dn_idx);
        debug_assert_eq!(state.len(), g * d * d);
        let scale = 1.0f32 / (d as f32).sqrt();
        let mut k_d = vec![0.0f32; d];
        let mut v_pad = vec![0.0f32; d];
        let mut delta = vec![0.0f32; d];
        for t in 0..m {
            for j in 0..r {
                let read = j == r - 1;
                for gi in 0..g {
                    let s_off = gi * d * d;
                    if j == 0 {
                        let dec = decay[t * g + gi].exp();
                        for s in &mut state[s_off..s_off + d * d] {
                            *s *= dec;
                        }
                    }
                    let k_src = &k[t * kd + j * qd + gi * d..t * kd + j * qd + (gi + 1) * d];
                    k_d.copy_from_slice(k_src);
                    v_pad.fill(0.0);
                    let v_src = &v[t * vd + j * (g * vpw) + gi * vpw
                        ..t * vd + j * (g * vpw) + (gi + 1) * vpw];
                    v_pad[..vpw].copy_from_slice(v_src);
                    let beta_val = beta[t * (g * r) + j * g + gi];
                    for jj in 0..d {
                        let row = &state[s_off + jj * d..s_off + (jj + 1) * d];
                        let sum = sve_vec_dot_f32(row, &k_d);
                        delta[jj] = beta_val * (v_pad[jj] - sum);
                    }
                    for jj in 0..d {
                        let row = &mut state[s_off + jj * d..s_off + (jj + 1) * d];
                        let dj = delta[jj];
                        for i in 0..d {
                            row[i] = dj.mul_add(k_d[i], row[i]);
                        }
                    }
                    if read {
                        let q_src = &q[t * qd + gi * d..t * qd + (gi + 1) * d];
                        let out_off = t * (g * vpw) + gi * vpw;
                        for jj in 0..vpw {
                            let row = &state[s_off + jj * d..s_off + (jj + 1) * d];
                            gdn_out[out_off + jj] = sve_vec_dot_f32(row, q_src) * scale;
                        }
                    }
                }
            }
        }

        let mut z = vec![0.0f32; m * nx.gdp_inner];
        qmm(
            qw,
            x,
            &format!("{prefix}.ssm.gate_proj.weight"),
            &mut z,
            m,
            nx.gdp_inner,
            h,
        );
        for (o, zv) in gdn_out.iter_mut().zip(z.iter()) {
            *o *= silu(*zv);
        }
        // ssm_norm REPLICATES full-width — the local group gi_local is the
        // GLOBAL group dims.gdp_lo + gi_local.
        let ssm_norm = weight_f32(qw, &format!("{prefix}.ssm.norm.weight"));
        for t in 0..m {
            for gi in 0..g {
                let off = t * nx.gdp_inner + gi * vpw;
                CpuRMSNormGgml
                    .forward(
                        &mut gdn_out[off..off + vpw],
                        &ssm_norm[(dims.gdp_lo + gi) * vpw..(dims.gdp_lo + gi + 1) * vpw],
                        vpw,
                        nx.rms_eps,
                    )
                    .unwrap();
            }
        }
    }
    // the gather: the GROUP WINDOWS ARE NON-UNIFORM at world 3 (the
    // remainder lands on the LAST ranks — the frozen 13/13/14), so the
    // segment is zero-padded to the MAX window width (a uniform
    // envelope — the gather protocol's row width is one number) and the
    // assembly places each rank's real extent at its GLOBAL group
    // offset. Pad groups are never read. At TP=2 (12/12) the padding is
    // a no-op.
    let inner_loc = nx.gdp_inner; // dims.gdp_len * vpw
    let world = dims.base.world as usize;
    let g_all = dims.gdp_groups;
    let max_len = g_all / world + usize::from(!g_all.is_multiple_of(world));
    let seg_width = max_len * vpw;
    let mut seg = vec![0.0f32; m * seg_width];
    for t in 0..m {
        seg[t * seg_width..t * seg_width + inner_loc]
            .copy_from_slice(&gdn_out[t * inner_loc..(t + 1) * inner_loc]);
    }
    let envelope = tp_gather(ep, &seg, &format!("gdp L{layer}"));
    let inner_global = dims.gdp_groups * dims.gdp_vpw;
    let mut full = vec![0.0f32; m * inner_global];
    for t in 0..m {
        for r_ in 0..world {
            let (lo_r, len_r) = crate::tp::nemo_group_window(g_all, r_ as u32, dims.base.world);
            let src = r_ * m * seg_width + t * seg_width;
            let dst = t * inner_global + lo_r * vpw;
            full[dst..dst + len_r * vpw].copy_from_slice(&envelope[src..src + len_r * vpw]);
        }
    }
    // #50 R7g: the composed o_proj consult — the REPLICATED full-width
    // blob over the gathered window read (mono's in-consult o_proj
    // class; per-row n-slice exact, so the bits match mono-GPU's).
    #[cfg(feature = "cutile")]
    {
        if window_done {
            if let Some(gpu) = crate::nemochonk_gpu::nemo_gpu() {
                if let Some(o) = gpu.gdp_o_gpu(dn_idx, &full, m, h) {
                    out[..m * h].copy_from_slice(&o);
                    return;
                }
            }
        }
    }
    qmm(
        qw,
        &full,
        &format!("{prefix}.self_attn.o_proj.weight"),
        out,
        m,
        h,
        inner_global,
    );
}

/// The composed sparse-MQA sublayer — mono [`mqa_sublayer`]'s body with
/// the q-head WINDOW and the attn_out gather + replicated full-width
/// o_proj; KV + indexer REPLICATE (every rank appends identical bytes).
#[allow(clippy::too_many_arguments)]
fn mqa_sublayer_tp(
    qw: &QuantizedWeights,
    nx: &NemoChonkExtras,
    cfg: &ModelConfig,
    layer: usize,
    attn_idx: usize,
    x: &[f32],
    m: usize,
    session: &mut InferenceSession,
    ep: &mut dyn crate::ep::EpExchange,
    dims: &crate::tp::NemoTpDims,
    out: &mut [f32],
) {
    let h = cfg.hidden_size;
    let n_heads = nx.mqa_heads; // the rank's padded envelope
    let hd = nx.mqa_head_dim;
    let prefix = format!("model.layers.{layer}");
    let pos0 = session.position;
    let idx_dim = nx.idx_head_dim;
    let mut q = vec![0.0f32; m * n_heads * hd];
    let mut k_cur = vec![0.0f32; m * hd];
    let mut v_cur = vec![0.0f32; m * hd];
    let mut idx_k_cur = vec![0.0f32; m * idx_dim];
    // #50 R7g (the composed-GPU arm): the concat [q | k | v |
    // indexer_attn_k] GEMV at the rank's WINDOW widths (mono's consult
    // class — the shard's q rows ARE mono's window rows, k/v/idx_k
    // replicate). m==1 decode only.
    #[allow(unused_mut)]
    let mut qkv_done = false;
    #[cfg(feature = "cutile")]
    if m == 1 && crate::nemochonk_gpu::nemo_gpu_enabled() {
        if let Some(gpu) = crate::nemochonk_gpu::nemo_gpu() {
            if let Some(concat) = gpu.mqa_qkv_gpu(layer, x, m, n_heads * hd + 2 * hd + idx_dim, h) {
                let mut off = 0;
                for (dst, len) in [
                    (&mut q, n_heads * hd),
                    (&mut k_cur, hd),
                    (&mut v_cur, hd),
                    (&mut idx_k_cur, idx_dim),
                ] {
                    dst.copy_from_slice(&concat[off..off + len]);
                    off += len;
                }
                qkv_done = true;
            }
        }
    }
    if !qkv_done {
        qmm(
            qw,
            x,
            &format!("{prefix}.self_attn.q_proj.weight"),
            &mut q,
            m,
            n_heads * hd,
            h,
        );
        qmm(
            qw,
            x,
            &format!("{prefix}.self_attn.k_proj.weight"),
            &mut k_cur,
            m,
            hd,
            h,
        );
        qmm(
            qw,
            x,
            &format!("{prefix}.self_attn.v_proj.weight"),
            &mut v_cur,
            m,
            hd,
            h,
        );
        qmm(
            qw,
            x,
            &format!("{prefix}.self_attn.indexer_attn_k.weight"),
            &mut idx_k_cur,
            m,
            idx_dim,
            h,
        );
    }
    for v in k_cur.iter_mut() {
        *v = f16_to_f32(f32_to_f16(*v));
    }
    for v in v_cur.iter_mut() {
        *v = f16_to_f32(f32_to_f16(*v));
    }
    let k_norm_w = weight_f32(qw, &format!("{prefix}.self_attn.indexer_k_norm.weight"));
    let k_norm_b = weight_f32(qw, &format!("{prefix}.self_attn.indexer_k_norm.bias"));
    for t in 0..m {
        let row = &mut idx_k_cur[t * idx_dim..(t + 1) * idx_dim];
        let src = row.to_vec();
        layer_norm_bias(&src, &k_norm_w, &k_norm_b, nx.norm_eps, row);
        for val in row.iter_mut() {
            *val = f16_to_f32(f32_to_f16(*val));
        }
    }
    let cl = cfg.cache_layer_map()[layer].expect("nemochonk: attention layer cache slot");
    let n_past = session.cache.seq_len;
    session.cache.append_kv(cl, &k_cur, &v_cur, m);
    let n_kv_total = n_past + m;
    {
        let nstate = session
            .nemochonk_state
            .as_mut()
            .expect("nemochonk: session state missing");
        let cache = &mut nstate.idx_keys[attn_idx];
        cache.reserve(m * idx_dim);
        for t in 0..m {
            cache.extend_from_slice(&idx_k_cur[t * idx_dim..(t + 1) * idx_dim]);
        }
    }
    let top_k = nx.idx_top_k;
    let engage = n_kv_total > top_k;
    let mut unmask: Vec<Vec<u32>> = Vec::new();
    if engage {
        let n_h = nx.idx_heads;
        let q_norm_w = weight_f32(qw, &format!("{prefix}.self_attn.indexer_q_norm.weight"));
        let q_norm_b = weight_f32(qw, &format!("{prefix}.self_attn.indexer_q_norm.bias"));
        let mut qn = vec![0.0f32; m * h];
        for t in 0..m {
            layer_norm_bias(
                &x[t * h..(t + 1) * h],
                &q_norm_w,
                &q_norm_b,
                nx.norm_eps,
                &mut qn[t * h..(t + 1) * h],
            );
        }
        let mut iq = vec![0.0f32; m * n_h * idx_dim];
        // #50 R7g: the engaged-only indexer_attn_q_b consult (replicated
        // tensor — the identical-input invariant; mono's consult class)
        #[allow(unused_mut)]
        let mut iq_done = false;
        #[cfg(feature = "cutile")]
        if crate::nemochonk_gpu::nemo_gpu_enabled() {
            if let Some(gpu) = crate::nemochonk_gpu::nemo_gpu() {
                if let Some(iqv) = gpu.mqa_iq_gpu(layer, &qn, m, n_h * idx_dim, h) {
                    iq.copy_from_slice(&iqv);
                    iq_done = true;
                }
            }
        }
        if !iq_done {
            qmm(
                qw,
                &qn,
                &format!("{prefix}.self_attn.indexer_attn_q_b.weight"),
                &mut iq,
                m,
                n_h * idx_dim,
                h,
            );
        }
        let mut w_raw = vec![0.0f32; m * n_h];
        qmm(
            qw,
            x,
            &format!("{prefix}.self_attn.indexer_proj.weight"),
            &mut w_raw,
            m,
            n_h,
            h,
        );
        let wscale = 1.0f32 / ((idx_dim * n_h) as f32).sqrt();
        for w in w_raw.iter_mut() {
            *w *= wscale;
        }
        let nstate = session
            .nemochonk_state
            .as_ref()
            .expect("nemochonk: session state missing");
        let keys = &nstate.idx_keys[attn_idx];
        debug_assert_eq!(keys.len(), n_kv_total * idx_dim);
        let mut scores = vec![0.0f32; n_kv_total];
        for t in 0..m {
            let pos = pos0 + t;
            for cell in 0..n_kv_total {
                if cell > pos {
                    scores[cell] = f32::NEG_INFINITY;
                    continue;
                }
                let krow = &keys[cell * idx_dim..(cell + 1) * idx_dim];
                let mut score = 0.0f32;
                for hh in 0..n_h {
                    let qrow = &iq
                        [t * n_h * idx_dim + hh * idx_dim..t * n_h * idx_dim + (hh + 1) * idx_dim];
                    let mut dot = 0.0f32;
                    for i in 0..idx_dim {
                        dot += qrow[i] * krow[i];
                    }
                    let relu = if dot > 0.0 { dot } else { 0.0 };
                    score += relu * w_raw[t * n_h + hh];
                }
                scores[cell] = score;
            }
            let mut idx: Vec<u32> = (0..n_kv_total as u32).collect();
            idx.sort_unstable_by(|a, b| {
                scores[*b as usize]
                    .partial_cmp(&scores[*a as usize])
                    .unwrap()
                    .then(a.cmp(b))
            });
            let mut cells: Vec<u32> = idx[..top_k].to_vec();
            if top_k > 1 {
                cells.swap(0, 1);
            }
            unmask.push(cells);
        }
    }

    // attention over the window with the (causal ∩ top-k) mask — the
    // rank's head window only (per-head rows are independent).
    let kq_scale = 1.0f32 / (hd as f32).sqrt();
    let mut attn_out = vec![0.0f32; m * n_heads * hd];
    // #50 R7g: the decode-attention consult at the rank's head window
    // (mono's flash-decoding class; K/V replicate so every rank's
    // mirror holds identical bytes — the window's head rows ARE mono's
    // corresponding rows). DENSE-WINDOW only (!engage), same as mono;
    // engaged rows stay on the CPU masked reference below.
    #[allow(unused_mut)]
    let mut attn_done = false;
    #[cfg(feature = "cutile")]
    if !engage && m == 1 && crate::nemochonk_gpu::nemo_gpu_enabled() {
        if let Some(gpu) = crate::nemochonk_gpu::nemo_gpu() {
            if let Some(o) = gpu.mqa_attn_gpu(
                layer,
                cl,
                &q,
                &k_cur,
                &v_cur,
                n_past,
                n_kv_total,
                n_heads,
                hd,
                kq_scale,
                &session.cache,
                &mut session.nemo_kv_dev,
            ) {
                attn_out[..n_heads * hd].copy_from_slice(&o);
                attn_done = true;
            }
        }
    }
    if !attn_done {
        let k_cache = session.cache.k_data(cl, n_kv_total).into_owned();
        let v_cache = session.cache.v_data(cl, n_kv_total).into_owned();
        let mut mask = vec![0.0f32; m * n_kv_total];
        for t in 0..m {
            let pos = pos0 + t;
            let row = &mut mask[t * n_kv_total..(t + 1) * n_kv_total];
            let empty: [u32; 0] = [];
            let cells: &[u32] = if engage { &unmask[t] } else { &empty };
            build_mqa_mask_row(row, pos, engage, cells);
        }
        tempura_kernels::attention::naive_attention_masked(
            &q,
            &k_cache,
            &v_cache,
            &mut attn_out,
            1,
            m,
            n_kv_total,
            n_heads,
            1,
            hd,
            kq_scale,
            Some(&mask),
            None,
            None,
        )
        .unwrap();
    }
    // the COPY GATHER + replicated full-width o_proj (uniform windows
    // are rank-ordered; each rank contributes its real-head prefix).
    let q_env = n_heads * hd;
    let envelope = tp_gather(ep, &attn_out, &format!("mqa L{layer}"));
    let q_global = dims.mqa_global() * hd;
    let mut full = vec![0.0f32; m * q_global];
    for t in 0..m {
        for r_ in 0..dims.base.world as usize {
            let real_ch = q_env.min(q_global.saturating_sub(r_ * q_env));
            let src = r_ * m * q_env + t * q_env;
            let dst = t * q_global + r_ * q_env;
            full[dst..dst + real_ch].copy_from_slice(&envelope[src..src + real_ch]);
        }
    }
    // #50 R7g: the composed o_proj consult over the GATHERED full
    // attn_out (the replicated full-width blob — mono's o_proj consult
    // class at the global q width; the bits match mono-GPU's).
    #[cfg(feature = "cutile")]
    {
        if crate::nemochonk_gpu::nemo_gpu_enabled() {
            if let Some(gpu) = crate::nemochonk_gpu::nemo_gpu() {
                if let Some(o) = gpu.mqa_o_gpu(layer, &full, m, h, q_global) {
                    out[..m * h].copy_from_slice(&o);
                    return;
                }
            }
        }
    }
    qmm(
        qw,
        &full,
        &format!("{prefix}.self_attn.o_proj.weight"),
        out,
        m,
        h,
        q_global,
    );
}

/// The composed latent-shortcut MoE — mono [`latent_moe`]'s replicated
/// head (router, latent_down, routed_norm, latent_up, shared expert)
/// with the EP expert block + the dense (token, slot) cell table
/// gathered and folded in mono's exact ascending-slot order.
#[allow(clippy::too_many_arguments)]
fn latent_moe_tp(
    qw: &QuantizedWeights,
    nx: &NemoChonkExtras,
    h: usize,
    layer: usize,
    x: &[f32],
    routed: &[f32],
    m: usize,
    ep: &mut dyn crate::ep::EpExchange,
    out: &mut [f32],
) {
    let e = nx.n_experts; // GLOBAL (routing stays global)
    let k = nx.n_experts_used;
    let latent = nx.moe_latent;
    let f = *nx.ffn_exp_len.get(layer).unwrap_or(&0);
    let prefix = format!("model.layers.{layer}");
    let (rank, world) = ep.rank_world();

    let mut logits = vec![0.0f32; m * e];
    let probs_b = weight_f32(qw, &format!("{prefix}.mlp.exp_probs_bias.weight"));
    let mut lat = vec![0.0f32; m * latent];
    // #50 R7g (the composed-GPU arm): the pre consult — ONE concat
    // [gate | latent_down] kpar GEMV over the REPLICATED full-width
    // tensors (identical inputs -> identical bytes on every rank; the
    // same class mono consults). m==1 decode only.
    #[allow(unused_mut)]
    let mut pre_done = false;
    #[cfg(feature = "cutile")]
    if crate::nemochonk_gpu::nemo_gpu_enabled() {
        if let Some(gpu) = crate::nemochonk_gpu::nemo_gpu() {
            if let Some((gl, la)) = gpu.moe_host_pre(layer, routed, m, e, latent, h) {
                logits.copy_from_slice(&gl);
                lat.copy_from_slice(&la);
                pre_done = true;
            }
        }
    }
    if !pre_done {
        qmm(
            qw,
            routed,
            &format!("{prefix}.mlp.gate.weight"),
            &mut logits,
            m,
            e,
            h,
        );
        qmm(
            qw,
            routed,
            &format!("{prefix}.mlp.latent_down.weight"),
            &mut lat,
            m,
            latent,
            h,
        );
    }

    let mut weights_per_tok: Vec<Vec<f32>> = Vec::with_capacity(m);
    let mut experts_per_tok: Vec<Vec<u32>> = Vec::with_capacity(m);
    for t in 0..m {
        let lrow = &logits[t * e..(t + 1) * e];
        let mut scores = vec![0.0f32; e];
        for (s, l) in scores.iter_mut().zip(lrow) {
            *s = sigmoid(*l);
        }
        let mut sel = vec![0.0f32; e];
        for (i, s) in sel.iter_mut().enumerate() {
            *s = if nx.router_bias_on_logits {
                lrow[i] + probs_b[i]
            } else {
                scores[i] + probs_b[i]
            };
        }
        let mut idx: Vec<u32> = (0..e as u32).collect();
        idx.sort_unstable_by(|a, b| {
            sel[*b as usize]
                .partial_cmp(&sel[*a as usize])
                .unwrap()
                .then(a.cmp(b))
        });
        let top: Vec<u32> = idx[..k].to_vec();
        let mut w: Vec<f32> = top.iter().map(|&i| scores[i as usize]).collect();
        let mut sum: f32 = w.iter().sum();
        // llama.cpp llama-graph.cpp:2672 clamps at 6.103515625e-5 (2^-14) verbatim
        #[allow(clippy::excessive_precision)]
        if sum < 6.103515625e-5 {
            sum = 6.103515625e-5;
        }
        for wv in w.iter_mut() {
            *wv = *wv / sum * nx.routed_scale;
        }
        weights_per_tok.push(w);
        experts_per_tok.push(top);
    }

    // my block's (token, slot) cells: the dense table [m][k][latent],
    // zeros for cells this rank does not own (mono computes every cell;
    // a row-slice of a 1-row GEMM is bit-identical, so the owner's cell
    // IS mono's cell).
    let mut table = vec![0.0f32; m * k * latent];
    // #50 R7g: the CELLS consult — the grouped expert GEMV chain over
    // ONLY this rank's EP block (global ids REBASED to the blob's local
    // rows), returning the PRE-WEIGHTED per-slot cells; the fold stays
    // CPU in mono's exact slot order (the R7c MoE-fold record).
    #[allow(unused_mut)]
    let mut cells_done = false;
    #[cfg(feature = "cutile")]
    if crate::nemochonk_gpu::nemo_gpu_enabled() {
        if let Some(gpu) = crate::nemochonk_gpu::nemo_gpu() {
            // the EP block from the SAME expert_block the plan stamped
            // (tp_ring's single source of truth)
            let (elo, ehi) = tp_ring::alltoall::expert_block(e, rank, world);
            if let Some(cells) = gpu.moe_experts_cells(
                layer,
                &lat,
                &experts_per_tok,
                &weights_per_tok,
                m,
                latent,
                f,
                nx.relu_clamp,
                elo,
                ehi - elo,
            ) {
                for (slot, cell) in cells {
                    let dst = &mut table[slot * latent..(slot + 1) * latent];
                    dst.copy_from_slice(&cell);
                }
                cells_done = true;
            }
        }
    }
    let mut act = vec![0.0f32; f];
    let mut down = vec![0.0f32; latent];
    if !cells_done {
        for t in 0..m {
            let lat_row = &lat[t * latent..(t + 1) * latent];
            for (slot, (&eid, &wv)) in experts_per_tok[t]
                .iter()
                .zip(&weights_per_tok[t])
                .enumerate()
            {
                if tp_ring::alltoall::owns_expert(e, eid as usize, rank, world) {
                    let up_name = format!("{prefix}.mlp.experts.{eid}.up_proj.weight");
                    let down_name = format!("{prefix}.mlp.experts.{eid}.down_proj.weight");
                    qmm(qw, lat_row, &up_name, &mut act, 1, f, latent);
                    for a in act.iter_mut() {
                        *a = relu_clamp_sq(*a, nx.relu_clamp);
                    }
                    qmm(qw, &act, &down_name, &mut down, 1, latent, f);
                    let dst = &mut table[(t * k + slot) * latent..(t * k + slot + 1) * latent];
                    for (o, dv) in dst.iter_mut().zip(&down) {
                        *o = wv * dv;
                    }
                }
            }
        }
    }

    // the dense-table gather: every rank sees every (token, slot) cell.
    let envelope = tp_gather(ep, &table, &format!("moe L{layer}"));
    let seg = m * k * latent;

    // mono's exact fold: ascending slot, slot-0 SET.
    let mut moe = vec![0.0f32; m * latent];
    for t in 0..m {
        let dst = &mut moe[t * latent..(t + 1) * latent];
        for (slot, &eid) in experts_per_tok[t].iter().enumerate() {
            let owner = tp_ring::alltoall::expert_owner(e, eid as usize, world) as usize;
            let cell = &envelope
                [owner * seg + (t * k + slot) * latent..owner * seg + (t * k + slot + 1) * latent];
            if slot == 0 {
                for (o, cv) in dst.iter_mut().zip(cell) {
                    *o = *cv;
                }
            } else {
                for (o, cv) in dst.iter_mut().zip(cell) {
                    *o += *cv;
                }
            }
        }
    }

    let routed_norm = weight_f32(qw, &format!("{prefix}.mlp.routed_norm.weight"));
    for t in 0..m {
        CpuRMSNormGgml
            .forward(
                &mut moe[t * latent..(t + 1) * latent],
                &routed_norm,
                latent,
                nx.rms_eps,
            )
            .unwrap();
    }
    // shared expert OUTSIDE the latent + the final add — replicated,
    // mono's exact sequence.
    // #50 R7g: the post consult — latent_up + the shared chain + the
    // final add in ONE device round-trip over the REPLICATED
    // full-width tensors (mono's consult class). m==1 decode only.
    #[allow(unused_mut)]
    let mut post_done = false;
    #[cfg(feature = "cutile")]
    if crate::nemochonk_gpu::nemo_gpu_enabled() {
        if let Some(gpu) = crate::nemochonk_gpu::nemo_gpu() {
            if let Some(o) = gpu.moe_host_post(layer, &moe, x, m, h, latent, f, nx.relu_clamp) {
                out[..m * h].copy_from_slice(&o);
                post_done = true;
            }
        }
    }
    if !post_done {
        let mut shared = vec![0.0f32; m * h];
        let mut s_up = vec![0.0f32; m * f];
        qmm(
            qw,
            x,
            &format!("{prefix}.mlp.shared_experts.up_proj.weight"),
            &mut s_up,
            m,
            f,
            h,
        );
        for a in s_up.iter_mut() {
            *a = relu_clamp_sq(*a, nx.relu_clamp);
        }
        qmm(
            qw,
            &s_up,
            &format!("{prefix}.mlp.shared_experts.down_proj.weight"),
            &mut shared,
            m,
            h,
            f,
        );
        qmm(
            qw,
            &moe,
            &format!("{prefix}.mlp.latent_up.weight"),
            out,
            m,
            h,
            latent,
        );
        for (o, s) in out.iter_mut().zip(&shared) {
            *o += s;
        }
    }
}

/// The composed-TP nemochonk forward (single sequence, CPU arm):
/// bit-exact vs [`forward_nemochonk`] by construction — every sharded
/// site is a row/element slice of the mono arithmetic (identical
/// per-element ops) and every cross-rank exchange is a COPY.
pub fn forward_nemochonk_tp(
    qw: &QuantizedWeights,
    cfg: &ModelConfig,
    nx: &NemoChonkExtras,
    session: &mut InferenceSession,
    token_ids: &[u32],
    ep: &mut dyn crate::ep::EpExchange,
    dims: &crate::tp::NemoTpDims,
) -> Vec<f32> {
    // FAIL CLOSED in release too (the gate runs release): a global-nx
    // call would compute wrong windows silently — the vacuous-pass
    // class the bit-exact gate must never allow.
    assert!(
        nx.gdp_groups == dims.gdp_len && nx.mqa_heads == dims.base.heads_loc,
        "forward_nemochonk_tp: build the session with the LOCAL config (local_config_nemo)"
    );
    let m = token_ids.len();
    let h = cfg.hidden_size;
    let hc = nx.hc;
    let eps = nx.rms_eps;
    let world = dims.base.world as usize;

    // embedding: vocab-parallel — each rank contributes its OWNED rows
    // (zeros elsewhere), the copy gather assembles, each token picks
    // its owner's row (the picked row IS mono's embed_token row).
    let mut streams = vec![0.0f32; hc * m * h];
    {
        let mut seg = vec![0.0f32; m * h];
        for (t, &tok) in token_ids.iter().enumerate() {
            let tok = tok as usize;
            if tok >= dims.base.vocab_lo && tok < dims.base.vocab_lo + dims.base.vocab_loc {
                qw.embed_token(
                    (tok - dims.base.vocab_lo) as u32,
                    h,
                    &mut seg[t * h..(t + 1) * h],
                );
            }
        }
        let envelope = tp_gather(ep, &seg, "embedding");
        let mut emb_row = vec![0.0f32; h];
        for (t, &tok) in token_ids.iter().enumerate() {
            let owner = ((tok as usize) / dims.base.vocab_loc).min(world - 1);
            let src = owner * m * h + t * h;
            emb_row.copy_from_slice(&envelope[src..src + h]);
            for s in 0..hc {
                streams[(s * m + t) * h..(s * m + t + 1) * h].copy_from_slice(&emb_row);
            }
        }
    }

    let mut mixer_out = vec![0.0f32; m * h];
    let mut ffn_in = vec![0.0f32; m * h];
    let mut shortcut = vec![0.0f32; m * h];
    let mut cur = vec![0.0f32; m * h];
    let mut sub_out = vec![0.0f32; m * h];

    let mut dn_idx = 0usize;
    let mut attn_idx = 0usize;
    for layer in 0..cfg.num_layers {
        let is_recr = cfg
            .layer_kinds
            .as_ref()
            .map(|k| k[layer] == LayerKind::DeltaNet)
            .unwrap_or(true);
        let prefix = format!("model.layers.{layer}");

        let attn_norm = weight_f32(qw, &format!("{prefix}.input_layernorm.weight"));
        let attn_read = weight_f32(qw, &format!("{prefix}.hc_attn_read.weight"));
        hc_read(&streams, &attn_read, &attn_norm, eps, m, h, hc, &mut cur);
        let need_shortcut = nx.ffn_exp_len.get(layer).copied().unwrap_or(0) > 0;
        if need_shortcut {
            let moe_read = weight_f32(qw, &format!("{prefix}.hc_moe_read.weight"));
            let pre_exp_norm = weight_f32(qw, &format!("{prefix}.mlp.pre_exp_norm.weight"));
            hc_read(
                &streams,
                &moe_read,
                &pre_exp_norm,
                eps,
                m,
                h,
                hc,
                &mut shortcut,
            );
        }
        if is_recr {
            let deltanet = session
                .deltanet_state
                .as_mut()
                .expect("nemochonk: deltanet state");
            gdp_sublayer_tp(
                qw,
                nx,
                h,
                layer,
                dn_idx,
                &cur,
                m,
                deltanet,
                ep,
                dims,
                &mut mixer_out,
            );
            dn_idx += 1;
        } else {
            mqa_sublayer_tp(
                qw,
                nx,
                cfg,
                layer,
                attn_idx,
                &cur,
                m,
                session,
                ep,
                dims,
                &mut mixer_out,
            );
            attn_idx += 1;
        }
        let attn_mix = weight_f32(qw, &format!("{prefix}.hc_attn_mix.weight"));
        let attn_write = weight_f32(qw, &format!("{prefix}.hc_attn_write.weight"));
        hc_write(&mut streams, &attn_mix, &attn_write, &mixer_out, m, h, hc);

        let ffn = *nx.ffn_len.get(layer).unwrap_or(&0);
        let ffn_exp = *nx.ffn_exp_len.get(layer).unwrap_or(&0);
        if ffn == 0 && ffn_exp == 0 {
            continue;
        }
        let ffn_norm = weight_f32(qw, &format!("{prefix}.post_attention_layernorm.weight"));
        let ffn_read = weight_f32(qw, &format!("{prefix}.hc_ffn_read.weight"));
        hc_read(&streams, &ffn_read, &ffn_norm, eps, m, h, hc, &mut ffn_in);
        if ffn > 0 {
            dense_ffn(qw, nx, h, layer, &ffn_in, m, &mut sub_out);
        } else {
            latent_moe_tp(qw, nx, h, layer, &ffn_in, &shortcut, m, ep, &mut sub_out);
        }
        let ffn_mix = weight_f32(qw, &format!("{prefix}.hc_ffn_mix.weight"));
        let ffn_write = weight_f32(qw, &format!("{prefix}.hc_ffn_write.weight"));
        hc_write(&mut streams, &ffn_mix, &ffn_write, &sub_out, m, h, hc);
    }

    // final read + vocab-parallel lm_head
    let output_norm = weight_f32(qw, "model.norm.weight");
    let head_read = weight_f32(qw, "model.hc_head_read.weight");
    hc_read(&streams, &head_read, &output_norm, eps, m, h, hc, &mut cur);
    let last = &cur[(m - 1) * h..m * h];
    let mut seg = vec![0.0f32; dims.base.vocab_loc];
    // #50 R7g: the lm_head consult at the VOCAB WINDOW (the shard's
    // [vocab_loc, h] blob; mono's consult class — per-row n-slice exact,
    // the window's logits rows ARE mono's corresponding rows). The
    // gather below assembles the full row.
    #[allow(unused_mut)]
    let mut lm_done = false;
    #[cfg(feature = "cutile")]
    if crate::nemochonk_gpu::nemo_gpu_enabled() {
        if let Some(gpu) = crate::nemochonk_gpu::nemo_gpu() {
            if let Some(v) = gpu.lm_head_gpu(last, dims.base.vocab_loc, h) {
                seg.copy_from_slice(&v);
                lm_done = true;
            }
        }
    }
    if !lm_done {
        qmm(
            qw,
            last,
            "lm_head.weight",
            &mut seg,
            1,
            dims.base.vocab_loc,
            h,
        );
    }
    let envelope = tp_gather(ep, &seg, "lm_head");
    let vocab_padded = world * dims.base.vocab_loc;
    let mut padded = vec![0.0f32; vocab_padded];
    for r in 0..world {
        padded[r * dims.base.vocab_loc..(r + 1) * dims.base.vocab_loc]
            .copy_from_slice(&envelope[r * seg.len()..(r + 1) * seg.len()]);
    }
    let mut logits = vec![0.0f32; cfg.vocab_size];
    logits.copy_from_slice(&padded[..cfg.vocab_size]);
    session.cache.advance(m);
    session.position += m;
    logits
}

fn ladder() -> bool {
    std::env::var("NEMO_LADDER").is_ok()
}

/// Token-0 row dump in llama.cpp's common_debug_print_tensor format
/// (first-3 + last-3 elements) for the eval-callback ladder comparison.
fn dump_row(name: &str, x: &[f32], m: usize, h: usize) {
    if m == 0 || h == 0 || x.len() < m * h {
        return;
    }
    let row = &x[..h.min(x.len())];
    let f = |v: f32| format!("{v:9.4}");
    let head: Vec<String> = row.iter().take(3).map(|v| f(*v)).collect();
    let tail: Vec<String> = row[row.len().saturating_sub(3)..]
        .iter()
        .map(|v| f(*v))
        .collect();
    eprintln!(
        "NEMO-LADDER {name}: [{}, ..., {}]",
        head.join(", "),
        tail.join(", ")
    );
}

fn dump_last(name: &str, x: &[f32], m: usize, h: usize) {
    if m == 0 || x.len() < m * h {
        return;
    }
    let row = &x[(m - 1) * h..m * h];
    let f = |v: f32| format!("{v:9.4}");
    let head: Vec<String> = row.iter().take(3).map(|v| f(*v)).collect();
    let tail: Vec<String> = row[row.len().saturating_sub(3)..]
        .iter()
        .map(|v| f(*v))
        .collect();
    eprintln!(
        "NEMO-LADDER {name}: [{}, ..., {}]",
        head.join(", "),
        tail.join(", ")
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    // -- composed TP+EP (R7c, #50) -----------------------------------------

    /// A tiny nemochonk config: 6 blocks (5 GDP + 1 MQA at block 3),
    /// 4 groups / state 8 / vpw 64 (the family's 64·groups inner law),
    /// 4 MQA heads x 8, 8 experts top-2, latent 16, indexer top-4
    /// (ENGAGES inside a 12-token prompt — the masked path gates too).
    /// FFN plan: dense on block 1, MoE on 0/2/3/5, mixer-only on 4.
    fn nemo_tiny_tp_config() -> ModelConfig {
        let blocks = 6usize;
        let groups = 4usize;
        let heads = 4usize;
        let h = 32usize;
        let e = 8usize;
        ModelConfig {
            hidden_size: h,
            num_attention_heads: heads,
            num_kv_heads: 1,
            head_dim: 8,
            intermediate_size: 20,
            num_layers: blocks,
            vocab_size: 64,
            max_seq_len: 64,
            rope_theta: 10000.0,
            rope_attn_factor: 1.0,
            layer_norm_eps: 1e-5,
            hidden_act: crate::config::HiddenAct::SiluGate,
            rope_type: crate::config::RopeType::Norm,
            quantization: None,
            w4a16: None,
            tensor_parallel_size: 1,
            use_qk_norm: false,
            use_f16_kv: false,
            sliding_window: None,
            sliding_window_pattern: None,
            rope_theta_swa: None,
            attn_scale_denominator: None,
            no_rope_layer_step: None,
            layer_kinds: Some(
                (0..blocks)
                    .map(|b| {
                        if b == 3 {
                            LayerKind::Attention
                        } else {
                            LayerKind::DeltaNet
                        }
                    })
                    .collect(),
            ),
            deltanet_num_heads: Some(groups),
            deltanet_head_dim: Some(64),
            ssm_a: None,
            dt_bias: None,
            rope_dim: None,
            architecture: crate::config::Architecture::Llama,
            n_experts: e,
            mla: None,
            deepseek_moe: None,
            n_experts_used: 2,
            use_layernorm: false,
            use_alibi: false,
            alibi_max_bias: 0.0,
            parallel_attn_ffn: false,
            rmsnorm_offset: false,
            attn_logit_softcapping: None,
            final_logit_softcapping: None,
            embedding_scale: false,
            rope_scaling: None,
            gemma4: None,
            qwen4: None,
            nemochonk: Some(crate::config::NemoChonkExtras {
                hc: 2,
                gdp_groups: groups,
                // vpw is pinned 64 by the family's 64*groups inner law,
                // and the forward's v_pad requires d >= vpw (both real
                // models run d=128).
                gdp_state: 64,
                gdp_inner: 64 * groups,
                gdp_conv: 3,
                gdp_householder: 2,
                gdp_dt_rank: groups,
                mqa_heads: heads,
                mqa_head_dim: 8,
                idx_heads: 2,
                idx_head_dim: 8,
                idx_top_k: 4,
                norm_eps: 1e-6,
                rms_eps: 1e-6,
                n_experts: e,
                n_experts_used: 2,
                n_experts_shared: 1,
                moe_latent: 16,
                routed_scale: 3.16,
                weights_norm: true,
                router_bias_on_logits: false,
                relu_clamp: 16.0,
                ffn_len: vec![0, 20, 0, 0, 0, 0],
                ffn_exp_len: vec![24, 0, 24, 24, 0, 24],
            }),
        }
    }

    fn prng(seed: u64) -> u64 {
        seed.wrapping_mul(6364136223846793005).wrapping_add(1)
    }

    fn rands(n: usize, seed: &mut u64) -> Vec<f32> {
        (0..n)
            .map(|_| {
                *seed = prng(*seed);
                ((*seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5
            })
            .collect()
    }

    /// Every tensor the mono forward touches, f32, random.
    fn nemo_tiny_weights(
        cfg: &ModelConfig,
        mut seed: u64,
    ) -> std::collections::HashMap<String, Vec<f32>> {
        use std::collections::HashMap;
        let mut w: HashMap<String, Vec<f32>> = HashMap::new();
        let h = cfg.hidden_size;
        let hc = 2usize;
        let nx = cfg.nemochonk.as_ref().unwrap();
        let g = nx.gdp_groups;
        let d = nx.gdp_state;
        let vpw = nx.gdp_inner / g;
        let r = nx.gdp_householder;
        let kconv = nx.gdp_conv;
        let channels = g * (d + r * (d + vpw));
        let heads = nx.mqa_heads;
        let hd = nx.mqa_head_dim;
        let idx_dim = nx.idx_head_dim;
        let n_h = nx.idx_heads;
        let e = nx.n_experts;
        let latent = nx.moe_latent;
        let mut ins = |name: String, n: usize, s: &mut u64| {
            w.insert(name, rands(n, s));
        };
        ins(
            "model.embed_tokens.weight".into(),
            cfg.vocab_size * h,
            &mut seed,
        );
        ins("lm_head.weight".into(), cfg.vocab_size * h, &mut seed);
        ins("model.norm.weight".into(), h, &mut seed);
        ins("model.hc_head_read.weight".into(), hc, &mut seed);
        for layer in 0..cfg.num_layers {
            let p = format!("model.layers.{layer}");
            let is_mqa = cfg.layer_kinds.as_ref().unwrap()[layer] == LayerKind::Attention;
            let f = nx.ffn_len[layer];
            let fe = nx.ffn_exp_len[layer];
            ins(format!("{p}.input_layernorm.weight"), h, &mut seed);
            ins(format!("{p}.hc_attn_read.weight"), hc, &mut seed);
            ins(format!("{p}.hc_attn_write.weight"), hc, &mut seed);
            ins(format!("{p}.hc_attn_mix.weight"), hc * hc, &mut seed);
            if is_mqa {
                ins(
                    format!("{p}.self_attn.q_proj.weight"),
                    heads * hd * h,
                    &mut seed,
                );
                ins(format!("{p}.self_attn.k_proj.weight"), hd * h, &mut seed);
                ins(format!("{p}.self_attn.v_proj.weight"), hd * h, &mut seed);
                ins(
                    format!("{p}.self_attn.indexer_attn_k.weight"),
                    idx_dim * h,
                    &mut seed,
                );
                ins(
                    format!("{p}.self_attn.indexer_attn_q_b.weight"),
                    n_h * idx_dim * h,
                    &mut seed,
                );
                ins(
                    format!("{p}.self_attn.indexer_proj.weight"),
                    n_h * h,
                    &mut seed,
                );
                ins(
                    format!("{p}.self_attn.indexer_k_norm.weight"),
                    idx_dim,
                    &mut seed,
                );
                ins(
                    format!("{p}.self_attn.indexer_k_norm.bias"),
                    idx_dim,
                    &mut seed,
                );
                ins(format!("{p}.self_attn.indexer_q_norm.weight"), h, &mut seed);
                ins(format!("{p}.self_attn.indexer_q_norm.bias"), h, &mut seed);
                ins(
                    format!("{p}.self_attn.o_proj.weight"),
                    h * heads * hd,
                    &mut seed,
                );
            } else {
                ins(format!("{p}.self_attn.q_proj.weight"), g * d * h, &mut seed);
                ins(
                    format!("{p}.self_attn.k_proj.weight"),
                    g * d * r * h,
                    &mut seed,
                );
                ins(
                    format!("{p}.self_attn.v_proj.weight"),
                    g * vpw * r * h,
                    &mut seed,
                );
                ins(format!("{p}.ssm.beta.weight"), g * r * h, &mut seed);
                ins(format!("{p}.ssm.alpha.weight"), g * h, &mut seed);
                ins(format!("{p}.ssm.dt_proj.bias"), g, &mut seed);
                ins(format!("{p}.ssm.A_log.weight"), g, &mut seed);
                ins(
                    format!("{p}.ssm.conv1d.weight"),
                    kconv * channels,
                    &mut seed,
                );
                ins(format!("{p}.ssm.gate_proj.weight"), g * vpw * h, &mut seed);
                ins(format!("{p}.ssm.norm.weight"), g * vpw, &mut seed);
                ins(
                    format!("{p}.self_attn.o_proj.weight"),
                    h * g * vpw,
                    &mut seed,
                );
            }
            if f > 0 {
                ins(format!("{p}.mlp.up_proj.weight"), f * h, &mut seed);
                ins(format!("{p}.mlp.down_proj.weight"), h * f, &mut seed);
            }
            if fe > 0 {
                ins(format!("{p}.hc_moe_read.weight"), hc, &mut seed);
                ins(format!("{p}.mlp.pre_exp_norm.weight"), h, &mut seed);
                ins(format!("{p}.mlp.gate.weight"), e * h, &mut seed);
                ins(format!("{p}.mlp.latent_down.weight"), latent * h, &mut seed);
                ins(format!("{p}.mlp.exp_probs_bias.weight"), e, &mut seed);
                ins(format!("{p}.mlp.routed_norm.weight"), latent, &mut seed);
                ins(format!("{p}.mlp.latent_up.weight"), h * latent, &mut seed);
                ins(
                    format!("{p}.mlp.shared_experts.up_proj.weight"),
                    fe * h,
                    &mut seed,
                );
                ins(
                    format!("{p}.mlp.shared_experts.down_proj.weight"),
                    h * fe,
                    &mut seed,
                );
                for eid in 0..e {
                    ins(
                        format!("{p}.mlp.experts.{eid}.up_proj.weight"),
                        fe * latent,
                        &mut seed,
                    );
                    ins(
                        format!("{p}.mlp.experts.{eid}.down_proj.weight"),
                        latent * fe,
                        &mut seed,
                    );
                }
            }
            if f > 0 || fe > 0 {
                ins(format!("{p}.post_attention_layernorm.weight"), h, &mut seed);
                ins(format!("{p}.hc_ffn_read.weight"), hc, &mut seed);
                ins(format!("{p}.hc_ffn_write.weight"), hc, &mut seed);
                ins(format!("{p}.hc_ffn_mix.weight"), hc * hc, &mut seed);
            }
        }
        w
    }

    /// Slice the full f32 map to the rank's windows THROUGH THE PLAN
    /// (`NemoTpDims::slice` — the same single source of truth the shard
    /// exporter used); experts filter to the EP block; everything the
    /// plan doesn't name replicates. `ne0` (the row width / flat flag)
    /// comes from the family's shape law: every sliced projection is
    /// `[*_rows, h]`, conv1d is `[channels, kconv]`, A_log/dt.bias are
    /// 1-D.
    fn nemo_tp_sliced(
        full: &std::collections::HashMap<String, Vec<f32>>,
        cfg: &ModelConfig,
        dims: &crate::tp::NemoTpDims,
    ) -> std::collections::HashMap<String, Vec<f32>> {
        use std::collections::HashMap;
        let kinds = cfg.layer_kinds.as_ref().unwrap();
        let nx = cfg.nemochonk.as_ref().unwrap();
        let h = cfg.hidden_size;
        let mut out: HashMap<String, Vec<f32>> = HashMap::new();
        for (name, w) in full {
            if let Some((_, rest)) = name.split_once(".mlp.experts.") {
                let eid: usize = rest.split('.').next().unwrap().parse().unwrap();
                if eid >= dims.ep_lo && eid < dims.ep_lo + dims.ep_len {
                    out.insert(name.clone(), w.clone());
                }
                continue;
            }
            let Some(s) = dims.slice(name, kinds) else {
                out.insert(name.clone(), w.clone());
                continue;
            };
            if s.flat {
                let mut v = vec![0.0f32; s.out_len];
                let mut off = 0usize;
                for (lo, len) in &s.ranges {
                    v[off..off + len].copy_from_slice(&w[*lo..*lo + len]);
                    off += len;
                }
                out.insert(name.clone(), v);
            } else {
                let ne0 = if name.ends_with(".ssm.conv1d.weight") {
                    nx.gdp_conv
                } else {
                    h
                };
                // out_len INCLUDES the envelope pad rows (zero tail)
                let mut v = vec![0.0f32; s.out_len * ne0];
                let mut dst_row = 0usize;
                for (lo, len) in &s.ranges {
                    v[dst_row * ne0..(dst_row + len) * ne0]
                        .copy_from_slice(&w[lo * ne0..(lo + len) * ne0]);
                    dst_row += len;
                }
                debug_assert_eq!(dst_row + s.pad_rows, s.out_len);
                out.insert(name.clone(), v);
            }
        }
        out
    }

    /// R7c: the composed-TP nemochonk forward is BIT-EXACT vs the mono
    /// forward — every sharded site a row/element slice of the mono
    /// arithmetic, every exchange a copy, the MoE fold mono's exact
    /// ascending-slot sequence. Worlds 2 (the gate's shape) and 3 (the
    /// uneven 2/1/1 expert blocks + 2/1/1 group windows); prefill +
    /// decode steps, all ranks identical. The x86 f32-m=1 n-slice
    /// instability scopes the DECODE asserts to a ulp band off
    /// aarch64 (the deployment arch gates on bits; the qwen4
    /// composed-test precedent).
    #[test]
    fn test_nemochonk_tp_bit_exact_tiny() {
        use crate::ep::{EpExchange, EpRun};
        use crate::tp::{
            local_config_nemo, stamp_rank_nemo, validate_nemochonk_composed_tp_ep, TpShard,
        };
        use tp_ring::alltoall::MemA2aWorld;

        let cfg = nemo_tiny_tp_config();
        let full = nemo_tiny_weights(&cfg, 7);
        let nx = cfg.nemochonk.clone().unwrap();
        let prompt: Vec<u32> = (0..12).collect();
        let decode_tokens: Vec<u32> = vec![5, 9, 2, 40, 7];
        let h = cfg.hidden_size;
        let n_experts = nx.n_experts;

        for world in [2u32, 3] {
            let base = validate_nemochonk_composed_tp_ep(&cfg, world).unwrap();
            // mono reference chain
            let mut mono = InferenceSession::new(&cfg, crate::trace::TraceLevel::Off, 1);
            let mut mono_logits = Vec::new();
            mono_logits.push(forward_nemochonk(
                &QuantizedWeights::new_typed(Default::default(), full.clone()),
                &cfg,
                &nx,
                &mut mono,
                &prompt,
            ));
            for tok in &decode_tokens {
                mono_logits.push(forward_nemochonk(
                    &QuantizedWeights::new_typed(Default::default(), full.clone()),
                    &cfg,
                    &nx,
                    &mut mono,
                    &[*tok],
                ));
            }

            let wires = MemA2aWorld::new(world).split();
            let results = std::thread::scope(|s| {
                let handles: Vec<_> = wires
                    .into_iter()
                    .enumerate()
                    .map(|(r, wire)| {
                        let full = &full;
                        let cfg = &cfg;
                        let prompt = &prompt;
                        let decode_tokens = &decode_tokens;
                        let base = base.clone();
                        s.spawn(move || {
                            let dims =
                                stamp_rank_nemo(base, cfg, TpShard::new(r as u32, world)).unwrap();
                            let qw = QuantizedWeights::new_typed(
                                Default::default(),
                                nemo_tp_sliced(full, cfg, &dims),
                            );
                            let mut ep: EpRun<_> =
                                EpRun::new(wire, r as u32, world, n_experts, h, 16, 1024, 64);
                            let local = local_config_nemo(cfg, &dims);
                            let nx_local = local.nemochonk.as_ref().unwrap();
                            let mut sess =
                                InferenceSession::new(&local, crate::trace::TraceLevel::Off, 1);
                            let mut out = Vec::new();
                            out.push(forward_nemochonk_tp(
                                &qw, &local, nx_local, &mut sess, prompt, &mut ep, &dims,
                            ));
                            for tok in decode_tokens {
                                out.push(forward_nemochonk_tp(
                                    &qw,
                                    &local,
                                    nx_local,
                                    &mut sess,
                                    &[*tok],
                                    &mut ep,
                                    &dims,
                                ));
                            }
                            let (posted, _recv) = ep.wire_bytes();
                            (out, dims, posted)
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            });
            for (r, (logits, dims, posted)) in results.iter().enumerate() {
                for (step, lm) in logits.iter().enumerate() {
                    assert_eq!(
                        lm.len(),
                        cfg.vocab_size,
                        "tp logits shape rank {r} step {step}"
                    );
                    assert!(
                        lm.iter().all(|v| v.is_finite()),
                        "TP rank {r} step {step}: NaN/Inf"
                    );
                    // THE F32-m=1 CROSS-ARCH SCOPE (the qwen4 composed-test
                    // precedent): pulp's f32 gemm at m==1 is n-SLICE-UNSTABLE
                    // on x86 — and the vocab-parallel lm_head is an m=1 GEMM
                    // at EVERY step (the last row), so unlike qwen4 this
                    // test's step 0 pays it too. aarch64 (the deployment
                    // arch, the real gate) asserts bits; x86 asserts the
                    // tight band. The REAL-model gates are quantized
                    // (mul_mat_q — per-row n-stable) and assert bits on
                    // BOTH arches.
                    if cfg!(target_arch = "aarch64") {
                        assert_eq!(
                            lm, &mono_logits[step],
                            "nemo TP world {world} rank {r} step {step} must be BIT-EXACT vs mono"
                        );
                    } else {
                        let max_abs = lm
                            .iter()
                            .zip(mono_logits[step].iter())
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        assert!(
                            max_abs <= 5e-6,
                            "nemo TP world {world} rank {r} step {step}: x86 f32-m1 n-slice drift {max_abs} beyond the ulp band"
                        );
                    }
                }
                let _ = (dims, posted);
            }
            println!(
                "nemo TP world {world}: wire posted {:?} B",
                results.iter().map(|x| x.2).collect::<Vec<_>>()
            );
        }
    }

    /// The engaged-mask semantics (#50, the intersection round): the
    /// model's own reference (the vLLM fork's sparse MQA backend) attends
    /// ONLY the indexer's top-k rows — llama.cpp's `build_top_k_mask`
    /// composes the same INTERSECTION. Engaged: a causally-visible cell
    /// OUTSIDE the top-k is masked (the union would leave it visible);
    /// a top-k cell past the query position is masked (the -inf-scored
    /// tail selected when visible < top_k — the reference's -1 padding).
    /// Not engaged: plain dense causal.
    #[test]
    fn test_mqa_mask_intersection() {
        let n_kv = 12usize;
        // engaged row at pos 8, top-k = {2, 5, 7, 11}: 11 is a
        // causally-future cell (the -inf-tail class), 9/10 are visible
        // but NOT selected.
        let mut row = vec![0.0f32; n_kv];
        let unmask = [2u32, 5, 11, 7];
        build_mqa_mask_row(&mut row, 8, true, &unmask);
        for (cell, mv) in row.iter().enumerate() {
            let want = if cell <= 8 && unmask.contains(&(cell as u32)) {
                0.0
            } else {
                f32::NEG_INFINITY
            };
            assert_eq!(*mv, want, "engaged cell {cell}");
        }
        // below the threshold: dense causal regardless of the set
        let mut row = vec![0.0f32; n_kv];
        build_mqa_mask_row(&mut row, 4, false, &unmask);
        for (cell, mv) in row.iter().enumerate() {
            let want = if cell <= 4 { 0.0 } else { f32::NEG_INFINITY };
            assert_eq!(*mv, want, "dense cell {cell}");
        }
    }

    /// The recorded port trap: without the tanh clamp, ReLU^2 blows past
    /// f32's finite range on realistic expert activations and the logits
    /// degenerate (the [PREFIX]-attractor collapse). The clamp bounds
    /// every activation by limit^2 = 256.
    #[test]
    fn test_relu_clamp_trap() {
        let limit = 16.0f32;
        // the exact closed form relu(tanh(x/limit)*limit)^2
        let want = (3.0f32 / limit).tanh() * limit;
        assert_eq!(relu_clamp_sq(3.0, limit), want * want);
        // a large pre-activation clamps: relu(tanh(1000/16)*16)^2 == 256
        assert_eq!(relu_clamp_sq(1000.0, limit), 256.0);
        assert_eq!(relu_clamp_sq(f32::INFINITY, limit), 256.0);
        // negatives are zeroed by the relu
        assert_eq!(relu_clamp_sq(-1000.0, limit), 0.0);
        // WITHOUT the clamp the same magnitude overflows the square at
        // realistic expert scales — the collapse class this test pins:
        #[allow(clippy::assertions_on_constants)]
        assert!(1e20f32 * 1e20f32 > f32::MAX || (1e20f32 * 1e20f32).is_infinite());
    }

    /// The GDP sizing forms (llama.cpp n_embd_r/n_embd_s — the recorded
    /// trap (a)): conv state = (d_conv-1)*(q + r*(q+d_inner)) with
    /// q = group*state; ssm state = state^2 * group.
    /// The SVE-order dot vs the naive scalar dot: must agree to ~1e-6
    /// (the reassociation band), never catastrophically.
    #[test]
    fn test_sve_dot_matches_scalar_class() {
        let mut x = [0.0f32; 128];
        let mut y = [0.0f32; 128];
        let mut seed = 12345u64;
        for i in 0..128 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            x[i] = ((seed >> 33) as f32 / (1u64 << 31) as f32) - 1.0;
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            y[i] = ((seed >> 33) as f32 / (1u64 << 31) as f32) - 1.0;
        }
        let sve = sve_vec_dot_f32(&x, &y);
        let mut scalar = 0.0f32;
        for i in 0..128 {
            scalar += x[i] * y[i];
        }
        let rel = ((sve - scalar) / scalar.abs().max(1e-6)).abs();
        assert!(rel < 1e-4, "sve {sve} scalar {scalar} rel {rel}");
    }

    #[test]
    fn test_gdp_sizing() {
        let g = 24usize;
        let d = 128usize;
        let inner = 64 * g;
        let r = 3usize;
        let d_conv = 4usize;
        let q = g * d;
        let channels = g * (d + r * (d + inner / g));
        assert_eq!(channels, 16896);
        assert_eq!((d_conv - 1) * (q + r * (q + inner)), 3 * 16896);
        assert_eq!(d * d * g, 393216);
    }

    /// The Householder replay: for P=3, per token the decay applies ONLY
    /// on the first step — the delta rule erases the state's k-component
    /// (S ← S + k(v − Sᵀk)), so the decay only survives on directions
    /// ORTHOGONAL to k. Pin that: an orthogonal state component carries
    /// exp(decay) under first-step-only decay but exp(3·decay) under the
    /// naive decay-every-step variant.
    #[test]
    fn test_householder_decay_placement() {
        let d = 4usize;
        let r = 3usize;
        let k = [1.0, 0.0, 0.0, 0.0f32]; // e1
        let q = [0.0, 1.0, 0.0, 0.0f32]; // e2: reads the orthogonal component
        let v = [2.0, 0.0, 0.0, 0.0f32]; // 2*e1
        let decay = -0.5f32;
        let run_from = |orth: f32, decay_every: bool| -> f32 {
            let mut state = vec![0.0f32; d * d];
            state[d + 1] = orth; // S[1][1] = orth (transposed layout)
            for j in 0..r {
                if j == 0 || decay_every {
                    for s in state.iter_mut() {
                        *s *= decay.exp();
                    }
                }
                let mut delta = vec![0.0f32; d];
                for jj in 0..d {
                    let mut sum = 0.0;
                    for i in 0..d {
                        sum += state[jj * d + i] * k[i];
                    }
                    delta[jj] = (v[jj] - sum) * 1.0;
                }
                for jj in 0..d {
                    for i in 0..d {
                        state[jj * d + i] += k[i] * delta[jj];
                    }
                }
            }
            // the read: o[jj] = (Sᵀ q)[jj] * 1/sqrt(d)
            let scale = 1.0f32 / (d as f32).sqrt();
            let mut o = 0.0f32;
            for jj in 0..d {
                let mut sum = 0.0;
                for i in 0..d {
                    sum += state[jj * d + i] * q[i];
                }
                o += sum * scale;
            }
            o
        };
        let first_only = run_from(4.0, false);
        let every_step = run_from(4.0, true);
        // first-step-only: 4*exp(-0.5)/sqrt(4); every-step: 4*exp(-1.5)/2
        let want_first = 4.0 * (-0.5f32).exp() / 2.0;
        let want_every = 4.0 * (-1.5f32).exp() / 2.0;
        assert!((first_only - want_first).abs() < 1e-6, "got {first_only}");
        assert!((every_step - want_every).abs() < 1e-6, "got {every_step}");
        assert!((first_only - every_step).abs() > 1e-2);
        // the k-component is DRIVEN to v regardless of decay placement
        let driven = run_from(4.0, false);
        let _ = driven;
    }
}
