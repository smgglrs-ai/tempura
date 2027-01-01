//! Qwen4 CPU forward (GGUF arch `qwen4exp`: Qwen3.8-Flash-Next,
//! Qwen4-35B-A3B).
//!
//! Reference: llama.cpp src/models/qwen4exp.cpp @ a4e5552 (the ppl gate).
//! Everything runs through the shared `qmm` (typed ggml registry / mmap
//! Q4K/Q6K / f32), so quantized GGUFs take the llama.cpp-mmq numerics
//! class (Q8_K-quantized activations). New mechanisms vs the validated
//! qwen35 hybrid pipeline:
//! - hyper-connections: `hc` parallel residual streams; two low-rank
//!   mixers per layer + a head mixer replace EVERY layer norm;
//! - QSA sparse attention on the full-attention layers: an MQA indexer
//!   scores pools of `kpool` cells, the top `top_k/kpool` pools plus the
//!   incomplete tail are kept, and dense GQA attention runs over the
//!   selected cells only;
//! - the GDN z gate is a SIGMOID (qwen35 uses silu);
//! - MoE with a sigmoid-gated shared expert on every layer;
//! - PLE n-gram hash embedding on one GDN layer (16 rows/token gathered
//!   from the mmap-only shared table).
//!
//! v1 scope (recorded gaps): text tokens only, single sequence, the MTP
//! block and the vision tower are not loaded; serving-path integration
//! (paged KV / batch decode) and the GPU path are follow-ups.

use crate::config::{LayerKind, ModelConfig, Qwen4Extras, Qwen4Ple};
use crate::deltanet_state::DeltaNetState;
use crate::ep::EpExchange;
use crate::model::apply_head_rmsnorm;
use crate::session::InferenceSession;
use crate::tp::TpDims;
use crate::weights::QuantizedWeights;
use tempura_kernels::rmsnorm::CpuRMSNorm;
use tempura_kernels::{DeltaNet, RMSNorm};

/// Weight GEMM (shared with the GDN host bridge): hadamard prepare (none
/// for qwen4) + typed ggml registry + mmap Q4K/Q6K + f32 fallback.
pub(crate) use crate::deltanet_host::qmm;

/// TEMPURA_Q4_PP_PROF=1: per-forward stage attribution for the prefill
/// path (micros, one stderr line per forward call). Statics are fine --
/// the engine forward runs on ONE thread.
pub(crate) mod q4prof {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Instant;

    pub const EMBED: usize = 0;
    pub const PLE: usize = 1;
    pub const HC_MIX: usize = 2;
    pub const HC_COMBINE: usize = 3;
    pub const QSA_HOST: usize = 4; // non-attn host work in the QSA sublayer
    pub const QSA_ATTN: usize = 5; // the per-token selection+attention loop
    pub const QSA_KVHOST: usize = 6; // k/v cache host copies
    pub const GDN_HOST: usize = 7; // non-recurrence host work in GDN
    pub const GDN_REC: usize = 8; // the sequential recurrence
    pub const MOE_HOST: usize = 9; // routing + shared expert + host tails
    pub const HEAD: usize = 10;
    // read only under cfg(feature = "cutile")
    #[allow(dead_code)]
    pub const BRIDGE: usize = 11; // exec.qmm bridge total
    pub const N: usize = 12;

    static MICROS: [AtomicU64; N] = {
        #[allow(clippy::declare_interior_mutable_const)]
        const Z: AtomicU64 = AtomicU64::new(0);
        [Z; N]
    };
    static COUNT: [AtomicU64; N] = {
        #[allow(clippy::declare_interior_mutable_const)]
        const Z: AtomicU64 = AtomicU64::new(0);
        [Z; N]
    };

    pub fn enabled() -> bool {
        std::env::var("TEMPURA_Q4_PP_PROF").is_ok()
    }

    pub fn add(stage: usize, start: Instant) {
        MICROS[stage].fetch_add(start.elapsed().as_micros() as u64, Ordering::Relaxed);
        COUNT[stage].fetch_add(1, Ordering::Relaxed);
    }

    /// One line per forward: the stage micros for THIS call (delta of the
    /// accumulators), so a pp512 chunk attributes itself.
    pub fn report(m: usize) {
        let mut line = format!("[q4pp] m={m}");
        for (i, name) in [
            "embed", "ple", "hc_mix", "hc_comb", "qsa_host", "qsa_attn", "qsa_kvh", "gdn_host",
            "gdn_rec", "moe_host", "head", "bridge",
        ]
        .iter()
        .enumerate()
        {
            let us = MICROS[i].swap(0, Ordering::Relaxed);
            let _n = COUNT[i].swap(0, Ordering::Relaxed);
            if us > 0 {
                line.push_str(&format!(" {name}={us}us"));
            }
        }
        eprintln!("{line}");
    }
}

/// Stage-1 GPU executor: when a `CutileGpuModel` holds the projection,
/// `qmm` runs as upload -> device GEMM -> download (see
/// `CutileGpuModel::qwen4_gpu_qmm`); anything missing from the device
/// maps falls through to the exact CPU path. All non-GEMM stages (the
/// HC elementwise mix/combine, QSA selection + attention, the GDN
/// recurrence, PLE conv, MoE routing) stay on this CPU reference.
pub(crate) struct Q4Exec<'a> {
    #[cfg(feature = "cutile")]
    pub gpu: Option<&'a crate::cutile_gpu_forward::CutileGpuModel>,
    #[cfg(not(feature = "cutile"))]
    _pd: std::marker::PhantomData<&'a ()>,
}

impl<'a> Q4Exec<'a> {
    pub(crate) fn cpu() -> Self {
        Q4Exec {
            #[cfg(feature = "cutile")]
            gpu: None,
            #[cfg(not(feature = "cutile"))]
            _pd: std::marker::PhantomData,
        }
    }
}

impl Q4Exec<'_> {
    #[allow(clippy::too_many_arguments)]
    fn qmm(
        &self,
        qw: &QuantizedWeights,
        a: &[f32],
        name: &str,
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) {
        #[cfg(feature = "cutile")]
        if let Some(g) = self.gpu {
            let t0 = std::time::Instant::now();
            let hit = g.qwen4_gpu_qmm(a, name, m, n, k);
            if q4prof::enabled() {
                q4prof::add(q4prof::BRIDGE, t0);
            }
            if let Some(res) = hit {
                debug_assert_eq!(res.len(), out.len());
                out.copy_from_slice(&res);
                return;
            }
        }
        qmm(qw, a, name, out, m, n, k);
    }
}

/// Per-session Qwen4 state: the QSA indexer caches and the PLE n-gram
/// window/conv history. The GDN conv/recurrence state lives in the
/// session's `DeltaNetState`; the attention K/V in the session's
/// `KvCache`.
pub struct Qwen4State {
    /// Per QSA layer (trunk order): raw (un-normed, un-roped) indexer
    /// keys, one row of `idx_dim` per cell.
    pub idx_raw: Vec<Vec<f32>>,
    /// Per QSA layer: pooled keys, one row of `idx_dim` per COMPLETED
    /// pool (pool j covers cells kpool*j .. kpool*j+kpool-1).
    pub idx_pooled: Vec<Vec<f32>>,
    /// PLE conv history: [(kern-1)*dil] rows of hc_dim, oldest first.
    pub ple_hist: Vec<f32>,
    /// Token history for the PLE n-gram hash.
    pub tokens: Vec<u32>,
}

impl Qwen4State {
    pub fn new(cfg: &ModelConfig) -> Self {
        let n_attn = cfg
            .layer_kinds
            .as_ref()
            .map(|k| k.iter().filter(|k| **k == LayerKind::Attention).count())
            .unwrap_or(0);
        Self {
            idx_raw: vec![Vec::new(); n_attn],
            idx_pooled: vec![Vec::new(); n_attn],
            ple_hist: Vec::new(),
            tokens: Vec::new(),
        }
    }
}

/// Plain-data twin of [`Qwen4State`] for the transfer boundary (the
/// `DeltaNetStateTransfer` precedent: a serde-able, structure-preserving
/// snapshot with no borrows into the session). The PD prefill role ships
/// it alongside the KV pages; the decode role rebuilds the live state
/// from it so qwen4 decode resumes bit-exactly (the QSA pools, the PLE
/// conv history and the n-gram token window are NOT derivable from the
/// KV cache).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct Qwen4StateTransfer {
    pub idx_raw: Vec<Vec<f32>>,
    pub idx_pooled: Vec<Vec<f32>>,
    pub ple_hist: Vec<f32>,
    pub tokens: Vec<u32>,
}

impl Qwen4State {
    pub fn to_transfer(&self) -> Qwen4StateTransfer {
        Qwen4StateTransfer {
            idx_raw: self.idx_raw.clone(),
            idx_pooled: self.idx_pooled.clone(),
            ple_hist: self.ple_hist.clone(),
            tokens: self.tokens.clone(),
        }
    }
}

impl Qwen4StateTransfer {
    pub fn into_state(self) -> Qwen4State {
        Qwen4State {
            idx_raw: self.idx_raw,
            idx_pooled: self.idx_pooled,
            ple_hist: self.ple_hist,
            tokens: self.tokens,
        }
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// TEMPURA_Q4_TD: stage dump matching llama.cpp's LLAMA_TENSOR_DEBUG
/// format (norm + first 2 values) for the divergence ladder.
fn td_dump(name: &str, x: &[f32]) {
    if std::env::var("TEMPURA_Q4_TD").is_err() {
        return;
    }
    let n2: f64 = x.iter().map(|v| (*v as f64) * (*v as f64)).sum();
    eprintln!(
        "[TQ] {name:<40} n={:<8} norm={:.17e} [0]={:.9e} [1]={:.9e}",
        x.len(),
        n2.sqrt(),
        x.first().copied().unwrap_or(0.0),
        x.get(1).copied().unwrap_or(0.0)
    );
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// TD layer gating: default mirrors the original hardcoded probes
/// (0/1/3); TEMPURA_Q4_TD_LAYER=<n> retargets every dump to layer n
/// (divergence hunting beyond the first layers).
fn td_enabled() -> bool {
    std::env::var("TEMPURA_Q4_TD").is_ok()
}

fn td_target() -> Option<usize> {
    std::env::var("TEMPURA_Q4_TD_LAYER")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
}

fn td_num(layer: usize) -> bool {
    if !td_enabled() {
        return false;
    }
    match td_target() {
        Some(t) => t == layer,
        None => layer == 0,
    }
}

fn td_num3(layer: usize) -> bool {
    if !td_enabled() {
        return false;
    }
    match td_target() {
        Some(t) => t == layer,
        None => layer == 3,
    }
}

fn td_name(name: &str) -> bool {
    if !td_enabled() {
        return false;
    }
    match td_target() {
        Some(t) => name.contains(&format!("layers.{t}.")) || name.contains("hc_head"),
        None => name.contains("layers.0."),
    }
}

/// rms_norm(x) * w over one row (CpuRMSNorm in place).
fn rms_norm_row(x: &mut [f32], w: &[f32], eps: f32) {
    CpuRMSNorm.forward(x, w, x.len(), eps).unwrap();
}

/// The IMROPE sector rule: which pairs rotate with the position (the
/// t/e sectors) vs stay frozen at identity (the h/w sectors -- text
/// tokens see position 0 there). Shared by `imrope_text` and the GPU
/// path's rope-table builder.
pub(crate) fn imrope_uses_p(sections: &[u32; 4], pairs: usize) -> Vec<bool> {
    let (s0, s1, s2) = (
        sections[0] as usize,
        sections[1] as usize,
        sections[2] as usize,
    );
    (0..pairs)
        .map(|j| {
            if j % 3 == 0 && j < 3 * s0 {
                true // t -> p
            } else if j % 3 == 1 && j < 3 * s1 {
                false // h -> 0 (frozen)
            } else if j % 3 == 2 && j < 3 * s2 {
                false // w -> 0 (frozen)
            } else {
                true // e -> p
            }
        })
        .collect()
}

/// Text-mode IMROPE (llama.cpp ggml_rope_multi with
/// GGML_ROPE_TYPE_IMROPE, ggml_mrope_cache_init is_imrope=true):
/// split-half pairs (j, j + rope_dim/2) over the first `rope_dim`
/// channels of each head; pair j's angle uses the position component
/// selected by the interleaved sector rule
/// (j%3==0 -> t, j%3==1 -> h, j%3==2 -> w, else e). For TEXT tokens the
/// mrope position is (p, 0, 0, p): the h/w pairs see position 0 and are
/// therefore FROZEN (identity); t/e pairs rotate with p. The theta
/// progression is over the global pair index (theta_scale = base^(-2/
/// rope_dim) per pair), NOT per sector.
fn imrope_text(
    x: &mut [f32],
    m: usize,
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    sections: &[u32; 4],
    positions: &[u32],
    base: f32,
    attn_factor: f32,
) {
    let pairs = rope_dim / 2;
    let uses_p = imrope_uses_p(sections, pairs);
    let theta_scale = base.powf(-2.0 / rope_dim as f32);
    // per-pair cos/sin for each distinct position
    for t in 0..m {
        let p = positions[t] as f32;
        for hh in 0..n_heads {
            let base_off = t * n_heads * head_dim + hh * head_dim;
            for j in 0..pairs {
                if !uses_p[j] {
                    continue;
                }
                let theta = p * theta_scale.powi(j as i32);
                let cos = theta.cos() * attn_factor;
                let sin = theta.sin() * attn_factor;
                let a = base_off + j;
                let b = base_off + j + pairs;
                let (x0, x1) = (x[a], x[b]);
                x[a] = x0 * cos - x1 * sin;
                x[b] = x0 * sin + x1 * cos;
            }
        }
    }
}

/// One hyper-connection mixer (llama.cpp build_hc_mix). Returns the mixed
/// stream [m * h] and the inject weights [m * hc] (zeros when the mixer
/// has no inject -- the final head mixer). `cksite` names this mixer for
/// the ign5 intra-mixer checkpoints (TEMPURA_Q4_MIX_CKSUM; empty when the
/// caller has no site identity).
fn hc_mix(
    exec: &Q4Exec,
    qw: &QuantizedWeights,
    cfg: &ModelConfig,
    q4: &Qwen4Extras,
    res_hc: &[f32],
    m: usize,
    norm_name: &str,
    down_name: &str,
    up_name: &str,
    inject_name: Option<&str>,
    cksite: &str,
) -> (Vec<f32>, Vec<f32>) {
    let h = cfg.hidden_size;
    let hc = q4.hc;
    let hc_dim = h * hc;
    let lr = q4.hc_low_rank;
    let eps = cfg.layer_norm_eps;

    // the converter writes the MERGED [down | inject] tensor for the trunk
    // mixers; the final head mixer has a plain down [hc_dim, lr] and no
    // inject. Detect by the weight's output width.
    let down_cols = qw
        .typed_out_cols(down_name, hc_dim)
        .or_else(|| qw.get_f32(down_name).map(|w| w.len() / hc_dim));
    let head = down_cols == Some(lr);

    // -- device mixer arm (stage 4, round 3): the whole elementwise
    // chain + both GEMMs d2d on the device. Per-mixer fallback is safe
    // (no state). TEMPURA_NO_Q4_HC_PREFILL=1 bisects.
    #[cfg(feature = "cutile")]
    if let Some(g) = exec.gpu {
        if let Some((mixed_d, inject_d)) = g.q4_hc_mix_prefill_gpu(
            m, h, hc, lr, norm_name, down_name, up_name, res_hc, head, cksite,
        ) {
            return (mixed_d, inject_d);
        }
    }

    // grouped RMSNorm: reduce over one stream, scale with the [h, hc] gamma
    let mut xn = vec![0.0f32; m * hc_dim];
    xn.copy_from_slice(res_hc);
    // cksite is only read by the cutile device arm above
    let _ = cksite;
    let norm_w = qw
        .get_f32(norm_name)
        .unwrap_or_else(|| panic!("qwen4: missing {norm_name}"));
    for t in 0..m {
        for s in 0..hc {
            let off = t * hc_dim + s * h;
            rms_norm_row(&mut xn[off..off + h], &norm_w[s * h..(s + 1) * h], eps);
        }
    }

    let mut lo = vec![0.0f32; m * lr];
    let mut inject = vec![0.0f32; m * hc];
    if head {
        // head mixer: plain down, no inject
        exec.qmm(qw, &xn, down_name, &mut lo, m, lr, hc_dim);
        for v in lo.iter_mut() {
            *v *= 1.0 / hc as f32;
        }
    } else {
        // merged down_inject [hc_dim, lr + hc]: one matmul for both,
        // scaled 1/hc before the split (llama.cpp build_hc_mix)
        let n_lo = lr + hc;
        let mut lo_inject = vec![0.0f32; m * n_lo];
        exec.qmm(qw, &xn, down_name, &mut lo_inject, m, n_lo, hc_dim);
        for v in lo_inject.iter_mut() {
            *v *= 1.0 / hc as f32;
        }
        for t in 0..m {
            lo[t * lr..(t + 1) * lr].copy_from_slice(&lo_inject[t * n_lo..t * n_lo + lr]);
            inject[t * hc..(t + 1) * hc].copy_from_slice(&lo_inject[t * n_lo + lr..(t + 1) * n_lo]);
        }
        let _ = inject_name;
    }
    if td_name(norm_name) {
        td_dump("hc_norm-0", &xn);
        td_dump("hc_lo_scaled-0", &lo);
    }
    for v in lo.iter_mut() {
        *v = silu(*v);
    }

    let mut gate = vec![0.0f32; m * hc_dim];
    exec.qmm(qw, &lo, up_name, &mut gate, m, hc_dim, lr);
    if td_name(norm_name) {
        td_dump("hc_lo_silu-0", &lo);
        td_dump("hc_gate-0", &gate);
    }

    // mixed = mean over streams of xn * sigmoid(gate)
    let mut mixed = vec![0.0f32; m * h];
    for t in 0..m {
        for i in 0..h {
            let mut acc = 0.0f32;
            for s in 0..hc {
                acc += xn[t * hc_dim + s * h + i] * sigmoid(gate[t * hc_dim + s * h + i]);
            }
            mixed[t * h + i] = acc / hc as f32;
        }
    }
    if td_name(norm_name) {
        td_dump("hc_mixed-0", &mixed);
        td_dump("hc_inject-0", &inject);
    }
    (mixed, inject)
}

/// hc combine (build_hc_combine): res_hc[s] += block_out * 2*sigmoid(inject[s]).
fn hc_combine(
    res_hc: &mut [f32],
    block_out: &[f32],
    inject: &[f32],
    m: usize,
    h: usize,
    hc: usize,
) {
    let hc_dim = h * hc;
    for t in 0..m {
        for s in 0..hc {
            let w = 2.0 * sigmoid(inject[t * hc + s]);
            let dst = t * hc_dim + s * h;
            for i in 0..h {
                res_hc[dst + i] += block_out[t * h + i] * w;
            }
        }
    }
}

/// One GDN sublayer (the validated qwen35 pipeline, z gate = SIGMOID for
/// qwen4). Takes the HC-mixer output (no input norm here -- the mixer
/// replaces it). `out` receives the out_proj result BEFORE the combine.
fn gdn_sublayer_qwen4(
    exec: &Q4Exec,
    qw: &QuantizedWeights,
    cfg: &ModelConfig,
    q4: &Qwen4Extras,
    layer: usize,
    dn_idx: usize,
    input: &[f32],
    m: usize,
    dn_state: &mut DeltaNetState,
    out: &mut [f32],
) {
    let h = cfg.hidden_size;
    let dn_heads = cfg.deltanet_num_heads.unwrap_or(cfg.num_kv_heads);
    let dn_head_dim = cfg.deltanet_head_dim.unwrap_or(cfg.head_dim);
    let dn_dim = dn_heads * dn_head_dim;
    let eps = cfg.layer_norm_eps;
    let prefix = format!("model.layers.{layer}");

    let qkvz_name = format!("{prefix}.ssm.qkvz_proj.weight");
    let qkv_name = format!("{prefix}.ssm.qkv_proj.weight");
    let gate_name = format!("{prefix}.ssm.gate_proj.weight");
    let ba_name = format!("{prefix}.ssm.beta_alpha.weight");

    let has_qkvz = qw.get_f32(&qkvz_name).is_some() || qw.get_typed(&qkvz_name).is_some();
    let has_qkv = qw.get_f32(&qkv_name).is_some() || qw.get_typed(&qkv_name).is_some();

    let out_cols = |name: &str| {
        qw.typed_out_cols(name, h)
            .or_else(|| qw.get_f32(name).map(|w| w.len() / h))
    };
    // qkv part = 2*key_dim + dn_dim; qkvz adds the z rows (dn_dim)
    let qkv_cols = if has_qkvz {
        out_cols(&qkvz_name).unwrap_or(2 * dn_dim + dn_dim) - dn_dim
    } else {
        out_cols(&qkv_name).unwrap_or(2 * dn_dim)
    };
    let key_dim = if qkv_cols > dn_dim {
        (qkv_cols - dn_dim) / 2
    } else {
        dn_dim
    };
    let n_k_heads = key_dim / dn_head_dim;
    let conv_dim = 2 * key_dim + dn_dim;

    // projections: qkv (+ z merged in the qkvz tensor)
    let mut qkv = vec![0.0f32; m * qkv_cols];
    let mut z_gate = vec![0.0f32; m * dn_dim];
    if has_qkvz {
        let full = qkv_cols + dn_dim;
        let mut buf = vec![0.0f32; m * full];
        exec.qmm(qw, input, &qkvz_name, &mut buf, m, full, h);
        for t in 0..m {
            qkv[t * qkv_cols..(t + 1) * qkv_cols]
                .copy_from_slice(&buf[t * full..t * full + qkv_cols]);
            z_gate[t * dn_dim..(t + 1) * dn_dim]
                .copy_from_slice(&buf[t * full + qkv_cols..(t + 1) * full]);
        }
    } else if has_qkv {
        exec.qmm(qw, input, &qkv_name, &mut qkv, m, qkv_cols, h);
        exec.qmm(qw, input, &gate_name, &mut z_gate, m, dn_dim, h);
    } else {
        panic!("qwen4: layer {layer} has neither qkvz nor qkv GDN projection");
    }

    if td_num(layer) {
        td_dump("linear_attn_qkv-0", &qkv);
        td_dump("z-0", &z_gate);
    }
    // beta/alpha (merged [beta | alpha] rows or separate)
    let mut beta = vec![0.0f32; m * dn_heads];
    let mut alpha = vec![0.0f32; m * dn_heads];
    if qw.get_f32(&ba_name).is_some() || qw.get_typed(&ba_name).is_some() {
        let mut ba = vec![0.0f32; m * 2 * dn_heads];
        exec.qmm(qw, input, &ba_name, &mut ba, m, 2 * dn_heads, h);
        for t in 0..m {
            beta[t * dn_heads..(t + 1) * dn_heads]
                .copy_from_slice(&ba[t * 2 * dn_heads..t * 2 * dn_heads + dn_heads]);
            alpha[t * dn_heads..(t + 1) * dn_heads]
                .copy_from_slice(&ba[t * 2 * dn_heads + dn_heads..(t + 1) * 2 * dn_heads]);
        }
    } else {
        exec.qmm(
            qw,
            input,
            &format!("{prefix}.ssm.beta.weight"),
            &mut beta,
            m,
            dn_heads,
            h,
        );
        exec.qmm(
            qw,
            input,
            &format!("{prefix}.ssm.alpha.weight"),
            &mut alpha,
            m,
            dn_heads,
            h,
        );
    }

    // beta = sigmoid(beta); gate = softplus(alpha + dt_bias) * ssm_a
    let ssm_a_w = qw.get_f32(&format!("{prefix}.ssm.A_log"));
    let dt_bias_w = qw.get_f32(&format!("{prefix}.ssm.dt_proj.bias"));
    for t in 0..m {
        for hd in 0..dn_heads {
            let idx = t * dn_heads + hd;
            beta[idx] = sigmoid(beta[idx]);
            let dt_b = dt_bias_w.and_then(|b| b.get(hd)).copied().unwrap_or(0.0);
            let ssm_a = ssm_a_w.and_then(|a| a.get(hd)).copied().unwrap_or(-1.0);
            alpha[idx] = (1.0f32 + (alpha[idx] + dt_b).exp()).ln() * ssm_a;
        }
    }

    // conv1d over [q | k | v] with history (op-for-op gdn_sublayer)
    let conv_w = qw
        .get_f32(&format!("{prefix}.ssm.conv1d.weight"))
        .unwrap_or_else(|| panic!("qwen4: missing {prefix}.ssm.conv1d.weight"));
    let kernel_size = conv_w.len() / conv_dim;
    let history = kernel_size - 1;
    let conv_bias = qw.get_f32(&format!("{prefix}.ssm.conv1d.bias"));
    let mut conv_input = vec![0.0f32; m * conv_dim];
    for t in 0..m {
        let src = &qkv[t * qkv_cols..];
        conv_input[t * conv_dim..t * conv_dim + key_dim].copy_from_slice(&src[..key_dim]);
        conv_input[t * conv_dim + key_dim..t * conv_dim + 2 * key_dim]
            .copy_from_slice(&src[key_dim..2 * key_dim]);
        conv_input[t * conv_dim + 2 * key_dim..t * conv_dim + conv_dim]
            .copy_from_slice(&src[2 * key_dim..2 * key_dim + dn_dim]);
    }
    let cs_len = dn_state.conv_state(dn_idx).len();
    let has_cs = cs_len == history * conv_dim;
    let mut conv_out = vec![0.0f32; m * conv_dim];
    for ch in 0..conv_dim {
        for t in 0..m {
            let mut s = 0.0;
            for ki in 0..kernel_size {
                let src_t = t as isize - (kernel_size as isize - 1 - ki as isize);
                if src_t >= 0 {
                    s += conv_input[src_t as usize * conv_dim + ch] * conv_w[ch * kernel_size + ki];
                } else if has_cs {
                    let hist_t = (history as isize + src_t) as usize;
                    s += dn_state.conv_state(dn_idx)[hist_t * conv_dim + ch]
                        * conv_w[ch * kernel_size + ki];
                }
            }
            if let Some(bias) = conv_bias {
                if ch < bias.len() {
                    s += bias[ch];
                }
            }
            conv_out[t * conv_dim + ch] = s;
        }
    }
    if td_num(layer) {
        td_dump("conv_output_raw-0", &conv_out);
    }
    dn_state.update_conv_state(dn_idx, conv_dim, kernel_size, &conv_input, m);
    for x in conv_out.iter_mut() {
        *x = silu(*x);
    }
    if td_num(layer) {
        td_dump("conv_output_silu-0", &conv_out);
        td_dump("beta-0", &beta);
        td_dump("alpha-0", &alpha);
    }

    // split + GQA ROUND-ROBIN repeat (ggml iq1 = iv1 % neq1) + L2 norms
    let mut q_dn = vec![0.0f32; m * dn_dim];
    let mut k_dn = vec![0.0f32; m * dn_dim];
    let mut v_dn = vec![0.0f32; m * dn_dim];
    for t in 0..m {
        let src = &conv_out[t * conv_dim..];
        for vh in 0..dn_heads {
            let kh = vh % n_k_heads;
            let q_src = kh * dn_head_dim;
            let k_src = key_dim + kh * dn_head_dim;
            q_dn[t * dn_dim + vh * dn_head_dim..t * dn_dim + (vh + 1) * dn_head_dim]
                .copy_from_slice(&src[q_src..q_src + dn_head_dim]);
            k_dn[t * dn_dim + vh * dn_head_dim..t * dn_dim + (vh + 1) * dn_head_dim]
                .copy_from_slice(&src[k_src..k_src + dn_head_dim]);
        }
        v_dn[t * dn_dim..(t + 1) * dn_dim].copy_from_slice(&src[2 * key_dim..2 * key_dim + dn_dim]);
    }
    for t in 0..m {
        for hd in 0..dn_heads {
            let off = t * dn_dim + hd * dn_head_dim;
            let nq: f32 = q_dn[off..off + dn_head_dim]
                .iter()
                .map(|x| x * x)
                .sum::<f32>()
                .sqrt()
                .max(eps);
            for v in &mut q_dn[off..off + dn_head_dim] {
                *v /= nq;
            }
            let nk: f32 = k_dn[off..off + dn_head_dim]
                .iter()
                .map(|x| x * x)
                .sum::<f32>()
                .sqrt()
                .max(eps);
            for v in &mut k_dn[off..off + dn_head_dim] {
                *v /= nk;
            }
        }
    }

    if td_num(layer) {
        td_dump("q_conv_predelta-0", &q_dn);
        td_dump("k_conv_predelta-0", &k_dn);
        td_dump("v_conv_predelta-0", &v_dn);
    }
    let state = dn_state.state_mut(dn_idx);
    let mut dn_out = vec![0.0f32; m * dn_dim];
    let dk = tempura_kernels::deltanet::CpuDeltaNet;
    let trec = std::time::Instant::now();
    if m == 1 {
        dk.forward_recurrent(
            &q_dn,
            &k_dn,
            &v_dn,
            &alpha,
            &beta,
            state,
            &mut dn_out,
            dn_heads,
            dn_head_dim,
            1.0,
        )
        .unwrap();
    } else {
        dk.forward_chunk(
            &q_dn,
            &k_dn,
            &v_dn,
            &alpha,
            &beta,
            state,
            &mut dn_out,
            m,
            dn_heads,
            dn_head_dim,
            1.0,
        )
        .unwrap();
    }
    if q4prof::enabled() {
        q4prof::add(q4prof::GDN_REC, trec);
    }

    // ssm norm per head + z gate (SIGMOID for qwen4) + out_proj
    if let Some(norm_w) = qw.get_f32(&format!("{prefix}.ssm.norm.weight")) {
        for t in 0..m {
            for head in 0..dn_heads {
                let off = t * dn_dim + head * dn_head_dim;
                CpuRMSNorm
                    .forward(
                        &mut dn_out[off..off + dn_head_dim],
                        norm_w,
                        dn_head_dim,
                        eps,
                    )
                    .unwrap();
            }
        }
    }
    if q4.gdn_sigmoid_z {
        for i in 0..dn_out.len() {
            dn_out[i] *= sigmoid(z_gate[i]);
        }
    } else {
        for i in 0..dn_out.len() {
            dn_out[i] *= silu(z_gate[i]);
        }
    }
    if td_num(layer) {
        td_dump("dn_out-0", &dn_out);
    }
    exec.qmm(
        qw,
        &dn_out,
        &format!("{prefix}.ssm.out_proj.weight"),
        out,
        m,
        h,
        dn_dim,
    );
    if td_num(layer) {
        td_dump("linear_attn_out-0", out);
    }
}

/// The QSA indexer selection for one query: the cells of the top pools
/// plus the incomplete tail (llama.cpp build_qsa_sel +
/// llama_memory_hybrid_idx set_input_kpool, single-sequence cache order).
pub(crate) fn qsa_select_cells(
    pooled_scores: &[f32], // visible-pool scores for THIS query
    n_visible: usize,
    kpool: usize,
    top_pools: usize,
    rank: usize, // 0-based cell rank of the query (inclusive)
) -> Vec<usize> {
    let n_top = top_pools.min(n_visible);
    // top-k over the visible pools (descending score; ties -> lower index,
    // matching partial_sort with data[a] > data[b])
    let mut order: Vec<usize> = (0..n_visible).collect();
    order.sort_by(|a, b| {
        pooled_scores[*b]
            .partial_cmp(&pooled_scores[*a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(b))
    });
    order.truncate(n_top);

    let mut cells: Vec<usize> = Vec::with_capacity(n_top * kpool + kpool);
    for j in order {
        for k in 0..kpool {
            cells.push(j * kpool + k);
        }
    }
    // tail: the incomplete group's cells (llama.cpp keeps the last
    // kpool-1 slots, live for k < n_tail = (rank+1) % kpool)
    let n_tail = (rank + 1) % kpool;
    let mut tail: Vec<usize> = (0..n_tail).map(|k| rank - k).collect();
    tail.sort_unstable();
    cells.extend(tail);
    // pools are complete groups ending <= rank, the tail is the incomplete
    // group: disjoint by construction; dedup kept total
    cells.sort_unstable();
    cells.dedup();
    cells
}

/// Compute + store the pooled indexer keys for pools `prev..n_complete`
/// (the mean of the `kpool` member raw keys, RMSNorm, rope at the FIRST
/// member's position). `q4state.idx_raw` must already hold the member
/// rows. Returns the computed rows (pool order) -- shared by the CPU
/// reference and the device-resident GPU path's host mirror.
#[allow(clippy::too_many_arguments)]
pub(crate) fn qsa_pool_rows(
    q4state: &mut Qwen4State,
    attn_idx: usize,
    prev: usize,
    n_complete: usize,
    kpool: usize,
    idx_dim: usize,
    iknw: &[f32],
    eps: f32,
    idx_rope_dim: usize,
    sections: &[u32; 4],
    theta: f32,
    attn_factor: f32,
) -> Vec<f32> {
    let mut out = Vec::with_capacity((n_complete - prev) * idx_dim);
    {
        let pooled = &mut q4state.idx_pooled[attn_idx];
        if pooled.len() < n_complete * idx_dim {
            pooled.resize(n_complete * idx_dim, 0.0);
        }
    }
    for j in prev..n_complete {
        let raw = &q4state.idx_raw[attn_idx];
        let mut row = vec![0.0f32; idx_dim];
        for kk in 0..kpool {
            let src = (j * kpool + kk) * idx_dim;
            for i in 0..idx_dim {
                row[i] += raw[src + i];
            }
        }
        for v in row.iter_mut() {
            *v /= kpool as f32;
        }
        rms_norm_row(&mut row, iknw, eps);
        let pos = [(j * kpool) as u32];
        imrope_text(
            &mut row,
            1,
            1,
            idx_dim,
            idx_rope_dim,
            sections,
            &pos,
            theta,
            attn_factor,
        );
        q4state.idx_pooled[attn_idx][j * idx_dim..(j + 1) * idx_dim].copy_from_slice(&row);
        out.extend_from_slice(&row);
    }
    out
}

/// Stage-B timing attribution (TEMPURA_Q4_QSA_TIMING=1): per-phase
/// nanosecond totals across every QSA layer, printed every 100 layers.
// called only from cfg(feature = "cutile") code (cutile_gpu_forward)
#[allow(dead_code)]
pub(crate) fn qsa_timing_add(tag: &str, ns: u64) {
    use std::sync::atomic::{AtomicU64, Ordering};
    const TAGS: [&str; 8] = [
        "proj", "norm", "rope", "append", "idxhost", "select", "gather", "oproj",
    ];
    static TOTALS: [AtomicU64; 8] = [
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
    ];
    static COUNT: AtomicU64 = AtomicU64::new(0);
    let idx = TAGS.iter().position(|t| *t == tag).unwrap_or(7);
    TOTALS[idx].fetch_add(ns, Ordering::Relaxed);
    // COUNT ticks LAYERS (the "oproj" tag fires exactly once per layer)
    let n = if tag == "oproj" {
        COUNT.fetch_add(1, Ordering::Relaxed)
    } else {
        COUNT.load(Ordering::Relaxed)
    };
    if tag == "oproj" && n % 20 == 19 {
        let layers = n as f64 + 1.0;
        let parts: Vec<String> = TAGS
            .iter()
            .enumerate()
            .map(|(i, t)| {
                format!(
                    "{}={:.3}ms",
                    t,
                    TOTALS[i].load(Ordering::Relaxed) as f64 / 1e6 / layers
                )
            })
            .collect();
        eprintln!("[qsa-timing] per-layer avg: {}", parts.join(" "));
    }
}

/// PLE n-gram row indices for one token (llama.cpp
/// llm_graph_input_qwen4exp_ple::set_input): mixed_n = xor of ctx[j] *
/// multipliers[j], row = mixed % vocab[h] + offset[h].
pub(crate) fn ple_row_indices(ple: &Qwen4Ple, ctx: &[i64]) -> Vec<u32> {
    let mut out = Vec::with_capacity(ple.n_heads);
    for n in 2..=ple.ngram_size {
        let mut mixed: u64 = (ctx[0] as u64).wrapping_mul(ple.multipliers[0]);
        for j in 1..n {
            mixed ^= (ctx[j] as u64).wrapping_mul(ple.multipliers[j]);
        }
        let base = (n - 2) * ple.heads_per_ngram;
        for g in 0..ple.heads_per_ngram {
            let h_i = base + g;
            out.push((mixed % ple.head_vocab_sizes[h_i] + ple.head_offsets[h_i]) as u32);
        }
    }
    out
}

/// Build the ctx window (with EOS cut semantics) for the token at
/// sequence position `pos` (0-based, inclusive). ctx[0] = the token
/// itself; an EOS (or missing) predecessor resets everything at or before
/// it to EOS; the token's own EOS does not cut its own context.
fn ple_ctx(ple: &Qwen4Ple, tokens: &[u32], pos: usize) -> Vec<i64> {
    let eos = ple.eos_token as i64;
    let mut ctx = vec![eos; ple.ngram_size];
    ctx[0] = if pos < tokens.len() {
        tokens[pos] as i64
    } else {
        eos
    };
    let mut cut = false;
    for s in 1..ple.ngram_size {
        if !cut {
            let t = if pos >= s { tokens[pos - s] as i64 } else { -1 };
            if t < 0 || t == eos {
                cut = true;
            } else {
                ctx[s] = t;
            }
        }
        // cut stays true: ctx[s] remains eos
    }
    ctx
}

/// PLE n-gram row gather (host): extends the token history, hashes the
/// ctx windows, and dequantizes the `n_heads` rows/token from the
/// shared (mmap-only) table. Shared by the CPU forward and the
/// device-resident GPU forward's host bridge.
pub(crate) fn ple_gather(
    qw: &QuantizedWeights,
    ple: &Qwen4Ple,
    q4state: &mut Qwen4State,
    token_ids: &[u32],
    p0: usize,
) -> Vec<f32> {
    let m = token_ids.len();
    q4state.tokens.extend_from_slice(token_ids);
    let row_elems = ple.n_heads * ple.head_dim;
    let mut emb = vec![0.0f32; m * row_elems];
    if let Some((dtype, bytes)) = qw.get_typed("model.per_layer_token_embd.weight") {
        use tempura_kernels::ggml::GgmlType;
        let _ = GgmlType::F32;
        let bs = dtype.block_size();
        let tsz = dtype.type_size();
        for t in 0..m {
            let ctx = ple_ctx(ple, &q4state.tokens, p0 + t);
            let rows = ple_row_indices(ple, &ctx);
            for hh in 0..ple.n_heads {
                let r = rows[hh] as usize;
                let dst = (t * ple.n_heads + hh) * ple.head_dim;
                let w = ple.head_dim;
                if w.is_multiple_of(bs) {
                    // rows are block-aligned
                    let off = r * (w / bs) * tsz;
                    let nbytes = (w / bs) * tsz;
                    if off + nbytes <= bytes.len() {
                        let row = tempura_kernels::ggml::dequantize::dequantize_to_f32(
                            dtype,
                            &bytes[off..off + nbytes],
                            w,
                        );
                        emb[dst..dst + w].copy_from_slice(&row);
                    }
                } else {
                    // the table is quantized as ONE flat blob (ggml
                    // quantizes the flattened tensor): a row may start
                    // mid-block -- dequant the covering blocks, slice
                    let (e0, e1) = (r * w, r * w + w);
                    let b0 = e0 / bs;
                    let b1 = e1.div_ceil(bs);
                    let off = b0 * tsz;
                    let nbytes = (b1 - b0) * tsz;
                    let nelems = (b1 - b0) * bs;
                    if off + nbytes <= bytes.len() {
                        let deq = tempura_kernels::ggml::dequantize::dequantize_to_f32(
                            dtype,
                            &bytes[off..off + nbytes],
                            nelems,
                        );
                        let skip = e0 - b0 * bs;
                        emb[dst..dst + w].copy_from_slice(&deq[skip..skip + w]);
                    }
                }
            }
        }
    } else if let Some(table) = qw.get_f32("model.per_layer_token_embd.weight") {
        for t in 0..m {
            let ctx = ple_ctx(ple, &q4state.tokens, p0 + t);
            let rows = ple_row_indices(ple, &ctx);
            for hh in 0..ple.n_heads {
                let src = rows[hh] as usize * ple.head_dim;
                let dst = (t * ple.n_heads + hh) * ple.head_dim;
                if src + ple.head_dim <= table.len() {
                    emb[dst..dst + ple.head_dim].copy_from_slice(&table[src..src + ple.head_dim]);
                }
            }
        }
    } else {
        panic!("qwen4: PLE table missing");
    }
    // optional FP8 per-tensor scale
    if let Some(scale) = qw.get_f32("model.per_layer_token_embd.scale") {
        let s = scale[0];
        for v in emb.iter_mut() {
            *v *= s;
        }
    }
    emb
}

/// ROUND 30 — the PLE n-gram gather over the ROW-SHARDED table. The
/// hash ([`ple_row_indices`], [`ple_ctx`]) is replicated — identical
/// indices on every rank — and each rank dequantizes only the rows its
/// `[ple_lo, ple_lo+rows_loc)` slice owns (zeros elsewhere); the
/// COPY GATHER assembles everyone's rows and every (token, head) picks
/// its row's owner segment. Bit-exact vs [`ple_gather`]: rows are
/// copies, and the FP8 scale applies AFTER assembly exactly as mono
/// applies it after the local gather (same elementwise multiply).
///
/// The slice geometry is derived from the LOCAL table the shard
/// carries (block-aligned rows required — the flat-blob mid-block-row
/// form cannot slice at the raw level; the 35B's head_dim 128 over
/// IQ4_NL blocks of 32 is aligned, and the crafted tiny configs are
/// f32).
#[allow(clippy::too_many_arguments)]
pub(crate) fn ple_gather_tp(
    qw: &QuantizedWeights,
    ple: &Qwen4Ple,
    q4state: &mut Qwen4State,
    token_ids: &[u32],
    p0: usize,
    dims: &TpDims,
    ep: &mut dyn EpExchange,
) -> Vec<f32> {
    let m = token_ids.len();
    q4state.tokens.extend_from_slice(token_ids);
    let row_elems = ple.n_heads * ple.head_dim;
    let w = ple.head_dim;
    let name = "model.per_layer_token_embd.weight";
    // my row range + the local row count
    let (ple_lo, rows_loc): (usize, usize);
    let mut emb = vec![0.0f32; m * row_elems];
    if let Some((dtype, bytes)) = qw.get_typed(name) {
        use tempura_kernels::ggml::GgmlType;
        let bs = dtype.block_size();
        let tsz = dtype.type_size();
        assert!(
            w.is_multiple_of(bs),
            "ple_gather_tp: the sharded PLE table must be row-block aligned"
        );
        let row_bytes = (w / bs) * tsz;
        rows_loc = bytes.len() / row_bytes;
        ple_lo = dims.rank as usize * rows_loc;
        let mut seg = vec![0.0f32; m * row_elems];
        for t in 0..m {
            let ctx = ple_ctx(ple, &q4state.tokens, p0 + t);
            let rows = ple_row_indices(ple, &ctx);
            for hh in 0..ple.n_heads {
                let r = rows[hh] as usize;
                if r >= ple_lo && r < ple_lo + rows_loc {
                    let off = (r - ple_lo) * row_bytes;
                    let row = tempura_kernels::ggml::dequantize::dequantize_to_f32(
                        dtype,
                        &bytes[off..off + row_bytes],
                        w,
                    );
                    let dst = (t * ple.n_heads + hh) * w;
                    seg[dst..dst + w].copy_from_slice(&row);
                }
            }
        }
        let world = dims.world as usize;
        let mut envelope = vec![0.0f32; world * m * row_elems];
        ep.gather(&seg, &mut envelope)
            .unwrap_or_else(|e| panic!("ep gather (ple): {e}"));
        for t in 0..m {
            let ctx = ple_ctx(ple, &q4state.tokens, p0 + t);
            let rows = ple_row_indices(ple, &ctx);
            for hh in 0..ple.n_heads {
                let r = rows[hh] as usize;
                let owner = (r / rows_loc).min(world - 1);
                let src = owner * m * row_elems + (t * ple.n_heads + hh) * w;
                let dst = (t * ple.n_heads + hh) * w;
                emb[dst..dst + w].copy_from_slice(&envelope[src..src + w]);
            }
        }
    } else if let Some(table) = qw.get_f32(name) {
        rows_loc = table.len() / w;
        ple_lo = dims.rank as usize * rows_loc;
        let mut seg = vec![0.0f32; m * row_elems];
        for t in 0..m {
            let ctx = ple_ctx(ple, &q4state.tokens, p0 + t);
            let rows = ple_row_indices(ple, &ctx);
            for hh in 0..ple.n_heads {
                let r = rows[hh] as usize;
                if r >= ple_lo && r < ple_lo + rows_loc {
                    let src = (r - ple_lo) * w;
                    let dst = (t * ple.n_heads + hh) * w;
                    seg[dst..dst + w].copy_from_slice(&table[src..src + w]);
                }
            }
        }
        let world = dims.world as usize;
        let mut envelope = vec![0.0f32; world * m * row_elems];
        ep.gather(&seg, &mut envelope)
            .unwrap_or_else(|e| panic!("ep gather (ple): {e}"));
        for t in 0..m {
            let ctx = ple_ctx(ple, &q4state.tokens, p0 + t);
            let rows = ple_row_indices(ple, &ctx);
            for hh in 0..ple.n_heads {
                let r = rows[hh] as usize;
                let owner = (r / rows_loc).min(world - 1);
                let src = owner * m * row_elems + (t * ple.n_heads + hh) * w;
                let dst = (t * ple.n_heads + hh) * w;
                emb[dst..dst + w].copy_from_slice(&envelope[src..src + w]);
            }
        }
    } else {
        panic!("qwen4: PLE table missing");
    }
    if let Some(scale) = qw.get_f32("model.per_layer_token_embd.scale") {
        let s = scale[0];
        for v in emb.iter_mut() {
            *v *= s;
        }
    }
    emb
}

/// The full Qwen4 CPU forward. Returns logits [m * vocab].
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
pub fn forward_qwen4(
    qw: &QuantizedWeights,
    cfg: &ModelConfig,
    q4: &Qwen4Extras,
    session: &mut InferenceSession,
    token_ids: &[u32],
) -> Vec<f32> {
    forward_qwen4_exec(&Q4Exec::cpu(), qw, cfg, q4, session, token_ids, None, None)
}

/// EP round 29 — the expert-parallel CPU forward (v1: MoE sublayers run
/// EP over [`crate::ep::EpExchange`]; every non-MoE sublayer runs
/// replicated on every rank). The MoE routed sum is bit-exact vs
/// [`forward_qwen4`] by construction (see [`moe_ffn_ep`]).
pub fn forward_qwen4_ep(
    qw: &QuantizedWeights,
    cfg: &ModelConfig,
    q4: &Qwen4Extras,
    session: &mut InferenceSession,
    token_ids: &[u32],
    ep: &mut dyn crate::ep::EpExchange,
) -> Vec<f32> {
    forward_qwen4_exec(
        &Q4Exec::cpu(),
        qw,
        cfg,
        q4,
        session,
        token_ids,
        Some(ep),
        None,
    )
}

/// ROUND 33 (GPU phase round 2) — the composed GPU forward, stage-1
/// class: [`forward_qwen4_ep_tp`]'s exact structure with every
/// projection GEMM on the device through the `qwen4_gpu_qmm` bridge
/// (`Q4Exec{gpu}`) — the per-rank weight shards live in device memory
/// (`CutileGpuModel::from_quantized` on the shard), the collectives
/// exchange host slices over the wire unchanged, the layer loop /
/// windowed attention / routing stay the CPU reference.
///
/// BIT-EXACTNESS vs the mono-GPU arm holds by the CPU composed engine's
/// copy/slice construction, PROVIDED both arms run the same GEMM class:
/// the mono reference must bisect off the m>1 device MoE/QSA arms
/// (TEMPURA_NO_Q4_MOE_PF_FULL_PREFILL=1 + TEMPURA_NO_Q4_QSA_PREFILL=1)
/// so its MoE runs the same per-expert bridge GEMMs and its attention
/// the CPU reference, and the composed arm must NOT route m=1 into the
/// device-resident decode stack (it never does — the res stack is
/// mono-only; the mono reference bisects TEMPURA_NO_Q4_RES=1 to match).
/// The GEMM classes the two arms then share: m=1 GEMV (bit-identical
/// per row, n-independent) and the m>1 mmq (the (J,S) table is n-only
/// and every composed site lands in its mono twin's bucket).
#[cfg(feature = "cutile")]
#[allow(clippy::too_many_arguments)]
pub fn forward_qwen4_ep_tp_on_gpu(
    gpu: &crate::cutile_gpu_forward::CutileGpuModel,
    qw: &QuantizedWeights,
    cfg: &ModelConfig,
    q4: &Qwen4Extras,
    session: &mut InferenceSession,
    token_ids: &[u32],
    ep: &mut dyn crate::ep::EpExchange,
    dims: &TpDims,
) -> Vec<f32> {
    debug_assert!(
        cfg.num_attention_heads == dims.heads_loc && cfg.num_kv_heads == dims.kv_heads_loc,
        "forward_qwen4_ep_tp_on_gpu: build the session with the LOCAL config"
    );
    forward_qwen4_exec(
        &Q4Exec { gpu: Some(gpu) },
        qw,
        cfg,
        q4,
        session,
        token_ids,
        Some(ep),
        Some(dims),
    )
}

/// ROUND 30 — the COMPOSED TP+EP CPU forward: attention sublayers
/// TP-windowed (q|gate/k/v column-sharded, per-rank KV window, the
/// attn_out COPY GATHER, replicated o_proj — see [`qsa_sublayer_tp`]),
/// embedding + PLE table + lm_head row-sharded (see
/// [`ple_gather_tp`]), MoE sublayers EXPERT-parallel ([`moe_ffn_ep`]),
/// everything else replicated. Bit-exact vs [`forward_qwen4`] by
/// construction: every sharded site is column/row-sliced (element-wise
/// arithmetic preserved) and every cross-rank exchange is a COPY.
///
/// CONTRACTS (the caller's): `cfg` is the rank's LOCAL session config
/// (num_attention_heads == dims.heads_loc, num_kv_heads ==
/// dims.kv_heads_loc — `local_config`-equivalent), `dims` is the
/// STAMPED per-rank window ([`crate::tp::stamp_rank_composed`]), and
/// every sub-collective is called in the SAME order on every rank (the
/// layer kinds are config-global, so the forward is lockstep).
pub fn forward_qwen4_ep_tp(
    qw: &QuantizedWeights,
    cfg: &ModelConfig,
    q4: &Qwen4Extras,
    session: &mut InferenceSession,
    token_ids: &[u32],
    ep: &mut dyn crate::ep::EpExchange,
    dims: &TpDims,
) -> Vec<f32> {
    debug_assert!(
        cfg.num_attention_heads == dims.heads_loc && cfg.num_kv_heads == dims.kv_heads_loc,
        "forward_qwen4_ep_tp: build the session with the LOCAL config"
    );
    forward_qwen4_exec(
        &Q4Exec::cpu(),
        qw,
        cfg,
        q4,
        session,
        token_ids,
        Some(ep),
        Some(dims),
    )
}

/// ignition-loop #23 discriminator (a): the prefill-exit A/B checksum.
/// TEMPURA_Q4_KV_CKSUM=1 checksums the state a host-bridged prefill
/// leaves behind -- per model layer, in model order -- so two runs of
/// the same chunk under churn diff line-for-line and the FIRST
/// divergent layer names the entry stage. Every ignited pair in every
/// recorded arm diverges at the session's first scored position
/// (dump pos 0 = the prefill logits' own logprob), so the divergence
/// must already be present in this snapshot or in the logits
/// themselves; a fully-clean snapshot with a divergent dump would
/// instead indict the bridge/decode.
///
/// Every line: `[kv-cksum] pre=<ordinal> m=<m> nm=<name> n=<elems>
/// ck=<fnv1a64>` -- `pre` counts EVERY instrumented prefill in call
/// order (warm-up ladders included; both arms of a pair run the same
/// deterministic protocol, so the ordinal aligns exactly). Names:
/// `logits` (the returned row -- dump pos 0's direct input),
/// `L<layer>:k`/`L<layer>:v` (the host KV live prefix) plus
/// `:blk<b>` 64-token blocks, `L<layer>:gdn`/`L<layer>:gdn:conv`
/// (the host DeltaNet state), `L<layer>:idx_raw`/`L<layer>:idx_pooled`
/// (the QSA indexer caches), `ple:hist`/`ple:tokens` (the PLE
/// n-gram state). Host data only -- zero device reads, zero stream
/// syncs: the walk cannot perturb what it measures.
#[cfg(feature = "cutile")]
fn q4_kv_cksum_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("TEMPURA_Q4_KV_CKSUM").is_ok()
            || std::env::var("TEMPURA_Q4_SUB_CKSUM").is_ok()
            || std::env::var("TEMPURA_Q4_MIX_CKSUM").is_ok()
    })
}

/// Per-SUBLAYER grain of the prefill-exit A/B checksum (discriminator
/// (a)'s recorded next step): TEMPURA_Q4_SUB_CKSUM=1 adds the in-layer
/// checkpoints after each device-GEMM sublayer -- the attention- and
/// FFN-side hc_mix outs (cur/inject, fcur/finject), the attn/GDN and
/// MoE block_outs, and the end-of-block res_hc (`L<l>:res_hc:x`,
/// which splits the layer's block from the NEXT layer's PLE apply --
/// the kh arm's `L0-block ∪ PLE@1` bracket). SUB implies the KV
/// stream: the pre-ordinal machinery is shared and the prefill-exit
/// snapshot stays aligned.
#[cfg(feature = "cutile")]
fn q4_sub_cksum_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("TEMPURA_Q4_SUB_CKSUM").is_ok()
            || std::env::var("TEMPURA_Q4_MIX_CKSUM").is_ok()
    })
}

#[cfg(feature = "cutile")]
fn q4_kv_cksum_next_pre() -> u64 {
    static C: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    C.fetch_add(1, std::sync::atomic::Ordering::SeqCst)
}

/// The prefill ordinal the in-flight exec allocated (the snapshot at
/// prefill exit reuses it so every line of one prefill shares `pre`).
/// ONE shared static (the first cut had two function-local `static
/// CUR`s -- set_current wrote one and current() read the other, so
/// every snapshot line was mis-tagged pre=0).
#[cfg(feature = "cutile")]
fn q4_kv_cksum_shared_current() -> &'static std::sync::atomic::AtomicU64 {
    static CUR: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    &CUR
}

#[cfg(feature = "cutile")]
fn q4_kv_cksum_set_current(pre: u64) {
    q4_kv_cksum_shared_current().store(pre, std::sync::atomic::Ordering::SeqCst);
}

#[cfg(feature = "cutile")]
fn q4_kv_cksum_current() -> u64 {
    q4_kv_cksum_shared_current().load(std::sync::atomic::Ordering::SeqCst)
}

#[cfg(feature = "cutile")]
fn q4_kv_cksum_emit(pre: u64, m: usize, name: &str, elems: usize, bytes: &[u8]) {
    // FNV-1a 64 over the raw bytes (same walker contract as the
    // [q4-cksum] instrument: NaN payloads hash bit-exactly).
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    eprintln!("[kv-cksum] pre={pre} m={m} nm={name} n={elems} ck={h:016x}");
}

/// Word-wise FNV-1a 64 (4-byte steps: the byte loop's ~10-17ms per
/// 8.4MB res_hc stretched the mid-prefill inter-launch gaps enough to
/// shift the allocator regime -- the observer effect measured
/// 2026-12-25, kh-quiet run 1 igniting on a CPU-loaded box with NO
/// churn). Same bits, same order, ~4x fewer iterations; both arms run
/// the same walker so the A/B comparison stays exact.
#[cfg(feature = "cutile")]
fn q4_kv_cksum_words(pre: u64, m: usize, name: &str, words: &[u32]) {
    let mut h: u64 = 0xcbf29ce484222325;
    for &w in words {
        h ^= w as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    let n = words.len();
    eprintln!("[kv-cksum] pre={pre} m={m} nm={name} n={n} ck={h:016x}");
}

#[cfg(feature = "cutile")]
fn q4_kv_cksum_f32(pre: u64, m: usize, name: &str, s: &[f32]) {
    if s.is_empty() {
        q4_kv_cksum_emit(pre, m, name, 0, &[]);
        return;
    }
    // SAFETY: f32 is 4-byte aligned; the word view covers the same bytes.
    let words = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u32, s.len()) };
    q4_kv_cksum_words(pre, m, name, words);
}

#[cfg(feature = "cutile")]
fn q4_kv_cksum_u32(pre: u64, m: usize, name: &str, s: &[u32]) {
    q4_kv_cksum_words(pre, m, name, s);
}

#[cfg(feature = "cutile")]
fn q4_kv_cksum_snapshot(cfg: &ModelConfig, session: &InferenceSession, logits: &[f32], m: usize) {
    let pre = q4_kv_cksum_current();
    let seq_len = session.cache.seq_len;
    eprintln!("[kv-cksum] pre={pre} m={m} nm=st:header n={seq_len} ck=0 (live kv prefix rows)");
    q4_kv_cksum_f32(pre, m, "logits", logits);
    let kinds = match cfg.layer_kinds.as_ref() {
        Some(k) => k.clone(),
        None => {
            // Non-hybrid: no layer map -- walk the cache slots directly
            // (slot-ordinal names; the differ aligns them the same way).
            for slot in 0..session.cache.k.len() {
                let k = session.cache.k_data(slot, seq_len);
                let v = session.cache.v_data(slot, seq_len);
                q4_kv_cksum_f32(pre, m, &format!("k{slot}"), &k);
                q4_kv_cksum_f32(pre, m, &format!("v{slot}"), &v);
                let kv_dim = if seq_len > 0 { k.len() / seq_len } else { 0 };
                let blk = 64 * kv_dim;
                if blk > 0 {
                    for (b, ks) in k.chunks(blk).enumerate() {
                        q4_kv_cksum_f32(pre, m, &format!("k{slot}:blk{b}"), ks);
                    }
                    for (b, vs) in v.chunks(blk).enumerate() {
                        q4_kv_cksum_f32(pre, m, &format!("v{slot}:blk{b}"), vs);
                    }
                }
            }
            if let Some(q4s) = session.qwen4_state.as_ref() {
                q4_kv_cksum_f32(pre, m, "ple:hist", &q4s.ple_hist);
                q4_kv_cksum_u32(pre, m, "ple:tokens", &q4s.tokens);
            }
            return;
        }
    };
    let clm = cfg.cache_layer_map();
    let mut dn_idx = 0usize;
    let mut qsa_idx = 0usize;
    for layer in 0..kinds.len() {
        match kinds[layer] {
            LayerKind::Attention => {
                if let Some(slot) = clm[layer] {
                    // The live prefix via the same accessor the decode
                    // bridge consumes (Cow: f16/compressed modes decode
                    // on the fly; the plain f32 path borrows).
                    let k = session.cache.k_data(slot, seq_len);
                    let v = session.cache.v_data(slot, seq_len);
                    q4_kv_cksum_f32(pre, m, &format!("L{layer}:k"), &k);
                    q4_kv_cksum_f32(pre, m, &format!("L{layer}:v"), &v);
                    // 64-token blocks: WHICH positions' rows diverged
                    // (a whole-tensor delta = a projection-GEMM-level
                    // divergence; one block = a localized read).
                    let kv_dim = if seq_len > 0 { k.len() / seq_len } else { 0 };
                    let blk = 64 * kv_dim;
                    if blk > 0 {
                        for (b, ks) in k.chunks(blk).enumerate() {
                            q4_kv_cksum_f32(pre, m, &format!("L{layer}:k:blk{b}"), ks);
                        }
                        for (b, vs) in v.chunks(blk).enumerate() {
                            q4_kv_cksum_f32(pre, m, &format!("L{layer}:v:blk{b}"), vs);
                        }
                    }
                }
                if let Some(q4s) = session.qwen4_state.as_ref() {
                    if qsa_idx < q4s.idx_raw.len() {
                        q4_kv_cksum_f32(
                            pre,
                            m,
                            &format!("L{layer}:idx_raw"),
                            &q4s.idx_raw[qsa_idx],
                        );
                    }
                    if qsa_idx < q4s.idx_pooled.len() {
                        q4_kv_cksum_f32(
                            pre,
                            m,
                            &format!("L{layer}:idx_pooled"),
                            &q4s.idx_pooled[qsa_idx],
                        );
                    }
                }
                qsa_idx += 1;
            }
            LayerKind::DeltaNet => {
                if let Some(dn) = session.deltanet_state.as_ref() {
                    if dn_idx < dn.state_count() {
                        q4_kv_cksum_f32(pre, m, &format!("L{layer}:gdn"), dn.state(dn_idx));
                        q4_kv_cksum_f32(
                            pre,
                            m,
                            &format!("L{layer}:gdn:conv"),
                            dn.conv_state(dn_idx),
                        );
                    }
                }
                dn_idx += 1;
            }
        }
    }
    if let Some(q4s) = session.qwen4_state.as_ref() {
        q4_kv_cksum_f32(pre, m, "ple:hist", &q4s.ple_hist);
        q4_kv_cksum_u32(pre, m, "ple:tokens", &q4s.tokens);
    }
}

/// Stage-1 GPU entry (TEMPURA_NO_Q4_GPU=1 bisects to the CPU forward):
/// every projection GEMM runs on the device via
/// [`CutileGpuModel::qwen4_gpu_qmm`]; the layer loop, state and all
/// non-GEMM stages are the CPU reference unchanged.
#[cfg(feature = "cutile")]
#[allow(clippy::too_many_arguments)]
pub fn forward_qwen4_on_gpu(
    gpu: &crate::cutile_gpu_forward::CutileGpuModel,
    qw: &QuantizedWeights,
    cfg: &ModelConfig,
    q4: &Qwen4Extras,
    session: &mut InferenceSession,
    token_ids: &[u32],
) -> Vec<f32> {
    // Stage-3 device-resident decode: the layer loop stays on the
    // device (HC kernels, GDN, grouped MoE); the QSA attention and PLE
    // sublayers remain host-bridged inside it.
    if token_ids.len() == 1 && gpu.q4_res_available() {
        // The m=1 decode CUDA graph (segmented around the in-step host
        // work): warm-up, capture, then replay. TEMPURA_NO_Q4_GRAPH=1
        // bisects to the eager resident forward (the bit-identity bar:
        // graph ON vs OFF must reproduce the nll EXACTLY).
        if let Some(crate::cutile_gpu_forward::Q4StepOut::Logits(logits)) =
            gpu.forward_qwen4_res_graph(qw, cfg, q4, session, token_ids, false)
        {
            return logits;
        }
        return gpu.forward_qwen4_res(qw, cfg, q4, session, token_ids);
    }
    // A host-bridged forward (prefill chunk, bisect arm) advances the
    // CPU DeltaNet state -- flush the device copy first when it ran
    // ahead (the decode steps owned it).
    gpu.q4_flush_session_gdn(session);
    gpu.q4_flush_session_ple(session);
    let logits = forward_qwen4_exec(
        &Q4Exec { gpu: Some(gpu) },
        qw,
        cfg,
        q4,
        session,
        token_ids,
        None,
        None,
    );
    // ignition-loop #23 discriminator (a): snapshot the state this
    // prefill leaves behind (host KV + GDN + QSA/PLE + the returned
    // logits) so an A/B pair under churn names the entry stage.
    if q4_kv_cksum_on() {
        q4_kv_cksum_snapshot(cfg, session, &logits, token_ids.len());
        // ign5: fold + emit this prefill's intra-mixer device
        // checkpoints (no-op unless TEMPURA_Q4_MIX_CKSUM armed them).
        gpu.q4_mix_cksum_flush(q4_kv_cksum_current(), token_ids.len());
    }
    logits
}

/// Greedy twin of [`forward_qwen4_on_gpu`] for PURE-GREEDY sessions
/// (see `SamplingParams::is_greedy`): the token is computed ON DEVICE
/// (the graph's lm_head output through the greedy-argmax kernel -- a
/// 4-byte download) instead of downloading the full logits row and
/// running the host sampler. The token is EXACTLY the argmax of the
/// logits the non-greedy path would download (the kernel's tie-break
/// matches Rust `max_by`). Returns None when the greedy route is
/// unavailable -- the caller falls back to `forward_with_kv` + host
/// sampling, which produces the same token.
#[cfg(feature = "cutile")]
pub fn forward_qwen4_on_gpu_greedy(
    gpu: &crate::cutile_gpu_forward::CutileGpuModel,
    qw: &QuantizedWeights,
    cfg: &ModelConfig,
    q4: &Qwen4Extras,
    session: &mut InferenceSession,
    token_ids: &[u32],
) -> Option<u32> {
    if token_ids.len() != 1 || !gpu.q4_res_available() {
        return None;
    }
    // TEMPURA_NO_Q4_GPU / TEMPURA_NO_Q4_GREEDY_GPU bisect to the
    // logits+host-sampling path (the caller's fallback), which honors
    // NO_Q4_GPU itself.
    if std::env::var("TEMPURA_NO_Q4_GPU").as_deref() == Ok("1")
        || std::env::var("TEMPURA_NO_Q4_GREEDY_GPU").as_deref() == Ok("1")
    {
        return None;
    }
    match gpu.forward_qwen4_res_graph(qw, cfg, q4, session, token_ids, true) {
        Some(crate::cutile_gpu_forward::Q4StepOut::Token(tok)) => Some(tok),
        // Argmax kernel unavailable: the graph still ran -- reduce the
        // row on the host (identical token).
        Some(crate::cutile_gpu_forward::Q4StepOut::Logits(logits)) => {
            Some(crate::model::argmax(&logits))
        }
        // Warm-up / capture refused: the eager resident forward (the
        // same fallback forward_qwen4_on_gpu takes).
        None => {
            let logits = gpu.forward_qwen4_res(qw, cfg, q4, session, token_ids);
            Some(crate::model::argmax(&logits))
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn forward_qwen4_exec(
    exec: &Q4Exec,
    qw: &QuantizedWeights,
    cfg: &ModelConfig,
    q4: &Qwen4Extras,
    session: &mut InferenceSession,
    token_ids: &[u32],
    mut ep: Option<&mut dyn crate::ep::EpExchange>,
    tp: Option<&TpDims>,
) -> Vec<f32> {
    let h = cfg.hidden_size;
    let hc = q4.hc;
    let hc_dim = h * hc;
    let m = token_ids.len();
    let p0 = session.position;
    let positions: Vec<u32> = (p0..p0 + m).map(|p| p as u32).collect();
    let layer_kinds = cfg.layer_kinds.as_ref().expect("qwen4: layer_kinds unset");
    // ignition-loop #23 discriminator (a): this prefill's checksum
    // ordinal is allocated HERE so the per-layer hidden-stream lines
    // (below) and the prefill-exit snapshot share one `pre`.
    #[cfg(feature = "cutile")]
    if q4_kv_cksum_on() {
        let pre = q4_kv_cksum_next_pre();
        q4_kv_cksum_set_current(pre);
        eprintln!("[kv-cksum] pre={pre} m={m} nm=exec:entry n={m} ck=0 (prefill starts)");
    }
    let mut q4state = match session.qwen4_state.take() {
        Some(st) => st,
        None => {
            assert_eq!(p0, 0, "qwen4: session state lost mid-sequence");
            Qwen4State::new(cfg)
        }
    };

    // -- embedding: hc copies of the token embedding ----------------------
    let t0 = std::time::Instant::now();
    let mut res_hc = vec![0.0f32; m * hc_dim];
    if let Some(dims) = tp {
        // ROUND 30: vocab-parallel embedding — each rank contributes its
        // OWNED rows (zeros elsewhere), the copy gather assembles every
        // rank's segment, each token picks its owner's row. Pure copies:
        // the picked row IS mono's `embed_token` row, bit-exact.
        let world = dims.world as usize;
        let mut seg = vec![0.0f32; m * h];
        for (t, &tok) in token_ids.iter().enumerate() {
            let tok = tok as usize;
            if tok >= dims.vocab_lo && tok < dims.vocab_lo + dims.vocab_loc {
                qw.embed_token(
                    (tok - dims.vocab_lo) as u32,
                    h,
                    &mut seg[t * h..(t + 1) * h],
                );
            }
        }
        let mut envelope = vec![0.0f32; world * m * h];
        ep.as_deref_mut()
            .expect("tp mode requires the EP exchange (the gather handle)")
            .gather(&seg, &mut envelope)
            .unwrap_or_else(|e| panic!("ep gather (embedding): {e}"));
        for (t, &tok) in token_ids.iter().enumerate() {
            let owner = ((tok as usize) / dims.vocab_loc).min(world - 1);
            let src = owner * m * h + t * h;
            let row = &mut res_hc[t * hc_dim..(t + 1) * hc_dim];
            row[..h].copy_from_slice(&envelope[src..src + h]);
            for s in 1..hc {
                let (first, rest) = row.split_at_mut(h);
                rest[(s - 1) * h..s * h].copy_from_slice(first);
            }
        }
    } else {
        for (t, &tok) in token_ids.iter().enumerate() {
            let row = &mut res_hc[t * hc_dim..(t + 1) * hc_dim];
            qw.embed_token(tok, h, &mut row[..h]);
            for s in 1..hc {
                let (first, rest) = row.split_at_mut(h);
                rest[(s - 1) * h..s * h].copy_from_slice(first);
            }
        }
    }
    if q4prof::enabled() {
        q4prof::add(q4prof::EMBED, t0);
    }

    if std::env::var("TEMPURA_Q4_TD").is_ok() {
        td_dump("model.input_embed", &res_hc[..m * h]);
        td_dump("hc_init", &res_hc);
    }
    #[cfg(feature = "cutile")]
    if q4_kv_cksum_on() {
        q4_kv_cksum_f32(q4_kv_cksum_current(), m, "embed:res_hc", &res_hc);
    }

    // -- PLE row gather (host-side hash, before the layer loop) ------------
    let mut ple_emb: Option<Vec<f32>> = None;
    let t0 = std::time::Instant::now();
    if let Some(ple) = &q4.ple {
        let emb = match tp {
            Some(dims) => ple_gather_tp(
                qw,
                ple,
                &mut q4state,
                token_ids,
                p0,
                dims,
                ep.as_deref_mut().expect("tp mode requires the EP exchange"),
            ),
            None => ple_gather(qw, ple, &mut q4state, token_ids, p0),
        };
        if std::env::var("TEMPURA_Q4_TD").is_ok() {
            td_dump("ple_embd", &emb);
        }
        ple_emb = Some(emb);
    }
    if q4prof::enabled() {
        q4prof::add(q4prof::PLE, t0);
    }

    let mut block_out = vec![0.0f32; m * h];
    let mut dn_idx = 0usize;
    let mut attn_idx = 0usize;
    // GDN device-prefill eligibility (all-or-nothing, see the layer loop)
    // + the ran-flag for the end-of-forward staleness direction.
    #[cfg(feature = "cutile")]
    let gdn_pf = exec.gpu.map(|g| g.q4_gdn_prefill_ok(m)).unwrap_or(false);
    #[cfg(not(feature = "cutile"))]
    let _gdn_pf = false;
    // mutated only under cfg(feature = "cutile")
    #[allow(unused_mut)]
    let mut gdn_dev_ran = false;

    // the MTP block (layers >= trunk) is not run by the v1 forward
    let trunk_layers = cfg.num_layers - q4.mtp_layers;
    for layer in 0..trunk_layers {
        let prefix = format!("model.layers.{layer}");

        // -- PLE (before the layer's attn mixer, llama.cpp graph order) ----
        if let Some(ple) = &q4.ple {
            if ple.layer == layer {
                let emb = ple_emb.as_ref().unwrap();
                let t0 = std::time::Instant::now();
                apply_ple(
                    exec,
                    qw,
                    cfg,
                    q4,
                    ple,
                    layer,
                    emb,
                    &mut res_hc,
                    m,
                    &mut q4state,
                );
                if q4prof::enabled() {
                    q4prof::add(q4prof::PLE, t0);
                }
            }
        }

        if std::env::var("TEMPURA_Q4_TD").is_ok() {
            td_dump(&format!("res_hc_post_ple_or_layer-{layer}"), &res_hc);
        }
        // the residual stream ENTERING this layer -- the per-layer grain
        // of discriminator (a): the first divergent res_hc names the
        // layer whose previous compute ignited (clean here + divergent
        // writes below = the entry is INSIDE this layer's sublayer).
        #[cfg(feature = "cutile")]
        if q4_kv_cksum_on() {
            q4_kv_cksum_f32(
                q4_kv_cksum_current(),
                m,
                &format!("L{layer}:res_hc"),
                &res_hc,
            );
        }
        // -- attention-side HC mixer ---------------------------------------
        let t0 = std::time::Instant::now();
        let (cur, inject) = hc_mix(
            exec,
            qw,
            cfg,
            q4,
            &res_hc,
            m,
            &format!("{prefix}.hc_attn_norm.weight"),
            &format!("{prefix}.hc_attn_down_inject.weight"),
            &format!("{prefix}.hc_attn_up.weight"),
            Some(&format!("{prefix}.hc_attn_inject.weight")),
            &format!("L{layer}:hc_a"),
        );
        if q4prof::enabled() {
            q4prof::add(q4prof::HC_MIX, t0);
        }

        if std::env::var("TEMPURA_Q4_TD").is_ok() {
            td_dump(&format!("hc_mixed_attn-{layer}"), &cur);
        }
        #[cfg(feature = "cutile")]
        if q4_sub_cksum_on() {
            let pre = q4_kv_cksum_current();
            q4_kv_cksum_f32(pre, m, &format!("L{layer}:hc_a"), &cur);
            q4_kv_cksum_f32(pre, m, &format!("L{layer}:hc_a:inj"), &inject);
        }
        match layer_kinds[layer] {
            LayerKind::DeltaNet => {
                let t0 = std::time::Instant::now();
                // -- device prefill arm (stage 4): the whole GDN chain on
                // the device, the per-session device state advanced. The
                // eligibility was pre-validated for the WHOLE forward
                // (all-or-nothing: a mid-forward host fallback would read
                // a CPU DeltaNet state earlier device layers left
                // behind). TEMPURA_NO_Q4_GDN_PREFILL=1 bisects.
                // mutated only under cfg(feature = "cutile")
                #[allow(unused_mut)]
                let mut ran_dev = false;
                #[cfg(feature = "cutile")]
                if gdn_pf {
                    if let Some(res) = exec
                        .gpu
                        .and_then(|g| g.q4_gdn_prefill_gpu(session, layer, dn_idx, &cur, m, h))
                    {
                        debug_assert_eq!(res.len(), m * h);
                        block_out[..m * h].copy_from_slice(&res);
                        ran_dev = true;
                        gdn_dev_ran = true;
                    }
                }
                if !ran_dev {
                    gdn_sublayer_qwen4(
                        exec,
                        qw,
                        cfg,
                        q4,
                        layer,
                        dn_idx,
                        &cur,
                        m,
                        session.deltanet_state.as_mut().unwrap(),
                        &mut block_out,
                    );
                }
                if q4prof::enabled() {
                    q4prof::add(q4prof::GDN_HOST, t0);
                }
                dn_idx += 1;
            }
            LayerKind::Attention => {
                let t0 = std::time::Instant::now();
                match tp {
                    Some(dims) => qsa_sublayer_tp(
                        exec,
                        qw,
                        cfg,
                        q4,
                        layer,
                        attn_idx,
                        &cur,
                        m,
                        &positions,
                        session,
                        &mut q4state,
                        dims,
                        ep.as_deref_mut().expect("tp mode requires the EP exchange"),
                        &mut block_out,
                    ),
                    None => qsa_sublayer(
                        exec,
                        qw,
                        cfg,
                        q4,
                        layer,
                        attn_idx,
                        &cur,
                        m,
                        &positions,
                        session,
                        &mut q4state,
                        &mut block_out,
                    ),
                }
                if q4prof::enabled() {
                    q4prof::add(q4prof::QSA_HOST, t0);
                }
                attn_idx += 1;
            }
        }
        if td_enabled() {
            td_dump(&format!("block_attn-{layer}"), &block_out);
        }
        #[cfg(feature = "cutile")]
        if q4_sub_cksum_on() {
            q4_kv_cksum_f32(
                q4_kv_cksum_current(),
                m,
                &format!("L{layer}:blk_a"),
                &block_out,
            );
        }
        let t0 = std::time::Instant::now();
        hc_combine(&mut res_hc, &block_out, &inject, m, h, hc);
        if q4prof::enabled() {
            q4prof::add(q4prof::HC_COMBINE, t0);
        }

        // -- FFN-side HC mixer + MoE ---------------------------------------
        let t0 = std::time::Instant::now();
        let (fcur, finject) = hc_mix(
            exec,
            qw,
            cfg,
            q4,
            &res_hc,
            m,
            &format!("{prefix}.hc_ffn_norm.weight"),
            &format!("{prefix}.hc_ffn_down_inject.weight"),
            &format!("{prefix}.hc_ffn_up.weight"),
            Some(&format!("{prefix}.hc_ffn_inject.weight")),
            &format!("L{layer}:hc_f"),
        );
        if q4prof::enabled() {
            q4prof::add(q4prof::HC_MIX, t0);
        }
        #[cfg(feature = "cutile")]
        if q4_sub_cksum_on() {
            let pre = q4_kv_cksum_current();
            q4_kv_cksum_f32(pre, m, &format!("L{layer}:hc_f"), &fcur);
            q4_kv_cksum_f32(pre, m, &format!("L{layer}:hc_f:inj"), &finject);
        }
        let t0 = std::time::Instant::now();
        moe_ffn(
            exec,
            qw,
            cfg,
            layer,
            &fcur,
            m,
            &mut block_out,
            ep.as_deref_mut(),
        );
        if q4prof::enabled() {
            q4prof::add(q4prof::MOE_HOST, t0);
        }
        if td_enabled() {
            td_dump(&format!("block_ffn-{layer}"), &block_out);
        }
        #[cfg(feature = "cutile")]
        if q4_sub_cksum_on() {
            q4_kv_cksum_f32(
                q4_kv_cksum_current(),
                m,
                &format!("L{layer}:blk_f"),
                &block_out,
            );
        }
        if td_num(layer) {
            td_dump("ffn_moe_out-0", &block_out);
        }
        let t0 = std::time::Instant::now();
        hc_combine(&mut res_hc, &block_out, &finject, m, h, hc);
        if q4prof::enabled() {
            q4prof::add(q4prof::HC_COMBINE, t0);
        }
        // the block's exit state -- with the NEXT layer's entry
        // checkpoint (`L{l+1}:res_hc`, emitted after that layer's PLE
        // apply) this splits "inside layer l's block" from "the PLE
        // apply at layer l+1": the kh arm's coarsest catch bracket.
        #[cfg(feature = "cutile")]
        if q4_sub_cksum_on() {
            q4_kv_cksum_f32(
                q4_kv_cksum_current(),
                m,
                &format!("L{layer}:res_hc:x"),
                &res_hc,
            );
        }
    }

    // -- final head mixer + lm_head ----------------------------------------
    let t0 = std::time::Instant::now();
    #[cfg(feature = "cutile")]
    if q4_kv_cksum_on() {
        q4_kv_cksum_f32(q4_kv_cksum_current(), m, "final:res_hc", &res_hc);
    }
    let (mixed, _) = hc_mix(
        exec,
        qw,
        cfg,
        q4,
        &res_hc,
        m,
        "model.hc_head_norm.weight",
        "model.hc_head_down.weight",
        "model.hc_head_up.weight",
        None,
        "head",
    );
    #[cfg(feature = "cutile")]
    if q4_kv_cksum_on() {
        q4_kv_cksum_f32(q4_kv_cksum_current(), m, "head:mixed", &mixed);
    }
    if std::env::var("TEMPURA_Q4_TD").is_ok() {
        td_dump("result_norm", &mixed);
    }
    // the forward() contract: ONE vocab-wide logit row for the LAST
    // position (eval/generate argmax/softmax over the whole slice). The
    // all-positions form is available for probing via TEMPURA_Q4_ALL_LOGITS.
    let all = std::env::var("TEMPURA_Q4_ALL_LOGITS").is_ok();
    let rows = if all { m } else { 1 };
    let last = if all { 0 } else { (m - 1) * h };
    let mut logits = vec![0.0f32; rows * cfg.vocab_size];
    match tp {
        None => {
            for r in 0..rows {
                exec.qmm(
                    qw,
                    &mixed[last + r * h..last + (r + 1) * h],
                    "lm_head.weight",
                    &mut logits[r * cfg.vocab_size..(r + 1) * cfg.vocab_size],
                    1,
                    cfg.vocab_size,
                    h,
                );
            }
            if std::env::var("TEMPURA_Q4_TD").is_ok() {
                // the same top3 probe as the composed branch — the
                // near-tie/EOS-flip A/B (mono is the reference chain)
                let mut v: Vec<(usize, f32)> = logits[..cfg.vocab_size]
                    .iter()
                    .enumerate()
                    .map(|(i, &x)| (i, x))
                    .collect();
                v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                v.truncate(3);
                eprintln!(
                    "[TQ] lm_mono top3 {}",
                    v.iter()
                        .map(|(i, x)| format!("id{i}={x:.9e}"))
                        .collect::<Vec<_>>()
                        .join(" ")
                );
            }
        }
        Some(dims) => {
            // ROUND 30: vocab-parallel lm_head — the rank's `vocab_loc`
            // rows (each logit element an independent dot over `h`, so
            // row-slicing preserves every element's arithmetic), the
            // copy gather assembles the padded row V' in RANK order
            // (rank-major envelope: [rank][row][col]), truncate the
            // pad tail (its logits are never read — round 27). The
            // assembled real prefix is mono's row, bit-exact.
            let world = dims.world as usize;
            let vocab_loc = dims.vocab_loc;
            let vocab_padded = world * vocab_loc;
            let mut seg = vec![0.0f32; rows * vocab_loc];
            for r in 0..rows {
                exec.qmm(
                    qw,
                    &mixed[last + r * h..last + (r + 1) * h],
                    "lm_head.weight",
                    &mut seg[r * vocab_loc..(r + 1) * vocab_loc],
                    1,
                    vocab_loc,
                    h,
                );
            }
            let mut envelope = vec![0.0f32; world * rows * vocab_loc];
            ep.as_deref_mut()
                .expect("tp mode requires the EP exchange")
                .gather(&seg, &mut envelope)
                .unwrap_or_else(|e| panic!("ep gather (lm_head): {e}"));
            let mut padded = vec![0.0f32; rows * vocab_padded];
            for r in 0..rows {
                for rank in 0..world {
                    let src = rank * rows * vocab_loc + r * vocab_loc;
                    let dst = r * vocab_padded + rank * vocab_loc;
                    padded[dst..dst + vocab_loc].copy_from_slice(&envelope[src..src + vocab_loc]);
                }
            }
            for r in 0..rows {
                logits[r * cfg.vocab_size..(r + 1) * cfg.vocab_size]
                    .copy_from_slice(&padded[r * vocab_padded..r * vocab_padded + cfg.vocab_size]);
            }
            if std::env::var("TEMPURA_Q4_TD").is_ok() {
                // the near-tie flip hunt: this rank's LOCAL slice max vs
                // the assembled row's winner + its source rank
                let top3 = |xs: &[f32]| -> Vec<(usize, f32)> {
                    let mut v: Vec<(usize, f32)> =
                        xs.iter().enumerate().map(|(i, &x)| (i, x)).collect();
                    v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                    v.truncate(3);
                    v
                };
                let loc = top3(&seg);
                eprintln!(
                    "[TQ] lm_local r{} top3 {}",
                    dims.rank,
                    loc.iter()
                        .map(|(i, v)| format!("id{}={:.9e}", dims.vocab_lo + i, v))
                        .collect::<Vec<_>>()
                        .join(" ")
                );
                let tot = top3(&logits[..cfg.vocab_size]);
                eprintln!(
                    "[TQ] lm_total r{} top3 {}",
                    dims.rank,
                    tot.iter()
                        .map(|(i, v)| format!("id{}(r{})={:.9e}", i, i / vocab_loc, v))
                        .collect::<Vec<_>>()
                        .join(" ")
                );
            }
        }
    }
    if std::env::var("TEMPURA_Q4_TD").is_ok() {
        td_dump("result_output", &logits[..h.min(logits.len())]);
    }
    if q4prof::enabled() {
        q4prof::add(q4prof::HEAD, t0);
        q4prof::report(m);
    }

    session.qwen4_state = Some(q4state);
    // The CPU DeltaNet state advanced: the per-session DEVICE GDN copy
    // (if any) is now behind -- the next resident decode re-syncs.
    // EXCEPT when the device prefill arm ran: then the DEVICE copy is
    // ahead (stale=false -- the next host-bridged forward flushes
    // device -> CPU first, the resident decode uses it directly).
    session.q4_gdn_dev_stale = !gdn_dev_ran;
    // Same for the device QSA pools (k/v mirror + idx_pooled mirror).
    session.q4_qsa_dev_stale = true;
    session.cache.advance(m);
    session.position += m;
    logits
}

/// QSA sparse-attention sublayer (build_layer_attn + build_qsa_sel +
/// build_attn_qsa, single sequence, cache-order cells).
#[allow(clippy::too_many_arguments)]
pub(crate) fn qsa_sublayer(
    exec: &Q4Exec,
    qw: &QuantizedWeights,
    cfg: &ModelConfig,
    q4: &Qwen4Extras,
    layer: usize,
    attn_idx: usize,
    input: &[f32],
    m: usize,
    positions: &[u32],
    session: &mut InferenceSession,
    q4state: &mut Qwen4State,
    out: &mut [f32],
) {
    let h = cfg.hidden_size;
    let n_heads = cfg.num_attention_heads;
    let n_kv_heads = cfg.num_kv_heads;
    let head_dim = cfg.head_dim;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let eps = cfg.layer_norm_eps;
    let prefix = format!("model.layers.{layer}");
    let idx_dim = q4.indexer_head_dim;
    let n_idx_h = q4.indexer_n_heads;
    let kpool = q4.kpool;
    let top_pools = q4.indexer_top_k / kpool;
    let p0 = positions[0] as usize;
    let rope_dim = cfg.rope_dim.unwrap_or(head_dim);
    let idx_rope_dim = rope_dim.min(idx_dim);

    // -- fused [q | gate] projection + k/v ---------------------------------
    let q_name = format!("{prefix}.self_attn.q_proj.weight");
    let q_cols = qw
        .typed_out_cols(&q_name, h)
        .or_else(|| qw.get_f32(&q_name).map(|w| w.len() / h))
        .unwrap_or(2 * q_dim);
    let has_q_gate = q_cols > q_dim;
    let mut qfull = vec![0.0f32; m * q_cols];
    exec.qmm(qw, input, &q_name, &mut qfull, m, q_cols, h);
    let mut q = vec![0.0f32; m * q_dim];
    let mut gate = vec![0.0f32; m * q_dim];
    for t in 0..m {
        for hh in 0..n_heads {
            let src = t * q_cols + hh * head_dim * 2;
            q[t * q_dim + hh * head_dim..t * q_dim + (hh + 1) * head_dim]
                .copy_from_slice(&qfull[src..src + head_dim]);
            gate[t * q_dim + hh * head_dim..t * q_dim + (hh + 1) * head_dim]
                .copy_from_slice(&qfull[src + head_dim..src + 2 * head_dim]);
        }
    }
    let mut k = vec![0.0f32; m * kv_dim];
    let mut v = vec![0.0f32; m * kv_dim];
    exec.qmm(
        qw,
        input,
        &format!("{prefix}.self_attn.k_proj.weight"),
        &mut k,
        m,
        kv_dim,
        h,
    );
    exec.qmm(
        qw,
        input,
        &format!("{prefix}.self_attn.v_proj.weight"),
        &mut v,
        m,
        kv_dim,
        h,
    );

    if td_num3(layer) {
        td_dump("qfull-3", &qfull);
    }
    // -- per-head QK-norm ---------------------------------------------------
    let qnw = qw
        .get_f32(&format!("{prefix}.self_attn.q_norm.weight"))
        .unwrap();
    let knw = qw
        .get_f32(&format!("{prefix}.self_attn.k_norm.weight"))
        .unwrap();
    apply_head_rmsnorm(&mut q, qnw, m, n_heads, head_dim, eps);
    apply_head_rmsnorm(&mut k, knw, m, n_kv_heads, head_dim, eps);

    // -- partial IMROPE over the first rope_dim channels --------------------
    imrope_text(
        &mut q,
        m,
        n_heads,
        head_dim,
        rope_dim,
        &q4.rope_sections,
        positions,
        cfg.rope_theta,
        cfg.rope_attn_factor,
    );
    imrope_text(
        &mut k,
        m,
        n_kv_heads,
        head_dim,
        rope_dim,
        &q4.rope_sections,
        positions,
        cfg.rope_theta,
        cfg.rope_attn_factor,
    );

    // -- indexer: raw keys (no norm, no rope) + normed/roped queries --------
    let mut k_raw = vec![0.0f32; m * idx_dim];
    exec.qmm(
        qw,
        input,
        &format!("{prefix}.self_attn.indexer_k_proj.weight"),
        &mut k_raw,
        m,
        idx_dim,
        h,
    );
    let mut q_idx = vec![0.0f32; m * n_idx_h * idx_dim];
    exec.qmm(
        qw,
        input,
        &format!("{prefix}.self_attn.indexer_q_proj.weight"),
        &mut q_idx,
        m,
        n_idx_h * idx_dim,
        h,
    );
    let iqnw = qw
        .get_f32(&format!("{prefix}.self_attn.indexer_q_norm.weight"))
        .unwrap();
    apply_head_rmsnorm(&mut q_idx, iqnw, m, n_idx_h, idx_dim, eps);
    if td_num3(layer) {
        td_dump("indexer_q-3", &q_idx);
        td_dump("indexer_k_raw-3", &k_raw);
    }
    imrope_text(
        &mut q_idx,
        m,
        n_idx_h,
        idx_dim,
        idx_rope_dim,
        &q4.rope_sections,
        positions,
        cfg.rope_theta,
        cfg.rope_attn_factor,
    );

    // store raw keys at their cells
    {
        let raw = &mut q4state.idx_raw[attn_idx];
        if raw.len() < (p0 + m) * idx_dim {
            raw.resize((p0 + m) * idx_dim, 0.0);
        }
        for t in 0..m {
            raw[(p0 + t) * idx_dim..(p0 + t + 1) * idx_dim]
                .copy_from_slice(&k_raw[t * idx_dim..(t + 1) * idx_dim]);
        }

        // pooled keys for pools COMPLETED by this batch: mean of the raw
        // member keys, RMSNorm, rope at the FIRST member's position
        let iknw = qw
            .get_f32(&format!("{prefix}.self_attn.indexer_k_norm.weight"))
            .unwrap();
        let n_complete = (p0 + m) / kpool;
        let prev = (q4state.idx_pooled[attn_idx].len() / idx_dim).min(n_complete);
        let _ = qsa_pool_rows(
            q4state,
            attn_idx,
            prev,
            n_complete,
            kpool,
            idx_dim,
            iknw,
            eps,
            idx_rope_dim,
            &q4.rope_sections,
            cfg.rope_theta,
            cfg.rope_attn_factor,
        );
    }

    // -- KV append + selection + attention ----------------------------------
    let cl = cfg.cache_layer_map()[layer].expect("qwen4: attention layer cache slot");
    session.cache.append_kv(cl, &k, &v, m);
    let kv_len = session.cache.seq_len + m;

    // -- device attention arm (stage 4, round 2): the per-token chain on
    // the device (pool scores -> exact top-k -> split gather attention
    // -> sigmoid gate), the session pools delta-uploaded from this
    // host-authoritative state. Per-layer fallback is safe (the arm
    // writes mirrors only). TEMPURA_NO_Q4_QSA_PREFILL=1 bisects.
    #[cfg(feature = "cutile")]
    if let Some(attn) = exec.gpu.and_then(|g| {
        g.q4_qsa_prefill_gpu(
            session, q4state, layer, attn_idx, &q, &q_idx, &qfull, m, p0, has_q_gate,
        )
    }) {
        debug_assert_eq!(attn.len(), m * q_dim);
        exec.qmm(
            qw,
            &attn,
            &format!("{prefix}.self_attn.o_proj.weight"),
            out,
            m,
            h,
            q_dim,
        );
        if td_num3(layer) {
            td_dump("attn_output-3", out);
        }
        return;
    }

    let tkvh = std::time::Instant::now();
    let k_cache = session.cache.k_data(cl, kv_len).into_owned();
    let v_cache = session.cache.v_data(cl, kv_len).into_owned();
    if q4prof::enabled() {
        q4prof::add(q4prof::QSA_KVHOST, tkvh);
    }
    let scale = 1.0 / (head_dim as f32).sqrt();
    let inv_sqrt_idx = 1.0 / (idx_dim as f32).sqrt();
    let mut attn_out = vec![0.0f32; m * q_dim];
    let pooled = &q4state.idx_pooled[attn_idx];
    let rep = n_heads / n_kv_heads;

    let tattn = std::time::Instant::now();
    for t in 0..m {
        let rank = p0 + t; // this query's cell rank
        let n_visible = (rank + 1) / kpool; // complete pools visible
        let mut scores = vec![f32::NEG_INFINITY; n_visible];
        for j in 0..n_visible {
            let poff = j * idx_dim;
            let mut s = 0.0f32;
            for hh in 0..n_idx_h {
                let qoff = t * n_idx_h * idx_dim + hh * idx_dim;
                let mut dot = 0.0f32;
                for i in 0..idx_dim {
                    dot += q_idx[qoff + i] * pooled[poff + i];
                }
                if dot > 0.0 {
                    s += dot;
                }
            }
            scores[j] = s * inv_sqrt_idx;
        }
        let cells = qsa_select_cells(&scores, n_visible, kpool, top_pools, rank);

        for hh in 0..n_heads {
            let kh = hh / rep;
            let qoff = t * q_dim + hh * head_dim;
            let mut cell_scores = vec![0.0f32; cells.len()];
            let mut max_s = f32::NEG_INFINITY;
            for (ci, &c) in cells.iter().enumerate() {
                let mut dot = 0.0f32;
                let koff = c * kv_dim + kh * head_dim;
                for i in 0..head_dim {
                    dot += q[qoff + i] * k_cache[koff + i];
                }
                let sc = dot * scale;
                cell_scores[ci] = sc;
                if sc > max_s {
                    max_s = sc;
                }
            }
            let mut denom = 0.0f32;
            for cs in cell_scores.iter_mut() {
                *cs = (*cs - max_s).exp();
                denom += *cs;
            }
            let ooff = t * q_dim + hh * head_dim;
            for i in 0..head_dim {
                attn_out[ooff + i] = 0.0;
            }
            for (ci, &c) in cells.iter().enumerate() {
                let p = cell_scores[ci] / denom;
                let voff = c * kv_dim + kh * head_dim;
                for i in 0..head_dim {
                    attn_out[ooff + i] += p * v_cache[voff + i];
                }
            }
        }
    }
    if q4prof::enabled() {
        q4prof::add(q4prof::QSA_ATTN, tattn);
    }

    if td_num3(layer) {
        td_dump("attn_pregate-3", &attn_out);
    }
    // sigmoid gate per head + o_proj
    if has_q_gate {
        for t in 0..m {
            for hh in 0..n_heads {
                for d in 0..head_dim {
                    let g = gate[t * q_dim + hh * head_dim + d];
                    attn_out[t * q_dim + hh * head_dim + d] *= sigmoid(g);
                }
            }
        }
    }
    exec.qmm(
        qw,
        &attn_out,
        &format!("{prefix}.self_attn.o_proj.weight"),
        out,
        m,
        h,
        q_dim,
    );
    if td_num3(layer) {
        td_dump("attn_output-3", out);
    }
}

/// ROUND 30 — the COMPOSED TP+EP attention sublayer. Differences vs
/// [`qsa_sublayer`] (each one mono-exact by construction, documented at
/// the site):
/// - q|gate / k / v projections read the rank's WINDOW-SLICED tensors
///   (column channels: output elements are independent dots over `h`,
///   so slicing the output channel range preserves every element's
///   arithmetic — the round-23 column-parallel argument). Pad channels
///   in the window are all-zero ggml blocks (round 28) — dequantized
///   exact zeros, so pad q/k/v rows are zeros and the pad heads' softmax
///   is finite (uniform over the pad kv's zero rows);
/// - the attention loop runs over the LOCAL head window (per-head
///   compute is head-independent: identical dot/softmax sequences per
///   head; the local GQA map `kh_loc = hh / group` equals the global
///   map restricted to the window — the round-28 group-preserving
///   construction);
/// - the indexer (raw keys, pooled keys, selection) stays REPLICATED:
///   its tensors are replicated in every shard and its input is the
///   identical mixed hidden state, so pools/cells agree on all ranks
///   with NO synchronization (this is the composed round's core
///   invariant: every replicated sublayer feeds from identical bytes);
/// - `attn_out` (the local window's per-head slots) rides the COPY
///   GATHER ([`EpExchange::gather`]) — envelope segments assemble in
///   rank order, which IS the global channel order for uniform
///   windows. The assembled REAL prefix is mono's full `attn_out`;
/// - o_proj is REPLICATED and runs on the assembled full-width input:
///   mono's exact GEMM over identical bytes. (Megatron row-parallel
///   o_proj + a ring allreduce would sum per-window PARTIALS — a
///   different f32 association than mono's k-ascending contraction,
///   NOT bit-exact vs mono; the composed v1 chooses mono-exactness.
///   The allreduce variant is the recorded follow-up with an
///   order-faithful reference of its own.)
///
/// `dims` is the stamped per-rank window; `ep` is the gather handle.
#[allow(clippy::too_many_arguments)]
pub(crate) fn qsa_sublayer_tp(
    exec: &Q4Exec,
    qw: &QuantizedWeights,
    cfg: &ModelConfig,
    q4: &Qwen4Extras,
    layer: usize,
    attn_idx: usize,
    input: &[f32],
    m: usize,
    positions: &[u32],
    session: &mut InferenceSession,
    q4state: &mut Qwen4State,
    dims: &TpDims,
    ep: &mut dyn EpExchange,
    out: &mut [f32],
) {
    debug_assert!(
        cfg.num_attention_heads == dims.heads_loc && cfg.num_kv_heads == dims.kv_heads_loc,
        "qsa_sublayer_tp: the session config must be the LOCAL one (local_config equivalent)"
    );
    let h = cfg.hidden_size;
    // local window geometry
    let heads_env = dims.heads_loc;
    let kv_env = dims.kv_heads_loc;
    let head_dim = dims.head_dim;
    let q_env = heads_env * head_dim;
    let kv_env_dim = kv_env * head_dim;
    let group = heads_env / kv_env; // == the global GQA ratio (round 28)
    let prefix = format!("model.layers.{layer}");
    let idx_dim = q4.indexer_head_dim;
    let n_idx_h = q4.indexer_n_heads;
    let kpool = q4.kpool;
    let top_pools = q4.indexer_top_k / kpool;
    let p0 = positions[0] as usize;
    let rope_dim = cfg.rope_dim.unwrap_or(head_dim);
    let idx_rope_dim = rope_dim.min(idx_dim);
    let eps = cfg.layer_norm_eps;

    // -- fused [q | gate] + k/v over the LOCAL channel window ---------
    let q_name = format!("{prefix}.self_attn.q_proj.weight");
    let q_cols = qw
        .typed_out_cols(&q_name, h)
        .or_else(|| qw.get_f32(&q_name).map(|w| w.len() / h))
        .unwrap_or(2 * q_env);
    let has_q_gate = q_cols > q_env;
    let mut qfull = vec![0.0f32; m * q_cols];
    exec.qmm(qw, input, &q_name, &mut qfull, m, q_cols, h);
    let mut q = vec![0.0f32; m * q_env];
    let mut gate = vec![0.0f32; m * q_env];
    for t in 0..m {
        for hh in 0..heads_env {
            let src = t * q_cols + hh * head_dim * 2;
            q[t * q_env + hh * head_dim..t * q_env + (hh + 1) * head_dim]
                .copy_from_slice(&qfull[src..src + head_dim]);
            gate[t * q_env + hh * head_dim..t * q_env + (hh + 1) * head_dim]
                .copy_from_slice(&qfull[src + head_dim..src + 2 * head_dim]);
        }
    }
    let mut k = vec![0.0f32; m * kv_env_dim];
    let mut v = vec![0.0f32; m * kv_env_dim];
    exec.qmm(
        qw,
        input,
        &format!("{prefix}.self_attn.k_proj.weight"),
        &mut k,
        m,
        kv_env_dim,
        h,
    );
    exec.qmm(
        qw,
        input,
        &format!("{prefix}.self_attn.v_proj.weight"),
        &mut v,
        m,
        kv_env_dim,
        h,
    );
    if td_num3(layer) {
        td_dump(&format!("tp_qfull-3 r{}", dims.rank), &qfull);
        td_dump(&format!("tp_q-3 r{}", dims.rank), &q);
        td_dump(&format!("tp_k-3 r{}", dims.rank), &k);
    }

    // -- per-head QK-norm + partial IMROPE (identical per head) --------
    let qnw = qw
        .get_f32(&format!("{prefix}.self_attn.q_norm.weight"))
        .unwrap();
    let knw = qw
        .get_f32(&format!("{prefix}.self_attn.k_norm.weight"))
        .unwrap();
    apply_head_rmsnorm(&mut q, qnw, m, heads_env, head_dim, eps);
    apply_head_rmsnorm(&mut k, knw, m, kv_env, head_dim, eps);
    imrope_text(
        &mut q,
        m,
        heads_env,
        head_dim,
        rope_dim,
        &q4.rope_sections,
        positions,
        cfg.rope_theta,
        cfg.rope_attn_factor,
    );
    imrope_text(
        &mut k,
        m,
        kv_env,
        head_dim,
        rope_dim,
        &q4.rope_sections,
        positions,
        cfg.rope_theta,
        cfg.rope_attn_factor,
    );

    // -- indexer: REPLICATED (its tensors are in every shard; the
    //    identical input makes the pools identical on all ranks) ------
    let mut k_raw = vec![0.0f32; m * idx_dim];
    exec.qmm(
        qw,
        input,
        &format!("{prefix}.self_attn.indexer_k_proj.weight"),
        &mut k_raw,
        m,
        idx_dim,
        h,
    );
    let mut q_idx = vec![0.0f32; m * n_idx_h * idx_dim];
    exec.qmm(
        qw,
        input,
        &format!("{prefix}.self_attn.indexer_q_proj.weight"),
        &mut q_idx,
        m,
        n_idx_h * idx_dim,
        h,
    );
    let iqnw = qw
        .get_f32(&format!("{prefix}.self_attn.indexer_q_norm.weight"))
        .unwrap();
    apply_head_rmsnorm(&mut q_idx, iqnw, m, n_idx_h, idx_dim, eps);
    imrope_text(
        &mut q_idx,
        m,
        n_idx_h,
        idx_dim,
        idx_rope_dim,
        &q4.rope_sections,
        positions,
        cfg.rope_theta,
        cfg.rope_attn_factor,
    );
    {
        let raw = &mut q4state.idx_raw[attn_idx];
        if raw.len() < (p0 + m) * idx_dim {
            raw.resize((p0 + m) * idx_dim, 0.0);
        }
        for t in 0..m {
            raw[(p0 + t) * idx_dim..(p0 + t + 1) * idx_dim]
                .copy_from_slice(&k_raw[t * idx_dim..(t + 1) * idx_dim]);
        }
        let iknw = qw
            .get_f32(&format!("{prefix}.self_attn.indexer_k_norm.weight"))
            .unwrap();
        let n_complete = (p0 + m) / kpool;
        let prev = (q4state.idx_pooled[attn_idx].len() / idx_dim).min(n_complete);
        let _ = qsa_pool_rows(
            q4state,
            attn_idx,
            prev,
            n_complete,
            kpool,
            idx_dim,
            iknw,
            eps,
            idx_rope_dim,
            &q4.rope_sections,
            cfg.rope_theta,
            cfg.rope_attn_factor,
        );
    }

    // -- KV append (the LOCAL window; the session cache is local) ------
    let cl = cfg.cache_layer_map()[layer].expect("qwen4: attention layer cache slot");
    session.cache.append_kv(cl, &k, &v, m);
    let kv_len = session.cache.seq_len + m;
    let k_cache = session.cache.k_data(cl, kv_len).into_owned();
    let v_cache = session.cache.v_data(cl, kv_len).into_owned();
    let scale = 1.0 / (head_dim as f32).sqrt();
    let inv_sqrt_idx = 1.0 / (idx_dim as f32).sqrt();
    let mut attn_out = vec![0.0f32; m * q_env];
    let pooled = &q4state.idx_pooled[attn_idx];

    // -- per-head attention over the SELECTED cells (identical cells on
    //    every rank: the replicated selection) -------------------------
    for t in 0..m {
        let rank = p0 + t;
        let n_visible = (rank + 1) / kpool;
        let mut scores = vec![f32::NEG_INFINITY; n_visible];
        for j in 0..n_visible {
            let poff = j * idx_dim;
            let mut s = 0.0f32;
            for hh in 0..n_idx_h {
                let qoff = t * n_idx_h * idx_dim + hh * idx_dim;
                let mut dot = 0.0f32;
                for i in 0..idx_dim {
                    dot += q_idx[qoff + i] * pooled[poff + i];
                }
                if dot > 0.0 {
                    s += dot;
                }
            }
            scores[j] = s * inv_sqrt_idx;
        }
        let cells = qsa_select_cells(&scores, n_visible, kpool, top_pools, rank);
        for hh in 0..heads_env {
            let kh = hh / group; // local slot == global map restricted
            let qoff = t * q_env + hh * head_dim;
            let mut cell_scores = vec![0.0f32; cells.len()];
            let mut max_s = f32::NEG_INFINITY;
            for (ci, &c) in cells.iter().enumerate() {
                let mut dot = 0.0f32;
                let koff = c * kv_env_dim + kh * head_dim;
                for i in 0..head_dim {
                    dot += q[qoff + i] * k_cache[koff + i];
                }
                let sc = dot * scale;
                cell_scores[ci] = sc;
                if sc > max_s {
                    max_s = sc;
                }
            }
            let mut denom = 0.0f32;
            for cs in cell_scores.iter_mut() {
                *cs = (*cs - max_s).exp();
                denom += *cs;
            }
            let ooff = t * q_env + hh * head_dim;
            for i in 0..head_dim {
                attn_out[ooff + i] = 0.0;
            }
            for (ci, &c) in cells.iter().enumerate() {
                let p = cell_scores[ci] / denom;
                let voff = c * kv_env_dim + kh * head_dim;
                for i in 0..head_dim {
                    attn_out[ooff + i] += p * v_cache[voff + i];
                }
            }
        }
    }
    if td_num3(layer) {
        td_dump(&format!("tp_attn_local-3 r{}", dims.rank), &attn_out);
    }

    // sigmoid gate per head + the COPY GATHER + replicated o_proj
    if has_q_gate {
        for t in 0..m {
            for hh in 0..heads_env {
                for d in 0..head_dim {
                    let g = gate[t * q_env + hh * head_dim + d];
                    attn_out[t * q_env + hh * head_dim + d] *= sigmoid(g);
                }
            }
        }
    }
    let world = dims.world as usize;
    let mut envelope = vec![0.0f32; world * m * q_env];
    ep.gather(&attn_out, &mut envelope)
        .unwrap_or_else(|e| panic!("ep gather (attn L{layer}): {e}"));
    // assemble the REAL full-width attn_out in global channel order:
    // uniform windows are rank-ordered and each rank contributes its
    // real prefix (heads_real * head_dim channels) — pads never read.
    let q_global = dims.n_heads * head_dim;
    let mut full = vec![0.0f32; m * q_global];
    for r in 0..world {
        // the rank's real channel extent (round 28's prefix rule; the
        // empty window saturates to 0 — its segment is never read)
        let real_ch = q_env.min(q_global.saturating_sub(r * q_env));
        for t in 0..m {
            let src = r * m * q_env + t * q_env;
            let dst = t * q_global + r * q_env;
            full[dst..dst + real_ch].copy_from_slice(&envelope[src..src + real_ch]);
        }
    }
    exec.qmm(
        qw,
        &full,
        &format!("{prefix}.self_attn.o_proj.weight"),
        out,
        m,
        h,
        q_global,
    );
    if td_num3(layer) {
        td_dump(&format!("tp_attn_full-3 r{}", dims.rank), &full);
    }
}

/// MoE FFN with sigmoid-gated shared expert (build_layer_ffn: softmax
/// gating, norm weights, llama.cpp clamps the weight sum to F16_MIN).
///
/// EP round 29: `ep` Some ⇒ the EXPERT-PARALLEL sublayer execution —
/// replicated routing, home dispatch, per-rank block compute, ordered
/// combine (bit-exact vs this function; see [`moe_ffn_ep`]); the local
/// per-expert loop + shared-expert blocks below are SKIPPED.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_ffn(
    exec: &Q4Exec,
    qw: &QuantizedWeights,
    cfg: &ModelConfig,
    layer: usize,
    input: &[f32],
    m: usize,
    out: &mut [f32],
    ep: Option<&mut (dyn crate::ep::EpExchange + '_)>,
) {
    let h = cfg.hidden_size;
    let prefix = format!("model.layers.{layer}");
    let n_experts = cfg.n_experts;
    let n_used = cfg.n_experts_used.max(1);

    for v in out.iter_mut() {
        *v = 0.0;
    }

    let e_inter = qw
        .typed_out_cols(&format!("{prefix}.mlp.experts.0.gate_proj.weight"), h)
        .or_else(|| {
            qw.get_f32(&format!("{prefix}.mlp.experts.0.gate_proj.weight"))
                .map(|w| w.len() / h)
        })
        .or_else(|| {
            cfg.deepseek_moe
                .as_ref()
                .map(|d| d.expert_intermediate_size)
        });

    if n_experts == 0 || e_inter.is_none() {
        // dense FFN (dense Qwen4 variants)
        let e_inter = e_inter.unwrap_or(cfg.intermediate_size);
        let mut gate = vec![0.0f32; m * e_inter];
        let mut up = vec![0.0f32; m * e_inter];
        let mut mid = vec![0.0f32; m * e_inter];
        exec.qmm(
            qw,
            input,
            &format!("{prefix}.mlp.gate_proj.weight"),
            &mut gate,
            m,
            e_inter,
            h,
        );
        exec.qmm(
            qw,
            input,
            &format!("{prefix}.mlp.up_proj.weight"),
            &mut up,
            m,
            e_inter,
            h,
        );
        for i in 0..mid.len() {
            mid[i] = silu(gate[i]) * up[i];
        }
        exec.qmm(
            qw,
            &mid,
            &format!("{prefix}.mlp.down_proj.weight"),
            out,
            m,
            h,
            e_inter,
        );
        return;
    }
    let e_inter = e_inter.unwrap();

    // EP round 29: the expert-parallel execution path.
    if let Some(ep) = ep {
        moe_ffn_ep(exec, qw, cfg, layer, input, m, out, e_inter, ep);
        return;
    }

    // Grouped GPU arms (stage-2 rounds 2+3): ONE bridge-crossing set
    // per layer instead of 3 x n_used individually-bridged expert GEMMs.
    // m == 1 (decode): router GEMM on device, device-side top-k routing,
    // ONE grouped GEMV per projection, on-device SiLU, host combine in
    // the per-expert arm's accumulation order. m > 1 (prefill): the
    // router stays on the bridge (identical routing decisions to the
    // per-expert arm), host routing, expert-major gather + grouped GEMVs
    // + the token-major combine kernel. TEMPURA_NO_Q4_MOE_GROUPED=1
    // bisects both to the per-expert loop below. The sigmoid-gated
    // shared expert stays on the common path.
    // both mutated only under cfg(feature = "cutile")
    #[allow(unused_mut)]
    let mut grouped = false;
    #[allow(unused_mut)]
    let mut shared_done = false;
    // the shared expert's width (needed by the full device arm)
    let sh_gate_name = format!("{prefix}.mlp.gate_inp_shexp.weight");
    let has_shared = qw.get_f32(&sh_gate_name).is_some() || qw.get_typed(&sh_gate_name).is_some();
    // read only under cfg(feature = "cutile")
    #[allow(unused_variables)]
    let s_inter_opt = if has_shared {
        Some(
            qw.typed_out_cols(&format!("{prefix}.mlp.shared_experts.up_proj.weight"), h)
                .or_else(|| {
                    qw.get_f32(&format!("{prefix}.mlp.shared_experts.up_proj.weight"))
                        .map(|w| w.len() / h)
                })
                .unwrap_or(e_inter),
        )
    } else {
        None
    };
    #[cfg(feature = "cutile")]
    if let Some(g) = exec.gpu {
        let w_scale = cfg
            .deepseek_moe
            .as_ref()
            .and_then(|d| d.routed_scaling_factor)
            .unwrap_or(1.0);
        if m == 1 {
            if let Some(routed) =
                g.qwen4_moe_grouped(input, layer, h, n_experts, n_used, e_inter, w_scale)
            {
                debug_assert_eq!(routed.len(), h);
                for (o, v) in out[..h].iter_mut().zip(&routed) {
                    *o += v;
                }
                grouped = true;
            }
        } else {
            // the router GEMM through the SAME bridge call the per-expert
            // arm takes -- identical logits, identical routing decisions
            let mut router = vec![0.0f32; m * n_experts];
            exec.qmm(
                qw,
                input,
                &format!("{prefix}.mlp.gate.weight"),
                &mut router,
                m,
                n_experts,
                h,
            );
            // the FULL device arm first (stage 4, round 4 -- item (d)):
            // routed + shared expert + combine all on device, the input
            // crossing once. Falls back to the grouped-bridge arm (the
            // shared-expert block below still runs for THAT arm).
            let calls_before = g.q4_moe_prefill_calls();
            let res = g
                .q4_moe_prefill_full_gpu(
                    input,
                    &router,
                    m,
                    layer,
                    h,
                    n_experts,
                    n_used,
                    e_inter,
                    w_scale,
                    s_inter_opt,
                )
                .or_else(|| {
                    g.qwen4_moe_grouped_prefill(
                        input, &router, m, layer, h, n_experts, n_used, e_inter, w_scale,
                    )
                });
            if let Some(routed) = res {
                debug_assert_eq!(routed.len(), m * h);
                for (o, v) in out.iter_mut().zip(routed.iter()) {
                    *o += v;
                }
                grouped = true;
                shared_done = g.q4_moe_prefill_calls() > calls_before;
            }
        }
    }

    // router: softmax over all experts, top-k, renormalize
    if !grouped {
        let mut router = vec![0.0f32; m * n_experts];
        exec.qmm(
            qw,
            input,
            &format!("{prefix}.mlp.gate.weight"),
            &mut router,
            m,
            n_experts,
            h,
        );
        if td_num(layer) {
            td_dump("ffn_moe_logits-0", &router);
            let mut mx = f32::NEG_INFINITY;
            for v in &router {
                mx = mx.max(*v);
            }
            let pr: Vec<f32> = router.iter().map(|l| (l - mx).exp()).collect();
            let d: f32 = pr.iter().sum();
            let pr: Vec<f32> = pr.iter().map(|p| p / d).collect();
            td_dump("ffn_moe_probs-0", &pr);
        }

        // group tokens per expert; per token the experts stay in
        // descending-prob order (argsort_top_k)
        let mut sel: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_experts];
        for t in 0..m {
            let logits = &router[t * n_experts..(t + 1) * n_experts];
            let mut probs = vec![0.0f32; n_experts];
            let mut max_l = f32::NEG_INFINITY;
            for l in logits {
                max_l = max_l.max(*l);
            }
            let mut denom = 0.0f32;
            for (p, l) in probs.iter_mut().zip(logits) {
                *p = (l - max_l).exp();
                denom += *p;
            }
            for p in probs.iter_mut() {
                *p /= denom;
            }
            let mut order: Vec<usize> = (0..n_experts).collect();
            order.sort_by(|a, b| {
                probs[*b]
                    .partial_cmp(&probs[*a])
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.cmp(b))
            });
            order.truncate(n_used);
            if td_num(layer) {
                eprintln!("[TQ] moe_topk-0 experts={order:?}");
                let ws: Vec<f32> = order.iter().map(|&e| probs[e]).collect();
                td_dump("ffn_moe_weights-0", &ws);
            }
            let mut wsum = 0.0f32;
            for &e in &order {
                wsum += probs[e];
            }
            // llama.cpp llama-graph.cpp:2672 clamps at 6.103515625e-5 (2^-14) verbatim
            #[allow(clippy::excessive_precision)]
            {
                wsum = wsum.max(6.103515625e-5);
            }
            // routed_scaling_factor (llama.cpp w_scale; absent/1.0 = skip)
            let w_scale = cfg
                .deepseek_moe
                .as_ref()
                .and_then(|d| d.routed_scaling_factor)
                .unwrap_or(1.0);
            for e in order {
                sel[e].push((t, probs[e] / wsum * w_scale));
            }
        }

        // per-expert batched FFN (expert-major accumulation; llama.cpp sums
        // per token in expert order -- float sum-order class difference only)
        let td_e = sel.iter().position(|s| !s.is_empty()).unwrap_or(0);
        for e in 0..n_experts {
            if sel[e].is_empty() {
                continue;
            }
            let toks: Vec<usize> = sel[e].iter().map(|(t, _)| *t).collect();
            let mut xin = vec![0.0f32; toks.len() * h];
            for (i, &t) in toks.iter().enumerate() {
                xin[i * h..(i + 1) * h].copy_from_slice(&input[t * h..(t + 1) * h]);
            }
            let mut gate = vec![0.0f32; toks.len() * e_inter];
            let mut up = vec![0.0f32; toks.len() * e_inter];
            let mut mid = vec![0.0f32; toks.len() * e_inter];
            let mut eout = vec![0.0f32; toks.len() * h];
            let td_this = td_num(layer) && e == td_e;
            exec.qmm(
                qw,
                &xin,
                &format!("{prefix}.mlp.experts.{e}.gate_proj.weight"),
                &mut gate,
                toks.len(),
                e_inter,
                h,
            );
            exec.qmm(
                qw,
                &xin,
                &format!("{prefix}.mlp.experts.{e}.up_proj.weight"),
                &mut up,
                toks.len(),
                e_inter,
                h,
            );
            if td_this {
                td_dump("moe_e164_gate", &gate);
                td_dump("moe_e164_up", &up);
            }
            for i in 0..mid.len() {
                mid[i] = silu(gate[i]) * up[i];
            }
            if td_this {
                td_dump("moe_e164_swiglu", &mid);
            }
            exec.qmm(
                qw,
                &mid,
                &format!("{prefix}.mlp.experts.{e}.down_proj.weight"),
                &mut eout,
                toks.len(),
                h,
                e_inter,
            );
            if td_this {
                td_dump("moe_e164_down", &eout);
            }
            for (i, &(t, w)) in sel[e].iter().enumerate() {
                for j in 0..h {
                    out[t * h + j] += w * eout[i * h + j];
                }
            }
            if td_num(layer) {
                let n2: f64 = eout
                    .iter()
                    .map(|v| (*v as f64) * (*v as f64))
                    .sum::<f64>()
                    .sqrt();
                eprintln!("[TQ] moe_e{e}_unweighted_norm={n2:.6} w={}", sel[e][0].1);
            }
        }
    } // !grouped

    // shared expert with its own sigmoid gate
    let sh_gate_name = format!("{prefix}.mlp.gate_inp_shexp.weight");
    if !shared_done
        && (qw.get_f32(&sh_gate_name).is_some() || qw.get_typed(&sh_gate_name).is_some())
    {
        let s_inter = qw
            .typed_out_cols(&format!("{prefix}.mlp.shared_experts.up_proj.weight"), h)
            .or_else(|| {
                qw.get_f32(&format!("{prefix}.mlp.shared_experts.up_proj.weight"))
                    .map(|w| w.len() / h)
            })
            .unwrap_or(e_inter);
        let mut s_gate = vec![0.0f32; m * s_inter];
        let mut s_up = vec![0.0f32; m * s_inter];
        let mut s_mid = vec![0.0f32; m * s_inter];
        let mut s_out = vec![0.0f32; m * h];
        let mut shared_gate = vec![0.0f32; m];
        exec.qmm(
            qw,
            input,
            &format!("{prefix}.mlp.shared_experts.gate_proj.weight"),
            &mut s_gate,
            m,
            s_inter,
            h,
        );
        exec.qmm(
            qw,
            input,
            &format!("{prefix}.mlp.shared_experts.up_proj.weight"),
            &mut s_up,
            m,
            s_inter,
            h,
        );
        for i in 0..s_mid.len() {
            s_mid[i] = silu(s_gate[i]) * s_up[i];
        }
        exec.qmm(
            qw,
            &s_mid,
            &format!("{prefix}.mlp.shared_experts.down_proj.weight"),
            &mut s_out,
            m,
            h,
            s_inter,
        );
        exec.qmm(qw, input, &sh_gate_name, &mut shared_gate, m, 1, h);
        for t in 0..m {
            let g = sigmoid(shared_gate[t]);
            for j in 0..h {
                out[t * h + j] += s_out[t * h + j] * g;
            }
        }
    }
}

/// The shared expert never separates from the routed sum's tail (mono
/// adds shared AFTER the routed accumulation — the EP combine preserves
/// that, so the shared add below is the common tail of both paths).

/// EP round 29 — the expert-parallel MoE sublayer (CPU forward, v1):
/// replicated routing (identical math to the `!grouped` arm — every rank
/// derives the SAME sel table from the same router bytes), home-rank
/// dispatch of token rows to their experts' owners, per-rank compute over
/// the rank-local expert BLOCK (block placement ⇒ ascending expert ids),
/// and the ordered combine — one f32 add per (token, expert) in mono's
/// exact sequence, so the routed sum is BIT-EXACT vs [`moe_ffn`]. The
/// sigmoid-gated shared expert is replicated on every rank and adds
/// last, as in mono. Attention/TP composition is the recorded follow-up.
#[allow(clippy::too_many_arguments)]
fn moe_ffn_ep(
    exec: &Q4Exec,
    qw: &QuantizedWeights,
    cfg: &ModelConfig,
    layer: usize,
    input: &[f32],
    m: usize,
    out: &mut [f32],
    e_inter: usize,
    ep: &mut (dyn crate::ep::EpExchange + '_),
) {
    // ROUND 33: the GPU exec is legal here — the per-expert gate/up/down
    // GEMMs bridge through `qwen4_gpu_qmm` (the m=1 GEMV /
    // m>1 per-expert-bridge class the mono reference bisects to; see
    // forward_qwen4_ep_tp_on_gpu's doc). Foreign-expert tensors are
    // absent from the shard either way — the block loop never queries
    // them.
    let h = cfg.hidden_size;
    let prefix = format!("model.layers.{layer}");
    let n_experts = cfg.n_experts;
    let n_used = cfg.n_experts_used.max(1);
    let (blo, bhi) = ep.block();

    // -- routing (the mono `!grouped` math, verbatim) ----------------------
    let mut router = vec![0.0f32; m * n_experts];
    exec.qmm(
        qw,
        input,
        &format!("{prefix}.mlp.gate.weight"),
        &mut router,
        m,
        n_experts,
        h,
    );
    let mut sel: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_experts];
    let mut selected: Vec<Vec<usize>> = vec![Vec::new(); m];
    for t in 0..m {
        let logits = &router[t * n_experts..(t + 1) * n_experts];
        let mut probs = vec![0.0f32; n_experts];
        let mut max_l = f32::NEG_INFINITY;
        for l in logits {
            max_l = max_l.max(*l);
        }
        let mut denom = 0.0;
        for (p, l) in probs.iter_mut().zip(logits) {
            *p = (l - max_l).exp();
            denom += *p;
        }
        for p in probs.iter_mut() {
            *p /= denom;
        }
        let mut order: Vec<usize> = (0..n_experts).collect();
        order.sort_by(|a, b| {
            probs[*b]
                .partial_cmp(&probs[*a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(b))
        });
        order.truncate(n_used);
        let mut wsum = 0.0;
        for &e in &order {
            wsum += probs[e];
        }
        // llama.cpp llama-graph.cpp:2672 clamps at 6.103515625e-5 (2^-14) verbatim
        #[allow(clippy::excessive_precision)]
        {
            wsum = wsum.max(6.103515625e-5);
        }
        let w_scale = cfg
            .deepseek_moe
            .as_ref()
            .and_then(|d| d.routed_scaling_factor)
            .unwrap_or(1.0);
        for e in order {
            sel[e].push((t, probs[e] / wsum * w_scale));
            selected[t].push(e);
        }
    }

    // -- dispatch: home rows to the owners --------------------------------
    let mut rows = vec![0.0f32; m * h];
    ep.dispatch(input, m, n_experts, &selected, &mut rows)
        .unwrap_or_else(|e| panic!("ep dispatch (layer {layer}): {e}"));

    // -- my block's contributions, ASCENDING e (the combine contract) -----
    let mut items: Vec<(usize, Vec<f32>)> = Vec::new();
    for e in blo..bhi {
        if sel[e].is_empty() {
            continue;
        }
        let toks: Vec<usize> = sel[e].iter().map(|(t, _)| *t).collect();
        let mut xin = vec![0.0f32; toks.len() * h];
        for (i, &t) in toks.iter().enumerate() {
            xin[i * h..(i + 1) * h].copy_from_slice(&rows[t * h..(t + 1) * h]);
        }
        let mut gate = vec![0.0f32; toks.len() * e_inter];
        let mut up = vec![0.0f32; toks.len() * e_inter];
        let mut mid = vec![0.0f32; toks.len() * e_inter];
        let mut eout = vec![0.0f32; toks.len() * h];
        exec.qmm(
            qw,
            &xin,
            &format!("{prefix}.mlp.experts.{e}.gate_proj.weight"),
            &mut gate,
            toks.len(),
            e_inter,
            h,
        );
        exec.qmm(
            qw,
            &xin,
            &format!("{prefix}.mlp.experts.{e}.up_proj.weight"),
            &mut up,
            toks.len(),
            e_inter,
            h,
        );
        for i in 0..mid.len() {
            mid[i] = silu(gate[i]) * up[i];
        }
        exec.qmm(
            qw,
            &mid,
            &format!("{prefix}.mlp.experts.{e}.down_proj.weight"),
            &mut eout,
            toks.len(),
            h,
            e_inter,
        );
        for (i, &(t, w)) in sel[e].iter().enumerate() {
            let row: Vec<f32> = eout[i * h..(i + 1) * h].iter().map(|v| w * *v).collect();
            items.push((t, row));
        }
    }

    // -- ordered combine: the routed sum, bit-exact vs mono ---------------
    ep.combine(m, &items, out)
        .unwrap_or_else(|e| panic!("ep combine (layer {layer}): {e}"));

    // -- shared expert (replicated; adds LAST — mono order) ---------------
    let sh_gate_name = format!("{prefix}.mlp.gate_inp_shexp.weight");
    if qw.get_f32(&sh_gate_name).is_some() || qw.get_typed(&sh_gate_name).is_some() {
        let s_inter = qw
            .typed_out_cols(&format!("{prefix}.mlp.shared_experts.up_proj.weight"), h)
            .or_else(|| {
                qw.get_f32(&format!("{prefix}.mlp.shared_experts.up_proj.weight"))
                    .map(|w| w.len() / h)
            })
            .unwrap_or(e_inter);
        let mut s_gate = vec![0.0f32; m * s_inter];
        let mut s_up = vec![0.0f32; m * s_inter];
        let mut s_mid = vec![0.0f32; m * s_inter];
        let mut s_out = vec![0.0f32; m * h];
        let mut shared_gate = vec![0.0f32; m];
        exec.qmm(
            qw,
            input,
            &format!("{prefix}.mlp.shared_experts.gate_proj.weight"),
            &mut s_gate,
            m,
            s_inter,
            h,
        );
        exec.qmm(
            qw,
            input,
            &format!("{prefix}.mlp.shared_experts.up_proj.weight"),
            &mut s_up,
            m,
            s_inter,
            h,
        );
        for i in 0..s_mid.len() {
            s_mid[i] = silu(s_gate[i]) * s_up[i];
        }
        exec.qmm(
            qw,
            &s_mid,
            &format!("{prefix}.mlp.shared_experts.down_proj.weight"),
            &mut s_out,
            m,
            h,
            s_inter,
        );
        exec.qmm(qw, input, &sh_gate_name, &mut shared_gate, m, 1, h);
        for t in 0..m {
            let g = sigmoid(shared_gate[t]);
            for j in 0..h {
                out[t * h + j] += s_out[t * h + j] * g;
            }
        }
    }
}

/// PLE n-gram module (build_ple): key/value projections, per-stream gate,
/// broadcast-gated value, group norm + dilated depthwise conv, residual
/// add over the hc streams.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_ple(
    exec: &Q4Exec,
    qw: &QuantizedWeights,
    cfg: &ModelConfig,
    q4: &Qwen4Extras,
    ple: &Qwen4Ple,
    layer: usize,
    emb: &[f32], // [m * n_heads * head_dim]
    res_hc: &mut [f32],
    m: usize,
    q4state: &mut Qwen4State,
) {
    let h = cfg.hidden_size;
    let hc = q4.hc;
    let hc_dim = h * hc;
    let eps = cfg.layer_norm_eps;
    let prefix = format!("model.layers.{layer}");
    let emb_dim = ple.n_heads * ple.head_dim; // == h

    // key [m, hc_dim], value [m, h]
    let mut key = vec![0.0f32; m * hc_dim];
    let mut value = vec![0.0f32; m * h];
    exec.qmm(
        qw,
        emb,
        &format!("{prefix}.ple.key.weight"),
        &mut key,
        m,
        hc_dim,
        emb_dim,
    );
    exec.qmm(
        qw,
        emb,
        &format!("{prefix}.ple.value.weight"),
        &mut value,
        m,
        h,
        emb_dim,
    );

    let grouped_norm = |x: &mut [f32], w: &[f32]| {
        for t in 0..m {
            for s in 0..hc {
                let off = t * hc_dim + s * h;
                rms_norm_row(&mut x[off..off + h], &w[s * h..(s + 1) * h], eps);
            }
        }
    };

    if std::env::var("TEMPURA_Q4_TD").is_ok() {
        td_dump("ple_value-1", &value);
        td_dump("ple_key_raw-1", &key);
    }
    let nkw = qw
        .get_f32(&format!("{prefix}.ple.norm_key.weight"))
        .unwrap();
    grouped_norm(&mut key, nkw);
    let mut query = vec![0.0f32; m * hc_dim];
    query.copy_from_slice(res_hc);
    if std::env::var("TEMPURA_Q4_TD").is_ok() {
        td_dump("ple_key_normed-1", &key);
    }
    let nqw = qw
        .get_f32(&format!("{prefix}.ple.norm_query.weight"))
        .unwrap();
    grouped_norm(&mut query, nqw);
    if std::env::var("TEMPURA_Q4_TD").is_ok() {
        td_dump("ple_query_normed-1", &query);
    }

    // gate = sigmoid(sgn(s) * sqrt(|s|)), s = <key, query> / sqrt(h);
    // gated = value broadcast over the streams, scaled by the gate
    let mut gated = vec![0.0f32; m * hc_dim];
    for t in 0..m {
        for s in 0..hc {
            let off = t * hc_dim + s * h;
            let mut dot = 0.0f32;
            for i in 0..h {
                dot += key[off + i] * query[off + i];
            }
            let sv = dot / (h as f32).sqrt();
            if std::env::var("TEMPURA_Q4_TD").is_ok() && t == 0 {
                eprintln!("[TQ] ple_s-1 stream{s}={sv:.6}");
            }
            let mag = sv.abs().max(1e-6).sqrt();
            let g = sigmoid(sv.signum() * mag);
            for i in 0..h {
                gated[off + i] = value[t * h + i] * g;
            }
        }
    }

    if std::env::var("TEMPURA_Q4_TD").is_ok() {
        td_dump("ple_gated_value-1", &gated);
    }
    // group norm + dilated causal depthwise conv over the hc_dim channels
    // (the RESIDUAL adds the RAW gated value; only the conv input is
    // normed -- llama.cpp build_ple keeps the two apart)
    let ncw = qw
        .get_f32(&format!("{prefix}.ple.norm_conv.weight"))
        .unwrap();
    let mut gated_normed = gated.clone();
    grouped_norm(&mut gated_normed, ncw);
    if std::env::var("TEMPURA_Q4_TD").is_ok() {
        td_dump("ple_norm_conv-1", &gated_normed);
    }

    // F32 in the official GGUFs, F16 in the unsloth quants
    let conv_w_owned: Vec<f32>;
    let conv_w: &[f32] = if let Some(w) = qw.get_f32(&format!("{prefix}.ple.conv1d.weight")) {
        w
    } else if let Some(bytes) = qw.get_f16(&format!("{prefix}.ple.conv1d.weight")) {
        conv_w_owned = (0..bytes.len() / 2)
            .map(|i| {
                crate::gguf_loader::f16_to_f32(u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]))
            })
            .collect();
        &conv_w_owned
    } else {
        panic!("qwen4: missing {prefix}.ple.conv1d.weight")
    };
    // GGUF [kern, 1, hc_dim] (converter squeezes the HF [hc_dim, 1, kern]):
    // element (k, c) at k + c*kern -> w[c * kern + k]
    let kern = ple.conv_kernel;
    let dil = ple.ngram_size;
    let hist = (kern - 1) * dil;
    debug_assert_eq!(conv_w.len(), hc_dim * kern);

    // history: [(hist) + m] rows of hc_dim
    let hist_len = q4state.ple_hist.len() / hc_dim;
    let mut padded = vec![0.0f32; (hist + m) * hc_dim];
    let copy_n = hist_len.min(hist);
    padded[..copy_n * hc_dim].copy_from_slice(&q4state.ple_hist[..copy_n * hc_dim]);
    padded[hist * hc_dim..].copy_from_slice(&gated_normed);

    let mut conv_out = vec![0.0f32; m * hc_dim];
    if std::env::var("TEMPURA_Q4_TD").is_ok() {
        eprintln!("[TQ] ple_conv_w[0..8]={:?}", &conv_w[..8]);
        eprintln!("[TQ] ple_gated_x[0..4]={:?}", &gated[..4]);
    }
    for c in 0..hc_dim {
        for t in 0..m {
            let mut s = 0.0;
            for k in 0..kern {
                // out[c,t] = sum_k w[k,c] * x[c, t - (K-1-k)*dil]
                let src_t = hist as isize + t as isize - ((kern - 1 - k) as isize * dil as isize);
                if src_t >= 0 {
                    s += padded[src_t as usize * hc_dim + c] * conv_w[c * kern + k];
                }
            }
            conv_out[t * hc_dim + c] = silu(s);
        }
    }
    if std::env::var("TEMPURA_Q4_TD").is_ok() {
        td_dump("ple_conv_out-1", &conv_out);
    }
    // keep the last hist rows as the new history
    q4state.ple_hist.clear();
    let keep_from = padded.len() - hist * hc_dim;
    q4state.ple_hist.extend_from_slice(&padded[keep_from..]);

    // res_hc += gated + conv_out
    for i in 0..m * hc_dim {
        res_hc[i] += gated[i] + conv_out[i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ple_cfg() -> Qwen4Ple {
        Qwen4Ple {
            layer: 2,
            ngram_size: 3,
            heads_per_ngram: 2,
            conv_kernel: 3,
            eos_token: 11,
            image_token: None,
            head_dim: 4,
            n_heads: 4,
            multipliers: vec![1_000_003, 1_000_033, 1_000_037],
            head_offsets: vec![0, 100, 200, 300],
            head_vocab_sizes: vec![100, 100, 200, 200],
        }
    }

    /// The hash must match llama.cpp's set_input: mixed = xor of
    /// ctx[j]*mult[j] (u64 wrapping), row = mixed % vocab + offset; heads
    /// 0..per_gram are the n=2 grams, the rest n=3.
    #[test]
    fn ple_row_indices_match_llama_cpp_hash() {
        let ple = ple_cfg();
        let ctx = vec![7, 5, 3];
        let rows = ple_row_indices(&ple, &ctx);
        assert_eq!(rows.len(), 4);
        let m2 = (7u64.wrapping_mul(1_000_003)) ^ (5u64.wrapping_mul(1_000_033));
        assert_eq!(rows[0] as u64, m2 % 100);
        assert_eq!(rows[1] as u64, m2 % 100 + 100);
        let m3 = m2 ^ (3u64.wrapping_mul(1_000_037));
        assert_eq!(rows[2] as u64, m3 % 200 + 200);
        assert_eq!(rows[3] as u64, m3 % 200 + 300);
    }

    /// EOS cut semantics: an EOS (or missing) predecessor resets everything
    /// at or before it; the token itself is never cut.
    #[test]
    fn ple_ctx_eos_cut() {
        let ple = ple_cfg();
        // tokens: [1, 2, 11(eos), 4]; token at pos 3: prev=11(eos) -> cut
        let tokens = vec![1u32, 2, 11, 4];
        let ctx = ple_ctx(&ple, &tokens, 3);
        assert_eq!(ctx[0], 4);
        assert_eq!(ctx[1], 11); // eos
        assert_eq!(ctx[2], 11); // cut propagates
                                // pos 1: prev exists, no eos in window
        let ctx = ple_ctx(&ple, &tokens, 1);
        assert_eq!(ctx[0], 2);
        assert_eq!(ctx[1], 1);
        assert_eq!(ctx[2], 11); // missing (before start) -> eos
                                // pos 2 (the eos itself): its own value is NOT cut
        let ctx = ple_ctx(&ple, &tokens, 2);
        assert_eq!(ctx[0], 11);
    }

    /// Selection: top pools by score + the incomplete tail; every selected
    /// cell is <= the query rank.
    #[test]
    fn qsa_selection_picks_top_pools_and_tail() {
        // 10 visible pools, budget 2, kpool 4, rank 41 (42 cells, n_tail=2)
        let scores: Vec<f32> = (0..10).map(|j| (j % 3) as f32).collect();
        let cells = qsa_select_cells(&scores, 10, 4, 2, 41);
        // scores: j0=0 j1=1 j2=2 j3=0 j4=1 j5=2 ... top-2 = j2, j5 (score 2)
        let expect: Vec<usize> = vec![8, 9, 10, 11, 20, 21, 22, 23, 40, 41];
        assert_eq!(cells, expect);
        assert!(cells.iter().all(|&c| c <= 41));
    }

    /// Tail-only case: rank inside the first incomplete group.
    #[test]
    fn qsa_selection_tail_only() {
        let scores: Vec<f32> = vec![];
        let cells = qsa_select_cells(&scores, 0, 4, 512, 2);
        assert_eq!(cells, vec![0, 1, 2]);
    }

    /// hc combine: zero inject -> plain residual add (2*sigmoid(0) = 1).
    #[test]
    fn hc_combine_identity_at_zero_inject() {
        let mut res = vec![1.0f32; 2 * 8];
        let block = vec![2.0f32; 2 * 4];
        let inject = vec![0.0f32; 2 * 2];
        hc_combine(&mut res, &block, &inject, 2, 4, 2);
        assert!(res.iter().all(|v| (*v - 3.0).abs() < 1e-6));
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// PLE n-gram row indices stay inside the head ranges: for any ctx
    /// tokens and hash multipliers, row = mixed % vocab + offset <
    /// offset + vocab (the table row count bound).
    #[kani::proof]
    fn ple_row_indices_in_bounds() {
        let ple = Qwen4Ple {
            layer: 0,
            ngram_size: 3,
            heads_per_ngram: 2,
            conv_kernel: 4,
            eos_token: 11,
            image_token: None,
            head_dim: 4,
            n_heads: 4,
            multipliers: vec![1_000_003, 1_000_033, 1_000_037],
            head_offsets: vec![0, 100, 200, 300],
            head_vocab_sizes: vec![100, 100, 200, 200],
        };
        let ctx: [i64; 3] = kani::any();
        for c in ctx.iter() {
            kani::assume(*c >= 0 && *c <= 1_000_000);
        }
        let rows = ple_row_indices(&ple, &ctx);
        assert_eq!(rows.len(), 4);
        for h in 0..4 {
            let r = rows[h] as u64;
            assert!(r >= ple.head_offsets[h]);
            assert!(r < ple.head_offsets[h] + ple.head_vocab_sizes[h]);
        }
    }

    /// The EOS-cut window: ctx[s] is eos whenever any earlier predecessor
    /// was missing or eos (the cut propagates forward).
    #[kani::proof]
    fn ple_ctx_cut_propagates() {
        let ple = Qwen4Ple {
            layer: 1,
            ngram_size: 3,
            heads_per_ngram: 8,
            conv_kernel: 4,
            eos_token: 5,
            image_token: None,
            head_dim: 128,
            n_heads: 16,
            multipliers: vec![1, 1, 1],
            head_offsets: vec![0; 16],
            head_vocab_sizes: vec![10; 16],
        };
        let tokens: [u32; 2] = kani::any();
        for t in tokens.iter() {
            kani::assume(*t < 10);
        }
        let pos = 1usize;
        let ctx = ple_ctx(&ple, &tokens, pos);
        assert_eq!(ctx.len(), 3);
        assert_eq!(ctx[0], tokens[pos] as i64);
        // if ctx[1] is eos then ctx[2] must be eos too (cut propagates)
        if ctx[1] == ple.eos_token as i64 {
            assert_eq!(ctx[2], ple.eos_token as i64);
        }
    }
}
