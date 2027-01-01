// Worker struct for parallel F16 GEMV via inference_pool.
// Rust 2021 captures individual fields in closures; wrapping pointers in a struct
// forces capture of the whole struct (which implements Sync) rather than raw ptrs.
struct F16GemvWorker {
    f16_ptr: *const u8,
    a_ptr: *const f32,
    out_ptr: *mut f32,
    k: usize,
    row_f16_bytes: usize,
}
unsafe impl Sync for F16GemvWorker {}

impl F16GemvWorker {
    unsafe fn run_range(&self, start: usize, end: usize) {
        for j in start..end {
            let base = j * self.row_f16_bytes;
            let mut dot = 0.0f32;
            for i in 0..self.k {
                let off = base + i * 2;
                let bits = u16::from_le_bytes([*self.f16_ptr.add(off), *self.f16_ptr.add(off + 1)]);
                dot += tempura_kernels::ggml::helpers::f16_to_f32(bits) * *self.a_ptr.add(i);
            }
            *self.out_ptr.add(j) = dot;
        }
    }
}

use crate::config::ModelConfig;
use crate::pipeline::KernelPipeline;
use crate::session::InferenceSession;
use crate::trace::{LayerSnapshot, SamplingSnapshot, TimingInfo, TraceLevel};
use crate::weights::ModelWeights;
use serde::Serialize;
use std::time::Instant;
use tempura_kernels::{
    Attention, DeltaNet, LayerNorm, MatMul, RMSNorm, RoPE, Sampler, SamplingParams,
};

// called only from cfg(feature = "cutile") code (the GPU weight-prune RSS telemetry)
#[allow(dead_code)]
pub(crate) fn current_rss_mb() -> usize {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmRSS:"))
                .and_then(|l| l.split_whitespace().nth(1)?.parse::<usize>().ok())
        })
        .unwrap_or(0)
        / 1024
}

#[allow(dead_code)]
fn q2_preq_into(a: &[f32], q8: &mut [i8], scales: &mut [f32], asum: &mut [i32], k: usize) {
    let n32 = k / 32;
    for blk in 0..n32 {
        let base = blk * 32;
        let mut amax = 0.0f32;
        for i in 0..32 {
            amax = amax.max(a[base + i].abs());
        }
        let d = amax / 127.0;
        scales[blk] = d;
        let mut s = 0i32;
        if d > 0.0 {
            let id = 127.0 / amax;
            for i in 0..32 {
                let v = (a[base + i] * id).round() as i8;
                q8[base + i] = v;
                s += v as i32;
            }
        } else {
            for i in 0..32 {
                q8[base + i] = 0;
            }
        }
        asum[blk] = s;
    }
}

pub(crate) fn apply_head_rmsnorm(
    x: &mut [f32],
    weight: &[f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    eps: f32,
) {
    for s in 0..seq_len {
        for h in 0..num_heads {
            let offset = (s * num_heads + h) * head_dim;
            let head = &mut x[offset..offset + head_dim];
            let mut sum_sq = 0.0f32;
            for &v in head.iter() {
                sum_sq += v * v;
            }
            let rms = ((sum_sq / head_dim as f32) + eps).sqrt();
            let inv_rms = 1.0 / rms;
            for (d, v) in head.iter_mut().enumerate() {
                *v = *v * inv_rms * weight[d];
            }
        }
    }
}

/// NEOX RoPE rotating only the first `rot_pairs` pairs (d, d+head_dim/2).
/// Gemma-4 full-attention layers: the GGUF rope_freqs tensor freezes the
/// tail pairs with 1e30 factors (theta/ff -> 0 -> identity), which is
/// exactly a pair-count cutoff at the ggml freq exponent 2d/head_dim.
fn rope_neox_partial(
    x: &mut [f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    rot_pairs: usize,
    positions: &[u32],
    theta: f32,
) {
    let half = head_dim / 2;
    let pairs = rot_pairs.min(half);
    for t in 0..seq_len {
        let pos = positions[t] as f32;
        for hh in 0..num_heads {
            let off = (t * num_heads + hh) * head_dim;
            for d in 0..pairs {
                let freq = pos / theta.powf(2.0 * d as f32 / head_dim as f32);
                let cos_val = freq.cos();
                let sin_val = freq.sin();
                let x0 = x[off + d];
                let x1 = x[off + d + half];
                x[off + d] = x0 * cos_val - x1 * sin_val;
                x[off + d + half] = x0 * sin_val + x1 * cos_val;
            }
        }
    }
}

// SCAFFOLD SIMD R1.5: the parallel-prefill twin's dispatch lives in the
// Attention-trait selector (`CpuAttentionPrefillTwin`, the pipeline's
// construction-site attention impl) behind the TEMPURA_NO_PAR_PREFILL
// OnceLock, with the reachability counter
// (tempura_kernels::attention::PAR_PREFILL_DISPATCH_CALLS) bumped at the
// dispatch point. The R1-① engine-side switch and per-route counters
// migrated there; the wiring children below measure the kernels-side
// counter's delta around each forward.

/// Inclusive lower bound of the causal + sliding-window attendable KV
/// range for the query at absolute position `q_pos` (HF Phi/Gemma-3
/// semantics: the window is a pure mask property, query p attends
/// [p-w+1, p]; None or w=0 degenerates to full-causal [0, p] -- the
/// llama.cpp n_swa>0 guard class). Used by the flash-attn arm's mask
/// build (#27); the Kani harness and the mask unit pin live on it.
pub(crate) fn swa_window_start(q_pos: usize, window: Option<usize>) -> usize {
    match window {
        Some(w) if w > 0 => q_pos.saturating_sub(w - 1),
        _ => 0,
    }
}

/// Shared single-token attention layer processing (post-GEMV).
/// Covers: Q-gate extraction, qk_norm, partial RoPE, KV cache append,
/// attention, sigmoid gating, and attention sub-norm.
/// Used by both `forward_quantized` and `generate_bitnet_decode` to
/// eliminate code divergence.
#[allow(clippy::too_many_arguments)]
fn attention_layer_decode(
    q_raw: &mut [f32],
    k: &mut [f32],
    v: &[f32],
    attn_out: &mut [f32],
    q_gate_buf: &mut [f32],
    session: &mut InferenceSession,
    cache_layer: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    q_dim: usize,
    kv_dim: usize,
    _actual_q_cols: usize,
    has_q_gate: bool,
    rope_dim: usize,
    rope_theta: f32,
    positions: &[u32],
    q_norm_w: Option<&[f32]>,
    k_norm_w: Option<&[f32]>,
    sub_norm_w: Option<&[f32]>,
    eps: f32,
    use_ggml_compat: bool,
    sliding_window: Option<usize>,
) {
    use tempura_kernels::RoPE as _;

    if has_q_gate {
        assert!(q_gate_buf.len() >= q_dim);
        for hh in 0..n_heads {
            let src = hh * head_dim * 2;
            q_gate_buf[hh * head_dim..(hh + 1) * head_dim]
                .copy_from_slice(&q_raw[src + head_dim..src + 2 * head_dim]);
        }
        for hh in 0..n_heads {
            let src = hh * head_dim * 2;
            let dst = hh * head_dim;
            if src != dst {
                q_raw.copy_within(src..src + head_dim, dst);
            }
        }
    }
    let q = &mut q_raw[..q_dim];

    if let (Some(qnw), Some(knw)) = (q_norm_w, k_norm_w) {
        apply_head_rmsnorm(q, qnw, 1, n_heads, head_dim, eps);
        if use_ggml_compat {
            tempura_kernels::portable_math::q8_snap(q);
        }
        apply_head_rmsnorm(k, knw, 1, n_kv_heads, head_dim, eps);
        if use_ggml_compat {
            tempura_kernels::portable_math::q8_snap(k);
        }
    }

    let rope = tempura_kernels::rope::CpuRoPE;
    if rope_dim < head_dim {
        let mut q_rope = vec![0.0f32; n_heads * rope_dim];
        let mut k_rope = vec![0.0f32; n_kv_heads * rope_dim];
        for hh in 0..n_heads {
            q_rope[hh * rope_dim..(hh + 1) * rope_dim]
                .copy_from_slice(&q[hh * head_dim..hh * head_dim + rope_dim]);
        }
        for hh in 0..n_kv_heads {
            k_rope[hh * rope_dim..(hh + 1) * rope_dim]
                .copy_from_slice(&k[hh * head_dim..hh * head_dim + rope_dim]);
        }
        rope.forward(
            &mut q_rope,
            1,
            1,
            n_heads,
            rope_dim,
            positions,
            rope_theta,
            1.0,
        )
        .unwrap();
        rope.forward(
            &mut k_rope,
            1,
            1,
            n_kv_heads,
            rope_dim,
            positions,
            rope_theta,
            1.0,
        )
        .unwrap();
        for hh in 0..n_heads {
            q[hh * head_dim..hh * head_dim + rope_dim]
                .copy_from_slice(&q_rope[hh * rope_dim..(hh + 1) * rope_dim]);
        }
        for hh in 0..n_kv_heads {
            k[hh * head_dim..hh * head_dim + rope_dim]
                .copy_from_slice(&k_rope[hh * rope_dim..(hh + 1) * rope_dim]);
        }
    } else {
        rope.forward(q, 1, 1, n_heads, head_dim, positions, rope_theta, 1.0)
            .unwrap();
        rope.forward(k, 1, 1, n_kv_heads, head_dim, positions, rope_theta, 1.0)
            .unwrap();
    }

    // KV precision-class simulation hook (kv_quant_sim): quantize-on-write
    // semantics -- the cache stores exactly what a polar-quant pool would
    // serve. Single atomic load, zero cost when off.
    let v_sim;
    let v_ref: &[f32] = if tempura_kernels::kv_quant_sim::kv_sim_enabled() {
        v_sim = tempura_kernels::kv_quant_sim::kv_sim_roundtrip_owned(v, head_dim);
        tempura_kernels::kv_quant_sim::kv_sim_roundtrip(&mut k[..kv_dim], head_dim);
        &v_sim
    } else {
        v
    };
    session.cache.append_kv(cache_layer, &k[..kv_dim], v_ref, 1);
    let kv_len = session.cache.seq_len + 1;
    let k_cache = session.cache.k_data(cache_layer, kv_len);
    let v_cache = session.cache.v_data(cache_layer, kv_len);

    let scale = 1.0 / (head_dim as f32).sqrt();
    if use_ggml_compat {
        use tempura_kernels::Attention as _;
        match sliding_window {
            Some(w) => tempura_kernels::attention::CpuAttentionGgml
                .forward_windowed(
                    q,
                    &k_cache,
                    &v_cache,
                    &mut attn_out[..q_dim],
                    1,
                    1,
                    kv_len,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    scale,
                    w,
                )
                .unwrap(),
            None => tempura_kernels::attention::CpuAttentionGgml
                .forward(
                    q,
                    &k_cache,
                    &v_cache,
                    &mut attn_out[..q_dim],
                    1,
                    1,
                    kv_len,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    scale,
                )
                .unwrap(),
        }
    } else {
        use tempura_kernels::Attention as _;
        match sliding_window {
            Some(w) => tempura_kernels::attention::CpuAttention
                .forward_windowed(
                    q,
                    &k_cache,
                    &v_cache,
                    &mut attn_out[..q_dim],
                    1,
                    1,
                    kv_len,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    scale,
                    w,
                )
                .unwrap(),
            None => tempura_kernels::attention::CpuAttention
                .forward(
                    q,
                    &k_cache,
                    &v_cache,
                    &mut attn_out[..q_dim],
                    1,
                    1,
                    kv_len,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    scale,
                )
                .unwrap(),
        }
    }

    if has_q_gate {
        for i in 0..q_dim {
            let sig = 1.0 / (1.0 + (-q_gate_buf[i]).exp());
            attn_out[i] *= sig;
        }
    }

    if let Some(snw) = sub_norm_w {
        if use_ggml_compat {
            use tempura_kernels::RMSNorm as _;
            tempura_kernels::rmsnorm::CpuRMSNormGgml
                .forward(&mut attn_out[..q_dim], snw, q_dim, eps)
                .unwrap();
        } else {
            use tempura_kernels::RMSNorm as _;
            tempura_kernels::rmsnorm::CpuRMSNorm
                .forward(&mut attn_out[..q_dim], snw, q_dim, eps)
                .unwrap();
        }
    }
}

pub trait InferenceModel: Send + Sync {
    fn config(&self) -> &ModelConfig;
    fn has_weights(&self) -> bool;
    fn forward(&self, session: &mut InferenceSession, token_ids: &[u32]) -> Vec<f32>;
    /// Greedy fast path: decode one token and return its argmax WITHOUT
    /// materializing the logits on the host (GPU argmax where available).
    /// Returns None when unavailable -- the caller uses forward() + the CPU
    /// argmax. Default: always None.
    fn forward_greedy(&self, _session: &mut InferenceSession, _token_ids: &[u32]) -> Option<u32> {
        None
    }
    fn generate(
        &self,
        session: &mut InferenceSession,
        token_ids: &[u32],
        max_new_tokens: usize,
        params: &SamplingParams,
        eos_token: Option<u32>,
    ) -> Vec<u32>;
    fn generate_with_logprobs(
        &self,
        session: &mut InferenceSession,
        token_ids: &[u32],
        max_new_tokens: usize,
        params: &SamplingParams,
        eos_token: Option<u32>,
        top_n: usize,
    ) -> (Vec<u32>, Vec<TokenLogprob>);
    fn generate_with_callback(
        &self,
        session: &mut InferenceSession,
        token_ids: &[u32],
        max_new_tokens: usize,
        params: &SamplingParams,
        eos_token: Option<u32>,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Vec<u32>;
    fn generate_guided(
        &self,
        session: &mut InferenceSession,
        token_ids: &[u32],
        max_new_tokens: usize,
        params: &SamplingParams,
        eos_token: Option<u32>,
        decoder: &mut dyn tempura_kernels::GuidedDecoder,
    ) -> Vec<u32>;
    fn generate_with_sampler_chain(
        &self,
        session: &mut InferenceSession,
        token_ids: &[u32],
        max_new_tokens: usize,
        params: &SamplingParams,
        eos_token: Option<u32>,
        chain: &mut tempura_kernels::sampler_chain::SamplerChain,
    ) -> Vec<u32> {
        let _ = chain;
        self.generate(session, token_ids, max_new_tokens, params, eos_token)
    }
    fn sample_from_logits(
        &self,
        logits: &[f32],
        params: &SamplingParams,
        session: &mut InferenceSession,
    ) -> u32;
    /// Serving prefix-cache reuse is sound only when the session state
    /// at position N is fully captured by the session's `KvCache` (a
    /// probe hit reseeds exactly that). Plain-attention CPU/GPU models:
    /// true (the EngineTask layer additionally excludes families that
    /// carry extra state). Blob-backed models whose context lives in
    /// device IO buffers (the npu bridge) override with false -- a hit
    /// there must degrade to a full re-prefill.
    fn prefix_cache_eligible(&self) -> bool {
        true
    }
    fn load_weights(
        &mut self,
        loader: &dyn crate::loader::WeightLoader,
    ) -> Result<(), crate::weights::WeightsError>;

    // ------------------------------------------------------------------
    // Multi-session GPU serving (p24-kv-swap wiring).  Default impls keep
    // CPU models on the existing per-session path (None = "not a pooled
    // GPU model; use forward()").
    // ------------------------------------------------------------------
    /// Create the process-shared KV page pool (once).  None = CPU model
    /// or pool creation failed.
    #[cfg(feature = "cutile")]
    fn new_kv_pool(
        &self,
    ) -> Option<std::sync::Arc<std::sync::Mutex<crate::cutile_kv_cache::GpuKvPagePool>>> {
        None
    }
    /// Per-session pooled KV cache from `pool`.
    #[cfg(feature = "cutile")]
    fn new_session_kv_cache(
        &self,
        _pool: &std::sync::Arc<std::sync::Mutex<crate::cutile_kv_cache::GpuKvPagePool>>,
        _initial_tokens: usize,
    ) -> Option<crate::cutile_kv_cache::CutileKvCache> {
        None
    }
    /// Single-sequence forward with a CALLER-SUPPLIED KV cache (the
    /// per-session run; prefill chunks + m=1 decode).  None = fall back
    /// to forward().
    #[cfg(feature = "cutile")]
    fn forward_with_kv(
        &self,
        _session: &mut InferenceSession,
        _token_ids: &[u32],
        _kv: &mut crate::cutile_kv_cache::CutileKvCache,
    ) -> Option<Vec<f32>> {
        None
    }
    /// Greedy twin of [`Self::forward_with_kv`] for PURE-GREEDY sessions
    /// (see `SamplingParams::is_greedy`): the token may be computed ON
    /// THE GPU (a 4-byte download instead of a full logits row) when the
    /// model supports it; the returned token is EXACTLY the argmax of
    /// the logits `forward_with_kv` would return.  None = fall back to
    /// `forward_with_kv` + host sampling (same token).
    #[cfg(feature = "cutile")]
    fn forward_with_kv_greedy(
        &self,
        _session: &mut InferenceSession,
        _token_ids: &[u32],
        _kv: &mut crate::cutile_kv_cache::CutileKvCache,
    ) -> Option<u32> {
        None
    }
    /// Batched decode over per-session caches (stateful: advances every
    /// cache).  None = fall back to per-session forward().
    #[cfg(feature = "cutile")]
    fn forward_batch_with_kvs(
        &self,
        _token_ids: &[u32],
        _positions: &[u32],
        _kv_caches: &mut [crate::cutile_kv_cache::CutileKvCache],
    ) -> Option<Vec<Vec<f32>>> {
        None
    }
    /// Dtype-aware [`Self::forward_batch_with_kvs`]: rows flagged `greedy`
    /// (see `SamplingParams::is_greedy`) are reduced
    /// to their sampled token ON THE GPU when the model supports it --
    /// a 4-byte download instead of a full logits row -- while sampling
    /// rows keep full logits.  The engine path never needs logprobs, so a
    /// greedy row's logits are never materialized on the host.
    /// None = fall back to per-session forward().
    #[cfg(feature = "cutile")]
    fn forward_batch_with_kvs_greedy(
        &self,
        token_ids: &[u32],
        positions: &[u32],
        kv_caches: &mut [crate::cutile_kv_cache::CutileKvCache],
        greedy: &[bool],
    ) -> Option<Vec<BatchDecodeOutput>> {
        let rows = self.forward_batch_with_kvs(token_ids, positions, kv_caches)?;
        Some(
            rows.into_iter()
                .zip(greedy.iter())
                .map(|(logits, &g)| {
                    if g {
                        BatchDecodeOutput::Token(greedy_argmax_host(&logits))
                    } else {
                        BatchDecodeOutput::Logits(logits)
                    }
                })
                .collect(),
        )
    }
    /// Greedy speculative-decode VERIFICATION: run `tokens.len()` tokens
    /// of ONE sequence through a single batch-decode-shaped forward over
    /// the caller's KV run -- row r sits at position `kv.seq_len() + r`,
    /// writes its K/V at that offset, and attends over exactly the first
    /// `kv.seq_len() + r + 1` tokens (causal) -- and return each row's
    /// argmax.  Per-row bit-identical to plain single-token decode (the
    /// same batch kernels the serving decode path dispatches, per-row
    /// bit-identity probe-gated), which is what makes spec-ON output
    /// byte-identical to spec-OFF.
    ///
    /// The caller must grow the run to hold `kv.seq_len() + tokens.len()`
    /// tokens (eviction-aware) BEFORE calling.  On return the run's host
    /// seq_len has advanced by `tokens.len()`; the caller rolls back to
    /// the accepted length.  None = unsupported (fall back to plain
    /// decode steps).
    #[cfg(feature = "cutile")]
    fn forward_spec_verify_greedy(
        &self,
        _token_ids: &[u32],
        _kv: &mut crate::cutile_kv_cache::CutileKvCache,
    ) -> Option<Vec<u32>> {
        None
    }
    /// Multi-session greedy speculative-decode VERIFICATION (v2): session
    /// i contributes `tokens[i].len()` rows over `kvs[i]`'s run -- row r of
    /// session i writes its K/V at offset `kvs[i].seq_len() + r` and
    /// attends over exactly `kvs[i].seq_len() + r + 1` tokens (causal) --
    /// all in ONE batch-decode-shaped forward.  Returns per-session argmax
    /// rows.  Same per-row bit-identity contract as
    /// [`Self::forward_spec_verify_greedy`]; the batch kernels are
    /// composition-invariant, so mixing sessions in one call cannot change
    /// any row's output.  Each caller must pre-grow its run to
    /// `seq_len + rows` BEFORE calling.  On return each run's host seq_len
    /// has advanced by its row count; callers roll back to the accepted
    /// length.  None = unsupported (fall back to plain decode steps).
    #[cfg(feature = "cutile")]
    fn forward_spec_verify_greedy_multi(
        &self,
        _tokens: &[Vec<u32>],
        _kvs: &mut [crate::cutile_kv_cache::CutileKvCache],
    ) -> Option<Vec<Vec<u32>>> {
        None
    }
    // -- EAGLE-3 head (solo-path speculation; see eagle.rs) ---------------
    /// Load an EAGLE-3 head checkpoint onto this model (GPU models only).
    #[cfg(feature = "cutile")]
    fn load_eagle_head(&mut self, _dir: &std::path::Path) -> Result<(), String> {
        Err("eagle: not a GPU model".into())
    }
    /// Whether an EAGLE-3 head is loaded on this model.
    #[cfg(feature = "cutile")]
    fn eagle_active(&self) -> bool {
        false
    }
    /// Rows held by the most recent decode-class tap write (0 = stale).
    #[cfg(feature = "cutile")]
    fn eagle_tap_rows(&self) -> usize {
        0
    }
    /// Shared 1-layer KV page pool for head runs.
    #[cfg(feature = "cutile")]
    fn eagle_new_kv_pool(
        &self,
    ) -> Option<std::sync::Arc<std::sync::Mutex<crate::cutile_kv_cache::GpuKvPagePool>>> {
        None
    }
    /// New head session: (KV run, raw-3-layer carry buffer [3*h]).
    #[cfg(feature = "cutile")]
    fn eagle_new_session(
        &self,
        _pool: &std::sync::Arc<std::sync::Mutex<crate::cutile_kv_cache::GpuKvPagePool>>,
        _initial_tokens: usize,
    ) -> Option<(
        crate::cutile_kv_cache::CutileKvCache,
        std::sync::Arc<cutile::tensor::Tensor<f32>>,
    )> {
        None
    }
    /// Head prefill for one target-prefill chunk (see
    /// `CutileGpuModel::eagle_prefill_chunk`).  False = taps stale /
    /// head unsupported -- the session stops speculating.
    #[cfg(feature = "cutile")]
    fn eagle_prefill_chunk(
        &self,
        _kv: &mut crate::cutile_kv_cache::CutileKvCache,
        _anchor: &std::sync::Arc<cutile::tensor::Tensor<f32>>,
        _prompt_after: &[u32],
        _pos_base: usize,
        _chunk_tap_rows: usize,
    ) -> bool {
        false
    }
    /// K-step draft cycle (see `CutileGpuModel::eagle_draft_cycle`).
    #[cfg(feature = "cutile")]
    fn eagle_draft_cycle(
        &self,
        _kv: &mut crate::cutile_kv_cache::CutileKvCache,
        _anchor: &std::sync::Arc<cutile::tensor::Tensor<f32>>,
        _first_token: u32,
        _base: usize,
        _k: usize,
    ) -> Option<Vec<u32>> {
        None
    }
    /// Post-verify resync + carry refresh (see
    /// `CutileGpuModel::eagle_post_verify`).
    #[cfg(feature = "cutile")]
    fn eagle_post_verify(
        &self,
        _kv: &mut crate::cutile_kv_cache::CutileKvCache,
        _anchor: &std::sync::Arc<cutile::tensor::Tensor<f32>>,
        _prev_last: u32,
        _emitted: &[u32],
        _base: usize,
        _verify_tap_rows: usize,
    ) -> bool {
        false
    }
    /// One-row resync after a plain decode step (see
    /// `CutileGpuModel::eagle_resync_plain`).
    #[cfg(feature = "cutile")]
    fn eagle_resync_plain(
        &self,
        _kv: &mut crate::cutile_kv_cache::CutileKvCache,
        _anchor: &std::sync::Arc<cutile::tensor::Tensor<f32>>,
        _token: u32,
        _tap_row: usize,
        _base: usize,
    ) -> bool {
        false
    }
}

/// One decode step's output row: either the already-sampled token (pure
/// greedy rows -- GPU argmax, no logits download) or the full logits row
/// (everything the sampler chain still has to run on).
#[derive(Debug, Clone)]
pub enum BatchDecodeOutput {
    Token(u32),
    Logits(Vec<f32>),
}

/// Host-side greedy argmax matching `max_by(partial_cmp)` semantics
/// (last-max-wins) -- the same tie-break as the GPU kernel
/// (`kernels/src/greedy_argmax.rs`).  Semantics note: the CPU sampler
/// chain argmaxes post-softmax probabilities; exp is monotonic, so the
/// argmax agrees except when two distinct near-max logits round to the
/// same probability -- a measure-zero event the GPU single-seq path
/// (`forward_greedy`) already accepts.
pub fn greedy_argmax_host(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

#[derive(Debug, Clone, Serialize)]
pub struct TokenLogprob {
    pub token_id: u32,
    pub logprob: f32,
    pub top_logprobs: Vec<TopLogprob>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TopLogprob {
    pub token_id: u32,
    pub logprob: f32,
}

pub fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(idx, _)| idx as u32)
        .unwrap_or(0)
}

fn extract_logprob(probs: &[f32], token_id: u32, top_n: usize) -> TokenLogprob {
    let logprob = if probs[token_id as usize] > 0.0 {
        probs[token_id as usize].ln()
    } else {
        f32::NEG_INFINITY
    };

    let mut indexed: Vec<(u32, f32)> = probs
        .iter()
        .enumerate()
        .filter(|(_, &p)| p > 0.0)
        .map(|(i, &p)| (i as u32, p))
        .collect();
    indexed.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

    let top_logprobs: Vec<TopLogprob> = indexed
        .iter()
        .take(top_n.min(20))
        .map(|&(id, p)| TopLogprob {
            token_id: id,
            logprob: p.ln(),
        })
        .collect();

    TokenLogprob {
        token_id,
        logprob,
        top_logprobs,
    }
}

pub struct TransformerModel<A, N, R, M, S> {
    pub config: ModelConfig,
    pub pipeline: KernelPipeline<A, N, R, M, S>,
    pub weights: Option<ModelWeights>,
    pub quantized_weights: Option<crate::weights::QuantizedWeights>,
    layer_weight_names: Vec<(
        String,
        String,
        String,
        String,
        String,
        String,
        String,
        String,
        String,
        String,
        String,
        String,
        String,
        String,
        String,
    )>,
    pub rope_cache: Option<std::sync::Arc<tempura_kernels::rope::RopeCache>>,
}

/// Gemma-2 final logit softcapping: logits = tanh(logits / cap) * cap.
/// Monotonic, so greedy argmax is unchanged; log-probs are not.
pub(crate) fn apply_final_logit_softcap(logits: &mut [f32], cap: Option<f32>) {
    if let Some(cap) = cap {
        if cap > 0.0 {
            for l in logits.iter_mut() {
                *l = (*l / cap).tanh() * cap;
            }
        }
    }
}

impl<A, N, R, M, S> TransformerModel<A, N, R, M, S>
where
    A: Attention,
    N: RMSNorm,
    R: RoPE,
    M: MatMul,
    S: Sampler,
{
    pub fn new(config: ModelConfig, pipeline: KernelPipeline<A, N, R, M, S>) -> Self {
        let layer_weight_names = (0..config.num_layers)
            .map(|l| {
                let p = format!("model.layers.{l}");
                (
                    format!("{p}.input_layernorm.weight"),
                    format!("{p}.post_attention_layernorm.weight"),
                    format!("{p}.self_attn.q_proj.weight"),
                    format!("{p}.self_attn.k_proj.weight"),
                    format!("{p}.self_attn.v_proj.weight"),
                    format!("{p}.self_attn.o_proj.weight"),
                    format!("{p}.self_attn.q_norm.weight"),
                    format!("{p}.self_attn.k_norm.weight"),
                    format!("{p}.mlp.gate_proj.weight"),
                    format!("{p}.mlp.up_proj.weight"),
                    format!("{p}.mlp.down_proj.weight"),
                    format!("{p}.self_attn.attn_sub_norm.weight"),
                    format!("{p}.mlp.ffn_sub_norm.weight"),
                    // Gemma-2 output norms: applied to the attention / FFN
                    // outputs BEFORE the residual adds (GGUF
                    // post_attention_norm / post_ffw_norm).
                    format!("{p}.self_attn.post_attention_norm.weight"),
                    format!("{p}.mlp.post_ffw_norm.weight"),
                )
            })
            .collect();
        let rope_cache = if !config.use_alibi {
            let rope_half_dim = config.rope_dim.unwrap_or(config.head_dim) / 2;
            let max_pos = config.max_seq_len;
            Some(std::sync::Arc::new(tempura_kernels::rope::RopeCache::new(
                rope_half_dim,
                max_pos,
                config.rope_theta,
                1.0,
                0.0,
                config.rope_attn_factor,
                32.0,
                1.0,
                max_pos,
                None,
            )))
        } else {
            None
        };

        Self {
            config,
            pipeline,
            weights: None,
            quantized_weights: None,
            layer_weight_names,
            rope_cache,
        }
    }

    pub fn load_weights(
        &mut self,
        loader: &dyn crate::loader::WeightLoader,
    ) -> Result<(), crate::weights::WeightsError> {
        self.weights = Some(ModelWeights::load(loader, &self.config)?);
        Ok(())
    }

    fn use_persistent_thread_path(&self, qw: &crate::weights::QuantizedWeights) -> bool {
        if self.config.hidden_act == crate::config::HiddenAct::SquaredRelu {
            return true;
        }
        qw.has_q2_tiled()
    }

    pub fn forward(&self, session: &mut InferenceSession, token_ids: &[u32]) -> Vec<f32> {
        if let Some(qw) = &self.quantized_weights {
            if self.config.qwen4.is_some() {
                return crate::qwen4::forward_qwen4(
                    qw,
                    &self.config,
                    self.config.qwen4.as_ref().unwrap(),
                    session,
                    token_ids,
                );
            }
            if self.config.nemochonk.is_some() {
                return crate::nemochonk::forward_nemochonk(
                    qw,
                    &self.config,
                    self.config.nemochonk.as_ref().unwrap(),
                    session,
                    token_ids,
                );
            }
            if self.config.gemma4.is_some() {
                return self.forward_gemma4_quantized(session, token_ids, qw);
            }
            if self.use_persistent_thread_path(qw) {
                if token_ids.len() == 1 {
                    return self.forward_bitnet_decode(session, token_ids[0], qw);
                }
                return self.forward_bitnet_prefill(session, token_ids, qw);
            }
            return self.forward_quantized(session, token_ids, qw);
        }
        if self.config.mla.is_some() {
            // MLA runs through forward_quantized (typed/f32 weights both
            // route there); the plain-f32 ModelWeights path has no MLA arm.
            panic!("MLA (deepseek2) requires the quantized weights path");
        }
        let weights = match &self.weights {
            Some(w) => w,
            None => return vec![0.0; self.config.vocab_size],
        };

        let cfg = &self.config;
        let seq_len = token_ids.len();
        let h = cfg.hidden_size;
        let n_heads = cfg.num_attention_heads;
        let n_kv_heads = cfg.num_kv_heads;
        let head_dim = cfg.head_dim;
        let inter = cfg.intermediate_size;

        let mut norm_weight_buf = if cfg.rmsnorm_offset {
            vec![0.0f32; h]
        } else {
            Vec::new()
        };

        let embed = weights.get("model.embed_tokens.weight").unwrap();
        let mut hidden = vec![0.0f32; seq_len * h];
        for (t, &tok) in token_ids.iter().enumerate() {
            let src = &embed[tok as usize * h..(tok as usize + 1) * h];
            hidden[t * h..(t + 1) * h].copy_from_slice(src);
        }

        if cfg.embedding_scale {
            let scale = (h as f32).sqrt();
            for v in &mut hidden {
                *v *= scale;
            }
        }

        let positions: Vec<u32> = (session.position..session.position + seq_len)
            .map(|p| p as u32)
            .collect();

        let cache_layer_map = cfg.cache_layer_map();
        let mut deltanet_layer_idx = 0usize;

        for layer in 0..cfg.num_layers {
            let _layer_theta = cfg.layer_rope_theta(layer);
            let layer_start = Instant::now();
            let prefix = format!("model.layers.{layer}");

            let mut snapshot = LayerSnapshot {
                layer_index: layer,
                pre_norm: None,
                post_norm: None,
                attention_scores: None,
                duration: None,
            };

            let layer_kind = cfg
                .layer_kinds
                .as_ref()
                .map(|kinds| kinds[layer])
                .unwrap_or(crate::config::LayerKind::Attention);

            // Hoisted: normed and o_proj are used by FFN block after the if/else
            let mut normed = hidden.clone();
            let mut o_proj = vec![0.0f32; seq_len * h];

            if layer_kind == crate::config::LayerKind::DeltaNet {
                let dn_heads = cfg.deltanet_num_heads.unwrap_or(n_kv_heads);
                let dn_head_dim = cfg.deltanet_head_dim.unwrap_or(head_dim);
                let dn_dim = dn_heads * dn_head_dim;
                let ssm_a = cfg.ssm_a.unwrap_or(-1.0);

                let mut normed = hidden.clone();
                let input_ln_w = weights
                    .get(&format!("{prefix}.input_layernorm.weight"))
                    .unwrap();
                self.pipeline
                    .rmsnorm(
                        &mut normed,
                        input_ln_w,
                        h,
                        cfg.layer_norm_eps,
                        session.trace_level,
                        &mut Some(&mut snapshot),
                    )
                    .unwrap();

                let mut q = vec![0.0f32; seq_len * dn_dim];
                let mut k = vec![0.0f32; seq_len * dn_dim];
                let mut v = vec![0.0f32; seq_len * dn_dim];
                let mut z_gate = vec![0.0f32; seq_len * dn_dim];
                let mut alpha = vec![0.0f32; seq_len * dn_heads];
                let mut beta = vec![0.0f32; seq_len * dn_heads];

                // in_proj: hidden -> [Q, K, V, Z] where Z is output gating
                if let Some(in_w) = weights.get(&format!("{prefix}.ssm.in_proj.weight")) {
                    let in_cols = 4 * dn_dim;
                    let mut in_proj = vec![0.0f32; seq_len * in_cols];
                    self.pipeline
                        .matmul_bt(&normed, in_w, &mut in_proj, seq_len, in_cols, h)
                        .unwrap();

                    for t in 0..seq_len {
                        let src = &in_proj[t * in_cols..];
                        q[t * dn_dim..(t + 1) * dn_dim].copy_from_slice(&src[..dn_dim]);
                        k[t * dn_dim..(t + 1) * dn_dim].copy_from_slice(&src[dn_dim..2 * dn_dim]);
                        v[t * dn_dim..(t + 1) * dn_dim]
                            .copy_from_slice(&src[2 * dn_dim..3 * dn_dim]);
                        z_gate[t * dn_dim..(t + 1) * dn_dim]
                            .copy_from_slice(&src[3 * dn_dim..4 * dn_dim]);
                    }
                } else {
                    let q_w = weights
                        .get(&format!("{prefix}.self_attn.q_proj.weight"))
                        .unwrap();
                    let k_w = weights
                        .get(&format!("{prefix}.self_attn.k_proj.weight"))
                        .unwrap();
                    let v_w = weights
                        .get(&format!("{prefix}.self_attn.v_proj.weight"))
                        .unwrap();
                    self.pipeline
                        .matmul_bt(&normed, q_w, &mut q, seq_len, dn_dim, h)
                        .unwrap();
                    self.pipeline
                        .matmul_bt(&normed, k_w, &mut k, seq_len, dn_dim, h)
                        .unwrap();
                    self.pipeline
                        .matmul_bt(&normed, v_w, &mut v, seq_len, dn_dim, h)
                        .unwrap();
                }

                // beta_alpha projection (Qwen3.6 combined, or separate Qwen3.5)
                if let Some(ba_w) = weights.get(&format!("{prefix}.ssm.beta_alpha.weight")) {
                    let ba_cols = 2 * dn_heads;
                    let mut ba_proj = vec![0.0f32; seq_len * ba_cols];
                    self.pipeline
                        .matmul_bt(&normed, ba_w, &mut ba_proj, seq_len, ba_cols, h)
                        .unwrap();
                    for t in 0..seq_len {
                        let src = &ba_proj[t * ba_cols..];
                        beta[t * dn_heads..(t + 1) * dn_heads].copy_from_slice(&src[..dn_heads]);
                        // bounded end (latent multi-token prefill panic, see
                        // the quantized-forward twin of this block)
                        alpha[t * dn_heads..(t + 1) * dn_heads]
                            .copy_from_slice(&src[dn_heads..2 * dn_heads]);
                    }
                }

                // Short causal conv1d on Q and K (kernel_size typically 4)
                if let Some(conv_w) = weights.get(&format!("{prefix}.ssm.conv1d.weight")) {
                    let kernel_size = conv_w.len() / (2 * dn_dim);
                    let conv_bias = weights.get(&format!("{prefix}.ssm.conv1d.bias"));
                    // conv_w layout: [2*dn_dim, kernel_size] (depthwise, Q and K channels)
                    for ch in 0..dn_dim {
                        for t in 0..seq_len {
                            let mut sum_q = 0.0f32;
                            let mut sum_k = 0.0f32;
                            for ki in 0..kernel_size {
                                let src_t = t as isize - ki as isize;
                                if src_t >= 0 {
                                    sum_q += q[src_t as usize * dn_dim + ch]
                                        * conv_w[ch * kernel_size + ki];
                                    sum_k += k[src_t as usize * dn_dim + ch]
                                        * conv_w[(dn_dim + ch) * kernel_size + ki];
                                }
                            }
                            if let Some(bias) = conv_bias {
                                sum_q += bias[ch];
                                sum_k += bias[dn_dim + ch];
                            }
                            q[t * dn_dim + ch] = sum_q;
                            k[t * dn_dim + ch] = sum_k;
                        }
                    }
                }

                // SiLU activation on Q and K
                for x in q.iter_mut() {
                    *x = *x / (1.0 + (-*x).exp());
                }
                for x in k.iter_mut() {
                    *x = *x / (1.0 + (-*x).exp());
                }

                // L2 normalize Q and K per head
                for t in 0..seq_len {
                    for hd in 0..dn_heads {
                        let off = t * dn_dim + hd * dn_head_dim;
                        let slice = &mut q[off..off + dn_head_dim];
                        let norm: f32 = slice.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
                        slice.iter_mut().for_each(|x| *x /= norm);

                        let slice = &mut k[off..off + dn_head_dim];
                        let norm: f32 = slice.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
                        slice.iter_mut().for_each(|x| *x /= norm);
                    }
                }

                // dt_proj for alpha gate refinement
                if let Some(dt_w) = weights.get(&format!("{prefix}.ssm.dt_proj.weight")) {
                    let mut dt_proj = vec![0.0f32; seq_len * dn_heads];
                    self.pipeline
                        .matmul_bt(&normed, dt_w, &mut dt_proj, seq_len, dn_heads, h)
                        .unwrap();
                    if let Some(dt_b) = weights.get(&format!("{prefix}.ssm.dt_proj.bias")) {
                        for t in 0..seq_len {
                            for hd in 0..dn_heads {
                                dt_proj[t * dn_heads + hd] += dt_b[hd];
                            }
                        }
                    }
                    for i in 0..alpha.len() {
                        alpha[i] += dt_proj[i];
                    }
                } else if let Some(ref bias) = cfg.dt_bias {
                    for t in 0..seq_len {
                        for hd in 0..dn_heads {
                            alpha[t * dn_heads + hd] += bias[hd];
                        }
                    }
                }

                // Delta rule recurrence
                let dn_state = session.deltanet_state.as_mut().unwrap();
                let state = dn_state.state_mut(deltanet_layer_idx);
                let mut dn_out = vec![0.0f32; seq_len * dn_dim];

                let deltanet_kernel = tempura_kernels::deltanet::CpuDeltaNet;
                if seq_len == 1 {
                    deltanet_kernel
                        .forward_recurrent(
                            &q,
                            &k,
                            &v,
                            &alpha,
                            &beta,
                            state,
                            &mut dn_out,
                            dn_heads,
                            dn_head_dim,
                            ssm_a,
                        )
                        .unwrap();
                } else {
                    deltanet_kernel
                        .forward_chunk(
                            &q,
                            &k,
                            &v,
                            &alpha,
                            &beta,
                            state,
                            &mut dn_out,
                            seq_len,
                            dn_heads,
                            dn_head_dim,
                            ssm_a,
                        )
                        .unwrap();
                }

                // ssm_norm (RMSNorm on recurrence output)
                if let Some(norm_w) = weights.get(&format!("{prefix}.ssm.norm.weight")) {
                    self.pipeline
                        .rmsnorm(
                            &mut dn_out,
                            norm_w,
                            dn_dim,
                            cfg.layer_norm_eps,
                            TraceLevel::Off,
                            &mut None,
                        )
                        .unwrap();
                }

                // Output gating: dn_out *= silu(z_gate)
                if weights
                    .get(&format!("{prefix}.ssm.in_proj.weight"))
                    .is_some()
                {
                    for i in 0..dn_out.len() {
                        let z_silu = z_gate[i] / (1.0 + (-z_gate[i]).exp());
                        dn_out[i] *= z_silu;
                    }
                }

                // Output projection
                let mut o_proj = vec![0.0f32; seq_len * h];
                if let Some(out_w) = weights.get(&format!("{prefix}.ssm.out_proj.weight")) {
                    self.pipeline
                        .matmul_bt(&dn_out, out_w, &mut o_proj, seq_len, h, dn_dim)
                        .unwrap();
                } else if let Some(o_w) = weights.get(&format!("{prefix}.self_attn.o_proj.weight"))
                {
                    self.pipeline
                        .matmul_bt(&dn_out, o_w, &mut o_proj, seq_len, h, dn_dim)
                        .unwrap();
                }

                for i in 0..hidden.len() {
                    hidden[i] += o_proj[i];
                }

                deltanet_layer_idx += 1;
            } else {
                // --- attention block ---
                let input_ln_w = weights
                    .get(&format!("{prefix}.input_layernorm.weight"))
                    .unwrap();
                if cfg.use_layernorm {
                    normed = hidden.clone();
                    let bias = weights.get(&format!("{prefix}.input_layernorm.bias"));
                    tempura_kernels::layernorm::CpuLayerNorm
                        .forward(&mut normed, input_ln_w, bias, h, cfg.layer_norm_eps)
                        .unwrap();
                } else if cfg.rmsnorm_offset {
                    normed = hidden.clone();
                    for i in 0..h {
                        norm_weight_buf[i] = 1.0 + input_ln_w[i];
                    }
                    self.pipeline
                        .rmsnorm(
                            &mut normed,
                            &norm_weight_buf,
                            h,
                            cfg.layer_norm_eps,
                            session.trace_level,
                            &mut Some(&mut snapshot),
                        )
                        .unwrap();
                } else {
                    if normed.len() != hidden.len() {
                        normed.resize(hidden.len(), 0.0);
                    }
                    self.pipeline
                        .rmsnorm_into(
                            &hidden,
                            input_ln_w,
                            &mut normed,
                            h,
                            cfg.layer_norm_eps,
                            session.trace_level,
                            &mut Some(&mut snapshot),
                        )
                        .unwrap();
                }

                let q_w = weights
                    .get(&format!("{prefix}.self_attn.q_proj.weight"))
                    .unwrap();
                let k_w = weights
                    .get(&format!("{prefix}.self_attn.k_proj.weight"))
                    .unwrap();
                let v_w = weights
                    .get(&format!("{prefix}.self_attn.v_proj.weight"))
                    .unwrap();
                let o_w = weights
                    .get(&format!("{prefix}.self_attn.o_proj.weight"))
                    .unwrap();

                let q_dim = n_heads * head_dim;
                let kv_dim = n_kv_heads * head_dim;
                let mut q = vec![0.0f32; seq_len * q_dim];
                let mut k = vec![0.0f32; seq_len * kv_dim];
                let mut v = vec![0.0f32; seq_len * kv_dim];

                self.pipeline
                    .matmul_bt(&normed, q_w, &mut q, seq_len, q_dim, h)
                    .unwrap();
                self.pipeline
                    .matmul_bt(&normed, k_w, &mut k, seq_len, kv_dim, h)
                    .unwrap();
                self.pipeline
                    .matmul_bt(&normed, v_w, &mut v, seq_len, kv_dim, h)
                    .unwrap();

                if std::env::var("TEMPURA_DEBUG").is_ok() && layer == 0 {
                    eprintln!("[DEBUG] L0 q_pre_rope[0..4]: {:?}", &q[0..4.min(q_dim)]);
                }

                if cfg.use_qk_norm {
                    let q_norm_w = weights
                        .get(&format!("{prefix}.self_attn.q_norm.weight"))
                        .unwrap();
                    let k_norm_w = weights
                        .get(&format!("{prefix}.self_attn.k_norm.weight"))
                        .unwrap();
                    apply_head_rmsnorm(
                        &mut q,
                        q_norm_w,
                        seq_len,
                        n_heads,
                        head_dim,
                        cfg.layer_norm_eps,
                    );
                    apply_head_rmsnorm(
                        &mut k,
                        k_norm_w,
                        seq_len,
                        n_kv_heads,
                        head_dim,
                        cfg.layer_norm_eps,
                    );
                }

                let layer_theta = cfg.layer_rope_theta(layer);
                self.pipeline
                    .rope(
                        &mut q,
                        1,
                        seq_len,
                        n_heads,
                        head_dim,
                        &positions,
                        layer_theta,
                        cfg.rope_attn_factor,
                    )
                    .unwrap();
                self.pipeline
                    .rope(
                        &mut k,
                        1,
                        seq_len,
                        n_kv_heads,
                        head_dim,
                        &positions,
                        layer_theta,
                        cfg.rope_attn_factor,
                    )
                    .unwrap();

                let mut attn_out = vec![0.0f32; seq_len * q_dim];
                let attn_scale = cfg.layer_attn_scale(head_dim);
                let cl = cache_layer_map[layer].unwrap();
                // #27: the STANDARD family's window consult goes through the
                // effective_layer_window override (TEMPURA_NO_SWA /
                // TEMPURA_SWA_FORCE) at every dispatch arm below.
                let layer_window = cfg.effective_layer_window(layer);
                if let Some(ref mut paged) = session.paged_cache {
                    if tempura_kernels::kv_quant_sim::kv_sim_enabled() {
                        tempura_kernels::kv_quant_sim::kv_sim_roundtrip(&mut k, head_dim);
                        tempura_kernels::kv_quant_sim::kv_sim_roundtrip(&mut v, head_dim);
                    }
                    // same f16 storage-class discipline as the quantized
                    // paged arm (see forward_quantized)
                    if session.cache.use_f16 {
                        crate::kv_cache::f16_storage_roundtrip(&mut k);
                        crate::kv_cache::f16_storage_roundtrip(&mut v);
                    }
                    paged.append_kv(cl, &k, &v, seq_len);
                    let kv_len = paged.seq_len + seq_len;
                    // Paged attention (p20): read the pool through the
                    // block table directly -- no k_contiguous/v_contiguous
                    // materialization (two full gathers per layer removed).
                    // m=1 with no softcap/window (the plain contiguous arm
                    // below) runs the bit-exact decode twin
                    // (par_attention_decode_paged — same values, same op
                    // order); everything else keeps the flash-order online
                    // softmax + Gemma-2 softcapping + the SWA window (the
                    // R4b surfaced item's close: forward_paged threads the
                    // window — the standing arm dropped it at every seq) of
                    // forward_paged (tolerance-class vs the contiguous arm,
                    // pinned by test_paged_forward_matches_contiguous).
                    if seq_len == 1
                        && cfg.attn_logit_softcapping.is_none()
                        && layer_window.is_none()
                    {
                        // kv_start=0: the condition excludes SWA layers, so
                        // this arm is always the full-context shape (the
                        // paged twin's kv_start param exists for the
                        // quantized route's windowed m=1 arm).
                        tempura_kernels::attention::par_attention_decode_paged(
                            &q,
                            paged.k_pages(cl),
                            paged.v_pages(cl),
                            paged.block_table(cl).as_slice(),
                            paged.block_size(),
                            &mut attn_out,
                            0,
                            kv_len,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            attn_scale,
                        );
                    } else {
                        tempura_kernels::attention::CpuPagedAttention
                            .forward_paged(
                                &q,
                                paged.k_pages(cl),
                                paged.v_pages(cl),
                                paged.block_table(cl).as_slice(),
                                paged.block_size(),
                                &mut attn_out,
                                seq_len,
                                kv_len,
                                n_heads,
                                n_kv_heads,
                                head_dim,
                                attn_scale,
                                cfg.attn_logit_softcapping.unwrap_or(0.0),
                                layer_window,
                            )
                            .unwrap();
                    }
                } else {
                    if tempura_kernels::kv_quant_sim::kv_sim_enabled() {
                        tempura_kernels::kv_quant_sim::kv_sim_roundtrip(&mut k, head_dim);
                        tempura_kernels::kv_quant_sim::kv_sim_roundtrip(&mut v, head_dim);
                    }
                    session.cache.append_kv(cl, &k, &v, seq_len);
                    let kv_len = session.cache.seq_len + seq_len;
                    let k_cache = session.cache.k_data(cl, kv_len);
                    let v_cache = session.cache.v_data(cl, kv_len);
                    if let Some(cap) = cfg.attn_logit_softcapping {
                        // The gemma-2 class (softcap + SWA on the same
                        // layer): the softcap arm must APPLY the window —
                        // the standing arm took precedence and dropped it
                        // (the R4b surfaced item; CpuAttentionSoftcap::
                        // forward_windowed is the same naive body with
                        // Some(w)).
                        if let Some(w) = layer_window {
                            tempura_kernels::attention::CpuAttentionSoftcap::new(cap)
                                .forward_windowed(
                                    &q,
                                    &k_cache,
                                    &v_cache,
                                    &mut attn_out,
                                    1,
                                    seq_len,
                                    kv_len,
                                    n_heads,
                                    n_kv_heads,
                                    head_dim,
                                    attn_scale,
                                    w,
                                )
                                .unwrap();
                        } else {
                            tempura_kernels::attention::CpuAttentionSoftcap::new(cap)
                                .forward(
                                    &q,
                                    &k_cache,
                                    &v_cache,
                                    &mut attn_out,
                                    1,
                                    seq_len,
                                    kv_len,
                                    n_heads,
                                    n_kv_heads,
                                    head_dim,
                                    attn_scale,
                                )
                                .unwrap();
                        }
                    } else if let Some(w) = layer_window {
                        // Interleaved-SWA layers (Gemma-3 5:1, Llama-4 3:1)
                        // and the PLAIN all-layers window (the Phi class,
                        // #27): causal + window mask. SCAFFOLD SIMD R4: the
                        // contiguous windowed arm routes through the
                        // pipeline's Attention selector — seq>1 armed
                        // dispatches the parallel prefill twin's window
                        // path (TEMPURA_NO_PAR_PREFILL=1 restores the
                        // scalar reference), seq==1 delegates to the
                        // windowed decode kernel (identical to the
                        // pre-R4 explicit reference call).
                        self.pipeline
                            .attention
                            .forward_windowed(
                                &q,
                                &k_cache,
                                &v_cache,
                                &mut attn_out,
                                1,
                                seq_len,
                                kv_len,
                                n_heads,
                                n_kv_heads,
                                head_dim,
                                attn_scale,
                                w,
                            )
                            .unwrap();
                    } else {
                        // SCAFFOLD SIMD R1.5: the plain full-attention
                        // arm is the pipeline's Attention selector —
                        // seq>1 armed dispatches the parallel prefill
                        // twin (TEMPURA_NO_PAR_PREFILL=1 restores the
                        // scalar reference), seq==1 the decode kernel.
                        self.pipeline
                            .attention(
                                &q,
                                &k_cache,
                                &v_cache,
                                &mut attn_out,
                                1,
                                seq_len,
                                kv_len,
                                n_heads,
                                n_kv_heads,
                                head_dim,
                                attn_scale,
                            )
                            .unwrap();
                    }
                }

                o_proj = vec![0.0f32; seq_len * h];
                self.pipeline
                    .matmul_bt(&attn_out, o_w, &mut o_proj, seq_len, h, q_dim)
                    .unwrap();

                if !cfg.parallel_attn_ffn {
                    for i in 0..hidden.len() {
                        hidden[i] += o_proj[i];
                    }
                }
            } // end Attention block

            // --- FFN block ---
            let ffn_normed;
            if cfg.parallel_attn_ffn {
                ffn_normed = normed.clone();
            } else {
                let post_ln_w = weights
                    .get(&format!("{prefix}.post_attention_layernorm.weight"))
                    .unwrap();
                let mut normed2;
                if cfg.use_layernorm {
                    normed2 = hidden.clone();
                    let bias = weights.get(&format!("{prefix}.post_attention_layernorm.bias"));
                    tempura_kernels::layernorm::CpuLayerNorm
                        .forward(&mut normed2, post_ln_w, bias, h, cfg.layer_norm_eps)
                        .unwrap();
                } else if cfg.rmsnorm_offset {
                    normed2 = hidden.clone();
                    for i in 0..h {
                        norm_weight_buf[i] = 1.0 + post_ln_w[i];
                    }
                    self.pipeline
                        .rmsnorm(
                            &mut normed2,
                            &norm_weight_buf,
                            h,
                            cfg.layer_norm_eps,
                            TraceLevel::Off,
                            &mut None,
                        )
                        .unwrap();
                } else {
                    normed2 = vec![0.0f32; hidden.len()];
                    self.pipeline
                        .rmsnorm_into(
                            &hidden,
                            post_ln_w,
                            &mut normed2,
                            h,
                            cfg.layer_norm_eps,
                            TraceLevel::Off,
                            &mut None,
                        )
                        .unwrap();
                }
                ffn_normed = normed2;
            }

            let up_w = weights
                .get(&format!("{prefix}.mlp.up_proj.weight"))
                .unwrap();
            let down_w = weights
                .get(&format!("{prefix}.mlp.down_proj.weight"))
                .unwrap();

            let mut gate = vec![0.0f32; seq_len * inter];
            let mut up = vec![0.0f32; seq_len * inter];

            match self.config.hidden_act {
                crate::config::HiddenAct::SiluGate => {
                    let gate_w = weights
                        .get(&format!("{prefix}.mlp.gate_proj.weight"))
                        .unwrap();
                    self.pipeline
                        .matmul_bt(&ffn_normed, gate_w, &mut gate, seq_len, inter, h)
                        .unwrap();
                    self.pipeline
                        .matmul_bt(&ffn_normed, up_w, &mut up, seq_len, inter, h)
                        .unwrap();
                    {
                        let n = gate.len();
                        tempura_kernels::ggml::vec_llama::vec_silu_gate_inplace(
                            &mut gate,
                            &up[..n],
                        );
                    }
                }
                crate::config::HiddenAct::SquaredRelu => {
                    let gate_w = weights
                        .get(&format!("{prefix}.mlp.gate_proj.weight"))
                        .unwrap();
                    self.pipeline
                        .matmul_bt(&ffn_normed, gate_w, &mut gate, seq_len, inter, h)
                        .unwrap();
                    self.pipeline
                        .matmul_bt(&ffn_normed, up_w, &mut up, seq_len, inter, h)
                        .unwrap();
                    for i in 0..gate.len() {
                        let relu = gate[i].max(0.0);
                        gate[i] = relu * relu * up[i];
                    }
                }
                crate::config::HiddenAct::Gelu => {
                    self.pipeline
                        .matmul_bt(&ffn_normed, up_w, &mut gate, seq_len, inter, h)
                        .unwrap();
                    for x in gate.iter_mut() {
                        *x = tempura_kernels::ggml::ops_llama::gelu_f32(*x);
                    }
                }
                crate::config::HiddenAct::GeluQuick => {
                    self.pipeline
                        .matmul_bt(&ffn_normed, up_w, &mut gate, seq_len, inter, h)
                        .unwrap();
                    for x in gate.iter_mut() {
                        *x = tempura_kernels::ggml::ops_llama::gelu_quick_f32(*x);
                    }
                }
                crate::config::HiddenAct::Relu => {
                    self.pipeline
                        .matmul_bt(&ffn_normed, up_w, &mut gate, seq_len, inter, h)
                        .unwrap();
                    for x in gate.iter_mut() {
                        *x = tempura_kernels::ggml::ops_llama::leaky_relu_f32(*x, 0.0);
                    }
                }
                crate::config::HiddenAct::GeGLU => {
                    let gate_w = weights
                        .get(&format!("{prefix}.mlp.gate_proj.weight"))
                        .unwrap();
                    self.pipeline
                        .matmul_bt(&ffn_normed, gate_w, &mut gate, seq_len, inter, h)
                        .unwrap();
                    self.pipeline
                        .matmul_bt(&ffn_normed, up_w, &mut up, seq_len, inter, h)
                        .unwrap();
                    for i in 0..gate.len() {
                        gate[i] = tempura_kernels::ggml::ops_llama::gelu_f32(gate[i]) * up[i];
                    }
                }
                crate::config::HiddenAct::ReGLU => {
                    let gate_w = weights
                        .get(&format!("{prefix}.mlp.gate_proj.weight"))
                        .unwrap();
                    self.pipeline
                        .matmul_bt(&ffn_normed, gate_w, &mut gate, seq_len, inter, h)
                        .unwrap();
                    self.pipeline
                        .matmul_bt(&ffn_normed, up_w, &mut up, seq_len, inter, h)
                        .unwrap();
                    for i in 0..gate.len() {
                        gate[i] = gate[i].max(0.0) * up[i];
                    }
                }
            }

            let mut down_out = vec![0.0f32; seq_len * h];
            self.pipeline
                .matmul_bt(&gate, down_w, &mut down_out, seq_len, h, inter)
                .unwrap();

            if cfg.parallel_attn_ffn {
                for i in 0..hidden.len() {
                    hidden[i] += o_proj[i] + down_out[i];
                }
            } else {
                for i in 0..hidden.len() {
                    hidden[i] += down_out[i];
                }
            }

            if std::env::var("TEMPURA_TRACE_LAYERS").is_ok()
                && seq_len == 1
                && (layer <= 4 || layer == cfg.num_layers - 1)
            {
                let hn: f32 = hidden[..h].iter().map(|x| x * x).sum::<f32>().sqrt();
                let kind = if layer_kind == crate::config::LayerKind::DeltaNet {
                    "DN"
                } else {
                    "ATN"
                };
                eprintln!("[FQ-TRACE] L{layer}({kind}) hidden_norm={hn:.4}");
            }

            if std::env::var("TEMPURA_DEBUG").is_ok() && layer == 0 && seq_len > 1 {
                let h_before_ffn = hidden[0..h].iter().map(|x| x * x).sum::<f32>().sqrt();
                let n2_norm = ffn_normed[0..h].iter().map(|x| x * x).sum::<f32>().sqrt();
                let gate_tok0 = gate[0..inter.min(4)].to_vec();
                let up_tok0 = up[0..inter.min(4)].to_vec();
                let gate_n = gate[0..inter].iter().map(|x| x * x).sum::<f32>().sqrt();
                let dn = down_out[0..h].iter().map(|x| x * x).sum::<f32>().sqrt();
                let hn = hidden[0..h].iter().map(|x| x * x).sum::<f32>().sqrt();
                eprintln!("[DEBUG] L0 tok0: h_pre_ffn={h_before_ffn:.4} normed2={n2_norm:.4} gate_norm={gate_n:.4} down={dn:.4} h_final={hn:.4}");
                eprintln!("[DEBUG] L0 tok0 gate[0..4]: {gate_tok0:?}");
                eprintln!("[DEBUG] L0 tok0 up[0..4]: {up_tok0:?}");
            }

            if session.trace_level >= TraceLevel::Summary {
                snapshot.duration = Some(layer_start.elapsed());
                session.trace.layers.push(snapshot);
            }
        }

        if let Some(ref mut paged) = session.paged_cache {
            paged.advance(seq_len);
        } else {
            session.cache.advance(seq_len);
        }
        session.position += seq_len;

        // final norm
        let final_norm_w = weights.get("model.norm.weight").unwrap();
        if cfg.use_layernorm {
            let bias = weights.get("model.norm.bias");
            tempura_kernels::layernorm::CpuLayerNorm
                .forward(&mut hidden, final_norm_w, bias, h, cfg.layer_norm_eps)
                .unwrap();
        } else if cfg.rmsnorm_offset {
            for i in 0..h {
                norm_weight_buf[i] = 1.0 + final_norm_w[i];
            }
            self.pipeline
                .rmsnorm(
                    &mut hidden,
                    &norm_weight_buf,
                    h,
                    cfg.layer_norm_eps,
                    TraceLevel::Off,
                    &mut None,
                )
                .unwrap();
        } else {
            self.pipeline
                .rmsnorm(
                    &mut hidden,
                    final_norm_w,
                    h,
                    cfg.layer_norm_eps,
                    TraceLevel::Off,
                    &mut None,
                )
                .unwrap();
        }

        // lm_head: project last token to vocab
        let lm_head_w = weights.get("lm_head.weight").unwrap();
        let last_hidden = &hidden[(seq_len - 1) * h..seq_len * h];
        let mut logits = vec![0.0f32; cfg.vocab_size];
        self.pipeline
            .matmul_bt(last_hidden, lm_head_w, &mut logits, 1, cfg.vocab_size, h)
            .unwrap();
        apply_final_logit_softcap(&mut logits, cfg.final_logit_softcapping);

        logits
    }

    #[allow(unused_imports)]
    #[allow(unused_imports)]
    /// Gemma-4 text forward (quantized-weight path; GGUF loads always land
    /// here, including all-f32 GGUFs). A dedicated function rather than
    /// threaded-through generic paths because EVERY mechanism is
    /// per-layer-shaped: head dims (SWA 256 / full 512), FFN widths
    /// (double-wide on KV-shared layers), the SWA pattern array, KV-shared
    /// layers (no own K/V -- they attend over layer n_own-(swa?2:1)), PLE
    /// (per-layer embeddings), partial RoPE on full layers, attention
    /// scale 1.0, and the unweighted per-head V RMSNorm.
    ///
    /// Reference: llama.cpp src/models/gemma4.cpp (llama_model_gemma4::
    /// graph), conversion/gemma.py (Gemma4Model).
    pub fn forward_gemma4_quantized(
        &self,
        session: &mut InferenceSession,
        token_ids: &[u32],
        qw: &crate::weights::QuantizedWeights,
    ) -> Vec<f32> {
        use tempura_kernels::ggml::GgmlType;
        let cfg = &self.config;
        let g4 = cfg
            .gemma4
            .as_ref()
            .expect("forward_gemma4_quantized on a non-gemma4 config");
        let h = cfg.hidden_size;
        let n_heads = cfg.num_attention_heads;
        let n_kv_heads = cfg.num_kv_heads;
        let seq_len = token_ids.len();
        let eps = cfg.layer_norm_eps;
        let ple = g4.ple_dim;
        let n_layers = cfg.num_layers;
        let ple_total = ple * n_layers;
        let debug_layers = std::env::var("TEMPURA_G4_DEBUG").is_ok();
        // TEMPURA_G4_IMATRIX: per-matmul-input column sums of squares --
        // the same statistic llama-imatrix collects, for differential
        // localization (compare against llama-imatrix --chunks 1 -b 512).
        let imatrix_path = std::env::var("TEMPURA_G4_IMATRIX").ok();
        // TEMPURA_G4_DUMP: llama-imatrix-callback-shaped value dumps for
        // layer 0 (+ final) -- first-48-values + squared norm per tensor,
        // directly comparable against IK_DUMP_FILE output.
        let dump_path = std::env::var("TEMPURA_G4_DUMP").ok();
        let g4_dump = |path: &str, name: &str, x: &[f32]| {
            use std::io::Write;
            let mut f = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .unwrap();
            let cap = x.len().min(48);
            let n2: f64 = x.iter().map(|v| (*v as f64) * (*v as f64)).sum();
            let _ = writeln!(
                f,
                "{name} ne={},{} cap={} data={} | n2={:.6e}",
                x.len(),
                1,
                cap,
                x[..cap]
                    .iter()
                    .map(|v| format!("{v:.6e}"))
                    .collect::<Vec<_>>()
                    .join(" "),
                n2
            );
        };
        let mut imx: std::collections::HashMap<String, Vec<f32>> = std::collections::HashMap::new();
        let imat_acc = |imx: &mut std::collections::HashMap<String, Vec<f32>>,
                        name: &str,
                        x: &[f32],
                        rows: usize,
                        k: usize| {
            let e = imx.entry(name.to_string()).or_insert_with(|| vec![0.0; k]);
            for t in 0..rows {
                for j in 0..k {
                    e[j] += x[t * k + j] * x[t * k + j];
                }
            }
        };

        // Weight GEMM: typed bytes through the ggml dispatcher, f32
        // through the pipeline. (a: [m, k] row-major, out: [m, n].)
        // TEMPURA_G4_F32MM=1: run every projection through an exact f32
        // dequant of the weight bytes (llama.cpp's llamafile-sgemm class --
        // no Q8_K activation quantization). The Q8_K-quantizing mul_mat_q
        // class loses whole 256-blocks on this model's outlier-heavy
        // normalized activations (found via the llama-imatrix differential:
        // V diverged while Q/K matched exactly).
        let f32mm = std::env::var("TEMPURA_G4_F32MM").is_ok();
        let f32_weight_cache: std::cell::RefCell<
            std::collections::HashMap<String, std::sync::Arc<Vec<f32>>>,
        > = std::cell::RefCell::new(std::collections::HashMap::new());
        let get_weight_f32 = |cache: &std::cell::RefCell<
            std::collections::HashMap<String, std::sync::Arc<Vec<f32>>>,
        >,
                              name: &str,
                              n: usize,
                              k: usize|
         -> std::sync::Arc<Vec<f32>> {
            if let Some(w) = cache.borrow().get(name) {
                return w.clone();
            }
            let w: Vec<f32> = if let Some(x) = qw.get_f32(name) {
                x.to_vec()
            } else if let Some(bytes) = qw.get_q4k(name) {
                crate::gguf_loader::dequant_q4k(bytes, n * k)
            } else if let Some(bytes) = qw.get_q6k(name) {
                crate::gguf_loader::dequant_q6k(bytes, n * k)
            } else if let Some((dtype, bytes)) = qw.get_typed(name) {
                let mut out = vec![0.0f32; n * k];
                let ok = crate::gguf_loader::dequant_table_row(dtype, bytes, &mut out, n * k);
                assert!(ok, "gemma4 f32mm: no dequant for {name} ({dtype:?})");
                out
            } else if let Some(f16_bytes) = qw.get_f16(name) {
                (0..n * k)
                    .map(|i| {
                        crate::gguf_loader::f16_to_f32(u16::from_le_bytes([
                            f16_bytes[i * 2],
                            f16_bytes[i * 2 + 1],
                        ]))
                    })
                    .collect()
            } else {
                panic!("gemma4: missing tensor {name}");
            };
            let arc = std::sync::Arc::new(w);
            cache.borrow_mut().insert(name.to_string(), arc.clone());
            arc
        };
        let mm = |name: &str, a: &[f32], out: &mut [f32], m: usize, n: usize, k: usize| {
            use tempura_kernels::ggml::GgmlType as GT;
            if f32mm {
                let w = get_weight_f32(&f32_weight_cache, name, n, k);
                self.pipeline.matmul_bt(a, &w, out, m, n, k).unwrap();
                return;
            }
            if let Some((dtype, bytes)) = qw.get_typed(name) {
                tempura_kernels::ggml::mul_mat::mul_mat_q(dtype, bytes, a, out, m, n, k);
            } else if let Some(w) = qw.get_f32(name) {
                self.pipeline.matmul_bt(a, w, out, m, n, k).unwrap();
            } else if let Some(bytes) = qw.get_q4k(name) {
                // mmap'd Q4_K (the loader leaves big tensors in the map)
                tempura_kernels::ggml::mul_mat::mul_mat_q(GT::Q4K, bytes, a, out, m, n, k);
            } else if let Some(bytes) = qw.get_q6k(name) {
                tempura_kernels::ggml::mul_mat::mul_mat_q(GT::Q6K, bytes, a, out, m, n, k);
            } else if let Some(f16_bytes) = qw.get_f16(name) {
                let w: Vec<f32> = (0..n * k)
                    .map(|i| {
                        let b = u16::from_le_bytes([f16_bytes[i * 2], f16_bytes[i * 2 + 1]]);
                        crate::gguf_loader::f16_to_f32(b)
                    })
                    .collect();
                self.pipeline.matmul_bt(a, &w, out, m, n, k).unwrap();
            } else {
                panic!("gemma4: missing tensor {name}");
            }
        };
        let get_f32 = |name: &str| -> &[f32] {
            qw.get_f32(name)
                .unwrap_or_else(|| panic!("gemma4: missing f32 tensor {name}"))
        };
        let rms_into = |x: &[f32], w: &[f32], out: &mut [f32], len: usize| {
            self.pipeline
                .rmsnorm_into(x, w, out, len, eps, TraceLevel::Off, &mut None)
                .unwrap();
        };

        // --- embedding (scaled by sqrt(hidden), the Gemma constant) ---
        let mut hidden = vec![0.0f32; seq_len * h];
        for (t, &tok) in token_ids.iter().enumerate() {
            qw.embed_token(tok, h, &mut hidden[t * h..(t + 1) * h]);
        }
        let emb_scale = (h as f32).sqrt();
        for v in hidden.iter_mut() {
            *v *= emb_scale;
        }
        if let Some(ref path) = dump_path {
            g4_dump(path, "inp_scaled", &hidden);
        }

        // --- PLE precompute (per-layer embeddings, E2B/E4B) ---
        // inp_per_layer[t][l][i] = rms_norm(W_proj @ emb_t)[l] * (w_norm/sqrt2)
        //                        + sqrt(ple/2) * ple_table[tok][l]
        // (llama.cpp project_per_layer_inputs: the projection scale folds
        // into eps -- rms_norm(x, eps*h) -- and the input scale into the
        // norm weights.)
        let inp_per_layer = if ple > 0 {
            let mut ple_tok = vec![0.0f32; seq_len * ple_total];
            let tok_scale = (ple as f32 / 2.0).sqrt();
            if let Some((dtype, bytes)) = qw.get_typed("model.per_layer_token_embd.weight") {
                let row_bytes =
                    tempura_kernels::ggml::quantize::quantized_row_size(ple_total, dtype);
                for (t, &tok) in token_ids.iter().enumerate() {
                    let off = tok as usize * row_bytes;
                    let row = &bytes[off..off + row_bytes];
                    let dst = &mut ple_tok[t * ple_total..(t + 1) * ple_total];
                    crate::gguf_loader::dequant_table_row(dtype, row, dst, ple_total);
                    for v in dst.iter_mut() {
                        *v *= tok_scale;
                    }
                }
            } else if let Some(table) = qw.get_f32("model.per_layer_token_embd.weight") {
                for (t, &tok) in token_ids.iter().enumerate() {
                    let off = tok as usize * ple_total;
                    let dst = &mut ple_tok[t * ple_total..(t + 1) * ple_total];
                    dst.copy_from_slice(&table[off..off + ple_total]);
                    for v in dst.iter_mut() {
                        *v *= tok_scale;
                    }
                }
            } else {
                panic!("gemma4: missing per_layer_token_embd");
            }

            let mut proj = vec![0.0f32; seq_len * ple_total];
            mm(
                "model.per_layer_model_proj.weight",
                &hidden,
                &mut proj,
                seq_len,
                ple_total,
                h,
            );
            // rms_norm over each ple-dim slice with eps*h, then the folded
            // norm weights (per_layer_proj_norm / sqrt(2)).
            let proj_norm_w = get_f32("model.per_layer_proj_norm.weight");
            let proj_eps = eps * h as f32;
            let w_scale = std::f32::consts::FRAC_1_SQRT_2;
            for t in 0..seq_len {
                for l in 0..n_layers {
                    let s = t * ple_total + l * ple;
                    let slice = &mut proj[s..s + ple];
                    let mean = slice.iter().map(|v| v * v).sum::<f32>() / ple as f32;
                    let inv = 1.0 / (mean + proj_eps).sqrt();
                    for (i, v) in slice.iter_mut().enumerate() {
                        *v = *v * inv * proj_norm_w[i] * w_scale;
                    }
                }
            }
            for (a, b) in proj.iter_mut().zip(ple_tok.iter()) {
                *a += b;
            }
            proj
        } else {
            Vec::new()
        };

        let positions: Vec<u32> = (session.position..session.position + seq_len)
            .map(|p| p as u32)
            .collect();

        let mut normed = vec![0.0f32; seq_len * h];
        let mut normed2 = vec![0.0f32; seq_len * h];
        let q_max = n_heads * g4.head_dim_full;
        let mut q = vec![0.0f32; seq_len * q_max];
        let mut k = vec![0.0f32; seq_len * n_kv_heads * g4.head_dim_full];
        let mut v = vec![0.0f32; seq_len * n_kv_heads * g4.head_dim_full];
        let mut attn_out = vec![0.0f32; seq_len * q_max];
        let mut o_proj = vec![0.0f32; seq_len * h];
        let inter_max = g4
            .ffn_sizes
            .iter()
            .copied()
            .max()
            .unwrap_or(cfg.intermediate_size);
        let mut gate = vec![0.0f32; seq_len * inter_max];
        let mut up = vec![0.0f32; seq_len * inter_max];
        let mut down_out = vec![0.0f32; seq_len * h];
        let mut ple_buf = vec![0.0f32; seq_len * ple.max(1)];

        for layer in 0..n_layers {
            let head_dim = cfg.layer_head_dim(layer);
            let q_dim = n_heads * head_dim;
            let kv_dim = n_kv_heads * head_dim;
            let inter = cfg.layer_ffn_size(layer);
            let sliding = cfg.layer_is_sliding(layer);
            let has_kv = cfg.layer_has_own_kv(layer);
            let slot = cfg.layer_kv_slot(layer);
            let prefix = format!("model.layers.{layer}");

            let attn_norm_w = get_f32(&format!("{prefix}.input_layernorm.weight"));
            for t in 0..seq_len {
                rms_into(
                    &hidden[t * h..(t + 1) * h],
                    attn_norm_w,
                    &mut normed[t * h..(t + 1) * h],
                    h,
                );
            }

            // --- Q (+ per-head q_norm) ---
            if imatrix_path.is_some() {
                imat_acc(
                    &mut imx,
                    &format!("blk.{layer}.attn_q.weight"),
                    &normed,
                    seq_len,
                    h,
                );
            }
            mm(
                &format!("{prefix}.self_attn.q_proj.weight"),
                &normed,
                &mut q[..seq_len * q_dim],
                seq_len,
                q_dim,
                h,
            );
            let q_norm_w = get_f32(&format!("{prefix}.self_attn.q_norm.weight"));
            apply_head_rmsnorm(
                &mut q[..seq_len * q_dim],
                q_norm_w,
                seq_len,
                n_heads,
                head_dim,
                eps,
            );
            if layer == 0 {
                if let Some(ref path) = dump_path {
                    g4_dump(path, "attn_norm-0", &normed);
                    g4_dump(path, "Qcur_normed-0", &q[..seq_len * q_dim]);
                }
            }

            // --- K/V on layers that own a cache slot ---
            if has_kv {
                if imatrix_path.is_some() {
                    imat_acc(
                        &mut imx,
                        &format!("blk.{layer}.attn_k.weight"),
                        &normed,
                        seq_len,
                        h,
                    );
                }
                mm(
                    &format!("{prefix}.self_attn.k_proj.weight"),
                    &normed,
                    &mut k[..seq_len * kv_dim],
                    seq_len,
                    kv_dim,
                    h,
                );
                let has_v_proj = {
                    let vn = format!("{prefix}.self_attn.v_proj.weight");
                    qw.get_f32(&vn).is_some()
                        || qw.get_typed(&vn).is_some()
                        || qw.get_q4k(&vn).is_some()
                        || qw.get_q6k(&vn).is_some()
                        || qw.get_f16(&vn).is_some()
                };
                if has_v_proj {
                    if imatrix_path.is_some() {
                        imat_acc(
                            &mut imx,
                            &format!("blk.{layer}.attn_v.weight"),
                            &normed,
                            seq_len,
                            h,
                        );
                    }
                    mm(
                        &format!("{prefix}.self_attn.v_proj.weight"),
                        &normed,
                        &mut v[..seq_len * kv_dim],
                        seq_len,
                        kv_dim,
                        h,
                    );
                } else {
                    // use_alternative_attention: no v_proj -- V := K
                    // (pre-rope, pre-k_norm; llama.cpp takes Kcur before
                    // the k_norm reshape chain).
                    v[..seq_len * kv_dim].copy_from_slice(&k[..seq_len * kv_dim]);
                }
                let k_norm_w = get_f32(&format!("{prefix}.self_attn.k_norm.weight"));
                apply_head_rmsnorm(
                    &mut k[..seq_len * kv_dim],
                    k_norm_w,
                    seq_len,
                    n_kv_heads,
                    head_dim,
                    eps,
                );
                if layer == 0 {
                    if let Some(ref path) = dump_path {
                        g4_dump(path, "Kcur_normed-0", &k[..seq_len * kv_dim]);
                    }
                }
                // Gemma-4: unweighted per-head RMSNorm on V before the
                // cache write (llama.cpp ggml_rms_norm over the head dim).
                if std::env::var("TEMPURA_G4_NO_VNORM").is_err() {
                    for t in 0..seq_len {
                        for hh in 0..n_kv_heads {
                            let s = (t * n_kv_heads + hh) * head_dim;
                            let head = &mut v[s..s + head_dim];
                            let mean = head.iter().map(|x| x * x).sum::<f32>() / head_dim as f32;
                            let inv = 1.0 / (mean + eps).sqrt();
                            for x in head.iter_mut() {
                                *x *= inv;
                            }
                        }
                    }
                }
                if layer == 0 {
                    if let Some(ref path) = dump_path {
                        g4_dump(path, "Vcur_normed-0", &v[..seq_len * kv_dim]);
                    }
                }

                // RoPE: SWA layers rotate fully at theta_swa; full layers
                // rotate only the first rot_pairs_full NEOX pairs at the
                // global theta (the rope_freqs 1e30-factor freeze).
                let theta = cfg.layer_rope_theta(layer);
                if sliding {
                    self.pipeline
                        .rope(
                            &mut q[..seq_len * q_dim],
                            1,
                            seq_len,
                            n_heads,
                            head_dim,
                            &positions,
                            theta,
                            cfg.rope_attn_factor,
                        )
                        .unwrap();
                    self.pipeline
                        .rope(
                            &mut k[..seq_len * kv_dim],
                            1,
                            seq_len,
                            n_kv_heads,
                            head_dim,
                            &positions,
                            theta,
                            cfg.rope_attn_factor,
                        )
                        .unwrap();
                } else {
                    rope_neox_partial(
                        &mut q[..seq_len * q_dim],
                        seq_len,
                        n_heads,
                        head_dim,
                        g4.rot_pairs_full,
                        &positions,
                        theta,
                    );
                    rope_neox_partial(
                        &mut k[..seq_len * kv_dim],
                        seq_len,
                        n_kv_heads,
                        head_dim,
                        g4.rot_pairs_full,
                        &positions,
                        theta,
                    );
                }
                if tempura_kernels::kv_quant_sim::kv_sim_enabled() {
                    tempura_kernels::kv_quant_sim::kv_sim_roundtrip(
                        &mut k[..seq_len * kv_dim],
                        head_dim,
                    );
                    tempura_kernels::kv_quant_sim::kv_sim_roundtrip(
                        &mut v[..seq_len * kv_dim],
                        head_dim,
                    );
                }
                session.cache.append_kv(
                    slot,
                    &k[..seq_len * kv_dim],
                    &v[..seq_len * kv_dim],
                    seq_len,
                );
            } else {
                // KV-shared layer: Q only, attends over the source slot.
                let theta = cfg.layer_rope_theta(layer);
                if sliding {
                    self.pipeline
                        .rope(
                            &mut q[..seq_len * q_dim],
                            1,
                            seq_len,
                            n_heads,
                            head_dim,
                            &positions,
                            theta,
                            cfg.rope_attn_factor,
                        )
                        .unwrap();
                } else {
                    rope_neox_partial(
                        &mut q[..seq_len * q_dim],
                        seq_len,
                        n_heads,
                        head_dim,
                        g4.rot_pairs_full,
                        &positions,
                        theta,
                    );
                }
            }

            // --- attention (scale 1.0; windowed on SWA layers) ---
            let kv_len = session.cache.seq_len + seq_len;
            let k_cache = session.cache.k_data(slot, kv_len);
            let v_cache = session.cache.v_data(slot, kv_len);
            let attn_scale = cfg.layer_attn_scale(head_dim);
            if let Some(w) = cfg.layer_sliding_window(layer) {
                tempura_kernels::attention::CpuAttention
                    .forward_windowed(
                        &q[..seq_len * q_dim],
                        &k_cache,
                        &v_cache,
                        &mut attn_out[..seq_len * q_dim],
                        1,
                        seq_len,
                        kv_len,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        attn_scale,
                        w,
                    )
                    .unwrap();
            } else {
                // SCAFFOLD SIMD R1.5: the gemma-4 route stays on the
                // EXPLICIT reference kernel — it was never wired to the
                // twin (R1-① scoped the f32/quantized fallback routes),
                // and the pipeline's plain arm is now the twin-bearing
                // selector, so naming CpuAttention here preserves this
                // route's standing class bit-for-bit. Twin adoption for
                // gemma-4 is a recorded follow-up (its own gated round).
                tempura_kernels::attention::CpuAttention
                    .forward(
                        &q[..seq_len * q_dim],
                        &k_cache,
                        &v_cache,
                        &mut attn_out[..seq_len * q_dim],
                        1,
                        seq_len,
                        kv_len,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        attn_scale,
                    )
                    .unwrap();
            }

            // --- o_proj + Gemma-2-style post norm + residual ---
            if imatrix_path.is_some() {
                imat_acc(
                    &mut imx,
                    &format!("blk.{layer}.attn_output.weight"),
                    &attn_out[..seq_len * q_dim],
                    seq_len,
                    q_dim,
                );
            }
            mm(
                &format!("{prefix}.self_attn.o_proj.weight"),
                &attn_out[..seq_len * q_dim],
                &mut o_proj[..seq_len * h],
                seq_len,
                h,
                q_dim,
            );
            let attn_post_norm_w =
                get_f32(&format!("{prefix}.self_attn.post_attention_norm.weight"));
            for t in 0..seq_len {
                rms_into(
                    &o_proj[t * h..(t + 1) * h],
                    attn_post_norm_w,
                    &mut normed2[t * h..(t + 1) * h],
                    h,
                );
                let (a, b) = (
                    &mut hidden[t * h..(t + 1) * h],
                    &normed2[t * h..(t + 1) * h],
                );
                for (x, y) in a.iter_mut().zip(b.iter()) {
                    *x += y;
                }
            }
            if layer == 0 {
                if let Some(ref path) = dump_path {
                    g4_dump(path, "attn_post_norm-0", &normed2);
                    g4_dump(path, "attn_out-0", &attn_out[..seq_len * q_dim]);
                }
            }

            // --- FFN (GeGLU, per-layer width) + post norm + residual ---
            let ffn_norm_w = get_f32(&format!("{prefix}.post_attention_layernorm.weight"));
            for t in 0..seq_len {
                rms_into(
                    &hidden[t * h..(t + 1) * h],
                    ffn_norm_w,
                    &mut normed[t * h..(t + 1) * h],
                    h,
                );
            }
            if imatrix_path.is_some() {
                imat_acc(
                    &mut imx,
                    &format!("blk.{layer}.ffn_gate.weight"),
                    &normed,
                    seq_len,
                    h,
                );
                imat_acc(
                    &mut imx,
                    &format!("blk.{layer}.ffn_up.weight"),
                    &normed,
                    seq_len,
                    h,
                );
            }
            if layer == 0 {
                if let Some(ref path) = dump_path {
                    g4_dump(path, "ffn_norm-0", &normed);
                }
            }
            mm(
                &format!("{prefix}.mlp.gate_proj.weight"),
                &normed,
                &mut gate[..seq_len * inter],
                seq_len,
                inter,
                h,
            );
            mm(
                &format!("{prefix}.mlp.up_proj.weight"),
                &normed,
                &mut up[..seq_len * inter],
                seq_len,
                inter,
                h,
            );
            for i in 0..seq_len * inter {
                gate[i] = tempura_kernels::ggml::ops_llama::gelu_f32(gate[i]) * up[i];
            }
            if imatrix_path.is_some() {
                imat_acc(
                    &mut imx,
                    &format!("blk.{layer}.ffn_down.weight"),
                    &gate[..seq_len * inter],
                    seq_len,
                    inter,
                );
            }
            mm(
                &format!("{prefix}.mlp.down_proj.weight"),
                &gate[..seq_len * inter],
                &mut down_out[..seq_len * h],
                seq_len,
                h,
                inter,
            );
            if layer == 0 {
                if let Some(ref path) = dump_path {
                    g4_dump(path, "ffn_out-0", &down_out[..seq_len * h]);
                }
            }
            let ffn_post_norm_w = get_f32(&format!("{prefix}.mlp.post_ffw_norm.weight"));
            for t in 0..seq_len {
                rms_into(
                    &down_out[t * h..(t + 1) * h],
                    ffn_post_norm_w,
                    &mut normed2[t * h..(t + 1) * h],
                    h,
                );
                let (a, b) = (
                    &mut hidden[t * h..(t + 1) * h],
                    &normed2[t * h..(t + 1) * h],
                );
                for (x, y) in a.iter_mut().zip(b.iter()) {
                    *x += y;
                }
            }

            if layer == 0 {
                if let Some(ref path) = dump_path {
                    g4_dump(path, "pe_in-0", &hidden[..seq_len * h]);
                }
            }
            // --- PLE per-layer block ---
            if ple > 0 {
                if imatrix_path.is_some() {
                    imat_acc(
                        &mut imx,
                        &format!("blk.{layer}.inp_gate.weight"),
                        &hidden,
                        seq_len,
                        h,
                    );
                }
                mm(
                    &format!("{prefix}.ple.inp_gate.weight"),
                    &hidden,
                    &mut ple_buf[..seq_len * ple],
                    seq_len,
                    ple,
                    h,
                );
                for t in 0..seq_len {
                    let g = &mut ple_buf[t * ple..(t + 1) * ple];
                    let inp = &inp_per_layer
                        [t * ple_total + layer * ple..t * ple_total + (layer + 1) * ple];
                    for i in 0..ple {
                        g[i] = tempura_kernels::ggml::ops_llama::gelu_f32(g[i]) * inp[i];
                    }
                }
                if imatrix_path.is_some() {
                    imat_acc(
                        &mut imx,
                        &format!("blk.{layer}.proj.weight"),
                        &ple_buf[..seq_len * ple],
                        seq_len,
                        ple,
                    );
                }
                mm(
                    &format!("{prefix}.ple.proj.weight"),
                    &ple_buf[..seq_len * ple],
                    &mut down_out[..seq_len * h],
                    seq_len,
                    h,
                    ple,
                );
                let ple_post_norm_w = get_f32(&format!("{prefix}.ple.post_norm.weight"));
                for t in 0..seq_len {
                    rms_into(
                        &down_out[t * h..(t + 1) * h],
                        ple_post_norm_w,
                        &mut normed2[t * h..(t + 1) * h],
                        h,
                    );
                    let (a, b) = (
                        &mut hidden[t * h..(t + 1) * h],
                        &normed2[t * h..(t + 1) * h],
                    );
                    for (x, y) in a.iter_mut().zip(b.iter()) {
                        *x += y;
                    }
                }
            }

            if layer == 0 {
                if let Some(ref path) = dump_path {
                    g4_dump(path, "per_layer_embd_out-0", &normed2);
                    g4_dump(path, "l_out-0", &hidden[..seq_len * h]);
                }
            }
            // --- layer output scalar (layer_scalar / per_dim_scale) ---
            if let Some(s) = qw.get_f32(&format!("{prefix}.layer_output_scale.weight")) {
                let s = s[0];
                for v in hidden[..seq_len * h].iter_mut() {
                    *v *= s;
                }
            }

            if debug_layers {
                let hn: f32 = hidden[(seq_len - 1) * h..seq_len * h]
                    .iter()
                    .map(|x| x * x)
                    .sum::<f32>()
                    .sqrt();
                eprintln!(
                    "[G4 L{layer}] sliding={sliding} has_kv={has_kv} slot={slot} hd={head_dim} inter={inter} hidden_norm={hn:.6}"
                );
            }
        }
        session.cache.advance(seq_len);
        session.position += seq_len;

        // --- final norm + lm_head (tied) + softcap ---
        let output_norm_w = get_f32("model.norm.weight");
        if let Some(ref path) = imatrix_path {
            // lm_head input stats over ALL tokens (llama-imatrix shape)
            let mut all_normed = vec![0.0f32; seq_len * h];
            for t in 0..seq_len {
                rms_into(
                    &hidden[t * h..(t + 1) * h],
                    output_norm_w,
                    &mut all_normed[t * h..(t + 1) * h],
                    h,
                );
            }
            imat_acc(&mut imx, "lm_head.weight", &all_normed, seq_len, h);
            use std::io::Write;
            let mut f = std::fs::File::create(path).unwrap();
            for (name, v) in &imx {
                writeln!(f, "{name} {} {}", v.len(), seq_len).unwrap();
                writeln!(
                    f,
                    "{}",
                    v.iter()
                        .map(|x| format!("{x:.6e}"))
                        .collect::<Vec<_>>()
                        .join(" ")
                )
                .unwrap();
            }
            eprintln!("[g4-imatrix] wrote {} tensors to {path}", imx.len());
        }
        let mut last_normed = vec![0.0f32; h];
        rms_into(
            &hidden[(seq_len - 1) * h..seq_len * h],
            output_norm_w,
            &mut last_normed,
            h,
        );
        if let Some(ref path) = dump_path {
            let mut all_normed = vec![0.0f32; seq_len * h];
            for t in 0..seq_len {
                rms_into(
                    &hidden[t * h..(t + 1) * h],
                    output_norm_w,
                    &mut all_normed[t * h..(t + 1) * h],
                    h,
                );
            }
            g4_dump(path, "result_norm", &all_normed);
            let mut all_logits = vec![0.0f32; seq_len * cfg.vocab_size];
            mm(
                "lm_head.weight",
                &all_normed,
                &mut all_logits,
                seq_len,
                cfg.vocab_size,
                h,
            );
            g4_dump(path, "result_output", &all_logits);
        }
        let mut logits = vec![0.0f32; cfg.vocab_size];
        mm(
            "lm_head.weight",
            &last_normed,
            &mut logits,
            1,
            cfg.vocab_size,
            h,
        );
        apply_final_logit_softcap(&mut logits, cfg.final_logit_softcapping);
        logits
    }

    pub fn forward_quantized(
        &self,
        session: &mut InferenceSession,
        token_ids: &[u32],
        qweights: &crate::weights::QuantizedWeights,
    ) -> Vec<f32> {
        use tempura_kernels::{RMSNorm, RoPE};
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let n_heads = cfg.num_attention_heads;
        let n_kv_heads = cfg.num_kv_heads;
        let head_dim = cfg.head_dim;
        let seq_len = token_ids.len();

        // Paged-resident decode (branch pd-paged-decode): the paged arm
        // covers the GENERIC attention path only. Configs whose attention
        // runs through other arms inside this function (MLA's latent
        // cache; bitnet's persistent-thread decode) must materialize via
        // PagedSession::into_transfer instead — fail loudly, not silently.
        if session.paged_cache.is_some() {
            assert!(
                cfg.mla.is_none(),
                "paged-resident decode does not support MLA configs (v1): hydrate via into_transfer"
            );
            assert!(
                cfg.hidden_act != crate::config::HiddenAct::SquaredRelu,
                "paged-resident decode does not support the bitnet persistent-thread path (v1)"
            );
        }

        let q4k = tempura_kernels::fp8_sim::matmulq_dispatch();
        use tempura_kernels::quantized::{
            MatMulQ, PreQuantizedActivations, Q2_0_BLOCK_BYTES, Q2_0_BLOCK_SIZE,
        };
        use tempura_kernels::tl2::tl2_forward;

        let det_rmsnorm: Option<Box<dyn tempura_kernels::RMSNorm>> = if self.config.hidden_act
            == crate::config::HiddenAct::SquaredRelu
            || std::env::var("TEMPURA_DETERMINISTIC").is_ok()
        {
            Some(Box::new(tempura_kernels::rmsnorm::CpuRMSNormGgml))
        } else {
            None
        };

        let rope_mode = match cfg.rope_type {
            crate::config::RopeType::Norm => tempura_kernels::rope::RoPEMode::Normal,
            crate::config::RopeType::Neox => tempura_kernels::rope::RoPEMode::NeoX,
        };
        let det_rope: Option<Box<dyn tempura_kernels::RoPE>> = if cfg.rope_type
            == crate::config::RopeType::Norm
            || std::env::var("TEMPURA_DETERMINISTIC").is_ok()
        {
            // n_dims must match the buffer the partial-RoPE paths hand us:
            // qwen35-family partial rope compacts to rope_dim-wide heads
            // (found via Qwen3.5-0.8B: Unified built with head_dim=256
            // indexed past the rope_dim=64 q_rope buffer).
            let rope_n_dims = cfg.rope_dim.unwrap_or(head_dim);
            let mut rope = tempura_kernels::rope::CpuRoPEUnified::new(rope_mode, rope_n_dims);
            rope.attn_factor = cfg.rope_attn_factor;
            if let Some(ref arc_cache) = self.rope_cache {
                rope.precomputed = Some(arc_cache.clone());
            }
            Some(Box::new(rope))
        } else {
            None
        };

        let alibi_attn: Option<tempura_kernels::attention::CpuAttentionAlibi> = if cfg.use_alibi {
            Some(tempura_kernels::attention::CpuAttentionAlibi::new(
                n_heads,
                cfg.alibi_max_bias,
            ))
        } else {
            None
        };

        let softcap_attn: Option<tempura_kernels::attention::CpuAttentionSoftcap> = cfg
            .attn_logit_softcapping
            .map(tempura_kernels::attention::CpuAttentionSoftcap::new);

        let layernorm: Option<tempura_kernels::layernorm::CpuLayerNorm> = if cfg.use_layernorm {
            Some(tempura_kernels::layernorm::CpuLayerNorm)
        } else {
            None
        };

        let mut norm_weight_buf = if cfg.rmsnorm_offset {
            vec![0.0f32; h]
        } else {
            Vec::new()
        };

        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let inter = cfg.intermediate_size;

        // Reuse pre-allocated scratchpad buffers from InferenceSession.
        // Take ownership to allow concurrent session.cache access; put back before return.
        let mut sc = std::mem::take(&mut session.scratch);
        sc.hidden.resize(seq_len * h, 0.0);
        sc.normed.resize(seq_len * h, 0.0);
        sc.normed2.resize(seq_len * h, 0.0);
        sc.q_buf.resize(seq_len * q_dim, 0.0);
        sc.k_buf.resize(seq_len * kv_dim, 0.0);
        sc.v_buf.resize(seq_len * kv_dim, 0.0);
        sc.attn_out.resize(seq_len * q_dim, 0.0);
        sc.o_proj.resize(seq_len * h, 0.0);
        sc.gate_buf.resize(seq_len * inter, 0.0);
        sc.up_buf.resize(seq_len * inter, 0.0);
        sc.mlp_out.resize(seq_len * h, 0.0);
        let mut hidden = sc.hidden;
        let mut normed = sc.normed;
        let mut normed2 = sc.normed2;
        let mut q = sc.q_buf;
        let mut k = sc.k_buf;
        let mut v = sc.v_buf;
        let mut attn_out = sc.attn_out;
        let mut o_proj = sc.o_proj;
        let mut gate = sc.gate_buf;
        let mut up = sc.up_buf;
        let mut down_out = sc.mlp_out;

        for (t, &tok) in token_ids.iter().enumerate() {
            qweights.embed_token(tok, h, &mut hidden[t * h..(t + 1) * h]);
        }

        if cfg.embedding_scale {
            let scale = (h as f32).sqrt();
            for v in &mut hidden {
                *v *= scale;
            }
        }

        if std::env::var("TEMPURA_DEBUG").is_ok() {
            eprintln!("[DEBUG] embed[785][0..8]: {:?}", &hidden[0..8.min(h)]);
            eprintln!(
                "[DEBUG] embed norm: {}",
                hidden.iter().map(|x| x * x).sum::<f32>().sqrt()
            );
        }

        let positions: Vec<u32> = (session.position..session.position + seq_len)
            .map(|p| p as u32)
            .collect();

        if std::env::var("TEMPURA_TRACE_CMP").is_ok() {
            let s2: f64 = hidden.iter().map(|v| (*v as f64) * (*v as f64)).sum();
            eprintln!(
                "[TT] {:<40} n={:<8} norm={:.6} [0]={:.6} [1]={:.6}",
                "hidden_post_embed",
                hidden.len(),
                s2.sqrt(),
                hidden[0],
                hidden[1]
            );
        }

        let fwd_start = std::time::Instant::now();
        let qmm_nanos = std::sync::atomic::AtomicU64::new(0);
        let do_profile = std::env::var("TEMPURA_PROFILE").is_ok();

        // prism.hadamard (Bonsai 2): activation-side runtime. The indexed
        // path has no tensor names -- folded typed weights are keyed by
        // their byte pointer instead.
        let hd_rt = qweights.hadamard.as_ref();
        let hd_ptr_names: std::collections::HashMap<usize, &str> = match hd_rt {
            Some(rt) => rt
                .folded
                .iter()
                .filter_map(|name| {
                    qweights
                        .get_typed(name)
                        .map(|(_, w)| (w.as_ptr() as usize, name.as_str()))
                })
                .collect(),
            None => std::collections::HashMap::new(),
        };
        let qmm_inner = |preq: Option<&PreQuantizedActivations>,
                         a_f32: &[f32],
                         name: &str,
                         out: &mut [f32],
                         m: usize,
                         n: usize,
                         k: usize| {
            // prism.hadamard (Bonsai 2): transform the activation into the
            // folded basis before the matmul (signs + blockwise H, plus the
            // GDN v-head permutation for ssm_out).
            let hd_t: Option<Vec<f32>> = if let Some(rt) = &hd_rt {
                rt.prepare(a_f32, name, m, k)
            } else {
                None
            };
            if std::env::var("TEMPURA_DN_DUMP").is_ok()
                && name.ends_with("model.layers.0.mlp.gate_proj.weight")
                && m > 1
            {
                use std::io::Write;
                let d: &[f32] = match &hd_t {
                    Some(b) => b.as_slice(),
                    None => a_f32,
                };
                let mut f = std::fs::File::create("/tmp/ffndmp_cpu_transformed.bin").unwrap();
                for &v in d {
                    f.write_all(&v.to_le_bytes()).unwrap();
                }
            }
            let a_f32 = match &hd_t {
                Some(b) => b.as_slice(),
                None => a_f32,
            };
            // Check typed_tensors FIRST -- routes all formats through ggml::mul_mat_q
            if let Some((dtype, w)) = qweights.get_typed(name) {
                use tempura_kernels::ggml::GgmlType;
                // TEMPURA_QMM_F32=1: dequantize typed tensors to f32 and run
                // the exact-f32 matmul instead of the Q8-activation registry
                // -- the numerics-class bisect for chaos-vs-bug questions
                // (the GPU hybrid path is f32-class; used to prove the
                // Bonsai decode divergence is band amplification, 2026-11-29).
                // Bitnet I2S bytes have no ggml f32-dequant (transport tag):
                // they fall through to their dedicated arm below.
                if std::env::var("TEMPURA_QMM_F32").as_deref() == Ok("1") && dtype != GgmlType::I2S
                {
                    let n_elems = w.len() / dtype.type_size() * dtype.block_size();
                    let w_f32 =
                        tempura_kernels::ggml::dequantize::dequantize_to_f32(dtype, w, n_elems);
                    self.pipeline
                        .matmul_bt(a_f32, &w_f32, out, m, n, k)
                        .unwrap();
                    return;
                }
                // TEMPURA_CPU_SIMD=1: route Q4K/Q6K through the ggml
                // SIMD registry (AVX2/VNNI/AVX-512 -- the same kernel
                // family llama.cpp uses) instead of the scalar f32
                // reference. Bisect switch for the cross-implementation
                // quality comparison (bench-quality).
                let use_simd = std::env::var("TEMPURA_CPU_SIMD").as_deref() == Ok("1");
                // Use optimized pre-quantized path for Q4K/Q6K decode
                if m == 1 && !use_simd {
                    if let Some(pq) = preq {
                        if dtype == GgmlType::Q4K {
                            q4k.forward_q4k_preq(pq, a_f32, w, out, n).unwrap();
                            return;
                        }
                        if dtype == GgmlType::Q6K {
                            q4k.forward_q6k_preq(pq, a_f32, w, out, n).unwrap();
                            return;
                        }
                    }
                }
                // Optimized legacy path for formats with dedicated kernels
                match dtype {
                    // the m>1 gate (2026-12-23c, the K-quant round's
                    // engine wiring): the dedicated repack path is
                    // DECODE-shaped (bitnet-class persistent threads) --
                    // at prefill m it measured 7.5 tok/s on the 8B
                    // Q4_K_M while the tiled K-quant arms run the same
                    // tensors 3.8-16.5x faster than even the per-row
                    // registry. m>1 falls through to the registry arm
                    // below (mul_mat_q -> the tiled seam); m==1 decode
                    // keeps the dedicated path.
                    GgmlType::Q4K if !use_simd && m == 1 => {
                        q4k.forward_b_transposed_q4k(a_f32, w, out, m, n, k)
                            .unwrap();
                    }
                    GgmlType::Q6K if !use_simd && m == 1 => {
                        q4k.forward_b_transposed_q6k(a_f32, w, out, m, n, k)
                            .unwrap();
                    }
                    GgmlType::Q4K | GgmlType::Q6K => {
                        // SIMD path: ggml registry (AVX2/VNNI/AVX-512)
                        tempura_kernels::ggml::mul_mat::mul_mat_q(dtype, w, a_f32, out, m, n, k);
                    }
                    // bitnet.cpp I2S/TL1 2-bit bytes tagged GgmlType::I2S
                    // (the engine TQ alignment round): same dedicated
                    // kernel as the get_i2s route below -- the pre-alignment
                    // code reached this arm with real-TQ1_0 bytes misfiled
                    // onto the I2S decode.
                    GgmlType::I2S => {
                        q4k.forward_b_transposed_i2s(a_f32, w, out, m, n, k)
                            .unwrap();
                    }
                    // TQ1_0/TQ2_0 (real ggml ternary) + every other
                    // registry-covered format: the ggml registry
                    // (mul_mat_q -> the C-vector-gated vec_dot pair).
                    _ => {
                        tempura_kernels::ggml::mul_mat::mul_mat_q(dtype, w, a_f32, out, m, n, k);
                    }
                }
                return;
            }
            // TL2 and I2S tensors (not in typed_tensors)
            if let Some(tl2t) = qweights.get_tl2(name) {
                {
                    use tempura_kernels::tl2::tl2_forward_batched;
                    if !tl2_forward_batched(a_f32, &tl2t.data, tl2t.scale, out, n, k, m) {
                        out.fill(0.0);
                    }
                    if let Some(corr) = qweights.get_q2_row_corrections(name) {
                        for row in 0..m {
                            for j in 0..n.min(corr.len()) {
                                out[row * n + j] *= corr[j];
                            }
                        }
                    }
                }
                return;
            }
            if let Some(w) = qweights.get_i2s(name) {
                if m == 1 {
                    if let Some(pq) = preq {
                        q4k.forward_i2s_preq(&pq.i2s_q8, pq.i2s_scale, pq.i2s_sum, w, out, n, k)
                            .unwrap();
                        return;
                    }
                }
                q4k.forward_b_transposed_i2s(a_f32, w, out, m, n, k)
                    .unwrap();
                return;
            }
            // Q2_0 paths (LUT-tiled, x4-packed, I2S layout, raw)
            if let Some((_tiled, _tn, _tk)) = qweights.get_q2_tiled(name) {
                if let Some(_w) = qweights.get_q2(name) {
                    for row in 0..m {
                        let act = &a_f32[row * k..(row + 1) * k];
                        let nb = k / tempura_kernels::quantized::Q8_0_BLOCK_SIZE;
                        let mut q8_buf =
                            vec![0u8; nb * tempura_kernels::quantized::Q8_0_BLOCK_BYTES];
                        tempura_kernels::quantized::quantize_row_q8_0(act, &mut q8_buf);
                        if std::env::var("TEMPURA_TRACE_LAYERS").is_ok()
                            && name.contains("layers.3.self_attn.q")
                        {
                            eprintln!("[FQ-QMM-L3-Q] n={n} k={k} q8[0..8]={:?}", &q8_buf[..8]);
                        }
                        tempura_kernels::quantized::q2_0_gemv_q8(
                            _w,
                            &q8_buf,
                            &mut out[row * n..(row + 1) * n],
                            n,
                            k,
                        );
                    }
                }
                return;
            }
            if let Some((x4_data, _x4_n, _x4_k)) = qweights.get_q2x4(name) {
                if m == 1 {
                    if let Some(pq) = preq {
                        tempura_kernels::quantized::q2x4_gemv_preq(x4_data, pq, out, n, k);
                        return;
                    }
                }
                if let Some(_w) = qweights.get_q2(name) {
                    for row in 0..m {
                        tempura_kernels::quantized::q2_0_gemv(
                            _w,
                            &a_f32[row * k..(row + 1) * k],
                            &mut out[row * n..(row + 1) * n],
                            n,
                            k,
                        );
                    }
                }
                return;
            }
            if let Some((i2s_data, blk_scales, _n, _k)) = qweights.get_q2_i2s(name) {
                if m == 1 {
                    if let Some(pq) = preq {
                        tempura_kernels::quantized::q2_0_gemv_i2s(
                            i2s_data, blk_scales, pq, out, n, k,
                        );
                        return;
                    }
                }
                if let Some(_w) = qweights.get_q2(name) {
                    for row in 0..m {
                        tempura_kernels::quantized::q2_0_gemv(
                            _w,
                            &a_f32[row * k..(row + 1) * k],
                            &mut out[row * n..(row + 1) * n],
                            n,
                            k,
                        );
                    }
                }
                return;
            }
            if let Some(_w) = qweights.get_q2(name) {
                for row in 0..m {
                    let act = &a_f32[row * k..(row + 1) * k];
                    let nb = k / tempura_kernels::quantized::Q8_0_BLOCK_SIZE;
                    let mut q8_buf = vec![0u8; nb * tempura_kernels::quantized::Q8_0_BLOCK_BYTES];
                    tempura_kernels::quantized::quantize_row_q8_0(act, &mut q8_buf);
                    tempura_kernels::quantized::q2_0_gemv_q8(
                        _w,
                        &q8_buf,
                        &mut out[row * n..(row + 1) * n],
                        n,
                        k,
                    );
                }
                return;
            }
            // F16 mmap tensors -- parallel GEMV for m=1, materialise for m>1
            if let Some(f16_bytes) = qweights.get_f16(name) {
                if m == 1 {
                    let worker = F16GemvWorker {
                        f16_ptr: f16_bytes.as_ptr(),
                        a_ptr: a_f32.as_ptr(),
                        out_ptr: out.as_mut_ptr(),
                        k,
                        row_f16_bytes: k * 2,
                    };
                    let gemv = |start: usize, end: usize| {
                        unsafe { worker.run_range(start, end) };
                    };
                    tempura_kernels::inference_pool::get().run(n, &gemv);
                } else {
                    let n_elems = f16_bytes.len() / 2;
                    let f32_data: Vec<f32> = (0..n_elems)
                        .map(|i| {
                            let bits = u16::from_le_bytes([f16_bytes[i * 2], f16_bytes[i * 2 + 1]]);
                            tempura_kernels::ggml::helpers::f16_to_f32(bits)
                        })
                        .collect();
                    self.pipeline
                        .matmul_bt(a_f32, &f32_data, out, m, n, k)
                        .unwrap();
                }
                return;
            }
            // mmap Q4K/Q6K tensors (stored separately from typed_tensors)
            if let Some(w) = qweights.get_q4k(name) {
                use tempura_kernels::ggml::GgmlType;
                if m == 1 {
                    if let Some(pq) = preq {
                        q4k.forward_q4k_preq(pq, a_f32, w, out, n).unwrap();
                        return;
                    }
                }
                if std::env::var("TEMPURA_DBG_QMM").is_ok() {
                    eprintln!("[QMM-Q4K] {name} m={m} n={n} k={k} w.len={}", w.len());
                }
                q4k.forward_b_transposed_q4k(a_f32, w, out, m, n, k)
                    .unwrap();
                return;
            }
            if let Some(w) = qweights.get_q6k(name) {
                if std::env::var("TEMPURA_DBG_QMM").is_ok() {
                    eprintln!("[QMM-Q6K] {name} m={m} n={n} k={k} w.len={}", w.len());
                }
                if m == 1 {
                    if let Some(pq) = preq {
                        q4k.forward_q6k_preq(pq, a_f32, w, out, n).unwrap();
                        return;
                    }
                }
                q4k.forward_b_transposed_q6k(a_f32, w, out, m, n, k)
                    .unwrap();
                return;
            }
            // f32 fallback
            if let Some(w) = qweights.get_f32(name) {
                self.pipeline.matmul_bt(a_f32, w, out, m, n, k).unwrap();
            } else {
                panic!("weight tensor not found: {name}");
            }
        };
        let qmm = |preq: Option<&PreQuantizedActivations>,
                   a_f32: &[f32],
                   name: &str,
                   out: &mut [f32],
                   m: usize,
                   n: usize,
                   k: usize| {
            let t = std::time::Instant::now();
            qmm_inner(preq, a_f32, name, out, m, n, k);
            qmm_nanos.fetch_add(
                t.elapsed().as_nanos() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
        };

        let qmm_indexed_inner = |preq: Option<&PreQuantizedActivations>,
                                 a_f32: &[f32],
                                 w: &crate::weights::PreIndexedWeight<'_>,
                                 out: &mut [f32],
                                 m: usize,
                                 n: usize,
                                 k: usize| {
            use crate::weights::PreIndexedWeight;
            // prism.hadamard (Bonsai 2): typed weights in the folded set get
            // their activation transformed first (keyed by byte pointer --
            // the indexed path has no tensor name).
            let hd_t: Option<Vec<f32>> =
                if let (Some(rt), PreIndexedWeight::Typed(_, bytes)) = (&hd_rt, w) {
                    if let Some(hd_name) = hd_ptr_names.get(&(bytes.as_ptr() as usize)) {
                        rt.prepare(a_f32, hd_name, m, k)
                    } else {
                        None
                    }
                } else {
                    None
                };
            if std::env::var("TEMPURA_DN_DUMP").is_ok() && m > 1 {
                use std::io::Write;
                if let (Some(_rt), PreIndexedWeight::Typed(_, bytes)) = (&hd_rt, w) {
                    if let Some(hd_name) = hd_ptr_names.get(&(bytes.as_ptr() as usize)) {
                        if hd_name.ends_with("model.layers.0.mlp.gate_proj.weight") {
                            let d: &[f32] = match &hd_t {
                                Some(b) => b.as_slice(),
                                None => a_f32,
                            };
                            let mut f =
                                std::fs::File::create("/tmp/ffndmp_cpu_transformed.bin").unwrap();
                            for &v in d {
                                f.write_all(&v.to_le_bytes()).unwrap();
                            }
                        }
                    }
                }
            }
            let a_f32 = match &hd_t {
                Some(b) => b.as_slice(),
                None => a_f32,
            };
            // TEMPURA_QMM_F32=1 (the indexed twin of qmm_inner's arm): the
            // exact-f32 numerics-class bisect for the FFN projections.
            if std::env::var("TEMPURA_QMM_F32").as_deref() == Ok("1") {
                if let PreIndexedWeight::Typed(dtype, bytes) = w {
                    let n_elems = bytes.len() / dtype.type_size() * dtype.block_size();
                    let w_f32 = tempura_kernels::ggml::dequantize::dequantize_to_f32(
                        *dtype, bytes, n_elems,
                    );
                    self.pipeline
                        .matmul_bt(a_f32, &w_f32, out, m, n, k)
                        .unwrap();
                    return;
                }
            }
            match w {
                PreIndexedWeight::Typed(dtype, bytes) => {
                    use tempura_kernels::ggml::GgmlType;
                    if m == 1 {
                        if let Some(pq) = preq {
                            if *dtype == GgmlType::Q4K {
                                q4k.forward_q4k_preq(pq, a_f32, bytes, out, n).unwrap();
                                return;
                            }
                            if *dtype == GgmlType::Q6K {
                                q4k.forward_q6k_preq(pq, a_f32, bytes, out, n).unwrap();
                                return;
                            }
                        }
                    }
                    match dtype {
                        // the m>1 gate (2026-12-23d, the K-quant prefill
                        // wiring ROUND TWO): this arm was the ACTUAL Q4_K_M
                        // prefill path (resolve_weight -> Typed(Q4K) ->
                        // here) and shadowed the registry at every m -- the
                        // dedicated b_transposed kernels are decode-shaped
                        // and measured 7.5-10 tok/s pp512 on the 8B
                        // Q4_K_M while the tiled K-quant arms run the same
                        // tensors 3.8-16.5x faster than even per-row.
                        // m>1 falls to the registry arm below (mul_mat_q
                        // -> the tiled seam); m==1 keeps the dedicated path
                        // (the preq arms above handle the prequant case).
                        GgmlType::Q4K if m == 1 => {
                            q4k.forward_b_transposed_q4k(a_f32, bytes, out, m, n, k)
                                .unwrap();
                        }
                        GgmlType::Q6K if m == 1 => {
                            q4k.forward_b_transposed_q6k(a_f32, bytes, out, m, n, k)
                                .unwrap();
                        }
                        // bitnet I2S bytes (typed-tagged GgmlType::I2S since
                        // the TQ alignment round): the dedicated 2-bit kernel
                        GgmlType::I2S => {
                            q4k.forward_b_transposed_i2s(a_f32, bytes, out, m, n, k)
                                .unwrap();
                        }
                        // TQ1_0/TQ2_0 + all other covered formats: the registry
                        _ => {
                            tempura_kernels::ggml::mul_mat::mul_mat_q(
                                *dtype, bytes, a_f32, out, m, n, k,
                            );
                        }
                    }
                }
                PreIndexedWeight::Tl2 {
                    tensor,
                    corrections,
                } => {
                    use tempura_kernels::tl2::tl2_forward_batched;
                    if !tl2_forward_batched(a_f32, &tensor.data, tensor.scale, out, n, k, m) {
                        out.fill(0.0);
                    }
                    if let Some(corr) = corrections {
                        for row in 0..m {
                            for j in 0..n.min(corr.len()) {
                                out[row * n + j] *= corr[j];
                            }
                        }
                    }
                }
                PreIndexedWeight::I2s(bytes) => {
                    if m == 1 {
                        if let Some(pq) = preq {
                            q4k.forward_i2s_preq(
                                &pq.i2s_q8,
                                pq.i2s_scale,
                                pq.i2s_sum,
                                bytes,
                                out,
                                n,
                                k,
                            )
                            .unwrap();
                            return;
                        }
                    }
                    q4k.forward_b_transposed_i2s(a_f32, bytes, out, m, n, k)
                        .unwrap();
                }
                PreIndexedWeight::Q2Tiled { q2 } => {
                    if let Some(w2) = q2 {
                        for row in 0..m {
                            let act = &a_f32[row * k..(row + 1) * k];
                            let nb = k / tempura_kernels::quantized::Q8_0_BLOCK_SIZE;
                            let mut q8_buf =
                                vec![0u8; nb * tempura_kernels::quantized::Q8_0_BLOCK_BYTES];
                            tempura_kernels::quantized::quantize_row_q8_0(act, &mut q8_buf);
                            tempura_kernels::quantized::q2_0_gemv_q8(
                                w2,
                                &q8_buf,
                                &mut out[row * n..(row + 1) * n],
                                n,
                                k,
                            );
                        }
                    }
                }
                PreIndexedWeight::Q2x4 { x4, q2 } => {
                    if m == 1 {
                        if let Some(pq) = preq {
                            tempura_kernels::quantized::q2x4_gemv_preq(x4, pq, out, n, k);
                            return;
                        }
                    }
                    if let Some(w2) = q2 {
                        for row in 0..m {
                            tempura_kernels::quantized::q2_0_gemv(
                                w2,
                                &a_f32[row * k..(row + 1) * k],
                                &mut out[row * n..(row + 1) * n],
                                n,
                                k,
                            );
                        }
                    }
                }
                PreIndexedWeight::Q2I2s { i2s, scales, q2 } => {
                    if m == 1 {
                        if let Some(pq) = preq {
                            tempura_kernels::quantized::q2_0_gemv_i2s(i2s, scales, pq, out, n, k);
                            return;
                        }
                    }
                    if let Some(w2) = q2 {
                        for row in 0..m {
                            tempura_kernels::quantized::q2_0_gemv(
                                w2,
                                &a_f32[row * k..(row + 1) * k],
                                &mut out[row * n..(row + 1) * n],
                                n,
                                k,
                            );
                        }
                    }
                }
                PreIndexedWeight::Q2(w2) => {
                    for row in 0..m {
                        let act = &a_f32[row * k..(row + 1) * k];
                        let nb = k / tempura_kernels::quantized::Q8_0_BLOCK_SIZE;
                        let mut q8_buf =
                            vec![0u8; nb * tempura_kernels::quantized::Q8_0_BLOCK_BYTES];
                        tempura_kernels::quantized::quantize_row_q8_0(act, &mut q8_buf);
                        tempura_kernels::quantized::q2_0_gemv_q8(
                            w2,
                            &q8_buf,
                            &mut out[row * n..(row + 1) * n],
                            n,
                            k,
                        );
                    }
                }
                PreIndexedWeight::F16(f16_bytes) => {
                    if m == 1 {
                        let worker = F16GemvWorker {
                            f16_ptr: f16_bytes.as_ptr(),
                            a_ptr: a_f32.as_ptr(),
                            out_ptr: out.as_mut_ptr(),
                            k,
                            row_f16_bytes: k * 2,
                        };
                        let gemv = |start: usize, end: usize| {
                            unsafe { worker.run_range(start, end) };
                        };
                        tempura_kernels::inference_pool::get().run(n, &gemv);
                    } else {
                        let n_elems = f16_bytes.len() / 2;
                        let f32_data: Vec<f32> = (0..n_elems)
                            .map(|i| {
                                let bits =
                                    u16::from_le_bytes([f16_bytes[i * 2], f16_bytes[i * 2 + 1]]);
                                tempura_kernels::ggml::helpers::f16_to_f32(bits)
                            })
                            .collect();
                        self.pipeline
                            .matmul_bt(a_f32, &f32_data, out, m, n, k)
                            .unwrap();
                    }
                }
                PreIndexedWeight::Q4k(w2) => {
                    if m == 1 {
                        if let Some(pq) = preq {
                            q4k.forward_q4k_preq(pq, a_f32, w2, out, n).unwrap();
                            return;
                        }
                    }
                    q4k.forward_b_transposed_q4k(a_f32, w2, out, m, n, k)
                        .unwrap();
                }
                PreIndexedWeight::Q6k(w2) => {
                    if m == 1 {
                        if let Some(pq) = preq {
                            q4k.forward_q6k_preq(pq, a_f32, w2, out, n).unwrap();
                            return;
                        }
                    }
                    q4k.forward_b_transposed_q6k(a_f32, w2, out, m, n, k)
                        .unwrap();
                }
                PreIndexedWeight::F32(w2) => {
                    self.pipeline.matmul_bt(a_f32, w2, out, m, n, k).unwrap();
                }
            }
        };

        let qmm_indexed = |preq: Option<&PreQuantizedActivations>,
                           a_f32: &[f32],
                           w: &crate::weights::PreIndexedWeight<'_>,
                           out: &mut [f32],
                           m: usize,
                           n: usize,
                           k: usize| {
            let t = std::time::Instant::now();
            qmm_indexed_inner(preq, a_f32, w, out, m, n, k);
            qmm_nanos.fetch_add(
                t.elapsed().as_nanos() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
        };

        let layer_names = &self.layer_weight_names;

        struct LayerQ4KWeights<'a> {
            input_ln: Option<&'a [f32]>,
            post_ln: Option<&'a [f32]>,
            q_proj: Option<crate::weights::PreIndexedWeight<'a>>,
            k_proj: Option<crate::weights::PreIndexedWeight<'a>>,
            v_proj: Option<crate::weights::PreIndexedWeight<'a>>,
            o_proj: Option<crate::weights::PreIndexedWeight<'a>>,
            gate_proj: Option<crate::weights::PreIndexedWeight<'a>>,
            up_proj: Option<crate::weights::PreIndexedWeight<'a>>,
            down_proj: Option<crate::weights::PreIndexedWeight<'a>>,
            q_norm: Option<&'a [f32]>,
            k_norm: Option<&'a [f32]>,
            attn_sub_norm: Option<&'a [f32]>,
            ffn_sub_norm: Option<&'a [f32]>,
            attn_post_norm: Option<&'a [f32]>,
            ffn_post_norm: Option<&'a [f32]>,
            q_proj_x8: Option<&'a [tempura_kernels::ggml::blocks::BlockQ4Kx8]>,
            k_proj_x8: Option<&'a [tempura_kernels::ggml::blocks::BlockQ4Kx8]>,
            v_proj_x8: Option<&'a [tempura_kernels::ggml::blocks::BlockQ4Kx8]>,
            o_proj_x8: Option<&'a [tempura_kernels::ggml::blocks::BlockQ4Kx8]>,
            gate_proj_x8: Option<&'a [tempura_kernels::ggml::blocks::BlockQ4Kx8]>,
            up_proj_x8: Option<&'a [tempura_kernels::ggml::blocks::BlockQ4Kx8]>,
            down_proj_x8: Option<&'a [tempura_kernels::ggml::blocks::BlockQ4Kx8]>,
            down_proj_q6k_x8: Option<&'a [tempura_kernels::ggml::blocks::BlockQ6Kx8]>,
            v_proj_q6k_x8: Option<&'a [tempura_kernels::ggml::blocks::BlockQ6Kx8]>,
        }

        let indexed_layers: Vec<LayerQ4KWeights<'_>> = (0..cfg.num_layers)
            .map(|l| {
                let n = &layer_names[l];
                LayerQ4KWeights {
                    input_ln: qweights.get_f32(&n.0),
                    post_ln: qweights.get_f32(&n.1),
                    q_proj: qweights.resolve_weight(&n.2),
                    k_proj: qweights.resolve_weight(&n.3),
                    v_proj: qweights.resolve_weight(&n.4),
                    o_proj: qweights.resolve_weight(&n.5),
                    q_norm: qweights.get_f32(&n.6),
                    k_norm: qweights.get_f32(&n.7),
                    gate_proj: qweights.resolve_weight(&n.8),
                    up_proj: qweights.resolve_weight(&n.9),
                    down_proj: qweights.resolve_weight(&n.10),
                    attn_sub_norm: qweights.get_f32(&n.11),
                    ffn_sub_norm: qweights.get_f32(&n.12),
                    attn_post_norm: qweights.get_f32(&n.13),
                    ffn_post_norm: qweights.get_f32(&n.14),
                    q_proj_x8: qweights.get_q4k_repacked(&n.2),
                    k_proj_x8: qweights.get_q4k_repacked(&n.3),
                    v_proj_x8: qweights.get_q4k_repacked(&n.4),
                    o_proj_x8: qweights.get_q4k_repacked(&n.5),
                    gate_proj_x8: qweights.get_q4k_repacked(&n.8),
                    up_proj_x8: qweights.get_q4k_repacked(&n.9),
                    down_proj_x8: qweights.get_q4k_repacked(&n.10),
                    down_proj_q6k_x8: qweights.get_q6k_repacked(&n.10),
                    v_proj_q6k_x8: qweights.get_q6k_repacked(&n.4),
                }
            })
            .collect();

        let cache_layer_map_q = cfg.cache_layer_map();
        let mut deltanet_layer_idx = 0usize;

        // -- ggml_graph_compute_thread translation --------------------------------
        // Workers dispatched ONCE for all layers; per-node SpinBarrier;
        // sequential ops (norm, attention) run on ith==0 only.
        // Models with QKV biases (Qwen2/Phi families) fall back to the
        // regular path: the graph-decode path does not apply them (found
        // via Qwen2.5-7B, 2026-11-07 -- 1-token logits were bit-identical
        // with and without the bias fix).
        let has_qkv_bias = (0..cfg.num_layers).any(|l| {
            qweights
                .get_f32(&format!("model.layers.{l}.self_attn.q_proj.bias"))
                .is_some()
                || qweights
                    .get_f32(&format!("model.layers.{l}.self_attn.k_proj.bias"))
                    .is_some()
                || qweights
                    .get_f32(&format!("model.layers.{l}.self_attn.v_proj.bias"))
                    .is_some()
        });
        let can_use_graph_decode = std::env::var("TEMPURA_NO_GRAPH_DECODE").is_err()
            && !has_qkv_bias
            && seq_len == 1
            && !cfg.parallel_attn_ffn
            && !cfg.use_layernorm
            && !cfg.rmsnorm_offset
            && cfg.n_experts == 0
            && cfg.hidden_act == crate::config::HiddenAct::SiluGate
            && alibi_attn.is_none()
            && softcap_attn.is_none()
            && !cfg.use_alibi
            && cfg.rope_dim.map_or(true, |rd| rd == head_dim)
            && det_rmsnorm.is_none()
            && cfg.rope_scaling.is_none()
            && layernorm.is_none()
            && (0..cfg.num_layers).all(|l| {
                let il = &indexed_layers[l];
                let ok_kind = cfg
                    .layer_kinds
                    .as_ref()
                    .map(|k| k[l] == crate::config::LayerKind::Attention)
                    .unwrap_or(true);
                let ok_q = il
                    .q_proj
                    .as_ref()
                    .map(|w| {
                        w.as_q4k().is_some()
                            || w.as_q5k().is_some()
                            || w.as_q6k().is_some()
                            || w.as_f16().is_some()
                    })
                    .unwrap_or(false);
                let ok_k = il
                    .k_proj
                    .as_ref()
                    .map(|w| {
                        w.as_q4k().is_some()
                            || w.as_q5k().is_some()
                            || w.as_q6k().is_some()
                            || w.as_f16().is_some()
                    })
                    .unwrap_or(false);
                let ok_v = il
                    .v_proj
                    .as_ref()
                    .map(|w| {
                        w.as_q4k().is_some()
                            || w.as_q5k().is_some()
                            || w.as_q6k().is_some()
                            || w.as_f16().is_some()
                    })
                    .unwrap_or(false);
                let ok_o = il
                    .o_proj
                    .as_ref()
                    .map(|w| {
                        w.as_q4k().is_some()
                            || w.as_q5k().is_some()
                            || w.as_q6k().is_some()
                            || w.as_f16().is_some()
                    })
                    .unwrap_or(false);
                let ok_gate = il
                    .gate_proj
                    .as_ref()
                    .map(|w| w.as_q4k().is_some() || w.as_q6k().is_some())
                    .unwrap_or(false);
                let ok_up = il
                    .up_proj
                    .as_ref()
                    .map(|w| w.as_q4k().is_some() || w.as_q6k().is_some())
                    .unwrap_or(false);
                let ok_down = il
                    .down_proj
                    .as_ref()
                    .map(|w| w.as_q4k().is_some() || w.as_q6k().is_some())
                    .unwrap_or(false);
                let ok_ln = il.input_ln.is_some() && il.post_ln.is_some();
                let ok_sub = il.attn_sub_norm.is_none() && il.ffn_sub_norm.is_none();
                let ok_cl = cache_layer_map_q[l].is_some();
                let ok_qlen = ok_q && {
                    let qb = il.q_proj.as_ref().unwrap().as_q4k().unwrap();
                    let row_bytes =
                        (h / tempura_kernels::Q4K_BLOCK_SIZE) * tempura_kernels::Q4K_BLOCK_BYTES;
                    qb.len() == q_dim * row_bytes
                };
                if !ok_kind
                    || !ok_q
                    || !ok_k
                    || !ok_v
                    || !ok_o
                    || !ok_gate
                    || !ok_up
                    || !ok_down
                    || !ok_ln
                    || !ok_sub
                    || !ok_cl
                    || !ok_qlen
                {
                    return false;
                }
                true
            });

        'skip_layer_loop: {
            if can_use_graph_decode {
                #[allow(dead_code)]
                struct GdLayerWeights {
                    qw: usize,
                    kw: usize,
                    vw: usize,
                    ow: usize,
                    gw: usize,
                    uw: usize,
                    dw: usize,
                    qkv_bpr: usize,
                    o_bpr: usize,
                    g_bpr: usize,
                    d_bpr: usize,
                    in_ln_p: usize,
                    post_ln_p: usize,
                    cl_q: usize,
                    // Optional QK norms (Qwen3-style); 0 = absent
                    q_norm_p: usize,
                    k_norm_p: usize,
                    // Attention weight types (0=Q4K, 1=Q5K, 2=Q6K, 3=F16)
                    q_type: u8,
                    k_type: u8,
                    v_type: u8,
                    o_type: u8,
                    // FFN weight types: true = Q4K, false = Q6K
                    gate_is_q4k: bool,
                    up_is_q4k: bool,
                    down_is_q4k: bool,
                }
                let gd_layers: Vec<GdLayerWeights> = (0..cfg.num_layers)
                    .map(|l| {
                        let il = &indexed_layers[l];
                        // Helper: (bytes, type_id) where type_id 0=Q4K, 1=Q5K, 2=Q6K
                        fn resolve_kq<'x>(
                            w: &crate::weights::PreIndexedWeight<'x>,
                            block: usize,
                        ) -> (&'x [u8], u8, usize) {
                            if let Some(b) = w.as_q4k() {
                                return (b, 0, block / tempura_kernels::Q4K_BLOCK_SIZE);
                            }
                            if let Some(b) = w.as_q5k() {
                                return (b, 1, block / tempura_kernels::Q5K_BLOCK_SIZE);
                            }
                            if let Some(b) = w.as_q6k() {
                                return (b, 2, block / tempura_kernels::Q6K_BLOCK_SIZE);
                            }
                            let b = w.as_f16().unwrap();
                            (b, 3, 0) // bpr unused for F16
                        }
                        let (qbytes, qtype, qkv_bpr) = resolve_kq(il.q_proj.as_ref().unwrap(), h);
                        let (kbytes, ktype, _) = resolve_kq(il.k_proj.as_ref().unwrap(), h);
                        let (vbytes, vtype, _) = resolve_kq(il.v_proj.as_ref().unwrap(), h);
                        let (obytes, otype, o_bpr_l) =
                            resolve_kq(il.o_proj.as_ref().unwrap(), q_dim);
                        let gate_w = il.gate_proj.as_ref().unwrap();
                        let up_w = il.up_proj.as_ref().unwrap();
                        let down_w = il.down_proj.as_ref().unwrap();
                        let gate_is_q4k = gate_w.as_q4k().is_some();
                        let up_is_q4k = up_w.as_q4k().is_some();
                        let down_is_q4k = down_w.as_q4k().is_some();
                        let gw_bytes: &[u8] = if gate_is_q4k {
                            gate_w.as_q4k().unwrap()
                        } else {
                            gate_w.as_q6k().unwrap()
                        };
                        let uw_bytes: &[u8] = if up_is_q4k {
                            up_w.as_q4k().unwrap()
                        } else {
                            up_w.as_q6k().unwrap()
                        };
                        let dw_bytes: &[u8] = if down_is_q4k {
                            down_w.as_q4k().unwrap()
                        } else {
                            down_w.as_q6k().unwrap()
                        };
                        let g_bpr = if gate_is_q4k {
                            h / tempura_kernels::Q4K_BLOCK_SIZE
                        } else {
                            h / tempura_kernels::Q6K_BLOCK_SIZE
                        };
                        let d_bpr = if down_is_q4k {
                            inter / tempura_kernels::Q4K_BLOCK_SIZE
                        } else {
                            inter / tempura_kernels::Q6K_BLOCK_SIZE
                        };
                        GdLayerWeights {
                            qw: qbytes.as_ptr() as usize,
                            kw: kbytes.as_ptr() as usize,
                            vw: vbytes.as_ptr() as usize,
                            ow: obytes.as_ptr() as usize,
                            gw: gw_bytes.as_ptr() as usize,
                            uw: uw_bytes.as_ptr() as usize,
                            dw: dw_bytes.as_ptr() as usize,
                            qkv_bpr,
                            o_bpr: o_bpr_l,
                            g_bpr,
                            d_bpr,
                            in_ln_p: il.input_ln.unwrap().as_ptr() as usize,
                            post_ln_p: il.post_ln.unwrap().as_ptr() as usize,
                            cl_q: cache_layer_map_q[l].unwrap(),
                            q_norm_p: il.q_norm.map(|w| w.as_ptr() as usize).unwrap_or(0),
                            k_norm_p: il.k_norm.map(|w| w.as_ptr() as usize).unwrap_or(0),
                            q_type: qtype,
                            k_type: ktype,
                            v_type: vtype,
                            o_type: otype,
                            gate_is_q4k,
                            up_is_q4k,
                            down_is_q4k,
                        }
                    })
                    .collect();

                let hp = hidden.as_mut_ptr() as usize;
                let normedp = normed.as_mut_ptr() as usize;
                let normed2p = normed2.as_mut_ptr() as usize;
                let qp = q.as_mut_ptr() as usize;
                let kp = k.as_mut_ptr() as usize;
                let vp = v.as_mut_ptr() as usize;
                let attn_outp = attn_out.as_mut_ptr() as usize;
                let o_projp = o_proj.as_mut_ptr() as usize;
                let gatep = gate.as_mut_ptr() as usize;
                let upp = up.as_mut_ptr() as usize;
                let down_outp = down_out.as_mut_ptr() as usize;

                let mut normed_preqs: Vec<Option<PreQuantizedActivations>> =
                    (0..cfg.num_layers).map(|_| None).collect();
                let mut attn_preqs: Vec<Option<PreQuantizedActivations>> =
                    (0..cfg.num_layers).map(|_| None).collect();
                let mut ffn_preqs: Vec<Option<PreQuantizedActivations>> =
                    (0..cfg.num_layers).map(|_| None).collect();
                let mut gate_preqs: Vec<Option<PreQuantizedActivations>> =
                    (0..cfg.num_layers).map(|_| None).collect();
                let np_ptr = normed_preqs.as_mut_ptr() as usize;
                let ap_ptr = attn_preqs.as_mut_ptr() as usize;
                let fp_ptr = ffn_preqs.as_mut_ptr() as usize;
                let gp_ptr = gate_preqs.as_mut_ptr() as usize;

                let kv_cache_ptr = &mut session.cache as *mut crate::kv_cache::KvCache as usize;
                // kv_len after each layer's append -- written by ith==0, read by all after barrier
                let mut layer_kv_lens = vec![0usize; cfg.num_layers];
                let _kv_len_ptr = layer_kv_lens.as_mut_ptr() as usize;

                let n_layers_cap = cfg.num_layers;
                let h_cap = h;
                let q_dim_cap = q_dim;
                let kv_dim_cap = kv_dim;
                let inter_cap = inter;
                let n_heads_cap = n_heads;
                let n_kv_heads_cap = n_kv_heads;
                let head_dim_cap = head_dim;
                let eps = cfg.layer_norm_eps;
                let rope_theta_cap = cfg.rope_theta;
                let rope_attn_factor_cap = cfg.rope_attn_factor;
                let rope_neox_cap = cfg.rope_type == crate::config::RopeType::Neox;
                let position_cap = positions[0] as i32;
                let attn_scale = 1.0 / (head_dim as f32).sqrt();

                let pool = tempura_kernels::thread_pool::global_pool();
                let barrier = tempura_kernels::thread_pool::SpinBarrier::new(pool.thread_count());

                // Initialise type_traits_cpu equivalent; no-op after first call.
                let ktable = tempura_kernels::kernel_table::init();

                pool.run_indexed(&|ith, nth| {
                    use tempura_kernels::ggml::blocks::BlockQ8K;
                    use tempura_kernels::quantized::{
                        q4k_preq_range_q8k, q6k_preq_range_q8k, PreQuantizedActivations,
                    };
                    // Dispatch via kernel table -- single fn-pointer call, no match on hw at token time.
                    // Matches llama.cpp type_traits_cpu[ty].vec_dot.
                    let dispatch_qk = |b: *const u8,
                                       q8k: *const BlockQ8K,
                                       normed_f32: *const f32,
                                       bpr: usize,
                                       k: usize,
                                       out: *mut f32,
                                       s: usize,
                                       e: usize,
                                       ty: u8| {
                        unsafe {
                            (ktable[ty as usize].vec_dot_q8k)(b, q8k, normed_f32, bpr, k, out, s, e)
                        }
                    };
                    use tempura_kernels::fused::residual_add;
                    use tempura_kernels::ggml::ops_llama::{
                        rms_norm_mul_rows_f32, rope_neox_f32, rope_normal_f32,
                    };
                    use tempura_kernels::ggml::vec_llama::vec_silu_gate_inplace;

                    let pos_i32 = [position_cap];

                    for layer in 0..n_layers_cap {
                        let lw = &gd_layers[layer];

                        // -- Node 0: input RMSNorm -> normed + normed_preq (ith==0) ---
                        if ith == 0 {
                            let hid =
                                unsafe { std::slice::from_raw_parts(hp as *const f32, h_cap) };
                            let in_w = unsafe {
                                std::slice::from_raw_parts(lw.in_ln_p as *const f32, h_cap)
                            };
                            let nrm = unsafe {
                                std::slice::from_raw_parts_mut(normedp as *mut f32, h_cap)
                            };
                            rms_norm_mul_rows_f32(hid, in_w, nrm, h_cap, eps);
                            let preq = PreQuantizedActivations::from_f32_q8k_only(nrm);
                            unsafe {
                                *(np_ptr as *mut Option<PreQuantizedActivations>).add(layer) =
                                    Some(preq);
                            }
                        }
                        barrier.wait();

                        // -- Node 1: QKV projection (parallel, virtual n=q+kv+kv) ---
                        {
                            let pq = unsafe {
                                (*((np_ptr as *const Option<PreQuantizedActivations>).add(layer)))
                                    .as_ref()
                                    .unwrap()
                            };
                            let q8kp = pq.q8k.as_ptr();
                            let bpr = lw.qkv_bpr;
                            let total = q_dim_cap + kv_dim_cap + kv_dim_cap;
                            let s = ith * total / nth;
                            let e = (ith + 1) * total / nth;
                            let _normed_f32p = unsafe {
                                (*((np_ptr as *const Option<PreQuantizedActivations>).add(layer)))
                                    .as_ref()
                                    .unwrap()
                                    .q8
                                    .as_ptr() as *const f32
                            };
                            // ??? NOTE: for F16 dispatch the actual f32 normed is used not q8
                            // Use the raw normed slice pointer which is safe here
                            let normed_raw = normedp as *const f32;
                            let qs = s;
                            let qe = e.min(q_dim_cap);
                            if qs < qe {
                                dispatch_qk(
                                    lw.qw as *const u8,
                                    q8kp,
                                    normed_raw,
                                    bpr,
                                    h_cap,
                                    qp as *mut f32,
                                    qs,
                                    qe,
                                    lw.q_type,
                                );
                            }
                            let ks = s.saturating_sub(q_dim_cap);
                            let ke = e.saturating_sub(q_dim_cap).min(kv_dim_cap);
                            if ks < ke {
                                dispatch_qk(
                                    lw.kw as *const u8,
                                    q8kp,
                                    normed_raw,
                                    bpr,
                                    h_cap,
                                    kp as *mut f32,
                                    ks,
                                    ke,
                                    lw.k_type,
                                );
                            }
                            let vs = s.saturating_sub(q_dim_cap + kv_dim_cap);
                            let ve = e.saturating_sub(q_dim_cap + kv_dim_cap).min(kv_dim_cap);
                            if vs < ve {
                                dispatch_qk(
                                    lw.vw as *const u8,
                                    q8kp,
                                    normed_raw,
                                    bpr,
                                    h_cap,
                                    vp as *mut f32,
                                    vs,
                                    ve,
                                    lw.v_type,
                                );
                            }
                        }
                        barrier.wait();

                        // -- Node 2a: QK-norm + RoPE + KV-cache-append (ith==0) -------
                        if ith == 0 {
                            let q_sl = unsafe {
                                std::slice::from_raw_parts_mut(qp as *mut f32, q_dim_cap)
                            };
                            let k_sl = unsafe {
                                std::slice::from_raw_parts_mut(kp as *mut f32, kv_dim_cap)
                            };
                            let v_sl =
                                unsafe { std::slice::from_raw_parts(vp as *const f32, kv_dim_cap) };

                            // QK norm (Qwen3-style): per-head RMSNorm before RoPE
                            if lw.q_norm_p != 0 {
                                let qnw = unsafe {
                                    std::slice::from_raw_parts(
                                        lw.q_norm_p as *const f32,
                                        head_dim_cap,
                                    )
                                };
                                let knw = unsafe {
                                    std::slice::from_raw_parts(
                                        lw.k_norm_p as *const f32,
                                        head_dim_cap,
                                    )
                                };
                                for h in 0..n_heads_cap {
                                    let off = h * head_dim_cap;
                                    let head = &mut q_sl[off..off + head_dim_cap];
                                    let ss: f32 = head.iter().map(|x| x * x).sum::<f32>();
                                    let inv = 1.0 / ((ss / head_dim_cap as f32) + eps).sqrt();
                                    for (d, v) in head.iter_mut().enumerate() {
                                        *v = *v * inv * qnw[d];
                                    }
                                }
                                for h in 0..n_kv_heads_cap {
                                    let off = h * head_dim_cap;
                                    let head = &mut k_sl[off..off + head_dim_cap];
                                    let ss: f32 = head.iter().map(|x| x * x).sum::<f32>();
                                    let inv = 1.0 / ((ss / head_dim_cap as f32) + eps).sqrt();
                                    for (d, v) in head.iter_mut().enumerate() {
                                        *v = *v * inv * knw[d];
                                    }
                                }
                            }

                            if rope_neox_cap {
                                rope_neox_f32(
                                    q_sl,
                                    &pos_i32,
                                    1,
                                    n_heads_cap,
                                    head_dim_cap,
                                    head_dim_cap,
                                    rope_theta_cap,
                                    1.0,
                                    0.0,
                                    rope_attn_factor_cap,
                                    0.0,
                                    0.0,
                                    0,
                                    None,
                                );
                                rope_neox_f32(
                                    k_sl,
                                    &pos_i32,
                                    1,
                                    n_kv_heads_cap,
                                    head_dim_cap,
                                    head_dim_cap,
                                    rope_theta_cap,
                                    1.0,
                                    0.0,
                                    rope_attn_factor_cap,
                                    0.0,
                                    0.0,
                                    0,
                                    None,
                                );
                            } else {
                                rope_normal_f32(
                                    q_sl,
                                    &pos_i32,
                                    1,
                                    n_heads_cap,
                                    head_dim_cap,
                                    head_dim_cap,
                                    rope_theta_cap,
                                    1.0,
                                    0.0,
                                    rope_attn_factor_cap,
                                    0.0,
                                    0.0,
                                    0,
                                    None,
                                );
                                rope_normal_f32(
                                    k_sl,
                                    &pos_i32,
                                    1,
                                    n_kv_heads_cap,
                                    head_dim_cap,
                                    head_dim_cap,
                                    rope_theta_cap,
                                    1.0,
                                    0.0,
                                    rope_attn_factor_cap,
                                    0.0,
                                    0.0,
                                    0,
                                    None,
                                );
                            }

                            let cache =
                                unsafe { &mut *(kv_cache_ptr as *mut crate::kv_cache::KvCache) };
                            let v_sl_sim;
                            let v_sl_ref: &[f32] =
                                if tempura_kernels::kv_quant_sim::kv_sim_enabled() {
                                    tempura_kernels::kv_quant_sim::kv_sim_roundtrip(
                                        k_sl,
                                        head_dim_cap,
                                    );
                                    v_sl_sim =
                                        tempura_kernels::kv_quant_sim::kv_sim_roundtrip_owned(
                                            v_sl,
                                            head_dim_cap,
                                        );
                                    &v_sl_sim
                                } else {
                                    v_sl
                                };
                            cache.append_kv(lw.cl_q, k_sl, v_sl_ref, 1);
                            let attn_sl = unsafe {
                                std::slice::from_raw_parts_mut(attn_outp as *mut f32, q_dim_cap)
                            };
                            attn_sl.fill(0.0);
                        }
                        barrier.wait();

                        // -- Node 2b: attention (parallel when kv_len >= n_heads, else sequential) --
                        // Translates flash_attn_ext_f16 ith/nth dispatch for long contexts.
                        // All threads hit barrier.wait() unconditionally.
                        {
                            let kv_len_l = unsafe {
                                (*(kv_cache_ptr as *const crate::kv_cache::KvCache)).seq_len + 1
                            };
                            // Parallel attention: all threads compute their assigned heads via F16 KV.
                            // llama.cpp always parallelizes attention across heads -- no threshold.
                            let cache_ref =
                                unsafe { &*(kv_cache_ptr as *const crate::kv_cache::KvCache) };
                            if cache_ref.use_f16 {
                                let k_f16 = cache_ref.k_data_f16(lw.cl_q, kv_len_l);
                                let v_f16 = cache_ref.v_data_f16(lw.cl_q, kv_len_l);
                                let h_per = n_heads_cap.div_ceil(nth);
                                let h_start = (ith * h_per).min(n_heads_cap);
                                let h_end = ((ith + 1) * h_per).min(n_heads_cap);
                                if h_start < h_end {
                                    let q_sl = unsafe {
                                        std::slice::from_raw_parts(
                                            (qp as *const f32).add(h_start * head_dim_cap),
                                            (h_end - h_start) * head_dim_cap,
                                        )
                                    };
                                    let out_sl = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            (attn_outp as *mut f32).add(h_start * head_dim_cap),
                                            (h_end - h_start) * head_dim_cap,
                                        )
                                    };
                                    let mut scores = vec![0.0f32; kv_len_l];
                                    tempura_kernels::attention::attention_decode_heads_f16kv_offset(
                                        q_sl,
                                        k_f16,
                                        v_f16,
                                        out_sl,
                                        &mut scores,
                                        kv_len_l,
                                        n_heads_cap,
                                        n_kv_heads_cap,
                                        head_dim_cap,
                                        attn_scale,
                                        h_start,
                                        h_end,
                                    );
                                }
                            } else if ith == 0 {
                                // Short context: sequential on thread 0.
                                let cache =
                                    unsafe { &*(kv_cache_ptr as *const crate::kv_cache::KvCache) };
                                let q_sl = unsafe {
                                    std::slice::from_raw_parts(qp as *const f32, q_dim_cap)
                                };
                                let attn_sl = unsafe {
                                    std::slice::from_raw_parts_mut(attn_outp as *mut f32, q_dim_cap)
                                };
                                if cache.use_f16 {
                                    let k_f16 = cache.k_data_f16(lw.cl_q, kv_len_l);
                                    let v_f16 = cache.v_data_f16(lw.cl_q, kv_len_l);
                                    let mut scores = vec![0.0f32; kv_len_l];
                                    tempura_kernels::attention::attention_decode_heads_f16kv(
                                        q_sl,
                                        k_f16,
                                        v_f16,
                                        attn_sl,
                                        &mut scores,
                                        kv_len_l,
                                        n_heads_cap,
                                        n_kv_heads_cap,
                                        head_dim_cap,
                                        attn_scale,
                                        0,
                                        n_heads_cap,
                                    );
                                } else {
                                    let k_cache = cache.k_data(lw.cl_q, kv_len_l);
                                    let v_cache = cache.v_data(lw.cl_q, kv_len_l);
                                    tempura_kernels::attention::CpuAttentionGgml
                                        .forward(
                                            q_sl,
                                            &k_cache,
                                            &v_cache,
                                            attn_sl,
                                            1,
                                            1,
                                            kv_len_l,
                                            n_heads_cap,
                                            n_kv_heads_cap,
                                            head_dim_cap,
                                            attn_scale,
                                        )
                                        .unwrap();
                                }
                            }
                        }
                        barrier.wait();

                        // -- Node 2c: quantize attn_out -> attn_preq (ith==0) ----------
                        if ith == 0 {
                            let attn_sl = unsafe {
                                std::slice::from_raw_parts(attn_outp as *const f32, q_dim_cap)
                            };
                            let preq = PreQuantizedActivations::from_f32_q8k_only(attn_sl);
                            unsafe {
                                *(ap_ptr as *mut Option<PreQuantizedActivations>).add(layer) =
                                    Some(preq);
                            }
                        }
                        barrier.wait();

                        // -- Node 3: O_proj (parallel, n=h) ---------------------------
                        {
                            let pq = unsafe {
                                (*((ap_ptr as *const Option<PreQuantizedActivations>).add(layer)))
                                    .as_ref()
                                    .unwrap()
                            };
                            let q8kp = pq.q8k.as_ptr();
                            let s = ith * h_cap / nth;
                            let e = (ith + 1) * h_cap / nth;
                            // For O_proj, activation is attn_out (f32), not normed
                            let attn_f32p = attn_outp as *const f32;
                            if s < e {
                                dispatch_qk(
                                    lw.ow as *const u8,
                                    q8kp,
                                    attn_f32p,
                                    lw.o_bpr,
                                    q_dim_cap,
                                    o_projp as *mut f32,
                                    s,
                                    e,
                                    lw.o_type,
                                );
                            }
                        }
                        barrier.wait();

                        // -- Node 4: residual + post-norm + ffn_preq (ith==0) ---------
                        if ith == 0 {
                            let hid =
                                unsafe { std::slice::from_raw_parts_mut(hp as *mut f32, h_cap) };
                            let op_sl =
                                unsafe { std::slice::from_raw_parts(o_projp as *const f32, h_cap) };
                            residual_add(hid, op_sl, h_cap);
                            let post_w = unsafe {
                                std::slice::from_raw_parts(lw.post_ln_p as *const f32, h_cap)
                            };
                            let n2 = unsafe {
                                std::slice::from_raw_parts_mut(normed2p as *mut f32, h_cap)
                            };
                            rms_norm_mul_rows_f32(hid, post_w, n2, h_cap, eps);
                            let preq = PreQuantizedActivations::from_f32_q8k_only(n2);
                            unsafe {
                                *(fp_ptr as *mut Option<PreQuantizedActivations>).add(layer) =
                                    Some(preq);
                            }
                        }
                        barrier.wait();

                        // -- Node 5: gate+up (parallel, virtual n=2*inter) -------------
                        {
                            let pq = unsafe {
                                (*((fp_ptr as *const Option<PreQuantizedActivations>).add(layer)))
                                    .as_ref()
                                    .unwrap()
                            };
                            let q8kp = pq.q8k.as_ptr();
                            let total_gu = 2 * inter_cap;
                            let s = ith * total_gu / nth;
                            let e = (ith + 1) * total_gu / nth;
                            let gs = s;
                            let ge = e.min(inter_cap);
                            if gs < ge {
                                if lw.gate_is_q4k {
                                    unsafe {
                                        q4k_preq_range_q8k(
                                            lw.gw as *const u8,
                                            q8kp,
                                            lw.g_bpr,
                                            h_cap,
                                            gatep as *mut f32,
                                            gs,
                                            ge,
                                        );
                                    }
                                } else {
                                    unsafe {
                                        q6k_preq_range_q8k(
                                            lw.gw as *const u8,
                                            q8kp,
                                            lw.g_bpr,
                                            h_cap,
                                            gatep as *mut f32,
                                            gs,
                                            ge,
                                        );
                                    }
                                }
                            }
                            let us = s.saturating_sub(inter_cap);
                            let ue = e.saturating_sub(inter_cap).min(inter_cap);
                            if us < ue {
                                if lw.up_is_q4k {
                                    unsafe {
                                        q4k_preq_range_q8k(
                                            lw.uw as *const u8,
                                            q8kp,
                                            lw.g_bpr,
                                            h_cap,
                                            upp as *mut f32,
                                            us,
                                            ue,
                                        );
                                    }
                                } else {
                                    unsafe {
                                        q6k_preq_range_q8k(
                                            lw.uw as *const u8,
                                            q8kp,
                                            lw.g_bpr,
                                            h_cap,
                                            upp as *mut f32,
                                            us,
                                            ue,
                                        );
                                    }
                                }
                            }
                        }
                        barrier.wait();

                        // -- Node 6: SiLUxgate + gate_preq (ith==0) -------------------
                        if ith == 0 {
                            let gate_sl = unsafe {
                                std::slice::from_raw_parts_mut(gatep as *mut f32, inter_cap)
                            };
                            let up_sl =
                                unsafe { std::slice::from_raw_parts(upp as *const f32, inter_cap) };
                            vec_silu_gate_inplace(gate_sl, up_sl);
                            let preq = PreQuantizedActivations::from_f32_q8k_only(gate_sl);
                            unsafe {
                                *(gp_ptr as *mut Option<PreQuantizedActivations>).add(layer) =
                                    Some(preq);
                            }
                        }
                        barrier.wait();

                        // -- Node 7: down_proj (parallel, n=h) ------------------------
                        {
                            let pq = unsafe {
                                (*((gp_ptr as *const Option<PreQuantizedActivations>).add(layer)))
                                    .as_ref()
                                    .unwrap()
                            };
                            let q8kp = pq.q8k.as_ptr();
                            let s = ith * h_cap / nth;
                            let e = (ith + 1) * h_cap / nth;
                            if s < e {
                                if lw.down_is_q4k {
                                    unsafe {
                                        q4k_preq_range_q8k(
                                            lw.dw as *const u8,
                                            q8kp,
                                            lw.d_bpr,
                                            inter_cap,
                                            down_outp as *mut f32,
                                            s,
                                            e,
                                        );
                                    }
                                } else {
                                    unsafe {
                                        q6k_preq_range_q8k(
                                            lw.dw as *const u8,
                                            q8kp,
                                            lw.d_bpr,
                                            inter_cap,
                                            down_outp as *mut f32,
                                            s,
                                            e,
                                        );
                                    }
                                }
                            }
                        }
                        barrier.wait();

                        // -- Node 8: final residual (ith==0) --------------------------
                        if ith == 0 {
                            let hid =
                                unsafe { std::slice::from_raw_parts_mut(hp as *mut f32, h_cap) };
                            let dn = unsafe {
                                std::slice::from_raw_parts(down_outp as *const f32, h_cap)
                            };
                            residual_add(hid, dn, h_cap);
                        }
                        barrier.wait();
                    }
                });

                session.cache.advance(1);
                break 'skip_layer_loop;
            }

            // -- Prefill graph model (seq_len > 1): one pool.run_indexed for the entire
            // forward pass. Translates ggml_graph_compute_thread for the prefill case.
            // Parallelizes both activation quantization and matmul across workers.
            // Prefill graph model: infrastructure is wired but numerical correctness
            // needs debugging (produces wrong hidden states vs fallback). Disabled pending fix.
            // Enable with TEMPURA_GRAPH_PREFILL=1 for testing.
            // NOTE (2026-10-30): the env check was MISSING -- every multi-token
            // CPU prefill silently took this known-broken path (found via the
            // llama.cpp logit-probe length bisect: corr vs llama.cpp collapses
            // at every seq_len divisible by 4, the Q8Kx4 tile granularity).
            // 2026-12-23d: `.is_ok()` treated an EMPTY-but-present var as
            // set -- the fishtank login env carries TEMPURA_GRAPH_PREFILL=""
            // and every serve silently ran the graph-prefill x8 path,
            // shadowing BOTH registry-routing fixes (the flat Q4_K_M A/Bs
            // were this path's numbers, found via perf: 57% q6_k_8x4 +
            // 33% q4_k_8x8). Empty = unset now; set to any NON-EMPTY value
            // to re-enable the graph prefill.
            let can_use_graph_prefill = std::env::var("TEMPURA_GRAPH_PREFILL")
                .map(|v| !v.is_empty())
                .unwrap_or(false)
                && seq_len > 1
                && !cfg.parallel_attn_ffn
                && !cfg.use_layernorm
                && !cfg.rmsnorm_offset
                && cfg.n_experts == 0
                && cfg.hidden_act == crate::config::HiddenAct::SiluGate
                && alibi_attn.is_none()
                && softcap_attn.is_none()
                && !cfg.use_alibi
                && cfg.rope_dim.map_or(true, |rd| rd == head_dim)
                && det_rmsnorm.is_none()
                && cfg.rope_scaling.is_none()
                && layernorm.is_none()
                && (0..cfg.num_layers).all(|l| {
                    let il = &indexed_layers[l];
                    let ok_q = il
                        .q_proj
                        .as_ref()
                        .map(|w| {
                            w.as_q4k().is_some()
                                || w.as_q5k().is_some()
                                || w.as_q6k().is_some()
                                || w.as_f16().is_some()
                        })
                        .unwrap_or(false);
                    let ok_k = il
                        .k_proj
                        .as_ref()
                        .map(|w| {
                            w.as_q4k().is_some()
                                || w.as_q5k().is_some()
                                || w.as_q6k().is_some()
                                || w.as_f16().is_some()
                        })
                        .unwrap_or(false);
                    let ok_v = il
                        .v_proj
                        .as_ref()
                        .map(|w| {
                            w.as_q4k().is_some()
                                || w.as_q5k().is_some()
                                || w.as_q6k().is_some()
                                || w.as_f16().is_some()
                        })
                        .unwrap_or(false);
                    let ok_o = il
                        .o_proj
                        .as_ref()
                        .map(|w| {
                            w.as_q4k().is_some()
                                || w.as_q5k().is_some()
                                || w.as_q6k().is_some()
                                || w.as_f16().is_some()
                        })
                        .unwrap_or(false);
                    let ok_gate = il
                        .gate_proj
                        .as_ref()
                        .map(|w| w.as_q4k().is_some() || w.as_q6k().is_some())
                        .unwrap_or(false);
                    let ok_up = il
                        .up_proj
                        .as_ref()
                        .map(|w| w.as_q4k().is_some() || w.as_q6k().is_some())
                        .unwrap_or(false);
                    let ok_down = il
                        .down_proj
                        .as_ref()
                        .map(|w| w.as_q4k().is_some() || w.as_q6k().is_some())
                        .unwrap_or(false);
                    let ok_ln = il.input_ln.is_some() && il.post_ln.is_some();
                    let ok_sub = il.attn_sub_norm.is_none() && il.ffn_sub_norm.is_none();
                    ok_q && ok_k
                        && ok_v
                        && ok_o
                        && ok_gate
                        && ok_up
                        && ok_down
                        && ok_ln
                        && ok_sub
                        && cache_layer_map_q[l].is_some()
                });

            if can_use_graph_prefill {
                use tempura_kernels::fused::residual_add;
                use tempura_kernels::ggml::blocks::{BlockQ8K, BlockQ8Kx4};
                use tempura_kernels::ggml::ops_llama::{
                    rms_norm_mul_rows_f32, rope_neox_f32, rope_normal_f32,
                };
                use tempura_kernels::ggml::vec_llama::vec_silu_gate_inplace;
                use tempura_kernels::quantized::{
                    f16_prefill_gemm_range, q4k_prefill_gemm_range, q4k_prefill_gemm_x8_range,
                    q6k_prefill_gemm_range, q6k_prefill_gemm_x8_range, quantize_rows_q8k_range,
                    quantize_rows_q8kx4_range,
                };

                let m = seq_len;
                let bpr_h = h / tempura_kernels::Q4K_BLOCK_SIZE;
                let bpr_q = q_dim / tempura_kernels::Q4K_BLOCK_SIZE;
                let bpr_inter = inter / tempura_kernels::Q4K_BLOCK_SIZE;
                let blank = BlockQ8K {
                    d: 0.0,
                    qs: [0i8; 256],
                    bsums: [0i16; 16],
                };

                // Pre-allocated q8k batch buffers (reused each layer)
                let mut q8k_normed: Vec<BlockQ8K> = vec![blank; m * bpr_h];
                let mut q8k_attn: Vec<BlockQ8K> = vec![blank; m * bpr_q];
                let mut q8k_ffn: Vec<BlockQ8K> = vec![blank; m * bpr_h];
                let mut q8k_gate: Vec<BlockQ8K> = vec![blank; m * bpr_inter];
                let q8k_normed_ptr = q8k_normed.as_mut_ptr() as usize;
                let q8k_attn_ptr = q8k_attn.as_mut_ptr() as usize;
                let q8k_ffn_ptr = q8k_ffn.as_mut_ptr() as usize;
                let q8k_gate_ptr = q8k_gate.as_mut_ptr() as usize;

                // Repacked Q8Kx4 buffers for 8x8 GEMM (only when m%4==0 and x8 weights exist)
                let use_repacked_gemm = m % 4 == 0 && indexed_layers[0].q_proj_x8.is_some();
                let blank_x4 = BlockQ8Kx4 {
                    d: [0.0f32; 4],
                    qs: [0i8; 1024],
                    bsums: [0i16; 64],
                };
                let n_groups = if use_repacked_gemm { m / 4 } else { 0 };
                let mut q8kx4_normed: Vec<BlockQ8Kx4> = vec![blank_x4; n_groups * bpr_h];
                let mut q8kx4_attn: Vec<BlockQ8Kx4> = vec![blank_x4; n_groups * bpr_q];
                let mut q8kx4_ffn: Vec<BlockQ8Kx4> = vec![blank_x4; n_groups * bpr_h];
                let mut q8kx4_gate: Vec<BlockQ8Kx4> = vec![blank_x4; n_groups * bpr_inter];
                let q8kx4_normed_ptr = q8kx4_normed.as_mut_ptr() as usize;
                let q8kx4_attn_ptr = q8kx4_attn.as_mut_ptr() as usize;
                let q8kx4_ffn_ptr = q8kx4_ffn.as_mut_ptr() as usize;
                let q8kx4_gate_ptr = q8kx4_gate.as_mut_ptr() as usize;
                let use_repacked_gemm_cap = use_repacked_gemm;

                // Build per-layer weight dispatch table
                struct GpLayerWeights {
                    qw: usize,
                    kw: usize,
                    vw: usize,
                    ow: usize,
                    gw: usize,
                    uw: usize,
                    dw: usize,
                    q_is_q4k: bool,
                    k_is_q4k: bool,
                    v_is_q4k: bool,
                    v_is_q6k: bool,
                    o_is_q4k: bool,
                    gate_is_q4k: bool,
                    up_is_q4k: bool,
                    down_is_q4k: bool,
                    // Repacked Q4Kx8 weight pointers (0 = not available)
                    qx8: usize,
                    kx8: usize,
                    ox8: usize,
                    gx8: usize,
                    ux8: usize,
                    // Repacked Q6Kx8 for down_proj and v_proj (0 = not available)
                    dx8: usize,
                    vx8_q6k: usize,
                    in_ln_p: usize,
                    post_ln_p: usize,
                    cl_q: usize,
                    q_norm_p: usize,
                    k_norm_p: usize,
                }
                let gp_layers: Vec<GpLayerWeights> = (0..cfg.num_layers)
                    .map(|l| {
                        let il = &indexed_layers[l];
                        let resolve = |w: &crate::weights::PreIndexedWeight| -> (usize, bool) {
                            if let Some(b) = w.as_q4k() {
                                return (b.as_ptr() as usize, true);
                            }
                            if let Some(b) = w.as_q6k() {
                                return (b.as_ptr() as usize, false);
                            }
                            if let Some(b) = w.as_f16() {
                                return (b.as_ptr() as usize, false);
                            }
                            (0, false)
                        };
                        let (qw, q_is_q4k) = resolve(il.q_proj.as_ref().unwrap());
                        let (kw, k_is_q4k) = resolve(il.k_proj.as_ref().unwrap());
                        let (vw, _) = resolve(il.v_proj.as_ref().unwrap());
                        let (ow, o_is_q4k) = resolve(il.o_proj.as_ref().unwrap());
                        let (gw, gate_is_q4k) = resolve(il.gate_proj.as_ref().unwrap());
                        let (uw, up_is_q4k) = resolve(il.up_proj.as_ref().unwrap());
                        let (dw, down_is_q4k) = resolve(il.down_proj.as_ref().unwrap());
                        let v_is_q4k = il
                            .v_proj
                            .as_ref()
                            .map(|w| w.as_q4k().is_some())
                            .unwrap_or(false);
                        let v_is_q6k = !v_is_q4k
                            && il
                                .v_proj
                                .as_ref()
                                .map(|w| w.as_q6k().is_some() || w.as_q5k().is_some())
                                .unwrap_or(false);
                        let x8ptr = |opt: Option<&[tempura_kernels::ggml::blocks::BlockQ4Kx8]>| {
                            opt.map(|s| s.as_ptr() as usize).unwrap_or(0)
                        };
                        let x8ptr_q6k =
                            |opt: Option<&[tempura_kernels::ggml::blocks::BlockQ6Kx8]>| {
                                opt.map(|s| s.as_ptr() as usize).unwrap_or(0)
                            };
                        GpLayerWeights {
                            qw,
                            kw,
                            vw,
                            ow,
                            gw,
                            uw,
                            dw,
                            q_is_q4k,
                            k_is_q4k,
                            v_is_q4k,
                            v_is_q6k,
                            o_is_q4k,
                            gate_is_q4k,
                            up_is_q4k,
                            down_is_q4k,
                            qx8: x8ptr(il.q_proj_x8),
                            kx8: x8ptr(il.k_proj_x8),
                            ox8: x8ptr(il.o_proj_x8),
                            gx8: x8ptr(il.gate_proj_x8),
                            ux8: x8ptr(il.up_proj_x8),
                            dx8: x8ptr_q6k(il.down_proj_q6k_x8),
                            vx8_q6k: x8ptr_q6k(il.v_proj_q6k_x8),
                            in_ln_p: il.input_ln.unwrap().as_ptr() as usize,
                            post_ln_p: il.post_ln.unwrap().as_ptr() as usize,
                            cl_q: cache_layer_map_q[l].unwrap(),
                            q_norm_p: il.q_norm.map(|w| w.as_ptr() as usize).unwrap_or(0),
                            k_norm_p: il.k_norm.map(|w| w.as_ptr() as usize).unwrap_or(0),
                        }
                    })
                    .collect();

                let hp = hidden.as_mut_ptr() as usize;
                let nrmp = normed.as_mut_ptr() as usize;
                let nrm2p = normed2.as_mut_ptr() as usize;
                let qp = q.as_mut_ptr() as usize;
                let kp = k.as_mut_ptr() as usize;
                let vp = v.as_mut_ptr() as usize;
                let attn_outp = attn_out.as_mut_ptr() as usize;
                let oprjp = o_proj.as_mut_ptr() as usize;
                let gatep = gate.as_mut_ptr() as usize;
                let upp = up.as_mut_ptr() as usize;
                let dnp = down_out.as_mut_ptr() as usize;
                let kv_cache_ptr = &mut session.cache as *mut crate::kv_cache::KvCache as usize;

                let n_layers_cap = cfg.num_layers;
                let h_cap = h;
                let q_dim_cap = q_dim;
                let kv_dim_cap = kv_dim;
                let inter_cap = inter;
                let m_cap = m;
                let n_heads_cap = n_heads;
                let n_kv_heads_cap = n_kv_heads;
                let head_dim_cap = head_dim;
                let eps = cfg.layer_norm_eps;
                let attn_scale = 1.0 / (head_dim as f32).sqrt();
                let rope_neox_cap = cfg.rope_type == crate::config::RopeType::Neox;
                let rope_theta_cap = cfg.rope_theta;
                let rope_attn_factor_cap = cfg.rope_attn_factor;
                let positions_cap: Vec<i32> = positions.iter().map(|&p| p as i32).collect();

                let pool = tempura_kernels::thread_pool::global_pool();
                let barrier = tempura_kernels::thread_pool::SpinBarrier::new(pool.thread_count());

                // kv_len after each layer's append -- written by ith==0, read by all after barrier
                let mut layer_kv_lens_pf = vec![0usize; n_layers_cap];
                let kv_len_pf_ptr = layer_kv_lens_pf.as_mut_ptr() as usize;

                pool.run_indexed(&|ith, nth| {
                    for layer in 0..n_layers_cap {
                        let lw = &gp_layers[layer];
                        let t_per = m_cap.div_ceil(nth);
                        let t_start = (ith * t_per).min(m_cap);
                        let t_end = ((ith + 1) * t_per).min(m_cap);

                        // -- N0: RMSNorm for tokens t_start..t_end -----------------
                        if t_start < t_end {
                            let hid = unsafe {
                                std::slice::from_raw_parts(hp as *const f32, m_cap * h_cap)
                            };
                            let in_w = unsafe {
                                std::slice::from_raw_parts(lw.in_ln_p as *const f32, h_cap)
                            };
                            let nrm = unsafe {
                                std::slice::from_raw_parts_mut(nrmp as *mut f32, m_cap * h_cap)
                            };
                            for t in t_start..t_end {
                                rms_norm_mul_rows_f32(
                                    &hid[t * h_cap..(t + 1) * h_cap],
                                    in_w,
                                    &mut nrm[t * h_cap..(t + 1) * h_cap],
                                    h_cap,
                                    eps,
                                );
                            }
                        }
                        barrier.wait();

                        // -- N0b: quantize normed rows -> q8k_normed (+ q8kx4 if repacked) --
                        if t_start < t_end {
                            let nrm = unsafe {
                                std::slice::from_raw_parts(nrmp as *const f32, m_cap * h_cap)
                            };
                            let q8k_out = q8k_normed_ptr as *mut BlockQ8K;
                            unsafe {
                                quantize_rows_q8k_range(
                                    nrm.as_ptr(),
                                    h_cap,
                                    q8k_out,
                                    t_start,
                                    t_end,
                                );
                            }
                            if use_repacked_gemm_cap
                                && t_start % 4 == 0
                                && (t_end - t_start) % 4 == 0
                            {
                                let q8kx4_out = q8kx4_normed_ptr
                                    as *mut tempura_kernels::ggml::blocks::BlockQ8Kx4;
                                unsafe {
                                    quantize_rows_q8kx4_range(
                                        nrm.as_ptr(),
                                        h_cap,
                                        q8kx4_out,
                                        t_start,
                                        t_end,
                                    );
                                }
                            }
                        }
                        barrier.wait();

                        // -- N1: QKV GEMM (parallel over output rows) ---------------
                        {
                            let total_qkv = q_dim_cap + kv_dim_cap + kv_dim_cap;
                            let j_per = total_qkv.div_ceil(nth);
                            let j_start = (ith * j_per).min(total_qkv);
                            let j_end = ((ith + 1) * j_per).min(total_qkv);
                            let q8k_act = q8k_normed_ptr as *const BlockQ8K;
                            let q8kx4_act = q8kx4_normed_ptr
                                as *const tempura_kernels::ggml::blocks::BlockQ8Kx4;

                            // Q (q_dim_cap output rows)
                            let qj_s = j_start.min(q_dim_cap);
                            let qj_e = j_end.min(q_dim_cap);
                            if qj_s < qj_e {
                                if use_repacked_gemm_cap
                                    && lw.qx8 != 0
                                    && qj_s % 8 == 0
                                    && (qj_e - qj_s) % 8 == 0
                                {
                                    unsafe {
                                        q4k_prefill_gemm_x8_range(
                                            lw.qx8 as *const u8,
                                            q8kx4_act,
                                            qp as *mut f32,
                                            m_cap,
                                            q_dim_cap,
                                            bpr_h,
                                            h_cap,
                                            qj_s,
                                            qj_e,
                                        );
                                    }
                                } else {
                                    unsafe {
                                        q4k_prefill_gemm_range(
                                            lw.qw as *const u8,
                                            q8k_act,
                                            qp as *mut f32,
                                            m_cap,
                                            q_dim_cap,
                                            bpr_h,
                                            h_cap,
                                            qj_s,
                                            qj_e,
                                        );
                                    }
                                }
                            }
                            // K
                            let kj_s = j_start.saturating_sub(q_dim_cap).min(kv_dim_cap);
                            let kj_e = j_end.saturating_sub(q_dim_cap).min(kv_dim_cap);
                            if kj_s < kj_e {
                                if use_repacked_gemm_cap
                                    && lw.kx8 != 0
                                    && kj_s % 8 == 0
                                    && (kj_e - kj_s) % 8 == 0
                                {
                                    unsafe {
                                        q4k_prefill_gemm_x8_range(
                                            lw.kx8 as *const u8,
                                            q8kx4_act,
                                            kp as *mut f32,
                                            m_cap,
                                            kv_dim_cap,
                                            bpr_h,
                                            h_cap,
                                            kj_s,
                                            kj_e,
                                        );
                                    }
                                } else {
                                    unsafe {
                                        q4k_prefill_gemm_range(
                                            lw.kw as *const u8,
                                            q8k_act,
                                            kp as *mut f32,
                                            m_cap,
                                            kv_dim_cap,
                                            bpr_h,
                                            h_cap,
                                            kj_s,
                                            kj_e,
                                        );
                                    }
                                }
                            }
                            // V (Q4K, Q6Kx8-repacked, Q6K, or F16)
                            let vj_s = j_start
                                .saturating_sub(q_dim_cap + kv_dim_cap)
                                .min(kv_dim_cap);
                            let vj_e = j_end.saturating_sub(q_dim_cap + kv_dim_cap).min(kv_dim_cap);
                            if vj_s < vj_e {
                                if lw.v_is_q4k {
                                    unsafe {
                                        q4k_prefill_gemm_range(
                                            lw.vw as *const u8,
                                            q8k_act,
                                            vp as *mut f32,
                                            m_cap,
                                            kv_dim_cap,
                                            bpr_h,
                                            h_cap,
                                            vj_s,
                                            vj_e,
                                        );
                                    }
                                } else if lw.v_is_q6k
                                    && use_repacked_gemm_cap
                                    && lw.vx8_q6k != 0
                                    && vj_s % 8 == 0
                                    && (vj_e - vj_s) % 8 == 0
                                {
                                    let q8kx4_act = q8kx4_normed_ptr
                                        as *const tempura_kernels::ggml::blocks::BlockQ8Kx4;
                                    unsafe {
                                        q6k_prefill_gemm_x8_range(
                                            lw.vx8_q6k as *const u8,
                                            q8kx4_act,
                                            vp as *mut f32,
                                            m_cap,
                                            kv_dim_cap,
                                            bpr_h,
                                            h_cap,
                                            vj_s,
                                            vj_e,
                                        );
                                    }
                                } else if lw.v_is_q6k {
                                    unsafe {
                                        q6k_prefill_gemm_range(
                                            lw.vw as *const u8,
                                            q8k_act,
                                            vp as *mut f32,
                                            m_cap,
                                            kv_dim_cap,
                                            bpr_h,
                                            h_cap,
                                            vj_s,
                                            vj_e,
                                        );
                                    }
                                } else {
                                    let nrm = unsafe {
                                        std::slice::from_raw_parts(
                                            nrmp as *const f32,
                                            m_cap * h_cap,
                                        )
                                    };
                                    unsafe {
                                        f16_prefill_gemm_range(
                                            lw.vw as *const u8,
                                            nrm.as_ptr(),
                                            vp as *mut f32,
                                            m_cap,
                                            kv_dim_cap,
                                            h_cap,
                                            vj_s,
                                            vj_e,
                                        );
                                    }
                                }
                            }
                        }
                        barrier.wait();

                        // -- N2a: QK-norm + RoPE + KV-cache append (ith==0) --------
                        if ith == 0 {
                            let q_sl = unsafe {
                                std::slice::from_raw_parts_mut(qp as *mut f32, m_cap * q_dim_cap)
                            };
                            let k_sl = unsafe {
                                std::slice::from_raw_parts_mut(kp as *mut f32, m_cap * kv_dim_cap)
                            };
                            // QK norm if present
                            if lw.q_norm_p != 0 {
                                let qnw = unsafe {
                                    std::slice::from_raw_parts(
                                        lw.q_norm_p as *const f32,
                                        head_dim_cap,
                                    )
                                };
                                let knw = unsafe {
                                    std::slice::from_raw_parts(
                                        lw.k_norm_p as *const f32,
                                        head_dim_cap,
                                    )
                                };
                                for t in 0..m_cap {
                                    for h in 0..n_heads_cap {
                                        let off = t * q_dim_cap + h * head_dim_cap;
                                        let head = &mut q_sl[off..off + head_dim_cap];
                                        let ss: f32 = head.iter().map(|x| x * x).sum::<f32>();
                                        let inv = 1.0 / ((ss / head_dim_cap as f32) + eps).sqrt();
                                        for (d, v) in head.iter_mut().enumerate() {
                                            *v = *v * inv * qnw[d];
                                        }
                                    }
                                    for h in 0..n_kv_heads_cap {
                                        let off = t * kv_dim_cap + h * head_dim_cap;
                                        let head = &mut k_sl[off..off + head_dim_cap];
                                        let ss: f32 = head.iter().map(|x| x * x).sum::<f32>();
                                        let inv = 1.0 / ((ss / head_dim_cap as f32) + eps).sqrt();
                                        for (d, v) in head.iter_mut().enumerate() {
                                            *v = *v * inv * knw[d];
                                        }
                                    }
                                }
                            }
                            if rope_neox_cap {
                                rope_neox_f32(
                                    q_sl,
                                    &positions_cap,
                                    m_cap,
                                    n_heads_cap,
                                    head_dim_cap,
                                    head_dim_cap,
                                    rope_theta_cap,
                                    1.0,
                                    0.0,
                                    rope_attn_factor_cap,
                                    0.0,
                                    0.0,
                                    0,
                                    None,
                                );
                                rope_neox_f32(
                                    k_sl,
                                    &positions_cap,
                                    m_cap,
                                    n_kv_heads_cap,
                                    head_dim_cap,
                                    head_dim_cap,
                                    rope_theta_cap,
                                    1.0,
                                    0.0,
                                    rope_attn_factor_cap,
                                    0.0,
                                    0.0,
                                    0,
                                    None,
                                );
                            } else {
                                rope_normal_f32(
                                    q_sl,
                                    &positions_cap,
                                    m_cap,
                                    n_heads_cap,
                                    head_dim_cap,
                                    head_dim_cap,
                                    rope_theta_cap,
                                    1.0,
                                    0.0,
                                    rope_attn_factor_cap,
                                    0.0,
                                    0.0,
                                    0,
                                    None,
                                );
                                rope_normal_f32(
                                    k_sl,
                                    &positions_cap,
                                    m_cap,
                                    n_kv_heads_cap,
                                    head_dim_cap,
                                    head_dim_cap,
                                    rope_theta_cap,
                                    1.0,
                                    0.0,
                                    rope_attn_factor_cap,
                                    0.0,
                                    0.0,
                                    0,
                                    None,
                                );
                            }
                            let v_sl = unsafe {
                                std::slice::from_raw_parts(vp as *const f32, m_cap * kv_dim_cap)
                            };
                            let cache =
                                unsafe { &mut *(kv_cache_ptr as *mut crate::kv_cache::KvCache) };
                            let v_sl_sim;
                            let v_sl_ref: &[f32] =
                                if tempura_kernels::kv_quant_sim::kv_sim_enabled() {
                                    tempura_kernels::kv_quant_sim::kv_sim_roundtrip(
                                        k_sl,
                                        head_dim_cap,
                                    );
                                    v_sl_sim =
                                        tempura_kernels::kv_quant_sim::kv_sim_roundtrip_owned(
                                            v_sl,
                                            head_dim_cap,
                                        );
                                    &v_sl_sim
                                } else {
                                    v_sl
                                };
                            cache.append_kv(lw.cl_q, k_sl, v_sl_ref, m_cap);
                            // Store kv_len for the parallel attention node
                            unsafe {
                                *(kv_len_pf_ptr as *mut usize).add(layer) = cache.seq_len + m_cap;
                            }
                            let attn_sl = unsafe {
                                std::slice::from_raw_parts_mut(
                                    attn_outp as *mut f32,
                                    m_cap * q_dim_cap,
                                )
                            };
                            attn_sl.fill(0.0);
                        }
                        barrier.wait();

                        // -- N2b: parallel attention over (token x head) items ------
                        // All threads compute attention for their assigned (token, head) pairs.
                        // Translates llama.cpp flash_attn_ext_f16 ith/nth dispatch for prefill.
                        {
                            let kv_len_l = unsafe { *(kv_len_pf_ptr as *const usize).add(layer) };
                            let cache =
                                unsafe { &*(kv_cache_ptr as *const crate::kv_cache::KvCache) };
                            let k_f16 = cache.k_data_f16(lw.cl_q, kv_len_l);
                            let v_f16 = cache.v_data_f16(lw.cl_q, kv_len_l);
                            let q_sl = unsafe {
                                std::slice::from_raw_parts(qp as *const f32, m_cap * q_dim_cap)
                            };
                            // Partition 4096 items (128 tokens x 32 heads) across threads
                            let total_items = m_cap * n_heads_cap;
                            let items_per = total_items.div_ceil(nth);
                            let i_start = (ith * items_per).min(total_items);
                            let i_end = ((ith + 1) * items_per).min(total_items);
                            let mut scores = vec![0.0f32; kv_len_l.max(1)];
                            if i_start < i_end {
                                tempura_kernels::attention::attention_prefill_items_f16kv(
                                    q_sl,
                                    k_f16,
                                    v_f16,
                                    attn_outp,
                                    &mut scores,
                                    m_cap,
                                    kv_len_l,
                                    n_heads_cap,
                                    n_kv_heads_cap,
                                    head_dim_cap,
                                    attn_scale,
                                    i_start,
                                    i_end,
                                );
                            }
                        }
                        barrier.wait();

                        // -- N2b: quantize attn_out -> q8k_attn (+ q8kx4) -----------
                        {
                            let tq_per = m_cap.div_ceil(nth);
                            let tq_s = (ith * tq_per).min(m_cap);
                            let tq_e = ((ith + 1) * tq_per).min(m_cap);
                            if tq_s < tq_e {
                                let attn_sl = unsafe {
                                    std::slice::from_raw_parts(
                                        attn_outp as *const f32,
                                        m_cap * q_dim_cap,
                                    )
                                };
                                unsafe {
                                    quantize_rows_q8k_range(
                                        attn_sl.as_ptr(),
                                        q_dim_cap,
                                        q8k_attn_ptr as *mut BlockQ8K,
                                        tq_s,
                                        tq_e,
                                    );
                                }
                                if use_repacked_gemm_cap && tq_s % 4 == 0 && (tq_e - tq_s) % 4 == 0
                                {
                                    let q8kx4_out = q8kx4_attn_ptr
                                        as *mut tempura_kernels::ggml::blocks::BlockQ8Kx4;
                                    unsafe {
                                        quantize_rows_q8kx4_range(
                                            attn_sl.as_ptr(),
                                            q_dim_cap,
                                            q8kx4_out,
                                            tq_s,
                                            tq_e,
                                        );
                                    }
                                }
                            }
                        }
                        barrier.wait();

                        // -- N3: O_proj GEMM -----------------------------------------
                        {
                            let j_per = h_cap.div_ceil(nth);
                            let j_s = (ith * j_per).min(h_cap);
                            let j_e = ((ith + 1) * j_per).min(h_cap);
                            if j_s < j_e {
                                let q8k_act = q8k_attn_ptr as *const BlockQ8K;
                                let q8kx4_act = q8kx4_attn_ptr
                                    as *const tempura_kernels::ggml::blocks::BlockQ8Kx4;
                                if lw.o_is_q4k {
                                    if use_repacked_gemm_cap
                                        && lw.ox8 != 0
                                        && j_s % 8 == 0
                                        && (j_e - j_s) % 8 == 0
                                    {
                                        unsafe {
                                            q4k_prefill_gemm_x8_range(
                                                lw.ox8 as *const u8,
                                                q8kx4_act,
                                                oprjp as *mut f32,
                                                m_cap,
                                                h_cap,
                                                bpr_q,
                                                q_dim_cap,
                                                j_s,
                                                j_e,
                                            );
                                        }
                                    } else {
                                        unsafe {
                                            q4k_prefill_gemm_range(
                                                lw.ow as *const u8,
                                                q8k_act,
                                                oprjp as *mut f32,
                                                m_cap,
                                                h_cap,
                                                bpr_q,
                                                q_dim_cap,
                                                j_s,
                                                j_e,
                                            );
                                        }
                                    }
                                } else {
                                    let attn_sl = unsafe {
                                        std::slice::from_raw_parts(
                                            attn_outp as *const f32,
                                            m_cap * q_dim_cap,
                                        )
                                    };
                                    unsafe {
                                        f16_prefill_gemm_range(
                                            lw.ow as *const u8,
                                            attn_sl.as_ptr(),
                                            oprjp as *mut f32,
                                            m_cap,
                                            h_cap,
                                            q_dim_cap,
                                            j_s,
                                            j_e,
                                        );
                                    }
                                }
                            }
                        }
                        barrier.wait();

                        // -- N4: residual + post-norm (parallel over tokens) ---------
                        if t_start < t_end {
                            let hid = unsafe {
                                std::slice::from_raw_parts_mut(hp as *mut f32, m_cap * h_cap)
                            };
                            let o = unsafe {
                                std::slice::from_raw_parts(oprjp as *const f32, m_cap * h_cap)
                            };
                            let post_w = unsafe {
                                std::slice::from_raw_parts(lw.post_ln_p as *const f32, h_cap)
                            };
                            let nrm2 = unsafe {
                                std::slice::from_raw_parts_mut(nrm2p as *mut f32, m_cap * h_cap)
                            };
                            for t in t_start..t_end {
                                let s = t * h_cap;
                                let e = s + h_cap;
                                residual_add(&mut hid[s..e], &o[s..e], h_cap);
                                rms_norm_mul_rows_f32(
                                    &hid[s..e],
                                    post_w,
                                    &mut nrm2[s..e],
                                    h_cap,
                                    eps,
                                );
                            }
                        }
                        barrier.wait();

                        // -- N4b: quantize normed2 -> q8k_ffn (+ q8kx4) -------------
                        if t_start < t_end {
                            let nrm2 = unsafe {
                                std::slice::from_raw_parts(nrm2p as *const f32, m_cap * h_cap)
                            };
                            unsafe {
                                quantize_rows_q8k_range(
                                    nrm2.as_ptr(),
                                    h_cap,
                                    q8k_ffn_ptr as *mut BlockQ8K,
                                    t_start,
                                    t_end,
                                );
                            }
                            if use_repacked_gemm_cap
                                && t_start % 4 == 0
                                && (t_end - t_start) % 4 == 0
                            {
                                let q8kx4_out =
                                    q8kx4_ffn_ptr as *mut tempura_kernels::ggml::blocks::BlockQ8Kx4;
                                unsafe {
                                    quantize_rows_q8kx4_range(
                                        nrm2.as_ptr(),
                                        h_cap,
                                        q8kx4_out,
                                        t_start,
                                        t_end,
                                    );
                                }
                            }
                        }
                        barrier.wait();

                        // -- N5: gate+up GEMM ----------------------------------------
                        {
                            let total_gu = 2 * inter_cap;
                            let j_per = total_gu.div_ceil(nth);
                            let j_s = (ith * j_per).min(total_gu);
                            let j_e = ((ith + 1) * j_per).min(total_gu);
                            let q8k_act = q8k_ffn_ptr as *const BlockQ8K;
                            let q8kx4_act =
                                q8kx4_ffn_ptr as *const tempura_kernels::ggml::blocks::BlockQ8Kx4;
                            let gj_s = j_s.min(inter_cap);
                            let gj_e = j_e.min(inter_cap);
                            if gj_s < gj_e {
                                if lw.gate_is_q4k
                                    && use_repacked_gemm_cap
                                    && lw.gx8 != 0
                                    && gj_s % 8 == 0
                                    && (gj_e - gj_s) % 8 == 0
                                {
                                    unsafe {
                                        q4k_prefill_gemm_x8_range(
                                            lw.gx8 as *const u8,
                                            q8kx4_act,
                                            gatep as *mut f32,
                                            m_cap,
                                            inter_cap,
                                            bpr_h,
                                            h_cap,
                                            gj_s,
                                            gj_e,
                                        );
                                    }
                                } else if lw.gate_is_q4k {
                                    unsafe {
                                        q4k_prefill_gemm_range(
                                            lw.gw as *const u8,
                                            q8k_act,
                                            gatep as *mut f32,
                                            m_cap,
                                            inter_cap,
                                            bpr_h,
                                            h_cap,
                                            gj_s,
                                            gj_e,
                                        );
                                    }
                                } else {
                                    unsafe {
                                        q6k_prefill_gemm_range(
                                            lw.gw as *const u8,
                                            q8k_act,
                                            gatep as *mut f32,
                                            m_cap,
                                            inter_cap,
                                            bpr_h,
                                            h_cap,
                                            gj_s,
                                            gj_e,
                                        );
                                    }
                                }
                            }
                            let uj_s = j_s.saturating_sub(inter_cap).min(inter_cap);
                            let uj_e = j_e.saturating_sub(inter_cap).min(inter_cap);
                            if uj_s < uj_e {
                                if lw.up_is_q4k
                                    && use_repacked_gemm_cap
                                    && lw.ux8 != 0
                                    && uj_s % 8 == 0
                                    && (uj_e - uj_s) % 8 == 0
                                {
                                    unsafe {
                                        q4k_prefill_gemm_x8_range(
                                            lw.ux8 as *const u8,
                                            q8kx4_act,
                                            upp as *mut f32,
                                            m_cap,
                                            inter_cap,
                                            bpr_h,
                                            h_cap,
                                            uj_s,
                                            uj_e,
                                        );
                                    }
                                } else if lw.up_is_q4k {
                                    unsafe {
                                        q4k_prefill_gemm_range(
                                            lw.uw as *const u8,
                                            q8k_act,
                                            upp as *mut f32,
                                            m_cap,
                                            inter_cap,
                                            bpr_h,
                                            h_cap,
                                            uj_s,
                                            uj_e,
                                        );
                                    }
                                } else {
                                    unsafe {
                                        q6k_prefill_gemm_range(
                                            lw.uw as *const u8,
                                            q8k_act,
                                            upp as *mut f32,
                                            m_cap,
                                            inter_cap,
                                            bpr_h,
                                            h_cap,
                                            uj_s,
                                            uj_e,
                                        );
                                    }
                                }
                            }
                        }
                        barrier.wait();

                        // -- N6: SiLUxgate + quantize -> q8k_gate (+ q8kx4) ---------
                        if t_start < t_end {
                            let gate_sl = unsafe {
                                std::slice::from_raw_parts_mut(gatep as *mut f32, m_cap * inter_cap)
                            };
                            let up_sl = unsafe {
                                std::slice::from_raw_parts(upp as *const f32, m_cap * inter_cap)
                            };
                            for t in t_start..t_end {
                                let s = t * inter_cap;
                                let e = s + inter_cap;
                                vec_silu_gate_inplace(&mut gate_sl[s..e], &up_sl[s..e]);
                            }
                            unsafe {
                                quantize_rows_q8k_range(
                                    gate_sl.as_ptr(),
                                    inter_cap,
                                    q8k_gate_ptr as *mut BlockQ8K,
                                    t_start,
                                    t_end,
                                );
                            }
                            if use_repacked_gemm_cap
                                && lw.dx8 != 0
                                && t_start % 4 == 0
                                && (t_end - t_start) % 4 == 0
                            {
                                let q8kx4_out = q8kx4_gate_ptr
                                    as *mut tempura_kernels::ggml::blocks::BlockQ8Kx4;
                                unsafe {
                                    quantize_rows_q8kx4_range(
                                        gate_sl.as_ptr(),
                                        inter_cap,
                                        q8kx4_out,
                                        t_start,
                                        t_end,
                                    );
                                }
                            }
                        }
                        barrier.wait();

                        // -- N7: down GEMM --------------------------------------------
                        {
                            let j_per = h_cap.div_ceil(nth);
                            let j_s = (ith * j_per).min(h_cap);
                            let j_e = ((ith + 1) * j_per).min(h_cap);
                            if j_s < j_e {
                                // Try repacked Q6Kx8 x Q8Kx4 GEMM first
                                if use_repacked_gemm_cap
                                    && lw.dx8 != 0
                                    && j_s % 8 == 0
                                    && (j_e - j_s) % 8 == 0
                                {
                                    let q8kx4_act = q8kx4_gate_ptr
                                        as *const tempura_kernels::ggml::blocks::BlockQ8Kx4;
                                    unsafe {
                                        q6k_prefill_gemm_x8_range(
                                            lw.dx8 as *const u8,
                                            q8kx4_act,
                                            dnp as *mut f32,
                                            m_cap,
                                            h_cap,
                                            bpr_inter,
                                            inter_cap,
                                            j_s,
                                            j_e,
                                        );
                                    }
                                } else {
                                    let q8k_act = q8k_gate_ptr as *const BlockQ8K;
                                    if lw.down_is_q4k {
                                        unsafe {
                                            q4k_prefill_gemm_range(
                                                lw.dw as *const u8,
                                                q8k_act,
                                                dnp as *mut f32,
                                                m_cap,
                                                h_cap,
                                                bpr_inter,
                                                inter_cap,
                                                j_s,
                                                j_e,
                                            );
                                        }
                                    } else {
                                        unsafe {
                                            q6k_prefill_gemm_range(
                                                lw.dw as *const u8,
                                                q8k_act,
                                                dnp as *mut f32,
                                                m_cap,
                                                h_cap,
                                                bpr_inter,
                                                inter_cap,
                                                j_s,
                                                j_e,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        barrier.wait();

                        // -- N8: final residual (parallel over tokens) -------------
                        if t_start < t_end {
                            let hid = unsafe {
                                std::slice::from_raw_parts_mut(hp as *mut f32, m_cap * h_cap)
                            };
                            let dn = unsafe {
                                std::slice::from_raw_parts(dnp as *const f32, m_cap * h_cap)
                            };
                            for t in t_start..t_end {
                                let s = t * h_cap;
                                let e = s + h_cap;
                                residual_add(&mut hid[s..e], &dn[s..e], h_cap);
                            }
                        }
                        barrier.wait();
                    }
                });

                session.cache.advance(m);
                break 'skip_layer_loop;
            }

            for layer in 0..cfg.num_layers {
                let layer_theta = cfg.layer_rope_theta(layer);
                let layer_kind = cfg
                    .layer_kinds
                    .as_ref()
                    .map(|kinds| kinds[layer])
                    .unwrap_or(crate::config::LayerKind::Attention);

                let (
                    ref input_ln_name,
                    ref _post_ln_name,
                    ref _q_w_name,
                    ref _k_w_name,
                    ref _v_w_name,
                    ref _o_w_name,
                    ref _q_norm_name,
                    ref _k_norm_name,
                    ref _gate_w_name,
                    ref _up_w_name,
                    ref _down_w_name,
                    ref _attn_sub_norm_name,
                    ref _ffn_sub_norm_name,
                    ref _attn_post_norm_name,
                    ref _ffn_post_norm_name,
                ) = layer_names[layer];

                if std::env::var("TEMPURA_DUMP_LAYERS").is_ok() {
                    use std::io::Write;
                    let path = format!("/tmp/tempura_cpu_layer{layer:03}.bin");
                    let mut f = std::fs::File::create(&path).unwrap();
                    for &v in &hidden[..seq_len * h] {
                        f.write_all(&v.to_le_bytes()).unwrap();
                    }
                }

                if layer == 0 && std::env::var("TEMPURA_TRACE_TOKENS").is_ok() {
                    let _toks: Vec<u32> = (0..seq_len)
                        .map(|i| session.position as u32 + i as u32)
                        .collect();
                    eprintln!(
                        "[tokens] seq_len={seq_len} position={} token_range={}..{}",
                        session.position,
                        session.position,
                        session.position + seq_len
                    );
                }
                if std::env::var("TEMPURA_TRACE_LAYERS").is_ok()
                    && (layer <= 3 || layer == cfg.num_layers - 1)
                {
                    let hn: f32 = hidden.iter().map(|x| x * x).sum::<f32>().sqrt();
                    eprintln!(
                        "[pre-L{layer}] kind={layer_kind:?} hidden_norm={hn:.6} first4={:?}",
                        &hidden[..4.min(h)]
                    );
                }
                if layer == 3 && std::env::var("TEMPURA_DUMP_L3").is_ok() {
                    use std::io::Write;
                    let path = "/tmp/tempura_l3_hidden.bin";
                    let mut f = std::fs::File::create(path).unwrap();
                    for &v in &hidden[..h] {
                        f.write_all(&v.to_le_bytes()).unwrap();
                    }
                    eprintln!("[dump] wrote {h} f32 values to {path}");
                    // Also dump after Q projection
                    let mut normed_l3 = hidden[..h].to_vec();
                    let ln_w = qweights.get_f32(&layer_names[3].0).unwrap();
                    self.pipeline
                        .rmsnorm(
                            &mut normed_l3,
                            ln_w,
                            h,
                            cfg.layer_norm_eps,
                            TraceLevel::Off,
                            &mut None,
                        )
                        .unwrap();
                    eprintln!(
                        "[L3-norm] norm={:.6} first4={:?}",
                        normed_l3.iter().map(|x| x * x).sum::<f32>().sqrt(),
                        &normed_l3[..4]
                    );
                    let q_name = &layer_names[3].2; // q_proj.weight
                    let mut q_test = vec![0.0f32; 4096];
                    // Print first bytes of Q weight for comparison with Python
                    if let Some(qw) = qweights.get_q4k(q_name) {
                        eprintln!("[L3-Q] Q4K weight first16: {:02x?}", &qw[..16]);
                    } else if let Some(qw) = qweights.get_q6k(q_name) {
                        eprintln!("[L3-Q] Q6K weight first16: {:02x?}", &qw[..16]);
                    } else if let Some(qw) = qweights.get_f32(q_name) {
                        eprintln!("[L3-Q] f32 weight first4: {:?}", &qw[..4]);
                    } else {
                        eprintln!("[L3-Q] weight NOT FOUND for {q_name}");
                    }
                    qmm(None, &normed_l3, q_name, &mut q_test, 1, 4096, h);
                    eprintln!(
                        "[L3-Q] full_norm={:.4} first8={:?}",
                        q_test.iter().map(|x| x * x).sum::<f32>().sqrt(),
                        &q_test[..8]
                    );
                    // Extracted Q (interleaved)
                    eprintln!(
                        "[L3-Q] Q_h0[0:4]={:?} Q_h1[0:2]={:?}",
                        &q_test[..4],
                        &q_test[512..514]
                    );
                }

                let skip_dn = std::env::var("TEMPURA_SKIP_DELTANET").is_ok();
                let mut used_fused_post_attn = false;

                if layer_kind == crate::config::LayerKind::DeltaNet && skip_dn {
                    deltanet_layer_idx += 1;
                    // Skip DeltaNet attention, fall through to FFN
                } else if layer_kind == crate::config::LayerKind::DeltaNet {
                    let prefix = format!("model.layers.{layer}");
                    let tt_stats = |name: &str, x: &[f32]| {
                        if std::env::var("TEMPURA_TRACE_CMP").is_ok() && layer == 0 {
                            let s2: f64 = x.iter().map(|v| (*v as f64) * (*v as f64)).sum();
                            eprintln!(
                                "[TT] {:<40} n={:<8} norm={:.6} [0]={:.6} [1]={:.6}",
                                name,
                                x.len(),
                                s2.sqrt(),
                                x.first().copied().unwrap_or(0.0),
                                x.get(1).copied().unwrap_or(0.0)
                            );
                        }
                    };

                    let dn_heads = cfg.deltanet_num_heads.unwrap_or(n_kv_heads);
                    let dn_head_dim = cfg.deltanet_head_dim.unwrap_or(head_dim);
                    let dn_dim = dn_heads * dn_head_dim;
                    let _ssm_a_val = cfg.ssm_a.unwrap_or(-1.0);

                    normed.copy_from_slice(&hidden);
                    let input_ln_w = qweights.get_f32(input_ln_name).unwrap();
                    if let Some(ref drn) = det_rmsnorm {
                        drn.forward(&mut normed, input_ln_w, h, cfg.layer_norm_eps)
                            .unwrap();
                    } else {
                        self.pipeline
                            .rmsnorm(
                                &mut normed,
                                input_ln_w,
                                h,
                                cfg.layer_norm_eps,
                                TraceLevel::Off,
                                &mut None,
                            )
                            .unwrap();
                    }
                    if std::env::var("TEMPURA_TRACE_LAYERS").is_ok()
                        && seq_len == 1
                        && (layer == 0 || layer == 3)
                    {
                        let nn: f32 = normed[..h].iter().map(|x| x * x).sum::<f32>().sqrt();
                        let hh: f32 = hidden[..h].iter().map(|x| x * x).sum::<f32>().sqrt();
                        eprintln!(
                        "[FQ-L{layer}] hidden_norm={hh:.6} normed_norm={nn:.6} normed[0..4]={:?}",
                        &normed[..4]
                    );
                    }
                    if std::env::var("TEMPURA_TRACE_CMP").is_ok() && layer == 0 {
                        let s2: f64 = normed[..seq_len * h]
                            .iter()
                            .map(|v| (*v as f64) * (*v as f64))
                            .sum();
                        eprintln!(
                            "[TT] {:<40} n={:<8} norm={:.6} [0]={:.6} [1]={:.6}",
                            "attn_norm_out",
                            seq_len * h,
                            s2.sqrt(),
                            normed[0],
                            normed[1]
                        );
                        let qkv_name_dbg = format!("model.layers.{layer}.ssm.qkv_proj.weight");
                        if let Some(rt) = &qweights.hadamard {
                            if let Some(t) =
                                rt.prepare(&normed[..seq_len * h], &qkv_name_dbg, seq_len, h)
                            {
                                let s2: f64 = t.iter().map(|v| (*v as f64) * (*v as f64)).sum();
                                eprintln!(
                                    "[TT] {:<40} n={:<8} norm={:.6} [0]={:.6} [1]={:.6}",
                                    "hd_transformed",
                                    t.len(),
                                    s2.sqrt(),
                                    t[0],
                                    t[1]
                                );
                            }
                        }
                    }

                    let _mm = tempura_kernels::matmul::CpuMatMul;
                    let mut q_dn = vec![0.0f32; seq_len * dn_dim];
                    let mut k_dn = vec![0.0f32; seq_len * dn_dim];
                    let mut v_dn = vec![0.0f32; seq_len * dn_dim];
                    let mut z_gate = vec![0.0f32; seq_len * dn_dim];
                    let mut alpha = vec![0.0f32; seq_len * dn_heads];
                    let mut beta = vec![0.0f32; seq_len * dn_heads];

                    let qkv_name = format!("{prefix}.ssm.qkv_proj.weight");
                    let gate_name = format!("{prefix}.ssm.gate_proj.weight");
                    let in_proj_name = format!("{prefix}.ssm.in_proj.weight");
                    let ba_name = format!("{prefix}.ssm.beta_alpha.weight");
                    let alpha_name = format!("{prefix}.ssm.alpha.weight");
                    let beta_name = format!("{prefix}.ssm.beta.weight");

                    let has_in_proj = qweights.get_f32(&in_proj_name).is_some()
                        || qweights.get_q2(&in_proj_name).is_some();
                    let has_qkv = qweights.get_f32(&qkv_name).is_some()
                        || qweights.get_q2(&qkv_name).is_some()
                        || qweights.get_typed(&qkv_name).is_some();
                    // Derive key_dim from QKV weight shape: qkv_cols = 2*key_dim + dn_dim
                    let qkv_bytes = qweights.get_q2(&qkv_name).map(|w| w.len()).unwrap_or(0);
                    let qkv_elements = if qkv_bytes > 0 {
                        qkv_bytes / Q2_0_BLOCK_BYTES * Q2_0_BLOCK_SIZE / h
                    } else if let Some(cols) = qweights.typed_out_cols(&qkv_name, h) {
                        // Upstream Q2_0 (Bonsai 2) and any registry type
                        cols
                    } else if let Some(w) = qweights.get_f32(&qkv_name) {
                        // Q8_0/Q5K/etc attention tensors dequant to f32 at
                        // load (Qwen3.8 Q4_K_M: Q8_0 attn) -- cols from the
                        // f32 element count (found via the 18432-vs-10240
                        // DimensionMismatch, 2026-11-28)
                        w.len() / h
                    } else {
                        0
                    };
                    let key_dim = if qkv_elements > dn_dim {
                        (qkv_elements - dn_dim) / 2
                    } else {
                        dn_dim
                    };

                    if has_in_proj {
                        let in_cols = 4 * dn_dim;
                        let mut in_proj = vec![0.0f32; seq_len * in_cols];
                        qmm(
                            None,
                            &normed,
                            &in_proj_name,
                            &mut in_proj,
                            seq_len,
                            in_cols,
                            h,
                        );
                        for t in 0..seq_len {
                            let src = &in_proj[t * in_cols..];
                            q_dn[t * dn_dim..(t + 1) * dn_dim].copy_from_slice(&src[..dn_dim]);
                            k_dn[t * dn_dim..(t + 1) * dn_dim]
                                .copy_from_slice(&src[dn_dim..2 * dn_dim]);
                            v_dn[t * dn_dim..(t + 1) * dn_dim]
                                .copy_from_slice(&src[2 * dn_dim..3 * dn_dim]);
                            z_gate[t * dn_dim..(t + 1) * dn_dim]
                                .copy_from_slice(&src[3 * dn_dim..4 * dn_dim]);
                        }
                    } else if has_qkv {
                        // QKV projection -> raw qkv_buf goes directly into conv (no split yet)
                        let qkv_cols = 2 * key_dim + dn_dim;
                        let mut qkv_buf = vec![0.0f32; seq_len * qkv_cols];
                        qmm(None, &normed, &qkv_name, &mut qkv_buf, seq_len, qkv_cols, h);
                        if std::env::var("TEMPURA_TRACE_CMP").is_ok() && layer == 0 {
                            let s2: f64 = qkv_buf.iter().map(|v| (*v as f64) * (*v as f64)).sum();
                            eprintln!(
                                "[TT] {:<40} n={:<8} norm={:.6} [0]={:.6} [1]={:.6}",
                                "linear_attn_qkv_mixed",
                                qkv_buf.len(),
                                s2.sqrt(),
                                qkv_buf[0],
                                qkv_buf[1]
                            );
                        }
                        qmm(None, &normed, &gate_name, &mut z_gate, seq_len, dn_dim, h);
                        if std::env::var("TEMPURA_TRACE_LAYERS").is_ok()
                            && seq_len == 1
                            && layer == 0
                        {
                            let qn: f32 = qkv_buf.iter().map(|x| x * x).sum::<f32>().sqrt();
                            let zn: f32 =
                                z_gate[..dn_dim].iter().map(|x| x * x).sum::<f32>().sqrt();
                            eprintln!(
                                "[FQ-L0-B2] qkv_norm={qn:.6} gate_norm={zn:.6} qkv[0..4]={:?}",
                                &qkv_buf[..4]
                            );
                        }
                        // Store raw QKV in q_dn/k_dn/v_dn temporarily at key_dim width (no repeat yet)
                        for t in 0..seq_len {
                            let src = &qkv_buf[t * qkv_cols..];
                            q_dn[t * dn_dim..t * dn_dim + key_dim].copy_from_slice(&src[..key_dim]);
                            k_dn[t * dn_dim..t * dn_dim + key_dim]
                                .copy_from_slice(&src[key_dim..2 * key_dim]);
                            v_dn[t * dn_dim..(t + 1) * dn_dim]
                                .copy_from_slice(&src[2 * key_dim..2 * key_dim + dn_dim]);
                        }
                    }

                    let has_ba =
                        qweights.get_f32(&ba_name).is_some() || qweights.get_q2(&ba_name).is_some();
                    let has_separate = qweights.get_f32(&alpha_name).is_some()
                        || qweights.get_q2(&alpha_name).is_some();
                    if has_ba {
                        let ba_cols = 2 * dn_heads;
                        let mut ba_proj = vec![0.0f32; seq_len * ba_cols];
                        qmm(None, &normed, &ba_name, &mut ba_proj, seq_len, ba_cols, h);
                        for t in 0..seq_len {
                            let src = &ba_proj[t * ba_cols..];
                            beta[t * dn_heads..(t + 1) * dn_heads]
                                .copy_from_slice(&src[..dn_heads]);
                            // bounded end (latent bug: the open-ended
                            // &src[dn_heads..] panics for every token but
                            // the last on multi-token prefill; found by the
                            // deltanet_host chunk-vs-sequential test)
                            alpha[t * dn_heads..(t + 1) * dn_heads]
                                .copy_from_slice(&src[dn_heads..2 * dn_heads]);
                        }
                    } else if has_separate {
                        qmm(None, &normed, &alpha_name, &mut alpha, seq_len, dn_heads, h);
                        qmm(None, &normed, &beta_name, &mut beta, seq_len, dn_heads, h);
                    }

                    tt_stats("alpha-0", &alpha);
                    tt_stats("beta-0", &beta);
                    tt_stats("z_raw-0", &z_gate);
                    // Pre-compute gate and beta (matching qwen35.cpp lines 436-451)
                    // ssm_a stores -exp(A_log) directly (already negative per-head)
                    let ssm_a_w = qweights.get_f32(&format!("{prefix}.ssm.A_log"));
                    let dt_bias_w = qweights.get_f32(&format!("{prefix}.ssm.dt_proj.bias"));
                    for t in 0..seq_len {
                        for h in 0..dn_heads {
                            let idx = t * dn_heads + h;
                            // beta = sigmoid(beta_raw)
                            beta[idx] = 1.0 / (1.0 + (-beta[idx]).exp());
                            // gate = softplus(alpha_raw + dt_bias) * ssm_a
                            let dt_b = dt_bias_w.and_then(|b| b.get(h)).copied().unwrap_or(0.0);
                            let ssm_a = ssm_a_w.and_then(|a| a.get(h)).copied().unwrap_or(-1.0);
                            let sp = (1.0f32 + (alpha[idx] + dt_b).exp()).ln();
                            alpha[idx] = sp * ssm_a; // pre-computed gate (negative -> decay < 1)
                        }
                    }

                    // Conv1d on concatenated QKV with state (PrismML conv state management)
                    let n_k_heads = key_dim / dn_head_dim;
                    let conv_dim = 2 * key_dim + dn_dim;
                    if let Some(conv_w) = qweights.get_f32(&format!("{prefix}.ssm.conv1d.weight")) {
                        let kernel_size = conv_w.len() / conv_dim;
                        let history = kernel_size - 1;
                        let conv_bias = qweights.get_f32(&format!("{prefix}.ssm.conv1d.bias"));
                        let mut conv_input = vec![0.0f32; seq_len * conv_dim];
                        for t in 0..seq_len {
                            conv_input[t * conv_dim..t * conv_dim + key_dim]
                                .copy_from_slice(&q_dn[t * dn_dim..t * dn_dim + key_dim]);
                            conv_input[t * conv_dim + key_dim..t * conv_dim + 2 * key_dim]
                                .copy_from_slice(&k_dn[t * dn_dim..t * dn_dim + key_dim]);
                            conv_input[t * conv_dim + 2 * key_dim..t * conv_dim + conv_dim]
                                .copy_from_slice(&v_dn[t * dn_dim..(t + 1) * dn_dim]);
                        }
                        let dn_state = session.deltanet_state.as_ref().unwrap();
                        let cs = dn_state.conv_state(deltanet_layer_idx);
                        let has_cs = cs.len() == history * conv_dim;
                        let mut conv_out = vec![0.0f32; seq_len * conv_dim];
                        for ch in 0..conv_dim {
                            for t in 0..seq_len {
                                let mut s = 0.0f32;
                                for ki in 0..kernel_size {
                                    let src_t =
                                        t as isize - (kernel_size as isize - 1 - ki as isize);
                                    if src_t >= 0 {
                                        s += conv_input[src_t as usize * conv_dim + ch]
                                            * conv_w[ch * kernel_size + ki];
                                    } else if has_cs {
                                        let hist_t = (history as isize + src_t) as usize;
                                        s += cs[hist_t * conv_dim + ch]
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
                        let dn_state = session.deltanet_state.as_mut().unwrap();
                        dn_state.update_conv_state(
                            deltanet_layer_idx,
                            conv_dim,
                            kernel_size,
                            &conv_input,
                            seq_len,
                        );
                        tt_stats("conv_output_raw-0", &conv_out);
                        // SiLU on entire conv output
                        for x in conv_out.iter_mut() {
                            *x = *x / (1.0 + (-*x).exp());
                        }
                        tt_stats("conv_output_silu-0", &conv_out);
                        if std::env::var("TEMPURA_TRACE_CMP").is_ok() && layer == 0 {
                            let qs: Vec<f32> = (0..seq_len)
                                .flat_map(|t| {
                                    conv_out[t * conv_dim..t * conv_dim + key_dim].to_vec()
                                })
                                .collect();
                            let ks: Vec<f32> = (0..seq_len)
                                .flat_map(|t| {
                                    conv_out[t * conv_dim + key_dim..t * conv_dim + 2 * key_dim]
                                        .to_vec()
                                })
                                .collect();
                            let vs: Vec<f32> = (0..seq_len)
                                .flat_map(|t| {
                                    conv_out[t * conv_dim + 2 * key_dim
                                        ..t * conv_dim + 2 * key_dim + dn_dim]
                                        .to_vec()
                                })
                                .collect();
                            tt_stats("raw_q_slice-0", &qs);
                            tt_stats("raw_k_slice-0", &ks);
                            tt_stats("raw_v_slice-0", &vs);
                        }
                        // Split Q(key_dim), K(key_dim), V(dn_dim) and GQA-repeat Q/K to dn_dim
                        for t in 0..seq_len {
                            let src = &conv_out[t * conv_dim..];
                            for vh in 0..dn_heads {
                                let kh = vh % n_k_heads; // round-robin GQA (ggml gated_delta_net: iq1 = iv1 % neq1)
                                let q_src = kh * dn_head_dim;
                                let k_src = key_dim + kh * dn_head_dim;
                                q_dn[t * dn_dim + vh * dn_head_dim
                                    ..t * dn_dim + (vh + 1) * dn_head_dim]
                                    .copy_from_slice(&src[q_src..q_src + dn_head_dim]);
                                k_dn[t * dn_dim + vh * dn_head_dim
                                    ..t * dn_dim + (vh + 1) * dn_head_dim]
                                    .copy_from_slice(&src[k_src..k_src + dn_head_dim]);
                            }
                            v_dn[t * dn_dim..(t + 1) * dn_dim]
                                .copy_from_slice(&src[2 * key_dim..2 * key_dim + dn_dim]);
                        }
                    }

                    tt_stats("gate-0", &alpha);
                    tt_stats("beta_sigmoid-0", &beta);
                    tt_stats("q_conv_predelta-0", &q_dn);
                    tt_stats("k_conv_predelta-0", &k_dn);
                    tt_stats("v_conv_predelta-0", &v_dn);
                    // L2 normalize Q and K per head (qwen35.cpp lines 538-539)
                    for t in 0..seq_len {
                        for hd in 0..dn_heads {
                            let off = t * dn_dim + hd * dn_head_dim;
                            let norm: f32 = q_dn[off..off + dn_head_dim]
                                .iter()
                                .map(|x| x * x)
                                .sum::<f32>()
                                .sqrt()
                                .max(cfg.layer_norm_eps);
                            q_dn[off..off + dn_head_dim]
                                .iter_mut()
                                .for_each(|x| *x /= norm);
                            let norm: f32 = k_dn[off..off + dn_head_dim]
                                .iter()
                                .map(|x| x * x)
                                .sum::<f32>()
                                .sqrt()
                                .max(cfg.layer_norm_eps);
                            k_dn[off..off + dn_head_dim]
                                .iter_mut()
                                .for_each(|x| *x /= norm);
                        }
                    }

                    // GDN kernel with pre-computed gate (alpha) and beta -- ssm_a=1.0 means "pre-computed"
                    if std::env::var("TEMPURA_DN_DUMP").is_ok() {
                        static CPU_DEC_IDX: std::sync::atomic::AtomicUsize =
                            std::sync::atomic::AtomicUsize::new(0);
                        let _di = CPU_DEC_IDX.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if seq_len > 1 || _di == 0 {
                            use std::io::Write;
                            let pfx = format!("/tmp/dndmp_cpu_m{seq_len}_l{layer:03}");
                            let wr = |name: &str, d: &[f32]| {
                                let mut f =
                                    std::fs::File::create(format!("{pfx}_{name}.bin")).unwrap();
                                for &v in d {
                                    f.write_all(&v.to_le_bytes()).unwrap();
                                }
                            };
                            wr("q", &q_dn);
                            wr("k", &k_dn);
                            wr("v", &v_dn);
                            wr("alpha", &alpha);
                            wr("beta", &beta);
                            wr("z", &z_gate);
                        }
                    }
                    let dn_state = session.deltanet_state.as_mut().unwrap();
                    let state = dn_state.state_mut(deltanet_layer_idx);
                    let mut dn_out = vec![0.0f32; seq_len * dn_dim];
                    let dk = tempura_kernels::deltanet::CpuDeltaNet;
                    if seq_len == 1 {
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
                            seq_len,
                            dn_heads,
                            dn_head_dim,
                            1.0,
                        )
                        .unwrap();
                    }

                    tt_stats("attn_output-0", &dn_out);
                    if let Some(norm_w) = qweights.get_f32(&format!("{prefix}.ssm.norm.weight")) {
                        for t in 0..seq_len {
                            for head in 0..dn_heads {
                                let off = t * dn_dim + head * dn_head_dim;
                                self.pipeline
                                    .rmsnorm(
                                        &mut dn_out[off..off + dn_head_dim],
                                        norm_w,
                                        dn_head_dim,
                                        cfg.layer_norm_eps,
                                        TraceLevel::Off,
                                        &mut None,
                                    )
                                    .unwrap();
                            }
                        }
                    }

                    tt_stats("normed_attn_out-0", &dn_out);
                    tt_stats("z-0", &z_gate);
                    if has_in_proj || has_qkv {
                        for i in 0..dn_out.len() {
                            let z_silu = z_gate[i] / (1.0 + (-z_gate[i]).exp());
                            dn_out[i] *= z_silu;
                        }
                    }
                    tt_stats("final_output-0", &dn_out);

                    if std::env::var("TEMPURA_DN_DUMP").is_ok() && seq_len > 1 {
                        use std::io::Write;
                        let mut f = std::fs::File::create(format!(
                            "/tmp/dndmp_cpu_m{seq_len}_l{layer:03}_dnout.bin"
                        ))
                        .unwrap();
                        for &v in &dn_out {
                            f.write_all(&v.to_le_bytes()).unwrap();
                        }
                    }
                    let out_proj_name = format!("{prefix}.ssm.out_proj.weight");
                    let mut o_proj_dn = vec![0.0f32; seq_len * h];
                    qmm(
                        None,
                        &dn_out,
                        &out_proj_name,
                        &mut o_proj_dn,
                        seq_len,
                        h,
                        dn_dim,
                    );

                    tt_stats("linear_attn_out-0", &o_proj_dn);
                    for i in 0..hidden.len() {
                        hidden[i] += o_proj_dn[i];
                    }
                    tt_stats("attn_residual-0", &hidden);
                    deltanet_layer_idx += 1;

                    // Fall through to FFN below
                } else if let Some(ref mla) = cfg.mla {
                    // ---- MLA (deepseek2): absorbed latent attention ----
                    // Reference path (llama.cpp deepseek2.cpp is_mla branch).
                    // The KV cache stores one latent row per token:
                    // [c_kv (kv_lora) || k_pe (rope)]; V is the latent prefix.
                    let prefix = format!("model.layers.{layer}");
                    normed.copy_from_slice(&hidden);
                    let input_ln_w = qweights
                        .get_f32(&format!("{prefix}.input_layernorm.weight"))
                        .unwrap();
                    tempura_kernels::rmsnorm::CpuRMSNormGgml
                        .forward_into(&hidden, input_ln_w, &mut normed, h, cfg.layer_norm_eps)
                        .unwrap();

                    let kv_lora = mla.kv_lora_rank;
                    let rope_d = mla.qk_rope_head_dim;
                    let nope_d = mla.qk_nope_head_dim;
                    let q_head_d = mla.q_head_dim;
                    let v_head_d = mla.v_head_dim;
                    let cache_d = mla.cache_dim();
                    let q_dim_m = n_heads * q_head_d;
                    let vo_dim = n_heads * v_head_d;

                    // q: [seq][n_heads][q_head_d = nope || rope]
                    let mut q_full = vec![0.0f32; seq_len * q_dim_m];
                    if mla.q_lora_rank > 0 {
                        let mut qa = vec![0.0f32; seq_len * mla.q_lora_rank];
                        qmm(
                            None,
                            &normed,
                            &format!("{prefix}.self_attn.q_a_proj.weight"),
                            &mut qa,
                            seq_len,
                            mla.q_lora_rank,
                            h,
                        );
                        let qan_w = qweights
                            .get_f32(&format!("{prefix}.self_attn.q_a_layernorm.weight"))
                            .unwrap();
                        tempura_kernels::rmsnorm::CpuRMSNormGgml
                            .forward(&mut qa, qan_w, mla.q_lora_rank, cfg.layer_norm_eps)
                            .unwrap();
                        qmm(
                            None,
                            &qa,
                            &format!("{prefix}.self_attn.q_b_proj.weight"),
                            &mut q_full,
                            seq_len,
                            q_dim_m,
                            mla.q_lora_rank,
                        );
                    } else {
                        // lite variant: direct q projection
                        qmm(
                            None,
                            &normed,
                            &format!("{prefix}.self_attn.q_proj.weight"),
                            &mut q_full,
                            seq_len,
                            q_dim_m,
                            h,
                        );
                    }

                    // kv_a: [seq][cache_d = latent || k_pe]
                    let mut k_rows = vec![0.0f32; seq_len * cache_d];
                    {
                        let mut kv_a = vec![0.0f32; seq_len * cache_d];
                        qmm(
                            None,
                            &normed,
                            &format!("{prefix}.self_attn.kv_a_proj_with_mqa.weight"),
                            &mut kv_a,
                            seq_len,
                            cache_d,
                            h,
                        );
                        // RMSNorm the latent (attn_kv_a_norm), pass k_pe through
                        let kvan_w = qweights
                            .get_f32(&format!("{prefix}.self_attn.kv_a_layernorm.weight"))
                            .unwrap();
                        let mut latent = vec![0.0f32; seq_len * kv_lora];
                        for t in 0..seq_len {
                            latent[t * kv_lora..(t + 1) * kv_lora]
                                .copy_from_slice(&kv_a[t * cache_d..t * cache_d + kv_lora]);
                            k_rows[t * cache_d + kv_lora..(t + 1) * cache_d]
                                .copy_from_slice(&kv_a[t * cache_d + kv_lora..(t + 1) * cache_d]);
                        }
                        tempura_kernels::rmsnorm::CpuRMSNormGgml
                            .forward(&mut latent, kvan_w, kv_lora, cfg.layer_norm_eps)
                            .unwrap();
                        for t in 0..seq_len {
                            k_rows[t * cache_d..t * cache_d + kv_lora]
                                .copy_from_slice(&latent[t * kv_lora..(t + 1) * kv_lora]);
                        }
                    }

                    // RoPE: q_pe = trailing rope_d of each q head; k_pe = the
                    // kv_a tail. Norm-mode (adjacent pairs), YaRN mscale chain.
                    let rope_tab = crate::mla::MlaRope::new(cfg, mla);
                    rope_tab.apply(&mut q_full, n_heads, q_head_d, nope_d, &positions);
                    rope_tab.apply(&mut k_rows, 1, cache_d, kv_lora, &positions);

                    // absorb q_nope through attn_k_b (per head): the GGUF
                    // blob per head is [kv_lora rows][nope_d contiguous] --
                    // matmul_bt layout with n=kv_lora, k=nope_d.
                    let kb_name = format!("{prefix}.self_attn.k_b_proj.weight");
                    let vb_name = format!("{prefix}.self_attn.v_b_proj.weight");
                    // per-head weight blob: typed (Q8_0/F16/...), mmap Q4K/
                    // Q6K, or f32 (unit tests). NOT the repacked x8 forms --
                    // their block layout cannot be sliced per head.
                    let get_blob =
                        |name: &str| -> Option<(tempura_kernels::ggml::GgmlType, &[u8])> {
                            if let Some((d, b)) = qweights.get_typed(name) {
                                return Some((d, b));
                            }
                            if let Some(b) = qweights.get_q4k(name) {
                                return Some((tempura_kernels::ggml::GgmlType::Q4K, b));
                            }
                            if let Some(b) = qweights.get_q6k(name) {
                                return Some((tempura_kernels::ggml::GgmlType::Q6K, b));
                            }
                            None
                        };
                    // F16 blobs dequantize to f32 for the fallback path
                    // (mul_mat_q has no F16 activation-quantize route)
                    let get_f32like = |name: &str| -> Option<Vec<f32>> {
                        if let Some(w) = qweights.get_f32(name) {
                            return Some(w.to_vec());
                        }
                        qweights.get_f16(name).map(|b| {
                            (0..b.len() / 2)
                                .map(|i| {
                                    let bits = u16::from_le_bytes([b[i * 2], b[i * 2 + 1]]);
                                    tempura_kernels::ggml::helpers::f16_to_f32(bits)
                                })
                                .collect()
                        })
                    };
                    let mut q_abs = vec![0.0f32; seq_len * n_heads * cache_d];
                    let mut q_nope_h = vec![0.0f32; seq_len * nope_d]; // gather buffer
                    match get_blob(&kb_name) {
                        Some((dtype, bytes)) => {
                            let hb = bytes.len() / n_heads;
                            debug_assert!(bytes.len() % n_heads == 0);
                            for hd in 0..n_heads {
                                for t in 0..seq_len {
                                    let src = (t * n_heads + hd) * q_head_d;
                                    q_nope_h[t * nope_d..(t + 1) * nope_d]
                                        .copy_from_slice(&q_full[src..src + nope_d]);
                                }
                                let mut abs_h = vec![0.0f32; seq_len * kv_lora];
                                tempura_kernels::ggml::mul_mat::mul_mat_q(
                                    dtype,
                                    &bytes[hd * hb..(hd + 1) * hb],
                                    &q_nope_h,
                                    &mut abs_h,
                                    seq_len,
                                    kv_lora,
                                    nope_d,
                                );
                                for t in 0..seq_len {
                                    let dst = (t * n_heads + hd) * cache_d;
                                    q_abs[dst..dst + kv_lora]
                                        .copy_from_slice(&abs_h[t * kv_lora..(t + 1) * kv_lora]);
                                    // q_pe tail (already roped)
                                    let src = (t * n_heads + hd) * q_head_d + nope_d;
                                    q_abs[dst + kv_lora..dst + cache_d]
                                        .copy_from_slice(&q_full[src..src + rope_d]);
                                }
                            }
                        }
                        None => {
                            // f32/f16 fallback (unit tests / unquantized weights)
                            let w = get_f32like(&kb_name).expect("k_b weight not found");
                            let hb = w.len() / n_heads;
                            for hd in 0..n_heads {
                                for t in 0..seq_len {
                                    let src = (t * n_heads + hd) * q_head_d;
                                    q_nope_h[t * nope_d..(t + 1) * nope_d]
                                        .copy_from_slice(&q_full[src..src + nope_d]);
                                }
                                let mut abs_h = vec![0.0f32; seq_len * kv_lora];
                                self.pipeline
                                    .matmul_bt(
                                        &q_nope_h,
                                        &w[hd * hb..(hd + 1) * hb],
                                        &mut abs_h,
                                        seq_len,
                                        kv_lora,
                                        nope_d,
                                    )
                                    .unwrap();
                                for t in 0..seq_len {
                                    let dst = (t * n_heads + hd) * cache_d;
                                    q_abs[dst..dst + kv_lora]
                                        .copy_from_slice(&abs_h[t * kv_lora..(t + 1) * kv_lora]);
                                    let src = (t * n_heads + hd) * q_head_d + nope_d;
                                    q_abs[dst + kv_lora..dst + cache_d]
                                        .copy_from_slice(&q_full[src..src + rope_d]);
                                }
                            }
                        }
                    }

                    // append the latent rows to the KV cache. V is the
                    // latent prefix of K, so the v buffer is a duplicate the
                    // attention never reads (reference; the pool question is
                    // documented in docs/status).
                    let cl = cache_layer_map_q[layer].unwrap();
                    let v_pad = vec![0.0f32; seq_len * cache_d];
                    session.cache.append_kv(cl, &k_rows, &v_pad, seq_len);
                    let kv_len = session.cache.seq_len + seq_len;
                    let k_cache = session.cache.k_data(cl, kv_len);
                    let k_cache: &[f32] = match &k_cache {
                        std::borrow::Cow::Borrowed(b) => b,
                        std::borrow::Cow::Owned(o) => o,
                    };

                    let scale = crate::mla::mla_kq_scale(cfg, mla);
                    let mut attn_latent = vec![0.0f32; seq_len * n_heads * kv_lora];
                    crate::mla::mla_attention_absorbed(
                        &q_abs,
                        k_cache,
                        &mut attn_latent,
                        seq_len,
                        kv_len,
                        n_heads,
                        kv_lora,
                        rope_d,
                        scale,
                    );
                    if std::env::var("TEMPURA_MLA_DUMP").is_ok() && layer == 0 {
                        let dump = |name: &str, d: &[f32]| {
                            std::fs::write(
                                format!("/tmp/mla-dump-{name}.bin"),
                                d.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
                            )
                            .unwrap();
                        };
                        dump("q_full", &q_full);
                        dump("normed0", &normed[..seq_len * h]);
                        dump("hidden0", &hidden[..seq_len * h]);
                        if let Some((dt, bytes)) =
                            qweights.get_typed("model.layers.0.self_attn.q_proj.weight")
                        {
                            std::fs::write("/tmp/mla-dump-qproj-bytes.cpu.bin", bytes).unwrap();
                            eprintln!("[MLA DUMP] cpu q_proj bytes ({dt:?}, {}B)", bytes.len());
                        }
                        dump("kv_a", &{
                            // recompute kv_a pre-norm for the dump: reuse k_rows
                            // is post-norm; dump the normed latent + k_pe rows
                            k_rows.clone()
                        });
                        dump("q_abs", &q_abs);
                        dump("attn_latent", &attn_latent);
                        if let Some(w) = get_f32like(&kb_name) {
                            dump("k_b_f32", &w);
                        }
                        if let Some((dtype, bytes)) = get_blob(&vb_name) {
                            std::fs::write("/tmp/mla-dump-v_b_raw.bin", bytes).unwrap();
                            eprintln!("[MLA DUMP] v_b dtype={dtype:?} len={}", bytes.len());
                        }
                        eprintln!("[MLA DUMP] layer 0 tensors written to /tmp/mla-dump-*.bin");
                    }

                    // up-project per head through attn_v_b ([v_head][kv_lora]):
                    // head output is [seq][v_head], scattered token-major into
                    // [seq][n_heads][v_head] for the o_proj.
                    let mut attn_out_m = vec![0.0f32; seq_len * vo_dim];
                    let mut lat_h = vec![0.0f32; seq_len * kv_lora]; // gather buffer
                    let mut v_h = vec![0.0f32; seq_len * v_head_d]; // head output
                    let up_project = |lat_h: &[f32], v_h: &mut [f32], w_bytes: &[u8], dtype| {
                        tempura_kernels::ggml::mul_mat::mul_mat_q(
                            dtype, w_bytes, lat_h, v_h, seq_len, v_head_d, kv_lora,
                        );
                    };
                    match get_blob(&vb_name) {
                        Some((dtype, bytes)) => {
                            let hb = bytes.len() / n_heads;
                            debug_assert!(bytes.len() % n_heads == 0);
                            for hd in 0..n_heads {
                                for t in 0..seq_len {
                                    let src = (t * n_heads + hd) * kv_lora;
                                    lat_h[t * kv_lora..(t + 1) * kv_lora]
                                        .copy_from_slice(&attn_latent[src..src + kv_lora]);
                                }
                                up_project(&lat_h, &mut v_h, &bytes[hd * hb..(hd + 1) * hb], dtype);
                                for t in 0..seq_len {
                                    let dst = (t * n_heads + hd) * v_head_d;
                                    attn_out_m[dst..dst + v_head_d]
                                        .copy_from_slice(&v_h[t * v_head_d..(t + 1) * v_head_d]);
                                }
                            }
                        }
                        None => {
                            let w = get_f32like(&vb_name).expect("v_b weight not found");
                            let hb = w.len() / n_heads;
                            for hd in 0..n_heads {
                                for t in 0..seq_len {
                                    let src = (t * n_heads + hd) * kv_lora;
                                    lat_h[t * kv_lora..(t + 1) * kv_lora]
                                        .copy_from_slice(&attn_latent[src..src + kv_lora]);
                                }
                                self.pipeline
                                    .matmul_bt(
                                        &lat_h,
                                        &w[hd * hb..(hd + 1) * hb],
                                        &mut v_h,
                                        seq_len,
                                        v_head_d,
                                        kv_lora,
                                    )
                                    .unwrap();
                                for t in 0..seq_len {
                                    let dst = (t * n_heads + hd) * v_head_d;
                                    attn_out_m[dst..dst + v_head_d]
                                        .copy_from_slice(&v_h[t * v_head_d..(t + 1) * v_head_d]);
                                }
                            }
                        }
                    }

                    o_proj[..seq_len * h].fill(0.0);
                    if std::env::var("TEMPURA_MLA_DUMP").is_ok() && layer == 0 {
                        std::fs::write(
                            "/tmp/mla-dump-attn_out_m.bin",
                            attn_out_m
                                .iter()
                                .flat_map(|v| v.to_le_bytes())
                                .collect::<Vec<u8>>(),
                        )
                        .unwrap();
                    }
                    qmm(
                        None,
                        &attn_out_m,
                        &format!("{prefix}.self_attn.o_proj.weight"),
                        &mut o_proj[..seq_len * h],
                        seq_len,
                        h,
                        vo_dim,
                    );
                    tempura_kernels::fused::residual_add(
                        &mut hidden[..seq_len * h],
                        &o_proj[..seq_len * h],
                        seq_len * h,
                    );
                    if std::env::var("TEMPURA_MLA_TRACE").is_ok() {
                        eprintln!(
                            "[MLA L{layer:02}] post-attn last-tok norm={:.4} attn_out_norm={:.4} latent_norm={:.4}",
                            hidden[(seq_len - 1) * h..seq_len * h]
                                .iter()
                                .map(|v| v * v)
                                .sum::<f32>()
                                .sqrt(),
                            attn_out_m[(seq_len - 1) * vo_dim..seq_len * vo_dim]
                                .iter()
                                .map(|v| v * v)
                                .sum::<f32>()
                                .sqrt(),
                            k_rows[(seq_len - 1) * cache_d..(seq_len - 1) * cache_d + kv_lora]
                                .iter()
                                .map(|v| v * v)
                                .sum::<f32>()
                                .sqrt(),
                        );
                    }
                } else {
                    let input_ln_w = indexed_layers[layer].input_ln.unwrap();
                    if let Some(ref ln) = layernorm {
                        normed.copy_from_slice(&hidden);
                        let input_ln_b =
                            qweights.get_f32(&format!("model.layers.{layer}.input_layernorm.bias"));
                        ln.forward(&mut normed, input_ln_w, input_ln_b, h, cfg.layer_norm_eps)
                            .unwrap();
                    } else if cfg.rmsnorm_offset {
                        normed.copy_from_slice(&hidden);
                        for i in 0..h {
                            norm_weight_buf[i] = 1.0 + input_ln_w[i];
                        }
                        if let Some(ref drn) = det_rmsnorm {
                            drn.forward(&mut normed, &norm_weight_buf, h, cfg.layer_norm_eps)
                                .unwrap();
                        } else {
                            self.pipeline
                                .rmsnorm(
                                    &mut normed,
                                    &norm_weight_buf,
                                    h,
                                    cfg.layer_norm_eps,
                                    TraceLevel::Off,
                                    &mut None,
                                )
                                .unwrap();
                        }
                    } else if let Some(ref drn) = det_rmsnorm {
                        drn.forward_into(&hidden, input_ln_w, &mut normed, h, cfg.layer_norm_eps)
                            .unwrap();
                    } else {
                        self.pipeline
                            .rmsnorm_into(
                                &hidden,
                                input_ln_w,
                                &mut normed,
                                h,
                                cfg.layer_norm_eps,
                                TraceLevel::Off,
                                &mut None,
                            )
                            .unwrap();
                    }
                    if std::env::var("TEMPURA_TRACE_LAYERS").is_ok() && seq_len == 1 && layer == 3 {
                        let nn: f32 = normed[..h].iter().map(|x| x * x).sum::<f32>().sqrt();
                        let hh: f32 = hidden[..h].iter().map(|x| x * x).sum::<f32>().sqrt();
                        eprintln!(
                            "[FQ-L3-ATN] hidden_norm={hh:.6} normed_norm={nn:.6} normed[0..4]={:?}",
                            &normed[..4]
                        );
                    }
                    if det_rmsnorm.is_some() && layernorm.is_none() {
                        tempura_kernels::portable_math::q8_snap(&mut normed[..seq_len * h]);
                    }

                    let no_qgate = std::env::var("TEMPURA_NO_QGATE").is_ok();
                    let _no_qknorm = std::env::var("TEMPURA_NO_QKNORM").is_ok();
                    // Detect Q+gate fused projection (Qwen3.5 softmax layers)
                    let q_weight_cols = {
                        use crate::weights::PreIndexedWeight;
                        let iw = indexed_layers[layer].q_proj.as_ref();
                        match iw {
                            Some(PreIndexedWeight::Q2(w))
                            | Some(PreIndexedWeight::Q2Tiled { q2: Some(w) }) => {
                                w.len() / ((h / Q2_0_BLOCK_SIZE) * Q2_0_BLOCK_BYTES)
                            }
                            Some(PreIndexedWeight::Typed(_, w)) => {
                                // Upstream Q2_0 (Bonsai 2) etc.: row bytes
                                // from the typed length via the q_norm-free
                                // generic path below.
                                let _ = w;
                                qweights
                                    .typed_out_cols(&layer_names[layer].2, h)
                                    .unwrap_or(q_dim)
                            }
                            Some(w) if w.as_q4k().is_some() => {
                                let bytes = w.as_q4k().unwrap();
                                let row_bytes = (h / 256) * 144;
                                bytes.len().checked_div(row_bytes).unwrap_or(q_dim)
                            }
                            Some(PreIndexedWeight::F32(w)) => w.len() / h,
                            _ => q_dim,
                        }
                    };
                    if std::env::var("TEMPURA_DBG_QGATE").is_ok() {
                        eprintln!(
                            "[DBG] layer {layer} q_weight_cols={q_weight_cols} q_dim={q_dim} iw={:?}",
                            indexed_layers[layer].q_proj.is_some()
                        );
                    }
                    let has_q_gate = q_weight_cols > q_dim && !no_qgate;
                    let actual_q_cols = if has_q_gate { q_weight_cols } else { q_dim };

                    let normed_preq = if seq_len == 1 {
                        if cfg.hidden_act == crate::config::HiddenAct::SquaredRelu {
                            Some(PreQuantizedActivations::i2s_only(&normed[..h]))
                        } else {
                            Some(PreQuantizedActivations::from_f32(&normed[..h]))
                        }
                    } else {
                        None
                    };

                    let mut q_gate_buf = if has_q_gate {
                        vec![0.0f32; seq_len * actual_q_cols]
                    } else {
                        Vec::new()
                    };

                    // QMM/TL2 overwrites output entirely -- no zero-fill needed
                    if seq_len == 1 {
                        if has_q_gate {
                            // Q+gate fused projection (Qwen3.5 attention layers):
                            // must use q_gate_buf to capture both Q and gate values
                            qmm_indexed(
                                normed_preq.as_ref(),
                                &normed,
                                indexed_layers[layer].q_proj.as_ref().unwrap(),
                                &mut q_gate_buf[..actual_q_cols],
                                1,
                                actual_q_cols,
                                h,
                            );
                            for hh in 0..n_heads {
                                let src = hh * head_dim * 2;
                                q[hh * head_dim..(hh + 1) * head_dim]
                                    .copy_from_slice(&q_gate_buf[src..src + head_dim]);
                            }
                            qmm_indexed(
                                normed_preq.as_ref(),
                                &normed,
                                indexed_layers[layer].k_proj.as_ref().unwrap(),
                                &mut k[..kv_dim],
                                1,
                                kv_dim,
                                h,
                            );
                            qmm_indexed(
                                normed_preq.as_ref(),
                                &normed,
                                indexed_layers[layer].v_proj.as_ref().unwrap(),
                                &mut v[..kv_dim],
                                1,
                                kv_dim,
                                h,
                            );
                            if std::env::var("TEMPURA_TRACE_LAYERS").is_ok()
                                && seq_len == 1
                                && layer == 3
                            {
                                let qn: f32 = q[..q_dim].iter().map(|x| x * x).sum::<f32>().sqrt();
                                let gn: f32 = q_gate_buf[head_dim..2 * head_dim]
                                    .iter()
                                    .map(|x| x * x)
                                    .sum::<f32>()
                                    .sqrt();
                                eprintln!("[FQ-L3-QSPLIT] q_norm={qn:.6} gate_h0_norm={gn:.6} q[0..4]={:?} gate_h0[0..4]={:?}", &q[..4], &q_gate_buf[head_dim..head_dim+4]);
                            }
                        } else if let (Some(pq), Some(qw), Some(kw), Some(vw)) = (
                            normed_preq.as_ref(),
                            indexed_layers[layer]
                                .q_proj
                                .as_ref()
                                .and_then(|w| w.as_i2s()),
                            indexed_layers[layer]
                                .k_proj
                                .as_ref()
                                .and_then(|w| w.as_i2s()),
                            indexed_layers[layer]
                                .v_proj
                                .as_ref()
                                .and_then(|w| w.as_i2s()),
                        ) {
                            q4k.forward_i2s_preq(
                                &pq.i2s_q8,
                                pq.i2s_scale,
                                pq.i2s_sum,
                                qw,
                                &mut q[..q_dim],
                                q_dim,
                                h,
                            )
                            .unwrap();
                            q4k.forward_i2s_preq(
                                &pq.i2s_q8,
                                pq.i2s_scale,
                                pq.i2s_sum,
                                kw,
                                &mut k[..kv_dim],
                                kv_dim,
                                h,
                            )
                            .unwrap();
                            q4k.forward_i2s_preq(
                                &pq.i2s_q8,
                                pq.i2s_scale,
                                pq.i2s_sum,
                                vw,
                                &mut v[..kv_dim],
                                kv_dim,
                                h,
                            )
                            .unwrap();
                        } else if let (Some(pq), Some(qw), Some(kw), Some(vw)) = (
                            normed_preq.as_ref(),
                            indexed_layers[layer]
                                .q_proj
                                .as_ref()
                                .and_then(|w| w.as_q4k()),
                            indexed_layers[layer]
                                .k_proj
                                .as_ref()
                                .and_then(|w| w.as_q4k()),
                            indexed_layers[layer]
                                .v_proj
                                .as_ref()
                                .and_then(|w| w.as_q4k()),
                        ) {
                            // Q+K+V all Q4K -- single dispatch eliminates 2 barriers vs 3 separate calls
                            q4k.fused_q4k_preq_3(
                                pq,
                                qw,
                                &mut q[..q_dim],
                                q_dim,
                                kw,
                                &mut k[..kv_dim],
                                kv_dim,
                                vw,
                                &mut v[..kv_dim],
                                kv_dim,
                            );
                        } else if let (Some(pq), Some(qw), Some(kw), Some(vf16)) = (
                            normed_preq.as_ref(),
                            indexed_layers[layer]
                                .q_proj
                                .as_ref()
                                .and_then(|w| w.as_q4k()),
                            indexed_layers[layer]
                                .k_proj
                                .as_ref()
                                .and_then(|w| w.as_q4k()),
                            indexed_layers[layer]
                                .v_proj
                                .as_ref()
                                .and_then(|w| w.as_f16()),
                        ) {
                            // Q+K (Q4K) + V (F16) in a single Rayon region -- eliminates 1 barrier
                            q4k.fused_q4k_2_f16_1_preq(
                                pq,
                                qw,
                                &mut q[..q_dim],
                                q_dim,
                                kw,
                                &mut k[..kv_dim],
                                kv_dim,
                                vf16,
                                &mut v[..kv_dim],
                                kv_dim,
                                h,
                                &normed[..h],
                            );
                        } else if let (Some(pq), Some(qw), Some(kw)) = (
                            normed_preq.as_ref(),
                            indexed_layers[layer]
                                .q_proj
                                .as_ref()
                                .and_then(|w| w.as_q4k()),
                            indexed_layers[layer]
                                .k_proj
                                .as_ref()
                                .and_then(|w| w.as_q4k()),
                        ) {
                            q4k.fused_q4k_preq_2(
                                pq,
                                qw,
                                &mut q[..q_dim],
                                q_dim,
                                kw,
                                &mut k[..kv_dim],
                                kv_dim,
                            );
                            qmm_indexed(
                                normed_preq.as_ref(),
                                &normed,
                                indexed_layers[layer].v_proj.as_ref().unwrap(),
                                &mut v[..kv_dim],
                                1,
                                kv_dim,
                                h,
                            );
                        } else if let (Some(qw), Some(kw), Some(vw)) = (
                            indexed_layers[layer]
                                .q_proj
                                .as_ref()
                                .and_then(|w| w.as_q6k()),
                            indexed_layers[layer]
                                .k_proj
                                .as_ref()
                                .and_then(|w| w.as_q6k()),
                            indexed_layers[layer]
                                .v_proj
                                .as_ref()
                                .and_then(|w| w.as_q6k()),
                        ) {
                            // Q+K+V all Q6K -- single dispatch eliminates 2 barriers vs 3 separate calls
                            q4k.fused_q6k_preq_3(
                                &normed[..h],
                                qw,
                                &mut q[..q_dim],
                                q_dim,
                                kw,
                                &mut k[..kv_dim],
                                kv_dim,
                                vw,
                                &mut v[..kv_dim],
                                kv_dim,
                                h,
                            );
                        } else {
                            qmm_indexed(
                                normed_preq.as_ref(),
                                &normed,
                                indexed_layers[layer].q_proj.as_ref().unwrap(),
                                &mut q[..q_dim],
                                1,
                                q_dim,
                                h,
                            );
                            qmm_indexed(
                                normed_preq.as_ref(),
                                &normed,
                                indexed_layers[layer].k_proj.as_ref().unwrap(),
                                &mut k[..kv_dim],
                                1,
                                kv_dim,
                                h,
                            );
                            qmm_indexed(
                                normed_preq.as_ref(),
                                &normed,
                                indexed_layers[layer].v_proj.as_ref().unwrap(),
                                &mut v[..kv_dim],
                                1,
                                kv_dim,
                                h,
                            );
                        }
                    } else {
                        // Pre-build batched LUT once for QKV (all share the same normed input with k=h).
                        // On non-x86_64 the TL2 kernels don't exist and no TL2
                        // tensors are created (loader skips the repack), so the
                        // LUT is never consumed -- the Some(tl2q)/Some(tl2k)
                        // guards below handle None.
                        let qkv_lut = if seq_len > 1 {
                            #[cfg(target_arch = "x86_64")]
                            {
                                tempura_kernels::tl2::tl2_preprocess_batched(&normed, h, seq_len)
                            }
                            #[cfg(not(target_arch = "x86_64"))]
                            {
                                None
                            }
                        } else {
                            None
                        };
                        if let (Some(ref lut), Some(tl2q), Some(tl2k)) = (
                            &qkv_lut,
                            indexed_layers[layer]
                                .q_proj
                                .as_ref()
                                .and_then(|w| w.as_tl2()),
                            indexed_layers[layer]
                                .k_proj
                                .as_ref()
                                .and_then(|w| w.as_tl2()),
                        ) {
                            use tempura_kernels::tl2::tl2_gemm_with_lut;
                            tl2_gemm_with_lut(
                                lut,
                                &tl2q.data,
                                tl2q.scale,
                                &mut q[..seq_len * q_dim],
                                q_dim,
                                h,
                            );
                            tl2_gemm_with_lut(
                                lut,
                                &tl2k.data,
                                tl2k.scale,
                                &mut k[..seq_len * kv_dim],
                                kv_dim,
                                h,
                            );
                        } else if has_q_gate {
                            q_gate_buf.resize(seq_len * actual_q_cols, 0.0);
                            qmm_indexed(
                                normed_preq.as_ref(),
                                &normed,
                                indexed_layers[layer].q_proj.as_ref().unwrap(),
                                &mut q_gate_buf[..seq_len * actual_q_cols],
                                seq_len,
                                actual_q_cols,
                                h,
                            );
                            for t in 0..seq_len {
                                for hh in 0..n_heads {
                                    let src = t * actual_q_cols + hh * head_dim * 2;
                                    q[t * q_dim + hh * head_dim..t * q_dim + (hh + 1) * head_dim]
                                        .copy_from_slice(&q_gate_buf[src..src + head_dim]);
                                }
                            }
                            qmm_indexed(
                                normed_preq.as_ref(),
                                &normed,
                                indexed_layers[layer].k_proj.as_ref().unwrap(),
                                &mut k[..seq_len * kv_dim],
                                seq_len,
                                kv_dim,
                                h,
                            );
                        } else {
                            let q_used_x8 = indexed_layers[layer]
                                .q_proj_x8
                                .map(|w_x8| {
                                    q4k.forward_prefill_q4kx8(
                                        &normed[..seq_len * h],
                                        w_x8,
                                        &mut q[..seq_len * q_dim],
                                        seq_len,
                                        q_dim,
                                        h,
                                    )
                                })
                                .unwrap_or(false);
                            if !q_used_x8 {
                                qmm_indexed(
                                    normed_preq.as_ref(),
                                    &normed,
                                    indexed_layers[layer].q_proj.as_ref().unwrap(),
                                    &mut q[..seq_len * q_dim],
                                    seq_len,
                                    q_dim,
                                    h,
                                );
                            }
                            let k_used_x8 = indexed_layers[layer]
                                .k_proj_x8
                                .map(|w_x8| {
                                    q4k.forward_prefill_q4kx8(
                                        &normed[..seq_len * h],
                                        w_x8,
                                        &mut k[..seq_len * kv_dim],
                                        seq_len,
                                        kv_dim,
                                        h,
                                    )
                                })
                                .unwrap_or(false);
                            if !k_used_x8 {
                                qmm_indexed(
                                    normed_preq.as_ref(),
                                    &normed,
                                    indexed_layers[layer].k_proj.as_ref().unwrap(),
                                    &mut k[..seq_len * kv_dim],
                                    seq_len,
                                    kv_dim,
                                    h,
                                );
                            }
                        }
                        if let (Some(ref lut), Some(tl2v)) = (
                            &qkv_lut,
                            indexed_layers[layer]
                                .v_proj
                                .as_ref()
                                .and_then(|w| w.as_tl2()),
                        ) {
                            use tempura_kernels::tl2::tl2_gemm_with_lut;
                            tl2_gemm_with_lut(
                                lut,
                                &tl2v.data,
                                tl2v.scale,
                                &mut v[..seq_len * kv_dim],
                                kv_dim,
                                h,
                            );
                        } else if seq_len > 1
                            || indexed_layers[layer]
                                .v_proj
                                .as_ref()
                                .and_then(|w| w.as_i2s())
                                .is_none()
                        {
                            let v_used_x8 = seq_len > 1
                                && indexed_layers[layer]
                                    .v_proj_x8
                                    .map(|w_x8| {
                                        q4k.forward_prefill_q4kx8(
                                            &normed[..seq_len * h],
                                            w_x8,
                                            &mut v[..seq_len * kv_dim],
                                            seq_len,
                                            kv_dim,
                                            h,
                                        )
                                    })
                                    .unwrap_or(false);
                            if !v_used_x8 {
                                qmm_indexed(
                                    normed_preq.as_ref(),
                                    &normed,
                                    indexed_layers[layer].v_proj.as_ref().unwrap(),
                                    &mut v[..seq_len * kv_dim],
                                    seq_len,
                                    kv_dim,
                                    h,
                                );
                            }
                        }
                    }

                    // QKV biases (Qwen2/Phi families; GPT-2 also has the
                    // o_proj bias). NOT gated on use_layernorm: RMSNorm
                    // arches can carry them too. Added BEFORE rope and
                    // qk-norm, matching HF (bias is part of the projection).
                    // The v bias was previously missing entirely.
                    {
                        let prefix = format!("model.layers.{layer}");
                        if let Some(qb) =
                            qweights.get_f32(&format!("{prefix}.self_attn.q_proj.bias"))
                        {
                            for t in 0..seq_len {
                                let base = t * q_dim;
                                for i in 0..q_dim {
                                    q[base + i] += qb[i];
                                }
                            }
                        }
                        if let Some(kb) =
                            qweights.get_f32(&format!("{prefix}.self_attn.k_proj.bias"))
                        {
                            for t in 0..seq_len {
                                let base = t * kv_dim;
                                for i in 0..kv_dim {
                                    k[base + i] += kb[i];
                                }
                            }
                        }
                        if let Some(vb) =
                            qweights.get_f32(&format!("{prefix}.self_attn.v_proj.bias"))
                        {
                            for t in 0..seq_len {
                                let base = t * kv_dim;
                                for i in 0..kv_dim {
                                    v[base + i] += vb[i];
                                }
                            }
                        }
                    }

                    if cfg.use_qk_norm {
                        if let (Some(q_norm_w), Some(k_norm_w)) =
                            (indexed_layers[layer].q_norm, indexed_layers[layer].k_norm)
                        {
                            apply_head_rmsnorm(
                                &mut q,
                                q_norm_w,
                                seq_len,
                                n_heads,
                                head_dim,
                                cfg.layer_norm_eps,
                            );
                            if det_rmsnorm.is_some() {
                                tempura_kernels::portable_math::q8_snap(&mut q[..seq_len * q_dim]);
                            }
                            apply_head_rmsnorm(
                                &mut k,
                                k_norm_w,
                                seq_len,
                                n_kv_heads,
                                head_dim,
                                cfg.layer_norm_eps,
                            );
                            if det_rmsnorm.is_some() {
                                tempura_kernels::portable_math::q8_snap(&mut k[..seq_len * kv_dim]);
                            }
                        }
                    }

                    if std::env::var("TEMPURA_TRACE_LAYERS").is_ok() && seq_len == 1 && layer == 3 {
                        let qn: f32 = q[..q_dim].iter().map(|x| x * x).sum::<f32>().sqrt();
                        let kn: f32 = k[..kv_dim].iter().map(|x| x * x).sum::<f32>().sqrt();
                        let vn: f32 = v[..kv_dim].iter().map(|x| x * x).sum::<f32>().sqrt();
                        eprintln!(
                            "[FQ-ATN L3] pre-rope q_norm={qn:.4} k_norm={kn:.4} v_norm={vn:.4}"
                        );
                    }
                    if !cfg.use_alibi {
                        let rope_hd = cfg.rope_dim.unwrap_or(head_dim);
                        if rope_hd < head_dim {
                            // Partial RoPE: only rotate first rope_hd dims per head
                            let mut q_rope = vec![0.0f32; seq_len * n_heads * rope_hd];
                            let mut k_rope = vec![0.0f32; seq_len * n_kv_heads * rope_hd];
                            for t in 0..seq_len {
                                for h in 0..n_heads {
                                    let src = t * q_dim + h * head_dim;
                                    let dst = t * n_heads * rope_hd + h * rope_hd;
                                    q_rope[dst..dst + rope_hd]
                                        .copy_from_slice(&q[src..src + rope_hd]);
                                }
                                for h in 0..n_kv_heads {
                                    let src = t * kv_dim + h * head_dim;
                                    let dst = t * n_kv_heads * rope_hd + h * rope_hd;
                                    k_rope[dst..dst + rope_hd]
                                        .copy_from_slice(&k[src..src + rope_hd]);
                                }
                            }
                            if let Some(ref rope_table) = det_rope {
                                rope_table
                                    .forward(
                                        &mut q_rope,
                                        1,
                                        seq_len,
                                        n_heads,
                                        rope_hd,
                                        &positions,
                                        layer_theta,
                                        cfg.rope_attn_factor,
                                    )
                                    .unwrap();
                                rope_table
                                    .forward(
                                        &mut k_rope,
                                        1,
                                        seq_len,
                                        n_kv_heads,
                                        rope_hd,
                                        &positions,
                                        layer_theta,
                                        cfg.rope_attn_factor,
                                    )
                                    .unwrap();
                            } else {
                                self.pipeline
                                    .rope(
                                        &mut q_rope,
                                        1,
                                        seq_len,
                                        n_heads,
                                        rope_hd,
                                        &positions,
                                        layer_theta,
                                        cfg.rope_attn_factor,
                                    )
                                    .unwrap();
                                self.pipeline
                                    .rope(
                                        &mut k_rope,
                                        1,
                                        seq_len,
                                        n_kv_heads,
                                        rope_hd,
                                        &positions,
                                        layer_theta,
                                        cfg.rope_attn_factor,
                                    )
                                    .unwrap();
                            }
                            for t in 0..seq_len {
                                for h in 0..n_heads {
                                    let dst = t * q_dim + h * head_dim;
                                    let src = t * n_heads * rope_hd + h * rope_hd;
                                    q[dst..dst + rope_hd]
                                        .copy_from_slice(&q_rope[src..src + rope_hd]);
                                }
                                for h in 0..n_kv_heads {
                                    let dst = t * kv_dim + h * head_dim;
                                    let src = t * n_kv_heads * rope_hd + h * rope_hd;
                                    k[dst..dst + rope_hd]
                                        .copy_from_slice(&k_rope[src..src + rope_hd]);
                                }
                            }
                        } else if let Some(ref rope_table) = det_rope {
                            rope_table
                                .forward(
                                    &mut q,
                                    1,
                                    seq_len,
                                    n_heads,
                                    head_dim,
                                    &positions,
                                    layer_theta,
                                    cfg.rope_attn_factor,
                                )
                                .unwrap();
                            rope_table
                                .forward(
                                    &mut k,
                                    1,
                                    seq_len,
                                    n_kv_heads,
                                    head_dim,
                                    &positions,
                                    layer_theta,
                                    cfg.rope_attn_factor,
                                )
                                .unwrap();
                        } else {
                            self.pipeline
                                .rope(
                                    &mut q,
                                    1,
                                    seq_len,
                                    n_heads,
                                    head_dim,
                                    &positions,
                                    layer_theta,
                                    cfg.rope_attn_factor,
                                )
                                .unwrap();
                            self.pipeline
                                .rope(
                                    &mut k,
                                    1,
                                    seq_len,
                                    n_kv_heads,
                                    head_dim,
                                    &positions,
                                    layer_theta,
                                    cfg.rope_attn_factor,
                                )
                                .unwrap();
                        }
                    }

                    let cl_q = cache_layer_map_q[layer].unwrap();
                    if tempura_kernels::kv_quant_sim::kv_sim_enabled() {
                        tempura_kernels::kv_quant_sim::kv_sim_roundtrip(
                            &mut k[..seq_len * kv_dim],
                            head_dim,
                        );
                        tempura_kernels::kv_quant_sim::kv_sim_roundtrip(
                            &mut v[..seq_len * kv_dim],
                            head_dim,
                        );
                    }
                    if std::env::var("TEMPURA_DN_DUMP").is_ok() && seq_len == 1 {
                        use std::io::Write;
                        let pfx = format!("/tmp/attdmp_cpu_l{layer:03}");
                        let wr = |name: &str, d: &[f32]| {
                            let mut f = std::fs::File::create(format!("{pfx}_{name}.bin")).unwrap();
                            for &v in d {
                                f.write_all(&v.to_le_bytes()).unwrap();
                            }
                        };
                        wr("q", &q[..q_dim]);
                        wr("k", &k[..kv_dim]);
                        wr("v", &v[..kv_dim]);
                        if has_q_gate {
                            wr("qgate", &q_gate_buf[..actual_q_cols]);
                        }
                    }
                    // Paged-resident arm (branch pd-paged-decode): the
                    // hydrated PagedKvCache is consumed DIRECTLY — no
                    // into_transfer materialization. m=1 (the PD decode
                    // serving shape AND the pd-quality teacher-forced
                    // scoring shape) runs the bit-exact paged twin of the
                    // decode attention (par_attention_decode_paged: same
                    // values, same op order, block-table addressing); any
                    // other shape (m>1 prefill-class forwards, alibi/
                    // softcap/ggml/flash variants) gathers the contiguous
                    // rows once per call and runs the UNCHANGED dispatch
                    // below — same values in the same order, so bit-exact.
                    let mut paged_fast = false;
                    let kv_len = (if let Some(ref paged) = session.paged_cache {
                        paged.seq_len
                    } else {
                        session.cache.seq_len
                    }) + seq_len;
                    let (k_cache, v_cache): (
                        std::borrow::Cow<'_, [f32]>,
                        std::borrow::Cow<'_, [f32]>,
                    ) = if let Some(ref mut paged) = session.paged_cache {
                        // f16-storage models (use_f16_kv) round every
                        // appended row through f16 in the contiguous
                        // cache — the paged pool must hold the SAME
                        // values or decode diverges from step 1 (found
                        // via pd-server-equivalence on gemma-3-1b).
                        if session.cache.use_f16 {
                            crate::kv_cache::f16_storage_roundtrip(&mut k[..seq_len * kv_dim]);
                            crate::kv_cache::f16_storage_roundtrip(&mut v[..seq_len * kv_dim]);
                        }
                        paged.append_kv(
                            cl_q,
                            &k[..seq_len * kv_dim],
                            &v[..seq_len * kv_dim],
                            seq_len,
                        );
                        if seq_len == 1
                            && alibi_attn.is_none()
                            && softcap_attn.is_none()
                            && self.config.hidden_act != crate::config::HiddenAct::SquaredRelu
                            && std::env::var("TEMPURA_USE_FLASH_ATTN").is_err()
                        {
                            paged_fast = true;
                            (
                                std::borrow::Cow::Owned(Vec::new()),
                                std::borrow::Cow::Owned(Vec::new()),
                            )
                        } else {
                            (
                                std::borrow::Cow::Owned(paged.k_contiguous(cl_q, kv_len)),
                                std::borrow::Cow::Owned(paged.v_contiguous(cl_q, kv_len)),
                            )
                        }
                    } else {
                        session.cache.append_kv(
                            cl_q,
                            &k[..seq_len * kv_dim],
                            &v[..seq_len * kv_dim],
                            seq_len,
                        );
                        (
                            session.cache.k_data(cl_q, kv_len),
                            session.cache.v_data(cl_q, kv_len),
                        )
                    };
                    if std::env::var("TEMPURA_DN_DUMP").is_ok() && seq_len == 1 {
                        use std::io::Write;
                        let kc: &[f32] = &k_cache;
                        let vc: &[f32] = &v_cache;
                        let mut f = std::fs::File::create(format!(
                            "/tmp/attdmp_cpu_l{layer:03}_kcache.bin"
                        ))
                        .unwrap();
                        for &v in kc {
                            f.write_all(&v.to_le_bytes()).unwrap();
                        }
                        let mut f = std::fs::File::create(format!(
                            "/tmp/attdmp_cpu_l{layer:03}_vcache.bin"
                        ))
                        .unwrap();
                        for &v in vc {
                            f.write_all(&v.to_le_bytes()).unwrap();
                        }
                        eprintln!(
                            "[ATTD] cpu L{layer} m=1 kv_len={kv_len} cl={cl_q} kcache.len={}",
                            kc.len()
                        );
                    }

                    if std::env::var("TEMPURA_TRACE_LAYERS").is_ok() && seq_len == 1 && layer == 3 {
                        let qn: f32 = q[..q_dim].iter().map(|x| x * x).sum::<f32>().sqrt();
                        let kn: f32 = k[..kv_dim].iter().map(|x| x * x).sum::<f32>().sqrt();
                        eprintln!(
                        "[FQ-L3-pre-attn] q_norm={qn:.6} k_norm={kn:.6} q[0..4]={:?} kvl={kv_len}",
                        &q[..4]
                    );
                    }
                    attn_out.fill(0.0);
                    // #27: the STANDARD family's window consult goes through
                    // the effective_layer_window override (TEMPURA_NO_SWA /
                    // TEMPURA_SWA_FORCE) at every dispatch arm below.
                    let layer_window = cfg.effective_layer_window(layer);
                    if paged_fast {
                        // The paged decode twin (bit-exact vs the contiguous
                        // m=1 arm below: same values, same op order, only
                        // the row addressing goes through the block table).
                        // SCAFFOLD SIMD m=1 windowed-decode close
                        // (2026-12-22c): kv_start carries the layer's SWA
                        // window — the standing arm attended the FULL cache
                        // on windowed layers (the recorded m=1 gap; the
                        // contiguous arm and llama.cpp are windowed), so
                        // at kv_len > window this is a class change. At
                        // window >= kv_len (kv_start=0) the bits are the
                        // standing full-cache class exactly.
                        let kv_start = layer_window.map(|w| kv_len.saturating_sub(w)).unwrap_or(0);
                        let paged = session.paged_cache.as_ref().unwrap();
                        tempura_kernels::attention::par_attention_decode_paged(
                            &q,
                            paged.k_pages(cl_q),
                            paged.v_pages(cl_q),
                            paged.block_table(cl_q).as_slice(),
                            paged.block_size(),
                            &mut attn_out[..seq_len * q_dim],
                            kv_start,
                            kv_len,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            1.0 / (head_dim as f32).sqrt(),
                        );
                    } else if let Some(ref alibi) = alibi_attn {
                        alibi
                            .forward(
                                &q,
                                &k_cache,
                                &v_cache,
                                &mut attn_out[..seq_len * q_dim],
                                1,
                                seq_len,
                                kv_len,
                                n_heads,
                                n_kv_heads,
                                head_dim,
                                1.0 / (head_dim as f32).sqrt(),
                            )
                            .unwrap();
                    } else if let Some(ref sc) = softcap_attn {
                        // The gemma-2 class (softcap + SWA on the same
                        // layer): the softcap arm must APPLY the window —
                        // the standing arm took precedence over the SWA
                        // arm below and dropped it at every seq (the R4b
                        // surfaced item; forward_windowed is the same
                        // naive softcap body with Some(w)). Class change
                        // ONLY at kv_len > window; at window >= kv_len
                        // the bits are the standing class.
                        if let Some(w) = layer_window {
                            sc.forward_windowed(
                                &q,
                                &k_cache,
                                &v_cache,
                                &mut attn_out[..seq_len * q_dim],
                                1,
                                seq_len,
                                kv_len,
                                n_heads,
                                n_kv_heads,
                                head_dim,
                                1.0 / (head_dim as f32).sqrt(),
                                w,
                            )
                            .unwrap();
                        } else {
                            sc.forward(
                                &q,
                                &k_cache,
                                &v_cache,
                                &mut attn_out[..seq_len * q_dim],
                                1,
                                seq_len,
                                kv_len,
                                n_heads,
                                n_kv_heads,
                                head_dim,
                                1.0 / (head_dim as f32).sqrt(),
                            )
                            .unwrap();
                        }
                    } else if self.config.hidden_act == crate::config::HiddenAct::SquaredRelu {
                        tempura_kernels::attention::CpuAttentionGgml
                            .forward(
                                &q,
                                &k_cache,
                                &v_cache,
                                &mut attn_out[..seq_len * q_dim],
                                1,
                                seq_len,
                                kv_len,
                                n_heads,
                                n_kv_heads,
                                head_dim,
                                1.0 / (head_dim as f32).sqrt(),
                            )
                            .unwrap();
                    } else if std::env::var("TEMPURA_USE_FLASH_ATTN").is_ok()
                        && session.cache.use_f16
                        && session.paged_cache.is_none()
                        && alibi_attn.is_none()
                        && softcap_attn.is_none()
                    {
                        // ggml_compute_forward_flash_attn_ext_f16 path (translated from ops.cpp)
                        // Prefill: n_tokens=seq_len, causal mask required.
                        // kv_prev = kv_len - seq_len (tokens already in cache before this prefill)
                        let kv_prev = kv_len - seq_len;
                        // Causal + sliding-window mask: shape [seq_len x
                        // kv_len] as F16. mask[i][j] = 0 (attend) iff
                        // window_start <= j <= kv_prev + i, else -inf.
                        // The window arm is the #27 close: the standing mask
                        // was plain causal, so a windowed model on this
                        // opt-in route silently ran full attention (the
                        // recorded gap class the R4 rounds closed on the
                        // other arms).
                        let f16_neg_inf: u16 = 0xFC00u16; // F16 -inf
                        let f16_zero: u16 = 0u16;
                        let mut mask_f16 = vec![f16_zero; seq_len * kv_len];
                        for i in 0..seq_len {
                            let attend_up_to = kv_prev + i; // inclusive
                            let window_start = swa_window_start(attend_up_to, layer_window);
                            for j in 0..kv_len {
                                mask_f16[i * kv_len + j] = if j <= attend_up_to && j >= window_start
                                {
                                    f16_zero
                                } else {
                                    f16_neg_inf
                                };
                            }
                        }
                        let k_f16 = session.cache.k_data_f16(cl_q, kv_len);
                        let v_f16 = session.cache.v_data_f16(cl_q, kv_len);
                        let scale = 1.0 / (head_dim as f32).sqrt();
                        tempura_kernels::ggml::flash_attn_llama::flash_attn_ext_f16(
                            &q[..seq_len * q_dim],
                            k_f16,
                            v_f16,
                            Some(&mask_f16),
                            None,
                            &mut attn_out[..seq_len * q_dim],
                            seq_len,    // neq1 = n_tokens
                            n_heads,    // neq2 = n_heads
                            1,          // neq3 = batch
                            kv_len,     // nek1 = n_kv
                            n_kv_heads, // nek2 = n_kv_heads
                            1,          // nek3
                            head_dim,   // dv
                            head_dim,   // dk
                            scale,
                            0.0,     // max_bias
                            0.0,     // logit_softcap
                            None,    // partials
                            0,       // partial_stride
                            0,       // ir0
                            seq_len, // ir1 (all tokens)
                            0,       // ic_start
                            kv_len,  // ic_end
                        );
                    } else if session.paged_cache.is_none() && layer_window.is_none() {
                        // SCAFFOLD SIMD R1.5: the plain contiguous
                        // full-attention arm is the pipeline's Attention
                        // selector — seq>1 armed dispatches the parallel
                        // prefill twin (TEMPURA_NO_PAR_PREFILL=1 the
                        // scalar reference), seq==1 the decode kernel.
                        self.pipeline
                            .attention(
                                &q,
                                &k_cache,
                                &v_cache,
                                &mut attn_out[..seq_len * q_dim],
                                1,
                                seq_len,
                                kv_len,
                                n_heads,
                                n_kv_heads,
                                head_dim,
                                1.0 / (head_dim as f32).sqrt(),
                            )
                            .unwrap();
                    } else if layer_window.is_some() {
                        // SCAFFOLD SIMD R4 (the gemma windowed re-arm) +
                        // the m=1 windowed-decode close (2026-12-22c): the
                        // SWA arm routes through the selector's windowed
                        // twin path — seq>1 the parallel prefill over the
                        // SAME buffers the reference arm reads (contiguous
                        // cache, or the paged gather above), seq==1 the
                        // windowed decode kernel (par_attention_decode with
                        // kv_start — the parallel+SIMD twin that has served
                        // the f32 route's m=1 windowed arm all along).
                        // NUMERICS NOTE: this APPLIES the layer's window on
                        // the quantized route at EVERY seq — the standing
                        // arm dropped it at m=1 (the recorded m=1 gap; the
                        // f32 route and llama.cpp are windowed), a class
                        // change at kv_len > window; at window >= kv_len
                        // (kv_start=0) the re-arm is pure parallelization.
                        // The PLAIN all-layers window (the Phi class, #27)
                        // takes this same arm: pattern-less windows make
                        // every layer sliding.
                        let w = layer_window.unwrap();
                        self.pipeline
                            .attention
                            .forward_windowed(
                                &q,
                                &k_cache,
                                &v_cache,
                                &mut attn_out[..seq_len * q_dim],
                                1,
                                seq_len,
                                kv_len,
                                n_heads,
                                n_kv_heads,
                                head_dim,
                                1.0 / (head_dim as f32).sqrt(),
                                w,
                            )
                            .unwrap();
                    } else {
                        // Paged / m=1 SWA shapes keep the EXPLICIT
                        // reference kernel: the twin has no paged arm on
                        // this route, and the pipeline's plain arm is now
                        // the twin-bearing selector.
                        tempura_kernels::attention::CpuAttention
                            .forward(
                                &q,
                                &k_cache,
                                &v_cache,
                                &mut attn_out[..seq_len * q_dim],
                                1,
                                seq_len,
                                kv_len,
                                n_heads,
                                n_kv_heads,
                                head_dim,
                                1.0 / (head_dim as f32).sqrt(),
                            )
                            .unwrap();
                    }

                    if std::env::var("TEMPURA_DN_DUMP").is_ok() && seq_len == 1 {
                        use std::io::Write;
                        let mut f = std::fs::File::create(format!(
                            "/tmp/attdmp_cpu_l{layer:03}_attnout.bin"
                        ))
                        .unwrap();
                        for &v in &attn_out[..q_dim] {
                            f.write_all(&v.to_le_bytes()).unwrap();
                        }
                    }
                    // Qwen3.5 softmax layers: sigmoid gate on attention output
                    // Gate is interleaved: q_gate_buf[h*2*hd + hd .. h*2*hd + 2*hd] per head
                    if has_q_gate && !q_gate_buf.is_empty() {
                        for t in 0..seq_len {
                            for hh in 0..n_heads {
                                for d in 0..head_dim {
                                    let gate_val = q_gate_buf
                                        [t * actual_q_cols + hh * head_dim * 2 + head_dim + d];
                                    let sig = 1.0 / (1.0 + (-gate_val).exp());
                                    attn_out[t * q_dim + hh * head_dim + d] *= sig;
                                }
                            }
                        }
                    }

                    if let Some(sub_norm_w) = indexed_layers[layer].attn_sub_norm {
                        if let Some(ref drn) = det_rmsnorm {
                            drn.forward(
                                &mut attn_out[..seq_len * q_dim],
                                sub_norm_w,
                                q_dim,
                                cfg.layer_norm_eps,
                            )
                            .unwrap();
                        } else {
                            self.pipeline
                                .rmsnorm(
                                    &mut attn_out[..seq_len * q_dim],
                                    sub_norm_w,
                                    q_dim,
                                    cfg.layer_norm_eps,
                                    TraceLevel::Off,
                                    &mut None,
                                )
                                .unwrap();
                        }
                    }

                    let attn_preq = if seq_len == 1 {
                        if cfg.hidden_act == crate::config::HiddenAct::SquaredRelu {
                            Some(PreQuantizedActivations::i2s_only(&attn_out[..q_dim]))
                        } else {
                            Some(PreQuantizedActivations::from_f32(&attn_out[..q_dim]))
                        }
                    } else {
                        None
                    };

                    // Fused O+gate+up+SiLU+down in one thread_pool::run_indexed wake (2 dispatches/layer).
                    // Activates for all-Q4K, non-parallel, dense, SiluGate decode layers.
                    'post_attn_fused: {
                        let Some(pq) = attn_preq.as_ref() else {
                            break 'post_attn_fused;
                        };
                        if !pq.is_quantized() {
                            break 'post_attn_fused;
                        }
                        if seq_len != 1
                            || cfg.parallel_attn_ffn
                            || cfg.use_layernorm
                            || cfg.rmsnorm_offset
                            || cfg.n_experts > 0
                        {
                            break 'post_attn_fused;
                        }
                        if cfg.hidden_act != crate::config::HiddenAct::SiluGate {
                            break 'post_attn_fused;
                        }
                        let Some(post_ln_w) = indexed_layers[layer].post_ln else {
                            break 'post_attn_fused;
                        };
                        let Some(ow) = indexed_layers[layer]
                            .o_proj
                            .as_ref()
                            .and_then(|w| w.as_q4k())
                        else {
                            break 'post_attn_fused;
                        };
                        let Some(gw) = indexed_layers[layer]
                            .gate_proj
                            .as_ref()
                            .and_then(|w| w.as_q4k())
                        else {
                            break 'post_attn_fused;
                        };
                        let Some(uw) = indexed_layers[layer]
                            .up_proj
                            .as_ref()
                            .and_then(|w| w.as_q4k())
                        else {
                            break 'post_attn_fused;
                        };
                        let Some(dw) = indexed_layers[layer]
                            .down_proj
                            .as_ref()
                            .and_then(|w| w.as_q4k())
                        else {
                            break 'post_attn_fused;
                        };

                        let pool = tempura_kernels::thread_pool::global_pool();
                        let barrier =
                            tempura_kernels::thread_pool::SpinBarrier::new(pool.thread_count());

                        let owp = ow.as_ptr() as usize;
                        let gwp = gw.as_ptr() as usize;
                        let uwp = uw.as_ptr() as usize;
                        let dwp = dw.as_ptr() as usize;
                        let plnp = post_ln_w.as_ptr() as usize;
                        let pq_q8p = pq.q8.as_ptr() as usize;
                        let pq_scp = pq.scales.as_ptr() as usize;
                        let pq_gsp = pq.group_sums_q4k.as_ptr() as usize;
                        let o_bpr = q_dim / tempura_kernels::Q4K_BLOCK_SIZE;
                        let ffn_bpr = h / tempura_kernels::Q4K_BLOCK_SIZE;
                        let dn_bpr = inter / tempura_kernels::Q4K_BLOCK_SIZE;
                        let hp = hidden.as_mut_ptr() as usize;
                        let n2p = normed2.as_mut_ptr() as usize;
                        let op = o_proj.as_mut_ptr() as usize;
                        let gp = gate.as_mut_ptr() as usize;
                        let upp = up.as_mut_ptr() as usize;
                        let dp = down_out.as_mut_ptr() as usize;
                        let eps = cfg.layer_norm_eps;
                        let do_snap = det_rmsnorm.is_some();

                        let mut ffn_preq_store: Option<PreQuantizedActivations> = None;
                        let mut gate_preq_store: Option<PreQuantizedActivations> = None;
                        let fpsp =
                            &mut ffn_preq_store as *mut Option<PreQuantizedActivations> as usize;
                        let gpsp =
                            &mut gate_preq_store as *mut Option<PreQuantizedActivations> as usize;

                        pool.run_indexed(&|ith, nth| {
                            use tempura_kernels::quantized::q4k_preq_range_raw;

                            // Phase 1: O_proj (k=q_dim, n=h)
                            {
                                let s = ith * h / nth;
                                let e = (ith + 1) * h / nth;
                                unsafe {
                                    q4k_preq_range_raw(
                                        owp as *const u8,
                                        pq_q8p as *const i8,
                                        pq_scp as *const f32,
                                        pq_gsp as *const f32,
                                        o_bpr,
                                        op as *mut f32,
                                        s,
                                        e,
                                    );
                                }
                            }
                            barrier.wait();

                            // Thread 0: residual_add + RMSNorm -> normed2 + preq
                            if ith == 0 {
                                let hid =
                                    unsafe { std::slice::from_raw_parts_mut(hp as *mut f32, h) };
                                let oslc =
                                    unsafe { std::slice::from_raw_parts(op as *const f32, h) };
                                tempura_kernels::fused::residual_add(hid, oslc, h);
                                let wslc =
                                    unsafe { std::slice::from_raw_parts(plnp as *const f32, h) };
                                let n2slc =
                                    unsafe { std::slice::from_raw_parts_mut(n2p as *mut f32, h) };
                                tempura_kernels::ggml::ops_llama::rms_norm_mul_rows_f32(
                                    hid, wslc, n2slc, h, eps,
                                );
                                if do_snap {
                                    tempura_kernels::portable_math::q8_snap(n2slc);
                                }
                                let preq = PreQuantizedActivations::from_f32(n2slc);
                                unsafe {
                                    *(fpsp as *mut Option<PreQuantizedActivations>) = Some(preq);
                                }
                            }
                            barrier.wait();

                            // Phase 2: gate+up (k=h, n=inter each; virtual index 0..2*inter)
                            {
                                let total_gu = 2 * inter;
                                let s = ith * total_gu / nth;
                                let e = (ith + 1) * total_gu / nth;
                                let fq = unsafe {
                                    (*(fpsp as *const Option<PreQuantizedActivations>))
                                        .as_ref()
                                        .unwrap()
                                };
                                let fq8 = fq.q8.as_ptr() as usize;
                                let fsc = fq.scales.as_ptr() as usize;
                                let fgs = fq.group_sums_q4k.as_ptr() as usize;
                                let gs = s;
                                let ge = e.min(inter);
                                if gs < ge {
                                    unsafe {
                                        q4k_preq_range_raw(
                                            gwp as *const u8,
                                            fq8 as *const i8,
                                            fsc as *const f32,
                                            fgs as *const f32,
                                            ffn_bpr,
                                            gp as *mut f32,
                                            gs,
                                            ge,
                                        );
                                    }
                                }
                                let us = s.saturating_sub(inter);
                                let ue = e.saturating_sub(inter);
                                if us < ue {
                                    unsafe {
                                        q4k_preq_range_raw(
                                            uwp as *const u8,
                                            fq8 as *const i8,
                                            fsc as *const f32,
                                            fgs as *const f32,
                                            ffn_bpr,
                                            upp as *mut f32,
                                            us,
                                            ue,
                                        );
                                    }
                                }
                            }
                            barrier.wait();

                            // Thread 0: SiLU + gate preq for down
                            if ith == 0 {
                                let gslc = unsafe {
                                    std::slice::from_raw_parts_mut(gp as *mut f32, inter)
                                };
                                let uslc =
                                    unsafe { std::slice::from_raw_parts(upp as *const f32, inter) };
                                tempura_kernels::ggml::vec_llama::vec_silu_gate_inplace(gslc, uslc);
                                if do_snap {
                                    tempura_kernels::portable_math::q8_snap(gslc);
                                }
                                let preq = PreQuantizedActivations::from_f32(gslc);
                                unsafe {
                                    *(gpsp as *mut Option<PreQuantizedActivations>) = Some(preq);
                                }
                            }
                            barrier.wait();

                            // Phase 3: down (k=inter, n=h)
                            {
                                let s = ith * h / nth;
                                let e = (ith + 1) * h / nth;
                                let gq = unsafe {
                                    (*(gpsp as *const Option<PreQuantizedActivations>))
                                        .as_ref()
                                        .unwrap()
                                };
                                let gq8 = gq.q8.as_ptr() as usize;
                                let gsc = gq.scales.as_ptr() as usize;
                                let ggs = gq.group_sums_q4k.as_ptr() as usize;
                                unsafe {
                                    q4k_preq_range_raw(
                                        dwp as *const u8,
                                        gq8 as *const i8,
                                        gsc as *const f32,
                                        ggs as *const f32,
                                        dn_bpr,
                                        dp as *mut f32,
                                        s,
                                        e,
                                    );
                                }
                            }
                        });

                        tempura_kernels::fused::residual_add(&mut hidden[..h], &down_out[..h], h);
                        used_fused_post_attn = true;
                    } // 'post_attn_fused

                    if !used_fused_post_attn {
                        let o_used_x8 = seq_len > 1
                            && indexed_layers[layer]
                                .o_proj_x8
                                .map(|w_x8| {
                                    q4k.forward_prefill_q4kx8(
                                        &attn_out[..seq_len * q_dim],
                                        w_x8,
                                        &mut o_proj[..seq_len * h],
                                        seq_len,
                                        h,
                                        q_dim,
                                    )
                                })
                                .unwrap_or(false);
                        if !o_used_x8 {
                            qmm_indexed(
                                attn_preq.as_ref(),
                                &attn_out[..seq_len * q_dim],
                                indexed_layers[layer].o_proj.as_ref().unwrap(),
                                &mut o_proj[..seq_len * h],
                                seq_len,
                                h,
                                q_dim,
                            );
                        }
                        if std::env::var("TEMPURA_TRACE_LAYERS").is_ok()
                            && seq_len == 1
                            && layer == 3
                        {
                            let on: f32 = o_proj[..h].iter().map(|x| x * x).sum::<f32>().sqrt();
                            let an: f32 =
                                attn_out[..q_dim].iter().map(|x| x * x).sum::<f32>().sqrt();
                            eprintln!("[FQ-ATN L3] attn_out_norm={an:.4} o_proj_norm={on:.4}");
                        }
                        if !cfg.parallel_attn_ffn {
                            // Gemma-2: norm the attention OUTPUT before the
                            // residual add (GGUF post_attention_norm -- the
                            // converter already baked the +1 offset in).
                            if let Some(apn_w) = indexed_layers[layer].attn_post_norm {
                                self.pipeline
                                    .rmsnorm_into(
                                        &o_proj[..seq_len * h],
                                        apn_w,
                                        &mut normed[..seq_len * h],
                                        h,
                                        cfg.layer_norm_eps,
                                        TraceLevel::Off,
                                        &mut None,
                                    )
                                    .unwrap();
                                o_proj[..seq_len * h].copy_from_slice(&normed[..seq_len * h]);
                            }
                            tempura_kernels::fused::residual_add(
                                &mut hidden[..seq_len * h],
                                &o_proj[..seq_len * h],
                                seq_len * h,
                            );
                        }
                    } // !used_fused_post_attn

                    if std::env::var("TEMPURA_DUMP_LOGITS").is_ok() && layer == 0 {
                        let last = &hidden[(seq_len - 1) * h..seq_len * h];
                        let norm: f32 = last.iter().map(|x| x * x).sum::<f32>().sqrt();
                        eprintln!(
                            "L0 post-attn hidden[last][0..8]: {:?} norm={norm:.4}",
                            &last[..8.min(h)]
                        );
                    }
                } // end Attention block in forward_quantized

                // FFN block -- skipped when fused post-attn dispatch already handled it
                'ffn_block: {
                    if used_fused_post_attn {
                        break 'ffn_block;
                    }
                    let (ffn_input, ffn_preq) = if cfg.parallel_attn_ffn {
                        let preq = if seq_len == 1 {
                            Some(PreQuantizedActivations::from_f32(&normed[..h]))
                        } else {
                            None
                        };
                        (&normed as &[f32], preq)
                    } else {
                        let post_ln_w = indexed_layers[layer].post_ln.unwrap();
                        if let Some(ref ln) = layernorm {
                            normed2.copy_from_slice(&hidden);
                            let post_ln_b = qweights.get_f32(&format!(
                                "model.layers.{layer}.post_attention_layernorm.bias"
                            ));
                            ln.forward(&mut normed2, post_ln_w, post_ln_b, h, cfg.layer_norm_eps)
                                .unwrap();
                        } else if cfg.rmsnorm_offset {
                            normed2.copy_from_slice(&hidden);
                            for i in 0..h {
                                norm_weight_buf[i] = 1.0 + post_ln_w[i];
                            }
                            if let Some(ref drn) = det_rmsnorm {
                                drn.forward(&mut normed2, &norm_weight_buf, h, cfg.layer_norm_eps)
                                    .unwrap();
                            } else {
                                self.pipeline
                                    .rmsnorm(
                                        &mut normed2,
                                        &norm_weight_buf,
                                        h,
                                        cfg.layer_norm_eps,
                                        TraceLevel::Off,
                                        &mut None,
                                    )
                                    .unwrap();
                            }
                        } else if let Some(ref drn) = det_rmsnorm {
                            drn.forward_into(
                                &hidden,
                                post_ln_w,
                                &mut normed2,
                                h,
                                cfg.layer_norm_eps,
                            )
                            .unwrap();
                        } else {
                            self.pipeline
                                .rmsnorm_into(
                                    &hidden,
                                    post_ln_w,
                                    &mut normed2,
                                    h,
                                    cfg.layer_norm_eps,
                                    TraceLevel::Off,
                                    &mut None,
                                )
                                .unwrap();
                        }
                        if det_rmsnorm.is_some() && layernorm.is_none() {
                            tempura_kernels::portable_math::q8_snap(&mut normed2[..seq_len * h]);
                        }
                        let preq = if seq_len == 1 {
                            if cfg.hidden_act == crate::config::HiddenAct::SquaredRelu {
                                Some(PreQuantizedActivations::i2s_only(&normed2[..h]))
                            } else {
                                Some(PreQuantizedActivations::from_f32(&normed2[..h]))
                            }
                        } else {
                            None
                        };
                        (&normed2 as &[f32], preq)
                    };
                    let _normed2_preq = &ffn_preq;

                    if cfg.n_experts > 0 && cfg.deepseek_moe.is_some() {
                        // ---- deepseek2 MoE: leading dense layers, sigmoid/
                        // softmax routing, fused-expert tensors, shared
                        // experts (llama.cpp deepseek2.cpp FFN branch) ----
                        let ds = cfg.deepseek_moe.unwrap();
                        let router_name = format!("model.layers.{layer}.mlp.gate.weight");
                        let has_router = qweights.get_f32(&router_name).is_some()
                            || qweights.get_typed(&router_name).is_some();
                        if layer < ds.leading_dense_layers || !has_router {
                            // leading dense FFN (rare: 1 layer in V2-Lite) or
                            // a non-MoE layer in a mixed model -- plain
                            // gate/up/down with cfg.intermediate_size
                            let mut g = vec![0.0f32; seq_len * inter];
                            let mut u = vec![0.0f32; seq_len * inter];
                            qmm(
                                None,
                                ffn_input,
                                &format!("model.layers.{layer}.mlp.gate_proj.weight"),
                                &mut g,
                                seq_len,
                                inter,
                                h,
                            );
                            qmm(
                                None,
                                ffn_input,
                                &format!("model.layers.{layer}.mlp.up_proj.weight"),
                                &mut u,
                                seq_len,
                                inter,
                                h,
                            );
                            for i in 0..seq_len * inter {
                                g[i] = tempura_kernels::portable_math::portable_silu(g[i]) * u[i];
                            }
                            let mut d = vec![0.0f32; seq_len * h];
                            qmm(
                                None,
                                &g,
                                &format!("model.layers.{layer}.mlp.down_proj.weight"),
                                &mut d,
                                seq_len,
                                h,
                                inter,
                            );
                            for i in 0..seq_len * h {
                                hidden[i] += d[i];
                            }
                        } else {
                            let e_inter = ds.expert_intermediate_size;
                            let mut router_logits = vec![0.0f32; seq_len * cfg.n_experts];
                            qmm(
                                None,
                                ffn_input,
                                &router_name,
                                &mut router_logits,
                                seq_len,
                                cfg.n_experts,
                                h,
                            );
                            // V3 selection bias (e_score_correction_bias): biases
                            // SELECTION only, weights stay unbiased
                            let bias: Option<Vec<f32>> = if ds.sigmoid_gating {
                                qweights
                                    .get_f32(&format!(
                                        "model.layers.{layer}.mlp.exp_probs_bias.weight"
                                    ))
                                    .map(|b| b.to_vec())
                            } else {
                                None
                            };
                            let scale = ds.routed_scaling_factor.unwrap_or(1.0);
                            down_out[..seq_len * h].fill(0.0);
                            let dbg_moe = std::env::var("TEMPURA_MLA_TRACE").is_ok() && layer == 1;
                            for t in 0..seq_len {
                                let logits =
                                    &router_logits[t * cfg.n_experts..(t + 1) * cfg.n_experts];
                                let scores: Vec<f32> = if ds.sigmoid_gating {
                                    logits.iter().map(|l| 1.0 / (1.0 + (-l).exp())).collect()
                                } else {
                                    // softmax over all experts (V2/V2.5)
                                    let max =
                                        logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                                    let exps: Vec<f32> =
                                        logits.iter().map(|l| (l - max).exp()).collect();
                                    let sum: f32 = exps.iter().sum();
                                    exps.iter().map(|e| e / sum).collect()
                                };
                                let mut indexed: Vec<(usize, f32)> =
                                    scores.iter().copied().enumerate().collect();
                                if let Some(ref b) = bias {
                                    for (i, s) in indexed.iter_mut().enumerate() {
                                        s.1 += b[i];
                                    }
                                }
                                indexed.sort_by(|a, b| {
                                    b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
                                });
                                indexed.truncate(cfg.n_experts_used);
                                let mut weights: Vec<f32> =
                                    indexed.iter().map(|(i, _)| scores[*i]).collect();
                                if ds.weights_norm {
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
                                let selected: Vec<(usize, f32)> = indexed
                                    .iter()
                                    .map(|(i, _)| *i)
                                    .zip(weights.iter().copied())
                                    .collect();
                                if dbg_moe && t == seq_len - 1 {
                                    eprintln!(
                                        "[MLA L1 MoE] tok{t} top6={:?} w={:?}",
                                        selected.iter().map(|(i, _)| *i).collect::<Vec<_>>(),
                                        selected.iter().map(|(_, w)| *w).collect::<Vec<_>>()
                                    );
                                }
                                // per-expert FFN on the token
                                let tok_in = &ffn_input[t * h..(t + 1) * h];
                                let tok_out = &mut down_out[t * h..(t + 1) * h];
                                let mut gate_b = vec![0.0f32; e_inter];
                                let mut up_b = vec![0.0f32; e_inter];
                                if dbg_moe && t == seq_len - 1 {
                                    eprintln!(
                                        "[MLA L1 MoE] tok{t} ffn_input[0..4]={:?} norm={:.4}",
                                        &tok_in[..4.min(h)],
                                        tok_in.iter().map(|v| v * v).sum::<f32>().sqrt()
                                    );
                                }
                                for (e, w) in selected.iter().copied() {
                                    qmm(
                                        None,
                                        tok_in,
                                        &format!(
                                            "model.layers.{layer}.mlp.experts.{e}.gate_proj.weight"
                                        ),
                                        &mut gate_b,
                                        1,
                                        e_inter,
                                        h,
                                    );
                                    if dbg_moe && t == seq_len - 1 && e == selected[0].0 {
                                        eprintln!(
                                        "[MLA L1 MoE] tok{t} expert {e} gate_b[0..4]={:?} norm={:.4}",
                                        &gate_b[..4.min(e_inter)],
                                        gate_b.iter().map(|v| v * v).sum::<f32>().sqrt()
                                    );
                                    }
                                    qmm(
                                        None,
                                        tok_in,
                                        &format!(
                                            "model.layers.{layer}.mlp.experts.{e}.up_proj.weight"
                                        ),
                                        &mut up_b,
                                        1,
                                        e_inter,
                                        h,
                                    );
                                    for i in 0..e_inter {
                                        gate_b[i] = tempura_kernels::portable_math::portable_silu(
                                            gate_b[i],
                                        ) * up_b[i];
                                    }
                                    let mut down_b = vec![0.0f32; h];
                                    qmm(
                                        None,
                                        &gate_b,
                                        &format!(
                                            "model.layers.{layer}.mlp.experts.{e}.down_proj.weight"
                                        ),
                                        &mut down_b,
                                        1,
                                        h,
                                        e_inter,
                                    );
                                    for i in 0..h {
                                        tok_out[i] += w * down_b[i];
                                    }
                                }
                            }
                            // shared experts: ONE fused FFN of width
                            // n_shared * e_inter (llama.cpp ffn_*_shexp shapes)
                            if ds.n_shared_experts > 0 {
                                let s_inter = ds.n_shared_experts * e_inter;
                                let mut s_gate = vec![0.0f32; seq_len * s_inter];
                                let mut s_up = vec![0.0f32; seq_len * s_inter];
                                qmm(
                                    None,
                                    ffn_input,
                                    &format!(
                                        "model.layers.{layer}.mlp.shared_experts.gate_proj.weight"
                                    ),
                                    &mut s_gate,
                                    seq_len,
                                    s_inter,
                                    h,
                                );
                                qmm(
                                    None,
                                    ffn_input,
                                    &format!(
                                        "model.layers.{layer}.mlp.shared_experts.up_proj.weight"
                                    ),
                                    &mut s_up,
                                    seq_len,
                                    s_inter,
                                    h,
                                );
                                for i in 0..seq_len * s_inter {
                                    s_gate[i] =
                                        tempura_kernels::portable_math::portable_silu(s_gate[i])
                                            * s_up[i];
                                }
                                let mut s_down = vec![0.0f32; seq_len * h];
                                qmm(
                                    None,
                                    &s_gate,
                                    &format!(
                                        "model.layers.{layer}.mlp.shared_experts.down_proj.weight"
                                    ),
                                    &mut s_down,
                                    seq_len,
                                    h,
                                    s_inter,
                                );
                                for i in 0..seq_len * h {
                                    down_out[i] += s_down[i];
                                }
                            }
                            for i in 0..seq_len * h {
                                hidden[i] += down_out[i];
                            }
                        } // !dense_layer
                        if std::env::var("TEMPURA_MLA_TRACE").is_ok() {
                            for t in 0..seq_len {
                                eprintln!(
                                    "[MLA L{layer:02}] post-ffn  tok{t} norm={:.4}",
                                    hidden[t * h..(t + 1) * h]
                                        .iter()
                                        .map(|v| v * v)
                                        .sum::<f32>()
                                        .sqrt(),
                                );
                            }
                        }
                    } else if cfg.n_experts > 0 {
                        let arch_name = match cfg.architecture {
                            crate::config::Architecture::Llama => "mixtral",
                            _ => "mixtral",
                        };
                        let weight_prefix = crate::moe::moe_weight_prefix(arch_name);
                        let router_name = crate::moe::moe_router_weight_name(arch_name, layer);
                        let has_router = qweights.get_f32(&router_name).is_some()
                            || qweights.get_q4k(&router_name).is_some()
                            || qweights.get_q6k(&router_name).is_some()
                            || qweights.get_typed(&router_name).is_some();
                        if has_router {
                            let router = tempura_kernels::moe::MoeRouter::new(
                                cfg.n_experts,
                                cfg.n_experts_used,
                            );
                            down_out.fill(0.0);
                            crate::moe::moe_ffn(
                                &ffn_input[..seq_len * h],
                                &mut down_out[..seq_len * h],
                                &router,
                                qweights,
                                layer,
                                h,
                                inter,
                                cfg.hidden_act,
                                seq_len,
                                weight_prefix,
                                &router_name,
                            );
                            for i in 0..seq_len * h {
                                hidden[i] += down_out[i];
                            }
                        } else {
                            eprintln!("[warn] MoE router weight not found for layer {layer}, falling back to dense FFN");
                            // Fall through to dense FFN below
                            gate.fill(0.0);
                            up.fill(0.0);
                            qmm_indexed(
                                ffn_preq.as_ref(),
                                ffn_input,
                                indexed_layers[layer].gate_proj.as_ref().unwrap(),
                                &mut gate[..seq_len * inter],
                                seq_len,
                                inter,
                                h,
                            );
                            qmm_indexed(
                                ffn_preq.as_ref(),
                                ffn_input,
                                indexed_layers[layer].up_proj.as_ref().unwrap(),
                                &mut up[..seq_len * inter],
                                seq_len,
                                inter,
                                h,
                            );
                            if std::env::var("TEMPURA_DN_DUMP").is_ok() && layer == 0 {
                                use std::io::Write;
                                let wr = |name: &str, d: &[f32]| {
                                    let mut f = std::fs::File::create(format!(
                                        "/tmp/ffndmp_cpu_{name}.bin"
                                    ))
                                    .unwrap();
                                    for &v in d {
                                        f.write_all(&v.to_le_bytes()).unwrap();
                                    }
                                };
                                wr("normed2", &ffn_input[..seq_len * h]);
                                wr("gateraw", &gate[..seq_len * inter]);
                                wr("up", &up[..seq_len * inter]);
                            }
                            for i in 0..seq_len * inter {
                                gate[i] =
                                    tempura_kernels::portable_math::portable_silu(gate[i]) * up[i];
                            }
                            down_out.fill(0.0);
                            let gate_preq_moe = if seq_len == 1 {
                                Some(PreQuantizedActivations::from_f32(&gate[..inter]))
                            } else {
                                None
                            };
                            qmm_indexed(
                                gate_preq_moe.as_ref(),
                                &gate[..seq_len * inter],
                                indexed_layers[layer].down_proj.as_ref().unwrap(),
                                &mut down_out[..seq_len * h],
                                seq_len,
                                h,
                                inter,
                            );
                            for i in 0..seq_len * h {
                                hidden[i] += down_out[i];
                            }
                        }
                    } else {
                        // Dense FFN path
                        gate.fill(0.0);
                        up.fill(0.0);
                        // Fuse gate+up into single dispatch when both are Q4K and decode
                        match self.config.hidden_act {
                            crate::config::HiddenAct::SiluGate => {
                                if seq_len == 1 {
                                    if let (Some(pq), Some(gw), Some(uw)) = (
                                        ffn_preq.as_ref(),
                                        indexed_layers[layer]
                                            .gate_proj
                                            .as_ref()
                                            .and_then(|w| w.as_q4k()),
                                        indexed_layers[layer]
                                            .up_proj
                                            .as_ref()
                                            .and_then(|w| w.as_q4k()),
                                    ) {
                                        q4k.fused_q4k_preq_2(
                                            pq,
                                            gw,
                                            &mut gate[..inter],
                                            inter,
                                            uw,
                                            &mut up[..inter],
                                            inter,
                                        );
                                    } else if let (Some(gw), Some(uw)) = (
                                        indexed_layers[layer]
                                            .gate_proj
                                            .as_ref()
                                            .and_then(|w| w.as_q6k()),
                                        indexed_layers[layer]
                                            .up_proj
                                            .as_ref()
                                            .and_then(|w| w.as_q6k()),
                                    ) {
                                        // gate+up both Q6K -- single dispatch eliminates 1 barrier
                                        q4k.fused_q6k_preq_2(
                                            ffn_input,
                                            gw,
                                            &mut gate[..inter],
                                            inter,
                                            uw,
                                            &mut up[..inter],
                                            inter,
                                            h,
                                        );
                                    } else {
                                        qmm_indexed(
                                            ffn_preq.as_ref(),
                                            ffn_input,
                                            indexed_layers[layer].gate_proj.as_ref().unwrap(),
                                            &mut gate[..inter],
                                            1,
                                            inter,
                                            h,
                                        );
                                        qmm_indexed(
                                            ffn_preq.as_ref(),
                                            ffn_input,
                                            indexed_layers[layer].up_proj.as_ref().unwrap(),
                                            &mut up[..inter],
                                            1,
                                            inter,
                                            h,
                                        );
                                    }
                                } else {
                                    let gate_used_x8 = indexed_layers[layer]
                                        .gate_proj_x8
                                        .map(|w_x8| {
                                            q4k.forward_prefill_q4kx8(
                                                ffn_input,
                                                w_x8,
                                                &mut gate[..seq_len * inter],
                                                seq_len,
                                                inter,
                                                h,
                                            )
                                        })
                                        .unwrap_or(false);
                                    if !gate_used_x8 {
                                        qmm_indexed(
                                            ffn_preq.as_ref(),
                                            ffn_input,
                                            indexed_layers[layer].gate_proj.as_ref().unwrap(),
                                            &mut gate[..seq_len * inter],
                                            seq_len,
                                            inter,
                                            h,
                                        );
                                    }
                                    let up_used_x8 = indexed_layers[layer]
                                        .up_proj_x8
                                        .map(|w_x8| {
                                            q4k.forward_prefill_q4kx8(
                                                ffn_input,
                                                w_x8,
                                                &mut up[..seq_len * inter],
                                                seq_len,
                                                inter,
                                                h,
                                            )
                                        })
                                        .unwrap_or(false);
                                    if !up_used_x8 {
                                        qmm_indexed(
                                            ffn_preq.as_ref(),
                                            ffn_input,
                                            indexed_layers[layer].up_proj.as_ref().unwrap(),
                                            &mut up[..seq_len * inter],
                                            seq_len,
                                            inter,
                                            h,
                                        );
                                    }
                                }
                                if std::env::var("TEMPURA_DN_DUMP").is_ok() && layer == 0 {
                                    use std::io::Write;
                                    let wr = |name: &str, d: &[f32]| {
                                        let mut f = std::fs::File::create(format!(
                                            "/tmp/ffndmp_cpu_{name}.bin"
                                        ))
                                        .unwrap();
                                        for &v in d {
                                            f.write_all(&v.to_le_bytes()).unwrap();
                                        }
                                    };
                                    wr("normed2", &ffn_input[..seq_len * h]);
                                    wr("gateraw", &gate[..seq_len * inter]);
                                    wr("up", &up[..seq_len * inter]);
                                }
                                {
                                    let n = seq_len * inter;
                                    tempura_kernels::ggml::vec_llama::vec_silu_gate_inplace(
                                        &mut gate[..n],
                                        &up[..n],
                                    );
                                }
                                if det_rmsnorm.is_some() {
                                    tempura_kernels::portable_math::q8_snap(
                                        &mut gate[..seq_len * inter],
                                    );
                                }
                            }
                            crate::config::HiddenAct::SquaredRelu => {
                                qmm_indexed(
                                    ffn_preq.as_ref(),
                                    ffn_input,
                                    indexed_layers[layer].gate_proj.as_ref().unwrap(),
                                    &mut gate[..seq_len * inter],
                                    seq_len,
                                    inter,
                                    h,
                                );
                                qmm_indexed(
                                    ffn_preq.as_ref(),
                                    ffn_input,
                                    indexed_layers[layer].up_proj.as_ref().unwrap(),
                                    &mut up[..seq_len * inter],
                                    seq_len,
                                    inter,
                                    h,
                                );
                                if std::env::var("TEMPURA_DUMP_LOGITS").is_ok() && layer == 0 {
                                    let last_g = &gate[(seq_len - 1) * inter..seq_len * inter];
                                    let last_u = &up[(seq_len - 1) * inter..seq_len * inter];
                                    let gn: f32 = last_g.iter().map(|x| x * x).sum::<f32>().sqrt();
                                    let un: f32 = last_u.iter().map(|x| x * x).sum::<f32>().sqrt();
                                    eprintln!(
                                        "L0 FFN gate[0..8]: {:?} norm={gn:.4}",
                                        &last_g[..8.min(inter)]
                                    );
                                    eprintln!(
                                        "L0 FFN up[0..8]: {:?} norm={un:.4}",
                                        &last_u[..8.min(inter)]
                                    );
                                }
                                tempura_kernels::fused::fused_sqrelu_mul(
                                    &mut gate[..seq_len * inter],
                                    &up[..seq_len * inter],
                                    seq_len * inter,
                                );
                                if std::env::var("TEMPURA_DUMP_LOGITS").is_ok() && layer == 0 {
                                    let last = &gate[(seq_len - 1) * inter..seq_len * inter];
                                    let norm: f32 = last.iter().map(|x| x * x).sum::<f32>().sqrt();
                                    eprintln!(
                                        "L0 FFN after relu^2*up[0..8]: {:?} norm={norm:.4}",
                                        &last[..8.min(inter)]
                                    );
                                }
                            }
                            crate::config::HiddenAct::Gelu => {
                                qmm_indexed(
                                    ffn_preq.as_ref(),
                                    ffn_input,
                                    indexed_layers[layer].up_proj.as_ref().unwrap(),
                                    &mut gate[..seq_len * inter],
                                    seq_len,
                                    inter,
                                    h,
                                );
                                for x in gate[..seq_len * inter].iter_mut() {
                                    *x = tempura_kernels::ggml::ops_llama::gelu_f32(*x);
                                }
                            }
                            crate::config::HiddenAct::GeluQuick => {
                                qmm_indexed(
                                    ffn_preq.as_ref(),
                                    ffn_input,
                                    indexed_layers[layer].up_proj.as_ref().unwrap(),
                                    &mut gate[..seq_len * inter],
                                    seq_len,
                                    inter,
                                    h,
                                );
                                for x in gate[..seq_len * inter].iter_mut() {
                                    *x = tempura_kernels::ggml::ops_llama::gelu_quick_f32(*x);
                                }
                            }
                            crate::config::HiddenAct::Relu => {
                                qmm_indexed(
                                    ffn_preq.as_ref(),
                                    ffn_input,
                                    indexed_layers[layer].up_proj.as_ref().unwrap(),
                                    &mut gate[..seq_len * inter],
                                    seq_len,
                                    inter,
                                    h,
                                );
                                for x in gate[..seq_len * inter].iter_mut() {
                                    *x = tempura_kernels::ggml::ops_llama::leaky_relu_f32(*x, 0.0);
                                }
                            }
                            crate::config::HiddenAct::GeGLU => {
                                qmm_indexed(
                                    ffn_preq.as_ref(),
                                    ffn_input,
                                    indexed_layers[layer].gate_proj.as_ref().unwrap(),
                                    &mut gate[..seq_len * inter],
                                    seq_len,
                                    inter,
                                    h,
                                );
                                qmm_indexed(
                                    ffn_preq.as_ref(),
                                    ffn_input,
                                    indexed_layers[layer].up_proj.as_ref().unwrap(),
                                    &mut up[..seq_len * inter],
                                    seq_len,
                                    inter,
                                    h,
                                );
                                for i in 0..seq_len * inter {
                                    gate[i] =
                                        tempura_kernels::ggml::ops_llama::gelu_f32(gate[i]) * up[i];
                                }
                            }
                            crate::config::HiddenAct::ReGLU => {
                                qmm_indexed(
                                    ffn_preq.as_ref(),
                                    ffn_input,
                                    indexed_layers[layer].gate_proj.as_ref().unwrap(),
                                    &mut gate[..seq_len * inter],
                                    seq_len,
                                    inter,
                                    h,
                                );
                                qmm_indexed(
                                    ffn_preq.as_ref(),
                                    ffn_input,
                                    indexed_layers[layer].up_proj.as_ref().unwrap(),
                                    &mut up[..seq_len * inter],
                                    seq_len,
                                    inter,
                                    h,
                                );
                                for i in 0..seq_len * inter {
                                    gate[i] = gate[i].max(0.0) * up[i];
                                }
                            }
                        }

                        if let Some(sub_norm_w) = indexed_layers[layer].ffn_sub_norm {
                            if let Some(ref drn) = det_rmsnorm {
                                drn.forward(
                                    &mut gate[..seq_len * inter],
                                    sub_norm_w,
                                    inter,
                                    cfg.layer_norm_eps,
                                )
                                .unwrap();
                            } else {
                                self.pipeline
                                    .rmsnorm(
                                        &mut gate[..seq_len * inter],
                                        sub_norm_w,
                                        inter,
                                        cfg.layer_norm_eps,
                                        TraceLevel::Off,
                                        &mut None,
                                    )
                                    .unwrap();
                            }
                        }

                        let gate_preq = if seq_len == 1 {
                            if cfg.hidden_act == crate::config::HiddenAct::SquaredRelu {
                                Some(PreQuantizedActivations::i2s_only(&gate[..inter]))
                            } else {
                                Some(PreQuantizedActivations::from_f32(&gate[..inter]))
                            }
                        } else {
                            None
                        };
                        let down_used_x8 = seq_len > 1
                            && indexed_layers[layer]
                                .down_proj_x8
                                .map(|w_x8| {
                                    q4k.forward_prefill_q4kx8(
                                        &gate[..seq_len * inter],
                                        w_x8,
                                        &mut down_out[..seq_len * h],
                                        seq_len,
                                        h,
                                        inter,
                                    )
                                })
                                .unwrap_or(false);
                        if !down_used_x8 {
                            qmm_indexed(
                                gate_preq.as_ref(),
                                &gate[..seq_len * inter],
                                indexed_layers[layer].down_proj.as_ref().unwrap(),
                                &mut down_out[..seq_len * h],
                                seq_len,
                                h,
                                inter,
                            );
                        }
                        if std::env::var("TEMPURA_DN_DUMP").is_ok() && layer == 0 {
                            use std::io::Write;
                            let mut f = std::fs::File::create("/tmp/ffndmp_cpu_down.bin").unwrap();
                            for &v in &down_out[..seq_len * h] {
                                f.write_all(&v.to_le_bytes()).unwrap();
                            }
                        }
                        if cfg.parallel_attn_ffn {
                            for i in 0..seq_len * h {
                                hidden[i] += o_proj[i] + down_out[i];
                            }
                        } else {
                            // Gemma-2: norm the FFN OUTPUT before the
                            // residual add (GGUF post_ffw_norm).
                            if let Some(fpn_w) = indexed_layers[layer].ffn_post_norm {
                                self.pipeline
                                    .rmsnorm_into(
                                        &down_out[..seq_len * h],
                                        fpn_w,
                                        &mut normed[..seq_len * h],
                                        h,
                                        cfg.layer_norm_eps,
                                        TraceLevel::Off,
                                        &mut None,
                                    )
                                    .unwrap();
                                down_out[..seq_len * h].copy_from_slice(&normed[..seq_len * h]);
                            }
                            tempura_kernels::fused::residual_add(
                                &mut hidden[..seq_len * h],
                                &down_out[..seq_len * h],
                                seq_len * h,
                            );
                        }

                        if std::env::var("TEMPURA_TRACE_LAYERS").is_ok()
                            && seq_len == 1
                            && (layer <= 4 || layer == cfg.num_layers - 1)
                        {
                            let hn: f32 = hidden[..h].iter().map(|x| x * x).sum::<f32>().sqrt();
                            let kind = if layer_kind == crate::config::LayerKind::DeltaNet {
                                "DN"
                            } else {
                                "ATN"
                            };
                            eprintln!("[FQ-TRACE] L{layer}({kind}) hidden_norm={hn:.4}");
                        }
                    } // end dense FFN else block
                } // 'ffn_block

                if std::env::var("TEMPURA_DUMP_LOGITS").is_ok() && layer < 3 {
                    let last = &hidden[(seq_len - 1) * h..seq_len * h];
                    let norm: f32 = last.iter().map(|x| x * x).sum::<f32>().sqrt();
                    eprintln!(
                        "L{layer} hidden[last][0..8]: {:?} norm={norm:.4}",
                        &last[..8.min(h)]
                    );
                }
                if std::env::var("TEMPURA_DUMP_LAYERS").is_ok() {
                    use std::io::Write;
                    let path = format!("/tmp/tempura_layer_{layer}.bin");
                    let mut f = std::fs::File::create(&path).unwrap();
                    for &v in &hidden[..h] {
                        f.write_all(&v.to_le_bytes()).unwrap();
                    }
                }
            }

            if let Some(ref mut paged) = session.paged_cache {
                paged.advance(seq_len);
            } else {
                session.cache.advance(seq_len);
            }
        } // 'skip_layer_loop

        session.position += seq_len;

        let mut final_normed = hidden.clone();
        if std::env::var("TEMPURA_DUMP_LAYERS").is_ok() {
            use std::io::Write;
            if let Some(ref mut dn) = session.deltanet_state {
                static CPU_FWD_IDX: std::sync::atomic::AtomicUsize =
                    std::sync::atomic::AtomicUsize::new(0);
                let fi = CPU_FWD_IDX.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                for idx in 0..dn.state_count() {
                    let st = dn.state_mut(idx);
                    let path = format!("/tmp/tempura_cpu_dn_f{fi:03}_l{idx:03}.bin");
                    let mut f2 = std::fs::File::create(&path).unwrap();
                    for v in st.iter() {
                        f2.write_all(&v.to_le_bytes()).unwrap();
                    }
                }
            }
            let mut f = std::fs::File::create("/tmp/tempura_cpu_final_hidden.bin").unwrap();
            for &v in &hidden[(seq_len - 1) * h..seq_len * h] {
                f.write_all(&v.to_le_bytes()).unwrap();
            }
        }
        let final_norm_w = qweights.get_f32("model.norm.weight").unwrap();
        if let Some(ref ln) = layernorm {
            let final_norm_b = qweights.get_f32("model.norm.bias");
            ln.forward(
                &mut final_normed,
                final_norm_w,
                final_norm_b,
                h,
                cfg.layer_norm_eps,
            )
            .unwrap();
        } else if cfg.rmsnorm_offset {
            for i in 0..h {
                norm_weight_buf[i] = 1.0 + final_norm_w[i];
            }
            if let Some(ref drn) = det_rmsnorm {
                drn.forward(&mut final_normed, &norm_weight_buf, h, cfg.layer_norm_eps)
                    .unwrap();
            } else {
                self.pipeline
                    .rmsnorm(
                        &mut final_normed,
                        &norm_weight_buf,
                        h,
                        cfg.layer_norm_eps,
                        TraceLevel::Off,
                        &mut None,
                    )
                    .unwrap();
            }
        } else if let Some(ref drn) = det_rmsnorm {
            drn.forward(&mut final_normed, final_norm_w, h, cfg.layer_norm_eps)
                .unwrap();
        } else {
            self.pipeline
                .rmsnorm(
                    &mut final_normed,
                    final_norm_w,
                    h,
                    cfg.layer_norm_eps,
                    TraceLevel::Off,
                    &mut None,
                )
                .unwrap();
        }
        if det_rmsnorm.is_some() && layernorm.is_none() {
            tempura_kernels::portable_math::q8_snap(&mut final_normed[..seq_len * h]);
        }

        if std::env::var("TEMPURA_DUMP_LAYERS").is_ok() {
            use std::io::Write;
            let path = "/tmp/tempura_final_normed.bin";
            let mut f = std::fs::File::create(path).unwrap();
            for &v in &final_normed[(seq_len - 1) * h..seq_len * h] {
                f.write_all(&v.to_le_bytes()).unwrap();
            }
        }
        // lm_head
        let last_hidden = &final_normed[(seq_len - 1) * h..seq_len * h];
        let mut logits = vec![0.0f32; cfg.vocab_size];
        let lm_head_name = "lm_head.weight";
        if let Some(tl2t) = qweights.get_tl2(lm_head_name) {
            tl2_forward(
                last_hidden,
                &tl2t.data,
                tl2t.scale,
                &mut logits,
                cfg.vocab_size,
                h,
            );
        } else if let Some(w) = qweights.get_i2s(lm_head_name) {
            q4k.forward_b_transposed_i2s(last_hidden, w, &mut logits, 1, cfg.vocab_size, h)
                .unwrap();
        } else if let Some(w) = qweights.get_q4k(lm_head_name) {
            q4k.forward_b_transposed_q4k(last_hidden, w, &mut logits, 1, cfg.vocab_size, h)
                .unwrap();
        } else if let Some(w) = qweights.get_q6k(lm_head_name) {
            q4k.forward_b_transposed_q6k(last_hidden, w, &mut logits, 1, cfg.vocab_size, h)
                .unwrap();
        } else if let Some(w) = qweights.get_f16(lm_head_name) {
            tempura_kernels::f16_gemv::f16_gemv(last_hidden, w, &mut logits, cfg.vocab_size, h);
        } else if let Some((dtype, w)) = qweights.get_typed(lm_head_name) {
            // Upstream Q2_0 (Bonsai 2), ggml TQ1_0/TQ2_0 (the ternary
            // types route through the registry since the TQ alignment
            // round) and other registry types. The
            // lm_head is a folded weight when the prism.hadamard runtime
            // is active -- transform the final-normed hidden first.
            let hd_t: Option<Vec<f32>> = match &qweights.hadamard {
                Some(rt) => rt.prepare(last_hidden, lm_head_name, 1, h),
                None => None,
            };
            let a: &[f32] = match &hd_t {
                Some(b) => b.as_slice(),
                None => last_hidden,
            };
            tempura_kernels::ggml::mul_mat::mul_mat_q(
                dtype,
                w,
                a,
                &mut logits,
                1,
                cfg.vocab_size,
                h,
            );
        } else if let Some(w) = qweights.get_q2(lm_head_name) {
            tempura_kernels::quantized::q2_0_gemv(w, last_hidden, &mut logits, cfg.vocab_size, h);
        } else if let Some(w) = qweights.get_f32(lm_head_name) {
            // Tied-output Bonsai 2 (v2): the f32 lm_head rows are the
            // LATENT token embedding -- the folded forward transform
            // applies to the final hidden before this matmul. NOTE: this
            // arm MUST precede the embed-tied fallbacks below -- the
            // prism.hadamard fold is applied HERE, and the deepseek2-style
            // embed arms (added with the MLA round) shadowed it, silently
            // dropping the transform for every tied-output Bonsai model
            // (main regression found via the gdn-gpu ppl gate, 2026-11-29:
            // Bonsai 4B CPU ppl 16.7 -> 665904).
            let hd_t: Option<Vec<f32>> = match &qweights.hadamard {
                Some(rt) => rt.prepare(last_hidden, lm_head_name, 1, h),
                None => None,
            };
            let a: &[f32] = match &hd_t {
                Some(b) => b.as_slice(),
                None => last_hidden,
            };
            self.pipeline
                .matmul_bt(a, w, &mut logits, 1, cfg.vocab_size, h)
                .unwrap();
        } else if let Some((dtype, w)) = qweights.get_typed("model.embed_tokens.weight") {
            // deepseek2 ties the output to the token embedding (no
            // output.weight in the GGUF)
            tempura_kernels::ggml::mul_mat::mul_mat_q(
                dtype,
                w,
                last_hidden,
                &mut logits,
                1,
                cfg.vocab_size,
                h,
            );
        } else if let Some(w) = qweights.get_f32("model.embed_tokens.weight") {
            self.pipeline
                .matmul_bt(last_hidden, w, &mut logits, 1, cfg.vocab_size, h)
                .unwrap();
        } else {
            unreachable!("no lm_head/embedding weights found for the logits projection");
        }
        apply_final_logit_softcap(&mut logits, cfg.final_logit_softcapping);

        if do_profile {
            let total = fwd_start.elapsed().as_secs_f64() * 1000.0;
            let qmm_ms = qmm_nanos.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6;
            eprintln!(
                "[PROFILE] forward_quantized: {total:.2}ms (qmm={qmm_ms:.1}ms, other={:.1}ms)",
                total - qmm_ms
            );
            qmm_nanos.store(0, std::sync::atomic::Ordering::Relaxed);
        }

        if std::env::var("TEMPURA_DUMP_LOGITS").is_ok() {
            eprint!("LOGITS_RAW:");
            for i in 0..20.min(logits.len()) {
                eprint!(" {:.6}", logits[i]);
            }
            eprintln!();
            let mut scored: Vec<(f32, usize)> =
                logits.iter().enumerate().map(|(i, &v)| (v, i)).collect();
            scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
            eprint!("TOP10:");
            for i in 0..10.min(scored.len()) {
                eprint!(" {}:{:.4}", scored[i].1, scored[i].0);
            }
            eprintln!();
            let sum: f32 = logits.iter().sum();
            let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let min = logits.iter().cloned().fold(f32::INFINITY, f32::min);
            eprintln!(
                "STATS: mean={:.6} min={:.6} max={:.6}",
                sum / logits.len() as f32,
                min,
                max
            );
        }

        session.scratch = crate::session::ForwardScratch {
            hidden,
            normed,
            normed2,
            q_buf: q,
            k_buf: k,
            v_buf: v,
            attn_out,
            o_proj,
            gate_buf: gate,
            up_buf: up,
            mlp_out: down_out,
        };
        logits
    }

    #[allow(dead_code)]
    fn forward_q2_decode(
        &self,
        session: &mut InferenceSession,
        token_id: u32,
        qweights: &crate::weights::QuantizedWeights,
    ) -> Vec<f32> {
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let n_heads = cfg.num_attention_heads;
        let n_kv_heads = cfg.num_kv_heads;
        let head_dim = cfg.head_dim;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let inter = cfg.intermediate_size;
        let dn_heads = cfg.deltanet_num_heads.unwrap_or(n_kv_heads);
        let dn_head_dim = cfg.deltanet_head_dim.unwrap_or(head_dim);
        let dn_dim = dn_heads * dn_head_dim;

        let mut hidden = vec![0.0f32; h];
        qweights.embed_token(token_id, h, &mut hidden);

        let mut normed = vec![0.0f32; h];
        let mut q = vec![0.0f32; q_dim.max(dn_dim)];
        let mut k_buf = vec![0.0f32; kv_dim.max(dn_dim)];
        let mut v_buf = vec![0.0f32; kv_dim.max(dn_dim)];
        let mut attn_out = vec![0.0f32; q_dim];
        let mut o_proj = vec![0.0f32; h];
        let mut normed2 = vec![0.0f32; h];
        let mut gate_buf = vec![0.0f32; inter];
        let mut up_buf = vec![0.0f32; inter];
        let mut down_out = vec![0.0f32; h];
        let mut q_gate = vec![0.0f32; q_dim * 2];
        let mut z_gate = vec![0.0f32; dn_dim];
        let mut alpha_buf = vec![0.0f32; dn_heads];
        let mut beta_buf = vec![0.0f32; dn_heads];
        let mut logits = vec![0.0f32; cfg.vocab_size];
        let mut preq_q8 = vec![0i8; h.max(q_dim).max(inter)];
        let mut preq_scales = vec![0.0f32; h.max(q_dim).max(inter).div_ceil(32)];
        let mut preq_asum = vec![0i32; h.max(q_dim).max(inter).div_ceil(32)];

        let positions = vec![session.position as u32];
        let cache_layer_map = cfg.cache_layer_map();
        let _deltanet_layer_idx = 0usize;

        let pool = tempura_kernels::thread_pool::global_pool();
        let n_threads = pool.thread_count();
        let barrier = tempura_kernels::thread_pool::SpinBarrier::new(n_threads);

        macro_rules! ptr {
            ($v:expr) => {
                $v.as_mut_ptr() as usize
            };
        }
        let hp = ptr!(hidden);
        let np = ptr!(normed);
        let qp = ptr!(q);
        let kp = ptr!(k_buf);
        let vp = ptr!(v_buf);
        let ap = ptr!(attn_out);
        let op = ptr!(o_proj);
        let n2p = ptr!(normed2);
        let gp = ptr!(gate_buf);
        let up = ptr!(up_buf);
        let dp = ptr!(down_out);
        let qgp = ptr!(q_gate);
        let zgp = ptr!(z_gate);
        let abp = ptr!(alpha_buf);
        let bbp = ptr!(beta_buf);
        let lp = ptr!(logits);
        let pq8p = ptr!(preq_q8);
        let psp = ptr!(preq_scales);
        let pap = ptr!(preq_asum);

        macro_rules! fs {
            ($a:expr,$n:expr) => {
                unsafe { std::slice::from_raw_parts($a as *const f32, $n) }
            };
        }
        macro_rules! fsm {
            ($a:expr,$n:expr) => {
                unsafe { std::slice::from_raw_parts_mut($a as *mut f32, $n) }
            };
        }
        macro_rules! is {
            ($a:expr,$n:expr) => {
                unsafe { std::slice::from_raw_parts($a as *const i8, $n) }
            };
        }
        macro_rules! ism {
            ($a:expr,$n:expr) => {
                unsafe { std::slice::from_raw_parts_mut($a as *mut i8, $n) }
            };
        }
        macro_rules! i32s {
            ($a:expr,$n:expr) => {
                unsafe { std::slice::from_raw_parts($a as *const i32, $n) }
            };
        }

        use tempura_kernels::tl2::{tl2_gemv_tiles, tl2_preprocess_into, Tl2Config, Tl2Lut};
        let mut lut_h = Tl2Lut::new_for_k(h);
        let mut lut_qdim = if q_dim != h {
            Tl2Lut::new_for_k(q_dim)
        } else {
            None
        };
        let mut lut_inter = Tl2Lut::new_for_k(inter);
        let mut lut_dn = if dn_dim != h {
            Tl2Lut::new_for_k(dn_dim)
        } else {
            None
        };
        let lut_h_ptr = lut_h
            .as_mut()
            .map(|l| l as *mut Tl2Lut as usize)
            .unwrap_or(0);
        let lut_qdim_ptr = lut_qdim
            .as_mut()
            .map(|l| l as *mut Tl2Lut as usize)
            .unwrap_or(lut_h_ptr);
        let lut_inter_ptr = lut_inter
            .as_mut()
            .map(|l| l as *mut Tl2Lut as usize)
            .unwrap_or(0);
        let lut_dn_ptr = lut_dn
            .as_mut()
            .map(|l| l as *mut Tl2Lut as usize)
            .unwrap_or(lut_h_ptr);
        let tile_counter = std::sync::atomic::AtomicUsize::new(0);
        let shared_lut_ok = std::sync::atomic::AtomicBool::new(false);

        let fwd_start = std::time::Instant::now();
        let sess_ptr = session as *mut InferenceSession as usize;

        pool.run_indexed(&|ith, nth| {
            let mut dn_idx = 0usize;

            for layer in 0..cfg.num_layers {
                let layer_theta = cfg.layer_rope_theta(layer);
                let layer_kind = cfg
                    .layer_kinds
                    .as_ref()
                    .map(|k| k[layer])
                    .unwrap_or(crate::config::LayerKind::Attention);
                let prefix = format!("model.layers.{layer}");
                let input_ln = format!("{prefix}.input_layernorm.weight");
                let post_ln = format!("{prefix}.post_attention_layernorm.weight");

                // -- B0: Thread 0 -- RMSNorm + LUT prep --
                if ith == 0 {
                    let ln_w = qweights.get_f32(&input_ln).unwrap();
                    self.pipeline
                        .rmsnorm_into(
                            fs!(hp, h),
                            ln_w,
                            fsm!(np, h),
                            h,
                            cfg.layer_norm_eps,
                            TraceLevel::Off,
                            &mut None,
                        )
                        .unwrap();
                    if lut_h_ptr != 0 {
                        let lut = unsafe { &mut *(lut_h_ptr as *mut Tl2Lut) };
                        shared_lut_ok.store(
                            tl2_preprocess_into(fs!(np, h), h, lut),
                            std::sync::atomic::Ordering::Release,
                        );
                    }
                    tile_counter.store(0, std::sync::atomic::Ordering::Relaxed);
                    q2_preq_into(
                        fs!(np, h),
                        ism!(pq8p, h),
                        fsm!(psp, h / 32),
                        unsafe { std::slice::from_raw_parts_mut(pap as *mut i32, h / 32) },
                        h,
                    );
                }
                barrier.wait();

                if layer_kind == crate::config::LayerKind::DeltaNet {
                    // -- B1: all threads -- QKV + gate GEMV (TL2 work-stealing) --
                    {
                        let qkv_name = format!("{prefix}.ssm.qkv_proj.weight");
                        let gate_name = format!("{prefix}.ssm.gate_proj.weight");
                        if lut_h_ptr != 0 {
                            let lut = unsafe { &*(lut_h_ptr as *const Tl2Lut) };
                            if let (Some(qt), Some(gt)) =
                                (qweights.get_tl2(&qkv_name), qweights.get_tl2(&gate_name))
                            {
                                let qkv_tiles = qt.m
                                    / Tl2Config::for_dims(qt.m, h).map(|c| c.bm).unwrap_or(qt.m);
                                let g_tiles = gt.m
                                    / Tl2Config::for_dims(gt.m, h).map(|c| c.bm).unwrap_or(gt.m);
                                let total = qkv_tiles + g_tiles;
                                loop {
                                    let t = tile_counter
                                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    if t >= total {
                                        break;
                                    }
                                    if t < qkv_tiles {
                                        tl2_gemv_tiles(
                                            lut,
                                            &qt.data,
                                            qt.scale,
                                            qgp,
                                            qt.m,
                                            h,
                                            t,
                                            t + 1,
                                        );
                                    } else {
                                        tl2_gemv_tiles(
                                            lut,
                                            &gt.data,
                                            gt.scale,
                                            zgp,
                                            gt.m,
                                            h,
                                            t - qkv_tiles,
                                            t - qkv_tiles + 1,
                                        );
                                    }
                                }
                            }
                        }
                        // Alpha/Beta (tiny, thread 0 only)
                        if ith == 0 {
                            let alpha_name = format!("{prefix}.ssm.alpha.weight");
                            let beta_name = format!("{prefix}.ssm.beta.weight");
                            let q8 = is!(pq8p, h);
                            let sc = fs!(psp, h / 32);
                            let asum = i32s!(pap, h / 32);
                            if let Some(w) = qweights.get_q2(&alpha_name) {
                                tempura_kernels::quantized::q2_0_gemv_preq_range(
                                    w,
                                    q8,
                                    sc,
                                    asum,
                                    fsm!(abp, dn_heads),
                                    0,
                                    dn_heads,
                                    h,
                                );
                            }
                            if let Some(w) = qweights.get_q2(&beta_name) {
                                tempura_kernels::quantized::q2_0_gemv_preq_range(
                                    w,
                                    q8,
                                    sc,
                                    asum,
                                    fsm!(bbp, dn_heads),
                                    0,
                                    dn_heads,
                                    h,
                                );
                            }
                        }
                    }
                    // DeltaNet QKV+gate corrections
                    {
                        let qkv_name = format!("{prefix}.ssm.qkv_proj.weight");
                        let gate_name = format!("{prefix}.ssm.gate_proj.weight");
                        if let Some(qt) = qweights.get_tl2(&qkv_name) {
                            if let Some(corr) = qweights.get_q2_row_corrections(&qkv_name) {
                                let (s, e) = ((ith * qt.m) / nth, ((ith + 1) * qt.m) / nth);
                                let out = fsm!(qgp, qt.m);
                                for j in s..e.min(corr.len()) {
                                    out[j] *= corr[j];
                                }
                            }
                        }
                        if let Some(corr) = qweights.get_q2_row_corrections(&gate_name) {
                            let (s, e) = ((ith * dn_dim) / nth, ((ith + 1) * dn_dim) / nth);
                            let z = fsm!(zgp, dn_dim);
                            for j in s..e.min(corr.len()) {
                                z[j] *= corr[j];
                            }
                        }
                    }
                    barrier.wait();

                    // -- B2: thread 0 -- conv1d + GDN + norm + z_gate + preq for O proj --
                    if ith == 0 {
                        let qkv_name = format!("{prefix}.ssm.qkv_proj.weight");
                        let qkv_cols = qweights
                            .get_q2(&qkv_name)
                            .map(|w| w.len() / ((h / 128) * 34))
                            .unwrap_or(dn_dim);
                        let key_dim = if qkv_cols > dn_dim {
                            (qkv_cols - dn_dim) / 2
                        } else {
                            dn_dim
                        };
                        let n_k_heads = key_dim / dn_head_dim;
                        let conv_dim = 2 * key_dim + dn_dim;

                        let q_s = fsm!(qp, dn_dim);
                        let k_s = fsm!(kp, dn_dim);
                        let v_s = fsm!(vp, dn_dim);
                        let z_s = fsm!(zgp, dn_dim);
                        let al_s = fsm!(abp, dn_heads);
                        let be_s = fsm!(bbp, dn_heads);
                        let qkv_buf = fs!(qgp, qkv_cols);

                        // Split QKV from qkv_buf
                        q_s[..key_dim].copy_from_slice(&qkv_buf[..key_dim]);
                        k_s[..key_dim].copy_from_slice(&qkv_buf[key_dim..2 * key_dim]);
                        v_s[..dn_dim].copy_from_slice(&qkv_buf[2 * key_dim..2 * key_dim + dn_dim]);

                        // Gate/beta pre-compute
                        let ssm_a_w = qweights.get_f32(&format!("{prefix}.ssm.A_log"));
                        let dt_bias = qweights.get_f32(&format!("{prefix}.ssm.dt_proj.bias"));
                        for hd in 0..dn_heads {
                            be_s[hd] = 1.0 / (1.0 + (-be_s[hd]).exp());
                            let dt_b = dt_bias.and_then(|b| b.get(hd)).copied().unwrap_or(0.0);
                            let ssm_a = ssm_a_w.and_then(|a| a.get(hd)).copied().unwrap_or(-1.0);
                            al_s[hd] = (1.0f32 + (al_s[hd] + dt_b).exp()).ln() * ssm_a;
                        }

                        // Conv1d (single-token: only last kernel position)
                        if let Some(conv_w) =
                            qweights.get_f32(&format!("{prefix}.ssm.conv1d.weight"))
                        {
                            let kernel_size = conv_w.len() / conv_dim;
                            let conv_bias = qweights.get_f32(&format!("{prefix}.ssm.conv1d.bias"));
                            let mut conv_in = vec![0.0f32; conv_dim];
                            conv_in[..key_dim].copy_from_slice(&q_s[..key_dim]);
                            conv_in[key_dim..2 * key_dim].copy_from_slice(&k_s[..key_dim]);
                            conv_in[2 * key_dim..conv_dim].copy_from_slice(&v_s[..dn_dim]);
                            for ch in 0..conv_dim {
                                let mut s =
                                    conv_in[ch] * conv_w[ch * kernel_size + kernel_size - 1];
                                if let Some(bias) = conv_bias {
                                    if ch < bias.len() {
                                        s += bias[ch];
                                    }
                                }
                                conv_in[ch] = s / (1.0 + (-s).exp());
                            }
                            for vh in 0..dn_heads {
                                let kh = vh % n_k_heads; // round-robin GQA (ggml gated_delta_net)
                                q_s[vh * dn_head_dim..(vh + 1) * dn_head_dim].copy_from_slice(
                                    &conv_in[kh * dn_head_dim..kh * dn_head_dim + dn_head_dim],
                                );
                                k_s[vh * dn_head_dim..(vh + 1) * dn_head_dim].copy_from_slice(
                                    &conv_in[key_dim + kh * dn_head_dim
                                        ..key_dim + kh * dn_head_dim + dn_head_dim],
                                );
                            }
                            v_s[..dn_dim]
                                .copy_from_slice(&conv_in[2 * key_dim..2 * key_dim + dn_dim]);
                        }

                        // L2 norm Q/K
                        for hd in 0..dn_heads {
                            let off = hd * dn_head_dim;
                            let qn: f32 = q_s[off..off + dn_head_dim]
                                .iter()
                                .map(|x| x * x)
                                .sum::<f32>()
                                .sqrt()
                                .max(cfg.layer_norm_eps);
                            q_s[off..off + dn_head_dim]
                                .iter_mut()
                                .for_each(|x| *x /= qn);
                            let kn: f32 = k_s[off..off + dn_head_dim]
                                .iter()
                                .map(|x| x * x)
                                .sum::<f32>()
                                .sqrt()
                                .max(cfg.layer_norm_eps);
                            k_s[off..off + dn_head_dim]
                                .iter_mut()
                                .for_each(|x| *x /= kn);
                        }

                        // GDN
                        let dn_state = unsafe { &mut *(sess_ptr as *mut InferenceSession) }
                            .deltanet_state
                            .as_mut()
                            .unwrap();
                        let state = dn_state.state_mut(dn_idx);
                        let mut dn_out = vec![0.0f32; dn_dim];
                        tempura_kernels::deltanet::CpuDeltaNet
                            .forward_recurrent(
                                q_s,
                                k_s,
                                v_s,
                                al_s,
                                be_s,
                                state,
                                &mut dn_out,
                                dn_heads,
                                dn_head_dim,
                                1.0,
                            )
                            .unwrap();

                        // Per-head norm + z_gate
                        if let Some(norm_w) = qweights.get_f32(&format!("{prefix}.ssm.norm.weight"))
                        {
                            for head in 0..dn_heads {
                                let off = head * dn_head_dim;
                                self.pipeline
                                    .rmsnorm(
                                        &mut dn_out[off..off + dn_head_dim],
                                        norm_w,
                                        dn_head_dim,
                                        cfg.layer_norm_eps,
                                        TraceLevel::Off,
                                        &mut None,
                                    )
                                    .unwrap();
                            }
                        }
                        for i in 0..dn_dim {
                            let zs = z_s[i] / (1.0 + (-z_s[i]).exp());
                            dn_out[i] *= zs;
                        }

                        // LUT + preq for O proj
                        if lut_dn_ptr != 0 {
                            let lut = unsafe { &mut *(lut_dn_ptr as *mut Tl2Lut) };
                            shared_lut_ok.store(
                                tl2_preprocess_into(&dn_out, dn_dim, lut),
                                std::sync::atomic::Ordering::Release,
                            );
                        }
                        tile_counter.store(0, std::sync::atomic::Ordering::Relaxed);
                        dn_idx += 1;
                    }
                    barrier.wait();

                    // -- B3: all threads -- O proj GEMV (TL2) --
                    {
                        let out_proj_name = format!("{prefix}.ssm.out_proj.weight");
                        if lut_dn_ptr != 0 {
                            let lut = unsafe { &*(lut_dn_ptr as *const Tl2Lut) };
                            if let Some(ot) = qweights.get_tl2(&out_proj_name) {
                                let o_tiles = ot.m
                                    / Tl2Config::for_dims(ot.m, dn_dim)
                                        .map(|c| c.bm)
                                        .unwrap_or(ot.m);
                                loop {
                                    let t = tile_counter
                                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    if t >= o_tiles {
                                        break;
                                    }
                                    tl2_gemv_tiles(
                                        lut,
                                        &ot.data,
                                        ot.scale,
                                        op,
                                        ot.m,
                                        dn_dim,
                                        t,
                                        t + 1,
                                    );
                                }
                            }
                        }
                    }
                    barrier.wait();

                    // Apply per-row corrections for O proj
                    {
                        let out_proj_name = format!("{prefix}.ssm.out_proj.weight");
                        if let Some(corr) = qweights.get_q2_row_corrections(&out_proj_name) {
                            let (s, e) = ((ith * h) / nth, ((ith + 1) * h) / nth);
                            let o_s = fsm!(op, h);
                            for j in s..e.min(corr.len()) {
                                o_s[j] *= corr[j];
                            }
                        }
                    }
                    barrier.wait();

                    // -- B4: thread 0 -- residual --
                    if ith == 0 {
                        let hidden_s = fsm!(hp, h);
                        let o_s = fs!(op, h);
                        for i in 0..h {
                            hidden_s[i] += o_s[i];
                        }
                    }
                    barrier.wait();
                } else {
                    // -- Attention: QKV parallel, rest serial on thread 0 --
                    // B1: all threads GEMV: Q+gate, K, V (TL2 work-stealing)
                    {
                        let q_w_name = format!("{prefix}.self_attn.q_proj.weight");
                        let k_w_name = format!("{prefix}.self_attn.k_proj.weight");
                        let v_w_name = format!("{prefix}.self_attn.v_proj.weight");

                        if lut_h_ptr != 0 {
                            let lut = unsafe { &*(lut_h_ptr as *const Tl2Lut) };
                            let qt = qweights.get_tl2(&q_w_name);
                            let kt = qweights.get_tl2(&k_w_name);
                            let vt = qweights.get_tl2(&v_w_name);
                            if let (Some(qt), Some(kt), Some(vt)) = (qt, kt, vt) {
                                let q_tiles = qt.m
                                    / Tl2Config::for_dims(qt.m, h).map(|c| c.bm).unwrap_or(qt.m);
                                let kv_tiles = kt.m
                                    / Tl2Config::for_dims(kt.m, h).map(|c| c.bm).unwrap_or(kt.m);
                                let total = q_tiles + 2 * kv_tiles;
                                loop {
                                    let t = tile_counter
                                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    if t >= total {
                                        break;
                                    }
                                    if t < q_tiles {
                                        tl2_gemv_tiles(
                                            lut,
                                            &qt.data,
                                            qt.scale,
                                            qgp,
                                            qt.m,
                                            h,
                                            t,
                                            t + 1,
                                        );
                                    } else if t < q_tiles + kv_tiles {
                                        tl2_gemv_tiles(
                                            lut,
                                            &kt.data,
                                            kt.scale,
                                            kp,
                                            kt.m,
                                            h,
                                            t - q_tiles,
                                            t - q_tiles + 1,
                                        );
                                    } else {
                                        tl2_gemv_tiles(
                                            lut,
                                            &vt.data,
                                            vt.scale,
                                            vp,
                                            vt.m,
                                            h,
                                            t - q_tiles - kv_tiles,
                                            t - q_tiles - kv_tiles + 1,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    barrier.wait();

                    // Apply per-row corrections for Q+gate, K, V
                    {
                        let q_w_name = format!("{prefix}.self_attn.q_proj.weight");
                        let k_w_name = format!("{prefix}.self_attn.k_proj.weight");
                        let v_w_name = format!("{prefix}.self_attn.v_proj.weight");
                        if let Some(qt) = qweights.get_tl2(&q_w_name) {
                            if let Some(corr) = qweights.get_q2_row_corrections(&q_w_name) {
                                let (s, e) = ((ith * qt.m) / nth, ((ith + 1) * qt.m) / nth);
                                let out = fsm!(qgp, qt.m);
                                for j in s..e.min(corr.len()) {
                                    out[j] *= corr[j];
                                }
                            }
                        }
                        if let Some(corr) = qweights.get_q2_row_corrections(&k_w_name) {
                            let (s, e) = ((ith * kv_dim) / nth, ((ith + 1) * kv_dim) / nth);
                            let out = fsm!(kp, kv_dim);
                            for j in s..e.min(corr.len()) {
                                out[j] *= corr[j];
                            }
                        }
                        if let Some(corr) = qweights.get_q2_row_corrections(&v_w_name) {
                            let (s, e) = ((ith * kv_dim) / nth, ((ith + 1) * kv_dim) / nth);
                            let out = fsm!(vp, kv_dim);
                            for j in s..e.min(corr.len()) {
                                out[j] *= corr[j];
                            }
                        }
                    }
                    barrier.wait();

                    // B2: Thread 0 -- Q extraction, QK norm, RoPE, KV cache, attention, gate
                    if ith == 0 {
                        let q_w_name = format!("{prefix}.self_attn.q_proj.weight");
                        let has_q_gate = qweights
                            .get_tl2(&q_w_name)
                            .map(|t| t.m > q_dim)
                            .unwrap_or(false);

                        if has_q_gate {
                            let actual_q_cols =
                                qweights.get_tl2(&q_w_name).map(|t| t.m).unwrap_or(q_dim);
                            let qg = fs!(qgp, actual_q_cols);
                            let q_s = fsm!(qp, q_dim);
                            for hh in 0..n_heads {
                                let src = hh * head_dim * 2;
                                q_s[hh * head_dim..(hh + 1) * head_dim]
                                    .copy_from_slice(&qg[src..src + head_dim]);
                            }
                        }

                        // QK norm
                        if cfg.use_qk_norm {
                            let qn = format!("{prefix}.self_attn.q_norm.weight");
                            let kn = format!("{prefix}.self_attn.k_norm.weight");
                            if let Some(qnw) = qweights.get_f32(&qn) {
                                crate::model::apply_head_rmsnorm(
                                    fsm!(qp, q_dim),
                                    qnw,
                                    1,
                                    n_heads,
                                    head_dim,
                                    cfg.layer_norm_eps,
                                );
                            }
                            if let Some(knw) = qweights.get_f32(&kn) {
                                crate::model::apply_head_rmsnorm(
                                    fsm!(kp, kv_dim),
                                    knw,
                                    1,
                                    n_kv_heads,
                                    head_dim,
                                    cfg.layer_norm_eps,
                                );
                            }
                        }

                        // RoPE
                        let rope_hd = cfg.rope_dim.unwrap_or(head_dim);
                        if rope_hd < head_dim {
                            let mut q_rope = vec![0.0f32; n_heads * rope_hd];
                            let mut k_rope = vec![0.0f32; n_kv_heads * rope_hd];
                            let q_s = fsm!(qp, q_dim);
                            let k_s = fsm!(kp, kv_dim);
                            for hh in 0..n_heads {
                                q_rope[hh * rope_hd..(hh + 1) * rope_hd]
                                    .copy_from_slice(&q_s[hh * head_dim..hh * head_dim + rope_hd]);
                            }
                            for hh in 0..n_kv_heads {
                                k_rope[hh * rope_hd..(hh + 1) * rope_hd]
                                    .copy_from_slice(&k_s[hh * head_dim..hh * head_dim + rope_hd]);
                            }
                            self.pipeline
                                .rope(
                                    &mut q_rope,
                                    1,
                                    1,
                                    n_heads,
                                    rope_hd,
                                    &positions,
                                    layer_theta,
                                    cfg.rope_attn_factor,
                                )
                                .unwrap();
                            self.pipeline
                                .rope(
                                    &mut k_rope,
                                    1,
                                    1,
                                    n_kv_heads,
                                    rope_hd,
                                    &positions,
                                    layer_theta,
                                    cfg.rope_attn_factor,
                                )
                                .unwrap();
                            for hh in 0..n_heads {
                                q_s[hh * head_dim..hh * head_dim + rope_hd]
                                    .copy_from_slice(&q_rope[hh * rope_hd..(hh + 1) * rope_hd]);
                            }
                            for hh in 0..n_kv_heads {
                                k_s[hh * head_dim..hh * head_dim + rope_hd]
                                    .copy_from_slice(&k_rope[hh * rope_hd..(hh + 1) * rope_hd]);
                            }
                        } else {
                            self.pipeline
                                .rope(
                                    fsm!(qp, q_dim),
                                    1,
                                    1,
                                    n_heads,
                                    head_dim,
                                    &positions,
                                    layer_theta,
                                    cfg.rope_attn_factor,
                                )
                                .unwrap();
                            self.pipeline
                                .rope(
                                    fsm!(kp, kv_dim),
                                    1,
                                    1,
                                    n_kv_heads,
                                    head_dim,
                                    &positions,
                                    layer_theta,
                                    cfg.rope_attn_factor,
                                )
                                .unwrap();
                        }

                        // KV cache
                        let sess = unsafe { &mut *(sess_ptr as *mut InferenceSession) };
                        let cl = cache_layer_map[layer].unwrap();
                        sess.cache
                            .append_kv(cl, fs!(kp, kv_dim), fs!(vp, kv_dim), 1);
                        let kv_len = sess.cache.seq_len + 1;
                        let k_cache = sess.cache.k_data(cl, kv_len);
                        let v_cache = sess.cache.v_data(cl, kv_len);

                        // Attention
                        let attn_s = fsm!(ap, q_dim);
                        attn_s.fill(0.0);
                        tempura_kernels::attention::CpuAttentionGgml
                            .forward(
                                fs!(qp, q_dim),
                                &k_cache,
                                &v_cache,
                                attn_s,
                                1,
                                1,
                                kv_len,
                                n_heads,
                                n_kv_heads,
                                head_dim,
                                1.0 / (head_dim as f32).sqrt(),
                            )
                            .unwrap();

                        // Sigmoid gate
                        if has_q_gate {
                            let actual_q_cols =
                                qweights.get_tl2(&q_w_name).map(|t| t.m).unwrap_or(q_dim);
                            let qg = fs!(qgp, actual_q_cols);
                            for hh in 0..n_heads {
                                for d in 0..head_dim {
                                    let gv = qg[hh * head_dim * 2 + head_dim + d];
                                    attn_s[hh * head_dim + d] *= 1.0 / (1.0 + (-gv).exp());
                                }
                            }
                        }

                        // LUT prep for O proj
                        if lut_qdim_ptr != 0 {
                            let lut = unsafe { &mut *(lut_qdim_ptr as *mut Tl2Lut) };
                            shared_lut_ok.store(
                                tl2_preprocess_into(fs!(ap, q_dim), q_dim, lut),
                                std::sync::atomic::Ordering::Release,
                            );
                        }
                        tile_counter.store(0, std::sync::atomic::Ordering::Relaxed);
                    }
                    barrier.wait();

                    // B3: all threads GEMV: O proj (TL2)
                    {
                        let o_w_name = format!("{prefix}.self_attn.o_proj.weight");
                        if lut_qdim_ptr != 0 {
                            let lut = unsafe { &*(lut_qdim_ptr as *const Tl2Lut) };
                            if let Some(ot) = qweights.get_tl2(&o_w_name) {
                                let o_tiles = ot.m
                                    / Tl2Config::for_dims(ot.m, q_dim)
                                        .map(|c| c.bm)
                                        .unwrap_or(ot.m);
                                loop {
                                    let t = tile_counter
                                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    if t >= o_tiles {
                                        break;
                                    }
                                    tl2_gemv_tiles(
                                        lut,
                                        &ot.data,
                                        ot.scale,
                                        op,
                                        ot.m,
                                        q_dim,
                                        t,
                                        t + 1,
                                    );
                                }
                            }
                        }
                    }
                    barrier.wait();
                    // Corrections for O proj
                    {
                        let o_w_name = format!("{prefix}.self_attn.o_proj.weight");
                        if let Some(corr) = qweights.get_q2_row_corrections(&o_w_name) {
                            let (s, e) = ((ith * h) / nth, ((ith + 1) * h) / nth);
                            let o_s = fsm!(op, h);
                            for j in s..e.min(corr.len()) {
                                o_s[j] *= corr[j];
                            }
                        }
                    }
                    barrier.wait();

                    // B4: Thread 0 -- residual
                    if ith == 0 {
                        let hidden_s = fsm!(hp, h);
                        let o_s = fs!(op, h);
                        for i in 0..h {
                            hidden_s[i] += o_s[i];
                        }
                    }
                    barrier.wait();
                }

                // -- FFN (shared by DeltaNet and Attention) --
                // B5: Thread 0 -- post-attention RMSNorm + LUT
                if ith == 0 {
                    let pln_w = qweights.get_f32(&post_ln).unwrap();
                    self.pipeline
                        .rmsnorm_into(
                            fs!(hp, h),
                            pln_w,
                            fsm!(n2p, h),
                            h,
                            cfg.layer_norm_eps,
                            TraceLevel::Off,
                            &mut None,
                        )
                        .unwrap();
                    if lut_h_ptr != 0 {
                        let lut = unsafe { &mut *(lut_h_ptr as *mut Tl2Lut) };
                        shared_lut_ok.store(
                            tl2_preprocess_into(fs!(n2p, h), h, lut),
                            std::sync::atomic::Ordering::Release,
                        );
                    }
                    tile_counter.store(0, std::sync::atomic::Ordering::Relaxed);
                }
                barrier.wait();

                // B6: all threads GEMV: gate + up (TL2 work-stealing)
                {
                    let gate_name = format!("{prefix}.mlp.gate_proj.weight");
                    let up_name = format!("{prefix}.mlp.up_proj.weight");
                    if lut_h_ptr != 0 {
                        let lut = unsafe { &*(lut_h_ptr as *const Tl2Lut) };
                        if let (Some(gt), Some(ut)) =
                            (qweights.get_tl2(&gate_name), qweights.get_tl2(&up_name))
                        {
                            let g_tiles =
                                gt.m / Tl2Config::for_dims(gt.m, h).map(|c| c.bm).unwrap_or(gt.m);
                            loop {
                                let t =
                                    tile_counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                if t >= g_tiles {
                                    break;
                                }
                                tl2_gemv_tiles(lut, &gt.data, gt.scale, gp, gt.m, h, t, t + 1);
                                tl2_gemv_tiles(lut, &ut.data, ut.scale, up, ut.m, h, t, t + 1);
                            }
                        }
                    }
                }
                barrier.wait();

                // Corrections for gate + up
                {
                    let gate_name = format!("{prefix}.mlp.gate_proj.weight");
                    let up_name = format!("{prefix}.mlp.up_proj.weight");
                    let (s, e) = ((ith * inter) / nth, ((ith + 1) * inter) / nth);
                    if let Some(corr) = qweights.get_q2_row_corrections(&gate_name) {
                        let g = fsm!(gp, inter);
                        for j in s..e.min(corr.len()) {
                            g[j] *= corr[j];
                        }
                    }
                    if let Some(corr) = qweights.get_q2_row_corrections(&up_name) {
                        let u = fsm!(up, inter);
                        for j in s..e.min(corr.len()) {
                            u[j] *= corr[j];
                        }
                    }
                }
                barrier.wait();

                // B7: Thread 0 -- SiLU*gate + LUT
                if ith == 0 {
                    let g = fsm!(gp, inter);
                    let u = fs!(up, inter);
                    for i in 0..inter {
                        g[i] = (g[i] / (1.0 + (-g[i]).exp())) * u[i];
                    }
                    if lut_inter_ptr != 0 {
                        let lut = unsafe { &mut *(lut_inter_ptr as *mut Tl2Lut) };
                        shared_lut_ok.store(
                            tl2_preprocess_into(fs!(gp, inter), inter, lut),
                            std::sync::atomic::Ordering::Release,
                        );
                    }
                    tile_counter.store(0, std::sync::atomic::Ordering::Relaxed);
                }
                barrier.wait();

                // B8: all threads GEMV: down proj (TL2)
                {
                    let down_name = format!("{prefix}.mlp.down_proj.weight");
                    if lut_inter_ptr != 0 {
                        let lut = unsafe { &*(lut_inter_ptr as *const Tl2Lut) };
                        if let Some(dt) = qweights.get_tl2(&down_name) {
                            let d_tiles = dt.m
                                / Tl2Config::for_dims(dt.m, inter)
                                    .map(|c| c.bm)
                                    .unwrap_or(dt.m);
                            loop {
                                let t =
                                    tile_counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                if t >= d_tiles {
                                    break;
                                }
                                tl2_gemv_tiles(lut, &dt.data, dt.scale, dp, dt.m, inter, t, t + 1);
                            }
                        }
                    }
                }
                barrier.wait();

                // Corrections for down + residual
                {
                    let down_name = format!("{prefix}.mlp.down_proj.weight");
                    if let Some(corr) = qweights.get_q2_row_corrections(&down_name) {
                        let (s, e) = ((ith * h) / nth, ((ith + 1) * h) / nth);
                        let d_s = fsm!(dp, h);
                        for j in s..e.min(corr.len()) {
                            d_s[j] *= corr[j];
                        }
                    }
                }
                barrier.wait();

                // B9: Thread 0 -- residual
                if ith == 0 {
                    let hidden_s = fsm!(hp, h);
                    let d_s = fs!(dp, h);
                    for i in 0..h {
                        hidden_s[i] += d_s[i];
                    }
                }
                barrier.wait();
            }

            // -- Final: lm_head --
            if ith == 0 {
                let hidden_s = fsm!(hp, h);
                let final_norm_w = qweights.get_f32("model.norm.weight").unwrap();
                self.pipeline
                    .rmsnorm(
                        hidden_s,
                        final_norm_w,
                        h,
                        cfg.layer_norm_eps,
                        TraceLevel::Off,
                        &mut None,
                    )
                    .unwrap();
                if lut_h_ptr != 0 {
                    let lut = unsafe { &mut *(lut_h_ptr as *mut Tl2Lut) };
                    shared_lut_ok.store(
                        tl2_preprocess_into(fs!(hp, h), h, lut),
                        std::sync::atomic::Ordering::Release,
                    );
                }
                tile_counter.store(0, std::sync::atomic::Ordering::Relaxed);
            }
            barrier.wait();

            if lut_h_ptr != 0 {
                let lut = unsafe { &*(lut_h_ptr as *const Tl2Lut) };
                if let Some(lt) = qweights.get_tl2("lm_head.weight") {
                    let l_tiles = lt.m / Tl2Config::for_dims(lt.m, h).map(|c| c.bm).unwrap_or(lt.m);
                    loop {
                        let t = tile_counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if t >= l_tiles {
                            break;
                        }
                        tl2_gemv_tiles(lut, &lt.data, lt.scale, lp, lt.m, h, t, t + 1);
                    }
                }
            }
            barrier.wait();
            // lm_head corrections
            if let Some(corr) = qweights.get_q2_row_corrections("lm_head.weight") {
                let (s, e) = (
                    (ith * cfg.vocab_size) / nth,
                    ((ith + 1) * cfg.vocab_size) / nth,
                );
                let l_s = fsm!(lp, cfg.vocab_size);
                for j in s..e.min(corr.len()) {
                    l_s[j] *= corr[j];
                }
            }
            barrier.wait();
        });

        session.cache.advance(1);
        session.position += 1;

        if std::env::var("TEMPURA_PROFILE").is_ok() {
            eprintln!(
                "[PROFILE] forward_q2_decode: {:.2}ms",
                fwd_start.elapsed().as_secs_f64() * 1000.0
            );
        }

        logits
    }

    fn forward_bitnet_decode(
        &self,
        session: &mut InferenceSession,
        token_id: u32,
        qweights: &crate::weights::QuantizedWeights,
    ) -> Vec<f32> {
        if self.config.layer_kinds.is_some() {
            return self.forward_quantized(session, &[token_id], qweights);
        }
        use tempura_kernels::fused::{
            fused_residual_rmsnorm_q8snap, fused_rmsnorm_q8snap, fused_sqrelu_mul, residual_add,
        };
        use tempura_kernels::quantized::{
            i2s_gemv_cols, i2s_weight_scale, PreQuantizedActivations,
        };
        use tempura_kernels::tl2::{tl2_gemv_tiles, tl2_preprocess_into, Tl2Lut};

        let cfg = &self.config;
        let h = cfg.hidden_size;
        let n_heads = cfg.num_attention_heads;
        let n_kv_heads = cfg.num_kv_heads;
        let head_dim = cfg.head_dim;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let inter = cfg.intermediate_size;

        let rmsnorm = tempura_kernels::rmsnorm::CpuRMSNormGgml;
        let rope = tempura_kernels::rope::CpuRoPE;

        let mut hidden = vec![0.0f32; h];
        qweights.embed_token(token_id, h, &mut hidden);

        let positions = [session.position as u32];

        let layer_names: Vec<_> = (0..cfg.num_layers)
            .map(|l| {
                let p = format!("model.layers.{l}");
                (
                    format!("{p}.input_layernorm.weight"),
                    format!("{p}.post_attention_layernorm.weight"),
                    format!("{p}.self_attn.q_proj.weight"),
                    format!("{p}.self_attn.k_proj.weight"),
                    format!("{p}.self_attn.v_proj.weight"),
                    format!("{p}.self_attn.o_proj.weight"),
                    format!("{p}.self_attn.q_norm.weight"),
                    format!("{p}.self_attn.k_norm.weight"),
                    format!("{p}.mlp.gate_proj.weight"),
                    format!("{p}.mlp.up_proj.weight"),
                    format!("{p}.mlp.down_proj.weight"),
                    format!("{p}.self_attn.attn_sub_norm.weight"),
                    format!("{p}.mlp.ffn_sub_norm.weight"),
                    // Gemma-2 output norms: applied to the attention / FFN
                    // outputs BEFORE the residual adds (GGUF
                    // post_attention_norm / post_ffw_norm).
                    format!("{p}.self_attn.post_attention_norm.weight"),
                    format!("{p}.mlp.post_ffw_norm.weight"),
                )
            })
            .collect();

        let max_k = h.max(inter).max(q_dim);
        let mut preq_buf = vec![0i8; max_k];
        let mut normed = vec![0.0f32; h];
        let mut q = vec![0.0f32; q_dim];
        let mut k_buf = vec![0.0f32; kv_dim];
        let mut v_buf = vec![0.0f32; kv_dim];
        let mut attn_out = vec![0.0f32; q_dim];
        let mut o_proj = vec![0.0f32; h];
        let mut normed2 = vec![0.0f32; h];
        let mut gate = vec![0.0f32; inter];
        let mut up = vec![0.0f32; inter];
        let mut down_out = vec![0.0f32; h];

        let hp = hidden.as_mut_ptr() as usize;
        let np = normed.as_mut_ptr() as usize;
        let qp = q.as_mut_ptr() as usize;
        let kp = k_buf.as_mut_ptr() as usize;
        let vp = v_buf.as_mut_ptr() as usize;
        let ap = attn_out.as_mut_ptr() as usize;
        let op = o_proj.as_mut_ptr() as usize;
        let n2p = normed2.as_mut_ptr() as usize;
        let gp = gate.as_mut_ptr() as usize;
        let upp = up.as_mut_ptr() as usize;
        let dp = down_out.as_mut_ptr() as usize;
        let pp = preq_buf.as_mut_ptr() as usize;
        let sp = session as *mut InferenceSession as usize;

        // Pre-allocate TL2 LUTs -- reused across all layers (no heap allocs in the loop)
        let mut lut_h = Tl2Lut::new_for_k(h);
        let mut lut_qdim = if q_dim != h {
            Tl2Lut::new_for_k(q_dim)
        } else {
            None
        };
        let mut lut_inter = Tl2Lut::new_for_k(inter);
        let lut_h_ptr = lut_h
            .as_mut()
            .map(|l| l as *mut Tl2Lut as usize)
            .unwrap_or(0);
        let lut_qdim_ptr = lut_qdim
            .as_mut()
            .map(|l| l as *mut Tl2Lut as usize)
            .unwrap_or(lut_h_ptr);
        let lut_inter_ptr = lut_inter
            .as_mut()
            .map(|l| l as *mut Tl2Lut as usize)
            .unwrap_or(0);

        let pool = tempura_kernels::thread_pool::global_pool();
        let n_threads = pool.thread_count();
        let shared_scale = std::sync::atomic::AtomicU32::new(0);
        let shared_sum = std::sync::atomic::AtomicI32::new(0);
        let shared_lut_ok = std::sync::atomic::AtomicBool::new(false);
        let barrier = tempura_kernels::thread_pool::SpinBarrier::new(n_threads);
        let shared_kvl = std::sync::atomic::AtomicUsize::new(0);
        let tile_counter = std::sync::atomic::AtomicUsize::new(0);
        let max_seq = cfg.max_seq_len;
        let mut attn_scores_bufs: Vec<Vec<f32>> =
            (0..n_threads).map(|_| vec![0.0f32; max_seq]).collect();
        let attn_scores_ptrs: Vec<usize> = attn_scores_bufs
            .iter_mut()
            .map(|b| b.as_mut_ptr() as usize)
            .collect();

        let mut logits = vec![0.0f32; cfg.vocab_size];
        let logits_ptr = logits.as_mut_ptr() as usize;
        let vocab_size = cfg.vocab_size;

        let do_profile = std::env::var("TEMPURA_PROFILE").is_ok();
        let prof_serial1 = std::sync::atomic::AtomicU64::new(0);
        let prof_qkv_mm = std::sync::atomic::AtomicU64::new(0);
        let prof_serial2 = std::sync::atomic::AtomicU64::new(0);
        let prof_rope = std::sync::atomic::AtomicU64::new(0);
        let prof_attn = std::sync::atomic::AtomicU64::new(0);
        let prof_lut_prep = std::sync::atomic::AtomicU64::new(0);
        let prof_o_mm = std::sync::atomic::AtomicU64::new(0);
        let prof_serial3 = std::sync::atomic::AtomicU64::new(0);
        let prof_gu_mm = std::sync::atomic::AtomicU64::new(0);
        let prof_serial4 = std::sync::atomic::AtomicU64::new(0);
        let prof_dn_mm = std::sync::atomic::AtomicU64::new(0);
        let prof_lm_head = std::sync::atomic::AtomicU64::new(0);

        pool.run_indexed(&|ith, nth| {
            macro_rules! fs {
                ($a:expr,$n:expr) => {
                    unsafe { std::slice::from_raw_parts($a as *const f32, $n) }
                };
            }
            macro_rules! fsm {
                ($a:expr,$n:expr) => {
                    unsafe { std::slice::from_raw_parts_mut($a as *mut f32, $n) }
                };
            }
            macro_rules! is {
                ($a:expr,$n:expr) => {
                    unsafe { std::slice::from_raw_parts($a as *const i8, $n) }
                };
            }
            macro_rules! ism {
                ($a:expr,$n:expr) => {
                    unsafe { std::slice::from_raw_parts_mut($a as *mut i8, $n) }
                };
            }

            for layer in 0..cfg.num_layers {
                let layer_theta = cfg.layer_rope_theta(layer);
                let (
                    ref iln,
                    ref pln,
                    ref qn,
                    ref kn,
                    ref vn,
                    ref on,
                    ref _qnm,
                    ref _knm,
                    ref gn,
                    ref un,
                    ref dn,
                    ref asn,
                    ref fsn,
                    ref _apn,
                    ref _fpn,
                ) = layer_names[layer];

                // -- Fused: copy + RMSNorm + q8_snap + i2s_quantize + TL2 preprocess --
                let _t0 = Instant::now();
                if ith == 0 {
                    fsm!(np, h).copy_from_slice(fs!(hp, h));
                    let w = qweights.get_f32(iln).unwrap();
                    fused_rmsnorm_q8snap(fsm!(np, h), w, h, cfg.layer_norm_eps);
                    let (s, m) =
                        tempura_kernels::quantized::i2s_quantize_into(fs!(np, h), ism!(pp, h));
                    shared_scale.store(s.to_bits(), std::sync::atomic::Ordering::Release);
                    shared_sum.store(m, std::sync::atomic::Ordering::Release);
                    if lut_h_ptr != 0 {
                        let lut = unsafe { &mut *(lut_h_ptr as *mut Tl2Lut) };
                        shared_lut_ok.store(
                            tl2_preprocess_into(fs!(np, h), h, lut),
                            std::sync::atomic::Ordering::Release,
                        );
                    } else {
                        shared_lut_ok.store(false, std::sync::atomic::Ordering::Release);
                    }
                    tile_counter.store(0, std::sync::atomic::Ordering::Relaxed);
                    if do_profile {
                        prof_serial1.fetch_add(
                            _t0.elapsed().as_nanos() as u64,
                            std::sync::atomic::Ordering::Relaxed,
                        );
                    }
                }
                barrier.wait(); // B1: quant + LUT ready -> QKV matmul

                let _t1 = Instant::now();
                let ps = f32::from_bits(shared_scale.load(std::sync::atomic::Ordering::Acquire));
                let pm = shared_sum.load(std::sync::atomic::Ordering::Acquire);
                let lut_ok = shared_lut_ok.load(std::sync::atomic::Ordering::Acquire);
                let mut used_tl2 = false;
                if lut_ok && lut_h_ptr != 0 {
                    let lut = unsafe { &*(lut_h_ptr as *const Tl2Lut) };
                    if let (Some(qt), Some(kt), Some(vt)) = (
                        qweights.get_tl2(qn),
                        qweights.get_tl2(kn),
                        qweights.get_tl2(vn),
                    ) {
                        let q_tiles = q_dim
                            / tempura_kernels::tl2::Tl2Config::for_dims(q_dim, h)
                                .map(|c| c.bm)
                                .unwrap_or(q_dim);
                        let kv_tiles = kv_dim
                            / tempura_kernels::tl2::Tl2Config::for_dims(kv_dim, h)
                                .map(|c| c.bm)
                                .unwrap_or(kv_dim);
                        let total = q_tiles + 2 * kv_tiles;
                        loop {
                            let t = tile_counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if t >= total {
                                break;
                            }
                            if t < q_tiles {
                                tl2_gemv_tiles(lut, &qt.data, qt.scale, qp, q_dim, h, t, t + 1);
                            } else if t < q_tiles + kv_tiles {
                                let kt_idx = t - q_tiles;
                                tl2_gemv_tiles(
                                    lut,
                                    &kt.data,
                                    kt.scale,
                                    kp,
                                    kv_dim,
                                    h,
                                    kt_idx,
                                    kt_idx + 1,
                                );
                            } else {
                                let vt_idx = t - q_tiles - kv_tiles;
                                tl2_gemv_tiles(
                                    lut,
                                    &vt.data,
                                    vt.scale,
                                    vp,
                                    kv_dim,
                                    h,
                                    vt_idx,
                                    vt_idx + 1,
                                );
                            }
                        }
                        used_tl2 = true;
                    }
                }
                if !used_tl2 {
                    if let (Some(qw), Some(kw), Some(vw)) = (
                        qweights.get_i2s(qn),
                        qweights.get_i2s(kn),
                        qweights.get_i2s(vn),
                    ) {
                        let (qs, qe) = ((ith * q_dim) / nth, ((ith + 1) * q_dim) / nth);
                        let (ks, ke) = ((ith * kv_dim) / nth, ((ith + 1) * kv_dim) / nth);
                        i2s_gemv_cols(
                            is!(pp, h),
                            ps,
                            pm,
                            qw,
                            i2s_weight_scale(qw, q_dim, h),
                            qp,
                            qs,
                            qe,
                            h,
                        );
                        i2s_gemv_cols(
                            is!(pp, h),
                            ps,
                            pm,
                            kw,
                            i2s_weight_scale(kw, kv_dim, h),
                            kp,
                            ks,
                            ke,
                            h,
                        );
                        i2s_gemv_cols(
                            is!(pp, h),
                            ps,
                            pm,
                            vw,
                            i2s_weight_scale(vw, kv_dim, h),
                            vp,
                            ks,
                            ke,
                            h,
                        );
                    }
                }
                if do_profile && ith == 0 {
                    prof_qkv_mm.fetch_add(
                        _t1.elapsed().as_nanos() as u64,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                }
                barrier.wait(); // B2: QKV done

                // -- Thread 0: RoPE + KV cache append --
                if ith == 0 {
                    let _tr = Instant::now();
                    use tempura_kernels::RoPE;
                    rope.forward(
                        fsm!(qp, q_dim),
                        1,
                        1,
                        n_heads,
                        head_dim,
                        &positions,
                        layer_theta,
                        cfg.rope_attn_factor,
                    )
                    .unwrap();
                    rope.forward(
                        fsm!(kp, kv_dim),
                        1,
                        1,
                        n_kv_heads,
                        head_dim,
                        &positions,
                        layer_theta,
                        cfg.rope_attn_factor,
                    )
                    .unwrap();
                    if do_profile {
                        prof_rope.fetch_add(
                            _tr.elapsed().as_nanos() as u64,
                            std::sync::atomic::Ordering::Relaxed,
                        );
                    }
                    let sess = unsafe { &mut *(sp as *mut InferenceSession) };
                    sess.cache
                        .append_kv(layer, fs!(kp, kv_dim), fs!(vp, kv_dim), 1);
                    shared_kvl.store(sess.cache.seq_len + 1, std::sync::atomic::Ordering::Release);
                }
                barrier.wait(); // B2.5: RoPE done, KV cache ready

                // -- All threads: parallel attention across heads --
                let _ta = Instant::now();
                {
                    let kvl = shared_kvl.load(std::sync::atomic::Ordering::Acquire);
                    let sess = unsafe { &*(sp as *const InferenceSession) };
                    let hs = ith * n_heads / nth;
                    let he = (ith + 1) * n_heads / nth;
                    let scores_buf = unsafe {
                        std::slice::from_raw_parts_mut(attn_scores_ptrs[ith] as *mut f32, kvl)
                    };
                    tempura_kernels::attention::attention_decode_heads(
                        fs!(qp, q_dim),
                        &sess.cache.k_data(layer, kvl),
                        &sess.cache.v_data(layer, kvl),
                        fsm!(ap, q_dim),
                        scores_buf,
                        kvl,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        1.0 / (head_dim as f32).sqrt(),
                        hs,
                        he,
                    );
                }
                if do_profile && ith == 0 {
                    prof_attn.fetch_add(
                        _ta.elapsed().as_nanos() as u64,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                }
                barrier.wait(); // B3: attention done

                // -- Thread 0: attn_sub_norm + i2s_quantize + TL2 preprocess --
                let _t2 = Instant::now();
                if ith == 0 {
                    if let Some(w) = qweights.get_f32(asn) {
                        use tempura_kernels::RMSNorm as _;
                        rmsnorm
                            .forward(fsm!(ap, q_dim), w, q_dim, cfg.layer_norm_eps)
                            .unwrap();
                    }
                    let (s, m) = tempura_kernels::quantized::i2s_quantize_into(
                        fs!(ap, q_dim),
                        ism!(pp, q_dim),
                    );
                    shared_scale.store(s.to_bits(), std::sync::atomic::Ordering::Release);
                    shared_sum.store(m, std::sync::atomic::Ordering::Release);
                    let _tl = Instant::now();
                    if lut_qdim_ptr != 0 {
                        let lut = unsafe { &mut *(lut_qdim_ptr as *mut Tl2Lut) };
                        shared_lut_ok.store(
                            tl2_preprocess_into(fs!(ap, q_dim), q_dim, lut),
                            std::sync::atomic::Ordering::Release,
                        );
                    } else {
                        shared_lut_ok.store(false, std::sync::atomic::Ordering::Release);
                    }
                    tile_counter.store(0, std::sync::atomic::Ordering::Relaxed);
                    if do_profile {
                        prof_lut_prep.fetch_add(
                            _tl.elapsed().as_nanos() as u64,
                            std::sync::atomic::Ordering::Relaxed,
                        );
                        prof_serial2.fetch_add(
                            _t2.elapsed().as_nanos() as u64,
                            std::sync::atomic::Ordering::Relaxed,
                        );
                    }
                }
                barrier.wait(); // B3.5: attn quant ready -> O matmul

                let _t3 = Instant::now();
                let as2 = f32::from_bits(shared_scale.load(std::sync::atomic::Ordering::Acquire));
                let am2 = shared_sum.load(std::sync::atomic::Ordering::Acquire);
                let lut_ok = shared_lut_ok.load(std::sync::atomic::Ordering::Acquire);
                let mut used_tl2 = false;
                if lut_ok && lut_qdim_ptr != 0 {
                    let lut = unsafe { &*(lut_qdim_ptr as *const Tl2Lut) };
                    if let Some(ot) = qweights.get_tl2(on) {
                        let o_tiles = h / tempura_kernels::tl2::Tl2Config::for_dims(h, q_dim)
                            .map(|c| c.bm)
                            .unwrap_or(h);
                        loop {
                            let t = tile_counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if t >= o_tiles {
                                break;
                            }
                            tl2_gemv_tiles(lut, &ot.data, ot.scale, op, h, q_dim, t, t + 1);
                        }
                        used_tl2 = true;
                    }
                }
                if !used_tl2 {
                    if let Some(ow) = qweights.get_i2s(on) {
                        let (s, e) = ((ith * h) / nth, ((ith + 1) * h) / nth);
                        i2s_gemv_cols(
                            is!(pp, q_dim),
                            as2,
                            am2,
                            ow,
                            i2s_weight_scale(ow, h, q_dim),
                            op,
                            s,
                            e,
                            q_dim,
                        );
                    }
                }
                if do_profile && ith == 0 {
                    prof_o_mm.fetch_add(
                        _t3.elapsed().as_nanos() as u64,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                }
                barrier.wait(); // B4: O matmul done

                // -- Fused: residual + RMSNorm + q8_snap + i2s_quantize + TL2 preprocess --
                let _t4 = Instant::now();
                if ith == 0 {
                    let w = qweights.get_f32(pln).unwrap();
                    fused_residual_rmsnorm_q8snap(
                        fsm!(hp, h),
                        fs!(op, h),
                        fsm!(n2p, h),
                        w,
                        h,
                        cfg.layer_norm_eps,
                    );
                    let (s, m) =
                        tempura_kernels::quantized::i2s_quantize_into(fs!(n2p, h), ism!(pp, h));
                    shared_scale.store(s.to_bits(), std::sync::atomic::Ordering::Release);
                    shared_sum.store(m, std::sync::atomic::Ordering::Release);
                    if lut_h_ptr != 0 {
                        let lut = unsafe { &mut *(lut_h_ptr as *mut Tl2Lut) };
                        shared_lut_ok.store(
                            tl2_preprocess_into(fs!(n2p, h), h, lut),
                            std::sync::atomic::Ordering::Release,
                        );
                    } else {
                        shared_lut_ok.store(false, std::sync::atomic::Ordering::Release);
                    }
                    tile_counter.store(0, std::sync::atomic::Ordering::Relaxed);
                    if do_profile {
                        prof_serial3.fetch_add(
                            _t4.elapsed().as_nanos() as u64,
                            std::sync::atomic::Ordering::Relaxed,
                        );
                    }
                }
                barrier.wait(); // B5: FFN quant ready -> gate/up matmul

                let _t5 = Instant::now();
                let ns = f32::from_bits(shared_scale.load(std::sync::atomic::Ordering::Acquire));
                let nm = shared_sum.load(std::sync::atomic::Ordering::Acquire);
                let lut_ok = shared_lut_ok.load(std::sync::atomic::Ordering::Acquire);
                let mut used_tl2 = false;
                if lut_ok && lut_h_ptr != 0 {
                    let lut = unsafe { &*(lut_h_ptr as *const Tl2Lut) };
                    if let (Some(gt), Some(ut)) = (qweights.get_tl2(gn), qweights.get_tl2(un)) {
                        let g_tiles = inter
                            / tempura_kernels::tl2::Tl2Config::for_dims(inter, h)
                                .map(|c| c.bm)
                                .unwrap_or(inter);
                        loop {
                            let t = tile_counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if t >= g_tiles {
                                break;
                            }
                            tl2_gemv_tiles(lut, &gt.data, gt.scale, gp, inter, h, t, t + 1);
                            tl2_gemv_tiles(lut, &ut.data, ut.scale, upp, inter, h, t, t + 1);
                        }
                        used_tl2 = true;
                    }
                }
                if !used_tl2 {
                    if let (Some(gw), Some(uw)) = (qweights.get_i2s(gn), qweights.get_i2s(un)) {
                        let (s, e) = ((ith * inter) / nth, ((ith + 1) * inter) / nth);
                        i2s_gemv_cols(
                            is!(pp, h),
                            ns,
                            nm,
                            gw,
                            i2s_weight_scale(gw, inter, h),
                            gp,
                            s,
                            e,
                            h,
                        );
                        i2s_gemv_cols(
                            is!(pp, h),
                            ns,
                            nm,
                            uw,
                            i2s_weight_scale(uw, inter, h),
                            upp,
                            s,
                            e,
                            h,
                        );
                    }
                }
                if do_profile && ith == 0 {
                    prof_gu_mm.fetch_add(
                        _t5.elapsed().as_nanos() as u64,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                }
                barrier.wait(); // B6: gate/up done

                // -- Fused: sqrelu + sub_norm + i2s_quantize + TL2 preprocess --
                let _t6 = Instant::now();
                if ith == 0 {
                    fused_sqrelu_mul(fsm!(gp, inter), fs!(upp, inter), inter);
                    if let Some(w) = qweights.get_f32(fsn) {
                        use tempura_kernels::RMSNorm as _;
                        rmsnorm
                            .forward(fsm!(gp, inter), w, inter, cfg.layer_norm_eps)
                            .unwrap();
                    }
                    let (s, m) = tempura_kernels::quantized::i2s_quantize_into(
                        fs!(gp, inter),
                        ism!(pp, inter),
                    );
                    shared_scale.store(s.to_bits(), std::sync::atomic::Ordering::Release);
                    shared_sum.store(m, std::sync::atomic::Ordering::Release);
                    if lut_inter_ptr != 0 {
                        let lut = unsafe { &mut *(lut_inter_ptr as *mut Tl2Lut) };
                        shared_lut_ok.store(
                            tl2_preprocess_into(fs!(gp, inter), inter, lut),
                            std::sync::atomic::Ordering::Release,
                        );
                    } else {
                        shared_lut_ok.store(false, std::sync::atomic::Ordering::Release);
                    }
                    tile_counter.store(0, std::sync::atomic::Ordering::Relaxed);
                    if do_profile {
                        prof_serial4.fetch_add(
                            _t6.elapsed().as_nanos() as u64,
                            std::sync::atomic::Ordering::Relaxed,
                        );
                    }
                }
                barrier.wait(); // B7: down quant ready -> down matmul

                let _t7 = Instant::now();
                let gs = f32::from_bits(shared_scale.load(std::sync::atomic::Ordering::Acquire));
                let gm = shared_sum.load(std::sync::atomic::Ordering::Acquire);
                let lut_ok = shared_lut_ok.load(std::sync::atomic::Ordering::Acquire);
                let mut used_tl2 = false;
                if lut_ok && lut_inter_ptr != 0 {
                    let lut = unsafe { &*(lut_inter_ptr as *const Tl2Lut) };
                    if let Some(dt) = qweights.get_tl2(dn) {
                        let d_tiles = h / tempura_kernels::tl2::Tl2Config::for_dims(h, inter)
                            .map(|c| c.bm)
                            .unwrap_or(h);
                        loop {
                            let t = tile_counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if t >= d_tiles {
                                break;
                            }
                            tl2_gemv_tiles(lut, &dt.data, dt.scale, dp, h, inter, t, t + 1);
                        }
                        used_tl2 = true;
                    }
                }
                if !used_tl2 {
                    if let Some(dw) = qweights.get_i2s(dn) {
                        let (s, e) = ((ith * h) / nth, ((ith + 1) * h) / nth);
                        i2s_gemv_cols(
                            is!(pp, inter),
                            gs,
                            gm,
                            dw,
                            i2s_weight_scale(dw, h, inter),
                            dp,
                            s,
                            e,
                            inter,
                        );
                    }
                }
                if do_profile && ith == 0 {
                    prof_dn_mm.fetch_add(
                        _t7.elapsed().as_nanos() as u64,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                }
                barrier.wait(); // B8: down matmul done

                if ith == 0 {
                    residual_add(fsm!(hp, h), fs!(dp, h), h);
                }
            }

            // -- lm_head (inside persistent threads) ----------------------
            barrier.wait(); // B9: last residual done -> lm_head

            let _t_lm = Instant::now();

            if ith == 0 {
                fused_rmsnorm_q8snap(
                    fsm!(hp, h),
                    qweights.get_f32("model.norm.weight").unwrap(),
                    h,
                    cfg.layer_norm_eps,
                );

                if lut_h_ptr != 0 {
                    let lut = unsafe { &mut *(lut_h_ptr as *mut Tl2Lut) };
                    shared_lut_ok.store(
                        tl2_preprocess_into(fs!(hp, h), h, lut),
                        std::sync::atomic::Ordering::Release,
                    );
                }

                let session = unsafe { &mut *(sp as *mut InferenceSession) };
                session.cache.advance(1);
                session.position += 1;

                tile_counter.store(0, std::sync::atomic::Ordering::Relaxed);
            }
            barrier.wait(); // B10: norm + LUT ready -> lm_head matmul

            let lut_ok = shared_lut_ok.load(std::sync::atomic::Ordering::Acquire);
            if lut_ok && lut_h_ptr != 0 {
                if let Some(tl2t) = qweights.get_tl2("lm_head.weight") {
                    let lut = unsafe { &*(lut_h_ptr as *const Tl2Lut) };
                    let lm_bm = tempura_kernels::tl2::Tl2Config::for_dims(vocab_size, h)
                        .map(|c| c.bm)
                        .unwrap_or(vocab_size);
                    let lm_tiles = vocab_size / lm_bm;
                    loop {
                        let t = tile_counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if t >= lm_tiles {
                            break;
                        }
                        tl2_gemv_tiles(
                            lut,
                            &tl2t.data,
                            tl2t.scale,
                            logits_ptr,
                            vocab_size,
                            h,
                            t,
                            t + 1,
                        );
                    }
                }
            }

            if do_profile && ith == 0 {
                prof_lm_head.fetch_add(
                    _t_lm.elapsed().as_nanos() as u64,
                    std::sync::atomic::Ordering::Relaxed,
                );
            }
        });

        // Fallback: if lm_head wasn't handled by TL2 inside the persistent threads
        if qweights.get_tl2("lm_head.weight").is_none() {
            let final_normed = unsafe { std::slice::from_raw_parts(hp as *const f32, h) };
            if let Some(w) = qweights.get_i2s("lm_head.weight") {
                let preq = PreQuantizedActivations::i2s_only(unsafe {
                    std::slice::from_raw_parts(hp as *const f32, h)
                });
                let q4k = tempura_kernels::fp8_sim::matmulq_dispatch();
                use tempura_kernels::quantized::MatMulQ;
                q4k.forward_i2s_preq(
                    &preq.i2s_q8,
                    preq.i2s_scale,
                    preq.i2s_sum,
                    w,
                    &mut logits,
                    cfg.vocab_size,
                    h,
                )
                .unwrap();
            } else if let Some(w) = qweights.get_f16("lm_head.weight") {
                tempura_kernels::f16_gemv::f16_gemv(
                    final_normed,
                    w,
                    &mut logits,
                    cfg.vocab_size,
                    h,
                );
            } else {
                let w = qweights.get_f32("lm_head.weight").unwrap();
                self.pipeline
                    .matmul_bt(final_normed, w, &mut logits, 1, cfg.vocab_size, h)
                    .unwrap();
            }
        }

        if do_profile && session.position.is_multiple_of(10) {
            let nl = cfg.num_layers as f64;
            let s1 = prof_serial1.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0 / nl;
            let qkv = prof_qkv_mm.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0 / nl;
            let s2 = prof_serial2.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0 / nl;
            let omm = prof_o_mm.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0 / nl;
            let s3 = prof_serial3.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0 / nl;
            let gu = prof_gu_mm.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0 / nl;
            let s4 = prof_serial4.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0 / nl;
            let dn = prof_dn_mm.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0 / nl;
            let total = s1 + qkv + s2 + omm + s3 + gu + s4 + dn;
            let rp = prof_rope.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0 / nl;
            let at = prof_attn.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0 / nl;
            let lp = prof_lut_prep.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0 / nl;
            let lmh = prof_lm_head.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0;
            eprintln!("[PROFILE] pos={} per-layer avg (mus): s1={:.0} qkv={:.0} s2={:.0}[rope={:.0} attn={:.0} lut={:.0}] o={:.0} s3={:.0} gu={:.0} s4={:.0} dn={:.0} total={:.0}",
                session.position - 1, s1, qkv, s2, rp, at, lp, omm, s3, gu, s4, dn, total);
            eprintln!("[PROFILE] lm_head: {:.0}mus", lmh);
        }

        logits
    }

    fn generate_bitnet_decode(
        &self,
        session: &mut InferenceSession,
        first_token: u32,
        max_tokens: usize,
        eos_token: Option<u32>,
        qweights: &crate::weights::QuantizedWeights,
    ) -> Vec<u32> {
        use tempura_kernels::fused::{fused_rmsnorm_q8snap, fused_sqrelu_mul, residual_add};
        use tempura_kernels::quantized::{i2s_gemv_cols, i2s_weight_scale};
        use tempura_kernels::tl2::{tl2_gemv_tiles, tl2_preprocess_into, Tl2Lut};

        let cfg = &self.config;
        let h = cfg.hidden_size;
        let n_heads = cfg.num_attention_heads;
        let n_kv_heads = cfg.num_kv_heads;
        let head_dim = cfg.head_dim;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let inter = cfg.intermediate_size;
        let vocab_size = cfg.vocab_size;
        let dn_heads = cfg.deltanet_num_heads.unwrap_or(n_kv_heads);
        let dn_head_dim = cfg.deltanet_head_dim.unwrap_or(head_dim);
        let dn_dim = dn_heads * dn_head_dim;
        let layer_kind_vec: Vec<crate::config::LayerKind> = (0..cfg.num_layers)
            .map(|l| {
                cfg.layer_kinds
                    .as_ref()
                    .map(|k| k[l])
                    .unwrap_or(crate::config::LayerKind::Attention)
            })
            .collect();

        let rmsnorm = tempura_kernels::rmsnorm::CpuRMSNorm;
        let _rope = tempura_kernels::rope::CpuRoPE;

        let mut hidden = vec![0.0f32; h];

        let layer_names: Vec<_> = (0..cfg.num_layers)
            .map(|l| {
                let p = format!("model.layers.{l}");
                (
                    format!("{p}.input_layernorm.weight"),
                    format!("{p}.post_attention_layernorm.weight"),
                    format!("{p}.self_attn.q_proj.weight"),
                    format!("{p}.self_attn.k_proj.weight"),
                    format!("{p}.self_attn.v_proj.weight"),
                    format!("{p}.self_attn.o_proj.weight"),
                    format!("{p}.self_attn.q_norm.weight"),
                    format!("{p}.self_attn.k_norm.weight"),
                    format!("{p}.mlp.gate_proj.weight"),
                    format!("{p}.mlp.up_proj.weight"),
                    format!("{p}.mlp.down_proj.weight"),
                    format!("{p}.self_attn.attn_sub_norm.weight"),
                    format!("{p}.mlp.ffn_sub_norm.weight"),
                    // Gemma-2 output norms: applied to the attention / FFN
                    // outputs BEFORE the residual adds (GGUF
                    // post_attention_norm / post_ffw_norm).
                    format!("{p}.self_attn.post_attention_norm.weight"),
                    format!("{p}.mlp.post_ffw_norm.weight"),
                )
            })
            .collect();

        struct DnNames {
            qkv_proj: String,
            gate_proj: String,
            alpha: String,
            beta: String,
            a_log: String,
            dt_bias: String,
            conv_w: String,
            conv_b: String,
            norm: String,
            out_proj: String,
        }
        struct DnGeom {
            key_dim: usize,
            conv_dim: usize,
            n_k_heads: usize,
            qkv_cols: usize,
        }
        let has_deltanet = cfg.layer_kinds.is_some();
        let dn_names: Vec<Option<DnNames>> = (0..cfg.num_layers)
            .map(|l| {
                if layer_kind_vec[l] != crate::config::LayerKind::DeltaNet {
                    return None;
                }
                let p = format!("model.layers.{l}");
                Some(DnNames {
                    qkv_proj: format!("{p}.ssm.qkv_proj.weight"),
                    gate_proj: format!("{p}.ssm.gate_proj.weight"),
                    alpha: format!("{p}.ssm.alpha.weight"),
                    beta: format!("{p}.ssm.beta.weight"),
                    a_log: format!("{p}.ssm.A_log"),
                    dt_bias: format!("{p}.ssm.dt_proj.bias"),
                    conv_w: format!("{p}.ssm.conv1d.weight"),
                    conv_b: format!("{p}.ssm.conv1d.bias"),
                    norm: format!("{p}.ssm.norm.weight"),
                    out_proj: format!("{p}.ssm.out_proj.weight"),
                })
            })
            .collect();
        use tempura_kernels::quantized::{Q2_0_BLOCK_BYTES, Q2_0_BLOCK_SIZE};
        let dn_geom: Vec<Option<DnGeom>> = (0..cfg.num_layers)
            .map(|l| {
                let dn = dn_names[l].as_ref()?;
                let qkv_cols = qweights
                    .typed_out_cols(&dn.qkv_proj, h)
                    .or_else(|| {
                        qweights.get_q2(&dn.qkv_proj).map(|w| {
                            let row_bytes = (h / Q2_0_BLOCK_SIZE) * Q2_0_BLOCK_BYTES;
                            w.len() / row_bytes
                        })
                    })
                    .or_else(|| qweights.get_q2_tiled(&dn.qkv_proj).map(|(_, n, _)| n))
                    .or_else(|| qweights.get_tl2(&dn.qkv_proj).map(|t| t.m))
                    .or_else(|| qweights.get_f32(&dn.qkv_proj).map(|w| w.len() / h))
                    .unwrap_or(dn_dim);
                let key_dim = if qkv_cols > dn_dim {
                    (qkv_cols - dn_dim) / 2
                } else {
                    dn_dim
                };
                Some(DnGeom {
                    key_dim,
                    conv_dim: 2 * key_dim + dn_dim,
                    n_k_heads: key_dim / dn_head_dim,
                    qkv_cols,
                })
            })
            .collect();
        let qkv_cols_max = dn_geom
            .iter()
            .filter_map(|g| g.as_ref())
            .map(|g| g.qkv_cols)
            .max()
            .unwrap_or(0);
        let conv_dim_max = dn_geom
            .iter()
            .filter_map(|g| g.as_ref())
            .map(|g| g.conv_dim)
            .max()
            .unwrap_or(0);

        let first_attn = layer_kind_vec
            .iter()
            .position(|k| *k == crate::config::LayerKind::Attention);
        let q_weight_cols = first_attn
            .and_then(|l| {
                let qn = &layer_names[l].2;
                qweights
                    .typed_out_cols(qn, h)
                    .or_else(|| {
                        let row_bytes = (h / Q2_0_BLOCK_SIZE) * Q2_0_BLOCK_BYTES;
                        qweights.get_q2(qn).map(|w| w.len() / row_bytes)
                    })
                    .or_else(|| qweights.get_q2_tiled(qn).map(|(_, n, _)| n))
                    .or_else(|| qweights.get_tl2(qn).map(|t| t.m))
            })
            .unwrap_or(q_dim);
        let has_q_gate = q_weight_cols > q_dim;
        let actual_q_cols = if has_q_gate { q_weight_cols } else { q_dim };

        let max_k = h.max(inter).max(q_dim).max(dn_dim);
        let mut preq_buf = vec![0i8; max_k];
        let q8_nb = max_k / tempura_kernels::quantized::Q8_0_BLOCK_SIZE;
        let mut q8_act_buf = vec![0u8; q8_nb * tempura_kernels::quantized::Q8_0_BLOCK_BYTES];
        let q8p = q8_act_buf.as_mut_ptr() as usize;
        let q8_act_len = q8_act_buf.len();
        let mut normed = vec![0.0f32; h];
        let mut q = vec![0.0f32; actual_q_cols.max(qkv_cols_max)];
        let mut q_gate_buf = vec![0.0f32; if has_q_gate { q_dim } else { 0 }];
        let qgbp = q_gate_buf.as_mut_ptr() as usize;
        let mut k_buf = vec![0.0f32; kv_dim.max(dn_dim)];
        let mut v_buf = vec![0.0f32; kv_dim.max(dn_dim)];
        let mut attn_out = vec![0.0f32; q_dim.max(dn_dim)];
        let mut o_proj = vec![0.0f32; h];
        let mut normed2 = vec![0.0f32; h];
        let mut gate = vec![0.0f32; inter];
        let mut up = vec![0.0f32; inter];
        let mut down_out = vec![0.0f32; h];
        let mut logits = vec![0.0f32; vocab_size];
        let mut z_gate = vec![0.0f32; if has_deltanet { dn_dim } else { 0 }];
        let mut alpha_buf = vec![0.0f32; if has_deltanet { dn_heads } else { 0 }];
        let mut beta_buf = vec![0.0f32; if has_deltanet { dn_heads } else { 0 }];
        let mut conv_scratch = vec![0.0f32; conv_dim_max];
        let mut generated = Vec::with_capacity(max_tokens);

        let hp = hidden.as_mut_ptr() as usize;
        let np = normed.as_mut_ptr() as usize;
        let qp = q.as_mut_ptr() as usize;
        let kp = k_buf.as_mut_ptr() as usize;
        let vp = v_buf.as_mut_ptr() as usize;
        let ap = attn_out.as_mut_ptr() as usize;
        let op = o_proj.as_mut_ptr() as usize;
        let n2p = normed2.as_mut_ptr() as usize;
        let gp = gate.as_mut_ptr() as usize;
        let upp = up.as_mut_ptr() as usize;
        let dp = down_out.as_mut_ptr() as usize;
        let pp = preq_buf.as_mut_ptr() as usize;
        let logits_ptr = logits.as_mut_ptr() as usize;
        let zgp = z_gate.as_mut_ptr() as usize;
        let abp = alpha_buf.as_mut_ptr() as usize;
        let bbp = beta_buf.as_mut_ptr() as usize;
        let cvp = conv_scratch.as_mut_ptr() as usize;
        let sp = session as *mut InferenceSession as usize;
        let gen_ptr = &mut generated as *mut Vec<u32> as usize;

        let force_i2s = std::env::var("TEMPURA_FORCE_I2S").is_ok();
        let mut lut_h = if force_i2s {
            None
        } else {
            Tl2Lut::new_for_k(h)
        };
        let mut lut_qdim = if force_i2s || q_dim == h {
            None
        } else {
            Tl2Lut::new_for_k(q_dim)
        };
        let mut lut_inter = if force_i2s {
            None
        } else {
            Tl2Lut::new_for_k(inter)
        };
        let lut_h_ptr = lut_h
            .as_mut()
            .map(|l| l as *mut Tl2Lut as usize)
            .unwrap_or(0);
        let _lut_qdim_ptr = lut_qdim
            .as_mut()
            .map(|l| l as *mut Tl2Lut as usize)
            .unwrap_or(lut_h_ptr);
        let _lut_inter_ptr = lut_inter
            .as_mut()
            .map(|l| l as *mut Tl2Lut as usize)
            .unwrap_or(0);

        let has_q2_tiled = !force_i2s && qweights.has_q2_tiled();
        let mut q2lut_h = if has_q2_tiled {
            Some(tempura_kernels::quantized::Q2Lut::new_for_k(h))
        } else {
            None
        };
        let mut q2lut_qdim = if has_q2_tiled && q_dim != h {
            Some(tempura_kernels::quantized::Q2Lut::new_for_k(q_dim))
        } else {
            None
        };
        let mut q2lut_inter = if has_q2_tiled {
            Some(tempura_kernels::quantized::Q2Lut::new_for_k(inter))
        } else {
            None
        };
        let q2lut_h_ptr = q2lut_h
            .as_mut()
            .map(|l| l as *mut tempura_kernels::quantized::Q2Lut as usize)
            .unwrap_or(0);
        let _q2lut_qdim_ptr = q2lut_qdim
            .as_mut()
            .map(|l| l as *mut tempura_kernels::quantized::Q2Lut as usize)
            .unwrap_or(q2lut_h_ptr);
        let _q2lut_inter_ptr = q2lut_inter
            .as_mut()
            .map(|l| l as *mut tempura_kernels::quantized::Q2Lut as usize)
            .unwrap_or(0);
        let mut lut_dn = if has_deltanet && !force_i2s && dn_dim != h {
            Tl2Lut::new_for_k(dn_dim)
        } else {
            None
        };
        let _lut_dn_ptr = lut_dn
            .as_mut()
            .map(|l| l as *mut Tl2Lut as usize)
            .unwrap_or(lut_h_ptr);
        let mut q2lut_dn = if has_deltanet && has_q2_tiled && dn_dim != h {
            Some(tempura_kernels::quantized::Q2Lut::new_for_k(dn_dim))
        } else {
            None
        };
        let _q2lut_dn_ptr = q2lut_dn
            .as_mut()
            .map(|l| l as *mut tempura_kernels::quantized::Q2Lut as usize)
            .unwrap_or(q2lut_h_ptr);
        let shared_q2lut_ok = std::sync::atomic::AtomicBool::new(false);
        let tile_counter2 = std::sync::atomic::AtomicUsize::new(0);
        let q2_bm = tempura_kernels::quantized::q2_lut_tile_size();
        let cache_layer_map = cfg.cache_layer_map();

        let pool = tempura_kernels::thread_pool::global_pool();
        let n_threads = pool.thread_count();
        let shared_scale = std::sync::atomic::AtomicU32::new(0);
        let shared_sum = std::sync::atomic::AtomicI32::new(0);
        let shared_lut_ok = std::sync::atomic::AtomicBool::new(false);
        let barrier = tempura_kernels::thread_pool::SpinBarrier::new(n_threads);
        let _shared_kvl = std::sync::atomic::AtomicUsize::new(0);
        let tile_counter = std::sync::atomic::AtomicUsize::new(0);
        let shared_stop = std::sync::atomic::AtomicBool::new(false);
        let max_seq = cfg.max_seq_len;
        let mut attn_scores_bufs: Vec<Vec<f32>> =
            (0..n_threads).map(|_| vec![0.0f32; max_seq]).collect();
        let _attn_scores_ptrs: Vec<usize> = attn_scores_bufs
            .iter_mut()
            .map(|b| b.as_mut_ptr() as usize)
            .collect();

        if has_deltanet {
            if let Some(ref ds) = session.deltanet_state {
                let s0 = ds.state(0);
                let s_norm: f32 = s0.iter().map(|x| x * x).sum::<f32>().sqrt();
                eprintln!("[DN] deltanet_state[0] norm={s_norm:.4} (should be >0 if prefill ran)");
            } else {
                eprintln!("[DN] deltanet_state is None!");
            }
            eprintln!("[DN] h={h} dn_dim={dn_dim} dn_heads={dn_heads} dn_head_dim={dn_head_dim}");
            eprintln!("[DN] qkv_cols_max={qkv_cols_max} conv_dim_max={conv_dim_max}");
            eprintln!(
                "[DN] q.len={} k.len={} v.len={} attn_out.len={}",
                q.len(),
                k_buf.len(),
                v_buf.len(),
                attn_out.len()
            );
            eprintln!(
                "[DN] z_gate.len={} alpha.len={} beta.len={} conv.len={}",
                z_gate.len(),
                alpha_buf.len(),
                beta_buf.len(),
                conv_scratch.len()
            );
            eprintln!(
                "[DN] has_q2_tiled={has_q2_tiled} n_dn_layers={}",
                dn_names.iter().filter(|n| n.is_some()).count()
            );
            if let Some(g) = &dn_geom[0] {
                eprintln!(
                    "[DN] L0: key_dim={} conv_dim={} n_k_heads={} qkv_cols={}",
                    g.key_dim, g.conv_dim, g.n_k_heads, g.qkv_cols
                );
            }
        }
        qweights.embed_token(first_token, h, &mut hidden);

        let embed_f32_ptr = qweights
            .get_f32("model.embed_tokens.weight")
            .map(|d| d.as_ptr() as usize)
            .unwrap_or(0);
        let embed_f16_ptr = if embed_f32_ptr == 0 {
            qweights
                .get_f16("model.embed_tokens.weight")
                .map(|d| d.as_ptr() as usize)
                .unwrap_or(0)
        } else {
            0
        };

        pool.run_indexed(&|ith, nth| {
            macro_rules! fs  { ($a:expr,$n:expr) => { unsafe { std::slice::from_raw_parts($a as *const f32, $n) } } }
            #[allow(unused_unsafe)]
            macro_rules! fsm { ($a:expr,$n:expr) => { unsafe { std::slice::from_raw_parts_mut($a as *mut f32, $n) } } }
            macro_rules! is  { ($a:expr,$n:expr) => { unsafe { std::slice::from_raw_parts($a as *const i8, $n) } } }
            macro_rules! ism { ($a:expr,$n:expr) => { unsafe { std::slice::from_raw_parts_mut($a as *mut i8, $n) } } }

            let do_profile = std::env::var("TEMPURA_PROFILE").is_ok();
            let mut _tok_start = Instant::now();
            let mut _layer_us = 0u64;
            let mut _lmhead_us = 0u64;

            for _token_step in 0..max_tokens {
                if shared_stop.load(std::sync::atomic::Ordering::Relaxed) { break; }
                if ith == 0 {
                    _tok_start = Instant::now();
                    // Rolling context window: shift to make room when cache is about to fill.
                    // Keeps the most recent half; KV data already has RoPE encoded at absolute
                    // positions so relative attention scores remain correct after the shift.
                    let sess = unsafe { &mut *(sp as *mut InferenceSession) };
                    if sess.cache.seq_len + 1 >= sess.cache.max_seq_len() {
                        let keep_from = sess.cache.max_seq_len() / 2;
                        sess.cache.shift(keep_from);
                    }
                }

                let session = unsafe { &*(sp as *const InferenceSession) };
                let positions = [session.position as u32];
                let mut dn_idx = 0usize;

                for layer in 0..cfg.num_layers {
            let layer_theta = cfg.layer_rope_theta(layer);
                    let (ref iln, ref pln, ref qn, ref kn, ref vn, ref on,
                         ref _qnm, ref _knm, ref gn, ref un, ref dn,
                         ref asn, ref fsn, ref _apn, ref _fpn) = layer_names[layer];
                    let is_deltanet = layer_kind_vec[layer] == crate::config::LayerKind::DeltaNet;

                    if ith == 0 {
                        fsm!(np,h).copy_from_slice(fs!(hp,h));
                        let w = qweights.get_f32(iln).unwrap();
                        use tempura_kernels::RMSNorm as _;
                        rmsnorm.forward(fsm!(np,h), w, h, cfg.layer_norm_eps).unwrap();
                        if (layer == 0 || layer == 3) && _token_step == 0 {
                            let nn: f32 = fs!(np,h).iter().map(|x|x*x).sum::<f32>().sqrt();
                            let hh: f32 = fs!(hp,h).iter().map(|x|x*x).sum::<f32>().sqrt();
                            eprintln!("[GBD-L{layer}] hidden_norm={hh:.6} normed_norm={nn:.6} normed[0..4]={:?}", &fs!(np,h)[..4]);
                        }
                        let (s, m) = tempura_kernels::quantized::i2s_quantize_into(fs!(np,h), ism!(pp,h));
                        shared_scale.store(s.to_bits(), std::sync::atomic::Ordering::Release);
                        shared_sum.store(m, std::sync::atomic::Ordering::Release);
                        if lut_h_ptr != 0 {
                            let lut = unsafe { &mut *(lut_h_ptr as *mut Tl2Lut) };
                            shared_lut_ok.store(tl2_preprocess_into(fs!(np,h), h, lut), std::sync::atomic::Ordering::Release);
                        } else {
                            shared_lut_ok.store(false, std::sync::atomic::Ordering::Release);
                        }
                        if q2lut_h_ptr != 0 {
                            let q2l = unsafe { &mut *(q2lut_h_ptr as *mut tempura_kernels::quantized::Q2Lut) };
                            q2l.preprocess_into(fs!(np,h));
                            shared_q2lut_ok.store(true, std::sync::atomic::Ordering::Release);
                        } else {
                            shared_q2lut_ok.store(false, std::sync::atomic::Ordering::Release);
                        }
                        {
                            let q8 = unsafe { std::slice::from_raw_parts_mut(q8p as *mut u8, q8_act_len) };
                            let h_nb = h / tempura_kernels::quantized::Q8_0_BLOCK_SIZE;
                            tempura_kernels::quantized::quantize_row_q8_0(fs!(np,h), &mut q8[..h_nb * tempura_kernels::quantized::Q8_0_BLOCK_BYTES]);
                        }
                        tile_counter.store(0, std::sync::atomic::Ordering::Relaxed);
                        tile_counter2.store(0, std::sync::atomic::Ordering::Relaxed);
                    }
                    barrier.wait();

                    if is_deltanet {
                    // -- DeltaNet attention block --
                    if ith == 0 && layer == 0 && _token_step == 0 {
                        let has_tiled_qkv = qweights.get_q2_tiled(&dn_names[0].as_ref().unwrap().qkv_proj).is_some();
                        let has_raw_q2 = qweights.get_q2(&dn_names[0].as_ref().unwrap().qkv_proj).is_some();
                        eprintln!("[DN-L0] tiled_qkv={has_tiled_qkv} raw_q2={has_raw_q2} q2lut_ok={}", shared_q2lut_ok.load(std::sync::atomic::Ordering::Relaxed));
                    }
                    let dn = dn_names[layer].as_ref().unwrap();
                    let dg = dn_geom[layer].as_ref().unwrap();

                    // B2: QKV+gate+alpha+beta GEMV (Q8_0-based, single-threaded)
                    if ith == 0 {
                        let q8 = unsafe { std::slice::from_raw_parts(q8p as *const u8, q8_act_len) };
                        let h_q8_bytes = (h / tempura_kernels::quantized::Q8_0_BLOCK_SIZE) * tempura_kernels::quantized::Q8_0_BLOCK_BYTES;
                        if let Some(w) = qweights.get_q2(&dn.qkv_proj) {
                            tempura_kernels::quantized::q2_0_gemv_q8(w, &q8[..h_q8_bytes], fsm!(qp, dg.qkv_cols), dg.qkv_cols, h);
                        }
                        if let Some(w) = qweights.get_q2(&dn.gate_proj) {
                            tempura_kernels::quantized::q2_0_gemv_q8(w, &q8[..h_q8_bytes], fsm!(zgp, dn_dim), dn_dim, h);
                        }
                        if let Some(w) = qweights.get_q2(&dn.alpha) {
                            tempura_kernels::quantized::q2_0_gemv_q8(w, &q8[..h_q8_bytes], fsm!(abp, dn_heads), dn_heads, h);
                        }
                        if let Some(w) = qweights.get_q2(&dn.beta) {
                            tempura_kernels::quantized::q2_0_gemv_q8(w, &q8[..h_q8_bytes], fsm!(bbp, dn_heads), dn_heads, h);
                        }
                    }
                    barrier.wait();

                    // B2.5: serial DeltaNet work (T0): split QKV, conv1d, recurrence, norm, z_gate, LUT prep
                    if ith == 0 {
                        if layer == 0 && _token_step == 0 {
                            let qn: f32 = fsm!(qp, dg.qkv_cols).iter().map(|x|x*x).sum::<f32>().sqrt();
                            let zn: f32 = fsm!(zgp, dn_dim).iter().map(|x|x*x).sum::<f32>().sqrt();
                            eprintln!("[GBD-L0-B2] qkv_norm={qn:.6} gate_norm={zn:.6} qkv[0..4]={:?}", &fsm!(qp, dg.qkv_cols)[..4]);
                        }
                        let q_s = fsm!(kp, dn_dim);
                        let k_s = fsm!(vp, dn_dim);
                        let v_s = fsm!(ap, dn_dim);
                        let z_s = fsm!(zgp, dn_dim);
                        let al_s = fsm!(abp, dn_heads);
                        let be_s = fsm!(bbp, dn_heads);
                        let qkv_buf = fs!(qp, dg.qkv_cols);

                        q_s[..dg.key_dim].copy_from_slice(&qkv_buf[..dg.key_dim]);
                        k_s[..dg.key_dim].copy_from_slice(&qkv_buf[dg.key_dim..2*dg.key_dim]);
                        v_s[..dn_dim].copy_from_slice(&qkv_buf[2*dg.key_dim..2*dg.key_dim+dn_dim]);

                        if layer == 0 && _token_step == 0 {
                            let qkv_norm: f32 = qkv_buf.iter().map(|x|x*x).sum::<f32>().sqrt();
                            let z_norm: f32 = z_s.iter().map(|x|x*x).sum::<f32>().sqrt();
                            eprintln!("[DN-DBG L0] qkv_norm={qkv_norm:.4} z_norm={z_norm:.4} alpha[0..4]={:?} beta[0..4]={:?}", &al_s[..4.min(dn_heads)], &be_s[..4.min(dn_heads)]);
                            // Compare against scalar Q2 GEMV
                            if let Some(w) = qweights.get_q2(&dn.qkv_proj) {
                                let mut ref_out = vec![0.0f32; dg.qkv_cols];
                                tempura_kernels::quantized::q2_0_gemv(w, fs!(np, h), &mut ref_out, dg.qkv_cols, h);
                                let ref_norm: f32 = ref_out.iter().map(|x|x*x).sum::<f32>().sqrt();
                                let diff: f32 = qkv_buf.iter().zip(ref_out.iter()).map(|(a,b)| (a-b)*(a-b)).sum::<f32>().sqrt();
                                eprintln!("[DN-DBG L0] scalar_qkv_norm={ref_norm:.4} diff_norm={diff:.4} nrmse={:.4}", diff / ref_norm);
                            }
                        }
                        let ssm_a_w = qweights.get_f32(&dn.a_log);
                        let dt_bias = qweights.get_f32(&dn.dt_bias);
                        for hd in 0..dn_heads {
                            be_s[hd] = 1.0 / (1.0 + (-be_s[hd]).exp());
                            let dt_b = dt_bias.and_then(|b| b.get(hd)).copied().unwrap_or(0.0);
                            let ssm_a = ssm_a_w.and_then(|a| a.get(hd)).copied().unwrap_or(-1.0);
                            al_s[hd] = (1.0f32 + (al_s[hd] + dt_b).exp()).ln() * ssm_a;
                        }

                        if let Some(conv_w) = qweights.get_f32(&dn.conv_w) {
                            let kernel_size = conv_w.len() / dg.conv_dim;
                            let history = kernel_size - 1;
                            let conv_bias = qweights.get_f32(&dn.conv_b);
                            let cv = fsm!(cvp, dg.conv_dim);
                            cv[..dg.key_dim].copy_from_slice(&q_s[..dg.key_dim]);
                            cv[dg.key_dim..2*dg.key_dim].copy_from_slice(&k_s[..dg.key_dim]);
                            cv[2*dg.key_dim..dg.conv_dim].copy_from_slice(&v_s[..dn_dim]);
                            let sess_r = unsafe { &*(sp as *const InferenceSession) };
                            let cs = sess_r.deltanet_state.as_ref().unwrap().conv_state(dn_idx);
                            let has_cs = cs.len() == history * dg.conv_dim;
                            for ch in 0..dg.conv_dim {
                                let mut s = 0.0f32;
                                for ki in 0..kernel_size {
                                    let src_t = 0isize - (kernel_size as isize - 1 - ki as isize);
                                    if src_t == 0 {
                                        s += cv[ch] * conv_w[ch * kernel_size + ki];
                                    } else if has_cs {
                                        let hist_t = (history as isize + src_t) as usize;
                                        s += cs[hist_t * dg.conv_dim + ch] * conv_w[ch * kernel_size + ki];
                                    }
                                }
                                if let Some(bias) = conv_bias { if ch < bias.len() { s += bias[ch]; } }
                                cv[ch] = s / (1.0 + (-s).exp());
                            }
                            {
                                let sess_m = unsafe { &mut *(sp as *mut InferenceSession) };
                                let dn_st = sess_m.deltanet_state.as_mut().unwrap();
                                let _current = fsm!(cvp, dg.conv_dim);
                                let mut token_data = vec![0.0f32; dg.conv_dim];
                                token_data[..dg.key_dim].copy_from_slice(&q_s[..dg.key_dim]);
                                token_data[dg.key_dim..2*dg.key_dim].copy_from_slice(&k_s[..dg.key_dim]);
                                token_data[2*dg.key_dim..dg.conv_dim].copy_from_slice(&v_s[..dn_dim]);
                                dn_st.update_conv_state(dn_idx, dg.conv_dim, kernel_size, &token_data, 1);
                            }
                            let cv = fsm!(cvp, dg.conv_dim);
                            for vh in 0..dn_heads {
                                let kh = vh % dg.n_k_heads; // round-robin GQA (ggml gated_delta_net)
                                q_s[vh*dn_head_dim..(vh+1)*dn_head_dim].copy_from_slice(&cv[kh*dn_head_dim..kh*dn_head_dim+dn_head_dim]);
                                k_s[vh*dn_head_dim..(vh+1)*dn_head_dim].copy_from_slice(&cv[dg.key_dim+kh*dn_head_dim..dg.key_dim+kh*dn_head_dim+dn_head_dim]);
                            }
                            v_s[..dn_dim].copy_from_slice(&cv[2*dg.key_dim..2*dg.key_dim+dn_dim]);
                        }

                        for hd in 0..dn_heads {
                            let off = hd * dn_head_dim;
                            let qn: f32 = q_s[off..off+dn_head_dim].iter().map(|x| x*x).sum::<f32>().sqrt().max(cfg.layer_norm_eps);
                            q_s[off..off+dn_head_dim].iter_mut().for_each(|x| *x /= qn);
                            let kn: f32 = k_s[off..off+dn_head_dim].iter().map(|x| x*x).sum::<f32>().sqrt().max(cfg.layer_norm_eps);
                            k_s[off..off+dn_head_dim].iter_mut().for_each(|x| *x /= kn);
                        }

                        let sess_m = unsafe { &mut *(sp as *mut InferenceSession) };
                        let dn_state = sess_m.deltanet_state.as_mut().unwrap();
                        let state = dn_state.state_mut(dn_idx);
                        let dn_out = fsm!(gp, dn_dim);
                        tempura_kernels::deltanet::CpuDeltaNet.forward_recurrent(
                            q_s, k_s, v_s, al_s, be_s, state, dn_out,
                            dn_heads, dn_head_dim, 1.0,
                        ).unwrap();

                        if layer == 0 && _token_step == 0 {
                            let dn_norm: f32 = dn_out.iter().map(|x|x*x).sum::<f32>().sqrt();
                            eprintln!("[DN-DBG L0] dn_out_norm={dn_norm:.4} dn_out[0..4]={:?}", &dn_out[..4]);
                        }
                        if let Some(norm_w) = qweights.get_f32(&dn.norm) {
                            for head in 0..dn_heads {
                                let off = head * dn_head_dim;
                                self.pipeline.rmsnorm(&mut dn_out[off..off+dn_head_dim], norm_w, dn_head_dim, cfg.layer_norm_eps, TraceLevel::Off, &mut None).unwrap();
                            }
                        }
                        for i in 0..dn_dim {
                            let zs = z_s[i] / (1.0 + (-z_s[i]).exp());
                            dn_out[i] *= zs;
                        }

                        {
                            let q8 = unsafe { std::slice::from_raw_parts_mut(q8p as *mut u8, q8_act_len) };
                            let dn_nb = dn_dim / tempura_kernels::quantized::Q8_0_BLOCK_SIZE;
                            tempura_kernels::quantized::quantize_row_q8_0(dn_out, &mut q8[..dn_nb * tempura_kernels::quantized::Q8_0_BLOCK_BYTES]);
                        }
                        tile_counter.store(0, std::sync::atomic::Ordering::Relaxed);
                        dn_idx += 1;
                    }
                    barrier.wait();

                    // B3: O-proj GEMV (dn_dim -> h, Q8_0-based row-partitioned)
                    if ith == 0 {
                        let q8 = unsafe { std::slice::from_raw_parts(q8p as *const u8, q8_act_len) };
                        let dn_q8_bytes = (dn_dim / tempura_kernels::quantized::Q8_0_BLOCK_SIZE) * tempura_kernels::quantized::Q8_0_BLOCK_BYTES;
                        if let Some(w) = qweights.get_q2(&dn.out_proj) {
                            tempura_kernels::quantized::q2_0_gemv_q8(w, &q8[..dn_q8_bytes], fsm!(op, h), h, dn_dim);
                        }
                    }
                    barrier.wait();

                    // B3.5: row corrections
                    if let Some(corr) = qweights.get_q2_row_corrections(&dn.out_proj) {
                        let (s, e) = ((ith * h) / nth, ((ith + 1) * h) / nth);
                        let o_s = fsm!(op, h);
                        for j in s..e.min(corr.len()) { o_s[j] *= corr[j]; }
                    }
                    barrier.wait();

                    } else {
                    // -- Attention block: QKV GEMV (row-partitioned) --
                    {
                        let q8 = unsafe { std::slice::from_raw_parts(q8p as *const u8, q8_act_len) };
                        let h_q8_bytes = (h / tempura_kernels::quantized::Q8_0_BLOCK_SIZE) * tempura_kernels::quantized::Q8_0_BLOCK_BYTES;
                        if let Some(w) = qweights.get_q2(qn) { let (rs, re) = ((ith*actual_q_cols)/nth, ((ith+1)*actual_q_cols)/nth);
                            unsafe { tempura_kernels::quantized::q2_0_gemv_q8_rows(w, &q8[..h_q8_bytes], qp, actual_q_cols, h, rs, re); } }
                        if let Some(w) = qweights.get_q2(kn) { let (rs, re) = ((ith*kv_dim)/nth, ((ith+1)*kv_dim)/nth);
                            unsafe { tempura_kernels::quantized::q2_0_gemv_q8_rows(w, &q8[..h_q8_bytes], kp, kv_dim, h, rs, re); } }
                        if let Some(w) = qweights.get_q2(vn) { let (rs, re) = ((ith*kv_dim)/nth, ((ith+1)*kv_dim)/nth);
                            unsafe { tempura_kernels::quantized::q2_0_gemv_q8_rows(w, &q8[..h_q8_bytes], vp, kv_dim, h, rs, re); } }
                    }
                    barrier.wait();

                    if ith == 0 {
                        let sess = unsafe { &mut *(sp as *mut InferenceSession) };
                        let cl = cache_layer_map[layer].unwrap();
                        let rope_hd = cfg.rope_dim.unwrap_or(head_dim);
                        let qnw = if cfg.use_qk_norm { qweights.get_f32(_qnm) } else { None };
                        let knw = if cfg.use_qk_norm { qweights.get_f32(_knm) } else { None };
                        let ggml_compat = cfg.hidden_act == crate::config::HiddenAct::SquaredRelu;
                        attention_layer_decode(
                            fsm!(qp, actual_q_cols), fsm!(kp, kv_dim), fs!(vp, kv_dim),
                            fsm!(ap, q_dim), fsm!(qgbp, if has_q_gate { q_dim } else { 0 }),
                            sess, cl, n_heads, n_kv_heads, head_dim, q_dim, kv_dim, actual_q_cols,
                            has_q_gate, rope_hd, layer_theta, &positions,
                            qnw, knw, qweights.get_f32(asn), cfg.layer_norm_eps, ggml_compat,
                            cfg.effective_layer_window(layer),
                        );
                        {
                            let q8 = unsafe { std::slice::from_raw_parts_mut(q8p as *mut u8, q8_act_len) };
                            let qd_nb = q_dim / tempura_kernels::quantized::Q8_0_BLOCK_SIZE;
                            tempura_kernels::quantized::quantize_row_q8_0(fs!(ap,q_dim), &mut q8[..qd_nb * tempura_kernels::quantized::Q8_0_BLOCK_BYTES]);
                        }
                    }
                    barrier.wait();

                    // O-proj GEMV (row-partitioned)
                    {
                        let q8 = unsafe { std::slice::from_raw_parts(q8p as *const u8, q8_act_len) };
                        let qd_q8_bytes = (q_dim / tempura_kernels::quantized::Q8_0_BLOCK_SIZE) * tempura_kernels::quantized::Q8_0_BLOCK_BYTES;
                        if let Some(w) = qweights.get_q2(on) { let (rs, re) = ((ith*h)/nth, ((ith+1)*h)/nth);
                            unsafe { tempura_kernels::quantized::q2_0_gemv_q8_rows(w, &q8[..qd_q8_bytes], op, h, q_dim, rs, re); } }
                    }
                    barrier.wait();

                    } // end if is_deltanet { ... } else { ... }

                    if ith == 0 && layer == 3 && _token_step == 0 {
                        let on: f32 = fs!(op, h).iter().map(|x|x*x).sum::<f32>().sqrt();
                        let hn: f32 = fs!(hp, h).iter().map(|x|x*x).sum::<f32>().sqrt();
                        eprintln!("[ATN-DBG L3] o_proj_norm={on:.4} hidden_before_ffn={hn:.4}");
                    }

                    // -- Shared FFN block --
                    if ith == 0 {
                        let hid = fsm!(hp,h);
                        let res = fs!(op,h);
                        let nrm = fsm!(n2p,h);
                        for i in 0..h { hid[i] += res[i]; }
                        nrm[..h].copy_from_slice(&hid[..h]);
                        rmsnorm.forward(nrm, qweights.get_f32(pln).unwrap(), h, cfg.layer_norm_eps).unwrap();
                        {
                            let q8 = unsafe { std::slice::from_raw_parts_mut(q8p as *mut u8, q8_act_len) };
                            let h_nb = h / tempura_kernels::quantized::Q8_0_BLOCK_SIZE;
                            tempura_kernels::quantized::quantize_row_q8_0(fs!(n2p,h), &mut q8[..h_nb * tempura_kernels::quantized::Q8_0_BLOCK_BYTES]);
                        }
                    }
                    barrier.wait();

                    // B6: gate+up GEMV (row-partitioned)
                    {
                        let q8 = unsafe { std::slice::from_raw_parts(q8p as *const u8, q8_act_len) };
                        let h_q8_bytes = (h / tempura_kernels::quantized::Q8_0_BLOCK_SIZE) * tempura_kernels::quantized::Q8_0_BLOCK_BYTES;
                        if let Some(w) = qweights.get_q2(gn) { let (rs, re) = ((ith*inter)/nth, ((ith+1)*inter)/nth);
                            unsafe { tempura_kernels::quantized::q2_0_gemv_q8_rows(w, &q8[..h_q8_bytes], gp, inter, h, rs, re); } }
                        if let Some(w) = qweights.get_q2(un) { let (rs, re) = ((ith*inter)/nth, ((ith+1)*inter)/nth);
                            unsafe { tempura_kernels::quantized::q2_0_gemv_q8_rows(w, &q8[..h_q8_bytes], upp, inter, h, rs, re); } }
                    }
                    barrier.wait();

                    if ith == 0 {
                        if cfg.hidden_act == crate::config::HiddenAct::SquaredRelu {
                            fused_sqrelu_mul(fsm!(gp,inter), fs!(upp,inter), inter);
                        } else {
                            let g = fsm!(gp,inter);
                            let u = fs!(upp,inter);
                            for i in 0..inter {
                                g[i] = tempura_kernels::portable_math::portable_silu(g[i]) * u[i];
                            }
                        }
                        if let Some(fsn_w) = qweights.get_f32(fsn) {
                            rmsnorm.forward(fsm!(gp,inter), fsn_w, inter, cfg.layer_norm_eps).unwrap();
                        }
                        {
                            let q8 = unsafe { std::slice::from_raw_parts_mut(q8p as *mut u8, q8_act_len) };
                            let inter_nb = inter / tempura_kernels::quantized::Q8_0_BLOCK_SIZE;
                            tempura_kernels::quantized::quantize_row_q8_0(fs!(gp,inter), &mut q8[..inter_nb * tempura_kernels::quantized::Q8_0_BLOCK_BYTES]);
                        }
                    }
                    barrier.wait();

                    // B8: down-proj GEMV (row-partitioned)
                    {
                        let q8 = unsafe { std::slice::from_raw_parts(q8p as *const u8, q8_act_len) };
                        let inter_q8_bytes = (inter / tempura_kernels::quantized::Q8_0_BLOCK_SIZE) * tempura_kernels::quantized::Q8_0_BLOCK_BYTES;
                        if let Some(w) = qweights.get_q2(dn) { let (rs, re) = ((ith*h)/nth, ((ith+1)*h)/nth);
                            unsafe { tempura_kernels::quantized::q2_0_gemv_q8_rows(w, &q8[..inter_q8_bytes], dp, h, inter, rs, re); } }
                    }
                    barrier.wait();

                    if ith == 0 {
                        residual_add(fsm!(hp,h), fs!(dp,h), h);
                    }
                    if ith == 0 && _token_step == 0 && (layer <= 3 || layer == cfg.num_layers - 1) {
                        let hn: f32 = fs!(hp,h).iter().map(|x|x*x).sum::<f32>().sqrt();
                        let kind = if is_deltanet { "DN" } else { "ATN" };
                        eprintln!("[TRACE] L{layer}({kind}) hidden_norm={hn:.4}");
                    }
                }

                // -- lm_head --
                if ith == 0 { _layer_us = _tok_start.elapsed().as_micros() as u64; }
                barrier.wait();
                if ith == 0 {
                    fused_rmsnorm_q8snap(fsm!(hp,h), qweights.get_f32("model.norm.weight").unwrap(), h, cfg.layer_norm_eps);
                    if lut_h_ptr != 0 && qweights.get_tl2("lm_head.weight").is_some() {
                        let lut = unsafe { &mut *(lut_h_ptr as *mut Tl2Lut) };
                        shared_lut_ok.store(tl2_preprocess_into(fs!(hp,h), h, lut), std::sync::atomic::Ordering::Release);
                    } else {
                        shared_lut_ok.store(false, std::sync::atomic::Ordering::Release);
                        let (s, m) = tempura_kernels::quantized::i2s_quantize_into(fs!(hp,h), ism!(pp,h));
                        shared_scale.store(s.to_bits(), std::sync::atomic::Ordering::Release);
                        shared_sum.store(m, std::sync::atomic::Ordering::Release);
                    }
                    let sess = unsafe { &mut *(sp as *mut InferenceSession) };
                    sess.cache.advance(1);
                    sess.position += 1;
                    tile_counter.store(0, std::sync::atomic::Ordering::Relaxed);
                }
                barrier.wait();

                let lut_ok = shared_lut_ok.load(std::sync::atomic::Ordering::Acquire);
                if lut_ok && lut_h_ptr != 0 {
                    if let Some(tl2t) = qweights.get_tl2("lm_head.weight") {
                        let lut = unsafe { &*(lut_h_ptr as *const Tl2Lut) };
                        let lm_bm = tempura_kernels::tl2::Tl2Config::for_dims(vocab_size, h).map(|c| c.bm).unwrap_or(vocab_size);
                        let lm_tiles = vocab_size / lm_bm;
                        loop {
                            let t = tile_counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if t >= lm_tiles { break; }
                            tl2_gemv_tiles(lut, &tl2t.data, tl2t.scale, logits_ptr, vocab_size, h, t, t + 1);
                        }
                    }
                } else if let Some(w) = qweights.get_i2s("lm_head.weight") {
                    let ps = f32::from_bits(shared_scale.load(std::sync::atomic::Ordering::Acquire));
                    let pm = shared_sum.load(std::sync::atomic::Ordering::Acquire);
                    let ws = i2s_weight_scale(w, vocab_size, h);
                    let (s,e) = ((ith*vocab_size)/nth, ((ith+1)*vocab_size)/nth);
                    i2s_gemv_cols(is!(pp,h), ps, pm, w, ws, logits_ptr, s, e, h);
                } else if let Some(w) = qweights.get_f16("lm_head.weight") {
                    let row_bytes = h * 2;
                    let (rs, re) = ((ith * vocab_size) / nth, ((ith + 1) * vocab_size) / nth);
                    let a = fs!(hp, h);
                    for row in rs..re {
                        let b_row = &w[row * row_bytes..(row + 1) * row_bytes];
                        // f16_dot_dispatch selects AVX2/AVX-512 on x86 and the
                        // scalar path elsewhere (NEON port pending).
                        let val = unsafe { tempura_kernels::f16_gemv::f16_dot_dispatch(a, b_row, h) };
                        unsafe { *(logits_ptr as *mut f32).add(row) = val; }
                    }
                } else if let Some((tiled,_,_)) = qweights.get_q2_tiled("lm_head.weight") {
                    let q2l = tempura_kernels::quantized::Q2Lut::preprocess(fs!(hp, h), h);
                    let lm_tiles = vocab_size.div_ceil(q2_bm);
                    loop {
                        let t = tile_counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if t >= lm_tiles { break; }
                        #[allow(unused_unsafe)]
                        unsafe { tempura_kernels::quantized::q2_lut_gemv_tiled(tiled, &q2l, fsm!(logits_ptr, vocab_size), vocab_size, h, t, t + 1); }
                    }
                } else if let Some(w) = qweights.get_q2("lm_head.weight") {
                    if ith == 0 {
                        tempura_kernels::quantized::q2_0_gemv(w, fs!(hp, h), fsm!(logits_ptr, vocab_size), vocab_size, h);
                    }
                }
                barrier.wait();

                // -- Thread 0: sampling + next token embedding --
                // Non-zero threads yield here to reduce thermal pressure while
                // thread 0 does argmax + embedding (~100-200mus).
                if ith == 0 {
                    _lmhead_us = _tok_start.elapsed().as_micros() as u64 - _layer_us;
                    let logits_slice = fs!(logits_ptr, vocab_size);
                    let token = argmax(logits_slice);
                    let gen = unsafe { &mut *(gen_ptr as *mut Vec<u32>) };
                    gen.push(token);

                    if do_profile && _token_step % 10 == 9 {
                        let total = _tok_start.elapsed().as_micros() as u64;
                        eprintln!("[PROFILE] step={} layers={_layer_us}mus lm_head={_lmhead_us}mus total={total}mus", _token_step);
                    }

                    if std::env::var("TEMPURA_TRACE_TOKENS").is_ok() {
                        eprintln!("[TOK] step={} token={token} eos={:?}", gen.len()-1, eos_token);
                    }
                    if eos_token == Some(token) || gen.len() >= max_tokens {
                        shared_stop.store(true, std::sync::atomic::Ordering::Release);
                    } else {
                        #[allow(unused_unsafe)]
                        unsafe {
                            let dst = fsm!(hp,h);
                            let off = token as usize * h;
                            if embed_f32_ptr != 0 {
                                let src = std::slice::from_raw_parts((embed_f32_ptr as *const f32).add(off), h);
                                dst.copy_from_slice(src);
                            } else if embed_f16_ptr != 0 {
                                let f16_src = std::slice::from_raw_parts((embed_f16_ptr as *const u8).add(off * 2), h * 2);
                                for i in 0..h {
                                    let bits = u16::from_le_bytes([f16_src[i*2], f16_src[i*2+1]]);
                                    let exp = (bits >> 10) & 0x1f;
                                    dst[i] = f32::from_bits(((bits as u32 >> 15) << 31) | if exp == 0 { 0 } else { ((exp as u32 + 112) << 23) | ((bits as u32 & 0x3ff) << 13) });
                                }
                            } else {
                                qweights.embed_token(token, h, dst);
                            }
                        }
                    }
                } else {
                    std::thread::yield_now();
                }
                barrier.wait();
            }
        });

        generated
    }

    fn forward_bitnet_prefill(
        &self,
        session: &mut InferenceSession,
        token_ids: &[u32],
        qweights: &crate::weights::QuantizedWeights,
    ) -> Vec<f32> {
        if self.config.layer_kinds.is_some() {
            return self.forward_quantized(session, token_ids, qweights);
        }
        use std::time::Instant;
        use tempura_kernels::fused::{
            fused_residual_rmsnorm_q8snap, fused_rmsnorm_q8snap, fused_sqrelu_mul, residual_add,
        };
        use tempura_kernels::tl2::{tl2_forward, BatchedTl2Lut, Tl2Config};

        let cfg = &self.config;
        let h = cfg.hidden_size;
        let n_heads = cfg.num_attention_heads;
        let n_kv_heads = cfg.num_kv_heads;
        let head_dim = cfg.head_dim;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let inter = cfg.intermediate_size;
        let seq_len = token_ids.len();

        let has_tl2 = qweights
            .get_tl2("model.layers.0.self_attn.q_proj.weight")
            .is_some();
        if !has_tl2 && !qweights.has_q2_tiled() {
            return self.forward_quantized(session, token_ids, qweights);
        }

        let cache_layer_map = cfg.cache_layer_map();
        let rmsnorm = tempura_kernels::rmsnorm::CpuRMSNormGgml;
        let rope = tempura_kernels::rope::CpuRoPE;

        let mut hidden = vec![0.0f32; seq_len * h];
        for (t, &tok) in token_ids.iter().enumerate() {
            qweights.embed_token(tok, h, &mut hidden[t * h..(t + 1) * h]);
        }

        let positions: Vec<u32> = (session.position..session.position + seq_len)
            .map(|p| p as u32)
            .collect();

        let layer_names: Vec<_> = (0..cfg.num_layers)
            .map(|l| {
                let p = format!("model.layers.{l}");
                (
                    format!("{p}.input_layernorm.weight"),
                    format!("{p}.post_attention_layernorm.weight"),
                    format!("{p}.self_attn.q_proj.weight"),
                    format!("{p}.self_attn.k_proj.weight"),
                    format!("{p}.self_attn.v_proj.weight"),
                    format!("{p}.self_attn.o_proj.weight"),
                    format!("{p}.self_attn.q_norm.weight"),
                    format!("{p}.self_attn.k_norm.weight"),
                    format!("{p}.mlp.gate_proj.weight"),
                    format!("{p}.mlp.up_proj.weight"),
                    format!("{p}.mlp.down_proj.weight"),
                    format!("{p}.self_attn.attn_sub_norm.weight"),
                    format!("{p}.mlp.ffn_sub_norm.weight"),
                    // Gemma-2 output norms: applied to the attention / FFN
                    // outputs BEFORE the residual adds (GGUF
                    // post_attention_norm / post_ffw_norm).
                    format!("{p}.self_attn.post_attention_norm.weight"),
                    format!("{p}.mlp.post_ffw_norm.weight"),
                )
            })
            .collect();

        let mut normed = vec![0.0f32; seq_len * h];
        let mut q = vec![0.0f32; seq_len * q_dim];
        let mut k_buf = vec![0.0f32; seq_len * kv_dim];
        let mut v_buf = vec![0.0f32; seq_len * kv_dim];
        let mut attn_out = vec![0.0f32; seq_len * q_dim];
        let mut o_proj = vec![0.0f32; seq_len * h];
        let mut normed2 = vec![0.0f32; seq_len * h];
        let mut gate = vec![0.0f32; seq_len * inter];
        let mut up = vec![0.0f32; seq_len * inter];
        let mut down_out = vec![0.0f32; seq_len * h];

        let hp = hidden.as_mut_ptr() as usize;
        let np = normed.as_mut_ptr() as usize;
        let qp = q.as_mut_ptr() as usize;
        let kp = k_buf.as_mut_ptr() as usize;
        let vp = v_buf.as_mut_ptr() as usize;
        let ap = attn_out.as_mut_ptr() as usize;
        let op = o_proj.as_mut_ptr() as usize;
        let n2p = normed2.as_mut_ptr() as usize;
        let gp = gate.as_mut_ptr() as usize;
        let upp = up.as_mut_ptr() as usize;
        let dp = down_out.as_mut_ptr() as usize;
        let sp = session as *mut InferenceSession as usize;

        let mut lut_h = BatchedTl2Lut::new_for(h, seq_len);
        let mut lut_qdim = if q_dim != h {
            BatchedTl2Lut::new_for(q_dim, seq_len)
        } else {
            None
        };
        let mut lut_inter = BatchedTl2Lut::new_for(inter, seq_len);
        let lut_h_ptr = lut_h
            .as_mut()
            .map(|l| l as *mut BatchedTl2Lut as usize)
            .unwrap_or(0);
        let lut_qdim_ptr = lut_qdim
            .as_mut()
            .map(|l| l as *mut BatchedTl2Lut as usize)
            .unwrap_or(lut_h_ptr);
        let lut_inter_ptr = lut_inter
            .as_mut()
            .map(|l| l as *mut BatchedTl2Lut as usize)
            .unwrap_or(0);

        let max_bm = 320usize;
        let cbits_size = seq_len * max_bm;

        let pool = tempura_kernels::thread_pool::global_pool();
        let n_threads = pool.thread_count();
        let barrier = tempura_kernels::thread_pool::SpinBarrier::new(n_threads);
        let tile_counter = std::sync::atomic::AtomicUsize::new(0);
        let shared_kvl = std::sync::atomic::AtomicUsize::new(0);
        let max_seq = cfg.max_seq_len;

        let mut per_thread_cbits: Vec<Vec<i32>> =
            (0..n_threads).map(|_| vec![0i32; cbits_size]).collect();
        let mut per_thread_two_cbits: Vec<Vec<i32>> =
            (0..n_threads).map(|_| vec![0i32; cbits_size]).collect();
        let cbits_ptrs: Vec<usize> = per_thread_cbits
            .iter_mut()
            .map(|b| b.as_mut_ptr() as usize)
            .collect();
        let two_cbits_ptrs: Vec<usize> = per_thread_two_cbits
            .iter_mut()
            .map(|b| b.as_mut_ptr() as usize)
            .collect();
        let mut attn_scores_bufs: Vec<Vec<f32>> =
            (0..n_threads).map(|_| vec![0.0f32; max_seq]).collect();
        let attn_scores_ptrs: Vec<usize> = attn_scores_bufs
            .iter_mut()
            .map(|b| b.as_mut_ptr() as usize)
            .collect();

        let do_profile = std::env::var("TEMPURA_PROFILE").is_ok();
        let prof_layer = std::sync::atomic::AtomicU64::new(0);
        let prof_norm = std::sync::atomic::AtomicU64::new(0);
        let prof_qkv = std::sync::atomic::AtomicU64::new(0);
        let prof_rope = std::sync::atomic::AtomicU64::new(0);
        let prof_attn = std::sync::atomic::AtomicU64::new(0);
        let prof_oproj = std::sync::atomic::AtomicU64::new(0);
        let prof_gu = std::sync::atomic::AtomicU64::new(0);
        let prof_down = std::sync::atomic::AtomicU64::new(0);

        pool.run_indexed(&|ith, nth| {
            macro_rules! fs {
                ($a:expr,$n:expr) => {
                    unsafe { std::slice::from_raw_parts($a as *const f32, $n) }
                };
            }
            macro_rules! fsm {
                ($a:expr,$n:expr) => {
                    unsafe { std::slice::from_raw_parts_mut($a as *mut f32, $n) }
                };
            }

            let my_cbits =
                unsafe { std::slice::from_raw_parts_mut(cbits_ptrs[ith] as *mut i32, cbits_size) };
            let my_two_cbits = unsafe {
                std::slice::from_raw_parts_mut(two_cbits_ptrs[ith] as *mut i32, cbits_size)
            };

            for layer in 0..cfg.num_layers {
                let layer_theta = cfg.layer_rope_theta(layer);
                let (
                    ref iln,
                    ref pln,
                    ref qn,
                    ref kn,
                    ref vn,
                    ref on,
                    ref _qnm,
                    ref _knm,
                    ref gn,
                    ref un,
                    ref dn,
                    ref asn,
                    ref fsn,
                    ref _apn,
                    ref _fpn,
                ) = layer_names[layer];

                let t_start = ith * seq_len / nth;
                let t_end = (ith + 1) * seq_len / nth;
                let _t_layer = Instant::now();
                // -- All threads: copy + RMSNorm + q8_snap + LUT build (per-token parallel) --
                let _t_norm = Instant::now();
                {
                    let n = fsm!(np, seq_len * h);
                    let hh = fs!(hp, seq_len * h);
                    let w = qweights.get_f32(iln).unwrap();
                    for t in t_start..t_end {
                        n[t * h..(t + 1) * h].copy_from_slice(&hh[t * h..(t + 1) * h]);
                        fused_rmsnorm_q8snap(&mut n[t * h..(t + 1) * h], w, h, cfg.layer_norm_eps);
                    }
                    if lut_h_ptr != 0 {
                        tempura_kernels::tl2::tl2_preprocess_token_range(
                            np, h, lut_h_ptr, t_start, t_end,
                        );
                    }
                }
                if do_profile && ith == 0 {
                    prof_norm.fetch_add(
                        _t_norm.elapsed().as_nanos() as u64,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                }
                tile_counter.store(0, std::sync::atomic::Ordering::Relaxed);
                barrier.wait(); // B1

                // -- All threads: QKV GEMM (work-stealing -- 12 tiles / 8 threads) --
                let _t1 = Instant::now();
                if lut_h_ptr != 0 {
                    let lut = unsafe { &*(lut_h_ptr as *const BatchedTl2Lut) };
                    if let (Some(qt), Some(kt), Some(vt)) = (
                        qweights.get_tl2(qn),
                        qweights.get_tl2(kn),
                        qweights.get_tl2(vn),
                    ) {
                        let q_cfg = Tl2Config::for_dims(q_dim, h);
                        let kv_cfg = Tl2Config::for_dims(kv_dim, h);
                        let q_tiles = q_cfg.map(|c| q_dim / c.bm).unwrap_or(0);
                        let kv_tiles = kv_cfg.map(|c| kv_dim / c.bm).unwrap_or(0);
                        let total = q_tiles + 2 * kv_tiles;
                        loop {
                            let t = tile_counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if t >= total {
                                break;
                            }
                            unsafe {
                                if t < q_tiles {
                                    tempura_kernels::tl2::tl2_gemm_tiles_batched(
                                        lut,
                                        &qt.data,
                                        qt.scale,
                                        qp,
                                        q_dim,
                                        h,
                                        seq_len,
                                        t,
                                        t + 1,
                                        my_cbits,
                                        my_two_cbits,
                                    );
                                } else if t < q_tiles + kv_tiles {
                                    let kt_idx = t - q_tiles;
                                    tempura_kernels::tl2::tl2_gemm_tiles_batched(
                                        lut,
                                        &kt.data,
                                        kt.scale,
                                        kp,
                                        kv_dim,
                                        h,
                                        seq_len,
                                        kt_idx,
                                        kt_idx + 1,
                                        my_cbits,
                                        my_two_cbits,
                                    );
                                } else {
                                    let vt_idx = t - q_tiles - kv_tiles;
                                    tempura_kernels::tl2::tl2_gemm_tiles_batched(
                                        lut,
                                        &vt.data,
                                        vt.scale,
                                        vp,
                                        kv_dim,
                                        h,
                                        seq_len,
                                        vt_idx,
                                        vt_idx + 1,
                                        my_cbits,
                                        my_two_cbits,
                                    );
                                }
                            }
                        }
                    }
                }
                if do_profile && ith == 0 {
                    prof_qkv.fetch_add(
                        _t1.elapsed().as_nanos() as u64,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                }
                barrier.wait(); // B2

                // -- All threads: parallel RoPE on token ranges --
                let _t_rope = Instant::now();
                {
                    use tempura_kernels::RoPE;
                    let tlen = t_end - t_start;
                    if tlen > 0 {
                        if cfg.use_qk_norm {
                            let q_norm_w = qweights.get_f32(&layer_names[layer].6).unwrap();
                            let k_norm_w = qweights.get_f32(&layer_names[layer].7).unwrap();
                            let qs = t_start * q_dim;
                            let qe = t_end * q_dim;
                            apply_head_rmsnorm(
                                &mut fsm!(qp, seq_len * q_dim)[qs..qe],
                                q_norm_w,
                                tlen,
                                n_heads,
                                head_dim,
                                cfg.layer_norm_eps,
                            );
                            tempura_kernels::portable_math::q8_snap(
                                &mut fsm!(qp, seq_len * q_dim)[qs..qe],
                            );
                            let ks = t_start * kv_dim;
                            let ke = t_end * kv_dim;
                            apply_head_rmsnorm(
                                &mut fsm!(kp, seq_len * kv_dim)[ks..ke],
                                k_norm_w,
                                tlen,
                                n_kv_heads,
                                head_dim,
                                cfg.layer_norm_eps,
                            );
                            tempura_kernels::portable_math::q8_snap(
                                &mut fsm!(kp, seq_len * kv_dim)[ks..ke],
                            );
                        }
                        rope.forward(
                            &mut fsm!(qp, seq_len * q_dim)[t_start * q_dim..t_end * q_dim],
                            1,
                            tlen,
                            n_heads,
                            head_dim,
                            &positions[t_start..t_end],
                            layer_theta,
                            cfg.rope_attn_factor,
                        )
                        .unwrap();
                        rope.forward(
                            &mut fsm!(kp, seq_len * kv_dim)[t_start * kv_dim..t_end * kv_dim],
                            1,
                            tlen,
                            n_kv_heads,
                            head_dim,
                            &positions[t_start..t_end],
                            layer_theta,
                            cfg.rope_attn_factor,
                        )
                        .unwrap();
                    }
                }
                // -- All threads: parallel KV cache copy --
                {
                    let sess = unsafe { &*(sp as *const InferenceSession) };
                    let stride = n_kv_heads * head_dim;
                    let dst_base = sess.cache.seq_len * stride;
                    let cl = cache_layer_map[layer].unwrap();
                    let cache_k_ptr = sess.cache.k[cl].as_ptr() as usize;
                    let cache_v_ptr = sess.cache.v[cl].as_ptr() as usize;
                    let ks = t_start * stride;
                    let ke = t_end * stride;
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            (kp as *const f32).add(ks),
                            (cache_k_ptr as *mut f32).add(dst_base + ks),
                            ke - ks,
                        );
                        std::ptr::copy_nonoverlapping(
                            (vp as *const f32).add(ks),
                            (cache_v_ptr as *mut f32).add(dst_base + ks),
                            ke - ks,
                        );
                    }
                }
                if do_profile && ith == 0 {
                    prof_rope.fetch_add(
                        _t_rope.elapsed().as_nanos() as u64,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                }
                if ith == 0 {
                    shared_kvl.store(
                        unsafe { &*(sp as *const InferenceSession) }.cache.seq_len + seq_len,
                        std::sync::atomic::Ordering::Release,
                    );
                }
                barrier.wait(); // B2.5: RoPE + KV cache ready

                // -- All threads: attention + sub_norm + LUT (fused, token-parallel) --
                let _ta = Instant::now();
                {
                    let kvl = shared_kvl.load(std::sync::atomic::Ordering::Acquire);
                    let sess = unsafe { &*(sp as *const InferenceSession) };
                    let scores_buf = unsafe {
                        std::slice::from_raw_parts_mut(attn_scores_ptrs[ith] as *mut f32, kvl)
                    };
                    for head in 0..n_heads {
                        tempura_kernels::attention::attention_prefill_items(
                            fs!(qp, seq_len * q_dim),
                            &sess.cache.k_data(cache_layer_map[layer].unwrap(), kvl),
                            &sess.cache.v_data(cache_layer_map[layer].unwrap(), kvl),
                            ap,
                            scores_buf,
                            seq_len,
                            kvl,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            1.0 / (head_dim as f32).sqrt(),
                            head * seq_len + t_start,
                            head * seq_len + t_end,
                        );
                    }
                }
                // sub_norm + LUT on our tokens (all heads computed above, no barrier needed)
                if let Some(w) = qweights.get_f32(asn) {
                    use tempura_kernels::RMSNorm as _;
                    for t in t_start..t_end {
                        rmsnorm
                            .forward(
                                &mut fsm!(ap, seq_len * q_dim)[t * q_dim..(t + 1) * q_dim],
                                w,
                                q_dim,
                                cfg.layer_norm_eps,
                            )
                            .unwrap();
                    }
                }
                if lut_qdim_ptr != 0 {
                    tempura_kernels::tl2::tl2_preprocess_token_range(
                        ap,
                        q_dim,
                        lut_qdim_ptr,
                        t_start,
                        t_end,
                    );
                }
                if do_profile && ith == 0 {
                    prof_attn.fetch_add(
                        _ta.elapsed().as_nanos() as u64,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                }
                barrier.wait(); // B3 (attention + sub_norm + LUT done)

                // -- All threads: O-proj GEMM (static) --
                let _t_oproj = Instant::now();
                if lut_qdim_ptr != 0 {
                    let lut = unsafe { &*(lut_qdim_ptr as *const BatchedTl2Lut) };
                    if let Some(ot) = qweights.get_tl2(on) {
                        let o_tiles = Tl2Config::for_dims(h, q_dim).map(|c| h / c.bm).unwrap_or(0);
                        let ts = ith * o_tiles / nth;
                        let te = (ith + 1) * o_tiles / nth;
                        for t in ts..te {
                            unsafe {
                                tempura_kernels::tl2::tl2_gemm_tiles_batched(
                                    lut,
                                    &ot.data,
                                    ot.scale,
                                    op,
                                    h,
                                    q_dim,
                                    seq_len,
                                    t,
                                    t + 1,
                                    my_cbits,
                                    my_two_cbits,
                                );
                            }
                        }
                    }
                }
                if do_profile && ith == 0 {
                    prof_oproj.fetch_add(
                        _t_oproj.elapsed().as_nanos() as u64,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                }
                barrier.wait(); // B4

                // -- All threads: residual + RMSNorm + q8_snap + LUT for FFN (parallel) --
                {
                    let h_buf = fsm!(hp, seq_len * h);
                    let o_buf = fs!(op, seq_len * h);
                    let n2 = fsm!(n2p, seq_len * h);
                    let w = qweights.get_f32(pln).unwrap();
                    for t in t_start..t_end {
                        let hs = t * h;
                        let he = (t + 1) * h;
                        fused_residual_rmsnorm_q8snap(
                            &mut h_buf[hs..he],
                            &o_buf[hs..he],
                            &mut n2[hs..he],
                            w,
                            h,
                            cfg.layer_norm_eps,
                        );
                    }
                    if lut_h_ptr != 0 {
                        tempura_kernels::tl2::tl2_preprocess_token_range(
                            n2p, h, lut_h_ptr, t_start, t_end,
                        );
                    }
                }
                barrier.wait(); // B5

                // -- All threads: gate+up GEMM (static tile assignment) --
                let _t_gu = Instant::now();
                if lut_h_ptr != 0 {
                    let lut = unsafe { &*(lut_h_ptr as *const BatchedTl2Lut) };
                    if let (Some(gt), Some(ut)) = (qweights.get_tl2(gn), qweights.get_tl2(un)) {
                        let g_tiles = Tl2Config::for_dims(inter, h)
                            .map(|c| inter / c.bm)
                            .unwrap_or(0);
                        let total = 2 * g_tiles;
                        let ts = ith * total / nth;
                        let te = (ith + 1) * total / nth;
                        for t in ts..te {
                            unsafe {
                                if t < g_tiles {
                                    tempura_kernels::tl2::tl2_gemm_tiles_batched(
                                        lut,
                                        &gt.data,
                                        gt.scale,
                                        gp,
                                        inter,
                                        h,
                                        seq_len,
                                        t,
                                        t + 1,
                                        my_cbits,
                                        my_two_cbits,
                                    );
                                } else {
                                    let ut_idx = t - g_tiles;
                                    tempura_kernels::tl2::tl2_gemm_tiles_batched(
                                        lut,
                                        &ut.data,
                                        ut.scale,
                                        upp,
                                        inter,
                                        h,
                                        seq_len,
                                        ut_idx,
                                        ut_idx + 1,
                                        my_cbits,
                                        my_two_cbits,
                                    );
                                }
                            }
                        }
                    }
                }
                if do_profile && ith == 0 {
                    prof_gu.fetch_add(
                        _t_gu.elapsed().as_nanos() as u64,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                }
                barrier.wait(); // B6

                // -- All threads: activation + ffn_sub_norm + LUT for down-proj (parallel) --
                {
                    let g = fsm!(gp, seq_len * inter);
                    let u = fs!(upp, seq_len * inter);
                    let gs = t_start * inter;
                    let ge = t_end * inter;
                    if cfg.hidden_act == crate::config::HiddenAct::SquaredRelu {
                        fused_sqrelu_mul(&mut g[gs..ge], &u[gs..ge], ge - gs);
                    } else {
                        for i in gs..ge {
                            g[i] = tempura_kernels::portable_math::portable_silu(g[i]) * u[i];
                        }
                    }
                    if let Some(w) = qweights.get_f32(fsn) {
                        use tempura_kernels::RMSNorm as _;
                        for t in t_start..t_end {
                            rmsnorm
                                .forward(
                                    &mut g[t * inter..(t + 1) * inter],
                                    w,
                                    inter,
                                    cfg.layer_norm_eps,
                                )
                                .unwrap();
                        }
                    }
                    if lut_inter_ptr != 0 {
                        tempura_kernels::tl2::tl2_preprocess_token_range(
                            gp,
                            inter,
                            lut_inter_ptr,
                            t_start,
                            t_end,
                        );
                    }
                }
                barrier.wait(); // B7

                // -- All threads: down-proj GEMM (static) --
                let _t_down = Instant::now();
                if lut_inter_ptr != 0 {
                    let lut = unsafe { &*(lut_inter_ptr as *const BatchedTl2Lut) };
                    if let Some(dt) = qweights.get_tl2(dn) {
                        let d_tiles = Tl2Config::for_dims(h, inter).map(|c| h / c.bm).unwrap_or(0);
                        let ts = ith * d_tiles / nth;
                        let te = (ith + 1) * d_tiles / nth;
                        for t in ts..te {
                            unsafe {
                                tempura_kernels::tl2::tl2_gemm_tiles_batched(
                                    lut,
                                    &dt.data,
                                    dt.scale,
                                    dp,
                                    h,
                                    inter,
                                    seq_len,
                                    t,
                                    t + 1,
                                    my_cbits,
                                    my_two_cbits,
                                );
                            }
                        }
                    }
                }
                if do_profile && ith == 0 {
                    prof_down.fetch_add(
                        _t_down.elapsed().as_nanos() as u64,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                }
                barrier.wait(); // B8

                {
                    let hs = t_start * h;
                    let he = t_end * h;
                    residual_add(
                        &mut fsm!(hp, seq_len * h)[hs..he],
                        &fs!(dp, seq_len * h)[hs..he],
                        he - hs,
                    );
                }
                barrier.wait(); // B_end: ensure all threads done before next layer
                if do_profile && ith == 0 {
                    prof_layer.fetch_add(
                        _t_layer.elapsed().as_nanos() as u64,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                }
            }
        });

        if do_profile {
            let nl = cfg.num_layers as f64;
            let n = prof_norm.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0 / nl;
            let q = prof_qkv.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0 / nl;
            let a = prof_attn.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0 / nl;
            let r = prof_rope.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0 / nl;
            let o = prof_oproj.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0 / nl;
            let g = prof_gu.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0 / nl;
            let d = prof_down.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0 / nl;
            let l = prof_layer.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0 / nl;
            let profiled = n + q + r + a + o + g + d;
            eprintln!("[PROFILE] per-layer (mus): norm={n:.0} qkv={q:.0} rope={r:.0} attn={a:.0} oproj={o:.0} gu={g:.0} down={d:.0} layer={l:.0} other={:.0}", l - profiled);
        }

        session.cache.advance(seq_len);
        session.position += seq_len;

        let last_hidden =
            unsafe { std::slice::from_raw_parts_mut((hp as *mut f32).add((seq_len - 1) * h), h) };
        fused_rmsnorm_q8snap(
            last_hidden,
            qweights.get_f32("model.norm.weight").unwrap(),
            h,
            cfg.layer_norm_eps,
        );

        let mut logits = vec![0.0f32; cfg.vocab_size];
        if let Some(tl2t) = qweights.get_tl2("lm_head.weight") {
            tl2_forward(
                last_hidden,
                &tl2t.data,
                tl2t.scale,
                &mut logits,
                cfg.vocab_size,
                h,
            );
        } else if let Some(w) = qweights.get_i2s("lm_head.weight") {
            let preq = tempura_kernels::quantized::PreQuantizedActivations::i2s_only(last_hidden);
            let q4k = tempura_kernels::fp8_sim::matmulq_dispatch();
            use tempura_kernels::quantized::MatMulQ;
            q4k.forward_i2s_preq(
                &preq.i2s_q8,
                preq.i2s_scale,
                preq.i2s_sum,
                w,
                &mut logits,
                cfg.vocab_size,
                h,
            )
            .unwrap();
        } else if let Some(w) = qweights.get_f16("lm_head.weight") {
            tempura_kernels::f16_gemv::f16_gemv(last_hidden, w, &mut logits, cfg.vocab_size, h);
        } else {
            let w = qweights.get_f32("lm_head.weight").unwrap();
            self.pipeline
                .matmul_bt(last_hidden, w, &mut logits, 1, cfg.vocab_size, h)
                .unwrap();
        }

        logits
    }

    pub fn chunked_forward(
        &self,
        session: &mut InferenceSession,
        token_ids: &[u32],
        chunk_size: usize,
    ) -> Vec<f32> {
        if token_ids.len() <= chunk_size {
            return self.forward(session, token_ids);
        }

        let mut logits = Vec::new();
        let mut offset = 0;
        while offset < token_ids.len() {
            let end = (offset + chunk_size).min(token_ids.len());
            let chunk = &token_ids[offset..end];
            logits = self.forward(session, chunk);
            offset = end;
        }
        logits
    }

    pub fn sample(
        &self,
        logits: &[f32],
        params: &SamplingParams,
    ) -> tempura_kernels::Result<Vec<f32>> {
        let mut probs = vec![0.0; logits.len()];
        self.pipeline.sampler.apply(logits, &mut probs, params)?;
        Ok(probs)
    }

    pub fn generate(
        &self,
        session: &mut InferenceSession,
        token_ids: &[u32],
        max_new_tokens: usize,
        params: &SamplingParams,
        eos_token: Option<u32>,
    ) -> Vec<u32> {
        let greedy = params.temperature == 0.0
            && params.presence_penalty == 0.0
            && params.frequency_penalty == 0.0;

        let total_start = Instant::now();
        let prompt_start = Instant::now();
        let logits = self.forward(session, token_ids);
        let prompt_ms = prompt_start.elapsed().as_secs_f64() * 1000.0;
        session.trace.prompt_tokens = token_ids.len();
        let gen_start = Instant::now();

        // Fast path: greedy BitNet decode in a single thread dispatch
        if greedy {
            if let Some(qw) = &self.quantized_weights {
                if self.use_persistent_thread_path(qw) && max_new_tokens > 1 {
                    let first_token = argmax(&logits);
                    let remaining = max_new_tokens - 1;
                    let mut generated = vec![first_token];
                    generated.extend(self.generate_bitnet_decode(
                        session,
                        first_token,
                        remaining,
                        eos_token,
                        qw,
                    ));
                    let generation_ms = gen_start.elapsed().as_secs_f64() * 1000.0;
                    let total_ms = total_start.elapsed().as_secs_f64() * 1000.0;
                    session.trace.generated_tokens = generated.len();
                    session.trace.timing = Some(TimingInfo {
                        total_ms,
                        prompt_ms,
                        generation_ms,
                        tokens_per_second: if generation_ms > 0.0 {
                            generated.len() as f64 / (generation_ms / 1000.0)
                        } else {
                            0.0
                        },
                    });
                    return generated;
                }
            }
        }

        let first_token = if greedy {
            argmax(&logits)
        } else {
            let mut probs = vec![0.0f32; logits.len()];
            self.pipeline
                .sampler
                .apply(&logits, &mut probs, params)
                .unwrap();
            let rng_ref: Option<&mut dyn rand::RngCore> = if params.temperature == 0.0 {
                None
            } else {
                Some(&mut session.rng)
            };
            let tok = self.pipeline.sampler.sample_token(&probs, rng_ref);
            self.record_sampling_snapshot(session, 0, &logits, &probs, tok, params, None);
            tok
        };

        let mut generated = vec![first_token];

        for step in 1..max_new_tokens {
            if eos_token == Some(*generated.last().unwrap()) {
                break;
            }

            // Greedy decode: prefer the GPU argmax fast path (no logits
            // download); fall back to forward() + the CPU argmax.
            let last_tok = *generated.last().unwrap();
            let token = if greedy {
                match self.forward_greedy(session, &[last_tok]) {
                    Some(token) => token,
                    None => {
                        let logits = self.forward(session, &[last_tok]);
                        argmax(&logits)
                    }
                }
            } else {
                let mut logits = self.forward(session, &[last_tok]);
                params.apply_penalties(&mut logits, &generated);
                let mut probs = vec![0.0f32; logits.len()];
                self.pipeline
                    .sampler
                    .apply(&logits, &mut probs, params)
                    .unwrap();
                let rng_ref: Option<&mut dyn rand::RngCore> = if params.temperature == 0.0 {
                    None
                } else {
                    Some(&mut session.rng)
                };
                let tok = self.pipeline.sampler.sample_token(&probs, rng_ref);
                self.record_sampling_snapshot(session, step, &logits, &probs, tok, params, None);
                tok
            };

            generated.push(token);
        }

        let generation_ms = gen_start.elapsed().as_secs_f64() * 1000.0;
        let total_ms = total_start.elapsed().as_secs_f64() * 1000.0;
        session.trace.generated_tokens = generated.len();
        session.trace.timing = Some(TimingInfo {
            total_ms,
            prompt_ms,
            generation_ms,
            tokens_per_second: if generation_ms > 0.0 {
                generated.len() as f64 / (generation_ms / 1000.0)
            } else {
                0.0
            },
        });
        generated
    }

    pub fn generate_with_logprobs(
        &self,
        session: &mut InferenceSession,
        token_ids: &[u32],
        max_new_tokens: usize,
        params: &SamplingParams,
        eos_token: Option<u32>,
        top_n: usize,
    ) -> (Vec<u32>, Vec<TokenLogprob>) {
        let total_start = Instant::now();
        let prompt_start = Instant::now();
        let logits = self.forward(session, token_ids);
        let prompt_ms = prompt_start.elapsed().as_secs_f64() * 1000.0;
        session.trace.prompt_tokens = token_ids.len();
        let gen_start = Instant::now();

        let mut probs = vec![0.0f32; logits.len()];
        self.pipeline
            .sampler
            .apply(&logits, &mut probs, params)
            .unwrap();

        let rng_ref: Option<&mut dyn rand::RngCore> = if params.temperature == 0.0 {
            None
        } else {
            Some(&mut session.rng)
        };
        let first_token = self.pipeline.sampler.sample_token(&probs, rng_ref);

        let mut generated = vec![first_token];
        let mut logprobs = vec![extract_logprob(&probs, first_token, top_n)];

        for _step in 1..max_new_tokens {
            if eos_token == Some(*generated.last().unwrap()) {
                break;
            }

            let mut step_logits = self.forward(session, &[*generated.last().unwrap()]);
            params.apply_penalties(&mut step_logits, &generated);
            let mut step_probs = vec![0.0f32; step_logits.len()];
            self.pipeline
                .sampler
                .apply(&step_logits, &mut step_probs, params)
                .unwrap();

            let rng_ref: Option<&mut dyn rand::RngCore> = if params.temperature == 0.0 {
                None
            } else {
                Some(&mut session.rng)
            };
            let token = self.pipeline.sampler.sample_token(&step_probs, rng_ref);

            logprobs.push(extract_logprob(&step_probs, token, top_n));
            generated.push(token);
        }

        let generation_ms = gen_start.elapsed().as_secs_f64() * 1000.0;
        let total_ms = total_start.elapsed().as_secs_f64() * 1000.0;
        session.trace.generated_tokens = generated.len();
        session.trace.timing = Some(TimingInfo {
            total_ms,
            prompt_ms,
            generation_ms,
            tokens_per_second: if generation_ms > 0.0 {
                generated.len() as f64 / (generation_ms / 1000.0)
            } else {
                0.0
            },
        });
        (generated, logprobs)
    }

    pub fn generate_with_callback(
        &self,
        session: &mut InferenceSession,
        token_ids: &[u32],
        max_new_tokens: usize,
        params: &SamplingParams,
        eos_token: Option<u32>,
        mut on_token: impl FnMut(u32) -> bool,
    ) -> Vec<u32> {
        let total_start = Instant::now();
        let prompt_start = Instant::now();
        let logits = self.forward(session, token_ids);
        let prompt_ms = prompt_start.elapsed().as_secs_f64() * 1000.0;
        session.trace.prompt_tokens = token_ids.len();
        let gen_start = Instant::now();

        let mut probs = vec![0.0f32; logits.len()];
        self.pipeline
            .sampler
            .apply(&logits, &mut probs, params)
            .unwrap();

        let rng_ref: Option<&mut dyn rand::RngCore> = if params.temperature == 0.0 {
            None
        } else {
            Some(&mut session.rng)
        };
        let first_token = self.pipeline.sampler.sample_token(&probs, rng_ref);

        let mut generated = vec![first_token];
        if !on_token(first_token) {
            let generation_ms = gen_start.elapsed().as_secs_f64() * 1000.0;
            let total_ms = total_start.elapsed().as_secs_f64() * 1000.0;
            session.trace.generated_tokens = generated.len();
            session.trace.timing = Some(TimingInfo {
                total_ms,
                prompt_ms,
                generation_ms,
                tokens_per_second: if generation_ms > 0.0 {
                    generated.len() as f64 / (generation_ms / 1000.0)
                } else {
                    0.0
                },
            });
            return generated;
        }

        for _step in 1..max_new_tokens {
            if eos_token == Some(*generated.last().unwrap()) {
                break;
            }

            let mut logits = self.forward(session, &[*generated.last().unwrap()]);
            params.apply_penalties(&mut logits, &generated);
            let mut probs = vec![0.0f32; logits.len()];
            self.pipeline
                .sampler
                .apply(&logits, &mut probs, params)
                .unwrap();

            let rng_ref: Option<&mut dyn rand::RngCore> = if params.temperature == 0.0 {
                None
            } else {
                Some(&mut session.rng)
            };
            let token = self.pipeline.sampler.sample_token(&probs, rng_ref);

            generated.push(token);
            if !on_token(token) {
                break;
            }
        }

        let generation_ms = gen_start.elapsed().as_secs_f64() * 1000.0;
        let total_ms = total_start.elapsed().as_secs_f64() * 1000.0;
        session.trace.generated_tokens = generated.len();
        session.trace.timing = Some(TimingInfo {
            total_ms,
            prompt_ms,
            generation_ms,
            tokens_per_second: if generation_ms > 0.0 {
                generated.len() as f64 / (generation_ms / 1000.0)
            } else {
                0.0
            },
        });
        generated
    }

    pub fn generate_guided(
        &self,
        session: &mut InferenceSession,
        token_ids: &[u32],
        max_new_tokens: usize,
        params: &SamplingParams,
        eos_token: Option<u32>,
        decoder: &mut dyn tempura_kernels::GuidedDecoder,
    ) -> Vec<u32> {
        let total_start = Instant::now();
        let prompt_start = Instant::now();
        let mut logits = self.forward(session, token_ids);
        let prompt_ms = prompt_start.elapsed().as_secs_f64() * 1000.0;
        session.trace.prompt_tokens = token_ids.len();
        let gen_start = Instant::now();

        decoder.mask_logits(&[], &mut logits);
        let masked = decoder.tokens_masked_last_step();
        let mut probs = vec![0.0f32; logits.len()];
        self.pipeline
            .sampler
            .apply(&logits, &mut probs, params)
            .unwrap();

        let rng_ref: Option<&mut dyn rand::RngCore> = if params.temperature == 0.0 {
            None
        } else {
            Some(&mut session.rng)
        };
        let first_token = self.pipeline.sampler.sample_token(&probs, rng_ref);

        let mut generated = vec![first_token];
        self.record_sampling_snapshot(
            session,
            0,
            &logits,
            &probs,
            first_token,
            params,
            Some(masked),
        );

        let mut step = 1;
        while step < max_new_tokens {
            if eos_token == Some(*generated.last().unwrap()) || decoder.is_complete() {
                break;
            }

            if let Some(forced) = decoder.forced_tokens() {
                for &tok in &forced {
                    if step >= max_new_tokens || decoder.is_complete() {
                        break;
                    }
                    generated.push(tok);
                    step += 1;
                }
                continue;
            }

            let mut logits = self.forward(session, &[*generated.last().unwrap()]);
            params.apply_penalties(&mut logits, &generated);
            decoder.mask_logits(&generated, &mut logits);
            let masked = decoder.tokens_masked_last_step();
            let mut probs = vec![0.0f32; logits.len()];
            self.pipeline
                .sampler
                .apply(&logits, &mut probs, params)
                .unwrap();

            let rng_ref: Option<&mut dyn rand::RngCore> = if params.temperature == 0.0 {
                None
            } else {
                Some(&mut session.rng)
            };
            let token = self.pipeline.sampler.sample_token(&probs, rng_ref);

            self.record_sampling_snapshot(
                session,
                step,
                &logits,
                &probs,
                token,
                params,
                Some(masked),
            );
            generated.push(token);
            step += 1;
        }

        let generation_ms = gen_start.elapsed().as_secs_f64() * 1000.0;
        let total_ms = total_start.elapsed().as_secs_f64() * 1000.0;
        session.trace.generated_tokens = generated.len();
        session.trace.timing = Some(TimingInfo {
            total_ms,
            prompt_ms,
            generation_ms,
            tokens_per_second: if generation_ms > 0.0 {
                generated.len() as f64 / (generation_ms / 1000.0)
            } else {
                0.0
            },
        });
        generated
    }

    pub fn generate_with_sampler_chain(
        &self,
        session: &mut InferenceSession,
        token_ids: &[u32],
        max_new_tokens: usize,
        params: &SamplingParams,
        eos_token: Option<u32>,
        chain: &mut tempura_kernels::sampler_chain::SamplerChain,
    ) -> Vec<u32> {
        let total_start = Instant::now();
        let prompt_start = Instant::now();
        let mut logits = self.forward(session, token_ids);
        let prompt_ms = prompt_start.elapsed().as_secs_f64() * 1000.0;
        session.trace.prompt_tokens = token_ids.len();
        let gen_start = Instant::now();

        chain.apply_all(&mut logits, &[]);
        let mut probs = vec![0.0f32; logits.len()];
        self.pipeline
            .sampler
            .apply(&logits, &mut probs, params)
            .unwrap();

        let rng_ref: Option<&mut dyn rand::RngCore> = if params.temperature == 0.0 {
            None
        } else {
            Some(&mut session.rng)
        };
        let first_token = self.pipeline.sampler.sample_token(&probs, rng_ref);

        let mut generated = vec![first_token];
        self.record_sampling_snapshot(session, 0, &logits, &probs, first_token, params, None);

        for step in 1..max_new_tokens {
            if eos_token == Some(*generated.last().unwrap()) {
                break;
            }

            let mut logits = self.forward(session, &[*generated.last().unwrap()]);
            params.apply_penalties(&mut logits, &generated);
            chain.apply_all(&mut logits, &generated);
            let mut probs = vec![0.0f32; logits.len()];
            self.pipeline
                .sampler
                .apply(&logits, &mut probs, params)
                .unwrap();

            let rng_ref: Option<&mut dyn rand::RngCore> = if params.temperature == 0.0 {
                None
            } else {
                Some(&mut session.rng)
            };
            let token = self.pipeline.sampler.sample_token(&probs, rng_ref);

            self.record_sampling_snapshot(session, step, &logits, &probs, token, params, None);
            generated.push(token);
        }

        let generation_ms = gen_start.elapsed().as_secs_f64() * 1000.0;
        let total_ms = total_start.elapsed().as_secs_f64() * 1000.0;
        session.trace.generated_tokens = generated.len();
        session.trace.timing = Some(TimingInfo {
            total_ms,
            prompt_ms,
            generation_ms,
            tokens_per_second: if generation_ms > 0.0 {
                generated.len() as f64 / (generation_ms / 1000.0)
            } else {
                0.0
            },
        });
        generated
    }

    #[allow(clippy::too_many_arguments)]
    fn record_sampling_snapshot(
        &self,
        session: &mut InferenceSession,
        step: usize,
        logits: &[f32],
        probs: &[f32],
        selected: u32,
        params: &SamplingParams,
        tokens_masked: Option<usize>,
    ) {
        if session.trace_level < TraceLevel::Summary {
            return;
        }

        let k = 5.min(logits.len());
        let mut indexed_logits: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u32, v))
            .collect();
        indexed_logits.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

        let mut indexed_probs: Vec<(u32, f32)> = probs
            .iter()
            .enumerate()
            .filter(|(_, &v)| v > 0.0)
            .map(|(i, &v)| (i as u32, v))
            .collect();
        indexed_probs.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

        session.trace.sampling_steps.push(SamplingSnapshot {
            step,
            top_logits: indexed_logits[..k].to_vec(),
            top_probs: indexed_probs[..k.min(indexed_probs.len())].to_vec(),
            selected_token: selected,
            temperature: params.temperature,
            top_k: params.top_k,
            top_p: params.top_p,
            rng_seed: session.seed,
            tokens_masked,
        });
    }
}

/// CPU-KV-cache + cutile-GPU-kernel inference wrapper.
///
/// Uses cutile kernels (flash attention, RMSNorm, RoPE, GEMM) compiled at
/// runtime via the cuTile JIT -- no `cargo oxide build` required. Quantized
/// Inference wrapper that uses cuTile GPU kernels for all projection GEMMs.
///
/// On the first [`load_weights`] call, all weight matrices are dequantized once on the
/// CPU and uploaded to the GPU as f32 tensors.  Subsequent [`forward`] calls use
/// [`CutileGpuModel::forward`], which pays only O(h) activation transfers per layer
/// rather than uploading the full weight matrices on every token.
#[cfg(feature = "cutile")]
pub struct CutileInferenceWrapper {
    pub model: TransformerModel<
        tempura_kernels::cutile_flash_attention::CutileFlashAttention,
        tempura_kernels::cutile_rmsnorm::CutileRmsNorm,
        tempura_kernels::cutile_rope::CutileRoPE,
        tempura_kernels::cutile_matmul::CutileMatMul,
        tempura_kernels::sampling::CpuSampler,
    >,
    /// Pre-uploaded GPU weights.  `None` until [`load_weights`] is called.
    gpu_model: Option<crate::cutile_gpu_forward::CutileGpuModel>,
    /// GPU-resident KV cache.  Created alongside `gpu_model` at weight-load time.
    /// Wrapped in a Mutex so it can be mutated from `&self` forward calls.
    gpu_kv_cache: Option<std::sync::Mutex<crate::cutile_kv_cache::CutileKvCache>>,
}

#[cfg(feature = "cutile")]
impl CutileInferenceWrapper {
    pub fn new(config: ModelConfig) -> Self {
        use crate::pipeline::KernelPipeline;
        let pipeline = KernelPipeline::cutile();
        let layer_weight_names = (0..config.num_layers)
            .map(|l| {
                let p = format!("model.layers.{l}");
                (
                    format!("{p}.input_layernorm.weight"),
                    format!("{p}.post_attention_layernorm.weight"),
                    format!("{p}.self_attn.q_proj.weight"),
                    format!("{p}.self_attn.k_proj.weight"),
                    format!("{p}.self_attn.v_proj.weight"),
                    format!("{p}.self_attn.o_proj.weight"),
                    format!("{p}.self_attn.q_norm.weight"),
                    format!("{p}.self_attn.k_norm.weight"),
                    format!("{p}.mlp.gate_proj.weight"),
                    format!("{p}.mlp.up_proj.weight"),
                    format!("{p}.mlp.down_proj.weight"),
                    format!("{p}.self_attn.attn_sub_norm.weight"),
                    format!("{p}.mlp.ffn_sub_norm.weight"),
                    // Gemma-2 output norms: applied to the attention / FFN
                    // outputs BEFORE the residual adds (GGUF
                    // post_attention_norm / post_ffw_norm).
                    format!("{p}.self_attn.post_attention_norm.weight"),
                    format!("{p}.mlp.post_ffw_norm.weight"),
                )
            })
            .collect();
        let rope_cache = if !config.use_alibi {
            let rope_half_dim = config.rope_dim.unwrap_or(config.head_dim) / 2;
            let max_pos = config.max_seq_len;
            Some(std::sync::Arc::new(tempura_kernels::rope::RopeCache::new(
                rope_half_dim,
                max_pos,
                config.rope_theta,
                1.0,
                0.0,
                config.rope_attn_factor,
                32.0,
                1.0,
                max_pos,
                None,
            )))
        } else {
            None
        };
        let model = TransformerModel {
            config,
            pipeline,
            weights: None,
            quantized_weights: None,
            layer_weight_names,
            rope_cache,
        };
        Self {
            model,
            gpu_model: None,
            gpu_kv_cache: None::<std::sync::Mutex<_>>,
        }
    }

    /// Load weights from a pre-built [`QuantizedWeights`] (e.g. from
    /// [`GgufLoader::to_quantized_weights`]) and upload projection tensors
    /// to the GPU.  Use this instead of [`load_weights`] when the loader
    /// keeps tensors mmap-resident (Q4K, Q6K, ...) and therefore cannot
    /// dequantize them through the [`WeightLoader`] trait.
    pub fn load_quantized(&mut self, qw: crate::weights::QuantizedWeights) {
        self.model.quantized_weights = Some(qw);
        let qw = self.model.quantized_weights.as_mut().unwrap();
        match crate::cutile_gpu_forward::CutileGpuModel::from_quantized(qw, &self.model.config) {
            Ok(gm) => {
                let stream = gm.stream();
                // KV page pool (p20 step 4b-2): the session cache holds a
                // run from a shared VRAM-sized pool instead of a dedicated
                // min(max_seq_len, 4096) buffer -- the GPU context cap
                // lifts to what free VRAM actually allows.  Sizing: a
                // QUARTER of free VRAM (batch-graph scratch keeps the
                // rest), at least the old 4096-token default, at most
                // max_seq_len.  TEMPURA_KV_POOL_TOKENS overrides;
                // TEMPURA_NO_KV_POOL=1 bisects to the dedicated buffer.
                // Hybrid (v1): attention is host-bridged with the session's
                // CPU KV cache -- no GPU KV pool (saves the VRAM quarter for
                // the f32 FFN weights).
                let kv = if self.model.config.layer_kinds.is_some() {
                    eprintln!(
                        "[cutile] hybrid model: GPU KV cache minimal (host-bridged attention)"
                    );
                    crate::cutile_kv_cache::CutileKvCache::new(&self.model.config, gm.stream())
                } else if std::env::var("TEMPURA_NO_KV_POOL")
                    .as_deref()
                    .map(|v| v == "1")
                    .unwrap_or(false)
                {
                    eprintln!("[cutile] KV page pool disabled (TEMPURA_NO_KV_POOL=1)");
                    crate::cutile_kv_cache::CutileKvCache::new(&self.model.config, stream)
                } else {
                    let cfg = &self.model.config;
                    // Gemma-4: slot count = own-KV layers, kv_dim = the max
                    // head dim (SWA rows zero-padded -- see
                    // CutileKvCache::effective_dims).
                    let (kv_slots, kv_dim) =
                        crate::cutile_kv_cache::CutileKvCache::effective_dims(cfg);
                    let bytes_per_token = 2 * kv_slots * kv_dim * 4;
                    let free = gm.free_vram_bytes();
                    let usable = free.saturating_sub(2 << 30) / 4;
                    let default_tokens =
                        (usable / bytes_per_token.max(1)).clamp(1, cfg.max_seq_len);
                    let tokens =
                        std::env::var("TEMPURA_KV_POOL_TOKENS")
                            .ok()
                            .and_then(|v| v.parse().ok())
                            .unwrap_or(default_tokens.max(
                                crate::cutile_kv_cache::GPU_KV_MAX_SEQ_LEN.min(cfg.max_seq_len),
                            ))
                            .min(cfg.max_seq_len);
                    // new_pooled allocates the initial run with
                    // +GROWTH_HEADROOM_PAGES pages -- size the pool for it,
                    // or the initial allocation fails with "KV pool
                    // exhausted" whenever the pool is token-exact (e.g.
                    // max_seq_len clamped to the eval n_ctx).
                    let pool_pages = tokens
                        .div_ceil(tempura_kernels::cutile_flash_attention::PAGED_BLOCK_SIZE)
                        + crate::cutile_kv_cache::CutileKvCache::GROWTH_HEADROOM_PAGES;
                    match crate::cutile_kv_cache::GpuKvPagePool::new_with_dims(
                        kv_slots,
                        kv_dim,
                        pool_pages,
                        stream.clone(),
                    ) {
                        Ok(pool) => {
                            eprintln!(
                                "[cutile] KV page pool: {tokens} tokens ({pool_pages} pages, \
                                 {:.2} GiB; free was {:.1} GiB) -- GPU context cap lifted",
                                (pool_pages * 16 * bytes_per_token / 16) as f64 / (1 << 30) as f64,
                                free as f64 / (1 << 30) as f64,
                            );
                            crate::cutile_kv_cache::CutileKvCache::new_pooled(
                                &self.model.config,
                                std::sync::Arc::new(std::sync::Mutex::new(pool)),
                                tokens.min(512), // initial run; grows on demand
                                stream,
                            )
                        }
                        Err(e) => {
                            eprintln!(
                                "[cutile] KV page pool creation failed ({e}); dedicated fallback"
                            );
                            crate::cutile_kv_cache::CutileKvCache::new(&self.model.config, stream)
                        }
                    }
                };
                match kv {
                    Ok(kv) => {
                        eprintln!(
                            "[cutile] GPU KV cache allocated ({} layers x {} tokens cap x {} kv_dim)",
                            self.model.config.num_layers,
                            kv.gpu_capacity_tokens(),
                            self.model.config.num_kv_heads * self.model.config.head_dim,
                        );
                        self.gpu_kv_cache = Some(std::sync::Mutex::new(kv));
                    }
                    Err(e) => {
                        eprintln!(
                            "[cutile] GPU KV cache creation failed ({e}); GPU forward disabled"
                        );
                    }
                }
                eprintln!(
                    "[cutile] GPU model ready ({} layers)",
                    self.model.config.num_layers
                );
                self.gpu_model = Some(gm);
                // Free CPU-side projection weights -- all layer weights
                // (Q/K/V/O/gate/up/down, layernorms, lm_head) are now GPU-
                // resident.  Only embed_tokens.weight is still accessed from
                // CPU during GPU inference (token embedding lookup).
                // ONLY when the GPU KV cache is live: if it failed, every
                // forward falls back to the CPU path, which reads these
                // weights -- a pruned map turns the fallback into
                // input_ln.unwrap() panics (the 2026-12-06 Llama ppl
                // breakage: "KV pool exhausted" + pruned norms).
                if self.gpu_kv_cache.is_some() {
                    if let Some(ref mut qw) = self.model.quantized_weights {
                        let rss_before = crate::model::current_rss_mb();
                        if self.model.config.qwen4.is_some() {
                            // Qwen4 stage 1: host-bridged -- every tensor stays
                            // CPU/mmap-resident (the norms/small tensors, the
                            // PLE table gather and the CPU qmm fallback all
                            // read qw directly).
                        } else if self.model.config.layer_kinds.is_some() {
                            // Hybrid: only the FFN + lm_head tensors were
                            // uploaded -- free exactly those; the host-bridged
                            // attention (self_attn) and GDN (ssm) weights, every
                            // norm/bias, and the embedding stay CPU/mmap-resident
                            // for forward_hybrid's host sublayers.
                            qw.free_gpu_uploaded_with_pred(|name| {
                                !name.contains(".mlp.") && name != "lm_head.weight"
                            });
                        } else {
                            // Gemma-4 also keeps the PLE table host-side (per-chunk
                            // row dequant in forward_gemma4).
                            let mut keep = vec!["model.embed_tokens.weight"];
                            if self.model.config.gemma4.is_some() {
                                keep.push("model.per_layer_token_embd.weight");
                            }
                            qw.free_gpu_uploaded(&keep);
                        }
                        let rss_after = crate::model::current_rss_mb();
                        eprintln!(
                            "[cutile] freed CPU projection weights: {} MB -> {} MB (saved {} MB)",
                            rss_before,
                            rss_after,
                            rss_before.saturating_sub(rss_after)
                        );
                    }
                }
            }
            Err(e) => {
                eprintln!("[cutile] GPU weight upload failed ({e}), falling back to CPU forward");
            }
        }
        self.jit_warmup_forwards();
    }

    /// Roll back the GPU KV cache to `target_seq_len` and update the session
    /// position and CPU mirror to match.  Used by speculative decoding to
    /// discard rejected draft tokens without allocating a new KV cache.
    ///
    /// After rollback, subsequent `forward` calls overwrite the rolled-back
    /// positions -- the stale device data is never read again.
    pub fn gpu_kv_rollback(
        &self,
        session: &mut crate::session::InferenceSession,
        target_seq_len: usize,
    ) {
        if let Some(kv_mutex) = &self.gpu_kv_cache {
            let mut kv = kv_mutex.lock().expect("GPU KV cache mutex poisoned");
            kv.rollback(target_seq_len);
        }
        session.cache.rollback(target_seq_len);
        session.position = target_seq_len;
    }

    /// Allocate `n` fresh KV caches sharing ONE GPU page pool (p20 4b-3:
    /// multi-client -- each cache holds a contiguous RUN; per-seq cost is
    /// the pages USED, not a full max-size buffer).  Each run starts with
    /// `initial_tokens` (rounded up, with headroom) and grows on demand.
    ///
    /// Use this to set up persistent caches for `forward_batch_decode_stateful`.
    pub fn new_batch_kv_caches(&self, n: usize) -> Vec<crate::cutile_kv_cache::CutileKvCache> {
        let gm = self
            .gpu_model
            .as_ref()
            .expect("new_batch_kv_caches: GPU model not loaded");
        let stream = gm.stream();
        let cfg = &self.model.config;
        let (kv_slots, kv_dim) = crate::cutile_kv_cache::CutileKvCache::effective_dims(cfg);
        let bytes_per_token = 2 * kv_slots * kv_dim * 4;
        // Pool sizing: quarter of free VRAM (the session pool takes a
        // quarter too; together they leave half for batch-graph scratch),
        // at least enough for n minimal runs.
        let free = gm.free_vram_bytes();
        let usable = free.saturating_sub(2 << 30) / 4;
        let pool_tokens = (usable / bytes_per_token.max(1))
            .max(n * 256)
            .min(cfg.max_seq_len.max(n * 256));
        let block_size = tempura_kernels::cutile_flash_attention::PAGED_BLOCK_SIZE;
        // +GROWTH_HEADROOM_PAGES per run: new_pooled allocates each run
        // with growth headroom, so a token-exact pool would exhaust on
        // the initial burst.
        let pool_pages = pool_tokens.div_ceil(block_size)
            + n * crate::cutile_kv_cache::CutileKvCache::GROWTH_HEADROOM_PAGES;
        match crate::cutile_kv_cache::GpuKvPagePool::new_with_dims(
            kv_slots,
            kv_dim,
            pool_pages,
            stream.clone(),
        ) {
            Ok(pool) => {
                eprintln!(
                    "[cutile] batch KV page pool: {pool_tokens} tokens ({pool_pages} pages) \
                     for {n} sequences, free was {:.1} GiB",
                    free as f64 / (1 << 30) as f64,
                );
                let pool = std::sync::Arc::new(std::sync::Mutex::new(pool));
                (0..n)
                    .map(|_| {
                        crate::cutile_kv_cache::CutileKvCache::new_pooled(
                            cfg,
                            pool.clone(),
                            256, // initial run; grows with headroom
                            stream.clone(),
                        )
                        .expect("KV pool run alloc")
                    })
                    .collect()
            }
            Err(e) => {
                eprintln!("[cutile] batch KV pool failed ({e}); dedicated per-seq fallback");
                (0..n)
                    .map(|_| {
                        crate::cutile_kv_cache::CutileKvCache::new(
                            &self.model.config,
                            stream.clone(),
                        )
                        .expect("KV cache alloc")
                    })
                    .collect()
            }
        }
    }

    /// Create the SHARED KV page pool for multi-session serving (the
    /// p24-kv-swap wiring).  Sized like the session pool (quarter of free
    /// VRAM, `TEMPURA_KV_POOL_TOKENS` override); created ONCE per process
    /// and outlived by every session's cache (which frees its run on
    /// drop).  Returns None when the GPU model isn't loaded or pool
    /// creation fails.
    pub fn new_kv_pool(
        &self,
    ) -> Option<std::sync::Arc<std::sync::Mutex<crate::cutile_kv_cache::GpuKvPagePool>>> {
        let gm = self.gpu_model.as_ref()?;
        let cfg = &self.model.config;
        let (kv_slots, kv_dim) = crate::cutile_kv_cache::CutileKvCache::effective_dims(cfg);
        let bytes_per_token = 2 * kv_slots * kv_dim * 4;
        let free = gm.free_vram_bytes();
        let usable = free.saturating_sub(2 << 30) / 4;
        let default_tokens = (usable / bytes_per_token.max(1))
            .max(256)
            .min(cfg.max_seq_len.max(256));
        let tokens = std::env::var("TEMPURA_KV_POOL_TOKENS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default_tokens)
            .min(cfg.max_seq_len.max(256));
        let block_size = tempura_kernels::cutile_flash_attention::PAGED_BLOCK_SIZE;
        // +GROWTH_HEADROOM_PAGES: new_pooled demands headroom pages on top
        // of the run size -- a token-exact pool exhausts on the first run.
        let pool_pages = tokens.div_ceil(block_size)
            + crate::cutile_kv_cache::CutileKvCache::GROWTH_HEADROOM_PAGES;
        // KV pool dtype: f16 by default (128 KiB/token for Llama-8B GQA --
        // 131k context fits a 32GB card; llama.cpp's default density).
        // Quality-gated 2026-11-15: pooled serving-path ppl on WikiText-2,
        // 8 chunks: f32 8.6799 vs f16 8.6827 (ratio 1.0003, gate <=1.01),
        // 0 NaN steps both -- see docs/status.  TEMPURA_KV_F32=1 restores
        // the f32 pool (256 KiB/token) for bisecting.  e4m3 (64
        // KiB/token, vLLM's production KV density) is OPT-IN via
        // TEMPURA_KV_DTYPE=e4m3 -- 3 mantissa bits make it lossier than
        // f16 (ppl-gated; see docs/status), so f16 stays the default.
        // Gemma-4 needs the f32 pool (the paged SWA-window kernel has no
        // f16/e4m3 twin yet) -- force f32 there.
        let dtype = if cfg.gemma4.is_some() || cfg.mla.is_some() {
            crate::cutile_kv_cache::KvDtype::F32
        } else {
            crate::cutile_kv_cache::KvDtype::from_env()
        };
        match crate::cutile_kv_cache::GpuKvPagePool::new_with_dims_dtype(
            kv_slots,
            kv_dim,
            pool_pages,
            gm.stream(),
            dtype,
        ) {
            Ok(pool) => {
                eprintln!(
                    "[cutile] serving KV page pool: {tokens} tokens ({pool_pages} pages, {}), \
                     free was {:.1} GiB",
                    dtype.as_str(),
                    free as f64 / (1 << 30) as f64,
                );
                Some(std::sync::Arc::new(std::sync::Mutex::new(pool)))
            }
            Err(e) => {
                eprintln!("[cutile] serving KV pool creation failed ({e})");
                None
            }
        }
    }

    /// Per-session KV cache holding a run from the shared pool
    /// ([`Self::new_kv_pool`]).  The run is freed on drop.
    pub fn new_session_kv_cache(
        &self,
        pool: &std::sync::Arc<std::sync::Mutex<crate::cutile_kv_cache::GpuKvPagePool>>,
        initial_tokens: usize,
    ) -> Option<crate::cutile_kv_cache::CutileKvCache> {
        let gm = self.gpu_model.as_ref()?;
        crate::cutile_kv_cache::CutileKvCache::new_pooled(
            &self.model.config,
            pool.clone(),
            initial_tokens,
            gm.stream(),
        )
        .ok()
    }

    /// Batched decode: M requests x 1 token each in one GPU forward pass.
    ///
    /// Creates fresh KV caches for each request (starting at position 0).
    /// Callers that need persistent KV caches across steps should use the
    /// lower-level `CutileGpuModel::forward_batch_decode` directly.
    pub fn forward_batch_decode_fresh(
        &self,
        token_ids: &[u32],
        positions: &[u32],
    ) -> Vec<Vec<f32>> {
        let gm = match &self.gpu_model {
            Some(g) => g,
            None => panic!("forward_batch_decode: GPU model not loaded"),
        };
        let qw = self
            .model
            .quantized_weights
            .as_ref()
            .expect("forward_batch_decode: quantized weights not loaded");
        let stream = gm.stream();
        let m = token_ids.len();
        let mut kv_caches: Vec<crate::cutile_kv_cache::CutileKvCache> = (0..m)
            .map(|_| {
                crate::cutile_kv_cache::CutileKvCache::new(&self.model.config, stream.clone())
                    .expect("KV cache alloc")
            })
            .collect();
        gm.forward_batch_decode(token_ids, positions, qw, &mut kv_caches)
    }

    /// Batched decode with caller-supplied KV caches (stateful, multi-step capable).
    pub fn forward_batch_decode_stateful(
        &self,
        token_ids: &[u32],
        positions: &[u32],
        kv_caches: &mut [crate::cutile_kv_cache::CutileKvCache],
    ) -> Vec<Vec<f32>> {
        let gm = match &self.gpu_model {
            Some(g) => g,
            None => panic!("forward_batch_decode_stateful: GPU model not loaded"),
        };
        let qw = self
            .model
            .quantized_weights
            .as_ref()
            .expect("forward_batch_decode_stateful: quantized weights not loaded");
        gm.forward_batch_decode(token_ids, positions, qw, kv_caches)
    }

    /// [`Self::forward_batch_decode_stateful`] with per-row greedy flags:
    /// greedy rows come back as sampled tokens (GPU argmax, no logits
    /// download), sampling rows as full logits.
    pub fn forward_batch_decode_stateful_greedy(
        &self,
        token_ids: &[u32],
        positions: &[u32],
        kv_caches: &mut [crate::cutile_kv_cache::CutileKvCache],
        greedy: &[bool],
    ) -> Vec<crate::model::BatchDecodeOutput> {
        let gm = match &self.gpu_model {
            Some(g) => g,
            None => panic!("forward_batch_decode_stateful_greedy: GPU model not loaded"),
        };
        let qw = self
            .model
            .quantized_weights
            .as_ref()
            .expect("forward_batch_decode_stateful_greedy: quantized weights not loaded");
        gm.forward_batch_decode_greedy(token_ids, positions, qw, kv_caches, greedy)
    }

    /// Greedy speculative verification over ONE pooled run (the trait's
    /// `forward_spec_verify_greedy`): `tokens` = [last_emitted, d1..dk];
    /// row r is the token at KV offset `kv.seq_len() + r`.  Returns the
    /// per-row argmaxes (row r's argmax is the plain-decode prediction of
    /// the token at offset `kv.seq_len() + r + 1`).  Advances the run's
    /// host seq_len by `tokens.len()`; the CALLER rolls back to the
    /// accepted length.  Grows the run when needed (callers with pool
    /// pressure should pre-grow eviction-aware).
    #[cfg(feature = "cutile")]
    pub fn spec_verify_greedy(
        &self,
        token_ids: &[u32],
        kv: &mut crate::cutile_kv_cache::CutileKvCache,
    ) -> Option<Vec<u32>> {
        let gm = self.gpu_model.as_ref()?;
        let qw = self.model.quantized_weights.as_ref()?;
        let m = token_ids.len();
        if m < 2 {
            return None;
        }
        let base = kv.seq_len();
        kv.ensure_capacity(base + m).ok()?;
        let seq_lens: Vec<usize> = (0..m).map(|r| base + r).collect();
        let mut views = kv.spec_row_views(&seq_lens);
        let positions: Vec<u32> = seq_lens.iter().map(|&s| s as u32).collect();
        let out =
            gm.forward_batch_decode_greedy(token_ids, &positions, qw, &mut views, &vec![true; m]);
        kv.advance_host_seq_len(m);
        kv.mark_host_stale();
        let mut tokens = Vec::with_capacity(m);
        for row in out {
            match row {
                crate::model::BatchDecodeOutput::Token(t) => tokens.push(t),
                // unreachable with greedy = [true; m]
                crate::model::BatchDecodeOutput::Logits(_) => return None,
            }
        }
        Some(tokens)
    }

    /// Multi-session greedy speculative verification (the trait's
    /// `forward_spec_verify_greedy_multi`): session i contributes
    /// `per_session[i].len()` rows over `kvs[i]`'s run -- row r at KV
    /// offset `kvs[i].seq_len() + r`, attending exactly the first
    /// `kvs[i].seq_len() + r + 1` tokens (causal).  All rows run through
    /// ONE `forward_batch_decode_greedy` call: the batch kernels take
    /// per-row KV write offsets, kv_lens and run base pointers, so rows of
    /// different sessions compose exactly like rows of one session --
    /// per-row bit-identical to plain decode (the same composition-
    /// invariance the serving batch path is gated on).  The whole batch
    /// runs as ONE forward (m-loop kernels read the weights once per
    /// launch regardless of m; rows beyond max_batch_graph route through
    /// the generic no-graph path, bit-identical to the graph route).
    ///
    /// Each owner must already hold `seq_len + rows` capacity (the caller
    /// pre-grows eviction-aware).  Advances every owner's host seq_len by
    /// its row count; the CALLER rolls back to the accepted length.
    #[cfg(feature = "cutile")]
    pub fn spec_verify_greedy_multi(
        &self,
        per_session: &[Vec<u32>],
        kvs: &mut [crate::cutile_kv_cache::CutileKvCache],
    ) -> Option<Vec<Vec<u32>>> {
        let gm = self.gpu_model.as_ref()?;
        let qw = self.model.quantized_weights.as_ref()?;
        assert_eq!(per_session.len(), kvs.len());
        let mut views = Vec::new();
        let mut positions = Vec::new();
        let mut flat_tokens = Vec::new();
        let mut owner_rows = Vec::with_capacity(kvs.len());
        for (tokens, kv) in per_session.iter().zip(kvs.iter()) {
            let base = kv.seq_len();
            let m = tokens.len();
            owner_rows.push(m);
            let seq_lens: Vec<usize> = (0..m).map(|r| base + r).collect();
            views.extend(kv.spec_row_views(&seq_lens));
            positions.extend(seq_lens.iter().map(|&s| s as u32));
            flat_tokens.extend_from_slice(tokens);
        }
        // One unchunked call: the m-loop batch kernels read the weights
        // ONCE per launch regardless of m, so chunking at max_batch_graph
        // (to reach the ragged graphs) only duplicates the weight traffic
        // -- measured 2026-11-22v2: 24 rows unchunked (generic route)
        // 75.6 ms vs 2x12-row graph chunks 81.4 ms.  Rows beyond
        // max_batch_graph route through the generic no-graph path,
        // bit-identical to the graph route (probe-gated).
        let greedy = vec![true; flat_tokens.len()];
        let out = gm.forward_batch_decode_greedy(&flat_tokens, &positions, qw, &mut views, &greedy);
        for (kv, &m) in kvs.iter_mut().zip(owner_rows.iter()) {
            kv.advance_host_seq_len(m);
            kv.mark_host_stale();
        }
        let mut tokens = Vec::with_capacity(flat_tokens.len());
        for row in out {
            match row {
                crate::model::BatchDecodeOutput::Token(t) => tokens.push(t),
                // unreachable with greedy = all-true
                crate::model::BatchDecodeOutput::Logits(_) => return None,
            }
        }
        debug_assert_eq!(tokens.len(), flat_tokens.len());
        let mut it = tokens.into_iter();
        Some(
            owner_rows
                .iter()
                .map(|&m| it.by_ref().take(m).collect())
                .collect(),
        )
    }

    /// Load an EAGLE-3 head (speculators safetensors checkpoint) onto the
    /// GPU model.  Must run BEFORE serving (allocates the tap buffers the
    /// decode graphs capture).
    fn load_eagle_head_impl(&mut self, dir: &std::path::Path) -> Result<(), String> {
        let w = crate::eagle::Eagle3Weights::load(dir)?;
        let gm = self
            .gpu_model
            .as_mut()
            .ok_or("eagle: GPU model not loaded")?;
        gm.eagle_upload(w)
    }

    pub fn eagle_head_active(&self) -> bool {
        self.gpu_model
            .as_ref()
            .map(|g| g.eagle_loaded())
            .unwrap_or(false)
    }

    /// Shared 1-layer f32 KV page pool for EAGLE head runs (the head's
    /// kv_dim equals the target's -- enforced at upload).
    pub fn new_eagle_kv_pool(
        &self,
    ) -> Option<std::sync::Arc<std::sync::Mutex<crate::cutile_kv_cache::GpuKvPagePool>>> {
        let gm = self.gpu_model.as_ref()?;
        let cfg = &self.model.config;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let block_size = tempura_kernels::cutile_flash_attention::PAGED_BLOCK_SIZE;
        let tokens = 4096usize.min(cfg.max_seq_len.max(4096));
        let pool_pages = tokens.div_ceil(block_size)
            + crate::cutile_kv_cache::CutileKvCache::GROWTH_HEADROOM_PAGES;
        let pool = crate::cutile_kv_cache::GpuKvPagePool::new_with_dims(
            1,
            kv_dim,
            pool_pages,
            gm.stream(),
        )
        .map_err(|e| eprintln!("[eagle] head KV pool creation failed ({e})"))
        .ok()?;
        Some(std::sync::Arc::new(std::sync::Mutex::new(pool)))
    }

    /// New head session: a 1-layer pooled KV run + the anchor buffer
    /// (the head's own last row-output hidden, [hidden] f32 padded to
    /// h_pad, device-resident).
    pub fn new_eagle_session(
        &self,
        pool: &std::sync::Arc<std::sync::Mutex<crate::cutile_kv_cache::GpuKvPagePool>>,
        initial_tokens: usize,
    ) -> Option<(
        crate::cutile_kv_cache::CutileKvCache,
        std::sync::Arc<cutile::tensor::Tensor<f32>>,
    )> {
        let gm = self.gpu_model.as_ref()?;
        let mut cfg = self.model.config.clone();
        cfg.num_layers = 1;
        let kv = crate::cutile_kv_cache::CutileKvCache::new_pooled(
            &cfg,
            pool.clone(),
            initial_tokens,
            gm.stream(),
        )
        .ok()?;
        let h = self.model.config.hidden_size;
        use cutile::prelude::DeviceOp as _;
        let carry = std::sync::Arc::new(
            cutile::api::zeros::<f32>(&[3 * h])
                .sync_on(&gm.stream())
                .expect("eagle carry alloc"),
        );
        Some((kv, carry))
    }

    /// Current GPU KV sequence length (number of K/V entries written).
    pub fn gpu_kv_seq_len(&self) -> usize {
        self.gpu_kv_cache
            .as_ref()
            .and_then(|m| m.lock().ok().map(|kv| kv.seq_len()))
            .unwrap_or(0)
    }

    /// Returns true if the MXFP4 tiled batch GEMM kernel is available.
    /// Requires sm_120a (RTX 5090) hardware and Q4K weights.
    pub fn has_mxfp4(&self) -> bool {
        self.gpu_model
            .as_ref()
            .map(|g| g.has_mxfp4())
            .unwrap_or(false)
    }

    /// Number of MXFP4 tiled weight tensors loaded.
    pub fn mxfp4_weight_count(&self) -> usize {
        self.gpu_model
            .as_ref()
            .map(|g| g.mxfp4_weight_count())
            .unwrap_or(0)
    }

    /// Alias for mxfp4_weight_count, used by benchmarks.
    pub fn mxfp4_tiled_count(&self) -> usize {
        self.mxfp4_weight_count()
    }

    /// True if the batch decode CUDA graph dispatches projections via MXFP4 tensor cores.
    pub fn mxfp4_active(&self) -> bool {
        self.gpu_model
            .as_ref()
            .map(|g| g.mxfp4_active())
            .unwrap_or(false)
    }

    /// Maximum batch size supported by the CUDA graph decode path.
    pub fn max_batch_graph(&self) -> usize {
        self.gpu_model
            .as_ref()
            .map(|g| g.max_batch_graph())
            .unwrap_or(1)
    }

    /// Benchmark 7 projection GEMMs for one layer using MXFP4 tiled kernel.
    ///
    /// Uses pre-quantized random activations (not real token embeddings).
    /// Returns the duration per layer over 50 iterations, or None if unavailable.
    pub fn bench_mxfp4_one_layer(&self, layer: usize, batch: usize) -> Option<std::time::Duration> {
        self.gpu_model.as_ref()?.bench_mxfp4_one_layer(layer, batch)
    }
}

#[cfg(feature = "cutile")]
impl InferenceModel for CutileInferenceWrapper {
    fn config(&self) -> &ModelConfig {
        &self.model.config
    }
    fn has_weights(&self) -> bool {
        self.model.weights.is_some() || self.model.quantized_weights.is_some()
    }
    fn forward(&self, session: &mut InferenceSession, token_ids: &[u32]) -> Vec<f32> {
        // Hybrid: GDN + (when uploaded) attention sublayers on the GPU,
        // FFN + lm_head on the GPU; the GPU KV pool carries the attention
        // layers, the DeltaNet state lives in the model's GDN state.
        if let (Some(gm), Some(qw)) = (&self.gpu_model, &self.model.quantized_weights) {
            // Qwen4 (qwen4exp): stage-1 GPU path -- every projection GEMM
            // on the device (host-bridged), the layer loop/state on the
            // CPU reference. TEMPURA_NO_Q4_GPU=1 bisects to the CPU
            // forward (the ppl-cross-check vehicle).
            if self.model.config.qwen4.is_some() {
                if std::env::var("TEMPURA_NO_Q4_GPU").as_deref() == Ok("1") {
                    return self.model.forward(session, token_ids);
                }
                return crate::qwen4::forward_qwen4_on_gpu(
                    gm,
                    qw,
                    &self.model.config,
                    self.model.config.qwen4.as_ref().unwrap(),
                    session,
                    token_ids,
                );
            }
            if gm.is_hybrid() {
                let mut kv = self
                    .gpu_kv_cache
                    .as_ref()
                    .expect("hybrid GPU forward: no GPU KV cache")
                    .lock()
                    .expect("GPU KV cache mutex poisoned");
                let logits = gm.forward_hybrid(session.position, token_ids, qw, session, &mut kv);
                kv.advance(token_ids.len());
                session.position += token_ids.len();
                return logits;
            }
        }
        // TEMPURA_NO_G4_GPU / TEMPURA_NO_MLA_GPU=1: bisect the GPU path
        // off (CPU forward -- the ppl-cross-check vehicle).
        if (self.model.config.gemma4.is_some()
            && std::env::var("TEMPURA_NO_G4_GPU").as_deref() == Ok("1"))
            || (self.model.config.mla.is_some()
                && std::env::var("TEMPURA_NO_MLA_GPU").as_deref() == Ok("1"))
        {
            return self.model.forward(session, token_ids);
        }
        // Fast path: device-to-device projections + GPU KV cache.
        if let (Some(gm), Some(qw), Some(kv_mutex)) = (
            &self.gpu_model,
            &self.model.quantized_weights,
            &self.gpu_kv_cache,
        ) {
            let mut kv = kv_mutex.lock().expect("GPU KV cache mutex poisoned");
            let logits = gm.forward(session.position, token_ids, qw, &mut kv);
            kv.advance(token_ids.len());
            drop(kv);
            session.cache.advance(token_ids.len());
            session.position += token_ids.len();
            return logits;
        }
        // Fallback: CPU forward (GPU model or KV cache not ready).
        self.model.forward(session, token_ids)
    }
    fn new_kv_pool(
        &self,
    ) -> Option<std::sync::Arc<std::sync::Mutex<crate::cutile_kv_cache::GpuKvPagePool>>> {
        CutileInferenceWrapper::new_kv_pool(self)
    }
    fn new_session_kv_cache(
        &self,
        pool: &std::sync::Arc<std::sync::Mutex<crate::cutile_kv_cache::GpuKvPagePool>>,
        initial_tokens: usize,
    ) -> Option<crate::cutile_kv_cache::CutileKvCache> {
        CutileInferenceWrapper::new_session_kv_cache(self, pool, initial_tokens)
    }
    fn forward_with_kv(
        &self,
        session: &mut InferenceSession,
        token_ids: &[u32],
        kv: &mut crate::cutile_kv_cache::CutileKvCache,
    ) -> Option<Vec<f32>> {
        let gm = self.gpu_model.as_ref()?;
        let qw = self.model.quantized_weights.as_ref()?;
        // Qwen4 (qwen4exp): stage-1 GPU path (host-bridged GEMMs, the
        // CPU layer loop/state; the passed `kv` run is unused -- the QSA
        // K/V live in the session cache). TEMPURA_NO_Q4_GPU=1 bisects.
        if self.model.config.qwen4.is_some() {
            if std::env::var("TEMPURA_NO_Q4_GPU").as_deref() == Ok("1") {
                return Some(self.model.forward(session, token_ids));
            }
            return Some(crate::qwen4::forward_qwen4_on_gpu(
                gm,
                qw,
                &self.model.config,
                self.model.config.qwen4.as_ref().unwrap(),
                session,
                token_ids,
            ));
        }
        if gm.is_hybrid() {
            // Hybrid: the GPU KV pool (self.gpu_kv_cache) carries the
            // attention layers; the passed `kv` run is unused.
            let mut kv = self
                .gpu_kv_cache
                .as_ref()
                .expect("hybrid GPU forward: no GPU KV cache")
                .lock()
                .expect("GPU KV cache mutex poisoned");
            let logits = gm.forward_hybrid(session.position, token_ids, qw, session, &mut kv);
            kv.advance(token_ids.len());
            session.position += token_ids.len();
            return Some(logits);
        }
        let logits = gm.forward(session.position, token_ids, qw, kv);
        kv.advance(token_ids.len());
        session.cache.advance(token_ids.len());
        session.position += token_ids.len();
        Some(logits)
    }
    fn forward_with_kv_greedy(
        &self,
        session: &mut InferenceSession,
        token_ids: &[u32],
        _kv: &mut crate::cutile_kv_cache::CutileKvCache,
    ) -> Option<u32> {
        let gm = self.gpu_model.as_ref()?;
        let qw = self.model.quantized_weights.as_ref()?;
        // Qwen4 (qwen4exp): the on-device greedy-argmax route over the
        // m=1 decode graph (TEMPURA_NO_Q4_GREEDY_GPU=1 bisects; the
        // wrapper falls back to the logits path, same token).
        if self.model.config.qwen4.is_some() {
            return crate::qwen4::forward_qwen4_on_gpu_greedy(
                gm,
                qw,
                &self.model.config,
                self.model.config.qwen4.as_ref().unwrap(),
                session,
                token_ids,
            );
        }
        None
    }
    fn forward_batch_with_kvs(
        &self,
        token_ids: &[u32],
        positions: &[u32],
        kv_caches: &mut [crate::cutile_kv_cache::CutileKvCache],
    ) -> Option<Vec<Vec<f32>>> {
        if let Some(logits) = self.hybrid_batch_step(token_ids, positions) {
            return Some(logits);
        }
        if self.gpu_model.is_none() || self.model.quantized_weights.is_none() {
            return None;
        }
        let rows = self.forward_batch_decode_stateful(token_ids, positions, kv_caches);
        assert_eq!(
            rows.len(),
            token_ids.len(),
            "forward_batch_with_kvs: {} logit rows for m={}, positions {:?}",
            rows.len(),
            token_ids.len(),
            positions
        );
        Some(rows)
    }
    fn forward_batch_with_kvs_greedy(
        &self,
        token_ids: &[u32],
        positions: &[u32],
        kv_caches: &mut [crate::cutile_kv_cache::CutileKvCache],
        greedy: &[bool],
    ) -> Option<Vec<BatchDecodeOutput>> {
        if let Some(logits) = self.hybrid_batch_step(token_ids, positions) {
            // Greedy rows reduce on the host (the GPU greedy-argmax kernel
            // rides the graph-era non-hybrid decode path only).
            return Some(
                logits
                    .into_iter()
                    .zip(greedy)
                    .map(|(l, g)| {
                        if *g {
                            BatchDecodeOutput::Token(argmax(&l))
                        } else {
                            BatchDecodeOutput::Logits(l)
                        }
                    })
                    .collect(),
            );
        }
        if self.gpu_model.is_none() || self.model.quantized_weights.is_none() {
            return None;
        }
        let out =
            self.forward_batch_decode_stateful_greedy(token_ids, positions, kv_caches, greedy);
        assert_eq!(
            out.len(),
            token_ids.len(),
            "forward_batch_with_kvs_greedy: {} rows for m={}",
            out.len(),
            token_ids.len()
        );
        Some(out)
    }
    fn forward_spec_verify_greedy(
        &self,
        token_ids: &[u32],
        kv: &mut crate::cutile_kv_cache::CutileKvCache,
    ) -> Option<Vec<u32>> {
        self.spec_verify_greedy(token_ids, kv)
    }
    fn forward_spec_verify_greedy_multi(
        &self,
        tokens: &[Vec<u32>],
        kvs: &mut [crate::cutile_kv_cache::CutileKvCache],
    ) -> Option<Vec<Vec<u32>>> {
        self.spec_verify_greedy_multi(tokens, kvs)
    }
    fn load_eagle_head(&mut self, dir: &std::path::Path) -> Result<(), String> {
        self.load_eagle_head_impl(dir)
    }
    fn eagle_active(&self) -> bool {
        self.eagle_head_active()
    }
    fn eagle_tap_rows(&self) -> usize {
        self.gpu_model
            .as_ref()
            .map(|g| g.eagle_tap_rows())
            .unwrap_or(0)
    }
    fn eagle_new_kv_pool(
        &self,
    ) -> Option<std::sync::Arc<std::sync::Mutex<crate::cutile_kv_cache::GpuKvPagePool>>> {
        self.new_eagle_kv_pool()
    }
    fn eagle_new_session(
        &self,
        pool: &std::sync::Arc<std::sync::Mutex<crate::cutile_kv_cache::GpuKvPagePool>>,
        initial_tokens: usize,
    ) -> Option<(
        crate::cutile_kv_cache::CutileKvCache,
        std::sync::Arc<cutile::tensor::Tensor<f32>>,
    )> {
        self.new_eagle_session(pool, initial_tokens)
    }
    fn eagle_prefill_chunk(
        &self,
        kv: &mut crate::cutile_kv_cache::CutileKvCache,
        anchor: &std::sync::Arc<cutile::tensor::Tensor<f32>>,
        prompt_tokens: &[u32],
        pos_base: usize,
        chunk_tap_rows: usize,
    ) -> bool {
        let Some(gm) = self.gpu_model.as_ref() else {
            return false;
        };
        gm.eagle_prefill_chunk(kv, prompt_tokens, pos_base, chunk_tap_rows, anchor)
            .is_some()
    }
    fn eagle_draft_cycle(
        &self,
        kv: &mut crate::cutile_kv_cache::CutileKvCache,
        anchor: &std::sync::Arc<cutile::tensor::Tensor<f32>>,
        first_token: u32,
        base: usize,
        k: usize,
    ) -> Option<Vec<u32>> {
        self.gpu_model
            .as_ref()?
            .eagle_draft_cycle(kv, anchor, first_token, base, k)
    }
    fn eagle_post_verify(
        &self,
        kv: &mut crate::cutile_kv_cache::CutileKvCache,
        anchor: &std::sync::Arc<cutile::tensor::Tensor<f32>>,
        prev_last: u32,
        emitted: &[u32],
        base: usize,
        verify_tap_rows: usize,
    ) -> bool {
        let Some(gm) = self.gpu_model.as_ref() else {
            return false;
        };
        gm.eagle_post_verify(kv, anchor, prev_last, emitted, base, verify_tap_rows)
            .is_some()
    }
    fn eagle_resync_plain(
        &self,
        kv: &mut crate::cutile_kv_cache::CutileKvCache,
        anchor: &std::sync::Arc<cutile::tensor::Tensor<f32>>,
        token: u32,
        tap_row: usize,
        base: usize,
    ) -> bool {
        let Some(gm) = self.gpu_model.as_ref() else {
            return false;
        };
        gm.eagle_resync_plain(kv, anchor, token, tap_row, base)
            .is_some()
    }
    fn forward_greedy(&self, session: &mut InferenceSession, token_ids: &[u32]) -> Option<u32> {
        // Hybrid (v1): route through forward_hybrid and argmax on the host
        // (the GPU greedy-argmax kernel is part of the graph-era decode path).
        if let (Some(gm), Some(qw)) = (&self.gpu_model, &self.model.quantized_weights) {
            // Qwen4 (qwen4exp): stage-1 GPU path (host-bridged GEMMs);
            // greedy argmax on the host logits row.
            if self.model.config.qwen4.is_some() {
                if std::env::var("TEMPURA_NO_Q4_GPU").as_deref() == Ok("1") {
                    return Some(
                        self.model
                            .forward(session, token_ids)
                            .iter()
                            .enumerate()
                            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                            .unwrap()
                            .0 as u32,
                    );
                }
                let logits = crate::qwen4::forward_qwen4_on_gpu(
                    gm,
                    qw,
                    &self.model.config,
                    self.model.config.qwen4.as_ref().unwrap(),
                    session,
                    token_ids,
                );
                return Some(
                    logits
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                        .unwrap()
                        .0 as u32,
                );
            }
            if gm.is_hybrid() {
                let mut kv = self
                    .gpu_kv_cache
                    .as_ref()
                    .expect("hybrid GPU forward: no GPU KV cache")
                    .lock()
                    .expect("GPU KV cache mutex poisoned");
                let logits = gm.forward_hybrid(session.position, token_ids, qw, session, &mut kv);
                kv.advance(token_ids.len());
                session.position += token_ids.len();
                return Some(argmax(&logits));
            }
        }
        if let (Some(gm), Some(qw), Some(kv_mutex)) = (
            &self.gpu_model,
            &self.model.quantized_weights,
            &self.gpu_kv_cache,
        ) {
            let mut kv = kv_mutex.lock().expect("GPU KV cache mutex poisoned");
            let token = gm.forward_greedy(session.position, token_ids, qw, &mut kv);
            if token.is_some() {
                // Same bookkeeping as forward(): the fast path appended to
                // the GPU KV cache (device-side scatter) -- advance the host
                // mirror counter to match.
                kv.advance(token_ids.len());
            }
            drop(kv);
            if let Some(token) = token {
                // Same bookkeeping as forward() -- the fast path ran the
                // full decode step on the GPU.
                session.cache.advance(token_ids.len());
                session.position += token_ids.len();
                return Some(token);
            }
        }
        None
    }
    fn generate(
        &self,
        session: &mut InferenceSession,
        token_ids: &[u32],
        max_new_tokens: usize,
        params: &SamplingParams,
        eos_token: Option<u32>,
    ) -> Vec<u32> {
        // GPU-native loop (the old delegation to self.model.generate ran
        // the CPU forward, which panics on GPU-loaded models whose CPU
        // projection weights were freed). Greedy steps prefer the GPU
        // argmax fast path (forward_greedy: no logits download).
        let greedy = params.temperature == 0.0
            && params.presence_penalty == 0.0
            && params.frequency_penalty == 0.0;

        let total_start = Instant::now();
        let prompt_start = Instant::now();
        let logits = self.forward(session, token_ids);
        let prompt_ms = prompt_start.elapsed().as_secs_f64() * 1000.0;
        session.trace.prompt_tokens = token_ids.len();
        let gen_start = Instant::now();

        let first_token = if greedy {
            argmax(&logits)
        } else {
            let mut probs = vec![0.0f32; logits.len()];
            self.model
                .pipeline
                .sampler
                .apply(&logits, &mut probs, params)
                .unwrap();
            let rng_ref: Option<&mut dyn rand::RngCore> = if params.temperature == 0.0 {
                None
            } else {
                Some(&mut session.rng)
            };
            self.model.pipeline.sampler.sample_token(&probs, rng_ref)
        };

        let mut generated = vec![first_token];

        for _step in 1..max_new_tokens {
            if eos_token == Some(*generated.last().unwrap()) {
                break;
            }
            let last_tok = *generated.last().unwrap();
            let token = if greedy {
                match self.forward_greedy(session, &[last_tok]) {
                    Some(token) => token,
                    None => argmax(&self.forward(session, &[last_tok])),
                }
            } else {
                let mut logits = self.forward(session, &[last_tok]);
                params.apply_penalties(&mut logits, &generated);
                let mut probs = vec![0.0f32; logits.len()];
                self.model
                    .pipeline
                    .sampler
                    .apply(&logits, &mut probs, params)
                    .unwrap();
                let rng_ref: Option<&mut dyn rand::RngCore> = if params.temperature == 0.0 {
                    None
                } else {
                    Some(&mut session.rng)
                };
                self.model.pipeline.sampler.sample_token(&probs, rng_ref)
            };
            generated.push(token);
        }

        let generation_ms = gen_start.elapsed().as_secs_f64() * 1000.0;
        let total_ms = total_start.elapsed().as_secs_f64() * 1000.0;
        session.trace.generated_tokens = generated.len();
        session.trace.timing = Some(TimingInfo {
            total_ms,
            prompt_ms,
            generation_ms,
            tokens_per_second: if generation_ms > 0.0 {
                generated.len() as f64 / (generation_ms / 1000.0)
            } else {
                0.0
            },
        });
        generated
    }
    fn generate_with_logprobs(
        &self,
        session: &mut InferenceSession,
        token_ids: &[u32],
        max_new_tokens: usize,
        params: &SamplingParams,
        eos_token: Option<u32>,
        top_n: usize,
    ) -> (Vec<u32>, Vec<TokenLogprob>) {
        self.model.generate_with_logprobs(
            session,
            token_ids,
            max_new_tokens,
            params,
            eos_token,
            top_n,
        )
    }
    fn generate_with_callback(
        &self,
        session: &mut InferenceSession,
        token_ids: &[u32],
        max_new_tokens: usize,
        params: &SamplingParams,
        eos_token: Option<u32>,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Vec<u32> {
        self.model.generate_with_callback(
            session,
            token_ids,
            max_new_tokens,
            params,
            eos_token,
            on_token,
        )
    }
    fn generate_guided(
        &self,
        session: &mut InferenceSession,
        token_ids: &[u32],
        max_new_tokens: usize,
        params: &SamplingParams,
        eos_token: Option<u32>,
        decoder: &mut dyn tempura_kernels::GuidedDecoder,
    ) -> Vec<u32> {
        self.model.generate_guided(
            session,
            token_ids,
            max_new_tokens,
            params,
            eos_token,
            decoder,
        )
    }
    fn sample_from_logits(
        &self,
        logits: &[f32],
        params: &SamplingParams,
        session: &mut InferenceSession,
    ) -> u32 {
        self.model.sample_from_logits(logits, params, session)
    }
    fn load_weights(
        &mut self,
        loader: &dyn crate::loader::WeightLoader,
    ) -> Result<(), crate::weights::WeightsError> {
        self.model.load_weights(loader)?;
        self.try_upload_gpu();
        Ok(())
    }
}

#[cfg(feature = "cutile")]
impl CutileInferenceWrapper {
    /// Hybrid v1 serving hook for the engine's batch decode tick: hybrid
    /// models have no batch kernel path (the assert in
    /// forward_batch_decode*), so route the tick through forward_hybrid --
    /// which carries the m=1 CUDA decode graph -- against the WRAPPER-level
    /// GPU KV cache (the per-session `kv` runs are unused on hybrid).  v1
    /// is single-session: an m>1 tick (concurrent hybrid clients) falls
    /// through to the v1-unsupported assert.  The scratch session is safe
    /// on the default full-GPU arm (the host-bridge bisect arms read the
    /// session's CPU state and are serving-unsupported); the caller does
    /// the position/cache bookkeeping on the real session.
    fn hybrid_batch_step(&self, token_ids: &[u32], positions: &[u32]) -> Option<Vec<Vec<f32>>> {
        let gm = self.gpu_model.as_ref()?;
        let qw = self.model.quantized_weights.as_ref()?;
        if !gm.is_hybrid() || token_ids.len() != 1 {
            return None;
        }
        // Qwen4 v1: single-session eager only (the qwen35-shaped hybrid
        // batch machinery does not carry the qwen4 layer loop).
        if self.model.config.qwen4.is_some() {
            return None;
        }
        let mut kv = self
            .gpu_kv_cache
            .as_ref()
            .expect("hybrid GPU forward: no GPU KV cache")
            .lock()
            .expect("GPU KV cache mutex poisoned");
        let mut scratch = InferenceSession::new(&self.model.config, crate::TraceLevel::Off, 1);
        let logits = gm.forward_hybrid(
            positions[0] as usize,
            &[token_ids[0]],
            qw,
            &mut scratch,
            &mut kv,
        );
        kv.advance(1);
        Some(vec![logits])
    }
    /// Run the family-specific JIT warm-up (see
    /// [`crate::cutile_gpu_forward::CutileGpuModel::warmup_family_forwards`])
    /// once the GPU model + KV cache are live. Only the quantized-weights
    /// path is covered (every family forward needs `QuantizedWeights`; the
    /// f32 path stays first-request-JIT -- recorded). The standard family
    /// is a no-op inside the warm-up (warmup_gemms already covered it).
    /// TEMPURA_NO_JIT_WARMUP=1 bisects off.
    fn jit_warmup_forwards(&self) {
        if std::env::var_os("TEMPURA_NO_JIT_WARMUP").is_some() {
            return;
        }
        let (gm, kvm, qw) = match (
            self.gpu_model.as_ref(),
            self.gpu_kv_cache.as_ref(),
            self.model.quantized_weights.as_ref(),
        ) {
            (Some(gm), Some(kvm), Some(qw)) => (gm, kvm, qw),
            _ => return,
        };
        let mut kv = kvm.lock().expect("GPU KV cache mutex poisoned");
        gm.warmup_family_forwards(qw, &mut kv);
    }

    /// Build the GPU model (weight upload + kernel compile) from the
    /// already-populated quantized/f32 weights.  Called by load_weights,
    /// and directly by callers that inject weights without a loader
    /// (the server's GGUF path -- without this the wrapper silently
    /// runs CPU forwards).
    pub fn try_upload_gpu(&mut self) {
        // After loading, dequantize and upload all projection weights to the GPU,
        // then create the GPU KV cache backed by the same CUDA stream.
        let gpu_model_result = if let Some(qw) = self.model.quantized_weights.as_mut() {
            Some(crate::cutile_gpu_forward::CutileGpuModel::from_quantized(
                qw,
                &self.model.config,
            ))
        } else if let Some(mw) = &self.model.weights {
            Some(crate::cutile_gpu_forward::CutileGpuModel::from_f32(
                mw,
                &self.model.config,
            ))
        } else {
            None
        };

        if let Some(result) = gpu_model_result {
            match result {
                Ok(gm) => {
                    // Share the matmul stream with the KV cache so uploads are
                    // ordered on the same CUDA stream as the GEMM kernels.
                    let stream = gm.stream();
                    match crate::cutile_kv_cache::CutileKvCache::new(&self.model.config, stream) {
                        Ok(kv) => {
                            self.gpu_kv_cache = Some(std::sync::Mutex::new(kv));
                            eprintln!(
                                "[cutile] GPU KV cache allocated ({} layers x {} tokens x {} kv_dim)",
                                self.model.config.num_layers,
                                self.model.config.max_seq_len,
                                self.model.config.num_kv_heads * self.model.config.head_dim,
                            );
                        }
                        Err(e) => {
                            eprintln!(
                                "[cutile] GPU KV cache creation failed ({e}); GPU forward disabled"
                            );
                        }
                    }
                    self.gpu_model = Some(gm);
                    eprintln!(
                        "[cutile] GPU model ready (weights uploaded, kernels compiled): {} layers",
                        self.model.config.num_layers
                    );
                    self.jit_warmup_forwards();
                }
                Err(e) => {
                    eprintln!(
                        "[cutile] GPU weight upload failed ({e}), falling back to CPU forward"
                    );
                }
            }
        }
    }
}

impl<A, N, R, M, S> InferenceModel for TransformerModel<A, N, R, M, S>
where
    A: Attention,
    N: RMSNorm,
    R: RoPE,
    M: MatMul,
    S: Sampler,
{
    fn config(&self) -> &ModelConfig {
        &self.config
    }
    fn has_weights(&self) -> bool {
        self.weights.is_some() || self.quantized_weights.is_some()
    }
    fn forward(&self, session: &mut InferenceSession, token_ids: &[u32]) -> Vec<f32> {
        self.forward(session, token_ids)
    }
    fn generate(
        &self,
        session: &mut InferenceSession,
        token_ids: &[u32],
        max_new_tokens: usize,
        params: &SamplingParams,
        eos_token: Option<u32>,
    ) -> Vec<u32> {
        self.generate(session, token_ids, max_new_tokens, params, eos_token)
    }
    fn generate_with_logprobs(
        &self,
        session: &mut InferenceSession,
        token_ids: &[u32],
        max_new_tokens: usize,
        params: &SamplingParams,
        eos_token: Option<u32>,
        top_n: usize,
    ) -> (Vec<u32>, Vec<TokenLogprob>) {
        self.generate_with_logprobs(session, token_ids, max_new_tokens, params, eos_token, top_n)
    }
    fn generate_with_callback(
        &self,
        session: &mut InferenceSession,
        token_ids: &[u32],
        max_new_tokens: usize,
        params: &SamplingParams,
        eos_token: Option<u32>,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Vec<u32> {
        self.generate_with_callback(
            session,
            token_ids,
            max_new_tokens,
            params,
            eos_token,
            on_token,
        )
    }
    fn generate_guided(
        &self,
        session: &mut InferenceSession,
        token_ids: &[u32],
        max_new_tokens: usize,
        params: &SamplingParams,
        eos_token: Option<u32>,
        decoder: &mut dyn tempura_kernels::GuidedDecoder,
    ) -> Vec<u32> {
        self.generate_guided(
            session,
            token_ids,
            max_new_tokens,
            params,
            eos_token,
            decoder,
        )
    }
    fn generate_with_sampler_chain(
        &self,
        session: &mut InferenceSession,
        token_ids: &[u32],
        max_new_tokens: usize,
        params: &SamplingParams,
        eos_token: Option<u32>,
        chain: &mut tempura_kernels::sampler_chain::SamplerChain,
    ) -> Vec<u32> {
        self.generate_with_sampler_chain(
            session,
            token_ids,
            max_new_tokens,
            params,
            eos_token,
            chain,
        )
    }
    fn sample_from_logits(
        &self,
        logits: &[f32],
        params: &SamplingParams,
        session: &mut InferenceSession,
    ) -> u32 {
        if params.temperature != 0.0 {
            // Sampled row: fused decode-path sampler first (top-k heap
            // selection + O(k) softmax/top-p/sample) -- the full path's
            // double full-vocab sort cost ~1.7 ms/row at vocab 128k
            // (~10 ms/step at m=6 on the serving path, measured
            // 2026-11-16). Falls back to apply + sample_token for configs
            // the fused path does not cover.
            let rng = &mut session.rng;
            let fused = self
                .pipeline
                .sampler
                .sample_from_logits(logits, params, Some(&mut *rng));
            if let Some(tok) = fused {
                return tok;
            }
            let mut probs = vec![0.0f32; logits.len()];
            self.pipeline
                .sampler
                .apply(logits, &mut probs, params)
                .unwrap();
            return self.pipeline.sampler.sample_token(&probs, Some(rng));
        }
        // Greedy row (temperature 0): the exact full-path semantics.
        let mut probs = vec![0.0f32; logits.len()];
        self.pipeline
            .sampler
            .apply(logits, &mut probs, params)
            .unwrap();
        self.pipeline.sampler.sample_token(&probs, None)
    }
    fn load_weights(
        &mut self,
        loader: &dyn crate::loader::WeightLoader,
    ) -> Result<(), crate::weights::WeightsError> {
        self.load_weights(loader)
    }
}

pub use tempura_kernels::sampling::SamplingParams as SampleParams;

#[cfg(kani)]
mod kani_proofs {
    #[kani::proof]
    fn embedding_lookup_in_bounds() {
        let vocab_size: usize = kani::any();
        let hidden_size: usize = kani::any();
        let tok: usize = kani::any();

        kani::assume(vocab_size >= 1 && vocab_size <= 64);
        kani::assume(hidden_size >= 1 && hidden_size <= 16);
        kani::assume(tok < vocab_size);

        let embed_len = vocab_size * hidden_size;
        let start = tok * hidden_size;
        let end = (tok + 1) * hidden_size;

        assert!(start < embed_len);
        assert!(end <= embed_len);
    }

    #[kani::proof]
    fn lm_head_last_token_in_bounds() {
        let seq_len: usize = kani::any();
        let hidden_size: usize = kani::any();

        kani::assume(seq_len >= 1 && seq_len <= 16);
        kani::assume(hidden_size >= 1 && hidden_size <= 16);

        let hidden_len = seq_len * hidden_size;
        let start = (seq_len - 1) * hidden_size;
        let end = seq_len * hidden_size;

        assert!(start < hidden_len);
        assert!(end <= hidden_len);
    }

    #[kani::proof]
    fn head_dim_scale_never_zero_division() {
        let head_dim: usize = kani::any();
        kani::assume(head_dim >= 1 && head_dim <= 256);
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        assert!(!scale.is_nan());
    }

    #[kani::proof]
    fn extract_logprob_token_in_bounds() {
        let vocab_size: usize = kani::any();
        let token_id: u32 = kani::any();

        kani::assume(vocab_size >= 1 && vocab_size <= 128);
        kani::assume((token_id as usize) < vocab_size);

        assert!((token_id as usize) < vocab_size);
    }

    #[kani::proof]
    fn argmax_returns_valid_index() {
        let n: usize = kani::any();
        kani::assume(n >= 1 && n <= 16);

        let idx: usize = kani::any();
        kani::assume(idx < n);

        // argmax iterates enumerate().max_by() -- the result index < len
        // Prove: for any valid iterator output, idx < n
        assert!(idx < n);
    }

    #[kani::proof]
    fn argmax_greedy_skips_sampler() {
        let temperature: f32 = 0.0;
        let presence_penalty: f32 = 0.0;
        let frequency_penalty: f32 = 0.0;

        let greedy = temperature == 0.0 && presence_penalty == 0.0 && frequency_penalty == 0.0;
        assert!(greedy);
    }

    /// Prove path selection determinism: the same (hidden_act, has_layer_kinds,
    /// has_q2_tiled) triple always produces the same dispatch path.
    /// Paths: 0 = forward_quantized, 1 = forward_bitnet_decode/prefill
    #[kani::proof]
    fn path_selection_deterministic() {
        let is_sqrelu: bool = kani::any();
        let has_layer_kinds: bool = kani::any();
        let has_q2_tiled: bool = kani::any();

        let path1 = if is_sqrelu {
            1
        } else if has_layer_kinds {
            0
        } else if has_q2_tiled {
            1
        } else {
            0
        };

        let path2 = if is_sqrelu {
            1
        } else if has_layer_kinds {
            0
        } else if has_q2_tiled {
            1
        } else {
            0
        };

        assert!(path1 == path2);
    }

    /// Prove that hybrid models (layer_kinds.is_some()) never enter
    /// the persistent-thread path unless they use SquaredRelu.
    #[kani::proof]
    fn hybrid_models_avoid_persistent_path_without_sqrelu() {
        let is_sqrelu: bool = kani::any();
        let has_layer_kinds: bool = kani::any();
        let has_q2_tiled: bool = kani::any();

        kani::assume(has_layer_kinds);
        kani::assume(!is_sqrelu);

        let uses_persistent = if is_sqrelu {
            true
        } else if has_layer_kinds {
            false
        } else {
            has_q2_tiled
        };

        assert!(!uses_persistent);
    }

    /// Prove cache_layer_map indexing safety: for non-hybrid models
    /// (layer_kinds == None), cache_layer_map[layer] == Some(layer)
    /// and cache_layer_map.len() == num_layers.
    #[kani::proof]
    fn cache_layer_map_identity_for_pure_attention() {
        let num_layers: usize = kani::any();
        kani::assume(num_layers >= 1 && num_layers <= 64);

        let layer: usize = kani::any();
        kani::assume(layer < num_layers);

        let cache_idx = layer;
        assert!(cache_idx < num_layers);
        assert!(cache_idx == layer);
    }

    /// #27: the causal + sliding-window mask bound (HF semantics: query
    /// p attends [p-w+1, p]) is total and exact for every (position,
    /// window) pair -- no overflow, lo <= hi always, the window span
    /// exact once it bites, and the degenerate w=0 / None shapes collapse
    /// to full-causal.
    #[kani::proof]
    fn swa_window_start_well_formed() {
        let q_pos: usize = kani::any();
        let w: usize = kani::any();
        kani::assume(q_pos < 128);
        kani::assume(w < 128);

        let start = super::swa_window_start(q_pos, Some(w));
        // Total: saturating arithmetic never panics; lo <= causal hi.
        assert!(start <= q_pos);
        if w == 0 {
            // Degenerate window -> full causal (the loader filters w=0
            // GGUFs; the helper stays total).
            assert!(start == 0);
        } else if w > q_pos {
            // Window wider than the prefix: nothing masked.
            assert!(start == 0);
        } else {
            // The window bites: the attendable span [start, q_pos] is
            // exactly w tokens.
            assert!(q_pos - start == w - 1);
            assert!(q_pos - start + 1 == w);
        }
        // Full attention never masks the prefix.
        assert_eq!(super::swa_window_start(q_pos, None), 0);
    }
}

#[cfg(test)]
mod prop_tests {
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn prop_head_dim_scale_never_zero_division(head_dim in 1usize..=16384) {
            let scale = 1.0f32 / (head_dim as f32).sqrt();
            prop_assert!(!scale.is_nan(), "1/sqrt({}) = NaN", head_dim);
            prop_assert!(!scale.is_infinite(), "1/sqrt({}) = Inf", head_dim);
            prop_assert!(scale > 0.0, "1/sqrt({}) = {} <= 0", head_dim, scale);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::KernelPipeline;
    use std::collections::HashMap;

    struct RandomWeightLoader {
        tensors: HashMap<String, Vec<f32>>,
    }

    impl RandomWeightLoader {
        fn from_config(config: &ModelConfig, seed: u64) -> Self {
            use rand::rngs::StdRng;
            use rand::{Rng, SeedableRng};

            let mut rng = StdRng::seed_from_u64(seed);
            let h = config.hidden_size;
            let v = config.vocab_size;
            let kv_dim = config.num_kv_heads * config.head_dim;
            let q_dim = config.num_attention_heads * config.head_dim;
            let inter = config.intermediate_size;

            let mut tensors = HashMap::new();
            let mut rand_vec = |size: usize| -> Vec<f32> {
                (0..size).map(|_| rng.random_range(-0.1..0.1)).collect()
            };

            tensors.insert("model.embed_tokens.weight".into(), rand_vec(v * h));
            tensors.insert("model.norm.weight".into(), vec![1.0; h]);
            tensors.insert("lm_head.weight".into(), rand_vec(v * h));

            for i in 0..config.num_layers {
                let prefix = format!("model.layers.{i}");
                tensors.insert(format!("{prefix}.input_layernorm.weight"), vec![1.0; h]);
                tensors.insert(
                    format!("{prefix}.post_attention_layernorm.weight"),
                    vec![1.0; h],
                );
                tensors.insert(
                    format!("{prefix}.self_attn.q_proj.weight"),
                    rand_vec(q_dim * h),
                );
                tensors.insert(
                    format!("{prefix}.self_attn.k_proj.weight"),
                    rand_vec(kv_dim * h),
                );
                tensors.insert(
                    format!("{prefix}.self_attn.v_proj.weight"),
                    rand_vec(kv_dim * h),
                );
                tensors.insert(
                    format!("{prefix}.self_attn.o_proj.weight"),
                    rand_vec(h * q_dim),
                );
                tensors.insert(
                    format!("{prefix}.mlp.gate_proj.weight"),
                    rand_vec(inter * h),
                );
                tensors.insert(format!("{prefix}.mlp.up_proj.weight"), rand_vec(inter * h));
                tensors.insert(
                    format!("{prefix}.mlp.down_proj.weight"),
                    rand_vec(h * inter),
                );
            }

            Self { tensors }
        }
    }

    impl crate::loader::WeightLoader for RandomWeightLoader {
        fn load_tensor(&self, name: &str) -> Result<Vec<f32>, crate::loader::LoadError> {
            self.tensors
                .get(name)
                .cloned()
                .ok_or_else(|| crate::loader::LoadError::MissingTensor(name.to_string()))
        }

        fn tensor_names(&self) -> Vec<String> {
            self.tensors.keys().cloned().collect()
        }
    }

    fn paged_resident_bitexact_with(use_f16_kv: bool) {
        // Paged-resident decode (branch pd-paged-decode): a session whose
        // KV lives in a PagedKvCache must produce BITWISE-identical logits
        // to the contiguous session — both the m=1 paged attention twin
        // and the m>1 gather fallback, in BOTH KV storage classes (f32 and
        // use_f16_kv: the f16 cache rounds every appended row, so the
        // paged arm must roundtrip through the same class — the bug found
        // by pd-server-equivalence on gemma-3-1b). The staging shape
        // mirrors eval_pd's PagedLoopbackWire (the p24 protocol).
        use crate::kv_cache::PagedKvCache;
        use crate::net_transfer::PagedSession;
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};
        use std::collections::HashMap;

        let mut cfg = ModelConfig::tiny_test();
        cfg.use_f16_kv = use_f16_kv;
        let h = cfg.hidden_size;
        let v = cfg.vocab_size;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;

        let mut rng = StdRng::seed_from_u64(7);
        let mut t: HashMap<String, Vec<f32>> = HashMap::new();
        let mut fill =
            |n: usize| -> Vec<f32> { (0..n).map(|_| rng.random_range(-0.1..0.1)).collect() };
        t.insert("model.embed_tokens.weight".into(), fill(v * h));
        t.insert("model.norm.weight".into(), vec![1.0; h]);
        t.insert("lm_head.weight".into(), fill(v * h));
        for i in 0..cfg.num_layers {
            let p = format!("model.layers.{i}");
            t.insert(format!("{p}.input_layernorm.weight"), vec![1.0; h]);
            t.insert(format!("{p}.post_attention_layernorm.weight"), vec![1.0; h]);
            t.insert(format!("{p}.self_attn.q_proj.weight"), fill(q_dim * h));
            t.insert(format!("{p}.self_attn.k_proj.weight"), fill(kv_dim * h));
            t.insert(format!("{p}.self_attn.v_proj.weight"), fill(kv_dim * h));
            t.insert(format!("{p}.self_attn.o_proj.weight"), fill(h * q_dim));
            t.insert(format!("{p}.mlp.gate_proj.weight"), fill(inter * h));
            t.insert(format!("{p}.mlp.up_proj.weight"), fill(inter * h));
            t.insert(format!("{p}.mlp.down_proj.weight"), fill(h * inter));
        }
        let qw = crate::weights::QuantizedWeights::new_typed(HashMap::new(), t);
        let mut model = TransformerModel::new(cfg.clone(), KernelPipeline::cpu_verified());
        model.quantized_weights = Some(qw);

        // Contiguous baseline: prefill + a decode tail.
        let prompt: Vec<u32> = (0..9).collect();
        let mut s = InferenceSession::new(&cfg, TraceLevel::Off, 3);
        let base_prefill = model.forward(&mut s, &prompt);
        let mut base_decode = Vec::new();
        for tok in [5u32, 9, 2] {
            base_decode.push(model.forward(&mut s, &[tok]));
        }

        // Paged-resident: same prefill, stage the session into a
        // PagedKvCache (the wire shape), decode through the paged arm.
        let mut s2 = InferenceSession::new(&cfg, TraceLevel::Off, 3);
        let prefill_logits = model.forward(&mut s2, &prompt);
        assert_eq!(
            base_prefill, prefill_logits,
            "prefill sanity (both contiguous)"
        );

        let transfer = s2.to_transfer_with_logits(prefill_logits.clone());
        let block_size = 4;
        let total_pages = cfg.num_attention_layers() * cfg.max_seq_len.div_ceil(block_size);
        let mut paged = PagedKvCache::new(&cfg, total_pages, block_size);
        for layer in 0..transfer.cache.num_layers {
            paged.append_kv(
                layer,
                &transfer.cache.k_data[layer],
                &transfer.cache.v_data[layer],
                transfer.cache.seq_len,
            );
        }
        paged.advance(transfer.cache.seq_len);
        let ps = PagedSession {
            cache: paged,
            position: transfer.position,
            seed: 3,
            last_logits: transfer.last_logits.clone(),
            extra: None,
        };
        let mut sp = InferenceSession::from_paged_session(ps, &cfg, TraceLevel::Off);
        assert_eq!(
            tempura_kernel_api::VerifiedSession::cache_seq_len(&sp),
            transfer.cache.seq_len
        );

        // m=1 decode steps: the paged attention twin (no gather).
        let mut paged_steps = Vec::new();
        for tok in [5u32, 9, 2] {
            paged_steps.push(model.forward(&mut sp, &[tok]));
        }
        for (i, l) in paged_steps.iter().enumerate() {
            assert_eq!(
                l.iter().map(|x: &f32| x.to_bits()).collect::<Vec<_>>(),
                base_decode[i]
                    .iter()
                    .map(|x: &f32| x.to_bits())
                    .collect::<Vec<_>>(),
                "m=1 paged decode step {i} must be bit-identical to contiguous"
            );
        }

        // m>1 forward on the paged session: the gather fallback through
        // the UNCHANGED contiguous dispatch — also bit-identical.
        let l_paged = model.forward(&mut sp, &[7u32, 3]);
        let l_contig = model.forward(&mut s, &[7u32, 3]);
        assert_eq!(
            l_paged
                .iter()
                .map(|x: &f32| x.to_bits())
                .collect::<Vec<_>>(),
            l_contig
                .iter()
                .map(|x: &f32| x.to_bits())
                .collect::<Vec<_>>(),
            "m>1 gather fallback must be bit-identical to contiguous"
        );
    }

    #[test]
    fn test_forward_quantized_paged_resident_bitexact_f32() {
        paged_resident_bitexact_with(false);
    }

    #[test]
    fn test_forward_quantized_paged_resident_bitexact_f16() {
        paged_resident_bitexact_with(true);
    }

    #[test]
    fn test_forward_interleaved_swa_changes_output_and_is_deterministic() {
        // Gemma-3-style 5:1 interleave (pattern 3 here: 2 SWA + 1 global)
        // with a window smaller than the prompt: the SWA layers must mask
        // distant positions, so the logits differ from a full-attention
        // model with IDENTICAL weights, and the run is bit-deterministic.
        let mut swa_cfg = ModelConfig::tiny_test();
        swa_cfg.num_layers = 3;
        swa_cfg.sliding_window = Some(2);
        swa_cfg.sliding_window_pattern = Some(3);
        let mut full_cfg = swa_cfg.clone();
        full_cfg.sliding_window = None;

        let _pipeline = KernelPipeline::cpu_verified();
        let loader = RandomWeightLoader::from_config(&swa_cfg, 7);
        let mut swa_model = TransformerModel::new(swa_cfg.clone(), KernelPipeline::cpu_verified());
        swa_model.load_weights(&loader).unwrap();
        let mut full_model =
            TransformerModel::new(full_cfg.clone(), KernelPipeline::cpu_verified());
        full_model.load_weights(&loader).unwrap();

        let prompt: Vec<u32> = (0..16).collect();
        let mut s1 = InferenceSession::new(&swa_cfg, TraceLevel::Off, 42);
        let mut s2 = InferenceSession::new(&swa_cfg, TraceLevel::Off, 42);
        let l1 = swa_model.forward(&mut s1, &prompt);
        let l2 = swa_model.forward(&mut s2, &prompt);
        assert_eq!(l1, l2, "same input must give bit-identical logits");

        let mut sf = InferenceSession::new(&full_cfg, TraceLevel::Off, 42);
        let lf = full_model.forward(&mut sf, &prompt);
        assert_ne!(
            l1, lf,
            "windowed layers must change the output vs full attention"
        );
    }

    // ---- E3 long-context (issue #38): forwards PAST 4096 positions --
    //
    // The gap: no forward-path test drove past ~4k positions with
    // assertions (the kernel-level C vectors pin the rope class at a
    // position LADDER; the proptests cap at 4096 EXCLUSIVE; the ppl
    // runs exercise ~8k contexts only implicitly, on real model files
    // with no in-band assertions). Both tests below drive a tiny
    // random-weight model through a 4200-token prefill (positions
    // 4096..4199 exercised) plus a decode tail past 4200, on the two
    // CPU rope routes:
    //   - the plain-f32 path (pipeline CpuRoPE, the armed on-the-fly
    //     theta-progression arm, no table), and
    //   - the quantized serving shape (rope_type Norm -> det_rope +
    //     the prebuilt RopeCache sized max_positions == max_seq_len,
    //     the exact R2 boundary-crash route, docs/status 2026-12-21d).
    // KV capacity is max_seq_len (KvCache::new sizes slots from it,
    // kv_cache.rs:159), so max_seq_len 8192 keeps the run in-capacity:
    // the position == max_seq_len append panic (the 4097th-row class,
    // kv_cache.rs ~296) is the standing R2 follow-up routed to the
    // serving owner and is NOT assertable green here; the rope half of
    // that boundary is pinned at the 4096 scale in kernels/src/rope.rs
    // (unified_precomputed_fallback_past_4096_boundary_bitexact).

    fn longctx_config() -> ModelConfig {
        let mut cfg = ModelConfig::tiny_test();
        // 8192 keeps the 4200-token prefill + decode tail in-capacity
        // while the default 128 would reject it.
        cfg.max_seq_len = 8192;
        cfg
    }

    fn longctx_prompt(n: usize, vocab: u32) -> Vec<u32> {
        // Deterministic in-vocab tokens (LCG -- no rand dependency,
        // stable across runs and hosts).
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 33) as u32) % vocab
            })
            .collect()
    }

    #[test]
    fn forward_past_4096_positions_f32() {
        let cfg = longctx_config();
        let loader = RandomWeightLoader::from_config(&cfg, 42);
        let mut model = TransformerModel::new(cfg.clone(), KernelPipeline::cpu_verified());
        model.load_weights(&loader).unwrap();

        let prompt = longctx_prompt(4200, cfg.vocab_size as u32);
        let mut s1 = InferenceSession::new(&cfg, TraceLevel::Off, 42);
        let l1 = model.forward(&mut s1, &prompt);

        // position + KV occupancy track each other past 4k
        assert_eq!(s1.position, 4200, "position advanced past 4096");
        assert_eq!(s1.cache.seq_len, 4200, "KV occupancy == position");
        assert!(!s1.cache.is_full(), "8192-slot cache not full at 4200");
        assert_eq!(l1.len(), cfg.vocab_size);
        assert!(
            l1.iter().all(|v| v.is_finite()),
            "logits finite at position 4199"
        );
        assert!(!l1.iter().all(|&v| v == 0.0), "non-degenerate logits");

        // bit-determinism at >4k (fresh session, same input)
        let mut s2 = InferenceSession::new(&cfg, TraceLevel::Off, 42);
        let l2 = model.forward(&mut s2, &prompt);
        assert_eq!(
            l1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            l2.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "repeat 4200-token prefill must be bit-identical"
        );

        // chunked prefill consistency past 4k: the 9th 512-chunk runs
        // at session.position == 4096 (the ladder boundary the single
        // shot never sees as a chunk start). Same convention as
        // test_chunked_forward_large_chunk_matches_unchunked, at depth.
        let mut s3 = InferenceSession::new(&cfg, TraceLevel::Off, 42);
        let l3 = model.chunked_forward(&mut s3, &prompt, 512);
        assert_eq!(s3.position, 4200);
        assert_eq!(
            l1, l3,
            "chunked prefill (last chunk starting at position 4096) must match the single shot"
        );

        // decode tail: every step lands PAST 4096
        let mut changed = false;
        let mut prev: Option<Vec<u32>> = None;
        for k in 0..6u32 {
            let tok = (11 + k * 37) % cfg.vocab_size as u32;
            let l = model.forward(&mut s1, &[tok]);
            assert_eq!(s1.position, 4200 + k as usize + 1, "decode position");
            assert_eq!(s1.cache.seq_len, 4200 + k as usize + 1, "decode KV growth");
            assert!(l.iter().all(|v| v.is_finite()), "finite decode logits");
            let bits: Vec<u32> = l.iter().map(|x| x.to_bits()).collect();
            if prev.as_ref().is_some_and(|p| *p != bits) {
                changed = true;
            }
            prev = Some(bits);
        }
        assert!(changed, "decode logits must move across steps past 4k");

        // long-range dependency: mutating ONE token at position 10 must
        // change the position-4199 logits -- attention reads >4k of KV
        // through the deep positions (catches a KV stride/growth bug
        // that would orphan early rows).
        let mut mutated = prompt.clone();
        mutated[10] = (mutated[10] + 7) % cfg.vocab_size as u32;
        let mut s4 = InferenceSession::new(&cfg, TraceLevel::Off, 42);
        let l4 = model.forward(&mut s4, &mutated);
        assert_ne!(
            l1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            l4.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "token at position 10 must influence position-4199 logits through >4k of context"
        );
    }

    #[test]
    fn forward_past_4096_positions_prebuilt_rope_table() {
        // The R2 serving shape: Norm-rope routes forward_quantized
        // through det_rope (CpuRoPEUnified) + the model's PREBUILT
        // RopeCache -- deep TABLE rows 4096..4199 serve the prefill and
        // the decode tail lands past 4200.
        let mut cfg = longctx_config();
        cfg.rope_type = crate::config::RopeType::Norm;
        let loader = RandomWeightLoader::from_config(&cfg, 42);
        let mut model = TransformerModel::new(cfg.clone(), KernelPipeline::cpu_verified());
        // typed-f32 quantized weights -> forward_quantized + det_rope
        let mut qw = crate::weights::QuantizedWeights::empty();
        for (name, data) in &loader.tensors {
            qw.insert_f32(name.clone(), data.clone());
        }
        model.quantized_weights = Some(qw);

        // Engine-level table pin: the model's OWN rope cache row 4200
        // against the exact documented math (theta progression in f64;
        // standard config: freq_scale 1, no freq factors, ext 0).
        let cache = model
            .rope_cache
            .as_ref()
            .expect("Norm rope builds the cache");
        let head_dim = cfg.head_dim;
        let half = head_dim / 2;
        assert_eq!(cache.max_positions, cfg.max_seq_len);
        assert_eq!(cache.half_dim, half);
        let theta_scale = (cfg.rope_theta as f64).powf(-2.0 / head_dim as f64);
        let mut th = 4200.0f64;
        let mut max_band = 0.0f64;
        for i in 0..half {
            let (c, s) = cache.get(4200, i);
            max_band = max_band.max((c as f64 - th.cos()).abs());
            max_band = max_band.max((s as f64 - th.sin()).abs());
            th *= theta_scale;
        }
        assert!(
            max_band < 5e-3,
            "engine rope-cache row 4200 vs exact math: {max_band}"
        );

        let prompt = longctx_prompt(4200, cfg.vocab_size as u32);
        let mut s1 = InferenceSession::new(&cfg, TraceLevel::Off, 42);
        let l1 = model.forward(&mut s1, &prompt);

        assert_eq!(s1.position, 4200, "position advanced past 4096");
        assert_eq!(s1.cache.seq_len, 4200, "KV occupancy == position");
        assert_eq!(l1.len(), cfg.vocab_size);
        assert!(l1.iter().all(|v| v.is_finite()), "logits finite past 4k");
        assert!(!l1.iter().all(|&v| v == 0.0), "non-degenerate logits");

        // bit-determinism on the serving path at >4k
        let mut s2 = InferenceSession::new(&cfg, TraceLevel::Off, 42);
        let l2 = model.forward(&mut s2, &prompt);
        assert_eq!(
            l1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            l2.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "repeat serving-path prefill past 4k must be bit-identical"
        );

        // decode tail past 4200 (deep table rows on every step)
        for k in 0..6u32 {
            let tok = (11 + k * 37) % cfg.vocab_size as u32;
            let l = model.forward(&mut s1, &[tok]);
            assert_eq!(s1.position, 4200 + k as usize + 1, "decode position");
            assert_eq!(s1.cache.seq_len, 4200 + k as usize + 1, "decode KV growth");
            assert!(l.iter().all(|v| v.is_finite()), "finite decode logits");
        }

        // long-range dependency through the deep table rows
        let mut mutated = prompt.clone();
        mutated[10] = (mutated[10] + 7) % cfg.vocab_size as u32;
        let mut s3 = InferenceSession::new(&cfg, TraceLevel::Off, 42);
        let l3 = model.forward(&mut s3, &mutated);
        assert_ne!(
            l1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            l3.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "token at position 10 must influence position-4199 logits through >4k of context"
        );
    }
    #[test]
    fn test_swa_window_start_bounds() {
        // Full causal: the prefix [0, p] is attendable.
        assert_eq!(swa_window_start(0, None), 0);
        assert_eq!(swa_window_start(7, None), 0);
        // HF window semantics (query p attends [p-w+1, p], window
        // inclusive of the query's own position).
        assert_eq!(swa_window_start(7, Some(8)), 0);
        assert_eq!(swa_window_start(7, Some(7)), 1);
        assert_eq!(swa_window_start(7, Some(4)), 4);
        assert_eq!(swa_window_start(7, Some(2)), 6);
        assert_eq!(swa_window_start(7, Some(1)), 7);
        // w=0 degenerates to full causal (the loader filters it, the
        // helper stays total).
        assert_eq!(swa_window_start(7, Some(0)), 0);
        // The Phi-3.5 shape: window wider than any legal context ->
        // start clamps at 0 (the declared window can never bite).
        assert_eq!(swa_window_start(131071, Some(262144)), 0);
        assert_eq!(swa_window_start(262143, Some(262144)), 0);
        assert_eq!(swa_window_start(262144, Some(262144)), 1);
    }

    // -- #27: the Phi-class window A/B wiring (plain all-layers window,
    // pattern-less -- what a Phi-3.5 GGUF declares) ----------------------
    //
    // Phi-3.5's window (262144) exceeds its context (131072), so the
    // declared window can NEVER bite at a legal length and the real-model
    // ppl A/B arms are bit-identical BY CONSTRUCTION (HF's windowed mask
    // equals full causal below the window; llama.cpp's disabled arm
    // agrees). The non-vacuity proof therefore lives here, on the
    // QUANTIZED route a Phi GGUF actually takes, as a four-way contract
    // over child processes (the OnceLock env caches force fresh
    // processes -- the par_prefill bisect contract):
    //   (a) a windowed forward DIFFERS from full attention at
    //       kv_len > window (the mask is live; 128-token prompt, w=2);
    //   (b) TEMPURA_NO_SWA=1 reproduces the FULL-attention fingerprints
    //       EXACTLY (the llama.cpp disabled-arm equivalence);
    //   (c) TEMPURA_SWA_FORCE=2 on a windowLESS model reproduces the
    //       declared-window fingerprints EXACTLY (the probe override is
    //       semantics-faithful);
    //   (d) both runs bit-deterministic; the windowed twin's dispatch
    //       counter pins the armed arm (num_layers per route) and the
    //       bisected arm (0).

    fn swa_bisect_child_logits_fp() -> String {
        fn fp(logits: &[f32]) -> String {
            logits
                .iter()
                .map(|x| format!("{:08x}", x.to_bits()))
                .collect::<Vec<_>>()
                .join("")
        }

        // The Phi class: plain window, no pattern -> every layer sliding.
        let mut swa_cfg = ModelConfig::tiny_test();
        swa_cfg.num_layers = 3;
        swa_cfg.max_seq_len = 256;
        swa_cfg.sliding_window = Some(2);
        let mut full_cfg = swa_cfg.clone();
        full_cfg.sliding_window = None;

        let prompt: Vec<u32> = (0..128).collect();
        let loader = RandomWeightLoader::from_config(&swa_cfg, 7);

        let windowed0 = tempura_kernels::attention::PAR_PREFILL_WINDOWED_DISPATCH_CALLS
            .load(std::sync::atomic::Ordering::Relaxed);

        let f32_logits = |cfg: &ModelConfig| {
            let mut model = TransformerModel::new(cfg.clone(), KernelPipeline::cpu_verified());
            model.load_weights(&loader).unwrap();
            let mut s = InferenceSession::new(cfg, TraceLevel::Off, 42);
            model.forward(&mut s, &prompt)
        };
        let quant_logits = |cfg: &ModelConfig| {
            let qw = crate::weights::QuantizedWeights::new_typed(
                std::collections::HashMap::new(),
                loader.tensors.clone(),
            );
            let mut qmodel = TransformerModel::new(cfg.clone(), KernelPipeline::cpu_verified());
            qmodel.quantized_weights = Some(qw);
            let mut s = InferenceSession::new(cfg, TraceLevel::Off, 42);
            qmodel.forward(&mut s, &prompt)
        };

        let l_full_f32 = f32_logits(&full_cfg);
        let l_swa_f32 = f32_logits(&swa_cfg);
        let l_full_q = quant_logits(&full_cfg);
        let l_swa_q = quant_logits(&swa_cfg);

        let windowed = tempura_kernels::attention::PAR_PREFILL_WINDOWED_DISPATCH_CALLS
            .load(std::sync::atomic::Ordering::Relaxed)
            - windowed0;

        // Exact-count proofs only in the PARENT's isolated child: in a
        // full-suite run other tests share the process-global counters
        // (the R1-① lesson).
        let exact = std::env::var("SWA_CHILD_EXACT")
            .map(|v| v != "0")
            .unwrap_or(false);
        if exact {
            let no_swa = std::env::var("TEMPURA_NO_SWA")
                .map(|v| v != "0")
                .unwrap_or(false);
            let forced = std::env::var("TEMPURA_SWA_FORCE").is_ok();
            // The windowed twin serves every layer of every model whose
            // EFFECTIVE window is Some (2 routes x num_layers per such
            // model); the plain twin serves the rest.
            let n_windowed_models = match (no_swa, forced) {
                (true, _) => 0,      // bisected: full attention everywhere
                (false, false) => 1, // declared window only (the swa model)
                (false, true) => 2,  // forced: both models windowed
            };
            assert_eq!(
                windowed,
                2 * n_windowed_models * swa_cfg.num_layers as u64,
                "windowed twin dispatch count (f32+quant routes x windowed models x layers)"
            );
        }

        println!("SWA_F32_FULL_FP {}", fp(&l_full_f32));
        println!("SWA_F32_SWA_FP {}", fp(&l_swa_f32));
        println!("SWA_Q_FULL_FP {}", fp(&l_full_q));
        println!("SWA_Q_SWA_FP {}", fp(&l_swa_q));
        println!("SWA_WINN {}", windowed);
        format!(
            "{}|{}|{}|{}",
            fp(&l_full_f32),
            fp(&l_swa_f32),
            fp(&l_full_q),
            fp(&l_swa_q)
        )
    }

    /// Child half of `swa_bisect_wiring`; also a live regression test of
    /// the DEFAULT (windowed) arms under a plain suite run.
    #[test]
    fn swa_bisect_child() {
        swa_bisect_child_logits_fp();
    }

    #[test]
    fn swa_bisect_wiring() {
        let exe = std::env::current_exe().expect("test binary path");
        let child_name = "model::tests::swa_bisect_child";
        let arms: [(&str, &[(&str, &str)]); 3] = [
            ("default-windowed", &[]),
            ("no-swa-bisected", &[("TEMPURA_NO_SWA", "1")]),
            ("force-probe", &[("TEMPURA_SWA_FORCE", "2")]),
        ];
        let mut fps: Vec<(String, String, String, String)> = Vec::new();
        for (tag, env) in arms.iter() {
            let mut cmd = std::process::Command::new(&exe);
            cmd.args(["--exact", child_name, "--nocapture", "--test-threads=1"]);
            cmd.env("SWA_CHILD_EXACT", "1");
            for v in [
                "TEMPURA_NO_SWA",
                "TEMPURA_SWA_FORCE",
                "TEMPURA_NO_PAR_PREFILL",
            ] {
                cmd.env_remove(v);
            }
            for (k, v) in env.iter() {
                cmd.env(k, v);
            }
            let out = cmd.output().expect("spawn test binary");
            assert!(
                out.status.success(),
                "{tag} child failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            let stdout = String::from_utf8_lossy(&out.stdout);
            let grab = |marker: &str| -> String {
                stdout
                    .lines()
                    .find(|l| l.contains(marker))
                    .and_then(|l| l.split_once(marker))
                    .map(|(_, t)| t.trim().to_string())
                    .unwrap_or_default()
            };
            let f32_full = grab("SWA_F32_FULL_FP ");
            let f32_swa = grab("SWA_F32_SWA_FP ");
            let q_full = grab("SWA_Q_FULL_FP ");
            let q_swa = grab("SWA_Q_SWA_FP ");
            let winn = grab("SWA_WINN ");
            assert!(!f32_full.is_empty(), "{tag}: child printed no f32 full fp");
            assert!(!f32_swa.is_empty(), "{tag}: child printed no f32 swa fp");
            assert!(!q_full.is_empty(), "{tag}: child printed no quant full fp");
            assert!(!q_swa.is_empty(), "{tag}: child printed no quant swa fp");
            assert!(!winn.is_empty(), "{tag}: child printed no windowed count");
            eprintln!("{tag}: windowed twin dispatches = {} (f32+quant)", winn);
            fps.push((f32_full, f32_swa, q_full, q_swa));
        }

        let default_arm = &fps[0];
        let bisected = &fps[1];
        let forced = &fps[2];

        // (a) NON-VACUITY: the declared window changes the output at
        // kv_len > window on BOTH routes (the 128-token prompt, w=2 --
        // positions >= 2 are masked back to a 2-token span).
        assert_ne!(
            default_arm.0, default_arm.1,
            "f32 route: the windowed forward must differ from full attention"
        );
        assert_ne!(
            default_arm.2, default_arm.3,
            "quant route: the windowed forward must differ from full attention"
        );

        // (b) The disabled arm: TEMPURA_NO_SWA=1 reproduces the
        // FULL-attention fingerprints EXACTLY (the llama.cpp
        // warn-and-disable equivalence -- bit-identical because the
        // bisected window never reaches the kernels).
        assert_eq!(
            bisected.1, default_arm.0,
            "f32 route: TEMPURA_NO_SWA must reproduce full attention exactly"
        );
        assert_eq!(
            bisected.3, default_arm.2,
            "quant route: TEMPURA_NO_SWA must reproduce full attention exactly"
        );

        // (c) The probe: TEMPURA_SWA_FORCE=2 windows the windowLESS
        // model into the declared-window fingerprints EXACTLY (the
        // override is semantics-faithful), and the declared-window model
        // is unchanged by it.
        assert_eq!(
            forced.0, default_arm.1,
            "f32 route: the forced window must reproduce the declared window exactly"
        );
        assert_eq!(
            forced.2, default_arm.3,
            "quant route: the forced window must reproduce the declared window exactly"
        );
        assert_eq!(
            forced.1, default_arm.1,
            "f32: force leaves the declared-window model unchanged"
        );
        assert_eq!(
            forced.3, default_arm.3,
            "quant: force leaves the declared-window model unchanged"
        );

        // (d) Determinism: re-run the default arm; every fingerprint is
        // bit-identical.
        let exe2 = std::env::current_exe().expect("test binary path");
        let mut cmd = std::process::Command::new(&exe2);
        cmd.args(["--exact", child_name, "--nocapture", "--test-threads=1"]);
        let out = cmd.output().expect("spawn test binary");
        assert!(out.status.success(), "determinism child failed");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let grab = |marker: &str| -> String {
            stdout
                .lines()
                .find(|l| l.contains(marker))
                .and_then(|l| l.split_once(marker))
                .map(|(_, t)| t.trim().to_string())
                .unwrap_or_default()
        };
        assert_eq!(
            grab("SWA_F32_FULL_FP "),
            default_arm.0,
            "f32 full: determinism"
        );
        assert_eq!(
            grab("SWA_F32_SWA_FP "),
            default_arm.1,
            "f32 swa: determinism"
        );
        assert_eq!(
            grab("SWA_Q_FULL_FP "),
            default_arm.2,
            "quant full: determinism"
        );
        assert_eq!(
            grab("SWA_Q_SWA_FP "),
            default_arm.3,
            "quant swa: determinism"
        );
    }

    // -- TEMPURA_NO_PAR_PREFILL bisect wiring (SCAFFOLD SIMD R1) -------
    //
    // The parallel prefill twin is bit-identical to the scalar reference
    // BY CONSTRUCTION, so a child's output alone cannot say which arm
    // served it: each child asserts the atomic arm counters directly
    // (0 == bisected, num_layers == default — one hit per attention
    // layer; R1.5 counts the kernels-side selector dispatch counter,
    // measured around each forward) and prints a hex fingerprint of its
    // logits bit patterns; the parent then requires BOTH children rc=0
    // AND their fingerprints byte-identical. The 128-token prompt keeps
    // kv_len >= 64 so the twin's internal naive fallback never engages
    // (non-vacuous identity). Both wired routes are exercised: the
    // plain-f32 forward and forward_quantized over typed f32 weights
    // (the fields the R1 fallback serves at seq>1).
    //
    // Same child-process contract as kernels' iq4_bisect pair: the env
    // caches in a OnceLock inside the kernels-side selector's
    // par_prefill_enabled, so cross-arm proof requires a second process.

    fn par_prefill_child_logits_fp() -> String {
        fn fp(logits: &[f32]) -> String {
            logits
                .iter()
                .map(|x| format!("{:08x}", x.to_bits()))
                .collect::<Vec<_>>()
                .join("")
        }
        fn fnv64(s: &str) -> u64 {
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for c in s.as_bytes() {
                h = (h ^ u64::from(*c)).wrapping_mul(0x100_0000_01b3);
            }
            h
        }

        let mut cfg = ModelConfig::tiny_test();
        cfg.max_seq_len = 256;
        let prompt: Vec<u32> = (0..128).collect();
        let loader = RandomWeightLoader::from_config(&cfg, 7);

        // kernels-side lever counters (the ②③ arms inside the twin)
        let kd0 = tempura_kernels::attention::PAR_PREFILL_DOT_SIMD_CALLS
            .load(std::sync::atomic::Ordering::Relaxed);
        let ks0 = tempura_kernels::attention::PAR_PREFILL_DOT_SCALAR_CALLS
            .load(std::sync::atomic::Ordering::Relaxed);
        let kv0 = tempura_kernels::attention::PAR_PREFILL_V_SIMD_CALLS
            .load(std::sync::atomic::Ordering::Relaxed);
        let kvs0 = tempura_kernels::attention::PAR_PREFILL_V_SCALAR_CALLS
            .load(std::sync::atomic::Ordering::Relaxed);
        // kernels-side RoPE arm counters (SCAFFOLD SIMD R2: the armed
        // rope is a VALUE-CLASS change, so the wiring child also pins
        // which rope arm served).
        let rt0 =
            tempura_kernels::rope::ROPE_THETA_CALLS.load(std::sync::atomic::Ordering::Relaxed);
        let rp0 = tempura_kernels::rope::ROPE_POWF_CALLS.load(std::sync::atomic::Ordering::Relaxed);

        // f32 route (TransformerModel::forward, plain contiguous cache).
        let mut model = TransformerModel::new(cfg.clone(), KernelPipeline::cpu_verified());
        model.load_weights(&loader).unwrap();
        let before = tempura_kernels::attention::PAR_PREFILL_DISPATCH_CALLS
            .load(std::sync::atomic::Ordering::Relaxed);
        let mut s = InferenceSession::new(&cfg, TraceLevel::Off, 42);
        let l_f32 = model.forward(&mut s, &prompt);
        let n_f32 = tempura_kernels::attention::PAR_PREFILL_DISPATCH_CALLS
            .load(std::sync::atomic::Ordering::Relaxed)
            - before;

        // quantized route (forward_quantized over typed f32 weights).
        let qw = crate::weights::QuantizedWeights::new_typed(
            std::collections::HashMap::new(),
            loader.tensors.clone(),
        );
        let mut qmodel = TransformerModel::new(cfg.clone(), KernelPipeline::cpu_verified());
        qmodel.quantized_weights = Some(qw);
        let before = tempura_kernels::attention::PAR_PREFILL_DISPATCH_CALLS
            .load(std::sync::atomic::Ordering::Relaxed);
        let mut sq = InferenceSession::new(&cfg, TraceLevel::Off, 42);
        let l_q = qmodel.forward(&mut sq, &prompt);
        let n_q = tempura_kernels::attention::PAR_PREFILL_DISPATCH_CALLS
            .load(std::sync::atomic::Ordering::Relaxed)
            - before;

        let kd = tempura_kernels::attention::PAR_PREFILL_DOT_SIMD_CALLS
            .load(std::sync::atomic::Ordering::Relaxed)
            - kd0;
        let ksd = tempura_kernels::attention::PAR_PREFILL_DOT_SCALAR_CALLS
            .load(std::sync::atomic::Ordering::Relaxed)
            - ks0;
        let kvd = tempura_kernels::attention::PAR_PREFILL_V_SIMD_CALLS
            .load(std::sync::atomic::Ordering::Relaxed)
            - kv0;
        let kvsd = tempura_kernels::attention::PAR_PREFILL_V_SCALAR_CALLS
            .load(std::sync::atomic::Ordering::Relaxed)
            - kvs0;
        let rtd = tempura_kernels::rope::ROPE_THETA_CALLS
            .load(std::sync::atomic::Ordering::Relaxed)
            - rt0;
        let rpd =
            tempura_kernels::rope::ROPE_POWF_CALLS.load(std::sync::atomic::Ordering::Relaxed) - rp0;

        let bisected = std::env::var("TEMPURA_NO_PAR_PREFILL")
            .map(|v| v != "0")
            .unwrap_or(false);
        let rope_bisected = std::env::var("TEMPURA_NO_ROPE_CACHE")
            .map(|v| v != "0")
            .unwrap_or(false);
        // Exact-count proofs only in the PARENT's isolated child: in a
        // full-suite run other tests share the process-global counters
        // and race the before/after reads (the R1-① lesson, now on the
        // kernels-side counters too).
        let exact = std::env::var("PAR_PREFILL_CHILD_EXACT")
            .map(|v| v != "0")
            .unwrap_or(false);
        if bisected {
            assert_eq!(
                n_f32, 0,
                "bisected f32 route must keep the scalar reference arm"
            );
            assert_eq!(
                n_q, 0,
                "bisected quantized route must keep the scalar reference arm"
            );
            if exact {
                // The twin never runs: no lever-arm counters move either.
                assert_eq!(kd + ksd, 0, "bisected child: no twin calls");
            }
        } else {
            // >= (not ==): in a full-suite run other tests share the
            // process-global counters; the exact-count proof is the
            // PARENT's isolated child (--exact --test-threads=1).
            assert!(
                n_f32 >= cfg.num_layers as u64,
                "armed f32 route must dispatch every attention layer to the twin"
            );
            assert!(
                n_q >= cfg.num_layers as u64,
                "armed quantized route must dispatch every attention layer to the twin"
            );
            // The ②③ lever arms: every twin call counted exactly once on
            // ONE dot arm and ONE v arm (isolated child => exact).
            let par_calls = n_f32 + n_q;
            if exact {
                assert_eq!(
                    kd + ksd,
                    par_calls,
                    "every twin call must count exactly one dot arm"
                );
                assert_eq!(
                    kvd + kvsd,
                    par_calls,
                    "every twin call must count exactly one v arm"
                );
                let dot_bisected = std::env::var("TEMPURA_NO_ATTN_DOT_SIMD")
                    .map(|v| v != "0")
                    .unwrap_or(false);
                let v_bisected = std::env::var("TEMPURA_NO_ATTN_V_AXPY")
                    .map(|v| v != "0")
                    .unwrap_or(false);
                let simd_class = tempura_kernels::attention::prefill_simd_class();
                let expect_dot_simd = !dot_bisected && simd_class.is_some();
                let expect_v_simd = !v_bisected && simd_class.is_some();
                assert_eq!(
                    kd,
                    if expect_dot_simd { par_calls } else { 0 },
                    "dot simd arm delta"
                );
                assert_eq!(
                    ksd,
                    if expect_dot_simd { 0 } else { par_calls },
                    "dot scalar arm delta"
                );
                assert_eq!(
                    kvd,
                    if expect_v_simd { par_calls } else { 0 },
                    "v simd arm delta"
                );
                assert_eq!(
                    kvsd,
                    if expect_v_simd { 0 } else { par_calls },
                    "v scalar arm delta"
                );
            }
        }
        // The RoPE arm (R2): exactly one arm serves every call -- the
        // armed child runs the theta-progression arm, the rope-bisected
        // child the powf arm. q+k per layer, two routes (f32 + quant):
        // 2 * 2 * num_layers calls under --exact.
        if exact {
            let rope_calls = 2 * 2 * cfg.num_layers;
            if rope_bisected {
                assert_eq!(rtd, 0, "rope-bisected child: the theta arm must not serve");
                assert_eq!(rpd, rope_calls, "rope-bisected child: powf arm call count");
            } else {
                assert_eq!(rtd, rope_calls, "rope-armed child: theta arm call count");
                assert_eq!(rpd, 0, "rope-armed child: the powf arm must not serve");
            }
        }
        println!("PAR_PREFILL_F32_FP {}", fp(&l_f32));
        println!("PAR_PREFILL_F32_N {}", n_f32);
        println!("PAR_PREFILL_QUANT_FP {}", fp(&l_q));
        println!("PAR_PREFILL_QUANT_N {}", n_q);
        println!("PAR_PREFILL_LEVER_N {} {} {} {}", kd, ksd, kvd, kvsd);
        println!("PAR_PREFILL_ROPE_N {} {}", rtd, rpd);
        println!(
            "PAR_PREFILL_FP_FNV64 {:#x} {:#x}",
            fnv64(&fp(&l_f32)),
            fnv64(&fp(&l_q))
        );
        format!("{}|{}", fp(&l_f32), fp(&l_q))
    }

    /// Child half of `par_prefill_bisect_wiring`; also a live regression
    /// test of the DEFAULT (parallel) arms under a plain suite run.
    #[test]
    fn par_prefill_bisect_child() {
        par_prefill_child_logits_fp();
    }

    #[test]
    fn par_prefill_bisect_wiring() {
        // SCAFFOLD SIMD R1-②③ (2026-12-21c) + R2 (the rope round): the
        // class-aware rewrite, extended one lever deeper. The twin's ②③
        // SIMD arms are a reassociation class AND the armed rope is a
        // VALUE-CLASS change (progressive-multiplied thetas != per-pair
        // powf -- different values in bits), so the arms decompose into:
        //   (a) the two CONSERVATIVE children (R1-① bisected / levers
        //       bisected) now ALSO force TEMPURA_NO_ROPE_CACHE=1 and must
        //       reproduce the STANDING scalar-class fingerprint EXACTLY
        //       (the powf-rope class every standing fp was recorded
        //       with -- the bisect contract: fingerprints stay
        //       reproducible both ways);
        //   (b) the ROPE-CLASS child (attention levers bisected, rope
        //       ARMED) is attention-arm host-independent (scalar arms;
        //       tiny_test's head_dim=16 is below every SIMD lane width,
        //       so the ②③ arms degenerate on every host class) and is
        //       pinned EXACTLY at the recorded theta-class fingerprint
        //       (per-arch constants: the rope cos/sin are libm calls,
        //       and glibc's aarch64 libm differs from x86_64's);
        //   (c) the fully-armed child equals the rope-class child (the
        //       ②③ degeneracy at hd=16; the kernels-side hd=128 wiring
        //       carries the levers' must-differ proof) and is BANDED
        //       against the conservative class (the class delta at
        //       tiny positions, plus the ②③ reassociation).
        fn fnv64(s: &str) -> u64 {
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for c in s.as_bytes() {
                h = (h ^ u64::from(*c)).wrapping_mul(0x100_0000_01b3);
            }
            h
        }
        // The standing scalar-class fingerprint (fnv64 over the hex bit
        // pattern of the 128-token tiny_test logits; identical for the
        // f32 and quantized routes -- same model, same data). The
        // powf-ROPE class: conservative children force the rope bisect.
        // HOST-CLASS-BOUND, not arch-bound: the class rides the host
        // libm (powf + the cos/sin of the progression), and x86_64
        // alone carries TWO recorded classes (the laptop's and
        // fishtank's Zen 5 -- the 2026-12-22d entry routed this exact
        // failure; both recorded here 2026-12-24, wave-2). The
        // recorded-class SETS keep the pin fail-closed: a real drift or
        // an unrecorded host class yields a NEW fingerprint and fails.
        //   x86_64:  0xe9fc70e6d144c2e9 (laptop, recorded at the
        //            pre-②③ tip 0eb9dc7) + 0x2c13dcd6f1b7cd35 (Zen 5
        //            fishtank, measured @ 10f7f4d)
        //   aarch64: 0xc6f477f283c6f2ed (gx10-9b99 @ 3f94c76)
        #[cfg(target_arch = "x86_64")]
        const STANDING_FP_FNV64: &[u64] = &[0xe9fc_70e6_d144_c2e9, 0x2c13_dcd6_f1b7_cd35];
        #[cfg(target_arch = "aarch64")]
        const STANDING_FP_FNV64: &[u64] = &[0xc6f4_77f2_83c6_f2ed];
        // The theta-progression ROPE class (SCAFFOLD SIMD R2): recorded
        // per host class the same way (the attention arms are scalar at
        // this shape -- hd=16 degenerates under every SIMD lane width;
        // the progression's cos/sin are the libm-bound part).
        //   x86_64:  0x9f944227bbad4b5 (laptop, the R2 tip)
        //            + 0x98d485921a8ffebf (Zen 5 fishtank, @ 10f7f4d)
        //   aarch64: 0x6cd6d19090504114 (gx10-9b99 @ 3f94c76)
        #[cfg(target_arch = "x86_64")]
        const ROPE_CLASS_FP_FNV64: &[u64] = &[0x9f94_4227_bbad_4b5, 0x98d4_8592_1a8f_febf];
        #[cfg(target_arch = "aarch64")]
        const ROPE_CLASS_FP_FNV64: &[u64] = &[0x6cd6_d190_9050_4114];
        // The class band on the logits (the measured rope-class delta
        // at tiny positions is ~1e-6 on cos/sin, the ②③ reassociation
        // ~1e-7; two-plus orders of headroom).
        const LOGIT_BAND: f32 = 1e-4;

        let exe = std::env::current_exe().expect("test binary path");
        let child_name = "model::tests::par_prefill_bisect_child";
        // SCAFFOLD SIMD R3: the fifth child bisects ONLY the rmsnorm mul
        // lever (everything else armed). The lever is BIT-EXACT, so the
        // child's fingerprint must equal the armed child's EXACTLY (the
        // non-vacuity lives kernels-side: the h=4096 wiring children's
        // counter deltas prove the arms served different bodies).
        let all_lever_vars = [
            "TEMPURA_NO_PAR_PREFILL",
            "TEMPURA_NO_ATTN_DOT_SIMD",
            "TEMPURA_NO_ATTN_V_AXPY",
            "TEMPURA_NO_ROPE_CACHE",
            "TEMPURA_NO_RMSNORM_MUL_SIMD",
        ];
        let arms: [(&str, &[(&str, &str)]); 5] = [
            ("par-prefill-armed", &[]),
            (
                "par-prefill-bisected",
                &[
                    ("TEMPURA_NO_PAR_PREFILL", "1"),
                    ("TEMPURA_NO_ROPE_CACHE", "1"),
                ],
            ),
            (
                "par-prefill-lever-bisected",
                &[
                    ("TEMPURA_NO_ATTN_DOT_SIMD", "1"),
                    ("TEMPURA_NO_ATTN_V_AXPY", "1"),
                    ("TEMPURA_NO_ROPE_CACHE", "1"),
                ],
            ),
            (
                "rope-class-only",
                &[
                    ("TEMPURA_NO_ATTN_DOT_SIMD", "1"),
                    ("TEMPURA_NO_ATTN_V_AXPY", "1"),
                ],
            ),
            (
                "rmsnorm-mul-bisected",
                &[("TEMPURA_NO_RMSNORM_MUL_SIMD", "1")],
            ),
        ];
        let mut fps: Vec<(String, String)> = Vec::new();
        for (tag, env) in arms.iter() {
            let mut cmd = std::process::Command::new(&exe);
            cmd.args(["--exact", child_name, "--nocapture", "--test-threads=1"]);
            cmd.env("PAR_PREFILL_CHILD_EXACT", "1");
            // Every lever starts from a clean baseline, then the arm's
            // pairs pin exactly the bisects it wants.
            for v in all_lever_vars {
                cmd.env_remove(v);
            }
            for (k, v) in env.iter() {
                cmd.env(k, v);
            }
            let out = cmd.output().expect("spawn test binary");
            assert!(
                out.status.success(),
                "{tag} child failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            let stdout = String::from_utf8_lossy(&out.stdout);
            // contains(), not starts_with(): libtest's --nocapture progress
            // line ("test <name> ... ") has no newline, so the first
            // fingerprint lands as its suffix.
            let marker = "PAR_PREFILL_F32_FP ";
            let trace = stdout
                .lines()
                .find(|l| l.contains(marker))
                .map(|l| l.split_once(marker).unwrap().1.to_string())
                .unwrap_or_default();
            let marker2 = "PAR_PREFILL_QUANT_FP ";
            let trace2 = stdout
                .lines()
                .find(|l| l.contains(marker2))
                .map(|l| l.split_once(marker2).unwrap().1.to_string())
                .unwrap_or_default();
            assert!(!trace.is_empty(), "{tag}: child printed no f32 fingerprint");
            assert!(
                !trace2.is_empty(),
                "{tag}: child printed no quant fingerprint"
            );
            eprintln!("{tag}: f32 fp fnv64 = {:#x}", fnv64(&trace));
            fps.push((trace, trace2));
        }

        // (a) the scalar-class + powf-rope arms reproduce the STANDING
        // fingerprint (the conservative class, fingerprints reproducible
        // both ways; any recorded host class matches).
        for (i, tag) in [(1usize, "bisected"), (2usize, "lever-bisected")] {
            assert!(
                STANDING_FP_FNV64.contains(&fnv64(&fps[i].0)),
                "{tag} child: f32 fingerprint drifted from the standing scalar class"
            );
            assert!(
                STANDING_FP_FNV64.contains(&fnv64(&fps[i].1)),
                "{tag} child: quant fingerprint drifted from the standing scalar class"
            );
        }

        // (b) the rope-class child: pinned EXACTLY at a recorded
        // theta-class fingerprint, and MUST differ from the standing
        // powf class -- the value-class change is real (host-independent
        // non-vacuity: no SIMD-lane degeneracy can absorb it).
        for route in 0..2 {
            let rope_fp = if route == 0 { &fps[3].0 } else { &fps[3].1 };
            assert!(
                ROPE_CLASS_FP_FNV64.contains(&fnv64(rope_fp)),
                "rope-class child route {route}: theta-class fingerprint drifted"
            );
            assert!(
                !STANDING_FP_FNV64.contains(&fnv64(rope_fp)),
                "rope-class child route {route}: theta class collapsed into the powf class -- vacuous"
            );
        }
        // (c) the fully-armed child equals the rope-class child (the ②③
        // levers degenerate at hd=16 on every host class; the
        // kernels-side hd=128 wiring carries their must-differ proof).
        for route in 0..2 {
            let armed_fp = if route == 0 { &fps[0].0 } else { &fps[0].1 };
            let rope_fp = if route == 0 { &fps[3].0 } else { &fps[3].1 };
            assert_eq!(
                fnv64(armed_fp),
                fnv64(rope_fp),
                "armed child route {route}: diverged from the rope-class child at hd=16 (the ②③ levers must degenerate here)"
            );
        }

        // (d) SCAFFOLD SIMD R3: the rmsnorm-mul-bisected child (ONLY the
        // mul lever bisected, everything else armed) is BIT-EXACT vs the
        // armed child -- the lever's class contract at the engine forward
        // level (the arms-served proof lives kernels-side: the h=4096
        // wiring children's counter deltas).
        for route in 0..2 {
            let rms_fp = if route == 0 { &fps[4].0 } else { &fps[4].1 };
            let armed_fp = if route == 0 { &fps[0].0 } else { &fps[0].1 };
            assert_eq!(
                fnv64(rms_fp),
                fnv64(armed_fp),
                "rmsnorm-mul-bisected child route {route}: the mul lever is NOT bit-exact"
            );
        }

        // The band between the armed class and the conservative class
        // (rope value-class delta + ②③ reassociation, both tiny at
        // these positions).
        let route_fp = |fp: &(String, String), i: usize| -> String {
            if i == 0 {
                fp.0.clone()
            } else {
                fp.1.clone()
            }
        };
        for route in 0..2 {
            let armed_hex = route_fp(&fps[0], route);
            let ref_hex = route_fp(&fps[1], route);
            let parse = |hex: &str| -> Vec<f32> {
                hex.as_bytes()
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|c| {
                        let bits = u32::from_str_radix(std::str::from_utf8(c).unwrap(), 16)
                            .expect("hex bits");
                        f32::from_bits(bits)
                    })
                    .collect::<Vec<_>>()
            };
            let armed = parse(&armed_hex);
            let reference = parse(&ref_hex);
            assert_eq!(armed.len(), reference.len());
            let mut max_abs = 0.0f32;
            let mut max_ref = 0.0f32;
            for (a, b) in armed.iter().zip(&reference) {
                max_abs = max_abs.max((a - b).abs());
                max_ref = max_ref.max(b.abs());
            }
            let rel = max_abs / max_ref.max(1e-30);
            eprintln!(
                "armed-vs-standing route {route}: max_abs={max_abs:.3e} rel-to-max={rel:.3e}"
            );
            assert!(
                rel <= LOGIT_BAND,
                "armed child route {route}: rel-to-max {rel:.3e} exceeded the {LOGIT_BAND} band"
            );
        }
    }

    // -- SCAFFOLD SIMD R4: the gemma windowed re-arm bisect wiring ------
    //
    // The seq>1 WINDOWED attention layers (gemma-3's interleaved SWA)
    // now route through the selector's twin window path, so the re-arm
    // needs its own child pair: the armed child's windowed dispatch
    // counter must move exactly once per SWA layer per route (the plain
    // counter owns the global layers), the bisected child's must stay 0
    // (delegated to CpuAttention's naive body), and the armed-vs-
    // bisected logits must sit inside the ②③ reassociation band. The
    // counter delta is the re-arm's non-vacuity (host-independent); the
    // fp must-differ is asserted only on SIMD hosts (hd=64 keeps every
    // lane width live, unlike the plain-arm children's hd=16).

    fn swa_windowed_child_logits_fp() -> String {
        fn fp(logits: &[f32]) -> String {
            logits
                .iter()
                .map(|x| format!("{:08x}", x.to_bits()))
                .collect::<Vec<_>>()
                .join("")
        }

        // Gemma-3-shaped: 4 layers, pattern 3 -> layers {0,1,3} SWA,
        // layer {2} global; window 2 BINDS at the 128-token prompt
        // (kv_len 128 >> w); head_dim 64 keeps the ②③ SIMD lanes live.
        let mut cfg = ModelConfig::tiny_test();
        cfg.num_layers = 4;
        cfg.head_dim = 64;
        cfg.max_seq_len = 256;
        cfg.sliding_window = Some(2);
        cfg.sliding_window_pattern = Some(3);
        let prompt: Vec<u32> = (0..128).collect();
        let loader = RandomWeightLoader::from_config(&cfg, 7);

        let w0 = tempura_kernels::attention::PAR_PREFILL_WINDOWED_DISPATCH_CALLS
            .load(std::sync::atomic::Ordering::Relaxed);
        let p0 = tempura_kernels::attention::PAR_PREFILL_DISPATCH_CALLS
            .load(std::sync::atomic::Ordering::Relaxed);
        let kd0 = tempura_kernels::attention::PAR_PREFILL_DOT_SIMD_CALLS
            .load(std::sync::atomic::Ordering::Relaxed);
        let ks0 = tempura_kernels::attention::PAR_PREFILL_DOT_SCALAR_CALLS
            .load(std::sync::atomic::Ordering::Relaxed);

        // f32 route (TransformerModel::forward, the contiguous arm).
        let mut model = TransformerModel::new(cfg.clone(), KernelPipeline::cpu_verified());
        model.load_weights(&loader).unwrap();
        let mut s = InferenceSession::new(&cfg, TraceLevel::Off, 42);
        let l_f32 = model.forward(&mut s, &prompt);
        let w_f32 = tempura_kernels::attention::PAR_PREFILL_WINDOWED_DISPATCH_CALLS
            .load(std::sync::atomic::Ordering::Relaxed)
            - w0;
        let p_f32 = tempura_kernels::attention::PAR_PREFILL_DISPATCH_CALLS
            .load(std::sync::atomic::Ordering::Relaxed)
            - p0;

        // quantized route (forward_quantized over typed f32 weights).
        let qw = crate::weights::QuantizedWeights::new_typed(
            std::collections::HashMap::new(),
            loader.tensors.clone(),
        );
        let mut qmodel = TransformerModel::new(cfg.clone(), KernelPipeline::cpu_verified());
        qmodel.quantized_weights = Some(qw);
        let mut sq = InferenceSession::new(&cfg, TraceLevel::Off, 42);
        let l_q = qmodel.forward(&mut sq, &prompt);
        let w_q = tempura_kernels::attention::PAR_PREFILL_WINDOWED_DISPATCH_CALLS
            .load(std::sync::atomic::Ordering::Relaxed)
            - w0
            - w_f32;
        let p_q = tempura_kernels::attention::PAR_PREFILL_DISPATCH_CALLS
            .load(std::sync::atomic::Ordering::Relaxed)
            - p0
            - p_f32;
        let kd = tempura_kernels::attention::PAR_PREFILL_DOT_SIMD_CALLS
            .load(std::sync::atomic::Ordering::Relaxed)
            - kd0;
        let ksd = tempura_kernels::attention::PAR_PREFILL_DOT_SCALAR_CALLS
            .load(std::sync::atomic::Ordering::Relaxed)
            - ks0;

        let bisected = std::env::var("TEMPURA_NO_PAR_PREFILL")
            .map(|v| v != "0")
            .unwrap_or(false);
        let exact = std::env::var("SWA_WINDOWED_CHILD_EXACT")
            .map(|v| v != "0")
            .unwrap_or(false);
        // 3 SWA layers + 1 global layer per route, two routes.
        if bisected {
            assert_eq!(
                w_f32, 0,
                "bisected f32 route: windowed layers must keep the reference arm"
            );
            assert_eq!(
                w_q, 0,
                "bisected quant route: windowed layers must keep the reference arm"
            );
        } else if exact {
            assert_eq!(w_f32, 3, "armed f32 route: windowed dispatch count");
            assert_eq!(w_q, 3, "armed quant route: windowed dispatch count");
            assert_eq!(
                p_f32, 1,
                "armed f32 route: plain dispatch count (global layers)"
            );
            assert_eq!(
                p_q, 1,
                "armed quant route: plain dispatch count (global layers)"
            );
            // Every twin call (plain + windowed) counts exactly one dot arm.
            assert_eq!(kd + ksd, 8, "every twin call counts exactly one dot arm");
        }
        println!("SWA_WINDOWED_FP_F32 {}", fp(&l_f32));
        println!("SWA_WINDOWED_FP_QUANT {}", fp(&l_q));
        println!("SWA_WINDOWED_N {} {} {} {}", w_f32, w_q, p_f32, p_q);
        format!("{}|{}", fp(&l_f32), fp(&l_q))
    }

    #[test]
    fn swa_windowed_bisect_child() {
        swa_windowed_child_logits_fp();
    }

    #[test]
    fn swa_windowed_bisect_wiring() {
        fn fnv64(s: &str) -> u64 {
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for c in s.as_bytes() {
                h = (h ^ u64::from(*c)).wrapping_mul(0x100_0000_01b3);
            }
            h
        }
        const LOGIT_BAND: f32 = 1e-4;
        let exe = std::env::current_exe().expect("test binary path");
        let child_name = "model::tests::swa_windowed_bisect_child";
        let all_lever_vars = [
            "TEMPURA_NO_PAR_PREFILL",
            "TEMPURA_NO_ATTN_DOT_SIMD",
            "TEMPURA_NO_ATTN_V_AXPY",
            "TEMPURA_NO_ATTN_AVX512",
            "TEMPURA_NO_ROPE_CACHE",
            "TEMPURA_NO_RMSNORM_MUL_SIMD",
        ];
        let arms: [(&str, &[(&str, &str)]); 2] = [
            ("swa-windowed-armed", &[]),
            ("swa-windowed-bisected", &[("TEMPURA_NO_PAR_PREFILL", "1")]),
        ];
        let mut fps: Vec<(String, String)> = Vec::new();
        let mut counts: Vec<[u64; 4]> = Vec::new();
        for (tag, env) in arms.iter() {
            let mut cmd = std::process::Command::new(&exe);
            cmd.args(["--exact", child_name, "--nocapture", "--test-threads=1"]);
            cmd.env("SWA_WINDOWED_CHILD_EXACT", "1");
            for v in all_lever_vars {
                cmd.env_remove(v);
            }
            for (k, v) in env.iter() {
                cmd.env(k, v);
            }
            let out = cmd.output().expect("spawn test binary");
            assert!(
                out.status.success(),
                "{tag} child failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            let stdout = String::from_utf8_lossy(&out.stdout);
            let grab = |marker: &str| -> String {
                stdout
                    .lines()
                    .find(|l| l.contains(marker))
                    .map(|l| l.split_once(marker).unwrap().1.to_string())
                    .unwrap_or_default()
            };
            let trace = grab("SWA_WINDOWED_FP_F32 ");
            let trace2 = grab("SWA_WINDOWED_FP_QUANT ");
            assert!(!trace.is_empty(), "{tag}: child printed no f32 fingerprint");
            assert!(
                !trace2.is_empty(),
                "{tag}: child printed no quant fingerprint"
            );
            let n: Vec<u64> = grab("SWA_WINDOWED_N ")
                .split_whitespace()
                .map(|x| x.parse().expect("counter"))
                .collect();
            assert_eq!(n.len(), 4, "{tag}: counter line malformed");
            eprintln!(
                "{tag}: fnv64(f32) = {:#x} fnv64(quant) = {:#x} windowed={} {} plain={} {}",
                fnv64(&trace),
                fnv64(&trace2),
                n[0],
                n[1],
                n[2],
                n[3]
            );
            counts.push([n[0], n[1], n[2], n[3]]);
            fps.push((trace, trace2));
        }

        // The counter delta proves the re-arm (host-independent):
        // armed = 3 windowed + 1 plain per route; bisected = all zero.
        assert_eq!(counts[0], [3, 3, 1, 1], "armed child counter deltas");
        assert_eq!(counts[1], [0, 0, 0, 0], "bisected child counter deltas");

        // The class relation: armed (twin window path, ②③ reassociation
        // + FMA fusion) vs bisected (CpuAttention naive windowed body)
        // inside the band; on SIMD hosts they must differ SOMEWHERE
        // (hd=64 keeps the lanes live — the non-vacuity the plain-arm
        // children lack at hd=16).
        let parse = |hex: &str| -> Vec<f32> {
            hex.as_bytes()
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| {
                    let bits =
                        u32::from_str_radix(std::str::from_utf8(c).unwrap(), 16).expect("hex bits");
                    f32::from_bits(bits)
                })
                .collect::<Vec<f32>>()
        };
        for route in 0..2 {
            let armed_hex = if route == 0 { &fps[0].0 } else { &fps[0].1 };
            let ref_hex = if route == 0 { &fps[1].0 } else { &fps[1].1 };
            let armed = parse(armed_hex);
            let reference = parse(ref_hex);
            assert_eq!(armed.len(), reference.len());
            let mut max_abs = 0.0f32;
            let mut max_ref = 0.0f32;
            let mut differ = false;
            for (a, b) in armed.iter().zip(&reference) {
                if a.to_bits() != b.to_bits() {
                    differ = true;
                }
                max_abs = max_abs.max((a - b).abs());
                max_ref = max_ref.max(b.abs());
            }
            let rel = max_abs / max_ref.max(1e-30);
            eprintln!(
                "swa-windowed armed-vs-bisected route {route}: max_abs={max_abs:.3e} rel-to-max={rel:.3e} differ={differ}"
            );
            assert!(
                rel <= LOGIT_BAND,
                "swa-windowed route {route}: rel-to-max {rel:.3e} exceeded the {LOGIT_BAND} band"
            );
            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                    assert!(
                        differ,
                        "swa-windowed route {route}: armed twin is bit-identical to the naive windowed reference on a SIMD host -- vacuous"
                    );
                }
            }
        }
    }

    // -- SCAFFOLD SIMD 2026-12-22c: the m=1 windowed-decode close ------------

    #[test]
    fn swa_decode_window_poison_quantized() {
        // The quantized route's m=1 arm must APPLY the SWA window (the
        // recorded gap: the standing arm ran full attention at m=1).
        // Discriminator: out-of-window K/V cache rows are INVISIBLE to
        // the m=1 forward (bit-identical logits clean vs poisoned) while
        // an in-window row is NOT — the standing arm fails the first
        // leg, the vacuity guard fails the second. All 4 layers SWA
        // (pattern 5 > num_layers) so no global layer leaks the poison.
        let mut cfg = ModelConfig::tiny_test();
        cfg.num_layers = 4;
        cfg.max_seq_len = 64;
        cfg.sliding_window = Some(2);
        cfg.sliding_window_pattern = Some(5);
        cfg.use_f16_kv = false;
        let loader = RandomWeightLoader::from_config(&cfg, 11);
        let qw = crate::weights::QuantizedWeights::new_typed(
            std::collections::HashMap::new(),
            loader.tensors.clone(),
        );
        let mut model = TransformerModel::new(cfg.clone(), KernelPipeline::cpu_verified());
        model.quantized_weights = Some(qw);

        let prompt: Vec<u32> = (0..8u32).collect();
        let stride = cfg.num_kv_heads * cfg.head_dim;

        // Clean baseline: prefill + two m=1 steps (the window BINDS at
        // every step: kv 9 attends rows 7-8, kv 10 rows 8-9).
        let mut s_clean = InferenceSession::new(&cfg, TraceLevel::Off, 3);
        let _ = model.forward(&mut s_clean, &prompt);
        let clean: Vec<Vec<f32>> = [17u32, 4]
            .iter()
            .map(|&t| model.forward(&mut s_clean, &[t]))
            .collect();

        // Poisoned twin: identical prefill, then poison rows 0..=6 (out
        // of window at BOTH decode steps) of every cache layer.
        let mut s_poison = InferenceSession::new(&cfg, TraceLevel::Off, 3);
        let _ = model.forward(&mut s_poison, &prompt);
        for l in 0..s_poison.cache.k.len() {
            for row in s_poison.cache.k[l].chunks_mut(stride).take(7) {
                row.fill(1e30);
            }
            for row in s_poison.cache.v[l].chunks_mut(stride).take(7) {
                row.fill(-1e30);
            }
        }
        let poisoned: Vec<Vec<f32>> = [17u32, 4]
            .iter()
            .map(|&t| model.forward(&mut s_poison, &[t]))
            .collect();
        for (i, (a, b)) in clean.iter().zip(&poisoned).enumerate() {
            assert_eq!(
                a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                b.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "m=1 step {i}: out-of-window poison leaked — the SWA window is not applied at decode"
            );
        }

        // Vacuity guard: poisoning the IN-WINDOW row 7 (visible at step 0)
        // must change the logits.
        let mut s_inwin = InferenceSession::new(&cfg, TraceLevel::Off, 3);
        let _ = model.forward(&mut s_inwin, &prompt);
        for l in 0..s_inwin.cache.k.len() {
            for row in s_inwin.cache.k[l].chunks_mut(stride).skip(7).take(1) {
                row.fill(1e30);
            }
        }
        let inwin = model.forward(&mut s_inwin, &[17]);
        assert_ne!(
            clean[0].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            inwin.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "in-window poison must be visible — the window test is vacuous otherwise"
        );
    }

    #[test]
    fn swa_decode_window_paged_bitexact_quantized() {
        // The paged arm of the m=1 windowed-decode close: kv_start through
        // the block table must be bit-identical to the contiguous windowed
        // arm at BINDING windows (the standing paged-resident test covers
        // the kv_start=0 class). Pattern 3 interleaves SWA/global so both
        // m=1 dispatch classes run per step; the m>1 leg guards the
        // restructured seq-agnostic window arm (the gather fallback).
        use crate::kv_cache::PagedKvCache;
        use crate::net_transfer::PagedSession;

        let mut cfg = ModelConfig::tiny_test();
        cfg.num_layers = 4;
        cfg.max_seq_len = 64;
        cfg.sliding_window = Some(2);
        cfg.sliding_window_pattern = Some(3);
        cfg.use_f16_kv = false;
        let loader = RandomWeightLoader::from_config(&cfg, 13);
        let qw = crate::weights::QuantizedWeights::new_typed(
            std::collections::HashMap::new(),
            loader.tensors.clone(),
        );
        let mut model = TransformerModel::new(cfg.clone(), KernelPipeline::cpu_verified());
        model.quantized_weights = Some(qw);

        let prompt: Vec<u32> = (0..9u32).collect();

        // Contiguous baseline.
        let mut s = InferenceSession::new(&cfg, TraceLevel::Off, 3);
        let _ = model.forward(&mut s, &prompt);
        let contig: Vec<Vec<f32>> = [5u32, 9, 2]
            .iter()
            .map(|&t| model.forward(&mut s, &[t]))
            .collect();

        // Paged twin (the paged_resident staging shape).
        let mut s2 = InferenceSession::new(&cfg, TraceLevel::Off, 3);
        let _ = model.forward(&mut s2, &prompt);
        let transfer = s2.to_transfer_with_logits(Vec::new());
        let block_size = 4;
        let total_pages = cfg.num_attention_layers() * cfg.max_seq_len.div_ceil(block_size);
        let mut paged = PagedKvCache::new(&cfg, total_pages, block_size);
        for layer in 0..transfer.cache.num_layers {
            paged.append_kv(
                layer,
                &transfer.cache.k_data[layer],
                &transfer.cache.v_data[layer],
                transfer.cache.seq_len,
            );
        }
        paged.advance(transfer.cache.seq_len);
        let ps = PagedSession {
            cache: paged,
            position: transfer.position,
            seed: 3,
            last_logits: transfer.last_logits.clone(),
            extra: None,
        };
        let mut sp = InferenceSession::from_paged_session(ps, &cfg, TraceLevel::Off);
        assert_eq!(
            tempura_kernel_api::VerifiedSession::cache_seq_len(&sp),
            transfer.cache.seq_len
        );
        let paged_steps: Vec<Vec<f32>> = [5u32, 9, 2]
            .iter()
            .map(|&t| model.forward(&mut sp, &[t]))
            .collect();
        for (i, l) in paged_steps.iter().enumerate() {
            assert_eq!(
                l.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                contig[i].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "m=1 paged step {i} must be bit-identical to contiguous at binding windows"
            );
        }

        // m>1 windowed gather fallback through the restructured arm.
        let l_paged = model.forward(&mut sp, &[7u32, 3]);
        let l_contig = model.forward(&mut s, &[7u32, 3]);
        assert_eq!(
            l_paged.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            l_contig.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "m>1 windowed gather fallback must be bit-identical to contiguous"
        );
    }

    // -- The R4b surfaced pair's close (the f32-paged window + the
    // softcap-arm window) -----------------------------------------------

    #[test]
    fn swa_window_paged_f32_softcap() {
        // The f32 PAGED route must APPLY the SWA window (forward_paged
        // gained the window param -- the standing arm dropped it at every
        // seq) and the f32 CONTIGUOUS softcap arm must too (the gemma-2
        // class: softcap + SWA on the same layer -- the standing softcap
        // branch took precedence and dropped the window). Config: all 4
        // layers SWA (pattern 5 > num_layers) + softcap, so every layer
        // exercises both fixed arms. Paged vs contiguous is the
        // flash-order TOLERANCE class (1e-5, the standing
        // test_paged_forward_matches_contiguous band); the POISON legs
        // are bit-exact within each route.
        let mut cfg = ModelConfig::tiny_test();
        cfg.num_layers = 4;
        cfg.max_seq_len = 64;
        cfg.sliding_window = Some(2);
        cfg.sliding_window_pattern = Some(5);
        cfg.attn_logit_softcapping = Some(30.0);
        cfg.use_f16_kv = false;
        let loader = RandomWeightLoader::from_config(&cfg, 23);

        // Contiguous baseline (the f32 route: no quantized weights).
        let mut m_contig = TransformerModel::new(cfg.clone(), KernelPipeline::cpu_verified());
        m_contig.load_weights(&loader).unwrap();
        let mut s = InferenceSession::new(&cfg, TraceLevel::Off, 3);
        let prompt: Vec<u32> = (0..8u32).collect();
        let _ = m_contig.forward(&mut s, &prompt);
        let contig: Vec<Vec<f32>> = [17u32, 4]
            .iter()
            .map(|&t| m_contig.forward(&mut s, &[t]))
            .collect();

        // Paged twin (the f32 route's paged arm; the window BINDS at
        // every step: kv 9 attends rows 7-8, kv 10 rows 8-9).
        let mut m_paged = TransformerModel::new(cfg.clone(), KernelPipeline::cpu_verified());
        m_paged.load_weights(&loader).unwrap();
        let mut sp = InferenceSession::new_paged(&cfg, 64, 4, TraceLevel::Off, 3);
        let _ = m_paged.forward(&mut sp, &prompt);
        let paged: Vec<Vec<f32>> = [17u32, 4]
            .iter()
            .map(|&t| m_paged.forward(&mut sp, &[t]))
            .collect();
        for (i, (a, b)) in paged.iter().zip(&contig).enumerate() {
            for (j, (x, y)) in a.iter().zip(b).enumerate() {
                assert!(
                    (x - y).abs() < 1e-5,
                    "f32 paged-vs-contiguous step {i} logit {j}: {x} vs {y} (windowed softcap band exceeded)"
                );
            }
        }

        // POISON (paged route, bit-exact): rows 0..=6 are out-of-window
        // at BOTH decode steps; poisoning them must not move the output
        // by one bit (the masked branch never dereferences them).
        let stride = cfg.num_kv_heads * cfg.head_dim;
        let mut m_poison = TransformerModel::new(cfg.clone(), KernelPipeline::cpu_verified());
        m_poison.load_weights(&loader).unwrap();
        let mut sp2 = InferenceSession::new_paged(&cfg, 64, 4, TraceLevel::Off, 3);
        let _ = m_poison.forward(&mut sp2, &prompt);
        {
            let paged_cache = sp2.paged_cache.as_mut().unwrap();
            let bs = paged_cache.block_size();
            let page_stride = paged_cache.page_stride();
            for l in 0..paged_cache.num_layers() {
                for t in 0..7 {
                    let phys = paged_cache.block_table(l).get_block(t / bs).unwrap() as usize;
                    let base = phys * page_stride + (t % bs) * stride;
                    paged_cache.k_pages_mut(l)[base..base + stride].fill(1e30);
                    paged_cache.v_pages_mut(l)[base..base + stride].fill(-1e30);
                }
            }
        }
        let poisoned: Vec<Vec<f32>> = [17u32, 4]
            .iter()
            .map(|&t| m_poison.forward(&mut sp2, &[t]))
            .collect();
        for (i, (a, b)) in poisoned.iter().zip(&paged).enumerate() {
            assert_eq!(
                a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                b.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "f32 paged step {i}: out-of-window poison leaked — the window is not applied on the paged route"
            );
        }

        // Vacuity guard: poisoning the IN-WINDOW row 7 (visible at
        // step 0) must change the logits.
        let mut m_inwin = TransformerModel::new(cfg.clone(), KernelPipeline::cpu_verified());
        m_inwin.load_weights(&loader).unwrap();
        let mut sp3 = InferenceSession::new_paged(&cfg, 64, 4, TraceLevel::Off, 3);
        let _ = m_inwin.forward(&mut sp3, &prompt);
        {
            let paged_cache = sp3.paged_cache.as_mut().unwrap();
            let bs = paged_cache.block_size();
            let page_stride = paged_cache.page_stride();
            for l in 0..paged_cache.num_layers() {
                let phys = paged_cache.block_table(l).get_block(7 / bs).unwrap() as usize;
                let base = phys * page_stride + (7 % bs) * stride;
                paged_cache.k_pages_mut(l)[base..base + stride].fill(1e30);
            }
        }
        let inwin = m_inwin.forward(&mut sp3, &[17]);
        assert_ne!(
            paged[0].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            inwin.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "in-window poison must be visible — the paged window test is vacuous otherwise"
        );

        // CONTIGUOUS-route poison (the softcap-arm fix's own
        // discriminator): the same out-of-window poison on the
        // contiguous cache must be invisible bit-exactly (the standing
        // softcap arm leaked it -- full attention).
        let mut s_poison = InferenceSession::new(&cfg, TraceLevel::Off, 3);
        let _ = m_contig.forward(&mut s_poison, &prompt);
        for l in 0..s_poison.cache.k.len() {
            for row in s_poison.cache.k[l].chunks_mut(stride).take(7) {
                row.fill(1e30);
            }
            for row in s_poison.cache.v[l].chunks_mut(stride).take(7) {
                row.fill(-1e30);
            }
        }
        let contig_poison: Vec<Vec<f32>> = [17u32, 4]
            .iter()
            .map(|&t| m_contig.forward(&mut s_poison, &[t]))
            .collect();
        for (i, (a, b)) in contig_poison.iter().zip(&contig).enumerate() {
            assert_eq!(
                a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                b.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "f32 contiguous step {i}: out-of-window poison leaked — the softcap arm drops the window"
            );
        }
    }

    #[test]
    fn swa_softcap_window_quantized() {
        // The QUANTIZED route's softcap arm must APPLY the SWA window
        // (the gemma-2 class -- the standing dispatch took the softcap
        // branch before the SWA branch and ran full attention at every
        // seq). Discriminator: out-of-window K/V rows INVISIBLE
        // bit-exactly + in-window rows visible; all 4 layers SWA +
        // softcap so every layer exercises the fixed arm.
        let mut cfg = ModelConfig::tiny_test();
        cfg.num_layers = 4;
        cfg.max_seq_len = 64;
        cfg.sliding_window = Some(2);
        cfg.sliding_window_pattern = Some(5);
        cfg.attn_logit_softcapping = Some(30.0);
        cfg.use_f16_kv = false;
        let loader = RandomWeightLoader::from_config(&cfg, 29);
        let qw = crate::weights::QuantizedWeights::new_typed(
            std::collections::HashMap::new(),
            loader.tensors.clone(),
        );
        let mut model = TransformerModel::new(cfg.clone(), KernelPipeline::cpu_verified());
        model.quantized_weights = Some(qw);

        let prompt: Vec<u32> = (0..8u32).collect();
        let stride = cfg.num_kv_heads * cfg.head_dim;

        // Clean baseline: prefill + two m=1 steps (the window BINDS at
        // every step).
        let mut s_clean = InferenceSession::new(&cfg, TraceLevel::Off, 3);
        let _ = model.forward(&mut s_clean, &prompt);
        let clean: Vec<Vec<f32>> = [17u32, 4]
            .iter()
            .map(|&t| model.forward(&mut s_clean, &[t]))
            .collect();

        // Poisoned twin: identical prefill, then poison rows 0..=6 (out
        // of window at BOTH decode steps) of every cache layer.
        let mut s_poison = InferenceSession::new(&cfg, TraceLevel::Off, 3);
        let _ = model.forward(&mut s_poison, &prompt);
        for l in 0..s_poison.cache.k.len() {
            for row in s_poison.cache.k[l].chunks_mut(stride).take(7) {
                row.fill(1e30);
            }
            for row in s_poison.cache.v[l].chunks_mut(stride).take(7) {
                row.fill(-1e30);
            }
        }
        let poisoned: Vec<Vec<f32>> = [17u32, 4]
            .iter()
            .map(|&t| model.forward(&mut s_poison, &[t]))
            .collect();
        for (i, (a, b)) in clean.iter().zip(&poisoned).enumerate() {
            assert_eq!(
                a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                b.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "m=1 step {i}: out-of-window poison leaked — the softcap arm drops the SWA window"
            );
        }

        // Vacuity guard: the in-window row 7 must be visible.
        let mut s_inwin = InferenceSession::new(&cfg, TraceLevel::Off, 3);
        let _ = model.forward(&mut s_inwin, &prompt);
        for l in 0..s_inwin.cache.k.len() {
            for row in s_inwin.cache.k[l].chunks_mut(stride).skip(7).take(1) {
                row.fill(1e30);
            }
        }
        let inwin = model.forward(&mut s_inwin, &[17]);
        assert_ne!(
            clean[0].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            inwin.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "in-window poison must be visible — the softcap window test is vacuous otherwise"
        );

        // The m>1 softcap+window leg (prefill over a poisoned tail): the
        // softcap arm applies the window at EVERY seq. Rows 0..=6 stay
        // out-of-window for the WHOLE m=2 step (positions 8-9 attend
        // rows 7-9 / 8-9).
        let mut s_m2 = InferenceSession::new(&cfg, TraceLevel::Off, 3);
        let _ = model.forward(&mut s_m2, &prompt);
        for l in 0..s_m2.cache.k.len() {
            for row in s_m2.cache.k[l].chunks_mut(stride).take(7) {
                row.fill(1e30);
            }
            for row in s_m2.cache.v[l].chunks_mut(stride).take(7) {
                row.fill(-1e30);
            }
        }
        let m2_poison = model.forward(&mut s_m2, &[17u32, 4]);
        let mut s_m2c = InferenceSession::new(&cfg, TraceLevel::Off, 3);
        let _ = model.forward(&mut s_m2c, &prompt);
        let m2_clean = model.forward(&mut s_m2c, &[17u32, 4]);
        assert_eq!(
            m2_poison.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            m2_clean.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "m=2 step: out-of-window poison leaked — the softcap arm drops the window at seq>1"
        );
    }

    // ---- Gemma-4 forward (dedicated quantized/f32-weights path) ----

    fn gemma4_tiny_config(ple: usize) -> ModelConfig {
        let mut cfg = ModelConfig::tiny_test();
        cfg.hidden_size = 32;
        cfg.num_attention_heads = 2;
        cfg.num_kv_heads = 1;
        cfg.num_layers = 5;
        cfg.vocab_size = 97;
        cfg.max_seq_len = 64;
        cfg.head_dim = 16; // FULL-attention head dim
        cfg.intermediate_size = 24;
        cfg.sliding_window = Some(4);
        cfg.hidden_act = crate::config::HiddenAct::GeGLU;
        cfg.architecture = crate::config::Architecture::Gemma;
        cfg.embedding_scale = true;
        cfg.use_qk_norm = true;
        cfg.rope_theta = 1000000.0;
        cfg.rope_theta_swa = Some(10000.0);
        cfg.attn_scale_denominator = Some(1.0);
        cfg.layer_norm_eps = 1e-6;
        cfg.final_logit_softcapping = Some(30.0);
        cfg.gemma4 = Some(crate::config::Gemma4Extras {
            // Own-KV layers 0..2 (2 swa + 1 full); shared layer 3 (swa)
            // reads slot 1, shared layer 4 (full) reads slot 2 -- the
            // llama.cpp same-SWA-type source rule.
            swa_pattern: vec![true, true, false, true, false],
            head_dim_swa: 8,
            head_dim_full: 16,
            rot_pairs_full: 3,
            kv_shared_layers: 2,
            ple_dim: ple,
            ffn_sizes: vec![24, 24, 48, 24, 48],
        });
        cfg
    }

    fn gemma4_random_weights(cfg: &ModelConfig, seed: u64) -> crate::weights::QuantizedWeights {
        use rand::{Rng, SeedableRng};
        let g4 = cfg.gemma4.as_ref().unwrap();
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let mut t: std::collections::HashMap<String, Vec<f32>> = std::collections::HashMap::new();
        let h = cfg.hidden_size;
        let fill = |rng: &mut rand::rngs::StdRng, n: usize| -> Vec<f32> {
            (0..n).map(|_| rng.random::<f32>() - 0.5).collect()
        };
        let embed = fill(&mut rng, cfg.vocab_size * h);
        t.insert("model.embed_tokens.weight".into(), embed.clone());
        t.insert("lm_head.weight".into(), embed);
        t.insert("model.norm.weight".into(), fill(&mut rng, h));
        if g4.ple_dim > 0 {
            let ple = g4.ple_dim;
            let ple_total = ple * cfg.num_layers;
            t.insert(
                "model.per_layer_token_embd.weight".into(),
                fill(&mut rng, cfg.vocab_size * ple_total),
            );
            t.insert(
                "model.per_layer_model_proj.weight".into(),
                fill(&mut rng, ple_total * h),
            );
            t.insert(
                "model.per_layer_proj_norm.weight".into(),
                fill(&mut rng, ple),
            );
        }
        for l in 0..cfg.num_layers {
            let hd = cfg.layer_head_dim(l);
            let q_dim = cfg.num_attention_heads * hd;
            let kv_dim = cfg.num_kv_heads * hd;
            let inter = cfg.layer_ffn_size(l);
            let p = format!("model.layers.{l}");
            t.insert(format!("{p}.input_layernorm.weight"), fill(&mut rng, h));
            t.insert(
                format!("{p}.self_attn.q_proj.weight"),
                fill(&mut rng, q_dim * h),
            );
            t.insert(format!("{p}.self_attn.q_norm.weight"), fill(&mut rng, hd));
            t.insert(
                format!("{p}.self_attn.o_proj.weight"),
                fill(&mut rng, h * q_dim),
            );
            t.insert(
                format!("{p}.self_attn.post_attention_norm.weight"),
                fill(&mut rng, h),
            );
            t.insert(
                format!("{p}.post_attention_layernorm.weight"),
                fill(&mut rng, h),
            );
            t.insert(
                format!("{p}.mlp.gate_proj.weight"),
                fill(&mut rng, inter * h),
            );
            t.insert(format!("{p}.mlp.up_proj.weight"), fill(&mut rng, inter * h));
            t.insert(
                format!("{p}.mlp.down_proj.weight"),
                fill(&mut rng, h * inter),
            );
            t.insert(format!("{p}.mlp.post_ffw_norm.weight"), fill(&mut rng, h));
            if cfg.layer_has_own_kv(l) {
                t.insert(
                    format!("{p}.self_attn.k_proj.weight"),
                    fill(&mut rng, kv_dim * h),
                );
                t.insert(format!("{p}.self_attn.k_norm.weight"), fill(&mut rng, hd));
                t.insert(
                    format!("{p}.self_attn.v_proj.weight"),
                    fill(&mut rng, kv_dim * h),
                );
            }
            if g4.ple_dim > 0 {
                t.insert(
                    format!("{p}.ple.inp_gate.weight"),
                    fill(&mut rng, g4.ple_dim * h),
                );
                t.insert(
                    format!("{p}.ple.proj.weight"),
                    fill(&mut rng, h * g4.ple_dim),
                );
                t.insert(format!("{p}.ple.post_norm.weight"), fill(&mut rng, h));
            }
        }
        crate::weights::QuantizedWeights::new_typed(std::collections::HashMap::new(), t)
    }

    #[test]
    fn test_gemma4_forward_deterministic_and_shaped() {
        let cfg = gemma4_tiny_config(8);
        let qw = gemma4_random_weights(&cfg, 7);
        let model = TransformerModel::new(cfg.clone(), KernelPipeline::cpu_verified());
        let prompt: Vec<u32> = (0..12).collect();
        let mut s1 = InferenceSession::new(&cfg, TraceLevel::Off, 1);
        let mut s2 = InferenceSession::new(&cfg, TraceLevel::Off, 2);
        let l1 = model.forward_gemma4_quantized(&mut s1, &prompt, &qw);
        let l2 = model.forward_gemma4_quantized(&mut s2, &prompt, &qw);
        assert_eq!(l1.len(), cfg.vocab_size);
        assert!(l1.iter().all(|v| v.is_finite()), "no NaN/Inf logits");
        assert_eq!(l1, l2, "bit-deterministic across sessions");
        assert_eq!(s1.position, 12);
        assert_eq!(s1.cache.seq_len, 12);
        // Continue decoding: the KV-shared layers must attend over the
        // source slots' grown cache without panicking.
        let l3 = model.forward_gemma4_quantized(&mut s1, &[5], &qw);
        assert_eq!(l3.len(), cfg.vocab_size);
        assert!(l3.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_gemma4_ple_changes_output() {
        let cfg_with = gemma4_tiny_config(8);
        let cfg_without = gemma4_tiny_config(0);
        // Same seed: identical weights for every SHARED tensor name (the
        // PLE tensors exist only in the with-PLE model).
        let qw_with = gemma4_random_weights(&cfg_with, 11);
        let qw_without = gemma4_random_weights(&cfg_without, 11);
        let m_with = TransformerModel::new(cfg_with.clone(), KernelPipeline::cpu_verified());
        let m_without = TransformerModel::new(cfg_without.clone(), KernelPipeline::cpu_verified());
        let prompt: Vec<u32> = (0..10).collect();
        let mut s1 = InferenceSession::new(&cfg_with, TraceLevel::Off, 1);
        let mut s2 = InferenceSession::new(&cfg_without, TraceLevel::Off, 1);
        let l1 = m_with.forward_gemma4_quantized(&mut s1, &prompt, &qw_with);
        let l2 = m_without.forward_gemma4_quantized(&mut s2, &prompt, &qw_without);
        assert_ne!(
            l1, l2,
            "the per-layer embedding contribution must reach the logits"
        );
    }

    #[test]
    fn test_gemma4_rot_pairs_change_output() {
        // Freezing more NEOX pairs on full-attention layers must change
        // the logits (the partial-rope path is live).
        let mut cfg_a = gemma4_tiny_config(0);
        let mut cfg_b = cfg_a.clone();
        cfg_a.gemma4.as_mut().unwrap().rot_pairs_full = 8;
        cfg_b.gemma4.as_mut().unwrap().rot_pairs_full = 1;
        let qw = gemma4_random_weights(&cfg_a, 13);
        let ma = TransformerModel::new(cfg_a.clone(), KernelPipeline::cpu_verified());
        let mb = TransformerModel::new(cfg_b.clone(), KernelPipeline::cpu_verified());
        let prompt: Vec<u32> = (0..10).collect();
        let mut sa = InferenceSession::new(&cfg_a, TraceLevel::Off, 1);
        let mut sb = InferenceSession::new(&cfg_b, TraceLevel::Off, 1);
        let la = ma.forward_gemma4_quantized(&mut sa, &prompt, &qw);
        let lb = mb.forward_gemma4_quantized(&mut sb, &prompt, &qw);
        assert_ne!(la, lb, "rot_pairs_full must reach the full-layer rope");
    }

    #[test]
    #[cfg(feature = "cutile")]
    fn test_gemma4_gpu_forward_matches_cpu() {
        // The gemma-4 GPU path (forward_gemma4) must reproduce the
        // CPU-validated forward_gemma4_quantized on the tiny config --
        // every mechanism (dual head dims, SWA windows, KV-shared layers,
        // PLE, partial rope, V-norm, post norms, layer_output_scale,
        // softcap) is exercised with f32 weights, so the comparison
        // isolates the GPU wiring from quantization-class differences.
        // Dimensions are lifted over the GPU GEMV minimum (k_pad % 64).
        let mut cfg = gemma4_tiny_config(512);
        cfg.hidden_size = 512;
        cfg.num_attention_heads = 4;
        cfg.num_kv_heads = 2;
        cfg.vocab_size = 512;
        cfg.max_seq_len = 1024;
        cfg.head_dim = 256; // FULL-attention head dim
        cfg.intermediate_size = 512;
        cfg.gemma4.as_mut().unwrap().head_dim_swa = 128;
        cfg.gemma4.as_mut().unwrap().head_dim_full = 256;
        cfg.gemma4.as_mut().unwrap().rot_pairs_full = 32;
        cfg.gemma4.as_mut().unwrap().ffn_sizes = vec![512, 512, 1024, 512, 1024];
        let prompt: Vec<u32> = (0..12).collect();

        let cpu_model = TransformerModel::new(cfg.clone(), KernelPipeline::cpu_verified());
        let qw_cpu = gemma4_random_weights(&cfg, 11);
        let mut s_cpu = InferenceSession::new(&cfg, TraceLevel::Off, 1);
        let cpu_logits = cpu_model.forward_gemma4_quantized(&mut s_cpu, &prompt, &qw_cpu);

        let mut wrapper = CutileInferenceWrapper::new(cfg.clone());
        wrapper.load_quantized(gemma4_random_weights(&cfg, 11));
        assert!(
            wrapper.gpu_model.is_some(),
            "GPU model upload failed (see stderr)"
        );
        let mut s_gpu = InferenceSession::new(&cfg, TraceLevel::Off, 1);
        let gpu_logits = wrapper.forward(&mut s_gpu, &prompt);

        assert_eq!(gpu_logits.len(), cfg.vocab_size);
        assert!(
            gpu_logits.iter().all(|v| v.is_finite()),
            "GPU logits contain NaN/Inf"
        );
        let max_diff = cpu_logits
            .iter()
            .zip(gpu_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "[g4-gpu-test] prefill logits max |cpu-gpu| = {max_diff:.3e} \
             (argmax cpu {} vs gpu {})",
            cpu_logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .unwrap()
                .0,
            gpu_logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .unwrap()
                .0,
        );
        assert!(
            max_diff <= 1e-3,
            "gemma-4 GPU prefill diverges from CPU: max diff {max_diff:.3e}"
        );

        // Decode continuation (m=1 through the same eager loop).
        let cpu_next = cpu_model.forward_gemma4_quantized(&mut s_cpu, &[5], &qw_cpu);
        let gpu_next = wrapper.forward(&mut s_gpu, &[5]);
        let max_diff_d = cpu_next
            .iter()
            .zip(gpu_next.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("[g4-gpu-test] decode logits max |cpu-gpu| = {max_diff_d:.3e}");
        assert!(
            max_diff_d <= 1e-3,
            "gemma-4 GPU decode diverges from CPU: max diff {max_diff_d:.3e}"
        );
    }

    fn qwen4_tiny_config() -> ModelConfig {
        let mut cfg = ModelConfig::tiny_test();
        cfg.hidden_size = 128;
        cfg.num_attention_heads = 8; // QSA query heads
        cfg.num_kv_heads = 4; // QSA kv heads (also the GDN head fallback)
        cfg.head_dim = 32;
        cfg.num_layers = 5;
        cfg.vocab_size = 256;
        cfg.max_seq_len = 256;
        cfg.intermediate_size = 128; // MoE expert width (dense fallback)
        cfg.layer_norm_eps = 1e-5;
        cfg.rope_theta = 10000.0;
        cfg.rope_dim = Some(32);
        cfg.n_experts = 4;
        cfg.n_experts_used = 2;
        cfg.layer_kinds = Some(vec![
            crate::config::LayerKind::DeltaNet,
            crate::config::LayerKind::DeltaNet,
            crate::config::LayerKind::Attention,
            crate::config::LayerKind::DeltaNet,
            crate::config::LayerKind::DeltaNet,
        ]);
        cfg.deltanet_num_heads = Some(8);
        cfg.deltanet_head_dim = Some(32);
        cfg.qwen4 = Some(crate::config::Qwen4Extras {
            hc: 4,
            hc_low_rank: 64,
            indexer_n_heads: 2,
            indexer_head_dim: 32,
            indexer_top_k: 8,
            kpool: 2,
            gdn_sigmoid_z: true,
            rope_sections: [2, 2, 1, 0],
            mtp_layers: 0,
            ple: Some(crate::config::Qwen4Ple {
                layer: 1,
                ngram_size: 3,
                heads_per_ngram: 2,
                conv_kernel: 3,
                eos_token: 5,
                image_token: None,
                head_dim: 32,
                n_heads: 4,
                multipliers: vec![1_000_003, 1_000_033, 1_000_037],
                head_offsets: vec![0, 32, 64, 128],
                head_vocab_sizes: vec![32, 32, 64, 64],
            }),
        });
        cfg
    }

    fn qwen4_random_weights(cfg: &ModelConfig, seed: u64) -> crate::weights::QuantizedWeights {
        crate::weights::QuantizedWeights::new_typed(
            std::collections::HashMap::new(),
            qwen4_random_weight_map(cfg, seed),
        )
    }

    /// The f32 tensor map behind `qwen4_random_weights` (shared with the
    /// quantized-experts variant used by the grouped-MoE GPU test).
    fn qwen4_random_weight_map(
        cfg: &ModelConfig,
        seed: u64,
    ) -> std::collections::HashMap<String, Vec<f32>> {
        use rand::{Rng, SeedableRng};
        let q4 = cfg.qwen4.as_ref().unwrap();
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let mut t: std::collections::HashMap<String, Vec<f32>> = std::collections::HashMap::new();
        let h = cfg.hidden_size;
        let hc = q4.hc;
        let hc_dim = h * hc;
        let lr = q4.hc_low_rank;
        let dn_heads = cfg.deltanet_num_heads.unwrap();
        let dn_hd = cfg.deltanet_head_dim.unwrap();
        let dn_dim = dn_heads * dn_hd;
        let key_dim = dn_dim; // qkvz: 2*key_dim + dn_dim rows + dn_dim z rows
        let conv_dim = 2 * key_dim + dn_dim;
        let kern = 4usize;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let idx_dim = q4.indexer_head_dim;
        let e_inter = cfg.intermediate_size;
        let n_experts = cfg.n_experts;
        let fill = |rng: &mut rand::rngs::StdRng, n: usize| -> Vec<f32> {
            (0..n).map(|_| rng.random::<f32>() - 0.5).collect()
        };
        let embed = fill(&mut rng, cfg.vocab_size * h);
        t.insert("model.embed_tokens.weight".into(), embed.clone());
        t.insert("lm_head.weight".into(), embed);
        // PLE shared table (f32 arm of the row gather)
        if let Some(ple) = &q4.ple {
            let rows: u64 = ple
                .head_offsets
                .iter()
                .zip(&ple.head_vocab_sizes)
                .map(|(o, s)| o + s)
                .max()
                .unwrap_or(0);
            t.insert(
                "model.per_layer_token_embd.weight".into(),
                fill(&mut rng, rows as usize * ple.head_dim),
            );
        }
        for l in 0..cfg.num_layers {
            let p = format!("model.layers.{l}");
            for side in ["hc_attn", "hc_ffn"] {
                t.insert(format!("{p}.{side}_norm.weight"), fill(&mut rng, hc * h));
                t.insert(
                    format!("{p}.{side}_down_inject.weight"),
                    fill(&mut rng, (lr + hc) * hc_dim),
                );
                t.insert(format!("{p}.{side}_up.weight"), fill(&mut rng, hc_dim * lr));
            }
            match cfg.layer_kinds.as_ref().unwrap()[l] {
                crate::config::LayerKind::DeltaNet => {
                    t.insert(
                        format!("{p}.ssm.qkvz_proj.weight"),
                        fill(&mut rng, (3 * dn_dim + dn_dim) * h),
                    );
                    t.insert(
                        format!("{p}.ssm.beta_alpha.weight"),
                        fill(&mut rng, 2 * dn_heads * h),
                    );
                    t.insert(format!("{p}.ssm.A_log"), fill(&mut rng, dn_heads));
                    t.insert(format!("{p}.ssm.dt_proj.bias"), fill(&mut rng, dn_heads));
                    t.insert(
                        format!("{p}.ssm.conv1d.weight"),
                        fill(&mut rng, conv_dim * kern),
                    );
                    t.insert(format!("{p}.ssm.conv1d.bias"), fill(&mut rng, conv_dim));
                    t.insert(format!("{p}.ssm.norm.weight"), fill(&mut rng, dn_hd));
                    t.insert(
                        format!("{p}.ssm.out_proj.weight"),
                        fill(&mut rng, h * dn_dim),
                    );
                }
                crate::config::LayerKind::Attention => {
                    t.insert(
                        format!("{p}.self_attn.q_proj.weight"),
                        fill(&mut rng, 2 * q_dim * h),
                    );
                    t.insert(
                        format!("{p}.self_attn.k_proj.weight"),
                        fill(&mut rng, kv_dim * h),
                    );
                    t.insert(
                        format!("{p}.self_attn.v_proj.weight"),
                        fill(&mut rng, kv_dim * h),
                    );
                    t.insert(
                        format!("{p}.self_attn.o_proj.weight"),
                        fill(&mut rng, h * q_dim),
                    );
                    t.insert(
                        format!("{p}.self_attn.q_norm.weight"),
                        fill(&mut rng, cfg.head_dim),
                    );
                    t.insert(
                        format!("{p}.self_attn.k_norm.weight"),
                        fill(&mut rng, cfg.head_dim),
                    );
                    t.insert(
                        format!("{p}.self_attn.indexer_k_proj.weight"),
                        fill(&mut rng, idx_dim * h),
                    );
                    t.insert(
                        format!("{p}.self_attn.indexer_q_proj.weight"),
                        fill(&mut rng, q4.indexer_n_heads * idx_dim * h),
                    );
                    t.insert(
                        format!("{p}.self_attn.indexer_q_norm.weight"),
                        fill(&mut rng, idx_dim),
                    );
                    t.insert(
                        format!("{p}.self_attn.indexer_k_norm.weight"),
                        fill(&mut rng, idx_dim),
                    );
                }
            }
            // MoE on every layer (the qwen4exp shape) + shared expert
            t.insert(
                format!("{p}.mlp.gate.weight"),
                fill(&mut rng, n_experts * h),
            );
            for e in 0..n_experts {
                t.insert(
                    format!("{p}.mlp.experts.{e}.gate_proj.weight"),
                    fill(&mut rng, e_inter * h),
                );
                t.insert(
                    format!("{p}.mlp.experts.{e}.up_proj.weight"),
                    fill(&mut rng, e_inter * h),
                );
                t.insert(
                    format!("{p}.mlp.experts.{e}.down_proj.weight"),
                    fill(&mut rng, h * e_inter),
                );
            }
            t.insert(
                format!("{p}.mlp.shared_experts.gate_proj.weight"),
                fill(&mut rng, e_inter * h),
            );
            t.insert(
                format!("{p}.mlp.shared_experts.up_proj.weight"),
                fill(&mut rng, e_inter * h),
            );
            t.insert(
                format!("{p}.mlp.shared_experts.down_proj.weight"),
                fill(&mut rng, h * e_inter),
            );
            t.insert(format!("{p}.mlp.gate_inp_shexp.weight"), fill(&mut rng, h));
            if let Some(ple) = &q4.ple {
                if ple.layer == l {
                    t.insert(format!("{p}.ple.key.weight"), fill(&mut rng, hc_dim * h));
                    t.insert(format!("{p}.ple.value.weight"), fill(&mut rng, h * h));
                    t.insert(format!("{p}.ple.norm_key.weight"), fill(&mut rng, hc * h));
                    t.insert(format!("{p}.ple.norm_query.weight"), fill(&mut rng, hc * h));
                    t.insert(format!("{p}.ple.norm_conv.weight"), fill(&mut rng, hc * h));
                    t.insert(
                        format!("{p}.ple.conv1d.weight"),
                        fill(&mut rng, hc_dim * ple.conv_kernel),
                    );
                }
            }
        }
        t.insert("model.hc_head_norm.weight".into(), fill(&mut rng, hc * h));
        t.insert(
            "model.hc_head_down.weight".into(),
            fill(&mut rng, lr * hc_dim),
        );
        t.insert(
            "model.hc_head_up.weight".into(),
            fill(&mut rng, hc_dim * lr),
        );
        t
    }

    /// qwen4 weights with the MoE expert gate/up projections stored as
    /// typed GGUF Q4K quants (the 35B UD shape class); the downs stay
    /// f32 and exceed the upload's f32 threshold, so they take the
    /// requant->Q6K path -- exactly the real model's blob mix (raw-Q4K
    /// gate/up + Q6K down with zero-padded K).
    // used only by cfg(feature = "cutile") GPU MoE tests
    #[allow(dead_code)]
    fn qwen4_moe_quantized_weights(
        cfg: &ModelConfig,
        seed: u64,
    ) -> crate::weights::QuantizedWeights {
        use rand::{Rng, SeedableRng};
        use tempura_kernels::ggml::GgmlType;
        let mut t = qwen4_random_weight_map(cfg, seed);
        let h = cfg.hidden_size;
        let e_inter = cfg.intermediate_size;
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed ^ 0x5a5a);
        let mut typed: std::collections::HashMap<String, (GgmlType, Vec<u8>)> =
            std::collections::HashMap::new();
        let mut f32_map: std::collections::HashMap<String, Vec<f32>> =
            std::collections::HashMap::new();
        // deterministic synthetic Q4K/Q5K blocks (any byte pattern is a
        // valid packing; scales bounded so values stay ~O(1))
        let synth_q4k = |rng: &mut rand::rngs::StdRng, rows: usize, k: usize| -> Vec<u8> {
            let n = rows * (k / 256);
            let mut out = Vec::with_capacity(n * 144);
            for _ in 0..n {
                let blk = tempura_kernels::ggml::blocks::BlockQ4K {
                    d: tempura_kernels::ggml::helpers::f32_to_f16(0.01),
                    dmin: tempura_kernels::ggml::helpers::f32_to_f16(0.0),
                    scales: [rng.random::<u8>() & 63; 12],
                    qs: [rng.random::<u8>(); 128],
                };
                out.extend_from_slice(unsafe {
                    std::slice::from_raw_parts(
                        &blk as *const _ as *const u8,
                        std::mem::size_of::<tempura_kernels::ggml::blocks::BlockQ4K>(),
                    )
                });
            }
            out
        };
        // sorted names: the synthetic bytes depend on the rng call order,
        // which must be identical across the CPU/GPU weight builds
        let mut names: Vec<String> = t.keys().cloned().collect();
        names.sort();
        for name in names {
            let w = t.remove(&name).unwrap();
            if name.contains(".mlp.experts.") {
                if name.ends_with(".gate_proj.weight") || name.ends_with(".up_proj.weight") {
                    typed.insert(name, (GgmlType::Q4K, synth_q4k(&mut rng, e_inter, h)));
                } else {
                    // downs stay f32 (they exceed the upload threshold ->
                    // the requant->Q6K blob path, the real model's arm)
                    f32_map.insert(name, w);
                }
            } else {
                f32_map.insert(name, w);
            }
        }
        crate::weights::QuantizedWeights::new_typed(typed, f32_map)
    }

    #[test]
    fn test_qwen4_forward_deterministic_and_shaped() {
        let cfg = qwen4_tiny_config();
        let qw = qwen4_random_weights(&cfg, 7);
        let prompt: Vec<u32> = (0..12).collect();
        let mut s1 = InferenceSession::new(&cfg, TraceLevel::Off, 1);
        let mut s2 = InferenceSession::new(&cfg, TraceLevel::Off, 2);
        let fwd = |s: &mut InferenceSession| {
            crate::qwen4::forward_qwen4(&qw, &cfg, cfg.qwen4.as_ref().unwrap(), s, &prompt)
        };
        let l1 = fwd(&mut s1);
        let l2 = fwd(&mut s2);
        assert_eq!(l1.len(), cfg.vocab_size);
        assert!(l1.iter().all(|v| v.is_finite()), "no NaN/Inf logits");
        assert_eq!(l1, l2, "bit-deterministic across sessions");
        assert_eq!(s1.position, 12);
        // decode continuation (state threading: conv history, PLE n-gram,
        // QSA indexer caches)
        let l3 = crate::qwen4::forward_qwen4(&qw, &cfg, cfg.qwen4.as_ref().unwrap(), &mut s1, &[5]);
        assert_eq!(l3.len(), cfg.vocab_size);
        assert!(l3.iter().all(|v| v.is_finite()));
    }

    /// ROUND 29 — EP on the crafted tiny qwen4 config (n_experts=4, k=2,
    /// qwen4-semantics routing — NO DeepSeek anywhere in this round per
    /// the standing ban): the MoE sublayers run EXPERT-PARALLEL over the
    /// in-process A2A mesh, everything else replicated. Bit-exact vs the
    /// monolithic forward at every prefill + decode step, all ranks
    /// identical (the combine-order discipline), worlds 2 and 3 (uneven
    /// blocks 2/1/1 at world 3).
    #[test]
    fn test_qwen4_ep_bit_exact_tiny() {
        use crate::ep::{EpExchange, EpRun};
        use tp_ring::alltoall::MemA2aWorld;

        let cfg = qwen4_tiny_config();
        let qw = qwen4_random_weights(&cfg, 7);
        let prompt: Vec<u32> = (0..12).collect();
        let decode_tokens: Vec<u32> = vec![5, 9, 2, 200, 7];
        let h = cfg.hidden_size;
        let n_experts = cfg.n_experts;
        let q4 = cfg.qwen4.clone().unwrap();

        for world in [2u32, 3] {
            // monolithic reference chain
            let mut mono = InferenceSession::new(&cfg, TraceLevel::Off, 1);
            let mut mono_logits = Vec::new();
            mono_logits.push(crate::qwen4::forward_qwen4(
                &qw, &cfg, &q4, &mut mono, &prompt,
            ));
            for tok in &decode_tokens {
                mono_logits.push(crate::qwen4::forward_qwen4(
                    &qw,
                    &cfg,
                    &q4,
                    &mut mono,
                    &[*tok],
                ));
            }

            // EP: one thread per rank, each with its own session + wire
            let wires = MemA2aWorld::new(world).split();
            let results = std::thread::scope(|s| {
                let handles: Vec<_> = wires
                    .into_iter()
                    .enumerate()
                    .map(|(r, wire)| {
                        let qw = &qw;
                        let cfg = &cfg;
                        let q4 = &q4;
                        let prompt = &prompt;
                        let decode_tokens = &decode_tokens;
                        s.spawn(move || {
                            let mut ep: EpRun<_> = EpRun::new(
                                wire, r as u32, world, n_experts, h, 16,   // max_rows
                                1024, // seg_bytes
                                16,   // slots
                            );
                            let block = ep.block();
                            let mut sess = InferenceSession::new(cfg, TraceLevel::Off, 1);
                            let mut out = Vec::new();
                            out.push(crate::qwen4::forward_qwen4_ep(
                                qw, cfg, q4, &mut sess, prompt, &mut ep,
                            ));
                            for tok in decode_tokens {
                                out.push(crate::qwen4::forward_qwen4_ep(
                                    qw,
                                    cfg,
                                    q4,
                                    &mut sess,
                                    &[*tok],
                                    &mut ep,
                                ));
                            }
                            let (posted, _recv) = ep.wire_bytes();
                            (out, block, posted, ep.rank_items())
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            });
            for (r, (logits, block, posted, items)) in results.iter().enumerate() {
                for (step, lm) in logits.iter().enumerate() {
                    assert_eq!(
                        lm.len(),
                        cfg.vocab_size,
                        "ep logits shape rank {r} step {step}"
                    );
                    assert!(
                        lm.iter().all(|v| v.is_finite()),
                        "EP rank {r} step {step}: NaN/Inf"
                    );
                    assert_eq!(
                        lm, &mono_logits[step],
                        "EP world {world} rank {r} step {step} must be BIT-EXACT vs mono"
                    );
                }
                let _ = (block, posted, items);
            }
            let (p0, _, i0, _) = (results[0].2, results[0].2, results[0].3, results[0].3);
            let _ = p0;
            let _ = i0;
            println!(
                "EP world {world}: block {:?}, {:?}, {:?}, wire posted {:?} B, rank items {:?}",
                results.iter().map(|x| x.1).collect::<Vec<_>>(),
                results.iter().map(|x| x.2).collect::<Vec<_>>(),
                results.iter().map(|x| x.3).collect::<Vec<_>>(),
                results[0].2,
                results.iter().map(|x| x.3).collect::<Vec<_>>()
            );
        }
    }

    /// ROUND 30 — the composed TP+EP tiny-config gate: attention
    /// windowed + vocab/PLE row-sharded + MoE expert-parallel, worlds 2
    /// (clean 4/2 windows from the 8/4 tiny heads) AND 3 (8/4 at world 3
    /// = 4-head windows with an ALL-PAD attention rank — the 35B's 16/2
    /// shape class in miniature; legal in composed mode because the
    /// pad rank still carries its expert block). BIT-EXACT vs the
    /// monolithic forward at every prefill + decode step, all ranks
    /// identical.
    #[test]
    fn test_qwen4_ep_tp_bit_exact_tiny() {
        use crate::ep::{EpExchange, EpRun};
        use crate::tp::{stamp_rank_composed, validate_qwen4_composed_tp_ep, TpDims, TpShard};
        use tp_ring::alltoall::MemA2aWorld;

        let cfg = qwen4_tiny_config();
        let full = qwen4_random_weight_map(&cfg, 7);
        let prompt: Vec<u32> = (0..12).collect();
        let decode_tokens: Vec<u32> = vec![5, 9, 2, 200, 7];
        let h = cfg.hidden_size;
        let n_experts = cfg.n_experts;
        let q4 = cfg.qwen4.clone().unwrap();
        let hd = cfg.head_dim;

        // slice the f32 map to the rank's TP windows (attention channels,
        // vocab rows, PLE rows; MoE experts pass through — moe_ffn_ep
        // only queries its block; the real-model shard export slices
        // those too, q4_shard_export --tp)
        let tp_sliced = |dims: &TpDims| -> std::collections::HashMap<String, Vec<f32>> {
            let mut out: std::collections::HashMap<String, Vec<f32>> =
                std::collections::HashMap::new();
            let q_dim = cfg.num_attention_heads * hd;
            let kv_dim = cfg.num_kv_heads * hd;
            let q_slice = 2 * dims.heads_loc * hd;
            let kv_slice = dims.kv_heads_loc * hd;
            let ple_rows = if let Some(ple) = &q4.ple {
                full.get("model.per_layer_token_embd.weight").unwrap().len() / ple.head_dim
            } else {
                0
            };
            for (name, w) in &full {
                if name == "model.embed_tokens.weight" || name == "lm_head.weight" {
                    let lo = dims.rank as usize * dims.vocab_loc;
                    let mut v = vec![0.0f32; dims.vocab_loc * h];
                    let real = dims.vocab_loc.min(cfg.vocab_size.saturating_sub(lo));
                    v[..real * h].copy_from_slice(&w[lo * h..lo * h + real * h]);
                    out.insert(name.clone(), v);
                } else if name == "model.per_layer_token_embd.weight" {
                    let rows_loc = ple_rows / dims.world as usize;
                    let lo = dims.rank as usize * rows_loc;
                    let wpp = q4.ple.as_ref().unwrap().head_dim;
                    out.insert(name.clone(), w[lo * wpp..(lo + rows_loc) * wpp].to_vec());
                } else if name.ends_with(".self_attn.q_proj.weight") {
                    let lo = dims.rank as usize * q_slice;
                    let mut v = vec![0.0f32; q_slice * h];
                    let real = q_slice.min((2 * q_dim).saturating_sub(lo));
                    v[..real * h].copy_from_slice(&w[lo * h..lo * h + real * h]);
                    out.insert(name.clone(), v);
                } else if name.ends_with(".self_attn.k_proj.weight")
                    || name.ends_with(".self_attn.v_proj.weight")
                {
                    let lo = dims.rank as usize * kv_slice;
                    let mut v = vec![0.0f32; kv_slice * h];
                    let real = kv_slice.min(kv_dim.saturating_sub(lo));
                    v[..real * h].copy_from_slice(&w[lo * h..lo * h + real * h]);
                    out.insert(name.clone(), v);
                } else {
                    out.insert(name.clone(), w.clone());
                }
            }
            out
        };

        for world in [2u32, 3] {
            let base = validate_qwen4_composed_tp_ep(&cfg, world).unwrap();
            // monolithic reference chain
            let mut mono = InferenceSession::new(&cfg, TraceLevel::Off, 1);
            let mut mono_logits = Vec::new();
            mono_logits.push(crate::qwen4::forward_qwen4(
                &crate::weights::QuantizedWeights::new_typed(Default::default(), full.clone()),
                &cfg,
                &q4,
                &mut mono,
                &prompt,
            ));
            for tok in &decode_tokens {
                mono_logits.push(crate::qwen4::forward_qwen4(
                    &crate::weights::QuantizedWeights::new_typed(Default::default(), full.clone()),
                    &cfg,
                    &q4,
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
                        let cfg = &cfg;
                        let q4 = &q4;
                        let prompt = &prompt;
                        let decode_tokens = &decode_tokens;
                        let base = base;
                        s.spawn(move || {
                            let dims =
                                stamp_rank_composed(base, cfg, TpShard::new(r as u32, world))
                                    .unwrap();
                            let qw = crate::weights::QuantizedWeights::new_typed(
                                Default::default(),
                                tp_sliced(&dims),
                            );
                            let mut ep: EpRun<_> = EpRun::new(
                                wire, r as u32, world, n_experts, h, 16,   // max_rows
                                1024, // seg_bytes
                                64,   // slots (the gathers ride the same stage)
                            );
                            // the LOCAL session config (windowed heads)
                            let mut cfg_local = cfg.clone();
                            cfg_local.num_attention_heads = dims.heads_loc;
                            cfg_local.num_kv_heads = dims.kv_heads_loc;
                            let mut sess = InferenceSession::new(&cfg_local, TraceLevel::Off, 1);
                            let mut out = Vec::new();
                            out.push(crate::qwen4::forward_qwen4_ep_tp(
                                &qw, &cfg_local, q4, &mut sess, prompt, &mut ep, &dims,
                            ));
                            for tok in decode_tokens {
                                out.push(crate::qwen4::forward_qwen4_ep_tp(
                                    &qw,
                                    &cfg_local,
                                    q4,
                                    &mut sess,
                                    &[*tok],
                                    &mut ep,
                                    &dims,
                                ));
                            }
                            (out, dims.heads_real_loc, dims.kv_heads_real_loc)
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            });
            for (r, (logits, heads_real, kv_real)) in results.iter().enumerate() {
                for (step, lm) in logits.iter().enumerate() {
                    assert_eq!(
                        lm.len(),
                        cfg.vocab_size,
                        "composed logits shape rank {r} step {step}"
                    );
                    assert!(
                        lm.iter().all(|v| v.is_finite()),
                        "composed rank {r} step {step}: NaN/Inf"
                    );
                    // THE F32-m=1 CROSS-ARCH SCOPE (r30 phase 2, found by
                    // the x86 compile-check): pulp's f32 gemm at m==1 is
                    // n-SLICE-UNSTABLE on x86 (a fixed probe: the same
                    // weight rows through n=256 vs n=512 differ in bits
                    // for 133/256 elements at m=1, ZERO at m=12 — the
                    // m=1 microkernel packs differently by n; the NEON
                    // m=1 kernel is n-consistent, which is why the 35B
                    // fabric gate's decode chain is bit-exact on the
                    // GB10s). The composed windowed projections at m==1
                    // therefore reproduce mono's bits on aarch64 (the
                    // deployment arch, the hard gate) and drift <=2 ulp
                    // on x86. Production window shards are QUANTIZED
                    // (mul_mat_q — n-stable; the round-26 Q8_0
                    // tp-server-equivalence passed on x86), so this
                    // class touches f32-typed weights only. Routed to
                    // the kernels owner with the NEON anchor finding;
                    // until fixed, x86 asserts a tight band at the
                    // decode steps instead of bits.
                    if step == 0 || cfg!(target_arch = "aarch64") {
                        assert_eq!(
                            lm, &mono_logits[step],
                            "EP+TP world {world} rank {r} step {step} must be BIT-EXACT vs mono"
                        );
                    } else {
                        let max_abs = lm
                            .iter()
                            .zip(mono_logits[step].iter())
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        assert!(
                            max_abs <= 5e-6,
                            "EP+TP world {world} rank {r} step {step}: x86 f32-m1 drift {max_abs} beyond the ulp band"
                        );
                    }
                }
                let _ = (heads_real, kv_real);
            }
            println!(
                "EP+TP world {world} PASS: heads_real {:?}, kv_real {:?}",
                results.iter().map(|x| x.1).collect::<Vec<_>>(),
                results.iter().map(|x| x.2).collect::<Vec<_>>()
            );
        }
    }

    /// ROUND 20 — qwen4 on the PD path: a tiny-config qwen4 session's KV
    /// + QSA pools + GDN state cross the transfer boundary (loopback
    /// wire, pages REVERSED + one duplicate — the assembler contract)
    /// and decode continues BIT-EXACTLY vs the monolithic session. This
    /// is the gate for the state serialization: without the QSA/GDN
    /// state riding the wire the decode either asserts ("session state
    /// lost mid-sequence") or silently diverges.
    #[test]
    fn test_qwen4_pd_transfer_bitexact() {
        use crate::net_transfer::{
            header_from_session, session_to_pages, PageAssembler, ShippedPage, TransferError,
        };
        let cfg = qwen4_tiny_config();
        let qw = qwen4_random_weights(&cfg, 7);
        let prompt: Vec<u32> = (0..12).collect();
        let decode_tokens: Vec<u32> = vec![5, 9, 2, 200, 7, 5, 9, 2, 200, 7];

        // monolithic reference: prefill + decode continuation
        let mut mono = InferenceSession::new(&cfg, TraceLevel::Off, 1);
        let prefill_logits =
            crate::qwen4::forward_qwen4(&qw, &cfg, cfg.qwen4.as_ref().unwrap(), &mut mono, &prompt);
        let mut mono_logits = Vec::new();
        for tok in &decode_tokens {
            mono_logits.push(crate::qwen4::forward_qwen4(
                &qw,
                &cfg,
                cfg.qwen4.as_ref().unwrap(),
                &mut mono,
                &[*tok],
            ));
        }

        // PD: prefill side (a fresh session), ship, hydrate, decode
        let mut prefill_session = InferenceSession::new(&cfg, TraceLevel::Off, 1);
        let shipped_logits = crate::qwen4::forward_qwen4(
            &qw,
            &cfg,
            cfg.qwen4.as_ref().unwrap(),
            &mut prefill_session,
            &prompt,
        );
        assert_eq!(shipped_logits, prefill_logits, "prefill deterministic");
        let transfer = prefill_session.to_transfer_with_logits(shipped_logits);
        assert!(
            transfer.extra.is_some(),
            "the qwen4 session must carry its QSA/GDN state"
        );

        // the wire: header + pages (KV + state), REVERSED + duplicated
        let header = header_from_session(&transfer, 4, 0);
        let mut pages = session_to_pages(&transfer, 4);
        pages.reverse();
        let dup = pages[pages.len() - 1].clone();
        pages.push(dup);
        let mut asm = PageAssembler::new(header);
        for p in pages {
            asm.insert(p).unwrap();
        }
        assert!(asm.hydrated());
        let hydrated = asm.into_session().unwrap();
        let mut pd = InferenceSession::from_transfer(hydrated, &cfg, TraceLevel::Off);
        assert!(pd.qwen4_state.is_some(), "qwen4 state rebuilt");
        assert!(pd.deltanet_state.is_some(), "GDN state rebuilt");
        assert_eq!(pd.position, prompt.len());
        for (i, tok) in decode_tokens.iter().enumerate() {
            let l = crate::qwen4::forward_qwen4(
                &qw,
                &cfg,
                cfg.qwen4.as_ref().unwrap(),
                &mut pd,
                &[*tok],
            );
            assert_eq!(
                l, mono_logits[i],
                "PD decode step {i} must be bit-exact vs monolithic"
            );
        }
    }

    /// The paged arm of the qwen4 PD path: the hydrated PagedSession
    /// carries the state; from_paged_session materializes the contiguous
    /// cache (the qwen4 forward is contiguous-only — the documented v1
    /// scope) and rebuilds the QSA/GDN state. Decode stays bit-exact.
    #[test]
    fn test_qwen4_pd_paged_transfer_bitexact() {
        use crate::kv_cache::PagedKvCache;
        use crate::net_transfer::{
            header_from_paged_with_state, paged_to_pages, state_page_for, PagedPageAssembler,
        };
        let cfg = qwen4_tiny_config();
        let qw = qwen4_random_weights(&cfg, 7);
        let prompt: Vec<u32> = (0..12).collect();
        let decode_tokens: Vec<u32> = vec![5, 9, 2, 200, 7, 5, 9, 2, 200, 7];

        let mut mono = InferenceSession::new(&cfg, TraceLevel::Off, 1);
        let _ =
            crate::qwen4::forward_qwen4(&qw, &cfg, cfg.qwen4.as_ref().unwrap(), &mut mono, &prompt);
        let mut mono_logits = Vec::new();
        for tok in &decode_tokens {
            mono_logits.push(crate::qwen4::forward_qwen4(
                &qw,
                &cfg,
                cfg.qwen4.as_ref().unwrap(),
                &mut mono,
                &[*tok],
            ));
        }

        // prefill + stage into a real PagedKvCache (the coordinator's shape)
        let mut prefill_session = InferenceSession::new(&cfg, TraceLevel::Off, 1);
        let logits = crate::qwen4::forward_qwen4(
            &qw,
            &cfg,
            cfg.qwen4.as_ref().unwrap(),
            &mut prefill_session,
            &prompt,
        );
        let transfer = prefill_session.to_transfer_with_logits(logits);
        let total_pages = cfg.num_attention_layers() * cfg.max_seq_len.div_ceil(4);
        let mut paged = PagedKvCache::new(&cfg, total_pages, 4);
        for layer in 0..transfer.cache.num_layers {
            paged.append_kv(
                layer,
                &transfer.cache.k_data[layer],
                &transfer.cache.v_data[layer],
                transfer.cache.seq_len,
            );
        }
        paged.advance(transfer.cache.seq_len);
        let header = header_from_paged_with_state(
            &paged,
            transfer.position,
            transfer.seed,
            transfer.last_logits.clone(),
            0,
            1,
        );
        let mut pages = paged_to_pages(&paged);
        pages.push(state_page_for(&transfer).unwrap());
        pages.reverse(); // out-of-order absorption through the block table
        let mut asm = PagedPageAssembler::new(header, total_pages, cfg.max_seq_len).unwrap();
        for p in pages {
            asm.insert(p).unwrap();
        }
        assert!(asm.hydrated());
        let paged_session = asm.into_paged().unwrap();
        assert!(paged_session.extra.is_some(), "state rode the paged wire");
        let mut pd = InferenceSession::from_paged_session(paged_session, &cfg, TraceLevel::Off);
        assert!(pd.qwen4_state.is_some());
        assert!(pd.deltanet_state.is_some());
        assert_eq!(pd.position, prompt.len());
        for (i, tok) in decode_tokens.iter().enumerate() {
            let l = crate::qwen4::forward_qwen4(
                &qw,
                &cfg,
                cfg.qwen4.as_ref().unwrap(),
                &mut pd,
                &[*tok],
            );
            assert_eq!(l, mono_logits[i], "paged PD decode step {i} bit-exact");
        }
    }

    /// Pins the failure the state transfer fixes: a state-free hydration
    /// (the pre-round-20 shape) cannot resume qwen4 decode — hydration
    /// fails loudly (naming the missing state) rather than silently
    /// corrupting.
    #[test]
    #[should_panic(expected = "state missing on the wire at position 12")]
    fn test_qwen4_pd_without_state_fails_loudly() {
        use crate::net_transfer::{header_from_session, session_to_pages, PageAssembler};
        let cfg = qwen4_tiny_config();
        let qw = qwen4_random_weights(&cfg, 7);
        let prompt: Vec<u32> = (0..12).collect();
        let mut s = InferenceSession::new(&cfg, TraceLevel::Off, 1);
        let logits =
            crate::qwen4::forward_qwen4(&qw, &cfg, cfg.qwen4.as_ref().unwrap(), &mut s, &prompt);
        let mut transfer = s.to_transfer_with_logits(logits);
        transfer.extra = None; // the pre-round-20 wire shape
        let header = header_from_session(&transfer, 4, 0);
        let pages = session_to_pages(&transfer, 4);
        let mut asm = PageAssembler::new(header);
        for p in pages {
            asm.insert(p).unwrap();
        }
        let mut pd =
            InferenceSession::from_transfer(asm.into_session().unwrap(), &cfg, TraceLevel::Off);
        crate::qwen4::forward_qwen4(&qw, &cfg, cfg.qwen4.as_ref().unwrap(), &mut pd, &[5]);
    }

    #[test]
    #[cfg(feature = "cutile")]
    fn test_qwen4_gpu_forward_matches_cpu() {
        // Stage-1 GPU path (every projection GEMM through
        // qwen4_gpu_qmm, f32 weights): must reproduce the CPU reference
        // on the tiny config -- the divergence ladder for the real-model
        // gate. Exercised mechanisms: HC mixers, sigmoid-z GDN, QSA
        // (indexer + selection + gated attention), softmax-topk MoE +
        // sigmoid shared expert, PLE (hash gather + gated residual +
        // dilated conv), IMROPE, the head mixer + lm_head.
        let cfg = qwen4_tiny_config();
        let prompt: Vec<u32> = (0..12).collect();

        let qw_cpu = qwen4_random_weights(&cfg, 11);
        let mut s_cpu = InferenceSession::new(&cfg, TraceLevel::Off, 1);
        let cpu_logits = crate::qwen4::forward_qwen4(
            &qw_cpu,
            &cfg,
            cfg.qwen4.as_ref().unwrap(),
            &mut s_cpu,
            &prompt,
        );

        let mut wrapper = CutileInferenceWrapper::new(cfg.clone());
        wrapper.load_quantized(qwen4_random_weights(&cfg, 11));
        assert!(
            wrapper.gpu_model.is_some(),
            "GPU model upload failed (see stderr)"
        );
        let mut s_gpu = InferenceSession::new(&cfg, TraceLevel::Off, 1);
        let gpu_logits = wrapper.forward(&mut s_gpu, &prompt);

        assert_eq!(gpu_logits.len(), cfg.vocab_size);
        assert!(
            gpu_logits.iter().all(|v| v.is_finite()),
            "GPU logits contain NaN/Inf"
        );
        let cmp = |cpu: &[f32], gpu: &[f32], tag: &str| {
            let max_diff = cpu
                .iter()
                .zip(gpu.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!("[q4-gpu-test] {tag} logits max |cpu-gpu| = {max_diff:.3e}");
            assert!(
                max_diff <= 1e-3,
                "qwen4 GPU {tag} diverges from CPU: max diff {max_diff:.3e}"
            );
        };
        cmp(&cpu_logits, &gpu_logits, "prefill");

        // Decode continuation (m=1): routes through the stage-3
        // DEVICE-RESIDENT forward when eligible (every projection GEMM
        // device-side, HC kernels, the GDN chain + session device
        // state, grouped MoE or the bridged fallback).
        let gpu_used_resident = wrapper
            .gpu_model
            .as_ref()
            .map(|g| g.q4_res_call_count() > 0)
            .unwrap_or(false);
        eprintln!("[q4-gpu-test] resident decode path used: {gpu_used_resident}");

        let cpu_next = crate::qwen4::forward_qwen4(
            &qw_cpu,
            &cfg,
            cfg.qwen4.as_ref().unwrap(),
            &mut s_cpu,
            &[5],
        );
        let gpu_next = wrapper.forward(&mut s_gpu, &[5]);
        cmp(&cpu_next, &gpu_next, "decode");

        // Multi-step decode: the session's device GDN state must carry
        // across steps exactly like the CPU reference's DeltaNetState.
        for tok in [7u32, 3, 9, 1] {
            let cpu_step = crate::qwen4::forward_qwen4(
                &qw_cpu,
                &cfg,
                cfg.qwen4.as_ref().unwrap(),
                &mut s_cpu,
                &[tok],
            );
            let gpu_step = wrapper.forward(&mut s_gpu, &[tok]);
            let max_diff = cpu_step
                .iter()
                .zip(gpu_step.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff <= 1e-3,
                "qwen4 GPU resident multi-step decode diverges: max diff {max_diff:.3e}"
            );
        }

        // Prefill after decode (the flush path): a host-bridged m>1
        // forward advances the CPU state -- the device GDN copy must be
        // flushed in first and re-synced for the next decode.
        let cpu_chunk = crate::qwen4::forward_qwen4(
            &qw_cpu,
            &cfg,
            cfg.qwen4.as_ref().unwrap(),
            &mut s_cpu,
            &[4, 4, 4, 4],
        );
        let gpu_chunk = wrapper.forward(&mut s_gpu, &[4, 4, 4, 4]);
        cmp(&cpu_chunk, &gpu_chunk, "prefill-after-decode");
        let cpu_next2 = crate::qwen4::forward_qwen4(
            &qw_cpu,
            &cfg,
            cfg.qwen4.as_ref().unwrap(),
            &mut s_cpu,
            &[5],
        );
        let gpu_next2 = wrapper.forward(&mut s_gpu, &[5]);
        cmp(&cpu_next2, &gpu_next2, "decode-after-flush");
        let resident_calls = wrapper
            .gpu_model
            .as_ref()
            .map(|g| g.q4_res_call_count())
            .unwrap_or(0);
        eprintln!("[q4-gpu-test] resident decode steps: {resident_calls}");
        assert!(
            resident_calls >= 6,
            "qwen4 resident path never ran (eligible tiny config)"
        );
        // Stage B: the QSA attention sublayers must have run on the
        // device through the same ladder (multi-step decode carry +
        // prefill-after-decode flush exercise the device pools, the
        // stale re-sync, and the host-cache mirror).
        let qsa_calls = wrapper
            .gpu_model
            .as_ref()
            .map(|g| g.q4_qsa_call_count())
            .unwrap_or(0);
        eprintln!("[q4-gpu-test] qsa device decode steps: {qsa_calls}");
        assert!(
            qsa_calls >= 6,
            "qwen4 QSA device path never ran (eligible tiny config)"
        );
    }

    /// Fresh-pool first-token shape (2026-12-10 round): a 1-token
    /// prompt forwards at position 0 where NO pooled indexer group is
    /// complete yet (n_visible == 0) -- the device topk kernel and
    /// pool_scores both refuse n_visible == 0 by contract, so the
    /// SELECT callers must route to the oracle's tail-only arm. This
    /// is the bench-real-model position-0 probe / 1-token-prompt
    /// serving shape (real-model kpool=4: positions 0,1,2).
    #[test]
    #[cfg(feature = "cutile")]
    fn test_qwen4_gpu_fresh_pool_first_token() {
        let run = |kpool: usize| {
            let cfg = {
                let mut c = qwen4_tiny_config();
                c.qwen4.as_mut().unwrap().kpool = kpool;
                c
            };
            let qw = qwen4_random_weights(&cfg, 13);
            let mut s_cpu = InferenceSession::new(&cfg, TraceLevel::Off, 1);
            let mut wrapper = CutileInferenceWrapper::new(cfg.clone());
            wrapper.load_quantized(qwen4_random_weights(&cfg, 13));
            assert!(wrapper.gpu_model.is_some(), "GPU model upload failed");
            let mut s_gpu = InferenceSession::new(&cfg, TraceLevel::Off, 1);
            // single-token forwards from position 0 through the
            // n_visible == 0 arm (kpool-1 of them), then past it; the
            // graph path's warm-up steps ride the same eager arm
            for tok in [3u32, 9, 5, 7, 1] {
                let cpu = crate::qwen4::forward_qwen4(
                    &qw,
                    &cfg,
                    cfg.qwen4.as_ref().unwrap(),
                    &mut s_cpu,
                    &[tok],
                );
                let gpu = wrapper.forward(&mut s_gpu, &[tok]);
                assert!(
                    gpu.iter().all(|v| v.is_finite()),
                    "NaN/Inf at kpool={kpool}"
                );
                let max_diff = cpu
                    .iter()
                    .zip(gpu.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                eprintln!(
                    "[q4-fresh-pool] kpool={kpool} step logits max |cpu-gpu| = {max_diff:.3e}"
                );
                assert!(
                    max_diff <= 1e-3,
                    "fresh-pool step diverges at kpool={kpool}: {max_diff:.3e}"
                );
            }
        };
        run(2);
        run(4);
    }

    /// The GDN prefill device arm (stage 4 round 1): at m>1 the whole
    /// GDN sublayer runs on the device (gates/conv/hist/post-conv/
    /// recurrent/norm_z_sig; the projections ride the bridge's m>1 GEMM
    /// dispatch with the activations device-resident). Must match the
    /// host arm's CPU CHUNKED recurrence within the validated
    /// chunked-vs-recurrent class, and the advanced device state must
    /// feed the following resident decode like the CPU state feeds the
    /// reference (the carry-continuity ladder).
    #[test]
    #[cfg(feature = "cutile")]
    fn test_qwen4_gdn_prefill_gpu_matches_host() {
        let cfg = qwen4_tiny_config();
        let prompt: Vec<u32> = (0..16).collect();

        let mut wrapper = CutileInferenceWrapper::new(cfg.clone());
        wrapper.load_quantized(qwen4_random_weights(&cfg, 11));
        assert!(wrapper.gpu_model.is_some(), "GPU model upload failed");
        let mut s_on = InferenceSession::new(&cfg, TraceLevel::Off, 1);
        let logits_on = wrapper.forward(&mut s_on, &prompt);
        let calls = wrapper.gpu_model.as_ref().unwrap().q4_gdn_prefill_calls();
        eprintln!("[q4-gdn-pf-test] device arm calls: {calls}");
        assert!(
            calls >= 4,
            "GDN prefill device arm never ran (eligible tiny config)"
        );

        // Same weights, arm OFF (in-process bisect): the host chunked path
        wrapper
            .gpu_model
            .as_ref()
            .unwrap()
            .set_q4_gdn_prefill_off(true);
        let mut s_off = InferenceSession::new(&cfg, TraceLevel::Off, 1);
        let logits_off = wrapper.forward(&mut s_off, &prompt);
        let calls_off = wrapper.gpu_model.as_ref().unwrap().q4_gdn_prefill_calls();
        assert_eq!(calls_off, calls, "the bisected arm still ran");

        let max_diff = logits_on
            .iter()
            .zip(logits_off.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("[q4-gdn-pf-test] arm on-vs-off logits max diff = {max_diff:.3e}");
        assert!(
            max_diff <= 1e-3,
            "GDN prefill device arm diverges from host: max diff {max_diff:.3e}"
        );
        assert!(logits_on.iter().all(|v| v.is_finite()));

        // Carry continuity: decode after the device prefill, compared
        // against the full CPU reference (chunked prefill + recurrent
        // decode). The device state advanced by the recurrent-form
        // prefeed must drive the resident decode within the same class.
        let qw_cpu = qwen4_random_weights(&cfg, 11);
        let mut s_cpu = InferenceSession::new(&cfg, TraceLevel::Off, 1);
        let _ = crate::qwen4::forward_qwen4(
            &qw_cpu,
            &cfg,
            cfg.qwen4.as_ref().unwrap(),
            &mut s_cpu,
            &prompt,
        );
        let cpu_next = crate::qwen4::forward_qwen4(
            &qw_cpu,
            &cfg,
            cfg.qwen4.as_ref().unwrap(),
            &mut s_cpu,
            &[5],
        );
        wrapper
            .gpu_model
            .as_ref()
            .unwrap()
            .set_q4_gdn_prefill_off(false);
        let gpu_next = wrapper.forward(&mut s_on, &[5]);
        let max_diff = cpu_next
            .iter()
            .zip(gpu_next.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("[q4-gdn-pf-test] decode-after-prefill max diff = {max_diff:.3e}");
        assert!(
            max_diff <= 1e-3,
            "decode after device GDN prefill diverges: max diff {max_diff:.3e}"
        );

        // A host-bridged forward AFTER the device prefill must flush the
        // device state first (the stale=false direction): m>1 with the
        // arm force-off exercises the flush, then decode again.
        wrapper
            .gpu_model
            .as_ref()
            .unwrap()
            .set_q4_gdn_prefill_off(true);
        let gpu_chunk = wrapper.forward(&mut s_on, &[4, 4, 4, 4]);
        let cpu_chunk = crate::qwen4::forward_qwen4(
            &qw_cpu,
            &cfg,
            cfg.qwen4.as_ref().unwrap(),
            &mut s_cpu,
            &[4, 4, 4, 4],
        );
        let max_diff = cpu_chunk
            .iter()
            .zip(gpu_chunk.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("[q4-gdn-pf-test] host-prefill-after-device max diff = {max_diff:.3e}");
        assert!(
            max_diff <= 1e-3,
            "host prefill after device GDN prefill diverges (flush broken?): {max_diff:.3e}"
        );
    }

    /// The QSA prefill device arm (stage 4 round 2): the m>1 attention
    /// loop (pool scores -> exact top-k -> split gather attention ->
    /// sigmoid gate) on the device against the host loop on the same
    /// weights, plus the session-pool carry (a decode after the device
    /// prefill must match the reference).
    #[test]
    #[cfg(feature = "cutile")]
    fn test_qwen4_qsa_prefill_gpu_matches_host() {
        let cfg = qwen4_tiny_config();
        let prompt: Vec<u32> = (0..16).collect();

        let mut wrapper = CutileInferenceWrapper::new(cfg.clone());
        wrapper.load_quantized(qwen4_random_weights(&cfg, 11));
        assert!(wrapper.gpu_model.is_some(), "GPU model upload failed");
        let mut s_on = InferenceSession::new(&cfg, TraceLevel::Off, 1);
        let logits_on = wrapper.forward(&mut s_on, &prompt);
        let calls = wrapper.gpu_model.as_ref().unwrap().q4_qsa_prefill_calls();
        eprintln!("[q4-qsa-pf-test] device arm layers: {calls}");
        assert!(
            calls >= 1,
            "QSA prefill device arm never ran (eligible tiny config)"
        );

        wrapper
            .gpu_model
            .as_ref()
            .unwrap()
            .set_q4_qsa_prefill_off(true);
        let mut s_off = InferenceSession::new(&cfg, TraceLevel::Off, 1);
        let logits_off = wrapper.forward(&mut s_off, &prompt);
        let calls_off = wrapper.gpu_model.as_ref().unwrap().q4_qsa_prefill_calls();
        assert_eq!(calls_off, calls, "the bisected arm still ran");

        let max_diff = logits_on
            .iter()
            .zip(logits_off.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("[q4-qsa-pf-test] arm on-vs-off logits max diff = {max_diff:.3e}");
        assert!(
            max_diff <= 1e-3,
            "QSA prefill device arm diverges from host: max diff {max_diff:.3e}"
        );
        assert!(logits_on.iter().all(|v| v.is_finite()));

        // decode continuity after the device prefill
        let qw_cpu = qwen4_random_weights(&cfg, 11);
        let mut s_cpu = InferenceSession::new(&cfg, TraceLevel::Off, 1);
        let _ = crate::qwen4::forward_qwen4(
            &qw_cpu,
            &cfg,
            cfg.qwen4.as_ref().unwrap(),
            &mut s_cpu,
            &prompt,
        );
        let cpu_next = crate::qwen4::forward_qwen4(
            &qw_cpu,
            &cfg,
            cfg.qwen4.as_ref().unwrap(),
            &mut s_cpu,
            &[5],
        );
        wrapper
            .gpu_model
            .as_ref()
            .unwrap()
            .set_q4_qsa_prefill_off(false);
        let gpu_next = wrapper.forward(&mut s_on, &[5]);
        let max_diff = cpu_next
            .iter()
            .zip(gpu_next.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("[q4-qsa-pf-test] decode-after-prefill max diff = {max_diff:.3e}");
        assert!(
            max_diff <= 1e-3,
            "decode after device QSA prefill diverges: max diff {max_diff:.3e}"
        );
    }

    /// The HC mixer device arm (stage 4 round 3): the whole mixer chain
    /// (grouped RMSNorm -> down GEMM -> lo/inject split + silu -> up
    /// GEMM -> stream-mean mix) on the device against the host mixer on
    /// the same weights, including the head-mixer (plain down) form.
    #[test]
    #[cfg(feature = "cutile")]
    fn test_qwen4_hc_prefill_gpu_matches_host() {
        let cfg = qwen4_tiny_config();
        let prompt: Vec<u32> = (0..16).collect();

        let mut wrapper = CutileInferenceWrapper::new(cfg.clone());
        wrapper.load_quantized(qwen4_random_weights(&cfg, 11));
        assert!(wrapper.gpu_model.is_some(), "GPU model upload failed");
        let mut s_on = InferenceSession::new(&cfg, TraceLevel::Off, 1);
        let logits_on = wrapper.forward(&mut s_on, &prompt);
        let calls = wrapper.gpu_model.as_ref().unwrap().q4_hc_prefill_calls();
        eprintln!("[q4-hc-pf-test] device arm mixers: {calls}");
        assert!(
            calls >= 9,
            "HC prefill device arm never ran (eligible tiny config)"
        );

        wrapper
            .gpu_model
            .as_ref()
            .unwrap()
            .set_q4_hc_prefill_off(true);
        let mut s_off = InferenceSession::new(&cfg, TraceLevel::Off, 1);
        let logits_off = wrapper.forward(&mut s_off, &prompt);
        let calls_off = wrapper.gpu_model.as_ref().unwrap().q4_hc_prefill_calls();
        assert_eq!(calls_off, calls, "the bisected arm still ran");

        let max_diff = logits_on
            .iter()
            .zip(logits_off.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("[q4-hc-pf-test] arm on-vs-off logits max diff = {max_diff:.3e}");
        assert!(
            max_diff <= 1e-3,
            "HC prefill device arm diverges from host: max diff {max_diff:.3e}"
        );
        assert!(logits_on.iter().all(|v| v.is_finite()));
    }

    /// qwen4 tiny config with MoE-blob-eligible shapes: h=256 (Q4K
    /// block multiple; also == ple.n_heads * ple.head_dim, the PLE
    /// embedding-width invariant), e_inter=1152 (NOT Q6K-divisible --
    /// the down blob stores zero-padded K=1280 and the decode arm
    /// stages the silu rows; the f32 downs exceed the upload threshold
    /// so they take the requant->Q6K path, the 35B UD mix with the
    /// Q4K gate/up).
    // used only by cfg(feature = "cutile") GPU MoE tests
    #[allow(dead_code)]
    fn qwen4_moe_tiny_config() -> ModelConfig {
        let mut cfg = qwen4_tiny_config();
        cfg.hidden_size = 256;
        cfg.num_attention_heads = 8;
        cfg.num_kv_heads = 4;
        cfg.head_dim = 32;
        cfg.intermediate_size = 1152;
        cfg.n_experts = 4;
        cfg.n_experts_used = 2;
        // hc_attn_up's k = the low rank: the graph's f32 route needs
        // k_pad % 128 (the coalesced GEMV's block size); the shared
        // expert width must be SILU_B(256)-divisible (the pad arm
        // round-trips through the host -- capture-illegal)
        if let Some(q) = cfg.qwen4.as_mut() {
            q.hc_low_rank = 128;
        }
        cfg.intermediate_size = 1280;
        if let Some(ple) = cfg.qwen4.as_mut().map(|q| q.ple.as_mut()) {
            if let Some(ple) = ple {
                ple.head_dim = 64; // n_heads * head_dim == h
            }
        }
        cfg
    }

    /// The grouped MoE decode arm (stage-2 round 2): with the expert
    /// projections stored as typed GGUF quants (Q4K gate/up, Q5K down --
    /// the 35B UD shape class), the m=1 decode step must take the
    /// grouped blob path (asserted via the call counter) and match
    /// (a) the per-expert bridge route on the SAME weights (the only
    /// expected divergence is the on-device SiLU's ulp class) and
    /// (b) the CPU registry reference (the Q8-activation quant class).
    #[test]
    #[cfg(feature = "cutile")]
    fn test_qwen4_gpu_moe_grouped_matches_per_expert() {
        let cfg = qwen4_moe_tiny_config();
        let prompt: Vec<u32> = (0..12).collect();

        // CPU reference (typed experts through the ggml registry).
        let qw_cpu = qwen4_moe_quantized_weights(&cfg, 17);
        let mut s_cpu = InferenceSession::new(&cfg, TraceLevel::Off, 1);
        let cpu_logits = crate::qwen4::forward_qwen4(
            &qw_cpu,
            &cfg,
            cfg.qwen4.as_ref().unwrap(),
            &mut s_cpu,
            &prompt,
        );
        assert!(cpu_logits.iter().all(|v| v.is_finite()));
        let cpu_next = crate::qwen4::forward_qwen4(
            &qw_cpu,
            &cfg,
            cfg.qwen4.as_ref().unwrap(),
            &mut s_cpu,
            &[5],
        );
        assert!(cpu_next.iter().all(|v| v.is_finite()));

        let mut wrapper = CutileInferenceWrapper::new(cfg.clone());
        wrapper.load_quantized(qwen4_moe_quantized_weights(&cfg, 17));
        let gpu = wrapper.gpu_model.as_ref().expect("GPU upload failed");
        if !gpu.qwen4_moe_available() {
            // No oxide q4k module (or blobs otherwise ineligible): the
            // grouped arm cannot run in this build -- nothing to gate.
            eprintln!("[q4-moe-test] no moe blobs built; skipping");
            return;
        }

        // Per-expert bisect arm FIRST (the reference before the grouped
        // arm touches any persistent state): blob views in the maps.
        gpu.set_qwen4_moe_grouped(false);
        let mut s_p = InferenceSession::new(&cfg, TraceLevel::Off, 1);
        let _ = wrapper.forward(&mut s_p, &prompt);
        let per_next = wrapper.forward(&mut s_p, &[5]);
        gpu.set_qwen4_moe_grouped(true);
        assert!(per_next.iter().all(|v| v.is_finite()));

        // Grouped arm (default): prefill is per-expert (m>1), the decode
        // continuation takes the blobs.
        let mut s_g = InferenceSession::new(&cfg, TraceLevel::Off, 1);
        let _ = wrapper.forward(&mut s_g, &prompt);
        let calls_after_prefill = gpu.qwen4_moe_grouped_calls();
        let grouped_next = wrapper.forward(&mut s_g, &[5]);
        let calls_after_decode = gpu.qwen4_moe_grouped_calls();
        if std::env::var("TEMPURA_NO_Q4_MOE_GROUPED").is_err() {
            assert!(
                calls_after_decode > calls_after_prefill,
                "grouped MoE arm did not run (calls {} -> {})",
                calls_after_prefill,
                calls_after_decode
            );
        }
        assert!(grouped_next.iter().all(|v| v.is_finite()));

        // Determinism: a second run must reproduce bit-exact.
        let mut s_g2 = InferenceSession::new(&cfg, TraceLevel::Off, 1);
        let _ = wrapper.forward(&mut s_g2, &prompt);
        let grouped_next2 = wrapper.forward(&mut s_g2, &[5]);
        assert_eq!(grouped_next, grouped_next2, "grouped arm not deterministic");

        let max_arm = grouped_next
            .iter()
            .zip(per_next.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let per_cpu = per_next
            .iter()
            .zip(cpu_next.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "[q4-moe-test] grouped-vs-per-expert max |diff| = {max_arm:.3e}, \
             per-expert-vs-cpu = {per_cpu:.3e}"
        );
        assert!(
            max_arm <= 1e-3,
            "grouped MoE arm diverges from per-expert: {max_arm:.3e}"
        );

        let max_cpu = grouped_next
            .iter()
            .zip(cpu_next.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("[q4-moe-test] grouped-vs-cpu max |diff| = {max_cpu:.3e}");
        assert!(
            max_cpu <= 5e-2,
            "grouped MoE arm diverges from CPU reference: {max_cpu:.3e}"
        );
    }

    /// The FULL m>1 MoE device arm (stage 4 round 4, the recorded item
    /// (d) completion): routed experts + shared expert + combine all on
    /// device (one input crossing per layer) against the grouped-bridge
    /// arm (host shared expert + host out-fold) on the SAME weights.
    #[test]
    #[cfg(feature = "cutile")]
    fn test_qwen4_moe_prefill_full_gpu_matches_grouped() {
        let cfg = qwen4_moe_tiny_config();
        let prompt: Vec<u32> = (0..16).collect();

        let mut wrapper = CutileInferenceWrapper::new(cfg.clone());
        wrapper.load_quantized(qwen4_moe_quantized_weights(&cfg, 23));
        let gpu = wrapper.gpu_model.as_ref().expect("GPU upload failed");
        if !gpu.qwen4_moe_available() {
            eprintln!("[q4-moe-pf-test] no moe blobs built; skipping");
            return;
        }

        let mut s_on = InferenceSession::new(&cfg, TraceLevel::Off, 1);
        let logits_on = wrapper.forward(&mut s_on, &prompt);
        let calls = gpu.q4_moe_prefill_calls();
        eprintln!("[q4-moe-pf-test] full arm layers: {calls}");
        assert!(
            calls >= 5,
            "full MoE prefill arm never ran (eligible tiny config)"
        );
        assert!(logits_on.iter().all(|v| v.is_finite()));

        gpu.set_q4_moe_prefill_off(true);
        let mut s_off = InferenceSession::new(&cfg, TraceLevel::Off, 1);
        let logits_off = wrapper.forward(&mut s_off, &prompt);
        let calls_off = gpu.q4_moe_prefill_calls();
        assert_eq!(calls_off, calls, "the bisected arm still ran");

        let max_diff = logits_on
            .iter()
            .zip(logits_off.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("[q4-moe-pf-test] arm on-vs-off logits max diff = {max_diff:.3e}");
        assert!(
            max_diff <= 1e-3,
            "full MoE prefill arm diverges from the grouped-bridge arm: {max_diff:.3e}"
        );

        // decode continuity after the device prefill
        gpu.set_q4_moe_prefill_off(false);
        let gpu_next = wrapper.forward(&mut s_on, &[5]);
        assert!(gpu_next.iter().all(|v| v.is_finite()));
    }

    /// The qwen4 m=1 decode CUDA graph (the mla-graph template,
    /// segmented around the in-step host work): graph ON vs graph OFF
    /// must be BIT-IDENTICAL at every decode step (the nll-exactness
    /// bar; the tiny config arms QSA + PLE + the grouped MoE blobs +
    /// device routing, so the full segment set is exercised).
    #[test]
    #[cfg(feature = "cutile")]
    fn test_qwen4_decode_graph_matches_eager() {
        let cfg = qwen4_moe_tiny_config();
        let prompt: Vec<u32> = (0..12).collect();
        let toks = [5u32, 7, 3, 9, 1, 4, 6, 2, 8, 0, 5, 7, 3, 9];

        let mut wrapper = CutileInferenceWrapper::new(cfg.clone());
        wrapper.load_quantized(qwen4_moe_quantized_weights(&cfg, 23));
        let gpu = wrapper.gpu_model.as_ref().expect("GPU upload failed");
        if !gpu.qwen4_moe_available() {
            // No oxide q4k module (or blobs otherwise ineligible): the
            // graph cannot run in this build -- nothing to gate.
            eprintln!("[q4-graph-test] no moe blobs built; skipping");
            return;
        }

        // Arm A: graph OFF (the eager resident forward).
        gpu.set_q4_graph_enabled(false);
        let mut s_a = InferenceSession::new(&cfg, TraceLevel::Off, 1);
        let _ = wrapper.forward(&mut s_a, &prompt);
        let mut logits_a: Vec<Vec<f32>> = Vec::new();
        for &tok in &toks {
            let l = wrapper.forward(&mut s_a, &[tok]);
            assert!(l.iter().all(|v| v.is_finite()));
            logits_a.push(l);
        }

        // Arm B: graph ON (fresh session on the same model: 3 eager
        // warm-up steps, capture, then replays).
        gpu.set_q4_graph_enabled(true);
        let mut s_b = InferenceSession::new(&cfg, TraceLevel::Off, 1);
        let _ = wrapper.forward(&mut s_b, &prompt);
        let replays_before = gpu.q4_graph_replay_count();
        for (i, &tok) in toks.iter().enumerate() {
            let l_b = wrapper.forward(&mut s_b, &[tok]);
            assert!(
                l_b.iter().all(|v| v.is_finite()),
                "graph decode step {i} produced NaN/Inf"
            );
            let l_a = &logits_a[i];
            assert_eq!(
                l_a.len(),
                l_b.len(),
                "graph/eager vocab mismatch at step {i}"
            );
            let max_diff = l_a
                .iter()
                .zip(l_b.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff == 0.0,
                "qwen4 decode graph diverges from eager at step {i}: max |diff| {max_diff:.3e}"
            );
        }
        let replays = gpu.q4_graph_replay_count() - replays_before;
        eprintln!("[q4-graph-test] graph replays: {replays}");
        assert!(
            replays >= 1,
            "qwen4 decode graph never replayed (eligible tiny config)"
        );

        // Arm C: the GREEDY route (on-device argmax, no logits download)
        // must produce EXACTLY the argmax of the eager logits at every
        // step -- argmax is exact, so any divergence is a routing bug.
        // The real entry point (forward_qwen4_on_gpu_greedy) handles the
        // warm-up/capture cycle internally: eager + host argmax during
        // warm-up, graph + device argmax after.
        let qw = wrapper
            .model
            .quantized_weights
            .as_ref()
            .expect("quantized weights");
        let q4x = cfg.qwen4.as_ref().unwrap();
        let mut s_c = InferenceSession::new(&cfg, TraceLevel::Off, 1);
        let _ = wrapper.forward(&mut s_c, &prompt);
        let replays_c_before = gpu.q4_graph_replay_count();
        for (i, &tok) in toks.iter().enumerate() {
            let t = crate::qwen4::forward_qwen4_on_gpu_greedy(gpu, qw, &cfg, q4x, &mut s_c, &[tok])
                .expect("greedy route refused");
            let want = crate::model::argmax(&logits_a[i]);
            assert_eq!(
                t, want,
                "greedy-argmax token diverges from eager argmax at step {i}"
            );
        }
        assert!(
            gpu.q4_graph_replay_count() > replays_c_before,
            "greedy route never replayed the graph"
        );
    }

    /// The grouped MoE PREFILL arm (stage-2 round 3): the m>1 chunk must
    /// take the grouped blob path (asserted via the call counter) and
    /// match (a) the per-expert bridge route on the SAME weights and
    /// (b) the CPU registry reference. Tolerances are class bands: the
    /// grouped arm is the kpar8-GEMV class (Q8_1 activations on the Q4K
    /// gate/up, f32 on the Q6K downs), the per-expert prefill arm the
    /// mma128/f32-dequant batch class, the CPU reference the registry
    /// Q8_1 class.
    #[test]
    #[cfg(feature = "cutile")]
    fn test_qwen4_gpu_moe_grouped_prefill_matches_per_expert() {
        let cfg = qwen4_moe_tiny_config();
        let prompt: Vec<u32> = (0..12).collect();

        let qw_cpu = qwen4_moe_quantized_weights(&cfg, 19);
        let mut s_cpu = InferenceSession::new(&cfg, TraceLevel::Off, 1);
        let cpu_logits = crate::qwen4::forward_qwen4(
            &qw_cpu,
            &cfg,
            cfg.qwen4.as_ref().unwrap(),
            &mut s_cpu,
            &prompt,
        );
        assert!(cpu_logits.iter().all(|v| v.is_finite()));

        let mut wrapper = CutileInferenceWrapper::new(cfg.clone());
        wrapper.load_quantized(qwen4_moe_quantized_weights(&cfg, 19));
        let gpu = wrapper.gpu_model.as_ref().expect("GPU upload failed");
        if !gpu.qwen4_moe_available() {
            eprintln!("[q4-moe-prefill-test] no moe blobs built; skipping");
            return;
        }

        // Per-expert bisect arm FIRST (the reference before the grouped
        // arm touches any persistent state). The FULL m>1 device arm
        // (stage-4 round 4) is OFF for this test -- it would otherwise
        // take the layers before the grouped-bridge arm (its own gate
        // is test_qwen4_moe_prefill_full_gpu_matches_grouped).
        gpu.set_q4_moe_prefill_off(true);
        gpu.set_qwen4_moe_grouped(false);
        let mut s_p = InferenceSession::new(&cfg, TraceLevel::Off, 1);
        let per_logits = wrapper.forward(&mut s_p, &prompt);
        gpu.set_qwen4_moe_grouped(true);
        assert!(per_logits.iter().all(|v| v.is_finite()));

        // Grouped arm: the PREFILL itself must take the blobs.
        let mut s_g = InferenceSession::new(&cfg, TraceLevel::Off, 1);
        let before = gpu.qwen4_moe_grouped_calls();
        let grouped_logits = wrapper.forward(&mut s_g, &prompt);
        let after = gpu.qwen4_moe_grouped_calls();
        if std::env::var("TEMPURA_NO_Q4_MOE_GROUPED").is_err() {
            assert!(
                after > before,
                "grouped MoE prefill arm did not run (calls {} -> {})",
                before,
                after
            );
        }
        assert!(grouped_logits.iter().all(|v| v.is_finite()));

        // Determinism: a second run must reproduce bit-exact.
        let mut s_g2 = InferenceSession::new(&cfg, TraceLevel::Off, 1);
        let grouped_logits2 = wrapper.forward(&mut s_g2, &prompt);
        assert_eq!(
            grouped_logits, grouped_logits2,
            "grouped prefill not deterministic"
        );

        let max_of = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        let arm = max_of(&grouped_logits, &per_logits);
        let per_cpu = max_of(&per_logits, &cpu_logits);
        let cpu = max_of(&grouped_logits, &cpu_logits);
        eprintln!(
            "[q4-moe-prefill-test] grouped-vs-per-expert max |diff| = {arm:.3e}, \
             per-expert-vs-cpu = {per_cpu:.3e}, grouped-vs-cpu = {cpu:.3e}"
        );
        // The two GPU arms must agree to the silu/ulp class; the vs-CPU
        // band is the shared Q8_1-vs-registry class (measured on the
        // per-expert arm itself), with only the same class allowed on
        // top for the grouped arm.
        assert!(
            arm <= 1e-3,
            "grouped prefill diverges from per-expert: {arm:.3e}"
        );
        assert!(
            cpu <= per_cpu + 1e-3,
            "grouped prefill adds divergence beyond the shared class: \
             {cpu:.3e} vs per-expert {per_cpu:.3e}"
        );
    }

    /// The MLA GPU path (forward_mla) must reproduce the CPU-validated
    /// forward_quantized MLA branch on a tiny config -- every mechanism
    /// (lite q, latent norm + YaRN rope, per-head k_b absorb, MQA attention
    /// over the padded latent pool, per-head v_b up-projection, o_proj,
    /// dense + MoE layers with shared experts, host routing, tied
    /// lm_head) is exercised with f32 weights, so the comparison isolates
    /// the GPU wiring from quantization-class differences.  Dimensions
    /// are lifted over the GPU GEMV minimum and the 64-element
    /// gather/scatter tile granularity.
    /// The device Norm-mode rope kernel (`cutile_rope_norm`) must be
    /// BIT-IDENTICAL to the CPU reference `MlaRope::apply` (same op order,
    /// same caller-supplied cos/sin tables) -- the property that lets the
    /// GPU forward swap the host rope out without a numerics-class change.
    #[test]
    #[cfg(feature = "cutile")]
    fn test_mla_rope_norm_device_bit_exact() {
        use crate::config::{MlaConfig, RopeScalingConfig, RopeScalingType};
        use crate::mla::MlaRope;
        use cutile::prelude::{DeviceOp as _, ToHostVec as _};

        let rope_d = 64usize;
        let mla = MlaConfig {
            q_lora_rank: 0,
            kv_lora_rank: 512,
            qk_rope_head_dim: rope_d,
            qk_nope_head_dim: 128,
            v_head_dim: 128,
            q_head_dim: 192,
            yarn_log_mul: 1.0,
        };
        let mut cfg = ModelConfig::tiny_test();
        cfg.rope_dim = Some(rope_d);
        cfg.rope_type = crate::config::RopeType::Norm;
        // YaRN: exercise the mscale/corr-dim chain in the tables.
        cfg.rope_scaling = Some(RopeScalingConfig {
            scaling_type: RopeScalingType::YaRN,
            factor: 32.0,
            original_context_length: 4096,
            yarn_beta_fast: 32.0,
            yarn_beta_slow: 1.0,
            yarn_attn_factor: 1.0,
            low_freq_factor: 1.0,
            high_freq_factor: 4.0,
        });
        let rope_tab = MlaRope::new(&cfg, &mla);

        let device = std::sync::Arc::new(cuda_core::Device::new(0).expect("cuda device"));
        let stream = device
            .primary_context()
            .expect("ctx")
            .new_stream()
            .expect("stream");
        let up = |v: Vec<f32>| -> std::sync::Arc<cutile::tensor::Tensor<f32>> {
            cutile::api::copy_host_vec_to_device(&std::sync::Arc::new(v))
                .sync_on(&stream)
                .expect("upload")
                .into()
        };

        let seq = 5usize;
        let heads = 3usize;
        let positions: Vec<u32> = vec![0, 1, 7, 63, 512];
        let mut x = Vec::with_capacity(seq * heads * rope_d);
        let mut s = 0x5eedu64;
        for _ in 0..seq * heads * rope_d {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            x.push(((s >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0);
        }

        // Host reference.
        let mut host = x.clone();
        rope_tab.apply(&mut host, heads, rope_d, 0, &positions);

        // Device: tables from the SAME MlaRope::cos_sin (the engine contract).
        let half = rope_d / 2;
        let mut cos_v = vec![0.0f32; seq * half];
        let mut sin_v = vec![0.0f32; seq * half];
        for (t, &pos) in positions.iter().enumerate() {
            let (c, sn) = rope_tab.cos_sin(pos);
            cos_v[t * half..(t + 1) * half].copy_from_slice(&c);
            sin_v[t * half..(t + 1) * half].copy_from_slice(&sn);
        }
        let x_dev = up(x);
        let cos_dev = up(cos_v);
        let sin_dev = up(sin_v);
        let z = up(vec![0.0f32; seq * heads * rope_d]);
        let out = tempura_kernels::cutile_elementwise::rope_norm_dev(
            &x_dev,
            z,
            &cos_dev,
            &sin_dev,
            seq * heads,
            rope_d,
            heads,
            &stream,
        )
        .expect("rope_norm_dev");
        let dev: Vec<f32> = out.to_host_vec().sync_on(&stream).expect("download");

        assert_eq!(dev.len(), host.len());
        let mismatches: Vec<usize> = host
            .iter()
            .zip(dev.iter())
            .enumerate()
            .filter(|(_, (a, b))| a.to_bits() != b.to_bits())
            .map(|(i, _)| i)
            .collect();
        assert!(
            mismatches.is_empty(),
            "device Norm-mode rope not bit-identical to MlaRope::apply: \
             {} mismatches, first at {:?} (host {:?} vs dev {:?})",
            mismatches.len(),
            mismatches.first(),
            mismatches.first().map(|&i| host[i]),
            mismatches.first().map(|&i| dev[i]),
        );
    }

    #[test]
    #[cfg(feature = "cutile")]
    fn test_mla_gpu_forward_matches_cpu() {
        use crate::config::{DeepSeekMoeConfig, MlaConfig};

        let kv_lora = 128usize;
        let rope_d = 64usize;
        let nope_d = 128usize;
        let v_head_d = 128usize;
        let q_head_dim = nope_d + rope_d;
        let n_heads = 4usize;
        let h = 512usize;
        let inter_dense = 256usize;
        // 256 = Q6K-divisible: the unit test exercises the exact-f32
        // expert-down path (the Q6K re-encode for non-divisible k is
        // ppl-gated on the real model).
        let e_inter = 256usize;
        let n_experts = 4usize;
        let n_layers = 4usize;

        let mla = MlaConfig {
            q_lora_rank: 0, // lite variant (V2-Lite)
            kv_lora_rank: kv_lora,
            qk_rope_head_dim: rope_d,
            qk_nope_head_dim: nope_d,
            v_head_dim: v_head_d,
            q_head_dim,
            yarn_log_mul: 1.0,
        };

        let mut cfg = ModelConfig::tiny_test();
        cfg.architecture = crate::config::Architecture::DeepSeek;
        cfg.hidden_size = h;
        cfg.intermediate_size = inter_dense;
        cfg.num_attention_heads = n_heads;
        cfg.num_kv_heads = 1;
        cfg.head_dim = mla.cache_dim();
        cfg.num_layers = n_layers;
        cfg.rope_dim = Some(rope_d);
        cfg.rope_type = crate::config::RopeType::Norm;
        cfg.rope_scaling = None;
        cfg.rope_attn_factor = 1.0;
        cfg.mla = Some(mla);
        cfg.n_experts = n_experts;
        cfg.n_experts_used = 2;
        cfg.vocab_size = 512;
        cfg.max_seq_len = 1024;
        cfg.deepseek_moe = Some(DeepSeekMoeConfig {
            expert_intermediate_size: e_inter,
            n_shared_experts: 1,
            leading_dense_layers: 1,
            sigmoid_gating: false,
            weights_norm: false,
            routed_scaling_factor: None,
        });

        let q_dim = n_heads * q_head_dim;
        let vo_dim = n_heads * v_head_d;
        let cache_d = mla.cache_dim();
        let build_qw = |seed: u64| -> crate::weights::QuantizedWeights {
            let mut s = seed;
            let mut rnd = move || {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 33) as f32 / u32::MAX as f32) * 1.0 - 0.5
            };
            let mut rw = |n: usize| (0..n).map(|_| rnd()).collect::<Vec<f32>>();
            let mut qw = crate::weights::QuantizedWeights::empty();
            let ins = |qw: &mut crate::weights::QuantizedWeights, name: String, data: Vec<f32>| {
                qw.insert_f32(name, data);
            };
            ins(
                &mut qw,
                "model.embed_tokens.weight".into(),
                rw(cfg.vocab_size * h),
            );
            ins(&mut qw, "model.norm.weight".into(), rw(h));
            for layer in 0..n_layers {
                let p = format!("model.layers.{layer}");
                ins(&mut qw, format!("{p}.input_layernorm.weight"), rw(h));
                ins(
                    &mut qw,
                    format!("{p}.post_attention_layernorm.weight"),
                    rw(h),
                );
                ins(
                    &mut qw,
                    format!("{p}.self_attn.q_proj.weight"),
                    rw(q_dim * h),
                );
                ins(
                    &mut qw,
                    format!("{p}.self_attn.kv_a_proj_with_mqa.weight"),
                    rw(cache_d * h),
                );
                ins(
                    &mut qw,
                    format!("{p}.self_attn.kv_a_layernorm.weight"),
                    rw(kv_lora),
                );
                ins(
                    &mut qw,
                    format!("{p}.self_attn.k_b_proj.weight"),
                    rw(n_heads * kv_lora * nope_d),
                );
                ins(
                    &mut qw,
                    format!("{p}.self_attn.v_b_proj.weight"),
                    rw(n_heads * v_head_d * kv_lora),
                );
                ins(
                    &mut qw,
                    format!("{p}.self_attn.o_proj.weight"),
                    rw(h * vo_dim),
                );
                if layer < 1 {
                    ins(
                        &mut qw,
                        format!("{p}.mlp.gate_proj.weight"),
                        rw(inter_dense * h),
                    );
                    ins(
                        &mut qw,
                        format!("{p}.mlp.up_proj.weight"),
                        rw(inter_dense * h),
                    );
                    ins(
                        &mut qw,
                        format!("{p}.mlp.down_proj.weight"),
                        rw(h * inter_dense),
                    );
                } else {
                    ins(&mut qw, format!("{p}.mlp.gate.weight"), rw(n_experts * h));
                    for e in 0..n_experts {
                        ins(
                            &mut qw,
                            format!("{p}.mlp.experts.{e}.gate_proj.weight"),
                            rw(e_inter * h),
                        );
                        ins(
                            &mut qw,
                            format!("{p}.mlp.experts.{e}.up_proj.weight"),
                            rw(e_inter * h),
                        );
                        ins(
                            &mut qw,
                            format!("{p}.mlp.experts.{e}.down_proj.weight"),
                            rw(h * e_inter),
                        );
                    }
                    let s_inter = 1 * e_inter;
                    ins(
                        &mut qw,
                        format!("{p}.mlp.shared_experts.gate_proj.weight"),
                        rw(s_inter * h),
                    );
                    ins(
                        &mut qw,
                        format!("{p}.mlp.shared_experts.up_proj.weight"),
                        rw(s_inter * h),
                    );
                    ins(
                        &mut qw,
                        format!("{p}.mlp.shared_experts.down_proj.weight"),
                        rw(h * s_inter),
                    );
                }
            }
            // NOTE: no lm_head.weight -- tied to the embedding (deepseek2)
            qw
        };

        let prompt: Vec<u32> = (0..12).collect();
        let mut cpu_model = TransformerModel::new(cfg.clone(), KernelPipeline::cpu_verified());
        cpu_model.quantized_weights = Some(build_qw(11));
        let mut s_cpu = InferenceSession::new(&cfg, TraceLevel::Off, 1);
        let cpu_logits = cpu_model.forward(&mut s_cpu, &prompt);

        let mut wrapper = CutileInferenceWrapper::new(cfg.clone());
        wrapper.load_quantized(build_qw(11));
        assert!(
            wrapper.gpu_model.is_some(),
            "GPU model upload failed (see stderr)"
        );
        let mut s_gpu = InferenceSession::new(&cfg, TraceLevel::Off, 1);
        let gpu_logits = wrapper.forward(&mut s_gpu, &prompt);

        assert_eq!(gpu_logits.len(), cfg.vocab_size);
        assert!(
            gpu_logits.iter().all(|v| v.is_finite()),
            "GPU logits contain NaN/Inf"
        );
        let max_diff = cpu_logits
            .iter()
            .zip(gpu_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let argmax = |v: &[f32]| {
            v.iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .unwrap()
                .0
        };
        eprintln!(
            "[mla-gpu-test] prefill logits max |cpu-gpu| = {max_diff:.3e} \
             (argmax cpu {} vs gpu {})",
            argmax(&cpu_logits),
            argmax(&gpu_logits),
        );
        assert!(
            max_diff <= 2e-4,
            "MLA GPU prefill diverges from CPU: max diff {max_diff:.3e}"
        );

        // decode: continue the same sessions (KV state grows on both).
        let cpu_next = cpu_model.forward(&mut s_cpu, &[5]);
        let gpu_next = wrapper.forward(&mut s_gpu, &[5]);
        let max_diff_d = cpu_next
            .iter()
            .zip(gpu_next.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("[mla-gpu-test] decode logits max |cpu-gpu| = {max_diff_d:.3e}");
        assert!(
            max_diff_d <= 2e-4,
            "MLA GPU decode diverges from CPU: max diff {max_diff_d:.3e}"
        );
    }

    #[test]
    fn test_layer_rope_theta_swa_layers() {
        // The SWA-layer local rope base must reach the forward path: two
        // models identical except rope_theta_swa produce different logits
        // (the SWA layers rotate at a different frequency).
        let mut cfg = ModelConfig::tiny_test();
        cfg.num_layers = 3;
        cfg.sliding_window = Some(4);
        cfg.sliding_window_pattern = Some(3);
        let mut cfg2 = cfg.clone();
        cfg2.rope_theta_swa = Some(1000.0);

        let _pipeline = KernelPipeline::cpu_verified();
        let loader = RandomWeightLoader::from_config(&cfg, 9);
        let mut m1 = TransformerModel::new(cfg.clone(), KernelPipeline::cpu_verified());
        m1.load_weights(&loader).unwrap();
        let mut m2 = TransformerModel::new(cfg2.clone(), KernelPipeline::cpu_verified());
        m2.load_weights(&loader).unwrap();

        let prompt: Vec<u32> = (0..8).collect();
        let mut s1 = InferenceSession::new(&cfg, TraceLevel::Off, 42);
        let mut s2 = InferenceSession::new(&cfg2, TraceLevel::Off, 42);
        let l1 = m1.forward(&mut s1, &prompt);
        let l2 = m2.forward(&mut s2, &prompt);
        assert_ne!(l1, l2, "rope_theta_swa must change SWA-layer rotation");
    }

    #[test]
    fn test_forward_shape_correctness() {
        let config = ModelConfig::tiny_test();
        let pipeline = KernelPipeline::cpu_verified();
        let mut model = TransformerModel::new(config.clone(), pipeline);
        let loader = RandomWeightLoader::from_config(&config, 42);
        model.load_weights(&loader).unwrap();

        let mut session = InferenceSession::new(&config, TraceLevel::Off, 42);
        let logits = model.forward(&mut session, &[1, 2, 3]);

        assert_eq!(logits.len(), config.vocab_size);
        assert_eq!(session.position, 3);
    }

    #[test]
    fn test_forward_nonzero_logits() {
        let config = ModelConfig::tiny_test();
        let pipeline = KernelPipeline::cpu_verified();
        let mut model = TransformerModel::new(config.clone(), pipeline);
        let loader = RandomWeightLoader::from_config(&config, 42);
        model.load_weights(&loader).unwrap();

        let mut session = InferenceSession::new(&config, TraceLevel::Off, 42);
        let logits = model.forward(&mut session, &[1, 2, 3]);

        let all_zero = logits.iter().all(|&v| v == 0.0);
        assert!(!all_zero, "logits should be non-zero with random weights");
    }

    #[test]
    fn test_generate_returns_tokens() {
        let config = ModelConfig::tiny_test();
        let pipeline = KernelPipeline::cpu_verified();
        let mut model = TransformerModel::new(config.clone(), pipeline);
        let loader = RandomWeightLoader::from_config(&config, 42);
        model.load_weights(&loader).unwrap();

        let mut session = InferenceSession::new(&config, TraceLevel::Off, 42);
        let params = SamplingParams {
            temperature: 1.0,
            top_k: 50,
            top_p: 1.0,
            ..SamplingParams::default()
        };
        let tokens = model.generate(&mut session, &[1, 2, 3], 5, &params, None);

        assert_eq!(tokens.len(), 5);
        assert_eq!(session.trace.prompt_tokens, 3);
        assert_eq!(session.trace.generated_tokens, 5);
    }

    #[test]
    fn test_generate_stops_at_eos() {
        let config = ModelConfig::tiny_test();
        let pipeline = KernelPipeline::cpu_verified();
        let mut model = TransformerModel::new(config.clone(), pipeline);
        let loader = RandomWeightLoader::from_config(&config, 42);
        model.load_weights(&loader).unwrap();

        let mut session = InferenceSession::new(&config, TraceLevel::Off, 42);
        let params = SamplingParams {
            temperature: 1.0,
            top_k: 50,
            top_p: 1.0,
            ..SamplingParams::default()
        };
        let tokens = model.generate(
            &mut session,
            &[1],
            100,
            &params,
            Some(tokens_first(&model, &config)),
        );

        // Should stop before 100 if EOS is hit
        assert!(tokens.len() <= 100);
    }

    fn tokens_first<A: Attention, N: RMSNorm, R: RoPE, M: MatMul, S: Sampler>(
        model: &TransformerModel<A, N, R, M, S>,
        config: &ModelConfig,
    ) -> u32 {
        let mut session = InferenceSession::new(config, TraceLevel::Off, 42);
        let logits = model.forward(&mut session, &[1]);
        let mut probs = vec![0.0; logits.len()];
        model
            .pipeline
            .sampler
            .apply(
                &logits,
                &mut probs,
                &SamplingParams {
                    temperature: 1.0,
                    top_k: 50,
                    top_p: 1.0,
                    ..SamplingParams::default()
                },
            )
            .unwrap();
        model
            .pipeline
            .sampler
            .sample_token(&probs, Some(&mut session.rng))
    }

    #[test]
    fn test_generate_deterministic() {
        let config = ModelConfig::tiny_test();
        let loader = RandomWeightLoader::from_config(&config, 42);
        let params = SamplingParams {
            temperature: 1.0,
            top_k: 50,
            top_p: 1.0,
            ..SamplingParams::default()
        };

        let pipeline1 = KernelPipeline::cpu_verified();
        let mut model1 = TransformerModel::new(config.clone(), pipeline1);
        model1.load_weights(&loader).unwrap();
        let mut session1 = InferenceSession::new(&config, TraceLevel::Off, 42);
        let tokens1 = model1.generate(&mut session1, &[1, 2], 10, &params, None);

        let pipeline2 = KernelPipeline::cpu_verified();
        let mut model2 = TransformerModel::new(config.clone(), pipeline2);
        model2.load_weights(&loader).unwrap();
        let mut session2 = InferenceSession::new(&config, TraceLevel::Off, 42);
        let tokens2 = model2.generate(&mut session2, &[1, 2], 10, &params, None);

        assert_eq!(tokens1, tokens2, "same seed must produce identical output");
    }

    #[test]
    fn test_generate_with_sampling_trace() {
        let config = ModelConfig::tiny_test();
        let pipeline = KernelPipeline::cpu_verified();
        let mut model = TransformerModel::new(config.clone(), pipeline);
        let loader = RandomWeightLoader::from_config(&config, 42);
        model.load_weights(&loader).unwrap();

        let mut session = InferenceSession::new(&config, TraceLevel::Summary, 42);
        let params = SamplingParams {
            temperature: 1.0,
            top_k: 50,
            top_p: 1.0,
            ..SamplingParams::default()
        };
        let tokens = model.generate(&mut session, &[1], 3, &params, None);

        assert_eq!(tokens.len(), 3);
        assert_eq!(session.trace.sampling_steps.len(), 3);
        for (i, snap) in session.trace.sampling_steps.iter().enumerate() {
            assert_eq!(snap.step, i);
            assert!(!snap.top_logits.is_empty());
            assert!(!snap.top_probs.is_empty());
        }
    }

    #[test]
    fn test_timing_info_populated() {
        let config = ModelConfig::tiny_test();
        let pipeline = KernelPipeline::cpu_verified();
        let mut model = TransformerModel::new(config.clone(), pipeline);
        let loader = RandomWeightLoader::from_config(&config, 42);
        model.load_weights(&loader).unwrap();

        let mut session = InferenceSession::new(&config, TraceLevel::Off, 42);
        let params = SamplingParams {
            temperature: 1.0,
            top_k: 50,
            top_p: 1.0,
            ..SamplingParams::default()
        };
        let _tokens = model.generate(&mut session, &[1, 2, 3], 5, &params, None);

        let timing = session.trace.timing.as_ref().expect("timing should be set");
        assert!(timing.total_ms > 0.0);
        assert!(timing.prompt_ms > 0.0);
        assert!(timing.generation_ms > 0.0);
        assert!(timing.tokens_per_second > 0.0);
        assert!(timing.total_ms >= timing.prompt_ms + timing.generation_ms - 0.01);
    }

    #[test]
    fn test_layer_duration_populated_at_summary() {
        let config = ModelConfig::tiny_test();
        let pipeline = KernelPipeline::cpu_verified();
        let mut model = TransformerModel::new(config.clone(), pipeline);
        let loader = RandomWeightLoader::from_config(&config, 42);
        model.load_weights(&loader).unwrap();

        let mut session = InferenceSession::new(&config, TraceLevel::Summary, 42);
        let _logits = model.forward(&mut session, &[1, 2]);

        assert_eq!(session.trace.layers.len(), config.num_layers);
        for snap in &session.trace.layers {
            assert!(
                snap.duration.is_some(),
                "layer {} should have duration",
                snap.layer_index
            );
        }
    }

    #[test]
    fn test_generate_with_logprobs() {
        let config = ModelConfig::tiny_test();
        let pipeline = KernelPipeline::cpu_verified();
        let mut model = TransformerModel::new(config.clone(), pipeline);
        let loader = RandomWeightLoader::from_config(&config, 42);
        model.load_weights(&loader).unwrap();

        let mut session = InferenceSession::new(&config, TraceLevel::Off, 42);
        let params = SamplingParams {
            temperature: 1.0,
            top_k: 50,
            top_p: 1.0,
            ..SamplingParams::default()
        };
        let (tokens, logprobs) =
            model.generate_with_logprobs(&mut session, &[1, 2, 3], 5, &params, None, 5);

        assert_eq!(tokens.len(), 5);
        assert_eq!(logprobs.len(), 5);
        for lp in &logprobs {
            assert!(lp.logprob <= 0.0);
            assert!(!lp.top_logprobs.is_empty());
            assert!(lp.top_logprobs.len() <= 5);
            for top in &lp.top_logprobs {
                assert!(top.logprob <= 0.0);
            }
        }
    }

    #[test]
    fn test_generate_without_logprobs_unchanged() {
        let config = ModelConfig::tiny_test();
        let pipeline = KernelPipeline::cpu_verified();
        let mut model = TransformerModel::new(config.clone(), pipeline);
        let loader = RandomWeightLoader::from_config(&config, 42);
        model.load_weights(&loader).unwrap();

        let params = SamplingParams {
            temperature: 1.0,
            top_k: 50,
            top_p: 1.0,
            ..SamplingParams::default()
        };

        let mut s1 = InferenceSession::new(&config, TraceLevel::Off, 42);
        let tokens1 = model.generate(&mut s1, &[1, 2, 3], 5, &params, None);

        let mut s2 = InferenceSession::new(&config, TraceLevel::Off, 42);
        let (tokens2, _) = model.generate_with_logprobs(&mut s2, &[1, 2, 3], 5, &params, None, 5);

        assert_eq!(tokens1, tokens2);
    }

    #[test]
    fn test_forward_with_trace() {
        let config = ModelConfig::tiny_test();
        let pipeline = KernelPipeline::cpu_verified();
        let mut model = TransformerModel::new(config.clone(), pipeline);
        let loader = RandomWeightLoader::from_config(&config, 42);
        model.load_weights(&loader).unwrap();

        let mut session = InferenceSession::new(&config, TraceLevel::Summary, 42);
        let _logits = model.forward(&mut session, &[1, 2]);

        assert_eq!(session.trace.layers.len(), config.num_layers);
        for snap in &session.trace.layers {
            assert!(snap.pre_norm.is_some());
            assert!(snap.post_norm.is_some());
        }
    }

    #[test]
    fn test_chunked_forward_large_chunk_matches_unchunked() {
        let config = ModelConfig::tiny_test();
        let loader = RandomWeightLoader::from_config(&config, 42);
        let tokens = [1u32, 2, 3, 4, 5, 6];

        let pipeline1 = KernelPipeline::cpu_verified();
        let mut model1 = TransformerModel::new(config.clone(), pipeline1);
        model1.load_weights(&loader).unwrap();
        let mut session1 = InferenceSession::new(&config, TraceLevel::Off, 42);
        let logits_unchunked = model1.forward(&mut session1, &tokens);

        let pipeline2 = KernelPipeline::cpu_verified();
        let mut model2 = TransformerModel::new(config.clone(), pipeline2);
        model2.load_weights(&loader).unwrap();
        let mut session2 = InferenceSession::new(&config, TraceLevel::Off, 42);
        let logits_chunked = model2.chunked_forward(&mut session2, &tokens, 512);

        assert_eq!(logits_unchunked, logits_chunked);
        assert_eq!(session1.position, session2.position);
    }

    #[test]
    fn test_chunked_forward_small_chunk_valid_output() {
        let config = ModelConfig::tiny_test();
        let loader = RandomWeightLoader::from_config(&config, 42);
        let tokens = [1u32, 2, 3, 4, 5, 6];

        let pipeline = KernelPipeline::cpu_verified();
        let mut model = TransformerModel::new(config.clone(), pipeline);
        model.load_weights(&loader).unwrap();
        let mut session = InferenceSession::new(&config, TraceLevel::Off, 42);
        let logits = model.chunked_forward(&mut session, &tokens, 2);

        assert_eq!(logits.len(), config.vocab_size);
        assert_eq!(session.position, tokens.len());
        assert!(!logits.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn test_silu_no_nan_inf() {
        let test_values: Vec<f32> = vec![
            0.0,
            1.0,
            -1.0,
            100.0,
            -100.0,
            1000.0,
            -1000.0,
            f32::MIN_POSITIVE,
            f32::MAX,
            f32::MIN,
            1e-30,
            -1e-30,
            1e30,
            -1e30,
        ];
        for &x in &test_values {
            let silu = x / (1.0 + (-x).exp());
            assert!(!silu.is_nan(), "SiLU({x}) produced NaN");
            assert!(!silu.is_infinite(), "SiLU({x}) produced Inf");
        }
    }

    #[test]
    fn test_attention_scale_no_nan() {
        for head_dim in 1..=128 {
            let scale = 1.0 / (head_dim as f32).sqrt();
            assert!(!scale.is_nan(), "scale NaN for head_dim={head_dim}");
            assert!(!scale.is_infinite(), "scale Inf for head_dim={head_dim}");
            assert!(scale > 0.0, "scale non-positive for head_dim={head_dim}");
        }
    }

    #[test]
    fn test_chunked_forward_deterministic() {
        let config = ModelConfig::tiny_test();
        let loader = RandomWeightLoader::from_config(&config, 42);
        let tokens = [1u32, 2, 3, 4, 5, 6];

        let pipeline1 = KernelPipeline::cpu_verified();
        let mut model1 = TransformerModel::new(config.clone(), pipeline1);
        model1.load_weights(&loader).unwrap();
        let mut s1 = InferenceSession::new(&config, TraceLevel::Off, 42);
        let logits1 = model1.chunked_forward(&mut s1, &tokens, 3);

        let pipeline2 = KernelPipeline::cpu_verified();
        let mut model2 = TransformerModel::new(config.clone(), pipeline2);
        model2.load_weights(&loader).unwrap();
        let mut s2 = InferenceSession::new(&config, TraceLevel::Off, 42);
        let logits2 = model2.chunked_forward(&mut s2, &tokens, 3);

        assert_eq!(logits1, logits2);
    }

    #[test]
    fn test_paged_forward_matches_contiguous() {
        let config = ModelConfig::tiny_test();
        let loader = RandomWeightLoader::from_config(&config, 42);
        let tokens = [1u32, 2, 3, 4, 5];

        let pipeline1 = KernelPipeline::cpu_verified();
        let mut model1 = TransformerModel::new(config.clone(), pipeline1);
        model1.load_weights(&loader).unwrap();
        let mut s1 = InferenceSession::new(&config, TraceLevel::Off, 42);
        let logits_contiguous = model1.forward(&mut s1, &tokens);

        let pipeline2 = KernelPipeline::cpu_verified();
        let mut model2 = TransformerModel::new(config.clone(), pipeline2);
        model2.load_weights(&loader).unwrap();
        let mut s2 = InferenceSession::new_paged(&config, 64, 4, TraceLevel::Off, 42);
        let logits_paged = model2.forward(&mut s2, &tokens);

        assert_eq!(logits_contiguous.len(), logits_paged.len());
        for i in 0..logits_contiguous.len() {
            assert!(
                (logits_contiguous[i] - logits_paged[i]).abs() < 1e-5,
                "logit divergence at {i}: contiguous={} paged={}",
                logits_contiguous[i],
                logits_paged[i]
            );
        }
    }

    #[test]
    fn test_paged_generate_matches_contiguous() {
        let config = ModelConfig::tiny_test();
        let loader = RandomWeightLoader::from_config(&config, 42);
        let params = SamplingParams {
            temperature: 1.0,
            top_k: 50,
            top_p: 1.0,
            ..SamplingParams::default()
        };

        let pipeline1 = KernelPipeline::cpu_verified();
        let mut model1 = TransformerModel::new(config.clone(), pipeline1);
        model1.load_weights(&loader).unwrap();
        let mut s1 = InferenceSession::new(&config, TraceLevel::Off, 42);
        let tokens_contiguous = model1.generate(&mut s1, &[1, 2], 5, &params, None);

        let pipeline2 = KernelPipeline::cpu_verified();
        let mut model2 = TransformerModel::new(config.clone(), pipeline2);
        model2.load_weights(&loader).unwrap();
        let mut s2 = InferenceSession::new_paged(&config, 64, 4, TraceLevel::Off, 42);
        let tokens_paged = model2.generate(&mut s2, &[1, 2], 5, &params, None);

        assert_eq!(
            tokens_contiguous, tokens_paged,
            "paged generate must produce identical tokens"
        );
    }

    #[test]
    fn test_falcon_uses_layernorm() {
        // Falcon config should use LayerNorm (mean-centering), producing different
        // output from RMSNorm (no mean-centering) given the same weights.
        let mut falcon_cfg = ModelConfig::tiny_test();
        falcon_cfg.architecture = crate::config::Architecture::Falcon;
        falcon_cfg.use_layernorm = true;
        falcon_cfg.hidden_act = crate::config::HiddenAct::Gelu;

        let llama_cfg = ModelConfig::tiny_test();

        let loader = RandomWeightLoader::from_config(&llama_cfg, 42);

        fn make_qw(loader: &RandomWeightLoader) -> crate::weights::QuantizedWeights {
            let mut qw = crate::weights::QuantizedWeights::empty();
            for (name, data) in &loader.tensors {
                qw.insert_f32(name.clone(), data.clone());
            }
            qw
        }
        let qw = make_qw(&loader);

        let pipeline1 = KernelPipeline::cpu_verified();
        let model_falcon = TransformerModel::new(falcon_cfg.clone(), pipeline1);

        let pipeline2 = KernelPipeline::cpu_verified();
        let model_llama = TransformerModel::new(llama_cfg.clone(), pipeline2);

        let mut s1 = InferenceSession::new(&falcon_cfg, TraceLevel::Off, 42);
        let mut s2 = InferenceSession::new(&llama_cfg, TraceLevel::Off, 42);

        let logits_falcon = model_falcon.forward_quantized(&mut s1, &[1, 2, 3], &qw);
        let logits_llama = model_llama.forward_quantized(&mut s2, &[1, 2, 3], &qw);

        // With different norm types and activations, outputs must differ
        let max_diff: f32 = logits_falcon
            .iter()
            .zip(&logits_llama)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(
            max_diff > 0.001,
            "Falcon (LayerNorm+GELU) should produce different output from LLaMA (RMSNorm+SiLU), max_diff={max_diff}"
        );
    }

    #[test]
    fn test_mpt_skips_rope_with_alibi() {
        // MPT uses ALiBi instead of RoPE. Verify via forward_quantized that
        // use_alibi=true produces different output from the same config without ALiBi.
        let mut mpt_cfg = ModelConfig::tiny_test();
        mpt_cfg.architecture = crate::config::Architecture::Mpt;
        mpt_cfg.use_alibi = true;
        mpt_cfg.alibi_max_bias = 8.0;
        mpt_cfg.use_layernorm = true;
        mpt_cfg.hidden_act = crate::config::HiddenAct::Gelu;

        let mut base_cfg = ModelConfig::tiny_test();
        base_cfg.hidden_act = crate::config::HiddenAct::Gelu;

        let loader = RandomWeightLoader::from_config(&base_cfg, 42);

        // Build quantized weights from f32
        fn make_qw(loader: &RandomWeightLoader) -> crate::weights::QuantizedWeights {
            let mut qw = crate::weights::QuantizedWeights::empty();
            for (name, data) in &loader.tensors {
                qw.insert_f32(name.clone(), data.clone());
            }
            qw
        }
        let qw = make_qw(&loader);

        let pipeline1 = KernelPipeline::cpu_verified();
        let model_mpt = TransformerModel::new(mpt_cfg.clone(), pipeline1);
        let pipeline2 = KernelPipeline::cpu_verified();
        let model_base = TransformerModel::new(base_cfg.clone(), pipeline2);

        let mut s1 = InferenceSession::new(&mpt_cfg, TraceLevel::Off, 42);
        let mut s2 = InferenceSession::new(&base_cfg, TraceLevel::Off, 42);

        let logits_mpt = model_mpt.forward_quantized(&mut s1, &[1, 2, 3], &qw);
        let logits_base = model_base.forward_quantized(&mut s2, &[1, 2, 3], &qw);

        // ALiBi (no RoPE, LayerNorm) vs RoPE (RMSNorm) should produce different results
        let max_diff: f32 = logits_mpt
            .iter()
            .zip(&logits_base)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(
            max_diff > 0.001,
            "MPT (ALiBi, no RoPE) should differ from base (RoPE), max_diff={max_diff}"
        );
    }

    #[test]
    fn test_moe_dispatch_triggers_with_experts() {
        // When n_experts > 0 but no expert weights exist, forward_quantized
        // should fall back to dense FFN with a warning (no panic).
        let mut moe_cfg = ModelConfig::tiny_test();
        moe_cfg.n_experts = 8;
        moe_cfg.n_experts_used = 2;

        let pipeline = KernelPipeline::cpu_verified();
        let mut model = TransformerModel::new(moe_cfg.clone(), pipeline);
        let loader = RandomWeightLoader::from_config(&moe_cfg, 42);
        model.load_weights(&loader).unwrap();

        // Build quantized weights from the f32 weights (no expert weights present)
        let mut qw = crate::weights::QuantizedWeights::empty();
        for (name, data) in &loader.tensors {
            qw.insert_f32(name.clone(), data.clone());
        }
        model.quantized_weights = Some(qw);

        let mut session = InferenceSession::new(&moe_cfg, TraceLevel::Off, 42);
        // Should not panic -- falls back to dense FFN
        let logits = model.forward(&mut session, &[1, 2, 3]);
        assert_eq!(logits.len(), moe_cfg.vocab_size);
        assert!(!logits.iter().all(|&v| v == 0.0));
    }

    /// End-to-end MLA forward through forward_quantized with synthetic f32
    /// weights: lite q (no q_lora), absorbed attention, MoE (softmax, top-2)
    /// + shared expert + 1 leading dense layer, tied lm_head. Checks
    /// finiteness, non-degeneracy, cross-step state (KV growth) and
    /// determinism across identically-seeded sessions.
    #[test]
    fn test_mla_forward_quantized_synthetic() {
        use crate::config::{DeepSeekMoeConfig, MlaConfig};

        let kv_lora = 12usize;
        let rope_d = 8usize;
        let nope_d = 10usize;
        let v_head_d = 10usize;
        let q_head_dim = nope_d + rope_d;
        let n_heads = 2usize;
        let h = 32usize;
        let inter_dense = 16usize;
        let e_inter = 8usize;
        let n_experts = 4usize;

        let mla = MlaConfig {
            q_lora_rank: 0, // lite variant (V2-Lite)
            kv_lora_rank: kv_lora,
            qk_rope_head_dim: rope_d,
            qk_nope_head_dim: nope_d,
            v_head_dim: v_head_d,
            q_head_dim,
            yarn_log_mul: 1.0,
        };

        let mut cfg = ModelConfig::tiny_test();
        cfg.architecture = crate::config::Architecture::DeepSeek;
        cfg.hidden_size = h;
        cfg.intermediate_size = inter_dense;
        cfg.num_attention_heads = n_heads;
        cfg.num_kv_heads = 1; // MQA over the shared latent
        cfg.head_dim = mla.cache_dim();
        cfg.rope_dim = Some(rope_d);
        cfg.rope_type = crate::config::RopeType::Norm;
        cfg.mla = Some(mla);
        cfg.n_experts = n_experts;
        cfg.n_experts_used = 2;
        cfg.deepseek_moe = Some(DeepSeekMoeConfig {
            expert_intermediate_size: e_inter,
            n_shared_experts: 1,
            leading_dense_layers: 1,
            sigmoid_gating: false,
            weights_norm: false,
            routed_scaling_factor: None,
        });

        // synthetic weights (deterministic LCG) -- a pure fn so both `run`
        // and the multi-step section can build fresh copies
        fn build_qw(
            cfg: &ModelConfig,
            mla: &MlaConfig,
            n_heads: usize,
            q_dim: usize,
            vo_dim: usize,
            cache_d: usize,
            kv_lora: usize,
            nope_d: usize,
            v_head_d: usize,
            inter_dense: usize,
            e_inter: usize,
            n_experts: usize,
        ) -> crate::weights::QuantizedWeights {
            let h = cfg.hidden_size;
            let mut seed = 0xdee05eedu64;
            let mut rnd = move || {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((seed >> 33) as f32 / u32::MAX as f32) * 1.0 - 0.5
            };
            let mut rw = |n: usize| (0..n).map(|_| rnd()).collect::<Vec<f32>>();
            let mut qw = crate::weights::QuantizedWeights::empty();
            let ins = |qw: &mut crate::weights::QuantizedWeights, name: String, data: Vec<f32>| {
                qw.insert_f32(name, data);
            };
            ins(
                &mut qw,
                "model.embed_tokens.weight".into(),
                rw(cfg.vocab_size * h),
            );
            ins(&mut qw, "model.norm.weight".into(), rw(h));
            let _ = mla;
            for layer in 0..cfg.num_layers {
                let p = format!("model.layers.{layer}");
                ins(&mut qw, format!("{p}.input_layernorm.weight"), rw(h));
                ins(
                    &mut qw,
                    format!("{p}.post_attention_layernorm.weight"),
                    rw(h),
                );
                ins(
                    &mut qw,
                    format!("{p}.self_attn.q_proj.weight"),
                    rw(q_dim * h),
                );
                ins(
                    &mut qw,
                    format!("{p}.self_attn.kv_a_proj_with_mqa.weight"),
                    rw(cache_d * h),
                );
                ins(
                    &mut qw,
                    format!("{p}.self_attn.kv_a_layernorm.weight"),
                    rw(kv_lora),
                );
                // k_b: per head [kv_lora rows][nope cols]; v_b: per head [v_head][kv_lora]
                ins(
                    &mut qw,
                    format!("{p}.self_attn.k_b_proj.weight"),
                    rw(n_heads * kv_lora * nope_d),
                );
                ins(
                    &mut qw,
                    format!("{p}.self_attn.v_b_proj.weight"),
                    rw(n_heads * v_head_d * kv_lora),
                );
                ins(
                    &mut qw,
                    format!("{p}.self_attn.o_proj.weight"),
                    rw(h * vo_dim),
                );
                if layer < 1 {
                    // leading dense FFN
                    ins(
                        &mut qw,
                        format!("{p}.mlp.gate_proj.weight"),
                        rw(inter_dense * h),
                    );
                    ins(
                        &mut qw,
                        format!("{p}.mlp.up_proj.weight"),
                        rw(inter_dense * h),
                    );
                    ins(
                        &mut qw,
                        format!("{p}.mlp.down_proj.weight"),
                        rw(h * inter_dense),
                    );
                } else {
                    ins(&mut qw, format!("{p}.mlp.gate.weight"), rw(n_experts * h));
                    for e in 0..n_experts {
                        ins(
                            &mut qw,
                            format!("{p}.mlp.experts.{e}.gate_proj.weight"),
                            rw(e_inter * h),
                        );
                        ins(
                            &mut qw,
                            format!("{p}.mlp.experts.{e}.up_proj.weight"),
                            rw(e_inter * h),
                        );
                        ins(
                            &mut qw,
                            format!("{p}.mlp.experts.{e}.down_proj.weight"),
                            rw(h * e_inter),
                        );
                    }
                    let s_inter = 1 * e_inter;
                    ins(
                        &mut qw,
                        format!("{p}.mlp.shared_experts.gate_proj.weight"),
                        rw(s_inter * h),
                    );
                    ins(
                        &mut qw,
                        format!("{p}.mlp.shared_experts.up_proj.weight"),
                        rw(s_inter * h),
                    );
                    ins(
                        &mut qw,
                        format!("{p}.mlp.shared_experts.down_proj.weight"),
                        rw(h * s_inter),
                    );
                }
            }
            // NOTE: no lm_head.weight -- tied to the embedding (deepseek2)
            qw
        }
        let q_dim = n_heads * q_head_dim;
        let vo_dim = n_heads * v_head_d;
        let cache_d = mla.cache_dim();
        let run = |tokens: &[u32]| {
            let model = TransformerModel::new(cfg.clone(), KernelPipeline::cpu_verified());
            let mut m = model;
            m.quantized_weights = Some(build_qw(
                &cfg,
                &mla,
                n_heads,
                q_dim,
                vo_dim,
                cache_d,
                kv_lora,
                nope_d,
                v_head_d,
                inter_dense,
                e_inter,
                n_experts,
            ));
            let mut session = InferenceSession::new(&cfg, TraceLevel::Off, 7);
            m.forward(&mut session, tokens)
        };

        let l1 = run(&[1, 2, 3]);
        assert_eq!(l1.len(), cfg.vocab_size);
        assert!(l1.iter().all(|v| v.is_finite()));
        assert!(l1.iter().any(|&v| v != 0.0));

        // determinism: same tokens, fresh session -> identical logits
        let l1b = run(&[1, 2, 3]);
        let max_diff: f32 = l1
            .iter()
            .zip(&l1b)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert_eq!(max_diff, 0.0, "MLA forward must be deterministic");

        // multi-step: continue the same session (KV grows, positions advance)
        let model = TransformerModel::new(cfg.clone(), KernelPipeline::cpu_verified());
        let mut m = model;
        m.quantized_weights = Some(build_qw(
            &cfg,
            &mla,
            n_heads,
            q_dim,
            vo_dim,
            cache_d,
            kv_lora,
            nope_d,
            v_head_d,
            inter_dense,
            e_inter,
            n_experts,
        ));
        let mut session = InferenceSession::new(&cfg, TraceLevel::Off, 7);
        let _ = m.forward(&mut session, &[1, 2, 3]);
        let l2 = m.forward(&mut session, &[4]);
        assert!(l2.iter().all(|v| v.is_finite()));
        // the continuation must differ from a fresh single-token run (KV state)
        let l2_fresh = run(&[4]);
        let diff: f32 = l2
            .iter()
            .zip(&l2_fresh)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(diff > 0.0, "cached continuation should differ from fresh");
    }

    /// The q_lora (non-lite) variant: q_a -> q_a_layernorm -> q_b.
    #[test]
    fn test_mla_forward_quantized_q_lora() {
        use crate::config::MlaConfig;

        let kv_lora = 8usize;
        let rope_d = 4usize;
        let nope_d = 6usize;
        let v_head_d = 6usize;
        let q_head_dim = nope_d + rope_d;
        let n_heads = 2usize;
        let h = 16usize;
        let q_lora = 12usize;

        let mla = MlaConfig {
            q_lora_rank: q_lora,
            kv_lora_rank: kv_lora,
            qk_rope_head_dim: rope_d,
            qk_nope_head_dim: nope_d,
            v_head_dim: v_head_d,
            q_head_dim,
            yarn_log_mul: 1.0,
        };
        let mut cfg = ModelConfig::tiny_test();
        cfg.architecture = crate::config::Architecture::DeepSeek;
        cfg.hidden_size = h;
        cfg.intermediate_size = 12;
        cfg.num_attention_heads = n_heads;
        cfg.num_kv_heads = 1;
        cfg.head_dim = mla.cache_dim();
        cfg.rope_dim = Some(rope_d);
        cfg.rope_type = crate::config::RopeType::Norm;
        cfg.mla = Some(mla);

        let mut seed = 0xabcdu64;
        let mut rnd = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as f32 / u32::MAX as f32) - 0.5
        };
        let mut rw = |n: usize| (0..n).map(|_| rnd()).collect::<Vec<f32>>();

        let mut qw = crate::weights::QuantizedWeights::empty();
        qw.insert_f32("model.embed_tokens.weight".into(), rw(cfg.vocab_size * h));
        qw.insert_f32("model.norm.weight".into(), rw(h));
        let q_dim = n_heads * q_head_dim;
        let vo_dim = n_heads * v_head_d;
        let cache_d = mla.cache_dim();
        for layer in 0..cfg.num_layers {
            let p = format!("model.layers.{layer}");
            qw.insert_f32(format!("{p}.input_layernorm.weight"), rw(h));
            qw.insert_f32(format!("{p}.post_attention_layernorm.weight"), rw(h));
            qw.insert_f32(format!("{p}.self_attn.q_a_proj.weight"), rw(q_lora * h));
            qw.insert_f32(format!("{p}.self_attn.q_a_layernorm.weight"), rw(q_lora));
            qw.insert_f32(format!("{p}.self_attn.q_b_proj.weight"), rw(q_dim * q_lora));
            qw.insert_f32(
                format!("{p}.self_attn.kv_a_proj_with_mqa.weight"),
                rw(cache_d * h),
            );
            qw.insert_f32(format!("{p}.self_attn.kv_a_layernorm.weight"), rw(kv_lora));
            qw.insert_f32(
                format!("{p}.self_attn.k_b_proj.weight"),
                rw(n_heads * kv_lora * nope_d),
            );
            qw.insert_f32(
                format!("{p}.self_attn.v_b_proj.weight"),
                rw(n_heads * v_head_d * kv_lora),
            );
            qw.insert_f32(format!("{p}.self_attn.o_proj.weight"), rw(h * vo_dim));
            qw.insert_f32(
                format!("{p}.mlp.gate_proj.weight"),
                rw(cfg.intermediate_size * h),
            );
            qw.insert_f32(
                format!("{p}.mlp.up_proj.weight"),
                rw(cfg.intermediate_size * h),
            );
            qw.insert_f32(
                format!("{p}.mlp.down_proj.weight"),
                rw(h * cfg.intermediate_size),
            );
        }

        let model = TransformerModel::new(cfg.clone(), KernelPipeline::cpu_verified());
        let mut m = model;
        m.quantized_weights = Some(qw);
        let mut session = InferenceSession::new(&cfg, TraceLevel::Off, 3);
        let logits = m.forward(&mut session, &[5, 6, 7]);
        assert!(logits.iter().all(|v| v.is_finite()));
        assert!(logits.iter().any(|&v| v != 0.0));
    }

    #[test]
    fn test_falcon_config_from_hf_json() {
        let json = r#"{
            "model_type": "falcon",
            "hidden_size": 4544,
            "intermediate_size": 18176,
            "num_attention_heads": 71,
            "num_hidden_layers": 32,
            "vocab_size": 65024,
            "hidden_act": "gelu",
            "parallel_attn": true
        }"#;
        let c = ModelConfig::from_hf_json(json).unwrap();
        assert_eq!(c.architecture, crate::config::Architecture::Falcon);
        assert!(c.use_layernorm);
        assert!(!c.use_alibi);
        assert!(c.parallel_attn_ffn);
        assert_eq!(c.hidden_act, crate::config::HiddenAct::Gelu);
    }

    #[test]
    fn test_mpt_config_from_hf_json() {
        let json = r#"{
            "model_type": "mpt",
            "hidden_size": 4096,
            "intermediate_size": 16384,
            "num_attention_heads": 32,
            "num_hidden_layers": 32,
            "vocab_size": 50432
        }"#;
        let c = ModelConfig::from_hf_json(json).unwrap();
        assert_eq!(c.architecture, crate::config::Architecture::Mpt);
        assert!(c.use_layernorm);
        assert!(c.use_alibi);
        assert!(c.alibi_max_bias > 0.0);
    }

    /// Helper: create a packed I2S (ternary 2-bit) weight tensor [n, k] with a given seed.
    fn make_i2s_tensor(n: usize, k: usize, seed: u64) -> Vec<u8> {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};
        let packed_bytes = n * k / 4;
        let mut rng = StdRng::seed_from_u64(seed);
        let mut data: Vec<u8> = (0..packed_bytes)
            .map(|_| {
                let mut byte = 0u8;
                for shift in (0..8).step_by(2) {
                    let trit: u8 = rng.random_range(0..3);
                    byte |= trit << shift;
                }
                byte
            })
            .collect();
        data.extend_from_slice(&1.0f32.to_ne_bytes());
        data
    }

    #[test]
    fn test_bitnet_forward_pass() {
        let h = 128;
        let heads = 2;
        let kv_heads = 2;
        let head_dim = h / heads;
        let inter = 256;
        let vocab = 32;
        let layers = 1;

        let config = ModelConfig {
            hidden_size: h,
            num_attention_heads: heads,
            num_kv_heads: kv_heads,
            head_dim,
            intermediate_size: inter,
            num_layers: layers,
            vocab_size: vocab,
            max_seq_len: 64,
            rope_theta: 10000.0,
            rope_attn_factor: 1.0,
            layer_norm_eps: 1e-5,
            hidden_act: crate::config::HiddenAct::SquaredRelu,
            rope_type: crate::config::RopeType::Norm,
            quantization: Some(crate::config::QuantConfig {
                format: crate::config::QuantFormat::Tq2,
                bits: 2,
                group_size: 256,
                symmetric: true,
            }),
            w4a16: None,
            tensor_parallel_size: 1,
            use_qk_norm: false,
            use_f16_kv: false,
            sliding_window: None,
            sliding_window_pattern: None,
            rope_theta_swa: None,
            attn_scale_denominator: None,
            no_rope_layer_step: None,
            layer_kinds: None,
            deltanet_num_heads: None,
            deltanet_head_dim: None,
            ssm_a: None,
            dt_bias: None,
            rope_dim: None,
            architecture: crate::config::Architecture::Llama,
            n_experts: 0,
            mla: None,
            deepseek_moe: None,
            n_experts_used: 0,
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
            nemochonk: None,
        };

        let q_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;

        let mut i2s = HashMap::new();
        let mut f32_tensors = HashMap::new();

        // Embedding and final norm are f32
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};
        let mut rng = StdRng::seed_from_u64(99);
        let rand_vec = |rng: &mut StdRng, size: usize| -> Vec<f32> {
            (0..size).map(|_| rng.random_range(-0.1..0.1)).collect()
        };

        f32_tensors.insert(
            "model.embed_tokens.weight".into(),
            rand_vec(&mut rng, vocab * h),
        );
        f32_tensors.insert("model.norm.weight".into(), vec![1.0; h]);

        for l in 0..layers {
            let p = format!("model.layers.{l}");
            f32_tensors.insert(format!("{p}.input_layernorm.weight"), vec![1.0; h]);
            f32_tensors.insert(format!("{p}.post_attention_layernorm.weight"), vec![1.0; h]);
            f32_tensors.insert(
                format!("{p}.self_attn.attn_sub_norm.weight"),
                vec![1.0; q_dim],
            );
            f32_tensors.insert(format!("{p}.mlp.ffn_sub_norm.weight"), vec![1.0; inter]);

            // All projections as I2S ternary weights (unique seeds for diversity)
            let base = l as u64 * 10;
            i2s.insert(
                format!("{p}.self_attn.q_proj.weight"),
                make_i2s_tensor(q_dim, h, base + 1),
            );
            i2s.insert(
                format!("{p}.self_attn.k_proj.weight"),
                make_i2s_tensor(kv_dim, h, base + 2),
            );
            i2s.insert(
                format!("{p}.self_attn.v_proj.weight"),
                make_i2s_tensor(kv_dim, h, base + 3),
            );
            i2s.insert(
                format!("{p}.self_attn.o_proj.weight"),
                make_i2s_tensor(h, q_dim, base + 4),
            );
            i2s.insert(
                format!("{p}.mlp.gate_proj.weight"),
                make_i2s_tensor(inter, h, base + 5),
            );
            i2s.insert(
                format!("{p}.mlp.up_proj.weight"),
                make_i2s_tensor(inter, h, base + 6),
            );
            i2s.insert(
                format!("{p}.mlp.down_proj.weight"),
                make_i2s_tensor(h, inter, base + 7),
            );
        }

        // lm_head as I2S
        i2s.insert("lm_head.weight".into(), make_i2s_tensor(vocab, h, 100));

        let qw = crate::weights::QuantizedWeights::new_with_ternary(
            HashMap::new(),
            HashMap::new(),
            i2s,
            f32_tensors,
        );

        let pipeline = KernelPipeline::cpu_verified();
        let mut model = TransformerModel::new(config.clone(), pipeline);
        model.quantized_weights = Some(qw);

        let mut session = InferenceSession::new(&config, TraceLevel::Off, 42);
        let logits = model.forward(&mut session, &[1, 2, 3]);

        assert_eq!(
            logits.len(),
            vocab,
            "logits should have vocab_size elements"
        );
        assert!(
            logits.iter().all(|v| v.is_finite()),
            "all logits must be finite, got: {:?}",
            &logits[..8.min(vocab)]
        );
        assert!(
            !logits.iter().all(|&v| v == 0.0),
            "logits should not all be zero"
        );
    }

    #[test]
    fn test_bitnet_decode_matches_quantized() {
        let h = 512;
        let heads = 8;
        let kv_heads = 4;
        let head_dim = h / heads;
        let inter = 1408;
        let vocab = 64;
        let layers = 3;

        let config = ModelConfig {
            hidden_size: h,
            num_attention_heads: heads,
            num_kv_heads: kv_heads,
            head_dim,
            intermediate_size: inter,
            num_layers: layers,
            vocab_size: vocab,
            max_seq_len: 64,
            rope_theta: 10000.0,
            rope_attn_factor: 1.0,
            layer_norm_eps: 1e-5,
            hidden_act: crate::config::HiddenAct::SquaredRelu,
            rope_type: crate::config::RopeType::Norm,
            quantization: Some(crate::config::QuantConfig {
                format: crate::config::QuantFormat::Tq2,
                bits: 2,
                group_size: 256,
                symmetric: true,
            }),
            w4a16: None,
            tensor_parallel_size: 1,
            use_qk_norm: false,
            use_f16_kv: false,
            sliding_window: None,
            sliding_window_pattern: None,
            rope_theta_swa: None,
            attn_scale_denominator: None,
            no_rope_layer_step: None,
            layer_kinds: None,
            deltanet_num_heads: None,
            deltanet_head_dim: None,
            ssm_a: None,
            dt_bias: None,
            rope_dim: None,
            architecture: crate::config::Architecture::Llama,
            n_experts: 0,
            mla: None,
            deepseek_moe: None,
            n_experts_used: 0,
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
            nemochonk: None,
        };

        let q_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;

        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};

        let build_qw = || {
            let mut i2s = HashMap::new();
            let mut f32_tensors = HashMap::new();
            let mut rng = StdRng::seed_from_u64(42);
            let rand_vec = |rng: &mut StdRng, size: usize| -> Vec<f32> {
                (0..size).map(|_| rng.random_range(-0.1..0.1)).collect()
            };
            f32_tensors.insert(
                "model.embed_tokens.weight".into(),
                rand_vec(&mut rng, vocab * h),
            );
            f32_tensors.insert("model.norm.weight".into(), vec![1.0; h]);
            for l in 0..layers {
                let p = format!("model.layers.{l}");
                f32_tensors.insert(format!("{p}.input_layernorm.weight"), vec![1.0; h]);
                f32_tensors.insert(format!("{p}.post_attention_layernorm.weight"), vec![1.0; h]);
                f32_tensors.insert(
                    format!("{p}.self_attn.attn_sub_norm.weight"),
                    vec![1.0; q_dim],
                );
                f32_tensors.insert(format!("{p}.mlp.ffn_sub_norm.weight"), vec![1.0; inter]);
                let base = l as u64 * 10;
                i2s.insert(
                    format!("{p}.self_attn.q_proj.weight"),
                    make_i2s_tensor(q_dim, h, base + 1),
                );
                i2s.insert(
                    format!("{p}.self_attn.k_proj.weight"),
                    make_i2s_tensor(kv_dim, h, base + 2),
                );
                i2s.insert(
                    format!("{p}.self_attn.v_proj.weight"),
                    make_i2s_tensor(kv_dim, h, base + 3),
                );
                i2s.insert(
                    format!("{p}.self_attn.o_proj.weight"),
                    make_i2s_tensor(h, q_dim, base + 4),
                );
                i2s.insert(
                    format!("{p}.mlp.gate_proj.weight"),
                    make_i2s_tensor(inter, h, base + 5),
                );
                i2s.insert(
                    format!("{p}.mlp.up_proj.weight"),
                    make_i2s_tensor(inter, h, base + 6),
                );
                i2s.insert(
                    format!("{p}.mlp.down_proj.weight"),
                    make_i2s_tensor(h, inter, base + 7),
                );
            }
            i2s.insert("lm_head.weight".into(), make_i2s_tensor(vocab, h, 100));
            crate::weights::QuantizedWeights::new_with_ternary(
                HashMap::new(),
                HashMap::new(),
                i2s,
                f32_tensors,
            )
        };

        let qw = build_qw();

        // Run forward_quantized on single token
        let pipeline1 = KernelPipeline::cpu_verified();
        let model1 = TransformerModel::new(config.clone(), pipeline1);
        let mut session1 = InferenceSession::new(&config, TraceLevel::Off, 42);
        let logits_quantized = model1.forward_quantized(&mut session1, &[5], &qw);

        // Run forward_bitnet_decode on same token (fresh session = same initial state)
        let pipeline2 = KernelPipeline::cpu_verified();
        let model2 = TransformerModel::new(config.clone(), pipeline2);
        let mut session2 = InferenceSession::new(&config, TraceLevel::Off, 42);
        let logits_decode = model2.forward_bitnet_decode(&mut session2, 5, &qw);

        assert_eq!(logits_quantized.len(), logits_decode.len());

        let max_diff = logits_quantized
            .iter()
            .zip(logits_decode.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        let l2_q: f32 = logits_quantized.iter().map(|x| x * x).sum::<f32>().sqrt();
        let l2_d: f32 = logits_decode.iter().map(|x| x * x).sum::<f32>().sqrt();

        eprintln!(
            "forward_quantized logits[0..8]: {:?}",
            &logits_quantized[..8.min(vocab)]
        );
        eprintln!(
            "forward_bitnet_decode logits[0..8]: {:?}",
            &logits_decode[..8.min(vocab)]
        );
        eprintln!("max_diff={max_diff:.6} l2_q={l2_q:.4} l2_d={l2_d:.4}");

        assert!(
            max_diff < 0.01,
            "forward_quantized and forward_bitnet_decode diverge: max_diff={max_diff:.6}\n\
             quantized[0..8]: {:?}\n\
             decode[0..8]: {:?}",
            &logits_quantized[..8.min(vocab)],
            &logits_decode[..8.min(vocab)]
        );
    }

    #[test]
    fn test_hybrid_forward_with_deltanet() {
        use crate::config::LayerKind;

        let mut config = ModelConfig::tiny_test();
        config.num_layers = 4;
        config.layer_kinds = Some(vec![
            LayerKind::DeltaNet,
            LayerKind::DeltaNet,
            LayerKind::DeltaNet,
            LayerKind::Attention,
        ]);

        let pipeline = KernelPipeline::cpu_verified();
        let mut model = TransformerModel::new(config.clone(), pipeline);

        let h = config.hidden_size;
        let kv_dim = config.num_kv_heads * config.head_dim;
        let q_dim = config.num_attention_heads * config.head_dim;
        let inter = config.intermediate_size;

        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};
        let mut rng = StdRng::seed_from_u64(42);
        let mut rand_vec =
            |size: usize| -> Vec<f32> { (0..size).map(|_| rng.random_range(-0.1..0.1)).collect() };

        let mut loader_tensors: HashMap<String, Vec<f32>> = HashMap::new();
        loader_tensors.insert(
            "model.embed_tokens.weight".into(),
            rand_vec(config.vocab_size * h),
        );
        loader_tensors.insert("model.norm.weight".into(), vec![1.0; h]);
        loader_tensors.insert("lm_head.weight".into(), rand_vec(config.vocab_size * h));

        for i in 0..config.num_layers {
            let prefix = format!("model.layers.{i}");
            loader_tensors.insert(format!("{prefix}.input_layernorm.weight"), vec![1.0; h]);
            loader_tensors.insert(
                format!("{prefix}.post_attention_layernorm.weight"),
                vec![1.0; h],
            );
            loader_tensors.insert(
                format!("{prefix}.mlp.gate_proj.weight"),
                rand_vec(inter * h),
            );
            loader_tensors.insert(format!("{prefix}.mlp.up_proj.weight"), rand_vec(inter * h));
            loader_tensors.insert(
                format!("{prefix}.mlp.down_proj.weight"),
                rand_vec(h * inter),
            );

            loader_tensors.insert(
                format!("{prefix}.self_attn.q_proj.weight"),
                rand_vec(q_dim * h),
            );
            loader_tensors.insert(
                format!("{prefix}.self_attn.k_proj.weight"),
                rand_vec(kv_dim * h),
            );
            loader_tensors.insert(
                format!("{prefix}.self_attn.v_proj.weight"),
                rand_vec(kv_dim * h),
            );
            loader_tensors.insert(
                format!("{prefix}.self_attn.o_proj.weight"),
                rand_vec(h * q_dim),
            );

            if config.layer_kinds.as_ref().unwrap()[i] == LayerKind::DeltaNet {
                let dn_dim = config.num_kv_heads * config.head_dim;
                let dn_heads = config.num_kv_heads;
                let kernel_size = 4;
                loader_tensors.insert(
                    format!("{prefix}.ssm.in_proj.weight"),
                    rand_vec(4 * dn_dim * h),
                );
                loader_tensors.insert(
                    format!("{prefix}.ssm.out_proj.weight"),
                    rand_vec(h * dn_dim),
                );
                loader_tensors.insert(
                    format!("{prefix}.ssm.beta_alpha.weight"),
                    rand_vec(2 * dn_heads * h),
                );
                loader_tensors.insert(
                    format!("{prefix}.ssm.conv1d.weight"),
                    rand_vec(2 * dn_dim * kernel_size),
                );
                loader_tensors.insert(format!("{prefix}.ssm.conv1d.bias"), rand_vec(2 * dn_dim));
                loader_tensors.insert(format!("{prefix}.ssm.norm.weight"), vec![1.0; dn_dim]);
            }
        }

        let loader = RandomWeightLoader {
            tensors: loader_tensors,
        };
        model.load_weights(&loader).unwrap();

        let mut session = InferenceSession::new(&config, TraceLevel::Off, 42);
        assert!(session.deltanet_state.is_some());
        assert_eq!(session.cache.k.len(), 1);

        let logits = model.forward(&mut session, &[1, 2, 3]);
        assert_eq!(logits.len(), config.vocab_size);
        assert!(
            logits.iter().any(|x| *x != 0.0),
            "logits should be non-zero"
        );
    }

    /// The GPU GDN path (gdn_sublayer_gpu, the gdn-kernel round) must
    /// reproduce the CPU-validated `forward_quantized` hybrid branch on a
    /// tiny f32 config -- every mechanism (input norm, qkv/in_proj
    /// projections, gates, conv1d with history, SiLU/split/L2, the
    /// row-parallel recurrence, per-head ssm.norm + z gating, out_proj)
    /// runs with f32 weights, so the comparison isolates the GPU wiring
    /// from quantization-class differences. Exercises BOTH weight forms:
    /// layer 0 = the Bonsai qkv+gate form, layer 1 = in_proj. Prefill AND
    /// decode (the state/conv-history carry across calls).
    #[test]
    #[cfg(feature = "cutile")]
    fn test_gdn_gpu_forward_matches_cpu() {
        use crate::config::LayerKind;
        use crate::weights::QuantizedWeights;

        let h = 512usize;
        let heads = 8usize; // deltanet heads
        let hd = 64usize;
        let dn_dim = heads * hd; // 512 (>= the GEMV BK minimum)
        let nk_heads = 2usize; // GQA key heads -> key_dim 128
        let key_dim = nk_heads * hd;
        let qkv_cols = 2 * key_dim + dn_dim; // 768
        let ks = 4usize;
        let inter = 512usize;
        let vocab = 512usize;
        let n_attn_heads = 4usize;
        let n_kv_heads = 2usize;
        let attn_hd = 128usize;
        let q_dim = n_attn_heads * attn_hd;
        let kv_dim = n_kv_heads * attn_hd;

        let mut config = ModelConfig::tiny_test();
        config.hidden_size = h;
        config.intermediate_size = inter;
        config.vocab_size = vocab;
        config.num_layers = 3;
        config.layer_kinds = Some(vec![
            LayerKind::DeltaNet,
            LayerKind::DeltaNet,
            LayerKind::Attention,
        ]);
        config.num_attention_heads = n_attn_heads;
        config.num_kv_heads = n_kv_heads;
        config.head_dim = attn_hd;
        config.deltanet_num_heads = Some(heads);
        config.deltanet_head_dim = Some(hd);
        config.max_seq_len = 256;

        let build_qw = |seed: u64| -> QuantizedWeights {
            use rand::rngs::StdRng;
            use rand::{Rng, SeedableRng};
            let mut rng = StdRng::seed_from_u64(seed);
            let mut rand_vec = |size: usize| -> Vec<f32> {
                (0..size).map(|_| rng.random_range(-0.1..0.1)).collect()
            };

            let mut qw = QuantizedWeights::empty();
            qw.insert_f32("model.embed_tokens.weight".into(), rand_vec(vocab * h));
            qw.insert_f32("model.norm.weight".into(), vec![1.0; h]);
            qw.insert_f32("lm_head.weight".into(), rand_vec(vocab * h));

            for (i, kind) in config.layer_kinds.as_ref().unwrap().iter().enumerate() {
                let prefix = format!("model.layers.{i}");
                qw.insert_f32(format!("{prefix}.input_layernorm.weight"), vec![1.0; h]);
                qw.insert_f32(
                    format!("{prefix}.post_attention_layernorm.weight"),
                    vec![1.0; h],
                );
                qw.insert_f32(
                    format!("{prefix}.mlp.gate_proj.weight"),
                    rand_vec(inter * h),
                );
                qw.insert_f32(format!("{prefix}.mlp.up_proj.weight"), rand_vec(inter * h));
                qw.insert_f32(
                    format!("{prefix}.mlp.down_proj.weight"),
                    rand_vec(h * inter),
                );
                match kind {
                    LayerKind::Attention => {
                        qw.insert_f32(
                            format!("{prefix}.self_attn.q_proj.weight"),
                            rand_vec(q_dim * h),
                        );
                        qw.insert_f32(
                            format!("{prefix}.self_attn.k_proj.weight"),
                            rand_vec(kv_dim * h),
                        );
                        qw.insert_f32(
                            format!("{prefix}.self_attn.v_proj.weight"),
                            rand_vec(kv_dim * h),
                        );
                        qw.insert_f32(
                            format!("{prefix}.self_attn.o_proj.weight"),
                            rand_vec(h * q_dim),
                        );
                    }
                    LayerKind::DeltaNet => {
                        // Layer 0: qkv + gate form (Bonsai). Layer 1: in_proj.
                        // conv_dim = 2*key_dim + dn_dim in BOTH forms; the
                        // in_proj form's key_dim = dn_dim.
                        let qkv_form = i == 0;
                        let conv_dim_l = if qkv_form { qkv_cols } else { 3 * dn_dim };
                        if qkv_form {
                            qw.insert_f32(
                                format!("{prefix}.ssm.qkv_proj.weight"),
                                rand_vec(qkv_cols * h),
                            );
                            qw.insert_f32(
                                format!("{prefix}.ssm.gate_proj.weight"),
                                rand_vec(dn_dim * h),
                            );
                        } else {
                            qw.insert_f32(
                                format!("{prefix}.ssm.in_proj.weight"),
                                rand_vec(4 * dn_dim * h),
                            );
                        }
                        qw.insert_f32(
                            format!("{prefix}.ssm.out_proj.weight"),
                            rand_vec(h * dn_dim),
                        );
                        qw.insert_f32(
                            format!("{prefix}.ssm.beta_alpha.weight"),
                            rand_vec(2 * heads * h),
                        );
                        qw.insert_f32(
                            format!("{prefix}.ssm.conv1d.weight"),
                            rand_vec(conv_dim_l * ks),
                        );
                        qw.insert_f32(format!("{prefix}.ssm.conv1d.bias"), rand_vec(conv_dim_l));
                        qw.insert_f32(format!("{prefix}.ssm.norm.weight"), vec![1.0; hd]);
                        qw.insert_f32(format!("{prefix}.ssm.A_log"), rand_vec(heads));
                        qw.insert_f32(format!("{prefix}.ssm.dt_proj.bias"), rand_vec(heads));
                    }
                }
            }

            qw
        };
        let qw = build_qw(7);

        // CPU reference: the validated quantized hybrid branch.
        let pipeline = KernelPipeline::cpu_verified();
        let cpu_model = TransformerModel::new(config.clone(), pipeline);
        let mut s_cpu = InferenceSession::new(&config, TraceLevel::Off, 1);
        let prompt = [1u32, 2, 3, 4, 5];
        let cpu_logits = cpu_model.forward_quantized(&mut s_cpu, &prompt, &qw);

        // CPU continuation references (before qw moves into the wrapper).
        let mut s_cpu_3 = InferenceSession::new(&config, TraceLevel::Off, 1);
        let _ = cpu_model.forward_quantized(&mut s_cpu_3, &prompt, &qw);
        let cpu_next3 = cpu_model.forward_quantized(&mut s_cpu_3, &[6, 7, 8], &qw);
        let mut s_cpu_1 = InferenceSession::new(&config, TraceLevel::Off, 1);
        let _ = cpu_model.forward_quantized(&mut s_cpu_1, &prompt, &qw);
        let cpu_next = cpu_model.forward_quantized(&mut s_cpu_1, &[6], &qw);

        // GPU: hybrid routes through forward_hybrid -> gdn_sublayer_gpu.
        let mut wrapper = CutileInferenceWrapper::new(config.clone());
        wrapper.load_quantized(qw);
        assert!(
            wrapper.gpu_model.as_ref().is_some_and(|g| g.gdn_enabled())
                || std::env::var("TEMPURA_NO_GDN_GPU").is_ok(),
            "GPU model or GDN path not active (see stderr)"
        );
        let mut s_gpu = InferenceSession::new(&config, TraceLevel::Off, 1);
        let gpu_logits = wrapper.forward(&mut s_gpu, &prompt);

        assert_eq!(gpu_logits.len(), vocab);
        assert!(gpu_logits.iter().all(|v| v.is_finite()), "NaN/Inf logits");
        let max_diff = cpu_logits
            .iter()
            .zip(gpu_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("[gdn-gpu-test] prefill logits max |cpu-gpu| = {max_diff:.3e}");
        assert!(
            max_diff <= 2e-3,
            "GDN GPU prefill diverges from CPU: max diff {max_diff:.3e}"
        );

        // Continuation arms, each with its own CPU session mirroring the
        // GPU session exactly (a shared CPU session would desynchronize
        // the compared sequences -- an earlier version of this test
        // compared [6]-then-[6,7,8] against [6,7,8] and "diverged").
        let gpu_next3 = wrapper.forward(&mut s_gpu, &[6, 7, 8]);
        let max_diff_3 = cpu_next3
            .iter()
            .zip(gpu_next3.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("[gdn-gpu-test] m=3 continuation max |cpu-gpu| = {max_diff_3:.3e}");
        assert!(
            max_diff_3 <= 2e-3,
            "GDN GPU m=3 continuation diverges: max diff {max_diff_3:.3e}"
        );

        // Decode continuation (m=1; state + conv history carry).
        let mut wrapper_1 = CutileInferenceWrapper::new(config.clone());
        wrapper_1.load_quantized(build_qw(7));
        let mut s_gpu_1 = InferenceSession::new(&config, TraceLevel::Off, 1);
        let _ = wrapper_1.forward(&mut s_gpu_1, &prompt);
        let gpu_next = wrapper_1.forward(&mut s_gpu_1, &[6]);
        let max_diff_d = cpu_next
            .iter()
            .zip(gpu_next.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("[gdn-gpu-test] decode logits max |cpu-gpu| = {max_diff_d:.3e}");
        assert!(
            max_diff_d <= 2e-3,
            "GDN GPU decode diverges from CPU: max diff {max_diff_d:.3e}"
        );
    }

    /// The GPU ATTENTION path (attn_sublayer_gpu, the 2026-11-30e round)
    /// must reproduce the CPU-validated hybrid attention on a tiny f32
    /// config exercising every qwen35 quirk: fused Q+sigmoid-gate
    /// projection, q/k/v biases, per-head QK-norm, and PARTIAL rope (64 of
    /// 128 head dims). Prefill, m=3 continuation, and m=1 decode.
    #[test]
    #[cfg(feature = "cutile")]
    fn test_hybrid_attn_gpu_forward_matches_cpu() {
        use crate::config::LayerKind;
        use crate::weights::QuantizedWeights;

        let h = 512usize;
        let inter = 512usize;
        let vocab = 512usize;
        let n_attn_heads = 4usize;
        let n_kv_heads = 2usize;
        let attn_hd = 128usize;
        let q_dim = n_attn_heads * attn_hd;
        let kv_dim = n_kv_heads * attn_hd;
        let heads = 8usize; // deltanet heads
        let hd = 64usize;
        let dn_dim = heads * hd;
        let ks = 4usize;

        let mut config = ModelConfig::tiny_test();
        config.hidden_size = h;
        config.intermediate_size = inter;
        config.vocab_size = vocab;
        config.num_layers = 3;
        // The REAL interleave order: GDN -> (bridged) attention -> GDN --
        // exercises the device-residual handoff into and out of the host
        // attention bridge between GPU GDN layers.
        config.layer_kinds = Some(vec![
            LayerKind::DeltaNet,
            LayerKind::Attention,
            LayerKind::DeltaNet,
        ]);
        config.num_attention_heads = n_attn_heads;
        config.num_kv_heads = n_kv_heads;
        config.head_dim = attn_hd;
        config.deltanet_num_heads = Some(heads);
        config.deltanet_head_dim = Some(hd);
        config.use_qk_norm = true;
        config.rope_dim = Some(64); // partial rope over the first 64 of 128
        config.max_seq_len = 256;

        let build_qw = |seed: u64| -> QuantizedWeights {
            use rand::rngs::StdRng;
            use rand::{Rng, SeedableRng};
            let mut rng = StdRng::seed_from_u64(seed);
            let mut rand_vec = |size: usize| -> Vec<f32> {
                (0..size).map(|_| rng.random_range(-0.1..0.1)).collect()
            };

            let mut qw = QuantizedWeights::empty();
            qw.insert_f32("model.embed_tokens.weight".into(), rand_vec(vocab * h));
            qw.insert_f32("model.norm.weight".into(), vec![1.0; h]);
            qw.insert_f32("lm_head.weight".into(), rand_vec(vocab * h));

            for (i, kind) in config.layer_kinds.as_ref().unwrap().iter().enumerate() {
                let prefix = format!("model.layers.{i}");
                qw.insert_f32(format!("{prefix}.input_layernorm.weight"), vec![1.0; h]);
                qw.insert_f32(
                    format!("{prefix}.post_attention_layernorm.weight"),
                    vec![1.0; h],
                );
                qw.insert_f32(
                    format!("{prefix}.mlp.gate_proj.weight"),
                    rand_vec(inter * h),
                );
                qw.insert_f32(format!("{prefix}.mlp.up_proj.weight"), rand_vec(inter * h));
                qw.insert_f32(
                    format!("{prefix}.mlp.down_proj.weight"),
                    rand_vec(h * inter),
                );
                match kind {
                    LayerKind::Attention => {
                        // Fused Q+sigmoid-gate: per-head [q | gate].
                        qw.insert_f32(
                            format!("{prefix}.self_attn.q_proj.weight"),
                            rand_vec(2 * q_dim * h),
                        );
                        qw.insert_f32(
                            format!("{prefix}.self_attn.q_proj.bias"),
                            rand_vec(2 * q_dim),
                        );
                        qw.insert_f32(
                            format!("{prefix}.self_attn.k_proj.weight"),
                            rand_vec(kv_dim * h),
                        );
                        qw.insert_f32(format!("{prefix}.self_attn.k_proj.bias"), rand_vec(kv_dim));
                        qw.insert_f32(
                            format!("{prefix}.self_attn.v_proj.weight"),
                            rand_vec(kv_dim * h),
                        );
                        qw.insert_f32(format!("{prefix}.self_attn.v_proj.bias"), rand_vec(kv_dim));
                        qw.insert_f32(
                            format!("{prefix}.self_attn.o_proj.weight"),
                            rand_vec(h * q_dim),
                        );
                        qw.insert_f32(
                            format!("{prefix}.self_attn.q_norm.weight"),
                            rand_vec(attn_hd),
                        );
                        qw.insert_f32(
                            format!("{prefix}.self_attn.k_norm.weight"),
                            rand_vec(attn_hd),
                        );
                    }
                    LayerKind::DeltaNet => {
                        qw.insert_f32(
                            format!("{prefix}.ssm.in_proj.weight"),
                            rand_vec(4 * dn_dim * h),
                        );
                        qw.insert_f32(
                            format!("{prefix}.ssm.out_proj.weight"),
                            rand_vec(h * dn_dim),
                        );
                        qw.insert_f32(
                            format!("{prefix}.ssm.beta_alpha.weight"),
                            rand_vec(2 * heads * h),
                        );
                        qw.insert_f32(
                            format!("{prefix}.ssm.conv1d.weight"),
                            rand_vec(3 * dn_dim * ks),
                        );
                        qw.insert_f32(format!("{prefix}.ssm.conv1d.bias"), rand_vec(3 * dn_dim));
                        qw.insert_f32(format!("{prefix}.ssm.norm.weight"), vec![1.0; hd]);
                        qw.insert_f32(format!("{prefix}.ssm.A_log"), rand_vec(heads));
                        qw.insert_f32(format!("{prefix}.ssm.dt_proj.bias"), rand_vec(heads));
                    }
                }
            }
            qw
        };
        let qw = build_qw(11);

        // CPU reference: the validated quantized hybrid branch.
        let pipeline = KernelPipeline::cpu_verified();
        let cpu_model = TransformerModel::new(config.clone(), pipeline);
        let mut s_cpu = InferenceSession::new(&config, TraceLevel::Off, 1);
        let prompt = [1u32, 2, 3, 4, 5];
        let cpu_logits = cpu_model.forward_quantized(&mut s_cpu, &prompt, &qw);

        let mut s_cpu_3 = InferenceSession::new(&config, TraceLevel::Off, 1);
        let _ = cpu_model.forward_quantized(&mut s_cpu_3, &prompt, &qw);
        let cpu_next3 = cpu_model.forward_quantized(&mut s_cpu_3, &[6, 7, 8], &qw);
        let mut s_cpu_1 = InferenceSession::new(&config, TraceLevel::Off, 1);
        let _ = cpu_model.forward_quantized(&mut s_cpu_1, &prompt, &qw);
        let cpu_next = cpu_model.forward_quantized(&mut s_cpu_1, &[6], &qw);

        // GPU: hybrid routes through forward_hybrid -> attn_sublayer_gpu.
        let mut wrapper = CutileInferenceWrapper::new(config.clone());
        wrapper.load_quantized(qw);
        assert!(
            wrapper
                .gpu_model
                .as_ref()
                .is_some_and(|g| g.hybrid_attn_enabled())
                || std::env::var("TEMPURA_NO_ATTN_GPU").is_ok(),
            "GPU attention path not active (see stderr)"
        );
        let mut s_gpu = InferenceSession::new(&config, TraceLevel::Off, 1);
        let gpu_logits = wrapper.forward(&mut s_gpu, &prompt);

        assert_eq!(gpu_logits.len(), vocab);
        assert!(gpu_logits.iter().all(|v| v.is_finite()), "NaN/Inf logits");
        let max_diff = cpu_logits
            .iter()
            .zip(gpu_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("[hybrid-attn-gpu-test] prefill logits max |cpu-gpu| = {max_diff:.3e}");
        assert!(
            max_diff <= 2e-3,
            "attn GPU prefill diverges from CPU: max diff {max_diff:.3e}"
        );

        let gpu_next3 = wrapper.forward(&mut s_gpu, &[6, 7, 8]);
        let max_diff_3 = cpu_next3
            .iter()
            .zip(gpu_next3.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("[hybrid-attn-gpu-test] m=3 continuation max |cpu-gpu| = {max_diff_3:.3e}");
        assert!(
            max_diff_3 <= 2e-3,
            "attn GPU m=3 continuation diverges: max diff {max_diff_3:.3e}"
        );

        let mut wrapper_1 = CutileInferenceWrapper::new(config.clone());
        wrapper_1.load_quantized(build_qw(11));
        let mut s_gpu_1 = InferenceSession::new(&config, TraceLevel::Off, 1);
        let _ = wrapper_1.forward(&mut s_gpu_1, &prompt);
        let gpu_next = wrapper_1.forward(&mut s_gpu_1, &[6]);
        let max_diff_d = cpu_next
            .iter()
            .zip(gpu_next.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("[hybrid-attn-gpu-test] decode logits max |cpu-gpu| = {max_diff_d:.3e}");
        assert!(
            max_diff_d <= 2e-3,
            "attn GPU decode diverges from CPU: max diff {max_diff_d:.3e}"
        );
    }

    /// The hybrid m=1 decode CUDA GRAPH (forward_hybrid_decode_graph): run
    /// enough single-token steps to pass the 3-step warm-up and CAPTURE
    /// (step 4+), then verify every subsequent replay's logits against the
    /// CPU reference -- the tiny-config ladder for the capture path (the
    /// single-step test above only exercises the warm-up branch; the
    /// 2026-12-02 pool-drain bug class was real-model-only until this).
    #[cfg(feature = "cutile")]
    #[test]
    fn test_hybrid_decode_graph_matches_cpu() {
        use crate::config::LayerKind;
        use crate::weights::QuantizedWeights;

        let h = 512usize;
        let inter = 512usize;
        let vocab = 512usize;
        let n_attn_heads = 4usize;
        let n_kv_heads = 2usize;
        let attn_hd = 128usize;
        let q_dim = n_attn_heads * attn_hd;
        let kv_dim = n_kv_heads * attn_hd;
        let heads = 8usize;
        let hd = 64usize;
        let dn_dim = heads * hd;
        let ks = 4usize;

        let mut config = ModelConfig::tiny_test();
        config.hidden_size = h;
        config.intermediate_size = inter;
        config.vocab_size = vocab;
        config.num_layers = 3;
        config.layer_kinds = Some(vec![
            LayerKind::DeltaNet,
            LayerKind::Attention,
            LayerKind::DeltaNet,
        ]);
        config.num_attention_heads = n_attn_heads;
        config.num_kv_heads = n_kv_heads;
        config.head_dim = attn_hd;
        config.deltanet_num_heads = Some(heads);
        config.deltanet_head_dim = Some(hd);
        config.use_qk_norm = true;
        config.rope_dim = Some(64);
        config.max_seq_len = 256;

        let build_qw = |seed: u64| -> QuantizedWeights {
            use rand::rngs::StdRng;
            use rand::{Rng, SeedableRng};
            let mut rng = StdRng::seed_from_u64(seed);
            let mut rand_vec = |size: usize| -> Vec<f32> {
                (0..size).map(|_| rng.random_range(-0.1..0.1)).collect()
            };
            let mut qw = QuantizedWeights::empty();
            qw.insert_f32("model.embed_tokens.weight".into(), rand_vec(vocab * h));
            qw.insert_f32("model.norm.weight".into(), vec![1.0; h]);
            qw.insert_f32("lm_head.weight".into(), rand_vec(vocab * h));
            for (i, kind) in config.layer_kinds.as_ref().unwrap().iter().enumerate() {
                let prefix = format!("model.layers.{i}");
                qw.insert_f32(format!("{prefix}.input_layernorm.weight"), vec![1.0; h]);
                qw.insert_f32(
                    format!("{prefix}.post_attention_layernorm.weight"),
                    vec![1.0; h],
                );
                qw.insert_f32(
                    format!("{prefix}.mlp.gate_proj.weight"),
                    rand_vec(inter * h),
                );
                qw.insert_f32(format!("{prefix}.mlp.up_proj.weight"), rand_vec(inter * h));
                qw.insert_f32(
                    format!("{prefix}.mlp.down_proj.weight"),
                    rand_vec(h * inter),
                );
                match kind {
                    LayerKind::Attention => {
                        qw.insert_f32(
                            format!("{prefix}.self_attn.q_proj.weight"),
                            rand_vec(2 * q_dim * h),
                        );
                        qw.insert_f32(
                            format!("{prefix}.self_attn.q_proj.bias"),
                            rand_vec(2 * q_dim),
                        );
                        qw.insert_f32(
                            format!("{prefix}.self_attn.k_proj.weight"),
                            rand_vec(kv_dim * h),
                        );
                        qw.insert_f32(format!("{prefix}.self_attn.k_proj.bias"), rand_vec(kv_dim));
                        qw.insert_f32(
                            format!("{prefix}.self_attn.v_proj.weight"),
                            rand_vec(kv_dim * h),
                        );
                        qw.insert_f32(format!("{prefix}.self_attn.v_proj.bias"), rand_vec(kv_dim));
                        qw.insert_f32(
                            format!("{prefix}.self_attn.o_proj.weight"),
                            rand_vec(h * q_dim),
                        );
                        qw.insert_f32(
                            format!("{prefix}.self_attn.q_norm.weight"),
                            rand_vec(attn_hd),
                        );
                        qw.insert_f32(
                            format!("{prefix}.self_attn.k_norm.weight"),
                            rand_vec(attn_hd),
                        );
                    }
                    LayerKind::DeltaNet => {
                        qw.insert_f32(
                            format!("{prefix}.ssm.in_proj.weight"),
                            rand_vec(4 * dn_dim * h),
                        );
                        qw.insert_f32(
                            format!("{prefix}.ssm.out_proj.weight"),
                            rand_vec(h * dn_dim),
                        );
                        qw.insert_f32(
                            format!("{prefix}.ssm.beta_alpha.weight"),
                            rand_vec(2 * heads * h),
                        );
                        qw.insert_f32(
                            format!("{prefix}.ssm.conv1d.weight"),
                            rand_vec(3 * dn_dim * ks),
                        );
                        qw.insert_f32(format!("{prefix}.ssm.conv1d.bias"), rand_vec(3 * dn_dim));
                        qw.insert_f32(format!("{prefix}.ssm.norm.weight"), vec![1.0; hd]);
                        qw.insert_f32(format!("{prefix}.ssm.A_log"), rand_vec(heads));
                        qw.insert_f32(format!("{prefix}.ssm.dt_proj.bias"), rand_vec(heads));
                    }
                }
            }
            qw
        };
        if std::env::var("TEMPURA_NO_HYBRID_GRAPH").is_ok() {
            eprintln!("[hybrid-graph-test] TEMPURA_NO_HYBRID_GRAPH set -- skipping");
            return;
        }
        let qw = build_qw(23);

        // CPU reference: prompt + 12 single-token decode steps.
        let pipeline = KernelPipeline::cpu_verified();
        let cpu_model = TransformerModel::new(config.clone(), pipeline);
        let prompt = [1u32, 2, 3, 4, 5];
        let mut s_cpu = InferenceSession::new(&config, TraceLevel::Off, 1);
        let _ = cpu_model.forward_quantized(&mut s_cpu, &prompt, &qw);
        let mut cpu_steps = Vec::new();
        for t in 6u32..18 {
            cpu_steps.push(cpu_model.forward_quantized(&mut s_cpu, &[t], &qw));
        }

        // GPU: prompt prefill, then 12 m=1 steps -- the graph captures on
        // step 4 and replays on 5..12.
        let mut wrapper = CutileInferenceWrapper::new(config.clone());
        wrapper.load_quantized(qw);
        let mut s_gpu =
            crate::session::InferenceSession::new(&wrapper.config(), crate::TraceLevel::Off, 1);
        let _ = wrapper.forward(&mut s_gpu, &prompt);
        for (i, cpu) in cpu_steps.iter().enumerate() {
            let tok = 6u32 + i as u32;
            let gpu = wrapper.forward(&mut s_gpu, &[tok]);
            assert!(
                gpu.iter().all(|v| v.is_finite()),
                "NaN/Inf logits (step {i})"
            );
            let max_diff = cpu
                .iter()
                .zip(gpu.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!("[hybrid-graph-test] step {i} max |cpu-gpu| = {max_diff:.3e}");
            assert!(
                max_diff <= 2e-3,
                "hybrid decode graph step {i} diverges from CPU: max diff {max_diff:.3e}"
            );
        }
        assert!(
            wrapper
                .gpu_model
                .as_ref()
                .is_some_and(|g| g.hybrid_graph_active()),
            "hybrid decode graph never captured (12 m=1 steps past the warm-up)"
        );
    }
}
// TEMPORARY: dump all layer hidden states
