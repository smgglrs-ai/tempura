//! Tensor-parallel sharded forward, llama-class (TP phase round 23).
//!
//! The Megatron pattern over the f32 `ModelWeights` layout, with
//! [`tempura_kernels::allreduce::RingAllReduce`] (round 22's ring) as the
//! layer-boundary collective:
//!
//! - **column-parallel** (weights split along the OUTPUT dim — contiguous
//!   row slices of the `[out, in]` tensors): `q_proj`/`k_proj`/`v_proj`
//!   (per-head contiguous ranges) and `gate_proj`/`up_proj` (contiguous
//!   intermediate ranges). Each rank computes exact slices of the full
//!   outputs — no reduction needed.
//! - **row-parallel** (weights split along the INPUT dim — strided column
//!   gathers of the `[out, in]` tensors): `o_proj` (over the rank's q
//!   heads) and `down_proj` (over the rank's intermediate range). Each
//!   rank computes a PARTIAL `[seq, hidden]` output; the partials are
//!   summed by ONE ring allreduce per sublayer boundary, at the residual
//!   add (the two-chunk-per-layer classic).
//! - **replicated**: embeddings, `lm_head`, all norms, qk-norms. v1
//!   memory story: the vocab tables are NOT sharded (row-parallel
//!   `lm_head` + embedding allgather is a recorded follow-up).
//!
//! ## Sharding invariants (reference: `verus-verified/src/tensor_parallel.rs`)
//!
//! `column_parallel_shard`/`row_parallel_shard`/`shards_disjoint`/
//! `shards_cover_full_dim` prove: `shard * world == dim` (validated here at
//! load), `shard >= 1`, rank ranges stay in-bounds and are
//! disjoint/covering. The GQA head mapping is blockwise
//! (`kv_head = q_head / (n_heads / n_kv_heads)`, `CpuAttention`), so a
//! contiguous q-head range `[rank*heads_loc, (rank+1)*heads_loc)` attends
//! exactly to the contiguous kv range `[rank*kv_loc, (rank+1)*kv_loc)` —
//! each rank's KV cache holds only its own kv heads.
//!
//! ## Numerics / gate shape
//!
//! The ring's f32 reduction order is the spec (see `tp-ring`'s docs), so
//! the TP=2 gate is BIT-EXACT against an order-faithful reference
//! ([`forward_tp_reference`]): the reference runs the SAME per-rank
//! computation in-process (identical kernel calls on identical shard
//! bytes) and combines the row-parallel partials with
//! `tp_ring::reference::ring_reference` instead of the wire. Plain TP=1
//! (single full matmuls) sums the row-parallel dot products in a
//! DIFFERENT order, so TP=2 vs plain TP=1 is tolerance-class, not
//! bit-exact — the max delta on a real model is recorded in the round's
//! status entry, and the unit test pins the class.
//!
//! v1 scope: llama-class dense attention families only (Llama arch =
//! llama/qwen/mistral/...), SiluGate FFN, contiguous KV cache, the CPU
//! kernels directly (no generic pipeline). Everything else asserts at
//! validation time.

use std::collections::HashMap;

use tempura_kernels::allreduce::RingAllReduce;
use tempura_kernels::attention::CpuAttention;
use tempura_kernels::matmul::CpuMatMul;
use tempura_kernels::rmsnorm::CpuRMSNorm;
use tempura_kernels::rope::CpuRoPE;
use tempura_kernels::{AllReduce, Attention, MatMul, RMSNorm, RoPE};

use crate::config::{Architecture, HiddenAct, LayerKind, ModelConfig};
use crate::loader::WeightLoader;
use crate::model::apply_head_rmsnorm;
use crate::session::InferenceSession;

#[derive(Debug, Clone)]
pub struct TpError(pub String);

impl std::fmt::Display for TpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "tp: {}", self.0)
    }
}
impl std::error::Error for TpError {}

pub type TpResult<T> = Result<T, TpError>;

fn err<T>(msg: impl Into<String>) -> TpResult<T> {
    Err(TpError(msg.into()))
}

/// Which rank of a `world`-way tensor-parallel group this process is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TpShard {
    pub rank: u32,
    pub world: u32,
}

impl TpShard {
    pub fn new(rank: u32, world: u32) -> Self {
        assert!(world >= 1 && rank < world);
        Self { rank, world }
    }
}

/// The sharded dimensions (validated against the config).
#[derive(Debug, Clone, Copy)]
pub struct TpDims {
    pub head_dim: usize,
    /// Global head counts (the config's).
    pub n_heads: usize,
    pub n_kv_heads: usize,
    /// This rank's head counts.
    pub heads_loc: usize,
    pub kv_heads_loc: usize,
    /// Local projection widths.
    pub q_loc: usize,
    pub kv_loc: usize,
    pub inter_loc: usize,
}

/// Validate a llama-class config for `world`-way TP and derive the shard
/// dims. Every assertion is a v1 scope boundary — see the module docs.
pub fn validate_llama_class_tp(config: &ModelConfig, world: u32) -> TpResult<TpDims> {
    if world == 1 {
        return Ok(TpDims {
            head_dim: config.head_dim,
            n_heads: config.num_attention_heads,
            n_kv_heads: config.num_kv_heads,
            heads_loc: config.num_attention_heads,
            kv_heads_loc: config.num_kv_heads,
            q_loc: config.num_attention_heads * config.head_dim,
            kv_loc: config.num_kv_heads * config.head_dim,
            inter_loc: config.intermediate_size,
        });
    }
    if config.architecture != Architecture::Llama {
        return err(format!(
            "TP v1 is llama-class only (Llama arch); got {:?}",
            config.architecture
        ));
    }
    if let Some(kinds) = &config.layer_kinds {
        if kinds.iter().any(|k| *k != LayerKind::Attention) {
            return err("TP v1 does not cover hybrid (DeltaNet) layers");
        }
    }
    if config.hidden_act != HiddenAct::SiluGate {
        return err("TP v1 covers SiluGate FFNs only");
    }
    for (flag, name) in [
        (config.parallel_attn_ffn, "parallel_attn_ffn"),
        (config.use_layernorm, "use_layernorm"),
        (config.rmsnorm_offset, "rmsnorm_offset"),
        (config.use_alibi, "use_alibi"),
        (config.embedding_scale, "embedding_scale"),
        (config.use_f16_kv, "use_f16_kv"),
    ] {
        if flag {
            return err(format!("TP v1 does not cover {name}"));
        }
    }
    if config.attn_logit_softcapping.is_some() || config.sliding_window.is_some() {
        return err("TP v1 does not cover softcapped / sliding-window attention");
    }
    if config.n_experts != 0 || config.mla.is_some() || config.gemma4.is_some() || config.qwen4.is_some() {
        return err("TP v1 is dense-attention only");
    }
    if config.rope_scaling.is_some() {
        return err("TP v1 does not cover rope scaling (YaRN/NTK)");
    }
    if let Some(rd) = config.rope_dim {
        if rd != config.head_dim {
            return err("TP v1 requires full-dim rope (rope_dim == head_dim)");
        }
    }
    if config.num_attention_heads % world as usize != 0 {
        return err(format!(
            "n_heads {} not divisible by world {world}",
            config.num_attention_heads
        ));
    }
    if config.num_kv_heads % world as usize != 0 {
        return err(format!(
            "n_kv_heads {} not divisible by world {world}",
            config.num_kv_heads
        ));
    }
    if config.intermediate_size % world as usize != 0 {
        return err(format!(
            "intermediate_size {} not divisible by world {world}",
            config.intermediate_size
        ));
    }
    let heads_loc = config.num_attention_heads / world as usize;
    let kv_heads_loc = config.num_kv_heads / world as usize;
    if heads_loc % kv_heads_loc != 0 {
        return err(format!(
            "local heads {heads_loc} not a multiple of local kv heads {kv_heads_loc} \
             (GQA head-group alignment broken by this split)"
        ));
    }
    Ok(TpDims {
        head_dim: config.head_dim,
        n_heads: config.num_attention_heads,
        n_kv_heads: config.num_kv_heads,
        heads_loc,
        kv_heads_loc,
        q_loc: heads_loc * config.head_dim,
        kv_loc: kv_heads_loc * config.head_dim,
        inter_loc: config.intermediate_size / world as usize,
    })
}

/// A model's weights as `name -> tensor` — the per-rank sublayer
/// computation is generic over it so the sharded store (pre-sliced) and
/// any future source share the math.
pub trait WeightGet {
    fn weight(&self, name: &str) -> Option<&[f32]>;
}

// -- shard slicing (shared by the loader and the reference) ------------------

/// Column-parallel shard: `w` is `[out, in]` row-major; rank `r` owns
/// output rows `[r*out_loc, (r+1)*out_loc)`. Contiguous slice.
fn shard_rows(w: &[f32], in_dim: usize, rank: u32, world: u32) -> Vec<f32> {
    let out = w.len() / in_dim;
    let loc = out / world as usize;
    let lo = rank as usize * loc;
    w[lo * in_dim..(lo + 1) * in_dim].to_vec()
}

/// Row-parallel shard: `w` is `[out, in]` row-major; rank `r` owns INPUT
/// columns `[r*in_loc, (r+1)*in_loc)`. Strided gather into a contiguous
/// `[out, in_loc]` tensor.
fn shard_cols(w: &[f32], in_dim: usize, rank: u32, world: u32) -> Vec<f32> {
    let out = w.len() / in_dim;
    let loc = in_dim / world as usize;
    let lo = rank as usize * loc;
    let mut v = Vec::with_capacity(out * loc);
    for r in 0..out {
        v.extend_from_slice(&w[r * in_dim + lo..r * in_dim + lo + loc]);
    }
    v
}

/// The per-rank weight store: pre-sliced shards + replicated tensors.
pub struct ShardedWeights {
    map: HashMap<String, Vec<f32>>,
    dims: TpDims,
    shard: TpShard,
}

impl ShardedWeights {
    /// Load a rank's shards through any full-tensor `WeightLoader` (GGUF
    /// f32 path, safetensors, test maps). The full tensor is materialized
    /// per tensor and sliced immediately, so peak memory is one full
    /// tensor + the shard.
    pub fn load(
        loader: &dyn WeightLoader,
        config: &ModelConfig,
        shard: TpShard,
    ) -> TpResult<Self> {
        let dims = validate_llama_class_tp(config, shard.world)?;
        let mut map = HashMap::new();

        let replicated: &[&str] = &["model.embed_tokens.weight", "model.norm.weight"];
        for name in replicated {
            let w = loader
                .load_tensor(name)
                .map_err(|e| TpError(format!("load {name}: {e:?}")))?;
            map.insert((*name).to_string(), w);
        }
        // lm_head: tied fallback mirrors ModelWeights::load.
        let lm_head = match loader.load_tensor("lm_head.weight") {
            Ok(w) => w,
            Err(_) => map
                .get("model.embed_tokens.weight")
                .cloned()
                .ok_or_else(|| TpError("lm_head.weight missing and no tied embedding".into()))?,
        };
        map.insert("lm_head.weight".to_string(), lm_head);

        for layer in 0..config.num_layers {
            let p = format!("model.layers.{layer}");
            for suffix in ["input_layernorm.weight", "post_attention_layernorm.weight"] {
                let name = format!("{p}.{suffix}");
                let w = loader
                    .load_tensor(&name)
                    .map_err(|e| TpError(format!("load {name}: {e:?}")))?;
                map.insert(name, w);
            }
            if config.use_qk_norm {
                for suffix in ["self_attn.q_norm.weight", "self_attn.k_norm.weight"] {
                    let name = format!("{p}.{suffix}");
                    let w = loader
                        .load_tensor(&name)
                        .map_err(|e| TpError(format!("load {name}: {e:?}")))?;
                    map.insert(name, w);
                }
            }
            let h = config.hidden_size;
            // column-parallel: q/k/v (per-head ranges) + gate/up
            for (suffix, out_dim) in [
                ("self_attn.q_proj.weight", dims.n_heads * dims.head_dim),
                ("self_attn.k_proj.weight", dims.n_kv_heads * dims.head_dim),
                ("self_attn.v_proj.weight", dims.n_kv_heads * dims.head_dim),
                ("mlp.gate_proj.weight", config.intermediate_size),
                ("mlp.up_proj.weight", config.intermediate_size),
            ] {
                let name = format!("{p}.{suffix}");
                let full = loader
                    .load_tensor(&name)
                    .map_err(|e| TpError(format!("load {name}: {e:?}")))?;
                let expect = out_dim * h;
                if full.len() != expect {
                    return err(format!(
                        "{name}: expected {expect} elems, got {}",
                        full.len()
                    ));
                }
                map.insert(name, shard_rows(&full, h, shard.rank, shard.world));
            }
            // row-parallel: o (over q heads) + down (over intermediate)
            for (suffix, in_dim) in [
                ("self_attn.o_proj.weight", dims.n_heads * dims.head_dim),
                ("mlp.down_proj.weight", config.intermediate_size),
            ] {
                let name = format!("{p}.{suffix}");
                let full = loader
                    .load_tensor(&name)
                    .map_err(|e| TpError(format!("load {name}: {e:?}")))?;
                let expect = h * in_dim;
                if full.len() != expect {
                    return err(format!(
                        "{name}: expected {expect} elems, got {}",
                        full.len()
                    ));
                }
                map.insert(name, shard_cols(&full, in_dim, shard.rank, shard.world));
            }
        }
        Ok(Self { map, dims, shard })
    }

    /// Build a rank's shards from an in-memory full map (the reference's
    /// construction path — byte-identical shards to [`Self::load`] by
    /// construction, same slicing functions).
    pub fn from_full_map(
        full: &HashMap<String, Vec<f32>>,
        config: &ModelConfig,
        shard: TpShard,
    ) -> TpResult<Self> {
        struct MapLoader<'a>(&'a HashMap<String, Vec<f32>>);
        impl WeightLoader for MapLoader<'_> {
            fn load_tensor(&self, name: &str) -> Result<Vec<f32>, crate::loader::LoadError> {
                self.0
                    .get(name)
                    .cloned()
                    .ok_or_else(|| crate::loader::LoadError::MissingTensor(name.to_string()))
            }
            fn tensor_names(&self) -> Vec<String> {
                self.0.keys().cloned().collect()
            }
        }
        Self::load(&MapLoader(full), config, shard)
    }

    pub fn dims(&self) -> &TpDims {
        &self.dims
    }

    pub fn shard(&self) -> TpShard {
        self.shard
    }
}

impl WeightGet for ShardedWeights {
    fn weight(&self, name: &str) -> Option<&[f32]> {
        self.map.get(name).map(|v| v.as_slice())
    }
}

/// The local (per-rank) config: the head counts divided, everything else
/// identical. Sessions built from this size their KV caches to the rank's
/// kv heads.
pub fn local_config(config: &ModelConfig, dims: &TpDims, world: u32) -> ModelConfig {
    let mut c = config.clone();
    if world > 1 {
        c.num_attention_heads = dims.heads_loc;
        c.num_kv_heads = dims.kv_heads_loc;
    }
    c
}

fn need<'a>(w: &'a dyn WeightGet, name: &str) -> TpResult<&'a [f32]> {
    w.weight(name)
        .ok_or_else(|| TpError(format!("missing tensor {name}")))
}

// -- the per-rank sublayer partials ------------------------------------------

/// One rank's ATTENTION sublayer partial: `normed` (replicated, rmsnormed
/// hidden) -> partial `o_proj` output `[seq, hidden]` — the row-parallel
/// partial over this rank's heads, to be allreduced before the residual
/// add. Appends this rank's k/v shard to the session cache (the caller
/// advances the cache ONCE per forward, mirroring the mono forward).
fn attention_partial(
    config: &ModelConfig,
    dims: &TpDims,
    w: &dyn WeightGet,
    rank: u32,
    session: &mut InferenceSession,
    normed: &[f32],
    layer: usize,
    seq_len: usize,
    positions: &[u32],
) -> TpResult<Vec<f32>> {
    let h = config.hidden_size;
    let p = format!("model.layers.{layer}");
    let hd = dims.head_dim;

    let mut q = vec![0.0f32; seq_len * dims.q_loc];
    let mut k = vec![0.0f32; seq_len * dims.kv_loc];
    let mut v = vec![0.0f32; seq_len * dims.kv_loc];
    CpuMatMul
        .forward_b_transposed(
            normed,
            need(w, &format!("{p}.self_attn.q_proj.weight"))?,
            &mut q,
            seq_len,
            dims.q_loc,
            h,
        )
        .map_err(|e| TpError(format!("q_proj: {e}")))?;
    CpuMatMul
        .forward_b_transposed(
            normed,
            need(w, &format!("{p}.self_attn.k_proj.weight"))?,
            &mut k,
            seq_len,
            dims.kv_loc,
            h,
        )
        .map_err(|e| TpError(format!("k_proj: {e}")))?;
    CpuMatMul
        .forward_b_transposed(
            normed,
            need(w, &format!("{p}.self_attn.v_proj.weight"))?,
            &mut v,
            seq_len,
            dims.kv_loc,
            h,
        )
        .map_err(|e| TpError(format!("v_proj: {e}")))?;

    if config.use_qk_norm {
        apply_head_rmsnorm(
            &mut q,
            need(w, &format!("{p}.self_attn.q_norm.weight"))?,
            seq_len,
            dims.heads_loc,
            hd,
            config.layer_norm_eps,
        );
        apply_head_rmsnorm(
            &mut k,
            need(w, &format!("{p}.self_attn.k_norm.weight"))?,
            seq_len,
            dims.kv_heads_loc,
            hd,
            config.layer_norm_eps,
        );
    }

    let theta = config.layer_rope_theta(layer);
    CpuRoPE
        .forward(
            &mut q,
            1,
            seq_len,
            dims.heads_loc,
            hd,
            positions,
            theta,
            config.rope_attn_factor,
        )
        .map_err(|e| TpError(format!("rope q: {e}")))?;
    CpuRoPE
        .forward(
            &mut k,
            1,
            seq_len,
            dims.kv_heads_loc,
            hd,
            positions,
            theta,
            config.rope_attn_factor,
        )
        .map_err(|e| TpError(format!("rope k: {e}")))?;

    let cl = layer; // pure-attention llama: identity cache layer map
    session.cache.append_kv(cl, &k, &v, seq_len);
    let kv_len = session.cache.seq_len + seq_len;
    let k_cache = session.cache.k_data(cl, kv_len);
    let v_cache = session.cache.v_data(cl, kv_len);

    let mut attn_out = vec![0.0f32; seq_len * dims.q_loc];
    let scale = config.layer_attn_scale(hd);
    CpuAttention
        .forward(
            &q,
            &k_cache,
            &v_cache,
            &mut attn_out,
            1,
            seq_len,
            kv_len,
            dims.heads_loc,
            dims.kv_heads_loc,
            hd,
            scale,
        )
        .map_err(|e| TpError(format!("attention rank {rank}: {e}")))?;

    let mut partial = vec![0.0f32; seq_len * h];
    CpuMatMul
        .forward_b_transposed(
            &attn_out,
            need(w, &format!("{p}.self_attn.o_proj.weight"))?,
            &mut partial,
            seq_len,
            h,
            dims.q_loc,
        )
        .map_err(|e| TpError(format!("o_proj: {e}")))?;
    Ok(partial)
}

/// One rank's FFN sublayer partial: `normed2` -> partial `down_proj`
/// output `[seq, hidden]`, to be allreduced before the residual add.
fn ffn_partial(
    config: &ModelConfig,
    dims: &TpDims,
    w: &dyn WeightGet,
    normed2: &[f32],
    layer: usize,
    seq_len: usize,
) -> TpResult<Vec<f32>> {
    let h = config.hidden_size;
    let p = format!("model.layers.{layer}");
    let inter_loc = dims.inter_loc;

    let mut gate = vec![0.0f32; seq_len * inter_loc];
    let mut up = vec![0.0f32; seq_len * inter_loc];
    CpuMatMul
        .forward_b_transposed(
            normed2,
            need(w, &format!("{p}.mlp.gate_proj.weight"))?,
            &mut gate,
            seq_len,
            inter_loc,
            h,
        )
        .map_err(|e| TpError(format!("gate_proj: {e}")))?;
    CpuMatMul
        .forward_b_transposed(
            normed2,
            need(w, &format!("{p}.mlp.up_proj.weight"))?,
            &mut up,
            seq_len,
            inter_loc,
            h,
        )
        .map_err(|e| TpError(format!("up_proj: {e}")))?;
    tempura_kernels::ggml::vec_llama::vec_silu_gate_inplace(&mut gate, &up);

    let mut partial = vec![0.0f32; seq_len * h];
    CpuMatMul
        .forward_b_transposed(
            &gate,
            need(w, &format!("{p}.mlp.down_proj.weight"))?,
            &mut partial,
            seq_len,
            h,
            inter_loc,
        )
        .map_err(|e| TpError(format!("down_proj: {e}")))?;
    Ok(partial)
}

fn rmsnorm_into(x: &[f32], weight: &[f32], out: &mut [f32], h: usize, eps: f32) -> TpResult<()> {
    CpuRMSNorm
        .forward_into(x, weight, out, h, eps)
        .map_err(|e| TpError(format!("rmsnorm: {e}")))
}

// -- the forwards -------------------------------------------------------------

/// Shared layer-loop prologue/epilogue for both the distributed forward
/// and the reference: embedding + final norm/lm_head.
fn embed_hidden(
    config: &ModelConfig,
    w: &dyn WeightGet,
    token_ids: &[u32],
) -> TpResult<Vec<f32>> {
    let h = config.hidden_size;
    let embed = need(w, "model.embed_tokens.weight")?;
    let mut hidden = vec![0.0f32; token_ids.len() * h];
    for (t, &tok) in token_ids.iter().enumerate() {
        let src = &embed[tok as usize * h..(tok as usize + 1) * h];
        hidden[t * h..(t + 1) * h].copy_from_slice(src);
    }
    Ok(hidden)
}

fn final_logits(
    config: &ModelConfig,
    w: &dyn WeightGet,
    hidden: &[f32],
    seq_len: usize,
) -> TpResult<Vec<f32>> {
    let h = config.hidden_size;
    let final_norm_w = need(w, "model.norm.weight")?;
    let mut normed = vec![0.0f32; h];
    rmsnorm_into(&hidden[(seq_len - 1) * h..seq_len * h], final_norm_w, &mut normed, h, config.layer_norm_eps)?;
    let mut logits = vec![0.0f32; config.vocab_size];
    CpuMatMul
        .forward_b_transposed(
            &normed,
            need(w, "lm_head.weight")?,
            &mut logits,
            1,
            config.vocab_size,
            h,
        )
        .map_err(|e| TpError(format!("lm_head: {e}")))?;
    crate::model::apply_final_logit_softcap(&mut logits, config.final_logit_softcapping);
    Ok(logits)
}

/// The DISTRIBUTED sharded forward (one rank). `ar` is the ring bridge
/// (world==1: pass `&CpuAllReduce` — the loop is then the plain
/// single-shard path and matches the reference bit-exactly by
/// construction). The rank identity comes from `w`'s shard (the weights
/// were loaded for it).
pub fn forward_tp(
    config: &ModelConfig,
    w: &ShardedWeights,
    session: &mut InferenceSession,
    ar: &dyn AllReduce,
    token_ids: &[u32],
) -> TpResult<Vec<f32>> {
    let dims = w.dims();
    let rank = w.shard().rank;
    let h = config.hidden_size;
    let seq_len = token_ids.len();
    let mut hidden = embed_hidden(config, w, token_ids)?;
    let positions: Vec<u32> = (session.position..session.position + seq_len)
        .map(|p| p as u32)
        .collect();

    for layer in 0..config.num_layers {
        let p = format!("model.layers.{layer}");
        // attention sublayer
        let mut normed = vec![0.0f32; seq_len * h];
        rmsnorm_into(
            &hidden,
            need(w, &format!("{p}.input_layernorm.weight"))?,
            &mut normed,
            h,
            config.layer_norm_eps,
        )?;
        let mut partial =
            attention_partial(config, dims, w, rank, session, &normed, layer, seq_len, &positions)?;
        ar.sum_in_place(&mut partial)
            .map_err(|e| TpError(format!("allreduce (attn L{layer}): {e}")))?;
        for i in 0..hidden.len() {
            hidden[i] += partial[i];
        }

        // FFN sublayer
        let mut normed2 = vec![0.0f32; seq_len * h];
        rmsnorm_into(
            &hidden,
            need(w, &format!("{p}.post_attention_layernorm.weight"))?,
            &mut normed2,
            h,
            config.layer_norm_eps,
        )?;
        let mut partial = ffn_partial(config, dims, w, &normed2, layer, seq_len)?;
        ar.sum_in_place(&mut partial)
            .map_err(|e| TpError(format!("allreduce (ffn L{layer}): {e}")))?;
        for i in 0..hidden.len() {
            hidden[i] += partial[i];
        }
    }

    session.cache.advance(seq_len);
    session.position += seq_len;
    final_logits(config, w, &hidden, seq_len)
}

/// The order-faithful REFERENCE forward (in-process oracle): runs each
/// rank's exact computation over pre-sliced shards (one session per rank,
/// local head counts) and combines the row-parallel partials with
/// `tp_ring::reference::ring_reference` — the ring's numerical spec. The
/// distributed ring matches this BIT-EXACTLY (gated by test + the fabric
/// gate); plain TP=1 does not (different summation order in the
/// row-parallel dot products).
pub fn forward_tp_reference(
    config: &ModelConfig,
    shards: &[ShardedWeights],
    sessions: &mut [InferenceSession],
    token_ids: &[u32],
) -> TpResult<Vec<f32>> {
    let world = shards.len() as u32;
    assert_eq!(sessions.len(), world as usize);
    if world == 1 {
        let ar = tempura_kernels::allreduce::CpuAllReduce;
        return forward_tp(config, &shards[0], &mut sessions[0], &ar, token_ids);
    }
    let dims = validate_llama_class_tp(config, world)?;
    let h = config.hidden_size;
    let seq_len = token_ids.len();
    let mut hidden = embed_hidden(config, &shards[0], token_ids)?;
    let positions: Vec<u32> = (sessions[0].position..sessions[0].position + seq_len)
        .map(|p| p as u32)
        .collect();

    for layer in 0..config.num_layers {
        let p = format!("model.layers.{layer}");
        let mut normed = vec![0.0f32; seq_len * h];
        rmsnorm_into(
            &hidden,
            need(&shards[0], &format!("{p}.input_layernorm.weight"))?,
            &mut normed,
            h,
            config.layer_norm_eps,
        )?;
        let mut partials = Vec::with_capacity(world as usize);
        for r in 0..world as usize {
            partials.push(attention_partial(
                config,
                &dims,
                &shards[r],
                r as u32,
                &mut sessions[r],
                &normed,
                layer,
                seq_len,
                &positions,
            )?);
        }
        let combined = tp_ring::reference::ring_reference(&partials);
        let combined = &combined[0];
        for i in 0..hidden.len() {
            hidden[i] += combined[i];
        }

        let mut normed2 = vec![0.0f32; seq_len * h];
        rmsnorm_into(
            &hidden,
            need(&shards[0], &format!("{p}.post_attention_layernorm.weight"))?,
            &mut normed2,
            h,
            config.layer_norm_eps,
        )?;
        let mut partials = Vec::with_capacity(world as usize);
        for r in 0..world as usize {
            partials.push(ffn_partial(config, &dims, &shards[r], &normed2, layer, seq_len)?);
        }
        let combined = tp_ring::reference::ring_reference(&partials);
        let combined = &combined[0];
        for i in 0..hidden.len() {
            hidden[i] += combined[i];
        }
    }

    for s in sessions.iter_mut() {
        s.cache.advance(seq_len);
        s.position += seq_len;
    }
    final_logits(config, &shards[0], &hidden, seq_len)
}

// -- shard plumbing for tests / launchers -------------------------------------

/// Build the ring AllReduce bridge over the in-process transport (tests,
/// single-node multi-rank). One `MemWorld` shared by all ranks; each rank
/// gets its own bridge. `max_elems` must cover the largest collective
/// (`max seq_len * hidden`).
pub fn in_process_ring_bridges(
    world: u32,
    max_elems: usize,
    seg_elems: usize,
    slots: usize,
) -> Vec<RingAllReduce<tp_ring::mem::MemWire>> {
    let mem = std::sync::Arc::new(tp_ring::mem::MemWorld::new(
        world as usize,
        max_elems,
        seg_elems,
        slots,
    ));
    (0..world)
        .map(|r| {
            let cfg = tp_ring::schedule::RingConfig {
                rank: r,
                world,
                elems: max_elems,
                seg_elems,
                slots,
            };
            RingAllReduce::new(mem.wire(r), cfg)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loader::WeightLoader;

    fn llama_test_config(
        h: usize,
        heads: usize,
        kv_heads: usize,
        inter: usize,
        layers: usize,
        qk_norm: bool,
    ) -> ModelConfig {
        let head_dim = h / heads;
        ModelConfig {
            hidden_size: h,
            num_attention_heads: heads,
            num_kv_heads: kv_heads,
            head_dim,
            intermediate_size: inter,
            num_layers: layers,
            vocab_size: 33,
            max_seq_len: 64,
            rope_theta: 10000.0,
            rope_attn_factor: 1.0,
            layer_norm_eps: 1e-5,
            hidden_act: HiddenAct::SiluGate,
            rope_type: crate::config::RopeType::Norm,
            quantization: None,
            tensor_parallel_size: 1,
            use_qk_norm: qk_norm,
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
            architecture: Architecture::Llama,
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
        }
    }

    fn random_full_weights(
        config: &ModelConfig,
        seed: u64,
    ) -> HashMap<String, Vec<f32>> {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};
        let mut rng = StdRng::seed_from_u64(seed);
        let mut m = HashMap::new();
        let h = config.hidden_size;
        let q = config.num_attention_heads * config.head_dim;
        let kv = config.num_kv_heads * config.head_dim;
        let inter = config.intermediate_size;
        let mut rv = |rng: &mut StdRng, n: usize| -> Vec<f32> {
            (0..n).map(|_| rng.random_range(-0.2..0.2)).collect()
        };
        m.insert("model.embed_tokens.weight".into(), rv(&mut rng, config.vocab_size * h));
        m.insert("model.norm.weight".into(), vec![1.0; h]);
        m.insert("lm_head.weight".into(), rv(&mut rng, config.vocab_size * h));
        for l in 0..config.num_layers {
            let p = format!("model.layers.{l}");
            m.insert(format!("{p}.input_layernorm.weight"), vec![1.0; h]);
            m.insert(format!("{p}.post_attention_layernorm.weight"), vec![1.0; h]);
            if config.use_qk_norm {
                m.insert(format!("{p}.self_attn.q_norm.weight"), vec![1.0; config.head_dim]);
                m.insert(format!("{p}.self_attn.k_norm.weight"), vec![1.0; config.head_dim]);
            }
            m.insert(format!("{p}.self_attn.q_proj.weight"), rv(&mut rng, q * h));
            m.insert(format!("{p}.self_attn.k_proj.weight"), rv(&mut rng, kv * h));
            m.insert(format!("{p}.self_attn.v_proj.weight"), rv(&mut rng, kv * h));
            m.insert(format!("{p}.self_attn.o_proj.weight"), rv(&mut rng, h * q));
            m.insert(format!("{p}.mlp.gate_proj.weight"), rv(&mut rng, inter * h));
            m.insert(format!("{p}.mlp.up_proj.weight"), rv(&mut rng, inter * h));
            m.insert(format!("{p}.mlp.down_proj.weight"), rv(&mut rng, h * inter));
        }
        m
    }

    struct MapLoader(HashMap<String, Vec<f32>>);
    impl WeightLoader for MapLoader {
        fn load_tensor(&self, name: &str) -> Result<Vec<f32>, crate::loader::LoadError> {
            self.0
                .get(name)
                .cloned()
                .ok_or_else(|| crate::loader::LoadError::MissingTensor(name.to_string()))
        }
        fn tensor_names(&self) -> Vec<String> {
            self.0.keys().cloned().collect()
        }
    }

    /// TP=2 over the in-process ring vs the order-faithful reference:
    /// BIT-EXACT (the round's gate shape (a)). Includes a prefill step
    /// followed by two decode steps (varying collective shapes on one
    /// wire) and multi-turn position carry.
    #[test]
    fn tp2_matches_ring_order_reference_bit_exact() {
        let config = llama_test_config(64, 4, 2, 128, 3, true);
        let full = random_full_weights(&config, 7);

        let world = 2u32;
        let dims = validate_llama_class_tp(&config, world).unwrap();
        let lcfg = local_config(&config, &dims, world);
        let shards: Vec<ShardedWeights> = (0..world)
            .map(|r| ShardedWeights::from_full_map(&full, &config, TpShard::new(r, world)).unwrap())
            .collect();

        // reference: per-rank sessions, ring-order combine
        let mut ref_sessions: Vec<InferenceSession> = (0..world)
            .map(|_| InferenceSession::new(&lcfg, crate::trace::TraceLevel::Off, 1))
            .collect();

        // distributed: per-rank sessions + the in-process ring
        let mut dist_sessions: Vec<InferenceSession> = (0..world)
            .map(|_| InferenceSession::new(&lcfg, crate::trace::TraceLevel::Off, 2))
            .collect();
        let max_elems = 8 * config.hidden_size;
        let bridges = in_process_ring_bridges(world, max_elems, 16, 4);

        let token_steps: Vec<Vec<u32>> = vec![
            (0..5).map(|i| 3 + i * 11 % 30).collect(),
            vec![9],
            vec![17],
            (0..3).map(|i| 5 + i * 7).collect(),
        ];
        for (step, tokens) in token_steps.iter().enumerate() {
            let reference = forward_tp_reference(&config, &shards, &mut ref_sessions, tokens)
                .unwrap();
            let mut dist: Vec<Vec<f32>> = (0..world as usize)
                .map(|_| Vec::new())
                .collect();
            std::thread::scope(|s| {
                for (((w, sess), ar), out) in shards
                    .iter()
                    .zip(dist_sessions.iter_mut())
                    .zip(bridges.iter())
                    .zip(dist.iter_mut())
                {
                    let tokens = tokens.clone();
                    let config = &config;
                    s.spawn(move || {
                        *out = forward_tp(config, w, sess, ar, &tokens).unwrap();
                    });
                }
            });
            for r in 0..world as usize {
                assert_eq!(
                    dist[r], reference,
                    "step {step} rank {r}: TP=2 must be bit-exact vs the ring-order reference"
                );
            }
            // ranks agree bit-exactly (ring allreduce property)
            assert_eq!(dist[0], dist[1], "step {step}: ranks disagree");
        }
    }

    /// TP=3 generality (uneven GQA splits still contiguous) — same gate.
    #[test]
    fn tp3_matches_ring_order_reference_bit_exact() {
        let config = llama_test_config(48, 6, 3, 96, 2, false);
        let full = random_full_weights(&config, 11);
        let world = 3u32;
        let dims = validate_llama_class_tp(&config, world).unwrap();
        let lcfg = local_config(&config, &dims, world);
        let shards: Vec<ShardedWeights> = (0..world)
            .map(|r| ShardedWeights::from_full_map(&full, &config, TpShard::new(r, world)).unwrap())
            .collect();
        let mut ref_sessions: Vec<InferenceSession> = (0..world)
            .map(|_| InferenceSession::new(&lcfg, crate::trace::TraceLevel::Off, 1))
            .collect();
        let mut dist_sessions: Vec<InferenceSession> = (0..world)
            .map(|_| InferenceSession::new(&lcfg, crate::trace::TraceLevel::Off, 2))
            .collect();
        let bridges = in_process_ring_bridges(world, 8 * config.hidden_size, 16, 4);
        let tokens: Vec<u32> = (0..7).map(|i| 2 + i * 5 % 31).collect();
        let reference = forward_tp_reference(&config, &shards, &mut ref_sessions, &tokens).unwrap();
        let mut dist: Vec<Vec<f32>> = (0..world as usize).map(|_| Vec::new()).collect();
        std::thread::scope(|s| {
            for (((w, sess), ar), out) in shards
                .iter()
                .zip(dist_sessions.iter_mut())
                .zip(bridges.iter())
                .zip(dist.iter_mut())
            {
                let tokens = tokens.clone();
                let config = &config;
                s.spawn(move || {
                    *out = forward_tp(config, w, sess, ar, &tokens).unwrap();
                });
            }
        });
        for r in 0..world as usize {
            assert_eq!(dist[r], reference);
        }
    }

    /// Plain TP=1 vs TP=2: NOT bit-exact by construction (the row-parallel
    /// dot products split the k range) — pin the tolerance CLASS instead
    /// (the honest fallback comparison; the real-model number is recorded
    /// in the round's status entry).
    #[test]
    fn tp2_vs_plain_tp1_is_tolerance_class() {
        let config = llama_test_config(64, 4, 2, 128, 3, true);
        let full = random_full_weights(&config, 13);
        let world = 2u32;
        let dims = validate_llama_class_tp(&config, world).unwrap();
        let lcfg = local_config(&config, &dims, world);
        let shards: Vec<ShardedWeights> = (0..world)
            .map(|r| ShardedWeights::from_full_map(&full, &config, TpShard::new(r, world)).unwrap())
            .collect();
        let mut ref_sessions: Vec<InferenceSession> = (0..world)
            .map(|_| InferenceSession::new(&lcfg, crate::trace::TraceLevel::Off, 1))
            .collect();
        let tokens: Vec<u32> = (0..6).map(|i| 1 + i * 3).collect();
        let tp2 = forward_tp_reference(&config, &shards, &mut ref_sessions, &tokens).unwrap();

        // plain TP=1: the mono f32 forward over the full weights
        let mut model = crate::model::TransformerModel::new(
            config.clone(),
            crate::pipeline::KernelPipeline::cpu_verified(),
        );
        model.load_weights(&MapLoader(full.clone())).unwrap();
        let mut mono_session =
            InferenceSession::new(&config, crate::trace::TraceLevel::Off, 3);
        let mono = model.forward(&mut mono_session, &tokens);

        let mut max_abs = 0f32;
        for (a, b) in tp2.iter().zip(mono.iter()) {
            max_abs = max_abs.max((a - b).abs());
        }
        assert!(
            max_abs < 1e-3,
            "TP=2 vs plain TP=1 exceeded the recorded tolerance class: {max_abs}"
        );
        // and it is genuinely NOT bit-exact on this random draw (order
        // difference is nonzero by construction on mantissa-random inputs)
        assert_ne!(tp2, mono, "expected order-class divergence vs plain TP=1");
    }

    /// Validation: every unsupported family/quirk must fail loudly, and
    /// the divisibility checks match the Verus shard invariants.
    #[test]
    fn validation_rejects_out_of_scope_and_bad_splits() {
        let ok = llama_test_config(64, 4, 2, 128, 2, false);
        assert!(validate_llama_class_tp(&ok, 2).is_ok());
        assert!(validate_llama_class_tp(&ok, 4).is_ok());
        // n_heads 4 not divisible by 3
        assert!(validate_llama_class_tp(&ok, 3).is_err());

        let mut mqa = llama_test_config(64, 4, 4, 128, 2, false);
        // n_kv_heads 4, world 4 -> kv_heads_loc 1 fine
        assert!(validate_llama_class_tp(&mqa, 4).is_ok());
        mqa.num_kv_heads = 2;
        mqa.head_dim = 32; // 4*32=128 == h
        assert!(validate_llama_class_tp(&mqa, 2).is_ok());

        let mut bad = llama_test_config(64, 4, 2, 128, 2, false);
        bad.hidden_act = HiddenAct::GeGLU;
        assert!(validate_llama_class_tp(&bad, 2).is_err());
        bad.hidden_act = HiddenAct::SiluGate;
        bad.parallel_attn_ffn = true;
        assert!(validate_llama_class_tp(&bad, 2).is_err());
        bad.parallel_attn_ffn = false;
        bad.architecture = Architecture::Gpt2;
        assert!(validate_llama_class_tp(&bad, 2).is_err());
    }

    /// The world=1 path through forward_tp (CpuAllReduce no-op) is the
    /// identity shard — matches the reference trivially.
    #[test]
    fn tp1_forward_is_reference() {
        let config = llama_test_config(64, 4, 2, 128, 2, false);
        let full = random_full_weights(&config, 17);
        let shard = ShardedWeights::from_full_map(&full, &config, TpShard::new(0, 1)).unwrap();
        let mut s1 = InferenceSession::new(&config, crate::trace::TraceLevel::Off, 1);
        let mut s2 = InferenceSession::new(&config, crate::trace::TraceLevel::Off, 1);
        let tokens: Vec<u32> = vec![1, 5, 9];
        let ar = tempura_kernels::allreduce::CpuAllReduce;
        let a = forward_tp(&config, &shard, &mut s1, &ar, &tokens).unwrap();
        let b = forward_tp_reference(&config, &[shard], &mut [s2], &tokens).unwrap();
        assert_eq!(a, b);
    }
}
