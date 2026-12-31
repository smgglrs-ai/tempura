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
//! - **vocab-parallel** (round 25): the embedding and `lm_head` tables
//!   are sharded along the vocab dim (contiguous row ranges; requires
//!   `vocab % world == 0`). The tables are re-assembled per forward by
//!   the ring ALLGATHER — a COPY-GATHER, not a sum, so the assembled
//!   logits row is bit-exact vs the replicated-lm_head computation
//!   (gated). Greedy decode skips the full-vocab gather entirely: each
//!   rank's local argmax + a `2 * world`-element (max, idx) gather —
//!   the argmax collective.
//! - **replicated**: all norms, qk-norms.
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
//! ## Head padding (round 28)
//!
//! Megatron's `heads % world == 0` constraint is gone: every rank runs the
//! UNIFORM CEIL WINDOW — `kv_heads_loc = ceil(KV/world)`,
//! `heads_loc = (H/KV) * kv_heads_loc` — so the GQA group is preserved by
//! construction and the local blockwise map is the global map restricted to
//! each window (`padded_head_shard_*` in the Verus crate proves real-range
//! coverage/disjointness + the GQA landing property). Pad slots are the
//! tail rank's window SUFFIX: q/k/v get synthesized ZERO rows, the
//! attention runs the padded grid (finite: zero q rows -> uniform softmax
//! over the pad kv's zero rows), the KV cache stores the padded envelope,
//! and o_proj/down_proj/gate/up slice their REAL ranges (the window
//! prefix) — pad outputs are never read downstream, so real-head outputs
//! are bit-exact vs the unpadded per-rank computation (unit-pinned). The
//! ring never carries padding: every collective is `seq*hidden`- or
//! vocab-shaped. Honest cost (Qwen3-32B at world 3, q 64->72 / kv 8->9):
//! +12.5% q/k/v weight rows and kv-cache head slots, ~11% of the tail
//! rank's attention compute; FFN conservation stays EXACT (real-only
//! slices); a rank left pad-only by the config is rejected loudly.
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

/// The sharded dimensions (validated against the config). `rank` is
/// rank-INDEPENDENT at validate time (0) and stamped by the
/// `stamp_rank*` loaders.
#[derive(Debug, Clone, Copy)]
pub struct TpDims {
    pub rank: u32,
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
    /// Vocab-parallel range (round 25 + round 27 padding): this rank's
    /// rows of the `[vocab, hidden]` embedding/lm_head tables. Megatron's
    /// uniform-split constraint is `vocab % world == 0`; round 27 relaxes
    /// it by padding the effective vocab to `V' = ceil(V/world)*world` —
    /// `vocab_loc == V'/world` on every rank, the tail rank's overflow
    /// rows are PAD rows (copies of its last real row; their logits are
    /// never read: greedy bounds its scan to real rows, the sampled
    /// gather truncates to V before returning). `vocab_pad == V' - V`.
    pub vocab_lo: usize,
    pub vocab_loc: usize,
    /// Pad rows beyond the real vocab (`V' - V`, 0 when divisible).
    pub vocab_pad: usize,
    /// MQA replication (round 25, gemma-3 class): when
    /// `n_kv_heads == 1 < world`, the single KV head cannot be split —
    /// every rank holds the FULL k/v projections and caches all kv heads
    /// (memory duplication on the smallest tensors; the q-head split and
    /// o_proj row-parallelism still shard). Only correct because with one
    /// kv head every local GQA mapping lands on it.
    pub kv_replicated: bool,
    /// The world this shard belongs to (collective sizing; the old
    /// `n_heads / heads_loc` derivation breaks under padding).
    pub world: u32,
    /// Global PAD head slots beyond the real q heads
    /// (`heads_loc * world - n_heads`, 0 when divisible). Round 28: the
    /// padded tail-rank window slots are synthesized ZERO weight rows;
    /// the attention runs the padded grid (finite: zero q rows give
    /// uniform softmax over the zero pad kv rows) and o_proj consumes
    /// only the REAL head columns — pad outputs are never read.
    pub q_pad: usize,
    /// Global pad kv head slots (`kv_heads_loc * world - n_kv_heads`;
    /// 0 when divisible; MQA replication never pads kv).
    pub kv_pad: usize,
    /// Window slack for the FFN (`inter_loc * world - intermediate_size`).
    /// FFN pads are WINDOW ARITHMETIC ONLY: gate/up/down slice their REAL
    /// ranges — nothing in the FFN computes pads, conservation is exact.
    pub inter_pad: usize,
    /// This rank's REAL q-head count within its padded window (the real
    /// slots are the window PREFIX). Stamped per-rank at load
    /// (rank-independent validate leaves the full-window default).
    pub heads_real_loc: usize,
    /// This rank's real kv-head count (full under MQA replication).
    pub kv_heads_real_loc: usize,
    /// This rank's real intermediate occupancy of its FFN window.
    pub inter_real_loc: usize,
}

/// Validate a llama-class config for `world`-way TP and derive the shard
/// dims. Every assertion is a v1 scope boundary — see the module docs.
pub fn validate_llama_class_tp(config: &ModelConfig, world: u32) -> TpResult<TpDims> {
    if world == 1 {
        return Ok(TpDims {
            rank: 0,
            head_dim: config.head_dim,
            n_heads: config.num_attention_heads,
            n_kv_heads: config.num_kv_heads,
            heads_loc: config.num_attention_heads,
            kv_heads_loc: config.num_kv_heads,
            q_loc: config.num_attention_heads * config.head_dim,
            kv_loc: config.num_kv_heads * config.head_dim,
            inter_loc: config.intermediate_size,
            vocab_lo: 0,
            vocab_loc: config.vocab_size,
            vocab_pad: 0,
            kv_replicated: false,
            world: 1,
            q_pad: 0,
            kv_pad: 0,
            inter_pad: 0,
            heads_real_loc: config.num_attention_heads,
            kv_heads_real_loc: config.num_kv_heads,
            inter_real_loc: config.intermediate_size,
        });
    }
    let gemma = config.architecture == Architecture::Gemma;
    if !gemma && config.architecture != Architecture::Llama {
        return err(format!(
            "TP v1 is llama-class only (Llama/Gemma arch); got {:?}",
            config.architecture
        ));
    }
    if let Some(kinds) = &config.layer_kinds {
        if kinds.iter().any(|k| *k != LayerKind::Attention) {
            return err("TP v1 does not cover hybrid (DeltaNet) layers");
        }
    }
    if !matches!(config.hidden_act, HiddenAct::SiluGate | HiddenAct::GeGLU) {
        return err("TP v1 covers SiluGate/GeGLU FFNs only");
    }
    if config.hidden_act == HiddenAct::GeGLU && !gemma {
        return err("TP v1 covers GeGLU on the Gemma arch only");
    }
    for (flag, name) in [
        (config.parallel_attn_ffn, "parallel_attn_ffn"),
        (config.use_layernorm, "use_layernorm"),
        (config.use_alibi, "use_alibi"),
        (config.use_f16_kv, "use_f16_kv"),
    ] {
        if flag {
            return err(format!("TP v1 does not cover {name}"));
        }
    }
    // Gemma-3 quirks (round 25): offset-RMSNorm, embedding scale, and the
    // 5:1 sliding/global interleave are wired (mirroring the mono f32
    // path: offset applied to the stored norm weights, scale after the
    // embedding gather, windowed attention per layer).
    for (flag, name) in [
        (config.rmsnorm_offset, "rmsnorm_offset"),
        (config.embedding_scale, "embedding_scale"),
    ] {
        if flag && !gemma {
            return err(format!("TP v1 covers {name} on the Gemma arch only"));
        }
    }
    if config.attn_logit_softcapping.is_some() {
        return err("TP v1 does not cover softcapped attention");
    }
    if config.sliding_window.is_some() && !gemma {
        return err("TP v1 covers sliding-window attention on the Gemma arch only");
    }
    if config.n_experts != 0
        || config.mla.is_some()
        || config.gemma4.is_some()
        || config.qwen4.is_some()
    {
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
    // Round 27: the uniform vocab split is PADDED, not required —
    // V' = ceil(V/world)*world (vocab 151936 % 3 != 0 is the norm: most
    // vocabs are 2^k-ish and never divisible by 3). Pad rows live only on
    // the tail rank(s); their logits are never read (greedy bounds its
    // scan, the sampled gather truncates to V).
    let worldu = world as usize;
    let vocab_pad = (worldu - config.vocab_size % worldu) % worldu;
    // Round 28: HEAD PADDING replaces the hard head-divisibility wall
    // (the round-27 record: Qwen3-32B's 64 q / 8 kv heads at world 3).
    // Every rank runs the UNIFORM CEIL WINDOW: kv_heads_loc =
    // ceil(KV/world) and heads_loc = group * kv_heads_loc with group =
    // H/KV — the group ratio is preserved BY CONSTRUCTION, so the local
    // blockwise GQA map `kv = q / group` is EXACTLY the global map
    // restricted to each window (proved: verus-verified
    // `padded_head_shard_*`), and real q heads never land on a real kv
    // head outside their rank's window. Pad slots sit in the tail
    // rank's window SUFFIX as synthesized ZERO rows; the attention runs
    // the padded grid (zero q rows -> uniform softmax over the pad kv's
    // zero rows -> finite, no NaN: unit-pinned), the kv cache stores
    // the padded envelope, and o_proj consumes only the REAL head
    // columns (the prefix) — pad outputs are never read downstream, so
    // real-head outputs are untouched bit-exactly (unit-pinned). The
    // honest cost at the 32B: +12.5% q/k/v weight rows and kv-cache
    // head slots (72/9 vs 64/8), ~11% of the tail rank's attention
    // compute. The FFN pads are window arithmetic only — gate/up/down
    // slice their real ranges (exact conservation).
    if config.num_attention_heads % config.num_kv_heads != 0 {
        return err(format!(
            "n_heads {} not a multiple of n_kv_heads {} (the GQA group must be integral)",
            config.num_attention_heads, config.num_kv_heads
        ));
    }
    let group = config.num_attention_heads / config.num_kv_heads;
    let kv_replicated = config.num_kv_heads < worldu;
    if kv_replicated && config.num_kv_heads != 1 {
        return err(format!(
            "n_kv_heads {} < world {world}: only MQA (n_kv_heads == 1) can replicate KV",
            config.num_kv_heads
        ));
    }
    let kv_heads_loc = if kv_replicated {
        config.num_kv_heads
    } else {
        config.num_kv_heads.div_ceil(worldu)
    };
    let heads_loc = if kv_replicated {
        config.num_attention_heads.div_ceil(worldu)
    } else {
        group * kv_heads_loc
    };
    if heads_loc % kv_heads_loc != 0 {
        return err(format!(
            "local heads {heads_loc} not a multiple of local kv heads {kv_heads_loc} \
             (GQA head-group alignment broken by this split)"
        ));
    }
    let inter_loc = config.intermediate_size.div_ceil(worldu);
    Ok(TpDims {
        rank: 0,
        head_dim: config.head_dim,
        n_heads: config.num_attention_heads,
        n_kv_heads: config.num_kv_heads,
        heads_loc,
        kv_heads_loc,
        q_loc: heads_loc * config.head_dim,
        kv_loc: kv_heads_loc * config.head_dim,
        inter_loc,
        // Rank-independent here (validate has no rank); the loader stamps
        // its rank's real window occupancy + vocab range into the
        // per-rank copy.
        vocab_lo: 0,
        vocab_loc: (config.vocab_size + vocab_pad) / worldu,
        vocab_pad,
        kv_replicated,
        world,
        q_pad: heads_loc * worldu - config.num_attention_heads,
        kv_pad: if kv_replicated {
            0
        } else {
            kv_heads_loc * worldu - config.num_kv_heads
        },
        inter_pad: inter_loc * worldu - config.intermediate_size,
        heads_real_loc: heads_loc,
        kv_heads_real_loc: kv_heads_loc,
        inter_real_loc: inter_loc,
    })
}

/// This rank's occupancy of a padded uniform window: real items are the
/// window PREFIX `min(loc, dim - rank*loc)`. A rank whose window starts
/// at/past the real dim owns NOTHING (pad-only) — rejected: head padding
/// cannot rescue a rank the config leaves without work.
/// (`real_extent` is the pure core — the Kani harness targets it; the
/// symbolic-String error construction is the documented out-of-class
/// heap shape and stays out of the harness.)
fn real_count(dim: usize, loc: usize, rank: usize) -> TpResult<usize> {
    match real_extent(dim, loc, rank) {
        Some(real) => Ok(real),
        None => err(format!(
            "rank {rank}: padded window starts at {} >= real dim {dim} \
             (pad-only rank — this head count cannot split across this world)",
            rank * loc
        )),
    }
}

/// The pure occupancy core of [`real_count`]: `Some(prefix extent)` or
/// `None` when the window starts at/past the real dim.
fn real_extent(dim: usize, loc: usize, rank: usize) -> Option<usize> {
    let lo = rank * loc;
    if lo >= dim {
        None
    } else {
        Some(loc.min(dim - lo))
    }
}

/// Stamp this rank's real window occupancy into its `TpDims` copy (the
/// loaders call this right after validate). Belt-and-braces GQA check:
/// every REAL q head of the rank must land on a REAL local kv slot
/// (the construction guarantees it; the Verus shard lemma proves it).
fn stamp_rank(mut dims: TpDims, config: &ModelConfig, shard: TpShard) -> TpResult<TpDims> {
    let r = shard.rank as usize;
    dims.world = shard.world;
    dims.rank = shard.rank;
    dims.heads_real_loc = real_count(config.num_attention_heads, dims.heads_loc, r)?;
    dims.kv_heads_real_loc = if dims.kv_replicated {
        dims.kv_heads_loc
    } else {
        real_count(config.num_kv_heads, dims.kv_heads_loc, r)?
    };
    dims.inter_real_loc = real_count(config.intermediate_size, dims.inter_loc, r)?;
    let group = dims.heads_loc / dims.kv_heads_loc;
    if dims.heads_real_loc.div_ceil(group) > dims.kv_heads_real_loc {
        return err(format!(
            "rank {r}: real q heads {} exceed the real kv heads {} x group {group} \
             (the GQA mapping would leave the rank's real kv window)",
            dims.heads_real_loc, dims.kv_heads_real_loc
        ));
    }
    Ok(dims)
}

/// ROUND 30 — validate the qwen4 (qwen4exp) config for the COMPOSED
/// TP+EP run: attention sublayers TP-windowed, MoE sublayers
/// EXPERT-parallel, the same `world` ranks in both roles. Window
/// semantics identical to [`validate_llama_class_tp`]'s round-28 head
/// padding with ONE composed-only relaxation: a rank whose window starts
/// at/past the real kv dim (KV < world, e.g. the 35B's 16 q / 2 kv heads
/// at world 3) owns an EMPTY attention window — legal here because the
/// rank still carries its expert block (in PURE TP the pad-only rank is
/// work-less and rejected; see [`real_count`]). FFN is NOT windowed:
/// every layer is MoE and rides EP (mono `moe_ffn`'s e_inter comes from
/// the weights, not the window). Vocab: the round-27 padded uniform
/// split (embedding + lm_head row-sharded, `V' = ceil(V/world)*world`).
pub fn validate_qwen4_composed_tp_ep(config: &ModelConfig, world: u32) -> TpResult<TpDims> {
    if world == 1 {
        let full = TpDims {
            rank: 0,
            head_dim: config.head_dim,
            n_heads: config.num_attention_heads,
            n_kv_heads: config.num_kv_heads,
            heads_loc: config.num_attention_heads,
            kv_heads_loc: config.num_kv_heads,
            q_loc: config.num_attention_heads * config.head_dim,
            kv_loc: config.num_kv_heads * config.head_dim,
            inter_loc: config.intermediate_size,
            vocab_lo: 0,
            vocab_loc: config.vocab_size,
            vocab_pad: 0,
            kv_replicated: false,
            world: 1,
            q_pad: 0,
            kv_pad: 0,
            inter_pad: 0,
            heads_real_loc: config.num_attention_heads,
            kv_heads_real_loc: config.num_kv_heads,
            inter_real_loc: config.intermediate_size,
        };
        return Ok(full);
    }
    if config.qwen4.is_none() {
        return err("composed TP+EP v1 is the qwen4exp forward (qwen4 extras unset)");
    }
    if config.n_experts == 0 {
        return err("composed TP+EP requires a MoE config (n_experts == 0)");
    }
    if config.n_experts < world as usize {
        return err(format!(
            "composed TP+EP: n_experts {} < world {world} leaves empty expert blocks",
            config.n_experts
        ));
    }
    if config.n_experts_used < 1 {
        return err("composed TP+EP: n_experts_used must be >= 1");
    }
    if config.use_f16_kv {
        return err("composed TP+EP v1 is f32 KV (use_f16_kv set)");
    }
    if config.num_attention_heads % config.num_kv_heads != 0 {
        return err(format!(
            "n_heads {} not a multiple of n_kv_heads {} (the GQA group must be integral)",
            config.num_attention_heads, config.num_kv_heads
        ));
    }
    let worldu = world as usize;
    let kv_heads_loc = config.num_kv_heads.div_ceil(worldu);
    let group = config.num_attention_heads / config.num_kv_heads;
    let heads_loc = group * kv_heads_loc;
    let vocab_pad = (worldu - config.vocab_size % worldu) % worldu;
    Ok(TpDims {
        rank: 0,
        head_dim: config.head_dim,
        n_heads: config.num_attention_heads,
        n_kv_heads: config.num_kv_heads,
        heads_loc,
        kv_heads_loc,
        q_loc: heads_loc * config.head_dim,
        kv_loc: kv_heads_loc * config.head_dim,
        inter_loc: config.intermediate_size,
        vocab_lo: 0,
        vocab_loc: (config.vocab_size + vocab_pad) / worldu,
        vocab_pad,
        kv_replicated: false,
        world,
        q_pad: heads_loc * worldu - config.num_attention_heads,
        kv_pad: kv_heads_loc * worldu - config.num_kv_heads,
        inter_pad: 0,
        heads_real_loc: heads_loc,
        kv_heads_real_loc: kv_heads_loc,
        inter_real_loc: config.intermediate_size,
    })
}

/// Composed twin of [`stamp_rank`]: the EMPTY attention window is legal
/// (real extent 0 — the rank's expert block is its work). The GQA
/// landing check is vacuous over an empty window.
pub fn stamp_rank_composed(
    mut dims: TpDims,
    config: &ModelConfig,
    shard: TpShard,
) -> TpResult<TpDims> {
    let r = shard.rank as usize;
    dims.world = shard.world;
    dims.rank = shard.rank;
    dims.heads_real_loc = real_extent(config.num_attention_heads, dims.heads_loc, r).unwrap_or(0);
    dims.kv_heads_real_loc = real_extent(config.num_kv_heads, dims.kv_heads_loc, r).unwrap_or(0);
    let group = dims.heads_loc / dims.kv_heads_loc;
    if dims.heads_real_loc.div_ceil(group) > dims.kv_heads_real_loc {
        return err(format!(
            "rank {r}: real q heads {} exceed the real kv heads {} x group {group} \
             (the GQA mapping would leave the rank's real kv window)",
            dims.heads_real_loc, dims.kv_heads_real_loc
        ));
    }
    dims.vocab_lo = r * dims.vocab_loc;
    Ok(dims)
}

/// The composed window MATH (pure — the Kani harness targets this; the
/// `format!`-String error arms of [`validate_qwen4_composed_tp_ep`] are
/// the documented out-of-class heap shape and stay out of the harness,
/// the round-28 `real_count` precedent).
pub fn composed_windows(n_heads: usize, n_kv_heads: usize, world: usize) -> (usize, usize) {
    let kv_heads_loc = n_kv_heads.div_ceil(world);
    let group = n_heads / n_kv_heads;
    let heads_loc = group * kv_heads_loc;
    (heads_loc, kv_heads_loc)
}

/// A projection/embedding weight as this rank holds it: f32 rows, or a
/// raw ggml-quantized blob (round 25's quantized family — the shard
/// stays QUANTIZED, so per-rank weight memory genuinely scales down).
#[derive(Clone)]
pub enum ProjWeight {
    F32(Vec<f32>),
    Quant {
        dtype: tempura_kernels::ggml::GgmlType,
        data: Vec<u8>,
    },
}

impl ProjWeight {
    /// `out[m, n] = a[m, k] * w[n, k]^T` — f32 through the CPU matmul,
    /// quantized through the ggml registry (`mul_mat_q`, the llama.cpp
    /// kernel family: per-row Q8 activation quant + typed vec_dot). The
    /// activation quantization is PER `m`-ROW over the k range handed in,
    /// independent of `n` — so a vocab-parallel / row-range slice of the
    /// weight produces EXACTLY the full matmul's corresponding rows.
    fn gemm(&self, a: &[f32], out: &mut [f32], m: usize, n: usize, k: usize) -> TpResult<()> {
        match self {
            ProjWeight::F32(w) => CpuMatMul
                .forward_b_transposed(a, w, out, m, n, k)
                .map_err(|e| TpError(format!("f32 gemm: {e}"))),
            ProjWeight::Quant { dtype, data } => {
                tempura_kernels::ggml::mul_mat::mul_mat_q(*dtype, data, a, out, m, n, k);
                Ok(())
            }
        }
    }

    /// Row `idx` of a `[rows, h]` table, dequantized (the embedding
    /// lookup). F32: a copy; Quant: `dequantize_to_f32` of the row's
    /// byte range.
    fn row_f32(&self, idx: usize, h: usize) -> Vec<f32> {
        match self {
            ProjWeight::F32(w) => w[idx * h..(idx + 1) * h].to_vec(),
            ProjWeight::Quant { dtype, data } => {
                let row_bytes = quant_row_bytes(h, *dtype);
                tempura_kernels::ggml::dequantize::dequantize_to_f32(
                    *dtype,
                    &data[idx * row_bytes..(idx + 1) * row_bytes],
                    h,
                )
            }
        }
    }

    fn quant_meta(&self) -> Option<(tempura_kernels::ggml::GgmlType, usize)> {
        match self {
            ProjWeight::Quant { dtype, data } => Some((*dtype, data.len())),
            ProjWeight::F32(_) => None,
        }
    }
}

/// Bytes per row of a `[_, k]` quantized blob.
fn quant_row_bytes(k: usize, dtype: tempura_kernels::ggml::GgmlType) -> usize {
    k / dtype.block_size() * dtype.type_size()
}

/// The per-rank weight contract the sharded forward computes over (f32
/// and quantized stores implement it — the math is identical, only the
/// GEMM kernel dispatch differs). `Send`: the serving path (round 26)
/// moves a rank's store into its engine/worker thread.
pub trait TpWeights: Sync + Send {
    fn dims(&self) -> &TpDims;
    fn shard(&self) -> TpShard;
    /// A norm/scale vector (always f32 — norms are replicated).
    fn norm(&self, name: &str) -> Option<&[f32]>;
    /// A projection / embedding / lm_head table.
    fn proj(&self, name: &str) -> Option<&ProjWeight>;
    /// Total bytes of THIS rank's weight store — the per-rank memory
    /// split evidence (quantized shards stay quantized, so this scales
    /// with 1/world up to the replicated norms).
    fn weight_bytes(&self) -> usize;
}

impl TpWeights for Box<dyn TpWeights> {
    fn dims(&self) -> &TpDims {
        (**self).dims()
    }
    fn shard(&self) -> TpShard {
        (**self).shard()
    }
    fn norm(&self, name: &str) -> Option<&[f32]> {
        (**self).norm(name)
    }
    fn proj(&self, name: &str) -> Option<&ProjWeight> {
        (**self).proj(name)
    }
    fn weight_bytes(&self) -> usize {
        (**self).weight_bytes()
    }
}

fn map_weight_bytes(map: &HashMap<String, ProjWeight>) -> usize {
    map.values()
        .map(|w| match w {
            ProjWeight::F32(v) => v.len() * 4,
            ProjWeight::Quant { data, .. } => data.len(),
        })
        .sum()
}

fn need_norm<'a>(w: &'a dyn TpWeights, name: &str) -> TpResult<&'a [f32]> {
    w.norm(name)
        .ok_or_else(|| TpError(format!("missing norm tensor {name}")))
}

fn need_proj<'a>(w: &'a dyn TpWeights, name: &str) -> TpResult<&'a ProjWeight> {
    w.proj(name)
        .ok_or_else(|| TpError(format!("missing projection tensor {name}")))
}

// -- shard slicing (shared by the loader and the reference) ------------------

/// [`shard_rows`] for the PADDED vocab tables (round 27): every rank gets
/// `out_padded / world` rows, where `out_padded = ceil(out/world)*world`;
/// the tail rank's overflow rows are zero pads (their logits are never
/// read — see `TpDims::vocab_pad`).
fn shard_rows_padded(w: &[f32], in_dim: usize, rank: u32, world: u32) -> Vec<f32> {
    let out = w.len() / in_dim;
    let worldu = world as usize;
    let pad = (worldu - out % worldu) % worldu;
    let loc = (out + pad) / worldu;
    let lo = rank as usize * loc;
    let real_hi = ((lo + loc).min(out)) * in_dim;
    let mut v = w[lo * in_dim..real_hi].to_vec();
    v.resize(loc * in_dim, 0.0);
    v
}

/// Row-parallel shard: `w` is `[out, in]` row-major; rank `r` owns INPUT
/// columns `[r*in_loc, (r+1)*in_loc)`. Strided gather into a contiguous
/// `[out, in_loc]` tensor.
fn shard_cols(w: &[f32], in_dim: usize, rank: u32, world: u32) -> Vec<f32> {
    let loc = in_dim / world as usize;
    shard_cols_range(w, in_dim, rank as usize * loc, loc)
}

/// [`shard_cols`] over an explicit column window (round 28: the real
/// column ranges can be narrower than the padded window — o_proj
/// consumes only the rank's REAL head columns).
fn shard_cols_range(w: &[f32], in_dim: usize, col_lo: usize, loc: usize) -> Vec<f32> {
    let out = w.len() / in_dim;
    let mut v = Vec::with_capacity(out * loc);
    for r in 0..out {
        v.extend_from_slice(&w[r * in_dim + col_lo..r * in_dim + col_lo + loc]);
    }
    v
}

/// PADDED head-window slice (round 28): rows `[row_lo, row_lo + real)` of
/// the real table followed by ZERO rows filling the window to `loc_rows`.
/// Unlike the vocab pad rows (copies — their logits must look real),
/// head pads are ZEROS: the padded attention grid must compute on zero
/// inputs (finite by construction) and its outputs are never read.
fn shard_rows_pad_zeros(
    w: &[f32],
    in_dim: usize,
    row_lo: usize,
    real_rows: usize,
    loc_rows: usize,
) -> Vec<f32> {
    let mut v = w[row_lo * in_dim..(row_lo + real_rows) * in_dim].to_vec();
    v.resize(loc_rows * in_dim, 0.0);
    v
}

/// The per-rank weight store: pre-sliced shards + replicated tensors.
pub struct ShardedWeights {
    map: HashMap<String, ProjWeight>,
    dims: TpDims,
    shard: TpShard,
}

// -- quantized shards (round 25: the quantized llama-class family) ------------

/// Output-row range `[row_lo, row_hi)` of a `[rows, k]` quantized blob —
/// a CONTIGUOUS byte range (ggml stores blocks along the input dim
/// inside each row), so column-parallel sharding of quantized tensors is
/// a byte slice. Requires `k % block_size == 0`.
fn quant_slice_rows(
    bytes: &[u8],
    dtype: tempura_kernels::ggml::GgmlType,
    k: usize,
    row_lo: usize,
    row_hi: usize,
) -> Vec<u8> {
    let rb = quant_row_bytes(k, dtype);
    bytes[row_lo * rb..row_hi * rb].to_vec()
}

/// [`quant_slice_rows`] for the PADDED vocab tables (round 27): the row
/// range is `[row_lo, row_hi_padded)` but only `[row_lo, rows_real)` exist
/// in the file — the overflow is padded with copies of the last real
/// row's bytes (pad logits are never read; the bytes only need to exist
/// for the gemm's row count).
fn quant_slice_rows_padded(
    bytes: &[u8],
    dtype: tempura_kernels::ggml::GgmlType,
    k: usize,
    row_lo: usize,
    row_hi_padded: usize,
    rows_real: usize,
) -> Vec<u8> {
    let rb = quant_row_bytes(k, dtype);
    let real_hi = row_hi_padded.min(rows_real);
    let mut v = bytes[row_lo * rb..real_hi * rb].to_vec();
    let needed = (row_hi_padded - row_lo) * rb;
    if v.len() < needed {
        // pad with copies of the last real row
        let last = v[(real_hi - row_lo - 1) * rb..].to_vec();
        while v.len() < needed {
            let take = (needed - v.len()).min(last.len());
            v.extend_from_slice(&last[..take]);
        }
    }
    v
}

/// PADDED head-window slice of a quantized blob (round 28): the real
/// byte range `[row_lo, row_lo + real_rows)` followed by ZERO rows to
/// `loc_rows`. All-zero ggml block bytes are scale 0 = exact zero values
/// (and exact zero dot terms) for every block format — the zeros stay
/// zeros through vec_dot, so real rows are untouched.
fn quant_slice_rows_pad_zeros(
    bytes: &[u8],
    dtype: tempura_kernels::ggml::GgmlType,
    k: usize,
    row_lo: usize,
    real_rows: usize,
    loc_rows: usize,
) -> Vec<u8> {
    let rb = quant_row_bytes(k, dtype);
    let mut v = bytes[row_lo * rb..(row_lo + real_rows) * rb].to_vec();
    v.resize(loc_rows * rb, 0);
    v
}

/// Input-column range `[col_lo, col_hi)` of a `[rows, k]` quantized blob
/// — a per-row block gather (row-parallel sharding). Requires the column
/// range to be BLOCK-ALIGNED (`col_lo/col_hi % block_size == 0`): then
/// each row's slice is the same block range and the per-rank Q8
/// activation quantization (whose blocks tile the k range) sees EXACTLY
/// the full tensor's blocks for this range — the per-block dots are
/// bit-exact slices of the mono computation.
fn quant_slice_cols(
    bytes: &[u8],
    dtype: tempura_kernels::ggml::GgmlType,
    rows: usize,
    k: usize,
    col_lo: usize,
    col_hi: usize,
) -> Vec<u8> {
    let bs = dtype.block_size();
    let rb = quant_row_bytes(k, dtype);
    let blo = col_lo / bs;
    let bhi = col_hi / bs;
    let mut out = Vec::with_capacity(rows * (bhi - blo) * dtype.type_size());
    for r in 0..rows {
        let row = &bytes[r * rb..(r + 1) * rb];
        out.extend_from_slice(&row[blo * dtype.type_size()..bhi * dtype.type_size()]);
    }
    out
}

/// The per-rank QUANTIZED weight store: ggml-typed blobs sliced at block
/// granularity (column-parallel = contiguous byte ranges, row-parallel =
/// per-row block gathers; vocab tables = row ranges). The shards stay
/// QUANTIZED — per-rank weight memory genuinely scales with `1/world`.
pub struct ShardedQuantWeights {
    map: HashMap<String, ProjWeight>,
    dims: TpDims,
    shard: TpShard,
}

impl ShardedQuantWeights {
    /// Load a rank's shards from a typed store (`QuantizedWeights` — the
    /// GGUF serving path's store; mmap-typed blobs are sliced in place).
    pub fn load(
        qw: &crate::weights::QuantizedWeights,
        config: &ModelConfig,
        shard: TpShard,
    ) -> TpResult<Self> {
        use tempura_kernels::ggml::GgmlType;
        let mut dims = validate_llama_class_tp(config, shard.world)?;
        dims.vocab_lo = shard.rank as usize * dims.vocab_loc;
        let mut map = HashMap::new();
        let h = config.hidden_size;

        // Resolve a tensor to (dtype, bytes) or an f32 fallback.
        // Q4K/Q6K tensors ride their own mmap maps (get_q4k/get_q6k —
        // the loader's repack registries), everything else mmap_typed;
        // get_typed alone misses them (the round-25 gates used a Q8_0
        // file, which IS mmap_typed — the 32B Q4_K_M exposed it).
        let typed = |name: &str| -> Option<(GgmlType, &[u8])> {
            if let Some(r) = qw.get_typed(name) {
                return Some(r);
            }
            if let Some(b) = qw.get_q4k(name) {
                return Some((GgmlType::Q4K, b));
            }
            if let Some(b) = qw.get_q6k(name) {
                return Some((GgmlType::Q6K, b));
            }
            None
        };
        let block_check = |name: &str, dtype: GgmlType, span: usize| -> TpResult<()> {
            if span % dtype.block_size() != 0 {
                return err(format!(
                    "{name}: {span} elems not divisible by the {} block size {} \
                     (quantized TP requires block-aligned splits)",
                    format!("{dtype:?}"),
                    dtype.block_size()
                ));
            }
            Ok(())
        };

        // norms: f32 (dequantize a typed norm if the file quantized it);
        // gemma offset applied at store (the same 1+w op the mono path
        // computes at runtime).
        let offset_norm = |w: Vec<f32>| -> Vec<f32> {
            if config.rmsnorm_offset {
                w.iter().map(|x| 1.0 + x).collect()
            } else {
                w
            }
        };
        // Round 28 (quantized): the FFN window may land between ggml
        // blocks (the 32B's 10240/3) — the row-parallel down k-splits
        // must stay BLOCK-ALIGNED, so raise inter_loc to the mlp
        // tensors' block size. The slack is window arithmetic only:
        // gate/up/down slice their REAL ranges (conservation exact).
        let mut bs_mlp = 1usize;
        for layer in 0..config.num_layers {
            for suffix in [
                "mlp.gate_proj.weight",
                "mlp.up_proj.weight",
                "mlp.down_proj.weight",
            ] {
                if let Some((dtype, _)) = typed(&format!("model.layers.{layer}.{suffix}")) {
                    bs_mlp = bs_mlp.max(dtype.block_size());
                }
            }
        }
        if bs_mlp > 1 && dims.inter_loc % bs_mlp != 0 {
            dims.inter_loc = dims.inter_loc.div_ceil(bs_mlp) * bs_mlp;
            dims.inter_pad = dims.inter_loc * shard.world as usize - config.intermediate_size;
        }
        let dims = stamp_rank(dims, config, shard)?;
        for name in ["model.norm.weight"] {
            if let Some(w) = qw.get_f32(name) {
                map.insert(name.to_string(), ProjWeight::F32(offset_norm(w.to_vec())));
            } else if let Some((dtype, bytes)) = typed(name) {
                map.insert(
                    name.to_string(),
                    ProjWeight::F32(offset_norm(
                        tempura_kernels::ggml::dequantize::dequantize_to_f32(dtype, bytes, h),
                    )),
                );
            } else {
                return err(format!("missing norm tensor {name}"));
            }
        }

        // vocab tables: row ranges (quantized or f32)
        for name in ["model.embed_tokens.weight", "lm_head.weight"] {
            match typed(name) {
                Some((dtype, bytes)) => {
                    if bytes.len() != config.vocab_size * quant_row_bytes(h, dtype) {
                        return err(format!(
                            "{name}: expected {} bytes, got {}",
                            config.vocab_size * quant_row_bytes(h, dtype),
                            bytes.len()
                        ));
                    }
                    block_check(name, dtype, h)?;
                    map.insert(
                        name.to_string(),
                        ProjWeight::Quant {
                            dtype,
                            data: quant_slice_rows_padded(
                                bytes,
                                dtype,
                                h,
                                dims.vocab_lo,
                                dims.vocab_lo + dims.vocab_loc,
                                config.vocab_size,
                            ),
                        },
                    );
                }
                None => {
                    if let Some(w) = qw.get_f32(name) {
                        if w.len() != config.vocab_size * h {
                            return err(format!(
                                "{name}: expected {} elems, got {}",
                                config.vocab_size * h,
                                w.len()
                            ));
                        }
                        map.insert(
                            name.to_string(),
                            ProjWeight::F32(shard_rows_padded(w, h, shard.rank, shard.world)),
                        );
                    }
                }
            }
        }
        // tied lm_head fallback = the embedding shard
        if !map.contains_key("lm_head.weight") {
            let embed = map
                .get("model.embed_tokens.weight")
                .cloned()
                .ok_or_else(|| TpError("lm_head.weight missing and no tied embedding".into()))?;
            map.insert("lm_head.weight".to_string(), embed);
        }

        for layer in 0..config.num_layers {
            let p = format!("model.layers.{layer}");
            for suffix in ["input_layernorm.weight", "post_attention_layernorm.weight"] {
                let name = format!("{p}.{suffix}");
                if let Some(w) = qw.get_f32(&name) {
                    map.insert(name, ProjWeight::F32(offset_norm(w.to_vec())));
                } else if let Some((dtype, bytes)) = typed(&name) {
                    map.insert(
                        name,
                        ProjWeight::F32(offset_norm(
                            tempura_kernels::ggml::dequantize::dequantize_to_f32(dtype, bytes, h),
                        )),
                    );
                } else {
                    return err(format!("missing tensor {name}"));
                }
            }
            if config.use_qk_norm {
                for suffix in ["self_attn.q_norm.weight", "self_attn.k_norm.weight"] {
                    let name = format!("{p}.{suffix}");
                    if let Some(w) = qw.get_f32(&name) {
                        map.insert(name, ProjWeight::F32(w.to_vec()));
                    } else if let Some((dtype, bytes)) = typed(&name) {
                        map.insert(
                            name,
                            ProjWeight::F32(tempura_kernels::ggml::dequantize::dequantize_to_f32(
                                dtype,
                                bytes,
                                config.head_dim,
                            )),
                        );
                    } else {
                        return err(format!("missing tensor {name}"));
                    }
                }
            }
            // column-parallel (round 28): q/k/v over the rank's padded
            // head windows (tail pad slots = synthesized ZERO rows; MQA
            // replication keeps k/v full) + gate/up over the rank's REAL
            // intermediate range (the window prefix — nothing in the FFN
            // computes pads).
            for (suffix, out_dim, loc_rows, real_rows, is_head) in [
                (
                    "self_attn.q_proj.weight",
                    dims.n_heads * dims.head_dim,
                    dims.q_loc,
                    dims.heads_real_loc * dims.head_dim,
                    true,
                ),
                (
                    "self_attn.k_proj.weight",
                    dims.n_kv_heads * dims.head_dim,
                    dims.kv_loc,
                    dims.kv_heads_real_loc * dims.head_dim,
                    true,
                ),
                (
                    "self_attn.v_proj.weight",
                    dims.n_kv_heads * dims.head_dim,
                    dims.kv_loc,
                    dims.kv_heads_real_loc * dims.head_dim,
                    true,
                ),
                (
                    "mlp.gate_proj.weight",
                    config.intermediate_size,
                    dims.inter_loc,
                    dims.inter_real_loc,
                    false,
                ),
                (
                    "mlp.up_proj.weight",
                    config.intermediate_size,
                    dims.inter_loc,
                    dims.inter_real_loc,
                    false,
                ),
            ] {
                let name = format!("{p}.{suffix}");
                let k_or_v =
                    suffix == "self_attn.k_proj.weight" || suffix == "self_attn.v_proj.weight";
                let replicated_kv = dims.kv_replicated && k_or_v;
                let (row_lo, real, loc) = if replicated_kv {
                    (0, out_dim, out_dim)
                } else {
                    (shard.rank as usize * loc_rows, real_rows, loc_rows)
                };
                match typed(&name) {
                    Some((dtype, bytes)) => {
                        if bytes.len() != out_dim * quant_row_bytes(h, dtype) {
                            return err(format!(
                                "{name}: expected {} bytes, got {}",
                                out_dim * quant_row_bytes(h, dtype),
                                bytes.len()
                            ));
                        }
                        block_check(&name, dtype, h)?;
                        map.insert(
                            name,
                            ProjWeight::Quant {
                                dtype,
                                data: if replicated_kv {
                                    bytes.to_vec()
                                } else if is_head {
                                    quant_slice_rows_pad_zeros(bytes, dtype, h, row_lo, real, loc)
                                } else {
                                    quant_slice_rows(bytes, dtype, h, row_lo, row_lo + real)
                                },
                            },
                        );
                    }
                    None => {
                        let w = qw
                            .get_f32(&name)
                            .ok_or_else(|| TpError(format!("missing tensor {name}")))?;
                        if w.len() != out_dim * h {
                            return err(format!(
                                "{name}: expected {} elems, got {}",
                                out_dim * h,
                                w.len()
                            ));
                        }
                        map.insert(
                            name,
                            ProjWeight::F32(if replicated_kv {
                                w.to_vec()
                            } else if is_head {
                                shard_rows_pad_zeros(&w, h, row_lo, real, loc)
                            } else {
                                w[row_lo * h..(row_lo + real) * h].to_vec()
                            }),
                        );
                    }
                }
            }
            // row-parallel (round 28): o over the rank's REAL q-head
            // columns + down over its REAL intermediate columns — the
            // padded windows' pad slots are SKIPPED (pad attention/FFN
            // outputs are never read); the real columns are the window
            // prefix, so the tail rank's k extent simply narrows.
            for (suffix, in_dim, loc, real) in [
                (
                    "self_attn.o_proj.weight",
                    dims.n_heads * dims.head_dim,
                    dims.q_loc,
                    dims.heads_real_loc * dims.head_dim,
                ),
                (
                    "mlp.down_proj.weight",
                    config.intermediate_size,
                    dims.inter_loc,
                    dims.inter_real_loc,
                ),
            ] {
                let name = format!("{p}.{suffix}");
                let col_lo = shard.rank as usize * loc;
                let col_hi = col_lo + real;
                match typed(&name) {
                    Some((dtype, bytes)) => {
                        if bytes.len() != h * quant_row_bytes(in_dim, dtype) {
                            return err(format!(
                                "{name}: expected {} bytes, got {}",
                                h * quant_row_bytes(in_dim, dtype),
                                bytes.len()
                            ));
                        }
                        block_check(&name, dtype, in_dim)?;
                        block_check(&name, dtype, loc)?;
                        block_check(&name, dtype, real)?;
                        map.insert(
                            name,
                            ProjWeight::Quant {
                                dtype,
                                data: quant_slice_cols(bytes, dtype, h, in_dim, col_lo, col_hi),
                            },
                        );
                    }
                    None => {
                        let w = qw
                            .get_f32(&name)
                            .ok_or_else(|| TpError(format!("missing tensor {name}")))?;
                        if w.len() != h * in_dim {
                            return err(format!(
                                "{name}: expected {} elems, got {}",
                                h * in_dim,
                                w.len()
                            ));
                        }
                        map.insert(
                            name,
                            ProjWeight::F32(shard_cols_range(&w, in_dim, col_lo, real)),
                        );
                    }
                }
            }
        }
        Ok(Self { map, dims, shard })
    }
}

impl TpWeights for ShardedQuantWeights {
    fn dims(&self) -> &TpDims {
        &self.dims
    }
    fn shard(&self) -> TpShard {
        self.shard
    }
    fn norm(&self, name: &str) -> Option<&[f32]> {
        match self.map.get(name) {
            Some(ProjWeight::F32(w)) => Some(w.as_slice()),
            _ => None,
        }
    }
    fn proj(&self, name: &str) -> Option<&ProjWeight> {
        self.map.get(name)
    }
    fn weight_bytes(&self) -> usize {
        map_weight_bytes(&self.map)
    }
}

impl ShardedWeights {
    /// Load a rank's shards through any full-tensor `WeightLoader` (GGUF
    /// f32 path, safetensors, test maps). The full tensor is materialized
    /// per tensor and sliced immediately, so peak memory is one full
    /// tensor + the shard.
    pub fn load(loader: &dyn WeightLoader, config: &ModelConfig, shard: TpShard) -> TpResult<Self> {
        let mut dims = validate_llama_class_tp(config, shard.world)?;
        dims.vocab_lo = shard.rank as usize * dims.vocab_loc;
        let dims = stamp_rank(dims, config, shard)?;
        let mut map = HashMap::new();

        // Vocab-parallel (round 25): each rank holds ONLY its vocab row
        // range of the embedding and lm_head tables — the memory-scaling
        // fix for "model bigger than one box" (the vocab tables are the
        // largest single tensors of most models). The tables are
        // re-assembled at runtime by the allgather (copy, not sum — see
        // embed_hidden/final_logits).
        // Gemma-3 offset-RMSNorm: the mono path computes (1 + w) at
        // runtime; storing the offset weights here is the same f32 op,
        // applied once.
        let offset_norm = |w: Vec<f32>| -> Vec<f32> {
            if config.rmsnorm_offset {
                w.iter().map(|x| 1.0 + x).collect()
            } else {
                w
            }
        };
        let w = loader
            .load_tensor("model.norm.weight")
            .map_err(|e| TpError(format!("load model.norm.weight: {e:?}")))?;
        map.insert(
            "model.norm.weight".to_string(),
            ProjWeight::F32(offset_norm(w)),
        );
        let embed_full = loader
            .load_tensor("model.embed_tokens.weight")
            .map_err(|e| {
                TpError("load model.embed_tokens.weight".to_string() + &format!(": {e:?}"))
            })?;
        if embed_full.len() != config.vocab_size * config.hidden_size {
            return err(format!(
                "model.embed_tokens.weight: expected {} elems, got {}",
                config.vocab_size * config.hidden_size,
                embed_full.len()
            ));
        }
        map.insert(
            "model.embed_tokens.weight".to_string(),
            ProjWeight::F32(shard_rows_padded(
                &embed_full,
                config.hidden_size,
                shard.rank,
                shard.world,
            )),
        );
        // lm_head: tied fallback mirrors ModelWeights::load (tied = the
        // same vocab-parallel rows as the embedding).
        let lm_head = match loader.load_tensor("lm_head.weight") {
            Ok(w) => {
                if w.len() != config.vocab_size * config.hidden_size {
                    return err(format!(
                        "lm_head.weight: expected {} elems, got {}",
                        config.vocab_size * config.hidden_size,
                        w.len()
                    ));
                }
                ProjWeight::F32(shard_rows_padded(
                    &w,
                    config.hidden_size,
                    shard.rank,
                    shard.world,
                ))
            }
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
                map.insert(name, ProjWeight::F32(offset_norm(w)));
            }
            if config.use_qk_norm {
                for suffix in ["self_attn.q_norm.weight", "self_attn.k_norm.weight"] {
                    let name = format!("{p}.{suffix}");
                    let w = loader
                        .load_tensor(&name)
                        .map_err(|e| TpError(format!("load {name}: {e:?}")))?;
                    map.insert(name, ProjWeight::F32(w));
                }
            }
            let h = config.hidden_size;
            // column-parallel (round 28): q/k/v over the rank's padded
            // head windows (tail pad slots = ZERO rows; MQA replication
            // keeps k/v full) + gate/up over the rank's REAL
            // intermediate range.
            for (suffix, out_dim, loc_rows, real_rows, is_head) in [
                (
                    "self_attn.q_proj.weight",
                    dims.n_heads * dims.head_dim,
                    dims.q_loc,
                    dims.heads_real_loc * dims.head_dim,
                    true,
                ),
                (
                    "self_attn.k_proj.weight",
                    dims.n_kv_heads * dims.head_dim,
                    dims.kv_loc,
                    dims.kv_heads_real_loc * dims.head_dim,
                    true,
                ),
                (
                    "self_attn.v_proj.weight",
                    dims.n_kv_heads * dims.head_dim,
                    dims.kv_loc,
                    dims.kv_heads_real_loc * dims.head_dim,
                    true,
                ),
                (
                    "mlp.gate_proj.weight",
                    config.intermediate_size,
                    dims.inter_loc,
                    dims.inter_real_loc,
                    false,
                ),
                (
                    "mlp.up_proj.weight",
                    config.intermediate_size,
                    dims.inter_loc,
                    dims.inter_real_loc,
                    false,
                ),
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
                let k_or_v =
                    suffix == "self_attn.k_proj.weight" || suffix == "self_attn.v_proj.weight";
                let replicated_kv = dims.kv_replicated && k_or_v;
                let (row_lo, real, loc) = if replicated_kv {
                    (0, out_dim, out_dim)
                } else {
                    (shard.rank as usize * loc_rows, real_rows, loc_rows)
                };
                map.insert(
                    name,
                    ProjWeight::F32(if replicated_kv {
                        full
                    } else if is_head {
                        shard_rows_pad_zeros(&full, h, row_lo, real, loc)
                    } else {
                        full[row_lo * h..(row_lo + real) * h].to_vec()
                    }),
                );
            }
            // row-parallel (round 28): o over the rank's REAL q-head
            // columns + down over its REAL intermediate columns — the
            // padded windows' pad slots are skipped (their outputs are
            // never read downstream).
            for (suffix, in_dim, loc, real) in [
                (
                    "self_attn.o_proj.weight",
                    dims.n_heads * dims.head_dim,
                    dims.q_loc,
                    dims.heads_real_loc * dims.head_dim,
                ),
                (
                    "mlp.down_proj.weight",
                    config.intermediate_size,
                    dims.inter_loc,
                    dims.inter_real_loc,
                ),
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
                map.insert(
                    name,
                    ProjWeight::F32(shard_cols_range(
                        &full,
                        in_dim,
                        shard.rank as usize * loc,
                        real,
                    )),
                );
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

impl TpWeights for ShardedWeights {
    fn dims(&self) -> &TpDims {
        &self.dims
    }
    fn shard(&self) -> TpShard {
        self.shard
    }
    fn norm(&self, name: &str) -> Option<&[f32]> {
        match self.map.get(name) {
            Some(ProjWeight::F32(w)) => Some(w.as_slice()),
            _ => None,
        }
    }
    fn proj(&self, name: &str) -> Option<&ProjWeight> {
        self.map.get(name)
    }
    fn weight_bytes(&self) -> usize {
        map_weight_bytes(&self.map)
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

// -- the per-rank sublayer partials ------------------------------------------

/// One rank's ATTENTION sublayer partial: `normed` (replicated, rmsnormed
/// hidden) -> partial `o_proj` output `[seq, hidden]` — the row-parallel
/// partial over this rank's heads, to be allreduced before the residual
/// add. Appends this rank's k/v shard to the session cache (the caller
/// advances the cache ONCE per forward, mirroring the mono forward).
fn attention_partial(
    config: &ModelConfig,
    dims: &TpDims,
    w: &dyn TpWeights,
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
    need_proj(w, &format!("{p}.self_attn.q_proj.weight"))?
        .gemm(normed, &mut q, seq_len, dims.q_loc, h)?;
    need_proj(w, &format!("{p}.self_attn.k_proj.weight"))?.gemm(
        normed,
        &mut k,
        seq_len,
        dims.kv_loc,
        h,
    )?;
    need_proj(w, &format!("{p}.self_attn.v_proj.weight"))?.gemm(
        normed,
        &mut v,
        seq_len,
        dims.kv_loc,
        h,
    )?;

    if config.use_qk_norm {
        apply_head_rmsnorm(
            &mut q,
            need_norm(w, &format!("{p}.self_attn.q_norm.weight"))?,
            seq_len,
            dims.heads_loc,
            hd,
            config.layer_norm_eps,
        );
        apply_head_rmsnorm(
            &mut k,
            need_norm(w, &format!("{p}.self_attn.k_norm.weight"))?,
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
    let k_cache: &[f32] = &k_cache[..];
    let v_cache: &[f32] = &v_cache[..];

    let mut attn_out = vec![0.0f32; seq_len * dims.q_loc];
    let scale = config.layer_attn_scale(hd);
    // Gemma-3 5:1 sliding/global interleave: SWA layers run the windowed
    // kernel (mirroring the mono f32 path). seq>1 runs the round-26
    // PARALLEL prefill twin (bit-identical to the reference kernel per
    // item — the single-threaded naive path was the serving prefill
    // wall); m=1 keeps the decode kernel.
    let window = config.layer_sliding_window(layer);
    if seq_len > 1 {
        tempura_kernels::attention::par_attention_prefill(
            &q,
            k_cache,
            v_cache,
            &mut attn_out,
            1,
            seq_len,
            kv_len,
            dims.heads_loc,
            dims.kv_heads_loc,
            hd,
            scale,
            window,
        );
    } else {
        match window {
            Some(win) => CpuAttention
                .forward_windowed(
                    &q,
                    k_cache,
                    v_cache,
                    &mut attn_out,
                    1,
                    seq_len,
                    kv_len,
                    dims.heads_loc,
                    dims.kv_heads_loc,
                    hd,
                    scale,
                    win,
                )
                .map_err(|e| TpError(format!("attention rank {rank}: {e}")))?,
            None => CpuAttention
                .forward(
                    &q,
                    k_cache,
                    v_cache,
                    &mut attn_out,
                    1,
                    seq_len,
                    kv_len,
                    dims.heads_loc,
                    dims.kv_heads_loc,
                    hd,
                    scale,
                )
                .map_err(|e| TpError(format!("attention rank {rank}: {e}")))?,
        }
    }

    // Row-parallel o over the rank's REAL head columns (round 28): the
    // padded grid's pad slots produced their (finite, never-read)
    // outputs; o_proj skips them. The real slots are the window PREFIX,
    // so the compaction is a prefix copy of each attention row.
    let q_real_loc = dims.heads_real_loc * hd;
    let o_in: Vec<f32> = if q_real_loc == dims.q_loc {
        attn_out
    } else {
        let mut compact = vec![0.0f32; seq_len * q_real_loc];
        for t in 0..seq_len {
            compact[t * q_real_loc..(t + 1) * q_real_loc]
                .copy_from_slice(&attn_out[t * dims.q_loc..t * dims.q_loc + q_real_loc]);
        }
        compact
    };
    let mut partial = vec![0.0f32; seq_len * h];
    need_proj(w, &format!("{p}.self_attn.o_proj.weight"))?.gemm(
        &o_in,
        &mut partial,
        seq_len,
        h,
        q_real_loc,
    )?;
    Ok(partial)
}

/// One rank's FFN sublayer partial: `normed2` -> partial `down_proj`
/// output `[seq, hidden]`, to be allreduced before the residual add.
fn ffn_partial(
    config: &ModelConfig,
    dims: &TpDims,
    w: &dyn TpWeights,
    normed2: &[f32],
    layer: usize,
    seq_len: usize,
) -> TpResult<Vec<f32>> {
    let h = config.hidden_size;
    let p = format!("model.layers.{layer}");
    // The rank's REAL intermediate range (round 28: the padded FFN window
    // is slicing arithmetic; gate/up rows and down columns are real-only,
    // so the FFN never computes pads — conservation stays exact).
    let inter_loc = dims.inter_real_loc;

    let mut gate = vec![0.0f32; seq_len * inter_loc];
    let mut up = vec![0.0f32; seq_len * inter_loc];
    need_proj(w, &format!("{p}.mlp.gate_proj.weight"))?
        .gemm(normed2, &mut gate, seq_len, inter_loc, h)?;
    need_proj(w, &format!("{p}.mlp.up_proj.weight"))?
        .gemm(normed2, &mut up, seq_len, inter_loc, h)?;
    // Activation dispatch (gemma's GeGLU mirrors the mono path's
    // elementwise gelu_f32 * up).
    match config.hidden_act {
        HiddenAct::SiluGate => {
            tempura_kernels::ggml::vec_llama::vec_silu_gate_inplace(&mut gate, &up)
        }
        HiddenAct::GeGLU => {
            for i in 0..gate.len() {
                gate[i] = tempura_kernels::ggml::ops_llama::gelu_f32(gate[i]) * up[i];
            }
        }
        _ => unreachable!("validated"),
    }

    let mut partial = vec![0.0f32; seq_len * h];
    need_proj(w, &format!("{p}.mlp.down_proj.weight"))?.gemm(
        &gate,
        &mut partial,
        seq_len,
        h,
        inter_loc,
    )?;
    Ok(partial)
}

fn rmsnorm_into(x: &[f32], weight: &[f32], out: &mut [f32], h: usize, eps: f32) -> TpResult<()> {
    CpuRMSNorm
        .forward_into(x, weight, out, h, eps)
        .map_err(|e| TpError(format!("rmsnorm: {e}")))
}

// -- the forwards -------------------------------------------------------------

/// Vocab-parallel embedding (round 25): each rank contributes a
/// `[seq, hidden]` block whose row `t` is its embedding row for token `t`
/// when the token falls in this rank's vocab range (zeros otherwise); the
/// ring allgather assembles every rank's block and each rank picks, per
/// token, the owning rank's row. COPY-GATHER — bit-exact by construction:
/// the assembly never sums (the zero-padded-allreduce alternative would
/// flip a `-0.0` embedding weight to `+0.0`).
fn embed_hidden(
    config: &ModelConfig,
    w: &dyn TpWeights,
    dims: &TpDims,
    ar: &dyn AllReduce,
    token_ids: &[u32],
) -> TpResult<Vec<f32>> {
    let h = config.hidden_size;
    let seq_len = token_ids.len();
    let embed = need_proj(w, "model.embed_tokens.weight")?; // [vocab_loc, h]
    let world = dims.world as usize;
    let mut gather_buf = vec![0.0f32; world * seq_len * h];
    let contrib = &mut gather_buf[..seq_len * h];
    for (t, &tok) in token_ids.iter().enumerate() {
        let tok = tok as usize;
        if tok >= dims.vocab_lo && tok < dims.vocab_lo + dims.vocab_loc {
            let local = tok - dims.vocab_lo;
            contrib[t * h..(t + 1) * h].copy_from_slice(&embed.row_f32(local, h));
        }
    }
    ar.allgather_in_place(&mut gather_buf)
        .map_err(|e| TpError(format!("allgather (embedding): {e:?}")))?;
    let mut hidden = vec![0.0f32; seq_len * h];
    for (t, &tok) in token_ids.iter().enumerate() {
        let owner = tok as usize / dims.vocab_loc;
        let base = owner * seq_len * h + t * h;
        hidden[t * h..(t + 1) * h].copy_from_slice(&gather_buf[base..base + h]);
    }
    // Gemma embedding scale (mono applies sqrt(hidden) right after the
    // lookup — same op, same place).
    if config.embedding_scale {
        let scale = (h as f32).sqrt();
        for v in &mut hidden {
            *v *= scale;
        }
    }
    Ok(hidden)
}

/// The world size this shard computes in (collective sizing).
fn token_world(dims: &TpDims) -> usize {
    dims.world as usize
}

fn final_normed_row(
    config: &ModelConfig,
    w: &dyn TpWeights,
    hidden: &[f32],
    seq_len: usize,
) -> TpResult<Vec<f32>> {
    let h = config.hidden_size;
    let final_norm_w = need_norm(w, "model.norm.weight")?;
    let mut normed = vec![0.0f32; h];
    rmsnorm_into(
        &hidden[(seq_len - 1) * h..seq_len * h],
        final_norm_w,
        &mut normed,
        h,
        config.layer_norm_eps,
    )?;
    Ok(normed)
}

/// Vocab-parallel lm_head (round 25): each rank computes ITS `vocab_loc`
/// logits rows (row-local dot products — identical to the full matmul's
/// rows), the allgather assembles the full row in rank order (copy, so
/// bit-exact vs the replicated lm_head), then the softcap applies to the
/// assembled row exactly as the mono forward does.
fn final_logits(
    config: &ModelConfig,
    w: &dyn TpWeights,
    dims: &TpDims,
    ar: &dyn AllReduce,
    hidden: &[f32],
    seq_len: usize,
) -> TpResult<Vec<f32>> {
    let h = config.hidden_size;
    let normed = final_normed_row(config, w, hidden, seq_len)?;
    let mut logits = vec![0.0f32; dims.vocab_loc];
    need_proj(w, "lm_head.weight")?.gemm(&normed, &mut logits, 1, dims.vocab_loc, h)?;
    // The gather assembles the PADDED row (world * vocab_loc = V'); the
    // pad tail is truncated away before returning — pad logits are never
    // read (round 27).
    let vocab_padded = token_world(dims) * dims.vocab_loc;
    logits.resize(vocab_padded, 0.0);
    ar.allgather_in_place(&mut logits)
        .map_err(|e| TpError(format!("allgather (lm_head): {e:?}")))?;
    crate::model::apply_final_logit_softcap(&mut logits, config.final_logit_softcapping);
    logits.truncate(config.vocab_size);
    Ok(logits)
}

/// The greedy-decode collective (round 25): each rank reduces its local
/// logits rows to ONE `(max, global idx)` pair — the argmax collective, a
/// tiny `2 * world`-element allgather (the idx rides the f32 buffer as raw
/// bits; the allgather is pure movement, so the round-trip is exact).
/// FIRST-MAX tie-break (lowest vocab index), matching the reference
/// argmax rule this module gates against. Saves the full-vocab gather of
/// [`final_logits`] — decode never materializes the assembled row.
fn greedy_argmax(
    config: &ModelConfig,
    w: &dyn TpWeights,
    dims: &TpDims,
    ar: &dyn AllReduce,
    hidden: &[f32],
    seq_len: usize,
) -> TpResult<u32> {
    let h = config.hidden_size;
    let normed = final_normed_row(config, w, hidden, seq_len)?;
    let mut local = vec![0.0f32; dims.vocab_loc];
    need_proj(w, "lm_head.weight")?.gemm(&normed, &mut local, 1, dims.vocab_loc, h)?;
    let mut best = f32::NEG_INFINITY;
    let mut best_idx = dims.vocab_lo;
    // Bound the scan to REAL rows: the tail rank's overflow rows are pads
    // whose logits are copies of the last real row (round 27).
    let real_loc = (dims.vocab_lo + dims.vocab_loc).min(config.vocab_size) - dims.vocab_lo;
    for (i, &v) in local[..real_loc].iter().enumerate() {
        if v > best {
            best = v;
            best_idx = dims.vocab_lo + i;
        }
    }
    let world = token_world(dims);
    let mut pairs = vec![0.0f32; 2 * world];
    pairs[0] = best;
    pairs[1] = f32::from_bits(best_idx as u32);
    ar.allgather_in_place(&mut pairs)
        .map_err(|e| TpError(format!("allgather (argmax): {e:?}")))?;
    let mut gmax = f32::NEG_INFINITY;
    let mut gidx = 0u32;
    for r in 0..world {
        let m = pairs[r * 2];
        let idx = pairs[r * 2 + 1].to_bits();
        if m > gmax || (m == gmax && idx < gidx) {
            gmax = m;
            gidx = idx;
        }
    }
    Ok(gidx)
}

/// The DISTRIBUTED sharded forward (one rank). `ar` is the ring bridge
/// (world==1: pass `&CpuAllReduce` — the loop is then the plain
/// single-shard path and matches the reference bit-exactly by
/// construction). The rank identity comes from `w`'s shard (the weights
/// were loaded for it).
pub fn forward_tp(
    config: &ModelConfig,
    w: &dyn TpWeights,
    session: &mut InferenceSession,
    ar: &dyn AllReduce,
    token_ids: &[u32],
) -> TpResult<Vec<f32>> {
    let dims = *w.dims();
    let hidden = forward_hidden_tp(config, w, &dims, session, ar, token_ids)?;
    final_logits(config, w, &dims, ar, &hidden, token_ids.len())
}

/// Greedy decode through the argmax collective (round 25): the layer loop
/// is identical; the head reduces to the token WITHOUT materializing the
/// assembled logits row (a `2 * world`-element gather instead of
/// `vocab`). First-max tie-break — gate against the reference's.
pub fn forward_tp_greedy(
    config: &ModelConfig,
    w: &dyn TpWeights,
    session: &mut InferenceSession,
    ar: &dyn AllReduce,
    token_ids: &[u32],
) -> TpResult<u32> {
    let dims = *w.dims();
    let hidden = forward_hidden_tp(config, w, &dims, session, ar, token_ids)?;
    greedy_argmax(config, w, &dims, ar, &hidden, token_ids.len())
}

/// The shared layer loop (embedding gather + sharded layers + session
/// advance) — the body under both the logits and greedy heads.
fn forward_hidden_tp(
    config: &ModelConfig,
    w: &dyn TpWeights,
    dims: &TpDims,
    session: &mut InferenceSession,
    ar: &dyn AllReduce,
    token_ids: &[u32],
) -> TpResult<Vec<f32>> {
    let rank = w.shard().rank;
    let h = config.hidden_size;
    let seq_len = token_ids.len();
    let mut hidden = embed_hidden(config, w, dims, ar, token_ids)?;
    let positions: Vec<u32> = (session.position..session.position + seq_len)
        .map(|p| p as u32)
        .collect();

    for layer in 0..config.num_layers {
        let p = format!("model.layers.{layer}");
        // attention sublayer
        let mut normed = vec![0.0f32; seq_len * h];
        rmsnorm_into(
            &hidden,
            need_norm(w, &format!("{p}.input_layernorm.weight"))?,
            &mut normed,
            h,
            config.layer_norm_eps,
        )?;
        let mut partial = attention_partial(
            config, dims, w, rank, session, &normed, layer, seq_len, &positions,
        )?;
        ar.sum_in_place(&mut partial)
            .map_err(|e| TpError(format!("allreduce (attn L{layer}): {e}")))?;
        for i in 0..hidden.len() {
            hidden[i] += partial[i];
        }

        // FFN sublayer
        let mut normed2 = vec![0.0f32; seq_len * h];
        rmsnorm_into(
            &hidden,
            need_norm(w, &format!("{p}.post_attention_layernorm.weight"))?,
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
    Ok(hidden)
}

/// The order-faithful REFERENCE forward (in-process oracle): runs each
/// rank's exact computation over pre-sliced shards (one session per rank,
/// local head counts) and combines the row-parallel partials with
/// `tp_ring::reference::ring_reference` — the ring's numerical spec. The
/// distributed ring matches this BIT-EXACTLY (gated by test + the fabric
/// gate); plain TP=1 does not (different summation order in the
/// row-parallel dot products).
pub fn forward_tp_reference<W: TpWeights>(
    config: &ModelConfig,
    shards: &[W],
    sessions: &mut [InferenceSession],
    token_ids: &[u32],
) -> TpResult<Vec<f32>> {
    let world = shards.len() as u32;
    assert_eq!(sessions.len(), world as usize);
    if world == 1 {
        let ar = tempura_kernels::allreduce::CpuAllReduce;
        return forward_tp(config, &shards[0], &mut sessions[0], &ar, token_ids);
    }
    // The shards' OWN dims (validated + rank-stamped at load) — NOT a
    // fresh validate: the quantized store raises inter_loc to the ggml
    // block size (round 28), and the reference must run the store's
    // EXACT shapes to stay the bit-exact oracle.
    let dims = *shards[0].dims();
    let h = config.hidden_size;
    let seq_len = token_ids.len();
    // Vocab-parallel tables: the reference ASSEMBLES the full tables from
    // the shards (rank-order concatenation of the row ranges — the same
    // copy the distributed allgather performs), then embeds and projects
    // against the assembled tables. The embedding lookup and the
    // per-row lm_head dot products are identical to the distributed
    // path's per-rank computations, so this stays the bit-exact oracle.
    let full_embed = concat_shard_table(shards, "model.embed_tokens.weight")?;
    let full_lm_head = concat_shard_table(shards, "lm_head.weight")?;
    let mut hidden = vec![0.0f32; seq_len * h];
    for (t, &tok) in token_ids.iter().enumerate() {
        let src = full_embed.row_f32(tok as usize, h);
        hidden[t * h..(t + 1) * h].copy_from_slice(&src);
    }
    if config.embedding_scale {
        let scale = (h as f32).sqrt();
        for v in &mut hidden {
            *v *= scale;
        }
    }
    let positions: Vec<u32> = (sessions[0].position..sessions[0].position + seq_len)
        .map(|p| p as u32)
        .collect();

    for layer in 0..config.num_layers {
        let p = format!("model.layers.{layer}");
        let mut normed = vec![0.0f32; seq_len * h];
        rmsnorm_into(
            &hidden,
            need_norm(&shards[0], &format!("{p}.input_layernorm.weight"))?,
            &mut normed,
            h,
            config.layer_norm_eps,
        )?;
        let mut partials = Vec::with_capacity(world as usize);
        for r in 0..world as usize {
            // each rank's OWN stamped dims (round 28: the real window
            // occupancy is rank-dependent — one shared dims would feed
            // the tail rank's narrower o/down k extents the wrong width)
            let rdims = *shards[r].dims();
            partials.push(attention_partial(
                config,
                &rdims,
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
            need_norm(&shards[0], &format!("{p}.post_attention_layernorm.weight"))?,
            &mut normed2,
            h,
            config.layer_norm_eps,
        )?;
        let mut partials = Vec::with_capacity(world as usize);
        for r in 0..world as usize {
            let rdims = *shards[r].dims();
            partials.push(ffn_partial(
                config, &rdims, &shards[r], &normed2, layer, seq_len,
            )?);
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
    let normed = final_normed_row(config, &shards[0], &hidden, seq_len)?;
    let mut logits = vec![0.0f32; config.vocab_size];
    // The concatenated table is the PADDED vocab (round 27): the pad tail
    // rows' dot products are computed into scratch and discarded —
    // identical to the distributed gather-then-truncate.
    let vocab_padded = world as usize * dims.vocab_loc;
    if vocab_padded != config.vocab_size {
        let mut padded = vec![0.0f32; vocab_padded];
        full_lm_head.gemm(&normed, &mut padded, 1, vocab_padded, h)?;
        padded.truncate(config.vocab_size);
        logits.copy_from_slice(&padded);
    } else {
        full_lm_head.gemm(&normed, &mut logits, 1, config.vocab_size, h)?;
    }
    crate::model::apply_final_logit_softcap(&mut logits, config.final_logit_softcapping);
    Ok(logits)
}

/// Rank-order concatenation of the shards' vocab-parallel row ranges —
/// the reference-side assembly of a sharded `[vocab, h]` table (the copy
/// the distributed allgather performs). Quantized shards concatenate at
/// the BYTE level: a row range of a quantized blob is a contiguous byte
/// range, so rank-order byte concatenation IS the full blob's row range
/// — the same copy the allgather performs on the wire.
fn concat_shard_table<W: TpWeights>(shards: &[W], name: &str) -> TpResult<ProjWeight> {
    let first = need_proj(&shards[0], name)?;
    match first.quant_meta() {
        Some((dtype, _)) => {
            let mut data = Vec::new();
            for s in shards {
                match need_proj(s, name)? {
                    ProjWeight::Quant { data: d, .. } => data.extend_from_slice(d),
                    ProjWeight::F32(_) => return err("mixed quant/f32 shards for {name}"),
                }
            }
            Ok(ProjWeight::Quant { dtype, data })
        }
        None => {
            let mut w = Vec::new();
            for s in shards {
                match need_proj(s, name)? {
                    ProjWeight::F32(v) => w.extend_from_slice(v),
                    ProjWeight::Quant { .. } => return err("mixed quant/f32 shards for {name}"),
                }
            }
            Ok(ProjWeight::F32(w))
        }
    }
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
            vocab_size: 32,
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

    fn random_full_weights(config: &ModelConfig, seed: u64) -> HashMap<String, Vec<f32>> {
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
        m.insert(
            "model.embed_tokens.weight".into(),
            rv(&mut rng, config.vocab_size * h),
        );
        m.insert("model.norm.weight".into(), vec![1.0; h]);
        m.insert("lm_head.weight".into(), rv(&mut rng, config.vocab_size * h));
        for l in 0..config.num_layers {
            let p = format!("model.layers.{l}");
            m.insert(format!("{p}.input_layernorm.weight"), vec![1.0; h]);
            m.insert(format!("{p}.post_attention_layernorm.weight"), vec![1.0; h]);
            if config.use_qk_norm {
                m.insert(
                    format!("{p}.self_attn.q_norm.weight"),
                    vec![1.0; config.head_dim],
                );
                m.insert(
                    format!("{p}.self_attn.k_norm.weight"),
                    vec![1.0; config.head_dim],
                );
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
        // max_elems covers the largest collective: the embedding gather
        // (world * max_seq * hidden) — bigger than the layer allreduce
        // (max_seq * hidden) and the lm_head/argmax gathers (vocab / 2).
        let max_elems = world as usize * 8 * config.hidden_size;
        let bridges = in_process_ring_bridges(world, max_elems, 16, 4);

        let token_steps: Vec<Vec<u32>> = vec![
            (0..5).map(|i| 3 + i * 11 % 30).collect(),
            vec![9],
            vec![17],
            (0..3).map(|i| 5 + i * 7).collect(),
        ];
        for (step, tokens) in token_steps.iter().enumerate() {
            let reference =
                forward_tp_reference(&config, &shards, &mut ref_sessions, tokens).unwrap();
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
        let mut config = llama_test_config(48, 6, 3, 96, 2, false);
        config.vocab_size = 48; // divisible by world 3 (vocab-parallel)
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
        let bridges =
            in_process_ring_bridges(world, world as usize * 8 * config.hidden_size, 16, 4);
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

    /// Round 27: a vocab NOT divisible by world (the norm — Qwen3's
    /// 151936 % 3 != 0) pads to V' = ceil(V/world)*world; the tail rank's
    /// overflow rows are pads whose logits are never read. TP=3 with
    /// vocab 50 (V' = 51, 1 pad row on rank 2) must stay bit-exact vs the
    /// reference AND greedy must never emit a pad index.
    #[test]
    fn tp3_padded_vocab_matches_reference_bit_exact() {
        let mut config = llama_test_config(48, 6, 3, 96, 2, false);
        config.vocab_size = 50; // NOT divisible by world 3
        let full = random_full_weights(&config, 13);
        let world = 3u32;
        let dims = validate_llama_class_tp(&config, world).unwrap();
        assert_eq!(dims.vocab_loc, 17); // ceil(51/3)
        assert_eq!(dims.vocab_pad, 1);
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
        let bridges =
            in_process_ring_bridges(world, world as usize * 8 * config.hidden_size, 16, 4);
        // tokens span all three ranks' row ranges incl. the last real row
        let tokens: Vec<u32> = vec![2, 17, 33, 49, 8, 25];
        let reference = forward_tp_reference(&config, &shards, &mut ref_sessions, &tokens).unwrap();
        assert_eq!(reference.len(), 50); // truncated to the REAL vocab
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
        // greedy over the padded shards never emits a pad index (>= 50)
        let mut greedy_sessions: Vec<InferenceSession> = (0..world)
            .map(|_| InferenceSession::new(&lcfg, crate::trace::TraceLevel::Off, 3))
            .collect();
        std::thread::scope(|s| {
            for ((w, sess), ar) in shards
                .iter()
                .zip(greedy_sessions.iter_mut())
                .zip(bridges.iter())
            {
                let tokens = tokens.clone();
                let config = &config;
                s.spawn(move || {
                    let g = forward_tp_greedy(config, w, sess, ar, &tokens).unwrap();
                    assert!(g < 50, "greedy emitted a pad index {g}");
                });
            }
        });
    }

    /// dot products split the k range) — pin the tolerance CLASS instead
    /// (the honest fallback comparison; the real-model number is recorded
    /// in the round's status entry).
    /// Plain TP=1 vs TP=2: NOT bit-exact by construction (the row-parallel
    /// partials sum in a different order) — tolerance-class comparison.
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
        let mut mono_session = InferenceSession::new(&config, crate::trace::TraceLevel::Off, 3);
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
        // n_heads 4 not divisible by 3
        assert!(validate_llama_class_tp(&ok, 3).is_err());
        // kv_heads 2 not divisible by 4
        assert!(validate_llama_class_tp(&ok, 4).is_err());

        let mut mqa = llama_test_config(64, 4, 4, 128, 2, false);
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

    /// The greedy ARGMAX COLLECTIVE (round 25): TP=2 through the
    /// in-process ring must return the FIRST-MAX token of the reference
    /// logits, across a prefill + decode chain (the tiny 2*world gather
    /// interleaved with the layer allreduces on one wire).
    #[test]
    fn tp2_greedy_argmax_collective_matches_reference() {
        let config = llama_test_config(64, 4, 2, 128, 3, true);
        let full = random_full_weights(&config, 23);
        let world = 2u32;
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
        let max_elems = world as usize * 8 * config.hidden_size;
        let bridges = in_process_ring_bridges(world, max_elems, 16, 4);

        let first_max = |logits: &[f32]| -> u32 {
            let mut best = f32::NEG_INFINITY;
            let mut idx = 0u32;
            for (i, &v) in logits.iter().enumerate() {
                if v > best {
                    best = v;
                    idx = i as u32;
                }
            }
            idx
        };

        let token_steps: Vec<Vec<u32>> =
            vec![(0..5).map(|i| 3 + i * 11 % 30).collect(), vec![9], vec![17]];
        for (step, tokens) in token_steps.iter().enumerate() {
            let ref_logits =
                forward_tp_reference(&config, &shards, &mut ref_sessions, tokens).unwrap();
            let expect = first_max(&ref_logits);
            let mut got = vec![0u32; world as usize];
            std::thread::scope(|s| {
                for (((w, sess), ar), out) in shards
                    .iter()
                    .zip(dist_sessions.iter_mut())
                    .zip(bridges.iter())
                    .zip(got.iter_mut())
                {
                    let tokens = tokens.clone();
                    let config = &config;
                    s.spawn(move || {
                        *out = forward_tp_greedy(config, w, sess, ar, &tokens).unwrap();
                    });
                }
            });
            for r in 0..world as usize {
                assert_eq!(
                    got[r], expect,
                    "step {step} rank {r}: greedy collective must be the reference first-max"
                );
            }
        }
    }

    /// VOCAB-PARALLEL ASSEMBLY IS COPY (round 25): the gathered embedding
    /// equals the full-table lookup, and the gathered lm_head row equals
    /// the full-table matmul row — BIT-EXACT (no summation anywhere in
    /// the assembly; this is the property that keeps the real-model TP
    /// gate fingerprint identical to the replicated-lm_head rounds).
    #[test]
    fn vocab_parallel_assembly_is_copy_exact() {
        let config = llama_test_config(64, 4, 2, 128, 2, false);
        let full = random_full_weights(&config, 29);
        let world = 2u32;
        let shards: Vec<ShardedWeights> = (0..world)
            .map(|r| ShardedWeights::from_full_map(&full, &config, TpShard::new(r, world)).unwrap())
            .collect();
        let dims = *shards[1].dims(); // rank 1's stamped vocab range
        let max_elems = world as usize * 8 * config.hidden_size;
        let bridges = in_process_ring_bridges(world, max_elems, 16, 4);

        // embedding: rank 1's gather vs the full-table lookup
        let tokens: Vec<u32> = (0..6).map(|i| 1 + i * 5).collect();
        let h = config.hidden_size;
        let mut expect = vec![0f32; tokens.len() * h];
        for (t, &tok) in tokens.iter().enumerate() {
            expect[t * h..(t + 1) * h].copy_from_slice(
                &full["model.embed_tokens.weight"][tok as usize * h..(tok as usize + 1) * h],
            );
        }
        // BOTH ranks must run the collective (a one-rank allgather
        // deadlocks by definition).
        let mut got = vec![Vec::new(), Vec::new()];
        std::thread::scope(|s| {
            for (((w, ar), out), r) in shards
                .iter()
                .zip(bridges.iter())
                .zip(got.iter_mut())
                .zip(0..world as usize)
            {
                let tokens = tokens.clone();
                let config = &config;
                let dims = *shards[r].dims();
                s.spawn(move || {
                    *out = embed_hidden(config, w, &dims, ar, &tokens).unwrap();
                });
            }
        });
        assert_eq!(
            got[1], expect,
            "embedding gather must be the full-table lookup"
        );
        assert_eq!(got[0], expect, "ranks agree (allgather property)");

        // lm_head: rank 1's gathered row vs the full-table matmul (through
        // the same final RMSNorm final_logits applies).
        let hidden: Vec<f32> = (0..h).map(|i| 0.01 * i as f32).collect();
        let mut normed = vec![0f32; h];
        rmsnorm_into(
            &hidden,
            &full["model.norm.weight"],
            &mut normed,
            h,
            config.layer_norm_eps,
        )
        .unwrap();
        let mut expect = vec![0f32; config.vocab_size];
        CpuMatMul
            .forward_b_transposed(
                &normed,
                &full["lm_head.weight"],
                &mut expect,
                1,
                config.vocab_size,
                h,
            )
            .unwrap();
        let mut got = vec![Vec::new(), Vec::new()];
        std::thread::scope(|s| {
            for (((w, ar), out), r) in shards
                .iter()
                .zip(bridges.iter())
                .zip(got.iter_mut())
                .zip(0..world as usize)
            {
                let config = &config;
                let dims = *shards[r].dims();
                let hidden = hidden.clone();
                s.spawn(move || {
                    *out = final_logits(config, w, &dims, ar, &hidden, 1).unwrap();
                });
            }
        });
        assert_eq!(
            got[1], expect,
            "lm_head gather must be the full-table matmul"
        );
        assert_eq!(got[0], expect, "ranks agree (allgather property)");
    }

    /// The QUANTIZED family (round 25): Q8_0-sharded TP=2 over the
    /// in-process ring vs the order-faithful reference — BIT-EXACT (the
    /// reference runs the same per-rank mul_mat_q calls). Column shards
    /// are byte-range slices, row shards per-row block gathers; the
    /// per-rank Q8 activation quantization tiles the k range in the same
    /// blocks as the full tensor, so the partials are exact slices of the
    /// mono dots. Also pinned: the class vs the mono `forward_quantized`
    /// (row-parallel block-sum split — tolerance, not bit-exact).
    #[test]
    fn tp2_quantized_q8_0_matches_ring_order_reference_bit_exact() {
        use tempura_kernels::ggml::blocks::BlockQ8_0;
        use tempura_kernels::ggml::quantize::quantize_row_q8_0;
        use tempura_kernels::ggml::GgmlType;

        let config = llama_test_config(64, 4, 2, 128, 2, true);
        let full = random_full_weights(&config, 31);

        let q8_0_bytes = |f32s: &[f32]| -> Vec<u8> {
            let nb = f32s.len() / 32;
            let mut blocks = vec![
                BlockQ8_0 {
                    d: 0,
                    qs: [0i8; 32]
                };
                nb
            ];
            quantize_row_q8_0(f32s, &mut blocks);
            let mut out = Vec::with_capacity(nb * 34);
            for b in &blocks {
                out.extend_from_slice(&b.d.to_le_bytes());
                for &q in &b.qs {
                    out.push(q as u8);
                }
            }
            out
        };

        let build_qw = || {
            let mut typed = HashMap::new();
            let mut f32_map = HashMap::new();
            f32_map.insert(
                "model.norm.weight".to_string(),
                full["model.norm.weight"].clone(),
            );
            for name in ["model.embed_tokens.weight", "lm_head.weight"] {
                typed.insert(name.to_string(), (GgmlType::Q8_0, q8_0_bytes(&full[name])));
            }
            for l in 0..config.num_layers {
                let p = format!("model.layers.{l}");
                f32_map.insert(
                    format!("{p}.input_layernorm.weight"),
                    full[&format!("{p}.input_layernorm.weight")].clone(),
                );
                f32_map.insert(
                    format!("{p}.post_attention_layernorm.weight"),
                    full[&format!("{p}.post_attention_layernorm.weight")].clone(),
                );
                if config.use_qk_norm {
                    f32_map.insert(
                        format!("{p}.self_attn.q_norm.weight"),
                        full[&format!("{p}.self_attn.q_norm.weight")].clone(),
                    );
                    f32_map.insert(
                        format!("{p}.self_attn.k_norm.weight"),
                        full[&format!("{p}.self_attn.k_norm.weight")].clone(),
                    );
                }
                for suffix in [
                    "self_attn.q_proj.weight",
                    "self_attn.k_proj.weight",
                    "self_attn.v_proj.weight",
                    "self_attn.o_proj.weight",
                    "mlp.gate_proj.weight",
                    "mlp.up_proj.weight",
                    "mlp.down_proj.weight",
                ] {
                    let name = format!("{p}.{suffix}");
                    typed.insert(name.clone(), (GgmlType::Q8_0, q8_0_bytes(&full[&name])));
                }
            }
            crate::weights::QuantizedWeights::new_typed(typed, f32_map)
        };
        let qw = build_qw();

        let world = 2u32;
        let dims = validate_llama_class_tp(&config, world).unwrap();
        let lcfg = local_config(&config, &dims, world);
        let shards: Vec<ShardedQuantWeights> = (0..world)
            .map(|r| ShardedQuantWeights::load(&qw, &config, TpShard::new(r, world)).unwrap())
            .collect();
        // the quant shards really are sub-model: projections + vocab
        // tables are half-size byte blobs
        let full_q_proj = q8_0_bytes(&full["model.layers.0.self_attn.q_proj.weight"]);
        let shard_q_proj = match shards[1].proj("model.layers.0.self_attn.q_proj.weight") {
            Some(ProjWeight::Quant { data, .. }) => data.len(),
            _ => panic!("expected quant shard"),
        };
        assert_eq!(shard_q_proj, full_q_proj.len() / 2);

        let mut ref_sessions: Vec<InferenceSession> = (0..world)
            .map(|_| InferenceSession::new(&lcfg, crate::trace::TraceLevel::Off, 1))
            .collect();
        let mut dist_sessions: Vec<InferenceSession> = (0..world)
            .map(|_| InferenceSession::new(&lcfg, crate::trace::TraceLevel::Off, 2))
            .collect();
        let max_elems = world as usize * 8 * config.hidden_size;
        let bridges = in_process_ring_bridges(world, max_elems, 16, 4);

        let token_steps: Vec<Vec<u32>> =
            vec![(0..5).map(|i| 3 + i * 11 % 30).collect(), vec![9], vec![17]];
        for (step, tokens) in token_steps.iter().enumerate() {
            let reference =
                forward_tp_reference(&config, &shards, &mut ref_sessions, tokens).unwrap();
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
                assert_eq!(
                    dist[r], reference,
                    "step {step} rank {r}: quantized TP=2 must be bit-exact vs the reference"
                );
            }
            assert_eq!(dist[0], dist[1], "step {step}: ranks disagree");
        }

        // Class vs TP=1 through the SAME quantized path (the honest
        // apples-to-apples: `forward_quantized` runs different norm/
        // attention kernel families, so it is not a sharding gate). The
        // row-parallel k split changes only the f32 partial-sum order —
        // tolerance class, tiny.
        let tokens: Vec<u32> = (0..6).map(|i| 1 + i * 3).collect();
        let mut ref_sessions: Vec<InferenceSession> = (0..world)
            .map(|_| InferenceSession::new(&lcfg, crate::trace::TraceLevel::Off, 1))
            .collect();
        let tp2 = forward_tp_reference(&config, &shards, &mut ref_sessions, &tokens).unwrap();
        let shard1 = ShardedQuantWeights::load(&qw, &config, TpShard::new(0, 1)).unwrap();
        let mut s1 = InferenceSession::new(&config, crate::trace::TraceLevel::Off, 4);
        let ar1 = tempura_kernels::allreduce::CpuAllReduce;
        let tp1 = forward_tp(&config, &shard1, &mut s1, &ar1, &tokens).unwrap();
        let mut max_abs = 0f32;
        for (a, b) in tp2.iter().zip(tp1.iter()) {
            max_abs = max_abs.max((a - b).abs());
        }
        assert!(
            max_abs < 1e-3,
            "quantized TP=2 vs TP=1 (same path) exceeded the sum-order class: {max_abs}"
        );
    }

    /// The GEMMA-3 family (round 25): offset-RMSNorm (stored as 1+w),
    /// embedding scale, 5:1 sliding/global interleave (windowed attention
    /// per layer, per-layer rope theta), and MQA KV REPLICATION
    /// (n_kv_heads == 1 < world: full k/v on every rank, q/o still
    /// sharded). TP=2 bit-exact vs the order-faithful reference, with a
    /// decode chain long enough to cross the sliding window.
    #[test]
    fn tp2_gemma3_quirks_mqa_replication_bit_exact() {
        let mut config = llama_test_config(64, 4, 1, 128, 3, false);
        config.architecture = Architecture::Gemma;
        config.hidden_act = HiddenAct::GeGLU;
        config.rmsnorm_offset = true;
        config.embedding_scale = true;
        config.sliding_window = Some(4);
        config.sliding_window_pattern = Some(3); // 5:1-ish interleave
        config.rope_theta_swa = Some(10000.0);
        let full = random_full_weights(&config, 37);

        let world = 2u32;
        let dims = validate_llama_class_tp(&config, world).unwrap();
        assert!(dims.kv_replicated);
        assert_eq!(dims.kv_heads_loc, 1);
        assert_eq!(dims.kv_loc, config.num_kv_heads * config.head_dim);
        let lcfg = local_config(&config, &dims, world);
        assert_eq!(lcfg.num_kv_heads, 1);
        let shards: Vec<ShardedWeights> = (0..world)
            .map(|r| ShardedWeights::from_full_map(&full, &config, TpShard::new(r, world)).unwrap())
            .collect();

        let mut ref_sessions: Vec<InferenceSession> = (0..world)
            .map(|_| InferenceSession::new(&lcfg, crate::trace::TraceLevel::Off, 1))
            .collect();
        let mut dist_sessions: Vec<InferenceSession> = (0..world)
            .map(|_| InferenceSession::new(&lcfg, crate::trace::TraceLevel::Off, 2))
            .collect();
        let max_elems = world as usize * 12 * config.hidden_size;
        let bridges = in_process_ring_bridges(world, max_elems, 16, 4);

        let token_steps: Vec<Vec<u32>> = vec![
            (0..5).map(|i| 3 + i * 11 % 30).collect(),
            vec![9],
            vec![17],
            vec![4],
            vec![28],
            vec![11],
        ];
        for (step, tokens) in token_steps.iter().enumerate() {
            let reference =
                forward_tp_reference(&config, &shards, &mut ref_sessions, tokens).unwrap();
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
                assert_eq!(
                    dist[r], reference,
                    "step {step} rank {r}: gemma TP=2 must be bit-exact vs the reference"
                );
            }
        }

        // validation: non-MQA sub-world replication is rejected
        let mut mqa2 = llama_test_config(64, 4, 2, 128, 2, false);
        mqa2.architecture = Architecture::Gemma;
        mqa2.rmsnorm_offset = true;
        mqa2.embedding_scale = true;
        assert!(
            validate_llama_class_tp(&mqa2, 4).is_err(),
            "n_kv=2 < world=4 must reject"
        );
        // llama-class quirks stay rejected on the Llama arch
        let mut bad = llama_test_config(64, 4, 2, 128, 2, false);
        bad.rmsnorm_offset = true;
        assert!(validate_llama_class_tp(&bad, 2).is_err());
        bad.rmsnorm_offset = false;
        bad.sliding_window = Some(64);
        assert!(validate_llama_class_tp(&bad, 2).is_err());
    }

    /// Round 28: HEAD PADDING — the 32B head shape (group 8... scaled to
    /// group 2: 16 q / 8 kv at world 3 -> padded windows 6 q / 3 kv,
    /// q_pad 2, kv_pad 1) validates; the ramparts (fractional group,
    /// pad-only ranks) fail loudly.
    #[test]
    fn validation_accepts_padded_heads_and_rejects_bad_ones() {
        // the 32B class: H=16, KV=8 (group 2), world 3
        let mut ok = llama_test_config(256, 16, 8, 100, 2, false);
        ok.vocab_size = 50;
        let d = validate_llama_class_tp(&ok, 3).unwrap();
        assert_eq!(d.heads_loc, 6); // group 2 * ceil(8/3)=3
        assert_eq!(d.kv_heads_loc, 3);
        assert_eq!(d.q_pad, 2); // 18 - 16
        assert_eq!(d.kv_pad, 1); // 9 - 8
        assert_eq!(d.inter_loc, 34); // ceil(100/3)
        assert_eq!(d.inter_pad, 2);
        assert_eq!(d.world, 3);
        // the real Qwen3-32B shape: hidden 5120, 64/8 heads, EXPLICIT
        // head_dim 128 (q_proj is 8192-wide — head_dim != hidden/heads)
        let mut q32 = llama_test_config(5120, 64, 8, 10240, 2, true);
        q32.head_dim = 128;
        let d32 = validate_llama_class_tp(&q32, 3).unwrap();
        assert_eq!((d32.heads_loc, d32.kv_heads_loc), (24, 3));
        assert_eq!((d32.q_pad, d32.kv_pad, d32.inter_pad), (8, 1, 2));
        assert_eq!(d32.q_loc, 3072);
        // fractional group is rejected
        let mut bad = llama_test_config(72, 18, 4, 96, 2, false);
        bad.vocab_size = 48;
        assert!(
            validate_llama_class_tp(&bad, 3).is_err(),
            "18/4 group must reject"
        );
        // pad-only rank (H=4 kv=1 world 3: rank 2's window starts at 4)
        let small = llama_test_config(64, 4, 1, 96, 2, false);
        assert_eq!(validate_llama_class_tp(&small, 3).unwrap().heads_loc, 2);
        let full = random_full_weights(&small, 3);
        assert!(
            ShardedWeights::from_full_map(&full, &small, TpShard::new(2, 3)).is_err(),
            "pad-only rank must fail at load"
        );
        assert!(ShardedWeights::from_full_map(&full, &small, TpShard::new(1, 3)).is_ok());
    }

    /// Round 28 gate (a): the PADDED window grid preserves the real-head
    /// computation BIT-EXACTLY and stays finite. Rank 2's padded shard
    /// (its window carries pad head slots as zero rows) computes its
    /// attention + FFN partials over a hand-built UNPADDED twin (real-only
    /// slices, real-sized dims, real-sized session cache) — outputs must
    /// be bit-identical. Also pins the zero-input attention class: the
    /// padded grid's finite outputs (all-zero q rows -> uniform softmax
    /// over the zero pad kv rows: NO NaN anywhere).
    #[test]
    fn padded_head_grid_matches_unpadded_bit_exact() {
        let mut config = llama_test_config(256, 16, 8, 100, 2, true);
        config.vocab_size = 50;
        let full = random_full_weights(&config, 41);
        let h = config.hidden_size;
        let hd = config.head_dim;

        let world = 3u32;
        let dims = validate_llama_class_tp(&config, world).unwrap();
        let shard = ShardedWeights::from_full_map(&full, &config, TpShard::new(2, world)).unwrap();
        let pd = *shard.dims();
        assert_eq!(
            (pd.heads_real_loc, pd.kv_heads_real_loc, pd.inter_real_loc),
            (4, 2, 32)
        );

        // the synthesized pad rows are EXACT zeros (q window: 6 heads,
        // real 4; kv window: 3 heads, real 2)
        for suffix in [
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
        ] {
            let w = match shard.proj(&format!("model.layers.0.{suffix}")) {
                Some(ProjWeight::F32(w)) => w,
                _ => panic!("expected f32 shard"),
            };
            let (loc, real) = if suffix.contains('q') {
                (dims.q_loc, pd.heads_real_loc * hd)
            } else {
                (dims.kv_loc, pd.kv_heads_real_loc * hd)
            };
            assert_eq!(w.len(), loc * h);
            assert!(
                w[real * h..].iter().all(|&x| x == 0.0),
                "{suffix}: pad rows must be exact zeros"
            );
        }

        // the UNPADDED twin: real-only q/k/v rows, real-only o/gate/up/down
        // slices, real-sized dims. Built from the same full map — the real
        // bytes are identical by construction.
        let r = 2usize;
        let q_row_lo = r * dims.q_loc;
        let kv_row_lo = r * dims.kv_loc;
        let o_col_lo = r * dims.q_loc;
        let inter_row_lo = r * dims.inter_loc;
        let mut um = HashMap::new();
        um.insert(
            "model.layers.0.input_layernorm.weight".to_string(),
            ProjWeight::F32(full["model.layers.0.input_layernorm.weight"].clone()),
        );
        {
            let p = "model.layers.0";
            let qfull = &full[&format!("{p}.self_attn.q_proj.weight")];
            um.insert(
                format!("{p}.self_attn.q_proj.weight"),
                ProjWeight::F32(qfull[q_row_lo * h..(q_row_lo + 4 * hd) * h].to_vec()),
            );
            for suffix in ["self_attn.k_proj.weight", "self_attn.v_proj.weight"] {
                let kf = &full[&format!("{p}.{suffix}")];
                um.insert(
                    format!("{p}.{suffix}"),
                    ProjWeight::F32(kf[kv_row_lo * h..(kv_row_lo + 2 * hd) * h].to_vec()),
                );
            }
            let of = &full[&format!("{p}.self_attn.o_proj.weight")];
            um.insert(
                format!("{p}.self_attn.o_proj.weight"),
                ProjWeight::F32(shard_cols_range(of, h, o_col_lo, 4 * hd)),
            );
            for suffix in ["mlp.gate_proj.weight", "mlp.up_proj.weight"] {
                let gf = &full[&format!("{p}.{suffix}")];
                um.insert(
                    format!("{p}.{suffix}"),
                    ProjWeight::F32(gf[inter_row_lo * h..(inter_row_lo + 32) * h].to_vec()),
                );
            }
            let df = &full[&format!("{p}.mlp.down_proj.weight")];
            um.insert(
                format!("{p}.mlp.down_proj.weight"),
                ProjWeight::F32(shard_cols_range(
                    df,
                    config.intermediate_size,
                    inter_row_lo,
                    32,
                )),
            );
            if config.use_qk_norm {
                um.insert(
                    format!("{p}.self_attn.q_norm.weight"),
                    ProjWeight::F32(full[&format!("{p}.self_attn.q_norm.weight")].clone()),
                );
                um.insert(
                    format!("{p}.self_attn.k_norm.weight"),
                    ProjWeight::F32(full[&format!("{p}.self_attn.k_norm.weight")].clone()),
                );
            }
        }
        struct Unpadded {
            map: HashMap<String, ProjWeight>,
            dims: TpDims,
            shard: TpShard,
        }
        impl TpWeights for Unpadded {
            fn dims(&self) -> &TpDims {
                &self.dims
            }
            fn shard(&self) -> TpShard {
                self.shard
            }
            fn norm(&self, name: &str) -> Option<&[f32]> {
                match self.map.get(name) {
                    Some(ProjWeight::F32(w)) => Some(w.as_slice()),
                    _ => None,
                }
            }
            fn proj(&self, name: &str) -> Option<&ProjWeight> {
                self.map.get(name)
            }
            fn weight_bytes(&self) -> usize {
                0
            }
        }
        let mut ud = pd;
        ud.heads_loc = pd.heads_real_loc;
        ud.kv_heads_loc = pd.kv_heads_real_loc;
        ud.q_loc = ud.heads_loc * hd;
        ud.kv_loc = ud.kv_heads_loc * hd;
        ud.inter_loc = pd.inter_real_loc;
        ud.heads_real_loc = ud.heads_loc;
        ud.kv_heads_real_loc = ud.kv_heads_loc;
        ud.inter_real_loc = ud.inter_loc;
        ud.q_pad = 0;
        ud.kv_pad = 0;
        ud.inter_pad = 0;
        let unpadded = Unpadded {
            map: um,
            dims: ud,
            shard: TpShard::new(2, world),
        };

        // padded session (envelope: 3 kv heads) vs unpadded (2)
        let lcfg_p = local_config(&config, &pd, world);
        let lcfg_u = local_config(&config, &ud, world);
        assert_eq!(lcfg_p.num_kv_heads, 3);
        assert_eq!(lcfg_u.num_kv_heads, 2);
        let mut sess_p = InferenceSession::new(&lcfg_p, crate::trace::TraceLevel::Off, 1);
        let mut sess_u = InferenceSession::new(&lcfg_u, crate::trace::TraceLevel::Off, 1);

        let seq = 5;
        let normed: Vec<f32> = (0..seq * h)
            .map(|i| 0.02 * (i as f32 % 17.0) - 0.1)
            .collect();
        let positions: Vec<u32> = (0..seq as u32).collect();
        let partial_p = attention_partial(
            &config,
            &pd,
            &shard,
            2,
            &mut sess_p,
            &normed,
            0,
            seq,
            &positions,
        )
        .unwrap();
        let partial_u = attention_partial(
            &config,
            &ud,
            &unpadded,
            2,
            &mut sess_u,
            &normed,
            0,
            seq,
            &positions,
        )
        .unwrap();
        assert!(
            partial_p.iter().all(|x| x.is_finite()),
            "NaN class in the padded grid"
        );
        assert_eq!(
            partial_p, partial_u,
            "padded-grid o_proj partial must be bit-exact vs the unpadded per-rank forward"
        );

        // second step (decode shape, cache readback through the envelope)
        let one: Vec<f32> = (0..h).map(|i| 0.01 * i as f32).collect();
        let pos1 = [seq as u32];
        let partial_p =
            attention_partial(&config, &pd, &shard, 2, &mut sess_p, &one, 0, 1, &pos1).unwrap();
        let partial_u =
            attention_partial(&config, &ud, &unpadded, 2, &mut sess_u, &one, 0, 1, &pos1).unwrap();
        assert!(partial_p.iter().all(|x| x.is_finite()));
        assert_eq!(
            partial_p, partial_u,
            "decode step: padded must be bit-exact"
        );

        // FFN: the padded store's gate/up rows are real-only, so the
        // partials match trivially — pin it anyway (the invariant that
        // NOTHING in the FFN computes pads).
        let normed2: Vec<f32> = (0..3 * h).map(|i| 0.03 * (i % 19) as f32).collect();
        let ffn_p = ffn_partial(&config, &pd, &shard, &normed2, 0, 3).unwrap();
        let ffn_u = ffn_partial(&config, &ud, &unpadded, &normed2, 0, 3).unwrap();
        assert!(ffn_p.iter().all(|x| x.is_finite()));
        assert_eq!(ffn_p, ffn_u);
    }

    /// Round 28 gate (b): a deliberately NON-DIVISIBLE head count at
    /// world 3 — the 32B class scaled down (16 q / 8 kv, inter 100,
    /// vocab 50 — nothing divides by 3). The distributed TP=3 forward
    /// over the in-process ring must be BIT-EXACT vs the order-faithful
    /// reference (prefill + decode + multi-turn), greedy included.
    #[test]
    fn tp3_padded_heads_matches_reference_bit_exact() {
        let mut config = llama_test_config(256, 16, 8, 100, 2, true);
        config.vocab_size = 50;
        let full = random_full_weights(&config, 43);
        let world = 3u32;
        let dims = validate_llama_class_tp(&config, world).unwrap();
        assert_eq!((dims.q_pad, dims.kv_pad, dims.inter_pad), (2, 1, 2));
        let lcfg = local_config(&config, &dims, world);
        let shards: Vec<ShardedWeights> = (0..world)
            .map(|r| ShardedWeights::from_full_map(&full, &config, TpShard::new(r, world)).unwrap())
            .collect();
        // window conservation: the ranks' real head ranges tile the
        // model's real heads exactly
        let real_sum: usize = shards.iter().map(|s| s.dims().heads_real_loc).sum();
        assert_eq!(real_sum, config.num_attention_heads);
        let kv_sum: usize = shards.iter().map(|s| s.dims().kv_heads_real_loc).sum();
        assert_eq!(kv_sum, config.num_kv_heads);
        let inter_sum: usize = shards.iter().map(|s| s.dims().inter_real_loc).sum();
        assert_eq!(inter_sum, config.intermediate_size);

        let mut ref_sessions: Vec<InferenceSession> = (0..world)
            .map(|_| InferenceSession::new(&lcfg, crate::trace::TraceLevel::Off, 1))
            .collect();
        let mut dist_sessions: Vec<InferenceSession> = (0..world)
            .map(|_| InferenceSession::new(&lcfg, crate::trace::TraceLevel::Off, 2))
            .collect();
        let bridges =
            in_process_ring_bridges(world, world as usize * 8 * config.hidden_size, 16, 4);

        let token_steps: Vec<Vec<u32>> = vec![
            (0..6).map(|i| 3 + i * 7 % 47).collect(),
            vec![9],
            vec![21],
            (0..3).map(|i| 5 + i * 11).collect(),
        ];
        for (step, tokens) in token_steps.iter().enumerate() {
            let reference =
                forward_tp_reference(&config, &shards, &mut ref_sessions, tokens).unwrap();
            assert!(
                reference.iter().all(|x| x.is_finite()),
                "NaN in the padded TP=3 forward"
            );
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
                assert_eq!(
                    dist[r], reference,
                    "step {step} rank {r}: padded TP=3 must be bit-exact vs the reference"
                );
            }
        }

        // greedy chain (the argmax collective over the padded shards)
        let first_max = |l: &[f32]| -> u32 {
            let mut best = f32::NEG_INFINITY;
            let mut idx = 0u32;
            for (i, &v) in l.iter().enumerate() {
                if v > best {
                    best = v;
                    idx = i as u32;
                }
            }
            idx
        };
        let mut greedy_sessions: Vec<InferenceSession> = (0..world)
            .map(|_| InferenceSession::new(&lcfg, crate::trace::TraceLevel::Off, 3))
            .collect();
        let mut ref_sessions: Vec<InferenceSession> = (0..world)
            .map(|_| InferenceSession::new(&lcfg, crate::trace::TraceLevel::Off, 1))
            .collect();
        let mut last = 5u32;
        for step in 0..4 {
            let tokens: Vec<u32> = if step == 0 {
                (0..4).map(|i| 3 + i * 13).collect()
            } else {
                vec![last]
            };
            let expect = first_max(
                &forward_tp_reference(&config, &shards, &mut ref_sessions, &tokens).unwrap(),
            );
            let mut got = vec![0u32; world as usize];
            std::thread::scope(|s| {
                for (((w, sess), ar), out) in shards
                    .iter()
                    .zip(greedy_sessions.iter_mut())
                    .zip(bridges.iter())
                    .zip(got.iter_mut())
                {
                    let tokens = tokens.clone();
                    let config = &config;
                    s.spawn(move || {
                        *out = forward_tp_greedy(config, w, sess, ar, &tokens).unwrap();
                    });
                }
            });
            for r in 0..world as usize {
                assert_eq!(got[r], expect, "greedy step {step} rank {r}");
            }
            last = expect;
        }
    }

    /// Round 28 (quantized): the padded family through the ggml-typed
    /// path — Q8_0 shards at world 3 with non-divisible heads AND the
    /// FFN window raised to the Q8_0 block size (inter 160 -> windows of
    /// 64, real 64/64/32). BIT-EXACT vs the reference (which runs the
    /// store's raised dims), pinning the block-alignment divergence of
    /// the quant store from the canonical f32 windows.
    #[test]
    fn tp3_padded_heads_quantized_q8_0_matches_reference_bit_exact() {
        use tempura_kernels::ggml::blocks::BlockQ8_0;
        use tempura_kernels::ggml::quantize::quantize_row_q8_0;
        use tempura_kernels::ggml::GgmlType;

        let mut config = llama_test_config(256, 16, 8, 160, 2, true);
        config.vocab_size = 50;
        let full = random_full_weights(&config, 47);

        let q8_0_bytes = |f32s: &[f32]| -> Vec<u8> {
            let nb = f32s.len() / 32;
            let mut blocks = vec![
                BlockQ8_0 {
                    d: 0,
                    qs: [0i8; 32]
                };
                nb
            ];
            quantize_row_q8_0(f32s, &mut blocks);
            let mut out = Vec::with_capacity(nb * 34);
            for b in &blocks {
                out.extend_from_slice(&b.d.to_le_bytes());
                for &q in &b.qs {
                    out.push(q as u8);
                }
            }
            out
        };

        let mut typed = HashMap::new();
        let mut f32_map = HashMap::new();
        f32_map.insert(
            "model.norm.weight".to_string(),
            full["model.norm.weight"].clone(),
        );
        for name in ["model.embed_tokens.weight", "lm_head.weight"] {
            typed.insert(name.to_string(), (GgmlType::Q8_0, q8_0_bytes(&full[name])));
        }
        for l in 0..config.num_layers {
            let p = format!("model.layers.{l}");
            for suffix in ["input_layernorm.weight", "post_attention_layernorm.weight"] {
                f32_map.insert(
                    format!("{p}.{suffix}"),
                    full[&format!("{p}.{suffix}")].clone(),
                );
            }
            if config.use_qk_norm {
                f32_map.insert(
                    format!("{p}.self_attn.q_norm.weight"),
                    full[&format!("{p}.self_attn.q_norm.weight")].clone(),
                );
                f32_map.insert(
                    format!("{p}.self_attn.k_norm.weight"),
                    full[&format!("{p}.self_attn.k_norm.weight")].clone(),
                );
            }
            for suffix in [
                "self_attn.q_proj.weight",
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
                "self_attn.o_proj.weight",
                "mlp.gate_proj.weight",
                "mlp.up_proj.weight",
                "mlp.down_proj.weight",
            ] {
                let name = format!("{p}.{suffix}");
                typed.insert(name.clone(), (GgmlType::Q8_0, q8_0_bytes(&full[&name])));
            }
        }
        let qw = crate::weights::QuantizedWeights::new_typed(typed, f32_map);

        let world = 3u32;
        let dims = validate_llama_class_tp(&config, world).unwrap();
        assert_eq!(dims.inter_loc, 54); // canonical f32 window
        let shards: Vec<ShardedQuantWeights> = (0..world)
            .map(|r| ShardedQuantWeights::load(&qw, &config, TpShard::new(r, world)).unwrap())
            .collect();
        // the quant store raised the FFN window to the Q8_0 block size
        let sd = *shards[0].dims();
        assert_eq!(sd.inter_loc, 64); // ceil(54/32)*32
        assert_eq!(sd.inter_pad, 32); // 192 - 160
        assert_eq!(sd.inter_real_loc, 64);
        assert_eq!(shards[2].dims().inter_real_loc, 32);
        // padded q/k/v windows: rank 2's pad rows are zero BYTES
        let q = match shards[2].proj("model.layers.0.self_attn.q_proj.weight") {
            Some(ProjWeight::Quant { data, .. }) => data,
            _ => panic!("expected quant shard"),
        };
        let row = config.hidden_size / 32 * 34;
        assert_eq!(q.len(), dims.q_loc * row);
        let real_q_rows = shards[2].dims().heads_real_loc * config.head_dim;
        assert!(q[real_q_rows * row..].iter().all(|&b| b == 0));

        let lcfg = local_config(&config, &sd, world);
        let mut ref_sessions: Vec<InferenceSession> = (0..world)
            .map(|_| InferenceSession::new(&lcfg, crate::trace::TraceLevel::Off, 1))
            .collect();
        let mut dist_sessions: Vec<InferenceSession> = (0..world)
            .map(|_| InferenceSession::new(&lcfg, crate::trace::TraceLevel::Off, 2))
            .collect();
        let bridges =
            in_process_ring_bridges(world, world as usize * 8 * config.hidden_size, 16, 4);
        let token_steps: Vec<Vec<u32>> =
            vec![(0..5).map(|i| 3 + i * 11 % 47).collect(), vec![9], vec![17]];
        for (step, tokens) in token_steps.iter().enumerate() {
            let reference =
                forward_tp_reference(&config, &shards, &mut ref_sessions, tokens).unwrap();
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
                assert_eq!(
                    dist[r], reference,
                    "step {step} rank {r}: padded quantized TP=3 must be bit-exact vs the reference"
                );
            }
            assert!(dist[0].iter().all(|x| x.is_finite()));
        }
    }
}

/// Round 28: the head-padding window schedule is pure integer arithmetic
/// (the fixed-dims + no-symbolic-heap class). Bounded Kani harnesses for
/// `real_count` and the group-preserving window construction.
#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// The real occupancy of a padded window (the pure `real_extent`
    /// core — `real_count`'s error arm builds a symbolic String, the
    /// documented out-of-class heap shape): no panics, real in
    /// [1, loc], prefix containment (lo + real <= dim), and pad-only
    /// (lo >= dim) is None exactly. Mirrors the Verus
    /// padded_real_range lemma.
    #[kani::proof]
    fn real_count_bounded_prefix() {
        let dim: usize = kani::any();
        let loc: usize = kani::any();
        let rank: usize = kani::any();
        kani::assume(dim >= 1 && dim <= 512);
        kani::assume(loc >= 1 && loc <= 256);
        kani::assume(rank <= 7);
        kani::assume(rank * loc <= 512);
        match real_extent(dim, loc, rank) {
            Some(real) => {
                let lo = rank * loc;
                assert!(lo < dim);
                assert!(real >= 1 && real <= loc);
                assert!(lo + real <= dim);
            }
            None => {
                assert!(rank * loc >= dim);
            }
        }
    }

    /// The group-preserving construction (kv_loc = ceil(KV/world),
    /// heads_loc = group * kv_loc): windows cover the real heads, the
    /// padded count is a world-multiple, distinct ranks' windows are
    /// disjoint, and rank 0 is never pad-only.
    #[kani::proof]
    fn padded_window_construction_bounded() {
        let kv: usize = kani::any();
        let group: usize = kani::any();
        let world: usize = kani::any();
        kani::assume(kv >= 1 && kv <= 32);
        kani::assume(group >= 1 && group <= 8);
        kani::assume(world >= 2 && world <= 8);
        let h = group * kv;
        let kv_loc = kv.div_ceil(world);
        let heads_loc = group * kv_loc;
        assert!(heads_loc * world >= h);
        assert!(kv_loc * world >= kv);
        // the global pad is the group-granular window slack:
        // w*ceil(kv/w) - kv <= w-1, so the pad <= group*(world-1)
        // (it can EXCEED one window when kv rounds up hard — the
        // engine handles that via the per-rank stamp: pad-only ranks
        // reject at load, real ranks pass the GQA landing check)
        assert!(heads_loc * world - h <= group * (world - 1));
        let r1: usize = kani::any();
        let r2: usize = kani::any();
        kani::assume(r1 < world && r2 < world && r1 != r2);
        assert!(
            r1 * heads_loc + heads_loc <= r2 * heads_loc
                || r2 * heads_loc + heads_loc <= r1 * heads_loc
        );
        assert!(real_extent(h, heads_loc, 0) == Some(heads_loc));
    }

    /// ROUND 30 (composed TP+EP) — the STAMP over the EMPTY attention
    /// window (the composed-only relaxation: KV < world leaves a rank
    /// with no attention work). PURE math only ([`composed_windows`] +
    /// [`real_extent`]) — the full validate's format!-String error arms
    /// are the documented out-of-class heap shape (the round-28
    /// `real_count` precedent). Head geometry pinned to the 35B's 16/2
    /// (kv < world 3 gives the empty window on rank 2 exactly),
    /// symbolic rank + symbolic small geometries.
    #[kani::proof]
    fn composed_stamp_empty_window_legal() {
        let n_heads: usize = kani::any();
        let n_kv: usize = kani::any();
        kani::assume(n_kv >= 1 && n_kv <= 8);
        kani::assume(n_heads == 8 * n_kv); // integral GQA group, the 35B class at kv=2
        let rank: usize = kani::any();
        // CONCRETE world sweep (a symbolic trip count on the conservation
        // loop is the same fold wall; unrolled per-world here)
        for world in [2usize, 3, 4, 5] {
            kani::assume(rank < world);
            let (heads_loc, kv_heads_loc) = composed_windows(n_heads, n_kv, world);
            let group = heads_loc / kv_heads_loc;
            // the group-preserving construction holds at every world
            assert!(heads_loc % kv_heads_loc == 0);
            assert!(heads_loc * world >= n_heads);
            assert!(kv_heads_loc * world >= n_kv);
            assert!(heads_loc * world - n_heads <= group * (world - 1));
            let heads_real = real_extent(n_heads, heads_loc, rank).unwrap_or(0);
            let kv_real = real_extent(n_kv, kv_heads_loc, rank).unwrap_or(0);
            let lo = rank * heads_loc;
            if lo >= n_heads {
                // the EMPTY window (the 35B's rank 2 at world 3)
                assert_eq!(heads_real, 0);
                assert_eq!(kv_real, 0);
            } else {
                assert!(heads_real >= 1 && heads_real <= heads_loc);
                assert!(kv_real >= 1 && kv_real <= kv_heads_loc);
                // the GQA landing: real q heads fit the real kv window
                assert!(heads_real.div_ceil(group) <= kv_real);
            }
            // window conservation: the per-rank real extents sum to the dims
            let mut h_total = 0usize;
            let mut kv_total = 0usize;
            for rr in 0..world {
                h_total += real_extent(n_heads, heads_loc, rr).unwrap_or(0);
                kv_total += real_extent(n_kv, kv_heads_loc, rr).unwrap_or(0);
            }
            assert_eq!(h_total, n_heads);
            assert_eq!(kv_total, n_kv);
        }
    }

    /// ROUND 30 — the composed vocab window (padded uniform split:
    /// V' = ceil(V/w)*w): uniform vocab_loc, per-rank real prefix,
    /// real-row conservation across ranks, pads only past V. Concrete
    /// world sweep (a symbolic-range fold is the documented wall);
    /// symbolic v per world.
    #[kani::proof]
    fn composed_vocab_pad_split_conserves() {
        let v: usize = kani::any();
        kani::assume(v >= 1 && v <= 4096);
        for world in [2usize, 3, 4, 5] {
            let pad = (world - v % world) % world;
            let vp = (v + pad) / world;
            assert!(vp * world >= v);
            assert!(vp * world - v < world);
            let mut total = 0usize;
            for r in 0..world {
                total += vp.min(v.saturating_sub(r * vp));
            }
            assert_eq!(total, v); // real rows conserved across ranks
            let mut maxreal = 0usize;
            for r in 0..world {
                maxreal = maxreal.max(vp.min(v.saturating_sub(r * vp)));
            }
            assert!(maxreal == vp); // at least one full window
        }
    }
}
