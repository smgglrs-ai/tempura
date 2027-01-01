use std::path::Path;

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json parse error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("missing required field: {0}")]
    MissingField(&'static str),
    #[error("W4A16 quantization_config: {0}")]
    W4a16(#[from] crate::w4a16::W4a16Error),
}

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_kv_heads: usize,
    pub num_layers: usize,
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub head_dim: usize,
    pub rope_theta: f32,
    pub layer_norm_eps: f32,
    pub tensor_parallel_size: usize,
    pub quantization: Option<QuantConfig>,
    /// W4A16 packed-safetensors quantization (GPTQ/AWQ) parsed from the
    /// HF config.json `quantization_config` (#57 rung 1). `None` = the
    /// checkpoint is F32/F16/BF16 or GGUF-side quantized.
    pub w4a16: Option<crate::w4a16::W4a16Config>,
    pub use_qk_norm: bool,
    pub use_f16_kv: bool,
    pub sliding_window: Option<usize>,
    pub hidden_act: HiddenAct,
    pub rope_type: RopeType,
    pub architecture: Architecture,
    pub n_experts: usize,
    pub n_experts_used: usize,
    pub use_layernorm: bool,
    pub use_alibi: bool,
    pub alibi_max_bias: f32,
    pub parallel_attn_ffn: bool,
    pub rmsnorm_offset: bool,
    pub attn_logit_softcapping: Option<f32>,
    /// Gemma-2 final logit softcapping: logits = tanh(logits / cap) * cap
    /// (GGUF {arch}.final_logit_softcapping, HF final_logit_softcapping).
    /// Applied after the lm_head projection; greedy argmax is invariant
    /// under the monotonic map, but log-probs are not.
    pub final_logit_softcapping: Option<f32>,
    pub embedding_scale: bool,
    pub layer_kinds: Option<Vec<LayerKind>>,
    pub deltanet_num_heads: Option<usize>,
    pub deltanet_head_dim: Option<usize>,
    pub ssm_a: Option<f32>,
    pub dt_bias: Option<Vec<f32>>,
    pub rope_dim: Option<usize>,
    /// Gemma-3 / Llama-4 interleaved attention pattern: layer `il` is
    /// sliding-window iff `il % pattern < pattern - 1` (llama.cpp
    /// `set_swa_pattern(n, dense_first=false)`; GGUF
    /// {arch}.attention.sliding_window_pattern, HF sliding_window_pattern).
    /// Gemma-3: 6 (5 SWA + 1 global). Llama-4: 4 (3 chunked + 1 full).
    pub sliding_window_pattern: Option<usize>,
    /// RoPE base for sliding-window layers (Gemma-3: 10000 local vs 1e6
    /// global; GGUF {arch}.rope.freq_base_swa, HF rope_local_base_freq).
    pub rope_theta_swa: Option<f32>,
    /// Attention scale denominator: scale = 1/sqrt(this) instead of
    /// 1/sqrt(head_dim). Gemma-3 query_pre_attn_scalar (12B/27B use 256
    /// with head_dim 256/128... llama.cpp derives it by model type:
    /// 27B -> 1/sqrt(hidden/heads), else 1/sqrt(head_dim)).
    pub attn_scale_denominator: Option<f32>,
    /// Llama-4 no-RoPE layer step: layer `il` skips RoPE iff
    /// `(il + 1) % step == 0` (llama.cpp rope_pattern). Parsed but NOT yet
    /// wired into the forward paths (recorded gap: Llama-4 also needs
    /// chunked attention + interleaved MoE).
    pub no_rope_layer_step: Option<usize>,
    /// RoPE mscale (llama.cpp rope_attn_factor / YaRN mscale): multiplies
    /// the rope cos/sin, scaling rotated Q and K. Read UNCONDITIONALLY from
    /// {arch}.rope.scaling.attn_factor -- Phi longrope applies 1.1902 even
    /// with no rope.scaling.type key (llama.cpp reads it the same way;
    /// previously parsed into RopeScalingConfig only when a scaling type
    /// existed and was then never applied).
    pub rope_attn_factor: f32,
    pub rope_scaling: Option<RopeScalingConfig>,
    /// MLA (deepseek2): present = run the latent-attention path.
    pub mla: Option<MlaConfig>,
    /// deepseek2 MoE block shape (absent = plain dense FFN everywhere).
    pub deepseek_moe: Option<DeepSeekMoeConfig>,
    /// Gemma-4 architecture extras (all five sizes, text stack). Present
    /// iff the model is a gemma4; see Gemma4Extras for the mechanism list.
    pub gemma4: Option<Gemma4Extras>,
    /// Qwen4 architecture extras (GGUF arch `qwen4exp`: Qwen3.8-Flash-Next,
    /// Qwen4-35B-A3B). Present iff the model is a qwen4; see Qwen4Extras.
    pub qwen4: Option<Qwen4Extras>,
    /// NemoChonk architecture extras (GGUF arch `nemochonk`: Mistral 5
    /// Nano/Flash). Present iff the model is a nemochonk; see NemoChonkExtras.
    pub nemochonk: Option<NemoChonkExtras>,
}

/// NemoChonk per-block architecture (llama.cpp src/models/nemochonk.cpp @
/// e87e6459b — the bit-exactness oracle; the vLLM fork cross-checked for
/// the U1/U2 semantics, readable-not-runnable):
/// - the 72 REFERENCE sublayers (32 GDP mixers + 8 sparse-MQA mixers +
///   28 latent-MoE + 4 dense FFN) are FLATTENED by the converter into 40
///   blocks, each pairing one mixer with at most one FFN-family sublayer
///   (8 GDP blocks carry none — `ffn_len[i] == ffn_exp_len[i] == 0`);
/// - 3-stream WIDE RESIDUAL (hyper_connection.count=3): static per-stream
///   read weights + 3x3 mix matrices + write vectors replace every norm
///   (llama.cpp form). The vLLM reference parameterizes the same slots as
///   sigmoid read gates / 2*sigmoid write gates / per-token retention
///   (1 - max_forget*sigmoid(-logit)) — U1: whether the converter baked
///   those transforms into the static tensors is verified at load (the
///   hc tensors' value ranges), and rung 1 matches llama.cpp (the
///   runnable oracle) either way;
/// - GDP mixers: Gated DeltaProduct with P=3 Householder steps — the
///   1-step gated-delta-rule kernel runs t*3 steps per token with the
///   decay on the FIRST step, the q read on the LAST (both references
///   agree; ggml pad_ext front-pads q, end-pads g);
/// - sparse-MQA mixers: NoPE (no rope anywhere), 16 q heads x 256, ONE
///   kv head x 256 (k == v), a DSA lightning indexer (4 heads x 128,
///   top-2048 cells, no pooling) that unmasks only the top-k cells once
///   the cache exceeds top_k (dense causal below);
/// - latent shortcut MoE: router + latent_down read the SHORTCUT stream
///   (hc_moe_read + ffn_pre_exp_norm), experts act in the 768-dim latent
///   (non-gated clamped ReLU^2, clamp 16 = relu(tanh(x/16)*16)), routed
///   norm at 768, latent_up back to 3072, shared expert computed OUTSIDE
///   the latent from the ffn_norm read; sigmoid gating, score-space
///   router bias, weight normalization, routed_scale.
/// Per-layer arrays come from the GGUF (head_count_kv: 0 = GDP block).
#[derive(Debug, Clone)]
pub struct NemoChonkExtras {
    /// hyper_connection.count (3): the wide-residual stream count.
    pub hc: usize,
    /// ssm.group_count (24): GDP groups; state is [128,128] per group.
    pub gdp_groups: usize,
    /// ssm.state_size (128): the GDP key/state dim (square state).
    pub gdp_state: usize,
    /// ssm.inner_size (1536): the GDP value width (64 per group).
    pub gdp_inner: usize,
    /// ssm.conv_kernel (4).
    pub gdp_conv: usize,
    /// ssm_householder_count — hardcoded 3 in llama.cpp nemochonk.
    pub gdp_householder: usize,
    /// ssm.time_step_rank (== gdp_groups for this checkpoint).
    pub gdp_dt_rank: usize,
    /// attention.head_count (16): the sparse-MQA query heads.
    pub mqa_heads: usize,
    /// attention.key_length (256): MQA head dim (k == v).
    pub mqa_head_dim: usize,
    /// attention.indexer.head_count (4).
    pub idx_heads: usize,
    /// attention.indexer.key_length (128).
    pub idx_head_dim: usize,
    /// attention.indexer.top_k (2048) in CELLS.
    pub idx_top_k: usize,
    /// attention.layer_norm_epsilon (1e-7): the indexer LN-with-bias eps.
    pub norm_eps: f32,
    /// attention.layer_norm_rms_epsilon (1e-6): every RMSNorm.
    pub rms_eps: f32,
    /// expert_count (512).
    pub n_experts: usize,
    /// expert_used_count (10).
    pub n_experts_used: usize,
    /// expert_shared_count (1).
    pub n_experts_shared: usize,
    /// moe_latent_size (768).
    pub moe_latent: usize,
    /// expert_weights_scale (3.16).
    pub routed_scale: f32,
    /// expert_weights_norm (true).
    pub weights_norm: bool,
    /// router_bias_space == "logit" (false here: bias added to the
    /// post-sigmoid scores).
    pub router_bias_on_logits: bool,
    /// relu_clamp — hardcoded 16.0 in llama.cpp nemochonk.
    pub relu_clamp: f32,
    /// Per-block n_ff (dense blocks, 0 elsewhere) — feed_forward_length.
    pub ffn_len: Vec<usize>,
    /// Per-block n_ff_exp (MoE blocks, 0 elsewhere) —
    /// expert_feed_forward_length.
    pub ffn_exp_len: Vec<usize>,
}

/// Qwen4 per-layer architecture (llama.cpp src/models/qwen4exp.cpp):
/// - hyper-connections (hc parallel residual streams) replace EVERY layer
///   norm: two low-rank mixers per layer (attn + FFN) plus a final head
///   mixer; combine scatters the block output with 2*sigmoid(inject);
/// - GDN sublayers as qwen35 EXCEPT the z gate is a SIGMOID, not silu;
/// - QSA sparse attention on the full-attention layers (1 of 4): fused
///   [q|gate] per head, per-head QK-norm, partial split-half rope over
///   the first `rope_dim` of each head, plus an MQA indexer that scores
///   pools of `kpool` cells and keeps the top `top_k/kpool` pools + the
///   incomplete tail (dense GQA attention over the selected cells);
/// - MoE every layer (softmax gating, norm weights, sigmoid-gated shared
///   expert);
/// - optional PLE n-gram hash embedding on ONE GDN layer: 16 rows per
///   token gathered from a shared table, gated residual over the hc
///   streams + a dilated depthwise conv.
#[derive(Debug, Clone)]
pub struct Qwen4Extras {
    pub hc: usize,
    pub hc_low_rank: usize,
    /// QSA indexer shape (MQA: n_heads query heads, 1 shared key head).
    pub indexer_n_heads: usize,
    pub indexer_head_dim: usize,
    /// Budget in CELLS (llama.cpp indexer_top_k = 2048).
    pub indexer_top_k: usize,
    /// Cells per indexer pool (llama.cpp compress ratio, 4).
    pub kpool: usize,
    /// GDN z gate is sigmoid (qwen4) rather than silu (qwen35).
    pub gdn_sigmoid_z: bool,
    /// rope.dimension_sections (IMROPE sector widths in PAIRS; for text
    /// tokens the h/w sectors freeze -- see qwen4::imrope_text).
    pub rope_sections: [u32; 4],
    /// nextn_predict_layers: trunk layers = block_count - this (the MTP
    /// block after the trunk is NOT run by the v1 forward).
    pub mtp_layers: usize,
    pub ple: Option<Qwen4Ple>,
}

/// PLE n-gram hash embedding (llama.cpp qwen4exp PLE keys).
#[derive(Debug, Clone)]
pub struct Qwen4Ple {
    /// 0-based layer index hosting the PLE module.
    pub layer: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub conv_kernel: usize,
    pub eos_token: u32,
    pub image_token: Option<u32>,
    /// Row width of the shared table (GGUF embedding_length_per_layer).
    pub head_dim: usize,
    /// ple_n_heads = (ngram_size - 1) * heads_per_ngram (16 for the 35B).
    pub n_heads: usize,
    /// Hash multipliers, one per n-gram position (u64 wrap-mul + xor).
    pub multipliers: Vec<u64>,
    /// Per-head [offset, offset + vocab) row ranges into the table.
    pub head_offsets: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
}

/// Gemma-4 per-layer architecture (llama.cpp src/models/gemma4.cpp):
/// - per-layer SWA pattern ARRAY (attention.sliding_window_pattern as an
///   array, HF layer_types) -- not the Gemma-3 modulo pattern;
/// - per-layer-TYPE head dims: SWA layers attention.key_length_swa (HF
///   head_dim), full layers attention.key_length (HF global_head_dim);
/// - full-attention layers rotate only the first `rot_pairs_full` NEOX
///   pairs (HF partial_rotary_factor 0.25; the GGUF ships a rope_freqs
///   tensor whose 1e30 factors freeze the tail pairs);
/// - KV-shared layers (attention.shared_kv_layers): the last N layers
///   carry no K/V -- they attend over layer `n_own - (is_swa ? 2 : 1)`;
/// - PLE (per-layer embeddings, E2B/E4B only:
///   embedding_length_per_layer_input, HF hidden_size_per_layer_input);
/// - per-layer FFN width (use_double_wide_mlp doubles it on KV-shared
///   layers; GGUF feed_forward_length as an array);
/// - attention scale is exactly 1.0 (no 1/sqrt(d)); V gets an unweighted
///   per-head RMSNorm before the cache write.
#[derive(Debug, Clone)]
pub struct Gemma4Extras {
    pub swa_pattern: Vec<bool>,
    pub head_dim_swa: usize,
    pub head_dim_full: usize,
    pub rot_pairs_full: usize,
    pub kv_shared_layers: usize,
    pub ple_dim: usize,
    pub ffn_sizes: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct QuantConfig {
    pub format: QuantFormat,
    pub bits: u8,
    pub group_size: usize,
    pub symmetric: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantFormat {
    None,
    Gptq,
    Awq,
    Gguf,
    Tq2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HiddenAct {
    SiluGate,
    Gelu,
    GeluQuick,
    Relu,
    SquaredRelu,
    GeGLU,
    ReGLU,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Architecture {
    Llama,
    Gpt2,
    Phi,
    Gemma,
    Falcon,
    Mpt,
    /// DeepSeek-V2/V3/Kimi-K2 family: Multi-head Latent Attention. The KV
    /// cache stores the compressed latent (kv_lora_rank + qk_rope_head_dim
    /// per token, MQA-shaped) instead of per-head K/V; per-head K/V are
    /// reconstructed at attention time via the absorbed up-projection
    /// matrices (llama.cpp deepseek2.cpp MLA path).
    DeepSeek,
    /// MatMul-free LM (Zhu et al., arXiv:2406.02528): the MLGRU gated
    /// recurrence replaces attention (fixed [d]-per-layer state, NO KV
    /// cache) and every projection is a BitLinear (ternary weights +
    /// learned input-side RMSNorm gain). tempura#62: served by
    /// [`crate::mlgru::MlgruModel`], never the transformer forward —
    /// an unmapped arch key must not silently build a transformer over
    /// recurrent weights (the Llama-fallthrough hazard, test-pinned).
    MatmulFree,
}

/// Multi-head Latent Attention dimensions (DeepSeek-V2/V3, Kimi K2).
///
/// Weight set per layer (GGUF names):
/// - `attn_q_a` [q_lora_rank, hidden] + `attn_q_a_norm` + `attn_q_b`
///   [n_head*(qk_nope+qk_rope), q_lora_rank]  -- or plain `attn_q` when
///   q_lora_rank == 0 (V2-Lite "lite" variants).
/// - `attn_kv_a_mqa` [kv_lora_rank + qk_rope, hidden]: latent || k_rope.
/// - `attn_kv_a_norm` (RMSNorm on the latent before caching).
/// - `attn_k_b` [qk_nope, kv_lora, n_head] and `attn_v_b`
///   [kv_lora, v_head, n_head] (the split absorbed form; fresh
///   llama.cpp conversions emit these, old GGUFs have a fused attn_kv_b
///   which we do not support).
/// - `attn_output` [hidden, n_head*v_head].
///
/// Cache rows are [latent (kv_lora_rank) || k_rope (qk_rope_head_dim)];
/// V is the latent prefix of the same row.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MlaConfig {
    /// 0 = no q-side low-rank (V2-Lite: q = attn_q directly).
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_rope_head_dim: usize,
    pub qk_nope_head_dim: usize,
    pub v_head_dim: usize,
    /// Per-head q/k dim = qk_nope + qk_rope (llama.cpp key_length_mla).
    pub q_head_dim: usize,
    /// GGUF rope.scaling.yarn_log_multiplier with llama.cpp's /0.1 cancel
    /// applied (deepseek2.cpp load_arch_hparams). 1.0 = no mscale correction.
    pub yarn_log_mul: f32,
}

impl MlaConfig {
    /// K cache row width: latent || rope part. Also the per-head width of
    /// the absorbed Q (= q_nope_absorbed || q_pe).
    pub fn cache_dim(&self) -> usize {
        self.kv_lora_rank + self.qk_rope_head_dim
    }
}

/// DeepSeek-style MoE block config (deepseek2 GGUF metadata).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeepSeekMoeConfig {
    /// expert_feed_forward_length (moe_intermediate_size) -- distinct from
    /// the dense-layer intermediate_size.
    pub expert_intermediate_size: usize,
    /// expert_shared_count.
    pub n_shared_experts: usize,
    /// leading_dense_block_count (first_k_dense_replace).
    pub leading_dense_layers: usize,
    /// false = softmax gating (V2/V2.5), true = sigmoid + selection bias
    /// (V3/R1: e_score_correction_bias).
    pub sigmoid_gating: bool,
    /// expert_weights_norm (V3 norm_topk_prob).
    pub weights_norm: bool,
    /// expert_weights_scale (routed_scaling_factor). None/1.0 = skip.
    pub routed_scaling_factor: Option<f32>,
}

impl Architecture {
    pub fn from_gguf_name(name: &str) -> Self {
        match name {
            "llama" | "llama4" | "qwen" | "qwen2" | "qwen2moe" | "qwen3" | "qwen3moe"
            | "mistral" | "yi" | "deci" | "baichuan" | "stablelm" | "bitnet" | "internlm2"
            | "deepseek" => Architecture::Llama,
            // deepseek2 = MLA (V2-Lite/V2/V3/R1, Kimi K2 reuses the arch)
            "deepseek2" | "deepseek2-ocr" | "kimi_k2" => Architecture::DeepSeek,
            "gpt2" | "gptj" | "gptneox" | "starcoder" | "refact" => Architecture::Gpt2,
            "phi2" | "phi3" | "phimoe" => Architecture::Phi,
            "gemma" | "gemma2" | "gemma3" | "gemma4" | "gemma4_text" | "gemma4-assistant" => {
                Architecture::Gemma
            }
            "falcon" => Architecture::Falcon,
            "mpt" => Architecture::Mpt,
            // MatMul-free LM (tempura#62 T1): the MLGRU family — an
            // EXPLICIT arm, never the Llama fallthrough. The dashi M2
            // exporter and this loader agree on the key (dashi #4
            // issuecomment-8290275000, the pinned contract).
            "matmulfree" => Architecture::MatmulFree,
            _ => Architecture::Llama,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeType {
    Neox,
    Norm,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeScalingType {
    Linear,
    NTK,
    YaRN,
    LLaMA3,
}

#[derive(Debug, Clone)]
pub struct RopeScalingConfig {
    pub scaling_type: RopeScalingType,
    pub factor: f32,
    pub original_context_length: u32,
    pub yarn_beta_fast: f32,
    pub yarn_beta_slow: f32,
    pub yarn_attn_factor: f32,
    pub low_freq_factor: f32,
    pub high_freq_factor: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    Attention,
    DeltaNet,
}

impl QuantConfig {
    pub fn gptq(bits: u8, group_size: usize) -> Self {
        Self {
            format: QuantFormat::Gptq,
            bits,
            group_size,
            symmetric: true,
        }
    }

    pub fn awq(bits: u8, group_size: usize) -> Self {
        Self {
            format: QuantFormat::Awq,
            bits,
            group_size,
            symmetric: false,
        }
    }

    pub fn gguf(bits: u8) -> Self {
        Self {
            format: QuantFormat::Gguf,
            bits,
            group_size: 32,
            symmetric: true,
        }
    }
}

impl ModelConfig {
    pub fn llama2_7b() -> Self {
        Self {
            hidden_size: 4096,
            intermediate_size: 11008,
            num_attention_heads: 32,
            num_kv_heads: 32,
            num_layers: 32,
            vocab_size: 32000,
            max_seq_len: 4096,
            head_dim: 128,
            rope_theta: 10000.0,
            layer_norm_eps: 1e-5,
            tensor_parallel_size: 1,
            quantization: None,
            w4a16: None,
            use_qk_norm: false,
            use_f16_kv: false,
            sliding_window: None,
            hidden_act: HiddenAct::SiluGate,
            rope_type: RopeType::Neox,
            architecture: Architecture::Llama,
            n_experts: 0,
            n_experts_used: 0,
            use_layernorm: false,
            use_alibi: false,
            alibi_max_bias: 0.0,
            parallel_attn_ffn: false,
            rmsnorm_offset: false,
            attn_logit_softcapping: None,
            final_logit_softcapping: None,
            embedding_scale: false,
            layer_kinds: None,
            deltanet_num_heads: None,
            deltanet_head_dim: None,
            ssm_a: None,
            dt_bias: None,
            rope_dim: None,
            sliding_window_pattern: None,
            rope_theta_swa: None,
            attn_scale_denominator: None,
            no_rope_layer_step: None,
            rope_attn_factor: 1.0,
            rope_scaling: None,
            mla: None,
            deepseek_moe: None,
            gemma4: None,
            qwen4: None,
            nemochonk: None,
        }
    }

    pub fn micro_llama() -> Self {
        Self {
            hidden_size: 1024,
            intermediate_size: 5632,
            num_attention_heads: 16,
            num_kv_heads: 4,
            num_layers: 12,
            vocab_size: 32000,
            max_seq_len: 2048,
            head_dim: 64,
            rope_theta: 10000.0,
            layer_norm_eps: 1e-5,
            tensor_parallel_size: 1,
            quantization: None,
            w4a16: None,
            use_qk_norm: false,
            use_f16_kv: false,
            sliding_window: None,
            hidden_act: HiddenAct::SiluGate,
            rope_type: RopeType::Neox,
            architecture: Architecture::Llama,
            n_experts: 0,
            n_experts_used: 0,
            use_layernorm: false,
            use_alibi: false,
            alibi_max_bias: 0.0,
            parallel_attn_ffn: false,
            rmsnorm_offset: false,
            attn_logit_softcapping: None,
            final_logit_softcapping: None,
            embedding_scale: false,
            layer_kinds: None,
            deltanet_num_heads: None,
            deltanet_head_dim: None,
            ssm_a: None,
            dt_bias: None,
            rope_dim: None,
            sliding_window_pattern: None,
            rope_theta_swa: None,
            attn_scale_denominator: None,
            no_rope_layer_step: None,
            rope_attn_factor: 1.0,
            rope_scaling: None,
            mla: None,
            deepseek_moe: None,
            gemma4: None,
            qwen4: None,
            nemochonk: None,
        }
    }

    pub fn tiny_test() -> Self {
        Self {
            hidden_size: 64,
            intermediate_size: 128,
            num_attention_heads: 4,
            num_kv_heads: 4,
            num_layers: 2,
            vocab_size: 256,
            max_seq_len: 128,
            head_dim: 16,
            rope_theta: 10000.0,
            layer_norm_eps: 1e-5,
            tensor_parallel_size: 1,
            quantization: None,
            w4a16: None,
            use_qk_norm: false,
            use_f16_kv: false,
            sliding_window: None,
            hidden_act: HiddenAct::SiluGate,
            rope_type: RopeType::Neox,
            architecture: Architecture::Llama,
            n_experts: 0,
            n_experts_used: 0,
            use_layernorm: false,
            use_alibi: false,
            alibi_max_bias: 0.0,
            parallel_attn_ffn: false,
            rmsnorm_offset: false,
            attn_logit_softcapping: None,
            final_logit_softcapping: None,
            embedding_scale: false,
            layer_kinds: None,
            deltanet_num_heads: None,
            deltanet_head_dim: None,
            ssm_a: None,
            dt_bias: None,
            rope_dim: None,
            sliding_window_pattern: None,
            rope_theta_swa: None,
            attn_scale_denominator: None,
            no_rope_layer_step: None,
            rope_attn_factor: 1.0,
            rope_scaling: None,
            mla: None,
            deepseek_moe: None,
            gemma4: None,
            qwen4: None,
            nemochonk: None,
        }
    }

    pub fn tiny_gemma() -> Self {
        Self {
            hidden_size: 64,
            intermediate_size: 128,
            num_attention_heads: 4,
            num_kv_heads: 4,
            num_layers: 2,
            vocab_size: 256,
            max_seq_len: 128,
            head_dim: 16,
            rope_theta: 10000.0,
            layer_norm_eps: 1e-6,
            tensor_parallel_size: 1,
            quantization: None,
            w4a16: None,
            use_qk_norm: false,
            use_f16_kv: false,
            sliding_window: None,
            hidden_act: HiddenAct::GeGLU,
            rope_type: RopeType::Neox,
            architecture: Architecture::Gemma,
            n_experts: 0,
            n_experts_used: 0,
            use_layernorm: false,
            use_alibi: false,
            alibi_max_bias: 0.0,
            parallel_attn_ffn: false,
            rmsnorm_offset: true,
            attn_logit_softcapping: None,
            final_logit_softcapping: None,
            embedding_scale: true,
            layer_kinds: None,
            deltanet_num_heads: None,
            deltanet_head_dim: None,
            ssm_a: None,
            dt_bias: None,
            rope_dim: None,
            sliding_window_pattern: None,
            rope_theta_swa: None,
            attn_scale_denominator: None,
            no_rope_layer_step: None,
            rope_attn_factor: 1.0,
            rope_scaling: None,
            mla: None,
            deepseek_moe: None,
            gemma4: None,
            qwen4: None,
            nemochonk: None,
        }
    }

    pub fn tiny_phi() -> Self {
        Self {
            hidden_size: 64,
            intermediate_size: 128,
            num_attention_heads: 4,
            num_kv_heads: 4,
            num_layers: 2,
            vocab_size: 256,
            max_seq_len: 128,
            head_dim: 16,
            rope_theta: 10000.0,
            layer_norm_eps: 1e-5,
            tensor_parallel_size: 1,
            quantization: None,
            w4a16: None,
            use_qk_norm: false,
            use_f16_kv: false,
            sliding_window: None,
            hidden_act: HiddenAct::Gelu,
            rope_type: RopeType::Neox,
            architecture: Architecture::Phi,
            n_experts: 0,
            n_experts_used: 0,
            use_layernorm: true,
            use_alibi: false,
            alibi_max_bias: 0.0,
            parallel_attn_ffn: true,
            rmsnorm_offset: false,
            attn_logit_softcapping: None,
            final_logit_softcapping: None,
            embedding_scale: false,
            layer_kinds: None,
            deltanet_num_heads: None,
            deltanet_head_dim: None,
            ssm_a: None,
            dt_bias: None,
            rope_dim: None,
            sliding_window_pattern: None,
            rope_theta_swa: None,
            attn_scale_denominator: None,
            no_rope_layer_step: None,
            rope_attn_factor: 1.0,
            rope_scaling: None,
            mla: None,
            deepseek_moe: None,
            gemma4: None,
            qwen4: None,
            nemochonk: None,
        }
    }

    pub fn from_hf_config(path: &Path) -> Result<Self, ConfigError> {
        let data = std::fs::read_to_string(path)?;
        Self::from_hf_json(&data)
    }

    pub fn from_hf_json(json: &str) -> Result<Self, ConfigError> {
        let root: serde_json::Value = serde_json::from_str(json)?;
        // Gemma-4 HF configs nest the text stack under text_config (the
        // top level is the multimodal wrapper). The GGUF converter reads
        // the same nesting.
        let v: &serde_json::Value =
            if root.get("model_type").and_then(|t| t.as_str()) == Some("gemma4") {
                root.get("text_config").unwrap_or(&root)
            } else {
                &root
            };

        let hidden_size = v["hidden_size"]
            .as_u64()
            .ok_or(ConfigError::MissingField("hidden_size"))? as usize;
        let num_attention_heads = v["num_attention_heads"]
            .as_u64()
            .ok_or(ConfigError::MissingField("num_attention_heads"))?
            as usize;
        let num_kv_heads = v
            .get("num_key_value_heads")
            .and_then(|v| v.as_u64())
            .unwrap_or(num_attention_heads as u64) as usize;
        let num_layers = v["num_hidden_layers"]
            .as_u64()
            .ok_or(ConfigError::MissingField("num_hidden_layers"))?
            as usize;
        let intermediate_size = v["intermediate_size"]
            .as_u64()
            // Qwen3-MoE carries only the per-expert size
            .or_else(|| v["moe_intermediate_size"].as_u64())
            .ok_or(ConfigError::MissingField("intermediate_size"))?
            as usize;
        let vocab_size = v["vocab_size"]
            .as_u64()
            .ok_or(ConfigError::MissingField("vocab_size"))? as usize;
        let max_seq_len = v
            .get("max_position_embeddings")
            .and_then(|v| v.as_u64())
            .unwrap_or(4096) as usize;
        let head_dim = v
            .get("head_dim")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(hidden_size / num_attention_heads);
        let rope_theta = v
            .get("rope_theta")
            .and_then(|v| v.as_f64())
            .unwrap_or(10000.0) as f32;
        let layer_norm_eps = v
            .get("rms_norm_eps")
            .or_else(|| v.get("layer_norm_eps"))
            .and_then(|v| v.as_f64())
            .unwrap_or(1e-5) as f32;

        let model_type = v.get("model_type").and_then(|v| v.as_str());

        let hidden_act = match v.get("hidden_act").and_then(|v| v.as_str()) {
            Some("relu2") => HiddenAct::SquaredRelu,
            Some("gelu") | Some("gelu_new") => HiddenAct::Gelu,
            Some("gelu_fast") | Some("gelu_quick") => HiddenAct::GeluQuick,
            Some("relu") => HiddenAct::Relu,
            Some("geglu") => HiddenAct::GeGLU,
            // Gemma-4: "gelu_pytorch_tanh" gated FFN = GeGLU (llama.cpp
            // LLM_FFN_GELU + LLM_FFN_PAR).
            _ if matches!(model_type, Some("gemma4") | Some("gemma4_text")) => HiddenAct::GeGLU,
            _ => HiddenAct::SiluGate,
        };

        let architecture = match model_type {
            Some(mt) => Architecture::from_gguf_name(mt),
            None => Architecture::Llama,
        };

        let rope_type = match model_type {
            Some("bitnet") | Some("llama4") => RopeType::Norm,
            _ => RopeType::Neox,
        };

        let quantization = match model_type {
            Some("bitnet") => Some(QuantConfig {
                format: QuantFormat::Tq2,
                bits: 2,
                group_size: 256,
                symmetric: true,
            }),
            _ => None,
        };

        // W4A16 packed-safetensors checkpoints (GPTQ/AWQ): the
        // `quantization_config` block IS the format contract; the parse
        // enforces the constraint matrix fail-closed (#57 rung 1). The
        // summary feeds the formerly-dead QuantConfig::{gptq,awq}
        // producers; the full config rides ModelConfig for the loader.
        let w4a16 = match v.get("quantization_config") {
            Some(qc) => crate::w4a16::W4a16Config::from_quantization_config(qc)?,
            None => None,
        };
        let quantization = quantization.or_else(|| w4a16.as_ref().map(|c| c.quant_config()));

        let rope_scaling = v.get("rope_scaling").and_then(|rs| {
            let scaling_type = match rs.get("type").and_then(|t| t.as_str())? {
                "linear" => RopeScalingType::Linear,
                "ntk" | "dynamic" => RopeScalingType::NTK,
                "yarn" => RopeScalingType::YaRN,
                "llama3" => RopeScalingType::LLaMA3,
                _ => return None,
            };
            let factor = rs.get("factor").and_then(|f| f.as_f64()).unwrap_or(1.0) as f32;
            let original_context_length = rs
                .get("original_max_position_embeddings")
                .and_then(|v| v.as_u64())
                .unwrap_or(max_seq_len as u64) as u32;
            Some(RopeScalingConfig {
                scaling_type,
                factor,
                original_context_length,
                yarn_beta_fast: rs.get("beta_fast").and_then(|v| v.as_f64()).unwrap_or(32.0) as f32,
                yarn_beta_slow: rs.get("beta_slow").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32,
                yarn_attn_factor: rs
                    .get("attn_factor")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(1.0) as f32,
                low_freq_factor: rs
                    .get("low_freq_factor")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(1.0) as f32,
                high_freq_factor: rs
                    .get("high_freq_factor")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(4.0) as f32,
            })
        });

        // Qwen3: per-head Q/K RMSNorm on every layer, no attention bias,
        // SiLU FFN, NEOX rope pairing (same as qwen2). MoE variants carry
        // their expert counts under moe-specific keys with a per-expert
        // intermediate size.
        let use_qk_norm = match model_type {
            Some("qwen3") | Some("qwen3moe") => true,
            Some("gemma4") | Some("gemma4_text") => true,
            _ => false,
        };

        let (n_experts, n_experts_used, intermediate_size) = match model_type {
            Some("qwen3moe") => (
                v.get("num_experts").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
                v.get("num_experts_per_tok")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0) as usize,
                v.get("moe_intermediate_size")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize)
                    .unwrap_or(intermediate_size),
            ),
            _ => (0, 0, intermediate_size),
        };

        // Gemma-3: interleaved 5:1 sliding/global layers with a separate
        // local rope base, and the pre-attention query scale. llama.cpp
        // derives the scale denominator by model type (27B:
        // hidden/heads, else head_dim); HF carries it explicitly as
        // query_pre_attn_scalar.
        let sliding_window_pattern = match model_type {
            Some("gemma3") => v
                .get("sliding_window_pattern")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize),
            Some("llama4") => Some(4),
            _ => None,
        };
        let rope_theta_swa = match model_type {
            Some("gemma3") => Some(
                v.get("rope_local_base_freq")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(10000.0) as f32,
            ),
            _ => None,
        };
        let attn_scale_denominator = match model_type {
            Some("gemma3") => {
                let scalar = v
                    .get("query_pre_attn_scalar")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as f32);
                scalar.or({
                    // llama.cpp rule when the HF key is absent (GGUF loads):
                    // 27B -> hidden/heads, else head_dim.
                    if num_layers == 62 {
                        Some(hidden_size as f32 / num_attention_heads as f32)
                    } else {
                        Some(head_dim as f32)
                    }
                })
            }
            _ => None,
        };
        let no_rope_layer_step = match model_type {
            Some("llama4") => Some(4),
            _ => None,
        };

        // Gemma-4 (HF text_config): layer_types array, SWA/full head dims,
        // KV-shared layers, PLE, double-wide MLP, rope_parameters per layer
        // type (full layers use "proportional" rope = partial rotation).
        let is_gemma4 = matches!(model_type, Some("gemma4") | Some("gemma4_text"));
        let gemma4 = if is_gemma4 {
            let head_dim_swa = head_dim;
            let head_dim_full = v
                .get("global_head_dim")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or(head_dim_swa);
            let swa_pattern: Vec<bool> = v
                .get("layer_types")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .map(|t| t.as_str() == Some("sliding_attention"))
                        .collect()
                })
                .unwrap_or_else(|| (0..num_layers).map(|il| il % 5 != 4).collect());
            let kv_shared_layers = v
                .get("num_kv_shared_layers")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize;
            let double_wide = v
                .get("use_double_wide_mlp")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let ffn_sizes = if double_wide && kv_shared_layers > 0 {
                let first_shared = num_layers - kv_shared_layers;
                (0..num_layers)
                    .map(|il| {
                        if il < first_shared {
                            intermediate_size
                        } else {
                            intermediate_size * 2
                        }
                    })
                    .collect()
            } else {
                vec![intermediate_size; num_layers]
            };
            let partial_rotary_full = v
                .get("rope_parameters")
                .and_then(|rp| rp.get("full_attention"))
                .and_then(|rp| rp.get("partial_rotary_factor"))
                .and_then(|v| v.as_f64())
                .unwrap_or(1.0) as f32;
            let rot_pairs_full =
                (head_dim_full as f32 * partial_rotary_full / 2.0).round() as usize;
            let ple_dim = v
                .get("hidden_size_per_layer_input")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize;
            Some(Gemma4Extras {
                swa_pattern,
                head_dim_swa,
                head_dim_full,
                rot_pairs_full,
                kv_shared_layers,
                ple_dim,
                ffn_sizes,
            })
        } else {
            None
        };
        // ModelConfig.head_dim is the FULL-attention head dim (matches the
        // GGUF attention.key_length); the SWA dim rides in the extras.
        let head_dim = if is_gemma4 {
            gemma4.as_ref().map(|g| g.head_dim_full).unwrap_or(head_dim)
        } else {
            head_dim
        };
        let attn_scale_denominator = if is_gemma4 {
            // Gemma-4 self.scaling = 1.0 (llama.cpp hparams.f_attention_scale
            // = 1.0f): NO 1/sqrt(head_dim) in the softmax.
            Some(1.0)
        } else {
            attn_scale_denominator
        };
        let rope_theta_swa = if is_gemma4 {
            Some(
                v.get("rope_parameters")
                    .and_then(|rp| rp.get("sliding_attention"))
                    .and_then(|rp| rp.get("rope_theta"))
                    .and_then(|v| v.as_f64())
                    .unwrap_or(10000.0) as f32,
            )
        } else {
            rope_theta_swa
        };
        let rope_theta = if is_gemma4 {
            v.get("rope_parameters")
                .and_then(|rp| rp.get("full_attention"))
                .and_then(|rp| rp.get("rope_theta"))
                .and_then(|v| v.as_f64())
                .unwrap_or(rope_theta as f64) as f32
        } else {
            rope_theta
        };

        Ok(Self {
            hidden_size,
            intermediate_size,
            num_attention_heads,
            num_kv_heads,
            num_layers,
            vocab_size,
            max_seq_len,
            mla: None,
            deepseek_moe: None,
            head_dim,
            rope_theta,
            layer_norm_eps,
            tensor_parallel_size: 1,
            quantization,
            w4a16,
            use_qk_norm,
            use_f16_kv: false,
            sliding_window: v
                .get("sliding_window")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize),
            hidden_act,
            rope_type,
            architecture,
            n_experts,
            n_experts_used,
            use_layernorm: matches!(
                architecture,
                Architecture::Falcon | Architecture::Mpt | Architecture::Phi
            ),
            use_alibi: matches!(architecture, Architecture::Mpt),
            alibi_max_bias: if matches!(architecture, Architecture::Mpt) {
                v.get("attn_config")
                    .and_then(|c| c.get("alibi_bias_max"))
                    .and_then(|v| v.as_f64())
                    .unwrap_or(8.0) as f32
            } else {
                0.0
            },
            parallel_attn_ffn: matches!(architecture, Architecture::Phi)
                || v.get("parallel_attn")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
            // Gemma-4 norms carry no (1+w) offset (converter norm_shift
            // 0.0, HF plain RMSNorm weights).
            rmsnorm_offset: matches!(architecture, Architecture::Gemma) && !is_gemma4,
            attn_logit_softcapping: v
                .get("attn_logit_softcapping")
                .and_then(|v| v.as_f64())
                .map(|v| v as f32),
            final_logit_softcapping: v
                .get("final_logit_softcapping")
                .and_then(|v| v.as_f64())
                .map(|v| v as f32),
            embedding_scale: matches!(architecture, Architecture::Gemma),
            layer_kinds: None,
            deltanet_num_heads: None,
            deltanet_head_dim: None,
            ssm_a: None,
            dt_bias: None,
            rope_dim: None,
            sliding_window_pattern,
            rope_theta_swa,
            attn_scale_denominator,
            no_rope_layer_step,
            rope_attn_factor: 1.0,
            rope_scaling,
            gemma4,
            qwen4: None,
            nemochonk: None,
        })
    }

    pub fn cache_layer_map(&self) -> Vec<Option<usize>> {
        match &self.layer_kinds {
            None => (0..self.num_layers).map(Some).collect(),
            Some(kinds) => {
                let mut cache_idx = 0;
                kinds
                    .iter()
                    .map(|k| match k {
                        LayerKind::Attention => {
                            let idx = cache_idx;
                            cache_idx += 1;
                            Some(idx)
                        }
                        LayerKind::DeltaNet => None,
                    })
                    .collect()
            }
        }
    }

    /// Layer `il` uses a sliding attention window (Gemma-3/Llama-4
    /// interleave). A plain `sliding_window` with no pattern applies to
    /// every layer. Gemma-4 carries an explicit per-layer pattern array.
    pub fn layer_is_sliding(&self, layer: usize) -> bool {
        if let Some(g4) = &self.gemma4 {
            return g4.swa_pattern.get(layer).copied().unwrap_or(true);
        }
        if self.sliding_window.is_none() {
            return false;
        }
        match self.sliding_window_pattern {
            None => true,
            Some(n) if n > 0 => layer % n < n - 1,
            Some(_) => true,
        }
    }

    /// Effective head dim for layer `il` (Gemma-4: SWA layers use
    /// key_length_swa, full layers key_length).
    pub fn layer_head_dim(&self, layer: usize) -> usize {
        match &self.gemma4 {
            Some(g4) => {
                if self.layer_is_sliding(layer) {
                    g4.head_dim_swa
                } else {
                    g4.head_dim_full
                }
            }
            None => self.head_dim,
        }
    }

    /// FFN width for layer `il` (Gemma-4 double-wide MLP on KV-shared
    /// layers).
    pub fn layer_ffn_size(&self, layer: usize) -> usize {
        match &self.gemma4 {
            Some(g4) => g4
                .ffn_sizes
                .get(layer)
                .copied()
                .unwrap_or(self.intermediate_size),
            None => self.intermediate_size,
        }
    }

    /// Number of KV cache slots (Gemma-4: only layers with own KV get a
    /// slot; KV-shared layers read another layer's cache).
    pub fn kv_cache_slot_count(&self) -> usize {
        match &self.gemma4 {
            Some(g4) => self.num_layers.saturating_sub(g4.kv_shared_layers),
            None => self.num_attention_layers(),
        }
    }

    /// Per-slot head dims for the KV cache (Gemma-4 slots have mixed
    /// head dims: full-attention slots run key_length).
    pub fn kv_cache_head_dims(&self) -> Vec<usize> {
        match &self.gemma4 {
            Some(_) => (0..self.kv_cache_slot_count())
                .map(|slot| self.layer_head_dim(slot))
                .collect(),
            None => vec![self.head_dim; self.kv_cache_slot_count()],
        }
    }

    /// KV cache slot that layer `il` reads. Gemma-4 KV-shared layers
    /// attend over layer `n_own - (is_swa(il) ? 2 : 1)` (llama.cpp
    /// kv_source_impl) -- a shared SWA layer reads the last SWA layer
    /// with own KV, a shared full layer the last full one.
    pub fn layer_kv_slot(&self, layer: usize) -> usize {
        match &self.gemma4 {
            Some(g4) => {
                let n_own = self.num_layers - g4.kv_shared_layers;
                if layer < n_own {
                    layer
                } else {
                    n_own - if self.layer_is_sliding(layer) { 2 } else { 1 }
                }
            }
            None => self
                .cache_layer_map()
                .get(layer)
                .copied()
                .flatten()
                .unwrap_or(layer),
        }
    }

    /// Whether layer `il` owns its KV cache slot (writes K/V).
    pub fn layer_has_own_kv(&self, layer: usize) -> bool {
        match &self.gemma4 {
            Some(g4) => layer < self.num_layers - g4.kv_shared_layers,
            None => matches!(
                self.layer_kinds.as_ref().map(|k| k[layer]),
                None | Some(crate::config::LayerKind::Attention)
            ),
        }
    }

    /// Effective sliding window for layer `il` (None = full attention).
    pub fn layer_sliding_window(&self, layer: usize) -> Option<usize> {
        if self.layer_is_sliding(layer) {
            self.sliding_window
        } else {
            None
        }
    }

    /// `layer_sliding_window` with the #27 A/B + probe overrides applied
    /// (STANDARD family attention arms only -- the gemma-4 / bitnet / MLA /
    /// qwen4 dedicated forwards keep their own dispatches):
    ///
    /// - `TEMPURA_NO_SWA=1` reproduces llama.cpp's Phi warn-and-disable
    ///   arm (llama.cpp PR #13676 zeroes n_swa for the whole Phi family)
    ///   exactly: full attention everywhere, one env, both the f32 and
    ///   quantized routes. This is the DISABLED arm of the ppl A/B.
    /// - `TEMPURA_SWA_FORCE=<n>` overrides the declared window -- a
    ///   LIVENESS PROBE, not the model's semantics: Phi-3.5's declared
    ///   window 262144 exceeds its 131072 context, so the declared
    ///   window can never bite at any legal length and a forced small
    ///   window is the only end-to-end proof the mask is live on real
    ///   weights. Also applies to models that declare no window.
    ///
    /// Both cache in OnceLocks (the house pattern): the wiring children
    /// run in fresh processes (`swa_bisect_wiring`).
    pub fn effective_layer_window(&self, layer: usize) -> Option<usize> {
        static NO_SWA: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static FORCE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        if *NO_SWA.get_or_init(|| {
            std::env::var("TEMPURA_NO_SWA")
                .map(|v| v != "0")
                .unwrap_or(false)
        }) {
            return None;
        }
        let force = FORCE
            .get_or_init(|| {
                std::env::var("TEMPURA_SWA_FORCE")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
            })
            .clone();
        if let Some(w) = force {
            return Some(w);
        }
        self.layer_sliding_window(layer)
    }

    /// Effective RoPE base for layer `il` (SWA layers carry their own base
    /// on Gemma-3: 10000 local vs 1e6 global).
    pub fn layer_rope_theta(&self, layer: usize) -> f32 {
        if self.layer_is_sliding(layer) {
            self.rope_theta_swa.unwrap_or(self.rope_theta)
        } else {
            self.rope_theta
        }
    }

    /// Effective attention scale for layer `il`.
    pub fn layer_attn_scale(&self, head_dim: usize) -> f32 {
        let denom = self.attn_scale_denominator.unwrap_or(head_dim as f32);
        1.0 / denom.sqrt()
    }

    /// Layer `il` applies RoPE (Llama-4 skips every `step`-th layer).
    pub fn layer_uses_rope(&self, layer: usize) -> bool {
        match self.no_rope_layer_step {
            Some(step) if step > 0 => (layer + 1) % step != 0,
            _ => true,
        }
    }

    pub fn num_attention_layers(&self) -> usize {
        match &self.layer_kinds {
            None => self.num_layers,
            Some(kinds) => kinds.iter().filter(|k| **k == LayerKind::Attention).count(),
        }
    }

    pub fn num_deltanet_layers(&self) -> usize {
        match &self.layer_kinds {
            None => 0,
            Some(kinds) => kinds.iter().filter(|k| **k == LayerKind::DeltaNet).count(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_head_dim_consistent(config: &ModelConfig) {
        assert_eq!(
            config.head_dim,
            config.hidden_size / config.num_attention_heads
        );
    }

    fn assert_kv_heads_valid(config: &ModelConfig) {
        assert!(config.num_kv_heads <= config.num_attention_heads);
        assert_eq!(config.num_attention_heads % config.num_kv_heads, 0);
    }

    #[test]
    fn test_llama2_7b_preset() {
        let c = ModelConfig::llama2_7b();
        assert_eq!(c.hidden_size, 4096);
        assert_eq!(c.num_attention_heads, 32);
        assert_eq!(c.num_kv_heads, 32);
        assert_eq!(c.num_layers, 32);
        assert_eq!(c.vocab_size, 32000);
        assert_head_dim_consistent(&c);
        assert_kv_heads_valid(&c);
        assert!(c.quantization.is_none());
    }

    #[test]
    fn test_micro_llama_preset() {
        let c = ModelConfig::micro_llama();
        assert_eq!(c.hidden_size, 1024);
        assert_eq!(c.num_attention_heads, 16);
        assert_eq!(c.num_kv_heads, 4);
        assert_eq!(c.num_layers, 12);
        assert_head_dim_consistent(&c);
        assert_kv_heads_valid(&c);
    }

    #[test]
    fn test_tiny_test_preset() {
        let c = ModelConfig::tiny_test();
        assert_eq!(c.hidden_size, 64);
        assert_eq!(c.num_attention_heads, 4);
        assert_eq!(c.num_kv_heads, 4);
        assert_eq!(c.num_layers, 2);
        assert_eq!(c.vocab_size, 256);
        assert_head_dim_consistent(&c);
        assert_kv_heads_valid(&c);
    }

    #[test]
    fn test_quant_config_gptq() {
        let q = QuantConfig::gptq(4, 128);
        assert_eq!(q.format, QuantFormat::Gptq);
        assert_eq!(q.bits, 4);
        assert_eq!(q.group_size, 128);
        assert!(q.symmetric);
    }

    #[test]
    fn test_quant_config_awq() {
        let q = QuantConfig::awq(4, 128);
        assert_eq!(q.format, QuantFormat::Awq);
        assert_eq!(q.bits, 4);
        assert_eq!(q.group_size, 128);
        assert!(!q.symmetric);
    }

    #[test]
    fn test_quant_config_gguf() {
        let q = QuantConfig::gguf(4);
        assert_eq!(q.format, QuantFormat::Gguf);
        assert_eq!(q.bits, 4);
        assert_eq!(q.group_size, 32);
        assert!(q.symmetric);
    }

    #[test]
    fn test_from_hf_json_llama_style() {
        let json = r#"{
            "hidden_size": 4096,
            "intermediate_size": 11008,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "num_hidden_layers": 32,
            "vocab_size": 32000,
            "max_position_embeddings": 4096,
            "rms_norm_eps": 1e-5,
            "rope_theta": 500000.0
        }"#;
        let c = ModelConfig::from_hf_json(json).unwrap();
        assert_eq!(c.hidden_size, 4096);
        assert_eq!(c.num_attention_heads, 32);
        assert_eq!(c.num_kv_heads, 8);
        assert_eq!(c.num_layers, 32);
        assert_eq!(c.vocab_size, 32000);
        assert_eq!(c.max_seq_len, 4096);
        assert_eq!(c.head_dim, 128);
        assert_eq!(c.rope_theta, 500000.0);
        assert!(c.quantization.is_none());
        assert_eq!(c.tensor_parallel_size, 1);
        assert_head_dim_consistent(&c);
    }

    #[test]
    fn test_from_hf_json_no_gqa() {
        let json = r#"{
            "hidden_size": 768,
            "intermediate_size": 3072,
            "num_attention_heads": 12,
            "num_hidden_layers": 12,
            "vocab_size": 30522
        }"#;
        let c = ModelConfig::from_hf_json(json).unwrap();
        assert_eq!(c.num_kv_heads, 12);
        assert_eq!(c.max_seq_len, 4096);
        assert_eq!(c.rope_theta, 10000.0);
        assert_eq!(c.layer_norm_eps, 1e-5);
        assert_head_dim_consistent(&c);
        assert_kv_heads_valid(&c);
    }

    #[test]
    fn test_from_hf_json_bitnet() {
        let json = r#"{
            "model_type": "bitnet",
            "hidden_size": 2560,
            "intermediate_size": 6912,
            "num_attention_heads": 20,
            "num_key_value_heads": 5,
            "num_hidden_layers": 30,
            "vocab_size": 128256,
            "hidden_act": "relu2",
            "rms_norm_eps": 1e-5,
            "max_position_embeddings": 4096,
            "rope_theta": 500000.0
        }"#;
        let c = ModelConfig::from_hf_json(json).unwrap();
        assert_eq!(c.hidden_size, 2560);
        assert_eq!(c.intermediate_size, 6912);
        assert_eq!(c.num_attention_heads, 20);
        assert_eq!(c.num_kv_heads, 5);
        assert_eq!(c.num_layers, 30);
        assert_eq!(c.vocab_size, 128256);
        assert_eq!(c.hidden_act, HiddenAct::SquaredRelu);
        assert!(c.quantization.is_some());
        let q = c.quantization.unwrap();
        assert_eq!(q.format, QuantFormat::Tq2);
        assert_eq!(q.bits, 2);
    }

    #[test]
    fn test_from_hf_json_missing_required_field() {
        let json = r#"{"hidden_size": 4096}"#;
        let err = ModelConfig::from_hf_json(json).unwrap_err();
        assert!(err.to_string().contains("missing required field"));
    }

    #[test]
    fn test_from_hf_json_malformed() {
        let err = ModelConfig::from_hf_json("not json").unwrap_err();
        assert!(matches!(err, ConfigError::Json(_)));
    }

    #[test]
    fn test_architecture_from_gguf_name() {
        assert_eq!(Architecture::from_gguf_name("llama"), Architecture::Llama);
        assert_eq!(Architecture::from_gguf_name("qwen2"), Architecture::Llama);
        assert_eq!(Architecture::from_gguf_name("qwen3"), Architecture::Llama);
        assert_eq!(Architecture::from_gguf_name("mistral"), Architecture::Llama);
        assert_eq!(Architecture::from_gguf_name("bitnet"), Architecture::Llama);
        // The tempura#62 fallthrough hazard, pinned: `matmulfree` is its
        // OWN arm — it must never resolve to Llama (which would silently
        // build a transformer forward over recurrent weights).
        assert_eq!(
            Architecture::from_gguf_name("matmulfree"),
            Architecture::MatmulFree
        );
        assert_ne!(
            Architecture::from_gguf_name("matmulfree"),
            Architecture::Llama
        );
        assert_eq!(Architecture::from_gguf_name("gpt2"), Architecture::Gpt2);
        assert_eq!(Architecture::from_gguf_name("gptj"), Architecture::Gpt2);
        assert_eq!(Architecture::from_gguf_name("gptneox"), Architecture::Gpt2);
        assert_eq!(
            Architecture::from_gguf_name("starcoder"),
            Architecture::Gpt2
        );
        assert_eq!(Architecture::from_gguf_name("phi2"), Architecture::Phi);
        assert_eq!(Architecture::from_gguf_name("phi3"), Architecture::Phi);
        assert_eq!(Architecture::from_gguf_name("gemma"), Architecture::Gemma);
        assert_eq!(Architecture::from_gguf_name("gemma2"), Architecture::Gemma);
        assert_eq!(Architecture::from_gguf_name("falcon"), Architecture::Falcon);
        assert_eq!(Architecture::from_gguf_name("mpt"), Architecture::Mpt);
        assert_eq!(
            Architecture::from_gguf_name("unknown_arch"),
            Architecture::Llama
        );
    }

    #[test]
    fn test_from_hf_json_gpt2_hidden_act() {
        let json = r#"{
            "model_type": "gpt2",
            "hidden_size": 768,
            "intermediate_size": 3072,
            "num_attention_heads": 12,
            "num_hidden_layers": 12,
            "vocab_size": 50257,
            "hidden_act": "gelu_new"
        }"#;
        let c = ModelConfig::from_hf_json(json).unwrap();
        assert_eq!(c.hidden_act, HiddenAct::Gelu);
        assert_eq!(c.architecture, Architecture::Gpt2);
    }

    #[test]
    fn test_from_hf_json_gemma_hidden_act() {
        let json = r#"{
            "model_type": "gemma",
            "hidden_size": 2048,
            "intermediate_size": 16384,
            "num_attention_heads": 8,
            "num_hidden_layers": 18,
            "vocab_size": 256000,
            "hidden_act": "geglu"
        }"#;
        let c = ModelConfig::from_hf_json(json).unwrap();
        assert_eq!(c.hidden_act, HiddenAct::GeGLU);
        assert_eq!(c.architecture, Architecture::Gemma);
    }

    #[test]
    fn test_from_hf_json_gemma4_text_config() {
        // E2B-shaped (scaled down): nested text_config, layer_types array,
        // dual head dims, KV-shared layers, PLE, double-wide MLP.
        let json = r#"{
            "model_type": "gemma4",
            "text_config": {
                "model_type": "gemma4_text",
                "hidden_size": 1536,
                "intermediate_size": 6144,
                "num_attention_heads": 8,
                "num_key_value_heads": 1,
                "num_hidden_layers": 10,
                "vocab_size": 262144,
                "max_position_embeddings": 131072,
                "head_dim": 256,
                "global_head_dim": 512,
                "hidden_size_per_layer_input": 256,
                "num_kv_shared_layers": 4,
                "use_double_wide_mlp": true,
                "sliding_window": 512,
                "rms_norm_eps": 1e-6,
                "hidden_activation": "gelu_pytorch_tanh",
                "final_logit_softcapping": 30.0,
                "layer_types": ["sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention"],
                "rope_parameters": {
                    "full_attention": {"rope_theta": 1000000.0, "partial_rotary_factor": 0.25, "rope_type": "proportional"},
                    "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}
                }
            }
        }"#;
        let c = ModelConfig::from_hf_json(json).unwrap();
        let g = c.gemma4.as_ref().expect("gemma4 extras");
        assert_eq!(c.architecture, Architecture::Gemma);
        assert_eq!(c.hidden_act, HiddenAct::GeGLU);
        assert!(c.use_qk_norm);
        assert!(!c.rmsnorm_offset, "gemma4 norms carry no (1+w) offset");
        assert!(c.embedding_scale);
        assert_eq!(c.head_dim, 512, "head_dim is the FULL-attention dim");
        assert_eq!(g.head_dim_swa, 256);
        assert_eq!(g.head_dim_full, 512);
        assert_eq!(g.rot_pairs_full, 64, "512 * 0.25 / 2");
        assert_eq!(g.kv_shared_layers, 4);
        assert_eq!(g.ple_dim, 256);
        assert_eq!(
            g.ffn_sizes,
            vec![6144; 6]
                .into_iter()
                .chain(vec![12288; 4])
                .collect::<Vec<_>>()
        );
        assert_eq!(c.layer_rope_theta(0), 10000.0, "SWA theta");
        assert_eq!(c.layer_rope_theta(4), 1000000.0, "full theta");
        assert_eq!(c.layer_attn_scale(512), 1.0, "self.scaling = 1.0");
        assert_eq!(c.layer_attn_scale(256), 1.0);
        assert_eq!(c.layer_head_dim(0), 256);
        assert_eq!(c.layer_head_dim(4), 512);
        assert_eq!(c.kv_cache_slot_count(), 6);
        assert_eq!(c.layer_kv_slot(5), 5, "own layer");
        // Shared SWA layer 6 reads slot 6-2=4 (SWA); shared full layer 9
        // reads slot 6-1=5 (full).
        assert_eq!(c.layer_kv_slot(6), 4);
        assert_eq!(c.layer_kv_slot(9), 5);
        assert!(!c.layer_has_own_kv(9));
        assert!(c.layer_has_own_kv(5));
        assert_eq!(c.kv_cache_head_dims(), vec![256, 256, 256, 256, 512, 256]);
        assert_eq!(c.final_logit_softcapping, Some(30.0));
    }

    #[test]
    fn test_gemma4_swa_pattern_layers() {
        let mut c = ModelConfig::tiny_test();
        c.sliding_window = Some(8);
        c.gemma4 = Some(crate::config::Gemma4Extras {
            swa_pattern: vec![true, true, true, true, false],
            head_dim_swa: 16,
            head_dim_full: 16,
            rot_pairs_full: 4,
            kv_shared_layers: 0,
            ple_dim: 0,
            ffn_sizes: vec![32; 5],
        });
        c.num_layers = 5;
        for il in 0..5 {
            assert_eq!(c.layer_is_sliding(il), il != 4);
        }
    }

    #[test]
    fn test_tiny_gemma_preset() {
        let c = ModelConfig::tiny_gemma();
        assert_eq!(c.architecture, Architecture::Gemma);
        assert_eq!(c.hidden_act, HiddenAct::GeGLU);
        assert!(!c.use_layernorm);
        assert!(c.rmsnorm_offset);
        assert!(c.embedding_scale);
        assert!(!c.parallel_attn_ffn);
        assert!(c.attn_logit_softcapping.is_none());
    }

    #[test]
    fn test_tiny_phi_preset() {
        let c = ModelConfig::tiny_phi();
        assert_eq!(c.architecture, Architecture::Phi);
        assert_eq!(c.hidden_act, HiddenAct::Gelu);
        assert!(c.use_layernorm);
        assert!(!c.rmsnorm_offset);
        assert!(c.parallel_attn_ffn);
    }

    #[test]
    fn test_effective_layer_window_delegates_without_env() {
        // #27: with no override envs set, the effective window IS the
        // declared one at every layer -- the Phi class (pattern-less
        // window) windows EVERY layer. The env arms are proven by the
        // fresh-process wiring children (model::tests::swa_bisect_wiring);
        // the OnceLock caches make in-process env flips unreliable.
        let mut c = ModelConfig::tiny_test();
        c.num_layers = 3;
        c.sliding_window = Some(8);
        for layer in 0..c.num_layers {
            assert_eq!(c.effective_layer_window(layer), Some(8), "layer {layer}");
        }
        c.sliding_window = None;
        for layer in 0..c.num_layers {
            assert_eq!(c.effective_layer_window(layer), None, "layer {layer}");
        }
    }

    #[test]
    fn test_from_hf_json_gemma_arch_fields() {
        let json = r#"{
            "model_type": "gemma",
            "hidden_size": 2048,
            "intermediate_size": 16384,
            "num_attention_heads": 8,
            "num_hidden_layers": 18,
            "vocab_size": 256000,
            "hidden_act": "geglu"
        }"#;
        let c = ModelConfig::from_hf_json(json).unwrap();
        assert!(c.rmsnorm_offset, "Gemma must have rmsnorm_offset");
        assert!(c.embedding_scale, "Gemma must have embedding_scale");
        assert!(
            !c.parallel_attn_ffn,
            "Gemma must NOT have parallel_attn_ffn"
        );
        assert!(!c.use_layernorm);
    }

    #[test]
    fn test_from_hf_json_gemma2_softcapping() {
        let json = r#"{
            "model_type": "gemma2",
            "hidden_size": 2304,
            "intermediate_size": 9216,
            "num_attention_heads": 8,
            "num_hidden_layers": 26,
            "vocab_size": 256000,
            "hidden_act": "geglu",
            "attn_logit_softcapping": 50.0
        }"#;
        let c = ModelConfig::from_hf_json(json).unwrap();
        assert_eq!(c.architecture, Architecture::Gemma);
        assert!(c.rmsnorm_offset);
        assert_eq!(c.attn_logit_softcapping, Some(50.0));
    }

    #[test]
    fn test_presets_have_llama_architecture() {
        assert_eq!(ModelConfig::llama2_7b().architecture, Architecture::Llama);
        assert_eq!(ModelConfig::micro_llama().architecture, Architecture::Llama);
        assert_eq!(ModelConfig::tiny_test().architecture, Architecture::Llama);
    }

    #[test]
    fn test_from_hf_json_qwen3() {
        let json = r#"{
            "model_type": "qwen3",
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "num_hidden_layers": 28,
            "vocab_size": 151936,
            "head_dim": 128,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "max_position_embeddings": 40960
        }"#;
        let c = ModelConfig::from_hf_json(json).unwrap();
        assert_eq!(c.architecture, Architecture::Llama);
        assert_eq!(c.rope_type, RopeType::Neox);
        assert!(c.use_qk_norm, "Qwen3 must enable qk_norm");
        assert_eq!(c.n_experts, 0);
        assert_eq!(c.head_dim, 128);
    }

    #[test]
    fn test_from_hf_json_qwen3moe() {
        let json = r#"{
            "model_type": "qwen3moe",
            "hidden_size": 2048,
            "moe_intermediate_size": 768,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "num_hidden_layers": 28,
            "vocab_size": 151936,
            "num_experts": 128,
            "num_experts_per_tok": 8,
            "norm_topk_prob": true
        }"#;
        let c = ModelConfig::from_hf_json(json).unwrap();
        assert_eq!(c.architecture, Architecture::Llama);
        assert!(c.use_qk_norm);
        assert_eq!(c.n_experts, 128);
        assert_eq!(c.n_experts_used, 8);
        assert_eq!(c.intermediate_size, 768, "moe_intermediate_size fallback");
    }

    #[test]
    fn test_from_hf_json_gemma3_interleave() {
        let json = r#"{
            "model_type": "gemma3",
            "hidden_size": 1152,
            "intermediate_size": 6912,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "num_hidden_layers": 26,
            "vocab_size": 262144,
            "head_dim": 256,
            "query_pre_attn_scalar": 256,
            "hidden_act": "geglu",
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "rope_local_base_freq": 10000.0,
            "sliding_window": 1024,
            "sliding_window_pattern": 6
        }"#;
        let c = ModelConfig::from_hf_json(json).unwrap();
        assert_eq!(c.architecture, Architecture::Gemma);
        assert_eq!(c.sliding_window, Some(1024));
        assert_eq!(c.sliding_window_pattern, Some(6));
        assert_eq!(c.rope_theta_swa, Some(10000.0));
        assert_eq!(c.attn_scale_denominator, Some(256.0));
        assert_eq!(c.hidden_act, HiddenAct::GeGLU);
        // 5:1 interleave: layers 0-4 SWA, layer 5 global (llama.cpp
        // set_swa_pattern(n, dense_first=false): il % n < n - 1).
        for il in 0..26 {
            let expect_swa = il % 6 < 5;
            assert_eq!(
                c.layer_is_sliding(il),
                expect_swa,
                "layer {il} sliding={expect_swa}"
            );
            assert_eq!(
                c.layer_sliding_window(il),
                if expect_swa { Some(1024) } else { None }
            );
        }
        assert_eq!(c.layer_rope_theta(0), 10000.0);
        assert_eq!(c.layer_rope_theta(5), 1000000.0);
        assert!((c.layer_attn_scale(256) - 1.0 / 256.0f32.sqrt()).abs() < 1e-9);
    }

    #[test]
    fn test_from_hf_json_gemma3_27b_scale_rule() {
        // Without query_pre_attn_scalar, the 62-layer (27B) model uses
        // hidden/heads as the scale denominator (llama.cpp).
        let json = r#"{
            "model_type": "gemma3",
            "hidden_size": 5376,
            "intermediate_size": 28672,
            "num_attention_heads": 32,
            "num_key_value_heads": 16,
            "num_hidden_layers": 62,
            "vocab_size": 262144,
            "head_dim": 128,
            "sliding_window": 1024,
            "sliding_window_pattern": 6
        }"#;
        let c = ModelConfig::from_hf_json(json).unwrap();
        assert_eq!(c.attn_scale_denominator, Some(5376.0 / 32.0));
    }

    #[test]
    fn test_from_hf_json_llama4_pattern() {
        let json = r#"{
            "model_type": "llama4",
            "hidden_size": 5120,
            "intermediate_size": 8192,
            "num_attention_heads": 40,
            "num_key_value_heads": 8,
            "num_hidden_layers": 48,
            "vocab_size": 202048,
            "head_dim": 128,
            "interleave_moe_layer_step": 1,
            "sliding_window": 8192
        }"#;
        let c = ModelConfig::from_hf_json(json).unwrap();
        assert_eq!(c.architecture, Architecture::Llama);
        assert_eq!(c.rope_type, RopeType::Norm, "llama4 is a NORM-rope arch");
        assert_eq!(c.no_rope_layer_step, Some(4));
        // llama.cpp rope_pattern: (il + 1) % step != 0 -> layers 3, 7, 11...
        // skip RoPE.
        assert!(c.layer_uses_rope(0));
        assert!(!c.layer_uses_rope(3));
        assert!(c.layer_uses_rope(4));
        assert!(!c.layer_uses_rope(7));
        assert_eq!(c.sliding_window_pattern, Some(4));
        assert!(c.layer_is_sliding(0));
        assert!(!c.layer_is_sliding(3));
    }

    #[test]
    fn test_sliding_window_without_pattern_applies_to_all_layers() {
        let mut c = ModelConfig::tiny_test();
        c.sliding_window = Some(64);
        assert!(c.layer_is_sliding(0));
        assert!(c.layer_is_sliding(1));
        assert_eq!(c.layer_sliding_window(1), Some(64));
        // No window configured at all.
        let plain = ModelConfig::tiny_test();
        assert!(!plain.layer_is_sliding(0));
        assert_eq!(plain.layer_sliding_window(0), None);
    }

    #[test]
    fn test_cache_layer_map_all_attention() {
        let cfg = ModelConfig::tiny_test();
        let map = cfg.cache_layer_map();
        assert_eq!(map, vec![Some(0), Some(1)]);
        assert_eq!(cfg.num_attention_layers(), 2);
        assert_eq!(cfg.num_deltanet_layers(), 0);
    }

    #[test]
    fn test_cache_layer_map_hybrid() {
        let mut cfg = ModelConfig::tiny_test();
        cfg.num_layers = 4;
        cfg.layer_kinds = Some(vec![
            LayerKind::DeltaNet,
            LayerKind::DeltaNet,
            LayerKind::DeltaNet,
            LayerKind::Attention,
        ]);
        let map = cfg.cache_layer_map();
        assert_eq!(map, vec![None, None, None, Some(0)]);
        assert_eq!(cfg.num_attention_layers(), 1);
        assert_eq!(cfg.num_deltanet_layers(), 3);
    }

    #[test]
    fn test_cache_layer_map_interleaved() {
        let mut cfg = ModelConfig::tiny_test();
        cfg.num_layers = 8;
        cfg.layer_kinds = Some(vec![
            LayerKind::DeltaNet,
            LayerKind::DeltaNet,
            LayerKind::DeltaNet,
            LayerKind::Attention,
            LayerKind::DeltaNet,
            LayerKind::DeltaNet,
            LayerKind::DeltaNet,
            LayerKind::Attention,
        ]);
        let map = cfg.cache_layer_map();
        assert_eq!(
            map,
            vec![None, None, None, Some(0), None, None, None, Some(1)]
        );
        assert_eq!(cfg.num_attention_layers(), 2);
        assert_eq!(cfg.num_deltanet_layers(), 6);
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    fn gemma4_test_cfg() -> ModelConfig {
        let mut cfg = ModelConfig::llama2_7b();
        cfg.num_layers = 6;
        cfg.num_kv_heads = 2;
        cfg.head_dim = 16;
        cfg.sliding_window = Some(64);
        cfg.gemma4 = Some(Gemma4Extras {
            swa_pattern: vec![true, false, true, false, true, false],
            head_dim_swa: 8,
            head_dim_full: 16,
            rot_pairs_full: 4,
            kv_shared_layers: 2,
            ple_dim: 4,
            ffn_sizes: vec![32, 32, 32, 32, 64, 64],
        });
        cfg
    }

    /// Gemma-4 KV-slot indirection: for EVERY layer of a well-formed
    /// config, layer_kv_slot lands inside the slot count, own-KV layers
    /// map identity, and shared layers read an own-KV source slot.
    #[kani::proof]
    fn gemma4_layer_kv_slot_in_bounds() {
        let cfg = gemma4_test_cfg();
        let layer: usize = kani::any();
        kani::assume(layer < cfg.num_layers);
        let n_own = cfg.num_layers - 2;
        let slot = cfg.layer_kv_slot(layer);
        assert!(slot < cfg.kv_cache_slot_count());
        assert!(cfg.kv_cache_slot_count() == n_own);
        if layer < n_own {
            assert!(slot == layer);
            assert!(cfg.layer_has_own_kv(layer));
        } else {
            assert!(!cfg.layer_has_own_kv(layer));
            // shared SWA layer reads the last own SWA slot, shared full
            // layer the last own full slot
            if cfg.layer_is_sliding(layer) {
                assert!(slot == n_own - 2);
                assert!(cfg.layer_is_sliding(slot));
            } else {
                assert!(slot == n_own - 1);
                assert!(!cfg.layer_is_sliding(slot));
            }
        }
    }

    /// Per-slot head dims: the mixed-dim KV pool table matches
    /// layer_head_dim on every slot and every entry is positive.
    #[kani::proof]
    fn gemma4_kv_cache_head_dims_match() {
        let cfg = gemma4_test_cfg();
        let dims = cfg.kv_cache_head_dims();
        assert!(dims.len() == cfg.kv_cache_slot_count());
        for slot in 0..dims.len() {
            assert!(dims[slot] == cfg.layer_head_dim(slot));
            assert!(dims[slot] >= 1);
        }
    }

    /// layer_head_dim / layer_sliding_window / layer_ffn_size are
    /// consistent with the SWA pattern array for every layer.
    #[kani::proof]
    fn gemma4_layer_helpers_consistent() {
        let cfg = gemma4_test_cfg();
        let g4 = cfg.gemma4.as_ref().unwrap();
        let layer: usize = kani::any();
        kani::assume(layer < cfg.num_layers);
        let sliding = cfg.layer_is_sliding(layer);
        assert!(sliding == g4.swa_pattern[layer]);
        assert!(
            cfg.layer_head_dim(layer)
                == if sliding {
                    g4.head_dim_swa
                } else {
                    g4.head_dim_full
                }
        );
        if sliding {
            assert!(cfg.layer_sliding_window(layer).is_some());
        }
        assert!(cfg.layer_ffn_size(layer) == g4.ffn_sizes[layer]);
    }

    /// MALFORMED-CONFIG PROBE (recorded gap): a shared SWA layer with
    /// n_own < 2 underflows `n_own - 2` in layer_kv_slot. Real configs
    /// (E2B: 15 own / 20 shared) never hit it, but nothing in the GGUF
    /// path validates kv_shared_layers against the pattern -- a
    /// hand-crafted metadata file panics (debug) / reads OOB (release).
    /// This harness pins the boundary: the assertion holds exactly when
    /// n_own >= 2.
    #[kani::proof]
    fn gemma4_kv_slot_underflow_boundary() {
        let mut cfg = gemma4_test_cfg();
        let kv_shared: usize = kani::any();
        kani::assume(kv_shared >= 4 && kv_shared <= 5); // n_own in {1, 2}
        cfg.gemma4.as_mut().unwrap().kv_shared_layers = kv_shared;
        let n_own = cfg.num_layers - kv_shared;
        let layer = cfg.num_layers - 1; // shared, pattern[5] = false (full)
        if n_own >= 2 {
            let slot = cfg.layer_kv_slot(layer);
            assert!(slot < cfg.kv_cache_slot_count());
        }
        // n_own == 1 with a shared SWA layer (pattern[..] = true) is the
        // underflow case -- left as the recorded gap, not asserted here.
    }
}
