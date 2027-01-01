pub mod architecture;
pub mod batch_invariant;
pub mod config;
#[cfg(feature = "cutile")]
pub mod cutile_gpu_forward;
#[cfg(feature = "cutile")]
pub mod cutile_kv_cache;
pub mod deltanet_host;
pub mod deltanet_state;
pub mod disaggregated;
pub mod dual_pipeline;
pub mod eagle;
pub mod ep;
pub mod eval;
pub mod eval_pd;
pub mod gguf_loader;
pub mod gpu_page_pool;
pub mod hadamard;
pub mod kv_cache;
pub mod loader;
pub mod lora;
pub mod marlin_staging;
pub mod mla;
pub mod mlgru;
pub mod model;
pub mod moe;
pub mod multi_token;
pub mod nemochonk;
#[cfg(feature = "cutile")]
pub mod nemochonk_gpu;
pub mod net_transfer;
#[cfg(feature = "nixl")]
pub mod nixl_backend;
#[cfg(feature = "npu-intel")]
pub mod npu;
pub mod pipeline;
pub mod prefix_cache;
pub mod q6k_encode;
pub mod qwen4;
pub mod schema;
pub mod session;
pub mod speculative;
pub mod spm_tokenizer;
pub mod tokenizer;
pub mod tool_call;
pub mod tp;
pub mod trace;
pub mod trace_diff;
pub mod w4a16;
pub mod weights;

pub use config::{ConfigError, ModelConfig, QuantConfig, QuantFormat};
#[cfg(feature = "cutile")]
pub use cutile_gpu_forward::CutileGpuModel;
pub use kv_cache::{
    new_shared_prefix_cache_with_budget, BlockTable, Fp8PagedKvCache, HydrateError, KvCache,
    KvCachePool, KvSnapshot, PageAllocator, PagedKvCache, PoolError, PrefixCacheTable, PrefixMatch,
    SharedPrefixCache, DEFAULT_BLOCK_SIZE, DEFAULT_PREFIX_CACHE_MAX_TOKENS,
};
#[cfg(feature = "cutile")]
pub use model::CutileInferenceWrapper;
pub use model::{BatchDecodeOutput, InferenceModel, TokenLogprob, TopLogprob, TransformerModel};
pub use prefix_cache::{
    new_shared_prefix_block_table, BlockSpec, PrefixBlockTable, SharedPrefixBlockTable,
    PREFIX_BLOCK_SIZE,
};
pub use session::InferenceSession;
pub use tokenizer::{ChatMessageInput, ChatTemplate};
pub use trace::{
    EdgeMetrics, InferenceTrace, LayerSnapshot, NormStats, SamplingSnapshot, TimingInfo,
    TraceDecodeError, TraceLevel, TRACE_FORMAT_VERSION, TRACE_MAGIC,
};
pub use trace_diff::{diff_traces, DivergenceLevel, TraceDiff};
pub use weights::{ModelWeights, QuantizedWeights};
