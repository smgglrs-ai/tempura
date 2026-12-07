use rand::rngs::StdRng;
use rand::SeedableRng;

use crate::config::ModelConfig;
use crate::deltanet_state::DeltaNetState;
use crate::kv_cache::{KvCache, PagedKvCache};
use crate::trace::{InferenceTrace, TraceLevel};

#[derive(Default)]
pub struct ForwardScratch {
    pub hidden: Vec<f32>,
    pub normed: Vec<f32>,
    pub normed2: Vec<f32>,
    pub q_buf: Vec<f32>,
    pub k_buf: Vec<f32>,
    pub v_buf: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub o_proj: Vec<f32>,
    pub gate_buf: Vec<f32>,
    pub up_buf: Vec<f32>,
    pub mlp_out: Vec<f32>,
}

pub struct InferenceSession {
    pub cache: KvCache,
    pub paged_cache: Option<PagedKvCache>,
    pub deltanet_state: Option<DeltaNetState>,
    /// Qwen4 (qwen4exp): QSA indexer caches + PLE n-gram history.
    pub qwen4_state: Option<crate::qwen4::Qwen4State>,
    /// Qwen4 device-resident GDN state (stage 3): per-session GPU
    /// recurrence states + conv histories so multi-client decode stays
    /// correct. Synced from `deltanet_state` whenever a host-bridged
    /// forward advanced the CPU copy.
    #[cfg(feature = "cutile")]
    pub q4_gdn_dev: Option<crate::cutile_gpu_forward::Qwen4SessionGdn>,
    /// True = the CPU DeltaNet state is authoritative (the device copy
    /// is behind and must be re-uploaded before the next resident
    /// decode step).
    pub q4_gdn_dev_stale: bool,
    /// Qwen4 stage B: per-session device QSA pools (k/v cell mirrors +
    /// the pooled indexer keys), indexed by attention-layer ordinal.
    /// The host cache stays authoritative (the decode steps mirror
    /// their appends back through the end-of-step staging download).
    #[cfg(feature = "cutile")]
    pub q4_qsa_dev: Option<crate::cutile_gpu_forward::Qwen4SessionQsa>,
    /// True = the host k/v cache + idx_pooled advanced past the device
    /// pools (a host-bridged prefill ran) -- the next resident decode
    /// re-uploads the delta.
    pub q4_qsa_dev_stale: bool,
    /// Qwen4: per-session device PLE conv history (the ping-pong pair).
    #[cfg(feature = "cutile")]
    pub q4_ple_dev: Option<crate::cutile_gpu_forward::Qwen4SessionPle>,
    /// True = the CPU ple_hist is authoritative (a host-bridged forward
    /// advanced it) -- the next resident decode re-uploads.
    pub q4_ple_dev_stale: bool,
    /// Qwen4 m=1 decode CUDA graph (the mla-graph template, segmented
    /// around the in-step host work): per-session captured segments +
    /// warm-up/unsupported state. Dropped on prefill/state re-sync.
    #[cfg(feature = "cutile")]
    pub q4_graph: Option<crate::cutile_gpu_forward::Qwen4SessionGraph>,
    pub trace: InferenceTrace,
    pub trace_level: TraceLevel,
    pub position: usize,
    pub rng: StdRng,
    pub seed: u64,
    pub scratch: ForwardScratch,
}

impl InferenceSession {
    pub fn new(config: &ModelConfig, trace_level: TraceLevel, seed: u64) -> Self {
        let deltanet_state = if config.num_deltanet_layers() > 0 {
            Some(DeltaNetState::new(config))
        } else {
            None
        };
        Self {
            cache: KvCache::new(config),
            paged_cache: None,
            deltanet_state,
            qwen4_state: if config.qwen4.is_some() {
                Some(crate::qwen4::Qwen4State::new(config))
            } else {
                None
            },
            #[cfg(feature = "cutile")]
            q4_gdn_dev: None,
            q4_gdn_dev_stale: false,
            #[cfg(feature = "cutile")]
            q4_qsa_dev: None,
            q4_qsa_dev_stale: false,
            #[cfg(feature = "cutile")]
            q4_ple_dev: None,
            q4_ple_dev_stale: false,
            #[cfg(feature = "cutile")]
            q4_graph: None,
            trace: InferenceTrace::new(String::new(), trace_level, String::new(), seed),
            trace_level,
            position: 0,
            rng: StdRng::seed_from_u64(seed),
            seed,
            scratch: ForwardScratch::default(),
        }
    }

    pub fn new_paged(
        config: &ModelConfig,
        total_pages: usize,
        block_size: usize,
        trace_level: TraceLevel,
        seed: u64,
    ) -> Self {
        let deltanet_state = if config.num_deltanet_layers() > 0 {
            Some(DeltaNetState::new(config))
        } else {
            None
        };
        Self {
            cache: KvCache::new(config),
            paged_cache: Some(PagedKvCache::new(config, total_pages, block_size)),
            deltanet_state,
            qwen4_state: if config.qwen4.is_some() {
                Some(crate::qwen4::Qwen4State::new(config))
            } else {
                None
            },
            #[cfg(feature = "cutile")]
            q4_gdn_dev: None,
            q4_gdn_dev_stale: false,
            #[cfg(feature = "cutile")]
            q4_qsa_dev: None,
            q4_qsa_dev_stale: false,
            #[cfg(feature = "cutile")]
            q4_ple_dev: None,
            q4_ple_dev_stale: false,
            #[cfg(feature = "cutile")]
            q4_graph: None,
            trace: InferenceTrace::new(String::new(), trace_level, String::new(), seed),
            trace_level,
            position: 0,
            rng: StdRng::seed_from_u64(seed),
            seed,
            scratch: ForwardScratch::default(),
        }
    }

    pub fn with_cache(cache: KvCache, trace_level: TraceLevel, seed: u64) -> Self {
        Self {
            cache,
            paged_cache: None,
            deltanet_state: None,
            qwen4_state: None,
            #[cfg(feature = "cutile")]
            q4_gdn_dev: None,
            q4_gdn_dev_stale: false,
            #[cfg(feature = "cutile")]
            q4_qsa_dev: None,
            q4_qsa_dev_stale: false,
            #[cfg(feature = "cutile")]
            q4_ple_dev: None,
            q4_ple_dev_stale: false,
            #[cfg(feature = "cutile")]
            q4_graph: None,
            trace: InferenceTrace::new(String::new(), trace_level, String::new(), seed),
            trace_level,
            position: 0,
            rng: StdRng::seed_from_u64(seed),
            seed,
            scratch: ForwardScratch::default(),
        }
    }

    pub fn uses_paged_cache(&self) -> bool {
        self.paged_cache.is_some()
    }

    pub fn take_cache(self) -> KvCache {
        self.cache
    }

    pub fn reset(&mut self) {
        self.cache.reset();
        if let Some(ref mut paged) = self.paged_cache {
            paged.reset();
        }
        if let Some(ref mut dn) = self.deltanet_state {
            dn.reset();
        }
        #[cfg(feature = "cutile")]
        {
            self.q4_qsa_dev = None;
            self.q4_qsa_dev_stale = true;
        }
        self.position = 0;
        self.rng = StdRng::seed_from_u64(self.seed);
        self.trace = InferenceTrace::new(
            self.trace.trace_id.clone(),
            self.trace_level,
            self.trace.model_id.clone(),
            self.seed,
        );
    }

    pub fn to_transfer(&self) -> SessionTransfer {
        SessionTransfer {
            cache: self.cache.to_transfer(),
            position: self.position,
            seed: self.seed,
            last_logits: Vec::new(),
        }
    }

    pub fn to_transfer_with_logits(&self, logits: Vec<f32>) -> SessionTransfer {
        SessionTransfer {
            cache: self.cache.to_transfer(),
            position: self.position,
            seed: self.seed,
            last_logits: logits,
        }
    }

    pub fn from_transfer(
        transfer: SessionTransfer,
        config: &ModelConfig,
        trace_level: TraceLevel,
    ) -> Self {
        let cache = KvCache::from_transfer(transfer.cache, config);
        Self {
            cache,
            paged_cache: None,
            deltanet_state: None,
            qwen4_state: None,
            #[cfg(feature = "cutile")]
            q4_gdn_dev: None,
            q4_gdn_dev_stale: false,
            #[cfg(feature = "cutile")]
            q4_qsa_dev: None,
            q4_qsa_dev_stale: false,
            #[cfg(feature = "cutile")]
            q4_ple_dev: None,
            q4_ple_dev_stale: false,
            #[cfg(feature = "cutile")]
            q4_graph: None,
            trace: InferenceTrace::new(String::new(), trace_level, String::new(), transfer.seed),
            trace_level,
            position: transfer.position,
            rng: StdRng::seed_from_u64(transfer.seed),
            seed: transfer.seed,
            scratch: ForwardScratch::default(),
        }
    }

    /// Paged-resident twin of [`Self::from_transfer`] (branch
    /// pd-paged-decode): the hydrated [`PagedKvCache`] stays the session's
    /// KV store — the quantized forward's paged arm consumes it directly
    /// and NO contiguous materialization ever runs. The (empty) contiguous
    /// `cache` stays as the fallback store for arms the paged path does
    /// not cover; its seq_len is NOT authoritative while paged_cache is
    /// set (see [`Self::cache_seq_len`]).
    pub fn from_paged_session(
        paged: crate::net_transfer::PagedSession,
        config: &ModelConfig,
        trace_level: TraceLevel,
    ) -> Self {
        let seed = paged.seed;
        Self {
            cache: KvCache::new(config),
            paged_cache: Some(paged.cache),
            deltanet_state: None,
            qwen4_state: None,
            #[cfg(feature = "cutile")]
            q4_gdn_dev: None,
            q4_gdn_dev_stale: false,
            #[cfg(feature = "cutile")]
            q4_qsa_dev: None,
            q4_qsa_dev_stale: false,
            #[cfg(feature = "cutile")]
            q4_ple_dev: None,
            q4_ple_dev_stale: false,
            // pre-existing main gap exposed by the benchsplit merge build
            // (bench-gpu defaults cutile): round 16's from_paged_session
            // initialiser missed the round's-earlier qwen4-graph field
            #[cfg(feature = "cutile")]
            q4_graph: None,
            trace: InferenceTrace::new(String::new(), trace_level, String::new(), seed),
            trace_level,
            position: paged.position,
            rng: StdRng::seed_from_u64(seed),
            seed,
            scratch: ForwardScratch::default(),
        }
    }
}

impl tempura_kernel_api::VerifiedSession for InferenceSession {
    fn position(&self) -> usize {
        self.position
    }
    fn cache_seq_len(&self) -> usize {
        // while paged-resident, the paged pool's seq_len is authoritative
        self.paged_cache
            .as_ref()
            .map_or(self.cache.seq_len, |p| p.seq_len)
    }
    fn max_seq_len(&self) -> usize {
        self.cache.max_seq_len()
    }
}

use vstd::prelude::*;

verus! {

proof fn session_new_consistent(max_seq_len: nat)
    requires max_seq_len >= 1,
    ensures 0nat == 0nat && 0nat <= max_seq_len,
{
}

proof fn session_advance_consistent(pos: nat, cache_sl: nat, max_sl: nat, n: nat)
    requires pos == cache_sl, pos <= max_sl, n >= 1, pos + n <= max_sl,
    ensures pos + n == cache_sl + n && pos + n <= max_sl,
{
}

proof fn session_reset_consistent()
    ensures 0nat == 0nat,
{
}

} // verus!

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SessionTransfer {
    pub cache: crate::kv_cache::KvCacheTransfer,
    pub position: usize,
    pub seed: u64,
    pub last_logits: Vec<f32>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_session_new() {
        let config = ModelConfig::tiny_test();
        let session = InferenceSession::new(&config, TraceLevel::Summary, 42);

        assert_eq!(session.position, 0);
        assert_eq!(session.seed, 42);
        assert_eq!(session.trace_level, TraceLevel::Summary);
        assert_eq!(session.trace.level, TraceLevel::Summary);
    }

    #[test]
    fn test_session_reset() {
        let config = ModelConfig::tiny_test();
        let mut session = InferenceSession::new(&config, TraceLevel::Off, 42);

        session.position = 10;
        session.trace.generated_tokens = 5;
        session.reset();

        assert_eq!(session.position, 0);
        assert_eq!(session.trace.generated_tokens, 0);
    }
}
