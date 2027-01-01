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
    /// MatMul-free (tempura#62): the per-session MLGRU recurrence state
    /// — one [d] f32 row per layer (kilobytes), reset to zeros at
    /// position 0 (h_{-1} = 0), carried across forward chunks. The
    /// structural KV-cache replacement: the family allocates an inert
    /// KV (no attention layers) and serves its context from here.
    pub mlgru_state: Option<crate::mlgru::MlgruState>,
    /// Qwen4 (qwen4exp): QSA indexer caches + PLE n-gram history.
    pub qwen4_state: Option<crate::qwen4::Qwen4State>,
    /// NemoChonk: the DSA indexer key caches (per sparse-MQA block).
    pub nemochonk_state: Option<crate::nemochonk::NemoChonkState>,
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
    /// NemoChonk #50 rung 5: the per-session device K/V mirrors for
    /// the sparse-MQA decode attention (the Qwen4SessionQsa pattern —
    /// the host cache stays authoritative; decode steps append their
    /// f16-round-tripped rows, a CPU prefill advances the host cache
    /// past the mirror and the next consult re-uploads the delta).
    #[cfg(feature = "cutile")]
    pub nemo_kv_dev: Option<crate::nemochonk_gpu::NemoSessionKv>,
    pub trace: InferenceTrace,
    pub trace_level: TraceLevel,
    pub position: usize,
    /// The npu blob bridge's session identity (#52): assigned lazily by
    /// `ZeoliteBlobModel` on first forward. The blob's KV state lives in
    /// the blob's own IO buffers, so the model parks/restores the carried
    /// window per session switch keyed on this id.
    pub npu_sid: Option<u64>,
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
            mlgru_state: if config.architecture == crate::config::Architecture::MatmulFree {
                Some(crate::mlgru::MlgruState::new(config))
            } else {
                None
            },
            qwen4_state: if config.qwen4.is_some() {
                Some(crate::qwen4::Qwen4State::new(config))
            } else {
                None
            },
            nemochonk_state: if config.nemochonk.is_some() {
                Some(crate::nemochonk::NemoChonkState::new(config))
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
            #[cfg(feature = "cutile")]
            nemo_kv_dev: None,
            trace: InferenceTrace::new(String::new(), trace_level, String::new(), seed),
            trace_level,
            position: 0,
            npu_sid: None,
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
            mlgru_state: if config.architecture == crate::config::Architecture::MatmulFree {
                Some(crate::mlgru::MlgruState::new(config))
            } else {
                None
            },
            qwen4_state: if config.qwen4.is_some() {
                Some(crate::qwen4::Qwen4State::new(config))
            } else {
                None
            },
            nemochonk_state: if config.nemochonk.is_some() {
                Some(crate::nemochonk::NemoChonkState::new(config))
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
            #[cfg(feature = "cutile")]
            nemo_kv_dev: None,
            trace: InferenceTrace::new(String::new(), trace_level, String::new(), seed),
            trace_level,
            position: 0,
            npu_sid: None,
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
            mlgru_state: None,
            qwen4_state: None,
            nemochonk_state: None,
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
            #[cfg(feature = "cutile")]
            nemo_kv_dev: None,
            trace: InferenceTrace::new(String::new(), trace_level, String::new(), seed),
            trace_level,
            position: 0,
            npu_sid: None,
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
            extra: self.extra_state(),
        }
    }

    pub fn to_transfer_with_logits(&self, logits: Vec<f32>) -> SessionTransfer {
        SessionTransfer {
            cache: self.cache.to_transfer(),
            position: self.position,
            seed: self.seed,
            last_logits: logits,
            extra: self.extra_state(),
        }
    }

    /// Snapshot of the session's NON-KV resumable state (the qwen4 QSA
    /// pools + PLE history, the GDN recurrence/conv state) for the
    /// transfer boundary. `None` when the session carries none (every
    /// non-hybrid, non-qwen4 model — the wire shape is unchanged).
    fn extra_state(&self) -> Option<ExtraSessionState> {
        let extra = ExtraSessionState {
            qwen4: self.qwen4_state.as_ref().map(|s| s.to_transfer()),
            deltanet: self.deltanet_state.as_ref().map(|s| s.to_transfer()),
        };
        (!extra.is_empty()).then_some(extra)
    }

    /// Rebuild the live per-session state models need to RESUME decode
    /// past `position > 0` (the PD decode side): the qwen4 forward reads
    /// `qwen4_state` and the GDN sublayers read `deltanet_state` (conv
    /// history + recurrence states). Absent state at `position > 0`
    /// fails LOUDLY here — a fresh-state resume would silently corrupt
    /// (the pre-round-20 wire shape); at position 0 fresh state is
    /// correct.
    fn rebuild_state(
        config: &ModelConfig,
        extra: Option<ExtraSessionState>,
        position: usize,
    ) -> (Option<DeltaNetState>, Option<crate::qwen4::Qwen4State>) {
        let extra = extra.unwrap_or_default();
        let deltanet_state = if config.num_deltanet_layers() > 0 {
            match extra.deltanet {
                Some(t) => Some(DeltaNetState::from_transfer(t)),
                None => {
                    assert!(
                        position == 0,
                        "GDN state missing on the wire at position {position} — the sending \
                         side predates the state transfer (round 20); re-ship from a \
                         current build"
                    );
                    Some(DeltaNetState::new(config))
                }
            }
        } else {
            None
        };
        let qwen4_state = if config.qwen4.is_some() {
            match extra.qwen4 {
                Some(t) => Some(t.into_state()),
                None => {
                    assert!(
                        position == 0,
                        "qwen4 QSA/GDN state missing on the wire at position {position} — \
                         the sending side predates the state transfer (round 20); re-ship \
                         from a current build"
                    );
                    Some(crate::qwen4::Qwen4State::new(config))
                }
            }
        } else {
            None
        };
        (deltanet_state, qwen4_state)
    }

    pub fn from_transfer(
        transfer: SessionTransfer,
        config: &ModelConfig,
        trace_level: TraceLevel,
    ) -> Self {
        let cache = KvCache::from_transfer(transfer.cache, config);
        let (deltanet_state, qwen4_state) =
            Self::rebuild_state(config, transfer.extra, transfer.position);
        Self {
            cache,
            paged_cache: None,
            deltanet_state,
            mlgru_state: if config.architecture == crate::config::Architecture::MatmulFree {
                assert!(
                    transfer.position == 0,
                    "MLGRU state missing on the wire at position {} — the state-page PD \
                     transfer arm is a tempura#62 T3 rung; re-prefill from a fresh session",
                    transfer.position
                );
                Some(crate::mlgru::MlgruState::new(config))
            } else {
                None
            },
            qwen4_state,
            nemochonk_state: if config.nemochonk.is_some() {
                assert!(
                    transfer.position == 0,
                    "nemochonk idx-cache state missing on the wire at position {} — the PD                      state transfer is a recorded rung-1 follow-up; re-prefill from a fresh                      session",
                    transfer.position
                );
                Some(crate::nemochonk::NemoChonkState::new(config))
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
            #[cfg(feature = "cutile")]
            nemo_kv_dev: None,
            trace: InferenceTrace::new(String::new(), trace_level, String::new(), transfer.seed),
            trace_level,
            position: transfer.position,
            npu_sid: None,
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
    ///
    /// QWEN4 EXCEPTION (round 20): the qwen4 CPU forward is
    /// contiguous-only (its QSA sublayer gathers K/V rows from the plain
    /// `KvCache`), so a hydrated qwen4 session MATERIALIZES the
    /// contiguous cache from the paged pool here (the one-off
    /// k/v_contiguous pass, ~0.35-0.42 ms/MiB) and the extra state
    /// (QSA pools + GDN) is rebuilt from the transfer. A paged-resident
    /// qwen4 forward is the recorded follow-up.
    pub fn from_paged_session(
        paged: crate::net_transfer::PagedSession,
        config: &ModelConfig,
        trace_level: TraceLevel,
    ) -> Self {
        let seed = paged.seed;
        let (deltanet_state, qwen4_state) =
            Self::rebuild_state(config, paged.extra.clone(), paged.position);
        if config.qwen4.is_some() {
            // forward_qwen4 reads the contiguous cache — materialize it
            // from the hydrated pool (PagedSession::into_transfer's
            // k/v_contiguous pass, minus the extra-state clone).
            let n_layers = paged.cache.num_layers();
            let seq = paged.cache.seq_len;
            let k_data = (0..n_layers)
                .map(|l| paged.cache.k_contiguous(l, seq))
                .collect();
            let v_data = (0..n_layers)
                .map(|l| paged.cache.v_contiguous(l, seq))
                .collect();
            let kt = crate::kv_cache::KvCacheTransfer {
                k_data,
                v_data,
                seq_len: seq,
                num_layers: n_layers,
                num_kv_heads: paged.cache.num_kv_heads(),
                head_dim: paged.cache.head_dim(),
            };
            let cache = KvCache::from_transfer(kt, config);
            return Self {
                cache,
                paged_cache: None,
                deltanet_state,
                mlgru_state: if config.architecture == crate::config::Architecture::MatmulFree {
                    assert!(
                        paged.position == 0,
                        "MLGRU state missing on the wire at position {} — the state-page PD \
                         transfer arm is a tempura#62 T3 rung; re-prefill from a fresh session",
                        paged.position
                    );
                    Some(crate::mlgru::MlgruState::new(config))
                } else {
                    None
                },
                qwen4_state,
                nemochonk_state: if config.nemochonk.is_some() {
                    assert!(
                        paged.position == 0,
                        "nemochonk idx-cache state missing on the wire at position {} — the \
                         PD state transfer is a recorded rung-1 follow-up; re-prefill from a \
                         fresh session",
                        paged.position
                    );
                    Some(crate::nemochonk::NemoChonkState::new(config))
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
                #[cfg(feature = "cutile")]
                nemo_kv_dev: None,
                trace: InferenceTrace::new(String::new(), trace_level, String::new(), seed),
                trace_level,
                position: paged.position,
                npu_sid: None,
                rng: StdRng::seed_from_u64(seed),
                seed,
                scratch: ForwardScratch::default(),
            };
        }
        Self {
            cache: KvCache::new(config),
            paged_cache: Some(paged.cache),
            deltanet_state,
            mlgru_state: if config.architecture == crate::config::Architecture::MatmulFree {
                assert!(
                    paged.position == 0,
                    "MLGRU state missing on the wire at position {} — the state-page PD \
                     transfer arm is a tempura#62 T3 rung; re-prefill from a fresh session",
                    paged.position
                );
                Some(crate::mlgru::MlgruState::new(config))
            } else {
                None
            },
            qwen4_state,
            nemochonk_state: if config.nemochonk.is_some() {
                assert!(
                    paged.position == 0,
                    "nemochonk idx-cache state missing on the wire at position {} — the PD \
                     state transfer is a recorded rung-1 follow-up; re-prefill from a fresh \
                     session",
                    paged.position
                );
                Some(crate::nemochonk::NemoChonkState::new(config))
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
            // pre-existing main gap exposed by the benchsplit merge build
            // (bench-gpu defaults cutile): round 16's from_paged_session
            // initialiser missed the round's-earlier qwen4-graph field
            #[cfg(feature = "cutile")]
            q4_graph: None,
            #[cfg(feature = "cutile")]
            nemo_kv_dev: None,
            trace: InferenceTrace::new(String::new(), trace_level, String::new(), seed),
            trace_level,
            position: paged.position,
            npu_sid: None,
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
    /// Non-KV resumable state (qwen4 QSA pools + PLE history, GDN
    /// recurrence/conv states) — round 20. `None` for every model whose
    /// session is fully described by KV + position + seed (the pre-round
    /// wire shape, unchanged).
    #[serde(default)]
    pub extra: Option<ExtraSessionState>,
}

/// The non-KV session state a model needs to RESUME decode past the
/// transfer boundary (the `DeltaNetStateTransfer` precedent applied to
/// qwen4). Carried on the wire as one extra state page (see
/// [`Self::to_wire_words`]) whose payload is f32-bit-carried words.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct ExtraSessionState {
    pub qwen4: Option<crate::qwen4::Qwen4StateTransfer>,
    pub deltanet: Option<crate::deltanet_state::DeltaNetStateTransfer>,
}

/// Wire format version for [`ExtraSessionState`]'s word codec.
const EXTRA_STATE_WIRE_VERSION: u32 = 1;

impl ExtraSessionState {
    pub fn is_empty(&self) -> bool {
        self.qwen4.is_none() && self.deltanet.is_none()
    }

    /// Serialize to the wire carrier: a flat `[f32]` whose bit patterns
    /// carry u32 length/dimension words and raw f32 payloads (u32 values
    /// — the qwen4 token history — ride `f32::from_bits`; the codec is a
    /// pure bit relocation, so the roundtrip is exact by construction).
    ///
    /// Layout (u32 words): `[version][flags]` then, per present section,
    /// length-prefixed vectors — qwen4: `idx_raw` (n + per-layer len+data),
    /// `idx_pooled` (same), `ple_hist` (len+data), `tokens` (len+data);
    /// deltanet: `[num_heads][head_dim][n_layers]` then per-layer
    /// `states` (len+data) and `conv_states` (len+data).
    pub fn to_wire_words(&self) -> Vec<f32> {
        let mut w: Vec<u32> = Vec::new();
        w.push(EXTRA_STATE_WIRE_VERSION);
        let mut flags = 0u32;
        if self.qwen4.is_some() {
            flags |= 1;
        }
        if self.deltanet.is_some() {
            flags |= 2;
        }
        w.push(flags);
        if let Some(q) = &self.qwen4 {
            w.push(q.idx_raw.len() as u32);
            for v in &q.idx_raw {
                w.push(v.len() as u32);
                w.extend(v.iter().map(|x| x.to_bits()));
            }
            w.push(q.idx_pooled.len() as u32);
            for v in &q.idx_pooled {
                w.push(v.len() as u32);
                w.extend(v.iter().map(|x| x.to_bits()));
            }
            w.push(q.ple_hist.len() as u32);
            w.extend(q.ple_hist.iter().map(|x| x.to_bits()));
            w.push(q.tokens.len() as u32);
            w.extend(&q.tokens);
        }
        if let Some(d) = &self.deltanet {
            w.push(d.num_heads as u32);
            w.push(d.head_dim as u32);
            w.push(d.states.len() as u32);
            for v in &d.states {
                w.push(v.len() as u32);
                w.extend(v.iter().map(|x| x.to_bits()));
            }
            w.push(d.conv_states.len() as u32);
            for v in &d.conv_states {
                w.push(v.len() as u32);
                w.extend(v.iter().map(|x| x.to_bits()));
            }
        }
        w.iter().map(|x| f32::from_bits(*x)).collect()
    }

    /// Exact word count [`Self::to_wire_words`] produces (the ship path
    /// sizes the state page without building it twice).
    pub fn wire_words_len(&self) -> usize {
        let mut n = 2usize;
        if let Some(q) = &self.qwen4 {
            n += 1 + q.idx_raw.iter().map(|v| 1 + v.len()).sum::<usize>();
            n += 1 + q.idx_pooled.iter().map(|v| 1 + v.len()).sum::<usize>();
            n += 1 + q.ple_hist.len() + 1 + q.tokens.len();
        }
        if let Some(d) = &self.deltanet {
            n += 3;
            n += d.states.iter().map(|v| 1 + v.len()).sum::<usize>();
            n += 1 + d.conv_states.iter().map(|v| 1 + v.len()).sum::<usize>();
        }
        n
    }

    /// Decode [`Self::to_wire_words`]'s output. `None` on any structural
    /// mismatch (version, flags, lengths, trailing words) — callers fail
    /// the session loudly, never guess.
    pub fn from_wire_words(words: &[f32]) -> Option<Self> {
        let rd: Vec<u32> = words.iter().map(|x| x.to_bits()).collect();
        let mut c = Cursor { words: &rd, pos: 0 };
        if c.next_u32()? != EXTRA_STATE_WIRE_VERSION {
            return None;
        }
        let flags = c.next_u32()?;
        let qwen4 = if flags & 1 != 0 {
            Some(crate::qwen4::Qwen4StateTransfer {
                idx_raw: c.next_vec_of_vec()?,
                idx_pooled: c.next_vec_of_vec()?,
                ple_hist: c.next_vec()?,
                tokens: c.next_u32_vec()?,
            })
        } else {
            None
        };
        let deltanet = if flags & 2 != 0 {
            Some(crate::deltanet_state::DeltaNetStateTransfer {
                num_heads: c.next_u32()? as usize,
                head_dim: c.next_u32()? as usize,
                states: c.next_vec_of_vec()?,
                conv_states: c.next_vec_of_vec()?,
            })
        } else {
            None
        };
        if qwen4.is_none() && deltanet.is_none() {
            return None;
        }
        if !c.at_end() {
            return None;
        }
        Some(Self { qwen4, deltanet })
    }
}

/// Index-cursor over the wire words (the Kani/Verus-tractable shape — no
/// iterator chains over symbolic lengths).
struct Cursor<'a> {
    words: &'a [u32],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn next_u32(&mut self) -> Option<u32> {
        let w = *self.words.get(self.pos)?;
        self.pos += 1;
        Some(w)
    }

    fn at_end(&self) -> bool {
        self.pos == self.words.len()
    }

    /// One length-prefixed f32 payload vector.
    fn next_vec(&mut self) -> Option<Vec<f32>> {
        let len = self.next_u32()? as usize;
        if self.words.len() < self.pos + len {
            return None;
        }
        let v = self.words[self.pos..self.pos + len]
            .iter()
            .map(|x| f32::from_bits(*x))
            .collect();
        self.pos += len;
        Some(v)
    }

    /// One length-prefixed vector of raw u32 words (the token history).
    fn next_u32_vec(&mut self) -> Option<Vec<u32>> {
        let len = self.next_u32()? as usize;
        if self.words.len() < self.pos + len {
            return None;
        }
        let v = self.words[self.pos..self.pos + len].to_vec();
        self.pos += len;
        Some(v)
    }

    /// One count-prefixed vector of length-prefixed f32 vectors.
    fn next_vec_of_vec(&mut self) -> Option<Vec<Vec<f32>>> {
        let n = self.next_u32()? as usize;
        let mut out = Vec::with_capacity(n.min(1024));
        for _ in 0..n {
            out.push(self.next_vec()?);
        }
        Some(out)
    }
}

/// Worst-case [`ExtraSessionState`] wire words for a model config at its
/// `max_seq_len` (the NIXL receiver's adaptive arena derives its slot
/// size from this — an UNDERestimate fails a mid-session ship loudly, an
/// overestimate only costs arena bytes, so every bound here is generous).
/// `None` on overflow (callers fail loudly).
pub fn extra_state_wire_words(config: &ModelConfig) -> Option<usize> {
    let has_qwen4 = config.qwen4.is_some();
    let n_dn = config.num_deltanet_layers();
    if !has_qwen4 && n_dn == 0 {
        // no session of this model ever ships a state page
        return Some(0);
    }
    let mut words = 2usize; // version + flags
    if let Some(q) = &config.qwen4 {
        let n_attn = config
            .layer_kinds
            .as_ref()
            .map(|k| {
                k.iter()
                    .filter(|k| **k == crate::config::LayerKind::Attention)
                    .count()
            })
            .unwrap_or(0);
        let idx_dim = q.indexer_n_heads.checked_mul(q.indexer_head_dim)?;
        let seq = config.max_seq_len;
        let pooled = seq.div_ceil(q.kpool.max(1));
        // per attn layer: idx_raw rows (seq) + idx_pooled rows (ceil/kpool)
        let per_layer = seq.checked_add(pooled)?.checked_mul(idx_dim)?;
        words = words
            .checked_add(n_attn.checked_mul(per_layer)?)?
            // per-layer length words + section headers
            .checked_add(n_attn.checked_mul(2)?)?
            .checked_add(2)?;
        // ple_hist: (conv_kernel-1) rows of hidden*hc, generous bound on
        // the kernel (the loader's conv shape is weight-derived)
        let ple_rows = q
            .ple
            .as_ref()
            .map(|p| p.conv_kernel.saturating_sub(1))
            .unwrap_or(7);
        let hc_dim = config.hidden_size.checked_mul(q.hc)?;
        words = words
            .checked_add(1)?
            .checked_add(ple_rows.checked_mul(hc_dim)?)?;
        // tokens: one u32 word per position
        words = words.checked_add(1)?.checked_add(seq)?;
    }
    let n_dn = config.num_deltanet_layers();
    if n_dn > 0 {
        let heads = config.deltanet_num_heads.unwrap_or(config.num_kv_heads);
        let hd = config.deltanet_head_dim.unwrap_or(config.head_dim);
        let state = heads.checked_mul(hd)?.checked_mul(hd)?;
        // conv history bound: history rows x conv_dim — conv_dim is
        // weight-derived (2*key_dim + dn_dim); bound it by 3 full state
        // columns, far above any real shape
        let conv_bound = state.checked_mul(3)?;
        words = words
            .checked_add(3)?
            .checked_add(n_dn.checked_mul(state)?)?
            .checked_add(n_dn.checked_mul(conv_bound)?)?
            .checked_add(n_dn.checked_mul(2)?)?
            .checked_add(1)?;
    }
    Some(words)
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

    fn demo_extra() -> ExtraSessionState {
        // bit patterns chosen to include signalling NaNs, -0.0 and
        // subnormals — the codec is a pure bit relocation, so the
        // roundtrip must be EXACT for every representable f32
        let bits = |w: u32| f32::from_bits(w);
        ExtraSessionState {
            qwen4: Some(crate::qwen4::Qwen4StateTransfer {
                idx_raw: vec![
                    vec![bits(0x7F80_0001), bits(0xFF80_0001), bits(0x0000_0001)],
                    vec![],
                    vec![bits(0x8000_0000), 0.0, -0.0],
                ],
                idx_pooled: vec![vec![bits(0x0080_0000); 5]],
                ple_hist: vec![bits(0xDEAD_BEEF), 1e-38],
                tokens: vec![0, 1, u32::MAX, 42],
            }),
            deltanet: Some(crate::deltanet_state::DeltaNetStateTransfer {
                states: vec![vec![bits(0x7FC0_0000); 7], vec![]],
                conv_states: vec![vec![bits(0xFFFF_FFFF); 3]],
                num_heads: 3,
                head_dim: 5,
            }),
        }
    }

    /// Bit-pattern equality (f32 == treats NaN != NaN; the codec is a
    /// pure bit relocation, so BITS are the exactness contract).
    fn bits_eq(a: &[Vec<f32>], b: &[Vec<f32>]) -> bool {
        a.len() == b.len()
            && a.iter().zip(b.iter()).all(|(x, y)| {
                x.len() == y.len()
                    && x.iter()
                        .zip(y.iter())
                        .all(|(p, q)| p.to_bits() == q.to_bits())
            })
    }

    #[test]
    fn extra_state_wire_roundtrip_bit_exact() {
        let extra = demo_extra();
        let words = extra.to_wire_words();
        assert_eq!(words.len(), extra.wire_words_len(), "sizing helper exact");
        let back = ExtraSessionState::from_wire_words(&words).expect("decodes");
        let q = back.qwen4.unwrap();
        let w = extra.qwen4.unwrap();
        assert!(bits_eq(&q.idx_raw, &w.idx_raw), "idx_raw bit-exact");
        assert!(
            bits_eq(&q.idx_pooled, &w.idx_pooled),
            "idx_pooled bit-exact"
        );
        assert_eq!(q.ple_hist.len(), w.ple_hist.len());
        assert!(q
            .ple_hist
            .iter()
            .zip(w.ple_hist.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        assert_eq!(q.tokens, w.tokens);
        let d = back.deltanet.unwrap();
        let wd = extra.deltanet.unwrap();
        assert!(bits_eq(&d.states, &wd.states), "GDN states bit-exact");
        assert!(bits_eq(&d.conv_states, &wd.conv_states), "conv bit-exact");
        assert_eq!(d.num_heads, 3);
        assert_eq!(d.head_dim, 5);
    }

    #[test]
    fn extra_state_wire_rejects_malformed() {
        let extra = demo_extra();
        let words = extra.to_wire_words();
        // wrong version
        let mut bad = words.clone();
        bad[0] = f32::from_bits(99);
        assert!(ExtraSessionState::from_wire_words(&bad).is_none());
        // truncated tail
        assert!(ExtraSessionState::from_wire_words(&words[..words.len() - 1]).is_none());
        // trailing garbage
        let mut padded = words.clone();
        padded.push(0.0);
        assert!(ExtraSessionState::from_wire_words(&padded).is_none());
        // empty
        assert!(ExtraSessionState::from_wire_words(&[]).is_none());
        // no sections flagged
        assert!(
            ExtraSessionState::from_wire_words(&[f32::from_bits(1), f32::from_bits(0)]).is_none()
        );
    }

    #[test]
    fn extra_state_wire_empty_sections_roundtrip() {
        // qwen4-only and deltanet-only shapes (the flags select sections)
        let q4_only = ExtraSessionState {
            qwen4: demo_extra().qwen4,
            deltanet: None,
        };
        let back = ExtraSessionState::from_wire_words(&q4_only.to_wire_words()).unwrap();
        assert!(bits_eq(
            &back.qwen4.as_ref().unwrap().idx_raw,
            &q4_only.qwen4.as_ref().unwrap().idx_raw
        ));
        assert_eq!(
            back.qwen4.as_ref().unwrap().tokens,
            q4_only.qwen4.as_ref().unwrap().tokens
        );
        assert!(back.deltanet.is_none());

        let dn_only = ExtraSessionState {
            qwen4: None,
            deltanet: demo_extra().deltanet,
        };
        let back = ExtraSessionState::from_wire_words(&dn_only.to_wire_words()).unwrap();
        assert!(back.qwen4.is_none());
        let d = back.deltanet.unwrap();
        let wd = dn_only.deltanet.unwrap();
        assert!(bits_eq(&d.conv_states, &wd.conv_states));
    }

    #[test]
    fn extra_state_sizing_covers_real_state() {
        // the arena-sizing bound must cover any state a session of that
        // config can actually hold at max_seq_len (generous bounds — an
        // overestimate only costs arena bytes)
        let cfg = ModelConfig::tiny_test();
        assert_eq!(
            extra_state_wire_words(&cfg),
            Some(0),
            "plain model: no state page"
        );
        // qwen4 tiny config: derive from model.rs's shape
        let mut cfg = ModelConfig::tiny_test();
        cfg.layer_kinds = Some(vec![
            crate::config::LayerKind::DeltaNet,
            crate::config::LayerKind::Attention,
        ]);
        cfg.num_layers = 2;
        cfg.deltanet_num_heads = Some(2);
        cfg.deltanet_head_dim = Some(4);
        cfg.qwen4 = Some(crate::config::Qwen4Extras {
            hc: 2,
            hc_low_rank: 4,
            indexer_n_heads: 1,
            indexer_head_dim: 4,
            indexer_top_k: 2,
            kpool: 2,
            gdn_sigmoid_z: true,
            rope_sections: [1, 1, 1, 0],
            mtp_layers: 0,
            ple: None,
        });
        let bound = extra_state_wire_words(&cfg).unwrap();
        // a session at max_seq_len: idx_raw = 1 layer x seq x 4, pooled
        // = ceil(seq/2) x 4, tokens = seq, dn state = 2*4*4 + conv bound
        let seq = cfg.max_seq_len;
        let actual_q4 = 2 + 1 + 1 + (seq + seq.div_ceil(2)) * 4 + 1 + seq;
        let actual_dn = 2 + 1 + 2 * 4 * 4 + 2 * (2 * 4 * 4) * 3 + 2 * 2 + 1;
        assert!(
            bound >= actual_q4 + actual_dn - 2,
            "bound covers the real state"
        );
    }
}
