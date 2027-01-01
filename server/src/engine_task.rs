use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use tempura_engine::session::InferenceSession;
use tempura_engine::trace::TraceLevel;
use tempura_engine::InferenceModel;
use tempura_kernels::SamplingParams;
use tokio::sync::mpsc;

use crate::batch::{BatchScheduler, InferenceRequest, SequenceState};

const PREFILL_CHUNK_SIZE: usize = 512;
/// Admission headroom (tokens): a new session's initial run (512) plus
/// one growth step.  Below this the engine stops admitting until the
/// pool drains -- prevents admit/requeue spinning when the pool is full.
#[cfg(feature = "cutile")]
const ADMISSION_HEADROOM_TOKENS: usize = 768;

/// How long a request may sit WITHOUT PROGRESS (never admitted, or its
/// prefill/decode step deferred by pool pressure) before the engine
/// fails it with a clean 503-class error instead of hanging the client
/// forever (the 2026-12-08d livelock defect class: no isolation, no
/// error, no progress).  TEMPURA_ENGINE_STALL_TIMEOUT_SECS overrides
/// (0 disables).  Progress = prefill offset or emitted tokens advanced.
const DEFAULT_STALL_TIMEOUT_SECS: u64 = 300;

fn stall_timeout() -> std::time::Duration {
    let secs = std::env::var("TEMPURA_ENGINE_STALL_TIMEOUT_SECS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(DEFAULT_STALL_TIMEOUT_SECS);
    std::time::Duration::from_secs(secs)
}

/// Ids of live requests whose progress marker has not changed within
/// `timeout` (the stall-watch core, extracted for unit tests).  A
/// marker that never moved since arrival (never admitted) counts from
/// the arrival timestamp.
/// Swap-in admission decision (the 2026-12-10 kv-swap regression's
/// extracted core, pure for unit tests).  Two ways a swapped sequence
/// may resume:
///  - the ANTI-THRASH guard: projected resident demand (residents +
///    the candidate + growth headroom) fits the pool, or
///  - the SOLO floor: the pool has no residents -- "let the residents
///    finish first" is vacuous, and the headroom constant alone can
///    exceed a small pool (a 700-token pool is 60 pages; the 768-token
///    headroom is 48 -- the guard as written disabled swap-in
///    permanently while `free_pages == total`).  The TLA+ SwapIn is
///    enabled whenever a slot is free; this floor restores that
///    liveness (SwappedEventuallyResumes).
#[cfg(feature = "cutile")]
fn swap_in_admissible(
    resident_pages: usize,
    want_pages: usize,
    headroom_pages: usize,
    total_pages: usize,
    largest_free_run: usize,
) -> bool {
    (resident_pages + want_pages + headroom_pages <= total_pages)
        || (resident_pages == 0 && largest_free_run >= want_pages)
}

/// KV-pool compaction trigger policy (2026-12-10, the livelock round's
/// structural follow-up -- "fragmentation still occasionally defers a
/// growth").  Fire ONLY on the exact deferral signature the livelock
/// round logged (`need N pages, F free, largest contiguous run L` with
/// N <= F but L < N: the TOTAL free pages suffice, no contiguous run
/// does) AND only after `deferrals` consecutive failed attempts >=
/// `after` -- the cost-aware term: one deferral tick (~ms) is cheaper
/// than any compaction copy, so the first deferral is free and only a
/// PERSISTING deferral escalates to compaction (TEMPURA_KV_COMPACT_
/// AFTER, default 1; 0 = compact on the first signature).  Where no
/// strictly-coalescing move exists the planner returns None and the
/// engine defers/stalls exactly as before (the TLA+ model's
/// FailWaiting edge covers this state).
#[cfg(feature = "cutile")]
fn compaction_wanted(
    need_pages: usize,
    free_pages: usize,
    largest_free_run: usize,
    deferrals: u32,
    after: u32,
) -> bool {
    // The signature: count suffices, contiguity does not.
    need_pages <= free_pages && largest_free_run < need_pages && deferrals >= after
}

/// TEMPURA_KV_COMPACT_AFTER: consecutive deferrals before compaction
/// becomes eligible (0 = first signature).
#[cfg(feature = "cutile")]
fn compaction_after_deferrals() -> u32 {
    std::env::var("TEMPURA_KV_COMPACT_AFTER")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(1)
}

/// Pages a fresh 256-token admission run asks of the pool (256 tokens
/// + the +16-page growth margin -- mirrors
/// [`tempura_engine::cutile_kv_cache::CutileKvCache::new_pooled`]).
#[cfg(feature = "cutile")]
fn pages_for_256_run() -> usize {
    tempura_engine::cutile_kv_cache::CutileKvCache::pages_for_tokens(256)
        + tempura_engine::cutile_kv_cache::CutileKvCache::GROWTH_HEADROOM_PAGES
}

fn stalled_ids(
    progress_watch: &HashMap<String, (usize, std::time::Instant)>,
    payloads: &HashMap<String, EngineRequest>,
    now: std::time::Instant,
    timeout: std::time::Duration,
) -> Vec<String> {
    if timeout.is_zero() {
        return Vec::new(); // disabled (TEMPURA_ENGINE_STALL_TIMEOUT_SECS=0)
    }
    progress_watch
        .iter()
        .filter(|(id, (_, t))| payloads.contains_key(*id) && now.duration_since(*t) >= timeout)
        .map(|(id, _)| id.clone())
        .collect()
}

#[derive(Debug)]
pub enum EngineEvent {
    Token(u32),
    /// The request failed server-side (pool pressure, un-fittable
    /// context): the client gets a clean error, never a hang.
    Error(String),
    Done,
}

pub struct EngineRequest {
    pub id: String,
    pub token_ids: Vec<u32>,
    pub max_new_tokens: usize,
    pub params: SamplingParams,
    pub eos_token: Option<u32>,
    pub seed: u64,
    /// Tenant isolation for the serving prefix cache (OpenAI-compatible
    /// extension): requests with different salts never share cached KV.
    pub cache_salt: Option<String>,
    pub response_tx: mpsc::Sender<EngineEvent>,
}

struct ActiveSession {
    session: InferenceSession,
    params: SamplingParams,
    generated: Vec<u32>,
    max_new_tokens: usize,
    eos_token: Option<u32>,
    prefill_tokens: Vec<u32>,
    prefill_offset: usize,
    prefill_done: bool,
    /// The prompt's KV has been offered to the serving prefix cache
    /// (stores happen once, at prefill completion).
    prefix_stored: bool,
    response_tx: mpsc::Sender<EngineEvent>,
}

/// Per-request DRAFT model state for speculative decoding (greedy):
/// the draft's own pooled KV run + a session mirror for position
/// bookkeeping through `forward_with_kv` (prompt prefill).  `kv` is an
/// Option so a batched draft step can `take()` every live run into a
/// contiguous slice for `forward_batch_with_kvs_greedy` and put it back.
#[cfg(feature = "cutile")]
struct DraftCache {
    session: InferenceSession,
    kv: Option<tempura_engine::cutile_kv_cache::CutileKvCache>,
    prefilled: bool,
}

/// Per-request EAGLE-3 head state: the head's own 1-layer pooled KV run,
/// the raw 3-layer carry (target hidden at position head_len), and the
/// prefill/failed bookkeeping.  `failed` latches: a session whose head
/// state could not be maintained (stale taps, unsupported forward path)
/// stops speculating for the rest of the request -- plain decode.
#[cfg(feature = "cutile")]
struct EagleSessionState {
    kv: tempura_engine::cutile_kv_cache::CutileKvCache,
    anchor: std::sync::Arc<cutile::tensor::Tensor<f32>>,
    prefilled: bool,
    failed: bool,
}

/// Acceptance-length telemetry for the speculative path: how many tokens
/// each verify cycle actually emitted (index 0 = rejection at the first
/// draft token, index k = full acceptance).  TEMPURA_ENGINE_DEBUG_TICKS
/// prints the histogram + mean every 50 ticks -- the throughput story
/// (mean ~2-3 for a 1B drafting for an 8B) needs it.
#[cfg(feature = "cutile")]
#[derive(Default)]
struct SpecStats {
    cycles: u64,
    /// emitted-per-cycle histogram: hist[i] = cycles that emitted i+1
    /// tokens (index k-1 = full acceptance of k drafts).
    hist: Vec<u64>,
    tokens_emitted: u64,
    /// Wall time in the draft-propose phase vs the verify forward (the
    /// throughput attribution: which side a future optimization must
    /// attack).  Microseconds.  Accumulated per ENGINE cycle (one
    /// spec_batch_step_gpu call), unlike `cycles`/`hist` which count
    /// per-SESSION notes.
    draft_us: u64,
    verify_us: u64,
    /// Engine spec cycles (spec_batch_step_gpu calls) -- the correct
    /// denominator for draft_us/verify_us.
    engine_cycles: u64,
}

#[cfg(feature = "cutile")]
impl SpecStats {
    fn note(&mut self, emitted: usize, k: usize) {
        self.cycles += 1;
        self.tokens_emitted += emitted as u64;
        if self.hist.len() < k {
            self.hist.resize(k, 0);
        }
        self.hist[emitted - 1] += 1;
    }
    fn mean(&self) -> f64 {
        if self.cycles == 0 {
            0.0
        } else {
            self.tokens_emitted as f64 / self.cycles as f64
        }
    }
    fn add_timing(&mut self, draft_us: u64, verify_us: u64) {
        self.draft_us += draft_us;
        self.verify_us += verify_us;
        self.engine_cycles += 1;
    }
}

impl ActiveSession {
    /// Emit an already-sampled token: append it, push it to the client,
    /// and return true when the request is finished.  Shared by
    /// `sample_and_emit` (CPU sampling) and the GPU greedy-argmax path
    /// (token produced on-device, no logits download).
    fn emit_token(&mut self, token: u32) -> bool {
        self.generated.push(token);
        // A closed response channel (client gone / request timed out)
        // retires the session -- otherwise the engine spins on a dead
        // request forever (found by the p24 A/B: the 300s request
        // timeout left the sessions stepping into a dropped receiver,
        // millions of no-op ticks).  A merely FULL channel drops the
        // token but keeps the request alive.
        let client_gone = match self.response_tx.try_send(EngineEvent::Token(token)) {
            Ok(()) => false,
            Err(tokio::sync::mpsc::error::TrySendError::Full(_)) => false,
            Err(tokio::sync::mpsc::error::TrySendError::Closed(_)) => true,
        };
        self.generated.len() >= self.max_new_tokens || self.eos_token == Some(token) || client_gone
    }

    /// Sample the next token from `logits` (with penalties), emit it, and
    /// return true when the request is finished.  Shared by the CPU
    /// per-session path and the GPU batch path.
    fn sample_and_emit(&mut self, model: &dyn InferenceModel, logits: Vec<f32>) -> bool {
        let mut logits = logits;
        self.params.apply_penalties(&mut logits, &self.generated);
        let token = model.sample_from_logits(&logits, &self.params, &mut self.session);
        self.emit_token(token)
    }

    /// CPU-model step (chunked prefill + decode).  Unchanged from the
    /// pre-p24 loop.
    fn step(&mut self, model: &dyn InferenceModel) -> bool {
        if !self.prefill_done {
            let start = self.prefill_offset;
            let end = (start + PREFILL_CHUNK_SIZE).min(self.prefill_tokens.len());
            let chunk = self.prefill_tokens[start..end].to_vec();
            let logits = model.forward(&mut self.session, &chunk);
            self.prefill_offset = end;

            if self.prefill_offset >= self.prefill_tokens.len() {
                self.prefill_done = true;
                return self.sample_and_emit(model, logits);
            }
            return false;
        }

        let last_token = *self.generated.last().unwrap();
        let logits = model.forward(&mut self.session, &[last_token]);
        self.sample_and_emit(model, logits)
    }
}

/// CPU-model reseed arm of [`EngineTask::try_prefix_reuse`]: the
/// session's own (non-paged, non-compressed) KvCache takes the cached
/// span.  Free-standing so both cfg arms share it without borrowing
/// `self` against `sessions`.
fn reseed_cpu_session(
    sessions: &mut HashMap<String, ActiveSession>,
    id: &str,
    m: &tempura_engine::PrefixMatch,
    matched: usize,
) -> bool {
    let Some(entry) = sessions.get_mut(id) else {
        return false;
    };
    if entry.session.paged_cache.is_some() {
        return false;
    }
    entry
        .session
        .cache
        .reseed_prefix(&m.k_data, &m.v_data, matched)
}

/// Parse TEMPURA_CCD_CORES env var.
/// "0-15"  -> (16, Some(0..=15))   pin to CCD0
/// "16-31" -> (16, Some(16..=31))  pin to CCD1
/// "0-31"  -> (32, Some(0..=31))   pin all, no migration
/// unset   -> (available, None)    no pinning (default)
fn parse_ccd_cores_env() -> (usize, Option<Vec<usize>>) {
    let available = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8);
    match std::env::var("TEMPURA_CCD_CORES").ok().as_deref() {
        Some(s) => {
            let parts: Vec<&str> = s.splitn(2, '-').collect();
            if parts.len() == 2 {
                if let (Ok(start), Ok(end)) = (parts[0].parse::<usize>(), parts[1].parse::<usize>())
                {
                    let cores: Vec<usize> = (start..=end).collect();
                    let n = cores.len();
                    return (n, Some(cores));
                }
            }
            (available, None)
        }
        None => (available, None),
    }
}

pub struct EngineTask {
    model: Arc<dyn InferenceModel>,
    rx: mpsc::Receiver<EngineRequest>,
    /// Shared with AppState (Prometheus gauges).  Lock is held ONLY for
    /// scheduler operations, never across model forwards.
    scheduler: Arc<Mutex<BatchScheduler>>,
    /// Full request payloads; the scheduler queues carry only the
    /// lightweight InferenceRequest projection.
    payloads: HashMap<String, EngineRequest>,
    /// Serving prefix cache (multi-turn KV reuse): hashed full-prompt
    /// entries holding the prompt's per-layer f32 KV, keyed with the
    /// request's cache_salt (tenant isolation).  On admission a hit
    /// reseeds the session's KV with the matched span; at prefill
    /// completion the prompt's KV is stored.  None =
    /// TEMPURA_NO_PREFIX_CACHE=1 or a model family whose session state
    /// goes beyond KV (hybrid DeltaNet / qwen4 / MLA / gemma4) -- reuse
    /// would be unsound there.
    prefix_cache: Option<tempura_engine::SharedPrefixCache>,
    /// Block-granular table (#25): exactly one of `prefix_cache` /
    /// `prefix_blocks` is Some (block mode is the DEFAULT;
    /// TEMPURA_NO_PREFIX_BLOCK_CACHE=1 bisects to the full-prompt arm
    /// above).  Stores run at REQUEST RETIREMENT over the full run
    /// (prompt + generated reply) in 16-token chain-hashed blocks --
    /// the reply-span KV that lifts the multi-turn coverage ceiling
    /// (65.1% -> 88.5% static on the recorded corpus).
    prefix_blocks: Option<tempura_engine::SharedPrefixBlockTable>,
    /// Cached eligibility verdict for `prefix_cache` (family check).
    prefix_eligible: bool,
    /// Async post-prefill KV snapshotter (the 2026-12-08e store-tax
    /// fix): enqueues the raw-dtype D2H on the engine stream and hands
    /// the wait + materialise + table-insert to a background thread --
    /// the entry becomes probe-able only when its KV is resident.
    /// None = CPU build or TEMPURA_NO_ASYNC_PREFIX_STORE=1 (the sync
    /// store fallback runs).  Declared BEFORE the KV pool fields: the
    /// Drop join must drain every in-flight copy before the pool runs
    /// drop.
    #[cfg(feature = "cutile")]
    prefix_store: Option<crate::prefix_store::PrefixSnapshotter>,
    /// Process-shared GPU KV page pool (p24-kv-swap).  None = CPU model,
    /// pool creation failed, or TEMPURA_NO_KV_POOL=1 -- the engine runs
    /// the per-session CPU path.
    #[cfg(feature = "cutile")]
    kv_pool: Option<Arc<Mutex<tempura_engine::cutile_kv_cache::GpuKvPagePool>>>,
    #[cfg(feature = "cutile")]
    kv_pool_tried: bool,
    /// Per-session pooled KV runs, keyed by request id.  Kept OUT of
    /// ActiveSession so a decode batch can move them into a contiguous
    /// slice for forward_batch_decode (and so dropping a session frees
    /// its run regardless of the sessions map).
    #[cfg(feature = "cutile")]
    kv_caches: HashMap<String, tempura_engine::cutile_kv_cache::CutileKvCache>,
    /// Draft model for speculative decoding (--draft-model; None =
    /// speculation off, the default).
    #[cfg(feature = "cutile")]
    draft_model: Option<Arc<dyn InferenceModel>>,
    /// The draft's own KV page pool (dims come from the draft config).
    /// Created lazily AFTER the target pool so pool sizing sees the
    /// target's allocation first (VRAM order matters on one card).
    #[cfg(feature = "cutile")]
    draft_kv_pool: Option<Arc<Mutex<tempura_engine::cutile_kv_cache::GpuKvPagePool>>>,
    #[cfg(feature = "cutile")]
    draft_kv_pool_tried: bool,
    /// Per-request draft state (lazy: materialized on the session's first
    /// decode-ready tick).
    #[cfg(feature = "cutile")]
    draft_caches: HashMap<String, DraftCache>,
    /// EAGLE-3 head sessions (see eagle.rs; solo decode path only).
    #[cfg(feature = "cutile")]
    eagle_states: HashMap<String, EagleSessionState>,
    /// The head's shared 1-layer KV pool.
    #[cfg(feature = "cutile")]
    eagle_kv_pool: Option<Arc<Mutex<tempura_engine::cutile_kv_cache::GpuKvPagePool>>>,
    #[cfg(feature = "cutile")]
    eagle_kv_pool_tried: bool,
    #[cfg(feature = "cutile")]
    spec_stats: SpecStats,
    /// Stall-watch bookkeeping (the livelock failure path): per request
    /// id, the last observed progress marker (prefill_offset +
    /// generated.len()) and when it last CHANGED.  A request whose
    /// marker has not moved for `stall_timeout()` fails with a clean
    /// error instead of hanging (covers never-admitted payloads too --
    /// their marker stays 0 from arrival).
    progress_watch: HashMap<String, (usize, std::time::Instant)>,
    /// Last time the (rate-limited) stall/requeue diagnostic fired per
    /// id -- keeps a livelock from generating millions of log lines
    /// (3.1M "requeued" lines at c=4 on the hybrid, 2026-12-08d).
    last_stall_log: HashMap<String, std::time::Instant>,
    /// Requests the step paths marked for terminal failure this tick:
    /// (id, error message).  Un-fittable growth (need > the whole pool)
    /// and stall-timeout expiries land here; the run loop drains it
    /// into `EngineEvent::Error` + retirement -- the failure path that
    /// was missing (requests used to hang forever).
    doomed: Vec<(String, String)>,
    /// CONSECUTIVE failed growth/admission attempts per request id
    /// (the compaction trigger's cost-accounting: the FIRST deferral
    /// is cheaper than any compaction copy, so compaction only fires
    /// once a deferral has actually persisted -- TEMPURA_KV_COMPACT_
    /// AFTER, default 1).  Cleared the moment a growth/admission
    /// succeeds.
    #[cfg(feature = "cutile")]
    growth_deferrals: HashMap<String, u32>,
    /// Compaction telemetry (cost accounting): events, copied bytes,
    /// elapsed µs -- reported in the sched-debug dump.
    #[cfg(feature = "cutile")]
    compact_events: u64,
    #[cfg(feature = "cutile")]
    compact_bytes: u64,
    #[cfg(feature = "cutile")]
    compact_us: u64,
}

impl EngineTask {
    /// `draft_model` is only used on the cutile (GPU pooled) path; on CPU
    /// builds it is ignored (speculation is GPU-serving v1).
    pub fn new(
        model: Arc<dyn InferenceModel>,
        draft_model: Option<Arc<dyn InferenceModel>>,
        rx: mpsc::Receiver<EngineRequest>,
        scheduler: Arc<Mutex<BatchScheduler>>,
    ) -> Self {
        // inference_pool (staticpar) is initialized lazily on first GEMV call;
        // CCD pinning is handled via TEMPURA_CCD_CORES env var read by parse_ccd_cores_env
        // which is kept for future use but no longer wires a Rayon pool here.
        let _ = parse_ccd_cores_env();
        let _ = &draft_model;
        // Prefix-cache eligibility: reuse is sound only when the session
        // state at position N is fully captured by the KV cache (plain
        // attention families).  Hybrid DeltaNet / qwen4 / MLA / gemma4
        // carry recurrence, indexer, latent or PLE state the cache does
        // not hold -- a hit there must degrade to a full re-prefill.
        let cfg = model.config();
        let prefix_eligible = cfg.num_deltanet_layers() == 0
            && cfg.qwen4.is_none()
            && cfg.mla.is_none()
            && cfg.gemma4.is_none()
            // Blob-backed models (the npu bridge) carry the context in
            // the blob's IO buffers, not the session's KvCache.
            && model.prefix_cache_eligible();
        // Block-granular entries are the DEFAULT (#25); the full-prompt
        // scheme stays as the TEMPURA_NO_PREFIX_BLOCK_CACHE=1 bisect
        // arm.  Exactly one of the two tables is Some.
        let block_mode = std::env::var("TEMPURA_NO_PREFIX_CACHE").as_deref() != Ok("1")
            && std::env::var("TEMPURA_NO_PREFIX_BLOCK_CACHE").as_deref() != Ok("1");
        let prefix_cache = if std::env::var("TEMPURA_NO_PREFIX_CACHE").as_deref() == Ok("1") {
            None
        } else {
            let max_tokens = std::env::var("TEMPURA_PREFIX_CACHE_MAX_TOKENS")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|&t| t > 0)
                .unwrap_or(tempura_engine::DEFAULT_PREFIX_CACHE_MAX_TOKENS);
            if block_mode {
                None
            } else {
                Some(tempura_engine::new_shared_prefix_cache_with_budget(
                    128, max_tokens,
                ))
            }
        };
        let prefix_blocks = if block_mode {
            let max_tokens = std::env::var("TEMPURA_PREFIX_CACHE_MAX_TOKENS")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|&t| t > 0)
                .unwrap_or(tempura_engine::DEFAULT_PREFIX_CACHE_MAX_TOKENS);
            Some(tempura_engine::new_shared_prefix_block_table(
                1024, max_tokens,
            ))
        } else {
            None
        };
        // EAGLE-3 head speculation conditions the head on the target's
        // per-chunk hidden-state taps; a reused prefix never produces
        // taps for its span, so reuse is disabled when a head is loaded
        // (correctness holds either way -- verify is output-equivalent
        // -- but the head's own position bookkeeping assumes it saw
        // every prompt token).
        #[cfg(feature = "cutile")]
        let eagle_active = model.eagle_active();
        #[cfg(not(feature = "cutile"))]
        let eagle_active = false;
        let prefix_eligible = prefix_eligible && !eagle_active;
        #[cfg(feature = "cutile")]
        let prefix_store = {
            let table = match (&prefix_cache, &prefix_blocks) {
                (Some(t), None) => Some(crate::prefix_store::SnapshotTable::Full(t.clone())),
                (None, Some(t)) => Some(crate::prefix_store::SnapshotTable::Block(t.clone())),
                _ => None,
            };
            table
                .filter(|_| std::env::var("TEMPURA_NO_ASYNC_PREFIX_STORE").as_deref() != Ok("1"))
                .map(crate::prefix_store::PrefixSnapshotter::new)
        };
        Self {
            model,
            #[cfg(feature = "cutile")]
            draft_model,
            rx,
            scheduler,
            payloads: HashMap::new(),
            prefix_cache,
            prefix_blocks,
            prefix_eligible,
            #[cfg(feature = "cutile")]
            prefix_store,
            #[cfg(feature = "cutile")]
            kv_pool: None,
            #[cfg(feature = "cutile")]
            kv_pool_tried: false,
            #[cfg(feature = "cutile")]
            kv_caches: HashMap::new(),
            #[cfg(feature = "cutile")]
            draft_kv_pool: None,
            #[cfg(feature = "cutile")]
            draft_kv_pool_tried: false,
            #[cfg(feature = "cutile")]
            draft_caches: HashMap::new(),
            #[cfg(feature = "cutile")]
            eagle_states: HashMap::new(),
            #[cfg(feature = "cutile")]
            eagle_kv_pool: None,
            #[cfg(feature = "cutile")]
            eagle_kv_pool_tried: false,
            #[cfg(feature = "cutile")]
            spec_stats: SpecStats::default(),
            progress_watch: HashMap::new(),
            last_stall_log: HashMap::new(),
            doomed: Vec::new(),
            #[cfg(feature = "cutile")]
            growth_deferrals: HashMap::new(),
            #[cfg(feature = "cutile")]
            compact_events: 0,
            #[cfg(feature = "cutile")]
            compact_bytes: 0,
            #[cfg(feature = "cutile")]
            compact_us: 0,
        }
    }

    /// Override the serving prefix cache (tests share the Arc to read
    /// counters; a future extension can share it with AppState for
    /// /metrics).
    pub fn with_prefix_cache(mut self, cache: tempura_engine::SharedPrefixCache) -> Self {
        self.prefix_cache = Some(cache.clone());
        self.prefix_blocks = None;
        // The snapshotter binds the table at construction -- rebind so
        // async stores land in the overridden table (the old worker
        // drains on drop).
        #[cfg(feature = "cutile")]
        {
            self.prefix_store =
                if std::env::var("TEMPURA_NO_ASYNC_PREFIX_STORE").as_deref() == Ok("1") {
                    None
                } else {
                    Some(crate::prefix_store::PrefixSnapshotter::new(
                        crate::prefix_store::SnapshotTable::Full(cache),
                    ))
                };
        }
        self
    }

    /// The block-granular twin of [`Self::with_prefix_cache`].
    pub fn with_prefix_block_cache(
        mut self,
        cache: tempura_engine::SharedPrefixBlockTable,
    ) -> Self {
        self.prefix_cache = None;
        self.prefix_blocks = Some(cache.clone());
        #[cfg(feature = "cutile")]
        {
            self.prefix_store =
                if std::env::var("TEMPURA_NO_ASYNC_PREFIX_STORE").as_deref() == Ok("1") {
                    None
                } else {
                    Some(crate::prefix_store::PrefixSnapshotter::new(
                        crate::prefix_store::SnapshotTable::Block(cache),
                    ))
                };
        }
        self
    }

    /// Create the shared KV pool on first use (lazily: the model may not
    /// be fully loaded at construction).  Honors TEMPURA_NO_KV_POOL.
    #[cfg(feature = "cutile")]
    fn ensure_kv_pool(&mut self) {
        if self.kv_pool_tried {
            return;
        }
        self.kv_pool_tried = true;
        if std::env::var("TEMPURA_NO_KV_POOL").as_deref() == Ok("1") {
            return;
        }
        self.kv_pool = self.model.new_kv_pool();
        if self.kv_pool.is_some() {
            eprintln!("[engine] multi-session GPU KV pool enabled (p24-kv-swap)");
        }
    }

    #[cfg(not(feature = "cutile"))]
    fn ensure_kv_pool(&mut self) {}

    /// Speculative decode depth K (number of draft tokens per verify
    /// cycle).  TEMPURA_SPEC_K bisects; default 4.
    #[cfg(feature = "cutile")]
    fn spec_k(&self) -> usize {
        std::env::var("TEMPURA_SPEC_K")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|k| (2..=16).contains(k))
            .unwrap_or(4)
    }

    /// Create the DRAFT's KV pool on first use (after the target pool --
    /// VRAM order).  Honors TEMPURA_NO_KV_POOL.
    #[cfg(feature = "cutile")]
    fn ensure_draft_kv_pool(&mut self) {
        if self.draft_kv_pool_tried || self.draft_model.is_none() {
            return;
        }
        self.draft_kv_pool_tried = true;
        if std::env::var("TEMPURA_NO_KV_POOL").as_deref() == Ok("1") {
            return;
        }
        self.draft_kv_pool = self.draft_model.as_ref().and_then(|m| m.new_kv_pool());
        if self.draft_kv_pool.is_some() {
            eprintln!(
                "[engine] speculative decoding enabled (draft pool up, K={})",
                self.spec_k()
            );
        }
    }

    #[cfg(feature = "cutile")]
    fn pool_free_pages(&self) -> usize {
        self.kv_pool
            .as_ref()
            .and_then(|p| p.lock().ok().map(|p| p.free_pages()))
            .unwrap_or(0)
    }

    /// Largest CONTIGUOUS free run in the pool -- what an allocation
    /// can actually use.  Every admission/growth gate must use this,
    /// NOT `pool_free_pages` (the count): under fragmentation the count
    /// can be large while no contiguous run fits a fresh session (the
    /// 2026-12-08d admission-requeue storm -- 3.1M requeue lines with
    /// the count-based gate green).
    #[cfg(feature = "cutile")]
    fn pool_largest_free_run(&self) -> usize {
        self.kv_pool
            .as_ref()
            .and_then(|p| p.lock().ok().map(|p| p.largest_free_run()))
            .unwrap_or(0)
    }

    /// Total pool pages -- the un-fittability bound: a request whose
    /// page need exceeds this can NEVER be resident, no matter how
    /// many victims are evicted.
    #[cfg(feature = "cutile")]
    fn pool_total_pages(&self) -> usize {
        self.kv_pool
            .as_ref()
            .and_then(|p| p.lock().ok().map(|p| p.total_pages()))
            .unwrap_or(usize::MAX)
    }

    /// Rate-limited stall diagnostic (at most one line per id per 10 s):
    /// a livelock must not also drown the log (3.1M lines measured).
    fn stall_log(&mut self, id: &str, msg: String) {
        let now = std::time::Instant::now();
        let due = self
            .last_stall_log
            .get(id)
            .is_none_or(|t| now.duration_since(*t).as_secs() >= 10);
        if due {
            self.last_stall_log.insert(id.to_string(), now);
            eprintln!("[engine] {msg}");
        }
    }

    /// TEMPURA_SCHED_DEBUG=1: a 5 s-rate-limited scheduler-state dump
    /// (the livelock hunts' instrument -- pool pages accounted per
    /// session: where the pool's pages actually are).
    fn sched_debug_dump(
        &mut self,
        #[cfg(feature = "cutile")] sessions: &HashMap<String, ActiveSession>,
        #[cfg(not(feature = "cutile"))] _sessions: &HashMap<String, ActiveSession>,
    ) {
        if std::env::var("TEMPURA_SCHED_DEBUG").as_deref() != Ok("1") {
            return;
        }
        let now = std::time::Instant::now();
        if self
            .last_stall_log
            .get("__sched_debug__")
            .is_some_and(|t| now.duration_since(*t).as_secs() < 5)
        {
            return;
        }
        self.last_stall_log
            .insert("__sched_debug__".to_string(), now);
        #[cfg(feature = "cutile")]
        {
            let (free, largest, total) = match self.kv_pool.as_ref().and_then(|p| p.lock().ok()) {
                Some(p) => (p.free_pages(), p.largest_free_run(), p.total_pages()),
                None => (0, 0, 0),
            };
            let mut sched_state = String::new();
            if let Ok(sched) = self.scheduler.lock() {
                sched_state = format!(
                    "active={} swapped={} pending={} preempted={}",
                    sched.active_count(),
                    sched.swapped_count(),
                    sched.pending_count(),
                    sched.preempted_count()
                );
                for s in sched.active_sequences() {
                    let run = self
                        .kv_caches
                        .get(&s.request_id)
                        .map(|kv| format!("run={}base={}", kv.run_pages(), kv.base_page()))
                        .unwrap_or_else(|| "run=-".into());
                    sched_state.push_str(&format!(
                        " | {}[{:?} kvt={} {} sess={}]",
                        &s.request_id[s.request_id.len().saturating_sub(6)..],
                        s.state,
                        s.kv_tokens,
                        run,
                        sessions.contains_key(&s.request_id)
                    ));
                }
            }
            // Orphaned engine-side runs: kv_caches entries whose id is
            // nowhere in the scheduler (leak signature).
            let orphaned: Vec<String> = self
                .kv_caches
                .keys()
                .filter(|id| match self.scheduler.lock() {
                    Ok(s) => !s.in_system(id),
                    Err(_) => false,
                })
                .cloned()
                .collect();
            let orphan_pages: usize = orphaned
                .iter()
                .filter_map(|id| self.kv_caches.get(id).map(|kv| kv.run_pages()))
                .sum();
            eprintln!(
                "[sched-debug] pool free={free} largest={largest} total={total} {sched_state} \
                 | orphans={} ({} pages) | compact events={} bytes={} us={}",
                orphaned.len(),
                orphan_pages,
                self.compact_events,
                self.compact_bytes,
                self.compact_us
            );
        }
    }

    #[cfg(feature = "cutile")]
    fn pages_for(tokens: usize) -> usize {
        tempura_engine::cutile_kv_cache::CutileKvCache::pages_for_tokens(tokens)
    }

    /// Swap out one scheduler-selected LRU/priority victim (not in
    /// `protect`).  Returns true when a victim was swapped (or stale
    /// accounting was cleaned up) and the caller should retry.
    #[cfg(feature = "cutile")]
    fn evict_one(&mut self, protect: &[String]) -> bool {
        let protect_refs: Vec<&str> = protect.iter().map(|s| s.as_str()).collect();
        let victim = {
            let Ok(sched) = self.scheduler.lock() else {
                return false;
            };
            sched.select_swap_victim(&protect_refs)
        };
        let Some(victim) = victim else {
            return false;
        };
        match self.kv_caches.get_mut(&victim) {
            Some(vkv) => {
                let live = vkv.seq_len();
                let freed = vkv.run_pages();
                match vkv.swap_out() {
                    Ok(()) => {
                        if let Ok(mut sched) = self.scheduler.lock() {
                            sched.mark_swapped(&victim);
                        }
                        eprintln!(
                            "[engine] swapped out {victim} ({live} tokens, {freed} \
                             pages) to the DRAM tier"
                        );
                        true
                    }
                    Err(e) => {
                        eprintln!("[engine] swap_out failed for {victim}: {e}");
                        false
                    }
                }
            }
            None => {
                // Victim has no GPU run (stale accounting) --
                // mark it swapped so it stops being selected.
                if let Ok(mut sched) = self.scheduler.lock() {
                    sched.mark_swapped(&victim);
                }
                true
            }
        }
    }

    /// Attempt ONE single-victim compaction pass (2026-12-10, the
    /// livelock round's structural follow-up): ask the pool's planner
    /// for the live run whose relocation into an existing hole
    /// coalesces a `need_pages`-contiguous run, then execute it --
    /// stream-ordered D2D copy of the victim's live prefix, exact-run
    /// allocation per the plan, atomic run/bookkeeping update on the
    /// engine thread (between forwards: no kernel ever observes a
    /// half-moved run; the copies are ordered behind every prior read
    /// and ahead of every later use on the same stream).
    ///
    /// Victims: every RESIDENT session's run except the protected
    /// ones (the sessions whose growth triggered this); the REQUESTER
    /// itself may be the chosen victim when allow_requester is set
    /// (moving the growing session into a hole so its neighbors
    /// coalesce is a legitimate relocation the growth-realloc arm
    /// cannot express).  The planner picks the SMALLEST relocatable
    /// victim (cheapest copy) with a strictly-coalescing yield -- it
    /// never returns a churn move.  Returns true when a relocation
    /// happened and the caller should retry its allocation.
    #[cfg(feature = "cutile")]
    fn try_compaction(
        &mut self,
        need_pages: usize,
        protect: &[String],
        allow_requester: Option<&str>,
    ) -> bool {
        if std::env::var("TEMPURA_NO_KV_COMPACT").as_deref() == Ok("1") {
            return false;
        }
        let Some(pool_arc) = self.kv_pool.clone() else {
            return false;
        };
        let budget_mb: f64 = std::env::var("TEMPURA_KV_COMPACT_MAX_MB")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(1024.0);
        // Candidate victim runs: resident sessions, not protected (the
        // requester is allowed through `allow_requester`).
        let mut candidates: Vec<(String, tempura_engine::gpu_page_pool::Run, u64)> = Vec::new();
        for (id, kv) in self.kv_caches.iter() {
            if kv.run_pages() == 0 {
                continue; // swapped/dedicated: nothing to move
            }
            if protect.contains(id) && allow_requester != Some(id.as_str()) {
                continue;
            }
            let bytes = kv.live_copy_bytes() as f64;
            if budget_mb > 0.0 && bytes > budget_mb * 1_048_576.0 {
                continue; // over budget: deferral is cheaper than this copy
            }
            candidates.push((
                id.clone(),
                tempura_engine::gpu_page_pool::Run {
                    start: kv.base_page(),
                    pages: kv.run_pages(),
                },
                bytes as u64,
            ));
        }
        if candidates.is_empty() {
            return false;
        }
        let plan = {
            let Ok(pool) = pool_arc.lock() else {
                return false;
            };
            let runs: Vec<tempura_engine::gpu_page_pool::Run> =
                candidates.iter().map(|(_, r, _)| *r).collect();
            pool.plan_compaction(&runs, need_pages)
        };
        let Some((victim_run, target_run)) = plan else {
            return false; // no strictly-coalescing single move: defer as today
        };
        let Some((victim_id, _, copy_bytes)) = candidates
            .iter()
            .find(|(_, r, _)| *r == victim_run)
            .cloned()
        else {
            return false;
        };
        // Execute: reserve the EXACT planned destination, then move the
        // victim's live prefix into it (stream-ordered) and free the old
        // run.  The engine is single-threaded here; the pool lock cannot
        // race between plan and alloc.
        let target = {
            let Ok(mut pool) = pool_arc.lock() else {
                return false;
            };
            pool.alloc_pages_exact(target_run.start, target_run.pages)
        };
        let Some(target) = target else {
            return false;
        };
        let t0 = std::time::Instant::now();
        let moved = match self.kv_caches.get_mut(&victim_id) {
            Some(kv) => kv.relocate_to(target).is_ok(),
            None => false,
        };
        if moved {
            // The D2D copies are ASYNC -- synchronize so the telemetry
            // reports the COPY the stream actually performs (what the
            // next forward waits on), not the enqueue.  This is also
            // the honest stall: relaunching decode over a half-copied
            // run would read stale pages (the copies are stream-ordered,
            // so correctness never depends on this sync -- only the
            // measurement and the next forward's head do).
            if let Some(kv) = self.kv_caches.get(&victim_id) {
                let _ = kv.snapshot_stream().synchronize();
            }
        }
        if !moved {
            // Undo the reservation so the failed move cannot leak pages.
            if let Ok(mut pool) = pool_arc.lock() {
                pool.free_pages_alloc(target);
            }
            eprintln!("[engine] compaction move failed for {victim_id}; target released");
            return false;
        }
        let us = t0.elapsed().as_micros() as u64;
        self.compact_events += 1;
        self.compact_bytes += copy_bytes;
        self.compact_us += us;
        eprintln!(
            "[compact] moved {victim_id} ({} pages, base {} -> {}) to coalesce a \
             {need_pages}-page run: {copy_bytes} bytes in {us} µs ({:.2} GB/s)",
            victim_run.pages,
            victim_run.start,
            target.start,
            if us > 0 {
                copy_bytes as f64 / (us as f64 * 1e-6)
            } else {
                0.0
            }
        );
        true
    }

    /// Ensure the run for `id` can hold `tokens`; on pool exhaustion,
    /// swap out a scheduler-selected victim (never one of `protect`) and
    /// retry.  Returns false when no victim can satisfy the growth (the
    /// caller defers this sequence to a later tick).  A need that
    /// exceeds the WHOLE pool is terminal: the request can never be
    /// resident at this length, so it is doomed (clean error) instead
    /// of deferred forever.
    #[cfg(feature = "cutile")]
    fn ensure_capacity_with_eviction(
        &mut self,
        id: &str,
        tokens: usize,
        protect: &[String],
    ) -> bool {
        loop {
            let Some(kv) = self.kv_caches.get_mut(id) else {
                return false;
            };
            match kv.try_ensure_capacity(tokens) {
                Ok(()) => {
                    // Progress: the consecutive-deferral streak that gates
                    // compaction resets (2026-12-10).
                    self.growth_deferrals.remove(id);
                    return true;
                }
                Err(tempura_engine::cutile_kv_cache::EnsureCapacityError::Kernel(e)) => {
                    eprintln!("[engine] KV run growth kernel failure for {id}: {e}");
                    return false;
                }
                Err(tempura_engine::cutile_kv_cache::EnsureCapacityError::Exhausted(info)) => {
                    if info.need_pages > self.pool_total_pages() {
                        self.doomed.push((
                            id.to_string(),
                            format!(
                                "context length needs {} KV pages but the pool holds {} \
                                 -- request can never fit; reduce the context or raise \
                                 TEMPURA_KV_POOL_TOKENS",
                                info.need_pages,
                                self.pool_total_pages()
                            ),
                        ));
                        return false;
                    }
                    // COMPACTION FIRST (2026-12-10, the livelock round's
                    // structural follow-up): on the fragmentation
                    // signature -- enough total free pages, no contiguous
                    // run -- a single relocation can unblock the growth
                    // WITHOUT evicting anyone (swap-out costs a D2H of the
                    // whole live prefix + eventually an H2D back; a
                    // compaction copy stays on-device).  Cost-aware: only
                    // after the deferral has persisted
                    // (TEMPURA_KV_COMPACT_AFTER consecutive failures) --
                    // the first deferral tick is cheaper than a copy.
                    let deferrals = {
                        let e = self.growth_deferrals.entry(id.to_string()).or_insert(0);
                        *e += 1;
                        *e
                    };
                    if compaction_wanted(
                        info.need_pages,
                        info.free_pages,
                        info.largest_free_run,
                        deferrals,
                        compaction_after_deferrals(),
                    ) && self.try_compaction(info.need_pages, protect, Some(id))
                    {
                        continue; // retry the growth against the coalesced pool
                    }
                    if !self.evict_one(protect) {
                        self.stall_log(
                            id,
                            format!(
                                "KV pool exhausted (need {} pages, {} free, largest \
                                 contiguous run {}) and no eviction candidate -- deferring {id}",
                                info.need_pages, info.free_pages, info.largest_free_run
                            ),
                        );
                        return false;
                    }
                }
            }
        }
    }

    /// Resume swapped sequences while the pool has headroom (priority
    /// order).  The +256-token margin matches the fresh-run headroom so
    /// a resumed sequence does not immediately re-exhaust the pool.
    ///
    /// OVERSUBSCRIPTION GUARD (the 2026-12-08d thrash cure): a swapped
    /// sequence is resumed only when the PROJECTED resident demand
    /// (current residents + the candidate + growth headroom) fits the
    /// pool.  Resuming everything that fits by page count put the
    /// engine in a swap-out-all / swap-in-all cycle per prefill chunk
    /// (aggregate demand > pool): nobody finished, clients hung at
    /// 0.3 tok/s.  Under the guard the excess waits queued (bounded by
    /// the stall timeout) while the residents FINISH and free their
    /// runs -- queueing instead of thrashing.
    #[cfg(feature = "cutile")]
    fn try_swap_ins(&mut self, sessions: &HashMap<String, ActiveSession>) {
        let candidates = {
            let Ok(sched) = self.scheduler.lock() else {
                return;
            };
            sched.swapped_ids()
        };
        for id in candidates {
            let Some(entry) = sessions.get(&id) else {
                continue;
            };
            let want = {
                let Some(kv) = self.kv_caches.get(&id) else {
                    continue;
                };
                entry.session.position.max(kv.seq_len()) + 256
            };
            // Contiguity-aware headroom: the swap-in allocates a
            // contiguous run, so the COUNT of free pages is not the
            // relevant quantity (fragmentation signature).
            if self.pool_largest_free_run() < Self::pages_for(want) {
                // A swapped session is the SLOW path (its client is
                // already ITL-stalled and a swap-out was already paid) --
                // so unlike the growth path there is no deferral streak:
                // when the count suffices but no contiguous run does,
                // attempt ONE compaction pass immediately, then re-check
                // before deferring (2026-12-10).  The oversubscription
                // guard below still applies after a successful pass.
                let want_pages = Self::pages_for(want);
                if self.pool_free_pages() >= want_pages
                    && self.try_compaction(want_pages, &[], None)
                    && self.pool_largest_free_run() < Self::pages_for(want)
                {
                    break;
                }
                if self.pool_largest_free_run() < want_pages {
                    break; // pool still tight; higher-priority candidates first
                }
            }
            // Aggregate oversubscription guard (anti-thrash) with the
            // solo floor: see swap_in_admissible -- the headroom term
            // must never permanently disable re-admission (the TLA+
            // SwapIn liveness contract).
            let admissible = {
                let resident_pages = {
                    match self.scheduler.lock() {
                        Ok(sched) => Self::pages_for(sched.resident_kv_tokens()),
                        Err(_) => break,
                    }
                };
                swap_in_admissible(
                    resident_pages,
                    Self::pages_for(want),
                    Self::pages_for(ADMISSION_HEADROOM_TOKENS),
                    self.pool_total_pages(),
                    self.pool_largest_free_run(),
                )
            };
            if !admissible {
                break; // let the current residents finish first
            }
            let Some(kv) = self.kv_caches.get_mut(&id) else {
                continue;
            };
            match kv.swap_in(want) {
                Ok(()) => {
                    let tokens = kv.seq_len();
                    if let Ok(mut sched) = self.scheduler.lock() {
                        sched.mark_resident(&id, tokens);
                    }
                }
                Err(e) => {
                    eprintln!("[engine] swap_in failed for {id}: {e}");
                    break;
                }
            }
        }
    }

    /// Minimum matched span (tokens) worth reseeding: below this the
    /// mirror write + upload costs more than the saved prefill.
    const MIN_PREFIX_REUSE_TOKENS: usize = 32;

    fn prefix_salt(&self, id: &str) -> Option<String> {
        self.payloads.get(id).and_then(|p| p.cache_salt.clone())
    }

    /// Prefix-cache counters (hits, tokens_saved, entries, cached
    /// tokens) for tests and observability; None when disabled.
    pub fn prefix_cache_stats(&self) -> Option<(u64, u64, usize, usize)> {
        if let Some(table) = self.prefix_blocks.as_ref() {
            let t = table.lock().ok()?;
            return Some((t.hit_count(), t.tokens_saved(), t.len(), t.cached_tokens()));
        }
        let table = self.prefix_cache.as_ref()?.lock().ok()?;
        Some((
            table.hit_count(),
            table.tokens_saved(),
            table.len(),
            table.cached_tokens(),
        ))
    }

    /// Probe the serving prefix cache for `id`'s prompt and reseed the
    /// session's KV with the matched span (GPU: the pooled run via
    /// `reseed_prefix`; CPU: the session's own cache).  On any mismatch
    /// or failure the session is left at offset 0 -- a full prefill,
    /// exactly the pre-cache behavior.  The match is capped at
    /// prompt_len-1: the last prompt token must still run through the
    /// forward to produce the first token's logits.
    fn try_prefix_reuse(&mut self, sessions: &mut HashMap<String, ActiveSession>, id: &str) {
        if !self.prefix_eligible || (self.prefix_cache.is_none() && self.prefix_blocks.is_none()) {
            return;
        }
        let (prompt_len, prompt) = match sessions.get(id) {
            Some(e) => (e.prefill_tokens.len(), e.prefill_tokens.clone()),
            None => return,
        };
        if prompt_len < Self::MIN_PREFIX_REUSE_TOKENS + 1 {
            return;
        }
        let salt = self.prefix_salt(id);
        let m = if let Some(table) = self.prefix_blocks.as_ref() {
            let Ok(mut table) = table.lock() else {
                return;
            };
            table
                .probe_blocks(&prompt, salt.as_deref())
                .filter(|m| m.matched_len >= Self::MIN_PREFIX_REUSE_TOKENS)
                .map(|m| tempura_engine::PrefixMatch {
                    matched_len: m.matched_len.min(prompt_len - 1),
                    k_data: m.k_data,
                    v_data: m.v_data,
                })
        } else {
            let Ok(mut table) = self.prefix_cache.as_ref().unwrap().lock() else {
                return;
            };
            table
                .probe_for_reuse(&prompt, salt.as_deref())
                .filter(|m| m.matched_len >= Self::MIN_PREFIX_REUSE_TOKENS)
                .map(|m| tempura_engine::PrefixMatch {
                    matched_len: m.matched_len.min(prompt_len - 1),
                    k_data: m.k_data,
                    v_data: m.v_data,
                })
        };
        let Some(m) = m else {
            return;
        };
        let matched = m.matched_len;

        #[cfg(feature = "cutile")]
        let reseeded = match self.kv_caches.get_mut(id) {
            Some(kv) => kv.reseed_prefix(&m.k_data, &m.v_data, matched),
            None => reseed_cpu_session(sessions, id, &m, matched),
        };
        #[cfg(not(feature = "cutile"))]
        let reseeded = reseed_cpu_session(sessions, id, &m, matched);
        if !reseeded {
            return; // full prefill, the pre-cache behavior
        }
        let entry = sessions.get_mut(id).expect("prompt session");
        entry.prefill_offset = matched;
        entry.session.position = matched;
        if let Ok(mut sched) = self.scheduler.lock() {
            sched.note_prefix_matched(id, matched);
        }
        eprintln!(
            "[engine] prefix cache hit for {id}: {matched}/{} prompt tokens reused",
            prompt_len
        );
    }

    /// Offer the completed prompt's KV to the prefix cache.  GPU path:
    /// ASYNC by default -- enqueue the raw-dtype per-layer D2H on the
    /// engine stream and hand the wait + store to the snapshotter's
    /// background thread (the entry becomes probe-able only once its
    /// KV is resident in DRAM; the 2026-12-08e post-prefill D2H was
    /// tick-blocking, a ~5% TTFT tax on no-reuse shapes).  Fallbacks,
    /// each keeping the hit rate: no free staging slot / enqueue error
    /// / TEMPURA_NO_ASYNC_PREFIX_STORE=1 -> the old SYNCHRONOUS store.
    /// CPU path: store straight from the session's cache.
    fn store_prompt_prefix(&mut self, sessions: &mut HashMap<String, ActiveSession>, id: &str) {
        if !self.prefix_eligible || (self.prefix_cache.is_none() && self.prefix_blocks.is_none()) {
            return;
        }
        // Block mode stores the FULL run (prompt + reply) at request
        // retirement instead -- the prefill-completion prompt-only
        // store would re-store blocks the retirement walk already
        // covers (pure churn).
        if self.prefix_blocks.is_some() {
            return;
        }
        // Attribution bisect: probe intact, store suppressed.
        if std::env::var("TEMPURA_NO_PREFIX_STORE").as_deref() == Ok("1") {
            return;
        }
        let Some(entry) = sessions.get_mut(id) else {
            return;
        };
        if entry.prefix_stored {
            return;
        }
        entry.prefix_stored = true;
        let prompt = entry.prefill_tokens.clone();

        // Skip PROVABLY-USELESS stores before copying anything: an
        // entry that would be refused by the budget, immediately
        // evicted, or that replaces an identical entry is pure
        // snapshot churn (~100 MB of host writes per waste on the
        // no-reuse control shapes -- the wikitext residual tax).
        {
            let salt = self.prefix_salt(id);
            if let Ok(table) = self.prefix_cache.as_ref().unwrap().lock() {
                if !table.would_accept(prompt.len(), &prompt, salt.as_deref()) {
                    return;
                }
            }
        }

        #[cfg(feature = "cutile")]
        {
            let salt = self.prefix_salt(id);
            if let Some(kv) = self.kv_caches.get_mut(id) {
                let len = prompt.len();
                if len == 0 || kv.seq_len() != len {
                    return; // decode already advanced past the prompt
                }
                if let Some(store) = self.prefix_store.as_ref() {
                    if store.try_enqueue(kv, &prompt, salt.clone()) {
                        return; // the snapshot thread completes the store
                    }
                    // The ceiling / no-free-slot / seq-already-advanced
                    // cases all land here by design; the sync store
                    // below re-checks and stores what it can.
                    eprintln!(
                        "[engine] prefix-cache store: sync fallback for {id} (prompt_len={len})"
                    );
                }
                // Synchronous fallback: sync the host mirror, then snapshot
                // in the POOL'S OWN dtype (raw f16/e4m3 bits -- identity
                // roundtrip through the reseed cast; f32 pools keep f32).
                if let Err(e) = kv.sync_host_from_device(len) {
                    eprintln!("[engine] prefix-cache store skipped for {id}: sync failed: {e}");
                    return;
                }
                let n_layers = kv.n_layers();
                let dtype = kv.kv_dtype();
                let make = |sl: &[f32]| -> std::sync::Arc<tempura_engine::KvSnapshot> {
                    std::sync::Arc::new(match dtype {
                        tempura_engine::cutile_kv_cache::KvDtype::F32 => {
                            tempura_engine::KvSnapshot::from_f32(sl)
                        }
                        tempura_engine::cutile_kv_cache::KvDtype::F16 => {
                            tempura_engine::KvSnapshot::from_f32_as_f16(sl)
                        }
                        tempura_engine::cutile_kv_cache::KvDtype::E4M3 => {
                            tempura_engine::KvSnapshot::from_f32_as_e4m3(sl)
                        }
                    })
                };
                let k_data = (0..n_layers)
                    .map(|l| make(kv.get_kv_host_slices(l, len).0))
                    .collect();
                let v_data = (0..n_layers)
                    .map(|l| make(kv.get_kv_host_slices(l, len).1))
                    .collect();
                if let Ok(mut table) = self.prefix_cache.as_ref().unwrap().lock() {
                    table.store_kv_with_salt(&prompt, salt.as_deref(), k_data, v_data, len);
                }
                return;
            }
        }

        let entry = sessions.get_mut(id).expect("prompt session");
        if entry.session.paged_cache.is_some() || entry.prefill_tokens.is_empty() {
            return;
        }
        let salt = self.prefix_salt(id);
        if let Ok(mut table) = self.prefix_cache.as_ref().unwrap().lock() {
            table.store_with_salt(&prompt, &entry.session.cache, salt.as_deref());
        }
    }

    /// Block-granular store at REQUEST RETIREMENT (#25): the completed
    /// run (prompt + generated reply) is chain-walked and only the span
    /// beyond the deepest stored block is snapshotted -- the reply-span
    /// KV the full-prompt scheme never stored (the 65.1% -> 88.5%
    /// coverage lever).  MUST run before the session/KV drop frees the
    /// run's pages: the enqueued D2D is stream-ordered ahead of any
    /// later pool reuse on the same engine stream (the same invariant
    /// the prefill-completion store relies on).  Swapped-out sessions
    /// are skipped -- their device run is freed and the prefix lives in
    /// the DRAM mirror (store-from-mirror is the recorded follow-up).
    fn store_run_prefix_blocks(&mut self, sessions: &mut HashMap<String, ActiveSession>, id: &str) {
        if !self.prefix_eligible || self.prefix_blocks.is_none() {
            return;
        }
        // Attribution bisect: probe intact, store suppressed.
        if std::env::var("TEMPURA_NO_PREFIX_STORE").as_deref() == Ok("1") {
            return;
        }
        let Some(entry) = sessions.get(id) else {
            return;
        };
        // The cacheable run ends at the last token whose KV row EXISTS.
        // The final emitted token never entered a forward (its logits
        // came from the previous token's row), so its row is absent:
        // rows cover prompt + generated[..len-1].  Storing the token
        // list verbatim would fail the seq_len match below and silently
        // drop every store; storing a token whose row is missing would
        // reseed WRONG KV (the row the position should hold was never
        // computed).  A zero-generated request (max_new_tokens=0 edge)
        // keeps the full prompt span.
        let cut = usize::from(!entry.generated.is_empty());
        let entry_prompt_len = entry.prefill_tokens.len();
        let tokens: Vec<u32> = entry
            .prefill_tokens
            .iter()
            .chain(entry.generated[..entry.generated.len() - cut].iter())
            .copied()
            .collect();
        if tokens.is_empty() {
            return;
        }
        let salt = self.prefix_salt(id);
        let (span_start, specs) = {
            let Ok(mut table) = self.prefix_blocks.as_ref().unwrap().lock() else {
                return;
            };
            match table.plan_store(&tokens, entry_prompt_len, salt.as_deref()) {
                Some(x) => x,
                None => return, // churn / over-budget / nothing new
            }
        };

        #[cfg(feature = "cutile")]
        {
            // Only the pooled GPU run takes the device path -- a cutile
            // build whose session fell back to the CPU forward keeps
            // its truth in `session.cache` (the run never advanced
            // past the prompt, if it exists at all) and falls through
            // to the CPU arm below.
            let gpu_run = match self.kv_caches.get(id) {
                Some(kv) => kv.device_run_resident() && kv.seq_len() == tokens.len(),
                None => false,
            };
            if gpu_run {
                let kv = self.kv_caches.get_mut(id).expect("kv checked above");
                if let Some(store) = self.prefix_store.as_ref() {
                    if store.try_enqueue_blocks(
                        kv,
                        &tokens,
                        span_start,
                        specs.clone(),
                        salt.clone(),
                    ) {
                        return; // the snapshot thread completes the store
                    }
                    eprintln!(
                        "[engine] prefix-block store: sync fallback for {id} (span {span_start}..{})",
                        tokens.len()
                    );
                }
                // Synchronous fallback: sync the host mirror, then slice
                // the span in the pool's own dtype (raw f16/e4m3 bits --
                // identity roundtrip through the reseed cast).
                if let Err(e) = kv.sync_host_from_device(tokens.len()) {
                    eprintln!("[engine] prefix-block store skipped for {id}: sync failed: {e}");
                    return;
                }
                let n_layers = kv.n_layers();
                let kv_dim = kv.kv_dim();
                let dtype = kv.kv_dtype();
                let make = |sl: &[f32]| -> std::sync::Arc<tempura_engine::KvSnapshot> {
                    std::sync::Arc::new(match dtype {
                        tempura_engine::cutile_kv_cache::KvDtype::F32 => {
                            tempura_engine::KvSnapshot::from_f32(sl)
                        }
                        tempura_engine::cutile_kv_cache::KvDtype::F16 => {
                            tempura_engine::KvSnapshot::from_f32_as_f16(sl)
                        }
                        tempura_engine::cutile_kv_cache::KvDtype::E4M3 => {
                            tempura_engine::KvSnapshot::from_f32_as_e4m3(sl)
                        }
                    })
                };
                let span = tokens.len() - span_start;
                fn span_of<'a>(s: &'a [f32], from: usize, to: usize) -> &'a [f32] {
                    &s[from..to]
                }
                let k_span: Vec<std::sync::Arc<tempura_engine::KvSnapshot>> = (0..n_layers)
                    .map(|l| {
                        let (k, _) = kv.get_kv_host_slices(l, tokens.len());
                        make(span_of(
                            k,
                            span_start * kv_dim,
                            (span_start + span) * kv_dim,
                        ))
                    })
                    .collect();
                let v_span: Vec<std::sync::Arc<tempura_engine::KvSnapshot>> = (0..n_layers)
                    .map(|l| {
                        let (_, v) = kv.get_kv_host_slices(l, tokens.len());
                        make(span_of(
                            v,
                            span_start * kv_dim,
                            (span_start + span) * kv_dim,
                        ))
                    })
                    .collect();
                let kv_dims = vec![kv_dim; n_layers];
                if let Ok(mut table) = self.prefix_blocks.as_ref().unwrap().lock() {
                    table.store_span(&specs, span_start, &tokens, &kv_dims, &k_span, &v_span);
                }
                return;
            }
        }

        // CPU arm: the session's own (non-paged) cache holds the run.
        let Some(entry) = sessions.get_mut(id) else {
            return;
        };
        if entry.session.paged_cache.is_some() {
            return;
        }
        let cache = &entry.session.cache;
        if cache.seq_len != tokens.len() {
            return;
        }
        let n_layers = cache.num_layers();
        let kv_dims: Vec<usize> = (0..n_layers).map(|l| cache.kv_dim_for_layer(l)).collect();
        let span_of = |cow: std::borrow::Cow<'_, [f32]>, l: usize| -> Vec<f32> {
            cow[span_start * kv_dims[l]..].to_vec()
        };
        let k_span: Vec<std::sync::Arc<tempura_engine::KvSnapshot>> = (0..n_layers)
            .map(|l| {
                std::sync::Arc::new(tempura_engine::KvSnapshot::from_f32(&span_of(
                    cache.k_data(l, tokens.len()),
                    l,
                )))
            })
            .collect();
        let v_span: Vec<std::sync::Arc<tempura_engine::KvSnapshot>> = (0..n_layers)
            .map(|l| {
                std::sync::Arc::new(tempura_engine::KvSnapshot::from_f32(&span_of(
                    cache.v_data(l, tokens.len()),
                    l,
                )))
            })
            .collect();
        if let Ok(mut table) = self.prefix_blocks.as_ref().unwrap().lock() {
            table.store_span(&specs, span_start, &tokens, &kv_dims, &k_span, &v_span);
        }
    }

    /// One chunk of prefill for `id` on its pooled run (GPU mode).
    /// Returns true when the request finished.
    #[cfg(feature = "cutile")]
    fn prefill_step_gpu(
        &mut self,
        sessions: &mut HashMap<String, ActiveSession>,
        id: &str,
    ) -> bool {
        let (start, end, rewound) = {
            let entry = sessions.get(id).expect("prefill session");
            let mut start = entry.prefill_offset;
            let end = (start + PREFILL_CHUNK_SIZE).min(entry.prefill_tokens.len());
            // A 1-token final chunk would route the pooled run through
            // the wrapper-mode m=1 decode path (f32-only attention
            // twins -- panics on the f16 serving pool).  Pre-existing
            // landmine at prompt_len % 512 == 1, made REACHABLE by
            // prefix reuse (a repeated prompt caps the match at
            // prompt_len-1).  Re-forward the previous token instead:
            // roll the KV back one and run a 2-token chunk -- the
            // append overwrites the rolled-back position with the same
            // values (same token, same position, same prefix), so the
            // result is bit-identical.
            let rewound = end - start == 1 && start > 0;
            if rewound {
                start -= 1;
            }
            (start, end, rewound)
        };
        let chunk_len = end - start;
        if chunk_len == 0 {
            return false;
        }
        // Growth with eviction BEFORE the forward (the internal growth
        // inside forward then becomes a no-op -- its failure path panics).
        let seq_len = self.kv_caches.get(id).map(|kv| kv.seq_len()).unwrap_or(0);
        if !self.ensure_capacity_with_eviction(id, seq_len + chunk_len, &[id.to_string()]) {
            return false; // deferred to a later tick
        }
        if rewound {
            // Roll back one token so the re-forwarded chunk overwrites
            // its KV (the device row is stale-but-ignored; the scatter
            // write lands at the same offset).
            if let Some(kv) = self.kv_caches.get_mut(id) {
                kv.rollback(kv.seq_len() - 1);
            }
            if let Some(entry) = sessions.get_mut(id) {
                entry.session.position -= 1;
                // NOTE: session.cache.seq_len is NOT touched -- on the
                // GPU path it is decoupled bookkeeping (a reseeded
                // session's cache counter is 0; forward_with_kv advances
                // it per chunk but nothing reads it there).
            }
        }
        let (chunk, done_prefill) = {
            let entry = sessions.get_mut(id).expect("prefill session");
            let chunk = entry.prefill_tokens[start..end].to_vec();
            entry.prefill_offset = end;
            (chunk, entry.prefill_offset >= entry.prefill_tokens.len())
        };
        let kv = self.kv_caches.get_mut(id).expect("kv");
        let entry = sessions.get_mut(id).expect("prefill session");
        let logits = match self.model.forward_with_kv(&mut entry.session, &chunk, kv) {
            Some(logits) => logits,
            None => {
                // Not a pooled GPU model after all -- CPU fallback.
                let logits = self.model.forward(&mut entry.session, &chunk);
                entry.prefill_done = done_prefill;
                if done_prefill {
                    return entry.sample_and_emit(self.model.as_ref(), logits);
                }
                return false;
            }
        };
        entry.prefill_done = done_prefill;
        if done_prefill {
            if let Ok(mut sched) = self.scheduler.lock() {
                sched.mark_decoding(id);
            }
        }
        // LRU clock + footprint (a mid-prefill session is an eviction
        // candidate -- its prefix lives in the run).
        if let Ok(mut sched) = self.scheduler.lock() {
            let tokens = self.kv_caches.get(id).map(|kv| kv.seq_len()).unwrap_or(0);
            sched.touch(id, tokens);
        }
        let finished = if done_prefill {
            entry.sample_and_emit(self.model.as_ref(), logits)
        } else {
            false
        };
        // EAGLE head prefill for this chunk (consumes the chunk's taps
        // immediately -- the next forward overwrites them).  Runs after
        // the entry borrow ends (the hook takes sessions immutably).
        #[cfg(feature = "cutile")]
        {
            self.eagle_prefill_hook(sessions, id, start, chunk_len, done_prefill);
        }
        if done_prefill {
            // Multi-turn KV reuse: the prompt's KV is now complete (no
            // decode step has advanced the run yet) -- offer it to the
            // prefix cache.
            self.store_prompt_prefix(sessions, id);
        }
        finished
    }

    /// One batched decode step over the decode-ready resident sessions
    /// (GPU mode).  Returns the ids that finished.
    #[cfg(feature = "cutile")]
    fn decode_step_gpu(&mut self, sessions: &mut HashMap<String, ActiveSession>) -> Vec<String> {
        // Decode-ready: prefill finished, KV resident (not swapped).
        let ready: Vec<String> = match self.scheduler.lock() {
            Ok(sched) => sched
                .active_sequences()
                .iter()
                .filter(|s| s.state == SequenceState::Decode)
                .filter(|s| {
                    sessions
                        .get(&s.request_id)
                        .map(|e| e.prefill_done)
                        .unwrap_or(false)
                })
                .map(|s| s.request_id.clone())
                .collect(),
            Err(_) => Vec::new(),
        };
        if ready.is_empty() {
            return vec![];
        }
        let max_batch = {
            let Ok(sched) = self.scheduler.lock() else {
                return vec![];
            };
            sched.max_batch_size()
        };
        let batch: Vec<String> = ready.into_iter().take(max_batch).collect();

        // Pre-grow every run (eviction on exhaustion; the whole batch is
        // protected first -- swapping out a mid-batch member orphans its
        // baked CUDA-graph pointers).
        let mut stepped: Vec<String> = Vec::with_capacity(batch.len());
        for id in &batch {
            let seq_len = self.kv_caches.get(id).map(|kv| kv.seq_len()).unwrap_or(0);
            if self.ensure_capacity_with_eviction(id, seq_len + 1, &batch) {
                stepped.push(id.clone());
            } else {
                // All active sequences sit in this batch: no unprotected
                // victim exists.  Retry allowing batch-member victims --
                // safe because replay-time pointer validation re-captures
                // graphs after a swap, and the ragged no-graph path bakes
                // nothing.  Without this a full pool deadlocks the whole
                // batch (found by the p24 streaming A/B: run B admitted
                // 4/6 sessions and stalled with zero swaps).
                if self.ensure_capacity_with_eviction(id, seq_len + 1, &[id.clone()]) {
                    stepped.push(id.clone());
                } else {
                    break; // keep batch order stable; defer the rest
                }
            }
        }
        // A retry may have swapped out a batch member -- drop it from
        // this tick's batch (it resumes via swap-in).
        if !stepped.is_empty() {
            let swapped: Vec<String> = match self.scheduler.lock() {
                Ok(s) => s
                    .active_sequences()
                    .iter()
                    .filter(|seq| seq.state == SequenceState::Swapped)
                    .map(|seq| seq.request_id.clone())
                    .collect(),
                Err(_) => Vec::new(),
            };
            stepped.retain(|id| !swapped.contains(id));
        }
        // -- Qwen4 (qwen4exp) v1: per-session GPU decode -------------------
        // The stage-1 GPU forward keeps the QSA k-pools + GDN state in
        // the SESSION (forward_qwen4_on_gpu ignores the pooled KV run),
        // so the batched kv-slice API cannot carry it -- hybrid_batch_step
        // guards qwen4 off and forward_batch_decode asserts on hybrid
        // configs.  Step each decode-ready session through
        // forward_with_kv, the SAME route prefill takes.  Pure-greedy
        // sessions take the on-device greedy-argmax route
        // (forward_with_kv_greedy -- no logits download); sampled ones
        // keep host sampling.  TEMPURA_NO_Q4_GPU=1 bisects to the CPU
        // forward inside forward_with_kv; TEMPURA_NO_Q4_GREEDY_GPU=1
        // bisects greedy sessions back to the logits path.
        if self.model.config().qwen4.is_some() {
            let mut completed = Vec::new();
            for id in stepped {
                let last = {
                    let entry = sessions.get(&id).expect("decode session");
                    *entry.generated.last().expect("decode has a last token")
                };
                let kv = self.kv_caches.get_mut(&id).expect("qwen4 decode kv run");
                let entry = sessions.get_mut(&id).expect("decode session");
                // Pure-greedy sessions (temperature 0, no penalties):
                // the token comes from the GPU greedy-argmax kernel (4
                // bytes downloaded, no logits row, no host sampler --
                // the same route the standard family's decode graph
                // uses). Sampled sessions keep the full logits +
                // sample_and_emit.
                let t_smp = std::time::Instant::now();
                let greedy_tok = if entry.params.is_greedy() {
                    self.model
                        .forward_with_kv_greedy(&mut entry.session, &[last], kv)
                } else {
                    None
                };
                let done = match greedy_tok {
                    Some(tok) => {
                        if std::env::var("TEMPURA_ENGINE_DEBUG_TICKS").is_ok() {
                            let us = std::time::SystemTime::now()
                                .duration_since(std::time::UNIX_EPOCH)
                                .unwrap()
                                .as_micros();
                            eprintln!(
                                "[tick-timing] qwen4 m=1 forward+argmax={:?} emit_at={us}",
                                t_smp.elapsed()
                            );
                        }
                        entry.emit_token(tok)
                    }
                    None => {
                        let logits =
                            match self.model.forward_with_kv(&mut entry.session, &[last], kv) {
                                Some(l) => l,
                                None => self.model.forward(&mut entry.session, &[last]),
                            };
                        if std::env::var("TEMPURA_ENGINE_DEBUG_TICKS").is_ok() {
                            eprintln!("[tick-timing] qwen4 m=1 forward={:?}", t_smp.elapsed());
                        }
                        let t_emit = std::time::Instant::now();
                        let d = entry.sample_and_emit(self.model.as_ref(), logits);
                        if std::env::var("TEMPURA_ENGINE_DEBUG_TICKS").is_ok() {
                            eprintln!("[tick-timing] qwen4 m=1 sample+emit={:?}", t_emit.elapsed());
                        }
                        d
                    }
                };
                if done {
                    completed.push(id);
                }
            }
            if let Ok(mut sched) = self.scheduler.lock() {
                for id in &completed {
                    sched.touch(id, 0);
                }
            }
            return completed;
        }

        // -- Speculative split (greedy) -----------------------------------
        // Decode-ready PURE-GREEDY sessions speculate when a draft model
        // is loaded: ALL of them run one BATCHED spec cycle (K batched
        // draft steps across sessions, then ONE multi-session verify --
        // see spec_batch_step_gpu).  Everything else -- sampled sessions
        // included, speculation is greedy-only -- takes the plain batch
        // step below.
        let (spec_ids, stepped): (Vec<String>, Vec<String>) = if self.draft_model.is_some() {
            stepped.into_iter().partition(|id| {
                sessions
                    .get(id)
                    .map(|e| e.params.is_greedy())
                    .unwrap_or(false)
            })
        } else {
            (Vec::new(), stepped)
        };

        let mut completed = Vec::new();
        // -- EAGLE-3 solo cycle split ---------------------------------------
        // The structural accounting (docs/status 2026-11-23): a verify row
        // costs ~a plain decode row and does not amortize at serving batch
        // sizes, so speculation cannot win there.  The SOLO case is
        // different (the m=1 graph reads the full weights once per token)
        // -- EAGLE's nearly-free drafting plus one k-row verify reading
        // the weights ONCE is a genuine win there.  Solo only: exactly
        // one greedy decode-ready session with a live head state runs the
        // EAGLE cycle; multi-client batches keep plain decode (with head
        // resync maintenance so a session re-enters speculation when it
        // becomes solo again).
        #[cfg(feature = "cutile")]
        let mut eagle_id: Option<String> = None;
        #[cfg(feature = "cutile")]
        {
            if self.draft_model.is_none()
                && self.model.eagle_active()
                && std::env::var("TEMPURA_NO_EAGLE").as_deref() != Ok("1")
            {
                let greedy_solo = stepped
                    .iter()
                    .filter(|id| {
                        sessions
                            .get(*id)
                            .map(|e| e.params.is_greedy())
                            .unwrap_or(false)
                    })
                    .count();
                if greedy_solo == 1 {
                    let id = stepped
                        .iter()
                        .find(|id| {
                            sessions
                                .get(*id)
                                .map(|e| e.params.is_greedy())
                                .unwrap_or(false)
                        })
                        .unwrap()
                        .clone();
                    if self
                        .eagle_states
                        .get(&id)
                        .map(|e| e.prefilled && !e.failed)
                        .unwrap_or(false)
                    {
                        eagle_id = Some(id);
                    }
                }
            }
        }
        #[cfg(feature = "cutile")]
        let stepped: Vec<String> = match &eagle_id {
            Some(id) => stepped.into_iter().filter(|s| s != id).collect(),
            None => stepped,
        };
        if !stepped.is_empty() {
            completed.extend(self.plain_batch_step_gpu(sessions, stepped));
        }
        if !spec_ids.is_empty() {
            completed.extend(self.spec_batch_step_gpu(sessions, spec_ids));
        }
        #[cfg(feature = "cutile")]
        if let Some(id) = eagle_id {
            // Some(done) = the cycle RAN (done = the request finished);
            // None = it could not run (capacity/state) -- only then is a
            // plain step the fallback.  The OLD shape treated "ran but the
            // request continues" as failure and took a plain m=1 step after
            // EVERY successful cycle -- a full extra forward (plus its
            // logits download) per cycle, with ~40% of tokens emitted by
            // plain steps instead of verified spec rows (found by nsys:
            // one m=1 no-graph forward per verify cycle, 2026-11-27).
            match self.eagle_step_gpu(sessions, &id) {
                Some(true) => completed.push(id),
                Some(false) => {}
                None => {
                    if self.plain_step_gpu(sessions, &id) {
                        completed.push(id);
                    }
                }
            }
        }
        completed
    }

    /// The plain (non-speculative) batched decode step over `stepped`
    /// (extracted unchanged from decode_step_gpu when the speculative
    /// split was added).  Returns the ids that finished.
    #[cfg(feature = "cutile")]
    fn plain_batch_step_gpu(
        &mut self,
        sessions: &mut HashMap<String, ActiveSession>,
        stepped: Vec<String>,
    ) -> Vec<String> {
        let dbg_timing = std::env::var("TEMPURA_ENGINE_DEBUG_TICKS").is_ok();
        let t_prep = std::time::Instant::now();

        let mut toks = Vec::with_capacity(stepped.len());
        let mut pos = Vec::with_capacity(stepped.len());
        for id in &stepped {
            let entry = sessions.get(id).expect("decode session");
            toks.push(*entry.generated.last().expect("decode has a last token"));
            pos.push(entry.session.position as u32);
        }
        // Move the stepped runs into a contiguous slice (HashMap values
        // cannot be borrowed &mut several at once); re-inserted below.
        let mut kvs: Vec<tempura_engine::cutile_kv_cache::CutileKvCache> = stepped
            .iter()
            .map(|id| self.kv_caches.remove(id).expect("kv"))
            .collect();
        if dbg_timing {
            eprintln!(
                "[tick-timing] m={} prep={:?}",
                stepped.len(),
                t_prep.elapsed()
            );
        }
        let t_fwd = std::time::Instant::now();
        // Pure-greedy sessions (temperature 0, no penalties -- the A/B and
        // smoke workloads) get their token from the GPU greedy-argmax
        // kernel: 4 bytes downloaded instead of a 513KB logits row, and no
        // CPU softmax/top-k over 128k floats x m (was ~11 ms/step at m=6).
        // The engine path never needs logprobs, so greedy rows never
        // materialize logits on the host.
        let greedy: Vec<bool> = stepped
            .iter()
            .map(|id| sessions.get(id).expect("decode session").params.is_greedy())
            .collect();
        let all_outputs = match self
            .model
            .forward_batch_with_kvs_greedy(&toks, &pos, &mut kvs, &greedy)
        {
            Some(l) => l,
            None => {
                // kvs was built in stepped order; zip (not remove(i) --
                // removals shift the remaining elements) restores each run
                // to its own session.
                for (id, kv) in stepped.iter().zip(kvs) {
                    self.kv_caches.insert(id.clone(), kv);
                }
                return vec![];
            }
        };
        if dbg_timing {
            eprintln!("[tick-timing] forward={:?}", t_fwd.elapsed());
        }
        // EAGLE head maintenance: every eagle session in this plain batch
        // resyncs its head row from its tap row (the head must track every
        // target position to stay speculation-eligible when it next
        // becomes solo).  Tap rows are valid for exactly this batch's m.
        #[cfg(feature = "cutile")]
        {
            let tap_rows = self.model.eagle_tap_rows();
            for (i, id) in stepped.iter().enumerate() {
                let Some(es) = self.eagle_states.get_mut(id) else {
                    continue;
                };
                if es.failed || !es.prefilled {
                    continue;
                }
                if tap_rows <= i
                    || !self.model.eagle_resync_plain(
                        &mut es.kv,
                        &es.anchor,
                        toks[i],
                        i,
                        pos[i] as usize,
                    )
                {
                    es.failed = true;
                }
            }
        }
        let t_sample = std::time::Instant::now();

        let mut completed = Vec::new();
        // remove(i) inside this loop would shift kvs after every removal
        // (found by the streaming A/B: removal index 1 < len 1 panicked the
        // engine thread on the first 2-sequence batch).
        for (i, (id, kv)) in stepped.iter().zip(kvs).enumerate() {
            let fresh = self.kv_caches.insert(id.clone(), kv).is_none();
            debug_assert!(fresh, "kv re-inserted over an existing entry");
            let entry = sessions.get_mut(id).expect("decode session");
            // forward_batch_decode is stateful: it advanced the KV run.
            // Mirror the wrapper's single-seq bookkeeping.
            entry.session.cache.advance(1);
            entry.session.position += 1;
            if std::env::var("TEMPURA_ENGINE_DEBUG_TICKS").is_ok() {
                // Per-step output fingerprint: diffing run A vs run B logs
                // pinpoints the first divergent decode step (p24 A/B hunt).
                // Greedy rows have no host logits -- fingerprint the token.
                match &all_outputs[i] {
                    tempura_engine::BatchDecodeOutput::Logits(logits) => {
                        let cs: u64 = logits
                            .iter()
                            .fold(0u64, |a, v| a.wrapping_add(v.to_bits() as u64));
                        eprintln!(
                            "[logits-cs] {} step={} cs={cs:016x}",
                            &id[id.len().saturating_sub(6)..],
                            entry.generated.len()
                        );
                    }
                    tempura_engine::BatchDecodeOutput::Token(t) => {
                        eprintln!(
                            "[logits-cs] {} step={} tok={t}",
                            &id[id.len().saturating_sub(6)..],
                            entry.generated.len()
                        );
                    }
                }
            }
            let done = match &all_outputs[i] {
                tempura_engine::BatchDecodeOutput::Token(token) => entry.emit_token(*token),
                tempura_engine::BatchDecodeOutput::Logits(logits) => {
                    entry.sample_and_emit(self.model.as_ref(), logits.clone())
                }
            };
            if done {
                completed.push(id.clone());
            }
        }

        // LRU clock + footprint for the eviction policy.
        if dbg_timing {
            eprintln!("[tick-timing] sample+emit={:?}", t_sample.elapsed());
        }
        {
            let Ok(mut sched) = self.scheduler.lock() else {
                return completed;
            };
            for id in &stepped {
                let tokens = self.kv_caches.get(id).map(|kv| kv.seq_len()).unwrap_or(0);
                sched.touch(id, tokens);
            }
        }
        completed
    }

    /// Lazy draft-state materialization + prompt prefill for `id`.
    /// Returns true when the draft run is prefilled and in sync with the
    /// target's prompt.  On failure the draft state is dropped and the
    /// session stops speculating (plain decode).
    #[cfg(feature = "cutile")]
    fn ensure_draft_state(
        &mut self,
        draft_model: &Arc<dyn InferenceModel>,
        sessions: &HashMap<String, ActiveSession>,
        id: &str,
    ) -> bool {
        if !self.draft_caches.contains_key(id) {
            self.ensure_draft_kv_pool();
            let dc = self
                .draft_kv_pool
                .clone()
                .and_then(|pool| draft_model.new_session_kv_cache(&pool, 256))
                .map(|kv| DraftCache {
                    session: InferenceSession::new(draft_model.config(), TraceLevel::Off, 0),
                    kv: Some(kv),
                    prefilled: false,
                });
            let Some(dc) = dc else {
                return false;
            };
            self.draft_caches.insert(id.to_string(), dc);
        }
        let dc = self.draft_caches.get_mut(id).expect("draft cache");
        if dc.prefilled {
            return true;
        }
        let entry = sessions.get(id).expect("spec decode session");
        let prompt_len = entry.prefill_tokens.len();
        let mut done = true;
        {
            let kv = dc.kv.as_mut().expect("draft kv");
            for chunk in entry.prefill_tokens.chunks(PREFILL_CHUNK_SIZE) {
                if draft_model
                    .forward_with_kv(&mut dc.session, chunk, kv)
                    .is_none()
                {
                    done = false;
                    break;
                }
            }
        }
        if !done || dc.kv.as_ref().unwrap().seq_len() != prompt_len {
            // Draft prefill failed -- stop speculating on this session
            // entirely (fall back to plain decode).
            self.draft_caches.remove(id);
            return false;
        }
        dc.prefilled = true;
        true
    }

    /// One BATCHED speculative decode cycle across all spec-eligible
    /// sessions (v2 -- v1's per-session cycle serialized in the engine
    /// loop, 0.27x at 6 clients):
    ///
    ///   1. (lazy, per session) prefill the draft with the session's
    ///      prompt;
    ///   2. the draft proposes K tokens for EVERY session in K batched
    ///      forwards (m = live sessions, one launch chain per step
    ///      instead of K per session);
    ///   3. the target VERIFIES all sessions in ONE batch-decode-shaped
    ///      forward: session i contributes j_i = K rows over its own run
    ///      (row r writes K/V at offset base_i + r, attends exactly
    ///      base_i + r + 1 tokens -- causal), through the same per-row
    ///      machinery the plain batch path dispatches;
    ///   4. per session: accept the longest prefix where d_i == row_i's
    ///      argmax, emit the target's argmax at the first mismatch, roll
    ///      BOTH KV runs back to base + emitted.
    ///
    /// By construction the emitted token sequence per session is
    /// IDENTICAL to plain greedy decode (the equivalence gate,
    /// scripts/spec-equivalence.sh); the draft's numerics only influence
    /// acceptance length.  Returns the ids that finished.  Sessions that
    /// cannot grow their target run are deferred to a later tick (v1
    /// semantics); sessions whose draft chain broke early (< 2
    /// proposals) fall back to one plain m=1 step.
    #[cfg(feature = "cutile")]
    fn spec_batch_step_gpu(
        &mut self,
        sessions: &mut HashMap<String, ActiveSession>,
        spec_ids: Vec<String>,
    ) -> Vec<String> {
        let Some(draft_model) = self.draft_model.clone() else {
            return Vec::new();
        };
        let mut completed = Vec::new();

        // (0) Still-resident, greedy, decode-ready filter.  A plain-batch
        // eviction (or this tick's earlier steps) may have swapped a
        // session out after the decode-ready list was built --
        // speculating on a swapped run would read freed pages.
        let mut act: Vec<String> = Vec::with_capacity(spec_ids.len());
        {
            let Ok(sched) = self.scheduler.lock() else {
                return completed;
            };
            let decode_ids: std::collections::HashSet<&str> = sched
                .active_sequences()
                .iter()
                .filter(|s| s.state == SequenceState::Decode)
                .map(|s| s.request_id.as_str())
                .collect();
            for id in spec_ids {
                if decode_ids.contains(id.as_str())
                    && sessions
                        .get(&id)
                        .map(|e| e.params.is_greedy())
                        .unwrap_or(false)
                    && self.kv_caches.contains_key(&id)
                {
                    act.push(id);
                }
            }
        }
        if act.is_empty() {
            return completed;
        }

        // (1) Lazy draft-state materialization + prompt prefill.
        let mut ready: Vec<String> = Vec::with_capacity(act.len());
        for id in act {
            if self.ensure_draft_state(&draft_model, sessions, &id) {
                ready.push(id);
            } else if self.plain_step_gpu(sessions, &id) {
                completed.push(id);
            }
        }
        if ready.is_empty() {
            return completed;
        }

        let k = self.spec_k();
        let n = ready.len();
        let dbg_timing = std::env::var("TEMPURA_ENGINE_DEBUG_TICKS").is_ok();
        let t_prep = std::time::Instant::now();

        // (2) Resync every draft run to its target's base: a previous
        // tick's fallback (plain step after a failed verify/draft) leaves
        // the draft ahead of the target -- roll it back so it re-feeds
        // from the actually-emitted token (stale K/V rows are
        // overwritten).  Then collect the feeds (each session's last
        // emitted token) and bases.
        let mut feeds = vec![0u32; n];
        for (i, id) in ready.iter().enumerate() {
            let entry = sessions.get(id).expect("spec decode session");
            feeds[i] = *entry.generated.last().expect("decode has a last token");
            let base = self.kv_caches.get(id).map(|kv| kv.seq_len()).unwrap_or(0);
            debug_assert_eq!(base, sessions.get(id).unwrap().session.position);
            let dc = self.draft_caches.get_mut(id).expect("draft cache");
            let dkv = dc.kv.as_mut().expect("draft kv");
            if dkv.seq_len() > base {
                dkv.rollback(base);
            }
            debug_assert_eq!(dkv.seq_len(), base);
        }

        // (3) K BATCHED draft steps.  Live draft runs are held contiguous
        // in `dkvs[..m]` (owner[s] maps slot -> session); a session that
        // stops drafting (pool tight, non-token row) is swap-removed to
        // the tail and keeps whatever proposals it already collected.
        let mut dkvs: Vec<tempura_engine::cutile_kv_cache::CutileKvCache> = Vec::with_capacity(n);
        for id in &ready {
            dkvs.push(
                self.draft_caches
                    .get_mut(id)
                    .expect("draft cache")
                    .kv
                    .take()
                    .expect("draft kv"),
            );
        }
        let mut owner: Vec<usize> = (0..n).collect();
        let mut drafting: Vec<bool> = vec![true; n];
        let mut drafts: Vec<Vec<u32>> = vec![Vec::with_capacity(k); n];
        let t_draft = std::time::Instant::now();
        let mut m = n;
        'draft: for _step in 0..k {
            let mut s = 0;
            while s < m {
                let next = dkvs[s].seq_len() + 1;
                if dkvs[s].try_ensure_capacity(next).is_err() {
                    // draft pool tight: this session keeps fewer proposals
                    let sess = owner[s];
                    drafting[sess] = false;
                    m -= 1;
                    dkvs.swap(s, m);
                    owner.swap(s, m);
                } else {
                    s += 1;
                }
            }
            if m == 0 {
                break;
            }
            let toks: Vec<u32> = (0..m).map(|s| feeds[owner[s]]).collect();
            let pos: Vec<u32> = dkvs[..m].iter().map(|kv| kv.seq_len() as u32).collect();
            let greedy = vec![true; m];
            let out =
                draft_model.forward_batch_with_kvs_greedy(&toks, &pos, &mut dkvs[..m], &greedy);
            match out {
                Some(rows) => {
                    for (s, row) in rows.into_iter().enumerate() {
                        let sess = owner[s];
                        match row {
                            tempura_engine::BatchDecodeOutput::Token(t) => {
                                drafts[sess].push(t);
                                feeds[sess] = t;
                            }
                            // unreachable with greedy rows; stop drafting
                            // for this session (keeps its proposals)
                            tempura_engine::BatchDecodeOutput::Logits(_) => {
                                drafting[sess] = false;
                            }
                        }
                    }
                    let mut s = 0;
                    while s < m {
                        if !drafting[owner[s]] {
                            m -= 1;
                            dkvs.swap(s, m);
                            owner.swap(s, m);
                        } else {
                            s += 1;
                        }
                    }
                    if m == 0 {
                        break 'draft;
                    }
                }
                // Nothing advanced on None -- every session keeps its
                // (possibly empty) proposal set; short ones fall back
                // to a plain step below.
                None => break 'draft,
            }
        }
        let draft_us = t_draft.elapsed().as_micros() as u64;
        if dbg_timing {
            eprintln!(
                "[spec-timing] m={m}/{n} prep={:?} draft={:?}",
                t_prep.elapsed(),
                t_draft.elapsed()
            );
        }
        // Restore every draft run to its DraftCache (slots m..n hold the
        // retired ones).
        for (s, kv) in dkvs.into_iter().enumerate() {
            let id = &ready[owner[s]];
            self.draft_caches.get_mut(id).expect("draft cache").kv = Some(kv);
        }

        // (4) Partition: sessions with >= 2 proposals verify; the rest
        // take one plain m=1 step (deferred to after the verify so the
        // verify set cannot be evicted by a fallback's growth).
        let mut verify: Vec<(String, Vec<u32>)> = Vec::with_capacity(n);
        let mut fallback: Vec<String> = Vec::new();
        for (i, id) in ready.iter().enumerate() {
            if drafts[i].len() >= 2 {
                verify.push((id.clone(), std::mem::take(&mut drafts[i])));
            } else {
                fallback.push(id.clone());
            }
        }

        // (5) The batched verify.  Pre-grow every target run for its
        // whole block first (eviction-aware, the whole verify set
        // protected); growth failures defer to a later tick.
        let protect: Vec<String> = verify.iter().map(|(id, _)| id.clone()).collect();
        let t_pregrow = std::time::Instant::now();
        let mut grown: Vec<(String, Vec<u32>)> = Vec::with_capacity(verify.len());
        for (id, dr) in verify {
            let base = self.kv_caches.get(&id).map(|kv| kv.seq_len()).unwrap_or(0);
            if self.ensure_capacity_with_eviction(&id, base + dr.len(), &protect) {
                grown.push((id, dr));
            }
        }
        // A retry may have swapped a verify member out -- drop it from
        // this cycle (it resumes via swap-in; its draft run resyncs next
        // tick).
        if !grown.is_empty() {
            let swapped: Vec<String> = match self.scheduler.lock() {
                Ok(s) => s
                    .active_sequences()
                    .iter()
                    .filter(|seq| seq.state == SequenceState::Swapped)
                    .map(|seq| seq.request_id.clone())
                    .collect(),
                Err(_) => Vec::new(),
            };
            grown.retain(|(id, _)| !swapped.contains(id));
        }

        let mut verify_us = 0u64;
        if !grown.is_empty() {
            let t_verify = std::time::Instant::now();
            let ids: Vec<String> = grown.iter().map(|(id, _)| id.clone()).collect();
            let token_lists: Vec<Vec<u32>> = grown
                .iter()
                .map(|(id, dr)| {
                    let entry = sessions.get(id).expect("spec decode session");
                    let last = *entry.generated.last().expect("decode has a last token");
                    let j = dr.len();
                    let mut v = Vec::with_capacity(j);
                    v.push(last);
                    v.extend_from_slice(&dr[..j - 1]);
                    v
                })
                .collect();
            let mut kvs: Vec<tempura_engine::cutile_kv_cache::CutileKvCache> = grown
                .iter()
                .map(|(id, _)| self.kv_caches.remove(id).expect("target kv"))
                .collect();
            let argmaxes = self
                .model
                .forward_spec_verify_greedy_multi(&token_lists, &mut kvs);
            match argmaxes {
                Some(per_session) => {
                    debug_assert_eq!(per_session.len(), kvs.len());
                    for (((id, dr), kv), argmaxes) in
                        grown.into_iter().zip(kvs).zip(per_session.into_iter())
                    {
                        // accept the longest matching prefix; emit the
                        // target's argmax at the first mismatch
                        let j = dr.len();
                        let base = kv.seq_len() - j; // the verify advanced by j
                        let mut a = 0;
                        while a < j && argmaxes[a] == dr[a] {
                            a += 1;
                        }
                        let emitted: Vec<u32> = if a == j {
                            dr.clone()
                        } else {
                            let mut v = dr[..a].to_vec();
                            v.push(argmaxes[a]);
                            v
                        };
                        let n_em = emitted.len();
                        let mut kv = kv;
                        kv.rollback(base + n_em);
                        self.kv_caches.insert(id.clone(), kv);
                        if let Some(dc) = self.draft_caches.get_mut(&id) {
                            if let Some(dkv) = dc.kv.as_mut() {
                                dkv.rollback(base + n_em);
                            }
                        }
                        let entry = sessions.get_mut(&id).expect("spec decode session");
                        entry.session.cache.advance(n_em);
                        entry.session.position += n_em;
                        self.spec_stats.note(n_em, k);
                        let mut done = false;
                        for tok in emitted {
                            if entry.emit_token(tok) {
                                done = true;
                                break;
                            }
                        }
                        if done {
                            completed.push(id.clone());
                        }
                        if let Ok(mut sched) = self.scheduler.lock() {
                            let tokens =
                                self.kv_caches.get(&id).map(|kv| kv.seq_len()).unwrap_or(0);
                            sched.touch(&id, tokens);
                        }
                    }
                }
                None => {
                    // Unsupported shape -- plain steps for everyone.
                    for (id, kv) in ids.into_iter().zip(kvs) {
                        self.kv_caches.insert(id.clone(), kv);
                        fallback.push(id);
                    }
                }
            }
            verify_us = t_verify.elapsed().as_micros() as u64;
            if dbg_timing {
                eprintln!(
                    "[spec-timing] rows={} pregrow={:?} verify={:?}",
                    token_lists.iter().map(|t| t.len()).sum::<usize>(),
                    t_pregrow.elapsed(),
                    t_verify.elapsed()
                );
            }
        }
        self.spec_stats.add_timing(draft_us, verify_us);

        for id in &fallback {
            if self.plain_step_gpu(sessions, id) {
                completed.push(id.clone());
            }
        }
        completed
    }

    /// Plain single-session m=1 decode step (the speculation fallback:
    /// identical to what the plain batch would do for this session alone).
    #[cfg(feature = "cutile")]
    fn plain_step_gpu(&mut self, sessions: &mut HashMap<String, ActiveSession>, id: &str) -> bool {
        let base = self.kv_caches.get(id).map(|kv| kv.seq_len()).unwrap_or(0);
        if !self.ensure_capacity_with_eviction(id, base + 1, &[id.to_string()]) {
            return false;
        }
        let last = {
            let entry = sessions.get(id).expect("decode session");
            *entry.generated.last().expect("decode has a last token")
        };
        let kv = self.kv_caches.get_mut(id).expect("target kv");
        let out = self.model.forward_batch_with_kvs_greedy(
            &[last],
            &[base as u32],
            std::slice::from_mut(kv),
            &[true],
        );
        let Some(rows) = out else {
            return false;
        };
        let entry = sessions.get_mut(id).expect("decode session");
        entry.session.cache.advance(1);
        entry.session.position += 1;
        // EAGLE head maintenance for the fallback step (m=1: tap row 0).
        #[cfg(feature = "cutile")]
        {
            let tap_rows = self.model.eagle_tap_rows();
            if let Some(es) = self.eagle_states.get_mut(id) {
                if !es.failed && es.prefilled {
                    if tap_rows < 1
                        || !self
                            .model
                            .eagle_resync_plain(&mut es.kv, &es.anchor, last, 0, base)
                    {
                        es.failed = true;
                    }
                }
            }
        }
        match rows.into_iter().next() {
            Some(tempura_engine::BatchDecodeOutput::Token(t)) => entry.emit_token(t),
            Some(tempura_engine::BatchDecodeOutput::Logits(logits)) => {
                entry.sample_and_emit(self.model.as_ref(), logits)
            }
            None => false,
        }
    }

    // -- EAGLE-3 solo speculative cycle -----------------------------------

    /// Lazily materialize the head's shared KV pool + a session's head
    /// state.  False = the session cannot speculate (head state missing
    /// or latched-failed).
    #[cfg(feature = "cutile")]
    fn ensure_eagle_state(&mut self, id: &str, initial_tokens: usize) -> bool {
        if let Some(es) = self.eagle_states.get(id) {
            return !es.failed;
        }
        if !self.eagle_kv_pool_tried {
            self.eagle_kv_pool_tried = true;
            self.eagle_kv_pool = self.model.eagle_new_kv_pool();
            if self.eagle_kv_pool.is_none() {
                eprintln!("[eagle] head KV pool unavailable; speculation disabled");
            }
        }
        let Some(pool) = self.eagle_kv_pool.clone() else {
            return false;
        };
        let Some((kv, anchor)) = self.model.eagle_new_session(&pool, initial_tokens) else {
            return false;
        };
        self.eagle_states.insert(
            id.to_string(),
            EagleSessionState {
                kv,
                anchor,
                prefilled: false,
                failed: false,
            },
        );
        true
    }

    /// Head prefill for one target-prefill chunk: consumes the chunk's
    /// taps right after the target forward wrote them.  The final chunk
    /// processes one row fewer (row L-1 becomes the first draft step,
    /// conditioned on the carry).
    #[cfg(feature = "cutile")]
    fn eagle_prefill_hook(
        &mut self,
        sessions: &HashMap<String, ActiveSession>,
        id: &str,
        chunk_start: usize,
        chunk_len: usize,
        done: bool,
    ) {
        if !self.model.eagle_active() || std::env::var("TEMPURA_NO_EAGLE").as_deref() == Ok("1") {
            return;
        }
        let prompt: Vec<u32> = {
            let entry = sessions.get(id).expect("prefill session");
            entry.prefill_tokens.clone()
        };
        if !self.ensure_eagle_state(id, prompt.len() + 16) {
            return;
        }
        // Head rows for this chunk: rows chunk_start..chunk_start+chunk_len,
        // row p input (prompt[p], h_p) -- NO token shift under the V2
        // alignment (the head's row p predicts token_{p+1}).
        let prompt_tokens: Vec<u32> = prompt[chunk_start..chunk_start + chunk_len].to_vec();
        let es = self.eagle_states.get_mut(id).expect("eagle state");
        if !self.model.eagle_prefill_chunk(
            &mut es.kv,
            &es.anchor,
            &prompt_tokens,
            chunk_start,
            chunk_len,
        ) {
            // Taps stale (CPU-fallback prefill, oversized chunk) -- the
            // head cannot be prefilled; this session never speculates.
            es.failed = true;
            return;
        }
        if done {
            es.prefilled = true;
        }
    }

    /// One EAGLE-3 speculative decode cycle for the SOLO session `id`:
    /// K head draft steps, ONE k-row target verify over the session's run
    /// (the v1 `forward_spec_verify_greedy` machinery), longest-prefix
    /// acceptance, head resync + carry refresh.  By construction the
    /// emitted sequence is IDENTICAL to plain greedy decode (the
    /// spec-equivalence gate); the head's numerics only influence the
    /// acceptance length.  Returns Some(done) when the cycle RAN (done =
    /// the request finished); None when it could not run (caller falls
    /// back to a plain step).
    #[cfg(feature = "cutile")]
    fn eagle_step_gpu(
        &mut self,
        sessions: &mut HashMap<String, ActiveSession>,
        id: &str,
    ) -> Option<bool> {
        let Some(base) = self.kv_caches.get(id).map(|kv| kv.seq_len()) else {
            return None;
        };
        if base == 0 {
            return None;
        }
        // Head-state invariant: head rows 0..base-1 (row p = (token_p,
        // h_p)); the anchor holds row base-1's output hidden.
        {
            let Some(es) = self.eagle_states.get(id) else {
                return None;
            };
            if es.failed || !es.prefilled || es.kv.seq_len() != base {
                if !es.failed && es.kv.seq_len() != base {
                    // Stale (swap/re-admission lost the run alignment) --
                    // latch failed; plain decode for the rest.
                    self.eagle_states.get_mut(id).unwrap().failed = true;
                }
                return None;
            }
        }
        let last = {
            let entry = sessions.get(id).expect("eagle session");
            *entry.generated.last().expect("decode has a last token")
        };
        let k = self.spec_k();
        // Pre-grow the target run for the whole verify block (eviction
        // protects this session) and the head run for K draft rows.
        if !self.ensure_capacity_with_eviction(id, base + k, &[id.to_string()]) {
            return None;
        }
        {
            let es = self.eagle_states.get_mut(id).expect("eagle state");
            if es.kv.try_ensure_capacity(base + k).is_err() {
                return None;
            }
        }
        let t_draft = std::time::Instant::now();
        let proposals = {
            let es = self.eagle_states.get_mut(id).expect("eagle state");
            match self
                .model
                .eagle_draft_cycle(&mut es.kv, &es.anchor, last, base, k)
            {
                Some(p) => p,
                None => {
                    es.failed = true;
                    return None;
                }
            }
        };
        let draft_us = t_draft.elapsed().as_micros() as u64;
        if proposals.len() < 2 {
            // Not enough proposals to be worth a verify -- plain step.
            return None;
        }
        let j = proposals.len();
        let mut token_list = Vec::with_capacity(j);
        token_list.push(last);
        token_list.extend_from_slice(&proposals[..j - 1]);
        let mut kv = self.kv_caches.remove(id).expect("target kv");
        let t_verify = std::time::Instant::now();
        let argmaxes = self.model.forward_spec_verify_greedy(&token_list, &mut kv);
        let argmaxes = match argmaxes {
            Some(a) => a,
            None => {
                self.kv_caches.insert(id.to_string(), kv);
                return None;
            }
        };
        let verify_us = t_verify.elapsed().as_micros() as u64;
        self.spec_stats.add_timing(draft_us, verify_us);

        // Accept the longest prefix; emit the target's argmax at the
        // first mismatch (no bonus token on full acceptance -- K proposals
        // from K draft feeds, both KV runs roll back to base + emitted,
        // uniform).
        let mut a = 0;
        while a < j && argmaxes[a] == proposals[a] {
            a += 1;
        }
        let emitted: Vec<u32> = if a == j {
            proposals.clone()
        } else {
            let mut v = proposals[..a].to_vec();
            v.push(argmaxes[a]);
            v
        };
        let n_em = emitted.len();
        kv.rollback(base + n_em);
        self.kv_caches.insert(id.to_string(), kv);
        // Head resync (rows base-1..base+n_em-2 with the TRUE
        // conditioning) + carry refresh (verify tap row n_em-1).
        {
            let es = self.eagle_states.get_mut(id).expect("eagle state");
            if !self
                .model
                .eagle_post_verify(&mut es.kv, &es.anchor, last, &emitted, base, j)
            {
                es.failed = true;
            }
        }
        let entry = sessions.get_mut(id).expect("eagle session");
        entry.session.cache.advance(n_em);
        entry.session.position += n_em;
        self.spec_stats.note(n_em, k);
        let mut done = false;
        for tok in emitted {
            if entry.emit_token(tok) {
                done = true;
                break;
            }
        }
        if let Ok(mut sched) = self.scheduler.lock() {
            let tokens = self.kv_caches.get(id).map(|kv| kv.seq_len()).unwrap_or(0);
            sched.touch(id, tokens);
        }
        Some(done)
    }

    pub fn run(mut self) {
        let mut sessions: HashMap<String, ActiveSession> = HashMap::new();
        let debug_ticks = std::env::var("TEMPURA_ENGINE_DEBUG_TICKS").is_ok();
        let mut tick: u64 = 0;

        loop {
            tick += 1;
            // -- 1. Drain incoming requests into the payload map. ---------
            // The HTTP layer's acquire_slot already submitted+admitted
            // most requests; submit here only when the scheduler does
            // not know the id yet (direct channel users / tests).
            loop {
                match self.rx.try_recv() {
                    Ok(req) => {
                        let known = self
                            .scheduler
                            .lock()
                            .map(|s| s.in_system(&req.id))
                            .unwrap_or(true);
                        if !known {
                            if let Ok(mut sched) = self.scheduler.lock() {
                                sched.submit(InferenceRequest {
                                    id: req.id.clone(),
                                    token_ids: req.token_ids.clone(),
                                    max_new_tokens: req.max_new_tokens as u32,
                                    temperature: req.params.temperature,
                                    top_p: req.params.top_p,
                                    priority: 5,
                                });
                            }
                        }
                        self.payloads.insert(req.id.clone(), req);
                    }
                    Err(mpsc::error::TryRecvError::Empty) => break,
                    Err(mpsc::error::TryRecvError::Disconnected) => break,
                }
            }

            // -- 2. Admit pending (requeued/preempted/direct) requests, ----
            //        gated on pool headroom in GPU mode to prevent
            //        admit/requeue spinning.  Then materialize a session
            //        for every ACTIVE sequence that has a payload but no
            //        session yet (covers both api-side acquire_slot
            //        admissions and the admit call above).
            {
                // The gate is CONTIGUITY-AWARE (largest free run, not the
                // free-page count) and yields to swapped sequences --
                // the TLA+ Admit guard `swapped = {}` (starvation-freedom
                // for the DRAM tier).  The old count-based gate passed
                // while the contiguous fresh-run alloc failed: the
                // admit/requeue span ran millions of times per minute
                // with zero progress (2026-12-08d, Bonsai-4B at c=4).
                let headroom_ok = {
                    #[cfg(feature = "cutile")]
                    {
                        self.kv_pool.is_none()
                            || (self
                                .scheduler
                                .lock()
                                .map(|s| s.swapped_count() == 0)
                                .unwrap_or(true)
                                && (self.pool_largest_free_run()
                                    >= Self::pages_for(ADMISSION_HEADROOM_TOKENS)
                                    // Aggregate oversubscription guard (the
                                    // thrash cure, same as try_swap_ins):
                                    // projected resident demand must leave
                                    // growth headroom inside the pool.
                                    && {
                                        let resident = self
                                            .scheduler
                                            .lock()
                                            .map(|s| Self::pages_for(s.resident_kv_tokens()))
                                            .unwrap_or(0);
                                        resident
                                            + Self::pages_for(ADMISSION_HEADROOM_TOKENS)
                                            <= self.pool_total_pages()
                                    }
                                    // Idle-pool floor: a pool SMALLER than the
                                    // headroom constant (e.g. 700 tokens) would
                                    // otherwise never admit anything.  With no
                                    // active sequences the only requirement is
                                    // room for one fresh initial run (256 tokens
                                    // + the +16-page growth margin = 32 pages).
                                    || (self
                                        .scheduler
                                        .lock()
                                        .map(|s| s.active_count() == 0)
                                        .unwrap_or(false)
                                        && self.pool_largest_free_run()
                                            >= Self::pages_for(512))))
                    }
                    #[cfg(not(feature = "cutile"))]
                    {
                        true
                    }
                };
                if headroom_ok {
                    if let Ok(mut sched) = self.scheduler.lock() {
                        let _ = sched.admit_new_requests();
                    }
                }
            }
            let has_active = self
                .scheduler
                .lock()
                .map(|s| s.active_count() > 0)
                .unwrap_or(false);
            if has_active {
                self.ensure_kv_pool();
            }
            let active_ids: Vec<String> = match self.scheduler.lock() {
                Ok(sched) => sched
                    .active_sequences()
                    .iter()
                    .filter(|s| {
                        self.payloads.contains_key(&s.request_id)
                            && !sessions.contains_key(&s.request_id)
                    })
                    .map(|s| s.request_id.clone())
                    .collect(),
                Err(_) => Vec::new(),
            };
            for id in active_ids {
                let req = self.payloads.get(&id).expect("payload checked above");
                let session = InferenceSession::new(self.model.config(), TraceLevel::Off, req.seed);
                sessions.insert(
                    id.clone(),
                    ActiveSession {
                        session,
                        params: req.params.clone(),
                        generated: Vec::new(),
                        max_new_tokens: req.max_new_tokens,
                        eos_token: req.eos_token,
                        prefill_tokens: req.token_ids.clone(),
                        prefill_offset: 0,
                        prefill_done: false,
                        prefix_stored: false,
                        response_tx: req.response_tx.clone(),
                    },
                );
                #[cfg(feature = "cutile")]
                if self.kv_pool.is_some() {
                    // Un-fittability fast-fail: a prompt that can never
                    // hold in the pool (even with every other sequence
                    // evicted) fails NOW with a clean error instead of
                    // deferring forever (the swap-thrash livelock's
                    // terminal state).
                    let prompt_pages = Self::pages_for(req.token_ids.len() + 1);
                    if prompt_pages > self.pool_total_pages() {
                        self.doomed.push((
                            id.clone(),
                            format!(
                                "prompt ({} tokens, {} KV pages) exceeds the KV pool \
                                 capacity ({} pages); reduce the context or raise \
                                 TEMPURA_KV_POOL_TOKENS",
                                req.token_ids.len(),
                                prompt_pages,
                                self.pool_total_pages()
                            ),
                        ));
                        sessions.remove(&id);
                        continue;
                    }
                    // 256-token initial runs (32 pages incl. margin): small
                    // enough that pool pressure forces growth -> eviction
                    // (512-token initial runs already hold prompt+512
                    // decode tokens and never grow -- the p24 A/B run B
                    // showed zero swaps because of this).
                    let mut run = self
                        .model
                        .new_session_kv_cache(self.kv_pool.as_ref().unwrap(), 256);
                    if run.is_none() {
                        // Pool too tight to admit: EVICT an LRU active
                        // session (admission failure is also an eviction
                        // trigger -- otherwise a full pool of
                        // non-growing sessions livelocks requeued
                        // admissions) and retry once.
                        if self.evict_one(&[]) {
                            run = self
                                .model
                                .new_session_kv_cache(self.kv_pool.as_ref().unwrap(), 256);
                        }
                    }
                    match run {
                        Some(kv) => {
                            self.kv_caches.insert(id.clone(), kv);
                            // Admission succeeded: the deferral streak that
                            // gates compaction resets (2026-12-10).
                            self.growth_deferrals.remove(&id);
                        }
                        None => {
                            // COMPACTION before requeue (2026-12-10): when
                            // the count of free pages SUFFICES for the
                            // 32-page fresh run but no contiguous run does
                            // (the fragmentation signature), and this id
                            // has already requeued once (the cost-aware
                            // streak), relocate one resident run instead
                            // of requeueing yet again -- the requeue storm
                            // shape of the 2026-12-08d hybrid livelock.
                            let need = pages_for_256_run();
                            let deferrals = {
                                let e = self.growth_deferrals.entry(id.clone()).or_insert(0);
                                *e += 1;
                                *e
                            };
                            let mut admitted = false;
                            if compaction_wanted(
                                need,
                                self.pool_free_pages(),
                                self.pool_largest_free_run(),
                                deferrals,
                                compaction_after_deferrals(),
                            ) && self.try_compaction(need, &[], None)
                            {
                                if let Some(kv) = self
                                    .model
                                    .new_session_kv_cache(self.kv_pool.as_ref().unwrap(), 256)
                                {
                                    self.kv_caches.insert(id.clone(), kv);
                                    self.growth_deferrals.remove(&id);
                                    admitted = true;
                                }
                            }
                            if admitted {
                                // Fall through to prefix reuse with the
                                // session (created above) still in place.
                            } else {
                                // Still too tight -- requeue (the
                                // payload stays parked until a later admit;
                                // the stall timeout fails it if this ever
                                // becomes permanent).
                                self.stall_log(
                                    &id,
                                    format!(
                                        "KV pool full at admission of {id} (largest \
                                         contiguous run {} pages); requeued",
                                        self.pool_largest_free_run()
                                    ),
                                );
                                sessions.remove(&id);
                                if let Ok(mut sched) = self.scheduler.lock() {
                                    sched.requeue_active(&id);
                                }
                                continue;
                            }
                        }
                    }
                }
                // Multi-turn KV reuse: seed the session with the longest
                // cached prompt prefix (no-op without a hit).
                self.try_prefix_reuse(&mut sessions, &id);
            }

            let gpu_mode = {
                #[cfg(feature = "cutile")]
                {
                    self.kv_pool.is_some()
                }
                #[cfg(not(feature = "cutile"))]
                {
                    false
                }
            };

            let mut completed: Vec<String> = Vec::new();

            if gpu_mode {
                // -- 3a. GPU multi-session path (p24-kv-swap). -------------
                #[cfg(feature = "cutile")]
                {
                    self.sched_debug_dump(&sessions);
                    self.try_swap_ins(&sessions);

                    // Prefill chunks (per session; the batch API is
                    // decode-shaped).  One chunk per session per tick.
                    let prefill_ids: Vec<String> = match self.scheduler.lock() {
                        Ok(sched) => sched
                            .active_sequences()
                            .iter()
                            .filter(|s| {
                                sessions
                                    .get(&s.request_id)
                                    .map(|e| !e.prefill_done)
                                    .unwrap_or(false)
                            })
                            .map(|s| s.request_id.clone())
                            .collect(),
                        Err(_) => Vec::new(),
                    };
                    for id in prefill_ids {
                        if self.prefill_step_gpu(&mut sessions, &id) {
                            completed.push(id);
                        }
                    }

                    // Batched decode.
                    completed.extend(self.decode_step_gpu(&mut sessions));
                }
            } else {
                // -- 3b. CPU path: per-session stepping (unchanged). -------
                let ids: Vec<String> = sessions.keys().cloned().collect();
                for id in &ids {
                    let entry = sessions.get_mut(id).unwrap();
                    let done = entry.step(self.model.as_ref());
                    if entry.prefill_done && !entry.prefix_stored {
                        // Prompt prefill just completed -- offer its KV
                        // to the prefix cache (multi-turn reuse).
                        self.store_prompt_prefix(&mut sessions, id);
                    }
                    if done {
                        completed.push(id.clone());
                    }
                }
            }

            // -- 4. Retire finished requests. ------------------------------
            //
            // 4a. Stall watch + terminal failures (the livelock failure
            // path): a request whose progress marker (prefill offset +
            // emitted tokens) has not moved for the stall timeout, or
            // that a step path marked un-fittable, fails with a clean
            // error event -- never an infinite hang.  This is the
            // implementation of the TLA+ model's FailWaiting edge (the
            // model's no-starvation proof assumed it; the impl lacked
            // any exit from the deferral/requeue loops).
            {
                let timeout = stall_timeout();
                if !timeout.is_zero() {
                    let now = std::time::Instant::now();
                    for (id, e) in sessions.iter() {
                        let marker = e.prefill_offset + e.generated.len();
                        match self.progress_watch.get_mut(id) {
                            Some((m, t)) if *m != marker => {
                                *m = marker;
                                *t = now;
                            }
                            Some(_) => {}
                            None => {
                                self.progress_watch.insert(id.clone(), (marker, now));
                            }
                        }
                    }
                    // Payloads still waiting for admission: watched from
                    // arrival (marker stays 0 until prefill starts).
                    for id in self.payloads.keys() {
                        self.progress_watch.entry(id.clone()).or_insert((0, now));
                    }
                    let stalled = stalled_ids(&self.progress_watch, &self.payloads, now, timeout);
                    for id in stalled {
                        self.doomed.push((
                            id.clone(),
                            "request stalled: no prefill/decode progress within the \
                             stall timeout (KV pool pressure)"
                                .into(),
                        ));
                    }
                }
                let doomed = std::mem::take(&mut self.doomed);
                for (id, msg) in doomed {
                    eprintln!("[engine] failing request {id}: {msg}");
                    let tx = sessions
                        .get(&id)
                        .map(|e| e.response_tx.clone())
                        .or_else(|| self.payloads.get(&id).map(|p| p.response_tx.clone()));
                    if let Some(tx) = tx {
                        let _ = tx.try_send(EngineEvent::Error(msg));
                        let _ = tx.try_send(EngineEvent::Done);
                    }
                    sessions.remove(&id);
                    #[cfg(feature = "cutile")]
                    {
                        self.kv_caches.remove(&id);
                        self.draft_caches.remove(&id);
                        self.eagle_states.remove(&id);
                    }
                    self.payloads.remove(&id);
                    self.progress_watch.remove(&id);
                    self.last_stall_log.remove(&id);
                    #[cfg(feature = "cutile")]
                    {
                        self.growth_deferrals.remove(&id);
                    }
                    if let Ok(mut sched) = self.scheduler.lock() {
                        sched.complete_sequence(&id);
                        sched.withdraw_pending(&id);
                    }
                }
            }
            if debug_ticks && tick % 50 == 0 {
                #[cfg(feature = "cutile")]
                let free = self.pool_free_pages();
                #[cfg(not(feature = "cutile"))]
                let free = 0;
                #[cfg(feature = "cutile")]
                let pfx = self
                    .prefix_store
                    .as_ref()
                    .map(|s| {
                        let (enq, ex) = s.stats();
                        format!(" | pfx: enq={enq} exhausted={ex}")
                    })
                    .unwrap_or_default();
                #[cfg(not(feature = "cutile"))]
                let pfx = String::new();
                #[cfg(feature = "cutile")]
                let spec = {
                    let s = &self.spec_stats;
                    if s.cycles > 0 {
                        format!(
                            " | spec: cycles={} (engine={}) mean_emitted={:.2} hist={:?} \
                             draft={:.1}ms/eng-cyc verify={:.1}ms/eng-cyc",
                            s.cycles,
                            s.engine_cycles,
                            s.mean(),
                            s.hist,
                            s.draft_us as f64 / 1000.0 / s.engine_cycles as f64,
                            s.verify_us as f64 / 1000.0 / s.engine_cycles as f64,
                        )
                    } else {
                        String::new()
                    }
                };
                #[cfg(not(feature = "cutile"))]
                let spec = String::new();
                let per_sess: Vec<String> = sessions
                    .iter()
                    .map(|(id, e)| {
                        #[cfg(feature = "cutile")]
                        let kv = self
                            .kv_caches
                            .get(id)
                            .map(|k| {
                                format!(
                                    "kv_seq={} base={} pages={}",
                                    k.seq_len(),
                                    k.base_page(),
                                    k.run_pages()
                                )
                            })
                            .unwrap_or_else(|| "kv=-".into());
                        #[cfg(not(feature = "cutile"))]
                        let kv = String::new();
                        format!(
                            "{}[pf={} off={} gen={} {}]",
                            &id[id.len().saturating_sub(6)..],
                            e.prefill_done,
                            e.prefill_offset,
                            e.generated.len(),
                            kv
                        )
                    })
                    .collect();
                eprintln!(
                    "[engine-tick {tick}] sess={} free_pages={}{}{} | {}",
                    sessions.len(),
                    free,
                    spec,
                    pfx,
                    per_sess.join(" ")
                );
            }
            for id in &completed {
                // Block-granular prefix store (#25): the completed run's
                // blocks are offered BEFORE the KV drop frees the run's
                // pages (stream ordering makes the enqueued D2D safe).
                // Requests that finished via the doomed path never get
                // here -- a stalled/failed request's partial KV is not
                // a conversation prefix worth keeping.
                self.store_run_prefix_blocks(&mut sessions, id);
                if let Some(entry) = sessions.remove(id) {
                    let _ = entry.response_tx.try_send(EngineEvent::Done);
                }
                #[cfg(feature = "cutile")]
                {
                    self.kv_caches.remove(id); // Drop frees the run
                    self.draft_caches.remove(id); // Drop frees the draft run
                    self.eagle_states.remove(id); // Drop frees the head run
                }
                self.payloads.remove(id);
                self.progress_watch.remove(id);
                self.last_stall_log.remove(id);
                #[cfg(feature = "cutile")]
                {
                    self.growth_deferrals.remove(id);
                }
                if let Ok(mut sched) = self.scheduler.lock() {
                    sched.complete_sequence(id);
                }
            }

            // -- 5. Idle: block for the next request. ----------------------
            let idle = sessions.is_empty()
                && self
                    .scheduler
                    .lock()
                    .map(|s| {
                        s.pending_count() == 0 && s.preempted_count() == 0 && s.active_count() == 0
                    })
                    .unwrap_or(true)
                && self.payloads.is_empty();
            if idle {
                match self.rx.blocking_recv() {
                    Some(req) => {
                        let known = self
                            .scheduler
                            .lock()
                            .map(|s| s.in_system(&req.id))
                            .unwrap_or(true);
                        if !known {
                            if let Ok(mut sched) = self.scheduler.lock() {
                                sched.submit(InferenceRequest {
                                    id: req.id.clone(),
                                    token_ids: req.token_ids.clone(),
                                    max_new_tokens: req.max_new_tokens as u32,
                                    temperature: req.params.temperature,
                                    top_p: req.params.top_p,
                                    priority: 5,
                                });
                            }
                        }
                        self.payloads.insert(req.id.clone(), req);
                    }
                    None => return,
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempura_engine::pipeline::KernelPipeline;
    use tempura_engine::{ModelConfig, TransformerModel};

    type TestModel = TransformerModel<
        tempura_kernels::attention::CpuAttentionPrefillTwin,
        tempura_kernels::rmsnorm::CpuRMSNorm,
        tempura_kernels::rope::CpuRoPE,
        tempura_kernels::matmul::CpuMatMul,
        tempura_kernels::sampling::CpuSampler,
    >;

    fn make_model() -> Arc<dyn InferenceModel> {
        let config = ModelConfig::tiny_test();
        let pipeline = KernelPipeline::cpu_verified();
        let mut model = TestModel::new(config, pipeline);
        // Random weights: a weights-less TransformerModel returns zero
        // logits WITHOUT touching the session KV cache -- the prefix
        // cache tests need real forwards.
        struct Lcg(u64);
        impl Lcg {
            fn next_f32(&mut self) -> f32 {
                self.0 = self
                    .0
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((self.0 >> 33) as f32 / u32::MAX as f32 - 0.5) * 0.2
            }
            fn vec(&mut self, n: usize) -> Vec<f32> {
                (0..n).map(|_| self.next_f32()).collect()
            }
        }
        struct RandomLoader(std::collections::HashMap<String, Vec<f32>>);
        impl tempura_engine::loader::WeightLoader for RandomLoader {
            fn load_tensor(
                &self,
                name: &str,
            ) -> Result<Vec<f32>, tempura_engine::loader::LoadError> {
                self.0
                    .get(name)
                    .cloned()
                    .ok_or_else(|| tempura_engine::loader::LoadError::MissingTensor(name.into()))
            }
            fn tensor_names(&self) -> Vec<String> {
                self.0.keys().cloned().collect()
            }
        }
        let cfg = model.config().clone();
        let h = cfg.hidden_size;
        let v = cfg.vocab_size;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let mut rng = Lcg(0x5EED_1234);
        let mut tensors = std::collections::HashMap::new();
        tensors.insert("model.embed_tokens.weight".to_string(), rng.vec(v * h));
        tensors.insert("model.norm.weight".to_string(), vec![1.0; h]);
        tensors.insert("lm_head.weight".to_string(), rng.vec(v * h));
        for i in 0..cfg.num_layers {
            let p = format!("model.layers.{i}");
            tensors.insert(format!("{p}.input_layernorm.weight"), vec![1.0; h]);
            tensors.insert(format!("{p}.post_attention_layernorm.weight"), vec![1.0; h]);
            tensors.insert(format!("{p}.self_attn.q_proj.weight"), rng.vec(q_dim * h));
            tensors.insert(format!("{p}.self_attn.k_proj.weight"), rng.vec(kv_dim * h));
            tensors.insert(format!("{p}.self_attn.v_proj.weight"), rng.vec(kv_dim * h));
            tensors.insert(format!("{p}.self_attn.o_proj.weight"), rng.vec(h * q_dim));
            tensors.insert(format!("{p}.mlp.gate_proj.weight"), rng.vec(inter * h));
            tensors.insert(format!("{p}.mlp.up_proj.weight"), rng.vec(inter * h));
            tensors.insert(format!("{p}.mlp.down_proj.weight"), rng.vec(h * inter));
        }
        model
            .load_weights(&RandomLoader(tensors))
            .expect("random weights load");
        Arc::new(model)
    }

    fn make_task(model: Arc<dyn InferenceModel>) -> (mpsc::Sender<EngineRequest>, EngineTask) {
        let (engine_tx, engine_rx) = mpsc::channel::<EngineRequest>(16);
        let scheduler = Arc::new(Mutex::new(BatchScheduler::new(4, 4096, 4)));
        let task = EngineTask::new(model, None, engine_rx, scheduler);
        (engine_tx, task)
    }

    fn make_task_with_cache(
        model: Arc<dyn InferenceModel>,
        cache: tempura_engine::SharedPrefixCache,
    ) -> (mpsc::Sender<EngineRequest>, EngineTask) {
        let (engine_tx, engine_rx) = mpsc::channel::<EngineRequest>(16);
        let scheduler = Arc::new(Mutex::new(BatchScheduler::new(4, 4096, 4)));
        let task = EngineTask::new(model, None, engine_rx, scheduler).with_prefix_cache(cache);
        (engine_tx, task)
    }

    #[tokio::test]
    async fn test_engine_processes_batch() {
        let model = make_model();
        let vocab = model.config().vocab_size;
        let (engine_tx, task) = make_task(model);

        tokio::task::spawn_blocking(move || task.run());

        let mut results = Vec::new();
        for i in 0..2u64 {
            let (resp_tx, mut resp_rx) = mpsc::channel::<EngineEvent>(32);
            engine_tx
                .send(EngineRequest {
                    id: format!("req-{i}"),
                    token_ids: vec![1u32, 2, 3],
                    max_new_tokens: 3,
                    params: SamplingParams {
                        temperature: 0.0,
                        ..Default::default()
                    },
                    eos_token: None,
                    seed: i,
                    cache_salt: None,
                    response_tx: resp_tx,
                })
                .await
                .unwrap();

            let mut tokens = Vec::new();
            while let Some(event) = resp_rx.recv().await {
                match event {
                    EngineEvent::Token(t) => {
                        assert!((t as usize) < vocab, "token {t} out of vocab range {vocab}");
                        tokens.push(t);
                    }
                    EngineEvent::Error(e) => panic!("unexpected engine error: {e}"),
                    EngineEvent::Done => break,
                }
            }
            assert_eq!(tokens.len(), 3, "expected 3 tokens for req-{i}");
            results.push(tokens);
        }
        assert_eq!(results.len(), 2);
    }

    #[tokio::test]
    async fn test_chunked_prefill_matches_full_prefill() {
        // A prompt shorter than PREFILL_CHUNK_SIZE produces the same first token
        // as one that would be split if slightly longer (deterministic sampling).
        let model = make_model();
        let (engine_tx, task) = make_task(model.clone());

        tokio::task::spawn_blocking(move || task.run());

        let prompt: Vec<u32> = (0..10).map(|i| i % 4).collect();

        let (resp_tx, mut resp_rx) = mpsc::channel::<EngineEvent>(8);
        engine_tx
            .send(EngineRequest {
                id: "short".into(),
                token_ids: prompt.clone(),
                max_new_tokens: 1,
                params: SamplingParams {
                    temperature: 0.0,
                    ..Default::default()
                },
                eos_token: None,
                seed: 42,
                cache_salt: None,
                response_tx: resp_tx,
            })
            .await
            .unwrap();

        let mut token_from_engine = None;
        while let Some(ev) = resp_rx.recv().await {
            match ev {
                EngineEvent::Token(t) => token_from_engine = Some(t),
                EngineEvent::Error(e) => panic!("unexpected engine error: {e}"),
                EngineEvent::Done => break,
            }
        }

        // Compare against direct forward on the same model.
        let mut session = InferenceSession::new(model.config(), TraceLevel::Off, 42);
        let logits = model.forward(&mut session, &prompt);
        let params = SamplingParams {
            temperature: 0.0,
            ..Default::default()
        };
        let expected = model.sample_from_logits(&logits, &params, &mut session);

        assert_eq!(token_from_engine, Some(expected));
    }

    #[tokio::test]
    async fn test_multi_session_scheduler_no_drops() {
        // Several concurrent requests all complete; the scheduler-driven
        // loop neither drops nor duplicates requests.
        let model = make_model();
        let (engine_tx, task) = make_task(model);

        tokio::task::spawn_blocking(move || task.run());

        let mut rxs = Vec::new();
        for i in 0..4u64 {
            let (resp_tx, resp_rx) = mpsc::channel::<EngineEvent>(64);
            engine_tx
                .send(EngineRequest {
                    id: format!("m{i}"),
                    token_ids: vec![1, 2, 3],
                    max_new_tokens: 2,
                    params: SamplingParams {
                        temperature: 0.0,
                        ..Default::default()
                    },
                    eos_token: None,
                    seed: i,
                    cache_salt: None,
                    response_tx: resp_tx,
                })
                .await
                .unwrap();
            rxs.push(resp_rx);
        }

        for (i, mut rx) in rxs.into_iter().enumerate() {
            let mut tokens = 0;
            while let Some(ev) = rx.recv().await {
                match ev {
                    EngineEvent::Token(_) => tokens += 1,
                    EngineEvent::Error(e) => panic!("unexpected engine error: {e}"),
                    EngineEvent::Done => break,
                }
            }
            assert_eq!(tokens, 2, "session m{i} produced {tokens} tokens");
        }
    }

    #[tokio::test]
    async fn test_prefix_cache_multiturn_warm_equals_cold() {
        // The multi-turn reuse gate: turn 2's prompt extends turn 1's.
        // COLD: a fresh engine serves turn 2 directly (full prefill).
        // WARM: another engine serves turn 1, then turn 2 -- turn 2
        // reseeds its KV from the cached turn-1 prefix.  Greedy decode
        // must produce IDENTICAL tokens either way (the reused KV is
        // bit-identical to re-prefilling it).
        let model = make_model();
        let n = 40; // >= MIN_PREFIX_REUSE_TOKENS + 1
        let turn1: Vec<u32> = (0..n).map(|i| (i % 7 + 1) as u32).collect();
        let mut turn2 = turn1.clone();
        turn2.extend((0..17).map(|i| (i % 5 + 20) as u32));

        // Cold: turn 2 on a fresh engine.
        let (tx, task) = make_task(model.clone());
        tokio::task::spawn_blocking(move || task.run());
        let cold = run_request(&tx, "cold", turn2.clone()).await;
        assert_eq!(cold.len(), 6);

        // Warm: turn 1, then turn 2 on the SAME engine (shared cache).
        // The shared cache Arc lets the test assert reuse actually
        // happened (a silent fallback to full prefill would otherwise
        // pass vacuously).
        let cache = tempura_engine::new_shared_prefix_cache_with_budget(16, 4096);
        let (tx, task) = make_task_with_cache(model, cache.clone());
        tokio::task::spawn_blocking(move || task.run());
        let _ = run_request(&tx, "w1", turn1.clone()).await;
        let warm = run_request(&tx, "w2", turn2.clone()).await;
        let (_, saved, _, _) = task_stats(&cache).await;
        assert!(
            saved >= n as u64,
            "turn 2 must have reused the cached turn-1 prefix (saved={saved})"
        );

        assert_eq!(
            cold, warm,
            "warm-cache turn-2 completion diverged from cold full prefill"
        );
    }

    #[tokio::test]
    async fn test_prefix_cache_salt_isolation() {
        // Same prompt under two different cache_salt values: the second
        // must NOT reuse the first's KV (tenant isolation).  Observable
        // through the cache counters -- a cross-salt hit would bump
        // tokens_saved.
        let model = make_model();
        let n = 40;
        let prompt: Vec<u32> = (0..n).map(|i| (i % 9 + 1) as u32).collect();

        let cache = tempura_engine::new_shared_prefix_cache_with_budget(16, 4096);
        let (tx, task) = make_task_with_cache(model, cache.clone());
        tokio::task::spawn_blocking(move || task.run());
        let _ = run_request_salt(&tx, "a1", prompt.clone(), Some("tenant-a")).await;
        let (hits1, _saved1, _, _) = task_stats(&cache).await;

        // Same salt, same prompt: the probe must HIT (this is what the
        // isolation check is contrasted against).
        let _ = run_request_salt(&tx, "a2", prompt.clone(), Some("tenant-a")).await;
        let (hits2, saved2, _, _) = task_stats(&cache).await;
        assert!(hits2 > hits1, "same-salt probe must hit");
        assert!(
            saved2 >= n as u64,
            "same-salt reuse must save the prompt span"
        );

        // Different salt, same prompt: no hit, no savings.
        let _ = run_request_salt(&tx, "b1", prompt.clone(), Some("tenant-b")).await;
        let (hits3, saved3, _, _) = task_stats(&cache).await;
        assert_eq!(
            (hits2, saved2),
            (hits3, saved3),
            "cross-salt probe must not match"
        );
    }

    fn make_task_with_block_cache(
        model: Arc<dyn InferenceModel>,
        cache: tempura_engine::SharedPrefixBlockTable,
    ) -> (mpsc::Sender<EngineRequest>, EngineTask) {
        let (engine_tx, engine_rx) = mpsc::channel::<EngineRequest>(16);
        let scheduler = Arc::new(Mutex::new(BatchScheduler::new(4, 4096, 4)));
        let task =
            EngineTask::new(model, None, engine_rx, scheduler).with_prefix_block_cache(cache);
        (engine_tx, task)
    }

    async fn task_stats_blocks(
        cache: &tempura_engine::SharedPrefixBlockTable,
    ) -> (u64, u64, usize, usize) {
        let t = cache.lock().unwrap();
        (t.hit_count(), t.tokens_saved(), t.len(), t.cached_tokens())
    }

    #[tokio::test]
    async fn test_prefix_block_multiturn_warm_equals_cold() {
        // The block arm of the warm-vs-cold reuse gate: turn 2's
        // completion served through reassembled BLOCK KV must equal
        // the cold full re-prefill byte-for-byte (the reassembly is a
        // pure bit-concatenation of pool-dtype rows).
        let model = make_model();
        let n = 40; // >= MIN_PREFIX_REUSE_TOKENS + 1
        let turn1: Vec<u32> = (0..n).map(|i| (i % 7 + 1) as u32).collect();
        let mut turn2 = turn1.clone();
        turn2.extend((0..17).map(|i| (i % 5 + 20) as u32));

        // Cold: turn 2 on a fresh engine.
        let (tx, task) = make_task(model.clone());
        tokio::task::spawn_blocking(move || task.run());
        let cold = run_request(&tx, "cold", turn2.clone()).await;
        assert_eq!(cold.len(), 6);

        // Warm: turn 1, then turn 2 on the SAME engine (block table).
        let cache = tempura_engine::new_shared_prefix_block_table(1024, 4096);
        let (tx, task) = make_task_with_block_cache(model, cache.clone());
        tokio::task::spawn_blocking(move || task.run());
        let _ = run_request(&tx, "w1", turn1.clone()).await;
        let warm = run_request(&tx, "w2", turn2.clone()).await;
        let (_, saved, _, _) = task_stats_blocks(&cache).await;
        assert!(
            saved >= n as u64,
            "turn 2 must reuse turn 1's blocks (saved={saved})"
        );

        assert_eq!(
            cold, warm,
            "block-cache turn-2 completion diverged from cold full prefill"
        );
    }

    #[tokio::test]
    async fn test_prefix_block_reuses_reply_span() {
        // THE #25 PROPERTY: turn 2's prompt carries turn 1's generated
        // REPLY.  The full-prompt scheme can never reuse it (its stored
        // entry held only turn 1's prompt); the block scheme stores the
        // reply's KV at request retirement and must reuse it.  Rows
        // exist for prompt + reply[..len-1] (the final emitted token
        // never ran a forward), so the win here is prompt + 5 of 6.
        let model = make_model();
        let n = 40;
        let turn1: Vec<u32> = (0..n).map(|i| (i % 11 + 1) as u32).collect();

        let cache = tempura_engine::new_shared_prefix_block_table(1024, 4096);
        let (tx, task) = make_task_with_block_cache(model, cache.clone());
        tokio::task::spawn_blocking(move || task.run());
        let reply = run_request(&tx, "t1", turn1.clone()).await;
        assert_eq!(reply.len(), 6);

        let mut turn2 = turn1.clone();
        turn2.extend(reply.iter().copied()); // the model's own reply
        turn2.extend((0..23).map(|i| (i % 5 + 30) as u32)); // new user turn
        let _ = run_request(&tx, "t2", turn2.clone()).await;

        let (_, saved, _, _) = task_stats_blocks(&cache).await;
        assert!(
            saved > n as u64,
            "the reply span must be reused: saved={saved} > prompt {n} \
             (the full-prompt scheme caps at the prompt span)"
        );
    }

    #[tokio::test]
    async fn test_prefix_block_salt_isolation() {
        let model = make_model();
        let n = 40;
        let prompt: Vec<u32> = (0..n).map(|i| (i % 9 + 1) as u32).collect();

        let cache = tempura_engine::new_shared_prefix_block_table(1024, 4096);
        let (tx, task) = make_task_with_block_cache(model, cache.clone());
        tokio::task::spawn_blocking(move || task.run());
        let _ = run_request_salt(&tx, "a1", prompt.clone(), Some("tenant-a")).await;
        let (hits1, _saved1, _, _) = task_stats_blocks(&cache).await;

        let _ = run_request_salt(&tx, "a2", prompt.clone(), Some("tenant-a")).await;
        let (hits2, saved2, _, _) = task_stats_blocks(&cache).await;
        assert!(hits2 > hits1, "same-salt probe must hit");
        assert!(
            saved2 >= (n - 1) as u64,
            "same-salt reuse must save the span"
        );

        let _ = run_request_salt(&tx, "b1", prompt.clone(), Some("tenant-b")).await;
        let (hits3, saved3, _, _) = task_stats_blocks(&cache).await;
        assert_eq!(
            (hits2, saved2),
            (hits3, saved3),
            "cross-salt block probe must not match"
        );
    }

    #[tokio::test]
    async fn test_prefix_block_repeat_prompt_stays_identical() {
        // A repeated prompt (the script's rewind arm, engine-level):
        // the second run must produce the SAME tokens as the first --
        // reuse must never change the output.
        let model = make_model();
        let n = 48;
        let prompt: Vec<u32> = (0..n).map(|i| (i % 13 + 1) as u32).collect();

        let cache = tempura_engine::new_shared_prefix_block_table(1024, 4096);
        let (tx, task) = make_task_with_block_cache(model, cache.clone());
        tokio::task::spawn_blocking(move || task.run());
        let first = run_request(&tx, "r1", prompt.clone()).await;
        let second = run_request(&tx, "r2", prompt.clone()).await;
        assert_eq!(first, second, "repeat-prompt output must be identical");
        let (hits, _, _, _) = task_stats_blocks(&cache).await;
        assert!(hits > 0, "the repeat must have hit the block cache");
    }

    async fn run_request(tx: &mpsc::Sender<EngineRequest>, id: &str, prompt: Vec<u32>) -> Vec<u32> {
        run_request_salt(tx, id, prompt, None).await
    }

    async fn run_request_salt(
        tx: &mpsc::Sender<EngineRequest>,
        id: &str,
        prompt: Vec<u32>,
        salt: Option<&str>,
    ) -> Vec<u32> {
        let (resp_tx, mut resp_rx) = mpsc::channel::<EngineEvent>(64);
        tx.send(EngineRequest {
            id: id.into(),
            token_ids: prompt,
            max_new_tokens: 6,
            params: SamplingParams {
                temperature: 0.0,
                ..Default::default()
            },
            eos_token: None,
            seed: 42,
            cache_salt: salt.map(str::to_string),
            response_tx: resp_tx,
        })
        .await
        .unwrap();
        let mut tokens = Vec::new();
        while let Some(ev) = resp_rx.recv().await {
            match ev {
                EngineEvent::Token(t) => tokens.push(t),
                EngineEvent::Error(e) => panic!("unexpected engine error: {e}"),
                EngineEvent::Done => break,
            }
        }
        tokens
    }

    // The EngineTask moves into spawn_blocking; tests that need the
    // counters share the cache Arc via `make_task_with_cache`.
    async fn task_stats(cache: &tempura_engine::SharedPrefixCache) -> (u64, u64, usize, usize) {
        let t = cache.lock().unwrap();
        (t.hit_count(), t.tokens_saved(), t.len(), t.cached_tokens())
    }

    #[tokio::test]
    async fn test_disconnect_drains_remaining_sessions() {
        // After the last sender drops, in-flight sessions still finish.
        let model = make_model();
        let (engine_tx, task) = make_task(model);

        let (resp_tx, mut resp_rx) = mpsc::channel::<EngineEvent>(64);
        engine_tx
            .send(EngineRequest {
                id: "drain".into(),
                token_ids: vec![1, 2],
                max_new_tokens: 2,
                params: SamplingParams {
                    temperature: 0.0,
                    ..Default::default()
                },
                eos_token: None,
                seed: 7,
                cache_salt: None,
                response_tx: resp_tx,
            })
            .await
            .unwrap();
        drop(engine_tx);

        tokio::task::spawn_blocking(move || task.run());

        let mut tokens = 0;
        while let Some(ev) = resp_rx.recv().await {
            match ev {
                EngineEvent::Token(_) => tokens += 1,
                EngineEvent::Error(e) => panic!("unexpected engine error: {e}"),
                EngineEvent::Done => break,
            }
        }
        assert_eq!(tokens, 2);
    }

    #[test]
    fn stalled_ids_detects_frozen_requests() {
        // The livelock failure path: a request whose progress marker
        // froze (never admitted, or its prefill/decode deferred by
        // pool pressure) is detected once the timeout elapses; a
        // progressing request and a retired one are not.
        let now = std::time::Instant::now();
        let timeout = std::time::Duration::from_secs(10);
        let mk = |secs_ago: u64| now - std::time::Duration::from_secs(secs_ago);

        let mut progress = HashMap::new();
        progress.insert("hung".to_string(), (0, mk(60))); // frozen since arrival
        progress.insert("moving".to_string(), (5, mk(60))); // marker CHANGED at mk(60)? no --
                                                            // "moving" progressed recently: marker 5, last change 1s ago.
        progress.insert("moving".to_string(), (5, mk(1)));
        progress.insert("retired".to_string(), (3, mk(60))); // no payload anymore

        let (tx, _rx) = mpsc::channel::<EngineEvent>(1);
        let mut payloads = HashMap::new();
        for id in ["hung", "moving"] {
            payloads.insert(
                id.to_string(),
                EngineRequest {
                    id: id.to_string(),
                    token_ids: vec![1],
                    max_new_tokens: 1,
                    params: SamplingParams::default(),
                    eos_token: None,
                    seed: 0,
                    cache_salt: None,
                    response_tx: tx.clone(),
                },
            );
        }

        let stalled = stalled_ids(&progress, &payloads, now, timeout);
        assert_eq!(stalled, vec!["hung".to_string()]);
    }

    #[test]
    fn zero_stall_timeout_disables_detection() {
        let now = std::time::Instant::now();
        let mut progress = HashMap::new();
        progress.insert(
            "hung".to_string(),
            (0, now - std::time::Duration::from_secs(9999)),
        );
        let (tx, _rx) = mpsc::channel::<EngineEvent>(1);
        let mut payloads = HashMap::new();
        payloads.insert(
            "hung".to_string(),
            EngineRequest {
                id: "hung".to_string(),
                token_ids: vec![1],
                max_new_tokens: 1,
                params: SamplingParams::default(),
                eos_token: None,
                seed: 0,
                cache_salt: None,
                response_tx: tx,
            },
        );
        assert!(stalled_ids(&progress, &payloads, now, std::time::Duration::ZERO).is_empty());
    }

    /// The 2026-12-10 kv-swap regression, pinned: a 700-token pool is
    /// 60 pages, the 768-token headroom is 48 -- a swapped session
    /// (want 29 pages) must resume once no residents remain, even
    /// though want+headroom alone exceed the pool (the pre-fix guard
    /// starved it forever; serve-B log: pages=0, free_pages=60).
    #[test]
    #[cfg(feature = "cutile")]
    fn swap_in_resumes_solo_when_headroom_exceeds_pool() {
        // Anti-thrash guard: residents + want + headroom fits -> OK.
        assert!(swap_in_admissible(10, 29, 48, 100, 60));
        // The regression shape: pool fully free, headroom > headroom
        // budget -- must still resume (solo floor).
        assert!(swap_in_admissible(0, 29, 48, 60, 60));
        // Residents present and the projected demand overflows the
        // pool -> waits (queueing, not thrashing).
        assert!(!swap_in_admissible(30, 29, 48, 60, 30));
        // Solo but the contiguous run is too small -> waits.
        assert!(!swap_in_admissible(0, 29, 48, 60, 28));
        // Headroom fits with a resident: resumes even mid-load.
        assert!(swap_in_admissible(1, 29, 48, 100, 70));
    }

    /// The compaction trigger's policy core, pinned on the logged
    /// signatures (2026-12-10).  The 2026-12-08d swap-thrash shape
    /// ("need 320 pages, 368 free, largest contiguous 48") IS the
    /// fragmentation signature; scarcity shapes (count does not
    /// suffice) are NOT -- eviction is the right tool there.
    #[test]
    #[cfg(feature = "cutile")]
    fn compaction_trigger_signature_and_streak() {
        // The logged signature: count suffices, contiguity does not --
        // fires once the deferral persisted (after=1: 2nd attempt).
        assert!(compaction_wanted(320, 368, 48, 1, 1));
        // First deferral: the cheap path wins (no copy yet).
        assert!(!compaction_wanted(320, 368, 48, 0, 1));
        // after=0: compact on the first signature (opt-in aggression).
        assert!(compaction_wanted(320, 368, 48, 0, 0));
        // Scarcity, not fragmentation: the count itself is short --
        // compaction cannot conjure pages; eviction/deferral stands.
        assert!(!compaction_wanted(320, 100, 48, 5, 1));
        // Not fragmented: a contiguous run already fits the need.
        assert!(!compaction_wanted(320, 368, 330, 5, 1));
        // No free pages at all.
        assert!(!compaction_wanted(320, 0, 0, 5, 1));
    }
}
