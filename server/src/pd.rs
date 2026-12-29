//! Prefill/decode (p24) server coordinator.
//!
//! Design (the client talks to ONE endpoint, the DECODE-role server; the
//! prefill worker is triggered over HTTP):
//!   client -> decode /v1/completions -> decode's persistent NIXL sidecar
//!   receiver is already bound, the request POSTs /tempura/v1/pd/prefill
//!   on the prefill server (token ids + seed + session id), prefill runs
//!   the local forward and ships the session KV via NIXL/UCX through its
//!   SINGLE persistent NixlSender (one sender per receiver — the v2
//!   backend limit), decode's hydrator thread routes arrivals by session
//!   id into per-session assemblers and hands the hydrated transfer to
//!   the waiting request, which decodes locally.
//!
//! v-limits (enforced or documented, do not paper over):
//! - Concurrency is capped (PD_MAX_SESSIONS, 503 when full): each decode
//!   request pairs with one prefill handoff; handoffs SERIALIZE through
//!   the prefill role's single sender (the SeqTracker discipline gives
//!   in-order application on the wire).
//! - /v1/completions only, n=1, no logprobs; chat completions on a pd
//!   server returns 501.
//! - CPU models only (--device cpu); batch and speculative decode stay
//!   on the monolithic server.
//! - The internal /tempura/v1/pd/* routes bypass API-key auth (trusted
//!   cluster-internal channel, same tier as the NIXL sidecar itself).
//! - BitNet persistent-thread decode models (TL2/I2S) are out of scope:
//!   the monolithic generate() has a fused greedy path there that this
//!   coordinator does not replicate.
//! - A failed ship no longer dead-ends the prefill role (round 16,
//!   sender reconnect): the sender is DROPPED and the reason recorded;
//!   the NEXT handoff lazily builds a fresh NixlSender and reconnects —
//!   the decode role's receiver stays up, its metadata sidecar serves
//!   the announcement to every connecting sender (round 16), and the
//!   new sender's EPOCH GENERATION resets the receiver's sequencing
//!   state (the recorded round-13 seq-reset coordination, solved in the
//!   engine's v3 protocol). Pages from the dead sender that never
//!   arrived are LOST — the failed handoff already errored end-to-end,
//!   so the client retry re-ships. A handoff whose (re)connect fails
//!   (the decode role is down) fails fast BEFORE any prefill compute.
//! - Hydration errors are ISOLATED per session (round 13): a corrupt
//!   flush or rejected page fails only the session it belongs to (its
//!   header frames first, so the corruption is attributable); the
//!   hydrator keeps serving every other session. Infra-level backend
//!   failures (NIXL agent errors, arena sizing) remain global.
//! - The hydration timeout is DERIVED from the request (round 13): a
//!   floor plus a conservative per-token prefill allowance and transfer
//!   estimate, so a request whose prefill merely outlasts a fixed 120 s
//!   no longer fails where the monolithic server succeeds.
//!   `--pd-hydration-timeout <secs>` pins it outright.

use std::collections::{HashMap, HashSet};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::extract::{Json, State};
use axum::http::StatusCode;
use axum::response::IntoResponse;
use serde::{Deserialize, Serialize};
use tempura_engine::model::argmax;
use tempura_engine::net_transfer::{
    header_from_paged, header_from_session, paged_to_pages, send_transfer_pages, Arrived,
    MultiSessionAssembler, PagedPageAssembler, PagedSession, TransferEndpoint, TransferError,
};
use tempura_engine::nixl_backend::{MdExchange, NixlReceiver, NixlSender};
use tempura_engine::session::{InferenceSession, SessionTransfer};
use tempura_engine::trace::TraceLevel;
use tempura_kernels::sampling::SamplingParams;
use tempura_kernels::Sampler;

use crate::api::{CompletionRequest, CompletionResponse};
use crate::{AppState, CpuModel};

const PAGE_BLOCK_SIZE: usize = 4;
/// Floor of the DERIVED hydration timeout: unchanged from the round-5b
/// constant, now the minimum instead of the whole budget.
const HYDRATION_TIMEOUT_FLOOR: Duration = Duration::from_secs(120);
/// Conservative per-token prefill-compute allowance for the derived
/// timeout. Measured (UPDATE 12): 23-93 ms/token on the reference host —
/// 250 ms/token is ~3x the slowest measured class, deliberately generous
/// because a too-small derived budget reintroduces the hard limit this
/// rounds away.
const DERIVED_PREFILL_PER_TOKEN: Duration = Duration::from_millis(250);
/// Conservative transfer-rate floor for the derived timeout: 8 MiB/s,
/// below the slowest measured e2e shape (cross-host wifi at ~0.11 GB/s).
const DERIVED_TRANSFER_BYTES_PER_SEC: f64 = 8.0 * (1 << 20) as f64;
/// Decode-role concurrency cap: concurrent in-flight hydration requests.
/// The prefill side serializes handoffs through its single sender, so a
/// higher cap only deepens the prefill queue.
pub const PD_MAX_SESSIONS: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PdRole {
    Prefill,
    Decode,
}

impl PdRole {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "prefill" => Some(Self::Prefill),
            "decode" => Some(Self::Decode),
            _ => None,
        }
    }
}

pub struct PdCoordinator {
    pub role: PdRole,
    /// prefill role: the decode worker's MdExchange::Tcp sidecar address.
    /// decode role: the prefill worker's HTTP API address.
    pub peer: SocketAddr,
    /// decode role only: the local MdExchange::Tcp sidecar bind address.
    pub sidecar: SocketAddr,
    pub model: Arc<CpuModel>,
    pub config: tempura_engine::ModelConfig,
    /// decode role: monotonic session ids for pairing requests with
    /// prefill handoffs (rides the SessionHeader).
    pub next_session_id: AtomicU64,
    /// decode role: per-session hydration waiters, bounded by
    /// PD_MAX_SESSIONS. The hydrator thread resolves or fails each entry.
    pub waiters: Mutex<HashMap<u64, tokio::sync::oneshot::Sender<Result<PagedSession, String>>>>,
    /// decode role: set once the hydrator thread's NIXL receiver is up;
    /// requests on a decode role whose hydrator failed to start (e.g. the
    /// sidecar port is taken) fail fast instead of waiting out the
    /// hydration timeout.
    pub hydrator_alive: std::sync::atomic::AtomicBool,
    /// prefill role: the single persistent sender (one LIVE sender per
    /// receiver — the backend's per-epoch protocol limit). Created and
    /// CONNECTED eagerly at handoff start; a failed ship drops it and
    /// the next handoff reconnects through a fresh epoch generation
    /// (round 16 lazy reconnect — see module docs).
    pub sender: Arc<Mutex<Option<NixlSender>>>,
    /// prefill role: the LAST sender failure (diagnostics for
    /// connect-failure error messages; no longer a dead-end — round 16
    /// replaced the round-13 permanent poison with lazy reconnect).
    pub sender_poisoned: Arc<Mutex<Option<String>>>,
    /// decode role: pinned hydration timeout (--pd-hydration-timeout);
    /// None = derive per request from the prompt size (floor + per-token
    /// prefill allowance + transfer estimate).
    pub hydration_timeout_override: Option<Duration>,
    /// decode role: place the NIXL arrival arena in GPU memory
    /// (--pd-vram-arena; requires the nixl-vram feature — senders Write
    /// host→device through UCX-CUDA, the KV lands next to a GPU decoder).
    pub vram_arena: bool,
}

impl PdCoordinator {
    pub fn new(
        role: PdRole,
        peer: SocketAddr,
        sidecar: SocketAddr,
        model: Arc<CpuModel>,
        config: tempura_engine::ModelConfig,
        hydration_timeout_override: Option<Duration>,
        vram_arena: bool,
    ) -> Self {
        Self {
            role,
            peer,
            sidecar,
            model,
            config,
            next_session_id: AtomicU64::new(1),
            waiters: Mutex::new(HashMap::new()),
            hydrator_alive: std::sync::atomic::AtomicBool::new(false),
            sender: Arc::new(Mutex::new(None)),
            sender_poisoned: Arc::new(Mutex::new(None)),
            hydration_timeout_override,
            vram_arena,
        }
    }

    /// f32-wire KV bytes the prefill role ships per prompt token
    /// (k+v over every attention layer's kv heads).
    fn kv_wire_bytes_per_token(&self) -> usize {
        self.config.num_attention_layers() * self.config.num_kv_heads * self.config.head_dim * 8
    }

    /// The hydration budget for a request with this many prompt tokens.
    /// Derived (no flag): the 120 s floor + a conservative per-token
    /// prefill allowance + the wire time for the session's KV at the
    /// conservative floor rate — every measured serving shape from
    /// UPDATE 12 fits under it with margin, and a request whose prefill
    /// merely outlasts 120 s no longer fails where mono succeeds.
    /// `--pd-hydration-timeout` pins the budget outright.
    pub fn hydration_timeout(&self, prompt_tokens: usize) -> Duration {
        if let Some(t) = self.hydration_timeout_override {
            return t;
        }
        let wire = prompt_tokens as f64 * self.kv_wire_bytes_per_token() as f64;
        let transfer = Duration::from_secs_f64(wire / DERIVED_TRANSFER_BYTES_PER_SEC);
        HYDRATION_TIMEOUT_FLOOR + DERIVED_PREFILL_PER_TOKEN * prompt_tokens as u32 + transfer
    }

    /// Lower bound on how long this request's hydration can take: the KV
    /// transfer alone at the conservative floor rate. A budget below it
    /// can never succeed — the request fails fast with the knob named
    /// instead of hanging until the timeout fires.
    pub fn transfer_floor(&self, prompt_tokens: usize) -> Duration {
        let wire = prompt_tokens as f64 * self.kv_wire_bytes_per_token() as f64;
        Duration::from_secs_f64(wire / DERIVED_TRANSFER_BYTES_PER_SEC)
    }
}

/// Total physical pages for the coordinator's paged caches: one page per
/// logical block per layer at the largest possible sequence.
fn paged_total_pages(config: &tempura_engine::ModelConfig) -> usize {
    config.num_attention_layers() * config.max_seq_len.div_ceil(PAGE_BLOCK_SIZE)
}

/// Decode-role hydrator thread: owns the ONE NixlReceiver bound to the
/// sidecar for the server's lifetime, routes arrivals by session id into
/// per-session PAGED assemblers (each landing block hydrates straight into
/// a fresh PagedKvCache — the block table is the absorption point), and
/// resolves the waiting request when a session hydrates. The hydrated
/// PagedSession is delivered AS-IS: decode consumes the paged pool
/// directly (round 16, branch pd-paged-decode — no contiguous
/// materialization). Runs on a plain thread (NixlReceiver::new blocks in
/// accept and poll is synchronous — never on the async runtime).
///
/// Round 13: transfer errors are ISOLATED per session — a corrupt flush
/// or a rejected page fails only the session it belongs to while the
/// hydrator keeps serving every other session (see [`HydratorRouter`]).
///
/// Round 16: the sidecar serves the announcement to EVERY connecting
/// sender (the accept loop lives in the exchange's background thread),
/// and each grant carries a fresh EPOCH GENERATION — a restarted
/// prefill server reconnects without restarting this decode role.
pub fn run_hydrator(pd: Arc<PdCoordinator>) {
    // Set at thread start, cleared only on setup failure: the flag means
    // "the hydrator and its sidecar listener are up" (round 16: the
    // sidecar no longer blocks waiting for the first sender to connect).
    pd.hydrator_alive.store(true, Ordering::Relaxed);
    let arena_bytes = tempura_engine::nixl_backend::model_arena_bytes(&pd.config);
    eprintln!(
        "[pd] hydrator: model-derived NIXL arena {arena_bytes} B ({:.1} MiB slots){}",
        arena_bytes as f64 / 2.0 / (1 << 20) as f64,
        if pd.vram_arena { " [VRAM]" } else { "" }
    );
    let receiver = build_receiver(&pd, arena_bytes);
    let mut receiver = match receiver {
        Ok(r) => r,
        Err(e) => {
            eprintln!("[pd] hydrator: NIXL receiver setup failed: {e}");
            pd.hydrator_alive.store(false, Ordering::Relaxed);
            return;
        }
    };
    let total_pages = paged_total_pages(&pd.config);
    let max_seq_len = pd.config.max_seq_len;
    let mut multi: MultiSessionAssembler<PagedPageAssembler> = MultiSessionAssembler::new();
    let mut router = HydratorRouter::new(total_pages, max_seq_len);
    loop {
        match receiver.poll() {
            Ok(events) => router.on_events(&pd, &mut multi, events),
            Err(e) => router.on_error(&pd, &mut multi, e),
        }
        // drop sessions whose request timed out or failed elsewhere
        multi.retain_active(|sid| pd.waiters.lock().unwrap().contains_key(&sid));
        router.prune_failed(&pd);
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Build the hydrator's receiver: the DRAM arena (default) or the VRAM
/// arrival arena (`--pd-vram-arena`, feature `nixl-vram` — senders Write
/// host→device through UCX-CUDA; the slot arithmetic and seq/ack protocol
/// are unchanged).
fn build_receiver(pd: &PdCoordinator, arena_bytes: usize) -> Result<NixlReceiver, String> {
    if pd.vram_arena {
        #[cfg(feature = "nixl-vram")]
        {
            return NixlReceiver::new_vram("pd_srv_rx", &MdExchange::tcp(pd.sidecar), arena_bytes)
                .map_err(|e| e.to_string());
        }
        #[cfg(not(feature = "nixl-vram"))]
        {
            let _ = arena_bytes;
            return Err(
                "--pd-vram-arena requires building with --features nixl-vram (cuda-core)".into(),
            );
        }
    }
    NixlReceiver::new_sized("pd_srv_rx", &MdExchange::tcp(pd.sidecar), arena_bytes)
        .map_err(|e| e.to_string())
}

/// Per-session error isolation for the hydrator (round 13). A transfer
/// error is attributed to the session it belongs to — page-level
/// assembler errors carry the session id (or bind to the most recently
/// announced session), and a corrupt FLUSH is attributable because the
/// framing is header-first: the receiver buffers the events parsed before
/// the bad frame, so the flush's header identifies the victim. Only that
/// session's waiter is failed; the hydrator keeps routing every other
/// session. The failed session's id is remembered so the poisoned flush's
/// remaining pages (which would otherwise error as `UnexpectedPage`
/// forever) are swallowed silently.
///
/// Genuinely global failures — NIXL agent errors, arena-sizing errors,
/// undecodable notifications — still fail every waiter (the receiver
/// itself is unhealthy); the routing state resets but the receiver stays
/// up.
struct HydratorRouter {
    total_pages: usize,
    max_seq_len: usize,
    /// Sessions this router has failed: their late pages are swallowed.
    failed: HashSet<u64>,
    /// A poll returned a parse error (BadPage/BadHeader): the flush's
    /// pre-corruption events (its header included) arrive on the NEXT
    /// poll — the session the last new header announces is the victim.
    corrupt_pending: bool,
}

impl HydratorRouter {
    fn new(total_pages: usize, max_seq_len: usize) -> Self {
        Self {
            total_pages,
            max_seq_len,
            failed: HashSet::new(),
            corrupt_pending: false,
        }
    }

    fn on_events(
        &mut self,
        pd: &Arc<PdCoordinator>,
        multi: &mut MultiSessionAssembler<PagedPageAssembler>,
        events: Vec<Arrived>,
    ) {
        let mut last_new_header = None;
        for ev in events {
            if let Arrived::Header(h) = &ev {
                last_new_header = Some(h.session_id);
            }
            self.route_one(pd, multi, ev);
        }
        if self.corrupt_pending {
            self.corrupt_pending = false;
            // the flush that failed to parse: its header (if the header
            // itself parsed) is the last new header among the delivered
            // prefix events. Its tail never arrives — the session can
            // never hydrate, so fail it now instead of leaving its
            // waiter to the full timeout.
            match last_new_header {
                Some(sid) if pd.waiters.lock().unwrap().contains_key(&sid) => {
                    self.fail_session(pd, multi, sid, format!(
                        "corrupt transfer stream: session {sid}'s flush was truncated at a malformed frame"
                    ));
                }
                Some(sid) => {
                    eprintln!("[pd] hydrator: corrupt flush for session {sid} (nobody waits)");
                    self.failed.insert(sid);
                }
                None => {
                    eprintln!(
                        "[pd] hydrator: corrupt flush with an unattributable header \
                         (the header frame itself was malformed) — the orphaned waiter \
                         will time out"
                    );
                }
            }
        }
    }

    fn route_one(
        &mut self,
        pd: &Arc<PdCoordinator>,
        multi: &mut MultiSessionAssembler<PagedPageAssembler>,
        ev: Arrived,
    ) {
        // swallow the tail of a failed session's flush: pages after the
        // bad frame still bind to it and would error forever
        if let Arrived::Page(_) = &ev {
            if let Some(cur) = multi.current_session() {
                if self.failed.contains(&cur) {
                    return;
                }
            }
        }
        let res = multi.apply_with(ev, |h| {
            PagedPageAssembler::new(h, self.total_pages, self.max_seq_len)
        });
        match res {
            Ok(Some(sid)) => match multi.take_session(sid) {
                Some(asm) => deliver(pd, sid, asm.into_paged().map_err(|e| e.to_string())),
                None => {
                    eprintln!("[pd] hydrator: session {sid} vanished before take")
                }
            },
            Ok(None) => {}
            Err(e) => {
                // attribute: the error's own id when it carries one,
                // else the session the stream is currently inside
                let sid = match &e {
                    TransferError::DuplicateSession { id }
                    | TransferError::UnknownSession { id } => Some(*id),
                    _ => multi.current_session(),
                };
                match sid {
                    Some(sid) if pd.waiters.lock().unwrap().contains_key(&sid) => {
                        self.fail_session(
                            pd,
                            multi,
                            sid,
                            format!("malformed transfer for session {sid}: {e}"),
                        );
                    }
                    _ => eprintln!(
                        "[pd] hydrator: unattributable routing error: {e} \
                         (affected waiters will time out)"
                    ),
                }
            }
        }
    }

    fn fail_session(
        &mut self,
        pd: &Arc<PdCoordinator>,
        multi: &mut MultiSessionAssembler<PagedPageAssembler>,
        sid: u64,
        msg: String,
    ) {
        self.failed.insert(sid);
        let _ = multi.take_session(sid);
        let waiter = pd.waiters.lock().unwrap().remove(&sid);
        match waiter {
            Some(tx) => {
                let _ = tx.send(Err(msg));
            }
            None => {
                eprintln!("[pd] hydrator: session {sid} failed but nobody waits: {msg}");
            }
        }
    }

    /// Drop failed-session bookkeeping for sessions nobody waits for
    /// anymore (their requests ended one way or another).
    fn prune_failed(&mut self, pd: &Arc<PdCoordinator>) {
        let waiters = pd.waiters.lock().unwrap();
        self.failed.retain(|sid| waiters.contains_key(sid));
    }

    fn on_error(
        &mut self,
        pd: &Arc<PdCoordinator>,
        multi: &mut MultiSessionAssembler<PagedPageAssembler>,
        e: TransferError,
    ) {
        match &e {
            TransferError::BadPage | TransferError::BadHeader => {
                // one flush's stream is corrupt: its pre-corruption
                // events are buffered in the receiver and arrive on the
                // next poll; on_events attributes and fails the session.
                eprintln!("[pd] hydrator: corrupt flush on the arrival stream: {e}");
                self.corrupt_pending = true;
            }
            _ => {
                // infra-level (NIXL agent, arena sizing, notification
                // decode): the receiver itself is unhealthy — genuinely
                // global, fail every waiter. The receiver stays up: a
                // transient agent error must not kill the server.
                eprintln!("[pd] hydrator: backend error: {e}");
                fail_all(pd, e.to_string());
                *multi = MultiSessionAssembler::new();
                self.failed.clear();
                self.corrupt_pending = false;
            }
        }
    }
}

fn deliver(pd: &Arc<PdCoordinator>, sid: u64, assembled: Result<PagedSession, String>) {
    let waiter = pd.waiters.lock().unwrap().remove(&sid);
    match waiter {
        Some(tx) => {
            let _ = tx.send(assembled);
        }
        None => {
            if assembled.is_ok() {
                eprintln!("[pd] hydrator: session {sid} hydrated but nobody waits")
            }
        }
    }
}

fn fail_all(pd: &Arc<PdCoordinator>, msg: String) {
    let waiters: Vec<_> = pd.waiters.lock().unwrap().drain().collect();
    for (_sid, tx) in waiters {
        let _ = tx.send(Err(msg.clone()));
    }
}

#[derive(Deserialize)]
pub struct PdPrefillRequest {
    pub prompt_tokens: Vec<u32>,
    pub seed: u64,
    pub session_id: u64,
}

#[derive(Serialize)]
pub struct PdPrefillResponse {}

/// Internal trigger: run the local prefill and ship the session KV to the
/// decode worker's sidecar. The forward runs per-request; the SHIP
/// serializes through the role's single persistent NixlSender (one sender
/// per receiver — the v2 backend limit; the SeqTracker discipline gives
/// in-order application on the decode side).
pub async fn pd_prefill(
    State(state): State<AppState>,
    Json(req): Json<PdPrefillRequest>,
) -> Result<Json<PdPrefillResponse>, (StatusCode, String)> {
    let pd = state
        .pd
        .as_ref()
        .ok_or((StatusCode::NOT_IMPLEMENTED, "not a pd server".into()))?;
    if pd.role != PdRole::Prefill {
        return Err((
            StatusCode::NOT_IMPLEMENTED,
            "pd prefill trigger is only valid on a --pd-role prefill server".into(),
        ));
    }
    // (round 16: no permanent-poison early return — a failed ship
    // drops the sender and the NEXT handoff reconnects. The eager
    // (re)connect below preserves the round-13 fail-fast property: a
    // dead receiver errors BEFORE any prefill compute runs.)
    let model = Arc::clone(&pd.model);
    let config = pd.config.clone();
    let peer = pd.peer;
    let prompt_tokens = req.prompt_tokens;
    let seed = req.seed;
    let session_id = req.session_id;
    let sender = Arc::clone(&pd.sender);
    let poison = Arc::clone(&pd.sender_poisoned);

    tokio::task::spawn_blocking(move || {
        // EAGER (re)connect, BEFORE the forward: resolve the decode
        // role's announcement + load its remote md now, so a receiver
        // that is down fails this handoff in seconds instead of after a
        // full prefill forward. A reconnecting sender (a previous ship
        // failed and dropped the sender) is granted a fresh EPOCH
        // GENERATION here — the receiver resets its sequencing state
        // when it sees it (engine v3 protocol).
        {
            let mut guard = sender.lock().unwrap();
            let connect = (|| -> Result<(), String> {
                if guard.is_none() {
                    *guard = Some(
                        NixlSender::new("pd_srv_tx", "pd_srv_rx", &MdExchange::tcp(peer))
                            .map_err(|e| format!("nixl sender: {e}"))?,
                    );
                }
                guard
                    .as_mut()
                    .expect("just initialized")
                    .connect()
                    .map_err(|e| format!("nixl sender connect: {e}"))
            })();
            if let Err(e) = connect {
                let prev = poison.lock().unwrap().take();
                *guard = None;
                let ctx = match prev {
                    Some(p) => format!(" (previous ship failure: {p})"),
                    None => String::new(),
                };
                return Err(format!(
                    "pd sender cannot reach the decode role's receiver: {e}{ctx} — \
                     verify the decode-role server (--pd-role decode) is up"
                ));
            }
            poison.lock().unwrap().take();
        }

        let mut session = InferenceSession::new(&config, TraceLevel::Off, seed);
        let logits = model.forward(&mut session, &prompt_tokens);
        let transfer = session.to_transfer_with_logits(logits);

        // Ship the session's KV DIRECTLY from the transfer's arrays
        // (round 15, the zero-extra-pass path): logical-block pages are
        // sliced in place and the sender serializes them straight into
        // its registered staging buffer. The wire bytes are IDENTICAL to
        // the round-4..14 shape (stage into a PagedKvCache, split into
        // owned ShippedPages, then serialize) — same page boundaries,
        // same order, same frames — but the per-request PagedKvCache
        // allocation, the append pass and the page-split clone pass are
        // GONE. The decode side still hydrates into a fresh
        // PagedKvCache with the block table as the absorption point
        // (the receiver is unchanged).
        let mut guard = sender.lock().unwrap();
        let ship = (|| -> Result<(), String> {
            if guard.is_none() {
                *guard = Some(
                    NixlSender::new("pd_srv_tx", "pd_srv_rx", &MdExchange::tcp(peer))
                        .map_err(|e| format!("nixl sender: {e}"))?,
                );
            }
            let tx = guard.as_mut().expect("just initialized");
            tx.send_header(&header_from_session(&transfer, PAGE_BLOCK_SIZE, session_id))
                .map_err(|e| format!("send header: {e}"))?;
            send_transfer_pages(tx, &transfer, PAGE_BLOCK_SIZE)
                .map_err(|e| format!("send pages: {e}"))?;
            tx.flush().map_err(|e| format!("flush: {e}"))?;
            Ok(())
        })();
        if let Err(e) = &ship {
            // round 16: a failed ship drops THIS sender (its sequencing
            // state is unreliable) — the NEXT handoff lazily reconnects
            // through a fresh epoch generation, which resets the decode
            // role's receiver. The failed handoff has already errored
            // end-to-end; the client retry re-ships.
            eprintln!(
                "[pd] sender failed mid-transfer: {e} — dropping it; the next handoff \
                 reconnects (fresh epoch generation resets the receiver)"
            );
            *guard = None;
            *poison.lock().unwrap() = Some(e.clone());
        }
        ship
    })
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("join: {e}")))?
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))?;

    Ok(Json(PdPrefillResponse {}))
}

/// Register a waiter, trigger the prefill handoff, and await hydration.
async fn hydrate_session(
    pd: &Arc<PdCoordinator>,
    token_ids: Vec<u32>,
    seed: u64,
) -> Result<PagedSession, (StatusCode, String)> {
    if !pd.hydrator_alive.load(Ordering::Relaxed) {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "pd hydrator is not running (sidecar setup failed?)".into(),
        ));
    }
    let budget = pd.hydration_timeout(token_ids.len());
    // fail FAST and LOUD when the budget cannot possibly cover the
    // request: the KV transfer alone (at the conservative floor rate)
    // already exceeds it. Better a clean immediate error naming the knob
    // than a hang that dies at the timeout.
    if budget < pd.transfer_floor(token_ids.len()) {
        let mib = pd.transfer_floor(token_ids.len()).as_secs_f64();
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            format!(
                "pd hydration budget {budget:?} cannot cover the KV transfer for a \
                 {}-token prompt (~{mib:.0}s at the conservative floor rate): raise \
                 --pd-hydration-timeout",
                token_ids.len()
            ),
        ));
    }
    let session_id = pd.next_session_id.fetch_add(1, Ordering::Relaxed);
    let (tx, rx) = tokio::sync::oneshot::channel();
    {
        let mut waiters = pd.waiters.lock().unwrap();
        if waiters.len() >= PD_MAX_SESSIONS {
            return Err((
                StatusCode::SERVICE_UNAVAILABLE,
                format!("pd concurrency cap reached ({PD_MAX_SESSIONS} in-flight hydrations)"),
            ));
        }
        waiters.insert(session_id, tx);
    }

    let trigger_body =
        serde_json::json!({ "prompt_tokens": token_ids, "seed": seed, "session_id": session_id });
    let peer = pd.peer;
    // the trigger's HTTP read spans the whole prefill forward + ship on
    // the worker — it gets the same derived budget as the waiter, plus a
    // small grace so the WAITER's clean timeout error (naming the knob)
    // always wins the race instead of a raw socket read error
    let mut trigger = tokio::task::spawn_blocking(move || {
        http_post_json(
            peer,
            "/tempura/v1/pd/prefill",
            &trigger_body.to_string(),
            budget + Duration::from_secs(5),
        )
    });

    let n_tokens = token_ids.len();
    // The budget bounds the WHOLE handoff (trigger + hydration): race the
    // trigger against the deadline — a hung worker must surface the
    // clean waiter-timeout error at the budget, not a raw read error at
    // budget+grace. A trigger that finishes in time still leaves the
    // REMAINING budget for the hydrator to deliver.
    let deadline = tokio::time::Instant::now() + budget;
    tokio::pin!(rx);
    let trigger_done = tokio::select! {
        res = &mut trigger => Some(res),
        _ = tokio::time::sleep_until(deadline) => None,
    };
    if let Some(res) = trigger_done {
        if let Err(e) =
            res.map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("join: {e}")))?
        {
            pd.waiters.lock().unwrap().remove(&session_id);
            return Err((StatusCode::INTERNAL_SERVER_ERROR, e));
        }
    } else {
        pd.waiters.lock().unwrap().remove(&session_id);
        return Err((
            StatusCode::GATEWAY_TIMEOUT,
            format!(
                "hydration timed out after {budget:?} (the prefill worker did not \
                 finish shipping KV for a {n_tokens}-token prompt): raise \
                 --pd-hydration-timeout if the prefill worker is slower than the \
                 derived budget assumes"
            ),
        ));
    }

    match tokio::time::timeout_at(deadline, &mut rx).await {
        Ok(Ok(Ok(t))) => Ok(t),
        Ok(Ok(Err(e))) => {
            pd.waiters.lock().unwrap().remove(&session_id);
            Err((StatusCode::INTERNAL_SERVER_ERROR, format!("hydrate: {e}")))
        }
        Ok(Err(_)) => {
            pd.waiters.lock().unwrap().remove(&session_id);
            Err((
                StatusCode::INTERNAL_SERVER_ERROR,
                "hydrator dropped the session".into(),
            ))
        }
        Err(_) => {
            pd.waiters.lock().unwrap().remove(&session_id);
            Err((
                StatusCode::GATEWAY_TIMEOUT,
                format!(
                    "hydration timed out after {budget:?} (the prefill worker did not \
                     finish shipping KV for a {n_tokens}-token prompt): raise \
                     --pd-hydration-timeout if the prefill worker is slower than the \
                     derived budget assumes"
                ),
            ))
        }
    }
}

/// A completion produced by the pd path: the plain JSON body or an SSE
/// stream (stream:true).
pub enum PdCompletion {
    Json(Json<CompletionResponse>),
    Stream(axum::response::Response),
}

/// Decode-role /v1/completions: hydrate the session the prefill worker
/// ships, decode, and return a normal completion response (streaming SSE
/// for stream:true -- the decode loop is local after hydration, so tokens
/// stream as they are produced).
pub async fn completions_pd(
    state: &AppState,
    pd: &Arc<PdCoordinator>,
    req: CompletionRequest,
    token_ids: Vec<u32>,
    params: SamplingParams,
) -> Result<PdCompletion, (StatusCode, String)> {
    if pd.role != PdRole::Decode {
        return Err((
            StatusCode::NOT_IMPLEMENTED,
            "this is a --pd-role prefill worker: send completion requests to \
             the decode worker's endpoint"
                .into(),
        ));
    }
    if req.n != 1 {
        return Err((
            StatusCode::NOT_IMPLEMENTED,
            "pd v1 supports n=1 only".into(),
        ));
    }
    if req.logprobs.is_some() {
        return Err((
            StatusCode::NOT_IMPLEMENTED,
            "pd v1 does not support logprobs".into(),
        ));
    }

    let tokenizer = state.tokenizer.as_ref().ok_or((
        StatusCode::SERVICE_UNAVAILABLE,
        "No tokenizer loaded".into(),
    ))?;
    let eos_token = tokenizer.eos_token_id();
    let seed = req.seed.unwrap_or(42);
    let max_tokens = req.max_tokens as usize;

    let paged = hydrate_session(pd, token_ids.clone(), seed).await?;

    if req.stream {
        let stop_sequences: Vec<String> = req.stop.map(|s| s.into_vec()).unwrap_or_default();
        let response = stream_decode_sse(
            Arc::clone(&pd.model),
            pd.config.clone(),
            paged,
            max_tokens,
            params,
            eos_token,
            stop_sequences,
            tokenizer.clone(),
            req.model.clone(),
            format!("cmpl-{}", uuid::Uuid::new_v4()),
            StreamChunkShape::TextCompletion,
            false,
        )
        .await;
        return Ok(PdCompletion::Stream(response));
    }

    let model = Arc::clone(&pd.model);
    let config = pd.config.clone();
    let generated = tokio::task::spawn_blocking(move || {
        decode_from_paged(&model, &config, paged, max_tokens, &params, eos_token)
    })
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("join: {e}")))?;

    let full_text = tokenizer
        .decode(&generated)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let stop_sequences: Vec<String> = req.stop.map(|s| s.into_vec()).unwrap_or_default();
    let (text, finish_reason) = crate::api::check_stop_sequences(&full_text, &stop_sequences);

    let prompt_tokens = token_ids.len() as u32;
    let completion_tokens = generated.len() as u32;
    Ok(PdCompletion::Json(Json(CompletionResponse {
        id: format!("cmpl-{}", uuid::Uuid::new_v4()),
        object: "text_completion".to_string(),
        created: 0,
        model: req.model,
        choices: vec![crate::api::CompletionChoice {
            index: 0,
            text: text.to_string(),
            finish_reason: finish_reason.to_string(),
            logprobs: None,
        }],
        usage: crate::api::Usage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
        },
    })))
}

#[derive(Clone, Copy, PartialEq)]
enum StreamChunkShape {
    TextCompletion,
    Chat,
}

/// Run the local decode on a blocking thread, forwarding each emitted
/// token to an SSE pump (prefix-delta text: each chunk carries the bytes
/// the new token added to the full-sequence decode, so the concatenated
/// stream equals the non-streaming completion text exactly).
async fn stream_decode_sse(
    model: Arc<CpuModel>,
    config: tempura_engine::ModelConfig,
    paged: PagedSession,
    max_tokens: usize,
    params: SamplingParams,
    eos_token: Option<u32>,
    stop_sequences: Vec<String>,
    tokenizer: std::sync::Arc<tempura_engine::tokenizer::Tokenizer>,
    model_name: String,
    request_id: String,
    shape: StreamChunkShape,
    expect_thinking: bool,
) -> axum::response::Response {
    use axum::response::sse::{Event, KeepAlive, Sse};
    use tokio_stream::wrappers::ReceiverStream;

    let (tok_tx, mut tok_rx) = tokio::sync::mpsc::channel::<u32>(16);
    let (ev_tx, ev_rx) = tokio::sync::mpsc::channel::<Result<Event, std::convert::Infallible>>(16);

    tokio::task::spawn_blocking(move || {
        decode_from_paged_sink(
            &model,
            &config,
            paged,
            max_tokens,
            &params,
            eos_token,
            &mut |t| {
                let _ = tok_tx.blocking_send(t);
            },
        );
    });

    tokio::spawn(async move {
        let mut generated: Vec<u32> = Vec::new();
        // prefix-delta assembly extracted to sse::PrefixDeltaAssembler
        // (E2d): each chunk carries the bytes the new token added to the
        // full-sequence decode, so the concatenated stream equals the
        // non-streaming completion text exactly.
        let mut delta_state = crate::sse::PrefixDeltaAssembler::new();
        // `stop` applies to the stream here too (issue #43: this loop
        // never consulted req.stop) -- same filter, same semantics as
        // the monolithic relay and the non-streaming paths.
        let mut stop_filter = crate::sse::StopSequenceFilter::new(stop_sequences);
        let mut thinking_filter = crate::thinking::ThinkingStreamFilter::new(expect_thinking);
        while let Some(t) = tok_rx.recv().await {
            generated.push(t);
            let text = tokenizer.decode(&generated).unwrap_or_default();
            let Some(delta) = delta_state.push(&text) else {
                continue;
            };
            if delta.is_empty() && !matches!(shape, StreamChunkShape::Chat) {
                continue;
            }
            // Chat mirrors the monolithic path: the think-boundary tags are
            // single SPECIAL tokens, so the filter must be fed per-token
            // keep-specials text — accumulated decode() strips them and the
            // boundary would never be seen.
            if matches!(shape, StreamChunkShape::Chat) {
                let token_text = tokenizer.decode_keep_special(&[t]).unwrap_or_default();
                let (reasoning_delta, content_delta) = match thinking_filter.feed(&token_text) {
                    crate::thinking::Delta::Reasoning(r) => (Some(r), None),
                    crate::thinking::Delta::Content(c) => (None, Some(c)),
                };
                let content_delta = match content_delta {
                    Some(c) => {
                        // `stop` applies to the content stream (where the
                        // non-streaming paths run check_stop_sequences)
                        let (out, fired) = stop_filter.feed(&c);
                        if fired && out.is_empty() {
                            break;
                        }
                        Some(out).filter(|s| !s.is_empty())
                    }
                    None => None,
                };
                let reasoning_delta = reasoning_delta.filter(|r| !r.is_empty());
                if reasoning_delta.is_none() && content_delta.is_none() {
                    continue;
                }
                let chunk = crate::sse::ChatCompletionChunk {
                    id: request_id.clone(),
                    object: "chat.completion.chunk".to_string(),
                    created: 0,
                    model: model_name.clone(),
                    choices: vec![crate::sse::ChunkChoice {
                        index: 0,
                        delta: crate::sse::ChunkDelta {
                            role: None,
                            content: content_delta,
                            reasoning_content: reasoning_delta,
                            tool_calls: None,
                        },
                        finish_reason: None,
                    }],
                    usage: None,
                };
                if ev_tx
                    .send(Ok(
                        Event::default().data(serde_json::to_string(&chunk).unwrap())
                    ))
                    .await
                    .is_err()
                {
                    break;
                }
                if stop_filter.matched() {
                    break;
                }
                continue;
            }
            let (out, fired) = stop_filter.feed(&delta);
            if out.is_empty() {
                if fired {
                    break;
                }
                continue;
            }
            let data = match shape {
                StreamChunkShape::TextCompletion => serde_json::json!({
                    "id": request_id,
                    "object": "text_completion.chunk",
                    "created": 0,
                    "model": model_name,
                    "choices": [{ "index": 0, "text": out, "finish_reason": null }],
                })
                .to_string(),
                // Chat is handled per-token above (keep-specials decode for
                // the thinking filter); only text completions reach here.
                StreamChunkShape::Chat => unreachable!("chat streamed above"),
            };
            if ev_tx.send(Ok(Event::default().data(data))).await.is_err() {
                break;
            }
            if stop_filter.matched() {
                break;
            }
        }
        // End of stream without a stop match: the held-back tails are
        // real content. A stop match truncates BEFORE this -- everything
        // still held is past the truncation point.
        if !stop_filter.matched() {
            if let crate::thinking::Delta::Content(c) = thinking_filter.finish() {
                if !c.is_empty() && matches!(shape, StreamChunkShape::Chat) {
                    // the flushed tail can still complete a stop sequence
                    let (out, _fired) = stop_filter.feed(&c);
                    if !out.is_empty() {
                        let chunk = crate::sse::ChatCompletionChunk {
                            id: request_id.clone(),
                            object: "chat.completion.chunk".to_string(),
                            created: 0,
                            model: model_name.clone(),
                            choices: vec![crate::sse::ChunkChoice {
                                index: 0,
                                delta: crate::sse::ChunkDelta {
                                    role: None,
                                    content: Some(out),
                                    reasoning_content: None,
                                    tool_calls: None,
                                },
                                finish_reason: None,
                            }],
                            usage: None,
                        };
                        let _ = ev_tx
                            .send(Ok(
                                Event::default().data(serde_json::to_string(&chunk).unwrap())
                            ))
                            .await;
                    }
                }
            }
            if !stop_filter.matched() {
                let held = stop_filter.finish();
                if !held.is_empty() {
                    match shape {
                        StreamChunkShape::Chat => {
                            let chunk = crate::sse::ChatCompletionChunk {
                                id: request_id.clone(),
                                object: "chat.completion.chunk".to_string(),
                                created: 0,
                                model: model_name.clone(),
                                choices: vec![crate::sse::ChunkChoice {
                                    index: 0,
                                    delta: crate::sse::ChunkDelta {
                                        role: None,
                                        content: Some(held),
                                        reasoning_content: None,
                                        tool_calls: None,
                                    },
                                    finish_reason: None,
                                }],
                                usage: None,
                            };
                            let _ = ev_tx
                                .send(Ok(
                                    Event::default().data(serde_json::to_string(&chunk).unwrap())
                                ))
                                .await;
                        }
                        StreamChunkShape::TextCompletion => {
                            let data = serde_json::json!({
                                "id": request_id,
                                "object": "text_completion.chunk",
                                "created": 0,
                                "model": model_name,
                                "choices": [{ "index": 0, "text": held, "finish_reason": null }],
                            })
                            .to_string();
                            let _ = ev_tx.send(Ok(Event::default().data(data))).await;
                        }
                    }
                }
            }
        }
        let finish = match shape {
            StreamChunkShape::TextCompletion => serde_json::json!({
                "id": request_id,
                "object": "text_completion.chunk",
                "created": 0,
                "model": model_name,
                "choices": [{ "index": 0, "text": "", "finish_reason": "stop" }],
            })
            .to_string(),
            StreamChunkShape::Chat => {
                let chunk = crate::sse::ChatCompletionChunk {
                    id: request_id.clone(),
                    object: "chat.completion.chunk".to_string(),
                    created: 0,
                    model: model_name.clone(),
                    choices: vec![crate::sse::ChunkChoice {
                        index: 0,
                        delta: crate::sse::ChunkDelta {
                            role: None,
                            content: None,
                            tool_calls: None,
                            reasoning_content: None,
                        },
                        finish_reason: Some("stop".to_string()),
                    }],
                    usage: None,
                };
                serde_json::to_string(&chunk).unwrap()
            }
        };
        let _ = ev_tx.send(Ok(Event::default().data(finish))).await;
        let _ = ev_tx.send(Ok(Event::default().data("[DONE]"))).await;
    });

    Sse::new(ReceiverStream::new(ev_rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

/// Decode-role /v1/chat/completions: the same hydrate+decode core as
/// [`completions_pd`] with the chat request/response (and streaming)
/// shapes. v1: n=1, no tools/logprobs/guided decoding.
pub async fn chat_completions_pd(
    state: &AppState,
    pd: &Arc<PdCoordinator>,
    req: crate::api::ChatCompletionRequest,
    token_ids: Vec<u32>,
    params: SamplingParams,
    expect_thinking: bool,
) -> Result<axum::response::Response, (StatusCode, String)> {
    if req.n != 1 {
        return Err((
            StatusCode::NOT_IMPLEMENTED,
            "pd v1 supports n=1 only".into(),
        ));
    }
    if req.logprobs.unwrap_or(false) {
        return Err((
            StatusCode::NOT_IMPLEMENTED,
            "pd v1 does not support logprobs".into(),
        ));
    }
    if req.tools.is_some() {
        return Err((
            StatusCode::NOT_IMPLEMENTED,
            "pd v1 does not support tools".into(),
        ));
    }

    let tokenizer = state.tokenizer.as_ref().ok_or((
        StatusCode::SERVICE_UNAVAILABLE,
        "No tokenizer loaded".into(),
    ))?;
    let eos_token = tokenizer.eos_token_id();
    let seed = req.seed.unwrap_or(42);
    let max_tokens = req.max_tokens as usize;

    let paged = hydrate_session(pd, token_ids.clone(), seed).await?;

    if req.stream {
        let stop_sequences: Vec<String> = req.stop.map(|s| s.into_vec()).unwrap_or_default();
        return Ok(stream_decode_sse(
            Arc::clone(&pd.model),
            pd.config.clone(),
            paged,
            max_tokens,
            params,
            eos_token,
            stop_sequences,
            tokenizer.clone(),
            req.model.clone(),
            format!("chatcmpl-{}", uuid::Uuid::new_v4()),
            StreamChunkShape::Chat,
            expect_thinking,
        )
        .await);
    }

    let model = Arc::clone(&pd.model);
    let config = pd.config.clone();
    let generated = tokio::task::spawn_blocking(move || {
        decode_from_paged(&model, &config, paged, max_tokens, &params, eos_token)
    })
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("join: {e}")))?;

    let full_text = tokenizer
        // keep-specials like the monolithic chat path (api.rs) and this
        // route's own stream loop (issue #43's class): chat renders
        // think-boundary/turn-end tags -- the skipping decode dropped
        // them and the SPM keep-special fix (2026-12-28c) exposed the
        // divergence in the pd-server-equivalence chat arm (gemma
        // mono "Paris\n<end_of_turn>" vs pd "Paris").
        .decode_keep_special(&generated)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let stop_sequences: Vec<String> = req.stop.map(|s| s.into_vec()).unwrap_or_default();
    let (reasoning, body) = crate::thinking::split_thinking(&full_text, expect_thinking);
    let (content, finish_reason) = crate::api::check_stop_sequences(&body, &stop_sequences);

    let prompt_tokens = token_ids.len() as u32;
    let completion_tokens = generated.len() as u32;
    Ok(axum::Json(crate::api::ChatCompletionResponse {
        id: format!("chatcmpl-{}", uuid::Uuid::new_v4()),
        object: "chat.completion".to_string(),
        created: 0,
        model: req.model,
        system_fingerprint: format!("tempura-{}", env!("CARGO_PKG_VERSION")),
        choices: vec![crate::api::ChatChoice {
            index: 0,
            message: crate::api::ChatMessage {
                role: "assistant".to_string(),
                content: Some(content.to_string()),
                reasoning_content: reasoning,
                tool_calls: None,
                tool_call_id: None,
            },
            finish_reason: finish_reason.to_string(),
            logprobs: None,
        }],
        usage: crate::api::Usage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
        },
    })
    .into_response())
}

/// Decode from a hydrated session, replicating `TransformerModel::generate`
/// after the prefill forward (greedy: argmax, matching generate's greedy
/// tail; sampled: the sampler chain over the transfer's rng). `on_token`
/// fires per EMITTED token (the eos break happens before emission, same
/// as generate).
pub fn decode_with_session(
    model: &CpuModel,
    mut session: InferenceSession,
    last_logits: Vec<f32>,
    max_new_tokens: usize,
    params: &SamplingParams,
    eos_token: Option<u32>,
    on_token: &mut dyn FnMut(u32),
) -> Vec<u32> {
    let greedy = params.temperature == 0.0
        && params.presence_penalty == 0.0
        && params.frequency_penalty == 0.0;

    let first_token = if greedy {
        argmax(&last_logits)
    } else {
        let mut probs = vec![0.0f32; last_logits.len()];
        model
            .pipeline
            .sampler
            .apply(&last_logits, &mut probs, params)
            .unwrap();
        let rng_ref: Option<&mut dyn rand::RngCore> = if params.temperature == 0.0 {
            None
        } else {
            Some(&mut session.rng)
        };
        model.pipeline.sampler.sample_token(&probs, rng_ref)
    };
    let mut generated = vec![first_token];
    on_token(first_token);

    for _ in 1..max_new_tokens {
        if eos_token == Some(*generated.last().unwrap()) {
            break;
        }
        let last_tok = *generated.last().unwrap();
        let token = if greedy {
            let logits = model.forward(&mut session, &[last_tok]);
            argmax(&logits)
        } else {
            let mut logits = model.forward(&mut session, &[last_tok]);
            params.apply_penalties(&mut logits, &generated);
            let mut probs = vec![0.0f32; logits.len()];
            model
                .pipeline
                .sampler
                .apply(&logits, &mut probs, params)
                .unwrap();
            let rng_ref: Option<&mut dyn rand::RngCore> = if params.temperature == 0.0 {
                None
            } else {
                Some(&mut session.rng)
            };
            model.pipeline.sampler.sample_token(&probs, rng_ref)
        };
        generated.push(token);
        on_token(token);
    }
    generated
}

/// Paged-resident decode (branch pd-paged-decode): the hydrated
/// PagedSession becomes the session's KV store DIRECTLY — the quantized
/// forward's paged arm consumes the pool and NO contiguous
/// materialization (into_transfer) ever runs.
pub fn decode_from_paged_sink(
    model: &CpuModel,
    config: &tempura_engine::ModelConfig,
    paged: PagedSession,
    max_new_tokens: usize,
    params: &SamplingParams,
    eos_token: Option<u32>,
    on_token: &mut dyn FnMut(u32),
) -> Vec<u32> {
    let last_logits = paged.last_logits.clone();
    let session = InferenceSession::from_paged_session(paged, config, TraceLevel::Off);
    decode_with_session(
        model,
        session,
        last_logits,
        max_new_tokens,
        params,
        eos_token,
        on_token,
    )
}

/// Contiguous decode from a hydrated transfer (the loopback/assembler
/// arms and the unit tests; the production paged arms use
/// [`decode_from_paged_sink`]).
pub fn decode_from_transfer_sink(
    model: &CpuModel,
    config: &tempura_engine::ModelConfig,
    transfer: SessionTransfer,
    max_new_tokens: usize,
    params: &SamplingParams,
    eos_token: Option<u32>,
    on_token: &mut dyn FnMut(u32),
) -> Vec<u32> {
    let last_logits = transfer.last_logits.clone();
    let session = InferenceSession::from_transfer(transfer, config, TraceLevel::Off);
    decode_with_session(
        model,
        session,
        last_logits,
        max_new_tokens,
        params,
        eos_token,
        on_token,
    )
}

/// Non-streaming convenience wrapper over [`decode_from_paged_sink`].
pub fn decode_from_paged(
    model: &CpuModel,
    config: &tempura_engine::ModelConfig,
    paged: PagedSession,
    max_new_tokens: usize,
    params: &SamplingParams,
    eos_token: Option<u32>,
) -> Vec<u32> {
    decode_from_paged_sink(
        model,
        config,
        paged,
        max_new_tokens,
        params,
        eos_token,
        &mut |_| {},
    )
}

/// Non-streaming convenience wrapper over [`decode_from_transfer_sink`].
pub fn decode_from_transfer(
    model: &CpuModel,
    config: &tempura_engine::ModelConfig,
    transfer: SessionTransfer,
    max_new_tokens: usize,
    params: &SamplingParams,
    eos_token: Option<u32>,
) -> Vec<u32> {
    decode_from_transfer_sink(
        model,
        config,
        transfer,
        max_new_tokens,
        params,
        eos_token,
        &mut |_| {},
    )
}

fn http_post_json(
    addr: SocketAddr,
    path: &str,
    body: &str,
    read_timeout: Duration,
) -> Result<(), String> {
    use std::io::{Read, Write};
    let mut stream = std::net::TcpStream::connect_timeout(&addr, Duration::from_secs(10))
        .map_err(|e| format!("connect prefill worker {addr}: {e}"))?;
    stream
        .set_read_timeout(Some(read_timeout))
        .map_err(|e| e.to_string())?;
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("write: {e}"))?;
    let mut resp = String::new();
    stream
        .read_to_string(&mut resp)
        .map_err(|e| format!("read: {e}"))?;
    let status = resp.lines().next().unwrap_or_default().to_string();
    if !status.contains(" 200 ") && !status.ends_with(" 200") {
        // surface the worker's error body (its clean failure messages —
        // e.g. the poisoned-sender restart instruction — must reach the
        // decode role's client, not die at the status line)
        let body = resp
            .split_once("\r\n\r\n")
            .map(|(_, b)| b)
            .unwrap_or_default();
        let snippet: String = body.chars().take(300).collect();
        return Err(format!("prefill trigger failed: {status} {snippet}"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};
    use std::collections::HashMap;
    use tempura_engine::config::ModelConfig;
    use tempura_engine::loader::{LoadError, WeightLoader};
    use tempura_engine::pipeline::KernelPipeline;
    use tempura_engine::TransformerModel;

    const PROMPT: &[u32] = &[1, 2, 3];

    struct DeterministicWeightLoader {
        tensors: HashMap<String, Vec<f32>>,
    }

    impl DeterministicWeightLoader {
        fn from_config(config: &ModelConfig, seed: u64) -> Self {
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

    impl WeightLoader for DeterministicWeightLoader {
        fn load_tensor(&self, name: &str) -> Result<Vec<f32>, LoadError> {
            self.tensors
                .get(name)
                .cloned()
                .ok_or_else(|| LoadError::MissingTensor(name.to_string()))
        }

        fn tensor_names(&self) -> Vec<String> {
            self.tensors.keys().cloned().collect()
        }
    }

    fn build_model() -> (ModelConfig, CpuModel) {
        let config = ModelConfig::tiny_test();
        let mut model = TransformerModel::new(config.clone(), KernelPipeline::cpu_verified());
        let loader = DeterministicWeightLoader::from_config(&config, 42);
        model.load_weights(&loader).unwrap();
        (config, model)
    }

    fn params() -> SamplingParams {
        SamplingParams {
            temperature: 0.0,
            top_k: 50,
            top_p: 1.0,
            ..SamplingParams::default()
        }
    }

    #[test]
    fn decode_from_transfer_matches_generate_greedy() {
        let (config, model) = build_model();
        let mut session = InferenceSession::new(&config, TraceLevel::Off, 42);
        let expected = model.generate(&mut session, PROMPT, 5, &params(), None);

        let mut session = InferenceSession::new(&config, TraceLevel::Off, 42);
        let logits = model.forward(&mut session, PROMPT);
        let transfer = session.to_transfer_with_logits(logits);
        let got = decode_from_transfer(&model, &config, transfer, 5, &params(), None);

        assert_eq!(expected, got);
    }

    #[test]
    fn decode_from_transfer_matches_generate_sampled() {
        let (config, model) = build_model();
        let mut params = params();
        params.temperature = 0.8;
        let mut session = InferenceSession::new(&config, TraceLevel::Off, 7);
        let expected = model.generate(&mut session, PROMPT, 5, &params, None);

        let mut session = InferenceSession::new(&config, TraceLevel::Off, 7);
        let logits = model.forward(&mut session, PROMPT);
        let transfer = session.to_transfer_with_logits(logits);
        let got = decode_from_transfer(&model, &config, transfer, 5, &params, None);

        assert_eq!(expected, got);
    }

    #[test]
    fn decode_from_transfer_sink_emits_tokens_in_order() {
        let (config, model) = build_model();
        let mut session = InferenceSession::new(&config, TraceLevel::Off, 42);
        let logits = model.forward(&mut session, PROMPT);
        let transfer = session.to_transfer_with_logits(logits);

        let expected = decode_from_transfer(&model, &config, transfer.clone(), 5, &params(), None);
        let mut streamed = Vec::new();
        let got =
            decode_from_transfer_sink(&model, &config, transfer, 5, &params(), None, &mut |t| {
                streamed.push(t)
            });
        assert_eq!(expected, got);
        assert_eq!(
            expected, streamed,
            "the sink must see every emitted token in order"
        );
    }

    #[test]
    fn role_parses() {
        assert_eq!(PdRole::parse("prefill"), Some(PdRole::Prefill));
        assert_eq!(PdRole::parse("decode"), Some(PdRole::Decode));
        assert_eq!(PdRole::parse("monolith"), None);
    }

    fn demo_pd(override_timeout: Option<Duration>) -> Arc<PdCoordinator> {
        let (config, model) = build_model();
        Arc::new(PdCoordinator::new(
            PdRole::Decode,
            "127.0.0.1:1".parse().unwrap(),
            "127.0.0.1:2".parse().unwrap(),
            Arc::new(model),
            config,
            override_timeout,
            false,
        ))
    }

    #[test]
    fn hydration_timeout_derives_from_prompt_size() {
        let pd = demo_pd(None);
        // the floor always applies
        assert!(pd.hydration_timeout(1) >= HYDRATION_TIMEOUT_FLOOR);
        // grows with the prompt (compute allowance + wire estimate)
        let big = pd.hydration_timeout(4096);
        assert!(big > pd.hydration_timeout(16));
        // the UPDATE 12 hard limit: a 2795-token prompt whose mono
        // prefill took ~259 s must derive a budget well above it (250
        // ms/token alone gives ~699 s)
        assert!(pd.hydration_timeout(2795).as_secs() >= 800);
        // a pinned override wins outright
        let pd = demo_pd(Some(Duration::from_secs(7)));
        assert_eq!(pd.hydration_timeout(100_000), Duration::from_secs(7));
    }

    #[test]
    fn hydration_fail_fast_when_budget_below_transfer_floor() {
        // a pinned tiny budget vs a prompt whose KV transfer ALONE (at
        // the conservative floor rate) exceeds it: the request can never
        // succeed and must fail fast rather than hang
        let pd = demo_pd(Some(Duration::from_secs(1)));
        let tokens = 1_000_000;
        assert!(pd.transfer_floor(tokens) > Duration::from_secs(1));
        assert!(pd.hydration_timeout(tokens) < pd.transfer_floor(tokens));
        // with the derived default the budget always covers the floor
        let pd = demo_pd(None);
        assert!(pd.hydration_timeout(tokens) >= pd.transfer_floor(tokens));
    }

    /// The wire shape the router tests ship: 2 layers, 3 kv heads,
    /// head_dim 4, seq 10, block 4 (3 blocks per layer, last partial).
    fn demo_transfer(seed: u64) -> tempura_engine::session::SessionTransfer {
        let num_layers = 2;
        let num_kv_heads = 3;
        let head_dim = 4;
        let seq_len = 10;
        let stride = num_kv_heads * head_dim;
        let off = (seed * 10_000) as usize;
        let mut k_data = Vec::new();
        let mut v_data = Vec::new();
        for layer in 0..num_layers {
            k_data.push(
                (0..seq_len * stride)
                    .map(|i| (i + layer * 100 + off) as f32)
                    .collect(),
            );
            v_data.push(
                (0..seq_len * stride)
                    .map(|i| -((i + layer * 100 + off) as f32))
                    .collect(),
            );
        }
        tempura_engine::session::SessionTransfer {
            cache: tempura_engine::kv_cache::KvCacheTransfer {
                k_data,
                v_data,
                seq_len,
                num_layers,
                num_kv_heads,
                head_dim,
            },
            position: 10,
            seed,
            last_logits: vec![0.25, -0.5, 1.5],
            extra: None,
        }
    }

    /// Drive the hydrator's routing state directly (no endpoint): session
    /// B completes, session A's flush is CORRUPT mid-stream (parse error
    /// + partial events), session C completes after — only A's waiter
    /// fails, B and C hydrate normally, and A's poisoned tail is
    /// swallowed.
    #[test]
    fn hydrator_router_isolates_corrupt_session() {
        use tempura_engine::net_transfer::{
            header_from_session, session_to_pages, Arrived, MultiSessionAssembler,
            PagedPageAssembler, TransferError,
        };

        let pd = demo_pd(None);
        let mut router = HydratorRouter::new(64, 64);
        let mut multi: MultiSessionAssembler<PagedPageAssembler> = MultiSessionAssembler::new();

        let mut rxs = Vec::new();
        for sid in 1..=3u64 {
            let (tx, rx) = tokio::sync::oneshot::channel();
            pd.waiters.lock().unwrap().insert(sid, tx);
            rxs.push(rx);
        }

        let events_for = |sid: u64, seed: u64| -> Vec<Arrived> {
            let t = demo_transfer(seed);
            let mut evs = vec![Arrived::Header(header_from_session(&t, 4, sid))];
            evs.extend(session_to_pages(&t, 4).into_iter().map(Arrived::Page));
            evs
        };

        // session B (sid 1) completes normally
        router.on_events(&pd, &mut multi, events_for(1, 11));
        assert!(multi.session_count() == 0, "B was taken on hydration");

        // session A (sid 2): the flush hits a malformed frame — poll
        // errors, then delivers the pre-corruption prefix (header + one
        // page). Only A's waiter must fail.
        router.on_error(&pd, &mut multi, TransferError::BadPage);
        let t_a = demo_transfer(22);
        let a_pages = session_to_pages(&t_a, 4);
        let mut prefix = vec![Arrived::Header(header_from_session(&t_a, 4, 2))];
        prefix.push(Arrived::Page(a_pages[0].clone()));
        router.on_events(&pd, &mut multi, prefix);
        assert!(router.failed.contains(&2));

        // A's poisoned tail (pages after the bad frame) is swallowed —
        // no error, no effect on the router state
        router.on_events(&pd, &mut multi, vec![Arrived::Page(a_pages[1].clone())]);

        // session C (sid 3) completes normally AFTER the corruption
        router.on_events(&pd, &mut multi, events_for(3, 33));

        let b = rxs.remove(0).blocking_recv().unwrap().unwrap();
        assert_eq!(b.cache.seq_len, 10);
        let a = rxs.remove(0).blocking_recv().unwrap();
        assert!(
            a.unwrap_err().contains("corrupt"),
            "A's waiter must fail with the corrupt-stream message"
        );
        let c = rxs.remove(0).blocking_recv().unwrap().unwrap();
        assert_eq!(c.cache.seq_len, 10);
    }

    /// A page-level assembler error (a foreign page inside session A's
    /// flush) is attributed to A and fails only A's waiter; the hydrator
    /// keeps routing.
    #[test]
    fn hydrator_router_isolates_rejected_page() {
        use tempura_engine::net_transfer::{
            header_from_session, session_to_pages, Arrived, MultiSessionAssembler, PageId,
            PagedPageAssembler, ShippedPage,
        };

        let pd = demo_pd(None);
        let mut router = HydratorRouter::new(64, 64);
        let mut multi: MultiSessionAssembler<PagedPageAssembler> = MultiSessionAssembler::new();

        let mut rxs = Vec::new();
        for sid in 1..=2u64 {
            let (tx, rx) = tokio::sync::oneshot::channel();
            pd.waiters.lock().unwrap().insert(sid, tx);
            rxs.push(rx);
        }

        // session A (sid 1): header + a FOREIGN page (layer out of the
        // announced shape) — UnexpectedPage, attributed to A
        let t = demo_transfer(5);
        router.on_events(
            &pd,
            &mut multi,
            vec![
                Arrived::Header(header_from_session(&t, 4, 1)),
                Arrived::Page(ShippedPage {
                    id: PageId { layer: 9, block: 0 },
                    valid_tokens: 4,
                    k: vec![0.0; 48],
                    v: vec![0.0; 48],
                }),
            ],
        );
        assert!(router.failed.contains(&1));

        // session B (sid 2) still completes
        let t_b = demo_transfer(6);
        let mut evs = vec![Arrived::Header(header_from_session(&t_b, 4, 2))];
        evs.extend(session_to_pages(&t_b, 4).into_iter().map(Arrived::Page));
        router.on_events(&pd, &mut multi, evs);

        let a = rxs.remove(0).blocking_recv().unwrap();
        assert!(
            a.unwrap_err().contains("malformed transfer"),
            "A's waiter must fail with the per-session message"
        );
        let b = rxs.remove(0).blocking_recv().unwrap().unwrap();
        assert_eq!(b.cache.seq_len, 10);
    }

    /// Infra-level backend errors remain global (fail every waiter) —
    /// the receiver itself is unhealthy.
    #[test]
    fn hydrator_router_backend_error_fails_all() {
        use tempura_engine::net_transfer::{MultiSessionAssembler, PagedPageAssembler};

        let pd = demo_pd(None);
        let mut router = HydratorRouter::new(64, 64);
        let mut multi: MultiSessionAssembler<PagedPageAssembler> = MultiSessionAssembler::new();

        let mut rxs = Vec::new();
        for sid in 1..=2u64 {
            let (tx, rx) = tokio::sync::oneshot::channel();
            pd.waiters.lock().unwrap().insert(sid, tx);
            rxs.push(rx);
        }
        router.on_error(&pd, &mut multi, TransferError::Backend("agent died".into()));
        for rx in rxs {
            assert!(rx.blocking_recv().unwrap().is_err());
        }
        assert!(pd.waiters.lock().unwrap().is_empty());
    }

    /// The waiter-timeout path (a prefill worker that never finishes):
    /// a BLACKHOLE worker accepts the trigger and never answers — the
    /// request passes the transfer-floor fast check (small prompt), then
    /// the waiter fires at the pinned budget with the clean message
    /// naming --pd-hydration-timeout.
    #[tokio::test]
    async fn hydration_waiter_timeout_names_the_knob() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        // hold every accepted connection open (never respond)
        std::thread::spawn(move || {
            for _ in 0..4 {
                if let Ok((_c, _)) = listener.accept() {
                    std::thread::sleep(Duration::from_secs(30));
                }
            }
        });

        let pd = demo_pd(Some(Duration::from_millis(300)));
        pd.hydrator_alive.store(true, Ordering::Relaxed);
        // rebuild with the blackhole as the prefill peer
        let (config, model) = build_model();
        let pd = Arc::new(PdCoordinator::new(
            PdRole::Decode,
            addr,
            "127.0.0.1:2".parse().unwrap(),
            Arc::new(model),
            config,
            Some(Duration::from_millis(300)),
            false,
        ));
        pd.hydrator_alive.store(true, Ordering::Relaxed);

        let (code, msg) = tokio::time::timeout(
            Duration::from_secs(10),
            hydrate_session(&pd, vec![1, 2, 3], 42),
        )
        .await
        .expect("hydrate_session must return at the budget, not hang")
        .expect_err("the blackhole worker can never hydrate");
        assert_eq!(code, StatusCode::GATEWAY_TIMEOUT);
        assert!(msg.contains("--pd-hydration-timeout"), "got: {msg}");
        assert!(msg.contains("timed out"), "got: {msg}");
        assert!(
            pd.waiters.lock().unwrap().is_empty(),
            "the timed-out waiter must be removed"
        );
    }

    /// The fail-fast path fires BEFORE any trigger is sent: a budget
    /// below the prompt's transfer floor errors immediately, naming the
    /// knob, without contacting the (unreachable) peer.
    #[tokio::test]
    async fn hydration_fail_fast_before_any_trigger() {
        let pd = demo_pd(Some(Duration::from_millis(1)));
        pd.hydrator_alive.store(true, Ordering::Relaxed);
        let tokens: Vec<u32> = vec![7; 1_000_000];
        let t0 = std::time::Instant::now();
        let (code, msg) = hydrate_session(&pd, tokens, 42)
            .await
            .expect_err("the budget cannot cover the transfer floor");
        assert!(t0.elapsed() < Duration::from_secs(5), "must fail fast");
        assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE);
        assert!(msg.contains("--pd-hydration-timeout"), "got: {msg}");
        assert!(msg.contains("cannot cover the KV transfer"), "got: {msg}");
        assert!(pd.waiters.lock().unwrap().is_empty());
    }
}
