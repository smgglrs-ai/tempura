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
//! - A failed flush poisons the prefill role's sender (v2 backend limit):
//!   MdExchange::Tcp serves the receiver's metadata exactly once, so the
//!   sender cannot be re-created against the same receiver — the prefill
//!   server must be restarted after a mid-transfer failure.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::extract::{State, Json};
use axum::http::StatusCode;
use axum::response::IntoResponse;
use serde::{Deserialize, Serialize};
use tempura_engine::model::argmax;
use tempura_engine::kv_cache::PagedKvCache;
use tempura_engine::net_transfer::{
    header_from_paged, paged_to_pages, MultiSessionAssembler, PagedPageAssembler,
    TransferEndpoint,
};
use tempura_engine::nixl_backend::{MdExchange, NixlReceiver, NixlSender};
use tempura_engine::session::{InferenceSession, SessionTransfer};
use tempura_engine::trace::TraceLevel;
use tempura_kernels::sampling::SamplingParams;
use tempura_kernels::Sampler;

use crate::api::{CompletionRequest, CompletionResponse};
use crate::{AppState, CpuModel};

const PAGE_BLOCK_SIZE: usize = 4;
const HYDRATION_TIMEOUT: Duration = Duration::from_secs(120);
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
    pub waiters: Mutex<HashMap<u64, tokio::sync::oneshot::Sender<Result<SessionTransfer, String>>>>,
    /// decode role: set once the hydrator thread's NIXL receiver is up;
    /// requests on a decode role whose hydrator failed to start (e.g. the
    /// sidecar port is taken) fail fast instead of waiting out the
    /// hydration timeout.
    pub hydrator_alive: std::sync::atomic::AtomicBool,
    /// prefill role: the single persistent sender (one sender per
    /// receiver, the v2 backend limit). Created lazily on the first
    /// handoff; a failed flush poisons it (see module docs).
    pub sender: Arc<Mutex<Option<NixlSender>>>,
}

impl PdCoordinator {
    pub fn new(
        role: PdRole,
        peer: SocketAddr,
        sidecar: SocketAddr,
        model: Arc<CpuModel>,
        config: tempura_engine::ModelConfig,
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
        }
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
/// PagedSession is materialized to the contiguous SessionTransfer the CPU
/// decode worker consumes (v1 shape; paged-resident decode is the recorded
/// follow-up). Runs on a plain thread (NixlReceiver::new blocks in accept
/// and poll is synchronous — never on the async runtime).
pub fn run_hydrator(pd: Arc<PdCoordinator>) {
    // Set at thread start, cleared only on setup failure: the flag means
    // "the hydrator exists", NOT "the sidecar accepted a sender yet" --
    // NixlReceiver::new blocks in accept until the first sender connects.
    pd.hydrator_alive.store(true, Ordering::Relaxed);
    let arena_bytes = tempura_engine::nixl_backend::model_arena_bytes(&pd.config);
    eprintln!(
        "[pd] hydrator: model-derived NIXL arena {arena_bytes} B ({:.1} MiB slots)",
        arena_bytes as f64 / 2.0 / (1 << 20) as f64
    );
    let receiver = match NixlReceiver::new_sized("pd_srv_rx", &MdExchange::tcp(pd.sidecar), arena_bytes) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("[pd] hydrator: NIXL receiver setup failed: {e}");
            pd.hydrator_alive.store(false, Ordering::Relaxed);
            return;
        }
    };
    let mut receiver = receiver;
    let total_pages = paged_total_pages(&pd.config);
    let max_seq_len = pd.config.max_seq_len;
    let mut multi: MultiSessionAssembler<PagedPageAssembler> = MultiSessionAssembler::new();
    loop {
        match receiver.poll() {
            Ok(events) => {
                for ev in events {
                    let res = multi.apply_with(ev, |h| {
                        PagedPageAssembler::new(h, total_pages, max_seq_len)
                    });
                    match res {
                        Ok(Some(sid)) => match multi.take_session(sid) {
                            Some(asm) => deliver(
                                &pd,
                                sid,
                                asm.into_paged()
                                    .map(|s| s.into_transfer())
                                    .map_err(|e| e.to_string()),
                            ),
                            None => {
                                eprintln!("[pd] hydrator: session {sid} vanished before take")
                            }
                        },
                        Ok(None) => {}
                        Err(e) => {
                            eprintln!("[pd] hydrator: routing error: {e}");
                            fail_all(&pd, e.to_string());
                            multi = MultiSessionAssembler::new();
                        }
                    }
                }
            }
            Err(e) => {
                eprintln!("[pd] hydrator: backend error: {e}");
                fail_all(&pd, e.to_string());
                multi = MultiSessionAssembler::new();
            }
        }
        // drop sessions whose request timed out or failed elsewhere
        multi.retain_active(|sid| pd.waiters.lock().unwrap().contains_key(&sid));
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn deliver(pd: &Arc<PdCoordinator>, sid: u64, assembled: Result<SessionTransfer, String>) {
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

    let model = Arc::clone(&pd.model);
    let config = pd.config.clone();
    let peer = pd.peer;
    let prompt_tokens = req.prompt_tokens;
    let seed = req.seed;
    let session_id = req.session_id;
    let sender = Arc::clone(&pd.sender);

    tokio::task::spawn_blocking(move || {
        let mut session = InferenceSession::new(&config, TraceLevel::Off, seed);
        let logits = model.forward(&mut session, &prompt_tokens);
        let transfer = session.to_transfer_with_logits(logits);

        // stage the session into a real PagedKvCache and ship it via the
        // paged path (the round-4 production p24 protocol): the wire bytes
        // are ShippedPages of logical blocks, the decode side hydrates into
        // a fresh PagedKvCache with the block table as the absorption point.
        let mut paged = PagedKvCache::new(&config, paged_total_pages(&config), PAGE_BLOCK_SIZE);
        for layer in 0..transfer.cache.num_layers {
            paged.append_kv(
                layer,
                &transfer.cache.k_data[layer],
                &transfer.cache.v_data[layer],
                transfer.cache.seq_len,
            );
        }
        paged.advance(transfer.cache.seq_len);

        let mut guard = sender.lock().unwrap();
        if guard.is_none() {
            *guard = Some(
                NixlSender::new("pd_srv_tx", "pd_srv_rx", &MdExchange::tcp(peer))
                    .map_err(|e| format!("nixl sender: {e}"))?,
            );
        }
        let tx = guard.as_mut().expect("just initialized");
        tx.send_header(&header_from_paged(
            &paged,
            transfer.position,
            transfer.seed,
            transfer.last_logits.clone(),
            session_id,
        ))
        .map_err(|e| format!("send header: {e}"))?;
        tx.send_pages(paged_to_pages(&paged))
            .map_err(|e| format!("send pages: {e}"))?;
        tx.flush().map_err(|e| format!("flush: {e}"))?;
        Ok::<(), String>(())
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
) -> Result<SessionTransfer, (StatusCode, String)> {
    if !pd.hydrator_alive.load(Ordering::Relaxed) {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "pd hydrator is not running (sidecar setup failed?)".into(),
        ));
    }
    let session_id = pd.next_session_id.fetch_add(1, Ordering::Relaxed);
    let (tx, rx) = tokio::sync::oneshot::channel();
    {
        let mut waiters = pd.waiters.lock().unwrap();
        if waiters.len() >= PD_MAX_SESSIONS {
            return Err((
                StatusCode::SERVICE_UNAVAILABLE,
                format!(
                    "pd concurrency cap reached ({PD_MAX_SESSIONS} in-flight hydrations)"
                ),
            ));
        }
        waiters.insert(session_id, tx);
    }

    let trigger_body =
        serde_json::json!({ "prompt_tokens": token_ids, "seed": seed, "session_id": session_id });
    let peer = pd.peer;
    let trigger = tokio::task::spawn_blocking(move || {
        http_post_json(peer, "/tempura/v1/pd/prefill", &trigger_body.to_string())
    });
    if let Err(e) = trigger
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("join: {e}")))?
    {
        pd.waiters.lock().unwrap().remove(&session_id);
        return Err((StatusCode::INTERNAL_SERVER_ERROR, e));
    }

    match tokio::time::timeout(HYDRATION_TIMEOUT, rx).await {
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
            Err((StatusCode::GATEWAY_TIMEOUT, "hydration timed out".into()))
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
        return Err((StatusCode::NOT_IMPLEMENTED, "pd v1 supports n=1 only".into()));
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

    let transfer = hydrate_session(pd, token_ids.clone(), seed).await?;

    if req.stream {
        let response = stream_decode_sse(
            Arc::clone(&pd.model),
            pd.config.clone(),
            transfer,
            max_tokens,
            params,
            eos_token,
            tokenizer.clone(),
            req.model.clone(),
            format!("cmpl-{}", uuid::Uuid::new_v4()),
            StreamChunkShape::TextCompletion,
        )
        .await;
        return Ok(PdCompletion::Stream(response));
    }

    let model = Arc::clone(&pd.model);
    let config = pd.config.clone();
    let generated = tokio::task::spawn_blocking(move || {
        decode_from_transfer(&model, &config, transfer, max_tokens, &params, eos_token)
    })
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("join: {e}")))?;

    let full_text = tokenizer.decode(&generated).map_err(|e| {
        (StatusCode::INTERNAL_SERVER_ERROR, e.to_string())
    })?;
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
    transfer: SessionTransfer,
    max_tokens: usize,
    params: SamplingParams,
    eos_token: Option<u32>,
    tokenizer: std::sync::Arc<tempura_engine::tokenizer::Tokenizer>,
    model_name: String,
    request_id: String,
    shape: StreamChunkShape,
) -> axum::response::Response {
    use axum::response::sse::{Event, KeepAlive, Sse};
    use tokio_stream::wrappers::ReceiverStream;

    let (tok_tx, mut tok_rx) = tokio::sync::mpsc::channel::<u32>(16);
    let (ev_tx, ev_rx) =
        tokio::sync::mpsc::channel::<Result<Event, std::convert::Infallible>>(16);

    tokio::task::spawn_blocking(move || {
        decode_from_transfer_sink(
            &model,
            &config,
            transfer,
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
        let mut prev_text = String::new();
        while let Some(t) = tok_rx.recv().await {
            generated.push(t);
            let text = tokenizer.decode(&generated).unwrap_or_default();
            if !text.starts_with(&prev_text) {
                continue;
            }
            let delta = text[prev_text.len()..].to_string();
            prev_text = text;
            if delta.is_empty() {
                continue;
            }
            let data = match shape {
                StreamChunkShape::TextCompletion => serde_json::json!({
                    "id": request_id,
                    "object": "text_completion.chunk",
                    "created": 0,
                    "model": model_name,
                    "choices": [{ "index": 0, "text": delta, "finish_reason": null }],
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
                                content: Some(delta.to_string()),
                                tool_calls: None,
                            },
                            finish_reason: None,
                        }],
                        usage: None,
                    };
                    serde_json::to_string(&chunk).unwrap()
                }
            };
            if ev_tx.send(Ok(Event::default().data(data))).await.is_err() {
                break;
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
) -> Result<axum::response::Response, (StatusCode, String)> {
    if req.n != 1 {
        return Err((StatusCode::NOT_IMPLEMENTED, "pd v1 supports n=1 only".into()));
    }
    if req.logprobs.unwrap_or(false) {
        return Err((
            StatusCode::NOT_IMPLEMENTED,
            "pd v1 does not support logprobs".into(),
        ));
    }
    if req.tools.is_some() {
        return Err((StatusCode::NOT_IMPLEMENTED, "pd v1 does not support tools".into()));
    }

    let tokenizer = state.tokenizer.as_ref().ok_or((
        StatusCode::SERVICE_UNAVAILABLE,
        "No tokenizer loaded".into(),
    ))?;
    let eos_token = tokenizer.eos_token_id();
    let seed = req.seed.unwrap_or(42);
    let max_tokens = req.max_tokens as usize;

    let transfer = hydrate_session(pd, token_ids.clone(), seed).await?;

    if req.stream {
        return Ok(stream_decode_sse(
            Arc::clone(&pd.model),
            pd.config.clone(),
            transfer,
            max_tokens,
            params,
            eos_token,
            tokenizer.clone(),
            req.model.clone(),
            format!("chatcmpl-{}", uuid::Uuid::new_v4()),
            StreamChunkShape::Chat,
        )
        .await);
    }

    let model = Arc::clone(&pd.model);
    let config = pd.config.clone();
    let generated = tokio::task::spawn_blocking(move || {
        decode_from_transfer(&model, &config, transfer, max_tokens, &params, eos_token)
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
                content: Some(text.to_string()),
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

/// Decode from a hydrated transfer, replicating `TransformerModel::generate`
/// after the prefill forward (greedy: argmax, matching generate's greedy
/// tail; sampled: the sampler chain over the transfer's rng). `on_token`
/// fires per EMITTED token (the eos break happens before emission, same
/// as generate).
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
    let mut session = InferenceSession::from_transfer(transfer, config, TraceLevel::Off);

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

fn http_post_json(addr: SocketAddr, path: &str, body: &str) -> Result<(), String> {
    use std::io::{Read, Write};
    let mut stream = std::net::TcpStream::connect_timeout(&addr, Duration::from_secs(10))
        .map_err(|e| format!("connect prefill worker {addr}: {e}"))?;
    stream
        .set_read_timeout(Some(HYDRATION_TIMEOUT))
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
        return Err(format!("prefill trigger failed: {status}"));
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
            let mut rand_vec =
                |size: usize| -> Vec<f32> { (0..size).map(|_| rng.random_range(-0.1..0.1)).collect() };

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
                tensors.insert(format!("{prefix}.self_attn.q_proj.weight"), rand_vec(q_dim * h));
                tensors.insert(format!("{prefix}.self_attn.k_proj.weight"), rand_vec(kv_dim * h));
                tensors.insert(format!("{prefix}.self_attn.v_proj.weight"), rand_vec(kv_dim * h));
                tensors.insert(format!("{prefix}.self_attn.o_proj.weight"), rand_vec(h * q_dim));
                tensors.insert(format!("{prefix}.mlp.gate_proj.weight"), rand_vec(inter * h));
                tensors.insert(format!("{prefix}.mlp.up_proj.weight"), rand_vec(inter * h));
                tensors.insert(format!("{prefix}.mlp.down_proj.weight"), rand_vec(h * inter));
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

        let expected =
            decode_from_transfer(&model, &config, transfer.clone(), 5, &params(), None);
        let mut streamed = Vec::new();
        let got = decode_from_transfer_sink(
            &model,
            &config,
            transfer,
            5,
            &params(),
            None,
            &mut |t| streamed.push(t),
        );
        assert_eq!(expected, got);
        assert_eq!(expected, streamed, "the sink must see every emitted token in order");
    }

    #[test]
    fn role_parses() {
        assert_eq!(PdRole::parse("prefill"), Some(PdRole::Prefill));
        assert_eq!(PdRole::parse("decode"), Some(PdRole::Decode));
        assert_eq!(PdRole::parse("monolith"), None);
    }
}
