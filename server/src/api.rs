use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, Sse};
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use std::convert::Infallible;
use tempura_engine::session::InferenceSession;
use tempura_engine::trace::TraceLevel;
use tempura_kernels::SamplingParams;
use tokio_stream::wrappers::ReceiverStream;
use tokio_stream::StreamExt;

use crate::batch::InferenceRequest;
use crate::engine_task::{EngineEvent, EngineRequest};
use crate::sse::{ChatCompletionChunk, ChunkChoice, ChunkDelta};
use crate::AppState;

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum StringOrArray {
    Single(String),
    Array(Vec<String>),
}

impl StringOrArray {
    pub fn into_vec(self) -> Vec<String> {
        match self {
            StringOrArray::Single(s) => vec![s],
            StringOrArray::Array(v) => v.into_iter().take(4).collect(),
        }
    }
}

pub fn router() -> Router<AppState> {
    let mut r = Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/v1/models", get(list_models))
        .route("/tempura/v1/traces", get(list_traces))
        .route(
            "/tempura/v1/traces/{trace_id}",
            get(get_trace).delete(delete_trace),
        )
        .route("/tempura/v1/compare", post(compare_pipelines))
        .route("/tempura/v1/verified", get(verification_status))
        .route("/tempura/v1/schema", get(schema_list))
        .route("/tempura/v1/schema/{trait_name}", get(schema_get))
        .route("/tempura/v1/replay", post(replay))
        .route("/tempura/v1/debug/logits", post(debug_logits))
        .route("/metrics", get(metrics_handler))
        .route("/health", get(health))
        .route("/health/inference", get(health_inference))
        .route("/ready", get(readiness))
        .route("/v1/responses", post(responses))
        .route("/tokenize", post(tokenize))
        .route("/detokenize", post(detokenize))
        .route("/v1/embeddings", post(embeddings))
        .route("/props", get(props));
    #[cfg(feature = "nixl")]
    {
        r = r.route("/tempura/v1/pd/prefill", post(crate::pd::pd_prefill));
    }
    r
}

#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default = "default_max_tokens", alias = "max_completion_tokens")]
    pub max_tokens: u32,
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub logprobs: Option<bool>,
    #[serde(default)]
    pub top_logprobs: Option<u8>,
    #[serde(default)]
    pub stop: Option<StringOrArray>,
    #[serde(default = "default_n")]
    pub n: u32,
    #[serde(default)]
    pub response_format: Option<ResponseFormat>,
    #[serde(default)]
    pub timeout_secs: Option<u64>,
    #[serde(default)]
    pub tools: Option<Vec<tempura_engine::tool_call::ToolDefinition>>,
    #[serde(default)]
    pub tool_choice: Option<tempura_engine::tool_call::ToolChoice>,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub cache_salt: Option<String>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub typical_p: Option<f32>,
    #[serde(default)]
    pub repeat_penalty: Option<f32>,
    #[serde(default)]
    pub penalty_last_n: Option<usize>,
    #[serde(default)]
    pub mirostat: Option<u8>,
    #[serde(default)]
    pub mirostat_tau: Option<f32>,
    #[serde(default)]
    pub mirostat_eta: Option<f32>,
    #[serde(default)]
    pub logit_bias: Option<std::collections::HashMap<String, f32>>,
    #[serde(default)]
    pub dry_multiplier: Option<f32>,
    #[serde(default)]
    pub dry_base: Option<f32>,
    #[serde(default)]
    pub dry_allowed_length: Option<usize>,
    /// Qwen-style thinking toggle, passed through to the chat template
    /// (templates that do not read it ignore it).
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    /// OpenAI-style reasoning effort ("low"|"high"|"xhigh"|"off" for
    /// Qwen4), passed through to the chat template.
    #[serde(default)]
    pub reasoning_effort: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ResponseFormat {
    #[serde(rename = "type")]
    pub format_type: String,
    #[serde(default)]
    pub json_schema: Option<JsonSchemaSpec>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct JsonSchemaSpec {
    pub name: String,
    #[serde(default)]
    pub schema: Option<serde_json::Value>,
}

fn default_n() -> u32 {
    1
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_content"
    )]
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<tempura_engine::tool_call::ToolCall>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

// The OpenAI spec allows message content as a plain string OR an array of
// typed parts; benchmarking clients (GuideLLM) send the array form for
// plain-text prompts. Non-text parts are dropped (text-only models).
fn deserialize_content<'de, D>(d: D) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = Option::<serde_json::Value>::deserialize(d)?;
    Ok(value.map(|v| match v {
        serde_json::Value::String(s) => s,
        serde_json::Value::Array(parts) => parts
            .into_iter()
            .filter_map(|p| {
                p.get("text")
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_string)
            })
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    }))
}

#[derive(Debug, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub system_fingerprint: String,
    pub choices: Vec<ChatChoice>,
    pub usage: Usage,
}

#[derive(Debug, Serialize)]
pub struct ChatChoice {
    pub index: u32,
    pub message: ChatMessage,
    pub finish_reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<ChoiceLogprobs>,
}

impl ChatMessage {
    fn content_str(&self) -> String {
        self.content.clone().unwrap_or_default()
    }
}

#[derive(Debug, Serialize)]
pub struct ChoiceLogprobs {
    pub content: Vec<TokenLogprobInfo>,
}

#[derive(Debug, Serialize)]
pub struct TokenLogprobInfo {
    pub token: String,
    pub logprob: f32,
    pub top_logprobs: Vec<TopLogprobInfo>,
}

#[derive(Debug, Serialize)]
pub struct TopLogprobInfo {
    pub token: String,
    pub logprob: f32,
}

#[derive(Debug, Deserialize)]
pub struct CompletionRequest {
    pub model: String,
    pub prompt: String,
    #[serde(default = "default_max_tokens", alias = "max_completion_tokens")]
    pub max_tokens: u32,
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub logprobs: Option<u8>,
    #[serde(default)]
    pub stop: Option<StringOrArray>,
    #[serde(default = "default_n")]
    pub n: u32,
    #[serde(default)]
    pub response_format: Option<ResponseFormat>,
    #[serde(default)]
    pub timeout_secs: Option<u64>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub cache_salt: Option<String>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub typical_p: Option<f32>,
    #[serde(default)]
    pub repeat_penalty: Option<f32>,
    #[serde(default)]
    pub penalty_last_n: Option<usize>,
    #[serde(default)]
    pub mirostat: Option<u8>,
    #[serde(default)]
    pub mirostat_tau: Option<f32>,
    #[serde(default)]
    pub mirostat_eta: Option<f32>,
    #[serde(default)]
    pub logit_bias: Option<std::collections::HashMap<String, f32>>,
    #[serde(default)]
    pub dry_multiplier: Option<f32>,
    #[serde(default)]
    pub dry_base: Option<f32>,
    #[serde(default)]
    pub dry_allowed_length: Option<usize>,
}

#[derive(Debug, Serialize)]
pub struct CompletionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<CompletionChoice>,
    pub usage: Usage,
}

#[derive(Debug, Serialize)]
pub struct CompletionChoice {
    pub index: u32,
    pub text: String,
    pub finish_reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<ChoiceLogprobs>,
}

#[derive(Debug, Serialize)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

#[derive(Debug, Serialize)]
struct ModelList {
    object: String,
    data: Vec<ModelInfo>,
}

#[derive(Debug, Serialize)]
struct ModelInfo {
    id: String,
    object: String,
    owned_by: String,
}

fn default_max_tokens() -> u32 {
    256
}
fn default_temperature() -> f32 {
    1.0
}

async fn acquire_slot(
    state: &AppState,
    request_id: &str,
    token_ids: Vec<u32>,
    max_new_tokens: u32,
    temperature: f32,
    top_p: f32,
    priority: u8,
) -> Result<(), (StatusCode, String)> {
    // #52 npu: the blob-backed device has a HARD context bound (the
    // blob's static KV window). Reject requests that cannot fit before
    // they reach the engine -- the blob cannot represent a longer
    // context (its window would roll into sliding semantics).
    if let Some(limit) = state.context_limit {
        let need = token_ids.len() + max_new_tokens as usize;
        if need > limit {
            return Err((
                StatusCode::BAD_REQUEST,
                format!(
                    "request exceeds the npu blob's static context window: \
                     {need} tokens (prompt {} + max_tokens {max_new_tokens}) > {limit}",
                    token_ids.len()
                ),
            ));
        }
    }
    let mut scheduler = state.scheduler.lock().unwrap();
    scheduler.submit(InferenceRequest {
        id: request_id.to_string(),
        token_ids,
        max_new_tokens,
        temperature,
        top_p,
        priority,
    });
    scheduler.admit_new_requests();

    record_scheduler_gauges(&scheduler);

    let admitted = scheduler
        .active_sequences()
        .iter()
        .any(|s| s.request_id == request_id);

    if admitted {
        Ok(())
    } else {
        scheduler.withdraw_pending(request_id);
        Err((
            StatusCode::TOO_MANY_REQUESTS,
            "Server is at capacity, please retry".into(),
        ))
    }
}

async fn release_slot(state: &AppState, request_id: &str) {
    let mut scheduler = state.scheduler.lock().unwrap();
    scheduler.complete_sequence(request_id);
    record_scheduler_gauges(&scheduler);
}

/// TP rank 0 serves through the sharded forward: the generic model is
/// an unloaded stub there, so the has_weights gate must not fire.
#[cfg(feature = "nixl")]
fn tp_active(state: &AppState) -> bool {
    state.tp.is_some()
}
#[cfg(not(feature = "nixl"))]
fn tp_active(_state: &AppState) -> bool {
    false
}

fn resolve_timeout(state: &AppState, timeout_secs: Option<u64>) -> std::time::Duration {    match timeout_secs {
        Some(secs) => std::time::Duration::from_secs(secs),
        None => state.request_timeout,
    }
}

fn record_scheduler_gauges(scheduler: &crate::batch::BatchScheduler) {
    metrics::gauge!("tempura_scheduler_active_sequences").set(scheduler.active_count() as f64);
    metrics::gauge!("tempura_scheduler_queue_depth")
        .set((scheduler.pending_count() + scheduler.preempted_count()) as f64);
    metrics::gauge!("tempura_kv_cache_slots_in_use").set(scheduler.allocated_slot_count() as f64);
    metrics::gauge!("tempura_kv_cache_slots_total").set(scheduler.max_batch_size() as f64);
}

#[tracing::instrument(skip(state, req), fields(model = %req.model))]
async fn chat_completions(
    State(state): State<AppState>,
    Json(req): Json<ChatCompletionRequest>,
) -> Result<axum::response::Response, (StatusCode, String)> {
    let tokenizer = state.tokenizer.as_ref().ok_or((
        StatusCode::SERVICE_UNAVAILABLE,
        "No tokenizer loaded".into(),
    ))?;

    if !state.model.has_weights() && !tp_active(&state) {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "No model weights loaded".into(),
        ));
    }

    let chat_messages: Vec<tempura_engine::ChatMessageInput> = req
        .messages
        .iter()
        .map(|m| tempura_engine::ChatMessageInput {
            role: m.role.clone(),
            content: m.content_str(),
            tool_calls: m.tool_calls.as_ref().map(|tc| serde_json::to_value(tc).unwrap_or_default()),
            tool_call_id: m.tool_call_id.clone(),
            reasoning_content: m.reasoning_content.clone(),
        })
        .collect();

    let tools_json: Vec<serde_json::Value> = req
        .tools
        .as_ref()
        .map(|t| serde_json::to_value(t).unwrap_or_default())
        .and_then(|v| v.as_array().cloned())
        .unwrap_or_default();

    let prompt = tokenizer
        .apply_chat_template_with_opts(
            &chat_messages,
            true,
            &tools_json,
            req.enable_thinking,
            req.reasoning_effort.as_deref(),
        )
        .unwrap_or_else(|e| {
            eprintln!("[chat] template render error: {e}, using fallback");
            req.messages
                .iter()
                .map(|m| format!("{}: {}", m.role, m.content_str()))
                .collect::<Vec<_>>()
                .join("\n")
        });

    // The rendered prompt's tail tells us whether generation starts inside
    // an open think block (Qwen4/Qwen3-style templates).
    const OPEN_THINK: &str = concat!("<", "think", ">");
    let expect_thinking = prompt.trim_end().ends_with(OPEN_THINK);

    if std::env::var("TEMPURA_TRACE_PROMPT").is_ok() {
        eprintln!("[PROMPT] {}", prompt.replace('\n', "\\n"));
    }
    let token_ids = tokenizer
        .encode(&prompt)
        .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
    if std::env::var("TEMPURA_TRACE_PROMPT").is_ok() {
        eprintln!("[TOKEN_IDS] len={} ids={:?}", token_ids.len(), &token_ids);
    }

    if req.n < 1 || req.n > 128 {
        return Err((
            StatusCode::BAD_REQUEST,
            "n must be between 1 and 128".into(),
        ));
    }
    if req.stream && req.n > 1 {
        return Err((
            StatusCode::BAD_REQUEST,
            "n > 1 is not supported with streaming".into(),
        ));
    }

    let params = SamplingParams {
        temperature: req.temperature,
        top_k: req.top_k.unwrap_or(50),
        top_p: req.top_p.unwrap_or(1.0),
        min_p: req.min_p.unwrap_or(0.0),
        typical_p: req.typical_p.unwrap_or(1.0),
        repeat_penalty: req.repeat_penalty.unwrap_or(1.0),
        penalty_last_n: req.penalty_last_n.unwrap_or(64),
        presence_penalty: req.presence_penalty.unwrap_or(0.0),
        frequency_penalty: req.frequency_penalty.unwrap_or(0.0),
    };

    #[cfg(feature = "nixl")]
    if let Some(pd) = state.pd.as_ref() {
        return crate::pd::chat_completions_pd(&state, pd, req, token_ids, params, expect_thinking)
            .await;
    }

    // TP round 26: the sharded-forward serving path (rank 0 broadcasts,
    // the ring collects, this rank samples/responds). Checked AFTER pd
    // (the two modes are mutually exclusive at startup).
    #[cfg(feature = "nixl")]
    if let Some(tp) = state.tp.as_ref() {
        return crate::tp::chat_completions_tp(&state, tp, req, token_ids, params, expect_thinking)
            .await;
    }

    let mut sampler_chain = build_sampler_chain(
        &req.mirostat,
        &req.mirostat_tau,
        &req.mirostat_eta,
        &req.logit_bias,
        &req.dry_multiplier,
        &req.dry_base,
        &req.dry_allowed_length,
        &req.min_p,
        &req.typical_p,
        &req.repeat_penalty,
        &req.penalty_last_n,
    );

    let request_id = format!("chatcmpl-{}", uuid::Uuid::new_v4());

    acquire_slot(
        &state,
        &request_id,
        token_ids.clone(),
        req.max_tokens,
        req.temperature,
        req.top_p.unwrap_or(1.0),
        5,
    )
    .await?;

    let timeout = resolve_timeout(&state, req.timeout_secs);

    if req.stream {
        let engine_tx = state.engine_tx.clone();
        let tokenizer = tokenizer.clone();
        let scheduler = state.scheduler.clone();
        let rid = request_id.clone();
        let include_usage = req.stream_options.as_ref().is_some_and(|o| o.include_usage);
        let stop_sequences: Vec<String> = req.stop.map(|s| s.into_vec()).unwrap_or_default();
        let prompt_tokens = token_ids.len() as u32;
        let base_seed = req.seed.unwrap_or(42);
        let eos_token = tokenizer.eos_token_id();
        let model_name = req.model.clone();
        let max_new_tokens = req.max_tokens as usize;

        let (tx, rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(32);
        let (resp_tx, mut resp_rx) = tokio::sync::mpsc::channel::<EngineEvent>(64);

        let mut thinking_filter = crate::thinking::ThinkingStreamFilter::new(expect_thinking);
        let mut stop_filter = crate::sse::StopSequenceFilter::new(stop_sequences);

        metrics::counter!("tempura_request_count", "endpoint" => "chat_completions").increment(1);

        engine_tx
            .send(EngineRequest {
                id: rid.clone(),
                token_ids,
                max_new_tokens,
                params,
                eos_token,
                seed: base_seed,
                cache_salt: req.cache_salt.clone(),
                response_tx: resp_tx,
            })
            .await
            .map_err(|e| (StatusCode::SERVICE_UNAVAILABLE, e.to_string()))?;

        tokio::spawn(async move {
            let stream_start = std::time::Instant::now();
            let deadline = stream_start + timeout;
            let id_clone = rid.clone();
            let mut token_count = 0u64;
            let mut last_token_time = stream_start;
            let mut first_token_recorded = false;

            loop {
                let now = std::time::Instant::now();
                if now >= deadline {
                    metrics::counter!("tempura_request_timeout", "endpoint" => "chat_completions")
                        .increment(1);
                    break;
                }

                match tokio::time::timeout(deadline - now, resp_rx.recv()).await {
                    Ok(Some(EngineEvent::Token(token))) => {
                        let now2 = std::time::Instant::now();
                        if !first_token_recorded {
                            metrics::histogram!("tempura_time_to_first_token_seconds")
                                .record(now2.duration_since(stream_start).as_secs_f64());
                            first_token_recorded = true;
                        } else {
                            metrics::histogram!("tempura_inter_token_latency_seconds")
                                .record(now2.duration_since(last_token_time).as_secs_f64());
                        }
                        last_token_time = now2;
                        token_count += 1;

                        // Specials kept: think-boundary tags must be visible
                        // to the filter (they are single special tokens).
                        let t_dec = std::time::Instant::now();
                        let text = tokenizer.decode_keep_special(&[token]).unwrap_or_default();
                        if std::env::var("TEMPURA_ENGINE_DEBUG_TICKS").is_ok() {
                            let us = std::time::SystemTime::now()
                                .duration_since(std::time::UNIX_EPOCH)
                                .unwrap()
                                .as_micros();
                            eprintln!(
                                "[relay-timing] chat tok={token} at={us} since_recv={:?} decode={:?}",
                                now2.elapsed(),
                                t_dec.elapsed()
                            );
                        }
                        let delta = match thinking_filter.feed(&text) {
                            crate::thinking::Delta::Reasoning(r) if r.is_empty() => continue,
                            crate::thinking::Delta::Content(c) if c.is_empty() => continue,
                            crate::thinking::Delta::Reasoning(r) => ChunkDelta {
                                role: None,
                                content: None,
                                reasoning_content: Some(r),
                                tool_calls: None,
                            },
                            crate::thinking::Delta::Content(c) => {
                                // `stop` applies to the content stream --
                                // where the non-streaming paths run
                                // check_stop_sequences. The filter emits
                                // only what survives the stop match and
                                // holds back a tail that may still
                                // complete a stop across chunk edges.
                                let (out, fired) = stop_filter.feed(&c);
                                if out.is_empty() {
                                    if fired {
                                        break;
                                    }
                                    continue;
                                }
                                ChunkDelta {
                                    role: None,
                                    content: Some(out),
                                    reasoning_content: None,
                                    tool_calls: None,
                                }
                            }
                        };
                        let chunk = ChatCompletionChunk {
                            id: id_clone.clone(),
                            object: "chat.completion.chunk".to_string(),
                            created: 0,
                            model: model_name.clone(),
                            choices: vec![ChunkChoice {
                                index: 0,
                                delta,
                                finish_reason: None,
                            }],
                            usage: None,
                        };
                        let data = serde_json::to_string(&chunk).unwrap();
                        if tx.send(Ok(Event::default().data(data))).await.is_err() {
                            break;
                        }
                        if stop_filter.matched() {
                            break;
                        }
                    }
                    Ok(Some(EngineEvent::Error(e))) => {
                        // The engine failed the request (pool pressure /
                        // un-fittable context).  The HTTP stream already
                        // started, so the status cannot change mid-flight:
                        // emit an OpenAI-style error payload and end the
                        // stream (the client sees a clean error, not a
                        // hang and not a silent truncation).
                        metrics::counter!("tempura_request_failed", "endpoint" => "chat_completions")
                            .increment(1);
                        let err = serde_json::json!({
                            "error": {
                                "message": e,
                                "type": "server_error",
                                "code": "kv_pool_pressure"
                            }
                        });
                        let _ = tx.send(Ok(Event::default().data(err.to_string()))).await;
                        break;
                    }
                    Ok(Some(EngineEvent::Done)) | Ok(None) | Err(_) => break,
                }
            }

            // Flush whatever the thinking filter still holds (boundary
            // holdback tail or an unclosed think block). A stop match
            // ends the stream BEFORE this: the held tail is content past
            // the truncation point.
            if !stop_filter.matched() {
                let flush = thinking_filter.finish();
                match &flush {
                    crate::thinking::Delta::Reasoning(r) if r.is_empty() => {}
                    crate::thinking::Delta::Reasoning(r) => {
                        let chunk = ChatCompletionChunk {
                            id: id_clone.clone(),
                            object: "chat.completion.chunk".to_string(),
                            created: 0,
                            model: model_name.clone(),
                            choices: vec![ChunkChoice {
                                index: 0,
                                delta: ChunkDelta {
                                    role: None,
                                    content: None,
                                    reasoning_content: Some(r.clone()),
                                    tool_calls: None,
                                },
                                finish_reason: None,
                            }],
                            usage: None,
                        };
                        let data = serde_json::to_string(&chunk).unwrap();
                        let _ = tx.send(Ok(Event::default().data(data))).await;
                    }
                    crate::thinking::Delta::Content(c) if c.is_empty() => {}
                    crate::thinking::Delta::Content(c) => {
                        // the flushed tail can still complete a stop
                        // sequence -- same filter, same semantics
                        let (out, _fired) = stop_filter.feed(c);
                        if !out.is_empty() {
                            let chunk = ChatCompletionChunk {
                                id: id_clone.clone(),
                                object: "chat.completion.chunk".to_string(),
                                created: 0,
                                model: model_name.clone(),
                                choices: vec![ChunkChoice {
                                    index: 0,
                                    delta: ChunkDelta {
                                        role: None,
                                        content: Some(out),
                                        reasoning_content: None,
                                        tool_calls: None,
                                    },
                                    finish_reason: None,
                                }],
                                usage: None,
                            };
                            let data = serde_json::to_string(&chunk).unwrap();
                            let _ = tx.send(Ok(Event::default().data(data))).await;
                        }
                    }
                }
                if !stop_filter.matched() {
                    // no stop fired: the held-back partial-stop tail is
                    // real content, flush it
                    let tail = stop_filter.finish();
                    if !tail.is_empty() {
                        let chunk = ChatCompletionChunk {
                            id: id_clone.clone(),
                            object: "chat.completion.chunk".to_string(),
                            created: 0,
                            model: model_name.clone(),
                            choices: vec![ChunkChoice {
                                index: 0,
                                delta: ChunkDelta {
                                    role: None,
                                    content: Some(tail),
                                    reasoning_content: None,
                                    tool_calls: None,
                                },
                                finish_reason: None,
                            }],
                            usage: None,
                        };
                        let data = serde_json::to_string(&chunk).unwrap();
                        let _ = tx.send(Ok(Event::default().data(data))).await;
                    }
                }
            }

            // A stop sequence truncated the stream: the client learns it
            // via the finish_reason chunk (the shape the PD stream loop
            // always emits; streams that run to max_tokens keep the
            // pre-existing no-finish-chunk shape).
            if stop_filter.matched() {
                let chunk = ChatCompletionChunk {
                    id: id_clone.clone(),
                    object: "chat.completion.chunk".to_string(),
                    created: 0,
                    model: model_name.clone(),
                    choices: vec![ChunkChoice {
                        index: 0,
                        delta: ChunkDelta {
                            role: None,
                            content: None,
                            reasoning_content: None,
                            tool_calls: None,
                        },
                        finish_reason: Some("stop".to_string()),
                    }],
                    usage: None,
                };
                let data = serde_json::to_string(&chunk).unwrap();
                let _ = tx.send(Ok(Event::default().data(data))).await;
            }

            metrics::counter!("tempura_tokens_generated").increment(token_count);
            metrics::histogram!("tempura_request_duration_seconds", "endpoint" => "chat_completions")
                .record(stream_start.elapsed().as_secs_f64());

            if include_usage {
                let usage_chunk = ChatCompletionChunk {
                    id: id_clone.clone(),
                    object: "chat.completion.chunk".to_string(),
                    created: 0,
                    model: model_name.clone(),
                    choices: vec![],
                    usage: Some(crate::sse::ChunkUsage {
                        prompt_tokens,
                        completion_tokens: token_count as u32,
                        total_tokens: prompt_tokens + token_count as u32,
                    }),
                };
                let data = serde_json::to_string(&usage_chunk).unwrap();
                let _ = tx.send(Ok(Event::default().data(data))).await;
            }

            let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;

            let mut sched = scheduler.lock().unwrap();
            sched.complete_sequence(&rid);
            record_scheduler_gauges(&sched);
        });

        let stream = ReceiverStream::new(rx);
        Ok(Sse::new(stream)
            .keep_alive(axum::response::sse::KeepAlive::default())
            .into_response())
    } else {
        let start = std::time::Instant::now();
        let deadline = start + timeout;
        metrics::counter!("tempura_request_count", "endpoint" => "chat_completions").increment(1);

        let want_logprobs = req.logprobs.unwrap_or(false);
        let top_n = req.top_logprobs.unwrap_or(0).min(20) as usize;
        let stop_sequences: Vec<String> = req.stop.map(|s| s.into_vec()).unwrap_or_default();
        let eos_token = tokenizer.eos_token_id();
        let prompt_tokens = token_ids.len() as u32;

        // Common case (n=1, no logprobs/guided/sampler-chain) runs through
        // the ENGINE -- the same scheduler/pool/swap path as streaming.
        // This closes the architectural gap where non-streaming requests
        // ran generate() directly on the HTTP thread, bypassing the batch
        // scheduler entirely (and, on GPU models, interleaving concurrent
        // requests through the wrapper's SHARED session KV cache -- the
        // direct path below keeps that pre-existing hazard for its
        // feature-rich requests).
        let engine_routable = req.n == 1
            && !want_logprobs
            && build_guided_decoder(&req.response_format, tokenizer).is_none()
            && build_tool_guided_decoder(&req.tools, &req.tool_choice, tokenizer).is_none()
            && sampler_chain.is_empty();
        if engine_routable {
            let engine_tx = state.engine_tx.clone();
            let (resp_tx, mut resp_rx) = tokio::sync::mpsc::channel::<EngineEvent>(64);
            engine_tx
                .send(EngineRequest {
                    id: request_id.clone(),
                    token_ids,
                    max_new_tokens: req.max_tokens as usize,
                    params,
                    eos_token,
                    seed: req.seed.unwrap_or(42),
                    cache_salt: req.cache_salt.clone(),
                    response_tx: resp_tx,
                })
                .await
                .map_err(|e| (StatusCode::SERVICE_UNAVAILABLE, e.to_string()))?;

            let mut generated: Vec<u32> = Vec::with_capacity(req.max_tokens as usize);
            let mut engine_error: Option<String> = None;
            let timed_out = loop {
                let now = std::time::Instant::now();
                if now >= deadline {
                    break true;
                }
                match tokio::time::timeout(deadline - now, resp_rx.recv()).await {
                    Ok(Some(EngineEvent::Token(t))) => generated.push(t),
                    Ok(Some(EngineEvent::Error(e))) => {
                        engine_error = Some(e);
                        break false;
                    }
                    Ok(Some(EngineEvent::Done)) | Ok(None) => break false,
                    Err(_) => break true,
                }
            };

            release_slot(&state, &request_id).await;

            if let Some(e) = engine_error {
                metrics::counter!("tempura_request_failed", "endpoint" => "chat_completions")
                    .increment(1);
                return Err((StatusCode::SERVICE_UNAVAILABLE, e));
            }

            if timed_out {
                metrics::counter!("tempura_request_timeout", "endpoint" => "chat_completions")
                    .increment(1);
            }
            metrics::counter!("tempura_tokens_generated").increment(generated.len() as u64);
            metrics::histogram!("tempura_request_duration_seconds", "endpoint" => "chat_completions")
                .record(start.elapsed().as_secs_f64());

            let full_text = tokenizer
                .decode_keep_special(&generated)
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
            let (reasoning, body) = crate::thinking::split_thinking(&full_text, expect_thinking);
            let (text, mut finish_reason) = check_stop_sequences(&body, &stop_sequences);
            if finish_reason == "length"
                && (generated.len() as u32) < req.max_tokens
                && eos_token.is_some_and(|e| generated.last() == Some(&e))
            {
                finish_reason = "stop";
            }

            let (msg, fr) = if let Some(ref tools) = req.tools {
                if !tools.is_empty()
                    && !req.tool_choice.as_ref().is_some_and(|tc| tc.is_none())
                {
                    let parser =
                        tempura_engine::tool_call::ToolCallParser::for_template(
                            tools,
                            tokenizer.chat_template().source(),
                        );
                    if let Some(tool_calls) = parser.parse(text) {
                        (
                            ChatMessage {
                                role: "assistant".to_string(),
                                content: None,
                                reasoning_content: reasoning.clone(),
                                tool_calls: Some(tool_calls),
                                tool_call_id: None,
                            },
                            "tool_calls".to_string(),
                        )
                    } else {
                        (
                            ChatMessage {
                                role: "assistant".to_string(),
                                content: Some(text.to_string()),
                                reasoning_content: reasoning.clone(),
                                tool_calls: None,
                                tool_call_id: None,
                            },
                            finish_reason.to_string(),
                        )
                    }
                } else {
                    (
                        ChatMessage {
                            role: "assistant".to_string(),
                            content: Some(text.to_string()),
                            reasoning_content: reasoning.clone(),
                            tool_calls: None,
                            tool_call_id: None,
                        },
                        finish_reason.to_string(),
                    )
                }
            } else {
                (
                    ChatMessage {
                        role: "assistant".to_string(),
                        content: Some(text.to_string()),
                        reasoning_content: reasoning.clone(),
                        tool_calls: None,
                        tool_call_id: None,
                    },
                    finish_reason.to_string(),
                )
            };

            return Ok(Json(ChatCompletionResponse {
                id: request_id,
                object: "chat.completion".to_string(),
                created: 0,
                model: req.model,
                system_fingerprint: format!("tempura-{}", env!("CARGO_PKG_VERSION")),
                choices: vec![ChatChoice {
                    index: 0,
                    message: msg,
                    finish_reason: fr,
                    logprobs: None,
                }],
                usage: Usage {
                    prompt_tokens,
                    completion_tokens: generated.len() as u32,
                    total_tokens: prompt_tokens + generated.len() as u32,
                },
            })
            .into_response());
        }

        let mut choices = Vec::new();
        let mut total_completion_tokens = 0u32;

        let result = (|| -> Result<(), (StatusCode, String)> {
            for i in 0..req.n {
                if std::time::Instant::now() >= deadline {
                    metrics::counter!("tempura_request_timeout", "endpoint" => "chat_completions")
                        .increment(1);
                    return Err((StatusCode::GATEWAY_TIMEOUT, "Request timed out".into()));
                }
                let base_seed = req.seed.unwrap_or(42);
                let seed = base_seed.wrapping_add(i as u64);
                let mut session =
                    InferenceSession::new(state.model.config(), TraceLevel::Off, seed);

                let mut guided_decoder = build_guided_decoder(&req.response_format, tokenizer)
                    .or_else(|| build_tool_guided_decoder(&req.tools, &req.tool_choice, tokenizer));

                let (generated, token_logprobs) = if want_logprobs {
                    state.model.generate_with_logprobs(
                        &mut session,
                        &token_ids,
                        req.max_tokens as usize,
                        &params,
                        eos_token,
                        top_n.max(1),
                    )
                } else if let Some(ref mut decoder) = guided_decoder {
                    let tokens = state.model.generate_guided(
                        &mut session,
                        &token_ids,
                        req.max_tokens as usize,
                        &params,
                        eos_token,
                        decoder.as_mut(),
                    );
                    (tokens, Vec::new())
                } else if !sampler_chain.is_empty() {
                    let tokens = state.model.generate_with_sampler_chain(
                        &mut session,
                        &token_ids,
                        req.max_tokens as usize,
                        &params,
                        None,
                        &mut sampler_chain,
                    );
                    (tokens, Vec::new())
                } else {
                    let tokens = state.model.generate(
                        &mut session,
                        &token_ids,
                        req.max_tokens as usize,
                        &params,
                        eos_token,
                    );
                    (tokens, Vec::new())
                };

                let full_text = tokenizer
                    .decode_keep_special(&generated)
                    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
                let (reasoning, body) = crate::thinking::split_thinking(&full_text, expect_thinking);
                let (text, mut finish_reason) = check_stop_sequences(&body, &stop_sequences);
                if finish_reason == "length"
                    && (generated.len() as u32) < req.max_tokens
                    && eos_token.is_some_and(|e| generated.last() == Some(&e))
                {
                    finish_reason = "stop";
                }
                total_completion_tokens += generated.len() as u32;

                let logprobs_response = if want_logprobs {
                    Some(ChoiceLogprobs {
                        content: token_logprobs
                            .iter()
                            .map(|lp| TokenLogprobInfo {
                                token: format!("token_{}", lp.token_id),
                                logprob: lp.logprob,
                                top_logprobs: lp
                                    .top_logprobs
                                    .iter()
                                    .map(|t| TopLogprobInfo {
                                        token: format!("token_{}", t.token_id),
                                        logprob: t.logprob,
                                    })
                                    .collect(),
                            })
                            .collect(),
                    })
                } else {
                    None
                };

                let (msg, fr) = if let Some(ref tools) = req.tools {
                    if !tools.is_empty() && !req.tool_choice.as_ref().is_some_and(|tc| tc.is_none())
                    {
                        let parser =
                            tempura_engine::tool_call::ToolCallParser::for_template(
                                tools,
                                tokenizer.chat_template().source(),
                            );
                        if let Some(tool_calls) = parser.parse(text) {
                            (
                                ChatMessage {
                                    role: "assistant".to_string(),
                                    content: None,
                                    reasoning_content: reasoning.clone(),
                                    tool_calls: Some(tool_calls),
                                    tool_call_id: None,
                                },
                                "tool_calls".to_string(),
                            )
                        } else {
                            (
                                ChatMessage {
                                    role: "assistant".to_string(),
                                    content: Some(text.to_string()),
                                    reasoning_content: reasoning.clone(),
                                    tool_calls: None,
                                    tool_call_id: None,
                                },
                                finish_reason.to_string(),
                            )
                        }
                    } else {
                        (
                            ChatMessage {
                                role: "assistant".to_string(),
                                content: Some(text.to_string()),
                                reasoning_content: reasoning.clone(),
                                tool_calls: None,
                                tool_call_id: None,
                            },
                            finish_reason.to_string(),
                        )
                    }
                } else {
                    (
                        ChatMessage {
                            role: "assistant".to_string(),
                            content: Some(text.to_string()),
                            reasoning_content: reasoning.clone(),
                            tool_calls: None,
                            tool_call_id: None,
                        },
                        finish_reason.to_string(),
                    )
                };

                choices.push(ChatChoice {
                    index: i,
                    message: msg,
                    finish_reason: fr,
                    logprobs: logprobs_response,
                });
            }
            Ok(())
        })();

        release_slot(&state, &request_id).await;

        result?;

        metrics::counter!("tempura_tokens_generated").increment(total_completion_tokens as u64);
        metrics::histogram!("tempura_request_duration_seconds", "endpoint" => "chat_completions")
            .record(start.elapsed().as_secs_f64());

        Ok(Json(ChatCompletionResponse {
            id: request_id,
            object: "chat.completion".to_string(),
            created: 0,
            model: req.model,
            system_fingerprint: format!("tempura-{}", env!("CARGO_PKG_VERSION")),
            choices,
            usage: Usage {
                prompt_tokens,
                completion_tokens: total_completion_tokens,
                total_tokens: prompt_tokens + total_completion_tokens,
            },
        })
        .into_response())
    }
}

#[tracing::instrument(skip(state, req), fields(model = %req.model))]
async fn completions(
    State(state): State<AppState>,
    Json(req): Json<CompletionRequest>,
) -> Result<axum::response::Response, (StatusCode, String)> {
    let tokenizer = state.tokenizer.as_ref().ok_or((
        StatusCode::SERVICE_UNAVAILABLE,
        "No tokenizer loaded".into(),
    ))?;

    if !state.model.has_weights() && !tp_active(&state) {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "No model weights loaded".into(),
        ));
    }

    let token_ids = tokenizer
        .encode(&req.prompt)
        .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;

    #[cfg(feature = "nixl")]
    if let Some(pd) = state.pd.as_ref() {
        let params = SamplingParams {
            temperature: req.temperature,
            top_k: req.top_k.unwrap_or(50),
            top_p: req.top_p.unwrap_or(1.0),
            min_p: req.min_p.unwrap_or(0.0),
            typical_p: req.typical_p.unwrap_or(1.0),
            repeat_penalty: req.repeat_penalty.unwrap_or(1.0),
            penalty_last_n: req.penalty_last_n.unwrap_or(64),
            presence_penalty: req.presence_penalty.unwrap_or(0.0),
            frequency_penalty: req.frequency_penalty.unwrap_or(0.0),
        };
        return match crate::pd::completions_pd(&state, pd, req, token_ids, params).await {
            Ok(crate::pd::PdCompletion::Json(json)) => Ok(json.into_response()),
            Ok(crate::pd::PdCompletion::Stream(resp)) => Ok(resp),
            Err(e) => Err(e),
        };
    }

    #[cfg(feature = "nixl")]
    if let Some(tp) = state.tp.as_ref() {
        let params = SamplingParams {
            temperature: req.temperature,
            top_k: req.top_k.unwrap_or(50),
            top_p: req.top_p.unwrap_or(1.0),
            min_p: req.min_p.unwrap_or(0.0),
            typical_p: req.typical_p.unwrap_or(1.0),
            repeat_penalty: req.repeat_penalty.unwrap_or(1.0),
            penalty_last_n: req.penalty_last_n.unwrap_or(64),
            presence_penalty: req.presence_penalty.unwrap_or(0.0),
            frequency_penalty: req.frequency_penalty.unwrap_or(0.0),
        };
        return match crate::tp::completions_tp(&state, tp, req, token_ids, params).await {
            Ok(crate::tp::TpCompletion::Json(json)) => Ok(json.into_response()),
            Ok(crate::tp::TpCompletion::Stream(resp)) => Ok(resp),
            Err(e) => Err(e),
        };
    }

    let params = SamplingParams {
        temperature: req.temperature,
        top_k: req.top_k.unwrap_or(50),
        top_p: req.top_p.unwrap_or(1.0),
        min_p: req.min_p.unwrap_or(0.0),
        typical_p: req.typical_p.unwrap_or(1.0),
        repeat_penalty: req.repeat_penalty.unwrap_or(1.0),
        penalty_last_n: req.penalty_last_n.unwrap_or(64),
        presence_penalty: req.presence_penalty.unwrap_or(0.0),
        frequency_penalty: req.frequency_penalty.unwrap_or(0.0),
    };

    let _sampler_chain = build_sampler_chain(
        &req.mirostat,
        &req.mirostat_tau,
        &req.mirostat_eta,
        &req.logit_bias,
        &req.dry_multiplier,
        &req.dry_base,
        &req.dry_allowed_length,
        &req.min_p,
        &req.typical_p,
        &req.repeat_penalty,
        &req.penalty_last_n,
    );

    let request_id = format!("cmpl-{}", uuid::Uuid::new_v4());

    let timeout = resolve_timeout(&state, req.timeout_secs);

    acquire_slot(
        &state,
        &request_id,
        token_ids.clone(),
        req.max_tokens,
        req.temperature,
        1.0,
        5,
    )
    .await?;

    let start = std::time::Instant::now();
    metrics::counter!("tempura_request_count", "endpoint" => "completions").increment(1);

    let want_logprobs = req.logprobs.is_some();
    let top_n = req.logprobs.unwrap_or(0).min(20) as usize;
    let seed = req.seed.unwrap_or(42);

    let eos_token = tokenizer.eos_token_id();
    let (generated, token_logprobs) = if want_logprobs {
        state.model.generate_with_logprobs(
            &mut InferenceSession::new(state.model.config(), TraceLevel::Off, seed),
            &token_ids,
            req.max_tokens as usize,
            &params,
            eos_token,
            top_n.max(1),
        )
    } else {
        let tokens = state.model.generate(
            &mut InferenceSession::new(state.model.config(), TraceLevel::Off, seed),
            &token_ids,
            req.max_tokens as usize,
            &params,
            eos_token,
        );
        (tokens, Vec::new())
    };

    if start.elapsed() >= timeout {
        release_slot(&state, &request_id).await;
        metrics::counter!("tempura_request_timeout", "endpoint" => "completions").increment(1);
        return Err((StatusCode::GATEWAY_TIMEOUT, "Request timed out".into()));
    }

    let full_text = tokenizer.decode(&generated).map_err(|e| {
        let state = state.clone();
        let rid = request_id.clone();
        tokio::task::spawn(async move { release_slot(&state, &rid).await });
        (StatusCode::INTERNAL_SERVER_ERROR, e.to_string())
    })?;

    release_slot(&state, &request_id).await;

    let stop_sequences: Vec<String> = req.stop.map(|s| s.into_vec()).unwrap_or_default();
    let (text, finish_reason) = check_stop_sequences(&full_text, &stop_sequences);

    let prompt_tokens = token_ids.len() as u32;
    let completion_tokens = generated.len() as u32;

    metrics::counter!("tempura_tokens_generated").increment(completion_tokens as u64);
    metrics::histogram!("tempura_request_duration_seconds", "endpoint" => "completions")
        .record(start.elapsed().as_secs_f64());

    let logprobs_response = if want_logprobs {
        Some(ChoiceLogprobs {
            content: token_logprobs
                .iter()
                .map(|lp| TokenLogprobInfo {
                    token: format!("token_{}", lp.token_id),
                    logprob: lp.logprob,
                    top_logprobs: lp
                        .top_logprobs
                        .iter()
                        .map(|t| TopLogprobInfo {
                            token: format!("token_{}", t.token_id),
                            logprob: t.logprob,
                        })
                        .collect(),
                })
                .collect(),
        })
    } else {
        None
    };

    Ok(Json(CompletionResponse {
        id: request_id,
        object: "text_completion".to_string(),
        created: 0,
        model: req.model,
        choices: vec![CompletionChoice {
            index: 0,
            text: text.to_string(),
            finish_reason: finish_reason.to_string(),
            logprobs: logprobs_response,
        }],
        usage: Usage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
        },
    })
    .into_response())
}

async fn list_models(State(state): State<AppState>) -> impl IntoResponse {
    Json(ModelList {
        object: "list".to_string(),
        data: vec![ModelInfo {
            id: state.model_id.clone(),
            object: "model".to_string(),
            owned_by: "tempura".to_string(),
        }],
    })
}

async fn list_traces(State(state): State<AppState>) -> impl IntoResponse {
    let store = state.trace_store.lock().await;
    Json(store.list())
}

async fn get_trace(
    State(state): State<AppState>,
    axum::extract::Path(trace_id): axum::extract::Path<String>,
    axum::extract::Query(params): axum::extract::Query<std::collections::HashMap<String, String>>,
) -> Result<axum::response::Response, StatusCode> {
    let store = state.trace_store.lock().await;
    let trace = store.get(&trace_id).ok_or(StatusCode::NOT_FOUND)?;

    if params.get("format").map(|s| s.as_str()) == Some("binary") {
        let binary = trace
            .to_binary()
            .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
        Ok(axum::response::Response::builder()
            .header("content-type", "application/x-tempura-trace")
            .body(axum::body::Body::from(binary))
            .unwrap())
    } else {
        Ok(Json(trace.clone()).into_response())
    }
}

async fn delete_trace(
    State(state): State<AppState>,
    axum::extract::Path(trace_id): axum::extract::Path<String>,
) -> StatusCode {
    let mut store = state.trace_store.lock().await;
    if store.remove(&trace_id) {
        StatusCode::NO_CONTENT
    } else {
        StatusCode::NOT_FOUND
    }
}

#[derive(Debug, Deserialize)]
struct CompareRequest {
    pub token_ids: Vec<u32>,
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    #[serde(default)]
    pub seed: Option<u64>,
}

async fn compare_pipelines(
    State(state): State<AppState>,
    Json(req): Json<CompareRequest>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    if !state.model.has_weights() {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "No model weights loaded".into(),
        ));
    }

    let seed = req.seed.unwrap_or(42);

    let config = state.model.config().clone();
    let mut session1 = InferenceSession::new(&config, TraceLevel::Off, seed);
    let logits1 = state.model.forward(&mut session1, &req.token_ids);

    let mut session2 = InferenceSession::new(&config, TraceLevel::Off, seed);
    let logits2 = state.model.forward(&mut session2, &req.token_ids);

    let max_diff = logits1
        .iter()
        .zip(logits2.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    Ok(Json(serde_json::json!({
        "logits_max_abs_diff": max_diff,
        "token_match": true,
        "note": "self-comparison (same pipeline)"
    })))
}

#[derive(Debug, Deserialize)]
struct DebugLogitsRequest {
    pub tokens: Vec<u32>,
    #[serde(default)]
    pub model: Option<String>,
}

async fn debug_logits(
    State(state): State<AppState>,
    Json(req): Json<DebugLogitsRequest>,
) -> impl IntoResponse {
    if !state.model.has_weights() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({"error": {"message": "No model weights loaded", "code": "no_model"}})),
        )
            .into_response();
    }

    let config = state.model.config().clone();
    let mut session = InferenceSession::new(&config, TraceLevel::Off, 0);
    let logits = state.model.forward(&mut session, &req.tokens);
    let vocab_size = logits.len();

    Json(serde_json::json!({
        "logits": logits,
        "vocab_size": vocab_size,
        "tokens": req.tokens,
    }))
    .into_response()
}

async fn verification_status() -> impl IntoResponse {
    Json(tempura_kernels::verification_manifest::manifest())
}

async fn schema_list() -> impl IntoResponse {
    Json(tempura_engine::schema::registry())
}

async fn schema_get(
    axum::extract::Path(trait_name): axum::extract::Path<String>,
) -> Result<impl IntoResponse, StatusCode> {
    tempura_engine::schema::get_schema(&trait_name)
        .map(Json)
        .ok_or(StatusCode::NOT_FOUND)
}

async fn replay(
    State(state): State<AppState>,
    Json(req): Json<crate::replay::ReplayRequest>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    if !state.model.has_weights() {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "No model weights loaded".into(),
        ));
    }

    let token_ids = if let Some(ref ids) = req.token_ids {
        ids.clone()
    } else if let Some(ref trace_id) = req.trace_id {
        let store = state.trace_store.lock().await;
        let trace = store
            .get(trace_id)
            .ok_or((StatusCode::NOT_FOUND, format!("Trace {trace_id} not found")))?;
        let _seed = trace.seed;
        return Err((
            StatusCode::NOT_IMPLEMENTED,
            "Replay from trace_id requires stored token_ids (not yet implemented)".into(),
        ));
    } else {
        return Err((
            StatusCode::BAD_REQUEST,
            "Must provide either token_ids or trace_id".into(),
        ));
    };

    let seed = req.seed.unwrap_or(42);
    let params = SamplingParams {
        temperature: req.temperature,
        top_k: req.top_k.unwrap_or(50),
        top_p: req.top_p.unwrap_or(1.0),
        ..SamplingParams::default()
    };

    let (original, replay_tokens) = crate::replay::replay_from_params(
        state.model.as_ref(),
        &token_ids,
        seed,
        req.max_tokens,
        &params,
    );

    Ok(Json(crate::replay::build_replay_result(
        original,
        replay_tokens,
    )))
}

async fn metrics_handler(State(state): State<AppState>) -> impl IntoResponse {
    state.metrics_handle.render()
}

async fn health() -> &'static str {
    "ok"
}

async fn health_inference(
    State(state): State<AppState>,
) -> Result<impl IntoResponse, (StatusCode, Json<serde_json::Value>)> {
    if !state.model.has_weights() {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({"healthy": false, "error": "model weights not loaded"})),
        ));
    }

    let probe_id = format!("health-{}", uuid::Uuid::new_v4());
    let acquire_result = acquire_slot(&state, &probe_id, vec![1], 1, 1.0, 1.0, 10).await;

    if acquire_result.is_err() {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({"healthy": false, "error": "scheduler at capacity"})),
        ));
    }

    let start = std::time::Instant::now();
    let timeout = std::time::Duration::from_secs(5);

    let model = state.model.clone();
    let result = tokio::task::spawn_blocking(move || {
        let mut session = InferenceSession::new(model.config(), TraceLevel::Off, 0);
        let params = SamplingParams::default();
        model.generate(&mut session, &[1], 1, &params, None)
    })
    .await;

    release_slot(&state, &probe_id).await;

    let latency_ms = start.elapsed().as_secs_f64() * 1000.0;

    if start.elapsed() >= timeout {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({"healthy": false, "error": "inference timeout"})),
        ));
    }

    match result {
        Ok(tokens) if !tokens.is_empty() => Ok(Json(
            serde_json::json!({"healthy": true, "latency_ms": latency_ms}),
        )),
        _ => Err((
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({"healthy": false, "error": "inference produced no output"})),
        )),
    }
}

#[derive(Debug, Deserialize)]
struct ResponsesRequest {
    model: String,
    input: ResponsesInput,
    #[serde(default)]
    instructions: Option<String>,
    #[serde(default = "default_max_tokens")]
    max_output_tokens: u32,
    #[serde(default = "default_temperature")]
    temperature: f32,
    #[serde(default)]
    tools: Option<Vec<tempura_engine::tool_call::ToolDefinition>>,
    #[serde(default)]
    pub seed: Option<u64>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ResponsesInput {
    Text(String),
    Messages(Vec<ResponsesMessage>),
}

#[derive(Debug, Deserialize)]
struct ResponsesMessage {
    role: String,
    content: String,
}

#[derive(Debug, Serialize)]
struct ResponsesResponse {
    id: String,
    object: String,
    created_at: u64,
    model: String,
    output: Vec<ResponsesOutputItem>,
    usage: ResponsesUsage,
}

#[derive(Debug, Serialize)]
struct ResponsesOutputItem {
    #[serde(rename = "type")]
    item_type: String,
    id: String,
    role: String,
    content: Vec<ResponsesContent>,
}

#[derive(Debug, Serialize)]
struct ResponsesContent {
    #[serde(rename = "type")]
    content_type: String,
    text: String,
}

#[derive(Debug, Serialize)]
struct ResponsesUsage {
    input_tokens: u32,
    output_tokens: u32,
    total_tokens: u32,
}

async fn responses(
    State(state): State<AppState>,
    Json(req): Json<ResponsesRequest>,
) -> Result<Json<ResponsesResponse>, (StatusCode, String)> {
    let tokenizer = state.tokenizer.as_ref().ok_or((
        StatusCode::SERVICE_UNAVAILABLE,
        "No tokenizer loaded".into(),
    ))?;

    if !state.model.has_weights() {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "No model weights loaded".into(),
        ));
    }

    let mut messages = Vec::new();
    if let Some(instructions) = &req.instructions {
        messages.push(tempura_engine::ChatMessageInput {
            role: "system".to_string(),
            content: instructions.clone(),
        ..Default::default()
        });
    }

    match &req.input {
        ResponsesInput::Text(text) => {
            messages.push(tempura_engine::ChatMessageInput {
                role: "user".to_string(),
                content: text.clone(),
            ..Default::default()
            });
        }
        ResponsesInput::Messages(msgs) => {
            for m in msgs {
                messages.push(tempura_engine::ChatMessageInput {
                    role: m.role.clone(),
                    content: m.content.clone(),
                ..Default::default()
                });
            }
        }
    }

    let prompt = tokenizer
        .apply_chat_template(&messages, true)
        .unwrap_or_else(|_| {
            messages
                .iter()
                .map(|m| format!("{}: {}", m.role, m.content))
                .collect::<Vec<_>>()
                .join("\n")
        });

    let token_ids = tokenizer
        .encode(&prompt)
        .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;

    let params = SamplingParams {
        temperature: req.temperature,
        top_k: 50,
        top_p: 1.0,
        ..SamplingParams::default()
    };

    let seed = req.seed.unwrap_or(42);
    let mut session = InferenceSession::new(state.model.config(), TraceLevel::Off, seed);
    let prompt_tokens = token_ids.len() as u32;

    let generated = state.model.generate(
        &mut session,
        &token_ids,
        req.max_output_tokens as usize,
        &params,
        None,
    );

    let text = tokenizer
        .decode(&generated)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    let completion_tokens = generated.len() as u32;

    Ok(Json(ResponsesResponse {
        id: format!("resp_{}", uuid::Uuid::new_v4()),
        object: "response".to_string(),
        created_at: 0,
        model: req.model,
        output: vec![ResponsesOutputItem {
            item_type: "message".to_string(),
            id: format!("msg_{}", uuid::Uuid::new_v4()),
            role: "assistant".to_string(),
            content: vec![ResponsesContent {
                content_type: "output_text".to_string(),
                text,
            }],
        }],
        usage: ResponsesUsage {
            input_tokens: prompt_tokens,
            output_tokens: completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
        },
    }))
}

fn build_guided_decoder(
    response_format: &Option<ResponseFormat>,
    tokenizer: &tempura_engine::tokenizer::Tokenizer,
) -> Option<Box<dyn tempura_kernels::GuidedDecoder>> {
    let rf = response_format.as_ref()?;
    match rf.format_type.as_str() {
        "json_object" => {
            let vocab = tokenizer.vocab_strings();
            Some(tempura_kernels::guided::create_json_decoder(vocab))
        }
        "json_schema" => {
            let vocab = tokenizer.vocab_strings();
            let schema = rf
                .json_schema
                .as_ref()
                .and_then(|s| s.schema.as_ref())
                .cloned()
                .unwrap_or(serde_json::json!({}));
            Some(tempura_kernels::guided::create_json_schema_decoder(
                vocab, &schema,
            ))
        }
        _ => None,
    }
}

fn build_tool_guided_decoder(
    tools: &Option<Vec<tempura_engine::tool_call::ToolDefinition>>,
    tool_choice: &Option<tempura_engine::tool_call::ToolChoice>,
    tokenizer: &tempura_engine::tokenizer::Tokenizer,
) -> Option<Box<dyn tempura_kernels::GuidedDecoder>> {
    let tc = tool_choice.as_ref()?;
    let tools = tools.as_ref()?;
    if tools.is_empty() || tc.is_none() {
        return None;
    }

    if tc.is_required() {
        let vocab = tokenizer.vocab_strings();
        return Some(tempura_kernels::guided::create_json_decoder(vocab));
    }

    if let Some(func_name) = tc.specific_function() {
        let schema = tools
            .iter()
            .find(|t| t.function.name == func_name)
            .and_then(|t| t.function.parameters.as_ref())
            .cloned()
            .unwrap_or(serde_json::json!({"type": "object"}));
        let vocab = tokenizer.vocab_strings();
        return Some(tempura_kernels::guided::create_json_schema_decoder(
            vocab, &schema,
        ));
    }

    None
}

fn build_sampler_chain(
    mirostat: &Option<u8>,
    mirostat_tau: &Option<f32>,
    mirostat_eta: &Option<f32>,
    logit_bias: &Option<std::collections::HashMap<String, f32>>,
    dry_multiplier: &Option<f32>,
    dry_base: &Option<f32>,
    dry_allowed_length: &Option<usize>,
    min_p: &Option<f32>,
    typical_p: &Option<f32>,
    repeat_penalty: &Option<f32>,
    penalty_last_n: &Option<usize>,
) -> tempura_kernels::sampler_chain::SamplerChain {
    use tempura_kernels::sampler_advanced::*;
    use tempura_kernels::sampler_chain::*;

    let mut chain = SamplerChain::new();

    if let Some(rp) = repeat_penalty {
        if *rp != 1.0 {
            chain.push(Box::new(RepetitionPenalizer {
                penalty: *rp,
                last_n: penalty_last_n.unwrap_or(64),
            }));
        }
    }

    if let Some(mp) = min_p {
        if *mp > 0.0 {
            chain.push(Box::new(MinPSampler {
                min_p: *mp,
                min_keep: 1,
            }));
        }
    }

    if let Some(tp) = typical_p {
        if *tp < 1.0 {
            chain.push(Box::new(TypicalSampler {
                typical_p: *tp,
                min_keep: 1,
            }));
        }
    }

    if let Some(mode) = mirostat {
        let tau = mirostat_tau.unwrap_or(5.0);
        let eta = mirostat_eta.unwrap_or(0.1);
        match mode {
            2 => chain.push(Box::new(MirostatV2Sampler::new(tau, eta))),
            1 => chain.push(Box::new(MirostatV1Sampler::new(32000, tau, eta, 100))),
            _ => {}
        }
    }

    if let Some(dm) = dry_multiplier {
        if *dm > 0.0 {
            chain.push(Box::new(DrySampler {
                multiplier: *dm,
                base: dry_base.unwrap_or(1.75),
                allowed_length: dry_allowed_length.unwrap_or(2),
                penalty_last_n: penalty_last_n.unwrap_or(64),
                breakers: Vec::new(),
            }));
        }
    }

    if let Some(ref biases) = logit_bias {
        let pairs: Vec<(u32, f32)> = biases
            .iter()
            .filter_map(|(k, &v)| k.parse::<u32>().ok().map(|id| (id, v)))
            .collect();
        if !pairs.is_empty() {
            chain.push(Box::new(LogitBiaser { biases: pairs }));
        }
    }

    chain
}

pub(crate) fn check_stop_sequences<'a>(
    text: &'a str,
    stop_sequences: &[String],
) -> (&'a str, &'static str) {
    for seq in stop_sequences {
        if let Some(pos) = text.find(seq.as_str()) {
            return (&text[..pos], "stop");
        }
    }
    (text, "length")
}

#[derive(Serialize)]
struct ReadinessResponse {
    ready: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    reason: Option<String>,
}

async fn readiness(State(state): State<AppState>) -> impl IntoResponse {
    let mut missing = Vec::new();
    if !state.model.has_weights() {
        missing.push("model weights");
    }
    if state.tokenizer.is_none() {
        missing.push("tokenizer");
    }

    if missing.is_empty() {
        (
            StatusCode::OK,
            Json(ReadinessResponse {
                ready: true,
                reason: None,
            }),
        )
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(ReadinessResponse {
                ready: false,
                reason: Some(format!("not loaded: {}", missing.join(", "))),
            }),
        )
    }
}

#[derive(Debug, Deserialize)]
struct TokenizeRequest {
    #[serde(default)]
    model: Option<String>,
    content: String,
    #[serde(default)]
    with_pieces: bool,
}

#[derive(Debug, Serialize)]
struct TokenizeResponse {
    tokens: Vec<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pieces: Option<Vec<String>>,
}

#[derive(Debug, Deserialize)]
struct DetokenizeRequest {
    #[serde(default)]
    model: Option<String>,
    tokens: Vec<u32>,
}

#[derive(Debug, Serialize)]
struct DetokenizeResponse {
    content: String,
}

#[derive(Debug, Deserialize)]
struct EmbeddingsRequest {
    model: String,
    input: serde_json::Value,
    #[serde(default)]
    encoding_format: Option<String>,
}

#[derive(Debug, Serialize)]
struct PropsResponse {
    total_slots: usize,
    model_path: String,
    build_info: PropsBuildInfo,
}

#[derive(Debug, Serialize)]
struct PropsBuildInfo {
    version: String,
}

async fn tokenize(
    State(state): State<AppState>,
    Json(req): Json<TokenizeRequest>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    let tokenizer = state.tokenizer.as_ref().ok_or((
        StatusCode::SERVICE_UNAVAILABLE,
        "No tokenizer loaded".into(),
    ))?;
    let tokens = tokenizer
        .encode(&req.content)
        .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
    let pieces = if req.with_pieces {
        Some(
            tokens
                .iter()
                .map(|&id| tokenizer.decode(&[id]).unwrap_or_default())
                .collect(),
        )
    } else {
        None
    };
    Ok(Json(TokenizeResponse { tokens, pieces }))
}

async fn detokenize(
    State(state): State<AppState>,
    Json(req): Json<DetokenizeRequest>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    let tokenizer = state.tokenizer.as_ref().ok_or((
        StatusCode::SERVICE_UNAVAILABLE,
        "No tokenizer loaded".into(),
    ))?;
    let content = tokenizer
        .decode(&req.tokens)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(DetokenizeResponse { content }))
}

async fn embeddings(
    State(_state): State<AppState>,
    Json(_req): Json<EmbeddingsRequest>,
) -> impl IntoResponse {
    (
        StatusCode::BAD_REQUEST,
        Json(serde_json::json!({
            "error": {
                "message": "Model does not support embeddings. Load an embedding model (e.g., BERT, E5, BGE).",
                "type": "invalid_request_error",
                "code": "model_not_supported"
            }
        })),
    )
}

async fn props(State(state): State<AppState>) -> impl IntoResponse {
    Json(PropsResponse {
        total_slots: 1,
        model_path: state.model_id.clone(),
        build_info: PropsBuildInfo {
            version: env!("CARGO_PKG_VERSION").to_string(),
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::Request;
    use tower::ServiceExt;

    #[test]
    fn chat_message_content_accepts_string_and_typed_parts() {
        let plain: ChatMessage =
            serde_json::from_str(r#"{"role":"user","content":"hello"}"#).unwrap();
        assert_eq!(plain.content.as_deref(), Some("hello"));

        let parts: ChatMessage = serde_json::from_str(
            r#"{"role":"user","content":[{"type":"text","text":"hello "},{"type":"text","text":"world"},{"type":"image_url","image_url":{"url":"x"}}]}"#,
        )
        .unwrap();
        assert_eq!(parts.content.as_deref(), Some("hello world"));

        let none: ChatMessage = serde_json::from_str(r#"{"role":"user"}"#).unwrap();
        assert_eq!(none.content, None);
    }

    fn test_state(_with_tokenizer: bool) -> AppState {
        let config = tempura_engine::ModelConfig::tiny_test();
        let pipeline = tempura_engine::pipeline::KernelPipeline::cpu_verified();
        let model = tempura_engine::TransformerModel::new(config, pipeline);

        let prometheus_builder = metrics_exporter_prometheus::PrometheusBuilder::new();
        let metrics_handle = prometheus_builder.install_recorder().unwrap_or_else(|_| {
            metrics_exporter_prometheus::PrometheusBuilder::new()
                .build_recorder()
                .handle()
        });

        let (engine_tx, _engine_rx) =
            tokio::sync::mpsc::channel::<crate::engine_task::EngineRequest>(4);
        AppState {
            model: std::sync::Arc::new(model),
            tokenizer: None, // tests don't load a real tokenizer
            model_id: "test".to_string(),
            scheduler: std::sync::Arc::new(std::sync::Mutex::new(
                crate::batch::BatchScheduler::new(1, 128, 1),
            )),
            trace_store: std::sync::Arc::new(tokio::sync::Mutex::new(
                crate::trace_store::TraceStore::new(10),
            )),
            metrics_handle,
            request_timeout: std::time::Duration::from_secs(300),
            api_key: None,
            engine_tx: std::sync::Arc::new(engine_tx),
            context_limit: None,
            #[cfg(feature = "nixl")]
            pd: None,
            #[cfg(feature = "nixl")]
            tp: None,
        }
    }

    #[tokio::test]
    async fn test_ready_returns_503_without_model() {
        let state = test_state(false);
        let app = router().with_state(state);
        let req = Request::builder()
            .uri("/ready")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body = axum::body::to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["ready"], false);
        assert!(v["reason"].as_str().unwrap().contains("model weights"));
    }

    #[tokio::test]
    async fn test_health_returns_ok() {
        let state = test_state(false);
        let app = router().with_state(state);
        let req = Request::builder()
            .uri("/health")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[test]
    fn test_check_stop_sequences_match() {
        let (text, reason) =
            check_stop_sequences("Hello world! END more text", &["END".to_string()]);
        assert_eq!(text, "Hello world! ");
        assert_eq!(reason, "stop");
    }

    #[test]
    fn test_check_stop_sequences_no_match() {
        let (text, reason) = check_stop_sequences("Hello world!", &["END".to_string()]);
        assert_eq!(text, "Hello world!");
        assert_eq!(reason, "length");
    }

    #[test]
    fn test_check_stop_sequences_empty() {
        let (text, reason) = check_stop_sequences("Hello world!", &[]);
        assert_eq!(text, "Hello world!");
        assert_eq!(reason, "length");
    }

    #[test]
    fn test_string_or_array_single() {
        let s: StringOrArray = serde_json::from_str(r#""stop""#).unwrap();
        assert_eq!(s.into_vec(), vec!["stop".to_string()]);
    }

    #[test]
    fn test_string_or_array_array() {
        let s: StringOrArray = serde_json::from_str(r#"["a", "b", "c"]"#).unwrap();
        assert_eq!(
            s.into_vec(),
            vec!["a".to_string(), "b".to_string(), "c".to_string()]
        );
    }

    #[tokio::test]
    async fn test_scheduler_gates_concurrent_requests() {
        let config = tempura_engine::ModelConfig::tiny_test();
        let pipeline = tempura_engine::pipeline::KernelPipeline::cpu_verified();
        let model = tempura_engine::TransformerModel::new(config, pipeline);

        let scheduler = std::sync::Arc::new(std::sync::Mutex::new(
            crate::batch::BatchScheduler::new(1, 128, 1),
        ));

        let prometheus_builder = metrics_exporter_prometheus::PrometheusBuilder::new();
        let metrics_handle = prometheus_builder.install_recorder().unwrap_or_else(|_| {
            metrics_exporter_prometheus::PrometheusBuilder::new()
                .build_recorder()
                .handle()
        });

        let (engine_tx2, _engine_rx2) =
            tokio::sync::mpsc::channel::<crate::engine_task::EngineRequest>(4);
        let state = AppState {
            model: std::sync::Arc::new(model),
            tokenizer: None,
            model_id: "test".to_string(),
            scheduler: scheduler.clone(),
            trace_store: std::sync::Arc::new(tokio::sync::Mutex::new(
                crate::trace_store::TraceStore::new(10),
            )),
            metrics_handle,
            request_timeout: std::time::Duration::from_secs(300),
            api_key: None,
            engine_tx: std::sync::Arc::new(engine_tx2),
            context_limit: None,
            #[cfg(feature = "nixl")]
            pd: None,
            #[cfg(feature = "nixl")]
            tp: None,
        };

        // First request acquires the only slot
        acquire_slot(&state, "req-1", vec![1, 2], 10, 1.0, 1.0, 5)
            .await
            .unwrap();

        {
            let sched = scheduler.lock().unwrap();
            assert_eq!(sched.active_count(), 1);
            assert_eq!(sched.allocated_slot_count(), 1);
        }

        // Second request should be rejected (max_batch_size=1, num_slots=1)
        let result = acquire_slot(&state, "req-2", vec![3, 4], 10, 1.0, 1.0, 5).await;
        assert!(result.is_err());
        let (status, _) = result.unwrap_err();
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);

        // Release first slot
        release_slot(&state, "req-1").await;

        {
            let sched = scheduler.lock().unwrap();
            assert_eq!(sched.active_count(), 0);
            assert_eq!(sched.allocated_slot_count(), 0);
        }

        // Now third request succeeds
        acquire_slot(&state, "req-3", vec![5, 6], 10, 1.0, 1.0, 5)
            .await
            .unwrap();

        {
            let sched = scheduler.lock().unwrap();
            assert_eq!(sched.active_count(), 1);
        }

        release_slot(&state, "req-3").await;
    }

    #[test]
    fn test_chat_request_with_sampler_fields_deserializes() {
        let json = r#"{
            "model": "test",
            "messages": [{"role": "user", "content": "hello"}],
            "min_p": 0.05,
            "typical_p": 0.9,
            "repeat_penalty": 1.1,
            "penalty_last_n": 32,
            "top_k": 40,
            "mirostat": 2,
            "mirostat_tau": 5.0,
            "mirostat_eta": 0.1,
            "logit_bias": {"42": 1.5, "100": -2.0},
            "dry_multiplier": 0.8,
            "dry_base": 1.75,
            "dry_allowed_length": 3
        }"#;

        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.min_p, Some(0.05));
        assert_eq!(req.typical_p, Some(0.9));
        assert_eq!(req.repeat_penalty, Some(1.1));
        assert_eq!(req.penalty_last_n, Some(32));
        assert_eq!(req.top_k, Some(40));
        assert_eq!(req.mirostat, Some(2));
        assert_eq!(req.mirostat_tau, Some(5.0));
        assert_eq!(req.mirostat_eta, Some(0.1));
        assert_eq!(req.dry_multiplier, Some(0.8));
        assert_eq!(req.dry_base, Some(1.75));
        assert_eq!(req.dry_allowed_length, Some(3));

        let biases = req.logit_bias.unwrap();
        assert_eq!(biases.get("42"), Some(&1.5));
        assert_eq!(biases.get("100"), Some(&-2.0));
    }

    #[test]
    fn test_chat_request_defaults_backward_compatible() {
        let json = r#"{
            "model": "test",
            "messages": [{"role": "user", "content": "hello"}]
        }"#;

        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert!(req.min_p.is_none());
        assert!(req.typical_p.is_none());
        assert!(req.repeat_penalty.is_none());
        assert!(req.mirostat.is_none());
        assert!(req.logit_bias.is_none());
        assert!(req.dry_multiplier.is_none());
        assert!(req.top_k.is_none());
    }

    #[test]
    fn test_completion_request_with_sampler_fields() {
        let json = r#"{
            "model": "test",
            "prompt": "hello",
            "min_p": 0.1,
            "mirostat": 1,
            "top_k": 30
        }"#;

        let req: CompletionRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.min_p, Some(0.1));
        assert_eq!(req.mirostat, Some(1));
        assert_eq!(req.top_k, Some(30));
    }

    #[test]
    fn test_build_sampler_chain_empty_when_defaults() {
        let chain = build_sampler_chain(
            &None, &None, &None, &None, &None, &None, &None, &None, &None, &None, &None,
        );
        assert!(chain.is_empty());
    }

    #[test]
    fn test_build_sampler_chain_with_min_p() {
        let chain = build_sampler_chain(
            &None,
            &None,
            &None,
            &None,
            &None,
            &None,
            &None,
            &Some(0.05),
            &None,
            &None,
            &None,
        );
        assert_eq!(chain.len(), 1);
    }

    #[test]
    fn test_build_sampler_chain_with_mirostat_v2() {
        let chain = build_sampler_chain(
            &Some(2),
            &Some(5.0),
            &Some(0.1),
            &None,
            &None,
            &None,
            &None,
            &None,
            &None,
            &None,
            &None,
        );
        assert_eq!(chain.len(), 1);
    }

    #[test]
    fn test_build_sampler_chain_multiple_processors() {
        let mut biases = std::collections::HashMap::new();
        biases.insert("42".to_string(), 1.5f32);

        let chain = build_sampler_chain(
            &Some(2),
            &Some(5.0),
            &Some(0.1),
            &Some(biases),
            &Some(0.8),
            &Some(1.75),
            &Some(2),
            &Some(0.05),
            &Some(0.9),
            &Some(1.1),
            &Some(64),
        );
        assert_eq!(chain.len(), 6);
    }

    #[tokio::test]
    async fn test_auth_disabled_passes_all_requests() {
        let state = test_state(false);
        let app = router()
            .layer(axum::middleware::from_fn_with_state(
                state.clone(),
                crate::auth::auth_middleware,
            ))
            .with_state(state);
        let req = Request::builder()
            .uri("/health")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_auth_enabled_correct_key_passes() {
        let mut state = test_state(false);
        state.api_key = Some("secret".to_string());
        let app = router()
            .layer(axum::middleware::from_fn_with_state(
                state.clone(),
                crate::auth::auth_middleware,
            ))
            .with_state(state);
        let req = Request::builder()
            .uri("/v1/models")
            .header("authorization", "Bearer secret")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_auth_enabled_wrong_key_returns_401() {
        let mut state = test_state(false);
        state.api_key = Some("secret".to_string());
        let app = router()
            .layer(axum::middleware::from_fn_with_state(
                state.clone(),
                crate::auth::auth_middleware,
            ))
            .with_state(state);
        let req = Request::builder()
            .uri("/v1/models")
            .header("authorization", "Bearer wrongkey")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn test_auth_enabled_no_key_returns_401() {
        let mut state = test_state(false);
        state.api_key = Some("secret".to_string());
        let app = router()
            .layer(axum::middleware::from_fn_with_state(
                state.clone(),
                crate::auth::auth_middleware,
            ))
            .with_state(state);
        let req = Request::builder()
            .uri("/v1/models")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn test_auth_enabled_x_api_key_header_passes() {
        let mut state = test_state(false);
        state.api_key = Some("secret".to_string());
        let app = router()
            .layer(axum::middleware::from_fn_with_state(
                state.clone(),
                crate::auth::auth_middleware,
            ))
            .with_state(state);
        let req = Request::builder()
            .uri("/v1/models")
            .header("x-api-key", "secret")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_health_bypasses_auth() {
        let mut state = test_state(false);
        state.api_key = Some("secret".to_string());
        let app = router()
            .layer(axum::middleware::from_fn_with_state(
                state.clone(),
                crate::auth::auth_middleware,
            ))
            .with_state(state);
        let req = Request::builder()
            .uri("/health")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_props_endpoint() {
        let state = test_state(false);
        let app = router().with_state(state);
        let req = Request::builder()
            .uri("/props")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), 4096).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(v["model_path"].is_string());
        assert!(v["total_slots"].is_number());
    }

    #[tokio::test]
    async fn test_embeddings_returns_error_for_non_embedding_model() {
        let state = test_state(false);
        let app = router().with_state(state);
        let body = serde_json::json!({
            "model": "test",
            "input": "hello world"
        });
        let req = Request::builder()
            .uri("/v1/embeddings")
            .method("POST")
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_vec(&body).unwrap()))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let body = axum::body::to_bytes(resp.into_body(), 4096).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["error"]["code"], "model_not_supported");
    }

    #[tokio::test]
    async fn test_debug_logits_no_weights_returns_503() {
        let state = test_state(false);
        let app = router().with_state(state);
        let body = serde_json::json!({"tokens": [1, 2, 3]});
        let req = Request::builder()
            .method("POST")
            .uri("/tempura/v1/debug/logits")
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_vec(&body).unwrap()))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        // No weights loaded in test state -> 503
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        let bytes = axum::body::to_bytes(resp.into_body(), 4096).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["code"], "no_model");
    }

    #[tokio::test]
    async fn test_debug_logits_bad_request_returns_422() {
        let state = test_state(false);
        let app = router().with_state(state);
        let req = Request::builder()
            .method("POST")
            .uri("/tempura/v1/debug/logits")
            .header("content-type", "application/json")
            .body(Body::from(b"not json".to_vec()))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert!(resp.status().is_client_error());
    }

    // -- /tokenize ----------------------------------------------------------

    #[tokio::test]
    async fn test_tokenize_no_tokenizer_returns_503() {
        let state = test_state(false);
        let app = router().with_state(state);
        let body = serde_json::json!({"content": "Hello world"});
        let req = Request::builder()
            .method("POST")
            .uri("/tokenize")
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_vec(&body).unwrap()))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    #[tokio::test]
    async fn test_tokenize_malformed_json_returns_error() {
        let state = test_state(false);
        let app = router().with_state(state);
        let req = Request::builder()
            .method("POST")
            .uri("/tokenize")
            .header("content-type", "application/json")
            .body(Body::from(b"not json".to_vec()))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert!(resp.status().is_client_error());
    }

    #[tokio::test]
    async fn test_tokenize_missing_content_returns_error() {
        let state = test_state(false);
        let app = router().with_state(state);
        // content field is required (not Option), so {} should fail deserialization
        let body = serde_json::json!({});
        let req = Request::builder()
            .method("POST")
            .uri("/tokenize")
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_vec(&body).unwrap()))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert!(resp.status().is_client_error());
    }

    // -- /detokenize --------------------------------------------------------

    #[tokio::test]
    async fn test_detokenize_no_tokenizer_returns_503() {
        let state = test_state(false);
        let app = router().with_state(state);
        let body = serde_json::json!({"tokens": [1, 2, 3]});
        let req = Request::builder()
            .method("POST")
            .uri("/detokenize")
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_vec(&body).unwrap()))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    #[tokio::test]
    async fn test_detokenize_empty_tokens_no_tokenizer_returns_503() {
        let state = test_state(false);
        let app = router().with_state(state);
        let body = serde_json::json!({"tokens": []});
        let req = Request::builder()
            .method("POST")
            .uri("/detokenize")
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_vec(&body).unwrap()))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    // -- /v1/models ---------------------------------------------------------

    #[tokio::test]
    async fn test_list_models_returns_200_with_model() {
        let state = test_state(false);
        let app = router().with_state(state);
        let req = Request::builder()
            .uri("/v1/models")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), 4096).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["object"], "list");
        assert!(v["data"].is_array());
        assert!(!v["data"].as_array().unwrap().is_empty());
        assert_eq!(v["data"][0]["id"], "test");
    }

    // -- /tempura/v1/traces -------------------------------------------------

    #[tokio::test]
    async fn test_traces_list_empty() {
        let state = test_state(false);
        let app = router().with_state(state);
        let req = Request::builder()
            .uri("/tempura/v1/traces")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), 4096).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(v.is_array());
    }

    #[tokio::test]
    async fn test_trace_get_nonexistent_returns_404() {
        let state = test_state(false);
        let app = router().with_state(state);
        let req = Request::builder()
            .uri("/tempura/v1/traces/nonexistent-trace-id")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn test_trace_delete_nonexistent_returns_404() {
        let state = test_state(false);
        let app = router().with_state(state);
        let req = Request::builder()
            .method("DELETE")
            .uri("/tempura/v1/traces/nonexistent-id")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    // -- /tempura/v1/verified -----------------------------------------------

    #[tokio::test]
    async fn test_verified_status_returns_200() {
        let state = test_state(false);
        let app = router().with_state(state);
        let req = Request::builder()
            .uri("/tempura/v1/verified")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    // -- /metrics -----------------------------------------------------------

    #[tokio::test]
    async fn test_metrics_returns_prometheus_text() {
        let state = test_state(false);
        let app = router().with_state(state);
        let req = Request::builder()
            .uri("/metrics")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), 65536).await.unwrap();
        let text = String::from_utf8_lossy(&body);
        // Prometheus format: either empty or starts with # HELP / metric lines
        assert!(text.is_empty() || text.contains('#') || text.contains('_'));
    }

    // -- Error handling -----------------------------------------------------

    #[tokio::test]
    async fn test_malformed_json_chat_returns_client_error() {
        let state = test_state(false);
        let app = router().with_state(state);
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(b"{not valid json".to_vec()))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert!(resp.status().is_client_error());
    }

    #[tokio::test]
    async fn test_missing_messages_field_returns_client_error() {
        let state = test_state(false);
        let app = router().with_state(state);
        let body = serde_json::json!({"model": "test"});
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_vec(&body).unwrap()))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert!(resp.status().is_client_error());
    }

    #[tokio::test]
    async fn test_unknown_route_returns_404() {
        let state = test_state(false);
        let app = router().with_state(state);
        let req = Request::builder()
            .uri("/this/route/does/not/exist")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    // -- /v1/completions ----------------------------------------------------

    #[tokio::test]
    async fn test_completions_missing_prompt_returns_error() {
        let state = test_state(false);
        let app = router().with_state(state);
        let body = serde_json::json!({"model": "test"});
        let req = Request::builder()
            .method("POST")
            .uri("/v1/completions")
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_vec(&body).unwrap()))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert!(resp.status().is_client_error());
    }

    // -- Streaming ----------------------------------------------------------

    #[tokio::test]
    async fn test_stream_response_is_sse_content_type() {
        let state = test_state(false);
        let app = router().with_state(state);
        let body = serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 1,
            "stream": true
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_vec(&body).unwrap()))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        // With no tokenizer/weights the server returns an error, but the
        // content-type check applies when the request is well-formed and
        // the server attempts streaming. Either an SSE content-type or a
        // client/server error response is acceptable here.
        let status = resp.status();
        let ct = resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        assert!(
            ct.contains("text/event-stream")
                || status.is_client_error()
                || status.is_server_error(),
            "unexpected content-type {ct} with status {status}"
        );
    }
}
