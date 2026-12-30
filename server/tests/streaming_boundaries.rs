//! E2 streaming-boundary tests (issue #38 class E2): drive the REAL
//! chat-streaming path end-to-end -- HTTP request -> in-code tokenizer ->
//! the engine loop -> the SSE relay in api.rs -- against a deterministic
//! tiny model, and pin the stream contracts that only the manual
//! scripts/pd-server-equivalence.sh checked before:
//!
//! (a) chunk-edge: the per-token deltas reassemble into exactly the
//!     full-sequence decode of the generated tokens;
//! (b) include_usage: the usage tail is the final JSON event before
//!     [DONE] and appears only when requested;
//! (c) stop sequences: the real stop path truncates mid-generation,
//!     the STREAM truncates too (issue #43 wired: the relay and the PD
//!     loop now consult `req.stop` through sse::StopSequenceFilter) --
//!     a stop spanning a chunk boundary is detected on the reassembled
//!     stream and the assembled content equals the non-streaming
//!     content exactly (mid-chunk, chunk-edge and include_usage-tail
//!     interactions each pinned);
//! (d) prefix-delta: server/src/sse.rs's PrefixDeltaAssembler carries
//!     the PD decode-role stream contract (unit + property tests live
//!     there, wired into pd.rs's stream loop).
//!
//! The tokenizer is built entirely in code (`from_gguf_metadata`, the
//! gpt2 byte-level class real GGUF BPE models carry) and the model is
//! `tiny_test()` with deterministic weights, so every test is
//! laptop-safe `cargo test` with no model file.

use std::collections::HashMap;
use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use tempura_engine::config::ModelConfig;
use tempura_engine::gguf_loader::GgufValue;
use tempura_engine::loader::{LoadError, WeightLoader};
use tempura_engine::pipeline::KernelPipeline;
use tempura_engine::session::InferenceSession;
use tempura_engine::tokenizer::{ChatMessageInput, Tokenizer};
use tempura_engine::trace::TraceLevel;
use tempura_engine::TransformerModel;
use tempura_kernels::SamplingParams;
use tempura_server::batch::BatchScheduler;
use tempura_server::engine_task::{EngineRequest, EngineTask};
use tempura_server::{AppState, CpuModel};
use tokio::sync::mpsc;
use tower::ServiceExt;

const WEIGHT_SEED: u64 = 6;
const REQUEST_SEED: u64 = 42;
const MAX_TOKENS: usize = 8;

// -- fixture: in-code gpt2 byte-level tokenizer ---------------------------

const IM_START_ID: u32 = 256;

fn byte_level_alphabet() -> Vec<String> {
    let initial: Vec<u32> = (33..=126).chain(161..=172).chain(174..=255).collect();
    let mut cs: Vec<u32> = initial.clone();
    let mut n = 0u32;
    for b in 0..256u32 {
        if !initial.contains(&b) {
            cs.push(256 + n);
            n += 1;
        }
    }
    cs.iter()
        .map(|c| char::from_u32(*c).expect("byte-level char").to_string())
        .collect()
}

fn gguf_metadata(with_think_special: bool) -> HashMap<String, GgufValue> {
    let mut tokens: Vec<GgufValue> = byte_level_alphabet()
        .into_iter()
        .map(GgufValue::String)
        .collect();
    tokens.push(GgufValue::String("<|im_start|>".to_string()));
    tokens.push(GgufValue::String("<|im_end|>".to_string()));
    let mut types: Vec<GgufValue> = (0..256).map(|_| GgufValue::U32(1)).collect();
    types.push(GgufValue::U32(3));
    types.push(GgufValue::U32(3));
    if with_think_special {
        // a registered think-open special switches the tokenizer to the
        // ChatML thinking template (built via concat! -- the literal is
        // load-bearing)
        tokens.push(GgufValue::String(concat!("<", "think", ">").to_string()));
        types.push(GgufValue::U32(3));
    }
    let mut md = HashMap::new();
    md.insert(
        "tokenizer.ggml.tokens".to_string(),
        GgufValue::Array(tokens),
    );
    md.insert(
        "tokenizer.ggml.token_type".to_string(),
        GgufValue::Array(types),
    );
    md.insert(
        "tokenizer.ggml.bos_token_id".to_string(),
        GgufValue::U32(IM_START_ID),
    );
    // no eos_token_id: the fixture must run to max_tokens (any id is
    // emittable; an eos match would end the stream early)
    md.insert(
        "tokenizer.ggml.model".to_string(),
        GgufValue::String("gpt2".to_string()),
    );
    md
}

// -- fixture: deterministic tiny model -------------------------------------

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

// -- harness ----------------------------------------------------------------

fn build_model(vocab_size: usize) -> CpuModel {
    let mut config = ModelConfig::tiny_test();
    // the tokenizer fixture carries 258 entries (256 byte-level chars +
    // two specials; +1 with the think special) -- the model's embedding
    // and logits must cover every id the tokenizer can emit, or the
    // forward panics on the first out-of-range id
    config.vocab_size = vocab_size;
    let mut model = TransformerModel::new(config.clone(), KernelPipeline::cpu_verified());
    let loader = DeterministicWeightLoader::from_config(&config, WEIGHT_SEED);
    model.load_weights(&loader).expect("weights load");
    model
}

fn fixture_vocab_size(with_think_special: bool) -> usize {
    258 + with_think_special as usize
}

fn test_state(with_think_special: bool) -> AppState {
    let tokenizer = Tokenizer::from_gguf_metadata(&gguf_metadata(with_think_special))
        .expect("in-code tokenizer");

    let prometheus_builder = metrics_exporter_prometheus::PrometheusBuilder::new();
    let metrics_handle = prometheus_builder.install_recorder().unwrap_or_else(|_| {
        metrics_exporter_prometheus::PrometheusBuilder::new()
            .build_recorder()
            .handle()
    });

    let scheduler = Arc::new(std::sync::Mutex::new(BatchScheduler::new(4, 128, 4)));
    let (engine_tx, engine_rx) = mpsc::channel::<EngineRequest>(16);
    let engine_model: Arc<dyn tempura_engine::InferenceModel> =
        Arc::new(build_model(fixture_vocab_size(with_think_special)));
    let engine_scheduler = Arc::clone(&scheduler);
    std::thread::Builder::new()
        .name("test-engine".to_string())
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            EngineTask::new(engine_model, None, engine_rx, engine_scheduler).run();
        })
        .expect("spawn engine thread");

    AppState {
        model: Arc::new(build_model(fixture_vocab_size(with_think_special))),
        tokenizer: Some(Arc::new(tokenizer)),
        model_id: "test".to_string(),
        scheduler,
        trace_store: Arc::new(tokio::sync::Mutex::new(
            tempura_server::trace_store::TraceStore::new(10),
        )),
        metrics_handle,
        request_timeout: std::time::Duration::from_secs(120),
        api_key: None,
        engine_tx: Arc::new(engine_tx),
        context_limit: None,
        #[cfg(feature = "nixl")]
        pd: None,
        #[cfg(feature = "nixl")]
        tp: None,
    }
}

fn chat_request_body(user_msg: &str, extra: serde_json::Value) -> serde_json::Value {
    let mut body = serde_json::json!({
        "model": "test",
        "messages": [{"role": "user", "content": user_msg}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
        "seed": REQUEST_SEED,
        "stream": true,
        "timeout_secs": 60,
    });
    if let (Some(obj), Some(extra_obj)) = (body.as_object_mut(), extra.as_object()) {
        for (k, v) in extra_obj {
            obj.insert(k.clone(), v.clone());
        }
    }
    body
}

async fn post_chat(state: &AppState, body: serde_json::Value) -> (StatusCode, String, Vec<String>) {
    let app = tempura_server::api::router().with_state(state.clone());
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_vec(&body).unwrap()))
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    let status = resp.status();
    let ct = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20)
        .await
        .expect("collect response body");
    (status, ct, sse_data_events(&bytes))
}

async fn post_chat_body(
    state: &AppState,
    body: serde_json::Value,
) -> (StatusCode, String, Vec<u8>) {
    let app = tempura_server::api::router().with_state(state.clone());
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_vec(&body).unwrap()))
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    let status = resp.status();
    let ct = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20)
        .await
        .expect("collect response body");
    (status, ct, bytes.to_vec())
}

/// Parse an SSE body into its `data:` payloads (keep-alive comment lines
/// are ignored; every event this relay emits is single-line).
fn sse_data_events(body: &[u8]) -> Vec<String> {
    let text = std::str::from_utf8(body).expect("sse body utf8");
    let mut events = Vec::new();
    for block in text.split("\n\n") {
        for line in block.lines() {
            if let Some(data) = line.strip_prefix("data: ") {
                events.push(data.to_string());
            }
        }
    }
    events
}

/// The tokens a greedy request produces. The engine loop's per-session
/// stepping and `TransformerModel::generate` share the greedy path
/// (pd.rs pins their equivalence for this model class).
fn oracle_tokens(state: &AppState, user_msg: &str, enable_thinking: Option<bool>) -> Vec<u32> {
    let tokenizer = state.tokenizer.as_ref().unwrap();
    let messages = vec![ChatMessageInput {
        role: "user".to_string(),
        content: user_msg.to_string(),
        ..Default::default()
    }];
    let prompt = tokenizer
        .apply_chat_template_with_opts(&messages, true, &[], enable_thinking, None)
        .unwrap();
    let ids = tokenizer.encode(&prompt).unwrap();
    let config = state.model.config();
    let mut session = InferenceSession::new(&config, TraceLevel::Off, REQUEST_SEED);
    let params = SamplingParams {
        temperature: 0.0,
        top_k: 50,
        top_p: 1.0,
        ..SamplingParams::default()
    };
    state.model.generate(
        &mut session,
        &ids,
        MAX_TOKENS,
        &params,
        tokenizer.eos_token_id(),
    )
}

fn assert_stream_wellformed(events: &[String]) -> Vec<serde_json::Value> {
    let (last, rest) = events.split_last().expect("stream must not be empty");
    assert_eq!(last, "[DONE]", "stream must terminate with [DONE]");
    rest.iter()
        .map(|e| {
            serde_json::from_str::<serde_json::Value>(e)
                .unwrap_or_else(|err| panic!("malformed SSE data event {e:?}: {err}"))
        })
        .collect()
}

// -- (a) chunk-edge reassembly ----------------------------------------------

#[tokio::test]
async fn stream_chunks_reassemble_exactly_the_full_decode() {
    let state = test_state(false);
    let msg = "The capital of France is";

    let (status, ct, events) =
        post_chat(&state, chat_request_body(msg, serde_json::json!({}))).await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        ct.starts_with("text/event-stream"),
        "streaming response must be SSE, got {ct}"
    );

    let chunks = assert_stream_wellformed(&events);

    // every chunk is a chat.completion.chunk with a consistent id
    for c in &chunks {
        assert_eq!(c["object"], "chat.completion.chunk");
        assert!(c["id"].as_str().unwrap().starts_with("chatcmpl-"));
    }

    // plain template (no think special): all deltas are content deltas,
    // one per generated token
    let contents: Vec<&str> = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(
        contents.len(),
        MAX_TOKENS,
        "one content chunk per generated token"
    );

    // (a) chunk-edge reassembly: the deltas concatenated equal the
    // full-sequence decode of the generated tokens exactly -- content
    // split across chunk boundaries reassembles with nothing lost,
    // duplicated or reordered
    let assembled: String = contents.concat();
    let generated = oracle_tokens(&state, msg, None);
    let expected = state
        .tokenizer
        .as_ref()
        .unwrap()
        .decode_keep_special(&generated)
        .expect("oracle decode");
    assert_eq!(assembled, expected, "stream reassembly diverged");
}

// -- (b) include_usage tail ---------------------------------------------------

#[tokio::test]
async fn stream_include_usage_tail_is_final_event_and_only_when_requested() {
    let state = test_state(false);
    let msg = "hello";

    // WITH include_usage: the usage chunk is the final JSON event
    let (status, _, events) = post_chat(
        &state,
        chat_request_body(
            msg,
            serde_json::json!({"stream_options": {"include_usage": true}}),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let chunks = assert_stream_wellformed(&events);
    let (last_json, content_chunks) = chunks.split_last().unwrap();
    let usage = last_json["usage"]
        .as_object()
        .expect("final event must carry usage when include_usage is set");
    assert!(
        last_json["choices"]
            .as_array()
            .expect("usage chunk choices")
            .is_empty(),
        "the usage tail carries no choices"
    );
    assert!(!content_chunks.is_empty());
    for c in content_chunks {
        assert!(
            c.get("usage").is_none(),
            "no chunk before the tail may carry usage"
        );
    }
    let n_content = content_chunks
        .iter()
        .filter(|c| c["choices"][0]["delta"]["content"].as_str().is_some())
        .count();
    let prompt_tokens = encoded_prompt_len(&state, msg, None);
    assert_eq!(usage["prompt_tokens"].as_u64().unwrap(), prompt_tokens);
    assert_eq!(
        usage["completion_tokens"].as_u64().unwrap(),
        n_content as u64
    );
    assert_eq!(
        usage["total_tokens"].as_u64().unwrap(),
        prompt_tokens + n_content as u64
    );

    // WITHOUT stream_options: no event carries usage; the last JSON
    // event is a content chunk
    let (status, _, events) =
        post_chat(&state, chat_request_body(msg, serde_json::json!({}))).await;
    assert_eq!(status, StatusCode::OK);
    let chunks = assert_stream_wellformed(&events);
    for c in &chunks {
        assert!(
            c.get("usage").is_none(),
            "usage must not appear unrequested"
        );
    }
    let (last_json, _) = chunks.split_last().unwrap();
    assert!(
        last_json["choices"][0]["delta"]["content"]
            .as_str()
            .is_some(),
        "without include_usage the tail is a content chunk"
    );
}

fn encoded_prompt_len(state: &AppState, user_msg: &str, enable_thinking: Option<bool>) -> u64 {
    let tokenizer = state.tokenizer.as_ref().unwrap();
    let messages = vec![ChatMessageInput {
        role: "user".to_string(),
        content: user_msg.to_string(),
        ..Default::default()
    }];
    tokenizer
        .encode(
            &tokenizer
                .apply_chat_template_with_opts(&messages, true, &[], enable_thinking, None)
                .unwrap(),
        )
        .unwrap()
        .len() as u64
}

// -- (c) stop sequences --------------------------------------------------------

#[tokio::test]
async fn stop_sequence_mid_stream_truncates_and_tail_stays_wellformed() {
    let state = test_state(false);
    let msg = "The capital of France is";

    // oracle: the full greedy text and a stop window that spans a chunk
    // boundary (across two consecutive token decodes)
    let generated = oracle_tokens(&state, msg, None);
    let full = state
        .tokenizer
        .as_ref()
        .unwrap()
        .decode_keep_special(&generated)
        .expect("oracle decode");
    let per_token: Vec<String> = generated
        .iter()
        .map(|t| {
            state
                .tokenizer
                .as_ref()
                .unwrap()
                .decode_keep_special(&[*t])
                .expect("per-token decode")
        })
        .collect();
    assert!(
        per_token.len() >= 4 && per_token.iter().all(|t| !t.is_empty()),
        "need non-trivial tokens to span boundaries"
    );
    // byte offsets of the chunk boundaries in the reassembled text
    let mut boundaries = Vec::new();
    let mut off = 0usize;
    for t in &per_token {
        off += t.len();
        boundaries.push(off);
    }
    let b = boundaries[2]; // end of token 2 == start of token 3
    let stop = full[b - 2..b + 2].to_string();
    let stop_pos = full
        .find(&stop)
        .expect("stop window occurs in the generated text");

    // (c) the REAL stop path (non-streaming) truncates mid-generation
    // at the first occurrence and reports finish_reason "stop"
    let (status, _, body) = post_chat_body(
        &state,
        chat_request_body(msg, serde_json::json!({"stop": stop, "stream": false})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let resp: serde_json::Value = serde_json::from_slice(&body).unwrap();
    let content = resp["choices"][0]["message"]["content"].as_str().unwrap();
    assert_eq!(content, &full[..stop_pos], "stop truncation diverged");
    assert_eq!(resp["choices"][0]["finish_reason"], "stop");

    // (c) streaming with the same stop: the stream truncates at the stop
    // sequence (issue #43 wired) -- the assembled stream equals the
    // non-streaming content EXACTLY even though the stop spans chunk
    // boundaries (the holdback keeps the partial stop prefix client-invisible),
    // the final JSON event carries finish_reason "stop", and the tail
    // stays well-formed.
    let (status, _, events) = post_chat(
        &state,
        chat_request_body(msg, serde_json::json!({"stop": stop})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let chunks = assert_stream_wellformed(&events);
    let assembled: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(
        assembled, content,
        "streaming stop truncation must equal the non-streaming content"
    );
    assert_eq!(&full[..stop_pos], content);
    // the client learns the stream was stop-truncated from the finish
    // chunk -- the last JSON event of a stopped stream
    let (last_json, _) = chunks.split_last().unwrap();
    assert_eq!(
        last_json["choices"][0]["finish_reason"], "stop",
        "a stop-truncated stream ends with a finish_reason=stop chunk"
    );
}

// -- (c2) stop at a chunk edge ---------------------------------------------

#[tokio::test]
async fn stop_at_chunk_edge_swallows_the_completing_chunk() {
    let state = test_state(false);
    let msg = "The capital of France is";

    // oracle: a 1-byte stop that first occurs as an ENTIRE single chunk
    // (completes exactly at the chunk edge -- the completing chunk is
    // swallowed whole, its delta emits nothing)
    let generated = oracle_tokens(&state, msg, None);
    let full = state
        .tokenizer
        .as_ref()
        .unwrap()
        .decode_keep_special(&generated)
        .expect("oracle decode");
    let per_token: Vec<String> = generated
        .iter()
        .map(|t| {
            state
                .tokenizer
                .as_ref()
                .unwrap()
                .decode_keep_special(&[*t])
                .expect("per-token decode")
        })
        .collect();
    let mut boundaries = Vec::new();
    let mut off = 0usize;
    for t in &per_token {
        off += t.len();
        boundaries.push(off);
    }
    let k = (1..per_token.len())
        .find(|&k| !full[..boundaries[k - 1]].contains(per_token[k].as_str()))
        .expect("fixture must emit a token whose text first occurs at chunk k");
    let stop = per_token[k].clone();
    let stop_pos = full.find(&stop).expect("stop occurs in the generated text");
    assert_eq!(
        stop_pos,
        boundaries[k - 1],
        "fixture drift: stop must first occur as the whole chunk k"
    );

    let (status, _, events) = post_chat(
        &state,
        chat_request_body(msg, serde_json::json!({"stop": stop})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let chunks = assert_stream_wellformed(&events);
    let contents: Vec<&str> = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect();
    let assembled: String = contents.concat();
    assert_eq!(assembled, &full[..stop_pos]);
    // the chunks 0..k-1 emitted, the completing chunk k emitted nothing
    assert_eq!(contents.len(), k);
    let (last_json, _) = chunks.split_last().unwrap();
    assert_eq!(last_json["choices"][0]["finish_reason"], "stop");
}

// -- (c3) stop x include_usage tail interaction -----------------------------

#[tokio::test]
async fn stop_truncation_keeps_the_usage_tail_contract() {
    let state = test_state(false);
    let msg = "The capital of France is";

    // oracle: the boundary-spanning stop window from (c) plus
    // include_usage -- the usage tail contract (b) must survive stop
    // truncation: usage stays the FINAL JSON event, the finish chunk
    // ("stop") sits right before it, and completion_tokens counts the
    // tokens the relay processed up to and including the
    // stop-completing one (the non-streaming shape counts every
    // generated token -- the relay stops pulling at the match).
    let generated = oracle_tokens(&state, msg, None);
    let full = state
        .tokenizer
        .as_ref()
        .unwrap()
        .decode_keep_special(&generated)
        .expect("oracle decode");
    let per_token: Vec<String> = generated
        .iter()
        .map(|t| {
            state
                .tokenizer
                .as_ref()
                .unwrap()
                .decode_keep_special(&[*t])
                .expect("per-token decode")
        })
        .collect();
    let mut boundaries = Vec::new();
    let mut off = 0usize;
    for t in &per_token {
        off += t.len();
        boundaries.push(off);
    }
    let b = boundaries[2];
    let stop = full[b - 2..b + 2].to_string();
    let stop_pos = full
        .find(&stop)
        .expect("stop window occurs in the generated text");
    // the token whose arrival completes the first occurrence
    let completing_tok = boundaries
        .iter()
        .position(|&e| full[..e].contains(stop.as_str()))
        .expect("the stop completes within the generated text");

    let (status, _, events) = post_chat(
        &state,
        chat_request_body(
            msg,
            serde_json::json!({"stop": stop, "stream_options": {"include_usage": true}}),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let chunks = assert_stream_wellformed(&events);
    let (last_json, rest) = chunks.split_last().unwrap();
    let usage = last_json["usage"]
        .as_object()
        .expect("usage chunk stays the final JSON event under stop truncation");
    assert!(last_json["choices"]
        .as_array()
        .expect("usage chunk choices")
        .is_empty());
    let (finish_chunk, content_chunks) = rest.split_last().unwrap();
    assert_eq!(
        finish_chunk["choices"][0]["finish_reason"], "stop",
        "the finish chunk sits right before the usage tail"
    );
    let assembled: String = content_chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(assembled, &full[..stop_pos]);
    let prompt_tokens = encoded_prompt_len(&state, msg, None);
    assert_eq!(usage["prompt_tokens"].as_u64().unwrap(), prompt_tokens);
    assert_eq!(
        usage["completion_tokens"].as_u64().unwrap(),
        (completing_tok + 1) as u64,
        "completion_tokens counts the tokens processed through the stop-completing one"
    );
    assert_eq!(
        usage["total_tokens"].as_u64().unwrap(),
        prompt_tokens + completing_tok as u64 + 1
    );
}

// -- thinking-mode stream (holdback boundary + flush tail) ---------------------

#[tokio::test]
async fn stream_thinking_mode_reassembles_through_holdback_and_flush() {
    // the thinking tokenizer fixture + enable_thinking opens the think
    // block in the generation prompt: the relay starts in reasoning
    // mode, holds back boundary-candidate tails, and flushes the rest
    // at end of stream -- the reasoning deltas must still reassemble
    // exactly.
    let state = test_state(true);
    let msg = "hello";

    let (status, ct, events) = post_chat(
        &state,
        chat_request_body(msg, serde_json::json!({"enable_thinking": true})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(ct.starts_with("text/event-stream"));

    let chunks = assert_stream_wellformed(&events);
    let reasoning: String = chunks
        .iter()
        .filter_map(|c| {
            c["choices"][0]["delta"]["reasoning_content"]
                .as_str()
                .map(|s| {
                    assert!(
                        c["choices"][0]["delta"]["content"].is_null(),
                        "reasoning chunks must not carry content"
                    );
                    s
                })
        })
        .collect();
    for c in &chunks {
        assert!(
            c["choices"][0]["delta"]["content"].is_null(),
            "thinking mode emits only reasoning deltas"
        );
    }

    let generated = oracle_tokens(&state, msg, Some(true));
    let expected = state
        .tokenizer
        .as_ref()
        .unwrap()
        .decode_keep_special(&generated)
        .expect("oracle decode");
    assert_eq!(
        reasoning, expected,
        "reasoning deltas + flush tail must reassemble the full decode"
    );
}
