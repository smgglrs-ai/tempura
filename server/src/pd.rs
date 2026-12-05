//! Prefill/decode (p24) server coordinator, v1.
//!
//! Design (smallest correct slice: the client talks to ONE endpoint, the
//! DECODE-role server; the prefill worker is triggered over HTTP):
//!   client -> decode /v1/completions -> decode binds its NIXL sidecar,
//!   POSTs /tempura/v1/pd/prefill on the prefill server (token ids + seed),
//!   prefill runs the local forward and ships the session KV via NIXL/UCX
//!   to the decode sidecar, decode hydrates and decodes.
//!
//! v1 limits (enforced or documented, do not paper over):
//! - ONE in-flight session per role (the backend's one-flush single-slot
//!   arena; a concurrent request gets HTTP 409).
//! - /v1/completions only, non-streaming, n=1, no logprobs; chat
//!   completions on a pd server return 501.
//! - CPU models only (--device cpu); the paged-cache path, batch and
//!   speculative decode stay on the monolithic server.
//! - The internal /tempura/v1/pd/* routes bypass API-key auth (trusted
//!   cluster-internal channel, same tier as the NIXL sidecar itself).
//! - BitNet persistent-thread decode models (TL2/I2S) are out of scope:
//!   the monolithic generate() has a fused greedy path there that this
//!   coordinator does not replicate.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::extract::{State, Json};
use axum::http::StatusCode;
use serde::{Deserialize, Serialize};
use tempura_engine::model::argmax;
use tempura_engine::net_transfer::{
    header_from_session, session_to_pages, ReceiverState, SessionReceiver, TransferEndpoint,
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
    /// v1: single in-flight session per role (one flush in flight).
    pub busy: tokio::sync::Mutex<()>,
}

#[derive(Deserialize)]
pub struct PdPrefillRequest {
    pub prompt_tokens: Vec<u32>,
    pub seed: u64,
}

#[derive(Serialize)]
pub struct PdPrefillResponse {}

/// Internal trigger: run the local prefill and ship the session KV to the
/// decode worker's sidecar. Blocks until the NIXL flush completes.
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
    let _guard = pd.busy.try_lock().map_err(|_| {
        (
            StatusCode::CONFLICT,
            "another prefill session is in flight (v1: single-session pd)".into(),
        )
    })?;

    let model = Arc::clone(&pd.model);
    let config = pd.config.clone();
    let peer = pd.peer;
    let prompt_tokens = req.prompt_tokens;
    let seed = req.seed;

    tokio::task::spawn_blocking(move || {
        let mut session = InferenceSession::new(&config, TraceLevel::Off, seed);
        let logits = model.forward(&mut session, &prompt_tokens);
        let transfer = session.to_transfer_with_logits(logits);

        let mut sender =
            NixlSender::new("pd_srv_tx", "pd_srv_rx", &MdExchange::tcp(peer))
                .map_err(|e| format!("nixl sender: {e}"))?;
        sender
            .send_header(&header_from_session(&transfer, PAGE_BLOCK_SIZE))
            .map_err(|e| format!("send header: {e}"))?;
        sender
            .send_pages(session_to_pages(&transfer, PAGE_BLOCK_SIZE))
            .map_err(|e| format!("send pages: {e}"))?;
        sender.flush().map_err(|e| format!("flush: {e}"))?;
        Ok::<(), String>(())
    })
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("join: {e}")))?
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))?;

    Ok(Json(PdPrefillResponse {}))
}

/// Decode-role /v1/completions: hydrate the session the prefill worker
/// ships, decode, and return a normal completion response.
pub async fn completions_pd(
    state: &AppState,
    pd: &Arc<PdCoordinator>,
    req: CompletionRequest,
    token_ids: Vec<u32>,
    params: SamplingParams,
) -> Result<Json<CompletionResponse>, (StatusCode, String)> {
    if pd.role != PdRole::Decode {
        return Err((
            StatusCode::NOT_IMPLEMENTED,
            "this is a --pd-role prefill worker: send completion requests to \
             the decode worker's endpoint".into(),
        ));
    }
    if req.stream {
        return Err((
            StatusCode::NOT_IMPLEMENTED,
            "pd v1 supports non-streaming completions only".into(),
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

    let _guard = pd.busy.try_lock().map_err(|_| {
        (
            StatusCode::CONFLICT,
            "another pd session is in flight (v1: single-session pd)".into(),
        )
    })?;

    let tokenizer = state.tokenizer.as_ref().ok_or((
        StatusCode::SERVICE_UNAVAILABLE,
        "No tokenizer loaded".into(),
    ))?;
    let eos_token = tokenizer.eos_token_id();
    let seed = req.seed.unwrap_or(42);
    let max_tokens = req.max_tokens as usize;

    let sidecar = pd.sidecar;
    let hydrate = tokio::task::spawn_blocking(move || -> Result<SessionTransfer, String> {
        let receiver =
            NixlReceiver::new("pd_srv_rx", &MdExchange::tcp(sidecar))
                .map_err(|e| format!("nixl receiver: {e}"))?;
        let mut rx = SessionReceiver::new(Box::new(receiver));
        let deadline = Instant::now() + HYDRATION_TIMEOUT;
        loop {
            rx.step().map_err(|e| format!("receive: {e}"))?;
            if rx.state() == ReceiverState::Hydrated {
                break;
            }
            if Instant::now() >= deadline {
                return Err("hydration timed out".into());
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        rx.into_session().map_err(|e| format!("assemble: {e}"))
    });

    let trigger_body = serde_json::json!({ "prompt_tokens": token_ids, "seed": seed });
    let peer = pd.peer;
    let trigger = tokio::task::spawn_blocking(move || {
        http_post_json(peer, "/tempura/v1/pd/prefill", &trigger_body.to_string())
    });
    trigger
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("join: {e}")))?
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))?;
    let transfer = hydrate
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("join: {e}")))?
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))?;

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
    Ok(Json(CompletionResponse {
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
    }))
}

/// Decode from a hydrated transfer, replicating `TransformerModel::generate`
/// after the prefill forward (greedy: argmax, matching generate's greedy
/// tail; sampled: the sampler chain over the transfer's rng).
pub fn decode_from_transfer(
    model: &CpuModel,
    config: &tempura_engine::ModelConfig,
    transfer: SessionTransfer,
    max_new_tokens: usize,
    params: &SamplingParams,
    eos_token: Option<u32>,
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
    }
    generated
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
    fn role_parses() {
        assert_eq!(PdRole::parse("prefill"), Some(PdRole::Prefill));
        assert_eq!(PdRole::parse("decode"), Some(PdRole::Decode));
        assert_eq!(PdRole::parse("monolith"), None);
    }
}
