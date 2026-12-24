//! Two-process prefill/decode disaggregation over NIXL (p24 acceptance).
//!
//! Run modes:
//!   nixl_pd local <dir>                 -- single-process reference tokens
//!   nixl_pd decode <dir> <n_tokens>     -- decode worker (announces first)
//!   nixl_pd prefill <dir> <n_tokens>    -- prefill worker, ships KV, exits
//!
//! Gate: scripts/pd-network-equivalence.sh compares all three outputs.
//! Requires the `nixl` feature and a local NIXL+UCX install (see
//! docs/status 2026-12-04 for the build recipe and env).

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::collections::HashMap;
use std::time::{Duration, Instant};

use tempura_engine::config::ModelConfig;
use tempura_engine::disaggregated::{
    DecodeWorker, LocalDecodeWorker, LocalPrefillWorker, PrefillWorker,
};
use tempura_engine::loader::WeightLoader;
use tempura_engine::model::TransformerModel;
use tempura_engine::net_transfer::{
    header_from_session, session_to_pages, ReceiverState, SessionReceiver, TransferEndpoint,
};
use tempura_engine::nixl_backend::{MdExchange, NixlReceiver, NixlSender};
use tempura_engine::pipeline::KernelPipeline;
use tempura_engine::session::SessionTransfer;
use tempura_kernels::sampling::SamplingParams;

const PROMPT: &[u32] = &[1, 2, 3];
const SEED: u64 = 42;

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
    fn load_tensor(&self, name: &str) -> Result<Vec<f32>, tempura_engine::loader::LoadError> {
        self.tensors
            .get(name)
            .cloned()
            .ok_or_else(|| tempura_engine::loader::LoadError::MissingTensor(name.to_string()))
    }

    fn tensor_names(&self) -> Vec<String> {
        self.tensors.keys().cloned().collect()
    }
}

fn build_model() -> (
    ModelConfig,
    std::sync::Arc<
        TransformerModel<
            tempura_kernels::attention::CpuAttentionPrefillTwin,
            tempura_kernels::rmsnorm::CpuRMSNorm,
            tempura_kernels::rope::CpuRoPE,
            tempura_kernels::matmul::CpuMatMul,
            tempura_kernels::sampling::CpuSampler,
        >,
    >,
) {
    let config = ModelConfig::tiny_test();
    let pipeline = KernelPipeline::cpu_verified();
    let mut model = TransformerModel::new(config.clone(), pipeline);
    let loader = DeterministicWeightLoader::from_config(&config, 42);
    model.load_weights(&loader).unwrap();
    (config, std::sync::Arc::new(model))
}

fn params() -> SamplingParams {
    SamplingParams {
        temperature: 0.0,
        top_k: 50,
        top_p: 1.0,
        ..SamplingParams::default()
    }
}

fn demo_guard(transfer: &SessionTransfer) {
    // identical shape assertions on both ends: same config -> same cache dims
    assert_eq!(transfer.cache.num_layers, 2);
    assert_eq!(transfer.cache.seq_len, PROMPT.len());
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(String::as_str).unwrap_or("local");
    let dir = args
        .get(2)
        .cloned()
        .unwrap_or_else(|| "/tmp/opencode/pd-md".into());
    let n_tokens: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(5);
    // optional 4th arg: host:port switches MdExchange from file-dir to TCP
    // (cross-host). decode BINDS it; prefill CONNECTS to it. Hostnames are
    // resolved (SocketAddr::parse rejects them).
    let tcp: Option<std::net::SocketAddr> = args.get(4).and_then(|s| {
        if let Ok(a) = s.parse() {
            return Some(a);
        }
        use std::net::ToSocketAddrs;
        s.to_socket_addrs().ok().and_then(|mut it| it.next())
    });

    let exchange = match tcp {
        Some(addr) => MdExchange::tcp(addr),
        None => {
            std::fs::create_dir_all(&dir).unwrap();
            MdExchange::dir(&dir)
        }
    };

    match mode {
        "local" => {
            let (config, model) = build_model();
            let mut session = tempura_engine::session::InferenceSession::new(
                &config,
                tempura_engine::trace::TraceLevel::Off,
                SEED,
            );
            let tokens = model.generate(&mut session, PROMPT, n_tokens, &params(), None);
            println!("TOKENS {:?}", tokens);
        }
        "prefill" => {
            let (config, model) = build_model();
            let prefill = LocalPrefillWorker::new(model, config);
            let transfer = prefill.prefill(PROMPT, SEED);
            demo_guard(&transfer);

            let mut sender = NixlSender::new("pd_tx", "pd_rx", &exchange).unwrap();
            sender
                .send_header(&header_from_session(&transfer, 4, 0))
                .unwrap();
            sender.send_pages(session_to_pages(&transfer, 4)).unwrap();
            sender.flush().unwrap();
            println!("PREFILL-DONE pages shipped");
        }
        "decode" => {
            let (config, model) = build_model();
            let receiver = NixlReceiver::new("pd_rx", &exchange).unwrap();
            let mut rx = SessionReceiver::new(Box::new(receiver));
            let deadline = Instant::now() + Duration::from_secs(120);
            loop {
                rx.step().unwrap();
                if rx.state() == ReceiverState::Hydrated {
                    break;
                }
                assert!(Instant::now() < deadline, "hydration timed out");
                std::thread::sleep(Duration::from_millis(10));
            }
            let transfer = rx.into_session().unwrap();
            demo_guard(&transfer);

            let decode = LocalDecodeWorker::new(model, config);
            let tokens = decode.decode(transfer, n_tokens, &params(), None);
            println!("TOKENS {:?}", tokens);
        }
        other => panic!("unknown mode {other:?}: local|prefill|decode"),
    }
}
