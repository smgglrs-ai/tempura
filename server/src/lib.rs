#![allow(dead_code, unused_imports)]
pub mod api;
pub mod auth;
pub mod batch;
pub mod engine_task;
#[cfg(feature = "nixl")]
pub mod pd;
#[cfg(feature = "cutile")]
pub mod prefix_store;
pub mod replay;
pub mod sse;
pub mod thinking;
#[cfg(feature = "nixl")]
pub mod tp;
pub mod trace_store;

use clap::Args;
use metrics_exporter_prometheus::PrometheusHandle;
use std::path::Path;
use std::sync::Arc;
use tempura_engine::pipeline::KernelPipeline;
use tempura_engine::tokenizer::Tokenizer;
use tempura_engine::{ModelConfig, TransformerModel};
use tokio::sync::Mutex;
use tower_http::cors::CorsLayer;
use tracing_subscriber::EnvFilter;

pub type CpuModel = TransformerModel<
    tempura_kernels::attention::CpuAttentionPrefillTwin,
    tempura_kernels::rmsnorm::CpuRMSNorm,
    tempura_kernels::rope::CpuRoPE,
    tempura_kernels::matmul::CpuMatMul,
    tempura_kernels::sampling::CpuSampler,
>;

#[derive(Clone)]
pub struct AppState {
    pub model: Arc<dyn tempura_engine::InferenceModel>,
    pub tokenizer: Option<Arc<Tokenizer>>,
    pub model_id: String,
    /// Shared between the HTTP layer (gauges, acquire_slot) and the
    /// engine thread.  std::sync::Mutex: guards are never held across
    /// .await points.
    pub scheduler: Arc<std::sync::Mutex<batch::BatchScheduler>>,
    pub trace_store: Arc<Mutex<trace_store::TraceStore>>,
    pub metrics_handle: PrometheusHandle,
    pub request_timeout: std::time::Duration,
    pub api_key: Option<String>,
    pub engine_tx: Arc<tokio::sync::mpsc::Sender<engine_task::EngineRequest>>,
    /// #52: the npu blob's hard context bound (prompt + generation must
    /// fit the blob's static KV window). None = no device bound (the
    /// CPU/GPU paths keep their existing admission semantics).
    pub context_limit: Option<usize>,
    #[cfg(feature = "nixl")]
    pub pd: Option<Arc<pd::PdCoordinator>>,
    /// TP round 26: multi-rank serving over the sharded forward. Present
    /// on rank 0 only (workers never start the HTTP stack).
    #[cfg(feature = "nixl")]
    pub tp: Option<Arc<tp::TpServe>>,
}

#[derive(Args, Debug)]
pub struct ServeArgs {
    #[arg(long, default_value = "0.0.0.0")]
    host: String,

    #[arg(long, default_value_t = 8080)]
    port: u16,

    #[arg(long, help = "Path to model weights (safetensors or GGUF)")]
    model: Option<String>,

    #[arg(long, help = "Path to tokenizer.json")]
    tokenizer: Option<String>,

    #[arg(
        long,
        default_value = "llama2-7b",
        help = "Model config preset: llama2-7b, micro-llama, tiny-test"
    )]
    model_config: String,

    #[arg(long, default_value_t = 32, help = "Maximum batch size")]
    max_batch_size: usize,

    #[arg(long, default_value_t = 4096, help = "Maximum sequence length")]
    max_seq_len: usize,

    #[arg(long, default_value_t = 100, help = "Maximum stored traces")]
    max_traces: usize,

    #[arg(
        long,
        default_value_t = 30,
        help = "Graceful shutdown timeout in seconds"
    )]
    shutdown_timeout: u64,

    #[arg(
        long,
        default_value_t = 300,
        help = "Default request timeout in seconds"
    )]
    request_timeout_secs: u64,

    #[arg(
        long,
        help = "OTLP gRPC endpoint for OpenTelemetry export (e.g. http://localhost:4317)"
    )]
    otlp_endpoint: Option<String>,

    #[arg(long, default_value = "cpu", help = "Device: cpu or cuda")]
    device: String,

    #[arg(
        long,
        default_value = "auto",
        help = "Attention mode: auto, naive-f32, naive-f16, flash-f32, flash-f16"
    )]
    attn_mode: String,

    #[arg(
        long,
        help = "API key required on all non-health requests (overrides TEMPURA_API_KEY env var)"
    )]
    api_key: Option<String>,

    #[arg(
        long,
        help = "Path to a small draft model (GGUF) for speculative decoding. \
                Must share the target's tokenizer/vocab (e.g. Llama-3.2-1B \
                for Llama-3.1-8B). Unset = speculation off (the default). \
                Greedy requests only (v1); sampled requests decode normally."
    )]
    draft_model: Option<String>,

    #[arg(
        long,
        help = "Path to an EAGLE-3 head checkpoint directory (speculators \
                format: config.json + model.safetensors, e.g. RedHatAI/\
                Llama-3.1-8B-Instruct-speculator.eagle3). Rides the target's \
                hidden states for nearly-free drafting; SOLO decode path only \
                (multi-client batches keep plain decode). Unset = off."
    )]
    eagle_head: Option<String>,

    #[arg(
        long,
        help = "Prefill/decode disaggregation role: prefill or decode. \
                Unset (default) = monolithic server, unchanged. Requires \
                building with --features nixl and --device cpu."
    )]
    pd_role: Option<String>,

    #[arg(
        long,
        help = "PD peer address. prefill role: the decode worker's NIXL \
                sidecar (host:port). decode role: the prefill worker's \
                HTTP API (host:port)."
    )]
    pd_peer: Option<String>,

    #[arg(
        long,
        default_value = "0.0.0.0:9761",
        help = "PD decode role only: the NIXL MdExchange::Tcp sidecar bind \
                address (the prefill worker connects here)."
    )]
    pd_sidecar: String,

    #[arg(
        long,
        help = "PD decode role only: hydration timeout in seconds (the wait \
                for the prefill worker to compute and ship the session KV). \
                Default: DERIVED per request — 120s floor + 250ms/token \
                prefill allowance + the KV wire time at a conservative \
                8 MiB/s floor — so long prefills no longer fail where the \
                monolithic server succeeds. Pin a value to override."
    )]
    pd_hydration_timeout: Option<f64>,

    #[arg(
        long,
        help = "PD decode role only: place the NIXL arrival arena in GPU \
                memory (requires --features nixl-vram; senders Write \
                host->device through UCX-CUDA, the KV lands next to a GPU \
                decoder)."
    )]
    pd_vram_arena: bool,

    #[arg(
        long,
        default_value_t = 1,
        help = "Tensor-parallel world size (TP round 26). >1 runs this \
                process as one rank of a sharded serving group over the \
                NIXL/UCX ring: rank 0 owns the HTTP listener + tokenizer \
                and broadcasts every forward; the other ranks are workers. \
                Requires --features nixl, a GGUF model, --device cpu, and \
                a llama-class (Llama/Gemma-arch) dense config. All ranks \
                must agree on --tp-world and use distinct --tp-rank."
    )]
    tp_world: u32,

    #[arg(
        long,
        default_value_t = 0,
        help = "This process's tensor-parallel rank (0..tp-world-1). \
                Rank 0 serves HTTP; ranks >0 are workers (no listener). \
                The bootstrap coordinator rejects duplicate ranks loudly."
    )]
    tp_rank: u32,

    #[arg(
        long,
        default_value = "127.0.0.1:29531",
        help = "TP ring bootstrap coordinator (host:port). Rank 0 binds \
                this sidecar (the p24 MdExchange pattern); every rank \
                (including rank 0) joins it to exchange ring metadata."
    )]
    tp_coord: String,

    #[arg(
        long,
        default_value = "127.0.0.1:29541",
        help = "TP control hub (host:port), rank 0 binds: the request \
                fanout sidecar (workers connect and receive FORWARD/DROP \
                frames)."
    )]
    tp_ctrl: String,

    #[arg(
        long,
        default_value_t = 65536,
        help = "TP ring max elements per pipelining segment (the \
                round-24 sweep optimum)."
    )]
    tp_seg_elems: usize,

    #[arg(
        long,
        default_value_t = 16,
        help = "TP ring stage slots per link (reduce-scatter backpressure)."
    )]
    tp_slots: usize,
}

/// Round 20: the PD coordinator drives the CPU `CpuModel` forward
/// (decode_with_session); a GPU (--device cuda) model never wires
/// pd_typed. Fail CLEANLY at startup instead of the old expect-panic,
/// naming the scope (GPU/qwen4-resident PD decode is the recorded
/// follow-up).
#[cfg(feature = "nixl")]
fn pd_requires_cpu_model() -> ! {
    eprintln!(
        "ERROR: --pd-role requires the CPU model path (the PD decode loop runs \
         the CPU forward). Restart with --device cpu; GPU-resident PD decode is \
         a recorded follow-up."
    );
    std::process::exit(1);
}

/// The GGUF model construction shared by the plain/PD serving paths (the
/// TP rank-0 path builds an unloaded stub instead — its shard lives in
/// the tp cluster).
/// #52: build the NPU serving model (the zeolite-compiled blob). Returns
/// None when the npu device was not requested (the caller falls through
/// to the GGUF-weight path) or built without the `npu-intel` feature
/// (unreachable: startup validation exits for `--device npu` there).
fn build_npu_model(
    use_npu: bool,
    config: &ModelConfig,
) -> Option<(Arc<dyn tempura_engine::InferenceModel>, usize)> {
    if !use_npu {
        return None;
    }
    #[cfg(feature = "npu-intel")]
    {
        let blob_path = std::env::var("TEMPURA_NPU_BLOB").unwrap_or_else(|_| {
            eprintln!("Error: --device npu requires TEMPURA_NPU_BLOB=<path> (the compiled .blob)");
            std::process::exit(1);
        });
        let model = tempura_engine::npu::ZeoliteBlobModel::load(&blob_path, config.clone())
            .unwrap_or_else(|e| {
                eprintln!("Error: npu blob load failed: {e}");
                std::process::exit(1);
            });
        let window = model.window();
        tracing::info!(
            "NPU blob serving ready: {} (sha256 {}, static window {window})",
            model.blob_path(),
            model.blob_sha256()
        );
        Some((Arc::new(model), window))
    }
    #[cfg(not(feature = "npu-intel"))]
    {
        let _ = config;
        None
    }
}

fn build_gguf_model(
    #[cfg(feature = "cutile")] use_gpu: bool,
    #[cfg(not(feature = "cutile"))] _use_gpu: bool,
    config: ModelConfig,
    qweights: tempura_engine::weights::QuantizedWeights,
    pd_wanted: bool,
    #[cfg(feature = "nixl")] pd_typed: &mut Option<Arc<CpuModel>>,
    #[cfg(not(feature = "nixl"))] _pd_typed: &mut Option<Arc<CpuModel>>,
) -> Arc<dyn tempura_engine::InferenceModel> {
    // MatMul-free (tempura#62 T1): the MLGRU family serves through its
    // own reference forward — NEVER the transformer (the fallthrough
    // hazard, pinned on the engine side by the config arm). v1 is
    // CPU-only: the GPU mixer kernel is rung T2; refuse --device cuda
    // fail-closed rather than silently building the wrong forward.
    if config.architecture == tempura_engine::config::Architecture::MatmulFree {
        // cfg-gated: the param is the cfg-split use_gpu/_use_gpu pair above —
        // #66's auto-merged MatmulFree guard referenced the cutile arm's name
        // ungated (different hunks, semantically incompatible; caught by the
        // full-workspace compile, invisible to every -p-scoped check).
        #[cfg(feature = "cutile")]
        if use_gpu {
            panic!(
                "--device cuda: the matmulfree family is CPU-only at T1 \
                 (the GPU MLGRU kernel is tempura#62 rung T2)"
            );
        }
        let model = tempura_engine::mlgru::MlgruModel::from_quantized_weights(config, &qweights)
            .unwrap_or_else(|e| panic!("matmulfree weight contract violated: {e}"));
        tracing::info!("MatMul-free (MLGRU) CPU reference forward ready");
        return Arc::new(model);
    }
    #[cfg(feature = "cutile")]
    if use_gpu {
        let mut wrapper = tempura_engine::CutileInferenceWrapper::new(config);
        wrapper.model.quantized_weights = Some(qweights);
        // Weights were injected without a loader -- build the GPU model
        // explicitly.  Without this the wrapper silently runs CPU
        // forwards (found during p24-kv-swap validation: the server had
        // NEVER done GPU inference on GGUF).
        wrapper.try_upload_gpu();
        tracing::info!("cuTile GPU quantized inference ready");
        return Arc::new(wrapper);
    }
    let pipeline = KernelPipeline::cpu_native();
    let mut model = TransformerModel::new(config, pipeline);
    model.quantized_weights = Some(qweights);
    tracing::info!("Using CPU quantized weights");
    let typed: Arc<CpuModel> = Arc::new(model);
    #[cfg(feature = "nixl")]
    if pd_wanted {
        *pd_typed = Some(Arc::clone(&typed));
    }
    #[cfg(not(feature = "nixl"))]
    let _ = pd_wanted;
    typed
}

pub async fn run_server(args: ServeArgs) {
    #[cfg(feature = "openmp")]
    {
        // Allow GOMP_SPINCOUNT to be overridden; default 1000 lets threads spin
        // between the ~150 #pragma omp parallel for regions per decode token,
        // eliminating condvar wake-up latency (~0.3ms/barrier -> ~0.05ms/barrier).
        if std::env::var("GOMP_SPINCOUNT").is_err() {
            std::env::set_var("GOMP_SPINCOUNT", "1000");
        }
    }
    init_tracing(&args.otlp_endpoint);

    let api_key = args
        .api_key
        .clone()
        .or_else(|| std::env::var("TEMPURA_API_KEY").ok());
    if api_key.is_some() {
        tracing::info!("API key authentication enabled");
    }

    let use_gpu = (args.device == "cuda" || args.device == "cutile") && cfg!(feature = "cutile");
    if (args.device == "cuda" || args.device == "cutile") && !cfg!(feature = "cutile") {
        eprintln!(
            "Error: --device {} requires building with --features cutile (or cuda)",
            args.device
        );
        std::process::exit(1);
    }
    // #52: the NPU serving path. The blob is named by TEMPURA_NPU_BLOB
    // (the #26 ppl-arm convention); the GGUF stays the tokenizer +
    // config + identity source (its weights are never loaded).
    let use_npu = args.device == "npu";
    if use_npu && !cfg!(feature = "npu-intel") {
        eprintln!("Error: --device npu requires building with --features npu-intel");
        std::process::exit(1);
    }
    if use_npu {
        if std::env::var("TEMPURA_NPU_BLOB").is_err() {
            eprintln!("Error: --device npu requires TEMPURA_NPU_BLOB=<path> (the compiled .blob)");
            std::process::exit(1);
        }
        tracing::info!("Using NPU kernels (zeolite blob forward)");
    }
    tracing::info!(
        "Using {} kernels",
        if use_gpu {
            "CUDA GPU (cuTile)"
        } else if use_npu {
            "Intel NPU (zeolite blob forward)"
        } else {
            "CPU reference"
        }
    );

    let model_path = args.model.as_deref().map(Path::new);

    let pd_wanted = args.pd_role.is_some();
    #[cfg(not(feature = "nixl"))]
    if pd_wanted {
        eprintln!("Error: --pd-role requires building with --features nixl");
        std::process::exit(1);
    }
    #[cfg(feature = "nixl")]
    let pd_cfg: Option<(
        pd::PdRole,
        std::net::SocketAddr,
        std::net::SocketAddr,
        Option<std::time::Duration>,
        bool,
    )> = if pd_wanted {
        if use_gpu {
            eprintln!("Error: --pd-role requires --device cpu (v1)");
            std::process::exit(1);
        }
        let role = pd::PdRole::parse(args.pd_role.as_deref().unwrap()).unwrap_or_else(|| {
            eprintln!("Error: --pd-role must be prefill or decode");
            std::process::exit(1);
        });
        let peer_str = args.pd_peer.as_deref().unwrap_or_else(|| {
            eprintln!("Error: --pd-role requires --pd-peer");
            std::process::exit(1);
        });
        let peer = parse_socket_addr(peer_str).unwrap_or_else(|| {
            eprintln!("Error: invalid --pd-peer {peer_str:?} (expected host:port)");
            std::process::exit(1);
        });
        let sidecar = parse_socket_addr(&args.pd_sidecar).unwrap_or_else(|| {
            eprintln!("Error: invalid --pd-sidecar {:?}", args.pd_sidecar);
            std::process::exit(1);
        });
        let hydration_timeout = args.pd_hydration_timeout.map(|secs| {
            if !(secs.is_finite() && secs > 0.0) {
                eprintln!("Error: --pd-hydration-timeout must be a positive number of seconds");
                std::process::exit(1);
            }
            std::time::Duration::from_secs_f64(secs)
        });
        if args.pd_vram_arena && role == pd::PdRole::Prefill {
            eprintln!("Error: --pd-vram-arena applies to the decode role (the arrival arena)");
            std::process::exit(1);
        }
        if args.pd_vram_arena && !cfg!(feature = "nixl-vram") {
            eprintln!(
                "Error: --pd-vram-arena requires building with --features nixl-vram (cuda-core)"
            );
            std::process::exit(1);
        }
        tracing::info!(
            "PD coordinator mode: role {:?}, peer {peer}, sidecar {sidecar}, \
             hydration timeout {}, vram arena {}",
            role,
            hydration_timeout
                .map(|t| format!("pinned {t:?}"))
                .unwrap_or_else(|| "derived per request".into()),
            args.pd_vram_arena,
        );
        Some((role, peer, sidecar, hydration_timeout, args.pd_vram_arena))
    } else {
        None
    };
    #[cfg(feature = "nixl")]
    let mut pd_typed: Option<Arc<CpuModel>> = None;

    let is_model_dir = model_path.is_some_and(|p| p.is_dir());
    let is_gguf = model_path.is_some_and(|p| {
        if p.extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
        {
            return true;
        }
        if p.is_file() {
            if let Ok(mut f) = std::fs::File::open(p) {
                let mut magic = [0u8; 4];
                use std::io::Read;
                if f.read_exact(&mut magic).is_ok() {
                    return &magic == b"GGUF";
                }
            }
        }
        false
    });
    if use_npu && !is_gguf {
        eprintln!("Error: --device npu requires a GGUF model (the tokenizer + config source)");
        std::process::exit(1);
    }

    // -- TP round 26: multi-rank serving over the sharded forward ------
    // rank 0 binds BOTH sidecars (ring bootstrap + request fanout) and
    // serves HTTP; ranks >0 run the worker loop and never return.
    #[cfg(feature = "nixl")]
    let tp_state: Option<Arc<tp::TpServe>> = if args.tp_world > 1 {
        // Split the box across ranks BEFORE any kernel pool initializes
        // (the inference pool is a process-wide OnceLock): each rank
        // pins cores/world workers unless the operator overrides with
        // TEMPURA_POOL_THREADS. Without this, world spin-pools of full
        // size contend on one host (TP=2 prefill ran 8x under mono).
        if std::env::var("TEMPURA_POOL_THREADS").is_err() {
            let cores = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(8);
            let per_rank = (cores / args.tp_world as usize).max(1);
            std::env::set_var("TEMPURA_POOL_THREADS", per_rank.to_string());
            eprintln!(
                "tp: pinning inference pool to {per_rank} threads/rank ({cores} cores / world {})",
                args.tp_world
            );
        }
        if pd_wanted {
            eprintln!("Error: --tp-world and --pd-role cannot be combined");
            std::process::exit(1);
        }
        if use_gpu {
            eprintln!(
                "Error: --tp-world requires --device cpu (the sharded forward is the CPU path)"
            );
            std::process::exit(1);
        }
        if args.tp_rank >= args.tp_world {
            eprintln!(
                "Error: --tp-rank {} must be < --tp-world {}",
                args.tp_rank, args.tp_world
            );
            std::process::exit(1);
        }
        if !is_gguf {
            eprintln!(
                "Error: --tp-world requires a GGUF model (the sharded loader reads typed blobs)"
            );
            std::process::exit(1);
        }
        let model_p = model_path.unwrap();
        if args.tp_rank == 0 {
            // Pre-bind the bootstrap sidecar so the "listener up" point
            // is deterministic (workers retry their wire bind, but a
            // clean ordering beats a retry storm on the happy path).
            let listener = parse_socket_addr(&args.tp_coord)
                .and_then(|a| std::net::TcpListener::bind(a).ok())
                .unwrap_or_else(|| {
                    eprintln!("Error: cannot bind --tp-coord {:?}", args.tp_coord);
                    std::process::exit(1);
                });
            eprintln!("TP-COORD-LISTENING {}", args.tp_coord);
            let world = args.tp_world as usize;
            std::thread::Builder::new()
                .name("tp-bootstrap-coord".to_string())
                .spawn(move || {
                    if let Err(e) = tp_ring::bootstrap::coordinator_on(world, listener) {
                        eprintln!("tp bootstrap coordinator failed: {e}");
                        std::process::exit(1);
                    }
                })
                .expect("spawn tp bootstrap coordinator");
        }
        let engine = tp::build_tp_cluster(
            model_p,
            args.tp_rank,
            args.tp_world,
            args.max_seq_len,
            &args.tp_coord,
            args.tp_seg_elems,
            args.tp_slots,
        )
        .unwrap_or_else(|e| {
            eprintln!(
                "Error: --tp-world rank {} failed to start: {e}",
                args.tp_rank
            );
            std::process::exit(1);
        });
        tracing::info!(
            "TP cluster ready: rank {}/{} ({} shards)",
            args.tp_rank,
            args.tp_world,
            args.tp_world
        );
        if args.tp_rank > 0 {
            match tp::run_tp_worker(engine, &args.tp_ctrl) {
                Ok(()) => unreachable!("worker loop never returns on success"),
                Err(e) => {
                    eprintln!("Error: tp worker failed: {e}");
                    std::process::exit(1);
                }
            }
        }
        let hub = tp::TpHub::bind_and_join(&args.tp_ctrl, args.tp_world).unwrap_or_else(|e| {
            eprintln!("Error: tp control hub failed: {e}");
            std::process::exit(1);
        });
        Some(Arc::new(tp::spawn_tp_engine(engine, hub, args.tp_world)))
    } else {
        None
    };
    #[cfg(not(feature = "nixl"))]
    if args.tp_world > 1 {
        eprintln!("Error: --tp-world requires building with --features nixl");
        std::process::exit(1);
    }
    #[cfg(not(feature = "nixl"))]
    let _tp_state: Option<()> = None;

    let build_model = |config: &ModelConfig,
                       loader: &dyn tempura_engine::loader::WeightLoader|
     -> Arc<dyn tempura_engine::InferenceModel> {
        // MatMul-free (tempura#62 T1): GGUF-only — the family has no
        // HF/safetensors weight mapping yet; refuse rather than build a
        // transformer forward over recurrent weights.
        if config.architecture == tempura_engine::config::Architecture::MatmulFree {
            panic!(
                "the matmulfree family loads its GGUF contract only at T1 \
                 (no HF/safetensors mapping yet)"
            );
        }
        #[cfg(feature = "cutile")]
        if use_gpu {
            use tempura_engine::InferenceModel;
            let mut wrapper = tempura_engine::CutileInferenceWrapper::new(config.clone());
            wrapper.load_weights(loader).unwrap();
            tracing::info!("cuTile GPU inference ready");
            return Arc::new(wrapper);
        }
        let pipeline = KernelPipeline::cpu_native();
        let mut model = TransformerModel::new(config.clone(), pipeline);
        model.load_weights(loader).unwrap();
        Arc::new(model)
    };

    let mut npu_context_limit: Option<usize> = None;

    let (config, model_id) = if is_gguf {
        let model_p = model_path.unwrap();
        let gguf = tempura_engine::gguf_loader::GgufLoader::from_file_quantized(model_p).unwrap();
        let mut config = gguf.config.clone();
        let metadata = gguf.metadata.clone();
        tracing::info!("Loaded GGUF model from {}", model_p.display());

        let tokenizer = if let Some(path) = args.tokenizer.as_ref() {
            let tok = Tokenizer::from_file(Path::new(path)).unwrap();
            tracing::info!("Loaded tokenizer from {}", path);
            Some(Arc::new(tok))
        } else {
            match Tokenizer::from_gguf_metadata(&metadata) {
                Ok(tok) => {
                    tracing::info!("Extracted tokenizer from GGUF metadata");
                    Some(Arc::new(tok))
                }
                Err(e) => {
                    tracing::warn!("Could not extract tokenizer from GGUF metadata: {e}");
                    None
                }
            }
        };

        let qweights = if use_npu {
            // The npu device never loads GGUF weights -- the blob IS the
            // weights; the GGUF stays the tokenizer + config source.
            None
        } else {
            Some(gguf.to_quantized_weights())
        };
        config.max_seq_len = config.max_seq_len.min(args.max_seq_len);
        tracing::info!("Using max_seq_len={}", config.max_seq_len);

        #[allow(unused_mut)]
        let mut model: Arc<dyn tempura_engine::InferenceModel> = {
            // TP rank 0: the SHARD lives in the tp cluster; the generic
            // model is an unloaded stub (generation routes through the
            // tp coordinator before any has_weights check).
            #[cfg(feature = "nixl")]
            if tp_state.is_some() {
                let pipeline = KernelPipeline::cpu_native();
                tracing::info!("TP rank 0: serving through the sharded forward");
                Arc::new(TransformerModel::new(config.clone(), pipeline))
            } else if let Some((m, window)) = build_npu_model(use_npu, &config) {
                npu_context_limit = Some(window);
                m
            } else {
                build_gguf_model(
                    use_gpu,
                    config.clone(),
                    qweights.expect("npu skips GGUF weights"),
                    pd_wanted,
                    &mut pd_typed,
                )
            }
            #[cfg(not(feature = "nixl"))]
            {
                let mut pd_typed: Option<Arc<CpuModel>> = None;
                if let Some((m, window)) = build_npu_model(use_npu, &config) {
                    npu_context_limit = Some(window);
                    m
                } else {
                    build_gguf_model(
                        use_gpu,
                        config.clone(),
                        qweights.expect("npu skips GGUF weights"),
                        pd_wanted,
                        &mut pd_typed,
                    )
                }
            }
        };

        let prometheus_builder = metrics_exporter_prometheus::PrometheusBuilder::new();
        let metrics_handle = prometheus_builder.install_recorder().unwrap();

        // -- Draft model (speculative decoding, --draft-model) ----------
        // Loaded AFTER the target so VRAM allocation order is
        // target-weights -> target-pool (lazy) -> draft-weights ->
        // draft-pool (lazy).  Same tokenizer family required: the token
        // ids interchange directly, so the vocab sizes must match exactly.
        let draft_model: Option<Arc<dyn tempura_engine::InferenceModel>> = {
            #[cfg(feature = "cutile")]
            {
                if !use_gpu {
                    if args.draft_model.is_some() {
                        eprintln!(
                            "warning: --draft-model requires --device cuda; speculation disabled"
                        );
                    }
                    None
                } else if let Some(dp) = args.draft_model.as_deref() {
                    let dgguf =
                        tempura_engine::gguf_loader::GgufLoader::from_file_quantized(Path::new(dp))
                            .unwrap_or_else(|e| panic!("failed to load draft model {dp}: {e}"));
                    let mut dcfg = dgguf.config.clone();
                    if dcfg.vocab_size != config.vocab_size {
                        panic!(
                            "--draft-model vocab size {} != target vocab size {} -- the draft \
                             must share the target's tokenizer",
                            dcfg.vocab_size, config.vocab_size
                        );
                    }
                    dcfg.max_seq_len = dcfg.max_seq_len.min(args.max_seq_len);
                    let dqw = dgguf.to_quantized_weights();
                    let mut wrapper = tempura_engine::CutileInferenceWrapper::new(dcfg);
                    wrapper.model.quantized_weights = Some(dqw);
                    wrapper.try_upload_gpu();
                    tracing::info!("cuTile GPU draft model ready ({dp})");
                    Some(Arc::new(wrapper))
                } else {
                    None
                }
            }
            #[cfg(not(feature = "cutile"))]
            {
                None
            }
        };

        // -- EAGLE-3 head (--eagle-head) ------------------------------------
        // Rides the TARGET model's kernel machinery (weights under the
        // eagle.* namespace) -- loaded right after the target's GPU
        // upload, before serving (the decode graphs capture the tap
        // buffers at first use).
        #[cfg(feature = "cutile")]
        if let Some(eh) = args.eagle_head.as_deref() {
            if use_gpu {
                let wrapper = Arc::get_mut(&mut model)
                    .expect("--eagle-head must be the first/only GPU model consumer");
                wrapper
                    .load_eagle_head(std::path::Path::new(eh))
                    .unwrap_or_else(|e| panic!("failed to load EAGLE head {eh}: {e}"));
                tracing::info!("EAGLE-3 head loaded ({eh})");
            } else {
                eprintln!("warning: --eagle-head requires --device cuda; ignored");
            }
        }

        // #52 npu: the blob's static KV window bounds the serving
        // context (beyond it the window ROLLS into sliding semantics a
        // client does not expect). Clamp both the config and the
        // scheduler's admission bound; api.rs rejects oversized requests.
        let effective_max_seq_len = npu_context_limit.map_or(args.max_seq_len, |w| {
            if args.max_seq_len > w {
                eprintln!(
                    "npu: clamping max_seq_len {} to the blob's static window {w}",
                    args.max_seq_len
                );
            }
            args.max_seq_len.min(w)
        });
        if let Some(w) = npu_context_limit {
            config.max_seq_len = config.max_seq_len.min(w);
        }

        let scheduler = batch::BatchScheduler::new(
            args.max_batch_size,
            effective_max_seq_len,
            args.max_batch_size,
        );
        let scheduler = Arc::new(std::sync::Mutex::new(scheduler));
        let traces = trace_store::TraceStore::new(args.max_traces);

        let (engine_tx, engine_rx) =
            tokio::sync::mpsc::channel::<engine_task::EngineRequest>(args.max_batch_size * 4);
        let engine_model = model.clone();
        let engine_draft = draft_model.clone();
        let engine_scheduler = Arc::clone(&scheduler);
        std::thread::Builder::new()
            .name("tempura-engine".to_string())
            .stack_size(8 * 1024 * 1024)
            .spawn(move || {
                engine_task::EngineTask::new(
                    engine_model,
                    engine_draft,
                    engine_rx,
                    engine_scheduler,
                )
                .run();
            })
            .expect("failed to spawn engine thread");

        let state = AppState {
            model,
            tokenizer,
            model_id: model_p.display().to_string(),
            scheduler,
            trace_store: Arc::new(Mutex::new(traces)),
            metrics_handle,
            request_timeout: std::time::Duration::from_secs(args.request_timeout_secs),
            api_key: api_key.clone(),
            engine_tx: Arc::new(engine_tx),
            context_limit: npu_context_limit,
            #[cfg(feature = "nixl")]
            pd: pd_cfg.map(|(role, peer, sidecar, hydration_timeout, vram_arena)| {
                Arc::new(pd::PdCoordinator::new(
                    role,
                    peer,
                    sidecar,
                    pd_typed.clone().unwrap_or_else(|| pd_requires_cpu_model()),
                    config.clone(),
                    hydration_timeout,
                    vram_arena,
                ))
            }),
            #[cfg(feature = "nixl")]
            tp: tp_state.clone(),
        };

        #[cfg(feature = "nixl")]
        if let Some(pdc) = state.pd.clone() {
            if pdc.role == pd::PdRole::Decode {
                std::thread::Builder::new()
                    .name("pd-hydrator".to_string())
                    .spawn(move || pd::run_hydrator(pdc))
                    .expect("failed to spawn pd hydrator thread");
            }
        }

        let app = api::router()
            .layer(axum::middleware::from_fn_with_state(
                state.clone(),
                auth::auth_middleware,
            ))
            .layer(CorsLayer::permissive())
            .with_state(state);

        let addr = format!("{}:{}", args.host, args.port);
        tracing::info!("Starting tempura on {}", addr);

        let shutdown_timeout = std::time::Duration::from_secs(args.shutdown_timeout);
        let listener = tokio::net::TcpListener::bind(&addr).await.unwrap();
        axum::serve(listener, app)
            .with_graceful_shutdown(shutdown_signal(shutdown_timeout))
            .await
            .unwrap();
        return;
    } else if is_model_dir {
        let model_p = model_path.unwrap();
        let config_path = model_p.join("config.json");
        let config = if config_path.exists() {
            let c = ModelConfig::from_hf_config(&config_path).unwrap();
            tracing::info!("Loaded model config from {}", config_path.display());
            c
        } else {
            tracing::warn!("No config.json in model directory, using preset");
            match args.model_config.as_str() {
                "micro-llama" => ModelConfig::micro_llama(),
                "tiny-test" => ModelConfig::tiny_test(),
                _ => ModelConfig::llama2_7b(),
            }
        };
        (config, model_p.display().to_string())
    } else if let Some(model_p) = model_path {
        let config = match args.model_config.as_str() {
            "micro-llama" => ModelConfig::micro_llama(),
            "tiny-test" => ModelConfig::tiny_test(),
            _ => ModelConfig::llama2_7b(),
        };
        (config, model_p.display().to_string())
    } else {
        let config = match args.model_config.as_str() {
            "micro-llama" => ModelConfig::micro_llama(),
            "tiny-test" => ModelConfig::tiny_test(),
            _ => ModelConfig::llama2_7b(),
        };
        tracing::warn!("No --model provided, running with unloaded weights (stub responses)");
        (config, "tempura-unloaded".to_string())
    };

    let model: Arc<dyn tempura_engine::InferenceModel> = if let Some(model_p) = model_path {
        // W4A16 packed checkpoints (GPTQ/AWQ, #57): the quantized serving
        // path -- dequantized weights ride QuantizedWeights so the CPU
        // quantized forward AND the GPU upload both work. Plain
        // f32/bf16/f16 dirs keep the SafetensorsLoader path below.
        if let (true, Some(w4a16)) = (is_model_dir, config.w4a16.as_ref()) {
            let qweights = tempura_engine::weights::QuantizedWeights::from_safetensors_w4a16_dir(
                model_p, w4a16,
            )
            .unwrap();
            tracing::info!("Loaded W4A16 weights from {}", model_p.display());
            build_gguf_model(
                use_gpu,
                config.clone(),
                qweights,
                pd_wanted,
                #[cfg(feature = "nixl")]
                &mut pd_typed,
                #[cfg(not(feature = "nixl"))]
                &mut None,
            )
        } else {
            let loader = if is_model_dir {
                tempura_engine::loader::SafetensorsLoader::from_dir(model_p).unwrap()
            } else {
                tempura_engine::loader::SafetensorsLoader::from_file(model_p).unwrap()
            };
            tracing::info!("Loaded model weights from {}", model_p.display());
            if pd_wanted {
                let pipeline = KernelPipeline::cpu_native();
                let mut typed_model = TransformerModel::new(config.clone(), pipeline);
                typed_model.load_weights(&loader).unwrap();
                let typed: Arc<CpuModel> = Arc::new(typed_model);
                #[cfg(feature = "nixl")]
                {
                    pd_typed = Some(Arc::clone(&typed));
                }
                typed
            } else {
                build_model(&config, &loader)
            }
        }
    } else {
        if pd_wanted {
            eprintln!("Error: --pd-role requires --model (a loaded model)");
            std::process::exit(1);
        }
        let pipeline = KernelPipeline::cpu_native();
        Arc::new(TransformerModel::new(config.clone(), pipeline))
    };

    let tokenizer = if is_model_dir {
        let tok_path = model_path.unwrap().join("tokenizer.json");
        if tok_path.exists() {
            let tok = Tokenizer::from_file(&tok_path).unwrap();
            tracing::info!("Loaded tokenizer from {}", tok_path.display());
            Some(Arc::new(tok))
        } else {
            args.tokenizer.as_ref().map(|path| {
                let tok = Tokenizer::from_file(Path::new(path)).unwrap();
                tracing::info!("Loaded tokenizer from {}", path);
                Arc::new(tok)
            })
        }
    } else {
        args.tokenizer.as_ref().map(|path| {
            let tok = Tokenizer::from_file(Path::new(path)).unwrap();
            tracing::info!("Loaded tokenizer from {}", path);
            Arc::new(tok)
        })
    };

    let prometheus_builder = metrics_exporter_prometheus::PrometheusBuilder::new();
    let metrics_handle = prometheus_builder.install_recorder().unwrap();

    let scheduler =
        batch::BatchScheduler::new(args.max_batch_size, args.max_seq_len, args.max_batch_size);
    let scheduler = Arc::new(std::sync::Mutex::new(scheduler));
    let traces = trace_store::TraceStore::new(args.max_traces);

    let (engine_tx, engine_rx) =
        tokio::sync::mpsc::channel::<engine_task::EngineRequest>(args.max_batch_size * 4);
    let engine_model = model.clone();
    let engine_scheduler = Arc::clone(&scheduler);
    std::thread::Builder::new()
        .name("tempura-engine".to_string())
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            engine_task::EngineTask::new(engine_model, None, engine_rx, engine_scheduler).run();
        })
        .expect("failed to spawn engine thread");

    let state = AppState {
        model,
        tokenizer,
        model_id,
        scheduler,
        trace_store: Arc::new(Mutex::new(traces)),
        metrics_handle,
        request_timeout: std::time::Duration::from_secs(args.request_timeout_secs),
        api_key,
        engine_tx: Arc::new(engine_tx),
        context_limit: npu_context_limit,
        #[cfg(feature = "nixl")]
        pd: pd_cfg.map(|(role, peer, sidecar, hydration_timeout, vram_arena)| {
            Arc::new(pd::PdCoordinator::new(
                role,
                peer,
                sidecar,
                pd_typed.clone().unwrap_or_else(|| pd_requires_cpu_model()),
                config.clone(),
                hydration_timeout,
                vram_arena,
            ))
        }),
        // Unreachable with --tp-world > 1 (the TP startup rejects
        // non-GGUF models before this point).
        #[cfg(feature = "nixl")]
        tp: None,
    };

    #[cfg(feature = "nixl")]
    if let Some(pdc) = state.pd.clone() {
        if pdc.role == pd::PdRole::Decode {
            std::thread::Builder::new()
                .name("pd-hydrator".to_string())
                .spawn(move || pd::run_hydrator(pdc))
                .expect("failed to spawn pd hydrator thread");
        }
    }

    let app = api::router()
        .layer(axum::middleware::from_fn_with_state(
            state.clone(),
            auth::auth_middleware,
        ))
        .layer(CorsLayer::permissive())
        .with_state(state);

    let addr = format!("{}:{}", args.host, args.port);
    tracing::info!("Starting tempura on {}", addr);

    let shutdown_timeout = std::time::Duration::from_secs(args.shutdown_timeout);
    let listener = tokio::net::TcpListener::bind(&addr).await.unwrap();
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal(shutdown_timeout))
        .await
        .unwrap();

    // Flush LLVM PGO counters before exit.
    // tokio's graceful shutdown may not run atexit() handlers, so we call
    // __llvm_profile_write_file() explicitly when built with --cfg profile_gen.
    #[cfg(profile_gen)]
    unsafe {
        extern "C" {
            fn __llvm_profile_write_file() -> std::ffi::c_int;
        }
        __llvm_profile_write_file();
        eprintln!("[PGO] profile flushed");
    }
}

fn parse_socket_addr(s: &str) -> Option<std::net::SocketAddr> {
    if let Ok(a) = s.parse() {
        return Some(a);
    }
    use std::net::ToSocketAddrs;
    s.to_socket_addrs().ok().and_then(|mut it| it.next())
}

async fn shutdown_signal(timeout: std::time::Duration) {
    let ctrl_c = async {
        tokio::signal::ctrl_c()
            .await
            .expect("failed to install SIGINT handler");
    };

    #[cfg(unix)]
    let terminate = async {
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("failed to install SIGTERM handler")
            .recv()
            .await;
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {
            tracing::info!("Received SIGINT, starting graceful shutdown (timeout: {}s)", timeout.as_secs());
        }
        _ = terminate => {
            tracing::info!("Received SIGTERM, starting graceful shutdown (timeout: {}s)", timeout.as_secs());
        }
    }
}

fn init_tracing(_otlp_endpoint: &Option<String>) {
    #[cfg(feature = "otlp")]
    {
        if let Some(endpoint) = _otlp_endpoint {
            use opentelemetry::trace::TracerProvider;
            use opentelemetry_otlp::WithExportConfig;
            use tracing_subscriber::layer::SubscriberExt;

            let exporter = opentelemetry_otlp::SpanExporter::builder()
                .with_tonic()
                .with_endpoint(endpoint)
                .build()
                .expect("failed to create OTLP exporter");

            let provider = opentelemetry_sdk::trace::TracerProvider::builder()
                .with_batch_exporter(exporter, opentelemetry_sdk::runtime::Tokio)
                .with_resource(opentelemetry_sdk::Resource::new(vec![
                    opentelemetry::KeyValue::new("service.name", "tempura"),
                    opentelemetry::KeyValue::new("service.version", env!("CARGO_PKG_VERSION")),
                ]))
                .build();

            let tracer = provider.tracer("tempura");
            let otel_layer = tracing_opentelemetry::layer().with_tracer(tracer);

            let subscriber = tracing_subscriber::Registry::default()
                .with(EnvFilter::from_default_env())
                .with(tracing_subscriber::fmt::layer())
                .with(otel_layer);

            tracing::subscriber::set_global_default(subscriber)
                .expect("failed to set global subscriber");

            tracing::info!("OpenTelemetry enabled, exporting to {}", endpoint);
            return;
        }
    }

    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env())
        .init();
}
