//! tempura #50 rung 1 — the NemoChonk bit-exactness gate harness.
//!
//! Arms (all vs llama.cpp @ e87e6459b on the SAME node, same GGUF, both
//! CPU-only — llama.cpp runs with `-fa 0` so the attention classes match
//! tempura's naive non-flash op chain):
//!
//! 1. `greedy`  — a fixed prompt, greedy decode N steps; prints the
//!    token-id chain + per-step top-1 logprob (17 digits). Compare vs
//!    `llama-cli -m <gguf> -p <prompt.txt> -n <N> --temp 0 -fa 0
//!    --no-cnv --simple-io` output text (identical text == identical
//!    chain) and the ppl arm for the numeric class.
//! 2. `ppl`     — teacher-forced perplexity over a corpus via
//!    `eval::perplexity` (llama.cpp-compatible methodology; compare vs
//!    `llama-perplexity -m <gguf> -f <corpus> -c <ctx> --chunks N
//!    -fa 0`).
//! 3. `digest`  — teacher-forced per-position logits bits digest of the
//!    first chunk (localizes divergence when the ppl arm disagrees).
//! 4. `u1probe` — the wide-residual U1 check: the hc tensor value ranges
//!    (read in (0,1)? write in (0,2)? mix diagonal?) settle whether the
//!    converter baked vLLM's sigmoid gates/retention into the static
//!    tensors llama.cpp reads.
//!
//! Usage: nemo_gate <model.gguf> [corpus] [mode]
//! Modes: greedy (default), ppl, digest, u1probe, all
//! Env: TEMPURA_PPL_CTX (512), TEMPURA_PPL_CHUNKS (4),
//!      NEMO_PROMPT_FILE (prompt.txt), NEMO_GREEDY_STEPS (64)
//!
//! R7c (#50) — the composed-TP arms (the ppl protocol, eval.rs's exact
//! shape):
//!   tp-inproc --model SHARD_R0.gguf --model2 SHARD_R1.gguf [corpus] tp-inproc
//!              both ranks in ONE process over the in-process MemA2a
//!              transport (the debugging phase — no fabric, no
//!              coordinator; threads + blocking collectives keep the
//!              ranks in lockstep)
//!   tp        --model SHARD.gguf [corpus] tp --rank R --world W
//!              --coord H:P [--seg-bytes B] [--slots S]
//!              one rank process over the REAL uverbs wire (the
//!              UvWire A2A extension; the coordinator is
//!              `tp --mode coord` or tp-ring's own) — requires the
//!              engine `uverbs` feature.
//! Both arms fail CLOSED when the shard carries no TP stamps; the
//! active TEMPURA_* env is echoed into the log (the class-pinning
//! audit, the qwen4 2026-12-22c discipline).

use std::path::Path;

use tempura_engine::config::ModelConfig;
use tempura_engine::eval::{perplexity, PplOptions, PplResult};
use tempura_engine::model::{InferenceModel, TransformerModel};
use tempura_engine::pipeline::KernelPipeline;
use tempura_engine::session::InferenceSession;
use tempura_engine::tokenizer::Tokenizer;

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

/// Echo every active TEMPURA_*/NEMO_* env into the log — the
/// class-pinning audit (a bisected arm must be VISIBLE as such; the
/// qwen4 composed-gate discipline).
fn echo_env() {
    let mut vars: Vec<String> = std::env::vars()
        .filter(|(k, _)| k.starts_with("TEMPURA_") || k.starts_with("NEMO_"))
        .map(|(k, v)| format!("{k}={v}"))
        .collect();
    vars.sort();
    println!("NEMO-ENV [{}]", vars.join(" "));
}

fn report(name: &str, r: &PplResult) {
    println!(
        "NEMO-PPL {name} ppl {:.4} nll {:.6} bits {:016x} count {} chunks {} NaN {} {:.1}s",
        r.ppl,
        r.nll,
        r.nll.to_bits(),
        r.count,
        r.chunks,
        r.nan_steps,
        r.elapsed_s
    );
}

fn vm_hwm_kib() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            return rest.trim().trim_end_matches("kB").trim().parse().unwrap_or(0);
        }
    }
    0
}

fn f64_bits_sum(x: &[f32]) -> u64 {
    // a stable digest: the sum of the f32 bit patterns (collision-safe
    // enough for divergence localization; position-wise digests below)
    let mut acc: u64 = 0;
    for v in x {
        acc = acc.wrapping_add(v.to_bits() as u64).wrapping_mul(0x100000001b3);
    }
    acc
}

// -- R7c: the composed-TP arms ---------------------------------------------

fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn flag_u(args: &[String], name: &str, default: usize) -> usize {
    flag(args, name)
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

/// One rank's loaded TP shard: the LOCAL config (the loader's
/// stamp-reading), the STAMPED plan, the weights, the tokenizer.
struct TpShard {
    config: ModelConfig,
    nx: tempura_engine::config::NemoChonkExtras,
    dims: tempura_engine::tp::NemoTpDims,
    qw: tempura_engine::weights::QuantizedWeights,
    tokenizer: Tokenizer,
    metadata: std::collections::HashMap<String, tempura_engine::gguf_loader::GgufValue>,
}

fn load_tp_shard(path: &Path) -> TpShard {
    let t0 = std::time::Instant::now();
    let loader = tempura_engine::gguf_loader::GgufLoader::from_file_quantized(path)
        .unwrap_or_else(|e| panic!("load shard {path:?}: {e}"));
    let config = loader.config.clone();
    let metadata = loader.metadata.clone();
    // FAIL CLOSED: a shard without stamps is not a composed shard — the
    // mono forward on a windowed weight set would be silently wrong.
    let dims = loader.nemo_tp_dims.clone().unwrap_or_else(|| {
        panic!(
            "{path:?} carries no tempura.tp.{{rank,world}} stamps — not a nemochonk TP shard"
        )
    });
    let nx = config.nemochonk.clone().expect("not a nemochonk GGUF");
    let tokenizer = Tokenizer::from_gguf_metadata(&metadata).expect("tokenizer extraction failed");
    let qw = loader.to_quantized_weights();
    println!(
        "NEMO-TP-LOAD rank {} world {} in {:.1}s: groups [{},{}) experts [{},{}) mqa {}/{} vocab [{},{})",
        dims.base.rank,
        dims.base.world,
        t0.elapsed().as_secs_f32(),
        dims.gdp_lo,
        dims.gdp_lo + dims.gdp_len,
        dims.ep_lo,
        dims.ep_lo + dims.ep_len,
        dims.mqa_real(),
        dims.mqa_global(),
        dims.base.vocab_lo,
        dims.base.vocab_lo + dims.base.vocab_loc,
    );
    TpShard {
        config,
        nx,
        dims,
        qw,
        tokenizer,
        metadata,
    }
}

/// The ppl arm shared by mono and the TP ranks — ONE protocol
/// implementation (eval.rs's exact shape: ctx/chunks envs, add_bos from
/// metadata, chunk[0]=bos, fresh session per chunk, prefill first+1,
/// m=1 decodes over the scored window).
fn ppl_arm<M: InferenceModel>(
    model: &M,
    config: &ModelConfig,
    tokenizer: &Tokenizer,
    metadata: &std::collections::HashMap<String, tempura_engine::gguf_loader::GgufValue>,
    corpus_path: &Path,
    name: &str,
) -> PplResult {
    let n_ctx = env_usize("TEMPURA_PPL_CTX", 512);
    let max_chunks: Option<usize> = match std::env::var("TEMPURA_PPL_CHUNKS") {
        Ok(v) if v == "-1" => None,
        Ok(v) => v.parse::<i64>().ok().map(|n| n.max(0) as usize),
        Err(_) => Some(4),
    };
    let add_bos = metadata
        .get("tokenizer.ggml.add_bos_token")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let bos = if add_bos {
        tokenizer.bos_token_id()
    } else {
        None
    };
    let corpus = std::fs::read_to_string(corpus_path)
        .unwrap_or_else(|e| panic!("failed to read corpus: {e}"));
    let tokens = tokenizer
        .encode(&corpus)
        .expect("corpus tokenization failed");
    println!(
        "NEMO-CORPUS {name} {} chars -> {} tokens (ctx {n_ctx}, chunks {:?})",
        corpus.len(),
        tokens.len(),
        max_chunks
    );
    let opts = PplOptions {
        n_ctx,
        max_chunks,
        chunk_offset: 0,
        bos,
        progress: true,
        collect_logprobs: true,
    };
    let r = perplexity(model, config, &tokens, &opts).expect("corpus too short for one chunk");
    report(name, &r);
    r
}

/// The composed-TP adapter: eval.rs's InferenceModel over
/// `forward_nemochonk_tp` (the ppl protocol drives identical, lockstep
/// call sequences on every rank).
struct NemoTpRun<W: tp_ring::alltoall::A2aWire + Send> {
    qw: tempura_engine::weights::QuantizedWeights,
    cfg: ModelConfig,
    nx: tempura_engine::config::NemoChonkExtras,
    dims: tempura_engine::tp::NemoTpDims,
    tokenizer: Tokenizer,
    metadata: std::collections::HashMap<String, tempura_engine::gguf_loader::GgufValue>,
    ep: std::sync::Mutex<tempura_engine::ep::EpRun<W>>,
}

impl<W: tp_ring::alltoall::A2aWire + Send> NemoTpRun<W> {
    fn new(shard: TpShard, wire: W, seg_bytes: usize, slots: usize) -> Self {
        let max_rows = env_usize("TEMPURA_PPL_CTX", 512) / 2 + 1;
        let n_experts = shard.nx.n_experts;
        let h = shard.config.hidden_size;
        let ep = tempura_engine::ep::EpRun::new(
            wire,
            shard.dims.base.rank,
            shard.dims.base.world,
            n_experts,
            h,
            max_rows,
            seg_bytes,
            slots,
        );
        Self {
            qw: shard.qw,
            cfg: shard.config,
            nx: shard.nx,
            dims: shard.dims,
            tokenizer: shard.tokenizer,
            metadata: shard.metadata,
            ep: std::sync::Mutex::new(ep),
        }
    }
}

impl<W: tp_ring::alltoall::A2aWire + Send> InferenceModel for NemoTpRun<W> {
    fn config(&self) -> &ModelConfig {
        &self.cfg
    }
    fn has_weights(&self) -> bool {
        true
    }
    fn forward(&self, session: &mut InferenceSession, token_ids: &[u32]) -> Vec<f32> {
        let mut ep = self.ep.lock().unwrap();
        tempura_engine::nemochonk::forward_nemochonk_tp(
            &self.qw, &self.cfg, &self.nx, session, token_ids, &mut *ep, &self.dims,
        )
    }
    fn generate(
        &self,
        session: &mut InferenceSession,
        token_ids: &[u32],
        max_new_tokens: usize,
        params: &tempura_engine::model::SampleParams,
        eos_token: Option<u32>,
    ) -> Vec<u32> {
        assert!(
            params.temperature <= 0.0,
            "nemo TP v1 is greedy-only (sampled TP serving is the recorded follow-up)"
        );
        let mut out = Vec::new();
        let mut logits = self.forward(session, token_ids);
        for _ in 0..max_new_tokens {
            let (am, _) = logits
                .iter()
                .enumerate()
                .rev()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .unwrap();
            if Some(am as u32) == eos_token {
                break;
            }
            out.push(am as u32);
            logits = self.forward(session, &[am as u32]);
        }
        out
    }
    fn generate_with_logprobs(
        &self,
        _s: &mut InferenceSession,
        _t: &[u32],
        _n: usize,
        _p: &tempura_engine::model::SampleParams,
        _e: Option<u32>,
        _top: usize,
    ) -> (Vec<u32>, Vec<tempura_engine::model::TokenLogprob>) {
        (Vec::new(), Vec::new())
    }
    fn generate_with_callback(
        &self,
        s: &mut InferenceSession,
        t: &[u32],
        n: usize,
        _p: &tempura_engine::model::SampleParams,
        e: Option<u32>,
        c: &mut dyn FnMut(u32) -> bool,
    ) -> Vec<u32> {
        let mut out = Vec::new();
        let mut logits = self.forward(s, t);
        for _ in 0..n {
            let (am, _) = logits
                .iter()
                .enumerate()
                .rev()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .unwrap();
            let tok = am as u32;
            if !c(tok) || Some(tok) == e {
                break;
            }
            out.push(tok);
            logits = self.forward(s, &[tok]);
        }
        out
    }
    fn generate_guided(
        &self,
        _s: &mut InferenceSession,
        _t: &[u32],
        _n: usize,
        _p: &tempura_engine::model::SampleParams,
        _e: Option<u32>,
        _d: &mut dyn tempura_kernels::GuidedDecoder,
    ) -> Vec<u32> {
        Vec::new()
    }
    fn sample_from_logits(
        &self,
        logits: &[f32],
        _params: &tempura_engine::model::SampleParams,
        _session: &mut InferenceSession,
    ) -> u32 {
        // greedy (the gate's deterministic arm)
        let (am, _) = logits
            .iter()
            .enumerate()
            .rev()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap();
        am as u32
    }
    fn load_weights(
        &mut self,
        _loader: &dyn tempura_engine::loader::WeightLoader,
    ) -> Result<(), tempura_engine::weights::WeightsError> {
        Err(tempura_engine::weights::WeightsError::MissingTensor(
            "the composed-TP arm loads its shard at construction".into(),
        ))
    }
}

fn tp_rank_stats<W: tp_ring::alltoall::A2aWire + Send>(run: &NemoTpRun<W>, tag: &str) {
    use tempura_engine::ep::EpExchange as _;
    let ep = run.ep.lock().unwrap();
    let (posted, recv) = ep.wire_bytes();
    let rank = run.dims.base.rank;
    println!(
        "NEMO-TP-WIRE {tag} rank={rank} posted={posted}B recv={recv}B items={} VmHWM={}KiB",
        ep.rank_items(),
        vm_hwm_kib()
    );
}

/// `tp-inproc`: both ranks in ONE process over MemA2a (the debugging
/// phase — the association-order bugs die here, no fabric).
fn tp_inproc_main(args: &[String], corpus: &Path) {
    // FAIL CLOSED on the GPU arm (the R7g vacuous-arm class): the GPU
    // bridge is PROCESS-GLOBAL (the OnceLock model) — two ranks' EP
    // blocks cannot coexist in one process, and the second init would
    // silently return rank 0's blobs. The WIRE arm (one process per
    // rank) is the composed-GPU gate; refuse here instead of lying.
    if std::env::var("TEMPURA_NEMO_GPU").as_deref() == Ok("1") {
        println!(
            "FAIL: TEMPURA_NEMO_GPU=1 with tp-inproc — the GPU bridge is process-global \
             (one EP block per process); run the `tp` wire arm (one rank per process)"
        );
        std::process::exit(1);
    }
    let shard_paths: Vec<String> = flag(args, "--shards")
        .expect("tp-inproc needs --shards a.gguf,b.gguf")
        .split(',')
        .map(|s| s.to_string())
        .collect();
    let seg_bytes = flag_u(args, "--seg-bytes", 256 * 1024);
    let slots = flag_u(args, "--slots", 0); // 0 = derive from the ppl shape
    echo_env();
    let world = shard_paths.len() as u32;
    assert!(world >= 2, "tp-inproc needs >= 2 shards");
    // load every shard up front (fail closed on stamps before any wire)
    let shards: Vec<TpShard> = shard_paths
        .iter()
        .map(|p| load_tp_shard(Path::new(p)))
        .collect();
    // stage sizing: the MoE table gather is the largest frame class
    // (max_rows * k * latent f32); the prefill m = ctx/2 + 1.
    let max_rows = env_usize("TEMPURA_PPL_CTX", 512) / 2 + 1;
    let k = shards[0].nx.n_experts_used;
    let latent = shards[0].nx.moe_latent;
    let h = shards[0].config.hidden_size;
    let need = (max_rows * k.max(1) * latent.max(1)).max(max_rows * h) * 4 + 4096;
    let slots = if slots == 0 {
        need.div_ceil(seg_bytes) + 2
    } else {
        slots
    };
    println!(
        "NEMO-TP-INPROC world={world} max_rows={max_rows} seg_bytes={seg_bytes} slots={slots} (stage {} B)",
        slots * seg_bytes
    );
    let wires = tp_ring::alltoall::MemA2aWorld::new(world).split();
    let corpus = corpus.to_path_buf();
    let results = std::thread::scope(|s| {
        let handles: Vec<_> = wires
            .into_iter()
            .zip(shards.into_iter())
            .enumerate()
            .map(|(_r, (wire, shard))| {
                let corpus = &corpus;
                let seg_bytes = seg_bytes;
                let slots = slots;
                s.spawn(move || {
                    let name = format!("tp{}", shard.dims.base.rank);
                    let run = NemoTpRun::new(shard, wire, seg_bytes, slots);
                    let r = ppl_arm(
                        &run,
                        &run.cfg.clone(),
                        &run.tokenizer,
                        &run.metadata,
                        corpus,
                        &name,
                    );
                    let bits = r.nll.to_bits();
                    let count = r.count;
                    let nan = r.nan_steps;
                    tp_rank_stats(&run, "inproc");
                    (bits, count, nan)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect::<Vec<_>>()
    });
    let (bits0, count0, nan0) = results[0];
    let mut ok = nan0 == 0;
    for (r, (bits, count, nan)) in results.iter().enumerate() {
        if *bits != bits0 || *count != count0 {
            println!("NEMO-TP-INPROC rank {r} nll bits {bits:016x} != rank0 {bits0:016x} — MISMATCH");
            ok = false;
        }
        if *nan != 0 {
            ok = false;
        }
    }
    if ok {
        println!(
            "NEMO-TP-INPROC PASS world={world} nll bits {bits0:016x} count {count0} — compare vs the mono anchor"
        );
    } else {
        println!("NEMO-TP-INPROC FAIL");
        std::process::exit(1);
    }
}

/// `tp` (uverbs feature): one rank process over the REAL wire.
#[cfg(feature = "uverbs")]
fn tp_wire_main(args: &[String], corpus: &Path) {
    let rank = flag_u(args, "--rank", 0) as u32;
    let world = flag_u(args, "--world", 2) as u32;
    let coord = flag(args, "--coord").unwrap_or_else(|| format!("127.0.0.1:{}", flag_u(args, "--port", 29533)));
    let seg_bytes = flag_u(args, "--seg-bytes", 256 * 1024);
    let slots = flag_u(args, "--slots", 0);
    echo_env();
    // positional contract: [1] = the rank's shard, [2] = corpus, [3] = mode
    let model_path = args[1].clone();
    let shard = load_tp_shard(Path::new(&model_path));
    // stage sizing: the MoE table gather is the largest frame class.
    let max_rows = env_usize("TEMPURA_PPL_CTX", 512) / 2 + 1;
    let k = shard.nx.n_experts_used;
    let latent = shard.nx.moe_latent;
    let h = shard.config.hidden_size;
    let need = (max_rows * k.max(1) * latent.max(1)).max(max_rows * h) * 4 + 4096;
    let slots = if slots == 0 {
        need.div_ceil(seg_bytes) + 2
    } else {
        slots
    };
    let a2a = tp_ring::alltoall::A2aConfig {
        rank,
        world,
        max_rows,
        row_elems: h,
        seg_bytes,
        slots,
    };
    let ring = tp_ring::schedule::RingConfig {
        rank,
        world,
        elems: h.max(world as usize),
        seg_elems: 1024,
        slots: 4,
    };
    println!(
        "NEMO-TP-WIRE-BIND rank={rank} world={world} coord={coord} max_rows={max_rows} seg_bytes={seg_bytes} slots={slots} (stage {} B)",
        slots * seg_bytes
    );
    let t0 = std::time::Instant::now();
    let wire = tp_ring::uvwire::UvWire::bind_a2a(&ring, &a2a, &coord)
        .unwrap_or_else(|e| panic!("bind a2a wire: {e}"));
    println!("wire bound in {:.2}s", t0.elapsed().as_secs_f32());
    // THE ENGAGEMENT ASSERTION (the ep_gate pattern): a composite bind
    // with no live dev ptrs is a gate failure, never a fallback.
    if std::env::var("TEMPURA_WIRE_COMPOSITE").as_deref() == Ok("1") {
        let p = wire.composite_ptrs().unwrap_or_else(|| {
            panic!(
                "rank {rank}: TEMPURA_WIRE_COMPOSITE=1 but the wire carries NO composite dev ptrs"
            )
        });
        println!(
            "COMPOSITE_ENGAGED rank={} data={:#x} stage={:#x} a2a_stage_fwd={:#x} a2a_stage_rev={:#x} a2a_send_fwd={:#x} a2a_send_rev={:#x} ring_bytes={}",
            rank, p.data, p.stage, p.a2a_stage_fwd, p.a2a_stage_rev, p.a2a_send_fwd, p.a2a_send_rev, p.ring_bytes
        );
    }
    let run = NemoTpRun::new(shard, wire, seg_bytes, slots);
    let name = format!("tp{rank}");
    // #50 R7g (the composed-GPU arm): the bridge init over the RANK'S
    // SHARD — the EP block, group window, q-head envelope, and vocab
    // window through the stamped dims. Fail LOUDLY (the vacuous-arm
    // class: a silent CPU fall-back would produce the CPU arm's bits
    // and a vacuous pass).
    #[cfg(feature = "cutile")]
    if std::env::var("TEMPURA_NEMO_GPU").as_deref() == Ok("1") {
        let t_gpu = std::time::Instant::now();
        match tempura_engine::nemochonk_gpu::init_nemo_gpu_tp(
            &run.qw,
            &run.cfg,
            Some(&run.dims),
        ) {
            Ok(_) => println!(
                "NEMO-TP-GPU rank={rank} bridge ready in {:.1}s: ep=[{},{}) groups=[{},{}) mqa={}/{} vocab=[{},{})",
                t_gpu.elapsed().as_secs_f32(),
                run.dims.ep_lo,
                run.dims.ep_lo + run.dims.ep_len,
                run.dims.gdp_lo,
                run.dims.gdp_lo + run.dims.gdp_len,
                run.dims.mqa_real(),
                run.dims.mqa_global(),
                run.dims.base.vocab_lo,
                run.dims.base.vocab_lo + run.dims.base.vocab_loc,
            ),
            Err(e) => {
                println!("FAIL: nemo tp gpu bridge: {e}");
                std::process::exit(1);
            }
        }
    }
    let r = ppl_arm(
        &run,
        &run.cfg.clone(),
        &run.tokenizer,
        &run.metadata,
        corpus,
        &name,
    );
    if r.nan_steps != 0 {
        println!("FAIL: {} NaN steps", r.nan_steps);
        std::process::exit(1);
    }
    // the per-rank step-budget decomposition (criterion 3's early read)
    #[cfg(feature = "cutile")]
    if let Some(gpu) = tempura_engine::nemochonk_gpu::nemo_gpu() {
        print_gpu_stats(&gpu);
    }
    tp_rank_stats(&run, "wire");
    use tp_ring::alltoall::A2aWire as _;
    run.ep.lock().unwrap().wire.flush_grace(2000).ok();
}

const DEFAULT_PROMPT: &str = "The quick brown fox jumps over the lazy dog. In the beginning";

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: nemo_gate <model.gguf> [corpus] [mode]");
        std::process::exit(2);
    }
    let model_path = Path::new(&args[1]);
    let corpus_path = args.get(2).map(|s| Path::new(s));
    let mode = args.get(3).map(|s| s.as_str()).unwrap_or("all");

    // FAIL CLOSED on the vacuous-GPU-arm class (found by the R7c
    // mono-GPU anchor re-verify: a uverbs-only build silently ignored
    // TEMPURA_NEMO_GPU=1 and ran the CPU arm — the bits matched the CPU
    // anchor and the vacuous pass was only caught by the missing
    // NEMO-GPU bridge line).
    #[cfg(not(feature = "cutile"))]
    if std::env::var("TEMPURA_NEMO_GPU").as_deref() == Ok("1") {
        println!(
            "FAIL: TEMPURA_NEMO_GPU=1 but the cutile feature is not compiled in — \
             the arm would silently run CPU (the vacuous-pass class)"
        );
        std::process::exit(1);
    }

    // R7c (#50): the composed-TP arms dispatch BEFORE the mono load
    // (tp-inproc loads BOTH shards; tp loads the rank's shard + the
    // wire). Positional contract: [1] shard ([2] ignored for
    // tp-inproc, which reads --shards), [2] corpus, [3] mode.
    if mode == "tp-inproc" {
        let corpus = corpus_path.expect("tp-inproc needs the corpus as arg 2");
        tp_inproc_main(&args, corpus);
        return;
    }
    #[cfg(feature = "uverbs")]
    if mode == "tp" {
        let corpus = corpus_path.expect("tp needs the corpus as arg 2");
        tp_wire_main(&args, corpus);
        return;
    }
    if mode == "tp-coord" {
        let world = flag_u(&args, "--world", 2);
        let port = flag_u(&args, "--port", 29533) as u16;
        tp_ring::bootstrap::coordinator(world, port).unwrap();
        return;
    }
    // #50 A2 (the staging-copy round): the d33b-local staging gate — the
    // full bridge build (the loader open+populate from DISK, the register-
    // first anon staging, the repack-copy from the disk mmap, the
    // evict-behind + checksum + memory-arithmetic witnesses, the layout
    // ground-truth check) with NO fabric: the cache-state gate runs one
    // node. The #53 TP=3 demonstration composes this with the triangle.
    if mode == "staging-gate" {
        #[cfg(not(feature = "cutile"))]
        {
            println!("FAIL: staging-gate needs the cutile feature (the bridge's GPU class)");
            std::process::exit(1);
        }
        #[cfg(feature = "cutile")]
        {
            if std::env::var("TEMPURA_NEMO_GPU").as_deref() != Ok("1") {
                println!("FAIL: staging-gate needs TEMPURA_NEMO_GPU=1 (the class-pinning audit)");
                std::process::exit(1);
            }
            let shard = load_tp_shard(model_path);
            let t = std::time::Instant::now();
            match tempura_engine::nemochonk_gpu::init_nemo_gpu_tp(
                &shard.qw,
                &shard.config,
                Some(&shard.dims),
            ) {
                Ok(_) => println!(
                    "NEMO-STAGING-GATE PASS rank={} bridge ready in {:.1}s",
                    shard.dims.base.rank,
                    t.elapsed().as_secs_f32()
                ),
                Err(e) => {
                    println!("FAIL: NEMO-STAGING-GATE bridge: {e}");
                    std::process::exit(1);
                }
            }
        }
        return;
    }

    let t0 = std::time::Instant::now();
    let loader = tempura_engine::gguf_loader::GgufLoader::from_file_quantized(model_path)
        .expect("failed to open GGUF file");
    let config: ModelConfig = loader.config.clone();
    let metadata = loader.metadata.clone();
    println!(
        "NEMO-LOAD ok in {:.1}s: arch nemochonk, {} layers, hidden {}, vocab {}",
        t0.elapsed().as_secs_f32(),
        config.num_layers,
        config.hidden_size,
        config.vocab_size
    );
    let nx = config
        .nemochonk
        .as_ref()
        .expect("not a nemochonk GGUF");
    println!(
        "NEMO-CFG hc={} gdp(g={},d={},inner={},r={},conv={}) mqa(heads={},dim={},idx={},topk={}) moe(e={},k={},latent={},scale={})",
        nx.hc,
        nx.gdp_groups,
        nx.gdp_state,
        nx.gdp_inner,
        nx.gdp_householder,
        nx.gdp_conv,
        nx.mqa_heads,
        nx.mqa_head_dim,
        nx.idx_heads,
        nx.idx_top_k,
        nx.n_experts,
        nx.n_experts_used,
        nx.moe_latent,
        nx.routed_scale
    );
    println!(
        "NEMO-CFG ffn_len {:?}",
        &nx.ffn_len[..nx.ffn_len.len().min(8)]
    );
    println!(
        "NEMO-CFG ffn_exp_len {:?}",
        &nx.ffn_exp_len[..nx.ffn_exp_len.len().min(8)]
    );

    let tokenizer = Tokenizer::from_gguf_metadata(&metadata).expect("tokenizer extraction failed");
    let t1 = std::time::Instant::now();
    let qw = loader.to_quantized_weights();
    // rung 2: the GPU bridge (TEMPURA_NEMO_GPU=1) — registers the GGUF
    // pages DEVICEMAP + builds the MXFP4 expert blob views. Fail LOUDLY:
    // a gate arm that silently fell back to CPU would be a vacuous PASS.
    #[cfg(feature = "cutile")]
    let gpu_arm = std::env::var("TEMPURA_NEMO_GPU").as_deref() == Ok("1");
    #[cfg(feature = "cutile")]
    if gpu_arm {
        let t_gpu = std::time::Instant::now();
        match tempura_engine::nemochonk_gpu::init_nemo_gpu(&qw, &config) {
            Ok(_) => println!(
                "NEMO-GPU bridge ready in {:.1}s",
                t_gpu.elapsed().as_secs_f32()
            ),
            Err(e) => {
                println!("FAIL: nemo gpu bridge: {e}");
                std::process::exit(1);
            }
        }
    }
    let mut model = TransformerModel::new(config.clone(), KernelPipeline::cpu_native());
    model.quantized_weights = Some(qw);
    println!("NEMO-WEIGHTS ready in {:.1}s", t1.elapsed().as_secs_f32());

    let run = mode == "all" || mode == "greedy";
    if run {
        greedy_arm(&model, &config, &tokenizer, &metadata);
    }
    let run = mode == "all" || mode == "ppl" || mode == "digest";
    if run && corpus_path.is_some() {
        let corpus_path = corpus_path.unwrap();
        // R7c: ONE protocol implementation shared with the composed-TP
        // arms (ppl_arm) — any deviation would void the bit-exact
        // comparison.
        let r = ppl_arm(&model, &config, &tokenizer, &metadata, corpus_path, "mono");
        // #50 R7g: the consult-arm timing lines (shared with the TP ranks)
        #[cfg(feature = "cutile")]
        if let Some(gpu) = tempura_engine::nemochonk_gpu::nemo_gpu() {
            print_gpu_stats(&gpu);
        }
        if mode == "digest" || mode == "all" {
            // per-position logprob ladder (the TD-ladder class): prints the
            // first 32 positions' target-logprobs at 17 digits
            let lp: &Vec<f64> = &r.logprobs;
            let n = lp.len().min(32);
            let ladder: Vec<String> = lp[..n]
                .iter()
                .map(|v| format!("{v:.17e}"))
                .collect();
            println!("NEMO-LADDER {n} {}", ladder.join(" "));
            let lps32: Vec<f32> = r.logprobs.iter().map(|v| *v as f32).collect();
            println!("NEMO-DIGEST bits_sum {:016x}", f64_bits_sum(&lps32));
        }
        if r.nan_steps != 0 {
            println!("FAIL: {} NaN steps", r.nan_steps);
            std::process::exit(1);
        }
    }
    if mode == "u1probe" || mode == "all" {
        u1_probe(model.quantized_weights.as_ref().expect("weights"));
    }
}

/// #50: the consult-arm timing lines (the step-budget decomposition
/// — criterion 3's early read). Shared by the mono path and the
/// composed-TP ranks (printed per rank).
#[cfg(feature = "cutile")]
fn print_gpu_stats(gpu: &std::sync::Arc<tempura_engine::nemochonk_gpu::NemoGpuModel>) {
        let (micros, steps) = gpu.gdp_stats();
        if steps > 0 {
            println!(
                "NEMO-GDP {} steps, total {:.3}s, {:.3} ms/step (all GDP sublayers)",
                steps,
                micros as f64 / 1e6,
                micros as f64 / 1e3 / steps as f64
            );
        }
        // #50 rung 4: the lm_head arm's timing line
        let (lm_us, lm_steps) = gpu.lm_stats();
        if lm_steps > 0 {
            println!(
                "NEMO-LM {} steps, {:.3} ms/step (lm_head)",
                lm_steps,
                lm_us as f64 / 1e3 / lm_steps as f64
            );
        }
        // #50 rung 4 class 2: the MoE-host arm's timing lines
        let ((pre_us, pre_steps), (post_us, post_steps)) = gpu.moe_host_stats();
        if pre_steps > 0 {
            println!(
                "NEMO-MOEHOST pre {} steps, {:.3} ms/step; post {} steps, {:.3} ms/step",
                pre_steps,
                pre_us as f64 / 1e3 / pre_steps as f64,
                post_steps,
                post_us as f64 / 1e3 / post_steps as f64
            );
        }
        // #50 rung 4 class 3: the MQA arm's timing line
        let (mqa_us, mqa_steps) = gpu.mqa_stats();
        if mqa_steps > 0 {
            println!(
                "NEMO-MQA {} steps, {:.3} ms/step (projections)",
                mqa_steps,
                mqa_us as f64 / 1e3 / mqa_steps as f64
            );
        }
        // #50 rung 5: the decode-attention arm's timing line
        let (attn_us, attn_steps) = gpu.attn_stats();
        if attn_steps > 0 {
            println!(
                "NEMO-MQAATTN {} steps, {:.3} ms/step (attention+softmax, all MQA sublayers)",
                attn_steps,
                attn_us as f64 / 1e3 / attn_steps as f64
            );
        }
        // #50 rung 5 lever 2: the bridge-chain decomposition (the
        // NEMO_BRIDGE_PROF sync-per-op protocol)
        let (h2d, qx, up, clamp, qa, down, gather, d2h) = gpu.bridge_stats();
        if h2d.1 > 0 {
            let ms = |x: &(u64, u64)| x.0 as f64 / 1e3 / x.1 as f64;
            println!(
                "NEMO-MOEEXP {} layer-calls: h2d {:.3} | quant_x {:.3} | mma_up {:.3} | clamp {:.3} | quant_act {:.3} | mma_down {:.3} | gather {:.3} | d2h {:.3} ms/layer-call (sum {:.3})",
                h2d.1,
                ms(&h2d),
                ms(&qx),
                ms(&up),
                ms(&clamp),
                ms(&qa),
                ms(&down),
                ms(&gather),
                ms(&d2h),
                ms(&h2d) + ms(&qx) + ms(&up) + ms(&clamp) + ms(&qa) + ms(&down) + ms(&gather) + ms(&d2h),
            );
        }
        // #50 rung 4 class 4: the dense arm's timing line
        let (dense_us, dense_steps) = gpu.dense_stats();
        if dense_steps > 0 {
            println!(
                "NEMO-DENSE {} steps, {:.3} ms/step",
                dense_steps,
                dense_us as f64 / 1e3 / dense_steps as f64
            );
        }
}

fn greedy_arm<M: tempura_engine::model::InferenceModel>(
    model: &M,
    config: &ModelConfig,
    tokenizer: &Tokenizer,
    metadata: &std::collections::HashMap<String, tempura_engine::gguf_loader::GgufValue>,
) {
    let prompt = std::fs::read_to_string(
        std::env::var("NEMO_PROMPT_FILE").unwrap_or_else(|_| "prompt.txt".into()),
    )
    .unwrap_or_else(|_| DEFAULT_PROMPT.to_string());
    let steps = env_usize("NEMO_GREEDY_STEPS", 64);
    // tempura's Tokenizer::encode already prepends BOS when the GGUF sets
    // tokenizer.ggml.add_bos_token (llama-cli's common_tokenize parity) —
    // no extra insert here (the double-BOS bug shifted every comparison)
    let prompt_tokens = tokenizer.encode(&prompt).expect("prompt tokenization failed");
    let _ = metadata;
    println!(
        "NEMO-GREEDY prompt {} chars -> {} tokens; decoding {} steps",
        prompt.len(),
        prompt_tokens.len(),
        steps
    );
    let ids: Vec<String> = prompt_tokens.iter().take(24).map(|t| t.to_string()).collect();
    println!("NEMO-TOKIDS first24 [{}]", ids.join(","));

    let mut session = InferenceSession::new(config, Default::default(), 42);
    let t0 = std::time::Instant::now();
    let logits = model.forward(&mut session, &prompt_tokens);
    println!(
        "NEMO-GREEDY prefill {} tokens in {:.2}s",
        prompt_tokens.len(),
        t0.elapsed().as_secs_f32()
    );
    let mut chain: Vec<u32> = Vec::with_capacity(steps);
    let mut logprobs: Vec<f64> = Vec::with_capacity(steps);
    // forward returns the LAST token's logits (the InferenceModel
    // contract) — the prefill's final row IS the first decode input
    let mut cur = logits;
    for step in 0..steps {
        // greedy argmax + the top-1 logprob (ln softmax at the argmax)
        let (argmax, _) = cur
            .iter()
            .enumerate()
            .rev()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap();
        let max_l = cur[argmax];
        // logsumexp for the logprob (f64 for the print)
        let mut lse: f64 = 0.0;
        let mut m = f32::NEG_INFINITY;
        for v in cur.iter() {
            if *v > m {
                m = *v;
            }
        }
        for v in cur.iter() {
            lse += (*v - m).exp() as f64;
        }
        lse = lse.ln() + m as f64;
        let lp = max_l as f64 - lse;
        chain.push(argmax as u32);
        logprobs.push(lp);
        let t1 = std::time::Instant::now();
        cur = model.forward(&mut session, &[argmax as u32]);
        if step < 8 || step % 16 == 0 {
            println!(
                "NEMO-STEP {step} tok {argmax} lp {lp:.17e} ({:.1} ms)",
                t1.elapsed().as_secs_f32() * 1e3
            );
        }
    }
    let ids: Vec<String> = chain.iter().map(|t| t.to_string()).collect();
    println!("NEMO-CHAIN {}", ids.join(","));
    let lps: Vec<String> = logprobs.iter().map(|v| format!("{v:.17e}")).collect();
    println!("NEMO-CHAINLP {}", lps.join(","));
    let text = tokenizer.decode(&chain).unwrap_or_default();
    println!("NEMO-TEXT {text}");
}

fn u1_probe(qw: &tempura_engine::weights::QuantizedWeights) {
    // The U1 question: does the GGUF carry vLLM's sigmoid-baked read
    // gates (values in (0,1)), 2*sigmoid write gates (in (0,2)), and a
    // DIAGONAL mix (= the per-stream retention)? Or llama.cpp's own
    // linear read/mix semantics with full-rank mixes? Print the ranges.
    let fetch = |name: &str| -> Option<Vec<f32>> {
        if let Some(v) = qw.get_f32(name) {
            return Some(v.to_vec());
        }
        if let Some((dtype, bytes)) = qw.get_typed(name) {
            let n = bytes.len() / dtype.type_size() * dtype.block_size();
            return Some(tempura_kernels::ggml::dequantize::dequantize_to_f32(
                dtype, bytes, n,
            ));
        }
        None
    };
    let probe = |name: &str| {
        if let Some(w) = fetch(name) {
            let (mn, mx) = w.iter().fold((f32::MAX, f32::NEG_INFINITY), |(a, b), v| {
                (a.min(*v), b.max(*v))
            });
            println!("NEMO-U1 {name} len {} min {mn:.6} max {mx:.6}", w.len());
            if name.ends_with("hc_attn_mix.weight") && w.len() == 9 {
                println!(
                    "NEMO-U1 mix diag [{:.6} {:.6} {:.6}] offdiag [{:.6} {:.6} {:.6} {:.6} {:.6} {:.6}]",
                    w[0], w[4], w[8], w[1], w[2], w[3], w[5], w[6], w[7]
                );
            }
        } else {
            println!("NEMO-U1 {name} NOT FOUND");
        }
    };
    probe("model.layers.0.hc_attn_read.weight");
    probe("model.layers.0.hc_attn_write.weight");
    probe("model.layers.0.hc_attn_mix.weight");
    probe("model.layers.0.hc_ffn_read.weight");
    probe("model.layers.0.hc_ffn_write.weight");
    probe("model.layers.0.hc_ffn_mix.weight");
    probe("model.layers.3.hc_moe_read.weight");
    probe("model.hc_head_read.weight");
    // the GDP gate tensors: ssm_a must be NEGATIVE (decay multipliers — a
    // positive value explodes the recurrent state); print full values
    for name in [
        "model.layers.0.ssm.A_log.weight",
        "model.layers.0.ssm.dt_proj.bias",
        "model.layers.0.hc_attn_read.weight",
        "model.layers.0.hc_attn_write.weight",
        "model.layers.0.hc_ffn_write.weight",
        "model.layers.3.hc_attn_mix.weight",
        "model.layers.3.hc_attn_read.weight",
        "model.layers.3.hc_attn_write.weight",
        "model.layers.3.hc_moe_read.weight",
        "model.layers.3.hc_ffn_read.weight",
    ] {
        if let Some(w) = fetch(name) {
            let vs: Vec<String> = w.iter().map(|v| format!("{v:.4}")).collect();
            println!("NEMO-U1 {name} = [{}]", vs.join(", "));
        } else {
            println!("NEMO-U1 {name} NOT FOUND");
        }
    }
}
