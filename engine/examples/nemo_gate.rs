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

fn f64_bits_sum(x: &[f32]) -> u64 {
    // a stable digest: the sum of the f32 bit patterns (collision-safe
    // enough for divergence localization; position-wise digests below)
    let mut acc: u64 = 0;
    for v in x {
        acc = acc.wrapping_add(v.to_bits() as u64).wrapping_mul(0x100000001b3);
    }
    acc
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
            "NEMO-CORPUS {} chars -> {} tokens (ctx {n_ctx}, chunks {:?})",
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
        let r = perplexity(&model, &config, &tokens, &opts)
            .expect("corpus too short for one chunk");
        report("mono", &r);
        // #50 rung 3 rung 1: the GDP arm's accumulated per-step timing
        // (the exit measurement -- the ppl is ~99.6% m=1 decode, so
        // gdp_steps counts the decode-step GDP sublayer invocations).
        #[cfg(feature = "cutile")]
        if let Some(gpu) = tempura_engine::nemochonk_gpu::nemo_gpu() {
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
