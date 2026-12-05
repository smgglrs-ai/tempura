//! PD (prefill/decode disaggregation) perplexity gate harness: real-model,
//! real-corpus teacher-forced scoring where every chunk's KV session
//! physically crosses the network transfer boundary between prefill and
//! scoring. Compares against the monolithic `eval::perplexity` — the
//! transfer is lossless by design, so the gate is EXACT NLL equality.
//!
//! Usage: pd_eval <model.gguf> <corpus.txt>
//! Env:
//!   TEMPURA_PPL_CTX      tokens per chunk (default 512)
//!   TEMPURA_PPL_CHUNKS   max chunks (default 16; -1 = all)
//!   TEMPURA_PD_NET       comma list of arms to run:
//!                        loopback,paged,nixl,nixlpaged (default: all
//!                        available; nixl arms need --features nixl)
//!   TEMPURA_PD_TOLERANCE max |pd_nll - mono_nll| (default 0 = exact;
//!                        any nonzero value must be justified in
//!                        docs/status)
//! Exit code 0 = all requested arms PASS (equality + 0 NaN), 1 = fail.

use std::path::Path;

use tempura_engine::config::ModelConfig;
use tempura_engine::eval::{perplexity, PplOptions, PplResult};
use tempura_engine::eval_pd::{
    perplexity_pd, LoopbackWire, PagedLoopbackWire, PD_BLOCK_SIZE,
};
use tempura_engine::model::InferenceModel;
use tempura_engine::model::TransformerModel;
use tempura_engine::pipeline::KernelPipeline;
use tempura_engine::tokenizer::Tokenizer;

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

fn report(name: &str, r: &PplResult) {
    println!(
        "  {name:<12} ppl {:>10.4}  nll {:.6} (bits {:x})  count {}  chunks {}  NaN {}  {:.1}s",
        r.ppl,
        r.nll,
        r.nll.to_bits(),
        r.count,
        r.chunks,
        r.nan_steps,
        r.elapsed_s
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: pd_eval <model.gguf> <corpus>");
        std::process::exit(2);
    }
    let model_path = Path::new(&args[1]);
    let corpus_path = Path::new(&args[2]);
    let n_ctx = env_usize("TEMPURA_PPL_CTX", 512);
    let max_chunks: Option<usize> = match std::env::var("TEMPURA_PPL_CHUNKS") {
        Ok(v) if v == "-1" => None,
        Ok(v) => v.parse::<i64>().ok().map(|n| n.max(0) as usize),
        Err(_) => Some(16),
    };
    let tolerance: f64 = std::env::var("TEMPURA_PD_TOLERANCE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.0);
    let arms: Vec<String> = std::env::var("TEMPURA_PD_NET")
        .unwrap_or_else(|_| {
            #[cfg(feature = "nixl")]
            {
                "loopback,paged,nixl,nixlpaged".into()
            }
            #[cfg(not(feature = "nixl"))]
            {
                "loopback,paged".into()
            }
        })
        .split(',')
        .map(|s| s.trim().to_lowercase())
        .filter(|s| !s.is_empty())
        .collect();

    // The NIXL receiver arena must hold one session stream per slot (half
    // the arena each, double-buffered). The backend default (64 MiB) is
    // too small for eval-shape sessions — a 257-token qwen3-0.6B prefill
    // is ~60 MB of f32 KV — so default the harness to a roomier arena
    // unless the caller pinned one. (The coordinator's fixed default is
    // the same latent limit; recorded in docs/status round 8.)
    #[cfg(feature = "nixl")]
    if std::env::var("TEMPURA_NIXL_ARENA_MB").is_err() {
        std::env::set_var("TEMPURA_NIXL_ARENA_MB", "256");
    }

    println!("=== tempura PD perplexity gate (round 8) ===");
    println!("  Model:  {}", model_path.display());
    println!("  Corpus: {}", corpus_path.display());
    println!("  n_ctx: {n_ctx}, max chunks: {:?}, arms: {arms:?}, tolerance: {tolerance}", max_chunks);

    let t0 = std::time::Instant::now();
    let loader =
        tempura_engine::gguf_loader::GgufLoader::from_file_quantized(model_path)
            .expect("failed to open GGUF file");
    let config: ModelConfig = loader.config.clone();
    let metadata = loader.metadata.clone();
    println!("  GGUF parsed in {:.1}s", t0.elapsed().as_secs_f32());

    let tokenizer = Tokenizer::from_gguf_metadata(&metadata)
        .expect("tokenizer extraction failed");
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
    let tokens = tokenizer.encode(&corpus).expect("corpus tokenization failed");
    println!(
        "  Corpus: {} chars -> {} tokens ({} full chunks of {n_ctx})",
        corpus.len(),
        tokens.len(),
        tokens.len() / n_ctx
    );

    let t1 = std::time::Instant::now();
    let qw = loader.to_quantized_weights();
    let mut model = TransformerModel::new(config.clone(), KernelPipeline::cpu_native());
    model.quantized_weights = Some(qw);
    println!("  Weights ready in {:.1}s", t1.elapsed().as_secs_f32());

    let opts = PplOptions {
        n_ctx,
        max_chunks,
        bos,
        progress: true,
        collect_logprobs: false,
    };

    println!("\n--- monolithic reference ---");
    let mono = perplexity(&model, &config, &tokens, &opts)
        .expect("corpus too short for one chunk");
    report("monolithic", &mono);
    if mono.nan_steps != 0 {
        println!("FAIL: monolithic path produced {} NaN steps", mono.nan_steps);
        std::process::exit(1);
    }

    let mut failures = 0usize;

    for arm in &arms {
        println!("\n--- PD arm: {arm} ---");
        let res = match arm.as_str() {
            "loopback" => {
                let mut wire = LoopbackWire { block_size: PD_BLOCK_SIZE, adversarial: true };
                perplexity_pd(&model, &config, &tokens, &opts, &mut |t, sid| wire.ship(t, sid))
            }
            "paged" => {
                let mut wire = PagedLoopbackWire::new(&config, PD_BLOCK_SIZE, true);
                perplexity_pd(&model, &config, &tokens, &opts, &mut |t, sid| wire.ship(t, sid))
            }
            #[cfg(feature = "nixl")]
            "nixl" => {
                let mut wire = tempura_engine::eval_pd::NixlWire::new(PD_BLOCK_SIZE)
                    .expect("nixl wire setup");
                perplexity_pd(&model, &config, &tokens, &opts, &mut |t, sid| wire.ship(t, sid))
            }
            #[cfg(feature = "nixl")]
            "nixlpaged" => {
                let total_pages = config.num_attention_layers()
                    * config.max_seq_len.div_ceil(PD_BLOCK_SIZE);
                let mut wire = tempura_engine::eval_pd::NixlPagedWire::new(
                    total_pages,
                    config.max_seq_len,
                    PD_BLOCK_SIZE,
                )
                .expect("nixl paged wire setup");
                perplexity_pd(&model, &config, &tokens, &opts, &mut |t, sid| {
                    wire.ship(t, sid, &config)
                })
            }
            other => {
                println!("  (unknown arm {other:?} — skipped; known: loopback,paged[,nixl,nixlpaged])");
                continue;
            }
        }
        .expect("corpus too short for one chunk");
        report(arm, &res);

        let delta = (res.nll - mono.nll).abs();
        let count_ok = res.count == mono.count;
        let nan_ok = res.nan_steps == 0;
        let nll_ok = if tolerance == 0.0 {
            res.nll.to_bits() == mono.nll.to_bits()
        } else {
            delta <= tolerance
        };
        if nll_ok && count_ok && nan_ok {
            println!(
                "  PASS: {arm} nll {} mono (delta {delta:e}, tolerance {tolerance}), count ok, 0 NaN",
                if tolerance == 0.0 { "BIT-EXACT vs" } else { "within tolerance of" }
            );
        } else {
            failures += 1;
            println!(
                "  FAIL: {arm} nll delta {delta:e} (tolerance {tolerance}), count {} vs {}, NaN {}",
                res.count, mono.count, res.nan_steps
            );
        }
    }

    println!("\n=== verdict: {} ===", if failures == 0 { "PASS" } else { "FAIL" });
    std::process::exit(if failures == 0 { 0 } else { 1 });
}
