// bench-perplexity -- corpus-level perplexity comparison: tempura GPU vs
// tempura CPU vs llama.cpp, on the same GGUF and the same corpus file
// (WikiText-2 raw test set by default).
//
// This is quality benchmark (a) from the 2026-10-30 plan: perplexity is the
// most implementation-robust quality metric -- no argmax, no sampling, just
// "are our logits as good as theirs?" averaged over the whole corpus.
//
// The scoring algorithm (engine/src/eval.rs) replicates llama.cpp's
// tools/perplexity default exactly: non-overlapping n_ctx chunks, BOS at
// every chunk start, positions [n_ctx/2, n_ctx-2] scored, f64 log-softmax
// NLL. llama.cpp batch-evaluates each chunk; we prefill the first half and
// decode the second (causal attention makes per-position logits identical,
// the difference is only which kernel path computes them).
//
// Run (laptop -> fishtank):
//   scripts/gpu-remote.sh bench perplexity Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf
// Local (needs a GPU):
//   cargo run -p tempura-bench-gpu --release --bin bench-perplexity -- \
//     /path/to/model.gguf /path/to/wiki.test.raw
//
// Env knobs:
//   TEMPURA_PPL_CTX        chunk/context size (default 512, llama.cpp -c)
//   TEMPURA_PPL_CHUNKS     max chunks, -1 = whole corpus (default 32)
//   TEMPURA_PPL_MAX_RATIO  GPU-vs-CPU pass gate on ppl ratio (default 1.10)
//   TEMPURA_NO_LLAMA=1     skip the llama.cpp reference run
//   LLAMA_PPL              llama-perplexity binary (default: llama.cpp build)

use std::path::{Path, PathBuf};
use std::time::Instant;
use tempura_engine::eval::{perplexity, PplOptions, PplResult};
use tempura_engine::gguf_loader::GgufLoader;
use tempura_engine::model::TransformerModel;
#[cfg(feature = "cutile")]
use tempura_engine::model::CutileInferenceWrapper;
use tempura_engine::pipeline::KernelPipeline;
use tempura_engine::tokenizer::Tokenizer;

const DEFAULT_MODEL: &str = "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf";
const DEFAULT_MAX_CHUNKS: i64 = 32;
const DEFAULT_CTX: usize = 512;

fn env_i64(name: &str, default: i64) -> i64 {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

fn env_f64(name: &str, default: f64) -> f64 {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

fn resolve_model_path(arg: Option<String>) -> PathBuf {
    let store = {
        let cache = std::env::var("XDG_CACHE_HOME").unwrap_or_else(|_| {
            format!("{}/.cache", std::env::var("HOME").unwrap_or_default())
        });
        Path::new(&cache).join("tempura/models")
    };
    match arg {
        Some(p) => {
            let pb = PathBuf::from(&p);
            if pb.exists() {
                pb
            } else {
                let cand = store.join(&p);
                if cand.exists() {
                    cand
                } else {
                    pb
                }
            }
        }
        None => store.join(DEFAULT_MODEL),
    }
}

fn resolve_corpus_path(arg: Option<String>) -> PathBuf {
    if let Some(p) = arg {
        return PathBuf::from(p);
    }
    let cache = std::env::var("XDG_CACHE_HOME")
        .unwrap_or_else(|_| format!("{}/.cache", std::env::var("HOME").unwrap_or_default()));
    let default = Path::new(&cache).join("tempura/eval/wikitext-2-raw/wiki.test.raw");
    if default.exists() {
        default
    } else {
        // llama.cpp keeps a copy under its tests/ in some checkouts.
        let home = std::env::var("HOME").unwrap_or_default();
        let alt = Path::new(&home).join("Code/github.com/llama.cpp/tests/wikitext-2-raw/wiki.test.raw");
        if alt.exists() {
            alt
        } else {
            default
        }
    }
}

/// Run llama-perplexity on the same model + corpus and parse the final PPL.
fn llama_perplexity(
    bin: &str,
    model: &Path,
    corpus: &Path,
    n_ctx: usize,
    max_chunks: Option<usize>,
) -> Option<f64> {
    let mut cmd = std::process::Command::new(bin);
    cmd.arg("-m").arg(model)
        .arg("-f").arg(corpus)
        .arg("-c").arg(n_ctx.to_string())
        .arg("-ngl").arg("0") // CPU reference -- quality, not speed
        .arg("--no-warmup");
    if let Some(n) = max_chunks {
        cmd.arg("--chunks").arg(n.to_string());
    }
    let out = cmd.output().ok()?;
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    if !out.status.success() {
        eprintln!("  llama-perplexity exited with {:?}:", out.status.code());
        for line in text.lines().filter(|l| l.contains("error") || l.contains("ERR")).take(5) {
            eprintln!("    {line}");
        }
        return None;
    }
    // Modern: "Final estimate: PPL = 12.3456"; older: "perplexity: 12.3456 [114/114]"
    let mut ppl = None;
    for line in text.lines().rev() {
        if let Some(rest) = line.split("PPL =").nth(1) {
            if let Ok(v) = rest.trim().split_whitespace().next().unwrap_or("").parse::<f64>() {
                ppl = Some(v);
                break;
            }
        }
        if let Some(rest) = line.split("perplexity:").nth(1) {
            if let Ok(v) = rest.trim().split_whitespace().next().unwrap_or("").parse::<f64>() {
                ppl = Some(v);
                break;
            }
        }
    }
    ppl
}

fn report_line(name: &str, r: &PplResult) {
    println!(
        "  {name:<12} ppl {:>10.4}  (avg nll {:.4}, {} tokens, {} chunks, {} NaN steps, {:.1}s)",
        r.ppl,
        r.avg_nll(),
        r.count,
        r.chunks,
        r.nan_steps,
        r.elapsed_s
    );
}

fn main() {
    let mut args = std::env::args().skip(1).filter(|a| !a.starts_with("--"));
    let model_path = resolve_model_path(args.next());
    let corpus_path = resolve_corpus_path(args.next());
    let n_ctx = env_i64("TEMPURA_PPL_CTX", DEFAULT_CTX as i64).max(64) as usize;
    let max_chunks_raw = env_i64("TEMPURA_PPL_CHUNKS", DEFAULT_MAX_CHUNKS);
    let max_chunks = if max_chunks_raw < 0 {
        None
    } else {
        Some(max_chunks_raw as usize)
    };
    let max_ratio = env_f64("TEMPURA_PPL_MAX_RATIO", 1.10);

    println!("=== tempura perplexity comparison (GPU vs CPU vs llama.cpp) ===\n");
    println!("  Model:  {}", model_path.display());
    println!("  Corpus: {}", corpus_path.display());
    println!("  n_ctx: {n_ctx}, max chunks: {}", match max_chunks {
        Some(n) => n.to_string(),
        None => "all".to_string(),
    });

    let corpus = if std::env::var("TEMPURA_PPL_PROBE").is_ok() {
        // Probe mode: exact token ids come from the probe file; no corpus
        // eval runs, so skip the read.
        String::new()
    } else {
        std::fs::read_to_string(&corpus_path)
            .unwrap_or_else(|e| panic!("failed to read corpus {}: {e}", corpus_path.display()))
    };

    // --- Load GGUF (GPU side) ---
    println!("\nLoading GGUF...");
    let t0 = Instant::now();
    let loader_gpu =
        GgufLoader::from_file_quantized(&model_path).expect("failed to open GGUF file");
    let mut config = loader_gpu.config.clone();
    // eval sessions only ever hold n_ctx tokens (non-overlapping chunks);
    // a 1M native context (qwen4) would allocate ~23 GB of CPU KV per
    // session. Clamp -- llama.cpp's -c does the same.
    config.max_seq_len = config.max_seq_len.min(n_ctx);
    let metadata = loader_gpu.metadata.clone();
    println!("  Parsed in {:.2}s", t0.elapsed().as_secs_f64());

    let tokenizer = Tokenizer::from_gguf_metadata(&metadata)
        .expect("tokenizer extraction failed (perplexity needs the real tokenizer)");
    // llama-perplexity substitutes BOS at chunk starts ONLY when the vocab
    // has add_bos (qwen35: add_bos_token=false -- no substitution). Passing
    // bos unconditionally diverged the eval (found via Bonsai 2 4B: tempura
    // 14.93 vs llama 16.13 with BOS-forced, matching without).
    let add_bos = metadata
        .get("tokenizer.ggml.add_bos_token")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let bos = if add_bos {
        tokenizer.bos_token_id()
    } else {
        None
    };
    println!("  Tokenizer: ok (bos={bos:?})");

    let t1 = Instant::now();
    let corpus_tokens = tokenizer.encode(&corpus).expect("corpus tokenization failed");
    println!(
        "  Corpus: {} chars -> {} tokens in {:.1}s ({} full chunks of {n_ctx})",
        corpus.len(),
        corpus_tokens.len(),
        t1.elapsed().as_secs_f64(),
        corpus_tokens.len() / n_ctx,
    );

    // TEMPURA_PPL_DUMP_TOKENS=path: write one token id per line and exit --
    // tokenization diff against llama.cpp's --save-all-logits token block.
    if let Ok(path) = std::env::var("TEMPURA_PPL_DUMP_TOKENS") {
        std::fs::write(&path, corpus_tokens.iter().map(|t| t.to_string()).collect::<Vec<_>>().join("\n"))
            .expect("failed to write token dump");
        println!("  Token dump written to {path} ({} tokens), exiting", corpus_tokens.len());
        std::process::exit(0);
    }

    let opts = PplOptions {
        n_ctx,
        max_chunks,
        chunk_offset: env_i64("TEMPURA_PPL_OFFSET", 0).max(0) as usize,
        bos,
        progress: true,
        collect_logprobs: std::env::var("TEMPURA_PPL_DUMP_LOGPROBS").is_ok(),
    };

    // --- GPU model ---
    // TEMPURA_PPL_NO_GPU=1 skips the GPU side (CPU-only hosts, or models
    // whose GPU path has open gaps -- e.g. QKV biases are not yet applied
    // on GPU, see AGENTS.md).
    #[cfg(feature = "cutile")]
    let mut wrapper: Option<CutileInferenceWrapper> = None;
    #[cfg(feature = "cutile")]
    if std::env::var("TEMPURA_PPL_NO_GPU").is_err() {
        println!("\nUploading weights to GPU...");
        let t2 = Instant::now();
        let qw_gpu = loader_gpu.to_quantized_weights();
        let mut w = CutileInferenceWrapper::new(config.clone());
        w.load_quantized(qw_gpu);
        println!("  Loaded in {:.2}s", t2.elapsed().as_secs_f64());
        wrapper = Some(w);
    }

    // --- CPU reference model ---
    println!("Building CPU reference model...");
    let t3 = Instant::now();
    let loader_cpu =
        GgufLoader::from_file_quantized(&model_path).expect("failed to re-open GGUF file");
    let qw_cpu = loader_cpu.to_quantized_weights();
    let mut cpu_model =
        TransformerModel::new(config.clone(), KernelPipeline::cpu_native());
    cpu_model.quantized_weights = Some(qw_cpu);
    println!("  Ready in {:.2}s", t3.elapsed().as_secs_f64());

    // --- TEMPURA_PPL_PROBE=path: reference-bisect mode ------------------
    // Read exact token ids from `path`, run ONE forward per side, dump the
    // logits to <path>.cpu.bin / <path>.gpu.bin, exit. Compare against
    // llama.cpp's tests-ggml/llama_logitprobe.cpp output for the same ids.
    // Length bisect: 1 token trivializes attention+RoPE (pos 0 self-attend,
    // identity rotation), so a mismatch there indicts the weight/norm/GEMM
    // stack; divergence appearing only at longer lengths indicts
    // attention/RoPE/KV.
    if let Ok(p) = std::env::var("TEMPURA_PPL_PROBE") {
        use tempura_engine::session::InferenceSession;
        use tempura_engine::trace::TraceLevel;
        use tempura_engine::model::InferenceModel;
        let ids: Vec<u32> = std::fs::read_to_string(&p)
            .expect("failed to read probe token file")
            .split_whitespace()
            .map(|s| s.parse().expect("bad token id in probe file"))
            .collect();
        println!("\n--- probe: {} tokens from {p} ---", ids.len());
        let stats = |name: &str, l: &[f32]| {
            let mean = l.iter().sum::<f32>() / l.len() as f32;
            let std = (l.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / l.len() as f32).sqrt();
            let mut idx: Vec<usize> = (0..l.len()).collect();
            idx.sort_unstable_by(|&a, &b| l[b].total_cmp(&l[a]));
            println!(
                "  {name}: max={:.3} mean={:.3} std={std:.3} top5={:?}",
                l.iter().copied().fold(f32::NEG_INFINITY, f32::max),
                mean,
                idx.iter().take(5).map(|&k| (k, l[k])).collect::<Vec<_>>()
            );
        };
        #[cfg(feature = "cutile")]
        let sides: Vec<(&str, &dyn InferenceModel)> = if let Some(ref w) = wrapper {
            vec![("cpu", &cpu_model as &dyn InferenceModel), ("gpu", w as &dyn InferenceModel)]
        } else {
            vec![("cpu", &cpu_model as &dyn InferenceModel)]
        };
        #[cfg(not(feature = "cutile"))]
        let sides: Vec<(&str, &dyn InferenceModel)> =
            vec![("cpu", &cpu_model as &dyn InferenceModel)];
        for (name, model) in sides {
            let mut s = InferenceSession::new(&config, TraceLevel::Off, 0);
            let l = model.forward(&mut s, &ids);
            stats(name, &l);
            let bytes: Vec<u8> = l.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(format!("{p}.{name}.bin"), bytes)
                .expect("failed to write probe logits");
            // TEMPURA_PPL_DUMP_KV=1 (CPU side): the raw f16 K cache for every
            // layer, position-major [token, kv_heads, head_dim] -- byte-level
            // diff against llama.cpp's llama_state_seq_get_data K blocks.
            if name == "cpu" && std::env::var("TEMPURA_PPL_DUMP_KV").is_ok() {
                let stride = config.num_kv_heads * config.head_dim;
                let mut out: Vec<u8> = Vec::with_capacity(
                    config.num_layers * ids.len() * stride * 2,
                );
                for layer in 0..config.num_attention_layers() {
                    let k = s.cache.k_data_f16(layer, ids.len());
                    for v in k {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
                std::fs::write(format!("{p}.kcache.bin"), out)
                    .expect("failed to write K cache dump");
                println!("  K cache ({} layers x {} tokens) written to {p}.kcache.bin",
                    config.num_attention_layers(), ids.len());
            }
        }
        // TEMPURA_PPL_PROBE_ALL=1: also feed the tokens ONE AT A TIME
        // (incremental decode) and dump every position's logits to
        // <p>.cpu.dec.bin. Per-position comparison against llama.cpp's
        // all-positions dump separates position-dependent error (RoPE)
        // from multi-key prefill-attention error: decode and prefill
        // share rope + KV storage but not the seq_len>1 attention path.
        if std::env::var("TEMPURA_PPL_PROBE_ALL").is_ok() {
            let mut s = InferenceSession::new(&config, TraceLevel::Off, 0);
            let mut all: Vec<f32> = Vec::with_capacity(ids.len() * config.vocab_size);
            let mut first = true;
            for &t in &ids {
                let _ = first;
                let l = cpu_model.forward(&mut s, &[t]);
                all.extend_from_slice(&l);
                first = false;
            }
            let bytes: Vec<u8> = all.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(format!("{p}.cpu.dec.bin"), bytes)
                .expect("failed to write decode logits");
            println!("  decode-per-position logits written to {p}.cpu.dec.bin");
            // GPU side too: per-position decode logits (prefill->decode
            // transition debugging; the wrapper's forward handles the KV).
            #[cfg(feature = "cutile")]
            if let Some(ref w) = wrapper {
                let mut gs = InferenceSession::new(&config, TraceLevel::Off, 0);
                let mut gall: Vec<f32> = Vec::with_capacity(ids.len() * config.vocab_size);
                for &t in &ids {
                    let l = w.forward(&mut gs, &[t]);
                    gall.extend_from_slice(&l);
                }
                let gbytes: Vec<u8> = gall.iter().flat_map(|v| v.to_le_bytes()).collect();
                std::fs::write(format!("{p}.gpu.dec.bin"), gbytes)
                    .expect("failed to write gpu decode logits");
                println!("  gpu decode-per-position logits written to {p}.gpu.dec.bin");
            }
        }
        println!("  logits written to {p}.cpu.bin / {p}.gpu.bin");
        return;
    }

    // --- Perplexity on both paths ---
    // TEMPURA_PPL_NO_CPU=1 skips the CPU side (its number is stable across
    // runs; GPU iteration does not need to re-pay the ~45 min CPU pass).
    let cpu_res = if std::env::var("TEMPURA_PPL_NO_CPU").is_ok() {
        println!("\n(tempura CPU side skipped: TEMPURA_PPL_NO_CPU=1)");
        None
    } else {
        println!("\n--- tempura CPU ---");
        Some(
            perplexity(&cpu_model, &config, &corpus_tokens, &opts)
                .expect("corpus too short for one chunk"),
        )
    };
    if let Some(ref r) = cpu_res {
        report_line("tempura CPU", r);
    }

    #[cfg(feature = "cutile")]
    let gpu_res_opt = if let Some(ref wrapper) = wrapper {
        // TEMPURA_PPL_POOLED=1: score through the SERVING path (shared KV
        // pool + forward_with_kv prefill + m=1 batched decode) instead of
        // the wrapper's dedicated session cache.  The pool dtype follows
        // the serving default (f16; TEMPURA_KV_F32=1 restores f32) -- this
        // is the f16-pool quality gate (the criterion for the default,
        // gate on ppl, not logit correlation).
        let pooled = std::env::var("TEMPURA_PPL_POOLED").as_deref() == Ok("1");
        println!("\n--- tempura GPU ---");
        let gpu_res = if pooled {
            tempura_engine::eval::perplexity_pooled(wrapper, &config, &corpus_tokens, &opts)
                .expect("corpus too short for one chunk")
        } else {
            perplexity(wrapper, &config, &corpus_tokens, &opts)
                .expect("corpus too short for one chunk")
        };
        report_line("tempura GPU", &gpu_res);
        Some(gpu_res)
    } else {
        println!("\n(tempura GPU side skipped: TEMPURA_PPL_NO_GPU=1)");
        None
    };
    #[cfg(not(feature = "cutile"))]
    let gpu_res_opt: Option<PplResult> = {
        println!("\n(tempura GPU side skipped: built without the cutile feature)");
        None
    };

    // TEMPURA_PPL_DUMP_LOGPROBS: per-scored-position logprobs of the actual
    // next token (GPU side), one f64 per line -- diff against llama.cpp's
    // --save-all-logits log_prob block to localize divergence.
    if let (Ok(path), Some(gpu_res)) = (std::env::var("TEMPURA_PPL_DUMP_LOGPROBS"), gpu_res_opt.as_ref()) {
        std::fs::write(
            &path,
            gpu_res
                .logprobs
                .iter()
                .map(|v| format!("{v:.6}"))
                .collect::<Vec<_>>()
                .join("\n"),
        )
        .expect("failed to write logprob dump");
        println!("  GPU logprob dump written to {path} ({} positions)", gpu_res.logprobs.len());
    }

    // --- llama.cpp reference ---
    let llama_ppl = if std::env::var("TEMPURA_NO_LLAMA").is_err() {
        let bin = std::env::var("LLAMA_PPL").unwrap_or_else(|_| {
            let home = std::env::var("HOME").unwrap_or_default();
            format!("{home}/Code/github.com/llama.cpp/build/bin/llama-perplexity")
        });
        if Path::new(&bin).exists() {
            println!("\n--- llama.cpp (CPU) ---");
            print!("  running llama-perplexity...");
            use std::io::Write;
            std::io::stdout().flush().ok();
            match llama_perplexity(&bin, &model_path, &corpus_path, n_ctx, max_chunks) {
                Some(p) => {
                    println!(" ppl {p:.4}");
                    Some(p)
                }
                None => {
                    println!(" (failed to parse output)");
                    None
                }
            }
        } else {
            println!("\n  (llama-perplexity not found at {bin}; set LLAMA_PPL to enable)");
            None
        }
    } else {
        None
    };

    // --- Comparison ---
    // When the CPU side was skipped, the reference ppl comes from
    // TEMPURA_PPL_CPU_REF (the recorded stable CPU number for this
    // model+corpus); without it the ratio gate is skipped.
    let cpu_ref_ppl: Option<f64> = cpu_res
        .as_ref()
        .map(|r| r.ppl)
        .or_else(|| std::env::var("TEMPURA_PPL_CPU_REF").ok().and_then(|v| v.parse().ok()));
    println!("\n--- Comparison ---");
    let gpu_cpu_ratio = match (&gpu_res_opt, cpu_ref_ppl) {
        (Some(g), Some(cp)) => Some(g.ppl / cp),
        _ => None,
    };
    if let Some(r) = gpu_cpu_ratio {
        println!(
            "  tempura GPU / tempura CPU: {:.4}x  (1.00x = identical logits quality)",
            r
        );
    }
    if let Some(lp) = llama_ppl {
        if let Some(cp) = cpu_ref_ppl {
            println!("  tempura CPU / llama.cpp:    {:.4}x", cp / lp);
        }
        if let Some(ref g) = gpu_res_opt {
            println!("  tempura GPU / llama.cpp:    {:.4}x", g.ppl / lp);
        }
    }

    let passed = cpu_res.as_ref().map_or(true, |c| c.nan_steps == 0)
        && gpu_res_opt.as_ref().map_or(true, |g| {
            g.nan_steps == 0
                && cpu_ref_ppl.map_or(true, |cp| {
                    g.ppl / cp <= max_ratio && g.ppl / cp >= 1.0 / max_ratio
                })
        });
    println!(
        "\n--- Verdict ---\n  {} (GPU/CPU ratio {} vs gate {:.2}, NaN steps: gpu {} cpu {})",
        if passed { "PASS" } else { "FAIL" },
        gpu_cpu_ratio.map(|v| format!("{v:.4}")).unwrap_or_else(|| "skipped".into()),
        max_ratio,
        gpu_res_opt.as_ref().map(|g| g.nan_steps).unwrap_or(0),
        cpu_res.as_ref().map(|c| c.nan_steps).unwrap_or(0),
    );

    let json = format!(
        "{{\n  \"model\": {:?},\n  \"corpus\": {:?},\n  \"n_ctx\": {n_ctx},\n  \"max_chunks\": {},\n  \"cpu\": {},\n  \"gpu\": {},\n  \"llama_cpp_ppl\": {},\n  \"gpu_cpu_ratio\": {},\n  \"gpu_nan_steps\": {},\n  \"passed\": {passed}\n}}\n",
        model_path.display().to_string(),
        corpus_path.display().to_string(),
        max_chunks.map(|n| n.to_string()).unwrap_or_else(|| "null".into()),
        cpu_res.as_ref().map(|c| format!("{{\"ppl\": {:.6}, \"nll\": {:.6}, \"count\": {}}}", c.ppl, c.nll, c.count)).unwrap_or_else(|| cpu_ref_ppl.map(|v| format!("{{\"ppl\": {v:.6}, \"source\": \"TEMPURA_PPL_CPU_REF\"}}")).unwrap_or_else(|| "null".into())),
        gpu_res_opt.as_ref().map(|g| format!("{{\"ppl\": {:.6}, \"nll\": {:.6}, \"count\": {}}}", g.ppl, g.nll, g.count)).unwrap_or_else(|| "null".into()),
        llama_ppl.map(|v| format!("{v:.6}")).unwrap_or_else(|| "null".into()),
        gpu_cpu_ratio.map(|v| format!("{v:.6}")).unwrap_or_else(|| "null".into()),
        gpu_res_opt.as_ref().map(|g| g.nan_steps).unwrap_or(0),
    );
    std::fs::write("bench-perplexity.json", json)
        .expect("failed to write bench-perplexity.json");
    println!("  Report written to bench-perplexity.json");

    if !passed {
        std::process::exit(1);
    }
}
