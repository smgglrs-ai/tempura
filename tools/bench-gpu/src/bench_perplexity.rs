// bench-perplexity -- corpus-level perplexity, engine x device ARMS.
//
// Quality benchmark (a) from the 2026-10-30 plan: perplexity is the most
// implementation-robust quality metric -- no argmax, no sampling, just
// "are our logits as good as theirs?" averaged over the whole corpus.
//
// The scoring algorithm (engine/src/eval.rs) replicates llama.cpp's
// tools/perplexity default exactly: non-overlapping n_ctx chunks, BOS at
// every chunk start, positions [n_ctx/2, n_ctx-2] scored, f64 log-softmax
// NLL. llama.cpp batch-evaluates each chunk; we prefill the first half and
// decode the second (causal attention makes per-position logits identical,
// the difference is only which kernel path computes them).
//
// ARMS (2026-12-07 benchsplit redesign): --engine tempura|llama x
// --device cpu|cuda|npu.  Each arm invocation runs ONLY its arm and writes
// a STRUCTURED RESULT RECORD (PplRecord JSON, see src/ppl_record.rs) -- no
// verdict printing from a single arm.  The gate runner scripts/ppl-gate.sh
// launches the arms (CPU arms and one GPU arm in parallel) and
// ppl-gate-join computes the ratios, FAILING CLOSED on a missing arm (the
// 2026-12-01 GLU vacuous-PASS lesson).
//
// The npu arm (#26): engine tempura only -- a zeolite-compiled
// static-window stateless genai blob driven through zeolite's translated
// exec path on the Lunar Lake NPU (engine/src/npu.rs; the feature
// npu-intel).  TEMPURA_NPU_BLOB names the .blob; the positional model arg
// stays the GGUF (the tokenizer + the model identity every arm shares).
// The record's artifact_* fields name the executed blob (fail-closed at
// the join: an npu record without them is refused).  Builds on CPU-only
// NPU hosts with --no-default-features --features npu-intel.
//
// Run (laptop -> fishtank):
//   scripts/gpu-remote.sh bench perplexity Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf
// Arm mode (the gate runner does this):
//   cargo run -p tempura-bench-gpu --release --bin bench-perplexity -- \
//     --engine tempura --device cuda --out cuda.json /path/model.gguf /path/wiki.test.raw
// Gate:
//   scripts/ppl-gate.sh <model.gguf> [corpus]
//
// DEPRECATED: the legacy monolithic invocation (no --engine/--device) runs
// every side in one process and prints its own verdict.  It keeps working
// during migration; env knobs TEMPURA_PPL_NO_CPU / TEMPURA_PPL_NO_GPU /
// TEMPURA_NO_LLAMA / TEMPURA_PPL_CPU_REF only apply there.
//
// Env knobs (arm + legacy):
//   TEMPURA_PPL_CTX        chunk/context size (default 512, llama.cpp -c)
//   TEMPURA_PPL_CHUNKS     max chunks, -1 = whole corpus (default 32)
//   TEMPURA_PPL_OFFSET     chunk offset (join-key member, NOT bisect env)
//   TEMPURA_PPL_POOLED     tempura/cuda arm: score through the serving pool
//   LLAMA_PPL              llama-perplexity binary (default: llama.cpp build)
// Legacy only:
//   TEMPURA_PPL_MAX_RATIO  GPU-vs-CPU pass gate on ppl ratio (default 1.10)
//   TEMPURA_NO_LLAMA=1     skip the llama.cpp reference run
//   TEMPURA_PPL_NO_CPU=1 / TEMPURA_PPL_NO_GPU=1   skip one side
// Debug (legacy only): TEMPURA_PPL_PROBE / _PROBE_ALL / _DUMP_TOKENS /
//   _DUMP_LOGPROBS / _DUMP_KV

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;
use tempura_bench_gpu::ppl_record::{PplRecord, SCHEMA_VERSION};
use tempura_engine::eval::{perplexity, PplOptions, PplResult};
use tempura_engine::gguf_loader::GgufLoader;
#[cfg(feature = "cutile")]
use tempura_engine::model::CutileInferenceWrapper;
use tempura_engine::model::TransformerModel;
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
        let cache = std::env::var("XDG_CACHE_HOME")
            .unwrap_or_else(|_| format!("{}/.cache", std::env::var("HOME").unwrap_or_default()));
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
        let alt =
            Path::new(&home).join("Code/github.com/llama.cpp/tests/wikitext-2-raw/wiki.test.raw");
        if alt.exists() {
            alt
        } else {
            default
        }
    }
}

// ---------------------------------------------------------------------------
// record plumbing (arm mode)
// ---------------------------------------------------------------------------

/// Streaming SHA-256 of a file (models are multi-GB; never load into RAM).
fn sha256_file(path: &Path) -> std::io::Result<String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 22];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

/// Stable fingerprint of a safetensors model DIRECTORY: sha256 over the
/// sorted (relative name, sha256(content)) pairs of every config and
/// shard file -- the W4A16 arm's model identity for the ppl-gate join.
fn sha256_model_dir(dir: &Path) -> std::io::Result<String> {
    use sha2::{Digest, Sha256};
    let mut names: Vec<std::path::PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            let ext = p.extension().and_then(|e| e.to_str());
            ext == Some("safetensors") || p.file_name().and_then(|n| n.to_str()) == Some("config.json")
        })
        .collect();
    names.sort();
    let mut hasher = Sha256::new();
    for p in &names {
        hasher.update(p.file_name().unwrap().to_string_lossy().as_bytes());
        hasher.update(b"\0");
        hasher.update(sha256_file(p)?.as_bytes());
        hasher.update(b"\n");
    }
    Ok(format!("{:x}", hasher.finalize()))
}

fn git_sha() -> String {
    std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".to_string())
}

fn timestamp_utc() -> String {
    std::process::Command::new("date")
        .arg("-u")
        .arg("+%FT%TZ")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".to_string())
}

/// Every TEMPURA_* env var that was set, EXCEPT the eval-shape knobs that
/// are join-key members (ctx/chunks/offset) -- those change WHAT is
/// measured, not which code path computes it -- and TEMPURA_NPU_BLOB,
/// which names the executed ARTIFACT (recorded in the record's artifact
/// fields, not a code-path bisect).
fn collect_bisect_env() -> BTreeMap<String, String> {
    let mut m = BTreeMap::new();
    for (k, v) in std::env::vars() {
        if k.starts_with("TEMPURA_")
            && !matches!(
                k.as_str(),
                "TEMPURA_PPL_CTX"
                    | "TEMPURA_PPL_CHUNKS"
                    | "TEMPURA_PPL_OFFSET"
                    | "TEMPURA_NPU_BLOB"
            )
        {
            m.insert(k, v);
        }
    }
    m
}

// ---------------------------------------------------------------------------
// llama.cpp arm
// ---------------------------------------------------------------------------

pub struct LlamaPplOutcome {
    pub ppl: f64,
    pub nll: Option<f64>,
    pub chunks: Option<usize>,
    pub elapsed_s: f64,
}

fn llama_bin() -> String {
    std::env::var("LLAMA_PPL").unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap_or_default();
        format!("{home}/Code/github.com/llama.cpp/build/bin/llama-perplexity")
    })
}

/// Run llama-perplexity on the same model + corpus and parse the final PPL.
/// device=cpu -> -ngl 0 (quality reference), device=cuda -> -ngl 99.
fn llama_perplexity_arm(
    bin: &str,
    model: &Path,
    corpus: &Path,
    n_ctx: usize,
    max_chunks: Option<usize>,
    cuda: bool,
) -> Option<LlamaPplOutcome> {
    let t0 = Instant::now();
    let mut cmd = std::process::Command::new(bin);
    cmd.arg("-m")
        .arg(model)
        .arg("-f")
        .arg(corpus)
        .arg("-c")
        .arg(n_ctx.to_string())
        .arg("-ngl")
        .arg(if cuda { "99" } else { "0" })
        .arg("--no-warmup");
    if let Some(n) = max_chunks {
        cmd.arg("--chunks").arg(n.to_string());
    }
    let out = cmd.output().ok()?;
    let elapsed_s = t0.elapsed().as_secs_f64();
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    if !out.status.success() {
        eprintln!("  llama-perplexity exited with {:?}:", out.status.code());
        for line in text
            .lines()
            .filter(|l| l.contains("error") || l.contains("ERR"))
            .take(5)
        {
            eprintln!("    {line}");
        }
        return None;
    }
    // Modern: "Final estimate: PPL = 12.3456"; older: "perplexity: 12.3456 [114/114]"
    let mut ppl = None;
    let mut nll = None;
    let mut chunks = None;
    for line in text.lines().rev() {
        if ppl.is_none() {
            if let Some(rest) = line.split("PPL =").nth(1) {
                if let Ok(v) = rest
                    .trim()
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .parse::<f64>()
                {
                    ppl = Some(v);
                }
            }
            if ppl.is_none() {
                if let Some(rest) = line.split("perplexity:").nth(1) {
                    if let Ok(v) = rest
                        .trim()
                        .split_whitespace()
                        .next()
                        .unwrap_or("")
                        .parse::<f64>()
                    {
                        ppl = Some(v);
                    }
                }
            }
        }
        if nll.is_none() {
            if let Some(rest) = line
                .split("NLL:")
                .nth(1)
                .or_else(|| line.split("NLL =").nth(1))
            {
                if let Ok(v) = rest
                    .trim()
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .parse::<f64>()
                {
                    nll = Some(v);
                }
            }
        }
        if chunks.is_none() {
            // progress lines look like "... [32/32] ..." -- the LAST one is
            // the chunk count actually run
            if let Some(rest) = line.rsplit('[').next() {
                if let Some(num) = rest.split('/').next() {
                    if let Ok(v) = num.trim().parse::<usize>() {
                        chunks = Some(v);
                    }
                }
            }
        }
        if ppl.is_some() && nll.is_some() && chunks.is_some() {
            break;
        }
    }
    ppl.map(|p| LlamaPplOutcome {
        ppl: p,
        nll,
        chunks,
        elapsed_s,
    })
}

/// llama.cpp checkout sha (engine build identity for engine=llama records).
fn llama_engine_version(bin: &str) -> Option<String> {
    let dir = Path::new(bin).parent()?;
    std::process::Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
}

// ---------------------------------------------------------------------------
// shared model/corpus load (arm mode reuses the legacy helpers above)
// ---------------------------------------------------------------------------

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

fn die(msg: &str) -> ! {
    eprintln!("bench-perplexity: {msg}");
    std::process::exit(2);
}

// ---------------------------------------------------------------------------
// ARM MODE
// ---------------------------------------------------------------------------

fn run_arm(engine: &str, device: &str, positional: &[String], out_path: Option<String>) {
    if !matches!(engine, "tempura" | "llama") {
        die(&format!("unknown engine '{engine}' (tempura | llama)"));
    }
    // the npu arm is tempura-only: there is no llama.cpp NPU device
    if device == "npu" && engine != "tempura" {
        die("device 'npu' exists only on the tempura engine (no llama.cpp NPU arm)");
    }
    match device {
        "cpu" | "cuda" | "npu" => {}
        d => die(&format!("unknown device '{d}' (cpu | cuda | npu)")),
    }
    for e in [
        "TEMPURA_PPL_PROBE",
        "TEMPURA_PPL_PROBE_ALL",
        "TEMPURA_PPL_DUMP_TOKENS",
        "TEMPURA_PPL_DUMP_LOGPROBS",
        "TEMPURA_PPL_DUMP_KV",
    ] {
        if std::env::var(e).is_ok() {
            die(&format!("{e} is a legacy-mode debug knob; run it via the monolithic (no --engine) invocation"));
        }
    }
    // legacy side-skip knobs make no sense for a single arm
    for e in [
        "TEMPURA_PPL_NO_CPU",
        "TEMPURA_PPL_NO_GPU",
        "TEMPURA_NO_LLAMA",
    ] {
        if std::env::var(e).is_ok() {
            die(&format!(
                "{e} is a legacy-mode knob and has no effect on a single arm; unset it"
            ));
        }
    }

    let model_path = resolve_model_path(positional.first().cloned());
    let corpus_path = resolve_corpus_path(positional.get(1).cloned());
    let n_ctx = env_i64("TEMPURA_PPL_CTX", DEFAULT_CTX as i64).max(64) as usize;
    let max_chunks_raw = env_i64("TEMPURA_PPL_CHUNKS", DEFAULT_MAX_CHUNKS);
    let max_chunks = if max_chunks_raw < 0 {
        None
    } else {
        Some(max_chunks_raw as usize)
    };
    let chunk_offset = env_i64("TEMPURA_PPL_OFFSET", 0).max(0) as usize;

    println!("=== bench-perplexity arm: {engine}/{device} ===");
    println!("  Model:  {}", model_path.display());
    println!("  Corpus: {}", corpus_path.display());
    println!(
        "  n_ctx: {n_ctx}, max chunks: {}, offset: {chunk_offset}",
        match max_chunks {
            Some(n) => n.to_string(),
            None => "all".to_string(),
        }
    );

    println!("  Hashing model (sha256)...");
    let t0 = Instant::now();
    let model_sha256 = if model_path.is_dir() {
        sha256_model_dir(&model_path)
    } else {
        sha256_file(&model_path)
    }
    .unwrap_or_else(|e| {
        die(&format!(
            "failed to hash model {}: {e}",
            model_path.display()
        ))
    });
    let corpus_sha256 = sha256_file(&corpus_path).unwrap_or_else(|e| {
        die(&format!(
            "failed to hash corpus {}: {e}",
            corpus_path.display()
        ))
    });
    println!("  sha256 in {:.1}s", t0.elapsed().as_secs_f64());

    let (ppl, nll, count, chunks, nan_steps, elapsed_s, engine_version, artifact): (
        f64,
        f64,
        usize,
        usize,
        usize,
        f64,
        Option<String>,
        Option<(String, String)>,
    ) = if engine
        == "llama"
    {
        let bin = llama_bin();
        if !Path::new(&bin).exists() {
            die(&format!(
                "llama-perplexity not found at {bin}; set LLAMA_PPL"
            ));
        }
        println!("\n--- llama.cpp ({device}) ---");
        match llama_perplexity_arm(
            &bin,
            &model_path,
            &corpus_path,
            n_ctx,
            max_chunks,
            device == "cuda",
        ) {
            Some(o) => {
                println!("  llama.cpp ppl {:.4} in {:.1}s", o.ppl, o.elapsed_s);
                (
                    o.ppl,
                    o.nll.unwrap_or(o.ppl.ln()),
                    0, // per-token count not printed by llama-perplexity
                    o.chunks.unwrap_or(max_chunks.unwrap_or(0)),
                    0,
                    o.elapsed_s,
                    llama_engine_version(&bin),
                    None,
                )
            }
            None => {
                die("llama-perplexity run failed (arm FAILURE -- the gate fails closed on this)")
            }
        }
    } else {
        // tempura arm: load, tokenize, score
        let is_dir_model = model_path.is_dir();
        println!(
            "\nLoading {}...",
            if is_dir_model {
                "safetensors dir"
            } else {
                "GGUF"
            }
        );
        let t1 = Instant::now();
        let (mut config, tokenizer, bos) = if is_dir_model {
            // W4A16 / BF16 safetensors directory (#57): config.json +
            // tokenizer.json + dequantized weights.
            let cfg = tempura_engine::config::ModelConfig::from_hf_config(
                &model_path.join("config.json"),
            )
            .unwrap_or_else(|e| die(&format!("failed to read config.json: {e}")));
            let tok = Tokenizer::from_file(&model_path.join("tokenizer.json"))
                .unwrap_or_else(|e| die(&format!("failed to load tokenizer.json: {e}")));
            // add_bos semantics from the tokenizer config (the GGUF arm
            // reads tokenizer.ggml.add_bos_token; llama.cpp's converter
            // sources it from the same place).
            let tc: serde_json::Value = std::fs::read_to_string(
                model_path.join("tokenizer_config.json"),
            )
            .map(|s| serde_json::from_str(&s).unwrap_or(serde_json::Value::Null))
            .unwrap_or(serde_json::Value::Null);
            let add_bos = tc
                .get("add_bos_token")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let bos = if add_bos {
                let bos_id = tc
                    .get("bos_token_id")
                    .and_then(|v| v.as_u64())
                    .or_else(|| {
                        std::fs::read_to_string(model_path.join("generation_config.json"))
                            .ok()
                            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
                            .and_then(|g| g.get("bos_token_id").and_then(|v| v.as_u64()))
                    });
                Some(bos_id.unwrap_or_else(|| {
                    die("add_bos_token=true but no bos_token_id (fail closed)")
                }) as u32)
            } else {
                None
            };
            (cfg, tok, bos)
        } else {
            let loader = GgufLoader::from_file_quantized(&model_path)
                .unwrap_or_else(|e| die(&format!("failed to open GGUF: {e}")));
            let config = loader.config.clone();
            let metadata = loader.metadata.clone();
            let tokenizer = Tokenizer::from_gguf_metadata(&metadata).unwrap_or_else(|_| {
                die("tokenizer extraction failed (perplexity needs the real tokenizer)")
            });
            let add_bos = metadata
                .get("tokenizer.ggml.add_bos_token")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let bos = if add_bos {
                tokenizer.bos_token_id()
            } else {
                None
            };
            (config, tokenizer, bos)
        };
        // eval sessions only ever hold n_ctx tokens (non-overlapping chunks);
        // a 1M native context (qwen4) would allocate ~23 GB of CPU KV per
        // session. Clamp -- llama.cpp's -c does the same.
        config.max_seq_len = config.max_seq_len.min(n_ctx);
        println!("  Parsed in {:.2}s", t1.elapsed().as_secs_f64());

        let corpus_text = std::fs::read_to_string(&corpus_path)
            .unwrap_or_else(|e| die(&format!("failed to read corpus: {e}")));
        let t2 = Instant::now();
        let mut corpus_tokens = tokenizer
            .encode(&corpus_text)
            .unwrap_or_else(|_| die("corpus tokenization failed"));
        // The dir arm's Tokenizer::from_file never prepends BOS (the GGUF
        // arm's from_gguf_metadata sets add_bos and encode() prepends);
        // match the GGUF arm's token stream exactly.
        if is_dir_model {
            if let Some(b) = bos {
                corpus_tokens.insert(0, b);
            }
        }
        println!(
            "  Corpus: {} chars -> {} tokens in {:.1}s",
            corpus_text.len(),
            corpus_tokens.len(),
            t2.elapsed().as_secs_f64(),
        );

        // Weights: GGUF -> the typed loader; a W4A16 dir -> the dequantized
        // loader (#57); a plain BF16 dir -> the bf16 loader.
        let load_qw = |cfg: &tempura_engine::config::ModelConfig| {
            if is_dir_model {
                if let Some(w) = &cfg.w4a16 {
                    tempura_engine::weights::QuantizedWeights::from_safetensors_w4a16_dir(
                        &model_path,
                        w,
                    )
                    .unwrap_or_else(|e| die(&format!("failed to load W4A16 dir: {e}")))
                } else {
                    tempura_engine::weights::QuantizedWeights::from_safetensors_bf16_dir(
                        &model_path,
                    )
                    .unwrap_or_else(|e| die(&format!("failed to load safetensors dir: {e}")))
                }
            } else {
                let loader = GgufLoader::from_file_quantized(&model_path)
                    .unwrap_or_else(|e| die(&format!("failed to open GGUF: {e}")));
                loader.to_quantized_weights()
            }
        };

        let opts = PplOptions {
            n_ctx,
            max_chunks,
            chunk_offset,
            bos,
            progress: true,
            collect_logprobs: false,
        };

        match device {
            "cpu" => {
                println!("\n--- tempura CPU ---");
                let qw = load_qw(&config);
                let mut cpu_model =
                    TransformerModel::new(config.clone(), KernelPipeline::cpu_native());
                cpu_model.quantized_weights = Some(qw);
                let r = perplexity(&cpu_model, &config, &corpus_tokens, &opts)
                    .unwrap_or_else(|| die("corpus too short for one chunk"));
                report_line("tempura CPU", &r);
                (
                    r.ppl,
                    r.nll,
                    r.count,
                    r.chunks,
                    r.nan_steps,
                    r.elapsed_s,
                    None,
                    None,
                )
            }
            #[cfg(feature = "cutile")]
            "cuda" => {
                println!("\n--- tempura CUDA ---");
                let qw = load_qw(&config);
                let mut w = CutileInferenceWrapper::new(config.clone());
                w.load_quantized(qw);
                // TEMPURA_PPL_POOLED=1: score through the SERVING path
                // (shared KV pool + forward_with_kv prefill + m=1 batched
                // decode).  Recorded in bisect_env -- a PASS computed with
                // it set is visible as such.
                let pooled = std::env::var("TEMPURA_PPL_POOLED").as_deref() == Ok("1");
                let r = if pooled {
                    tempura_engine::eval::perplexity_pooled(&w, &config, &corpus_tokens, &opts)
                        .unwrap_or_else(|| die("corpus too short for one chunk"))
                } else {
                    perplexity(&w, &config, &corpus_tokens, &opts)
                        .unwrap_or_else(|| die("corpus too short for one chunk"))
                };
                report_line("tempura CUDA", &r);
                (
                    r.ppl,
                    r.nll,
                    r.count,
                    r.chunks,
                    r.nan_steps,
                    r.elapsed_s,
                    None,
                    None,
                )
            }
            #[cfg(not(feature = "cutile"))]
            "cuda" => {
                die("device cuda requires the cutile feature (build bench-gpu with defaults)")
            }
            #[cfg(feature = "npu-intel")]
            "npu" => {
                println!("\n--- tempura NPU (zeolite) ---");
                let blob_path = std::env::var("TEMPURA_NPU_BLOB").unwrap_or_else(|_| {
                    die("device npu requires TEMPURA_NPU_BLOB=<zeolite-compiled .blob>")
                });
                let model = tempura_engine::npu::ZeoliteBlobModel::load(&blob_path, config.clone())
                    .unwrap_or_else(|e| die(&format!("npu arm failed to load: {e}")));
                let r = perplexity(&model, &config, &corpus_tokens, &opts)
                    .unwrap_or_else(|| die("corpus too short for one chunk"));
                report_line("tempura NPU", &r);
                println!(
                    "  blob: {} (sha256 {}), {} exec steps",
                    model.blob_path(),
                    model.blob_sha256(),
                    model.steps(),
                );
                (
                    r.ppl,
                    r.nll,
                    r.count,
                    r.chunks,
                    r.nan_steps,
                    r.elapsed_s,
                    None,
                    Some((
                        model.blob_path().to_string(),
                        model.blob_sha256().to_string(),
                    )),
                )
            }
            #[cfg(not(feature = "npu-intel"))]
            "npu" => die("device npu requires the npu-intel feature \
                 (cargo build --manifest-path tools/bench-gpu/Cargo.toml --release \
                 --bin bench-perplexity --no-default-features --features npu-intel)"),
            _ => unreachable!(),
        }
    };

    let record = PplRecord {
        schema: SCHEMA_VERSION,
        git_sha: git_sha(),
        model_path: model_path.display().to_string(),
        model_sha256,
        engine: engine.to_string(),
        device: device.to_string(),
        corpus_path: corpus_path.display().to_string(),
        corpus_sha256,
        n_ctx,
        max_chunks,
        chunk_offset,
        nll,
        ppl,
        count,
        chunks,
        nan_steps,
        elapsed_s,
        bisect_env: collect_bisect_env(),
        engine_version,
        timestamp: timestamp_utc(),
        artifact_path: artifact.as_ref().map(|(p, _)| p.clone()),
        artifact_sha256: artifact.as_ref().map(|(_, s)| s.clone()),
    };
    let path = out_path.unwrap_or_else(|| format!("ppl-record-{engine}-{device}.json"));
    let json = serde_json::to_string_pretty(&record).expect("serialize record");
    std::fs::write(&path, &json).unwrap_or_else(|e| die(&format!("failed to write {path}: {e}")));
    println!("\nRecord written to {path}");
    println!(
        "  {engine}/{device}: ppl {:.4}  nll {:.4}  chunks {chunks}  nan_steps {nan_steps}  bisect-env {}",
        record.ppl,
        record.nll,
        if record.bisected() { "SET" } else { "clean" },
    );
    // single arms print FACTS, never a verdict -- scripts/ppl-gate.sh +
    // ppl-gate-join own the comparison
}

// ---------------------------------------------------------------------------
// LEGACY MONOLITHIC MODE (deprecated, kept during migration)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_lines)]
fn run_legacy(positional: &[String]) {
    println!("=== tempura perplexity comparison (GPU vs CPU vs llama.cpp) ===");
    println!("  (DEPRECATED monolithic mode -- migrate to --engine/--device arms + scripts/ppl-gate.sh)\n");

    let model_path = resolve_model_path(positional.first().cloned());
    let corpus_path = resolve_corpus_path(positional.get(1).cloned());
    let n_ctx = env_i64("TEMPURA_PPL_CTX", DEFAULT_CTX as i64).max(64) as usize;
    let max_chunks_raw = env_i64("TEMPURA_PPL_CHUNKS", DEFAULT_MAX_CHUNKS);
    let max_chunks = if max_chunks_raw < 0 {
        None
    } else {
        Some(max_chunks_raw as usize)
    };
    let max_ratio = env_f64("TEMPURA_PPL_MAX_RATIO", 1.10);

    println!("  Model:  {}", model_path.display());
    println!("  Corpus: {}", corpus_path.display());
    println!(
        "  n_ctx: {n_ctx}, max chunks: {}",
        match max_chunks {
            Some(n) => n.to_string(),
            None => "all".to_string(),
        }
    );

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
    let corpus_tokens = tokenizer
        .encode(&corpus)
        .expect("corpus tokenization failed");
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
        std::fs::write(
            &path,
            corpus_tokens
                .iter()
                .map(|t| t.to_string())
                .collect::<Vec<_>>()
                .join("\n"),
        )
        .expect("failed to write token dump");
        println!(
            "  Token dump written to {path} ({} tokens), exiting",
            corpus_tokens.len()
        );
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
    let mut cpu_model = TransformerModel::new(config.clone(), KernelPipeline::cpu_native());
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
        use tempura_engine::model::InferenceModel;
        use tempura_engine::session::InferenceSession;
        use tempura_engine::trace::TraceLevel;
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
            vec![
                ("cpu", &cpu_model as &dyn InferenceModel),
                ("gpu", w as &dyn InferenceModel),
            ]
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
            std::fs::write(format!("{p}.{name}.bin"), bytes).expect("failed to write probe logits");
            // TEMPURA_PPL_DUMP_KV=1 (CPU side): the raw f16 K cache for every
            // layer, position-major [token, kv_heads, head_dim] -- byte-level
            // diff against llama.cpp's llama_state_seq_get_data K blocks.
            if name == "cpu" && std::env::var("TEMPURA_PPL_DUMP_KV").is_ok() {
                let stride = config.num_kv_heads * config.head_dim;
                let mut out: Vec<u8> =
                    Vec::with_capacity(config.num_layers * ids.len() * stride * 2);
                for layer in 0..config.num_attention_layers() {
                    let k = s.cache.k_data_f16(layer, ids.len());
                    for v in k {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
                std::fs::write(format!("{p}.kcache.bin"), out)
                    .expect("failed to write K cache dump");
                println!(
                    "  K cache ({} layers x {} tokens) written to {p}.kcache.bin",
                    config.num_attention_layers(),
                    ids.len()
                );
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
                println!("  gpu per-position decode logits written to {p}.gpu.dec.bin");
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
    if let (Ok(path), Some(gpu_res)) = (
        std::env::var("TEMPURA_PPL_DUMP_LOGPROBS"),
        gpu_res_opt.as_ref(),
    ) {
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
        println!(
            "  GPU logprob dump written to {path} ({} positions)",
            gpu_res.logprobs.len()
        );
    }

    // --- llama.cpp reference ---
    let llama_ppl = if std::env::var("TEMPURA_NO_LLAMA").is_err() {
        let bin = llama_bin();
        if Path::new(&bin).exists() {
            println!("\n--- llama.cpp (CPU) ---");
            print!("  running llama-perplexity...");
            use std::io::Write;
            std::io::stdout().flush().ok();
            match llama_perplexity_arm(&bin, &model_path, &corpus_path, n_ctx, max_chunks, false) {
                Some(o) => {
                    println!(" ppl {:.4}", o.ppl);
                    Some(o.ppl)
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
    let cpu_ref_ppl: Option<f64> = cpu_res.as_ref().map(|r| r.ppl).or_else(|| {
        std::env::var("TEMPURA_PPL_CPU_REF")
            .ok()
            .and_then(|v| v.parse().ok())
    });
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
        gpu_cpu_ratio
            .map(|v| format!("{v:.4}"))
            .unwrap_or_else(|| "skipped".into()),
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
    std::fs::write("bench-perplexity.json", json).expect("failed to write bench-perplexity.json");
    println!("  Report written to bench-perplexity.json");

    if !passed {
        std::process::exit(1);
    }
}

fn main() {
    let mut engine: Option<String> = None;
    let mut device: Option<String> = None;
    let mut out: Option<String> = None;
    let mut positional: Vec<String> = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--engine" => {
                engine = Some(args.next().unwrap_or_else(|| die("--engine needs a value")))
            }
            "--device" => {
                device = Some(args.next().unwrap_or_else(|| die("--device needs a value")))
            }
            "--out" => out = Some(args.next().unwrap_or_else(|| die("--out needs a value"))),
            p if p.starts_with("--") => die(&format!("unknown flag '{p}'")),
            p => positional.push(p.to_string()),
        }
    }
    match (engine, device) {
        (Some(e), Some(d)) => run_arm(&e, &d, &positional, out),
        (None, None) => run_legacy(&positional),
        (Some(_), None) | (None, Some(_)) => die("--engine and --device must be given together"),
    }
}
