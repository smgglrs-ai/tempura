// bench-real-model -- benchmark a real GGUF model end-to-end on GPU
//
// Measured on RTX 5090 (2026-09-18) with bitnet-2b-4t-tl2.gguf:
//   GGUF parse:   ~3.0s
//   GPU upload:   ~5.0s  (f32 dequant + cuTile weight upload for 30 layers)
//   Forward pass: NOT MEASURABLE -- h=2560 is non-power-of-2; cuTile JIT
//                 requires power-of-2 tile dimensions (error: sm_120 tileiras).
//                 Use a model with power-of-2 hidden size for decode/prefill timing.
//   llama.cpp RTX 5090 reference: 209 tok/s decode, 7335 tok/s pp128
//
// Run:
//   cargo run -p tempura-bench-gpu --release --bin bench-real-model
//   cargo run -p tempura-bench-gpu --release --bin bench-real-model -- /path/to/model.gguf

use std::panic::AssertUnwindSafe;
use std::path::{Path, PathBuf};
use std::time::Instant;
use tempura_bench_gpu::bench_record::{self, BenchRecord, Fingerprint};
use tempura_engine::gguf_loader::GgufLoader;
use tempura_engine::model::{CutileInferenceWrapper, InferenceModel};
use tempura_engine::session::InferenceSession;
use tempura_engine::trace::TraceLevel;

const WARMUP_DECODE_DEFAULT: usize = 20;
const BENCH_DECODE_DEFAULT: usize = 50;
const PREFILL_LEN: usize = 128;
const PREFILL_WARMUP_DEFAULT: usize = 5;
const PREFILL_ITERS_DEFAULT: usize = 20;

/// Env-overridable so a sustained decode can be held for external
/// observation (e.g. `nvidia-smi dmon` utilization sampling):
/// TEMPURA_BENCH_WARMUP_DECODE / TEMPURA_BENCH_DECODE.
/// TEMPURA_BENCH_PREFILL_WARMUP / TEMPURA_BENCH_PREFILL_ITERS shorten the
/// (host-bound, slow) prefill section for quick decode-only iterations.
fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

fn percentile(sorted: &[f64], pct: f64) -> f64 {
    let idx = ((sorted.len() as f64 * pct / 100.0).ceil() as usize).saturating_sub(1);
    sorted[idx.min(sorted.len() - 1)]
}

/// Run a forward pass, catching any panic (e.g. cuTile JIT compile failure).
/// Returns None if the forward panicked.
fn try_forward(
    wrapper: &CutileInferenceWrapper,
    session: &mut InferenceSession,
    tokens: &[u32],
) -> Option<Vec<f32>> {
    // The probe is a REGRESSION TEST for the forward path: a panic here is a
    // bug, not an "unsupported model shape". The 2026-11-10 Gemma post-norm
    // reshape bug hid for a week behind the old catch-all "unsupported shape"
    // message + exit 0 -- a silently-skipped bench looks like a green bench.
    match std::panic::catch_unwind(AssertUnwindSafe(|| wrapper.forward(session, tokens))) {
        Ok(logits) => Some(logits),
        Err(panic) => {
            let msg = panic
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| panic.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "<non-string panic payload>".to_string());
            eprintln!("\n  FORWARD PANIC (this is a bug, NOT an unsupported model shape): {msg}");
            eprintln!("  Rerun with RUST_BACKTRACE=1 for a backtrace.");
            std::process::exit(1);
        }
    }
}

fn main() {
    // Args: [model.gguf] [--out record.json] -- the record is ADDITIVE: the
    // text output below is byte-identical either way (the standing batteries
    // grep it; backcompat is load-bearing).
    let mut model_path = "/home/fdupont/.cache/tempura/models/bitnet-2b-4t-tl2.gguf".to_string();
    let mut out_path: Option<PathBuf> = None;
    {
        let mut args = std::env::args().skip(1);
        while let Some(a) = args.next() {
            match a.as_str() {
                "--out" => {
                    out_path = Some(PathBuf::from(args.next().unwrap_or_else(|| {
                        eprintln!("--out needs a path");
                        std::process::exit(2);
                    })))
                }
                p if p.starts_with('-') => {
                    eprintln!("unknown flag {p} (usage: bench-real-model [model.gguf] [--out record.json])");
                    std::process::exit(2);
                }
                p => model_path = p.to_string(),
            }
        }
    }

    println!("????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????");
    println!("???  tempura cuTile Real-Model Benchmark                   ???");
    println!("????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????\n");
    println!("  Model: {model_path}");
    println!(
        "  Warmup decode: {} steps, Bench decode: {} steps",
        env_usize("TEMPURA_BENCH_WARMUP_DECODE", WARMUP_DECODE_DEFAULT),
        env_usize("TEMPURA_BENCH_DECODE", BENCH_DECODE_DEFAULT)
    );
    println!("  Prefill length: {PREFILL_LEN} tokens\n");

    // --- Load GGUF ---
    println!("Loading GGUF (quantized path)...");
    let t0 = Instant::now();
    let loader =
        GgufLoader::from_file_quantized(Path::new(&model_path)).expect("failed to open GGUF file");
    let config = loader.config.clone();
    println!("  Parsed in {:.2}s", t0.elapsed().as_secs_f64());
    println!(
        "  Config: {} layers, h={}, heads={}/{}, d={}, vocab={}",
        config.num_layers,
        config.hidden_size,
        config.num_attention_heads,
        config.num_kv_heads,
        config.head_dim,
        config.vocab_size,
    );

    // --- Build model and load weights ---
    // Use load_quantized so that mmap-resident Q4K/Q6K tensors are wired
    // directly into QuantizedWeights without going through the WeightLoader
    // trait (which only sees pre-dequantized f32 tensors).
    println!("\nUploading weights to GPU...");
    let t1 = Instant::now();
    let qw = loader.to_quantized_weights();
    let mut wrapper = CutileInferenceWrapper::new(config.clone());
    wrapper.load_quantized(qw);
    let load_elapsed = t1.elapsed().as_secs_f64();
    let parse_elapsed = t0.elapsed().as_secs_f64() - load_elapsed;
    println!("  Loaded in {:.2}s", load_elapsed);

    // Probe: single forward to check if cuTile JIT succeeds for this model shape.
    println!("\nProbing forward pass compatibility...");
    let probe_tokens = vec![1u32];
    let mut probe_session = InferenceSession::new(&config, TraceLevel::Off, 0);
    let probe_result = try_forward(&wrapper, &mut probe_session, &probe_tokens);
    // Deterministic logits fingerprint: the same token through the same
    // kernels must reproduce bitwise (engine is deterministic by design), so
    // this checksum cross-checks kernel swaps (e.g. TEMPURA_NO_DUAL_BLOCK A/B).
    // NaN-tolerant: bit-level sum + total_cmp argmax + explicit NaN count, so
    // broken kernels are DIAGNOSED (how many NaNs) instead of panicking.
    let mut probe_fp_rec: Option<Fingerprint> = None;
    if let Some(logits) = &probe_result {
        let nan_count = logits.iter().filter(|v| v.is_nan()).count();
        let bits_sum: u64 = logits.iter().map(|v| v.to_bits() as u64).sum();
        let argmax = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0);
        println!(
            "  Logits fingerprint: bits_sum={bits_sum} argmax={argmax} n={} nan={nan_count}",
            logits.len()
        );
        probe_fp_rec = Some(Fingerprint {
            bits_sum,
            argmax,
            n: logits.len(),
            nan: nan_count,
        });
    }
    if probe_result.is_none() {
        println!("  WARNING: forward pass failed (clean kernel/JIT error -- panics");
        println!("  exit non-zero above; this path is a returned Err, e.g. cuTile JIT");
        println!("  shape limits for h={}.", config.hidden_size);
        println!("  Timing data unavailable for this model shape.");
        println!("\n--- Weight Load Timing ---");
        println!("  Parse time:  {parse_elapsed:.2}s");
        println!("  GPU upload:  {load_elapsed:.2}s");
        println!("  Total:       {:.2}s", parse_elapsed + load_elapsed);
        println!("\n  llama.cpp RTX 5090 reference: 209 tok/s decode, 7335 tok/s pp128");
        println!("\nDone (forward pass unsupported for this model shape).");
        return;
    }
    println!("  OK -- forward pass works.");

    // --- Prefill benchmark ---
    println!("\n--- Prefill ({PREFILL_LEN} tokens) ---");
    let prompt: Vec<u32> = (0..PREFILL_LEN as u32)
        .map(|i| 1 + (i % (config.vocab_size as u32 - 1)))
        .collect();

    // Warmup prefill (lets JIT settle for all kernel variants)
    let prefill_warmup = env_usize("TEMPURA_BENCH_PREFILL_WARMUP", PREFILL_WARMUP_DEFAULT);
    for _ in 0..prefill_warmup {
        let mut session = InferenceSession::new(&config, TraceLevel::Off, 0);
        try_forward(&wrapper, &mut session, &prompt);
    }

    let prefill_iters = env_usize("TEMPURA_BENCH_PREFILL_ITERS", PREFILL_ITERS_DEFAULT);
    let mut prefill_times = Vec::with_capacity(prefill_iters);
    for _ in 0..prefill_iters {
        let mut session = InferenceSession::new(&config, TraceLevel::Off, 0);
        let start = Instant::now();
        try_forward(&wrapper, &mut session, &prompt);
        prefill_times.push(start.elapsed().as_secs_f64() * 1e6); // ??s
    }

    prefill_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50_prefill = percentile(&prefill_times, 50.0);
    let p95_prefill = percentile(&prefill_times, 95.0);
    let avg_prefill = prefill_times.iter().sum::<f64>() / prefill_times.len() as f64;
    let pp_tok_s = PREFILL_LEN as f64 / (avg_prefill / 1e6);

    println!("  TTFT P50:        {:.2} ms", p50_prefill / 1000.0);
    println!("  TTFT P95:        {:.2} ms", p95_prefill / 1000.0);
    println!("  Prefill tok/s:   {pp_tok_s:.0}");
    println!("  llama.cpp ref:   7335 tok/s pp128 (RTX 5090)");

    // --- Prefill output verification ---
    // Two fresh-session runs must produce bitwise-identical logits (the GPU
    // prefill path -- MXFP4 tensor-core GEMMs + chunked q6k batch GEMV --
    // is deterministic by construction; this catches history-dependent
    // buffers, stale pool state, or racing streams). NaN-tolerant fingerprint
    // mirrors the decode one so broken kernels are diagnosed, not hidden.
    let logits_fp = |logits: &Vec<f32>| -> (u64, usize, usize) {
        let nan_count = logits.iter().filter(|v| v.is_nan()).count();
        let bits_sum: u64 = logits.iter().map(|v| v.to_bits() as u64).sum();
        let argmax = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0);
        (bits_sum, argmax, nan_count)
    };
    let mut v1 = InferenceSession::new(&config, TraceLevel::Off, 0);
    let l1 = try_forward(&wrapper, &mut v1, &prompt).expect("prefill verify run 1 failed");
    let mut v2 = InferenceSession::new(&config, TraceLevel::Off, 0);
    let l2 = try_forward(&wrapper, &mut v2, &prompt).expect("prefill verify run 2 failed");
    let (bs1, am1, nan1) = logits_fp(&l1);
    let (bs2, _am2, nan2) = logits_fp(&l2);
    let det = if bs1 == bs2 && nan1 == 0 && nan2 == 0 {
        "OK"
    } else {
        "MISMATCH"
    };
    let prefill_fp_rec = Fingerprint {
        bits_sum: bs1,
        argmax: am1,
        n: l1.len(),
        nan: nan1 + nan2,
    };
    let prefill_det_ok = det == "OK";
    println!(
        "  Prefill logits fp: bits_sum={bs1} argmax={am1} n={} nan={nan1}/{nan2} det={det}",
        l1.len()
    );
    // TEMPURA_BENCH_PREFILL_AB=1: also run the host-dequant fallback
    // (TEMPURA_NO_GPU_PREFILL=1) and report the numerics delta of the fast
    // path vs the exact-dequant f32 reference GEMMs.
    if std::env::var("TEMPURA_BENCH_PREFILL_AB").as_deref() == Ok("1") {
        std::env::set_var("TEMPURA_NO_GPU_PREFILL", "1");
        let mut v3 = InferenceSession::new(&config, TraceLevel::Off, 0);
        let l3 = try_forward(&wrapper, &mut v3, &prompt).expect("prefill A/B fallback run failed");
        std::env::remove_var("TEMPURA_NO_GPU_PREFILL");
        let max_abs = l1
            .iter()
            .zip(&l3)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_ref = l3.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        println!(
            "  Prefill A/B (fast vs host-dequant): max_abs_diff={max_abs:.4} \
             (ref max |logit|={max_ref:.4}, rel={:.4})",
            max_abs / max_ref.max(1e-9)
        );
    }

    // --- Decode benchmark ---
    println!("\n--- Decode (single-token autoregressive) ---");
    let warmup_decode = env_usize("TEMPURA_BENCH_WARMUP_DECODE", WARMUP_DECODE_DEFAULT);
    let bench_decode = env_usize("TEMPURA_BENCH_DECODE", BENCH_DECODE_DEFAULT);
    let mut session = InferenceSession::new(&config, TraceLevel::Off, 0);
    try_forward(&wrapper, &mut session, &prompt);

    let decode_token = [1u32];

    // Warmup decode
    println!("  Warming up {warmup_decode} decode steps...");
    for _ in 0..warmup_decode {
        try_forward(&wrapper, &mut session, &decode_token);
    }

    // Measure
    let mut decode_times: Vec<f64> = Vec::with_capacity(bench_decode);
    for _ in 0..bench_decode {
        let start = Instant::now();
        try_forward(&wrapper, &mut session, &decode_token);
        decode_times.push(start.elapsed().as_secs_f64() * 1e6); // ??s
    }

    decode_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50_itl = percentile(&decode_times, 50.0);
    let p95_itl = percentile(&decode_times, 95.0);
    let avg_itl = decode_times.iter().sum::<f64>() / decode_times.len() as f64;
    let decode_tok_s = 1e6 / avg_itl;

    println!("  ITL P50:         {:.2} ms", p50_itl / 1000.0);
    println!("  ITL P95:         {:.2} ms", p95_itl / 1000.0);
    println!("  Decode tok/s:    {decode_tok_s:.0}");
    println!("  llama.cpp ref:   209 tok/s decode (RTX 5090)");

    println!("\n--- Summary ---");
    println!(
        "  Prefill:  {pp_tok_s:.0} tok/s  (target: 7335 tok/s, gap: {:.1}x)",
        7335.0 / pp_tok_s.max(1.0)
    );
    println!(
        "  Decode:   {decode_tok_s:.0} tok/s  (target: 209 tok/s,  gap: {:.1}x)",
        209.0 / decode_tok_s.max(1.0)
    );

    // --- structured record (ADDITIVE: only with --out; text output above is
    // byte-identical either way) ---
    if let Some(out) = out_path {
        println!("\n  Hashing model (sha256) for the record...");
        let model_sha256 = bench_record::sha256_file(Path::new(&model_path))
            .expect("failed to hash model for the record");
        let record = BenchRecord {
            schema: bench_record::SCHEMA_VERSION,
            git_sha: bench_record::git_sha(),
            model_path: model_path.clone(),
            model_sha256,
            bench: "real-model".to_string(),
            device: "cuda".to_string(),
            prefill_len: Some(PREFILL_LEN),
            prefill_warmup: Some(prefill_warmup),
            prefill_iters: Some(prefill_iters),
            warmup_decode: Some(warmup_decode),
            bench_decode: Some(bench_decode),
            batch_sizes: None,
            only_m: None,
            ab_steps: None,
            probe_fp: probe_fp_rec,
            prefill_fp: Some(prefill_fp_rec),
            prefill_det_ok: Some(prefill_det_ok),
            batch_rows: Vec::new(),
            ab_scenarios: Vec::new(),
            decode_ops: Vec::new(),
            kv_swap: Vec::new(),
            prefill_tok_s: Some(pp_tok_s),
            decode_tok_s: Some(decode_tok_s),
            ttft_p50_ms: Some(p50_prefill / 1000.0),
            ttft_p95_ms: Some(p95_prefill / 1000.0),
            itl_p50_ms: Some(p50_itl / 1000.0),
            itl_p95_ms: Some(p95_itl / 1000.0),
            bisect_env: bench_record::collect_bisect_env(&[
                "TEMPURA_BENCH_WARMUP_DECODE",
                "TEMPURA_BENCH_DECODE",
                "TEMPURA_BENCH_PREFILL_WARMUP",
                "TEMPURA_BENCH_PREFILL_ITERS",
            ]),
            timestamp: bench_record::timestamp_utc(),
        };
        bench_record::write_record(&record, &out).expect("failed to write the bench record");
        println!(
            "  Record written to {} (bench real-model, bisect-env {})",
            out.display(),
            if record.bisected() { "SET" } else { "clean" },
        );
    }

    println!("\nDone.");
}
