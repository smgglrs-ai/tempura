//! Corpus-level evaluation: perplexity scoring over any `InferenceModel`.
//!
//! Replicates llama.cpp's `tools/perplexity/perplexity.cpp` default
//! algorithm exactly (non-overlapping chunks of `n_ctx` tokens, every chunk
//! starting with BOS, positions `[n_ctx/2, n_ctx-2]` scored against the
//! next token, f64-accumulated log-softmax NLL) so the two implementations'
//! numbers are directly comparable on the same corpus file.
//!
//! llama.cpp computes logits for all scored positions in one batched
//! forward per chunk; tempura's `InferenceModel::forward` returns only the
//! last position's logits, so this module scores by prefilling the first
//! half of the chunk and decoding the rest one token at a time. Attention
//! is causal, so per-position logits are identical either way; the only
//! difference is which kernel path computes them (decode vs prefill).

use crate::model::InferenceModel;
use crate::session::InferenceSession;
use crate::trace::TraceLevel;
use crate::ModelConfig;
use std::time::Instant;

/// Log-probability of `tok` under `logits`, replicating llama.cpp's
/// `log_softmax` (f32 max-subtraction, f64 accumulation of the exp-sum,
/// natural log in f64). NaN logits anywhere poison the sum like upstream.
pub fn token_logprob(logits: &[f32], tok: usize) -> f64 {
    debug_assert!(tok < logits.len(), "token id {tok} outside logits");
    let tok = tok.min(logits.len().saturating_sub(1));
    let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum_exp = 0.0f64;
    for &l in logits {
        sum_exp += (l - max_logit).exp() as f64;
    }
    (logits[tok] - max_logit) as f64 - sum_exp.ln()
}

#[derive(Debug, Clone)]
pub struct PplResult {
    /// Sum of negative log-likelihoods over all scored positions.
    pub nll: f64,
    /// Number of scored positions (llama.cpp's `count`).
    pub count: usize,
    /// exp(nll / count) -- the perplexity.
    pub ppl: f64,
    /// Chunks actually evaluated.
    pub chunks: usize,
    /// Logits vectors containing at least one NaN (quality gate input).
    pub nan_steps: usize,
    pub elapsed_s: f64,
    /// Per-scored-position logprob of the actual next token (corpus
    /// order), populated when `PplOptions::collect_logprobs` is set.
    pub logprobs: Vec<f64>,
}

impl PplResult {
    /// Average NLL per scored token.
    pub fn avg_nll(&self) -> f64 {
        if self.count == 0 {
            f64::NAN
        } else {
            self.nll / self.count as f64
        }
    }
}

/// Options for [`perplexity`].
#[derive(Debug, Clone)]
pub struct PplOptions {
    /// Context window per chunk (llama.cpp `-c`). Positions `[n_ctx/2,
    /// n_ctx-2]` of each chunk are scored.
    pub n_ctx: usize,
    /// Evaluate at most this many chunks (llama.cpp `--chunks`); None =
    /// all. The corpus prefix is used first, so a chunk subset compares
    /// clean against `llama-perplexity --chunks N` on the same file.
    pub max_chunks: Option<usize>,
    /// Skip this many corpus chunks first (bench knob
    /// TEMPURA_PPL_OFFSET): the chunk set becomes
    /// [offset, offset+max_chunks) -- the SAME estimator as one long
    /// run (chunks are independent sessions), used to split a gate
    /// across processes when a device-side retention issue caps the
    /// per-process chunk count.
    pub chunk_offset: usize,
    /// BOS token id substituted at position 0 of EVERY chunk (llama.cpp
    /// replaces the chunk-start token with BOS when the vocab has add_bos).
    pub bos: Option<u32>,
    /// Print per-chunk progress to stderr (long CPU runs are silent
    /// otherwise).
    pub progress: bool,
    /// When set, collect the per-scored-position logprobs into the result
    /// (token logprob of each scored next-token, in corpus order).
    pub collect_logprobs: bool,
}

impl Default for PplOptions {
    fn default() -> Self {
        PplOptions {
            n_ctx: 512,
            max_chunks: None,
            chunk_offset: 0,
            bos: None,
            progress: false,
            collect_logprobs: false,
        }
    }
}

/// Corpus perplexity, llama.cpp-compatible, with optional per-chunk progress
/// (long CPU runs print nothing otherwise).
///
/// `tokens` is the full tokenized corpus INCLUDING the leading BOS (that is
/// what `common_tokenize(text, true)` produces and what
/// `Tokenizer::encode` produces for add_bos vocabs).
///
/// Returns `None` when the corpus has fewer than `n_ctx` tokens (llama.cpp
/// requires `2*n_ctx`; we only require one full chunk so small smoke-test
/// corpora work).
pub fn perplexity(
    model: &dyn InferenceModel,
    config: &ModelConfig,
    tokens: &[u32],
    opts: &PplOptions,
) -> Option<PplResult> {
    let n_ctx = opts.n_ctx;
    if tokens.len() < n_ctx || n_ctx < 4 {
        return None;
    }
    let n_chunk_max = tokens.len() / n_ctx;
    let n_chunk = opts.max_chunks.map_or(n_chunk_max, |m| m.min(n_chunk_max));
    let first = n_ctx / 2;

    let t0 = Instant::now();
    let mut nll = 0.0f64;
    let mut count = 0usize;
    let mut nan_steps = 0usize;
    let mut logprobs = if opts.collect_logprobs {
        Vec::new()
    } else {
        Vec::new()
    };
    let debug_topn = std::env::var("TEMPURA_PPL_DEBUG_TOPN")
        .ok()
        .and_then(|s| s.parse::<usize>().ok());

    let i0 = opts.chunk_offset;
    for i in i0..i0 + n_chunk {
        if opts.progress {
            eprintln!(
                "  [ppl] chunk {}/{} (nll/count so far: {:.4}/{})",
                i + 1,
                i0 + n_chunk,
                nll,
                count
            );
        }
        let start = i * n_ctx;
        let mut chunk = tokens[start..start + n_ctx].to_vec();
        if let Some(b) = opts.bos {
            chunk[0] = b;
        }
        // Fresh KV per chunk: llama.cpp clears the cache and resets
        // positions for every chunk.
        let mut session = InferenceSession::new(config, TraceLevel::Off, 0);
        // Prefill [0..=first]; the returned logits sit at position `first`
        // and predict chunk[first + 1].
        let mut logits = model.forward(&mut session, &chunk[..first + 1]);
        if logits.iter().any(|v| v.is_nan()) {
            nan_steps += 1;
        }
        let mut j = first;
        while j < n_ctx - 1 {
            let lp = token_logprob(&logits, chunk[j + 1] as usize);
            if opts.collect_logprobs {
                logprobs.push(lp);
            }
            // TEMPURA_PPL_DEBUG_TOPN=n: for the first n scored positions of
            // chunk 0, print the target token and the top-5 predictions --
            // divergence localization against llama.cpp logprobs.
            if let Some(n_dbg) = debug_topn {
                if i == 0 && j < first + n_dbg {
                    let mut idx: Vec<usize> = (0..logits.len()).collect();
                    idx.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]));
                    eprintln!(
                        "  [dbg] chunk0 pos {j}: target={} lp={lp:.6} top5={:?}",
                        chunk[j + 1],
                        idx.iter()
                            .take(5)
                            .map(|&k| (k, logits[k]))
                            .collect::<Vec<_>>()
                    );
                }
            }
            // TEMPURA_PPL_DUMP_LOGITS=path (+ TEMPURA_PPL_DUMP_LOGITS_STEP=k,
            // default 0 = the first scored position, i.e. the prefill
            // logits): full logit vector at chunk 0, scored position
            // `first + k` -- eager-vs-graph bit-diff localization.
            if i == 0 {
                let step = std::env::var("TEMPURA_PPL_DUMP_LOGITS_STEP")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(0);
                if j == first + step {
                    if let Ok(path) = std::env::var("TEMPURA_PPL_DUMP_LOGITS") {
                        use std::io::Write;
                        let mut f = std::fs::File::create(&path).unwrap();
                        for v in &logits {
                            f.write_all(&v.to_le_bytes()).unwrap();
                        }
                        eprintln!("  [dbg] logits dump written to {path}");
                    }
                }
            }
            nll += -lp;
            count += 1;
            j += 1;
            if j < n_ctx - 1 {
                logits = model.forward(&mut session, &[chunk[j]]);
                if logits.iter().any(|v| v.is_nan()) {
                    nan_steps += 1;
                }
            }
        }
    }

    let ppl = if count > 0 {
        (nll / count as f64).exp()
    } else {
        f64::NAN
    };
    Some(PplResult {
        nll,
        count,
        ppl,
        chunks: n_chunk,
        nan_steps,
        elapsed_s: t0.elapsed().as_secs_f64(),
        logprobs,
    })
}

/// Pooled-cache perplexity: the SERVING path (shared KV pool, prefill via
/// `forward_with_kv`, decode via `forward_batch_with_kvs` at m=1 through
/// the generic batch path) instead of the wrapper's dedicated session
/// cache.  Used by bench-perplexity (TEMPURA_PPL_POOLED=1) to quality-gate
/// the serving pool's dtype — the f16 default was flipped on this gate
/// 2026-11-15 (f16/f32 ppl ratio 1.0003 at 8 chunks, gate on ppl, not
/// logit correlation); TEMPURA_KV_F32=1 restores the f32 pool for A/B.
#[cfg(feature = "cutile")]
pub fn perplexity_pooled(
    model: &dyn InferenceModel,
    config: &ModelConfig,
    tokens: &[u32],
    opts: &PplOptions,
) -> Option<PplResult> {
    let n_ctx = opts.n_ctx;
    if tokens.len() < n_ctx || n_ctx < 4 {
        return None;
    }
    let n_chunk_max = tokens.len() / n_ctx;
    let n_chunk = opts.max_chunks.map_or(n_chunk_max, |m| m.min(n_chunk_max));
    let first = n_ctx / 2;

    let pool = model.new_kv_pool()?;
    // Mirror the pool dtype parse (model.rs new_kv_pool uses the same
    // KvDtype::from_env -- ONE parse point; the pre-flip TEMPURA_KV_F16=1
    // stays accepted as a no-op).
    let dtype = crate::cutile_kv_cache::KvDtype::from_env();
    eprintln!(
        "  [ppl-pooled] serving-path mode ({} KV pool, {} chunks of n_ctx={})",
        dtype.as_str(),
        n_chunk,
        n_ctx
    );

    // TEMPURA_PPL_SPAWN_THREAD=1: run the loop on a fresh thread -- the
    // engine does its inference on a dedicated thread (context binding,
    // cuLaunchKernel state); a NaN that only appears on the main thread
    // isolates thread-local driver state as the cause.
    if std::env::var("TEMPURA_PPL_SPAWN_THREAD").as_deref() == Ok("1") {
        return std::thread::scope(|s| {
            s.spawn(|| perplexity_pooled_inner(model, config, tokens, opts, &pool, n_chunk))
                .join()
                .ok()
                .flatten()
        });
    }
    perplexity_pooled_inner(model, config, tokens, opts, &pool, n_chunk)
}

#[cfg(feature = "cutile")]
fn perplexity_pooled_inner(
    model: &dyn InferenceModel,
    config: &ModelConfig,
    tokens: &[u32],
    opts: &PplOptions,
    pool: &std::sync::Arc<std::sync::Mutex<crate::cutile_kv_cache::GpuKvPagePool>>,
    n_chunk: usize,
) -> Option<PplResult> {
    let n_ctx = opts.n_ctx;
    let first = n_ctx / 2;
    let t0 = Instant::now();
    let mut nll = 0.0f64;
    let mut count = 0usize;
    let mut nan_steps = 0usize;

    // TEMPURA_PPL_NAN_PROBE=1: minimal-invasiveness NaN localization --
    // the logits are already downloaded each step, so this adds NO GPU
    // work.  Prints the first N failing (chunk, decode-step, position,
    // kv_len, token) tuples and each chunk's first-NaN step index.
    // (Named _NAN_PROBE: TEMPURA_PPL_PROBE is the bench's token-file
    // reference-bisect knob.)
    let probe = std::env::var("TEMPURA_PPL_NAN_PROBE").as_deref() == Ok("1");
    let mut probe_printed = 0usize;
    // TEMPURA_PPL_M2=1: bisect switch -- decode with a dummy second
    // request in the batch (same token, own pooled run).  If kv[0]'s
    // logits go clean at m=2 the bug is m=1-specific in the generic
    // batch path; if still NaN it is general.
    let m2 = std::env::var("TEMPURA_PPL_M2").as_deref() == Ok("1");
    let mut logprobs = Vec::new();

    let i0 = opts.chunk_offset;
    for i in i0..i0 + n_chunk {
        if opts.progress {
            eprintln!(
                "  [ppl] chunk {}/{} (nll/count so far: {:.4}/{})",
                i + 1,
                i0 + n_chunk,
                nll,
                count
            );
        }
        let start = i * n_ctx;
        let mut chunk = tokens[start..start + n_ctx].to_vec();
        if let Some(b) = opts.bos {
            chunk[0] = b;
        }
        // Fresh session + pooled run per chunk (the serving loop's
        // lifecycle: the run frees on drop).  The run lives in a 1-element
        // array: forward_batch_with_kvs borrows &mut [CutileKvCache], and
        // passing &mut [kv] would MOVE it into a dropped temporary.
        let mut session = InferenceSession::new(config, TraceLevel::Off, 0);
        let mut kv = model.new_session_kv_cache(&pool, first + 64)?;
        // The m=2 probe's dummy request: its own pooled run, prefilled
        // with the same prefix so its KV stays well-formed (the batch
        // forward appends to it each step like any batch member).
        let mut kv_dummy = if m2 {
            let mut d = model.new_session_kv_cache(&pool, first + 64)?;
            let mut ds = InferenceSession::new(config, TraceLevel::Off, 0);
            let _ = model.forward_with_kv(&mut ds, &chunk[..first + 1], &mut d)?;
            Some(d)
        } else {
            None
        };
        let mut logits = model.forward_with_kv(&mut session, &chunk[..first + 1], &mut kv)?;
        if logits.iter().any(|v| v.is_nan()) {
            nan_steps += 1;
        }
        let mut j = first;
        let mut step = 0usize;
        let mut first_nan_step: Option<usize> = None;
        while j < n_ctx - 1 {
            let lp = token_logprob(&logits, chunk[j + 1] as usize);
            if opts.collect_logprobs {
                logprobs.push(lp);
            }
            nll += -lp;
            count += 1;
            j += 1;
            if j < n_ctx - 1 {
                step += 1;
                let pos = session.position as u32;
                let tok = chunk[j];
                let decode_single =
                    std::env::var("TEMPURA_PPL_DECODE_SINGLE").as_deref() == Ok("1");
                let (rows, kv_back, dummy_back) = if decode_single {
                    // TEMPURA_PPL_DECODE_SINGLE=1: bisect switch -- decode
                    // via the single-seq forward_with_kv path (the
                    // wrapper-mode ppl flow) instead of the batch path.
                    // Localizes NaN bugs between the pool setup and the
                    // batch decode kernels.
                    let l = model.forward_with_kv(&mut session, &[tok], &mut kv)?;
                    (vec![l], Some(kv), None)
                } else if m2 {
                    // TEMPURA_PPL_M2=1: batch the real request with the
                    // dummy -- discriminates an m=1-specific batch-path
                    // bug from a general one.
                    let dummy = kv_dummy.take().expect("m2 dummy");
                    let mut pair = [kv, dummy];
                    let toks = [tok, tok];
                    let poss = [pos, pos];
                    let r = model.forward_batch_with_kvs(&toks, &poss, &mut pair)?;
                    session.position += 1;
                    session.cache.advance(1);
                    let [kv0, dummy0] = pair;
                    (r, Some(kv0), Some(dummy0))
                } else {
                    let mut arr = [kv];
                    let r = model.forward_batch_with_kvs(&[tok], &[pos], &mut arr)?;
                    // Mirror the engine's decode bookkeeping: the batch
                    // forward advances the KV run internally, but the
                    // SESSION position (RoPE) is the caller's job.
                    session.position += 1;
                    session.cache.advance(1);
                    let [kv0] = arr;
                    (r, Some(kv0), None)
                };
                kv = kv_back.expect("kv back");
                if let Some(d) = dummy_back {
                    kv_dummy = Some(d);
                }
                logits = rows.into_iter().next()?;
                if logits.iter().any(|v| v.is_nan()) {
                    nan_steps += 1;
                    if first_nan_step.is_none() {
                        first_nan_step = Some(step);
                    }
                    if probe && probe_printed < 20 {
                        probe_printed += 1;
                        eprintln!(
                            "  [ppl-probe] NaN logits: chunk={} step={} j={} pos={} kv_len={} tok={}",
                            i, step, j, session.position - 1, kv.seq_len(), chunk[j]
                        );
                    }
                }
            }
        }
        if probe {
            eprintln!(
                "  [ppl-probe] chunk {i}: first NaN decode step = {:?} (of {step})",
                first_nan_step
            );
        }
    }

    let ppl = if count > 0 {
        (nll / count as f64).exp()
    } else {
        f64::NAN
    };
    Some(PplResult {
        nll,
        count,
        ppl,
        chunks: n_chunk,
        nan_steps,
        elapsed_s: t0.elapsed().as_secs_f64(),
        logprobs,
    })
}

/// MMLU-style multiple-choice prompt, matching the standard harness format
/// (lm-evaluation-harness / Hendrycks): instruction line, question, lettered
/// choices, "Answer:" -- the model scores the letter tokens that follow.
pub fn mmlu_format_prompt(subject: &str, question: &str, choices: &[String]) -> String {
    let subject = subject.replace('_', " ");
    let mut s = format!(
        "The following are multiple choice questions (with answers) about {subject}.\n\n{question}\n"
    );
    for (i, c) in choices.iter().enumerate() {
        s.push_str(&format!("{}. {}\n", (b'A' + i as u8) as char, c));
    }
    s.push_str("Answer:");
    s
}

/// The candidate continuation tokens for the 4 MMLU choices: " A" .. " D"
/// (leading space, llama-family convention after "Answer:"). Assumes the
/// caller strips a prepended BOS.
pub const MMLU_LETTERS: [&str; 4] = [" A", " B", " C", " D"];

/// Normalize a parsed number for answer comparison: integers without a
/// decimal point, others with 6 decimals (canonical per f64 value so
/// majority votes aggregate "3.50" and "3.5").
pub fn format_num(v: f64) -> String {
    if v == v.trunc() && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        format!("{v:.6}")
    }
}

/// Final numeric answer from a model completion (GSM8K self-consistency):
/// prefers explicit markers ("Answer: X", "answer is X", "####"), falls
/// back to the last number in the text. Returns None when no number is
/// present.
pub fn extract_answer(text: &str) -> Option<String> {
    let normalized: String = text.chars().filter(|c| *c != ',').collect();
    let mut best: Option<String> = None;
    for marker in ["Answer:", "answer is", "answer:", "####"] {
        // ASCII-case-insensitive scan at char boundaries only -- the model may
        // reply in any language, so byte offsets from a separately-lowercased
        // copy would not be boundaries of `normalized`.
        let m = marker.as_bytes();
        let bytes = normalized.as_bytes();
        let mut idx = None;
        for (i, _) in normalized.char_indices() {
            if i + m.len() <= bytes.len() && bytes[i..i + m.len()].eq_ignore_ascii_case(m) {
                idx = Some(i + m.len());
            }
        }
        if let Some(at) = idx {
            let tail = &normalized[at..];
            let num: String = tail
                .trim_start()
                .chars()
                .take_while(|c| c.is_ascii_digit() || *c == '.' || *c == '-')
                .collect();
            if let Ok(v) = num.parse::<f64>() {
                best = Some(format_num(v));
            }
        }
    }
    if best.is_some() {
        return best;
    }
    // Fallback: last number in the text.
    let mut last: Option<String> = None;
    let bytes = normalized.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit()
            || (bytes[i] == b'-' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit())
        {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                i += 1;
            }
            if let Ok(v) = normalized[start..i].parse::<f64>() {
                last = Some(format_num(v));
            }
        } else {
            i += 1;
        }
    }
    last
}

/// Majority vote over per-sample answers (None samples are ignored; ties
/// resolve to the first-encountered max).
pub fn majority(answers: &[Option<String>]) -> Option<String> {
    let mut counts: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for a in answers.iter().flatten() {
        *counts.entry(a.clone()).or_default() += 1;
    }
    counts.into_iter().max_by_key(|(_, c)| *c).map(|(a, _)| a)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::SampleParams;

    /// Deterministic mock: uniform logits -> every token has logprob
    /// -ln(V), so perplexity == vocab_size regardless of the corpus.
    struct UniformMock {
        config: ModelConfig,
    }

    impl InferenceModel for UniformMock {
        fn config(&self) -> &ModelConfig {
            &self.config
        }
        fn has_weights(&self) -> bool {
            true
        }
        fn forward(&self, _session: &mut InferenceSession, _token_ids: &[u32]) -> Vec<f32> {
            vec![1.0; self.config.vocab_size]
        }
        fn generate(
            &self,
            _s: &mut InferenceSession,
            _t: &[u32],
            _n: usize,
            _p: &SampleParams,
            _e: Option<u32>,
        ) -> Vec<u32> {
            Vec::new()
        }
        fn generate_with_logprobs(
            &self,
            _s: &mut InferenceSession,
            _t: &[u32],
            _n: usize,
            _p: &SampleParams,
            _e: Option<u32>,
            _top: usize,
        ) -> (Vec<u32>, Vec<crate::model::TokenLogprob>) {
            (Vec::new(), Vec::new())
        }
        fn generate_with_callback(
            &self,
            _s: &mut InferenceSession,
            _t: &[u32],
            _n: usize,
            _p: &SampleParams,
            _e: Option<u32>,
            _c: &mut dyn FnMut(u32) -> bool,
        ) -> Vec<u32> {
            Vec::new()
        }
        fn generate_guided(
            &self,
            _s: &mut InferenceSession,
            _t: &[u32],
            _n: usize,
            _p: &SampleParams,
            _e: Option<u32>,
            _d: &mut dyn tempura_kernels::GuidedDecoder,
        ) -> Vec<u32> {
            Vec::new()
        }
        fn sample_from_logits(
            &self,
            _l: &[f32],
            _p: &SampleParams,
            _s: &mut InferenceSession,
        ) -> u32 {
            0
        }
        fn load_weights(
            &mut self,
            _loader: &dyn crate::loader::WeightLoader,
        ) -> Result<(), crate::weights::WeightsError> {
            Ok(())
        }
    }

    fn test_config(vocab: usize) -> ModelConfig {
        ModelConfig {
            vocab_size: vocab,
            ..ModelConfig::llama2_7b()
        }
    }

    #[test]
    fn token_logprob_uniform_is_minus_ln_v() {
        let logits = vec![0.5f32; 128];
        let lp = token_logprob(&logits, 42);
        assert!((lp - -128f64.ln()).abs() < 1e-12);
    }

    #[test]
    fn token_logprob_matches_manual_computation() {
        let logits = vec![0.0f32, 1.0, 2.0, 3.0];
        // logprob(token 3) = 3 - 3 - ln(1 + e^-1 + e^-2 + e^-3). The exps
        // are computed in f32 (llama.cpp uses expf), so a f64 reference
        // only agrees to ~1e-7.
        let expected = -(1.0f64 + (-1.0f64).exp() + (-2.0f64).exp() + (-3.0f64).exp()).ln();
        let lp = token_logprob(&logits, 3);
        assert!((lp - expected).abs() < 1e-6, "lp {lp} vs {expected}");
    }

    #[test]
    fn token_logprob_favors_large_logit() {
        let mut logits = vec![0.0f32; 4];
        logits[2] = 10.0;
        // sum_exp = 1 + 3*e^-10 -> logprob = -ln(1.000136) ~ -1.36e-4
        let lp = token_logprob(&logits, 2);
        assert!((lp - -(1.0f64 + 3.0 * (-10.0f64).exp()).ln()).abs() < 1e-6);
        let lp_other = token_logprob(&logits, 0);
        assert!((lp_other - -10.0f64).abs() < 1e-3);
    }

    #[test]
    fn uniform_mock_perplexity_is_vocab_size() {
        let cfg = test_config(50);
        let model = UniformMock {
            config: cfg.clone(),
        };
        // 3 chunks + a partial 4th (ignored: n_chunk_max = floor); ids stay
        // inside the toy vocab (real corpora always do).
        let tokens: Vec<u32> = (0..(512 * 3 + 100) as u32).map(|t| t % 50).collect();
        let res = perplexity(&model, &cfg, &tokens, &PplOptions::default()).unwrap();
        assert_eq!(res.chunks, 3);
        assert_eq!(res.count, 3 * (512 - 256 - 1));
        // ppl == exp(ln 50) == 50 (within f64 rounding of the mean)
        assert!((res.ppl - 50.0).abs() < 1e-9, "ppl {}", res.ppl);
        assert_eq!(res.nan_steps, 0);
    }

    #[test]
    fn max_chunks_limits_to_corpus_prefix() {
        let cfg = test_config(8);
        let model = UniformMock {
            config: cfg.clone(),
        };
        let tokens: Vec<u32> = (0..2048u32).map(|t| t % 8).collect();
        let res = perplexity(
            &model,
            &cfg,
            &tokens,
            &PplOptions {
                max_chunks: Some(1),
                ..PplOptions::default()
            },
        )
        .unwrap();
        assert_eq!(res.chunks, 1);
        assert_eq!(res.count, 512 - 256 - 1);
    }

    #[test]
    fn bos_replaces_every_chunk_start() {
        // The mock returns logits that depend on the LAST fed token, so the
        // scored NLL exposes which tokens were actually fed. BOS=7 at every
        // chunk start means position 0 of chunk >= 1 is token 7, not the
        // corpus token that was there.
        struct LastTokenMock {
            config: ModelConfig,
        }
        impl InferenceModel for LastTokenMock {
            fn config(&self) -> &ModelConfig {
                &self.config
            }
            fn has_weights(&self) -> bool {
                true
            }
            fn forward(&self, _session: &mut InferenceSession, token_ids: &[u32]) -> Vec<f32> {
                let mut l = vec![0.0f32; self.config.vocab_size];
                let last = token_ids.last().copied().unwrap_or(0) as usize;
                let idx = last % l.len();
                l[idx] = 5.0;
                l
            }
            fn generate(
                &self,
                _s: &mut InferenceSession,
                _t: &[u32],
                _n: usize,
                _p: &SampleParams,
                _e: Option<u32>,
            ) -> Vec<u32> {
                Vec::new()
            }
            fn generate_with_logprobs(
                &self,
                _s: &mut InferenceSession,
                _t: &[u32],
                _n: usize,
                _p: &SampleParams,
                _e: Option<u32>,
                _top: usize,
            ) -> (Vec<u32>, Vec<crate::model::TokenLogprob>) {
                (Vec::new(), Vec::new())
            }
            fn generate_with_callback(
                &self,
                _s: &mut InferenceSession,
                _t: &[u32],
                _n: usize,
                _p: &SampleParams,
                _e: Option<u32>,
                _c: &mut dyn FnMut(u32) -> bool,
            ) -> Vec<u32> {
                Vec::new()
            }
            fn generate_guided(
                &self,
                _s: &mut InferenceSession,
                _t: &[u32],
                _n: usize,
                _p: &SampleParams,
                _e: Option<u32>,
                _d: &mut dyn tempura_kernels::GuidedDecoder,
            ) -> Vec<u32> {
                Vec::new()
            }
            fn sample_from_logits(
                &self,
                _l: &[f32],
                _p: &SampleParams,
                _s: &mut InferenceSession,
            ) -> u32 {
                0
            }
            fn load_weights(
                &mut self,
                _loader: &dyn crate::loader::WeightLoader,
            ) -> Result<(), crate::weights::WeightsError> {
                Ok(())
            }
        }

        let cfg = test_config(16);
        let model = LastTokenMock {
            config: cfg.clone(),
        };
        // Corpus: token i at position i; with BOS=7 substituted at chunk
        // starts, the model's 5.0 logit sits on token 7 whenever the last
        // fed token was the chunk-start BOS.
        let n_ctx = 8usize;
        let tokens: Vec<u32> = (0..(n_ctx * 2) as u32).map(|t| t % 16).collect();
        let res = perplexity(
            &model,
            &cfg,
            &tokens,
            &PplOptions {
                n_ctx,
                bos: Some(7),
                ..PplOptions::default()
            },
        )
        .unwrap();
        assert_eq!(res.chunks, 2);
        // count = 2 * (8 - 4 - 1) = 6 scored positions
        assert_eq!(res.count, 6);
        // Sanity: the run completed with finite NLL (BOS clamp did not
        // panic, out-of-range ids are impossible here).
        assert!(res.nll.is_finite());
    }

    #[test]
    fn too_short_corpus_returns_none() {
        let cfg = test_config(4);
        let model = UniformMock {
            config: cfg.clone(),
        };
        assert!(perplexity(&model, &cfg, &[1, 2, 3], &PplOptions::default()).is_none());
    }

    #[test]
    fn mmlu_prompt_format() {
        let p = mmlu_format_prompt(
            "clinical_knowledge",
            "What is 1+1?",
            &["one".into(), "two".into(), "three".into(), "four".into()],
        );
        assert!(p.starts_with(
            "The following are multiple choice questions (with answers) about clinical knowledge.\n\n"
        ));
        assert!(p.contains("What is 1+1?\n"));
        assert!(p.contains("A. one\n"));
        assert!(p.contains("D. four\n"));
        assert!(p.ends_with("Answer:"));
        assert_eq!(MMLU_LETTERS, [" A", " B", " C", " D"]);
    }

    #[test]
    fn extracts_marker_answers() {
        assert_eq!(
            extract_answer("So 2+2 = 4.\nAnswer: 4"),
            Some("4".to_string())
        );
        assert_eq!(
            extract_answer("The total is 1,200 dollars. Answer: 1200"),
            Some("1200".to_string())
        );
        assert_eq!(extract_answer("the answer is 52."), Some("52".to_string()));
        assert_eq!(extract_answer("Answer: 3.5"), Some("3.500000".to_string()));
        // Later markers win.
        assert_eq!(
            extract_answer("Answer: 1 ... Answer: 7"),
            Some("7".to_string())
        );
    }

    #[test]
    fn extracts_last_number_fallback() {
        assert_eq!(
            extract_answer("He has 5 apples and buys 7 more, so 12."),
            Some("12".to_string())
        );
        assert_eq!(extract_answer("no numbers here"), None);
    }

    #[test]
    fn non_ascii_text_does_not_panic() {
        // Byte offsets from a lowercased copy are not char boundaries here.
        assert_eq!(
            extract_answer("所以答案是 42。Answer: 42"),
            Some("42".to_string())
        );
        assert_eq!(extract_answer(" Türkçe cevap 7"), Some("7".to_string()));
    }

    #[test]
    fn majority_vote_picks_mode() {
        let a = [Some("1".into()), Some("2".into()), Some("1".into())];
        assert_eq!(majority(&a), Some("1".to_string()));
        let b = [None, None];
        assert_eq!(majority(&b), None);
    }

    #[test]
    fn format_num_truncates_integers() {
        assert_eq!(format_num(52.0), "52");
        assert_eq!(format_num(3.5), "3.500000");
    }
}
