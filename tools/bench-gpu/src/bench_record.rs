// BenchRecord: the structured result record written by bench-real-model and
// bench-batch (the 2026-12-09 benchport round -- the recorded benchsplit
// follow-up "port bench-real-model/bench-batch to the same arm-record
// shape"), plus the fail-closed BASELINE join bench-gate-join runs.
//
// Same discipline as ppl_record.rs (the template):
//   - a run prints its usual text output (the standing batteries grep it --
//     backcompat is load-bearing) and ADDITIONALLY writes one structured
//     record via --out
//   - a PASS computed with bisect env set must be VISIBLE as such
//   - FAIL CLOSED on everything correctness-bearing (the 2026-12-01 GLU
//     vacuous-PASS lesson)
//
// BAND POLICY (the design contract for this gate):
//   - fingerprints are EXACT-OR-FAIL: bits_sum (u64), argmax, NaN counts and
//     the determinism verdicts are deterministic by design, so any drift is
//     a regression -- there is no tolerance band
//   - tok/s are INFORMATIONAL-WITH-THRESHOLD-WARN: they vary with box load
//     (the recorded 9860 -> 10115 pp128 and 216 -> 233 decode swings were
//     both environment, not code), so a run outside the band WARNs but never
//     fails the gate; correctness is carried entirely by the fingerprints
//   - a baseline that pins NO fingerprint is REFUSED: a baseline that checks
//     nothing would print PASS on any tree (the vacuous-PASS class)

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const SCHEMA_VERSION: u32 = 1;

pub const BENCHES: &[&str] = &[
    "real-model",
    "batch",
    "ab-repro",
    "decode-ops",
    "kv-swap-ab",
];

/// One NaN-tolerant logits fingerprint, exactly as the benches print it
/// (bits_sum over f32 bit patterns + total_cmp argmax + explicit NaN count).
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq, Default)]
pub struct Fingerprint {
    pub bits_sum: u64,
    pub argmax: usize,
    pub n: usize,
    pub nan: usize,
}

/// One bench-batch row: batch size m, throughput and the final-step
/// fingerprint of the timed run + the fresh-cache verification replay.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct BatchRow {
    pub m: usize,
    pub tok_s: f64,
    pub per_req_tok_s: f64,
    pub bits_sum: u64,
    pub argmax: usize,
    pub n_logits: usize,
    pub nan_run1: usize,
    pub nan_run2: usize,
    /// final_fp == verify_fp on the fresh-cache replay
    pub det_ok: bool,
    /// the whole BatchResult verification (NaN-free, non-empty, identical)
    pub verified: bool,
}

/// One bench-ab-repro scenario: the per-step logits checksums of one run
/// (or of the S0 comparison target) plus its verdict vs S0.  The A/B
/// divergence battery is deterministic by design, so checksums are
/// EXACT-OR-FAIL and `identical` is the standing gate's expectation.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq, Default)]
pub struct AbScenario {
    pub name: String,
    /// per-step u64 wrap-add checksums of the f32 logits bit patterns
    pub checksums: Vec<u64>,
    /// checksums == S0's, elementwise (S0 itself records identical=true)
    pub identical: bool,
    /// 1-based step of the first divergence (None = identical or length-only)
    pub first_divergence: Option<usize>,
}

/// One bench-decode-ops arm: a single bit-exactness / class-band /
/// determinism comparison against CPU math or a twin kernel.  `ok` is the
/// arm's verdict (EXACT-OR-FAIL); `bad`/`n` pin the mismatch census;
/// `bits_sum` (f32 wrap-add bit checksum of the compared GPU buffer where
/// the arm holds one) pins numerics WITHIN the tolerance band too -- an arm
/// can pass its band while silently drifting, and the fingerprint catches
/// that class.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq, Default)]
pub struct DecodeOpsArm {
    pub name: String,
    pub ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bad: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bits_sum: Option<u64>,
}

/// One kv-swap A/B battery client: the sha256 of its decoded text.  The
/// battery compares run A vs run B BY RECORD (A's record becomes the
/// baseline for B's at the join) in addition to the textual cmp.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq, Default)]
pub struct KvSwapArm {
    pub client: String,
    pub sha256: String,
    pub bytes: u64,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct BenchRecord {
    pub schema: u32,
    /// None = wildcard (baselines only; a run always writes Some)
    pub git_sha: Option<String>,
    pub model_path: String,
    /// REQUIRED everywhere: different model bytes do not measure the same
    /// thing, baselines cannot wildcard it
    pub model_sha256: String,
    /// "real-model" | "batch"
    pub bench: String,
    pub device: String,
    // --- shape: what was measured (a mismatch vs the baseline fails) ---
    pub prefill_len: Option<usize>,
    pub prefill_warmup: Option<usize>,
    pub prefill_iters: Option<usize>,
    pub warmup_decode: Option<usize>,
    pub bench_decode: Option<usize>,
    /// bench-batch: the requested batch sizes (rows report what ran)
    pub batch_sizes: Option<Vec<usize>>,
    /// bench-batch: TEMPURA_BENCH_ONLY_M, if set (a single-m divergence hunt)
    pub only_m: Option<usize>,
    /// bench-ab-repro: decode steps per scenario (TEMPURA_AB_STEPS default 12)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ab_steps: Option<usize>,
    // --- numerics: EXACT-OR-FAIL against the baseline ---
    /// bench-real-model single-token probe fp (the standing "decode" fingerprint)
    pub probe_fp: Option<Fingerprint>,
    /// bench-real-model 128-token prefill logits fp (the standing "prefill" fingerprint)
    pub prefill_fp: Option<Fingerprint>,
    /// prefill run1 vs run2 bitwise (det=OK)
    pub prefill_det_ok: Option<bool>,
    // --- batch rows (per-M fingerprints, exact-or-fail) ---
    #[serde(default)]
    pub batch_rows: Vec<BatchRow>,
    // --- ab-repro scenarios (exact-or-fail) ---
    #[serde(default)]
    pub ab_scenarios: Vec<AbScenario>,
    // --- decode-ops arms (exact-or-fail) ---
    #[serde(default)]
    pub decode_ops: Vec<DecodeOpsArm>,
    // --- kv-swap A/B per-client output hashes (exact-or-fail) ---
    #[serde(default)]
    pub kv_swap: Vec<KvSwapArm>,
    // --- timing: INFORMATIONAL (warn outside the band, never fail) ---
    pub prefill_tok_s: Option<f64>,
    pub decode_tok_s: Option<f64>,
    pub ttft_p50_ms: Option<f64>,
    pub ttft_p95_ms: Option<f64>,
    pub itl_p50_ms: Option<f64>,
    pub itl_p95_ms: Option<f64>,
    /// every TEMPURA_* env var that was set (minus the pure-shape knobs that
    /// are explicit record fields) -- a PASS computed on a bisected arm must
    /// be visible as such
    #[serde(default)]
    pub bisect_env: BTreeMap<String, String>,
    /// RFC3339 UTC
    pub timestamp: String,
}

impl BenchRecord {
    pub fn bisected(&self) -> bool {
        !self.bisect_env.is_empty()
    }

    /// Number of exact-or-fail checks this record pins (fingerprints +
    /// batch-row fingerprints + ab-repro scenarios + decode-ops arms +
    /// kv-swap client hashes).  A baseline must pin at least one.
    pub fn pinned_checks(&self) -> usize {
        self.probe_fp.is_some() as usize
            + self.prefill_fp.is_some() as usize
            + self.batch_rows.len()
            + self.ab_scenarios.len()
            + self.decode_ops.len()
            + self.kv_swap.len()
    }
}

/// Shape identity: two records only measure the same thing if these agree.
/// (model_sha256 + bench + device are compared separately as hard checks.)
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShapeKey {
    pub prefill_len: Option<usize>,
    pub prefill_warmup: Option<usize>,
    pub prefill_iters: Option<usize>,
    pub warmup_decode: Option<usize>,
    pub bench_decode: Option<usize>,
    pub batch_sizes: Option<Vec<usize>>,
    pub only_m: Option<usize>,
    pub ab_steps: Option<usize>,
}

impl ShapeKey {
    pub fn of(r: &BenchRecord) -> ShapeKey {
        ShapeKey {
            prefill_len: r.prefill_len,
            prefill_warmup: r.prefill_warmup,
            prefill_iters: r.prefill_iters,
            warmup_decode: r.warmup_decode,
            bench_decode: r.bench_decode,
            batch_sizes: r.batch_sizes.clone(),
            only_m: r.only_m,
            ab_steps: r.ab_steps,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum Status {
    Pass,
    Warn,
    Fail,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Check {
    pub name: String,
    pub status: Status,
    pub detail: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BenchGateOutcome {
    pub passed: bool,
    /// refused before any comparison ran (bad baseline / bench-kind mismatch)
    pub join_error: Option<String>,
    pub checks: Vec<Check>,
    /// informational: the record ran with bisect env set
    pub bisected: bool,
}

fn check(name: &str, status: Status, detail: String) -> Check {
    Check {
        name: name.to_string(),
        status,
        detail,
    }
}

/// Compare exact-or-fail: `what` names the field for the report.
fn exact_u64(what: &str, base: u64, got: u64, checks: &mut Vec<Check>) {
    if base == got {
        checks.push(check(what, Status::Pass, format!("{got} (exact)")));
    } else {
        checks.push(check(
            what,
            Status::Fail,
            format!("baseline {base} != record {got} (EXACT-OR-FAIL: deterministic)"),
        ));
    }
}

fn exact_usize(what: &str, base: usize, got: usize, checks: &mut Vec<Check>) {
    exact_u64(what, base as u64, got as u64, checks)
}

fn exact_bool(what: &str, base: bool, got: bool, checks: &mut Vec<Check>) {
    if base == got {
        checks.push(check(what, Status::Pass, format!("{got} (exact)")));
    } else {
        checks.push(check(
            what,
            Status::Fail,
            format!("baseline {base} != record {got} (EXACT-OR-FAIL)"),
        ));
    }
}

/// Missing Option field where the baseline pins one = FAIL CLOSED (never
/// "skipped" -- the arm did not produce the artifact the baseline demands).
fn require_fp(
    what: &str,
    base: Option<&Fingerprint>,
    got: Option<&Fingerprint>,
    checks: &mut Vec<Check>,
) {
    match (base, got) {
        (Some(b), Some(g)) => {
            exact_u64(&format!("{what}.bits_sum"), b.bits_sum, g.bits_sum, checks);
            exact_usize(&format!("{what}.argmax"), b.argmax, g.argmax, checks);
            // NaN counts are exact too: a baseline recorded at 0 fails any
            // nonzero run; a deliberately-NaN-pinned baseline is refuses as
            // vacuous only if it pins nothing else -- this stays honest.
            exact_usize(&format!("{what}.nan"), b.nan, g.nan, checks);
            exact_usize(&format!("{what}.n"), b.n, g.n, checks);
        }
        (Some(_), None) => checks.push(check(
            what,
            Status::Fail,
            "missing in record (FAIL-CLOSED: never skipped)".to_string(),
        )),
        (None, _) => {} // baseline does not pin this field
    }
}

/// Informational-with-threshold-warn: outside [1/ratio, ratio] WARNs, never
/// fails.  tok/s move with box load; the fingerprints carry correctness.
fn band_warn(what: &str, base: f64, got: f64, ratio: f64, checks: &mut Vec<Check>) {
    let r = got / base;
    if r >= 1.0 / ratio && r <= ratio {
        checks.push(check(
            what,
            Status::Pass,
            format!("{got:.0} vs baseline {base:.0} (x{r:.3}, in band -- informational)"),
        ));
    } else {
        checks.push(check(
            what,
            Status::Warn,
            format!(
                "{got:.0} vs baseline {base:.0} (x{r:.3}, outside band [{:.3},{:.3}] -- WARN ONLY, box load? fingerprints carry correctness)",
                1.0 / ratio,
                ratio
            ),
        ));
    }
}

/// Compare a record against a baseline.  Returns the outcome; hard identity
/// errors (bench kind, model bytes) are join_errors that refuse the whole
/// comparison.  `warn_ratio` >= 1.0 bounds the tok/s information band.
pub fn evaluate_against_baseline(
    record: &BenchRecord,
    baseline: &BenchRecord,
    warn_ratio: f64,
) -> BenchGateOutcome {
    let mut checks: Vec<Check> = Vec::new();
    let bisected = record.bisected();

    // --- refuse-class: these never reach a PASS ---
    if !BENCHES.contains(&baseline.bench.as_str()) {
        return BenchGateOutcome {
            passed: false,
            join_error: Some(format!("unknown bench '{}' in baseline", baseline.bench)),
            checks,
            bisected,
        };
    }
    if baseline.bench != record.bench {
        return BenchGateOutcome {
            passed: false,
            join_error: Some(format!(
                "bench mismatch: baseline {} vs record {} (they do not measure the same thing)",
                baseline.bench, record.bench
            )),
            checks,
            bisected,
        };
    }
    if baseline.model_sha256 != record.model_sha256 {
        return BenchGateOutcome {
            passed: false,
            join_error: Some(format!(
                "model_sha256 {} != {} (different model bytes)",
                baseline.model_sha256, record.model_sha256
            )),
            checks,
            bisected,
        };
    }
    if baseline.pinned_checks() == 0 {
        return BenchGateOutcome {
            passed: false,
            join_error: Some(
                "baseline pins NO fingerprint (probe/prefill/batch rows all absent) -- a baseline \
                 that checks nothing prints PASS on any tree (the 2026-12-01 vacuous-PASS lesson)"
                    .to_string(),
            ),
            checks,
            bisected,
        };
    }

    // --- hard identity checks (exact) ---
    match &baseline.git_sha {
        Some(sha) if sha == "any" => checks.push(check(
            "git_sha",
            Status::Pass,
            "baseline wildcard 'any'".to_string(),
        )),
        Some(sha) if sha == &record.git_sha.clone().unwrap_or_default() => {
            checks.push(check("git_sha", Status::Pass, format!("{sha} (exact)")))
        }
        Some(sha) => checks.push(check(
            "git_sha",
            Status::Fail,
            format!("baseline {sha} != record {:?}", record.git_sha),
        )),
        None => checks.push(check(
            "git_sha",
            Status::Pass,
            "baseline does not pin".to_string(),
        )),
    }
    if baseline.device != record.device {
        checks.push(check(
            "device",
            Status::Fail,
            format!("baseline {} != record {}", baseline.device, record.device),
        ));
    }
    let bshape = ShapeKey::of(baseline);
    let rshape = ShapeKey::of(record);
    if bshape != rshape {
        let mut reasons = Vec::new();
        if bshape.prefill_len != rshape.prefill_len {
            reasons.push(format!(
                "prefill_len {:?} != {:?}",
                bshape.prefill_len, rshape.prefill_len
            ));
        }
        if bshape.prefill_warmup != rshape.prefill_warmup {
            reasons.push(format!(
                "prefill_warmup {:?} != {:?}",
                bshape.prefill_warmup, rshape.prefill_warmup
            ));
        }
        if bshape.prefill_iters != rshape.prefill_iters {
            reasons.push(format!(
                "prefill_iters {:?} != {:?}",
                bshape.prefill_iters, rshape.prefill_iters
            ));
        }
        if bshape.warmup_decode != rshape.warmup_decode {
            reasons.push(format!(
                "warmup_decode {:?} != {:?}",
                bshape.warmup_decode, rshape.warmup_decode
            ));
        }
        if bshape.bench_decode != rshape.bench_decode {
            reasons.push(format!(
                "bench_decode {:?} != {:?}",
                bshape.bench_decode, rshape.bench_decode
            ));
        }
        if bshape.batch_sizes != rshape.batch_sizes {
            reasons.push(format!(
                "batch_sizes {:?} != {:?}",
                bshape.batch_sizes, rshape.batch_sizes
            ));
        }
        if bshape.only_m != rshape.only_m {
            reasons.push(format!("only_m {:?} != {:?}", bshape.only_m, rshape.only_m));
        }
        if bshape.ab_steps != rshape.ab_steps {
            reasons.push(format!(
                "ab_steps {:?} != {:?}",
                bshape.ab_steps, rshape.ab_steps
            ));
        }
        checks.push(check(
            "shape",
            Status::Fail,
            format!("shape mismatch: {}", reasons.join(", ")),
        ));
    }

    // --- fingerprints: EXACT-OR-FAIL ---
    require_fp(
        "probe_fp",
        baseline.probe_fp.as_ref(),
        record.probe_fp.as_ref(),
        &mut checks,
    );
    require_fp(
        "prefill_fp",
        baseline.prefill_fp.as_ref(),
        record.prefill_fp.as_ref(),
        &mut checks,
    );
    match (baseline.prefill_det_ok, record.prefill_det_ok) {
        (Some(b), Some(g)) => exact_bool("prefill_det_ok", b, g, &mut checks),
        (Some(_), None) => checks.push(check(
            "prefill_det_ok",
            Status::Fail,
            "missing in record (FAIL-CLOSED)".to_string(),
        )),
        (None, _) => {}
    }

    // --- batch rows: every baseline row must be present in the record ---
    for brow in &baseline.batch_rows {
        let rrow = record.batch_rows.iter().find(|r| r.m == brow.m);
        match rrow {
            Some(r) => {
                let what = format!("batch[M={}].bits_sum", brow.m);
                exact_u64(&what, brow.bits_sum, r.bits_sum, &mut checks);
                let what = format!("batch[M={}].argmax", brow.m);
                exact_usize(&what, brow.argmax, r.argmax, &mut checks);
                let what = format!("batch[M={}].n_logits", brow.m);
                exact_usize(&what, brow.n_logits, r.n_logits, &mut checks);
                let what = format!("batch[M={}].nan_run1", brow.m);
                exact_usize(&what, brow.nan_run1, r.nan_run1, &mut checks);
                let what = format!("batch[M={}].nan_run2", brow.m);
                exact_usize(&what, brow.nan_run2, r.nan_run2, &mut checks);
                let what = format!("batch[M={}].det_ok", brow.m);
                exact_bool(&what, brow.det_ok, r.det_ok, &mut checks);
                let what = format!("batch[M={}].verified", brow.m);
                exact_bool(&what, brow.verified, r.verified, &mut checks);
                // tok/s: informational band
                let what = format!("batch[M={}].tok_s", brow.m);
                band_warn(&what, brow.tok_s, r.tok_s, warn_ratio, &mut checks);
            }
            None => checks.push(check(
                &format!("batch[M={}]", brow.m),
                Status::Fail,
                "missing row in record (FAIL-CLOSED: never skipped)".to_string(),
            )),
        }
    }

    // --- ab-repro scenarios: every baseline scenario must be present ------
    for sar in &baseline.ab_scenarios {
        let what = format!("ab_scenario[{}]", sar.name);
        match record.ab_scenarios.iter().find(|r| r.name == sar.name) {
            Some(r) => {
                if sar.checksums == r.checksums {
                    checks.push(check(
                        &format!("{what}.checksums"),
                        Status::Pass,
                        format!("{} steps, exact", r.checksums.len()),
                    ));
                } else {
                    let first = sar
                        .checksums
                        .iter()
                        .zip(&r.checksums)
                        .position(|(a, b)| a != b);
                    checks.push(check(
                        &format!("{what}.checksums"),
                        Status::Fail,
                        match first {
                            Some(i) => format!(
                                "baseline != record, first divergence at step {} (1-based, EXACT-OR-FAIL: deterministic)",
                                i + 1
                            ),
                            None => "baseline != record (length) (EXACT-OR-FAIL)".to_string(),
                        },
                    ));
                }
                exact_bool(
                    &format!("{what}.identical"),
                    sar.identical,
                    r.identical,
                    &mut checks,
                );
            }
            None => checks.push(check(
                &what,
                Status::Fail,
                "missing scenario in record (FAIL-CLOSED: never skipped)".to_string(),
            )),
        }
    }

    // --- decode-ops arms: every baseline arm must be present --------------
    for oar in &baseline.decode_ops {
        let what = format!("decode_ops[{}]", oar.name);
        match record.decode_ops.iter().find(|r| r.name == oar.name) {
            Some(r) => {
                exact_bool(&what, oar.ok, r.ok, &mut checks);
                if let Some(b) = oar.bad {
                    match r.bad {
                        Some(g) => exact_u64(&format!("{what}.bad"), b, g, &mut checks),
                        None => checks.push(check(
                            &format!("{what}.bad"),
                            Status::Fail,
                            "missing in record (FAIL-CLOSED)".to_string(),
                        )),
                    }
                }
                if let Some(b) = oar.n {
                    match r.n {
                        Some(g) => exact_u64(&format!("{what}.n"), b, g, &mut checks),
                        None => checks.push(check(
                            &format!("{what}.n"),
                            Status::Fail,
                            "missing in record (FAIL-CLOSED)".to_string(),
                        )),
                    }
                }
                if let Some(b) = oar.bits_sum {
                    match r.bits_sum {
                        Some(g) => exact_u64(&format!("{what}.bits_sum"), b, g, &mut checks),
                        None => checks.push(check(
                            &format!("{what}.bits_sum"),
                            Status::Fail,
                            "missing in record (FAIL-CLOSED)".to_string(),
                        )),
                    }
                }
            }
            None => checks.push(check(
                &what,
                Status::Fail,
                "missing arm in record (FAIL-CLOSED: never skipped)".to_string(),
            )),
        }
    }

    // --- kv-swap A/B clients: per-client output hashes exact --------------
    for kar in &baseline.kv_swap {
        let what = format!("kv_swap[{}]", kar.client);
        match record.kv_swap.iter().find(|r| r.client == kar.client) {
            Some(r) => {
                if kar.sha256 == r.sha256 {
                    checks.push(check(
                        &format!("{what}.sha256"),
                        Status::Pass,
                        format!("{}.. (exact)", &r.sha256[..8.min(r.sha256.len())]),
                    ));
                } else {
                    checks.push(check(
                        &format!("{what}.sha256"),
                        Status::Fail,
                        format!(
                            "baseline {} != record {} (EXACT-OR-FAIL: the A/B byte-identity gate)",
                            kar.sha256, r.sha256
                        ),
                    ));
                }
                exact_u64(&format!("{what}.bytes"), kar.bytes, r.bytes, &mut checks);
            }
            None => checks.push(check(
                &what,
                Status::Fail,
                "missing client in record (FAIL-CLOSED: never skipped)".to_string(),
            )),
        }
    }

    // --- timing: informational band, never fails ---
    match (baseline.prefill_tok_s, record.prefill_tok_s) {
        (Some(b), Some(g)) => band_warn("prefill_tok_s", b, g, warn_ratio, &mut checks),
        (Some(_), None) => checks.push(check(
            "prefill_tok_s",
            Status::Fail,
            "missing in record (FAIL-CLOSED)".to_string(),
        )),
        (None, _) => {}
    }
    match (baseline.decode_tok_s, record.decode_tok_s) {
        (Some(b), Some(g)) => band_warn("decode_tok_s", b, g, warn_ratio, &mut checks),
        (Some(_), None) => checks.push(check(
            "decode_tok_s",
            Status::Fail,
            "missing in record (FAIL-CLOSED)".to_string(),
        )),
        (None, _) => {}
    }

    let passed = checks.iter().all(|c| c.status != Status::Fail);
    BenchGateOutcome {
        passed,
        join_error: None,
        checks,
        bisected,
    }
}

// ---------------------------------------------------------------------------
// record plumbing (shared by bench-real-model / bench-batch; mirrors the
// bench_perplexity private helpers -- kept separate so no existing binary
// changes behavior)
// ---------------------------------------------------------------------------

/// Streaming SHA-256 of a file (models are multi-GB; never load into RAM).
pub fn sha256_file(path: &std::path::Path) -> std::io::Result<String> {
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

pub fn git_sha() -> Option<String> {
    std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
}

pub fn timestamp_utc() -> String {
    std::process::Command::new("date")
        .arg("-u")
        .arg("+%FT%TZ")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".to_string())
}

/// Every TEMPURA_* env var that was set, EXCEPT the knobs excluded by name
/// (the pure-shape knobs that are explicit record fields -- they change WHAT
/// is measured, not which code path computes it).
pub fn collect_bisect_env(exclude: &[&str]) -> BTreeMap<String, String> {
    let mut m = BTreeMap::new();
    for (k, v) in std::env::vars() {
        if k.starts_with("TEMPURA_") && !exclude.contains(&k.as_str()) {
            m.insert(k, v);
        }
    }
    m
}

/// Write the record pretty-printed; returns the path written (for the
/// closing text line).
pub fn write_record(record: &BenchRecord, out: &std::path::Path) -> std::io::Result<()> {
    let json = serde_json::to_string_pretty(record).expect("serialize record");
    std::fs::write(out, json)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fp(bits_sum: u64) -> Fingerprint {
        Fingerprint {
            bits_sum,
            argmax: 128006,
            n: 128256,
            nan: 0,
        }
    }

    fn record() -> BenchRecord {
        BenchRecord {
            schema: SCHEMA_VERSION,
            git_sha: Some("abc123".into()),
            model_path: "/data/models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf".into(),
            model_sha256: "deadbeef".into(),
            bench: "real-model".into(),
            device: "cuda".into(),
            prefill_len: Some(128),
            prefill_warmup: Some(5),
            prefill_iters: Some(20),
            warmup_decode: Some(20),
            bench_decode: Some(50),
            batch_sizes: None,
            only_m: None,
            ab_steps: Some(12),
            probe_fp: Some(fp(203820431232949)),
            prefill_fp: Some(fp(170541132943326)),
            prefill_det_ok: Some(true),
            batch_rows: Vec::new(),
            ab_scenarios: Vec::new(),
            decode_ops: Vec::new(),
            kv_swap: Vec::new(),
            prefill_tok_s: Some(9860.0),
            decode_tok_s: Some(216.0),
            ttft_p50_ms: Some(51.0),
            ttft_p95_ms: Some(60.0),
            itl_p50_ms: Some(4.6),
            itl_p95_ms: Some(5.0),
            bisect_env: BTreeMap::new(),
            timestamp: "2026-12-09T00:00:00Z".into(),
        }
    }

    fn baseline() -> BenchRecord {
        record()
    }

    #[test]
    fn identical_record_passes() {
        let out = evaluate_against_baseline(&record(), &baseline(), 1.40);
        assert!(out.join_error.is_none());
        assert!(out.passed, "{:#?}", out.checks);
        assert!(!out.bisected);
    }

    #[test]
    fn tampered_fingerprint_fails() {
        let mut r = record();
        r.probe_fp = Some(fp(203820431232950));
        let out = evaluate_against_baseline(&r, &baseline(), 1.40);
        assert!(!out.passed);
        assert!(out
            .checks
            .iter()
            .any(|c| c.name == "probe_fp.bits_sum" && c.status == Status::Fail));
    }

    #[test]
    fn tampered_prefill_fingerprint_fails() {
        let mut r = record();
        r.prefill_fp = Some(fp(1));
        let out = evaluate_against_baseline(&r, &baseline(), 1.40);
        assert!(!out.passed);
    }

    #[test]
    fn nan_in_record_fails() {
        let mut r = record();
        r.prefill_fp = Some(Fingerprint {
            nan: 3,
            ..fp(170541132943326)
        });
        let out = evaluate_against_baseline(&r, &baseline(), 1.40);
        assert!(!out.passed);
        assert!(out
            .checks
            .iter()
            .any(|c| c.name == "prefill_fp.nan" && c.status == Status::Fail));
    }

    #[test]
    fn det_mismatch_fails() {
        let mut r = record();
        r.prefill_det_ok = Some(false);
        let out = evaluate_against_baseline(&r, &baseline(), 1.40);
        assert!(!out.passed);
    }

    #[test]
    fn missing_fingerprint_field_fails_closed() {
        let mut r = record();
        r.prefill_fp = None;
        let out = evaluate_against_baseline(&r, &baseline(), 1.40);
        assert!(!out.passed);
        assert!(out
            .checks
            .iter()
            .any(|c| c.name == "prefill_fp" && c.detail.contains("FAIL-CLOSED")));
    }

    #[test]
    fn different_model_bytes_is_a_hard_error() {
        let mut r = record();
        r.model_sha256 = "cafebabe".into();
        let out = evaluate_against_baseline(&r, &baseline(), 1.40);
        assert!(!out.passed);
        assert!(out
            .join_error
            .as_deref()
            .unwrap_or("")
            .contains("model_sha256"));
    }

    #[test]
    fn bench_kind_mismatch_is_a_hard_error() {
        let mut b = baseline();
        b.bench = "batch".into();
        let out = evaluate_against_baseline(&record(), &b, 1.40);
        assert!(!out.passed);
        assert!(out
            .join_error
            .as_deref()
            .unwrap_or("")
            .contains("bench mismatch"));
    }

    #[test]
    fn vacuous_baseline_is_refused() {
        let mut b = baseline();
        b.probe_fp = None;
        b.prefill_fp = None;
        b.batch_rows = Vec::new();
        let out = evaluate_against_baseline(&record(), &b, 1.40);
        assert!(!out.passed);
        assert!(out
            .join_error
            .as_deref()
            .unwrap_or("")
            .contains("pins NO fingerprint"));
    }

    #[test]
    fn git_sha_wildcard_and_exact() {
        let mut b = baseline();
        b.git_sha = Some("any".into());
        let mut r = record();
        r.git_sha = Some("def456".into());
        let out = evaluate_against_baseline(&r, &b, 1.40);
        assert!(out.passed, "{:#?}", out.checks);

        b.git_sha = Some("abc123".into());
        let out = evaluate_against_baseline(&r, &b, 1.40);
        assert!(!out.passed);
        assert!(out
            .checks
            .iter()
            .any(|c| c.name == "git_sha" && c.status == Status::Fail));
    }

    #[test]
    fn slow_record_warns_but_passes() {
        // 0.5x baseline: way outside the band -> WARN, never FAIL
        let mut r = record();
        r.prefill_tok_s = Some(4930.0);
        r.decode_tok_s = Some(108.0);
        let out = evaluate_against_baseline(&r, &baseline(), 1.40);
        assert!(out.passed, "{:#?}", out.checks);
        assert!(out.checks.iter().any(|c| c.status == Status::Warn));
    }

    #[test]
    fn faster_record_also_warns() {
        // the band is symmetric: a 3x FASTER run is also suspicious
        let mut r = record();
        r.prefill_tok_s = Some(30000.0);
        let out = evaluate_against_baseline(&r, &baseline(), 1.40);
        assert!(out.passed);
        assert!(out
            .checks
            .iter()
            .any(|c| c.name == "prefill_tok_s" && c.status == Status::Warn));
    }

    #[test]
    fn shape_mismatch_fails() {
        let mut r = record();
        r.prefill_len = Some(512);
        let out = evaluate_against_baseline(&r, &baseline(), 1.40);
        assert!(!out.passed);
        assert!(out
            .checks
            .iter()
            .any(|c| c.name == "shape" && c.status == Status::Fail));
    }

    #[test]
    fn bisected_record_is_flagged_but_not_failed() {
        let mut r = record();
        r.bisect_env.insert("TEMPURA_NO_TC_ATTN".into(), "1".into());
        let out = evaluate_against_baseline(&r, &baseline(), 1.40);
        assert!(out.passed);
        assert!(out.bisected);
    }

    #[test]
    fn missing_batch_row_fails_closed() {
        let b = BenchRecord {
            bench: "batch".into(),
            batch_rows: vec![BatchRow {
                m: 1,
                tok_s: 134.0,
                per_req_tok_s: 134.0,
                bits_sum: 42,
                argmax: 5,
                n_logits: 128256,
                nan_run1: 0,
                nan_run2: 0,
                det_ok: true,
                verified: true,
            }],
            ..baseline()
        };
        let mut r = record();
        r.bench = "batch".into();
        r.batch_rows = Vec::new();
        let out = evaluate_against_baseline(&r, &b, 1.40);
        assert!(!out.passed);
        assert!(out
            .checks
            .iter()
            .any(|c| c.name == "batch[M=1]" && c.detail.contains("FAIL-CLOSED")));
    }

    #[test]
    fn batch_row_fingerprint_exact() {
        let row = |bits_sum: u64| BatchRow {
            m: 4,
            tok_s: 224.0,
            per_req_tok_s: 56.0,
            bits_sum,
            argmax: 5,
            n_logits: 128256,
            nan_run1: 0,
            nan_run2: 0,
            det_ok: true,
            verified: true,
        };
        let mut b = baseline();
        b.bench = "batch".into();
        b.batch_rows = vec![row(111)];
        let mut r = record();
        r.bench = "batch".into();
        r.batch_rows = vec![row(111)];
        let out = evaluate_against_baseline(&r, &b, 1.40);
        assert!(out.passed, "{:#?}", out.checks);

        r.batch_rows = vec![row(222)];
        let out = evaluate_against_baseline(&r, &b, 1.40);
        assert!(!out.passed);
        assert!(out
            .checks
            .iter()
            .any(|c| c.name == "batch[M=4].bits_sum" && c.status == Status::Fail));
    }

    #[test]
    fn unverified_batch_row_fails() {
        let mut b = baseline();
        b.bench = "batch".into();
        b.batch_rows = vec![BatchRow {
            m: 2,
            tok_s: 133.0,
            per_req_tok_s: 66.5,
            bits_sum: 7,
            argmax: 5,
            n_logits: 128256,
            nan_run1: 0,
            nan_run2: 0,
            det_ok: true,
            verified: true,
        }];
        let mut r = record();
        r.bench = "batch".into();
        r.batch_rows = vec![BatchRow {
            m: 2,
            tok_s: 133.0,
            per_req_tok_s: 66.5,
            bits_sum: 7,
            argmax: 5,
            n_logits: 128256,
            nan_run1: 0,
            nan_run2: 0,
            det_ok: true,
            verified: false, // nondeterministic / NaN run
        }];
        let out = evaluate_against_baseline(&r, &b, 1.40);
        assert!(!out.passed);
        assert!(out
            .checks
            .iter()
            .any(|c| c.name == "batch[M=2].verified" && c.status == Status::Fail));
    }

    // ---- ab-repro -----------------------------------------------------------

    fn ab(name: &str, checksums: Vec<u64>, identical: bool) -> AbScenario {
        AbScenario {
            name: name.into(),
            checksums,
            identical,
            first_divergence: None,
        }
    }

    #[test]
    fn ab_repro_identical_scenarios_pass_and_divergence_fails() {
        let cs: Vec<u64> = vec![11, 22, 33];
        let mut b = baseline();
        b.bench = "ab-repro".into();
        b.probe_fp = None;
        b.prefill_fp = None;
        b.ab_scenarios = vec![ab("S0", cs.clone(), true), ab("S1", cs.clone(), true)];

        let mut r = record();
        r.bench = "ab-repro".into();
        r.ab_scenarios = vec![ab("S0", cs.clone(), true), ab("S1", cs.clone(), true)];
        let out = evaluate_against_baseline(&r, &b, 1.40);
        assert!(out.passed, "{:#?}", out.checks);

        r.ab_scenarios[1] = ab("S1", vec![11, 99, 33], false);
        let out = evaluate_against_baseline(&r, &b, 1.40);
        assert!(!out.passed);
        assert!(
            out.checks
                .iter()
                .any(|c| c.name == "ab_scenario[S1].checksums"
                    && c.status == Status::Fail
                    && c.detail.contains("at step 2 (1-based,")),
            "{:#?}",
            out.checks
        );
        // the identical flag mismatch also fails
        assert!(out
            .checks
            .iter()
            .any(|c| c.name == "ab_scenario[S1].identical" && c.status == Status::Fail));
    }

    #[test]
    fn ab_repro_missing_scenario_fails_closed() {
        let cs: Vec<u64> = vec![11, 22, 33];
        let mut b = baseline();
        b.bench = "ab-repro".into();
        b.probe_fp = None;
        b.prefill_fp = None;
        b.ab_scenarios = vec![ab("S3", cs, true)];
        let mut r = record();
        r.bench = "ab-repro".into();
        r.ab_scenarios = Vec::new();
        let out = evaluate_against_baseline(&r, &b, 1.40);
        assert!(!out.passed);
        assert!(out
            .checks
            .iter()
            .any(|c| c.name == "ab_scenario[S3]" && c.detail.contains("FAIL-CLOSED")));
    }

    // ---- decode-ops ---------------------------------------------------------

    fn op(name: &str, ok: bool, bits_sum: Option<u64>) -> DecodeOpsArm {
        DecodeOpsArm {
            name: name.into(),
            ok,
            bad: Some(0),
            n: Some(4096),
            bits_sum,
        }
    }

    #[test]
    fn decode_ops_arm_pass_fail_and_missing() {
        let mut b = baseline();
        b.bench = "decode-ops".into();
        b.probe_fp = None;
        b.prefill_fp = None;
        b.decode_ops = vec![
            op("rope table path", true, Some(12345)),
            op("paged attn TC ident", true, None),
        ];

        let mut r = record();
        r.bench = "decode-ops".into();
        r.decode_ops = vec![
            op("rope table path", true, Some(12345)),
            op("paged attn TC ident", true, None),
        ];
        let out = evaluate_against_baseline(&r, &b, 1.40);
        assert!(out.passed, "{:#?}", out.checks);

        // a silently-drifted-but-in-band arm fails on bits_sum
        r.decode_ops[0] = op("rope table path", true, Some(999));
        let out = evaluate_against_baseline(&r, &b, 1.40);
        assert!(!out.passed);
        assert!(out
            .checks
            .iter()
            .any(|c| c.name == "decode_ops[rope table path].bits_sum" && c.status == Status::Fail));

        // an arm that failed its own gate
        r.decode_ops[0] = op("rope table path", false, Some(12345));
        let out = evaluate_against_baseline(&r, &b, 1.40);
        assert!(!out.passed);
        assert!(out
            .checks
            .iter()
            .any(|c| c.name == "decode_ops[rope table path]" && c.status == Status::Fail));

        // a record missing an arm the baseline pins
        r.decode_ops.pop();
        let out = evaluate_against_baseline(&r, &b, 1.40);
        assert!(!out.passed);
        assert!(out.checks.iter().any(
            |c| c.name == "decode_ops[paged attn TC ident]" && c.detail.contains("FAIL-CLOSED")
        ));
    }

    // ---- kv-swap-ab ---------------------------------------------------------

    #[test]
    fn kv_swap_client_hash_exact_or_fail() {
        let arm = |sha: &str, bytes: u64| KvSwapArm {
            client: "c0".into(),
            sha256: sha.into(),
            bytes,
        };
        let mut b = baseline();
        b.bench = "kv-swap-ab".into();
        b.probe_fp = None;
        b.prefill_fp = None;
        b.kv_swap = vec![arm("aaaa1111", 1024)];

        let mut r = record();
        r.bench = "kv-swap-ab".into();
        r.kv_swap = vec![arm("aaaa1111", 1024)];
        let out = evaluate_against_baseline(&r, &b, 1.40);
        assert!(out.passed, "{:#?}", out.checks);

        r.kv_swap = vec![arm("bbbb2222", 2048)];
        let out = evaluate_against_baseline(&r, &b, 1.40);
        assert!(!out.passed);
        assert!(out
            .checks
            .iter()
            .any(|c| c.name == "kv_swap[c0].sha256" && c.status == Status::Fail));

        // a missing client = FAIL-CLOSED, never "skipped"
        r.kv_swap = Vec::new();
        let out = evaluate_against_baseline(&r, &b, 1.40);
        assert!(!out.passed);
        assert!(out
            .checks
            .iter()
            .any(|c| c.name == "kv_swap[c0]" && c.detail.contains("FAIL-CLOSED")));
    }

    #[test]
    fn decode_ops_arms_count_as_pinned_checks() {
        // a decode-ops baseline with arms but no fingerprints is NOT vacuous
        let mut b = baseline();
        b.bench = "decode-ops".into();
        b.probe_fp = None;
        b.prefill_fp = None;
        b.decode_ops = vec![op("rope table path", true, Some(1))];
        assert_eq!(b.pinned_checks(), 1);
        let mut r = record();
        r.bench = "decode-ops".into();
        r.decode_ops = vec![op("rope table path", true, Some(1))];
        let out = evaluate_against_baseline(&r, &b, 1.40);
        assert!(out.join_error.is_none());
        assert!(out.passed, "{:#?}", out.checks);
    }
}
