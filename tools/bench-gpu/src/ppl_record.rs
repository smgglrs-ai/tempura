// PplRecord: the structured result record written by each bench-perplexity
// arm (engine x device), plus the FAIL-CLOSED join the ppl gate runs over a
// set of records (scripts/ppl-gate.sh -> ppl-gate-join).
//
// DESIGN (2026-12-07 benchsplit): an arm invocation runs ONLY its arm and
// emits a record -- no verdict printing.  The gate runner joins records,
// computes ratios and decides.  Fail-closed rules (the 2026-12-01 GLU
// vacuous-PASS lesson: comparison-disabled runs printed PASS on a broken
// tree):
//   - a missing member of ANY pairing = FAIL, never a skip
//   - records that disagree on git_sha / model hash / corpus / eval shape
//     are REFUSED (hard error) -- they do not measure the same thing
//   - an npu record that does not name its executed blob
//     (artifact_path/artifact_sha256) is REFUSED -- a vacuous npu arm is
//     worse than absent (#26)
//   - a PASS computed with bisect env set must be VISIBLE as such

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const SCHEMA_VERSION: u32 = 1;

pub const ENGINES: &[&str] = &["tempura", "llama", "vllm"];
/// `vllm` = the external-oracle arm for the W4A16 family (#57): GPTQ/AWQ
/// checkpoints are vLLM's own format surface -- llama.cpp cannot gate
/// them (no AWQ path at all, and its GPTQ path dequantizes through a
/// lossy GGUF detour). scripts/vllm-ppl.py writes this record with the
/// same join key (git sha = the tempura tree under comparison).
/// `npu` = the zeolite-compiled-blob arm (#26): engine tempura only, the
/// Lunar Lake NPU host, the executed artifact named by the record's
/// artifact fields.
pub const DEVICES: &[&str] = &["cpu", "cuda", "npu"];

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct PplRecord {
    pub schema: u32,
    pub git_sha: String,
    pub model_path: String,
    pub model_sha256: String,
    pub engine: String,
    pub device: String,
    pub corpus_path: String,
    pub corpus_sha256: String,
    pub n_ctx: usize,
    pub max_chunks: Option<usize>,
    pub chunk_offset: usize,
    /// summed NLL over scored positions (llama arms: ln(ppl) when the
    /// binary does not print a per-token sum)
    pub nll: f64,
    pub ppl: f64,
    /// scored token count (llama arms may report 0 = unknown)
    pub count: usize,
    pub chunks: usize,
    pub nan_steps: usize,
    pub elapsed_s: f64,
    /// every TEMPURA_* env var that was set -- a PASS computed on a
    /// bisected arm must be visible as such
    pub bisect_env: BTreeMap<String, String>,
    /// engine build identity: llama.cpp checkout sha for engine=llama
    pub engine_version: Option<String>,
    /// RFC3339 UTC
    pub timestamp: String,
    /// The EXECUTED artifact for device=npu: the zeolite-compiled blob the
    /// arm ran (model_* above stay the GGUF identity shared by every arm --
    /// the join's same-model check; these fields make the actual executed
    /// bytes attributable). An npu record without them is REFUSED.
    #[serde(default)]
    pub artifact_path: Option<String>,
    #[serde(default)]
    pub artifact_sha256: Option<String>,
}

/// The identity a set of records must share before they may be compared.
/// Anything else (different model bytes, different corpus, different eval
/// shape, different code) means the numbers do not measure the same thing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JoinKey {
    pub git_sha: String,
    pub model_sha256: String,
    pub corpus_sha256: String,
    pub n_ctx: usize,
    pub max_chunks: Option<usize>,
    pub chunk_offset: usize,
}

impl JoinKey {
    pub fn of(r: &PplRecord) -> JoinKey {
        JoinKey {
            git_sha: r.git_sha.clone(),
            model_sha256: r.model_sha256.clone(),
            corpus_sha256: r.corpus_sha256.clone(),
            n_ctx: r.n_ctx,
            max_chunks: r.max_chunks,
            chunk_offset: r.chunk_offset,
        }
    }
}

impl PplRecord {
    pub fn arm(&self) -> String {
        format!("{}/{}", self.engine, self.device)
    }

    pub fn bisected(&self) -> bool {
        !self.bisect_env.is_empty()
    }
}

/// Refuse to join records that do not share the join key.  Returns Err with
/// a human-readable reason naming the offending records.
pub fn check_joinable(records: &[PplRecord]) -> Result<JoinKey, String> {
    let mut it = records.iter();
    let first = match it.next() {
        Some(r) => r,
        None => return Err("no records to join".to_string()),
    };
    // per-record well-formedness (fail-closed): the npu arm must name the
    // blob it executed -- model_* is the shared GGUF identity, the
    // artifact fields are the executed bytes.
    for r in records {
        if r.device == "npu" {
            match (&r.artifact_path, &r.artifact_sha256) {
                (Some(p), Some(s)) if !p.is_empty() && !s.is_empty() => {}
                _ => {
                    return Err(format!(
                        "refusing to join {}: npu record without artifact_path/artifact_sha256 \
                         (a vacuous npu arm is worse than absent)",
                        r.arm()
                    ))
                }
            }
        }
    }
    let key = JoinKey::of(first);
    for r in it {
        let rk = JoinKey::of(r);
        if rk != key {
            let mut reasons = Vec::new();
            if rk.git_sha != key.git_sha {
                reasons.push(format!("git_sha {} != {}", rk.git_sha, key.git_sha));
            }
            if rk.model_sha256 != key.model_sha256 {
                reasons.push(format!(
                    "model_sha256 {} != {}",
                    rk.model_sha256, key.model_sha256
                ));
            }
            if rk.corpus_sha256 != key.corpus_sha256 {
                reasons.push(format!(
                    "corpus_sha256 {} != {}",
                    rk.corpus_sha256, key.corpus_sha256
                ));
            }
            if rk.n_ctx != key.n_ctx {
                reasons.push(format!("n_ctx {} != {}", rk.n_ctx, key.n_ctx));
            }
            if rk.max_chunks != key.max_chunks {
                reasons.push(format!(
                    "max_chunks {:?} != {:?}",
                    rk.max_chunks, key.max_chunks
                ));
            }
            if rk.chunk_offset != key.chunk_offset {
                reasons.push(format!(
                    "chunk_offset {} != {}",
                    rk.chunk_offset, key.chunk_offset
                ));
            }
            return Err(format!(
                "refusing to join {} vs {}: {}",
                first.arm(),
                r.arm(),
                reasons.join(", ")
            ));
        }
    }
    Ok(key)
}

/// One pairing check: `a` vs `b` must land inside the symmetric ratio band
/// [1/max_ratio, max_ratio].  Parsed from "engine/device:engine/device:1.10".
#[derive(Clone, Debug)]
pub struct Pairing {
    pub a: String,
    pub b: String,
    pub max_ratio: f64,
}

pub fn parse_pairing(spec: &str) -> Result<Pairing, String> {
    let parts: Vec<&str> = spec.split(':').collect();
    if parts.len() != 3 {
        return Err(format!(
            "bad pairing '{spec}' (want engine/device:engine/device:ratio)"
        ));
    }
    for side in [&parts[0], &parts[1]] {
        let ed: Vec<&str> = side.split('/').collect();
        if ed.len() != 2 {
            return Err(format!(
                "bad arm '{side}' in pairing '{spec}' (want engine/device)"
            ));
        }
        if !ENGINES.contains(&ed[0]) {
            return Err(format!("unknown engine '{}' in pairing '{spec}'", ed[0]));
        }
        if !DEVICES.contains(&ed[1]) {
            return Err(format!("unknown device '{}' in pairing '{spec}'", ed[1]));
        }
    }
    let max_ratio: f64 = parts[2]
        .parse()
        .map_err(|_| format!("bad ratio '{}' in pairing '{spec}'", parts[2]))?;
    if !(max_ratio >= 1.0) {
        return Err(format!(
            "ratio '{}' must be >= 1.0 in pairing '{spec}'",
            parts[2]
        ));
    }
    Ok(Pairing {
        a: parts[0].to_string(),
        b: parts[1].to_string(),
        max_ratio,
    })
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PairOutcome {
    pub pairing: String,
    pub a: String,
    pub b: String,
    pub present: bool,
    pub ratio: Option<f64>,
    pub max_ratio: f64,
    pub pass: bool,
    pub reasons: Vec<String>,
    pub bisected: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GateOutcome {
    pub passed: bool,
    pub join_error: Option<String>,
    pub pairs: Vec<PairOutcome>,
    pub missing_arms: Vec<String>,
}

/// Evaluate the pairings over the records.  FAIL CLOSED: a pairing member
/// that has no record makes the whole gate FAIL (never skipped).  NaN steps
/// on a member fail that pair.  Bisected members do not fail the gate but
/// are flagged so a bisected PASS is visible.
pub fn evaluate(records: &[PplRecord], pairings: &[Pairing]) -> GateOutcome {
    // index by arm; duplicates are ambiguous -> treated as missing-fail with
    // a reason
    let mut by_arm: BTreeMap<String, &PplRecord> = BTreeMap::new();
    let mut dup_reasons: Vec<String> = Vec::new();
    for r in records {
        let arm = r.arm();
        if by_arm.contains_key(&arm) {
            dup_reasons.push(format!("duplicate record for arm {arm}"));
        } else {
            by_arm.insert(arm, r);
        }
    }

    let join_error = if records.is_empty() {
        Some("no records to join".to_string())
    } else {
        check_joinable(records).err()
    };

    let mut pairs = Vec::new();
    let mut missing_arms = Vec::new();
    for p in pairings {
        let ra = by_arm.get(&p.a);
        let rb = by_arm.get(&p.b);
        let mut reasons = dup_reasons.clone();
        let (present, ratio, pass) = match (ra, rb) {
            (Some(a), Some(b)) => {
                let ratio = a.ppl / b.ppl;
                let ok = ratio <= p.max_ratio && ratio >= 1.0 / p.max_ratio;
                if !ok {
                    reasons.push(format!(
                        "ratio {:.4} outside band [{:.4}, {:.4}]",
                        ratio,
                        1.0 / p.max_ratio,
                        p.max_ratio
                    ));
                }
                if a.nan_steps > 0 {
                    reasons.push(format!("{} has {} NaN steps", p.a, a.nan_steps));
                }
                if b.nan_steps > 0 {
                    reasons.push(format!("{} has {} NaN steps", p.b, b.nan_steps));
                }
                (true, Some(ratio), reasons.is_empty())
            }
            _ => {
                if ra.is_none() && !missing_arms.contains(&p.a) {
                    missing_arms.push(p.a.clone());
                }
                if rb.is_none() && !missing_arms.contains(&p.b) {
                    missing_arms.push(p.b.clone());
                }
                reasons.push("missing arm (FAIL-CLOSED: never skipped)".to_string());
                (false, None, false)
            }
        };
        let bisected =
            ra.map(|r| r.bisected()).unwrap_or(false) || rb.map(|r| r.bisected()).unwrap_or(false);
        pairs.push(PairOutcome {
            pairing: format!("{}:{}:{:.4}", p.a, p.b, p.max_ratio),
            a: p.a.clone(),
            b: p.b.clone(),
            present,
            ratio,
            max_ratio: p.max_ratio,
            pass,
            reasons,
            bisected,
        });
    }

    let passed = join_error.is_none() && pairs.iter().all(|p| p.pass);
    GateOutcome {
        passed,
        join_error,
        pairs,
        missing_arms,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(engine: &str, device: &str, ppl: f64) -> PplRecord {
        PplRecord {
            schema: SCHEMA_VERSION,
            git_sha: "abc123".into(),
            model_path: "/models/m.gguf".into(),
            model_sha256: "deadbeef".into(),
            engine: engine.into(),
            device: device.into(),
            corpus_path: "/corpus.raw".into(),
            corpus_sha256: "cafe".into(),
            n_ctx: 512,
            max_chunks: Some(32),
            chunk_offset: 0,
            nll: ppl.ln(),
            ppl,
            count: 1000,
            chunks: 32,
            nan_steps: 0,
            elapsed_s: 1.0,
            bisect_env: BTreeMap::new(),
            engine_version: None,
            timestamp: "2026-12-07T00:00:00Z".into(),
            artifact_path: None,
            artifact_sha256: None,
        }
    }

    fn pairs(specs: &[&str]) -> Vec<Pairing> {
        specs.iter().map(|s| parse_pairing(s).unwrap()).collect()
    }

    #[test]
    fn join_refuses_mismatched_model() {
        let mut a = rec("tempura", "cuda", 8.0);
        a.model_sha256 = "other".into();
        let b = rec("tempura", "cpu", 8.0);
        let err = check_joinable(&[a, b]).unwrap_err();
        assert!(err.contains("model_sha256"), "{err}");
    }

    #[test]
    fn join_refuses_mismatched_git_sha() {
        let mut a = rec("tempura", "cuda", 8.0);
        a.git_sha = "def456".into();
        let b = rec("tempura", "cpu", 8.0);
        let err = check_joinable(&[a, b]).unwrap_err();
        assert!(err.contains("git_sha"), "{err}");
    }

    #[test]
    fn join_refuses_mismatched_shape() {
        let mut a = rec("tempura", "cuda", 8.0);
        a.n_ctx = 1024;
        let b = rec("tempura", "cpu", 8.0);
        assert!(check_joinable(&[a, b]).is_err());
    }

    #[test]
    fn join_refuses_empty() {
        assert!(check_joinable(&[]).is_err());
    }

    #[test]
    fn missing_arm_fails_closed() {
        let records = vec![rec("tempura", "cuda", 8.0)];
        let out = evaluate(&records, &pairs(&["tempura/cuda:llama/cuda:1.10"]));
        assert!(!out.passed);
        assert!(out.missing_arms.contains(&"llama/cuda".to_string()));
        assert!(out.pairs[0].reasons[0].contains("FAIL-CLOSED"));
    }

    #[test]
    fn missing_member_of_one_pairing_fails_whole_gate() {
        let records = vec![rec("tempura", "cuda", 8.0), rec("llama", "cuda", 8.0)];
        let out = evaluate(
            &records,
            &pairs(&[
                "tempura/cuda:llama/cuda:1.10",
                "tempura/cpu:tempura/cuda:1.10",
            ]),
        );
        assert!(!out.passed);
        assert!(out.missing_arms.contains(&"tempura/cpu".to_string()));
    }

    #[test]
    fn matching_records_pass_with_ratio() {
        let records = vec![rec("tempura", "cuda", 8.8), rec("llama", "cuda", 8.0)];
        let out = evaluate(&records, &pairs(&["tempura/cuda:llama/cuda:1.10"]));
        assert!(out.passed);
        assert!((out.pairs[0].ratio.unwrap() - 1.1).abs() < 1e-12);
    }

    #[test]
    fn out_of_band_ratio_fails() {
        let records = vec![rec("tempura", "cuda", 9.8), rec("llama", "cuda", 8.0)];
        let out = evaluate(&records, &pairs(&["tempura/cuda:llama/cuda:1.10"]));
        assert!(!out.passed);
        assert!(out.pairs[0]
            .reasons
            .iter()
            .any(|r| r.contains("outside band")));
    }

    #[test]
    fn band_is_symmetric() {
        // a much BETTER ppl is also a fail: something diverged
        let records = vec![rec("tempura", "cuda", 4.0), rec("llama", "cuda", 8.0)];
        let out = evaluate(&records, &pairs(&["tempura/cuda:llama/cuda:1.10"]));
        assert!(!out.passed);
    }

    #[test]
    fn nan_steps_fail_their_pair() {
        let mut a = rec("tempura", "cuda", 8.0);
        a.nan_steps = 3;
        let b = rec("llama", "cuda", 8.0);
        let out = evaluate(&[a, b], &pairs(&["tempura/cuda:llama/cuda:1.10"]));
        assert!(!out.passed);
        assert!(out.pairs[0].reasons.iter().any(|r| r.contains("NaN steps")));
    }

    #[test]
    fn join_key_mismatch_is_a_hard_error() {
        let mut a = rec("tempura", "cuda", 8.0);
        a.corpus_sha256 = "different".into();
        let b = rec("llama", "cuda", 8.0);
        let out = evaluate(&[a, b], &pairs(&["tempura/cuda:llama/cuda:1.10"]));
        assert!(!out.passed);
        assert!(out
            .join_error
            .as_deref()
            .unwrap_or("")
            .contains("corpus_sha256"));
    }

    #[test]
    fn bisected_arm_is_flagged_but_not_failed() {
        let mut a = rec("tempura", "cuda", 8.0);
        a.bisect_env.insert("TEMPURA_NO_TC_ATTN".into(), "1".into());
        let b = rec("llama", "cuda", 8.0);
        let out = evaluate(&[a, b], &pairs(&["tempura/cuda:llama/cuda:1.10"]));
        assert!(out.passed);
        assert!(out.pairs[0].bisected);
    }

    #[test]
    fn duplicate_records_are_rejected() {
        let records = vec![
            rec("tempura", "cuda", 8.0),
            rec("tempura", "cuda", 8.1),
            rec("llama", "cuda", 8.0),
        ];
        let out = evaluate(&records, &pairs(&["tempura/cuda:llama/cuda:1.10"]));
        assert!(!out.passed);
        assert!(out.pairs[0].reasons.iter().any(|r| r.contains("duplicate")));
    }

    #[test]
    fn parse_pairing_rejects_garbage() {
        assert!(parse_pairing("tempura/cuda:llama/cuda").is_err());
        assert!(parse_pairing("tempura/cuda:llama/cuda:0.5").is_err());
        assert!(parse_pairing("tempura/fpga:llama/cuda:1.1").is_err());
        assert!(parse_pairing("tempura/npu:llama/cpu:1.1").is_ok());
    }

    #[test]
    fn npu_record_without_artifact_is_refused() {
        let records = vec![rec("tempura", "npu", 8.0), rec("tempura", "cpu", 8.0)];
        let out = evaluate(&records, &pairs(&["tempura/npu:tempura/cpu:1.10"]));
        assert!(!out.passed);
        assert!(out.join_error.as_deref().unwrap_or("").contains("artifact"));
    }

    #[test]
    fn npu_record_with_artifact_joins() {
        let mut a = rec("tempura", "npu", 8.0);
        a.artifact_path = Some("/blobs/qwen-genai.blob".into());
        a.artifact_sha256 = Some("9ad746749e".into());
        let b = rec("tempura", "cpu", 8.0);
        let out = evaluate(&[a, b], &pairs(&["tempura/npu:tempura/cpu:1.10"]));
        assert!(out.passed);
        assert!(out.pairs[0].ratio.unwrap().abs() - 1.0 < 1e-12);
    }

    #[test]
    fn old_records_without_artifact_fields_still_parse() {
        // records written before #26 carry no artifact fields; serde
        // defaults keep them joinable (the npu rule is per-device)
        let legacy = r#"{
            "schema": 1, "git_sha": "abc", "model_path": "/m.gguf",
            "model_sha256": "d", "engine": "tempura", "device": "cuda",
            "corpus_path": "/c.raw", "corpus_sha256": "c", "n_ctx": 512,
            "max_chunks": 32, "chunk_offset": 0, "nll": 2.0, "ppl": 8.0,
            "count": 1000, "chunks": 32, "nan_steps": 0, "elapsed_s": 1.0,
            "bisect_env": {}, "engine_version": null,
            "timestamp": "2026-12-07T00:00:00Z"
        }"#;
        let r: PplRecord = serde_json::from_str(legacy).expect("legacy record parses");
        assert_eq!(r.device, "cuda");
        assert!(r.artifact_path.is_none());
    }
}
