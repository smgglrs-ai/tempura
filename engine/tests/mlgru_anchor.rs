//! The MLGRU (matmulfree) anchor gates — tempura#62 rung T1 (M3).
//!
//! The fixtures are the dashi M2 artifacts of record: the sha-verified
//! tinymlm anchor exports (553,600 params; dashi #4
//! issuecomment-8290275000), committed here so the loader gates are
//! self-contained in CI. Both flavors carry the SAME trained codes:
//! stage-1 (f32) holds trit·f32(scale), stage-2 (tq2_0) holds the
//! packed codes + f16 scales — they differ by exactly one fp16
//! rounding of the per-tensor absmean, which is the seam this band
//! measures. The two-engine bridge oracle (dashi's forward vs this
//! one) lives in dashi-exp (`tinymlm_oracle`, the serve-oracle
//! feature); these tests gate the tempura half on its own.

use std::path::Path;

use tempura_engine::config::Architecture;
use tempura_engine::mlgru::MlgruModel;
use tempura_engine::model::InferenceModel;
use tempura_engine::session::InferenceSession;
use tempura_engine::trace::TraceLevel;

const F32_SHA: &str = "52b59e4b668cee642f509a97ee66440e438e924f3e613d61fb40fe16f505ccd0";
const TQ2_SHA: &str = "7b6516c720205296b2f37c063a33c19477e0205e2bf4748ef48eb30df10bd75a";

fn fixture(name: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/mlgru-fixtures")
        .join(name)
}

fn sha256_file(path: &Path) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(std::fs::read(path).unwrap());
    format!("{:x}", h.finalize())
}

/// The fixtures ARE the oracle inputs — corruption fails closed before
/// any gate runs (a vacuous pass over garbage bytes is worse than a
/// FAIL).
#[test]
fn mlgru_fixture_integrity() {
    assert_eq!(
        sha256_file(&fixture("tinymlm-anchor-f32.gguf")).as_str(),
        F32_SHA,
        "the f32 fixture drifted from the M2 artifact of record"
    );
    assert_eq!(
        sha256_file(&fixture("tinymlm-anchor-tq2_0.gguf")).as_str(),
        TQ2_SHA,
        "the tq2_0 fixture drifted from the M2 artifact of record"
    );
}

fn load_f32() -> MlgruModel {
    MlgruModel::from_gguf(&fixture("tinymlm-anchor-f32.gguf")).expect("the f32 anchor must load")
}
fn load_tq2() -> MlgruModel {
    MlgruModel::from_gguf(&fixture("tinymlm-anchor-tq2_0.gguf"))
        .expect("the tq2_0 anchor must load")
}

/// The M2 contract, end to end: the arch arm (never the Llama
/// fallthrough), the dims, the one-EPS rule, the initial-state key.
#[test]
fn mlgru_loader_contract() {
    for name in ["tinymlm-anchor-f32.gguf", "tinymlm-anchor-tq2_0.gguf"] {
        let model = MlgruModel::from_gguf(&fixture(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        let cfg = model.config();
        assert_eq!(cfg.architecture, Architecture::MatmulFree);
        assert_ne!(cfg.architecture, Architecture::Llama);
        assert_eq!(cfg.hidden_size, 128);
        assert_eq!(cfg.intermediate_size, 512);
        assert_eq!(cfg.num_layers, 2);
        assert_eq!(cfg.vocab_size, 98);
        assert_eq!(cfg.max_seq_len, 8);
        assert_eq!(cfg.layer_norm_eps, 1e-6);
        assert!(cfg.rope_dim.is_none());
        // The session carries the state carrier, not a live KV.
        let session = InferenceSession::new(cfg, TraceLevel::Off, 42);
        assert!(session.mlgru_state.is_some());
        assert_eq!(session.mlgru_state.as_ref().unwrap().num_layers(), 2);
        assert_eq!(session.mlgru_state.as_ref().unwrap().dim(), 128);
        // State ≠ KV: probe hits must degrade to full re-prefill.
        assert!(!model.prefix_cache_eligible());
    }
}

/// Deterministic, finite, in-vocab: the forward's plumbing gate.
#[test]
fn mlgru_forward_deterministic() {
    let model = load_f32();
    let cfg = model.config().clone();
    let tokens: Vec<u32> = vec![3, 17, 97, 42, 0, 1, 2, 3];
    let mut a = InferenceSession::new(&cfg, TraceLevel::Off, 1);
    let mut b = InferenceSession::new(&cfg, TraceLevel::Off, 2);
    let la = model.forward(&mut a, &tokens);
    let lb = model.forward(&mut b, &tokens);
    assert_eq!(la.len(), 98);
    assert!(la.iter().all(|x| x.is_finite()));
    // Bit-identical across sessions (temperature/sampling is not in the
    // forward; the state seeds identically).
    assert_eq!(la, lb);
}

/// The session shape: the state carrier composes across forward
/// chunks. Chunked [a,b,c] then [d] must equal the one-shot [a,b,c,d]
/// — logits AND the carried state. This pins the position-0 reset
/// semantics (h_{-1} = 0) and the cross-chunk carry together.
#[test]
fn mlgru_state_carries_across_chunks() {
    let model = load_f32();
    let cfg = model.config().clone();
    let seq: Vec<u32> = vec![5, 9, 97, 33];
    let seq2: Vec<u32> = vec![5, 9, 97, 33, 61];

    let mut one_shot = InferenceSession::new(&cfg, TraceLevel::Off, 1);
    let logits_one = model.forward(&mut one_shot, &seq2);

    let mut chunked = InferenceSession::new(&cfg, TraceLevel::Off, 1);
    let first = model.forward(&mut chunked, &seq2[..4]);
    assert_eq!(chunked.position, 4);
    let second = model.forward(&mut chunked, &seq2[4..]);
    assert_eq!(chunked.position, 5);

    assert_eq!(logits_one.len(), second.len());
    let max_diff = logits_one
        .iter()
        .zip(&second)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff <= 1e-5,
        "chunked carry diverged from one-shot: max |Δ| {max_diff}"
    );
    // The state after the chunked walk equals the one-shot walk's.
    for l in 0..cfg.num_layers {
        assert_eq!(
            one_shot.mlgru_state.as_ref().unwrap().state(l),
            chunked.mlgru_state.as_ref().unwrap().state(l),
            "layer {l} state diverged between chunked and one-shot"
        );
    }
    // First-chunk logits are the same in both walks (prefix invariance).
    let mut prefix = InferenceSession::new(&cfg, TraceLevel::Off, 1);
    let lp = model.forward(&mut prefix, &seq2[..4]);
    assert_eq!(first, lp);

    // A FRESH session resets the state (position 0 re-seeds h_{-1} = 0):
    // re-running the same prompt must reproduce the same logits.
    let mut fresh = InferenceSession::new(&cfg, TraceLevel::Off, 1);
    let again = model.forward(&mut fresh, &seq2);
    assert_eq!(logits_one, again);
}

/// The stage-1/stage-2 flavor pair: the two files carry the SAME codes;
/// they differ by exactly the one fp16 rounding of the per-tensor
/// absmean scale. The measured band is the fp16-scale seam — asserted
/// against a bound that a broken packing (wrong block geometry, wrong
/// scale, transposed rows) blows by orders of magnitude.
#[test]
fn mlgru_flavor_band_fp16_scale_seam() {
    let f32_model = load_f32();
    let tq2_model = load_tq2();
    let cfg = f32_model.config().clone();
    let probes: Vec<Vec<u32>> = vec![
        vec![1, 2, 97],
        vec![50, 51, 97],
        vec![96, 96, 97],
        vec![0, 0, 97],
        vec![13, 29, 97],
    ];
    let mut max_abs = 0.0f32;
    let mut sum_abs = 0.0f64;
    let mut n = 0usize;
    let mut agree = 0usize;
    for p in &probes {
        let mut s1 = InferenceSession::new(&cfg, TraceLevel::Off, 1);
        let mut s2 = InferenceSession::new(&cfg, TraceLevel::Off, 1);
        let l1 = f32_model.forward(&mut s1, p);
        let l2 = tq2_model.forward(&mut s2, p);
        let a1 = l1
            .iter()
            .enumerate()
            .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
            .unwrap()
            .0;
        let a2 = l2
            .iter()
            .enumerate()
            .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
            .unwrap()
            .0;
        if a1 == a2 {
            agree += 1;
        }
        for (x, y) in l1.iter().zip(&l2) {
            let d = (x - y).abs();
            max_abs = max_abs.max(d);
            sum_abs += d as f64;
            n += 1;
        }
    }
    let mean = sum_abs / n as f64;
    eprintln!(
        "[mlgru] fp16-scale seam: mean |Δlogit| {mean:.6}, max {max_abs:.6}, argmax {agree}/{}",
        probes.len()
    );
    // The recorded stage-2 class is ~3.4e-4 mean; a broken decode lands
    // >= 10x above (the ternary loop's measured classes). Gate at
    // 1e-2 with argmax agreement — fail closed on a packing bug.
    assert!(
        mean < 1e-2,
        "the fp16-scale seam blew the band: mean {mean:.6} max {max_abs:.6}"
    );
    assert_eq!(agree, probes.len(), "argmax flipped inside the seam band");
}

/// Greedy smoke: the plumbing produces in-vocab, deterministic
/// continuations (the anchor is 200 steps into an open basin —
/// coherence is NOT the gate; mechanics are).
#[test]
fn mlgru_greedy_smoke() {
    let model = load_tq2();
    let cfg = model.config().clone();
    let mut session = InferenceSession::new(&cfg, TraceLevel::Off, 7);
    let out = model.generate(&mut session, &[4, 20, 97], 5, &greedy(), None);
    assert_eq!(out.len(), 5);
    assert!(out.iter().all(|&t| (t as usize) < 98));
    let mut session2 = InferenceSession::new(&cfg, TraceLevel::Off, 7);
    let out2 = model.generate(&mut session2, &[4, 20, 97], 5, &greedy(), None);
    assert_eq!(out, out2);
}

fn greedy() -> tempura_kernels::SamplingParams {
    tempura_kernels::SamplingParams {
        temperature: 0.0,
        ..Default::default()
    }
}
