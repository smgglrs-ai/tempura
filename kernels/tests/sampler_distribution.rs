//! E1 (#38): TV-distance-style distributional gates for the full
//! sampling chain -- temperature / top-k / top-p / min-p / typical-p /
//! penalties interplay.
//!
//! Before this file, the chain's only distributional property was the
//! softmax-sums-to-one proptest (kernels/src/sampling.rs); nothing
//! checked WHAT distribution the chain emits. These gates follow the
//! speculative-decode acceptance harness class
//! (`engine/src/speculative.rs::test_stochastic_acceptance_emits_target_
//! distribution`): an analytic f64 reference of the chain's documented
//! semantics, compared against the implementation three ways --
//!
//! * **exact-math** (preferred, deterministic): `CpuSampler::apply`'s
//!   output distribution vs the reference, elementwise, for
//!   hand-designed configs -- one per stage AND the full interplay.
//!   Every decision boundary in every config is asserted to sit
//!   `> MARGIN_FLOOR` away from any threshold/partial sum, so f32-vs-
//!   f64 rounding cannot flip a cutoff (the implementation's sort
//!   order at exact ties is deliberately unspecified).
//! * **many-sample empirical TV distance** with a deterministic bound:
//!   30_000 fixed-seed categorical draws through `apply` +
//!   `sample_token` (and independently through the fused
//!   `sample_from_logits` decode path), TV < 0.02 against the
//!   reference -- the spec-decode harness's bound; measured TV at this
//!   n is ~0.005, so the bound carries ~4x margin and the fixed seeds
//!   make the run deterministic (no flakes).
//! * **margin-gated proptest** over random configs: configs whose
//!   decision boundaries sit within `MARGIN_FLOOR` of a partial sum
//!   are rejected as tie-unspecified, everything else must match the
//!   reference elementwise.
//!
//! The engine's serving order is mirrored exactly: presence/frequency
//! penalties are applied to the RAW logits first (`apply_penalties` --
//! model.rs generate / server engine_task), then the sampler's own
//! chain runs (temperature -> min_p -> typical_p -> top-k -> softmax
//! -> top-p). The repeat-penalty variant the `generate_with_sampler_
//! chain` path uses (a `SamplerChain` of LogitProcessors over the
//! prior tokens) is gated separately.

#![cfg(feature = "cpu")]

use rand::rngs::StdRng;
use rand::SeedableRng;
use tempura_kernels::sampler_chain::{MinPSampler, RepetitionPenalizer, SamplerChain};
use tempura_kernels::sampling::CpuSampler;
use tempura_kernels::{Sampler, SamplingParams};

/// Decision boundaries must sit at least this far from any
/// threshold/partial sum for an exact-math comparison to be meaningful
/// (f32 rounding noise is ~1e-6; the smallest real-bug mass shift is
/// bounded below by the margin itself).
const MARGIN_FLOOR: f64 = 5e-3;

/// The per-element tolerance between the f32 implementation and the f64
/// reference: ~1e-5 of accumulated exp/ln/sum rounding at the test's
/// logit spreads, 10x headroom, 10x tighter than the smallest
/// margin-gated decision shift.
const ELEMENT_TOL: f64 = 1e-4;

// -- the analytic f64 reference ----------------------------------------------
//
// Derived from each stage's DOCUMENTED semantics (llama.cpp-style
// min-p / nucleus / typical filtering), independently of the f32
// implementation loops. Returns (distribution, decision margin) -- the
// margin is the smallest gap between any decision boundary
// (min-p threshold, typical score order / cum sum, top-k boundary,
// top-p partial sum / boundary prob gap) and the value that would flip
// it, so callers can refuse exact-math comparisons on
// tie-unspecified configs.

fn reference_chain(logits: &[f32], params: &SamplingParams, priors: &[u32]) -> (Vec<f64>, f64) {
    let n = logits.len();
    let mut x: Vec<f64> = logits.iter().map(|&v| v as f64).collect();
    let mut margin = f64::INFINITY;

    // Stage 1: presence/frequency penalties (the engine's raw-logit
    // pre-sampling mutation; tokens outside the vocab are no-ops).
    if params.presence_penalty != 0.0 || params.frequency_penalty != 0.0 {
        let mut counts = std::collections::HashMap::new();
        for &t in priors {
            *counts.entry(t).or_insert(0u32) += 1;
        }
        for (&t, &c) in &counts {
            if (t as usize) < n {
                x[t as usize] -=
                    params.frequency_penalty as f64 * c as f64 + params.presence_penalty as f64;
            }
        }
    }

    // Stage 2: temperature (mirrors the implementation's exact
    // condition: scaled only when T != 1.0 AND T > 0.0).
    if params.temperature != 1.0 && params.temperature > 0.0 {
        for v in &mut x {
            *v /= params.temperature as f64;
        }
    }

    // Stage 3: min-p (min_keep = 1, as CpuSampler::apply constructs
    // it): keep tokens with logit >= max + ln(min_p).
    if params.min_p > 0.0 {
        let max = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let thr = max + (params.min_p as f64).ln();
        let keep_count = x.iter().filter(|&&v| v >= thr).count();
        if keep_count >= 1 {
            for v in &mut x {
                margin = margin.min((*v - thr).abs());
                if *v < thr {
                    *v = f64::NEG_INFINITY;
                }
            }
        }
    }

    // Stage 4: typical-p (min_keep = 1): keep the tokens whose
    // information content (-ln p) is closest to the entropy,
    // accumulating in score order until the mass exceeds typical_p.
    if params.typical_p < 1.0 {
        let max = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = x
            .iter()
            .map(|&v| if v.is_finite() { (v - max).exp() } else { 0.0 })
            .collect();
        let sum: f64 = exps.iter().sum();
        let p: Vec<f64> = exps.iter().map(|&e| e / sum).collect();
        let entropy: f64 = -p
            .iter()
            .filter(|&&q| q > 0.0)
            .map(|&q| q * q.ln())
            .sum::<f64>();
        let score = |i: usize| (-p[i].ln() - entropy).abs();
        let mut order: Vec<usize> = (0..n).filter(|&i| p[i] > 0.0).collect();
        order.sort_by(|&a, &b| score(a).partial_cmp(&score(b)).unwrap().then(a.cmp(&b)));
        for w in order.windows(2) {
            margin = margin.min((score(w[1]) - score(w[0])).abs());
        }
        let mut keep = vec![false; n];
        let mut cum = 0.0f64;
        for &i in &order {
            let prev = cum;
            cum += p[i];
            margin = margin
                .min((cum - params.typical_p as f64).abs())
                .min((prev - params.typical_p as f64).abs());
            keep[i] = true;
            if cum > params.typical_p as f64 {
                break;
            }
        }
        for i in 0..n {
            if !keep[i] {
                x[i] = f64::NEG_INFINITY;
            }
        }
    }

    // Stage 5: top-k + softmax over the k surviving candidates
    // (skipping -inf, zeros elsewhere -- same as the implementation).
    let k = params.top_k.min(n);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| x[b].partial_cmp(&x[a]).unwrap().then(a.cmp(&b)));
    if order.len() > k && x[order[k - 1]].is_finite() && x[order[k]].is_finite() {
        margin = margin.min((x[order[k - 1]] - x[order[k]]).abs());
    }
    let mut p = vec![0.0f64; n];
    let mut sum = 0.0f64;
    if !order.is_empty() {
        let max = x[order[0]];
        for &i in &order[..k] {
            if !x[i].is_finite() {
                continue;
            }
            let e = (x[i] - max).exp();
            p[i] = e;
            sum += e;
        }
    }
    if sum > 0.0 {
        for q in &mut p {
            *q /= sum;
        }
    }

    // Stage 6: top-p (nucleus): keep the smallest descending-probability
    // prefix whose cumulative mass reaches top_p, renormalized.
    if params.top_p < 1.0 {
        let mut so: Vec<usize> = (0..n).filter(|&i| p[i] > 0.0).collect();
        so.sort_by(|&a, &b| p[b].partial_cmp(&p[a]).unwrap().then(a.cmp(&b)));
        let mut cum = 0.0f64;
        let mut cutoff = so.len();
        for (r, &i) in so.iter().enumerate() {
            let prev = cum;
            cum += p[i];
            margin = margin
                .min((cum - params.top_p as f64).abs())
                .min((prev - params.top_p as f64).abs());
            if cum >= params.top_p as f64 {
                cutoff = r + 1;
                // A probability tie straddling the cutoff makes the kept
                // SET order-dependent (the implementation's sort is
                // unstable); gate that away too.
                if r + 1 < so.len() {
                    margin = margin.min((p[i] - p[so[r + 1]]).abs());
                }
                break;
            }
        }
        let keep: std::collections::HashSet<usize> = so[..cutoff].iter().copied().collect();
        let new_sum: f64 = so[..cutoff].iter().map(|&i| p[i]).sum();
        if new_sum > 0.0 {
            for (i, q) in p.iter_mut().enumerate() {
                if keep.contains(&i) {
                    *q /= new_sum;
                } else {
                    *q = 0.0;
                }
            }
        }
    }

    (p, margin)
}

fn tv_distance(hist: &[u64], trials: u64, reference: &[f64]) -> f64 {
    hist.iter()
        .zip(reference)
        .map(|(&o, &p)| (o as f64 / trials as f64 - p).abs())
        .sum::<f64>()
        / 2.0
}

fn params(
    temperature: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    typical_p: f32,
    presence_penalty: f32,
    frequency_penalty: f32,
) -> SamplingParams {
    SamplingParams {
        temperature,
        top_k,
        top_p,
        min_p,
        typical_p,
        presence_penalty,
        frequency_penalty,
        ..SamplingParams::default()
    }
}

// -- exact-math: the chain's output distribution per stage and full ----------

#[test]
fn chain_distribution_matches_analytic_reference() {
    let base = [2.0f32, 1.0, 0.5, 0.0, -0.5, -1.0, -2.0, -4.0];

    // One case per stage (later stages disabled), then the interplay.
    // Every case's decision margins were verified > MARGIN_FLOOR at
    // design time; the assert below re-checks so future edits to the
    // case table fail loudly instead of comparing across an
    // order-unspecified tie.
    let cases: &[(&str, &[f32], SamplingParams, &[u32])] = &[
        (
            "temperature only",
            &base,
            params(0.7, 8, 1.0, 0.0, 1.0, 0.0, 0.0),
            &[],
        ),
        (
            "min_p only",
            &base,
            params(1.0, 8, 1.0, 0.1, 1.0, 0.0, 0.0),
            &[],
        ),
        (
            "top_k only",
            &base,
            params(1.0, 3, 1.0, 0.0, 1.0, 0.0, 0.0),
            &[],
        ),
        (
            "top_p only",
            &base,
            params(1.0, 8, 0.6, 0.0, 1.0, 0.0, 0.0),
            &[],
        ),
        (
            "typical_p only",
            &base,
            params(1.0, 8, 1.0, 0.0, 0.75, 0.0, 0.0),
            &[],
        ),
        (
            "penalties only",
            &base,
            params(1.0, 8, 1.0, 0.0, 1.0, 1.5, 0.4),
            &[0, 0, 2],
        ),
        (
            "full chain (temp+min_p+top_k+top_p+penalties)",
            &base,
            params(0.8, 5, 0.95, 0.05, 1.0, 1.0, 0.3),
            &[0, 2, 2],
        ),
        (
            "full chain + typical_p",
            &base,
            params(1.2, 6, 0.9, 0.02, 0.85, 0.8, 0.0),
            &[3],
        ),
    ];

    for (name, logits, params, priors) in cases {
        let (reference, margin) = reference_chain(logits, params, priors);
        assert!(
            margin > MARGIN_FLOOR,
            "case {name}: decision margin {margin:.6} below the exact-math floor -- \
             the config straddles an order-unspecified tie"
        );

        // Engine serving order: penalties on the raw logits, then the
        // sampler chain.
        let mut penalized = logits.to_vec();
        params.apply_penalties(&mut penalized, priors);
        let mut out = vec![0.0f32; logits.len()];
        CpuSampler
            .apply(&penalized, &mut out, params)
            .expect("apply must succeed");

        for (i, (&got, &want)) in out.iter().zip(reference.iter()).enumerate() {
            assert!(
                (got as f64 - want).abs() < ELEMENT_TOL,
                "case {name}: token {i}: impl {got:.6} vs analytic {want:.6}"
            );
            assert_eq!(
                got > 0.0,
                want > 0.0,
                "case {name}: token {i} support mismatch (impl {got}, analytic {want})"
            );
        }
        let sum: f32 = out.iter().sum();
        assert!((sum - 1.0).abs() < 1e-4, "case {name}: probs sum {sum}");
    }
}

/// The `generate_with_sampler_chain` engine path: a `SamplerChain` of
/// LogitProcessors (here repetition penalty + min-p, the canonical
/// pairing) runs over the prior tokens BEFORE the plain softmax --
/// gated distributionally against an f64 model of the same chain.
#[test]
fn sampler_chain_distribution_matches_analytic_reference() {
    let logits = [2.0f32, 1.0, 0.5, 0.0, -0.5, -1.0, -2.0, -4.0];
    let priors = [0u32, 1, 1, 5, 0];
    let penalty = 1.7f32;
    let last_n = 3usize;
    let min_p = 0.1f32;
    let n = logits.len();

    // Reference (f64): repetition penalty over the last_n window
    // (positive logits divided, non-positive multiplied), then min-p,
    // then softmax.
    let mut x: Vec<f64> = logits.iter().map(|&v| v as f64).collect();
    let window = &priors[priors.len().saturating_sub(last_n)..];
    let mut seen = std::collections::HashSet::new();
    for &t in window {
        seen.insert(t);
    }
    for &t in &seen {
        let i = t as usize;
        if i < n {
            if x[i] <= 0.0 {
                x[i] *= penalty as f64;
            } else {
                x[i] /= penalty as f64;
            }
        }
    }
    let max = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let thr = max + (min_p as f64).ln();
    let mut margin = f64::INFINITY;
    for v in &mut x {
        margin = margin.min((*v - thr).abs());
        if *v < thr {
            *v = f64::NEG_INFINITY;
        }
    }
    assert!(margin > MARGIN_FLOOR, "chain case margin {margin:.6}");
    let exps: Vec<f64> = x
        .iter()
        .map(|&v| if v.is_finite() { (v - max).exp() } else { 0.0 })
        .collect();
    let sum: f64 = exps.iter().sum();
    let reference: Vec<f64> = exps.iter().map(|&e| e / sum).collect();

    // Implementation: the chain, then the plain softmax via apply
    // (all params filters off).
    let mut chain = SamplerChain::new();
    chain.push(Box::new(RepetitionPenalizer { penalty, last_n }));
    chain.push(Box::new(MinPSampler { min_p, min_keep: 1 }));
    let mut penalized = logits.to_vec();
    chain.apply_all(&mut penalized, &priors);
    let mut out = vec![0.0f32; n];
    CpuSampler
        .apply(&penalized, &mut out, &SamplingParams::default())
        .expect("apply must succeed");

    for (i, (&got, &want)) in out.iter().zip(reference.iter()).enumerate() {
        assert!(
            (got as f64 - want).abs() < ELEMENT_TOL,
            "chain case: token {i}: impl {got:.6} vs analytic {want:.6}"
        );
    }
}

// -- empirical TV distance: the full chain as a sampling law -----------------

/// The spec-decode harness's gate shape: 30_000 fixed-seed draws, TV
/// distance against the analytic reference, bound 0.02 (measured
/// ~0.005 at this n; the seeds make every run identical).
#[test]
fn full_chain_emits_analytic_distribution_tv() {
    let logits = [2.0f32, 1.0, 0.5, 0.0, -0.5, -1.0, -2.0, -4.0];
    let priors = [0u32, 2, 2];
    let params = params(0.8, 5, 0.95, 0.05, 1.0, 1.0, 0.3);

    let (reference, margin) = reference_chain(&logits, &params, &priors);
    assert!(margin > MARGIN_FLOOR);

    let mut penalized = logits.to_vec();
    params.apply_penalties(&mut penalized, &priors);

    let trials = 30_000u64;

    // Full path: apply once, then categorical draws from the result.
    let mut probs = vec![0.0f32; logits.len()];
    CpuSampler
        .apply(&penalized, &mut probs, &params)
        .expect("apply must succeed");
    let mut hist = vec![0u64; logits.len()];
    let mut rng = StdRng::seed_from_u64(0x5EED_0001);
    for _ in 0..trials {
        let t = CpuSampler.sample_token(&probs, Some(&mut rng)) as usize;
        hist[t] += 1;
    }
    let tv_full = tv_distance(&hist, trials, &reference);
    eprintln!("sampler TV (full path) = {tv_full:.4} over {trials} draws");
    assert!(tv_full < 0.02, "full path TV={tv_full:.4} vs analytic");

    // Fused decode path (server order: penalties, then the fused
    // sample): must emit the SAME law.
    let mut hist = vec![0u64; logits.len()];
    let mut rng = StdRng::seed_from_u64(0x5EED_0002);
    for _ in 0..trials {
        let t = CpuSampler
            .sample_from_logits(&penalized, &params, Some(&mut rng))
            .expect("fused path covers this config") as usize;
        hist[t] += 1;
    }
    let tv_fused = tv_distance(&hist, trials, &reference);
    eprintln!("sampler TV (fused path) = {tv_fused:.4} over {trials} draws");
    assert!(tv_fused < 0.02, "fused path TV={tv_fused:.4} vs analytic");
}

// -- randomized, margin-gated ------------------------------------------------

mod prop_tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        /// Random chain configs must reproduce the analytic reference
        /// elementwise. Configs whose decision boundaries sit within
        /// MARGIN_FLOOR of a threshold/partial sum are REJECTED
        /// (prop_assume) as tie-unspecified -- the implementation's
        /// unstable sorts make those configs legitimately
        /// order-dependent, and pinning one order would be a false gate.
        #[test]
        fn prop_chain_distribution_matches_reference(
            logits in prop::collection::vec(-10.0f32..10.0f32, 6..17),
            temperature in 0.5f32..2.0,
            top_k in 1usize..16,
            top_p in 0.5f32..0.99,
            min_p in proptest::option::of(0.01f32..0.3),
            typical_p in proptest::option::of(0.6f32..0.95),
            presence in 0.0f32..2.0,
            frequency in 0.0f32..1.0,
            priors in prop::collection::vec(any::<u32>(), 0..8),
        ) {
            let params = SamplingParams {
                temperature,
                top_k,
                top_p,
                min_p: min_p.unwrap_or(0.0),
                typical_p: typical_p.unwrap_or(1.0),
                presence_penalty: presence,
                frequency_penalty: frequency,
                ..SamplingParams::default()
            };
            // Keep prior tokens in range so the penalty stage is
            // actually exercised (out-of-range tokens are documented
            // no-ops; mod keeps the counts meaningful).
            let n = logits.len() as u32;
            let priors: Vec<u32> = priors.iter().map(|&t| t % n).collect();

            let (reference, margin) = reference_chain(&logits, &params, &priors);
            prop_assume!(margin > MARGIN_FLOOR);

            let mut penalized = logits.clone();
            params.apply_penalties(&mut penalized, &priors);
            let mut out = vec![0.0f32; logits.len()];
            CpuSampler.apply(&penalized, &mut out, &params).unwrap();

            for i in 0..logits.len() {
                prop_assert!(
                    (out[i] as f64 - reference[i]).abs() < ELEMENT_TOL,
                    "token {}: impl {:e} vs analytic {:.6}",
                    i, out[i], reference[i]
                );
                prop_assert_eq!(
                    out[i] > 0.0,
                    reference[i] > 0.0,
                    "token {} support mismatch", i
                );
            }
        }
    }
}
