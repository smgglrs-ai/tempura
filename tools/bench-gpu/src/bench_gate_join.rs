// bench-gate-join -- join bench-real-model / bench-batch records against
// recorded baselines and produce a FAIL-CLOSED verdict (the benchport round;
// same runner pattern as ppl-gate-join).
//
// BAND POLICY (see bench_record.rs): fingerprints/argmax/NaN/det are
// EXACT-OR-FAIL (deterministic by design); tok/s are INFORMATIONAL --
// outside the --warn-ratio band they WARN and the gate still passes (box
// load moves speeds; correctness is carried by the fingerprints).  A
// baseline pinning no fingerprint is refused (the vacuous-PASS lesson).
//
//   bench-gate-join --baseline real-model.json --baseline batch.json \
//                  [--warn-ratio 1.40] <record.json>...
//
// exit: 0 = PASS (warnings allowed), 1 = gate FAIL, 2 = usage/parse error

use std::path::PathBuf;
use tempura_bench_gpu::bench_record::{self, BenchRecord, Status};

fn usage() -> ! {
    eprintln!(
        "usage: bench-gate-join --baseline <baseline.json> [--baseline ...] \
         [--warn-ratio 1.40] <record.json>..."
    );
    std::process::exit(2);
}

fn load_record(path: &PathBuf, what: &str) -> BenchRecord {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!(
                "bench-gate-join: cannot read {what} {}: {e}",
                path.display()
            );
            std::process::exit(2);
        }
    };
    match serde_json::from_str(&text) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("bench-gate-join: bad {what} {}: {e}", path.display());
            std::process::exit(2);
        }
    }
}

#[derive(serde::Serialize)]
struct ArmOutcome {
    record: String,
    bench: String,
    passed: bool,
    join_error: Option<String>,
    bisected: bool,
    n_fail: usize,
    n_warn: usize,
    n_pass: usize,
}

fn main() {
    let mut baseline_paths: Vec<PathBuf> = Vec::new();
    let mut record_paths: Vec<PathBuf> = Vec::new();
    let mut warn_ratio: f64 = 1.40;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--baseline" => match args.next() {
                Some(p) => baseline_paths.push(PathBuf::from(p)),
                None => usage(),
            },
            "--warn-ratio" => match args.next().and_then(|s| s.parse::<f64>().ok()) {
                Some(r) if r >= 1.0 => warn_ratio = r,
                _ => {
                    eprintln!("bench-gate-join: --warn-ratio must be >= 1.0");
                    std::process::exit(2);
                }
            },
            p if p.starts_with('-') => usage(),
            p => record_paths.push(PathBuf::from(p)),
        }
    }
    if baseline_paths.is_empty() || record_paths.is_empty() {
        usage();
    }

    let baselines: Vec<(PathBuf, BenchRecord)> = baseline_paths
        .iter()
        .map(|p| (p.clone(), load_record(p, "baseline")))
        .collect();
    let records: Vec<(PathBuf, BenchRecord)> = record_paths
        .iter()
        .map(|p| (p.clone(), load_record(p, "record")))
        .collect();

    println!(
        "=== bench gate join ({} records vs {} baselines, tok/s band {:.2}) ===",
        records.len(),
        baselines.len(),
        warn_ratio
    );

    let mut arms: Vec<ArmOutcome> = Vec::new();
    let mut any_refused = false;
    for (rpath, record) in &records {
        println!(
            "\n--- {} (bench {}, model_sha256 {}..{}, bisect-env {}) ---",
            rpath.display(),
            record.bench,
            &record.model_sha256[..8.min(record.model_sha256.len())],
            &record.model_sha256[record.model_sha256.len().saturating_sub(8)..],
            if record.bisected() { "SET" } else { "clean" },
        );
        let base = baselines.iter().find(|(_, b)| b.bench == record.bench);
        let outcome = match base {
            Some((_, b)) => bench_record::evaluate_against_baseline(record, b, warn_ratio),
            // FAIL CLOSED: a record with no baseline for its bench kind
            None => {
                let names: Vec<String> = baselines
                    .iter()
                    .map(|(p, _)| p.display().to_string())
                    .collect();
                bench_record::BenchGateOutcome {
                    passed: false,
                    join_error: Some(format!(
                        "no baseline covers bench '{}' (have: {}) -- FAIL-CLOSED",
                        record.bench,
                        names.join(", ")
                    )),
                    checks: Vec::new(),
                    bisected: record.bisected(),
                }
            }
        };
        let mut n_fail = 0;
        let mut n_warn = 0;
        let mut n_pass = 0;
        for c in &outcome.checks {
            let tag = match c.status {
                Status::Pass => {
                    n_pass += 1;
                    "PASS"
                }
                Status::Warn => {
                    n_warn += 1;
                    "WARN"
                }
                Status::Fail => {
                    n_fail += 1;
                    "FAIL"
                }
            };
            println!("  [{tag:^4}] {}: {}", c.name, c.detail);
        }
        if let Some(e) = &outcome.join_error {
            println!("  REFUSED: {e}");
            any_refused = true;
        }
        if outcome.bisected {
            println!(
                "  WARNING: record ran with bisect env (a PASS on this record is a BISECTED PASS):"
            );
            for (k, v) in &record.bisect_env {
                println!("    {k}={v}");
            }
        }
        println!(
            "  verdict: {}  ({n_pass} pass, {n_warn} warn, {n_fail} fail)",
            if outcome.passed { "PASS" } else { "FAIL" }
        );
        arms.push(ArmOutcome {
            record: rpath.display().to_string(),
            bench: record.bench.clone(),
            passed: outcome.passed,
            join_error: outcome.join_error.clone(),
            bisected: outcome.bisected,
            n_fail,
            n_warn,
            n_pass,
        });
    }

    // FAIL CLOSED on uncovered baselines: a --baseline whose bench kind has
    // no record in the set pins nothing this run -- the vacuous-PASS class.
    let mut uncovered: Vec<String> = Vec::new();
    for (bpath, b) in &baselines {
        if !records.iter().any(|(_, r)| r.bench == b.bench) {
            uncovered.push(format!("{} (bench {})", bpath.display(), b.bench));
        }
    }
    let all_passed = arms.iter().all(|a| a.passed) && uncovered.is_empty();
    if !uncovered.is_empty() {
        println!(
            "\nUNCOVERED BASELINES (fail-closed -- pins nothing this run): {}",
            uncovered.join(", ")
        );
    }
    let summary = serde_json::json!({
        "warn_ratio": warn_ratio,
        "passed": all_passed,
        "arms": arms,
    });
    std::fs::write(
        "bench-gate.json",
        serde_json::to_string_pretty(&summary).expect("serialize outcome"),
    )
    .expect("failed to write bench-gate.json");

    println!("\n--- Verdict ---");
    println!("  {}", if all_passed { "PASS" } else { "FAIL" });
    println!("  Report written to bench-gate.json");

    if any_refused || !all_passed {
        std::process::exit(1);
    }
}
