// ppl-gate-join -- join bench-perplexity arm records into a gate verdict.
// FAIL CLOSED: a missing member of any pairing = FAIL, records that
// disagree on git_sha / model hash / corpus / eval shape are refused.
// Called by scripts/ppl-gate.sh; see ppl_record.rs for the semantics.
//
//   ppl-gate-join --pair 'tempura/cuda:llama/cuda:1.10' \
//                 [--pair ...] record.json...
//
// exit: 0 = PASS, 1 = gate FAIL, 2 = join/usage error

use std::path::PathBuf;
use tempura_bench_gpu::ppl_record::{self, PplRecord};

fn usage() -> ! {
    eprintln!(
        "usage: ppl-gate-join --pair 'engine/device:engine/device:ratio' [--pair ...] <record.json>..."
    );
    std::process::exit(2);
}

fn main() {
    let mut pair_specs: Vec<String> = Vec::new();
    let mut paths: Vec<PathBuf> = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--pair" => match args.next() {
                Some(p) => pair_specs.push(p),
                None => usage(),
            },
            p if p.starts_with('-') => usage(),
            p => paths.push(PathBuf::from(p)),
        }
    }
    if pair_specs.is_empty() || paths.is_empty() {
        usage();
    }
    let mut pairings = Vec::new();
    for spec in &pair_specs {
        match ppl_record::parse_pairing(spec) {
            Ok(p) => pairings.push(p),
            Err(e) => {
                eprintln!("ppl-gate-join: {e}");
                std::process::exit(2);
            }
        }
    }

    let mut records: Vec<PplRecord> = Vec::new();
    for p in &paths {
        let text = match std::fs::read_to_string(p) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("ppl-gate-join: cannot read {}: {e}", p.display());
                std::process::exit(2);
            }
        };
        match serde_json::from_str(&text) {
            Ok(r) => records.push(r),
            Err(e) => {
                eprintln!("ppl-gate-join: bad record {}: {e}", p.display());
                std::process::exit(2);
            }
        }
    }

    let outcome = ppl_record::evaluate(&records, &pairings);

    println!("=== ppl gate join ({} records) ===", records.len());
    for r in &records {
        println!(
            "  {:<14} ppl {:>10.4}  nll {:.4}  chunks {}  nan {}  {:.1}s  bisect-env {}",
            r.arm(),
            r.ppl,
            r.nll,
            r.chunks,
            r.nan_steps,
            r.elapsed_s,
            if r.bisected() { "SET" } else { "clean" },
        );
        if r.device == "npu" {
            // the executed artifact, visible at the join (model_* is the
            // shared GGUF identity; the artifact IS what the npu arm ran)
            println!(
                "      blob: {} (sha256 {})",
                r.artifact_path.as_deref().unwrap_or("<MISSING>"),
                r.artifact_sha256.as_deref().unwrap_or("<MISSING>"),
            );
        }
    }
    if let Some(e) = &outcome.join_error {
        println!("\nJOIN REFUSED: {e}");
    }
    println!("\n--- pairings ---");
    for p in &outcome.pairs {
        let ratio = p
            .ratio
            .map(|v| format!("{v:.4}"))
            .unwrap_or_else(|| "n/a".into());
        println!(
            "  {} / {}: {}  (band {:.4}..{:.4})  {}{}",
            p.a,
            p.b,
            ratio,
            1.0 / p.max_ratio,
            p.max_ratio,
            if p.pass { "PASS" } else { "FAIL" },
            if p.bisected {
                "  [BISECTED ARM -- PASS computed with TEMPURA_* knobs set]"
            } else {
                ""
            },
        );
        for r in &p.reasons {
            println!("      {r}");
        }
    }
    if !outcome.missing_arms.is_empty() {
        println!(
            "\nMISSING ARMS (fail-closed): {}",
            outcome.missing_arms.join(", ")
        );
    }
    // Bisect visibility: every bisected member's env is printed in full so a
    // bisected PASS can never be mistaken for a clean one.
    for r in &records {
        if r.bisected() {
            println!("\n  WARNING: arm {} ran with bisect env:", r.arm());
            for (k, v) in &r.bisect_env {
                println!("    {k}={v}");
            }
        }
    }

    let json = serde_json::to_string_pretty(&outcome).expect("serialize outcome");
    std::fs::write("ppl-gate.json", &json).expect("failed to write ppl-gate.json");
    println!(
        "\n--- Verdict ---\n  {}",
        if outcome.passed { "PASS" } else { "FAIL" }
    );
    println!("  Report written to ppl-gate.json");

    if outcome.join_error.is_some() {
        std::process::exit(1);
    }
    if !outcome.passed {
        std::process::exit(1);
    }
}
