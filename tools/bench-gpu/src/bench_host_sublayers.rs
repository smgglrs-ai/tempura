// bench-host-sublayers -- CPU-only timing of the hybrid host-bridge sublayers.
//
// Motivation (2026-12-01, GB10 q2-gpu perf hunt): nsys on the Bonsai 4B
// prefill showed ~3.2s of GPU kernel time per 128-token forward against a
// 12.8s wall -- ~9.6s/forward is spent OUTSIDE kernels. The host-bridged
// attention sublayers (attn_sublayer: RMSNorm + Q/K/V/O qmm over mmap
// Q2_0 weights + CPU attention + the prism.hadamard folded-basis prepare
// inside qmm) are the prime suspect. This bench measures them in
// isolation, with NO CUDA initialization at all (safe to run while the
// GPU is otherwise occupied).
//
// Run:
//   cargo run -p tempura-bench-gpu --release --bin bench-host-sublayers -- /path/model.gguf

use std::path::Path;
use std::time::Instant;
use tempura_engine::config::LayerKind;
use tempura_engine::deltanet_host::attn_sublayer;
use tempura_engine::gguf_loader::GgufLoader;
use tempura_engine::session::InferenceSession;
use tempura_engine::trace::TraceLevel;

fn main() {
    let model_path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "/home/fdupont/.cache/tempura/models/bitnet-2b-4t-tl2.gguf".to_string());
    println!("bench-host-sublayers (CPU only, no CUDA): {model_path}");

    let loader =
        GgufLoader::from_file_quantized(Path::new(&model_path)).expect("failed to open GGUF");
    let config = loader.config.clone();
    let qw = loader.to_quantized_weights();
    println!(
        "  {} layers, h={}, attention layers: {}",
        config.num_layers,
        config.hidden_size,
        config
            .layer_kinds
            .as_ref()
            .map(|k| k.iter().filter(|k| **k == LayerKind::Attention).count())
            .unwrap_or(0)
    );

    let attn_layers: Vec<usize> = (0..config.num_layers)
        .filter(|&l| config.layer_kinds.as_ref().unwrap()[l] == LayerKind::Attention)
        .collect();
    assert!(!attn_layers.is_empty(), "no attention layers (not hybrid?)");

    let h = config.hidden_size;

    // ---- decode shape (m=1) ----------------------------------------------
    {
        let mut session = InferenceSession::new(&config, TraceLevel::Off, 0);
        let steps = 64usize;
        let mut sub_out = vec![0.0f32; h];
        let hidden = vec![0.01f32; h];
        // warmup
        for &l in &attn_layers {
            attn_sublayer(
                &qw,
                &config,
                l,
                &hidden,
                1,
                &[0],
                &mut session,
                &mut sub_out,
            );
        }
        let mut per_layer: Vec<(usize, f64)> = Vec::new();
        let t0 = Instant::now();
        for step in 0..steps {
            let pos = (step + 1) as u32;
            for &l in &attn_layers {
                let tl = Instant::now();
                attn_sublayer(
                    &qw,
                    &config,
                    l,
                    &hidden,
                    1,
                    &[pos],
                    &mut session,
                    &mut sub_out,
                );
                per_layer.push((l, tl.elapsed().as_secs_f64() * 1e3));
            }
        }
        let total = t0.elapsed().as_secs_f64();
        println!("\nDecode (m=1, {steps} steps, kv grows to {}):", steps + 1);
        println!(
            "  total: {total:.3}s  -> {:.3} ms/token (all attn layers)",
            total * 1e3 / steps as f64
        );
        let mut worst: Vec<(usize, f64, f64)> = attn_layers
            .iter()
            .map(|&l| {
                let ts: Vec<f64> = per_layer
                    .iter()
                    .filter(|(ll, _)| *ll == l)
                    .map(|(_, t)| *t)
                    .collect();
                let med = {
                    let mut s = ts.clone();
                    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    s[s.len() / 2]
                };
                (l, med, ts.iter().sum::<f64>() / ts.len() as f64)
            })
            .collect();
        worst.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        for (l, med, avg) in worst.iter().take(8) {
            println!("    layer {l:<3} median {med:8.3} ms  avg {avg:8.3} ms");
        }
    }

    // ---- prefill shape (m=128) -------------------------------------------
    {
        let m = 128usize;
        let mut session = InferenceSession::new(&config, TraceLevel::Off, 0);
        let mut sub_out = vec![0.0f32; m * h];
        let hidden = vec![0.01f32; m * h];
        let positions: Vec<u32> = (0..m as u32).collect();
        // warmup (one full pass, fresh session each iter like the bench)
        let t0 = Instant::now();
        for &l in &attn_layers {
            attn_sublayer(
                &qw,
                &config,
                l,
                &hidden,
                m,
                &positions,
                &mut session,
                &mut sub_out,
            );
        }
        println!(
            "\nPrefill (m={m}) warmup pass: {:.3}s",
            t0.elapsed().as_secs_f64()
        );
        let mut times: Vec<f64> = Vec::new();
        for _ in 0..3 {
            let mut session = InferenceSession::new(&config, TraceLevel::Off, 0);
            let t0 = Instant::now();
            for &l in &attn_layers {
                attn_sublayer(
                    &qw,
                    &config,
                    l,
                    &hidden,
                    m,
                    &positions,
                    &mut session,
                    &mut sub_out,
                );
            }
            times.push(t0.elapsed().as_secs_f64());
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "Prefill (m={m}) all attn layers: median {:.3}s  ({} layers)",
            times[times.len() / 2],
            attn_layers.len()
        );
    }
}
