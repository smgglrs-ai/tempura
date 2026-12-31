//! Qwen4 GGUF metadata + expert-tensor inventory probe (EP round 29).
//!
//! Uses the REAL parser (`GgufLoader`, mmap zero-copy) — the semantics the
//! expert-sharded loader must match. Usage: q4_meta <model.gguf>
use std::path::Path;

fn main() {
    let model_path = std::env::args()
        .nth(1)
        .expect("usage: q4_meta <model.gguf>");
    let path = Path::new(&model_path);
    let gguf =
        tempura_engine::gguf_loader::GgufLoader::from_file_quantized(path).expect("parse gguf");
    let cfg = &gguf.config;
    println!(
        "arch={:?} layers={} h={} vocab={} heads={}/{} inter={}",
        cfg.architecture,
        cfg.num_layers,
        cfg.hidden_size,
        cfg.vocab_size,
        cfg.num_attention_heads,
        cfg.num_kv_heads,
        cfg.intermediate_size
    );
    println!(
        "n_experts={} n_experts_used={} deepseek_moe={:?}",
        cfg.n_experts, cfg.n_experts_used, cfg.deepseek_moe
    );
    if let Some(q4) = cfg.qwen4.as_ref() {
        println!(
            "qwen4 extras: hc={} indexer={}/{} topk={}",
            q4.hc, q4.indexer_n_heads, q4.indexer_head_dim, q4.indexer_top_k
        );
    }
    let qw = gguf.to_quantized_weights();
    let names: Vec<String> = qw
        .all_typed_names()
        .into_iter()
        .chain(qw.typed_tensor_names().into_iter())
        .chain(qw.f32_tensor_names().into_iter())
        .collect();
    let uniq: std::collections::BTreeSet<&str> = names.iter().map(|s| s.as_str()).collect();
    println!(
        "all_typed={} typed={} f32={} (unique total {})",
        qw.all_typed_names().len(),
        qw.typed_tensor_names().len(),
        qw.f32_tensor_names().len(),
        uniq.len()
    );
    let names: Vec<String> = uniq.into_iter().map(|s| s.to_string()).collect();
    // expert inventory: per-layer count of expert-tensor naming shapes
    let mut expert_shapes: std::collections::BTreeMap<String, usize> = Default::default();
    let mut max_e = 0usize;
    for n in names.iter() {
        if n.starts_with("model.layers.0.mlp.") {
            *expert_shapes.entry(n.clone()).or_default() += 1;
        }
        if let Some(e) = n
            .split(".mlp.experts.")
            .nth(1)
            .and_then(|s| s.split('.').next())
        {
            if let Ok(e) = e.parse::<usize>() {
                max_e = max_e.max(e);
            }
        }
    }
    println!("layer-0 mlp tensor names:");
    for (n, _) in expert_shapes.iter() {
        println!("  {n}");
    }
    println!("max expert id seen in names: {max_e}");
    for probe in [
        "model.layers.0.mlp.gate.weight",
        "model.layers.0.mlp.gate_inp_shexp.weight",
        "model.layers.0.mlp.shared_experts.gate_proj.weight",
        "model.layers.0.mlp.experts.0.gate_proj.weight",
        "model.layers.0.mlp.experts.127.gate_proj.weight",
    ] {
        let hit = names.iter().find(|n| n.as_str() == probe);
        println!(
            "probe {probe}: {}",
            if hit.is_some() { "present" } else { "ABSENT" }
        );
    }
}
