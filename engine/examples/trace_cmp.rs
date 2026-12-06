//! Layer-trace comparison against llama.cpp's LLAMA_TENSOR_DEBUG output.
//! Runs the model on EXACT token ids (from llama-perplexity's logits-file
//! header) and prints per-stage norms/[0]/[1] for diffing.
use std::path::Path;

use tempura_engine::config::ModelConfig;
use tempura_engine::model::TransformerModel;
use tempura_engine::pipeline::KernelPipeline;
use tempura_engine::session::InferenceSession;

fn stats(name: &str, x: &[f32]) {
    let n = x.len();
    let s2: f64 = x.iter().map(|v| (*v as f64) * (*v as f64)).sum();
    println!(
        "[TT] {name:<40} n={n:<8} norm={:.6} [0]={:.6} [1]={:.6}",
        s2.sqrt(),
        if n > 0 { x[0] } else { 0.0 },
        if n > 1 { x[1] } else { 0.0 }
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model_path = &args[1];
    let tokens_file = &args[2];
    let n_tokens: usize = args
        .get(3)
        .cloned()
        .unwrap_or(512.to_string())
        .parse()
        .unwrap();

    let gguf = tempura_engine::gguf_loader::GgufLoader::from_file_quantized(Path::new(model_path))
        .unwrap();
    let config: ModelConfig = gguf.config.clone();
    let qweights = gguf.to_quantized_weights();

    let ids: Vec<u32> = std::fs::read_to_string(tokens_file)
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    let ids = &ids[..n_tokens];

    let pipeline = KernelPipeline::cpu_native();
    let mut model = TransformerModel::new(config.clone(), pipeline);
    model.quantized_weights = Some(qweights);

    // Full-ubatch prefill like llama-perplexity (one graph over all tokens)
    let mut session = InferenceSession::new(&config, tempura_engine::trace::TraceLevel::Off, 0);
    let logits = model.forward(&mut session, ids);
    stats("result_logits", &logits);
}
