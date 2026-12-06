//! DeltaNet chunked-vs-recurrent consistency gate: run the same tokens
//! through the model as ONE prefill batch (chunked GDN path) vs one token
//! at a time (recurrent GDN path) and compare the final logits.
//! The two GDN forms must agree (and the attention prefill/decode paths
//! with them) to within f32 kernel-class noise.
use std::path::Path;

use tempura_engine::config::ModelConfig;
use tempura_engine::model::TransformerModel;
use tempura_engine::pipeline::KernelPipeline;
use tempura_engine::session::InferenceSession;
use tempura_engine::tokenizer::Tokenizer;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = Path::new(&args[1]);
    let prompt = args.get(2).cloned().unwrap_or_else(|| {
        "The quick brown fox jumps over the lazy dog near the river bank.".into()
    });

    let gguf = tempura_engine::gguf_loader::GgufLoader::from_file_quantized(path).unwrap();
    let config: ModelConfig = gguf.config.clone();
    let tokenizer = Tokenizer::from_gguf_metadata(&gguf.metadata).expect("tokenizer");
    let qweights = gguf.to_quantized_weights();

    let ids = tokenizer.encode(&prompt).unwrap();
    assert!(ids.len() >= 8, "need >= 8 tokens");
    let ids = &ids[..ids.len().min(16)];
    println!("tokens: {} ({}...)", ids.len(), ids[0]);

    let pipeline = KernelPipeline::cpu_native();
    let mut model = TransformerModel::new(config.clone(), pipeline);
    model.quantized_weights = Some(qweights);
    let run = |model: &TransformerModel<_, _, _, _, _>, chunked: bool| -> Vec<f32> {
        let mut session = InferenceSession::new(&config, tempura_engine::trace::TraceLevel::Off, 7);
        if chunked {
            model.forward(&mut session, ids)
        } else {
            let mut last = Vec::new();
            for (i, &t) in ids.iter().enumerate() {
                last = model.forward(&mut session, &[t]);
                if i % 5 == 0 {
                    println!("  recurrent step {i}/{}", ids.len());
                }
            }
            last
        }
    };

    println!("chunked (prefill) run...");
    let logits_c = run(&model, true);
    println!("recurrent (decode) run...");
    let logits_r = run(&model, false);

    let max_abs = logits_c
        .iter()
        .zip(logits_r.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let norm_c: f32 = logits_c.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_r: f32 = logits_r.iter().map(|x| x * x).sum::<f32>().sqrt();
    let argmax_c = logits_c
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0;
    let argmax_r = logits_r
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0;
    println!("logit norms: chunked={norm_c:.3} recurrent={norm_r:.3}");
    println!(
        "max |delta| = {max_abs:.6} (rel {:.2e})",
        max_abs / norm_c.max(1e-9)
    );
    println!(
        "argmax: chunked={argmax_c} recurrent={argmax_r} match={}",
        argmax_c == argmax_r
    );
    let ok = max_abs / norm_c.max(1e-9) < 1e-3 && argmax_c == argmax_r;
    println!("GATE: {}", if ok { "PASS" } else { "FAIL" });
    std::process::exit(if ok { 0 } else { 1 });
}
