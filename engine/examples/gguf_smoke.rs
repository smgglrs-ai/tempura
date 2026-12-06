//! CPU GGUF smoke: load a quantized GGUF, greedy-generate from a prompt.
//! Usage: gguf_smoke <model.gguf> [prompt] [n_tokens]
use std::path::Path;

use tempura_engine::config::ModelConfig;
use tempura_engine::model::TransformerModel;
use tempura_engine::pipeline::KernelPipeline;
use tempura_engine::session::InferenceSession;
use tempura_engine::tokenizer::Tokenizer;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = Path::new(&args[1]);
    let prompt = args
        .get(2)
        .cloned()
        .unwrap_or_else(|| "The capital of France is".into());
    let n_gen: usize = args
        .get(3)
        .cloned()
        .unwrap_or(64.to_string())
        .parse()
        .unwrap();

    let t0 = std::time::Instant::now();
    let gguf = tempura_engine::gguf_loader::GgufLoader::from_file_quantized(path).unwrap();
    let config: ModelConfig = gguf.config.clone();
    println!(
        "loaded in {:.1}s: arch={:?} layers={} attn_layers={} dn_layers={} h={} v={} heads={}/{} hd={} rope_dim={:?} dn_heads={:?} dn_hd={:?}",
        t0.elapsed().as_secs_f32(),
        config.architecture,
        config.num_layers,
        config.num_attention_layers(),
        config.num_deltanet_layers(),
        config.hidden_size,
        config.vocab_size,
        config.num_attention_heads,
        config.num_kv_heads,
        config.head_dim,
        config.rope_dim,
        config.deltanet_num_heads,
        config.deltanet_head_dim,
    );

    let tokenizer = Tokenizer::from_gguf_metadata(&gguf.metadata).expect("tokenizer");
    let qweights = gguf.to_quantized_weights();

    let pipeline = KernelPipeline::cpu_native();
    let mut model = TransformerModel::new(config.clone(), pipeline);
    model.quantized_weights = Some(qweights);

    let ids = tokenizer.encode(&prompt).expect("encode");
    println!("prompt tokens: {ids:?}");

    let mut session = InferenceSession::new(&config, tempura_engine::trace::TraceLevel::Off, 42);
    let t1 = std::time::Instant::now();
    // Prefill
    let logits = model.forward(&mut session, &ids);
    let mut last = logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0 as u32;
    println!("prefill {:.1}s -> {}", t1.elapsed().as_secs_f32(), last);
    let mut out = vec![last];
    let t2 = std::time::Instant::now();
    for i in 0..n_gen {
        let logits = model.forward(&mut session, &[last]);
        last = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0 as u32;
        out.push(last);
        if i == 0 {
            println!("first decode step {:.1}s", t2.elapsed().as_secs_f32());
        }
    }
    println!(
        "decode {:.1}s for {} tokens",
        t2.elapsed().as_secs_f32(),
        n_gen
    );
    let text = tokenizer
        .decode(&out)
        .unwrap_or_else(|e| format!("<decode err {e}>"));
    println!("OUTPUT: {text}");
}
