fn main() {
    let args: Vec<String> = std::env::args().collect();
    let gguf = tempura_engine::gguf_loader::GgufLoader::from_file_quantized(std::path::Path::new(
        &args[1],
    ))
    .unwrap();
    let qw = gguf.to_quantized_weights();
    match &qw.hadamard {
        Some(rt) => println!(
            "hadamard: block={} folded={} inverse={} signs={:?} gdn={:?}",
            rt.block_size,
            rt.folded.len(),
            rt.inverse.len(),
            rt.signs.keys().collect::<Vec<_>>(),
            rt.gdn_v_grouped
        ),
        None => println!("hadamard: NONE"),
    }
    println!(
        "embed f32={} f16={} q4k={} q2={} tq2={}",
        qw.get_f32("model.embed_tokens.weight").is_some(),
        qw.get_f16("model.embed_tokens.weight").is_some(),
        qw.get_q4k("model.embed_tokens.weight").is_some(),
        qw.get_q2("model.embed_tokens.weight").is_some(),
        qw.get_tq2("model.embed_tokens.weight").is_some()
    );
    // check a folded name resolves to a typed tensor
    for n in [
        "model.layers.0.ssm.qkv_proj.weight",
        "model.layers.3.self_attn.q_proj.weight",
        "lm_head.weight",
        "model.embed_tokens.weight",
    ] {
        println!(
            "{n}: typed={:?} folded={}",
            qw.get_typed(n).map(|(d, w)| (format!("{d:?}"), w.len())),
            qw.hadamard
                .as_ref()
                .map(|r| r.is_folded(n))
                .unwrap_or(false)
        );
    }
}
