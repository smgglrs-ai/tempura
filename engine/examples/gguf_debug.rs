//! Debug: dump typed tensor sizes vs expected row sizes for a GGUF.
use std::path::Path;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let gguf = tempura_engine::gguf_loader::GgufLoader::from_file_quantized(Path::new(&args[1]))
        .unwrap();
    // replicate the loader's name mapping via public API: use raw_tensor_dims_count?
    // simpler: use metadata-independent path -- iterate QuantizedWeights via typed names + q2 shapes
    let qw = gguf.to_quantized_weights();
    let mut n_typed = 0;
    for name in qw.typed_tensor_names() {
        if let Some((dtype, w)) = qw.get_typed(&name) {
            n_typed += 1;
            println!("{name:<60} {dtype:?} len={}", w.len());
        }
    }
    println!("owned typed tensors: {n_typed}");
    // mmap-backed: probe known names
    let probes: [(&str, usize); 7] = [
        ("output.weight", 5120usize),
        ("model.embed_tokens.weight", 5120),
        ("model.layers.0.ssm.qkv_proj.weight", 5120),
        ("model.layers.0.ssm.out_proj.weight", 6144usize),
        ("model.layers.3.self_attn.q_proj.weight", 5120),
        ("model.layers.0.mlp.down_proj.weight", 17408),
        ("model.layers.0.ssm.alpha.weight", 5120),
    ];
    for (name, k) in probes {
        match qw.get_typed(name) {
            Some((dtype, w)) => {
                let row = tempura_kernels::ggml::quantize::quantized_row_size(k, dtype);
                println!(
                    "{name:<60} {dtype:?} len={} expected_n={} (row={row})",
                    w.len(),
                    w.len() / row
                );
            }
            None => println!("{name:<60} NOT-TYPED"),
        }
    }
}
