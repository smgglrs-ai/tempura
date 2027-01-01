//! The MatMul-free (matmulfree) config contract gates — tempura#62
//! rung T1 (M3), the Architecture arm + the extract_config surface.
//! These gate the parse FAIL-CLOSED against the dashi M2 contract (dashi
//! #4 issuecomment-8290275000) before any model code runs.

use tempura_engine::config::Architecture;
use tempura_engine::gguf_loader::{extract_config, GgufValue};

/// The corruption points, refused present (extract_config level — the
/// same parse the GGUF loader runs).
#[test]
fn mlgru_config_fails_closed() {
    let base = |extra: &[(&str, GgufValue)]| -> std::collections::HashMap<String, GgufValue> {
        let mut m = std::collections::HashMap::new();
        for (k, v) in [
            (
                "general.architecture",
                GgufValue::String("matmulfree".into()),
            ),
            ("matmulfree.embedding_length", GgufValue::U64(128)),
            ("matmulfree.feed_forward_length", GgufValue::U64(512)),
            ("matmulfree.block_count", GgufValue::U64(2)),
            ("matmulfree.vocab_size", GgufValue::U64(98)),
            ("matmulfree.context_length", GgufValue::U64(8)),
            ("matmulfree.layer_norm_rms_epsilon", GgufValue::F32(1e-6)),
            (
                "matmulfree.mixer.initial_state",
                GgufValue::String("zeros".into()),
            ),
        ] {
            m.insert(k.into(), v);
        }
        for (k, v) in extra {
            m.insert((*k).into(), v.clone());
        }
        m
    };

    // The clean contract parses.
    let cfg = extract_config(&base(&[])).expect("the clean contract parses");
    assert_eq!(cfg.architecture, Architecture::MatmulFree);
    assert_eq!(cfg.vocab_size, 98);

    // Missing dims → explicit errors (no transformer-era defaults).
    for key in [
        "matmulfree.embedding_length",
        "matmulfree.feed_forward_length",
        "matmulfree.block_count",
        "matmulfree.vocab_size",
        "matmulfree.context_length",
        "matmulfree.layer_norm_rms_epsilon",
        "matmulfree.mixer.initial_state",
    ] {
        let mut m = base(&[]);
        m.remove(key);
        let err = extract_config(&m).unwrap_err();
        assert!(
            err.to_string().contains("matmulfree"),
            "{key}: wrong error class: {err}"
        );
    }

    // Corruption point 1: a llama.* KV refuses the file.
    let err =
        extract_config(&base(&[("llama.attention.head_count", GgufValue::U64(4))])).unwrap_err();
    assert!(err.to_string().contains("llama-namespace"), "{err}");

    // Corruption point 2: a rope KV refuses the file.
    let err = extract_config(&base(&[(
        "matmulfree.rope.dimension_count",
        GgufValue::U64(128),
    )]))
    .unwrap_err();
    assert!(err.to_string().contains("positional"), "{err}");

    // Corruption point 3: a non-"zeros" state convention refuses.
    let err = extract_config(&base(&[(
        "matmulfree.mixer.initial_state",
        GgufValue::String("learned".into()),
    )]))
    .unwrap_err();
    assert!(err.to_string().contains("unsupported"), "{err}");
}
