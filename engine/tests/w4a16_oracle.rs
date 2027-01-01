//! W4A16 oracle fixtures (#57 rung 1, the external-ground-truth gate):
//! the packed inputs and ORACLE-DEQUANTED outputs of two real census
//! checkpoints, produced by scripts/w4a16-oracle-extract.py --
//!
//! - GPTQ: llama.cpp `dequant_gptq` @ a4e5552, VERBATIM, on
//!   Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4 (g128 sym, v1 bias).
//! - AWQ: vLLM 0.36's executing `awq_dequantize_triton` on
//!   Qwen/Qwen2.5-0.5B-Instruct-AWQ (g128, gemm, zero_point).
//!
//! The external-ground-truth rule: the oracle must come from OUTSIDE the
//! code under test. These fixtures ARE that oracle, frozen -- the test
//! fails on ANY bit difference, and a regeneration (a new checkpoint, a
//! new oracle version) is a deliberate act, not drift.

use std::path::Path;

fn read_le_u32(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_le_i32(bytes: &[u8]) -> Vec<i32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_le_u16(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

fn read_le_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[test]
fn w4a16_gptq_dequant_bit_exact_vs_llama_cpp() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/w4a16-fixtures");
    let qweight = std::fs::read(dir.join("gptq_kproj_l0.qweight.bin")).unwrap();
    let qzeros = std::fs::read(dir.join("gptq_kproj_l0.qzeros.bin")).unwrap();
    let scales = std::fs::read(dir.join("gptq_kproj_l0.scales.bin")).unwrap();
    let g_idx = std::fs::read(dir.join("gptq_kproj_l0.g_idx.bin")).unwrap();
    let oracle = std::fs::read(dir.join("gptq_kproj_l0.oracle_f32.bin")).unwrap();

    // shapes from the fixture: qweight [112, 128] -> k = 112*8 = 896, n = 128
    let (n, k) = (128usize, 896usize);
    assert_eq!(qweight.len(), (k / 8) * n * 4);
    assert_eq!(qzeros.len(), (k / 128) * (n / 8) * 4);
    assert_eq!(scales.len(), (k / 128) * n * 2);
    assert_eq!(g_idx.len(), k * 4);
    assert_eq!(oracle.len(), n * k * 4);

    let qw = read_le_u32(&qweight);
    let qz = read_le_u32(&qzeros);
    let sc = read_le_u16(&scales);
    let gi = read_le_i32(&g_idx);
    let oracle_f32 = read_le_f32(&oracle);

    let cfg = tempura_engine::w4a16::W4a16Config {
        format: tempura_engine::w4a16::W4a16Format::Gptq,
        bits: 4,
        group_size: 128,
        symmetric: true,
        desc_act: false,
        gptq_v2: false,
    };
    let mut out = vec![0f32; n * k];
    tempura_engine::w4a16::gptq_dequant_f32(&qw, &sc, &qz, &gi, n, k, &cfg, &mut out)
        .expect("dequant failed");

    // BIT-EXACT vs llama.cpp's own dequant_gptq on the real checkpoint.
    let mut mismatches = 0usize;
    let mut first: Option<(usize, f32, f32)> = None;
    for (i, (mine, oracle_v)) in out.iter().zip(oracle_f32.iter()).enumerate() {
        if mine.to_bits() != oracle_v.to_bits() {
            mismatches += 1;
            if first.is_none() {
                first = Some((i, *mine, *oracle_v));
            }
        }
    }
    assert_eq!(
        mismatches,
        0,
        "GPTQ dequant diverges from the llama.cpp oracle: {mismatches}/{} elements, first at {:?}",
        n * k,
        first
    );
}

#[test]
fn w4a16_awq_dequant_bit_exact_vs_vllm() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/w4a16-fixtures");
    let qweight = std::fs::read(dir.join("awq_kproj_l0.qweight.bin")).unwrap();
    let qzeros = std::fs::read(dir.join("awq_kproj_l0.qzeros.bin")).unwrap();
    let scales = std::fs::read(dir.join("awq_kproj_l0.scales.bin")).unwrap();
    let oracle = std::fs::read(dir.join("awq_kproj_l0.oracle_f32.bin")).unwrap();

    // shapes from the fixture: qweight [896, 16] -> k = 896, n = 16*8 = 128
    let (n, k) = (128usize, 896usize);
    assert_eq!(qweight.len(), k * (n / 8) * 4);
    assert_eq!(qzeros.len(), (k / 128) * (n / 8) * 4);
    assert_eq!(scales.len(), (k / 128) * n * 2);
    assert_eq!(oracle.len(), k * n * 4);

    let qw = read_le_u32(&qweight);
    let qz = read_le_u32(&qzeros);
    let sc = read_le_u16(&scales);
    let oracle_f32 = read_le_f32(&oracle);

    let cfg = tempura_engine::w4a16::W4a16Config {
        format: tempura_engine::w4a16::W4a16Format::Awq,
        bits: 4,
        group_size: 128,
        symmetric: false,
        desc_act: false,
        gptq_v2: false,
    };
    let mut out = vec![0f32; n * k];
    tempura_engine::w4a16::awq_dequant_f32(&qw, &sc, &qz, n, k, &cfg, &mut out)
        .expect("dequant failed");

    // vLLM's dequant returns [k, n]; ours is HF [n, k] -- compare
    // transposed, BIT-EXACT.
    let mut mismatches = 0usize;
    let mut first: Option<(usize, f32, f32)> = None;
    for i in 0..k {
        for j in 0..n {
            let mine = out[j * k + i];
            let oracle_v = oracle_f32[i * n + j];
            if mine.to_bits() != oracle_v.to_bits() {
                mismatches += 1;
                if first.is_none() {
                    first = Some((j * k + i, mine, oracle_v));
                }
            }
        }
    }
    assert_eq!(
        mismatches,
        0,
        "AWQ dequant diverges from the vLLM oracle: {mismatches}/{} elements, first at {:?}",
        n * k,
        first
    );
}
