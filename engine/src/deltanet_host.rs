//! Host-side Gated DeltaNet sublayer for the hybrid GPU path (v1).
//!
//! The GPU forward (`cutile_gpu_forward.rs`) runs attention layers and all
//! FFN sublayers on the device but bridges each DeltaNet sublayer back to
//! the host: the hidden state rows cross D2H, this function runs the
//! VALIDATED CPU op sequence (copied op-for-op from the CPU forward's
//! hybrid block in `model.rs`, 2026-11-28 ppl-gated round -- four real bugs
//! fixed there, incl. the GDN round-robin GQA head mapping), and the result
//! crosses H2D. The per-token state update is small (`num_heads *
//! head_dim^2` f32 per layer), which is what makes the host bridge viable
//! for v1; a GPU chunked/recurrent kernel is the recorded follow-up.
//!
//! State (`DeltaNetState`: conv history + recurrence state) is owned by the
//! caller and persists across calls exactly as in the CPU forward.

use crate::config::{LayerKind, ModelConfig};
use crate::deltanet_state::DeltaNetState;
use crate::session::InferenceSession;
use crate::weights::QuantizedWeights;
use tempura_kernels::rmsnorm::CpuRMSNorm;
use tempura_kernels::{Attention, DeltaNet, MatMul, MatMulQ, RMSNorm, RoPE};

/// Minimal `qmm` for the GDN weight set: hadamard prepare (Bonsai 2 folded
/// basis) + typed ggml registry (upstream Q2_0 / Q8_0 / ...) + the mmap
/// Q4K/Q6K and f32 fallbacks. Mirrors `qmm_inner` in `model.rs` minus the
/// prequantized-activation fast paths (the host bridge is not decode-hot
/// enough to need them).
pub(crate) fn qmm(
    qw: &QuantizedWeights,
    a: &[f32],
    name: &str,
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) {
    // prism.hadamard: transform into the folded basis before the matmul.
    let hd: Option<Vec<f32>> = if std::env::var("TEMPURA_QMM_TIMING").is_ok() {
        let t0 = std::time::Instant::now();
        let hd = qw
            .hadamard
            .as_ref()
            .and_then(|rt| rt.prepare(a, name, m, k));
        eprintln!(
            "[hd-t]  {name} m={m} k={k} {:.3} ms",
            t0.elapsed().as_secs_f64() * 1e3
        );
        hd
    } else {
        qw.hadamard
            .as_ref()
            .and_then(|rt| rt.prepare(a, name, m, k))
    };
    let a = hd.as_deref().unwrap_or(a);

    if let Some((dtype, w)) = qw.get_typed(name) {
        // TEMPURA_QMM_F32=1: f32-class bisect (see model.rs's qmm twin).
        if std::env::var("TEMPURA_QMM_F32").as_deref() == Ok("1") {
            let n_elems = w.len() / dtype.type_size() * dtype.block_size();
            let w_f32 = tempura_kernels::ggml::dequantize::dequantize_to_f32(dtype, w, n_elems);
            tempura_kernels::matmul::CpuMatMul
                .forward_b_transposed(a, &w_f32, out, m, n, k)
                .unwrap();
            return;
        }
        if std::env::var("TEMPURA_QMM_TIMING").is_ok() {
            let t0 = std::time::Instant::now();
            tempura_kernels::ggml::mul_mat::mul_mat_q(dtype, w, a, out, m, n, k);
            eprintln!(
                "[qmm-t] {name} m={m} n={n} k={k} {:.3} ms",
                t0.elapsed().as_secs_f64() * 1e3
            );
            return;
        }
        tempura_kernels::ggml::mul_mat::mul_mat_q(dtype, w, a, out, m, n, k);
        return;
    }
    let q4k = tempura_kernels::fp8_sim::matmulq_dispatch();
    if let Some(w) = qw.get_q4k(name) {
        q4k.forward_b_transposed_q4k(a, w, out, m, n, k).unwrap();
        return;
    }
    if let Some(w) = qw.get_q6k(name) {
        q4k.forward_b_transposed_q6k(a, w, out, m, n, k).unwrap();
        return;
    }
    if let Some(w) = qw.get_f32(name) {
        tempura_kernels::matmul::CpuMatMul
            .forward_b_transposed(a, w, out, m, n, k)
            .unwrap();
        return;
    }
    panic!("gdn_sublayer: weight tensor not found: {name}");
}

/// Run one DeltaNet sublayer on the host.
///
/// * `hidden` -- the residual stream entering the layer, `[m * h]` row-major.
/// * `dn_layer_idx` -- the DeltaNet-layer index (0-based among DeltaNet
///   layers) selecting the conv/recurrence state slot.
/// * `out` -- receives the sublayer output `[m * h]` (the o_proj result,
///   BEFORE the residual add -- the caller adds it to the residual stream,
///   matching the CPU forward where `hidden[i] += o_proj_dn[i]`).
#[allow(clippy::too_many_arguments)]
pub fn gdn_sublayer(
    qw: &QuantizedWeights,
    cfg: &ModelConfig,
    layer: usize,
    dn_layer_idx: usize,
    hidden: &[f32],
    m: usize,
    dn_state: &mut DeltaNetState,
    out: &mut [f32],
) {
    debug_assert_eq!(hidden.len(), m * cfg.hidden_size);
    debug_assert_eq!(out.len(), m * cfg.hidden_size);
    assert_eq!(
        cfg.layer_kinds.as_ref().map(|k| k[layer]),
        Some(LayerKind::DeltaNet),
        "gdn_sublayer called on a non-DeltaNet layer"
    );

    let h = cfg.hidden_size;
    let dn_heads = cfg.deltanet_num_heads.unwrap_or(cfg.num_kv_heads);
    let dn_head_dim = cfg.deltanet_head_dim.unwrap_or(cfg.head_dim);
    let dn_dim = dn_heads * dn_head_dim;
    let prefix = format!("model.layers.{layer}");
    let eps = cfg.layer_norm_eps;

    // -- input RMSNorm ------------------------------------------------------
    let input_ln_w = qw
        .get_f32(&format!("{prefix}.input_layernorm.weight"))
        .unwrap();
    let mut normed = vec![0.0f32; m * h];
    normed.copy_from_slice(hidden);
    for row in 0..m {
        CpuRMSNorm
            .forward(&mut normed[row * h..(row + 1) * h], input_ln_w, h, eps)
            .unwrap();
    }

    // -- projections ---------------------------------------------------------
    let qkv_name = format!("{prefix}.ssm.qkv_proj.weight");
    let gate_name = format!("{prefix}.ssm.gate_proj.weight");
    let in_proj_name = format!("{prefix}.ssm.in_proj.weight");
    let ba_name = format!("{prefix}.ssm.beta_alpha.weight");
    let alpha_name = format!("{prefix}.ssm.alpha.weight");
    let beta_name = format!("{prefix}.ssm.beta.weight");

    let mut q_dn = vec![0.0f32; m * dn_dim];
    let mut k_dn = vec![0.0f32; m * dn_dim];
    let mut v_dn = vec![0.0f32; m * dn_dim];
    let mut z_gate = vec![0.0f32; m * dn_dim];
    let mut alpha = vec![0.0f32; m * dn_heads];
    let mut beta = vec![0.0f32; m * dn_heads];

    let has_in_proj = qw.get_f32(&in_proj_name).is_some() || qw.get_q2(&in_proj_name).is_some();
    let has_qkv = qw.get_f32(&qkv_name).is_some()
        || qw.get_q2(&qkv_name).is_some()
        || qw.get_typed(&qkv_name).is_some();

    // Derive key_dim from the QKV weight shape: qkv_cols = 2*key_dim + dn_dim
    let qkv_bytes = qw.get_q2(&qkv_name).map(|w| w.len()).unwrap_or(0);
    let qkv_elements = if qkv_bytes > 0 {
        use tempura_kernels::quantized::{Q2_0_BLOCK_BYTES, Q2_0_BLOCK_SIZE};
        qkv_bytes / Q2_0_BLOCK_BYTES * Q2_0_BLOCK_SIZE / h
    } else if let Some(cols) = qw.typed_out_cols(&qkv_name, h) {
        cols
    } else if let Some(w) = qw.get_f32(&qkv_name) {
        w.len() / h
    } else {
        0
    };
    let key_dim = if qkv_elements > dn_dim {
        (qkv_elements - dn_dim) / 2
    } else {
        dn_dim
    };

    if has_in_proj {
        let in_cols = 4 * dn_dim;
        let mut in_proj = vec![0.0f32; m * in_cols];
        qmm(qw, &normed, &in_proj_name, &mut in_proj, m, in_cols, h);
        for t in 0..m {
            let src = &in_proj[t * in_cols..];
            q_dn[t * dn_dim..(t + 1) * dn_dim].copy_from_slice(&src[..dn_dim]);
            k_dn[t * dn_dim..(t + 1) * dn_dim].copy_from_slice(&src[dn_dim..2 * dn_dim]);
            v_dn[t * dn_dim..(t + 1) * dn_dim].copy_from_slice(&src[2 * dn_dim..3 * dn_dim]);
            z_gate[t * dn_dim..(t + 1) * dn_dim].copy_from_slice(&src[3 * dn_dim..4 * dn_dim]);
        }
    } else if has_qkv {
        let qkv_cols = 2 * key_dim + dn_dim;
        let mut qkv_buf = vec![0.0f32; m * qkv_cols];
        qmm(qw, &normed, &qkv_name, &mut qkv_buf, m, qkv_cols, h);
        qmm(qw, &normed, &gate_name, &mut z_gate, m, dn_dim, h);
        // Store raw QKV at key_dim width (no repeat yet).
        for t in 0..m {
            let src = &qkv_buf[t * qkv_cols..];
            q_dn[t * dn_dim..t * dn_dim + key_dim].copy_from_slice(&src[..key_dim]);
            k_dn[t * dn_dim..t * dn_dim + key_dim].copy_from_slice(&src[key_dim..2 * key_dim]);
            v_dn[t * dn_dim..(t + 1) * dn_dim]
                .copy_from_slice(&src[2 * key_dim..2 * key_dim + dn_dim]);
        }
    }

    let has_ba = qw.get_f32(&ba_name).is_some() || qw.get_q2(&ba_name).is_some();
    let has_separate = qw.get_f32(&alpha_name).is_some() || qw.get_q2(&alpha_name).is_some();
    if has_ba {
        let ba_cols = 2 * dn_heads;
        let mut ba_proj = vec![0.0f32; m * ba_cols];
        qmm(qw, &normed, &ba_name, &mut ba_proj, m, ba_cols, h);
        for t in 0..m {
            let src = &ba_proj[t * ba_cols..];
            beta[t * dn_heads..(t + 1) * dn_heads].copy_from_slice(&src[..dn_heads]);
            // bounded end: the open-ended `&src[dn_heads..]` inherited from
            // the CPU forward panics for every token but the last on
            // multi-token prefill (latent beta_alpha-model bug, found by
            // gdn_sublayer_chunk_matches_sequential_calls)
            alpha[t * dn_heads..(t + 1) * dn_heads].copy_from_slice(&src[dn_heads..2 * dn_heads]);
        }
    } else if has_separate {
        qmm(qw, &normed, &alpha_name, &mut alpha, m, dn_heads, h);
        qmm(qw, &normed, &beta_name, &mut beta, m, dn_heads, h);
    }

    // Pre-compute gate and beta (qwen35.cpp lines 436-451):
    // beta = sigmoid(beta_raw); gate = softplus(alpha_raw + dt_bias) * ssm_a
    let ssm_a_w = qw.get_f32(&format!("{prefix}.ssm.A_log"));
    let dt_bias_w = qw.get_f32(&format!("{prefix}.ssm.dt_proj.bias"));
    for t in 0..m {
        for hd in 0..dn_heads {
            let idx = t * dn_heads + hd;
            beta[idx] = 1.0 / (1.0 + (-beta[idx]).exp());
            let dt_b = dt_bias_w.and_then(|b| b.get(hd)).copied().unwrap_or(0.0);
            let ssm_a = ssm_a_w.and_then(|a| a.get(hd)).copied().unwrap_or(-1.0);
            let sp = (1.0f32 + (alpha[idx] + dt_b).exp()).ln();
            alpha[idx] = sp * ssm_a;
        }
    }

    // -- conv1d on concatenated QKV with state -------------------------------
    let n_k_heads = key_dim / dn_head_dim;
    let conv_dim = 2 * key_dim + dn_dim;
    if let Some(conv_w) = qw.get_f32(&format!("{prefix}.ssm.conv1d.weight")) {
        let kernel_size = conv_w.len() / conv_dim;
        let history = kernel_size - 1;
        let conv_bias = qw.get_f32(&format!("{prefix}.ssm.conv1d.bias"));
        let mut conv_input = vec![0.0f32; m * conv_dim];
        for t in 0..m {
            conv_input[t * conv_dim..t * conv_dim + key_dim]
                .copy_from_slice(&q_dn[t * dn_dim..t * dn_dim + key_dim]);
            conv_input[t * conv_dim + key_dim..t * conv_dim + 2 * key_dim]
                .copy_from_slice(&k_dn[t * dn_dim..t * dn_dim + key_dim]);
            conv_input[t * conv_dim + 2 * key_dim..t * conv_dim + conv_dim]
                .copy_from_slice(&v_dn[t * dn_dim..(t + 1) * dn_dim]);
        }
        let cs = dn_state.conv_state(dn_layer_idx);
        let has_cs = cs.len() == history * conv_dim;
        let mut conv_out = vec![0.0f32; m * conv_dim];
        for ch in 0..conv_dim {
            for t in 0..m {
                let mut s = 0.0f32;
                for ki in 0..kernel_size {
                    let src_t = t as isize - (kernel_size as isize - 1 - ki as isize);
                    if src_t >= 0 {
                        s += conv_input[src_t as usize * conv_dim + ch]
                            * conv_w[ch * kernel_size + ki];
                    } else if has_cs {
                        let hist_t = (history as isize + src_t) as usize;
                        s += cs[hist_t * conv_dim + ch] * conv_w[ch * kernel_size + ki];
                    }
                }
                if let Some(bias) = conv_bias {
                    if ch < bias.len() {
                        s += bias[ch];
                    }
                }
                conv_out[t * conv_dim + ch] = s;
            }
        }
        dn_state.update_conv_state(dn_layer_idx, conv_dim, kernel_size, &conv_input, m);

        // SiLU on the entire conv output.
        for x in conv_out.iter_mut() {
            *x = *x / (1.0 + (-*x).exp());
        }
        // Split Q(key_dim), K(key_dim), V(dn_dim); GQA-repeat Q/K to dn_dim
        // ROUND-ROBIN (ggml gated_delta_net: iq1 = iv1 % neq1) -- the
        // 2026-11-28 bug fix, do not "simplify" to block mapping.
        for t in 0..m {
            let src = &conv_out[t * conv_dim..];
            for vh in 0..dn_heads {
                let kh = vh % n_k_heads;
                let q_src = kh * dn_head_dim;
                let k_src = key_dim + kh * dn_head_dim;
                q_dn[t * dn_dim + vh * dn_head_dim..t * dn_dim + (vh + 1) * dn_head_dim]
                    .copy_from_slice(&src[q_src..q_src + dn_head_dim]);
                k_dn[t * dn_dim + vh * dn_head_dim..t * dn_dim + (vh + 1) * dn_head_dim]
                    .copy_from_slice(&src[k_src..k_src + dn_head_dim]);
            }
            v_dn[t * dn_dim..(t + 1) * dn_dim]
                .copy_from_slice(&src[2 * key_dim..2 * key_dim + dn_dim]);
        }
    }

    // -- L2 normalize Q and K per head (qwen35.cpp lines 538-539) -----------
    for t in 0..m {
        for hd in 0..dn_heads {
            let off = t * dn_dim + hd * dn_head_dim;
            let norm: f32 = q_dn[off..off + dn_head_dim]
                .iter()
                .map(|x| x * x)
                .sum::<f32>()
                .sqrt()
                .max(eps);
            q_dn[off..off + dn_head_dim]
                .iter_mut()
                .for_each(|x| *x /= norm);
            let norm: f32 = k_dn[off..off + dn_head_dim]
                .iter()
                .map(|x| x * x)
                .sum::<f32>()
                .sqrt()
                .max(eps);
            k_dn[off..off + dn_head_dim]
                .iter_mut()
                .for_each(|x| *x /= norm);
        }
    }

    // -- delta-rule recurrence (pre-computed gates: ssm_a = 1.0 sentinel) ----
    if std::env::var("TEMPURA_DN_DUMP").is_ok() {
        static DEC_IDX: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let di = DEC_IDX.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if m > 1 || di == 0 {
            use std::io::Write;
            let pfx = format!("/tmp/dndmp_gpu_m{m}_l{layer:03}");
            let mut wr = |name: &str, d: &[f32]| {
                let mut f = std::fs::File::create(format!("{pfx}_{name}.bin")).unwrap();
                for &v in d {
                    f.write_all(&v.to_le_bytes()).unwrap();
                }
            };
            wr("q", &q_dn);
            wr("k", &k_dn);
            wr("v", &v_dn);
            wr("alpha", &alpha);
            wr("beta", &beta);
            wr("z", &z_gate);
            let _ = di;
        }
    }
    let state = dn_state.state_mut(dn_layer_idx);
    let mut dn_out = vec![0.0f32; m * dn_dim];
    let dk = tempura_kernels::deltanet::CpuDeltaNet;
    if m == 1 {
        dk.forward_recurrent(
            &q_dn,
            &k_dn,
            &v_dn,
            &alpha,
            &beta,
            state,
            &mut dn_out,
            dn_heads,
            dn_head_dim,
            1.0,
        )
        .unwrap();
    } else {
        dk.forward_chunk(
            &q_dn,
            &k_dn,
            &v_dn,
            &alpha,
            &beta,
            state,
            &mut dn_out,
            m,
            dn_heads,
            dn_head_dim,
            1.0,
        )
        .unwrap();
    }

    // -- ssm norm (per head) + z gating + out_proj ---------------------------
    if let Some(norm_w) = qw.get_f32(&format!("{prefix}.ssm.norm.weight")) {
        for t in 0..m {
            for head in 0..dn_heads {
                let off = t * dn_dim + head * dn_head_dim;
                CpuRMSNorm
                    .forward(
                        &mut dn_out[off..off + dn_head_dim],
                        norm_w,
                        dn_head_dim,
                        eps,
                    )
                    .unwrap();
            }
        }
    }
    if has_in_proj || has_qkv {
        for i in 0..dn_out.len() {
            let z_silu = z_gate[i] / (1.0 + (-z_gate[i]).exp());
            dn_out[i] *= z_silu;
        }
    }

    if std::env::var("TEMPURA_DN_DUMP").is_ok() && m > 1 {
        use std::io::Write;
        let mut f =
            std::fs::File::create(format!("/tmp/dndmp_gpu_m{m}_l{layer:03}_dnout.bin")).unwrap();
        for &v in &dn_out {
            f.write_all(&v.to_le_bytes()).unwrap();
        }
    }
    let out_proj_name = format!("{prefix}.ssm.out_proj.weight");
    qmm(qw, &dn_out, &out_proj_name, out, m, h, dn_dim);
}

/// Run one ATTENTION sublayer on the host (the hybrid GPU bridge's
/// attention arm -- the qwen35-family quirks the GPU attention stack does
/// not implement: fused Q+sigmoid-gate, QK-norm, partial split-half rope).
///
/// Op sequence mirrors the CPU forward's attention block (the 2026-11-28
/// ppl-gated path); the KV cache is the SESSION's CPU cache (compacted
/// attention-layer slots, `cfg.cache_layer_map()`), appended here exactly
/// like the CPU forward.
///
/// `out` receives the o_proj result `[m * h]` BEFORE the residual add.
#[allow(clippy::too_many_arguments)]
pub fn attn_sublayer(
    qw: &QuantizedWeights,
    cfg: &ModelConfig,
    layer: usize,
    hidden: &[f32],
    m: usize,
    positions: &[u32],
    session: &mut InferenceSession,
    out: &mut [f32],
) {
    use crate::model::apply_head_rmsnorm;

    debug_assert_eq!(hidden.len(), m * cfg.hidden_size);
    debug_assert_eq!(out.len(), m * cfg.hidden_size);
    assert_eq!(
        cfg.layer_kinds.as_ref().map(|k| k[layer]),
        Some(LayerKind::Attention),
        "attn_sublayer called on a non-Attention layer"
    );
    assert!(!cfg.use_alibi, "hybrid bridge: ALiBi attention unsupported");
    assert!(
        cfg.attn_logit_softcapping.is_none(),
        "hybrid bridge: softcapped attention unsupported"
    );
    assert!(
        cfg.sliding_window.is_none(),
        "hybrid bridge: sliding-window attention unsupported"
    );

    let h = cfg.hidden_size;
    let n_heads = cfg.num_attention_heads;
    let n_kv_heads = cfg.num_kv_heads;
    let head_dim = cfg.head_dim;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let prefix = format!("model.layers.{layer}");
    let eps = cfg.layer_norm_eps;
    let theta = cfg.layer_rope_theta(layer);

    // -- input RMSNorm ------------------------------------------------------
    let input_ln_w = qw
        .get_f32(&format!("{prefix}.input_layernorm.weight"))
        .unwrap();
    let mut normed = vec![0.0f32; m * h];
    normed.copy_from_slice(hidden);
    for row in 0..m {
        CpuRMSNorm
            .forward(&mut normed[row * h..(row + 1) * h], input_ln_w, h, eps)
            .unwrap();
    }

    // -- Q/K/V projections (with the fused Q+gate width detection) ----------
    let q_name = format!("{prefix}.self_attn.q_proj.weight");
    let k_name = format!("{prefix}.self_attn.k_proj.weight");
    let v_name = format!("{prefix}.self_attn.v_proj.weight");
    let q_weight_cols = {
        let mut cols = qw.typed_out_cols(&q_name, h).unwrap_or(q_dim);
        if cols == q_dim {
            let qkv_bytes = qw.get_q2(&q_name).map(|w| w.len()).unwrap_or(0);
            if qkv_bytes > 0 {
                use tempura_kernels::quantized::{Q2_0_BLOCK_BYTES, Q2_0_BLOCK_SIZE};
                cols = qkv_bytes / Q2_0_BLOCK_BYTES * Q2_0_BLOCK_SIZE / h;
            } else if let Some(w) = qw.get_f32(&q_name) {
                cols = w.len() / h;
            }
        }
        cols
    };
    let has_q_gate = q_weight_cols > q_dim;
    let actual_q_cols = if has_q_gate { q_weight_cols } else { q_dim };

    let mut q = vec![0.0f32; m * q_dim];
    let mut k = vec![0.0f32; m * kv_dim];
    let mut v = vec![0.0f32; m * kv_dim];
    let mut q_gate_buf = if has_q_gate {
        vec![0.0f32; m * actual_q_cols]
    } else {
        Vec::new()
    };

    if has_q_gate {
        // Q+gate fused projection (Qwen3.5-family attention layers): the
        // per-head layout is [q_head | gate_head].
        qmm(qw, &normed, &q_name, &mut q_gate_buf, m, actual_q_cols, h);
        for t in 0..m {
            for hh in 0..n_heads {
                let src = t * actual_q_cols + hh * head_dim * 2;
                q[t * q_dim + hh * head_dim..t * q_dim + (hh + 1) * head_dim]
                    .copy_from_slice(&q_gate_buf[src..src + head_dim]);
            }
        }
    } else {
        qmm(qw, &normed, &q_name, &mut q, m, q_dim, h);
    }
    qmm(qw, &normed, &k_name, &mut k, m, kv_dim, h);
    qmm(qw, &normed, &v_name, &mut v, m, kv_dim, h);

    // QKV biases (added before rope and qk-norm, matching HF).
    for (name, buf, dim) in [
        (format!("{prefix}.self_attn.q_proj.bias"), &mut q, q_dim),
        (format!("{prefix}.self_attn.k_proj.bias"), &mut k, kv_dim),
        (format!("{prefix}.self_attn.v_proj.bias"), &mut v, kv_dim),
    ] {
        if let Some(b) = qw.get_f32(&name) {
            for t in 0..m {
                let base = t * dim;
                for i in 0..dim.min(b.len()) {
                    buf[base + i] += b[i];
                }
            }
        }
    }

    // -- QK-norm (per-head RMSNorm over q and k) -----------------------------
    if cfg.use_qk_norm {
        if let (Some(qnw), Some(knw)) = (
            qw.get_f32(&format!("{prefix}.self_attn.q_norm.weight")),
            qw.get_f32(&format!("{prefix}.self_attn.k_norm.weight")),
        ) {
            apply_head_rmsnorm(&mut q, qnw, m, n_heads, head_dim, eps);
            apply_head_rmsnorm(&mut k, knw, m, n_kv_heads, head_dim, eps);
        }
    }

    // -- RoPE (split-half convention; partial rope over the first rope_dim
    //    channels of each head -- the 2026-11-28 IMROPE fix) ----------------
    let rope_hd = cfg.rope_dim.unwrap_or(head_dim);
    if rope_hd < head_dim {
        let mut q_rope = vec![0.0f32; m * n_heads * rope_hd];
        let mut k_rope = vec![0.0f32; m * n_kv_heads * rope_hd];
        for t in 0..m {
            for hh in 0..n_heads {
                let src = t * q_dim + hh * head_dim;
                let dst = t * n_heads * rope_hd + hh * rope_hd;
                q_rope[dst..dst + rope_hd].copy_from_slice(&q[src..src + rope_hd]);
            }
            for hh in 0..n_kv_heads {
                let src = t * kv_dim + hh * head_dim;
                let dst = t * n_kv_heads * rope_hd + hh * rope_hd;
                k_rope[dst..dst + rope_hd].copy_from_slice(&k[src..src + rope_hd]);
            }
        }
        tempura_kernels::rope::CpuRoPE
            .forward(
                &mut q_rope,
                1,
                m,
                n_heads,
                rope_hd,
                positions,
                theta,
                cfg.rope_attn_factor,
            )
            .unwrap();
        tempura_kernels::rope::CpuRoPE
            .forward(
                &mut k_rope,
                1,
                m,
                n_kv_heads,
                rope_hd,
                positions,
                theta,
                cfg.rope_attn_factor,
            )
            .unwrap();
        for t in 0..m {
            for hh in 0..n_heads {
                let dst = t * q_dim + hh * head_dim;
                let src = t * n_heads * rope_hd + hh * rope_hd;
                q[dst..dst + rope_hd].copy_from_slice(&q_rope[src..src + rope_hd]);
            }
            for hh in 0..n_kv_heads {
                let dst = t * kv_dim + hh * head_dim;
                let src = t * n_kv_heads * rope_hd + hh * rope_hd;
                k[dst..dst + rope_hd].copy_from_slice(&k_rope[src..src + rope_hd]);
            }
        }
    } else {
        tempura_kernels::rope::CpuRoPE
            .forward(
                &mut q,
                1,
                m,
                n_heads,
                head_dim,
                positions,
                theta,
                cfg.rope_attn_factor,
            )
            .unwrap();
        tempura_kernels::rope::CpuRoPE
            .forward(
                &mut k,
                1,
                m,
                n_kv_heads,
                head_dim,
                positions,
                theta,
                cfg.rope_attn_factor,
            )
            .unwrap();
    }

    // -- KV cache append + attention -----------------------------------------
    let cl = cfg.cache_layer_map()[layer].expect("attention layer cache slot");
    session.cache.append_kv(cl, &k, &v, m);
    let kv_len = session.cache.seq_len + m;
    let k_cache = session.cache.k_data(cl, kv_len);
    let v_cache = session.cache.v_data(cl, kv_len);

    if std::env::var("TEMPURA_DN_DUMP").is_ok() && m == 1 {
        use std::io::Write;
        let kc: &[f32] = &k_cache;
        let vc: &[f32] = &v_cache;
        let mut f =
            std::fs::File::create(format!("/tmp/attdmp_gpu_l{layer:03}_kcache.bin")).unwrap();
        for &v in kc {
            f.write_all(&v.to_le_bytes()).unwrap();
        }
        let mut f =
            std::fs::File::create(format!("/tmp/attdmp_gpu_l{layer:03}_vcache.bin")).unwrap();
        for &v in vc {
            f.write_all(&v.to_le_bytes()).unwrap();
        }
        eprintln!(
            "[ATTD] L{layer} m=1 kv_len={kv_len} cl={cl} kcache.len={}",
            kc.len()
        );
    }
    let mut attn_out = vec![0.0f32; m * q_dim];
    if std::env::var("TEMPURA_DN_DUMP").is_ok() && m == 1 {
        use std::io::Write;
        let pfx = format!("/tmp/attdmp_gpu_l{layer:03}");
        let mut wr = |name: &str, d: &[f32]| {
            let mut f = std::fs::File::create(format!("{pfx}_{name}.bin")).unwrap();
            for &v in d {
                f.write_all(&v.to_le_bytes()).unwrap();
            }
        };
        wr("q", &q);
        wr("k", &k);
        wr("v", &v);
        if has_q_gate {
            wr("qgate", &q_gate_buf);
        }
    }
    tempura_kernels::attention::CpuAttention
        .forward(
            &q,
            &k_cache,
            &v_cache,
            &mut attn_out,
            1,
            m,
            kv_len,
            n_heads,
            n_kv_heads,
            head_dim,
            1.0 / (head_dim as f32).sqrt(),
        )
        .unwrap();

    // Qwen3.5 softmax layers: sigmoid gate on the attention output (the
    // per-head gate half of the fused Q projection).
    if has_q_gate {
        for t in 0..m {
            for hh in 0..n_heads {
                for d in 0..head_dim {
                    let gate_val = q_gate_buf[t * actual_q_cols + hh * head_dim * 2 + head_dim + d];
                    let sig = 1.0 / (1.0 + (-gate_val).exp());
                    attn_out[t * q_dim + hh * head_dim + d] *= sig;
                }
            }
        }
    }

    // attn sub-norm (qwen35-style, over the attention output) if present.
    if let Some(sub_norm_w) = qw.get_f32(&format!("{prefix}.self_attn.attn_sub_norm.weight")) {
        for row in 0..m {
            CpuRMSNorm
                .forward(
                    &mut attn_out[row * q_dim..(row + 1) * q_dim],
                    sub_norm_w,
                    q_dim,
                    eps,
                )
                .unwrap();
        }
    }

    if std::env::var("TEMPURA_DN_DUMP").is_ok() && m == 1 {
        use std::io::Write;
        let mut f =
            std::fs::File::create(format!("/tmp/attdmp_gpu_l{layer:03}_attnout.bin")).unwrap();
        for &v in &attn_out {
            f.write_all(&v.to_le_bytes()).unwrap();
        }
        let mut f2 =
            std::fs::File::create(format!("/tmp/attdmp_gpu_l{layer:03}_oout.bin")).unwrap();
        for v in out.iter() {
            f2.write_all(&v.to_le_bytes()).unwrap();
        }
    }
    let o_name = format!("{prefix}.self_attn.o_proj.weight");
    qmm(qw, &attn_out, &o_name, out, m, h, q_dim);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::LayerKind;
    use crate::weights::QuantizedWeights;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    /// The property the host bridge depends on: processing a sequence in
    /// ONE chunked call is equivalent to processing it token-by-token
    /// across separate calls -- this exercises the conv1d history carried
    /// through `DeltaNetState` between calls (the bridge calls once per
    /// forward, so prefill chunks and decode steps interleave exactly like
    /// the second arm here).
    #[test]
    fn gdn_sublayer_chunk_matches_sequential_calls() {
        let mut config = ModelConfig::tiny_test();
        config.num_layers = 2;
        config.layer_kinds = Some(vec![LayerKind::DeltaNet, LayerKind::Attention]);

        let h = config.hidden_size;
        let dn_heads = config.num_kv_heads;
        let dn_head_dim = config.head_dim;
        let dn_dim = dn_heads * dn_head_dim;
        let kernel_size = 4usize;

        let mut rng = StdRng::seed_from_u64(7);
        let mut rand_vec =
            |size: usize| -> Vec<f32> { (0..size).map(|_| rng.random_range(-0.1..0.1)).collect() };

        let mut qw = QuantizedWeights::empty();
        let prefix = "model.layers.0";
        qw.insert_f32(format!("{prefix}.input_layernorm.weight"), vec![1.0; h]);
        qw.insert_f32(
            format!("{prefix}.ssm.in_proj.weight"),
            rand_vec(4 * dn_dim * h),
        );
        qw.insert_f32(
            format!("{prefix}.ssm.out_proj.weight"),
            rand_vec(h * dn_dim),
        );
        qw.insert_f32(
            format!("{prefix}.ssm.beta_alpha.weight"),
            rand_vec(2 * dn_heads * h),
        );
        qw.insert_f32(
            format!("{prefix}.ssm.conv1d.weight"),
            rand_vec(2 * dn_dim * kernel_size),
        );
        qw.insert_f32(format!("{prefix}.ssm.conv1d.bias"), rand_vec(2 * dn_dim));
        // ssm.norm is a per-head [head_dim] weight (shared across heads --
        // the forward rmsnorms each head slice against the same vector).
        qw.insert_f32(format!("{prefix}.ssm.norm.weight"), vec![1.0; dn_head_dim]);

        let m = 5usize;
        let hidden: Vec<f32> = rand_vec(m * h);

        // Arm 1: one chunked call.
        let mut st_chunk = DeltaNetState::new(&config);
        let mut out_chunk = vec![0.0f32; m * h];
        gdn_sublayer(
            &qw,
            &config,
            0,
            0,
            &hidden,
            m,
            &mut st_chunk,
            &mut out_chunk,
        );

        // Arm 2: sequential per-token calls sharing one state.
        let mut st_seq = DeltaNetState::new(&config);
        let mut out_seq = vec![0.0f32; m * h];
        for t in 0..m {
            gdn_sublayer(
                &qw,
                &config,
                0,
                0,
                &hidden[t * h..(t + 1) * h],
                1,
                &mut st_seq,
                &mut out_seq[t * h..(t + 1) * h],
            );
        }

        for i in 0..m * h {
            assert!(
                (out_chunk[i] - out_seq[i]).abs() < 1e-5,
                "out[{i}]: chunk={} seq={}",
                out_chunk[i],
                out_seq[i]
            );
        }
        let (s_chunk, s_seq) = (st_chunk.state_mut(0), st_seq.state_mut(0));
        for i in 0..s_chunk.len() {
            assert!(
                (s_chunk[i] - s_seq[i]).abs() < 1e-5,
                "state[{i}]: chunk={} seq={}",
                s_chunk[i],
                s_seq[i]
            );
        }
    }
}

#[cfg(kani)]
mod kani_proofs {
    /// Round-robin GQA head mapping (the 2026-11-28 bug fix): v-head vh
    /// reads qk-head vh % n_k_heads. Mirrors the copy loop in gdn_sublayer:
    /// every source slice stays inside the conv row and every destination
    /// slice inside the dn_dim-wide token row.
    #[kani::proof]
    #[kani::unwind(9)]
    fn gdn_round_robin_gqa_in_bounds() {
        let dn_heads: usize = kani::any();
        let dn_head_dim: usize = kani::any();
        kani::assume(dn_heads >= 1 && dn_heads <= 8);
        kani::assume(dn_head_dim >= 1 && dn_head_dim <= 4);
        let dn_dim = dn_heads * dn_head_dim;
        // real invariant: n_k_heads divides key_dim / dn_head_dim and
        // n_k_heads <= dn_heads
        let n_k_heads: usize = kani::any();
        kani::assume(n_k_heads >= 1 && n_k_heads <= dn_heads);
        let key_dim = n_k_heads * dn_head_dim;
        let conv_dim = 2 * key_dim + dn_dim;

        for vh in 0..dn_heads {
            let kh = vh % n_k_heads;
            assert!(kh < n_k_heads);
            let q_src = kh * dn_head_dim;
            let k_src = key_dim + kh * dn_head_dim;
            assert!(q_src + dn_head_dim <= key_dim);
            assert!(k_src + dn_head_dim <= 2 * key_dim);
            assert!(vh * dn_head_dim + dn_head_dim <= dn_dim);
        }
        assert!(2 * key_dim + dn_dim == conv_dim);
    }

    /// conv1d history indexing: for src_t in [-(history), 0), the history
    /// read index hist_t = history + src_t lands in [0, history) and
    /// hist_t * conv_dim + ch stays inside the conv_state.
    #[kani::proof]
    fn gdn_conv1d_history_index_in_bounds() {
        let conv_dim: usize = kani::any();
        let kernel_size: usize = kani::any();
        let ch: usize = kani::any();
        let t: isize = kani::any();
        let ki: usize = kani::any();
        kani::assume(conv_dim >= 1 && conv_dim <= 8);
        kani::assume(kernel_size >= 1 && kernel_size <= 4);
        kani::assume(ch < conv_dim);
        kani::assume(ki < kernel_size);
        kani::assume(t >= 0 && t <= 4);
        let history = kernel_size - 1;

        let src_t = t as isize - (kernel_size as isize - 1 - ki as isize);
        if src_t < 0 {
            assert!(src_t >= -(history as isize));
            let hist_t = (history as isize + src_t) as usize;
            assert!(hist_t < history);
            assert!(hist_t * conv_dim + ch < history * conv_dim);
        } else {
            assert!((src_t as usize) * conv_dim + ch >= 0);
        }
    }

    /// The 4-way in_proj split: q/k/v/z slices of the 4*dn_dim-wide row
    /// are exactly disjoint and cover the row.
    #[kani::proof]
    #[kani::unwind(5)]
    fn gdn_in_proj_split_in_bounds() {
        let dn_dim: usize = kani::any();
        kani::assume(dn_dim >= 1 && dn_dim <= 16);
        let in_cols = 4 * dn_dim;
        assert!(3 * dn_dim + dn_dim == in_cols);
        for part in 0..4 {
            let start = part * dn_dim;
            assert!(start + dn_dim <= in_cols);
        }
    }
}
