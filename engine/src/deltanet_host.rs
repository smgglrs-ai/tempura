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
use crate::weights::QuantizedWeights;
use tempura_kernels::rmsnorm::CpuRMSNorm;
use tempura_kernels::{DeltaNet, MatMul, MatMulQ, RMSNorm};

/// Minimal `qmm` for the GDN weight set: hadamard prepare (Bonsai 2 folded
/// basis) + typed ggml registry (upstream Q2_0 / Q8_0 / ...) + the mmap
/// Q4K/Q6K and f32 fallbacks. Mirrors `qmm_inner` in `model.rs` minus the
/// prequantized-activation fast paths (the host bridge is not decode-hot
/// enough to need them).
fn qmm(
    qw: &QuantizedWeights,
    a: &[f32],
    name: &str,
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) {
    // prism.hadamard: transform into the folded basis before the matmul.
    let hd: Option<Vec<f32>> = qw.hadamard.as_ref().and_then(|rt| rt.prepare(a, name, m, k));
    let a = hd.as_deref().unwrap_or(a);

    if let Some((dtype, w)) = qw.get_typed(name) {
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
    let input_ln_w = qw.get_f32(&format!("{prefix}.input_layernorm.weight")).unwrap();
    let mut normed = vec![0.0f32; m * h];
    normed.copy_from_slice(hidden);
    for row in 0..m {
        CpuRMSNorm
            .forward(
                &mut normed[row * h..(row + 1) * h],
                input_ln_w,
                h,
                eps,
            )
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

    let has_in_proj =
        qw.get_f32(&in_proj_name).is_some() || qw.get_q2(&in_proj_name).is_some();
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
            k_dn[t * dn_dim..t * dn_dim + key_dim]
                .copy_from_slice(&src[key_dim..2 * key_dim]);
            v_dn[t * dn_dim..(t + 1) * dn_dim]
                .copy_from_slice(&src[2 * key_dim..2 * key_dim + dn_dim]);
        }
    }

    let has_ba =
        qw.get_f32(&ba_name).is_some() || qw.get_q2(&ba_name).is_some();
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
            alpha[t * dn_heads..(t + 1) * dn_heads]
                .copy_from_slice(&src[dn_heads..2 * dn_heads]);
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
            q_dn[off..off + dn_head_dim].iter_mut().for_each(|x| *x /= norm);
            let norm: f32 = k_dn[off..off + dn_head_dim]
                .iter()
                .map(|x| x * x)
                .sum::<f32>()
                .sqrt()
                .max(eps);
            k_dn[off..off + dn_head_dim].iter_mut().for_each(|x| *x /= norm);
        }
    }

    // -- delta-rule recurrence (pre-computed gates: ssm_a = 1.0 sentinel) ----
    let state = dn_state.state_mut(dn_layer_idx);
    let mut dn_out = vec![0.0f32; m * dn_dim];
    let dk = tempura_kernels::deltanet::CpuDeltaNet;
    if m == 1 {
        dk.forward_recurrent(
            &q_dn, &k_dn, &v_dn, &alpha, &beta, state, &mut dn_out, dn_heads, dn_head_dim, 1.0,
        )
        .unwrap();
    } else {
        dk.forward_chunk(
            &q_dn, &k_dn, &v_dn, &alpha, &beta, state, &mut dn_out, m, dn_heads, dn_head_dim, 1.0,
        )
        .unwrap();
    }

    // -- ssm norm (per head) + z gating + out_proj ---------------------------
    if let Some(norm_w) = qw.get_f32(&format!("{prefix}.ssm.norm.weight")) {
        for t in 0..m {
            for head in 0..dn_heads {
                let off = t * dn_dim + head * dn_head_dim;
                CpuRMSNorm
                    .forward(&mut dn_out[off..off + dn_head_dim], norm_w, dn_head_dim, eps)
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

    let out_proj_name = format!("{prefix}.ssm.out_proj.weight");
    qmm(qw, &dn_out, &out_proj_name, out, m, h, dn_dim);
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
        qw.insert_f32(format!("{prefix}.ssm.in_proj.weight"), rand_vec(4 * dn_dim * h));
        qw.insert_f32(format!("{prefix}.ssm.out_proj.weight"), rand_vec(h * dn_dim));
        qw.insert_f32(format!("{prefix}.ssm.beta_alpha.weight"), rand_vec(2 * dn_heads * h));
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
        gdn_sublayer(&qw, &config, 0, 0, &hidden, m, &mut st_chunk, &mut out_chunk);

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
