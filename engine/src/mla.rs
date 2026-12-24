//! Multi-head Latent Attention (MLA) -- DeepSeek-V2/V3, Kimi K2.
//!
//! Reference CPU implementation of llama.cpp's absorbed MLA path
//! (src/models/deepseek2.cpp, `graph::graph` is_mla branch). The KV cache
//! stores one shared latent row per token, `[c_kv (kv_lora_rank) ||
//! k_pe (qk_rope_head_dim)]`; V is the latent prefix of the same row.
//! Per-head K/V are never materialized: the q-side nope part is absorbed
//! through `attn_k_b` (q_abs = W_UK^T q_nope, per head), attention runs
//! MQA-shaped over the latent + rope row, and the output is up-projected
//! per head through `attn_v_b` before `attn_output`.
//!
//! RoPE applies ONLY to the qk_rope_head_dim portions (the trailing dims
//! of each q head; the tail of the kv_a projection for k), Norm-mode
//! (adjacent pairs), with llama.cpp's YaRN mscale chain.

use crate::config::{MlaConfig, ModelConfig, RopeScalingType};

/// YaRN-aware RoPE for the MLA rope portions, matching ggml's
/// rope_yarn/rope_yarn_ramp/ggml_rope_yarn_corr_dim exactly (ops.cpp
/// 6311-6346, ggml.c 4484-4496) and llama-context.cpp's attn_factor
/// derivation for deepseek2 (the [TAG_DEEPSEEK2_YARN_LOG_MUL_FIX] chain).
#[derive(Debug, Clone)]
pub struct MlaRope {
    rope_dim: usize,
    theta: f32,
    /// 1 / rope factor (ggml freq_scale).
    freq_scale: f32,
    /// YaRN extrapolation mix (1.0 when yarn is active, else 0).
    ext_factor: f32,
    /// cos/sin magnitude (ggml attn_factor AFTER the context-level
    /// adjustment chain).
    mscale: f32,
    beta_fast: f32,
    beta_slow: f32,
    n_ctx_orig: usize,
    /// corr_dims[0] (floor of start), corr_dims[1] (ceil of end).
    corr: [f32; 2],
}

fn get_mscale(scale: f32, mscale: f32) -> f32 {
    if scale <= 1.0 {
        1.0
    } else {
        0.1 * mscale * scale.ln() + 1.0
    }
}

fn yarn_corr_dim(n_dims: usize, n_ctx_orig: usize, n_rot: f32, base: f32) -> f32 {
    n_dims as f32 * (n_ctx_orig as f32 / (n_rot * 2.0 * std::f32::consts::PI)).ln()
        / (2.0 * base.ln())
}

fn yarn_ramp(low: f32, high: f32, i0: usize) -> f32 {
    let y = (i0 as f32 / 2.0 - low) / (high - low).max(0.001);
    1.0 - y.clamp(0.0, 1.0)
}

/// The flat element addresses of rope pair `j` in [`MlaRope::apply`]'s
/// `[seq][n_heads][stride]` layout: head h's token-t row starts at
/// `(t * n_heads + h) * stride`, the rope portion at `+ rope_off`, and
/// the Norm-mode adjacent pair j occupies `base + 2j` / `base + 2j + 1`.
///
/// Extracted pure (the round-9 extract-and-prove pattern, the tp.rs
/// `composed_windows` precedent): `apply` calls this and the Kani
/// harness proves it -- the in-place f32 rotation body (a cos/sin Vec
/// per position) stays outside CBMC's reach, with the unit tests.
fn mla_rope_pair_addr(
    t: usize,
    h: usize,
    j: usize,
    n_heads: usize,
    stride: usize,
    rope_off: usize,
) -> (usize, usize) {
    let base = (t * n_heads + h) * stride + rope_off;
    (base + j * 2, base + j * 2 + 1)
}

impl MlaRope {
    pub fn new(cfg: &ModelConfig, mla: &MlaConfig) -> Self {
        let rope_dim = mla.qk_rope_head_dim;
        let theta = cfg.rope_theta;
        let mut freq_scale = 1.0f32;
        let mut ext_factor = 0.0f32;
        let mut beta_fast = 32.0f32;
        let mut beta_slow = 1.0f32;
        let mut n_ctx_orig = cfg.max_seq_len.max(1);
        // llama-context.cpp: cparams.yarn_attn_factor starts from the GGUF
        // rope.scaling.attn_factor (tempura's cfg.rope_attn_factor), then
        // the deepseek2 mscale chain adjusts it.
        let mut attn_factor = cfg.rope_attn_factor;

        if let Some(ref rs) = cfg.rope_scaling {
            if rs.scaling_type == RopeScalingType::YaRN {
                freq_scale = 1.0 / rs.factor;
                ext_factor = 1.0;
                beta_fast = rs.yarn_beta_fast;
                beta_slow = rs.yarn_beta_slow;
                if rs.original_context_length > 0 {
                    n_ctx_orig = rs.original_context_length as usize;
                }
                let factor = 1.0 / freq_scale;
                if mla.yarn_log_mul != 0.0 {
                    let mut mscale = 1.0f32;
                    let mscale_all_dims = mla.yarn_log_mul;
                    // deepseek2 special case (llama-context.cpp: only when
                    // mscale_all_dims != 1.0 does mscale take its value)
                    if mscale_all_dims != 1.0 {
                        mscale = mscale_all_dims;
                    }
                    attn_factor = get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dims);
                } else {
                    attn_factor = get_mscale(factor, 1.0);
                }
                // cancel the factor ggml re-applies inside rope_yarn when
                // ext_factor != 0 (discussion 7416 / PR 17945)
                attn_factor *= 1.0 / (1.0 + 0.1 * factor.ln());
            }
        }
        // attn_factor *= hparams.rope_attn_factor was folded into the init
        // above (cfg.rope_attn_factor is the GGUF value).

        let start = yarn_corr_dim(rope_dim, n_ctx_orig, beta_fast, theta).floor();
        let end = yarn_corr_dim(rope_dim, n_ctx_orig, beta_slow, theta).ceil();

        Self {
            rope_dim,
            theta,
            freq_scale,
            ext_factor,
            mscale: attn_factor,
            beta_fast,
            beta_slow,
            n_ctx_orig,
            corr: [start, end],
        }
    }

    /// Per-pair (cos, sin) at a position: ggml_rope_cache_init +
    /// rope_yarn. theta_extrap for pair j = pos * theta^(-2j/rope_dim).
    pub fn cos_sin(&self, pos: u32) -> (Vec<f32>, Vec<f32>) {
        let half = self.rope_dim / 2;
        let mut cos = vec![0.0f32; half];
        let mut sin = vec![0.0f32; half];
        let mut theta = pos as f32;
        let theta_scale = self.theta.powf(-2.0 / self.rope_dim as f32);
        for j in 0..half {
            let theta_extrap = theta;
            let theta_interp = self.freq_scale * theta_extrap;
            let mut t = theta_interp;
            let mut ms = self.mscale;
            if self.ext_factor != 0.0 {
                let ramp_mix = yarn_ramp(self.corr[0], self.corr[1], j * 2) * self.ext_factor;
                t = theta_interp * (1.0 - ramp_mix) + theta_extrap * ramp_mix;
                ms *= 1.0 + 0.1 * (1.0 / self.freq_scale).ln();
            }
            cos[j] = t.cos() * ms;
            sin[j] = t.sin() * ms;
            theta *= theta_scale;
        }
        (cos, sin)
    }

    /// Apply Norm-mode (adjacent-pair) rotation in place to the rope
    /// portion of every head in `x`. `x` layout: [seq][n_heads][stride],
    /// rope part at [rope_off, rope_off + rope_dim) within each head.
    pub fn apply(
        &self,
        x: &mut [f32],
        n_heads: usize,
        stride: usize,
        rope_off: usize,
        positions: &[u32],
    ) {
        let seq = positions.len();
        debug_assert_eq!(x.len(), seq * n_heads * stride);
        for (t, &pos) in positions.iter().enumerate() {
            let (cos, sin) = self.cos_sin(pos);
            for h in 0..n_heads {
                for j in 0..self.rope_dim / 2 {
                    let (a0, a1) = mla_rope_pair_addr(t, h, j, n_heads, stride, rope_off);
                    let x0 = x[a0];
                    let x1 = x[a1];
                    x[a0] = x0 * cos[j] - x1 * sin[j];
                    x[a1] = x0 * sin[j] + x1 * cos[j];
                }
            }
        }
    }
}

/// The attention softmax scale: llama.cpp deepseek2.cpp
/// `kq_scale = mscale^2 / sqrt(n_embd_head_k)` with
/// `mscale = attn_factor_org * (1 + 0.1 * rope_yarn_log_mul * ln(1/freq_scale))`
/// and `attn_factor_org = attn_factor * (1 + 0.1 * ln(1/freq_scale))`.
pub fn mla_kq_scale(cfg: &ModelConfig, mla: &MlaConfig) -> f32 {
    let mut freq_scale = 1.0f32;
    let mut attn_factor = cfg.rope_attn_factor;
    if let Some(ref rs) = cfg.rope_scaling {
        if rs.scaling_type == RopeScalingType::YaRN {
            freq_scale = 1.0 / rs.factor;
            let factor = 1.0 / freq_scale;
            if mla.yarn_log_mul != 0.0 {
                let mut mscale = 1.0f32;
                let mscale_all_dims = mla.yarn_log_mul;
                if mscale_all_dims != 1.0 {
                    mscale = mscale_all_dims;
                }
                attn_factor = get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dims);
            } else {
                attn_factor = get_mscale(factor, 1.0);
            }
            attn_factor *= 1.0 / (1.0 + 0.1 * factor.ln());
        }
    }
    let attn_factor_org = attn_factor * (1.0 + 0.1 * (1.0f32 / freq_scale).ln());
    let mscale = attn_factor_org * (1.0 + 0.1 * mla.yarn_log_mul * (1.0f32 / freq_scale).ln());
    mscale * mscale / (mla.q_head_dim as f32).sqrt()
}

/// The index math of [`mla_attention_absorbed`], extracted pure (the
/// round-9 extract-and-prove pattern, the qwen4.rs `ple_row_indices`
/// precedent): the production loops call these and the Kani harnesses
/// prove them, so a drift in the absorbed indexing now fails the
/// proofs. The f32 dot/softmax body itself stays outside CBMC -- it
/// allocates a symbolic-length scores Vec per (t, h), the unwind trap
/// behind the mla_attention_absorbed_index_in_bounds note -- with the
/// unit tests and the exact-arithmetic identity in
/// verus-verified/src/mla.rs.

/// One cached latent row: `[c_kv (kv_lora) || k_pe (rope_dim)]` -- the
/// shared row width of the q and k_rows layouts.
fn mla_absorbed_row_width(kv_lora: usize, rope_dim: usize) -> usize {
    kv_lora + rope_dim
}

/// Causal mask length for query t: the step's first token sits at
/// kv_len - seq_len, so query t attends [0, kv_len - seq_len + t + 1).
/// Callers guarantee kv_len >= seq_len.
fn mla_causal_attend_len(t: usize, seq_len: usize, kv_len: usize) -> usize {
    kv_len - seq_len + t + 1
}

/// Flat base of the (t, h) row in a `[seq][n_heads][width]` layout --
/// q's rows (width = the row width) and out's rows (width = kv_lora).
fn mla_head_row_base(t: usize, h: usize, n_heads: usize, width: usize) -> usize {
    (t * n_heads + h) * width
}

/// Flat base of cached latent row s in the `[kv_len][row]` layout.
fn mla_kv_row_base(s: usize, row: usize) -> usize {
    s * row
}

/// Reference absorbed-MLA attention over the latent cache.
///
/// - `q`: [seq][n_heads][kv_lora + rope] -- per head
///   `[q_nope_absorbed (kv_lora) || q_pe (rope)]`, already roped.
/// - `k_rows`: [kv_len][kv_lora + rope] -- cache rows
///   `[c_kv || k_pe]`, k_pe already roped at write time.
/// - `out`: [seq][n_heads][kv_lora] -- per-head attention over the latent
///   (the caller up-projects through attn_v_b).
///
/// Causal within the step: query t attends [0, kv_len - seq + t + 1).
/// Deterministic sequential softmax (reference; no online rescaling).
pub fn mla_attention_absorbed(
    q: &[f32],
    k_rows: &[f32],
    out: &mut [f32],
    seq_len: usize,
    kv_len: usize,
    n_heads: usize,
    kv_lora: usize,
    rope_dim: usize,
    scale: f32,
) {
    let row = mla_absorbed_row_width(kv_lora, rope_dim);
    for t in 0..seq_len {
        let attend = mla_causal_attend_len(t, seq_len, kv_len);
        for h in 0..n_heads {
            let qh = &q[mla_head_row_base(t, h, n_heads, row)..][..row];
            let mut scores = vec![0.0f32; attend];
            for (s, sc) in scores.iter_mut().enumerate() {
                let kr = &k_rows[mla_kv_row_base(s, row)..][..row];
                let mut dot = 0.0f64;
                for i in 0..row {
                    dot += (qh[i] as f64) * (kr[i] as f64);
                }
                *sc = (dot as f32) * scale;
            }
            // softmax
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for s in scores.iter_mut() {
                *s = (*s - max).exp();
                sum += *s;
            }
            for s in scores.iter_mut() {
                *s /= sum;
            }
            // weighted latent sum
            let oh = &mut out[mla_head_row_base(t, h, n_heads, kv_lora)..][..kv_lora];
            oh.fill(0.0);
            for s in 0..attend {
                let w = scores[s];
                if w == 0.0 {
                    continue;
                }
                let kr = &k_rows[mla_kv_row_base(s, row)..][..kv_lora];
                for i in 0..kv_lora {
                    oh[i] += w * kr[i];
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mla_test_cfg() -> (ModelConfig, MlaConfig) {
        let mut cfg = ModelConfig::llama2_7b();
        cfg.num_attention_heads = 4;
        cfg.rope_dim = Some(16);
        let mla = MlaConfig {
            q_lora_rank: 0,
            kv_lora_rank: 24,
            qk_rope_head_dim: 16,
            qk_nope_head_dim: 20,
            v_head_dim: 20,
            q_head_dim: 36,
            yarn_log_mul: 1.0,
        };
        (cfg, mla)
    }

    /// The mathematical core of MLA: the absorbed form must equal the
    /// decompressed (per-head K/V) form. score = q_nope.k_nope + q_pe.k_pe
    /// with k_nope = W_UK c  <=>  (W_UK^T q_nope).c.
    #[test]
    fn absorbed_equals_decompressed() {
        let n_heads = 4;
        let kv_lora = 24;
        let nope = 20;
        let rope = 16;
        let v_head = 20;

        // random-ish latent + per-head weights (deterministic LCG)
        let mut seed = 0x5eed1234u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
        };
        let c: Vec<f32> = (0..kv_lora).map(|_| rnd()).collect();
        let k_pe: Vec<f32> = (0..rope).map(|_| rnd()).collect();

        // W_UK per head stored GGUF-style: [kv_lora rows][nope cols]
        // (blob[r][c] = HF W_UK[c][r]); W_UV per head: [v_head][kv_lora].
        let w_uk: Vec<Vec<f32>> = (0..n_heads)
            .map(|_| (0..kv_lora * nope).map(|_| rnd()).collect())
            .collect();
        let w_uv: Vec<Vec<f32>> = (0..n_heads)
            .map(|_| (0..v_head * kv_lora).map(|_| rnd()).collect())
            .collect();

        for h in 0..n_heads {
            let q_nope: Vec<f32> = (0..nope).map(|_| rnd()).collect();
            let q_pe: Vec<f32> = (0..rope).map(|_| rnd()).collect();

            // decompressed: k_nope[o] = sum_r HF_W[o][r] * c[r], where
            // HF_W[o][r] = w_uk blob[r*nope + o]
            let k_nope: Vec<f32> = (0..nope)
                .map(|o| {
                    (0..kv_lora)
                        .map(|r| w_uk[h][r * nope + o] * c[r])
                        .sum::<f32>()
                })
                .collect();
            let score_decomp: f32 = (0..nope)
                .map(|o| q_nope[o] * k_nope[o])
                .sum::<f32>()
                + (0..rope).map(|j| q_pe[j] * k_pe[j]).sum::<f32>();

            // absorbed: q_abs[r] = sum_o w_uk[r][o] * q_nope[o]
            let q_abs: Vec<f32> = (0..kv_lora)
                .map(|r| {
                    (0..nope)
                        .map(|o| w_uk[h][r * nope + o] * q_nope[o])
                        .sum::<f32>()
                })
                .collect();
            let score_abs: f32 = (0..kv_lora)
                .map(|r| q_abs[r] * c[r])
                .sum::<f32>()
                + (0..rope).map(|j| q_pe[j] * k_pe[j]).sum::<f32>();

            assert!(
                (score_decomp - score_abs).abs() < 1e-3 * score_decomp.abs().max(1.0),
                "head {h}: decompressed {score_decomp} vs absorbed {score_abs}"
            );

            // v up-projection equivalence: v[j] = sum_r w_uv[j][r] * c[r]
            let v: Vec<f32> = (0..v_head)
                .map(|j| {
                    (0..kv_lora)
                        .map(|r| w_uv[h][j * kv_lora + r] * c[r])
                        .sum::<f32>()
                })
                .collect();
            assert!(v.iter().all(|x| x.is_finite()));
        }
    }

    /// The full attention pipeline: absorbed attention over latent rows
    /// must match explicit per-head K/V attention.
    #[test]
    fn attention_absorbed_matches_decompressed() {
        let n_heads = 2;
        let kv_lora = 8;
        let nope = 6;
        let rope = 4;
        let seq = 3;

        let mut seed = 0xabcdu64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
        };

        // latents for kv_len = seq tokens
        let mut k_rows = vec![0.0f32; seq * (kv_lora + rope)];
        for t in 0..seq {
            for i in 0..kv_lora + rope {
                k_rows[t * (kv_lora + rope) + i] = rnd();
            }
        }
        // per-head W_UK (GGUF layout [kv_lora][nope]) and q
        let w_uk: Vec<Vec<f32>> = (0..n_heads)
            .map(|_| (0..kv_lora * nope).map(|_| rnd()).collect())
            .collect();
        // q per head: [q_nope || q_pe]
        let q_per_head: Vec<Vec<f32>> = (0..n_heads * seq)
            .map(|_| (0..nope + rope).map(|_| rnd()).collect())
            .collect();

        // absorbed q: [seq][n_heads][kv_lora + rope]
        let row = kv_lora + rope;
        let mut q_abs = vec![0.0f32; seq * n_heads * row];
        for t in 0..seq {
            for h in 0..n_heads {
                let qh = &q_per_head[t * n_heads + h];
                let dst = &mut q_abs[(t * n_heads + h) * row..][..row];
                for r in 0..kv_lora {
                    dst[r] = (0..nope)
                        .map(|o| w_uk[h][r * nope + o] * qh[o])
                        .sum::<f32>();
                }
                dst[kv_lora..].copy_from_slice(&qh[nope..]);
            }
        }

        let mut out = vec![0.0f32; seq * n_heads * kv_lora];
        mla_attention_absorbed(
            &q_abs, &k_rows, &mut out, seq, seq, n_heads, kv_lora, rope, 1.0,
        );

        // decompressed reference
        for t in 0..seq {
            for h in 0..n_heads {
                let qh = &q_per_head[t * n_heads + h];
                let attend = t + 1;
                let mut scores = vec![0.0f32; attend];
                for s in 0..attend {
                    let c = &k_rows[s * row..][..kv_lora];
                    let kpe = &k_rows[s * row + kv_lora..][..rope];
                    let mut dot = 0.0;
                    // k_nope[o] = sum_r W[o][r] c[r]
                    for o in 0..nope {
                        let kn: f32 = (0..kv_lora)
                            .map(|r| w_uk[h][r * nope + o] * c[r])
                            .sum();
                        dot += qh[o] * kn;
                    }
                    for j in 0..rope {
                        dot += qh[nope + j] * kpe[j];
                    }
                    scores[s] = dot;
                }
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0;
                for s in scores.iter_mut() {
                    *s = (*s - max).exp();
                    sum += *s;
                }
                for s in scores.iter_mut() {
                    *s /= sum;
                }
                for i in 0..kv_lora {
                    let want: f32 = (0..attend)
                        .map(|s| scores[s] * k_rows[s * row + i])
                        .sum();
                    let got = out[(t * n_heads + h) * kv_lora + i];
                    assert!(
                        (want - got).abs() < 1e-4,
                        "t{t} h{h} i{i}: want {want} got {got}"
                    );
                }
            }
        }
    }

    #[test]
    fn rope_identity_at_zero_and_pair_structure() {
        let (cfg, mla) = mla_test_cfg();
        let rope = MlaRope::new(&cfg, &mla);
        let (cos, sin) = rope.cos_sin(0);
        for j in 0..rope.rope_dim / 2 {
            assert!((cos[j] - 1.0).abs() < 1e-6);
            assert!(sin[j].abs() < 1e-6);
        }
        // adjacent-pair rotation: a vector with x0=1,x1=0 at pos p maps to
        // (cos, sin) of pair 0
        let mut x = vec![0.0f32; 16];
        x[0] = 1.0;
        rope.apply(&mut x, 1, 16, 0, &[7]);
        let (c, s) = rope.cos_sin(7);
        assert!((x[0] - c[0]).abs() < 1e-5 && (x[1] - s[0]).abs() < 1e-5);
    }

    #[test]
    fn kq_scale_unit_no_yarn() {
        let (mut cfg, mut mla) = mla_test_cfg();
        cfg.rope_scaling = None;
        cfg.rope_attn_factor = 1.0;
        mla.yarn_log_mul = 1.0;
        let s = mla_kq_scale(&cfg, &mla);
        assert!((s - 1.0 / (mla.q_head_dim as f32).sqrt()).abs() < 1e-6);
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// The absorbed-MLA attention index math, proved AT the extracted
    /// pure fns the production loops call ([`mla_absorbed_row_width`],
    /// [`mla_causal_attend_len`], [`mla_head_row_base`],
    /// [`mla_kv_row_base`]) -- a drift in mla_attention_absorbed's
    /// indexing now fails this. The function itself stays outside Kani:
    /// it allocates a symbolic-length scores Vec per (t, h) -- the CBMC
    /// symbolic-allocation unwind trap that killed
    /// sampler_full_execution_no_panic -- so the numerical behavior
    /// stays with the unit tests and the exact-arithmetic identity is
    /// proved in verus-verified/src/mla.rs.
    #[kani::proof]
    #[kani::unwind(5)]
    fn mla_attention_absorbed_index_in_bounds() {
        let seq_len: usize = kani::any();
        let n_heads: usize = kani::any();
        let kv_lora: usize = kani::any();
        let rope_dim: usize = kani::any();
        let kv_len: usize = kani::any();
        kani::assume(seq_len >= 1 && seq_len <= 2);
        kani::assume(n_heads >= 1 && n_heads <= 2);
        kani::assume(kv_lora >= 1 && kv_lora <= 2);
        kani::assume(rope_dim >= 1 && rope_dim <= 2);
        kani::assume(kv_len >= seq_len && kv_len <= 4);

        // the caller's buffer contracts: q [seq][heads][row],
        // k_rows [kv_len][row], out [seq][heads][kv_lora]
        let row = mla_absorbed_row_width(kv_lora, rope_dim);
        let q_len = seq_len * n_heads * row;
        let k_len = kv_len * row;
        let out_len = seq_len * n_heads * kv_lora;

        for t in 0..seq_len {
            let attend = mla_causal_attend_len(t, seq_len, kv_len);
            assert!(attend >= 1 && attend <= kv_len);
            for h in 0..n_heads {
                // q row slice: base .. base + row
                let q_base = mla_head_row_base(t, h, n_heads, row);
                assert!(q_base + row <= q_len);
                for s in 0..attend {
                    // k row slice: s * row .. + row
                    assert!(mla_kv_row_base(s, row) + row <= k_len);
                }
                // out slice: base .. base + kv_lora
                let o_base = mla_head_row_base(t, h, n_heads, kv_lora);
                assert!(o_base + kv_lora <= out_len);
                // weighted latent sum reads only the kv_lora prefix
                for s in 0..attend {
                    assert!(mla_kv_row_base(s, row) + kv_lora <= k_len);
                }
            }
        }
    }

    /// MlaRope::apply's in-place rotation touches exactly the addresses
    /// [`mla_rope_pair_addr`] returns, all inside x when the rope
    /// portion fits in the head stride (rope_off + rope_dim <= stride)
    /// -- proved AT the extracted fn the production loop calls, so a
    /// drift in apply's addressing now fails this.
    #[kani::proof]
    #[kani::unwind(9)]
    fn mla_rope_apply_index_in_bounds() {
        let seq_len: usize = kani::any();
        let n_heads: usize = kani::any();
        let stride: usize = kani::any();
        let rope_off: usize = kani::any();
        let rope_dim: usize = kani::any();
        kani::assume(seq_len >= 1 && seq_len <= 4);
        kani::assume(n_heads >= 1 && n_heads <= 2);
        kani::assume(stride >= 1 && stride <= 8);
        kani::assume(rope_dim >= 2 && rope_dim <= 4 && rope_dim % 2 == 0);
        kani::assume(rope_off <= stride);
        kani::assume(rope_off + rope_dim <= stride);

        let x_len = seq_len * n_heads * stride;
        for t in 0..seq_len {
            for h in 0..n_heads {
                for j in 0..rope_dim / 2 {
                    let (a0, a1) = mla_rope_pair_addr(t, h, j, n_heads, stride, rope_off);
                    assert!(a0 < x_len);
                    assert!(a1 < x_len);
                }
            }
        }
    }

    /// Causality: q_start = kv_len - seq_len is a valid non-negative
    /// offset and every query's mask length is in [1, kv_len] -- proved
    /// AT [`mla_causal_attend_len`], the extracted fn the production
    /// t-loop calls.
    #[kani::proof]
    #[kani::unwind(9)]
    fn mla_causal_attend_bounds() {
        let seq_len: usize = kani::any();
        let kv_len: usize = kani::any();
        kani::assume(seq_len >= 1 && seq_len <= 8);
        kani::assume(kv_len >= seq_len && kv_len <= 16);
        for t in 0..seq_len {
            let attend = mla_causal_attend_len(t, seq_len, kv_len);
            assert!(attend >= 1);
            assert!(attend <= kv_len);
        }
    }
}
