//! The MatMul-free LM (MLGRU) serving family — tempura#62 rung T1 (M3).
//!
//! The architecture (Zhu et al., arXiv:2406.02528; dashi's TinyMLM is the
//! in-house reference — `dashi-model/src/tinymlm.rs`, the bridge's oracle):
//! the MLGRU gated recurrence replaces attention — a FIXED-SIZE state
//! `h ∈ R^d` per layer, NO KV cache — and every projection is a BitLinear
//! (ternary weights × absmean scale with a learned input-side RMSNorm
//! gain; at serving the codes+scale are frozen GGUF weights).
//!
//! Per layer (pre-norm, one fixed order — the reference's op order is
//! pinned below and gated by the bridge oracle):
//!
//! ```text
//! n1   = RMSNorm_mixer(resid)                       (gain: mixer_norm)
//! a_x  = BitLinear_x(n1) + b_x    for x in {f, c, g} (gain: mlgru_x_sub_norm)
//! f_t  = σ(a_f_t);  c_t = SiLU(a_c_t)
//! h_t  = f_t ⊙ h_{t-1} + (1 − f_t) ⊙ c_t             (h_{-1} = 0, carried)
//! op_t = a_g_t ⊙ σ(h_t)
//! o_t  = BitLinear_o(op_t) + b_o                     (gain: mlgru_o_sub_norm)
//! resid = resid + (o_t + b_o)                        (bias folded first)
//! n2   = RMSNorm_ffn(resid)                          (gain: ffn_norm)
//! FFN  = BitLinear_down( SiLU(BitLinear_gate(n2)) ⊙ BitLinear_up(n2) )
//!        (gains: ffn_{gate,up,down}_sub_norm; NO biases on the FFN side)
//! ```
//!
//! The GGUF contract (dashi #4 M2, issuecomment-8290275000): arch key
//! `matmulfree`, 20 tensors/layer — `blk.{l}.mlgru_{f,c,g,o}.weight`
//! (TQ2_0 or F32) + `_sub_norm.weight` gains + `.bias`, `mixer_norm` /
//! `ffn_norm`, `ffn_{gate,up,down}.weight` + gains — plus
//! `token_embd/output_norm/output` F32. ne = [in, out] (row-major
//! [out, in], zero transposes). One EPS governs every RMSNorm.
//!
//! v1 scope (the groomed state question, recorded): single-session eager
//! decode — the state rides [`crate::session::InferenceSession`] as
//! [`MlgruState`], reset at position 0 (h_{-1} = 0), carried across
//! chunks. The ragged m>1 batch path over mixed MLGRU sessions inherits
//! the hybrid serving path's v1 scope line and is the recorded follow-up;
//! prefix-cache reuse is structurally excluded (state ≠ KV —
//! [`MlgruModel::prefix_cache_eligible`] returns false).

use crate::config::ModelConfig;
use crate::model::{TokenLogprob, TopLogprob};
use crate::session::InferenceSession;
use crate::weights::QuantizedWeights;

/// σ(z) = 1 / (1 + e^{−z}) — tempura serves under its own exp (the
/// train→serve transcendental seam is MEASURED by the bridge oracle,
/// never assumed; see #62 §6 wall 2).
#[inline]
fn sigmoid_f32(z: f32) -> f32 {
    1.0 / (1.0 + (-z).exp())
}

/// SiLU(z) = z · σ(z) — the paper's τ.
#[inline]
fn silu_f32(z: f32) -> f32 {
    z * sigmoid_f32(z)
}

/// RMSNorm with the reference's exact f32 op order (dashi's
/// `rmsnorm_forward_f32`): mean-square over ascending index, ONE
/// reciprocal-sqrt, then `out[i] = w[i] * s * x[i]` (w·s first).
#[inline]
fn rmsnorm_f32(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    debug_assert_eq!(x.len(), w.len());
    debug_assert_eq!(x.len(), out.len());
    let n = x.len() as f32;
    let mut ms = 0.0f32;
    for &xi in x {
        ms += xi * xi;
    }
    ms /= n;
    let s = 1.0f32 / (ms + eps).sqrt();
    for i in 0..x.len() {
        out[i] = w[i] * s * x[i];
    }
}

/// y[e] = Σ_i w[e·k + i] · v[i], ascending i (the reference
/// `linear_forward` order; the ternary accumulate differs only in the
/// single trailing scale multiply — the stage-1 band absorbs it).
#[inline]
fn matvec(w: &[f32], v: &[f32], k: usize, y: &mut [f32]) {
    debug_assert_eq!(w.len(), y.len() * k);
    debug_assert_eq!(v.len(), k);
    for e in 0..y.len() {
        let mut acc = 0.0f32;
        let row = &w[e * k..(e + 1) * k];
        for i in 0..k {
            acc += row[i] * v[i];
        }
        y[e] = acc;
    }
}

/// The per-session MLGRU state carrier (the `DeltaNetState` pattern at
/// [d]/layer — kilobytes): one f32 row per layer, generation-keyed for
/// session-identity (pointer identity alone is ABA-fragile), reset to
/// zeros at position 0 (`h_{-1} = 0` — the pinned
/// `matmulfree.mixer.initial_state = "zeros"` contract).
pub struct MlgruState {
    states: Vec<Vec<f32>>,
    /// Session-identity generation (mirrors `DeltaNetState::generation`).
    pub generation: u64,
}

static MLGRU_GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl MlgruState {
    pub fn new(config: &ModelConfig) -> Self {
        let d = config.hidden_size;
        let states = (0..config.num_layers).map(|_| vec![0.0f32; d]).collect();
        Self {
            states,
            generation: MLGRU_GENERATION.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        }
    }

    /// Zero every layer's state (a fresh context re-seeds h_{-1} = 0).
    pub fn reset(&mut self) {
        for s in &mut self.states {
            s.iter_mut().for_each(|x| *x = 0.0);
        }
    }

    pub fn state(&self, layer: usize) -> &[f32] {
        &self.states[layer]
    }

    pub fn state_mut(&mut self, layer: usize) -> &mut [f32] {
        &mut self.states[layer]
    }

    pub fn num_layers(&self) -> usize {
        self.states.len()
    }

    pub fn dim(&self) -> usize {
        self.states.first().map(|s| s.len()).unwrap_or(0)
    }
}

/// One BitLinear projection: dequantized weight (row-major [out, in]),
/// input-side RMSNorm gain, and (mixer only) bias.
struct MlgruProj {
    w: Vec<f32>,
    gain: Vec<f32>,
    bias: Vec<f32>,
}

/// One layer's weights (20 tensors — the M2 contract inventory).
struct MlgruLayerWeights {
    mixer_norm: Vec<f32>,
    f: MlgruProj,
    c: MlgruProj,
    g: MlgruProj,
    o: MlgruProj,
    ffn_norm: Vec<f32>,
    gate: MlgruProj,
    up: MlgruProj,
    down: MlgruProj,
}

/// The dequantized tensor surface (both GGUF flavors land here: F32
/// tensors pass through, TQ2_0 unpack through the typed registry's
/// C-vector-gated decoder — at the anchor's d=128 the k-axis grain
/// routes the packed flavor through this same dequantized path, the
/// recorded M2 loader route).
pub struct MlgruWeights {
    tok_emb: Vec<f32>,
    layers: Vec<MlgruLayerWeights>,
    output_norm: Vec<f32>,
    lm_head: Vec<f32>,
}

impl MlgruWeights {
    /// Extract + verify the full inventory from a `QuantizedWeights`.
    /// Fails CLOSED: a missing tensor, a wrong element count, or a
    /// dtype this family does not serve is an explicit error naming the
    /// tensor — never a silent zero-fill.
    pub fn from_quantized_weights(
        config: &ModelConfig,
        qw: &QuantizedWeights,
    ) -> Result<Self, String> {
        let d = config.hidden_size;
        let ffn = config.intermediate_size;
        let vocab = config.vocab_size;

        let get = |name: &str, expect: usize| -> Result<Vec<f32>, String> {
            if let Some(t) = qw.get_f32(name) {
                if t.len() != expect {
                    return Err(format!("{name}: {} elements, expected {expect}", t.len()));
                }
                return Ok(t.to_vec());
            }
            if let Some((dtype, bytes)) = qw.get_typed(name) {
                if !matches!(
                    dtype,
                    tempura_kernels::ggml::GgmlType::F32 | tempura_kernels::ggml::GgmlType::TQ2_0
                ) {
                    return Err(format!(
                        "{name}: dtype {dtype:?} is not servable by the MLGRU v1 \
                         (F32 + TQ2_0 only)"
                    ));
                }
                if bytes.len() % 4 != 0 && dtype == tempura_kernels::ggml::GgmlType::F32 {
                    return Err(format!(
                        "{name}: F32 byte length {} not a multiple of 4",
                        bytes.len()
                    ));
                }
                let want_bytes = if dtype == tempura_kernels::ggml::GgmlType::F32 {
                    expect * 4
                } else {
                    // TQ2_0: 256-element blocks of 66 bytes.
                    if expect % 256 != 0 {
                        return Err(format!(
                            "{name}: TQ2_0 element count {expect} is not a 256 multiple \
                             (the ggml block geometry)"
                        ));
                    }
                    (expect / 256) * 66
                };
                if bytes.len() != want_bytes {
                    return Err(format!(
                        "{name}: {} bytes, expected {want_bytes} for {expect} elements",
                        bytes.len()
                    ));
                }
                let t = tempura_kernels::ggml::dequantize::dequantize_to_f32(dtype, bytes, expect);
                return Ok(t);
            }
            Err(format!(
                "{name}: missing (the M2 43-tensor inventory is required)"
            ))
        };

        let proj =
            |prefix: &str, out: usize, inp: usize, bias: bool| -> Result<MlgruProj, String> {
                Ok(MlgruProj {
                    w: get(&format!("{prefix}.weight"), out * inp)?,
                    gain: get(&format!("{prefix}_sub_norm.weight"), inp)?,
                    bias: if bias {
                        get(&format!("{prefix}.bias"), out)?
                    } else {
                        Vec::new()
                    },
                })
            };

        let mut layers = Vec::with_capacity(config.num_layers);
        for l in 0..config.num_layers {
            let p = format!("blk.{l}");
            layers.push(MlgruLayerWeights {
                mixer_norm: get(&format!("{p}.mixer_norm.weight"), d)?,
                f: proj(&format!("{p}.mlgru_f"), d, d, true)?,
                c: proj(&format!("{p}.mlgru_c"), d, d, true)?,
                g: proj(&format!("{p}.mlgru_g"), d, d, true)?,
                o: proj(&format!("{p}.mlgru_o"), d, d, true)?,
                ffn_norm: get(&format!("{p}.ffn_norm.weight"), d)?,
                gate: proj(&format!("{p}.ffn_gate"), ffn, d, false)?,
                up: proj(&format!("{p}.ffn_up"), ffn, d, false)?,
                down: proj(&format!("{p}.ffn_down"), d, ffn, false)?,
            });
        }

        Ok(MlgruWeights {
            tok_emb: get("token_embd.weight", vocab * d)?,
            layers,
            output_norm: get("output_norm.weight", d)?,
            lm_head: get("output.weight", vocab * d)?,
        })
    }
}

/// The CPU reference forward for the MLGRU family. Tier-1's reference:
/// T2's fast paths (ternary dispatch, GPU kernels) are gated against
/// THIS forward, so it stays the plain, order-faithful form.
pub struct MlgruModel {
    config: ModelConfig,
    weights: MlgruWeights,
    sampler: tempura_kernels::sampling::CpuSampler,
}

impl MlgruModel {
    /// Build from the parsed config + dequantized-weight view (the
    /// serving construction path — the same extraction `from_gguf`
    /// runs, split out for the server's build_gguf_model wiring).
    pub fn from_quantized_weights(
        config: ModelConfig,
        qw: &QuantizedWeights,
    ) -> Result<Self, String> {
        let weights = MlgruWeights::from_quantized_weights(&config, qw)?;
        Ok(Self {
            config,
            weights,
            sampler: tempura_kernels::sampling::CpuSampler,
        })
    }

    /// Load from a `matmulfree` GGUF (either flavor). Verifies the
    /// architecture arm first — fail closed rather than serving a
    /// transformer-shaped file through the recurrent forward.
    pub fn from_gguf(path: &std::path::Path) -> Result<Self, String> {
        let loader = crate::gguf_loader::GgufLoader::from_path_quantized(path)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if loader.config.architecture != crate::config::Architecture::MatmulFree {
            return Err(format!(
                "{}: architecture {:?} is not matmulfree",
                path.display(),
                loader.config.architecture
            ));
        }
        let dims_ok = Self::verify_ne_dims(&loader)?;
        if !dims_ok {
            return Err(format!(
                "{}: tensor ne dims violate the [in, out] contract",
                path.display()
            ));
        }
        let config = loader.config.clone();
        let qw = loader.to_quantized_weights();
        Self::from_quantized_weights(config, &qw)
    }

    /// The ne-dims gate: every projection must carry ne = [in, out]
    /// (row-major [out, in], zero transposes). Element counts cannot
    /// catch a transposed square (d×d) — the dims can.
    fn verify_ne_dims(loader: &crate::gguf_loader::GgufLoader) -> Result<bool, String> {
        let cfg = &loader.config;
        let d = cfg.hidden_size;
        let ffn = cfg.intermediate_size;
        let vocab = cfg.vocab_size;
        let expect = |name: &str, want: &[u64]| -> Result<bool, String> {
            match loader.tensor_dims(name) {
                Some(ne) => Ok(ne == want),
                None => Err(format!("{name}: no dims recorded (not a parsed tensor)")),
            }
        };
        // token_embd/output: ne = [d, vocab].
        if !expect("token_embd.weight", &[d as u64, vocab as u64])?
            || !expect("output.weight", &[d as u64, vocab as u64])?
        {
            return Ok(false);
        }
        for l in 0..cfg.num_layers {
            let p = format!("blk.{l}");
            for x in ["mlgru_f", "mlgru_c", "mlgru_g", "mlgru_o"] {
                if !expect(&format!("{p}.{x}.weight"), &[d as u64, d as u64])? {
                    return Ok(false);
                }
            }
            for x in ["ffn_gate", "ffn_up"] {
                if !expect(&format!("{p}.{x}.weight"), &[d as u64, ffn as u64])? {
                    return Ok(false);
                }
            }
            if !expect(&format!("{p}.ffn_down.weight"), &[ffn as u64, d as u64])? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// The forward core: advances the carried state over `token_ids`
    /// (t ASCENDING — the recurrence order) and returns the LAST
    /// position's logits. `state` is the session's carrier; the caller
    /// owns the position-0 reset (h_{-1} = 0).
    fn forward_rows(&self, state: &mut MlgruState, token_ids: &[u32]) -> Result<Vec<f32>, String> {
        let d = self.config.hidden_size;
        let ffn = self.config.intermediate_size;
        let vocab = self.config.vocab_size;
        let eps = self.config.layer_norm_eps;
        let t_len = token_ids.len();
        if t_len == 0 {
            return Err("the MLGRU forward needs at least one token".into());
        }
        for &t in token_ids {
            if t as usize >= vocab {
                return Err(format!("token {t} out of vocab {vocab}"));
            }
        }
        if state.num_layers() != self.config.num_layers || state.dim() != d {
            return Err(format!(
                "session state {}x{} does not match the model {}x{}",
                state.num_layers(),
                state.dim(),
                self.config.num_layers,
                d
            ));
        }

        let w = &self.weights;

        // Embedding lookup: tok_emb rows are [d] per token
        // (ne = [d, vocab] → row-major [vocab, d]).
        let mut x = vec![0.0f32; t_len * d];
        for (t, &tok) in token_ids.iter().enumerate() {
            x[t * d..(t + 1) * d].copy_from_slice(&w.tok_emb[tok as usize * d..][..d]);
        }

        let mut n1 = vec![0.0f32; d];
        let mut nf = vec![0.0f32; d];
        let mut nc = vec![0.0f32; d];
        let mut n_g = vec![0.0f32; d];
        let mut a_f = vec![0.0f32; d];
        let mut a_c = vec![0.0f32; d];
        let mut a_g = vec![0.0f32; d];
        let mut op = vec![0.0f32; d];
        let mut no = vec![0.0f32; d];
        let mut o_row = vec![0.0f32; d];
        let mut n2 = vec![0.0f32; d];
        let mut ngate = vec![0.0f32; d];
        let mut nup = vec![0.0f32; d];
        let mut gt = vec![0.0f32; ffn];
        let mut up = vec![0.0f32; ffn];
        let mut p_val = vec![0.0f32; ffn];
        let mut nd = vec![0.0f32; ffn];
        let mut d_row = vec![0.0f32; d];

        for (li, lw) in w.layers.iter().enumerate() {
            // The carried state crosses chunk boundaries: h lives in the
            // session, advanced one token at a time over the WHOLE
            // (multi-chunk) context.
            for t in 0..t_len {
                let x_row = &x[t * d..(t + 1) * d];

                // n1 = RMSNorm_mixer(x)
                rmsnorm_f32(x_row, &lw.mixer_norm, eps, &mut n1);

                // a_{f,c,g} = BitLinear(n1) + b — the input-side sub-norm
                // (gain) sits INSIDE each BitLinear, per the paper.
                rmsnorm_f32(&n1, &lw.f.gain, eps, &mut nf);
                matvec(&lw.f.w, &nf, d, &mut a_f);
                rmsnorm_f32(&n1, &lw.c.gain, eps, &mut nc);
                matvec(&lw.c.w, &nc, d, &mut a_c);
                rmsnorm_f32(&n1, &lw.g.gain, eps, &mut n_g);
                matvec(&lw.g.w, &n_g, d, &mut a_g);
                for e in 0..d {
                    a_f[e] += lw.f.bias[e];
                    a_c[e] += lw.c.bias[e];
                    a_g[e] += lw.g.bias[e];
                }

                // The recurrence (the paper's MLGRU; h_{-1} = 0 seeded by
                // the position-0 reset):
                //   f = σ(a_f); c = SiLU(a_c)
                //   h = f·h_prev + (1−f)·c;  op = a_g ⊙ σ(h)
                let h_prev = state.state(li).to_vec();
                let h = state.state_mut(li);
                for e in 0..d {
                    let f_gate = sigmoid_f32(a_f[e]);
                    let c_val = silu_f32(a_c[e]);
                    let h_new = f_gate * h_prev[e] + (1.0 - f_gate) * c_val;
                    h[e] = h_new;
                    op[e] = a_g[e] * sigmoid_f32(h_new);
                }

                // o = BitLinear_o(op) + b_o;  resid = resid + (o + b_o)
                // (bias folded into the block output BEFORE the residual
                // add — the reference's exact order).
                rmsnorm_f32(&op, &lw.o.gain, eps, &mut no);
                matvec(&lw.o.w, &no, d, &mut o_row);
                for e in 0..d {
                    x[t * d + e] = x[t * d + e] + (o_row[e] + lw.o.bias[e]);
                }

                // n2 = RMSNorm_ffn(resid)
                rmsnorm_f32(&x[t * d..(t + 1) * d], &lw.ffn_norm, eps, &mut n2);

                // FFN: down(SiLU(gate(n2)) ⊙ up(n2)) — no biases.
                rmsnorm_f32(&n2, &lw.gate.gain, eps, &mut ngate);
                matvec(&lw.gate.w, &ngate, d, &mut gt);
                rmsnorm_f32(&n2, &lw.up.gain, eps, &mut nup);
                matvec(&lw.up.w, &nup, d, &mut up);
                for e in 0..ffn {
                    p_val[e] = silu_f32(gt[e]) * up[e];
                }
                rmsnorm_f32(&p_val, &lw.down.gain, eps, &mut nd);
                matvec(&lw.down.w, &nd, ffn, &mut d_row);
                for e in 0..d {
                    x[t * d + e] = x[t * d + e] + d_row[e];
                }
            }
        }

        // logits = lm_head(RMSNorm_final(x[T-1])) — the F32 un-embedding
        // (dashi keeps lm_head f32; the reference's ternarized-lm_head
        // divergence is honored, not assumed).
        let mut normed = vec![0.0f32; d];
        rmsnorm_f32(
            &x[(t_len - 1) * d..t_len * d],
            &w.output_norm,
            eps,
            &mut normed,
        );
        let mut logits = vec![0.0f32; vocab];
        matvec(&w.lm_head, &normed, d, &mut logits);
        Ok(logits)
    }
}

impl crate::model::InferenceModel for MlgruModel {
    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn has_weights(&self) -> bool {
        true
    }

    fn forward(&self, session: &mut InferenceSession, token_ids: &[u32]) -> Vec<f32> {
        // Fresh context iff the session sits at position 0 (both the
        // eval's fresh-session-per-chunk AND serving's chunked prefill
        // — chunk 2+ CONTINUES at position > 0, the npu bridge's
        // contract).
        if session.position == 0 {
            if let Some(st) = session.mlgru_state.as_mut() {
                st.reset();
            }
        }
        let state = session
            .mlgru_state
            .get_or_insert_with(|| MlgruState::new(&self.config));
        let logits = self
            .forward_rows(state, token_ids)
            .expect("the MLGRU forward is shape-checked against the config");
        session.position += token_ids.len();
        logits
    }

    fn sample_from_logits(
        &self,
        logits: &[f32],
        params: &tempura_kernels::SamplingParams,
        session: &mut InferenceSession,
    ) -> u32 {
        // The same sampler machinery the CPU model runs (the npu bridge
        // precedent: the fused top-k-heap decode sampler + the exact
        // full-path greedy semantics).
        use tempura_kernels::Sampler as _;
        if params.temperature != 0.0 {
            let rng = &mut session.rng;
            if let Some(tok) = self
                .sampler
                .sample_from_logits(logits, params, Some(&mut *rng))
            {
                return tok;
            }
            let mut probs = vec![0.0f32; logits.len()];
            self.sampler.apply(logits, &mut probs, params).unwrap();
            return self.sampler.sample_token(&probs, Some(rng));
        }
        let mut probs = vec![0.0f32; logits.len()];
        self.sampler.apply(logits, &mut probs, params).unwrap();
        self.sampler.sample_token(&probs, None)
    }

    fn generate(
        &self,
        session: &mut InferenceSession,
        token_ids: &[u32],
        max_new_tokens: usize,
        params: &tempura_kernels::SamplingParams,
        eos_token: Option<u32>,
    ) -> Vec<u32> {
        if max_new_tokens == 0 {
            return Vec::new();
        }
        let greedy = params.temperature == 0.0
            && params.presence_penalty == 0.0
            && params.frequency_penalty == 0.0;
        let mut logits = self.forward(session, token_ids);
        let first = if greedy {
            crate::model::argmax(&logits)
        } else {
            self.sample_from_logits(&logits, params, session)
        };
        let mut generated = vec![first];
        while generated.len() < max_new_tokens {
            if eos_token == Some(*generated.last().unwrap()) {
                break;
            }
            let last = *generated.last().unwrap();
            logits = self.forward(session, &[last]);
            let tok = if greedy {
                crate::model::argmax(&logits)
            } else {
                params.apply_penalties(&mut logits, &generated);
                self.sample_from_logits(&logits, params, session)
            };
            generated.push(tok);
        }
        generated
    }

    fn generate_with_logprobs(
        &self,
        session: &mut InferenceSession,
        token_ids: &[u32],
        max_new_tokens: usize,
        params: &tempura_kernels::SamplingParams,
        eos_token: Option<u32>,
        top_n: usize,
    ) -> (Vec<u32>, Vec<TokenLogprob>) {
        let mut generated = Vec::new();
        let mut logprobs = Vec::new();
        if max_new_tokens == 0 {
            return (generated, logprobs);
        }
        use tempura_kernels::Sampler as _;
        let mut logits = self.forward(session, token_ids);
        let mut probs = vec![0.0f32; logits.len()];
        self.sampler.apply(&logits, &mut probs, params).unwrap();
        let rng_ref: Option<&mut dyn rand::RngCore> = if params.temperature == 0.0 {
            None
        } else {
            Some(&mut session.rng)
        };
        let tok = self.sampler.sample_token(&probs, rng_ref);
        logprobs.push(extract_logprob(&probs, tok, top_n));
        generated.push(tok);
        while generated.len() < max_new_tokens {
            if eos_token == Some(*generated.last().unwrap()) {
                break;
            }
            let last = *generated.last().unwrap();
            logits = self.forward(session, &[last]);
            params.apply_penalties(&mut logits, &generated);
            self.sampler.apply(&logits, &mut probs, params).unwrap();
            let rng_ref: Option<&mut dyn rand::RngCore> = if params.temperature == 0.0 {
                None
            } else {
                Some(&mut session.rng)
            };
            let tok = self.sampler.sample_token(&probs, rng_ref);
            logprobs.push(extract_logprob(&probs, tok, top_n));
            generated.push(tok);
        }
        (generated, logprobs)
    }

    fn generate_with_callback(
        &self,
        session: &mut InferenceSession,
        token_ids: &[u32],
        max_new_tokens: usize,
        params: &tempura_kernels::SamplingParams,
        eos_token: Option<u32>,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Vec<u32> {
        let mut generated = Vec::new();
        let mut logits = self.forward(session, token_ids);
        let tok = self.sample_from_logits(&logits, params, session);
        generated.push(tok);
        if !on_token(tok) || max_new_tokens == 0 {
            return generated;
        }
        while generated.len() < max_new_tokens {
            if eos_token == Some(*generated.last().unwrap()) {
                break;
            }
            let last = *generated.last().unwrap();
            logits = self.forward(session, &[last]);
            let tok = self.sample_from_logits(&logits, params, session);
            generated.push(tok);
            if !on_token(tok) {
                break;
            }
        }
        generated
    }

    fn generate_guided(
        &self,
        session: &mut InferenceSession,
        token_ids: &[u32],
        max_new_tokens: usize,
        params: &tempura_kernels::SamplingParams,
        eos_token: Option<u32>,
        decoder: &mut dyn tempura_kernels::GuidedDecoder,
    ) -> Vec<u32> {
        let mut generated = Vec::new();
        let mut logits = self.forward(session, token_ids);
        decoder.mask_logits(&generated, &mut logits);
        let tok = self.sample_from_logits(&logits, params, session);
        generated.push(tok);
        while generated.len() < max_new_tokens {
            if eos_token == Some(*generated.last().unwrap()) {
                break;
            }
            let last = *generated.last().unwrap();
            logits = self.forward(session, &[last]);
            decoder.mask_logits(&generated, &mut logits);
            let tok = self.sample_from_logits(&logits, params, session);
            generated.push(tok);
        }
        generated
    }

    /// Serving prefix-cache reuse is sound only when the session state
    /// at position N is fully captured by the session's `KvCache`. The
    /// MLGRU's context lives in the recurrent state ([d]/layer), which
    /// a probe hit does NOT reseed — a hit must degrade to a full
    /// re-prefill (the npu bridge's exclusion, the same structural
    /// reason: state ≠ KV).
    fn prefix_cache_eligible(&self) -> bool {
        false
    }

    fn load_weights(
        &mut self,
        _loader: &dyn crate::loader::WeightLoader,
    ) -> Result<(), crate::weights::WeightsError> {
        Err(crate::weights::WeightsError::MissingTensor(
            "the MLGRU family loads the matmulfree GGUF contract \
             (MlgruModel::from_gguf), not generic weight tensors"
                .into(),
        ))
    }
}

/// The npu bridge's logprob extractor (mirrored verbatim).
fn extract_logprob(probs: &[f32], token_id: u32, top_n: usize) -> TokenLogprob {
    let logprob = if probs[token_id as usize] > 0.0 {
        probs[token_id as usize].ln()
    } else {
        f32::NEG_INFINITY
    };
    let mut indexed: Vec<(u32, f32)> = probs
        .iter()
        .enumerate()
        .filter(|(_, &p)| p > 0.0)
        .map(|(i, &p)| (i as u32, p))
        .collect();
    indexed.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let top_logprobs: Vec<TopLogprob> = indexed
        .iter()
        .take(top_n.min(20))
        .map(|&(id, p)| TopLogprob {
            token_id: id,
            logprob: p.ln(),
        })
        .collect();
    TokenLogprob {
        token_id,
        logprob,
        top_logprobs,
    }
}
