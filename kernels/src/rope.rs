use crate::Result;
pub use crate::RoPE;
#[cfg(target_arch = "x86_64")]
use std::arch::is_x86_feature_detected;

#[cfg(all(feature = "cuda", not(feature = "cutile")))]
use cuda_core::DeviceBuffer;

#[cfg(feature = "cpu")]
pub struct CpuRoPE;

/// The two value classes `CpuRoPE` can serve (SCAFFOLD SIMD R2).
#[cfg(feature = "cpu")]
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum CpuRopeArm {
    /// ggml's `ggml_rope_cache_init` theta progression (the upstream
    /// rope_cache_init shape): per token the thetas are built by repeated
    /// multiplication (`theta *= theta_scale`,
    /// `theta_scale = powf(base, -2/n_dims)`), ONE cos/sin per
    /// (pair, token) computed once and reused across every head --
    /// upstream computes the per-position cache once per seq index
    /// (`last_i2 != i2`) and serves every head (`i1`) from it.
    /// VALUE-CLASS change vs `Powf`: progressive-multiplied thetas round
    /// differently from per-pair `powf` (different results in bits,
    /// genuinely different values). Pinned BIT-EXACT vs the C
    /// transcription of upstream's cache-init at the standard config
    /// (rope_cache_init_{cos,sin}_ref.bin); `Powf` is the class every
    /// standing fingerprint was computed with.
    ThetaProgression,
    /// The per-(token, head, pair) `pos / theta.powf(2d/head_dim)` chain:
    /// a powf + cos + sin per (token, head, pair), 34x the trig of the
    /// progression form at pp512 shapes. TEMPURA_NO_ROPE_CACHE=1 restores
    /// this arm bit-exactly at every call site.
    Powf,
}

// Reachability instrumentation: the armed arm is a VALUE-CLASS change,
// so the bisect wiring tests assert these counters (not just outputs)
// to prove the env reaches the dispatch. Bumped once per forward call,
// never per token.
#[cfg(feature = "cpu")]
pub static ROPE_THETA_CALLS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
#[cfg(feature = "cpu")]
pub static ROPE_POWF_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(feature = "cpu")]
static ROPE_CACHE_ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

#[cfg(feature = "cpu")]
fn rope_env_flag(name: &str) -> bool {
    std::env::var(name).map(|v| v != "0").unwrap_or(false)
}

/// TEMPURA_NO_ROPE_CACHE=1: the `Powf` arm serves (the pre-R2 class,
/// bit-exact -- every standing fingerprint reproduces).
#[cfg(feature = "cpu")]
fn rope_cache_enabled() -> bool {
    *ROPE_CACHE_ENABLED.get_or_init(|| !rope_env_flag("TEMPURA_NO_ROPE_CACHE"))
}

/// The theta-progression body, generic over the cache buffers (the
/// stack-inline and Vec fallback arms share this ONE body -- the
/// kani/verus shards cover it once).
#[cfg(feature = "cpu")]
fn rope_theta_body(
    x: &mut [f32],
    batch: usize,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    positions: &[u32],
    theta_scale: f32,
    attn_factor: f32,
    cos_cache: &mut [f32],
    sin_cache: &mut [f32],
) {
    let half_dim = head_dim / 2;
    for b in 0..batch {
        for s in 0..seq_len {
            let pos = positions[b * seq_len + s] as f32;
            let mut th = pos;
            for d in 0..half_dim {
                cos_cache[d] = th.cos() * attn_factor;
                sin_cache[d] = th.sin() * attn_factor;
                th *= theta_scale;
            }
            for h in 0..num_heads {
                let offset = ((b * seq_len + s) * num_heads + h) * head_dim;
                for d in 0..half_dim {
                    let cos_val = cos_cache[d];
                    let sin_val = sin_cache[d];
                    let x0 = x[offset + d];
                    let x1 = x[offset + d + half_dim];
                    x[offset + d] = x0 * cos_val - x1 * sin_val;
                    x[offset + d + half_dim] = x0 * sin_val + x1 * cos_val;
                }
            }
        }
    }
}

/// The forced-arm twin carrying both bodies: cross-arm proofs and the
/// crossval oracle call this directly, immune to the OnceLock bisect.
#[cfg(feature = "cpu")]
pub fn cpu_rope_forward_forced(
    arm: CpuRopeArm,
    x: &mut [f32],
    batch: usize,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    positions: &[u32],
    theta: f32,
    attn_factor: f32,
) -> Result<()> {
    let half_dim = head_dim / 2;

    match arm {
        CpuRopeArm::ThetaProgression => {
            // ggml rope_cache_init, standard config (freq_scale=1, no
            // freq factors, ext_factor=0): theta starts at the position
            // and multiplies by theta_scale per pair; mscale
            // (attn_factor) multiplies the cos/sin MAGNITUDE, never the
            // angle. One cos/sin per (pair, token) -- the per-token
            // buffer is the reuse-across-heads cache. The buffer is
            // stack-inline up to head_dim 256 (every live model family;
            // decode calls this twice per layer, so a heap alloc would
            // sit in the hot path); Vec fallback beyond.
            let theta_scale: f32 = theta.powf(-2.0 / head_dim as f32);
            const MAX_INLINE_PAIRS: usize = 128;
            if half_dim <= MAX_INLINE_PAIRS {
                let mut cos_cache = [0.0f32; MAX_INLINE_PAIRS];
                let mut sin_cache = [0.0f32; MAX_INLINE_PAIRS];
                rope_theta_body(
                    x,
                    batch,
                    seq_len,
                    num_heads,
                    head_dim,
                    positions,
                    theta_scale,
                    attn_factor,
                    &mut cos_cache[..half_dim],
                    &mut sin_cache[..half_dim],
                );
            } else {
                let mut cos_cache = vec![0.0f32; half_dim];
                let mut sin_cache = vec![0.0f32; half_dim];
                rope_theta_body(
                    x,
                    batch,
                    seq_len,
                    num_heads,
                    head_dim,
                    positions,
                    theta_scale,
                    attn_factor,
                    &mut cos_cache,
                    &mut sin_cache,
                );
            }
        }
        CpuRopeArm::Powf => {
            for b in 0..batch {
                for s in 0..seq_len {
                    let pos = positions[b * seq_len + s] as f32;
                    for h in 0..num_heads {
                        let offset = ((b * seq_len + s) * num_heads + h) * head_dim;
                        for d in 0..half_dim {
                            let freq = pos / theta.powf(2.0 * d as f32 / head_dim as f32);
                            // attn_factor is the ggml mscale (Phi longrope,
                            // YaRN): cos/sin magnitude, never the angle.
                            let cos_val = freq.cos() * attn_factor;
                            let sin_val = freq.sin() * attn_factor;

                            let x0 = x[offset + d];
                            let x1 = x[offset + d + half_dim];
                            x[offset + d] = x0 * cos_val - x1 * sin_val;
                            x[offset + d + half_dim] = x0 * sin_val + x1 * cos_val;
                        }
                    }
                }
            }
        }
    }

    Ok(())
}

#[cfg(feature = "cpu")]
impl RoPE for CpuRoPE {
    fn verification_tier(&self) -> crate::VerificationTier {
        crate::VerificationTier::Proven
    }

    fn forward(
        &self,
        x: &mut [f32],
        batch: usize,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        positions: &[u32],
        theta: f32,
        attn_factor: f32,
    ) -> Result<()> {
        // Resolve the arm ONCE per call (the OnceLock bisect caches the
        // env), count the arm that served, then run the forced body.
        let arm = if rope_cache_enabled() {
            CpuRopeArm::ThetaProgression
        } else {
            CpuRopeArm::Powf
        };
        match arm {
            CpuRopeArm::ThetaProgression => {
                ROPE_THETA_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            }
            CpuRopeArm::Powf => ROPE_POWF_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        };
        cpu_rope_forward_forced(
            arm,
            x,
            batch,
            seq_len,
            num_heads,
            head_dim,
            positions,
            theta,
            attn_factor,
        )
    }
}

/// The theta-progression arm as its own kernel type (the R2 registry
/// pair). NOTE the inverted roles: THIS arm is the reference class now
/// -- bit-exact vs ggml's own rope_cache_init at the standard config
/// (the rope_cache_init_{cos,sin}_ref.bin oracle) -- and the historical
/// `Powf` arm documents the measured class band against it.
#[cfg(feature = "cpu")]
pub struct CpuRoPETheta;

#[cfg(feature = "cpu")]
impl RoPE for CpuRoPETheta {
    fn verification_tier(&self) -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }

    fn forward(
        &self,
        x: &mut [f32],
        batch: usize,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        positions: &[u32],
        theta: f32,
        attn_factor: f32,
    ) -> Result<()> {
        cpu_rope_forward_forced(
            CpuRopeArm::ThetaProgression,
            x,
            batch,
            seq_len,
            num_heads,
            head_dim,
            positions,
            theta,
            attn_factor,
        )
    }
}

/// The per-(token, head, pair) powf arm as its own kernel type: the
/// pre-R2 class, the arm every standing fingerprint was computed with.
#[cfg(feature = "cpu")]
pub struct CpuRoPEPowf;

#[cfg(feature = "cpu")]
impl RoPE for CpuRoPEPowf {
    fn verification_tier(&self) -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }

    fn forward(
        &self,
        x: &mut [f32],
        batch: usize,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        positions: &[u32],
        theta: f32,
        attn_factor: f32,
    ) -> Result<()> {
        cpu_rope_forward_forced(
            CpuRopeArm::Powf,
            x,
            batch,
            seq_len,
            num_heads,
            head_dim,
            positions,
            theta,
            attn_factor,
        )
    }
}

#[cfg(feature = "cpu")]
impl crate::VerifiedEquivalent<CpuRoPEPowf> for CpuRoPETheta {
    /// The VALUE-CLASS band of the R2 swap (BANDED, never 0.0: the
    /// classes differ in bits -- 157/512 values at the oracle positions,
    /// first counterexample (pos=1, pair=9)). The reference direction is
    /// INVERTED vs the usual row: CpuRoPETheta is pinned BIT-EXACT vs
    /// ggml's rope_cache_init (the C-transcription oracle), so this
    /// bound documents how far the historical powf class sits from
    /// upstream's own values. It grows with the angle: ~1e-7 at
    /// compare_rope's small positions, max_abs 1.7e-3 at pos 262144
    /// (the kernels-side counterexample test records the full ladder).
    fn max_relative_error() -> f64 {
        1e-5
    }

    fn proof_name() -> &'static str {
        "crossval:ggml_crossval_rope_cache_init_bitexact (bit-exact vs upstream rope_cache_init) + \
         kani:tempura-kernels::rope_theta_cache_index_bounds + \
         kani:tempura-kernels::rope_theta_arm_no_panic"
    }

    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }
}

/// f16-native RoPE: reads f16 input, applies rotation with f32 sin/cos,
/// writes f16 output. For research into full f16 inference pipelines.
/// Enable with TEMPURA_F16_PIPE=1.
#[cfg(feature = "cpu")]
pub fn rope_forward_f16(
    x_f16: &mut [u16],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    positions: &[u32],
    freq_base: f32,
) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("f16c") {
        unsafe {
            rope_forward_f16_f16c(x_f16, seq_len, num_heads, head_dim, positions, freq_base);
        }
        return;
    }
    rope_forward_f16_scalar(x_f16, seq_len, num_heads, head_dim, positions, freq_base);
}

#[cfg(all(feature = "cpu", target_arch = "x86_64"))]
#[target_feature(enable = "f16c")]
unsafe fn rope_forward_f16_f16c(
    x_f16: &mut [u16],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    positions: &[u32],
    freq_base: f32,
) {
    use std::arch::x86_64::*;
    let theta_scale: f32 = freq_base.powf(-2.0 / head_dim as f32);
    for s in 0..seq_len {
        let p = positions[s] as f32;
        let mut theta: f32 = p;
        for i0 in (0..head_dim).step_by(2) {
            let cos_theta = theta.cos();
            let sin_theta = theta.sin();
            for h in 0..num_heads {
                let offset = (s * num_heads + h) * head_dim;
                let h0 = _mm_set1_epi16(x_f16[offset + i0] as i16);
                let h1 = _mm_set1_epi16(x_f16[offset + i0 + 1] as i16);
                let x0 = _mm_cvtss_f32(_mm_cvtph_ps(h0));
                let x1 = _mm_cvtss_f32(_mm_cvtph_ps(h1));
                let r0 = x0 * cos_theta - x1 * sin_theta;
                let r1 = x0 * sin_theta + x1 * cos_theta;
                x_f16[offset + i0] =
                    _mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(r0), _MM_FROUND_TO_NEAREST_INT), 0)
                        as u16;
                x_f16[offset + i0 + 1] =
                    _mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(r1), _MM_FROUND_TO_NEAREST_INT), 0)
                        as u16;
            }
            theta *= theta_scale;
        }
    }
}

#[cfg(feature = "cpu")]
fn rope_forward_f16_scalar(
    x_f16: &mut [u16],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    positions: &[u32],
    freq_base: f32,
) {
    let theta_scale: f32 = freq_base.powf(-2.0 / head_dim as f32);
    for s in 0..seq_len {
        let p = positions[s] as f32;
        let mut theta: f32 = p;
        for i0 in (0..head_dim).step_by(2) {
            let cos_theta = theta.cos();
            let sin_theta = theta.sin();
            for h in 0..num_heads {
                let offset = (s * num_heads + h) * head_dim;
                let x0 = f16_to_f32_hw(x_f16[offset + i0]);
                let x1 = f16_to_f32_hw(x_f16[offset + i0 + 1]);
                x_f16[offset + i0] = f32_to_f16_hw(x0 * cos_theta - x1 * sin_theta);
                x_f16[offset + i0 + 1] = f32_to_f16_hw(x0 * sin_theta + x1 * cos_theta);
            }
            theta *= theta_scale;
        }
    }
}

/// Fused f32->RoPE->f16: reads f32, applies rotation, writes f16.
#[cfg(feature = "cpu")]
pub fn rope_f32_to_f16(
    x: &[f32],
    out_f16: &mut [u16],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    positions: &[u32],
    freq_base: f32,
) {
    let theta_scale: f32 = freq_base.powf(-2.0 / head_dim as f32);

    for s in 0..seq_len {
        let p = positions[s] as f32;
        let mut theta: f32 = p;

        for i0 in (0..head_dim).step_by(2) {
            let cos_theta = theta.cos();
            let sin_theta = theta.sin();

            for h in 0..num_heads {
                let offset = (s * num_heads + h) * head_dim;
                let x0 = x[offset + i0];
                let x1 = x[offset + i0 + 1];
                out_f16[offset + i0] = f32_to_f16_hw(x0 * cos_theta - x1 * sin_theta);
                out_f16[offset + i0 + 1] = f32_to_f16_hw(x0 * sin_theta + x1 * cos_theta);
            }

            theta *= theta_scale;
        }
    }
}

#[cfg(feature = "cpu")]
#[inline(always)]
fn f16_to_f32_hw(bits: u16) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("f16c") {
            return unsafe {
                use std::arch::x86_64::*;
                let h = _mm_set1_epi16(bits as i16);
                _mm_cvtss_f32(_mm_cvtph_ps(h))
            };
        }
    }
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x3ff) as u32;
    if exp == 0 {
        f32::from_bits(sign << 31)
    } else if exp == 31 {
        f32::from_bits((sign << 31) | (0xff << 23) | (frac << 13))
    } else {
        f32::from_bits((sign << 31) | ((exp + 112) << 23) | (frac << 13))
    }
}

#[cfg(feature = "cpu")]
#[inline(always)]
fn f32_to_f16_hw(v: f32) -> u16 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("f16c") {
            return unsafe {
                use std::arch::x86_64::*;
                let xv = _mm_set_ss(v);
                _mm_extract_epi16(_mm_cvtps_ph(xv, _MM_FROUND_TO_NEAREST_INT), 0) as u16
            };
        }
    }
    let bits = v.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let frac = (bits >> 13) & 0x3ff;
    if exp <= 0 {
        sign as u16
    } else if exp >= 31 {
        (sign | 0x7c00) as u16
    } else {
        (sign | ((exp as u32) << 10) | frac) as u16
    }
}

#[cfg(feature = "cpu")]
pub struct CpuRoPETable {
    pub table: Vec<f32>,
    pub head_dim: usize,
}

#[cfg(feature = "cpu")]
impl CpuRoPETable {
    pub fn new(max_pos: usize, head_dim: usize, theta: f32) -> Self {
        Self {
            table: build_cos_sin_table(max_pos, head_dim, theta),
            head_dim,
        }
    }
}

#[cfg(feature = "cpu")]
impl RoPE for CpuRoPETable {
    fn verification_tier(&self) -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }

    fn forward(
        &self,
        x: &mut [f32],
        batch: usize,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        positions: &[u32],
        _theta: f32,
        _attn_factor: f32,
    ) -> Result<()> {
        let half = head_dim / 2;
        for b in 0..batch {
            for s in 0..seq_len {
                let pos = positions[b * seq_len + s] as usize;
                for h in 0..num_heads {
                    let offset = ((b * seq_len + s) * num_heads + h) * head_dim;
                    for d in 0..half {
                        let idx = (pos * half + d) * 2;
                        let cos_val = self.table[idx];
                        let sin_val = self.table[idx + 1];
                        let x0 = x[offset + d];
                        let x1 = x[offset + d + half];
                        x[offset + d] = x0 * cos_val - x1 * sin_val;
                        x[offset + d + half] = x0 * sin_val + x1 * cos_val;
                    }
                }
            }
        }
        Ok(())
    }
}

pub fn build_cos_sin_table(max_pos: usize, head_dim: usize, theta: f32) -> Vec<f32> {
    let half = head_dim / 2;
    let mut table = vec![0.0f32; max_pos * half * 2];
    for pos in 0..max_pos {
        for d in 0..half {
            let freq = pos as f64 / (theta as f64).powf(2.0 * d as f64 / head_dim as f64);
            let cos_val = freq.cos() as f32;
            let sin_val = freq.sin() as f32;
            table[(pos * half + d) * 2] = cos_val;
            table[(pos * half + d) * 2 + 1] = sin_val;
        }
    }
    table
}

/// Rotation mode for RoPE -- determines how dimension pairs are formed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoPEMode {
    /// Adjacent pairs: (x[0],x[1]), (x[2],x[3]), ...
    Normal,
    /// Split-half pairs: (x[0],x[n/2]), (x[1],x[n/2+1]), ...
    NeoX,
}

/// Precomputed sin/cos table for all positions and dimension pairs.
///
/// Layout: cos[pos * half_dim + dim_idx] and sin[pos * half_dim + dim_idx].
/// Matches `CpuRoPEUnified`'s theta accumulation: theta = pos * base^(-2i/n_dims).
#[cfg(feature = "cpu")]
pub struct RopeCache {
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
    pub max_positions: usize,
    pub half_dim: usize,
}

#[cfg(feature = "cpu")]
impl RopeCache {
    pub fn new(
        half_dim: usize,
        max_positions: usize,
        freq_base: f32,
        freq_scale: f32,
        ext_factor: f32,
        attn_factor: f32,
        beta_fast: f32,
        beta_slow: f32,
        original_max_position: usize,
        freq_factors: Option<&[f32]>,
    ) -> Self {
        let n_dims = half_dim * 2;
        let theta_scale: f32 = freq_base.powf(-2.0 / n_dims as f32);
        let corr_dims = if ext_factor != 0.0 {
            yarn_corr_dims(
                n_dims,
                original_max_position,
                freq_base,
                beta_fast,
                beta_slow,
            )
        } else {
            [0.0, 0.0]
        };

        let mut cos = Vec::with_capacity(max_positions * half_dim);
        let mut sin = Vec::with_capacity(max_positions * half_dim);

        for pos in 0..max_positions {
            let mut theta = pos as f32;
            for i in 0..half_dim {
                let ff = freq_factors.map_or(1.0, |ff| ff[i]);
                let theta_extrap = theta / ff;
                let (cv, sv) = if ext_factor != 0.0 {
                    rope_yarn(
                        theta_extrap,
                        freq_scale,
                        &corr_dims,
                        i * 2,
                        ext_factor,
                        attn_factor,
                    )
                } else if freq_scale != 1.0 {
                    let scaled = freq_scale * theta_extrap;
                    (scaled.cos(), scaled.sin())
                } else {
                    (theta_extrap.cos(), theta_extrap.sin())
                };
                cos.push(cv);
                sin.push(sv);
                theta *= theta_scale;
            }
        }

        Self {
            cos,
            sin,
            max_positions,
            half_dim,
        }
    }

    #[inline(always)]
    pub fn get(&self, pos: usize, dim_idx: usize) -> (f32, f32) {
        let idx = pos * self.half_dim + dim_idx;
        (self.cos[idx], self.sin[idx])
    }
}

/// Unified RoPE matching ggml's algorithm for both Normal and NeoX modes.
///
/// Supports partial n_dims, per-dimension freq_factors (LLaMA 3.1),
/// linear frequency scaling, and YaRN context extension.
///
/// Uses multiplicative theta accumulation: theta_scale = freq_base^(-2/n_dims),
/// theta starts at `position`, then theta *= theta_scale each step.
#[cfg(feature = "cpu")]
pub struct CpuRoPEUnified {
    pub mode: RoPEMode,
    /// Number of dimensions to rotate (must be even, <= head_dim).
    pub n_dims: usize,
    /// Per-dimension frequency factors (one per dimension pair).
    /// When set, each dimension's theta is divided by freq_factors[i].
    /// Used by LLaMA 3.1 for extended context.
    pub freq_factors: Option<Vec<f32>>,
    /// Global frequency scale (default 1.0). Simple linear scaling.
    pub freq_scale: f32,
    /// YaRN extrapolation factor (0.0 = disabled).
    pub ext_factor: f32,
    /// YaRN attention scaling factor (default 1.0).
    pub attn_factor: f32,
    /// YaRN fast beta (default 32.0).
    pub beta_fast: f32,
    /// YaRN slow beta (default 1.0).
    pub beta_slow: f32,
    /// Original context length before extension.
    pub original_max_position: usize,
    /// Precomputed sin/cos table built at model load time.
    /// When set, `forward()` does table lookups instead of computing sin/cos per token.
    pub precomputed: Option<std::sync::Arc<RopeCache>>,
}

#[cfg(feature = "cpu")]
impl CpuRoPEUnified {
    pub fn new(mode: RoPEMode, n_dims: usize) -> Self {
        Self {
            mode,
            n_dims,
            freq_factors: None,
            freq_scale: 1.0,
            ext_factor: 0.0,
            attn_factor: 1.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            original_max_position: 4096,
            precomputed: None,
        }
    }

    pub fn build_cache(&mut self, max_positions: usize, freq_base: f32) {
        self.precomputed = Some(std::sync::Arc::new(RopeCache::new(
            self.n_dims / 2,
            max_positions,
            freq_base,
            self.freq_scale,
            self.ext_factor,
            self.attn_factor,
            self.beta_fast,
            self.beta_slow,
            self.original_max_position,
            self.freq_factors.as_deref(),
        )));
    }
}

#[cfg(feature = "cpu")]
impl RoPE for CpuRoPEUnified {
    fn verification_tier(&self) -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }

    fn forward(
        &self,
        x: &mut [f32],
        _batch: usize,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        positions: &[u32],
        freq_base: f32,
        _attn_factor: f32,
    ) -> Result<()> {
        let n_dims = self.n_dims;
        debug_assert!(n_dims <= head_dim);
        debug_assert!(n_dims.is_multiple_of(2));

        let theta_scale: f32 = freq_base.powf(-2.0 / n_dims as f32);
        let half_n = n_dims / 2;

        // YaRN correction dimensions (precomputed, independent of position)
        let corr_dims = if self.ext_factor != 0.0 {
            yarn_corr_dims(
                n_dims,
                self.original_max_position,
                freq_base,
                self.beta_fast,
                self.beta_slow,
            )
        } else {
            [0.0, 0.0]
        };

        if let Some(ref cache) = self.precomputed {
            // Per-token cos/sin rows: the table's strided rows for
            // in-bounds positions, computed on the fly past the table.
            let mut cos_row: Vec<f32> = Vec::new();
            let mut sin_row: Vec<f32> = Vec::new();
            for s in 0..seq_len {
                let pos = positions[s] as usize;
                // Positions can legitimately REACH max_positions at the
                // context boundary (a max_seq_len-token prompt decodes
                // its second step at pos == max_seq_len; found by the
                // R2 tg128 leg on the 8B serving path, 2026-12-21 --
                // previously a PANIC here, release builds skip the
                // debug_assert). The table has no slot there: compute
                // the token on the fly, the SAME op sequence as
                // RopeCache::new's row -- bit-exact with the table
                // class (pinned by test).
                let (cos_vals, sin_vals): (&[f32], &[f32]) = if pos < cache.max_positions {
                    let base = pos * cache.half_dim;
                    (
                        &cache.cos[base..base + cache.half_dim],
                        &cache.sin[base..base + cache.half_dim],
                    )
                } else {
                    cos_row.resize(cache.half_dim, 0.0);
                    sin_row.resize(cache.half_dim, 0.0);
                    let mut theta = pos as f32;
                    for i in 0..cache.half_dim {
                        let ff = self.freq_factors.as_ref().map_or(1.0, |ff| ff[i]);
                        let theta_extrap = theta / ff;
                        let (cv, sv) = if self.ext_factor != 0.0 {
                            rope_yarn(
                                theta_extrap,
                                self.freq_scale,
                                &corr_dims,
                                i * 2,
                                self.ext_factor,
                                self.attn_factor,
                            )
                        } else if self.freq_scale != 1.0 {
                            let scaled = self.freq_scale * theta_extrap;
                            (scaled.cos(), scaled.sin())
                        } else {
                            (theta_extrap.cos(), theta_extrap.sin())
                        };
                        cos_row[i] = cv;
                        sin_row[i] = sv;
                        theta *= theta_scale;
                    }
                    (&cos_row, &sin_row)
                };
                for h in 0..num_heads {
                    let offset = (s * num_heads + h) * head_dim;
                    match self.mode {
                        RoPEMode::Normal => {
                            for i in 0..half_n {
                                let cos_val = cos_vals[i];
                                let sin_val = sin_vals[i];
                                let i0 = i * 2;
                                let x0 = x[offset + i0];
                                let x1 = x[offset + i0 + 1];
                                x[offset + i0] = x0 * cos_val - x1 * sin_val;
                                x[offset + i0 + 1] = x0 * sin_val + x1 * cos_val;
                            }
                        }
                        RoPEMode::NeoX => {
                            for i in 0..half_n {
                                let cos_val = cos_vals[i];
                                let sin_val = sin_vals[i];
                                let x0 = x[offset + i];
                                let x1 = x[offset + i + half_n];
                                x[offset + i] = x0 * cos_val - x1 * sin_val;
                                x[offset + i + half_n] = x0 * sin_val + x1 * cos_val;
                            }
                        }
                    }
                }
            }
            return Ok(());
        }

        for s in 0..seq_len {
            let p = positions[s] as f32;

            let mut theta: f32 = p;
            let mut cos_cache = vec![0.0f32; half_n];
            let mut sin_cache = vec![0.0f32; half_n];
            for i in 0..half_n {
                let ff = self.freq_factors.as_ref().map_or(1.0, |ff| ff[i]);
                let theta_extrap = theta / ff;

                let (cos_val, sin_val) = if self.ext_factor != 0.0 {
                    rope_yarn(
                        theta_extrap,
                        self.freq_scale,
                        &corr_dims,
                        i * 2,
                        self.ext_factor,
                        self.attn_factor,
                    )
                } else {
                    // ggml's rope_cache_init routes every non-YaRN path
                    // through rope_yarn too, where mscale (attn_factor)
                    // multiplies cos/sin unconditionally.
                    (
                        (self.freq_scale * theta_extrap).cos() * self.attn_factor,
                        (self.freq_scale * theta_extrap).sin() * self.attn_factor,
                    )
                };

                cos_cache[i] = cos_val;
                sin_cache[i] = sin_val;
                theta *= theta_scale;
            }

            for h in 0..num_heads {
                let offset = (s * num_heads + h) * head_dim;

                match self.mode {
                    RoPEMode::Normal => {
                        for i in 0..half_n {
                            let i0 = i * 2;
                            let cos_val = cos_cache[i];
                            let sin_val = sin_cache[i];
                            let x0 = x[offset + i0];
                            let x1 = x[offset + i0 + 1];
                            x[offset + i0] = x0 * cos_val - x1 * sin_val;
                            x[offset + i0 + 1] = x0 * sin_val + x1 * cos_val;
                        }
                    }
                    RoPEMode::NeoX => {
                        for i in 0..half_n {
                            let cos_val = cos_cache[i];
                            let sin_val = sin_cache[i];
                            let x0 = x[offset + i];
                            let x1 = x[offset + i + half_n];
                            x[offset + i] = x0 * cos_val - x1 * sin_val;
                            x[offset + i + half_n] = x0 * sin_val + x1 * cos_val;
                        }
                    }
                }
            }
        }

        Ok(())
    }
}

/// YaRN ramp function: linear interpolation between low and high correction dims.
/// Returns 1.0 when i0/2 < low, 0.0 when i0/2 > high, linear ramp between.
fn yarn_ramp(low: f32, high: f32, i0: i64) -> f32 {
    let y = (i0 as f32 / 2.0 - low) / (high - low).max(0.001);
    1.0 - y.clamp(0.0, 1.0)
}

/// YaRN: interpolate between scaled and extrapolated theta, apply magnitude correction.
/// Matches ggml rope_yarn().
fn rope_yarn(
    theta_extrap: f32,
    freq_scale: f32,
    corr_dims: &[f32; 2],
    i0: usize,
    ext_factor: f32,
    mscale: f32,
) -> (f32, f32) {
    let theta_interp = freq_scale * theta_extrap;
    let ramp_mix = yarn_ramp(corr_dims[0], corr_dims[1], i0 as i64) * ext_factor;
    let theta = theta_interp * (1.0 - ramp_mix) + theta_extrap * ramp_mix;
    let mscale = mscale * (1.0 + 0.1 * (1.0 / freq_scale).ln());
    (theta.cos() * mscale, theta.sin() * mscale)
}

/// Compute YaRN correction dimensions from model parameters.
/// Matches ggml ggml_rope_yarn_corr_dims().
fn yarn_corr_dim(n_dims: usize, n_ctx_orig: usize, n_rot: f32, base: f32) -> f32 {
    n_dims as f32 * (n_ctx_orig as f32 / (n_rot * 2.0 * std::f32::consts::PI)).ln()
        / (2.0 * base.ln())
}

fn yarn_corr_dims(
    n_dims: usize,
    n_ctx_orig: usize,
    freq_base: f32,
    beta_fast: f32,
    beta_slow: f32,
) -> [f32; 2] {
    let start = yarn_corr_dim(n_dims, n_ctx_orig, beta_fast, freq_base).floor();
    let end = yarn_corr_dim(n_dims, n_ctx_orig, beta_slow, freq_base).ceil();
    [start.max(0.0), end.min(n_dims as f32 - 1.0)]
}

#[cfg(all(feature = "cuda", not(feature = "cutile")))]
pub struct CudaRoPE {
    gpu: crate::gpu::GpuContext,
    module: crate::gpu::rope_kernel::kernels::LoadedModule,
    cos_sin_table_dev: std::sync::Mutex<Option<DeviceBuffer<f32>>>,
    pub deterministic: bool,
}

#[cfg(all(feature = "cuda", not(feature = "cutile")))]
unsafe impl Send for CudaRoPE {}
#[cfg(all(feature = "cuda", not(feature = "cutile")))]
unsafe impl Sync for CudaRoPE {}

#[cfg(all(feature = "cuda", not(feature = "cutile")))]
impl CudaRoPE {
    pub fn new() -> Result<Self> {
        let gpu = crate::gpu::GpuContext::new(0)?;
        let module = crate::gpu::rope_kernel::kernels::load(gpu.context())
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
        Ok(Self {
            gpu,
            module,
            cos_sin_table_dev: std::sync::Mutex::new(None),
            deterministic: false,
        })
    }

    pub fn with_context(ctx: std::sync::Arc<cuda_core::CudaContext>) -> Result<Self> {
        let gpu = crate::gpu::GpuContext::from_context(ctx);
        let module = crate::gpu::rope_kernel::kernels::load(gpu.context())
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
        Ok(Self {
            gpu,
            module,
            cos_sin_table_dev: std::sync::Mutex::new(None),
            deterministic: false,
        })
    }

    pub fn upload_cos_sin_table(&self, table: &[f32]) -> crate::Result<()> {
        let stream = self.gpu.stream();
        let dev = DeviceBuffer::from_host(&stream, table)
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
        *self.cos_sin_table_dev.lock().unwrap() = Some(dev);
        Ok(())
    }
}

#[cfg(all(feature = "cuda", not(feature = "cutile")))]
impl CudaRoPE {
    pub fn forward_device(
        &self,
        x_in: &DeviceBuffer<f32>,
        x_out: &mut DeviceBuffer<f32>,
        positions: &DeviceBuffer<u32>,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        theta: f32,
    ) -> crate::Result<()> {
        use cuda_core::LaunchConfig;
        let stream = self.gpu.stream();
        let total = seq_len * num_heads * head_dim;
        let module = &self.module;

        if self.deterministic {
            let guard = self.cos_sin_table_dev.lock().unwrap();
            if let Some(ref table_dev) = *guard {
                module
                    .rope_forward_table(
                        &stream,
                        LaunchConfig::for_num_elems(total as u32),
                        x_in,
                        positions,
                        table_dev,
                        x_out,
                        seq_len as u32,
                        num_heads as u32,
                        head_dim as u32,
                    )
                    .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
                return Ok(());
            }
        }

        module
            .rope_forward(
                &stream,
                LaunchConfig::for_num_elems(total as u32),
                x_in,
                positions,
                x_out,
                seq_len as u32,
                num_heads as u32,
                head_dim as u32,
                theta,
            )
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
        Ok(())
    }
}

#[cfg(all(feature = "cuda", not(feature = "cutile")))]
impl RoPE for CudaRoPE {
    fn forward(
        &self,
        x: &mut [f32],
        batch: usize,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        positions: &[u32],
        theta: f32,
        _attn_factor: f32,
    ) -> Result<()> {
        use cuda_core::LaunchConfig;

        let stream = self.gpu.stream();
        let total_elems = batch * seq_len * num_heads * head_dim;

        let x_dev = crate::gpu::to_device(&stream, x)?;
        let pos_dev = crate::gpu::to_device_u32(&stream, positions)?;
        let mut out_dev = crate::gpu::to_device(&stream, &vec![0.0f32; total_elems])?;

        let module = &self.module;

        for b in 0..batch {
            let b_offset = b * seq_len * num_heads * head_dim;
            let b_pos_offset = b * seq_len;
            let b_elems = seq_len * num_heads * head_dim;

            if batch == 1 {
                module
                    .rope_forward(
                        &stream,
                        LaunchConfig::for_num_elems(b_elems as u32),
                        &x_dev,
                        &pos_dev,
                        &mut out_dev,
                        seq_len as u32,
                        num_heads as u32,
                        head_dim as u32,
                        theta,
                    )
                    .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
            } else {
                let b_x = &mut x[b_offset..b_offset + b_elems];
                let b_pos = &positions[b_pos_offset..b_pos_offset + seq_len];
                let cpu = CpuRoPE;
                cpu.forward(b_x, 1, seq_len, num_heads, head_dim, b_pos, theta)?;
            }
        }

        if batch == 1 {
            crate::gpu::copy_back(&stream, &out_dev, x)?;
        }

        Ok(())
    }
}

/// RoPE with precomputed scaled inverse frequencies for linear, NTK, YaRN, and LLaMA3 scaling.
/// The `forward` theta parameter is ignored; inv_freq is computed at construction time.
#[cfg(feature = "cpu")]
pub struct CpuRoPEScaled {
    inv_freq: Vec<f32>,
    mode: RoPEMode,
    attn_factor: f32,
}

#[cfg(feature = "cpu")]
impl CpuRoPEScaled {
    pub fn new_linear(factor: f32, head_dim: usize, theta: f32) -> Self {
        let half = head_dim / 2;
        let inv_freq = (0..half)
            .map(|d| 1.0 / (theta.powf(2.0 * d as f32 / head_dim as f32) * factor))
            .collect();
        Self {
            inv_freq,
            mode: RoPEMode::NeoX,
            attn_factor: 1.0,
        }
    }

    pub fn new_ntk(factor: f32, head_dim: usize, theta: f32) -> Self {
        let half = head_dim / 2;
        let scaled_theta = theta * factor.powf(head_dim as f32 / (head_dim as f32 - 2.0));
        let inv_freq = (0..half)
            .map(|d| 1.0 / scaled_theta.powf(2.0 * d as f32 / head_dim as f32))
            .collect();
        Self {
            inv_freq,
            mode: RoPEMode::NeoX,
            attn_factor: 1.0,
        }
    }

    pub fn new_yarn(
        factor: f32,
        original_ctx: u32,
        beta_fast: f32,
        beta_slow: f32,
        attn_factor: f32,
        head_dim: usize,
        theta: f32,
    ) -> Self {
        let half = head_dim / 2;
        let low = yarn_corr_dim(head_dim, original_ctx as usize, beta_fast, theta).floor();
        let high = yarn_corr_dim(head_dim, original_ctx as usize, beta_slow, theta).ceil();
        let inv_freq = (0..half)
            .map(|d| {
                let base_inv = 1.0 / theta.powf(2.0 * d as f32 / head_dim as f32);
                // ramp=1 -> extrapolate (keep base freq), ramp=0 -> interpolate (divide by factor)
                let ramp = yarn_ramp(low, high, (d * 2) as i64);
                base_inv / factor * (1.0 - ramp) + base_inv * ramp
            })
            .collect();
        Self {
            inv_freq,
            mode: RoPEMode::NeoX,
            attn_factor,
        }
    }

    /// LLaMA 3.1+ long-context scaling (used for 128K context window).
    pub fn new_llama3(
        factor: f32,
        original_ctx: u32,
        low_freq_factor: f32,
        high_freq_factor: f32,
        head_dim: usize,
        theta: f32,
    ) -> Self {
        let half = head_dim / 2;
        let orig = original_ctx as f32;
        let low_freq_wavelen = orig / low_freq_factor;
        let high_freq_wavelen = orig / high_freq_factor;
        let inv_freq = (0..half)
            .map(|d| {
                let freq = 1.0 / theta.powf(2.0 * d as f32 / head_dim as f32);
                let wavelen = 2.0 * std::f32::consts::PI / freq;
                if wavelen < high_freq_wavelen {
                    freq
                } else if wavelen > low_freq_wavelen {
                    freq / factor
                } else {
                    let smooth =
                        (orig / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor);
                    freq / factor * (1.0 - smooth) + freq * smooth
                }
            })
            .collect();
        Self {
            inv_freq,
            mode: RoPEMode::NeoX,
            attn_factor: 1.0,
        }
    }
}

#[cfg(feature = "cpu")]
impl RoPE for CpuRoPEScaled {
    fn verification_tier(&self) -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }

    fn forward(
        &self,
        x: &mut [f32],
        batch: usize,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        positions: &[u32],
        _theta: f32,
        _attn_factor: f32,
    ) -> Result<()> {
        let half_dim = self.inv_freq.len();
        for b in 0..batch {
            for s in 0..seq_len {
                let pos = positions[b * seq_len + s] as f32;
                for h in 0..num_heads {
                    let offset = ((b * seq_len + s) * num_heads + h) * head_dim;
                    match self.mode {
                        RoPEMode::NeoX => {
                            for d in 0..half_dim {
                                // attn_factor is the ggml mscale: it scales
                                // the cos/sin MAGNITUDE (Phi longrope, YaRN),
                                // never the angle.
                                let angle = pos * self.inv_freq[d];
                                let cos_val = angle.cos() * self.attn_factor;
                                let sin_val = angle.sin() * self.attn_factor;
                                let x0 = x[offset + d];
                                let x1 = x[offset + d + half_dim];
                                x[offset + d] = x0 * cos_val - x1 * sin_val;
                                x[offset + d + half_dim] = x0 * sin_val + x1 * cos_val;
                            }
                        }
                        RoPEMode::Normal => {
                            for d in 0..half_dim {
                                let angle = pos * self.inv_freq[d];
                                let cos_val = angle.cos() * self.attn_factor;
                                let sin_val = angle.sin() * self.attn_factor;
                                let x0 = x[offset + d * 2];
                                let x1 = x[offset + d * 2 + 1];
                                x[offset + d * 2] = x0 * cos_val - x1 * sin_val;
                                x[offset + d * 2 + 1] = x0 * sin_val + x1 * cos_val;
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::RoPE as _;

    #[kani::proof]
    fn rope_indices_in_bounds() {
        let batch: usize = kani::any();
        let seq_len: usize = kani::any();
        let num_heads: usize = kani::any();
        let head_dim: usize = kani::any();

        kani::assume(batch >= 1 && batch <= 2);
        kani::assume(seq_len >= 1 && seq_len <= 4);
        kani::assume(num_heads >= 1 && num_heads <= 4);
        kani::assume(head_dim >= 2 && head_dim <= 8);
        kani::assume(head_dim % 2 == 0);

        let x_len = batch * seq_len * num_heads * head_dim;
        let pos_len = batch * seq_len;
        let half_dim = head_dim / 2;

        let b: usize = kani::any();
        let s: usize = kani::any();
        let h: usize = kani::any();
        let d: usize = kani::any();
        kani::assume(b < batch);
        kani::assume(s < seq_len);
        kani::assume(h < num_heads);
        kani::assume(d < half_dim);

        assert!(b * seq_len + s < pos_len);
        let offset = ((b * seq_len + s) * num_heads + h) * head_dim;
        assert!(offset + d < x_len);
        assert!(offset + d + half_dim < x_len);
    }

    #[kani::proof]
    #[kani::unwind(10)]
    fn unified_no_panic() {
        let head_dim: usize = kani::any();
        kani::assume(head_dim >= 2 && head_dim <= 8);
        kani::assume(head_dim % 2 == 0);
        let n_dims = head_dim;
        let seq_len = 1;
        let num_heads = 1;
        let n = seq_len * num_heads * head_dim;

        let mut x = [0.0f32; 8];
        for i in 0..n {
            x[i] = kani::any();
            kani::assume(x[i].is_finite() && x[i] > -100.0 && x[i] < 100.0);
        }
        let pos: u32 = kani::any();
        kani::assume(pos <= 128);
        let positions = [pos];

        let rope = super::CpuRoPEUnified::new(super::RoPEMode::Normal, n_dims);
        let _ = rope.forward(
            &mut x[..n],
            1,
            seq_len,
            num_heads,
            head_dim,
            &positions,
            10000.0,
            1.0,
        );
    }

    #[kani::proof]
    #[kani::unwind(10)]
    fn unified_position_zero_identity() {
        let head_dim: usize = kani::any();
        kani::assume(head_dim >= 2 && head_dim <= 8);
        kani::assume(head_dim % 2 == 0);
        let n_dims = head_dim;
        let n = head_dim;

        let mut x = [0.0f32; 8];
        for i in 0..n {
            x[i] = kani::any();
            kani::assume(x[i].is_finite() && x[i] > -100.0 && x[i] < 100.0);
        }
        let original = x;
        let positions = [0u32];

        let rope = super::CpuRoPEUnified::new(super::RoPEMode::Normal, n_dims);
        let _ = rope.forward(&mut x[..n], 1, 1, 1, head_dim, &positions, 10000.0, 1.0);

        // At position 0: theta=0, cos(0)=1, sin(0)=0 -> identity
        for i in 0..n {
            assert!((x[i] - original[i]).abs() < 1e-5);
        }
    }

    #[kani::proof]
    fn gpu_rope_thread_decomposition_in_bounds() {
        let seq_len: usize = kani::any();
        let num_heads: usize = kani::any();
        let head_dim: usize = kani::any();

        kani::assume(seq_len >= 1 && seq_len <= 4);
        kani::assume(num_heads >= 1 && num_heads <= 4);
        kani::assume(head_dim >= 2 && head_dim <= 4);
        kani::assume(head_dim % 2 == 0);

        let total = seq_len * num_heads * head_dim;
        let x_len = total;

        let i: usize = kani::any();
        kani::assume(i < total);

        let hd = head_dim;
        let d_local = i % hd;
        let h = (i / hd) % num_heads;
        let s = i / hd / num_heads;

        assert!(s < seq_len);
        assert!(h < num_heads);
        assert!(d_local < head_dim);

        let offset = (s * num_heads + h) * hd;
        assert!(offset + d_local < x_len);
    }

    // ---- SCAFFOLD SIMD R2 shards (born-split; the theta-progression
    // arm's cache-index bounds + the forced-arm no-panic) ----

    #[kani::proof]
    fn rope_theta_cache_index_bounds() {
        // The armed arm builds one cos/sin slot per (pair, token) into a
        // half_dim-sized buffer and reads cache[d] for every head: the
        // pure-integer shard proving every cache index lands in bounds
        // and the x addressing stays inside the token/head grid.
        let batch: usize = kani::any();
        let seq_len: usize = kani::any();
        let num_heads: usize = kani::any();
        let head_dim: usize = kani::any();

        kani::assume(batch >= 1 && batch <= 2);
        kani::assume(seq_len >= 1 && seq_len <= 4);
        kani::assume(num_heads >= 1 && num_heads <= 4);
        kani::assume(head_dim >= 2 && head_dim <= 8);
        kani::assume(head_dim % 2 == 0);

        let half_dim = head_dim / 2;
        let cache_len = half_dim; // cos_cache/sin_cache are sized half_dim
        let x_len = batch * seq_len * num_heads * head_dim;
        let pos_len = batch * seq_len;

        let b: usize = kani::any();
        let s: usize = kani::any();
        let h: usize = kani::any();
        let d: usize = kani::any();
        kani::assume(b < batch);
        kani::assume(s < seq_len);
        kani::assume(h < num_heads);
        kani::assume(d < half_dim);

        // positions[b * seq_len + s] in bounds
        assert!(b * seq_len + s < pos_len);
        // cache[d] in bounds (both cos and sin buffers)
        assert!(d < cache_len);
        // x[offset + d] and x[offset + d + half_dim] in bounds
        let offset = ((b * seq_len + s) * num_heads + h) * head_dim;
        assert!(offset + d < x_len);
        assert!(offset + d + half_dim < x_len);
    }

    #[kani::proof]
    #[kani::unwind(10)]
    fn rope_theta_arm_no_panic() {
        // The forced ThetaProgression body at bounded shapes with
        // finite symbolic inputs: no panics, no OOB.
        let head_dim: usize = kani::any();
        kani::assume(head_dim >= 2 && head_dim <= 8);
        kani::assume(head_dim % 2 == 0);
        let seq_len = 1usize;
        let num_heads = 1usize;
        let n = seq_len * num_heads * head_dim;

        let mut x = [0.0f32; 8];
        for i in 0..n {
            x[i] = kani::any();
            kani::assume(x[i].is_finite() && x[i] > -100.0 && x[i] < 100.0);
        }
        let pos: u32 = kani::any();
        kani::assume(pos <= 128);
        let positions = [pos];

        let _ = super::cpu_rope_forward_forced(
            super::CpuRopeArm::ThetaProgression,
            &mut x[..n],
            1,
            seq_len,
            num_heads,
            head_dim,
            &positions,
            10000.0,
            1.0,
        );
    }

    #[kani::proof]
    #[kani::unwind(10)]
    fn rope_powf_arm_no_panic() {
        // The bisected Powf body: same bounded no-panic contract (the
        // arm every standing fingerprint was computed with).
        let head_dim: usize = kani::any();
        kani::assume(head_dim >= 2 && head_dim <= 8);
        kani::assume(head_dim % 2 == 0);
        let seq_len = 1usize;
        let num_heads = 1usize;
        let n = seq_len * num_heads * head_dim;

        let mut x = [0.0f32; 8];
        for i in 0..n {
            x[i] = kani::any();
            kani::assume(x[i].is_finite() && x[i] > -100.0 && x[i] < 100.0);
        }
        let pos: u32 = kani::any();
        kani::assume(pos <= 128);
        let positions = [pos];

        let _ = super::cpu_rope_forward_forced(
            super::CpuRopeArm::Powf,
            &mut x[..n],
            1,
            seq_len,
            num_heads,
            head_dim,
            &positions,
            10000.0,
            1.0,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(all(feature = "cuda", not(feature = "cutile")))]
    #[test]
    fn test_cuda_rope_matches_cpu() {
        let cpu = CpuRoPE;
        let gpu = CudaRoPE::new().unwrap();

        let head_dim = 16;
        let seq_len = 4;
        let num_heads = 4;
        let theta = 10000.0f32;
        let n = seq_len * num_heads * head_dim;

        let x_orig: Vec<f32> = (0..n).map(|i| (i as f32) * 0.01).collect();
        let positions: Vec<u32> = (0..seq_len as u32).collect();

        let mut x_cpu = x_orig.clone();
        cpu.forward(
            &mut x_cpu, 1, seq_len, num_heads, head_dim, &positions, theta,
        )
        .unwrap();

        let mut x_gpu = x_orig.clone();
        gpu.forward(
            &mut x_gpu, 1, seq_len, num_heads, head_dim, &positions, theta,
        )
        .unwrap();

        for i in 0..n {
            let diff = (x_cpu[i] - x_gpu[i]).abs();
            assert!(
                diff < 1e-4,
                "CPU vs GPU mismatch at index {i}: cpu={}, gpu={}, diff={diff}",
                x_cpu[i],
                x_gpu[i]
            );
        }
    }

    #[cfg(all(feature = "cuda", not(feature = "cutile")))]
    #[test]
    fn test_cuda_rope_position_zero_identity() {
        let gpu = CudaRoPE::new().unwrap();
        let head_dim = 8;
        let original = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let mut x = original.clone();
        let positions = vec![0u32];

        gpu.forward(&mut x, 1, 1, 1, head_dim, &positions, 10000.0, 1.0)
            .unwrap();

        for (i, (a, b)) in x.iter().zip(original.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-4,
                "Position-zero should be identity, but index {i}: got {a}, expected {b}"
            );
        }
    }

    #[test]
    fn test_rope_position_zero_is_identity() {
        let rope = CpuRoPE;
        let head_dim = 4;
        let original = vec![1.0, 2.0, 3.0, 4.0];
        let mut x = original.clone();
        let positions = vec![0u32];

        rope.forward(&mut x, 1, 1, 1, head_dim, &positions, 10000.0, 1.0)
            .unwrap();

        // at position 0, cos=1 sin=0, so output should equal input
        for (a, b) in x.iter().zip(original.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn test_unified_neox_matches_cpurope() {
        let neox = CpuRoPE;
        let unified = CpuRoPEUnified::new(RoPEMode::NeoX, 16);
        let head_dim = 16;
        let seq_len = 4;
        let num_heads = 4;
        let freq_base = 10000.0f32;
        let n = seq_len * num_heads * head_dim;

        let x_orig: Vec<f32> = (0..n).map(|i| (i as f32) * 0.01 + 0.5).collect();
        let positions: Vec<u32> = (0..seq_len as u32).collect();

        let mut x_neox = x_orig.clone();
        neox.forward(
            &mut x_neox,
            1,
            seq_len,
            num_heads,
            head_dim,
            &positions,
            freq_base,
            1.0,
        )
        .unwrap();

        let mut x_unified = x_orig.clone();
        unified
            .forward(
                &mut x_unified,
                1,
                seq_len,
                num_heads,
                head_dim,
                &positions,
                freq_base,
                1.0,
            )
            .unwrap();

        for i in 0..n {
            let diff = (x_neox[i] - x_unified[i]).abs();
            assert!(
                diff < 1e-4,
                "NeoX mode: unified vs CpuRoPE mismatch at {i}: neox={}, unified={}, diff={diff}",
                x_neox[i],
                x_unified[i]
            );
        }
    }

    #[test]
    fn test_unified_partial_n_dims_passthrough() {
        let head_dim = 8;
        let n_dims = 4; // only rotate first 4 of 8 dims
        let unified = CpuRoPEUnified::new(RoPEMode::NeoX, n_dims);

        let original = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let mut x = original.clone();
        let positions = vec![3u32]; // non-zero position to actually rotate

        unified
            .forward(&mut x, 1, 1, 1, head_dim, &positions, 10000.0, 1.0)
            .unwrap();

        // Dimensions n_dims..head_dim should be unchanged
        for i in n_dims..head_dim {
            assert_eq!(
                x[i], original[i],
                "Passthrough dimension {i} was modified: expected {}, got {}",
                original[i], x[i]
            );
        }

        // Rotated dimensions should differ (position != 0)
        let rotated_changed = (0..n_dims).any(|i| (x[i] - original[i]).abs() > 1e-6);
        assert!(
            rotated_changed,
            "Rotated dimensions should change at non-zero position"
        );
    }

    #[test]
    fn test_unified_partial_n_dims_normal_passthrough() {
        let head_dim = 8;
        let n_dims = 4;
        let unified = CpuRoPEUnified::new(RoPEMode::Normal, n_dims);

        let original = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let mut x = original.clone();
        let positions = vec![5u32];

        unified
            .forward(&mut x, 1, 1, 1, head_dim, &positions, 10000.0, 1.0)
            .unwrap();

        for i in n_dims..head_dim {
            assert_eq!(x[i], original[i], "Passthrough dim {i} modified");
        }
        let rotated_changed = (0..n_dims).any(|i| (x[i] - original[i]).abs() > 1e-6);
        assert!(
            rotated_changed,
            "Rotated dimensions should change at non-zero position"
        );
    }

    #[test]
    fn test_unified_position_zero_identity() {
        for mode in [RoPEMode::Normal, RoPEMode::NeoX] {
            let unified = CpuRoPEUnified::new(mode, 8);
            let head_dim = 8;
            let original = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
            let mut x = original.clone();

            unified
                .forward(&mut x, 1, 1, 1, head_dim, &[0], 10000.0, 1.0)
                .unwrap();

            for (i, (a, b)) in x.iter().zip(original.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-6,
                    "Position-zero identity failed for {mode:?} at {i}: got {a}, expected {b}"
                );
            }
        }
    }

    #[test]
    fn test_unified_position_zero_identity_with_passthrough() {
        let unified = CpuRoPEUnified::new(RoPEMode::NeoX, 4);
        let head_dim = 8;
        let original = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let mut x = original.clone();

        unified
            .forward(&mut x, 1, 1, 1, head_dim, &[0], 10000.0, 1.0)
            .unwrap();

        for (i, (a, b)) in x.iter().zip(original.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-6,
                "Position-zero+passthrough identity failed at {i}: got {a}, expected {b}"
            );
        }
    }

    #[test]
    fn test_unified_freq_factors_none_regression() {
        // freq_factors=None should produce identical results to the basic constructor
        let base = CpuRoPEUnified::new(RoPEMode::Normal, 16);
        let mut with_none = CpuRoPEUnified::new(RoPEMode::Normal, 16);
        with_none.freq_factors = None;

        let head_dim = 16;
        let seq_len = 4;
        let num_heads = 2;
        let freq_base = 10000.0f32;
        let n = seq_len * num_heads * head_dim;

        let x_orig: Vec<f32> = (0..n).map(|i| (i as f32) * 0.01 + 0.5).collect();
        let positions: Vec<u32> = (0..seq_len as u32).collect();

        let mut x_base = x_orig.clone();
        base.forward(
            &mut x_base,
            1,
            seq_len,
            num_heads,
            head_dim,
            &positions,
            freq_base,
            1.0,
        )
        .unwrap();

        let mut x_none = x_orig.clone();
        with_none
            .forward(
                &mut x_none,
                1,
                seq_len,
                num_heads,
                head_dim,
                &positions,
                freq_base,
                1.0,
            )
            .unwrap();

        for i in 0..n {
            assert_eq!(x_base[i], x_none[i], "freq_factors=None diverged at {i}");
        }
    }

    #[test]
    fn test_unified_freq_factors_all_ones_is_identity() {
        // freq_factors all 1.0 should produce same result as no freq_factors
        let base = CpuRoPEUnified::new(RoPEMode::NeoX, 8);
        let mut with_ones = CpuRoPEUnified::new(RoPEMode::NeoX, 8);
        with_ones.freq_factors = Some(vec![1.0; 4]); // 8/2 = 4 pairs

        let head_dim = 8;
        let x_orig: Vec<f32> = (0..head_dim).map(|i| (i as f32 + 1.0) * 0.1).collect();
        let positions = vec![5u32];

        let mut x_base = x_orig.clone();
        base.forward(&mut x_base, 1, 1, 1, head_dim, &positions, 10000.0, 1.0)
            .unwrap();

        let mut x_ones = x_orig.clone();
        with_ones
            .forward(&mut x_ones, 1, 1, 1, head_dim, &positions, 10000.0, 1.0)
            .unwrap();

        for i in 0..head_dim {
            assert!(
                (x_base[i] - x_ones[i]).abs() < 1e-6,
                "freq_factors=[1.0] diverged at {i}: base={}, ones={}",
                x_base[i],
                x_ones[i]
            );
        }
    }

    #[test]
    fn test_unified_freq_factors_changes_output() {
        let mut rope = CpuRoPEUnified::new(RoPEMode::Normal, 8);
        rope.freq_factors = Some(vec![2.0, 0.5, 1.0, 3.0]); // 4 pairs

        let head_dim = 8;
        let x_orig: Vec<f32> = (0..head_dim).map(|i| (i as f32 + 1.0) * 0.1).collect();
        let positions = vec![3u32];

        let mut x_ff = x_orig.clone();
        rope.forward(&mut x_ff, 1, 1, 1, head_dim, &positions, 10000.0, 1.0)
            .unwrap();

        let base = CpuRoPEUnified::new(RoPEMode::Normal, 8);
        let mut x_base = x_orig.clone();
        base.forward(&mut x_base, 1, 1, 1, head_dim, &positions, 10000.0, 1.0)
            .unwrap();

        let any_diff = (0..head_dim).any(|i| (x_ff[i] - x_base[i]).abs() > 1e-6);
        assert!(any_diff, "freq_factors should change the output");
    }

    #[test]
    fn test_unified_freq_scale() {
        let mut rope = CpuRoPEUnified::new(RoPEMode::Normal, 8);
        rope.freq_scale = 0.5;

        let head_dim = 8;
        let x_orig: Vec<f32> = (0..head_dim).map(|i| (i as f32 + 1.0) * 0.1).collect();
        let positions = vec![4u32];

        let mut x_scaled = x_orig.clone();
        rope.forward(&mut x_scaled, 1, 1, 1, head_dim, &positions, 10000.0, 1.0)
            .unwrap();

        let base = CpuRoPEUnified::new(RoPEMode::Normal, 8);
        let mut x_base = x_orig.clone();
        base.forward(&mut x_base, 1, 1, 1, head_dim, &positions, 10000.0, 1.0)
            .unwrap();

        let any_diff = (0..head_dim).any(|i| (x_scaled[i] - x_base[i]).abs() > 1e-6);
        assert!(any_diff, "freq_scale=0.5 should change the output");
    }

    #[test]
    fn test_unified_yarn_ext_factor_changes_output() {
        let mut rope = CpuRoPEUnified::new(RoPEMode::Normal, 16);
        rope.ext_factor = 1.0;
        rope.freq_scale = 0.25; // 4x context extension
        rope.original_max_position = 4096;

        let head_dim = 16;
        let x_orig: Vec<f32> = (0..head_dim).map(|i| (i as f32 + 1.0) * 0.1).collect();
        let positions = vec![100u32];

        let mut x_yarn = x_orig.clone();
        rope.forward(&mut x_yarn, 1, 1, 1, head_dim, &positions, 10000.0, 1.0)
            .unwrap();

        let base = CpuRoPEUnified::new(RoPEMode::Normal, 16);
        let mut x_base = x_orig.clone();
        base.forward(&mut x_base, 1, 1, 1, head_dim, &positions, 10000.0, 1.0)
            .unwrap();

        let any_diff = (0..head_dim).any(|i| (x_yarn[i] - x_base[i]).abs() > 1e-6);
        assert!(any_diff, "YaRN with ext_factor=1 should change output");
    }

    #[test]
    fn test_unified_yarn_preserves_l2_direction() {
        // YaRN with attn_factor applies magnitude scaling, so L2 norm will change,
        // but the output should still be finite and non-zero
        let mut rope = CpuRoPEUnified::new(RoPEMode::NeoX, 8);
        rope.ext_factor = 1.0;
        rope.freq_scale = 0.5;
        rope.original_max_position = 2048;

        let head_dim = 8;
        let x_orig: Vec<f32> = (0..head_dim).map(|i| (i as f32 + 1.0) * 0.1).collect();
        let positions = vec![50u32];

        let mut x = x_orig.clone();
        rope.forward(&mut x, 1, 1, 1, head_dim, &positions, 10000.0, 1.0)
            .unwrap();

        let l2: f32 = x.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(l2.is_finite(), "YaRN output should be finite");
        assert!(l2 > 0.0, "YaRN output should be non-zero");
    }

    #[test]
    fn test_yarn_corr_dims_basic() {
        let dims = super::yarn_corr_dims(128, 4096, 10000.0, 32.0, 1.0);
        assert!(dims[0] >= 0.0);
        assert!(dims[1] >= dims[0]);
        assert!(dims[1] <= 127.0);
    }

    #[test]
    fn test_scaled_linear_factor1_matches_base() {
        let base = CpuRoPE;
        let scaled = CpuRoPEScaled::new_linear(1.0, 8, 10000.0);
        let head_dim = 8;
        let positions = vec![5u32];
        let orig: Vec<f32> = (0..head_dim).map(|i| (i as f32 + 1.0) * 0.1).collect();

        let mut x_base = orig.clone();
        base.forward(&mut x_base, 1, 1, 1, head_dim, &positions, 10000.0, 1.0)
            .unwrap();

        let mut x_scaled = orig.clone();
        scaled
            .forward(&mut x_scaled, 1, 1, 1, head_dim, &positions, 0.0, 1.0)
            .unwrap();

        for i in 0..head_dim {
            assert!(
                (x_base[i] - x_scaled[i]).abs() < 1e-5,
                "linear factor=1 diverged at {i}: base={}, scaled={}",
                x_base[i],
                x_scaled[i]
            );
        }
    }

    #[test]
    fn test_scaled_linear_changes_output() {
        let head_dim = 8;
        let orig: Vec<f32> = (0..head_dim).map(|i| (i as f32 + 1.0) * 0.1).collect();
        let positions = vec![100u32];

        let mut x_base = orig.clone();
        CpuRoPEScaled::new_linear(1.0, head_dim, 10000.0)
            .forward(&mut x_base, 1, 1, 1, head_dim, &positions, 0.0, 1.0)
            .unwrap();

        let mut x_scaled = orig.clone();
        CpuRoPEScaled::new_linear(4.0, head_dim, 10000.0)
            .forward(&mut x_scaled, 1, 1, 1, head_dim, &positions, 0.0, 1.0)
            .unwrap();

        let any_diff = (0..head_dim).any(|i| (x_base[i] - x_scaled[i]).abs() > 1e-5);
        assert!(any_diff, "factor=4 should change output vs factor=1");
    }

    #[test]
    fn test_scaled_llama3_high_freq_unchanged() {
        // High-frequency dimensions (small wavelen) should be unscaled in LLaMA3
        let head_dim = 128;
        let orig: Vec<f32> = (0..head_dim).map(|i| (i as f32 + 1.0) * 0.01).collect();
        let positions = vec![10u32];

        let base = CpuRoPEScaled::new_linear(1.0, head_dim, 500000.0);
        let llama3 = CpuRoPEScaled::new_llama3(8.0, 8192, 1.0, 4.0, head_dim, 500000.0);

        let mut x_base = orig.clone();
        base.forward(&mut x_base, 1, 1, 1, head_dim, &positions, 0.0, 1.0)
            .unwrap();

        let mut x_llama3 = orig.clone();
        llama3
            .forward(&mut x_llama3, 1, 1, 1, head_dim, &positions, 0.0, 1.0)
            .unwrap();

        // First dimension (highest freq) should match unscaled
        assert!(
            (x_base[0] - x_llama3[0]).abs() < 1e-4,
            "High-freq dim 0 should be unscaled: base={}, llama3={}",
            x_base[0],
            x_llama3[0]
        );
    }

    #[test]
    fn test_scaled_ntk_changes_output() {
        let head_dim = 8;
        let orig: Vec<f32> = (0..head_dim).map(|i| (i as f32 + 1.0) * 0.1).collect();
        let positions = vec![50u32];

        let mut x_base = orig.clone();
        CpuRoPEScaled::new_linear(1.0, head_dim, 10000.0)
            .forward(&mut x_base, 1, 1, 1, head_dim, &positions, 0.0, 1.0)
            .unwrap();

        let mut x_ntk = orig.clone();
        CpuRoPEScaled::new_ntk(4.0, head_dim, 10000.0)
            .forward(&mut x_ntk, 1, 1, 1, head_dim, &positions, 0.0, 1.0)
            .unwrap();

        let any_diff = (0..head_dim).any(|i| (x_base[i] - x_ntk[i]).abs() > 1e-5);
        assert!(any_diff, "NTK should differ from unscaled RoPE");
    }

    fn load_rope_ref(name: &str) -> Option<Vec<f32>> {
        let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default();
        let workspace = std::path::Path::new(&manifest)
            .parent()
            .unwrap_or(std::path::Path::new("."));
        let path = workspace.join("tests-ggml").join(name);
        let data = std::fs::read(&path).ok()?;
        let n = data.len() / 4;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(f32::from_le_bytes([
                data[i * 4],
                data[i * 4 + 1],
                data[i * 4 + 2],
                data[i * 4 + 3],
            ]));
        }
        Some(out)
    }

    #[test]
    fn ggml_crossval_rope_cos_sin() {
        // Reference vectors generated by gen_test_vectors.c using the standard
        // NeoX RoPE formula: theta_i = pos / base^(2i/d).
        let Some(cos_ref) = load_rope_ref("rope_cos_ref.bin") else {
            eprintln!("SKIP: run tests-ggml/run_crossval.sh to generate RoPE reference vectors");
            return;
        };
        let sin_ref = load_rope_ref("rope_sin_ref.bin").unwrap();

        let n_pos: usize = 8;
        let head_dim: usize = 64;
        let base = 10000.0_f32;
        let half_dim = head_dim / 2;

        // Verify each (pos, dim) pair matches the reference cos/sin values.
        // The reference stores: cos_ref[pos*head_dim + i] = cos(pos / base^(2i/d))
        // for i in [0, half_dim), duplicated for i and i+half_dim.
        let mut max_cos_diff = 0.0f32;
        let mut max_sin_diff = 0.0f32;

        for pos in 0..n_pos {
            for i in 0..half_dim {
                let freq = pos as f32 / base.powf(2.0 * i as f32 / head_dim as f32);
                let cos_val = freq.cos();
                let sin_val = freq.sin();

                let ref_cos = cos_ref[pos * head_dim + i];
                let ref_sin = sin_ref[pos * head_dim + i];

                max_cos_diff = max_cos_diff.max((cos_val - ref_cos).abs());
                max_sin_diff = max_sin_diff.max((sin_val - ref_sin).abs());
            }
        }

        eprintln!(
            "RoPE crossval: max_cos_diff={max_cos_diff:.6e}, max_sin_diff={max_sin_diff:.6e}"
        );
        assert!(
            max_cos_diff < 1e-6,
            "RoPE cos mismatch vs C reference: {max_cos_diff}"
        );
        assert!(
            max_sin_diff < 1e-6,
            "RoPE sin mismatch vs C reference: {max_sin_diff}"
        );
    }

    #[test]
    fn ggml_crossval_rope_apply() {
        // Verify CpuRoPE::forward produces rotations consistent with the reference
        // cos/sin values generated by gen_test_vectors.c.
        let Some(cos_ref) = load_rope_ref("rope_cos_ref.bin") else {
            eprintln!("SKIP: run tests-ggml/run_crossval.sh to generate RoPE reference vectors");
            return;
        };
        let sin_ref = load_rope_ref("rope_sin_ref.bin").unwrap();

        let n_pos: usize = 8;
        let head_dim: usize = 64;
        let half_dim = head_dim / 2;

        // Use identity input (ones) so output = cos at each position.
        // With x = [1, 0, 1, 0, ...] (x[i]=1, x[i+half]=0 for each pair),
        // RoPE gives: out[i] = cos, out[i+half] = sin.
        let mut input: Vec<f32> = vec![0.0; n_pos * head_dim];
        for pos in 0..n_pos {
            for i in 0..half_dim {
                input[pos * head_dim + i] = 1.0;
            }
        }

        let positions: Vec<u32> = (0..n_pos as u32).collect();
        let rope = CpuRoPE;
        rope.forward(&mut input, 1, n_pos, 1, head_dim, &positions, 10000.0, 1.0)
            .unwrap();

        let mut max_diff = 0.0f32;
        for pos in 0..n_pos {
            for i in 0..half_dim {
                let got_cos = input[pos * head_dim + i];
                let got_sin = input[pos * head_dim + i + half_dim];
                let ref_cos = cos_ref[pos * head_dim + i];
                let ref_sin = sin_ref[pos * head_dim + i];
                max_diff = max_diff.max((got_cos - ref_cos).abs());
                max_diff = max_diff.max((got_sin - ref_sin).abs());
            }
        }

        eprintln!("RoPE apply crossval: max_diff={max_diff:.6e} across {n_pos} positions");
        assert!(
            max_diff < 1e-5,
            "CpuRoPE::forward vs C reference: {max_diff}"
        );
    }

    // ---- SCAFFOLD SIMD R2: the theta-progression oracle + class tests ----

    /// The positions the cache-init reference vectors were generated at
    /// (gen_test_vectors.c, the R2 section): tiny through 256K context.
    const ROPE_R2_POSITIONS: [u32; 8] = [0, 1, 7, 63, 512, 4096, 32768, 262144];

    fn rope_r2_identity_input() -> (Vec<f32>, usize) {
        let n_pos = ROPE_R2_POSITIONS.len();
        let head_dim = 64usize;
        let half_dim = head_dim / 2;
        let mut input: Vec<f32> = vec![0.0; n_pos * head_dim];
        for pi in 0..n_pos {
            for i in 0..half_dim {
                input[pi * head_dim + i] = 1.0;
            }
        }
        (input, head_dim)
    }

    #[test]
    fn ggml_crossval_rope_cache_init_bitexact() {
        // THE R2 ORACLE: ggml's own rope_cache_init theta progression,
        // transcribed into gen_test_vectors.c at the pin, pinned
        // BIT-EXACT against the armed CpuRoPE arm (same-libm comparison:
        // run_crossval.sh regenerates the vectors on the test host).
        // Missing vectors SKIP here; the STRICT crossval gate fails.
        let Some(cos_ref) = load_rope_ref("rope_cache_init_cos_ref.bin") else {
            eprintln!(
                "SKIP: run tests-ggml/run_crossval.sh to generate the RoPE cache-init vectors"
            );
            return;
        };
        let sin_ref = load_rope_ref("rope_cache_init_sin_ref.bin").unwrap();

        let (mut input, head_dim) = rope_r2_identity_input();
        let n_pos = ROPE_R2_POSITIONS.len();
        let half_dim = head_dim / 2;
        cpu_rope_forward_forced(
            CpuRopeArm::ThetaProgression,
            &mut input,
            1,
            n_pos,
            1,
            head_dim,
            &ROPE_R2_POSITIONS,
            10000.0,
            1.0,
        )
        .unwrap();

        let mut n_mismatch = 0usize;
        let mut first: Option<(usize, usize)> = None;
        for pi in 0..n_pos {
            for i in 0..half_dim {
                let got_cos = input[pi * head_dim + i];
                let got_sin = input[pi * head_dim + i + half_dim];
                let ref_cos = cos_ref[pi * head_dim + i];
                let ref_sin = sin_ref[pi * head_dim + i];
                if got_cos.to_bits() != ref_cos.to_bits() || got_sin.to_bits() != ref_sin.to_bits()
                {
                    n_mismatch += 1;
                    if first.is_none() {
                        first = Some((pi, i));
                    }
                }
            }
        }
        assert_eq!(
            n_mismatch,
            0,
            "armed CpuRoPE arm is not bit-exact vs ggml rope_cache_init: \
             {n_mismatch} mismatches, first at (pos#{:?}, pair) = {first:?}",
            first.map(|(pi, _)| ROPE_R2_POSITIONS[pi])
        );
        eprintln!(
            "RoPE cache-init crossval: BIT-EXACT on all {} positions x {} pairs",
            n_pos, half_dim
        );
    }

    #[test]
    fn rope_class_counterexample_and_band() {
        // THE CLASS DOCUMENTATION: the powf arm (the pre-R2 values, the
        // class every standing fingerprint was computed with) vs the
        // theta-progression arm. The NEW arm is the reference now: the
        // old arm gets constructed counterexamples + a measured class
        // band against it. The band GROWS with the angle (pos 262144 ->
        // ~1-ulp-of-theta differences, ~1e-2 on cos/sin) -- the
        // model-visible value-class change the ppl gates arbitrate.
        let (mut x_theta, head_dim) = rope_r2_identity_input();
        let mut x_powf = x_theta.clone();
        let n_pos = ROPE_R2_POSITIONS.len();
        let half_dim = head_dim / 2;
        cpu_rope_forward_forced(
            CpuRopeArm::ThetaProgression,
            &mut x_theta,
            1,
            n_pos,
            1,
            head_dim,
            &ROPE_R2_POSITIONS,
            10000.0,
            1.0,
        )
        .unwrap();
        cpu_rope_forward_forced(
            CpuRopeArm::Powf,
            &mut x_powf,
            1,
            n_pos,
            1,
            head_dim,
            &ROPE_R2_POSITIONS,
            10000.0,
            1.0,
        )
        .unwrap();

        let mut n_diff = 0usize;
        let mut first: Option<(u32, usize)> = None;
        let mut max_abs = 0.0f32;
        for pi in 0..n_pos {
            for i in 0..half_dim {
                let c_theta = x_theta[pi * head_dim + i];
                let c_powf = x_powf[pi * head_dim + i];
                let s_theta = x_theta[pi * head_dim + i + half_dim];
                let s_powf = x_powf[pi * head_dim + i + half_dim];
                if c_theta.to_bits() != c_powf.to_bits() || s_theta.to_bits() != s_powf.to_bits() {
                    n_diff += 1;
                    if first.is_none() {
                        first = Some((ROPE_R2_POSITIONS[pi], i));
                    }
                }
                max_abs = max_abs.max((c_theta - c_powf).abs());
                max_abs = max_abs.max((s_theta - s_powf).abs());
            }
        }
        // Non-vacuity: the classes are GENUINELY different in bits.
        assert!(
            n_diff > 0,
            "powf and theta-progression produced identical bits -- vacuous class test"
        );
        eprintln!(
            "RoPE class band: {n_diff}/{} values differ in bits, first counterexample at (pos, pair)={first:?}, max_abs={max_abs:.6e}",
            n_pos * half_dim * 2
        );
        // The measured class envelope: ~1e-2 at pos 262144 (angle-scale
        // ulp effects), bounded with headroom; the ppl gates carry the
        // model-quality arbitration.
        assert!(
            max_abs <= 0.05,
            "class band exceeded the recorded envelope: {max_abs}"
        );
        // Position 0 is EXACT in both classes (theta=0, cos=1, sin=0):
        // the identity property is class-independent.
        assert_eq!(x_theta[..head_dim].to_vec(), x_powf[..head_dim].to_vec());
    }

    #[test]
    fn rope_bisect_reproduces_powf_bitexact() {
        // The bisect contract: TEMPURA_NO_ROPE_CACHE=1 must reproduce
        // the OLD powf values BIT-EXACTLY (traces/fingerprints stay
        // reproducible both ways). The forced Powf arm vs the verbatim
        // pre-R2 formula recomputed inline.
        let head_dim = 64usize;
        let half_dim = head_dim / 2;
        let mut x_forced = rope_r2_identity_input().0;
        let mut x_inline = x_forced.clone();
        let n_pos = ROPE_R2_POSITIONS.len();
        let theta = 10000.0f32;

        cpu_rope_forward_forced(
            CpuRopeArm::Powf,
            &mut x_forced,
            1,
            n_pos,
            1,
            head_dim,
            &ROPE_R2_POSITIONS,
            theta,
            1.0,
        )
        .unwrap();

        for pi in 0..n_pos {
            let pos = ROPE_R2_POSITIONS[pi] as f32;
            for d in 0..half_dim {
                let freq = pos / theta.powf(2.0 * d as f32 / head_dim as f32);
                let cos_val = freq.cos();
                let sin_val = freq.sin();
                let x0 = x_inline[pi * head_dim + d];
                let x1 = x_inline[pi * head_dim + d + half_dim];
                x_inline[pi * head_dim + d] = x0 * cos_val - x1 * sin_val;
                x_inline[pi * head_dim + d + half_dim] = x0 * sin_val + x1 * cos_val;
            }
        }
        assert_eq!(
            x_forced, x_inline,
            "bisected arm drifted from the pre-R2 powf values"
        );
    }

    #[test]
    fn rope_armed_matches_engine_cache_bitexact() {
        // THE ENGINE-ROUTING AUDIT, made concrete: the precomputed
        // RopeCache `TransformerModel::new` builds for det_rope and the
        // armed CpuRoPE arm are the SAME class -- bit-exact cos/sin at
        // the standard config. The residual routing win would be
        // trig-elimination only (~0.2% composite); recorded in the R2
        // status entry as audited-not-routed.
        let (mut input, head_dim) = rope_r2_identity_input();
        let n_pos = ROPE_R2_POSITIONS.len();
        let half_dim = head_dim / 2;
        let max_pos = ROPE_R2_POSITIONS[n_pos - 1] as usize + 1;
        let cache = RopeCache::new(
            half_dim, max_pos, 10000.0, 1.0, 0.0, 1.0, 32.0, 1.0, 4096, None,
        );
        cpu_rope_forward_forced(
            CpuRopeArm::ThetaProgression,
            &mut input,
            1,
            n_pos,
            1,
            head_dim,
            &ROPE_R2_POSITIONS,
            10000.0,
            1.0,
        )
        .unwrap();
        for pi in 0..n_pos {
            let pos = ROPE_R2_POSITIONS[pi] as usize;
            for i in 0..half_dim {
                let (c_cache, s_cache) = cache.get(pos, i);
                assert_eq!(
                    input[pi * head_dim + i].to_bits(),
                    c_cache.to_bits(),
                    "armed arm vs RopeCache cos diverged at pos {} pair {i}",
                    ROPE_R2_POSITIONS[pi]
                );
                assert_eq!(
                    input[pi * head_dim + i + half_dim].to_bits(),
                    s_cache.to_bits(),
                    "armed arm vs RopeCache sin diverged at pos {} pair {i}",
                    ROPE_R2_POSITIONS[pi]
                );
            }
        }
    }

    #[test]
    fn rope_armed_matches_unified_bitexact() {
        // The det_rope fallback (CpuRoPEUnified, non-precomputed) and
        // the armed CpuRoPE arm are the same class -- bit-exact at the
        // standard config, both arms of the Norm-family dispatch agree.
        let (mut input, head_dim) = rope_r2_identity_input();
        let mut x_unified = input.clone();
        let n_pos = ROPE_R2_POSITIONS.len();
        let half_dim = head_dim / 2;
        cpu_rope_forward_forced(
            CpuRopeArm::ThetaProgression,
            &mut input,
            1,
            n_pos,
            1,
            head_dim,
            &ROPE_R2_POSITIONS,
            10000.0,
            1.0,
        )
        .unwrap();
        let unified = CpuRoPEUnified::new(RoPEMode::NeoX, head_dim);
        unified
            .forward(
                &mut x_unified,
                1,
                n_pos,
                1,
                head_dim,
                &ROPE_R2_POSITIONS,
                10000.0,
                1.0,
            )
            .unwrap();
        for pi in 0..n_pos {
            for i in 0..half_dim {
                assert_eq!(
                    input[pi * head_dim + i].to_bits(),
                    x_unified[pi * head_dim + i].to_bits(),
                    "armed arm vs CpuRoPEUnified cos diverged at pos {} pair {i}",
                    ROPE_R2_POSITIONS[pi]
                );
            }
        }
    }

    fn rope_bisect_child_body() {
        // The stock CpuRoPE dispatch at a fixed deterministic shape:
        // stock==forced bit-identity per arm, exact counter deltas, and
        // the armed/bisected class relation. Positions deliberately
        // span past 512 so the value classes separate unambiguously in
        // bits (at tiny positions the gap can fall inside one ulp).
        let head_dim = 64usize;
        let n_pos = 8usize;
        let positions: Vec<u32> = vec![0, 3, 17, 129, 515, 2049, 8193, 65537];
        let n = n_pos * head_dim;
        let make_input = || -> Vec<f32> {
            (0..n)
                .map(|i| (((i as u32).wrapping_mul(2654435761) % 1000) as f32) / 1000.0 - 0.5)
                .collect()
        };

        let t0 = ROPE_THETA_CALLS.load(std::sync::atomic::Ordering::Relaxed);
        let p0 = ROPE_POWF_CALLS.load(std::sync::atomic::Ordering::Relaxed);
        let mut stock = make_input();
        CpuRoPE
            .forward(&mut stock, 1, n_pos, 1, head_dim, &positions, 10000.0, 1.0)
            .unwrap();
        let td = ROPE_THETA_CALLS.load(std::sync::atomic::Ordering::Relaxed) - t0;
        let pd = ROPE_POWF_CALLS.load(std::sync::atomic::Ordering::Relaxed) - p0;

        let mut forced_theta = make_input();
        cpu_rope_forward_forced(
            CpuRopeArm::ThetaProgression,
            &mut forced_theta,
            1,
            n_pos,
            1,
            head_dim,
            &positions,
            10000.0,
            1.0,
        )
        .unwrap();
        let mut forced_powf = make_input();
        cpu_rope_forward_forced(
            CpuRopeArm::Powf,
            &mut forced_powf,
            1,
            n_pos,
            1,
            head_dim,
            &positions,
            10000.0,
            1.0,
        )
        .unwrap();

        let bisected = std::env::var("TEMPURA_NO_ROPE_CACHE")
            .map(|v| v != "0")
            .unwrap_or(false);
        if bisected {
            assert_eq!(td, 0, "bisected child: the theta arm must not serve");
            assert!(pd >= 1, "bisected child: the powf arm must serve");
            assert_eq!(stock, forced_powf, "bisected stock != forced powf");
        } else {
            assert!(td >= 1, "armed child: the theta arm must serve");
            assert_eq!(pd, 0, "armed child: the powf arm must not serve");
            assert_eq!(stock, forced_theta, "armed stock != forced theta");
        }
        // The two classes differ in bits at this shape on EVERY host
        // (no SIMD-lane degeneracy to fall back on).
        assert_ne!(
            forced_theta, forced_powf,
            "value classes collapsed -- vacuous wiring test"
        );

        let fp: String = stock
            .iter()
            .map(|x| format!("{:08x}", x.to_bits()))
            .collect();
        println!("ROPE_BISECT_FP {fp}");
        println!("ROPE_BISECT_COUNTS {td} {pd}");
    }

    /// Child half of `rope_bisect_wiring`; also a live regression test
    /// of the DEFAULT (armed) arm under a plain suite run.
    #[test]
    fn rope_bisect_child() {
        rope_bisect_child_body();
    }

    #[test]
    fn rope_bisect_wiring() {
        // The OnceLock bisect caches the env on first call, so each arm
        // needs its own process. Two children: armed (default) and
        // bisected. Each child proves its own stock==forced identity +
        // counter deltas; the PARENT's cross-child check is the
        // NON-VACUITY of the value class: the armed and bisected
        // fingerprints must DIFFER (host-independent -- unlike the R1
        // SIMD levers, the theta-progression class has no lane-width
        // degeneracy at any shape).
        let exe = std::env::current_exe().expect("test binary path");
        let child_name = "rope::tests::rope_bisect_child";
        let envs: [Option<[(&str, &str); 1]>; 2] = [None, Some([("TEMPURA_NO_ROPE_CACHE", "1")])];
        let mut fps = Vec::new();
        for env in envs.iter() {
            let mut cmd = std::process::Command::new(&exe);
            cmd.args(["--exact", child_name, "--nocapture", "--test-threads=1"]);
            match env {
                Some(pairs) => {
                    for (k, v) in pairs {
                        cmd.env(k, v);
                    }
                }
                None => {
                    cmd.env_remove("TEMPURA_NO_ROPE_CACHE");
                }
            }
            let out = cmd.output().expect("spawn test binary");
            assert!(
                out.status.success(),
                "child {:?} failed:\nstdout:\n{}\nstderr:\n{}",
                env,
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr),
            );
            let stdout = String::from_utf8_lossy(&out.stdout);
            let fp = stdout
                .split("ROPE_BISECT_FP ")
                .nth(1)
                .map(|s| s.trim().to_string())
                .expect("child fingerprint line");
            let fp = fp.split_whitespace().next().unwrap_or(&fp).to_string();
            fps.push(fp);
        }
        eprintln!(
            "rope bisect fps: armed[0] head={}.., bisected[1] head={}..",
            &fps[0][..16.min(fps[0].len())],
            &fps[1][..16.min(fps[1].len())]
        );
        assert_ne!(
            fps[0], fps[1],
            "armed and bisected fingerprints must differ (the value class is real)"
        );
    }

    #[test]
    fn unified_precomputed_boundary_row_matches_larger_table_bitexact() {
        // THE BOUNDARY FIX'S CLASS PIN (R2, found by the tg128 leg on
        // the 8B serving path): a position AT/BEYOND max_positions
        // serves the on-the-fly theta progression, and it must equal --
        // bit-exactly -- what a bigger table would have served (same op
        // sequence as RopeCache::new's row).
        let head_dim = 64usize;
        let positions = [8u32]; // == max_positions of the small cache
        let make = |max_pos: usize| {
            let cache = RopeCache::new(32, max_pos, 10000.0, 1.0, 0.0, 1.0, 32.0, 1.0, 4096, None);
            let mut rope = CpuRoPEUnified::new(RoPEMode::NeoX, head_dim);
            rope.precomputed = Some(std::sync::Arc::new(cache));
            let mut x: Vec<f32> = (0..head_dim)
                .map(|i| ((i as u32).wrapping_mul(2654435761) % 1000) as f32 / 1000.0 - 0.5)
                .collect();
            rope.forward(&mut x, 1, 1, 1, head_dim, &positions, 10000.0, 1.0)
                .unwrap();
            x
        };
        let small = make(8); // pos 8 >= max_positions 8 -> the fallback
        let large = make(9); // pos 8 < 9 -> the table row
        assert_eq!(
            small, large,
            "boundary fallback diverged from the table class"
        );
        // Two past the boundary as well (the fallback generalizes).
        let positions = [9u32];
        let make2 = |max_pos: usize| {
            let cache = RopeCache::new(32, max_pos, 10000.0, 1.0, 0.0, 1.0, 32.0, 1.0, 4096, None);
            let mut rope = CpuRoPEUnified::new(RoPEMode::NeoX, head_dim);
            rope.precomputed = Some(std::sync::Arc::new(cache));
            let mut x: Vec<f32> = (0..head_dim)
                .map(|i| ((i as u32).wrapping_mul(2654435761) % 1000) as f32 / 1000.0 - 0.5)
                .collect();
            rope.forward(&mut x, 1, 1, 1, head_dim, &positions, 10000.0, 1.0)
                .unwrap();
            x
        };
        assert_eq!(
            make2(8),
            make2(10),
            "fallback at pos 9 diverged from the table class"
        );
    }

    mod prop_tests {
        use super::*;
        use proptest::prelude::*;

        proptest! {
            #[test]
            fn prop_rotation_preserves_l2_norm(
                head_dim in (2usize..8usize).prop_filter("must be even", |d| d % 2 == 0),
                position in 0u32..128u32,
            ) {
                let rope = CpuRoPE;
                let mut data: Vec<f32> = (0..head_dim).map(|i| (i as f32 + 1.0) * 0.1).collect();
                let l2_before: f32 = data.iter().map(|v| v * v).sum::<f32>().sqrt();
                rope.forward(&mut data, 1, 1, 1, head_dim, &[position], 10000.0, 1.0).unwrap();
                let l2_after: f32 = data.iter().map(|v| v * v).sum::<f32>().sqrt();
                prop_assert!((l2_before - l2_after).abs() < 1e-4,
                    "L2 changed: {l2_before} -> {l2_after}");
            }

            #[test]
            fn prop_position_zero_is_identity(
                head_dim in (2usize..8usize).prop_filter("must be even", |d| d % 2 == 0),
            ) {
                let rope = CpuRoPE;
                let original: Vec<f32> = (0..head_dim).map(|i| (i as f32 + 1.0) * 0.3).collect();
                let mut data = original.clone();
                rope.forward(&mut data, 1, 1, 1, head_dim, &[0], 10000.0, 1.0).unwrap();
                for (i, (a, b)) in original.iter().zip(data.iter()).enumerate() {
                    prop_assert!((a - b).abs() < 1e-5,
                        "position 0 should be identity, diff at {i}: {a} vs {b}");
                }
            }

            // ---- SCAFFOLD SIMD R2: theta-progression f32 properties ----

            #[test]
            fn prop_theta_progression_monotone_nonincreasing(
                head_dim in (4usize..=128usize).prop_filter("must be even", |d| d % 2 == 0),
                position in 0u32..4096u32,
                freq_base in 10000.0f32..=1000000.0f32,
            ) {
                // Within its domain (theta_scale in (0,1), non-negative
                // positions), the progressive theta sequence is
                // non-increasing: multiplying a non-negative f32 by
                // theta_scale <= 1 can only shrink or hold (the exact
                // product is < the input, and round-to-nearest cannot
                // round above it). Monotonicity is what makes the
                // progression a well-formed frequency ladder.
                let half_dim = head_dim / 2;
                let theta_scale: f32 = freq_base.powf(-2.0 / head_dim as f32);
                prop_assert!((0.0 < theta_scale) && (theta_scale < 1.0));
                let mut theta = position as f32;
                for _ in 0..half_dim {
                    let next = theta * theta_scale;
                    prop_assert!(next <= theta,
                        "theta progression increased: {theta} -> {next}");
                    theta = next;
                }
            }

            #[test]
            fn prop_armed_rope_cos_sin_bounded(
                head_dim in (4usize..=64usize).prop_filter("must be even", |d| d % 2 == 0),
                position in 0u32..4096u32,
            ) {
                // cos/sin magnitudes stay within [-attn_factor*(1+eps),
                // +attn_factor*(1+eps)] on the armed arm: libm cosf/sinf
                // are within 1 ulp of [-1,1] and the mscale multiply
                // cannot exceed the next representable value.
                let attn_factor = 1.0f32;
                let (mut input, _) = {
                    let n = head_dim; // one position, one head
                    let mut v = vec![1.0f32; n / 2];
                    v.extend(std::iter::repeat(0.0).take(n / 2));
                    (v, n)
                };
                cpu_rope_forward_forced(
                    CpuRopeArm::ThetaProgression,
                    &mut input,
                    1, 1, 1,
                    head_dim,
                    &[position],
                    10000.0,
                    attn_factor,
                ).unwrap();
                let bound = attn_factor * (1.0 + 1e-6);
                for (i, &v) in input.iter().enumerate() {
                    prop_assert!(v.abs() <= bound,
                        "cos/sin magnitude {v} exceeded bound at dim {i} (pos {position})");
                }
            }
        }
    }

    #[test]
    fn test_rope_cache_matches_onthefly_neox() {
        let head_dim = 8;
        let max_pos = 16;
        let freq_base = 10000.0f32;
        let cache = RopeCache::new(
            head_dim / 2,
            max_pos,
            freq_base,
            1.0,
            0.0,
            1.0,
            32.0,
            1.0,
            max_pos,
            None,
        );

        let mut rope_cached = CpuRoPEUnified::new(RoPEMode::NeoX, head_dim);
        rope_cached.precomputed = Some(std::sync::Arc::new(cache));

        let rope_onthefly = CpuRoPEUnified::new(RoPEMode::NeoX, head_dim);

        for pos in [0u32, 1, 3, 7, 15] {
            let orig: Vec<f32> = (0..head_dim).map(|i| (i as f32 + 1.0) * 0.1).collect();
            let positions = vec![pos];

            let mut x_cached = orig.clone();
            rope_cached
                .forward(&mut x_cached, 1, 1, 1, head_dim, &positions, freq_base, 1.0)
                .unwrap();

            let mut x_onthefly = orig.clone();
            rope_onthefly
                .forward(
                    &mut x_onthefly,
                    1,
                    1,
                    1,
                    head_dim,
                    &positions,
                    freq_base,
                    1.0,
                )
                .unwrap();

            for (i, (a, b)) in x_cached.iter().zip(x_onthefly.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-6,
                    "cached vs on-the-fly mismatch at pos={pos} dim={i}: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn test_rope_cache_matches_onthefly_normal() {
        let head_dim = 8;
        let max_pos = 16;
        let freq_base = 10000.0f32;
        let cache = RopeCache::new(
            head_dim / 2,
            max_pos,
            freq_base,
            1.0,
            0.0,
            1.0,
            32.0,
            1.0,
            max_pos,
            None,
        );

        let mut rope_cached = CpuRoPEUnified::new(RoPEMode::Normal, head_dim);
        rope_cached.precomputed = Some(std::sync::Arc::new(cache));

        let rope_onthefly = CpuRoPEUnified::new(RoPEMode::Normal, head_dim);

        for pos in [0u32, 1, 5, 10] {
            let orig: Vec<f32> = (0..head_dim).map(|i| (i as f32 + 1.0) * 0.2).collect();
            let positions = vec![pos];

            let mut x_cached = orig.clone();
            rope_cached
                .forward(&mut x_cached, 1, 1, 1, head_dim, &positions, freq_base, 1.0)
                .unwrap();

            let mut x_onthefly = orig.clone();
            rope_onthefly
                .forward(
                    &mut x_onthefly,
                    1,
                    1,
                    1,
                    head_dim,
                    &positions,
                    freq_base,
                    1.0,
                )
                .unwrap();

            for (i, (a, b)) in x_cached.iter().zip(x_onthefly.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-6,
                    "cached vs on-the-fly mismatch at pos={pos} dim={i}: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn test_rope_cache_build_cache_method() {
        let head_dim = 8;
        let freq_base = 10000.0f32;

        let mut rope = CpuRoPEUnified::new(RoPEMode::NeoX, head_dim);
        rope.build_cache(64, freq_base);
        assert!(rope.precomputed.is_some());

        let cache = rope.precomputed.as_ref().unwrap();
        assert_eq!(cache.max_positions, 64);
        assert_eq!(cache.half_dim, head_dim / 2);
        assert_eq!(cache.cos.len(), 64 * head_dim / 2);
        assert_eq!(cache.sin.len(), 64 * head_dim / 2);

        let (cv, sv) = cache.get(0, 0);
        assert!((cv - 1.0).abs() < 1e-6, "cos(0) should be 1.0, got {cv}");
        assert!(sv.abs() < 1e-6, "sin(0) should be 0.0, got {sv}");
    }

    // ---- E3 long-context (issue #38): deep-position pins past 4k ----
    //
    // The C-vector oracle ladders pin {0,1,7,63,512,4096,32768,262144}
    // bit-exact, and the proptest positions cap at 4096 EXCLUSIVE -- no
    // Rust-level pin covers the BETWEEN-ladder deep positions. These
    // three pins run unconditionally against the exact documented math
    // (the theta progression: theta starts at the position and
    // multiplies by theta_scale per pair; the class doc on CpuRopeArm::
    // ThetaProgression), at the standard config (freq_scale 1, no freq
    // factors, ext_factor 0).

    /// f64 theta-progression reference: the documented rope class in
    /// real arithmetic (progression == pos * base^(-2i/n_dims) exactly;
    /// f64 accumulation error ~1e-13, negligible against the f32 band).
    fn rope_f64_progression(pos: u32, head_dim: usize, base: f64) -> (Vec<f64>, Vec<f64>) {
        let half = head_dim / 2;
        let theta_scale = base.powf(-2.0 / head_dim as f64);
        let mut cos_v = Vec::with_capacity(half);
        let mut sin_v = Vec::with_capacity(half);
        let mut th = pos as f64;
        for _ in 0..half {
            cos_v.push(th.cos());
            sin_v.push(th.sin());
            th *= theta_scale;
        }
        (cos_v, sin_v)
    }

    #[test]
    fn rope_deep_positions_past_4096_match_exact_math() {
        // The armed CpuRoPE arm (on-the-fly theta progression, the f32
        // plain-forward path) at deep positions PAST the 4k ladder
        // point. Identity input (the crossval convention): x[i]=1,
        // x[i+half]=0 -> out[i]=cos_i, out[i+half]=sin_i.
        let head_dim = 64usize;
        let half = head_dim / 2;
        let base = 10000.0f32;
        let positions: [u32; 6] = [4095, 4096, 4097, 4200, 8192, 65536];
        let n = positions.len();
        let mut input: Vec<f32> = vec![0.0; n * head_dim];
        for s in 0..n {
            for i in 0..half {
                input[s * head_dim + i] = 1.0;
            }
        }
        CpuRoPE
            .forward(&mut input, 1, n, 1, head_dim, &positions, base, 1.0)
            .unwrap();

        let mut max_band = 0.0f64;
        for (s, &pos) in positions.iter().enumerate() {
            let (cos_ref, sin_ref) = rope_f64_progression(pos, head_dim, base as f64);
            for i in 0..half {
                let got_c = input[s * head_dim + i] as f64;
                let got_s = input[s * head_dim + i + half] as f64;
                max_band = max_band.max((got_c - cos_ref[i]).abs());
                max_band = max_band.max((got_s - sin_ref[i]).abs());
            }
        }
        // The band GROWS with the position angle (the recorded class:
        // f32 progression rounding is angle-scale; ulp(pos)/2 dominates
        // the early pairs). Bound = ~8x the measured envelope (6.6e-4
        // at pos 65536, head_dim 64) so the pin tolerates libm
        // variation but catches any real class drift (a theta_scale
        // error or a position off-by-one is an O(1) angle error).
        eprintln!("rope deep-position band vs exact math: {max_band:.6e}");
        assert!(
            max_band < 5e-3,
            "armed rope past 4k diverged from exact math: {max_band}"
        );
    }

    #[test]
    fn rope_cache_deep_rows_past_4096_match_exact_math() {
        // The PREBUILT TABLE the serving path reads (RopeCache rows --
        // CpuRoPEUnified::precomputed, the llama-arch Norm-rope route)
        // at deep rows past 4096, against the same f64 progression.
        let head_dim = 64usize;
        let half = head_dim / 2;
        let max_positions = 8192usize;
        let cache = RopeCache::new(
            half,
            max_positions,
            10000.0,
            1.0,
            0.0,
            1.0,
            32.0,
            1.0,
            max_positions,
            None,
        );
        assert_eq!(cache.max_positions, max_positions);
        assert_eq!(cache.cos.len(), max_positions * half);

        let mut max_band = 0.0f64;
        for pos in [4095usize, 4096, 4200, 8191] {
            let (cos_ref, sin_ref) = rope_f64_progression(pos as u32, head_dim, 10000.0);
            for i in 0..half {
                let (c, s) = cache.get(pos, i);
                max_band = max_band.max((c as f64 - cos_ref[i]).abs());
                max_band = max_band.max((s as f64 - sin_ref[i]).abs());
            }
        }
        eprintln!("rope-cache deep-row band vs exact math: {max_band:.6e}");
        assert!(
            max_band < 5e-3,
            "rope table rows past 4k diverged from exact math: {max_band}"
        );
    }

    #[test]
    fn unified_precomputed_fallback_past_4096_boundary_bitexact() {
        // The R2 boundary pin at the PRODUCTION 4096 scale (the found
        // crash shape: RopeCache sized max_positions == max_seq_len ==
        // 4096, the server default). Positions at/past the table serve
        // the on-the-fly progression and must be BIT-EXACT with what a
        // bigger table would have served. Normal mode = the llama-arch
        // serving route; the existing small-scale pin covers NeoX.
        let head_dim = 64usize;
        let run = |max_positions: usize, pos: u32| -> Vec<f32> {
            let cache = RopeCache::new(
                head_dim / 2,
                max_positions,
                10000.0,
                1.0,
                0.0,
                1.0,
                32.0,
                1.0,
                max_positions,
                None,
            );
            let mut rope = CpuRoPEUnified::new(RoPEMode::Normal, head_dim);
            rope.precomputed = Some(std::sync::Arc::new(cache));
            let mut x: Vec<f32> = (0..head_dim)
                .map(|i| ((i as u32).wrapping_mul(2654435761) % 1000) as f32 / 1000.0 - 0.5)
                .collect();
            rope.forward(&mut x, 1, 1, 1, head_dim, &[pos], 10000.0, 1.0)
                .unwrap();
            x
        };
        for pos in [4096u32, 4097, 4200] {
            let fallback = run(4096, pos); // pos >= max_positions -> on-the-fly
            let table_row = run(8192, pos); // pos < max_positions -> the table
            assert_eq!(
                fallback, table_row,
                "fallback at pos {pos} diverged from the table class (4096-scale boundary)"
            );
        }
    }
}

#[cfg(feature = "cuda")]
pub type CudaRoPE = crate::cutile_rope::CutileRoPE;

#[cfg(feature = "cuda")]
impl crate::VerifiedEquivalent<CpuRoPE> for CudaRoPE {
    fn max_relative_error() -> f64 {
        0.0001
    }
    fn proof_name() -> &'static str {
        "verus:gpu_kernels::lemma_cutile_rope_bounded_error"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Proven
    }
}
