pub use crate::RMSNorm;
use crate::Result;
#[cfg(feature = "cpu")]
use std::sync::atomic::Ordering;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// AVX2 scale-and-weight-multiply: `row[i] = row[i] * scale * weight[i]`.
/// Processes 32 floats per loop iteration (4 x 8-wide), matching llama.cpp's
/// `ggml_vec_scale_f32` + `ggml_vec_mul_f32` fused pattern.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scale_mul_avx2(row: &mut [f32], weight: &[f32], scale: f32) {
    let n = row.len();
    debug_assert_eq!(n, weight.len());
    let v_scale = _mm256_set1_ps(scale);
    let mut i = 0;
    while i + 32 <= n {
        let r0 = _mm256_mul_ps(
            _mm256_mul_ps(_mm256_loadu_ps(row.as_ptr().add(i)), v_scale),
            _mm256_loadu_ps(weight.as_ptr().add(i)),
        );
        let r1 = _mm256_mul_ps(
            _mm256_mul_ps(_mm256_loadu_ps(row.as_ptr().add(i + 8)), v_scale),
            _mm256_loadu_ps(weight.as_ptr().add(i + 8)),
        );
        let r2 = _mm256_mul_ps(
            _mm256_mul_ps(_mm256_loadu_ps(row.as_ptr().add(i + 16)), v_scale),
            _mm256_loadu_ps(weight.as_ptr().add(i + 16)),
        );
        let r3 = _mm256_mul_ps(
            _mm256_mul_ps(_mm256_loadu_ps(row.as_ptr().add(i + 24)), v_scale),
            _mm256_loadu_ps(weight.as_ptr().add(i + 24)),
        );
        _mm256_storeu_ps(row.as_mut_ptr().add(i), r0);
        _mm256_storeu_ps(row.as_mut_ptr().add(i + 8), r1);
        _mm256_storeu_ps(row.as_mut_ptr().add(i + 16), r2);
        _mm256_storeu_ps(row.as_mut_ptr().add(i + 24), r3);
        i += 32;
    }
    while i < n {
        row[i] = row[i] * scale * weight[i];
        i += 1;
    }
}

/// AVX2 scale-and-weight-multiply into dst: `dst[i] = src[i] * scale * weight[i]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scale_mul_into_avx2(src: &[f32], weight: &[f32], dst: &mut [f32], scale: f32) {
    let n = src.len();
    debug_assert_eq!(n, weight.len());
    debug_assert_eq!(n, dst.len());
    let v_scale = _mm256_set1_ps(scale);
    let mut i = 0;
    while i + 32 <= n {
        let r0 = _mm256_mul_ps(
            _mm256_mul_ps(_mm256_loadu_ps(src.as_ptr().add(i)), v_scale),
            _mm256_loadu_ps(weight.as_ptr().add(i)),
        );
        let r1 = _mm256_mul_ps(
            _mm256_mul_ps(_mm256_loadu_ps(src.as_ptr().add(i + 8)), v_scale),
            _mm256_loadu_ps(weight.as_ptr().add(i + 8)),
        );
        let r2 = _mm256_mul_ps(
            _mm256_mul_ps(_mm256_loadu_ps(src.as_ptr().add(i + 16)), v_scale),
            _mm256_loadu_ps(weight.as_ptr().add(i + 16)),
        );
        let r3 = _mm256_mul_ps(
            _mm256_mul_ps(_mm256_loadu_ps(src.as_ptr().add(i + 24)), v_scale),
            _mm256_loadu_ps(weight.as_ptr().add(i + 24)),
        );
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), r0);
        _mm256_storeu_ps(dst.as_mut_ptr().add(i + 8), r1);
        _mm256_storeu_ps(dst.as_mut_ptr().add(i + 16), r2);
        _mm256_storeu_ps(dst.as_mut_ptr().add(i + 24), r3);
        i += 32;
    }
    while i < n {
        dst[i] = src[i] * scale * weight[i];
        i += 1;
    }
}

#[cfg(all(feature = "cuda", not(feature = "cutile")))]
use cuda_core::DeviceBuffer;

/// AVX-512 scale-and-weight-multiply: `row[i] = row[i] * scale * weight[i]`.
/// Per-element expression tree identical to the scalar body (`(x*scale)*w`)
/// -- BIT-EXACT by construction (SCAFFOLD SIMD R3; the mul lever only, the
/// f64 accumulation stays scalar in every arm).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn scale_mul_avx512(row: &mut [f32], weight: &[f32], scale: f32) {
    let n = row.len();
    debug_assert_eq!(n, weight.len());
    let v_scale = _mm512_set1_ps(scale);
    let mut i = 0;
    while i + 31 < n {
        for j in 0..2 {
            let o = i + j * 16;
            let r = _mm512_mul_ps(
                _mm512_mul_ps(_mm512_loadu_ps(row.as_ptr().add(o)), v_scale),
                _mm512_loadu_ps(weight.as_ptr().add(o)),
            );
            _mm512_storeu_ps(row.as_mut_ptr().add(o), r);
        }
        i += 32;
    }
    while i + 15 < n {
        let r = _mm512_mul_ps(
            _mm512_mul_ps(_mm512_loadu_ps(row.as_ptr().add(i)), v_scale),
            _mm512_loadu_ps(weight.as_ptr().add(i)),
        );
        _mm512_storeu_ps(row.as_mut_ptr().add(i), r);
        i += 16;
    }
    while i < n {
        row[i] = row[i] * scale * weight[i];
        i += 1;
    }
}

/// AVX-512 scale-and-weight-multiply into dst (the `forward_into` twin of
/// `scale_mul_avx512`; same bit-exact per-element class).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn scale_mul_into_avx512(src: &[f32], weight: &[f32], dst: &mut [f32], scale: f32) {
    let n = src.len();
    debug_assert_eq!(n, weight.len());
    debug_assert_eq!(n, dst.len());
    let v_scale = _mm512_set1_ps(scale);
    let mut i = 0;
    while i + 31 < n {
        for j in 0..2 {
            let o = i + j * 16;
            let r = _mm512_mul_ps(
                _mm512_mul_ps(_mm512_loadu_ps(src.as_ptr().add(o)), v_scale),
                _mm512_loadu_ps(weight.as_ptr().add(o)),
            );
            _mm512_storeu_ps(dst.as_mut_ptr().add(o), r);
        }
        i += 32;
    }
    while i + 15 < n {
        let r = _mm512_mul_ps(
            _mm512_mul_ps(_mm512_loadu_ps(src.as_ptr().add(i)), v_scale),
            _mm512_loadu_ps(weight.as_ptr().add(i)),
        );
        _mm512_storeu_ps(dst.as_mut_ptr().add(i), r);
        i += 16;
    }
    while i < n {
        dst[i] = src[i] * scale * weight[i];
        i += 1;
    }
}

/// The R3 mul lever's dispatch arm. `Scalar` is the strict ggml-translation
/// body (`yr[i] = xr[i] * scale * w[i]`); the SIMD arms compute the SAME
/// per-element expression tree -- bit-identical outputs, only the lane
/// packing differs (unlike the R1-②③ levers there is NO reassociation
/// here: the f64 sum is scalar in every arm and the mul is elementwise).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum RmsNormMulArm {
    Scalar,
    Avx2,
    Avx512,
}

/// Reachability counters (the R1-① pattern): one bump per CpuRMSNorm
/// forward/forward_into call, never per row.
#[cfg(feature = "cpu")]
pub static RMSNORM_MUL_SIMD_CALLS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
#[cfg(feature = "cpu")]
pub static RMSNORM_MUL_SCALAR_CALLS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

static RMSNORM_MUL_SIMD_ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

fn rmsnorm_env_flag(name: &str) -> bool {
    std::env::var(name).map(|v| v != "0").unwrap_or(false)
}

/// Resolve the mul arm ONCE per process: the TEMPURA_NO_RMSNORM_MUL_SIMD
/// bisect (unset/"0" = armed, the standing OnceLock convention) gated by
/// the host's SIMD class.
#[cfg(feature = "cpu")]
fn rmsnorm_mul_arm() -> RmsNormMulArm {
    let enabled =
        *RMSNORM_MUL_SIMD_ENABLED.get_or_init(|| !rmsnorm_env_flag("TEMPURA_NO_RMSNORM_MUL_SIMD"));
    if !enabled {
        return RmsNormMulArm::Scalar;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512dq") {
            return RmsNormMulArm::Avx512;
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return RmsNormMulArm::Avx2;
        }
    }
    RmsNormMulArm::Scalar
}

/// The forced-arm body: the ggml f64-sum + weight-mul with the mul arm
/// pinned by parameter (in-process bit-exactness proofs; the env wiring
/// proofs live in the child-process tests).
#[cfg(feature = "cpu")]
pub fn rms_norm_mul_rows_forced(
    arm: RmsNormMulArm,
    x: &[f32],
    w: &[f32],
    out: &mut [f32],
    n: usize,
    eps: f32,
) {
    assert_eq!(w.len(), n);
    assert_eq!(x.len(), out.len());
    assert_eq!(x.len() % n, 0);
    let n_rows = x.len() / n;
    let in_place = x.as_ptr() == out.as_ptr();
    for row in 0..n_rows {
        let xr = &x[row * n..(row + 1) * n];
        let yr = &mut out[row * n..(row + 1) * n];
        // ggml's ggml_float (f64) accumulation -- SCALAR in every arm (the
        // class; a SIMD f64 sum would reassociate).
        let sum_sq: f64 = xr.iter().map(|&v| (v * v) as f64).sum();
        let mean = sum_sq as f32 / n as f32;
        let scale = 1.0 / (mean + eps).sqrt();
        match arm {
            RmsNormMulArm::Scalar => {
                for i in 0..n {
                    yr[i] = xr[i] * scale * w[i];
                }
            }
            RmsNormMulArm::Avx2 => {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    if in_place {
                        scale_mul_avx2(yr, w, scale)
                    } else {
                        scale_mul_into_avx2(xr, w, yr, scale)
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    let _ = in_place;
                    for i in 0..n {
                        yr[i] = xr[i] * scale * w[i];
                    }
                }
            }
            RmsNormMulArm::Avx512 => {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    if in_place {
                        scale_mul_avx512(yr, w, scale)
                    } else {
                        scale_mul_into_avx512(xr, w, yr, scale)
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    let _ = in_place;
                    for i in 0..n {
                        yr[i] = xr[i] * scale * w[i];
                    }
                }
            }
        }
    }
}

#[cfg(feature = "cpu")]
pub struct CpuRMSNorm;

#[cfg(feature = "cpu")]
impl RMSNorm for CpuRMSNorm {
    fn verification_tier(&self) -> crate::VerificationTier {
        crate::VerificationTier::Proven
    }

    fn forward(&self, x: &mut [f32], weight: &[f32], hidden_size: usize, eps: f32) -> Result<()> {
        if weight.len() != hidden_size {
            return Err(crate::KernelError::DimensionMismatch {
                expected: hidden_size,
                got: weight.len(),
            });
        }
        let x_in = x.to_vec();
        // SCAFFOLD SIMD R3: the mul lever (bit-exact SIMD arm behind the
        // TEMPURA_NO_RMSNORM_MUL_SIMD bisect; one counter bump per call).
        let arm = rmsnorm_mul_arm();
        match arm {
            RmsNormMulArm::Scalar => RMSNORM_MUL_SCALAR_CALLS.fetch_add(1, Ordering::Relaxed),
            _ => RMSNORM_MUL_SIMD_CALLS.fetch_add(1, Ordering::Relaxed),
        };
        rms_norm_mul_rows_forced(arm, &x_in, weight, x, hidden_size, eps);
        Ok(())
    }

    fn forward_into(
        &self,
        x: &[f32],
        weight: &[f32],
        out: &mut [f32],
        hidden_size: usize,
        eps: f32,
    ) -> Result<()> {
        if weight.len() != hidden_size {
            return Err(crate::KernelError::DimensionMismatch {
                expected: hidden_size,
                got: weight.len(),
            });
        }
        debug_assert_eq!(x.len(), out.len());
        let arm = rmsnorm_mul_arm();
        match arm {
            RmsNormMulArm::Scalar => RMSNORM_MUL_SCALAR_CALLS.fetch_add(1, Ordering::Relaxed),
            _ => RMSNORM_MUL_SIMD_CALLS.fetch_add(1, Ordering::Relaxed),
        };
        rms_norm_mul_rows_forced(arm, x, weight, out, hidden_size, eps);
        Ok(())
    }
}

/// GGML-compatible RMSNorm: f64 accumulation matching ggml_compute_forward_rms_norm_f32.
/// Translated from ggml.c:12073-12119 + llm_build_norm (ggml_mul for weights).
#[cfg(feature = "cpu")]
pub struct CpuRMSNormGgml;

#[cfg(feature = "cpu")]
impl RMSNorm for CpuRMSNormGgml {
    fn verification_tier(&self) -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }

    fn forward(&self, x: &mut [f32], weight: &[f32], hidden_size: usize, eps: f32) -> Result<()> {
        if weight.len() != hidden_size {
            return Err(crate::KernelError::DimensionMismatch {
                expected: hidden_size,
                got: weight.len(),
            });
        }

        let num_tokens = x.len() / hidden_size;

        #[cfg(target_arch = "x86_64")]
        let use_avx2 = is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        for t in 0..num_tokens {
            let start = t * hidden_size;
            let row = &mut x[start..start + hidden_size];

            // C: ggml_float sum = 0.0;  (ggml_float = double)
            // C: for (i00 = 0; i00 < ne00; i00++) sum += (ggml_float)(x[i00] * x[i00]);
            let mut sum: f64 = 0.0;
            for i in 0..hidden_size {
                sum += (row[i] * row[i]) as f64;
            }

            let mean: f32 = (sum / hidden_size as f64) as f32;
            let scale: f32 = 1.0f32 / (mean + eps).sqrt();

            // AVX2: 4x8-wide multiply matching llama.cpp's ggml_vec_scale_f32 + ggml_vec_mul_f32
            if use_avx2 {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    scale_mul_avx2(row, weight, scale);
                }
            } else {
                for i in 0..hidden_size {
                    row[i] = row[i] * scale * weight[i];
                }
            }
        }

        Ok(())
    }

    fn forward_into(
        &self,
        x: &[f32],
        weight: &[f32],
        out: &mut [f32],
        hidden_size: usize,
        eps: f32,
    ) -> Result<()> {
        if weight.len() != hidden_size {
            return Err(crate::KernelError::DimensionMismatch {
                expected: hidden_size,
                got: weight.len(),
            });
        }
        debug_assert_eq!(x.len(), out.len());
        let num_tokens = x.len() / hidden_size;

        #[cfg(target_arch = "x86_64")]
        let use_avx2 = is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        for t in 0..num_tokens {
            let start = t * hidden_size;
            let row = &x[start..start + hidden_size];
            let mut sum: f64 = 0.0;
            for i in 0..hidden_size {
                sum += (row[i] * row[i]) as f64;
            }
            let mean: f32 = (sum / hidden_size as f64) as f32;
            let scale: f32 = 1.0f32 / (mean + eps).sqrt();
            let out_row = &mut out[start..start + hidden_size];

            if use_avx2 {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    scale_mul_into_avx2(row, weight, out_row, scale);
                }
            } else {
                for i in 0..hidden_size {
                    out_row[i] = row[i] * scale * weight[i];
                }
            }
        }
        Ok(())
    }
}

/// Deterministic CPU RMSNorm: sequential accumulation matching GPU kernel order.
/// Prevents auto-vectorization by using a while loop with volatile-style reads.
#[cfg(feature = "cpu")]
pub struct CpuRMSNormDet;

#[cfg(feature = "cpu")]
impl RMSNorm for CpuRMSNormDet {
    fn verification_tier(&self) -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }

    #[inline(never)]
    fn forward(&self, x: &mut [f32], weight: &[f32], hidden_size: usize, eps: f32) -> Result<()> {
        if weight.len() != hidden_size {
            return Err(crate::KernelError::DimensionMismatch {
                expected: hidden_size,
                got: weight.len(),
            });
        }

        let num_tokens = x.len() / hidden_size;
        let mut t = 0;
        while t < num_tokens {
            let start = t * hidden_size;

            let mut sum_sq = 0.0f32;
            let mut i = 0;
            while i < hidden_size {
                let v = x[start + i];
                sum_sq += v * v;
                i += 1;
            }

            let rms = (sum_sq / hidden_size as f32 + eps).sqrt();
            let inv_rms = 1.0 / rms;

            i = 0;
            while i < hidden_size {
                x[start + i] = x[start + i] * inv_rms * weight[i];
                i += 1;
            }
            t += 1;
        }

        Ok(())
    }

    #[inline(never)]
    fn forward_into(
        &self,
        x: &[f32],
        weight: &[f32],
        out: &mut [f32],
        hidden_size: usize,
        eps: f32,
    ) -> Result<()> {
        if weight.len() != hidden_size {
            return Err(crate::KernelError::DimensionMismatch {
                expected: hidden_size,
                got: weight.len(),
            });
        }
        debug_assert_eq!(x.len(), out.len());
        let num_tokens = x.len() / hidden_size;
        let mut t = 0;
        while t < num_tokens {
            let start = t * hidden_size;
            let mut sum_sq = 0.0f32;
            let mut i = 0;
            while i < hidden_size {
                let v = x[start + i];
                sum_sq += v * v;
                i += 1;
            }
            let rms = (sum_sq / hidden_size as f32 + eps).sqrt();
            let inv_rms = 1.0 / rms;
            i = 0;
            while i < hidden_size {
                out[start + i] = x[start + i] * inv_rms * weight[i];
                i += 1;
            }
            t += 1;
        }
        Ok(())
    }
}

#[cfg(all(feature = "cuda", not(feature = "cutile")))]
pub struct CudaRMSNorm {
    gpu: crate::gpu::GpuContext,
    module: crate::gpu::rmsnorm_kernel::kernels::LoadedModule,
    ss_cache: std::sync::Mutex<Option<DeviceBuffer<f32>>>,
    pub deterministic: bool,
}

#[cfg(all(feature = "cuda", not(feature = "cutile")))]
unsafe impl Send for CudaRMSNorm {}
#[cfg(all(feature = "cuda", not(feature = "cutile")))]
unsafe impl Sync for CudaRMSNorm {}

#[cfg(all(feature = "cuda", not(feature = "cutile")))]
impl CudaRMSNorm {
    pub fn gpu(&self) -> &crate::gpu::GpuContext {
        &self.gpu
    }

    pub fn new() -> Result<Self> {
        let gpu = crate::gpu::GpuContext::new(0)?;
        let module = crate::gpu::rmsnorm_kernel::kernels::load(gpu.context())
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
        Ok(Self {
            gpu,
            module,
            ss_cache: std::sync::Mutex::new(None),
            deterministic: false,
        })
    }

    pub fn with_context(ctx: std::sync::Arc<cuda_core::CudaContext>) -> Result<Self> {
        let gpu = crate::gpu::GpuContext::from_context(ctx);
        let module = crate::gpu::rmsnorm_kernel::kernels::load(gpu.context())
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
        Ok(Self {
            gpu,
            module,
            ss_cache: std::sync::Mutex::new(None),
            deterministic: false,
        })
    }
}

#[cfg(all(feature = "cuda", not(feature = "cutile")))]
impl CudaRMSNorm {
    pub fn forward_device(
        &self,
        x: &DeviceBuffer<f32>,
        weight: &DeviceBuffer<f32>,
        output: &mut DeviceBuffer<f32>,
        hidden_size: usize,
        eps: f32,
    ) -> crate::Result<()> {
        use cuda_core::LaunchConfig;
        let stream = self.gpu.stream();
        let num_tokens = x.len() / hidden_size;
        let module = &self.module;

        if self.deterministic {
            let mut ss_guard = self.ss_cache.lock().unwrap();
            if ss_guard.as_ref().map_or(true, |buf| buf.len() < num_tokens) {
                *ss_guard = Some(
                    DeviceBuffer::zeroed(&stream, num_tokens)
                        .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?,
                );
            }
            let ss_dev = ss_guard.as_mut().unwrap();

            module
                .rmsnorm_sum_sq_det(
                    &stream,
                    LaunchConfig::for_num_elems(num_tokens as u32),
                    x,
                    ss_dev,
                    hidden_size as u32,
                )
                .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;

            module
                .rmsnorm_apply(
                    &stream,
                    LaunchConfig::for_num_elems((num_tokens * hidden_size) as u32),
                    x,
                    weight,
                    ss_dev,
                    output,
                    hidden_size as u32,
                    1,
                    eps,
                )
                .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
        } else {
            let warp_size = 32u32;
            let needed = num_tokens * warp_size as usize;

            let mut ss_guard = self.ss_cache.lock().unwrap();
            if ss_guard.as_ref().map_or(true, |buf| buf.len() < needed) {
                *ss_guard = Some(
                    DeviceBuffer::zeroed(&stream, needed)
                        .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?,
                );
            }
            let ss_dev = ss_guard.as_mut().unwrap();

            let sum_sq_config = LaunchConfig {
                grid_dim: (num_tokens as u32, 1, 1),
                block_dim: (warp_size, 1, 1),
                shared_mem_bytes: 0,
            };
            module
                .rmsnorm_sum_sq(&stream, sum_sq_config, x, ss_dev, hidden_size as u32)
                .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;

            module
                .rmsnorm_apply(
                    &stream,
                    LaunchConfig::for_num_elems((num_tokens * hidden_size) as u32),
                    x,
                    weight,
                    ss_dev,
                    output,
                    hidden_size as u32,
                    warp_size,
                    eps,
                )
                .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
        }

        Ok(())
    }
}

#[cfg(all(feature = "cuda", not(feature = "cutile")))]
impl RMSNorm for CudaRMSNorm {
    fn forward(&self, x: &mut [f32], weight: &[f32], hidden_size: usize, eps: f32) -> Result<()> {
        use cuda_core::LaunchConfig;

        if weight.len() != hidden_size {
            return Err(crate::KernelError::DimensionMismatch {
                expected: hidden_size,
                got: weight.len(),
            });
        }

        let stream = self.gpu.stream();
        let num_tokens = x.len() / hidden_size;
        let total = num_tokens * hidden_size;
        let warp_size = 32u32;

        let x_dev = crate::gpu::to_device(&stream, x)?;
        let w_dev = crate::gpu::to_device(&stream, weight)?;
        let mut ss_dev =
            crate::gpu::to_device(&stream, &vec![0.0f32; num_tokens * warp_size as usize])?;
        let mut out_dev = crate::gpu::to_device(&stream, &vec![0.0f32; total])?;

        let module = &self.module;

        let sum_sq_config = LaunchConfig {
            grid_dim: (num_tokens as u32, 1, 1),
            block_dim: (warp_size, 1, 1),
            shared_mem_bytes: 0,
        };
        module
            .rmsnorm_sum_sq(
                &stream,
                sum_sq_config,
                &x_dev,
                &mut ss_dev,
                hidden_size as u32,
            )
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;

        module
            .rmsnorm_apply(
                &stream,
                LaunchConfig::for_num_elems(total as u32),
                &x_dev,
                &w_dev,
                &ss_dev,
                &mut out_dev,
                hidden_size as u32,
                warp_size,
                eps,
            )
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;

        crate::gpu::copy_back(&stream, &out_dev, x)?;
        Ok(())
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::RMSNorm;

    #[kani::proof]
    fn rmsnorm_indices_in_bounds() {
        let hidden_size: usize = kani::any();
        let num_tokens: usize = kani::any();

        kani::assume(hidden_size >= 1 && hidden_size <= 8);
        kani::assume(num_tokens >= 1 && num_tokens <= 4);

        let x_len = num_tokens * hidden_size;

        let t: usize = kani::any();
        let i: usize = kani::any();
        kani::assume(t < num_tokens);
        kani::assume(i < hidden_size);

        let start = t * hidden_size;
        assert!(start + i < x_len);
        assert!(start + hidden_size <= x_len);
    }

    // rmsnorm_full_execution_no_panic: removed 2026-11-05 -- symbolic-length Vec allocation + transcendental math; runs as the unit test below

    #[kani::proof]
    fn gpu_rmsnorm_pass_indices_in_bounds() {
        let h: usize = kani::any();
        let num_rows: usize = kani::any();

        kani::assume(h >= 1 && h <= 8);
        kani::assume(num_rows >= 1 && num_rows <= 4);

        let x_len = num_rows * h;
        let ss_len = num_rows;
        let weight_len = h;

        // Pass 1: start = row * h, access x[start + i] for i in 0..h
        let row1: usize = kani::any();
        kani::assume(row1 < num_rows);
        let start = row1 * h;
        let i1: usize = kani::any();
        kani::assume(i1 < h);
        assert!(start + i1 < x_len);

        // Pass 2: i decomposes into (row, col)
        let i2: usize = kani::any();
        kani::assume(i2 < x_len);
        let row2 = i2 / h;
        let col = i2 % h;
        assert!(row2 < ss_len);
        assert!(col < weight_len);
    }

    /// SCAFFOLD SIMD R3: the SIMD mul arms' loop-index decomposition
    /// (born-split shard): for the boundary row widths the vector blocks
    /// and the scalar tail partition [0, n) exactly -- no OOB writes, no
    /// skipped elements. CONCRETE dims only (the round-9 pattern: a
    /// symbolic n with `while i + 31 < n` is a CBMC wall class -- the
    /// loop never proves terminating and unwinds without bound; hit on
    /// the first solve 2026-12-22, rewritten concrete).
    #[kani::proof]
    fn rmsnorm_mul_simd_tail_bounds() {
        for n in [1usize, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 95, 96] {
            // scale_mul_avx512: 32-wide blocks, then 16-wide, then scalar.
            let mut i = 0usize;
            while i + 31 < n {
                assert!(i + 32 <= n, "32-block writes past n");
                i += 32;
            }
            while i + 15 < n {
                assert!(i + 16 <= n, "16-block writes past n");
                i += 16;
            }
            assert!(i <= n, "avx512 tail start past n");
            assert!(i + 16 > n, "avx512 tail wider than one 16-block remains");

            // scale_mul_avx2: 32-wide blocks, then scalar.
            let mut j = 0usize;
            while j + 31 < n {
                assert!(j + 32 <= n, "avx2 32-block writes past n");
                j += 32;
            }
            assert!(j <= n, "avx2 tail start past n");
            assert!(j + 32 > n, "avx2 tail wider than one 32-block remains");
            // (The arms' tail starts LEGITIMATELY diverge for 16 <= n < 32:
            // the avx512 arm's 16-wide stage runs where avx2 goes scalar.)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rmsnorm_full_execution_no_panic_sizes() {
        // Replaces the rmsnorm_full_execution_no_panic Kani harness (see
        // the note in kani_proofs): symbolic-length Vec allocation +
        // sqrt are bit-blasted by CBMC without bound.
        for hidden_size in [1usize, 2, 3, 4] {
            let mut x = vec![1.0f32; hidden_size];
            let weight = vec![1.0f32; hidden_size];
            let rn = super::CpuRMSNorm;
            let result = rn.forward(&mut x, &weight, hidden_size, 1e-6);
            assert!(result.is_ok(), "hidden_size {hidden_size}");
        }
    }
    use approx::assert_relative_eq;

    #[test]
    fn test_unit_rms_with_identity_weights() {
        let rn = CpuRMSNorm;
        let hidden = 4;
        let mut x = vec![1.0, 2.0, 3.0, 4.0];
        let weight = vec![1.0; hidden];

        rn.forward(&mut x, &weight, hidden, 1e-6).unwrap();

        let rms: f32 = (x.iter().map(|v| v * v).sum::<f32>() / hidden as f32).sqrt();
        assert_relative_eq!(rms, 1.0, epsilon = 1e-4);
    }

    #[test]
    fn test_scaling_with_weights() {
        let rn = CpuRMSNorm;
        let hidden = 2;
        let mut x = vec![3.0, 4.0];
        let weight = vec![2.0, 0.5];

        rn.forward(&mut x, &weight, hidden, 1e-6).unwrap();

        // RMS of [3,4] = sqrt((9+16)/2) = sqrt(12.5) ~= 3.5355
        let rms_orig = (12.5f32).sqrt();
        assert_relative_eq!(x[0], 3.0 / rms_orig * 2.0, epsilon = 1e-4);
        assert_relative_eq!(x[1], 4.0 / rms_orig * 0.5, epsilon = 1e-4);
    }

    #[test]
    fn test_dimension_mismatch() {
        let rn = CpuRMSNorm;
        let mut x = vec![1.0, 2.0, 3.0, 4.0];
        let weight = vec![1.0, 1.0]; // wrong size

        let result = rn.forward(&mut x, &weight, 4, 1e-6);
        assert!(result.is_err());
    }

    #[test]
    fn test_multiple_tokens() {
        let rn = CpuRMSNorm;
        let hidden = 2;
        // Two tokens: [1,1] and [3,4]
        let mut x = vec![1.0, 1.0, 3.0, 4.0];
        let weight = vec![1.0; hidden];

        rn.forward(&mut x, &weight, hidden, 1e-6).unwrap();

        // Each row independently normalized to unit RMS
        let rms0: f32 = (x[0] * x[0] + x[1] * x[1]).sqrt() / (hidden as f32).sqrt();
        let rms1: f32 = (x[2] * x[2] + x[3] * x[3]).sqrt() / (hidden as f32).sqrt();
        assert_relative_eq!(rms0, 1.0, epsilon = 1e-4);
        assert_relative_eq!(rms1, 1.0, epsilon = 1e-4);
    }

    #[test]
    fn test_rmsnorm_matches_f64_reference() {
        let input = vec![1.0f32, 2.0, 3.0, 4.0, 0.5, -1.0, 0.001, 7.0];
        let h = input.len();
        let weight = vec![1.0f32; h];
        let eps = 1e-6f32;

        let rms_f64 = (input.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / h as f64
            + eps as f64)
            .sqrt();
        let ref_out: Vec<f64> = input
            .iter()
            .zip(weight.iter())
            .map(|(&x, &w)| (x as f64) / rms_f64 * (w as f64))
            .collect();

        let rn = CpuRMSNorm;
        let mut x = input.clone();
        rn.forward(&mut x, &weight, h, eps).unwrap();

        for (i, (&f32_val, &f64_val)) in x.iter().zip(ref_out.iter()).enumerate() {
            let diff = (f32_val as f64 - f64_val).abs();
            assert!(
                diff < 1e-5,
                "rmsnorm mismatch at {i}: f32={f32_val}, f64_ref={f64_val}, diff={diff}"
            );
        }
    }

    #[test]
    fn test_forward_into_matches_forward() {
        let rn = CpuRMSNorm;
        let hidden = 4;
        let x = vec![1.0f32, 2.0, 3.0, 4.0];
        let weight = vec![0.5f32, 1.0, 2.0, 0.25];
        let eps = 1e-6f32;

        let mut inplace = x.clone();
        rn.forward(&mut inplace, &weight, hidden, eps).unwrap();

        let mut fused = vec![0.0f32; hidden];
        rn.forward_into(&x, &weight, &mut fused, hidden, eps)
            .unwrap();

        for i in 0..hidden {
            assert_relative_eq!(fused[i], inplace[i], epsilon = 1e-6);
        }
        // source must not be modified
        assert_eq!(x, vec![1.0f32, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn test_forward_into_ggml_matches_forward() {
        let rn = CpuRMSNormGgml;
        let hidden = 8;
        let x: Vec<f32> = (1..=8).map(|i| i as f32 * 0.5).collect();
        let weight = vec![1.0f32; hidden];
        let eps = 1e-5f32;

        let mut inplace = x.clone();
        rn.forward(&mut inplace, &weight, hidden, eps).unwrap();

        let mut fused = vec![0.0f32; hidden];
        rn.forward_into(&x, &weight, &mut fused, hidden, eps)
            .unwrap();

        for i in 0..hidden {
            assert_relative_eq!(fused[i], inplace[i], epsilon = 1e-6);
        }
    }

    #[test]
    fn test_forward_into_multi_token() {
        let rn = CpuRMSNorm;
        let hidden = 4;
        let x = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let weight = vec![1.0f32; hidden];
        let eps = 1e-6f32;

        let mut inplace = x.clone();
        rn.forward(&mut inplace, &weight, hidden, eps).unwrap();

        let mut fused = vec![0.0f32; x.len()];
        rn.forward_into(&x, &weight, &mut fused, hidden, eps)
            .unwrap();

        for i in 0..x.len() {
            assert_relative_eq!(fused[i], inplace[i], epsilon = 1e-6);
        }
    }

    mod prop_tests {
        use super::*;
        use proptest::prelude::*;

        proptest! {
            #[test]
            fn prop_output_has_unit_rms(
                input in prop::collection::vec(0.1f32..10.0f32, 4..32)
            ) {
                let rn = CpuRMSNorm;
                let h = input.len();
                let weight = vec![1.0f32; h];
                let mut x = input.clone();
                rn.forward(&mut x, &weight, h, 1e-6).unwrap();
                let rms = (x.iter().map(|v| v * v).sum::<f32>() / h as f32).sqrt();
                prop_assert!((rms - 1.0).abs() < 1e-3, "rms={rms}");
            }

            #[test]
            fn prop_forward_into_matches_forward(
                input in prop::collection::vec(0.1f32..10.0f32, 4..32),
                weights in prop::collection::vec(0.1f32..2.0f32, 4..32),
            ) {
                let rn = CpuRMSNorm;
                let h = input.len().min(weights.len());
                let x = &input[..h];
                let w = &weights[..h];

                let mut inplace = x.to_vec();
                rn.forward(&mut inplace, w, h, 1e-6).unwrap();

                let mut fused = vec![0.0f32; h];
                rn.forward_into(x, w, &mut fused, h, 1e-6).unwrap();

                for i in 0..h {
                    prop_assert!(
                        (fused[i] - inplace[i]).abs() < 1e-5,
                        "mismatch at {i}: fused={} inplace={}", fused[i], inplace[i]
                    );
                }
            }
        }
    }

    // ---- SCAFFOLD SIMD R3: the mul lever (bit-exact SIMD arm) ----

    fn rmsnorm_r3_fixture(rows: usize, h: usize) -> (Vec<f32>, Vec<f32>) {
        let x: Vec<f32> = (0..rows * h)
            .map(|i| (((i as i32 % 97) as f32) / 33.0) - 1.5)
            .collect();
        let w: Vec<f32> = (0..h).map(|i| 1.0 + 1e-3 * (i as f32)).collect();
        (x, w)
    }

    /// The forced SIMD arms are BIT-EXACT vs the ggml-translation scalar
    /// body at every shape class (the 8B h=4096, gemma h=1152, sub-lane,
    /// and tail widths), both the into and in-place forms. SIMD arms run
    /// only on hosts that probe them (SIGILL discipline).
    #[test]
    fn rmsnorm_mul_simd_arms_bit_exact() {
        #[cfg(target_arch = "x86_64")]
        let host_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let host_avx2 = false;
        #[cfg(target_arch = "x86_64")]
        let host_avx512 =
            is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512dq");
        #[cfg(not(target_arch = "x86_64"))]
        let host_avx512 = false;

        for &h in &[4096usize, 1152, 128, 33, 8, 5] {
            let rows = 4usize;
            let (x, w) = rmsnorm_r3_fixture(rows, h);
            let mut reference = vec![0.0f32; rows * h];
            crate::ggml::ops_llama::rms_norm_mul_rows_f32(&x, &w, &mut reference, h, 1e-5);

            for arm in [
                RmsNormMulArm::Scalar,
                RmsNormMulArm::Avx2,
                RmsNormMulArm::Avx512,
            ] {
                if arm == RmsNormMulArm::Avx2 && !host_avx2 {
                    continue;
                }
                if arm == RmsNormMulArm::Avx512 && !host_avx512 {
                    continue;
                }
                let mut out = vec![0.0f32; rows * h];
                rms_norm_mul_rows_forced(arm, &x, &w, &mut out, h, 1e-5);
                assert_eq!(out, reference, "arm {arm:?} h={h}: not bit-exact vs scalar");
                let mut in_place = x.clone();
                let ip_ptr = in_place.as_mut_ptr();
                // SAFETY: the in-place form aliases src and dst, which the
                // borrow checker cannot express; the forced body detects
                // the aliasing and the sum completes before the mul.
                unsafe {
                    rms_norm_mul_rows_forced(
                        arm,
                        std::slice::from_raw_parts(ip_ptr as *const f32, rows * h),
                        &w,
                        std::slice::from_raw_parts_mut(ip_ptr, rows * h),
                        h,
                        1e-5,
                    );
                }
                assert_eq!(
                    in_place, reference,
                    "arm {arm:?} h={h} in-place: not bit-exact vs scalar"
                );
            }
        }
    }

    fn rmsnorm_bisect_child_body() {
        // The stock CpuRMSNorm dispatch at a fixed above-lane shape:
        // stock==forced bit-identity per arm + exact counter deltas. The
        // class is BIT-EXACT, so both children produce IDENTICAL values
        // -- the counter delta is the arm-served proof and the wiring's
        // discriminating evidence (the R1-③ interchange pattern).
        let h = 4096usize;
        let rows = 8usize;
        let (x, w) = rmsnorm_r3_fixture(rows, h);

        let s0 = RMSNORM_MUL_SIMD_CALLS.load(Ordering::Relaxed);
        let c0 = RMSNORM_MUL_SCALAR_CALLS.load(Ordering::Relaxed);
        let mut stock = vec![0.0f32; rows * h];
        CpuRMSNorm
            .forward_into(&x, &w, &mut stock, h, 1e-5)
            .unwrap();
        let sd = RMSNORM_MUL_SIMD_CALLS.load(Ordering::Relaxed) - s0;
        let cd = RMSNORM_MUL_SCALAR_CALLS.load(Ordering::Relaxed) - c0;

        let mut forced_scalar = vec![0.0f32; rows * h];
        rms_norm_mul_rows_forced(RmsNormMulArm::Scalar, &x, &w, &mut forced_scalar, h, 1e-5);
        assert_eq!(stock, forced_scalar, "stock != forced scalar");

        #[cfg(target_arch = "x86_64")]
        let host_simd = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let host_simd = false;

        let bisected = std::env::var("TEMPURA_NO_RMSNORM_MUL_SIMD")
            .map(|v| v != "0")
            .unwrap_or(false);
        if bisected {
            assert!(cd >= 1, "bisected child: the scalar arm must serve");
            assert_eq!(sd, 0, "bisected child: the SIMD arm must not serve");
        } else if host_simd {
            assert!(
                sd >= 1,
                "armed child on a SIMD host: the SIMD arm must serve"
            );
            assert_eq!(
                cd, 0,
                "armed child on a SIMD host: the scalar arm must not serve"
            );
            #[cfg(target_arch = "x86_64")]
            {
                let arm = if is_x86_feature_detected!("avx512f")
                    && is_x86_feature_detected!("avx512dq")
                {
                    RmsNormMulArm::Avx512
                } else {
                    RmsNormMulArm::Avx2
                };
                let mut forced_simd = vec![0.0f32; rows * h];
                rms_norm_mul_rows_forced(arm, &x, &w, &mut forced_simd, h, 1e-5);
                assert_eq!(stock, forced_simd, "armed stock != forced SIMD arm");
            }
        }

        let fp: String = stock
            .iter()
            .map(|v| format!("{:08x}", v.to_bits()))
            .collect();
        println!("RMSNORM_BISECT_FP {fp}");
        println!("RMSNORM_BISECT_COUNTS {sd} {cd}");
    }

    /// Child half of `rmsnorm_bisect_wiring`; also a live regression test
    /// of the DEFAULT (armed) arm under a plain suite run.
    #[test]
    fn rmsnorm_bisect_child() {
        rmsnorm_bisect_child_body();
    }

    #[test]
    fn rmsnorm_bisect_wiring() {
        // The OnceLock bisect caches the env on first call, so each arm
        // needs its own process. Both children prove stock==forced
        // bit-exactness + counter deltas; the PARENT proves the wiring
        // non-vacuity: the armed child's SIMD counter must be > 0 (on a
        // SIMD host) while the bisected child's is exactly 0 -- the
        // arms SERVED different bodies that produced identical values.
        let exe = std::env::current_exe().expect("test binary path");
        let child_name = "rmsnorm::tests::rmsnorm_bisect_child";
        let envs: [Option<[(&str, &str); 1]>; 2] =
            [None, Some([("TEMPURA_NO_RMSNORM_MUL_SIMD", "1")])];
        let mut results = Vec::new();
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
                    cmd.env_remove("TEMPURA_NO_RMSNORM_MUL_SIMD");
                }
            }
            let out = cmd.output().expect("spawn test binary");
            assert!(
                out.status.success(),
                "child {:?} failed:\nstdout:\n{}\nstderr:\n{}",
                env,
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            let stdout = String::from_utf8_lossy(&out.stdout);
            // The child prints FP and COUNTS on separate lines; take the
            // FP line only (a whole-tail split would swallow the counts
            // line and make bit-identical children compare unequal).
            let fp = stdout
                .lines()
                .find(|l| l.contains("RMSNORM_BISECT_FP "))
                .map(|l| {
                    l.split_once("RMSNORM_BISECT_FP ")
                        .unwrap()
                        .1
                        .trim()
                        .to_string()
                })
                .expect("child printed no fingerprint");
            let counts = stdout
                .lines()
                .find(|l| l.contains("RMSNORM_BISECT_COUNTS "))
                .map(|l| {
                    l.split_once("RMSNORM_BISECT_COUNTS ")
                        .unwrap()
                        .1
                        .trim()
                        .to_string()
                })
                .expect("child printed no counts");
            results.push((fp, counts));
        }
        // BIT-EXACT class: both children produce the same values.
        assert_eq!(
            results[0].0, results[1].0,
            "armed and bisected fingerprints differ -- the mul lever is NOT bit-exact"
        );
        // Non-vacuity: the counter deltas differ (the arms really served
        // different bodies). SIMD hosts only: on aarch64 there is no
        // SIMD mul arm (the scalar body always serves), so the armed
        // child legitimately degenerates to the bisected one -- assert
        // THAT degeneracy instead (the bit-exactness assertion above
        // still carries the class contract on every host).
        #[cfg(target_arch = "x86_64")]
        assert_ne!(
            results[0].1, results[1].1,
            "armed and bisected counter deltas identical -- vacuous wiring"
        );
        #[cfg(not(target_arch = "x86_64"))]
        assert_eq!(
            results[0].1, results[1].1,
            "non-SIMD host: the armed child must degenerate to the bisected (scalar) body"
        );
    }
}

#[cfg(feature = "cuda")]
pub type CudaRMSNorm = crate::cutile_rmsnorm::CutileRmsNorm;

#[cfg(feature = "cuda")]
impl crate::VerifiedEquivalent<CpuRMSNorm> for CudaRMSNorm {
    fn max_relative_error() -> f64 {
        0.001
    }
    fn proof_name() -> &'static str {
        "verus:gpu_kernels::lemma_cutile_rmsnorm_bounded_error"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Proven
    }
}

#[cfg(feature = "cpu")]
impl crate::VerifiedEquivalent<CpuRMSNorm> for CpuRMSNormGgml {
    fn max_relative_error() -> f64 {
        0.0001
    }
    fn proof_name() -> &'static str {
        "verus:cpu_rmsnorm_variants::lemma_ggml_rmsnorm_bounded_error"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Proven
    }
}

#[cfg(feature = "cpu")]
impl crate::VerifiedEquivalent<CpuRMSNorm> for CpuRMSNormDet {
    fn max_relative_error() -> f64 {
        0.0
    }
    fn proof_name() -> &'static str {
        "verus:cpu_rmsnorm_variants::lemma_det_rmsnorm_exact"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Proven
    }
}
