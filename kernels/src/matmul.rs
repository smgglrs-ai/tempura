pub use crate::MatMul;
use crate::Result;

#[cfg(all(feature = "cuda", not(feature = "cutile")))]
use cuda_core::DeviceBuffer;

#[cfg(feature = "cpu")]
pub struct CpuMatMul;

#[cfg(feature = "cpu")]
impl MatMul for CpuMatMul {
    fn verification_tier(&self) -> crate::VerificationTier {
        crate::VerificationTier::Proven
    }

    fn forward(
        &self,
        a: &[f32],
        b: &[f32],
        output: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if a.len() != m * k {
            return Err(crate::KernelError::DimensionMismatch {
                expected: m * k,
                got: a.len(),
            });
        }
        if b.len() != k * n {
            return Err(crate::KernelError::DimensionMismatch {
                expected: k * n,
                got: b.len(),
            });
        }
        if output.len() != m * n {
            return Err(crate::KernelError::DimensionMismatch {
                expected: m * n,
                got: output.len(),
            });
        }

        // Safety: dimension checks above guarantee all pointer arithmetic
        // stays within allocated slices. Kani proof `matmul_indices_in_bounds`
        // verifies the indexing arithmetic.
        // Safety: dimension checks above guarantee all pointer arithmetic
        // stays within allocated slices.
        unsafe {
            gemm::gemm(
                m,
                n,
                k,
                output.as_mut_ptr(),
                1,          // dst_cs (column stride = 1 for row-major)
                n as isize, // dst_rs (row stride = n for row-major)
                false,      // read_dst: overwrite, don't accumulate
                a.as_ptr(),
                1,          // lhs_cs
                k as isize, // lhs_rs
                b.as_ptr(),
                1,          // rhs_cs
                n as isize, // rhs_rs
                0.0f32,     // alpha: not reading dst
                1.0f32,     // beta: dst = 1.0 * lhs x rhs
                false,      // conj_dst
                false,      // conj_lhs
                false,      // conj_rhs
                gemm::Parallelism::Rayon(0),
            );
        }

        Ok(())
    }

    fn forward_b_transposed(
        &self,
        a: &[f32],
        b: &[f32],
        output: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if a.len() != m * k {
            return Err(crate::KernelError::DimensionMismatch {
                expected: m * k,
                got: a.len(),
            });
        }
        if b.len() != n * k {
            return Err(crate::KernelError::DimensionMismatch {
                expected: n * k,
                got: b.len(),
            });
        }
        if output.len() != m * n {
            return Err(crate::KernelError::DimensionMismatch {
                expected: m * n,
                got: output.len(),
            });
        }

        // b is [n, k] row-major -- swap rhs strides to read it as [k, n]
        unsafe {
            gemm::gemm(
                m,
                n,
                k,
                output.as_mut_ptr(),
                1,          // dst_cs
                n as isize, // dst_rs
                false,
                a.as_ptr(),
                1,          // lhs_cs
                k as isize, // lhs_rs
                b.as_ptr(),
                k as isize, // rhs_cs: stride between columns = k (transposed)
                1,          // rhs_rs: stride between rows = 1 (transposed)
                0.0f32,
                1.0f32,
                false,
                false,
                false,
                gemm::Parallelism::Rayon(0),
            );
        }

        Ok(())
    }
}

// -- VerifiedEquivalent markers (#34 A3, the registry-repair round) ----------
//
// The matmul family's CPU-side pair: `forward_b_transposed` (the
// [n, k]-strided layout arm -- it exists so weights stored transposed are
// consumed without materializing a transpose) vs `forward` (the canonical
// row-major [k, n] contract). Both arms dispatch into the `gemm` crate's
// f32 microkernel set with different packing orders, so the pair is a
// REASSOCIATION class (same products, different accumulation trees):
// measured as a cancellation-aware regression band by the kernel-verify
// `matmul_bt_vs_rowmajor` arm -- NOT a worst-case tolerance.
//
// (The family's cross-device pair -- CudaMatMul vs CpuMatMul -- already
// carries its impl below; its registry row belongs to the A1 GPU-row
// round, which owns every Cuda* row.)

/// Tier-B marker for `CpuMatMul::forward_b_transposed` (the transposed-B
/// layout arm; live in the engine's transposed-weight decode path).
#[cfg(feature = "cpu")]
pub struct CpuMatMulBt;

#[cfg(feature = "cpu")]
impl crate::VerifiedEquivalent<CpuMatMul> for CpuMatMulBt {
    /// Measured REGRESSION band on representative data (the kernel-verify
    /// arm grades cancellation-aware, per element
    /// |got - ref| <= tol * sum_k |a*b| + 1e-6), NOT a worst-case
    /// tolerance: the gemm crate's packing orders differ between the two
    /// stride configs, making the difference unbounded under adversarial
    /// cancellation while staying ~1e-7 on representative fixtures.
    fn max_relative_error() -> f64 {
        1e-4
    }
    fn proof_name() -> &'static str {
        "dual:kernel-verify matmul_bt_vs_rowmajor"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }
}

#[cfg(feature = "cutile")]
pub use crate::cutile_matmul::CutileMatMul;

#[cfg(all(feature = "cuda", not(feature = "cutile")))]
pub struct CudaMatMul {
    gpu: crate::gpu::GpuContext,
    module: crate::gpu::matmul_kernel::kernels::LoadedModule,
    mma_module: Option<crate::gpu::matmul_mma_kernel::kernels::LoadedModule>,
}

#[cfg(all(feature = "cuda", not(feature = "cutile")))]
unsafe impl Send for CudaMatMul {}
#[cfg(all(feature = "cuda", not(feature = "cutile")))]
unsafe impl Sync for CudaMatMul {}

#[cfg(all(feature = "cuda", not(feature = "cutile")))]
impl CudaMatMul {
    pub fn new() -> Result<Self> {
        let gpu = crate::gpu::GpuContext::new(0)?;
        let module = crate::gpu::matmul_kernel::kernels::load(gpu.context())
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
        let mma_module = crate::gpu::matmul_mma_kernel::kernels::load(gpu.context()).ok();
        Ok(Self {
            gpu,
            module,
            mma_module,
        })
    }

    pub fn with_context(ctx: std::sync::Arc<cuda_core::CudaContext>) -> Result<Self> {
        let gpu = crate::gpu::GpuContext::from_context(ctx);
        let module = crate::gpu::matmul_kernel::kernels::load(gpu.context())
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
        let mma_module = crate::gpu::matmul_mma_kernel::kernels::load(gpu.context()).ok();
        Ok(Self {
            gpu,
            module,
            mma_module,
        })
    }

    pub fn gpu(&self) -> &crate::gpu::GpuContext {
        &self.gpu
    }
}

#[cfg(all(feature = "cuda", not(feature = "cutile")))]
impl CudaMatMul {
    fn launch_gemm(
        &self,
        a: &[f32],
        b: &[f32],
        output: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        transposed_b: bool,
    ) -> Result<()> {
        use cuda_core::LaunchConfig;

        let stream = self.gpu.stream();
        let a_dev = crate::gpu::to_device(&stream, a)?;
        let b_dev = crate::gpu::to_device(&stream, b)?;
        let mut c_dev = crate::gpu::to_device(&stream, &vec![0.0f32; m * n])?;

        let module = &self.module;

        let block = 16u32;
        let grid_x = (n as u32).div_ceil(block);
        let grid_y = (m as u32).div_ceil(block);
        let config = LaunchConfig {
            grid_dim: (grid_x, grid_y, 1),
            block_dim: (block, block, 1),
            shared_mem_bytes: 0,
        };

        if transposed_b {
            module
                .sgemm_tiled_bt(
                    &stream, config, m as u32, n as u32, k as u32, &a_dev, &b_dev, &mut c_dev,
                )
                .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
        } else {
            module
                .sgemm_tiled(
                    &stream, config, m as u32, n as u32, k as u32, &a_dev, &b_dev, &mut c_dev,
                )
                .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
        }

        crate::gpu::copy_back(&stream, &c_dev, output)?;
        Ok(())
    }
}

#[cfg(all(feature = "cuda", not(feature = "cutile")))]
impl CudaMatMul {
    pub fn forward_device(
        &self,
        a: &DeviceBuffer<f32>,
        b: &DeviceBuffer<f32>,
        output: &mut DeviceBuffer<f32>,
        m: usize,
        n: usize,
        k: usize,
    ) -> crate::Result<()> {
        use cuda_core::LaunchConfig;
        let stream = self.gpu.stream();
        let module = &self.module;
        let block = 16u32;
        let grid_x = (n as u32).div_ceil(block);
        let grid_y = (m as u32).div_ceil(block);
        let config = LaunchConfig {
            grid_dim: (grid_x, grid_y, 1),
            block_dim: (block, block, 1),
            shared_mem_bytes: 0,
        };
        module
            .sgemm_tiled(&stream, config, m as u32, n as u32, k as u32, a, b, output)
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
        Ok(())
    }

    pub fn forward_bt_device(
        &self,
        a: &DeviceBuffer<f32>,
        b: &DeviceBuffer<f32>,
        output: &mut DeviceBuffer<f32>,
        m: usize,
        n: usize,
        k: usize,
    ) -> crate::Result<()> {
        use cuda_core::LaunchConfig;
        let stream = self.gpu.stream();

        if let Some(ref mma) = self.mma_module {
            let block = 32u32;
            let grid_x = (n as u32).div_ceil(block);
            let grid_y = (m as u32).div_ceil(block);
            let config = LaunchConfig {
                grid_dim: (grid_x, grid_y, 1),
                block_dim: (block, 1, 1),
                shared_mem_bytes: 0,
            };
            return mma
                .sgemm_mma_32x32(&stream, config, m as u32, n as u32, k as u32, a, b, output)
                .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()));
        }

        let module = &self.module;
        let block = 16u32;
        let grid_x = (n as u32).div_ceil(block);
        let grid_y = (m as u32).div_ceil(block);
        let config = LaunchConfig {
            grid_dim: (grid_x, grid_y, 1),
            block_dim: (block, block, 1),
            shared_mem_bytes: 0,
        };
        module
            .sgemm_tiled_bt(&stream, config, m as u32, n as u32, k as u32, a, b, output)
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
        Ok(())
    }
}

#[cfg(all(feature = "cuda", not(feature = "cutile")))]
impl MatMul for CudaMatMul {
    fn forward(
        &self,
        a: &[f32],
        b: &[f32],
        output: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if a.len() != m * k {
            return Err(crate::KernelError::DimensionMismatch {
                expected: m * k,
                got: a.len(),
            });
        }
        if b.len() != k * n {
            return Err(crate::KernelError::DimensionMismatch {
                expected: k * n,
                got: b.len(),
            });
        }
        if output.len() != m * n {
            return Err(crate::KernelError::DimensionMismatch {
                expected: m * n,
                got: output.len(),
            });
        }
        self.launch_gemm(a, b, output, m, n, k, false)
    }

    fn forward_b_transposed(
        &self,
        a: &[f32],
        b: &[f32],
        output: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if a.len() != m * k {
            return Err(crate::KernelError::DimensionMismatch {
                expected: m * k,
                got: a.len(),
            });
        }
        if b.len() != n * k {
            return Err(crate::KernelError::DimensionMismatch {
                expected: n * k,
                got: b.len(),
            });
        }
        if output.len() != m * n {
            return Err(crate::KernelError::DimensionMismatch {
                expected: m * n,
                got: output.len(),
            });
        }
        self.launch_gemm(a, b, output, m, n, k, true)
    }
}

#[cfg(kani)]
mod kani_proofs {
    #[kani::proof]
    fn matmul_indices_in_bounds() {
        let m: usize = kani::any();
        let n: usize = kani::any();
        let k: usize = kani::any();

        kani::assume(m >= 1 && m <= 4);
        kani::assume(n >= 1 && n <= 4);
        kani::assume(k >= 1 && k <= 4);

        let a_len = m * k;
        let b_len = k * n;
        let o_len = m * n;

        let i: usize = kani::any();
        let j: usize = kani::any();
        let p: usize = kani::any();
        kani::assume(i < m);
        kani::assume(j < n);
        kani::assume(p < k);

        assert!(i * k + p < a_len);
        assert!(p * n + j < b_len);
        assert!(i * n + j < o_len);
    }

    #[kani::proof]
    fn gpu_tiled_gemm_smem_index_in_bounds() {
        let m_size: usize = kani::any();
        let n_size: usize = kani::any();
        let k_size: usize = kani::any();

        kani::assume(m_size >= 1 && m_size <= 32);
        kani::assume(n_size >= 1 && n_size <= 32);
        kani::assume(k_size >= 1 && k_size <= 32);

        const TILE: usize = 16;
        let smem_size = TILE * TILE;

        let block_y: usize = kani::any();
        let block_x: usize = kani::any();
        let ty: usize = kani::any();
        let tx: usize = kani::any();

        kani::assume(block_y < m_size.div_ceil(TILE));
        kani::assume(block_x < n_size.div_ceil(TILE));
        kani::assume(ty < TILE);
        kani::assume(tx < TILE);

        let smem_idx = ty * TILE + tx;
        assert!(smem_idx < smem_size);

        let row = block_y * TILE + ty;
        let col = block_x * TILE + tx;

        if row < m_size && col < n_size {
            assert!(row * n_size + col < m_size * n_size);
        }

        let t: usize = kani::any();
        kani::assume(t < k_size.div_ceil(TILE));
        let a_col = t * TILE + tx;
        if row < m_size && a_col < k_size {
            assert!(row * k_size + a_col < m_size * k_size);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_identity_matrix() {
        let mm = CpuMatMul;
        // 2x2 identity x [1,2; 3,4] = [1,2; 3,4]
        let identity = vec![1.0, 0.0, 0.0, 1.0];
        let b = vec![1.0, 2.0, 3.0, 4.0];
        let mut output = vec![0.0; 4];

        mm.forward(&identity, &b, &mut output, 2, 2, 2).unwrap();
        assert_eq!(output, vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn test_known_2x2() {
        let mm = CpuMatMul;
        // [1,2; 3,4] x [5,6; 7,8] = [19,22; 43,50]
        let a = vec![1.0, 2.0, 3.0, 4.0];
        let b = vec![5.0, 6.0, 7.0, 8.0];
        let mut output = vec![0.0; 4];

        mm.forward(&a, &b, &mut output, 2, 2, 2).unwrap();
        assert_eq!(output, vec![19.0, 22.0, 43.0, 50.0]);
    }

    #[test]
    fn test_known_3x3() {
        let mm = CpuMatMul;
        // [1,0,0; 0,1,0; 0,0,1] x [1,2,3; 4,5,6; 7,8,9]
        let a = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let b = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let mut output = vec![0.0; 9];

        mm.forward(&a, &b, &mut output, 3, 3, 3).unwrap();
        assert_eq!(output, b);
    }

    #[test]
    fn test_non_square() {
        let mm = CpuMatMul;
        // [1,2,3] (1x3) x [4; 5; 6] (3x1) = [32] (1x1)
        let a = vec![1.0, 2.0, 3.0];
        let b = vec![4.0, 5.0, 6.0];
        let mut output = vec![0.0; 1];

        mm.forward(&a, &b, &mut output, 1, 1, 3).unwrap();
        assert_eq!(output, vec![32.0]);
    }

    #[test]
    fn test_dimension_mismatch() {
        let mm = CpuMatMul;
        let a = vec![1.0, 2.0]; // 1x2
        let b = vec![1.0, 2.0, 3.0]; // expects 2x? but len=3 doesn't match any valid k*n
        let mut output = vec![0.0; 2];

        let result = mm.forward(&a, &b, &mut output, 1, 2, 2);
        assert!(result.is_err());
    }
}

#[cfg(feature = "cuda")]
pub type CudaMatMul = crate::cutile_matmul::CutileMatMul;

#[cfg(feature = "cuda")]
impl crate::VerifiedEquivalent<CpuMatMul> for CudaMatMul {
    fn max_relative_error() -> f64 {
        0.0001
    }
    fn proof_name() -> &'static str {
        "verus:gpu_kernels::lemma_cutile_matmul_bounded_error"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Proven
    }
}
