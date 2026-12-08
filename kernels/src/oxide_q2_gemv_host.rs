/// Host-side wrapper for the oxide-compiled Q2_0 GEMV kernel.
///
/// The kernel is compiled with `cargo oxide build` from `tools/oxide-gemv/`.
/// `build.rs` extracts the embedded PTX from the compiled binary and writes
/// it to `$OUT_DIR/oxide_q2_gemv.ptx`. This module embeds that PTX at
/// compile time and loads it into the CUDA driver at runtime.
///
/// ## Kernel design
///
/// ```text
/// Grid:  ceil(N / WARPS_PER_BLOCK) blocks
/// Block: WARPS_PER_BLOCK * 32 = 128 threads
/// ```
///
/// Each 32-thread warp computes ONE output neuron via stride-32 strided
/// accumulation followed by a butterfly warp-reduce (5x `shfl.sync.bfly`).
/// Lane 0 of each warp writes the final sum to `out[n_out]`.
///
/// ## PTX parameter layout (from tools/oxide-gemv PTX inspection)
///
/// ```text
/// param_0: .u64 .ptr  -- out pointer (DisjointSlice data ptr)
/// param_1: .u64       -- out len (u64)
/// param_2: .u64 .ptr  -- x pointer
/// param_3: .u64       -- x len (u64)
/// param_4: .u64 .ptr  -- packed pointer
/// param_5: .u64       -- packed len (u64)
/// param_6: .u32       -- n (u32)
/// param_7: .u32       -- k_blocks (u32)
/// ```
///
/// ## Upstream Q2_0 layout (Bonsai 2, since the 2026-11-28 format switch)
///
/// 5 u32 per block, 64 elements per block: u32[0] = f32 bits of the block
/// scale, u32[1..5] = the 16 raw on-disk qs bytes as 4 little-endian u32
/// words (16 2-bit codes each; element e of the block is bit-pair e%16 of
/// word e/16). value = (code - 1) * scale.

use crate::{KernelError, Result};
use cuda_core::{launch_kernel, Stream};
use cuda_core::sys::{CUfunction, CUmodule};
use cutile::{api, prelude::DeviceOp, tensor::Tensor};
use std::ffi::{c_void, CString};
use std::sync::Arc;

/// The PTX source compiled by `cargo oxide build tools/oxide-gemv`.
///
/// Embedded at compile time by build.rs which extracts the `.oxart` section
/// from `tools/oxide-gemv/target/release/oxide-gemv`.
///
/// When the `oxide-gemv` feature is absent (non-CUDA builds or CI without
/// GPU), `try_load` returns `None` gracefully.
#[cfg(feature = "oxide-gemv")]
static OXIDE_Q2_PTX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oxide_q2_gemv.ptx"));

const KERNEL_ENTRY: &str = "q2_0_gemv_decode";
const KERNEL_ENTRY_ROWS: &str = "q2_0_gemv_rows";
const WARPS_PER_BLOCK: u32 = 4;
const BLOCK_DIM: u32 = WARPS_PER_BLOCK * 32; // 128

/// Launches the oxide-compiled Q2_0 GEMV kernel for M=1 decode.
///
/// Uses raw CUDA driver APIs to load the PTX into the device's primary context
/// (the same context used by the cutile / matmul stream). Avoids the
/// `CudaContext`/`CudaStream` simt-API type mismatch.
///
/// Falls back to `None` when the `oxide-gemv` feature is absent.
pub struct OxideQ2Gemv {
    cu_module:       CUmodule,
    cu_function:     CUfunction,
    /// `q2_0_gemv_rows` (the prefill M-row variant); None when the loaded
    /// PTX predates the entry (stale PTX in the build dir).
    cu_function_rows: Option<CUfunction>,
    /// Largest dynamic-smem request opted in via cuFuncSetAttribute so far
    /// (the attribute is sticky per function; avoid redundant syscalls).
    smem_optin: std::cell::Cell<u32>,
    stream:          Arc<Stream>,
}

// SAFETY: CUDA module/function handles are thread-safe for launching
// (multiple host threads can submit work to different streams on the same device).
unsafe impl Send for OxideQ2Gemv {}
unsafe impl Sync for OxideQ2Gemv {}

impl Drop for OxideQ2Gemv {
    fn drop(&mut self) {
        if !self.cu_module.is_null() {
            // Ignore errors during drop (device may already be gone).
            let _ = unsafe { cuda_core::sys::cuModuleUnload(self.cu_module) };
        }
    }
}

impl OxideQ2Gemv {
    /// Load the oxide Q2_0 GEMV kernel from the embedded PTX.
    ///
    /// Loads into the current CUDA context (the primary context of the device
    /// bound to the calling thread). Must be called after the cutile/matmul
    /// stream is set up so the context is already current.
    ///
    /// Returns `None` when `oxide-gemv` feature is absent or loading fails.
    pub fn try_load(stream: Arc<Stream>) -> Option<Self> {
        #[cfg(not(feature = "oxide-gemv"))]
        return None;

        #[cfg(feature = "oxide-gemv")]
        {
            if OXIDE_Q2_PTX.is_empty() {
                return None;
            }
            let ptx_str = std::str::from_utf8(OXIDE_Q2_PTX).ok()?;
            let c_ptx = CString::new(ptx_str).ok()?;
            let entry = CString::new(KERNEL_ENTRY).ok()?;

            // Bind the stream's device context to this thread before loading.
            let _ = stream.context().bind_to_thread().ok()?;

            // CUDA_SUCCESS == 0 for all CUDA driver API calls.
            const CUDA_SUCCESS: u32 = 0;

            let cu_module = unsafe {
                let mut module = std::mem::MaybeUninit::uninit();
                let ret = cuda_core::sys::cuModuleLoadData(
                    module.as_mut_ptr(),
                    c_ptx.as_ptr() as *const _,
                );
                if ret != CUDA_SUCCESS {
                    eprintln!(
                        "oxide-gemv: cuModuleLoadData failed (code={ret}); \
                         falling back to cuTile Q2_0 kernel"
                    );
                    return None;
                }
                module.assume_init()
            };

            let cu_function = unsafe {
                let mut func = std::mem::MaybeUninit::uninit();
                let ret = cuda_core::sys::cuModuleGetFunction(
                    func.as_mut_ptr(),
                    cu_module,
                    entry.as_ptr(),
                );
                if ret != CUDA_SUCCESS {
                    let _ = cuda_core::sys::cuModuleUnload(cu_module);
                    eprintln!(
                        "oxide-gemv: cuModuleGetFunction('{KERNEL_ENTRY}') failed (code={ret})"
                    );
                    return None;
                }
                func.assume_init()
            };

            eprintln!(
                "oxide-gemv: loaded Q2_0 GEMV kernel (PTX {} bytes, entry={})",
                OXIDE_Q2_PTX.len(),
                KERNEL_ENTRY
            );

            // The prefill M-row entry is optional (stale PTX predates it).
            let cu_function_rows = {
                let entry_rows = CString::new(KERNEL_ENTRY_ROWS).unwrap();
                let mut func = std::mem::MaybeUninit::uninit();
                let ret = unsafe {
                    cuda_core::sys::cuModuleGetFunction(
                        func.as_mut_ptr(),
                        cu_module,
                        entry_rows.as_ptr(),
                    )
                };
                if ret == CUDA_SUCCESS {
                    Some(unsafe { func.assume_init() })
                } else {
                    eprintln!(
                        "oxide-gemv: entry '{KERNEL_ENTRY_ROWS}' unavailable (code={ret}); \
                         Q2_0 prefill falls back to the host-dequant f32 GEMM"
                    );
                    None
                }
            };

            Some(Self {
                cu_module,
                cu_function,
                cu_function_rows,
                smem_optin: std::cell::Cell::new(48 * 1024),
                stream,
            })
        }
    }

    /// Device-to-device Q2_0 GEMV: `out[n] = sum_k dequant(packed[n,k]) * x[k]`.
    ///
    /// `x`        -- activation tensor [K = k_blocks * 64]
    /// `packed`   -- packed Q2_0 weights [N * k_blocks * 5] u32
    /// `n`        -- number of output neurons
    /// `k_blocks` -- number of Q2_0 blocks per output row
    ///
    /// Returns a new device tensor of shape [n].
    pub fn forward_d2d(
        &self,
        x: &Arc<Tensor<f32>>,
        packed: &Arc<Tensor<u32>>,
        n: usize,
        k_blocks: usize,
    ) -> Result<Arc<Tensor<f32>>> {
        let out = api::zeros::<f32>(&[n])
            .sync_on(&self.stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;

        self.launch(x, packed, &out, n, k_blocks)?;

        // Synchronize so the caller can safely read the tensor.
        unsafe {
            self.stream
                .synchronize()
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
        }

        Ok(Arc::new(out))
    }

    /// Non-blocking variant: re-uses a pre-allocated output tensor.
    ///
    /// # Safety
    ///
    /// The returned tensor's device memory is being written asynchronously.
    /// The caller MUST ensure the stream is synced before reading on CPU.
    pub unsafe fn submit_d2d_into(
        &self,
        x: &Arc<Tensor<f32>>,
        packed: &Arc<Tensor<u32>>,
        out: Tensor<f32>,
        n: usize,
        k_blocks: usize,
    ) -> Result<Arc<Tensor<f32>>> {
        self.launch(x, packed, &out, n, k_blocks)?;
        Ok(Arc::new(out))
    }

    /// Like `submit_d2d_into` but launches on an explicit CUDA stream.
    ///
    /// # Safety
    /// `cu_stream` must be a valid CUstream for the duration of the kernel.
    pub unsafe fn submit_d2d_into_on(
        &self,
        x: &Arc<Tensor<f32>>,
        packed: &Arc<Tensor<u32>>,
        out: Tensor<f32>,
        n: usize,
        k_blocks: usize,
        cu_stream: cuda_core::sys::CUstream,
    ) -> Result<Arc<Tensor<f32>>> {
        self.launch_on(x, packed, &out, n, k_blocks, cu_stream)?;
        Ok(Arc::new(out))
    }

    /// Whether the prefill M-row kernel entry is available.
    pub fn has_rows(&self) -> bool {
        self.cu_function_rows.is_some()
    }

    /// Prefill (M-row) Q2_0 GEMV: `out[r*N + n] = dot(packed[n], x[r])`.
    ///
    /// `x_stride` is the row pitch of `x` in f32 elements (>= K; padded
    /// tails contribute exact zeros). Per-row numerics are bit-identical to
    /// [`Self::forward_d2d`] (the rows kernel is the decode kernel's per-row
    /// structure with the row loop hoisted inside). Returns a flat [M * N]
    /// tensor.
    pub fn forward_rows_d2d(
        &self,
        x: &Arc<Tensor<f32>>,
        packed: &Arc<Tensor<u32>>,
        n: usize,
        k_blocks: usize,
        m: usize,
        x_stride: usize,
    ) -> Result<Arc<Tensor<f32>>> {
        let cu_function = self
            .cu_function_rows
            .ok_or_else(|| KernelError::InvalidConfig("q2_0_gemv_rows entry absent".into()))?;
        let out = api::zeros::<f32>(&[m * n])
            .sync_on(&self.stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;

        let k = k_blocks * 64;
        if x_stride < k || x.size() < m * x_stride {
            return Err(KernelError::InvalidConfig(format!(
                "q2_0_gemv_rows: x has {} f32, stride {x_stride}, need m*stride = {m}*{x_stride} \
                 (k={k})",
                x.size()
            )));
        }

        let out_ptr: u64 = out.device_pointer().cu_deviceptr();
        let out_len: u64 = (m * n) as u64;
        let x_ptr: u64 = x.device_pointer().cu_deviceptr();
        let x_len: u64 = x.size() as u64;
        let packed_ptr: u64 = packed.device_pointer().cu_deviceptr();
        let packed_len: u64 = packed.size() as u64;
        let n_u32 = n as u32;
        let k_blocks_u32 = k_blocks as u32;
        let m_u32 = m as u32;
        let x_stride_u32 = x_stride as u32;

        let mut params: [*mut c_void; 10] = [
            &out_ptr      as *const _ as *mut c_void,
            &out_len      as *const _ as *mut c_void,
            &x_ptr        as *const _ as *mut c_void,
            &x_len        as *const _ as *mut c_void,
            &packed_ptr   as *const _ as *mut c_void,
            &packed_len   as *const _ as *mut c_void,
            &n_u32        as *const _ as *mut c_void,
            &k_blocks_u32 as *const _ as *mut c_void,
            &m_u32        as *const _ as *mut c_void,
            &x_stride_u32 as *const _ as *mut c_void,
        ];

        // Grid contract (tools/oxide-gemv kernel doc): each warp owns TWO output
        // neurons (two-output-per-warp), so 4 warps/block cover 8 neurons --
        // ceil(n / (2 * WARPS_PER_BLOCK)). The pre-2026-12-01 wrapper used
        // ceil(n / WARPS_PER_BLOCK): 2x the blocks, whose tail half exited
        // idle AFTER staging x through shared memory (2x smem x-traffic on
        // decode; found in the GB10 q2-gpu perf round).
        let grid_x = n.div_ceil(2 * WARPS_PER_BLOCK as usize) as u32;
        let cu_stream = self.stream.cu_stream();
        unsafe {
            launch_kernel(
                cu_function,
                (grid_x, 1, 1),
                (BLOCK_DIM, 1, 1),
                0, // no dynamic shared memory (x read from global, L2-hot)
                cu_stream,
                &mut params,
            )
        }
        .map_err(|e| KernelError::InvalidConfig(format!("oxide q2_0_gemv_rows: {e}")))?;

        unsafe {
            self.stream
                .synchronize()
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
        }
        Ok(Arc::new(out))
    }

    /// Opt the decode kernel into >48KB dynamic shared memory when the
    /// activation staging needs it (k = k_blocks * 64 f32; a 19k-wide FFN
    /// down_proj needs ~76KB). The attribute is sticky per function, so
    /// only growing requests issue the syscall.
    fn ensure_smem(&self, shared_mem_bytes: u32) -> Result<()> {
        if shared_mem_bytes <= self.smem_optin.get() {
            return Ok(());
        }
        const CUDA_SUCCESS: u32 = 0;
        let ret = unsafe {
            cuda_core::sys::cuFuncSetAttribute(
                self.cu_function,
                cuda_core::sys::CUfunction_attribute_enum_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                shared_mem_bytes as i32,
            )
        };
        if ret != CUDA_SUCCESS {
            return Err(KernelError::InvalidConfig(format!(
                "oxide q2_0_gemv_decode: cuFuncSetAttribute(MAX_DYNAMIC_SHARED={shared_mem_bytes}) \
                 failed (code={ret})"
            )));
        }
        self.smem_optin.set(shared_mem_bytes);
        Ok(())
    }

    fn launch_on(
        &self,
        x: &Arc<Tensor<f32>>,
        packed: &Arc<Tensor<u32>>,
        out: &Tensor<f32>,
        n: usize,
        k_blocks: usize,
        cu_stream: cuda_core::sys::CUstream,
    ) -> Result<()> {
        let out_ptr: u64 = out.device_pointer().cu_deviceptr();
        let out_len: u64 = n as u64;
        let x_ptr: u64 = x.device_pointer().cu_deviceptr();
        let x_len: u64 = x.size() as u64;
        let packed_ptr: u64 = packed.device_pointer().cu_deviceptr();
        let packed_len: u64 = packed.size() as u64;
        let n_u32 = n as u32;
        let k_blocks_u32 = k_blocks as u32;

        let mut params: [*mut c_void; 8] = [
            &out_ptr      as *const _ as *mut c_void,
            &out_len      as *const _ as *mut c_void,
            &x_ptr        as *const _ as *mut c_void,
            &x_len        as *const _ as *mut c_void,
            &packed_ptr   as *const _ as *mut c_void,
            &packed_len   as *const _ as *mut c_void,
            &n_u32        as *const _ as *mut c_void,
            &k_blocks_u32 as *const _ as *mut c_void,
        ];

        // Grid contract (tools/oxide-gemv kernel doc): each warp owns TWO output
        // neurons (two-output-per-warp), so 4 warps/block cover 8 neurons --
        // ceil(n / (2 * WARPS_PER_BLOCK)). The pre-2026-12-01 wrapper used
        // ceil(n / WARPS_PER_BLOCK): 2x the blocks, whose tail half exited
        // idle AFTER staging x through shared memory (2x smem x-traffic on
        // decode; found in the GB10 q2-gpu perf round).
        let grid_x = n.div_ceil(2 * WARPS_PER_BLOCK as usize) as u32;
        let shared_mem_bytes = (k_blocks * 64 * std::mem::size_of::<f32>()) as u32;
        self.ensure_smem(shared_mem_bytes)?;
        unsafe {
            launch_kernel(
                self.cu_function,
                (grid_x, 1, 1),
                (BLOCK_DIM, 1, 1),
                shared_mem_bytes,
                cu_stream,
                &mut params,
            )
        }
        .map_err(|e| KernelError::InvalidConfig(format!("oxide q2_0_gemv_decode (kv stream): {e}")))?;
        Ok(())
    }

    fn launch(
        &self,
        x: &Arc<Tensor<f32>>,
        packed: &Arc<Tensor<u32>>,
        out: &Tensor<f32>,
        n: usize,
        k_blocks: usize,
    ) -> Result<()> {
        // Device pointers via the public DevicePointer API (cuda_async).
        let out_ptr: u64 = out.device_pointer().cu_deviceptr();
        let out_len: u64 = n as u64;

        let x_ptr: u64 = x.device_pointer().cu_deviceptr();
        let x_len: u64 = x.size() as u64;

        let packed_ptr: u64 = packed.device_pointer().cu_deviceptr();
        let packed_len: u64 = packed.size() as u64;

        let n_u32 = n as u32;
        let k_blocks_u32 = k_blocks as u32;

        // cuLaunchKernel takes &mut [*mut c_void] where each element points to
        // the actual argument value. The driver reads the values before returning.
        let mut params: [*mut c_void; 8] = [
            &out_ptr      as *const _ as *mut c_void,
            &out_len      as *const _ as *mut c_void,
            &x_ptr        as *const _ as *mut c_void,
            &x_len        as *const _ as *mut c_void,
            &packed_ptr   as *const _ as *mut c_void,
            &packed_len   as *const _ as *mut c_void,
            &n_u32        as *const _ as *mut c_void,
            &k_blocks_u32 as *const _ as *mut c_void,
        ];

        // Grid contract (tools/oxide-gemv kernel doc): each warp owns TWO output
        // neurons (two-output-per-warp), so 4 warps/block cover 8 neurons --
        // ceil(n / (2 * WARPS_PER_BLOCK)). The pre-2026-12-01 wrapper used
        // ceil(n / WARPS_PER_BLOCK): 2x the blocks, whose tail half exited
        // idle AFTER staging x through shared memory (2x smem x-traffic on
        // decode; found in the GB10 q2-gpu perf round).
        let grid_x = n.div_ceil(2 * WARPS_PER_BLOCK as usize) as u32;
        let cu_stream = self.stream.cu_stream();

        // Dynamic shared memory: k * sizeof(f32) bytes to stage the activation
        // tensor x into shared memory once per block (shared across all warps).
        let shared_mem_bytes = (k_blocks * 64 * std::mem::size_of::<f32>()) as u32;
        self.ensure_smem(shared_mem_bytes)?;

        // SAFETY: grid/block dims valid; device ptrs live for kernel duration;
        // param types match the PTX ABI (confirmed via PTX inspection of
        // tools/oxide-gemv/target/release/oxide-gemv).
        unsafe {
            launch_kernel(
                self.cu_function,
                (grid_x, 1, 1),
                (BLOCK_DIM, 1, 1),
                shared_mem_bytes,
                cu_stream,
                &mut params,
            )
        }
        .map_err(|e| KernelError::InvalidConfig(format!("oxide q2_0_gemv_decode: {e}")))?;

        Ok(())
    }
}
