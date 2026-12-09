/// Host-side wrapper for the oxide decode attention kernel.
///
/// Unlike `CutileFlashAttention::decode_attention_device_scratch`, this accepts
/// `kv_len_dev` as a device tensor whose VALUE is read at kernel execution time.
/// The POINTER is baked into the CUDA graph at capture; the value is updated H->D
/// each step. This eliminates the stale-kv_len problem.
use std::sync::Arc;

use cuda_core::{CudaContext, DeviceBuffer, Stream};
use cutile::tensor::Tensor;

use crate::decode_attn_splitk as splitk_math;
use crate::{KernelError, Result};

const PTX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oxide_decode_attn.ptx"));
const KERNEL_NAME: &str = "oxide_decode_attn";
const KERNEL_KPAR_NAME: &str = "oxide_decode_attn_kpar";
const KERNEL_BATCH_NAME: &str = "oxide_decode_attn_batch";
const KERNEL_SPLITK_NAME: &str = "oxide_decode_attn_splitk";
const KERNEL_COMBINE_NAME: &str = "oxide_decode_attn_combine";
const WARPS_PER_BLOCK_KPAR: u32 = 8;
const WARPS_PER_BLOCK_SPLITK: u32 = 4;
const BLOCK_DIM_SPLITK: u32 = WARPS_PER_BLOCK_SPLITK * 32;

/// KV-length splits per head (grid Y dim); see `decode_attn_splitk`.
pub use splitk_math::ATTN_SPLITK_SPLITS;

pub struct OxideDecodeAttn {
    cu_module: cuda_core::sys::CUmodule,
    cu_function: cuda_core::sys::CUfunction,
    cu_function_kpar: Option<cuda_core::sys::CUfunction>,
    cu_function_batch: Option<cuda_core::sys::CUfunction>,
    cu_function_splitk: Option<cuda_core::sys::CUfunction>,
    cu_function_combine: Option<cuda_core::sys::CUfunction>,
    /// f16 KV-pool twins (p24 f16 serving pool): same signatures and
    /// launch configs, K/V caches hold f16 bits converted in-kernel.
    cu_function_f16: Option<cuda_core::sys::CUfunction>,
    cu_function_kpar_f16: Option<cuda_core::sys::CUfunction>,
    cu_function_splitk_f16: Option<cuda_core::sys::CUfunction>,
    /// e4m3 KV-pool twins (TEMPURA_KV_DTYPE=e4m3): same signatures and
    /// launch configs, K/V caches hold e4m3 bits (u8) converted in-kernel
    /// via the shared tempura_kernels::e4m3 helpers.
    cu_function_e4m3: Option<cuda_core::sys::CUfunction>,
    /// e4m3 K-parallel twin (falls back to the base e4m3 kernel when the
    /// PTX lacks it).
    cu_function_kpar_e4m3: Option<cuda_core::sys::CUfunction>,
    /// f16/e4m3 BATCH twins: same 11-param ABI as the f32 batch kernel,
    /// grid (n_heads, m), kpar warp structure.
    cu_function_batch_f16: Option<cuda_core::sys::CUfunction>,
    cu_function_batch_e4m3: Option<cuda_core::sys::CUfunction>,
    stream: Arc<Stream>,
}

unsafe impl Send for OxideDecodeAttn {}
unsafe impl Sync for OxideDecodeAttn {}

impl OxideDecodeAttn {
    /// Device scratch length (f32 elements) for the split-K decode attention.
    pub const fn splitk_scratch_len(n_heads: usize, head_dim: usize) -> usize {
        splitk_math::scratch_len(n_heads, head_dim, ATTN_SPLITK_SPLITS)
    }

    /// Load PTX from the embedded build artifact.
    pub fn new(stream: Arc<Stream>) -> Result<Self> {
        // cuModuleLoadData for PTX text format requires a null-terminated string.
        // include_bytes! does NOT add a null terminator, so we must append one.
        let ptx_nul: Vec<u8> = PTX.iter().copied().chain(std::iter::once(0u8)).collect();
        let mut cu_module = std::ptr::null_mut::<cuda_core::sys::CUmod_st>();
        let rc = unsafe {
            cuda_core::sys::cuModuleLoadData(
                &mut cu_module,
                ptx_nul.as_ptr() as *const std::ffi::c_void,
            )
        };
        if rc != 0 {
            return Err(KernelError::InvalidConfig(format!(
                "OxideDecodeAttn: cuModuleLoadData failed: {rc}"
            )));
        }

        let name = std::ffi::CString::new(KERNEL_NAME).unwrap();
        let mut cu_function = std::ptr::null_mut::<cuda_core::sys::CUfunc_st>();
        let rc = unsafe {
            cuda_core::sys::cuModuleGetFunction(&mut cu_function, cu_module, name.as_ptr())
        };
        if rc != 0 {
            return Err(KernelError::InvalidConfig(format!(
                "OxideDecodeAttn: cuModuleGetFunction({KERNEL_NAME}) failed: {rc}"
            )));
        }

        // Try to load the K-parallel variant (optional -- falls back to single-warp).
        let kpar_name = std::ffi::CString::new(KERNEL_KPAR_NAME).unwrap();
        let mut cu_function_kpar = std::ptr::null_mut::<cuda_core::sys::CUfunc_st>();
        let kpar_rc = unsafe {
            cuda_core::sys::cuModuleGetFunction(
                &mut cu_function_kpar,
                cu_module,
                kpar_name.as_ptr(),
            )
        };
        let cu_function_kpar = if kpar_rc == 0 {
            Some(cu_function_kpar)
        } else {
            None
        };

        // Try to load the batch variant.
        let batch_name = std::ffi::CString::new(KERNEL_BATCH_NAME).unwrap();
        let mut cu_function_batch = std::ptr::null_mut::<cuda_core::sys::CUfunc_st>();
        let batch_rc = unsafe {
            cuda_core::sys::cuModuleGetFunction(
                &mut cu_function_batch,
                cu_module,
                batch_name.as_ptr(),
            )
        };
        let cu_function_batch = if batch_rc == 0 {
            Some(cu_function_batch)
        } else {
            None
        };

        // Try to load the split-K + combine pair (falls back to kpar).
        let splitk_name = std::ffi::CString::new(KERNEL_SPLITK_NAME).unwrap();
        let mut cu_function_splitk = std::ptr::null_mut::<cuda_core::sys::CUfunc_st>();
        let splitk_rc = unsafe {
            cuda_core::sys::cuModuleGetFunction(
                &mut cu_function_splitk,
                cu_module,
                splitk_name.as_ptr(),
            )
        };
        let combine_name = std::ffi::CString::new(KERNEL_COMBINE_NAME).unwrap();
        let mut cu_function_combine = std::ptr::null_mut::<cuda_core::sys::CUfunc_st>();
        let combine_rc = unsafe {
            cuda_core::sys::cuModuleGetFunction(
                &mut cu_function_combine,
                cu_module,
                combine_name.as_ptr(),
            )
        };
        let (cu_function_splitk, cu_function_combine) = if splitk_rc == 0 && combine_rc == 0 {
            (Some(cu_function_splitk), Some(cu_function_combine))
        } else {
            (None, None)
        };

        // f16 KV-pool twins (optional -- older PTX without them keeps
        // working; callers check has_f16()).
        let load_opt = |name: &str| -> Option<cuda_core::sys::CUfunction> {
            let cname = std::ffi::CString::new(name).unwrap();
            let mut f = std::ptr::null_mut::<cuda_core::sys::CUfunc_st>();
            let rc =
                unsafe { cuda_core::sys::cuModuleGetFunction(&mut f, cu_module, cname.as_ptr()) };
            if rc == 0 {
                Some(f)
            } else {
                None
            }
        };
        let cu_function_f16 = load_opt("oxide_decode_attn_f16");
        let cu_function_kpar_f16 = load_opt("oxide_decode_attn_kpar_f16");
        let cu_function_splitk_f16 = load_opt("oxide_decode_attn_splitk_f16");
        let cu_function_e4m3 = load_opt("oxide_decode_attn_e4m3");
        let cu_function_kpar_e4m3 = load_opt("oxide_decode_attn_kpar_e4m3");
        let cu_function_batch_f16 = load_opt("oxide_decode_attn_batch_f16");
        let cu_function_batch_e4m3 = load_opt("oxide_decode_attn_batch_e4m3");

        eprintln!("[oxide] loaded decode-attn kernel (PTX {} bytes, kpar={}, batch={}, batch_f16={}, batch_e4m3={}, splitk={}, f16={}, e4m3={})",
            PTX.len(), cu_function_kpar.is_some(), cu_function_batch.is_some(), cu_function_batch_f16.is_some(), cu_function_batch_e4m3.is_some(), cu_function_splitk.is_some(), cu_function_f16.is_some(), cu_function_e4m3.is_some());
        Ok(Self {
            cu_module,
            cu_function,
            cu_function_kpar,
            cu_function_batch,
            cu_function_splitk,
            cu_function_combine,
            cu_function_f16,
            cu_function_kpar_f16,
            cu_function_splitk_f16,
            cu_function_e4m3,
            cu_function_kpar_e4m3,
            cu_function_batch_f16,
            cu_function_batch_e4m3,
            stream,
        })
    }

    /// Run decode attention with kv_len read from a device tensor at execution time.
    ///
    /// `kv_len_dev` must be a 1-element i32 (or f32 bit-encoded i32) device tensor.
    /// The engine writes the current step's kv_len H->D before each graph replay.
    pub fn forward_d2d(
        &self,
        out: &Arc<Tensor<f32>>,     // [n_heads * head_dim] -- written in-place
        q: &Arc<Tensor<f32>>,       // [n_heads * head_dim]
        k_cache: &Arc<Tensor<f32>>, // [gpu_max_seq_len * kv_dim]
        v_cache: &Arc<Tensor<f32>>, // [gpu_max_seq_len * kv_dim]
        kv_len_dev: &Arc<Tensor<f32>>, // 1-element; value = kv_len (bits match i32)
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        self.forward_d2d_ptrs(
            out,
            q,
            k_cache.device_pointer().cu_deviceptr(),
            v_cache.device_pointer().cu_deviceptr(),
            kv_len_dev,
            n_heads,
            n_kv_heads,
            head_dim,
            scale,
        )
    }

    /// Pointer-based variant for POOLED caches (p20 4b-3): `k_ptr`/`v_ptr`
    /// are the sequence's RUN base addresses (pool base + run offset) --
    /// the tensor-based form cannot express a non-zero run base.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_d2d_ptrs(
        &self,
        out: &Arc<Tensor<f32>>,
        q: &Arc<Tensor<f32>>,
        k_ptr: u64,
        v_ptr: u64,
        kv_len_dev: &Arc<Tensor<f32>>,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        self.launch_base(
            self.cu_function,
            out,
            q,
            k_ptr,
            v_ptr,
            kv_len_dev,
            n_heads,
            n_kv_heads,
            head_dim,
            scale,
        )
    }

    /// Whether the f16 KV-pool twins are available.
    pub fn has_f16(&self) -> bool {
        self.cu_function_f16.is_some()
    }

    /// Whether the e4m3 KV-pool twins are available.
    pub fn has_e4m3(&self) -> bool {
        self.cu_function_e4m3.is_some()
    }

    /// [`Self::forward_d2d_ptrs`] for an e4m3 KV pool: `k_ptr`/`v_ptr`
    /// address u8 e4m3-bit elements (TEMPURA_KV_DTYPE=e4m3 -- quarter KV
    /// density).  Requires [`Self::has_e4m3`].
    #[allow(clippy::too_many_arguments)]
    pub fn forward_d2d_ptrs_e4m3(
        &self,
        out: &Arc<Tensor<f32>>,
        q: &Arc<Tensor<f32>>,
        k_ptr: u64,
        v_ptr: u64,
        kv_len_dev: &Arc<Tensor<f32>>,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        let f = self.cu_function_e4m3.ok_or_else(|| {
            KernelError::InvalidConfig(
                "OxideDecodeAttn: e4m3 twins not present in the PTX (rebuild \
                 tools/oxide-decode-attn)"
                    .into(),
            )
        })?;
        self.launch_base(
            f, out, q, k_ptr, v_ptr, kv_len_dev, n_heads, n_kv_heads, head_dim, scale,
        )
    }

    /// [`Self::forward_d2d_ptrs`] for an f16 KV pool: `k_ptr`/`v_ptr`
    /// address f16-bit elements (p24 f16 serving pool -- halved KV
    /// density).  Requires [`Self::has_f16`].
    #[allow(clippy::too_many_arguments)]
    pub fn forward_d2d_ptrs_f16(
        &self,
        out: &Arc<Tensor<f32>>,
        q: &Arc<Tensor<f32>>,
        k_ptr: u64,
        v_ptr: u64,
        kv_len_dev: &Arc<Tensor<f32>>,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        let f = self.cu_function_f16.ok_or_else(|| {
            KernelError::InvalidConfig(
                "OxideDecodeAttn: f16 twins not present in the PTX (rebuild \
                 tools/oxide-decode-attn)"
                    .into(),
            )
        })?;
        self.launch_base(
            f, out, q, k_ptr, v_ptr, kv_len_dev, n_heads, n_kv_heads, head_dim, scale,
        )
    }

    /// Shared launch core for the single-warp base kernels (the f32 and
    /// f16 twins have identical signatures and launch configs).
    #[allow(clippy::too_many_arguments)]
    fn launch_base(
        &self,
        f: cuda_core::sys::CUfunction,
        out: &Arc<Tensor<f32>>,
        q: &Arc<Tensor<f32>>,
        k_ptr: u64,
        v_ptr: u64,
        kv_len_dev: &Arc<Tensor<f32>>,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        let heads_per_group = (n_heads / n_kv_heads) as u32;
        let kv_len_ptr = kv_len_dev.device_pointer().cu_deviceptr() as u64;

        // PTX param layout (9 params) matching oxide_decode_attn kernel signature:
        // 0:out(*mut f32), 1:q, 2:k_cache, 3:v_cache, 4:kv_len_ptr,
        // 5:scale(f32), 6:n_kv_heads(u32), 7:head_dim(u32), 8:heads_per_group(u32)
        // n_heads is the grid X dimension; kv_stride = n_kv_heads*head_dim computed in kernel.
        let mut out_ptr = out.device_pointer().cu_deviceptr() as u64;
        let mut q_ptr = q.device_pointer().cu_deviceptr() as u64;
        let mut k_ptr = k_ptr;
        let mut v_ptr = v_ptr;
        let mut kv_p = kv_len_ptr;
        let mut sc = scale;
        let mut nkv = n_kv_heads as u32;
        let mut hd = head_dim as u32;
        let mut hpg = heads_per_group;

        let mut params: [*mut std::ffi::c_void; 9] = [
            &mut out_ptr as *mut _ as *mut std::ffi::c_void, // param 0: out (*mut f32)
            &mut q_ptr as *mut _ as *mut _ as *mut std::ffi::c_void, // param 1: q
            &mut k_ptr as *mut _ as *mut std::ffi::c_void,   // param 2: k_cache
            &mut v_ptr as *mut _ as *mut std::ffi::c_void,   // param 3: v_cache
            &mut kv_p as *mut _ as *mut std::ffi::c_void,    // param 4: kv_len_ptr
            &mut sc as *mut _ as *mut std::ffi::c_void,      // param 5: scale
            &mut nkv as *mut _ as *mut std::ffi::c_void,     // param 6: n_kv_heads
            &mut hd as *mut _ as *mut std::ffi::c_void,      // param 7: head_dim
            &mut hpg as *mut _ as *mut std::ffi::c_void,     // param 8: heads_per_group
        ];

        let shared_bytes = (2 * head_dim * 4) as u32;
        let rc = unsafe {
            cuda_core::sys::cuLaunchKernel(
                f,
                n_heads as u32,
                1,
                1, // grid
                32,
                1,
                1, // block (one warp)
                shared_bytes,
                self.stream.cu_stream(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(KernelError::InvalidConfig(format!(
                "OxideDecodeAttn::forward_d2d cuLaunchKernel failed: {rc}"
            )));
        }
        Ok(())
    }

    /// Whether the K-parallel variant is available.
    pub fn has_kpar(&self) -> bool {
        self.cu_function_kpar.is_some()
    }

    /// K-parallel decode attention (WARPS_PER_BLOCK_KPAR warps per head).
    pub fn forward_kpar_d2d(
        &self,
        out: &Arc<Tensor<f32>>,
        q: &Arc<Tensor<f32>>,
        k_cache: &Arc<Tensor<f32>>,
        v_cache: &Arc<Tensor<f32>>,
        kv_len_dev: &Arc<Tensor<f32>>,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        self.forward_kpar_d2d_ptrs(
            out,
            q,
            k_cache.device_pointer().cu_deviceptr(),
            v_cache.device_pointer().cu_deviceptr(),
            kv_len_dev,
            n_heads,
            n_kv_heads,
            head_dim,
            scale,
        )
    }

    /// Pointer-based variant for POOLED caches (p20 4b-3): run-base
    /// addresses instead of whole-tensor pointers.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_kpar_d2d_ptrs(
        &self,
        out: &Arc<Tensor<f32>>,
        q: &Arc<Tensor<f32>>,
        k_ptr: u64,
        v_ptr: u64,
        kv_len_dev: &Arc<Tensor<f32>>,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        let f = match self.cu_function_kpar {
            Some(f) => f,
            None => {
                return self.forward_d2d_ptrs(
                    out, q, k_ptr, v_ptr, kv_len_dev, n_heads, n_kv_heads, head_dim, scale,
                )
            }
        };
        self.launch_kpar_on(
            f, out, q, k_ptr, v_ptr, kv_len_dev, n_heads, n_kv_heads, head_dim, scale,
        )
    }

    /// [`Self::forward_kpar_d2d_ptrs`] for an f16 KV pool.  Falls back to
    /// the base f16 kernel when the kpar f16 twin is absent from the PTX.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_kpar_d2d_ptrs_f16(
        &self,
        out: &Arc<Tensor<f32>>,
        q: &Arc<Tensor<f32>>,
        k_ptr: u64,
        v_ptr: u64,
        kv_len_dev: &Arc<Tensor<f32>>,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        let f = match self.cu_function_kpar_f16 {
            Some(f) => f,
            None => {
                return self.forward_d2d_ptrs_f16(
                    out, q, k_ptr, v_ptr, kv_len_dev, n_heads, n_kv_heads, head_dim, scale,
                )
            }
        };
        self.launch_kpar_on(
            f, out, q, k_ptr, v_ptr, kv_len_dev, n_heads, n_kv_heads, head_dim, scale,
        )
    }

    /// [`Self::forward_kpar_d2d_ptrs`] for an e4m3 KV pool.  Falls back to
    /// the base e4m3 kernel when the kpar e4m3 twin is absent from the PTX.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_kpar_d2d_ptrs_e4m3(
        &self,
        out: &Arc<Tensor<f32>>,
        q: &Arc<Tensor<f32>>,
        k_ptr: u64,
        v_ptr: u64,
        kv_len_dev: &Arc<Tensor<f32>>,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        let f = match self.cu_function_kpar_e4m3 {
            Some(f) => f,
            None => {
                return self.forward_d2d_ptrs_e4m3(
                    out, q, k_ptr, v_ptr, kv_len_dev, n_heads, n_kv_heads, head_dim, scale,
                )
            }
        };
        self.launch_kpar_on(
            f, out, q, k_ptr, v_ptr, kv_len_dev, n_heads, n_kv_heads, head_dim, scale,
        )
    }

    /// Shared kpar launch body (all KV dtypes use the same signature and
    /// launch config; the kernels convert K/V bits in-kernel).
    #[allow(clippy::too_many_arguments)]
    fn launch_kpar_on(
        &self,
        f: cuda_core::sys::CUfunction,
        out: &Arc<Tensor<f32>>,
        q: &Arc<Tensor<f32>>,
        k_ptr: u64,
        v_ptr: u64,
        kv_len_dev: &Arc<Tensor<f32>>,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        let heads_per_group = (n_heads / n_kv_heads) as u32;
        let kv_len_ptr = kv_len_dev.device_pointer().cu_deviceptr() as u64;

        let mut out_ptr = out.device_pointer().cu_deviceptr() as u64;
        let mut q_ptr = q.device_pointer().cu_deviceptr() as u64;
        let mut k_ptr = k_ptr;
        let mut v_ptr = v_ptr;
        let mut kv_p = kv_len_ptr;
        let mut sc = scale;
        let mut nkv = n_kv_heads as u32;
        let mut hd = head_dim as u32;
        let mut hpg = heads_per_group;

        let mut params: [*mut std::ffi::c_void; 9] = [
            &mut out_ptr as *mut _ as *mut std::ffi::c_void, // param 0: out (*mut f32)
            &mut q_ptr as *mut _ as *mut std::ffi::c_void,   // param 1: q
            &mut k_ptr as *mut _ as *mut std::ffi::c_void,   // param 2: k_cache
            &mut v_ptr as *mut _ as *mut std::ffi::c_void,   // param 3: v_cache
            &mut kv_p as *mut _ as *mut std::ffi::c_void,    // param 4: kv_len_ptr
            &mut sc as *mut _ as *mut std::ffi::c_void,      // param 5: scale
            &mut nkv as *mut _ as *mut std::ffi::c_void,     // param 6: n_kv_heads
            &mut hd as *mut _ as *mut std::ffi::c_void,      // param 7: head_dim
            &mut hpg as *mut _ as *mut std::ffi::c_void,     // param 8: heads_per_group
        ];

        // smem: (head_dim*(W+1) + 2*W) * 4 bytes
        let w = WARPS_PER_BLOCK_KPAR as usize;
        let shared_bytes = ((head_dim * (w + 1) + 2 * w) * 4) as u32;
        let block_dim = WARPS_PER_BLOCK_KPAR * 32;

        let rc = unsafe {
            cuda_core::sys::cuLaunchKernel(
                f,
                n_heads as u32,
                1,
                1,
                block_dim,
                1,
                1,
                shared_bytes,
                self.stream.cu_stream(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(KernelError::InvalidConfig(format!(
                "OxideDecodeAttn::forward_kpar_d2d cuLaunchKernel failed: {rc}"
            )));
        }
        Ok(())
    }

    /// Whether the split-K + combine pair is available.
    pub fn has_splitk(&self) -> bool {
        self.cu_function_splitk.is_some()
    }

    /// Split-K decode attention: grid (n_heads, ATTN_SPLITK_SPLITS), 4 warps
    /// per block, each block covering ceil(kv_len / splits) KV tokens.
    ///
    /// `scratch` must be a stable-address device tensor of
    /// `splitk_scratch_len(n_heads, head_dim)` f32 elements, pre-allocated
    /// BEFORE CUDA graph capture (the engine owns it for the graph's lifetime).
    /// Falls back to `forward_kpar_d2d` when the PTX lacks the split-K pair.
    pub fn forward_splitk_d2d(
        &self,
        out: &Arc<Tensor<f32>>,
        q: &Arc<Tensor<f32>>,
        k_cache: &Arc<Tensor<f32>>,
        v_cache: &Arc<Tensor<f32>>,
        kv_len_dev: &Arc<Tensor<f32>>,
        scratch: &Arc<Tensor<f32>>,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        let f = match (self.cu_function_splitk, self.cu_function_combine) {
            (Some(f), Some(c)) => (f, c),
            _ => {
                return self.forward_kpar_d2d(
                    out, q, k_cache, v_cache, kv_len_dev, n_heads, n_kv_heads, head_dim, scale,
                )
            }
        };
        let heads_per_group = (n_heads / n_kv_heads) as u32;
        let kv_len_ptr = kv_len_dev.device_pointer().cu_deviceptr() as u64;

        let mut scr_ptr = scratch.device_pointer().cu_deviceptr() as u64;
        let mut q_ptr = q.device_pointer().cu_deviceptr() as u64;
        let mut k_ptr = k_cache.device_pointer().cu_deviceptr() as u64;
        let mut v_ptr = v_cache.device_pointer().cu_deviceptr() as u64;
        let mut kv_p = kv_len_ptr;
        let mut sc = scale;
        let mut nkv = n_kv_heads as u32;
        let mut hd = head_dim as u32;
        let mut hpg = heads_per_group;
        let mut spl = ATTN_SPLITK_SPLITS;

        let mut params: [*mut std::ffi::c_void; 10] = [
            &mut scr_ptr as *mut _ as *mut std::ffi::c_void, // param 0: scratch
            &mut q_ptr as *mut _ as *mut std::ffi::c_void,   // param 1: q
            &mut k_ptr as *mut _ as *mut std::ffi::c_void,   // param 2: k_cache
            &mut v_ptr as *mut _ as *mut std::ffi::c_void,   // param 3: v_cache
            &mut kv_p as *mut _ as *mut std::ffi::c_void,    // param 4: kv_len_ptr
            &mut sc as *mut _ as *mut std::ffi::c_void,      // param 5: scale
            &mut nkv as *mut _ as *mut std::ffi::c_void,     // param 6: n_kv_heads
            &mut hd as *mut _ as *mut std::ffi::c_void,      // param 7: head_dim
            &mut hpg as *mut _ as *mut std::ffi::c_void,     // param 8: heads_per_group
            &mut spl as *mut _ as *mut std::ffi::c_void,     // param 9: n_splits
        ];

        // smem: (head_dim*(W+1) + 2*W) * 4 bytes, W = WARPS_PER_BLOCK_SPLITK
        let w = WARPS_PER_BLOCK_SPLITK as usize;
        let shared_bytes = ((head_dim * (w + 1) + 2 * w) * 4) as u32;

        let rc = unsafe {
            cuda_core::sys::cuLaunchKernel(
                f.0,
                n_heads as u32,
                ATTN_SPLITK_SPLITS,
                1,
                BLOCK_DIM_SPLITK,
                1,
                1,
                shared_bytes,
                self.stream.cu_stream(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(KernelError::InvalidConfig(format!(
                "OxideDecodeAttn::forward_splitk_d2d cuLaunchKernel(splitk) failed: {rc}"
            )));
        }

        // Combine pass: merge per-split partials and normalise.
        let mut out_ptr = out.device_pointer().cu_deviceptr() as u64;
        let mut spl2 = ATTN_SPLITK_SPLITS;
        let mut hd2 = head_dim as u32;
        let mut cparams: [*mut std::ffi::c_void; 4] = [
            &mut out_ptr as *mut _ as *mut std::ffi::c_void, // param 0: out
            &mut scr_ptr as *mut _ as *mut std::ffi::c_void, // param 1: scratch
            &mut spl2 as *mut _ as *mut std::ffi::c_void,    // param 2: n_splits
            &mut hd2 as *mut _ as *mut std::ffi::c_void,     // param 3: head_dim
        ];

        let rc = unsafe {
            cuda_core::sys::cuLaunchKernel(
                f.1,
                n_heads as u32,
                1,
                1,
                BLOCK_DIM_SPLITK,
                1,
                1,
                0,
                self.stream.cu_stream(),
                cparams.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(KernelError::InvalidConfig(format!(
                "OxideDecodeAttn::forward_splitk_d2d cuLaunchKernel(combine) failed: {rc}"
            )));
        }
        Ok(())
    }

    /// Whether the batch variant is available.
    pub fn has_batch(&self) -> bool {
        self.cu_function_batch.is_some()
    }

    /// Whether the f16 batch twin is available.
    pub fn has_batch_f16(&self) -> bool {
        self.cu_function_batch_f16.is_some()
    }

    /// Whether the e4m3 batch twin is available.
    pub fn has_batch_e4m3(&self) -> bool {
        self.cu_function_batch_e4m3.is_some()
    }

    /// Shared batch launch core: grid (n_heads, m) -- one block per
    /// (request, head) pair running the KPAR warp structure (8 warps).
    /// All three KV-dtype kernels share this ABI and launch config.
    #[allow(clippy::too_many_arguments)]
    fn launch_batch_on(
        &self,
        f: cuda_core::sys::CUfunction,
        out: &Arc<Tensor<f32>>, // [m * n_heads * head_dim]
        q: &Arc<Tensor<f32>>,   // [m * n_heads * head_dim]
        k_ptrs_dev: u64,        // device array [m] u64 K run bases
        v_ptrs_dev: u64,        // device array [m] u64 V run bases
        kv_lens_dev: u64,       // device array [m] i32 kv_lens
        m: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        let kv_stride = (n_kv_heads * head_dim) as u32;

        let mut out_ptr = out.device_pointer().cu_deviceptr() as u64;
        let mut q_ptr = q.device_pointer().cu_deviceptr() as u64;
        let mut kp = k_ptrs_dev;
        let mut vp = v_ptrs_dev;
        let mut kvlp = kv_lens_dev;
        let mut bs = m as u32;
        let mut nh = n_heads as u32;
        let mut nkv = n_kv_heads as u32;
        let mut hd = head_dim as u32;
        let mut kv_str = kv_stride;
        let mut sc = scale;

        let mut params: [*mut std::ffi::c_void; 11] = [
            &mut out_ptr as *mut _ as *mut _,
            &mut q_ptr as *mut _ as *mut _,
            &mut kp as *mut _ as *mut _,
            &mut vp as *mut _ as *mut _,
            &mut kvlp as *mut _ as *mut _,
            &mut bs as *mut _ as *mut _,
            &mut nh as *mut _ as *mut _,
            &mut nkv as *mut _ as *mut _,
            &mut hd as *mut _ as *mut _,
            &mut kv_str as *mut _ as *mut _,
            &mut sc as *mut _ as *mut _,
        ];

        // kpar warp structure: smem (head_dim*(W+1) + 2*W) * 4 bytes.
        let w = WARPS_PER_BLOCK_KPAR as usize;
        let shared_bytes = ((head_dim * (w + 1) + 2 * w) * 4) as u32;
        let block_dim = WARPS_PER_BLOCK_KPAR * 32;

        let rc = unsafe {
            cuda_core::sys::cuLaunchKernel(
                f,
                n_heads as u32,
                m as u32,
                1,
                block_dim,
                1,
                1,
                shared_bytes,
                self.stream.cu_stream(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(KernelError::InvalidConfig(format!(
                "OxideDecodeAttn::launch_batch_on cuLaunchKernel failed: {rc}"
            )));
        }
        Ok(())
    }

    /// Batched decode attention over per-request POOLED KV runs, f32 pool:
    /// one kernel launch per layer for the whole batch (the no-graph ragged
    /// path's replacement for m per-request kpar launches).
    ///
    /// `k_ptrs_dev`/`v_ptrs_dev` are device arrays of [m] u64 run base
    /// addresses and `kv_lens_dev` a device array of [m] i32 kv_lens --
    /// all uploaded by the caller on the SAME stream before this call
    /// (main-stream issue ordering; see the kv_len H2D race notes in
    /// cutile_gpu_forward).  Requires [`Self::has_batch`].
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch_d2d_ptrs(
        &self,
        out: &Arc<Tensor<f32>>, // [m * n_heads * head_dim]
        q: &Arc<Tensor<f32>>,   // [m * n_heads * head_dim]
        k_ptrs_dev: u64,
        v_ptrs_dev: u64,
        kv_lens_dev: u64,
        m: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        let f = self.cu_function_batch.ok_or_else(|| {
            KernelError::InvalidConfig(
                "oxide_decode_attn_batch not available in this PTX (rebuild \
                 tools/oxide-decode-attn)"
                    .into(),
            )
        })?;
        self.launch_batch_on(
            f,
            out,
            q,
            k_ptrs_dev,
            v_ptrs_dev,
            kv_lens_dev,
            m,
            n_heads,
            n_kv_heads,
            head_dim,
            scale,
        )
    }

    /// [`Self::forward_batch_d2d_ptrs`] for an f16 KV pool (K/V runs hold
    /// f16 bits).  Requires [`Self::has_batch_f16`].
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch_d2d_ptrs_f16(
        &self,
        out: &Arc<Tensor<f32>>,
        q: &Arc<Tensor<f32>>,
        k_ptrs_dev: u64,
        v_ptrs_dev: u64,
        kv_lens_dev: u64,
        m: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        let f = self.cu_function_batch_f16.ok_or_else(|| {
            KernelError::InvalidConfig(
                "oxide_decode_attn_batch_f16 not available in this PTX (rebuild \
                 tools/oxide-decode-attn)"
                    .into(),
            )
        })?;
        self.launch_batch_on(
            f,
            out,
            q,
            k_ptrs_dev,
            v_ptrs_dev,
            kv_lens_dev,
            m,
            n_heads,
            n_kv_heads,
            head_dim,
            scale,
        )
    }

    /// [`Self::forward_batch_d2d_ptrs`] for an e4m3 KV pool (K/V runs hold
    /// e4m3 bits).  Requires [`Self::has_batch_e4m3`].
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch_d2d_ptrs_e4m3(
        &self,
        out: &Arc<Tensor<f32>>,
        q: &Arc<Tensor<f32>>,
        k_ptrs_dev: u64,
        v_ptrs_dev: u64,
        kv_lens_dev: u64,
        m: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        let f = self.cu_function_batch_e4m3.ok_or_else(|| {
            KernelError::InvalidConfig(
                "oxide_decode_attn_batch_e4m3 not available in this PTX (rebuild \
                 tools/oxide-decode-attn)"
                    .into(),
            )
        })?;
        self.launch_batch_on(
            f,
            out,
            q,
            k_ptrs_dev,
            v_ptrs_dev,
            kv_lens_dev,
            m,
            n_heads,
            n_kv_heads,
            head_dim,
            scale,
        )
    }

    /// Batch decode attention for CUDA graph capture (pre-allocated device arrays).
    ///
    /// Unlike the `_ptrs` family this bakes the device-array POINTERS into
    /// the captured graph; the arrays' contents (per-request run bases and
    /// kv_lens) are updated H->D by the caller between replays.  f32 pools
    /// only (the batch graph path is gated on kv_f32).
    pub fn forward_batch_graph_d2d(
        &self,
        out: &Arc<Tensor<f32>>, // [M * n_heads * head_dim]
        q: &Arc<Tensor<f32>>,   // [M * n_heads * head_dim]
        k_ptrs_dev: u64,        // CUdeviceptr to [M x u64] K-cache pointers
        v_ptrs_dev: u64,        // CUdeviceptr to [M x u64] V-cache pointers
        kv_lens_dev: u64,       // CUdeviceptr to [M x i32] kv_len values
        m: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        let f = match self.cu_function_batch {
            Some(f) => f,
            None => {
                return Err(KernelError::InvalidConfig(
                    "oxide_decode_attn_batch not available in this PTX".into(),
                ))
            }
        };

        let kv_stride = (n_kv_heads * head_dim) as u32;

        let mut out_ptr = out.device_pointer().cu_deviceptr() as u64;
        let mut q_ptr = q.device_pointer().cu_deviceptr() as u64;
        let mut kp = k_ptrs_dev;
        let mut vp = v_ptrs_dev;
        let mut kvlp = kv_lens_dev;
        let mut bs = m as u32;
        let mut nh = n_heads as u32;
        let mut nkv = n_kv_heads as u32;
        let mut hd = head_dim as u32;
        let mut kv_str = kv_stride;
        let mut sc = scale;

        let mut params: [*mut std::ffi::c_void; 11] = [
            &mut out_ptr as *mut _ as *mut _,
            &mut q_ptr as *mut _ as *mut _,
            &mut kp as *mut _ as *mut _,
            &mut vp as *mut _ as *mut _,
            &mut kvlp as *mut _ as *mut _,
            &mut bs as *mut _ as *mut _,
            &mut nh as *mut _ as *mut _,
            &mut nkv as *mut _ as *mut _,
            &mut hd as *mut _ as *mut _,
            &mut kv_str as *mut _ as *mut _,
            &mut sc as *mut _ as *mut _,
        ];

        // kpar warp structure: smem (head_dim*(W+1) + 2*W) * 4 bytes,
        // grid (n_heads, m) -- one block per (request, head) pair.
        let w = WARPS_PER_BLOCK_KPAR as usize;
        let shared_bytes = ((head_dim * (w + 1) + 2 * w) * 4) as u32;
        let block_dim = WARPS_PER_BLOCK_KPAR * 32;
        let stream = self.stream.cu_stream();

        let rc = unsafe {
            cuda_core::sys::cuLaunchKernel(
                f,
                n_heads as u32,
                m as u32,
                1,
                block_dim,
                1,
                1,
                shared_bytes,
                stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(KernelError::InvalidConfig(format!(
                "OxideDecodeAttn::forward_batch_graph_d2d cuLaunchKernel failed: {rc}"
            )));
        }
        Ok(())
    }

    /// Elementwise SiLU(gate) * up -- fully on GPU, no PCIe traffic.
    /// `n` = batch_size * inter_pad (total elements).
    pub fn silu_mul_d2d(
        &self,
        out: &Arc<Tensor<f32>>,
        gate: &Arc<Tensor<f32>>,
        up: &Arc<Tensor<f32>>,
        n: usize,
    ) -> Result<()> {
        let name = std::ffi::CString::new("oxide_silu_mul").unwrap();
        let mut cu_fn = std::ptr::null_mut::<cuda_core::sys::CUfunc_st>();
        let rc = unsafe {
            cuda_core::sys::cuModuleGetFunction(&mut cu_fn, self.cu_module, name.as_ptr())
        };
        if rc != 0 {
            return Err(KernelError::InvalidConfig(format!(
                "OxideDecodeAttn: cuModuleGetFunction(oxide_silu_mul) failed: {rc}"
            )));
        }

        let block_dim: u32 = 256;
        let grid_dim = ((n as u32) + block_dim - 1) / block_dim;

        let mut out_ptr = out.device_pointer().cu_deviceptr() as u64;
        let mut gate_ptr = gate.device_pointer().cu_deviceptr() as u64;
        let mut up_ptr = up.device_pointer().cu_deviceptr() as u64;
        let mut n_u32 = n as u32;

        let mut params: [*mut std::ffi::c_void; 4] = [
            &mut out_ptr as *mut _ as *mut std::ffi::c_void,
            &mut gate_ptr as *mut _ as *mut std::ffi::c_void,
            &mut up_ptr as *mut _ as *mut std::ffi::c_void,
            &mut n_u32 as *mut _ as *mut std::ffi::c_void,
        ];

        let rc = unsafe {
            cuda_core::sys::cuLaunchKernel(
                cu_fn,
                grid_dim,
                1,
                1,
                block_dim,
                1,
                1,
                0,
                self.stream.cu_stream(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(KernelError::InvalidConfig(format!(
                "OxideDecodeAttn::silu_mul_d2d cuLaunchKernel failed: {rc}"
            )));
        }
        Ok(())
    }
}

impl Drop for OxideDecodeAttn {
    fn drop(&mut self) {
        unsafe { cuda_core::sys::cuModuleUnload(self.cu_module) };
    }
}
