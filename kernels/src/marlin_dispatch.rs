//! Host dispatch for the vendored Marlin kernels (#57 rung 2b).
//!
//! The device side is the committed vLLM-v0.36.0 cubin set
//! (`kernels/marlin/cubins/`, output-byte-identity-proven against vLLM's
//! own wheel on the `engine/tests/marlin-fixtures/` goldens); this module
//! is the Rust port of `marlin.cu`'s launcher (`marlin_mm`: thread-config
//! selection, the m-split loop, k-slicing, locks) plus the two repack
//! wrappers, launched through `cuModuleLoadData` — the mxf4-gemv house
//! pattern. Returns `None` on hardware the cubins reject (non-sm_120/121),
//! so callers fall back to the Q6K-requant path gracefully.
//!
//! Reduce-flag arm: (use_atomic_add=false, use_fp32_reduce=false) — the
//! classic locks-based global reduce, the arm the golden fixtures pin.
//! (vLLM's serving default is fp32_reduce=true; the association delta is
//! inside the ppl gate's band and recorded in the round notes.)

use std::collections::HashMap;
use std::ffi::CString;
use std::sync::Arc;

use cuda_core::{sys, Stream};
use cutile::api;
use cutile::prelude::DeviceOp;
use cutile::tensor::Tensor;

/// The vLLM ScalarType ids (stable constants of the pinned v0.36.0 tree,
/// verified against the committed cubins' mangled symbols).
mod scalar_ids {
    pub const FLOAT16: i64 = 1125899906910725;
    pub const BFLOAT16: i64 = 1125899906909960;
    pub const UINT4B8: i64 = 1125899907892224;
    pub const UINT4: i64 = 1125899906843648;
    pub const FLOAT4_E2M1F: i64 = 562949953487106;
    pub const FLOAT8_E4M3FN: i64 = 2814749767172868;
    pub const FLOAT8_E8M0FNU: i64 = 2814749767106568;
}

/// The weight classes the trimmed QUANT_CONFIGS cover.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarlinClass {
    /// GPTQ symmetric int4 (kU4B8 -- the -8 fused in-kernel, no zp).
    GptqSym,
    /// GPTQ asymmetric int4 (kU4 + marlin zero-points).
    GptqAsym,
    /// AWQ int4 (kU4 + awq-repacked zero-points).
    Awq,
    /// NVFP4 weight-only (kFE2M1f + e4m3-S0E5M3 scales + global scale).
    Nvfp4,
    /// MXFP4 weight-only (kFE2M1f + e8m0 scales; bf16 activations only).
    Mxfp4,
}

impl MarlinClass {
    /// (a_type, b_type, s_type, activations-are-bf16).
    fn types(self) -> (i64, i64, i64, bool) {
        match self {
            MarlinClass::GptqSym => (
                scalar_ids::FLOAT16,
                scalar_ids::UINT4B8,
                scalar_ids::FLOAT16,
                false,
            ),
            MarlinClass::GptqAsym | MarlinClass::Awq => (
                scalar_ids::FLOAT16,
                scalar_ids::UINT4,
                scalar_ids::FLOAT16,
                false,
            ),
            MarlinClass::Nvfp4 => (
                scalar_ids::FLOAT16,
                scalar_ids::FLOAT4_E2M1F,
                scalar_ids::FLOAT8_E4M3FN,
                false,
            ),
            MarlinClass::Mxfp4 => (
                scalar_ids::BFLOAT16,
                scalar_ids::FLOAT4_E2M1F,
                scalar_ids::FLOAT8_E8M0FNU,
                true,
            ),
        }
    }

    /// The cubin stem (`gen_trimmed.py`'s naming: sm80_kernel_<a>_<b>_<c>).
    fn cubin_stem(self) -> &'static str {
        match self {
            MarlinClass::GptqSym => "sm80_kernel_float16_u4b8_float16",
            MarlinClass::GptqAsym | MarlinClass::Awq => "sm80_kernel_float16_u4_float16",
            MarlinClass::Nvfp4 => "sm80_kernel_float16_fe2m1f_float16",
            MarlinClass::Mxfp4 => "sm80_kernel_bfloat16_fe2m1f_bfloat16",
        }
    }

    pub fn has_zp(self) -> bool {
        matches!(self, MarlinClass::GptqAsym | MarlinClass::Awq)
    }
}

// The committed cubins, both org targets (see kernels/marlin/README.md for
// the rebuild contract -- SASS-identical + output-golden-identical).
static CUBINS: &[(&str, &[u8])] = &[
    (
        "sm80_kernel_float16_u4b8_float16.sm_120a.cubin",
        include_bytes!("../marlin/cubins/sm80_kernel_float16_u4b8_float16.sm_120a.cubin"),
    ),
    (
        "sm80_kernel_float16_u4_float16.sm_120a.cubin",
        include_bytes!("../marlin/cubins/sm80_kernel_float16_u4_float16.sm_120a.cubin"),
    ),
    (
        "sm80_kernel_float16_fe2m1f_float16.sm_120a.cubin",
        include_bytes!("../marlin/cubins/sm80_kernel_float16_fe2m1f_float16.sm_120a.cubin"),
    ),
    (
        "sm80_kernel_bfloat16_fe2m1f_bfloat16.sm_120a.cubin",
        include_bytes!("../marlin/cubins/sm80_kernel_bfloat16_fe2m1f_bfloat16.sm_120a.cubin"),
    ),
    (
        "gptq_repack_device.sm_120a.cubin",
        include_bytes!("../marlin/cubins/gptq_repack_device.sm_120a.cubin"),
    ),
    (
        "awq_repack_device.sm_120a.cubin",
        include_bytes!("../marlin/cubins/awq_repack_device.sm_120a.cubin"),
    ),
    (
        "sm80_kernel_float16_u4b8_float16.sm_121a.cubin",
        include_bytes!("../marlin/cubins/sm80_kernel_float16_u4b8_float16.sm_121a.cubin"),
    ),
    (
        "sm80_kernel_float16_u4_float16.sm_121a.cubin",
        include_bytes!("../marlin/cubins/sm80_kernel_float16_u4_float16.sm_121a.cubin"),
    ),
    (
        "sm80_kernel_float16_fe2m1f_float16.sm_121a.cubin",
        include_bytes!("../marlin/cubins/sm80_kernel_float16_fe2m1f_float16.sm_121a.cubin"),
    ),
    (
        "sm80_kernel_bfloat16_fe2m1f_bfloat16.sm_121a.cubin",
        include_bytes!("../marlin/cubins/sm80_kernel_bfloat16_fe2m1f_bfloat16.sm_121a.cubin"),
    ),
    (
        "gptq_repack_device.sm_121a.cubin",
        include_bytes!("../marlin/cubins/gptq_repack_device.sm_121a.cubin"),
    ),
    (
        "awq_repack_device.sm_121a.cubin",
        include_bytes!("../marlin/cubins/awq_repack_device.sm_121a.cubin"),
    ),
];

/// The fixed kernel-param tail of the Marlin<...> entry signature
/// (int4 const*, int4 const*, int4*, int4*, int4 const*, int4 const*,
/// float const*, int4 const*, int, int, int, int, int*, bool, bool, bool,
/// int) after the template params.
const MANGLED_SUFFIX: &str = "EEEvPK4int4S3_PS1_S4_S3_S3_PKfS3_iiiiPibbbi";

/// The kernel-lookup key (the full template parameter tuple).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct KernelKey {
    a: i64,
    b: i64,
    c: i64,
    s: i64,
    threads: i32,
    m_blocks: i32,
    n_blocks: i32,
    k_blocks: i32,
    m8: bool,
    stages: i32,
    group_blocks: i32,
}

impl KernelKey {
    fn symbol(self) -> String {
        let m8 = if self.m8 { "Lb1" } else { "Lb0" };
        let group = if self.group_blocks < 0 {
            "Lin1".to_string()
        } else {
            format!("Li{}", self.group_blocks)
        };
        format!(
            "_ZN6marlin6MarlinILl{}ELl{}ELl{}ELl{}ELi{}ELi{}ELi{}ELi{}E{}ELi{}E{}ELb0{}",
            self.a,
            self.b,
            self.c,
            self.s,
            self.threads,
            self.m_blocks,
            self.n_blocks,
            self.k_blocks,
            m8,
            self.stages,
            group,
            MANGLED_SUFFIX
        )
    }
}

#[derive(Debug)]
pub enum MarlinError {
    Unsupported(String),
    InvalidConfig(String),
    Cuda(i32, &'static str),
}

impl std::fmt::Display for MarlinError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MarlinError::Unsupported(m) => write!(f, "marlin: unsupported ({m})"),
            MarlinError::InvalidConfig(m) => write!(f, "marlin: invalid config ({m})"),
            MarlinError::Cuda(rc, at) => write!(f, "marlin: cuda error {rc} at {at}"),
        }
    }
}

impl std::error::Error for MarlinError {}

type Result<T> = std::result::Result<T, MarlinError>;

/// `thread_config_t` (marlin.cu).
#[derive(Clone, Copy, Debug)]
struct ThreadConfig {
    thread_k: i32,
    thread_n: i32,
    num_threads: i32,
}

const SMALL_BATCH_CONFIGS: [ThreadConfig; 3] = [
    ThreadConfig {
        thread_k: 128,
        thread_n: 128,
        num_threads: 256,
    },
    ThreadConfig {
        thread_k: 64,
        thread_n: 128,
        num_threads: 128,
    },
    ThreadConfig {
        thread_k: 128,
        thread_n: 64,
        num_threads: 128,
    },
];

const LARGE_BATCH_CONFIGS: [ThreadConfig; 3] = [
    ThreadConfig {
        thread_k: 64,
        thread_n: 256,
        num_threads: 256,
    },
    ThreadConfig {
        thread_k: 64,
        thread_n: 128,
        num_threads: 128,
    },
    ThreadConfig {
        thread_k: 128,
        thread_n: 64,
        num_threads: 128,
    },
];

const MIN_THREAD_N: i32 = 64;
const MIN_THREAD_K: i32 = 64;

fn div_ceil(a: i32, b: i32) -> i32 {
    (a + b - 1) / b
}

/// `get_scales_cache_size` (marlin.cu).
fn scales_cache_size(cfg: &ThreadConfig, group_size: i32, stages: i32) -> i32 {
    let tb_groups = if group_size == -1 {
        1
    } else {
        div_ceil(cfg.thread_k, group_size)
    };
    let tb_scales = tb_groups * cfg.thread_n * 2;
    tb_scales * stages
}

/// `get_kernel_cache_size` (marlin.cu) -- the shared-memory budget.
#[allow(clippy::too_many_arguments)]
fn kernel_cache_size(
    cfg: &ThreadConfig,
    thread_m_blocks: i32,
    num_bits: i32,
    group_size: i32,
    has_zp: bool,
    stages: i32,
) -> i32 {
    let pack_factor = 32 / num_bits;
    let tb_k = cfg.thread_k;
    let tb_n = cfg.thread_n;
    let tb_m = thread_m_blocks * 16;
    let sh_a_size = stages * (tb_m * tb_k) * 2;
    let sh_b_size = stages * (tb_k * tb_n / pack_factor) * 4;
    let sh_red_size = tb_m * (tb_n + 8) * 2;
    let sh_bias_size = tb_n * 2;
    let tmp_size = (if sh_b_size > sh_red_size {
        sh_red_size
    } else {
        sh_b_size
    }) + sh_bias_size;
    let tmp_size = std::cmp::max(std::cmp::max(sh_b_size, sh_red_size), tmp_size);
    let sh_s_size = scales_cache_size(cfg, group_size, stages);
    let mut sh_zp_size = 0;
    if has_zp {
        if num_bits == 4 {
            sh_zp_size = sh_s_size / 4;
        } else if num_bits == 8 {
            sh_zp_size = sh_s_size / 2;
        }
    }
    tmp_size + sh_a_size + sh_s_size + sh_zp_size
}

/// `is_valid_config` (marlin.cu).
#[allow(clippy::too_many_arguments)]
fn is_valid_config(
    cfg: &ThreadConfig,
    thread_m_blocks: i32,
    prob_m: i32,
    prob_n: i32,
    prob_k: i32,
    num_bits: i32,
    group_size: i32,
    has_zp: bool,
    stages: i32,
    max_shared_mem: i32,
) -> bool {
    if cfg.thread_k == -1 || cfg.thread_n == -1 || cfg.num_threads == -1 {
        return false;
    }
    if prob_k % cfg.thread_k != 0 || prob_n % cfg.thread_n != 0 {
        return false;
    }
    if cfg.thread_n < MIN_THREAD_N || cfg.thread_k < MIN_THREAD_K {
        return false;
    }
    if cfg.num_threads < 128 {
        return false;
    }
    let cache_size = kernel_cache_size(cfg, thread_m_blocks, num_bits, group_size, has_zp, stages);
    cache_size <= max_shared_mem
}

/// The loaded kernel set for one device + stream.
pub struct MarlinKernels {
    modules: HashMap<String, sys::CUmodule>,
    fn_cache: std::sync::Mutex<HashMap<KernelKey, sys::CUfunction>>,
    repack_fns: HashMap<&'static str, sys::CUfunction>,
    sm_count: i32,
    max_shared: i32,
    arch: &'static str,
    /// persistent locks (the kernel resets them after each call -- ordered
    /// calls on one stream reuse the buffer; vLLM's workspace contract)
    locks: Arc<Tensor<i32>>,
    /// persistent device slot for the fp4 global scale (4 bytes; written
    /// per call -- a 4-byte H2D beats a per-call allocation)
    gs: Arc<Tensor<f32>>,
    /// the PTX f16->f32 cast kernel (the cutile twin has a latent DSL bug
    /// on its first-ever execution path; this is the transparent fix).
    cast_f16_f32: sys::CUfunction,
    cast_f32_f16: sys::CUfunction,
    cast_mod: sys::CUmodule,
    stream: Arc<Stream>,
}

impl MarlinKernels {
    /// Try to load the cubins for this device. `None` when the device is
    /// neither sm_120 nor sm_121 (the cubins refuse; callers fall back).
    pub fn try_load(stream: Arc<Stream>) -> Option<Self> {
        let mut major = 0i32;
        let mut minor = 0i32;
        unsafe {
            use sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR as MAJ;
            use sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR as MIN;
            sys::cuDeviceGetAttribute(&mut major, MAJ, 0);
            sys::cuDeviceGetAttribute(&mut minor, MIN, 0);
        }
        let arch: &'static str = match (major, minor) {
            (12, 0) => "sm_120a",
            (12, 1) => "sm_121a",
            _ => {
                eprintln!(
                    "[marlin] device compute capability {major}.{minor} is not sm_120/sm_121 \
                     -- the vendored cubins do not load"
                );
                return None;
            }
        };
        let mut modules = HashMap::new();
        for (name, bytes) in CUBINS {
            // only this arch's cubins load
            if !name.ends_with(&format!("{arch}.cubin")) {
                continue;
            }
            let stem = name.trim_end_matches(&format!(".{arch}.cubin"));
            let mut module = std::mem::MaybeUninit::uninit();
            let rc = unsafe {
                sys::cuModuleLoadData(
                    module.as_mut_ptr(),
                    bytes.as_ptr() as *const std::ffi::c_void,
                )
            };
            if rc != 0 {
                eprintln!("[marlin] cuModuleLoadData({name}) failed rc={rc}");
                continue;
            }
            modules.insert(stem.to_string(), unsafe { module.assume_init() });
        }
        if modules.is_empty() {
            return None;
        }
        let mut sm_count = 0i32;
        let mut max_shared = 0i32;
        unsafe {
            use sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN as MSM;
            use sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT as SMS;
            sys::cuDeviceGetAttribute(&mut sm_count, SMS, 0);
            sys::cuDeviceGetAttribute(&mut max_shared, MSM, 0);
        }
        // the persistent locks buffer (the kernel resets it after each
        // call -- ordered calls on one stream reuse it)
        let locks: Arc<Tensor<i32>> = api::zeros(&[sm_count as usize])
            .sync_on(&stream)
            .map_err(|e| {
                eprintln!("[marlin] locks alloc failed: {e}");
                e
            })
            .ok()?
            .into();
        let gs: Arc<Tensor<f32>> = api::zeros(&[1usize])
            .sync_on(&stream)
            .map_err(|e| {
                eprintln!("[marlin] gs slot alloc failed: {e}");
                e
            })
            .ok()?
            .into();
        // the PTX f16->f32 cast
        let cast_ptx = CString::new(crate::marlin_cast_ptx::PTX).unwrap_or_default();
        let mut cast_mod = std::mem::MaybeUninit::uninit();
        let mut cast_f16_f32: sys::CUfunction = std::ptr::null_mut();
        let mut cast_f32_f16: sys::CUfunction = std::ptr::null_mut();
        let rc = unsafe {
            sys::cuModuleLoadData(
                cast_mod.as_mut_ptr(),
                cast_ptx.as_ptr() as *const std::ffi::c_void,
            )
        };
        let cast_mod: sys::CUmodule = if rc == 0 {
            let cm = unsafe { cast_mod.assume_init() };
            let name = CString::new(crate::marlin_cast_ptx::ENTRY).unwrap_or_default();
            let mut func = std::mem::MaybeUninit::uninit();
            let frc = unsafe { sys::cuModuleGetFunction(func.as_mut_ptr(), cm, name.as_ptr()) };
            if frc == 0 {
                cast_f16_f32 = unsafe { func.assume_init() };
                let name2 = CString::new(crate::marlin_cast_ptx::ENTRY_F32_F16).unwrap_or_default();
                let mut func2 = std::mem::MaybeUninit::uninit();
                let frc2 =
                    unsafe { sys::cuModuleGetFunction(func2.as_mut_ptr(), cm, name2.as_ptr()) };
                if frc2 == 0 {
                    cast_f32_f16 = unsafe { func2.assume_init() };
                } else {
                    eprintln!("[marlin] cast f32->f16 symbol missing rc={frc2}");
                }
                cm
            } else {
                eprintln!("[marlin] cast symbol missing rc={frc}");
                unsafe { sys::cuModuleUnload(cm) };
                std::ptr::null_mut()
            }
        } else {
            eprintln!("[marlin] cast PTX load failed rc={rc}");
            std::ptr::null_mut()
        };
        let mut repack_fns = HashMap::new();
        for (stem, sym) in [
            ("gptq_repack_device", "gptq_marlin_repack_kernel"),
            ("awq_repack_device", "awq_marlin_repack_kernel"),
        ] {
            let mangled = format!("_ZN6marlin{}{sym}ILi256ELi4EEEvPKjPjii", sym.len());
            if let Some(&module) = modules.get(stem) {
                let cstr = CString::new(mangled.clone()).unwrap_or_default();
                let mut func = std::mem::MaybeUninit::uninit();
                let rc =
                    unsafe { sys::cuModuleGetFunction(func.as_mut_ptr(), module, cstr.as_ptr()) };
                if rc == 0 {
                    repack_fns.insert(
                        match sym {
                            "gptq_marlin_repack_kernel" => "gptq",
                            _ => "awq",
                        },
                        unsafe { func.assume_init() },
                    );
                } else {
                    eprintln!("[marlin] repack symbol {mangled} missing rc={rc}");
                }
            }
        }
        Some(Self {
            modules,
            fn_cache: std::sync::Mutex::new(HashMap::new()),
            repack_fns,
            sm_count: sm_count.max(1),
            max_shared,
            arch,
            locks,
            gs,
            cast_f16_f32,
            cast_f32_f16,
            cast_mod,
            stream,
        })
    }

    pub fn arch(&self) -> &'static str {
        self.arch
    }

    /// The stream this kernel set launches on.
    pub fn stream(&self) -> &Arc<Stream> {
        &self.stream
    }

    /// f32 -> f16 element cast on-stream (the PTX kernel; `n` EVEN; the
    /// EXACT-n contract replaces the cutile cast's CAST_B-padding
    /// requirement -- the 257x4864 down_proj activation tripped it).
    pub fn cast_f32_to_f16(
        &self,
        src: &Arc<Tensor<f32>>,
        dst: &Arc<Tensor<half::f16>>,
        m: usize,
        k: usize,
        src_stride: usize,
    ) -> Result<()> {
        if k % 2 != 0 {
            return Err(MarlinError::InvalidConfig(format!(
                "cast_f32_to_f16: odd k={k}"
            )));
        }
        if self.cast_f32_f16.is_null() {
            return Err(MarlinError::Unsupported(
                "cast f32->f16 kernel not loaded".into(),
            ));
        }
        let row_pairs = (k / 2) as u32;
        let nrows = m as u32;
        let stride = src_stride as u32;
        let total = row_pairs * nrows;
        let grid = total.div_ceil(256).max(1);
        let mut p_src = src.device_pointer().cu_deviceptr() as u64;
        let mut p_dst = dst.device_pointer().cu_deviceptr() as u64;
        let mut p_rp = row_pairs;
        let mut p_nr = nrows;
        let mut p_st = stride;
        let mut params: [*mut std::ffi::c_void; 5] = [
            &mut p_src as *mut _ as *mut std::ffi::c_void,
            &mut p_dst as *mut _ as *mut std::ffi::c_void,
            &mut p_rp as *mut _ as *mut std::ffi::c_void,
            &mut p_nr as *mut _ as *mut std::ffi::c_void,
            &mut p_st as *mut _ as *mut std::ffi::c_void,
        ];
        let rc = unsafe {
            sys::cuLaunchKernel(
                self.cast_f32_f16,
                grid,
                1,
                1,
                256,
                1,
                1,
                0,
                self.stream.cu_stream(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(MarlinError::Cuda(rc as i32, "cast f32->f16 launch"));
        }
        Ok(())
    }

    /// f16 -> f32 element cast on-stream (the PTX kernel; `n` must be
    /// EVEN -- the kernel converts two elements per thread).
    pub fn cast_f16_to_f32(
        &self,
        src: &Arc<Tensor<half::f16>>,
        dst: &Arc<Tensor<f32>>,
        n: usize,
    ) -> Result<()> {
        if n % 2 != 0 {
            return Err(MarlinError::InvalidConfig(format!(
                "cast_f16_to_f32: odd n={n}"
            )));
        }
        if self.cast_f16_f32.is_null() {
            return Err(MarlinError::Unsupported("cast kernel not loaded".into()));
        }
        let npairs = (n / 2) as u32;
        let grid = npairs.div_ceil(256).max(1);
        let mut p_src = src.device_pointer().cu_deviceptr() as u64;
        let mut p_dst = dst.device_pointer().cu_deviceptr() as u64;
        let mut p_n = npairs;
        let mut params: [*mut std::ffi::c_void; 3] = [
            &mut p_src as *mut _ as *mut std::ffi::c_void,
            &mut p_dst as *mut _ as *mut std::ffi::c_void,
            &mut p_n as *mut _ as *mut std::ffi::c_void,
        ];
        let rc = unsafe {
            sys::cuLaunchKernel(
                self.cast_f16_f32,
                grid,
                1,
                1,
                256,
                1,
                1,
                0,
                self.stream.cu_stream(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(MarlinError::Cuda(rc as i32, "cast f16->f32 launch"));
        }
        Ok(())
    }

    fn kernel(&self, key: KernelKey) -> Result<sys::CUfunction> {
        {
            let cache = self.fn_cache.lock().unwrap();
            if let Some(&f) = cache.get(&key) {
                return Ok(f);
            }
        }
        // class lookup by the type tuple for the cubin stem
        let stem = match (key.a, key.b, key.c, key.s) {
            (a, b, c, s)
                if (a, b, c, s)
                    == (
                        scalar_ids::FLOAT16,
                        scalar_ids::UINT4B8,
                        scalar_ids::FLOAT16,
                        scalar_ids::FLOAT16,
                    ) =>
            {
                MarlinClass::GptqSym.cubin_stem()
            }
            (a, b, c, s)
                if (a, b, c, s)
                    == (
                        scalar_ids::FLOAT16,
                        scalar_ids::UINT4,
                        scalar_ids::FLOAT16,
                        scalar_ids::FLOAT16,
                    ) =>
            {
                MarlinClass::GptqAsym.cubin_stem()
            }
            (a, b, c, s)
                if (a, b, c, s)
                    == (
                        scalar_ids::FLOAT16,
                        scalar_ids::FLOAT4_E2M1F,
                        scalar_ids::FLOAT16,
                        scalar_ids::FLOAT8_E4M3FN,
                    ) =>
            {
                MarlinClass::Nvfp4.cubin_stem()
            }
            (a, b, c, s)
                if (a, b, c, s)
                    == (
                        scalar_ids::BFLOAT16,
                        scalar_ids::FLOAT4_E2M1F,
                        scalar_ids::BFLOAT16,
                        scalar_ids::FLOAT8_E8M0FNU,
                    ) =>
            {
                MarlinClass::Mxfp4.cubin_stem()
            }
            _ => {
                return Err(MarlinError::Unsupported(format!(
                    "no cubin for types ({}, {}, {}, {})",
                    key.a, key.b, key.c, key.s
                )))
            }
        };
        let module = *self
            .modules
            .get(stem)
            .ok_or_else(|| MarlinError::Unsupported(format!("cubin {stem} not loaded")))?;
        let sym = CString::new(key.symbol()).unwrap_or_default();
        let mut func = std::mem::MaybeUninit::uninit();
        let rc = unsafe { sys::cuModuleGetFunction(func.as_mut_ptr(), module, sym.as_ptr()) };
        if rc != 0 {
            return Err(MarlinError::Unsupported(format!(
                "kernel {} missing rc={rc}",
                key.symbol()
            )));
        }
        let func = unsafe { func.assume_init() };
        self.fn_cache.lock().unwrap().insert(key, func);
        Ok(func)
    }

    /// `determine_exec_config` (marlin.cu) + the {128,64,128} small-grid
    /// override, ported faithfully.
    #[allow(clippy::too_many_arguments)]
    fn determine_exec_config(
        &self,
        key_type: (i64, i64, i64, i64),
        thread_m_blocks: i32,
        m_block_size_8: bool,
        prob_m: i32,
        prob_n: i32,
        prob_k: i32,
        num_bits: i32,
        group_size: i32,
        has_zp: bool,
        stages: i32,
    ) -> Result<ThreadConfig> {
        let configs: &[ThreadConfig] = if thread_m_blocks > 1 {
            &LARGE_BATCH_CONFIGS
        } else {
            &SMALL_BATCH_CONFIGS
        };
        let group_blocks = if group_size == -1 {
            -1
        } else {
            group_size / 16
        };
        let mut chosen: Option<ThreadConfig> = None;
        for cfg in configs {
            if !is_valid_config(
                cfg,
                thread_m_blocks,
                prob_m,
                prob_n,
                prob_k,
                num_bits,
                group_size,
                has_zp,
                stages,
                self.max_shared - 512,
            ) {
                continue;
            }
            let key = KernelKey {
                a: key_type.0,
                b: key_type.1,
                c: key_type.2,
                s: key_type.3,
                threads: cfg.num_threads,
                m_blocks: thread_m_blocks,
                n_blocks: cfg.thread_n / 16,
                k_blocks: cfg.thread_k / 16,
                m8: m_block_size_8,
                stages,
                group_blocks,
            };
            match self.kernel(key) {
                Ok(_) => {
                    chosen = Some(*cfg);
                    break;
                }
                Err(e) => {
                    if std::env::var("TEMPURA_MARLIN_DEBUG").is_ok() {
                        eprintln!(
                            "[marlin] cfg ({}, {}) rejected: {e}",
                            cfg.thread_k, cfg.thread_n
                        );
                    }
                }
            }
        }
        let mut cfg = match chosen {
            Some(c) => c,
            None => {
                return Err(MarlinError::InvalidConfig(format!(
                    "no valid thread config for MNK=({prob_m},{prob_n},{prob_k}) g={group_size}"
                )))
            }
        };
        // the small-grid override (marlin.cu: prefer 128x64x128 when the
        // grid would underfill the SMs)
        if cfg.thread_n != -1
            && (prob_n / cfg.thread_n) * div_ceil(prob_m, thread_m_blocks * 16) * 4 <= self.sm_count
            && is_valid_config(
                &ThreadConfig {
                    thread_k: 128,
                    thread_n: 64,
                    num_threads: 128,
                },
                thread_m_blocks,
                prob_m,
                prob_n,
                prob_k,
                num_bits,
                group_size,
                has_zp,
                stages,
                self.max_shared,
            )
        {
            cfg = ThreadConfig {
                thread_k: 128,
                thread_n: 64,
                num_threads: 128,
            };
        }
        Ok(cfg)
    }

    /// The marlin_gemm entry (the `marlin_mm` port). Activations `a` are
    /// f16 (or bf16 for Mxfp4) BITS [m, k] row-major with 16-byte-aligned
    /// rows (`lda % 8 == 0`); `b_q` is the repacked weight; `s` the staged
    /// scales (u16 bits for int4, e4m3/e8m0 bytes for fp4); `zp` the
    /// staged zero-points; `global_scale` the folded f32 scalar; `c_out`
    /// the [m, n] output (f16/bf16 bits).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm(
        &self,
        class: MarlinClass,
        a: &Arc<Tensor<u16>>,
        b_q: &Arc<Tensor<u32>>,
        s: &Arc<Tensor<u8>>,
        zp: Option<&Arc<Tensor<u32>>>,
        global_scale: Option<f32>,
        c_out: &Arc<Tensor<u16>>,
        m: usize,
        n: usize,
        k: usize,
        group_size: i32,
    ) -> Result<()> {
        if m == 0 || n == 0 || k == 0 {
            return Err(MarlinError::InvalidConfig("zero MNK".into()));
        }
        let (a_t, b_t, c_t, s_t, _bf16) = {
            let (a, b, sc, bf) = class.types();
            (a, b, a, sc, bf)
        };
        let num_bits: i32 = match class {
            MarlinClass::GptqSym | MarlinClass::GptqAsym | MarlinClass::Awq => 4,
            MarlinClass::Nvfp4 | MarlinClass::Mxfp4 => 4,
        };
        let has_zp = class.has_zp();
        let group_blocks = if group_size == -1 {
            -1
        } else {
            group_size / 16
        };
        if group_blocks > 0 && (k as i32) % group_blocks != 0 {
            return Err(MarlinError::InvalidConfig(format!(
                "k={k} not divisible by group_blocks={group_blocks}"
            )));
        }
        let stages: i32 = 4; // sm_120/121: the sm80 4-stage pipeline
        let cu_stream = self.stream.cu_stream();
        let mut a_ptr = a.device_pointer().cu_deviceptr() as u64;
        let b_ptr = b_q.device_pointer().cu_deviceptr() as u64;
        let s_ptr = s.device_pointer().cu_deviceptr() as u64;
        let zp_ptr = zp
            .map(|z| z.device_pointer().cu_deviceptr() as u64)
            .unwrap_or(0);
        let c_ptr = c_out.device_pointer().cu_deviceptr() as u64;
        // the optional global scale goes through the persistent slot
        if let Some(gs) = global_scale {
            let rc = unsafe {
                cuda_core::memory::memcpy_htod_sync::<f32>(
                    self.gs.device_pointer().cu_deviceptr(),
                    &gs as *const f32,
                    4,
                )
            };
            if rc.is_err() {
                return Err(MarlinError::Cuda(1, "global scale H2D"));
            }
        }
        let max_shared_new = self.max_shared;
        let mut rest_m = m as i32;
        let max_par: i32 = if n as i32 <= 4096 { 16 * 8 } else { 16 };
        let mut max_thread_m_blocks: i32 = 4;
        let mut c_off = 0usize;
        while rest_m > 0 {
            let mut par_count = rest_m / (max_thread_m_blocks * 16);
            if par_count > max_par {
                par_count = max_par;
            }
            let prob_m_split = if par_count > 0 {
                par_count * (max_thread_m_blocks * 16)
            } else {
                rest_m
            };
            let thread_m_blocks = std::cmp::min(div_ceil(prob_m_split, 16), max_thread_m_blocks);
            let m_block_size_8 = prob_m_split <= 8;
            let cfg = match self.determine_exec_config(
                (a_t, b_t, c_t, s_t),
                thread_m_blocks,
                m_block_size_8,
                prob_m_split,
                n as i32,
                k as i32,
                num_bits,
                group_size,
                has_zp,
                stages,
            ) {
                Ok(c) => c,
                Err(e) => {
                    // marlin.cu's retry: reduce max_thread_m_blocks and re-
                    // split the same rest_m (the prob_m_split recomputes)
                    if max_thread_m_blocks > 1 {
                        max_thread_m_blocks -= 1;
                        continue;
                    }
                    return Err(e);
                }
            };
            let thread_k = cfg.thread_k;
            let thread_n = cfg.thread_n;
            let num_threads = cfg.num_threads;
            let key = KernelKey {
                a: a_t,
                b: b_t,
                c: c_t,
                s: s_t,
                threads: num_threads,
                m_blocks: thread_m_blocks,
                n_blocks: thread_n / 16,
                k_blocks: thread_k / 16,
                m8: m_block_size_8,
                stages,
                group_blocks,
            };
            let func = self.kernel(key)?;
            unsafe {
                sys::cuFuncSetAttribute(
                    func,
                    sys::CUfunction_attribute_enum_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    max_shared_new,
                );
            }
            // marshal the params (MARLIN_KERNEL_PARAMS order)
            let mut p_a = a_ptr;
            let mut p_b = b_ptr;
            let mut p_c = c_ptr + (c_off * n * 2) as u64;
            let p_ct: u64 = 0;
            let p_bias: u64 = 0;
            let mut p_s = s_ptr;
            let p_gs = if global_scale.is_some() {
                self.gs.device_pointer().cu_deviceptr() as u64
            } else {
                0
            };
            let mut p_zp = zp_ptr;
            let mut pm = prob_m_split;
            let pn = n as i32;
            let pk = k as i32;
            let lda = k as i32;
            let mut p_locks = self.locks.device_pointer().cu_deviceptr() as u64;
            let has_bias = false;
            let use_atomic_add = false;
            let use_fp32_reduce = false;
            let msh = max_shared_new;
            let mut params: [*mut std::ffi::c_void; 17] = [
                &mut p_a as *mut _ as *mut std::ffi::c_void,
                &mut p_b as *mut _ as *mut std::ffi::c_void,
                &mut p_c as *mut _ as *mut std::ffi::c_void,
                &p_ct as *const _ as *mut std::ffi::c_void,
                &p_bias as *const _ as *mut std::ffi::c_void,
                &mut p_s as *mut _ as *mut std::ffi::c_void,
                &p_gs as *const _ as *mut std::ffi::c_void,
                &mut p_zp as *mut _ as *mut std::ffi::c_void,
                &mut pm as *mut _ as *mut std::ffi::c_void,
                &pn as *const i32 as *mut std::ffi::c_void,
                &pk as *const i32 as *mut std::ffi::c_void,
                &lda as *const i32 as *mut std::ffi::c_void,
                &mut p_locks as *mut _ as *mut std::ffi::c_void,
                &has_bias as *const bool as *mut std::ffi::c_void,
                &use_atomic_add as *const bool as *mut std::ffi::c_void,
                &use_fp32_reduce as *const bool as *mut std::ffi::c_void,
                &msh as *const i32 as *mut std::ffi::c_void,
            ];
            let rc = unsafe {
                sys::cuLaunchKernel(
                    func,
                    self.sm_count as u32,
                    1,
                    1,
                    num_threads as u32,
                    1,
                    1,
                    max_shared_new as u32,
                    cu_stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            };
            if rc != 0 {
                return Err(MarlinError::Cuda(rc as i32, "marlin gemm launch"));
            }
            a_ptr += ((prob_m_split as usize) * (k as usize) * 2) as u64;
            c_off += prob_m_split as usize;
            rest_m -= prob_m_split;
        }
        Ok(())
    }

    /// The GPTQ repack (the vendored `gptq_marlin_repack_kernel<256,4>`):
    /// `qweight` [k/8, n] int32 on device -> the marlin B [k/16, n*2] int32.
    pub fn gptq_repack(
        &self,
        qweight: &Arc<Tensor<u32>>,
        k: usize,
        n: usize,
    ) -> Result<Arc<Tensor<u32>>> {
        self.repack("gptq", qweight, k, n)
    }

    /// The AWQ repack (the vendored `awq_marlin_repack_kernel<256,4>`):
    /// `qweight` [k/8, n] int32 (the uint8-pair view) -> marlin B.
    pub fn awq_repack(
        &self,
        qweight: &Arc<Tensor<u32>>,
        k: usize,
        n: usize,
    ) -> Result<Arc<Tensor<u32>>> {
        self.repack("awq", qweight, k, n)
    }

    fn repack(
        &self,
        which: &'static str,
        qweight: &Arc<Tensor<u32>>,
        k: usize,
        n: usize,
    ) -> Result<Arc<Tensor<u32>>> {
        if k % 16 != 0 || n % 16 != 0 {
            return Err(MarlinError::InvalidConfig(format!(
                "repack {which}: k={k} n={n} not 16-divisible"
            )));
        }
        let func = *self
            .repack_fns
            .get(which)
            .ok_or_else(|| MarlinError::Unsupported(format!("{which} repack not loaded")))?;
        let out_len = (k / 16) * (n * 2);
        // house-allocated output tensor (zero-init, stream-ordered; the
        // repack fills every byte)
        let out: Arc<Tensor<u32>> = api::zeros(&[out_len])
            .sync_on(&self.stream)
            .map_err(|e| MarlinError::InvalidConfig(e.to_string()))?
            .into();
        let mut p_in = qweight.device_pointer().cu_deviceptr() as u64;
        let mut p_out = out.device_pointer().cu_deviceptr() as u64;
        let mut sk = k as i32;
        let mut sn = n as i32;
        let mut params: [*mut std::ffi::c_void; 4] = [
            &mut p_in as *mut _ as *mut std::ffi::c_void,
            &mut p_out as *mut _ as *mut std::ffi::c_void,
            &mut sk as *mut _ as *mut std::ffi::c_void,
            &mut sn as *mut _ as *mut std::ffi::c_void,
        ];
        unsafe {
            sys::cuFuncSetAttribute(
                func,
                sys::CUfunction_attribute_enum_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                self.max_shared,
            );
        }
        let cu_stream = self.stream.cu_stream();
        let rc = unsafe {
            sys::cuLaunchKernel(
                func,
                self.sm_count as u32,
                1,
                1,
                256,
                1,
                1,
                self.max_shared as u32,
                cu_stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(MarlinError::Cuda(rc as i32, "repack launch"));
        }
        Ok(out)
    }
}

impl Drop for MarlinKernels {
    fn drop(&mut self) {
        for (_, m) in self.modules.drain() {
            unsafe { sys::cuModuleUnload(m) };
        }
        if !self.cast_mod.is_null() {
            unsafe { sys::cuModuleUnload(self.cast_mod) };
        }
        // locks + gs are Arc<Tensor>s -- the house allocator frees them
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The mangling is pinned against symbols verified in the committed
    /// cubins (the golden probe is the end-to-end pin).
    #[test]
    fn symbol_format() {
        let key = KernelKey {
            a: scalar_ids::FLOAT16,
            b: scalar_ids::UINT4B8,
            c: scalar_ids::FLOAT16,
            s: scalar_ids::FLOAT16,
            threads: 128,
            m_blocks: 1,
            n_blocks: 4,
            k_blocks: 8,
            m8: true,
            stages: 4,
            group_blocks: 8,
        };
        assert_eq!(
            key.symbol(),
            "_ZN6marlin6MarlinILl1125899906910725ELl1125899907892224ELl1125899906910725ELl1125899906910725ELi128ELi1ELi4ELi8ELb1ELi4ELi8ELb0EEEvPK4int4S3_PS1_S4_S3_S3_PKfS3_iiiiPibbbi"
        );
    }
}
