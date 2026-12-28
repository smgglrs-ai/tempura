use crate::gpu_capabilities::{GpuCapabilities, KernelVariant};
use crate::q4k_batch_sm120_ptx;
use crate::q4k_fused_silu_v4_ptx;
use crate::q4k_gemv_v4_ptx;
use crate::q4k_mma128_batch_sm120_ptx;
use crate::q4k_mma128w_batch_sm120_ptx;
use crate::q4k_mma_batch_sm120_ptx;
use crate::q4k_mmq_batch_sm120_ptx;
use crate::q4k_streamk_batch_sm120_ptx;
/// Host-side wrapper for the oxide-compiled Q4_K GEMV kernel.
///
/// The kernel is compiled with `cargo oxide build` from `tools/oxide-gemv-q4k/`.
/// `build.rs` extracts the embedded PTX from the compiled binary and writes
/// it to `$OUT_DIR/oxide_q4k_gemv.ptx`. This module embeds that PTX at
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
/// ## PTX parameter layout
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
use crate::{KernelError, Result};
use cuda_core::sys::{CUfunction, CUmodule};
use cuda_core::{launch_kernel, Stream};
use cutile::{api, prelude::DeviceOp, tensor::Tensor};
use std::ffi::{c_void, CString};
use std::sync::Arc;

/// The PTX source compiled by `cargo oxide build tools/oxide-gemv-q4k`.
#[cfg(feature = "oxide-gemv")]
static OXIDE_Q4K_PTX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oxide_q4k_gemv.ptx"));

/// Slot-count cap for the grouped kpar8_moe kernels: the kernels are
/// grid (n_slots, n) with per-CTA-uniform slot reads and no per-slot
/// shared state, so any count launches correctly; the cap is a host-side
/// sanity bound (decode n_used <= 16; the qwen4 prefill arm reaches
/// m * n_used = 512 * 8 = 4096).
pub const MAX_MOE_SLOTS: usize = 16384;

const KERNEL_ENTRY: &str = "q4k_gemv_dp4a_base";
const KERNEL_BATCH: &str = "q4k_gemv_dp4a_base_batch";
const KERNEL_COLOCATED: &str = "q4k_gemm_colocated";
const KERNEL_SMEM: &str = "q4k_gemm_smem";
const KERNEL_Q8_QUANTIZE: &str = "quantize_q8_1";
const KERNEL_Q8_GEMV: &str = "q4k_gemv_decode_q8";
const KERNEL_Q8_GEMV_V2: &str = "q4k_gemv_dp4a_q8_v2";
const KERNEL_Q8_GEMV_V3: &str = "q4k_gemv_dp4a_q8";
const KERNEL_Q8_GEMV_V3R: &str = "q4k_gemv_dp4a_q8_raw"; // raw GGUF 36-u32 format
const KERNEL_Q8_GEMV_V3_KPAR: &str = "q4k_gemv_dp4a_kpar8"; // 8 warps/block for Q/O proj
const KERNEL_FUSED_SILU: &str = "q4k_fused_silu_dp4a"; // fused gate+up+SiLU
const WARPS_PER_BLOCK: u32 = 4;
/// Q8_1 blocks covered by ONE 128-thread CTA of the oxide `quantize_q8_1`
/// (the PRODUCTION 8-lane form, lean-swap8): each thread owns one
/// 4-element quartet (the global index maps exactly: gid = blk*8 + s), so
/// a warp covers 4 blocks and a 4-warp CTA covers 16. EVERY
/// `quantize_q8_1` launch site MUST use this as its grid divisor — the
/// 2026-12-28 GB10 window bisect (#23) traced the m>16 whole-window false
/// alarm to two grid geometries silently coexisting: this blocks/16
/// formula at `quantize_q8_1_window`, and blocks/4 relics of the retired
/// 32-lane kernel at the batch sites. Over-launch is benign (guarded
/// threads exit at `gid/8 < ceil(k/32)`) but under-launch corrupts
/// silently — one formula everywhere, plus the try_load geometry probe,
/// is what closes the class.
const Q8_BLOCKS_PER_CTA: usize = WARPS_PER_BLOCK as usize * 4;
const BLOCK_DIM: u32 = WARPS_PER_BLOCK * 32; // 128
const WARPS_PER_BLOCK_KPAR: u32 = 8;
const BLOCK_DIM_KPAR: u32 = WARPS_PER_BLOCK_KPAR * 32; // 256

/// Launches the oxide-compiled Q4_K GEMV kernel for M=1 decode.
pub struct OxideQ4kGemv {
    cu_module: CUmodule,
    cu_function: CUfunction,
    /// Optional Q8_1 quantize kernel (present after `cargo oxide build` with new kernels).
    cu_q8_quantize: Option<CUfunction>,
    /// Optional Q4K+Q8_1 GEMV kernel (mini-warp only, no K-parallelism).
    cu_q8_gemv: Option<CUfunction>,
    /// Optional Q4K+Q8_1 GEMV dp4a_kpar4 kernel (K-parallelism + mini-warp dp4a combined).
    cu_q8_dp4a_kpar4: Option<CUfunction>,
    /// Optional Q4K+Q8_1 GEMV dp4a kernel (VDR=2 double-block K-loop).
    cu_q8_dp4a: Option<CUfunction>,
    /// Optional Q4K+Q8_1 GEMV dp4a_raw kernel (dp4a + raw GGUF 36-u32 format, 14% less DRAM).
    cu_q8_dp4a_raw: Option<CUfunction>,
    /// Optional Q4K+Q8_1 GEMV dp4a_kpar8 kernel (8 warps/block -> 100% SM occupancy for large N).
    cu_q8_dp4a_kpar8: Option<CUfunction>,
    /// Optional batched Q4K GEMV: grid=(N,M,1), L2-shared weight blocks.
    cu_batch_gemv: Option<CUfunction>,
    /// Optional colocated GEMM: all M rows in one block, L2 broadcast for weights.
    cu_colocated: Option<CUfunction>,
    /// Optional smem-tiled GEMM: row-0 loads weights into smem, all M rows compute from smem.
    cu_smem: Option<CUfunction>,
    /// Optional fused gate+up GEMV with inline SiLU: single launch for both FFN projections.
    cu_fused_silu: Option<CUfunction>,
    /// Optional sm_120-native kpar kernel (native 36-u32 GGUF format).
    /// Loaded from a SEPARATE CUDA module (hand-written PTX, not the oxide binary).
    cu_sm120_module: Option<CUmodule>,
    cu_sm120_dp4a_kpar8: Option<CUfunction>,
    /// Optional sm_120-native fused gate+up+SiLU kernel (hand-written PTX).
    /// Faster than oxide sm_80 fused silu: direct Blackwell codegen, no JIT overhead.
    cu_sm120_fused_module: Option<CUmodule>,
    cu_sm120_fused_silu: Option<CUfunction>,
    /// Optional sm_120-native batch GEMV kernel (hand-written PTX, static smem only).
    /// Replaces the oxide sm_80 batch kernels that crash on Blackwell (error 719).
    cu_sm120_batch_module: Option<CUmodule>,
    cu_sm120_batch: Option<CUfunction>,
    /// Optional sm_120 INT8 tensor-core batch GEMM (mma.sync.aligned.m16n8k32).
    /// Uses ~4000 TOPS INT8 tensor cores vs ~840 TOPS dp4a SIMD.
    /// Grid (N/8, 1, 1), Block (32, 1, 1). Requires sm_120 + uses_raw_gguf.
    cu_mma_batch_module: Option<CUmodule>,
    cu_mma_batch: Option<CUfunction>,
    cu_mma128_batch_module: Option<CUmodule>,
    cu_mma128_batch: Option<CUfunction>,
    cu_mma128w_batch_module: Option<CUmodule>,
    cu_mma128w_batch: Option<CUfunction>,
    cu_mmq_batch_module: Option<CUmodule>,
    cu_mmq_batch: Option<CUfunction>,
    cu_mmq_reduce: Option<CUfunction>,
    cu_mmq_batch_j64: Option<CUfunction>,
    cu_mmq_batch_j128: Option<CUfunction>,
    cu_mmq_ffma_j128: Option<CUfunction>,
    cu_mmq_h2_j128: Option<CUfunction>,
    cu_mmq_glu_j64: Option<CUfunction>,
    cu_mmq_glu_j128: Option<CUfunction>,
    cu_mmq_glu_reduce: Option<CUfunction>,
    /// 0 = scalar epilogue, 1 = ffma, 2 = h2 (TEMPURA_Q4K_MMQ_EPILOGUE).
    mmq_epilogue: u8,
    /// Optional sm_120 stream-K batch GEMM (persistent blocks, grid=(SM_COUNT,1,1)).
    /// Each block processes ceil(N_col_tiles/SM_COUNT) output tiles sequentially,
    /// computing the full K-dimension per tile. 100% SM utilisation regardless of N.
    cu_streamk_module: Option<CUmodule>,
    cu_streamk: Option<CUfunction>,
    /// Optional sm_120 M-row batch kpar8 GEMV (own hand-written PTX module).
    /// Reads each weight block ONCE for all m rows; per-row math bit-identical
    /// to the per-row kpar8 kernel (the no-graph ragged batch decode path's
    /// Q4K projection kernel).
    cu_sm120_kpar_batch_module: Option<CUmodule>,
    cu_sm120_kpar_batch: Option<CUfunction>,
    /// Rows-parallel variant of the M-row batch kpar8 GEMV (grid (m, n)):
    /// each CTA runs the single-row kpar8 structure for its row; sibling
    /// CTAs share the weight row through L2.  Per-row math bit-identical
    /// to [`Self::cu_sm120_kpar_batch`] (and to the per-row kpar8 launch);
    /// faster at small m where the m-loop kernel goes compute-bound
    /// (the EAGLE spec-verify wall, 2026-11-27).
    cu_sm120_kpar_batch_rp_module: Option<CUmodule>,
    cu_sm120_kpar_batch_rp: Option<CUfunction>,
    cu_kpar_moe_module: Option<CUmodule>,
    cu_kpar_moe: Option<CUfunction>,
    /// SM count stored at load time (from CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT).
    sm_count: u32,
    /// Selected Q4K+Q8_1 kpar dispatch function: sm120 or dp4a_kpar8 (sm_80) fallback.
    /// Populated by the KernelVariant selection at construction time.  Always Some when
    /// at least one kpar variant loaded.  None only when no kpar kernel is available at all.
    pub kpar_dispatch: Option<KernelVariant>,
    stream: Arc<Stream>,
    /// True when the raw-GGUF 36-u32 kernel is active (needs matching upload format).
    pub uses_raw_gguf: bool,
    /// Pre-allocated Q8_1 scratch buffers (set by pre_allocate_q8_scratch before graph capture).
    /// These avoid device allocation on a capturing stream (CUDA error 900).
    q8_qs_scratch: std::cell::RefCell<Option<Arc<Tensor<u32>>>>, // [max_k / 4]
    q8_ds_scratch: std::cell::RefCell<Option<Arc<Tensor<u32>>>>, // [max_k / 32]
    q8_out_scratch: std::cell::RefCell<Option<Arc<Tensor<f32>>>>, // [max_n]
    /// Pre-allocated output for the fused gate+up SiLU kernel.
    fused_silu_scratch: std::cell::RefCell<Option<Arc<Tensor<f32>>>>, // [max_n]
    /// Separate Q8_1 activation scratch for the KV stream (stream_kv).
    /// The main q8_qs_scratch / q8_ds_scratch are used by Q projection on stream_main.
    /// K and V run concurrently on stream_kv -- they need their own scratch to avoid
    /// data races when uses_raw_gguf=true (both use quantize_q8_1 via submit_sm120_kpar_kv_into_slot).
    kv_q8_qs_scratch: std::cell::RefCell<Option<Arc<Tensor<u32>>>>,
    kv_q8_ds_scratch: std::cell::RefCell<Option<Arc<Tensor<u32>>>>,
}

unsafe impl Send for OxideQ4kGemv {}
unsafe impl Sync for OxideQ4kGemv {}

impl Drop for OxideQ4kGemv {
    fn drop(&mut self) {
        if !self.cu_module.is_null() {
            let _ = unsafe { cuda_core::sys::cuModuleUnload(self.cu_module) };
        }
        if let Some(m) = self.cu_sm120_module {
            if !m.is_null() {
                let _ = unsafe { cuda_core::sys::cuModuleUnload(m) };
            }
        }
        if let Some(m) = self.cu_sm120_fused_module {
            if !m.is_null() {
                let _ = unsafe { cuda_core::sys::cuModuleUnload(m) };
            }
        }
        if let Some(m) = self.cu_sm120_batch_module {
            if !m.is_null() {
                let _ = unsafe { cuda_core::sys::cuModuleUnload(m) };
            }
        }
        if let Some(m) = self.cu_mma_batch_module {
            if !m.is_null() {
                let _ = unsafe { cuda_core::sys::cuModuleUnload(m) };
            }
        }
        if let Some(m) = self.cu_mma128_batch_module {
            if !m.is_null() {
                let _ = unsafe { cuda_core::sys::cuModuleUnload(m) };
            }
        }
        if let Some(m) = self.cu_mmq_batch_module {
            unsafe { cuda_core::sys::cuModuleUnload(m) };
        }
        if let Some(m) = self.cu_mma128w_batch_module {
            if !m.is_null() {
                let _ = unsafe { cuda_core::sys::cuModuleUnload(m) };
            }
        }
        if let Some(m) = self.cu_streamk_module {
            if !m.is_null() {
                let _ = unsafe { cuda_core::sys::cuModuleUnload(m) };
            }
        }
        if let Some(m) = self.cu_sm120_kpar_batch_module {
            if !m.is_null() {
                let _ = unsafe { cuda_core::sys::cuModuleUnload(m) };
            }
        }
        if let Some(m) = self.cu_sm120_kpar_batch_rp_module {
            if !m.is_null() {
                let _ = unsafe { cuda_core::sys::cuModuleUnload(m) };
            }
        }
        if let Some(m) = self.cu_kpar_moe_module {
            if !m.is_null() {
                let _ = unsafe { cuda_core::sys::cuModuleUnload(m) };
            }
        }
    }
}

/// The stale-embed GEOMETRY PROBE (issue #23 follow-up (c), 2026-12-28):
/// `quantize_window_repro` in-process, reduced to its coverage invariant and
/// run at EVERY module load — a <1 s startup gate on the actual bytes that
/// will run, closing every path a build-time check cannot see (an embed
/// baked before the fingerprint existed, an OUT_DIR hole, a hypothetical
/// future geometry drift that passes the structural check).
///
/// Mechanism (the bisect's, verbatim): launch the module's `quantize_q8_1`
/// on x = 1.0f32 through the production window grid (16 Q8 blocks per
/// 128-thread CTA), on a FRESH zeroed scratch. Every written qs word is
/// provably nonzero (8 packed q8 bytes of ±1/d), so ANY zero qs word is a
/// block the launch never covered — the stale pre-2026-11-28 32-lane
/// artifact under-launches this grid 4x (25% coverage, zero rows from
/// word `m*k/16` on). The probe is geometry-AGNOSTIC: it catches ANY
/// under-coverage, at every (m,k), which is why the bisect named it the
/// sufficient discriminator for the class.
///
/// Returns `Ok(coverage_note)` on full coverage, `Err(reason)` when the
/// module's quantize geometry mismatches the host grid — the caller FAILS
/// CLOSED (panics; never warn-and-continue: a stale embed silently
/// corrupts, it must never run).
///
/// `TEMPURA_NO_Q8_EMBED_PROBE=1` skips it (loudly marked) — the A/B
/// bisect arm, per the org's standing fix discipline.
fn quantize_geometry_probe(
    quant_fn: cuda_core::sys::CUfunction,
    stream: &Arc<Stream>,
) -> std::result::Result<String, String> {
    use cutile::prelude::ToHostVec;

    const PROBE_K: usize = 2048; // 64 Q8 blocks -> 4 CTAs at the production grid
    let k_q8_blocks = PROBE_K.div_ceil(32);
    let x_host = vec![1.0f32; PROBE_K];
    // The repro's exact upload pattern (quantize_window_repro.rs).
    let x: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&Arc::new(x_host))
        .sync_on(stream)
        .map_err(|e| format!("embed probe: x upload failed: {e}"))?
        .into();
    let x_qs = Arc::new(
        api::zeros::<u32>(&[PROBE_K / 4])
            .sync_on(stream)
            .map_err(|e| format!("embed probe: qs alloc failed: {e}"))?,
    );
    let x_ds = Arc::new(
        api::zeros::<u32>(&[k_q8_blocks])
            .sync_on(stream)
            .map_err(|e| format!("embed probe: ds alloc failed: {e}"))?,
    );

    let started = std::time::Instant::now();
    let qs_ptr: u64 = x_qs.device_pointer().cu_deviceptr();
    let qs_len: u64 = (PROBE_K / 4) as u64;
    let ds_ptr: u64 = x_ds.device_pointer().cu_deviceptr();
    let ds_len: u64 = k_q8_blocks as u64;
    let x_ptr: u64 = x.device_pointer().cu_deviceptr();
    let x_len: u64 = x.size() as u64;
    let k_u32: u32 = PROBE_K as u32;
    let mut params: [*mut std::ffi::c_void; 7] = [
        &qs_ptr as *const _ as *mut std::ffi::c_void,
        &qs_len as *const _ as *mut std::ffi::c_void,
        &ds_ptr as *const _ as *mut std::ffi::c_void,
        &ds_len as *const _ as *mut std::ffi::c_void,
        &x_ptr as *const _ as *mut std::ffi::c_void,
        &x_len as *const _ as *mut std::ffi::c_void,
        &k_u32 as *const _ as *mut std::ffi::c_void,
    ];
    // The PRODUCTION window grid: ceil(blocks / 16) CTAs of 128 threads
    // (each thread owns one 4-element quartet, 16 blocks per CTA — the
    // comment at quantize_q8_1_window). This is the grid the stale
    // artifact under-launches.
    let grid_x = k_q8_blocks.div_ceil(Q8_BLOCKS_PER_CTA) as u32;
    unsafe {
        launch_kernel(
            quant_fn,
            (grid_x, 1, 1),
            (BLOCK_DIM, 1, 1),
            0,
            stream.cu_stream(),
            &mut params,
        )
    }
    .map_err(|e| format!("embed probe: quantize_q8_1 launch failed: {e}"))?;

    let qs = x_qs
        .to_host_vec()
        .sync_on(stream)
        .map_err(|e| format!("embed probe: qs download failed: {e}"))?;
    let ds = x_ds
        .to_host_vec()
        .sync_on(stream)
        .map_err(|e| format!("embed probe: ds download failed: {e}"))?;
    let elapsed = started.elapsed();

    let qs_zero = qs.iter().filter(|w| **w == 0).count();
    let ds_zero = ds.iter().filter(|w| **w == 0).count();
    if qs_zero != 0 || ds_zero != 0 {
        let first_zero = qs.iter().position(|w| *w == 0);
        let covered_pct = 100.0 * (qs.len() - qs_zero) as f64 / qs.len() as f64;
        return Err(format!(
            "the oxide q4k module's quantize_q8_1 geometry UNDER-COVERS the \
             production grid: at k={PROBE_K} (x=1.0, fresh zeroed scratch) \
             {qs_zero}/{} qs words and {ds_zero}/{} ds words were never \
             written (first zero qs word: {}, {covered_pct:.0}% coverage). \
             This is the stale-embed signature (the 2026-12-28 #23 GB10 \
             window bisect: a pre-2026-11-28 32-lane module under-launches \
             the blocks/16 grid 4x -> zero activation rows -> the m>16 \
             whole-window false alarm). The embed must be rebuilt from a \
             production-class artifact.",
            qs.len(),
            ds.len(),
            first_zero.map(|i| i.to_string()).unwrap_or_else(|| "-".into()),
        ));
    }
    Ok(format!(
        "full coverage ({}/{} qs words, {}/{} ds words, {grid_x} CTAs, {:.2} ms)",
        qs.len() - qs_zero,
        qs.len(),
        ds.len() - ds_zero,
        ds.len(),
        elapsed.as_secs_f64() * 1e3
    ))
}

impl OxideQ4kGemv {
    /// Load the oxide Q4_K GEMV kernel from the embedded PTX.
    ///
    /// Returns `None` when `oxide-gemv` feature is absent or loading fails.
    pub fn try_load(stream: Arc<Stream>) -> Option<Self> {
        #[cfg(not(feature = "oxide-gemv"))]
        return None;

        #[cfg(feature = "oxide-gemv")]
        {
            if OXIDE_Q4K_PTX.is_empty() {
                return None;
            }
            // The stale-embed fingerprint (issue #23, the 2026-12-28 GB10
            // window bisect): build.rs verified this embed at compile time,
            // but the binary's baked-in bytes are what actually run — and a
            // stale full-size artifact corrupts silently (the blocks/4 grid
            // sites match the stale geometry, so every probe except the
            // whole-window arms passes). FAIL-CLOSED here too: a stale or
            // stale-class embed must never run, never fall back quietly.
            if let Err(reason) = crate::oxide_ptx_fingerprint::verify_q4k_embed(OXIDE_Q4K_PTX) {
                panic!(
                    "oxide-gemv-q4k: refusing to load a stale PTX embed -- {reason}"
                );
            }
            let ptx_str = std::str::from_utf8(OXIDE_Q4K_PTX).ok()?;
            let c_ptx = CString::new(ptx_str).ok()?;
            let entry = CString::new(KERNEL_ENTRY).ok()?;

            let _ = stream.context().bind_to_thread().ok()?;

            const CUDA_SUCCESS: u32 = 0;

            let cu_module = unsafe {
                let mut module = std::mem::MaybeUninit::uninit();
                let ret = cuda_core::sys::cuModuleLoadData(
                    module.as_mut_ptr(),
                    c_ptx.as_ptr() as *const _,
                );
                if ret != CUDA_SUCCESS {
                    eprintln!(
                        "oxide-gemv-q4k: cuModuleLoadData failed (code={ret}); \
                         falling back to cuTile Q4_K kernel"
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
                        "oxide-gemv-q4k: cuModuleGetFunction('{KERNEL_ENTRY}') failed (code={ret})"
                    );
                    return None;
                }
                func.assume_init()
            };

            // Opportunistically load the Q8_1 kernels -- they are absent until the
            // user rebuilds with `cargo oxide build` after adding the new kernels.
            let load_fn = |name: &str| -> Option<CUfunction> {
                let entry = CString::new(name).ok()?;
                let mut func = std::mem::MaybeUninit::uninit();
                let ret = unsafe {
                    cuda_core::sys::cuModuleGetFunction(
                        func.as_mut_ptr(),
                        cu_module,
                        entry.as_ptr(),
                    )
                };
                if ret != CUDA_SUCCESS {
                    None
                } else {
                    Some(unsafe { func.assume_init() })
                }
            };
            let cu_q8_quantize = load_fn(KERNEL_Q8_QUANTIZE);
            // The runtime half of the stale-embed fence (issue #23
            // follow-up (c)): the structural fingerprint above dates the
            // module; this probe verifies the actual COVERAGE invariant at
            // the production grid, on the bytes that are about to run —
            // the final backstop for every build-path hole. FAIL-CLOSED:
            // a failed probe panics, never warn-and-continue.
            let embed_probe = match &cu_q8_quantize {
                Some(f) => {
                    let probe_disabled = std::env::var("TEMPURA_NO_Q8_EMBED_PROBE")
                        .map(|v| v == "1")
                        .unwrap_or(false);
                    if probe_disabled {
                        eprintln!(
                            "oxide-gemv-q4k: embed geometry probe SKIPPED \
                             (TEMPURA_NO_Q8_EMBED_PROBE=1) -- bisect arm only"
                        );
                        "SKIPPED (bisect arm)".to_string()
                    } else {
                        match quantize_geometry_probe(*f, &stream) {
                            Ok(note) => format!("ok: {note}"),
                            Err(reason) => panic!(
                                "oxide-gemv-q4k: refusing to run -- the embedded module \
                                 FAILED the quantize geometry probe.\n  {reason}\n  Embed: {}",
                                crate::oxide_ptx_fingerprint::q4k_embed_provenance(OXIDE_Q4K_PTX),
                            ),
                        }
                    }
                }
                // No quantize entry in this module: the batch/window callers
                // already error loudly at use ("q8 quantize kernel not
                // loaded"); there is no geometry to probe.
                None => "n/a (no quantize_q8_1 entry)".to_string(),
            };
            let cu_q8_gemv = load_fn(KERNEL_Q8_GEMV);
            let cu_q8_dp4a_kpar4 = load_fn(KERNEL_Q8_GEMV_V2);
            let cu_q8_dp4a = load_fn(KERNEL_Q8_GEMV_V3);
            let cu_q8_dp4a_raw = load_fn(KERNEL_Q8_GEMV_V3R);
            let cu_q8_dp4a_kpar8 = load_fn(KERNEL_Q8_GEMV_V3_KPAR);
            let cu_batch_gemv = load_fn(KERNEL_BATCH);
            let cu_colocated = load_fn(KERNEL_COLOCATED);
            let cu_smem = load_fn(KERNEL_SMEM);
            let cu_fused_silu = load_fn(KERNEL_FUSED_SILU);

            // -- Try to load sm_120 v4 PTX (Blackwell-native, native GGUF format) ---
            // Query device compute capability. Only attempt the sm_120 PTX when the
            // device is Blackwell (cc >= 1200); other GPUs get the sm_80 oxide fallback.
            let caps = GpuCapabilities::query(stream.context().device().cu_device());
            // TEMPURA_NO_SM120_KPAR=1 disables sm120 for debugging (uses dp4a_kpar8 fallback).
            let sm120_disabled = std::env::var("TEMPURA_NO_SM120_KPAR")
                .map(|v| v == "1")
                .unwrap_or(false);
            let (cu_sm120_module, cu_sm120_dp4a_kpar8, cu_sm120_dp4a_kpar8_dual_block) =
                if !sm120_disabled && caps.cc() >= q4k_gemv_v4_ptx::MIN_CC {
                    let ptx_cstr = CString::new(q4k_gemv_v4_ptx::PTX).unwrap_or_default();
                    let mut v4_mod = std::mem::MaybeUninit::uninit();
                    let rc = unsafe {
                        cuda_core::sys::cuModuleLoadData(
                            v4_mod.as_mut_ptr(),
                            ptx_cstr.as_ptr() as *const _,
                        )
                    };
                    if rc == CUDA_SUCCESS {
                        let v4_mod = unsafe { v4_mod.assume_init() };
                        let entry = CString::new(q4k_gemv_v4_ptx::ENTRY).unwrap_or_default();
                        let mut v4_fn = std::mem::MaybeUninit::uninit();
                        let rc2 = unsafe {
                            cuda_core::sys::cuModuleGetFunction(
                                v4_fn.as_mut_ptr(),
                                v4_mod,
                                entry.as_ptr(),
                            )
                        };
                        if rc2 == CUDA_SUCCESS {
                            // Two-block-per-iteration unroll of kpar8 (same ABI,
                            // bitwise-equal output). Optional: absent -> kpar8.
                            let entry_db =
                                CString::new(q4k_gemv_v4_ptx::ENTRY_DUAL_BLOCK).unwrap_or_default();
                            let mut db_fn = std::mem::MaybeUninit::uninit();
                            let rc3 = unsafe {
                                cuda_core::sys::cuModuleGetFunction(
                                    db_fn.as_mut_ptr(),
                                    v4_mod,
                                    entry_db.as_ptr(),
                                )
                            };
                            let dual_block = if rc3 == CUDA_SUCCESS {
                                Some(unsafe { db_fn.assume_init() })
                            } else {
                                eprintln!("oxide-gemv-q4k: cuModuleGetFunction(dual_block) failed (rc={rc3}), using single-block kpar8");
                                None
                            };
                            eprintln!(
                            "oxide-gemv-q4k: loaded sm_120 v4 PTX ({} bytes) -- native GGUF format, direct Blackwell codegen, dual_block={}",
                            q4k_gemv_v4_ptx::PTX.len(),
                            dual_block.is_some(),
                        );
                            (
                                Some(v4_mod),
                                Some(unsafe { v4_fn.assume_init() }),
                                dual_block,
                            )
                        } else {
                            let _ = unsafe { cuda_core::sys::cuModuleUnload(v4_mod) };
                            eprintln!("oxide-gemv-q4k: cuModuleGetFunction(sm120_dp4a_kpar8) failed (rc={rc2}), using dp4a_kpar8");
                            (None, None, None)
                        }
                    } else {
                        eprintln!(
                        "oxide-gemv-q4k: cuModuleLoadData(sm_120 PTX) failed (rc={rc}), cc={}, using dp4a_kpar8",
                        caps.cc(),
                    );
                        (None, None, None)
                    }
                } else {
                    // Non-Blackwell GPU: skip sm120 entirely, use oxide sm_80 dp4a_kpar8.
                    (None, None, None)
                };

            // -- Load sm_120 fused gate+up+SiLU PTX (separate module from kpar) -
            // Reuses the same CUDA module as the sm_120 kpar if already loaded,
            // or loads a second module. Currently: separate module, same cc guard.
            let mut cu_sm120_fused_mod: Option<CUmodule> = None;
            let cu_sm120_fused_silu: Option<CUfunction> = if !sm120_disabled
                && caps.cc() >= q4k_fused_silu_v4_ptx::MIN_CC
            {
                let ptx_cstr = CString::new(q4k_fused_silu_v4_ptx::PTX).unwrap_or_default();
                let mut fused_mod = std::mem::MaybeUninit::uninit();
                let rc = unsafe {
                    cuda_core::sys::cuModuleLoadData(
                        fused_mod.as_mut_ptr(),
                        ptx_cstr.as_ptr() as *const _,
                    )
                };
                if rc == CUDA_SUCCESS {
                    let fused_mod = unsafe { fused_mod.assume_init() };
                    let entry = CString::new(q4k_fused_silu_v4_ptx::ENTRY).unwrap_or_default();
                    let mut fused_fn = std::mem::MaybeUninit::uninit();
                    let rc2 = unsafe {
                        cuda_core::sys::cuModuleGetFunction(
                            fused_fn.as_mut_ptr(),
                            fused_mod,
                            entry.as_ptr(),
                        )
                    };
                    if rc2 == CUDA_SUCCESS {
                        eprintln!(
                            "oxide-gemv-q4k: loaded sm_120 fused silu PTX ({} bytes) -- direct Blackwell codegen",
                            q4k_fused_silu_v4_ptx::PTX.len(),
                        );
                        cu_sm120_fused_mod = Some(fused_mod);
                        Some(unsafe { fused_fn.assume_init() })
                    } else {
                        let _ = unsafe { cuda_core::sys::cuModuleUnload(fused_mod) };
                        eprintln!("oxide-gemv-q4k: cuModuleGetFunction(sm120_fused_silu) failed (rc={rc2}), using oxide fused silu");
                        None
                    }
                } else {
                    eprintln!(
                        "oxide-gemv-q4k: cuModuleLoadData(sm120_fused_silu PTX) failed (rc={rc}), using oxide fused silu",
                    );
                    None
                }
            } else {
                None
            };

            // -- Load sm_120 batch GEMV PTX (static smem, no JIT crash on Blackwell) -
            // The oxide sm_80 batch kernels (q4k_gemv_dp4a_base_batch, q4k_gemm_colocated)
            // crash with CUDA error 719 on Blackwell due to dynamic smem JIT incompatibility.
            // This hand-written sm_120 PTX uses static smem and works correctly on RTX 5090.
            let mut cu_sm120_batch_mod: Option<CUmodule> = None;
            let cu_sm120_batch: Option<CUfunction> = if !sm120_disabled
                && caps.cc() >= q4k_batch_sm120_ptx::MIN_CC
            {
                let ptx_cstr = CString::new(q4k_batch_sm120_ptx::PTX).unwrap_or_default();
                let mut batch_mod = std::mem::MaybeUninit::uninit();
                let rc = unsafe {
                    cuda_core::sys::cuModuleLoadData(
                        batch_mod.as_mut_ptr(),
                        ptx_cstr.as_ptr() as *const _,
                    )
                };
                if rc == CUDA_SUCCESS {
                    let batch_mod = unsafe { batch_mod.assume_init() };
                    let entry = CString::new(q4k_batch_sm120_ptx::ENTRY).unwrap_or_default();
                    let mut batch_fn = std::mem::MaybeUninit::uninit();
                    let rc2 = unsafe {
                        cuda_core::sys::cuModuleGetFunction(
                            batch_fn.as_mut_ptr(),
                            batch_mod,
                            entry.as_ptr(),
                        )
                    };
                    if rc2 == CUDA_SUCCESS {
                        eprintln!(
                            "oxide-gemv-q4k: loaded sm_120 batch PTX ({} bytes) -- static smem, Blackwell batch GEMV",
                            q4k_batch_sm120_ptx::PTX.len(),
                        );
                        cu_sm120_batch_mod = Some(batch_mod);
                        Some(unsafe { batch_fn.assume_init() })
                    } else {
                        let _ = unsafe { cuda_core::sys::cuModuleUnload(batch_mod) };
                        eprintln!("oxide-gemv-q4k: cuModuleGetFunction(sm120_batch) failed (rc={rc2}), batch decode uses sequential fallback");
                        None
                    }
                } else {
                    eprintln!(
                        "oxide-gemv-q4k: cuModuleLoadData(sm120_batch PTX) failed (rc={rc}), batch decode uses sequential fallback",
                    );
                    None
                }
            } else {
                None
            };

            // -- Load sm_120 MMA batch GEMM PTX (INT8 tensor cores, m16n8k32) ---
            let mut cu_mma_batch_mod: Option<CUmodule> = None;
            let cu_mma_batch: Option<CUfunction> = if !sm120_disabled
                && caps.cc() >= q4k_mma_batch_sm120_ptx::MIN_CC
            {
                let ptx_cstr = CString::new(q4k_mma_batch_sm120_ptx::PTX).unwrap_or_default();
                let mut mma_mod = std::mem::MaybeUninit::uninit();
                let rc = unsafe {
                    cuda_core::sys::cuModuleLoadData(
                        mma_mod.as_mut_ptr(),
                        ptx_cstr.as_ptr() as *const _,
                    )
                };
                if rc == CUDA_SUCCESS {
                    let mma_mod = unsafe { mma_mod.assume_init() };
                    let entry = CString::new(q4k_mma_batch_sm120_ptx::ENTRY).unwrap_or_default();
                    let mut mma_fn = std::mem::MaybeUninit::uninit();
                    let rc2 = unsafe {
                        cuda_core::sys::cuModuleGetFunction(
                            mma_fn.as_mut_ptr(),
                            mma_mod,
                            entry.as_ptr(),
                        )
                    };
                    if rc2 == CUDA_SUCCESS {
                        eprintln!(
                            "oxide-gemv-q4k: loaded sm_120 MMA batch PTX ({} bytes) -- INT8 tensor cores m16n8k32",
                            q4k_mma_batch_sm120_ptx::PTX.len(),
                        );
                        cu_mma_batch_mod = Some(mma_mod);
                        Some(unsafe { mma_fn.assume_init() })
                    } else {
                        let _ = unsafe { cuda_core::sys::cuModuleUnload(mma_mod) };
                        eprintln!("oxide-gemv-q4k: cuModuleGetFunction(mma_batch) failed (rc={rc2}), falling back to dp4a batch");
                        None
                    }
                } else {
                    eprintln!("oxide-gemv-q4k: cuModuleLoadData(mma_batch PTX) failed (rc={rc}), falling back to dp4a batch");
                    None
                }
            } else {
                None
            };

            // -- Load sm_120 LARGE-m MMA batch PTX (m <= 128, weights once) ----
            let mut cu_mma128_mod: Option<CUmodule> = None;
            let cu_mma128_batch: Option<CUfunction> = if !sm120_disabled
                && caps.cc() >= q4k_mma128_batch_sm120_ptx::MIN_CC
            {
                let ptx_cstr = CString::new(q4k_mma128_batch_sm120_ptx::PTX).unwrap_or_default();
                let mut m = std::mem::MaybeUninit::uninit();
                let rc = unsafe {
                    cuda_core::sys::cuModuleLoadData(m.as_mut_ptr(), ptx_cstr.as_ptr() as *const _)
                };
                if rc == CUDA_SUCCESS {
                    let m = unsafe { m.assume_init() };
                    let entry = CString::new(q4k_mma128_batch_sm120_ptx::ENTRY).unwrap_or_default();
                    let mut f = std::mem::MaybeUninit::uninit();
                    let rc2 = unsafe {
                        cuda_core::sys::cuModuleGetFunction(f.as_mut_ptr(), m, entry.as_ptr())
                    };
                    if rc2 == CUDA_SUCCESS {
                        eprintln!(
                            "oxide-gemv-q4k: loaded sm_120 MMA128 batch PTX ({} bytes) -- INT8 tensor cores, m<=128, weights once per launch",
                            q4k_mma128_batch_sm120_ptx::PTX.len(),
                        );
                        cu_mma128_mod = Some(m);
                        Some(unsafe { f.assume_init() })
                    } else {
                        let _ = unsafe { cuda_core::sys::cuModuleUnload(m) };
                        eprintln!(
                            "oxide-gemv-q4k: cuModuleGetFunction(mma128_batch) failed (rc={rc2})"
                        );
                        None
                    }
                } else {
                    eprintln!(
                        "oxide-gemv-q4k: cuModuleLoadData(mma128_batch PTX) failed (rc={rc})"
                    );
                    None
                }
            } else {
                None
            };

            // -- Load sm_120 WIDE-neuron MMA batch PTX (64 neurons/block) ------
            // Same class as mma128 but each warp owns 8 neurons (block = 64):
            // 8x less activation L2 re-reading at large m. Sum-order-only
            // divergence from mma128 (sequential (kb,mw) accumulation, no
            // 8-warp stripe) -- gated at 1e-5 vs the per-row kpar8 reference.
            let mut cu_mma128w_mod: Option<CUmodule> = None;
            let cu_mma128w_batch: Option<CUfunction> = if !sm120_disabled
                && caps.cc() >= q4k_mma128w_batch_sm120_ptx::MIN_CC
            {
                let ptx_cstr = CString::new(q4k_mma128w_batch_sm120_ptx::ptx()).unwrap_or_default();
                let mut m = std::mem::MaybeUninit::uninit();
                let rc = unsafe {
                    cuda_core::sys::cuModuleLoadData(m.as_mut_ptr(), ptx_cstr.as_ptr() as *const _)
                };
                if rc == CUDA_SUCCESS {
                    let m = unsafe { m.assume_init() };
                    let entry =
                        CString::new(q4k_mma128w_batch_sm120_ptx::ENTRY).unwrap_or_default();
                    let mut f = std::mem::MaybeUninit::uninit();
                    let rc2 = unsafe {
                        cuda_core::sys::cuModuleGetFunction(f.as_mut_ptr(), m, entry.as_ptr())
                    };
                    if rc2 == CUDA_SUCCESS {
                        eprintln!(
                            "oxide-gemv-q4k: loaded sm_120 MMA128W batch PTX ({} bytes) -- INT8 tensor cores, 64 neurons/block, warp-owned",
                            ptx_cstr.as_bytes().len(),
                        );
                        cu_mma128w_mod = Some(m);
                        Some(unsafe { f.assume_init() })
                    } else {
                        let _ = unsafe { cuda_core::sys::cuModuleUnload(m) };
                        eprintln!(
                            "oxide-gemv-q4k: cuModuleGetFunction(mma128w_batch) failed (rc={rc2})"
                        );
                        None
                    }
                } else {
                    eprintln!(
                        "oxide-gemv-q4k: cuModuleLoadData(mma128w_batch PTX) failed (rc={rc})"
                    );
                    None
                }
            } else {
                None
            };

            // -- Load sm_120 MMQ-structured batch PTX (128 neurons x 32
            // tokens/block, full smem staging, f16 scale pre-extraction) --
            // The llama.cpp-mmq restructure (2026-11-19): different numerics
            // class from mma128 (f16 (d*sc)/(dmin*mv) products); gated by
            // the mmq probe arm (CPU mirror, bit-level) + MMLU/ppl.
            let mut cu_mmq_mod: Option<CUmodule> = None;
            // Epilogue micro-experiment selector (2026-11-21): ffma =
            // regrouped min/max chain (12 fp ops per (g,jt) vs 18), h2 =
            // f16x2 packed pos products. Both are MEASUREMENT-ONLY variants
            // (different numerics class, not yet mirror-gated); default is
            // the scalar chain.
            let epilogue_sel = std::env::var("TEMPURA_Q4K_MMQ_EPILOGUE").unwrap_or_default();
            let (mmq_ptx, mmq_entry_name): (&str, String) = match epilogue_sel.as_str() {
                "ffma" => (
                    q4k_mmq_batch_sm120_ptx::ptx_ffma(),
                    q4k_mmq_batch_sm120_ptx::ENTRY_FFMA.to_string(),
                ),
                "h2" => (
                    q4k_mmq_batch_sm120_ptx::ptx_h2(),
                    q4k_mmq_batch_sm120_ptx::ENTRY_H2.to_string(),
                ),
                _ => (
                    q4k_mmq_batch_sm120_ptx::ptx(),
                    q4k_mmq_batch_sm120_ptx::ENTRY.to_string(),
                ),
            };
            let mmq_fns: (Option<CUfunction>, Option<CUfunction>) = if !sm120_disabled
                && caps.cc() >= q4k_mmq_batch_sm120_ptx::MIN_CC
            {
                let ptx_cstr = CString::new(mmq_ptx).unwrap_or_default();
                let mut m = std::mem::MaybeUninit::uninit();
                let rc = unsafe {
                    cuda_core::sys::cuModuleLoadData(m.as_mut_ptr(), ptx_cstr.as_ptr() as *const _)
                };
                if rc == CUDA_SUCCESS {
                    let m = unsafe { m.assume_init() };
                    let entry = CString::new(mmq_entry_name.clone()).unwrap_or_default();
                    let mut f = std::mem::MaybeUninit::uninit();
                    let rc2 = unsafe {
                        cuda_core::sys::cuModuleGetFunction(f.as_mut_ptr(), m, entry.as_ptr())
                    };
                    if rc2 == CUDA_SUCCESS {
                        let mmq_fn = unsafe { f.assume_init() };
                        // Double-buffered pipeline needs 59392 bytes of
                        // dynamic shared memory -- opt in above the 48 KiB
                        // static limit (same pattern as the q6k batch
                        // kernel). Best-effort: on failure the launch will
                        // error and callers fall back.
                        let rc_attr = unsafe {
                            cuda_core::sys::cuFuncSetAttribute(
                                mmq_fn,
                                cuda_core::sys::CUfunction_attribute_enum_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                q4k_mmq_batch_sm120_ptx::DYNAMIC_SMEM as i32,
                            )
                        };
                        if rc_attr != CUDA_SUCCESS {
                            eprintln!(
                                "oxide-gemv-q4k: cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES) \
                                 failed for mmq_batch (rc={rc_attr})"
                            );
                        }
                        eprintln!(
                            "oxide-gemv-q4k: loaded sm_120 MMQ batch PTX ({} bytes) -- INT8 tensor cores, 128 neurons x 32 tokens/block, cp.async double-buffered, f16 scales",
                            ptx_cstr.as_bytes().len(),
                        );
                        cu_mmq_mod = Some(m);
                        let reduce_entry =
                            CString::new(q4k_mmq_batch_sm120_ptx::ENTRY_REDUCE).unwrap_or_default();
                        let mut rf = std::mem::MaybeUninit::uninit();
                        let rc3 = unsafe {
                            cuda_core::sys::cuModuleGetFunction(
                                rf.as_mut_ptr(),
                                m,
                                reduce_entry.as_ptr(),
                            )
                        };
                        let cu_mmq_reduce = if rc3 == CUDA_SUCCESS {
                            Some(unsafe { rf.assume_init() })
                        } else {
                            eprintln!(
                                "oxide-gemv-q4k: cuModuleGetFunction(mmq_split_reduce) failed (rc={rc3})"
                            );
                            None
                        };
                        (Some(mmq_fn), cu_mmq_reduce)
                    } else {
                        let _ = unsafe { cuda_core::sys::cuModuleUnload(m) };
                        eprintln!(
                            "oxide-gemv-q4k: cuModuleGetFunction(mmq_batch) failed (rc={rc2})"
                        );
                        (None, None)
                    }
                } else {
                    eprintln!("oxide-gemv-q4k: cuModuleLoadData(mmq_batch PTX) failed (rc={rc})");
                    (None, None)
                }
            } else {
                (None, None)
            };
            let (cu_mmq_batch, cu_mmq_reduce) = {
                let (a, b) = mmq_fns;
                (a, b)
            };
            // -- J=64 / J=128 wide-token variants live in the SAME module
            // (2026-11-22): fetch + set their (larger) dynamic smem limits.
            // Missing entries just disable the variants.
            let (cu_mmq_batch_j64, cu_mmq_batch_j128, cu_mmq_ffma_j128, cu_mmq_h2_j128) =
                match cu_mmq_mod {
                    Some(m) => {
                        let mut get = |entry: &str, smem: usize| -> Option<CUfunction> {
                            let c = CString::new(entry).unwrap_or_default();
                            let mut f = std::mem::MaybeUninit::uninit();
                            let rc = unsafe {
                                cuda_core::sys::cuModuleGetFunction(f.as_mut_ptr(), m, c.as_ptr())
                            };
                            if rc != CUDA_SUCCESS {
                                return None;
                            }
                            let f = unsafe { f.assume_init() };
                            let rc_attr = unsafe {
                                cuda_core::sys::cuFuncSetAttribute(
                                f,
                                cuda_core::sys::CUfunction_attribute_enum_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                smem as i32,
                            )
                            };
                            if rc_attr != CUDA_SUCCESS {
                                eprintln!(
                                    "oxide-gemv-q4k: cuFuncSetAttribute(smem {smem}) failed for \
                                  {entry} (rc={rc_attr})"
                                );
                                return None;
                            }
                            Some(f)
                        };
                        (
                            get(
                                q4k_mmq_batch_sm120_ptx::ENTRY_J64,
                                q4k_mmq_batch_sm120_ptx::dynamic_smem(64),
                            ),
                            get(
                                q4k_mmq_batch_sm120_ptx::ENTRY_J128,
                                q4k_mmq_batch_sm120_ptx::dynamic_smem(128),
                            ),
                            get(
                                q4k_mmq_batch_sm120_ptx::ENTRY_FFMA_J128,
                                q4k_mmq_batch_sm120_ptx::dynamic_smem(128),
                            ),
                            get(
                                q4k_mmq_batch_sm120_ptx::ENTRY_H2_J128,
                                q4k_mmq_batch_sm120_ptx::dynamic_smem(128),
                            ),
                        )
                    }
                    None => (None, None, None, None),
                };

            // -- GLU-fused mmq variants (2026-11-30) live in the same module.
            let (cu_mmq_glu_j64, cu_mmq_glu_j128, cu_mmq_glu_reduce) = match cu_mmq_mod {
                Some(m) => {
                    let mut get = |entry: &str, smem: usize| -> Option<CUfunction> {
                        let c = CString::new(entry).unwrap_or_default();
                        let mut f = std::mem::MaybeUninit::uninit();
                        let rc = unsafe {
                            cuda_core::sys::cuModuleGetFunction(f.as_mut_ptr(), m, c.as_ptr())
                        };
                        if rc != CUDA_SUCCESS {
                            return None;
                        }
                        let f = unsafe { f.assume_init() };
                        let rc_attr = unsafe {
                            cuda_core::sys::cuFuncSetAttribute(
                                f,
                                cuda_core::sys::CUfunction_attribute_enum_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                smem as i32,
                            )
                        };
                        if rc_attr != CUDA_SUCCESS {
                            eprintln!(
                                "oxide-gemv-q4k: cuFuncSetAttribute(smem {smem}) failed for \
                                  {entry} (rc={rc_attr})"
                            );
                            return None;
                        }
                        Some(f)
                    };
                    (
                        get(
                            q4k_mmq_batch_sm120_ptx::ENTRY_GLU_J64,
                            q4k_mmq_batch_sm120_ptx::glu_dynamic_smem(64),
                        ),
                        get(
                            q4k_mmq_batch_sm120_ptx::ENTRY_GLU_J128,
                            q4k_mmq_batch_sm120_ptx::glu_dynamic_smem(128),
                        ),
                        get(q4k_mmq_batch_sm120_ptx::ENTRY_GLU_REDUCE, 0),
                    )
                }
                None => (None, None, None),
            };

            // -- Load sm_120 stream-K persistent batch GEMM PTX ----------------
            // Grid (SM_COUNT,1,1): all SMs busy simultaneously; each block processes
            // ceil(N_col_tiles/SM_COUNT) output column tiles sequentially.
            // Avoids wave fragmentation of the (N/8,1,1) mma_batch grid.
            let mut cu_streamk_mod: Option<CUmodule> = None;
            let cu_streamk: Option<CUfunction> = if !sm120_disabled
                && caps.cc() >= q4k_streamk_batch_sm120_ptx::MIN_CC
            {
                let ptx_cstr = CString::new(q4k_streamk_batch_sm120_ptx::PTX).unwrap_or_default();
                let mut sk_mod = std::mem::MaybeUninit::uninit();
                let rc = unsafe {
                    cuda_core::sys::cuModuleLoadData(
                        sk_mod.as_mut_ptr(),
                        ptx_cstr.as_ptr() as *const _,
                    )
                };
                if rc == CUDA_SUCCESS {
                    let sk_mod = unsafe { sk_mod.assume_init() };
                    let entry =
                        CString::new(q4k_streamk_batch_sm120_ptx::ENTRY).unwrap_or_default();
                    let mut sk_fn = std::mem::MaybeUninit::uninit();
                    let rc2 = unsafe {
                        cuda_core::sys::cuModuleGetFunction(
                            sk_fn.as_mut_ptr(),
                            sk_mod,
                            entry.as_ptr(),
                        )
                    };
                    if rc2 == CUDA_SUCCESS {
                        eprintln!(
                            "oxide-gemv-q4k: loaded sm_120 stream-K batch PTX ({} bytes) -- grid=(SM_COUNT,1,1) persistent blocks",
                            q4k_streamk_batch_sm120_ptx::PTX.len(),
                        );
                        cu_streamk_mod = Some(sk_mod);
                        Some(unsafe { sk_fn.assume_init() })
                    } else {
                        let _ = unsafe { cuda_core::sys::cuModuleUnload(sk_mod) };
                        eprintln!("oxide-gemv-q4k: cuModuleGetFunction(streamk) failed (rc={rc2}), using dp4a batch");
                        None
                    }
                } else {
                    eprintln!("oxide-gemv-q4k: cuModuleLoadData(streamk PTX) failed (rc={rc}), using dp4a batch");
                    None
                }
            } else {
                None
            };

            // -- Load sm_120 M-row batch kpar8 PTX (own module) -------------------
            // The kpar8 warp structure with an m-loop: weights read once per
            // block for all m rows, per-row math bit-identical to the per-row
            // kernel. Used by the no-graph ragged batch decode path.
            let mut cu_kpar_batch_mod: Option<CUmodule> = None;
            let cu_sm120_kpar_batch: Option<CUfunction> = if !sm120_disabled
                && caps.cc() >= q4k_gemv_v4_ptx::MIN_CC
            {
                let ptx_cstr = CString::new(q4k_gemv_v4_ptx::PTX_BATCH).unwrap_or_default();
                let mut kb_mod = std::mem::MaybeUninit::uninit();
                let rc = unsafe {
                    cuda_core::sys::cuModuleLoadData(
                        kb_mod.as_mut_ptr(),
                        ptx_cstr.as_ptr() as *const _,
                    )
                };
                if rc == CUDA_SUCCESS {
                    let kb_mod = unsafe { kb_mod.assume_init() };
                    let entry = CString::new(q4k_gemv_v4_ptx::ENTRY_BATCH).unwrap_or_default();
                    let mut kb_fn = std::mem::MaybeUninit::uninit();
                    let rc2 = unsafe {
                        cuda_core::sys::cuModuleGetFunction(
                            kb_fn.as_mut_ptr(),
                            kb_mod,
                            entry.as_ptr(),
                        )
                    };
                    if rc2 == CUDA_SUCCESS {
                        eprintln!(
                            "oxide-gemv-q4k: loaded sm_120 kpar8 BATCH PTX ({} bytes) -- weights read once for all m rows, per-row bit-identical to kpar8",
                            q4k_gemv_v4_ptx::PTX_BATCH.len(),
                        );
                        cu_kpar_batch_mod = Some(kb_mod);
                        Some(unsafe { kb_fn.assume_init() })
                    } else {
                        let _ = unsafe { cuda_core::sys::cuModuleUnload(kb_mod) };
                        eprintln!(
                            "oxide-gemv-q4k: cuModuleGetFunction(kpar8_batch) failed (rc={rc2})"
                        );
                        None
                    }
                } else {
                    eprintln!("oxide-gemv-q4k: cuModuleLoadData(kpar8_batch PTX) failed (rc={rc})");
                    None
                }
            } else {
                None
            };

            // Rows-parallel variant of the batch kpar8 (grid (m, n)): same
            // per-row numerics, rows spread across CTAs -- the m-loop
            // kernel is compute-bound at small m (EAGLE verify, 2026-11-27).
            let mut cu_kpar_batch_rp_mod: Option<CUmodule> = None;
            let cu_sm120_kpar_batch_rp: Option<CUfunction> = if !sm120_disabled
                && caps.cc() >= q4k_gemv_v4_ptx::MIN_CC
            {
                let ptx_cstr = CString::new(q4k_gemv_v4_ptx::PTX_BATCH_RP).unwrap_or_default();
                let mut kb_mod = std::mem::MaybeUninit::uninit();
                let rc = unsafe {
                    cuda_core::sys::cuModuleLoadData(
                        kb_mod.as_mut_ptr(),
                        ptx_cstr.as_ptr() as *const _,
                    )
                };
                if rc == CUDA_SUCCESS {
                    let kb_mod = unsafe { kb_mod.assume_init() };
                    let entry = CString::new(q4k_gemv_v4_ptx::ENTRY_BATCH_RP).unwrap_or_default();
                    let mut kb_fn = std::mem::MaybeUninit::uninit();
                    let rc2 = unsafe {
                        cuda_core::sys::cuModuleGetFunction(
                            kb_fn.as_mut_ptr(),
                            kb_mod,
                            entry.as_ptr(),
                        )
                    };
                    if rc2 == CUDA_SUCCESS {
                        cu_kpar_batch_rp_mod = Some(kb_mod);
                        Some(unsafe { kb_fn.assume_init() })
                    } else {
                        let _ = unsafe { cuda_core::sys::cuModuleUnload(kb_mod) };
                        eprintln!(
                            "oxide-gemv-q4k: cuModuleGetFunction(kpar8_batch_rp) failed (rc={rc2})"
                        );
                        None
                    }
                } else {
                    eprintln!(
                        "oxide-gemv-q4k: cuModuleLoadData(kpar8_batch_rp PTX) failed (rc={rc})"
                    );
                    None
                }
            } else {
                None
            };

            // Grouped MoE variant (grid (n_slots, n), expert id read from
            // a device i32 tensor): the MLA decode MoE wall.
            let mut cu_kpar_moe_mod: Option<CUmodule> = None;
            let cu_kpar_moe: Option<CUfunction> = if !sm120_disabled
                && caps.cc() >= q4k_gemv_v4_ptx::MIN_CC
            {
                let ptx_cstr = CString::new(q4k_gemv_v4_ptx::PTX_MOE).unwrap_or_default();
                let mut kb_mod = std::mem::MaybeUninit::uninit();
                let rc = unsafe {
                    cuda_core::sys::cuModuleLoadData(
                        kb_mod.as_mut_ptr(),
                        ptx_cstr.as_ptr() as *const _,
                    )
                };
                if rc == CUDA_SUCCESS {
                    let kb_mod = unsafe { kb_mod.assume_init() };
                    let entry = CString::new(q4k_gemv_v4_ptx::ENTRY_MOE).unwrap_or_default();
                    let mut kb_fn = std::mem::MaybeUninit::uninit();
                    let rc2 = unsafe {
                        cuda_core::sys::cuModuleGetFunction(
                            kb_fn.as_mut_ptr(),
                            kb_mod,
                            entry.as_ptr(),
                        )
                    };
                    if rc2 == CUDA_SUCCESS {
                        cu_kpar_moe_mod = Some(kb_mod);
                        Some(unsafe { kb_fn.assume_init() })
                    } else {
                        let _ = unsafe { cuda_core::sys::cuModuleUnload(kb_mod) };
                        eprintln!(
                            "oxide-gemv-q4k: cuModuleGetFunction(kpar8_moe) failed (rc={rc2})"
                        );
                        None
                    }
                } else {
                    eprintln!("oxide-gemv-q4k: cuModuleLoadData(kpar8_moe PTX) failed (rc={rc})");
                    None
                }
            } else {
                None
            };

            // -- Build KernelVariant table and select best kpar dispatch ---------
            // (select_best = max min_cc; ties resolve to the LAST pushed entry,
            // so the dual-block unroll wins over single-block kpar8 on sm_120.)
            let mut kpar_variants: Vec<KernelVariant> = Vec::new();
            if let Some(f) = cu_q8_dp4a_kpar8 {
                kpar_variants.push(KernelVariant {
                    cu_fn: f,
                    min_cc: 800,
                    name: "q4k_gemv_dp4a_kpar8",
                });
            }
            if let Some(f) = cu_sm120_dp4a_kpar8 {
                kpar_variants.push(KernelVariant {
                    cu_fn: f,
                    min_cc: 1200,
                    name: "q4k_gemv_sm120_dp4a_kpar8",
                });
            }
            // TEMPURA_NO_DUAL_BLOCK=1 selects single-block kpar8 (A/B testing
            // and numerical cross-check: both kernels are bitwise-equal by
            // construction, so logits checksums must match exactly).
            let dual_block_disabled = std::env::var("TEMPURA_NO_DUAL_BLOCK")
                .map(|v| v == "1")
                .unwrap_or(false);
            if let Some(f) = cu_sm120_dp4a_kpar8_dual_block {
                if !dual_block_disabled {
                    kpar_variants.push(KernelVariant {
                        cu_fn: f,
                        min_cc: 1200,
                        name: "q4k_gemv_sm120_dp4a_kpar8_dual_block",
                    });
                }
            }
            let kpar_dispatch = KernelVariant::select_best(&kpar_variants, &caps).cloned();
            // When an sm_120 kpar variant is selected, ALL Q4K weights upload in
            // native 36-u32 GGUF format (144 bytes/block -- 14% fewer DRAM reads
            // than the repacked 42-u32 format): the sm120 kpar kernel, the sm120
            // K/V dispatch (submit_sm120_kpar_kv_into_slot via dispatch_kv_on_stream)
            // and the sm120 fused-silu path all read native format directly.
            // Non-sm120 dispatch (dp4a_kpar8) requires the repacked 42-u32 format.
            let uses_sm120 = kpar_dispatch
                .as_ref()
                .map(|v| v.min_cc >= 1200)
                .unwrap_or(false);

            eprintln!(
                "oxide-gemv-q4k: loaded (oxide PTX {} bytes, {}, embed_probe={embed_probe}, entry={}, q8={}, q8_dp4a_kpar4={}, q8_dp4a={}, q8_dp4a_raw={}, q8_dp4a_kpar8={}, sm120_dp4a_kpar8={}, kpar_dispatch={}, fused_silu={}, sm120_fused_silu={}, batch={}, sm120_batch={}, mma_batch={}, mma128_batch={}, mma128w_batch={}, mmq_batch={}, streamk={}, kpar8_batch={}, sm_count={})",
                OXIDE_Q4K_PTX.len(),
                crate::oxide_ptx_fingerprint::q4k_embed_provenance(OXIDE_Q4K_PTX),
                KERNEL_ENTRY,
                cu_q8_gemv.is_some(),
                cu_q8_dp4a_kpar4.is_some(),
                cu_q8_dp4a.is_some(),
                cu_q8_dp4a_raw.is_some(),
                cu_q8_dp4a_kpar8.is_some(),
                cu_sm120_dp4a_kpar8.is_some(),
                kpar_dispatch.as_ref().map(|v| v.name).unwrap_or("none"),
                cu_fused_silu.is_some(),
                cu_sm120_fused_silu.is_some(),
                cu_batch_gemv.is_some(),
                cu_sm120_batch.is_some(),
                cu_mma_batch.is_some(),
                cu_mma128_batch.is_some(),
                cu_mma128w_batch.is_some(),
                cu_mmq_batch.is_some(),
                cu_streamk.is_some(),
                cu_sm120_kpar_batch.is_some(),
                caps.sm_count,
            );
            // dp4a_raw: raw GGUF format for the oxide sm_80 path -- benchmarked and DISABLED.
            // uses_raw_gguf=true when sm120 is selected: sm120 reads native 36-u32 GGUF format.
            // dispatch_kv_on_stream uses submit_sm120_kpar_kv_into_slot (with per-KV-stream
            // Q8_1 scratch) when uses_raw_gguf=true, so K/V weights can also be native.
            let uses_raw_gguf = uses_sm120;
            Some(Self {
                cu_module,
                cu_function,
                cu_q8_quantize,
                cu_q8_gemv,
                cu_q8_dp4a_kpar4,
                cu_q8_dp4a,
                cu_q8_dp4a_raw,
                cu_q8_dp4a_kpar8,
                cu_batch_gemv,
                cu_colocated,
                cu_smem,
                cu_fused_silu,
                cu_sm120_module,
                cu_sm120_dp4a_kpar8,
                cu_sm120_fused_module: cu_sm120_fused_mod,
                cu_sm120_fused_silu,
                cu_sm120_batch_module: cu_sm120_batch_mod,
                cu_sm120_batch,
                cu_mma_batch_module: cu_mma_batch_mod,
                cu_mma_batch,
                cu_mma128_batch_module: cu_mma128_mod,
                cu_mma128_batch,
                cu_mma128w_batch_module: cu_mma128w_mod,
                cu_mma128w_batch,
                cu_mmq_batch_module: cu_mmq_mod,
                cu_mmq_batch,
                cu_mmq_reduce,
                cu_mmq_batch_j64,
                cu_mmq_batch_j128,
                cu_mmq_ffma_j128,
                cu_mmq_h2_j128,
                cu_mmq_glu_j64,
                cu_mmq_glu_j128,
                cu_mmq_glu_reduce,
                mmq_epilogue: if epilogue_sel == "ffma" {
                    1
                } else if epilogue_sel == "h2" {
                    2
                } else {
                    0
                },
                cu_streamk_module: cu_streamk_mod,
                cu_streamk,
                cu_sm120_kpar_batch_module: cu_kpar_batch_mod,
                cu_sm120_kpar_batch,
                cu_sm120_kpar_batch_rp_module: cu_kpar_batch_rp_mod,
                cu_sm120_kpar_batch_rp,
                cu_kpar_moe_module: cu_kpar_moe_mod,
                cu_kpar_moe,
                sm_count: caps.sm_count,
                kpar_dispatch,
                uses_raw_gguf,
                stream,
                q8_qs_scratch: std::cell::RefCell::new(None),
                q8_ds_scratch: std::cell::RefCell::new(None),
                q8_out_scratch: std::cell::RefCell::new(None),
                fused_silu_scratch: std::cell::RefCell::new(None),
                kv_q8_qs_scratch: std::cell::RefCell::new(None),
                kv_q8_ds_scratch: std::cell::RefCell::new(None),
            })
        }
    }

    /// Device-to-device Q4_K GEMV: `out[n] = sum_k dequant(packed[n,k]) * x[k]`.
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

        unsafe {
            self.stream
                .synchronize()
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
        }

        Ok(Arc::new(out))
    }

    /// Returns true if the tiled batch GEMV kernel is compiled into the PTX.
    pub fn has_batch_gemv(&self) -> bool {
        self.cu_batch_gemv.is_some()
    }

    /// Batched Q4_K GEMV: `out[m, n] = dequant(packed[n,k]) x x[m,k]`.
    ///
    /// Grid = (N, M, 1) -- each block handles one (n_out, row) pair.
    /// L2-cache reuse: M blocks for the same n_out share the weight data.
    pub fn forward_batch_d2d(
        &self,
        x: &Arc<Tensor<f32>>,      // [m, k] activations (flat m*k elements)
        packed: &Arc<Tensor<u32>>, // [n, k_blocks, 42] packed Q4K weights
        m: usize,
        n: usize,
        k_blocks: usize,
    ) -> Result<Arc<Tensor<f32>>> {
        let func = match &self.cu_batch_gemv {
            Some(f) => *f,
            None => return Err(KernelError::InvalidConfig("batch GEMV not compiled".into())),
        };

        let out = api::zeros::<f32>(&[m * n])
            .sync_on(&self.stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;

        let out_ptr: u64 = out.device_pointer().cu_deviceptr();
        let out_len: u64 = (m * n) as u64;
        // Pass x as a raw pointer (batch kernel uses *const f32 for row arithmetic).
        let x_ptr: u64 = x.device_pointer().cu_deviceptr();
        let packed_ptr: u64 = packed.device_pointer().cu_deviceptr();
        let packed_len: u64 = packed.size() as u64;
        let m_u32 = m as u32;
        let n_u32 = n as u32;
        let k_blocks_u32 = k_blocks as u32;

        let mut params: [*mut c_void; 9] = [
            &out_ptr as *const _ as *mut c_void,
            &out_len as *const _ as *mut c_void,
            &x_ptr as *const _ as *mut c_void, // *const f32 raw pointer
            &packed_ptr as *const _ as *mut c_void,
            &packed_len as *const _ as *mut c_void,
            &m_u32 as *const _ as *mut c_void,
            &n_u32 as *const _ as *mut c_void,
            &k_blocks_u32 as *const _ as *mut c_void,
            std::ptr::null_mut(), // sentinel (no extra param)
        ];
        // Trim to 8 params (drop the sentinel).
        let mut params8: [*mut c_void; 8] = [
            params[0], params[1], params[2], params[3], params[4], params[5], params[6], params[7],
        ];

        let cu_stream = self.stream.cu_stream();
        unsafe {
            launch_kernel(
                func,
                (n_u32, m_u32, 1),
                (BLOCK_DIM, 1, 1),
                WARPS_PER_BLOCK * 4,
                cu_stream,
                &mut params8,
            )
        }
        .map_err(|e| KernelError::InvalidConfig(format!("batch q4k gemv: {e}")))?;

        unsafe {
            self.stream
                .synchronize()
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
        }
        Ok(Arc::new(out))
    }

    /// Colocated Q4K GEMM: all M rows in ONE block for L2 weight broadcast.
    ///
    /// Grid = (ceil(N / WARPS_PER_BLOCK), 1, 1)
    /// Block = (WARPS_PER_BLOCK * 32 * M, 1, 1)   flat encoding: row = (tid/32) / WARPS_PER_BLOCK
    /// smem = M * WARPS_PER_BLOCK * 4 bytes
    pub fn forward_colocated_d2d(
        &self,
        x: &Arc<Tensor<f32>>,      // [m, k] activations
        packed: &Arc<Tensor<u32>>, // [n, k_blocks, 42]
        m: usize,
        n: usize,
        k_blocks: usize,
    ) -> Result<Arc<Tensor<f32>>> {
        let func = match &self.cu_colocated {
            Some(f) => *f,
            None => {
                return Err(KernelError::InvalidConfig(
                    "colocated GEMM not compiled".into(),
                ))
            }
        };
        // Max block size check: WARPS_PER_BLOCK * 32 * m <= 1024
        let block_x = (WARPS_PER_BLOCK * 32) as usize * m;
        if block_x > 1024 {
            return Err(KernelError::InvalidConfig(format!(
                "colocated GEMM: block_dim_x={block_x} > 1024 for m={m}"
            )));
        }

        let out = api::zeros::<f32>(&[m * n])
            .sync_on(&self.stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;

        let out_ptr: u64 = out.device_pointer().cu_deviceptr();
        let out_len: u64 = (m * n) as u64;
        let x_ptr: u64 = x.device_pointer().cu_deviceptr();
        let packed_ptr: u64 = packed.device_pointer().cu_deviceptr();
        let packed_len: u64 = packed.size() as u64;
        let m_u32 = m as u32;
        let n_u32 = n as u32;
        let k_blocks_u32 = k_blocks as u32;

        let mut params8: [*mut c_void; 8] = [
            &out_ptr as *const _ as *mut c_void,
            &out_len as *const _ as *mut c_void,
            &x_ptr as *const _ as *mut c_void,
            &packed_ptr as *const _ as *mut c_void,
            &packed_len as *const _ as *mut c_void,
            &m_u32 as *const _ as *mut c_void,
            &n_u32 as *const _ as *mut c_void,
            &k_blocks_u32 as *const _ as *mut c_void,
        ];

        let grid_x = (n_u32 + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
        let smem_bytes = m_u32 * WARPS_PER_BLOCK * 4;
        let cu_stream = self.stream.cu_stream();
        unsafe {
            launch_kernel(
                func,
                (grid_x, 1, 1),
                (block_x as u32, 1, 1),
                smem_bytes,
                cu_stream,
                &mut params8,
            )
        }
        .map_err(|e| KernelError::InvalidConfig(format!("colocated q4k gemm: {e}")))?;

        unsafe {
            self.stream
                .synchronize()
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
        }
        Ok(Arc::new(out))
    }

    pub fn has_smem_gemm(&self) -> bool {
        self.cu_smem.is_some()
    }

    /// Smem-tiled GEMM: row-0 warps load 42 u32s of weight data into smem, all M rows
    /// then compute FMAs from smem -- eliminating (M-1)/M of weight DRAM traffic.
    pub fn forward_smem_d2d(
        &self,
        x: &Arc<Tensor<f32>>,      // [m, k] activations
        packed: &Arc<Tensor<u32>>, // [n, k_blocks, 42]
        m: usize,
        n: usize,
        k_blocks: usize,
    ) -> Result<Arc<Tensor<f32>>> {
        let func = match &self.cu_smem {
            Some(f) => *f,
            None => return self.forward_colocated_d2d(x, packed, m, n, k_blocks),
        };
        let block_x = (WARPS_PER_BLOCK * 32) as usize * m;
        if block_x > 1024 {
            return Err(KernelError::InvalidConfig(format!(
                "smem GEMM: block_dim_x={block_x} > 1024 for m={m}"
            )));
        }

        let out = api::zeros::<f32>(&[m * n])
            .sync_on(&self.stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;

        let out_ptr: u64 = out.device_pointer().cu_deviceptr();
        let out_len: u64 = (m * n) as u64;
        let x_ptr: u64 = x.device_pointer().cu_deviceptr();
        let packed_ptr: u64 = packed.device_pointer().cu_deviceptr();
        let packed_len: u64 = packed.size() as u64;
        let m_u32 = m as u32;
        let n_u32 = n as u32;
        let k_blocks_u32 = k_blocks as u32;

        let mut params8: [*mut c_void; 8] = [
            &out_ptr as *const _ as *mut c_void,
            &out_len as *const _ as *mut c_void,
            &x_ptr as *const _ as *mut c_void,
            &packed_ptr as *const _ as *mut c_void,
            &packed_len as *const _ as *mut c_void,
            &m_u32 as *const _ as *mut c_void,
            &n_u32 as *const _ as *mut c_void,
            &k_blocks_u32 as *const _ as *mut c_void,
        ];

        let grid_x = (n_u32 + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
        // smem: [WARPS_PER_BLOCK * 42 weight u32s] + [M * WARPS_PER_BLOCK partial-sum f32s]
        let smem_bytes = (WARPS_PER_BLOCK * 42 + m_u32 * WARPS_PER_BLOCK) * 4;
        let cu_stream = self.stream.cu_stream();
        unsafe {
            launch_kernel(
                func,
                (grid_x, 1, 1),
                (block_x as u32, 1, 1),
                smem_bytes,
                cu_stream,
                &mut params8,
            )
        }
        .map_err(|e| KernelError::InvalidConfig(format!("smem q4k gemm: {e}")))?;

        unsafe {
            self.stream
                .synchronize()
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
        }
        Ok(Arc::new(out))
    }

    /// Non-blocking variant: re-uses a pre-allocated output tensor.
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

    /// Launch quantize_q8_1 + sm120_dp4a_kpar8 on a specified CUDA stream, writing to a
    /// caller-supplied slot tensor.  Uses separate `kv_q8_qs_scratch` /
    /// `kv_q8_ds_scratch` to avoid racing with the main stream's Q8 scratch
    /// (which Q projection uses concurrently on stream_main).
    ///
    /// Called by `dispatch_kv_on_stream` when `uses_raw_gguf=true` (native 36-u32
    /// format).  `packed` must be in native 36-u32 format.
    ///
    /// # Safety
    /// `cu_kv_stream` must be a valid CUstream for the duration of the launches.
    pub unsafe fn submit_sm120_kpar_kv_into_slot(
        &self,
        x: &Arc<Tensor<f32>>,
        packed: &Arc<Tensor<u32>>,
        out: Tensor<f32>,
        n: usize,
        k_blocks: usize,
        cu_kv_stream: cuda_core::sys::CUstream,
    ) -> Result<Arc<Tensor<f32>>> {
        let kpar_fn = match &self.kpar_dispatch {
            Some(v) if v.min_cc >= 1200 => v.cu_fn,
            _ => {
                return Err(KernelError::InvalidConfig(
                    "sm120_dp4a_kpar8 not available for KV dispatch".into(),
                ))
            }
        };
        let q8_quant_fn = match self.cu_q8_quantize {
            Some(f) => f,
            None => {
                return Err(KernelError::InvalidConfig(
                    "q8 quantize kernel not loaded".into(),
                ))
            }
        };

        let k = k_blocks * 256;
        let k_q8_blocks = k.div_ceil(32);

        // Use KV-specific activation scratch (separate from main-stream Q8 scratch).
        let x_qs = match &*self.kv_q8_qs_scratch.borrow() {
            Some(t) if t.size() >= k / 4 => t.clone(),
            _ => {
                return Err(KernelError::InvalidConfig(
                    "kv_q8_qs_scratch not pre-allocated or too small".into(),
                ))
            }
        };
        let x_ds = match &*self.kv_q8_ds_scratch.borrow() {
            Some(t) if t.size() >= k_q8_blocks => t.clone(),
            _ => {
                return Err(KernelError::InvalidConfig(
                    "kv_q8_ds_scratch not pre-allocated or too small".into(),
                ))
            }
        };

        // -- quantize_q8_1 on cu_kv_stream --------------------------------------
        {
            let qs_ptr: u64 = x_qs.device_pointer().cu_deviceptr();
            let qs_len: u64 = (k / 4) as u64;
            let ds_ptr: u64 = x_ds.device_pointer().cu_deviceptr();
            let ds_len: u64 = k_q8_blocks as u64;
            let x_ptr: u64 = x.device_pointer().cu_deviceptr();
            let x_len: u64 = x.size() as u64;
            let k_u32: u32 = k as u32;
            let mut params: [*mut c_void; 7] = [
                &qs_ptr as *const _ as *mut c_void,
                &qs_len as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &ds_len as *const _ as *mut c_void,
                &x_ptr as *const _ as *mut c_void,
                &x_len as *const _ as *mut c_void,
                &k_u32 as *const _ as *mut c_void,
            ];
            let grid_x = k_q8_blocks.div_ceil(Q8_BLOCKS_PER_CTA) as u32;
            launch_kernel(
                q8_quant_fn,
                (grid_x, 1, 1),
                (BLOCK_DIM, 1, 1),
                0,
                cu_kv_stream,
                &mut params,
            )
            .map_err(|e| {
                KernelError::InvalidConfig(format!("quantize_q8_1 (kv stream v4): {e}"))
            })?;
        }

        // -- sm120_dp4a_kpar8 on cu_kv_stream, writing into `out` ----------------------
        {
            let wt_ptr: u64 = packed.device_pointer().cu_deviceptr();
            let qs_ptr: u64 = x_qs.device_pointer().cu_deviceptr();
            let ds_ptr: u64 = x_ds.device_pointer().cu_deviceptr();
            let ou_ptr: u64 = out.device_pointer().cu_deviceptr();
            let n_u32: u32 = n as u32;
            let kb_u32: u32 = k_blocks as u32;
            let mut params: [*mut c_void; 6] = [
                &wt_ptr as *const _ as *mut c_void,
                &qs_ptr as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &ou_ptr as *const _ as *mut c_void,
                &n_u32 as *const _ as *mut c_void,
                &kb_u32 as *const _ as *mut c_void,
            ];
            launch_kernel(
                kpar_fn,
                (n as u32, 1, 1),
                (BLOCK_DIM_KPAR, 1, 1),
                128,
                cu_kv_stream,
                &mut params,
            )
            .map_err(|e| KernelError::InvalidConfig(format!("sm120_dp4a_kpar8 KV slot: {e}")))?;
        }

        Ok(Arc::new(out))
    }

    /// Like `submit_d2d_into` but launches on an explicit CUDA stream.
    ///
    /// Used by the multi-stream QKV path to run K and V GEMVs on `stream_kv`
    /// concurrently with the Q GEMV on `stream_main`.  Only the f32 kernel is
    /// used (not the Q8 dp4a path) so that the per-weight output is written
    /// directly into the pre-allocated slot tensor instead of shared Q8 scratch.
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
            &out_ptr as *const _ as *mut c_void,
            &out_len as *const _ as *mut c_void,
            &x_ptr as *const _ as *mut c_void,
            &x_len as *const _ as *mut c_void,
            &packed_ptr as *const _ as *mut c_void,
            &packed_len as *const _ as *mut c_void,
            &n_u32 as *const _ as *mut c_void,
            &k_blocks_u32 as *const _ as *mut c_void,
        ];

        let grid_x = n as u32;
        unsafe {
            launch_kernel(
                self.cu_function,
                (grid_x, 1, 1),
                (BLOCK_DIM, 1, 1),
                32 * 4,
                cu_stream,
                &mut params,
            )
        }
        .map_err(|e| {
            KernelError::InvalidConfig(format!("oxide q4k_gemv_decode_v2 (kv stream): {e}"))
        })?;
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
        let out_ptr: u64 = out.device_pointer().cu_deviceptr();
        let out_len: u64 = n as u64;

        let x_ptr: u64 = x.device_pointer().cu_deviceptr();
        let x_len: u64 = x.size() as u64;

        let packed_ptr: u64 = packed.device_pointer().cu_deviceptr();
        let packed_len: u64 = packed.size() as u64;

        let n_u32 = n as u32;
        let k_blocks_u32 = k_blocks as u32;

        let mut params: [*mut c_void; 8] = [
            &out_ptr as *const _ as *mut c_void,
            &out_len as *const _ as *mut c_void,
            &x_ptr as *const _ as *mut c_void,
            &x_len as *const _ as *mut c_void,
            &packed_ptr as *const _ as *mut c_void,
            &packed_len as *const _ as *mut c_void,
            &n_u32 as *const _ as *mut c_void,
            &k_blocks_u32 as *const _ as *mut c_void,
        ];

        // Multi-warp: one block per output neuron. All WARPS_PER_BLOCK warps in a
        // block cooperate on the same neuron, each covering K/WARPS_PER_BLOCK blocks.
        let grid_x = n as u32;
        let cu_stream = self.stream.cu_stream();

        unsafe {
            launch_kernel(
                self.cu_function,
                (grid_x, 1, 1),
                (BLOCK_DIM, 1, 1),
                32 * 4, // 128 bytes: 32 smem f32 slots needed on Blackwell (all warp-0 lanes read smem[lane])
                cu_stream,
                &mut params,
            )
        }
        .map_err(|e| KernelError::InvalidConfig(format!("oxide q4k_gemv_decode_v2: {e}")))?;

        Ok(())
    }

    /// Main-stream twin of `submit_sm120_kpar_kv_into_slot`: quantize `x` into
    /// the MAIN Q8_1 scratch and run the sm120 kpar GEMV writing into the
    /// caller-supplied slot tensor, on `self.stream`.
    ///
    /// This is what `gemm_q4k_d2d_slot` uses for every Q4K projection: the
    /// shared `q8_out_scratch` output of `forward_best_kpar_d2d` made
    /// consecutive GEMV outputs ALIAS (gate and up both wrote the same buffer,
    /// so SiLU computed silu(up)*up -- gate's values were clobbered before
    /// being read). Per-slot output tensors keep every projection's result
    /// alive independently.
    ///
    /// # Safety
    /// `out` must not be concurrently written by another in-flight kernel
    /// (stream ordering on `self.stream` provides this for the engine's
    /// per-slot usage).
    pub unsafe fn submit_sm120_kpar_into_slot(
        &self,
        x: &Arc<Tensor<f32>>,
        packed: &Arc<Tensor<u32>>,
        out: &Arc<Tensor<f32>>,
        n: usize,
        k_blocks: usize,
    ) -> Result<Arc<Tensor<f32>>> {
        let kpar_fn = match &self.kpar_dispatch {
            Some(v) if v.min_cc >= 1200 => v.cu_fn,
            _ => {
                return Err(KernelError::InvalidConfig(
                    "sm120_dp4a_kpar8 not available".into(),
                ))
            }
        };
        let q8_quant_fn = match self.cu_q8_quantize {
            Some(f) => f,
            None => {
                return Err(KernelError::InvalidConfig(
                    "q8 quantize kernel not loaded".into(),
                ))
            }
        };

        let k = k_blocks * 256;
        let k_q8_blocks = k.div_ceil(32);

        let x_qs = match &*self.q8_qs_scratch.borrow() {
            Some(t) if t.size() >= k / 4 => t.clone(),
            _ => {
                return Err(KernelError::InvalidConfig(
                    "q8_qs_scratch not pre-allocated or too small".into(),
                ))
            }
        };
        let x_ds = match &*self.q8_ds_scratch.borrow() {
            Some(t) if t.size() >= k_q8_blocks => t.clone(),
            _ => {
                return Err(KernelError::InvalidConfig(
                    "q8_ds_scratch not pre-allocated or too small".into(),
                ))
            }
        };

        let cu_stream = self.stream.cu_stream();

        // -- quantize_q8_1 on the main stream ------------------------------------
        {
            let qs_ptr: u64 = x_qs.device_pointer().cu_deviceptr();
            let qs_len: u64 = (k / 4) as u64;
            let ds_ptr: u64 = x_ds.device_pointer().cu_deviceptr();
            let ds_len: u64 = k_q8_blocks as u64;
            let x_ptr: u64 = x.device_pointer().cu_deviceptr();
            let x_len: u64 = x.size() as u64;
            let k_u32: u32 = k as u32;
            let mut params: [*mut c_void; 7] = [
                &qs_ptr as *const _ as *mut c_void,
                &qs_len as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &ds_len as *const _ as *mut c_void,
                &x_ptr as *const _ as *mut c_void,
                &x_len as *const _ as *mut c_void,
                &k_u32 as *const _ as *mut c_void,
            ];
            let grid_x = k_q8_blocks.div_ceil(Q8_BLOCKS_PER_CTA) as u32;
            launch_kernel(
                q8_quant_fn,
                (grid_x, 1, 1),
                (BLOCK_DIM, 1, 1),
                0,
                cu_stream,
                &mut params,
            )
            .map_err(|e| KernelError::InvalidConfig(format!("quantize_q8_1 (slot): {e}")))?;
        }

        // -- sm120_dp4a_kpar8 writing into the slot tensor ------------------------
        {
            let wt_ptr: u64 = packed.device_pointer().cu_deviceptr();
            let qs_ptr: u64 = x_qs.device_pointer().cu_deviceptr();
            let ds_ptr: u64 = x_ds.device_pointer().cu_deviceptr();
            let ou_ptr: u64 = out.device_pointer().cu_deviceptr();
            let n_u32: u32 = n as u32;
            let kb_u32: u32 = k_blocks as u32;
            let mut params: [*mut c_void; 6] = [
                &wt_ptr as *const _ as *mut c_void,
                &qs_ptr as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &ou_ptr as *const _ as *mut c_void,
                &n_u32 as *const _ as *mut c_void,
                &kb_u32 as *const _ as *mut c_void,
            ];
            launch_kernel(
                kpar_fn,
                (n as u32, 1, 1),
                (BLOCK_DIM_KPAR, 1, 1),
                128,
                cu_stream,
                &mut params,
            )
            .map_err(|e| KernelError::InvalidConfig(format!("sm120_dp4a_kpar8 slot: {e}")))?;
        }

        Ok(out.clone())
    }

    /// Oxide dp4a_kpar8 into a caller slot (non-sm120 GPUs). Quantizes into the
    /// main Q8 scratch and writes `out` on `self.stream`.
    ///
    /// # Safety
    /// `out` must not be concurrently written by another in-flight kernel
    /// (stream ordering on `self.stream` provides this for the engine's
    /// per-slot usage).
    pub unsafe fn submit_dp4a_kpar_into_slot(
        &self,
        x: &Arc<Tensor<f32>>,
        packed: &Arc<Tensor<u32>>,
        out: &Arc<Tensor<f32>>,
        n: usize,
        k_blocks: usize,
    ) -> Result<Arc<Tensor<f32>>> {
        let kpar_fn = match self.cu_q8_dp4a_kpar8 {
            Some(f) => f,
            None => return Err(KernelError::InvalidConfig("dp4a_kpar8 not loaded".into())),
        };
        let q8_quant_fn = match self.cu_q8_quantize {
            Some(f) => f,
            None => {
                return Err(KernelError::InvalidConfig(
                    "q8 quantize kernel not loaded".into(),
                ))
            }
        };

        let k = k_blocks * 256;
        let k_q8_blocks = k.div_ceil(32);

        let x_qs = match &*self.q8_qs_scratch.borrow() {
            Some(t) if t.size() >= k / 4 => t.clone(),
            _ => {
                return Err(KernelError::InvalidConfig(
                    "q8_qs_scratch not pre-allocated or too small".into(),
                ))
            }
        };
        let x_ds = match &*self.q8_ds_scratch.borrow() {
            Some(t) if t.size() >= k_q8_blocks => t.clone(),
            _ => {
                return Err(KernelError::InvalidConfig(
                    "q8_ds_scratch not pre-allocated or too small".into(),
                ))
            }
        };

        let cu_stream = self.stream.cu_stream();

        // quantize_q8_1
        {
            let qs_ptr: u64 = x_qs.device_pointer().cu_deviceptr();
            let qs_len: u64 = (k / 4) as u64;
            let ds_ptr: u64 = x_ds.device_pointer().cu_deviceptr();
            let ds_len: u64 = k_q8_blocks as u64;
            let x_ptr: u64 = x.device_pointer().cu_deviceptr();
            let x_len: u64 = x.size() as u64;
            let k_u32: u32 = k as u32;
            let mut params: [*mut c_void; 7] = [
                &qs_ptr as *const _ as *mut c_void,
                &qs_len as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &ds_len as *const _ as *mut c_void,
                &x_ptr as *const _ as *mut c_void,
                &x_len as *const _ as *mut c_void,
                &k_u32 as *const _ as *mut c_void,
            ];
            let grid_x = k_q8_blocks.div_ceil(Q8_BLOCKS_PER_CTA) as u32;
            launch_kernel(
                q8_quant_fn,
                (grid_x, 1, 1),
                (BLOCK_DIM, 1, 1),
                0,
                cu_stream,
                &mut params,
            )
            .map_err(|e| KernelError::InvalidConfig(format!("quantize_q8_1 (dp4a slot): {e}")))?;
        }

        // dp4a_kpar8 into the slot tensor
        {
            let out_ptr: u64 = out.device_pointer().cu_deviceptr();
            let out_len: u64 = n as u64;
            let qs_ptr: u64 = x_qs.device_pointer().cu_deviceptr();
            let qs_len: u64 = (k / 4) as u64;
            let ds_ptr: u64 = x_ds.device_pointer().cu_deviceptr();
            let ds_len: u64 = k_q8_blocks as u64;
            let pk_ptr: u64 = packed.device_pointer().cu_deviceptr();
            let pk_len: u64 = packed.size() as u64;
            let n_u32: u32 = n as u32;
            let kb_u32: u32 = k_blocks as u32;
            let mut params: [*mut c_void; 10] = [
                &out_ptr as *const _ as *mut c_void,
                &out_len as *const _ as *mut c_void,
                &qs_ptr as *const _ as *mut c_void,
                &qs_len as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &ds_len as *const _ as *mut c_void,
                &pk_ptr as *const _ as *mut c_void,
                &pk_len as *const _ as *mut c_void,
                &n_u32 as *const _ as *mut c_void,
                &kb_u32 as *const _ as *mut c_void,
            ];
            launch_kernel(
                kpar_fn,
                (n as u32, 1, 1),
                (BLOCK_DIM_KPAR, 1, 1),
                128,
                cu_stream,
                &mut params,
            )
            .map_err(|e| KernelError::InvalidConfig(format!("dp4a_kpar8 slot: {e}")))?;
        }

        Ok(out.clone())
    }

    /// Pre-allocate Q8_1 scratch buffers outside of CUDA graph capture.
    ///
    /// Must be called before the first `cuStreamBeginCapture` -- allocations on
    /// a capturing stream are not permitted (CUDA error 900).  The buffers are
    /// sized for the largest K and N seen across all Q4K projections in the model.
    pub fn pre_allocate_q8_scratch(&self, max_k: usize, max_n: usize) -> Result<()> {
        if self.cu_q8_quantize.is_none() {
            return Ok(());
        }
        let k_q8_blocks = max_k.div_ceil(32);
        *self.q8_qs_scratch.borrow_mut() = Some(Arc::new(
            api::zeros::<u32>(&[max_k / 4])
                .sync_on(&self.stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
        ));
        *self.q8_ds_scratch.borrow_mut() = Some(Arc::new(
            api::zeros::<u32>(&[k_q8_blocks])
                .sync_on(&self.stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
        ));
        *self.q8_out_scratch.borrow_mut() = Some(Arc::new(
            api::zeros::<f32>(&[max_n])
                .sync_on(&self.stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
        ));
        if self.cu_fused_silu.is_some() {
            *self.fused_silu_scratch.borrow_mut() = Some(Arc::new(
                api::zeros::<f32>(&[max_n])
                    .sync_on(&self.stream)
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
            ));
        }
        // When sm120 is active (uses_raw_gguf=true), K/V projections use submit_sm120_kpar_kv_into_slot
        // on stream_kv concurrently with Q on stream_main. They need their own Q8_1 scratch to
        // avoid data races. Size: same as main scratch (max_k covers all projection dims).
        if self.uses_raw_gguf {
            *self.kv_q8_qs_scratch.borrow_mut() = Some(Arc::new(
                api::zeros::<u32>(&[max_k / 4])
                    .sync_on(&self.stream)
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
            ));
            *self.kv_q8_ds_scratch.borrow_mut() = Some(Arc::new(
                api::zeros::<u32>(&[k_q8_blocks])
                    .sync_on(&self.stream)
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
            ));
        }
        Ok(())
    }

    /// Returns true when the fused gate+up SiLU kernel is compiled into the PTX AND
    /// the current upload format is repacked 42-u32 (fused silu requires repacked format).
    ///
    /// When `uses_raw_gguf == true` (v4 sm_120 kernel active), fused silu is disabled
    /// and the engine falls back to two separate GEMVs + element-wise SiLU-mul.
    pub fn has_fused_silu(&self) -> bool {
        !self.uses_raw_gguf && self.cu_fused_silu.is_some() && self.cu_q8_quantize.is_some()
    }

    /// Returns true when the sm_120 hand-tuned fused gate+up+SiLU kernel is
    /// available AND the weight format matches what it parses.
    ///
    /// The sm_120 fused kernel reads the REPACKED 42-u32 format (168 B/block)
    /// -- PORTED to the native 36-u32/144 B raw GGUF format on 2026-10-28
    /// (scale extraction mirrors q4k_gemv_v4_ptx's branchless 6-bit unpack;
    /// d/dmin convert via cvt.f32.f16). The old repacked-42-u32 requirement
    /// mismatched the sm_120 weight upload (uses_raw_gguf) and bypassed the
    /// kernel on Blackwell; before the port it misparsed every block and
    /// read past the tensor end, producing NaN (found via TEMPURA_DEBUG_NAN:
    /// first NaN at L0 gate-silu, 12262/14336).
    pub fn has_sm120_fused_silu(&self) -> bool {
        self.uses_raw_gguf && self.cu_sm120_fused_silu.is_some() && self.cu_q8_quantize.is_some()
    }

    /// Returns true when the Q8_1 quantize + integer GEMV path is compiled into the PTX.
    pub fn has_q8_path(&self) -> bool {
        self.cu_q8_quantize.is_some()
            && (self.cu_q8_dp4a.is_some()
                || self.cu_q8_dp4a_kpar4.is_some()
                || self.cu_q8_gemv.is_some())
    }

    /// Returns true when the sm_120 kpar kernel is loaded and selected.
    pub fn has_sm120_kpar(&self) -> bool {
        self.cu_sm120_dp4a_kpar8.is_some()
            && self
                .kpar_dispatch
                .as_ref()
                .map(|v| v.min_cc >= 1200)
                .unwrap_or(false)
    }

    /// Returns true when the sm_120 batch GEMV kernel is loaded (static smem, Blackwell-safe).
    /// DISABLED for graph dispatch (2026-11-16): the PTX is M=2-harcoded and
    /// never numerically validated; with streamk/mma_batch also disabled
    /// (nibble-layout bugs, see has_mma_batch), routing all-Q4K models
    /// through it would panic at m != 2. Those models now take the no-graph
    /// path (which has the bit-identical kpar8 batch kernel). Re-enable only
    /// after validation + a general-M rewrite.
    pub fn has_sm120_batch(&self) -> bool {
        false
    }

    /// Returns true when the sm_120 MMA batch GEMM kernel is loaded (INT8 tensor cores).
    /// RE-ENABLED 2026-11-16f: the Q4K sub-block layout misparse is FIXED
    /// (byte group mw>>1 with hi-nibble select on odd mw; raw nibble 0..15
    /// and raw 6-bit scales -- the kpar8 convention) and bench-probe-q4k-batch
    /// now gates the kernel at <= 1e-5 max rel error vs the per-row kpar8
    /// reference on random native-GGUF blocks (sum-order-only divergence;
    /// the broken version measured 12-31%). NOT bit-identical to the per-row
    /// GEMV: only dispatch where the batch composition is fixed per capture
    /// (the equal-position graph paths) -- never a ragged/no-graph serving
    /// path, whose composition-invariance contract requires bit-identity.
    pub fn has_mma_batch(&self) -> bool {
        self.uses_raw_gguf && self.cu_mma_batch.is_some()
    }

    /// Returns true when the sm_120 stream-K batch GEMM kernel is loaded.
    /// RE-ENABLED 2026-11-16f: same fix + probe gate as has_mma_batch (see
    /// there). Same dispatch rule: graph paths only.
    pub fn has_streamk_batch(&self) -> bool {
        self.uses_raw_gguf && self.cu_streamk.is_some()
    }

    /// Returns true when the sm_120 LARGE-m MMA batch kernel (m <= 128,
    /// weights read once per launch) is loaded. Per-row numerics are
    /// bitwise-equal to `q4k_mma_batch_sm120` (same accumulation order);
    /// like it, NOT bit-identical to the per-row kpar8 GEMV (f32 sum-order
    /// only, probe-gated <= 1e-5).
    pub fn has_mma128_batch(&self) -> bool {
        self.uses_raw_gguf && self.cu_mma128_batch.is_some()
    }

    /// Returns true when the sm_120 WIDE-neuron mma128 kernel
    /// (64 neurons/block, warp-owned; m <= 128; weights once per launch)
    /// is loaded. Sum-order-only divergence from mma128 (sequential
    /// (kb, mw) accumulation, no 8-warp stripe) -- probe-gated <= 1e-5
    /// vs the per-row kpar8 reference, NOT bitwise vs mma16/mma128.
    /// Requires N % 64 == 0 (dispatch-side guard).
    pub fn has_mma128w_batch(&self) -> bool {
        self.uses_raw_gguf && self.cu_mma128w_batch.is_some()
    }

    /// Returns true when the sm_120 MMQ-structured batch kernel is loaded
    /// (128 neurons x 32 tokens per CTA, smem-staged operands, f16 scale
    /// pre-extraction -- the llama.cpp-mmq numerics class; see
    /// q4k_mmq_batch_sm120_ptx). Requires n % 128 == 0 at call time.
    pub fn has_mmq_batch(&self) -> bool {
        self.uses_raw_gguf && self.cu_mmq_batch.is_some()
    }

    /// Returns true when the mmq grid.z k-split path is available (main
    /// entry + the fixed-order split reduce entry). The engine uses this
    /// for grid fill on small-n shapes (q/o/k_proj).
    pub fn has_mmq_split_batch(&self) -> bool {
        self.uses_raw_gguf && self.cu_mmq_batch.is_some() && self.cu_mmq_reduce.is_some()
    }

    /// SM count of the device this loader runs on (the grid-fill heuristic
    /// input for the mmq k-split).
    pub fn sm_count(&self) -> u32 {
        self.sm_count
    }

    /// Returns true when the sm_120 M-row batch kpar8 kernel is loaded.
    /// This is the CORRECT general-M batch kernel: per-row math is
    /// bit-identical to the per-row kpar8 GEMV (unlike mma_batch/streamk,
    /// which misparse the Q4K sub-block nibble layout -- see
    /// bench-probe-q4k-batch: 12-31% rel error vs the kpar8 reference).
    pub fn has_sm120_kpar_batch(&self) -> bool {
        self.cu_sm120_kpar_batch.is_some() && self.cu_q8_quantize.is_some()
    }

    /// Batched Q4K+Q8_1 GEMV on sm_120: quantize M rows then launch grid=(N,M,1).
    ///
    /// Avoids the CUDA error 719 crash from oxide sm_80 dynamic-smem batch kernels on Blackwell.
    /// The M activation rows in `x` are quantized in one `quantize_q8_1` call (k_total=M*K),
    /// producing contiguous act_qs/act_ds arrays that the batch PTX kernel strides into by row.
    ///
    /// `x` must be a flat [m * k] f32 tensor (row-major, k = k_blocks * 256).
    pub fn forward_sm120_batch_d2d(
        &self,
        x: &Arc<Tensor<f32>>,      // [m * k] row-major activations
        packed: &Arc<Tensor<u32>>, // [n * k_blocks * 36] native GGUF Q4K weights
        m: usize,
        n: usize,
        k_blocks: usize,
    ) -> Result<Arc<Tensor<f32>>> {
        let batch_fn = match self.cu_sm120_batch {
            Some(f) => f,
            None => return Err(KernelError::InvalidConfig("sm120_batch not loaded".into())),
        };
        // The sm120 batch PTX is M=2 HARDCODED (q4k_batch_sm120_ptx.rs:
        // "param_m_rows not read (M=2 hardcoded)" -- it unconditionally
        // reads a row-1 activation base and writes row-1 outputs at
        // out[n..2n]).  Calling it with m != 2 reads activations past the
        // quantize scratch and WRITES past the [m*n] output tensor --
        // silent neighbor corruption in the cudaMallocAsync pool (found
        // by the pooled-ppl m=1 NaN hunt: deterministic, allocation-
        // layout-dependent NaN/garbage).  Refuse any m != 2 here so no
        // caller can misuse the kernel; general-M batches must use the
        // stream-K / MMA batch kernels or the per-row fallback.
        if m != 2 {
            return Err(KernelError::InvalidConfig(format!(
                "forward_sm120_batch_d2d: the sm120 batch kernel is M=2 \
                 hardcoded (param_m_rows is not read); got m={m}.  Use the \
                 stream-K/MMA batch kernels or the per-row GEMV fallback."
            )));
        }
        let q8_quant_fn = match self.cu_q8_quantize {
            Some(f) => f,
            None => {
                return Err(KernelError::InvalidConfig(
                    "q8 quantize kernel not loaded".into(),
                ))
            }
        };

        let k = k_blocks * 256;
        let k_total = m * k;
        let k_q8_blocks_total = k_total.div_ceil(32); // m * k_blocks * 8

        let cu_stream = self.stream.cu_stream();

        // Allocate Q8_1 scratch for M rows.
        let x_qs = Arc::new(
            api::zeros::<u32>(&[k_total / 4])
                .sync_on(&self.stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
        );
        let x_ds = Arc::new(
            api::zeros::<u32>(&[k_q8_blocks_total])
                .sync_on(&self.stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
        );
        let out = Arc::new(
            api::zeros::<f32>(&[m * n])
                .sync_on(&self.stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
        );

        // Quantize M*K activations in one call.
        {
            let qs_ptr: u64 = x_qs.device_pointer().cu_deviceptr();
            let qs_len: u64 = (k_total / 4) as u64;
            let ds_ptr: u64 = x_ds.device_pointer().cu_deviceptr();
            let ds_len: u64 = k_q8_blocks_total as u64;
            let x_ptr: u64 = x.device_pointer().cu_deviceptr();
            let x_len: u64 = x.size() as u64;
            let k_u32: u32 = k_total as u32;
            let mut params: [*mut c_void; 7] = [
                &qs_ptr as *const _ as *mut c_void,
                &qs_len as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &ds_len as *const _ as *mut c_void,
                &x_ptr as *const _ as *mut c_void,
                &x_len as *const _ as *mut c_void,
                &k_u32 as *const _ as *mut c_void,
            ];
            let grid_x = k_q8_blocks_total.div_ceil(Q8_BLOCKS_PER_CTA) as u32;
            unsafe {
                launch_kernel(
                    q8_quant_fn,
                    (grid_x, 1, 1),
                    (BLOCK_DIM, 1, 1),
                    0,
                    cu_stream,
                    &mut params,
                )
            }
            .map_err(|e| KernelError::InvalidConfig(format!("quantize_q8_1 batch: {e}")))?;
        }

        // Launch sm120 batch kernel v2: grid=(n, 1, 1) -- one block per output
        // neuron, weights read ONCE and shared across all M activation rows.
        {
            let wt_ptr: u64 = packed.device_pointer().cu_deviceptr();
            let qs_ptr: u64 = x_qs.device_pointer().cu_deviceptr();
            let ds_ptr: u64 = x_ds.device_pointer().cu_deviceptr();
            let ou_ptr: u64 = out.device_pointer().cu_deviceptr();
            let n_u32: u32 = n as u32;
            let kb_u32: u32 = k_blocks as u32;
            let m_u32: u32 = m as u32;
            let mut params: [*mut c_void; 7] = [
                &wt_ptr as *const _ as *mut c_void,
                &qs_ptr as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &ou_ptr as *const _ as *mut c_void,
                &n_u32 as *const _ as *mut c_void,
                &kb_u32 as *const _ as *mut c_void,
                &m_u32 as *const _ as *mut c_void,
            ];
            unsafe {
                launch_kernel(
                    batch_fn,
                    (n_u32, 1, 1),
                    (BLOCK_DIM_KPAR, 1, 1),
                    128,
                    cu_stream,
                    &mut params,
                )
            }
            .map_err(|e| KernelError::InvalidConfig(format!("sm120_batch q4k gemv: {e}")))?;
        }

        unsafe {
            self.stream
                .synchronize()
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
        }
        Ok(out)
    }

    /// Graph-capture-safe variant of `forward_sm120_batch_d2d`.
    ///
    /// Accepts pre-allocated Q8_1 scratch tensors and a pre-allocated output
    /// tensor -- no device allocations or stream synchronisations are performed
    /// inside this method, so it can be called within a `cuStreamBeginCapture`
    /// region.
    ///
    /// `x`      -- flat `[m * k]` f32 activations (row-major, k = k_blocks * 256).
    /// `packed` -- `[n * k_blocks * 36]` native GGUF Q4K weights.
    /// `x_qs`   -- pre-allocated `[m * k / 4]` u32 Q8_1 quantise scratch.
    /// `x_ds`   -- pre-allocated `[ceil(m*k/32)]` u32 Q8_1 scale scratch.
    /// `out`    -- pre-allocated `[m * n]` f32 output tensor (written in-place).
    pub fn forward_sm120_batch_d2d_into(
        &self,
        x: &Arc<Tensor<f32>>,
        packed: &Arc<Tensor<u32>>,
        m: usize,
        n: usize,
        k_blocks: usize,
        x_qs: &Arc<Tensor<u32>>,
        x_ds: &Arc<Tensor<u32>>,
        out: &Arc<Tensor<f32>>,
    ) -> Result<()> {
        let batch_fn = match self.cu_sm120_batch {
            Some(f) => f,
            None => return Err(KernelError::InvalidConfig("sm120_batch not loaded".into())),
        };
        // M=2 hardcoded PTX -- see forward_sm120_batch_d2d.  m != 2 would
        // read past the quantize scratch and write past `out`.
        if m != 2 {
            return Err(KernelError::InvalidConfig(format!(
                "forward_sm120_batch_d2d_into: the sm120 batch kernel is \
                 M=2 hardcoded; got m={m}"
            )));
        }
        let q8_quant_fn = match self.cu_q8_quantize {
            Some(f) => f,
            None => {
                return Err(KernelError::InvalidConfig(
                    "q8 quantize kernel not loaded".into(),
                ))
            }
        };

        let k = k_blocks * 256;
        let k_total = m * k;
        let k_q8_blocks_total = k_total.div_ceil(32);

        let cu_stream = self.stream.cu_stream();

        // Quantize M*K activations in one call (async -- no stream sync).
        {
            let qs_ptr: u64 = x_qs.device_pointer().cu_deviceptr();
            let qs_len: u64 = (k_total / 4) as u64;
            let ds_ptr: u64 = x_ds.device_pointer().cu_deviceptr();
            let ds_len: u64 = k_q8_blocks_total as u64;
            let x_ptr: u64 = x.device_pointer().cu_deviceptr();
            let x_len: u64 = x.size() as u64;
            let k_u32: u32 = k_total as u32;
            let mut params: [*mut c_void; 7] = [
                &qs_ptr as *const _ as *mut c_void,
                &qs_len as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &ds_len as *const _ as *mut c_void,
                &x_ptr as *const _ as *mut c_void,
                &x_len as *const _ as *mut c_void,
                &k_u32 as *const _ as *mut c_void,
            ];
            let grid_x = k_q8_blocks_total.div_ceil(Q8_BLOCKS_PER_CTA) as u32;
            unsafe {
                launch_kernel(
                    q8_quant_fn,
                    (grid_x, 1, 1),
                    (BLOCK_DIM, 1, 1),
                    0,
                    cu_stream,
                    &mut params,
                )
            }
            .map_err(|e| KernelError::InvalidConfig(format!("quantize_q8_1 batch _into: {e}")))?;
        }

        // Launch sm120 batch kernel v2: grid=(n, 1, 1) -- one block per output
        // neuron, weights read ONCE and shared across all M activation rows.
        {
            let wt_ptr: u64 = packed.device_pointer().cu_deviceptr();
            let qs_ptr: u64 = x_qs.device_pointer().cu_deviceptr();
            let ds_ptr: u64 = x_ds.device_pointer().cu_deviceptr();
            let ou_ptr: u64 = out.device_pointer().cu_deviceptr();
            let n_u32: u32 = n as u32;
            let kb_u32: u32 = k_blocks as u32;
            let m_u32: u32 = m as u32;
            let mut params: [*mut c_void; 7] = [
                &wt_ptr as *const _ as *mut c_void,
                &qs_ptr as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &ou_ptr as *const _ as *mut c_void,
                &n_u32 as *const _ as *mut c_void,
                &kb_u32 as *const _ as *mut c_void,
                &m_u32 as *const _ as *mut c_void,
            ];
            unsafe {
                launch_kernel(
                    batch_fn,
                    (n_u32, 1, 1),
                    (BLOCK_DIM_KPAR, 1, 1),
                    128,
                    cu_stream,
                    &mut params,
                )
            }
            .map_err(|e| KernelError::InvalidConfig(format!("sm120_batch q4k gemv _into: {e}")))?;
        }

        // No stream.synchronize() -- caller owns the sync (graph launch or explicit sync).
        Ok(())
    }

    /// Graph-capture-safe INT8 tensor-core batch GEMM using mma.sync.aligned.m16n8k32.
    ///
    /// Requires pre-quantized Q8_1 scratch (`x_qs`, `x_ds`) and pre-allocated output `out`.
    /// No device allocations or stream synchronisations inside -- safe for CUDA graph capture.
    ///
    /// `x`       -- flat [m * k] f32 activations (row-major, k = k_blocks * 256).
    /// `packed`  -- [n * k_blocks * 36] native GGUF Q4K weights (uses_raw_gguf=true required).
    /// `x_qs`    -- pre-allocated [m * k / 4] u32 Q8_1 INT8 scratch (from q8_quantize).
    /// `x_ds`    -- pre-allocated [ceil(m*k/32)] u32 Q8_1 scale scratch.
    /// `out`     -- pre-allocated [m * n] f32 output (written in-place, MUST be zeroed before
    ///              graph capture since the kernel accumulates via smem, not direct global write).
    pub fn forward_mma_batch_d2d_into(
        &self,
        x: &Arc<Tensor<f32>>,
        packed: &Arc<Tensor<u32>>,
        m: usize,
        n: usize,
        k_blocks: usize,
        x_qs: &Arc<Tensor<u32>>,
        x_ds: &Arc<Tensor<u32>>,
        out: &Arc<Tensor<f32>>,
    ) -> Result<()> {
        let mma_fn = match self.cu_mma_batch {
            Some(f) => f,
            None => return Err(KernelError::InvalidConfig("mma_batch not loaded".into())),
        };
        let q8_quant_fn = match self.cu_q8_quantize {
            Some(f) => f,
            None => {
                return Err(KernelError::InvalidConfig(
                    "q8 quantize kernel not loaded".into(),
                ))
            }
        };

        let k = k_blocks * 256;
        let k_total = m * k;
        let k_q8_blocks_total = k_total.div_ceil(32);

        let cu_stream = self.stream.cu_stream();

        // Quantize M*K activations in one call (async).
        {
            let qs_ptr: u64 = x_qs.device_pointer().cu_deviceptr();
            let qs_len: u64 = (k_total / 4) as u64;
            let ds_ptr: u64 = x_ds.device_pointer().cu_deviceptr();
            let ds_len: u64 = k_q8_blocks_total as u64;
            let x_ptr: u64 = x.device_pointer().cu_deviceptr();
            let x_len: u64 = x.size() as u64;
            let k_u32: u32 = k_total as u32;
            let mut params: [*mut c_void; 7] = [
                &qs_ptr as *const _ as *mut c_void,
                &qs_len as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &ds_len as *const _ as *mut c_void,
                &x_ptr as *const _ as *mut c_void,
                &x_len as *const _ as *mut c_void,
                &k_u32 as *const _ as *mut c_void,
            ];
            let grid_x = k_q8_blocks_total.div_ceil(Q8_BLOCKS_PER_CTA) as u32;
            unsafe {
                launch_kernel(
                    q8_quant_fn,
                    (grid_x, 1, 1),
                    (BLOCK_DIM, 1, 1),
                    0,
                    cu_stream,
                    &mut params,
                )
            }
            .map_err(|e| KernelError::InvalidConfig(format!("quantize_q8_1 mma_batch: {e}")))?;
        }

        // Launch MMA batch kernel:
        // Grid: (ceil(n/8), 1, 1), Block: (256, 1, 1) -- 8 warps (see below).
        {
            let wt_ptr: u64 = packed.device_pointer().cu_deviceptr();
            let qs_ptr: u64 = x_qs.device_pointer().cu_deviceptr();
            let ds_ptr: u64 = x_ds.device_pointer().cu_deviceptr();
            let ou_ptr: u64 = out.device_pointer().cu_deviceptr();
            let n_u32: u32 = n as u32;
            let kb_u32: u32 = k_blocks as u32;
            let m_u32: u32 = m as u32;
            let mut params: [*mut c_void; 7] = [
                &wt_ptr as *const _ as *mut c_void,
                &qs_ptr as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &ou_ptr as *const _ as *mut c_void,
                &n_u32 as *const _ as *mut c_void,
                &kb_u32 as *const _ as *mut c_void,
                &m_u32 as *const _ as *mut c_void,
            ];
            let grid_x = n_u32.div_ceil(8);
            // 8 warps: the PTX stripes the 8 sub-blocks per k-block across
            // 8 warps ((kb*8+mw) % 8 == warp_id) and the reduction sums 8
            // per-warp partials -- block dim must be 256. (Pre-existing
            // mismatch fixed in the mma16-mask round: this launch site
            // still carried the 4-warp occupancy pick from before the
            // 2026-11-17 8-warp conversion -- 1b626bd8 fixed only the
            // _rows sibling -- so a launch here would have run half the
            // k-range on uninit smem partials. Unreachable in production
            // while streamk loads first at both call sites; gated by the
            // q4k-mma16-partial-tile repro's _into bit-identity arm.)
            let block_dim = 256u32;
            unsafe {
                launch_kernel(
                    mma_fn,
                    (grid_x, 1, 1),
                    (block_dim, 1, 1),
                    0, // no dynamic smem (uses static smem in PTX)
                    cu_stream,
                    &mut params,
                )
            }
            .map_err(|e| KernelError::InvalidConfig(format!("mma_batch q4k gemm: {e}")))?;
        }

        // No stream.synchronize() -- caller owns the sync.
        Ok(())
    }

    /// Row-offset variant of [`Self::forward_mma_batch_d2d_into`] for ragged
    /// batches larger than the kernel's 16-row m16 tile capacity.
    ///
    /// Computes rows `[x_row, x_row + m)` of X into rows `[out_row, out_row + m)`
    /// of OUT against the SAME packed weights. The kernel's per-row math is
    /// independent of the row window (each output row depends only on its own
    /// activation row -- activation loads are predicated on `d_row < m`), so
    /// chunking leaves every row's numerics identical to a smaller batch: no
    /// batch-composition dependence. `m` must be in 1..=16.
    pub fn forward_mma_batch_d2d_rows(
        &self,
        x: &Arc<Tensor<f32>>,
        x_row: usize,
        packed: &Arc<Tensor<u32>>,
        out: &Arc<Tensor<f32>>,
        out_row: usize,
        m: usize,
        n: usize,
        k_blocks: usize,
        x_qs: &Arc<Tensor<u32>>,
        x_ds: &Arc<Tensor<u32>>,
    ) -> Result<()> {
        if m == 0 || m > 16 {
            return Err(KernelError::InvalidConfig(format!(
                "forward_mma_batch_d2d_rows: m must be in 1..=16 (m16n8k32 tile); got {m}"
            )));
        }
        let k = k_blocks * 256;
        let row_bytes = k * 4;
        let x_row_bytes = x_row * row_bytes;
        let out_row_bytes = out_row * n * 4;
        if x_row_bytes + m * row_bytes > x.size() * 4 {
            return Err(KernelError::InvalidConfig(format!(
                "forward_mma_batch_d2d_rows: x slice [{x_row}, {}+{m}) x {k} exceeds \
                 tensor ({} f32)",
                x_row,
                x.size()
            )));
        }
        if out_row_bytes + m * n * 4 > out.size() * 4 {
            return Err(KernelError::InvalidConfig(format!(
                "forward_mma_batch_d2d_rows: out slice [{out_row}, {}+{m}) x {n} \
                 exceeds tensor ({} f32)",
                out_row,
                out.size()
            )));
        }

        let mma_fn = match self.cu_mma_batch {
            Some(f) => f,
            None => return Err(KernelError::InvalidConfig("mma_batch not loaded".into())),
        };
        let q8_quant_fn = match self.cu_q8_quantize {
            Some(f) => f,
            None => {
                return Err(KernelError::InvalidConfig(
                    "q8 quantize kernel not loaded".into(),
                ))
            }
        };

        let k_total = m * k;
        let k_q8_blocks_total = k_total.div_ceil(32);
        let cu_stream = self.stream.cu_stream();

        // Quantize the chunk's m*K activations in one call (async), offset to
        // the chunk's first row.
        {
            let qs_ptr: u64 = x_qs.device_pointer().cu_deviceptr();
            let qs_len: u64 = (k_total / 4) as u64;
            let ds_ptr: u64 = x_ds.device_pointer().cu_deviceptr();
            let ds_len: u64 = k_q8_blocks_total as u64;
            let x_ptr: u64 = x.device_pointer().cu_deviceptr() + x_row_bytes as u64;
            let x_len: u64 = x.size() as u64 - (x_row_bytes / 4) as u64;
            let k_u32: u32 = k_total as u32;
            let mut params: [*mut c_void; 7] = [
                &qs_ptr as *const _ as *mut c_void,
                &qs_len as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &ds_len as *const _ as *mut c_void,
                &x_ptr as *const _ as *mut c_void,
                &x_len as *const _ as *mut c_void,
                &k_u32 as *const _ as *mut c_void,
            ];
            let grid_x = k_q8_blocks_total.div_ceil(Q8_BLOCKS_PER_CTA) as u32;
            unsafe {
                launch_kernel(
                    q8_quant_fn,
                    (grid_x, 1, 1),
                    (BLOCK_DIM, 1, 1),
                    0,
                    cu_stream,
                    &mut params,
                )
            }
            .map_err(|e| {
                KernelError::InvalidConfig(format!("quantize_q8_1 mma_batch rows: {e}"))
            })?;
        }

        // Launch MMA batch kernel: grid (ceil(n/8), 1, 1), block (warps*32, 1, 1).
        {
            let wt_ptr: u64 = packed.device_pointer().cu_deviceptr();
            let qs_ptr: u64 = x_qs.device_pointer().cu_deviceptr();
            let ds_ptr: u64 = x_ds.device_pointer().cu_deviceptr();
            let ou_ptr: u64 = out.device_pointer().cu_deviceptr() + out_row_bytes as u64;
            let n_u32: u32 = n as u32;
            let kb_u32: u32 = k_blocks as u32;
            let m_u32: u32 = m as u32;
            let mut params: [*mut c_void; 7] = [
                &wt_ptr as *const _ as *mut c_void,
                &qs_ptr as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &ou_ptr as *const _ as *mut c_void,
                &n_u32 as *const _ as *mut c_void,
                &kb_u32 as *const _ as *mut c_void,
                &m_u32 as *const _ as *mut c_void,
            ];
            let grid_x = n_u32.div_ceil(8);
            // 8 warps: the PTX stripes the 8 sub-blocks per k-block across
            // 8 warps ((kb*8+mw) % 8 == warp_id) and the reduction sums 8
            // per-warp partials -- block dim must be 256.
            let block_dim = 256u32;
            unsafe {
                launch_kernel(
                    mma_fn,
                    (grid_x, 1, 1),
                    (block_dim, 1, 1),
                    0, // static smem in PTX
                    cu_stream,
                    &mut params,
                )
            }
            .map_err(|e| KernelError::InvalidConfig(format!("mma_batch q4k gemm rows: {e}")))?;
        }

        // No stream.synchronize() -- caller owns the sync.
        Ok(())
    }

    /// LARGE-m MMA batch GEMM (m in 1..=128): the m16n8k32 tensor-core path
    /// with the weight matrix read ONCE per launch (8 statically-unrolled
    /// m16 tiles, register accumulators). Per-row numerics are
    /// bitwise-equal to [`Self::forward_mma_batch_d2d_rows`] on the same
    /// rows -- same fragment mapping, same warp stripe, same per-row f32
    /// accumulation order -- so chunking a batch of M > 128 rows into
    /// ceil(M/128) launches is batch-composition-invariant.
    ///
    /// `x` is flat [m_total * k] f32 row-major (window at `x_row`);
    /// `packed` is native GGUF Q4K [n * k_blocks * 36 u32];
    /// `x_qs`/`x_ds` are Q8_1 scratch for the window's m rows
    /// (m * k / 4 u32 and m * k / 32 u32); `out` is [m_total * n] f32
    /// (rows at `out_row`).
    /// Quantize the `rows` f32 activation rows starting at `x_row` of `x`
    /// (row length `k`) into the Q8_1 scratch `x_qs` [rows * k / 4 u32] and
    /// `x_ds` [rows * k / 32 u32] (f16 scale in the low 16 bits), using the
    /// same `quantize_q8_1` kernel the batch GEMV paths use. Public so the
    /// Q6K mma128 route (oxide_q6k_gemv_host) can share the exact same
    /// activation format.
    pub fn quantize_q8_1_window(
        &self,
        x: &Arc<Tensor<f32>>,
        x_row: usize,
        x_qs: &Arc<Tensor<u32>>,
        x_ds: &Arc<Tensor<u32>>,
        rows: usize,
        k: usize,
    ) -> Result<()> {
        let q8_quant_fn = match self.cu_q8_quantize {
            Some(f) => f,
            None => {
                return Err(KernelError::InvalidConfig(
                    "q8 quantize kernel not loaded".into(),
                ))
            }
        };
        let k_total = rows * k;
        let k_q8_blocks_total = k_total.div_ceil(32);
        let cu_stream = self.stream.cu_stream();
        let x_row_bytes = x_row * k * 4;
        let qs_ptr: u64 = x_qs.device_pointer().cu_deviceptr();
        let qs_len: u64 = (k_total / 4) as u64;
        let ds_ptr: u64 = x_ds.device_pointer().cu_deviceptr();
        let ds_len: u64 = k_q8_blocks_total as u64;
        let x_ptr: u64 = x.device_pointer().cu_deviceptr() + x_row_bytes as u64;
        let x_len: u64 = x.size() as u64 - (x_row_bytes / 4) as u64;
        let k_u32: u32 = k_total as u32;
        let mut params: [*mut c_void; 7] = [
            &qs_ptr as *const _ as *mut c_void,
            &qs_len as *const _ as *mut c_void,
            &ds_ptr as *const _ as *mut c_void,
            &ds_len as *const _ as *mut c_void,
            &x_ptr as *const _ as *mut c_void,
            &x_len as *const _ as *mut c_void,
            &k_u32 as *const _ as *mut c_void,
        ];
        // 2026-11-28: each warp owns 4 Q8_1 blocks (8 lanes per block, 4
        // elements per lane) -- see Q8_BLOCKS_PER_CTA and the
        // quantize_q8_1 kernel doc comment. Unified 2026-12-28: this was
        // the ONLY blocks/16 site while the batch sites ran blocks/4
        // relics of the 32-lane kernel -- the two geometries silently
        // coexisting is what turned a stale embed into the m>16
        // whole-window false alarm (#23).
        let grid_x = k_q8_blocks_total.div_ceil(Q8_BLOCKS_PER_CTA) as u32;
        unsafe {
            launch_kernel(
                q8_quant_fn,
                (grid_x, 1, 1),
                (BLOCK_DIM, 1, 1),
                0,
                cu_stream,
                &mut params,
            )
        }
        .map_err(|e| KernelError::InvalidConfig(format!("quantize_q8_1_window: {e}")))?;
        Ok(())
    }

    pub fn forward_mma128_batch_d2d_rows(
        &self,
        x: &Arc<Tensor<f32>>,
        x_row: usize,
        packed: &Arc<Tensor<u32>>,
        out: &Arc<Tensor<f32>>,
        out_row: usize,
        m: usize,
        n: usize,
        k_blocks: usize,
        x_qs: &Arc<Tensor<u32>>,
        x_ds: &Arc<Tensor<u32>>,
    ) -> Result<()> {
        if m == 0 || m > 128 {
            return Err(KernelError::InvalidConfig(format!(
                "forward_mma128_batch_d2d_rows: m must be in 1..=128 (8 m16 tiles); got {m}"
            )));
        }
        let k = k_blocks * 256;
        let row_bytes = k * 4;
        let x_row_bytes = x_row * row_bytes;
        let out_row_bytes = out_row * n * 4;
        if x_row_bytes + m * row_bytes > x.size() * 4 {
            return Err(KernelError::InvalidConfig(format!(
                "forward_mma128_batch_d2d_rows: x slice [{x_row}, {}+{m}) x {k} exceeds \
                 tensor ({} f32)",
                x_row,
                x.size()
            )));
        }
        if out_row_bytes + m * n * 4 > out.size() * 4 {
            return Err(KernelError::InvalidConfig(format!(
                "forward_mma128_batch_d2d_rows: out slice [{out_row}, {}+{m}) x {n} \
                 exceeds tensor ({} f32)",
                out_row,
                out.size()
            )));
        }
        let mma_fn = match self.cu_mma128_batch {
            Some(f) => f,
            None => return Err(KernelError::InvalidConfig("mma128_batch not loaded".into())),
        };
        let cu_stream = self.stream.cu_stream();
        self.quantize_q8_1_window(x, x_row, x_qs, x_ds, m, k)?;

        // Launch MMA128 kernel: grid (ceil(n/8), 1, 1), block (256, 1, 1).
        {
            let wt_ptr: u64 = packed.device_pointer().cu_deviceptr();
            let qs_ptr: u64 = x_qs.device_pointer().cu_deviceptr();
            let ds_ptr: u64 = x_ds.device_pointer().cu_deviceptr();
            let ou_ptr: u64 = out.device_pointer().cu_deviceptr() + out_row_bytes as u64;
            let n_u32: u32 = n as u32;
            let kb_u32: u32 = k_blocks as u32;
            let m_u32: u32 = m as u32;
            let mut params: [*mut c_void; 7] = [
                &wt_ptr as *const _ as *mut c_void,
                &qs_ptr as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &ou_ptr as *const _ as *mut c_void,
                &n_u32 as *const _ as *mut c_void,
                &kb_u32 as *const _ as *mut c_void,
                &m_u32 as *const _ as *mut c_void,
            ];
            let grid_x = n_u32.div_ceil(8);
            // 8 warps, 256 threads: the PTX stripes the 8 sub-blocks per
            // k-block across 8 warps and reduces 8 per-warp partials.
            let block_dim = 256u32;
            unsafe {
                launch_kernel(
                    mma_fn,
                    (grid_x, 1, 1),
                    (block_dim, 1, 1),
                    0, // static smem in PTX
                    cu_stream,
                    &mut params,
                )
            }
            .map_err(|e| KernelError::InvalidConfig(format!("mma128_batch q4k gemm rows: {e}")))?;
        }

        // No stream.synchronize() -- caller owns the sync.
        Ok(())
    }

    /// WIDE-neuron mma128 batch GEMM (q4k_mma128w_batch_sm120):
    /// 64 neurons per block (8 warps x 8 neurons, warp-owned), m <= 128,
    /// weights read once per launch. Requires `n % 64 == 0`.
    ///
    /// grid.y splits the row range (row_span = 128 / grid.y, multiple of
    /// 16) so small-N shapes still fill the SMs; activation traffic is
    /// independent of grid.y (each block reads only its row_span of A).
    ///
    /// Per-row numerics: same fp op sequence as mma128 but a sequential
    /// (kb, mw) accumulation order (one warp per neuron octet, no stripe
    /// reduction) -- NOT bitwise vs mma16/mma128; <= 1e-5 vs kpar8.
    pub fn forward_mma128w_batch_d2d_rows(
        &self,
        x: &Arc<Tensor<f32>>,
        x_row: usize,
        packed: &Arc<Tensor<u32>>,
        out: &Arc<Tensor<f32>>,
        out_row: usize,
        m: usize,
        n: usize,
        k_blocks: usize,
        x_qs: &Arc<Tensor<u32>>,
        x_ds: &Arc<Tensor<u32>>,
    ) -> Result<()> {
        if m == 0 || m > 128 {
            return Err(KernelError::InvalidConfig(format!(
                "forward_mma128w_batch_d2d_rows: m must be in 1..=128 (8 m16 tiles); got {m}"
            )));
        }
        if n % 64 != 0 {
            return Err(KernelError::InvalidConfig(format!(
                "forward_mma128w_batch_d2d_rows: n must be a multiple of 64; got {n}"
            )));
        }
        let k = k_blocks * 256;
        let row_bytes = k * 4;
        let x_row_bytes = x_row * row_bytes;
        let out_row_bytes = out_row * n * 4;
        if x_row_bytes + m * row_bytes > x.size() * 4 {
            return Err(KernelError::InvalidConfig(format!(
                "forward_mma128w_batch_d2d_rows: x slice [{x_row}, {}+{m}) x {k} exceeds \
                 tensor ({} f32)",
                x_row,
                x.size()
            )));
        }
        if out_row_bytes + m * n * 4 > out.size() * 4 {
            return Err(KernelError::InvalidConfig(format!(
                "forward_mma128w_batch_d2d_rows: out slice [{out_row}, {}+{m}) x {n} \
                 exceeds tensor ({} f32)",
                out_row,
                out.size()
            )));
        }
        let mma_fn = match self.cu_mma128w_batch {
            Some(f) => f,
            None => {
                return Err(KernelError::InvalidConfig(
                    "mma128w_batch not loaded".into(),
                ))
            }
        };
        let cu_stream = self.stream.cu_stream();
        self.quantize_q8_1_window(x, x_row, x_qs, x_ds, m, k)?;

        // grid.y heuristic: swept 2026-11-18 (GY 1/2/4/8 x all shapes); the
        // smallest grid_y with n_tiles * grid_y >= ~256 blocks is best at
        // every shape (q/o 4, k_proj 8, gate/up 2, down 4).
        let n_tiles_x = (n / 64) as u32;
        let mut grid_y = 1u32;
        while grid_y < 8 && n_tiles_x * grid_y < 256 {
            grid_y *= 2;
        }
        if let Ok(gy) = std::env::var("TEMPURA_Q4K_WIDE_GY") {
            if let Ok(gy) = gy.trim().parse::<u32>() {
                grid_y = gy.clamp(1, 8);
            }
        }
        let row_span = 128 / grid_y;

        {
            let wt_ptr: u64 = packed.device_pointer().cu_deviceptr();
            let qs_ptr: u64 = x_qs.device_pointer().cu_deviceptr();
            let ds_ptr: u64 = x_ds.device_pointer().cu_deviceptr();
            let ou_ptr: u64 = out.device_pointer().cu_deviceptr() + out_row_bytes as u64;
            let n_u32: u32 = n as u32;
            let kb_u32: u32 = k_blocks as u32;
            let m_u32: u32 = m as u32;
            let rs_u32: u32 = row_span;
            let mut params: [*mut c_void; 8] = [
                &wt_ptr as *const _ as *mut c_void,
                &qs_ptr as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &ou_ptr as *const _ as *mut c_void,
                &n_u32 as *const _ as *mut c_void,
                &kb_u32 as *const _ as *mut c_void,
                &m_u32 as *const _ as *mut c_void,
                &rs_u32 as *const _ as *mut c_void,
            ];
            let grid_x = n_u32 / 64;
            let block_dim = 256u32;
            unsafe {
                launch_kernel(
                    mma_fn,
                    (grid_x, grid_y, 1),
                    (block_dim, 1, 1),
                    0, // static smem in PTX
                    cu_stream,
                    &mut params,
                )
            }
            .map_err(|e| KernelError::InvalidConfig(format!("mma128w_batch q4k gemm rows: {e}")))?;
        }

        // No stream.synchronize() -- caller owns the sync.
        Ok(())
    }

    /// Resolve the mmq kernel function for a J variant (32 = the default
    /// entry, 64/128 = the wide-token entries). Same numerics class; J
    /// only sets the token-tile aspect.
    fn mmq_fn_for_j(&self, j: usize) -> Result<CUfunction> {
        let f = match (j, self.mmq_epilogue) {
            (32, _) => self.cu_mmq_batch, // ffma/h2 selected at module load
            (64, _) => self.cu_mmq_batch_j64,
            (128, 1) => self.cu_mmq_ffma_j128,
            (128, 2) => self.cu_mmq_h2_j128,
            (128, _) => self.cu_mmq_batch_j128,
            _ => {
                return Err(KernelError::InvalidConfig(format!(
                    "mmq_fn_for_j: J must be 32/64/128; got {j}"
                )))
            }
        };
        f.ok_or_else(|| {
            KernelError::InvalidConfig(format!("mmq_fn_for_j: J={j} variant not loaded"))
        })
    }

    /// MMQ-structured batch GEMM (q4k_mmq_batch_sm120): 128 neurons x J
    /// tokens per CTA, both operands staged through shared memory per
    /// k-block, weight scale products pre-extracted as f16 (llama.cpp mmq
    /// class). m <= 128, requires n % 128 == 0. NOT bit-identical to
    /// mma128 (f16 scale roundings) -- the mmq probe arm gates it against
    /// an exact CPU mirror of the op sequence.
    pub fn forward_mmq_batch_d2d_rows(
        &self,
        x: &Arc<Tensor<f32>>,
        x_row: usize,
        packed: &Arc<Tensor<u32>>,
        out: &Arc<Tensor<f32>>,
        out_row: usize,
        m: usize,
        n: usize,
        k_blocks: usize,
        x_qs: &Arc<Tensor<u32>>,
        x_ds: &Arc<Tensor<u32>>,
        j: usize,
    ) -> Result<()> {
        self.forward_mmq_batch_d2d_rows_inner(
            x, x_row, packed, out, out_row, m, n, k_blocks, x_qs, x_ds, j, true,
        )
    }

    /// Same as [`forward_mmq_batch_d2d_rows`] but SKIPS the internal Q8_1
    /// quantize -- the caller guarantees `x_qs`/`x_ds` already hold the
    /// quantized window for `(x, x_row, m, k)` (shared-quantize groups:
    /// q/k/v and gate/up consume the same activation). Byte-identical to
    /// the quantizing variant by construction (same kernel, same operands).
    pub fn forward_mmq_batch_d2d_rows_prequant(
        &self,
        x: &Arc<Tensor<f32>>,
        x_row: usize,
        packed: &Arc<Tensor<u32>>,
        out: &Arc<Tensor<f32>>,
        out_row: usize,
        m: usize,
        n: usize,
        k_blocks: usize,
        x_qs: &Arc<Tensor<u32>>,
        x_ds: &Arc<Tensor<u32>>,
        j: usize,
    ) -> Result<()> {
        self.forward_mmq_batch_d2d_rows_inner(
            x, x_row, packed, out, out_row, m, n, k_blocks, x_qs, x_ds, j, false,
        )
    }

    fn forward_mmq_batch_d2d_rows_inner(
        &self,
        x: &Arc<Tensor<f32>>,
        x_row: usize,
        packed: &Arc<Tensor<u32>>,
        out: &Arc<Tensor<f32>>,
        out_row: usize,
        m: usize,
        n: usize,
        k_blocks: usize,
        x_qs: &Arc<Tensor<u32>>,
        x_ds: &Arc<Tensor<u32>>,
        j: usize,
        quantize: bool,
    ) -> Result<()> {
        let mma_fn = self.mmq_fn_for_j(j)?;
        if m == 0 || m > 128 {
            return Err(KernelError::InvalidConfig(format!(
                "forward_mmq_batch_d2d_rows: m must be in 1..=128; got {m}"
            )));
        }
        if n % 128 != 0 {
            return Err(KernelError::InvalidConfig(format!(
                "forward_mmq_batch_d2d_rows: n must be a multiple of 128; got {n}"
            )));
        }
        let k = k_blocks * 256;
        let row_bytes = k * 4;
        let x_row_bytes = x_row * row_bytes;
        let out_row_bytes = out_row * n * 4;
        if x_row_bytes + m * row_bytes > x.size() * 4 {
            return Err(KernelError::InvalidConfig(format!(
                "forward_mmq_batch_d2d_rows: x slice [{x_row}, {}+{m}) x {k} exceeds \
                 tensor ({} f32)",
                x_row,
                x.size()
            )));
        }
        if out_row_bytes + m * n * 4 > out.size() * 4 {
            return Err(KernelError::InvalidConfig(format!(
                "forward_mmq_batch_d2d_rows: out slice [{out_row}, {}+{m}) x {n} \
                 exceeds tensor ({} f32)",
                out_row,
                out.size()
            )));
        }
        let cu_stream = self.stream.cu_stream();
        if quantize {
            self.quantize_q8_1_window(x, x_row, x_qs, x_ds, m, k)?;
        }

        // Launch MMQ kernel: grid (n/128, ceil(m/J), 1), block (256, 1, 1).
        {
            let wt_ptr: u64 = packed.device_pointer().cu_deviceptr();
            let qs_ptr: u64 = x_qs.device_pointer().cu_deviceptr();
            let ds_ptr: u64 = x_ds.device_pointer().cu_deviceptr();
            let ou_ptr: u64 = out.device_pointer().cu_deviceptr() + out_row_bytes as u64;
            let n_u32: u32 = n as u32;
            let kb_u32: u32 = k_blocks as u32;
            let m_u32: u32 = m as u32;
            let splits_u32: u32 = 1;
            let partials_ptr: u64 = 0;
            let mut params: [*mut c_void; 9] = [
                &wt_ptr as *const _ as *mut c_void,
                &qs_ptr as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &ou_ptr as *const _ as *mut c_void,
                &n_u32 as *const _ as *mut c_void,
                &kb_u32 as *const _ as *mut c_void,
                &m_u32 as *const _ as *mut c_void,
                &splits_u32 as *const _ as *mut c_void,
                &partials_ptr as *const _ as *mut c_void,
            ];
            let grid_x = n_u32 / 128;
            let grid_y = ((m_u32 as usize + j - 1) / j) as u32; // J tokens per CTA
            let block_dim = 256u32;
            unsafe {
                launch_kernel(
                    mma_fn,
                    (grid_x, grid_y, 1),
                    (block_dim, 1, 1),
                    q4k_mmq_batch_sm120_ptx::dynamic_smem(j) as u32,
                    cu_stream,
                    &mut params,
                )
            }
            .map_err(|e| KernelError::InvalidConfig(format!("mmq_batch q4k gemm rows: {e}")))?;
        }

        // No stream.synchronize() -- caller owns the sync.
        Ok(())
    }

    /// MMQ batch GEMM with a grid.z K-SPLIT for grid fill on small-n shapes
    /// (the 2026-11-21 lever: q/o_proj run 128 CTAs and k_proj 32 CTAs on
    /// 170 SMs -- 75%/19% fill). CTA (x, y, z) computes k-blocks
    /// [z*kb/S, (z+1)*kb/S) and writes its f32 partial to
    /// `partials[z*m*n ..]`; the fixed-order `q4k_mmq_split_reduce` entry
    /// then combines the partials (out = p0 + p1 + ..., ascending z).
    ///
    /// Numerics vs the unsplit kernel: the per-split f32 accumulation is
    /// identical (same (kb, g, jt) order within the range); the combine
    /// changes the SUM ORDER (per-split partials added in z order instead
    /// of one sequential chain) -- the mmq probe's split arms gate this
    /// against a mirror of the exact split op sequence. `splits == 1`
    /// delegates to the unsplit kernel (bit-identical path).
    ///
    /// `partials` must hold `splits * m * n` f32 (only touched when
    /// splits > 1).
    pub fn forward_mmq_split_batch_d2d_rows(
        &self,
        x: &Arc<Tensor<f32>>,
        x_row: usize,
        packed: &Arc<Tensor<u32>>,
        out: &Arc<Tensor<f32>>,
        out_row: usize,
        m: usize,
        n: usize,
        k_blocks: usize,
        x_qs: &Arc<Tensor<u32>>,
        x_ds: &Arc<Tensor<u32>>,
        splits: usize,
        partials: &Arc<Tensor<f32>>,
        j: usize,
    ) -> Result<()> {
        self.forward_mmq_split_batch_d2d_rows_inner(
            x, x_row, packed, out, out_row, m, n, k_blocks, x_qs, x_ds, splits, partials, j, true,
        )
    }

    /// Same as [`forward_mmq_split_batch_d2d_rows`] but SKIPS the internal
    /// Q8_1 quantize (see [`forward_mmq_batch_d2d_rows_prequant`]).
    pub fn forward_mmq_split_batch_d2d_rows_prequant(
        &self,
        x: &Arc<Tensor<f32>>,
        x_row: usize,
        packed: &Arc<Tensor<u32>>,
        out: &Arc<Tensor<f32>>,
        out_row: usize,
        m: usize,
        n: usize,
        k_blocks: usize,
        x_qs: &Arc<Tensor<u32>>,
        x_ds: &Arc<Tensor<u32>>,
        splits: usize,
        partials: &Arc<Tensor<f32>>,
        j: usize,
    ) -> Result<()> {
        self.forward_mmq_split_batch_d2d_rows_inner(
            x, x_row, packed, out, out_row, m, n, k_blocks, x_qs, x_ds, splits, partials, j, false,
        )
    }

    fn forward_mmq_split_batch_d2d_rows_inner(
        &self,
        x: &Arc<Tensor<f32>>,
        x_row: usize,
        packed: &Arc<Tensor<u32>>,
        out: &Arc<Tensor<f32>>,
        out_row: usize,
        m: usize,
        n: usize,
        k_blocks: usize,
        x_qs: &Arc<Tensor<u32>>,
        x_ds: &Arc<Tensor<u32>>,
        splits: usize,
        partials: &Arc<Tensor<f32>>,
        j: usize,
        quantize: bool,
    ) -> Result<()> {
        if splits <= 1 {
            return self.forward_mmq_batch_d2d_rows_inner(
                x, x_row, packed, out, out_row, m, n, k_blocks, x_qs, x_ds, j, quantize,
            );
        }
        if m == 0 || m > 128 {
            return Err(KernelError::InvalidConfig(format!(
                "forward_mmq_split_batch_d2d_rows: m must be in 1..=128; got {m}"
            )));
        }
        if n % 128 != 0 {
            return Err(KernelError::InvalidConfig(format!(
                "forward_mmq_split_batch_d2d_rows: n must be a multiple of 128; got {n}"
            )));
        }
        if splits > k_blocks {
            return Err(KernelError::InvalidConfig(format!(
                "forward_mmq_split_batch_d2d_rows: splits {splits} > k_blocks {k_blocks}"
            )));
        }
        if partials.size() < splits * m * n {
            return Err(KernelError::InvalidConfig(format!(
                "forward_mmq_split_batch_d2d_rows: partials holds {} f32, need {splits}*{m}*{n}",
                partials.size()
            )));
        }
        let mma_fn = self.mmq_fn_for_j(j)?;
        let reduce_fn = match self.cu_mmq_reduce {
            Some(f) => f,
            None => {
                return Err(KernelError::InvalidConfig(
                    "mmq_split_reduce not loaded".into(),
                ))
            }
        };
        let k = k_blocks * 256;
        let row_bytes = k * 4;
        let x_row_bytes = x_row * row_bytes;
        let out_row_bytes = out_row * n * 4;
        if x_row_bytes + m * row_bytes > x.size() * 4 {
            return Err(KernelError::InvalidConfig(format!(
                "forward_mmq_split_batch_d2d_rows: x slice [{x_row}, {}+{m}) x {k} exceeds \
                 tensor ({} f32)",
                x_row,
                x.size()
            )));
        }
        if out_row_bytes + m * n * 4 > out.size() * 4 {
            return Err(KernelError::InvalidConfig(format!(
                "forward_mmq_split_batch_d2d_rows: out slice [{out_row}, {}+{m}) x {n} \
                 exceeds tensor ({} f32)",
                out_row,
                out.size()
            )));
        }
        let cu_stream = self.stream.cu_stream();
        if quantize {
            self.quantize_q8_1_window(x, x_row, x_qs, x_ds, m, k)?;
        }
        let splits_u32: u32 = splits as u32;
        {
            let wt_ptr: u64 = packed.device_pointer().cu_deviceptr();
            let qs_ptr: u64 = x_qs.device_pointer().cu_deviceptr();
            let ds_ptr: u64 = x_ds.device_pointer().cu_deviceptr();
            let ou_ptr: u64 = out.device_pointer().cu_deviceptr() + out_row_bytes as u64;
            let pt_ptr: u64 = partials.device_pointer().cu_deviceptr();
            let n_u32: u32 = n as u32;
            let kb_u32: u32 = k_blocks as u32;
            let m_u32: u32 = m as u32;
            let mut params: [*mut c_void; 9] = [
                &wt_ptr as *const _ as *mut c_void,
                &qs_ptr as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &ou_ptr as *const _ as *mut c_void,
                &n_u32 as *const _ as *mut c_void,
                &kb_u32 as *const _ as *mut c_void,
                &m_u32 as *const _ as *mut c_void,
                &splits_u32 as *const _ as *mut c_void,
                &pt_ptr as *const _ as *mut c_void,
            ];
            let grid_x = n_u32 / 128;
            let grid_y = ((m_u32 as usize + j - 1) / j) as u32;
            let block_dim = 256u32;
            unsafe {
                launch_kernel(
                    mma_fn,
                    (grid_x, grid_y, splits_u32),
                    (block_dim, 1, 1),
                    q4k_mmq_batch_sm120_ptx::dynamic_smem(j) as u32,
                    cu_stream,
                    &mut params,
                )
            }
            .map_err(|e| KernelError::InvalidConfig(format!("mmq_split q4k gemm rows: {e}")))?;
        }
        {
            let ou_ptr: u64 = out.device_pointer().cu_deviceptr() + out_row_bytes as u64;
            let pt_ptr: u64 = partials.device_pointer().cu_deviceptr();
            let total_u32: u32 = (m * n) as u32;
            let mut params: [*mut c_void; 4] = [
                &ou_ptr as *const _ as *mut c_void,
                &pt_ptr as *const _ as *mut c_void,
                &total_u32 as *const _ as *mut c_void,
                &splits_u32 as *const _ as *mut c_void,
            ];
            let grid_x = (total_u32 + 255) / 256;
            unsafe {
                launch_kernel(
                    reduce_fn,
                    (grid_x, 1, 1),
                    (256, 1, 1),
                    0,
                    cu_stream,
                    &mut params,
                )
            }
            .map_err(|e| KernelError::InvalidConfig(format!("mmq_split_reduce: {e}")))?;
        }

        // No stream.synchronize() -- caller owns the sync.
        Ok(())
    }

    /// GLU-fused mmq batch (2026-11-30): gate and up projections of the
    /// SAME activation in ONE launch -- `out[t][j] = silu(gate[t][j]) *
    /// up[t][j]` with the silu-mul applied in the writeback epilogue (the
    /// separate cutile silu_mul pass and the gate/up HBM round-trips
    /// disappear; the activation side is staged/quantized ONCE). Numerics:
    /// each matrix keeps the exact unfused mmq op sequence; the silu-mul
    /// replicates the cutile silu_mul op class (probe-gated BITWISE vs the
    /// unfused pair + cutile silu). `splits > 1` composes through the
    /// `q4k_mmq_glu_split_reduce` entry (fixed-order combine, then GLU).
    /// Requires n % 128 == 0, m in 2..=128, j in {64, 128}.
    pub fn forward_mmq_glu_batch_d2d_rows(
        &self,
        x: &Arc<Tensor<f32>>,
        x_row: usize,
        packed_gate: &Arc<Tensor<u32>>,
        packed_up: &Arc<Tensor<u32>>,
        out: &Arc<Tensor<f32>>,
        out_row: usize,
        m: usize,
        n: usize,
        k_blocks: usize,
        x_qs: &Arc<Tensor<u32>>,
        x_ds: &Arc<Tensor<u32>>,
        splits: usize,
        partials_gate: &Arc<Tensor<f32>>,
        partials_up: &Arc<Tensor<f32>>,
        j: usize,
    ) -> Result<()> {
        self.forward_mmq_glu_batch_d2d_rows_inner(
            x,
            x_row,
            packed_gate,
            packed_up,
            out,
            out_row,
            m,
            n,
            k_blocks,
            x_qs,
            x_ds,
            splits,
            partials_gate,
            partials_up,
            j,
            true,
        )
    }

    /// Same as [`forward_mmq_glu_batch_d2d_rows`] but SKIPS the internal
    /// Q8_1 quantize (the caller guarantees `x_qs`/`x_ds` hold the
    /// quantized window -- the fused launch needs it only ONCE for both
    /// matrices). Byte-identical to the quantizing variant by construction.
    pub fn forward_mmq_glu_batch_d2d_rows_prequant(
        &self,
        x: &Arc<Tensor<f32>>,
        x_row: usize,
        packed_gate: &Arc<Tensor<u32>>,
        packed_up: &Arc<Tensor<u32>>,
        out: &Arc<Tensor<f32>>,
        out_row: usize,
        m: usize,
        n: usize,
        k_blocks: usize,
        x_qs: &Arc<Tensor<u32>>,
        x_ds: &Arc<Tensor<u32>>,
        splits: usize,
        partials_gate: &Arc<Tensor<f32>>,
        partials_up: &Arc<Tensor<f32>>,
        j: usize,
    ) -> Result<()> {
        self.forward_mmq_glu_batch_d2d_rows_inner(
            x,
            x_row,
            packed_gate,
            packed_up,
            out,
            out_row,
            m,
            n,
            k_blocks,
            x_qs,
            x_ds,
            splits,
            partials_gate,
            partials_up,
            j,
            false,
        )
    }

    fn forward_mmq_glu_batch_d2d_rows_inner(
        &self,
        x: &Arc<Tensor<f32>>,
        x_row: usize,
        packed_gate: &Arc<Tensor<u32>>,
        packed_up: &Arc<Tensor<u32>>,
        out: &Arc<Tensor<f32>>,
        out_row: usize,
        m: usize,
        n: usize,
        k_blocks: usize,
        x_qs: &Arc<Tensor<u32>>,
        x_ds: &Arc<Tensor<u32>>,
        splits: usize,
        partials_gate: &Arc<Tensor<f32>>,
        partials_up: &Arc<Tensor<f32>>,
        j: usize,
        quantize: bool,
    ) -> Result<()> {
        let glu_fn = match j {
            64 => self.cu_mmq_glu_j64,
            128 => self.cu_mmq_glu_j128,
            _ => {
                return Err(KernelError::InvalidConfig(format!(
                    "forward_mmq_glu_batch_d2d_rows: J must be 64/128; got {j}"
                )))
            }
        }
        .ok_or_else(|| {
            KernelError::InvalidConfig(format!(
                "forward_mmq_glu_batch_d2d_rows: J={j} variant not loaded"
            ))
        })?;
        if m == 0 || m > 128 {
            return Err(KernelError::InvalidConfig(format!(
                "forward_mmq_glu_batch_d2d_rows: m must be in 1..=128; got {m}"
            )));
        }
        if n % 128 != 0 {
            return Err(KernelError::InvalidConfig(format!(
                "forward_mmq_glu_batch_d2d_rows: n must be a multiple of 128; got {n}"
            )));
        }
        let k = k_blocks * 256;
        let row_bytes = k * 4;
        let x_row_bytes = x_row * row_bytes;
        let out_row_bytes = out_row * n * 4;
        if x_row_bytes + m * row_bytes > x.size() * 4 {
            return Err(KernelError::InvalidConfig(format!(
                "forward_mmq_glu_batch_d2d_rows: x slice [{x_row}, {}+{m}) x {k} exceeds \
                 tensor ({} f32)",
                x_row,
                x.size()
            )));
        }
        if out_row_bytes + m * n * 4 > out.size() * 4 {
            return Err(KernelError::InvalidConfig(format!(
                "forward_mmq_glu_batch_d2d_rows: out slice [{out_row}, {}+{m}) x {n} \
                 exceeds tensor ({} f32)",
                out_row,
                out.size()
            )));
        }
        for (name, partials) in [("gate", partials_gate), ("up", partials_up)] {
            if partials.size() < splits * m * n {
                return Err(KernelError::InvalidConfig(format!(
                    "forward_mmq_glu_batch_d2d_rows: {name} partials hold {} f32, need \
                     {splits}*{m}*{n}",
                    partials.size()
                )));
            }
        }
        let cu_stream = self.stream.cu_stream();
        if quantize {
            self.quantize_q8_1_window(x, x_row, x_qs, x_ds, m, k)?;
        }

        // Launch the fused GLU kernel: grid (n/128, ceil(m/J), splits).
        {
            let gw_ptr: u64 = packed_gate.device_pointer().cu_deviceptr();
            let uw_ptr: u64 = packed_up.device_pointer().cu_deviceptr();
            let qs_ptr: u64 = x_qs.device_pointer().cu_deviceptr();
            let ds_ptr: u64 = x_ds.device_pointer().cu_deviceptr();
            let ou_ptr: u64 = out.device_pointer().cu_deviceptr() + out_row_bytes as u64;
            let pg_ptr: u64 = partials_gate.device_pointer().cu_deviceptr();
            let pu_ptr: u64 = partials_up.device_pointer().cu_deviceptr();
            let n_u32: u32 = n as u32;
            let kb_u32: u32 = k_blocks as u32;
            let m_u32: u32 = m as u32;
            let splits_u32: u32 = splits as u32;
            let mut params: [*mut c_void; 11] = [
                &gw_ptr as *const _ as *mut c_void,
                &uw_ptr as *const _ as *mut c_void,
                &qs_ptr as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &ou_ptr as *const _ as *mut c_void,
                &n_u32 as *const _ as *mut c_void,
                &kb_u32 as *const _ as *mut c_void,
                &m_u32 as *const _ as *mut c_void,
                &splits_u32 as *const _ as *mut c_void,
                &pg_ptr as *const _ as *mut c_void,
                &pu_ptr as *const _ as *mut c_void,
            ];
            let grid_x = n_u32 / 128;
            let grid_y = ((m_u32 as usize + j - 1) / j) as u32;
            let block_dim = 256u32;
            unsafe {
                launch_kernel(
                    glu_fn,
                    (grid_x, grid_y, splits_u32),
                    (block_dim, 1, 1),
                    q4k_mmq_batch_sm120_ptx::glu_dynamic_smem(j) as u32,
                    cu_stream,
                    &mut params,
                )
            }
            .map_err(|e| KernelError::InvalidConfig(format!("mmq_glu q4k gemm rows: {e}")))?;
        }

        // Fused split combine: out = silu(sum_s pg) * sum_s pu.
        if splits > 1 {
            let glu_reduce = self.cu_mmq_glu_reduce.ok_or_else(|| {
                KernelError::InvalidConfig("q4k_mmq_glu_split_reduce not loaded".into())
            })?;
            let ou_ptr: u64 = out.device_pointer().cu_deviceptr() + out_row_bytes as u64;
            let pg_ptr: u64 = partials_gate.device_pointer().cu_deviceptr();
            let pu_ptr: u64 = partials_up.device_pointer().cu_deviceptr();
            let total_u32: u32 = (m * n) as u32;
            let splits_u32: u32 = splits as u32;
            let mut params: [*mut c_void; 5] = [
                &ou_ptr as *const _ as *mut c_void,
                &pg_ptr as *const _ as *mut c_void,
                &pu_ptr as *const _ as *mut c_void,
                &total_u32 as *const _ as *mut c_void,
                &splits_u32 as *const _ as *mut c_void,
            ];
            let grid_x = (total_u32 + 255) / 256;
            unsafe {
                launch_kernel(
                    glu_reduce,
                    (grid_x, 1, 1),
                    (256, 1, 1),
                    0,
                    cu_stream,
                    &mut params,
                )
            }
            .map_err(|e| KernelError::InvalidConfig(format!("mmq_glu_split_reduce: {e}")))?;
        }

        // No stream.synchronize() -- caller owns the sync.
        Ok(())
    }

    /// Whether the GLU-fused mmq J variant is loaded (sm_120 + module
    /// entries + the smem attribute accepted).
    pub fn has_mmq_glu_batch(&self, j: usize) -> bool {
        match j {
            64 => self.cu_mmq_glu_j64.is_some(),
            128 => self.cu_mmq_glu_j128.is_some(),
            _ => false,
        }
    }

    /// Stream-K batch GEMM: grid=(SM_COUNT,1,1), persistent blocks.
    ///
    /// Each SM gets a contiguous range of output column tiles and computes
    /// the full K-dimension reduction for each. No workspace or fixup pass.
    /// Uses the same Q8_1 quantize kernel as mma_batch and sm120_batch.
    ///
    /// `x`      must be flat [m * k] f32 (row-major, k = k_blocks * 256).
    /// `packed` must be native GGUF Q4K [n * k_blocks * 36 u32].
    /// `out`    must be pre-allocated [m * n] f32 (zeroed by the kernel per tile).
    pub fn forward_streamk_batch_d2d_into(
        &self,
        x: &Arc<Tensor<f32>>,
        packed: &Arc<Tensor<u32>>,
        m: usize,
        n: usize,
        k_blocks: usize,
        x_qs: &Arc<Tensor<u32>>,
        x_ds: &Arc<Tensor<u32>>,
        out: &Arc<Tensor<f32>>,
    ) -> Result<()> {
        let sk_fn = match self.cu_streamk {
            Some(f) => f,
            None => return Err(KernelError::InvalidConfig("streamk not loaded".into())),
        };
        let q8_quant_fn = match self.cu_q8_quantize {
            Some(f) => f,
            None => {
                return Err(KernelError::InvalidConfig(
                    "q8 quantize kernel not loaded".into(),
                ))
            }
        };

        let k = k_blocks * 256;
        let k_total = m * k;
        let k_q8_blocks_total = k_total.div_ceil(32);

        let cu_stream = self.stream.cu_stream();
        let sm_count = self.sm_count.max(1);

        // Quantize M*K activations in one call (async).
        {
            let qs_ptr: u64 = x_qs.device_pointer().cu_deviceptr();
            let qs_len: u64 = (k_total / 4) as u64;
            let ds_ptr: u64 = x_ds.device_pointer().cu_deviceptr();
            let ds_len: u64 = k_q8_blocks_total as u64;
            let x_ptr: u64 = x.device_pointer().cu_deviceptr();
            let x_len: u64 = x.size() as u64;
            let k_u32: u32 = k_total as u32;
            let mut params: [*mut c_void; 7] = [
                &qs_ptr as *const _ as *mut c_void,
                &qs_len as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &ds_len as *const _ as *mut c_void,
                &x_ptr as *const _ as *mut c_void,
                &x_len as *const _ as *mut c_void,
                &k_u32 as *const _ as *mut c_void,
            ];
            let grid_x = k_q8_blocks_total.div_ceil(Q8_BLOCKS_PER_CTA) as u32;
            unsafe {
                launch_kernel(
                    q8_quant_fn,
                    (grid_x, 1, 1),
                    (BLOCK_DIM, 1, 1),
                    0,
                    cu_stream,
                    &mut params,
                )
            }
            .map_err(|e| KernelError::InvalidConfig(format!("quantize_q8_1 streamk: {e}")))?;
        }

        // Launch stream-K kernel: grid=(SM_COUNT,1,1), block=(256,1,1) -- 8 warps.
        {
            let wt_ptr: u64 = packed.device_pointer().cu_deviceptr();
            let qs_ptr: u64 = x_qs.device_pointer().cu_deviceptr();
            let ds_ptr: u64 = x_ds.device_pointer().cu_deviceptr();
            let ou_ptr: u64 = out.device_pointer().cu_deviceptr();
            let n_u32: u32 = n as u32;
            let kb_u32: u32 = k_blocks as u32;
            let m_u32: u32 = m as u32;
            let sm_u32: u32 = sm_count;
            let mut params: [*mut c_void; 8] = [
                &wt_ptr as *const _ as *mut c_void,
                &qs_ptr as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &ou_ptr as *const _ as *mut c_void,
                &n_u32 as *const _ as *mut c_void,
                &kb_u32 as *const _ as *mut c_void,
                &m_u32 as *const _ as *mut c_void,
                &sm_u32 as *const _ as *mut c_void,
            ];
            unsafe {
                launch_kernel(
                    sk_fn,
                    (sm_count, 1, 1),
                    (256, 1, 1), // 8 warps
                    0,           // static smem in PTX (5120 bytes)
                    cu_stream,
                    &mut params,
                )
            }
            .map_err(|e| KernelError::InvalidConfig(format!("streamk q4k gemm: {e}")))?;
        }

        // No stream.synchronize() -- caller owns the sync.
        Ok(())
    }

    /// Row-offset variant of [`Self::forward_streamk_batch_d2d_into`] for
    /// ragged batches larger than the kernel's 16-row capacity.
    ///
    /// Computes rows `[x_row, x_row + m)` of X into rows `[out_row, out_row + m)`
    /// of OUT against the SAME packed weights. The kernel's per-row math is
    /// independent of the row window (each output row depends only on its own
    /// activation row; activation loads are predicated on `d_row < m`), so
    /// chunking a batch of M > 16 rows into ceil(M/16) launches leaves every
    /// row's numerics identical to a 16-row-or-fewer batch -- no
    /// batch-composition dependence.
    ///
    /// `x_qs`/`x_ds` are scratch for the chunk's `m` rows (the quantize
    /// kernel writes exactly `m * k` elements; `m` must be <= 16).
    pub fn forward_streamk_batch_d2d_rows(
        &self,
        x: &Arc<Tensor<f32>>,
        x_row: usize,
        packed: &Arc<Tensor<u32>>,
        out: &Arc<Tensor<f32>>,
        out_row: usize,
        m: usize,
        n: usize,
        k_blocks: usize,
        x_qs: &Arc<Tensor<u32>>,
        x_ds: &Arc<Tensor<u32>>,
    ) -> Result<()> {
        if m == 0 || m > 16 {
            return Err(KernelError::InvalidConfig(format!(
                "forward_streamk_batch_d2d_rows: m must be in 1..=16 (kernel has 16 \
                 smem reduction rows); got {m}"
            )));
        }
        let k = k_blocks * 256;
        let row_bytes = k * 4;
        let x_row_bytes = x_row * row_bytes;
        let out_row_bytes = out_row * n * 4;
        if x_row_bytes + m * row_bytes > x.size() * 4 {
            return Err(KernelError::InvalidConfig(format!(
                "forward_streamk_batch_d2d_rows: x slice [{x_row}, {}+{m}) x {k} exceeds \
                 tensor ({} f32)",
                x_row,
                x.size()
            )));
        }
        if out_row_bytes + m * n * 4 > out.size() * 4 {
            return Err(KernelError::InvalidConfig(format!(
                "forward_streamk_batch_d2d_rows: out slice [{out_row}, {}+{m}) x {n} \
                 exceeds tensor ({} f32)",
                out_row,
                out.size()
            )));
        }

        let sk_fn = match self.cu_streamk {
            Some(f) => f,
            None => return Err(KernelError::InvalidConfig("streamk not loaded".into())),
        };
        let q8_quant_fn = match self.cu_q8_quantize {
            Some(f) => f,
            None => {
                return Err(KernelError::InvalidConfig(
                    "q8 quantize kernel not loaded".into(),
                ))
            }
        };

        let k_total = m * k;
        let k_q8_blocks_total = k_total.div_ceil(32);
        let cu_stream = self.stream.cu_stream();
        let sm_count = self.sm_count.max(1);

        // Quantize the chunk's m*K activations in one call (async). Base
        // pointers are offset to the chunk's first row.
        {
            let qs_ptr: u64 = x_qs.device_pointer().cu_deviceptr();
            let qs_len: u64 = (k_total / 4) as u64;
            let ds_ptr: u64 = x_ds.device_pointer().cu_deviceptr();
            let ds_len: u64 = k_q8_blocks_total as u64;
            let x_ptr: u64 = x.device_pointer().cu_deviceptr() + x_row_bytes as u64;
            let x_len: u64 = x.size() as u64 - (x_row_bytes / 4) as u64;
            let k_u32: u32 = k_total as u32;
            let mut params: [*mut c_void; 7] = [
                &qs_ptr as *const _ as *mut c_void,
                &qs_len as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &ds_len as *const _ as *mut c_void,
                &x_ptr as *const _ as *mut c_void,
                &x_len as *const _ as *mut c_void,
                &k_u32 as *const _ as *mut c_void,
            ];
            let grid_x = k_q8_blocks_total.div_ceil(Q8_BLOCKS_PER_CTA) as u32;
            unsafe {
                launch_kernel(
                    q8_quant_fn,
                    (grid_x, 1, 1),
                    (BLOCK_DIM, 1, 1),
                    0,
                    cu_stream,
                    &mut params,
                )
            }
            .map_err(|e| KernelError::InvalidConfig(format!("quantize_q8_1 streamk rows: {e}")))?;
        }

        // Launch stream-K kernel: grid=(SM_COUNT,1,1), block=(256,1,1) -- 8 warps.
        {
            let wt_ptr: u64 = packed.device_pointer().cu_deviceptr();
            let qs_ptr: u64 = x_qs.device_pointer().cu_deviceptr();
            let ds_ptr: u64 = x_ds.device_pointer().cu_deviceptr();
            let ou_ptr: u64 = out.device_pointer().cu_deviceptr() + out_row_bytes as u64;
            let n_u32: u32 = n as u32;
            let kb_u32: u32 = k_blocks as u32;
            let m_u32: u32 = m as u32;
            let sm_u32: u32 = sm_count;
            let mut params: [*mut c_void; 8] = [
                &wt_ptr as *const _ as *mut c_void,
                &qs_ptr as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &ou_ptr as *const _ as *mut c_void,
                &n_u32 as *const _ as *mut c_void,
                &kb_u32 as *const _ as *mut c_void,
                &m_u32 as *const _ as *mut c_void,
                &sm_u32 as *const _ as *mut c_void,
            ];
            unsafe {
                launch_kernel(
                    sk_fn,
                    (sm_count, 1, 1),
                    (256, 1, 1), // 8 warps
                    0,           // static smem in PTX (5120 bytes)
                    cu_stream,
                    &mut params,
                )
            }
            .map_err(|e| KernelError::InvalidConfig(format!("streamk q4k gemm rows: {e}")))?;
        }

        // No stream.synchronize() -- caller owns the sync.
        Ok(())
    }

    /// sm_120 M-row batch kpar8 GEMV (native GGUF Q4K) with row-window
    /// offsets: computes rows `[x_row, x_row + m)` of X into rows
    /// `[out_row, out_row + m)` of OUT against the SAME packed weights.
    ///
    /// The kernel reads each weight block ONCE for all m rows and is
    /// BIT-IDENTICAL per row to the per-row kpar8 GEMV (see
    /// [`q4k_gemv_v4_ptx::PTX_BATCH`]), so chunking a batch of M > 16 rows
    /// into ceil(M/16) launches leaves every row's numerics unchanged -- no
    /// batch-composition dependence. `m` must be in 1..=16 (smem rows).
    ///
    /// `x` is flat [m_total * k] f32 row-major (the window starts at
    /// `x_row`); `packed` is native GGUF Q4K [n * k_blocks * 36 u32];
    /// `x_qs`/`x_ds` are Q8_1 scratch for the window's m rows; `out` is
    /// [m_total * n] f32 (rows at `out_row`).
    pub fn forward_sm120_kpar_batch_d2d_rows(
        &self,
        x: &Arc<Tensor<f32>>,
        x_row: usize,
        packed: &Arc<Tensor<u32>>,
        out: &Arc<Tensor<f32>>,
        out_row: usize,
        m: usize,
        n: usize,
        k_blocks: usize,
        x_qs: &Arc<Tensor<u32>>,
        x_ds: &Arc<Tensor<u32>>,
    ) -> Result<()> {
        if m == 0 || m > 16 {
            return Err(KernelError::InvalidConfig(format!(
                "forward_sm120_kpar_batch_d2d_rows: m must be in 1..=16 (2048 B smem row \
                 budget); got {m}"
            )));
        }
        let k = k_blocks * 256;
        let row_bytes = k * 4;
        let x_row_bytes = x_row * row_bytes;
        let out_row_bytes = out_row * n * 4;
        if x_row_bytes + m * row_bytes > x.size() * 4 {
            return Err(KernelError::InvalidConfig(format!(
                "forward_sm120_kpar_batch_d2d_rows: x slice [{x_row}, {}+{m}) x {k} exceeds \
                 tensor ({} f32)",
                x_row,
                x.size()
            )));
        }
        if out_row_bytes + m * n * 4 > out.size() * 4 {
            return Err(KernelError::InvalidConfig(format!(
                "forward_sm120_kpar_batch_d2d_rows: out slice [{out_row}, {}+{m}) x {n} \
                 exceeds tensor ({} f32)",
                out_row,
                out.size()
            )));
        }

        let batch_fn = match self.cu_sm120_kpar_batch {
            Some(f) => f,
            None => {
                return Err(KernelError::InvalidConfig(
                    "sm120 kpar8 batch not loaded".into(),
                ))
            }
        };
        let q8_quant_fn = match self.cu_q8_quantize {
            Some(f) => f,
            None => {
                return Err(KernelError::InvalidConfig(
                    "q8 quantize kernel not loaded".into(),
                ))
            }
        };

        let k_total = m * k;
        let k_q8_blocks_total = k_total.div_ceil(32);
        let cu_stream = self.stream.cu_stream();

        // Quantize the window's m*K activations in one call (async). The
        // quantize kernel's per-32-element blocks never cross a row
        // boundary (k is a multiple of 256), so the per-row Q8_1 values are
        // identical to per-row quantization.
        {
            let qs_ptr: u64 = x_qs.device_pointer().cu_deviceptr();
            let qs_len: u64 = (k_total / 4) as u64;
            let ds_ptr: u64 = x_ds.device_pointer().cu_deviceptr();
            let ds_len: u64 = k_q8_blocks_total as u64;
            let x_ptr: u64 = x.device_pointer().cu_deviceptr() + x_row_bytes as u64;
            let x_len: u64 = x.size() as u64 - (x_row_bytes / 4) as u64;
            let k_u32: u32 = k_total as u32;
            let mut params: [*mut c_void; 7] = [
                &qs_ptr as *const _ as *mut c_void,
                &qs_len as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &ds_len as *const _ as *mut c_void,
                &x_ptr as *const _ as *mut c_void,
                &x_len as *const _ as *mut c_void,
                &k_u32 as *const _ as *mut c_void,
            ];
            let grid_x = k_q8_blocks_total.div_ceil(Q8_BLOCKS_PER_CTA) as u32;
            unsafe {
                launch_kernel(
                    q8_quant_fn,
                    (grid_x, 1, 1),
                    (BLOCK_DIM, 1, 1),
                    0,
                    cu_stream,
                    &mut params,
                )
            }
            .map_err(|e| KernelError::InvalidConfig(format!("quantize_q8_1 kpar8_batch: {e}")))?;
        }

        // Launch the batch kpar8 kernel: grid (n, 1, 1), block (256, 1, 1),
        // static smem in PTX (2048 B).
        {
            let wt_ptr: u64 = packed.device_pointer().cu_deviceptr();
            let qs_ptr: u64 = x_qs.device_pointer().cu_deviceptr();
            let ds_ptr: u64 = x_ds.device_pointer().cu_deviceptr();
            let ou_ptr: u64 = out.device_pointer().cu_deviceptr() + out_row_bytes as u64;
            let n_u32: u32 = n as u32;
            let kb_u32: u32 = k_blocks as u32;
            let m_u32: u32 = m as u32;
            let mut params: [*mut c_void; 7] = [
                &wt_ptr as *const _ as *mut c_void,
                &qs_ptr as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &ou_ptr as *const _ as *mut c_void,
                &n_u32 as *const _ as *mut c_void,
                &kb_u32 as *const _ as *mut c_void,
                &m_u32 as *const _ as *mut c_void,
            ];
            unsafe {
                launch_kernel(
                    batch_fn,
                    (n_u32, 1, 1),
                    (256, 1, 1), // 8 warps (kpar8 structure)
                    0,           // static smem in PTX (2048 bytes)
                    cu_stream,
                    &mut params,
                )
            }
            .map_err(|e| KernelError::InvalidConfig(format!("kpar8_batch q4k gemv: {e}")))?;
        }

        // No stream.synchronize() -- caller owns the sync.
        Ok(())
    }

    /// Rows-parallel M-row batch Q4K GEMV (grid (m, n)): each CTA computes
    /// ONE row's output neuron with the per-row kpar8 warp structure
    /// (bit-identical per row to [`Self::forward_sm120_kpar_batch_d2d_rows`]
    /// and to the per-row kpar8 launch).  Sibling CTAs (same neuron, the m
    /// consecutive linear block ids) are co-resident and share the weight
    /// row through L2 -- the m-loop batch kernel is compute-bound at small
    /// m (~2.9x the per-row cost at m=4, the EAGLE verify wall), this
    /// variant keeps the m=1 bandwidth-bound shape at any m.
    pub fn forward_sm120_kpar_batch_rp_d2d_rows(
        &self,
        x: &Arc<Tensor<f32>>,
        x_row: usize,
        packed: &Arc<Tensor<u32>>,
        out: &Arc<Tensor<f32>>,
        out_row: usize,
        m: usize,
        n: usize,
        k_blocks: usize,
        x_qs: &Arc<Tensor<u32>>,
        x_ds: &Arc<Tensor<u32>>,
    ) -> Result<()> {
        if m == 0 || m > 16 {
            return Err(KernelError::InvalidConfig(format!(
                "forward_sm120_kpar_batch_rp_d2d_rows: m must be in 1..=16; got {m}"
            )));
        }
        let k = k_blocks * 256;
        let row_bytes = k * 4;
        let x_row_bytes = x_row * row_bytes;
        let out_row_bytes = out_row * n * 4;
        if x_row_bytes + m * row_bytes > x.size() * 4 {
            return Err(KernelError::InvalidConfig(format!(
                "forward_sm120_kpar_batch_rp_d2d_rows: x slice [{x_row}, {}+{m}) x {k} exceeds \
                 tensor ({} f32)",
                x_row,
                x.size()
            )));
        }
        if out_row_bytes + m * n * 4 > out.size() * 4 {
            return Err(KernelError::InvalidConfig(format!(
                "forward_sm120_kpar_batch_rp_d2d_rows: out slice [{out_row}, {}+{m}) x {n} \
                 exceeds tensor ({} f32)",
                out_row,
                out.size()
            )));
        }
        let batch_fn = match self.cu_sm120_kpar_batch_rp {
            Some(f) => f,
            None => {
                return Err(KernelError::InvalidConfig(
                    "sm120 kpar8 batch_rp not loaded".into(),
                ))
            }
        };
        let q8_quant_fn = match self.cu_q8_quantize {
            Some(f) => f,
            None => {
                return Err(KernelError::InvalidConfig(
                    "q8 quantize kernel not loaded".into(),
                ))
            }
        };
        let k_total = m * k;
        let k_q8_blocks_total = k_total.div_ceil(32);
        let cu_stream = self.stream.cu_stream();

        // Quantize the window's m*K activations in one call (async; the
        // per-32-element blocks never cross a row boundary -- identical to
        // per-row quantization, same as the m-loop batch path).
        {
            let qs_ptr: u64 = x_qs.device_pointer().cu_deviceptr();
            let qs_len: u64 = (k_total / 4) as u64;
            let ds_ptr: u64 = x_ds.device_pointer().cu_deviceptr();
            let ds_len: u64 = k_q8_blocks_total as u64;
            let x_ptr: u64 = x.device_pointer().cu_deviceptr() + x_row_bytes as u64;
            let x_len: u64 = x.size() as u64 - (x_row_bytes / 4) as u64;
            let k_u32: u32 = k_total as u32;
            let mut params: [*mut c_void; 7] = [
                &qs_ptr as *const _ as *mut c_void,
                &qs_len as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &ds_len as *const _ as *mut c_void,
                &x_ptr as *const _ as *mut c_void,
                &x_len as *const _ as *mut c_void,
                &k_u32 as *const _ as *mut c_void,
            ];
            let grid_x = k_q8_blocks_total.div_ceil(Q8_BLOCKS_PER_CTA) as u32;
            unsafe {
                launch_kernel(
                    q8_quant_fn,
                    (grid_x, 1, 1),
                    (BLOCK_DIM, 1, 1),
                    0,
                    cu_stream,
                    &mut params,
                )
            }
            .map_err(|e| {
                KernelError::InvalidConfig(format!("quantize_q8_1 kpar8_batch_rp: {e}"))
            })?;
        }

        // Launch the rows-parallel batch kpar8 kernel: grid (m, n) --
        // blockIdx.x = activation row, blockIdx.y = output neuron (the m
        // sibling CTAs of one neuron are consecutive in linear block
        // order, so they are co-resident and L2-share the weight row).
        {
            let wt_ptr: u64 = packed.device_pointer().cu_deviceptr();
            let qs_ptr: u64 = x_qs.device_pointer().cu_deviceptr();
            let ds_ptr: u64 = x_ds.device_pointer().cu_deviceptr();
            let ou_ptr: u64 = out.device_pointer().cu_deviceptr() + out_row_bytes as u64;
            let n_u32: u32 = n as u32;
            let kb_u32: u32 = k_blocks as u32;
            let mut params: [*mut c_void; 6] = [
                &wt_ptr as *const _ as *mut c_void,
                &qs_ptr as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &ou_ptr as *const _ as *mut c_void,
                &n_u32 as *const _ as *mut c_void,
                &kb_u32 as *const _ as *mut c_void,
            ];
            unsafe {
                launch_kernel(
                    batch_fn,
                    (m as u32, n_u32, 1),
                    (256, 1, 1), // 8 warps (kpar8 structure)
                    0,           // static smem in PTX (128 bytes)
                    cu_stream,
                    &mut params,
                )
            }
            .map_err(|e| KernelError::InvalidConfig(format!("kpar8_batch_rp q4k gemv: {e}")))?;
        }

        // No stream.synchronize() -- caller owns the sync.
        Ok(())
    }

    /// True when the rows-parallel batch kpar8 kernel is loaded.
    pub fn has_sm120_kpar_batch_rp(&self) -> bool {
        self.cu_sm120_kpar_batch_rp.is_some() && self.cu_q8_quantize.is_some()
    }

    /// True when the grouped MoE kpar8 kernel is loaded.
    pub fn has_kpar_moe(&self) -> bool {
        self.cu_kpar_moe.is_some() && self.cu_q8_quantize.is_some()
    }

    /// Grouped MoE Q4K GEMV (see [`q4k_gemv_v4_ptx::PTX_MOE`]): computes
    /// out[k, n] = blob[sel[k]] . act_row(k * x_row_stride) for ALL
    /// selection slots in ONE launch -- grid (n_slots, n), per-slot math
    /// bit-identical to a per-expert kpar8 launch on the same blob bytes.
    ///
    /// `blob` is the contiguous [n_experts, n, k_blocks, 36-u32] raw-GGUF
    /// Q4K weight blob; `sel` is the i32 [n_slots] expert-id tensor;
    /// `x` is quantized (Q8_1, m = n_slots * x_row_stride rows, or 1 row
    /// when x_row_stride == 0) into the CALLER-MANAGED `x_qs`/`x_ds`
    /// scratch first. `out` is the [n_slots * n] slot-major output. All
    /// launches are async (no sync, no alloc) -- decode-loop safe.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_moe_grouped_rows(
        &self,
        x: &Arc<Tensor<f32>>,
        x_row: usize,
        blob: &Arc<Tensor<u32>>,
        sel: &Arc<Tensor<i32>>,
        out: &Arc<Tensor<f32>>,
        out_row: usize,
        n_slots: usize,
        n: usize,
        k_blocks: usize,
        x_row_stride: usize,
        x_qs: &Arc<Tensor<u32>>,
        x_ds: &Arc<Tensor<u32>>,
    ) -> Result<()> {
        if n_slots == 0 || n_slots > MAX_MOE_SLOTS {
            return Err(KernelError::InvalidConfig(format!(
                "forward_moe_grouped_rows: n_slots must be in 1..={MAX_MOE_SLOTS}; got {n_slots}"
            )));
        }
        let moe_fn = match self.cu_kpar_moe {
            Some(f) => f,
            None => return Err(KernelError::InvalidConfig("kpar8_moe not loaded".into())),
        };
        let q8_quant_fn = match self.cu_q8_quantize {
            Some(f) => f,
            None => {
                return Err(KernelError::InvalidConfig(
                    "q8 quantize kernel not loaded".into(),
                ))
            }
        };
        let k = k_blocks * 256;
        let m = if x_row_stride == 0 { 1 } else { n_slots };
        let k_total = m * k;
        if x_row + m > x.size() / k {
            return Err(KernelError::InvalidConfig(format!(
                "forward_moe_grouped_rows: x slice [{x_row}, {}+{m}) x {k} exceeds tensor",
                x_row
            )));
        }
        if sel.size() < n_slots {
            return Err(KernelError::InvalidConfig(format!(
                "forward_moe_grouped_rows: sel has {} entries, need {n_slots}",
                sel.size()
            )));
        }
        if out_row + n_slots * n > out.size() {
            return Err(KernelError::InvalidConfig(format!(
                "forward_moe_grouped_rows: out slice [{out_row}, +{}) exceeds tensor ({})",
                n_slots * n,
                out.size()
            )));
        }
        let k_q8_blocks_total = k_total.div_ceil(32);
        let cu_stream = self.stream.cu_stream();
        let row_bytes = k * 4;

        // Quantize the activation window in one async call (m rows; 1 row
        // when every slot shares the activation -- gate/up).
        {
            let qs_ptr: u64 = x_qs.device_pointer().cu_deviceptr();
            let qs_len: u64 = (k_total / 4) as u64;
            let ds_ptr: u64 = x_ds.device_pointer().cu_deviceptr();
            let ds_len: u64 = k_q8_blocks_total as u64;
            let x_ptr: u64 = x.device_pointer().cu_deviceptr() + (x_row * row_bytes) as u64;
            let x_len: u64 = x.size() as u64 - (x_row * k) as u64;
            let k_u32: u32 = k_total as u32;
            let mut params: [*mut c_void; 7] = [
                &qs_ptr as *const _ as *mut c_void,
                &qs_len as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &ds_len as *const _ as *mut c_void,
                &x_ptr as *const _ as *mut c_void,
                &x_len as *const _ as *mut c_void,
                &k_u32 as *const _ as *mut c_void,
            ];
            let grid_x = k_q8_blocks_total.div_ceil(Q8_BLOCKS_PER_CTA) as u32;
            unsafe {
                launch_kernel(
                    q8_quant_fn,
                    (grid_x, 1, 1),
                    (BLOCK_DIM, 1, 1),
                    0,
                    cu_stream,
                    &mut params,
                )
            }
            .map_err(|e| KernelError::InvalidConfig(format!("quantize_q8_1 moe: {e}")))?;
        }

        // grid (n_slots, n): blockIdx.x = slot, blockIdx.y = neuron.
        {
            let wt_ptr: u64 = blob.device_pointer().cu_deviceptr();
            let sel_ptr: u64 = sel.device_pointer().cu_deviceptr();
            let qs_ptr: u64 = x_qs.device_pointer().cu_deviceptr();
            let ds_ptr: u64 = x_ds.device_pointer().cu_deviceptr();
            let ou_ptr: u64 = out.device_pointer().cu_deviceptr() + (out_row * n * 4) as u64;
            let n_u32: u32 = n as u32;
            let kb_u32: u32 = k_blocks as u32;
            let xs_u32: u32 = x_row_stride as u32;
            let mut params: [*mut c_void; 8] = [
                &wt_ptr as *const _ as *mut c_void,
                &sel_ptr as *const _ as *mut c_void,
                &qs_ptr as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &ou_ptr as *const _ as *mut c_void,
                &n_u32 as *const _ as *mut c_void,
                &kb_u32 as *const _ as *mut c_void,
                &xs_u32 as *const _ as *mut c_void,
            ];
            unsafe {
                launch_kernel(
                    moe_fn,
                    (n_slots as u32, n_u32, 1),
                    (256, 1, 1), // 8 warps (kpar8 structure)
                    0,           // static smem in PTX (128 bytes)
                    cu_stream,
                    &mut params,
                )
            }
            .map_err(|e| KernelError::InvalidConfig(format!("kpar8_moe q4k gemv: {e}")))?;
        }

        // No stream.synchronize() -- caller owns the sync.
        Ok(())
    }

    /// Returns true when ANY kpar dispatch kernel is available (sm120 or dp4a_kpar8 fallback).
    pub fn has_any_kpar(&self) -> bool {
        self.cu_q8_quantize.is_some() && self.kpar_dispatch.is_some()
    }

    /// Returns true when the dp4a_kpar8 kernel (8 warps/block) is compiled into the PTX.
    pub fn has_dp4a_kpar8(&self) -> bool {
        self.cu_q8_quantize.is_some() && self.cu_q8_dp4a_kpar8.is_some()
    }

    /// K-parallel Q4K+Q8_1 GEMV using 8 warps/block for 100% SM occupancy on large projections.
    ///
    /// Quantizes `x` to Q8_1 then launches `q4k_gemv_decode_q8_v3_kpar` (PTX name) with 256 threads/block.
    /// Use for n_rows >= 4096 (Q proj, O proj) where the 8-warp config saturates SM warp slots.
    ///
    /// Grid = (N, 1, 1). Block = (256, 1, 1). smem = 128 bytes.
    pub fn forward_dp4a_kpar8_d2d(
        &self,
        x: &Arc<Tensor<f32>>,
        packed: &Arc<Tensor<u32>>,
        n: usize,
        k_blocks: usize,
    ) -> Result<Arc<Tensor<f32>>> {
        let q8_quant_fn = match self.cu_q8_quantize {
            Some(f) => f,
            None => {
                return Err(KernelError::InvalidConfig(
                    "q8 quantize kernel not loaded".into(),
                ))
            }
        };
        let kpar_fn = match self.cu_q8_dp4a_kpar8 {
            Some(f) => f,
            None => {
                return Err(KernelError::InvalidConfig(
                    "dp4a_kpar8 kernel not loaded".into(),
                ))
            }
        };

        let k = k_blocks * 256;
        let k_q8_blocks = k.div_ceil(32);

        let use_scratch = self.q8_qs_scratch.borrow().as_ref()
            .map(|t| t.size() >= k / 4)
            .unwrap_or(false)
            // out scratch must fit n too (undersized reuse = OOB kernel write;
            // compute-sanitizer 2026-11-17)
            && self.q8_out_scratch.borrow().as_ref()
                .map(|t| t.size() >= n)
                .unwrap_or(false);

        let x_qs_arc: Arc<Tensor<u32>>;
        let x_ds_arc: Arc<Tensor<u32>>;
        let out_arc: Arc<Tensor<f32>>;

        if use_scratch {
            x_qs_arc = self.q8_qs_scratch.borrow().as_ref().unwrap().clone();
            x_ds_arc = self.q8_ds_scratch.borrow().as_ref().unwrap().clone();
            out_arc = self.q8_out_scratch.borrow().as_ref().unwrap().clone();
        } else {
            x_qs_arc = Arc::new(
                api::zeros::<u32>(&[k / 4])
                    .sync_on(&self.stream)
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
            );
            x_ds_arc = Arc::new(
                api::zeros::<u32>(&[k_q8_blocks])
                    .sync_on(&self.stream)
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
            );
            out_arc = Arc::new(
                api::zeros::<f32>(&[n])
                    .sync_on(&self.stream)
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
            );
        }
        let x_qs = x_qs_arc.as_ref();
        let x_ds = x_ds_arc.as_ref();
        let out = out_arc.as_ref();

        let cu_stream = self.stream.cu_stream();

        // -- Launch quantize_q8_1 --------------------------------------------
        {
            let qs_ptr: u64 = x_qs.device_pointer().cu_deviceptr();
            let qs_len: u64 = (k / 4) as u64;
            let ds_ptr: u64 = x_ds.device_pointer().cu_deviceptr();
            let ds_len: u64 = k_q8_blocks as u64;
            let x_ptr: u64 = x.device_pointer().cu_deviceptr();
            let x_len: u64 = x.size() as u64;
            let k_u32: u32 = k as u32;

            let mut params: [*mut c_void; 7] = [
                &qs_ptr as *const _ as *mut c_void,
                &qs_len as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &ds_len as *const _ as *mut c_void,
                &x_ptr as *const _ as *mut c_void,
                &x_len as *const _ as *mut c_void,
                &k_u32 as *const _ as *mut c_void,
            ];
            let grid_x = k_q8_blocks.div_ceil(Q8_BLOCKS_PER_CTA) as u32;
            unsafe {
                launch_kernel(
                    q8_quant_fn,
                    (grid_x, 1, 1),
                    (BLOCK_DIM, 1, 1),
                    0,
                    cu_stream,
                    &mut params,
                )
            }
            .map_err(|e| KernelError::InvalidConfig(format!("oxide quantize_q8_1 (kpar): {e}")))?;
        }

        // -- Launch q4k_gemv_dp4a_kpar8 (PTX: q4k_gemv_decode_q8_v3_kpar) -------------------------------
        {
            let out_ptr: u64 = out.device_pointer().cu_deviceptr();
            let out_len: u64 = n as u64;
            let qs_ptr: u64 = x_qs.device_pointer().cu_deviceptr();
            let qs_len: u64 = (k / 4) as u64;
            let ds_ptr: u64 = x_ds.device_pointer().cu_deviceptr();
            let ds_len: u64 = k_q8_blocks as u64;
            let pk_ptr: u64 = packed.device_pointer().cu_deviceptr();
            let pk_len: u64 = packed.size() as u64;
            let n_u32: u32 = n as u32;
            let kb_u32: u32 = k_blocks as u32;

            let mut params: [*mut c_void; 10] = [
                &out_ptr as *const _ as *mut c_void,
                &out_len as *const _ as *mut c_void,
                &qs_ptr as *const _ as *mut c_void,
                &qs_len as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &ds_len as *const _ as *mut c_void,
                &pk_ptr as *const _ as *mut c_void,
                &pk_len as *const _ as *mut c_void,
                &n_u32 as *const _ as *mut c_void,
                &kb_u32 as *const _ as *mut c_void,
            ];
            // smem: 32 f32 slots = 128 bytes (8 warps x 4 mw slots; Blackwell predicated-smem safe).
            let smem_bytes: u32 = 32 * 4;
            unsafe {
                launch_kernel(
                    kpar_fn,
                    (n as u32, 1, 1),
                    (BLOCK_DIM_KPAR, 1, 1),
                    smem_bytes,
                    cu_stream,
                    &mut params,
                )
            }
            .map_err(|e| KernelError::InvalidConfig(format!("oxide q4k_gemv_dp4a_kpar8: {e}")))?;
        }

        Ok(out_arc)
    }

    /// Unified kpar dispatch: uses sm120_dp4a_kpar8 (sm_120, native GGUF) when loaded, else dp4a_kpar8 (sm_80).
    ///
    /// The best variant was selected at construction time via `kpar_dispatch`.  The caller
    /// must ensure `packed` has the matching format: native 36-u32 for sm120, repacked 42-u32
    /// for dp4a_kpar8.  This is guaranteed by `uses_raw_gguf` driving the upload format.
    ///
    /// Grid = (N, 1, 1). Block = (256, 1, 1). smem = 128 bytes.
    pub fn forward_best_kpar_d2d(
        &self,
        x: &Arc<Tensor<f32>>,
        packed: &Arc<Tensor<u32>>,
        n: usize,
        k_blocks: usize,
    ) -> Result<Arc<Tensor<f32>>> {
        let q8_quant_fn = match self.cu_q8_quantize {
            Some(f) => f,
            None => {
                return Err(KernelError::InvalidConfig(
                    "q8 quantize kernel not loaded".into(),
                ))
            }
        };
        let kv = match &self.kpar_dispatch {
            Some(v) => v,
            None => {
                return Err(KernelError::InvalidConfig(
                    "no kpar kernel available".into(),
                ))
            }
        };

        let k = k_blocks * 256;
        let k_q8_blocks = k.div_ceil(32);
        let use_scratch = self.q8_qs_scratch.borrow().as_ref()
            .map(|t| t.size() >= k / 4)
            .unwrap_or(false)
            // out scratch must fit n too (undersized reuse = OOB kernel write;
            // compute-sanitizer 2026-11-17)
            && self.q8_out_scratch.borrow().as_ref()
                .map(|t| t.size() >= n)
                .unwrap_or(false);

        let x_qs_arc: Arc<Tensor<u32>>;
        let x_ds_arc: Arc<Tensor<u32>>;
        let out_arc: Arc<Tensor<f32>>;
        // With uses_raw_gguf=false (repacked format), K/V are dispatched via
        // dispatch_kv_on_stream (basic f32 GEMV to slot tensors), not through this
        // function. The q8_out_scratch aliasing issue doesn't arise.
        if use_scratch {
            x_qs_arc = self.q8_qs_scratch.borrow().as_ref().unwrap().clone();
            x_ds_arc = self.q8_ds_scratch.borrow().as_ref().unwrap().clone();
            out_arc = self.q8_out_scratch.borrow().as_ref().unwrap().clone();
        } else {
            x_qs_arc = Arc::new(
                api::zeros::<u32>(&[k / 4])
                    .sync_on(&self.stream)
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
            );
            x_ds_arc = Arc::new(
                api::zeros::<u32>(&[k_q8_blocks])
                    .sync_on(&self.stream)
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
            );
            out_arc = Arc::new(
                api::zeros::<f32>(&[n])
                    .sync_on(&self.stream)
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
            );
        }
        let x_qs = x_qs_arc.as_ref();
        let x_ds = x_ds_arc.as_ref();
        let out = out_arc.as_ref();
        let cu_stream = self.stream.cu_stream();

        // -- quantize_q8_1 ---------------------------------------------------
        {
            let qs_ptr: u64 = x_qs.device_pointer().cu_deviceptr();
            let qs_len: u64 = (k / 4) as u64;
            let ds_ptr: u64 = x_ds.device_pointer().cu_deviceptr();
            let ds_len: u64 = k_q8_blocks as u64;
            let x_ptr: u64 = x.device_pointer().cu_deviceptr();
            let x_len: u64 = x.size() as u64;
            let k_u32: u32 = k as u32;
            let mut params: [*mut c_void; 7] = [
                &qs_ptr as *const _ as *mut c_void,
                &qs_len as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &ds_len as *const _ as *mut c_void,
                &x_ptr as *const _ as *mut c_void,
                &x_len as *const _ as *mut c_void,
                &k_u32 as *const _ as *mut c_void,
            ];
            let grid_x = k_q8_blocks.div_ceil(Q8_BLOCKS_PER_CTA) as u32;
            unsafe {
                launch_kernel(
                    q8_quant_fn,
                    (grid_x, 1, 1),
                    (BLOCK_DIM, 1, 1),
                    0,
                    cu_stream,
                    &mut params,
                )
            }
            .map_err(|e| KernelError::InvalidConfig(format!("quantize_q8_1 (best_kpar): {e}")))?;
        }

        // -- Dispatch: sm120_dp4a_kpar8 (6 raw-ptr params) or dp4a_kpar8 (10 slice params) ----
        if kv.min_cc >= 1200 {
            // sm120_dp4a_kpar8: weights, act_qs, act_ds, out, n_rows, k_blocks  (6 raw-ptr params)
            let wt_ptr: u64 = packed.device_pointer().cu_deviceptr();
            let qs_ptr: u64 = x_qs.device_pointer().cu_deviceptr();
            let ds_ptr: u64 = x_ds.device_pointer().cu_deviceptr();
            let ou_ptr: u64 = out.device_pointer().cu_deviceptr();
            let n_u32: u32 = n as u32;
            let kb_u32: u32 = k_blocks as u32;
            let mut params: [*mut c_void; 6] = [
                &wt_ptr as *const _ as *mut c_void,
                &qs_ptr as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &ou_ptr as *const _ as *mut c_void,
                &n_u32 as *const _ as *mut c_void,
                &kb_u32 as *const _ as *mut c_void,
            ];
            // sm120_dp4a_kpar8 uses STATIC shared memory (.shared .align 4 .b8 smem_buf[128]).
            // Pass sharedMemBytes=128 to match dp4a_kpar8 and ensure CUDA graph captures
            // the correct smem footprint (static+dynamic = 128+128 = 256 total, all OK).
            unsafe {
                launch_kernel(
                    kv.cu_fn,
                    (n as u32, 1, 1),
                    (BLOCK_DIM_KPAR, 1, 1),
                    128,
                    cu_stream,
                    &mut params,
                )
            }
            .map_err(|e| KernelError::InvalidConfig(format!("q4k_gemv_sm120_dp4a_kpar8: {e}")))?;
        } else {
            // dp4a_kpar8: out (ptr+len), x_qs (ptr+len), x_ds (ptr+len), packed (ptr+len), n, k_blocks
            let out_ptr: u64 = out.device_pointer().cu_deviceptr();
            let out_len: u64 = n as u64;
            let qs_ptr: u64 = x_qs.device_pointer().cu_deviceptr();
            let qs_len: u64 = (k / 4) as u64;
            let ds_ptr: u64 = x_ds.device_pointer().cu_deviceptr();
            let ds_len: u64 = k_q8_blocks as u64;
            let pk_ptr: u64 = packed.device_pointer().cu_deviceptr();
            let pk_len: u64 = packed.size() as u64;
            let n_u32: u32 = n as u32;
            let kb_u32: u32 = k_blocks as u32;
            let mut params: [*mut c_void; 10] = [
                &out_ptr as *const _ as *mut c_void,
                &out_len as *const _ as *mut c_void,
                &qs_ptr as *const _ as *mut c_void,
                &qs_len as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &ds_len as *const _ as *mut c_void,
                &pk_ptr as *const _ as *mut c_void,
                &pk_len as *const _ as *mut c_void,
                &n_u32 as *const _ as *mut c_void,
                &kb_u32 as *const _ as *mut c_void,
            ];
            unsafe {
                launch_kernel(
                    kv.cu_fn,
                    (n as u32, 1, 1),
                    (BLOCK_DIM_KPAR, 1, 1),
                    128,
                    cu_stream,
                    &mut params,
                )
            }
            .map_err(|e| {
                KernelError::InvalidConfig(format!("q4k_gemv_dp4a_kpar8 (fallback): {e}"))
            })?;
        }

        Ok(out_arc)
    }

    /// Quantize `x` (f32 K-vector) -> Q8_1 packed int8 + scales, then run Q4K GEMV.
    ///
    /// Allocates temporary Q8_1 buffers, chains two kernel launches on the stream,
    /// syncs, and returns the output tensor.
    pub fn forward_q8_d2d(
        &self,
        x: &Arc<Tensor<f32>>,
        packed: &Arc<Tensor<u32>>,
        n: usize,
        k_blocks: usize,
    ) -> Result<Arc<Tensor<f32>>> {
        // Prefer dp4a_raw (raw GGUF, 14% less DRAM) > dp4a (VDR=2) > dp4a_kpar4 > v1.
        let (q8_quant_fn, q8_gemv_fn, kernel_variant) = match &self.cu_q8_quantize {
            Some(q) => {
                if self.uses_raw_gguf {
                    if let Some(g3r) = &self.cu_q8_dp4a_raw {
                        (*q, *g3r, 4u8)
                    } else if let Some(g3) = &self.cu_q8_dp4a {
                        (*q, *g3, 3u8)
                    } else if let Some(g2) = &self.cu_q8_dp4a_kpar4 {
                        (*q, *g2, 2u8)
                    } else if let Some(g) = &self.cu_q8_gemv {
                        (*q, *g, 1u8)
                    } else {
                        return Err(KernelError::InvalidConfig(
                            "Q8 GEMV kernel not loaded".into(),
                        ));
                    }
                } else if let Some(g3) = &self.cu_q8_dp4a {
                    (*q, *g3, 3u8)
                } else if let Some(g2) = &self.cu_q8_dp4a_kpar4 {
                    (*q, *g2, 2u8)
                } else if let Some(g) = &self.cu_q8_gemv {
                    (*q, *g, 1u8)
                } else {
                    return Err(KernelError::InvalidConfig(
                        "Q8 GEMV kernel not loaded".into(),
                    ));
                }
            }
            _ => return Err(KernelError::InvalidConfig("Q8 kernels not loaded".into())),
        };
        let use_v2 = kernel_variant >= 2;

        let k = k_blocks * 256; // total activation elements
        let k_q8_blocks = k.div_ceil(32); // number of Q8_1 blocks

        // Use pre-allocated scratch when available (required during CUDA graph capture --
        // allocating on a capturing stream causes CUDA error 900).  Fall back to fresh
        // allocation only when pre_allocate_q8_scratch has not been called yet.
        let use_scratch = self.q8_qs_scratch.borrow().as_ref()
            .map(|t| t.size() >= k / 4)
            .unwrap_or(false)
            // out scratch must fit n too (undersized reuse = OOB kernel write;
            // compute-sanitizer 2026-11-17)
            && self.q8_out_scratch.borrow().as_ref()
                .map(|t| t.size() >= n)
                .unwrap_or(false);

        let x_qs_arc: Arc<Tensor<u32>>;
        let x_ds_arc: Arc<Tensor<u32>>;
        let out_arc: Arc<Tensor<f32>>;

        if use_scratch {
            x_qs_arc = self.q8_qs_scratch.borrow().as_ref().unwrap().clone();
            x_ds_arc = self.q8_ds_scratch.borrow().as_ref().unwrap().clone();
            out_arc = self.q8_out_scratch.borrow().as_ref().unwrap().clone();
        } else {
            x_qs_arc = Arc::new(
                api::zeros::<u32>(&[k / 4])
                    .sync_on(&self.stream)
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
            );
            x_ds_arc = Arc::new(
                api::zeros::<u32>(&[k_q8_blocks])
                    .sync_on(&self.stream)
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
            );
            out_arc = Arc::new(
                api::zeros::<f32>(&[n])
                    .sync_on(&self.stream)
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
            );
        }
        let x_qs = x_qs_arc.as_ref();
        let x_ds = x_ds_arc.as_ref();
        let out = out_arc.as_ref();

        let cu_stream = self.stream.cu_stream();

        // -- Launch quantize_q8_1 --------------------------------------------
        {
            let qs_ptr: u64 = x_qs.device_pointer().cu_deviceptr();
            let qs_len: u64 = (k / 4) as u64;
            let ds_ptr: u64 = x_ds.device_pointer().cu_deviceptr();
            let ds_len: u64 = k_q8_blocks as u64;
            let x_ptr: u64 = x.device_pointer().cu_deviceptr();
            let x_len: u64 = x.size() as u64;
            let k_u32: u32 = k as u32;

            let mut params: [*mut c_void; 7] = [
                &qs_ptr as *const _ as *mut c_void,
                &qs_len as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &ds_len as *const _ as *mut c_void,
                &x_ptr as *const _ as *mut c_void,
                &x_len as *const _ as *mut c_void,
                &k_u32 as *const _ as *mut c_void,
            ];

            let grid_x = k_q8_blocks.div_ceil(Q8_BLOCKS_PER_CTA) as u32;
            unsafe {
                launch_kernel(
                    q8_quant_fn,
                    (grid_x, 1, 1),
                    (BLOCK_DIM, 1, 1),
                    0,
                    cu_stream,
                    &mut params,
                )
            }
            .map_err(|e| KernelError::InvalidConfig(format!("oxide quantize_q8_1: {e}")))?;
        }

        // -- Launch q4k_gemv_decode_q8 ---------------------------------------
        {
            let out_ptr: u64 = out.device_pointer().cu_deviceptr();
            let out_len: u64 = n as u64;
            let qs_ptr: u64 = x_qs.device_pointer().cu_deviceptr();
            let qs_len: u64 = (k / 4) as u64;
            let ds_ptr: u64 = x_ds.device_pointer().cu_deviceptr();
            let ds_len: u64 = k_q8_blocks as u64;
            let pk_ptr: u64 = packed.device_pointer().cu_deviceptr();
            let pk_len: u64 = packed.size() as u64;
            let n_u32: u32 = n as u32;
            let kb_u32: u32 = k_blocks as u32;

            let mut params: [*mut c_void; 10] = [
                &out_ptr as *const _ as *mut c_void,
                &out_len as *const _ as *mut c_void,
                &qs_ptr as *const _ as *mut c_void,
                &qs_len as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &ds_len as *const _ as *mut c_void,
                &pk_ptr as *const _ as *mut c_void,
                &pk_len as *const _ as *mut c_void,
                &n_u32 as *const _ as *mut c_void,
                &kb_u32 as *const _ as *mut c_void,
            ];

            // v2: one block per output neuron (all WARPS_PER_BLOCK warps cooperate on K).
            // v1: ceil(N/WARPS_PER_BLOCK) blocks (one warp per neuron).
            // smem: 32 f32 slots = 128 bytes. The cross-warp reduce uses lanes 0..3 of warp 0
            // to read smem[(w*4+lane)] for w=0..3, lane=0..3 (max index=15, 16 slots needed).
            // BUT on Blackwell sm_120, predicated-but-still-executing lanes 4..31 of warp 0
            // also execute the smem load for their lane index (4..31), requiring 32 slots = 128
            // bytes to avoid trapping on OOB shared-memory access. Use 128 bytes for all
            // v2/v3/v3r kernels to be safe on Blackwell hardware.
            let (grid_x, smem_bytes) = if use_v2 {
                (n as u32, 32 * 4) // 128 bytes: 32 f32 slots (Blackwell predicated-smem safety)
            } else {
                (n.div_ceil(WARPS_PER_BLOCK as usize) as u32, 0)
            };
            let kernel_name = match kernel_variant {
                3 => "q4k_gemv_decode_q8_v3",
                2 => "q4k_gemv_decode_q8_v2",
                _ => "q4k_gemv_decode_q8",
            };
            unsafe {
                launch_kernel(
                    q8_gemv_fn,
                    (grid_x, 1, 1),
                    (BLOCK_DIM, 1, 1),
                    smem_bytes,
                    cu_stream,
                    &mut params,
                )
            }
            .map_err(|e| KernelError::InvalidConfig(format!("oxide {kernel_name}: {e}")))?;
        }

        // No stream.synchronize() here -- the caller (CUDA graph or direct dispatch)
        // is responsible for synchronization.  Adding a sync inside capture mode
        // would cause CUDA error 900 (operation not permitted when stream is capturing).

        Ok(out_arc)
    }

    /// Fused gate+up GEMV with inline SiLU: one kernel for both FFN projections.
    ///
    /// Quantizes `x` into Q8_1 once, then launches `q4k_gemv_fused_silu_mul` which
    /// computes `out[i] = silu(gate_dot[i]) * up_dot[i]` in a single pass.  Halves
    /// activation DRAM and kernel launches vs two `forward_q8_d2d` + SiLU-mul calls.
    ///
    /// Returns `Err` when the fused kernel is not compiled into the PTX (caller should
    /// fall back to two separate GEMVs + SiLU-mul).
    pub fn forward_fused_silu_dp4a_d2d(
        &self,
        x: &Arc<Tensor<f32>>,
        gate_packed: &Arc<Tensor<u32>>,
        up_packed: &Arc<Tensor<u32>>,
        n: usize,
        k_blocks: usize,
    ) -> Result<Arc<Tensor<f32>>> {
        let fused_fn = match self.cu_fused_silu {
            Some(f) => f,
            None => {
                return Err(KernelError::InvalidConfig(
                    "fused silu kernel not loaded".into(),
                ))
            }
        };
        let q8_quant_fn = match self.cu_q8_quantize {
            Some(f) => f,
            None => {
                return Err(KernelError::InvalidConfig(
                    "q8 quantize kernel not loaded".into(),
                ))
            }
        };

        let k = k_blocks * 256;
        let k_q8_blocks = k.div_ceil(32);

        // Reuse pre-allocated Q8_1 scratch (required during CUDA graph capture).
        // The out scratch must ALSO fit n: reusing an undersized fused_silu
        // scratch made the kernel write past the tensor (compute-sanitizer,
        // 2026-11-17 -- the engine sizes it to max_n, but nothing enforced
        // that at the reuse site).
        let use_scratch = self
            .q8_qs_scratch
            .borrow()
            .as_ref()
            .map(|t| t.size() >= k / 4)
            .unwrap_or(false)
            && self
                .fused_silu_scratch
                .borrow()
                .as_ref()
                .map(|t| t.size() >= n)
                .unwrap_or(false);

        let x_qs_arc: Arc<Tensor<u32>>;
        let x_ds_arc: Arc<Tensor<u32>>;
        let out_arc: Arc<Tensor<f32>>;

        if use_scratch && self.fused_silu_scratch.borrow().is_some() {
            x_qs_arc = self.q8_qs_scratch.borrow().as_ref().unwrap().clone();
            x_ds_arc = self.q8_ds_scratch.borrow().as_ref().unwrap().clone();
            out_arc = self.fused_silu_scratch.borrow().as_ref().unwrap().clone();
        } else {
            x_qs_arc = Arc::new(
                api::zeros::<u32>(&[k / 4])
                    .sync_on(&self.stream)
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
            );
            x_ds_arc = Arc::new(
                api::zeros::<u32>(&[k_q8_blocks])
                    .sync_on(&self.stream)
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
            );
            out_arc = Arc::new(
                api::zeros::<f32>(&[n])
                    .sync_on(&self.stream)
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
            );
        }

        let cu_stream = self.stream.cu_stream();

        // -- Launch quantize_q8_1 --------------------------------------------
        {
            let qs_ptr: u64 = x_qs_arc.device_pointer().cu_deviceptr();
            let qs_len: u64 = (k / 4) as u64;
            let ds_ptr: u64 = x_ds_arc.device_pointer().cu_deviceptr();
            let ds_len: u64 = k_q8_blocks as u64;
            let x_ptr: u64 = x.device_pointer().cu_deviceptr();
            let x_len: u64 = x.size() as u64;
            let k_u32: u32 = k as u32;

            let mut params: [*mut c_void; 7] = [
                &qs_ptr as *const _ as *mut c_void,
                &qs_len as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &ds_len as *const _ as *mut c_void,
                &x_ptr as *const _ as *mut c_void,
                &x_len as *const _ as *mut c_void,
                &k_u32 as *const _ as *mut c_void,
            ];
            let grid_x = k_q8_blocks.div_ceil(Q8_BLOCKS_PER_CTA) as u32;
            unsafe {
                launch_kernel(
                    q8_quant_fn,
                    (grid_x, 1, 1),
                    (BLOCK_DIM, 1, 1),
                    0,
                    cu_stream,
                    &mut params,
                )
            }
            .map_err(|e| KernelError::InvalidConfig(format!("oxide quantize_q8_1 (fused): {e}")))?;
        }

        // -- Launch q4k_gemv_fused_silu_mul ----------------------------------
        {
            let out_ptr: u64 = out_arc.device_pointer().cu_deviceptr();
            let out_len: u64 = n as u64;
            let gate_ptr: u64 = gate_packed.device_pointer().cu_deviceptr();
            let gate_len: u64 = gate_packed.size() as u64;
            let up_ptr: u64 = up_packed.device_pointer().cu_deviceptr();
            let up_len: u64 = up_packed.size() as u64;
            let qs_ptr: u64 = x_qs_arc.device_pointer().cu_deviceptr();
            let qs_len: u64 = (k / 4) as u64;
            let ds_ptr: u64 = x_ds_arc.device_pointer().cu_deviceptr();
            let ds_len: u64 = k_q8_blocks as u64;
            let n_u32: u32 = n as u32;
            let kb_u32: u32 = k_blocks as u32;

            let mut params: [*mut c_void; 12] = [
                &out_ptr as *const _ as *mut c_void,
                &out_len as *const _ as *mut c_void,
                &gate_ptr as *const _ as *mut c_void,
                &gate_len as *const _ as *mut c_void,
                &up_ptr as *const _ as *mut c_void,
                &up_len as *const _ as *mut c_void,
                &qs_ptr as *const _ as *mut c_void,
                &qs_len as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &ds_len as *const _ as *mut c_void,
                &n_u32 as *const _ as *mut c_void,
                &kb_u32 as *const _ as *mut c_void,
            ];
            // 32 f32 smem slots = 128 bytes (Blackwell predicated-smem safety, same as v3)
            let smem_bytes: u32 = 32 * 4;
            unsafe {
                launch_kernel(
                    fused_fn,
                    (n as u32, 1, 1),
                    (BLOCK_DIM, 1, 1),
                    smem_bytes,
                    cu_stream,
                    &mut params,
                )
            }
            .map_err(|e| {
                KernelError::InvalidConfig(format!("oxide q4k_gemv_fused_silu_mul: {e}"))
            })?;
        }

        Ok(out_arc)
    }

    /// sm_120 hand-tuned fused gate+up GEMV with inline SiLU.
    ///
    /// Runs Q8_1 quantization (reusing pre-allocated scratch), then launches
    /// `q4k_fused_silu_sm120_dp4a` which computes `out[i] = silu(gate[i]) * up[i]`
    /// in a single pass. Preferred over `forward_fused_silu_dp4a_d2d` on Blackwell.
    pub fn forward_sm120_fused_silu_d2d(
        &self,
        x: &Arc<Tensor<f32>>,
        gate_packed: &Arc<Tensor<u32>>,
        up_packed: &Arc<Tensor<u32>>,
        n: usize,
        k_blocks: usize,
    ) -> Result<Arc<Tensor<f32>>> {
        let fused_fn = match self.cu_sm120_fused_silu {
            Some(f) => f,
            None => {
                return Err(KernelError::InvalidConfig(
                    "sm120_fused_silu not loaded".into(),
                ))
            }
        };
        let q8_quant_fn = match self.cu_q8_quantize {
            Some(f) => f,
            None => {
                return Err(KernelError::InvalidConfig(
                    "q8 quantize kernel not loaded".into(),
                ))
            }
        };

        let k = k_blocks * 256;
        let k_q8_blocks = k.div_ceil(32);

        // Reuse pre-allocated scratch tensors (required during CUDA graph capture).
        // The out scratch must ALSO fit n: reusing an undersized fused_silu
        // scratch made the kernel write past the tensor (compute-sanitizer,
        // 2026-11-17 -- the engine sizes it to max_n, but nothing enforced
        // that at the reuse site).
        let use_scratch = self
            .q8_qs_scratch
            .borrow()
            .as_ref()
            .map(|t| t.size() >= k / 4)
            .unwrap_or(false)
            && self
                .fused_silu_scratch
                .borrow()
                .as_ref()
                .map(|t| t.size() >= n)
                .unwrap_or(false);

        let x_qs_arc: Arc<Tensor<u32>>;
        let x_ds_arc: Arc<Tensor<u32>>;
        let out_arc: Arc<Tensor<f32>>;

        if use_scratch && self.fused_silu_scratch.borrow().is_some() {
            x_qs_arc = self.q8_qs_scratch.borrow().as_ref().unwrap().clone();
            x_ds_arc = self.q8_ds_scratch.borrow().as_ref().unwrap().clone();
            out_arc = self.fused_silu_scratch.borrow().as_ref().unwrap().clone();
        } else {
            x_qs_arc = Arc::new(
                api::zeros::<u32>(&[k / 4])
                    .sync_on(&self.stream)
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
            );
            x_ds_arc = Arc::new(
                api::zeros::<u32>(&[k_q8_blocks])
                    .sync_on(&self.stream)
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
            );
            out_arc = Arc::new(
                api::zeros::<f32>(&[n])
                    .sync_on(&self.stream)
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
            );
        }

        let cu_stream = self.stream.cu_stream();

        // -- Launch quantize_q8_1 (same as oxide fused silu path) -----------
        {
            let qs_ptr: u64 = x_qs_arc.device_pointer().cu_deviceptr();
            let qs_len: u64 = (k / 4) as u64;
            let ds_ptr: u64 = x_ds_arc.device_pointer().cu_deviceptr();
            let ds_len: u64 = k_q8_blocks as u64;
            let x_ptr: u64 = x.device_pointer().cu_deviceptr();
            let x_len: u64 = x.size() as u64;
            let k_u32: u32 = k as u32;

            let mut params: [*mut c_void; 7] = [
                &qs_ptr as *const _ as *mut c_void,
                &qs_len as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &ds_len as *const _ as *mut c_void,
                &x_ptr as *const _ as *mut c_void,
                &x_len as *const _ as *mut c_void,
                &k_u32 as *const _ as *mut c_void,
            ];
            let grid_x = k_q8_blocks.div_ceil(Q8_BLOCKS_PER_CTA) as u32;
            unsafe {
                launch_kernel(
                    q8_quant_fn,
                    (grid_x, 1, 1),
                    (BLOCK_DIM, 1, 1),
                    0,
                    cu_stream,
                    &mut params,
                )
            }
            .map_err(|e| {
                KernelError::InvalidConfig(format!("oxide quantize_q8_1 (sm120_fused): {e}"))
            })?;
        }

        // -- Launch q4k_fused_silu_sm120_dp4a --------------------------------
        // Parameters: gate, up, act_qs, act_ds, out, n, k_blocks (7 params, no lengths).
        {
            let gate_ptr: u64 = gate_packed.device_pointer().cu_deviceptr();
            let up_ptr: u64 = up_packed.device_pointer().cu_deviceptr();
            let qs_ptr: u64 = x_qs_arc.device_pointer().cu_deviceptr();
            let ds_ptr: u64 = x_ds_arc.device_pointer().cu_deviceptr();
            let out_ptr: u64 = out_arc.device_pointer().cu_deviceptr();
            let n_u32: u32 = n as u32;
            let kb_u32: u32 = k_blocks as u32;

            let mut params: [*mut c_void; 7] = [
                &gate_ptr as *const _ as *mut c_void,
                &up_ptr as *const _ as *mut c_void,
                &qs_ptr as *const _ as *mut c_void,
                &ds_ptr as *const _ as *mut c_void,
                &out_ptr as *const _ as *mut c_void,
                &n_u32 as *const _ as *mut c_void,
                &kb_u32 as *const _ as *mut c_void,
            ];
            // smem: 32 f32 slots = 128 bytes (gate[16] + up[16])
            let smem_bytes: u32 = 32 * 4;
            unsafe {
                launch_kernel(
                    fused_fn,
                    (n as u32, 1, 1),
                    (BLOCK_DIM, 1, 1),
                    smem_bytes,
                    cu_stream,
                    &mut params,
                )
            }
            .map_err(|e| KernelError::InvalidConfig(format!("sm120_fused_silu: {e}")))?;
        }

        Ok(out_arc)
    }
}

#[cfg(all(test, feature = "oxide-gemv"))]
mod embed_probe_tests {
    //! The stale-embed fence's negative controls (issue #23, 2026-12-28):
    //! the probe must PASS on the production embed and REJECT the stale
    //! artifact the bisect preserved. GPU tests — run on a GPU host like
    //! every other test in this crate's battery.

    use super::*;

    /// The stale artifact, byte-identical to the copy the mma16 round
    /// shipped to gx10-d33b as its crate-root fallback (md5 f4ad2283...).
    const STALE_FIXTURE: &[u8] = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/oxide_gemv_q4k_stale_f4ad2283.ptx"
    ));

    #[test]
    fn probe_passes_on_the_production_embed() {
        let device = Arc::new(cuda_core::Device::new(0).expect("cuda device"));
        let stream: Arc<Stream> = device
            .primary_context()
            .expect("ctx")
            .new_stream()
            .expect("stream");
        let oxide = OxideQ4kGemv::try_load(stream.clone()).expect(
            "oxide q4k load (the embed must be present + verified + probe-clean in test builds)",
        );
        let quant_fn = oxide
            .cu_q8_quantize
            .expect("production embed carries quantize_q8_1");
        let note = quantize_geometry_probe(quant_fn, &stream)
            .expect("the production embed fully covers the window grid");
        assert!(note.contains("full coverage"), "{note}");
    }

    #[test]
    fn probe_rejects_the_stale_artifact() {
        let device = Arc::new(cuda_core::Device::new(0).expect("cuda device"));
        let stream: Arc<Stream> = device
            .primary_context()
            .expect("ctx")
            .new_stream()
            .expect("stream");
        let _ = stream.context().bind_to_thread().ok();

        // Load the STALE module directly (the same driver path try_load
        // uses) and resolve its quantize_q8_1 — present in the stale
        // artifact, but 32-lane geometry.
        let ptx = std::str::from_utf8(STALE_FIXTURE).expect("stale fixture is PTX text");
        let c_ptx = CString::new(ptx).expect("stale fixture has no NUL bytes");
        let cu_module = unsafe {
            let mut module = std::mem::MaybeUninit::uninit();
            let ret = cuda_core::sys::cuModuleLoadData(
                module.as_mut_ptr(),
                c_ptx.as_ptr() as *const _,
            );
            assert_eq!(ret, 0, "stale fixture module load (JIT on this device)");
            module.assume_init()
        };
        let quant_fn = {
            let entry = CString::new(KERNEL_Q8_QUANTIZE).unwrap();
            let mut func = std::mem::MaybeUninit::uninit();
            let ret = unsafe {
                cuda_core::sys::cuModuleGetFunction(func.as_mut_ptr(), cu_module, entry.as_ptr())
            };
            assert_eq!(ret, 0, "stale artifact carries quantize_q8_1");
            unsafe { func.assume_init() }
        };

        // THE NEGATIVE CONTROL: the stale geometry under-covers the
        // production window grid — the bisect's 25%-coverage signature,
        // caught here in <1 s instead of as 48/64 mismatching probe rows.
        let err = quantize_geometry_probe(quant_fn, &stream)
            .expect_err("the stale 32-lane module must fail the coverage probe");
        assert!(err.contains("UNDER-COVERS"), "{err}");
        assert!(err.contains("stale-embed signature"), "{err}");

        // And the structural fingerprint rejects the same bytes without a
        // GPU (pinned in oxide_ptx_fingerprint's own unit tests; asserted
        // here to hold at the module level too).
        assert!(crate::oxide_ptx_fingerprint::verify_q4k_embed(STALE_FIXTURE).is_err());

        unsafe {
            let _ = cuda_core::sys::cuModuleUnload(cu_module);
        }
    }
}
