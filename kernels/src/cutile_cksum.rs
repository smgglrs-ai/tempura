//! ignition-loop #23 ign5: the intra-mixer DEVICE-side checksum kernel.
//!
//! The #23 site map (issuecomment-8086961729) brackets the ignition
//! entry INSIDE one `hc_mix` invocation (hc_a/hc_f divergent with
//! res_hc canonical entering the call). This module is the next-grain
//! probe: a deterministic per-tensor checksum computed ON DEVICE, one
//! launch per mixer stage output (norm / down / lo / inj / up / mix),
//! writing (sum32, hash32) partials for each of CKSUM_BLOCKS blocks
//! into a caller-owned slot. The host folds the partials and emits
//! the `[kv-cksum]` lines at prefill exit.
//!
//! PROBE-NEUTRALITY (the recorded FNV lessons, 2026-12-25): the
//! byte-wise HOST walker stretched mid-prefill inter-launch gaps
//! enough to shift the allocator regime and ignite a no-churn run.
//! This kernel adds NO sync, NO allocation (the slot array is a
//! one-time persistent buffer) and NO host crossing between the
//! mixer's kernels -- just one small async launch per stage, so the
//! mixer's take/put pool sequence and launch order are unchanged.
//! Both arms of an A/B pair run the same launches, so the comparison
//! stays exact.
//!
//! Determinism contract: block b covers the FIXED word range
//! [b*chunk, min((b+1)*chunk, n)); each thread scans its strided
//! subsequence with a per-thread FNV-1a (init depends only on the
//! global thread id); the partials are folded by thread 0 in fixed
//! ascending order after one bar.sync (the bar.sync-rendezvous
//! discipline, kernels/AGENTS.md -- no lock-free handoffs). Any
//! launch order or scheduler interleaving yields identical bits, so
//! an A/B difference at a site is a real buffer difference at that
//! stage. The checksum is NOT the host walker's FNV (parallel lanes
//! + folding); it never needs to be -- the differ compares the SAME
//! site across runs, never device vs host checksums.

use crate::{KernelError, Result};
use cuda_core::{launch_kernel, Stream};
use std::ffi::CString;
use std::sync::Arc;

/// Grid x: blocks per checkpoint launch. 64 blocks x 256 threads keeps
/// the largest checkpoint (m*hc_dim ~ 2.1M words) in the ~10-25 us
/// class while leaving the partial slot at 512 B.
pub const CKSUM_BLOCKS: u32 = 64;
/// Block x: threads per block (also the per-thread scan stride).
pub const CKSUM_THREADS: u32 = 256;
/// u32 partials per checkpoint slot (sum32 + hash32 per block).
pub const CKSUM_PARTIALS: usize = CKSUM_BLOCKS as usize * 2;

/// sm_120 PTX for `q4_cksum_partial`.
///
/// q4_cksum_partial(out: *mut u32, src: *const f32, n: u32, chunk: u32)
/// Grid: (CKSUM_BLOCKS, 1, 1); block: (256, 1, 1). Block b covers
/// words [b*chunk, min((b+1)*chunk, n)) of the f32 tensor reinterpreted
/// as u32 words (bit-exact: any bit flip anywhere moves the checksum).
/// Per thread: sum32 = wrapping add of the words it touches;
/// hash32 = FNV-1a over its strided subsequence
/// (h = (h ^ w) * 0x01000193, init 0x811c9dc5 ^ global_tid). Partials
/// go through smem, one bar.sync, thread 0 folds all 512 in ascending
/// order and writes out[2*b] = sum32, out[2*b+1] = hash32.
pub const CKSUM_PTX: &str = r#"
.version 8.7
.target sm_120
.address_size 64

.visible .entry q4_cksum_partial(
    .param .u64 param_out,
    .param .u64 param_src,
    .param .u32 param_n,
    .param .u32 param_chunk
)
{
    .reg .u32  %r<24>;
    .reg .u64  %rd<16>;
    .reg .f32  %f<4>;
    .reg .pred %p<6>;

    // smem: 256 sum32 partials then 256 hash32 partials.
    .shared .align 8 .b8 smem[2048];

    ld.param.u64 %rd0, [param_out];
    ld.param.u64 %rd1, [param_src];
    ld.param.u32 %r0, [param_n];
    ld.param.u32 %r1, [param_chunk];

    mov.u32 %r2, %ctaid.x;          // block
    mov.u32 %r3, %tid.x;            // tid (0..255)

    // start = block*chunk; end = min(start+chunk, n); idx = start+tid
    mul.lo.u32 %r8, %r2, %r1;
    add.u32 %r9, %r8, %r1;
    min.u32 %r9, %r9, %r0;
    add.u32 %r10, %r8, %r3;

    // sum = 0; hash = OFFSET ^ (block*256 + tid)
    mov.u32 %r4, 0;
    shl.b32 %r11, %r2, 8;
    add.u32 %r12, %r11, %r3;
    mov.u32 %r13, 0x811c9dc5;
    xor.b32 %r5, %r13, %r12;

SCAN:
    setp.ge.u32 %p1, %r10, %r9;
    @%p1 bra REDUCE;
    mul.wide.u32 %rd2, %r10, 4;
    add.u64 %rd3, %rd1, %rd2;
    ld.global.nc.f32 %f1, [%rd3];
    mov.b32 %r14, %f1;              // f32 bits as u32
    add.u32 %r4, %r4, %r14;         // sum += w
    xor.b32 %r15, %r5, %r14;        // hash ^= w
    mul.lo.u32 %r5, %r15, 0x01000193; // hash *= FNV prime (wrapping)
    add.u32 %r10, %r10, 256;
    bra SCAN;

REDUCE:
    // smem[tid] = sum; smem[256+tid] = hash
    mov.u32 %r16, smem;
    cvt.u64.u32 %rd4, %r16;
    cvt.u64.u32 %rd5, %r3;
    shl.b64 %rd6, %rd5, 2;
    add.u64 %rd6, %rd4, %rd6;       // &smem[tid]
    st.shared.u32 [%rd6], %r4;
    add.u64 %rd7, %rd6, 1024;       // &smem[256+tid]
    st.shared.u32 [%rd7], %r5;
    bar.sync 0;

    // thread 0 folds the 512 partials in ascending order.
    setp.ne.u32 %p2, %r3, 0;
    @%p2 bra DONE;
    mov.u32 %r4, 0;
    mov.u32 %r5, 0;
    mov.u32 %r17, 0;
    mov.u64 %rd8, %rd4;             // cursor = &smem[0]
FOLD:
    setp.ge.u32 %p3, %r17, 256;
    @%p3 bra STORE;
    ld.shared.u32 %r19, [%rd8];
    add.u32 %r4, %r4, %r19;
    add.u64 %rd10, %rd8, 1024;
    ld.shared.u32 %r19, [%rd10];
    add.u32 %r5, %r5, %r19;
    add.u64 %rd8, %rd8, 4;
    add.u32 %r17, %r17, 1;
    bra FOLD;

STORE:
    // out[2*block] = sum32; out[2*block+1] = hash32
    shl.b32 %r18, %r2, 3;
    cvt.u64.u32 %rd9, %r18;
    add.u64 %rd11, %rd0, %rd9;
    st.global.u32 [%rd11], %r4;
    st.global.u32 [%rd11+4], %r5;

DONE:
    ret;
}
"#;

/// Kernel entry-point name.
pub const CKSUM_ENTRY: &str = "q4_cksum_partial";

/// Host wrapper: loads `q4_cksum_partial` once and launches per-stage
/// checksums into caller-provided slot pointers (async, same stream as
/// the mixer -- stream-ordered against every later reuse of the
/// checkpointed buffer).
pub struct CksumGpu {
    module: cuda_core::sys::CUmodule,
    func: cuda_core::sys::CUfunction,
    stream: Arc<Stream>,
}

unsafe impl Send for CksumGpu {}
unsafe impl Sync for CksumGpu {}

impl CksumGpu {
    pub fn try_load(stream: Arc<Stream>) -> Option<Self> {
        const CUDA_SUCCESS: u32 = 0;
        let ptx = CString::new(CKSUM_PTX).unwrap_or_default();
        let mut module = std::mem::MaybeUninit::uninit();
        let rc = unsafe {
            cuda_core::sys::cuModuleLoadData(module.as_mut_ptr(), ptx.as_ptr() as *const _)
        };
        if rc != CUDA_SUCCESS {
            eprintln!("[mix-cksum] cuModuleLoadData failed (rc={rc})");
            return None;
        }
        let module = unsafe { module.assume_init() };
        let name = CString::new(CKSUM_ENTRY).unwrap_or_default();
        let mut func = std::mem::MaybeUninit::uninit();
        let rc = unsafe {
            cuda_core::sys::cuModuleGetFunction(func.as_mut_ptr(), module, name.as_ptr())
        };
        if rc != CUDA_SUCCESS {
            eprintln!("[mix-cksum] cuModuleGetFunction failed (rc={rc})");
            unsafe { cuda_core::sys::cuModuleUnload(module) };
            return None;
        }
        eprintln!(
            "[mix-cksum] q4_cksum_partial module loaded (grid {}x{}, sm_120)",
            CKSUM_BLOCKS, CKSUM_THREADS
        );
        Some(Self {
            module,
            func: unsafe { func.assume_init() },
            stream,
        })
    }

    /// Launch the checksum of `n` f32 words at device pointer `src_ptr`
    /// into the slot at device pointer `out_ptr` (CKSUM_PARTIALS u32s,
    /// fully overwritten by the launch). Async on the stored stream.
    pub fn launch(&self, src_ptr: u64, n: usize, out_ptr: u64) -> Result<()> {
        if n == 0 {
            return Err(KernelError::InvalidConfig("cksum: n == 0".into()));
        }
        let n32 = n as u32;
        let chunk = n.div_ceil(CKSUM_BLOCKS as usize).max(1) as u32;
        // Params must outlive the launch call (cuLaunchKernel reads the
        // param words through these addresses).
        let mut out = out_ptr;
        let mut src = src_ptr;
        let mut nn = n32;
        let mut ch = chunk;
        let mut params: Vec<*mut std::ffi::c_void> = vec![
            &mut out as *mut _ as *mut std::ffi::c_void,
            &mut src as *mut _ as *mut std::ffi::c_void,
            &mut nn as *mut _ as *mut std::ffi::c_void,
            &mut ch as *mut _ as *mut std::ffi::c_void,
        ];
        unsafe {
            launch_kernel(
                self.func,
                (CKSUM_BLOCKS, 1, 1),
                (CKSUM_THREADS, 1, 1),
                0,
                self.stream.cu_stream(),
                &mut params,
            )
            .map_err(|e| KernelError::InvalidConfig(format!("q4_cksum launch: {e}")))?;
        }
        Ok(())
    }
}

impl Drop for CksumGpu {
    fn drop(&mut self) {
        unsafe { cuda_core::sys::cuModuleUnload(self.module) };
    }
}
