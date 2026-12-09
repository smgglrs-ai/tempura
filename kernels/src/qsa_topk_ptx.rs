//! Device-side QSA cell selection (the exact `qsa_select_cells` oracle
//! as one warp): top-`top_pools` visible pools by score (descending,
//! ties -> lower pool index), their kpool cells each, the incomplete
//! tail cells, ascending cell order, -1-sentinel padding to the fixed
//! capacity -- byte-identical to the host selection given the same
//! scores. Replaces the per-layer in-step scores D2H + host sort +
//! cells H2D, making the QSA layers CUDA-graph capture-continuous
//! (the 2026-12-07 graph round's recorded follow-up (5b)).
//!
//! Semantics notes (each load-bearing for exactness):
//! - score ordering is the f32 BIT PATTERN as unsigned (scores are
//!   the positive-part sums, >= +0.0, so bits are monotonic) packed
//!   with the INVERTED pool index in the low half -- max.u64 then
//!   picks the higher score and, on ties, the LOWER index, exactly
//!   the host `sort_by` comparator.
//! - pool cells are written in ASCENDING pool order (the count of
//!   selected pools below j gives j's block), matching the host's
//!   final sort_unstable -- the gather kernel's online-softmax
//!   accumulation order is therefore unchanged.

use crate::{KernelError, Result};
use cuda_core::sys::{CUfunction, CUmodule};
use cuda_core::{launch_kernel, Stream};
use cutile::tensor::Tensor;
use std::ffi::{c_void, CString};
use std::sync::Arc;

/// Minimum compute capability (sm_120 = Blackwell consumer).
pub const MIN_CC: i32 = 1200;

pub const ENTRY: &str = "qsa_topk_sm120";

/// Max supported visible pools (smem: 32 KiB scores + 8 KiB taken +
/// 4 KiB sel = 44 KiB static). The host falls back to the in-step
/// host selection beyond this (and the decode graph disarms).
pub const MAX_POOLS: usize = 8192;
/// Max supported top_pools (the sel-order smem area, 1024 u32).
pub const MAX_TOP_POOLS: usize = 1024;

pub const PTX: &str = r#"
.version 8.7
.target sm_120
.address_size 64

// qsa_topk_sm120: ONE warp (block 32), grid 1. Every lane participates
// in the warp argmax; the selection is uniform after the butterfly.
.visible .entry qsa_topk_sm120(
    .param .u64 param_cells,
    .param .u64 param_scores,
    .param .u64 param_meta,
    .param .u32 param_top_pools,
    .param .u32 param_kpool,
    .param .u32 param_n_cells
)
{
    .reg .u32  %r<56>;
    .reg .u64  %rd<16>;
    .reg .f32  %f<4>;
    .reg .pred %p<12>;

    // smem: scores f32 [0, 32768) | taken u8 [32768, 40960) | sel u32 [40960, 45056)
    .shared .align 4 .b8 smem[45056];

    ld.param.u64 %rd0, [param_cells];
    ld.param.u64 %rd1, [param_scores];
    ld.param.u64 %rd2, [param_meta];
    ld.param.u32 %r4, [param_top_pools];
    ld.param.u32 %r5, [param_kpool];
    ld.param.u32 %r6, [param_n_cells];

    mov.u32 %r1, %tid.x;           // lane

    ld.global.s32 %r2, [%rd2];     // n_visible
    ld.global.s32 %r3, [%rd2+4];   // rank (0-based cell rank of the query)

    // n_top = min(top_pools, n_visible)
    mov.u32 %r7, %r4;
    setp.gt.u32 %p0, %r7, %r2;
    @%p0 mov.u32 %r7, %r2;

    // ---- scores -> smem + taken[] = 0 (strided over lanes) ----------
    mov.u32 %r8, %r1;
LD_LOOP:
    setp.ge.u32 %p1, %r8, %r2;
    @%p1 bra LD_DONE;
    cvt.u64.u32 %rd6, %r8;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd6, %rd1;
    ld.global.nc.f32 %f1, [%rd6];
    shl.b32 %r10, %r8, 2;
    mov.u32 %r11, smem;
    add.u32 %r11, %r11, %r10;
    st.shared.f32 [%r11], %f1;
    mov.u32 %r12, smem;
    add.u32 %r12, %r12, %r8;
    add.u32 %r12, %r12, 32768;
    st.shared.u8 [%r12], 0;
    add.u32 %r8, %r8, 32;
    bra LD_LOOP;
LD_DONE:
    bar.sync 0;

    // ---- selection: n_top warp argmax rounds ------------------------
    // Each lane scans its strided elements (ascending j -- strict >
    // keeps the LOWEST index within a lane); the butterfly then reduces
    // (score bits desc, ties -> lower index) across the warp. Score
    // bits compare as UNSIGNED (the positive-part sums are >= +0.0, so
    // the bit patterns are monotonic).
    mov.u32 %r9, 0;
SEL_LOOP:
    setp.ge.u32 %p2, %r9, %r7;
    @%p2 bra SEL_DONE;
    mov.u32 %r18, 0;          // lane best: score bits
    mov.u32 %r19, 65535;      // lane best: idx (sentinel, never wins)
    mov.u32 %r8, %r1;
SCAN_LOOP:
    setp.ge.u32 %p1, %r8, %r2;
    @%p1 bra SCAN_DONE;
    mov.u32 %r11, smem;
    add.u32 %r11, %r11, %r8;
    add.u32 %r11, %r11, 32768;
    ld.shared.u8 %r13, [%r11];
    setp.ne.u32 %p3, %r13, 0;
    @%p3 bra SCAN_NEXT;
    shl.b32 %r10, %r8, 2;
    mov.u32 %r11, smem;
    add.u32 %r11, %r11, %r10;
    ld.shared.f32 %f1, [%r11];
    mov.b32 %r13, %f1;
    setp.gt.u32 %p7, %r13, %r18;
    @%p7 mov.u32 %r18, %r13;
    @%p7 mov.u32 %r19, %r8;
    setp.eq.u32 %p8, %r13, %r18;
    setp.lt.and.u32 %p9, %r8, %r19, %p8;
    @%p9 mov.u32 %r19, %r8;
SCAN_NEXT:
    add.u32 %r8, %r8, 32;
    bra SCAN_LOOP;
SCAN_DONE:
    // butterfly over (score bits, idx), 5 rounds: prefer the higher
    // score; on equal bits prefer the LOWER index
RED16:
    shfl.sync.bfly.b32 %r20, %r18, 16, 0x1F, 0xFFFFFFFF;
    shfl.sync.bfly.b32 %r21, %r19, 16, 0x1F, 0xFFFFFFFF;
    setp.gt.u32 %p7, %r20, %r18;
    @%p7 mov.u32 %r18, %r20;
    @%p7 mov.u32 %r19, %r21;
    setp.eq.u32 %p8, %r20, %r18;
    setp.lt.and.u32 %p9, %r21, %r19, %p8;
    @%p9 mov.u32 %r19, %r21;
RED8:
    shfl.sync.bfly.b32 %r20, %r18, 8, 0x1F, 0xFFFFFFFF;
    shfl.sync.bfly.b32 %r21, %r19, 8, 0x1F, 0xFFFFFFFF;
    setp.gt.u32 %p7, %r20, %r18;
    @%p7 mov.u32 %r18, %r20;
    @%p7 mov.u32 %r19, %r21;
    setp.eq.u32 %p8, %r20, %r18;
    setp.lt.and.u32 %p9, %r21, %r19, %p8;
    @%p9 mov.u32 %r19, %r21;
RED4:
    shfl.sync.bfly.b32 %r20, %r18, 4, 0x1F, 0xFFFFFFFF;
    shfl.sync.bfly.b32 %r21, %r19, 4, 0x1F, 0xFFFFFFFF;
    setp.gt.u32 %p7, %r20, %r18;
    @%p7 mov.u32 %r18, %r20;
    @%p7 mov.u32 %r19, %r21;
    setp.eq.u32 %p8, %r20, %r18;
    setp.lt.and.u32 %p9, %r21, %r19, %p8;
    @%p9 mov.u32 %r19, %r21;
RED2:
    shfl.sync.bfly.b32 %r20, %r18, 2, 0x1F, 0xFFFFFFFF;
    shfl.sync.bfly.b32 %r21, %r19, 2, 0x1F, 0xFFFFFFFF;
    setp.gt.u32 %p7, %r20, %r18;
    @%p7 mov.u32 %r18, %r20;
    @%p7 mov.u32 %r19, %r21;
    setp.eq.u32 %p8, %r20, %r18;
    setp.lt.and.u32 %p9, %r21, %r19, %p8;
    @%p9 mov.u32 %r19, %r21;
RED1:
    shfl.sync.bfly.b32 %r20, %r18, 1, 0x1F, 0xFFFFFFFF;
    shfl.sync.bfly.b32 %r21, %r19, 1, 0x1F, 0xFFFFFFFF;
    setp.gt.u32 %p7, %r20, %r18;
    @%p7 mov.u32 %r18, %r20;
    @%p7 mov.u32 %r19, %r21;
    setp.eq.u32 %p8, %r20, %r18;
    setp.lt.and.u32 %p9, %r21, %r19, %p8;
    @%p9 mov.u32 %r19, %r21;
    // %r19 = j_best (uniform)
    mov.u32 %r14, %r19;
    // taken[j_best] = 1 by the OWNING lane (j_best % 32 scans it next
    // round in program order -- no cross-lane smem hazard in the loop)
    and.b32 %r15, %r14, 31;
    setp.eq.u32 %p4, %r1, %r15;
    @%p4 mov.u32 %r17, smem;
    @%p4 add.u32 %r17, %r17, %r14;
    @%p4 add.u32 %r17, %r17, 32768;
    @%p4 st.shared.u8 [%r17], 1;
    // sel[s] = j_best (lane 0; read cross-lane only after the loop)
    setp.eq.u32 %p5, %r1, 0;
    @%p5 shl.b32 %r16, %r9, 2;
    @%p5 mov.u32 %r17, smem;
    @%p5 add.u32 %r17, %r17, %r16;
    @%p5 add.u32 %r17, %r17, 40960;
    @%p5 st.shared.u32 [%r17], %r14;
    add.u32 %r9, %r9, 1;
    bra SEL_LOOP;
SEL_DONE:
    bar.sync 0;

    // ---- pool cells in ASCENDING pool order -------------------------
    mov.u32 %r9, %r1;
CELL_LOOP:
    setp.ge.u32 %p2, %r9, %r7;
    @%p2 bra CELL_DONE;
    shl.b32 %r10, %r9, 2;
    mov.u32 %r11, smem;
    add.u32 %r11, %r11, %r10;
    add.u32 %r11, %r11, 40960;
    ld.shared.u32 %r13, [%r11];        // j
    mov.u32 %r12, 0;
    mov.u32 %r8, 0;
CNT_LOOP:
    setp.ge.u32 %p1, %r8, %r7;
    @%p1 bra CNT_DONE;
    shl.b32 %r10, %r8, 2;
    mov.u32 %r11, smem;
    add.u32 %r11, %r11, %r10;
    add.u32 %r11, %r11, 40960;
    ld.shared.u32 %r14, [%r11];        // jt
    setp.lt.u32 %p6, %r14, %r13;
    @%p6 add.u32 %r12, %r12, 1;
    add.u32 %r8, %r8, 1;
    bra CNT_LOOP;
CNT_DONE:
    mul.lo.u32 %r15, %r12, %r5;        // base = count_lower * kpool
    mul.lo.u32 %r16, %r13, %r5;        // cellv = j * kpool
    mov.u32 %r8, 0;
K_LOOP:
    setp.ge.u32 %p1, %r8, %r5;
    @%p1 bra K_DONE;
    add.u32 %r17, %r15, %r8;
    cvt.u64.u32 %rd6, %r17;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd6, %rd0;
    add.u32 %r17, %r16, %r8;
    st.global.u32 [%rd6], %r17;
    add.u32 %r8, %r8, 1;
    bra K_LOOP;
K_DONE:
    add.u32 %r9, %r9, 32;
    bra CELL_LOOP;
CELL_DONE:

    // ---- tail cells (the incomplete group; ascending) ----------------
    add.u32 %r15, %r3, 1;
    rem.u32 %r15, %r15, %r5;           // n_tail = (rank+1) % kpool
    mul.lo.u32 %r16, %r7, %r5;         // tail_base = n_top * kpool
    setp.lt.u32 %p7, %r1, %r15;
    @%p7 add.u32 %r17, %r16, %r1;
    @%p7 cvt.u64.u32 %rd6, %r17;
    @%p7 shl.b64 %rd6, %rd6, 2;
    @%p7 add.u64 %rd6, %rd6, %rd0;
    @%p7 sub.u32 %r17, %r3, %r15;
    @%p7 add.u32 %r17, %r17, 1;
    @%p7 add.u32 %r17, %r17, %r1;
    @%p7 st.global.u32 [%rd6], %r17;

    // ---- -1-sentinel padding to the fixed capacity -------------------
    add.u32 %r16, %r16, %r15;          // total
    add.u32 %r8, %r16, %r1;
PAD_LOOP:
    setp.ge.u32 %p1, %r8, %r6;
    @%p1 bra PAD_DONE;
    cvt.u64.u32 %rd6, %r8;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd6, %rd0;
    st.global.u32 [%rd6], 0xFFFFFFFF;
    add.u32 %r8, %r8, 32;
    bra PAD_LOOP;
PAD_DONE:
    ret;
}
"#;

/// Host wrapper: loads [`PTX`] on sm_120+ and launches [`ENTRY`].
pub struct QsaTopkPtx {
    cu_module: CUmodule,
    cu_fn: CUfunction,
}

unsafe impl Send for QsaTopkPtx {}
unsafe impl Sync for QsaTopkPtx {}

impl Drop for QsaTopkPtx {
    fn drop(&mut self) {
        if !self.cu_module.is_null() {
            let _ = unsafe { cuda_core::sys::cuModuleUnload(self.cu_module) };
        }
    }
}

impl QsaTopkPtx {
    /// Best-effort load; `None` when the PTX cannot be loaded (non-sm_120
    /// GPU, driver error).
    pub fn try_load(stream: &Arc<Stream>) -> Option<Self> {
        let _ = stream.context().bind_to_thread().ok()?;
        let caps =
            crate::gpu_capabilities::GpuCapabilities::query(stream.context().device().cu_device());
        if (caps.cc() as i32) < MIN_CC {
            eprintln!("qsa-topk-ptx: cc {} < sm_120, skipping", caps.cc());
            return None;
        }
        let ptx_cstr = CString::new(PTX).ok()?;
        let mut module = std::mem::MaybeUninit::uninit();
        let rc = unsafe {
            cuda_core::sys::cuModuleLoadData(module.as_mut_ptr(), ptx_cstr.as_ptr() as *const _)
        };
        if rc != 0 {
            eprintln!("qsa-topk-ptx: cuModuleLoadData failed (rc={rc})");
            return None;
        }
        let module = unsafe { module.assume_init() };
        let entry = CString::new(ENTRY).ok()?;
        let mut func = std::mem::MaybeUninit::uninit();
        let rc2 = unsafe {
            cuda_core::sys::cuModuleGetFunction(func.as_mut_ptr(), module, entry.as_ptr())
        };
        if rc2 != 0 {
            eprintln!("qsa-topk-ptx: cuModuleGetFunction('{ENTRY}') failed (rc={rc2})");
            let _ = unsafe { cuda_core::sys::cuModuleUnload(module) };
            return None;
        }
        eprintln!("qsa-topk-ptx: loaded {ENTRY} (cc={})", caps.cc());
        Some(Self {
            cu_module: module,
            cu_fn: unsafe { func.assume_init() },
        })
    }

    pub fn is_loaded(&self) -> bool {
        !self.cu_module.is_null()
    }

    /// Launch the selection. `cells` [n_cells] i32 (persistent buffer,
    /// fully overwritten incl. the -1 padding), `scores` [>= n_visible]
    /// f32, `meta` [2] i32 device cell holding [n_visible, rank]. All
    /// async, no allocs -- CUDA-graph capture-legal.
    pub fn topk(
        &self,
        stream: &Arc<Stream>,
        cells: &Arc<Tensor<i32>>,
        scores: &Arc<Tensor<f32>>,
        meta: &Arc<Tensor<i32>>,
        n_visible: usize,
        top_pools: usize,
        kpool: usize,
        n_cells: usize,
    ) -> Result<()> {
        if n_visible == 0 || n_visible > MAX_POOLS {
            return Err(KernelError::InvalidConfig(format!(
                "qsa_topk: n_visible must be in 1..={MAX_POOLS}; got {n_visible}"
            )));
        }
        if top_pools == 0 || top_pools > MAX_TOP_POOLS {
            return Err(KernelError::InvalidConfig(format!(
                "qsa_topk: top_pools must be in 1..={MAX_TOP_POOLS}; got {top_pools}"
            )));
        }
        if kpool == 0 || kpool > 32 {
            return Err(KernelError::InvalidConfig(format!(
                "qsa_topk: kpool must be in 1..=32; got {kpool}"
            )));
        }
        if scores.size() < n_visible || cells.size() < n_cells || meta.size() < 2 {
            return Err(KernelError::InvalidConfig(format!(
                "qsa_topk: scores {} < n_visible {n_visible}, cells {} < n_cells {n_cells}, meta {}",
                scores.size(),
                cells.size(),
                meta.size()
            )));
        }
        let c_ptr: u64 = cells.device_pointer().cu_deviceptr();
        let s_ptr: u64 = scores.device_pointer().cu_deviceptr();
        let m_ptr: u64 = meta.device_pointer().cu_deviceptr();
        let top_u32: u32 = top_pools as u32;
        let kp_u32: u32 = kpool as u32;
        let nc_u32: u32 = n_cells as u32;
        let mut params: [*mut c_void; 6] = [
            &c_ptr as *const _ as *mut c_void,
            &s_ptr as *const _ as *mut c_void,
            &m_ptr as *const _ as *mut c_void,
            &top_u32 as *const _ as *mut c_void,
            &kp_u32 as *const _ as *mut c_void,
            &nc_u32 as *const _ as *mut c_void,
        ];
        unsafe {
            launch_kernel(
                self.cu_fn,
                (1, 1, 1),
                (32, 1, 1),
                0,
                stream.cu_stream(),
                &mut params,
            )
        }
        .map_err(|e| KernelError::InvalidConfig(format!("qsa_topk: {e}")))?;
        Ok(())
    }
}

#[cfg(all(test, feature = "cutile"))]
mod tests {
    use super::*;
    use cutile::api;
    use cutile::prelude::{DeviceOp, ToHostVec};

    fn dev_stream() -> (Arc<cuda_core::Device>, Arc<Stream>) {
        let device = Arc::new(cuda_core::Device::new(0).expect("cuda device"));
        let stream = device
            .primary_context()
            .expect("ctx")
            .new_stream()
            .expect("stream");
        (device, stream)
    }

    fn up_f32(stream: &Arc<Stream>, v: &[f32]) -> Arc<Tensor<f32>> {
        api::copy_host_vec_to_device(&Arc::new(v.to_vec()))
            .sync_on(stream)
            .map_err(|e| e.to_string())
            .unwrap()
            .into()
    }

    fn up_i32(stream: &Arc<Stream>, v: &[i32]) -> Arc<Tensor<i32>> {
        api::copy_host_vec_to_device(&Arc::new(v.to_vec()))
            .sync_on(stream)
            .map_err(|e| e.to_string())
            .unwrap()
            .into()
    }

    fn rand_scores(n: usize, seed: u64, dup: bool) -> Vec<f32> {
        // dup: heavy ties (the tie -> lower index semantics)
        (0..n)
            .map(|i| {
                if dup {
                    ((i as u64 ^ seed) % 4) as i32 as f32
                } else {
                    let x = (i as u64)
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(seed);
                    ((x >> 33) % 1000) as i32 as f32 / 97.0
                }
            })
            .collect()
    }

    /// The EXACT host oracle (engine/src/qwen4.rs qsa_select_cells):
    /// top-k pools (descending score, ties -> lower index), their kpool
    /// cells, the incomplete tail, ascending, -1-padded to the fixed
    /// capacity.
    fn host_select(
        scores: &[f32],
        n_visible: usize,
        kpool: usize,
        top_pools: usize,
        rank: usize,
        n_cells_fixed: usize,
    ) -> Vec<i32> {
        let n_top = top_pools.min(n_visible);
        let mut order: Vec<usize> = (0..n_visible).collect();
        order.sort_by(|a, b| {
            scores[*b]
                .partial_cmp(&scores[*a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(b))
        });
        order.truncate(n_top);
        let mut cells: Vec<usize> = Vec::with_capacity(n_top * kpool + kpool);
        for j in order {
            for k in 0..kpool {
                cells.push(j * kpool + k);
            }
        }
        let n_tail = (rank + 1) % kpool;
        let mut tail: Vec<usize> = (0..n_tail).map(|k| rank - k).collect();
        tail.sort_unstable();
        cells.extend(tail);
        cells.sort_unstable();
        cells.dedup();
        let mut padded: Vec<i32> = cells.into_iter().map(|c| c as i32).collect();
        padded.resize(n_cells_fixed, -1);
        padded
    }

    /// The device selection must be EXACTLY the host oracle (same
    /// cells, same order, same padding) across shapes incl. heavy ties,
    /// n_visible < top_pools, and every tail length.
    #[test]
    fn qsa_topk_matches_oracle() {
        let (_d, stream) = dev_stream();
        let t = QsaTopkPtx::try_load(&stream);
        if t.is_none() {
            eprintln!("qsa-topk: PTX unavailable on this host, skipping");
            return;
        }
        let t = t.unwrap();
        // production constraint: rank+1 = n_visible*kpool + n_tail
        // (the complete pools + the incomplete tail)
        for (n_visible, top_pools, kpool, rank, dup) in [
            (1usize, 128usize, 4usize, 3usize, false),
            (4, 128, 4, 17, false),
            (37, 128, 4, 149, false),
            (128, 128, 4, 511, false),
            (300, 128, 4, 1201, true),
            (128, 128, 4, 513, true),
            (200, 64, 4, 801, false),
            (90, 8, 2, 179, true),
            (500, 100, 5, 2499, true),
            (17, 32, 8, 135, false),
        ] {
            let scores = rand_scores(n_visible, rank as u64 + 7, dup);
            let n_cells_fixed = top_pools * kpool + kpool - 1;
            let expect = host_select(&scores, n_visible, kpool, top_pools, rank, n_cells_fixed);
            let cells = up_i32(&stream, &vec![-2i32; n_cells_fixed]);
            let meta = up_i32(&stream, &[n_visible as i32, rank as i32, 0, 0]);
            t.topk(
                &stream,
                &cells,
                &up_f32(&stream, &scores),
                &meta,
                n_visible,
                top_pools,
                kpool,
                n_cells_fixed,
            )
            .unwrap();
            let got = cells
                .to_host_vec()
                .sync_on(&stream)
                .map_err(|e| e.to_string())
                .unwrap();
            assert_eq!(
                got, expect,
                "cells mismatch at n_visible={n_visible} top_pools={top_pools} kpool={kpool} rank={rank}"
            );
        }
    }
}
