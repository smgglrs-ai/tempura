//! Hand-written sm_120 PTX MoE router (mla-fast4): the deepseek routing
//! semantics computed ON DEVICE from the router GEMM's output -- kills the
//! per-layer router D2H sync of the m=1 decode loop.
//!
//! Why hand-written PTX and not a cutile kernel: the cutile JIT's type
//! inference cannot compile the routing shape (dynamic-index loads over
//! `&mut` tensors / small-tile exps panic in `generics.rs`' pointer
//! instantiation -- bisected over four kernel restructures, 2026-12-02).
//! The oxide-PTX path (cuModuleLoadData + launch_kernel) is the
//! codebase's proven substrate for exactly this class of small hot-path
//! kernel.
//!
//! # Semantics (the EXACT host loop of forward_mla_moe)
//!
//! Grid (n_used), block (32) -- ONE WARP per program; every program
//! redundantly computes the full top-n_used selection and stores ONLY
//! its own slot's (expert, weight):
//!
//! - scores: sigmoid `1/(1+exp(-l))` per expert (host formula; `exp` is
//!   `ex2.approx` x log2e -- ulp-class vs the host libm), or softmax
//!   (warp max reduce, per-expert `exp(l-m)` into shared, SEQUENTIAL
//!   ascending sum by lane 0 = the host `exps.iter().sum()` order,
//!   per-expert `/ssum`)
//! - selection: iterative argmax over the biased key `score + bias[i]`
//!   with strict `>` over ascending index -- the host stable descending
//!   sort's first n_used. Cross-lane ties resolve to the SMALLEST global
//!   index (warp max, then min index among the tied lanes' candidates)
//! - knock-out: a shared-memory taken[] flag per expert
//! - weights: the UNBIASED scores in selection order; wsum accumulated
//!   sequentially (the host `weights.iter().sum()` order);
//!   weights_norm: `w /= wsum` when wsum > 0; then `w *= routed_scale`
//!
//! Shared memory: scores[E] f32 + taken[E] u32 (n_experts <= 2048).
//! All launches async (no sync, no alloc) -- decode-loop safe.

use crate::{KernelError, Result};
use cuda_core::{launch_kernel, Stream};
use cuda_core::sys::{CUfunction, CUmodule};
use cutile::tensor::Tensor;
use std::ffi::{c_void, CString};
use std::sync::Arc;

/// Minimum compute capability (sm_120 = Blackwell consumer).
pub const MIN_CC: i32 = 1200;

pub const ENTRY: &str = "moe_route_sm120";

/// Rust-level oxide PTX for `moe_route_sm120` (tools/oxide-moe-route, the
/// 2026-12-04 rustpure port): op-for-op the PTX's sequence (same entry name,
/// same 9-param raw-pointer ABI), so the host launch code is UNCHANGED --
/// only the module bytes differ. NOT Lean-verified (raw-pointer params; the
/// `&mut [T]` form would need a disjoint_writes proof and the smem
/// knock-out loop is the moe-twin boundary class). Empty when the crate
/// was not built -- then the hand-written PTX above is used.
/// TEMPURA_NO_OXIDE_MOE_ROUTE=1 bisects back to the hand-written kernel.
const OXIDE_PTX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oxide_moe_route.ptx"));

pub const PTX: &str = r#"
.version 8.7
.target sm_120
.address_size 64

// moe_route_sm120: one warp (block 32) per selection slot; every program
// redundantly computes the full top-n_used selection (smem scores/taken)
// and stores its own slot's (expert, weight).
.visible .entry moe_route_sm120(
    .param .u64 param_sel_expert,
    .param .u64 param_sel_weight,
    .param .u64 param_logits,
    .param .u64 param_bias,
    .param .u32 param_n_experts,
    .param .u32 param_n_used,
    .param .u32 param_sigmoid,
    .param .u32 param_weights_norm,
    .param .f32 param_scale
)
{
    .reg .u32  %r<48>;
    .reg .u64  %rd<12>;
    .reg .f32  %f<32>;
    .reg .pred %p<16>;

    // scores[E] f32 at [0, 8192) + taken[E] u32 at [8192, 16384), E <= 2048.
    .shared .align 4 .b8 smem[16384];

    ld.param.u64 %rd0, [param_sel_expert];
    ld.param.u64 %rd1, [param_sel_weight];
    ld.param.u64 %rd2, [param_logits];
    ld.param.u64 %rd3, [param_bias];
    ld.param.u32 %r0,  [param_n_experts];
    ld.param.u32 %r1,  [param_n_used];
    ld.param.u32 %r2,  [param_sigmoid];
    ld.param.u32 %r3,  [param_weights_norm];
    ld.param.f32 %f20, [param_scale];

    mov.u32 %r4, %tid.x;           // lane (block is exactly one warp)
    mov.u32 %r5, %ctaid.x;         // this program's selection slot
    mov.f32 %f21, 0f3FB8AA3B;      // log2(e) = 1.4426950408889634

    // ---- taken[] = 0 (strided over lanes) ------------------------------
    mov.u32 %r6, %r4;
TAKEN_INIT:
    setp.ge.u32 %p0, %r6, %r0;
    @%p0 bra SCORES;
    shl.b32 %r7, %r6, 2;
    add.u32 %r7, %r7, 8192;
    mov.u32 %r8, smem;
    add.u32 %r8, %r8, %r7;
    st.shared.u32 [%r8], 0;
    add.u32 %r6, %r6, 32;
    bra TAKEN_INIT;

SCORES:
    setp.ne.u32 %p1, %r2, 0;
    @%p1 bra SIGMOID_PATH;

    // ---- softmax: warp max over the strided logits ---------------------
    mov.f32 %f1, 0fFF7FFFFF;       // -FLT_MAX
    mov.u32 %r6, %r4;
SMAX_LOOP:
    setp.ge.u32 %p0, %r6, %r0;
    @%p0 bra SMAX_DONE;
    cvt.u64.u32 %rd4, %r6;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd4, %rd2;
    ld.global.nc.f32 %f2, [%rd4];
    max.f32 %f1, %f1, %f2;
    add.u32 %r6, %r6, 32;
    bra SMAX_LOOP;
SMAX_DONE:
    mov.b32 %r24, %f1;
    shfl.sync.bfly.b32 %r25, %r24, 16, 0x1F, 0xFFFFFFFF;
    mov.b32 %f13, %r25;
    max.f32 %f1, %f1, %f13;
    mov.b32 %r24, %f1;
    shfl.sync.bfly.b32 %r25, %r24, 8, 0x1F, 0xFFFFFFFF;
    mov.b32 %f13, %r25;
    max.f32 %f1, %f1, %f13;
    mov.b32 %r24, %f1;
    shfl.sync.bfly.b32 %r25, %r24, 4, 0x1F, 0xFFFFFFFF;
    mov.b32 %f13, %r25;
    max.f32 %f1, %f1, %f13;
    mov.b32 %r24, %f1;
    shfl.sync.bfly.b32 %r25, %r24, 2, 0x1F, 0xFFFFFFFF;
    mov.b32 %f13, %r25;
    max.f32 %f1, %f1, %f13;
    mov.b32 %r24, %f1;
    shfl.sync.bfly.b32 %r25, %r24, 1, 0x1F, 0xFFFFFFFF;
    mov.b32 %f13, %r25;
    max.f32 %f1, %f1, %f13;        // %f1 = smax (uniform)

    // exp(l - smax) -> smem scores (strided)
    mov.u32 %r6, %r4;
EXP_STORE:
    setp.ge.u32 %p0, %r6, %r0;
    @%p0 bra EXP_DONE;
    cvt.u64.u32 %rd4, %r6;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd4, %rd2;
    ld.global.nc.f32 %f2, [%rd4];
    sub.f32 %f2, %f2, %f1;
    mul.f32 %f2, %f2, %f21;
    ex2.approx.f32 %f2, %f2;
    shl.b32 %r7, %r6, 2;
    mov.u32 %r8, smem;
    add.u32 %r8, %r8, %r7;
    st.shared.f32 [%r8], %f2;
    add.u32 %r6, %r6, 32;
    bra EXP_STORE;
EXP_DONE:
    bar.sync 0;
    // lane 0: sequential ascending sum (the host exps.iter().sum() order)
    mov.b32 %r12, 0;
    setp.ne.u32 %p2, %r4, 0;
    @%p2 bra SUM_SKIP;
    mov.f32 %f3, 0f00000000;
    mov.u32 %r11, 0;
SUM_LOOP:
    setp.ge.u32 %p0, %r11, %r0;
    @%p0 bra SUM_DONE;
    shl.b32 %r7, %r11, 2;
    mov.u32 %r8, smem;
    add.u32 %r8, %r8, %r7;
    ld.shared.f32 %f2, [%r8];
    add.f32 %f3, %f3, %f2;
    add.u32 %r11, %r11, 1;
    bra SUM_LOOP;
SUM_DONE:
    mov.b32 %r12, %f3;
SUM_SKIP:
    shfl.sync.idx.b32 %r13, %r12, 0, 0x1F, 0xFFFFFFFF;
    mov.b32 %f3, %r13;             // ssum (uniform)
    // scores /= ssum (per element -- the host e/sum op)
    mov.u32 %r6, %r4;
SM_SCALE:
    setp.ge.u32 %p0, %r6, %r0;
    @%p0 bra POST_SCORES;
    shl.b32 %r7, %r6, 2;
    mov.u32 %r8, smem;
    add.u32 %r8, %r8, %r7;
    ld.shared.f32 %f2, [%r8];
    div.rn.f32 %f2, %f2, %f3;
    st.shared.f32 [%r8], %f2;
    add.u32 %r6, %r6, 32;
    bra SM_SCALE;

SIGMOID_PATH:
    // 1/(1+exp(-l)) per expert (the host formula; exp = ex2.approx)
    mov.u32 %r6, %r4;
SIG_LOOP:
    setp.ge.u32 %p0, %r6, %r0;
    @%p0 bra POST_SCORES;
    cvt.u64.u32 %rd4, %r6;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd4, %rd2;
    ld.global.nc.f32 %f2, [%rd4];
    mul.f32 %f2, %f2, %f21;
    mov.f32 %f4, 0fBF800000;       // -1.0
    mul.f32 %f2, %f2, %f4;         // -l * log2(e)
    ex2.approx.f32 %f2, %f2;
    mov.f32 %f4, 0f3F800000;       // 1.0
    add.f32 %f2, %f4, %f2;
    div.rn.f32 %f2, %f4, %f2;      // 1/(1+e)
    shl.b32 %r7, %r6, 2;
    mov.u32 %r8, smem;
    add.u32 %r8, %r8, %r7;
    st.shared.f32 [%r8], %f2;
    add.u32 %r6, %r6, 32;
    bra SIG_LOOP;

POST_SCORES:
    bar.sync 0;
    // ---- selection rounds ------------------------------------------------
    mov.f32 %f5, 0f00000000;       // wsum (selection order)
    mov.u32 %r14, 0;               // my_e
    mov.f32 %f6, 0f00000000;       // my_w
    mov.u32 %r15, 0;               // s
SEL_LOOP:
    setp.ge.u32 %p0, %r15, %r1;
    @%p0 bra FINISH;
    // per-lane best (untaken, biased key), ascending index / strict >
    mov.f32 %f7, 0fFF7FFFFF;       // best_key
    mov.u32 %r16, 0xFFFFFFFF;      // best_idx
    mov.u32 %r6, %r4;
SCAN_LOOP:
    setp.ge.u32 %p0, %r6, %r0;
    @%p0 bra SCAN_DONE;
    shl.b32 %r7, %r6, 2;
    mov.u32 %r8, smem;
    add.u32 %r17, %r8, %r7;        // &scores[i]
    add.u32 %r18, %r8, %r7;
    add.u32 %r18, %r18, 8192;      // &taken[i]
    ld.shared.u32 %r19, [%r18];
    setp.ne.u32 %p2, %r19, 0;
    @%p2 bra SCAN_NEXT;
    ld.shared.f32 %f8, [%r17];
    cvt.u64.u32 %rd4, %r6;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd4, %rd3;
    ld.global.nc.f32 %f9, [%rd4];  // bias[i]
    add.f32 %f10, %f8, %f9;        // key
    setp.gt.f32 %p3, %f10, %f7;
    @!%p3 bra SCAN_NEXT;
    mov.f32 %f7, %f10;
    mov.u32 %r16, %r6;
SCAN_NEXT:
    add.u32 %r6, %r6, 32;
    bra SCAN_LOOP;
SCAN_DONE:
    // warp max of the lane best keys (keep the lane's own %f7)
    mov.b32 %r24, %f7;
    shfl.sync.bfly.b32 %r25, %r24, 16, 0x1F, 0xFFFFFFFF;
    mov.b32 %f13, %r25;
    max.f32 %f11, %f7, %f13;
    mov.b32 %r24, %f11;
    shfl.sync.bfly.b32 %r25, %r24, 8, 0x1F, 0xFFFFFFFF;
    mov.b32 %f13, %r25;
    max.f32 %f11, %f11, %f13;
    mov.b32 %r24, %f11;
    shfl.sync.bfly.b32 %r25, %r24, 4, 0x1F, 0xFFFFFFFF;
    mov.b32 %f13, %r25;
    max.f32 %f11, %f11, %f13;
    mov.b32 %r24, %f11;
    shfl.sync.bfly.b32 %r25, %r24, 2, 0x1F, 0xFFFFFFFF;
    mov.b32 %f13, %r25;
    max.f32 %f11, %f11, %f13;
    mov.b32 %r24, %f11;
    shfl.sync.bfly.b32 %r25, %r24, 1, 0x1F, 0xFFFFFFFF;
    mov.b32 %f13, %r25;
    max.f32 %f11, %f11, %f13;      // %f11 = warp max key (uniform)
    // smallest global index among the tied maxima (the stable-sort rule)
    setp.ne.u32 %p5, %r16, 0xFFFFFFFF;
    setp.eq.f32 %p6, %f7, %f11;
    and.pred %p7, %p5, %p6;
    mov.u32 %r21, 0x7FFFFFFF;
    @%p7 mov.u32 %r21, %r16;
    mov.u32 %r22, %r21;
    shfl.sync.bfly.b32 %r26, %r22, 16, 0x1F, 0xFFFFFFFF;
    min.u32 %r22, %r22, %r26;
    shfl.sync.bfly.b32 %r26, %r22, 8, 0x1F, 0xFFFFFFFF;
    min.u32 %r22, %r22, %r26;
    shfl.sync.bfly.b32 %r26, %r22, 4, 0x1F, 0xFFFFFFFF;
    min.u32 %r22, %r22, %r26;
    shfl.sync.bfly.b32 %r26, %r22, 2, 0x1F, 0xFFFFFFFF;
    min.u32 %r22, %r22, %r26;
    shfl.sync.bfly.b32 %r26, %r22, 1, 0x1F, 0xFFFFFFFF;
    min.u32 %r22, %r22, %r26;      // %r22 = winner index (uniform)
    setp.eq.u32 %p8, %r22, 0x7FFFFFFF;
    @%p8 bra SEL_NEXT;
    // score of the winner (every lane reads smem)
    shl.b32 %r7, %r22, 2;
    mov.u32 %r8, smem;
    add.u32 %r8, %r8, %r7;
    ld.shared.f32 %f12, [%r8];
    add.f32 %f5, %f5, %f12;
    setp.eq.u32 %p9, %r15, %r5;    // s == this program's slot
    @!%p9 bra NO_STORE;
    mov.u32 %r14, %r22;
    mov.f32 %f6, %f12;
NO_STORE:
    // knock out the winner (single writer: lane 0)
    setp.ne.u32 %p10, %r4, 0;
    @%p10 bra SEL_NEXT;
    mov.u32 %r23, smem;
    add.u32 %r23, %r23, %r7;
    add.u32 %r23, %r23, 8192;
    st.shared.u32 [%r23], 1;
SEL_NEXT:
    bar.sync 0;                    // publish the knock-out
    add.u32 %r15, %r15, 1;
    bra SEL_LOOP;

FINISH:
    setp.ne.u32 %p10, %r3, 0;
    @!%p10 bra NORM_SKIP;
    setp.gt.f32 %p11, %f5, 0f00000000;
    @!%p11 bra NORM_SKIP;
    div.rn.f32 %f6, %f6, %f5;
NORM_SKIP:
    setp.ne.f32 %p12, %f20, 0f3F800000;
    @!%p12 bra SCALE_SKIP;
    mul.f32 %f6, %f6, %f20;
SCALE_SKIP:
    setp.ne.u32 %p13, %r4, 0;
    @%p13 bra DONE;
    cvt.u64.u32 %rd5, %r5;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd0, %rd5;
    st.global.u32 [%rd6], %r14;
    add.u64 %rd7, %rd1, %rd5;
    st.global.f32 [%rd7], %f6;
DONE:
    ret;
}
"#;

/// Host wrapper: loads [`PTX`] on sm_120+ and launches [`ENTRY`].
pub struct MoeRoutePtx {
    cu_module: CUmodule,
    cu_fn: CUfunction,
    stream: Arc<Stream>,
}

unsafe impl Send for MoeRoutePtx {}
unsafe impl Sync for MoeRoutePtx {}

impl Drop for MoeRoutePtx {
    fn drop(&mut self) {
        if !self.cu_module.is_null() {
            let _ = unsafe { cuda_core::sys::cuModuleUnload(self.cu_module) };
        }
    }
}

impl MoeRoutePtx {
    const MAX_EXPERTS: usize = 2048;

    /// Best-effort load; `None` when the PTX cannot be loaded (non-sm_120
    /// GPU, driver error). Prints the reason like the oxide hosts.
    /// Prefers the Rust-level oxide module (tools/oxide-moe-route) when its
    /// PTX is embedded; TEMPURA_NO_OXIDE_MOE_ROUTE=1 bisects to the
    /// hand-written PTX.
    pub fn try_load(stream: Arc<Stream>) -> Option<Self> {
        let _ = stream.context().bind_to_thread().ok()?;
        let caps = crate::gpu_capabilities::GpuCapabilities::query(
            stream.context().device().cu_device(),
        );
        if (caps.cc() as i32) < MIN_CC {
            eprintln!("moe-route-ptx: cc {} < sm_120, skipping", caps.cc());
            return None;
        }
        let (ptx_bytes, oxide) = if OXIDE_PTX.is_empty()
            || std::env::var_os("TEMPURA_NO_OXIDE_MOE_ROUTE").is_some()
        {
            (PTX.as_bytes().to_vec(), false)
        } else {
            (OXIDE_PTX.to_vec(), true)
        };
        let ptx_cstr = CString::new(ptx_bytes).ok()?;
        let mut module = std::mem::MaybeUninit::uninit();
        let rc = unsafe {
            cuda_core::sys::cuModuleLoadData(module.as_mut_ptr(), ptx_cstr.as_ptr() as *const _)
        };
        if rc != 0 {
            eprintln!("moe-route-ptx: cuModuleLoadData failed (rc={rc})");
            return None;
        }
        let module = unsafe { module.assume_init() };
        let entry = CString::new(ENTRY).ok()?;
        let mut func = std::mem::MaybeUninit::uninit();
        let rc2 = unsafe {
            cuda_core::sys::cuModuleGetFunction(func.as_mut_ptr(), module, entry.as_ptr())
        };
        if rc2 != 0 {
            eprintln!("moe-route-ptx: cuModuleGetFunction('{ENTRY}') failed (rc={rc2})");
            let _ = unsafe { cuda_core::sys::cuModuleUnload(module) };
            return None;
        }
        eprintln!(
            "moe-route-ptx: loaded {ENTRY} (cc={}){}",
            caps.cc(),
            if oxide { " (Rust oxide port)" } else { "" }
        );
        Some(Self {
            cu_module: module,
            cu_fn: unsafe { func.assume_init() },
            stream,
        })
    }

    pub fn is_loaded(&self) -> bool {
        !self.cu_module.is_null()
    }

    /// Launch the router (see the module doc for the semantics). All
    /// tensors are caller-managed persistent buffers; async, no alloc.
    #[allow(clippy::too_many_arguments)]
    pub fn route(
        &self,
        logits: &Arc<Tensor<f32>>,
        bias: &Arc<Tensor<f32>>,
        sel_expert: &Arc<Tensor<i32>>,
        sel_weight: &Arc<Tensor<f32>>,
        n_experts: usize,
        n_used: usize,
        sigmoid_gating: bool,
        weights_norm: bool,
        routed_scale: f32,
    ) -> Result<()> {
        if n_experts == 0 || n_experts > Self::MAX_EXPERTS {
            return Err(KernelError::InvalidConfig(format!(
                "moe_route: n_experts must be in 1..={}; got {n_experts}",
                Self::MAX_EXPERTS
            )));
        }
        if n_used == 0 || n_used > 16 {
            return Err(KernelError::InvalidConfig(format!(
                "moe_route: n_used must be in 1..=16; got {n_used}"
            )));
        }
        if logits.size() < n_experts || bias.size() < n_experts {
            return Err(KernelError::InvalidConfig(format!(
                "moe_route: logits {} / bias {} < n_experts {n_experts}",
                logits.size(),
                bias.size()
            )));
        }
        if sel_expert.size() < n_used || sel_weight.size() < n_used {
            return Err(KernelError::InvalidConfig(format!(
                "moe_route: sel tensors hold {}/{}, need {n_used}",
                sel_expert.size(),
                sel_weight.size()
            )));
        }
        let se_ptr: u64 = sel_expert.device_pointer().cu_deviceptr();
        let sw_ptr: u64 = sel_weight.device_pointer().cu_deviceptr();
        let lg_ptr: u64 = logits.device_pointer().cu_deviceptr();
        let bi_ptr: u64 = bias.device_pointer().cu_deviceptr();
        let ne_u32: u32 = n_experts as u32;
        let nu_u32: u32 = n_used as u32;
        let sg_u32: u32 = sigmoid_gating as u32;
        let wn_u32: u32 = weights_norm as u32;
        let scale_f: f32 = routed_scale;
        let mut params: [*mut c_void; 9] = [
            &se_ptr as *const _ as *mut c_void,
            &sw_ptr as *const _ as *mut c_void,
            &lg_ptr as *const _ as *mut c_void,
            &bi_ptr as *const _ as *mut c_void,
            &ne_u32 as *const _ as *mut c_void,
            &nu_u32 as *const _ as *mut c_void,
            &sg_u32 as *const _ as *mut c_void,
            &wn_u32 as *const _ as *mut c_void,
            &scale_f as *const _ as *mut c_void,
        ];
        unsafe {
            launch_kernel(
                self.cu_fn,
                (n_used as u32, 1, 1),
                (32, 1, 1),
                0,
                self.stream.cu_stream(),
                &mut params,
            )
        }
        .map_err(|e| KernelError::InvalidConfig(format!("moe_route: {e}")))?;
        Ok(())
    }
}

#[cfg(all(test, feature = "cutile"))]
mod tests {
    use super::*;
    use cutile::api;
    use cutile::prelude::{DeviceOp, ToHostVec};

    /// The EXACT host routing semantics of forward_mla_moe (engine):
    /// sigmoid/softmax scores, V3 selection bias, stable descending sort
    /// + truncate, unbiased weights, weights_norm, routed scale.
    fn host_route(
        logits: &[f32],
        bias: &[f32],
        n_used: usize,
        sigmoid_gating: bool,
        weights_norm: bool,
        scale: f32,
    ) -> (Vec<usize>, Vec<f32>) {
        let scores: Vec<f32> = if sigmoid_gating {
            logits.iter().map(|l| 1.0 / (1.0 + (-l).exp())).collect()
        } else {
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = logits.iter().map(|l| (l - max).exp()).collect();
            let sum: f32 = exps.iter().sum();
            exps.iter().map(|e| e / sum).collect()
        };
        let mut indexed: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
        for (i, s) in indexed.iter_mut().enumerate() {
            s.1 += bias[i];
        }
        indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        indexed.truncate(n_used);
        let mut weights: Vec<f32> = indexed.iter().map(|(i, _)| scores[*i]).collect();
        if weights_norm {
            let sum: f32 = weights.iter().sum();
            if sum > 0.0 {
                for w in &mut weights {
                    *w /= sum;
                }
            }
        }
        if scale != 1.0 {
            for w in &mut weights {
                *w *= scale;
            }
        }
        (indexed.iter().map(|(i, _)| *i).collect(), weights)
    }

    struct Rng(u64);
    impl Rng {
        fn next_u32(&mut self) -> u32 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x as u32
        }
        fn f32_in(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (self.next_u32() as f64 / u32::MAX as f64) as f32 * (hi - lo)
        }
    }

    /// moe_route_sm120 vs the host reference: both gating modes, bias on
    /// (V3 selection bias) and off (zeros), weights_norm + routed scale,
    /// E in {8, 64, 100->SKIP (non-pow2 not required by the PTX; any E
    /// <= 2048)}, n_used in {1, 6}. Expert IDs must match EXACTLY
    /// (random wide-range logits -- score gaps far above the ex2.approx
    /// ulp class); weights gated at 2e-6 abs (ex2.approx vs host libm).
    #[test]
    fn test_moe_route_ptx_matches_host() {
        let device = Arc::new(cuda_core::Device::new(0).expect("device"));
        let stream = device
            .primary_context()
            .expect("ctx")
            .new_stream()
            .expect("stream");
        let route = MoeRoutePtx::try_load(stream.clone()).expect("moe_route_ptx load");
        let mut rng = Rng(0x524F_5554);
        for &e in &[8usize, 33, 64, 100] {
            for &n_used in &[1usize, 6] {
                for &sigmoid in &[true, false] {
                    for &has_bias in &[false, true] {
                        for &wnorm in &[false, true] {
                            let scale = if wnorm { 2.5f32 } else { 1.0 };
                            let logits_h: Vec<f32> =
                                (0..e).map(|_| rng.f32_in(-6.0, 6.0)).collect();
                            let bias_h: Vec<f32> = if has_bias {
                                (0..e).map(|_| rng.f32_in(-0.3, 0.3)).collect()
                            } else {
                                vec![0.0; e]
                            };
                            let logits: Arc<Tensor<f32>> =
                                api::copy_host_vec_to_device(&Arc::new(logits_h.clone()))
                                    .sync_on(&stream)
                                    .expect("logits upload")
                                    .into();
                            let bias: Arc<Tensor<f32>> =
                                api::copy_host_vec_to_device(&Arc::new(bias_h.clone()))
                                    .sync_on(&stream)
                                    .expect("bias upload")
                                    .into();
                            let sel_e: Arc<Tensor<i32>> = api::zeros::<i32>(&[n_used])
                                .sync_on(&stream)
                                .expect("se")
                                .into();
                            let sel_w: Arc<Tensor<f32>> = api::zeros::<f32>(&[n_used])
                                .sync_on(&stream)
                                .expect("sw")
                                .into();
                            route
                                .route(
                                    &logits, &bias, &sel_e, &sel_w, e, n_used, sigmoid, wnorm,
                                    scale,
                                )
                                .expect("route launch");
                            let got_w = sel_w.to_host_vec().sync_on(&stream).expect("sw dl");
                            let got_e: Vec<i32> = {
                                let mut v = vec![0i32; n_used];
                                unsafe {
                                    cuda_core::memcpy_dtoh_async::<i32>(
                                        v.as_mut_ptr(),
                                        sel_e.device_pointer().cu_deviceptr(),
                                        n_used,
                                        &stream,
                                    )
                                }
                                .expect("raw i32 dl");
                                v
                            };
                            let (want_e, want_w) =
                                host_route(&logits_h, &bias_h, n_used, sigmoid, wnorm, scale);
                            assert_eq!(
                                got_e.iter().map(|&v| v as usize).collect::<Vec<_>>(),
                                want_e,
                                "expert ids differ (E={e} k={n_used} sig={sigmoid} bias={has_bias})"
                            );
                            for k in 0..n_used {
                                assert!(
                                    (got_w[k] - want_w[k]).abs() <= 2e-6,
                                    "weight[{k}] {} vs {} (E={e} k={n_used} sig={sigmoid} \
                                     bias={has_bias} wnorm={wnorm})",
                                    got_w[k],
                                    want_w[k]
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
