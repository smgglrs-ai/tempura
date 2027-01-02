//! #50 rung 2 — the nemochonk composed-GPU bridge (stage 1).
//!
//! The MXFP4 experts (94.5% of the model, 45.5 GB) never move: the GGUF
//! mmap pages are registered once with `cuMemHostRegister(DEVICEMAP)` (the
//! round-32/33 composite protocol -- the SAME tmpfs-resident pages serve
//! the CPU oracle arms and the SMs, coherent both directions, zero extra
//! RAM on the 123 GB unified GB10 where the residency already holds 50 GB)
//! and the grouped rows-GEMV (`kernels::cutile_mxfp4::mxfp4_rows_gemm`)
//! reads the native ggml bytes in place through device-VA views.
//!
//! Scope (stage 1, the Q4Exec host-bridge pattern): ONLY the routed-expert
//! GEMVs of the latent shortcut MoE go through the device, ONE grouped
//! launch per projection per layer over the m*top_k slot rows (the
//! mla-fast3 blob shape; the fused `[E, n, k]` GGUF tensor IS the blob).
//! Routing, latent_down/latent_up, the shared expert, routed_norm, every
//! GDP/MQA/trunk projection and all state stay on the rung-1 CPU forward;
//! the host fold order (ascending slot) is preserved bit-exactly. Prefill
//! (m > 1) keeps the CPU expert loop -- the grouped kernel is decode-shaped
//! and the prefill MoE kernel is the stage-2 item.
//!
//! SAFETY: the registration covers the GGUF data pages and the device
//! views borrow them; the `QuantizedWeights` (and its mmap) must outlive
//! the `NemoGpuModel`. The harness holds the loader for the process
//! lifetime; the process-lifetime `OnceLock` handle below makes that
//! explicit. Serving-tier restructuring (per-model handle, TP shards) is
//! the rung-3 item.

use crate::config::{ModelConfig, NemoChonkExtras};
use crate::weights::QuantizedWeights;
use cuda_core::{Device, Stream};
use cutile::api;
use cutile::prelude::{DeviceOp, ToHostVec};
use cutile::tensor::Tensor;
use std::ffi::CString;
use std::sync::{Arc, OnceLock};

use tempura_kernels::cutile_mxfp4::CutileMxfp4Gemm;

/// CU_MEMHOSTREGISTER_DEVICEMAP (the round-33 flag value).
const HOST_REGISTER_FLAGS: u32 = 0x2;

/// The dlopen'd driver surface for the composite registration (the
/// tp-ring `composite.rs` protocol -- the v2 symbols FIRST: the
/// unversioned legacy entry points return rc=201 INVALID_CONTEXT under a
/// retained primary context on this driver stack).
struct CuRegisterApi {
    lib: *mut std::ffi::c_void,
    primary_ctx_retain: unsafe extern "C" fn(*mut u64, i32) -> i32,
    ctx_set_current: unsafe extern "C" fn(u64) -> i32,
    host_register: unsafe extern "C" fn(*mut std::ffi::c_void, usize, u32) -> i32,
    host_unregister: unsafe extern "C" fn(*mut std::ffi::c_void) -> i32,
    host_get_device_ptr: unsafe extern "C" fn(*mut u64, *mut std::ffi::c_void, u32) -> i32,
}

unsafe impl Send for CuRegisterApi {}
unsafe impl Sync for CuRegisterApi {}

impl CuRegisterApi {
    fn load() -> Option<&'static Self> {
        static API: OnceLock<Option<CuRegisterApi>> = OnceLock::new();
        API.get_or_init(|| unsafe {
            let name = CString::new("libcuda.so.1").ok()?;
            let lib = libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL);
            if lib.is_null() {
                eprintln!("[nemo-gpu] dlopen libcuda.so.1 failed");
                return None;
            }
            // resolve the _v2 spelling FIRST (the round-33 context lesson),
            // falling back to the unversioned name
            macro_rules! tfn2 {
                ($t:ty, [$($n:literal),+]) => {{
                    let mut found: Option<$t> = None;
                    $(
                        if found.is_none() {
                            if let Ok(c) = CString::new($n) {
                                let p = libc::dlsym(lib, c.as_ptr());
                                if !p.is_null() {
                                    found = Some(std::mem::transmute(p));
                                }
                            }
                        }
                    )+
                    match found {
                        Some(f) => f,
                        None => return None,
                    }
                }};
            }
            let primary_ctx_retain: unsafe extern "C" fn(*mut u64, i32) -> i32 =
                tfn2!(unsafe extern "C" fn(*mut u64, i32) -> i32,
                      ["cuDevicePrimaryCtxRetain_v2", "cuDevicePrimaryCtxRetain"]);
            let ctx_set_current: unsafe extern "C" fn(u64) -> i32 =
                tfn2!(unsafe extern "C" fn(u64) -> i32,
                      ["cuCtxSetCurrent_v2", "cuCtxSetCurrent"]);
            let host_register: unsafe extern "C" fn(*mut std::ffi::c_void, usize, u32) -> i32 =
                tfn2!(unsafe extern "C" fn(*mut std::ffi::c_void, usize, u32) -> i32,
                      ["cuMemHostRegister_v2", "cuMemHostRegister"]);
            let host_unregister: unsafe extern "C" fn(*mut std::ffi::c_void) -> i32 =
                tfn2!(unsafe extern "C" fn(*mut std::ffi::c_void) -> i32,
                      ["cuMemHostUnregister_v2", "cuMemHostUnregister"]);
            let host_get_device_ptr: unsafe extern "C" fn(*mut u64, *mut std::ffi::c_void, u32) -> i32 =
                tfn2!(unsafe extern "C" fn(*mut u64, *mut std::ffi::c_void, u32) -> i32,
                      ["cuMemHostGetDevicePointer_v2", "cuMemHostGetDevicePointer"]);
            Some(CuRegisterApi {
                lib,
                primary_ctx_retain,
                ctx_set_current,
                host_register,
                host_unregister,
                host_get_device_ptr,
            })
        })
        .as_ref()
    }
}

/// One registered host-page window (page-aligned) and its device VA base.
struct RegisteredRange {
    host_start: usize,
    len: usize,
    dev_base: u64,
}

impl RegisteredRange {
    /// Device pointer for a host pointer inside the range.
    fn dev_ptr(&self, host_ptr: *const u8) -> u64 {
        debug_assert!(host_ptr as usize >= self.host_start);
        debug_assert!((host_ptr as usize) < self.host_start + self.len);
        self.dev_base + (host_ptr as usize - self.host_start) as u64
    }
}

/// The per-MoE-layer fused expert blobs over the REPACKED staging rows:
/// per expert row `[KB*16 data bytes][KB scale bytes]` (the 17-byte ggml
/// blocks de-interleaved at the staging copy -- same row size, aligned
/// data). The tensor views are strided 2D: shape [E*N, cols], row stride
/// KB*17, in the mma operand element types (f4e2m1fnx2 = the packed
/// nibble byte; f8e8m0fnu = the UE8M0 scale byte).
struct NemoMoeBlobs {
    up_data: Arc<Tensor<cuda_core::f4e2m1fnx2>>,
    up_scales: Arc<Tensor<cuda_core::f8e8m0fnu>>,
    up_kb: usize,
    up_n: usize,
    up_flat: Arc<Tensor<u32>>,
    down_data: Arc<Tensor<cuda_core::f4e2m1fnx2>>,
    down_scales: Arc<Tensor<cuda_core::f8e8m0fnu>>,
    down_kb: usize,
    down_n: usize,
    down_flat: Arc<Tensor<u32>>,
}

/// One MoE layer's trunk blobs (#50 rung 4 class 2 — the MoE host on
/// the kpar8_db path, the rung-1 language). `pre` is the concat
/// [gate | latent_down] GEMV source; the post chain is
/// shared_up -> clamp -> shared_down plus latent_up, folded into one
/// 2h device buffer so the final add crosses once.
struct NemoMoeHostLayer {
    pre: Arc<Tensor<u32>>,
    shared_up: Arc<Tensor<u32>>,
    shared_down: Arc<Tensor<u32>>,
    latent_up: Arc<Tensor<u32>>,
}

/// One MQA layer's projection blobs (#50 rung 4 class 3): the concat
/// [q | k | v | indexer_attn_k] (all read the block input), the o_proj
/// (reads the attention output), and the engaged-only indexer_attn_q_b
/// (reads the LN'd input; indexer_proj reads the raw x and stays CPU).
struct NemoMqaLayer {
    qkv: Arc<Tensor<u32>>,
    o: Arc<Tensor<u32>>,
    /// The o blob's K width (the GLOBAL q width on a shard — the
    /// composed gather lands the full attn_out before the GEMV).
    o_k: usize,
    iq: Arc<Tensor<u32>>,
}

/// One dense-FFN layer's blobs (#50 rung 4 class 4): up [f, h] and
/// down [h, f] — the relu² clamp stays between them on device.
struct NemoDenseLayer {
    up: Arc<Tensor<u32>>,
    down: Arc<Tensor<u32>>,
}

/// One GDP layer's device-side state (#50 rung 3 rung 1: the frame's
/// issuecomment-8215350937 rung 1 — the Householder sublayer on the
/// cutile_deltanet chain). Projections ride the Q6K-requant + kpar8_db
/// path (the probe-measured 203 GB/s class vs the DSL tile path's
/// 45 GB/s ceiling — the ONLY class that closes the <=20 ms exit at
/// Q6K's 3.23 GB/step); conv/norms/recurrence ride the DSL kernels.
struct NemoGdpLayer {
    /// The concat Q6K blob [18528, 24, 53 u32]: q|k|v|z|beta|alpha rows.
    blob: Arc<Tensor<u32>>,
    /// The o_proj Q6K blob [3072, 12, 53 u32].
    o_proj: Arc<Tensor<u32>>,
    /// The o_proj blob's K width (the GLOBAL inner on a shard -- the
    /// composed gather assembles the full window read before the GEMV).
    o_k: usize,
    /// transposed conv weights [ks, channels] (the GGUF's [channels, ks]
    /// transposed at init -- the gdp_conv w_t layout).
    conv_w_t: Arc<Tensor<f32>>,
    ssm_norm: Arc<Tensor<f32>>,
    dt_b: Arc<Tensor<f32>>,
    a_log: Arc<Tensor<f32>>,
    /// the recurrence state [24*128*128] (the session's, device-resident
    /// between decode steps of one host-dirty epoch).
    state: Arc<Tensor<f32>>,
    /// the per-part conv-history ping-pong pairs [3*part_cols] each side
    /// (a strided store is inexpressible in the partition grammar, so
    /// the ONE [3, channels] conv_state splits into three part-local
    /// buffers at the epoch boundary).
    hist_q: [[Arc<Tensor<f32>>; 2]; 1],
    hist_k: [[Arc<Tensor<f32>>; 2]; 1],
    hist_v: [[Arc<Tensor<f32>>; 2]; 1],
    /// which ping-pong side holds the current window.
    hist_cur: std::cell::Cell<usize>,
}

/// The stage-1 nemochonk GPU bridge.
///
/// MEMORY ARCHITECTURE (the d33b probe ladder's verdict): the GGUF's
/// file-backed tmpfs pages are REFUSED by `cuMemHostRegister` at every
/// size (rc=1; only anon memory registers), and SMs cannot dereference
/// unregistered host VAs (the raw-VA kernel run core-dumps -- the
/// `cuMemcpyDtoH` "HMM" success was a driver-side CPU fallback, not SM
/// access). So the experts get ONE anon staging copy (~47.9 GB, memcpy
/// from the mmap, ~2-3 s) registered DEVICEMAP -- the round-33 wire
/// buffer pattern: the SAME anon pages serve the CPU (the copy step) and
/// the SMs (coherent reads). The tmpfs residency stays untouched for the
/// CPU/oracle arms; total ~106 GB of the 123 GB unified pool at arms
/// time.
pub struct NemoGpuModel {
    stream: Arc<Stream>,
    ctx: Arc<cuda_core::Context>,
    mxfp4: CutileMxfp4Gemm,
    /// The anon staging copy (owns the registered pages; never freed --
    /// process-lifetime, the OnceLock model).
    staging_base: *mut u8,
    staging_len: usize,
    /// Blobs indexed by MoE-LAYER ORDINAL (order of `ffn_exp_len > 0`).
    blobs: Vec<NemoMoeBlobs>,
    /// The GGUF layer index for each MoE ordinal (for name lookups).
    moe_layers: Vec<usize>,
    /// The mma-path scratch pools (grown on demand, exact views per call).
    mma_x_f32: std::cell::RefCell<Arc<Tensor<f32>>>,
    mma_x_packed: std::cell::RefCell<Arc<Tensor<u8>>>,
    mma_x_scales: std::cell::RefCell<Arc<Tensor<u8>>>,
    mma_act_pad: std::cell::RefCell<Arc<Tensor<f32>>>,
    mma_act_packed: std::cell::RefCell<Arc<Tensor<u8>>>,
    mma_act_scales: std::cell::RefCell<Arc<Tensor<u8>>>,
    mma_routed_pad: std::cell::RefCell<Arc<Tensor<f32>>>,
    mma_routed: std::cell::RefCell<Arc<Tensor<f32>>>,
    mma_group_expert: std::cell::RefCell<Arc<Tensor<i32>>>,
    mma_row_src: std::cell::RefCell<Arc<Tensor<i32>>>,
    r_capacity: std::cell::RefCell<usize>,
    /// Pinned host staging (the stage-2a fix: pageable crossings cost
    /// ~1.6 ms each on this stack -- the per-phase probe's find).
    pinned_x: std::cell::RefCell<Option<cuda_core::PinnedHostBuffer<f32>>>,
    pinned_ids: std::cell::RefCell<Option<cuda_core::PinnedHostBuffer<i32>>>,
    pinned_routed: std::cell::RefCell<Option<cuda_core::PinnedHostBuffer<f32>>>,
    /// #50 rung 3 rung 1 — the GDP arm (TEMPURA_NO_GDP_GPU=1 bisects to
    /// the CPU path; TEMPURA_NEMO_GDP_MAX_M gates m, default 1).
    gdp_layers: Vec<NemoGdpLayer>,
    q6k: Option<tempura_kernels::oxide_q6k_gemv_host::OxideQ6kGemv>,
    gdp: std::cell::RefCell<tempura_kernels::cutile_deltanet::CutileGdp>,
    x_dev: std::cell::RefCell<Option<Arc<Tensor<f32>>>>,
    o_out: std::cell::RefCell<Option<Arc<Tensor<f32>>>>,
    pinned_gdp_x: std::cell::RefCell<Option<cuda_core::PinnedHostBuffer<f32>>>,
    pinned_gdp_out: std::cell::RefCell<Option<cuda_core::PinnedHostBuffer<f32>>>,
    gdp_host_dirty: std::cell::Cell<bool>,
    gdp_dev_dirty: std::cell::Cell<bool>,
    gdp_session: std::cell::Cell<usize>,
    gdp_micros: std::cell::Cell<u64>,
    gdp_steps: std::cell::Cell<u64>,
    /// #50 rung 4 — the trunk-projection arm (the rung-1 Q6K-requant +
    /// kpar8_db language). lm_head first (always one row -- the last
    /// token); the MoE-host / MQA / dense classes follow per-class.
    /// Per-class env bisects; m==1 gates keep prefill on the CPU forward
    /// (lm_head needs none -- it is a single-row GEMV at every m).
    lm_head_blob: Option<Arc<Tensor<u32>>>,
    lm_x: std::cell::RefCell<Option<Arc<Tensor<f32>>>>,
    lm_out: std::cell::RefCell<Option<Arc<Tensor<f32>>>>,
    pinned_lm_x: std::cell::RefCell<Option<cuda_core::PinnedHostBuffer<f32>>>,
    pinned_lm_out: std::cell::RefCell<Option<cuda_core::PinnedHostBuffer<f32>>>,
    lm_micros: std::cell::Cell<u64>,
    lm_steps: std::cell::Cell<u64>,
    /// #50 rung 4 class 2 — the MoE-host arm: the [gate | latent_down]
    /// concat GEMV (pre) + the shared-expert chain / latent_up / final
    /// add in ONE device round-trip (post; the relu² clamp rides the
    /// rung-2 wide-clamp kernel, bit-identical). TEMPURA_NO_MOE_HOST
    /// bisects; m==1 gates keep prefill on the CPU forward.
    moe_host_layers: Vec<NemoMoeHostLayer>,
    moe_x: std::cell::RefCell<Option<Arc<Tensor<f32>>>>,
    moe_lat: std::cell::RefCell<Option<Arc<Tensor<f32>>>>,
    moe_s_up: std::cell::RefCell<Option<Arc<Tensor<f32>>>>,
    moe_out: std::cell::RefCell<Option<Arc<Tensor<f32>>>>,
    pinned_moe_x: std::cell::RefCell<Option<cuda_core::PinnedHostBuffer<f32>>>,
    pinned_moe_lat: std::cell::RefCell<Option<cuda_core::PinnedHostBuffer<f32>>>,
    pinned_moe_out: std::cell::RefCell<Option<cuda_core::PinnedHostBuffer<f32>>>,
    moe_pre_micros: std::cell::Cell<u64>,
    moe_pre_steps: std::cell::Cell<u64>,
    moe_post_micros: std::cell::Cell<u64>,
    moe_post_steps: std::cell::Cell<u64>,
    /// #50 rung 4 class 3 — the MQA projection arm: ONE concat
    /// [q | k | v | indexer_attn_k] GEMV from the block input, the
    /// o_proj GEMV on the attention output, and the (engaged-only)
    /// [indexer_attn_q_b | indexer_proj] concat on the normed read.
    /// The attention/indexer MATH stays CPU (the measured nonproj wall
    /// is its own next-rung lever). TEMPURA_NO_MQA_GPU bisects; m==1.
    mqa_layers: Vec<NemoMqaLayer>,
    mqa_layer_ids: Vec<usize>,
    mqa_x: std::cell::RefCell<Option<Arc<Tensor<f32>>>>,
    mqa_out: std::cell::RefCell<Option<Arc<Tensor<f32>>>>,
    pinned_mqa_x: std::cell::RefCell<Option<cuda_core::PinnedHostBuffer<f32>>>,
    pinned_mqa_out: std::cell::RefCell<Option<cuda_core::PinnedHostBuffer<f32>>>,
    mqa_micros: std::cell::Cell<u64>,
    mqa_steps: std::cell::Cell<u64>,
    /// #50 rung 4 class 4 — the dense-FFN arm: up -> relu² clamp (the
    /// rung-2 wide-clamp kernel, bit-identical) -> down, all on device
    /// with ONE h-float crossing out. TEMPURA_NO_DENSE_GPU bisects;
    /// m==1 gate keeps prefill on the CPU forward.
    dense_layers: Vec<NemoDenseLayer>,
    dense_layer_ids: Vec<usize>,
    dense_x: std::cell::RefCell<Option<Arc<Tensor<f32>>>>,
    dense_s_up: std::cell::RefCell<Option<Arc<Tensor<f32>>>>,
    dense_out: std::cell::RefCell<Option<Arc<Tensor<f32>>>>,
    pinned_dense_x: std::cell::RefCell<Option<cuda_core::PinnedHostBuffer<f32>>>,
    pinned_dense_out: std::cell::RefCell<Option<cuda_core::PinnedHostBuffer<f32>>>,
    dense_micros: std::cell::Cell<u64>,
    dense_steps: std::cell::Cell<u64>,
    /// #50 rung 5 — the MQA decode-attention arm (the flash-decoding
    /// class over the per-session device K/V mirror): the mask-free
    /// dense window at m==1 (the CPU arm's (causal ∪ top-k) row is
    /// all-visible at decode); the indexer scores/top-k stay CPU
    /// (engaged-only). TEMPURA_NO_MQA_ATTN_GPU bisects; m==1 gate.
    attn: std::cell::RefCell<Option<tempura_kernels::cutile_nemo_attn::NemoAttn>>,
    attn_q: std::cell::RefCell<Option<Arc<Tensor<f32>>>>,
    attn_out: std::cell::RefCell<Option<Arc<Tensor<f32>>>>,
    pinned_attn_kv: std::cell::RefCell<Option<cuda_core::PinnedHostBuffer<f32>>>,
    pinned_attn_q: std::cell::RefCell<Option<cuda_core::PinnedHostBuffer<f32>>>,
    pinned_attn_out: std::cell::RefCell<Option<cuda_core::PinnedHostBuffer<f32>>>,
    attn_micros: std::cell::Cell<u64>,
    attn_steps: std::cell::Cell<u64>,
    /// #50 rung 5 lever 2 — the bridge-chain per-op probe cells
    /// (NEMO_BRIDGE_PROF=1: a stream sync after each op so the
    /// accumulated times are honest device+overhead per op; the
    /// syncs themselves add ~15us x 8 x 28/step, recorded in the
    /// probe's wall inflation). The NEMO-MOEEXP line.
    bx_h2d: std::cell::Cell<u64>,
    bx_qx: std::cell::Cell<u64>,
    bx_up: std::cell::Cell<u64>,
    bx_clamp: std::cell::Cell<u64>,
    bx_qa: std::cell::Cell<u64>,
    bx_down: std::cell::Cell<u64>,
    bx_gather: std::cell::Cell<u64>,
    bx_d2h: std::cell::Cell<u64>,
    bx_steps: std::cell::Cell<u64>,
}

unsafe impl Send for NemoGpuModel {}
unsafe impl Sync for NemoGpuModel {}

/// One sparse-MQA layer's device K/V mirror (#50 rung 5): flat
/// [cap*hd] f32 rows, bit-identical to the host cache's
/// f16-round-tripped values (the append uploads the same
/// post-round-trip k_cur/v_cur rows the host cache holds).
pub struct NemoKvSlot {
    pub k: Option<Arc<Tensor<f32>>>,
    pub v: Option<Arc<Tensor<f32>>>,
    /// Valid rows (== the host cache's per-layer seq_len at the last
    /// consult — the delta-sync invariant; ANY mismatch (a CPU
    /// prefill advanced the cache, a fresh session, a grown cap)
    /// forces a re-upload from the authoritative host cache).
    pub len: usize,
    pub cap: usize,
}

impl NemoKvSlot {
    fn empty() -> Self {
        Self {
            k: None,
            v: None,
            len: 0,
            cap: 0,
        }
    }
}

/// Per-session device K/V mirror for the sparse-MQA decode attention,
/// indexed by ATTENTION-layer ordinal (0..n_mqa), the Qwen4SessionQsa
/// pattern: session-owned (structurally ABA-free — the mirror dies with
/// the session), host cache authoritative.
pub struct NemoSessionKv {
    pub slots: Vec<NemoKvSlot>,
}

unsafe impl Send for NemoSessionKv {}

/// The process-lifetime handle (the harness sets it after load; the CPU
/// forward consults it). `None` = the pure-CPU rung-1 path.
static NEMO_GPU: OnceLock<Arc<NemoGpuModel>> = OnceLock::new();

/// Initialize the GPU bridge for this process. Fails loudly (returns Err)
/// when the GPU path was requested but cannot be built -- the harness
/// decides whether that is fatal (gate arms fail closed).
pub fn init_nemo_gpu(qw: &QuantizedWeights, cfg: &ModelConfig) -> Result<Arc<NemoGpuModel>, String> {
    init_nemo_gpu_tp(qw, cfg, None)
}

/// #50 R7g (the composed-GPU arm): the TP-shard twin of
/// [`init_nemo_gpu`]. `dims` = the loader's STAMPED plan for this rank's
/// shard; the blob builders read the rank's EP block / group window /
/// vocab window through it. `None` = the mono model (the global set).
/// The per-rank geometry is LOAD-BEARING for bit-exactness vs the
/// mono-GPU arm: every sharded GEMV is per-row n-slice exact, so the
/// rank's rows must BE the mono tensor's corresponding rows -- the
/// R7b exporter's slicing contract. The full-width o_proj blobs and the
/// global-indexed ssm_norm slice are the two deltas the composed
/// consults depend on.
pub fn init_nemo_gpu_tp(
    qw: &QuantizedWeights,
    cfg: &ModelConfig,
    dims: Option<&crate::tp::NemoTpDims>,
) -> Result<Arc<NemoGpuModel>, String> {
    if NEMO_GPU.get().is_some() {
        return Ok(NEMO_GPU.get().unwrap().clone());
    }
    let model = Arc::new(NemoGpuModel::new(qw, cfg, dims)?);
    let _ = NEMO_GPU.set(model.clone());
    Ok(model)
}

/// The live bridge, if initialized.
pub fn nemo_gpu() -> Option<Arc<NemoGpuModel>> {
    NEMO_GPU.get().cloned()
}

/// #50 A2 (the staging-copy round): the memory-arithmetic witness — VmHWM
/// plus the node-level floor terms at every staging milestone, so the
/// bring-up gate can assert the measured bands (the probe-ladder
/// discipline: the numbers the design priced are the numbers the gate
/// reads, from the same /proc sources).
fn mem_line(tag: &str) {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let hwm = status
        .lines()
        .find(|l| l.starts_with("VmHWM:"))
        .and_then(|l| {
            l.split_whitespace()
                .nth(1)
                .and_then(|v| v.parse::<u64>().ok())
        })
        .unwrap_or(0);
    let mi = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let get = |k: &str| {
        mi.lines()
            .find(|l| l.starts_with(k))
            .and_then(|l| {
                l.split_whitespace()
                    .nth(1)
                    .and_then(|v| v.parse::<u64>().ok())
            })
            .unwrap_or(0)
    };
    let avail = get("MemAvailable:");
    let cached = get("Cached:");
    let swap_total = get("SwapTotal:");
    let swap_free = get("SwapFree:");
    eprintln!(
        "[nemo-gpu][mem] {tag} VmHWM={hwm}kB MemAvailable={}MB Cached={}MB SwapUsed={}MB",
        avail / 1024,
        cached / 1024,
        swap_total.saturating_sub(swap_free) / 1024,
    );
}

/// #50 A2: the source-class witness — the /proc/self/maps pathname backing
/// the given host address (the staging sources must ride the EVICTABLE
/// disk page cache; a tmpfs-backed mapping silently reintroduces the
/// never-evictable OOM term the redesign removed).
fn mapping_path_of(addr: usize) -> Option<String> {
    let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
    for line in maps.lines() {
        let mut parts = line.splitn(6, ' ');
        let range = parts.next()?;
        let (lo, hi) = range.split_once('-')?;
        let lo: usize = usize::from_str_radix(lo, 16).ok()?;
        let hi: usize = usize::from_str_radix(hi, 16).ok()?;
        if addr >= lo && addr < hi {
            return line
                .rsplit(' ')
                .next()
                .filter(|p| !p.is_empty())
                .map(|p| p.to_string());
        }
    }
    None
}

impl NemoGpuModel {
    pub fn new(
        qw: &QuantizedWeights,
        cfg: &ModelConfig,
        dims: Option<&crate::tp::NemoTpDims>,
    ) -> Result<Self, String> {
        let nx = cfg
            .nemochonk
            .as_ref()
            .ok_or("nemo_gpu: not a nemochonk config")?;
        let api = CuRegisterApi::load().ok_or("nemo_gpu: libcuda dlopen failed")?;
        let device = Arc::new(Device::new(0).map_err(|e| format!("nemo_gpu: Device::new {e}"))?);
        let ctx = device
            .primary_context()
            .map_err(|e| format!("nemo_gpu: primary ctx {e}"))?;
        let stream = ctx
            .new_stream()
            .map_err(|e| format!("nemo_gpu: stream {e}"))?;
        // #50 rung 5: the decode-attention wrapper (fixed splits keep
        // the partial buffer sizes step-invariant — the qsa take_buf
        // lesson)
        let attn_wrapper = Some(
            tempura_kernels::cutile_nemo_attn::NemoAttn::new(
                &stream,
                nx.mqa_heads,
                nx.mqa_head_dim,
                std::env::var("TEMPURA_NEMO_ATTN_SPLITS")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .filter(|&s| s > 0)
                    .unwrap_or(8),
            )
            .map_err(|e| format!("nemo_gpu: attn wrapper: {e:?}"))?,
        );
        // The registration needs the primary context CURRENT on this
        // thread (rc=201 without one -- the round-33 COH gate's find).
        // cuda-core's Context::new already retained THIS primary context;
        // retaining again is idempotent and setting it current is a no-op
        // if it already is.
        unsafe {
            let mut cctx = 0u64;
            let rc = (api.primary_ctx_retain)(&mut cctx, 0);
            if rc != 0 {
                return Err(format!("nemo_gpu: primary_ctx_retain rc={rc}"));
            }
            let rc = (api.ctx_set_current)(cctx);
            if rc != 0 {
                return Err(format!("nemo_gpu: ctx_set_current rc={rc}"));
            }
        }

        // Collect the per-MoE-layer fused blob host ranges from the
        // per-expert mmap-typed views (expert e's slice is contiguous
        // with expert 0's: the loader split one fused tensor).
        //
        // #50 R7g (the composed-GPU arm): a TP shard's expert tensors
        // carry GLOBAL ids over the rank's EP block only -- the blob
        // builds over the block [ep_lo, ep_lo+ep_len) and the staging
        // rows REBASE to local expert order (row r = global expert
        // ep_lo + r). Mono (`dims == None`) keeps the global set; a
        // rank-1 shard has no `experts.0`, which is exactly where the
        // global-set build fail-closed before this.
        let (e_first, e_count) = match dims {
            Some(d) => (d.ep_lo, d.ep_len),
            None => (0, nx.n_experts),
        };
        let mut moe_layers = Vec::new();
        // (base, len, kb, n_rows, e_count) per projection; up,down per layer
        let mut blob_meta: Vec<(*const u8, usize, usize, usize, usize)> = Vec::new();
        for layer in 0..cfg.num_layers {
            if *nx.ffn_exp_len.get(layer).unwrap_or(&0) == 0 {
                continue;
            }
            let f = nx.ffn_exp_len[layer];
            let up_name = format!("model.layers.{layer}.mlp.experts.{e_first}.up_proj.weight");
            let up_last =
                format!("model.layers.{layer}.mlp.experts.{}.up_proj.weight", e_first + e_count - 1);
            let down_name = format!("model.layers.{layer}.mlp.experts.{e_first}.down_proj.weight");
            let down_last = format!(
                "model.layers.{layer}.mlp.experts.{}.down_proj.weight",
                e_first + e_count - 1
            );
            let (up_dtype, up0) = qw
                .get_typed(&up_name)
                .ok_or_else(|| format!("nemo_gpu: missing {up_name}"))?;
            let (_, upn) = qw
                .get_typed(&up_last)
                .ok_or_else(|| format!("nemo_gpu: missing {up_last}"))?;
            let (down_dtype, down0) = qw
                .get_typed(&down_name)
                .ok_or_else(|| format!("nemo_gpu: missing {down_name}"))?;
            let (_, downn) = qw
                .get_typed(&down_last)
                .ok_or_else(|| format!("nemo_gpu: missing {down_last}"))?;
            if !matches!(
                up_dtype,
                tempura_kernels::ggml::GgmlType::MXFP4
            ) || !matches!(down_dtype, tempura_kernels::ggml::GgmlType::MXFP4)
            {
                return Err(format!(
                    "nemo_gpu: {up_name} is {up_dtype:?}, expected MXFP4 (the GPU expert path is MXFP4-native)"
                ));
            }
            let latent = nx.moe_latent;
            let up_ebytes = up0.len();
            let down_ebytes = down0.len();
            if up_ebytes * e_count != CutileMxfp4Gemm::blob_bytes(e_count, f, latent)
                || down_ebytes * e_count != CutileMxfp4Gemm::blob_bytes(e_count, latent, f)
            {
                return Err(format!(
                    "nemo_gpu: layer {layer} expert bytes up={up_ebytes} down={down_ebytes} \
                     (expected {} / {})",
                    CutileMxfp4Gemm::blob_bytes(e_count, f, latent),
                    CutileMxfp4Gemm::blob_bytes(e_count, latent, f),
                ));
            }
            // contiguity: the last expert starts exactly (E-1)*part after
            // the first -- the per-expert views must tile ONE fused tensor
            if (upn.as_ptr() as usize - up0.as_ptr() as usize) != up_ebytes * (e_count - 1) {
                return Err(format!(
                    "nemo_gpu: layer {layer} up experts not contiguous"
                ));
            }
            if (downn.as_ptr() as usize - down0.as_ptr() as usize) != down_ebytes * (e_count - 1) {
                return Err(format!(
                    "nemo_gpu: layer {layer} down experts not contiguous"
                ));
            }
            blob_meta.push((up0.as_ptr(), up_ebytes * e_count, latent / 32, f, e_count));
            blob_meta.push((down0.as_ptr(), down_ebytes * e_count, f / 32, latent, e_count));
            moe_layers.push(layer);
        }

        // The anon staging copy + ONE registration over it (the probe
        // ladder's verdict: file-backed pages are REFUSED at every size,
        // and SMs cannot dereference unregistered host VAs -- the raw-VA
        // kernel run core-dumped; only anon memory registers. The
        // round-33 wire-buffer pattern: same anon pages serve the CPU
        // copy step and the SMs, coherent both directions).
        let total: usize = blob_meta.iter().map(|&(_, l, _, _, _)| l).sum();
        eprintln!(
            "[nemo-gpu] staging {total} bytes ({:.1} GiB) of expert blobs",
            total as f64 / (1 << 30) as f64
        );
        // #50 A2 (the staging-copy round): the source re-sourced from the
        // EVICTABLE disk page cache — the relay target moved /dev/shm ->
        // disk, so the staging copy's reads fault page-cache pages that
        // the kernel can reclaim under the anon populate's pressure (the
        // probe-ladder A2b proof: 31 GB reclaimed during populate). The
        // tmpfs hop (never-evictable anon-LRU) was the OOM's real term.
        if let Some(&(src0, _, _, _, _)) = blob_meta.first() {
            match mapping_path_of(src0 as usize) {
                Some(p) if p.starts_with("/dev/shm") => {
                    eprintln!(
                        "[nemo-gpu][mem] SOURCE IS TMPFS-BACKED ({p}) — the A2 eviction \
                         discipline is a no-op and the staging arithmetic does NOT hold; \
                         relay the shard to a disk-backed path"
                    );
                }
                Some(p) => {
                    eprintln!("[nemo-gpu][mem] source mapping: {p} (disk page-cache class)");
                }
                None => eprintln!("[nemo-gpu][mem] source mapping: <unmapped?>"),
            }
        }
        mem_line("staging-start");
        let staging_base = unsafe {
            let p = libc::mmap(
                std::ptr::null_mut(),
                total,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_POPULATE,
                -1,
                0,
            );
            if p == libc::MAP_FAILED {
                return Err("nemo_gpu: anon staging mmap failed".into());
            }
            p as *mut u8
        };
        mem_line("anon-populated");
        // REGISTER FIRST, WRITE SECOND (the round-32/33 composite
        // protocol): the registration of pre-written pages races the
        // device-side PTE setup on this driver -- reads then fault or
        // return stale/zero pages (the probe's unsanitized crash + the
        // bridge's wrong-but-stable outputs were both this). Writes
        // through the RESIDENT mapping are coherent both directions.
        let t_reg = std::time::Instant::now();
        unsafe {
            let rc = (api.host_register)(
                staging_base as *mut std::ffi::c_void,
                total,
                HOST_REGISTER_FLAGS,
            );
            if rc != 0 {
                return Err(format!(
                    "nemo_gpu: cuMemHostRegister({total} bytes) rc={rc}"
                ));
            }
        }
        let mut dev_base = 0u64;
        unsafe {
            let rc = (api.host_get_device_ptr)(
                &mut dev_base,
                staging_base as *mut std::ffi::c_void,
                0,
            );
            if rc != 0 {
                return Err(format!("nemo_gpu: cuMemHostGetDevicePointer rc={rc}"));
            }
        }
        eprintln!(
            "[nemo-gpu] registered {total} bytes (dev base {dev_base:#x}) in {:.1}s",
            t_reg.elapsed().as_secs_f32()
        );
        mem_line("registered");
        let t_copy = std::time::Instant::now();
        // #50 A2: the evict-behind bisect (the memory-gate's A/B arm).
        let no_evict = std::env::var("TEMPURA_NO_A2_EVICT").as_deref() == Ok("1");
        {
            // REPACK while copying: each expert row's 17-byte ggml blocks
            // -> [KB*16 contiguous data bytes][KB scale bytes] (same row
            // size; the mma kernel's aligned tile loads need the data
            // de-interleaved). The blob geometry rides blob_meta.
            let mut off = 0usize;
            for &(src, len, kb, n_rows, e_count) in &blob_meta {
                let row_bytes = kb * 17;
                let data_bytes = kb * 16;
                unsafe {
                    for r in 0..(n_rows * e_count) {
                        let s_row = src.add(r * row_bytes);
                        let d_row = staging_base.add(off + r * row_bytes);
                        for b in 0..kb {
                            std::ptr::copy_nonoverlapping(
                                s_row.add(b * 17 + 1),
                                d_row.add(b * 16),
                                16,
                            );
                            *d_row.add(data_bytes + b) = *s_row.add(b * 17);
                        }
                    }
                }
                off += len;
                // #50 A2 (the staging-copy round): evict-behind — once a
                // blob's rows are repacked the bridge never reads the
                // source again, so drop the pages behind the copy cursor
                // and keep the copy's page-cache window bounded at one
                // blob instead of accumulating the whole EP block (the
                // probe-ladder arithmetic: peak ~= pinned anon + the
                // window). 64-KiB alignment is the GB10 page size; on
                // smaller-page hosts the aligned range merely extends a
                // page into the neighbor tensor, which re-faults on
                // demand (a read-only mapping can never dirty).
                // Bisect: TEMPURA_NO_A2_EVICT=1.
                if !no_evict {
                    let pg = 65536usize;
                    let s = (src as usize) & !(pg - 1);
                    let e = ((src as usize) + len + pg - 1) & !(pg - 1);
                    unsafe {
                        libc::madvise(s as *mut libc::c_void, e - s, libc::MADV_DONTNEED);
                    }
                }
            }
        }
        eprintln!(
            "[nemo-gpu] blob repack+copy done in {:.1}s",
            t_copy.elapsed().as_secs_f32()
        );
        // #50 A2: the staging checksum — a page-strided FNV-64 over the
        // staged bytes (64 B per 64-KiB window, riding the just-copied
        // cache; a full-width byte fold would cost a scalar pass over
        // 67 GiB). The gate compares this across the three source-cache
        // states: identical hashes == the staged bytes are
        // cache-state-independent. The layout ground-truth check below
        // carries the per-probe correctness leg.
        {
            let mut h: u64 = 0xcbf29ce484222325;
            let mut p = 0usize;
            while p < total {
                let w = (total - p).min(64);
                let s = unsafe { std::slice::from_raw_parts(staging_base.add(p), w) };
                for &b in s {
                    h = (h ^ u64::from(b)).wrapping_mul(0x100000001b3);
                }
                p += 65536;
            }
            eprintln!("[nemo-gpu] staging checksum fnv64={h:016x} ({total} bytes, page-strided)");
        }
        mem_line("copied");
        // THE LAYOUT GROUND-TRUTH CHECK: the staged bytes vs the LOADER's
        // own per-expert views (get_typed returns the fused tensor's
        // e-th slice -- if my e-stride assumption were wrong, every probe
        // that reads the staging would be self-consistently blind to it)
        {
            let mut checked = 0usize;
            let mut mismatches = 0usize;
            let mut off = 0usize;
            for (li, &layer) in moe_layers.iter().enumerate() {
                let f = nx.ffn_exp_len[layer];
                let latent = nx.moe_latent;
                // the probe ids are LOCAL blob rows; the GGUF name is the
                // GLOBAL expert id (e_first + row) -- beyond the block the
                // probe set falls off (skip, the same way a missing name
                // skips) and the block's LAST row joins the set.
                let mut probes: Vec<usize> =
                    [0usize, 1, 7, 144, 313, 511].into_iter().filter(|&p| p < e_count).collect();
                if e_count > 0 && !probes.contains(&(e_count - 1)) {
                    probes.push(e_count - 1);
                }
                for (proj, kb, n_rows) in [
                    ("up", latent / 32, f),
                    ("down", f / 32, latent),
                ] {
                    for &e_probe in &probes {
                        let name = format!(
                            "model.layers.{layer}.mlp.experts.{}.{proj}_proj.weight",
                            e_first + e_probe
                        );
                        let Some((_, view)) = qw.get_typed(&name) else {
                            continue;
                        };
                        // my staged layout for this (layer, proj, e):
                        // li-th layer's blobs: up at offset computed by
                        // walking blob_meta -- recompute
                        let mut base = 0usize;
                        for (k, &(_, len, _, _, _)) in blob_meta.iter().enumerate() {
                            if k / 2 == li && k % 2 == if proj == "up" { 0 } else { 1 } {
                                break;
                            }
                            base += len;
                        }
                        let row_bytes = kb * 17;
                        let row = e_probe * n_rows * row_bytes;
                        // compare the first 64 bytes of the expert's first
                        // row: staged repacked (data at row start) vs the
                        // ggml view's first block (scale + 16 data)
                        let staged = unsafe {
                            std::slice::from_raw_parts(staging_base.add(base + row), row_bytes)
                        };
                        let ggml_first = &view[..row_bytes.min(view.len())];
                        // rebuild ggml block bytes from the staged repack
                        let mut rebuilt = Vec::with_capacity(64);
                        for b in 0..(64.min(row_bytes) / 17).max(1) {
                            if b * 17 + 17 <= ggml_first.len() {
                                // staged data bytes + scale
                                rebuilt.push(staged[kb * 16 + b.min(kb)]);
                                for j in 0..16 {
                                    rebuilt.push(staged[b * 16 + j]);
                                }
                            }
                        }
                        let n = rebuilt.len().min(ggml_first.len());
                        let ok = rebuilt[..n] == ggml_first[..n];
                        if !ok {
                            mismatches += 1;
                            eprintln!(
                                "[nemo-gpu] LAYOUT MISMATCH: {name} (staged rebuilt {:02x?} vs ggml {:02x?})",
                                &rebuilt[..n.min(8)],
                                &ggml_first[..n.min(8)]
                            );
                        }
                        checked += 1;
                    }
                }
                let _ = off;
                off += 0;
            }
            eprintln!(
                "[nemo-gpu] layout ground-truth check: {checked} probes, {mismatches} mismatches"
            );
            if mismatches > 0 {
                return Err("nemo_gpu: staged layout diverges from the loader's expert views".into());
            }
        }
        // #50 A2: the post-check witness — the evict-behind has dropped the
        // copied source ranges; the probed views re-faulted on demand (the
        // discipline's correctness leg: reads through dropped pages are
        // just faults, never errors).
        mem_line("layout-checked");
        let range = RegisteredRange {
            host_start: staging_base as usize,
            len: total,
            dev_base,
        };
        // per-blob device views now index the STAGING copy
        let mut staging_off = 0usize;

        // Build the strided 2D blob views over the repacked staging rows,
        // one (up, down) pair per MoE layer.
        let mut blobs = Vec::with_capacity(moe_layers.len());
        for chunk in blob_meta.chunks_exact(2) {
            let mut views = |meta: &(*const u8, usize, usize, usize, usize),
                             staging_off: &mut usize|
             -> Result<
                (
                    Arc<Tensor<cuda_core::f4e2m1fnx2>>,
                    Arc<Tensor<cuda_core::f8e8m0fnu>>,
                ),
                String,
            > {
                let &(_, len, kb, n_rows, e_count) = meta;
                let row_bytes = kb * 17;
                let data_bytes = kb * 16;
                let host_ptr = unsafe { staging_base.add(*staging_off) };
                *staging_off += len;
                let data: Tensor<cuda_core::f4e2m1fnx2> = unsafe {
                    Tensor::borrow_raw_parts(
                        range.dev_ptr(host_ptr),
                        ctx.clone(),
                        vec![(n_rows * e_count) as i32, data_bytes as i32],
                        vec![row_bytes as i32, 1],
                    )
                };
                let scales: Tensor<cuda_core::f8e8m0fnu> = unsafe {
                    Tensor::borrow_raw_parts(
                        range.dev_ptr(unsafe { host_ptr.add(data_bytes) }),
                        ctx.clone(),
                        vec![(n_rows * e_count) as i32, kb as i32],
                        vec![row_bytes as i32, 1],
                    )
                };
                Ok((Arc::new(data), Arc::new(scales)))
            };
            let (ud, us) = views(&chunk[0], &mut staging_off)?;
            let (dd, ds) = views(&chunk[1], &mut staging_off)?;
            // the flat u32 views for the scalar kernel (the same repacked
            // bytes, word-interpreted)
            let flat = |off: &mut usize, len: usize| -> Arc<Tensor<u32>> {
                let host_ptr = unsafe { staging_base.add(*off) };
                *off += len;
                Arc::new(unsafe {
                    Tensor::<u32>::borrow_raw_parts(
                        range.dev_ptr(host_ptr),
                        ctx.clone(),
                        vec![(len / 4) as i32],
                        vec![1],
                    )
                })
            };
            let mut off2 = staging_off - chunk[0].1 - chunk[1].1;
            let up_flat = flat(&mut off2, chunk[0].1);
            let down_flat = flat(&mut off2, chunk[1].1);
            blobs.push(NemoMoeBlobs {
                up_data: ud,
                up_scales: us,
                up_kb: chunk[0].2,
                up_n: chunk[0].3,
                up_flat,
                down_data: dd,
                down_scales: ds,
                down_kb: chunk[1].2,
                down_n: chunk[1].3,
                down_flat,
            });
        }

        let mxfp4 = CutileMxfp4Gemm::from_stream(stream.clone());
        // pre-build the scratch cells BEFORE the struct literal moves
        // `stream` (the closures borrow it)
        let scratch_len = 64usize;
        let mk_f32 = |n: usize| -> Arc<Tensor<f32>> {
            Arc::new(
                cutile::api::zeros::<f32>(&[n])
                    .sync_on(&stream)
                    .expect("nemo_gpu: scratch alloc"),
            )
        };
        let mk_i32 = |n: usize| -> Arc<Tensor<i32>> {
            Arc::new(
                cutile::api::zeros::<i32>(&[n])
                    .sync_on(&stream)
                    .expect("nemo_gpu: scratch alloc"),
            )
        };
        let mk_u8 = |n: usize| -> Arc<Tensor<u8>> {
            Arc::new(
                cutile::api::zeros::<u8>(&[n])
                    .sync_on(&stream)
                    .expect("nemo_gpu: scratch alloc"),
            )
        };
        // pre-build the cells BEFORE the struct literal moves `stream`
        let c_xf = mk_f32(scratch_len);
        let c_xp = mk_u8(scratch_len / 2);
        // -- #50 rung 3 rung 1: the GDP layers (the Q6K-requant blob path
        //    -- the probe-measured 203 GB/s kpar8_db class; TEMPURA_NO_GDP_GPU
        //    opts the whole arm out and the CPU path runs unchanged) ----
        let gdp_layers = if std::env::var("TEMPURA_NO_GDP_GPU").is_ok() {
            Vec::new()
        } else {
            Self::build_gdp_layers(qw, cfg, nx, &stream, dims)?
        };
        // -- #50 rung 4: the trunk blobs (lm_head first; the q6k module
        //    serves every kpar arm, so its load condition widens) ------
        let lm_head_blob = if std::env::var("TEMPURA_NO_LM_HEAD_GPU").is_ok() {
            None
        } else {
            Some(Self::build_lm_head_blob(qw, cfg, &stream, dims)?)
        };
        // -- #50 rung 4 class 2: the MoE-host blobs --------------------
        let moe_host_layers = if std::env::var("TEMPURA_NO_MOE_HOST").is_ok() {
            Vec::new()
        } else {
            Self::build_moe_host_layers(qw, cfg, nx, &stream)?
        };
        // -- #50 rung 4 class 3: the MQA projection blobs --------------
        let (mqa_layers, mqa_layer_ids) = if std::env::var("TEMPURA_NO_MQA_GPU").is_ok() {
            (Vec::new(), Vec::new())
        } else {
            Self::build_mqa_layers(qw, cfg, nx, &stream, dims)?
        };
        // -- #50 rung 4 class 4: the dense-FFN blobs -------------------
        let (dense_layers, dense_layer_ids) = if std::env::var("TEMPURA_NO_DENSE_GPU").is_ok() {
            (Vec::new(), Vec::new())
        } else {
            Self::build_dense_layers(qw, cfg, nx, &stream)?
        };
        let q6k = if gdp_layers.is_empty()
            && lm_head_blob.is_none()
            && moe_host_layers.is_empty()
            && mqa_layers.is_empty()
            && dense_layers.is_empty()
        {
            None
        } else {
            match tempura_kernels::oxide_q6k_gemv_host::OxideQ6kGemv::try_load(stream.clone()) {
                Some(q) => Some(q),
                None => return Err("nemo_gpu: GDP arm armed but no q6k kpar module loaded".into()),
            }
        };

        let c_xs = mk_u8(scratch_len / 32 + 1);
        let c_ap = mk_f32(scratch_len);
        let c_app = mk_u8(scratch_len / 2);
        let c_aps = mk_u8(scratch_len / 32 + 1);
        let c_rp = mk_f32(scratch_len);
        let c_r = mk_f32(scratch_len);
        let c_ge = mk_i32(16);
        let c_rs = mk_i32(scratch_len / 8);
        Ok(Self {
            stream,
            ctx,
            mxfp4,
            staging_base,
            staging_len: total,
            blobs,
            moe_layers,
            mma_x_f32: std::cell::RefCell::new(c_xf),
            mma_x_packed: std::cell::RefCell::new(c_xp),
            mma_x_scales: std::cell::RefCell::new(c_xs),
            mma_act_pad: std::cell::RefCell::new(c_ap),
            mma_act_packed: std::cell::RefCell::new(c_app),
            mma_act_scales: std::cell::RefCell::new(c_aps),
            mma_routed_pad: std::cell::RefCell::new(c_rp),
            mma_routed: std::cell::RefCell::new(c_r),
            mma_group_expert: std::cell::RefCell::new(c_ge),
            mma_row_src: std::cell::RefCell::new(c_rs),
            r_capacity: std::cell::RefCell::new(0),
            pinned_x: std::cell::RefCell::new(None),
            pinned_ids: std::cell::RefCell::new(None),
            pinned_routed: std::cell::RefCell::new(None),
            gdp_layers,
            q6k,
            gdp: std::cell::RefCell::new(tempura_kernels::cutile_deltanet::CutileGdp::new()),
            x_dev: std::cell::RefCell::new(None),
            o_out: std::cell::RefCell::new(None),
            pinned_gdp_x: std::cell::RefCell::new(None),
            pinned_gdp_out: std::cell::RefCell::new(None),
            gdp_host_dirty: std::cell::Cell::new(true),
            gdp_dev_dirty: std::cell::Cell::new(false),
            gdp_session: std::cell::Cell::new(0),
            gdp_micros: std::cell::Cell::new(0),
            gdp_steps: std::cell::Cell::new(0),
            lm_head_blob,
            lm_x: std::cell::RefCell::new(None),
            lm_out: std::cell::RefCell::new(None),
            pinned_lm_x: std::cell::RefCell::new(None),
            pinned_lm_out: std::cell::RefCell::new(None),
            lm_micros: std::cell::Cell::new(0),
            lm_steps: std::cell::Cell::new(0),
            moe_host_layers,
            moe_x: std::cell::RefCell::new(None),
            moe_lat: std::cell::RefCell::new(None),
            moe_s_up: std::cell::RefCell::new(None),
            moe_out: std::cell::RefCell::new(None),
            pinned_moe_x: std::cell::RefCell::new(None),
            pinned_moe_lat: std::cell::RefCell::new(None),
            pinned_moe_out: std::cell::RefCell::new(None),
            moe_pre_micros: std::cell::Cell::new(0),
            moe_pre_steps: std::cell::Cell::new(0),
            moe_post_micros: std::cell::Cell::new(0),
            moe_post_steps: std::cell::Cell::new(0),
            mqa_layers,
            mqa_layer_ids,
            mqa_x: std::cell::RefCell::new(None),
            mqa_out: std::cell::RefCell::new(None),
            pinned_mqa_x: std::cell::RefCell::new(None),
            pinned_mqa_out: std::cell::RefCell::new(None),
            mqa_micros: std::cell::Cell::new(0),
            mqa_steps: std::cell::Cell::new(0),
            dense_layers,
            dense_layer_ids,
            dense_x: std::cell::RefCell::new(None),
            dense_s_up: std::cell::RefCell::new(None),
            dense_out: std::cell::RefCell::new(None),
            pinned_dense_x: std::cell::RefCell::new(None),
            pinned_dense_out: std::cell::RefCell::new(None),
            dense_micros: std::cell::Cell::new(0),
            dense_steps: std::cell::Cell::new(0),
            attn: std::cell::RefCell::new(attn_wrapper),
            attn_q: std::cell::RefCell::new(None),
            attn_out: std::cell::RefCell::new(None),
            pinned_attn_kv: std::cell::RefCell::new(None),
            pinned_attn_q: std::cell::RefCell::new(None),
            pinned_attn_out: std::cell::RefCell::new(None),
            attn_micros: std::cell::Cell::new(0),
            attn_steps: std::cell::Cell::new(0),
            bx_h2d: std::cell::Cell::new(0),
            bx_qx: std::cell::Cell::new(0),
            bx_up: std::cell::Cell::new(0),
            bx_clamp: std::cell::Cell::new(0),
            bx_qa: std::cell::Cell::new(0),
            bx_down: std::cell::Cell::new(0),
            bx_gather: std::cell::Cell::new(0),
            bx_d2h: std::cell::Cell::new(0),
            bx_steps: std::cell::Cell::new(0),
        })
    }

    /// The GDP per-layer device build: dequant the Q8_0 projections to
    /// f32, CONCAT them into one [18528, h] row-major matrix
    /// (q|k|v|z|beta|alpha), requant to the packed Q6K format (the
    /// qwen4 stage-1 double-quantization precedent, 0.6% ppl at 32
    /// chunks), upload, and lay out the aux tensors + the state/hist
    /// buffers. Fail-closed layout probes on every layer (the r2
    /// discipline: 8 sampled elements reconstructed from the packed
    /// bytes must match the f32 source within the Q6K step).
    ///
    /// #50 R7g (composed): `dims` = the stamped plan on a shard. The
    /// shard's GDP tensors are the rank's GROUP WINDOW (the local nx
    /// already carries it), but o_proj REPLICATES full-width -- the
    /// composed gather assembles the GLOBAL inner width before it, so
    /// the o_proj blob builds at `dims.gdp_groups * dims.gdp_vpw`
    /// (mono's nx.gdp_inner -- the same number), and ssm_norm (also
    /// replicated) uploads the rank's GLOBAL-indexed slice so the
    /// device norm kernel's LOCAL gi reads the global row (the R7c
    /// composed forward's ssm_norm delta).
    fn build_gdp_layers(
        qw: &QuantizedWeights,
        cfg: &ModelConfig,
        nx: &NemoChonkExtras,
        stream: &Arc<Stream>,
        dims: Option<&crate::tp::NemoTpDims>,
    ) -> Result<Vec<NemoGdpLayer>, String> {
        use crate::nemochonk::weight_f32;
        let h = cfg.hidden_size;
        let g = nx.gdp_groups;
        let d = nx.gdp_state;
        let r = nx.gdp_householder;
        let vpw = nx.gdp_inner / g;
        let ks = nx.gdp_conv;
        let qd = g * d;
        let kd = g * d * r;
        let vd = g * vpw * r;
        let channels = g * (d + r * (d + vpw));
        let n_concat = qd + kd + vd + nx.gdp_inner + g * r + g;
        let mut out = Vec::new();
        for layer in 0..cfg.num_layers {
            let is_gdp = cfg
                .layer_kinds
                .as_ref()
                .map(|k| k[layer] == crate::config::LayerKind::DeltaNet)
                .unwrap_or(true);
            if !is_gdp {
                continue;
            }
            let prefix = format!("model.layers.{layer}");
            // concat rows: q | k | v | z | beta | alpha (each [rows, h])
            let mut concat: Vec<f32> = Vec::with_capacity(n_concat * h);
            for (name, rows) in [
                (format!("{prefix}.self_attn.q_proj.weight"), qd),
                (format!("{prefix}.self_attn.k_proj.weight"), kd),
                (format!("{prefix}.self_attn.v_proj.weight"), vd),
                (format!("{prefix}.ssm.gate_proj.weight"), nx.gdp_inner),
                (format!("{prefix}.ssm.beta.weight"), g * r),
                (format!("{prefix}.ssm.alpha.weight"), g),
            ] {
                let w = weight_f32(qw, &name);
                if w.len() != rows * h {
                    return Err(format!(
                        "gdp {name}: len {} != {}x{}",
                        w.len(),
                        rows,
                        h
                    ));
                }
                concat.extend_from_slice(&w);
            }
            let packed = crate::cutile_gpu_forward::CutileGpuModel::encode_q6k_padded(
                &concat, n_concat, h, h,
            )
            .map_err(|e| format!("gdp layer {layer} encode: {e:?}"))?;
            // fail-closed layout probes: reconstruct 8 sampled elements
            // straight from the packed bytes (a nibble/byte-layout bug
            // blows far past the step bound). Q6K_QK = 256: element
            // (blk=6, within=100) -> half=0, sub=3, l=4, group=6 -> scale
            // word 2 byte 2; ql byte 36 = word 14 byte 0 HIGH nibble; qh
            // byte 4 = word 38 byte 0 bits 6-7 (the ggml layout this
            // repo's dequantizer reads). #50 R7g: the probe rows FILTER
            // to the matrix — a shard's windowed concat has 9264 rows at
            // TP=2 and the mono-tuned rows (12345/17000) would index out
            // of bounds (the first gate run's find: index 12345*636+318,
            // len 9264*636 — the panic fired BEFORE the bridge line,
            // fail-closed).
            let kb = h / 256;
            let mut probes: Vec<usize> = [0usize, 7, 123, 4567, 9021, 12345, 17000]
                .into_iter()
                .filter(|&p| p < n_concat)
                .collect();
            if !probes.contains(&(n_concat - 1)) {
                probes.push(n_concat - 1);
            }
            for probe in &probes {
                let base = probe * kb * 53 + 6 * 53;
                let d_f32 = f32::from_bits(packed[base]);
                let sc = (((packed[base + 2] >> 16) & 0xFF) as i32 - 128) as f32;
                let q_lo = ((packed[base + 14] >> 4) & 0xF) as i32;
                let q_hi = ((packed[base + 38] >> 6) & 0x3) as i32;
                let q = q_lo | (q_hi << 4);
                let w_recon = (q - 32) as f32 * d_f32 * sc;
                let w_src = concat[probe * h + 6 * 256 + 100];
                let step = d_f32 * sc;
                if (w_recon - w_src).abs() > step + 1e-9 {
                    return Err(format!(
                        "gdp layer {layer} row {probe} layout probe: recon {w_recon} vs src {w_src} (step {step})"
                    ));
                }
            }
            let blob: Arc<Tensor<u32>> = api::copy_host_vec_to_device(&Arc::new(packed))
                .sync_on(stream)
                .map_err(|e| format!("gdp blob upload: {e}"))?
                .into();
            // o_proj [h, o_k]: the GLOBAL inner width on a shard
            // (replicated full-width; the gather lands the full window
            // read before it), the local == global inner on mono.
            let o_k = match dims {
                Some(d) => d.gdp_groups * d.gdp_vpw,
                None => nx.gdp_inner,
            };
            let o_w = weight_f32(qw, &format!("{prefix}.self_attn.o_proj.weight"));
            if o_w.len() != h * o_k {
                return Err(format!("gdp o_proj: len {} != {}x{}", o_w.len(), h, o_k));
            }
            let o_packed = crate::cutile_gpu_forward::CutileGpuModel::encode_q6k_padded(
                &o_w, h, o_k, o_k,
            )
            .map_err(|e| format!("gdp layer {layer} o encode: {e:?}"))?;
            let o_proj: Arc<Tensor<u32>> = api::copy_host_vec_to_device(&Arc::new(o_packed))
                .sync_on(stream)
                .map_err(|e| format!("gdp o upload: {e}"))?
                .into();
            // conv weights: the GGUF's [ks, channels] buffer is
            // channels-major with ks contiguous (the CPU reads
            // conv_w[ch*ks + ki]); gdp_conv wants [ks, channels]
            // row-major -- transpose at init.
            let cw = weight_f32(qw, &format!("{prefix}.ssm.conv1d.weight"));
            if cw.len() != ks * channels {
                return Err(format!("gdp conv1d: len {}", cw.len()));
            }
            let mut w_t = vec![0.0f32; ks * channels];
            for ki in 0..ks {
                for ch in 0..channels {
                    w_t[ki * channels + ch] = cw[ch * ks + ki];
                }
            }
            let conv_w_t: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&Arc::new(w_t))
                .sync_on(stream)
                .map_err(|e| format!("gdp conv upload: {e}"))?
                .into();
            let up = |v: Vec<f32>| -> Result<Arc<Tensor<f32>>, String> {
                api::copy_host_vec_to_device(&Arc::new(v))
                    .sync_on(stream)
                    .map_err(|e| format!("gdp aux upload: {e}"))
                    .map(|t| t.into())
            };
            let ssm_norm_full = weight_f32(qw, &format!("{prefix}.ssm.norm.weight"));
            if ssm_norm_full.len() % (nx.gdp_inner / g) != 0 {
                return Err(format!(
                    "gdp ssm.norm: len {} not a multiple of vpw",
                    ssm_norm_full.len()
                ));
            }
            // #50 R7g (composed): ssm_norm REPLICATES full-width; the
            // device norm kernel indexes LOCALLY (gi) -- upload EXACTLY
            // the rank's GLOBAL-indexed window rows [gdp_lo, gdp_lo+g)
            // so local gi reads the global row (a suffix slice would
            // carry the trailing ranks' rows past the window -- never
            // read, but the exact-window upload keeps the device tensor
            // the size the kernel walks).
            let ssm_norm: Vec<f32> = match dims {
                Some(d) => {
                    let vpw = nx.gdp_inner / g;
                    let lo = d.gdp_lo * vpw;
                    let hi = (d.gdp_lo + d.gdp_len) * vpw;
                    if hi > ssm_norm_full.len() {
                        return Err(format!(
                            "gdp ssm.norm window [{lo},{hi}) exceeds the replicated len {}",
                            ssm_norm_full.len()
                        ));
                    }
                    ssm_norm_full[lo..hi].to_vec()
                }
                None => ssm_norm_full,
            };
            let ssm_norm = up(ssm_norm)?;
            let dt_b = up(weight_f32(qw, &format!("{prefix}.ssm.dt_proj.bias")))?;
            let a_log = up(weight_f32(qw, &format!("{prefix}.ssm.A_log.weight")))?;
            let state: Arc<Tensor<f32>> = api::zeros::<f32>(&[g * d * d])
                .sync_on(stream)
                .map_err(|e| format!("gdp state alloc: {e}"))?
                .into();
            let mk_pair = |cols: usize| -> Result<[[Arc<Tensor<f32>>; 2]; 1], String> {
                let a: Arc<Tensor<f32>> = api::zeros::<f32>(&[(ks - 1) * cols])
                    .sync_on(stream)
                    .map_err(|e| format!("gdp hist alloc: {e}"))?
                    .into();
                let b: Arc<Tensor<f32>> = api::zeros::<f32>(&[(ks - 1) * cols])
                    .sync_on(stream)
                    .map_err(|e| format!("gdp hist alloc: {e}"))?
                    .into();
                Ok([[a, b]])
            };
            let hist_q = mk_pair(qd)?;
            let hist_k = mk_pair(kd)?;
            let hist_v = mk_pair(vd)?;
            drop(concat);
            out.push(NemoGdpLayer {
                blob,
                o_proj,
                o_k,
                conv_w_t,
                ssm_norm,
                dt_b,
                a_log,
                state,
                hist_q,
                hist_k,
                hist_v,
                hist_cur: std::cell::Cell::new(0),
            });
        }
        Ok(out)
    }

    /// #50 rung 4: the lm_head blob — Q8_0 → Q6K requant of the
    /// [vocab, h] matrix (the qwen4 stage-1 double-quantization
    /// precedent; the ppl gate carries the quant class). CHUNK-rows at
    /// a time keeps the host transient ~200 MB. Fail-closed layout
    /// probes on every chunk (the gdp discipline: 3 sampled elements
    /// reconstructed straight from the packed bytes must match the f32
    /// source within the Q6K step — a nibble/byte-layout bug blows far
    /// past the bound).
    ///
    /// #50 R7g (composed): a shard's lm_head is the VOCAB WINDOW
    /// [vocab_loc, h] (vocab-parallel) — the blob builds at the window
    /// and the consult's `vocab` param carries it (the caller gathers).
    fn build_lm_head_blob(
        qw: &QuantizedWeights,
        cfg: &ModelConfig,
        stream: &Arc<Stream>,
        dims: Option<&crate::tp::NemoTpDims>,
    ) -> Result<Arc<Tensor<u32>>, String> {
        use crate::nemochonk::weight_f32;
        let h = cfg.hidden_size;
        let n = match dims {
            Some(d) => d.base.vocab_loc,
            None => cfg.vocab_size,
        };
        let w = weight_f32(qw, "lm_head.weight");
        if w.len() != n * h {
            return Err(format!("lm_head: len {} != {n}x{h}", w.len()));
        }
        let kb = h / 256; // Q6K_QK
        let total = n * kb * 53; // Q6K_PACKED_U32S
        let blob: Arc<Tensor<u32>> = api::zeros::<u32>(&[total])
            .sync_on(stream)
            .map_err(|e| format!("lm_head blob alloc: {e}"))?
            .into();
        const CHUNK: usize = 16384;
        for off in (0..n).step_by(CHUNK) {
            let rows = CHUNK.min(n - off);
            let packed = crate::cutile_gpu_forward::CutileGpuModel::encode_q6k_padded(
                &w[off * h..(off + rows) * h],
                rows,
                h,
                h,
            )
            .map_err(|e| format!("lm_head encode rows {off}: {e:?}"))?;
            for probe in [0usize, rows / 2, rows - 1] {
                let base = probe * kb * 53 + 6 * 53;
                let d_f32 = f32::from_bits(packed[base]);
                let sc = (((packed[base + 2] >> 16) & 0xFF) as i32 - 128) as f32;
                let q_lo = ((packed[base + 14] >> 4) & 0xF) as i32;
                let q_hi = ((packed[base + 38] >> 6) & 0x3) as i32;
                let q = q_lo | (q_hi << 4);
                let w_recon = (q - 32) as f32 * d_f32 * sc;
                let w_src = w[(off + probe) * h + 6 * 256 + 100];
                let step = d_f32 * sc;
                if (w_recon - w_src).abs() > step + 1e-9 {
                    return Err(format!(
                        "lm_head row {} layout probe: recon {w_recon} vs src {w_src} (step {step})",
                        off + probe
                    ));
                }
            }
            unsafe {
                cuda_core::memcpy_htod_async::<u32>(
                    blob.device_pointer().cu_deviceptr() + ((off * kb * 53 * 4) as u64),
                    packed.as_ptr(),
                    packed.len(),
                    stream,
                )
                .map_err(|e| format!("lm_head chunk upload: {e}"))?;
            }
        }
        // the async chunk chain completes before any consult reads it
        stream
            .synchronize()
            .map_err(|e| format!("lm_head upload sync: {e}"))?;
        Ok(blob)
    }

    /// #50 rung 4 class 2: the MoE-host blobs per MoE layer. The pre
    /// concat [gate | latent_down] is ONE encode (both read the shortcut
    /// stream); the post chain is shared_up / shared_down / latent_up.
    /// Fail-closed layout probes on every blob (the gdp discipline).
    fn build_moe_host_layers(
        qw: &QuantizedWeights,
        cfg: &ModelConfig,
        nx: &NemoChonkExtras,
        stream: &Arc<Stream>,
    ) -> Result<Vec<NemoMoeHostLayer>, String> {
        use crate::nemochonk::weight_f32;
        let h = cfg.hidden_size;
        let e = nx.n_experts;
        let latent = nx.moe_latent;
        let mut out = Vec::new();
        for layer in 0..cfg.num_layers {
            let f = *nx.ffn_exp_len.get(layer).unwrap_or(&0);
            if f == 0 {
                continue;
            }
            let prefix = format!("model.layers.{layer}");
            // pre concat: gate [e, h] | latent_down [latent, h]
            let mut concat: Vec<f32> = Vec::with_capacity((e + latent) * h);
            for (name, rows) in [
                (format!("{prefix}.mlp.gate.weight"), e),
                (format!("{prefix}.mlp.latent_down.weight"), latent),
            ] {
                let w = weight_f32(qw, &name);
                if w.len() != rows * h {
                    return Err(format!("moe-host {name}: len {} != {rows}x{h}", w.len()));
                }
                concat.extend_from_slice(&w);
            }
            let kb_pre = h / 256;
            let packed = crate::cutile_gpu_forward::CutileGpuModel::encode_q6k_padded(
                &concat,
                e + latent,
                h,
                h,
            )
            .map_err(|err| format!("moe-host layer {layer} pre encode: {err:?}"))?;
            // #50 R7g: the probe rows FILTER to the matrix (the GDP
            // build's mono-tuned-row lesson — a smaller model or a
            // windowed build would index out of bounds).
            let mut pre_probes: Vec<usize> =
                [0usize, 1, 511, 512, 900].into_iter().filter(|&p| p < e + latent).collect();
            if !pre_probes.contains(&((e + latent) - 1)) {
                pre_probes.push((e + latent) - 1);
            }
            for row in &pre_probes {
                Self::q6k_layout_probe(&packed, &concat, kb_pre, *row, &format!("moe {layer} pre"))?;
            }
            let upload = |packed: Vec<u32>| -> Result<Arc<Tensor<u32>>, String> {
                api::copy_host_vec_to_device(&Arc::new(packed))
                    .sync_on(stream)
                    .map_err(|err| format!("moe-host upload: {err}"))
                    .map(|t| t.into())
            };
            let pre = upload(packed)?;
            // shared_up [f, h] / shared_down [h, f] / latent_up [h, latent]
            let mut build = |name: String, rows: usize, k: usize| -> Result<Arc<Tensor<u32>>, String> {
                let w = weight_f32(qw, &name);
                if w.len() != rows * k {
                    return Err(format!("moe-host {name}: len {} != {rows}x{k}", w.len()));
                }
                let packed =
                    crate::cutile_gpu_forward::CutileGpuModel::encode_q6k_padded(&w, rows, k, k)
                        .map_err(|err| format!("moe-host {name} encode: {err:?}"))?;
                let kb = k / 256;
                for row in [0usize, rows / 2, rows - 1] {
                    Self::q6k_layout_probe(&packed, &w, kb, row, &format!("moe {name}"))?;
                }
                upload(packed)
            };
            let shared_up = build(format!("{prefix}.mlp.shared_experts.up_proj.weight"), f, h)?;
            let shared_down =
                build(format!("{prefix}.mlp.shared_experts.down_proj.weight"), h, f)?;
            let latent_up = build(format!("{prefix}.mlp.latent_up.weight"), h, latent)?;
            out.push(NemoMoeHostLayer {
                pre,
                shared_up,
                shared_down,
                latent_up,
            });
        }
        Ok(out)
    }

    /// The fail-closed Q6K layout probe (the gdp round's discipline):
    /// reconstruct one sampled element straight from the packed bytes —
    /// a nibble/byte-layout bug blows far past the step bound. The
    /// sampled block is min(6, kb-1): latent_up's k=768 carries only
    /// THREE blocks (the gdp original sampled block 6 of 12 — the
    /// probe's own first catch, fail-closed at init).
    fn q6k_layout_probe(
        packed: &[u32],
        src: &[f32],
        kb: usize,
        row: usize,
        label: &str,
    ) -> Result<(), String> {
        let blk = 6.min(kb - 1);
        let base = row * kb * 53 + blk * 53;
        let d_f32 = f32::from_bits(packed[base]);
        let sc = (((packed[base + 2] >> 16) & 0xFF) as i32 - 128) as f32;
        let q_lo = ((packed[base + 14] >> 4) & 0xF) as i32;
        let q_hi = ((packed[base + 38] >> 6) & 0x3) as i32;
        let q = q_lo | (q_hi << 4);
        let w_recon = (q - 32) as f32 * d_f32 * sc;
        let w_src = src[row * kb * 256 + blk * 256 + 100];
        let step = d_f32 * sc;
        if (w_recon - w_src).abs() > step + 1e-9 {
            return Err(format!(
                "{label} row {row}: recon {w_recon} vs src {w_src} (step {step})"
            ));
        }
        Ok(())
    }

    /// #50 rung 4 class 3: the MQA projection blobs per attention
    /// layer — the [q | k | v | indexer_attn_k] concat (one GEMV from
    /// the block input), o_proj, and the engaged-only
    /// [indexer_attn_q_b | indexer_proj] concat. Fail-closed probes on
    /// every blob.
    ///
    /// #50 R7g (composed): the shard's q_proj is the rank's q-head
    /// WINDOW (the local nx carries the envelope — the concat rows
    /// follow), k/v/indexer replicate, and o_proj REPLICATES
    /// FULL-WIDTH at the GLOBAL q width (the composed gather lands the
    /// full attn_out before it) — `o_k` records the width the consult
    /// must pass.
    fn build_mqa_layers(
        qw: &QuantizedWeights,
        cfg: &ModelConfig,
        nx: &NemoChonkExtras,
        stream: &Arc<Stream>,
        dims: Option<&crate::tp::NemoTpDims>,
    ) -> Result<(Vec<NemoMqaLayer>, Vec<usize>), String> {
        use crate::nemochonk::weight_f32;
        let h = cfg.hidden_size;
        let qd = nx.mqa_heads * nx.mqa_head_dim;
        let hd = nx.mqa_head_dim;
        let idx_dim = nx.idx_head_dim;
        let mut out = Vec::new();
        let mut ids = Vec::new();
        for layer in 0..cfg.num_layers {
            let is_mqa = cfg
                .layer_kinds
                .as_ref()
                .map(|k| k[layer] != crate::config::LayerKind::DeltaNet)
                .unwrap_or(false);
            if !is_mqa {
                continue;
            }
            let prefix = format!("model.layers.{layer}");
            let mut concat: Vec<f32> = Vec::with_capacity((qd + 2 * hd + idx_dim) * h);
            for (name, rows) in [
                (format!("{prefix}.self_attn.q_proj.weight"), qd),
                (format!("{prefix}.self_attn.k_proj.weight"), hd),
                (format!("{prefix}.self_attn.v_proj.weight"), hd),
                (
                    format!("{prefix}.self_attn.indexer_attn_k.weight"),
                    idx_dim,
                ),
            ] {
                let w = weight_f32(qw, &name);
                if w.len() != rows * h {
                    return Err(format!("mqa {name}: len {} != {rows}x{h}", w.len()));
                }
                concat.extend_from_slice(&w);
            }
            let kb = h / 256;
            let packed = crate::cutile_gpu_forward::CutileGpuModel::encode_q6k_padded(
                &concat,
                qd + 2 * hd + idx_dim,
                h,
                h,
            )
            .map_err(|err| format!("mqa layer {layer} qkv encode: {err:?}"))?;
            let rows_total = qd + 2 * hd + idx_dim;
            for row in [0usize, qd, qd + hd, rows_total - 1] {
                Self::q6k_layout_probe(&packed, &concat, kb, row, &format!("mqa {layer} qkv"))?;
            }
            let upload = |packed: Vec<u32>| -> Result<Arc<Tensor<u32>>, String> {
                api::copy_host_vec_to_device(&Arc::new(packed))
                    .sync_on(stream)
                    .map_err(|err| format!("mqa upload: {err}"))
                    .map(|t| t.into())
            };
            let qkv = upload(packed)?;
            let mut build = |name: String, rows: usize, k: usize| -> Result<Arc<Tensor<u32>>, String> {
                let w = weight_f32(qw, &name);
                if w.len() != rows * k {
                    return Err(format!("mqa {name}: len {} != {rows}x{k}", w.len()));
                }
                let packed =
                    crate::cutile_gpu_forward::CutileGpuModel::encode_q6k_padded(&w, rows, k, k)
                        .map_err(|err| format!("mqa {name} encode: {err:?}"))?;
                let kb = k / 256;
                for row in [0usize, rows / 2, rows - 1] {
                    Self::q6k_layout_probe(&packed, &w, kb, row, &format!("mqa {name}"))?;
                }
                upload(packed)
            };
            // o_proj: the GLOBAL q width on a shard (replicated
            // full-width), the local qd on mono (== the global width).
            let o_k = match dims {
                Some(d) => d.mqa_global() * hd,
                None => qd,
            };
            let o = build(format!("{prefix}.self_attn.o_proj.weight"), h, o_k)?;
            // the engaged-only indexer_attn_q_b (reads the LN'd input —
            // NOT concat-able with indexer_proj, which reads the raw x
            // and stays CPU at 4 rows: engaged-only, µs-scale)
            let iq = build(
                format!("{prefix}.self_attn.indexer_attn_q_b.weight"),
                nx.idx_heads * idx_dim,
                h,
            )?;
            out.push(NemoMqaLayer { qkv, o, o_k, iq });
            ids.push(layer);
        }
        Ok((out, ids))
    }

    /// #50 rung 4 class 4: the dense-FFN blobs per dense block —
    /// up [f, h] and down [h, f]. Fail-closed probes on every blob.
    fn build_dense_layers(
        qw: &QuantizedWeights,
        cfg: &ModelConfig,
        nx: &NemoChonkExtras,
        stream: &Arc<Stream>,
    ) -> Result<(Vec<NemoDenseLayer>, Vec<usize>), String> {
        use crate::nemochonk::weight_f32;
        let h = cfg.hidden_size;
        let mut out = Vec::new();
        let mut ids = Vec::new();
        for layer in 0..cfg.num_layers {
            let f = *nx.ffn_len.get(layer).unwrap_or(&0);
            if f == 0 {
                continue;
            }
            let prefix = format!("model.layers.{layer}");
            let mut build = |name: String, rows: usize, k: usize| -> Result<Arc<Tensor<u32>>, String> {
                let w = weight_f32(qw, &name);
                if w.len() != rows * k {
                    return Err(format!("dense {name}: len {} != {rows}x{k}", w.len()));
                }
                let packed =
                    crate::cutile_gpu_forward::CutileGpuModel::encode_q6k_padded(&w, rows, k, k)
                        .map_err(|err| format!("dense {name} encode: {err:?}"))?;
                let kb = k / 256;
                for row in [0usize, rows / 2, rows - 1] {
                    Self::q6k_layout_probe(&packed, &w, kb, row, &format!("dense {name}"))?;
                }
                api::copy_host_vec_to_device(&Arc::new(packed))
                    .sync_on(stream)
                    .map_err(|err| format!("dense upload: {err}"))
                    .map(|t| t.into())
            };
            let up = build(format!("{prefix}.mlp.up_proj.weight"), f, h)?;
            let down = build(format!("{prefix}.mlp.down_proj.weight"), h, f)?;
            out.push(NemoDenseLayer { up, down });
            ids.push(layer);
        }
        Ok((out, ids))
    }

    pub fn stream(&self) -> &Arc<Stream> {
        &self.stream
    }

    /// The GDP window core (#50 R7g split out of `gdp_sublayer_gpu` so
    /// the composed arm can consult it WITHOUT the o_proj — the composed
    /// gather intervenes): the state epoch + the concat GEMV + conv +
    /// norms + recurrence + the z-gate/RMSNorm chain, returning the
    /// DEVICE `normed` buffer ([m, gdp_inner_LOCAL] — the rank's window
    /// read). Steps 1-6 of the mono consult verbatim; m==1 only.
    #[allow(clippy::too_many_arguments)]
    fn gdp_window_dev(
        &self,
        layer: usize,
        dn_idx: usize,
        x: &[f32],
        m: usize,
        nx: &NemoChonkExtras,
        dn_state: &mut crate::deltanet_state::DeltaNetState,
    ) -> Option<Arc<Tensor<f32>>> {
        if self.gdp_layers.is_empty() || self.q6k.is_none() {
            return None;
        }
        let max_m = std::env::var("TEMPURA_NEMO_GDP_MAX_M")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1);
        if m > max_m || m == 0 {
            return None;
        }
        // The BLOCK INPUT width is the FULL hidden — NOT the window's
        // groups*state (that identity (h == groups*state) holds only on
        // mono; a shard's group window halves nx.gdp_groups and the
        // derivation fed the concat GEMV HALF the input, every dot
        // product truncated, a deterministic ~10x nll — the bisect's
        // find at CHUNKS=1: GDP-off 378.65 vs GDP-on 4206.94). The
        // blob was BUILT at cfg.hidden_size; the consult must agree.
        let h = x.len() / m;
        if h % 256 != 0 {
            return None;
        }
        let g = nx.gdp_groups;
        let d = nx.gdp_state;
        let r = nx.gdp_householder;
        let vpw = nx.gdp_inner / g;
        let ks = nx.gdp_conv;
        let qd = g * d;
        let kd = g * d * r;
        let vd = g * vpw * r;
        let channels = g * (d + r * (d + vpw));
        let n_concat = qd + kd + vd + nx.gdp_inner + g * r + g;

        // -- the state epoch: session token + host_dirty upload --------
        // (ptr, generation): the generation kills the ABA case where a
        // fresh session's dn_state lands at a freed session's address
        let token = (dn_state as *const _ as usize) ^ (dn_state.generation as usize).wrapping_mul(0x9E3779B97F4A7C15);
        if token != self.gdp_session.get() {
            // a new session's dn_state: the old device state is abandoned
            // (single-session v1 -- the eval drops per-chunk sessions)
            self.gdp_session.set(token);
            self.gdp_host_dirty.set(true);
            self.gdp_dev_dirty.set(false);
            for L in &self.gdp_layers {
                L.hist_cur.set(0);
            }
        }
        if self.gdp_host_dirty.get() {
            let hist_rows = 3usize;
            for (li, L) in self.gdp_layers.iter().enumerate() {
                let st = dn_state.state(li);
                unsafe {
                    cuda_core::memcpy_htod_async::<f32>(
                        L.state.device_pointer().cu_deviceptr(),
                        st.as_ptr(),
                        st.len(),
                        &self.stream,
                    )
                    .expect("gdp state H2D");
                }
                let cs = dn_state.conv_state(li);
                if cs.len() == hist_rows * channels {
                    // stage the strided host rows into per-part contiguous vecs
                    let cur = L.hist_cur.get();
                    for (hist_pair, cols, off) in [
                        (&L.hist_q, qd, 0usize),
                        (&L.hist_k, kd, qd),
                        (&L.hist_v, vd, qd + kd),
                    ] {
                        let mut staged = vec![0.0f32; hist_rows * cols];
                        for r in 0..hist_rows {
                            staged[r * cols..(r + 1) * cols]
                                .copy_from_slice(&cs[r * channels + off..r * channels + off + cols]);
                        }
                        unsafe {
                            cuda_core::memcpy_htod_async::<f32>(
                                hist_pair[0][cur].device_pointer().cu_deviceptr(),
                                staged.as_ptr(),
                                staged.len(),
                                &self.stream,
                            )
                            .expect("gdp hist H2D");
                        }
                    }
                } else {
                    // a fresh session's conv_state is short/empty: the
                    // buffers stay zeroed (the conv history re-warms)
                }
            }
            // pageable sources: sync before the host state may be touched
            unsafe { self.stream.synchronize().expect("gdp upload sync") };
            self.gdp_host_dirty.set(false);
        }

        let hist_rows = ks - 1;
        let m_pad = 1usize; // m==1 (the max_m gate is 1; larger m is a follow-up)
        let C = 128usize;
        let scale = 1.0f32 / (d as f32).sqrt();
        let stream = &self.stream;

        // -- pinned x crossing + the persistent x_dev ------------------
        let x_dev = {
            let mut slot = self.x_dev.borrow_mut();
            if slot.as_ref().map(|t| t.size() < h).unwrap_or(true) {
                *slot = Some(
                    api::zeros::<f32>(&[h])
                        .sync_on(stream)
                        .expect("gdp x_dev alloc")
                        .into(),
                );
            }
            slot.as_ref().unwrap().clone()
        };
        {
            let mut px = self.pinned_gdp_x.borrow_mut();
            if px.as_ref().map(|b| b.len() < h).unwrap_or(true) {
                *px = Some(
                    cuda_core::PinnedHostBuffer::zeroed(&self.ctx, h)
                        .expect("gdp pinned x"),
                );
            }
            let buf = px.as_mut().unwrap();
            buf.as_mut_slice()[..h].copy_from_slice(&x[..h]);
            unsafe {
                cuda_core::memcpy_htod_async::<f32>(
                    x_dev.device_pointer().cu_deviceptr(),
                    buf.as_ptr(),
                    h,
                    stream,
                )
                .expect("gdp x H2D");
            }
        }

        let gd = self.gdp.borrow_mut();
        let mut gdg = gd;
        let L = &self.gdp_layers[dn_idx];
        debug_assert!(dn_idx < self.gdp_layers.len());
        // FAIL-CLOSED IN RELEASE TOO: the blob was BUILT at the hidden
        // width (cfg.hidden_size); a geometry mismatch here means the
        // kpar would read the wrong block count — the vacuous class the
        // windowed-shard h-derivation bug produced before this check.
        if L.blob.size() != n_concat * (h / 256) * 53 {
            return None;
        }

        // -- 1. the concat GEMV (kpar8_db: the 203 GB/s class) ----------
        let k_blocks = h / 256; // Q6K_QK
        let proj_out_arc = gdg.proj_out_arc(stream, n_concat).expect("proj_out");
        {
            let out_v = unsafe {
                Tensor::<f32>::borrow_raw_parts(
                    proj_out_arc.device_pointer().cu_deviceptr(),
                    proj_out_arc.context().clone(),
                    vec![n_concat as i32],
                    vec![1],
                )
            };
            unsafe {
                self.q6k
                    .as_ref()
                    .unwrap()
                    .submit_kpar_d2d_into_on(
                        &x_dev,
                        &L.blob,
                        out_v,
                        n_concat,
                        k_blocks,
                        stream.cu_stream(),
                    )
                    .expect("gdp concat kpar");
            }
        }

        // -- the proj_out slice views (q/k/v/z/beta/alpha) -------------
        let slice = |off: usize, len: usize| -> Tensor<f32> {
            unsafe {
                Tensor::<f32>::borrow_raw_parts(
                    proj_out_arc.device_pointer().cu_deviceptr() + (off * 4) as u64,
                    proj_out_arc.context().clone(),
                    vec![len as i32],
                    vec![1],
                )
            }
        };
        let q_src = slice(0, qd);
        let k_src = slice(qd, kd);
        let v_src = slice(qd + kd, vd);
        let z_src = slice(qd + kd + vd, nx.gdp_inner);
        let beta_src = slice(qd + kd + vd + nx.gdp_inner, g * r);
        let alpha_src = slice(qd + kd + vd + nx.gdp_inner + g * r, g);

        // -- 2-3. conv (silu at store) + the hist roll (ping-pong) -----
        let cur = L.hist_cur.get();
        let parts: [(usize, usize, &[[Arc<Tensor<f32>>; 2]; 1]); 3] = [
            (0usize, qd, &L.hist_q),
            (qd, kd, &L.hist_k),
            (qd + kd, vd, &L.hist_v),
        ];
        for (pi, &(off, pc, hist_pair)) in parts.iter().enumerate() {
            let src_v = Arc::new(slice(off, pc));
            let hist_in = hist_pair[0][cur].clone();
            let hist_out = hist_pair[0][1 - cur].clone();
            let conv_out = match pi {
                0 => gdg.conv_q(stream, m * pc).expect("conv_q"),
                1 => gdg.conv_k(stream, m * pc).expect("conv_k"),
                _ => gdg.conv_v(stream, m * pc).expect("conv_v"),
            };
            gdg.conv_part(
                stream,
                conv_out,
                &src_v,
                &L.conv_w_t,
                &hist_in,
                m,
                pc,
                C,
                channels,
                off,
                hist_rows,
                ks,
            )
            .expect("gdp conv");
            let hist_out_v = unsafe {
                Tensor::<f32>::borrow_raw_parts(
                    hist_out.device_pointer().cu_deviceptr(),
                    hist_out.context().clone(),
                    vec![(hist_rows * pc) as i32],
                    vec![1],
                )
            };
            gdg.hist_update_part(
                stream,
                hist_out_v,
                &src_v,
                &hist_in,
                m,
                pc,
                C,
                hist_rows,
            )
            .expect("gdp hist");
        }
        L.hist_cur.set(1 - cur);

        // -- 4. the L2 norms (q: steps=1, k: steps=r) ------------------
        {
            let conv_q_arc = gdg.conv_q_arc(stream, m * qd).expect("conv_q arc");
            let q_n = gdg.q_n(stream, m * qd).expect("q_n");
            gdg.l2norm(
                stream,
                q_n,
                &conv_q_arc,
                1e-6,
                m,
                g,
                1,
                qd,
                0,
                d,
            )
            .expect("gdp l2norm q");
        }
        {
            let conv_k_arc = gdg.conv_k_arc(stream, m * kd).expect("conv_k arc");
            let k_n = gdg.k_n(stream, m * kd).expect("k_n");
            gdg.l2norm(
                stream,
                k_n,
                &conv_k_arc,
                1e-6,
                m,
                g,
                r,
                kd,
                qd,
                d,
            )
            .expect("gdp l2norm k");
        }

        // -- 5. the Householder recurrence -----------------------------
        let conv_v_arc = gdg.conv_v_arc(stream, m * vd).expect("conv_v arc");
        let q_n_arc = gdg.q_n_arc(stream, m * qd).expect("q_n arc");
        let k_n_arc = gdg.k_n_arc(stream, m * kd).expect("k_n arc");
        let out_t = gdg.out_t(stream, g * d * m_pad).expect("out_t");
        {
            let state_v = unsafe {
                Tensor::<f32>::borrow_raw_parts(
                    L.state.device_pointer().cu_deviceptr(),
                    L.state.context().clone(),
                    vec![(g * d * d) as i32],
                    vec![1],
                )
            };
            gdg.recurrent(
                stream,
                state_v,
                out_t,
                &q_n_arc,
                &k_n_arc,
                &conv_v_arc,
                &Arc::new(alpha_src),
                &Arc::new(beta_src),
                &L.dt_b,
                &L.a_log,
                m,
                g,
                r,
                d,
                vpw,
                m_pad,
                scale,
            )
            .expect("gdp recurrent");
        }

        // -- 6. the z-gate + per-group RMSNorm -------------------------
        let out_t_arc = gdg.out_t_arc(stream, g * d * m_pad).expect("out_t arc");
        let normed_arc = gdg.normed_arc(stream, nx.gdp_inner).expect("normed");
        {
            let normed_v = unsafe {
                Tensor::<f32>::borrow_raw_parts(
                    normed_arc.device_pointer().cu_deviceptr(),
                    normed_arc.context().clone(),
                    vec![nx.gdp_inner as i32],
                    vec![1],
                )
            };
            gdg.norm_z(
                stream,
                normed_v,
                &out_t_arc,
                &Arc::new(z_src),
                &L.ssm_norm,
                nx.rms_eps,
                m,
                g,
                d,
                vpw,
                m_pad,
            )
            .expect("gdp norm_z");
        }
        Some(normed_arc)
    }

    /// The GDP decode sublayer on device (#50 rung 3 rung 1). m==1 only
    /// (TEMPURA_NEMO_GDP_MAX_M, default 1); m>1 falls back to the CPU
    /// path (the m-gate keeps prefill on the rung-1 forward). The state
    /// epoch: the first decode after a CPU forward uploads the state +
    /// conv history; the CPU prefill consults [`Self::gdp_sync_back`]
    /// first. Returns None when the arm is off/refuses the shape.
    /// #50 R7g: the window core ([`Self::gdp_window_dev`]) + the
    /// o_proj GEMV straight off the DEVICE normed buffer (no crossing
    /// between — mono's shape).
    #[allow(clippy::too_many_arguments)]
    pub fn gdp_sublayer_gpu(
        &self,
        layer: usize,
        dn_idx: usize,
        x: &[f32],
        m: usize,
        nx: &NemoChonkExtras,
        dn_state: &mut crate::deltanet_state::DeltaNetState,
    ) -> Option<Vec<f32>> {
        let t0 = std::time::Instant::now();
        let h = nx.gdp_groups * nx.gdp_state;
        let normed_arc = self.gdp_window_dev(layer, dn_idx, x, m, nx, dn_state)?;
        let stream = &self.stream;
        let L = &self.gdp_layers[dn_idx];

        // -- 7. the o_proj GEMV ----------------------------------------
        let o_out = {
            let mut slot = self.o_out.borrow_mut();
            if slot.as_ref().map(|t| t.size() < h).unwrap_or(true) {
                *slot = Some(
                    api::zeros::<f32>(&[h])
                        .sync_on(stream)
                        .expect("gdp o_out alloc")
                        .into(),
                );
            }
            slot.as_ref().unwrap().clone()
        };
        {
            let out_v = unsafe {
                Tensor::<f32>::borrow_raw_parts(
                    o_out.device_pointer().cu_deviceptr(),
                    o_out.context().clone(),
                    vec![h as i32],
                    vec![1],
                )
            };
            unsafe {
                self.q6k
                    .as_ref()
                    .unwrap()
                    .submit_kpar_d2d_into_on(
                        &normed_arc,
                        &L.o_proj,
                        out_v,
                        h,
                        L.o_k / 256, // Q6K_QK
                        stream.cu_stream(),
                    )
                    .expect("gdp o_proj kpar");
            }
        }

        // -- 8. the D2H crossing (one sync per GDP block) --------------
        let out_vec = {
            let mut po = self.pinned_gdp_out.borrow_mut();
            if po.as_ref().map(|b| b.len() < h).unwrap_or(true) {
                *po = Some(
                    cuda_core::PinnedHostBuffer::zeroed(&self.ctx, h)
                        .expect("gdp pinned out"),
                );
            }
            let buf = po.as_mut().unwrap();
            unsafe {
                cuda_core::memcpy_dtoh_async::<f32>(
                    buf.as_mut_ptr(),
                    o_out.device_pointer().cu_deviceptr(),
                    h,
                    stream,
                )
                .expect("gdp out D2H");
                stream.synchronize().expect("gdp out sync");
            }
            buf.as_slice()[..h].to_vec()
        };
        self.gdp_dev_dirty.set(true);
        self.gdp_micros
            .set(self.gdp_micros.get() + t0.elapsed().as_micros() as u64);
        self.gdp_steps.set(self.gdp_steps.get() + 1);
        Some(out_vec)
    }

    /// #50 R7g (composed-GPU arm): the GDP WINDOW consult — the core
    /// chain over the rank's group window, D2H'd at the z-gated +
    /// ssm-normed read ([m, gdp_inner_LOCAL]) for the composed
    /// forward's gather. The full-width o_proj runs SEPARATELY after
    /// the gather ([`Self::gdp_o_gpu`]) — the gather intervenes in the
    /// composed arm, so mono's in-consult o_proj cannot run here. The
    /// ssm_norm slice was global-index shifted at BUILD (the composed
    /// forward's ssm_norm delta), so the device norm's local gi reads
    /// the global row.
    #[allow(clippy::too_many_arguments)]
    pub fn gdp_window_gpu(
        &self,
        layer: usize,
        dn_idx: usize,
        x: &[f32],
        m: usize,
        nx: &NemoChonkExtras,
        dn_state: &mut crate::deltanet_state::DeltaNetState,
    ) -> Option<Vec<f32>> {
        let t0 = std::time::Instant::now();
        let normed_arc = self.gdp_window_dev(layer, dn_idx, x, m, nx, dn_state)?;
        let stream = &self.stream;
        let inner = nx.gdp_inner;
        let host = {
            let mut po = self.pinned_gdp_out.borrow_mut();
            if po.as_ref().map(|b| b.len() < inner).unwrap_or(true) {
                *po = Some(
                    cuda_core::PinnedHostBuffer::zeroed(&self.ctx, inner)
                        .expect("gdp pinned out"),
                );
            }
            let buf = po.as_mut().unwrap();
            unsafe {
                cuda_core::memcpy_dtoh_async::<f32>(
                    buf.as_mut_ptr(),
                    normed_arc.device_pointer().cu_deviceptr(),
                    inner,
                    stream,
                )
                .expect("gdp window D2H");
                stream.synchronize().expect("gdp window sync");
            }
            buf.as_slice()[..inner].to_vec()
        };
        self.gdp_dev_dirty.set(true);
        self.gdp_micros
            .set(self.gdp_micros.get() + t0.elapsed().as_micros() as u64);
        self.gdp_steps.set(self.gdp_steps.get() + 1);
        Some(host)
    }

    /// #50 R7g (composed-GPU arm): the GDP o_proj GEMV over the
    /// GATHERED full window read ([m, inner_GLOBAL]) — the replicated
    /// full-width blob (built at `o_k`) through the same kpar8_db
    /// class as mono's in-consult o_proj. Per-row n-slice exact: the
    /// gathered read is bit-identical to mono's normed buffer (every
    /// rank's window cells are mono's corresponding cells), so the
    /// GEMV bits match mono-GPU's. m==1 only; TEMPURA_NO_GDP_GPU
    /// bisects the whole GDP arm.
    pub fn gdp_o_gpu(
        &self,
        dn_idx: usize,
        full: &[f32],
        m: usize,
        h: usize,
    ) -> Option<Vec<f32>> {
        if std::env::var("TEMPURA_NO_GDP_GPU").is_ok() || m != 1 {
            return None;
        }
        let L = self.gdp_layers.get(dn_idx)?;
        let q6k = self.q6k.as_ref()?;
        let k = L.o_k;
        if k % 256 != 0 || full.len() != m * k {
            return None;
        }
        let t0 = std::time::Instant::now();
        let stream = &self.stream;
        // the input cell: sized k (>= any window width seen so far)
        let x_dev = {
            let mut slot = self.x_dev.borrow_mut();
            if slot.as_ref().map(|t| t.size() < k).unwrap_or(true) {
                *slot = Some(
                    api::zeros::<f32>(&[k])
                        .sync_on(stream)
                        .expect("gdp o x alloc")
                        .into(),
                );
            }
            slot.as_ref().unwrap().clone()
        };
        {
            let mut px = self.pinned_gdp_x.borrow_mut();
            if px.as_ref().map(|b| b.len() < k).unwrap_or(true) {
                *px = Some(
                    cuda_core::PinnedHostBuffer::zeroed(&self.ctx, k)
                        .expect("gdp pinned x"),
                );
            }
            let buf = px.as_mut().unwrap();
            buf.as_mut_slice()[..k].copy_from_slice(&full[..k]);
            unsafe {
                cuda_core::memcpy_htod_async::<f32>(
                    x_dev.device_pointer().cu_deviceptr(),
                    buf.as_ptr(),
                    k,
                    stream,
                )
                .expect("gdp o x H2D");
            }
        }
        let x_v: Arc<Tensor<f32>> = Arc::new(unsafe {
            Tensor::<f32>::borrow_raw_parts(
                x_dev.device_pointer().cu_deviceptr(),
                x_dev.context().clone(),
                vec![k as i32],
                vec![1],
            )
        });
        let o_out = {
            let mut slot = self.o_out.borrow_mut();
            if slot.as_ref().map(|t| t.size() < h).unwrap_or(true) {
                *slot = Some(
                    api::zeros::<f32>(&[h])
                        .sync_on(stream)
                        .expect("gdp o_out alloc")
                        .into(),
                );
            }
            slot.as_ref().unwrap().clone()
        };
        {
            let out_v = unsafe {
                Tensor::<f32>::borrow_raw_parts(
                    o_out.device_pointer().cu_deviceptr(),
                    o_out.context().clone(),
                    vec![h as i32],
                    vec![1],
                )
            };
            unsafe {
                q6k.submit_kpar_d2d_into_on(&x_v, &L.o_proj, out_v, h, k / 256, stream.cu_stream())
                    .expect("gdp o kpar");
            }
        }
        let out_vec = {
            let mut po = self.pinned_gdp_out.borrow_mut();
            if po.as_ref().map(|b| b.len() < h).unwrap_or(true) {
                *po = Some(
                    cuda_core::PinnedHostBuffer::zeroed(&self.ctx, h)
                        .expect("gdp pinned out"),
                );
            }
            let buf = po.as_mut().unwrap();
            unsafe {
                cuda_core::memcpy_dtoh_async::<f32>(
                    buf.as_mut_ptr(),
                    o_out.device_pointer().cu_deviceptr(),
                    h,
                    stream,
                )
                .expect("gdp o D2H");
                stream.synchronize().expect("gdp o sync");
            }
            buf.as_slice()[..h].to_vec()
        };
        // the o_proj tail rides the GDP arm's timing bucket; the STEP
        // count stays with the window consult (one sublayer, two calls)
        self.gdp_micros
            .set(self.gdp_micros.get() + t0.elapsed().as_micros() as u64);
        Some(out_vec)
    }

    /// The GDP state sync-back: before a CPU forward (m>1) runs on a
    /// session whose device state is authoritative, D2H the state +
    /// conv history into `dn_state`. The CPU gdp_sublayer calls this on
    /// its fallback path.
    pub fn gdp_sync_back(
        &self,
        dn_state: &mut crate::deltanet_state::DeltaNetState,
        nx: &NemoChonkExtras,
    ) {
        if self.gdp_layers.is_empty() || !self.gdp_dev_dirty.get() {
            return;
        }
        let g = nx.gdp_groups;
        let d = nx.gdp_state;
        let r = nx.gdp_householder;
        let vpw = nx.gdp_inner / g;
        let qd = g * d;
        let kd = g * d * r;
        let vd = g * vpw * r;
        let channels = g * (d + r * (d + vpw));
        let token = (dn_state as *const _ as usize) ^ (dn_state.generation as usize).wrapping_mul(0x9E3779B97F4A7C15);
        if token != self.gdp_session.get() {
            // a different session owns the device state; nothing to sync
            // back (the old session was abandoned at the token change)
            return;
        }
        unsafe { self.stream.synchronize().expect("gdp sync-back stream") };
        let hist_rows = 3usize;
        for (li, L) in self.gdp_layers.iter().enumerate() {
            let st = dn_state.state_mut(li);
            unsafe {
                cuda_core::memcpy_dtoh_async::<f32>(
                    st.as_mut_ptr(),
                    L.state.device_pointer().cu_deviceptr(),
                    st.len(),
                    &self.stream,
                )
                .expect("gdp state D2H");
            }
            let cs_len = {
                let cs = dn_state.conv_state_mut(li);
                cs.len()
            };
            if cs_len == hist_rows * channels {
                let cur = L.hist_cur.get();
                for (hist_pair, cols, off) in [
                    (&L.hist_q, qd, 0usize),
                    (&L.hist_k, kd, qd),
                    (&L.hist_v, vd, qd + kd),
                ] {
                    let mut staged = vec![0.0f32; hist_rows * cols];
                    unsafe {
                        cuda_core::memcpy_dtoh_async::<f32>(
                            staged.as_mut_ptr(),
                            hist_pair[0][cur].device_pointer().cu_deviceptr(),
                            staged.len(),
                            &self.stream,
                        )
                        .expect("gdp hist D2H");
                    }
                    let cs = dn_state.conv_state_mut(li);
                    for r in 0..hist_rows {
                        cs[r * channels + off..r * channels + off + cols]
                            .copy_from_slice(&staged[r * cols..(r + 1) * cols]);
                    }
                }
            }
        }
        unsafe { self.stream.synchronize().expect("gdp sync-back drain") };
        self.gdp_dev_dirty.set(false);
        self.gdp_host_dirty.set(true);
    }

    /// The GDP arm's accumulated timing (the rung's exit measurement):
    /// (total micros, steps).
    pub fn gdp_stats(&self) -> (u64, u64) {
        (self.gdp_micros.get(), self.gdp_steps.get())
    }

    /// The grouped routed-expert MoE (stage 2b, the tensor-core path):
    /// slots grouped by expert (<=16 rows per group, m-padded), the
    /// activations MXFP4-quantized ON DEVICE, ONE `mmaf_scaled` launch per
    /// projection over the (n-tiles x groups) grid, the clamp on device,
    /// and a padded-to-compact gather before the pinned D2H. The fold is
    /// host-side in the ORIGINAL slot order (bit-identical accumulation
    /// to the CPU loop).
    ///
    /// FAIL-CLOSED: kernel errors panic (a silent CPU fallback would make
    /// the ppl gate vacuous). The m-gate (prefill stays CPU) is the ONE
    /// intentional fallback.
    #[allow(clippy::too_many_arguments)]
    /// #50 rung 4: the lm_head GEMV (always one row — the last token).
    /// Q6K-requant weights through the kpar8_db kernel; pinned
    /// crossings; fail-soft to the CPU qmm on any decline.
    /// TEMPURA_NO_LM_HEAD_GPU bisects.
    pub fn lm_head_gpu(&self, last: &[f32], vocab: usize, h: usize) -> Option<Vec<f32>> {
        let blob = self.lm_head_blob.as_ref()?;
        let q6k = self.q6k.as_ref()?;
        if std::env::var("TEMPURA_NO_LM_HEAD_GPU").is_ok() {
            return None;
        }
        if last.len() != h || vocab == 0 || h % 256 != 0 {
            return None;
        }
        let t0 = std::time::Instant::now();
        let stream = &self.stream;
        let x_dev = {
            let mut slot = self.lm_x.borrow_mut();
            if slot.as_ref().map(|t| t.size() < h).unwrap_or(true) {
                *slot = Some(
                    api::zeros::<f32>(&[h])
                        .sync_on(stream)
                        .expect("lm_head x alloc")
                        .into(),
                );
            }
            slot.as_ref().unwrap().clone()
        };
        {
            let mut px = self.pinned_lm_x.borrow_mut();
            if px.as_ref().map(|b| b.len() < h).unwrap_or(true) {
                *px = Some(
                    cuda_core::PinnedHostBuffer::zeroed(&self.ctx, h)
                        .expect("lm_head pinned x"),
                );
            }
            let buf = px.as_mut().unwrap();
            buf.as_mut_slice()[..h].copy_from_slice(last);
            unsafe {
                cuda_core::memcpy_htod_async::<f32>(
                    x_dev.device_pointer().cu_deviceptr(),
                    buf.as_ptr(),
                    h,
                    stream,
                )
                .expect("lm_head x H2D");
            }
        }
        let out_dev = {
            let mut slot = self.lm_out.borrow_mut();
            if slot.as_ref().map(|t| t.size() < vocab).unwrap_or(true) {
                *slot = Some(
                    api::zeros::<f32>(&[vocab])
                        .sync_on(stream)
                        .expect("lm_head out alloc")
                        .into(),
                );
            }
            slot.as_ref().unwrap().clone()
        };
        {
            let out_v = unsafe {
                Tensor::<f32>::borrow_raw_parts(
                    out_dev.device_pointer().cu_deviceptr(),
                    out_dev.context().clone(),
                    vec![vocab as i32],
                    vec![1],
                )
            };
            unsafe {
                q6k.submit_kpar_d2d_into_on(&x_dev, blob, out_v, vocab, h / 256, stream.cu_stream())
                    .expect("lm_head kpar")
            };
        }
        let out_vec = {
            let mut po = self.pinned_lm_out.borrow_mut();
            if po.as_ref().map(|b| b.len() < vocab).unwrap_or(true) {
                *po = Some(
                    cuda_core::PinnedHostBuffer::zeroed(&self.ctx, vocab)
                        .expect("lm_head pinned out"),
                );
            }
            let buf = po.as_mut().unwrap();
            unsafe {
                cuda_core::memcpy_dtoh_async::<f32>(
                    buf.as_mut_ptr(),
                    out_dev.device_pointer().cu_deviceptr(),
                    vocab,
                    stream,
                )
                .expect("lm_head out D2H");
                stream.synchronize().expect("lm_head out sync");
            }
            buf.as_slice()[..vocab].to_vec()
        };
        self.lm_micros
            .set(self.lm_micros.get() + t0.elapsed().as_micros() as u64);
        self.lm_steps.set(self.lm_steps.get() + 1);
        Some(out_vec)
    }

    /// The lm_head arm's accumulated per-step timing (the NEMO-LM line).
    pub fn lm_stats(&self) -> (u64, u64) {
        (self.lm_micros.get(), self.lm_steps.get())
    }

    fn dev_f32_cell(
        &self,
        cell: &std::cell::RefCell<Option<Arc<Tensor<f32>>>>,
        n: usize,
        label: &str,
    ) -> Arc<Tensor<f32>> {
        let mut slot = cell.borrow_mut();
        if slot.as_ref().map(|t| t.size() < n).unwrap_or(true) {
            *slot = Some(
                api::zeros::<f32>(&[n])
                    .sync_on(&self.stream)
                    .expect(label)
                    .into(),
            );
        }
        slot.as_ref().unwrap().clone()
    }

    /// #50 rung 4 class 2: the MoE-host pre GEMV — ONE concat
    /// [gate | latent_down] kpar launch from the shortcut read; the
    /// CPU routing (sigmoid, bias, top-k sort) keeps operating on the
    /// returned host logits unchanged. m==1 decode only.
    pub fn moe_host_pre(
        &self,
        layer: usize,
        routed: &[f32],
        m: usize,
        e: usize,
        latent: usize,
        h: usize,
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        if std::env::var("TEMPURA_NO_MOE_HOST").is_ok() || m != 1 {
            return None;
        }
        let ord = self.moe_layers.iter().position(|&l| l == layer)?;
        let l = self.moe_host_layers.get(ord)?;
        let q6k = self.q6k.as_ref()?;
        if routed.len() != h || h % 256 != 0 || e == 0 || latent == 0 {
            return None;
        }
        let t0 = std::time::Instant::now();
        let stream = &self.stream;
        let n_out = e + latent;
        let x_dev = self.dev_f32_cell(&self.moe_x, h, "moe x alloc");
        {
            let mut px = self.pinned_moe_x.borrow_mut();
            if px.as_ref().map(|b| b.len() < h).unwrap_or(true) {
                *px = Some(
                    cuda_core::PinnedHostBuffer::zeroed(&self.ctx, h)
                        .expect("moe pinned x"),
                );
            }
            let buf = px.as_mut().unwrap();
            buf.as_mut_slice()[..h].copy_from_slice(routed);
            unsafe {
                cuda_core::memcpy_htod_async::<f32>(
                    x_dev.device_pointer().cu_deviceptr(),
                    buf.as_ptr(),
                    h,
                    stream,
                )
                .expect("moe x H2D");
            }
        }
        let out_dev = self.dev_f32_cell(&self.moe_out, n_out, "moe pre out alloc");
        {
            let out_v = unsafe {
                Tensor::<f32>::borrow_raw_parts(
                    out_dev.device_pointer().cu_deviceptr(),
                    out_dev.context().clone(),
                    vec![n_out as i32],
                    vec![1],
                )
            };
            unsafe {
                q6k.submit_kpar_d2d_into_on(&x_dev, &l.pre, out_v, n_out, h / 256, stream.cu_stream())
                    .expect("moe pre kpar")
            };
        }
        let (logits, lat) = {
            let mut po = self.pinned_moe_out.borrow_mut();
            if po.as_ref().map(|b| b.len() < n_out).unwrap_or(true) {
                *po = Some(
                    cuda_core::PinnedHostBuffer::zeroed(&self.ctx, n_out)
                        .expect("moe pinned pre out"),
                );
            }
            let buf = po.as_mut().unwrap();
            unsafe {
                cuda_core::memcpy_dtoh_async::<f32>(
                    buf.as_mut_ptr(),
                    out_dev.device_pointer().cu_deviceptr(),
                    n_out,
                    stream,
                )
                .expect("moe pre D2H");
                stream.synchronize().expect("moe pre sync");
            }
            let all = buf.as_slice();
            (
                all[..e].to_vec(),
                all[e..e + latent].to_vec(),
            )
        };
        self.moe_pre_micros.set(
            self.moe_pre_micros.get() + t0.elapsed().as_micros() as u64,
        );
        self.moe_pre_steps.set(self.moe_pre_steps.get() + 1);
        Some((logits, lat))
    }

    /// #50 rung 4 class 2: the MoE-host post chain —
    /// out = latent_up(moe_normed) + shared_down(relu²(shared_up(x)))
    /// with the clamp on device (the rung-2 wide-clamp kernel,
    /// bit-identical) and the final add after ONE 2h D2H. m==1 only.
    pub fn moe_host_post(
        &self,
        layer: usize,
        moe_normed: &[f32],
        x: &[f32],
        m: usize,
        h: usize,
        latent: usize,
        f: usize,
        relu_clamp: f32,
    ) -> Option<Vec<f32>> {
        if std::env::var("TEMPURA_NO_MOE_HOST").is_ok() || m != 1 {
            return None;
        }
        let ord = self.moe_layers.iter().position(|&l| l == layer)?;
        let l = self.moe_host_layers.get(ord)?;
        let q6k = self.q6k.as_ref()?;
        if moe_normed.len() != latent || x.len() != h || f == 0 || latent % 256 != 0 || h % 256 != 0
        {
            return None;
        }
        let t0 = std::time::Instant::now();
        let stream = &self.stream;
        // in-crossings: moe_normed + x (two pinned pushes, one stream)
        let lat_dev = self.dev_f32_cell(&self.moe_lat, latent, "moe lat alloc");
        {
            let mut pl = self.pinned_moe_lat.borrow_mut();
            if pl.as_ref().map(|b| b.len() < latent).unwrap_or(true) {
                *pl = Some(
                    cuda_core::PinnedHostBuffer::zeroed(&self.ctx, latent)
                        .expect("moe pinned lat"),
                );
            }
            let buf = pl.as_mut().unwrap();
            buf.as_mut_slice()[..latent].copy_from_slice(moe_normed);
            unsafe {
                cuda_core::memcpy_htod_async::<f32>(
                    lat_dev.device_pointer().cu_deviceptr(),
                    buf.as_ptr(),
                    latent,
                    stream,
                )
                .expect("moe lat H2D");
            }
        }
        let x_dev = self.dev_f32_cell(&self.moe_x, h, "moe x alloc");
        {
            let mut px = self.pinned_moe_x.borrow_mut();
            if px.as_ref().map(|b| b.len() < h).unwrap_or(true) {
                *px = Some(
                    cuda_core::PinnedHostBuffer::zeroed(&self.ctx, h)
                        .expect("moe pinned x"),
                );
            }
            let buf = px.as_mut().unwrap();
            buf.as_mut_slice()[..h].copy_from_slice(x);
            unsafe {
                cuda_core::memcpy_htod_async::<f32>(
                    x_dev.device_pointer().cu_deviceptr(),
                    buf.as_ptr(),
                    h,
                    stream,
                )
                .expect("moe x H2D");
            }
        }
        let out_dev = self.dev_f32_cell(&self.moe_out, 2 * h, "moe post out alloc");
        // latent_up -> out[0..h]
        {
            let out_v = unsafe {
                Tensor::<f32>::borrow_raw_parts(
                    out_dev.device_pointer().cu_deviceptr(),
                    out_dev.context().clone(),
                    vec![h as i32],
                    vec![1],
                )
            };
            unsafe {
                q6k.submit_kpar_d2d_into_on(
                    &lat_dev,
                    &l.latent_up,
                    out_v,
                    h,
                    latent / 256,
                    stream.cu_stream(),
                )
                .expect("moe latent_up kpar")
            };
        }
        // shared_up -> s_up (f), clamp in place, shared_down -> out[h..2h]
        let s_up_dev = self.dev_f32_cell(&self.moe_s_up, f, "moe s_up alloc");
        {
            let out_v = unsafe {
                Tensor::<f32>::borrow_raw_parts(
                    s_up_dev.device_pointer().cu_deviceptr(),
                    s_up_dev.context().clone(),
                    vec![f as i32],
                    vec![1],
                )
            };
            unsafe {
                q6k.submit_kpar_d2d_into_on(&x_dev, &l.shared_up, out_v, f, h / 256, stream.cu_stream())
                    .expect("moe shared_up kpar")
            };
        }
        self.mxfp4
            .relu_clamp_sq_async(&s_up_dev, relu_clamp, f)
            .expect("moe shared clamp");
        {
            let out_v = unsafe {
                Tensor::<f32>::borrow_raw_parts(
                    out_dev.device_pointer().cu_deviceptr() + (h * 4) as u64,
                    out_dev.context().clone(),
                    vec![h as i32],
                    vec![1],
                )
            };
            unsafe {
                q6k.submit_kpar_d2d_into_on(
                    &s_up_dev,
                    &l.shared_down,
                    out_v,
                    h,
                    f / 256,
                    stream.cu_stream(),
                )
                .expect("moe shared_down kpar")
            };
        }
        // ONE 2h crossing; the final add on host (ggml: add(shared, mm))
        let out = {
            let mut po = self.pinned_moe_out.borrow_mut();
            if po.as_ref().map(|b| b.len() < 2 * h).unwrap_or(true) {
                *po = Some(
                    cuda_core::PinnedHostBuffer::zeroed(&self.ctx, 2 * h)
                        .expect("moe pinned out"),
                );
            }
            let buf = po.as_mut().unwrap();
            unsafe {
                cuda_core::memcpy_dtoh_async::<f32>(
                    buf.as_mut_ptr(),
                    out_dev.device_pointer().cu_deviceptr(),
                    2 * h,
                    stream,
                )
                .expect("moe post D2H");
                stream.synchronize().expect("moe post sync");
            }
            let (lup, shared) = buf.as_slice().split_at(h);
            lup.iter()
                .zip(shared)
                .map(|(&a, &b)| a + b)
                .collect::<Vec<f32>>()
        };
        self.moe_post_micros.set(
            self.moe_post_micros.get() + t0.elapsed().as_micros() as u64,
        );
        self.moe_post_steps.set(self.moe_post_steps.get() + 1);
        Some(out)
    }

    /// The MoE-host arm's accumulated timings (the NEMO-MOEHOST line).
    pub fn moe_host_stats(&self) -> ((u64, u64), (u64, u64)) {
        (
            (self.moe_pre_micros.get(), self.moe_pre_steps.get()),
            (self.moe_post_micros.get(), self.moe_post_steps.get()),
        )
    }

    /// The MQA GEMV round-trip over the class's shared scratch cells
    /// (sequential sublayers — no overlap with the MoE cells).
    fn mqa_gemv_rt(
        &self,
        blob: &Arc<Tensor<u32>>,
        xin: &[f32],
        n_out: usize,
        k: usize,
        label: &str,
    ) -> Option<Vec<f32>> {
        let q6k = self.q6k.as_ref()?;
        if k % 256 != 0 || n_out == 0 || xin.is_empty() {
            return None;
        }
        let stream = &self.stream;
        let x_dev = self.dev_f32_cell(&self.mqa_x, xin.len(), label);
        {
            let mut px = self.pinned_mqa_x.borrow_mut();
            if px.as_ref().map(|b| b.len() < xin.len()).unwrap_or(true) {
                *px = Some(
                    cuda_core::PinnedHostBuffer::zeroed(&self.ctx, xin.len())
                        .expect("mqa pinned x"),
                );
            }
            let buf = px.as_mut().unwrap();
            buf.as_mut_slice()[..xin.len()].copy_from_slice(xin);
            unsafe {
                cuda_core::memcpy_htod_async::<f32>(
                    x_dev.device_pointer().cu_deviceptr(),
                    buf.as_ptr(),
                    xin.len(),
                    stream,
                )
                .expect("mqa x H2D");
            }
        }
        let out_dev = self.dev_f32_cell(&self.mqa_out, n_out, label);
        {
            let out_v = unsafe {
                Tensor::<f32>::borrow_raw_parts(
                    out_dev.device_pointer().cu_deviceptr(),
                    out_dev.context().clone(),
                    vec![n_out as i32],
                    vec![1],
                )
            };
            unsafe {
                q6k.submit_kpar_d2d_into_on(&x_dev, blob, out_v, n_out, k / 256, stream.cu_stream())
                    .expect("mqa kpar")
            };
        }
        let mut po = self.pinned_mqa_out.borrow_mut();
        if po.as_ref().map(|b| b.len() < n_out).unwrap_or(true) {
            *po = Some(
                cuda_core::PinnedHostBuffer::zeroed(&self.ctx, n_out)
                    .expect("mqa pinned out"),
            );
        }
        let buf = po.as_mut().unwrap();
        unsafe {
            cuda_core::memcpy_dtoh_async::<f32>(
                buf.as_mut_ptr(),
                out_dev.device_pointer().cu_deviceptr(),
                n_out,
                stream,
            )
            .expect("mqa D2H");
            stream.synchronize().expect("mqa sync");
        }
        Some(buf.as_slice()[..n_out].to_vec())
    }

    /// #50 rung 4 class 3: the [q | k | v | indexer_attn_k] concat GEMV
    /// (ONE launch from the block input). m==1 decode only.
    pub fn mqa_qkv_gpu(
        &self,
        layer: usize,
        x: &[f32],
        m: usize,
        qkv_rows: usize,
        h: usize,
    ) -> Option<Vec<f32>> {
        if std::env::var("TEMPURA_NO_MQA_GPU").is_ok() || m != 1 {
            return None;
        }
        let ord = self.mqa_layer_ids.iter().position(|&l| l == layer)?;
        let l = self.mqa_layers.get(ord)?;
        let t0 = std::time::Instant::now();
        let v = self.mqa_gemv_rt(&l.qkv, x, qkv_rows, h, "mqa qkv")?;
        self.mqa_micros
            .set(self.mqa_micros.get() + t0.elapsed().as_micros() as u64);
        self.mqa_steps.set(self.mqa_steps.get() + 1);
        Some(v)
    }

    /// #50 rung 4 class 3: the o_proj GEMV on the attention output.
    /// #50 R7g (composed): `k` is the GATHERED full q width (the
    /// replicated full-width blob) — mono's local width is the same
    /// number there.
    pub fn mqa_o_gpu(
        &self,
        layer: usize,
        attn_out: &[f32],
        m: usize,
        h: usize,
        k: usize,
    ) -> Option<Vec<f32>> {
        if std::env::var("TEMPURA_NO_MQA_GPU").is_ok() || m != 1 {
            return None;
        }
        let ord = self.mqa_layer_ids.iter().position(|&l| l == layer)?;
        let l = self.mqa_layers.get(ord)?;
        if k != l.o_k {
            // fail-soft would silently read garbage rows; refuse the
            // mismatch loudly-shape instead (the caller falls back to
            // the CPU qmm — visible in the missing consult line)
            return None;
        }
        let t0 = std::time::Instant::now();
        let v = self.mqa_gemv_rt(&l.o, attn_out, h, k, "mqa o")?;
        self.mqa_micros
            .set(self.mqa_micros.get() + t0.elapsed().as_micros() as u64);
        self.mqa_steps.set(self.mqa_steps.get() + 1);
        Some(v)
    }

    /// #50 rung 4 class 3: the engaged-only indexer_attn_q_b GEMV on
    /// the LN'd read (indexer_proj reads the raw x and stays CPU).
    pub fn mqa_iq_gpu(
        &self,
        layer: usize,
        qn: &[f32],
        m: usize,
        iq_rows: usize,
        h: usize,
    ) -> Option<Vec<f32>> {
        if std::env::var("TEMPURA_NO_MQA_GPU").is_ok() || m != 1 {
            return None;
        }
        let ord = self.mqa_layer_ids.iter().position(|&l| l == layer)?;
        let l = self.mqa_layers.get(ord)?;
        let t0 = std::time::Instant::now();
        let v = self.mqa_gemv_rt(&l.iq, qn, iq_rows, h, "mqa iq")?;
        self.mqa_micros
            .set(self.mqa_micros.get() + t0.elapsed().as_micros() as u64);
        self.mqa_steps.set(self.mqa_steps.get() + 1);
        Some(v)
    }

    /// The MQA arm's accumulated timing (the NEMO-MQA line).
    pub fn mqa_stats(&self) -> (u64, u64) {
        (self.mqa_micros.get(), self.mqa_steps.get())
    }

    /// #50 rung 5: the decode attention+softmax on GPU (the
    /// flash-decoding class, `cutile_nemo_attn`). m==1 only; fail-soft
    /// to the CPU `naive_attention_masked`. The per-session device K/V
    /// mirror follows the Qwen4SessionQsa pattern: the HOST cache stays
    /// authoritative — a caught-up mirror (slot.len == n_past) appends
    /// the current f16-round-tripped rows; a CPU prefill's advance
    /// (slot.len < n_past), a fresh session, or a grown cap re-uploads
    /// the delta/full window from the host cache. The m==1 window is
    /// MASK-FREE (the CPU arm's (causal ∪ top-k) row is all-visible at
    /// decode); the engaged indexer scores/top-k stay CPU.
    #[allow(clippy::too_many_arguments)]
    pub fn mqa_attn_gpu(
        &self,
        layer: usize,
        cl: usize,
        q: &[f32],
        k_cur: &[f32],
        v_cur: &[f32],
        n_past: usize,
        n_kv: usize,
        n_heads: usize,
        hd: usize,
        scale: f32,
        cache: &crate::kv_cache::KvCache,
        session_kv: &mut Option<NemoSessionKv>,
    ) -> Option<Vec<f32>> {
        if std::env::var("TEMPURA_NO_MQA_ATTN_GPU").is_ok() {
            return None;
        }
        let ord = self.mqa_layer_ids.iter().position(|&l| l == layer)?;
        if n_kv == 0 || n_kv != n_past + 1 || q.len() < n_heads * hd {
            return None;
        }
        let t0 = std::time::Instant::now();
        let stream = &self.stream;

        // the persistent cells
        let q_dev = self.dev_f32_cell(&self.attn_q, n_heads * hd, "nemo attn q");
        let out_dev = self.dev_f32_cell(&self.attn_out, n_heads * hd, "nemo attn out");

        // the session mirror (fresh session -> empty slots -> full upload)
        if session_kv.is_none() {
            *session_kv = Some(NemoSessionKv {
                slots: (0..self.mqa_layers.len()).map(|_| NemoKvSlot::empty()).collect(),
            });
        }
        let dev = session_kv.as_mut().unwrap();
        let slot = &mut dev.slots[ord];

        // capacity growth -> full re-upload (the old buffer is simply
        // dropped; the stream-ordered free rides cuda-core's retirement)
        let mut full = slot.cap < n_kv;
        if full {
            let new_cap = (n_kv.max(slot.cap.saturating_mul(2)) + 255) & !255;
            let k_new = api::zeros::<f32>(&[new_cap * hd])
                .sync_on(stream)
                .ok()?;
            let v_new = api::zeros::<f32>(&[new_cap * hd])
                .sync_on(stream)
                .ok()?;
            slot.k = Some(k_new.into());
            slot.v = Some(v_new.into());
            slot.cap = new_cap;
            slot.len = 0;
        }
        let k_dev = slot.k.as_ref()?.clone();
        let v_dev = slot.v.as_ref()?.clone();
        // the delta path's host-cache Cows must OUTLIVE the consult's
        // final stream sync: on f16-storage caches k_data MATERIALIZES
        // a dequant Vec (an Owned Cow) whose bytes the async H2D reads
        // — dropping it at the else-block's end would free them
        // mid-copy (the aarch64 F32 cache only borrows the slab, but
        // the contract cannot depend on the storage class)
        let mut kv_win_hold: Option<(std::borrow::Cow<'_, [f32]>, std::borrow::Cow<'_, [f32]>)> =
            None;

        if slot.len == n_past && !full {
            // the append path: stage the current row through pinned
            // memory (2 x hd floats), async H2D at the row offset
            {
                let mut pkv = self.pinned_attn_kv.borrow_mut();
                if pkv.as_ref().map(|b| b.len() < 2 * hd).unwrap_or(true) {
                    *pkv = Some(
                        cuda_core::PinnedHostBuffer::zeroed(&self.ctx, 2 * hd)
                            .expect("nemo attn pinned kv"),
                    );
                }
                let buf = pkv.as_mut().unwrap();
                let s = buf.as_mut_slice();
                s[..hd].copy_from_slice(&k_cur[..hd]);
                s[hd..2 * hd].copy_from_slice(&v_cur[..hd]);
                unsafe {
                    cuda_core::memcpy_htod_async::<f32>(
                        k_dev.device_pointer().cu_deviceptr() + ((n_past * hd) as u64) * 4,
                        buf.as_ptr(),
                        hd,
                        stream,
                    )
                    .expect("nemo attn k append H2D");
                    cuda_core::memcpy_htod_async::<f32>(
                        v_dev.device_pointer().cu_deviceptr() + ((n_past * hd) as u64) * 4,
                        buf.as_ptr().add(hd),
                        hd,
                        stream,
                    )
                    .expect("nemo attn v append H2D");
                }
            }
        } else {
            // the delta/full path: the authoritative host cache covers
            // [start, n_kv) INCLUDING the current row (the caller
            // appended before consulting). Pageable async source; the
            // end-of-consult stream sync orders it before any host
            // mutation of the cache slab.
            let start = if full || slot.len > n_past {
                0
            } else {
                slot.len
            };
            let k_win = cache.k_data(cl, n_kv);
            let v_win = cache.v_data(cl, n_kv);
            if k_win.len() < n_kv * hd || v_win.len() < n_kv * hd {
                return None; // fail-soft: malformed window
            }
            let elems = (n_kv - start) * hd;
            unsafe {
                cuda_core::memcpy_htod_async::<f32>(
                    k_dev.device_pointer().cu_deviceptr() + ((start * hd) as u64) * 4,
                    k_win[start * hd..].as_ptr(),
                    elems,
                    stream,
                )
                .expect("nemo attn k delta H2D");
                cuda_core::memcpy_htod_async::<f32>(
                    v_dev.device_pointer().cu_deviceptr() + ((start * hd) as u64) * 4,
                    v_win[start * hd..].as_ptr(),
                    elems,
                    stream,
                )
                .expect("nemo attn v delta H2D");
            }
            kv_win_hold = Some((k_win, v_win));
        }
        slot.len = n_kv;

        // the q crossing (pinned)
        {
            let mut pq = self.pinned_attn_q.borrow_mut();
            if pq.as_ref().map(|b| b.len() < n_heads * hd).unwrap_or(true) {
                *pq = Some(
                    cuda_core::PinnedHostBuffer::zeroed(&self.ctx, n_heads * hd)
                        .expect("nemo attn pinned q"),
                );
            }
            let buf = pq.as_mut().unwrap();
            buf.as_mut_slice()[..n_heads * hd].copy_from_slice(q);
            unsafe {
                cuda_core::memcpy_htod_async::<f32>(
                    q_dev.device_pointer().cu_deviceptr(),
                    buf.as_ptr(),
                    n_heads * hd,
                    stream,
                )
                .expect("nemo attn q H2D");
            }
        }

        // the kernel pair (async; both launches on the shared stream)
        {
            let attn = self.attn.borrow();
            let attn = attn.as_ref()?;
            attn.attn_into_async(&out_dev, &q_dev, &k_dev, &v_dev, n_kv, scale, stream)
                .ok()?;
        }

        // the D2H crossing + the one sync that orders the whole consult
        let out = {
            let mut po = self.pinned_attn_out.borrow_mut();
            if po.as_ref().map(|b| b.len() < n_heads * hd).unwrap_or(true) {
                *po = Some(
                    cuda_core::PinnedHostBuffer::zeroed(&self.ctx, n_heads * hd)
                        .expect("nemo attn pinned out"),
                );
            }
            let buf = po.as_mut().unwrap();
            unsafe {
                cuda_core::memcpy_dtoh_async::<f32>(
                    buf.as_mut_ptr(),
                    out_dev.device_pointer().cu_deviceptr(),
                    n_heads * hd,
                    stream,
                )
                .expect("nemo attn D2H");
                stream.synchronize().expect("nemo attn sync");
            }
            buf.as_slice()[..n_heads * hd].to_vec()
        };
        // the stream sync above ordered the delta H2D; the holds may
        // now die (kept alive to here explicitly — the borrow checker
        // alone would not tie their lifetime to the sync)
        drop(kv_win_hold);
        self.attn_micros
            .set(self.attn_micros.get() + t0.elapsed().as_micros() as u64);
        self.attn_steps.set(self.attn_steps.get() + 1);
        Some(out)
    }

    /// The MQA decode-attention arm's accumulated timing (the
    /// NEMO-MQAATTN line).
    pub fn attn_stats(&self) -> (u64, u64) {
        (self.attn_micros.get(), self.attn_steps.get())
    }

    /// The bridge-chain per-op probe cells (the NEMO-MOEEXP line;
    /// meaningful only under NEMO_BRIDGE_PROF=1 — the sync-per-op
    /// protocol).
    #[allow(clippy::type_complexity)]
    pub fn bridge_stats(
        &self,
    ) -> (
        (u64, u64),
        (u64, u64),
        (u64, u64),
        (u64, u64),
        (u64, u64),
        (u64, u64),
        (u64, u64),
        (u64, u64),
    ) {
        let st = self.bx_steps.get();
        (
            (self.bx_h2d.get(), st),
            (self.bx_qx.get(), st),
            (self.bx_up.get(), st),
            (self.bx_clamp.get(), st),
            (self.bx_qa.get(), st),
            (self.bx_down.get(), st),
            (self.bx_gather.get(), st),
            (self.bx_d2h.get(), st),
        )
    }

    /// #50 rung 4 class 4: the dense-FFN chain — up GEMV, relu² clamp
    /// on device (the rung-2 wide-clamp kernel, bit-identical), down
    /// GEMV, ONE h-float crossing out. m==1 decode only.
    pub fn dense_ffn_gpu(
        &self,
        layer: usize,
        x: &[f32],
        m: usize,
        h: usize,
        f: usize,
        relu_clamp: f32,
    ) -> Option<Vec<f32>> {
        if std::env::var("TEMPURA_NO_DENSE_GPU").is_ok() || m != 1 {
            return None;
        }
        let ord = self.dense_layer_ids.iter().position(|&l| l == layer)?;
        let l = self.dense_layers.get(ord)?;
        let q6k = self.q6k.as_ref()?;
        if x.len() != h || h % 256 != 0 || f == 0 || f % 256 != 0 {
            return None;
        }
        let t0 = std::time::Instant::now();
        let stream = &self.stream;
        let x_dev = self.dev_f32_cell(&self.dense_x, h, "dense x alloc");
        {
            let mut px = self.pinned_dense_x.borrow_mut();
            if px.as_ref().map(|b| b.len() < h).unwrap_or(true) {
                *px = Some(
                    cuda_core::PinnedHostBuffer::zeroed(&self.ctx, h).expect("dense pinned x"),
                );
            }
            let buf = px.as_mut().unwrap();
            buf.as_mut_slice()[..h].copy_from_slice(x);
            unsafe {
                cuda_core::memcpy_htod_async::<f32>(
                    x_dev.device_pointer().cu_deviceptr(),
                    buf.as_ptr(),
                    h,
                    stream,
                )
                .expect("dense x H2D");
            }
        }
        let s_up_dev = self.dev_f32_cell(&self.dense_s_up, f, "dense s_up alloc");
        {
            let out_v = unsafe {
                Tensor::<f32>::borrow_raw_parts(
                    s_up_dev.device_pointer().cu_deviceptr(),
                    s_up_dev.context().clone(),
                    vec![f as i32],
                    vec![1],
                )
            };
            unsafe {
                q6k.submit_kpar_d2d_into_on(&x_dev, &l.up, out_v, f, h / 256, stream.cu_stream())
                    .expect("dense up kpar")
            };
        }
        self.mxfp4
            .relu_clamp_sq_async(&s_up_dev, relu_clamp, f)
            .expect("dense clamp");
        let out_dev = self.dev_f32_cell(&self.dense_out, h, "dense out alloc");
        {
            let out_v = unsafe {
                Tensor::<f32>::borrow_raw_parts(
                    out_dev.device_pointer().cu_deviceptr(),
                    out_dev.context().clone(),
                    vec![h as i32],
                    vec![1],
                )
            };
            unsafe {
                q6k.submit_kpar_d2d_into_on(&s_up_dev, &l.down, out_v, h, f / 256, stream.cu_stream())
                    .expect("dense down kpar")
            };
        }
        let out = {
            let mut po = self.pinned_dense_out.borrow_mut();
            if po.as_ref().map(|b| b.len() < h).unwrap_or(true) {
                *po = Some(
                    cuda_core::PinnedHostBuffer::zeroed(&self.ctx, h)
                        .expect("dense pinned out"),
                );
            }
            let buf = po.as_mut().unwrap();
            unsafe {
                cuda_core::memcpy_dtoh_async::<f32>(
                    buf.as_mut_ptr(),
                    out_dev.device_pointer().cu_deviceptr(),
                    h,
                    stream,
                )
                .expect("dense D2H");
                stream.synchronize().expect("dense sync");
            }
            buf.as_slice()[..h].to_vec()
        };
        self.dense_micros
            .set(self.dense_micros.get() + t0.elapsed().as_micros() as u64);
        self.dense_steps.set(self.dense_steps.get() + 1);
        Some(out)
    }

    /// The dense arm's accumulated timing (the NEMO-DENSE line).
    pub fn dense_stats(&self) -> (u64, u64) {
        (self.dense_micros.get(), self.dense_steps.get())
    }

    /// The grouped routed-expert MoE (stage 2b): the entry point mono
    /// [`crate::nemochonk::latent_moe`] consults — ALL m*top_k slots,
    /// GLOBAL expert ids, mono's ascending-slot weighted fold (slot-0
    /// SET) on the D2H'd rows. The GEMV chain lives in
    /// [`Self::moe_gemm_rows`]; the composed twin is
    /// [`Self::moe_experts_cells`].
    pub fn moe_experts(
        &self,
        layer: usize,
        lat: &[f32],
        experts_per_tok: &[Vec<u32>],
        weights_per_tok: &[Vec<f32>],
        m: usize,
        latent: usize,
        f: usize,
        relu_clamp: f32,
    ) -> Option<Vec<f32>> {
        let ord = self.moe_layers.iter().position(|&l| l == layer)?;
        let blob = self.blobs.get(ord)?;
        let topk = experts_per_tok.first()?.len();
        let r = m * topk;
        if r == 0 || m == 0 || topk == 0 {
            return None;
        }
        let max_m = std::env::var("TEMPURA_NEMO_GPU_MAX_M")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(4);
        if m > max_m {
            return None;
        }
        // mono: the identity slot map, global expert ids
        let slot_idx: Vec<usize> = (0..r).collect();
        let slot_expert: Vec<u32> = experts_per_tok.iter().flatten().copied().collect();
        let slot_w: Vec<f32> = weights_per_tok.iter().flatten().copied().collect();
        let rows = self.moe_gemm_rows(blob, lat, &slot_idx, &slot_expert, m, topk, latent, f, relu_clamp)?;
        // mono's fold: ascending slot, slot-0 SET — the D2H'd row i is
        // slot i (the identity map)
        let mut out = vec![0.0f32; m * latent];
        for t in 0..m {
            let dst = &mut out[t * latent..(t + 1) * latent];
            for s in 0..topk {
                let slot = t * topk + s;
                let src = &rows[slot * latent..(slot + 1) * latent];
                let wv = weights_per_tok[t][s];
                if s == 0 {
                    for (o, v) in dst.iter_mut().zip(src) {
                        *o = wv * v;
                    }
                } else {
                    for (o, v) in dst.iter_mut().zip(src) {
                        *o += wv * v;
                    }
                }
            }
        }
        Some(out)
    }

    /// #50 R7g (composed-GPU arm): the per-rank EP-block cells consult
    /// — [`Self::moe_experts`]'s GEMV chain over ONLY this rank's OWNED
    /// (token, slot) cells, with the GLOBAL expert ids REBASED to the
    /// staging blob's local rows (id - ep_lo). Returns the PRE-WEIGHTED
    /// per-slot cells — `(slot = t*top_k + s, w * down_row)` — for the
    /// composed forward's dense-table writer; the FOLD STAYS CPU in
    /// mono's exact slot order (the R7c MoE-fold record: mono folds
    /// slot-major, so the composed arm gathers the dense table and
    /// folds locally — never a chain combine). Per-row n-slice exact:
    /// a slot's cell bits do not depend on which other slots share the
    /// launch (the per-row independence that makes the rank's blob
    /// rows bit-identical to mono's corresponding rows).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_experts_cells(
        &self,
        layer: usize,
        lat: &[f32],
        experts_per_tok: &[Vec<u32>],
        weights_per_tok: &[Vec<f32>],
        m: usize,
        latent: usize,
        f: usize,
        relu_clamp: f32,
        ep_lo: usize,
        ep_len: usize,
    ) -> Option<Vec<(usize, Vec<f32>)>> {
        let ord = self.moe_layers.iter().position(|&l| l == layer)?;
        let blob = self.blobs.get(ord)?;
        let topk = experts_per_tok.first()?.len();
        if m == 0 || topk == 0 {
            return None;
        }
        let max_m = std::env::var("TEMPURA_NEMO_GPU_MAX_M")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(4);
        if m > max_m {
            return None;
        }
        // filter the (t, slot) selection to the EP block + rebase the
        // global ids to blob rows (mono's blob row for expert e is this
        // rank's row e - ep_lo — the same GGUF bytes, the same repack)
        let mut slot_idx: Vec<usize> = Vec::new();
        let mut slot_expert: Vec<u32> = Vec::new();
        let mut slot_w: Vec<f32> = Vec::new();
        for t in 0..m {
            for s in 0..topk {
                let e = experts_per_tok[t][s] as usize;
                if e >= ep_lo && e < ep_lo + ep_len {
                    slot_idx.push(t * topk + s);
                    slot_expert.push((e - ep_lo) as u32);
                    slot_w.push(weights_per_tok[t][s]);
                }
            }
        }
        if slot_idx.is_empty() {
            // fired, but this step routes nothing into the rank's block:
            // the dense table's owned cells are zeros by construction
            return Some(Vec::new());
        }
        let rows =
            self.moe_gemm_rows(blob, lat, &slot_idx, &slot_expert, m, topk, latent, f, relu_clamp)?;
        Some(
            slot_idx
                .into_iter()
                .zip(slot_w)
                .zip(rows.chunks(latent))
                .map(|((slot, wv), row)| {
                    (
                        slot,
                        row.iter().map(|&v| wv * v).collect::<Vec<f32>>(),
                    )
                })
                .collect(),
        )
    }

    /// The grouped routed-expert GEMV chain shared by
    /// [`Self::moe_experts`] (mono) and [`Self::moe_experts_cells`]
    /// (composed): the slot-major activation pack, the scalar or mma
    /// tier over `slot_expert`'s BLOB-ROW ids, and the D2H'd [r, latent]
    /// rows in row-i order (row i ↔ `slot_idx[i]`). The caller folds.
    #[allow(clippy::too_many_arguments)]
    fn moe_gemm_rows(
        &self,
        blob: &NemoMoeBlobs,
        lat: &[f32],
        slot_idx: &[usize],
        slot_expert: &[u32],
        m: usize,
        topk: usize,
        latent: usize,
        f: usize,
        relu_clamp: f32,
    ) -> Option<Vec<f32>> {
        let r = slot_idx.len();
        if r == 0 || m == 0 || topk == 0 {
            return None;
        }
        let stream = &self.stream;
        let use_mma = std::env::var("TEMPURA_NEMO_MMA").as_deref() == Ok("1");
        if !use_mma {
            return self.moe_experts_scalar(
                blob,
                lat,
                slot_idx,
                slot_expert,
                m,
                topk,
                r,
                latent,
                f,
                relu_clamp,
            );
        }

        // -- group the slots by expert (stable, ascending expert id) ------
        let mut group_expert: Vec<i32> = Vec::new();
        let mut group_rows: Vec<Vec<usize>> = Vec::new();
        {
            let mut seen: std::collections::BTreeMap<u32, usize> = Default::default();
            for i in 0..r {
                let e = slot_expert[i];
                let g = *seen.entry(e).or_insert_with(|| {
                    group_expert.push(e as i32);
                    group_rows.push(Vec::new());
                    group_expert.len() - 1
                });
                group_rows[g].push(i);
            }
        }
        let g = group_expert.len();
        let g16 = g * 16;
        // padded row of each row i: group*16 + position-in-group
        let mut row_src: Vec<i32> = vec![0; r];
        for (gi, rows) in group_rows.iter().enumerate() {
            for (pos, &i) in rows.iter().enumerate() {
                row_src[i] = (gi * 16 + pos) as i32;
            }
        }

        self.ensure_mma_scratch(g16, r, latent, f)?;
        // pools (device)
        let x_f32 = self.mma_x_f32.borrow().clone();
        let x_packed = self.mma_x_packed.borrow().clone();
        let x_scales = self.mma_x_scales.borrow().clone();
        let act_pad = self.mma_act_pad.borrow().clone();
        let act_packed = self.mma_act_packed.borrow().clone();
        let act_scales = self.mma_act_scales.borrow().clone();
        let routed_pad = self.mma_routed_pad.borrow().clone();
        let routed = self.mma_routed.borrow().clone();
        let group_expert_dev = self.mma_group_expert.borrow().clone();
        let row_src_dev = self.mma_row_src.borrow().clone();

        // #50 rung 5 lever 2: the bridge-chain probe (NEMO_BRIDGE_PROF=1
        // adds a sync after each op — honest device+overhead per op at
        // the cost of ~15us x 8 syncs/layer of wall inflation)
        let prof = std::env::var("NEMO_BRIDGE_PROF").is_ok();
        let mut t_prof = std::time::Instant::now();
        macro_rules! prof_step {
            ($cell:ident) => {
                if prof {
                    stream.synchronize().expect("bridge prof sync");
                    self.$cell.set(self.$cell.get() + t_prof.elapsed().as_micros() as u64);
                    t_prof = std::time::Instant::now();
                }
            };
        }
        // -- pack the permuted, zero-padded activations into pinned -------
        {
            let mut px = self.pinned_x.borrow_mut();
            if px.as_ref().map(|b| b.len() < g16 * latent).unwrap_or(true) {
                *px = Some(
                    cuda_core::PinnedHostBuffer::zeroed(&self.ctx, g16 * latent)
                        .expect("nemo-gpu: pinned x staging"),
                );
            }
            let buf = px.as_mut().expect("pinned x");
            {
                let slice = buf.as_mut_slice();
                slice[..g16 * latent].fill(0.0);
                for i in 0..r {
                    let base = row_src[i] as usize * latent;
                    let t_of = slot_idx[i] / topk;
                    slice[base..base + latent]
                        .copy_from_slice(&lat[t_of * latent..(t_of + 1) * latent]);
                }
            }
            let mut pi = self.pinned_ids.borrow_mut();
            if pi.as_ref().map(|b| b.len() < g + r).unwrap_or(true) {
                *pi = Some(
                    cuda_core::PinnedHostBuffer::zeroed(&self.ctx, g + r)
                        .expect("nemo-gpu: pinned tables staging"),
                );
            }
            let tbl = pi.as_mut().expect("pinned tables");
            {
                // BOTH tables staged: [0..g] = group_expert, [g..g+r] =
                // row_src (the second upload reads from the offset -- the
                // two-uploads-one-buffer bug sent group_expert bytes as
                // row_src and the gather read garbage)
                let slice = tbl.as_mut_slice();
                for (i, &e) in group_expert.iter().enumerate() {
                    slice[i] = e;
                }
                for (i, &v) in row_src.iter().enumerate() {
                    slice[g + i] = v;
                }
            }
            let mut pr = self.pinned_routed.borrow_mut();
            if pr.as_ref().map(|b| b.len() < r * latent).unwrap_or(true) {
                *pr = Some(
                    cuda_core::PinnedHostBuffer::zeroed(&self.ctx, r * latent)
                        .expect("nemo-gpu: pinned routed staging"),
                );
            }
            let rbuf = pr.as_mut().expect("pinned routed");
            let _ = rbuf;
            unsafe {
                cuda_core::memcpy_htod_async::<f32>(
                    x_f32.device_pointer().cu_deviceptr(),
                    buf.as_ptr(),
                    g16 * latent,
                    stream,
                )
                .expect("nemo-gpu: x H2D");
                cuda_core::memcpy_htod_async::<i32>(
                    group_expert_dev.device_pointer().cu_deviceptr(),
                    tbl.as_ptr(),
                    g,
                    stream,
                )
                .expect("nemo-gpu: group_expert H2D");
                cuda_core::memcpy_htod_async::<i32>(
                    row_src_dev.device_pointer().cu_deviceptr(),
                    tbl.as_ptr().add(g),
                    r,
                    stream,
                )
                .expect("nemo-gpu: row_src H2D");
            }
        }
        prof_step!(bx_h2d);
        // zero the pad rows of the PACKED/scale buffers is unnecessary:
        // the quantizer writes every row of [g16, K] (pad rows = 0 input
        // -> e=1 scale, all-zero nibbles -- harmless: the mma's pad-row
        // outputs are never read by the gather).

        // typed views over the packed/scale pools for the mma args (the
        // bytes are identical; the element type is the mma operand's)
        let typed = |t: &Arc<Tensor<u8>>,
                     cols: usize|
         -> Arc<Tensor<cuda_core::f4e2m1fnx2>> {
            Arc::new(unsafe {
                Tensor::<cuda_core::f4e2m1fnx2>::borrow_raw_parts(
                    t.device_pointer().cu_deviceptr(),
                    self.ctx.clone(),
                    vec![g16 as i32, cols as i32],
                    vec![cols as i32, 1],
                )
            })
        };
        let typed_s = |t: &Arc<Tensor<u8>>,
                       cols: usize|
         -> Arc<Tensor<cuda_core::f8e8m0fnu>> {
            Arc::new(unsafe {
                Tensor::<cuda_core::f8e8m0fnu>::borrow_raw_parts(
                    t.device_pointer().cu_deviceptr(),
                    self.ctx.clone(),
                    vec![g16 as i32, cols as i32],
                    vec![cols as i32, 1],
                )
            })
        };
        let x_packed_v = typed(&x_packed, latent / 2);
        let x_scales_v = typed_s(&x_scales, latent / 32);
        let act_packed_v = typed(&act_packed, f / 2);
        let act_scales_v = typed_s(&act_scales, f / 32);

        let lad = std::env::var("NEMO_LADDER").is_ok();
        if lad {
            let lat0: Vec<String> = lat[..8.min(lat.len())]
                .iter()
                .map(|v| format!("{v:.5}"))
                .collect();
            eprintln!("NEMO-BRIDGE lat-3: [{}]", lat0.join(","));
            eprintln!("NEMO-BRIDGE ids-3: {:?}", &slot_expert[..slot_expert.len().min(4)]);
        }
        // -- quantize + up mma + clamp --------------------------------------
        // #50 rung 5 lever 2: the ROW-SELECTIVE quantizers — the g16
        // padding (16-row mma groups at r real slots) made the
        // full-buffer arms walk 16x the valid rows (the probe: quant_x
        // 0.106 + quant_act 0.358 = 0.464 ms/layer-call, the bridge's
        // dominant class after the mma). Only the r valid rows are
        // quantized — bit-identical bytes for them by construction;
        // the pad rows keep stale finite contents, never read past
        // the gather. TEMPURA_NO_ROWSEL_QUANT bisects to the rung-2
        // full-buffer pair.
        let qtb: usize = std::env::var("TEMPURA_NEMO_QUANT_TB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(8);
        let rowsel = std::env::var("TEMPURA_NO_ROWSEL_QUANT").as_deref() != Ok("1")
            && qtb >= 2
            && (r * latent) % qtb == 0
            && (r * f) % qtb == 0;
        if rowsel {
            self.mxfp4
                .quantize_rows_sel_async(
                    &x_f32, &x_packed, &x_scales, &row_src_dev, r, g16, latent, qtb,
                )
                .expect("nemo-gpu: x quantize sel");
        } else {
            self.mxfp4
                .quantize_rows_wide_async(&x_f32, &x_packed, &x_scales, g16, latent)
                .expect("nemo-gpu: x quantize");
        }
        prof_step!(bx_qx);
        if lad {
            // the quantizer A/B: download slot 0's first 32 elements'
            // packed bytes + scale vs a host-side twin of the GGML-split
            // quantize
            let mut host_q = vec![0f32; 32];
            {
                let lat0 = &lat[..latent.min(lat.len())];
                for i in 0..32.min(lat0.len()) {
                    host_q[i] = lat0[i];
                }
            }
            let (mut packed_ref, scales_ref) = host_quantize_mxfp4_block(&host_q);
            let dev_bytes = {
                let mut pr = self.pinned_routed.borrow_mut();
                let buf = pr.as_mut().expect("pinned routed");
                unsafe {
                    cuda_core::memcpy_dtoh_async::<u8>(
                        buf.as_mut_ptr() as *mut u8,
                        x_packed.device_pointer().cu_deviceptr(),
                        16,
                        stream,
                    )
                }
                .expect("qp D2H");
                let dev_scale: u8 = {
                    let mut sc = vec![0u8; 1];
                    unsafe {
                        cuda_core::memcpy_dtoh_async::<u8>(
                            sc.as_mut_ptr(),
                            x_scales.device_pointer().cu_deviceptr(),
                            1,
                            stream,
                        )
                    }
                    .expect("qs D2H");
                    stream.synchronize().expect("sync");
                    sc[0]
                };
                let mut db = vec![0u8; 16];
                db.copy_from_slice(unsafe {
                    std::slice::from_raw_parts(buf.as_ptr() as *const u8, 16)
                });
                (db, dev_scale)
            };
            let (db, dev_scale) = dev_bytes;
            eprintln!(
                "NEMO-QNT dev packed {:02x?} scale {} | ref packed {:02x?} scale {}",
                db, dev_scale, packed_ref, scales_ref[0]
            );
            let _ = &mut packed_ref;
        }
        // -- the fat-tile mma (rung 2): BN n-columns per program. The BN
        //    heuristic: the widest fat tile the shape supports (the probe
        //    measured monotone-faster up to 128 at both recorded shapes);
        //    TEMPURA_NEMO_MMA_BN pins it (0 = auto, 8 = the rung-2
        //    8-wide kernel), TEMPURA_NO_MMA_FAT=1 bisects to the 8-wide
        //    kernel entirely --------------------------------------------
        let mma_bn = |n: usize| -> usize {
            let pinned = std::env::var("TEMPURA_NEMO_MMA_BN")
                .ok()
                .and_then(|v| v.parse::<usize>().ok());
            if let Some(bn) = pinned {
                return if bn == 0 {
                    [128, 64, 32, 16]
                        .into_iter()
                        .find(|&b| n % b == 0)
                        .unwrap_or(8)
                } else {
                    bn
                };
            }
            [128, 64, 32, 16]
                .into_iter()
                .find(|&b| n % b == 0)
                .unwrap_or(8)
        };
        let fat_ok = std::env::var("TEMPURA_NO_MMA_FAT").as_deref() != Ok("1");
        let up_bn = if fat_ok { mma_bn(f) } else { 8 };
        let down_bn = if fat_ok { mma_bn(latent) } else { 8 };
        let run_mma = |out: &Arc<Tensor<f32>>,
                       lhs: &Arc<Tensor<cuda_core::f4e2m1fnx2>>,
                       ls: &Arc<Tensor<cuda_core::f8e8m0fnu>>,
                       rhs: &Arc<Tensor<cuda_core::f4e2m1fnx2>>,
                       rs: &Arc<Tensor<cuda_core::f8e8m0fnu>>,
                       g16: usize,
                       n: usize,
                       kb: usize,
                       bn: usize| {
            if bn == 8 {
                self.mxfp4
                    .mma_grouped_async(out, lhs, ls, rhs, rs, &group_expert_dev, g16, n, kb)
                    .expect("nemo-gpu: mma");
            } else {
                self.mxfp4
                    .mma_grouped_fat_async(out, lhs, ls, rhs, rs, &group_expert_dev, g16, n, kb, bn)
                    .expect("nemo-gpu: fat mma");
            }
        };
        run_mma(
            &act_pad,
            &x_packed_v,
            &x_scales_v,
            &blob.up_data,
            &blob.up_scales,
            g16,
            f,
            blob.up_kb,
            up_bn,
        );
        prof_step!(bx_up);
        if rowsel {
            // the FUSED row-selective clamp+quantize: the wide clamp's
            // op sequence inline before the quantize math (bit-identical
            // for the valid rows; the standalone clamp launch is gone)
            self.mxfp4
                .relu_clamp_sq_quantize_rows_sel_async(
                    &act_pad, &act_packed, &act_scales, &row_src_dev, r, g16, f, relu_clamp, qtb,
                )
                .expect("nemo-gpu: fused clamp quantize sel");
            prof_step!(bx_qa);
        } else {
            self.mxfp4
                .relu_clamp_sq_async(&act_pad, relu_clamp, g16 * f)
                .expect("nemo-gpu: act clamp");
            prof_step!(bx_clamp);
            self.mxfp4
                .quantize_rows_wide_async(&act_pad, &act_packed, &act_scales, g16, f)
                .expect("nemo-gpu: act quantize");
            prof_step!(bx_qa);
        }
        run_mma(
            &routed_pad,
            &act_packed_v,
            &act_scales_v,
            &blob.down_data,
            &blob.down_scales,
            g16,
            latent,
            blob.down_kb,
            down_bn,
        );
        prof_step!(bx_down);
        self.mxfp4
            .gather_rows_async(&routed, &routed_pad, &row_src_dev, r, latent, g16 * latent)
            .expect("nemo-gpu: gather");
        prof_step!(bx_gather);
        if lad {
            // dump the padded up-output (act) row of slot 0 + the gathered
            // routed row of slot 0, straight off the device
            let actrow = {
                let mut pr = self.pinned_routed.borrow_mut();
                let buf = pr.as_mut().expect("pinned routed");
                unsafe {
                    cuda_core::memcpy_dtoh_async::<f32>(
                        buf.as_mut_ptr(),
                        act_pad.device_pointer().cu_deviceptr(),
                        8.min(latent * 16),
                        stream,
                    )
                }
                .expect("act row D2H");
                stream.synchronize().expect("sync");
                buf.as_slice()[..8.min(latent * 16)].to_vec()
            };
            let a: Vec<String> = actrow[..8].iter().map(|v| format!("{v:.5}")).collect();
            eprintln!("NEMO-BRIDGE act-3 slot0: [{}]", a.join(","));
        }

        // -- pinned D2H of the [r, latent] rows (row i ↔ slot_idx[i]) ------
        let routed_host: Vec<f32> = {
            let mut pr = self.pinned_routed.borrow_mut();
            let buf = pr.as_mut().expect("pinned routed");
            unsafe {
                cuda_core::memcpy_dtoh_async::<f32>(
                    buf.as_mut_ptr(),
                    routed.device_pointer().cu_deviceptr(),
                    r * latent,
                    stream,
                )
                .expect("nemo-gpu: routed D2H");
            }
            stream.synchronize().expect("nemo-gpu: stream sync");
            buf.as_slice()[..r * latent].to_vec()
        };
        if prof {
            // the D2H + the sync (the tail crossing) — timed to the fold
            self.bx_d2h.set(self.bx_d2h.get() + t_prof.elapsed().as_micros() as u64);
            self.bx_steps.set(self.bx_steps.get() + 1);
            t_prof = std::time::Instant::now();
        }
        Some(routed_host)
    }

    /// The scalar accurate tier (the default): slot-major pack -> the
    /// repacked-layout scalar rows-GEMV per projection -> device clamp ->
    /// pinned D2H. No grouping, no activation quantization -- f32
    /// activations, the ggml-faithful per-row scales, the probe-verified
    /// numerics class. Returns the [r, latent] rows (row i ↔
    /// slot_idx[i]); the caller folds.
    #[allow(clippy::too_many_arguments)]
    fn moe_experts_scalar(
        &self,
        blob: &NemoMoeBlobs,
        lat: &[f32],
        slot_idx: &[usize],
        slot_expert: &[u32],
        m: usize,
        topk: usize,
        r: usize,
        latent: usize,
        f: usize,
        relu_clamp: f32,
    ) -> Option<Vec<f32>> {
        let _ = m;
        let stream = &self.stream;
        self.ensure_mma_scratch(r.max(1) * 16, r, latent, f)?;
        let x_f32 = self.mma_x_f32.borrow().clone();
        let act_pad = self.mma_act_pad.borrow().clone();
        let routed = self.mma_routed.borrow().clone();
        let ids_dev = self.mma_row_src.borrow().clone();

        // pack + H2D (pinned)
        {
            let mut px = self.pinned_x.borrow_mut();
            if px.as_ref().map(|b| b.len() < r * latent).unwrap_or(true) {
                *px = Some(
                    cuda_core::PinnedHostBuffer::zeroed(&self.ctx, r * latent)
                        .expect("nemo-gpu: pinned x staging"),
                );
            }
            let buf = px.as_mut().expect("pinned x");
            {
                let slice = buf.as_mut_slice();
                for i in 0..r {
                    let base = i * latent;
                    let t_of = slot_idx[i] / topk;
                    slice[base..base + latent]
                        .copy_from_slice(&lat[t_of * latent..(t_of + 1) * latent]);
                }
            }
            let mut pi = self.pinned_ids.borrow_mut();
            if pi.as_ref().map(|b| b.len() < r).unwrap_or(true) {
                *pi = Some(
                    cuda_core::PinnedHostBuffer::zeroed(&self.ctx, r)
                        .expect("nemo-gpu: pinned ids staging"),
                );
            }
            let ibuf = pi.as_mut().expect("pinned ids");
            {
                let slice = ibuf.as_mut_slice();
                for (i, &e) in slot_expert.iter().enumerate() {
                    slice[i] = e as i32;
                }
            }
            unsafe {
                cuda_core::memcpy_htod_async::<f32>(
                    x_f32.device_pointer().cu_deviceptr(),
                    buf.as_ptr(),
                    r * latent,
                    stream,
                )
                .expect("nemo-gpu: x H2D");
                cuda_core::memcpy_htod_async::<i32>(
                    ids_dev.device_pointer().cu_deviceptr(),
                    ibuf.as_ptr(),
                    r,
                    stream,
                )
                .expect("nemo-gpu: ids H2D");
            }
        }
        let x_v: Arc<Tensor<f32>> = Arc::new(unsafe {
            Tensor::<f32>::borrow_raw_parts(
                x_f32.device_pointer().cu_deviceptr(),
                self.ctx.clone(),
                vec![(r * latent) as i32],
                vec![1],
            )
        });
        let ids_v: Arc<Tensor<i32>> = Arc::new(unsafe {
            Tensor::<i32>::borrow_raw_parts(
                ids_dev.device_pointer().cu_deviceptr(),
                self.ctx.clone(),
                vec![r as i32],
                vec![1],
            )
        });
        if std::env::var("NEMO_LADDER").is_ok() {
            // x-pack + device roundtrip verify: the pinned pack vs lat and
            // the device copy vs the pinned pack
            let pinned_first: Vec<f32> = {
                let px = self.pinned_x.borrow();
                let b = px.as_ref().expect("pinned x");
                b.as_slice()[..8.min(latent)].to_vec()
            };
            let lat_first: Vec<f32> = lat[..8.min(latent)].to_vec();
            let dev_first: Vec<f32> = {
                let mut tmp = vec![0f32; 8.min(latent)];
                unsafe {
                    cuda_core::memcpy_dtoh_async::<f32>(
                        tmp.as_mut_ptr(),
                        x_f32.device_pointer().cu_deviceptr(),
                        tmp.len(),
                        stream,
                    )
                }
                .expect("x roundtrip");
                stream.synchronize().expect("sync");
                tmp
            };
            let ids_dev_first: Vec<i32> = {
                let mut tmp = vec![0i32; r.min(4)];
                unsafe {
                    cuda_core::memcpy_dtoh_async::<i32>(
                        tmp.as_mut_ptr(),
                        ids_dev.device_pointer().cu_deviceptr(),
                        tmp.len(),
                        stream,
                    )
                }
                .expect("ids roundtrip");
                stream.synchronize().expect("sync");
                tmp
            };
            eprintln!(
                "NEMO-XPACK lat={lat_first:?}\n  pinned={pinned_first:?}\n  dev={dev_first:?}\n  ids={ids_dev_first:?} (want {:?})",
                &slot_expert[..r.min(4)]
            );
        }
        // exact act/routed views
        let act_v: Tensor<f32> = unsafe {
            Tensor::<f32>::borrow_raw_parts(
                act_pad.device_pointer().cu_deviceptr(),
                self.ctx.clone(),
                vec![(r * f) as i32],
                vec![1],
            )
        };
        let routed_v: Tensor<f32> = unsafe {
            Tensor::<f32>::borrow_raw_parts(
                routed.device_pointer().cu_deviceptr(),
                self.ctx.clone(),
                vec![(r * latent) as i32],
                vec![1],
            )
        };
        let up = self
            .mxfp4
            .rows_gemm_repacked_into(&act_v, &x_v, &blob.up_flat, &ids_v, r, f, latent)
            .expect("nemo-gpu: scalar up");
        if std::env::var("NEMO_LADDER").is_ok() {
            let mut pre = vec![0f32; 8];
            unsafe {
                cuda_core::memcpy_dtoh_async::<f32>(
                    pre.as_mut_ptr(),
                    up.device_pointer().cu_deviceptr(),
                    8,
                    stream,
                )
            }
            .expect("pre-clamp D2H");
            stream.synchronize().expect("sync");
            eprintln!("NEMO-PRECLAMP up[0..8]={pre:?}");
            // THE NUCLEAR BISECT: the host-side expected GEMV for slot 0
            // (nn=0..7) read DIRECTLY from the staged host bytes at the
            // kernel's own computed offsets
            let kb = blob.up_kb;
            let row_bytes = kb * 17;
            let e0 = slot_expert[0] as usize;
            for nn in 0..2usize {
                // the kernel's byte offsets for (e0, nn): data at
                // layer_base + e0*n*f*row_bytes... we need layer_base --
                // recompute it from the blob order the same way the
                // staging was written: moe ordinal -> offset
                let ord0 = self
                    .moe_layers
                    .iter()
                    .position(|&l| l == self.moe_layers[0])
                    .unwrap_or(0);
                let _ = ord0;
                // THE FIRST MoE LAYER ONLY (the ladder dumps layer 3 =
                // ordinal 0? moe_layers[0] is the first MoE layer = layer
                // 3): its up blob starts at staging offset 0
                let base = 0usize; // layer-3 up is the FIRST blob staged
                let row_off = base + (e0 * blob.up_n + nn) * row_bytes;
                let staged_row = unsafe {
                    std::slice::from_raw_parts(
                        (self.staging_base as *const u8).add(row_off),
                        row_bytes,
                    )
                };
                // dequant row (repacked: data at [0..kb*16], scales at
                // [kb*16..]) and dot with the row-0 activation
                let t_of = slot_idx[0] / topk;
                let lat_row = &lat[t_of * latent..(t_of + 1) * latent];
                let mut expect_vals = vec![0f32; 1];
                let mut acc = 0.0f64;
                for b in 0..kb {
                    let e_byte = staged_row[kb * 16 + b];
                    let d = if e_byte == 0 {
                        f32::from_bits(0x00200000)
                    } else {
                        f32::from_bits((e_byte as u32) << 23) * 0.5
                    };
                    for j in 0..16 {
                        let byte = staged_row[b * 16 + j];
                        let lo = (byte & 0xF) as usize;
                        let hi = (byte >> 4) as usize;
                        let kv = |nib: usize| -> f32 {
                            let m = (nib & 1) as u32;
                            let e2 = ((nib >> 1) & 3) as u32;
                            let v = if e2 == 0 { m } else { ((2 + m) << e2) >> 1 };
                            let sign = if nib & 8 != 0 { -1.0f32 } else { 1.0 };
                            sign * (f32::from_bits(0x4B000000 | v) - 8388608.0)
                        };
                        acc += (kv(lo) * d * lat_row[b * 32 + j]) as f64;
                        acc += (kv(hi) * d * lat_row[b * 32 + 16 + j]) as f64;
                    }
                }
                expect_vals[0] = acc as f32;
                eprintln!(
                    "NEMO-NUCLEAR nn={nn}: kernel={:.6} host_staged={:.6} (e0={e0} row_off={row_off})",
                    pre[nn], expect_vals[0]
                );
            }
        }
        self.mxfp4
            .relu_clamp_sq(&up, relu_clamp, r * f)
            .expect("nemo-gpu: scalar clamp");
        if std::env::var("NEMO_LADDER").is_ok() {
            let mut post = vec![0f32; 8];
            unsafe {
                cuda_core::memcpy_dtoh_async::<f32>(
                    post.as_mut_ptr(),
                    up.device_pointer().cu_deviceptr(),
                    8,
                    stream,
                )
            }
            .expect("post-clamp D2H");
            stream.synchronize().expect("sync");
            eprintln!("NEMO-POSTCLAMP up[0..8]={post:?}");
        }
        let out = self
            .mxfp4
            .rows_gemm_repacked_into(&routed_v, &up, &blob.down_flat, &ids_v, r, latent, f)
            .expect("nemo-gpu: scalar down");
        // pinned D2H of the [r, latent] rows (row i ↔ slot_idx[i])
        let routed_host: Vec<f32> = {
            let mut pr = self.pinned_routed.borrow_mut();
            if pr.as_ref().map(|b| b.len() < r * latent).unwrap_or(true) {
                *pr = Some(
                    cuda_core::PinnedHostBuffer::zeroed(&self.ctx, r * latent)
                        .expect("nemo-gpu: pinned routed staging"),
                );
            }
            let buf = pr.as_mut().expect("pinned routed");
            unsafe {
                cuda_core::memcpy_dtoh_async::<f32>(
                    buf.as_mut_ptr(),
                    out.device_pointer().cu_deviceptr(),
                    r * latent,
                    stream,
                )
                .expect("nemo-gpu: routed D2H");
            }
            stream.synchronize().expect("nemo-gpu: stream sync");
            buf.as_slice()[..r * latent].to_vec()
        };
        Some(routed_host)
    }

    fn ensure_mma_scratch(
        &self,
        g16: usize,
        r: usize,
        latent: usize,
        f: usize,
    ) -> Option<()> {
        let mut cap = self.r_capacity.borrow_mut();
        if *cap >= g16 {
            return Some(());
        }
        let stream = &self.stream;
        let mk_f32 = |n: usize| -> Arc<Tensor<f32>> {
            Arc::new(
                cutile::api::zeros::<f32>(&[n])
                    .sync_on(stream)
                    .expect("nemo-gpu: mma scratch alloc"),
            )
        };
        let mk_u8 = |n: usize| -> Arc<Tensor<u8>> {
            Arc::new(
                cutile::api::zeros::<u8>(&[n])
                    .sync_on(stream)
                    .expect("nemo-gpu: mma scratch alloc"),
            )
        };
        let mk_i32 = |n: usize| -> Arc<Tensor<i32>> {
            Arc::new(
                cutile::api::zeros::<i32>(&[n])
                    .sync_on(stream)
                    .expect("nemo-gpu: mma scratch alloc"),
            )
        };
        // clone-out first: RefCell::replace while borrow() is live panics
        let grows: Vec<(&std::cell::RefCell<Arc<Tensor<f32>>>, usize)> = vec![
            (&self.mma_x_f32, g16 * latent),
            (&self.mma_act_pad, g16 * f),
            (&self.mma_routed_pad, g16 * latent),
            (&self.mma_routed, r.max(1) * latent),
        ];
        for (cell, want) in grows {
            let cur = cell.borrow().clone();
            if cur.size() < want {
                *cell.borrow_mut() = mk_f32(want);
            }
        }
        let grows_u8: Vec<(&std::cell::RefCell<Arc<Tensor<u8>>>, usize)> = vec![
            (&self.mma_x_packed, g16 * latent / 2),
            (&self.mma_x_scales, g16 * latent / 32),
            (&self.mma_act_packed, g16 * f / 2),
            (&self.mma_act_scales, g16 * f / 32),
        ];
        for (cell, want) in grows_u8 {
            let cur = cell.borrow().clone();
            if cur.size() < want {
                *cell.borrow_mut() = mk_u8(want);
            }
        }
        for (cell, want) in [
            (&self.mma_group_expert, g16 / 16),
            (&self.mma_row_src, r.max(1)),
        ] {
            let cur = cell.borrow().clone();
            if cur.size() < want {
                *cell.borrow_mut() = mk_i32(want);
            }
        }
        *cap = g16;
        Some(())
    }
}

/// Host twin of the device quantizer (one 32-element block, GGML split
/// nibbles + UE8M0) -- the ladder's A/B reference.
fn host_quantize_mxfp4_block(block: &[f32]) -> (Vec<u8>, Vec<u8>) {
    use tempura_kernels::mxfp4::{compute_ue8m0_scale, ue8m0_to_f32};
    let e = compute_ue8m0_scale(block);
    let s = ue8m0_to_f32(e);
    let mut q = vec![0f32; 32];
    for i in 0..32 {
        let v = if s > 0.0 { block[i] / s } else { 0.0 };
        // nearest E2M1 magnitude (the CPU reference ladder)
        let a = v.abs().min(6.0);
        let mags = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let mut best = 0usize;
        let mut bd = a;
        for (i2, &m) in mags.iter().enumerate().skip(1) {
            let d = (a - m).abs();
            if d < bd {
                bd = d;
                best = i2;
            }
        }
        let nib = if v < 0.0 { best | 8 } else { best };
        q[i] = nib as f32;
    }
    let mut packed = vec![0u8; 16];
    for j in 0..16 {
        let lo = q[j] as u8;
        let hi = q[j + 16] as u8;
        packed[j] = lo | (hi << 4);
    }
    (packed, vec![e])
}

/// Bisect: env TEMPURA_NO_NEMO_GPU=1 disables the bridge (the pure-CPU
/// rung-1 path) even when the handle is initialized.
pub fn nemo_gpu_enabled() -> bool {
    std::env::var("TEMPURA_NO_NEMO_GPU").as_deref() != Ok("1")
}
