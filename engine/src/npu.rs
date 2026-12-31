//! The zeolite-compiled-blob forward (the ppl gate's npu device arm, #26).
//!
//! `ZeoliteBlobModel` implements `InferenceModel` by driving a
//! static-window stateless genai blob (the OpenVINO NPU genai export
//! compiled by zeolite, byte-identical to Intel's own compiler) through
//! zeolite's translated exec path -- the same surface `zeolite exec-graph`
//! runs: `Graph` -> HPI -> `VPUXLoader::load` -> `VpuInferenceExecute` ->
//! queue -> KMD on `/dev/accel/accel0`.
//!
//! THE BLOB CONTRACT (pinned from the Qwen2.5-1.5B-Instruct int4-ov genai
//! IR; the general static-window stateless form):
//!   - decode shape: `input_ids` [1,1], `position_ids` [1,1],
//!     `attention_mask` [1, W] (W = past window + 1),
//!     `past_key_values.N.{key,value}` [1, H_kv, W-1, D] per layer;
//!     outputs `present.N.{key,value}` [1, H_kv, W, D] + logits
//!     [1, 1, vocab].
//!   - the K/V sequence the attention sees is `cat(past, new)` -- W slots;
//!     `present` is the FULL cat, so the host feeds back
//!     `present[:, :, 1:, :]` (the ROLLING window: the newest token always
//!     lands at the window's last slot).
//!   - the mask VALUES are the only validity gate (the graph's triu/arange
//!     template degenerates to zero for the static decode form): slot j is
//!     visible iff `attention_mask[j] != 0`, and slot j of the cat holds
//!     logical position `j - (W - 1) + p` -- so at logical position p the
//!     mask is `[0] * (W-1-p) ++ [1] * (p+1)` (right-anchored).
//!   - `position_ids` = the absolute logical position of the new token
//!     (RoPE angle).
//!
//! v1 driver contract (#52 serving): `forward()` starts a FRESH context
//! iff the session sits at position 0 (the ppl eval's fresh-session-per-
//! chunk protocol), and CONTINUES otherwise (serving's chunked prefill).
//! The blob's generate form is one-token-per-exec either way. The
//! carried KV window is swapped per session (park/restore keyed on the
//! session's lazily-assigned `npu_sid`). That is exactly the ppl eval's
//! chunk protocol (prefill `first+1`, then single-token decode steps) --
//! the same `engine::eval::perplexity` scoring every other arm runs --
//! and the serving path's chunked prefill + decode.

use std::os::raw::c_void;
use std::sync::{Arc, Mutex};

use zeolite::elf_parser::{
    Graph, GraphArgumentProperties, GraphDesc, ZeGraphArgumentPrecision, ZeGraphArgumentType,
    ZeGraphFormat,
};
use zeolite::vpu::buffer_object::{BoType, Location};
use zeolite::vpu::command::inference_execute::VpuInferenceExecute;
use zeolite::vpu::command::job::VpuJob;
use zeolite::vpu::command_queue::{self, Priority, VpuDeviceQueue};
use zeolite::vpu::device_context::VpuDeviceContext;
use zeolite::vpu::device_factory::DeviceFactory;
use zeolite::vpu::driver_api::VpuDriverApi;
use zeolite::vpu::os_interface::{OsInterface, OsInterfaceImp};
use zeolite::vpux_hpi;

use crate::config::ModelConfig;
use crate::model::InferenceModel;
use crate::session::InferenceSession;

const TIMEOUT_MS: u64 = 60_000;

fn cstr(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

fn prec_size(p: ZeGraphArgumentPrecision) -> Option<usize> {
    use ZeGraphArgumentPrecision::*;
    Some(match p {
        Fp64 | Uint64 | Int64 => 8,
        Fp32 | Uint32 | Int32 => 4,
        Fp16 | Bf16 | Uint16 | Int16 => 2,
        Uint8 | Int8 => 1,
        _ => return None,
    })
}

fn elem_count(prop: &GraphArgumentProperties) -> Option<u64> {
    let n = prop.dims_count as usize;
    if n > prop.dims.len() {
        return None;
    }
    let mut elems: u64 = 1;
    for &d in &prop.dims[..n] {
        if d == 0 {
            return None;
        }
        elems = elems.checked_mul(d as u64)?;
    }
    Some(elems)
}

fn dims_of(prop: &GraphArgumentProperties) -> Vec<u64> {
    prop.dims[..prop.dims_count as usize]
        .iter()
        .map(|&d| d as u64)
        .collect()
}

/// One bound argument: host-mapped device buffer + geometry.
struct ArgBuf {
    ptr: *mut c_void,
    size: usize,
    prec: ZeGraphArgumentPrecision,
}

/// The resolved argument roles (indices into the blob's argument table).
struct Roles {
    ids: usize,
    pos: usize,
    mask: usize,
    past: Vec<(usize, usize)>,
    present: Vec<(usize, usize)>,
    /// LFM2.5-class conv cache (#52 rung 3 / LLM Compressor campaign):
    /// `cache_params.past.conv.N` inputs, indexed by conv-block index.
    /// Empty on attention-only blobs (the Qwen class).
    conv_past: Vec<usize>,
    /// The conv present outputs (`.../conv/aten::copy_/Broadcast`),
    /// parallel to `conv_past`.
    conv_present: Vec<usize>,
    past_slots: usize,
    window: usize,
    kv_heads: usize,
    head_dim: usize,
    logits: usize,
    logits_len: usize,
}

/// The per-(model, device) runtime. Guarded by a Mutex: `InferenceModel::
/// forward` takes `&self` and the eval drives it single-threaded, but the
/// trait demands Send + Sync. The raw BO pointers and the queue are only
/// touched under that lock, so the whole runtime is Send by construction.
struct BlobRuntime {
    ctx: Arc<VpuDeviceContext>,
    graph: Graph,
    queue: Box<dyn VpuDeviceQueue>,
    bufs: Vec<ArgBuf>,
    ids: usize,
    pos: usize,
    mask: usize,
    past: Vec<(usize, usize)>,
    present: Vec<(usize, usize)>,
    /// LFM2.5 conv cache (see Roles::conv_past); empty on Qwen-class
    /// blobs.
    conv_past: Vec<usize>,
    conv_present: Vec<usize>,
    past_slots: usize,
    window: usize,
    kv_heads: usize,
    head_dim: usize,
    logits: usize,
    logits_len: usize,
    /// current logical position (0-based, context-relative)
    position: u64,
    steps: u64,
    /// #52 serving: the session whose carried window is live in the
    /// blob's past-KV buffers (sessions drive the runtime one at a
    /// time; the engine task is single-threaded).
    owner: Option<u64>,
    /// Parked carried windows of switched-out sessions (FIFO; capped --
    /// a long-lived server would otherwise retain one window's bytes
    /// per session forever).
    parked: Vec<(u64, Vec<u8>)>,
    /// #52 serving: session-id counter (assigned lazily in forward).
    next_sid: u64,
    /// one-shot latch for TEMPURA_NPU_DUMP_STATE (dump once per process)
    dump_tag: u32,
    /// input arg indices in blob order (the exec-graph in-DIR naming)
    input_indices: Vec<usize>,
}

// The BO raw pointers and the driver queue are confined to the Mutex'd
// runtime; nothing else holds them. This makes ZeoliteBlobModel (Mutex<
// Option<BlobRuntime>>) Send + Sync as InferenceModel demands.
unsafe impl Send for BlobRuntime {}

impl BlobRuntime {
    /// Input arg indices in the blob's declaration order (== exec-graph's
    /// in-DIR input{k}.bin ordinal).
    fn input_order(&self) -> Vec<usize> {
        self.input_indices.clone()
    }

    /// Write `v` into an integer-scalar input at the arg's declared device
    /// precision (the int4-ov export declares i64; the blob is the truth).
    fn write_int(&self, i: usize, v: i64) {
        let a = &self.bufs[i];
        unsafe {
            match a.prec {
                ZeGraphArgumentPrecision::Int64 | ZeGraphArgumentPrecision::Uint64 => {
                    *(a.ptr as *mut i64) = v;
                }
                ZeGraphArgumentPrecision::Int32 | ZeGraphArgumentPrecision::Uint32 => {
                    *(a.ptr as *mut i32) = v as i32;
                }
                p => panic!("npu: integer input arg[{i}] has precision {p:?}"),
            }
        }
    }

    /// The right-anchored window mask: cat slot j is visible iff
    /// `j - (window - 1) + position >= 0`.
    fn write_mask(&self, position: u64) {
        let a = &self.bufs[self.mask];
        let w = self.window;
        let p = position.min(w as u64 - 1);
        let first_visible = (w as u64) - (p + 1); // = window-1-p
        unsafe {
            match a.prec {
                ZeGraphArgumentPrecision::Int64 | ZeGraphArgumentPrecision::Uint64 => {
                    let m = a.ptr as *mut i64;
                    for j in 0..w {
                        *m.add(j) = if (j as u64) >= first_visible { 1 } else { 0 };
                    }
                }
                ZeGraphArgumentPrecision::Int32 | ZeGraphArgumentPrecision::Uint32 => {
                    let m = a.ptr as *mut i32;
                    for j in 0..w {
                        *m.add(j) = if (j as u64) >= first_visible { 1 } else { 0 };
                    }
                }
                p => panic!("npu: attention_mask has precision {p:?}"),
            }
        }
    }

    /// Zero every past-KV input buffer (fresh context) and, on
    /// LFM2.5-class blobs, every conv cache input (the conv state is
    /// part of the carried context).
    fn reset_kv(&mut self) {
        for &(k, v) in &self.past {
            for i in [k, v] {
                let a = &self.bufs[i];
                unsafe { std::ptr::write_bytes(a.ptr as *mut u8, 0, a.size) };
            }
        }
        for &i in &self.conv_past {
            let a = &self.bufs[i];
            unsafe { std::ptr::write_bytes(a.ptr as *mut u8, 0, a.size) };
        }
        self.position = 0;
    }

    /// Save the live carried window (the past-KV input buffers, in
    /// layer-major K-then-V order, then the conv cache buffers in
    /// conv-block order) as the parked state of session `sid`
    /// -- a session switch-out. FIFO-capped.
    fn park(&mut self, sid: u64) {
        let mut state = Vec::new();
        for &(k, v) in &self.past {
            for i in [k, v] {
                let a = &self.bufs[i];
                let bytes =
                    unsafe { std::slice::from_raw_parts(a.ptr as *const u8, a.size) };
                state.extend_from_slice(bytes);
            }
        }
        for &i in &self.conv_past {
            let a = &self.bufs[i];
            let bytes =
                unsafe { std::slice::from_raw_parts(a.ptr as *const u8, a.size) };
            state.extend_from_slice(bytes);
        }
        if self.parked.len() >= 16 {
            self.parked.remove(0);
        }
        self.parked.push((sid, state));
    }

    /// Restore a parked carried window into the past-KV input buffers
    /// (a session switch-in). The size must match the live geometry --
    /// a mismatch is a binding corruption class, fail loudly.
    fn unpark(&mut self, state: &[u8]) {
        let mut off = 0usize;
        for &(k, v) in &self.past {
            for i in [k, v] {
                let a = &self.bufs[i];
                let end = off + a.size;
                assert!(
                    end <= state.len(),
                    "npu: parked state too short at arg[{i}] ({end} > {})",
                    state.len()
                );
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        state[off..end].as_ptr(),
                        a.ptr as *mut u8,
                        a.size,
                    );
                }
                off = end;
            }
        }
        for &i in &self.conv_past {
            let a = &self.bufs[i];
            let end = off + a.size;
            assert!(
                end <= state.len(),
                "npu: parked state too short at conv arg[{i}] ({end} > {})",
                state.len()
            );
            unsafe {
                std::ptr::copy_nonoverlapping(
                    state[off..end].as_ptr(),
                    a.ptr as *mut u8,
                    a.size,
                );
            }
            off = end;
        }
        assert_eq!(off, state.len(), "npu: parked state has trailing bytes");
    }

    /// `present -> past` shift: past[h] = present[h][1:] per KV head (the
    /// rolling window -- the newest token keeps landing at the last slot).
    fn roll_kv(&self) {
        let past_stride = self.past_slots * self.head_dim; // elems per head
        let win_stride = self.window * self.head_dim;
        for layer in 0..self.past.len() {
            for kv in 0..2 {
                let (pi, qi) = if kv == 0 {
                    (self.present[layer].0, self.past[layer].0)
                } else {
                    (self.present[layer].1, self.past[layer].1)
                };
                let psz = prec_size(self.bufs[pi].prec).expect("present precision");
                let qsz = prec_size(self.bufs[qi].prec).expect("past precision");
                assert_eq!(psz, qsz, "npu: past/present precision mismatch");
                let esz = psz;
                unsafe {
                    for h in 0..self.kv_heads {
                        let dst = (self.bufs[qi].ptr as *mut u8).add(h * past_stride * esz);
                        let src = (self.bufs[pi].ptr as *const u8)
                            .add(h * win_stride * esz + self.head_dim * esz);
                        std::ptr::copy_nonoverlapping(src, dst, past_stride * esz);
                    }
                }
            }
        }
    }

    /// One decode exec: stage the inputs, run, read back logits + roll the
    /// KV window. Returns the logits at the fed position.
    fn step(&mut self, token: u32) -> Vec<f32> {
        let position = self.position;
        if position + 1 > self.window as u64 {
            panic!(
                "npu: logical position {position} exceeds the blob's static window {} \
                 (n_ctx must be <= window)",
                self.window
            );
        }
        self.write_int(self.ids, token as i64);
        self.write_int(self.pos, position as i64);
        self.write_mask(position);

        // TEMPURA_NPU_DUMP_STATE=<dir> + TEMPURA_NPU_DUMP_AT=<pos>: at
        // chunk-relative position <pos>, write every input buffer to
        // <dir>/input{k}.bin (the exec-graph in-DIR format) -- the
        // loop-carried state, one-shot-able through `zeolite exec-graph`
        // for bridge-vs-device attribution.
        if let (Ok(dir), Ok(at)) = (
            std::env::var("TEMPURA_NPU_DUMP_STATE"),
            std::env::var("TEMPURA_NPU_DUMP_AT"),
        ) {
            if position == at.parse::<u64>().unwrap_or(u64::MAX) && self.dump_tag == 0 {
                self.dump_tag = 1;
                let _ = std::fs::create_dir_all(&dir);
                let mut k = 0usize;
                for i in self.input_order() {
                    let a = &self.bufs[i];
                    let bytes = unsafe {
                        std::slice::from_raw_parts(a.ptr as *const u8, a.size)
                    };
                    let _ = std::fs::write(format!("{dir}/input{k}.bin"), bytes);
                    k += 1;
                }
                eprintln!(
                    "  [npu] dumped {k} input buffers at position {position} to {dir}"
                );
            }
        }

        // The OV runtime's own per-step patching: each exec re-allocates the
        // execute command against the same bound user buffers.
        let cmd: Arc<VpuInferenceExecute> = self
            .graph
            .allocate_graph_execute_command(None)
            .expect("npu: createInferenceExecuteCommand failed");
        let mut job = VpuJob::new(self.ctx.clone());
        assert!(job.append_command(cmd), "npu: append command failed");
        assert!(job.close_commands(), "npu: close commands failed");
        let preemption = if self.ctx.is_preemption_buffer_supported() {
            self.ctx.preemption_cache_acquire()
        } else {
            None
        };
        assert!(job.update_on_submit(), "npu: update on submit failed");
        if let Some(preempt) = &preemption {
            job.add_preemption_buffer(preempt);
        }
        if !self.queue.submit(&mut job) {
            panic!("npu: queue submit failed");
        }
        let deadline = monotonic_deadline_ns(TIMEOUT_MS);
        assert!(
            job.wait_for_completion(deadline),
            "npu: waitForCompletion failed (deadline {TIMEOUT_MS} ms)"
        );
        if !job.is_success() {
            panic!(
                "npu: job status {} (DEVICE_LOST class -- check the mask/window convention)",
                job.get_status()
            );
        }

        // logits: f32 [1, 1, vocab] (the blob's own declared precision).
        let la = &self.bufs[self.logits];
        let mut logits = vec![0f32; self.logits_len];
        match la.prec {
            ZeGraphArgumentPrecision::Fp32 => unsafe {
                std::ptr::copy_nonoverlapping(
                    la.ptr as *const f32,
                    logits.as_mut_ptr(),
                    self.logits_len,
                );
            },
            p => panic!("npu: logits precision {p:?} unsupported (want Fp32)"),
        }

        self.roll_kv();
        // LFM2.5 conv cache: present -> past, verbatim (both sides are
        // [1, C, L_cache] -- the raw last-L-positions window, no roll;
        // buffer-size equality was validated at bind time).
        for (&p, &q) in self.conv_present.iter().zip(self.conv_past.iter()) {
            let (src, dst) = (&self.bufs[p], &self.bufs[q]);
            debug_assert_eq!(src.size, dst.size);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.ptr as *const u8,
                    dst.ptr as *mut u8,
                    src.size,
                );
            }
        }
        self.position += 1;
        self.steps += 1;
        logits
    }
}

/// TokenLogprob for a generated token: the sampled-probs log + the
/// top-N alternates (mirrors model.rs's private extract_logprob).
fn extract_logprob_blob(probs: &[f32], token_id: u32, top_n: usize) -> crate::model::TokenLogprob {
    let logprob = if probs[token_id as usize] > 0.0 {
        probs[token_id as usize].ln()
    } else {
        f32::NEG_INFINITY
    };
    let mut indexed: Vec<(u32, f32)> = probs
        .iter()
        .enumerate()
        .filter(|(_, &p)| p > 0.0)
        .map(|(i, &p)| (i as u32, p))
        .collect();
    indexed.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let top_logprobs: Vec<crate::model::TopLogprob> = indexed
        .iter()
        .take(top_n.min(20))
        .map(|&(id, p)| crate::model::TopLogprob {
            token_id: id,
            logprob: p.ln(),
        })
        .collect();
    crate::model::TokenLogprob {
        token_id,
        logprob,
        top_logprobs,
    }
}

/// VpuJob::wait_for_completion takes an absolute CLOCK_MONOTONIC deadline.
fn monotonic_deadline_ns(timeout_ms: u64) -> i64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec * 1_000_000_000 + ts.tv_nsec + (timeout_ms as i64) * 1_000_000
}

pub struct ZeoliteBlobModel {
    config: ModelConfig,
    rt: Mutex<Option<BlobRuntime>>,
    blob_path: String,
    blob_sha256: String,
    sampler: tempura_kernels::sampling::CpuSampler,
}

impl ZeoliteBlobModel {
    /// Load + initialize the compiled blob on `/dev/accel/accel0`. The
    /// graph's IO buffers are allocated from the blob's own argument
    /// metadata (never hardcoded) and bound by NAME, with geometry
    /// cross-checks -- the rung-2 positional-binding trap.
    pub fn load(blob_path: &str, config: ModelConfig) -> Result<ZeoliteBlobModel, String> {
        let blob_bytes =
            std::fs::read(blob_path).map_err(|e| format!("npu: read blob '{blob_path}': {e}"))?;
        use sha2::{Digest, Sha256};
        let mut hasher = Sha256::new();
        hasher.update(&blob_bytes);
        let blob_sha256 = format!("{:x}", hasher.finalize());

        // open_vpu_context (the exec-graph pattern)
        let osi: Arc<dyn OsInterface> = Arc::new(OsInterfaceImp);
        let devices = DeviceFactory::create_devices(osi.clone());
        if devices.is_empty() {
            return Err("npu: no VPU device found (need /dev/accel/accel0)".into());
        }
        let hw_info = devices[0].get_hw_info().clone();
        let drv_api = VpuDriverApi::open_driver_api("/dev/accel/accel0".to_string(), osi)
            .ok_or("npu: open driver api failed (no /dev/accel/accel0?)")?;
        let ctx: Arc<VpuDeviceContext> = Arc::new(VpuDeviceContext::new(drv_api, hw_info));

        let mut log = String::new();
        let mut graph = Graph::new(
            ctx.clone(),
            GraphDesc {
                format: ZeGraphFormat::Native,
                flags: 0,
                input: blob_bytes,
            },
        );
        let factory: zeolite::elf_parser::HostParsedInferenceFactory = vpux_hpi::hpi_factory;
        graph
            .initialize(&mut log, &factory)
            .map_err(|e| format!("npu: graph initialize failed: {e:?} (log: {log})"))?;

        let props: Vec<GraphArgumentProperties> = graph.argument_properties().to_vec();
        let input_indices: Vec<usize> = props
            .iter()
            .enumerate()
            .filter(|(_, p)| p.type_ == ZeGraphArgumentType::Input)
            .map(|(i, _)| i)
            .collect();
        if std::env::var("TEMPURA_NPU_DUMP_ARGS").is_ok() {
            for (i, prop) in props.iter().enumerate() {
                let kind = if prop.type_ == ZeGraphArgumentType::Input {
                    "IN "
                } else {
                    "OUT"
                };
                eprintln!(
                    "  [npu] arg[{i}] {kind} '{}' dims {:?} net {:?} dev {:?}",
                    cstr(&prop.name),
                    &prop.dims[..prop.dims_count as usize],
                    prop.network_precision,
                    prop.device_precision
                );
            }
        }
        let bufs = Self::alloc_buffers(&ctx, &props)?;
        let roles = Self::bind_roles(&props, &bufs)?;

        // The logits row must match the vocab we tokenize with, or
        // token_logprob indexes the wrong column.
        if roles.logits_len != config.vocab_size {
            return Err(format!(
                "npu: blob logits width {} != model vocab {} (wrong blob for this GGUF?)",
                roles.logits_len, config.vocab_size
            ));
        }

        // Bind the user pointers BEFORE parser_initialize (the
        // run_graph_blob order: sections land in NPU memory after the user
        // buffers exist).
        for (i, a) in bufs.iter().enumerate() {
            graph.set_argument_property(i as u32, a.ptr as usize);
        }
        graph
            .parser_initialize()
            .map_err(|e| format!("npu: parser initialize failed: {e:?}"))?;
        let queue = command_queue::create(
            ctx.as_ref(),
            Priority::Normal,
            command_queue::mode_flags::DEFAULT,
        )
        .ok_or("npu: VPUDeviceQueue::create failed")?;

        eprintln!(
            "  [npu] blob: {} args, window {}, {} layers x {} kv heads x dim {} (sha256 {blob_sha256})",
            props.len(),
            roles.window,
            roles.past.len(),
            roles.kv_heads,
            roles.head_dim,
        );
        let rt = BlobRuntime {
            ctx,
            graph,
            queue,
            bufs,
            ids: roles.ids,
            pos: roles.pos,
            mask: roles.mask,
            past: roles.past,
            present: roles.present,
            conv_past: roles.conv_past,
            conv_present: roles.conv_present,
            past_slots: roles.past_slots,
            window: roles.window,
            kv_heads: roles.kv_heads,
            head_dim: roles.head_dim,
            logits: roles.logits,
            logits_len: roles.logits_len,
            position: 0,
            steps: 0,
            owner: None,
            parked: Vec::new(),
            next_sid: 0,
            dump_tag: 0,
            input_indices,
        };
        Ok(ZeoliteBlobModel {
            config,
            rt: Mutex::new(Some(rt)),
            blob_path: blob_path.to_string(),
            blob_sha256,
            sampler: tempura_kernels::sampling::CpuSampler,
        })
    }

    /// The blob's static KV window (#52 serving: the context bound --
    /// a session's prompt + generation beyond this would roll the
    /// window into sliding semantics a server client does not expect;
    /// the server clamps max_seq_len to it).
    pub fn window(&self) -> usize {
        self.rt
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(|r| r.window))
            .unwrap_or(0)
    }

    pub fn blob_path(&self) -> &str {
        &self.blob_path
    }

    pub fn blob_sha256(&self) -> &str {
        &self.blob_sha256
    }

    /// Exec steps run since load (telemetry for the arm log).
    pub fn steps(&self) -> u64 {
        self.rt
            .lock()
            .map(|g| g.as_ref().map(|r| r.steps).unwrap_or(0))
            .unwrap_or(0)
    }

    fn alloc_buffers(
        ctx: &Arc<VpuDeviceContext>,
        props: &[GraphArgumentProperties],
    ) -> Result<Vec<ArgBuf>, String> {
        let mut bufs = Vec::with_capacity(props.len());
        for (i, prop) in props.iter().enumerate() {
            let elems = elem_count(prop).ok_or_else(|| {
                format!("npu: arg[{i}] '{}' has zero/dynamic dims", cstr(&prop.name))
            })?;
            let psz = prec_size(prop.device_precision).ok_or_else(|| {
                format!(
                    "npu: arg[{i}] '{}' unsupported device precision {:?}",
                    cstr(&prop.name),
                    prop.device_precision
                )
            })?;
            let size = (elems as usize) * psz;
            let ptr = ctx.create_mem_alloc(size, BoType::CACHED_DMA, Location::Internal);
            if ptr.is_null() {
                return Err(format!("npu: user buffer alloc failed for arg[{i}]"));
            }
            unsafe { std::ptr::write_bytes(ptr as *mut u8, 0, size) };
            bufs.push(ArgBuf {
                ptr,
                size,
                prec: prop.device_precision,
            });
        }
        Ok(bufs)
    }

    fn bind_roles(props: &[GraphArgumentProperties], bufs: &[ArgBuf]) -> Result<Roles, String> {
        let mut ids = None;
        let mut pos = None;
        let mut mask = None;
        let mut logits: Option<usize> = None;
        let mut past: Vec<(usize, usize)> = Vec::new();
        let mut present: Vec<(usize, usize)> = Vec::new();
        let mut conv_past: Vec<usize> = Vec::new();
        let mut conv_present: Vec<usize> = Vec::new();

        let mut set_kv = |table: &mut Vec<(usize, usize)>, layer: usize, is_key: bool, i: usize| {
            while table.len() <= layer {
                table.push((usize::MAX, usize::MAX));
            }
            if is_key {
                table[layer].0 = i;
            } else {
                table[layer].1 = i;
            }
        };

        // inputs: the xml parameter names survive compilation verbatim
        for (i, prop) in props.iter().enumerate() {
            if prop.type_ != ZeGraphArgumentType::Input {
                continue;
            }
            let name = cstr(&prop.name);
            if name.contains("input_ids") {
                ids = Some(i);
            } else if name.contains("position_ids") {
                pos = Some(i);
            } else if name.contains("attention_mask") {
                mask = Some(i);
            } else if name.starts_with("past_key_values.") {
                let parts: Vec<&str> = name.split('.').collect();
                if parts.len() != 3 || !matches!(parts[2], "key" | "value") {
                    return Err(format!("npu: unparseable KV input name '{name}'"));
                }
                let layer: usize = parts[1]
                    .parse()
                    .map_err(|_| format!("npu: bad layer index in '{name}'"))?;
                set_kv(&mut past, layer, parts[2] == "key", i);
            } else if name.starts_with("cache_params.past.conv.") {
                // LFM2.5 conv cache input: cache_params.past.conv.N
                let idx: usize = name
                    .rsplit('.')
                    .next()
                    .and_then(|n| n.parse().ok())
                    .ok_or_else(|| format!("npu: bad conv index in '{name}'"))?;
                while conv_past.len() <= idx {
                    conv_past.push(usize::MAX);
                }
                conv_past[idx] = i;
            }
        }

        // The compiled blob renames the xml's present.N.{key,value} results
        // to the fused cat-layer names '__module.model.layers.N.self_attn/
        // aten::cat/Concat*' (Qwen) or '__module.model.model.layers.N.
        // self_attn/aten::to/Convert_{1,3}' (LFM2.5).  K/V is pinned per
        // layer by ARG ORDER (K first -- the xml's Result order) for BOTH
        // classes: the LFM Convert_{1,3} suffix INVERTS at one layer
        // (layer 14: K=Convert_3, V=Convert_1), so only the Qwen
        // Concat_2(K)/Concat_3(V) suffix is a cross-check (27 of 28
        // layers; the last layer's V lost its suffix to a compiler
        // fusion).
        let mut present_by_layer: Vec<Vec<(usize, String)>> = Vec::new();
        for (i, prop) in props.iter().enumerate() {
            if prop.type_ != ZeGraphArgumentType::Output {
                continue;
            }
            let name = cstr(&prop.name);
            if name.starts_with("present.") {
                let parts: Vec<&str> = name.split('.').collect();
                if parts.len() != 3 || !matches!(parts[2], "key" | "value") {
                    return Err(format!("npu: unparseable KV output name '{name}'"));
                }
                let layer: usize = parts[1]
                    .parse()
                    .map_err(|_| format!("npu: bad layer index in '{name}'"))?;
                set_kv(&mut present, layer, parts[2] == "key", i);
            } else if (name.starts_with("__module.model.layers.")
                // LFM2.5: the module path carries one extra level
                // (__module.model.model.layers.N...)
                || name.starts_with("__module.model.model.layers."))
                && name.contains("self_attn")
            {
                let d = dims_of(prop);
                if d.len() == 4 && d[3] != 0 {
                    let layer: usize = name
                        .strip_prefix("__module.model.layers.")
                        .or_else(|| name.strip_prefix("__module.model.model.layers."))
                        .and_then(|r| r.split('.').next())
                        .and_then(|n| n.parse().ok())
                        .ok_or_else(|| format!("npu: bad layer index in '{name}'"))?;
                    while present_by_layer.len() <= layer {
                        present_by_layer.push(Vec::new());
                    }
                    present_by_layer[layer].push((i, name));
                }
            } else if name.starts_with("__module.model.model.layers.")
                && name.contains("conv/aten::copy_/Broadcast")
            {
                // LFM2.5 conv present state: pair by the conv-block index
                // (the xml's cache_params.present.conv.N result, renamed
                // by the compiler to the copy_/Broadcast producer).
                let idx: usize = name
                    .strip_prefix("__module.model.model.layers.")
                    .and_then(|r| r.split('.').next())
                    .and_then(|n| n.parse().ok())
                    .ok_or_else(|| format!("npu: bad conv layer index in '{name}'"))?;
                while conv_present.len() <= idx {
                    conv_present.push(usize::MAX);
                }
                conv_present[idx] = i;
            } else {
                // the logits result: the widest non-KV output (vocab-class
                // last dim)
                let d = dims_of(prop);
                if *d.last().unwrap_or(&0) > 1024
                    && (logits.is_none() || bufs[i].size > bufs[logits.unwrap()].size)
                {
                    logits = Some(i);
                }
            }
        }
        for (layer, entries) in present_by_layer.iter().enumerate() {
            if entries.is_empty() {
                continue;
            }
            if entries.len() != 2 {
                return Err(format!(
                    "npu: layer {layer} has {} KV-shaped outputs (want exactly 2: K and V)",
                    entries.len()
                ));
            }
            let mut sorted = entries.clone();
            sorted.sort_by_key(|(i, _)| *i);
            let (k, kname) = &sorted[0];
            let (v, vname) = &sorted[1];
            // suffix cross-check where the compiler kept it (27 of 28
            // layers): Concat_2 = the K cat, Concat_3 = the V cat
            if (kname.ends_with("Concat_2") && vname.ends_with("Concat_3"))
                || (kname.ends_with("Concat_3") && vname.ends_with("Concat_2"))
            {
                if !kname.ends_with("Concat_2") {
                    return Err(format!(
                        "npu: layer {layer} K/V order inverted by name ({kname} vs {vname})"
                    ));
                }
            }
            set_kv(&mut present, layer, true, *k);
            set_kv(&mut present, layer, false, *v);
        }
        // LFM2.5: the conv blocks punch holes into the model-layer
        // numbering, so the present outputs above are keyed by MODEL
        // layer (2,5,8,10,12,14) while the past_key_values.N inputs are
        // keyed by ATTENTION-layer ordinal (0..5 -- the xml's own
        // naming). On all-attention models (Qwen) the two keyings
        // coincide and this remap is the identity. Re-key the present
        // table onto the attention ordinals so past[p] pairs with
        // present[p].
        let attn_layers: Vec<usize> = present_by_layer
            .iter()
            .enumerate()
            .filter(|(_, e)| !e.is_empty())
            .map(|(l, _)| l)
            .collect();
        if attn_layers.len() != past.len() {
            return Err(format!(
                "npu: {} attention layers with present outputs vs {} past_key_values inputs",
                attn_layers.len(),
                past.len()
            ));
        }
        let remapped: Vec<(usize, usize)> = attn_layers
            .iter()
            .map(|&l| present[l])
            .collect();
        present = remapped;

        let ids = ids.ok_or("npu: no input_ids argument in the blob")?;
        let pos = pos.ok_or("npu: no position_ids argument in the blob")?;
        let mask = mask.ok_or("npu: no attention_mask argument in the blob")?;
        let logits = logits.ok_or("npu: no logits-class output argument in the blob")?;
        if past.is_empty()
            || past
                .iter()
                .any(|&(k, v)| k == usize::MAX || v == usize::MAX)
        {
            return Err("npu: incomplete past_key_values binding".into());
        }
        if present.is_empty()
            || present
                .iter()
                .any(|&(k, v)| k == usize::MAX || v == usize::MAX)
        {
            return Err("npu: incomplete present binding".into());
        }
        if past.len() != present.len() {
            return Err(format!(
                "npu: {} past layers vs {} present layers",
                past.len(),
                present.len()
            ));
        }

        // geometry from the blob's own declarations
        let pd = dims_of(&props[past[0].0]); // [1, H_kv, W-1, D]
        if pd.len() != 4 {
            return Err(format!("npu: past KV dims {pd:?} not 4-D"));
        }
        let (kv_heads, past_slots, head_dim) = (pd[1] as usize, pd[2] as usize, pd[3] as usize);
        let md = dims_of(&props[mask]); // [1, W]
        let window = *md.last().ok_or("npu: attention_mask has no dims")? as usize;
        if window != past_slots + 1 {
            return Err(format!(
                "npu: mask window {window} != past slots + 1 ({})",
                past_slots + 1
            ));
        }
        let logits_len = elem_count(&props[logits]).ok_or("npu: logits elem count")? as usize;

        // cross-check every layer's KV geometry (a heterogeneous binding
        // is a silent-corruption class)
        for layer in 0..past.len() {
            let want = |d: &[u64], want_seq: usize| -> bool {
                d.len() == 4
                    && d[1] == kv_heads as u64
                    && d[2] == want_seq as u64
                    && d[3] == head_dim as u64
            };
            let dk = dims_of(&props[past[layer].0]);
            let dv = dims_of(&props[past[layer].1]);
            let ek = dims_of(&props[present[layer].0]);
            let ev = dims_of(&props[present[layer].1]);
            if !(want(&dk, past_slots)
                && want(&dv, past_slots)
                && want(&ek, window)
                && want(&ev, window))
            {
                return Err(format!(
                    "npu: layer {layer} KV geometry mismatch: past {dk:?}/{dv:?} \
                     present {ek:?}/{ev:?} (want kv {kv_heads} x past {past_slots} \
                     / window {window} x {head_dim})"
                ));
            }
        }

        if elem_count(&props[ids]).unwrap_or(0) != 1 {
            return Err("npu: input_ids is not [1,1]".into());
        }
        if elem_count(&props[pos]).unwrap_or(0) != 1 {
            return Err("npu: position_ids is not [1,1]".into());
        }

        // LFM2.5 conv cache: both sides present and paired (a half-bound
        // conv cache is a silent-corruption class -- the state would
        // never accumulate). Attention-only blobs carry NEITHER side.
        // The present side is keyed by MODEL layer (holes at the
        // attention layers); the past side by CONV ordinal (0..9) --
        // remap like the KV table above.
        if conv_past.is_empty() != conv_present.is_empty() {
            return Err(format!(
                "npu: half-bound conv cache ({} past, {} present)",
                conv_past.len(),
                conv_present.len()
            ));
        }
        if !conv_past.is_empty() {
            let conv_layers: Vec<usize> = conv_present
                .iter()
                .enumerate()
                .filter(|(_, &i)| i != usize::MAX)
                .map(|(l, _)| l)
                .collect();
            if conv_layers.len() != conv_past.len() {
                return Err(format!(
                    "npu: {} conv layers with present outputs vs {} cache_params past inputs",
                    conv_layers.len(),
                    conv_past.len()
                ));
            }
            let remapped: Vec<usize> =
                conv_layers.iter().map(|&l| conv_present[l]).collect();
            conv_present = remapped;
            if conv_past.iter().any(|&i| i == usize::MAX)
                || conv_present.iter().any(|&i| i == usize::MAX)
            {
                return Err("npu: sparse conv cache binding".into());
            }
            for (idx, (&p, &q)) in conv_past.iter().zip(conv_present.iter()).enumerate() {
                if bufs[p].size != bufs[q].size {
                    return Err(format!(
                        "npu: conv {idx} past/present size mismatch ({} vs {})",
                        bufs[p].size, bufs[q].size
                    ));
                }
            }
        }

        Ok(Roles {
            ids,
            pos,
            mask,
            past,
            present,
            conv_past,
            conv_present,
            past_slots,
            window,
            kv_heads,
            head_dim,
            logits,
            logits_len,
        })
    }
}

impl InferenceModel for ZeoliteBlobModel {
    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn has_weights(&self) -> bool {
        true
    }

    fn forward(&self, session: &mut InferenceSession, token_ids: &[u32]) -> Vec<f32> {
        let mut guard = self.rt.lock().expect("npu runtime mutex");
        let rt = guard.as_mut().expect("npu runtime present");
        // #52 serving: the blob carries ONE session's KV window in its
        // own IO buffers. Sessions are identified lazily; a switch parks
        // the outgoing session's window and restores the incoming one
        // (the engine task drives all sessions sequentially on one
        // thread -- the swap is a serialize point, not a race). A
        // session seen for the first time starts from a fresh zero past.
        let sid = session.npu_sid.unwrap_or_else(|| {
            rt.next_sid += 1;
            session.npu_sid = Some(rt.next_sid);
            rt.next_sid
        });
        if rt.owner != Some(sid) {
            if let Some(prev) = rt.owner {
                rt.park(prev);
            }
            match rt.parked.iter().position(|(s, _)| *s == sid) {
                Some(idx) => {
                    let (_, state) = rt.parked.remove(idx);
                    rt.unpark(&state);
                }
                None => rt.reset_kv(),
            }
            rt.owner = Some(sid);
        }
        // Fresh context iff the session sits at position 0. This holds
        // BOTH protocols: the ppl eval's fresh-session-per-chunk (each
        // chunk starts a new session at 0) AND serving's chunked
        // prefill (chunks 2+ of a long prompt CONTINUE at position
        // > 0 -- the #26 v1 contract reset on every multi-token
        // forward, which would have re-zeroed the carried state
        // mid-prompt).
        if session.position == 0 {
            rt.reset_kv();
        }
        rt.position = session.position as u64;
        let mut logits = Vec::new();
        for &t in token_ids {
            logits = rt.step(t);
        }
        session.position += token_ids.len();
        logits
    }

    fn sample_from_logits(
        &self,
        logits: &[f32],
        params: &tempura_kernels::SamplingParams,
        session: &mut InferenceSession,
    ) -> u32 {
        // The same sampler machinery the CPU model runs (the fused
        // top-k-heap decode-path sampler, the exact full-path greedy
        // semantics) -- the serving path's sample_and_emit calls this.
        use tempura_kernels::Sampler as _;
        let sampler = &self.sampler;
        if params.temperature != 0.0 {
            let rng = &mut session.rng;
            if let Some(tok) = sampler.sample_from_logits(logits, params, Some(&mut *rng)) {
                return tok;
            }
            let mut probs = vec![0.0f32; logits.len()];
            sampler.apply(logits, &mut probs, params).unwrap();
            return sampler.sample_token(&probs, Some(rng));
        }
        let mut probs = vec![0.0f32; logits.len()];
        sampler.apply(logits, &mut probs, params).unwrap();
        sampler.sample_token(&probs, None)
    }

    fn generate(
        &self,
        session: &mut InferenceSession,
        token_ids: &[u32],
        max_new_tokens: usize,
        params: &tempura_kernels::SamplingParams,
        eos_token: Option<u32>,
    ) -> Vec<u32> {
        // The CpuModel::generate semantics on the blob's forward: greedy
        // = argmax (penalties are zero by the greedy definition); the
        // sampled arm applies penalties then samples (the fused path).
        if max_new_tokens == 0 {
            return Vec::new();
        }
        let greedy = params.temperature == 0.0
            && params.presence_penalty == 0.0
            && params.frequency_penalty == 0.0;
        let mut logits = self.forward(session, token_ids);
        let first = if greedy {
            crate::model::argmax(&logits)
        } else {
            self.sample_from_logits(&logits, params, session)
        };
        let mut generated = vec![first];
        while generated.len() < max_new_tokens {
            if eos_token == Some(*generated.last().unwrap()) {
                break;
            }
            let last = *generated.last().unwrap();
            logits = self.forward(session, &[last]);
            let tok = if greedy {
                crate::model::argmax(&logits)
            } else {
                params.apply_penalties(&mut logits, &generated);
                self.sample_from_logits(&logits, params, session)
            };
            generated.push(tok);
        }
        generated
    }

    fn generate_with_logprobs(
        &self,
        session: &mut InferenceSession,
        token_ids: &[u32],
        max_new_tokens: usize,
        params: &tempura_kernels::SamplingParams,
        eos_token: Option<u32>,
        top_n: usize,
    ) -> (Vec<u32>, Vec<crate::model::TokenLogprob>) {
        // Mirrors CpuModel::generate_with_logprobs: the greedy/sampled
        // loop + a TokenLogprob per generated token (top-N alternates).
        let mut generated = Vec::new();
        let mut logprobs = Vec::new();
        if max_new_tokens == 0 {
            return (generated, logprobs);
        }
        use tempura_kernels::Sampler as _;
        let mut logits = self.forward(session, token_ids);
        let mut probs = vec![0.0f32; logits.len()];
        self.sampler.apply(&logits, &mut probs, params).unwrap();
        let rng_ref: Option<&mut dyn rand::RngCore> = if params.temperature == 0.0 {
            None
        } else {
            Some(&mut session.rng)
        };
        let tok = self.sampler.sample_token(&probs, rng_ref);
        logprobs.push(extract_logprob_blob(&probs, tok, top_n));
        generated.push(tok);
        while generated.len() < max_new_tokens {
            if eos_token == Some(*generated.last().unwrap()) {
                break;
            }
            let last = *generated.last().unwrap();
            logits = self.forward(session, &[last]);
            params.apply_penalties(&mut logits, &generated);
            self.sampler.apply(&logits, &mut probs, params).unwrap();
            let rng_ref: Option<&mut dyn rand::RngCore> = if params.temperature == 0.0 {
                None
            } else {
                Some(&mut session.rng)
            };
            let tok = self.sampler.sample_token(&probs, rng_ref);
            logprobs.push(extract_logprob_blob(&probs, tok, top_n));
            generated.push(tok);
        }
        (generated, logprobs)
    }

    fn generate_with_callback(
        &self,
        session: &mut InferenceSession,
        token_ids: &[u32],
        max_new_tokens: usize,
        params: &tempura_kernels::SamplingParams,
        eos_token: Option<u32>,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Vec<u32> {
        // Mirrors CpuModel::generate_with_callback: on_token returns
        // false to stop; the sampler runs WITHOUT the penalty pre-pass
        // (the reference's own semantics).
        if max_new_tokens == 0 {
            return Vec::new();
        }
        let mut logits = self.forward(session, token_ids);
        let first = self.sample_from_logits(&logits, params, session);
        let mut generated = vec![first];
        if !on_token(first) {
            return generated;
        }
        while generated.len() < max_new_tokens {
            if eos_token == Some(*generated.last().unwrap()) {
                break;
            }
            let last = *generated.last().unwrap();
            logits = self.forward(session, &[last]);
            let tok = self.sample_from_logits(&logits, params, session);
            generated.push(tok);
            if !on_token(tok) {
                break;
            }
        }
        generated
    }

    fn generate_guided(
        &self,
        session: &mut InferenceSession,
        token_ids: &[u32],
        max_new_tokens: usize,
        params: &tempura_kernels::SamplingParams,
        eos_token: Option<u32>,
        decoder: &mut dyn tempura_kernels::GuidedDecoder,
    ) -> Vec<u32> {
        // Mirrors CpuModel::generate_guided: the decoder masks the
        // logits before each sample.
        if max_new_tokens == 0 {
            return Vec::new();
        }
        let mut logits = self.forward(session, token_ids);
        decoder.mask_logits(&[], &mut logits);
        let first = self.sample_from_logits(&logits, params, session);
        let mut generated = vec![first];
        while generated.len() < max_new_tokens {
            if eos_token == Some(*generated.last().unwrap()) {
                break;
            }
            let last = *generated.last().unwrap();
            logits = self.forward(session, &[last]);
            decoder.mask_logits(&generated, &mut logits);
            let tok = self.sample_from_logits(&logits, params, session);
            generated.push(tok);
        }
        generated
    }

    fn prefix_cache_eligible(&self) -> bool {
        // The session's context lives in the blob's own IO buffers, not
        // the session's KvCache -- a prefix-cache probe would reseed
        // garbage. Full re-prefill on every request.
        false
    }

    fn load_weights(
        &mut self,
        _loader: &dyn crate::loader::WeightLoader,
    ) -> Result<(), crate::weights::WeightsError> {
        Err(crate::weights::WeightsError::MissingTensor(
            "the npu blob bridge loads a compiled .blob, not weight tensors".into(),
        ))
    }
}
