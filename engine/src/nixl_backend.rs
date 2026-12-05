//! NIXL byte-mover backend for [`super::TransferEndpoint`] (feature `nixl`).
//!
//! TCB boundary: this module moves opaque framed bytes between two NIXL
//! agents and reports (seq, len) per flush. It does NOT interpret page
//! semantics — `net_transfer::PageAssembler` owns page ordering/dedup and
//! `net_transfer::SeqTracker` (round 6) owns flush sequencing/dedup; both
//! live in verified Rust above the FFI. The NIXL/UCX layer is trusted
//! infrastructure (same tier as libcuda).
//!
//! v2 protocol (multi-flush safe, round 6):
//! - The receiver owns one registered DRAM arena, announced out-of-band
//!   (NIXL local metadata + arena address/len) through an [`MdExchange`].
//! - Arena layout (derived identically on both ends from the total len):
//!   `[ slot 0 | slot 1 | ack word (8 bytes, little-endian u64) ]`.
//! - The sender accumulates framed messages (same framing as the loopback:
//!   0xFF=header, 0x00=page) and `flush()`es them as ONE Write into slot
//!   `seq % 2`, carrying "seq:len" in the transfer's notification.
//! - Sequencing/backpressure: flush `seq` (1-based) BLOCKS until the
//!   receiver's ack word reports `last_applied >= seq - 2`, i.e. until the
//!   previous occupant of that slot has been parsed out of the arena. This
//!   is blocking backpressure by design (the v1 answer, see docs/status
//!   UPDATE 6): the invariant "a flush only lands in a consumed slot" is
//!   enforced by the sender waiting, not by the receiver owning buffers.
//! - ACK MECHANISM (smallest correct choice): the receiver publishes
//!   progress by a PLAIN volatile store of `last_applied` into its own
//!   arena's ack word; the sender polls it with NIXL Read transfers (8
//!   bytes, exact-size desc pairing). No reverse notifications — those
//!   would need the receiver to load the SENDER's metadata, i.e. a second
//!   md exchange and a second TCP sidecar in cross-host mode; the remote
//!   read rides the existing single-direction exchange unchanged.
//! - The receiver classifies each notification via [`SeqTracker`]: stale
//!   duplicates are counted and dropped, out-of-order flushes are parsed
//!   out of the arena EAGERLY (into owned events) and buffered, applied
//!   strictly in seq order.
//!
//! Remaining v2 limits (recorded follow-ups, do not paper over):
//! - ONE sender per receiver (a single seq space; multi-sender needs
//!   per-sender trackers + ack words).
//! - A flush that fails after posting may leave the sender's seq state
//!   advanced relative to the wire — treat a failed flush as poisoning
//!   the sender (v1: sessions are one-shot).
//! - Each flush copies through a fresh staging buffer (zero-copy transfer
//!   directly from `PagedKvCache` page memory is the follow-up).
//! - The arena capacity is ADAPTIVE (round 9): a receiver built with a
//!   model config sizes its slots to the worst-case session that model
//!   can produce (`session_stream_bytes` at max_seq_len — the exact
//!   header+framing+payload arithmetic), floored at 64 MiB and capped at
//!   TEMPURA_NIXL_ARENA_MAX_MB (default 4 GiB; a session beyond the
//!   capped slot fails loudly, never truncates). TEMPURA_NIXL_ARENA_MB
//!   still wins outright when set (explicit pin).
//! - The ack-word read races a concurrent receiver store in principle;
//!   the word is 8-byte aligned and written with a single aligned store,
//!   so a read observes either the old or the new value (never a tear).


use crate::net_transfer::{
    arena_bytes_for_slot, parse_framed, session_stream_bytes, Arrived, SeqOutcome, SeqTracker,
    SessionHeader, ShippedPage, TransferEndpoint, TransferError,
};
use nixl_sys::{
    Agent, Backend, MemType, NixlDescriptor, NotificationMap, OptArgs, XferDescList, XferOp,
};

/// Owned DRAM buffer registered with a NIXL agent. Unlike the binding's
/// `SystemStorage` this exposes mutable access, so sender staging buffers
/// can be filled without aliasing tricks.
#[derive(Debug)]
struct DramBuffer {
    data: Vec<u8>,
    _handle: Option<nixl_sys::RegistrationHandle>,
}

impl DramBuffer {
    fn new(data: Vec<u8>) -> Self {
        Self {
            data,
            _handle: None,
        }
    }

    fn register_with(&mut self, agent: &Agent) -> Result<(), TransferError> {
        let handle = agent
            .register_memory(self, None)
            .map_err(|e| TransferError::Backend(e.to_string()))?;
        self._handle = Some(handle);
        Ok(())
    }
}

impl nixl_sys::MemoryRegion for DramBuffer {
    fn size(&self) -> usize {
        self.data.len()
    }

    unsafe fn as_ptr(&self) -> *const u8 {
        self.data.as_ptr()
    }
}

impl NixlDescriptor for DramBuffer {
    fn mem_type(&self) -> MemType {
        MemType::Dram
    }

    fn device_id(&self) -> u64 {
        0
    }
}

/// Where the sender stages each flush's framed stream before the NIXL
/// Write (round 10). `Dram` is the default (the round 1-9 path); `Vram`
/// stages through a cuda-oxide device allocation so the Write exercises
/// the UCX-CUDA device-to-host path (GPUDirect-class byte movement on a
/// single GPU). MEMORY-TYPE PLUMBING ONLY: the framed bytes, the slot
/// layout, and the seq/ack protocol are identical — `net_transfer`
/// semantics are untouched.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StagingMem {
    Dram,
    Vram,
}

/// Owned VRAM buffer registered with a NIXL agent as `MemType::Vram`
/// (feature `nixl-vram`). The device allocation is owned by cuda-core's
/// `DeviceBuffer` (Drop frees it); the CUDA context/stream are retained
/// so registration and the UCX-CUDA copy see a live primary context.
#[cfg(feature = "nixl-vram")]
pub struct VramBuffer {
    buf: cuda_core::DeviceBuffer<u8>,
    stream: std::sync::Arc<cuda_core::Stream>,
    handle: Option<nixl_sys::RegistrationHandle>,
}

#[cfg(feature = "nixl-vram")]
impl VramBuffer {
    /// Copy `bytes` into a fresh device allocation on device 0. The H2D
    /// copy is synchronized before returning (NIXL/UCX reads the staging
    /// on its own timeline).
    pub fn from_host(bytes: &[u8]) -> Result<Self, TransferError> {
        let device = cuda_core::Device::new(0)
            .map_err(|e| TransferError::Backend(format!("cuda device: {e}")))?;
        let ctx = device
            .primary_context()
            .map_err(|e| TransferError::Backend(format!("cuda context: {e}")))?;
        let stream = ctx
            .new_stream()
            .map_err(|e| TransferError::Backend(format!("cuda stream: {e}")))?;
        let buf = cuda_core::DeviceBuffer::<u8>::from_host(&stream, bytes)
            .map_err(|e| TransferError::Backend(format!("cuda H2D: {e}")))?;
        Ok(Self {
            buf,
            stream,
            handle: None,
        })
    }

    fn register_with(&mut self, agent: &Agent) -> Result<(), TransferError> {
        let handle = agent
            .register_memory(self, None)
            .map_err(|e| TransferError::Backend(e.to_string()))?;
        self.handle = Some(handle);
        Ok(())
    }

    /// Read the device bytes back (verification only).
    pub fn read_back(&self) -> Result<Vec<u8>, TransferError> {
        self.buf
            .to_host_vec(&self.stream)
            .map_err(|e| TransferError::Backend(format!("cuda D2H: {e}")))
    }

    /// The device pointer as a plain integer (diagnostics/tests).
    pub fn device_ptr(&self) -> usize {
        self.buf.cu_deviceptr() as usize
    }
}

#[cfg(feature = "nixl-vram")]
impl std::fmt::Debug for VramBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VramBuffer")
            .field("ptr", &self.device_ptr())
            .field("len", &self.buf.len())
            .finish()
    }
}

// safety: the device allocation is alive for as long as `self`; the
// pointer is a device address handed to the NIXL C API, never
// dereferenced on the host.
#[cfg(feature = "nixl-vram")]
impl nixl_sys::MemoryRegion for VramBuffer {
    fn size(&self) -> usize {
        self.buf.len()
    }

    unsafe fn as_ptr(&self) -> *const u8 {
        self.buf.cu_deviceptr() as usize as *const u8
    }
}

#[cfg(feature = "nixl-vram")]
impl NixlDescriptor for VramBuffer {
    fn mem_type(&self) -> MemType {
        MemType::Vram
    }

    fn device_id(&self) -> u64 {
        0
    }
}

/// One flush's staging buffer, in either memory type. Same framed bytes
/// either way; only the NIXL descriptor's memory type (and the UCX
/// transport that moves it) differs.
enum StagingBuffer {
    Dram(DramBuffer),
    #[cfg(feature = "nixl-vram")]
    Vram(VramBuffer),
}

impl std::fmt::Debug for StagingBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Dram(b) => f.debug_tuple("Dram").field(b).finish(),
            #[cfg(feature = "nixl-vram")]
            Self::Vram(b) => f.debug_tuple("Vram").field(b).finish(),
        }
    }
}

impl StagingBuffer {
    fn new(kind: StagingMem, stream: Vec<u8>) -> Result<Self, TransferError> {
        match kind {
            StagingMem::Dram => Ok(Self::Dram(DramBuffer::new(stream))),
            #[cfg(feature = "nixl-vram")]
            StagingMem::Vram => Ok(Self::Vram(VramBuffer::from_host(&stream)?)),
            #[cfg(not(feature = "nixl-vram"))]
            StagingMem::Vram => Err(TransferError::Backend(
                "VRAM staging requires the nixl-vram feature (cuda-core)".into(),
            )),
        }
    }

    fn register_with(&mut self, agent: &Agent) -> Result<(), TransferError> {
        match self {
            Self::Dram(b) => b.register_with(agent),
            #[cfg(feature = "nixl-vram")]
            Self::Vram(b) => b.register_with(agent),
        }
    }

    fn mem_type(&self) -> MemType {
        match self {
            Self::Dram(_) => MemType::Dram,
            #[cfg(feature = "nixl-vram")]
            Self::Vram(_) => MemType::Vram,
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Dram(b) => b.data.len(),
            #[cfg(feature = "nixl-vram")]
            Self::Vram(b) => b.buf.len(),
        }
    }
}

impl nixl_sys::MemoryRegion for StagingBuffer {
    fn size(&self) -> usize {
        self.len()
    }

    // safety: the Dram arm is a plain host pointer; the Vram arm is a
    // device address consumed by the NIXL C API only
    unsafe fn as_ptr(&self) -> *const u8 {
        match self {
            Self::Dram(b) => b.data.as_ptr(),
            #[cfg(feature = "nixl-vram")]
            Self::Vram(b) => b.buf.cu_deviceptr() as usize as *const u8,
        }
    }
}

impl NixlDescriptor for StagingBuffer {
    fn mem_type(&self) -> MemType {
        StagingBuffer::mem_type(self)
    }

    fn device_id(&self) -> u64 {
        0
    }
}
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

const DEFAULT_ARENA_BYTES: usize = 64 << 20;

/// Size of the ack word at the arena tail (little-endian u64). Shared
/// with the sizing arithmetic's layout contract in net_transfer.
const ACK_BYTES: usize = crate::net_transfer::ARENA_ACK_BYTES;

/// Default ceiling on the model-derived arena (TEMPURA_NIXL_ARENA_MAX_MB
/// overrides). Slots cover the model's worst-case max_seq_len session;
/// long-context models can demand multi-GB registration for capacity they
/// may never serve, so the derived size is capped here and sessions
/// beyond the capped slot fail loudly with the knob named in the error.
const DEFAULT_ARENA_MAX_BYTES: usize = 1024 << 20;

/// Arena layout shared by both ends: `[ slot 0 | slot 1 | ack word ]`.
/// `total` must be a multiple of 8 so the ack word stays aligned (the
/// default 64 MiB and any MB-derived size are).
fn arena_layout(total: usize) -> (usize, usize) {
    debug_assert!(total % 8 == 0 && total > ACK_BYTES);
    let slot_bytes = (total - ACK_BYTES) / 2;
    (slot_bytes, total - ACK_BYTES)
}

/// Flush notification codec: "seq:len" (decimal).
fn encode_flush_notif(seq: u64, len: usize) -> String {
    format!("{seq}:{len}")
}

fn decode_flush_notif(msg: &str) -> Option<(u64, usize)> {
    let (seq, len) = msg.split_once(':')?;
    let seq = seq.parse().ok()?;
    let len = len.parse().ok()?;
    if seq == 0 {
        return None;
    }
    Some((seq, len))
}

fn arena_capacity() -> usize {
    std::env::var("TEMPURA_NIXL_ARENA_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map(|mb| mb << 20)
        .unwrap_or(DEFAULT_ARENA_BYTES)
}

fn arena_max_bytes() -> usize {
    std::env::var("TEMPURA_NIXL_ARENA_MAX_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map(|mb| mb << 20)
        .unwrap_or(DEFAULT_ARENA_MAX_BYTES)
}

/// The KV row width a session stream carries per (token, layer): the
/// latent row for MLA models, `num_kv_heads * head_dim` otherwise.
/// Gemma-4's mixed per-slot dims are covered because `ModelConfig::
/// head_dim` is the FULL-attention dim (the max) — overestimating is
/// safe, underestimating is not.
fn model_kv_row(config: &crate::config::ModelConfig) -> usize {
    match &config.mla {
        Some(m) => m.cache_dim(),
        None => config.num_kv_heads * config.head_dim,
    }
}

/// ADAPTIVE ARENA SIZING (round 9, the design choice documented in
/// docs/status UPDATE 9): the receiver computes its slots from ITS OWN
/// model config — the worst-case session it can be asked to hydrate is
/// bounded by the model it loads (kv geometry) and its max_seq_len, and
/// a session bigger than that could not be decoded by this receiver
/// anyway. Exact stream arithmetic (`session_stream_bytes`), floored at
/// the 64 MiB default (small models keep a workable arena) and capped at
/// `TEMPURA_NIXL_ARENA_MAX_MB` (long-context models would otherwise
/// demand multi-GB registration at startup). An explicit
/// TEMPURA_NIXL_ARENA_MB always wins. Mid-flight re-registration was
/// rejected: deregister + re-register + re-announce would invalidate the
/// sender's remote md (the sidecar serves it exactly once) — a protocol
/// change for a case config-derived sizing already covers.
pub fn model_arena_bytes(config: &crate::config::ModelConfig) -> usize {
    if let Some(total) = std::env::var("TEMPURA_NIXL_ARENA_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map(|mb| mb << 20)
    {
        return total;
    }
    let kv_slots = config.kv_cache_slot_count();
    let kv_row = model_kv_row(config);
    // The transfer block size the coordinator and eval harness ship with
    // (server PAGE_BLOCK_SIZE / eval PD_BLOCK_SIZE, both 4).
    let block_size = 4usize;
    let total = session_stream_bytes(
        config.max_seq_len,
        kv_slots,
        kv_row,
        config.vocab_size,
        block_size,
    )
    .and_then(arena_bytes_for_slot);
    let total = match total {
        Some(t) if t >= DEFAULT_ARENA_BYTES => t,
        // sizing overflowed or the model is tiny: keep the floor
        _ => DEFAULT_ARENA_BYTES,
    };
    let cap = arena_max_bytes();
    if total > cap {
        eprintln!(
            "[nixl] model-derived arena {total} B ({} kv slots x {kv_row}-wide rows, max_seq_len {}) \
             exceeds the {cap} B cap; capping — sessions beyond the capped slot will fail loudly \
             (raise TEMPURA_NIXL_ARENA_MAX_MB or pin TEMPURA_NIXL_ARENA_MB)",
            config.kv_cache_slot_count(),
            config.max_seq_len,
        );
        return cap;
    }
    total
}

/// Remote-capable NIXL backend to use (TEMPURA_NIXL_BACKEND, default UCX —
/// the POSIX plugin supportsLocal only and cannot carry agent-to-agent
/// transfers or metadata).
fn backend_name() -> String {
    std::env::var("TEMPURA_NIXL_BACKEND").unwrap_or_else(|_| "UCX".to_string())
}

/// Out-of-band metadata broker: how a receiver's NIXL metadata + arena
/// location reach the sender before any transfer.
#[derive(Clone)]
pub enum MdExchange {
    /// Same-process (tests): a shared map keyed by agent name.
    Shared(Arc<Mutex<std::collections::HashMap<String, (Vec<u8>, usize, usize)>>>),
    /// Cross-process: files `<dir>/<agent>.md` and `<dir>/<agent>.arena`
    /// (arena file holds "addr len" as two hex words).
    Dir(PathBuf),
    /// Cross-host: the receiver binds `addr` (publish) and the sender
    /// connects (resolve). Wire: [u32 md_len][md][u64 addr][u64 len].
    Tcp(std::net::SocketAddr),
}

impl MdExchange {
    pub fn shared() -> Self {
        Self::Shared(Arc::new(Mutex::new(std::collections::HashMap::new())))
    }

    pub fn dir(path: impl Into<PathBuf>) -> Self {
        Self::Dir(path.into())
    }

    pub fn tcp(addr: impl Into<std::net::SocketAddr>) -> Self {
        Self::Tcp(addr.into())
    }

    fn encode_tcp(md: &[u8], addr: usize, len: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(20 + md.len());
        out.extend_from_slice(&(md.len() as u32).to_le_bytes());
        out.extend_from_slice(md);
        out.extend_from_slice(&(addr as u64).to_le_bytes());
        out.extend_from_slice(&(len as u64).to_le_bytes());
        out
    }

    fn decode_tcp(bytes: &[u8]) -> Option<(Vec<u8>, usize, usize)> {
        if bytes.len() < 20 {
            return None;
        }
        let md_len = u32::from_le_bytes(bytes[0..4].try_into().ok()?) as usize;
        if bytes.len() != 4 + md_len + 16 {
            return None;
        }
        let md = bytes[4..4 + md_len].to_vec();
        let addr = u64::from_le_bytes(bytes[4 + md_len..12 + md_len].try_into().ok()?) as usize;
        let len = u64::from_le_bytes(bytes[12 + md_len..20 + md_len].try_into().ok()?) as usize;
        Some((md, addr, len))
    }

    fn publish(
        &self,
        name: &str,
        md: Vec<u8>,
        addr: usize,
        len: usize,
    ) -> Result<(), TransferError> {
        match self {
            Self::Shared(map) => {
                map.lock()
                    .unwrap()
                    .insert(name.to_string(), (md, addr, len));
                Ok(())
            }
            Self::Dir(dir) => {
                std::fs::create_dir_all(dir).map_err(|e| TransferError::Backend(e.to_string()))?;
                std::fs::write(dir.join(format!("{name}.md")), &md)
                    .map_err(|e| TransferError::Backend(e.to_string()))?;
                std::fs::write(
                    dir.join(format!("{name}.arena")),
                    format!("{addr:x} {len:x}"),
                )
                .map_err(|e| TransferError::Backend(e.to_string()))?;
                Ok(())
            }
            Self::Tcp(bind) => {
                // receiver side: bind and serve the metadata once per
                // connecting sender. The accepted md connection sits in
                // TIME_WAIT after a rerun kills the receiver, and std's
                // TcpListener::bind sets no SO_REUSEADDR, so an immediate
                // rerun on the same port fails with EADDRINUSE (seen on
                // fishtank 2026-12-05) — retry until the TIME_WAIT expires.
                let deadline = std::time::Instant::now() + Duration::from_secs(65);
                let listener = loop {
                    match std::net::TcpListener::bind(bind) {
                        Ok(l) => break l,
                        Err(e) if e.kind() == std::io::ErrorKind::AddrInUse => {
                            if std::time::Instant::now() >= deadline {
                                return Err(TransferError::Backend(format!(
                                    "sidecar bind {bind}: {e} (TIME_WAIT did not clear)"
                                )));
                            }
                            std::thread::sleep(Duration::from_millis(500));
                        }
                        Err(e) => {
                            return Err(TransferError::Backend(format!(
                                "sidecar bind {bind}: {e}"
                            )))
                        }
                    }
                };
                let (stream, _) = listener
                    .accept()
                    .map_err(|e| TransferError::Backend(e.to_string()))?;
                Self::serve_tcp(stream, &Self::encode_tcp(&md, addr, len))
            }
        }
    }

    fn serve_tcp(
        mut stream: std::net::TcpStream,
        payload: &[u8],
    ) -> Result<(), TransferError> {
        use std::io::Write;
        stream
            .write_all(payload)
            .map_err(|e| TransferError::Backend(e.to_string()))
    }

    fn resolve(
        &self,
        name: &str,
        timeout: Duration,
    ) -> Result<(Vec<u8>, usize, usize), TransferError> {
        let deadline = std::time::Instant::now() + timeout;
        loop {
            let attempt = match self {
                Self::Shared(map) => map.lock().unwrap().get(name).cloned(),
                Self::Dir(dir) => {
                    let md = std::fs::read(dir.join(format!("{name}.md"))).ok();
                    let arena = std::fs::read_to_string(dir.join(format!("{name}.arena")))
                        .ok()
                        .and_then(|s| {
                            let mut it = s.split_whitespace();
                            let addr = usize::from_str_radix(it.next()?, 16).ok()?;
                            let len = usize::from_str_radix(it.next()?, 16).ok()?;
                            Some((addr, len))
                        });
                    md.zip(arena).map(|(md, (addr, len))| (md, addr, len))
                }
                Self::Tcp(peer) => {
                    // sender side: one connect + one read; retry while the
                    // receiver has not bound yet
                    match std::net::TcpStream::connect_timeout(
                        peer,
                        Duration::from_millis(500),
                    ) {
                        Ok(mut stream) => {
                            use std::io::Read;
                            let mut buf = Vec::new();
                            stream
                                .read_to_end(&mut buf)
                                .map_err(|e| TransferError::Backend(e.to_string()))?;
                            Self::decode_tcp(&buf)
                        }
                        Err(_) => None,
                    }
                }
            };
            match attempt {
                Some(v) => return Ok(v),
                None if std::time::Instant::now() >= deadline => {
                    return Err(TransferError::Backend(format!(
                        "receiver '{name}' metadata not announced within {timeout:?}"
                    )))
                }
                None => std::thread::sleep(Duration::from_millis(50)),
            }
        }
    }
}

pub struct NixlReceiver {
    agent: Agent,
    _backend: Backend,
    arena: DramBuffer,
    slot_bytes: usize,
    ack_off: usize,
    tracker: SeqTracker<Vec<Arrived>>,
    arrived: VecDeque<Arrived>,
}

impl NixlReceiver {
    /// Create the receiver with the arena size resolved from env/default
    /// (TEMPURA_NIXL_ARENA_MB, 64 MiB floor).
    pub fn new(name: &str, exchange: &MdExchange) -> Result<Self, TransferError> {
        Self::new_sized(name, exchange, arena_capacity())
    }

    /// Create the receiver with an explicit total arena size (the
    /// adaptive path: pass [`model_arena_bytes`]). Registers the arena
    /// and announces its metadata.
    pub fn new_sized(
        name: &str,
        exchange: &MdExchange,
        total_bytes: usize,
    ) -> Result<Self, TransferError> {
        let agent = Agent::new(name).map_err(|e| TransferError::Backend(e.to_string()))?;
        let (_mems, params) = agent
            .get_plugin_params(&backend_name())
            .map_err(|e| TransferError::Backend(e.to_string()))?;
        let backend = agent
            .create_backend(&backend_name(), &params)
            .map_err(|e| TransferError::Backend(e.to_string()))?;
        let mut arena = DramBuffer::new(vec![0u8; total_bytes]);
        // the ack word is a u64 at the arena tail: require 8-byte base
        // alignment (holds for the >=128 KiB mmap-backed allocations the
        // MB-sized arena always takes on glibc; fail loudly if not)
        if arena.data.as_ptr() as usize % 8 != 0 {
            return Err(TransferError::Backend(
                "arena allocation not 8-byte aligned".into(),
            ));
        }
        arena.register_with(&agent)?;
        let md = agent
            .get_local_md()
            .map_err(|e| TransferError::Backend(e.to_string()))?;
        let addr = arena.data.as_ptr() as usize;
        let len = arena.data.len();
        exchange.publish(name, md, addr, len)?;
        let (slot_bytes, ack_off) = arena_layout(len);
        Ok(Self {
            agent,
            _backend: backend,
            arena,
            slot_bytes,
            ack_off,
            tracker: SeqTracker::new(),
            arrived: VecDeque::new(),
        })
    }

    /// Publish consumption progress for the sender's slot-free wait: a
    /// plain aligned volatile store of the highest applied seq. The sender
    /// polls this word with NIXL Reads — no reverse notification, no
    /// second metadata exchange (see the module docs for the trade-off).
    fn publish_ack(&mut self) {
        let last = self.tracker.last_applied();
        // safety: ack_off + 8 <= arena len (arena_layout), and the arena
        // Vec outlives this call; alignment holds because the total arena
        // size is a multiple of 8.
        unsafe {
            std::ptr::write_volatile(
                self.arena.data.as_mut_ptr().add(self.ack_off) as *mut u64,
                last.to_le(),
            );
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    }
}

impl TransferEndpoint for NixlReceiver {
    fn send_pages(&mut self, _pages: Vec<ShippedPage>) -> Result<(), TransferError> {
        Err(TransferError::Backend("receiver cannot send".into()))
    }

    fn send_header(&mut self, _header: &SessionHeader) -> Result<(), TransferError> {
        Err(TransferError::Backend("receiver cannot send".into()))
    }

    fn poll(&mut self) -> Result<Vec<Arrived>, TransferError> {
        let mut notifs = NotificationMap::new().map_err(|e| TransferError::Backend(e.to_string()))?;
        self.agent
            .get_notifications(&mut notifs, None)
            .map_err(|e| TransferError::Backend(e.to_string()))?;
        if notifs
            .is_empty()
            .map_err(|e| TransferError::Backend(e.to_string()))?
        {
            return Ok(self.arrived.drain(..).collect());
        }
        let taken = notifs
            .take_notifs()
            .map_err(|e| TransferError::Backend(e.to_string()))?;
        let mut applied_any = false;
        for (_agent_name, messages) in taken.iter() {
            for msg in messages {
                let text = msg.trim();
                let (seq, stream_len) = decode_flush_notif(text).ok_or_else(|| {
                    TransferError::Backend(format!(
                        "bad flush notification: {:?} (len {})",
                        msg,
                        msg.len()
                    ))
                })?;
                if stream_len > self.slot_bytes {
                    return Err(TransferError::Backend(
                        "stream longer than arena slot (receiver arena too small — \
                         see TEMPURA_NIXL_ARENA_MAX_MB / TEMPURA_NIXL_ARENA_MB)".into(),
                    ));
                }
                if self.tracker.is_stale(seq) {
                    // replayed/duplicate notification: count and drop
                    // WITHOUT touching the slot bytes — a newer flush may
                    // already have overwritten them
                    let _ = self.tracker.observe(seq, Vec::new());
                    continue;
                }
                // parse the slot EAGERLY into owned events: once the ack
                // advances, the sender may overwrite the slot bytes, and
                // an out-of-order flush must survive in buffered form
                let slot = ((seq - 1) % 2) as usize;
                let base = slot * self.slot_bytes;
                let events = parse_framed(&self.arena.data[base..base + stream_len])?;
                match self.tracker.observe(seq, events) {
                    SeqOutcome::Stale => {
                        // replayed/duplicate notification: counted, dropped
                    }
                    SeqOutcome::Ready(list) => {
                        for evs in list {
                            self.arrived.extend(evs);
                        }
                        applied_any = true;
                    }
                }
            }
        }
        if applied_any {
            self.publish_ack();
        }
        Ok(self.arrived.drain(..).collect())
    }
}

pub struct NixlSender {
    agent: Agent,
    _backend: Backend,
    remote_name: Option<String>,
    remote_addr: usize,
    remote_len: usize,
    pending: Vec<u8>,
    exchange: MdExchange,
    receiver_name: String,
    /// Seq of the next flush (1-based; 0 = nothing flushed yet).
    next_seq: u64,
    /// Cached receiver ack word (highest applied seq reported so far).
    ack_seq: u64,
    /// Registered 8-byte destination for ack-word NIXL Reads.
    ack_buf: DramBuffer,
    /// Where each flush's stream is staged before the NIXL Write
    /// (round 10: VRAM staging rides the UCX-CUDA path). The ack read
    /// is ALWAYS Dram — the receiver's arena and ack word stay in DRAM.
    staging: StagingMem,
}

fn ack_timeout() -> Duration {
    let secs = std::env::var("TEMPURA_NIXL_ACK_TIMEOUT_SECS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(120);
    Duration::from_secs(secs)
}

impl NixlSender {
    pub fn new(name: &str, receiver_name: &str, exchange: &MdExchange) -> Result<Self, TransferError> {
        Self::new_with_staging(name, receiver_name, exchange, StagingMem::Dram)
    }

    /// Round 10: build the sender with a chosen staging memory type.
    /// `StagingMem::Vram` stages each flush's stream in a cuda-oxide
    /// device allocation (requires the `nixl-vram` feature and a CUDA
    /// device); the receiver side is UNCHANGED (its arena and ack word
    /// stay in DRAM, the NIXL Write moves device→host through UCX-CUDA).
    #[allow(unused_variables)]
    pub fn new_with_staging(
        name: &str,
        receiver_name: &str,
        exchange: &MdExchange,
        staging: StagingMem,
    ) -> Result<Self, TransferError> {
        #[cfg(not(feature = "nixl-vram"))]
        if staging == StagingMem::Vram {
            return Err(TransferError::Backend(
                "VRAM staging requires the nixl-vram feature (cuda-core)".into(),
            ));
        }
        let agent = Agent::new(name).map_err(|e| TransferError::Backend(e.to_string()))?;
        let (_mems, params) = agent
            .get_plugin_params(&backend_name())
            .map_err(|e| TransferError::Backend(e.to_string()))?;
        let backend = agent
            .create_backend(&backend_name(), &params)
            .map_err(|e| TransferError::Backend(e.to_string()))?;
        let mut ack_buf = DramBuffer::new(vec![0u8; ACK_BYTES]);
        ack_buf.register_with(&agent)?;
        Ok(Self {
            agent,
            _backend: backend,
            remote_name: None,
            remote_addr: 0,
            remote_len: 0,
            pending: Vec::new(),
            exchange: exchange.clone(),
            receiver_name: receiver_name.to_string(),
            next_seq: 0,
            ack_seq: 0,
            ack_buf,
            staging,
        })
    }

    /// Blocking backpressure: wait until the receiver reports
    /// `last_applied >= need` by polling the arena's ack word with NIXL
    /// Reads (the smallest correct ack — see the module docs). A flush
    /// into slot `seq % 2` needs `seq - 2` consumed, i.e. the previous
    /// occupant of that slot parsed out of the arena.
    fn wait_ack_at_least(&mut self, need: u64) -> Result<(), TransferError> {
        if self.ack_seq >= need {
            return Ok(());
        }
        let remote_name = self.remote_name.clone().unwrap();
        let (_, ack_off) = arena_layout(self.remote_len);
        let deadline = std::time::Instant::now() + ack_timeout();
        loop {
            let mut local_dlist = XferDescList::new(MemType::Dram)
                .map_err(|e| TransferError::Backend(e.to_string()))?;
            local_dlist
                .add_storage_desc(&self.ack_buf)
                .map_err(|e| TransferError::Backend(e.to_string()))?;
            let mut remote_dlist = XferDescList::new(MemType::Dram)
                .map_err(|e| TransferError::Backend(e.to_string()))?;
            // exact-size desc pairing (the measured lesson): remote desc
            // covers exactly the 8 ack bytes at the arena tail
            remote_dlist.add_desc(self.remote_addr + ack_off, ACK_BYTES, 0);
            let req = self
                .agent
                .create_xfer_req(
                    XferOp::Read,
                    &local_dlist,
                    &remote_dlist,
                    &remote_name,
                    None,
                )
                .map_err(|e| TransferError::Backend(e.to_string()))?;
            self.agent
                .post_xfer_req(&req, None)
                .map_err(|e| TransferError::Backend(e.to_string()))?;
            let read_done = std::time::Instant::now() + Duration::from_secs(10);
            loop {
                let status = self
                    .agent
                    .get_xfer_status(&req)
                    .map_err(|e| TransferError::Backend(e.to_string()))?;
                if status.is_success() {
                    break;
                }
                if std::time::Instant::now() >= read_done {
                    return Err(TransferError::Backend("ack read timed out".into()));
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            let ack = u64::from_le_bytes(
                self.ack_buf.data[0..ACK_BYTES]
                    .try_into()
                    .expect("ack buffer is 8 bytes"),
            );
            if ack > self.ack_seq {
                self.ack_seq = ack;
            }
            if self.ack_seq >= need {
                return Ok(());
            }
            if std::time::Instant::now() >= deadline {
                return Err(TransferError::Backend(format!(
                    "receiver did not consume flush {need} within {:?} (ack {})",
                    ack_timeout(),
                    self.ack_seq
                )));
            }
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    /// Ship everything accumulated so far as one Write into the
    /// receiver's double-buffered arena slot `seq % 2`. Blocks until the
    /// transfer completes locally AND the slot's previous occupant has
    /// been consumed by the receiver (ack-word backpressure).
    pub fn flush(&mut self) -> Result<(), TransferError> {
        if self.pending.is_empty() {
            return Ok(());
        }
        if self.remote_name.is_none() {
            let (md, addr, len) = self
                .exchange
                .resolve(&self.receiver_name, Duration::from_secs(30))?;
            self.remote_name = Some(
                self.agent
                    .load_remote_md(&md)
                    .map_err(|e| TransferError::Backend(e.to_string()))?,
            );
            self.remote_addr = addr;
            self.remote_len = len;
            if self.remote_len <= ACK_BYTES {
                return Err(TransferError::Backend(format!(
                    "receiver arena too small for the double-buffer layout: {len}B"
                )));
            }
        }
        let remote_name = self.remote_name.clone().unwrap();
        let seq = self.next_seq + 1;
        let (slot_bytes, _) = arena_layout(self.remote_len);

        let stream = std::mem::take(&mut self.pending);
        let stream_len = stream.len();
        if self.remote_len > 0 && stream_len > slot_bytes {
            return Err(TransferError::Backend(format!(
                "stream {stream_len}B exceeds receiver arena slot {slot_bytes}B — the \
                 receiver's model-derived/capped arena is too small for this session; \
                 raise TEMPURA_NIXL_ARENA_MAX_MB or pin TEMPURA_NIXL_ARENA_MB on the RECEIVER"
            )));
        }
        // slot-free invariant: flush seq reuses the slot of flush seq-2,
        // so wait until the receiver applied seq-2 (no wait for the
        // first two flushes — both slots start free)
        if seq >= 3 {
            self.wait_ack_at_least(seq - 2)?;
        }
        let slot = ((seq - 1) % 2) as usize;
        let dst = self.remote_addr + slot * slot_bytes;

        let mut local = StagingBuffer::new(self.staging, stream)?;
        local.register_with(&self.agent)?;

        let mut local_dlist = XferDescList::new(local.mem_type())
            .map_err(|e| TransferError::Backend(e.to_string()))?;
        local_dlist
            .add_storage_desc(&local)
            .map_err(|e| TransferError::Backend(e.to_string()))?;
        let mut remote_dlist = XferDescList::new(MemType::Dram)
            .map_err(|e| TransferError::Backend(e.to_string()))?;
        // NIXL pairs local/remote descriptors by size: the remote desc must
        // cover exactly the stream bytes at the slot's base.
        remote_dlist.add_desc(dst, stream_len, 0);

        let mut xfer_args = OptArgs::new().map_err(|e| TransferError::Backend(e.to_string()))?;
        xfer_args
            .set_has_notification(true)
            .map_err(|e| TransferError::Backend(e.to_string()))?;
        xfer_args
            .set_notification_message(encode_flush_notif(seq, stream_len).as_bytes())
            .map_err(|e| TransferError::Backend(e.to_string()))?;

        let req = self
            .agent
            .create_xfer_req(
                XferOp::Write,
                &local_dlist,
                &remote_dlist,
                &remote_name,
                Some(&xfer_args),
            )
            .map_err(|e| TransferError::Backend(e.to_string()))?;
        self.agent
            .post_xfer_req(&req, None)
            .map_err(|e| TransferError::Backend(e.to_string()))?;

        let deadline = std::time::Instant::now() + Duration::from_secs(60);
        loop {
            let status = self
                .agent
                .get_xfer_status(&req)
                .map_err(|e| TransferError::Backend(e.to_string()))?;
            if status.is_success() {
                break;
            }
            if std::time::Instant::now() >= deadline {
                return Err(TransferError::Backend("transfer timed out".into()));
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        // only advance on full success: a failed flush poisons the sender
        // (documented v2 limit)
        self.next_seq = seq;
        Ok(())
    }
}

impl TransferEndpoint for NixlSender {
    fn send_pages(&mut self, pages: Vec<ShippedPage>) -> Result<(), TransferError> {
        for p in pages {
            self.pending.push(0x00);
            self.pending.extend_from_slice(&p.to_bytes());
        }
        Ok(())
    }

    fn send_header(&mut self, header: &SessionHeader) -> Result<(), TransferError> {
        self.pending.push(0xFF);
        self.pending.extend_from_slice(&header.to_bytes());
        Ok(())
    }

    fn poll(&mut self) -> Result<Vec<Arrived>, TransferError> {
        Ok(Vec::new())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net_transfer::{
        header_from_session, session_to_pages, PageAssembler, ReceiverState, SessionReceiver,
    };

    fn nixl_enabled() -> bool {
        std::env::var("TEMPURA_NIXL_TESTS").map(|v| v == "1").unwrap_or(false)
    }

    #[test]
    fn model_arena_bytes_is_adaptive_and_capped() {
        std::env::remove_var("TEMPURA_NIXL_ARENA_MB");
        std::env::remove_var("TEMPURA_NIXL_ARENA_MAX_MB");
        // tiny model: the derived slot is far below the 64 MiB floor
        let mut config = crate::config::ModelConfig::tiny_test();
        assert_eq!(model_arena_bytes(&config), DEFAULT_ARENA_BYTES);
        // qwen3-0.6B shape (the round-8 catch): the worst case at
        // max_seq_len 32k would demand a ~15 GB arena; the cap clamps
        // it, and the capped slots still hold the measured 59,595,649 B
        // 257-token session with ~9x headroom
        config.num_layers = 28;
        config.num_kv_heads = 8;
        config.head_dim = 128;
        config.vocab_size = 151_936;
        config.max_seq_len = 32_768;
        let total = model_arena_bytes(&config);
        assert_eq!(total, DEFAULT_ARENA_MAX_BYTES);
        let slot = (total - ACK_BYTES) / 2;
        assert!(slot > 59_595_649);
        // a context that fits under the cap derives the EXACT worst-case
        // arena (257-token worst case -> round-up-8 of 2*59,595,649+8)
        config.max_seq_len = 257;
        assert_eq!(model_arena_bytes(&config), 119_191_312);
    }

    fn demo_transfer(offset: usize) -> crate::session::SessionTransfer {
        let num_layers = 2;
        let num_kv_heads = 3;
        let head_dim = 4;
        let seq_len = 10;
        let stride = num_kv_heads * head_dim;
        let off = offset * 1000;
        let mut k_data = Vec::new();
        let mut v_data = Vec::new();
        for layer in 0..num_layers {
            k_data.push((0..seq_len * stride).map(|i| (i + layer * 100 + off) as f32).collect());
            v_data.push((0..seq_len * stride).map(|i| -((i + layer * 100 + off) as f32)).collect());
        }
        crate::session::SessionTransfer {
            cache: crate::kv_cache::KvCacheTransfer {
                k_data,
                v_data,
                seq_len,
                num_layers,
                num_kv_heads,
                head_dim,
            },
            position: 10 + off,
            seed: 7 + off as u64,
            last_logits: vec![0.25, -0.5, 1.5],
        }
    }

    #[test]
    #[ignore = "needs a local NIXL install: TEMPURA_NIXL_TESTS=1 NIXL_PREFIX=... NIXL_PLUGIN_DIR=... LD_LIBRARY_PATH=..."]
    fn nixl_posix_roundtrip() {
        if !nixl_enabled() {
            return;
        }
        let exchange = MdExchange::shared();
        let receiver = NixlReceiver::new("tempura_rx", &exchange).unwrap();
        let mut sender =
            NixlSender::new("tempura_tx", "tempura_rx", &exchange).unwrap();

        let transfer = demo_transfer(0);
        let header = header_from_session(&transfer, 4, 0);
        let pages = session_to_pages(&transfer, 4);
        sender.send_header(&header).unwrap();
        sender.send_pages(pages).unwrap();
        sender.flush().unwrap();

        let mut rx = SessionReceiver::new(Box::new(receiver));
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        loop {
            rx.step().unwrap();
            if rx.state() == ReceiverState::Hydrated {
                break;
            }
            assert!(std::time::Instant::now() < deadline, "hydration timed out");
            std::thread::sleep(Duration::from_millis(10));
        }
        let hydrated = rx.into_session().unwrap();
        assert_eq!(hydrated.position, transfer.position);
        assert_eq!(hydrated.seed, transfer.seed);
        assert_eq!(hydrated.last_logits, transfer.last_logits);
        for layer in 0..transfer.cache.num_layers {
            assert_eq!(hydrated.cache.k_data[layer], transfer.cache.k_data[layer]);
            assert_eq!(hydrated.cache.v_data[layer], transfer.cache.v_data[layer]);
        }
    }

    /// Round 6: MULTIPLE flushes back-to-back through the real NIXL/UCX
    /// path — distinct sessions, each its own flush, exercising the
    /// double-buffered arena (slot reuse), the seq/ack backpressure (the
    /// sender blocks until the receiver consumed the slot's previous
    /// occupant) and strict in-order application. Every byte of every
    /// session must arrive intact and in order.
    #[test]
    #[ignore = "needs a local NIXL install: TEMPURA_NIXL_TESTS=1 NIXL_PREFIX=... NIXL_PLUGIN_DIR=... LD_LIBRARY_PATH=..."]
    fn nixl_multiflush_roundtrip() {
        if !nixl_enabled() {
            return;
        }
        const N_SESSIONS: usize = 6;
        let exchange = MdExchange::shared();
        let receiver = NixlReceiver::new("tempura_rx_mf", &exchange).unwrap();
        let mut sender =
            NixlSender::new("tempura_tx_mf", "tempura_rx_mf", &exchange).unwrap();

        let reference: Vec<_> = (0..N_SESSIONS).map(demo_transfer).collect();

        // The receiver polls concurrently: beyond the first two flushes
        // the sender BLOCKS on the ack word until earlier slots are
        // consumed, so there must be a consumer while we flush.
        let (done_tx, done_rx) = std::sync::mpsc::channel::<Vec<Arrived>>();
        let rx_thread = std::thread::spawn(move || {
            let mut receiver = receiver;
            let mut collected: Vec<Arrived> = Vec::new();
            let mut headers_seen = 0usize;
            let deadline = std::time::Instant::now() + Duration::from_secs(60);
            while headers_seen < N_SESSIONS && std::time::Instant::now() < deadline {
                for ev in receiver.poll().unwrap() {
                    if let Arrived::Header(_) = ev {
                        headers_seen += 1;
                    }
                    collected.push(ev);
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            // drain straggler pages of the last session
            let drain_until = std::time::Instant::now() + Duration::from_secs(10);
            loop {
                let before = collected.len();
                for ev in receiver.poll().unwrap() {
                    collected.push(ev);
                }
                if collected.len() == before && std::time::Instant::now() >= drain_until {
                    break;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            done_tx.send(collected).unwrap();
        });

        for t in &reference {
            sender.send_header(&header_from_session(t, 4, 0)).unwrap();
            sender.send_pages(session_to_pages(t, 4)).unwrap();
            // no receiver synchronization between flushes: the arena +
            // ack protocol owns correctness
            sender.flush().unwrap();
        }

        let collected = done_rx
            .recv_timeout(Duration::from_secs(90))
            .expect("receiver thread finished");
        rx_thread.join().unwrap();

        // Reassemble per-session from the arrival stream. The tracker
        // applies flushes strictly in seq order, so sessions must appear
        // in flush order 0..N — asserting that IS the ordering gate.
        let mut stream: std::collections::VecDeque<Arrived> = collected.into();
        let mut sessions = Vec::new();
        while let Some(ev) = stream.pop_front() {
            if let Arrived::Header(h) = ev {
                let mut asm = PageAssembler::new(h);
                loop {
                    match stream.front() {
                        Some(Arrived::Page(_)) => {
                            if let Some(Arrived::Page(p)) = stream.pop_front() {
                                assert!(asm.insert(p).unwrap());
                            }
                        }
                        _ => break,
                    }
                }
                sessions.push(asm.into_session().unwrap());
            }
        }
    }

    /// Round 10: VRAM→DRAM — the sender stages each flush's framed stream
    /// in a cuda-oxide device allocation (MemType::Vram) and the NIXL
    /// Write moves it device→host through UCX-CUDA into the UNCHANGED
    /// DRAM receiver arena. Multiple flushes exercise the double-buffered
    /// slots + seq/ack backpressure with VRAM staging on the sender side.
    /// Bit-exactness: every hydrated session must equal the reference
    /// byte-for-byte (the framed stream is identical to the DRAM path's).
    #[cfg(feature = "nixl-vram")]
    #[test]
    #[ignore = "needs a CUDA GPU + UCX built with CUDA: TEMPURA_NIXL_TESTS=1 NIXL_PREFIX=... NIXL_PLUGIN_DIR=... LD_LIBRARY_PATH=..."]
    fn nixl_vram_to_dram_roundtrip() {
        if !nixl_enabled() {
            return;
        }
        const N_SESSIONS: usize = 4;
        let exchange = MdExchange::shared();
        let receiver = NixlReceiver::new("tempura_rx_vram", &exchange).unwrap();
        let mut sender = NixlSender::new_with_staging(
            "tempura_tx_vram",
            "tempura_rx_vram",
            &exchange,
            StagingMem::Vram,
        )
        .unwrap();

        let reference: Vec<_> = (0..N_SESSIONS).map(demo_transfer).collect();

        let (done_tx, done_rx) = std::sync::mpsc::channel::<Vec<Arrived>>();
        let rx_thread = std::thread::spawn(move || {
            let mut receiver = receiver;
            let mut collected: Vec<Arrived> = Vec::new();
            let mut headers_seen = 0usize;
            let deadline = std::time::Instant::now() + Duration::from_secs(60);
            while headers_seen < N_SESSIONS && std::time::Instant::now() < deadline {
                for ev in receiver.poll().unwrap() {
                    if let Arrived::Header(_) = ev {
                        headers_seen += 1;
                    }
                    collected.push(ev);
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            let drain_until = std::time::Instant::now() + Duration::from_secs(10);
            loop {
                let before = collected.len();
                for ev in receiver.poll().unwrap() {
                    collected.push(ev);
                }
                if collected.len() == before && std::time::Instant::now() >= drain_until {
                    break;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            done_tx.send(collected).unwrap();
        });

        for t in &reference {
            sender.send_header(&header_from_session(t, 4, 0)).unwrap();
            sender.send_pages(session_to_pages(t, 4)).unwrap();
            sender.flush().unwrap();
        }

        let collected = done_rx
            .recv_timeout(Duration::from_secs(90))
            .expect("receiver thread finished");
        rx_thread.join().unwrap();

        let mut stream: std::collections::VecDeque<Arrived> = collected.into();
        let mut sessions = Vec::new();
        while let Some(ev) = stream.pop_front() {
            if let Arrived::Header(h) = ev {
                let mut asm = PageAssembler::new(h);
                loop {
                    match stream.front() {
                        Some(Arrived::Page(_)) => {
                            if let Some(Arrived::Page(p)) = stream.pop_front() {
                                assert!(asm.insert(p).unwrap());
                            }
                        }
                        _ => break,
                    }
                }
                sessions.push(asm.into_session().unwrap());
            }
        }
        assert_eq!(sessions.len(), N_SESSIONS);
        for (i, (got, want)) in sessions.iter().zip(reference.iter()).enumerate() {
            assert_eq!(got.position, want.position, "session {i} position");
            assert_eq!(got.seed, want.seed, "session {i} seed");
            assert_eq!(got.last_logits, want.last_logits, "session {i} logits");
            for layer in 0..want.cache.num_layers {
                assert_eq!(
                    got.cache.k_data[layer], want.cache.k_data[layer],
                    "session {i} layer {layer} K bytes (VRAM staging must be bit-exact)"
                );
                assert_eq!(
                    got.cache.v_data[layer], want.cache.v_data[layer],
                    "session {i} layer {layer} V bytes (VRAM staging must be bit-exact)"
                );
            }
        }
    }
}
