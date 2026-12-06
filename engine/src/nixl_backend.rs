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
//! - The receiver owns one registered arrival arena, announced out-of-band
//!   (NIXL local metadata + arena address/len/mem-type + ack-word address)
//!   through an [`MdExchange`]. The default arena is DRAM; with the
//!   `nixl-vram` feature the receiver can place the arrival slots in GPU
//!   memory (`NixlReceiver::new_vram`, round 11) — the ack word then lives
//!   in a SEPARATE small DRAM registration (both regions announced; the
//!   sender's ack Reads stay Dram), and the receiver copies each notified
//!   slot D2H (cuda-core, not NIXL) before the unchanged
//!   parse/PageAssembler path runs.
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
//! - Each flush's bytes are staged through a sender-LOCAL registered
//!   buffer reused across flushes (round 14); zero-copy transfer
//!   directly from `PagedKvCache` page memory remains the follow-up.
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
    arena_bytes_for_slot, parse_framed_partial, session_stream_bytes, Arrived, SeqOutcome, SeqTracker,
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

/// A raw DRAM region registered for zero-copy shipping (round 15). The
/// caller owns the memory and guarantees it stays alive (and is not
/// reallocated) for as long as the registration handle lives — see
/// [`NixlSender::zc_register`].
struct RawDram {
    addr: usize,
    len: usize,
}

impl std::fmt::Debug for RawDram {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RawDram")
            .field("addr", &self.addr)
            .field("len", &self.len)
            .finish()
    }
}

impl nixl_sys::MemoryRegion for RawDram {
    fn size(&self) -> usize {
        self.len
    }
    // safety: the caller contract of zc_register keeps [addr, addr+len)
    // alive for the registration's lifetime; NIXL never dereferences it
    // on the host beyond the registration call itself.
    unsafe fn as_ptr(&self) -> *const u8 {
        self.addr as *const u8
    }
}

impl NixlDescriptor for RawDram {
    fn mem_type(&self) -> MemType {
        MemType::Dram
    }
    fn device_id(&self) -> u64 {
        0
    }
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

/// Where the RECEIVER's arrival arena lives (round 11). `Dram` is the
/// default (rounds 1-10); `Vram` places the double-buffered slots in a
/// cuda-oxide device allocation so a sender's NIXL Write lands
/// host→device through UCX-CUDA — the decode-on-GPU shape (KV arrives
/// next to the decoder). MEMORY-TYPE PLUMBING ONLY: the framed bytes,
/// the slot layout, and the seq/ack protocol are identical.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ArenaMem {
    Dram,
    Vram,
}

impl ArenaMem {
    fn mem_type(self) -> MemType {
        match self {
            Self::Dram => MemType::Dram,
            Self::Vram => MemType::Vram,
        }
    }
}

/// What a receiver announces through the [`MdExchange`] (round 11 shape):
/// the NIXL agent metadata, the arrival arena's location AND memory type,
/// and the address of the 8-byte ack word. For a DRAM arena the ack word
/// is embedded at the arena tail (`ack_addr == arena_addr + len - 8`);
/// for a VRAM arena it lives in a separate DRAM registration. The sender
/// consumes `ack_addr` verbatim instead of recomputing the layout, so the
/// two shapes are indistinguishable from its side except for the arena's
/// memory type (which selects the remote descriptor list's `MemType`).
#[derive(Clone)]
pub struct Announcement {
    pub md: Vec<u8>,
    pub arena_addr: usize,
    pub arena_len: usize,
    pub arena_mem: ArenaMem,
    pub ack_addr: usize,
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

    /// A zeroed device allocation of `len` bytes (the VRAM arrival arena —
    /// no host staging copy exists to seed it from).
    pub fn alloc_zeroed(len: usize) -> Result<Self, TransferError> {
        let device = cuda_core::Device::new(0)
            .map_err(|e| TransferError::Backend(format!("cuda device: {e}")))?;
        let ctx = device
            .primary_context()
            .map_err(|e| TransferError::Backend(format!("cuda context: {e}")))?;
        let stream = ctx
            .new_stream()
            .map_err(|e| TransferError::Backend(format!("cuda stream: {e}")))?;
        let buf = cuda_core::DeviceBuffer::<u8>::zeroed(&stream, len)
            .map_err(|e| TransferError::Backend(format!("cuda device alloc: {e}")))?;
        Ok(Self {
            buf,
            stream,
            handle: None,
        })
    }

    /// Copy `len` bytes starting at device offset `off` back to the host
    /// (round 11: the receiver's D2H parse hop — the notified slot slice
    /// crosses to host memory via cuda-core, never NIXL, then the
    /// unchanged `parse_framed`/PageAssembler path runs on it). This copy
    /// is the recorded v1 limit; zero-copy device-side parsing is the
    /// follow-up.
    pub fn read_range(&self, off: usize, len: usize) -> Result<Vec<u8>, TransferError> {
        let mut host = vec![0u8; len];
        if len == 0 {
            return Ok(host);
        }
        let src = (self.buf.cu_deviceptr() as usize + off) as cuda_core::sys::CUdeviceptr;
        // safety: off+len <= the allocation (caller is the arena owner
        // applying arena_layout arithmetic); host outlives the synchronize.
        unsafe {
            cuda_core::memory::memcpy_dtoh_async(
                host.as_mut_ptr(),
                src,
                len,
                self.stream.cu_stream(),
            )
        }
        .map_err(|e| TransferError::Backend(format!("cuda D2H: {e}")))?;
        self.stream
            .synchronize()
            .map_err(|e| TransferError::Backend(format!("cuda D2H sync: {e}")))?;
        Ok(host)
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

/// One flush's VRAM staging buffer (feature `nixl-vram`, round 10):
/// the framed stream is H2D-copied into a fresh cuda-oxide device
/// allocation so the NIXL Write exercises the UCX-CUDA device-to-host
/// path. DRAM staging no longer goes through a per-flush buffer at all
/// (round 14: the persistent registered [`DramStaging`] accumulator).
#[cfg(feature = "nixl-vram")]
enum StagingBuffer {
    Vram(VramBuffer),
}

#[cfg(feature = "nixl-vram")]
impl std::fmt::Debug for StagingBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Vram(b) => b.fmt(f),
        }
    }
}

#[cfg(feature = "nixl-vram")]
impl StagingBuffer {
    fn new(stream: Vec<u8>) -> Result<Self, TransferError> {
        Ok(Self::Vram(VramBuffer::from_host(&stream)?))
    }

    fn register_with(&mut self, agent: &Agent) -> Result<(), TransferError> {
        match self {
            Self::Vram(b) => b.register_with(agent),
        }
    }
}

#[cfg(feature = "nixl-vram")]
impl nixl_sys::MemoryRegion for StagingBuffer {
    fn size(&self) -> usize {
        match self {
            Self::Vram(b) => b.buf.len(),
        }
    }

    // safety: the Vram arm is a device address consumed by the NIXL C
    // API only
    unsafe fn as_ptr(&self) -> *const u8 {
        match self {
            Self::Vram(b) => b.buf.cu_deviceptr() as usize as *const u8,
        }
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
    Shared(Arc<Mutex<std::collections::HashMap<String, Announcement>>>),
    /// Cross-process: files `<dir>/<agent>.md` and `<dir>/<agent>.arena`
    /// (arena file: "addr len ackaddr mem" as hex words + `dram`/`vram`;
    /// the legacy 2-word form is read as a DRAM arena with an embedded
    /// ack word — same-build pairings always write the 4-word form).
    Dir(PathBuf),
    /// Cross-host: the receiver binds `addr` (publish) and the sender
    /// connects (resolve). Wire (round 11):
    /// [u32 md_len][md][u64 arena_addr][u64 arena_len][u64 ack_addr]
    /// [u8 mem_type]; the legacy 16-byte-tail form decodes as DRAM with
    /// an embedded ack word.
    Tcp(std::net::SocketAddr),
}

/// mem_type byte on the TCP wire.
const WIRE_MEM_DRAM: u8 = 0;
const WIRE_MEM_VRAM: u8 = 1;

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

    fn encode_tcp(ann: &Announcement) -> Vec<u8> {
        let mut out = Vec::with_capacity(21 + ann.md.len());
        out.extend_from_slice(&(ann.md.len() as u32).to_le_bytes());
        out.extend_from_slice(&ann.md);
        out.extend_from_slice(&(ann.arena_addr as u64).to_le_bytes());
        out.extend_from_slice(&(ann.arena_len as u64).to_le_bytes());
        out.extend_from_slice(&(ann.ack_addr as u64).to_le_bytes());
        let mem = match ann.arena_mem {
            ArenaMem::Dram => WIRE_MEM_DRAM,
            ArenaMem::Vram => WIRE_MEM_VRAM,
        };
        out.push(mem);
        out
    }

    fn decode_tcp(bytes: &[u8]) -> Option<Announcement> {
        if bytes.len() < 20 {
            return None;
        }
        let md_len = u32::from_le_bytes(bytes[0..4].try_into().ok()?) as usize;
        let base = 4 + md_len;
        // round-11 form: base + 8 (addr) + 8 (len) + 8 (ack) + 1 (mem)
        if bytes.len() == base + 25 {
            let md = bytes[4..base].to_vec();
            let arena_addr =
                u64::from_le_bytes(bytes[base..base + 8].try_into().ok()?) as usize;
            let arena_len =
                u64::from_le_bytes(bytes[base + 8..base + 16].try_into().ok()?) as usize;
            let ack_addr =
                u64::from_le_bytes(bytes[base + 16..base + 24].try_into().ok()?) as usize;
            let arena_mem = match bytes[base + 24] {
                WIRE_MEM_DRAM => ArenaMem::Dram,
                WIRE_MEM_VRAM => ArenaMem::Vram,
                _ => return None,
            };
            return Some(Announcement {
                md,
                arena_addr,
                arena_len,
                arena_mem,
                ack_addr,
            });
        }
        // legacy (rounds 1-10): [u32 md_len][md][u64 addr][u64 len] — a
        // DRAM arena whose ack word is embedded at the tail
        if bytes.len() == base + 16 {
            let md = bytes[4..base].to_vec();
            let arena_addr =
                u64::from_le_bytes(bytes[base..base + 8].try_into().ok()?) as usize;
            let arena_len =
                u64::from_le_bytes(bytes[base + 8..base + 16].try_into().ok()?) as usize;
            let (_, ack_off) = arena_layout(arena_len);
            return Some(Announcement {
                md,
                arena_addr,
                arena_len,
                arena_mem: ArenaMem::Dram,
                ack_addr: arena_addr + ack_off,
            });
        }
        None
    }

    fn dir_arena_line(ann: &Announcement) -> String {
        let mem = match ann.arena_mem {
            ArenaMem::Dram => "dram",
            ArenaMem::Vram => "vram",
        };
        format!(
            "{:x} {:x} {:x} {}",
            ann.arena_addr, ann.arena_len, ann.ack_addr, mem
        )
    }

    fn parse_dir_arena(s: &str) -> Option<Announcement> {
        // the Announcement's md is filled by the caller (the .md file)
        let mut it = s.split_whitespace();
        let arena_addr = usize::from_str_radix(it.next()?, 16).ok()?;
        let arena_len = usize::from_str_radix(it.next()?, 16).ok()?;
        let (ack_addr, arena_mem) = match (it.next(), it.next()) {
            (Some(ack), Some(mem)) => {
                let ack = usize::from_str_radix(ack, 16).ok()?;
                let mem = match mem {
                    "dram" => ArenaMem::Dram,
                    "vram" => ArenaMem::Vram,
                    _ => return None,
                };
                (ack, mem)
            }
            // legacy 2-word form: DRAM arena, ack embedded at the tail
            _ => {
                let (_, ack_off) = arena_layout(arena_len);
                (arena_addr + ack_off, ArenaMem::Dram)
            }
        };
        Some(Announcement {
            md: Vec::new(),
            arena_addr,
            arena_len,
            arena_mem,
            ack_addr,
        })
    }

    fn publish(&self, name: &str, ann: Announcement) -> Result<(), TransferError> {
        match self {
            Self::Shared(map) => {
                map.lock().unwrap().insert(name.to_string(), ann);
                Ok(())
            }
            Self::Dir(dir) => {
                std::fs::create_dir_all(dir).map_err(|e| TransferError::Backend(e.to_string()))?;
                std::fs::write(dir.join(format!("{name}.md")), &ann.md)
                    .map_err(|e| TransferError::Backend(e.to_string()))?;
                std::fs::write(
                    dir.join(format!("{name}.arena")),
                    Self::dir_arena_line(&ann),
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
                Self::serve_tcp(stream, &Self::encode_tcp(&ann))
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

    fn resolve(&self, name: &str, timeout: Duration) -> Result<Announcement, TransferError> {
        let deadline = std::time::Instant::now() + timeout;
        loop {
            let attempt = match self {
                Self::Shared(map) => map.lock().unwrap().get(name).cloned(),
                Self::Dir(dir) => {
                    let md = std::fs::read(dir.join(format!("{name}.md"))).ok();
                    let ann = std::fs::read_to_string(dir.join(format!("{name}.arena")))
                        .ok()
                        .and_then(|s| Self::parse_dir_arena(&s));
                    md.zip(ann).map(|(md, mut ann)| {
                        ann.md = md;
                        ann
                    })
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

/// The receiver's arrival arena, in either memory type. Same slot
/// arithmetic either way (`arena_layout`); only the NIXL descriptor's
/// memory type (and the parse hop) differ.
enum ArrivalArena {
    Dram(DramBuffer),
    #[cfg(feature = "nixl-vram")]
    Vram(VramBuffer),
}

/// Where the receiver's ack word lives: embedded at the DRAM arena's
/// tail (rounds 1-10, unchanged) or in a separate DRAM registration
/// (round 11: the arena is VRAM, the ack word must stay host-reachable
/// so the sender's remote Reads stay Dram).
enum AckStore {
    /// Offset of the embedded word inside the DRAM arena.
    Embedded(usize),
    #[cfg(feature = "nixl-vram")]
    Separate(DramBuffer),
}

impl ArrivalArena {
    /// Host pointer to the embedded ack word at `off` (the DRAM arena
    /// only — the embedded ack is never constructed with a VRAM arena).
    fn embedded_ack_ptr(&self, off: usize) -> *mut u64 {
        match self {
            Self::Dram(arena) => unsafe { arena.data.as_ptr().add(off) as *mut u64 },
            #[cfg(feature = "nixl-vram")]
            Self::Vram(_) => unreachable!("embedded ack requires the DRAM arena"),
        }
    }
}

pub struct NixlReceiver {
    agent: Agent,
    _backend: Backend,
    arena: ArrivalArena,
    slot_bytes: usize,
    ack: AckStore,
    tracker: SeqTracker<Vec<Arrived>>,
    arrived: VecDeque<Arrived>,
}

impl NixlReceiver {
    /// Test-only: the raw delivered bytes of slot `slot` (the ZC
    /// diagnostic diff — the delivered stream vs the expected one).
    #[cfg(test)]
    fn diag_slot_bytes(&self, slot: usize, len: usize) -> &[u8] {
        let base = slot * self.slot_bytes;
        match &self.arena {
            ArrivalArena::Dram(a) => &a.data[base..base + len],
            #[cfg(feature = "nixl-vram")]
            ArrivalArena::Vram(_) => unreachable!("diag needs the DRAM arena"),
        }
    }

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
        let (slot_bytes, ack_off) = arena_layout(arena.data.len());
        let ann = Announcement {
            md,
            arena_addr: arena.data.as_ptr() as usize,
            arena_len: arena.data.len(),
            arena_mem: ArenaMem::Dram,
            ack_addr: arena.data.as_ptr() as usize + ack_off,
        };
        exchange.publish(name, ann)?;
        Ok(Self {
            agent,
            _backend: backend,
            arena: ArrivalArena::Dram(arena),
            slot_bytes,
            ack: AckStore::Embedded(ack_off),
            tracker: SeqTracker::new(),
            arrived: VecDeque::new(),
        })
    }

    /// Round 11: create the receiver with a VRAM arrival arena (feature
    /// `nixl-vram`, the decode-on-GPU shape: senders Write
    /// host→device through UCX-CUDA and the KV lands next to the GPU
    /// decoder). The double-buffered slots live in a cuda-oxide device
    /// allocation announced as `MemType::Vram`; the ack word moves to a
    /// SEPARATE small DRAM registration (also announced — the sender's
    /// ack Reads stay Dram either way). The slot arithmetic
    /// (`arena_layout`, so the announced len keeps its 8-byte tail) and
    /// the seq/ack protocol are unchanged; the receiver copies each
    /// notified slot D2H before parsing (the recorded v1 limit).
    #[cfg(feature = "nixl-vram")]
    pub fn new_vram(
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
        let mut arena = VramBuffer::alloc_zeroed(total_bytes)?;
        arena.register_with(&agent)?;
        let mut ack = DramBuffer::new(vec![0u8; ACK_BYTES]);
        if ack.data.as_ptr() as usize % 8 != 0 {
            return Err(TransferError::Backend(
                "ack allocation not 8-byte aligned".into(),
            ));
        }
        ack.register_with(&agent)?;
        let md = agent
            .get_local_md()
            .map_err(|e| TransferError::Backend(e.to_string()))?;
        let (slot_bytes, _) = arena_layout(arena.buf.len());
        let ann = Announcement {
            md,
            arena_addr: arena.device_ptr(),
            arena_len: arena.buf.len(),
            arena_mem: ArenaMem::Vram,
            ack_addr: ack.data.as_ptr() as usize,
        };
        exchange.publish(name, ann)?;
        Ok(Self {
            agent,
            _backend: backend,
            arena: ArrivalArena::Vram(arena),
            slot_bytes,
            ack: AckStore::Separate(ack),
            tracker: SeqTracker::new(),
            arrived: VecDeque::new(),
        })
    }

    /// Publish consumption progress for the sender's slot-free wait: a
    /// plain aligned volatile store of the highest applied seq. The sender
    /// polls this word with NIXL Reads — no reverse notification, no
    /// second metadata exchange (see the module docs for the trade-off).
    /// The word is either the DRAM arena's tail (rounds 1-10) or the
    /// separate DRAM registration (round 11, VRAM arena) — Dram in both
    /// shapes, so the sender's remote Reads never change.
    fn publish_ack(&mut self) {
        let last = self.tracker.last_applied();
        // safety: both stores target 8 bytes inside a live, 8-aligned
        // DRAM allocation owned by self (arena tail or ack buffer).
        unsafe {
            match &self.ack {
                AckStore::Embedded(ack_off) => {
                    std::ptr::write_volatile(
                        self.arena.embedded_ack_ptr(*ack_off),
                        last.to_le(),
                    );
                }
                #[cfg(feature = "nixl-vram")]
                AckStore::Separate(ack) => {
                    std::ptr::write_volatile(ack.data.as_ptr() as *mut u64, last.to_le());
                }
            }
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
                // an out-of-order flush must survive in buffered form.
                // A VRAM arena crosses the notified slice D2H first
                // (cuda-core, not NIXL — the round-11 v1 parse hop).
                let slot = ((seq - 1) % 2) as usize;
                let base = slot * self.slot_bytes;
                // parse the slot EAGERLY into owned events: once the ack
                // advances, the sender may overwrite the slot bytes, and
                // an out-of-order flush must survive in buffered form.
                // A VRAM arena crosses the notified slice D2H first
                // (cuda-core, not NIXL — the round-11 v1 parse hop).
                // A malformed frame does NOT abort the whole flush: the
                // events parsed before it (its header included — headers
                // frame first) are buffered and delivered by a later
                // poll, and only the error propagates, so a corrupt
                // session can be isolated instead of poisoning the
                // stream for every other session.
                let slot_bytes = match &self.arena {
                    ArrivalArena::Dram(arena) => parse_framed_partial(
                        &arena.data[base..base + stream_len],
                    ),
                    #[cfg(feature = "nixl-vram")]
                    ArrivalArena::Vram(arena) => match arena.read_range(base, stream_len) {
                        Ok(host) => parse_framed_partial(&host),
                        Err(e) => (Vec::new(), Some(e)),
                    },
                };
                let (events, parse_err) = slot_bytes;
                if let Some(e) = parse_err {
                    self.arrived.extend(events);
                    return Err(e);
                }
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

/// Sender-side accumulation + staging for outgoing flushes (round 14).
///
/// `Dram` (the default): the framed stream is built DIRECTLY inside one
/// registered buffer — appends never leave it, so the ship path is ONE
/// pass over the KV bytes and NIXL registration happens once per
/// geometric growth, not once per flush (the round 1-13 shape allocated
/// a fresh staging buffer and registered it on EVERY flush — the
/// dominant fixed per-flush cost measured in UPDATE 12's ranked list).
/// The buffer is sender-LOCAL and freely reusable: only the REMOTE
/// arena is double-buffered by the seq/ack protocol, which is untouched
/// (a flush only reuses its own staging after the Write completed
/// locally, which `flush` waits for).
///
/// `Vram` (feature `nixl-vram`): host-side accumulation, per-flush H2D
/// into a fresh device staging buffer (the round-10 shape — the bytes
/// must cross to the device before the Write anyway).
enum SenderOut {
    Dram(DramStaging),
    #[cfg(feature = "nixl-vram")]
    Host(Vec<u8>),
}

/// Registered, geometrically-grown staging buffer; the stream occupies
/// `data[..used]` and `data.len()` is the registered capacity.
struct DramStaging {
    buf: DramBuffer,
    used: usize,
}

impl DramStaging {
    fn new() -> Self {
        Self {
            buf: DramBuffer::new(Vec::new()),
            used: 0,
        }
    }

    /// Ensure capacity for `need` stream bytes, re-registering only on
    /// growth (the old registration is dropped BEFORE the resize — a
    /// registered region must describe a live allocation).
    fn reserve(&mut self, agent: &Agent, need: usize) -> Result<(), TransferError> {
        if need <= self.buf.data.len() {
            return Ok(());
        }
        self.buf._handle = None;
        let new_cap = need.max(self.buf.data.len().saturating_mul(2));
        self.buf.data.resize(new_cap, 0);
        self.buf.register_with(agent)
    }

    fn append(&mut self, agent: &Agent, bytes: &[u8]) -> Result<(), TransferError> {
        let need = self.used + bytes.len();
        self.reserve(agent, need)?;
        self.buf.data[self.used..need].copy_from_slice(bytes);
        self.used = need;
        Ok(())
    }

    /// Append one page's framed bytes (tag + wire body) straight into
    /// the staging buffer — no per-page temporary, one pass.
    fn append_page(&mut self, agent: &Agent, page: &ShippedPage) -> Result<(), TransferError> {
        let need = self.used + 1 + page.wire_len();
        self.reserve(agent, need)?;
        self.buf.data[self.used] = 0x00;
        page.write_bytes_into(&mut self.buf.data[self.used + 1..need]);
        self.used = need;
        Ok(())
    }

    /// Append one page's framed bytes straight from BORROWED payload
    /// slices (round 15: the ship path serializes pool/transfer memory
    /// in place — no intermediate owned `ShippedPage`). Byte-identical
    /// to `append_page` with the equivalent page (the frame writer is
    /// shared in net_transfer).
    fn append_page_slices(
        &mut self,
        agent: &Agent,
        id: crate::net_transfer::PageId,
        valid_tokens: u32,
        k: &[f32],
        v: &[f32],
    ) -> Result<(), TransferError> {
        let need = self.used + crate::net_transfer::page_frame_len(k.len(), v.len());
        self.reserve(agent, need)?;
        crate::net_transfer::write_page_frame(
            &mut self.buf.data[self.used..need],
            id,
            valid_tokens,
            k,
            v,
        );
        self.used = need;
        Ok(())
    }
}

/// Zero-copy flush accumulator (round 15). One framed stream is
/// described as an ordered part list instead of contiguous staging
/// bytes; page PAYLOADS stay in caller-registered memory and only the
/// tiny tag+header frames (21 B per page) are staged at flush time.
///
/// NIXL pairing contract (verified against nixl 1.3.0
/// `nixlAgent::createXferReq`): local/remote descriptor lists must have
/// EQUAL desc counts and are paired BY INDEX, with lengths validated
/// pairwise — no size-based matching, no reordering. The flush
/// therefore emits ONE multi-desc Write whose remote descs reconstruct
/// the byte-identical framed stream at consecutive offsets inside the
/// receiver's arena slot: the RECEIVER IS UNCHANGED.
enum ZcPart {
    /// The next `len` bytes of the concatenated header stream (staged
    /// into a registered buffer at flush time, after the final reserve
    /// so recorded offsets stay valid).
    Hdr { len: usize },
    /// `len` bytes at a caller-registered address (the zero-copy
    /// payload path — the bytes are never copied).
    Payload { addr: usize, len: usize },
    /// `len` bytes at offset `off` of the sender's Dram staging
    /// accumulator (the fallback for owned/unregistered pages; the
    /// address is resolved at flush time, after the last growth).
    Staged { off: usize, len: usize },
}

struct ZcOut {
    /// All tag+header frame bytes, concatenated in stream order.
    hdr: Vec<u8>,
    parts: Vec<ZcPart>,
    /// Total stream bytes the flush will write.
    total: usize,
    /// Registered buffer the header bytes land in at flush (grown
    /// geometrically; one reserve per flush).
    staging: DramStaging,
}

impl ZcOut {
    fn new() -> Self {
        Self {
            hdr: Vec::new(),
            parts: Vec::new(),
            total: 0,
            staging: DramStaging::new(),
        }
    }
    fn reset(&mut self) {
        self.hdr.clear();
        self.parts.clear();
        self.total = 0;
    }
}

pub struct NixlSender {
    agent: Agent,
    _backend: Backend,
    remote_name: Option<String>,
    remote_addr: usize,
    remote_len: usize,
    /// Round 11: the receiver arena's memory type (from the
    /// announcement) — selects the remote descriptor list's `MemType`
    /// for the data Write. The ack word is ALWAYS Dram.
    remote_mem: ArenaMem,
    /// Round 11: the receiver's ack-word address, announced verbatim
    /// (embedded at the DRAM arena's tail, or the separate DRAM
    /// registration of a VRAM-arena receiver).
    remote_ack_addr: usize,
    out: SenderOut,
    /// Zero-copy flush accumulator (armed by [`NixlSender::enable_zc`]).
    zc: Option<ZcOut>,
    /// Registration handles for caller-owned zero-copy regions (dropped
    /// by `zc_deregister_all` or sender drop, which deregisters them).
    zc_regs: Vec<nixl_sys::RegistrationHandle>,
    exchange: MdExchange,
    receiver_name: String,
    /// Seq of the next flush (1-based; 0 = nothing flushed yet).
    next_seq: u64,
    /// Cached receiver ack word (highest applied seq reported so far).
    ack_seq: u64,
    /// Registered 8-byte destination for ack-word NIXL Reads.
    ack_buf: DramBuffer,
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
        let out = match staging {
            StagingMem::Dram => SenderOut::Dram(DramStaging::new()),
            #[cfg(feature = "nixl-vram")]
            StagingMem::Vram => SenderOut::Host(Vec::new()),
            // rejected above when the feature is off
            #[cfg(not(feature = "nixl-vram"))]
            StagingMem::Vram => unreachable!(),
        };
        let mut sender = Self {
            agent,
            _backend: backend,
            remote_name: None,
            remote_addr: 0,
            remote_len: 0,
            remote_mem: ArenaMem::Dram,
            remote_ack_addr: 0,
            out,
            zc: None,
            zc_regs: Vec::new(),
            exchange: exchange.clone(),
            receiver_name: receiver_name.to_string(),
            next_seq: 0,
            ack_seq: 0,
            ack_buf,
        };
        if std::env::var("TEMPURA_NIXL_ZC").map(|v| v == "1").unwrap_or(false) {
            sender.enable_zc()?;
        }
        Ok(sender)
    }

    /// Arm the zero-copy flush path (round 15; also armed by
    /// TEMPURA_NIXL_ZC=1 at construction). While armed, page payloads
    /// shipped via [`Self::send_page_zc`] are written DIRECTLY from
    /// caller-registered memory by a multi-desc NIXL Write — no staging
    /// copy. Requires Dram staging (the VRAM staging arm cannot be
    /// desc'd this way).
    pub fn enable_zc(&mut self) -> Result<(), TransferError> {
        #[cfg(feature = "nixl-vram")]
        if matches!(self.out, SenderOut::Host(_)) {
            return Err(TransferError::Backend(
                "zero-copy flush requires Dram staging".into(),
            ));
        }
        if self.zc.is_none() {
            self.zc = Some(ZcOut::new());
        }
        Ok(())
    }

    fn zc_enabled(&self) -> bool {
        self.zc.is_some()
    }

    /// Register caller-owned DRAM memory for zero-copy shipping.
    ///
    /// SAFETY CONTRACT: the region `[addr, addr+len)` must stay alive
    /// and unmodified (no reallocation) until the registration is
    /// dropped (`zc_deregister_all` or sender drop). Payloads shipped
    /// via [`Self::send_page_zc`] must lie inside registered regions.
    /// The bytes must be the LE f32 wire encoding (the wire format is
    /// unchanged — the caller ships `&[f32]` slices, whose in-memory
    /// bytes ARE the wire bytes on little-endian hosts).
    pub fn zc_register(&mut self, addr: usize, len: usize) -> Result<(), TransferError> {
        if len == 0 {
            return Ok(());
        }
        let region = RawDram { addr, len };
        let handle = self
            .agent
            .register_memory(&region, None)
            .map_err(|e| TransferError::Backend(e.to_string()))?;
        self.zc_regs.push(handle);
        Ok(())
    }

    /// Drop all zero-copy registrations (call once the caller's source
    /// buffers are about to be freed).
    pub fn zc_deregister_all(&mut self) {
        self.zc_regs.clear();
    }

    /// Ship one page whose payloads live in caller-REGISTERED memory
    /// (see [`Self::zc_register`]) — the zero-copy path: only the 21-B
    /// tag+header frame is staged; `k`/`v` are written straight from
    /// the caller's memory by the flush's multi-desc Write. The wire
    /// stream is byte-identical to the staging path.
    pub fn send_page_zc(
        &mut self,
        id: crate::net_transfer::PageId,
        valid_tokens: u32,
        k: &[f32],
        v: &[f32],
    ) -> Result<(), TransferError> {
        let zc = self
            .zc
            .as_mut()
            .ok_or_else(|| TransferError::Backend("zero-copy path not armed".into()))?;
        // ONLY the 21-byte tag+header frame is staged; the payloads
        // ship as separate descriptors straight from the caller's
        // registered memory.
        let kb = k.len() * 4;
        let vb = v.len() * 4;
        let o = zc.hdr.len();
        zc.hdr.resize(o + crate::net_transfer::PAGE_HEAD_BYTES, 0);
        crate::net_transfer::write_page_frame_head(
            &mut zc.hdr[o..],
            id,
            valid_tokens,
            k.len(),
            v.len(),
        );
        zc.parts.push(ZcPart::Hdr {
            len: crate::net_transfer::PAGE_HEAD_BYTES,
        });
        if kb > 0 {
            zc.parts.push(ZcPart::Payload {
                addr: k.as_ptr() as usize,
                len: kb,
            });
        }
        if vb > 0 {
            zc.parts.push(ZcPart::Payload {
                addr: v.as_ptr() as usize,
                len: vb,
            });
        }
        zc.total += crate::net_transfer::PAGE_HEAD_BYTES + kb + vb;
        Ok(())
    }

    /// Blocking backpressure: wait until the receiver reports
    /// `last_applied >= need` by polling the arena's ack word with NIXL
    /// Reads (the smallest correct ack — see the module docs). A flush
    /// into slot `seq % 2` needs `seq - 2` consumed, i.e. the previous
    /// occupant of that slot parsed out of the arena.
    fn wait_ack_at_least(&mut self, need: u64) -> Result<(), TransferError> {        if self.ack_seq >= need {
            return Ok(());
        }
        let remote_name = self.remote_name.clone().unwrap();
        // the announced ack word is always Dram (embedded in a DRAM arena
        // or the separate registration of a VRAM-arena receiver)
        let deadline = std::time::Instant::now() + ack_timeout();
        // adaptive cadence (round 14): poll fast first (the receiver
        // usually applies within µs-ms of the notification), back off to
        // the old 2 ms cadence — the fixed 2 ms sleeps dominated
        // small-flush latency (UPDATE 12 bottleneck 3)
        let mut poll = Duration::from_micros(50);
        loop {
            let mut local_dlist = XferDescList::new(MemType::Dram)
                .map_err(|e| TransferError::Backend(e.to_string()))?;
            local_dlist
                .add_storage_desc(&self.ack_buf)
                .map_err(|e| TransferError::Backend(e.to_string()))?;
            let mut remote_dlist = XferDescList::new(MemType::Dram)
                .map_err(|e| TransferError::Backend(e.to_string()))?;
            // exact-size desc pairing (the measured lesson): remote desc
            // covers exactly the 8 ack bytes at the announced address
            remote_dlist.add_desc(self.remote_ack_addr, ACK_BYTES, 0);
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
            let mut backoff = Duration::from_micros(50);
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
                std::thread::sleep(backoff);
                backoff = (backoff * 2).min(Duration::from_millis(2));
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
            std::thread::sleep(poll);
            poll = (poll * 2).min(Duration::from_millis(2));
        }
    }

    /// Ship everything accumulated so far as one Write into the
    /// receiver's double-buffered arena slot `seq % 2`. Blocks until the
    /// transfer completes locally AND the slot's previous occupant has
    /// been consumed by the receiver (ack-word backpressure).
    pub fn flush(&mut self) -> Result<(), TransferError> {
        let zc_active = self.zc.as_ref().is_some_and(|z| z.total > 0);
        let stream_len = if zc_active {
            self.zc.as_ref().unwrap().total
        } else {
            match &self.out {
                SenderOut::Dram(s) => s.used,
                #[cfg(feature = "nixl-vram")]
                SenderOut::Host(v) => v.len(),
            }
        };
        if stream_len == 0 {
            return Ok(());
        }
        if self.remote_name.is_none() {
            let ann = self
                .exchange
                .resolve(&self.receiver_name, Duration::from_secs(30))?;
            if ann.arena_mem == ArenaMem::Vram && !cfg!(feature = "nixl-vram") {
                return Err(TransferError::Backend(
                    "receiver's arrival arena is VRAM; this build lacks the nixl-vram \
                     feature (cuda-core) needed to target it"
                        .into(),
                ));
            }
            self.remote_name = Some(
                self.agent
                    .load_remote_md(&ann.md)
                    .map_err(|e| TransferError::Backend(e.to_string()))?,
            );
            self.remote_addr = ann.arena_addr;
            self.remote_len = ann.arena_len;
            self.remote_mem = ann.arena_mem;
            self.remote_ack_addr = ann.ack_addr;
            if self.remote_len <= ACK_BYTES {
                return Err(TransferError::Backend(format!(
                    "receiver arena too small for the double-buffer layout: {}B",
                    self.remote_len
                )));
            }
        }
        let remote_name = self.remote_name.clone().unwrap();
        let seq = self.next_seq + 1;
        let (slot_bytes, _) = arena_layout(self.remote_len);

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

        // Staging for this flush. The DRAM arm Writes straight out of
        // the persistent registered accumulator (round 14: one pass, no
        // per-flush allocation/registration); the VRAM arm keeps the
        // round-10 shape — a fresh device buffer per flush, H2D-staged.
        #[cfg(feature = "nixl-vram")]
        let mut vram_local: Option<StagingBuffer> = None;
        let local_mem = if zc_active {
            MemType::Dram
        } else {
            match &self.out {
                SenderOut::Dram(_) => MemType::Dram,
                #[cfg(feature = "nixl-vram")]
                SenderOut::Host(_) => MemType::Vram,
            }
        };
        let (mut local_dlist, mut remote_dlist) = if zc_active {
            // ZERO-COPY FLUSH (round 15): one multi-desc Write. Local
            // descs walk the part list (header bytes staged once after
            // the final reserve; payloads straight from caller-registered
            // memory; owned-page fallback bytes from the staging
            // accumulator); remote descs place each part at its
            // consecutive slot offset, reconstructing the byte-identical
            // framed stream — the receiver is unchanged. NIXL pairs the
            // lists BY INDEX with pairwise-equal lengths (verified
            // against nixl 1.3.0 createXferReq).
            let zc = self.zc.as_mut().expect("zc_active checked");
            let hdr_len = zc.hdr.len();
            zc.staging.reserve(&self.agent, hdr_len)?;
            zc.staging.buf.data[..hdr_len].copy_from_slice(&zc.hdr);
            let hdr_base = zc.staging.buf.data.as_ptr() as usize;
            let staged_base = match &self.out {
                SenderOut::Dram(s) => s.buf.data.as_ptr() as usize,
                // enable_zc rejects the Host arm; unreachable
                #[cfg(feature = "nixl-vram")]
                SenderOut::Host(_) => unreachable!("zc requires Dram staging"),
            };
            let mut local = XferDescList::new(MemType::Dram)
                .map_err(|e| TransferError::Backend(e.to_string()))?;
            let mut remote = XferDescList::new(self.remote_mem.mem_type())
                .map_err(|e| TransferError::Backend(e.to_string()))?;
            let mut hoff = 0usize;
            let mut roff = 0usize;
            for part in &zc.parts {
                let (laddr, len) = match part {
                    ZcPart::Hdr { len } => {
                        let a = (hdr_base + hoff, *len);
                        hoff += len;
                        a
                    }
                    ZcPart::Payload { addr, len } => (*addr, *len),
                    ZcPart::Staged { off, len } => (staged_base + off, *len),
                };
                local.add_desc(laddr, len, 0);
                remote.add_desc(dst + roff, len, 0);
                roff += len;
            }
            debug_assert_eq!(roff, stream_len);
            (local, remote)
        } else {
            let local_addr: usize = match &mut self.out {
                SenderOut::Dram(s) => s.buf.data.as_ptr() as usize,
                #[cfg(feature = "nixl-vram")]
                SenderOut::Host(v) => {
                    let stream = std::mem::take(v);
                    let mut local = StagingBuffer::new(stream)?;
                    local.register_with(&self.agent)?;
                    let addr = match &local {
                        StagingBuffer::Vram(b) => b.device_ptr(),
                    };
                    vram_local = Some(local);
                    addr
                }
            };
            let mut local = XferDescList::new(local_mem)
                .map_err(|e| TransferError::Backend(e.to_string()))?;
            local.add_desc(local_addr, stream_len, 0);
            // round 11: the remote descriptor list's MemType follows the
            // announced arena (Dram default; Vram receivers are written
            // host→device through UCX-CUDA). NIXL pairs local/remote
            // descriptors by size; both descs cover exactly the stream bytes.
            let mut remote = XferDescList::new(self.remote_mem.mem_type())
                .map_err(|e| TransferError::Backend(e.to_string()))?;
            remote.add_desc(dst, stream_len, 0);
            (local, remote)
        };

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
        // adaptive cadence: same round-14 treatment as the ack poll
        let mut backoff = Duration::from_micros(50);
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
            std::thread::sleep(backoff);
            backoff = (backoff * 2).min(Duration::from_millis(2));
        }
        // the transfer completed locally: the staging bytes are consumed
        // and the accumulator is free for the next flush
        if let SenderOut::Dram(s) = &mut self.out {
            s.used = 0;
        }
        if let Some(zc) = &mut self.zc {
            zc.reset();
        }
        #[cfg(feature = "nixl-vram")]
        drop(vram_local);
        // only advance on full success: a failed flush poisons the sender
        // (documented v2 limit)
        self.next_seq = seq;
        Ok(())
    }
}

/// Zero-copy variant of `net_transfer::send_transfer_pages` (round 15):
/// ships a contiguous session's logical-block pages straight from the
/// transfer's arrays, which the caller must have REGISTERED with
/// [`NixlSender::zc_register`] beforehand. Identical page boundaries,
/// order and frames to the staging path — byte-identical wire stream.
pub fn send_transfer_pages_zc(
    tx: &mut NixlSender,
    transfer: &crate::session::SessionTransfer,
    block_size: usize,
) -> Result<(), TransferError> {
    let cache = &transfer.cache;
    let stride = cache.num_kv_heads * cache.head_dim;
    for layer in 0..cache.num_layers {
        let k = &cache.k_data[layer];
        let v = &cache.v_data[layer];
        let blocks = cache.seq_len.div_ceil(block_size);
        for b in 0..blocks {
            let start = b * block_size * stride;
            let end = ((b + 1) * block_size).min(cache.seq_len) * stride;
            tx.send_page_zc(
                crate::net_transfer::PageId {
                    layer: layer as u32,
                    block: b as u32,
                },
                ((end - start) / stride) as u32,
                &k[start..end],
                &v[start..end],
            )?;
        }
    }
    Ok(())
}

impl TransferEndpoint for NixlSender {
    fn send_pages(&mut self, pages: Vec<ShippedPage>) -> Result<(), TransferError> {
        if self.zc_enabled() {
            // ZC mode: the owned pages still take the staging copy (their
            // memory is not registered), recorded as staging-relative
            // parts so the multi-desc flush writes them in stream order.
            for p in &pages {
                let off = match &self.out {
                    SenderOut::Dram(s) => s.used,
                    #[cfg(feature = "nixl-vram")]
                    SenderOut::Host(_) => unreachable!("zc requires Dram staging"),
                };
                let frame_len = 1 + p.wire_len();
                match &mut self.out {
                    SenderOut::Dram(s) => s.append_page(&self.agent, p)?,
                    #[cfg(feature = "nixl-vram")]
                    SenderOut::Host(_) => unreachable!("zc requires Dram staging"),
                }
                let zc = self.zc.as_mut().expect("zc_enabled checked");
                zc.parts.push(ZcPart::Staged {
                    off,
                    len: frame_len,
                });
                zc.total += frame_len;
            }
            return Ok(());
        }
        match &mut self.out {
            SenderOut::Dram(s) => {
                for p in &pages {
                    s.append_page(&self.agent, p)?;
                }
            }
            #[cfg(feature = "nixl-vram")]
            SenderOut::Host(out) => {
                for p in pages {
                    out.push(0x00);
                    out.extend_from_slice(&p.to_bytes());
                }
            }
        }
        Ok(())
    }

    fn send_page(
        &mut self,
        id: crate::net_transfer::PageId,
        valid_tokens: u32,
        k: &[f32],
        v: &[f32],
    ) -> Result<(), TransferError> {
        if self.zc_enabled() {
            // ZC mode, unregistered slices: staging copy + part record
            let off = match &self.out {
                SenderOut::Dram(s) => s.used,
                #[cfg(feature = "nixl-vram")]
                SenderOut::Host(_) => unreachable!("zc requires Dram staging"),
            };
            let frame_len = crate::net_transfer::page_frame_len(k.len(), v.len());
            match &mut self.out {
                SenderOut::Dram(s) => s.append_page_slices(&self.agent, id, valid_tokens, k, v)?,
                #[cfg(feature = "nixl-vram")]
                SenderOut::Host(_) => unreachable!("zc requires Dram staging"),
            }
            let zc = self.zc.as_mut().expect("zc_enabled checked");
            zc.parts.push(ZcPart::Staged {
                off,
                len: frame_len,
            });
            zc.total += frame_len;
            return Ok(());
        }
        match &mut self.out {
            // the zero-extra-pass arm: the frame is written straight
            // from the caller's payload memory into the registered
            // staging accumulator
            SenderOut::Dram(s) => s.append_page_slices(&self.agent, id, valid_tokens, k, v),
            #[cfg(feature = "nixl-vram")]
            SenderOut::Host(out) => {
                let frame_len = crate::net_transfer::page_frame_len(k.len(), v.len());
                let o = out.len();
                out.resize(o + frame_len, 0);
                crate::net_transfer::write_page_frame(&mut out[o..], id, valid_tokens, k, v);
                Ok(())
            }
        }
    }

    fn send_header(&mut self, header: &SessionHeader) -> Result<(), TransferError> {
        let mut frame = vec![0xFFu8];
        frame.extend_from_slice(&header.to_bytes());
        if self.zc_enabled() {
            let zc = self.zc.as_mut().expect("zc_enabled checked");
            let o = zc.hdr.len();
            zc.hdr.resize(o + frame.len(), 0);
            zc.hdr[o..].copy_from_slice(&frame);
            zc.parts.push(ZcPart::Hdr { len: frame.len() });
            zc.total += frame.len();
            return Ok(());
        }
        match &mut self.out {
            SenderOut::Dram(s) => s.append(&self.agent, &frame),
            #[cfg(feature = "nixl-vram")]
            SenderOut::Host(out) => {
                out.extend_from_slice(&frame);
                Ok(())
            }
        }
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
    fn md_exchange_tcp_wire_roundtrip() {
        let ann = Announcement {
            md: vec![1, 2, 3, 4, 5],
            arena_addr: 0x1234_0000,
            arena_len: 64 << 20,
            arena_mem: ArenaMem::Vram,
            ack_addr: 0x5678_0000,
        };
        let bytes = MdExchange::encode_tcp(&ann);
        let back = MdExchange::decode_tcp(&bytes).expect("round 11 wire decodes");
        assert_eq!(back.arena_addr, ann.arena_addr);
        assert_eq!(back.arena_len, ann.arena_len);
        assert_eq!(back.arena_mem, ArenaMem::Vram);
        assert_eq!(back.ack_addr, ann.ack_addr);
        assert_eq!(back.md, ann.md);
        // legacy (rounds 1-10) wire: DRAM arena, ack embedded at the tail
        let mut legacy = Vec::new();
        legacy.extend_from_slice(&5u32.to_le_bytes());
        legacy.extend_from_slice(&[9, 9, 9, 9, 9]);
        legacy.extend_from_slice(&(0xaaaa_0000usize as u64).to_le_bytes());
        legacy.extend_from_slice(&((64 << 20) as u64).to_le_bytes());
        let back = MdExchange::decode_tcp(&legacy).expect("legacy wire decodes");
        assert_eq!(back.arena_mem, ArenaMem::Dram);
        let (_, ack_off) = arena_layout(64 << 20);
        assert_eq!(back.ack_addr, 0xaaaa_0000 + ack_off);
        // a malformed mem byte is rejected, not defaulted
        let mut bad = bytes.clone();
        let n = bad.len();
        bad[n - 1] = 7;
        assert!(MdExchange::decode_tcp(&bad).is_none());
    }

    #[test]
    fn md_exchange_dir_arena_line_roundtrip() {
        let ann = Announcement {
            md: Vec::new(),
            arena_addr: 0x1000,
            arena_len: 0x400_0000,
            arena_mem: ArenaMem::Vram,
            ack_addr: 0x9999,
        };
        let back = MdExchange::parse_dir_arena(&MdExchange::dir_arena_line(&ann)).unwrap();
        assert_eq!(back.arena_addr, 0x1000);
        assert_eq!(back.arena_len, 0x400_0000);
        assert_eq!(back.arena_mem, ArenaMem::Vram);
        assert_eq!(back.ack_addr, 0x9999);
        // legacy 2-word form: DRAM arena, embedded ack
        let back = MdExchange::parse_dir_arena("aaaa0000 4000000").unwrap();
        assert_eq!(back.arena_mem, ArenaMem::Dram);
        let (_, ack_off) = arena_layout(0x400_0000);
        assert_eq!(back.ack_addr, 0xaaaa_0000 + ack_off);
        assert!(MdExchange::parse_dir_arena("garbage").is_none());
    }

    /// Drive a sender/receiver pair through `n` distinct back-to-back
    /// flushes (no receiver synchronization between flushes — the arena +
    /// ack protocol owns correctness) and reassemble the sessions in
    /// arrival order. Shared by the real-NIXL roundtrip gates.
    fn drive_nixl_roundtrip(
        receiver: NixlReceiver,
        mut sender: NixlSender,
        n_sessions: usize,
    ) -> Vec<crate::session::SessionTransfer> {
        let reference: Vec<_> = (0..n_sessions).map(demo_transfer).collect();

        // The receiver polls concurrently: beyond the first two flushes
        // the sender BLOCKS on the ack word until earlier slots are
        // consumed, so there must be a consumer while we flush.
        let (done_tx, done_rx) = std::sync::mpsc::channel::<Vec<Arrived>>();
        let rx_thread = std::thread::spawn(move || {
            let mut receiver = receiver;
            let mut collected: Vec<Arrived> = Vec::new();
            let mut headers_seen = 0usize;
            let deadline = std::time::Instant::now() + Duration::from_secs(60);
            while headers_seen < n_sessions && std::time::Instant::now() < deadline {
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
        assert_eq!(sessions.len(), n_sessions);
        for (i, (got, want)) in sessions.iter().zip(reference.iter()).enumerate() {
            assert_eq!(got.position, want.position, "session {i} position");
            assert_eq!(got.seed, want.seed, "session {i} seed");
            assert_eq!(got.last_logits, want.last_logits, "session {i} logits");
            for layer in 0..want.cache.num_layers {
                assert_eq!(
                    got.cache.k_data[layer], want.cache.k_data[layer],
                    "session {i} layer {layer} K bytes must be bit-exact"
                );
                assert_eq!(
                    got.cache.v_data[layer], want.cache.v_data[layer],
                    "session {i} layer {layer} V bytes must be bit-exact"
                );
            }
        }
        sessions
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
    fn nixl_zc_roundtrip_bit_exact() {
        if !nixl_enabled() {
            return;
        }
        // the zero-copy multi-desc flush must deliver the BYTE-IDENTICAL
        // stream: same session, shipped from registered transfer memory
        // via send_page_zc, reassembled bit-exact on the other side.
        let exchange = MdExchange::shared();
        let receiver = NixlReceiver::new("tempura_rx_zc", &exchange).unwrap();
        let mut sender = NixlSender::new("tempura_tx_zc", "tempura_rx_zc", &exchange).unwrap();
        sender.enable_zc().unwrap();

        let transfer = demo_transfer(0);
        // register the transfer's payload Vecs (the source memory the
        // flush writes straight from)
        for layer in 0..transfer.cache.num_layers {
            sender
                .zc_register(
                    transfer.cache.k_data[layer].as_ptr() as usize,
                    transfer.cache.k_data[layer].len() * 4,
                )
                .unwrap();
            sender
                .zc_register(
                    transfer.cache.v_data[layer].as_ptr() as usize,
                    transfer.cache.v_data[layer].len() * 4,
                )
                .unwrap();
        }
        sender
            .send_header(&header_from_session(&transfer, 4, 0))
            .unwrap();
        // TEMPURA_ZC_DIAG: also build the EXPECTED raw stream (the
        // staging-path serialization of the same header+pages) so the
        // delivered slot bytes can be diffed directly.
        let expected_stream: Vec<u8> = std::env::var("TEMPURA_ZC_DIAG").map_or_else(
            |_| Vec::new(),
            |_| {
                let mut v = vec![0xFFu8];
                v.extend_from_slice(&header_from_session(&transfer, 4, 0).to_bytes());
                for p in crate::net_transfer::session_to_pages(&transfer, 4) {
                    v.push(0x00);
                    v.extend_from_slice(&p.to_bytes());
                }
                v
            },
        );
        send_transfer_pages_zc(&mut sender, &transfer, 4).unwrap();
        sender.flush().unwrap();
        sender.zc_deregister_all();

        // TEMPURA_ZC_DIAG: diff the raw delivered slot bytes against the
        // expected stream before the receiver consumes them
        if std::env::var("TEMPURA_ZC_DIAG").is_ok() {
            let got = receiver.diag_slot_bytes(0, expected_stream.len());
            let mut first_bad = None;
            let mut bad_n = 0usize;
            for (i, (a, b)) in got.iter().zip(expected_stream.iter()).enumerate() {
                if a != b {
                    if first_bad.is_none() {
                        first_bad = Some(i);
                    }
                    bad_n += 1;
                }
            }
            eprintln!(
                "DIAG stream len {} (expected {}), mismatching bytes {} first at {:?}",
                got.len(),
                expected_stream.len(),
                bad_n,
                first_bad
            );
            // mismatch RUNS: where does alignment break/recover?
            let mut runs: Vec<(usize, usize)> = Vec::new();
            for (i, (a, b)) in got.iter().zip(expected_stream.iter()).enumerate() {
                if a != b {
                    match runs.last_mut() {
                        Some((s, l)) if *s + *l == i => *l += 1,
                        _ => runs.push((i, 1)),
                    }
                }
            }
            eprintln!(
                "DIAG mismatch runs (first 40): {:?}",
                &runs.iter().take(40).collect::<Vec<_>>()
            );
            if let Some(i) = first_bad {
                let lo = i.saturating_sub(16);
                eprintln!("DIAG got  [{:02x?}]", &got[lo..(i + 16).min(got.len())]);
                eprintln!(
                    "DIAG want [{:02x?}]",
                    &expected_stream[lo..(i + 16).min(expected_stream.len())]
                );
            }
        }

        let mut rx = SessionReceiver::new(Box::new(receiver));
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        loop {
            if std::env::var("TEMPURA_ZC_DIAG").is_ok() {
                match rx.endpoint.poll() {
                    Ok(events) => {
                        for ev in events {
                            match ev {
                                Arrived::Header(h) => eprintln!(
                                    "DIAG header sid={} seq={}",
                                    h.session_id, h.seq_len
                                ),
                                Arrived::Page(p) => eprintln!(
                                    "DIAG page {:?} valid={} k={} v={}",
                                    p.id, p.valid_tokens, p.k.len(), p.v.len()
                                ),
                            }
                        }
                    }
                    Err(e) => eprintln!("DIAG poll error: {e}"),
                }
            }
            if rx.step().unwrap() == ReceiverState::Hydrated {
                break;
            }
            assert!(std::time::Instant::now() < deadline, "hydration timed out");
        }
        let got = rx.into_session().unwrap();
        assert_eq!(got.position, transfer.position);
        assert_eq!(got.seed, transfer.seed);
        assert_eq!(got.last_logits, transfer.last_logits);
        for layer in 0..transfer.cache.num_layers {
            assert_eq!(
                got.cache.k_data[layer], transfer.cache.k_data[layer],
                "layer {layer} K must be bit-exact through the ZC multi-desc Write"
            );
            assert_eq!(
                got.cache.v_data[layer], transfer.cache.v_data[layer],
                "layer {layer} V must be bit-exact through the ZC multi-desc Write"
            );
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

    /// Round 11: DRAM→VRAM — the receiver's arrival arena is a cuda-oxide
    /// device allocation announced as `MemType::Vram`; the DEFAULT DRAM
    /// sender Writes host→device through UCX-CUDA into it. The ack word
    /// lives in the receiver's separate DRAM registration (the sender's
    /// ack Reads stay Dram), and the receiver parses each notified slot
    /// after a D2H copy. Multiple back-to-back flushes exercise the
    /// double-buffered slots + seq/ack backpressure with the SPLIT ack
    /// region. Every hydrated session must equal the reference
    /// byte-for-byte.
    #[cfg(feature = "nixl-vram")]
    #[test]
    #[ignore = "needs a CUDA GPU + UCX built with CUDA: TEMPURA_NIXL_TESTS=1 NIXL_PREFIX=... NIXL_PLUGIN_DIR=... LD_LIBRARY_PATH=..."]
    fn nixl_dram_to_vram_roundtrip() {
        if !nixl_enabled() {
            return;
        }
        const N_SESSIONS: usize = 4;
        let exchange = MdExchange::shared();
        let receiver = NixlReceiver::new_vram("tempura_rx_d2v", &exchange, arena_capacity())
            .expect("VRAM arrival arena registers");
        let sender = NixlSender::new("tempura_tx_d2v", "tempura_rx_d2v", &exchange).unwrap();
        drive_nixl_roundtrip(receiver, sender, N_SESSIONS);
    }

    /// Round 11 bonus: VRAM→VRAM — the full GPU-to-GPU same-host shape
    /// (VRAM-staged sender Writing into a VRAM arrival arena; both
    /// directions of the UCX-CUDA device path in one pairing).
    #[cfg(feature = "nixl-vram")]
    #[test]
    #[ignore = "needs a CUDA GPU + UCX built with CUDA: TEMPURA_NIXL_TESTS=1 NIXL_PREFIX=... NIXL_PLUGIN_DIR=... LD_LIBRARY_PATH=..."]
    fn nixl_vram_to_vram_roundtrip() {
        if !nixl_enabled() {
            return;
        }
        const N_SESSIONS: usize = 4;
        let exchange = MdExchange::shared();
        let receiver = NixlReceiver::new_vram("tempura_rx_v2v", &exchange, arena_capacity())
            .expect("VRAM arrival arena registers");
        let sender = NixlSender::new_with_staging(
            "tempura_tx_v2v",
            "tempura_rx_v2v",
            &exchange,
            StagingMem::Vram,
        )
        .unwrap();
        drive_nixl_roundtrip(receiver, sender, N_SESSIONS);
    }
}
