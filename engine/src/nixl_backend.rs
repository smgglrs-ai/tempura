//! NIXL byte-mover backend for [`super::TransferEndpoint`] (feature `nixl`).
//!
//! TCB boundary: this module moves opaque framed bytes between two NIXL
//! agents and reports arrivals via notifications. It does NOT interpret
//! page semantics — `net_transfer::PageAssembler` above it owns ordering,
//! dedup and conservation.
//!
//! v1 protocol (copy-based, correctness first):
//! - The receiver owns one registered DRAM arena, announced out-of-band
//!   (NIXL local metadata + arena address/len) through an [`MdExchange`].
//! - The sender accumulates framed messages (same framing as the loopback:
//!   0xFF=header, 0x00=page) and `flush()`es them as ONE Write transfer
//!   into the receiver's arena at offset 0, carrying the stream length in
//!   the transfer's notification message.
//! - The receiver parses the arena after each notification.
//!
//! v1 limitations (recorded follow-ups, do not paper over):
//! - ONE flush in flight: a second flush overwrites the arena before the
//!   receiver may have read the first (single-slot, no seq/ack).
//! - Each flush copies through a fresh staging buffer (zero-copy transfer
//!   directly from `PagedKvCache` page memory is the follow-up).
//! - The arena has a fixed capacity (TEMPURA_NIXL_ARENA_MB, default 64);
//!   larger streams error rather than silently truncate.

use crate::net_transfer::{
    parse_framed, Arrived, SessionHeader, ShippedPage, TransferEndpoint, TransferError,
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
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

const DEFAULT_ARENA_BYTES: usize = 64 << 20;

fn arena_capacity() -> usize {
    std::env::var("TEMPURA_NIXL_ARENA_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(64)
        << 20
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
                // receiver side: bind (SO_REUSEADDR so reruns work), serve
                // the metadata once per connecting sender
                let listener = std::net::TcpListener::bind(bind)
                    .map_err(|e| TransferError::Backend(e.to_string()))?;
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
    arrived: VecDeque<Arrived>,
}

impl NixlReceiver {
    /// Create the receiver, register its arena, announce metadata.
    pub fn new(name: &str, exchange: &MdExchange) -> Result<Self, TransferError> {
        let agent = Agent::new(name).map_err(|e| TransferError::Backend(e.to_string()))?;
        let (_mems, params) = agent
            .get_plugin_params(&backend_name())
            .map_err(|e| TransferError::Backend(e.to_string()))?;
        let backend = agent
            .create_backend(&backend_name(), &params)
            .map_err(|e| TransferError::Backend(e.to_string()))?;
        let mut arena = DramBuffer::new(vec![0u8; arena_capacity()]);
        arena.register_with(&agent)?;
        let md = agent
            .get_local_md()
            .map_err(|e| TransferError::Backend(e.to_string()))?;
        let addr = arena.data.as_ptr() as usize;
        let len = arena.data.len();
        exchange.publish(name, md, addr, len)?;
        Ok(Self {
            agent,
            _backend: backend,
            arena,
            arrived: VecDeque::new(),
        })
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
        for (_agent_name, messages) in taken.iter() {
            for msg in messages {
                let stream_len: usize = msg
                    .trim()
                    .parse()
                    .map_err(|_| {
                        TransferError::Backend(format!(
                            "bad notification: {:?} (len {})",
                            msg,
                            msg.len()
                        ))
                    })?;
                let arena = &self.arena.data;
                if stream_len > arena.len() {
                    return Err(TransferError::Backend("stream longer than arena".into()));
                }
                let events = parse_framed(&arena[..stream_len])?;
                self.arrived.extend(events);
            }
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
}

impl NixlSender {
    pub fn new(name: &str, receiver_name: &str, exchange: &MdExchange) -> Result<Self, TransferError> {
        let agent = Agent::new(name).map_err(|e| TransferError::Backend(e.to_string()))?;
        let (_mems, params) = agent
            .get_plugin_params(&backend_name())
            .map_err(|e| TransferError::Backend(e.to_string()))?;
        let backend = agent
            .create_backend(&backend_name(), &params)
            .map_err(|e| TransferError::Backend(e.to_string()))?;
        Ok(Self {
            agent,
            _backend: backend,
            remote_name: None,
            remote_addr: 0,
            remote_len: 0,
            pending: Vec::new(),
            exchange: exchange.clone(),
            receiver_name: receiver_name.to_string(),
        })
    }

    /// Ship everything accumulated so far as one Write into the receiver's
    /// arena. Blocks until the transfer completes locally.
    /// v1: only ONE flush may be in flight per session — a second flush
    /// overwrites the single-slot arena.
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
        }
        let remote_name = self.remote_name.clone().unwrap();

        let stream = std::mem::take(&mut self.pending);
        let stream_len = stream.len();
        if self.remote_len > 0 && stream_len > self.remote_len {
            return Err(TransferError::Backend(format!(
                "stream {stream_len}B exceeds receiver arena {}B",
                self.remote_len
            )));
        }
        let mut local = DramBuffer::new(stream);
        local.register_with(&self.agent)?;

        let mut local_dlist = XferDescList::new(MemType::Dram)
            .map_err(|e| TransferError::Backend(e.to_string()))?;
        local_dlist
            .add_storage_desc(&local)
            .map_err(|e| TransferError::Backend(e.to_string()))?;
        let mut remote_dlist = XferDescList::new(MemType::Dram)
            .map_err(|e| TransferError::Backend(e.to_string()))?;
        // NIXL pairs local/remote descriptors by size: the remote desc must
        // cover exactly the stream bytes at the arena's base.
        remote_dlist.add_desc(self.remote_addr, stream_len, 0);

        let mut xfer_args = OptArgs::new().map_err(|e| TransferError::Backend(e.to_string()))?;
        xfer_args
            .set_has_notification(true)
            .map_err(|e| TransferError::Backend(e.to_string()))?;
        xfer_args
            .set_notification_message(stream_len.to_string().as_bytes())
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
        header_from_session, session_to_pages, SessionReceiver, ReceiverState,
    };

    fn nixl_enabled() -> bool {
        std::env::var("TEMPURA_NIXL_TESTS").map(|v| v == "1").unwrap_or(false)
    }

    fn demo_transfer() -> crate::session::SessionTransfer {
        let num_layers = 2;
        let num_kv_heads = 3;
        let head_dim = 4;
        let seq_len = 10;
        let stride = num_kv_heads * head_dim;
        let mut k_data = Vec::new();
        let mut v_data = Vec::new();
        for layer in 0..num_layers {
            k_data.push((0..seq_len * stride).map(|i| (i + layer * 100) as f32).collect());
            v_data.push((0..seq_len * stride).map(|i| -((i + layer * 100) as f32)).collect());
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
            position: 10,
            seed: 7,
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

        let transfer = demo_transfer();
        let header = header_from_session(&transfer, 4);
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
}
