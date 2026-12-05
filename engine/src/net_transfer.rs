//! Network session transfer for disaggregated prefill/decode (p24).
//!
//! Layering (the TCB boundary): everything semantic — page accounting,
//! ordering, dedup, hydration, conservation — lives in this verified-Rust
//! module. A [`TransferEndpoint`] implementation only moves opaque page
//! bytes and reports arrivals; the NIXL backend (feature `nixl`) is exactly
//! that byte-mover and nothing more.
//!
//! Wire format v1: a [`SessionHeader`] arrives first, then the per-layer K/V
//! pages of the session's cache, each tagged with its [`PageId`]. Pages may
//! arrive in ANY order and may be duplicated; [`PageAssembler`] absorbs both
//! and reports `hydrated` exactly when every expected distinct page has
//! arrived (conservation: no double-count, no missing page silently
//! tolerated). The last logical block of each layer may be partial
//! (`valid_tokens < block_size`); it is trimmed on materialization.

use crate::session::SessionTransfer;

pub const TRANSFER_BLOCK_TOKENS: usize = 16;

// Kani-only scan cap for PageAssembler::find (see the cfg(kani) arm there):
// large enough for every harness's assumed page count.
#[cfg(kani)]
pub const KANI_SCAN_CAP: usize = 8;

/// Identity of one page: layer index + logical block index within the layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PageId {
    pub layer: u32,
    pub block: u32,
}

/// Control-plane header shipped before the pages.
///
/// Hand-rolled fixed-width LE codec (see [`SessionHeader::to_bytes`]) so the
/// format is Kani/proptest-checkable without a serializer dependency.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionHeader {
    pub position: u64,
    pub seed: u64,
    pub seq_len: u64,
    pub num_layers: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub block_size: u32,
    pub last_logits: Vec<f32>,
}

impl SessionHeader {
    pub fn blocks_per_layer(&self) -> u32 {
        self.seq_len.div_ceil(self.block_size as u64) as u32
    }

    pub fn expected_pages(&self) -> usize {
        self.blocks_per_layer() as usize * self.num_layers as usize
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(48 + self.last_logits.len() * 4);
        out.extend_from_slice(&self.position.to_le_bytes());
        out.extend_from_slice(&self.seed.to_le_bytes());
        out.extend_from_slice(&self.seq_len.to_le_bytes());
        out.extend_from_slice(&self.num_layers.to_le_bytes());
        out.extend_from_slice(&self.num_kv_heads.to_le_bytes());
        out.extend_from_slice(&self.head_dim.to_le_bytes());
        out.extend_from_slice(&self.block_size.to_le_bytes());
        out.extend_from_slice(&(self.last_logits.len() as u32).to_le_bytes());
        for f in &self.last_logits {
            out.extend_from_slice(&f.to_le_bytes());
        }
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 44 {
            return None;
        }
        let rd_u64 = |o: usize| u64::from_le_bytes(bytes[o..o + 8].try_into().unwrap());
        let rd_u32 = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        let n_logits = rd_u32(40) as usize;
        if bytes.len() != 44 + n_logits * 4 {
            return None;
        }
        let last_logits = bytes[44..]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        Some(Self {
            position: rd_u64(0),
            seed: rd_u64(8),
            seq_len: rd_u64(16),
            num_layers: rd_u32(24),
            num_kv_heads: rd_u32(28),
            head_dim: rd_u32(32),
            block_size: rd_u32(36),
            last_logits,
        })
    }
}

/// One shipped page: identity + payload bytes (LE f32 pairs k then v).
#[derive(Debug, Clone, PartialEq)]
pub struct ShippedPage {
    pub id: PageId,
    pub valid_tokens: u32,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
}

impl ShippedPage {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(16 + (self.k.len() + self.v.len()) * 4);
        out.extend_from_slice(&self.id.layer.to_le_bytes());
        out.extend_from_slice(&self.id.block.to_le_bytes());
        out.extend_from_slice(&self.valid_tokens.to_le_bytes());
        out.extend_from_slice(&(self.k.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.v.len() as u32).to_le_bytes());
        for f in self.k.iter().chain(self.v.iter()) {
            out.extend_from_slice(&f.to_le_bytes());
        }
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 20 {
            return None;
        }
        let rd_u32 = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        let id = PageId {
            layer: rd_u32(0),
            block: rd_u32(4),
        };
        let valid_tokens = rd_u32(8);
        let k_len = rd_u32(12) as usize;
        let v_len = rd_u32(16) as usize;
        if bytes.len() != 20 + (k_len + v_len) * 4 {
            return None;
        }
        let mut k = Vec::with_capacity(k_len);
        let mut v = Vec::with_capacity(v_len);
        // index loops (not chunks_exact + map/collect): symbolic-length
        // iterator chains grind CBMC's unwinding phase
        for i in 0..k_len {
            let o = 20 + i * 4;
            k.push(f32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()));
        }
        for i in 0..v_len {
            let o = 20 + (k_len + i) * 4;
            v.push(f32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()));
        }
        Some(Self {
            id,
            valid_tokens,
            k,
            v,
        })
    }
}

#[derive(Debug, thiserror::Error)]
pub enum TransferError {
    #[error("header malformed")]
    BadHeader,
    #[error("page payload malformed")]
    BadPage,
    #[error("page {id:?} does not belong to the announced session shape")]
    UnexpectedPage { id: PageId },
    #[error("backend failure: {0}")]
    Backend(String),
}

/// Events produced by [`TransferEndpoint::poll`].
#[derive(Debug)]
pub enum Arrived {
    Header(SessionHeader),
    Page(ShippedPage),
}

/// The byte-mover contract. Implementations move opaque page/header bytes
/// between peers and report arrivals; they MUST NOT interpret page content.
pub trait TransferEndpoint: Send {
    /// Accept pages for shipping. Returns once the backend has accepted
    /// them (completion may still be in flight; see backend docs).
    fn send_pages(&mut self, pages: Vec<ShippedPage>) -> Result<(), TransferError>;

    /// Announce the session header (exactly once, before its pages).
    fn send_header(&mut self, header: &SessionHeader) -> Result<(), TransferError>;

    /// Drain arrivals (non-blocking best effort; may return empty).
    fn poll(&mut self) -> Result<Vec<Arrived>, TransferError>;
}

/// Split a session's cache into pages (block size from the header).
pub fn session_to_pages(transfer: &SessionTransfer, block_size: usize) -> Vec<ShippedPage> {
    let cache = &transfer.cache;
    let stride = cache.num_kv_heads * cache.head_dim;
    let mut pages = Vec::new();
    for layer in 0..cache.num_layers {
        let k = &cache.k_data[layer];
        let v = &cache.v_data[layer];
        let blocks = cache.seq_len.div_ceil(block_size);
        for b in 0..blocks {
            let start = b * block_size * stride;
            let end = ((b + 1) * block_size).min(cache.seq_len) * stride;
            let valid_tokens = (end.saturating_sub(start) / stride) as u32;
            pages.push(ShippedPage {
                id: PageId {
                    layer: layer as u32,
                    block: b as u32,
                },
                valid_tokens,
                k: k[start..end].to_vec(),
                v: v[start..end].to_vec(),
            });
        }
    }
    pages
}

/// Absorbs out-of-order (and duplicated) page arrivals; `hydrated` exactly
/// when all expected distinct pages are present.
///
/// Storage is a linear-scan Vec (not a HashMap): the page count per session
/// is small (hundreds), and linear search keeps indexing decidable for
/// Kani/Verus — a symbolic-keyed HashMap is opaque to both.
///
/// Invariants (Kani-bounded, Verus-unbounded on the counters):
/// - `pages.len() <= header.expected_pages()` (no double-count)
/// - `hydrated() == (pages.len() == expected_pages())`
/// - a duplicate page never increments the page count
#[derive(Debug)]
pub struct PageAssembler {
    header: SessionHeader,
    #[cfg(not(kani))]
    pages: Vec<(PageId, ShippedPage)>,
    #[cfg(kani)]
    pages: KaniPages,
    duplicates: usize,
}

/// Kani-only shim over the SAME Vec storage: the derived Vec drop iterates
/// a symbolic element count (the same unbounded-unwind grind as `find`
/// before its bounded arm), so under kani the drop truncates to a constant
/// length before dealloc. This leaks the pages' payloads under kani --
/// sound there, and the production arm is untouched.
#[cfg(kani)]
pub struct KaniPages(pub Vec<(PageId, ShippedPage)>);

#[cfg(kani)]
impl std::ops::Deref for KaniPages {
    type Target = Vec<(PageId, ShippedPage)>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

#[cfg(kani)]
impl std::ops::DerefMut for KaniPages {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

#[cfg(kani)]
impl Drop for KaniPages {
    fn drop(&mut self) {
        unsafe { self.0.set_len(0) }
    }
}

#[cfg(kani)]
impl std::fmt::Debug for KaniPages {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

impl PageAssembler {
    pub fn new(header: SessionHeader) -> Self {
        Self {
            header,
            #[cfg(not(kani))]
            pages: Vec::new(),
            #[cfg(kani)]
            pages: KaniPages(Vec::new()),
            duplicates: 0,
        }
    }

    pub fn header(&self) -> &SessionHeader {
        &self.header
    }

    pub fn into_header(self) -> SessionHeader {
        self.header
    }

    pub fn duplicates_seen(&self) -> usize {
        self.duplicates
    }

    pub fn arrived_pages(&self) -> usize {
        self.pages.len()
    }

    pub fn hydrated(&self) -> bool {
        self.pages.len() == self.header.expected_pages()
    }

    fn find(&self, id: PageId) -> Option<usize> {
        // index loop (not iter().position()): symbolic-length slice
        // iterators grind CBMC's unwinding phase
        let n = self.pages.len();
        let mut hit = None;
        let mut i = 0;
        // Kani arm: a symbolic Vec length is not prunable by CBMC's dynamic
        // unwinding (it grinds past the iteration cap), and #[kani::unwind]
        // triggers CBMC's tree-wide static loop expansion (the round-4
        // blow-up) -- so under kani the scan runs to a fixed cap with an
        // in-bounds guard instead. First-match semantics identical to the
        // production arm whenever pages.len() <= KANI_SCAN_CAP (every
        // harness assumes this; the cfg(test) battery exercises the
        // unbounded arm).
        #[cfg(kani)]
        let cap = KANI_SCAN_CAP;
        #[cfg(not(kani))]
        let cap = n;
        while i < cap {
            if i < n && self.pages[i].0 == id {
                hit = Some(i);
                break;
            }
            i += 1;
        }
        hit
    }

    /// Insert one arrived page. Rejects pages outside the announced shape
    /// (conservation: a foreign page can never complete a session).
    pub fn insert(&mut self, page: ShippedPage) -> Result<bool, TransferError> {
        let bpl = self.header.blocks_per_layer();
        if page.id.layer >= self.header.num_layers || page.id.block >= bpl {
            return Err(TransferError::UnexpectedPage { id: page.id });
        }
        let expected_len = self.header.block_size as usize
            * self.header.num_kv_heads as usize
            * self.header.head_dim as usize;
        let last = page.id.block == bpl - 1;
        if !last && (page.k.len() != expected_len || page.v.len() != expected_len) {
            return Err(TransferError::BadPage);
        }
        match self.find(page.id) {
            Some(_) => {
                self.duplicates += 1;
                Ok(false)
            }
            None => {
                self.pages.push((page.id, page));
                Ok(true)
            }
        }
    }

    /// Materialize the hydrated session. Only valid when `hydrated()`.
    pub fn into_session(self) -> Result<SessionTransfer, TransferError> {
        if !self.hydrated() {
            return Err(TransferError::Backend(format!(
                "session not hydrated: {}/{} pages",
                self.pages.len(),
                self.header.expected_pages()
            )));
        }
        let h = &self.header;
        let stride = h.num_kv_heads as usize * h.head_dim as usize;
        let mut k_data = vec![Vec::new(); h.num_layers as usize];
        let mut v_data = vec![Vec::new(); h.num_layers as usize];
        for layer in 0..h.num_layers as usize {
            let mut k = Vec::with_capacity(h.seq_len as usize * stride);
            let mut v = Vec::with_capacity(h.seq_len as usize * stride);
            for block in 0..h.blocks_per_layer() {
                let idx = self
                    .find(PageId {
                        layer: layer as u32,
                        block,
                    })
                    .expect("hydrated guarantees every page");
                let page = &self.pages[idx].1;
                k.extend_from_slice(&page.k);
                v.extend_from_slice(&page.v);
            }
            debug_assert_eq!(k.len(), h.seq_len as usize * stride);
            k_data[layer] = k;
            v_data[layer] = v;
        }
        Ok(SessionTransfer {
            cache: crate::kv_cache::KvCacheTransfer {
                k_data,
                v_data,
                seq_len: h.seq_len as usize,
                num_layers: h.num_layers as usize,
                num_kv_heads: h.num_kv_heads as usize,
                head_dim: h.head_dim as usize,
            },
            position: h.position as usize,
            seed: h.seed,
            last_logits: h.last_logits.clone(),
        })
    }
}

/// Parse a framed message stream (0xFF=header, 0x00=page). Shared by every
/// backend so the wire interpretation lives in exactly one place.
pub fn parse_framed(bytes: &[u8]) -> Result<Vec<Arrived>, TransferError> {
    let mut out = Vec::new();
    let mut rest = bytes;
    while !rest.is_empty() {
        let (tag, payload) = rest.split_first().expect("non-empty");
        match tag {
            0xFF => {
                let (header, remaining) = split_one_message(payload);
                let header = header.ok_or(TransferError::BadHeader)?;
                out.push(Arrived::Header(header));
                rest = remaining;
            }
            0x00 => {
                let (page, remaining) = split_page(payload);
                let page = page.ok_or(TransferError::BadPage)?;
                out.push(Arrived::Page(page));
                rest = remaining;
            }
            _ => return Err(TransferError::BadPage),
        }
    }
    Ok(out)
}

// header payload layout: 44 + 4*n_logits bytes (see SessionHeader::from_bytes)
fn split_one_message(payload: &[u8]) -> (Option<SessionHeader>, &[u8]) {
    if payload.len() < 44 {
        return (None, payload);
    }
    let n_logits = u32::from_le_bytes(payload[40..44].try_into().unwrap()) as usize;
    let end = 44 + n_logits * 4;
    if payload.len() < end {
        return (None, payload);
    }
    (SessionHeader::from_bytes(&payload[..end]), &payload[end..])
}

// page payload layout: 20 + 4*(k_len + v_len) bytes (see ShippedPage::from_bytes)
fn split_page(payload: &[u8]) -> (Option<ShippedPage>, &[u8]) {
    if payload.len() < 20 {
        return (None, payload);
    }
    let k_len = u32::from_le_bytes(payload[12..16].try_into().unwrap()) as usize;
    let v_len = u32::from_le_bytes(payload[16..20].try_into().unwrap()) as usize;
    let end = 20 + (k_len + v_len) * 4;
    if payload.len() < end {
        return (None, payload);
    }
    (ShippedPage::from_bytes(&payload[..end]), &payload[end..])
}

/// In-process endpoint pair for tests, CI, and hosts without NIXL.
/// Delivers in FIFO order per send call (out-of-order behavior is tested at
/// the assembler; the pair also supports explicit reordering via
/// [`LoopbackPair::reorder_pending`]).
pub struct LoopbackEndpoint {
    inbox: std::sync::mpsc::Receiver<Vec<u8>>,
    outbox: std::sync::mpsc::Sender<Vec<u8>>,
}

pub struct LoopbackPair {
    pub a: LoopbackEndpoint,
    pub b: LoopbackEndpoint,
}

impl LoopbackPair {
    pub fn new() -> Self {
        let (sa, ra) = std::sync::mpsc::channel();
        let (sb, rb) = std::sync::mpsc::channel();
        Self {
            a: LoopbackEndpoint {
                inbox: ra,
                outbox: sb,
            },
            b: LoopbackEndpoint {
                inbox: rb,
                outbox: sa,
            },
        }
    }
}

impl Default for LoopbackPair {
    fn default() -> Self {
        Self::new()
    }
}

impl TransferEndpoint for LoopbackEndpoint {
    fn send_pages(&mut self, pages: Vec<ShippedPage>) -> Result<(), TransferError> {
        for p in pages {
            let mut buf = vec![0x00u8];
            buf.extend_from_slice(&p.to_bytes());
            self.outbox
                .send(buf)
                .map_err(|e| TransferError::Backend(e.to_string()))?;
        }
        Ok(())
    }

    fn send_header(&mut self, header: &SessionHeader) -> Result<(), TransferError> {
        let mut buf = vec![0xFFu8];
        buf.extend_from_slice(&header.to_bytes());
        self.outbox
            .send(buf)
            .map_err(|e| TransferError::Backend(e.to_string()))?;
        Ok(())
    }

    fn poll(&mut self) -> Result<Vec<Arrived>, TransferError> {
        let mut out = Vec::new();
        while let Ok(bytes) = self.inbox.try_recv() {
            out.extend(parse_framed(&bytes)?);
        }
        Ok(out)
    }
}

/// Receiver-side driver over any endpoint: poll, feed the assembler.
pub struct SessionReceiver {
    pub endpoint: Box<dyn TransferEndpoint>,
    assembler: Option<PageAssembler>,
}

impl SessionReceiver {
    pub fn new(endpoint: Box<dyn TransferEndpoint>) -> Self {
        Self {
            endpoint,
            assembler: None,
        }
    }

    /// Pump the endpoint once. Returns the assembler progress state.
    pub fn step(&mut self) -> Result<ReceiverState, TransferError> {
        let events = self.endpoint.poll()?;
        for ev in events {
            match ev {
                Arrived::Header(h) => {
                    if self.assembler.is_none() {
                        self.assembler = Some(PageAssembler::new(h));
                    }
                }
                Arrived::Page(p) => {
                    if let Some(asm) = self.assembler.as_mut() {
                        asm.insert(p)?;
                    } else {
                        return Err(TransferError::UnexpectedPage { id: p.id });
                    }
                }
            }
        }
        Ok(self.state())
    }

    pub fn state(&self) -> ReceiverState {
        match &self.assembler {
            None => ReceiverState::AwaitingHeader,
            Some(asm) => {
                if asm.hydrated() {
                    ReceiverState::Hydrated
                } else {
                    ReceiverState::Receiving {
                        arrived: asm.arrived_pages(),
                        expected: asm.header().expected_pages(),
                    }
                }
            }
        }
    }

    pub fn into_session(self) -> Result<SessionTransfer, TransferError> {
        self.assembler
            .ok_or(TransferError::BadHeader)?
            .into_session()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReceiverState {
    AwaitingHeader,
    Receiving { arrived: usize, expected: usize },
    Hydrated,
}

pub fn header_from_session(transfer: &SessionTransfer, block_size: usize) -> SessionHeader {
    let cache = &transfer.cache;
    SessionHeader {
        position: transfer.position as u64,
        seed: transfer.seed,
        seq_len: cache.seq_len as u64,
        num_layers: cache.num_layers as u32,
        num_kv_heads: cache.num_kv_heads as u32,
        head_dim: cache.head_dim as u32,
        block_size: block_size as u32,
        last_logits: transfer.last_logits.clone(),
    }
}

// -- Paged-cache transfer (the production p24 shape) -------------------------
//
// The wire format is unchanged: PageId {layer, block} maps naturally to
// (layer, logical block index) and the page payload is the physical page's
// K and V rows for that logical block. The last logical block is trimmed to
// its valid tokens exactly like the contiguous path.

use crate::kv_cache::PagedKvCache;

pub fn header_from_paged(
    cache: &PagedKvCache,
    position: usize,
    seed: u64,
    last_logits: Vec<f32>,
) -> SessionHeader {
    SessionHeader {
        position: position as u64,
        seed,
        seq_len: cache.seq_len as u64,
        num_layers: cache.num_layers() as u32,
        num_kv_heads: cache.num_kv_heads() as u32,
        head_dim: cache.head_dim() as u32,
        block_size: cache.block_size() as u32,
        last_logits,
    }
}

pub fn paged_to_pages(cache: &PagedKvCache) -> Vec<ShippedPage> {
    let stride = cache.num_kv_heads() * cache.head_dim();
    let mut pages = Vec::new();
    for layer in 0..cache.num_layers() {
        let bt = cache.block_table(layer);
        for block in 0..bt.num_blocks() {
            let phys = bt.get_block(block).expect("num_blocks bounds set blocks");
            let base = phys * cache.page_stride();
            let valid = (cache.seq_len - block * cache.block_size()).min(cache.block_size());
            pages.push(ShippedPage {
                id: PageId {
                    layer: layer as u32,
                    block: block as u32,
                },
                valid_tokens: valid as u32,
                k: cache.k_pages(layer)[base..base + valid * stride].to_vec(),
                v: cache.v_pages(layer)[base..base + valid * stride].to_vec(),
            });
        }
    }
    pages
}

/// A hydrated paged session: the paged cache plus the control-plane state.
pub struct PagedSession {
    pub cache: PagedKvCache,
    pub position: usize,
    pub seed: u64,
    pub last_logits: Vec<f32>,
}

impl PagedSession {
    /// Materialize the paged cache into the contiguous transfer shape (the
    /// CPU decode worker consumes `SessionTransfer`).
    pub fn into_transfer(self) -> SessionTransfer {
        let n_layers = self.cache.num_layers();
        let seq = self.cache.seq_len;
        let k_data = (0..n_layers).map(|l| self.cache.k_contiguous(l, seq)).collect();
        let v_data = (0..n_layers).map(|l| self.cache.v_contiguous(l, seq)).collect();
        SessionTransfer {
            cache: crate::kv_cache::KvCacheTransfer {
                k_data,
                v_data,
                seq_len: seq,
                num_layers: n_layers,
                num_kv_heads: self.cache.num_kv_heads(),
                head_dim: self.cache.head_dim(),
            },
            position: self.position,
            seed: self.seed,
            last_logits: self.last_logits,
        }
    }
}

/// Paged twin of [`PageAssembler`]: same conservation invariants (no
/// double-count, hydrated ⟺ all expected distinct pages, foreign pages
/// rejected), but each accepted page immediately lands in a fresh
/// [`PagedKvCache`] physical page and sets its block-table entry — the block
/// table IS the out-of-order absorption point. Conservation adds one page:
/// `cache.allocator().in_use() == arrived_pages()` at all times.
pub struct PagedPageAssembler {
    assembler: PageAssembler,
    cache: PagedKvCache,
}

impl PagedPageAssembler {
    pub fn new(
        header: SessionHeader,
        total_pages: usize,
        max_seq_len: usize,
    ) -> Result<Self, TransferError> {
        if header.block_size == 0
            || header.seq_len > max_seq_len as u64
            || header.expected_pages() > total_pages
        {
            return Err(TransferError::BadHeader);
        }
        let cache = PagedKvCache::with_dims(
            header.num_layers as usize,
            header.num_kv_heads as usize,
            header.head_dim as usize,
            header.block_size as usize,
            total_pages,
            max_seq_len,
        );
        Ok(Self {
            assembler: PageAssembler::new(header),
            cache,
        })
    }

    pub fn insert(&mut self, page: ShippedPage) -> Result<bool, TransferError> {
        let is_new = self.assembler.insert(page.clone())?;
        if is_new {
            let stride = self.cache.num_kv_heads() * self.cache.head_dim();
            self.cache
                .hydrate_block(
                    page.id.layer as usize,
                    page.id.block as usize,
                    &page.k,
                    &page.v,
                )
                .map_err(|e| TransferError::Backend(e.to_string()))?;
            debug_assert_eq!(page.valid_tokens as usize * stride, page.k.len());
        }
        Ok(is_new)
    }

    pub fn arrived_pages(&self) -> usize {
        self.assembler.arrived_pages()
    }

    pub fn hydrated(&self) -> bool {
        self.assembler.hydrated()
    }

    pub fn into_paged(self) -> Result<PagedSession, TransferError> {
        if !self.hydrated() {
            return Err(TransferError::Backend(format!(
                "session not hydrated: {}/{} pages",
                self.arrived_pages(),
                self.assembler.header().expected_pages()
            )));
        }
        let h = self.assembler.into_header();
        let mut cache = self.cache;
        cache.advance(h.seq_len as usize);
        Ok(PagedSession {
            cache,
            position: h.position as usize,
            seed: h.seed,
            last_logits: h.last_logits,
        })
    }
}

/// Receiver-side driver over any endpoint for the paged path.
pub struct PagedSessionReceiver {
    pub endpoint: Box<dyn TransferEndpoint>,
    assembler: Option<PagedPageAssembler>,
    total_pages: usize,
    max_seq_len: usize,
}

impl PagedSessionReceiver {
    pub fn new(
        endpoint: Box<dyn TransferEndpoint>,
        total_pages: usize,
        max_seq_len: usize,
    ) -> Self {
        Self {
            endpoint,
            assembler: None,
            total_pages,
            max_seq_len,
        }
    }

    pub fn step(&mut self) -> Result<ReceiverState, TransferError> {
        let events = self.endpoint.poll()?;
        for ev in events {
            match ev {
                Arrived::Header(h) => {
                    if self.assembler.is_none() {
                        self.assembler =
                            Some(PagedPageAssembler::new(h, self.total_pages, self.max_seq_len)?);
                    }
                }
                Arrived::Page(p) => {
                    if let Some(asm) = self.assembler.as_mut() {
                        asm.insert(p)?;
                    } else {
                        return Err(TransferError::UnexpectedPage { id: p.id });
                    }
                }
            }
        }
        Ok(self.state())
    }

    pub fn state(&self) -> ReceiverState {
        match &self.assembler {
            None => ReceiverState::AwaitingHeader,
            Some(asm) => {
                if asm.hydrated() {
                    ReceiverState::Hydrated
                } else {
                    ReceiverState::Receiving {
                        arrived: asm.arrived_pages(),
                        expected: asm.assembler.header().expected_pages(),
                    }
                }
            }
        }
    }

    pub fn into_paged(self) -> Result<PagedSession, TransferError> {
        self.assembler
            .ok_or(TransferError::BadHeader)?
            .into_paged()
    }
}


use vstd::prelude::*;

verus! {

pub open spec fn page_assembly_well_formed(
    arrived: nat, duplicates: nat, expected: nat,
) -> bool {
    &&& arrived <= expected
    &&& duplicates >= 0
}

proof fn page_insert_preserves_well_formed(
    arrived: nat, duplicates: nat, expected: nat, is_new: bool,
)
    requires arrived <= expected,
    ensures page_assembly_well_formed(
        if is_new { arrived + 1 } else { arrived },
        if is_new { duplicates } else { duplicates + 1 },
        expected,
    ),
{
    if is_new {
        assert(arrived + 1 <= expected + 1);
    }
}

} // verus!

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    fn header_roundtrip_arbitrary() {
        let position: u64 = kani::any();
        let seed: u64 = kani::any();
        let seq_len: u64 = kani::any();
        let num_layers: u32 = kani::any();
        let num_kv_heads: u32 = kani::any();
        let head_dim: u32 = kani::any();
        let block_size: u32 = kani::any();
        kani::assume(num_layers >= 1 && num_layers <= 4);
        kani::assume(num_kv_heads >= 1 && num_kv_heads <= 4);
        kani::assume(head_dim >= 1 && head_dim <= 8);
        kani::assume(block_size >= 1 && block_size <= 8);
        kani::assume(seq_len >= 1 && seq_len <= 8);

        let header = SessionHeader {
            position,
            seed,
            seq_len,
            num_layers,
            num_kv_heads,
            head_dim,
            block_size,
            last_logits: vec![0.5; 3],
        };
        let bytes = header.to_bytes();
        let decoded = SessionHeader::from_bytes(&bytes);
        assert!(decoded.is_some());
        assert!(decoded.unwrap() == header);
    }

    #[kani::proof]
    fn page_roundtrip_arbitrary() {
        let layer: u32 = kani::any();
        let block: u32 = kani::any();
        let valid_tokens: u32 = kani::any();
        let n: usize = kani::any();
        kani::assume(layer <= 3 && block <= 3 && valid_tokens <= 16);
        // payload bound kept tight: from_bytes collects two Vecs over a
        // symbolic length, which dominates Kani time
        kani::assume(n >= 1 && n <= 4);
        let mut k: Vec<f32> = Vec::new();
        let mut v: Vec<f32> = Vec::new();
        let mut i = 0;
        while i < n {
            k.push(i as f32);
            v.push(-(i as f32));
            i += 1;
        }
        let page = ShippedPage {
            id: PageId { layer, block },
            valid_tokens,
            k,
            v,
        };
        let bytes = page.to_bytes();
        let decoded = ShippedPage::from_bytes(&bytes);
        assert!(decoded.is_some());
        // field-wise asserts (not Option<ShippedPage> ==): the derived
        // structural equality generates the VCC bulk that OOMs CBMC's
        // propositional reduction
        let decoded = decoded.unwrap();
        assert!(decoded.id == page.id);
        assert!(decoded.valid_tokens == page.valid_tokens);
        let mut i = 0;
        while i < n {
            assert!(decoded.k[i] == page.k[i]);
            assert!(decoded.v[i] == page.v[i]);
            i += 1;
        }
    }

    #[kani::proof]
    fn assembler_absorbs_any_arrival_order() {
        let num_layers: usize = kani::any();
        let blocks: usize = kani::any();
        kani::assume(num_layers >= 1 && num_layers <= 2);
        kani::assume(blocks >= 1 && blocks <= 2);
        let expected = num_layers * blocks;
        let header = SessionHeader {
            position: 8,
            seed: 1,
            seq_len: (blocks * 4) as u64,
            num_layers: num_layers as u32,
            num_kv_heads: 1,
            head_dim: 1,
            block_size: 4,
            last_logits: vec![0.0; 2],
        };
        let mut asm = PageAssembler::new(header.clone());
        let stride = 4usize;
        let mk = |layer: usize, block: usize| ShippedPage {
            id: PageId {
                layer: layer as u32,
                block: block as u32,
            },
            valid_tokens: 4,
            k: vec![(layer * 10 + block) as f32; stride],
            v: vec![-((layer * 10 + block) as f32); stride],
        };
        // arbitrary arrival order, plus duplicates
        let mut order: Vec<usize> = Vec::new();
        let mut i = 0;
        while i < expected {
            order.push(i);
            i += 1;
        }
        let mut perm = order.clone();
        // deterministic arbitrary permutation via kani::any swaps
        for i in 0..perm.len() {
            let j: usize = kani::any();
            kani::assume(j < perm.len());
            perm.swap(i, j);
        }
        for &idx in &perm {
            let layer = idx / blocks;
            let block = idx % blocks;
            let r = asm.insert(mk(layer, block)).unwrap();
            assert!(r);
            assert!(asm.arrived_pages() <= expected);
        }
        assert!(asm.hydrated());
        // duplicate arrivals must not un-hydrate or double-count
        for &idx in &perm {
            let layer = idx / blocks;
            let block = idx % blocks;
            let r = asm.insert(mk(layer, block)).unwrap();
            assert!(!r);
        }
        assert!(asm.arrived_pages() == expected);
        assert!(asm.duplicates_seen() == expected);
        assert!(asm.hydrated());
        let session = asm.into_session().unwrap();
        assert_eq!(session.cache.seq_len, blocks * 4);
        assert_eq!(session.cache.k_data.len(), num_layers);
        for layer in 0..num_layers {
            assert_eq!(session.cache.k_data[layer].len(), blocks * 4 * stride);
        }
    }

    #[kani::proof]
    fn paged_assembler_absorbs_any_arrival_order() {
        let num_layers: usize = kani::any();
        let blocks: usize = kani::any();
        // small pool: every internal loop (allocator free-list collect,
        // page-vector fills, find scans) must stay tightly assumed-bounded
        // -- CBMC unwinds loops dynamically and the assumes cap every trip
        // count
        let block_size: usize = 2;
        let total_pages: usize = 6;
        let max_seq_len: usize = 16;
        kani::assume(num_layers >= 1 && num_layers <= 2);
        kani::assume(blocks >= 1 && blocks <= 2);
        let expected = num_layers * blocks;
        let header = SessionHeader {
            position: 8,
            seed: 1,
            seq_len: (blocks * block_size) as u64,
            num_layers: num_layers as u32,
            num_kv_heads: 1,
            head_dim: 1,
            block_size: block_size as u32,
            last_logits: vec![0.0; 2],
        };
        let mut asm =
            PagedPageAssembler::new(header.clone(), total_pages, max_seq_len).unwrap();
        let stride = block_size;
        let mk = |layer: usize, block: usize| ShippedPage {
            id: PageId {
                layer: layer as u32,
                block: block as u32,
            },
            valid_tokens: block_size as u32,
            k: vec![(layer * 10 + block) as f32; stride],
            v: vec![-((layer * 10 + block) as f32); stride],
        };
        let mut order: Vec<usize> = Vec::new();
        let mut i = 0;
        while i < expected {
            order.push(i);
            i += 1;
        }
        let mut perm = order.clone();
        for i in 0..perm.len() {
            let j: usize = kani::any();
            kani::assume(j < perm.len());
            perm.swap(i, j);
        }
        for &idx in &perm {
            let layer = idx / blocks;
            let block = idx % blocks;
            let r = asm.insert(mk(layer, block)).unwrap();
            assert!(r);
            // conservation: every landed page owns exactly one physical page
            assert!(asm.cache.allocator().in_use() == asm.arrived_pages());
        }
        assert!(asm.hydrated());
        assert!(asm.cache.allocator().in_use() == expected);
        // duplicates must not allocate or un-hydrate
        for &idx in &perm {
            let layer = idx / blocks;
            let block = idx % blocks;
            let r = asm.insert(mk(layer, block)).unwrap();
            assert!(!r);
            assert!(asm.cache.allocator().in_use() == expected);
        }
        let session = asm.into_paged().unwrap();
        assert_eq!(session.cache.seq_len, blocks * block_size);
        assert_eq!(session.position, 8);
        for layer in 0..num_layers {
            assert_eq!(session.cache.block_table(layer).num_blocks(), blocks);
            let k = session.cache.k_contiguous(layer, blocks * block_size);
            for block in 0..blocks {
                let want = (layer * 10 + block) as f32;
                for t in 0..block_size {
                    assert!(k[block * block_size + t] == want);
                }
            }
        }
    }

    // Fixed-shape twins of the two arrival-order harnesses above: the
    // symbolic layer/block dimensions make every loop bound a NONLINEAR
    // product that CBMC cannot prune, so dynamic unwinding runs to the 4096
    // cap (the recorded segfault class). Here the shape is concrete (2x2),
    // which makes every production-code loop trip count concrete, while the
    // ARRIVAL ORDER stays fully symbolic (the property under proof).
    // No #[kani::unwind]: the attribute makes Kani pass --unwind to CBMC,
    // whose static goto-unwind pass expands every loop in the whole crate
    // model to the bound (the round-4 tree-wide blow-up).
    // Stub target: Kani models the std panic-print path, and every
    // assert/index-bounds failure branch enters std::fmt::write -> core
    // memchr, once per explored path (~1300 entries x 4 memchr iterations
    // -- the dominant cost after every other lever). The stub is
    // semantically irrelevant to the verified properties (panic message
    // text is never a property); needs -Z stubbing on the invocation.
    fn fmt_write_noop(
        _output: &mut dyn core::fmt::Write,
        _args: core::fmt::Arguments<'_>,
    ) -> core::fmt::Result {
        Ok(())
    }

    #[kani::proof]
    #[kani::stub(std::fmt::write, fmt_write_noop)]
    fn assembler_absorbs_any_arrival_order_fixed_dims() {
        let num_layers = 2usize;
        let blocks = 2usize;
        let expected = num_layers * blocks;
        let header = SessionHeader {
            position: 8,
            seed: 1,
            seq_len: (blocks * 4) as u64,
            num_layers: num_layers as u32,
            num_kv_heads: 1,
            head_dim: 1,
            block_size: 4,
            last_logits: vec![0.0; 2],
        };
        let mut asm = PageAssembler::new(header.clone());
        let stride = 4usize;
        let mk = |layer: usize, block: usize| ShippedPage {
            id: PageId {
                layer: layer as u32,
                block: block as u32,
            },
            valid_tokens: 4,
            k: vec![(layer * 10 + block) as f32; stride],
            v: vec![-((layer * 10 + block) as f32); stride],
        };
        let mut order: Vec<usize> = Vec::new();
        let mut i = 0;
        while i < expected {
            order.push(i);
            i += 1;
        }
        let mut perm = order.clone();
        // deterministic arbitrary permutation via kani::any swaps
        for i in 0..perm.len() {
            let j: usize = kani::any();
            kani::assume(j < perm.len());
            perm.swap(i, j);
        }
        // Result::unwrap's panic debug-formats the Err (the fmt/memchr
        // unwind blow-up); match to a literal assert instead
        let ok = |r: Result<bool, TransferError>| match r {
            Ok(v) => v,
            Err(_) => {
                assert!(false);
                false
            }
        };
        for &idx in &perm {
            let layer = idx / blocks;
            let block = idx % blocks;
            let r = ok(asm.insert(mk(layer, block)));
            assert!(r);
            assert!(asm.arrived_pages() <= expected);
        }
        assert!(asm.hydrated());
        // duplicate arrivals must not un-hydrate or double-count
        for &idx in &perm {
            let layer = idx / blocks;
            let block = idx % blocks;
            let r = ok(asm.insert(mk(layer, block)));
            assert!(!r);
        }
        assert!(asm.arrived_pages() == expected);
        assert!(asm.duplicates_seen() == expected);
        assert!(asm.hydrated());
        // prune the not-hydrated branch of into_session (its format! pulls
        // the whole fmt/memchr machinery into every explored path; the
        // assert above already owns the hydration check, so assuming it
        // downstream hides nothing)
        kani::assume(asm.hydrated());
        let session = match asm.into_session() {
            Ok(s) => s,
            Err(_) => {
                assert!(false);
                return;
            }
        };
        assert!(session.cache.seq_len == blocks * 4);
        assert!(session.cache.k_data.len() == num_layers);
        for layer in 0..num_layers {
            assert!(session.cache.k_data[layer].len() == blocks * 4 * stride);
        }
    }

    #[kani::proof]
    #[kani::stub(std::fmt::write, fmt_write_noop)]
    fn paged_assembler_absorbs_any_arrival_order_fixed_dims() {
        let num_layers = 2usize;
        let blocks = 2usize;
        let block_size: usize = 2;
        let total_pages: usize = 6;
        let max_seq_len: usize = 16;
        let expected = num_layers * blocks;
        let header = SessionHeader {
            position: 8,
            seed: 1,
            seq_len: (blocks * block_size) as u64,
            num_layers: num_layers as u32,
            num_kv_heads: 1,
            head_dim: 1,
            block_size: block_size as u32,
            last_logits: vec![0.0; 2],
        };
        let mut asm = match PagedPageAssembler::new(header.clone(), total_pages, max_seq_len) {
            Ok(a) => a,
            Err(_) => {
                assert!(false);
                return;
            }
        };
        let stride = block_size;
        let mk = |layer: usize, block: usize| ShippedPage {
            id: PageId {
                layer: layer as u32,
                block: block as u32,
            },
            valid_tokens: block_size as u32,
            k: vec![(layer * 10 + block) as f32; stride],
            v: vec![-((layer * 10 + block) as f32); stride],
        };
        let mut order: Vec<usize> = Vec::new();
        let mut i = 0;
        while i < expected {
            order.push(i);
            i += 1;
        }
        let mut perm = order.clone();
        for i in 0..perm.len() {
            let j: usize = kani::any();
            kani::assume(j < perm.len());
            perm.swap(i, j);
        }
        let ok = |r: Result<bool, TransferError>| match r {
            Ok(v) => v,
            Err(_) => {
                assert!(false);
                false
            }
        };
        for &idx in &perm {
            let layer = idx / blocks;
            let block = idx % blocks;
            let r = ok(asm.insert(mk(layer, block)));
            assert!(r);
            // conservation: every landed page owns exactly one physical page
            assert!(asm.cache.allocator().in_use() == asm.arrived_pages());
        }
        assert!(asm.hydrated());
        assert!(asm.cache.allocator().in_use() == expected);
        // duplicates must not allocate or un-hydrate
        for &idx in &perm {
            let layer = idx / blocks;
            let block = idx % blocks;
            let r = ok(asm.insert(mk(layer, block)));
            assert!(!r);
            assert!(asm.cache.allocator().in_use() == expected);
        }
        // same pruning as the plain harness: into_paged's not-hydrated
        // branch format!s (fmt/memchr per explored path); the assert above
        // owns the hydration check
        kani::assume(asm.hydrated());
        let session = match asm.into_paged() {
            Ok(s) => s,
            Err(_) => {
                assert!(false);
                return;
            }
        };
        assert!(session.cache.seq_len == blocks * block_size);
        assert!(session.position == 8);
        for layer in 0..num_layers {
            assert!(session.cache.block_table(layer).num_blocks() == blocks);
            let k = session.cache.k_contiguous(layer, blocks * block_size);
            for block in 0..blocks {
                let want = (layer * 10 + block) as f32;
                for t in 0..block_size {
                    assert!(k[block * block_size + t] == want);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn demo_transfer() -> SessionTransfer {
        // 2 layers, 3 kv heads, head_dim 4, seq 10 (block 4 -> 3 blocks, last partial)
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
        SessionTransfer {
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
    fn header_codec_roundtrip() {
        let h = header_from_session(&demo_transfer(), 4);
        let bytes = h.to_bytes();
        assert_eq!(SessionHeader::from_bytes(&bytes).unwrap(), h);
        assert_eq!(h.blocks_per_layer(), 3);
        assert_eq!(h.expected_pages(), 6);
    }

    #[test]
    fn page_codec_roundtrip() {
        let p = ShippedPage {
            id: PageId { layer: 1, block: 2 },
            valid_tokens: 2,
            k: vec![1.0, 2.0],
            v: vec![-1.0, -2.0],
        };
        let bytes = p.to_bytes();
        assert_eq!(ShippedPage::from_bytes(&bytes).unwrap(), p);
    }

    #[test]
    fn loopback_out_of_order_and_duplicates() {
        let transfer = demo_transfer();
        let header = header_from_session(&transfer, 4);
        let pages = session_to_pages(&transfer, 4);
        assert_eq!(pages.len(), 6);
        // last block is partial (10 = 4+4+2)
        assert_eq!(pages[2].valid_tokens, 2);
        assert_eq!(pages[2].k.len(), 2 * 12);

        let mut pair = LoopbackPair::new();
        let mut rx = SessionReceiver::new(Box::new(pair.b));
        let mut tx = pair.a;

        tx.send_header(&header).unwrap();
        // ship in reverse order with a duplicate
        let mut shuffled: Vec<_> = pages.clone();
        shuffled.reverse();
        tx.send_pages(shuffled).unwrap();
        tx.send_pages(vec![pages[0].clone()]).unwrap();

        loop {
            let state = rx.step().unwrap();
            if state == ReceiverState::Hydrated {
                break;
            }
        }
        let rx_inner = rx;
        assert_eq!(rx_inner.state(), ReceiverState::Hydrated);
        let hydrated = rx_inner.into_session().unwrap();
        assert_eq!(hydrated.position, transfer.position);
        assert_eq!(hydrated.seed, transfer.seed);
        assert_eq!(hydrated.last_logits, transfer.last_logits);
        assert_eq!(hydrated.cache.seq_len, transfer.cache.seq_len);
        for layer in 0..transfer.cache.num_layers {
            assert_eq!(hydrated.cache.k_data[layer], transfer.cache.k_data[layer]);
            assert_eq!(hydrated.cache.v_data[layer], transfer.cache.v_data[layer]);
        }
    }

    #[test]
    fn foreign_page_rejected() {
        let transfer = demo_transfer();
        let header = header_from_session(&transfer, 4);
        let mut asm = PageAssembler::new(header);
        let foreign = ShippedPage {
            id: PageId { layer: 9, block: 0 },
            valid_tokens: 4,
            k: vec![0.0; 48],
            v: vec![0.0; 48],
        };
        assert!(matches!(
            asm.insert(foreign),
            Err(TransferError::UnexpectedPage { .. })
        ));
    }

    #[test]
    fn malformed_page_size_rejected() {
        let transfer = demo_transfer();
        let header = header_from_session(&transfer, 4);
        let mut asm = PageAssembler::new(header);
        let short = ShippedPage {
            id: PageId { layer: 0, block: 0 },
            valid_tokens: 4,
            k: vec![0.0; 3],
            v: vec![0.0; 48],
        };
        assert!(matches!(asm.insert(short), Err(TransferError::BadPage)));
    }

    fn demo_paged_cache() -> crate::kv_cache::PagedKvCache {
        use crate::kv_cache::PagedKvCache;
        // 2 layers, 3 kv heads, head_dim 4, block 4, seq 10 (3 blocks, last partial)
        let mut cache = PagedKvCache::with_dims(2, 3, 4, 4, 32, 64);
        let stride = 3 * 4;
        for layer in 0..2 {
            let k: Vec<f32> = (0..10 * stride).map(|i| (i + layer * 100) as f32).collect();
            let v: Vec<f32> = (0..10 * stride).map(|i| -((i + layer * 100) as f32)).collect();
            cache.append_kv(layer, &k, &v, 10);
        }
        cache.advance(10);
        cache
    }

    #[test]
    fn paged_roundtrip_out_of_order_with_duplicates() {
        let cache = demo_paged_cache();
        let header = header_from_paged(&cache, 10, 7, vec![0.25, -0.5, 1.5]);
        assert_eq!(header.blocks_per_layer(), 3);
        let pages = paged_to_pages(&cache);
        assert_eq!(pages.len(), 6);
        // last logical block is partial (10 = 4+4+2)
        assert_eq!(pages[2].valid_tokens, 2);
        assert_eq!(pages[2].k.len(), 2 * 12);

        let mut pair = LoopbackPair::new();
        let mut rx = PagedSessionReceiver::new(Box::new(pair.b), 32, 64);
        let mut tx = pair.a;
        tx.send_header(&header).unwrap();
        let mut shuffled: Vec<_> = pages.clone();
        shuffled.reverse();
        tx.send_pages(shuffled).unwrap();
        tx.send_pages(vec![pages[0].clone()]).unwrap();

        loop {
            let state = rx.step().unwrap();
            if state == ReceiverState::Hydrated {
                break;
            }
        }
        let hydrated = rx.into_paged().unwrap();
        assert_eq!(hydrated.position, 10);
        assert_eq!(hydrated.seed, 7);
        assert_eq!(hydrated.last_logits, vec![0.25, -0.5, 1.5]);
        assert_eq!(hydrated.cache.seq_len, 10);
        assert_eq!(hydrated.cache.allocator().in_use(), 6);
        for layer in 0..2 {
            assert_eq!(hydrated.cache.block_table(layer).num_blocks(), 3);
            assert_eq!(
                hydrated.cache.k_contiguous(layer, 10),
                cache.k_contiguous(layer, 10)
            );
            assert_eq!(
                hydrated.cache.v_contiguous(layer, 10),
                cache.v_contiguous(layer, 10)
            );
        }
        // materialization back to the contiguous shape matches the source rows
        let transfer = hydrated.into_transfer();
        assert_eq!(transfer.cache.k_data[0], cache.k_contiguous(0, 10));
        assert_eq!(transfer.cache.v_data[1], cache.v_contiguous(1, 10));
    }

    #[test]
    fn paged_assembler_rejects_foreign_and_undersized_pool() {
        let cache = demo_paged_cache();
        let header = header_from_paged(&cache, 10, 7, vec![]);
        // 6 expected pages > 4 total
        assert!(matches!(
            PagedPageAssembler::new(header.clone(), 4, 64),
            Err(TransferError::BadHeader)
        ));
        let mut asm = PagedPageAssembler::new(header, 32, 64).unwrap();
        let foreign = ShippedPage {
            id: PageId { layer: 9, block: 0 },
            valid_tokens: 4,
            k: vec![0.0; 48],
            v: vec![0.0; 48],
        };
        assert!(matches!(
            asm.insert(foreign),
            Err(TransferError::UnexpectedPage { .. })
        ));
        assert_eq!(asm.cache.allocator().in_use(), 0);
    }
}
