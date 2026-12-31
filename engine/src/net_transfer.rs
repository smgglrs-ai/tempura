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
///
/// STATE PAGES (round 20): a session may carry extra non-KV state (qwen4
/// QSA/GDN) as `state_pages` additional pages after the KV pages (PageId
/// `layer = STATE_PAGE_LAYER`, payload = the [`crate::session::
/// ExtraSessionState`] wire words in `k`, `v` empty). The discriminator is
/// the HIGH BIT of `block_size` — old wire pairs (bit clear) decode
/// unchanged with `state_pages = 0`; a new receiver rejects an old
/// header carrying state pages by length. Same-build pairing stays the
/// deployment assumption (as with the v3 announcement).
#[derive(Debug, Clone, PartialEq)]
pub struct SessionHeader {
    pub session_id: u64,
    pub position: u64,
    pub seed: u64,
    pub seq_len: u64,
    pub num_layers: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub block_size: u32,
    /// Extra state pages riding after the KV pages (0 = none).
    pub state_pages: u32,
    pub last_logits: Vec<f32>,
}

/// PageId layer reserved for extra-state pages (KV layers are 0-based,
/// so `u32::MAX` can never collide with a real layer).
pub const STATE_PAGE_LAYER: u32 = u32::MAX;

/// High bit of `SessionHeader::block_size`: set iff the header carries
/// the trailing `state_pages` word (the round-20 shape discriminator).
const BLOCK_SIZE_STATE_FLAG: u32 = 1 << 31;

impl SessionHeader {
    pub fn blocks_per_layer(&self) -> u32 {
        self.seq_len.div_ceil(self.block_size as u64) as u32
    }

    pub fn expected_pages(&self) -> usize {
        self.blocks_per_layer() as usize * self.num_layers as usize + self.state_pages as usize
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(56 + self.last_logits.len() * 4);
        out.extend_from_slice(&self.position.to_le_bytes());
        out.extend_from_slice(&self.seed.to_le_bytes());
        out.extend_from_slice(&self.seq_len.to_le_bytes());
        out.extend_from_slice(&self.num_layers.to_le_bytes());
        out.extend_from_slice(&self.num_kv_heads.to_le_bytes());
        out.extend_from_slice(&self.head_dim.to_le_bytes());
        let flagged = if self.state_pages > 0 {
            self.block_size | BLOCK_SIZE_STATE_FLAG
        } else {
            self.block_size
        };
        out.extend_from_slice(&flagged.to_le_bytes());
        out.extend_from_slice(&self.session_id.to_le_bytes());
        out.extend_from_slice(&(self.last_logits.len() as u32).to_le_bytes());
        append_f32_le(&mut out, &self.last_logits);
        if self.state_pages > 0 {
            out.extend_from_slice(&self.state_pages.to_le_bytes());
        }
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 52 {
            return None;
        }
        let rd_u64 = |o: usize| u64::from_le_bytes(bytes[o..o + 8].try_into().unwrap());
        let rd_u32 = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        let n_logits = rd_u32(48) as usize;
        let flagged = rd_u32(36);
        let has_state = flagged & BLOCK_SIZE_STATE_FLAG != 0;
        let block_size = flagged & !BLOCK_SIZE_STATE_FLAG;
        let (state_pages, total_len) = if has_state {
            // round-20 shape: 52 fixed + logits + one trailing u32
            if block_size == 0 || bytes.len() != 56 + n_logits * 4 {
                return None;
            }
            (rd_u32(52 + n_logits * 4), 56 + n_logits * 4)
        } else {
            if bytes.len() != 52 + n_logits * 4 {
                return None;
            }
            (0, 52 + n_logits * 4)
        };
        let last_logits = decode_f32_le(&bytes[52..52 + n_logits * 4]);
        Some(Self {
            position: rd_u64(0),
            seed: rd_u64(8),
            seq_len: rd_u64(16),
            num_layers: rd_u32(24),
            num_kv_heads: rd_u32(28),
            head_dim: rd_u32(32),
            block_size,
            state_pages,
            session_id: rd_u64(40),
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
    /// Exact wire size of this page: 1 stream tag + 20 header bytes +
    /// 4 B per f32 k/v element (see [`session_stream_bytes`]).
    pub fn wire_len(&self) -> usize {
        20 + (self.k.len() + self.v.len()) * 4
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = vec![0u8; self.wire_len()];
        self.write_bytes_into(&mut out);
        out
    }

    /// Serialize into `out` (exactly [`Self::wire_len`] bytes — the
    /// sender's staging path writes straight into the registered buffer,
    /// no per-page temporary).
    pub fn write_bytes_into(&self, out: &mut [u8]) {
        write_page_body(out, self.id, self.valid_tokens, &self.k, &self.v);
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
        let kn = k_len * 4;
        let k = decode_f32_le(&bytes[20..20 + kn]);
        let v = decode_f32_le(&bytes[20 + kn..]);
        Some(Self {
            id,
            valid_tokens,
            k,
            v,
        })
    }
}

/// Serialize one page's 20-byte header + payloads into `out` (exactly
/// `20 + (k.len() + v.len()) * 4` bytes). Shared by [`ShippedPage::
/// write_bytes_into`] and [`write_page_frame`] so the owned and
/// slice-based ship paths are byte-identical by construction.
fn write_page_body(out: &mut [u8], id: PageId, valid_tokens: u32, k: &[f32], v: &[f32]) {
    debug_assert_eq!(out.len(), 20 + (k.len() + v.len()) * 4);
    write_page_head_words(&mut out[..20], id, valid_tokens, k.len(), v.len());
    let kn = k.len() * 4;
    copy_f32_le(&mut out[20..20 + kn], k);
    copy_f32_le(&mut out[20 + kn..], v);
}

/// Stream bytes of one full page frame: 1 tag byte + the page body.
pub fn page_frame_len(k_len: usize, v_len: usize) -> usize {
    21 + (k_len + v_len) * 4
}

/// The tag + 20-byte page-header prefix of a page frame (the zero-copy
/// flush stages ONLY this; the payloads ship as separate descriptors).
pub const PAGE_HEAD_BYTES: usize = 21;

/// Serialize just the tag + page header (exactly [`PAGE_HEAD_BYTES`]
/// bytes) — the header words are the shared body writer's, so the wire
/// layout is identical.
pub fn write_page_frame_head(
    dst: &mut [u8],
    id: PageId,
    valid_tokens: u32,
    k_len: usize,
    v_len: usize,
) {
    debug_assert_eq!(dst.len(), PAGE_HEAD_BYTES);
    dst[0] = 0x00;
    write_page_head_words(&mut dst[1..], id, valid_tokens, k_len, v_len);
}

/// The 20-byte page body header words (everything but the payloads).
fn write_page_head_words(
    out: &mut [u8],
    id: PageId,
    valid_tokens: u32,
    k_len: usize,
    v_len: usize,
) {
    debug_assert_eq!(out.len(), 20);
    out[0..4].copy_from_slice(&id.layer.to_le_bytes());
    out[4..8].copy_from_slice(&id.block.to_le_bytes());
    out[8..12].copy_from_slice(&valid_tokens.to_le_bytes());
    out[12..16].copy_from_slice(&(k_len as u32).to_le_bytes());
    out[16..20].copy_from_slice(&(v_len as u32).to_le_bytes());
}

/// Serialize one page frame (tag + body) into `dst` (exactly
/// [`page_frame_len`] bytes) straight from borrowed payload slices —
/// the zero-extra-pass ship path. Byte-identical to serializing the
/// equivalent [`ShippedPage`] (the body writer is shared).
pub fn write_page_frame(dst: &mut [u8], id: PageId, valid_tokens: u32, k: &[f32], v: &[f32]) {
    debug_assert_eq!(dst.len(), page_frame_len(k.len(), v.len()));
    dst[0] = 0x00;
    write_page_body(&mut dst[1..], id, valid_tokens, k, v);
}

// -- bulk LE f32 codec ---------------------------------------------------
//
// The wire format is fixed-width little-endian f32. On a little-endian
// host `f32::to_le_bytes`/`from_le_bytes` are the identity mapping of
// the in-memory bytes, so the production codec is ONE bulk byte copy —
// bit-identical to the per-element loop by construction (the round-14
// change; the loop form remains for big-endian hosts and, crucially,
// for Kani, where the memcpy intrinsic is opaque to CBMC and the
// per-element index loop is the verified shape — see
// page_roundtrip_arbitrary).

/// Copy `vals` as LE f32 words into `dst` (`dst.len() == vals.len()*4`).
#[cfg(all(target_endian = "little", not(kani)))]
#[inline]
fn copy_f32_le(dst: &mut [u8], vals: &[f32]) {
    // safety: reading any initialized f32 memory as raw bytes is sound
    // (u8 has no invalid bit patterns and alignment 1); the LE host
    // makes the byte order the wire's LE by definition.
    unsafe {
        std::ptr::copy_nonoverlapping(vals.as_ptr() as *const u8, dst.as_mut_ptr(), vals.len() * 4);
    }
}

#[cfg(any(not(target_endian = "little"), kani))]
#[inline]
fn copy_f32_le(dst: &mut [u8], vals: &[f32]) {
    for (i, f) in vals.iter().enumerate() {
        dst[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
    }
}

/// Append `vals` as LE f32 words to `out`.
#[inline]
fn append_f32_le(out: &mut Vec<u8>, vals: &[f32]) {
    let n = vals.len() * 4;
    out.reserve(n);
    let o = out.len();
    // safety: the reserved region is inside the allocation; u8 has no
    // invalid values, so a panic between set_len and the copy cannot
    // expose invalid memory through Drop.
    unsafe {
        out.set_len(o + n);
    }
    copy_f32_le(&mut out[o..], vals);
}

/// Decode `bytes` (a whole number of LE f32 words) into a Vec.
#[cfg(all(target_endian = "little", not(kani)))]
#[inline]
fn decode_f32_le(bytes: &[u8]) -> Vec<f32> {
    let n = bytes.len() / 4;
    let mut out = Vec::<f32>::with_capacity(n);
    // safety: the destination is n slots inside the Vec's f32-aligned
    // allocation; every bit pattern is a valid f32, and on an LE host
    // the byte copy is exactly per-element from_le_bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr() as *mut u8, n * 4);
        out.set_len(n);
    }
    out
}

#[cfg(any(not(target_endian = "little"), kani))]
fn decode_f32_le(bytes: &[u8]) -> Vec<f32> {
    // index loops (not chunks_exact + map/collect): symbolic-length
    // iterator chains grind CBMC's unwinding phase
    let n = bytes.len() / 4;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let o = i * 4;
        out.push(f32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()));
    }
    out
}

#[derive(Debug, thiserror::Error)]
pub enum TransferError {
    #[error("header malformed")]
    BadHeader,
    #[error("page payload malformed")]
    BadPage,
    #[error("page {id:?} does not belong to the announced session shape")]
    UnexpectedPage { id: PageId },
    #[error("session {id} announced twice on one stream")]
    DuplicateSession { id: u64 },
    #[error("unknown session {id}")]
    UnknownSession { id: u64 },
    #[error("backend failure: {0}")]
    Backend(String),
}

/// Events produced by [`TransferEndpoint::poll`].
#[derive(Debug, PartialEq)]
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

    /// Ship ONE page from borrowed payload slices. Semantically identical
    /// to `send_pages(vec![the equivalent page])` — the wire bytes are
    /// byte-identical — but implementations that build a contiguous
    /// framed stream (the NIXL DRAM sender) serialize straight from the
    /// caller's memory with no intermediate owned page. The default
    /// builds the owned page; efficient endpoints override this.
    fn send_page(
        &mut self,
        id: PageId,
        valid_tokens: u32,
        k: &[f32],
        v: &[f32],
    ) -> Result<(), TransferError> {
        self.send_pages(vec![ShippedPage {
            id,
            valid_tokens,
            k: k.to_vec(),
            v: v.to_vec(),
        }])
    }

    /// Announce the session header (exactly once, before its pages).
    fn send_header(&mut self, header: &SessionHeader) -> Result<(), TransferError>;

    /// Drain arrivals (non-blocking best effort; may return empty).
    fn poll(&mut self) -> Result<Vec<Arrived>, TransferError>;
}

/// The session's extra-state wire page (round 20): ONE page carrying the
/// [`crate::session::ExtraSessionState`] words in `k` (`v` empty,
/// `valid_tokens` 0). `None` when the transfer carries no extra state.
pub fn state_page_for(transfer: &crate::session::SessionTransfer) -> Option<ShippedPage> {
    let extra = transfer.extra.as_ref()?;
    Some(ShippedPage {
        id: PageId {
            layer: STATE_PAGE_LAYER,
            block: 0,
        },
        valid_tokens: 0,
        k: extra.to_wire_words(),
        v: Vec::new(),
    })
}

/// Ship the extra-state page for a transfer whose KV pages went out
/// through the PAGED ship path ([`send_paged_cache_pages`] /
/// `paged_to_pages`): the same state page the contiguous path appends,
/// emitted after the pool's pages. Callers must announce it via
/// [`header_from_paged_with_state`] with `state_pages = 1`.
pub fn send_extra_state_page<E: TransferEndpoint + ?Sized>(
    tx: &mut E,
    transfer: &crate::session::SessionTransfer,
) -> Result<(), TransferError> {
    if let Some(page) = state_page_for(transfer) {
        tx.send_page(page.id, page.valid_tokens, &page.k, &page.v)?;
    }
    Ok(())
}

/// Ship a contiguous session's KV as logical-block pages, slicing the
/// transfer's arrays IN PLACE (no `Vec<ShippedPage>` intermediate — the
/// round-15 zero-extra-pass ship path). Page boundaries, page order and
/// frame bytes are IDENTICAL to `session_to_pages(..)` + `send_pages`:
/// the same layer-major/block-minor iteration and the same
/// last-block trimming, serialized by the shared [`write_page_frame`].
/// The extra-state page (if any) rides AFTER the KV pages.
pub fn send_transfer_pages<E: TransferEndpoint + ?Sized>(
    tx: &mut E,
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
            tx.send_page(
                PageId {
                    layer: layer as u32,
                    block: b as u32,
                },
                ((end - start) / stride) as u32,
                &k[start..end],
                &v[start..end],
            )?;
        }
    }
    if let Some(page) = state_page_for(transfer) {
        tx.send_page(page.id, page.valid_tokens, &page.k, &page.v)?;
    }
    Ok(())
}

/// Split a session's cache into pages (block size from the header).
/// The extra-state page (if any) rides AFTER the KV pages.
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
    if let Some(page) = state_page_for(transfer) {
        pages.push(page);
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

    /// Whether `id` is already stored (a read-only peek — the paged twin
    /// uses it to hydrate from a page BEFORE handing ownership to
    /// `insert`, killing the per-page payload clone; `insert` stays the
    /// only mutator so the conservation proofs are untouched).
    pub fn contains(&self, id: PageId) -> bool {
        self.find(id).is_some()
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
        if !self.validate(&page)? {
            self.duplicates += 1;
            return Ok(false);
        }
        self.pages.push((page.id, page));
        Ok(true)
    }

    /// Validate one page against the announced shape and dedup state
    /// WITHOUT storing it: `Ok(true)` = new and well-formed (a following
    /// `insert` will store it), `Ok(false)` = duplicate, `Err` =
    /// foreign/malformed. The checks are exactly `insert`'s, factored out
    /// so the paged twin can hydrate from a page BEFORE handing ownership
    /// to `insert` (killing the per-page payload clone) while `insert`
    /// stays the only mutator for the conservation proofs.
    pub fn validate(&self, page: &ShippedPage) -> Result<bool, TransferError> {
        // extra-state pages (round 20): counted toward hydration, no KV
        // shape check (the payload is the ExtraSessionState wire blob —
        // structure is validated at decode, in
        // PageAssembler::into_session / PagedPageAssembler::into_paged)
        if page.id.layer == STATE_PAGE_LAYER {
            if self.header.state_pages == 0 || page.id.block >= self.header.state_pages {
                return Err(TransferError::UnexpectedPage { id: page.id });
            }
            return Ok(self.find(page.id).is_none());
        }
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
        Ok(self.find(page.id).is_none())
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
            extra: state_pages_to_extra(&self, h.state_pages)?,
        })
    }
}

/// Gather a hydrated assembler's extra-state pages (block order) and
/// decode them into the [`SessionTransfer`] payload. Shared by the
/// contiguous and paged materializers. `Err` = malformed state blob —
/// the session fails loudly.
fn state_pages_to_extra(
    assembler: &PageAssembler,
    n_state_pages: u32,
) -> Result<Option<crate::session::ExtraSessionState>, TransferError> {
    if n_state_pages == 0 {
        return Ok(None);
    }
    let mut words: Vec<f32> = Vec::new();
    for block in 0..n_state_pages {
        let idx = assembler
            .find(PageId {
                layer: STATE_PAGE_LAYER,
                block,
            })
            .expect("hydrated guarantees every page");
        let page = &assembler.pages[idx].1;
        words.extend_from_slice(&page.k);
    }
    crate::session::ExtraSessionState::from_wire_words(&words)
        .ok_or(TransferError::BadPage)
        .map(Some)
}

/// Parse a framed message stream (0xFF=header, 0x00=page). Shared by every
/// backend so the wire interpretation lives in exactly one place.
pub fn parse_framed(bytes: &[u8]) -> Result<Vec<Arrived>, TransferError> {
    let (events, err) = parse_framed_partial(bytes);
    match err {
        Some(e) => Err(e),
        None => Ok(events),
    }
}

/// Partial-parse twin of [`parse_framed`]: returns the events parsed before
/// the first malformed frame alongside the error that stopped the parse.
/// Receivers that isolate a corrupt session (instead of dropping the whole
/// arrival stream) use this: the flush's earlier events — crucially its
/// session header, which frames come first — stay usable, and the error can
/// be attributed to the session that header announced.
pub fn parse_framed_partial(bytes: &[u8]) -> (Vec<Arrived>, Option<TransferError>) {
    let mut out = Vec::new();
    let mut rest = bytes;
    while !rest.is_empty() {
        let (tag, payload) = rest.split_first().expect("non-empty");
        match tag {
            0xFF => {
                let (header, remaining) = split_one_message(payload);
                match header {
                    Some(h) => {
                        out.push(Arrived::Header(h));
                        rest = remaining;
                    }
                    None => return (out, Some(TransferError::BadHeader)),
                }
            }
            0x00 => {
                let (page, remaining) = split_page(payload);
                match page {
                    Some(p) => {
                        out.push(Arrived::Page(p));
                        rest = remaining;
                    }
                    None => return (out, Some(TransferError::BadPage)),
                }
            }
            _ => return (out, Some(TransferError::BadPage)),
        }
    }
    (out, None)
}

// header payload layout: 52 fixed + 4*n_logits bytes, plus one trailing
// u32 state_pages word when the block_size state flag is set (round 20 —
// see SessionHeader::from_bytes)
fn split_one_message(payload: &[u8]) -> (Option<SessionHeader>, &[u8]) {
    if payload.len() < 52 {
        return (None, payload);
    }
    let n_logits = u32::from_le_bytes(payload[48..52].try_into().unwrap()) as usize;
    let flagged = u32::from_le_bytes(payload[36..40].try_into().unwrap());
    let has_state = flagged & (1 << 31) != 0;
    let end = if has_state { 56 } else { 52 } + n_logits * 4;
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

/// Size of the receiver arena's trailing ack word. Shared with the NIXL
/// backend's `[slot0|slot1|ack]` layout so the sizing arithmetic below and
/// the layout stay in one contract.
pub const ARENA_ACK_BYTES: usize = 8;

/// Exact worst-case stream bytes one session occupies in a transfer slot:
/// the framed session header (1 tag + 52 fixed + 4 B per logit) plus one
/// framed page per (kv layer, block) (1 tag + 20 fixed + 4 B per f32 k/v
/// element — the wire is always f32, `KvCache::to_transfer` up-converts).
///
/// Pure checked integer arithmetic (the Kani/Verus-friendly sizing
/// contract the NIXL receiver's adaptive arena derives from). `None` on
/// invalid shapes (zero dims) or overflow — callers must treat `None` as
/// "cannot size" and fail loudly rather than guess.
pub fn session_stream_bytes(
    seq_len: usize,
    kv_slots: usize,
    kv_row: usize,
    vocab: usize,
    block_size: usize,
) -> Option<usize> {
    session_stream_bytes_with_state(seq_len, kv_slots, kv_row, vocab, block_size, 0)
}

/// [`session_stream_bytes`] plus the extra-state section (round 20):
/// `state_words` f32-carried words in ONE state page (1 tag + 20 fixed
/// frame bytes + 4 B per word) and the header's trailing `state_pages`
/// word. Pure checked arithmetic, same contract.
pub fn session_stream_bytes_with_state(
    seq_len: usize,
    kv_slots: usize,
    kv_row: usize,
    vocab: usize,
    block_size: usize,
    state_words: usize,
) -> Option<usize> {
    if kv_slots == 0 || kv_row == 0 || block_size == 0 {
        return None;
    }
    let blocks = seq_len.div_ceil(block_size);
    // k + v payloads: seq_len tokens x kv_slots layers x kv_row elems x 2 x 4 B
    let payload = seq_len
        .checked_mul(kv_slots)?
        .checked_mul(kv_row)?
        .checked_mul(8)?;
    // per-page framing: 1 tag + 20 fixed bytes, one page per (layer, block)
    let framing = kv_slots.checked_mul(blocks)?.checked_mul(21)?;
    // header framing: 1 tag + 52 fixed + 4 B per logit (+ 4 B state word
    // + the state page frame when state rides)
    let mut header = 53usize.checked_add(vocab.checked_mul(4)?)?;
    if state_words > 0 {
        header = header.checked_add(4)?;
        header = header.checked_add(21)?;
        header = header.checked_add(state_words.checked_mul(4)?)?;
    }
    header.checked_add(payload)?.checked_add(framing)
}

/// Total arena bytes for the double-buffered `[slot0|slot1|ack]` layout
/// whose slots must each hold `slot_need` stream bytes: `2*slot + ack`,
/// rounded up to the 8-multiple `arena_layout` requires. `None` on
/// overflow or a non-positive slot need.
pub fn arena_bytes_for_slot(slot_need: usize) -> Option<usize> {
    if slot_need == 0 {
        return None;
    }
    let total = slot_need.checked_mul(2)?.checked_add(ARENA_ACK_BYTES)?;
    Some(total.checked_add(7)? & !7usize)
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

    fn send_page(
        &mut self,
        id: PageId,
        valid_tokens: u32,
        k: &[f32],
        v: &[f32],
    ) -> Result<(), TransferError> {
        let mut buf = vec![0u8; page_frame_len(k.len(), v.len())];
        write_page_frame(&mut buf, id, valid_tokens, k, v);
        self.outbox
            .send(buf)
            .map_err(|e| TransferError::Backend(e.to_string()))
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

/// Multi-session twin of the single-session receiver drivers: routes one
/// shared arrival stream (ONE sender, sessions flushed back-to-back — each
/// flush carries exactly one header followed by that session's pages, the
/// SeqTracker discipline guarantees flush-level ordering) into per-session
/// assemblers keyed by the header's `session_id`. Pages bind to the most
/// recently announced session on the stream.
pub struct MultiSessionAssembler<A = PageAssembler> {
    sessions: Vec<(u64, A)>,
    current: Option<u64>,
}

/// The per-session absorption half needed by [`MultiSessionAssembler`]
/// (implemented by the contiguous and paged assemblers).
pub trait SessionPageSink {
    fn insert_page(&mut self, page: ShippedPage) -> Result<bool, TransferError>;
    fn is_hydrated(&self) -> bool;
}

impl SessionPageSink for PageAssembler {
    fn insert_page(&mut self, page: ShippedPage) -> Result<bool, TransferError> {
        self.insert(page)
    }
    fn is_hydrated(&self) -> bool {
        self.hydrated()
    }
}

impl SessionPageSink for PagedPageAssembler {
    fn insert_page(&mut self, page: ShippedPage) -> Result<bool, TransferError> {
        self.insert(page)
    }
    fn is_hydrated(&self) -> bool {
        self.hydrated()
    }
}

impl<A: SessionPageSink> Default for MultiSessionAssembler<A> {
    fn default() -> Self {
        Self::new()
    }
}

impl<A: SessionPageSink> MultiSessionAssembler<A> {
    pub fn new() -> Self {
        Self {
            sessions: Vec::new(),
            current: None,
        }
    }

    /// Apply one arrival; `make` constructs the per-session assembler from
    /// the header (the paged twin needs extra pool dims). Returns
    /// `Some(session_id)` when that session transitioned to fully hydrated
    /// with this event.
    pub fn apply_with(
        &mut self,
        ev: Arrived,
        make: impl FnOnce(SessionHeader) -> Result<A, TransferError>,
    ) -> Result<Option<u64>, TransferError> {
        match ev {
            Arrived::Header(h) => {
                let sid = h.session_id;
                if self.find(sid).is_some() {
                    return Err(TransferError::DuplicateSession { id: sid });
                }
                let asm = make(h)?;
                self.sessions.push((sid, asm));
                self.current = Some(sid);
                Ok(None)
            }
            Arrived::Page(p) => {
                let sid = self
                    .current
                    .ok_or(TransferError::UnexpectedPage { id: p.id })?;
                let idx = self
                    .find(sid)
                    .ok_or(TransferError::UnknownSession { id: sid })?;
                let (_, asm) = &mut self.sessions[idx];
                let was_hydrated = asm.is_hydrated();
                asm.insert_page(p)?;
                if !was_hydrated && asm.is_hydrated() {
                    Ok(Some(sid))
                } else {
                    Ok(None)
                }
            }
        }
    }

    /// The session the most recent header on the stream announced (pages
    /// bind to it). Receivers use this to attribute a corrupt flush or a
    /// rejected page to the session it belongs to.
    pub fn current_session(&self) -> Option<u64> {
        self.current
    }

    fn find(&self, sid: u64) -> Option<usize> {
        let mut i = 0;
        while i < self.sessions.len() {
            if self.sessions[i].0 == sid {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    pub fn session_count(&self) -> usize {
        self.sessions.len()
    }

    pub fn is_hydrated(&self, sid: u64) -> bool {
        self.find(sid)
            .map(|i| self.sessions[i].1.is_hydrated())
            .unwrap_or(false)
    }

    /// Remove and return a hydrated session's assembler. A late page for a
    /// taken session is a protocol violation (surfaces as
    /// [`TransferError::UnknownSession`]).
    pub fn take_session(&mut self, sid: u64) -> Option<A> {
        let idx = self.find(sid)?;
        Some(self.sessions.swap_remove(idx).1)
    }

    /// Drop sessions nobody waits for anymore (timed-out or failed
    /// requests) so half-hydrated assemblers cannot accumulate.
    pub fn retain_active(&mut self, active: impl Fn(u64) -> bool) {
        let mut i = 0;
        while i < self.sessions.len() {
            if active(self.sessions[i].0) {
                i += 1;
            } else {
                self.sessions.swap_remove(i);
            }
        }
        if let Some(cur) = self.current {
            if self.find(cur).is_none() {
                self.current = None;
            }
        }
    }
}

impl MultiSessionAssembler<PageAssembler> {
    pub fn apply(&mut self, ev: Arrived) -> Result<Option<u64>, TransferError> {
        self.apply_with(ev, |h| Ok(PageAssembler::new(h)))
    }
}

pub fn header_from_session(
    transfer: &SessionTransfer,
    block_size: usize,
    session_id: u64,
) -> SessionHeader {
    let cache = &transfer.cache;
    SessionHeader {
        session_id,
        position: transfer.position as u64,
        seed: transfer.seed,
        seq_len: cache.seq_len as u64,
        num_layers: cache.num_layers as u32,
        num_kv_heads: cache.num_kv_heads as u32,
        head_dim: cache.head_dim as u32,
        block_size: block_size as u32,
        state_pages: transfer.extra.is_some().then_some(1).unwrap_or(0),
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
    session_id: u64,
) -> SessionHeader {
    header_from_paged_with_state(cache, position, seed, last_logits, session_id, 0)
}

/// [`header_from_paged`] with extra state pages declared (round 20: the
/// paged ship path emits the state page after the pool's KV pages, so
/// the assembler's conservation count includes it).
pub fn header_from_paged_with_state(
    cache: &PagedKvCache,
    position: usize,
    seed: u64,
    last_logits: Vec<f32>,
    session_id: u64,
    state_pages: u32,
) -> SessionHeader {
    SessionHeader {
        session_id,
        position: position as u64,
        seed,
        seq_len: cache.seq_len as u64,
        num_layers: cache.num_layers() as u32,
        num_kv_heads: cache.num_kv_heads() as u32,
        head_dim: cache.head_dim() as u32,
        block_size: cache.block_size() as u32,
        state_pages,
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

/// Ship a `PagedKvCache`'s logical blocks straight from POOL PAGE MEMORY
/// (no `Vec<ShippedPage>` intermediate). Iteration order, page
/// boundaries and frame bytes are IDENTICAL to `paged_to_pages(..)` +
/// `send_pages` — only the intermediate owned copies are gone.
pub fn send_paged_cache_pages<E: TransferEndpoint + ?Sized>(
    tx: &mut E,
    cache: &PagedKvCache,
) -> Result<(), TransferError> {
    let stride = cache.num_kv_heads() * cache.head_dim();
    for layer in 0..cache.num_layers() {
        let bt = cache.block_table(layer);
        let k = cache.k_pages(layer);
        let v = cache.v_pages(layer);
        for block in 0..bt.num_blocks() {
            let phys = bt.get_block(block).expect("num_blocks bounds set blocks");
            let base = phys * cache.page_stride();
            let valid = (cache.seq_len - block * cache.block_size()).min(cache.block_size());
            tx.send_page(
                PageId {
                    layer: layer as u32,
                    block: block as u32,
                },
                valid as u32,
                &k[base..base + valid * stride],
                &v[base..base + valid * stride],
            )?;
        }
    }
    Ok(())
}

/// A hydrated paged session: the paged cache plus the control-plane state.
pub struct PagedSession {
    pub cache: PagedKvCache,
    pub position: usize,
    pub seed: u64,
    pub last_logits: Vec<f32>,
    /// Non-KV session state (qwen4 QSA/GDN; round 20) — decoded from the
    /// stream's state pages by the assembler, rebuilt into the live
    /// session by [`crate::session::InferenceSession::from_paged_session`].
    pub extra: Option<crate::session::ExtraSessionState>,
}

impl std::fmt::Debug for PagedSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PagedSession")
            .field("seq_len", &self.cache.seq_len)
            .field("position", &self.position)
            .field("seed", &self.seed)
            .finish_non_exhaustive()
    }
}

/// What a transfer wire hands the receiving side: the contiguous
/// [`SessionTransfer`] (PageAssembler arms) or the paged [`PagedSession`]
/// (PagedPageAssembler arms — paged-resident decode consumes it directly,
/// no `into_transfer` materialization; branch pd-paged-decode).
pub enum HydratedSession {
    Contiguous(SessionTransfer),
    Paged(PagedSession),
}

impl HydratedSession {
    pub fn last_logits(&self) -> &[f32] {
        match self {
            Self::Contiguous(t) => &t.last_logits,
            Self::Paged(p) => &p.last_logits,
        }
    }

    pub fn position(&self) -> usize {
        match self {
            Self::Contiguous(t) => t.position,
            Self::Paged(p) => p.position,
        }
    }

    /// Build the receiving side's inference session: contiguous transfer
    /// → the contiguous cache; paged → the paged-resident session (the
    /// quantized forward's paged arm reads the pool directly).
    pub fn into_inference_session(
        self,
        config: &crate::config::ModelConfig,
        trace_level: crate::trace::TraceLevel,
    ) -> crate::session::InferenceSession {
        match self {
            Self::Contiguous(t) => {
                crate::session::InferenceSession::from_transfer(t, config, trace_level)
            }
            Self::Paged(p) => {
                crate::session::InferenceSession::from_paged_session(p, config, trace_level)
            }
        }
    }
}

impl PagedSession {
    /// Materialize the paged cache into the contiguous transfer shape (the
    /// CPU decode worker consumes `SessionTransfer`).
    pub fn into_transfer(self) -> SessionTransfer {
        let n_layers = self.cache.num_layers();
        let seq = self.cache.seq_len;
        let k_data = (0..n_layers)
            .map(|l| self.cache.k_contiguous(l, seq))
            .collect();
        let v_data = (0..n_layers)
            .map(|l| self.cache.v_contiguous(l, seq))
            .collect();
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
            extra: self.extra,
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
        // Validate + dedup-check through the assembler's own logic first
        // (a duplicate or foreign page must behave EXACTLY like the
        // contiguous path and never touch the pool), then hydrate from
        // the page and hand ownership to the assembler — no payload
        // clone (the round-15 change; `insert` was `page.clone()`-based).
        let is_new = self.assembler.validate(&page)?;
        if is_new && page.id.layer != STATE_PAGE_LAYER {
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
        let stored = self.assembler.insert(page)?;
        debug_assert_eq!(is_new, stored);
        Ok(stored)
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
        let h = self.assembler.header().clone();
        let extra = state_pages_to_extra(&self.assembler, h.state_pages)?;
        let h = self.assembler.into_header();
        let mut cache = self.cache;
        cache.advance(h.seq_len as usize);
        Ok(PagedSession {
            cache,
            position: h.position as usize,
            seed: h.seed,
            last_logits: h.last_logits,
            extra,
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
                        self.assembler = Some(PagedPageAssembler::new(
                            h,
                            self.total_pages,
                            self.max_seq_len,
                        )?);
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
        self.assembler.ok_or(TransferError::BadHeader)?.into_paged()
    }
}

/// Outcome of observing a sequenced arrival (see [`SeqTracker`]).
#[derive(Debug)]
pub enum SeqOutcome<T> {
    /// seq <= last_applied or a duplicate of an already-buffered seq:
    /// counted and dropped (idempotent arrival absorption).
    Stale,
    /// Payloads now applicable, in seq order — the observed payload plus
    /// any buffered tail the observation completed. Empty = buffered only.
    Ready(Vec<T>),
}

/// Sequencing/dedup tracker for multi-flush byte-mover streams (round 6:
/// the receiver side of the double-buffered arena protocol).
///
/// The byte-mover reports (seq, payload) observations in ANY arrival
/// order; the tracker owns ALL ordering semantics in Rust above the FFI:
/// - seq 0 and seq <= last_applied are stale (counted, never re-applied)
/// - a duplicate of a buffered-but-not-yet-applicable seq is stale
/// - payloads are applied in strict seq order: an observation of the
///   next expected seq releases itself plus any contiguous buffered tail
///
/// Storage is a linear-scan Vec (no HashMap), keeps indexing decidable
/// for Kani/Verus — same discipline as [`PageAssembler`].
///
/// Invariants (conservation-style):
/// - `applied + pending.len() + stale_count == observations so far`
/// - pending seqs are pairwise distinct and all > last_applied
/// - `last_applied` is strictly nondecreasing, +1 per applied payload
#[derive(Debug)]
pub struct SeqTracker<T> {
    last_applied: u64,
    pending: Vec<(u64, T)>,
    stale_count: u64,
}

/// Pending-scan cap: under Kani this makes the symbolic Vec length
/// prunable (round-4 `KANI_SCAN_CAP` treatment — an uncapped
/// `while i < symbolic_len` unwinds to CBMC's iteration cap); in
/// production it is `usize::MAX`, so every capped loop condition and
/// drain budget is vacuous and semantics are UNCONDITIONALLY identical
/// to the uncapped form. The Kani arm is sound for trackers whose
/// pending buffer stays within the cap (the double-buffer protocol
/// bounds pending by the reorder window: the sender blocks flush N
/// until N-2 is applied, so pending cannot exceed ~2 in flight).
#[cfg(not(kani))]
pub const SEQ_SCAN_CAP: usize = usize::MAX;
#[cfg(kani)]
pub const SEQ_SCAN_CAP: usize = 8;

impl<T> SeqTracker<T> {
    /// Nothing applied; the first valid flush carries seq 1.
    pub fn new() -> Self {
        Self {
            last_applied: 0,
            pending: Vec::new(),
            stale_count: 0,
        }
    }

    pub fn last_applied(&self) -> u64 {
        self.last_applied
    }

    pub fn stale_count(&self) -> u64 {
        self.stale_count
    }

    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    /// Pure staleness query (seq 0, already applied, or duplicate of a
    /// buffered seq) — lets a receiver skip re-parsing a slot whose bytes
    /// a newer flush may already have overwritten.
    pub fn is_stale(&self, seq: u64) -> bool {
        if seq == 0 || seq <= self.last_applied {
            return true;
        }
        let mut i = 0;
        while i < self.pending.len() && i < SEQ_SCAN_CAP {
            if self.pending[i].0 == seq {
                return true;
            }
            i += 1;
        }
        false
    }

    /// Index loops (no iterator chains) and a plain Vec: the Kani-tractable
    /// form per the round-4/5 CBMC lessons. The pending scans are capped at
    /// [`SEQ_SCAN_CAP`]: under Kani the cap makes the symbolic Vec length
    /// prunable (the round-4 `KANI_SCAN_CAP` treatment — an uncapped
    /// `while i < symbolic_len` unwinds to the iteration cap); in
    /// production `usize::MAX` makes the conjunct vacuous, so semantics
    /// are identical whenever `pending.len() <= SEQ_SCAN_CAP` — true for
    /// every caller (pending grows one buffered flush at a time and the
    /// double-buffer protocol bounds it by the reorder window).
    pub fn observe(&mut self, seq: u64, payload: T) -> SeqOutcome<T> {
        if seq == 0 || seq <= self.last_applied {
            self.stale_count += 1;
            return SeqOutcome::Stale;
        }
        let mut i = 0;
        while i < self.pending.len() && i < SEQ_SCAN_CAP {
            if self.pending[i].0 == seq {
                self.stale_count += 1;
                return SeqOutcome::Stale;
            }
            i += 1;
        }
        if seq == self.last_applied + 1 {
            let mut ready = Vec::new();
            ready.push(payload);
            self.last_applied += 1;
            // drain the contiguous buffered tail; each drain removes one
            // entry, so pending.len() iterations suffice (the cap is the
            // same vacuous-in-production bound as the scans above)
            let mut budget: usize = SEQ_SCAN_CAP;
            loop {
                if budget == 0 {
                    break;
                }
                budget -= 1;
                let mut found = false;
                let mut j = 0;
                while j < self.pending.len() && j < SEQ_SCAN_CAP {
                    if self.pending[j].0 == self.last_applied + 1 {
                        self.last_applied += 1;
                        ready.push(self.pending.remove(j).1);
                        found = true;
                        break;
                    }
                    j += 1;
                }
                if !found {
                    break;
                }
            }
            SeqOutcome::Ready(ready)
        } else {
            self.pending.push((seq, payload));
            SeqOutcome::Ready(Vec::new())
        }
    }
}

impl<T> Default for SeqTracker<T> {
    fn default() -> Self {
        Self::new()
    }
}

/// Decision for a flush notification arriving at a receiver that is
/// currently applying epoch `cur_gen` (round 16, sender reconnect).
///
/// The epoch generation is granted by the receiver's metadata exchange
/// per SENDER LIFETIME (per resolved sender): a notification from a
/// NEWER epoch means a reconnecting sender's first flushes — the
/// sequencing state resets (the new sender restarts at seq 1, which the
/// old tracker would otherwise drop as stale); a notification from an
/// OLDER epoch is a dead sender's late in-flight flush — dropped, never
/// re-applied (re-applying old pages would corrupt the stream); the
/// same epoch processes through the [`SeqTracker`] as before.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EpochDecision {
    /// A new sender lifetime: reset the tracker, adopt `notif_gen`.
    Reset,
    /// A dead sender's late flush: drop the notification.
    Drop,
    /// Same epoch: normal seq tracking.
    Process,
}

/// Pure epoch trichotomy (index-free, Kani/Verus-tractable).
pub fn epoch_decision(cur_gen: u64, notif_gen: u64) -> EpochDecision {
    if notif_gen > cur_gen {
        EpochDecision::Reset
    } else if notif_gen < cur_gen {
        EpochDecision::Drop
    } else {
        EpochDecision::Process
    }
}

/// The receiver's ack word: `(epoch_gen << 32) | last_applied_in_epoch`.
///
/// Contract: `gen < 2^32` (one per metadata resolution — never
/// approachable) and `applied < 2^32` (flushes per sender lifetime).
/// For `gen == 0` the word IS the plain applied seq (the rounds 1-15
/// wire), so a legacy receiver's ack word reads identically.
///
/// The packing is strictly monotone lexicographically: a newer epoch's
/// zero point (`(g+1, 0)`) dominates EVERY word of epoch g, so a
/// reconnecting sender can distrust the stale pre-epoch ack word by
/// waiting for `pack(gen, 0)` while flush >= 3 backpressure keeps its
/// exact per-epoch meaning (pinned by proof in verus-verified and by
/// the Kani harnesses below).
pub fn pack_ack_word(gen: u64, applied: u64) -> u64 {
    debug_assert!(gen <= u32::MAX as u64 && applied <= u32::MAX as u64);
    (gen << 32) | applied
}

pub fn unpack_ack_word(word: u64) -> (u64, u64) {
    (word >> 32, word & 0xffff_ffff)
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

// round 16 (sender reconnect): the ack word packing
// (epoch_gen << 32 | applied) is STRICTLY monotone lexicographically —
// the canonical proofs live in verus-verified/src/net_transfer.rs; this
// inline mirror states the same property next to the packing code.
pub open spec fn ack_word_spec(gen: nat, applied: nat) -> nat
    recommends gen <= 0xFFFF_FFFF, applied <= 0xFFFF_FFFF
{
    gen * 0x1_0000_0000 + applied
}

proof fn ack_word_newer_epoch_dominates(g: nat, a: nat)
    requires g < 0xFFFF_FFFF, a <= 0xFFFF_FFFF,
    ensures ack_word_spec(g, a) < ack_word_spec(g + 1, 0),
{
}

proof fn ack_word_applied_strictly_monotone(g: nat, a: nat, b: nat)
    requires a < b,
    ensures ack_word_spec(g, a) < ack_word_spec(g, b),
{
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
        // round 20: prune the state-flag branch early — the legacy
        // shape never sets the high bit, and without this the CBMC
        // simplifier keeps BOTH from_bytes arms live through the Vec
        // heap round-trip (the measured 60+ min grind)
        kani::assume(block_size & (1 << 31) == 0);
        kani::assume(seq_len >= 1 && seq_len <= 8);

        let header = SessionHeader {
            position,
            seed,
            seq_len,
            num_layers,
            num_kv_heads,
            head_dim,
            block_size,
            state_pages: 0,
            session_id: 0,
            last_logits: vec![0.5; 3],
        };
        let bytes = header.to_bytes();
        let decoded = SessionHeader::from_bytes(&bytes);
        assert!(decoded.is_some());
        assert!(decoded.unwrap() == header);
    }

    /// Round 20: the STATE-carrying header shape (flag bit set, the
    /// trailing state_pages word) roundtrips; the legacy dual-decode of
    /// the same bytes picks the new shape exactly.
    #[kani::proof]
    fn header_roundtrip_state_shape() {
        let position: u64 = kani::any();
        let seed: u64 = kani::any();
        let seq_len: u64 = kani::any();
        let num_layers: u32 = kani::any();
        let num_kv_heads: u32 = kani::any();
        let head_dim: u32 = kani::any();
        let block_size: u32 = kani::any();
        let state_pages: u32 = kani::any();
        kani::assume(num_layers >= 1 && num_layers <= 4);
        kani::assume(num_kv_heads >= 1 && num_kv_heads <= 4);
        kani::assume(head_dim >= 1 && head_dim <= 8);
        kani::assume(block_size >= 1 && block_size <= 8);
        kani::assume(state_pages >= 1 && state_pages <= 4);
        kani::assume(seq_len >= 1 && seq_len <= 8);

        let header = SessionHeader {
            position,
            seed,
            seq_len,
            num_layers,
            num_kv_heads,
            head_dim,
            block_size,
            state_pages,
            session_id: 0,
            last_logits: vec![0.5; 3],
        };
        let bytes = header.to_bytes();
        // the new shape is 4 bytes longer than the legacy shape of the
        // same logits — the discriminator's length signature
        assert_eq!(bytes.len(), 56 + 3 * 4);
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
            state_pages: 0,
            session_id: 0,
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
            state_pages: 0,
            session_id: 0,
            last_logits: vec![0.0; 2],
        };
        let mut asm = PagedPageAssembler::new(header.clone(), total_pages, max_seq_len).unwrap();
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
            state_pages: 0,
            session_id: 0,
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
            state_pages: 0,
            session_id: 0,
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

    // Round 6: the multi-flush sequencing tracker. Fixed observation
    // count (4), tight seq domain (1..=4): every pending/drain loop trip
    // count stays bounded by the concrete pushes, and the payload type is
    // u64 (no per-element drop glue — the round-5 final wall was symbolic
    // Vec drop unwinding). Conservation is the verified property: every
    // observation is exactly one of applied / buffered / stale, drained
    // pendings move buffered->applied, and the tracker's internal
    // counters mirror the harness classification throughout.
    #[kani::proof]
    fn seq_tracker_conservation_arbitrary_arrivals() {
        let a: u64 = kani::any();
        let b: u64 = kani::any();
        let c: u64 = kani::any();
        let d: u64 = kani::any();
        kani::assume(a >= 1 && a <= 4);
        kani::assume(b >= 1 && b <= 4);
        kani::assume(c >= 1 && c <= 4);
        kani::assume(d >= 1 && d <= 4);

        let mut tracker: SeqTracker<u64> = SeqTracker::new();
        let mut applied: u64 = 0;
        let mut buffered: u64 = 0;
        let mut stale: u64 = 0;
        let mut last_emitted: u64 = 0;

        // fmt-free (round-5 lesson: panic-print formatting is modeled by
        // Kani — plain assert!, never assert_eq!)
        let seqs = [a, b, c, d];
        let mut i = 0;
        while i < 4 {
            let payload = seqs[i] * 100;
            let outcome = tracker.observe(seqs[i], payload);
            match outcome {
                SeqOutcome::Stale => {
                    stale += 1;
                }
                SeqOutcome::Ready(list) => {
                    if list.is_empty() {
                        buffered += 1;
                    } else {
                        let n = list.len();
                        let drained = (n - 1) as u64;
                        assert!(drained <= buffered);
                        buffered -= drained;
                        applied += n as u64;
                        // NO iteration loop over the (symbolic-length) Vec
                        // — the round-4/5 grind class. Monotonic in-order
                        // application is checked at the boundary: the
                        // final element of each release is the highest
                        // applied seq's payload, strictly greater than
                        // the previous release's.
                        let last = list[n - 1];
                        assert!(last > last_emitted);
                        last_emitted = last;
                    }
                }
            }
            // conservation after every observation: exactly one bucket
            assert!(applied + buffered + stale == (i as u64) + 1);
            // the tracker's internal counters mirror the classification
            assert!(tracker.pending_len() as u64 == buffered);
            assert!(tracker.stale_count() == stale);
            assert!(tracker.last_applied() <= 4);
            i += 1;
        }
        assert!(applied + buffered + stale == 4);
        // last applied seq agrees with the last emitted payload (seq*100)
        assert!(tracker.last_applied() * 100 == last_emitted);
    }

    // Round 9: the adaptive-arena sizing arithmetic. Pure integer math,
    // no collections — the tractable class. Verified properties:
    // - valid shapes always size (Some), and the size covers every
    //   component (header, per-page framing, payload) from below
    // - monotonicity: a longer session never needs fewer bytes
    // - the arena layout invariant: multiple of 8, both slots >= the
    //   stream need, ack word fits, rounding is tight (<= 7 B slack)
    // - overflow / zero dims return None instead of panicking (checked
    //   ops; Kani explores the unconstrained usize space for this)
    #[kani::proof]
    fn stream_bytes_sizes_valid_shapes_from_below() {
        let kv_slots: usize = kani::any();
        let kv_row: usize = kani::any();
        let vocab: usize = kani::any();
        let block_size: usize = kani::any();
        let seq_len: usize = kani::any();
        kani::assume(kv_slots >= 1 && kv_slots <= 4);
        kani::assume(kv_row >= 1 && kv_row <= 8);
        kani::assume(vocab <= 64);
        kani::assume(block_size >= 1 && block_size <= 8);
        kani::assume(seq_len <= 64);

        let total = session_stream_bytes(seq_len, kv_slots, kv_row, vocab, block_size);
        assert!(total.is_some());
        let total = total.unwrap();
        // header alone
        assert!(total >= 53 + 4 * vocab);
        // payload alone (k+v, f32)
        assert!(total >= 8 * seq_len * kv_slots * kv_row);
        // framing alone: ceil(seq/block) pages per layer, 21 B each
        let blocks = seq_len.div_ceil(block_size);
        assert!(total >= 21 * kv_slots * blocks);
    }

    #[kani::proof]
    fn stream_bytes_monotone_in_seq_len() {
        let kv_slots: usize = kani::any();
        let kv_row: usize = kani::any();
        let vocab: usize = kani::any();
        let block_size: usize = kani::any();
        let a: usize = kani::any();
        let b: usize = kani::any();
        kani::assume(kv_slots >= 1 && kv_slots <= 4);
        kani::assume(kv_row >= 1 && kv_row <= 8);
        kani::assume(vocab <= 64);
        kani::assume(block_size >= 1 && block_size <= 8);
        kani::assume(a <= b && b <= 64);
        let sa = session_stream_bytes(a, kv_slots, kv_row, vocab, block_size).unwrap();
        let sb = session_stream_bytes(b, kv_slots, kv_row, vocab, block_size).unwrap();
        assert!(sb >= sa);
    }

    /// Round 20: the state section's sizing arithmetic — valid shapes
    /// always size, the state words are accounted from below (4 B/word +
    /// the 4-B header word + the 21-B page frame), and adding state never
    /// shrinks the stream. Pure integer math, the tractable class.
    #[kani::proof]
    fn stream_bytes_state_section_accounted_from_below() {
        let kv_slots: usize = kani::any();
        let kv_row: usize = kani::any();
        let vocab: usize = kani::any();
        let block_size: usize = kani::any();
        let seq_len: usize = kani::any();
        let state_words: usize = kani::any();
        kani::assume(kv_slots >= 1 && kv_slots <= 4);
        kani::assume(kv_row >= 1 && kv_row <= 8);
        kani::assume(vocab <= 64);
        kani::assume(block_size >= 1 && block_size <= 8);
        kani::assume(seq_len <= 64);
        kani::assume(state_words >= 1 && state_words <= 256);

        let base = session_stream_bytes(seq_len, kv_slots, kv_row, vocab, block_size)
            .expect("valid shape sizes");
        let with_state = session_stream_bytes_with_state(
            seq_len,
            kv_slots,
            kv_row,
            vocab,
            block_size,
            state_words,
        )
        .expect("valid shape sizes with state");
        // monotone in the state section
        assert!(with_state >= base);
        // the state words are fully accounted: 4 B per word + the
        // header's trailing state word + the state page frame (21 B)
        assert!(with_state >= base + 4 * state_words + 4 + 21);
        // and the accounting is EXACT (no slack beyond the components)
        assert!(with_state == base + 4 * state_words + 4 + 21);
    }

    #[kani::proof]
    fn arena_bytes_honors_double_buffer_layout() {
        let slot_need: usize = kani::any();
        kani::assume(slot_need >= 1 && slot_need <= 1 << 20);
        let total = arena_bytes_for_slot(slot_need).unwrap();
        // arena_layout's contract: multiple of 8, room for ack, both
        // slots hold the need, rounding slack under one alignment step
        assert!(total % 8 == 0);
        assert!(total > ARENA_ACK_BYTES);
        let slot_bytes = (total - ARENA_ACK_BYTES) / 2;
        assert!(slot_bytes >= slot_need);
        assert!(total <= 2 * slot_need + ARENA_ACK_BYTES + 7);
    }

    #[kani::proof]
    fn sizing_arithmetic_never_panics_on_any_input() {
        // Fully symbolic usizes (incl. usize::MAX-class values): the
        // checked ops must route every overflow to None, and zero dims
        // to None, with no panic anywhere.
        let seq_len: usize = kani::any();
        let kv_slots: usize = kani::any();
        let kv_row: usize = kani::any();
        let vocab: usize = kani::any();
        let block_size: usize = kani::any();
        let slot_need: usize = kani::any();
        let _ = session_stream_bytes(seq_len, kv_slots, kv_row, vocab, block_size);
        let _ = arena_bytes_for_slot(slot_need);
    }

    // round 13: the partial-parse twin. A Kani harness over a
    // hand-framed minimal stream was attempted and ABANDONED: the
    // codec's Vec/alloc machinery dominates solver time (25+ min
    // without a verdict locally, the same class as
    // page_roundtrip_arbitrary) — the equivalence and corrupt-frame
    // properties are pinned instead by the exhaustive unit tests in
    // mod tests (all 256 tag values + the strict-twin comparison).

    // round 16 (sender reconnect): the pure epoch logic. Trichotomy is
    // total and mutually exclusive for ANY u64 pair, and the ack-word
    // packing roundtrips with the strict lexicographic monotonicity a
    // reconnecting sender's fresh-ack wait depends on.
    #[kani::proof]
    fn epoch_decision_total_and_exclusive() {
        let cur: u64 = kani::any();
        let notif: u64 = kani::any();
        let d = epoch_decision(cur, notif);
        let n = (d == EpochDecision::Reset) as u8
            + (d == EpochDecision::Drop) as u8
            + (d == EpochDecision::Process) as u8;
        assert!(n == 1);
        // the decision agrees with the raw ordering
        assert!((d == EpochDecision::Reset) == (notif > cur));
        assert!((d == EpochDecision::Drop) == (notif < cur));
        assert!((d == EpochDecision::Process) == (notif == cur));
    }

    #[kani::proof]
    fn ack_word_packing_roundtrip_and_monotone() {
        let gen: u32 = kani::any();
        let applied: u32 = kani::any();
        let word = pack_ack_word(gen as u64, applied as u64);
        assert!(unpack_ack_word(word) == (gen as u64, applied as u64));
        // a newer epoch's zero point dominates EVERY word of this epoch
        if gen < u32::MAX {
            assert!(word < pack_ack_word(gen as u64 + 1, 0));
        }
        // within the epoch, applied is strictly monotone
        if applied < u32::MAX {
            assert!(word < pack_ack_word(gen as u64, applied as u64 + 1));
        }
        // the legacy shape: gen 0 IS the plain applied seq
        assert!(pack_ack_word(0, applied as u64) == applied as u64);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A byte-collecting endpoint: captures the raw framed stream each
    /// send path produces so the owned-page and slice-based paths can be
    /// diffed byte-for-byte.
    struct StreamTap {
        frames: Vec<Vec<u8>>,
    }

    impl TransferEndpoint for StreamTap {
        fn send_pages(&mut self, pages: Vec<ShippedPage>) -> Result<(), TransferError> {
            for p in pages {
                let mut buf = vec![0x00u8];
                buf.extend_from_slice(&p.to_bytes());
                self.frames.push(buf);
            }
            Ok(())
        }
        fn send_header(&mut self, _header: &SessionHeader) -> Result<(), TransferError> {
            Ok(())
        }
        fn poll(&mut self) -> Result<Vec<Arrived>, TransferError> {
            Ok(Vec::new())
        }
    }

    #[test]
    fn send_page_slice_path_is_byte_identical_to_owned_pages() {
        let t = demo_transfer();
        let pages = session_to_pages(&t, 4);
        let mut owned = StreamTap { frames: Vec::new() };
        owned.send_pages(pages.clone()).unwrap();
        let mut sliced = StreamTap { frames: Vec::new() };
        for p in &pages {
            sliced.send_page(p.id, p.valid_tokens, &p.k, &p.v).unwrap();
        }
        assert_eq!(owned.frames.len(), sliced.frames.len());
        for (a, b) in owned.frames.iter().zip(sliced.frames.iter()) {
            assert_eq!(a, b, "slice-based frame must be byte-identical");
        }
        // and the free-function ship helpers produce the same stream
        let mut helper = StreamTap { frames: Vec::new() };
        send_transfer_pages(&mut helper, &t, 4).unwrap();
        assert_eq!(helper.frames, owned.frames);
    }

    #[test]
    fn send_paged_cache_pages_is_byte_identical_to_paged_to_pages() {
        let t = demo_transfer();
        let mut paged = crate::kv_cache::PagedKvCache::with_dims(
            t.cache.num_layers,
            t.cache.num_kv_heads,
            t.cache.head_dim,
            4,
            64,
            64,
        );
        for layer in 0..t.cache.num_layers {
            paged.append_kv(
                layer,
                &t.cache.k_data[layer],
                &t.cache.v_data[layer],
                t.cache.seq_len,
            );
        }
        paged.advance(t.cache.seq_len);
        let pages = paged_to_pages(&paged);
        let mut owned = StreamTap { frames: Vec::new() };
        owned.send_pages(pages).unwrap();
        let mut sliced = StreamTap { frames: Vec::new() };
        send_paged_cache_pages(&mut sliced, &paged).unwrap();
        assert_eq!(owned.frames, sliced.frames);
    }

    #[test]
    fn loopback_slice_path_roundtrips_a_session() {
        // e2e: the loopback endpoint's send_page override parses back to
        // the identical session on the receiver side.
        let t = demo_transfer_offset(3);
        let pair = LoopbackPair::new();
        let (mut tx, rx) = (pair.a, pair.b);
        tx.send_header(&header_from_session(&t, 4, 9)).unwrap();
        send_transfer_pages(&mut tx, &t, 4).unwrap();
        let mut rx = SessionReceiver::new(Box::new(rx));
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            if rx.step().unwrap() == ReceiverState::Hydrated {
                break;
            }
            assert!(std::time::Instant::now() < deadline, "hydration timed out");
        }
        let got = rx.into_session().unwrap();
        assert_eq!(got.position, t.position);
        assert_eq!(got.seed, t.seed);
        assert_eq!(got.last_logits, t.last_logits);
        for layer in 0..t.cache.num_layers {
            assert_eq!(got.cache.k_data[layer], t.cache.k_data[layer]);
            assert_eq!(got.cache.v_data[layer], t.cache.v_data[layer]);
        }
    }

    fn demo_transfer() -> SessionTransfer {
        demo_transfer_offset(0)
    }

    fn demo_transfer_offset(offset: u64) -> SessionTransfer {
        // 2 layers, 3 kv heads, head_dim 4, seq 10 (block 4 -> 3 blocks, last partial)
        let num_layers = 2;
        let num_kv_heads = 3;
        let head_dim = 4;
        let seq_len = 10;
        let stride = num_kv_heads * head_dim;
        let off = (offset * 10_000) as usize;
        let mut k_data = Vec::new();
        let mut v_data = Vec::new();
        for layer in 0..num_layers {
            k_data.push(
                (0..seq_len * stride)
                    .map(|i| (i + layer * 100 + off) as f32)
                    .collect(),
            );
            v_data.push(
                (0..seq_len * stride)
                    .map(|i| -((i + layer * 100 + off) as f32))
                    .collect(),
            );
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
            position: 10 + off,
            seed: 7 + offset,
            last_logits: vec![0.25, -0.5, 1.5],
            extra: None,
        }
    }

    #[test]
    fn header_codec_roundtrip() {
        let h = header_from_session(&demo_transfer(), 4, 0);
        let bytes = h.to_bytes();
        assert_eq!(SessionHeader::from_bytes(&bytes).unwrap(), h);
        assert_eq!(h.blocks_per_layer(), 3);
        assert_eq!(h.expected_pages(), 6);
    }

    #[test]
    fn header_codec_state_pages_roundtrip() {
        let mut t = demo_transfer();
        t.extra = Some(crate::session::ExtraSessionState {
            qwen4: Some(crate::qwen4::Qwen4StateTransfer {
                idx_raw: vec![vec![0.25, -1.5]],
                idx_pooled: vec![vec![9.0]],
                ple_hist: vec![1e-10],
                tokens: vec![7, 8],
            }),
            deltanet: None,
        });
        let h = header_from_session(&t, 4, 42);
        assert_eq!(h.state_pages, 1);
        assert_eq!(
            h.expected_pages(),
            6 + 1,
            "state pages count toward hydration"
        );
        let bytes = h.to_bytes();
        assert_eq!(SessionHeader::from_bytes(&bytes).unwrap(), h);
        // the dual-shape split must land the same frame boundary
        let (_hdr, rest) = split_one_message(&bytes);
        assert!(rest.is_empty());
        // a legacy receiver rejects the new shape loudly (length mismatch)
        let legacy_len = 52 + h.last_logits.len() * 4;
        assert_ne!(bytes.len(), legacy_len);
    }

    #[test]
    fn header_codec_legacy_shape_decodes_state_free() {
        // a pre-round-20 header (flag bit clear, no trailing word) still
        // decodes — with state_pages == 0
        let h = header_from_session(&demo_transfer(), 4, 3);
        assert_eq!(h.state_pages, 0);
        let bytes = h.to_bytes();
        assert_eq!(bytes.len(), 52 + h.last_logits.len() * 4);
        assert_eq!(SessionHeader::from_bytes(&bytes).unwrap(), h);
    }

    #[test]
    fn state_page_assembler_absorption() {
        // one qwen4-flavored transfer: KV pages + the state page, shipped
        // REVERSED with a duplicate — the assembler's full contract
        let mut t = demo_transfer();
        t.extra = Some(crate::session::ExtraSessionState {
            qwen4: Some(crate::qwen4::Qwen4StateTransfer {
                idx_raw: vec![vec![0.5; 8], vec![]],
                idx_pooled: vec![vec![-2.0; 4]],
                ple_hist: vec![1.0, 2.0, 3.0],
                tokens: vec![1, 2, 3, 250],
            }),
            deltanet: Some(crate::deltanet_state::DeltaNetStateTransfer {
                states: vec![vec![0.125; 16]],
                conv_states: vec![vec![-0.5; 6]],
                num_heads: 4,
                head_dim: 2,
            }),
        });
        let header = header_from_session(&t, 4, 9);
        let mut pages = session_to_pages(&t, 4);
        assert_eq!(pages.len(), header.expected_pages());
        assert_eq!(pages.last().unwrap().id.layer, STATE_PAGE_LAYER);
        pages.reverse();
        let dup = pages[0].clone();
        pages.push(dup);
        let mut asm = PageAssembler::new(header.clone());
        for p in pages {
            assert!(asm.insert(p).is_ok());
        }
        assert!(asm.hydrated());
        let hydrated = asm.into_session().unwrap();
        let extra = hydrated.extra.expect("state must ride the wire");
        assert_eq!(
            extra.qwen4.unwrap(),
            t.extra.as_ref().unwrap().qwen4.clone().unwrap()
        );
        let dn = extra.deltanet.unwrap();
        let want = t.extra.as_ref().unwrap().deltanet.as_ref().unwrap();
        assert_eq!(dn.states, want.states);
        assert_eq!(dn.conv_states, want.conv_states);
        // KV unchanged by the state page
        assert_eq!(hydrated.cache, t.cache);
    }

    #[test]
    fn state_page_foreign_rejected() {
        let mut t = demo_transfer();
        t.extra = Some(crate::session::ExtraSessionState {
            qwen4: Some(crate::qwen4::Qwen4StateTransfer {
                idx_raw: vec![],
                idx_pooled: vec![],
                ple_hist: vec![1.0],
                tokens: vec![],
            }),
            deltanet: None,
        });
        let header = header_from_session(&t, 4, 9);
        let mut asm = PageAssembler::new(header);
        // state page with an out-of-range block index
        let foreign = ShippedPage {
            id: PageId {
                layer: STATE_PAGE_LAYER,
                block: 1,
            },
            valid_tokens: 0,
            k: vec![0.0],
            v: vec![],
        };
        assert!(matches!(
            asm.insert(foreign),
            Err(TransferError::UnexpectedPage { .. })
        ));
        // state page against a state-free header
        let h2 = header_from_session(&demo_transfer(), 4, 9);
        let mut asm2 = PageAssembler::new(h2);
        let foreign2 = ShippedPage {
            id: PageId {
                layer: STATE_PAGE_LAYER,
                block: 0,
            },
            valid_tokens: 0,
            k: vec![0.0],
            v: vec![],
        };
        assert!(matches!(
            asm2.insert(foreign2),
            Err(TransferError::UnexpectedPage { .. })
        ));
    }

    #[test]
    fn state_blob_malformed_fails_loudly() {
        let mut t = demo_transfer();
        t.extra = Some(crate::session::ExtraSessionState {
            qwen4: Some(crate::qwen4::Qwen4StateTransfer {
                idx_raw: vec![],
                idx_pooled: vec![],
                ple_hist: vec![],
                tokens: vec![],
            }),
            deltanet: None,
        });
        let mut header = header_from_session(&t, 4, 9);
        let mut pages = session_to_pages(&t, 4);
        // corrupt the state page payload (truncate the wire words)
        let last = pages.last_mut().unwrap();
        last.k.truncate(1);
        let mut asm = PageAssembler::new(header.clone());
        for p in pages {
            assert!(asm.insert(p).is_ok());
        }
        assert!(asm.hydrated());
        assert!(matches!(asm.into_session(), Err(TransferError::BadPage)));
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
        let header = header_from_session(&transfer, 4, 0);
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
        let header = header_from_session(&transfer, 4, 0);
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
        let header = header_from_session(&transfer, 4, 0);
        let mut asm = PageAssembler::new(header);
        let short = ShippedPage {
            id: PageId { layer: 0, block: 0 },
            valid_tokens: 4,
            k: vec![0.0; 3],
            v: vec![0.0; 48],
        };
        assert!(matches!(asm.insert(short), Err(TransferError::BadPage)));
    }

    #[test]
    fn parse_framed_partial_hand_framed_stream_parses() {
        // the codec's exact LE layout, hand-framed (see
        // SessionHeader::to_bytes / ShippedPage::to_bytes)
        let stream = small_framed_stream_for_test();
        let (events, err) = parse_framed_partial(&stream);
        assert!(err.is_none(), "hand-framed stream must parse: {err:?}");
        assert_eq!(events.len(), 2);
        assert!(matches!(&events[0], Arrived::Header(h) if h.session_id == 9));
        assert!(matches!(&events[1], Arrived::Page(p) if p.valid_tokens == 1));
    }

    #[test]
    fn parse_framed_partial_corrupt_tag_stops_at_header() {
        // THE round-13 property: a corrupt frame must not abort the
        // events parsed before it — the flush's header (which is what
        // makes the corruption attributable to a session) survives.
        // Exhaustive over every tag byte value (Kani is intractable
        // here: the Vec machinery in the codec dominates solver time).
        let mut stream = small_framed_stream_for_test();
        let page_tag_idx = 1 + 52 + 4; // [0xFF][header 52+4*n_logits][tag]
        assert_eq!(stream[page_tag_idx], 0x00);
        for tag in 0..=255u8 {
            stream[page_tag_idx] = tag;
            let (events, err) = parse_framed_partial(&stream);
            if tag == 0x00 {
                assert!(err.is_none());
                assert_eq!(events.len(), 2);
            } else {
                assert!(err.is_some(), "tag {tag:#x} must be rejected");
                assert_eq!(
                    events.len(),
                    1,
                    "the header event must survive a corrupt page frame (tag {tag:#x})"
                );
            }
        }
    }

    fn small_framed_stream_for_test() -> Vec<u8> {
        let mut stream = vec![0xFFu8];
        stream.extend_from_slice(&1u64.to_le_bytes());
        stream.extend_from_slice(&7u64.to_le_bytes());
        stream.extend_from_slice(&1u64.to_le_bytes());
        for v in [1u32, 1, 1, 1] {
            stream.extend_from_slice(&v.to_le_bytes());
        }
        stream.extend_from_slice(&9u64.to_le_bytes());
        stream.extend_from_slice(&1u32.to_le_bytes());
        stream.extend_from_slice(&0.5f32.to_le_bytes());
        stream.push(0x00);
        for v in [0u32, 0, 1, 1, 1] {
            stream.extend_from_slice(&v.to_le_bytes());
        }
        stream.extend_from_slice(&1.0f32.to_le_bytes());
        stream.extend_from_slice(&(-1.0f32).to_le_bytes());
        stream
    }

    #[test]
    fn parse_framed_partial_keeps_prefix_events_on_corrupt_frame() {
        // one session's flush with a corrupt frame after its header and
        // first page: the prefix events must survive (the header first —
        // that is what makes the corruption attributable to a session).
        let transfer = demo_transfer();
        let header = header_from_session(&transfer, 4, 7);
        let pages = session_to_pages(&transfer, 4);
        let mut stream = vec![0xFFu8];
        stream.extend(header.to_bytes());
        stream.push(0x00);
        stream.extend(pages[0].to_bytes());
        stream.push(0x42); // bogus tag: BadPage, everything before it stands
        let (events, err) = parse_framed_partial(&stream);
        assert!(matches!(err, Some(TransferError::BadPage)));
        assert_eq!(events.len(), 2);
        assert!(matches!(&events[0], Arrived::Header(h) if *h == header));
        assert!(matches!(&events[1], Arrived::Page(p) if *p == pages[0]));
        // the strict twin rejects the same stream outright
        assert!(matches!(parse_framed(&stream), Err(TransferError::BadPage)));
        // a clean stream parses identically through both twins
        let mut clean = vec![0xFFu8];
        clean.extend(header.to_bytes());
        for p in &pages {
            clean.push(0x00);
            clean.extend(p.to_bytes());
        }
        assert_eq!(
            parse_framed(&clean).unwrap(),
            parse_framed_partial(&clean).0
        );
    }

    #[test]
    fn parse_framed_partial_truncated_header_yields_no_events() {
        let (events, err) = parse_framed_partial(&[0xFFu8, 0, 0, 0]);
        assert!(matches!(err, Some(TransferError::BadHeader)));
        assert!(events.is_empty());
    }

    #[test]
    fn multi_assembler_current_session_tracks_last_header() {
        let mut multi = MultiSessionAssembler::<PageAssembler>::new();
        assert_eq!(multi.current_session(), None);
        let header = header_from_session(&demo_transfer(), 4, 3);
        let sid = header.session_id;
        multi.apply(Arrived::Header(header)).unwrap();
        assert_eq!(multi.current_session(), Some(sid));
    }

    fn demo_paged_cache() -> crate::kv_cache::PagedKvCache {
        use crate::kv_cache::PagedKvCache;
        // 2 layers, 3 kv heads, head_dim 4, block 4, seq 10 (3 blocks, last partial)
        let mut cache = PagedKvCache::with_dims(2, 3, 4, 4, 32, 64);
        let stride = 3 * 4;
        for layer in 0..2 {
            let k: Vec<f32> = (0..10 * stride).map(|i| (i + layer * 100) as f32).collect();
            let v: Vec<f32> = (0..10 * stride)
                .map(|i| -((i + layer * 100) as f32))
                .collect();
            cache.append_kv(layer, &k, &v, 10);
        }
        cache.advance(10);
        cache
    }

    #[test]
    fn paged_roundtrip_out_of_order_with_duplicates() {
        let cache = demo_paged_cache();
        let header = header_from_paged(&cache, 10, 7, vec![0.25, -0.5, 1.5], 0);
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
        let header = header_from_paged(&cache, 10, 7, vec![], 0);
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

    #[test]
    fn epoch_decision_partitions_all_orderings() {
        assert_eq!(epoch_decision(0, 0), EpochDecision::Process);
        assert_eq!(epoch_decision(5, 5), EpochDecision::Process);
        assert_eq!(epoch_decision(3, 5), EpochDecision::Reset);
        assert_eq!(epoch_decision(5, 3), EpochDecision::Drop);
        assert_eq!(epoch_decision(0, 1), EpochDecision::Reset);
        assert_eq!(epoch_decision(1, 0), EpochDecision::Drop);
    }

    #[test]
    fn ack_word_packing_legacy_compatibility() {
        // gen 0 IS the rounds-1..15 plain applied seq
        assert_eq!(pack_ack_word(0, 7), 7);
        assert_eq!(unpack_ack_word(pack_ack_word(1, 2)), (1, 2));
        // strict lexicographic monotonicity: a newer epoch's zero
        // point dominates every word of the old epoch
        assert!(pack_ack_word(1, u32::MAX as u64) < pack_ack_word(2, 0));
        assert!(pack_ack_word(7, 3) < pack_ack_word(7, 4));
    }

    #[test]
    fn seq_tracker_in_order() {
        let mut t: SeqTracker<u32> = SeqTracker::new();
        for seq in 1..=4u64 {
            match t.observe(seq, seq as u32) {
                SeqOutcome::Ready(list) => {
                    assert_eq!(list, vec![seq as u32]);
                }
                _ => panic!("in-order observation must apply immediately"),
            }
            assert_eq!(t.last_applied(), seq);
            assert_eq!(t.pending_len(), 0);
            assert_eq!(t.stale_count(), 0);
        }
    }

    #[test]
    fn seq_tracker_out_of_order_buffers_then_drains() {
        let mut t: SeqTracker<u32> = SeqTracker::new();
        // 3, 4 arrive before 1, 2: buffered, then one in-order arrival
        // drains the whole contiguous tail
        assert!(matches!(t.observe(3, 30), SeqOutcome::Ready(ref l) if l.is_empty()));
        assert!(matches!(t.observe(4, 40), SeqOutcome::Ready(ref l) if l.is_empty()));
        assert_eq!(t.pending_len(), 2);
        match t.observe(1, 10) {
            SeqOutcome::Ready(list) => assert_eq!(list, vec![10]),
            _ => panic!("seq 1 must apply"),
        }
        match t.observe(2, 20) {
            // 2 applies and drains 3 and 4
            SeqOutcome::Ready(list) => assert_eq!(list, vec![20, 30, 40]),
            _ => panic!("seq 2 must apply and drain"),
        }
        assert_eq!(t.last_applied(), 4);
        assert_eq!(t.pending_len(), 0);
        assert_eq!(t.stale_count(), 0);
    }

    #[test]
    fn seq_tracker_gap_never_applies() {
        let mut t: SeqTracker<u32> = SeqTracker::new();
        assert!(matches!(t.observe(2, 20), SeqOutcome::Ready(ref l) if l.is_empty()));
        assert!(matches!(t.observe(3, 30), SeqOutcome::Ready(ref l) if l.is_empty()));
        assert_eq!(t.last_applied(), 0);
        assert_eq!(t.pending_len(), 2);
    }

    #[test]
    fn seq_tracker_stale_and_duplicates() {
        let mut t: SeqTracker<u32> = SeqTracker::new();
        assert!(matches!(t.observe(1, 10), SeqOutcome::Ready(_)));
        // replayed/older-than-applied arrivals are stale
        assert!(matches!(t.observe(1, 10), SeqOutcome::Stale));
        assert!(matches!(t.observe(0, 0), SeqOutcome::Stale));
        // duplicate of a buffered seq is stale, not double-buffered
        assert!(matches!(t.observe(3, 30), SeqOutcome::Ready(ref l) if l.is_empty()));
        assert!(matches!(t.observe(3, 99), SeqOutcome::Stale));
        assert_eq!(t.pending_len(), 1);
        assert_eq!(t.stale_count(), 3);
        // the original buffered 3 still drains intact
        match t.observe(2, 20) {
            SeqOutcome::Ready(list) => assert_eq!(list, vec![20, 30]),
            _ => panic!("seq 2 must apply and drain the original 3"),
        }
        assert_eq!(t.last_applied(), 3);
    }

    #[test]
    fn seq_tracker_conservation_random() {
        // property-style: arbitrary observation streams keep every
        // observation in exactly one bucket
        let mut state = 42u64;
        let mut rng = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            state >> 33
        };
        for _ in 0..20 {
            let mut t: SeqTracker<u64> = SeqTracker::new();
            let n = 1 + (rng() % 12) as usize;
            let (mut applied, mut buffered, mut stale) = (0u64, 0u64, 0u64);
            for i in 0..n {
                let seq = 1 + rng() % 6;
                match t.observe(seq, seq) {
                    SeqOutcome::Stale => stale += 1,
                    SeqOutcome::Ready(list) => {
                        if list.is_empty() {
                            buffered += 1;
                        } else {
                            let drained = list.len() as u64 - 1;
                            buffered -= drained;
                            applied += 1 + drained;
                        }
                    }
                }
                assert_eq!(applied + buffered + stale, i as u64 + 1);
                assert_eq!(t.pending_len() as u64, buffered);
                assert_eq!(t.stale_count(), stale);
            }
        }
    }

    #[test]
    fn multi_session_routes_back_to_back_flushes() {
        let a = demo_transfer_offset(0);
        let b = demo_transfer_offset(1);
        let mut pair = LoopbackPair::new();

        // flush order b then a: each flush is one header + its pages
        pair.a.send_header(&header_from_session(&b, 4, 1)).unwrap();
        pair.a.send_pages(session_to_pages(&b, 4)).unwrap();
        pair.a.send_header(&header_from_session(&a, 4, 2)).unwrap();
        pair.a.send_pages(session_to_pages(&a, 4)).unwrap();

        let mut multi = MultiSessionAssembler::new();
        let mut hydrated = Vec::new();
        for ev in pair.b.poll().unwrap() {
            if let Some(sid) = multi.apply(ev).unwrap() {
                hydrated.push(sid);
            }
        }
        assert_eq!(hydrated, vec![1, 2]);

        let got_b = multi.take_session(1).unwrap().into_session().unwrap();
        let got_a = multi.take_session(2).unwrap().into_session().unwrap();
        assert_eq!(got_b.seed, b.seed);
        assert_eq!(got_b.cache.k_data, b.cache.k_data);
        assert_eq!(got_a.seed, a.seed);
        assert_eq!(got_a.cache.k_data, a.cache.k_data);
        assert!(multi.take_session(1).is_none());
    }

    #[test]
    fn multi_session_duplicate_header_and_orphan_page_rejected() {
        let transfer = demo_transfer();
        let header = header_from_session(&transfer, 4, 5);
        let mut multi = MultiSessionAssembler::new();
        multi.apply(Arrived::Header(header.clone())).unwrap();
        assert!(matches!(
            multi.apply(Arrived::Header(header)),
            Err(TransferError::DuplicateSession { id: 5 })
        ));

        let mut fresh = MultiSessionAssembler::new();
        let page = session_to_pages(&transfer, 4).remove(0);
        assert!(matches!(
            fresh.apply(Arrived::Page(page)),
            Err(TransferError::UnexpectedPage { .. })
        ));
    }

    #[test]
    fn multi_session_retain_active_drops_abandoned_sessions() {
        let transfer = demo_transfer();
        let header = header_from_session(&transfer, 4, 9);
        let mut multi = MultiSessionAssembler::new();
        multi.apply(Arrived::Header(header)).unwrap();
        assert_eq!(multi.session_count(), 1);
        multi.retain_active(|sid| sid != 9);
        assert_eq!(multi.session_count(), 0);
        // a page after its session was dropped is a protocol violation
        let page = session_to_pages(&transfer, 4).remove(0);
        assert!(matches!(
            multi.apply(Arrived::Page(page)),
            Err(TransferError::UnexpectedPage { .. })
        ));
    }

    #[test]
    fn multi_paged_routes_back_to_back_flushes() {
        let cache_a = demo_paged_cache();
        let mut cache_b = demo_paged_cache();
        // make b's rows distinguishable: re-fill via append into a fresh cache
        let cache_b = {
            let seq = cache_b.seq_len;
            let k: Vec<Vec<f32>> = (0..cache_b.num_layers())
                .map(|l| {
                    cache_b
                        .k_contiguous(l, seq)
                        .iter()
                        .map(|x| x + 1000.0)
                        .collect()
                })
                .collect();
            let v: Vec<Vec<f32>> = (0..cache_b.num_layers())
                .map(|l| {
                    cache_b
                        .v_contiguous(l, seq)
                        .iter()
                        .map(|x| x - 1000.0)
                        .collect()
                })
                .collect();
            let mut c = PagedKvCache::with_dims(
                cache_b.num_layers(),
                cache_b.num_kv_heads(),
                cache_b.head_dim(),
                cache_b.block_size(),
                32,
                64,
            );
            for l in 0..cache_b.num_layers() {
                c.append_kv(l, &k[l], &v[l], seq);
            }
            c.advance(seq);
            c
        };

        let mut pair = LoopbackPair::new();
        pair.a
            .send_header(&header_from_paged(&cache_b, 10, 8, vec![0.5], 1))
            .unwrap();
        pair.a.send_pages(paged_to_pages(&cache_b)).unwrap();
        pair.a
            .send_header(&header_from_paged(&cache_a, 10, 7, vec![0.25], 2))
            .unwrap();
        pair.a.send_pages(paged_to_pages(&cache_a)).unwrap();

        let mut multi: MultiSessionAssembler<PagedPageAssembler> = MultiSessionAssembler::new();
        let mut hydrated = Vec::new();
        for ev in pair.b.poll().unwrap() {
            let res = multi.apply_with(ev, |h| PagedPageAssembler::new(h, 32, 64));
            if let Some(sid) = res.unwrap() {
                hydrated.push(sid);
            }
        }
        assert_eq!(hydrated, vec![1, 2]);

        let got_b = multi.take_session(1).unwrap().into_paged().unwrap();
        let got_a = multi.take_session(2).unwrap().into_paged().unwrap();
        assert_eq!(got_b.seed, 8);
        assert_eq!(got_a.seed, 7);
        assert_eq!(
            got_b.cache.k_contiguous(0, got_b.cache.seq_len),
            cache_b.k_contiguous(0, cache_b.seq_len)
        );
        assert_eq!(
            got_a.cache.k_contiguous(0, got_a.cache.seq_len),
            cache_a.k_contiguous(0, cache_a.seq_len)
        );
        assert_eq!(got_b.cache.allocator().in_use(), 6);
        assert_eq!(got_a.cache.allocator().in_use(), 6);
    }

    #[test]
    fn multi_session_random_interleave_is_conservative() {
        // randomized twin (the Kani fallback per the round-7 rule): random
        // session counts x random flush orders x random in-flush page
        // permutations — every session must hydrate with exactly its own
        // bytes, and the arrival accounting must conserve.
        let mut state = 1234u64;
        let mut rng = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            state >> 33
        };
        for _ in 0..25 {
            let n = 1 + (rng() % 4) as usize;
            let reference: Vec<_> = (0..n as u64).map(demo_transfer_offset).collect();
            let mut order: Vec<usize> = (0..n).collect();
            let mut i = 1;
            while i < n {
                let j = (rng() as usize) % (i + 1);
                order.swap(i, j);
                i += 1;
            }
            let mut multi = MultiSessionAssembler::new();
            let mut hydrated = Vec::new();
            for (flush, &s) in order.iter().enumerate() {
                let t = &reference[s];
                let h = header_from_session(t, 4, s as u64);
                multi.apply(Arrived::Header(h)).unwrap();
                let mut pages = session_to_pages(t, 4);
                let mut i = 1;
                while i < pages.len() {
                    let j = (rng() as usize) % (i + 1);
                    pages.swap(i, j);
                    i += 1;
                }
                for p in pages {
                    if let Some(sid) = multi.apply(Arrived::Page(p)).unwrap() {
                        hydrated.push(sid);
                        let _ = flush;
                    }
                }
            }
            assert_eq!(hydrated.len(), n, "all {n} sessions must hydrate");
            let mut seen: Vec<u64> = hydrated.clone();
            seen.sort_unstable();
            assert_eq!(seen, (0..n as u64).collect::<Vec<_>>());
            for s in 0..n as u64 {
                let got = multi.take_session(s).unwrap().into_session().unwrap();
                assert_eq!(got.seed, reference[s as usize].seed);
                assert_eq!(got.cache.k_data, reference[s as usize].cache.k_data);
                assert_eq!(got.cache.v_data, reference[s as usize].cache.v_data);
            }
        }
    }

    // -- adaptive arena sizing (round 9) ------------------------------------

    #[test]
    fn stream_bytes_matches_round8_measured_qwen3_stream() {
        // The round-8 catch, pinned: a 257-token qwen3-0.6B prefill
        // (28 layers, 8 kv heads, 128 head dim, vocab 151936, block 4)
        // measured 59,595,649 stream bytes and blew the 64 MiB default
        // arena's 32 MiB slot. The formula must reproduce it EXACTLY.
        let b = session_stream_bytes(257, 28, 8 * 128, 151_936, 4).unwrap();
        assert_eq!(b, 59_595_649);
        // ...and the default 64 MiB arena's slot ((64 MiB - ack)/2) is too small
        let slot = ((64 << 20) - ARENA_ACK_BYTES) / 2;
        assert!(b > slot);
    }

    #[test]
    fn stream_bytes_header_only_for_empty_session() {
        // zero tokens: header rides alone (still a legal stream shape)
        let b = session_stream_bytes(0, 4, 64, 32000, 16).unwrap();
        assert_eq!(b, 53 + 4 * 32000);
    }

    #[test]
    fn stream_bytes_rejects_invalid_shapes() {
        assert!(session_stream_bytes(16, 0, 64, 100, 4).is_none());
        assert!(session_stream_bytes(16, 4, 0, 100, 4).is_none());
        assert!(session_stream_bytes(16, 4, 64, 100, 0).is_none());
    }

    #[test]
    fn stream_bytes_overflow_returns_none() {
        assert!(session_stream_bytes(usize::MAX, usize::MAX, usize::MAX, usize::MAX, 1).is_none());
        // vocab alone overflowing the header
        assert!(session_stream_bytes(1, 1, 1, usize::MAX, 1).is_none());
    }

    #[test]
    fn stream_bytes_partial_block_rounds_pages_up() {
        // 5 tokens at block 4 -> 2 blocks per layer; both cover the payload
        let b = session_stream_bytes(5, 1, 1, 0, 4).unwrap();
        // header 53 + payload 5*1*1*8 + framing 1 layer * 2 blocks * 21
        assert_eq!(b, 53 + 40 + 42);
        // the same session at block 5 needs one block fewer
        let b2 = session_stream_bytes(5, 1, 1, 0, 5).unwrap();
        assert_eq!(b2, 53 + 40 + 21);
        assert!(b > b2);
    }

    #[test]
    fn arena_bytes_rounds_and_preserves_slots() {
        let t = arena_bytes_for_slot(1000).unwrap();
        assert_eq!(t % 8, 0);
        assert_eq!((t - ARENA_ACK_BYTES) / 2, 1000); // 2008 -> already 8-multiple
        let t = arena_bytes_for_slot(1001).unwrap();
        assert_eq!(t, 2016); // 2*1001+8=2010 -> rounded up to 2016
        assert!((t - ARENA_ACK_BYTES) / 2 >= 1001);
        assert!(arena_bytes_for_slot(0).is_none());
        assert!(arena_bytes_for_slot(usize::MAX).is_none());
    }
}
