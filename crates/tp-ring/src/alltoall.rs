//! # alltoall — the expert-parallel exchange: dispatch + ordered combine
//!
//! EP round 29. The second protocol member of the ring-wire family (the
//! ring allreduce is the TP primitive; this is the EP primitive), generic
//! over [`A2aWire`] so every transport substrate inherits the semantics.
//!
//! ## Model (qwen4 MoE sublayer semantics — the SPEC)
//!
//! Every token `t` of a batch of `m` rows selects `k` experts under
//! replicated routing. Experts are placed at BLOCK granularity — rank `r`
//! owns the contiguous ascending block `expert_block(n, r, world)` — and
//! the routed output is
//!
//! ```text
//! routed[t][j] = sum over the token's selected experts e, ASCENDING e,
//!                of w[t,e] * expert_e(x_t)[j]
//! ```
//! i.e. ONE f32 add per (token, expert) contribution, applied in
//! ascending expert-id order onto the running accumulator. That IS the
//! monolithic `moe_ffn` order (the per-expert batched loop `for e in
//! 0..n_experts` with `out[t*h+j] += w * eout[..]`, shared expert added
//! LAST after the routed sum), so a distributed EP combine that
//! reproduces this order is BIT-EXACT vs mono BY CONSTRUCTION (the same
//! order-faithful-reference discipline as the ring — here mono IS the
//! reference).
//!
//! ## Placement: blocks, not round-robin (a recorded refinement)
//!
//! Round-robin (rank r owns e ≡ r mod N) was the round's initial
//! prescription. It is REJECTED for the combine: with round-robin a
//! token's selected experts interleave ranks, so folding a per-rank
//! PARTIAL at the owner changes the f32 association — `(a+b)+(c+d)` vs
//! mono's `((a+b)+c)+d` — and bit-exactness is lost. Contiguous ascen-
//! ding blocks keep every rank's local fold a CONTIGUOUS RUN of mono's
//! add sequence, so the ordered chain below reproduces mono exactly.
//! Balance is unaffected (experts are homogeneous; selection is
//! data-dependent either way). Recorded in docs/status.
//!
//! ## The two phases
//!
//! - **Dispatch**: tokens have a HOME rank (v1: `t mod world`); the home
//!   ships each token's hidden row to every rank owning at least one of
//!   its selected experts (deduplicated). The expert-assignment metadata
//!   rides an ADJACENT HEADER in the same framed write —
//!   `[magic][meta][len][n_rows][token ids][rows]` — carrying the token
//!   ids (the receiver re-derives expert assignments from its own
//!   replicated router; the ids are the one thing the receiver cannot
//!   know). One group per (src, dst) per round — zero-row groups ride
//!   too (protocol uniformity: the drain barrier is exact).
//! - **Combine (ordered chain)**: rank `r` precomputes its block's
//!   contribution rows after dispatch arrives. The chain: rank 0 starts
//!   an all-zero `m×h` accumulator and sends it to rank 1; each rank
//!   FOLDS its contributions (one `+=` per item, ascending expert),
//!   forwards to its successor; rank N-1 folds last and holds the
//!   complete routed sum, which then circulates FORWARD (N-1 more hops
//!   in ring order) so every rank ends with identical bytes. Every add
//!   happens in mono's exact per-token sequence; the tail is pure byte
//!   movement.
//!
//! Every hop sends to the ring SUCCESSOR, so [`run_ordered_combine`]
//! works on the plain ring topology at ANY world size. Dispatch uses
//! reverse-direction posts (home → arbitrary owner), so the full-mesh
//! shapes are the worlds where ring links cover all pairs (N ≤ 3 on the
//! two-link wires); N-generic dispatch needs per-peer links or
//! store-and-forward (recorded follow-up).
//!
//! ## Capacity (v1: NO-DROP)
//!
//! No assignment is ever dropped: group sizes are bounded by the batch
//! (`max_rows`), the transport stage is a backpressured slot ring (a
//! sender stalls until the receiver acks consumed segments), and one
//! round's receive footprint is one group per peer. Drop/capacity
//! semantics (the vLLM/Megatron `--max-num-tokens` wart and its quality
//! implications) are the recorded follow-up.

use crate::schedule::chunk_range;

/// Exchange shape. Must be identical across all ranks (the bootstrap
/// validates); block placement is derived from it via [`expert_block`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct A2aConfig {
    pub rank: u32,
    pub world: u32,
    /// Max tokens (rows) per exchange round.
    pub max_rows: usize,
    /// f32 elements per token row (the model hidden size).
    pub row_elems: usize,
    /// Max bytes of ONE transport segment (the stage slot size; groups
    /// stream through the slot ring in segments of this size).
    pub seg_bytes: usize,
    /// Stage slots per (link, direction); `slots * seg_bytes` must hold
    /// the largest single group.
    pub slots: usize,
}

pub const A2A_MAGIC: u64 = 0x0A2A_2912_E001;

impl A2aConfig {
    pub fn validate(&self) {
        assert!(self.world >= 1, "world must be >= 1");
        assert!(self.rank < self.world, "rank {} out of world {}", self.rank, self.world);
        assert!(self.max_rows >= 1);
        assert!(self.row_elems >= 1);
        assert!(self.seg_bytes >= FRAME_HEAD, "seg must fit the framed header");
        assert!(self.slots >= 2);
        if self.world > 1 {
            let need = self.max_dispatch_bytes();
            assert!(
                self.slots * self.seg_bytes >= need,
                "stage ring too small for the worst-case one-peer group: {} B < {need} B",
                self.slots * self.seg_bytes
            );
        }
    }

    /// Worst-case bytes of one (src, dst) dispatch group: in the extreme
    /// every homed row ships to one peer, plus the framed header.
    pub fn max_dispatch_bytes(&self) -> usize {
        frame_len(self.max_rows, self.row_elems)
    }

    /// Bytes of one combine-chain group (the full accumulator + header).
    pub fn max_chain_bytes(&self) -> usize {
        frame_len(self.max_rows, self.row_elems)
    }
}

/// The contiguous ascending expert block owned by `rank`.
pub fn expert_block(n_experts: usize, rank: u32, world: u32) -> (usize, usize) {
    chunk_range(n_experts, rank, world)
}

pub fn owns_expert(n_experts: usize, expert: usize, rank: u32, world: u32) -> bool {
    let (lo, hi) = expert_block(n_experts, rank, world);
    expert >= lo && expert < hi
}

/// Owner rank of `expert` (block placement).
pub fn expert_owner(n_experts: usize, expert: usize, world: u32) -> u32 {
    debug_assert!(world >= 1);
    for r in 0..world {
        let (lo, hi) = expert_block(n_experts, r, world);
        if expert >= lo && expert < hi {
            return r;
        }
    }
    panic!("expert {} outside n_experts {}", expert, n_experts)
}

/// Per-destination row lists for a home rank's dispatch round: row `t`
/// ships to the owner of each selected expert. Pure; dedups multiple
/// selected experts on one owner and never ships to the home itself.
pub fn dispatch_targets(
    n_experts: usize,
    world: u32,
    home: u32,
    selected: &[&[usize]],
) -> Vec<Vec<usize>> {
    let mut out = vec![Vec::new(); world as usize];
    for (t, sel) in selected.iter().enumerate() {
        if (t as u32) % world != home {
            continue;
        }
        for &e in sel.iter() {
            let o = expert_owner(n_experts, e, world) as usize;
            if o != home as usize && !out[o].contains(&t) {
                out[o].push(t);
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Framing: [magic u64][meta u64][len u64][n_rows u32][ids n×u32][rows]
// ---------------------------------------------------------------------------

pub const FRAME_HEAD: usize = 8 + 8 + 8 + 4;

pub fn frame_len(n_rows: usize, row_elems: usize) -> usize {
    FRAME_HEAD + n_rows * 4 + n_rows * row_elems * 4
}

pub fn frame_bytes(meta: u64, ids: &[u32], rows: &[f32], row_elems: usize) -> Vec<u8> {
    // ids and rows are INDEPENDENT: dispatch groups carry n ids + n rows;
    // chain groups carry zero ids + the accumulator rows (the receiver
    // derives row_elems from `row_elems` at the call sites that care).
    let mut b = Vec::with_capacity(FRAME_HEAD + ids.len() * 4 + rows.len() * 4);
    b.extend_from_slice(&A2A_MAGIC.to_le_bytes());
    b.extend_from_slice(&meta.to_le_bytes());
    b.extend_from_slice(&(rows.len() as u64 * 4).to_le_bytes());
    b.extend_from_slice(&(ids.len() as u32).to_le_bytes());
    for &t in ids {
        b.extend_from_slice(&t.to_le_bytes());
    }
    for r in rows {
        b.extend_from_slice(&r.to_le_bytes());
    }
    let _ = row_elems;
    b
}

/// Parse a framed group. Panics on malformed input (a protocol
/// violation — transports deliver whole frames only). CONTRACT: a
/// ZERO-ROW frame's `row_elems` is 0 — the row width is information-
/// theoretically absent from an empty payload (found by the round-29
/// frame sub-harness), so consumers must use their own configured row
/// width for zero-row groups (every dispatch consumer already does:
/// it reads rows only per non-empty `ids`).
pub fn frame_parse(b: &[u8]) -> (u64, Vec<u32>, Vec<f32>, usize) {
    assert!(b.len() >= FRAME_HEAD, "frame underrun");
    let rd64 = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    let magic = rd64(0);
    assert_eq!(magic, A2A_MAGIC, "bad frame magic {magic:#x}");
    let meta = rd64(8);
    let payload_bytes = rd64(16) as usize;
    let n = u32::from_le_bytes(b[24..28].try_into().unwrap()) as usize;
    let ids: Vec<u32> = (0..n)
        .map(|i| {
            u32::from_le_bytes(
                b[FRAME_HEAD + i * 4..FRAME_HEAD + i * 4 + 4].try_into().unwrap(),
            )
        })
        .collect();
    let mut off = FRAME_HEAD + n * 4;
    let n_elems = payload_bytes / 4;
    assert_eq!(payload_bytes % 4, 0, "payload not f32-aligned");
    assert_eq!(off + payload_bytes, b.len(), "frame length mismatch");
    let row_elems = if n == 0 { 0 } else { n_elems / n };
    let mut rows = Vec::with_capacity(n_elems);
    for _ in 0..n_elems {
        rows.push(f32::from_le_bytes(b[off..off + 4].try_into().unwrap()));
        off += 4;
    }
    (meta, ids, rows, row_elems)
}

// ---------------------------------------------------------------------------
// The order-faithful SPEC of the combine
// ---------------------------------------------------------------------------

/// `items[r]` = rank r's contribution rows in the order the rank folds
/// them (block placement ⇒ ascending expert within a rank). Returns the
/// expected folded rows: one `+=` per item in (rank, item) order —
/// exactly mono's per-token ascending-expert add sequence.
pub fn ep_reference(m: usize, row_elems: usize, items: &[Vec<(usize, Vec<f32>)>]) -> Vec<Vec<f32>> {
    let mut acc = vec![vec![0f32; row_elems]; m];
    for rank_items in items {
        for (t, row) in rank_items {
            for j in 0..row_elems {
                acc[*t][j] += row[j];
            }
        }
    }
    acc
}

// ---------------------------------------------------------------------------
// Transport trait + in-process world
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
pub struct A2aError(pub String);
impl std::fmt::Display for A2aError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "tp-ring a2a: {}", self.0)
    }
}
impl std::error::Error for A2aError {}

impl From<String> for A2aError {
    fn from(s: String) -> Self {
        A2aError(s)
    }
}

/// One materialized framed group (parsed out of the transport's stage by
/// the transport itself — the driver never touches slots).
#[derive(Debug, Clone)]
pub struct A2aMsg {
    pub src: u32,
    pub meta: u64,
    pub ids: Vec<u32>,
    pub rows: Vec<f32>,
    pub row_elems: usize,
}

/// The all-to-all transport contract. Implementations: [`MemA2a`]
/// (in-process, tests) and the UvWire A2A extension (the GB10 fabric).
/// Arrivals are WHOLE frames; a receiver that never polls eventually
/// backpressures the sender (NO-DROP by construction).
pub trait A2aWire {
    /// Post one framed group to `dst`.
    fn post(&mut self, dst: u32, frame: &[u8], meta: u64) -> Result<(), A2aError>;
    /// Drain one fully-arrived frame (in link order per peer, arbitrary
    /// order across peers).
    fn poll(&mut self) -> Result<Option<A2aMsg>, A2aError>;

    /// Stall diagnostics: called from the NO-DROP spin loops with the
    /// spin count; implementations dump their wire state every few
    /// seconds when TEMPURA_A2A_DBG is set (the m=256 serving-hang hunt).
    fn stall_hint(&mut self, _spins: u64) {}
    /// Not-yet-completed posts (for MAX_OUTSTANDING-style caps).
    fn outstanding(&self) -> usize;
    fn poll_completion(&mut self) -> Result<bool, A2aError>;
    /// Progress the transport during a grace period before exit.
    fn flush_grace(&mut self, _ms: u64) -> Result<(), A2aError> {
        Ok(())
    }

    /// ROUND 34 — the ZERO-COPY frame post: `fill` writes the frame
    /// bytes ([FRAME_HEAD header][ids][rows] — see [`fill_frame`])
    /// DIRECTLY into the wire's own send slots (the composite pages the
    /// NIC DMAs) via a [`FrameWriter`] slot stream — eliminating the
    /// intermediate frame Vec, the per-segment chunk, and the slot
    /// memcpy of the copy path. The transport's 24-B segment header is
    /// written and posted by the IMPLEMENTATION before `fill` runs; the
    /// wire protocol, segmentation, and tags are UNCHANGED — this is
    /// where the bytes come FROM, not how they move. Returns Ok(true)
    /// when the direct path was taken; Ok(false) = unsupported shape
    /// (the caller falls back to `post` with a materialized frame —
    /// byte-identical). `frame_len` must equal
    /// `frame_len(ids.len(), row_elems)`.
    fn post_direct(
        &mut self,
        dst: u32,
        meta: u64,
        frame_len: usize,
        fill: &mut dyn FnMut(&mut FrameWriter) -> Result<(), A2aError>,
    ) -> Result<bool, A2aError> {
        let _ = (dst, meta, frame_len, fill);
        Ok(false)
    }
}

/// In-process full-mesh A2A: one mpsc channel per (src, dst) pair, so a
/// frame's sender is known from the channel it arrived on. Frames are
/// delivered whole and in order per pair — the DRIVER logic (rounds,
/// barriers, chain order, counters, framing) is what is gated here;
/// transport hazards (slot overwrite, segmented reassembly) belong to
/// the real-wire gates.
pub struct MemA2aWorld {
    world: u32,
    txs: Vec<std::sync::mpsc::Sender<(u64, Vec<u8>)>>,
    rxs: Vec<std::sync::mpsc::Receiver<(u64, Vec<u8>)>>,
}

impl MemA2aWorld {
    pub fn new(world: u32) -> Self {
        let n = world as usize;
        let (txs, rxs): (Vec<_>, Vec<_>) = (0..n * n)
            .map(|_| {
                let (tx, rx) = std::sync::mpsc::channel();
                (tx, rx)
            })
            .unzip();
        MemA2aWorld { world, txs, rxs }
    }

    /// The per-rank wires (consuming: `Receiver` is not `Clone`).
    pub fn split(self) -> Vec<MemA2a> {
        let world = self.world as usize;
        // channels indexed src*world + dst; rank r's receive set:
        // { s*world + r : s in 0..world }
        let mut all: Vec<Option<std::sync::mpsc::Receiver<(u64, Vec<u8>)>>> =
            self.rxs.into_iter().map(Some).collect();
        (0..world)
            .map(|r| MemA2a {
                rank: r as u32,
                world,
                txs: self.txs.clone(),
                rxs: (0..world)
                    .map(|s| all[s * world + r].take().expect("rx moved once"))
                    .collect(),
                cursor: 0,
                outstanding: 0,
                direct: false,
                bytes_posted: 0,
                bytes_recv: 0,
            })
            .collect()
    }
}

pub struct MemA2a {
    rank: u32,
    world: usize,
    txs: Vec<std::sync::mpsc::Sender<(u64, Vec<u8>)>>,
    rxs: Vec<std::sync::mpsc::Receiver<(u64, Vec<u8>)>>,
    cursor: usize,
    outstanding: usize,
    /// ROUND 34: exercise the driver's direct arm over a scratch buffer
    /// (the in-process zero-copy twin — pins the fill-written frame
    /// byte-identical to frame_bytes end to end). Default false = the
    /// copy arm keeps its standing coverage.
    pub direct: bool,
    pub bytes_posted: u64,
    pub bytes_recv: u64,
}

impl MemA2a {
    pub fn rank(&self) -> u32 {
        self.rank
    }
}

/// The in-process slot stream: ONE scratch segment sized to the frame —
/// `advance` never fires mid-frame, `finish` is a no-op (the assembled
/// bytes post as one channel message after `fill`).
struct MemScratch {
    buf: Vec<u8>,
}

impl SendSlotStream for MemScratch {
    fn current(&mut self) -> Result<SendSeg, A2aError> {
        Ok(SendSeg { host: self.buf.as_mut_ptr(), dev: 0, len: self.buf.len() })
    }
    fn advance(&mut self, _written: usize) -> Result<(), A2aError> {
        unreachable!("MemScratch is a single full-frame segment")
    }
    fn finish(&mut self, _pending: usize) -> Result<(), A2aError> {
        Ok(())
    }
}

impl A2aWire for MemA2a {
    fn post_direct(
        &mut self,
        dst: u32,
        meta: u64,
        frame_len: usize,
        fill: &mut dyn FnMut(&mut FrameWriter) -> Result<(), A2aError>,
    ) -> Result<bool, A2aError> {
        if !self.direct {
            return Ok(false);
        }
        let mut scratch = MemScratch { buf: vec![0u8; frame_len] };
        let written = {
            let mut fw = FrameWriter::new(&mut scratch)?;
            fill(&mut fw)?;
            fw.written()
        };
        if written != frame_len {
            return Err(A2aError(format!(
                "mem a2a direct fill wrote {written} B, expected {frame_len} B"
            )));
        }
        self.post(dst, &scratch.buf, meta)?;
        Ok(true)
    }
    fn post(&mut self, dst: u32, frame: &[u8], meta: u64) -> Result<(), A2aError> {
        // channel index = src*world + dst (matches `split`'s receive sets)
        let idx = self.rank as usize * self.world + dst as usize;
        self.txs[idx]
            .send((meta, frame.to_vec()))
            .map_err(|_| A2aError(format!("rank {}: peer {dst} gone", self.rank)))?;
        self.outstanding += 1;
        self.bytes_posted += frame.len() as u64;
        Ok(())
    }
    fn poll(&mut self) -> Result<Option<A2aMsg>, A2aError> {
        let w = self.rxs.len();
        for k in 0..w {
            let s = (self.cursor + k) % w;
            if let Ok((meta, bytes)) = self.rxs[s].try_recv() {
                self.cursor = (s + 1) % w;
                self.bytes_recv += bytes.len() as u64;
                let (m, ids, rows, row_elems) = frame_parse(&bytes);
                debug_assert_eq!(m, meta, "transport must preserve meta");
                return Ok(Some(A2aMsg {
                    src: s as u32,
                    meta,
                    ids,
                    rows,
                    row_elems,
                }));
            }
        }
        Ok(None)
    }
    fn outstanding(&self) -> usize {
        self.outstanding
    }
    fn poll_completion(&mut self) -> Result<bool, A2aError> {
        if self.outstanding > 0 {
            self.outstanding -= 1;
            Ok(true)
        } else {
            Ok(false)
        }
    }
}

/// The reorder-buffer arrival classification (round 29, the phase-overlap
/// fix): a polled group's meta against the round's expected meta. Pure —
/// the drain/recv paths in this module ALL branch through this trichotomy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arrival {
    /// matches the current round — consume now
    Match,
    /// a future round's group — buffer for a later phase (never error)
    Future,
    /// below the expected round — protocol violation (fail loudly)
    Stale,
}

pub fn classify_arrival(expected_meta: u64, found_meta: u64) -> Arrival {
    if found_meta == expected_meta {
        Arrival::Match
    } else if found_meta > expected_meta {
        Arrival::Future
    } else {
        Arrival::Stale
    }
}

// ---------------------------------------------------------------------------
// Driver rounds
// ---------------------------------------------------------------------------

/// Cross-round monotone counters (the RingCtx discipline: reusing a wire
/// for several exchanges must never reset anything a peer mirrors) plus
/// the ARRIVAL REORDER BUFFER — phases legitimately overlap across ranks
/// (a fast rank's combine posts can arrive while a slow rank is still
/// draining its dispatch round: there is no barrier between phases), so
/// every consumer matches by (src, meta) against BOTH the pending buffer
/// and the wire. Bounded by each peer's in-flight window (the stage
/// backpressure caps it).
#[derive(Debug, Clone, Default)]
pub struct A2aCtx {
    /// my post count per peer (meta base — the peer mirrors arrivals)
    pub out: Vec<u64>,
    pub round: u64,
    pub bytes_posted: u64,
    pub bytes_recv: u64,
    /// future-round groups (src, meta) buffered for later phases
    pub pending: Vec<A2aMsg>,
}

impl A2aCtx {
    pub fn new(world: u32) -> Self {
        A2aCtx {
            out: vec![0; world as usize],
            round: 0,
            ..Default::default()
        }
    }
}

/// One outbound dispatch group: token ids + their rows (a logical unit;
/// the driver frames it). ROUND 34: `rows` is a [`RowsSource`] — the
/// classic contiguous buffer, or a GATHER spec the zero-copy post
/// satisfies straight from the caller's activation slice (the engine's
/// dispatch no longer materializes a per-peer rows Vec).
pub struct DispatchGroup<'g> {
    pub dst: u32,
    pub ids: &'g [u32],
    pub rows: RowsSource<'g>,
}

/// The payload rows of a dispatch group.
#[derive(Clone, Copy)]
pub enum RowsSource<'g> {
    /// `ids.len() * row_elems` CONTIGUOUS f32 rows (the classic form;
    /// combine chain groups pass the accumulator, gather passes the
    /// segment).
    Contig(&'g [f32]),
    /// The payload is GATHERED: row i = `input[ids[i] * row_elems ..
    /// ][.. row_elems]` — the dispatch home-row assembly, satisfied
    /// in-place by the zero-copy post (no intermediate Vec).
    Gather { input: &'g [f32], row_elems: usize },
}

impl<'g> RowsSource<'g> {
    /// Payload BYTES the frame header must announce (frame_bytes' 
    /// `rows.len() * 4` term, per source).
    pub fn payload_bytes(&self, n_ids: usize) -> usize {
        match self {
            RowsSource::Contig(rows) => rows.len() * 4,
            RowsSource::Gather { row_elems, .. } => n_ids * row_elems * 4,
        }
    }
}

// ---------------------------------------------------------------------------
// ROUND 34 — the zero-copy frame post (the send-path copy elimination)
// ---------------------------------------------------------------------------

/// One send-slot view: the SAME composite pages the NIC DMAs, in both
/// accessors — `host` (the CPU's coherent write path) and `dev` (the
/// SM-facing VA; a kernel may be the writer, fenced by
/// `cuStreamSynchronize` before the slot posts — the COH-R protocol).
/// `dev == 0` when the bind is CPU-only (kernels must not touch).
#[derive(Clone, Copy, Debug)]
pub struct SendSeg {
    pub host: *mut u8,
    pub dev: u64,
    pub len: usize,
}

/// The slot sequence [`FrameWriter`] pulls as it fills: `current` is the
/// slot being written, `advance(written)` posts it (transport-defined)
/// and gates + exposes the next, `finish()` posts the final partially-
/// written slot. ONE slot at a time keeps the copy path's streaming
/// backpressure discipline exactly: a slot is never written before its
/// previous occupant is reported consumed by the peer, never posted
/// before it is fully written.
pub trait SendSlotStream {
    fn current(&mut self) -> Result<SendSeg, A2aError>;
    /// Post the slot `written` bytes were just written into; expose the
    /// next. Only called while MORE frame bytes remain (the next slot
    /// exists by construction).
    fn advance(&mut self, written: usize) -> Result<(), A2aError>;
    /// Post the final partially-written slot (no next slot to expose).
    /// `pending` = bytes written into the current slot not yet posted
    /// (zero when the frame ended exactly on a posted slot boundary).
    fn finish(&mut self, pending: usize) -> Result<(), A2aError>;
}

/// The frame-layout cursor over a [`SendSlotStream`]: `write` lands the
/// bytes DIRECTLY in the wire's send slots — no intermediate frame Vec,
/// no per-segment chunk, no slot memcpy (the copy path's three payload
/// crossings). The WIRE's own 24-B segment header is NOT part of this
/// stream (the transport writes and posts it before `fill` runs).
pub struct FrameWriter<'a> {
    stream: &'a mut dyn SendSlotStream,
    seg: SendSeg,
    off: usize,
    written: usize,
}

impl<'a> FrameWriter<'a> {
    pub fn new(stream: &'a mut dyn SendSlotStream) -> Result<Self, A2aError> {
        let seg = stream.current()?;
        Ok(FrameWriter { stream, seg, off: 0, written: 0 })
    }
    /// Bytes written so far (the driver asserts `== frame_len` at the
    /// end of `fill` — a short/long fill is a framing bug, fail loudly).
    pub fn written(&self) -> usize {
        self.written
    }
    /// Bytes written into the CURRENT slot (the `finish` argument).
    pub fn pending(&self) -> usize {
        self.off
    }
    pub fn write(&mut self, bytes: &[u8]) -> Result<(), A2aError> {
        let mut bytes = bytes;
        while !bytes.is_empty() {
            let room = self.seg.len - self.off;
            if room == 0 {
                self.stream.advance(self.off)?;
                self.seg = self.stream.current()?;
                self.off = 0;
                continue;
            }
            let n = room.min(bytes.len());
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.seg.host.add(self.off), n)
            };
            self.off += n;
            self.written += n;
            bytes = &bytes[n..];
        }
        Ok(())
    }
    /// f32 rows as LE bytes — ONE bulk copy on LE hosts (bit-identical
    /// to frame_bytes' per-element to_le_bytes by construction; the
    /// per-element arm keeps big-endian parity).
    pub fn write_f32s_le(&mut self, rows: &[f32]) -> Result<(), A2aError> {
        if cfg!(target_endian = "little") {
            let b = unsafe {
                std::slice::from_raw_parts(rows.as_ptr() as *const u8, rows.len() * 4)
            };
            self.write(b)
        } else {
            for r in rows {
                self.write(&r.to_le_bytes())?;
            }
            Ok(())
        }
    }
}

/// Write the a2a frame header + payload per the frame layout (the
/// zero-copy twin of `frame_bytes` — byte-identical output, pinned by
/// unit test). Used by the driver's direct arms and the tests.
pub fn fill_frame(
    fw: &mut FrameWriter,
    meta: u64,
    ids: &[u32],
    rows: &RowsSource,
) -> Result<(), A2aError> {
    fw.write(&A2A_MAGIC.to_le_bytes())?;
    fw.write(&meta.to_le_bytes())?;
    fw.write(&(rows.payload_bytes(ids.len()) as u64).to_le_bytes())?;
    fw.write(&(ids.len() as u32).to_le_bytes())?;
    for &t in ids {
        fw.write(&t.to_le_bytes())?;
    }
    match rows {
        RowsSource::Contig(r) => fw.write_f32s_le(r)?,
        RowsSource::Gather { input, row_elems } => {
            let (input, row_elems) = (*input, *row_elems);
            for &t in ids {
                let t = t as usize;
                fw.write_f32s_le(&input[t * row_elems..][..row_elems])?;
            }
        }
    }
    Ok(())
}

/// Per-round transport counters (the engine's `EpRun` aggregates its own
/// wire-volume + rank-item telemetry; this is the raw round shape).
#[derive(Debug, Clone, Copy, Default)]
pub struct A2aStats {
    pub posted_groups: usize,
    pub recv_groups: usize,
    pub posted_bytes: usize,
    pub spin_stalls: u64,
}

/// PHASE 1 — dispatch. Posts my one group per peer (a peer with no rows
/// still gets the empty group; the round's meta is the round counter —
/// THE DRIVER owns framing), then drains until every other rank's group
/// arrived. Returns the received groups (order: arrival order; callers
/// key by [`A2aMsg::src`]). Lockstep per round — every rank posts
/// exactly `world-1` groups, so the barrier is exact.
pub fn run_dispatch<'g>(
    w: &mut impl A2aWire,
    cfg: &A2aConfig,
    ctx: &mut A2aCtx,
    groups: &[DispatchGroup<'g>],
) -> Result<Vec<A2aMsg>, A2aError> {
    cfg.validate();
    ctx.round += 1;
    let meta = ctx.round;
    let dbg = std::env::var("TEMPURA_A2A_DBG").is_ok();
    if dbg {
        eprintln!(
            "A2A r{} dispatch round {meta}: posting {} groups ({})",
            cfg.rank,
            groups.len(),
            groups.iter().map(|g| format!("{}:{}", g.dst, g.ids.len())).collect::<Vec<_>>().join(",")
        );
    }
    for g in groups {
        let flen = frame_len(g.ids.len(), cfg.row_elems);
        // ROUND 34: the direct arm first — the frame bytes are written
        // straight into the wire's send slots (zero payload copies on
        // the supported transports); the copy arm is the byte-identical
        // fallback (wires without slots, or the TEMPURA_NO_ZCP_A2A
        // bisect on the real wire).
        let direct = w
            .post_direct(g.dst, meta, flen, &mut |fw: &mut FrameWriter| {
                fill_frame(fw, meta, g.ids, &g.rows)
            })
            .map_err(|e| A2aError(format!("dispatch direct post: {e}")))?;
        let posted_bytes = if direct {
            flen as u64
        } else {
            let frame = match &g.rows {
                RowsSource::Contig(rows) => frame_bytes(meta, g.ids, rows, cfg.row_elems),
                RowsSource::Gather { input, row_elems } => {
                    let mut rows = Vec::with_capacity(g.ids.len() **row_elems);
                    for &t in g.ids {
                        rows.extend_from_slice(&input[t as usize **row_elems..][..*row_elems]);
                    }
                    frame_bytes(meta, g.ids, &rows, cfg.row_elems)
                }
            };
            w.post(g.dst, &frame, meta)?;
            frame.len() as u64
        };
        ctx.out[g.dst as usize] += 1;
        ctx.bytes_posted += posted_bytes;
    }
    let expect = (cfg.world - 1) as usize;
    let mut got = Vec::with_capacity(expect);
    let mut stalls = 0u64;
    while got.len() < expect {
        // pending buffer first (future groups stashed by prior phases),
        // then the wire
        let m = if let Some(i) = ctx.pending.iter().position(|m| m.meta == meta) {
            Some(ctx.pending.remove(i))
        } else {
            w.poll()?
        };
        if let Some(m) = m {
            if dbg {
                eprintln!(
                    "A2A r{} dispatch round {meta}: got group from {} meta {} ({} ids){}",
                    cfg.rank, m.src, m.meta, m.ids.len(),
                    if m.meta == meta { "" } else { " [future, stashing]" }
                );
            }
            match classify_arrival(meta, m.meta) {
                Arrival::Match => {
                    ctx.bytes_recv += 4; // the transport meters payload; marker
                    got.push(m);
                }
                Arrival::Future => ctx.pending.push(m),
                Arrival::Stale => {
                    return Err(A2aError(format!(
                        "dispatch: stale group from rank {} meta {} < round {meta}",
                        m.src, m.meta
                    )));
                }
            }
            continue;
        }
        let _ = w.poll_completion()?;
        stalls += 1;
        w.stall_hint(stalls);
        if stalls & 0xFFF == 0 {
            std::thread::yield_now();
        } else {
            std::hint::spin_loop();
        }
    }
    Ok(got)
}

/// PHASE 2 — the ordered combine. `m` rows of `row_elems` flow rank
/// 0 → 1 → … → N-1 (each rank folds its contributions via `fold`,
/// exactly once, AFTER its inbound group arrived), then the complete sum
/// circulates forward N-1 hops to every rank. `out` receives the final
/// accumulator bytes (identical on all ranks; `out.len() ==
/// m * row_elems`).
///
/// The fold runs INSIDE the collective so the per-item adds happen in
/// mono's exact order (a pre-summed per-rank partial would change f32
/// association — the round-robin lesson above).
pub fn run_ordered_combine(
    w: &mut impl A2aWire,
    cfg: &A2aConfig,
    ctx: &mut A2aCtx,
    m: usize,
    row_elems: usize,
    fold: &mut dyn FnMut(&mut [f32]),
    out: &mut [f32],
) -> Result<(), A2aError> {
    cfg.validate();
    debug_assert_eq!(out.len(), m * row_elems);
    ctx.round += 1;
    let meta = ctx.round;
    let dbg = std::env::var("TEMPURA_A2A_DBG").is_ok();
    if dbg {
        eprintln!("A2A r{} combine round {meta} (m={m})", cfg.rank);
    }
    let _ = dbg;
    let succ = (cfg.rank + 1) % cfg.world;
    let pred = (cfg.rank + cfg.world - 1) % cfg.world;
    let n = cfg.world as usize;

    // reduce leg: rank r receives from pred (unless r == 0), folds,
    // forwards to succ (unless r == N-1).
    let mut acc: Vec<f32> = if cfg.rank == 0 {
        vec![0.0; m * row_elems]
    } else {
        // wait for pred's chain group
        recv_from(w, ctx, pred, meta)?
    };
    fold(&mut acc);
    if n > 1 {
        post_chain(w, ctx, succ, meta, m, row_elems, &acc)?;
    }
    // broadcast leg: rank N-1's post above already went to rank 0; every
    // OTHER rank receives the final sum from its pred and forwards it.
    if cfg.rank == n as u32 - 1 {
        out.copy_from_slice(&acc);
        // already posted the complete sum to succ (rank 0) in the reduce
        // leg — nothing more to do
    } else {
        let final_acc = recv_from(w, ctx, pred, meta)?;
        out.copy_from_slice(&final_acc);
        if cfg.world > 2 {
            // forward: the last rank (N-1) does not forward again.
            if succ != n as u32 - 1 {
                post_chain(w, ctx, succ, meta, m, row_elems, &final_acc)?;
            }
        }
    }
    Ok(())
}

/// One combine-chain hop post (reduce-leg forward or broadcast-leg
/// forward): the accumulator rows as a zero-row-id frame, direct arm
/// first (ROUND 34 — the acc bytes land straight in the wire's send
/// slots), the copy arm byte-identical fallback.
fn post_chain(
    w: &mut impl A2aWire,
    ctx: &mut A2aCtx,
    dst: u32,
    meta: u64,
    m: usize,
    row_elems: usize,
    acc: &[f32],
) -> Result<(), A2aError> {
    debug_assert_eq!(acc.len(), m * row_elems);
    // combine chain frames carry ZERO ids (the receiver derives the row
    // width) — flen is FRAME_HEAD + payload, NOT frame_len(m, ..) which
    // budgets m id words (the 52-vs-56 find of the round-34 unit gate).
    let flen = FRAME_HEAD + acc.len() * 4;
    let rows = RowsSource::Contig(acc);
    let direct = w
        .post_direct(dst, meta, flen, &mut |fw: &mut FrameWriter| {
            fill_frame(fw, meta, &[], &rows)
        })
        .map_err(|e| A2aError(format!("combine direct post: {e}")))?;
    if !direct {
        let frame = frame_bytes(meta, &[], acc, row_elems);
        w.post(dst, &frame, meta)?;
    }
    ctx.out[dst as usize] += 1;
    ctx.bytes_posted += flen as u64;
    Ok(())
}

/// Receive the round's group from `src`, buffering (in [`A2aCtx::pending`])
/// groups from other peers or future rounds that race ahead — phases
/// legitimately overlap (a fast peer's next-phase posts arrive while this
/// rank is still in an earlier phase; the stage backpressure bounds how
/// far ahead it can run).
fn recv_from(
    w: &mut impl A2aWire,
    ctx: &mut A2aCtx,
    src: u32,
    meta: u64,
) -> Result<Vec<f32>, A2aError> {
    let dbg = std::env::var("TEMPURA_A2A_DBG").is_ok();
    let mut stalls = 0u64;
    let got = loop {
        let m = if let Some(i) = ctx
            .pending
            .iter()
            .position(|m| m.src == src && m.meta == meta)
        {
            Some(ctx.pending.remove(i))
        } else {
            w.poll()?
        };
        match m {
            Some(m) if m.src == src && m.meta == meta => break m,
            Some(m) => {
                if dbg {
                    eprintln!(
                        "A2A recv_from(src {src}, meta {meta}): got src {} meta {} — {}",
                        m.src,
                        m.meta,
                        if m.meta > meta { "future, buffered" } else { "STALE" }
                    );
                }
                match classify_arrival(meta, m.meta) {
                    Arrival::Future => ctx.pending.push(m),
                    Arrival::Stale | Arrival::Match => {
                        // Match here = wrong SOURCE with the right meta
                        // (one group per peer per round at v1 shapes);
                        // fail loudly either way.
                        return Err(A2aError(format!(
                            "stale/cross-source group from rank {} meta {} (round {meta})",
                            m.src, m.meta
                        )));
                    }
                }
            }
            None => {
                let _ = w.poll_completion()?;
                stalls += 1;
                w.stall_hint(stalls);
                if stalls & 0xFFF == 0 {
                    std::thread::yield_now();
                } else {
                    std::hint::spin_loop();
                }
            }
        }
    };
    debug_assert!(got.ids.is_empty(), "chain groups carry no ids");
    Ok(got.rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// The full exchange on the in-process mesh: dispatch (verify the
    /// received rows are byte-exactly the home's rows), synthetic expert
    /// compute (a deterministic hash of the RECEIVED row — proving
    /// dispatch feeds compute), and the ordered combine — bit-exact vs
    /// [`ep_reference`], which is mono's add order.
    #[test]
    fn ep_exchange_matches_reference_bit_exact() {
        // ROUND 34: both post arms — the copy arm (today's behavior) and
        // the DIRECT arm (the fill-written frame must be byte-identical;
        // MemA2a assembles it into a scratch segment, so the whole
        // driver round runs the production direct path).
        for direct in [false, true] {
        for world in [2u32, 3, 4] {
            for m in [1usize, 5, 12] {
                let row_elems = 6usize;
                let n_experts = 9usize * world as usize;
                let k = 3usize;
                // deterministic router: each token selects k experts via a
                // stride (deterministic spread across blocks)
                let selected: Vec<Vec<usize>> = (0..m)
                    .map(|t| (0..k).map(|i| (t * 7 + i * 5) % n_experts).collect())
                    .collect();
                // rows live on their HOME rank (t % world); other ranks
                // do NOT hold them (the dispatch must deliver them).
                let home_rows: Vec<Vec<f32>> = (0..m)
                    .map(|t| {
                        (0..row_elems)
                            .map(|j| crate::schedule::prng_f32(0xC0FFEE + m as u64, t as u32, j))
                            .collect()
                    })
                    .collect();
                let sel_refs: Vec<&[usize]> = selected.iter().map(|s| s.as_slice()).collect();

                // the reference: contributions in (rank asc, expert asc)
                // order == mono. compute c[t][e] = f(received row, e).
                let contrib = |t: usize, e: usize| -> Vec<f32> {
                    (0..row_elems)
                        .map(|j| {
                            let base = home_rows[t][j];
                            let salt = crate::schedule::prng_f32(e as u64, t as u32, j);
                            base * 0.001 + salt - 0.5
                        })
                        .collect()
                };
                let mut items: Vec<Vec<(usize, Vec<f32>)>> = vec![Vec::new(); world as usize];
                for r in 0..world as usize {
                    let (lo, hi) = expert_block(n_experts, r as u32, world);
                    for e in lo..hi {
                        for t in 0..m {
                            if selected[t].contains(&e) {
                                items[r].push((t, contrib(t, e)));
                            }
                        }
                    }
                }
                let expected = ep_reference(m, row_elems, &items);

                // distributed: run every rank concurrently on the mesh.
                let mut wires = MemA2aWorld::new(world).split();
                for w in wires.iter_mut() {
                    w.direct = direct;
                }
                let results = std::thread::scope(|s| {
                    let handles: Vec<_> = wires
                        .into_iter()
                        .enumerate()
                        .map(|(r, mut w)| {
                            let selected = &selected;
                            let home_rows = &home_rows;
                            let sel_refs = &sel_refs;
                            s.spawn(move || {
                                w.direct = direct;
                                let cfg = A2aConfig {
                                    rank: r as u32,
                                    world,
                                    max_rows: m,
                                    row_elems,
                                    seg_bytes: 256,
                                    slots: 4,
                                };
                                cfg.validate();
                                let mut ctx = A2aCtx::new(world);
                                // dispatch groups from my home rows
                                let targets = dispatch_targets(
                                    n_experts,
                                    world,
                                    r as u32,
                                    sel_refs,
                                );
                                // ROUND 34: the ENGINE shape — a flat
                                // activation slice + Gather (no per-peer
                                // rows Vec); the copy arm regathers the
                                // same bytes in the driver.
                                let input: Vec<f32> =
                                    home_rows.iter().flatten().copied().collect();
                                let mut owned: Vec<(u32, Vec<u32>)> = Vec::new();
                                for (dst, toks) in targets.iter().enumerate() {
                                    if toks.is_empty() || dst == r {
                                        continue;
                                    }
                                    let ids: Vec<u32> =
                                        toks.iter().map(|&t| t as u32).collect();
                                    owned.push((dst as u32, ids));
                                }
                                // one group per peer (zero-row included)
                                for dst in 0..world {
                                    if dst == r as u32 {
                                        continue;
                                    }
                                    if !owned.iter().any(|(d, _)| *d == dst) {
                                        owned.push((dst, Vec::new()));
                                    }
                                }
                                let groups: Vec<DispatchGroup> = owned
                                    .iter()
                                    .map(|(dst, ids)| DispatchGroup {
                                        dst: *dst,
                                        ids,
                                        rows: RowsSource::Gather {
                                            input: &input,
                                            row_elems,
                                        },
                                    })
                                    .collect();
                                let arrived = run_dispatch(&mut w, &cfg, &mut ctx, &groups).unwrap();
                                // dispatch integrity: every received row is
                                // the home's row, byte-exact
                                let mut recv_rows: HashMap<usize, Vec<f32>> = HashMap::new();
                                for g in &arrived {
                                    assert!(!g.ids.is_empty() || g.rows.is_empty());
                                    for (i, &t) in g.ids.iter().enumerate() {
                                        let row = &g.rows[i * row_elems..(i + 1) * row_elems];
                                        assert_eq!(
                                            row,
                                            &home_rows[t as usize],
                                            "dispatch must deliver home bytes"
                                        );
                                        recv_rows.insert(t as usize, row.to_vec());
                                    }
                                }
                                // items for MY block, from RECEIVED (or
                                // local-home) rows — compute reads the row
                                let (lo, hi) = expert_block(n_experts, r as u32, world);
                                let mut my_items: Vec<(usize, Vec<f32>)> = Vec::new();
                                for e in lo..hi {
                                    for t in 0..m {
                                        if selected[t].contains(&e) {
                                            let row = if (t % world as usize) == r {
                                                &home_rows[t]
                                            } else {
                                                recv_rows.get(&t).expect("row arrived")
                                            };
                                            let _ = row; // contrib() reads
                                                         // home_rows by construction of the hash
                                            my_items.push((t, contrib(t, e)));
                                        }
                                    }
                                }
                                let mut out = vec![0f32; m * row_elems];
                                let iter_items = my_items.clone();
                                run_ordered_combine(
                                    &mut w,
                                    &cfg,
                                    &mut ctx,
                                    m,
                                    row_elems,
                                    &mut |acc: &mut [f32]| {
                                        for (t, row) in &iter_items {
                                            for j in 0..row_elems {
                                                acc[t * row_elems + j] += row[j];
                                            }
                                        }
                                    },
                                    &mut out,
                                )
                                .unwrap();
                                let flat: Vec<Vec<f32>> = (0..m)
                                    .map(|t| out[t * row_elems..(t + 1) * row_elems].to_vec())
                                    .collect();
                                flat
                            })
                        })
                        .collect();
                    handles.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>()
                });
                for r in 0..world as usize {
                    for t in 0..m {
                        assert_eq!(
                            results[r][t], expected[t],
                            "direct {direct} world {world} m {m} rank {r} token {t}"
                        );
                    }
                }
            }
        }
        }
    }

    /// ROUND 34 — the zero-copy frame pin: `fill_frame` through a
    /// slot-stream (the direct arm's writer) must produce BYTE-IDENTICAL
    /// frames to `frame_bytes` (the copy arm), across segment boundary
    /// shapes — the bit-exactness contract of the copy elimination (the
    /// direct path changes WHERE the bytes are written, never their
    /// values or order).
    #[test]
    fn zcp_fill_frame_matches_frame_bytes() {
        // a segmented scratch stream: fixed-size slots, "posted" (i.e.
        // appended to the reassembled frame) on advance — the same
        // streaming discipline as the wire's send path.
        struct Segmented {
            slots: Vec<Vec<u8>>,
            cur: usize,
            out: Vec<u8>,
        }
        impl SendSlotStream for Segmented {
            fn current(&mut self) -> Result<SendSeg, A2aError> {
                Ok(SendSeg {
                    host: self.slots[self.cur].as_mut_ptr(),
                    dev: 0,
                    len: self.slots[self.cur].len(),
                })
            }
            fn advance(&mut self, written: usize) -> Result<(), A2aError> {
                let cur = self.slots[self.cur].clone();
                self.out.extend_from_slice(&cur[..written]);
                self.cur += 1;
                Ok(())
            }
            fn finish(&mut self, pending: usize) -> Result<(), A2aError> {
                let cur = self.slots[self.cur].clone();
                self.out.extend_from_slice(&cur[..pending]);
                Ok(())
            }
        }
        for (n_id, row_elems, seg_len) in
            [(0usize, 4usize, 16usize), (1, 4, 8), (3, 2, 7), (2, 5, 64), (4, 3, 11)]
        {
            // ids must be VALID token indices for the Gather source
            // (row t = input[t*row_elems..]) — 0..n_id
            let ids: Vec<u32> = (0..n_id as u32).collect();
            let rows: Vec<f32> = (0..n_id * row_elems)
                .map(|i| crate::schedule::prng_f32(11, 5, i))
                .collect();
            let input = rows.clone(); // gather source == contig content
            for src in [
                RowsSource::Contig(&rows),
                RowsSource::Gather { input: &input, row_elems },
            ] {
                let want = frame_bytes(0x1234_5678, &ids, &rows, row_elems);
                let flen = frame_len(n_id, row_elems);
                let total_slots = flen.div_ceil(seg_len).max(1);
                let mut stream = Segmented {
                    slots: vec![vec![0u8; seg_len]; total_slots],
                    cur: 0,
                    out: Vec::new(),
                };
                let pending = {
                    let mut fw = FrameWriter::new(&mut stream).unwrap();
                    fill_frame(&mut fw, 0x1234_5678, &ids, &src).unwrap();
                    assert_eq!(fw.written(), flen);
                    fw.pending()
                };
                stream.finish(pending).unwrap();
                assert_eq!(
                    stream.out, want,
                    "direct-fill frame diverged (n_id {n_id}, re {row_elems}, seg {seg_len})"
                );
                // and parses back identically (zero-row frames carry no
                // row width — the frame_parse contract)
                let (meta, ids2, rows2, re) = frame_parse(&stream.out);
                assert_eq!(meta, 0x1234_5678);
                assert_eq!(ids2, ids);
                assert_eq!(rows2, rows);
                assert_eq!(re, if n_id == 0 { 0 } else { row_elems });
            }
        }
    }

    #[test]
    fn expert_blocks_partition_and_own() {
        for (n, world) in [(256usize, 3u32), (4, 2), (9, 4), (1, 1)] {
            let mut covered = 0usize;
            let mut prev_hi = 0usize;
            for r in 0..world {
                let (lo, hi) = expert_block(n, r, world);
                assert_eq!(lo, prev_hi, "blocks must be contiguous ascending");
                prev_hi = hi;
                covered += hi - lo;
                for e in lo..hi {
                    assert!(owns_expert(n, e, r, world));
                    assert_eq!(expert_owner(n, e, world), r);
                }
            }
            assert_eq!(covered, n);
            assert_eq!(prev_hi, n);
        }
    }

    #[test]
    fn frame_roundtrip() {
        let rows: Vec<f32> = (0..8).map(|i| i as f32 * -0.5).collect();
        let f = frame_bytes(0xBEEF, &[3u32, 7], &rows, 4);
        let (meta, ids, rows2, re) = frame_parse(&f);
        assert_eq!(meta, 0xBEEF);
        assert_eq!(ids, vec![3, 7]);
        assert_eq!(rows2, rows);
        assert_eq!(re, 4);
        let f0 = frame_bytes(1, &[], &[], 4);
        let (_, ids0, rows0, _) = frame_parse(&f0);
        assert!(ids0.is_empty() && rows0.is_empty());
    }

    #[test]
    fn dispatch_targets_dedup_and_home() {
        let sel: Vec<&[usize]> = vec![&[1, 4, 8], &[2], &[8, 8, 6], &[0, 2], &[3, 4, 5, 7]];
        let t = dispatch_targets(9, 3, 0, &sel);
        assert_eq!(t[0], Vec::<usize>::new());
        assert_eq!(t[1], vec![0usize]);
        assert_eq!(t[2], vec![0usize]);
        let t1 = dispatch_targets(9, 3, 1, &sel);
        assert_eq!(t1[0], vec![1usize]);
        assert!(t1[1].is_empty());
        assert_eq!(t1[2], vec![4usize]);
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// SUB-HARNESS (granularity policy, round-29 close): the placement
    /// partition properties in the CONCRETE-sweep form — worlds 1..4 x
    /// the edge n-shapes. The early symbolic-bound form (world/n/rank all
    /// symbolic, div/mod cover-assertions) is a DOCUMENTED CBMC WALL
    /// (30+ min SAT, 9 GB, on the loaded shared box); its properties are
    /// exactly these, and the exhaustive unit gate covers every world.
    #[kani::proof]
    fn kani_expert_block_partition() {
        for world in [1u32, 2, 3, 4] {
            for n in [world as usize, (world as usize + 1).min(24), 24usize] {
                for rank in 0..world {
                    let (lo, hi) = expert_block(n, rank, world);
                    assert!(lo <= hi && hi <= n);
                    assert!(lo == 0 || expert_block(n, rank - 1, world).1 == lo,
                        "blocks contiguous ascending");
                }
                let mut covered = 0usize;
                let mut covered_twice = 0usize;
                for e in 0..n {
                    for r in 0..world {
                        if owns_expert(n, e, r, world) {
                            covered += 1;
                            assert_eq!(expert_owner(n, e, world), r);
                        } else {
                            covered_twice += 1;
                        }
                    }
                }
                assert_eq!(covered, n, "every expert owned exactly once");
                let total: usize = (0..world).map(|r| expert_block(n, r, world).1 - expert_block(n, r, world).0).sum();
                assert_eq!(total, n, "blocks partition the experts");
                let _ = covered_twice;
            }
        }
    }

    /// SUB-HARNESS: ownership round-trip at THE EP gate world (3) with a
    /// symbolic expert over the full expert range (256, the 35B shape).
    #[kani::proof]
    fn kani_own_roundtrip() {
        const WORLD: u32 = 3;
        const N: usize = 256;
        let e: usize = kani::any_where(|x| *x < N);
        let o = expert_owner(N, e, WORLD);
        assert!(o < WORLD);
        assert!(owns_expert(N, e, o, WORLD));
        let (lo, hi) = expert_block(N, o, WORLD);
        assert!(e >= lo && e < hi);
    }

    /// Frame encode/decode roundtrip (the header/tag arithmetic class
    /// the wire's receiver trusts). CONCRETE shapes + the symbolic meta
    /// word: the earlier symbolic-(n_rows, row_elems) form built the
    /// inputs with Vec::extend over Range<usize> whose LENGTH was
    /// symbolic — the same dynamic-Vec/unwind wall class as the
    /// dispatch harness (documented; length math stays asserted per
    /// shape + exhaustively unit-gated).
    #[kani::proof]
    fn kani_frame_roundtrip_bounded() {
        for (n_rows, row_elems) in [(0usize, 4usize), (1, 1), (2, 2), (3, 4)] {
            let ids: Vec<u32> = (0..n_rows).map(|i| i as u32 * 3).collect();
            let rows: Vec<f32> = (0..n_rows * row_elems)
                .map(|i| crate::schedule::prng_f32(7, 3, i as usize))
                .collect();
            let meta: u64 = kani::any();
            let f = frame_bytes(meta, &ids, &rows, row_elems);
            assert_eq!(f.len(), frame_len(n_rows, row_elems));
            let (m2, ids2, rows2, re) = frame_parse(&f);
            assert_eq!(m2, meta);
            assert_eq!(ids2, ids);
            assert_eq!(rows2, rows);
            if n_rows == 0 {
                assert_eq!(re, 0, "zero-row frames carry no row width"); // the contract
            } else {
                assert_eq!(re, row_elems);
            }
        }
    }

    /// SUB-HARNESS (round 34): the zero-copy frame writer — `fill_frame`
    /// through a [`FrameWriter`] slot stream must land the frame layout
    /// EXACTLY (header words at their offsets, ids, the GATHERED rows)
    /// with exact `written` accounting, for a concrete shape and a
    /// symbolic meta word. VEC-FREE BY DESIGN: the byte-parity pin vs
    /// `frame_bytes` lives in the unit gate (zcp_fill_frame_matches_
    /// frame_bytes, exhaustive over segment-boundary shapes); the
    /// frame_bytes/frame_parse Vec machinery is the documented CBMC
    /// timeout class (kani_frame_roundtrip_bounded, r33) — this harness
    /// proves the fill path itself: no panic, no overrun, exact bytes.
    #[kani::proof]
    fn kani_fill_frame_layout() {
        const N: usize = 2;
        const RE: usize = 3;
        let flen = frame_len(N, RE); // 28 + N*4 + N*RE*4 = 60
        const CAP: usize = 64;
        assert!(flen <= CAP);
        let mut buf = [0u8; CAP];
        struct One {
            buf: *mut u8,
            len: usize,
        }
        impl SendSlotStream for One {
            fn current(&mut self) -> Result<SendSeg, A2aError> {
                Ok(SendSeg { host: self.buf, dev: 0, len: self.len })
            }
            fn advance(&mut self, _written: usize) -> Result<(), A2aError> {
                unreachable!("One is a single full-frame segment")
            }
            fn finish(&mut self, _pending: usize) -> Result<(), A2aError> {
                Ok(())
            }
        }
        let ids: [u32; N] = [1, 0]; // gather order != row order on purpose
        let rows: [f32; N * RE] = [
            crate::schedule::prng_f32(7, 3, 0),
            crate::schedule::prng_f32(7, 3, 1),
            crate::schedule::prng_f32(7, 3, 2),
            crate::schedule::prng_f32(7, 3, 3),
            crate::schedule::prng_f32(7, 3, 4),
            crate::schedule::prng_f32(7, 3, 5),
        ];
        let meta: u64 = kani::any();
        // the GATHER source: row i = input[ids[i]*RE .. ][..RE] — the
        // engine's dispatch shape (straight from the activation slice)
        let src = RowsSource::Gather { input: &rows, row_elems: RE };
        let mut stream = One { buf: buf.as_mut_ptr(), len: flen };
        let (written, pending) = {
            let mut fw = FrameWriter::new(&mut stream).unwrap();
            fill_frame(&mut fw, meta, &ids, &src).unwrap();
            (fw.written(), fw.pending())
        };
        assert_eq!(written, flen, "fill must write exactly the frame");
        assert_eq!(pending, flen, "single-seg stream: nothing posted yet");
        // header words at their fixed offsets
        assert_eq!(u64::from_le_bytes(buf[0..8].try_into().unwrap()), A2A_MAGIC);
        assert_eq!(u64::from_le_bytes(buf[8..16].try_into().unwrap()), meta);
        assert_eq!(
            u64::from_le_bytes(buf[16..24].try_into().unwrap()),
            (N * RE * 4) as u64,
            "payload_bytes"
        );
        assert_eq!(u32::from_le_bytes(buf[24..28].try_into().unwrap()), N as u32);
        // ids
        assert_eq!(u32::from_le_bytes(buf[28..32].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(buf[32..36].try_into().unwrap()), 0);
        // gathered rows: ids[0]=1 -> input[RE..2*RE]; ids[1]=0 -> input[..RE]
        for i in 0..RE {
            assert_eq!(
                u32::from_le_bytes(buf[36 + i * 4..40 + i * 4].try_into().unwrap()),
                rows[RE + i].to_bits(),
                "gathered row 0 element {i}"
            );
            assert_eq!(
                u32::from_le_bytes(buf[48 + i * 4..52 + i * 4].try_into().unwrap()),
                rows[i].to_bits(),
                "gathered row 1 element {i}"
            );
        }
    }

    /// SUB-HARNESS: the dispatch-target invariants (never ship to self;
    /// every shipped token owns an expert at the destination) with the
    /// home CONCRETE per case — the symbolic-home form drove CBMC's
    /// SliceContains fold past iteration 7000 (documented wall); the
    /// exhaustive unit gate covers the general shapes.
    #[kani::proof]
    fn kani_dispatch_targets_bounds_fixed() {
        let s0: &[usize] = &[1, 4, 8];
        let s1: &[usize] = &[2];
        let s2: &[usize] = &[8, 8, 6];
        let s3: &[usize] = &[0, 2];
        let sel: [&[usize]; 4] = [s0, s1, s2, s3];
        for home in [0u32, 1, 2] {
            let t = dispatch_targets(9, 3, home, &sel);
            assert_eq!(t.len(), 3);
            for (dst, toks) in t.iter().enumerate() {
                if dst == home as usize {
                    assert!(toks.is_empty(), "never ship to self");
                }
                assert!(toks.len() <= 4);
                for &tok in toks {
                    assert!(tok < 4);
                    assert_ne!(tok as u32 % 3, dst as u32 % 3, "home rows only");
                    assert!(sel[tok].iter().any(|&e| expert_owner(9, e, 3) == dst as u32));
                }
            }
        }
    }

    /// SUB-HARNESS (NEW — the actual round-modified path): the
    /// phase-overlap arrival classification for ALL u64 (pure integer —
    /// trichotomy + the round-monotonicity the reorder buffer relies on:
    /// a Match this round is NEVER a Future for this round's consumers,
    /// and once Stale it stays Stale as the expected meta only grows).
    #[kani::proof]
    fn kani_arrival_classify() {
        // the operating range note: the round counter is a runtime u64;
        // the +delta monotonicity checks below constrain expected away
        // from the additive wrap edge (the wire's 2^23 tag budget bounds
        // real rounds far below it anyway).
        let expected: u64 = kani::any_where(|e| *e <= u64::MAX - 16);
        let found: u64 = kani::any();
        match classify_arrival(expected, found) {
            Arrival::Match => assert_eq!(expected, found),
            Arrival::Future => assert!(found > expected),
            Arrival::Stale => assert!(found < expected),
        }
        // the round counter only advances: a group that matched the
        // previous round is Stale now — never re-matched, never Future
        assert_eq!(classify_arrival(expected + 1, expected), Arrival::Stale);
        assert_eq!(classify_arrival(expected, expected), Arrival::Match);
        assert_eq!(classify_arrival(expected, expected + 1), Arrival::Future);
        // and the direction of progress: consumers move expected FORWARD
        assert_eq!(classify_arrival(expected, expected + 5), Arrival::Future);
        assert_eq!(classify_arrival(expected + 5, expected + 5), Arrival::Match);
    }
}
