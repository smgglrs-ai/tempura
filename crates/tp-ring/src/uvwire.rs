//! UvWire — the [`RingWire`] impl over the pure-Rust uverbs transport (the
//! SPIKE's criterion (c)). No NIXL, no UCX: the notification machinery
//! collapses into CQE consumption because RDMA WRITE_WITH_IMM delivers the
//! payload AND the tag in one operation — the peer's CQ IS the arrival
//! queue, the imm IS the notification. All RingWire semantics (tags, slots,
//! the ack word, the data-dependency gating) are unchanged: the wire changes
//! HOW bytes move, never the reduction order — bit-exactness against the
//! order-faithful reference is the contract.
//!
//! ## Topology: one bidirectional RC QP pair per neighbor-pair
//!
//! Traffic between me and my successor: my data posts (imm, →) + their ack
//! posts (plain 8 B, ←). Traffic between me and my predecessor: their data
//! posts (imm, →) + my ack posts (plain 8 B, ←). One RC QP pair carries both
//! directions: my succ-facing end `sq` (sends data; RQ-less on two-link
//! wires — incoming acks are plain and consume no RWQE) and my pred-facing
//! end `pq` (sends acks + RECEIVES imm data; needs an RQ). At N=2 the
//! successor IS the predecessor: one QP with an RQ serves everything
//! (single-link mode).
//!
//! ## The validated envelope (the spike's residual risks R1/R2)
//!
//! - **R1** (plain 0x08 bursts ≥4–8 MiB in flight → invalid-request NAK):
//!   the wire's ONLY plain writes are the 8-byte acks — ≤16 in flight, each
//!   tiny, posted from the ACK pool with completion-gated slots. Deep
//!   inside the validated plain-write space (every small/plain shape the
//!   spike tested is clean; only large in-flight BURSTS misbehave).
//! - **R2** (racy withheld-completions tail at ≥512 KiB messages / deep
//!   windows): every imm write is BYTE-CAPPED at 256 KiB — a coalesced run
//!   larger than that splits into consecutive posts at segment boundaries,
//!   each carrying its own (lo,count) imm. The standing 256 KiB/window-64
//!   class is preserved by construction (the in-flight window stays the
//!   driver's MAX_OUTSTANDING=64 per direction).
//! - Segment shape: `bind` asserts `max_seg_elems * 4 <= 256 KiB` (a single
//!   segment cannot split — two imm tags for one receiver-side fold would
//!   be a protocol violation), failing loudly beyond it (the wire's v0
//!   limit; callers chunk via seg_elems).
//!
//! ## imm encoding
//!
//! `imm = (lo << 8) | (count - 1)` with `count ∈ [1, 256]`, `lo < 2^24`:
//! one CQE delivers a whole merged run's tag range (the round-24 coalescing
//! discipline — one notification per post — expressed natively). The 2^24
//! segment lifetime per link is the wire's v0 limit (16.7M segments; a
//! gate/bench run uses thousands; a long-lived TP server would need the
//! tag space widened — recorded in docs/status).
//!
//! ## Bootstrap
//!
//! No format changes, no engine surface: the RDMA record ([qpn|gid|rkeys])
//! rides the existing [`RankEntry`] byte fields — `md` is the
//! PREDECESSOR-facing record (what my pred loads: their succ QP wires to my
//! pred QP, they write my stage/data with its rkeys), `md_p` the
//! SUCCESSOR-facing record (what my succ loads: their pred QP wires to my
//! succ QP, they write my ack word) — the same per-link two-record
//! discipline as the NIXL wire's mds; equal on single-link wires. Device
//! selection (the GB10 p2p triangle): `TEMPURA_RING_SUCC_DEV` /
//! `TEMPURA_RING_PRED_DEV` name the mlx5 facing each peer — the same knobs
//! as the NIXL wire (raw uverbs routes exactly by dgid + sgid_index; no UCX
//! ep-resolution trust involved).

use crate::alltoall::A2aError;
use crate::bootstrap::{self, RankEntry};
use crate::driver::{MAX_OUTSTANDING, RingError, RingWire, SegmentDest};
use crate::schedule::{max_seg_elems, predecessor, successor, RingConfig, Seg};
use crate::uverbs::{UvContext, UvCq, UvQp, UvWc};

/// Max bytes of ONE WRITE_WITH_IMM — the R2 envelope (the spike's standing
/// 256 KiB shape: never observed to misbehave, 6/6 + many clean 2 GiB
/// streams).
pub const MAX_POST_BYTES: usize = 256 * 1024;
/// Max segments per imm-encoded post (count-1 fits the imm's low byte).
pub const MAX_IMM_SEGS: usize = 256;
/// lo tag limit: (lo << 8) must fit u32.
pub const IMM_TAG_LIMIT: u64 = 1 << 24;

/// Ack-pool depth (the NixlWire discipline: a completed ack's slot cannot
/// be reused until its Send CQE arrives — an in-flight write would read the
/// overwritten word and could publish a LARGER consumed count than reality,
/// licensing a slot overwrite at the sender).
const ACK_SLOTS: usize = 16;
/// Send tags at/above this mark are ack-slot tags (Send CQEs carry them;
/// the driver's outstanding() counts DATA posts only).
const ACK_TAG_BASE: u64 = 1 << 63;
/// RQ depth: peer data posts in flight are capped at the driver's
/// MAX_OUTSTANDING=64 per link; 128 halves re-arm pressure.
const RQ_DEPTH: u32 = 128;
const SQ_DEPTH: u32 = 128;
const CQ_ENTRIES: u32 = 512;

const PORT_NUM: u8 = 1;
const REC_MAGIC: u32 = 0x1BAD_B002;

/// imm encode: `imm = (lo << 8) | (count - 1)`. Bounded by
/// [`MAX_IMM_SEGS`] and [`IMM_TAG_LIMIT`] — violations fail loudly (a
/// silently truncated tag corrupts the peer's arrival decode).
pub fn imm_encode(lo: u64, count: usize) -> Result<u32, RingError> {
    if count == 0 || count > MAX_IMM_SEGS {
        return Err(RingError(format!(
            "uverbs wire: imm count {count} outside [1, {MAX_IMM_SEGS}]"
        )));
    }
    if lo >= IMM_TAG_LIMIT {
        return Err(RingError(format!(
            "uverbs wire: tag {lo} >= IMM_TAG_LIMIT {IMM_TAG_LIMIT} — the v0 24-bit \
             tag space is exhausted (long-lived wires need the width widened; \
             recorded in docs/status)"
        )));
    }
    Ok(((lo as u32) << 8) | (count as u32 - 1))
}

/// The inverse of [`imm_encode`]: `(lo, count)`.
pub fn imm_decode(imm: u32) -> (u64, usize) {
    ((imm >> 8) as u64, (imm & 0xff) as usize + 1)
}

fn contiguous_run(segs: &[(Seg, SegmentDest)], rank: u32) -> Result<(), RingError> {
    for w in segs.windows(2) {
        if w[0].0.ehi != w[1].0.elo || w[0].0.step != w[1].0.step {
            return Err(RingError(format!(
                "rank {}: non-contiguous run ({}..{} then {}..{}, steps {} {})",
                rank, w[0].0.elo, w[0].0.ehi, w[1].0.elo, w[1].0.ehi, w[0].0.step, w[1].0.step
            )));
        }
        match (w[0].1, w[1].1) {
            (SegmentDest::StageSlot(a), SegmentDest::StageSlot(b)) => {
                if b != a + 1 {
                    return Err(RingError(format!(
                        "rank {}: RS run slot jump {} -> {}",
                        rank, a, b
                    )));
                }
            }
            (SegmentDest::DataAt(_), SegmentDest::DataAt(_)) => {}
            _ => return Err(RingError(format!("rank {}: mixed run dests", rank))),
        }
    }
    Ok(())
}

/// Split a contiguous run into post-sized chunks: each returned range
/// `segs[a..b]` becomes ONE WRITE_WITH_IMM whose imm covers
/// `[first_tag + a, first_tag + b)`. Respects the byte cap (R2) and the
/// seg-count cap (imm width); splits happen at segment boundaries only.
/// Pure — unit-gated without any RDMA device.
fn split_run(segs: &[(Seg, SegmentDest)], rank: u32) -> Result<Vec<(usize, usize)>, RingError> {
    contiguous_run(segs, rank)?;
    let mut out = Vec::new();
    let mut a = 0usize;
    while a < segs.len() {
        let mut b = a + 1;
        let mut bytes = (segs[a].0.ehi - segs[a].0.elo) * 4;
        while b < segs.len()
            && bytes + (segs[b].0.ehi - segs[b].0.elo) * 4 <= MAX_POST_BYTES
            && b - a < MAX_IMM_SEGS
        {
            bytes += (segs[b].0.ehi - segs[b].0.elo) * 4;
            b += 1;
        }
        out.push((a, b));
        a = b;
    }
    Ok(out)
}

/// The bootstrap record (one per link end): [magic u32][qpn u32][gid_idx
/// u32][rkey_data u32][rkey_stage u32][rkey_ack u32][gid 16 B], LE — the
/// 40-B ring-only form. Round 29 appends the A2A rkeys ([rkey_a2a_stage_fwd
/// u32][rkey_a2a_stage_rev u32][rkey_ack_a2a_fwd u32][rkey_ack_a2a_rev
/// u32], 56 B total); `0`-rkey records are ring-only and an a2a bind fails
/// loudly on them (matched-binary gates make version skew a non-case).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Record {
    qpn: u32,
    gid_idx: u32,
    rkey_data: u32,
    rkey_stage: u32,
    rkey_ack: u32,
    /// MY a2a receive region for the PREDECESSOR's posts (cp side).
    rkey_a2a_stage_fwd: u32,
    /// MY a2a receive region for the SUCCESSOR's posts (cs side).
    rkey_a2a_stage_rev: u32,
    /// MY consumed-count word for my SQ-posted a2a segments (cs side;
    /// written by my successor).
    rkey_ack_a2a_fwd: u32,
    /// MY consumed-count word for my PQ-posted a2a segments (cp side;
    /// written by my predecessor).
    rkey_ack_a2a_rev: u32,
    gid: [u8; 16],
}

impl Record {
    fn ring_only(qpn: u32, gid_idx: u32, rkey_data: u32, rkey_stage: u32, rkey_ack: u32, gid: [u8; 16]) -> Self {
        Record {
            qpn,
            gid_idx,
            rkey_data,
            rkey_stage,
            rkey_ack,
            rkey_a2a_stage_fwd: 0,
            rkey_a2a_stage_rev: 0,
            rkey_ack_a2a_fwd: 0,
            rkey_ack_a2a_rev: 0,
            gid,
        }
    }
}

fn encode_record(r: &Record) -> Vec<u8> {
    let mut b = Vec::with_capacity(56);
    b.extend_from_slice(&REC_MAGIC.to_le_bytes());
    b.extend_from_slice(&r.qpn.to_le_bytes());
    b.extend_from_slice(&r.gid_idx.to_le_bytes());
    b.extend_from_slice(&r.rkey_data.to_le_bytes());
    b.extend_from_slice(&r.rkey_stage.to_le_bytes());
    b.extend_from_slice(&r.rkey_ack.to_le_bytes());
    b.extend_from_slice(&r.rkey_a2a_stage_fwd.to_le_bytes());
    b.extend_from_slice(&r.rkey_a2a_stage_rev.to_le_bytes());
    b.extend_from_slice(&r.rkey_ack_a2a_fwd.to_le_bytes());
    b.extend_from_slice(&r.rkey_ack_a2a_rev.to_le_bytes());
    b.extend_from_slice(&r.gid);
    b
}

fn decode_record(bytes: &[u8]) -> Result<Record, RingError> {
    if bytes.len() != 40 && bytes.len() != 56 {
        return Err(RingError(format!(
            "uverbs wire: record len {} (expected 40/56) — peer is not a uverbs rank?",
            bytes.len()
        )));
    }
    let rd32 = |o: &mut usize| -> u32 {
        let v = u32::from_le_bytes(bytes[*o..*o + 4].try_into().unwrap());
        *o += 4;
        v
    };
    let mut o = 0usize;
    let m = rd32(&mut o);
    if m != REC_MAGIC {
        return Err(RingError(format!(
            "uverbs wire: record magic {m:#x} != {REC_MAGIC:#x} — peer is not a uverbs rank?"
        )));
    }
    let mut r = Record {
        qpn: rd32(&mut o),
        gid_idx: rd32(&mut o),
        rkey_data: rd32(&mut o),
        rkey_stage: rd32(&mut o),
        rkey_ack: rd32(&mut o),
        rkey_a2a_stage_fwd: 0,
        rkey_a2a_stage_rev: 0,
        rkey_ack_a2a_fwd: 0,
        rkey_ack_a2a_rev: 0,
        gid: [0u8; 16],
    };
    if bytes.len() == 56 {
        r.rkey_a2a_stage_fwd = rd32(&mut o);
        r.rkey_a2a_stage_rev = rd32(&mut o);
        r.rkey_ack_a2a_fwd = rd32(&mut o);
        r.rkey_ack_a2a_rev = rd32(&mut o);
    } else {
        // align `o` to the gid exactly as the 56-B path would after the
        // missing words
    }
    assert_eq!(o, bytes.len() - 16);
    r.gid.copy_from_slice(&bytes[o..o + 16]);
    Ok(r)
}

#[derive(Clone)]
struct Peer {
    /// the qpn to wire MY link QP to (their end of the pair; posts ride my
    /// own already-wired QPs, so this is used only at RTR).
    qpn: u32,
    rkey_data: u32,
    rkey_stage: u32,
    rkey_ack: u32,
    data_addr: u64,
    stage_addr: u64,
    ack_addr: u64,
}

/// ROUND 29 — the all-to-all state (None on ring-only binds).
///
/// Endpoint map (two-link wires; single-link collapses everything onto the
/// `fwd`/`sq` path):
///
/// - my SQ posts (dst = successor): FWD flow — peer receives into its
///   cp-side stage (`e.md.rkey_a2a_stage_fwd` of the PEER + entry
///   `a2a_stage_fwd_addr`); peer reports consumption into MY cs-side
///   `csm_fwd` word.
/// - my PQ posts (dst = predecessor): REV flow — peer receives into its
///   cs-side stage (`e.md_p.rkey_a2a_stage_rev` + `a2a_stage_rev_addr`);
///   consumption into MY cp-side `csm_rev`.
/// - I receive from the predecessor on `stage_fwd` (cp, CQEs on cqp) and
///   from the successor on `stage_rev` (cs, CQEs on cqs — sq carries an
///   RQ for a2a binds even at N>2).
/// - One consumed-count word PER SEND DIRECTION (the sender gates its own
///   slot reuse on the peer's count; one pool per reporting QP).
struct A2aState {
    seg_bytes: usize,
    slots: usize,
    world: u32,
    /// my receive regions (stage_fwd: pred's sq posts; stage_rev: succ's
    /// pq posts)
    stage_fwd: Buf<u8>,
    stage_rev: Buf<u8>,
    /// my consumed-count words (fwd: for my SQ flow, cs; rev: my PQ flow, cp)
    csm_fwd: Buf<u64>,
    csm_rev: Buf<u64>,
    /// my send mirrors (fwd: sq/lkey cs; rev: pq/lkey cp) — segments post
    /// from these; a slot is reusable once the peer reports it consumed
    send_fwd: Buf<u8>,
    send_rev: Buf<u8>,
    /// report pools (8-B words, completion-gated): sq-posted reports (to the
    /// successor's csm_rev) and pq-posted reports (to the predecessor's
    /// csm_fwd)
    rep_pool_sq: Buf<u64>,
    rep_pool_pq: Buf<u64>,
    rep_busy_sq: [bool; ACK_SLOTS],
    rep_busy_pq: [bool; ACK_SLOTS],
    /// per-path last reported values (to-pred via pq; to-succ via sq)
    rep_last_to_pred: u64,
    rep_last_to_succ: u64,
    /// peer endpoints
    /// dst == successor: sq posts target its stage_fwd; my reports of ITS
    /// rev-flow land in its csm_rev (sq posts)
    succ_stage_addr: u64,
    succ_stage_rkey: u32,
    succ_csm_rev_addr: u64,
    succ_csm_rev_rkey: u32,
    /// dst == predecessor (N>2): pq posts target its stage_rev; reports of
    /// its fwd-flow land in its csm_fwd (pq posts)
    pred_stage_addr: u64,
    pred_stage_rkey: u32,
    pred_csm_fwd_addr: u64,
    pred_csm_fwd_rkey: u32,
    /// per-flow send counters (the imm tag = A2A_TAG_BASE + counter)
    next_seg_fwd: u64,
    next_seg_rev: u64,
    /// receive assembly per source
    recv_pred: A2aRecv,
    recv_succ: A2aRecv,
    /// fully-reassembled frames awaiting the driver
    ready: std::collections::VecDeque<crate::alltoall::A2aMsg>,
}

/// Per-source receive assembly. RC ordering per QP delivers the group's
/// segments in post order (header first, then payload).
struct A2aRecv {
    consumed: u64,
    /// the next expected segment index (mirrors the sender's counter)
    next_idx: u64,
    pending: Option<A2aPending>,
}

struct A2aPending {
    payload_segs: u32,
    frame: Vec<u8>,
    filled: usize,
    segs_done: u64,
}

/// imm tag base for A2A segments: per (link, direction) monotone counters,
/// disjoint from the ring's tag space and fail-loud bounded.
pub const A2A_TAG_BASE: u64 = 1 << 23;

/// A2A group header segment (one stage slot): [payload_segs u32]
/// [magic u32][frame_bytes u64][resv u64], LE.
const A2A_HDR_BYTES: usize = 24;
const A2A_HDR_MAGIC: u32 = 0xA2A2_0291;


/// ROUND 33 — the wire buffer's memory. `Vec` is the classic (CPU-only)
/// backing; `Pages` is the page-aligned allocation the COMPOSITE registers
/// (reg_mr first, then cuMemHostRegister(DEVICEMAP) — the order-matters
/// protocol, see `composite`). Both deref to `[T]`; the wire body is
/// backing-agnostic.
enum Backing<T: Copy> {
    Vec(Vec<T>),
    Pages {
        ptr: *mut T,
        len: usize,
        layout: std::alloc::Layout,
    },
}

impl<T: Copy> std::ops::Deref for Backing<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        match self {
            Backing::Vec(v) => v,
            Backing::Pages { ptr, len, .. } => unsafe {
                std::slice::from_raw_parts(*ptr, *len)
            },
        }
    }
}

impl<T: Copy> std::ops::DerefMut for Backing<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        match self {
            Backing::Vec(v) => v,
            Backing::Pages { ptr, len, .. } => unsafe {
                std::slice::from_raw_parts_mut(*ptr, *len)
            },
        }
    }
}

impl<T: Copy> Backing<T> {
    fn addr(&self) -> u64 {
        match self {
            Backing::Vec(v) => v.as_ptr() as u64,
            Backing::Pages { ptr, .. } => *ptr as u64,
        }
    }
    fn to_vec(&self) -> Vec<T> {
        <Self as std::ops::Deref>::deref(self).to_vec()
    }
}

impl<T: Copy> Drop for Backing<T> {
    fn drop(&mut self) {
        if let Backing::Pages { ptr, layout, .. } = self {
            // unregister BEFORE free — CUDA keeps a VMA mapping alive
            // otherwise (and a freed-then-reused range would be stale-
            // mapped into the device VA space).
            crate::composite::host_unregister(*ptr as *mut u8);
            unsafe { std::alloc::dealloc(*ptr as *mut u8, *layout) };
        }
    }
}

/// ROUND 33 — page-aligned allocation for the composite backing
/// (cuMemHostRegister requires page-aligned base pointers). The classic
/// (CPU-only) path keeps the plain Vec.
fn page_backing<T: Copy>(len: usize, composite: bool) -> Backing<T> {
    if !composite {
        return Backing::Vec(vec![unsafe { std::mem::zeroed::<T>() }; len]);
    }
    let total = len * std::mem::size_of::<T>();
    let padded = total.max(1).next_multiple_of(4096);
    let layout = std::alloc::Layout::from_size_align(padded, 4096)
        .expect("wire buffer layout");
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    assert!(!ptr.is_null(), "composite wire buffer alloc failed ({padded} B)");
    Backing::Pages { ptr: ptr as *mut T, len, layout }
}

struct Buf<T: Copy> {
    v: Backing<T>,
    lkey: u32,
    /// composite dev ptr (0 = CPU-only backing — kernels must NOT touch).
    dev: u64,
}

impl<T: Copy> Buf<T> {
    fn addr(&self) -> u64 {
        self.v.addr()
    }
    /// ROUND 34 — the kernel-facing dev VA `off` bytes into the buffer
    /// (0 when CPU-only backing; host-registered memory maps linearly).
    fn dev_at(&self, off: usize) -> u64 {
        if self.dev == 0 {
            0
        } else {
            self.dev + off as u64
        }
    }
}

/// ROUND 33 — the composite late registration (reg_mr already ran at the
/// call site): make the buffer's pages device-accessible and record the
/// kernel-facing device pointer. Errors degrade to CPU-only, never fatal.
fn composite_late<T: Copy>(buf: &mut Buf<T>, composite: bool) {
    if !composite {
        return;
    }
    match crate::composite::host_register_late(buf.addr() as *mut u8, buf.v.len() * std::mem::size_of::<T>()) {
        Ok(dp) => buf.dev = dp,
        Err(e) => eprintln!(
            "uverbs wire: composite registration failed ({e}) — CPU-only buffer"
        ),
    }
}

/// The RingWire over uverbs. Structure mirrors [`crate::nixl::NixlWire`]
/// minus the NIXL machinery.
///
/// SAFETY: one thread at a time (the RingAllReduce bridge serializes
/// collectives behind its Mutex; the gate/bench binaries are
/// single-threaded per rank process) — the NixlWire::Send precedent.
pub struct UvWire {
    rank: u32,
    slot_elems: usize,
    /// The open device contexts (fd + PD + UAR maps) — never read after
    /// bind, but DROPPING them would close the uverbs fd and tear the QPs
    /// down; they live as long as the wire (RAII, the UvContext::Send
    /// precedent).
    _ctx_s: UvContext,
    _ctx_p: Option<UvContext>,
    /// my succ-facing QP: sends data; single-link mode: also acks + recvs.
    sq: UvQp,
    /// the succ link's completion queue.
    cqs: UvCq,
    /// my pred-facing QP (acks out, imm data in); None = single-link.
    pq: Option<UvQp>,
    /// the pred link's completion queue; None = single-link.
    cqp: Option<UvCq>,
    data: Buf<f32>,
    stage: Buf<f32>,
    /// written by the successor's plain ack writes; read volatile.
    ack_word: Buf<u64>,
    /// source words for my ack writes (pooled, completion-gated); also the
    /// RWQE sink (never DMA'd by RDMA writes, but a real lkey is required —
    /// garbage lkeys make the responder NAK, the spike's silent-hang class).
    ack_pool: Buf<u64>,
    ack_busy: [bool; ACK_SLOTS],
    ack_cursor: usize,
    ack_last_posted: u64,
    succ: Peer,
    pred: Peer,
    /// in-flight DATA posts (the driver's MAX_OUTSTANDING accounting).
    outstanding: usize,
    /// decoded, not-yet-delivered arrival tags.
    arrivals: std::collections::VecDeque<u64>,
    /// round 29: the all-to-all machinery (None on ring-only binds).
    a2a: Option<A2aState>,
    /// ROUND 34 — the send-path copy inventory: (posts, bytes) per arm
    /// (zcp = frames written straight into the send slots; copy = frames
    /// materialized + memcpy'd, the pre-round-34 path / the
    /// TEMPURA_NO_ZCP_A2A bisect arm).
    zcp_posts: u64,
    zcp_bytes: u64,
    copy_posts: u64,
    copy_bytes: u64,
}

unsafe impl Send for UvWire {}

impl crate::alltoall::A2aWire for UvWire {
    fn post(&mut self, dst: u32, frame: &[u8], _meta: u64) -> Result<(), A2aError> {
        self.a2a_post_frame(dst, frame).map_err(|e| A2aError(e.to_string()))
    }
    fn post_direct(
        &mut self,
        dst: u32,
        meta: u64,
        frame_len: usize,
        fill: &mut dyn FnMut(&mut crate::alltoall::FrameWriter) -> Result<(), A2aError>,
    ) -> Result<bool, A2aError> {
        let _ = meta; // the tag space is per-flow counters, not round metas
        self.a2a_post_direct(dst, frame_len, fill)
            .map_err(|e| A2aError(e.to_string()))
    }
    fn poll(&mut self) -> Result<Option<crate::alltoall::A2aMsg>, A2aError> {
        self.harvest().map_err(|e| A2aError(e.to_string()))?;
        self.a2a_post_reports().map_err(|e| A2aError(e.to_string()))?;
        Ok(self.a2a.as_mut().and_then(|s| s.ready.pop_front()))
    }

    fn stall_hint(&mut self, _spins: u64) {
        if std::env::var_os("TEMPURA_A2A_DBG").is_none() {
            return;
        }
        thread_local! {
            static N: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        }
        let n = N.with(|c| {
            c.set(c.get() + 1);
            c.get()
        });
        // every ~2^24 spins (~a few seconds): the full wire state
        if n & ((1 << 24) - 1) != 0 {
            return;
        }
        let (nf, nr, cf, cr, rp, rs, out, rbs, rbp, rlp, rls, rdy, pend) = {
            let Some(st) = self.a2a.as_ref() else { return };
            (
                st.next_seg_fwd,
                st.next_seg_rev,
                unsafe { std::ptr::read_volatile(&st.csm_fwd.v[0]) },
                unsafe { std::ptr::read_volatile(&st.csm_rev.v[0]) },
                st.recv_pred.consumed,
                st.recv_succ.consumed,
                self.outstanding,
                st.rep_busy_sq.iter().filter(|b| **b).count(),
                st.rep_busy_pq.iter().filter(|b| **b).count(),
                st.rep_last_to_pred,
                st.rep_last_to_succ,
                st.ready.len(),
                st.recv_pred.pending.is_some() as usize + st.recv_succ.pending.is_some() as usize,
            )
        };
        eprintln!(
            "STALL r{} in-post: next_seg fwd {nf} rev {nr} | peer csm fwd {cf} rev {cr} | consumed pred {rp} succ {rs} (mid-frame {pend}) | outstanding {out} | rep busy sq {rbs} pq {rbp} last pred {rlp} succ {rls} | ready {rdy}",
            self.rank
        );
    }
    fn outstanding(&self) -> usize {
        self.outstanding
    }
    fn poll_completion(&mut self) -> Result<bool, A2aError> {
        let any = self.harvest().map_err(|e| A2aError(e.to_string()))?;
        self.a2a_post_reports().map_err(|e| A2aError(e.to_string()))?;
        Ok(any)
    }
    fn flush_grace(&mut self, ms: u64) -> Result<(), A2aError> {
        let deadline =
            std::time::Instant::now() + std::time::Duration::from_millis(ms);
        loop {
            self.harvest().map_err(|e| A2aError(e.to_string()))?;
            self.a2a_post_reports().map_err(|e| A2aError(e.to_string()))?;
            let rep_busy = self.a2a.as_ref().map_or(false, |s| {
                s.rep_busy_sq.iter().any(|b| *b) || s.rep_busy_pq.iter().any(|b| *b)
            });
            let busy = self.outstanding > 0 || self.ack_busy.iter().any(|b| *b) || rep_busy;
            if !busy {
                self.harvest().map_err(|e| A2aError(e.to_string()))?;
                let rep_busy = self.a2a.as_ref().map_or(false, |s| {
                    s.rep_busy_sq.iter().any(|b| *b) || s.rep_busy_pq.iter().any(|b| *b)
                });
                if !(self.outstanding > 0 || self.ack_busy.iter().any(|b| *b) || rep_busy) {
                    return Ok(());
                }
            }
            if std::time::Instant::now() >= deadline {
                return Ok(());
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}

/// ROUND 34 — the streaming slot supplier for the zero-copy direct
/// post: ONE slot at a time, gated before exposure, posted as it fills —
/// the copy arm's exact backpressure discipline, with the caller's
/// writes landing straight in the send-slot pages.
struct A2aDirectStream<'w> {
    wire: &'w mut UvWire,
    fwd: bool,
    target_addr: u64,
    target_rkey: u32,
    /// the frame's first segment index (seg 0 = the wire header).
    base: u64,
    /// the payload seg currently exposed (1-based).
    k: u64,
    total: u64,
}

impl<'w> A2aDirectStream<'w> {
    /// Gate slot k for writing (see UvWire::a2a_gate). Only called while
    /// the slot exists (FrameWriter pulls lazily, mid-frame).
    fn gate(&mut self) -> Result<(), crate::alltoall::A2aError> {
        self.wire
            .a2a_gate(self.fwd, self.base + self.k + 1)
            .map_err(|e| crate::alltoall::A2aError(e.to_string()))
    }
}

impl crate::alltoall::SendSlotStream for A2aDirectStream<'_> {
    fn current(&mut self) -> Result<crate::alltoall::SendSeg, crate::alltoall::A2aError> {
        self.gate()?;
        let st = self.wire.a2a.as_ref().unwrap();
        let slot = ((self.base + self.k) % st.slots as u64) as usize * st.seg_bytes;
        let buf = if self.fwd { &st.send_fwd } else { &st.send_rev };
        Ok(crate::alltoall::SendSeg {
            host: (buf.addr() + slot as u64) as *mut u8,
            dev: buf.dev_at(slot),
            len: st.seg_bytes,
        })
    }
    fn advance(&mut self, written: usize) -> Result<(), crate::alltoall::A2aError> {
        self.wire
            .a2a_post_slot(self.fwd, self.base + self.k, written as u32, self.target_addr, self.target_rkey)
            .map_err(|e| crate::alltoall::A2aError(e.to_string()))?;
        self.k += 1;
        debug_assert!(self.k < self.total, "advance past the frame's last seg");
        Ok(())
    }
    fn finish(&mut self, pending: usize) -> Result<(), crate::alltoall::A2aError> {
        if pending > 0 {
            self.wire
                .a2a_post_slot(self.fwd, self.base + self.k, pending as u32, self.target_addr, self.target_rkey)
                .map_err(|e| crate::alltoall::A2aError(e.to_string()))?;
        }
        Ok(())
    }
}

/// ROUND 34 — a SMALL frame's send-slot reservation (the kernel-writer
/// surface): all of the frame's payload slots gated upfront and exposed
/// with BOTH accessors (host VA + composite dev VA — an SM kernel can
/// be the writer, fenced by `cuStreamSynchronize` before
/// [`UvWire::a2a_post_reserved`], the COH-R protocol). Constraints
/// (larger frames must stream via the [`crate::alltoall::A2aWire::post_direct`]
/// cursor, which posts each slot as it fills): total segments <= the
/// slot ring, and outstanding + total <= MAX_OUTSTANDING at reserve
/// time (single-threaded wire v1: no intervening posts between reserve
/// and post).
pub struct A2aReserved {
    fwd: bool,
    base: u64,
    total: u64,
    seg_bytes: usize,
    frame_len: usize,
    target_addr: u64,
    target_rkey: u32,
}

/// ROUND 33 — the wire buffers' kernel-facing device pointers (all zero
/// when the composite is off/failed). Kernels must use THESE, never the
/// host VAs. `a2a_*` are the a2a I/O pairs; `ring_bytes` is each a2a
/// buffer's byte length (0 when the bind is ring-only).
#[derive(Clone, Copy, Debug, Default)]
pub struct CompositePtrs {
    pub data: u64,
    pub stage: u64,
    pub stage_bytes: usize,
    pub a2a_stage_fwd: u64,
    pub a2a_stage_rev: u64,
    pub a2a_send_fwd: u64,
    pub a2a_send_rev: u64,
    pub ring_bytes: usize,
    /// true iff every requested buffer carries a live dev ptr.
    pub enabled: bool,
}

impl UvWire {
    /// The composite map — SM-facing access to the SAME pages the NIC
    /// DMAs into (COH-F) and reads from (COH-R). `None` when the
    /// composite is off or any collective I/O buffer failed to register.
    pub fn composite_ptrs(&self) -> Option<CompositePtrs> {
        let enabled = self.data.dev != 0 && self.stage.dev != 0;
        if !enabled {
            return None;
        }
        let mut p = CompositePtrs {
            data: self.data.dev,
            stage: self.stage.dev,
            stage_bytes: self.stage.v.len() * 4,
            enabled: true,
            ..Default::default()
        };
        if let Some(st) = &self.a2a {
            // The a2a pairs only composite when the whole bind did.
            let ok = st.stage_fwd.dev != 0
                && st.stage_rev.dev != 0
                && st.send_fwd.dev != 0
                && st.send_rev.dev != 0;
            if !ok {
                return None;
            }
            p.a2a_stage_fwd = st.stage_fwd.dev;
            p.a2a_stage_rev = st.stage_rev.dev;
            p.a2a_send_fwd = st.send_fwd.dev;
            p.a2a_send_rev = st.send_rev.dev;
            p.ring_bytes = st.stage_fwd.v.len();
        }
        Some(p)
    }

    /// ROUND 34 — the a2a send-path copy inventory: ((zcp_posts,
    /// zcp_bytes), (copy_posts, copy_bytes)) — the crossings-eliminated
    /// measurement (ep_gate prints it).
    pub fn a2a_zcp_stats(&self) -> ((u64, u64), (u64, u64)) {
        ((self.zcp_posts, self.zcp_bytes), (self.copy_posts, self.copy_bytes))
    }

    /// ROUND 34 — reserve a SMALL frame's send slots upfront (see
    /// [`A2aReserved`]): gates the WHOLE frame's slots (the strictest
    /// gate — the last segment's), checks outstanding headroom, and
    /// returns the reservation. The caller then writes the frame bytes
    /// ([FRAME_HEAD header][ids][rows], `frame_len` total) into
    /// [`a2a_reserved_segs`]' views — CPU via `host`, or an SM kernel
    /// via `dev` (fence with `cuStreamSynchronize` before posting) —
    /// and calls [`a2a_post_reserved`]. No wire traffic happens between
    /// reserve and post (single-threaded wire v1).
    pub fn a2a_reserve_send(&mut self, dst: u32, frame_len: usize) -> Result<A2aReserved, RingError> {
        if std::env::var_os("TEMPURA_NO_ZCP_A2A").is_some() {
            return Err(RingError("a2a_reserve_send: TEMPURA_NO_ZCP_A2A=1 (the bisect)".into()));
        }
        let st = self.a2a.as_ref().ok_or(RingError("a2a_reserve_send: ring-only bind".into()))?;
        let (world, rank) = (st.world, self.rank);
        let succ = crate::schedule::successor(rank, world);
        let pred = crate::schedule::predecessor(rank, world);
        if dst >= world || dst == rank {
            return Err(RingError(format!(
                "a2a reserve: invalid dst {dst} (rank {rank}, world {world})"
            )));
        }
        if dst != succ && dst != pred {
            return Err(RingError(format!(
                "a2a reserve: dst {dst} is not a ring neighbor (world {world})"
            )));
        }
        let single = self.single_link();
        let fwd = single || dst == succ;
        let (target_addr, target_rkey) = {
            let st = self.a2a.as_ref().unwrap();
            if fwd {
                (st.succ_stage_addr, st.succ_stage_rkey)
            } else {
                (st.pred_stage_addr, st.pred_stage_rkey)
            }
        };
        let seg_bytes;
        let slots;
        let total;
        let base;
        {
            let st = self.a2a.as_ref().unwrap();
            seg_bytes = st.seg_bytes;
            slots = st.slots as u64;
            let payload_segs = frame_len.div_ceil(seg_bytes);
            total = payload_segs as u64 + 1;
            if total > slots {
                return Err(RingError(format!(
                    "a2a reserve: frame needs {total} slots > ring {slots} — stream it via post_direct"
                )));
            }
            if self.outstanding + total as usize > MAX_OUTSTANDING {
                return Err(RingError(
                    "a2a reserve: MAX_OUTSTANDING headroom — stream it via post_direct".into(),
                ));
            }
            let b = if fwd { st.next_seg_fwd } else { st.next_seg_rev };
            if b + total >= 1 << 23 {
                return Err(RingError(
                    "a2a reserve: per-link tag space exhausted (2^23 segments) — the v0 limit".into(),
                ));
            }
            base = b;
        }
        // gate ALL slots upfront (the strictest = the last)
        self.a2a_gate(fwd, base + total)?;
        Ok(A2aReserved { fwd, base, total, seg_bytes, frame_len, target_addr, target_rkey })
    }

    /// The reserved frame's PAYLOAD slot views (host VA + composite dev
    /// VA each) — the write targets. Slot j (0-based over the payload)
    /// covers frame bytes [j*seg_bytes .. min((j+1)*seg_bytes,
    /// frame_len)); the 24-B wire header seg is written by
    /// [`a2a_post_reserved`], not the caller.
    pub fn a2a_reserved_segs(&self, r: &A2aReserved) -> Vec<crate::alltoall::SendSeg> {
        let st = self.a2a.as_ref().expect("a2a bind");
        let buf = if r.fwd { &st.send_fwd } else { &st.send_rev };
        let slots = st.slots as u64;
        (1..r.total)
            .map(|k| {
                let slot = ((r.base + k) % slots) as usize * st.seg_bytes;
                crate::alltoall::SendSeg {
                    host: (buf.addr() + slot as u64) as *mut u8,
                    dev: buf.dev_at(slot),
                    len: r.seg_bytes,
                }
            })
            .collect()
    }

    /// Post a reserved frame: writes + posts the 24-B wire header seg,
    /// then posts each payload slot AS WRITTEN by the caller (byte
    /// lengths per the frame layout — identical wire protocol to the
    /// copy arm).
    pub fn a2a_post_reserved(&mut self, r: A2aReserved) -> Result<(), RingError> {
        let payload_segs = r.frame_len.div_ceil(r.seg_bytes) as u64;
        debug_assert_eq!(payload_segs + 1, r.total);
        let mut hdr = [0u8; A2A_HDR_BYTES];
        hdr[0..4].copy_from_slice(&(payload_segs as u32).to_le_bytes());
        hdr[4..8].copy_from_slice(&A2A_HDR_MAGIC.to_le_bytes());
        hdr[8..16].copy_from_slice(&(r.frame_len as u64).to_le_bytes());
        {
            let st = self.a2a.as_mut().unwrap();
            let slots = st.slots as u64;
            let slot = (r.base % slots) as usize * st.seg_bytes;
            let buf = if r.fwd { &mut st.send_fwd } else { &mut st.send_rev };
            buf.v[slot..slot + A2A_HDR_BYTES].copy_from_slice(&hdr);
        }
        self.a2a_post_slot(r.fwd, r.base, A2A_HDR_BYTES as u32, r.target_addr, r.target_rkey)?;
        for k in 1..r.total {
            let off = (k as usize - 1) * r.seg_bytes;
            let len = r.seg_bytes.min(r.frame_len - off);
            self.a2a_post_slot(r.fwd, r.base + k, len as u32, r.target_addr, r.target_rkey)?;
        }
        {
            let st = self.a2a.as_mut().unwrap();
            if r.fwd {
                st.next_seg_fwd += r.total;
            } else {
                st.next_seg_rev += r.total;
            }
        }
        self.zcp_posts += 1;
        self.zcp_bytes += r.frame_len as u64;
        Ok(())
    }

    /// Build the contexts/QPs/MRs, bootstrap, wire the QPs. Mirrors
    /// [`crate::nixl::NixlWire::bind`] over the uverbs primitives.
    pub fn bind(cfg: &RingConfig, coord: &str) -> Result<UvWire, RingError> {
        Self::bind_inner(cfg, None, coord)
    }

    /// Round 29: the full wire + the A2A machinery (the ring stays usable —
    /// the two protocols share the QP pairs with disjoint tag spaces).
    pub fn bind_a2a(
        cfg: &RingConfig,
        a2a: &crate::alltoall::A2aConfig,
        coord: &str,
    ) -> Result<UvWire, RingError> {
        a2a.validate();
        if a2a.rank != cfg.rank || a2a.world != cfg.world {
            return Err(RingError(
                "uverbs a2a: rank/world disagree with the ring config".into(),
            ));
        }
        if a2a.slots < 2 {
            return Err(RingError("uverbs a2a: slots must be >= 2".into()));
        }
        if a2a.seg_bytes > MAX_POST_BYTES {
            return Err(RingError(format!(
                "uverbs a2a: seg_bytes {} > MAX_POST_BYTES {MAX_POST_BYTES}",
                a2a.seg_bytes
            )));
        }
        Self::bind_inner(cfg, Some(a2a), coord)
    }

    fn bind_inner(
        cfg: &RingConfig,
        a2a: Option<&crate::alltoall::A2aConfig>,
        coord: &str,
    ) -> Result<UvWire, RingError> {
        cfg.validate();
        if cfg.world == 1 {
            return Err(RingError("uverbs wire: world=1 needs no wire".into()));
        }
        let slot_elems = max_seg_elems(cfg);
        assert!(slot_elems >= 1, "empty stage slots");
        // The R1/R2 envelope: a single segment must fit ONE post (splits
        // happen at segment boundaries; a segment is the smallest
        // receiver-side fold unit — two imm tags for one fold would be a
        // protocol violation).
        if slot_elems * 4 > MAX_POST_BYTES {
            return Err(RingError(format!(
                "uverbs wire: seg size {} B > MAX_POST_BYTES {MAX_POST_BYTES} — chunk \
                 smaller (the wire's v0 envelope)",
                slot_elems * 4
            )));
        }

        let succ_dev = std::env::var("TEMPURA_RING_SUCC_DEV")
            .ok()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "mlx5_0".into());
        let pred_dev = std::env::var("TEMPURA_RING_PRED_DEV")
            .ok()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| succ_dev.clone());
        let succ_rank = successor(cfg.rank, cfg.world);
        let pred_rank = predecessor(cfg.rank, cfg.world);
        let single_link = succ_rank == pred_rank;

        // ---- succ link ----
        let cs = UvContext::open(&succ_dev)?;
        // (initial values are dummies overwritten in the block; sgid_s's
        // final value transfers into sgid_p/pred_gid/mtu_p for two-link
        // wires' defaults)
        #[allow(unused_assignments)]
        let (mut sgid_s, mut succ_gid, mut mtu_s) = (0u8, [0u8; 16], 5u8);
        {
            let port = cs.query_port(PORT_NUM)?;
            let (gi, gid) = cs.pick_gid(PORT_NUM, port.gid_tbl_len)?;
            sgid_s = gi as u8;
            succ_gid = gid;
            mtu_s = port.active_mtu;
        }
        let cqs = cs.create_cq(CQ_ENTRIES, None, 0)?;
        let a2a_on = a2a.is_some();
        let mut sq = UvQp::create(
            &cs,
            &cqs,
            SQ_DEPTH,
            if single_link || a2a_on { RQ_DEPTH } else { 0 },
        )?;
        sq.to_init(&cs, PORT_NUM)?;

        // ---- pred link (two-link wires only) ----
        let (mut cp, mut pq, mut cqp, mut sgid_p, mut pred_gid, mut mtu_p) =
            (None, None, None, sgid_s, succ_gid, mtu_s);
        if !single_link {
            let cp_ = UvContext::open(&pred_dev)?;
            let port = cp_.query_port(PORT_NUM)?;
            let (gi, gid) = cp_.pick_gid(PORT_NUM, port.gid_tbl_len)?;
            sgid_p = gi as u8;
            pred_gid = gid;
            mtu_p = port.active_mtu;
            let cqp_ = cp_.create_cq(CQ_ENTRIES, None, 0)?;
            let mut pq_ = UvQp::create(&cp_, &cqp_, SQ_DEPTH, RQ_DEPTH)?;
            pq_.to_init(&cp_, PORT_NUM)?;
            cp = Some(cp_);
            pq = Some(pq_);
            cqp = Some(cqp_);
        }

        // ---- MRs (rkeys validate at the RESIDING side, per-PD) ----
        //  - data: local source of my succ-QP sends (cs lkey) AND remote
        //    target of my predecessor's AG writes (rkey valid at my pred
        //    QP = the cp registration on two-link wires; identity at N=2).
        //  - stage: remote target of my predecessor's RS writes (cp).
        //  - ack_word: remote target of my successor's ack writes (cs).
        //  - ack_pool: local source of my ack sends (cp).
        let rr = |ptr: *mut u8, len: usize, ctx: &UvContext| -> Result<(u32, u32), RingError> {
            let (_h, l, r) = ctx.reg_mr(
                ptr,
                len,
                crate::uverbs::ACCESS_LOCAL_WRITE | crate::uverbs::ACCESS_REMOTE_WRITE,
            )?;
            Ok((l, r))
        };
        // All buffers are allocated at their FINAL addresses before any
        // registration (a registered Vec must never move). ROUND 33: when
        // TEMPURA_WIRE_COMPOSITE=1 the collective I/O buffers (ring
        // data/stage + the a2a stage/send pairs) are page-aligned and —
        // AFTER reg_mr below — cuMemHostRegister(DEVICEMAP)'d: the wire
        // protocol is UNCHANGED, the allocation is the delta; the peer's
        // RDMA lands in memory the SMs read coherently (the round-32
        // composite protocol; `composite` module).
        let composite = std::env::var("TEMPURA_WIRE_COMPOSITE").as_deref() == Ok("1")
            && crate::composite::cuda_available();
        let mut data = Buf { v: page_backing(cfg.elems, composite), lkey: 0, dev: 0 };
        let mut stage = Buf { v: page_backing(cfg.slots * slot_elems, composite), lkey: 0, dev: 0 };
        let mut ack_word = Buf { v: Backing::Vec(vec![0u64; 1]), lkey: 0, dev: 0 };
        let mut ack_pool = Buf { v: Backing::Vec(vec![0u64; ACK_SLOTS]), lkey: 0, dev: 0 };
        let rkey_data_p;
        let rkey_stage;
        let rkey_ack;
        let mut a2a_rkey_stage_fwd = 0u32;
        let mut a2a_rkey_stage_rev = 0u32;
        let mut a2a_rkey_csm_fwd = 0u32;
        let mut a2a_rkey_csm_rev = 0u32;
        {
            let (l, r_s) = rr(data.v.as_ptr() as *mut u8, cfg.elems * 4, &cs)?;
            data.lkey = l;
            // The rkey my record advertises for MY data MR (my predecessor
            // writes it at my pred QP): the cp registration's rkey on
            // two-link wires; the same cs registration at N=2.
            rkey_data_p = match &cp {
                Some(cp) => rr(data.v.as_ptr() as *mut u8, cfg.elems * 4, cp)?.1,
                None => r_s,
            };
            {
                let ctx = cp.as_ref().unwrap_or(&cs);
                let (l, r) = rr(
                    stage.v.as_ptr() as *mut u8,
                    cfg.slots * slot_elems * 4,
                    ctx,
                )?;
                stage.lkey = l;
                rkey_stage = r;
            }
            let (l, r) = rr(ack_word.v.as_ptr() as *mut u8, 8, &cs)?;
            ack_word.lkey = l;
            rkey_ack = r;
            {
                let ctx = cp.as_ref().unwrap_or(&cs);
                let (l, _r) = rr(ack_pool.v.as_ptr() as *mut u8, ACK_SLOTS * 8, ctx)?;
                ack_pool.lkey = l;
            }
            // ROUND 33: the composite late registration — reg_mr has run
            // on every collective I/O buffer above; now make the SAME
            // pages device-accessible (the order-matters protocol).
            composite_late(&mut data, composite);
            composite_late(&mut stage, composite);
        }

        // ---- a2a buffers (round 29; ring-only binds skip the block) ----
        let mut a2a_state: Option<A2aState> = None;
        if let Some(ac) = a2a {
            let ring_bytes = ac.slots * ac.seg_bytes;
            // single-link wires register everything on cs; ROUND 33: the
            // stage/send pairs ride the composite (kernels touch them —
            // the peer's RDMA lands in SM-readable memory), the tiny
            // control cells stay plain.
            let mk = |n: usize| Buf { v: page_backing(n, composite), lkey: 0, dev: 0 };
            let mut stage_fwd = mk(ring_bytes);
            let mut stage_rev = mk(ring_bytes);
            let mut csm_fwd = Buf { v: Backing::Vec(vec![0u64; 1]), lkey: 0, dev: 0 };
            let mut csm_rev = Buf { v: Backing::Vec(vec![0u64; 1]), lkey: 0, dev: 0 };
            let mut send_fwd = mk(ring_bytes);
            let mut send_rev = mk(ring_bytes);
            let mut rep_pool_sq = Buf { v: Backing::Vec(vec![0u64; ACK_SLOTS]), lkey: 0, dev: 0 };
            let mut rep_pool_pq = Buf { v: Backing::Vec(vec![0u64; ACK_SLOTS]), lkey: 0, dev: 0 };
            // register: per the endpoint map in A2aState's doc —
            // stage_fwd/csm_rev/rep_pool_pq/send_rev on cp; stage_rev/
            // csm_fwd/rep_pool_sq/send_fwd on cs.
            {
                let ctx = cp.as_ref().unwrap_or(&cs);
                let (l, r) = rr(stage_fwd.v.as_ptr() as *mut u8, ring_bytes, ctx)?;
                stage_fwd.lkey = l;
                a2a_rkey_stage_fwd = r;
                let (l, r) = rr(csm_rev.v.as_ptr() as *mut u8, 8, ctx)?;
                csm_rev.lkey = l;
                a2a_rkey_csm_rev = r;
                let (l, _r) = rr(rep_pool_pq.v.as_ptr() as *mut u8, ACK_SLOTS * 8, ctx)?;
                rep_pool_pq.lkey = l;
                let (l, _r) = rr(send_rev.v.as_ptr() as *mut u8, ring_bytes, ctx)?;
                send_rev.lkey = l;
            }
            {
                let (l, r) = rr(stage_rev.v.as_ptr() as *mut u8, ring_bytes, &cs)?;
                stage_rev.lkey = l;
                a2a_rkey_stage_rev = r;
                let (l, r) = rr(csm_fwd.v.as_ptr() as *mut u8, 8, &cs)?;
                csm_fwd.lkey = l;
                a2a_rkey_csm_fwd = r;
                let (l, _r) = rr(rep_pool_sq.v.as_ptr() as *mut u8, ACK_SLOTS * 8, &cs)?;
                rep_pool_sq.lkey = l;
                let (l, _r) = rr(send_fwd.v.as_ptr() as *mut u8, ring_bytes, &cs)?;
                send_fwd.lkey = l;
            }
            // ROUND 33: composite late registration on the a2a I/O pairs.
            composite_late(&mut stage_fwd, composite);
            composite_late(&mut stage_rev, composite);
            composite_late(&mut send_fwd, composite);
            composite_late(&mut send_rev, composite);
            a2a_state = Some(A2aState {
                seg_bytes: ac.seg_bytes,
                slots: ac.slots,
                world: cfg.world,
                stage_fwd,
                stage_rev,
                csm_fwd,
                csm_rev,
                send_fwd,
                send_rev,
                rep_pool_sq,
                rep_pool_pq,
                rep_busy_sq: [false; ACK_SLOTS],
                rep_busy_pq: [false; ACK_SLOTS],
                rep_last_to_pred: 0,
                rep_last_to_succ: 0,
                succ_stage_addr: u64::MAX,
                succ_stage_rkey: 0,
                succ_csm_rev_addr: u64::MAX,
                succ_csm_rev_rkey: 0,
                pred_stage_addr: u64::MAX,
                pred_stage_rkey: 0,
                pred_csm_fwd_addr: u64::MAX,
                pred_csm_fwd_rkey: 0,
                next_seg_fwd: 0,
                next_seg_rev: 0,
                recv_pred: A2aRecv { consumed: 0, next_idx: 0, pending: None },
                recv_succ: A2aRecv { consumed: 0, next_idx: 0, pending: None },
                ready: Default::default(),
            });
        }

        // ---- records (`md` = pred-facing, `md_p` = succ-facing) ----
        let rec_pred = Record {
            qpn: pq.as_ref().map_or(sq.qpn, |p| p.qpn),
            gid_idx: sgid_p as u32,
            rkey_data: rkey_data_p,
            rkey_stage,
            rkey_ack,
            rkey_a2a_stage_fwd: a2a_rkey_stage_fwd,
            rkey_a2a_stage_rev: a2a_rkey_stage_rev,
            rkey_ack_a2a_fwd: a2a_rkey_csm_fwd,
            rkey_ack_a2a_rev: a2a_rkey_csm_rev,
            gid: pred_gid,
        };
        let rec_succ = Record {
            qpn: sq.qpn,
            gid_idx: sgid_s as u32,
            rkey_data: rkey_data_p,
            rkey_stage,
            rkey_ack,
            rkey_a2a_stage_fwd: a2a_rkey_stage_fwd,
            rkey_a2a_stage_rev: a2a_rkey_stage_rev,
            rkey_ack_a2a_fwd: a2a_rkey_csm_fwd,
            rkey_ack_a2a_rev: a2a_rkey_csm_rev,
            gid: succ_gid,
        };
        let mine = RankEntry {
            rank: cfg.rank,
            world: cfg.world,
            elems: cfg.elems as u64,
            seg_elems: cfg.seg_elems as u32,
            slots: cfg.slots as u32,
            md: encode_record(&rec_pred),
            md_p: encode_record(&rec_succ),
            data_addr: data.addr(),
            stage_addr: stage.addr(),
            ack_addr: ack_word.addr(),
            a2a_stage_fwd_addr: a2a_state.as_ref().map_or(0, |s| s.stage_fwd.addr()),
            a2a_stage_rev_addr: a2a_state.as_ref().map_or(0, |s| s.stage_rev.addr()),
            ack_a2a_fwd_addr: a2a_state.as_ref().map_or(0, |s| s.csm_fwd.addr()),
            ack_a2a_rev_addr: a2a_state.as_ref().map_or(0, |s| s.csm_rev.addr()),
        };
        let entries =
            bootstrap::client(coord, &mine).map_err(|e| RingError(format!("bootstrap: {e}")))?;
        if entries.len() != cfg.world as usize {
            return Err(RingError(format!(
                "bootstrap returned {} entries for world {}",
                entries.len(),
                cfg.world
            )));
        }
        let find = |r: u32| -> Result<&RankEntry, RingError> {
            entries
                .iter()
                .find(|e| e.rank == r)
                .ok_or_else(|| RingError(format!("bootstrap missing rank {}", r)))
        };
        let succ_e = find(succ_rank)?;
        // I am succ's PREDECESSOR: I load their `md` (their pred-facing
        // QP + gid; the rkeys their pred-side context registered).
        let s_rec = decode_record(&succ_e.md)?;
        let succ = Peer {
            qpn: s_rec.qpn,
            rkey_data: s_rec.rkey_data,
            rkey_stage: s_rec.rkey_stage,
            rkey_ack: s_rec.rkey_ack,
            data_addr: succ_e.data_addr,
            stage_addr: succ_e.stage_addr,
            ack_addr: succ_e.ack_addr,
        };
        if let (Some(st), Some(_)) = (&mut a2a_state, a2a) {
            // MY SQ a2a posts (dst = succ) target succ's stage_fwd (its
            // cp-side region, advertised in its `md`); I report ITS rev-flow
            // consumption into its csm_rev (its cp side, also from `md`).
            if s_rec.rkey_a2a_stage_fwd == 0 || s_rec.rkey_ack_a2a_rev == 0 {
                return Err(RingError(format!(
                    "rank {}: successor {} is ring-only — a2a needs matched binds",
                    cfg.rank, succ_rank
                )));
            }
            if succ_e.a2a_stage_fwd_addr == 0 || succ_e.ack_a2a_rev_addr == 0 {
                return Err(RingError(
                    "rank {}: successor a2a addrs missing (version skew?)".into(),
                ));
            }
            st.succ_stage_addr = succ_e.a2a_stage_fwd_addr;
            st.succ_stage_rkey = s_rec.rkey_a2a_stage_fwd;
            st.succ_csm_rev_addr = succ_e.ack_a2a_rev_addr;
            st.succ_csm_rev_rkey = s_rec.rkey_ack_a2a_rev;
            if single_link {
                // ONE QP: the peer's only send flow is its fwd flow, so my
                // consumption reports target ITS csm_fwd word (advertised in
                // its `md_p`, posted via my sq).
                let rec_sp = decode_record(&succ_e.md_p)?;
                if rec_sp.rkey_ack_a2a_fwd == 0 || succ_e.ack_a2a_fwd_addr == 0 {
                    return Err(RingError(
                        "rank {}: single-link peer a2a csm missing (version skew?)".into(),
                    ));
                }
                st.pred_csm_fwd_addr = succ_e.ack_a2a_fwd_addr;
                st.pred_csm_fwd_rkey = rec_sp.rkey_ack_a2a_fwd;
            }
        }
        let pred = if single_link {
            succ.clone()
        } else {
            let pred_e = find(pred_rank)?;
            // I am pred's SUCCESSOR: I load their `md_p` (their succ-facing
            // QP + gid; their ack-word rkey).
            let p_rec = decode_record(&pred_e.md_p)?;
            if let Some(st) = &mut a2a_state {
                // MY PQ a2a posts (dst = pred) target pred's stage_rev (its
                // cs side, from its `md_p`); I report ITS fwd-flow
                // consumption into its csm_fwd (cs, from `md_p`).
                if p_rec.rkey_a2a_stage_rev == 0 || p_rec.rkey_ack_a2a_fwd == 0 {
                    return Err(RingError(format!(
                        "rank {}: predecessor {} is ring-only — a2a needs matched binds",
                        cfg.rank, pred_rank
                    )));
                }
                if pred_e.a2a_stage_rev_addr == 0 || pred_e.ack_a2a_fwd_addr == 0 {
                    return Err(RingError(
                        "rank {}: predecessor a2a addrs missing (version skew?)".into(),
                    ));
                }
                st.pred_stage_addr = pred_e.a2a_stage_rev_addr;
                st.pred_stage_rkey = p_rec.rkey_a2a_stage_rev;
                st.pred_csm_fwd_addr = pred_e.ack_a2a_fwd_addr;
                st.pred_csm_fwd_rkey = p_rec.rkey_ack_a2a_fwd;
            }
            Peer {
                qpn: p_rec.qpn,
                rkey_data: p_rec.rkey_data,
                rkey_stage: p_rec.rkey_stage,
                rkey_ack: p_rec.rkey_ack,
                data_addr: pred_e.data_addr,
                stage_addr: pred_e.stage_addr,
                ack_addr: pred_e.ack_addr,
            }
        };

        // ---- QP wiring: pair(me, succ) = my sq <-> succ's pred QP ----
        sq.to_rtr(&cs, succ.qpn, s_rec.gid, sgid_s, mtu_s, PORT_NUM)?;
        sq.to_rts(&cs)?;
        if let (Some(cp), Some(pq)) = (&cp, &mut pq) {
            // pair(me, pred) = my pq <-> pred's succ QP.
            pq.to_rtr(cp, pred.qpn, decode_record(&find(pred_rank)?.md_p)?.gid, sgid_p, mtu_p, PORT_NUM)?;
            pq.to_rts(cp)?;
        }

        // ---- RQ warm fill: every incoming imm write consumes one RWQE ----
        {
            let (addr, lkey) = (ack_pool.addr(), ack_pool.lkey);
            for _ in 0..RQ_DEPTH {
                if single_link {
                    sq.post_recv(addr, lkey, 8)?;
                } else {
                    pq.as_mut().unwrap().post_recv(addr, lkey, 8)?;
                }
            }
            // a2a binds at N>2: my sq carries an RQ too (the successor's
            // reverse-direction a2a posts land there)
            if !single_link && a2a_on {
                for _ in 0..RQ_DEPTH {
                    sq.post_recv(addr, lkey, 8)?;
                }
            }
        }

        Ok(UvWire {
            rank: cfg.rank,
            slot_elems,
            zcp_posts: 0,
            zcp_bytes: 0,
            copy_posts: 0,
            copy_bytes: 0,
            _ctx_s: cs,
            _ctx_p: cp,
            sq,
            cqs,
            pq,
            cqp,
            data,
            stage,
            ack_word,
            ack_pool,
            ack_busy: [false; ACK_SLOTS],
            ack_cursor: 0,
            ack_last_posted: 0,
            succ,
            pred,
            outstanding: 0,
            arrivals: Default::default(),
            a2a: a2a_state,
        })
    }

    fn single_link(&self) -> bool {
        self.pq.is_none()
    }

    /// Kind-dispatch a completed 8-B ack/report write: ring acks (kind 0)
    /// free the ring pool slots; a2a reports free their per-QP pools.
    fn on_ack_send_cqe(&mut self, tag: u64) {
        let s = (tag & !ACK_TAG_BASE) as usize;
        let kind = s >> 6;
        let slot = s & (ACK_SLOTS - 1);
        if slot >= ACK_SLOTS {
            return; // stale/foreign tag; harmless
        }
        match kind {
            0 => self.ack_busy[slot] = false,
            1 => {
                if let Some(st) = self.a2a.as_mut() {
                    st.rep_busy_sq[slot] = false;
                }
            }
            2 => {
                if let Some(st) = self.a2a.as_mut() {
                    st.rep_busy_pq[slot] = false;
                }
            }
            _ => {}
        }
    }

    // ---- A2A send + report machinery (round 29) ----

    fn a2a_csm(&self, fwd: bool) -> u64 {
        let st = self.a2a.as_ref().expect("a2a wire");
        let p = if fwd { &st.csm_fwd } else { &st.csm_rev };
        unsafe { std::ptr::read_volatile(&p.v[0]) }
    }

    /// Post one a2a segment FROM its send slot AS WRITTEN (ROUND 34 —
    /// the zero-copy core: `len` bytes already sit in the slot; the NIC
    /// reads the same pages the caller (CPU or SM) wrote). One
    /// WRITE_WITH_IMM tagged A2A_TAG_BASE + idx — byte-identical wire
    /// protocol to the copy arm.
    fn a2a_post_slot(
        &mut self,
        fwd: bool,
        idx: u64,
        len: u32,
        target_addr: u64,
        target_rkey: u32,
    ) -> Result<(), RingError> {
        let local_addr;
        let lkey;
        let slot;
        {
            let st = self.a2a.as_ref().unwrap();
            slot = (idx % st.slots as u64) as usize * st.seg_bytes;
            let buf = if fwd { &st.send_fwd } else { &st.send_rev };
            local_addr = buf.addr() + slot as u64;
            lkey = buf.lkey;
        }
        let tag = A2A_TAG_BASE + idx;
        let imm = imm_encode(tag, 1)?;
        if fwd {
            self.sq.post_write(
                &mut self.cqs,
                Some(imm),
                local_addr,
                lkey,
                len,
                target_addr + slot as u64,
                target_rkey,
                tag,
            )?;
        } else {
            self.pq
                .as_mut()
                .expect("rev a2a post needs a two-link wire")
                .post_write(
                    self.cqp.as_mut().unwrap(),
                    Some(imm),
                    local_addr,
                    lkey,
                    len,
                    target_addr + slot as u64,
                    target_rkey,
                    tag,
                )?;
        }
        self.outstanding += 1;
        crate::prof::max(crate::prof::MAX_INFLIGHT_POSTS, self.outstanding as u64);
        crate::prof::tag_posted(tag);
        Ok(())
    }

    /// Post one a2a segment: copy into the send-mirror slot, then
    /// [`a2a_post_slot`] (the copy arm — the TEMPURA_NO_ZCP_A2A bisect
    /// and the unsupported-shape fallback).
    #[allow(clippy::too_many_arguments)]
    fn a2a_post_seg(
        &mut self,
        fwd: bool,
        idx: u64,
        src: &[u8],
        target_addr: u64,
        target_rkey: u32,
    ) -> Result<(), RingError> {
        {
            let st = self.a2a.as_ref().unwrap();
            debug_assert!(src.len() <= st.seg_bytes);
        }
        {
            let st = self.a2a.as_mut().unwrap();
            let slot = (idx % st.slots as u64) as usize * st.seg_bytes;
            let seg_bytes = st.seg_bytes;
            let buf = if fwd { &mut st.send_fwd } else { &mut st.send_rev };
            buf.v[slot..slot + seg_bytes].fill(0);
            buf.v[slot..slot + src.len()].copy_from_slice(src);
        }
        self.a2a_post_slot(fwd, idx, src.len() as u32, target_addr, target_rkey)
    }

    /// ROUND 34 — the slot-availability gate: wait until the peer
    /// reports the slot's PREVIOUS occupant consumed (`csm + slots >=
    /// base + k + 1` — writing earlier would race the NIC still reading
    /// the old frame) AND there is MAX_OUTSTANDING headroom. Harvests
    /// and posts consumed-reports while waiting (the copy arm's exact
    /// discipline).
    fn a2a_gate(&mut self, fwd: bool, need: u64) -> Result<(), RingError> {
        let mut stalls = 0u64;
        loop {
            let slots = self.a2a.as_ref().unwrap().slots as u64;
            let csm = self.a2a_csm(fwd);
            if csm + slots >= need && self.outstanding < MAX_OUTSTANDING {
                return Ok(());
            }
            self.harvest()?;
            self.a2a_post_reports()?;
            crate::alltoall::A2aWire::stall_hint(self, 0);
            stalls += 1;
            if stalls & 0xFFF == 0 {
                std::thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
        }
    }

    /// Whole-frame post with slot-ring backpressure (NO-DROP: waits on the
    /// peer's consumed count, harvesting while waiting). The header segment
    /// carries [payload_segs u32][magic u32][frame_bytes u64][resv u64].
    fn a2a_post_frame(&mut self, dst: u32, frame: &[u8]) -> Result<(), RingError> {
        let single = self.single_link();
        let (world, rank) = {
            let st = self.a2a.as_ref().unwrap();
            (st.world, self.rank)
        };
        let succ = crate::schedule::successor(rank, world);
        let pred = crate::schedule::predecessor(rank, world);
        if dst >= world || dst == rank {
            return Err(RingError(format!("a2a: invalid dst {dst} (rank {rank}, world {world})")));
        }
        if dst != succ && dst != pred {
            return Err(RingError(format!(
                "a2a: dst {dst} is not a ring neighbor (world {world} — the v1 full-mesh limit, \
                 recorded follow-up)"
            )));
        }
        // single-link: pred == succ — one flow
        let fwd = single || dst == succ;
        let (target_addr, target_rkey) = {
            let st = self.a2a.as_ref().unwrap();
            if fwd {
                (st.succ_stage_addr, st.succ_stage_rkey)
            } else {
                (st.pred_stage_addr, st.pred_stage_rkey)
            }
        };
        let payload_segs = frame.len().div_ceil({
            let st = self.a2a.as_ref().unwrap();
            st.seg_bytes
        });
        let total = payload_segs + 1;
        let base = {
            let st = self.a2a.as_ref().unwrap();
            let b = if fwd { st.next_seg_fwd } else { st.next_seg_rev };
            if b + total as u64 >= 1 << 23 {
                return Err(RingError(
                    "a2a: per-link tag space exhausted (2^23 segments) — the v0 limit".into(),
                ));
            }
            b
        };
        // header (24 B) then payload segments; per-segment slot gate (the
        // peer's csm), harvesting while waiting (NO-DROP backpressure).
        let mut hdr = [0u8; A2A_HDR_BYTES];
        hdr[0..4].copy_from_slice(&(payload_segs as u32).to_le_bytes());
        hdr[4..8].copy_from_slice(&A2A_HDR_MAGIC.to_le_bytes());
        hdr[8..16].copy_from_slice(&(frame.len() as u64).to_le_bytes());
        let slots = self.a2a.as_ref().unwrap().slots as u64;
        let seg_bytes = self.a2a.as_ref().unwrap().seg_bytes;
        let mut k = 0usize;
        let mut off = 0usize;
        while k < total {
            // slot (base+k) % slots was last written at index base+k-slots;
            // posting needs that reported consumed: csm >= base+k-slots+1.
            while self.a2a_csm(fwd) + slots < base + k as u64 + 1
                || self.outstanding >= MAX_OUTSTANDING
            {
                self.harvest()?;
                self.a2a_post_reports()?;
                crate::alltoall::A2aWire::stall_hint(self, 0);
                std::hint::spin_loop();
            }
            let chunk: Vec<u8> = if k == 0 {
                hdr.to_vec()
            } else {
                let hi = (off + seg_bytes).min(frame.len());
                frame[off..hi].to_vec()
            };
            self.a2a_post_seg(fwd, base + k as u64, &chunk, target_addr, target_rkey)?;
            if k > 0 {
                off += chunk.len();
                debug_assert!(off <= frame.len());
            }
            k += 1;
        }
        debug_assert_eq!(off, frame.len());
        let st = self.a2a.as_mut().unwrap();
        if fwd {
            st.next_seg_fwd += total as u64;
        } else {
            st.next_seg_rev += total as u64;
        }
        self.copy_posts += 1;
        self.copy_bytes += frame.len() as u64;
        Ok(())
    }

    /// ROUND 34 — THE ZERO-COPY FRAME POST. The frame bytes are written
    /// by `fill` DIRECTLY into the wire's send slots (the composite
    /// pages the NIC DMAs) via the [`FrameWriter`] slot stream — no
    /// intermediate frame Vec, no per-segment chunk, no slot memcpy
    /// (the copy arm's three payload crossings). The WIRE protocol is
    /// UNCHANGED: same segmentation, same 24-B header seg, same tags —
    /// this is where the bytes come FROM, not how they move. Returns
    /// Ok(false) on the bisect (TEMPURA_NO_ZCP_A2A=1) or a ring-only
    /// bind — the caller falls back to the copy arm, byte-identical.
    fn a2a_post_direct(
        &mut self,
        dst: u32,
        frame_len: usize,
        fill: &mut dyn FnMut(&mut crate::alltoall::FrameWriter) -> Result<(), crate::alltoall::A2aError>,
    ) -> Result<bool, RingError> {
        use crate::alltoall::{FrameWriter, SendSlotStream};
        if std::env::var_os("TEMPURA_NO_ZCP_A2A").is_some() {
            return Ok(false);
        }
        if self.a2a.is_none() {
            return Ok(false);
        }
        // preamble: a2a_post_frame's checks verbatim
        let single = self.single_link();
        let (world, rank) = {
            let st = self.a2a.as_ref().unwrap();
            (st.world, self.rank)
        };
        let succ = crate::schedule::successor(rank, world);
        let pred = crate::schedule::predecessor(rank, world);
        if dst >= world || dst == rank {
            return Err(RingError(format!(
                "a2a direct: invalid dst {dst} (rank {rank}, world {world})"
            )));
        }
        if dst != succ && dst != pred {
            return Err(RingError(format!(
                "a2a direct: dst {dst} is not a ring neighbor (world {world} — the v1 full-mesh limit,                  recorded follow-up)"
            )));
        }
        let fwd = single || dst == succ;
        let (target_addr, target_rkey) = {
            let st = self.a2a.as_ref().unwrap();
            if fwd {
                (st.succ_stage_addr, st.succ_stage_rkey)
            } else {
                (st.pred_stage_addr, st.pred_stage_rkey)
            }
        };
        let payload_segs;
        let total;
        let base;
        let seg_bytes;
        let slots;
        {
            let st = self.a2a.as_ref().unwrap();
            seg_bytes = st.seg_bytes;
            slots = st.slots as u64;
            payload_segs = frame_len.div_ceil(seg_bytes);
            total = payload_segs + 1;
            let b = if fwd { st.next_seg_fwd } else { st.next_seg_rev };
            if b + total as u64 >= 1 << 23 {
                return Err(RingError(
                    "a2a direct: per-link tag space exhausted (2^23 segments) — the v0 limit".into(),
                ));
            }
            base = b;
        }
        // seg 0: the wire's own 24-B header — gated, written, posted
        // (identical bytes to the copy arm's k==0 chunk).
        self.a2a_gate(fwd, base + 1)?;
        {
            let mut hdr = [0u8; A2A_HDR_BYTES];
            hdr[0..4].copy_from_slice(&(payload_segs as u32).to_le_bytes());
            hdr[4..8].copy_from_slice(&A2A_HDR_MAGIC.to_le_bytes());
            hdr[8..16].copy_from_slice(&(frame_len as u64).to_le_bytes());
            let st = self.a2a.as_mut().unwrap();
            let slot = (base % slots) as usize * seg_bytes;
            let buf = if fwd { &mut st.send_fwd } else { &mut st.send_rev };
            buf.v[slot..slot + A2A_HDR_BYTES].copy_from_slice(&hdr);
        }
        self.a2a_post_slot(fwd, base, A2A_HDR_BYTES as u32, target_addr, target_rkey)?;
        // payload segs: the caller's writes land straight in the slots,
        // each posted as it fills (the copy arm's streaming gate order).
        let mut stream = A2aDirectStream {
            wire: self,
            fwd,
            target_addr,
            target_rkey,
            base,
            k: 1,
            total: total as u64,
        };
        let (written, pending) = {
            let mut fw = FrameWriter::new(&mut stream).map_err(|e| RingError(e.to_string()))?;
            fill(&mut fw).map_err(|e| RingError(e.to_string()))?;
            (fw.written(), fw.pending())
        };
        if written != frame_len {
            return Err(RingError(format!(
                "a2a direct: fill wrote {written} B, expected {frame_len} B — a framing bug"
            )));
        }
        stream
            .finish(pending)
            .map_err(|e| RingError(e.to_string()))?;
        {
            let st = self.a2a.as_mut().unwrap();
            if fwd {
                st.next_seg_fwd += total as u64;
            } else {
                st.next_seg_rev += total as u64;
            }
        }
        self.zcp_posts += 1;
        self.zcp_bytes += frame_len as u64;
        Ok(true)
    }

    /// Post (or defer) my consumed-count reports. One 8-B write per changed
    /// value, pooled per posting QP (completion-gated). Send-CQE tags:
    /// kind bits in [ACK_TAG_BASE + k*0x40 + slot], k=0 ring acks,
    /// k=1 sq-posted a2a reports, k=2 pq-posted a2a reports.
    fn a2a_post_reports(&mut self) -> Result<(), RingError> {
        let vals: [(u8, u64, u64, u32, bool); 2] = {
            let st = self.a2a.as_ref().unwrap();
            let single = self.single_link();
            [
                // my consumption of the PRED's fwd flow -> pred's csm_fwd
                // (pq posts at N>2; sq at single-link)
                (
                    1,
                    st.recv_pred.consumed,
                    st.pred_csm_fwd_addr,
                    st.pred_csm_fwd_rkey,
                    !single,
                ),
                // my consumption of the SUCC's rev flow -> succ's csm_rev (sq)
                (
                    2,
                    st.recv_succ.consumed,
                    st.succ_csm_rev_addr,
                    st.succ_csm_rev_rkey,
                    false,
                ),
            ]
        };
        let last = {
            let st = self.a2a.as_ref().unwrap();
            (st.rep_last_to_pred, st.rep_last_to_succ)
        };
        for (kind, val, addr, rkey, via_pq) in vals {
            if addr == u64::MAX || val == 0 {
                continue;
            }
            let changed = match kind {
                1 => val != last.0,
                _ => val != last.1,
            };
            if !changed {
                continue;
            }
            let slot = {
                let st = self.a2a.as_mut().unwrap();
                let busy = if via_pq { &mut st.rep_busy_pq } else { &mut st.rep_busy_sq };
                let mut found = None;
                for i in 0..ACK_SLOTS {
                    if !busy[i] {
                        busy[i] = true;
                        found = Some(i);
                        break;
                    }
                }
                found
            };
            let Some(slot) = slot else {
                continue; // pool full; retried next poll
            };
            let (pool_addr, pool_lkey) = {
                let st = self.a2a.as_mut().unwrap();
                let pool = if via_pq { &mut st.rep_pool_pq } else { &mut st.rep_pool_sq };
                pool.v[slot] = val;
                match kind {
                    1 => st.rep_last_to_pred = val,
                    _ => st.rep_last_to_succ = val,
                }
                (pool.addr(), pool.lkey)
            };
            // THE TAG NAMES THE POOL THE POST DRAWS FROM, not the report
            // direction: on_ack_send_cqe clears rep_busy_sq for kind 1 and
            // rep_busy_pq for kind 2 (k=1 sq-posted, k=2 pq-posted). The
            // v1 code tagged by direction (1=to-pred, 2=to-succ): at
            // world>2 the to-pred report posts via pq (marks rep_busy_pq)
            // but its completion cleared rep_busy_sq — the pools
            // cross-cleared each other and deadlocked the NO-DROP
            // backpressure once one pool exhausted its slots (the
            // composed-serving m=256 hang; TOK<=64 gates survived on the
            // symmetric small-round report rates, N=2 single-link by
            // accident — both directions post via sq there).
            let tag = ACK_TAG_BASE | ((if via_pq { 2u64 } else { 1u64 }) << 6) | slot as u64;
            let local = pool_addr + (slot * 8) as u64;
            if via_pq {
                self.pq.as_mut().unwrap().post_write(
                    self.cqp.as_mut().unwrap(),
                    None,
                    local,
                    pool_lkey,
                    8,
                    addr,
                    rkey,
                    tag,
                )?;
            } else {
                self.sq.post_write(&mut self.cqs, None, local, pool_lkey, 8, addr, rkey, tag)?;
            }
        }
        Ok(())
    }

    /// Decode + queue one RING arrival; re-arm happens at the call sites
    /// (the consumed RWQE belongs to the link the CQE came from).
    fn on_arrival(&mut self, imm: u32) -> Result<(), RingError> {
        let (lo, count) = imm_decode(imm);
        crate::prof::tag_notif_seen(lo + count as u64 - 1);
        for t in lo..lo + count as u64 {
            self.arrivals.push_back(t);
        }
        Ok(())
    }

    fn rearm_sq(&mut self) -> Result<(), RingError> {
        let (addr, lkey) = (self.ack_pool.addr(), self.ack_pool.lkey);
        self.sq.post_recv(addr, lkey, 8)
    }

    fn rearm_pq(&mut self) -> Result<(), RingError> {
        let (addr, lkey) = (self.ack_pool.addr(), self.ack_pool.lkey);
        self.pq.as_mut().unwrap().post_recv(addr, lkey, 8)
    }

    /// One A2A data-segment arrival (imm tag space, one segment per post).
    /// `from_succ` selects the receiving flow: the successor's reverse
    /// posts land in `stage_rev` (CQEs on cqs, N>2); the predecessor's
    /// forward posts land in `stage_fwd` (CQEs on cqp; single-link
    /// collapses every arrival onto this flow). RC ordering per QP makes
    /// the group's header arrive first.
    fn a2a_on_seg(&mut self, from_succ: bool, idx: u64) -> Result<(), RingError> {
        let single = self.single_link();
        let from_succ = from_succ && !single;
        let rank = self.rank;
        let Some(st) = self.a2a.as_mut() else {
            return Err(RingError("a2a segment on a ring-only wire".into()));
        };
        let slots = st.slots;
        let seg_bytes = st.seg_bytes;
        let world = st.world;
        let slot = (idx % slots as u64) as usize * seg_bytes;
        let complete_msg;
        {
            let (stage_buf, recv) = if from_succ {
                (&st.stage_rev, &mut st.recv_succ)
            } else {
                (&st.stage_fwd, &mut st.recv_pred)
            };
            if recv.consumed != idx {
                return Err(RingError(format!(
                    "a2a rank {}: out-of-order segment {} (expected {})",
                    rank, idx, recv.consumed
                )));
            }
            if recv.pending.is_none() {
                // header segment
                let hdr = &stage_buf.v[slot..slot + A2A_HDR_BYTES];
                let payload_segs = u32::from_le_bytes(hdr[0..4].try_into().unwrap()) as usize;
                let magic = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
                let frame_bytes = u64::from_le_bytes(hdr[8..16].try_into().unwrap()) as usize;
                if magic != A2A_HDR_MAGIC {
                    return Err(RingError(format!(
                        "a2a rank {}: bad header magic {magic:#x} at seg {idx}",
                        rank
                    )));
                }
                if frame_bytes < crate::alltoall::FRAME_HEAD
                    || payload_segs * seg_bytes + 1 < frame_bytes
                    || frame_bytes > payload_segs * seg_bytes + 1
                {
                    return Err(RingError(format!(
                        "a2a rank {}: bad header geometry (segs {payload_segs}, bytes {frame_bytes}, seg {seg_bytes})",
                        rank
                    )));
                }
                recv.pending = Some(A2aPending {
                    payload_segs: payload_segs as u32,
                    frame: vec![0u8; frame_bytes],
                    filled: 0,
                    segs_done: 1,
                });
                complete_msg = None;
            } else {
                let p = recv.pending.as_mut().unwrap();
                let take = p.frame.len() - p.filled;
                let take = take.min(seg_bytes);
                p.frame[p.filled..p.filled + take]
                    .copy_from_slice(&stage_buf.v[slot..slot + take]);
                p.filled += take;
                p.segs_done += 1;
                if p.filled == p.frame.len() {
                    let f = recv.pending.take().unwrap().frame;
                    let (meta, ids, rows, row_elems) = crate::alltoall::frame_parse(&f);
                    let src = if from_succ {
                        crate::schedule::successor(rank, world)
                    } else {
                        crate::schedule::predecessor(rank, world)
                    };
                    complete_msg = Some(crate::alltoall::A2aMsg {
                        src,
                        meta,
                        ids,
                        rows,
                        row_elems,
                    });
                } else {
                    complete_msg = None;
                }
            }
            recv.consumed += 1;
        }
        if let Some(m) = complete_msg {
            st.ready.push_back(m);
        }
        Ok(())
    }

    /// Poll every CQ once process: data/ack Send completions + imm
    /// arrivals into bookkeeping/queues. Returns true if any CQE was
    /// harvested. All CQE sources are local DMA work — zero syscalls.
    fn harvest(&mut self) -> Result<bool, RingError> {
        let mut any = false;
        loop {
            let wc = self.cqs.poll()?;
            match wc {
                Some(UvWc::Send(tag)) => {
                    any = true;
                    if tag >= ACK_TAG_BASE {
                        self.on_ack_send_cqe(tag);
                    } else {
                        if self.outstanding == 0 {
                            return Err(RingError(format!(
                                "rank {}: data Send CQE with zero outstanding posts",
                                self.rank
                            )));
                        }
                        self.outstanding -= 1;
                        crate::prof::tag_completed(tag);
                    }
                }
                Some(UvWc::RecvRdmaImm(imm)) => {
                    any = true;
                    let (lo, count) = imm_decode(imm);
                    if lo >= A2A_TAG_BASE {
                        // a2a: the successor's reverse-direction data (sq's
                        // RQ exists on a2a binds; single-link: the peer's
                        // only flow, treated as the from-pred flow).
                        if count != 1 {
                            return Err(RingError(format!(
                                "rank {}: a2a merged arrival (count {count}) — v1 posts one segment per write",
                                self.rank
                            )));
                        }
                        self.a2a_on_seg(true, lo - A2A_TAG_BASE)?;
                    } else {
                        if !self.single_link() {
                            return Err(RingError(format!(
                                "rank {}: imm arrival on the RQ-less succ link — protocol violation",
                                self.rank
                            )));
                        }
                        self.on_arrival(imm)?;
                    }
                    self.rearm_sq()?;
                }
                Some(UvWc::Err(op, syn)) => {
                    return Err(RingError(format!(
                        "rank {}: uverbs CQ error (succ link) op={op} syndrome={syn:#x}",
                        self.rank
                    )));
                }
                None => break,
            }
        }
        if self.cqp.is_some() {
            loop {
                let wc = self.cqp.as_mut().unwrap().poll()?;
                match wc {
                    Some(UvWc::Send(tag)) => {
                        any = true;
                        if tag >= ACK_TAG_BASE {
                            self.on_ack_send_cqe(tag);
                        } else {
                            if self.outstanding == 0 {
                                return Err(RingError(format!(
                                    "rank {}: data Send CQE with zero outstanding posts",
                                    self.rank
                                )));
                            }
                            self.outstanding -= 1;
                            crate::prof::tag_completed(tag);
                        }
                    }
                    Some(UvWc::RecvRdmaImm(imm)) => {
                        any = true;
                        let (lo, count) = imm_decode(imm);
                        if lo >= A2A_TAG_BASE {
                            if count != 1 {
                                return Err(RingError(format!(
                                    "rank {}: a2a merged arrival (count {count}) — v1 posts one segment per write",
                                    self.rank
                                )));
                            }
                            self.a2a_on_seg(false, lo - A2A_TAG_BASE)?;
                        } else {
                            self.on_arrival(imm)?;
                        }
                        self.rearm_pq()?;
                    }
                    Some(UvWc::Err(op, syn)) => {
                        return Err(RingError(format!(
                            "rank {}: uverbs CQ error (pred link) op={op} syndrome={syn:#x}",
                            self.rank
                        )));
                    }
                    None => break,
                }
            }
        }
        Ok(any)
    }

    /// One post: `count` consecutive tags from `lo`, bytes [elo, ehi) of my
    /// data buffer → remote base+off with the dest's rkey.
    fn post_chunk(
        &mut self,
        elo: usize,
        ehi: usize,
        remote_base: u64,
        remote_off: u64,
        rkey: u32,
        lo: u64,
        count: usize,
    ) -> Result<(), RingError> {
        let _g = crate::prof::time(crate::prof::XFER_POST);
        let len_bytes = (ehi - elo) * 4;
        let imm = imm_encode(lo, count)?;
        self.sq.post_write(
            &mut self.cqs,
            Some(imm),
            self.data.addr() + (elo * 4) as u64,
            self.data.lkey,
            len_bytes as u32,
            remote_base + remote_off,
            rkey,
            lo,
        )?;
        self.outstanding += 1;
        crate::prof::max(crate::prof::MAX_INFLIGHT_POSTS, self.outstanding as u64);
        crate::prof::tag_posted(lo);
        Ok(())
    }
}

impl RingWire for UvWire {
    fn post_segment(
        &mut self,
        elo: usize,
        ehi: usize,
        dest: SegmentDest,
        tag: u64,
    ) -> Result<(), RingError> {
        let (remote_base, remote_off, rkey) = match dest {
            SegmentDest::StageSlot(slot) => (
                self.succ.stage_addr,
                (slot * self.slot_elems * 4) as u64,
                self.succ.rkey_stage,
            ),
            SegmentDest::DataAt(e) => (self.succ.data_addr, (e * 4) as u64, self.succ.rkey_data),
        };
        self.post_chunk(elo, ehi, remote_base, remote_off, rkey, tag, 1)
    }

    /// Round-24 coalescing, natively: ONE WRITE_WITH_IMM per post-sized
    /// chunk of the run, the imm covering the chunk's whole tag range.
    /// Byte-capped at [`MAX_POST_BYTES`] (the R2 envelope) — a run larger
    /// than the cap splits into consecutive posts; RC ordering on one QP
    /// keeps arrivals in post order (the driver's reorder buffer tolerates
    /// any order regardless).
    fn post_batch(
        &mut self,
        segs: &[(Seg, SegmentDest)],
        first_tag: u64,
    ) -> Result<(), RingError> {
        if segs.is_empty() {
            return Ok(());
        }
        for (a, b) in split_run(segs, self.rank)? {
            let lo = segs[a].0.elo;
            let hi = segs[b - 1].0.ehi;
            let (remote_base, remote_off, rkey) = match segs[a].1 {
                SegmentDest::StageSlot(slot) => (
                    self.succ.stage_addr,
                    (slot * self.slot_elems * 4) as u64,
                    self.succ.rkey_stage,
                ),
                SegmentDest::DataAt(e) => (self.succ.data_addr, (e * 4) as u64, self.succ.rkey_data),
            };
            self.post_chunk(
                lo,
                hi,
                remote_base,
                remote_off,
                rkey,
                first_tag + a as u64,
                b - a,
            )?;
        }
        Ok(())
    }

    fn post_ack(&mut self, value: u64) -> Result<(), RingError> {
        if value == self.ack_last_posted {
            return Ok(());
        }
        for _ in 0..ACK_SLOTS {
            let slot = self.ack_cursor % ACK_SLOTS;
            self.ack_cursor += 1;
            if self.ack_busy[slot] {
                continue;
            }
            self.ack_pool.v[slot] = value;
            let _g = crate::prof::time(crate::prof::ACK_POST);
            let tag = ACK_TAG_BASE | slot as u64;
            let local = self.ack_pool.addr() + (slot * 8) as u64;
            let remote = self.pred.ack_addr;
            let rkey = self.pred.rkey_ack;
            if self.single_link() {
                self.sq.post_write(
                    &mut self.cqs,
                    None,
                    local,
                    self.ack_pool.lkey,
                    8,
                    remote,
                    rkey,
                    tag,
                )?;
            } else {
                self.pq
                    .as_mut()
                    .unwrap()
                    .post_write(
                        self.cqp.as_mut().unwrap(),
                        None,
                        local,
                        self.ack_pool.lkey,
                        8,
                        remote,
                        rkey,
                        tag,
                    )?;
            }
            self.ack_busy[slot] = true;
            self.ack_last_posted = value;
            return Ok(());
        }
        // All ack slots busy: defer; the driver loop retries every iteration.
        Ok(())
    }

    fn ack_value(&self) -> u64 {
        // Volatile: the successor's plain write lands here via DMA.
        unsafe { std::ptr::read_volatile(&self.ack_word.v[0]) }
    }

    fn poll_completion(&mut self) -> Result<bool, RingError> {
        self.harvest()
    }

    fn outstanding(&self) -> usize {
        self.outstanding
    }

    fn poll_arrival(&mut self) -> Result<Option<u64>, RingError> {
        if self.arrivals.is_empty() {
            self.harvest()?;
        }
        Ok(self.arrivals.pop_front())
    }

    fn reduce_stage_into_data(
        &mut self,
        elo: usize,
        ehi: usize,
        slot: usize,
    ) -> Result<(), RingError> {
        let _g = crate::prof::time(crate::prof::REDUCE_FOLD);
        let len = ehi - elo;
        let base = slot * self.slot_elems;
        // Zip form (auto-vectorizes; the indexed form runs ~7x slower —
        // round 24).
        let (d, s) = (&mut self.data.v, &self.stage.v);
        for (dst, src) in d[elo..ehi].iter_mut().zip(s[base..base + len].iter()) {
            *dst += *src;
        }
        Ok(())
    }

    fn copy_stage_into_data(
        &mut self,
        elo: usize,
        ehi: usize,
        slot: usize,
    ) -> Result<(), RingError> {
        let len = ehi - elo;
        let base = slot * self.slot_elems;
        let (d, st) = (&mut self.data.v, &self.stage.v);
        d[elo..ehi].copy_from_slice(&st[base..base + len]);
        Ok(())
    }

    fn fill_input(&mut self, f: &dyn Fn(u32, usize) -> f32) -> Result<(), RingError> {
        for (i, x) in self.data.v.iter_mut().enumerate() {
            *x = f(self.rank, i);
        }
        Ok(())
    }

    fn write_data_at(&mut self, lo: usize, src: &[f32]) -> Result<(), RingError> {
        let hi = lo + src.len();
        if hi > self.data.v.len() {
            return Err(RingError(format!(
                "write_data_at: {} elems at {} exceed the {}-elem buffer",
                src.len(),
                lo,
                self.data.v.len()
            )));
        }
        self.data.v[lo..hi].copy_from_slice(src);
        Ok(())
    }

    fn snapshot_data(&self) -> Result<Vec<f32>, RingError> {
        Ok(self.data.v.to_vec())
    }

    fn copy_in(&mut self, src: &[f32]) -> Result<(), RingError> {
        let _g = crate::prof::time(crate::prof::COPY_IN);
        if src.len() > self.data.v.len() {
            return Err(RingError(format!(
                "copy_in: {} elems into a {}-elem wire",
                src.len(),
                self.data.v.len()
            )));
        }
        self.data.v[..src.len()].copy_from_slice(src);
        Ok(())
    }

    fn copy_out(&self, dst: &mut [f32]) -> Result<(), RingError> {
        let _g = crate::prof::time(crate::prof::COPY_OUT);
        if self.data.v.len() < dst.len() {
            return Err(RingError(format!(
                "copy_out: {} elems out of a {}-elem wire",
                dst.len(),
                self.data.v.len()
            )));
        }
        dst.copy_from_slice(&self.data.v[..dst.len()]);
        Ok(())
    }

    /// Wait for a clean pass: every DATA post and every ack completed (RC
    /// ACK ⇒ the peer HAS the bytes + its CQE). Process exit with unacked
    /// sends would let the kernel flush the SQ and the peer could lose an
    /// in-flight arrival — the same hazard class as NixlWire's flush_grace,
    /// at CQE cost instead of UCX-AM cost. `ms == 0` still performs one
    /// pass.
    fn flush_grace(&mut self, ms: u64) -> Result<(), RingError> {
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(ms);
        loop {
            self.harvest()?;
            let busy = self.outstanding > 0 || self.ack_busy.iter().any(|b| *b);
            if !busy {
                // one extra pass for a CQE landing between poll and read
                self.harvest()?;
                let busy = self.outstanding > 0 || self.ack_busy.iter().any(|b| *b);
                if !busy {
                    return Ok(());
                }
            }
            if std::time::Instant::now() >= deadline {
                return Ok(());
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schedule::Phase;

    #[test]
    fn imm_roundtrip_and_envelope() {
        assert_eq!(imm_encode(0, 1).unwrap(), 0);
        assert_eq!(imm_encode(1, 1).unwrap(), 0x100);
        assert_eq!(imm_encode(35, 64).unwrap(), 35 * 256 + 63);
        for (lo, count) in [(0u64, 1usize), (1, 256), (12345, 42), ((1 << 24) - 1, 1)] {
            let imm = imm_encode(lo, count).unwrap();
            assert_eq!(imm_decode(imm), (lo, count));
        }
        assert!(imm_encode(1 << 24, 1).is_err());
        assert!(imm_encode(0, 0).is_err());
        assert!(imm_encode(0, 257).is_err());
    }

    fn seg(step: u32, phase: Phase, elo: usize, ehi: usize) -> Seg {
        Seg { step, phase, chunk: 0, seg_idx: 0, elo, ehi }
    }

    #[test]
    fn split_run_respects_byte_and_count_caps() {
        // 4 segments of 64 KiB: whole run 256 KiB = the cap → ONE post.
        let run: Vec<(Seg, SegmentDest)> = (0..4)
            .map(|i| {
                let b = i * 16384;
                (seg(0, Phase::AllGather, b, b + 16384), SegmentDest::DataAt(b))
            })
            .collect();
        assert_eq!(split_run(&run, 0).unwrap(), vec![(0, 4)]);

        // 8 segments of 64 KiB (512 KiB > cap) → TWO posts of 4.
        let run: Vec<(Seg, SegmentDest)> = (0..8)
            .map(|i| {
                let b = i * 16384;
                (seg(0, Phase::AllGather, b, b + 16384), SegmentDest::DataAt(b))
            })
            .collect();
        assert_eq!(split_run(&run, 0).unwrap(), vec![(0, 4), (4, 8)]);

        // MAX_IMM_SEGS cap with tiny segments: 300 segs → [0..256), [256..300).
        let run: Vec<(Seg, SegmentDest)> = (0..300)
            .map(|i| (seg(0, Phase::AllGather, i, i + 1), SegmentDest::DataAt(i)))
            .collect();
        assert_eq!(split_run(&run, 0).unwrap(), vec![(0, 256), (256, 300)]);

        // Consecutive stage slots merge; a slot jump is rejected.
        let run: Vec<(Seg, SegmentDest)> = (0..3)
            .map(|i| {
                let b = i * 1024;
                (seg(0, Phase::ReduceScatter, b, b + 1024), SegmentDest::StageSlot(i))
            })
            .collect();
        assert_eq!(split_run(&run, 0).unwrap(), vec![(0, 3)]);
        let bad = vec![
            (seg(0, Phase::ReduceScatter, 0, 1024), SegmentDest::StageSlot(0)),
            (seg(0, Phase::ReduceScatter, 1024, 2048), SegmentDest::StageSlot(2)),
        ];
        assert!(split_run(&bad, 0).is_err());
    }

    #[test]
    fn record_roundtrip() {
        let r = Record {
            qpn: 0x1234,
            gid_idx: 3,
            rkey_data: 0xdead,
            rkey_stage: 0xbeef,
            rkey_ack: 0xcafe,
            rkey_a2a_stage_fwd: 0xa1,
            rkey_a2a_stage_rev: 0xa2,
            rkey_ack_a2a_fwd: 0xa3,
            rkey_ack_a2a_rev: 0xa4,
            gid: core::array::from_fn(|i| i as u8),
        };
        assert_eq!(decode_record(&encode_record(&r)).unwrap(), r);
        assert!(decode_record(&encode_record(&r)[..55]).is_err());
        // legacy 40-B ring record decodes with zeroed a2a rkeys (the gid
        // slice then holds the sender's a2a-rkey bytes — matched-binary
        // gates never mix forms; a2a binds reject zero rkeys loudly)
        let full = encode_record(&r);
        let dec = decode_record(&full[..40]).unwrap();
        assert_eq!(
            (
                dec.rkey_a2a_stage_fwd,
                dec.rkey_a2a_stage_rev,
                dec.rkey_ack_a2a_fwd,
                dec.rkey_ack_a2a_rev
            ),
            (0, 0, 0, 0)
        );
        let legacy = Record {
            rkey_a2a_stage_fwd: 0,
            rkey_a2a_stage_rev: 0,
            rkey_ack_a2a_fwd: 0,
            rkey_ack_a2a_rev: 0,
            ..r
        };
        let _ = legacy;
        let mut bad = encode_record(&r);
        bad[0] ^= 0xff;
        assert!(decode_record(&bad).is_err());
    }

    /// RDMA-device gate (GB10; #[ignore]d on hosts without one): the
    /// IN-PROCESS N=2 allreduce over real QPs — two UvWires in one process,
    /// loopback TCP bootstrap, same-node-gid RC (the probe pattern promoted
    /// to the full wire). Bit-exact vs the order-faithful reference, at
    /// mixed sequential shapes through ONE wire pair (the varying-elems
    /// discipline the AllReduce bridge needs).
    #[test]
    #[ignore = "needs an RDMA device (GB10: cargo test -p tp-ring --features uverbs uvwire::tests::in_process -- --ignored)"]
    fn in_process_n2_allreduce_bit_exact() {
        let port = {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let p = l.local_addr().unwrap().port();
            std::thread::spawn(move || {
                crate::bootstrap::coordinator_on(2, l).unwrap();
            });
            p
        };
        let coord = format!("127.0.0.1:{port}");
        let max = 64usize;
        let shapes = [64usize, 17, 33, 64, 5];
        // Bind BOTH wires concurrently: bootstrap::client blocks until the
        // coordinator has BOTH entries — sequential binds deadlock against
        // the coordinator (the multi-process gates get this for free).
        let bind = |r: u32| {
            let coord = coord.clone();
            std::thread::spawn(move || {
                let cfg = RingConfig { rank: r, world: 2, elems: max, seg_elems: 7, slots: 4 };
                UvWire::bind(&cfg, &coord).map_err(|e| e.to_string())
            })
        };
        let t0 = bind(0);
        let t1 = bind(1);
        let mut wires: Vec<UvWire> = Vec::new();
        for t in [t0, t1] {
            wires.push(t.join().unwrap().expect("bind"));
        }
        let mut ctxs = vec![crate::driver::RingCtx::default(); 2];
        for (iter, &elems) in shapes.iter().enumerate() {
            assert!(elems >= 2);
            let inputs: Vec<Vec<f32>> = (0..2)
                .map(|r| {
                    (0..elems)
                        .map(|i| crate::schedule::prng_f32(iter as u64 * 1000 + 1, r, i))
                        .collect()
                })
                .collect();
            let expected = crate::reference::ring_reference(&inputs);
            std::thread::scope(|s| {
                let wire_refs: Vec<&mut UvWire> = wires.iter_mut().collect();
                let ctx_refs: Vec<&mut crate::driver::RingCtx> = ctxs.iter_mut().collect();
                for (r, (w, cx)) in wire_refs.into_iter().zip(ctx_refs).enumerate() {
                    let c = RingConfig { rank: r as u32, world: 2, elems, seg_elems: 7, slots: 4 };
                    let inputs = inputs.clone();
                    s.spawn(move || {
                        w.copy_in(&inputs[r]).unwrap();
                        crate::driver::run_allreduce(w, &c, cx).unwrap();
                    });
                }
            });
            for r in 0..2 {
                let mut out = vec![0f32; elems];
                wires[r].copy_out(&mut out).unwrap();
                assert_eq!(out, expected[r], "iter {iter} rank {r}");
            }
        }
        for w in &mut wires {
            w.flush_grace(2000).unwrap();
        }
    }

    /// RDMA-device gate (GB10): the IN-PROCESS N=2 EP exchange over real
    /// QPs — two a2a-bound UvWires in one process, loopback TCP bootstrap.
    /// Runs the same driver rounds as the MemA2a unit gate and is bit-exact
    /// vs the order-faithful [`crate::alltoall::ep_reference`] (mono moe
    /// semantics). Exercises the full UvWire a2a path: header+payload
    /// segments, slot gating, consumed reports, reassembly.
    #[test]
    #[ignore = "needs an RDMA device (GB10: cargo test -p tp-ring --features uverbs uvwire::tests::in_process -- --ignored)"]
    fn in_process_n2_a2a_bit_exact() {
        use crate::alltoall::{
            ep_reference, run_dispatch, run_ordered_combine, A2aConfig as AC, A2aCtx, DispatchGroup,
        };
        const M: usize = 5;
        const H: usize = 6;
        const N_EXPERTS: usize = 8;
        const K: usize = 3;
        let port = {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let p = l.local_addr().unwrap().port();
            std::thread::spawn(move || {
                crate::bootstrap::coordinator_on(2, l).unwrap();
            });
            p
        };
        let coord = format!("127.0.0.1:{port}");
        let ring = RingConfig { rank: 0, world: 2, elems: 32, seg_elems: 8, slots: 4 };
        let a2a = AC { rank: 0, world: 2, max_rows: M, row_elems: H, seg_bytes: 64, slots: 4 };
        a2a.validate();
        let bind = |r: u32, coord: &str| {
            let coord = coord.to_string();
            std::thread::spawn(move || {
                let rc = RingConfig { rank: r, world: 2, elems: 32, seg_elems: 8, slots: 4 };
                let ac = AC { rank: r, world: 2, max_rows: M, row_elems: H, seg_bytes: 64, slots: 4 };
                UvWire::bind_a2a(&rc, &ac, &coord).map_err(|e| e.to_string())
            })
        };
        let t0 = bind(0, &coord);
        let t1 = bind(1, &coord);
        let mut wires: Vec<UvWire> = Vec::new();
        for t in [t0, t1] {
            wires.push(t.join().unwrap().expect("bind"));
        }
        let _ = ring;
        // routing: deterministic spread
        let selected: Vec<Vec<usize>> = (0..M)
            .map(|t| (0..K).map(|i| (t * 7 + i * 3) % N_EXPERTS).collect())
            .collect();
        // the reference
        let contrib = |t: usize, e: usize| -> Vec<f32> {
            (0..H)
                .map(|j| crate::schedule::prng_f32((e + 1) as u64 * 77, t as u32, j))
                .collect()
        };
        let mut items: Vec<Vec<(usize, Vec<f32>)>> = vec![Vec::new(); 2];
        for r in 0..2usize {
            let (lo, hi) = crate::alltoall::expert_block(N_EXPERTS, r as u32, 2);
            for e in lo..hi {
                for t in 0..M {
                    if selected[t].contains(&e) {
                        items[r].push((t, contrib(t, e)));
                    }
                }
            }
        }
        let expected = ep_reference(M, H, &items);
        let results = std::thread::scope(|s| {
            let hs: Vec<_> = wires
                .iter_mut()
                .enumerate()
                .map(|(r, w)| {
                    let items_r = items[r].clone();
                    let selected = selected.clone();
                    s.spawn(move || {
                        let ac = AC { rank: r as u32, world: 2, max_rows: M, row_elems: H, seg_bytes: 64, slots: 4 };
                        let mut ctx = A2aCtx::new(2);
                        // dispatch: home = t % 2 rows to the other owner
                        let mut ids: Vec<u32> = Vec::new();
                        let mut rows: Vec<f32> = Vec::new();
                        for t in 0..M {
                            if (t % 2) == r && selected[t].iter().any(|&e| crate::alltoall::expert_owner(8, e, 2) as usize != r) {
                                ids.push(t as u32);
                                for j in 0..H {
                                    rows.push(crate::schedule::prng_f32(0x5, t as u32, j));
                                }
                            }
                        }
                        let dst = 1 - r as u32;
                        let groups = [DispatchGroup {
                            dst,
                            ids: &ids,
                            rows: crate::alltoall::RowsSource::Contig(&rows),
                        }];
                        let arrived = run_dispatch(w, &ac, &mut ctx, &groups).unwrap();
                        let _ = arrived;
                        let fold_items = items_r;
                        let mut out = vec![0f32; M * H];
                        run_ordered_combine(
                            w,
                            &ac,
                            &mut ctx,
                            M,
                            H,
                            &mut |acc: &mut [f32]| {
                                for (t, row) in &fold_items {
                                    for j in 0..H {
                                        acc[t * H + j] += row[j];
                                    }
                                }
                            },
                            &mut out,
                        )
                        .unwrap();
                        out
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>()
        });
        for r in 0..2 {
            for t in 0..M {
                let got: Vec<f32> = results[r][t * H..(t + 1) * H].to_vec();
                assert_eq!(got, expected[t], "a2a wire rank {r} token {t}");
            }
        }
        for w in &mut wires {
            w.flush_grace(2000).unwrap();
        }
    }
}
