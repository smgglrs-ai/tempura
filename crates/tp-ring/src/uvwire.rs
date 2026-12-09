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

use crate::bootstrap::{self, RankEntry};
use crate::driver::{RingError, RingWire, SegmentDest};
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
/// u32][rkey_data u32][rkey_stage u32][rkey_ack u32][gid 16 B], LE.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Record {
    qpn: u32,
    gid_idx: u32,
    rkey_data: u32,
    rkey_stage: u32,
    rkey_ack: u32,
    gid: [u8; 16],
}

fn encode_record(r: &Record) -> Vec<u8> {
    let mut b = Vec::with_capacity(40);
    b.extend_from_slice(&REC_MAGIC.to_le_bytes());
    b.extend_from_slice(&r.qpn.to_le_bytes());
    b.extend_from_slice(&r.gid_idx.to_le_bytes());
    b.extend_from_slice(&r.rkey_data.to_le_bytes());
    b.extend_from_slice(&r.rkey_stage.to_le_bytes());
    b.extend_from_slice(&r.rkey_ack.to_le_bytes());
    b.extend_from_slice(&r.gid);
    b
}

fn decode_record(bytes: &[u8]) -> Result<Record, RingError> {
    if bytes.len() != 40 {
        return Err(RingError(format!(
            "uverbs wire: record len {} (expected 40) — peer is not a uverbs rank?",
            bytes.len()
        )));
    }
    let rd32 = |o: &mut usize| -> u32 {
        let v = u32::from_le_bytes(bytes[*o..*o + 4].try_into().unwrap());
        *o += 4;
        v
    };
    let mut o = 0usize;
    let r = Record {
        qpn: {
            let m = rd32(&mut o);
            if m != REC_MAGIC {
                return Err(RingError(format!(
                    "uverbs wire: record magic {m:#x} != {REC_MAGIC:#x} — peer is not a uverbs rank?"
                )));
            }
            rd32(&mut o)
        },
        gid_idx: rd32(&mut o),
        rkey_data: rd32(&mut o),
        rkey_stage: rd32(&mut o),
        rkey_ack: rd32(&mut o),
        gid: {
            let mut g = [0u8; 16];
            g.copy_from_slice(&bytes[o..o + 16]);
            g
        },
    };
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

struct Buf<T: Copy> {
    v: Vec<T>,
    lkey: u32,
}

impl<T: Copy> Buf<T> {
    fn addr(&self) -> u64 {
        self.v.as_ptr() as u64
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
}

unsafe impl Send for UvWire {}

impl UvWire {
    /// Build the contexts/QPs/MRs, bootstrap, wire the QPs. Mirrors
    /// [`crate::nixl::NixlWire::bind`] over the uverbs primitives.
    pub fn bind(cfg: &RingConfig, coord: &str) -> Result<UvWire, RingError> {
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
        let mut sq = UvQp::create(&cs, &cqs, SQ_DEPTH, if single_link { RQ_DEPTH } else { 0 })?;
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
        // registration (a registered Vec must never move).
        let mut data = Buf { v: vec![0f32; cfg.elems], lkey: 0 };
        let mut stage = Buf { v: vec![0f32; cfg.slots * slot_elems], lkey: 0 };
        let mut ack_word = Buf { v: vec![0u64; 1], lkey: 0 };
        let mut ack_pool = Buf { v: vec![0u64; ACK_SLOTS], lkey: 0 };
        let rkey_data_p;
        let rkey_stage;
        let rkey_ack;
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
        }

        // ---- records (`md` = pred-facing, `md_p` = succ-facing) ----
        let rec_pred = Record {
            qpn: pq.as_ref().map_or(sq.qpn, |p| p.qpn),
            gid_idx: sgid_p as u32,
            rkey_data: rkey_data_p,
            rkey_stage,
            rkey_ack,
            gid: pred_gid,
        };
        let rec_succ = Record {
            qpn: sq.qpn,
            gid_idx: sgid_s as u32,
            rkey_data: rkey_data_p,
            rkey_stage,
            rkey_ack,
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
        let pred = if single_link {
            succ.clone()
        } else {
            let pred_e = find(pred_rank)?;
            // I am pred's SUCCESSOR: I load their `md_p` (their succ-facing
            // QP + gid; their ack-word rkey).
            let p_rec = decode_record(&pred_e.md_p)?;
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
        }

        Ok(UvWire {
            rank: cfg.rank,
            slot_elems,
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
        })
    }

    fn single_link(&self) -> bool {
        self.pq.is_none()
    }

    /// Decode + queue one imm arrival; re-arm happens at the call sites
    /// (the consumed RWQE belongs to the link the CQE came from).
    fn on_arrival(&mut self, imm: u32) -> Result<(), RingError> {
        let (lo, count) = imm_decode(imm);
        crate::prof::tag_notif_seen(lo + count as u64 - 1);
        for t in lo..lo + count as u64 {
            self.arrivals.push_back(t);
        }
        Ok(())
    }

    fn rearm(&mut self, bytes: usize) -> Result<(), RingError> {
        let (addr, lkey) = (self.ack_pool.addr(), self.ack_pool.lkey);
        let _ = bytes;
        if self.single_link() {
            self.sq.post_recv(addr, lkey, 8)?;
        } else {
            self.pq.as_mut().unwrap().post_recv(addr, lkey, 8)?;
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
                        self.ack_busy[(tag & !ACK_TAG_BASE) as usize] = false;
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
                    if !self.single_link() {
                        return Err(RingError(format!(
                            "rank {}: imm arrival on the RQ-less succ link — protocol violation",
                            self.rank
                        )));
                    }
                    self.on_arrival(imm)?;
                    self.rearm(8)?;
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
                            self.ack_busy[(tag & !ACK_TAG_BASE) as usize] = false;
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
                        self.on_arrival(imm)?;
                        self.rearm(8)?;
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
        Ok(self.data.v.clone())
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
            gid: core::array::from_fn(|i| i as u8),
        };
        assert_eq!(decode_record(&encode_record(&r)).unwrap(), r);
        assert!(decode_record(&encode_record(&r)[..39]).is_err());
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
}
