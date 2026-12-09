//! The collective engine: reduce-scatter + allgather, generic over
//! [`RingWire`]. Single-threaded poll loop per rank; all correctness gates
//! (data-dependency gating, slot backpressure, arrival reordering) live
//! here so every transport inherits them.

use crate::schedule::{send_schedule, RingConfig};

/// Cap on in-flight DATA posts (req-object hygiene, not correctness — the
/// ack word owns reduce-scatter correctness, allgather writes are unique).
pub const MAX_OUTSTANDING: usize = 64;

fn no_batch() -> bool {
    use std::sync::atomic::{AtomicBool, Ordering};
    static NO_BATCH: AtomicBool = AtomicBool::new(false);
    static INIT: AtomicBool = AtomicBool::new(false);
    if !INIT.load(Ordering::Relaxed) {
        let v = std::env::var("TEMPURA_RING_NO_BATCH")
            .map(|v| v != "0")
            .unwrap_or(false);
        NO_BATCH.store(v, Ordering::Relaxed);
        INIT.store(true, Ordering::Relaxed);
    }
    NO_BATCH.load(Ordering::Relaxed)
}

/// Round 24: cap on segments per coalesced run. 0/absent = unlimited (the
/// whole eligible run in ONE write — maximum per-post overhead
/// amortization, minimum concurrency: ONE write in flight per direction,
/// the measured single-stream class). A cap of K keeps multiple runs of a
/// chunk in flight simultaneously — the bandwidth-delay-product lever
/// (measured fabric RTT ~0.27 ms; the BDP at ~12 GB/s is ~3.4 MB, so runs
/// should total about that much before the first ack round-trip).
fn batch_segs() -> usize {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    static CAP: AtomicUsize = AtomicUsize::new(usize::MAX);
    static INIT: AtomicBool = AtomicBool::new(false);
    if !INIT.load(Ordering::Relaxed) {
        let v = std::env::var("TEMPURA_RING_BATCH_SEGS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0);
        CAP.store(if v == 0 { usize::MAX } else { v }, Ordering::Relaxed);
        INIT.store(true, Ordering::Relaxed);
    }
    CAP.load(Ordering::Relaxed)
}

#[derive(Debug, Clone, Default)]
pub struct RingError(pub String);

impl std::fmt::Display for RingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "tp-ring: {}", self.0)
    }
}
impl std::error::Error for RingError {}

impl From<String> for RingError {
    fn from(s: String) -> Self {
        RingError(s)
    }
}

/// Where a posted segment lands at the successor.
#[derive(Clone, Copy, Debug)]
pub enum SegmentDest {
    /// Reduce-scatter: stage slot `seq % slots`.
    StageSlot(usize),
    /// Allgather: directly into the successor's data buffer at this element
    /// offset (each range is written exactly once — no hazard, no ack).
    DataAt(usize),
}

/// The transport contract. One implementation per substrate
/// ([`crate::mem::MemWire`] for in-process gates, [`crate::nixl::NixlWire`]
/// for the fabric). All methods are non-blocking polls or async posts.
pub trait RingWire {
    /// Post a write of local `data[elo..ehi)` to the successor, tagged with
    /// the global segment sequence number `tag` (notification at the
    /// receiver).
    fn post_segment(
        &mut self,
        elo: usize,
        ehi: usize,
        dest: SegmentDest,
        tag: u64,
    ) -> Result<(), RingError>;
    /// Post a RUN of consecutive, contiguous segments as one logical
    /// transfer covering tags `[first_tag, first_tag + segs.len())` —
    /// round 24's notification/post coalescing. The default posts per
    /// segment (the v1 protocol); transports that can merge the run into
    /// ONE write with ONE notification (NIXL/UCX) override this. The
    /// driver only builds runs that are contiguous in the sender's data
    /// buffer AND at the receiver's destination (RS: consecutive stage
    /// slots without wrap; AG: consecutive data offsets), so the merge is
    /// byte-identical to the per-segment posts.
    fn post_batch(
        &mut self,
        segs: &[(crate::schedule::Seg, SegmentDest)],
        first_tag: u64,
    ) -> Result<(), RingError> {
        for (i, (s, d)) in segs.iter().enumerate() {
            self.post_segment(s.elo, s.ehi, *d, first_tag + i as u64)?;
        }
        Ok(())
    }
    /// Post (or refresh) the reverse ack write carrying the latest consumed
    /// count to the predecessor. Called every loop iteration; transports
    /// should no-op when the value is unchanged or the ack pool is briefly
    /// full (the loop retries).
    fn post_ack(&mut self, value: u64) -> Result<(), RingError>;
    /// Current value of MY ack word (written by the successor).
    fn ack_value(&self) -> u64;
    /// Drain one completed post. Returns false when nothing drained.
    fn poll_completion(&mut self) -> Result<bool, RingError>;
    /// Number of not-yet-completed posts (data + ack).
    fn outstanding(&self) -> usize;
    /// Next raw arrival tag, if one is immediately available. Transports
    /// deliver these as they come; the driver reorders.
    fn poll_arrival(&mut self) -> Result<Option<u64>, RingError>;
    /// Fold stage `slot` into `data[elo..ehi)` (reduce-scatter arrival).
    /// Same element count as the segment that landed there.
    fn reduce_stage_into_data(
        &mut self,
        elo: usize,
        ehi: usize,
        slot: usize,
    ) -> Result<(), RingError>;
    /// COPY stage `slot` into `data[elo..ehi)` (allgather arrival — the
    /// copy-fold twin of `reduce_stage_into_data`).
    fn copy_stage_into_data(
        &mut self,
        elo: usize,
        ehi: usize,
        slot: usize,
    ) -> Result<(), RingError>;
    /// Fill my data buffer with `f(rank, idx)`.
    fn fill_input(&mut self, f: &dyn Fn(u32, usize) -> f32) -> Result<(), RingError>;
    /// Write `src` into my data buffer at element offset `lo` WITHOUT
    /// touching the rest (round 25: the allgather contribution placement).
    /// `fill_input` rewrites the WHOLE buffer and therefore RACES a fast
    /// peer's already-delivered foreign chunks — the own-chunk placement
    /// must be a targeted write (the ring never writes the receiver's own
    /// chunk, so this range is exclusively mine between collectives).
    fn write_data_at(&mut self, lo: usize, src: &[f32]) -> Result<(), RingError>;
    /// Copy of my data buffer.
    fn snapshot_data(&self) -> Result<Vec<f32>, RingError>;
    /// Overwrite the data buffer from `src` (the AllReduce bridge's
    /// copy-in; `src.len()` must equal the wire's element count).
    fn copy_in(&mut self, src: &[f32]) -> Result<(), RingError>;
    /// Copy the data buffer into `dst` (the AllReduce bridge's copy-out).
    fn copy_out(&self, dst: &mut [f32]) -> Result<(), RingError>;
    /// Drive transport progress for a grace period before process exit
    /// (UCX flushes the sender's notification AMs; the round-22 fabric
    /// lesson). In-process transports no-op.
    fn flush_grace(&mut self, _ms: u64) -> Result<(), RingError> {
        Ok(())
    }
}

/// Cross-collective monotone counters. Reusing a wire for several
/// collectives (bench) must NOT reset the ack word — a late in-flight ack
/// write from iteration k could then deadlock iteration k+1's gate — so
/// every counter continues monotonically. Fresh wires start at 0.
///
/// `out_base` numbers ALL segments this rank sends (notification tags);
/// `in_base` numbers all segments it receives — the PREDECESSOR's send
/// counter, which advances by this rank's recv count and therefore must be
/// tracked separately (schedule lengths differ across ranks when chunk
/// sizes are unequal); `rs_base` numbers only this rank's reduce-scatter
/// sends (the slot/ack discipline — the successor's ack counts RS segments
/// only, so slots must be indexed by the RS sequence, never by the global
/// tag); `ack_base` counts the RS segments consumed from the predecessor —
/// and, because the predecessor's per-round RS send count equals this
/// rank's per-round RS recv count, it is also exactly the predecessor's
/// current `rs_base`, which the receiver needs to mirror slot indices.
#[derive(Debug, Clone, Default)]
pub struct RingCtx {
    pub out_base: u64,
    pub in_base: u64,
    pub rs_base: u64,
    pub ack_base: u64,
    /// Arrival reorder buffer, PERSISTENT across collectives: UCX may
    /// deliver a future iteration's notification before the current one
    /// (bench iterations have no barrier), so a tag beyond this
    /// collective's range must be buffered for the next call, not
    /// rejected.
    pub pending: std::collections::BTreeSet<u64>,
}

#[derive(Debug, Clone, Copy)]
pub struct RingStats {
    pub segments_sent: usize,
    pub segments_recv: usize,
    pub spins: u64,
}

/// Run one allreduce on the wire's data buffer. Returns when every segment
/// is sent and every arrival consumed; `ctx` is advanced past this
/// collective.
///
/// `TEMPURA_RING_NO_BATCH=1` disables run coalescing (one segment per
/// post, the v1 protocol) — the round-24 bisect/A-B switch.
pub fn run_allreduce(
    w: &mut impl RingWire,
    cfg: &RingConfig,
    ctx: &mut RingCtx,
) -> Result<RingStats, RingError> {
    cfg.validate();
    if cfg.world == 1 {
        return Ok(RingStats {
            segments_sent: 0,
            segments_recv: 0,
            spins: 0,
        });
    }
    let my = send_schedule(cfg);
    let mut rcfg = cfg.clone();
    rcfg.rank = crate::schedule::predecessor(cfg.rank, cfg.world);
    let recv = send_schedule(&rcfg);
    // Schedule LENGTHS differ across ranks when chunk sizes are unequal
    // (remainder chunks): each rank's tag space is per-link — mine for
    // sends, my predecessor's for receives — and the two are only
    // consistent pairwise, never globally.
    let send_total = my.len();
    let recv_total = recv.len();
    let steps = crate::schedule::total_steps(cfg.world) as usize;
    // RS-prefix counts: rs_prefix[i] = RS segments among schedule[0..i] —
    // O(1) per-link RS sequence numbers for the slot/ack discipline.
    let rs_prefix = |sched: &[crate::schedule::Seg]| -> Vec<u64> {
        let mut p = Vec::with_capacity(sched.len() + 1);
        let mut c = 0u64;
        p.push(0);
        for s in sched {
            if s.phase == crate::schedule::Phase::ReduceScatter {
                c += 1;
            }
            p.push(c);
        }
        p
    };
    let my_rs = rs_prefix(&my);
    let recv_rs = rs_prefix(&recv);
    let mut recv_seg_done = vec![0u32; steps];
    let mut pending = std::mem::take(&mut ctx.pending);
    let mut next_send = 0usize;
    let mut next_recv = 0usize;
    let mut rs_consumed = ctx.ack_base;
    let mut spins = 0u64;
    let mut last_progress = std::time::Instant::now();
    let mut last_state = (next_send, next_recv);
    let _g_wall = crate::prof::time(crate::prof::COLLECTIVE_WALL);

    loop {
        if next_send >= send_total && next_recv >= recv_total {
            break;
        }
        if (next_send, next_recv) != last_state {
            last_state = (next_send, next_recv);
            last_progress = std::time::Instant::now();
        } else if last_progress.elapsed().as_secs() >= 10 {
            // Stall watchdog: a hang must be attributable, not just visible.
            eprintln!(
                "RING_STALL rank={} world={} next_send={}/{} next_recv={}/{} expected_tag={} outstanding={} ack={} rs_consumed={} pending={:?} recv_seg_done={:?}",
                cfg.rank, cfg.world, next_send, send_total, next_recv, recv_total,
                ctx.in_base + next_recv as u64, w.outstanding(), w.ack_value(),
                rs_consumed, pending, recv_seg_done
            );
            last_progress = std::time::Instant::now();
        }

        // Arrivals first: sends are gated on receive progress.
        while next_recv < recv_total {
            let expected = ctx.in_base + next_recv as u64;
            if pending.remove(&expected) {
                let seg = recv[next_recv];
                match seg.phase {
                    crate::schedule::Phase::ReduceScatter => {
                        // ack_base mirrors the predecessor's rs_base (they
                        // advance by the same per-round amount), so the
                        // sender's slot index is computable here.
                        let rs_idx = ctx.ack_base + recv_rs[next_recv];
                        let slot = (rs_idx % cfg.slots as u64) as usize;
                        w.reduce_stage_into_data(seg.elo, seg.ehi, slot)?;
                        rs_consumed += 1;
                        // NOTE (round 24): no per-arrival ack post — the
                        // loop-level `post_ack(rs_consumed)` below batches
                        // the reverse write once per spin (a merged
                        // notification can deliver many arrivals in one
                        // pass; one ack per pass is the ack-batching lever).
                        // Deadlock-safe: the outer loop always reaches the
                        // loop-level post_ack before blocking again.
                    }
                    crate::schedule::Phase::AllGather => {
                        // The predecessor wrote the range directly into our
                        // data buffer; nothing to fold.
                    }
                }
                recv_seg_done[seg.step as usize] += 1;
                crate::prof::tag_consumed(expected);
                next_recv += 1;
                continue;
            }
            match w.poll_arrival()? {
                Some(t) => {
                    // Stale/duplicate tags are protocol violations — fail
                    // loudly. FUTURE tags are legal and must be buffered
                    // for a later collective: consecutive collectives have
                    // no barrier, and a peer's step-0 sends for its NEXT
                    // collective are gated only by slot backpressure, so
                    // with MIXED shapes (prefill chunks then 1-token
                    // decode steps) the peer can sit more than one
                    // "iteration" ahead in tag space — an upper-bound
                    // window here deadlocked the decode leg (found on the
                    // GB10 gate, 2026-12-08). The reorder buffer is
                    // bounded by the peer's in-flight window (slots +
                    // MAX_OUTSTANDING + the data-dependency gate).
                    if t < expected {
                        return Err(RingError(format!(
                            "rank {}: stale arrival tag {} < {}",
                            cfg.rank, t, expected
                        )));
                    }
                    pending.insert(t);
                }
                None => break,
            }
        }

        // Sends, gated per RUN of coalescible segments (round 24): a run is
        // a maximal sequence of consecutive schedule segments of the SAME
        // step whose data dependencies are all satisfied and whose RS
        // segment sequence does not wrap the stage slots — contiguous in
        // the sender's buffer and at the receiver's destination, so the
        // transport can merge it into ONE write + ONE notification.
        // Gates: data dependency per segment, slot backpressure on the
        // run's LAST RS segment (monotone in rs_idx), req-object cap per
        // post (a run is one post).
        while next_send < send_total {
            let first = my[next_send];
            let dep_ok = |i: usize| -> bool {
                let seg = my[i];
                seg.step == 0 || recv_seg_done[(seg.step - 1) as usize] > seg.seg_idx
            };
            if !dep_ok(next_send) {
                break;
            }
            // Maximal coalescible run starting at next_send.
            let mut run_end = next_send;
            let no_batch = no_batch();
            while run_end < send_total {
                let seg = my[run_end];
                if run_end > next_send && (no_batch || seg.step != first.step) {
                    break;
                }
                {
                    // Concurrency cap: keep multiple runs of one chunk in
                    // flight instead of one giant write (the single-stream
                    // fix — see batch_segs()). usize::MAX = unlimited.
                    let cap = batch_segs();
                    if cap != usize::MAX && run_end >= next_send + cap {
                        break;
                    }
                }
                if !dep_ok(run_end) {
                    break;
                }
                if seg.phase == crate::schedule::Phase::ReduceScatter {
                    let rs_idx = ctx.rs_base + my_rs[run_end];
                    // Consecutive RS segments land in consecutive stage
                    // slots; stop before the slot-ring wrap so the run
                    // stays one contiguous remote range.
                    if run_end > next_send && (rs_idx % cfg.slots as u64) == 0 {
                        break;
                    }
                }
                run_end += 1;
            }
            // Slot backpressure: the run's last RS segment decides (the
            // gate is monotone in rs_idx); truncate to the longest prefix
            // whose last RS segment passes.
            while run_end > next_send {
                let last = my[run_end - 1];
                if last.phase != crate::schedule::Phase::ReduceScatter {
                    break;
                }
                let rs_idx = ctx.rs_base + my_rs[run_end - 1];
                if rs_idx >= cfg.slots as u64 && w.ack_value() < rs_idx + 1 - cfg.slots as u64 {
                    // ack < rs_idx - slots + 1: the slot this post would
                    // reuse (rs_idx % slots, last written at rs_idx -
                    // slots) is not yet reported consumed.
                    run_end -= 1;
                } else {
                    break;
                }
            }
            if run_end == next_send {
                // The run's first segment is itself ack-blocked.
                break;
            }
            if w.outstanding() >= MAX_OUTSTANDING {
                break;
            }
            let batch: Vec<(crate::schedule::Seg, SegmentDest)> = my[next_send..run_end]
                .iter()
                .enumerate()
                .map(|(k, &seg)| {
                    let dest = match seg.phase {
                        crate::schedule::Phase::ReduceScatter => {
                            let rs_idx = ctx.rs_base + my_rs[next_send] + k as u64;
                            SegmentDest::StageSlot((rs_idx % cfg.slots as u64) as usize)
                        }
                        crate::schedule::Phase::AllGather => SegmentDest::DataAt(seg.elo),
                    };
                    (seg, dest)
                })
                .collect();
            w.post_batch(&batch, ctx.out_base + next_send as u64)?;
            next_send = run_end;
        }

        // Completions + the deferred ack flush (post_ack no-ops when the
        // value is unchanged; retries when the ack pool frees up).
        w.post_ack(rs_consumed)?;
        let mut drained = true;
        while drained {
            drained = w.poll_completion()?;
        }

        spins += 1;
        if spins & 0xFFF == 0 {
            std::thread::yield_now();
        } else {
            std::hint::spin_loop();
        }
    }

    ctx.out_base += send_total as u64;
    ctx.in_base += recv_total as u64;
    ctx.rs_base += my_rs[send_total];
    ctx.ack_base = rs_consumed;
    ctx.pending = pending;
    Ok(RingStats {
        segments_sent: send_total,
        segments_recv: recv_total,
        spins,
    })
}

/// Run one ALLGATHER on the wire's data buffer (round 25): each rank's
/// contribution is its OWN chunk (`chunk_range(elems, rank, world)`,
/// pre-placed by the caller via `write_data_at`); on return every rank's
/// buffer holds ALL ranks' contributions in chunk order. Pure movement —
/// no reduction — so the result is a bit-exact COPY-GATHER.
///
/// ## WHY STAGE SLOTS (the round-25 race, found by the concurrent-test
/// suite)
///
/// The allreduce's protocol invariant is: a collective NEVER writes the
/// peer's DATA buffer unless the peer has joined the same collective
/// (step-0 reduce-scatter writes go to the peer's STAGE slots; the
/// allgather-phase data writes are dependency-gated on the peer's
/// arrivals). A naive allgather breaks that invariant — its step-0 send
/// is its OWN chunk, sendable immediately, landing directly in the
/// peer's data — so a rank that enters a SMALL allgather (e.g. the
/// 4-element argmax collective, chunk `[2..4)`) while the peer still
/// holds an unconsumed LARGER collective in its buffer (a `seq*hidden`
/// allreduce, chunk `[0..32)`) silently corrupts it. The fix routes
/// every allgather segment through the STAGE SLOTS with a COPY-fold on
/// arrival: the only writer of a rank's data buffer is the rank itself
/// (in its own driver loop, after it entered the collective), and the
/// existing slot/ack backpressure bounds the sender. Deadlock-free by
/// the same argument as the allreduce: a sender blocked on slots is
/// unblocked once the peer drains its prior collective and joins.
pub fn run_allgather(
    w: &mut impl RingWire,
    cfg: &RingConfig,
    ctx: &mut RingCtx,
) -> Result<RingStats, RingError> {
    cfg.validate();
    if cfg.world == 1 {
        return Ok(RingStats {
            segments_sent: 0,
            segments_recv: 0,
            spins: 0,
        });
    }
    let my = crate::schedule::allgather_schedule(cfg);
    let mut rcfg = cfg.clone();
    rcfg.rank = crate::schedule::predecessor(cfg.rank, cfg.world);
    let recv = crate::schedule::allgather_schedule(&rcfg);
    let send_total = my.len();
    let recv_total = recv.len();
    let steps = (cfg.world - 1) as usize;
    let mut recv_seg_done = vec![0u32; steps];
    let mut pending = std::mem::take(&mut ctx.pending);
    let mut next_send = 0usize;
    let mut next_recv = 0usize;
    let mut rs_consumed = ctx.ack_base;
    let mut spins = 0u64;
    let mut last_progress = std::time::Instant::now();
    let mut last_state = (next_send, next_recv);
    let _g_wall = crate::prof::time(crate::prof::COLLECTIVE_WALL);

    loop {
        if next_send >= send_total && next_recv >= recv_total {
            break;
        }
        if (next_send, next_recv) != last_state {
            last_state = (next_send, next_recv);
            last_progress = std::time::Instant::now();
        } else if last_progress.elapsed().as_secs() >= 10 {
            eprintln!(
                "RING_AG_STALL rank={} world={} next_send={}/{} next_recv={}/{} expected_tag={} outstanding={} ack={} rs_consumed={} pending={:?}",
                cfg.rank, cfg.world, next_send, send_total, next_recv, recv_total,
                ctx.in_base + next_recv as u64, w.outstanding(), w.ack_value(),
                rs_consumed, pending
            );
            last_progress = std::time::Instant::now();
        }

        // Arrivals first (sends are gated on receive progress): the
        // predecessor's segment sits in one of MY stage slots — copy it
        // into my data range (the copy-fold). The slot index mirrors the
        // sender's RS-space numbering (every AG segment counts, so the
        // prefix is just the segment index).
        while next_recv < recv_total {
            let expected = ctx.in_base + next_recv as u64;
            if pending.remove(&expected) {
                let seg = recv[next_recv];
                let rs_idx = ctx.ack_base + next_recv as u64;
                let slot = (rs_idx % cfg.slots as u64) as usize;
                w.copy_stage_into_data(seg.elo, seg.ehi, slot)?;
                rs_consumed += 1;
                recv_seg_done[seg.step as usize] += 1;
                crate::prof::tag_consumed(expected);
                next_recv += 1;
                continue;
            }
            match w.poll_arrival()? {
                Some(t) => {
                    if t < expected {
                        return Err(RingError(format!(
                            "rank {}: stale arrival tag {} < {}",
                            cfg.rank, t, expected
                        )));
                    }
                    pending.insert(t);
                }
                None => break,
            }
        }

        // Sends, gated per RUN of coalescible segments (the RS rules:
        // same step, deps satisfied, no slot-ring wrap so the run stays
        // one contiguous remote range, slot backpressure on the run's
        // last segment, MAX_OUTSTANDING cap).
        while next_send < send_total {
            let first = my[next_send];
            let dep_ok = |i: usize| -> bool {
                let seg = my[i];
                seg.step == 0 || recv_seg_done[(seg.step - 1) as usize] > seg.seg_idx
            };
            if !dep_ok(next_send) {
                break;
            }
            let mut run_end = next_send;
            let no_batch = no_batch();
            while run_end < send_total {
                let seg = my[run_end];
                if run_end > next_send && (no_batch || seg.step != first.step) {
                    break;
                }
                {
                    let cap = batch_segs();
                    if cap != usize::MAX && run_end >= next_send + cap {
                        break;
                    }
                }
                if !dep_ok(run_end) {
                    break;
                }
                // Consecutive segments land in consecutive stage slots;
                // stop before the slot-ring wrap.
                let rs_idx = ctx.rs_base + run_end as u64;
                if run_end > next_send && (rs_idx % cfg.slots as u64) == 0 {
                    break;
                }
                run_end += 1;
            }
            // Slot backpressure: the run's last segment decides (the gate
            // is monotone in rs_idx); truncate to the longest prefix
            // whose last segment passes.
            while run_end > next_send {
                let rs_idx = ctx.rs_base + (run_end - 1) as u64;
                if rs_idx >= cfg.slots as u64 && w.ack_value() < rs_idx + 1 - cfg.slots as u64 {
                    run_end -= 1;
                } else {
                    break;
                }
            }
            if run_end == next_send {
                // The run's first segment is itself ack-blocked.
                break;
            }
            if w.outstanding() >= MAX_OUTSTANDING {
                break;
            }
            let batch: Vec<(crate::schedule::Seg, SegmentDest)> = my[next_send..run_end]
                .iter()
                .enumerate()
                .map(|(k, &seg)| {
                    let rs_idx = ctx.rs_base + (next_send + k) as u64;
                    (
                        seg,
                        SegmentDest::StageSlot((rs_idx % cfg.slots as u64) as usize),
                    )
                })
                .collect();
            w.post_batch(&batch, ctx.out_base + next_send as u64)?;
            next_send = run_end;
        }

        // Completions + the ack flush (the allgather consumes slots, so
        // the ack chain advances exactly like the allreduce's).
        w.post_ack(rs_consumed)?;
        let mut drained = true;
        while drained {
            drained = w.poll_completion()?;
        }

        spins += 1;
        if spins & 0xFFF == 0 {
            std::thread::yield_now();
        } else {
            std::hint::spin_loop();
        }
    }

    ctx.out_base += send_total as u64;
    ctx.in_base += recv_total as u64;
    ctx.rs_base += send_total as u64;
    ctx.ack_base = rs_consumed;
    ctx.pending = pending;
    Ok(RingStats {
        segments_sent: send_total,
        segments_recv: recv_total,
        spins,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn world_one_is_identity_no_wire_calls() {
        // Exercises the early return without a wire: 0 steps, no posts.
        let cfg = RingConfig {
            rank: 0,
            world: 1,
            elems: 4,
            seg_elems: 2,
            slots: 2,
        };
        let mut ctx = RingCtx::default();
        let mut w = crate::mem::MemWorld::new(1, 4, 2, 2).wire(0);
        let stats = run_allreduce(&mut w, &cfg, &mut ctx).unwrap();
        assert_eq!(stats.segments_sent, 0);
    }

    /// Sequential collectives at VARYING elems on one wire pair — the
    /// round-23 AllReduce bridge's shape (a TP forward allreduces
    /// `seq_len * hidden` elements, and seq_len varies between prefill
    /// chunks and decode steps). The wire is allocated at the MAX shape;
    /// each call re-chunks at its own elems. Bit-exact vs the reference
    /// per call, tags/acks monotone across calls.
    #[test]
    fn sequential_collectives_varying_elems_on_one_wire() {
        let max = 64;
        for world in [2u32, 3] {
            let shapes = [64usize, 9, 33, 5, 64, 17];
            let world_us = world as usize;
            let mem = crate::mem::MemWorld::new(world_us, max, 7, 4);
            let mut wires: Vec<_> = (0..world).map(|r| mem.wire(r)).collect();
            let mut ctxs: Vec<_> = (0..world).map(|_| RingCtx::default()).collect();
            for (iter, &elems) in shapes.iter().enumerate() {
                assert!(elems >= world_us, "shape must leave nonempty chunks");
                let inputs: Vec<Vec<f32>> = (0..world_us)
                    .map(|r| {
                        (0..elems)
                            .map(|i| crate::schedule::prng_f32(iter as u64 * 1000 + 1, r as u32, i))
                            .collect()
                    })
                    .collect();
                let expected = crate::reference::ring_reference(&inputs);
                for r in 0..world_us {
                    wires[r].copy_in(&inputs[r]).unwrap();
                }
                // Ranks must run CONCURRENTLY: rank r's arrivals come from
                // its peers' sends (the in-process transport has no
                // background progress).
                let wire_refs: Vec<&mut crate::mem::MemWire> = wires.iter_mut().collect();
                let ctx_refs: Vec<&mut RingCtx> = ctxs.iter_mut().collect();
                std::thread::scope(|s| {
                    for (r, (w, c)) in wire_refs.into_iter().zip(ctx_refs).enumerate() {
                        let cfg = RingConfig {
                            rank: r as u32,
                            world,
                            elems,
                            seg_elems: 7,
                            slots: 4,
                        };
                        s.spawn(move || run_allreduce(w, &cfg, c).unwrap());
                    }
                });
                for r in 0..world_us {
                    let mut out = vec![0f32; elems];
                    wires[r].copy_out(&mut out).unwrap();
                    assert_eq!(
                        out, expected[r],
                        "world {world} iter {iter} elems {elems} rank {r}"
                    );
                }
            }
        }
    }

    /// Allgather over the in-process transport (round 25): each rank
    /// contributes its own chunk; the result must be the CHUNK-ORDER
    /// CONCATENATION of all ranks' contributions — bit-exact by
    /// construction (pure movement, no arithmetic). Sweeps world/shape/
    /// seg — including ragged chunk sizes (elems % world != 0) — and
    /// interleaves allgather calls with allreduce calls on ONE wire
    /// (mixed tag spaces + the persistent reorder buffer).
    #[test]
    fn allgather_matches_concatenation() {
        let max = 64;
        for world in [2u32, 3, 4] {
            for elems in [64usize, 9, 33, 5] {
                let mem = crate::mem::MemWorld::new(world as usize, max, 7, 4);
                let mut wires: Vec<_> = (0..world).map(|r| mem.wire(r)).collect();
                let mut ctxs: Vec<_> = (0..world).map(|_| RingCtx::default()).collect();
                // inputs[r] = rank r's own contribution (its chunk), placed
                // at chunk_range(elems, r, world) by the caller.
                let contribs: Vec<Vec<f32>> = (0..world as usize)
                    .map(|r| {
                        let (lo, hi) = crate::schedule::chunk_range(elems, r as u32, world);
                        (lo..hi)
                            .map(|i| crate::schedule::prng_f32(0x5EED_2026, r as u32, i))
                            .collect()
                    })
                    .collect();
                // expected: chunk c of every rank's buffer = contribs[c].
                let expected: Vec<Vec<f32>> = (0..world as usize)
                    .map(|_| {
                        let mut v = vec![0f32; elems];
                        for c in 0..world as usize {
                            let (lo, hi) = crate::schedule::chunk_range(elems, c as u32, world);
                            v[lo..hi].copy_from_slice(&contribs[c]);
                        }
                        v
                    })
                    .collect();
                for r in 0..world as usize {
                    let (lo, hi) = crate::schedule::chunk_range(elems, r as u32, world);
                    wires[r].fill_input(&|_rank, i| {
                        if i >= lo && i < hi {
                            contribs[r][i - lo]
                        } else {
                            0.0
                        }
                    });
                }
                let wire_refs: Vec<&mut crate::mem::MemWire> = wires.iter_mut().collect();
                let ctx_refs: Vec<&mut RingCtx> = ctxs.iter_mut().collect();
                std::thread::scope(|s| {
                    for (r, (w, c)) in wire_refs.into_iter().zip(ctx_refs).enumerate() {
                        let cfg = RingConfig {
                            rank: r as u32,
                            world,
                            elems,
                            seg_elems: 7,
                            slots: 4,
                        };
                        s.spawn(move || run_allgather(w, &cfg, c).unwrap());
                    }
                });
                for r in 0..world as usize {
                    let mut out = vec![0f32; elems];
                    wires[r].copy_out(&mut out).unwrap();
                    assert_eq!(
                        out, expected[r],
                        "AG world {world} elems {elems} rank {r}"
                    );
                }
            }
        }
    }

    /// Mixed collective sequence on one wire: allgather, allreduce,
    /// allgather — tags/acks stay consistent and both collectives are
    /// bit-exact vs their references (the TP forward's interleaving).
    #[test]
    fn allgather_interleaved_with_allreduce_on_one_wire() {
        let world = 2u32;
        let max = 48usize;
        let mem = crate::mem::MemWorld::new(world as usize, max, 8, 4);
        let mut wires: Vec<_> = (0..world).map(|r| mem.wire(r)).collect();
        let mut ctxs: Vec<_> = (0..world).map(|_| RingCtx::default()).collect();

        for (iter, &elems) in [48usize, 12, 48].iter().enumerate() {
            // allgather leg
            let contribs: Vec<Vec<f32>> = (0..2)
                .map(|r| {
                    let (lo, hi) = crate::schedule::chunk_range(elems, r, world);
                    (lo..hi)
                        .map(|i| crate::schedule::prng_f32(iter as u64 + 101, r, i))
                        .collect()
                })
                .collect();
            for r in 0..2 {
                let (lo, hi) = crate::schedule::chunk_range(elems, r as u32, world);
                wires[r].fill_input(&|_rank, i| {
                    if i >= lo && i < hi {
                        contribs[r][i - lo]
                    } else {
                        0.0
                    }
                });
            }
            // allreduce leg inputs (staged after)
            let ar_inputs: Vec<Vec<f32>> = (0..2)
                .map(|r| (0..elems).map(|i| crate::schedule::prng_f32(iter as u64 + 202, r as u32, i)).collect())
                .collect();
            let ar_expected = crate::reference::ring_reference(&ar_inputs);
            let ar_inputs_copy = ar_inputs.clone();
            let wire_refs: Vec<&mut crate::mem::MemWire> = wires.iter_mut().collect();
            let ctx_refs: Vec<&mut RingCtx> = ctxs.iter_mut().collect();
            std::thread::scope(|s| {
                for (r, (w, c)) in wire_refs.into_iter().zip(ctx_refs).enumerate() {
                    let ar_row = ar_inputs_copy[r].clone();
                    let cfg = RingConfig {
                        rank: r as u32,
                        world,
                        elems,
                        seg_elems: 8,
                        slots: 4,
                    };
                    s.spawn(move || {
                        run_allgather(w, &cfg, c).unwrap();
                        w.copy_in(&ar_row).unwrap();
                        run_allreduce(w, &cfg, c).unwrap();
                    });
                }
            });
            for r in 0..2 {
                let mut out = vec![0f32; elems];
                wires[r].copy_out(&mut out).unwrap();
                assert_eq!(out, ar_expected[r], "AR leg iter {iter} rank {r}");
            }
            // A TINY allgather immediately after the allreduce (the
            // round-25 race shape: the argmax collective, 4 elems, whose
            // chunk [2..4) overlaps the larger collective's unconsumed
            // [0..32) — a fast rank must not corrupt the peer's buffer
            // before it copied out; gated by the engine suite failing
            // ~50% pre-fix, this pins it at the driver level too).
            {
                let tiny = 4usize;
                let tc: Vec<Vec<f32>> = (0..2)
                    .map(|r| {
                        (0..2)
                            .map(|i| crate::schedule::prng_f32(iter as u64 + 404, r as u32, i))
                            .collect()
                    })
                    .collect();
                for r in 0..2 {
                    let (lo, hi) = crate::schedule::chunk_range(tiny, r as u32, world);
                    wires[r].write_data_at(lo, &tc[r]).unwrap();
                }
                let wire_refs: Vec<&mut crate::mem::MemWire> = wires.iter_mut().collect();
                let ctx_refs: Vec<&mut RingCtx> = ctxs.iter_mut().collect();
                std::thread::scope(|s| {
                    for (r, (w, c)) in wire_refs.into_iter().zip(ctx_refs).enumerate() {
                        let cfg = RingConfig {
                            rank: r as u32,
                            world,
                            elems: tiny,
                            seg_elems: 8,
                            slots: 4,
                        };
                        s.spawn(move || run_allgather(w, &cfg, c).unwrap());
                    }
                });
                for r in 0..2 {
                    let mut out = vec![0f32; tiny];
                    wires[r].copy_out(&mut out).unwrap();
                    let mut exp = vec![0f32; tiny];
                    exp[..2].copy_from_slice(&tc[0]);
                    exp[2..].copy_from_slice(&tc[1]);
                    assert_eq!(out, exp, "tiny-AG-after-AR iter {iter} rank {r}");
                }
            }
            // a second allgather after the allreduce (tags continue)
            let contribs2: Vec<Vec<f32>> = (0..2)
                .map(|r| {
                    let (lo, hi) = crate::schedule::chunk_range(elems, r, world);
                    (lo..hi)
                        .map(|i| crate::schedule::prng_f32(iter as u64 + 303, r, i))
                        .collect()
                })
                .collect();
            for r in 0..2 {
                let (lo, hi) = crate::schedule::chunk_range(elems, r as u32, world);
                wires[r].fill_input(&|_rank, i| {
                    if i >= lo && i < hi {
                        contribs2[r][i - lo]
                    } else {
                        0.0
                    }
                });
            }
            let wire_refs: Vec<&mut crate::mem::MemWire> = wires.iter_mut().collect();
            let ctx_refs: Vec<&mut RingCtx> = ctxs.iter_mut().collect();
            std::thread::scope(|s| {
                for (r, (w, c)) in wire_refs.into_iter().zip(ctx_refs).enumerate() {
                    let cfg = RingConfig {
                        rank: r as u32,
                        world,
                        elems,
                        seg_elems: 8,
                        slots: 4,
                    };
                    s.spawn(move || run_allgather(w, &cfg, c).unwrap());
                }
            });
            for r in 0..2 {
                let mut out = vec![0f32; elems];
                wires[r].copy_out(&mut out).unwrap();
                let mut exp = vec![0f32; elems];
                for c in 0..2 {
                    let (lo, hi) = crate::schedule::chunk_range(elems, c as u32, world);
                    exp[lo..hi].copy_from_slice(&contribs2[c]);
                }
                assert_eq!(out, exp, "AG-after-AR iter {iter} rank {r}");
            }
        }
    }
}

