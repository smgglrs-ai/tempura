//! # ep — the expert-parallel run bridge (EP round 29)
//!
//! v1 scope: the MoE SUBRVIERS of the qwen4exp CPU forward — attention
//! and every non-MoE sublayer run REPLICATED on every rank (identical
//! bytes by forward-determinism, the same class the TP rounds depend
//! on); the MoE sublayer runs EP: replicated routing, home-rank
//! DISPATCH of token rows to their experts' owners, per-rank expert
//! compute over the rank-local expert block, and the ordered-chain
//! COMBINE (one f32 add per (token, expert) in ascending expert-id
//! order — mono `moe_ffn`'s exact sequence, so EP ≡ mono BIT-EXACT by
//! construction; the shared expert is replicated and adds last, as in
//! mono). Composition with TP (attention/head sharding) is the recorded
//! follow-up.
//!
//! The collective mechanics live in `tp_ring::alltoall` (wire-generic
//! driver + in-process transport, unit-gated vs the order-faithful
//! reference); this module is the engine bridge: [`EpExchange`] is the
//! two-call surface `moe_ffn_ep` drives, [`EpRun<W: A2aWire>`] the
//! concrete run for any transport (tests: [`tp_ring::alltoall::MemA2a`];
//! the GB10 gate: the UvWire A2A extension).
//!
//! Capacity v1: NO-DROP — group sizes are bounded by the batch
//! (`max_rows` at bind), the transport stage is a backpressured slot
//! ring, and a slow receiver never loses data (senders stall). Drop /
//! capacity semantics (the vLLM/Megatron wart and its quality cost) are
//! the recorded follow-up.

use crate::tp::TpError;
use tp_ring::alltoall::{self as a2a, A2aCtx, A2aWire, DispatchGroup};

/// The MoE-side surface of an EP run (object-safe; `moe_ffn_ep` calls it).
pub trait EpExchange {
    /// PHASE 1: ship my home rows (`t % world == rank`) to the owner rank
    /// of each selected expert; fill `rows_out` (m×h) with the AUTHORITA-
    /// TIVE row for every token: the received bytes for foreign-homed
    /// tokens, the local row for my-homed tokens. Every rank calls this
    /// once per MoE layer (lockstep round).
    fn dispatch(
        &mut self,
        input: &[f32],
        m: usize,
        n_experts: usize,
        selected: &[Vec<usize>],
        rows_out: &mut [f32],
    ) -> Result<(), TpError>;

    /// PHASE 2: the ordered combine. `items` = my block's (token,
    /// contribution-row) list IN ASCENDING EXPERT ORDER (the caller's
    /// contract — block placement makes that mono's per-token add
    /// sequence); every rank ends with the identical folded sum in
    /// `out` (m×h).
    fn combine(
        &mut self,
        m: usize,
        items: &[(usize, Vec<f32>)],
        out: &mut [f32],
    ) -> Result<(), TpError>;

    /// ROUND 30 (composed TP+EP): the COPY-GATHER — every rank posts its
    /// `segment` (identical content to all peers) as one dispatch round;
    /// `envelope` (`world * segment.len()`) assembles the segments in
    /// RANK order (pure copies, no arithmetic — bit-exact by
    /// construction, the round-25 allgather discipline). This is the
    /// composed forward's ONLY TP-side collective: it rides the SAME
    /// A2aWire and the same ordered-meta discipline as dispatch/combine
    /// (one protocol family, one pending-buffer — the ring machinery is
    /// NOT exercised concurrently, which no wire has been gated for).
    fn gather(&mut self, segment: &[f32], envelope: &mut [f32]) -> Result<(), TpError>;

    /// Cumulative wire-volume counters (posted, received) — the honest
    /// dispatch/combine byte measurements.
    fn wire_bytes(&self) -> (u64, u64);
    /// Item count folded by THIS rank (per-rank expert-load skew
    /// telemetry: (token, expert) compute-rows handled).
    fn rank_items(&self) -> u64;
    /// THIS rank's expert block (lo, hi) — block placement.
    fn block(&self) -> (usize, usize);
    /// (rank, world).
    fn rank_world(&self) -> (u32, u32);
}

/// A rank's EP run over any [`A2aWire`].
pub struct EpRun<W: A2aWire> {
    pub wire: W,
    pub ctx: A2aCtx,
    pub rank: u32,
    pub world: u32,
    /// hidden size (f32 elements per row)
    pub row_elems: usize,
    /// transport segment size (stage slot granularity)
    pub seg_bytes: usize,
    /// stage slots per (link, direction)
    pub slots: usize,
    /// the batch bound (max tokens per forward)
    pub max_rows: usize,
    bytes_posted: u64,
    bytes_recv: u64,
    /// (token, expert) compute-rows handled by this rank (load skew)
    rank_items: u64,
    block_lo: usize,
    block_hi: usize,
}

impl<W: A2aWire> EpRun<W> {
    pub fn new(
        wire: W,
        rank: u32,
        world: u32,
        n_experts: usize,
        row_elems: usize,
        max_rows: usize,
        seg_bytes: usize,
        slots: usize,
    ) -> Self {
        assert!(world >= 1 && rank < world, "bad rank/world");
        let (lo, hi) = a2a::expert_block(n_experts, rank, world);
        let mut r = EpRun {
            wire,
            ctx: A2aCtx::new(world),
            rank,
            world,
            row_elems,
            seg_bytes,
            slots,
            max_rows,
            bytes_posted: 0,
            bytes_recv: 0,
            rank_items: 0,
            block_lo: lo,
            block_hi: hi,
        };
        r.check_capacity(max_rows);
        r
    }

    fn check_capacity(&self, m: usize) {
        let need = a2a::frame_len(m, self.row_elems);
        assert!(
            self.slots * self.seg_bytes >= need,
            "EP: stage ring {} B < the worst-case group {} B (m={m}) — raise slots/seg_bytes",
            self.slots * self.seg_bytes,
            need
        );
    }

    fn cfg_for(&self, m: usize) -> a2a::A2aConfig {
        let c = a2a::A2aConfig {
            rank: self.rank,
            world: self.world,
            max_rows: m.max(1),
            row_elems: self.row_elems,
            seg_bytes: self.seg_bytes,
            slots: self.slots,
        };
        c.validate();
        c
    }

    /// The rank's expert block (lo, hi).
    pub fn expert_block(&self) -> (usize, usize) {
        (self.block_lo, self.block_hi)
    }
}

impl<W: A2aWire> EpExchange for EpRun<W> {
    fn dispatch(
        &mut self,
        input: &[f32],
        m: usize,
        n_experts: usize,
        selected: &[Vec<usize>],
        rows_out: &mut [f32],
    ) -> Result<(), TpError> {
        let h = self.row_elems;
        let cfg = self.cfg_for(m);
        // rows_out starts as the LOCAL copy (my-homed + unrouted tokens);
        // arrivals overwrite the foreign-homed rows.
        rows_out[..m * h].copy_from_slice(&input[..m * h]);
        let sel_refs: Vec<&[usize]> = selected.iter().map(|s| s.as_slice()).collect();
        let targets = a2a::dispatch_targets(n_experts, self.world, self.rank, &sel_refs);
        // ROUND 34: the group rows are a GATHER spec over `input` — the
        // zero-copy post writes each shipped row straight into the wire's
        // send slots (and the copy arm regathers the identical bytes in
        // the driver); the per-peer rows Vec is gone.
        let mut owned: Vec<(u32, Vec<u32>)> = Vec::new();
        for (dst, toks) in targets.iter().enumerate() {
            if dst == self.rank as usize {
                continue;
            }
            let ids: Vec<u32> = toks.iter().map(|&t| t as u32).collect();
            owned.push((dst as u32, ids));
        }
        for dst in 0..self.world {
            if dst == self.rank {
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
                rows: a2a::RowsSource::Gather {
                    input,
                    row_elems: h,
                },
            })
            .collect();
        let arrived =
            a2a::run_dispatch(&mut self.wire, &cfg, &mut self.ctx, &groups).map_err(tp_err)?;
        self.bytes_posted += self.ctx.bytes_posted;
        self.ctx.bytes_posted = 0;
        let mut recv = 0u64;
        for g in &arrived {
            recv += a2a::frame_len(g.ids.len(), g.row_elems) as u64;
            for (i, &t) in g.ids.iter().enumerate() {
                rows_out[t as usize * h..(t as usize + 1) * h]
                    .copy_from_slice(&g.rows[i * h..(i + 1) * h]);
            }
        }
        self.bytes_recv += recv;
        Ok(())
    }

    fn combine(
        &mut self,
        m: usize,
        items: &[(usize, Vec<f32>)],
        out: &mut [f32],
    ) -> Result<(), TpError> {
        let h = self.row_elems;
        let cfg = self.cfg_for(m);
        self.rank_items += items.len() as u64;
        self.ctx.bytes_posted = 0;
        a2a::run_ordered_combine(
            &mut self.wire,
            &cfg,
            &mut self.ctx,
            m,
            h,
            &mut |acc: &mut [f32]| {
                for (t, row) in items {
                    for j in 0..h {
                        acc[t * h + j] += row[j];
                    }
                }
            },
            &mut out[..m * h],
        )
        .map_err(tp_err)?;
        self.bytes_posted += self.ctx.bytes_posted;
        self.ctx.bytes_posted = 0;
        Ok(())
    }

    fn wire_bytes(&self) -> (u64, u64) {
        (self.bytes_posted, self.bytes_recv)
    }

    fn rank_items(&self) -> u64 {
        self.rank_items
    }
    fn block(&self) -> (usize, usize) {
        (self.block_lo, self.block_hi)
    }
    fn rank_world(&self) -> (u32, u32) {
        (self.rank, self.world)
    }

    fn gather(&mut self, segment: &[f32], envelope: &mut [f32]) -> Result<(), TpError> {
        let seg = segment.len();
        let world = self.world as usize;
        debug_assert_eq!(
            envelope.len(),
            world * seg,
            "gather envelope is world * segment"
        );
        if world == 1 {
            envelope.copy_from_slice(segment);
            return Ok(());
        }
        // one row of width `seg` (the dispatch frames' row width is a
        // per-call framing parameter, not a wire property; the capacity
        // check below sizes THIS frame against the stage).
        let cfg = a2a::A2aConfig {
            rank: self.rank,
            world: self.world,
            max_rows: 1,
            row_elems: seg.max(1),
            seg_bytes: self.seg_bytes,
            slots: self.slots,
        };
        let need = a2a::frame_len(1, seg);
        assert!(
            self.slots * self.seg_bytes >= need,
            "EP gather: stage ring {} B < the gather frame {} B — raise slots/seg_bytes",
            self.slots * self.seg_bytes,
            need
        );
        if seg == 0 {
            return Ok(());
        }
        let mut groups: Vec<DispatchGroup> = Vec::with_capacity(world - 1);
        for dst in 0..world as u32 {
            if dst == self.rank {
                continue;
            }
            groups.push(DispatchGroup {
                dst,
                ids: &[0],
                rows: a2a::RowsSource::Contig(segment),
            });
        }
        let arrived =
            a2a::run_dispatch(&mut self.wire, &cfg, &mut self.ctx, &groups).map_err(tp_err)?;
        self.bytes_posted += self.ctx.bytes_posted;
        self.ctx.bytes_posted = 0;
        // assemble in RANK order: my slot, then each peer's by src
        envelope[self.rank as usize * seg..(self.rank as usize + 1) * seg].copy_from_slice(segment);
        let mut recv = 0u64;
        for m in &arrived {
            recv += a2a::frame_len(m.ids.len(), m.row_elems) as u64;
            let base = m.src as usize * seg;
            envelope[base..base + seg].copy_from_slice(&m.rows[..seg]);
        }
        self.bytes_recv += recv;
        Ok(())
    }
}

fn tp_err(e: tp_ring::alltoall::A2aError) -> TpError {
    TpError(format!("ep: {e}"))
}
