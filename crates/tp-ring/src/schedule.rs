//! Pure ring-topology math: chunk boundaries, segmentation, send schedules.
//!
//! No I/O, no clocks — everything here is deterministic given
//! (`rank`, `world`, `elems`, `seg_elems`) and is computed identically on
//! every rank, which is what lets a receiver mirror its predecessor's send
//! schedule from local information alone.

/// Buffer-chunking + pipelining parameters. Must be identical across all
/// ranks of a ring (the bootstrap coordinator enforces this).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RingConfig {
    pub rank: u32,
    pub world: u32,
    /// f32 elements per rank buffer.
    pub elems: usize,
    /// Max elements per pipelining segment.
    pub seg_elems: usize,
    /// Stage slots per link (reduce-scatter backpressure window).
    pub slots: usize,
}

impl RingConfig {
    pub fn validate(&self) {
        assert!(self.world >= 1, "world must be >= 1");
        assert!(
            self.rank < self.world,
            "rank {} out of world {}",
            self.rank,
            self.world
        );
        assert!(self.seg_elems >= 1, "seg_elems must be >= 1");
        assert!(
            self.slots >= 2,
            "slots must be >= 2 (slot-reuse safety window)"
        );
        if self.world > 1 {
            assert!(
                self.elems >= self.world as usize,
                "elems {} < world {} leaves empty chunks",
                self.elems,
                self.world
            );
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    ReduceScatter,
    AllGather,
}

/// One sendable unit: a contiguous element range of one chunk at one step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Seg {
    /// Global step, `0..2*world-3` (RS steps first, then AG).
    pub step: u32,
    pub phase: Phase,
    pub chunk: u32,
    /// Segment index within (step, chunk) — also the recv-gate key.
    pub seg_idx: u32,
    /// Element range in the rank's data buffer.
    pub elo: usize,
    pub ehi: usize,
}

pub fn successor(rank: u32, world: u32) -> u32 {
    (rank + 1) % world
}

pub fn predecessor(rank: u32, world: u32) -> u32 {
    (rank + world - 1) % world
}

pub fn total_steps(world: u32) -> u32 {
    if world <= 1 {
        0
    } else {
        2 * world - 2
    }
}

/// The load-bearing identity: at global step `t`, rank `r` sends chunk
/// `(r - t) mod N`. Covers both phases; rank `r`'s arrival at step `t` is
/// `send_chunk(predecessor(r), t) = (r-1-t) mod N`, the chunk `r` itself
/// sends at step `t+1`.
pub fn send_chunk(rank: u32, step: u32, world: u32) -> u32 {
    (rank + world - (step % world)) % world
}

pub fn phase_at(step: u32, world: u32) -> Phase {
    if step < world - 1 {
        Phase::ReduceScatter
    } else {
        Phase::AllGather
    }
}

/// Chunk `chunk`'s element range; remainder elements go to the first
/// chunks. Chunks partition `[0, elems)`.
pub fn chunk_range(elems: usize, chunk: u32, world: u32) -> (usize, usize) {
    let n = world as usize;
    let c = chunk as usize;
    let base = elems / n;
    let rem = elems % n;
    let lo = c * base + c.min(rem);
    let size = base + usize::from(c < rem);
    (lo, lo + size)
}

/// Max chunk size over all chunks (upper bound on a segment).
pub fn max_chunk_elems(elems: usize, world: u32) -> usize {
    let n = world as usize;
    elems / n + usize::from(elems % n > 0)
}

/// Largest segment this config will ever produce — the stage slot size.
pub fn max_seg_elems(cfg: &RingConfig) -> usize {
    if cfg.world <= 1 {
        0
    } else {
        cfg.seg_elems.min(max_chunk_elems(cfg.elems, cfg.world))
    }
}

/// The ordered send schedule of `cfg.rank`: every segment it posts to its
/// successor, in posting order. The schedule of `predecessor(r)` is exactly
/// what `r` receives, in arrival order.
///
/// Counts first, then fills by index — no reallocation paths (Kani-friendly;
/// the push-grow variants exploded CBMC).
pub fn send_schedule(cfg: &RingConfig) -> Vec<Seg> {
    let mut out = Vec::new();
    if cfg.world <= 1 {
        return out;
    }
    let steps = total_steps(cfg.world);
    let zero = Seg {
        step: 0,
        phase: Phase::ReduceScatter,
        chunk: 0,
        seg_idx: 0,
        elo: 0,
        ehi: 0,
    };
    let mut total = 0usize;
    for step in 0..steps {
        let chunk = send_chunk(cfg.rank, step, cfg.world);
        let (lo, hi) = chunk_range(cfg.elems, chunk, cfg.world);
        total += (hi - lo).div_ceil(cfg.seg_elems);
    }
    let mut out = vec![zero; total];
    let mut i = 0usize;
    for step in 0..steps {
        let chunk = send_chunk(cfg.rank, step, cfg.world);
        let (lo, hi) = chunk_range(cfg.elems, chunk, cfg.world);
        let phase = phase_at(step, cfg.world);
        let mut seg_idx = 0u32;
        let mut slo = lo;
        while slo < hi {
            let shi = (slo + cfg.seg_elems).min(hi);
            out[i] = Seg {
                step,
                phase,
                chunk,
                seg_idx,
                elo: slo,
                ehi: shi,
            };
            i += 1;
            seg_idx += 1;
            slo = shi;
        }
    }
    assert_eq!(i, total);
    out
}

/// The allgather-only send schedule (round 25): `world - 1` steps, every
/// segment `AllGather` — at step `s` rank `r` sends chunk
/// `send_chunk(r, s) = (r - s) mod N` (its OWN chunk at `s = 0`, then the
/// chunk received at the previous step). After `world - 1` steps every rank
/// holds every rank's contribution — pure movement, no reduction, so the
/// result is BIT-EXACT COPY-GATHER (the vocab-parallel lm_head/embedding
/// primitive; see `driver::run_allgather`).
pub fn allgather_schedule(cfg: &RingConfig) -> Vec<Seg> {
    if cfg.world <= 1 {
        return Vec::new();
    }
    let steps = cfg.world - 1;
    let zero = Seg {
        step: 0,
        phase: Phase::AllGather,
        chunk: 0,
        seg_idx: 0,
        elo: 0,
        ehi: 0,
    };
    let mut total = 0usize;
    for step in 0..steps {
        let chunk = send_chunk(cfg.rank, step, cfg.world);
        let (lo, hi) = chunk_range(cfg.elems, chunk, cfg.world);
        total += (hi - lo).div_ceil(cfg.seg_elems);
    }
    let mut out = vec![zero; total];
    let mut i = 0usize;
    for step in 0..steps {
        let chunk = send_chunk(cfg.rank, step, cfg.world);
        let (lo, hi) = chunk_range(cfg.elems, chunk, cfg.world);
        let mut seg_idx = 0u32;
        let mut slo = lo;
        while slo < hi {
            let shi = (slo + cfg.seg_elems).min(hi);
            out[i] = Seg {
                step,
                phase: Phase::AllGather,
                chunk,
                seg_idx,
                elo: slo,
                ehi: shi,
            };
            i += 1;
            seg_idx += 1;
            slo = shi;
        }
    }
    assert_eq!(i, total);
    out
}

/// A cheap deterministic f32 in [1, 2) from a u64 stream — mantissa-random,
/// so summation-order rounding differences are actually observable.
pub fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

pub fn prng_f32(seed: u64, rank: u32, idx: usize) -> f32 {
    let mut s =
        seed ^ (rank as u64).wrapping_mul(0x100000001B3) ^ (idx as u64).wrapping_mul(0xDEADBEEF);
    f32::from_bits((127u32 << 23) | (splitmix64(&mut s) & 0x7F_FFFF) as u32)
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    fn chunk_range_bounds() {
        let world: u32 = kani::any_where(|w| *w >= 2 && *w <= 4);
        let elems: usize = kani::any_where(|e| *e >= world as usize && *e <= 16);
        let chunk: u32 = kani::any_where(|c| *c < world);
        let (lo, hi) = chunk_range(elems, chunk, world);
        assert!(lo <= hi && hi <= elems);
    }

    #[kani::proof]
    fn allgather_schedule_fixed_dims_partition() {
        // Fixed dims + pure integer arithmetic ONLY (the round-9 pattern —
        // symbolic-sized Vec allocation is the documented CBMC wall).
        // world=3, elems=12, seg=5: chunk sizes 4/4/4; segments per chunk
        // ceil(4/5)=1. Schedule length must be 2 steps x 1 seg = 2.
        let cfg = RingConfig { rank: 1, world: 3, elems: 12, seg_elems: 5, slots: 2 };
        let sched = allgather_schedule(&cfg);
        assert_eq!(sched.len(), 2);
        for seg in &sched {
            assert!(seg.elo <= seg.ehi && seg.ehi <= 12);
            assert_eq!(seg.phase, Phase::AllGather);
            assert!(seg.step < 2);
        }
        // step 0 sends the rank's own chunk, step 1 the received one.
        assert_eq!(sched[0].chunk, 1);
        assert_eq!(sched[1].chunk, 0);
    }

    // send_schedule_in_bounds was REMOVED 2026-12-08 after it drove CBMC to
    // 111 GB on the shared fishtank box (killed by the user; a restart was
    // killed by the orchestrator). Root cause: four symbolic dims feeding a
    // SYMBOLIC-SIZED Vec allocation (`vec![zero; total]`) plus nested loops
    // with symbolic trip counts — 2.4M-step SSA, 72k VCCs, propositional
    // reduction explosion. The count-then-fill restructure removed the
    // push-grow paths but NOT the symbolic-size allocation, which is the
    // blow-up class (the documented UPDATE 4-18 walls, re-learned). The
    // schedule composition is NOT Kani-verified: it is covered by the
    // exhaustive unit gates (partition/coverage/alignment properties +
    // driver bit-exactness vs the order-faithful reference, N=2..4 across
    // shapes) and the fabric bit-exact gates. Any future schedule harness
    // must be fixed-dims pure-integer (round-9 pattern) and run under the
    // memory cap.
}
