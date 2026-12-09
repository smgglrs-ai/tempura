//! Unit gates for the ring (no NIXL needed): pure-schedule properties,
//! the order-faithful reference, and the FULL driver over the in-process
//! transport, bit-exact vs the reference for N=2..4 across shapes.

use std::thread;

use tp_ring::driver::{run_allreduce, RingCtx, RingWire};
use tp_ring::mem::{MemWire, MemWorld};
use tp_ring::reference::{naive_sum, ring_reference};
use tp_ring::schedule::{
    chunk_range, max_chunk_elems, max_seg_elems, phase_at, prng_f32, send_chunk, send_schedule,
    total_steps, Phase, RingConfig,
};

fn cfg_for(world: u32, elems: usize, seg_elems: usize, slots: usize) -> RingConfig {
    RingConfig {
        rank: 0,
        world,
        elems,
        seg_elems,
        slots,
    }
}

// -- schedule ----------------------------------------------------------------

#[test]
fn chunks_partition_the_buffer() {
    for &world in &[2u32, 3, 4, 5] {
        for &elems in &[8usize, 33, 100, 257] {
            let mut covered = vec![false; elems];
            for c in 0..world {
                let (lo, hi) = chunk_range(elems, c, world);
                assert!(
                    lo < hi || (world as usize > elems),
                    "empty chunk {} world {} elems {}",
                    c,
                    world,
                    elems
                );
                for x in covered.iter_mut().take(hi).skip(lo) {
                    assert!(!*x, "overlapping chunk");
                    *x = true;
                }
            }
            assert!(covered.iter().all(|&x| x), "gap in chunk cover");
            assert_eq!(
                max_chunk_elems(elems, world),
                (0..world)
                    .map(|c| chunk_range(elems, c, world).1 - chunk_range(elems, c, world).0)
                    .max()
                    .unwrap()
            );
        }
    }
}

#[test]
fn send_chunk_identity_holds() {
    // send_chunk(r, t+1) == send_chunk(pred(r), t): the chunk I send next is
    // exactly the chunk my predecessor sends me now.
    for &world in &[2u32, 3, 4, 7] {
        for r in 0..world {
            let p = (r + world - 1) % world;
            for t in 0..total_steps(world) {
                assert_eq!(
                    send_chunk(r, t + 1, world),
                    send_chunk(p, t, world),
                    "world {} r {} t {}",
                    world,
                    r,
                    t
                );
            }
        }
    }
}

#[test]
fn schedule_partitions_and_covers() {
    for &world in &[2u32, 3, 4] {
        for &elems in &[16usize, 35, 128] {
            for &seg in &[1usize, 3, 100] {
                for r in 0..world {
                    let cfg = RingConfig {
                        rank: r,
                        world,
                        elems,
                        seg_elems: seg,
                        slots: 4,
                    };
                    let sched = send_schedule(&cfg);
                    // every step's segments partition that step's chunk
                    let mut t = u32::MAX;
                    let mut chunk = u32::MAX;
                    let mut acc: Vec<(usize, usize)> = Vec::new();
                    let flush = |step: u32, chunk: u32, acc: &mut Vec<(usize, usize)>| {
                        if acc.is_empty() {
                            return;
                        }
                        acc.sort();
                        let (lo, mut hi) = acc[0];
                        for &(a, b) in &acc[1..] {
                            assert_eq!(a, hi, "gap inside step {} chunk {}", step, chunk);
                            hi = b;
                        }
                        assert_eq!(
                            (lo, hi),
                            chunk_range(elems, chunk, world),
                            "step {} chunk {} span",
                            step,
                            chunk
                        );
                        acc.clear();
                    };
                    for s in &sched {
                        if s.step != t {
                            flush(t, chunk, &mut acc);
                            t = s.step;
                            chunk = s.chunk;
                        }
                        assert_eq!(s.chunk, chunk);
                        acc.push((s.elo, s.ehi));
                    }
                    flush(t, chunk, &mut acc);
                    assert_eq!(sched[0].step, 0);
                    assert_eq!(sched.last().unwrap().step, total_steps(world) - 1);
                    assert_eq!(sched[0].phase, Phase::ReduceScatter);
                    assert_eq!(sched.last().unwrap().phase, Phase::AllGather);
                }
            }
        }
    }
}

#[test]
fn max_seg_matches_schedule() {
    let cfg = cfg_for(3, 35, 8, 4);
    let m = max_seg_elems(&cfg);
    for r in 0..3 {
        let c = RingConfig {
            rank: r,
            ..cfg.clone()
        };
        assert!(send_schedule(&c).iter().all(|s| s.ehi - s.elo <= m));
    }
    assert!(m <= 8);
}

#[test]
fn phase_boundary() {
    for &world in &[2u32, 3, 5] {
        for t in 0..total_steps(world) {
            assert_eq!(phase_at(t, world) == Phase::ReduceScatter, t < world - 1);
        }
    }
}

// -- reference -----------------------------------------------------------------

#[test]
fn reference_is_order_faithful_rotation_sum() {
    // Element e of chunk c is summed x_c + x_{c+1} + ... starting at rank c.
    // Naive summation starts at rank 0 for every element — the two disagree
    // in f32 rounding, which is exactly why the ring is gated against the
    // rotation order, not naive order.
    let seed = 0xABCD;
    for &world in &[2u32, 3, 4, 5] {
        let elems = world as usize * 3 + 1; // remainder chunks
        let inputs: Vec<Vec<f32>> = (0..world)
            .map(|r| (0..elems).map(|i| prng_f32(seed, r, i)).collect())
            .collect();
        let out = ring_reference(&inputs);
        for r in 0..world {
            for c in 0..world {
                let (lo, hi) = chunk_range(elems, c, world);
                for k in lo..hi {
                    let start = c as usize;
                    let mut acc = inputs[start][k];
                    for j in 1..world as usize {
                        acc += inputs[(start + j) % world as usize][k];
                    }
                    assert_eq!(
                        out[r as usize][k].to_bits(),
                        acc.to_bits(),
                        "world {} rank {} chunk {} elem {}: reference is not the rotation sum",
                        world,
                        r,
                        c,
                        k
                    );
                }
            }
        }
    }
}

#[test]
fn reference_vs_naive_is_tolerance_class_not_bit_exact() {
    // The honesty gate: record the gap. It must be small but (for mantissa
    // random inputs in [1,2)) it must also be NONZERO somewhere — otherwise
    // the test cannot distinguish order-faithful from naive gating.
    let seed = 0x1234;
    let mut max_abs = 0f64;
    let mut any_bit_diff = false;
    for &world in &[2u32, 3, 4] {
        let elems = 997;
        let inputs: Vec<Vec<f32>> = (0..world)
            .map(|r| (0..elems).map(|i| prng_f32(seed, r, i)).collect())
            .collect();
        let out = ring_reference(&inputs)[0].clone();
        let naive = naive_sum(&inputs);
        for k in 0..elems {
            let d = (out[k] - naive[k]).abs() as f64;
            max_abs = max_abs.max(d);
            any_bit_diff |= out[k].to_bits() != naive[k].to_bits();
        }
    }
    eprintln!("reference-vs-naive max |diff| = {max_abs:e}");
    assert!(
        max_abs < 1e-4,
        "reference drifted from naive beyond tolerance class"
    );
    assert!(
        any_bit_diff,
        "inputs too coarse to distinguish summation orders — widen the prng"
    );
}

// -- driver over the in-process transport ---------------------------------------

fn run_mem_case(world: u32, elems: usize, seg_elems: usize, slots: usize, seed: u64) {
    let slot_elems = max_seg_elems(&cfg_for(world, elems, seg_elems, slots));
    let world_obj = MemWorld::new(world as usize, elems, slot_elems, slots);
    let inputs: Vec<Vec<f32>> = (0..world)
        .map(|r| (0..elems).map(|i| prng_f32(seed, r, i)).collect())
        .collect();
    let expected = ring_reference(&inputs);

    let mut handles = Vec::new();
    for r in 0..world {
        let mut wire = world_obj.wire(r);
        let cfg = RingConfig {
            rank: r,
            world,
            elems,
            seg_elems,
            slots,
        };
        let exp = expected[r as usize].clone();
        handles.push(thread::spawn(move || {
            let mut ctx = RingCtx::default();
            wire.fill_input(&|rr, i| prng_f32(seed, rr, i)).unwrap();
            run_allreduce(&mut wire, &cfg, &mut ctx).unwrap();
            let got = wire.snapshot_data().unwrap();
            for k in 0..exp.len() {
                assert_eq!(
                    got[k].to_bits(),
                    exp[k].to_bits(),
                    "world {} rank {} elem {} (cfg seg {} slots {})",
                    world,
                    r,
                    k,
                    seg_elems,
                    slots
                );
            }
        }));
    }
    for h in handles {
        h.join().expect("rank thread panicked");
    }
}

#[test]
fn mem_ring_bit_exact_n2_to_n4() {
    let mut seed = 7u64;
    for &world in &[2u32, 3, 4] {
        for &elems in &[8usize, 33, 100, 257] {
            for &(seg, slots) in &[(1usize, 2usize), (3, 16), (1000, 16)] {
                seed += 1;
                run_mem_case(world, elems, seg, slots, seed);
            }
        }
    }
}

#[test]
fn mem_ring_survives_out_of_order_and_future_arrivals() {
    // The fabric taught us (2026-12-08): UCX can deliver a FUTURE
    // iteration's notification before the current one — the reorder
    // buffer must persist across collectives and accept one iteration of
    // slack. The plain MemWire is FIFO, so this wrapper swaps every
    // adjacent arrival pair to force the class.
    use tp_ring::driver::{RingError, SegmentDest};

    struct ReorderWire {
        inner: MemWire,
        hold: Option<u64>,
    }
    impl tp_ring::driver::RingWire for ReorderWire {
        fn post_segment(
            &mut self,
            elo: usize,
            ehi: usize,
            dest: SegmentDest,
            tag: u64,
        ) -> Result<(), RingError> {
            self.inner.post_segment(elo, ehi, dest, tag)
        }
        fn post_ack(&mut self, value: u64) -> Result<(), RingError> {
            self.inner.post_ack(value)
        }
        fn ack_value(&self) -> u64 {
            self.inner.ack_value()
        }
        fn poll_completion(&mut self) -> Result<bool, RingError> {
            self.inner.poll_completion()
        }
        fn outstanding(&self) -> usize {
            self.inner.outstanding()
        }
        fn write_data_at(&mut self, lo: usize, src: &[f32]) -> Result<(), RingError> {
            self.inner.write_data_at(lo, src)
        }
        fn copy_stage_into_data(
            &mut self,
            elo: usize,
            ehi: usize,
            slot: usize,
        ) -> Result<(), RingError> {
            self.inner.copy_stage_into_data(elo, ehi, slot)
        }
        fn poll_arrival(&mut self) -> Result<Option<u64>, RingError> {
            if let Some(h) = self.hold.take() {
                return Ok(Some(h));
            }
            match self.inner.poll_arrival()? {
                Some(t1) => match self.inner.poll_arrival()? {
                    Some(t2) => {
                        self.hold = Some(t1);
                        Ok(Some(t2))
                    }
                    None => Ok(Some(t1)),
                },
                None => Ok(None),
            }
        }
        fn reduce_stage_into_data(
            &mut self,
            elo: usize,
            ehi: usize,
            slot: usize,
        ) -> Result<(), RingError> {
            self.inner.reduce_stage_into_data(elo, ehi, slot)
        }
        fn fill_input(&mut self, f: &dyn Fn(u32, usize) -> f32) -> Result<(), RingError> {
            self.inner.fill_input(f)
        }
        fn snapshot_data(&self) -> Result<Vec<f32>, RingError> {
            self.inner.snapshot_data()
        }
        fn copy_in(&mut self, src: &[f32]) -> Result<(), RingError> {
            self.inner.copy_in(src)
        }
        fn copy_out(&self, dst: &mut [f32]) -> Result<(), RingError> {
            self.inner.copy_out(dst)
        }
    }

    let (world, elems, seg, slots) = (2u32, 64usize, 8usize, 4usize);
    let slot_elems = max_seg_elems(&cfg_for(world, elems, seg, slots));
    let world_obj = MemWorld::new(world as usize, elems, slot_elems, slots);
    let mut handles = Vec::new();
    for r in 0..world {
        let mut wire = ReorderWire {
            inner: world_obj.wire(r),
            hold: None,
        };
        let cfg = RingConfig {
            rank: r,
            world,
            elems,
            seg_elems: seg,
            slots,
        };
        handles.push(thread::spawn(move || {
            let mut ctx = RingCtx::default();
            for it in 0..3u64 {
                wire.fill_input(&|rr, i| prng_f32(0x0D0D00 + it, rr, i))
                    .unwrap();
                run_allreduce(&mut wire, &cfg, &mut ctx).unwrap();
            }
            let inputs: Vec<Vec<f32>> = (0..world)
                .map(|rr| (0..elems).map(|i| prng_f32(0x0D0D02, rr, i)).collect())
                .collect();
            let exp = ring_reference(&inputs)[r as usize].clone();
            let got = wire.snapshot_data().unwrap();
            for k in 0..exp.len() {
                assert_eq!(
                    got[k].to_bits(),
                    exp[k].to_bits(),
                    "reordered rank {} elem {}",
                    r,
                    k
                );
            }
        }));
    }
    for h in handles {
        h.join().expect("rank thread panicked");
    }
}

#[test]
fn mem_ring_survives_sequential_collectives_on_one_wire() {
    // The bench shape: same wire + ctx across collectives; seq/ack continue
    // monotonically (a stale in-flight ack write must never deadlock or
    // license a slot overwrite).
    let (world, elems, seg, slots) = (3u32, 65usize, 7usize, 4usize);
    let slot_elems = max_seg_elems(&cfg_for(world, elems, seg, slots));
    let world_obj = MemWorld::new(world as usize, elems, slot_elems, slots);
    let mut handles = Vec::new();
    for r in 0..world {
        let mut wire = world_obj.wire(r);
        let cfg = RingConfig {
            rank: r,
            world,
            elems,
            seg_elems: seg,
            slots,
        };
        handles.push(thread::spawn(move || {
            let mut ctx = RingCtx::default();
            for it in 0..5u64 {
                wire.fill_input(&|rr, i| prng_f32(0xEE00 + it, rr, i))
                    .unwrap();
                run_allreduce(&mut wire, &cfg, &mut ctx).unwrap();
            }
            // verify the LAST collective against a fresh reference
            let inputs: Vec<Vec<f32>> = (0..world)
                .map(|rr| (0..elems).map(|i| prng_f32(0xEE04, rr, i)).collect())
                .collect();
            let exp = ring_reference(&inputs)[r as usize].clone();
            let got = wire.snapshot_data().unwrap();
            for k in 0..exp.len() {
                assert_eq!(
                    got[k].to_bits(),
                    exp[k].to_bits(),
                    "sequential collective {} rank {} elem {}",
                    5,
                    r,
                    k
                );
            }
        }));
    }
    for h in handles {
        h.join().expect("rank thread panicked");
    }
}
