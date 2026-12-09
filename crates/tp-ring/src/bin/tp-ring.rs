//! `tp-ring` — the multi-process ring binary (feature `nixl`).
//!
//! Subcommands:
//!   coord             --world N --port P            run the bootstrap coordinator
//!   rank gate         --rank R --world N --coord H:P [shape opts] [--seed S]
//!   rank bench        --rank R --world N --coord H:P [shape opts] [--iters I]
//!   putbw             --rank R --world 2 --coord H:P [shape opts] [--iters I]
//!                                                   raw put-bandwidth probe:
//!                                                   rank0 posts `iters`
//!                                                   back-to-back writes of
//!                                                   `elems` f32 (no ring, one
//!                                                   notification on the last),
//!                                                   reports the transport
//!                                                   ceiling for the ring's
//!                                                   exact nixl/UCX stack.
//!
//! gate: fills the buffer deterministically from the seed, runs the
//! collective, and verifies BIT-EXACT against the order-faithful reference
//! (recomputed locally from the same seed — every rank can regenerate every
//! rank's input). Prints `RING_RANK_OK ...` / exits nonzero on mismatch.
//!
//! bench: `--iters` timed collectives (refilled between iterations; the
//! wire + RingCtx are REUSED so the monotone seq/ack discipline across
//! collectives is exercised for real). Prints `RING_BENCH ...` per rank.

use std::time::Instant;

use tp_ring::bootstrap;
use tp_ring::driver::{run_allreduce, RingCtx, RingWire};
use tp_ring::nixl::NixlWire;
use tp_ring::reference::ring_reference;
use tp_ring::schedule::{prng_f32, RingConfig};

fn fnv1a_f32_bits(v: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for x in v {
        for b in x.to_bits().to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

struct Args {
    world: u32,
    rank: u32,
    elems: usize,
    seg_elems: usize,
    slots: usize,
    seed: u64,
    iters: usize,
    warmup: usize,
    rest: Vec<String>,
}

fn parse_args() -> Args {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut a = Args {
        world: 0,
        rank: 0,
        elems: 4096,
        seg_elems: 4096,
        slots: 16,
        seed: 0x5EED_2026,
        iters: 8,
        warmup: 2,
        rest: Vec::new(),
    };
    let mut i = 0;
    while i < argv.len() {
        let arg = &argv[i];
        let mut take = |i: &mut usize| -> String {
            *i += 1;
            argv[*i].clone()
        };
        match arg.as_str() {
            "--world" | "-n" => a.world = take(&mut i).parse().unwrap(),
            "--rank" | "-r" => a.rank = take(&mut i).parse().unwrap(),
            "--elems" => a.elems = take(&mut i).parse().unwrap(),
            "--seg-elems" => a.seg_elems = take(&mut i).parse().unwrap(),
            "--slots" => a.slots = take(&mut i).parse().unwrap(),
            "--seed" => a.seed = take(&mut i).parse().unwrap(),
            "--iters" => a.iters = take(&mut i).parse().unwrap(),
            "--warmup" => a.warmup = take(&mut i).parse().unwrap(),
            other => a.rest.push(other.to_string()),
        }
        i += 1;
    }
    a
}

fn main() {
    let args = parse_args();
    if args.rest.iter().any(|s| s == "mdsize") {
        // Diagnostic: print the local md sizes for the current pin env —
        // an unrestricted context packs addresses for ALL four mlx5
        // devices (large md); a ucx_devices-pinned context only its one.
        let agent = tp_ring::nixl::NixlWire::diag_agent("mdsize").expect("agent");
        let md = agent.get_local_md().expect("md");
        println!("MDSIZE pinned-env bytes={}", md.len());
        return;
    }
    if args.rest.iter().any(|s| s == "coord") {
        let port: u16 = args
            .rest
            .iter()
            .position(|s| s == "--port")
            .map(|p| args.rest[p + 1].parse().unwrap())
            .unwrap_or(7333);
        let world = args.world as usize;
        assert!(world >= 2, "coord needs --world >= 2");
        bootstrap::coordinator(world, port).expect("coordinator");
        return;
    }

    let mode = args
        .rest
        .iter()
        .find(|s| s.as_str() == "gate" || s.as_str() == "bench" || s.as_str() == "putbw")
        .unwrap_or_else(|| panic!("usage: tp-ring coord | tp-ring rank gate|bench|putbw --rank R --world N --coord host:port [opts]"))
        .clone();
    let coord = args
        .rest
        .iter()
        .position(|s| s == "--coord")
        .map(|p| args.rest[p + 1].clone())
        .expect("--coord host:port required");

    let cfg = RingConfig {
        rank: args.rank,
        world: args.world,
        elems: args.elems,
        seg_elems: args.seg_elems,
        slots: args.slots,
    };
    cfg.validate();

    let mut wire = NixlWire::bind(&cfg, &coord).expect("bind");
    let mut ctx = RingCtx::default();

    if mode == "putbw" {
        if args.rest.iter().any(|s| s == "--bidi") {
            wire.putbw_bidi(args.iters).expect("putbw bidi");
        } else if args.rank == 0 {
            wire.putbw_sender(args.iters).expect("putbw sender");
        } else {
            wire.putbw_receiver().expect("putbw receiver");
        }
        wire.flush_grace(2000);
        tp_ring::prof::dump(&format!("rank{}", args.rank));
        return;
    }

    if mode == "gate" {
        wire.fill_input(&|r, i| prng_f32(args.seed, r, i))
            .expect("fill");
        let inputs: Vec<Vec<f32>> = (0..args.world)
            .map(|r| (0..args.elems).map(|i| prng_f32(args.seed, r, i)).collect())
            .collect();
        let expected = ring_reference(&inputs);
        let stats = run_allreduce(&mut wire, &cfg, &mut ctx).expect("collective");
        let got = wire.snapshot_data().expect("snapshot");
        let exp = &expected[args.rank as usize];
        let mut mismatches = 0usize;
        let mut first: Option<(usize, f32, f32)> = None;
        for k in 0..exp.len() {
            if got[k].to_bits() != exp[k].to_bits() {
                mismatches += 1;
                if first.is_none() {
                    first = Some((k, got[k], exp[k]));
                }
            }
        }
        if mismatches == 0 {
            println!(
                "RING_RANK_OK rank={} world={} elems={} seg_elems={} slots={} segments={} spins={} checksum={:016x}",
                args.rank, args.world, args.elems, args.seg_elems, args.slots,
                stats.segments_sent, stats.spins, fnv1a_f32_bits(&got)
            );
            // The peer may still be waiting on our final notifications —
            // flush before exit (see NixlWire::flush_grace_inner).
            wire.flush_grace(2000);
        } else {
            eprintln!(
                "RING_RANK_FAIL rank={} world={} mismatches={}/{} first={:?}",
                args.rank,
                args.world,
                mismatches,
                exp.len(),
                first
            );
            std::process::exit(1);
        }
    } else {
        // bench
        // Round-24 correction: the fill is OUTSIDE the timed region on THIS
        // rank, but the PEER's timed collective absorbs this rank's fill
        // (no barrier between iterations) — a per-element splitmix fill
        // (42 ms at 16 MiB) dominated every measured "collective" wall.
        // Values do not matter for timing: fill with a cheap deterministic
        // pattern. (The gate mode keeps the prng fill — bit-exactness.)
        let mut times = Vec::with_capacity(args.iters);
        for it in 0..args.warmup + args.iters {
            wire.fill_input(&|r, i| (i % 4096) as f32 + r as f32 + it as f32)
                .expect("fill");
            let t0 = Instant::now();
            run_allreduce(&mut wire, &cfg, &mut ctx).expect("collective");
            let dt = t0.elapsed();
            if it >= args.warmup {
                times.push(dt);
            }
        }
        times.sort();
        let med = times[times.len() / 2];
        let bytes = (args.elems * 4) as f64;
        println!(
            "RING_BENCH rank={} world={} elems={} seg_elems={} slots={} med_us={:.1} min_us={:.1} app_gb_s={:.3} wire_bytes_per_rank={:.0}",
            args.rank, args.world, args.elems, args.seg_elems, args.slots,
            med.as_secs_f64() * 1e6,
            times[0].as_secs_f64() * 1e6,
            bytes / med.as_secs_f64() / 1e9,
            2.0 * (args.world - 1) as f64 / args.world as f64 * bytes
        );
        // The peer may still be waiting on our final notifications —
        // flush before exit (see NixlWire::flush_grace_inner).
        wire.flush_grace(2000);
        tp_ring::prof::dump(&format!("rank{}", args.rank));
    }
}
