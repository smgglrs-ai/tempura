//! p24 KV-transfer BANDWIDTH bench (round 12): move framed page streams
//! of several sizes through the real byte-mover paths and measure
//! steady-state GB/s + per-flush latency. Correctness is gated
//! elsewhere; this harness exists to answer "what does disaggregation
//! COST?" — every number it prints is a measurement, not a claim.
//!
//! Modes:
//!   nixl_bench local [options]        in-process sweep (default: DRAM
//!                                     NIXL + loopback endpoint + memcpy
//!                                     baselines); --mode selects the
//!                                     VRAM shapes (needs nixl-vram)
//!   nixl_bench rx <bind> [options]    receiver for the cross-host case
//!                                     (binds the MdExchange TCP sidecar)
//!   nixl_bench tx <connect> [opts]    sender for the cross-host case
//!
//! Options:
//!   --sizes 1,8,32,128,512   stream sizes in MiB (default)
//!   --iters 8                 timed back-to-back flushes per size
//!   --mode dram|vram-stage|vram-arena|vram-vram   (local only)
//!   --arena-mb N              rx-mode arena size (default 1200)
//!
//! One sender/receiver pair serves the WHOLE sweep (the TCP sidecar
//! serves the announcement exactly once, and one long-lived pair is the
//! deployment shape anyway); the receiver arena is sized for the
//! largest stream. Per size:
//!   framing GB/s      send_pages (to_bytes serialization) alone
//!   flush GB/s        flush() alone — the NIXL Write + slot-free ack wait
//!   e2e GB/s          send_pages+flush loop, wall clock (the rate a
//!                     coordinator actually experiences)
//!   single-flush ms   the second flush of each size, timed alone —
//!                     write completion plus any residual slot-free
//!                     wait (the receiver is usually caught up after
//!                     the inter-size sleep; only the FIRST size's
//!                     number is a pure no-ack-wait write)
//!   rx lag ms         in-process: send-start -> receiver observed the
//!                     flush's bytes (median over the timed flushes)
//!
//! Setup (agent creation, registration, md exchange) is measured once
//! on the first warmup and excluded from every rate.
//!
//! Env: the usual NIXL/UCX install prefixes (see scripts/pd-bench.sh).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tempura_engine::net_transfer::{
    arena_bytes_for_slot, Arrived, LoopbackPair, ShippedPage, TransferEndpoint,
};
use tempura_engine::nixl_backend::{MdExchange, NixlReceiver, NixlSender, StagingMem};

/// Payload floats per page side (k and v): 2 * 16384 f32 = 128 KiB of
/// KV payload; each page is 1 stream tag + 20 B header + payload on the
/// wire (page_wire_bytes stream bytes per page). `--page-floats`
/// resizes pages (the serving shape is ~1024 floats/side — 4-token
/// blocks of a 1024-wide KV row).
fn page_wire_bytes(page_floats: usize) -> usize {
    21 + page_floats * 2 * 4
}
const PAGE_FLOATS: usize = 16384;

fn mib(n: usize) -> usize {
    n << 20
}

struct Opts {
    sizes: Vec<usize>,
    iters: usize,
    mode: String,
    arena_mb: Option<usize>,
    /// Zero-copy multi-desc flush arm (round 15): page payloads are
    /// registered once and written directly from source memory.
    zc: bool,
    /// Round 18 zero-copy descriptor-shape selector (implies --zc):
    ///   multi   3 descs/page — the round-15 production shape
    ///   fused   2 descs/page — k|v contiguous in ONE registered region
    ///           (the shape a k/v-interleaved coalesced pool produces;
    ///           also the stride-desc outcome: nixl 1.5.2 expands
    ///           non-dense stride runs to one backend desc per block,
    ///           so a stride desc over the same layout is the same put
    ///           count)
    ///   single  1 desc/flush — the whole pre-framed stream in ONE
    ///           registered region (the ABSOLUTE ceiling of any
    ///           zero-copy restructuring; not a real serving path —
    ///           building the stream costs the staging serialize)
    zc_mode: Option<String>,
    page_floats: usize,
}

fn parse_args(args: &[String]) -> Opts {
    let mut o = Opts {
        sizes: vec![1, 8, 32, 128, 512],
        iters: 8,
        mode: "dram".into(),
        arena_mb: None,
        zc: false,
        zc_mode: None,
        page_floats: PAGE_FLOATS,
    };
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--sizes" => {
                o.sizes = args[i + 1]
                    .split(',')
                    .filter_map(|s| s.parse().ok())
                    .collect();
                i += 2;
            }
            "--iters" => {
                o.iters = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--mode" => {
                o.mode = args[i + 1].clone();
                i += 2;
            }
            "--arena-mb" => {
                o.arena_mb = args[i + 1].parse().ok();
                i += 2;
            }
            "--zc" => {
                o.zc = true;
                i += 1;
            }
            "--zc-mode" => {
                let m = args[i + 1].clone();
                assert!(
                    matches!(m.as_str(), "multi" | "fused" | "single"),
                    "unknown zc-mode {m:?}"
                );
                o.zc_mode = Some(m);
                i += 2;
            }
            "--page-floats" => {
                o.page_floats = args[i + 1].parse().unwrap();
                i += 2;
            }
            other => panic!("unknown arg {other:?}"),
        }
    }
    o
}

/// Deterministic synthetic pages totalling ~`target_bytes` of stream.
/// Page identity is irrelevant to the byte-mover; only size matters.
fn build_pages(target_bytes: usize, page_floats: usize) -> Vec<ShippedPage> {
    let n_pages = target_bytes.div_ceil(page_wire_bytes(page_floats));
    let mut state = 0x243f_6a88u32;
    let mut next_f32 = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        f32::from_bits(state)
    };
    (0..n_pages)
        .map(|p| {
            let k: Vec<f32> = (0..page_floats).map(|_| next_f32()).collect();
            let v: Vec<f32> = (0..page_floats).map(|_| next_f32()).collect();
            ShippedPage {
                id: tempura_engine::net_transfer::PageId {
                    layer: 0,
                    block: p as u32,
                },
                valid_tokens: page_floats as u32 / 2,
                k,
                v,
            }
        })
        .collect()
}

fn stream_len(pages: &[ShippedPage]) -> usize {
    pages.iter().map(|p| 21 + (p.k.len() + p.v.len()) * 4).sum()
}

/// Receiver-side wire bytes for one arrived page (matches stream_len:
/// tag + header + payload).
fn arrived_wire_bytes(ev: &Arrived) -> u64 {
    match ev {
        Arrived::Page(p) => (21 + (p.k.len() + p.v.len()) * 4) as u64,
        Arrived::Header(_) => 0,
    }
}

fn gbs(bytes: usize, secs: f64) -> f64 {
    bytes as f64 / secs / 1e9
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

#[derive(Default)]
struct RxStats {
    bytes: u64,
    /// (cumulative wire bytes after this poll, instant)
    arrivals: Vec<(u64, Instant)>,
}

fn spawn_rx_poller(
    endpoint: Box<dyn TransferEndpoint>,
    stats: Arc<Mutex<RxStats>>,
    expected: Arc<AtomicU64>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let mut endpoint = endpoint;
        loop {
            let arrived = endpoint.poll().unwrap_or_default();
            let n: u64 = arrived.iter().map(arrived_wire_bytes).sum();
            if n > 0 {
                let mut s = stats.lock().unwrap();
                s.bytes += n;
                let now = s.bytes;
                s.arrivals.push((now, Instant::now()));
            }
            let want = expected.load(Ordering::Relaxed);
            if want > 0 && stats.lock().unwrap().bytes >= want {
                break;
            }
        }
    })
}

struct SizeResult {
    size_mib: usize,
    stream: usize,
    framing_gbs: f64,
    flush_gbs: f64,
    e2e_gbs: f64,
    mean_flush_ms: f64,
    single_flush_ms: f64,
    rx_lag_ms: f64,
}

fn print_table(results: &[SizeResult]) {
    println!(
        "{:>6} {:>10} {:>9} {:>9} {:>9} {:>12} {:>14} {:>9}",
        "MiB",
        "stream B",
        "framing",
        "flush",
        "e2e",
        "flush ms/iter",
        "single-flush ms",
        "rx lag ms"
    );
    println!(
        "{:>6} {:>10} {:>9} {:>9} {:>9} {:>12} {:>14} {:>9}",
        "", "", "GB/s", "GB/s", "GB/s", "(mean, pipelined)", "(write-only)", "(median)"
    );
    for r in results {
        println!(
            "{:>6} {:>10} {:>9.2} {:>9.2} {:>9.2} {:>12.2} {:>14.2} {:>9.2}",
            r.size_mib,
            r.stream,
            r.framing_gbs,
            r.flush_gbs,
            r.e2e_gbs,
            r.mean_flush_ms,
            r.single_flush_ms,
            r.rx_lag_ms
        );
    }
}

/// memcpy baseline for context: same bytes, plain `copy_nonoverlapping`.
fn memcpy_baseline(max_bytes: usize) -> f64 {
    let src = vec![0xa5u8; max_bytes];
    let mut dst = vec![0u8; max_bytes];
    unsafe {
        std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr(), max_bytes);
    }
    let n = 8;
    let t0 = Instant::now();
    for _ in 0..n {
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr(), max_bytes);
        }
    }
    gbs(max_bytes * n, t0.elapsed().as_secs_f64())
}

/// Loopback-endpoint baseline: framing + channel + parse, no UCX.
fn loopback_baseline(sizes: &[usize], iters: usize, page_floats: usize) -> Vec<SizeResult> {
    let mut out = Vec::new();
    for &size in sizes {
        let template = build_pages(mib(size), page_floats);
        let stream = stream_len(&template);
        let pair = LoopbackPair::new();
        let stats = Arc::new(Mutex::new(RxStats::default()));
        let expected = Arc::new(AtomicU64::new(0));
        let poller = spawn_rx_poller(Box::new(pair.b), stats.clone(), expected.clone());
        let mut a = pair.a;
        let mut framing = Duration::ZERO;
        let t_all = Instant::now();
        for _ in 0..iters {
            let p = template.clone();
            let t0 = Instant::now();
            a.send_pages(p).unwrap();
            let t1 = Instant::now();
            framing += t1 - t0;
        }
        let e2e = t_all.elapsed();
        expected.store((stream * iters) as u64, Ordering::Relaxed);
        poller.join().unwrap();
        out.push(SizeResult {
            size_mib: size,
            stream,
            framing_gbs: gbs(stream * iters, framing.as_secs_f64()),
            flush_gbs: 0.0,
            e2e_gbs: gbs(stream * iters, e2e.as_secs_f64()),
            mean_flush_ms: 0.0,
            single_flush_ms: 0.0,
            rx_lag_ms: 0.0,
        });
    }
    out
}

/// The sweep proper: ONE sender (and, in-process, one poller thread)
/// for all sizes. Setup cost (agent pair, registration, md exchange) is
/// paid once on the first warmup flush and reported, never included in
/// a rate. `cum` tracks cumulative wire bytes for the poller's arrival
/// thresholds.
fn run_sweep(
    sizes: &[usize],
    iters: usize,
    label: &str,
    mut tx: NixlSender,
    stats: Option<Arc<Mutex<RxStats>>>,
    expected: Option<Arc<AtomicU64>>,
    poller: Option<std::thread::JoinHandle<()>>,
    zc_mode: Option<&str>,
    page_floats: usize,
) {
    println!("\n=== {label} ===");
    let mut results = Vec::new();
    let mut cum: u64 = 0; // wire bytes flushed before the current size
    for &size in sizes {
        let template = build_pages(mib(size), page_floats);
        let stream = stream_len(&template);

        // zero-copy arms: register the source memory ONCE per size (the
        // source outlives the size's flushes) and ship straight from
        // it; deregister before the source drops.
        //
        // Round 18 descriptor-shape arms:
        //   multi   the round-15 production shape — 3 descs/page
        //           (staged head + k + v), per-page registered
        //   fused   the coalesced-pool best case — 2 descs/page
        //           (staged head + ONE [k|v] payload) from a single
        //           contiguous registered region
        //   single  the transport ceiling — the whole pre-framed
        //           stream as ONE desc from one registered region
        //           (framing is amortized to zero: NOT a serving path,
        //           it bounds what any zero-copy layout could reach)
        let mut fused_pool: Vec<f32> = Vec::new();
        let mut prebuilt: Vec<u8> = Vec::new();
        if let Some(zm) = zc_mode {
            match zm {
                "multi" => {
                    for p in &template {
                        tx.zc_register(p.k.as_ptr() as usize, p.k.len() * 4)
                            .unwrap();
                        tx.zc_register(p.v.as_ptr() as usize, p.v.len() * 4)
                            .unwrap();
                    }
                }
                "fused" => {
                    fused_pool.reserve(template.len() * page_floats * 2);
                    for p in &template {
                        fused_pool.extend_from_slice(&p.k);
                        fused_pool.extend_from_slice(&p.v);
                    }
                    tx.zc_register(fused_pool.as_ptr() as usize, fused_pool.len() * 4)
                        .unwrap();
                }
                "single" => {
                    prebuilt.reserve(stream);
                    for p in &template {
                        let o = prebuilt.len();
                        prebuilt.resize(
                            o + tempura_engine::net_transfer::page_frame_len(p.k.len(), p.v.len()),
                            0,
                        );
                        tempura_engine::net_transfer::write_page_frame(
                            &mut prebuilt[o..],
                            p.id,
                            p.valid_tokens,
                            &p.k,
                            &p.v,
                        );
                    }
                    debug_assert_eq!(prebuilt.len(), stream);
                    tx.zc_register(prebuilt.as_ptr() as usize, prebuilt.len())
                        .unwrap();
                }
                other => panic!("unknown zc-mode {other:?}"),
            }
        }
        // the per-size send closure: slice-serialized staging (the
        // round-15 production path) or zero-copy descs
        let send_all = |tx: &mut NixlSender, pages: &[ShippedPage]| match zc_mode {
            Some("multi") => {
                for p in pages {
                    tx.send_page_zc(p.id, p.valid_tokens, &p.k, &p.v).unwrap();
                }
            }
            Some("fused") => {
                let pf2 = page_floats * 2;
                for (i, p) in pages.iter().enumerate() {
                    tx.send_page_zc_fused(
                        p.id,
                        p.valid_tokens,
                        &fused_pool[i * pf2..(i + 1) * pf2],
                    )
                    .unwrap();
                }
            }
            Some("single") => {
                tx.send_prebuilt_stream_zc(&prebuilt).unwrap();
            }
            _ => {
                for p in pages {
                    tx.send_page(p.id, p.valid_tokens, &p.k, &p.v).unwrap();
                }
            }
        };

        // warmup flush (the FIRST one of the sweep pays setup: md
        // exchange + remote-md load + first registration — reported)
        let t_setup = Instant::now();
        send_all(&mut tx, &template);
        tx.flush().unwrap();
        let setup_ms = ms(t_setup.elapsed());
        cum += stream as u64;

        // single-flush latency: the second flush of this size. Its own
        // slot is free; the ack gate only bites from the third flush
        // (seq>=3 waits for seq-2), so this is write completion alone.
        send_all(&mut tx, &template);
        let t_single = Instant::now();
        tx.flush().unwrap();
        let single_flush_ms = ms(t_single.elapsed());
        cum += stream as u64;

        // pipelined back-to-back flushes: each flush from here blocks
        // until the receiver applied the flush two before it — the
        // steady-state rate the coordinator actually experiences.
        let mut send_starts: Vec<Instant> = Vec::with_capacity(iters);
        let mut framing = Duration::ZERO;
        let mut flush = Duration::ZERO;
        let t_all = Instant::now();
        for _ in 0..iters {
            send_starts.push(Instant::now());
            let t0 = Instant::now();
            send_all(&mut tx, &template);
            let t1 = Instant::now();
            tx.flush().unwrap();
            let t2 = Instant::now();
            framing += t1 - t0;
            flush += t2 - t1;
        }
        let total = t_all.elapsed();
        if zc_mode.is_some() {
            tx.zc_deregister_all();
        }

        // receiver observation lag (in-process only — the cross-host
        // receiver has no shared clock with the sender): send-start ->
        // the arrival instant that crossed this flush's byte threshold
        let mut rx_lag_ms = 0.0;
        if let Some(stats) = &stats {
            let s = stats.lock().unwrap();
            let mut lags = Vec::new();
            for (i, t0) in send_starts.iter().enumerate() {
                let need = cum + (stream * (i + 1)) as u64;
                if let Some((_, t)) = s.arrivals.iter().find(|(b, _)| *b >= need) {
                    lags.push(ms(t.duration_since(*t0)));
                }
            }
            if !lags.is_empty() {
                lags.sort_by(|a, b| a.total_cmp(b));
                rx_lag_ms = lags[lags.len() / 2];
            }
        }
        cum += (stream * iters) as u64;

        let r = SizeResult {
            size_mib: size,
            stream,
            framing_gbs: gbs(stream * iters, framing.as_secs_f64()),
            flush_gbs: gbs(stream * iters, flush.as_secs_f64()),
            e2e_gbs: gbs(stream * iters, total.as_secs_f64()),
            mean_flush_ms: ms(flush) / iters as f64,
            single_flush_ms,
            rx_lag_ms,
        };
        println!(
            "  {size} MiB: setup {setup_ms:.0} ms, single-flush {single_flush_ms:.2} ms, \
             pipelined e2e {:.2} GB/s (framing {:.2}, flush {:.2}, mean flush {:.2} ms, rx lag {:.2} ms)",
            r.e2e_gbs, r.framing_gbs, r.flush_gbs, r.mean_flush_ms, r.rx_lag_ms,
        );
        results.push(r);
        std::thread::sleep(Duration::from_millis(300));
    }
    println!("\n--- {label}: table ---");
    print_table(&results);
    if let (Some(expected), Some(poller)) = (expected, poller) {
        expected.store(cum, Ordering::Relaxed);
        poller.join().unwrap();
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).cloned().unwrap_or_else(|| "local".into());
    let rest: Vec<String> = args.iter().skip(2).cloned().collect();

    match mode.as_str() {
        "local" => {
            let o = parse_args(&rest);
            // actual stream bytes of the largest size (page count rounds
            // up past the MiB target — the arena must cover the real
            // stream, not the nominal size)
            let max_stream = stream_len(&build_pages(
                mib(*o.sizes.last().unwrap_or(&1)),
                o.page_floats,
            ));
            let zc_mode = o
                .zc_mode
                .as_deref()
                .or(if o.zc { Some("multi") } else { None });
            println!(
                "tempura nixl_bench local: mode={} sizes={:?} MiB iters={} zc={:?} page_floats={}",
                o.mode, o.sizes, o.iters, zc_mode, o.page_floats
            );
            println!(
                "memcpy baseline: {:.2} GB/s ({} MiB buffers)",
                memcpy_baseline(max_stream),
                max_stream >> 20
            );
            println!("\n--- loopback endpoint baseline (no UCX) ---");
            print_table(&loopback_baseline(&o.sizes, o.iters, o.page_floats));

            let arena = arena_bytes_for_slot(max_stream).unwrap();
            // one Shared exchange for BOTH agents (same-process map)
            let ex = MdExchange::shared();
            let (label, rx, staging) = match o.mode.as_str() {
                "dram" => (
                    "NIXL/UCX in-process DRAM->DRAM",
                    NixlReceiver::new_sized("bench_rx", &ex, arena),
                    StagingMem::Dram,
                ),
                #[cfg(feature = "nixl-vram")]
                "vram-stage" => (
                    "NIXL/UCX VRAM-staged sender -> DRAM arena",
                    NixlReceiver::new_sized("bench_rx", &ex, arena),
                    StagingMem::Vram,
                ),
                #[cfg(feature = "nixl-vram")]
                "vram-arena" => (
                    "NIXL/UCX DRAM sender -> VRAM arena (D2H parse hop)",
                    NixlReceiver::new_vram("bench_rx", &ex, arena),
                    StagingMem::Dram,
                ),
                #[cfg(feature = "nixl-vram")]
                "vram-vram" => (
                    "NIXL/UCX VRAM-staged sender -> VRAM arena",
                    NixlReceiver::new_vram("bench_rx", &ex, arena),
                    StagingMem::Vram,
                ),
                #[cfg(not(feature = "nixl-vram"))]
                other if other.starts_with("vram") => {
                    panic!("mode {other:?} requires the nixl-vram feature (cuda-core)")
                }
                other => panic!("unknown mode {other:?}"),
            };
            let rx = rx.expect("receiver setup");
            let mut tx = NixlSender::new_with_staging("bench_tx", "bench_rx", &ex, staging)
                .expect("sender setup");
            if zc_mode.is_some() {
                tx.enable_zc().expect("zero-copy arm");
            }

            let stats = Arc::new(Mutex::new(RxStats::default()));
            let expected = Arc::new(AtomicU64::new(0));
            let poller = spawn_rx_poller(Box::new(rx), stats.clone(), expected.clone());
            run_sweep(
                &o.sizes,
                o.iters,
                label,
                tx,
                Some(stats),
                Some(expected),
                Some(poller),
                zc_mode,
                o.page_floats,
            );
        }
        "rx" => {
            let bind: String = rest
                .first()
                .cloned()
                .unwrap_or_else(|| "0.0.0.0:9771".into());
            let o = parse_args(&rest[1..]);
            let addr: std::net::SocketAddr = {
                use std::net::ToSocketAddrs;
                bind.to_socket_addrs()
                    .ok()
                    .and_then(|mut it| it.next())
                    .expect("resolve bind address")
            };
            let arena = o.arena_mb.map(|mb| mb << 20).unwrap_or_else(|| mib(1200));
            let mut rx = NixlReceiver::new_sized("bench_rx", &MdExchange::tcp(addr), arena)
                .expect("receiver setup");
            println!("rx: bound {addr}, arena {} MiB — polling", arena >> 20);
            let t0 = Instant::now();
            let mut bytes = 0u64;
            let mut last_progress = Instant::now();
            let mut last_report = Instant::now();
            loop {
                let arrived = rx.poll().expect("poll");
                let n: u64 = arrived.iter().map(arrived_wire_bytes).sum();
                if n > 0 {
                    bytes += n;
                    last_progress = Instant::now();
                }
                if last_report.elapsed() >= Duration::from_secs(10) {
                    println!(
                        "rx: {:.1} s: {:.2} GiB received ({:.2} GB/s avg)",
                        t0.elapsed().as_secs_f64(),
                        bytes as f64 / (1u64 << 30) as f64,
                        bytes as f64 / t0.elapsed().as_secs_f64() / 1e9,
                    );
                    last_report = Instant::now();
                }
                if bytes > 0 && last_progress.elapsed() > Duration::from_secs(30) {
                    break;
                }
                if t0.elapsed() > Duration::from_secs(3600) {
                    break;
                }
                std::thread::sleep(Duration::from_micros(100));
            }
            // active time excludes the idle tail waiting for the sender
            // to exit: measure up to the LAST progress, not process exit
            let active = last_progress.duration_since(t0).as_secs_f64();
            println!(
                "rx DONE: {:.2} GiB in {:.1} s active = {:.2} GB/s average",
                bytes as f64 / (1u64 << 30) as f64,
                active,
                bytes as f64 / active / 1e9,
            );
        }
        "tx" => {
            let connect: String = rest.first().cloned().expect("connect address");
            let o = parse_args(&rest[1..]);
            let addr: std::net::SocketAddr = {
                use std::net::ToSocketAddrs;
                connect
                    .to_socket_addrs()
                    .ok()
                    .and_then(|mut it| it.next())
                    .expect("resolve connect address")
            };
            // the remote receiver owns its arena and its TCP sidecar
            // serves the announcement exactly once: ONE sender for the
            // whole sweep (seq numbers continue across sizes; the
            // receiver's fixed arena must cover the largest size)
            let tx = NixlSender::new("bench_tx", "bench_rx", &MdExchange::tcp(addr))
                .expect("sender setup");
            run_sweep(
                &o.sizes,
                o.iters,
                &format!("NIXL/UCX cross-host -> {connect}"),
                tx,
                None,
                None,
                None,
                o.zc_mode
                    .as_deref()
                    .or(if o.zc { Some("multi") } else { None }),
                o.page_floats,
            );
        }
        other => panic!("unknown mode {other:?}: local|rx|tx"),
    }
}
