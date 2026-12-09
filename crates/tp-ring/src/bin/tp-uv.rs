//! The ORACLE TWIN: the same two-QP loopback RDMA dance as
//! oracle/uverbs-oracle.c, but over the pure-Rust write-ABI + userspace data
//! path — the byte-diff harness pairs `strace ./uverbs-oracle` (ioctls) with
//! `strace ./tp-uv probe` (writes); every parameter value must agree, and
//! any layout divergence shows up as a failing syscall or a hung dance.
//!
//! `pair-server <dev>` / `bw <peer> [msg] [total]`: the cross-node
//! single-put bandwidth pair (the p24 TCP-bootstrap pattern — qpn/rkey/gid
//! exchange over TCP, then pure RDMA_WRITE streaming; plain writes consume
//! no RWQEs, so the server side is a bare registered buffer).

use std::io::{Read, Write};
use std::os::fd::AsRawFd;
use std::net::TcpStream;

use tp_ring::uverbs::{UvContext, UvCq, UvQp, UvWc, ACCESS_LOCAL_WRITE, ACCESS_REMOTE_WRITE};

const PORT_NUM: u8 = 1;

fn main() {
    let a1 = std::env::args().nth(1).unwrap_or_default();
    match a1.as_str() {
        "pair-server" => {
            let dev = std::env::args().nth(2).unwrap_or_else(|| "mlx5_0".into());
            let port: u16 = std::env::args().nth(3).and_then(|s| s.parse().ok()).unwrap_or(18515);
            pair_server(&dev, port);
        }
        "bw" => {
            let peer = std::env::args().nth(2).expect("peer host/ip");
            let msg: usize = std::env::args()
                .nth(3)
                .and_then(|s| s.parse().ok())
                .unwrap_or(262_144);
            let total: u64 = std::env::args()
                .nth(4)
                .and_then(|s| s.parse().ok())
                .unwrap_or(2 * 1024 * 1024 * 1024);
            let tcp_port: u16 = std::env::args()
                .nth(5)
                .and_then(|s| s.parse().ok())
                .unwrap_or(18515);
            bw_client(&peer, tcp_port, msg, total);
        }
        "t" => {
            // one-shot field lab: t <ip> <imm|plain> <len> [count] [port] — a
            // back-to-back burst of writes against a pair-server, WQE bytes
            // dumped, every CQE printed.
            let peer = std::env::args().nth(2).expect("peer");
            let plain = std::env::args().nth(3).map(|s| s == "plain").unwrap_or(false);
            let len: usize = std::env::args().nth(4).and_then(|s| s.parse().ok()).unwrap_or(4096);
            let count: u32 = std::env::args().nth(5).and_then(|s| s.parse().ok()).unwrap_or(1);
            let port: u16 = std::env::args().nth(6).and_then(|s| s.parse().ok()).unwrap_or(18515);
            one_shot(&peer, port, plain, len, count);
        }
        "lat" => {
            // criterion (b): small-write completion latency, poll-driven vs
            // comp-channel-driven. lat <ip> [len] [iters] [port]
            let peer = std::env::args().nth(2).expect("peer");
            let len: usize = std::env::args().nth(3).and_then(|s| s.parse().ok()).unwrap_or(64);
            let iters: usize = std::env::args().nth(4).and_then(|s| s.parse().ok()).unwrap_or(1000);
            let port: u16 = std::env::args().nth(5).and_then(|s| s.parse().ok()).unwrap_or(18515);
            latency(&peer, port, len, iters);
        }
        _ => probe(&format!("{a1}")), // default: loopback probe (empty = mlx5_0)
    }
}

fn probe(dev: &str) {
    let dev = if dev.is_empty() { "mlx5_0" } else { dev };
    let ctx = UvContext::open(&dev).expect("open context");
    println!(
        "ctx: num_comp_vectors={} tot_bfregs={} bf_reg_size={} num_uars_per_page={}",
        ctx.num_comp_vectors, ctx.uctx.tot_bfregs, ctx.uctx.bf_reg_size, ctx.uctx.num_uars_per_page
    );

    let port = ctx.query_port(PORT_NUM).expect("query_port");
    let (gid_idx, gid) = ctx.pick_gid(PORT_NUM, port.gid_tbl_len).expect("gid");
    println!("using gid index {gid_idx}");

    // The oracle's payload pattern in a 64 KiB registered buffer.
    let mem = vec![0u8; 65536].into_boxed_slice();
    let mem_ptr = mem.as_ptr() as *mut u8;
    for i in 0..65536usize {
        unsafe { mem_ptr.add(i).write((i * 31 + 7) as u8) }
    }
    let (_mr, lkey, rkey) = ctx
        .reg_mr(mem_ptr, 65536, ACCESS_LOCAL_WRITE | ACCESS_REMOTE_WRITE)
        .expect("reg_mr");
    println!("mr: lkey={lkey} rkey={rkey}");

    let comp = ctx.create_comp_channel().expect("comp channel");
    println!("comp_channel: fd={}", comp.as_raw_fd());
    let mut cq = ctx.create_cq(64, Some(comp.as_raw_fd()), 0).expect("create_cq");
    println!("cq: handle={} cqn={}", cq.handle, cq.cqn());

    let mut qp1 = UvQp::create(&ctx, &cq, 64, 64).expect("qp1");
    let mut qp2 = UvQp::create(&ctx, &cq, 64, 64).expect("qp2");
    println!("qp1: handle={} qpn={}", qp1.handle, qp1.qpn);
    println!("qp2: handle={} qpn={}", qp2.handle, qp2.qpn);

    qp1.to_init(&ctx, PORT_NUM).expect("qp1 INIT");
    qp2.to_init(&ctx, PORT_NUM).expect("qp2 INIT");
    qp1.to_rtr(&ctx, qp2.qpn, gid, gid_idx as u8, port.active_mtu, PORT_NUM)
        .expect("qp1 RTR");
    qp2.to_rtr(&ctx, qp1.qpn, gid, gid_idx as u8, port.active_mtu, PORT_NUM)
        .expect("qp2 RTR");
    qp1.to_rts(&ctx).expect("qp1 RTS");
    qp2.to_rts(&ctx).expect("qp2 RTS");
    println!("both QPs RTS");

    // recv on qp2 (consumed by the WRITE_WITH_IMM) — real sink length
    // (uvpair.c parity: rs.length = MSG)
    qp2.post_recv(mem_ptr as u64, lkey, 4096).expect("post_recv");
    // the write: 4096 B from mem[0..] to remote mem+8192 (own MR), imm tag
    qp1.post_write(
        &mut cq,
        Some(0x11223344),
        mem_ptr as u64,
        lkey,
        4096,
        (mem_ptr as u64) + 8192,
        rkey,
        0x55,
    )
    .expect("post_write");

    // arm BEFORE waiting (the CQE may already be there) — the oracle order.
    cq.arm(false);
    let _ev_cq = UvCq::wait_event(&comp).expect("comp event");
    println!("comp-channel event delivered");

    // drain exactly the two completions (send + write-imm recv).
    let mut got_send = false;
    let mut got_recv: Option<u32> = None;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while (!got_send || got_recv.is_none()) && std::time::Instant::now() < deadline {
        match cq.poll().expect("poll") {
            Some(UvWc::Send(tag)) => {
                println!("wc: send tag={tag:#x}");
                got_send = true;
            }
            Some(UvWc::RecvRdmaImm(imm)) => {
                println!("wc: recv write-imm imm={imm:#x}");
                got_recv = Some(imm);
            }
            Some(UvWc::Err(op, syn)) => panic!("wc error op={op} syndrome={syn:#x}"),
            None => std::thread::yield_now(),
        }
    }
    assert!(got_send, "no send completion");
    let imm = got_recv.expect("no recv completion");
    assert_eq!(imm, 0x1122_3344, "immediate tag mismatch");

    let mut bad = 0;
    for i in 0..4096usize {
        if unsafe { *mem_ptr.add(8192 + i) } != (i * 31 + 7) as u8 {
            bad += 1;
        }
    }
    println!("payload check: bad={bad}");
    qp1.destroy(&ctx).expect("destroy qp1");
    qp2.destroy(&ctx).expect("destroy qp2");
    println!("UV PROBE OK");
}

/// criterion (b): sequential small imm-writes; per-write completion latency
/// under busy-polling and under comp-channel events (arm -> write -> event
/// -> poll). Reports p50/p99 for both paths.
fn latency(peer: &str, tcp_port: u16, len: usize, iters: usize) {
    let ip: std::net::Ipv4Addr = peer.parse().expect("peer must be an IPv4 addr");
    let dev = route_dev(&ip).unwrap_or_else(|| "mlx5_0".into());
    let ctx = UvContext::open(&dev).expect("open ctx");
    let port = ctx.query_port(PORT_NUM).expect("qport");
    let mem = vec![0x5au8; len.max(64)].into_boxed_slice();
    let mem_ptr = mem.as_ptr() as *mut u8;
    let payload = mem.len();
    let (_mr, lkey, _rk) = ctx.reg_mr(mem_ptr, payload, ACCESS_LOCAL_WRITE).expect("reg_mr");
    let comp = ctx.create_comp_channel().expect("chan");
    let mut cq = ctx.create_cq(128, Some(comp.as_raw_fd()), 0).expect("cq");
    let mut qp = UvQp::create(&ctx, &cq, 64, 0).expect("qp");
    qp.to_init(&ctx, PORT_NUM).expect("INIT");
    let mut tcp = TcpStream::connect((ip, tcp_port)).expect("connect");
    let (peer_qpn, peer_rkey, peer_va, peer_gid) = recv_record(&mut tcp);
    let (gi, gid) = ctx.pick_gid(PORT_NUM, port.gid_tbl_len).unwrap();
    send_record(&mut tcp, qp.qpn, 0, mem_ptr as u64, gid);
    qp.to_rtr(&ctx, peer_qpn, peer_gid, gi as u8, port.active_mtu, PORT_NUM).expect("RTR");
    qp.to_rts(&ctx).expect("RTS");

    // warm-up (JIT-free path, first-touch effects)
    for i in 0..5 {
        qp.post_write(&mut cq, Some(i as u32), mem_ptr as u64, lkey, payload as u32,
                      peer_va + (SERVER_BUF - payload) as u64, peer_rkey, i).expect("post");
        while cq.poll().expect("poll").is_none() { std::thread::yield_now(); }
    }
    std::thread::sleep(std::time::Duration::from_millis(50));

    // (1) poll-driven: post -> busy-poll the Send CQE
    let mut poll_us: Vec<f64> = Vec::with_capacity(iters);
    for i in 0..iters as u64 {
        let t0 = std::time::Instant::now();
        qp.post_write(&mut cq, Some((5 + i) as u32), mem_ptr as u64, lkey, payload as u32,
                      peer_va + (SERVER_BUF - payload) as u64, peer_rkey, 5 + i).expect("post");
        while let None = cq.poll().expect("poll") { }
        poll_us.push(t0.elapsed().as_nanos() as f64 / 1000.0);
    }
    std::thread::sleep(std::time::Duration::from_millis(50));

    // (2) event-driven: arm -> post -> wait_event -> poll
    let mut ev_us: Vec<f64> = Vec::with_capacity(iters);
    for i in 0..iters as u64 {
        cq.arm(false);
        let t0 = std::time::Instant::now();
        qp.post_write(&mut cq, Some((5 + iters as u64 + i) as u32), mem_ptr as u64, lkey, payload as u32,
                      peer_va + (SERVER_BUF - payload) as u64, peer_rkey, 5 + iters as u64 + i).expect("post");
        let _e = UvCq::wait_event(&comp).expect("event");
        while let None = cq.poll().expect("poll") { }
        ev_us.push(t0.elapsed().as_nanos() as f64 / 1000.0);
    }
    let stats = |v: &Vec<f64>, name: &str| {
        let mut s = v.clone();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p50 = s[s.len() / 2];
        let p99 = s[(s.len() * 99) / 100];
        println!("LAT {name}: n={} p50={p50:.1}us p99={p99:.1}us min={:.1}us max={:.1}us",
            s.len(), s[0], s[s.len() - 1]);
    };
    stats(&poll_us, "poll");
    stats(&ev_us, "comp-event");
    println!("LAT DONE: {payload}-byte imm writes, cross-node, zero syscalls in the poll path");
}

/// one-shot field lab (see "t" in main): connect to a pair-server, post a
/// back-to-back burst of writes, dump WQE bytes, print every CQE.
fn one_shot(peer: &str, tcp_port: u16, plain: bool, len: usize, count: u32) {
    let ip: std::net::Ipv4Addr = peer.parse().expect("peer must be an IPv4 addr");
    let dev = match route_dev(&ip) { Some(d) => d, None => { eprintln!("route_dev miss; defaulting mlx5_0"); "mlx5_0".into() } };
    let ctx = UvContext::open(&dev).expect("open ctx");
    let port = ctx.query_port(PORT_NUM).expect("qport");
    let mem = vec![0x5au8; len.max(64)].into_boxed_slice();
    let mem_ptr = mem.as_ptr() as *mut u8;
    let payload = mem.len();
    let (_mr, lkey, _rk) = ctx.reg_mr(mem_ptr, payload, ACCESS_LOCAL_WRITE).expect("reg_mr");
    let mut cq = ctx.create_cq(64, None, 0).expect("cq");
    let mut qp = UvQp::create(&ctx, &cq, 64, 0).expect("qp");
    qp.to_init(&ctx, PORT_NUM).expect("INIT");
    let mut tcp = TcpStream::connect((ip, tcp_port)).expect("connect");
    let (peer_qpn, peer_rkey, peer_va, peer_gid) = recv_record(&mut tcp);
    let (own_gid_idx, own_gid) = ctx.pick_gid(PORT_NUM, port.gid_tbl_len).unwrap();
    send_record(&mut tcp, qp.qpn, 0, mem_ptr as u64, own_gid);
    qp.to_rtr(&ctx, peer_qpn, peer_gid, own_gid_idx as u8, port.active_mtu, PORT_NUM).expect("RTR");
    qp.to_rts(&ctx).expect("RTS");
    eprintln!("t: qpn={} -> {peer_qpn} rkey={peer_rkey:#x} va={peer_va:#x} plain={plain} len={payload} count={count}", qp.qpn);
    let t_post = std::time::Instant::now();
    for i in 0..count {
        qp.post_write(
            &mut cq,
            if plain { None } else { Some(i) },
            mem_ptr as u64,
            lkey,
            payload as u32,
            peer_va + (SERVER_BUF - payload) as u64,
            peer_rkey,
            i as u64,
        )
        .expect("post");
    }
    eprintln!("t: burst of {count} posted in {:?}", t_post.elapsed());
    eprintln!("{}", qp.debug_sq_wqe(0));
    eprintln!("t: polling for completions:");
    let t0 = std::time::Instant::now();
    let mut seen = 0u32;
    loop {
        match cq.poll().expect("poll") {
            Some(UvWc::Send(tag)) => {
                seen += 1;
                eprintln!("t: Send CQE tag={tag} after {:?}", t0.elapsed());
            }
            Some(UvWc::RecvRdmaImm(imm)) => eprintln!("t: RecvRdmaImm imm={imm:#x} after {:?}", t0.elapsed()),
            Some(UvWc::Err(o, s)) => {
                eprintln!("t: ERR CQE op={o} synd={s:#x} after {:?} (seen={seen} ok first)\n{}", t0.elapsed(), cq.debug_slots(4));
                break;
            }
            None => {}
        }
        if seen >= count {
            eprintln!("t: all {count} completed after {:?}", t0.elapsed());
            break;
        }
        if t0.elapsed() > std::time::Duration::from_secs(20) {
            eprintln!("t: 20s elapsed, seen={seen}/{count}. CQ:\n{}", cq.debug_slots(4));
            break;
        }
        std::thread::yield_now();
    }
}

/// wire record: [qpn u32 BE][rkey u32 BE][mem_va u64 BE][gid 16 raw] — the
/// VA is MANDATORY: remote_addr on an RDMA WRITE is checked against the
/// responder's MR registration VA, not any offset of the WRITER's buffer
/// (the silent REM_ACCESS_ERR class — loopback hides it because both VAs
/// are the same process's).
fn send_record(s: &mut TcpStream, qpn: u32, rkey: u32, va: u64, gid: [u8; 16]) {
    let mut rec = [0u8; 32];
    rec[0..4].copy_from_slice(&qpn.to_be_bytes());
    rec[4..8].copy_from_slice(&rkey.to_be_bytes());
    rec[8..16].copy_from_slice(&va.to_be_bytes());
    rec[16..32].copy_from_slice(&gid);
    s.write_all(&rec).expect("tcp send record");
}

fn recv_record(s: &mut TcpStream) -> (u32, u32, u64, [u8; 16]) {
    let mut rec = [0u8; 32];
    s.read_exact(&mut rec).expect("tcp recv record");
    let qpn = u32::from_be_bytes(rec[0..4].try_into().unwrap());
    let rkey = u32::from_be_bytes(rec[4..8].try_into().unwrap());
    let va = u64::from_be_bytes(rec[8..16].try_into().unwrap());
    let mut gid = [0u8; 16];
    gid.copy_from_slice(&rec[16..32]);
    (qpn, rkey, va, gid)
}

const SERVER_BUF: usize = 256 * 1024 * 1024;
const END_MAGIC: u64 = 0x600d_cafe_beef;

fn pair_server(dev: &str, tcp_port: u16) {
    // debug knobs (the responder-CQE hunt):
    // - UV_RWQE_LEN: recv-WQE sink byte_count (default 0 = the old leniency
    //   probe value; libibverbs posts a REAL length — the prime suspect).
    // - UV_CQ_CHAN=1: create the CQ with a comp channel and ARM it — an
    //   event at the fd proves HW generated a completion even when our
    //   poll decode sees none (isolates decode-bug vs HW-suppression).
    // - UV_NO_ASYNC=1: skip the async-event monitor thread.
    // - UV_STALL_SECS (default 120): marker timeout -> dump the raw CQ.
    let rwqe_len: u32 = std::env::var("UV_RWQE_LEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let use_chan = std::env::var("UV_CQ_CHAN").map(|v| v == "1").unwrap_or(false);
    let no_async = std::env::var("UV_NO_ASYNC").map(|v| v == "1").unwrap_or(false);
    let stall_secs: u64 = std::env::var("UV_STALL_SECS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(120);

    let ctx = UvContext::open(dev).expect("open ctx");
    let port = ctx.query_port(PORT_NUM).expect("qport");
    let (gid_idx, gid) = ctx.pick_gid(PORT_NUM, port.gid_tbl_len).expect("gid");
    let mem = vec![0u8; SERVER_BUF].into_boxed_slice();
    let mem_ptr = mem.as_ptr() as *mut u8;
    let (_mr, lkey, rkey) = ctx
        .reg_mr(mem_ptr, SERVER_BUF, ACCESS_LOCAL_WRITE | ACCESS_REMOTE_WRITE)
        .expect("reg_mr");
    let comp = if use_chan {
        Some(ctx.create_comp_channel().expect("comp channel"))
    } else {
        None
    };
    let mut cq = ctx
        .create_cq(64, comp.as_ref().map(|f| f.as_raw_fd()), 0)
        .expect("cq");
    if !no_async {
        let f = ctx.async_fd.try_clone().expect("clone async fd");
        std::thread::spawn(move || {
            use std::io::Read;
            let mut buf = [0u8; 24];
            loop {
                match (&f).read_exact(&mut buf) {
                    Ok(()) => eprintln!("[server async] {:02x?}", buf),
                    Err(_) => break,
                }
            }
        });
    }
    // responder depth: the rq arm controls the stream's in-flight window
    // (one imm-write per RWQE); UV_DEPTH raises it toward line rate.
    let depth: usize = std::env::var("UV_DEPTH")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);
    let mut qp = UvQp::create(&ctx, &cq, 16, depth as u32).expect("qp");
    qp.to_init(&ctx, PORT_NUM).expect("INIT");
    // arm the full RQ window with real lkeys
    for _ in 0..depth {
        qp.post_recv(mem_ptr as u64, lkey, rwqe_len).expect("post_recv");
    }
    eprintln!(
        "pair-server: RWQE sink byte_count={rwqe_len} cq_chan={use_chan} no_async={no_async}",
    );
    if let Some(cf) = &comp {
        // event listener: an event at the fd is HW's own completion signal —
        // logs how many completions the CQ believes it produced.
        let f = cf.try_clone().expect("clone comp fd");
        std::thread::spawn(move || {
            use std::io::Read;
            let mut buf = [0u8; 8];
            let mut ev = 0usize;
            loop {
                match (&f).read_exact(&mut buf) {
                    Ok(()) => {
                        ev += 1;
                        eprintln!("[server comp event #{ev}] cq_handle raw={:02x?}", buf);
                    }
                    Err(_) => break,
                }
            }
        });
        cq.arm(false);
    }

    let listener = std::net::TcpListener::bind(("0.0.0.0", tcp_port)).expect("bind");
    eprintln!("pair-server {dev}: listening on {tcp_port} (qpn {} rkey {rkey:#x})", qp.qpn);
    let (mut tcp, _a) = listener.accept().expect("accept");
    send_record(&mut tcp, qp.qpn, rkey, mem_ptr as u64, gid);
    let (cq_qpn, _rkey2, _peer_va, peer_gid) = recv_record(&mut tcp);
    qp.to_rtr(&ctx, cq_qpn, peer_gid, gid_idx as u8, port.active_mtu, PORT_NUM)
        .expect("RTR");
    qp.to_rts(&ctx).expect("RTS");
    eprintln!("pair-server: RTR/RTS done, accepting writes");

    // busy-wait the end marker at the tail of the buffer; replenish RWQEs as
    // the imm-writes consume them (WRITE_WITH_IMM carries the piggyback tag)
    let tail = unsafe { (mem_ptr.add(SERVER_BUF - 8)) as *const u64 };
    let t0 = std::time::Instant::now();
    let probe = |high: usize| -> usize {
        // binary search for the highest written 4KiB region (any nonzero byte)
        let mut lo = 0usize;
        let mut hi = high;
        while lo < hi {
            let mid = (lo + hi + 1) / 2;
            let base = (mid * 4096).min(SERVER_BUF - 8);
            let mut nonzero = false;
            for i in (0..4096usize).step_by(64) {
                if unsafe { *mem_ptr.add(base + i) } != 0 {
                    nonzero = true;
                    break;
                }
            }
            if nonzero { lo = mid; } else { hi = mid - 1; }
        }
        lo * 4096
    };
    // every write targets the same tail window — probe it directly.
    let tail_region = SERVER_BUF - 4 * 1024 * 1024;
    let tail_nonzero = |buf_from: usize| -> usize {
        let mut c = 0usize;
        let base = buf_from.min(tail_region);
        for i in (0..SERVER_BUF - base).step_by(4096) {
            if unsafe { *mem_ptr.add(base + i) } != 0 {
                c += 1;
            }
        }
        c
    };
    let mut last_report = std::time::Instant::now() - std::time::Duration::from_secs(10);
    let mut imm_seen = 0usize;
    let mut first_imms: Vec<u32> = Vec::new();
    let mut max_imm: Option<u32> = None;
    let mut dup_imms = 0usize;
    loop {
        let v = unsafe { std::ptr::read_volatile(tail) };
        if v == END_MAGIC.to_be() {
            break;
        }
        if last_report.elapsed() > std::time::Duration::from_secs(2) {
            last_report = std::time::Instant::now();
            eprintln!(
                "pair-server: tail 4MiB pages hit={} prefix~{}MiB imm_cqes={} first_imms={:x?} max_imm={:?} dups={} after {:?}",
                tail_nonzero(tail_region),
                probe(SERVER_BUF / 4096) / (1024 * 1024),
                imm_seen,
                first_imms,
                max_imm,
                dup_imms,
                t0.elapsed()
            );
        }
        // refill the RQ: each consumed RWQE -> one RecvRdmaImm CQE on cq
        while let Some(wc) = cq.poll().expect("server poll") {
            match wc {
                UvWc::RecvRdmaImm(imm) => {
                    imm_seen += 1;
                    if first_imms.len() < 8 {
                        first_imms.push(imm);
                    }
                    match max_imm {
                        Some(m) if m >= imm => dup_imms += 1,
                        Some(_) => {}
                        None => {}
                    }
                    if imm > *max_imm.get_or_insert(0) {
                        max_imm = Some(imm);
                    }
                    qp.post_recv(mem_ptr as u64, lkey, rwqe_len).expect("repost recv");
                }
                UvWc::Send(_) => {}
                UvWc::Err(o, sy) => panic!("server wc err {o} {sy:#x}\n{}", cq.debug_slots(8)),
            }
        }
        if t0.elapsed() > std::time::Duration::from_secs(stall_secs) {
            let (rq_posted, rq_dbr, _sq_posted, _sq_dbr) = qp.debug_wq_state();
            panic!(
                "server: marker timeout after {stall_secs}s (imm_cqes={imm_seen})\n\
                 QP: rq_posted={rq_posted} rq_dbr={rq_dbr:#x}\n{}",
                cq.debug_slots(16)
            );
        }
        std::thread::yield_now();
    }
    let nonzero = || (0..SERVER_BUF).filter(|i| unsafe { *mem_ptr.add(*i) } != 0).count();
    eprintln!("pair-server: marker seen after {:?}", t0.elapsed());
    let _ = nonzero;
    tcp.write_all(&[1u8]).expect("fin");
    eprintln!("pair-server DONE");
}

fn bw_client(peer: &str, tcp_port: u16, msg: usize, total: u64) {
    let ip: std::net::Ipv4Addr = peer.parse().expect("peer must be an IPv4 addr");
    let dev = match route_dev(&ip) { Some(d) => d, None => { eprintln!("no mlx5 routes to {peer}; defaulting to mlx5_0"); "mlx5_0".into() } };
    let ctx = UvContext::open(&dev).expect("open ctx");
    let port = ctx.query_port(PORT_NUM).expect("qport");
    let payload = msg.max(64);
    let mem = vec![0x5au8; payload].into_boxed_slice();
    let mem_ptr = mem.as_ptr() as *mut u8;
    let (_mr, lkey, _rk) = ctx
        .reg_mr(mem_ptr, payload, ACCESS_LOCAL_WRITE)
        .expect("reg_mr");
    // criterion (b) probe: UV_CQ_CHAN=1 creates the CQ WITH a comp channel,
    // arms it after RTR, and logs events — if HW is withholding poll-only
    // completions, the event path may force them out.
    let use_chan = std::env::var("UV_CQ_CHAN").map(|v| v == "1").unwrap_or(false);
    let cq_entries: u32 = std::env::var("UV_BW_CQ")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(256);
    let comp = if use_chan { Some(ctx.create_comp_channel().expect("chan")) } else { None };
    let mut cq = ctx
        .create_cq(cq_entries, comp.as_ref().map(|f| f.as_raw_fd()), 0)
        .expect("cq");
    let mut qp = UvQp::create(&ctx, &cq, 256, 0).expect("qp");
    if let Some(cf) = &comp {
        let f = cf.try_clone().expect("clone chan");
        std::thread::spawn(move || {
            use std::io::Read;
            let mut buf = [0u8; 8];
            let mut n = 0usize;
            loop {
                if (&f).read_exact(&mut buf).is_ok() {
                    n += 1;
                    eprintln!("[bw comp event #{n}]");
                } else {
                    break;
                }
            }
        });
    }
    qp.to_init(&ctx, PORT_NUM).expect("INIT");

    // UV_IMM=0: plain RDMA_WRITE (consumes no RWQEs — the independent
    // control arm for criterion (a): the bulk path without the CQE question).
    let use_imm = std::env::var("UV_IMM").map(|v| v != "0").unwrap_or(true);

    let mut tcp = TcpStream::connect((ip, tcp_port)).expect("connect");
    let (peer_qpn, peer_rkey, peer_va, peer_gid) = recv_record(&mut tcp);
    let (own_gid_idx, own_gid) = ctx.pick_gid(PORT_NUM, port.gid_tbl_len).unwrap();
    // async-event monitor: QP fatal / transport errors land here, never on
    // the CQ — the maiden cross-node run taught us to watch it. (UV_NO_ASYNC=1
    // bisects thread interference.)
    if std::env::var("UV_NO_ASYNC").map(|v| v != "1").unwrap_or(true) {
        let f = ctx.async_fd.try_clone().expect("clone async fd");
        std::thread::spawn(move || {
            let mut buf = [0u8; 24];
            loop {
                if let Ok(n) = (&f).read_exact(&mut buf) {
                    let _ = n;
                    eprintln!("[async] {:02x?}", buf);
                } else {
                    break;
                }
            }
        });
    }
    send_record(&mut tcp, qp.qpn, 0, mem_ptr as u64, own_gid);
    eprintln!(
        "bw: exch qpn={peer_qpn} rkey={peer_rkey:#x} va={peer_va:#x} sgid_idx={own_gid_idx} gid={:02x?}",
        peer_gid
    );
    qp.to_rtr(&ctx, peer_qpn, peer_gid, own_gid_idx as u8, port.active_mtu, PORT_NUM)
        .expect("RTR");
    qp.to_rts(&ctx).expect("RTS");
    if use_chan {
        cq.arm(false);
    }
    eprintln!("bw: RTR/RTS to {peer} (dev {dev}, {msg}-byte msgs, {total} bytes)");

    let nmsgs = (total / payload as u64).max(1);
    // last 8 bytes of the final write carry the marker into the server tail
    let t0 = std::time::Instant::now();
    let mut outstanding = 0usize;
    let mut posted = 0u64;
    let window: usize = std::env::var("UV_WINDOW")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(64); // in-flight imm-writes (responder RWQE depth)
    let stall_secs: u64 = std::env::var("UV_STALL_SECS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(90);
    let mut t_last = std::time::Instant::now();
    while posted < nmsgs {
        while outstanding < window && posted < nmsgs {
            let is_last = posted + 1 == nmsgs;
            if is_last {
                // the marker rides the LAST write's tail -> lands at the
                // server buffer tail (SERVER_BUF-8).
                let src = unsafe { mem_ptr.add(payload - 8) as *mut u64 };
                unsafe { std::ptr::write_volatile(src, END_MAGIC.to_be()) };
            }
            qp.post_write(
                &mut cq,
                if use_imm { Some((posted & 0xffff_ffff) as u32) } else { None },
                mem_ptr as u64,
                lkey,
                payload as u32,
                peer_va + (SERVER_BUF - payload) as u64,
                peer_rkey,
                posted,
            )
            .expect("post");
            posted += 1;
            outstanding += 1;
        }
        while outstanding > window / 2 {
            match cq.poll().expect("poll") {
                Some(UvWc::Send(_)) => outstanding -= 1,
                Some(UvWc::Err(o, s)) => panic!("bw: wc err {o} {s:#x}"),
                _ => {}
            }
            if t_last.elapsed() > std::time::Duration::from_secs(2) {
                t_last = std::time::Instant::now();
                eprintln!(
                    "bw: stalled posted={posted}/{} outstanding={outstanding} after {:?}",
                    nmsgs,
                    t0.elapsed()
                );
            }
            if t0.elapsed() > std::time::Duration::from_secs(stall_secs) {
                panic!(
                    "bw: STALL after {stall_secs}s posted={posted} outstanding={outstanding}\n{}",
                    cq.debug_slots(16)
                );
            }
            std::thread::yield_now();
        }
    }
    // drain
    while outstanding > 0 {
        match cq.poll().expect("poll") {
            Some(UvWc::Send(_)) => outstanding -= 1,
            Some(UvWc::Err(o, s)) => panic!("bw: wc err {o} {s:#x}"),
            _ => {}
        }
        if t0.elapsed() > std::time::Duration::from_secs(stall_secs) {
            panic!(
                "bw: STALL in drain after {stall_secs}s outstanding={outstanding}\n{}",
                cq.debug_slots(16)
            );
        }
        std::thread::yield_now();
    }
    let tpost = t0.elapsed();
    let mut fin = [0u8; 1];
    tcp.read_exact(&mut fin).expect("fin");
    let te2e = t0.elapsed();
    let bytes = nmsgs * payload as u64;
    println!(
        "UV BW: {bytes} bytes / post-window {:.3}s / e2e {:.3}s = {:.2} GB/s (window-line) / {:.2} GB/s (server-marker)",
        tpost.as_secs_f64(),
        te2e.as_secs_f64(),
        bytes as f64 / 1e9 / tpost.as_secs_f64(),
        bytes as f64 / 1e9 / te2e.as_secs_f64(),
    );
}

/// pick the local device whose first v4-mapped RoCE v2 gid shares the peer's
/// /24 — the two-endpoint pin. Falls back to None (caller defaults mlx5_0).
fn route_dev(peer_ip: &std::net::Ipv4Addr) -> Option<String> {
    let o = peer_ip.octets();
    for i in 0..8 {
        let dev = format!("mlx5_{i}");
        let ctx = UvContext::open(&dev).ok()?;
        let port = ctx.query_port(PORT_NUM).ok()?;
        let (_gi, gid) = ctx.pick_gid(PORT_NUM, port.gid_tbl_len).ok()?;
        if gid[10] == 0xff && gid[11] == 0xff
            && gid[12] == o[0] && gid[13] == o[1]
            && (gid[14] & 0xfe) == (o[2] & 0xfe)
        {
            return Some(dev);
        }
    }
    None
}
